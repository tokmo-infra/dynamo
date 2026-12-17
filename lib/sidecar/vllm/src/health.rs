// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Check the real engine both while idle and when a router asks to restore
//! this worker. Probes never invoke generation or allocate a KV transfer.

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use dynamo_backend_common::DynamoError;
use dynamo_runtime::{
    component::{Endpoint, StartedEndpoint, recovery},
    pipeline::{
        AsyncEngine, AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn,
        network::Ingress,
    },
    protocols::annotated::Annotated,
    traits::DistributedRuntimeProvider,
};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use tonic_health_v14::pb::{
    HealthCheckRequest, health_check_response::ServingStatus, health_client::HealthClient,
};
use tonic_v14::transport::Channel;

use crate::{
    client::{CONTROL_SERVICE, INFERENCE_SERVICE, engine_shutdown},
    proto as pb,
};

const PERIOD: Duration = Duration::from_secs(1);
const FAILURE_LIMIT: usize = 3;

#[derive(Clone)]
struct Probe {
    channel: Channel,
    instance_id: String,
    failed: CancellationToken,
}

impl Probe {
    async fn check(&self) -> anyhow::Result<()> {
        tokio::time::timeout(PERIOD, async {
            let mut health = HealthClient::new(self.channel.clone());
            for service in [CONTROL_SERVICE, INFERENCE_SERVICE] {
                let status = health
                    .check(HealthCheckRequest {
                        service: service.into(),
                    })
                    .await?
                    .into_inner();
                anyhow::ensure!(
                    status.status == ServingStatus::Serving as i32,
                    "{service} is not serving"
                );
            }
            // A fast engine restart can reuse the port with stale KV sources.
            // Require a fresh sidecar bootstrap for a different process.
            if !self.instance_id.is_empty() {
                let mut control = pb::control_client::ControlClient::new(self.channel.clone());
                let current = control
                    .get_server_info(pb::GetServerInfoRequest {})
                    .await?
                    .into_inner();
                anyhow::ensure!(
                    current.instance_id == self.instance_id,
                    "vLLM instance changed"
                );
            }
            anyhow::Ok(())
        })
        .await?
    }
}

struct ProbeHandler {
    probe: Probe,
    shutdown: CancellationToken,
}

#[async_trait]
impl AsyncEngine<SingleIn<()>, ManyOut<Annotated<bool>>, anyhow::Error> for ProbeHandler {
    async fn generate(&self, input: SingleIn<()>) -> anyhow::Result<ManyOut<Annotated<bool>>> {
        let (_, ctx) = input.into_parts();
        let ready = self.probe.check().await.is_ok()
            && !self.shutdown.is_cancelled()
            && !self.probe.failed.is_cancelled();
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([Annotated::from_data(ready)])),
            ctx.context(),
        ))
    }
}

pub(crate) struct EngineHealth {
    probe: Probe,
    endpoint: Mutex<Option<StartedEndpoint>>,
}

impl EngineHealth {
    pub(crate) fn new(channel: Channel, instance_id: String) -> Self {
        Self {
            probe: Probe {
                channel,
                instance_id,
                failed: CancellationToken::new(),
            },
            endpoint: Mutex::new(None),
        }
    }

    pub(crate) async fn register(&self, endpoint: &Endpoint) -> Result<(), DynamoError> {
        if endpoint.name() != recovery::GENERATE {
            return Err(engine_shutdown(
                "engine health requires the generate endpoint",
            ));
        }
        let handler = Arc::new(ProbeHandler {
            probe: self.probe.clone(),
            shutdown: endpoint.drt().runtime().shutdown_started_token(),
        });
        let ingress = Ingress::for_engine(handler)
            .map_err(|e| engine_shutdown(format!("engine probe ingress: {e}")))?;
        let started = endpoint
            .component()
            .endpoint(recovery::PROBE)
            .endpoint_builder()
            .handler(ingress)
            .start_with_registration()
            .await
            .map_err(|e| engine_shutdown(format!("engine probe registration: {e}")))?;
        *self.endpoint.lock().await = Some(started);
        Ok(())
    }

    pub(crate) async fn monitor(&self) -> DynamoError {
        let mut interval = tokio::time::interval(PERIOD);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut failures = 0;
        loop {
            interval.tick().await;
            match self.probe.check().await {
                Ok(()) => failures = 0,
                Err(error) => {
                    failures += 1;
                    tracing::warn!(failures, %error, "vLLM engine health check failed");
                    if failures >= FAILURE_LIMIT {
                        self.probe.failed.cancel();
                        return engine_shutdown(format!(
                            "vLLM failed {failures} consecutive probes: {error}"
                        ));
                    }
                }
            }
        }
    }

    pub(crate) async fn shutdown(&self) {
        self.probe.failed.cancel();
        let endpoint = self.endpoint.lock().await.take();
        if let Some(endpoint) = endpoint
            && let Err(error) = endpoint.shutdown().await
        {
            tracing::warn!(%error, "engine probe shutdown failed");
        }
    }
}
