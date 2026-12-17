// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Verify recovery on the failed worker's request plane. A discovery snapshot
//! alone says nothing about connectivity from this router or engine health.

use std::{collections::HashMap, sync::Arc, time::Duration};

use futures::{StreamExt, stream};

use super::{Endpoint, Instance};
use crate::{
    config::{env_is_truthy, environment_names::runtime::DYN_RUNTIME_ENGINE_HEALTH},
    discovery::{DiscoveryInstance, DiscoveryQuery},
    pipeline::{AddressedPushRouter, AddressedRequest, AsyncEngine, ManyOut, SingleIn},
    protocols::annotated::Annotated,
    traits::DistributedRuntimeProvider,
};

pub const GENERATE: &str = "generate";
pub const PROBE: &str = "generate_health";

pub fn enabled() -> bool {
    env_is_truthy(DYN_RUNTIME_ENGINE_HEALTH)
}

async fn probe(router: &AddressedPushRouter, target: Instance) -> anyhow::Result<bool> {
    let input = SingleIn::new(AddressedRequest::for_instance((), target));
    let mut replies: ManyOut<Annotated<bool>> = router.generate(input).await?;
    Ok(replies
        .next()
        .await
        .is_some_and(|r| r.is_ok() && r.error.is_none() && r.data == Some(true)))
}

/// No fallback to a healthy peer, no synthetic inference, and no subsequent
/// discovery lookup between choosing a target and dispatching the request.
pub(super) async fn check_workers(
    endpoint: &Endpoint,
    pending: &HashMap<u64, Arc<()>>,
    recovered: impl Fn(u64, &Arc<()>),
) {
    let id = endpoint.id();
    let query = DiscoveryQuery::Endpoint {
        namespace: id.namespace,
        component: id.component,
        endpoint: PROBE.into(),
    };
    let setup = async {
        let targets = endpoint.drt().discovery().list(query).await?;
        let router = AddressedPushRouter::from_runtime_provider(endpoint).await?;
        anyhow::Ok((targets, router))
    };
    let Ok(Ok((targets, router))) = tokio::time::timeout(Duration::from_secs(2), setup).await
    else {
        tracing::warn!(endpoint = %endpoint.id(), "Could not resolve worker recovery probes");
        return;
    };
    let probes = targets.into_iter().filter_map(|target| {
        let DiscoveryInstance::Endpoint(instance) = target else {
            return None;
        };
        // Some discovery backends answer prefix queries. A different
        // component with the same runtime ID cannot vouch for this worker.
        if instance.endpoint != PROBE
            || instance.namespace != endpoint.component().namespace().name()
            || instance.component != endpoint.component().name()
        {
            return None;
        }
        let id = instance.id();
        let ticket = pending.get(&id)?;
        let router = router.clone();
        Some(async move {
            let healthy =
                tokio::time::timeout(Duration::from_secs(2), probe(&router, instance)).await;
            (id, ticket, matches!(healthy, Ok(Ok(true))))
        })
    });
    let mut results = stream::iter(probes).buffer_unordered(16);
    while let Some((id, ticket, healthy)) = results.next().await {
        if healthy {
            recovered(id, ticket);
        }
    }
}
