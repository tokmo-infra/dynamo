// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual HTTP JSON/SSE boundaries with a scripted, model-independent engine.

use dynamo_llm::protocols::Annotated;
use futures::StreamExt;
use serde_json::{Value, json};
use serial_test::serial;
use std::time::Duration;

#[allow(dead_code)]
#[path = "common/http_harness.rs"]
mod http_harness;
#[path = "common/ports.rs"]
mod ports;
#[allow(dead_code)]
#[path = "common/scripted_chat_engine.rs"]
mod scripted_chat_engine;

use http_harness::{HarnessService, MODEL};
use scripted_chat_engine::Script;

const PATHS: [&str; 3] = ["/v1/chat/completions", "/v1/responses", "/v1/messages"];
const ENV: [(&str, Option<&str>); 2] = [
    ("DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS", Some("0")),
    ("DYN_DISABLE_FRONTEND_NVEXT", None),
];

fn request(path: &str, stream: bool) -> Value {
    let mut body = json!({"model": MODEL, "stream": stream,
        "nvext": {"require_measured_usage": true}});
    if path.ends_with("responses") {
        body["input"] = json!("ping");
        body["store"] = json!(false);
        body["stop"] = json!(["STOP"]);
    } else {
        body["messages"] = json!([{"role":"user","content":"ping"}]);
        body["max_tokens"] = json!(16);
        body[if path.ends_with("messages") {
            "stop_sequences"
        } else {
            "stop"
        }] = json!(["STOP"]);
    }
    body
}

fn script(cached: Value, finish: bool) -> Script {
    let frame = |choices, usage| {
        Annotated::from_data(
            serde_json::from_value(json!({
                "id": "chatcmpl-gateway", "object":"chat.completion.chunk", "created":1,
                "model": MODEL, "choices":choices, "usage":usage
            }))
            .unwrap(),
        )
    };
    let mut frames = vec![frame(
        json!([{"index":0,"delta":{"role":"assistant","content":"ok"},"finish_reason":null}]),
        Value::Null,
    )];
    if finish {
        frames.push(frame(
            json!([{"index":0,"delta":{},"finish_reason":"stop"}]),
            Value::Null,
        ));
    }
    frames.push(frame(
        json!([]),
        json!({"prompt_tokens":10,"completion_tokens":2,
        "total_tokens":12,"prompt_tokens_details":{"cached_tokens":cached}}),
    ));
    frames
}

#[tokio::test]
#[serial]
async fn measured_usage_preserves_known_zero_and_warm_cache_on_all_http_paths() {
    temp_env::async_with_vars(ENV, async {
        for path in PATHS {
            for streaming in [false, true] {
                for cached in [0, 7] {
                    let svc = HarnessService::start([script(json!(cached), true)]).await;
                    let response = svc
                        .client
                        .post(format!("{}{path}", svc.base_url))
                        .json(&request(path, streaming))
                        .send()
                        .await
                        .unwrap();
                    assert!(
                        response.status().is_success(),
                        "{path}: {}",
                        response.status()
                    );
                    let body = response.text().await.unwrap();
                    let value: Value = if streaming {
                        let events = http_harness::parse_json_sse(&body).await.unwrap();
                        if path.ends_with("responses") {
                            events
                                .iter()
                                .find(|e| e.event == "response.completed")
                                .unwrap()
                                .data["response"]
                                .clone()
                        } else if path.ends_with("messages") {
                            let start = events.iter().find(|e| e.event == "message_start").unwrap();
                            assert!(start.data["message"]["usage"].is_null());
                            events
                                .iter()
                                .find(|e| e.event == "message_delta")
                                .unwrap()
                                .data
                                .clone()
                        } else {
                            events
                                .iter()
                                .rev()
                                .find(|e| e.data["usage"].is_object())
                                .unwrap()
                                .data
                                .clone()
                        }
                    } else {
                        serde_json::from_str(&body).unwrap()
                    };
                    let usage = &value["usage"];
                    if path.ends_with("messages") {
                        assert_eq!(usage["input_tokens"], 10 - cached);
                        assert_eq!(usage["cache_read_input_tokens"], cached);
                        assert!(usage.get("cache_creation_input_tokens").is_none());
                    } else if path.ends_with("responses") {
                        assert_eq!(usage["input_tokens"], 10);
                        assert_eq!(usage["input_tokens_details"]["cached_tokens"], cached);
                        assert!(usage["output_tokens_details"]["reasoning_tokens"].is_null());
                    } else {
                        assert_eq!(usage["prompt_tokens"], 10);
                        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], cached);
                    }
                    let seen = svc.engine.take_requests().await;
                    assert_eq!(
                        seen[0].nvext.as_ref().unwrap().require_measured_usage,
                        Some(true)
                    );
                    assert!(seen[0].inner.stream_options.as_ref().unwrap().include_usage);
                    assert_eq!(
                        seen[0].inner.stop.as_ref().and_then(|s| s.strings()),
                        Some(vec!["STOP".to_string()])
                    );
                    svc.shutdown().await;
                }
            }
        }
    })
    .await;
}

#[tokio::test]
#[serial]
async fn missing_invalid_usage_and_bare_eof_never_emit_success() {
    temp_env::async_with_vars(ENV, async {
        for path in PATHS {
            for streaming in [false, true] {
                for (cached, finish) in [(Value::Null, true), (json!(11), true), (json!(0), false)]
                {
                    let svc = HarnessService::start([script(cached.clone(), finish)]).await;
                    let response = svc
                        .client
                        .post(format!("{}{path}", svc.base_url))
                        .json(&request(path, streaming))
                        .send()
                        .await
                        .unwrap();
                    let status = response.status();
                    let body = response.text().await.unwrap();
                    if streaming && status.is_success() {
                        assert!(
                            body.contains("error") || body.contains("response.failed"),
                            "{path}: {body}"
                        );
                        assert!(!body.contains("response.completed"), "{body}");
                        assert!(!body.contains("message_stop"), "{body}");
                        assert!(!body.contains("\"finish_reason\":\"stop\""), "{body}");
                    } else {
                        assert!(status.is_server_error(), "{path} {status}: {body}");
                    }
                    svc.shutdown().await;
                }
            }
        }
    })
    .await;
}

#[tokio::test]
#[serial]
async fn legacy_binding_keeps_its_existing_usage_behavior() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([script(Value::Null, true)]).await;
        let mut body = request("/v1/responses", false);
        body.as_object_mut().unwrap().remove("nvext");
        let response = svc
            .client
            .post(format!("{}/v1/responses", svc.base_url))
            .json(&body)
            .send()
            .await
            .unwrap();
        assert!(response.status().is_success());
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["usage"]["input_tokens_details"]["cached_tokens"], 0);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn measured_streams_deliver_content_before_usage_and_cancel_on_disconnect() {
    temp_env::async_with_vars(ENV, async {
        for path in PATHS {
            let mut frames = script(json!(0), true);
            // P/D can report measured prompt/cache counts on the first decode
            // delta. The gateway can construct public message_start immediately.
            frames[0].data.as_mut().unwrap().inner.usage = frames
                .last()
                .unwrap()
                .data
                .as_ref()
                .unwrap()
                .inner
                .usage
                .clone();
            let (svc, gate) = HarnessService::start_with_gated_tail(frames, 1).await;
            let response = svc
                .client
                .post(format!("{}{path}", svc.base_url))
                .json(&request(path, true))
                .send()
                .await
                .unwrap();
            assert!(response.status().is_success());
            let mut bytes = response.bytes_stream();
            let mut body = String::new();
            tokio::time::timeout(Duration::from_secs(2), async {
                while !body.contains("ok") {
                    body.push_str(
                        std::str::from_utf8(&bytes.next().await.unwrap().unwrap()).unwrap(),
                    );
                }
            })
            .await
            .expect("content must not wait for final usage");
            assert!(!body.contains("response.completed"));
            assert!(!body.contains("message_stop"));
            assert!(!body.contains("[DONE]"));
            if path.ends_with("messages") {
                assert!(body.contains("\"input_tokens\":10"), "{body}");
                assert!(body.contains("\"cache_read_input_tokens\":0"), "{body}");
            }
            let contexts = svc.engine.take_contexts().await;
            drop(bytes);
            tokio::time::timeout(Duration::from_secs(2), contexts[0].killed())
                .await
                .expect("disconnect must reach the backend request context");
            gate.release();
            svc.shutdown().await;
        }
    })
    .await;
}

#[tokio::test]
#[serial]
async fn measured_multichoice_keeps_delta_order_and_length_finish() {
    temp_env::async_with_vars(ENV, async {
        let mut frames = script(json!(0), true);
        let choice = |index, content, finish| {
            serde_json::from_value(json!({
                "index":index,"delta":{"role":"assistant","content":content},"finish_reason":finish
            }))
            .unwrap()
        };
        frames[0].data.as_mut().unwrap().inner.choices =
            vec![choice(0, "a", Value::Null), choice(1, "x", Value::Null)];
        frames[1].data.as_mut().unwrap().inner.choices =
            vec![choice(0, "", json!("stop")), choice(1, "y", Value::Null)];
        let mut end = frames[1].clone();
        end.data.as_mut().unwrap().inner.choices = vec![choice(1, "", json!("length"))];
        frames.insert(2, end);
        for streaming in [false, true] {
            let svc = HarnessService::start([frames.clone()]).await;
            let mut body = request(PATHS[0], streaming);
            body["n"] = json!(2);
            let response = svc
                .client
                .post(format!("{}{}", svc.base_url, PATHS[0]))
                .json(&body)
                .send()
                .await
                .unwrap();
            assert!(response.status().is_success());
            if streaming {
                let events = http_harness::parse_json_sse(&response.text().await.unwrap())
                    .await
                    .unwrap();
                let choices: Vec<_> = events
                    .iter()
                    .filter_map(|e| e.data["choices"].as_array())
                    .flatten()
                    .filter(|c| c["index"] == 1)
                    .collect();
                let text: String = choices
                    .iter()
                    .filter_map(|c| c["delta"]["content"].as_str())
                    .collect();
                assert_eq!(text, "xy");
                assert_eq!(choices.last().unwrap()["finish_reason"], "length");
            } else {
                let value: Value = response.json().await.unwrap();
                let choice = value["choices"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|c| c["index"] == 1)
                    .unwrap();
                assert_eq!(choice["message"]["content"], "xy");
                assert_eq!(choice["finish_reason"], "length");
            }
            svc.shutdown().await;
        }
    })
    .await;
}
