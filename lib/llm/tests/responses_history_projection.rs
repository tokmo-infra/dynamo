// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP regressions for Responses history samples 120–125. The backend is scripted;
//! no historical actions, network searches, or client functions are executed.

use dynamo_llm::protocols::openai::responses::NvCreateResponse;
use dynamo_runtime::config::environment_names::llm::DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS;
use serde_json::{Value, json};
use serial_test::serial;

#[path = "common/http_harness.rs"]
mod http_harness;
#[path = "common/ports.rs"]
mod ports;
#[path = "common/scripted_chat_engine.rs"]
mod scripted_chat_engine;

use http_harness::{HarnessService, MODEL, load_agent_fixture, parse_json_sse};

const ENV: [(&str, Option<&str>); 1] = [(DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("0"))];
const SCREENSHOT: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

fn computer_history() -> Value {
    json!([
        {"type":"reasoning", "id":"rs-computer-1", "summary":[],
         "content":[{"type":"reasoning_text", "text":"需要先截屏再继续"}]},
        {"type":"computer_call", "id":"cc-1", "call_id":"call-computer-1",
         "pending_safety_checks":[], "status":"completed", "action":{"type":"screenshot"}},
        {"type":"computer_call_output", "call_id":"call-computer-1",
         "output":{"type":"computer_screenshot", "image_url":SCREENSHOT},
         "acknowledged_safety_checks":[]}
    ])
}

fn function(name: &str) -> Value {
    json!({"type":"function", "name":name, "strict":false,
           "description":"Create a calendar event", "parameters":{"type":"object",
           "properties":{"title":{"type":"string"}}, "required":["title"]}})
}

fn search_history() -> Value {
    json!([
        {"type":"message", "role":"user", "content":"帮我建一个日程"},
        {"type":"tool_search_call", "call_id":"call_ts_1", "status":"completed",
         "execution":"client", "arguments":{"query":"calendar", "limit":5}},
        {"type":"tool_search_output", "call_id":"call_ts_1", "status":"completed",
         "execution":"client", "tools":[function("create_event")]},
        {"type":"message", "role":"user", "content":"帮我建一个日程，标题是‘周会’，请直接调用工具创建。"}
    ])
}

fn web_history() -> Value {
    json!([
        {"role":"user", "content":"帮我查一下 Qwen API 参考文档的地址，并给出一句话说明。"},
        {"type":"reasoning", "id":"rs-ws-1", "summary":[], "content":[
            {"type":"reasoning_text", "text":"需要先联网搜索 Qwen API 参考文档，再据此回答。"}]},
        {"type":"web_search_call", "id":"ws-call-1", "status":"completed", "action":{
            "type":"search", "queries":["Qwen API reference", "Qwen documentation"], "sources":[
                {"type":"url", "url":"https://help.aliyun.com/zh/model-studio/qwen-api-reference"}
            ]}}
    ])
}

async fn post(svc: &HarnessService, body: Value) -> reqwest::Response {
    svc.client
        .post(format!("{}/v1/responses", svc.base_url))
        .json(&body)
        .send()
        .await
        .unwrap()
}

async fn completed(response: reqwest::Response, stream: bool) -> Value {
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let body = if stream {
        let events = parse_json_sse(&response.text().await.unwrap())
            .await
            .unwrap();
        assert!(events.iter().all(|event| event.event != "response.failed"));
        events
            .iter()
            .find(|event| event.event == "response.completed")
            .unwrap()
            .data["response"]
            .clone()
    } else {
        response.json::<Value>().await.unwrap()
    };
    assert_eq!(body["status"], "completed");
    body
}

#[tokio::test]
#[serial]
async fn screenshot_and_web_history_reach_chat_as_context_for_both_transports() {
    temp_env::async_with_vars(ENV, async {
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc =
            HarnessService::start([script.clone(), script.clone(), script.clone(), script]).await;
        for stream in [false, true] {
            for input in [computer_history(), web_history()] {
                let out = completed(
                    post(&svc, json!({"model":MODEL, "input":input, "stream":stream})).await,
                    stream,
                )
                .await;
                assert!(out["output"].as_array().unwrap().iter().all(|item| {
                    matches!(item["type"].as_str(), Some("message" | "reasoning"))
                }));
            }
        }
        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 4);
        for pair in requests.chunks_exact(2) {
            for request in pair {
                assert!(request.inner.tools.is_none());
                let messages = serde_json::to_value(&request.inner.messages).unwrap();
                assert!(
                    messages
                        .as_array()
                        .unwrap()
                        .iter()
                        .all(|msg| msg["tool_calls"].is_null())
                );
            }
            let computer = serde_json::to_value(&pair[0].inner.messages).unwrap();
            assert_eq!(computer[0]["role"], "assistant");
            assert!(
                computer[0]["content"]
                    .as_str()
                    .unwrap()
                    .contains("\"type\":\"screenshot\"")
            );
            assert_eq!(computer[0]["reasoning_content"], "需要先截屏再继续");
            assert_eq!(computer[1]["role"], "user");
            assert!(
                computer[1]["content"][0]["text"]
                    .as_str()
                    .unwrap()
                    .contains("call-computer-1")
            );
            assert_eq!(computer[1]["content"][1]["image_url"]["url"], SCREENSHOT);

            let web = serde_json::to_value(&pair[1].inner.messages).unwrap();
            assert_eq!(web[0]["role"], "user");
            assert_eq!(web[1]["role"], "assistant");
            assert_eq!(web[2]["role"], "user");
            let context = web[2]["content"].as_str().unwrap();
            for s in [
                "unverified",
                "ws-call-1",
                "Qwen API reference",
                "Qwen documentation",
                "https://help.aliyun.com/",
            ] {
                assert!(context.contains(s));
            }
        }
        svc.shutdown().await;
    })
    .await;
}

#[test]
fn plural_and_singular_search_actions_have_faithful_request_round_trips() {
    for action in [
        web_history()[2]["action"].clone(),
        json!({"type":"search", "query":"calendar"}),
    ] {
        let input =
            json!([{"type":"web_search_call", "id":"ws-1", "action":action, "status":"completed"}]);
        let request: NvCreateResponse =
            serde_json::from_value(json!({"model":MODEL, "input":input})).unwrap();
        let serialized = serde_json::to_value(request).unwrap();
        assert_eq!(serialized["input"][0]["action"]["query"], action["query"]);
        assert_eq!(
            serialized["input"][0]["action"]["queries"],
            action["queries"]
        );
        assert_eq!(
            serialized["input"][0]["action"]["sources"],
            action["sources"]
        );
    }
    let mut bad = web_history();
    bad[2]["action"]["queries"] = json!([1]);
    assert!(
        serde_json::from_value::<NvCreateResponse>(json!({"model":MODEL, "input":bad})).is_err()
    );
}

#[tokio::test]
#[serial]
async fn matched_client_search_loads_the_schema_and_decodes_a_fresh_call() {
    temp_env::async_with_vars(ENV, async {
        let mut script = load_agent_fixture("fragmented-tool.sse").await.unwrap();
        for event in &mut script {
            if let Some(data) = &mut event.data {
                for choice in &mut data.inner.choices {
                    for call in choice.delta.tool_calls.iter_mut().flatten() {
                        if let Some(fun) = &mut call.function {
                            if fun.name.is_some() {
                                fun.name = Some("function__create_event".into());
                                fun.arguments = Some(r#"{"title":"周会"}"#.into());
                            } else {
                                fun.arguments = None;
                            }
                        }
                    }
                }
            }
        }
        let svc = HarnessService::start([script.clone(), script]).await;
        for stream in [false, true] {
            let mut input = search_history();
            input.as_array_mut().unwrap().splice(0..0, [
                json!({"type":"function_call", "name":"create_event", "namespace":"old", "call_id":"past", "arguments":"{}"}),
                json!({"type":"function_call_output", "call_id":"past", "output":"ok"}),
            ]);
            let out = completed(post(&svc, json!({"model":MODEL, "input":input, "stream":stream,
                "tool_choice":{"type":"allowed_tools", "mode":"required", "tools":[{"type":"function", "name":"create_event"}]}
            })).await, stream).await;
            let calls: Vec<_> = out["output"].as_array().unwrap().iter().filter(|item| item["type"] == "function_call").collect();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0]["name"], "create_event");
            assert!(calls[0]["namespace"].is_null());
            assert_ne!(calls[0]["call_id"], "call_ts_1");
            assert_eq!(serde_json::from_str::<Value>(calls[0]["arguments"].as_str().unwrap()).unwrap(), json!({"title":"周会"}));
        }
        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 2);
        for request in requests {
            let tools = serde_json::to_value(request.inner.tools.unwrap()).unwrap();
            assert_eq!(tools.as_array().unwrap().len(), 1);
            assert_eq!(tools[0]["function"]["name"], "function__create_event");
            assert_eq!(tools[0]["function"]["parameters"], function("create_event")["parameters"]);
            let messages = serde_json::to_value(request.inner.messages).unwrap();
            assert_eq!(messages[2]["role"], "user");
            assert_eq!(messages[3]["role"], "assistant");
            assert!(messages[3]["tool_calls"].is_null());
            let history = messages[3]["content"].as_str().unwrap();
            assert!(history.contains("calendar") && history.contains("call_ts_1"));
            assert_eq!(messages[4]["role"], "user");
            let result = messages[4]["content"].as_str().unwrap();
            assert!(result.contains("tool_search_output") && result.contains("call_ts_1"));
            assert_eq!(messages[5]["role"], "user");
        }
        svc.shutdown().await;
    }).await;
}

#[tokio::test]
#[serial]
async fn invalid_history_cannot_load_tools_or_submit_media() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        for stream in [false, true] {
            let mut cases = Vec::new();
            let mut mismatch = computer_history();
            mismatch[2]["call_id"] = json!("other");
            cases.push(mismatch);
            let mut wrong_type = computer_history();
            wrong_type[2] = json!({"type":"tool_search_output", "execution":"server",
                "call_id":"call-computer-1", "tools":[]});
            cases.push(wrong_type);
            let mut checks = computer_history();
            checks[1]["pending_safety_checks"] = json!([{"id":"check1"}]);
            checks[2]["acknowledged_safety_checks"] = json!([{"id":"check1"}]);
            cases.push(checks);
            let mut stale = search_history();
            stale.as_array_mut().unwrap().insert(2, json!({"role":"user", "content":"new turn"}));
            cases.push(stale);
            let mut reversed = search_history();
            reversed.as_array_mut().unwrap().swap(1, 2);
            cases.push(reversed);
            let mut dup = search_history();
            let duplicate = dup[2].clone();
            dup.as_array_mut().unwrap().insert(3, duplicate);
            cases.push(dup);
            let mut wrong_execution = search_history();
            wrong_execution[1]["execution"] = json!("server");
            cases.push(wrong_execution);
            let mut incomplete = search_history();
            incomplete[2]["status"] = json!("incomplete");
            cases.push(incomplete);
            let mut hosted_tool = search_history();
            hosted_tool[2]["tools"] = json!([{"type":"web_search"}]);
            cases.push(hosted_tool);
            let mut invalid_schema = search_history();
            invalid_schema[2]["tools"][0]["parameters"] = json!(["not an object"]);
            cases.push(invalid_schema);
            for input in cases {
                let response = post(&svc, json!({"model":MODEL, "input":input, "stream":stream})).await;
                assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST, "{input}");
            }
            let response = post(&svc, json!({"model":MODEL, "input":search_history(), "stream":stream,
                "tools":[{"type":"function", "name":"create_event", "description":"different schema"}]
            })).await;
            assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    }).await;
}

#[tokio::test]
#[serial]
async fn screenshot_sources_and_size_are_checked_before_backend_dispatch() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let oversized = format!(
            "data:image/png;base64,{}AAA=",
            "AAAA".repeat((4 * 1024 * 1024) / 3)
        );
        for stream in [false, true] {
            for (source, error_fragment) in [
                (
                    json!({"image_url":"https://example.invalid/screenshot.png"}),
                    "inline base64 image data URL",
                ),
                (
                    json!({"file_id":"file-screenshot"}),
                    "does not support file_id",
                ),
                (
                    json!({"file_id":"file-screenshot", "image_url":SCREENSHOT}),
                    "does not support file_id",
                ),
                (
                    json!({"image_url":"data:image/png;base64,AB=="}),
                    "invalid base64",
                ),
                (json!({"image_url":oversized}), "4 MiB decoded size limit"),
            ] {
                let mut input = computer_history();
                input[2]["output"] = source;
                input[2]["output"]["type"] = json!("computer_screenshot");
                let response =
                    post(&svc, json!({"model":MODEL,"input":input,"stream":stream})).await;
                assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
                let error = response.json::<Value>().await.unwrap();
                assert!(
                    error["message"].as_str().unwrap().contains(error_fragment),
                    "{error}"
                );
            }
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn none_allowlist_and_server_history_do_not_expose_discovered_tools() {
    temp_env::async_with_vars(ENV, async {
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start([script.clone(), script.clone(), script]).await;
        for (stream, policy, server) in [
            (false, json!("none"), false),
            (true, json!({"type":"allowed_tools", "mode":"auto", "tools":[{"type":"function", "name":"explicit"}]}), false),
            (false, json!("auto"), true),
        ] {
            let mut input = search_history();
            if server {
                input[1]["execution"] = json!("server");
                input[2]["execution"] = json!("server");
            }
            completed(post(&svc, json!({"model":MODEL, "input":input, "stream":stream,
                "tools":[function("explicit")], "tool_choice":policy})).await, stream).await;
        }
        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 3);
        for request in requests {
            let names: Vec<_> = request.inner.tools.unwrap_or_default().into_iter().map(|tool| tool.function.name).collect();
            assert!(names.iter().all(|name| name == "explicit"));
        }
        svc.shutdown().await;
    }).await;
}
