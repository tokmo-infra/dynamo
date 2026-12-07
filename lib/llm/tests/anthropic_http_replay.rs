// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Full-HTTP integration coverage for the Anthropic Messages compatibility surface.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use dynamo_llm::http::service::metrics::{Endpoint, ErrorType, RequestType, Status};
use dynamo_llm::protocols::Annotated;
use dynamo_protocols::types::{
    ChatCompletionRequestAssistantMessageContent, ChatCompletionRequestMessage,
    ChatCompletionRequestToolMessageContent, ChatCompletionRequestUserMessageContent,
};
use dynamo_runtime::config::environment_names::llm::{
    DYN_ENABLE_ANTHROPIC_API, DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS,
};
use futures::StreamExt;
use serde_json::{Value, json};
use serial_test::serial;

#[path = "common/http_harness.rs"]
mod http_harness;
#[path = "common/ports.rs"]
mod ports;
#[path = "common/scripted_chat_engine.rs"]
mod scripted_chat_engine;

use http_harness::{
    HarnessService, IncrementalSseParser, JsonSseEvent, MODEL, canonicalize, load_agent_fixture,
    parse_json_sse,
};
use scripted_chat_engine::{Script, ScriptedChatEngine};

const ENV: [(&str, Option<&str>); 2] = [
    (DYN_ENABLE_ANTHROPIC_API, Some("1")),
    (DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("0")),
];

fn user_text(
    request: &dynamo_llm::protocols::openai::chat_completions::NvCreateChatCompletionRequest,
) -> &str {
    match &request.inner.messages[..] {
        [ChatCompletionRequestMessage::User(user)] => match &user.content {
            ChatCompletionRequestUserMessageContent::Text(text) => text,
            other => panic!("expected text user content, got {other:?}"),
        },
        other => panic!("expected one translated user message, got {other:#?}"),
    }
}

async fn post_messages(svc: &HarnessService, body: &Value) -> reqwest::Response {
    svc.client
        .post(format!("{}/v1/messages", svc.base_url))
        .json(body)
        .send()
        .await
        .expect("POST /v1/messages failed")
}

async fn count_tokens(svc: &HarnessService, body: &Value) -> Value {
    let response = svc
        .client
        .post(format!("{}/v1/messages/count_tokens", svc.base_url))
        .json(body)
        .send()
        .await
        .expect("POST /v1/messages/count_tokens failed");
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    response.json().await.unwrap()
}

fn tool(name: &str) -> Value {
    json!({
        "name": name,
        "description": "test tool",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"]
        }
    })
}

fn replay_chunks(deltas: impl IntoIterator<Item = Value>, finish_reason: &str) -> Script {
    let chunk = |choices: Value, usage: Value| {
        Annotated::from_data(
            serde_json::from_value(json!({
                "id": "chatcmpl-ds41-replay", "object": "chat.completion.chunk", "created": 1,
                "model": MODEL, "choices": choices, "usage": usage,
            }))
            .unwrap(),
        )
    };
    deltas
        .into_iter()
        .map(|delta| chunk(json!([{"index": 0, "delta": delta}]), Value::Null))
        .chain([
            chunk(
                json!([{"index": 0, "delta": {}, "finish_reason": finish_reason}]),
                Value::Null,
            ),
            chunk(
                json!([]),
                json!({"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11,
                "prompt_tokens_details": {"cached_tokens": 0}}),
            ),
        ])
        .collect()
}

fn tool_call(index: usize, name: &str, arguments: &str) -> Value {
    json!({"index": index, "id": format!("call_{index}"), "type": "function",
        "function": {"name": name, "arguments": arguments}})
}

fn assert_message_lifecycle(events: &[JsonSseEvent], reason: &str) {
    let first = events.first().expect("missing message_start");
    assert_eq!(first.event, "message_start");
    let message = &first.data["message"];
    assert!(message["id"].as_str().is_some_and(|id| !id.is_empty()));
    assert_eq!(message["type"], "message");
    assert_eq!(message["role"], "assistant");
    assert_eq!(message["model"], MODEL);
    assert_eq!(message["content"], json!([]));
    assert!(message["usage"]["input_tokens"].is_number());

    let mut open = None;
    let mut next = 0;
    let mut finished = false;
    for event in &events[1..events.len() - 1] {
        let index = event.data["index"].as_u64();
        assert!(!finished, "event after message_delta: {event:?}");
        match event.event.as_str() {
            "content_block_start" => {
                assert_eq!(open, None, "previous block is still open: {event:?}");
                assert_eq!(index, Some(next));
                open = index;
                next += 1;
            }
            "content_block_delta" | "content_block_stop" => {
                assert!(open.is_some());
                assert_eq!(index, open);
                if event.event == "content_block_stop" {
                    open = None;
                }
            }
            "message_delta" => {
                assert_eq!(open, None);
                assert_eq!(event.data["delta"]["stop_reason"], reason);
                assert!(event.data["usage"]["output_tokens"].is_number());
                finished = true;
            }
            "ping" => {}
            other => panic!("unexpected Anthropic event {other}"),
        }
    }
    assert!(finished, "missing message_delta");
    assert_eq!(events.last().unwrap().event, "message_stop");
}

#[tokio::test]
#[serial]
async fn ds41_032_max_tokens_one_starts_the_message_before_thinking() {
    temp_env::async_with_vars(ENV, async {
        let svc =
            HarnessService::start([replay_chunks([json!({"reasoning_content":"我"})], "length")])
                .await;
        let response = post_messages(
            &svc,
            &json!({
                "model": MODEL, "max_tokens": 1, "stream": true,
                "messages": [{"role": "user", "content": "详细介绍云计算架构设计。"}]
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let events = parse_json_sse(&response.text().await.unwrap())
            .await
            .unwrap();
        assert_message_lifecycle(&events, "max_tokens");
        assert_eq!(events[1].data["content_block"]["type"], "thinking");
        assert_eq!(
            svc.engine.take_requests().await[0]
                .inner
                .max_completion_tokens,
            Some(1)
        );
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn ds41_033_to_036_parallel_tool_blocks_close_in_order() {
    temp_env::async_with_vars(ENV, async {
        let city_calls = [
            ("get_weather", r#"{"city":"北京"}"#),
            ("get_weather", r#"{"city":"上海"}"#),
            ("get_weather", r#"{"city":"广州"}"#),
        ];
        let mixed_calls = [
            ("get_weather", r#"{"city":"深圳"}"#),
            ("get_time", r#"{"timezone":"Asia/Shanghai"}"#),
        ];
        let auto = json!({"type": "auto", "disable_parallel_tool_use": false});
        // Backend fixtures reproduce the reported block shapes, including
        // multiple tool identities in one Chat chunk and interleaved fragments.
        for (case, lead, choice, calls, include_time_tool) in [
            (
                "033 combo.parallel_default",
                2,
                auto.clone(),
                city_calls.as_slice(),
                true,
            ),
            (
                "034 tools.parallel",
                0,
                json!({"type":"any"}),
                mixed_calls.as_slice(),
                true,
            ),
            (
                "035 tool_choice.auto_parallel_default",
                2,
                auto,
                city_calls.as_slice(),
                false,
            ),
            (
                "036 tools.multiple",
                1,
                Value::Null,
                mixed_calls.as_slice(),
                true,
            ),
        ] {
            let mut deltas = Vec::new();
            if lead == 2 {
                deltas.push(json!({"reasoning_content": "I should use the tools."}));
            }
            if lead > 0 {
                deltas.push(json!({"content": "I'll check."}));
            }
            let starts: Vec<_> = calls
                .iter()
                .enumerate()
                .map(|(index, (name, _))| tool_call(index, name, "{"))
                .collect();
            deltas.push(json!({"tool_calls": starts}));
            for (index, (_, arguments)) in calls.iter().enumerate().rev() {
                deltas.push(json!({"tool_calls": [{"index": index,
                    "function": {"arguments": &arguments[1..]}}]}));
            }
            let svc = HarnessService::start([replay_chunks(deltas, "tool_calls")]).await;
            let mut tools = vec![tool("get_weather")];
            if include_time_tool {
                tools.push(tool("get_time"));
            }
            let response = post_messages(
                &svc,
                &json!({"model": MODEL, "max_tokens": 16384,
                    "stream": true, "tool_choice": choice, "tools": tools,
                    "messages": [{"role": "user", "content": "Use the tools in parallel."}]
                }),
            )
            .await;
            assert_eq!(response.status(), reqwest::StatusCode::OK, "{case}");
            let events = parse_json_sse(&response.text().await.unwrap())
                .await
                .unwrap();
            assert_message_lifecycle(&events, "tool_use");
            let blocks: Vec<_> = events
                .iter()
                .filter(|event| event.event == "content_block_start")
                .map(|event| &event.data["content_block"])
                .collect();
            assert_eq!(blocks.len(), lead + calls.len(), "{case}");
            for (index, (name, arguments)) in calls.iter().enumerate() {
                let block = lead + index;
                assert_eq!(blocks[block]["type"], "tool_use", "{case}");
                assert_eq!(blocks[block]["name"], *name, "{case}");
                let combined: String = events
                    .iter()
                    .filter(|event| {
                        event.data["index"] == block as u64
                            && event.data["delta"]["type"] == "input_json_delta"
                    })
                    .map(|event| event.data["delta"]["partial_json"].as_str().unwrap())
                    .collect();
                assert_eq!(combined, *arguments, "{case}");
            }
            svc.shutdown().await;
        }
    })
    .await;
}

#[tokio::test]
#[serial]
async fn ds41_037_deferred_tools_are_hidden_until_referenced() {
    temp_env::async_with_vars(ENV, async {
        let scripted = replay_chunks(
            [json!({"tool_calls": [tool_call(0, "get_weather",
            r#"{"city":"深圳"}"#)]})],
            "tool_calls",
        );
        let svc = HarnessService::start([
            scripted.clone(),
            scripted.clone(),
            scripted.clone(),
            scripted,
        ])
        .await;
        let mut weather = tool("get_weather");
        weather["defer_loading"] = Value::Bool(true);
        let mut other = tool("get_time");
        other["defer_loading"] = Value::Bool(true);
        let mut ping = tool("ping");
        ping["defer_loading"] = Value::Bool(false);
        let initial = json!([{"role":"user", "content":"深圳今天天气怎么样？"}]);
        let discovered = json!([
            initial[0].clone(),
            {"role":"assistant", "content":[
                {"type":"tool_use", "id":"toolu_search", "name":"ping", "input":{"path":"/search"}},
                {"type":"tool_use", "id":"toolu_ping", "name":"ping", "input":{"path":"/"}}
            ]},
            {"role":"user", "content":[
                {"type":"tool_result", "tool_use_id":"toolu_ping", "content":"pong"},
                {"type":"tool_result", "tool_use_id":"toolu_search", "content":[
                    {"type":"tool_reference", "tool_name":"get_weather"}
                ]}
            ]},
            {"role":"assistant", "content":"Tool found."},
            {"role":"user", "content":"Now check the weather."}
        ]);
        for stream in [false, true] {
            for (messages, visible) in [(&initial, false), (&discovered, true)] {
                let response = post_messages(
                    &svc,
                    &json!({"model": MODEL, "max_tokens": 512,
                    "stream": stream, "messages": messages, "tools": [ping, weather, other]}),
                )
                .await;
                let status = response.status();
                let text = response.text().await.unwrap();
                assert_eq!(status, reqwest::StatusCode::OK, "{text}");
                let reason = if visible { "tool_use" } else { "end_turn" };
                let blocks = if stream {
                    let events = parse_json_sse(&text).await.unwrap();
                    assert_message_lifecycle(&events, reason);
                    events
                        .into_iter()
                        .filter(|e| e.event == "content_block_start")
                        .map(|e| e.data["content_block"].clone())
                        .collect::<Vec<_>>()
                } else {
                    let body: Value = serde_json::from_str(&text).unwrap();
                    assert_eq!(body["stop_reason"], reason);
                    body["content"].as_array().unwrap().clone()
                };
                let names: Vec<_> = blocks
                    .iter()
                    .filter(|b| b["type"] == "tool_use")
                    .map(|b| b["name"].as_str().unwrap())
                    .collect();
                assert_eq!(names, if visible { vec!["get_weather"] } else { vec![] });
                let requests = svc.engine.take_requests().await;
                assert_eq!(requests.len(), 1);
                let passed_names: Vec<_> = requests[0]
                    .inner
                    .tools
                    .as_deref()
                    .unwrap()
                    .iter()
                    .map(|t| t.function.name.as_str())
                    .collect();
                assert_eq!(
                    passed_names,
                    if visible {
                        vec!["ping", "get_weather"]
                    } else {
                        vec!["ping"]
                    }
                );
                if visible {
                    assert!(matches!(
                        &requests[0].inner.messages[3],
                        ChatCompletionRequestMessage::Tool(result)
                            if result.tool_call_id == "toolu_search"
                                && matches!(&result.content,
                                    ChatCompletionRequestToolMessageContent::Text(text)
                                        if text.contains("Available tool: get_weather"))
                    ));
                }
            }
        }
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn deferred_tool_validation_rejects_unpaired_consumed_and_unknown_references() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let mut hidden = tool("hidden");
        hidden["defer_loading"] = Value::Bool(true);
        let body = json!({"model": MODEL, "max_tokens": 32, "tools": [tool("ping"), hidden],
            "messages": [{"role":"user", "content":"ping"}]});
        let mut forced = body.clone();
        forced["tool_choice"] = json!({"type":"tool", "name":"hidden"});
        let user = &body["messages"][0];
        let assistant = json!({"role":"assistant", "content":[
            {"type":"tool_use", "id":"toolu_search", "name":"ping", "input":{}}
        ]});
        let reference = |id: &str, name: &str| json!({"type":"tool_result", "tool_use_id":id,
            "content":[{"type":"tool_reference", "tool_name":name}]});
        let result = |blocks: Vec<Value>| json!({"role":"user", "content":blocks});
        let with_history = |messages: Value| {
            let mut request = body.clone();
            request["messages"] = messages;
            request
        };
        let valid_result = result(vec![reference("toolu_search", "hidden")]);
        let unknown = with_history(json!([user, assistant,
            result(vec![reference("toolu_search", "missing")])]));
        let orphan = with_history(json!([valid_result, assistant]));
        let wrong_id = with_history(json!([user, assistant,
            result(vec![reference("toolu_other", "hidden")])]));
        let stale = with_history(json!([user, assistant, user, valid_result]));
        let after_text = with_history(json!([user, assistant, result(vec![
            json!({"type":"text", "text":"first"}), reference("toolu_search", "hidden")
        ])]));
        let duplicate = with_history(json!([user, assistant, result(vec![
            json!({"type":"tool_result", "tool_use_id":"toolu_search", "content":"already answered"}),
            reference("toolu_search", "hidden")
        ])]));
        let reused_id = with_history(json!([user, assistant, valid_result, assistant, valid_result]));
        let mut failed_result = reference("toolu_search", "hidden");
        failed_result["is_error"] = json!(true);
        let failed = with_history(json!([user, assistant, result(vec![failed_result])]));
        let mut malformed = body.clone();
        malformed["tools"][1]["defer_loading"] = json!("true");
        for (request, expected) in [
            (forced, "is not available"),
            (unknown, "not defined in tools"),
            (orphan, "unconsumed tool_use"),
            (wrong_id, "unconsumed tool_use"),
            (stale, "unconsumed tool_use"),
            (after_text, "unconsumed tool_use"),
            (duplicate, "unconsumed tool_use"),
            (reused_id, "unconsumed tool_use"),
            (failed, "an error result cannot load"),
            (malformed, "defer_loading"),
        ] {
            let response = post_messages(&svc, &request).await;
            assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
            let error: Value = response.json().await.unwrap();
            assert_eq!(error["error"]["type"], "invalid_request_error");
            assert!(error["error"]["message"].as_str().unwrap().contains(expected), "{error}");
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    }).await;
}

#[tokio::test]
#[serial]
async fn hidden_calls_do_not_take_the_visible_tool_slot() {
    temp_env::async_with_vars(ENV, async {
        let script = replay_chunks(
            [
                json!({"tool_calls": [tool_call(0, "hidden", r#"{"path":"/private"}"#)]}),
                json!({"tool_calls": [tool_call(1, "ping", r#"{"path":"/a"}"#)]}),
                json!({"tool_calls": [tool_call(2, "ping", r#"{"path":"/b"}"#)]}),
            ],
            "tool_calls",
        );
        let svc =
            HarnessService::start([script.clone(), script.clone(), script.clone(), script]).await;
        let mut hidden = tool("hidden");
        hidden["defer_loading"] = json!(true);
        for stream in [false, true] {
            for disable_parallel in [false, true] {
                let response = post_messages(&svc, &json!({
                    "model": MODEL, "max_tokens": 128, "stream": stream,
                    "tool_choice": {"type":"auto", "disable_parallel_tool_use": disable_parallel},
                    "tools": [tool("ping"), hidden],
                    "messages": [{"role":"user", "content":"Ping /a and /b."}]
                })).await;
                assert_eq!(response.status(), reqwest::StatusCode::OK);
                let mut blocks = response_blocks(response, stream, "tool_use").await;
                for block in &mut blocks {
                    let id = block.as_object_mut().unwrap().remove("id").unwrap();
                    assert!(id.as_str().unwrap().starts_with("toolu_"));
                }
                let first = json!({"type":"tool_use", "name":"ping", "input":{"path":"/a"}});
                let second = json!({"type":"tool_use", "name":"ping", "input":{"path":"/b"}});
                let expected = if disable_parallel {
                    vec![first]
                } else {
                    vec![first, second]
                };
                assert_eq!(
                    blocks, expected,
                    "stream={stream}, disable_parallel={disable_parallel}"
                );
            }
        }
        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 4);
        for (request, parallel) in requests.iter().zip([true, false, true, false]) {
            assert_eq!(request.inner.parallel_tool_calls, Some(parallel));
        }
        svc.shutdown().await;
    })
    .await;
}

async fn response_blocks(response: reqwest::Response, stream: bool, reason: &str) -> Vec<Value> {
    if !stream {
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["stop_reason"], reason);
        return body["content"].as_array().unwrap().clone();
    }
    let events = parse_json_sse(&response.text().await.unwrap())
        .await
        .unwrap();
    assert_message_lifecycle(&events, reason);
    let mut blocks = Vec::new();
    let mut fragments = String::new();
    for event in events {
        match event.event.as_str() {
            "content_block_start" => {
                blocks.push(event.data["content_block"].clone());
                fragments.clear();
            }
            "content_block_delta" => {
                let delta = &event.data["delta"];
                match delta["type"].as_str().unwrap() {
                    "input_json_delta" => {
                        fragments.push_str(delta["partial_json"].as_str().unwrap())
                    }
                    "text_delta" => fragments.push_str(delta["text"].as_str().unwrap()),
                    other => panic!("unexpected delta {other}"),
                }
            }
            "content_block_stop" => {
                let block = blocks.last_mut().unwrap();
                if block["type"] == "tool_use" && !fragments.is_empty() {
                    block["input"] = serde_json::from_str(&fragments).unwrap();
                } else if block["type"] == "text" {
                    block["text"] = json!(fragments);
                }
            }
            _ => {}
        }
    }
    blocks
}

#[tokio::test]
#[serial]
async fn hidden_only_response_can_be_replayed_as_assistant_history() {
    temp_env::async_with_vars(ENV, async {
        let hidden_only = replay_chunks([
            json!({"tool_calls": [tool_call(0, "hidden", r#"{"path":"/private"}"#)]}),
        ], "tool_calls");
        let answer = replay_chunks([json!({"content":"Pong."})], "stop");
        let svc = HarnessService::start([hidden_only.clone(), answer.clone(), hidden_only, answer]).await;
        let mut hidden = tool("hidden");
        hidden["defer_loading"] = json!(true);
        let mut prior_text = None;
        for stream in [false, true] {
            let mut body = json!({"model": MODEL, "max_tokens": 128, "stream": stream,
                "tools": [tool("ping"), hidden],
                "messages": [{"role":"user", "content":"Ping."}]});
            let response = post_messages(&svc, &body).await;
            assert_eq!(response.status(), reqwest::StatusCode::OK);
            let blocks = response_blocks(response, stream, "end_turn").await;
            assert_eq!(blocks.len(), 1);
            assert_eq!(blocks[0]["type"], "text");
            let text = blocks[0]["text"].as_str().unwrap();
            assert!(!text.trim().is_empty());
            assert!(!text.contains("hidden") && !text.contains("/private"));
            assert_eq!(prior_text.get_or_insert_with(|| text.to_owned()).as_str(), text);

            body["stream"] = json!(false);
            body["messages"] = json!([body["messages"][0],
                {"role":"assistant", "content":blocks},
                {"role":"user", "content":"Try again."}]);
            let continued = post_messages(&svc, &body).await;
            assert_eq!(continued.status(), reqwest::StatusCode::OK);
            assert_eq!(continued.json::<Value>().await.unwrap()["content"][0]["text"], "Pong.");
            let requests = svc.engine.take_requests().await;
            assert!(matches!(&requests[1].inner.messages[1],
                ChatCompletionRequestMessage::Assistant(assistant)
                    if assistant.tool_calls.is_none() && matches!(&assistant.content,
                        Some(ChatCompletionRequestAssistantMessageContent::Text(content)) if content == text)));
        }
        svc.shutdown().await;
    }).await;
}

#[tokio::test]
#[serial]
async fn unary_text_baseline() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([load_agent_fixture("text.sse").await.unwrap()]).await;
        let response = post_messages(
            &svc,
            &json!({
                "model": MODEL,
                "max_tokens": 64,
                "stream": false,
                "messages": [{"role": "user", "content": "ping"}]
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        insta::assert_json_snapshot!("anthropic_unary_text", canonicalize(body));

        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 1);
        assert_eq!(user_text(&requests[0]), "ping");
        assert_eq!(requests[0].inner.max_completion_tokens, Some(64));
        assert_eq!(requests[0].inner.stream, Some(true));
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn streaming_graceful_stop_drains_tail_and_kill_terminates() {
    temp_env::async_with_vars(ENV, async {
        for kill_after_stop in [false, true] {
            let script = load_agent_fixture("text.sse").await.unwrap();
            let svc = HarnessService::start_with_engine(Arc::new(
                ScriptedChatEngine::with_interrupted_tail(script, 1, kill_after_stop),
            ))
            .await;
            let response = post_messages(
                &svc,
                &json!({
                    "model": MODEL,
                    "max_tokens": 64,
                    "stream": true,
                    "messages": [{"role": "user", "content": "ping"}]
                }),
            )
            .await;
            assert_eq!(response.status(), reqwest::StatusCode::OK);
            let raw = tokio::time::timeout(Duration::from_secs(2), response.text())
                .await
                .expect("Messages stream must reach EOF after stop or kill")
                .unwrap();

            assert_eq!(raw.matches("event: message_stop\n").count(), 1);
            assert_eq!(raw.matches("event: message_delta\n").count(), 1);
            if kill_after_stop {
                // Best-effort finalizers still drain on kill, but it must not
                // be recorded (or signaled with [DONE]) as successful completion.
                assert!(!raw.contains("data: [DONE]"));
            } else {
                assert_eq!(raw.matches("data: [DONE]").count(), 1);
                let events = parse_json_sse(&raw).await.unwrap();
                insta::assert_json_snapshot!(
                    "anthropic_streaming_text",
                    canonicalize(serde_json::to_value(events).unwrap())
                );
            }
            let (status, error) = if kill_after_stop {
                (Status::Error, ErrorType::Cancelled)
            } else {
                (Status::Success, ErrorType::None)
            };
            assert_eq!(svc.metrics.get_inflight_count(MODEL), 0);
            assert_eq!(
                svc.metrics.get_request_counter(
                    MODEL,
                    &Endpoint::AnthropicMessages,
                    &RequestType::Stream,
                    &status,
                    &error,
                ),
                1
            );
            svc.shutdown().await;
        }
    })
    .await;
}

#[tokio::test]
#[serial]
async fn streaming_text_baseline() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([load_agent_fixture("text.sse").await.unwrap()]).await;
        let response = post_messages(
            &svc,
            &json!({
                "model": MODEL,
                "max_tokens": 64,
                "stream": true,
                "messages": [{"role": "user", "content": "ping"}]
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let raw = response.text().await.unwrap();
        assert_eq!(raw.matches("data: [DONE]").count(), 1);
        let events = parse_json_sse(&raw).await.unwrap();
        insta::assert_json_snapshot!(
            "anthropic_streaming_text",
            canonicalize(serde_json::to_value(events).unwrap())
        );

        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn fragmented_tool_arguments_close_after_all_deltas() {
    temp_env::async_with_vars(ENV, async {
        let svc =
            HarnessService::start([load_agent_fixture("fragmented-tool.sse").await.unwrap()]).await;
        let response = post_messages(
            &svc,
            &json!({
                "model": MODEL,
                "max_tokens": 128,
                "stream": true,
                "tools": [tool("list_directory")],
                "messages": [{"role": "user", "content": "List /tmp"}]
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let events = parse_json_sse(&response.text().await.unwrap())
            .await
            .unwrap();

        let start = events
            .iter()
            .find(|event| event.event == "content_block_start")
            .expect("missing tool block start");
        let block_id = start.data["content_block"]["id"].as_str().unwrap();
        assert!(
            block_id.starts_with("toolu_") && block_id.len() > "toolu_".len(),
            "streamed tool_use id must be Anthropic-native, got {block_id:?}"
        );
        assert_eq!(start.data["content_block"]["name"], "list_directory");

        let deltas: Vec<_> = events
            .iter()
            .enumerate()
            .filter(|(_, event)| {
                event.event == "content_block_delta"
                    && event.data["delta"]["type"] == "input_json_delta"
            })
            .map(|(index, event)| (index, event.data["delta"]["partial_json"].as_str().unwrap()))
            .collect();
        assert_eq!(
            deltas.iter().map(|(_, part)| *part).collect::<String>(),
            r#"{"path":"/tmp"}"#
        );
        let stop_positions: Vec<_> = events
            .iter()
            .enumerate()
            .filter(|(_, event)| event.event == "content_block_stop")
            .map(|(index, _)| index)
            .collect();
        assert_eq!(stop_positions.len(), 1);
        assert!(stop_positions[0] > deltas.last().unwrap().0);
        assert_eq!(
            events
                .iter()
                .find(|event| event.event == "message_delta")
                .unwrap()
                .data["delta"]["stop_reason"],
            "tool_use"
        );

        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn finish_signal_publishes_tool_block_before_usage_tail() {
    temp_env::async_with_vars(ENV, async {
        let script = load_agent_fixture("fragmented-tool.sse").await.unwrap();
        let split_at = script
            .iter()
            .position(|chunk| {
                chunk
                    .data
                    .as_ref()
                    .is_some_and(|data| data.inner.usage.is_some())
            })
            .expect("fragmented-tool fixture has no usage chunk");
        let (svc, gate) = HarnessService::start_with_gated_tail(script, split_at).await;
        let response = post_messages(
            &svc,
            &json!({
                "model": MODEL,
                "max_tokens": 128,
                "stream": true,
                "tools": [tool("list_directory")],
                "messages": [{"role": "user", "content": "List /tmp"}]
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);

        let mut body = response.bytes_stream();
        let mut parser = IncrementalSseParser::default();
        let mut saw_tool_stop = false;
        let mut saw_message_delta = false;

        tokio::time::timeout(Duration::from_secs(2), async {
            while !saw_tool_stop {
                let bytes = body
                    .next()
                    .await
                    .expect("response ended before tool block completion")
                    .expect("failed to read response SSE bytes");
                for event in parser.push(&bytes).expect("failed to parse response SSE") {
                    saw_tool_stop |= event == "content_block_stop";
                    saw_message_delta |= event == "message_delta";
                }
            }
        })
        .await
        .expect("tool block completion did not arrive before the gated usage tail");

        assert!(!saw_message_delta);
        gate.release();
        while let Some(bytes) = body.next().await {
            let bytes = bytes.expect("failed to drain response SSE bytes");
            parser.push(&bytes).expect("failed to parse response SSE");
        }

        let raw = parser.into_body().expect("response SSE was not UTF-8");
        assert_eq!(raw.matches("data: [DONE]").count(), 1);
        let events = parse_json_sse(&raw).await.unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|event| event.event == "content_block_stop")
                .count(),
            1
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event.event == "message_delta")
                .count(),
            1
        );

        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn tool_choice_controls_parallel_calls() {
    temp_env::async_with_vars(ENV, async {
        let mut script = load_agent_fixture("parallel-tools.sse").await.unwrap();
        // Interleave the second call between fragments of the first call.
        let mut tail = script[1].clone();
        script[1].data.as_mut().unwrap().inner.choices[0]
            .delta
            .tool_calls
            .as_mut()
            .unwrap()[0]
            .function
            .as_mut()
            .unwrap()
            .arguments = Some(r#"{"path":"#.into());
        let call = &mut tail.data.as_mut().unwrap().inner.choices[0]
            .delta
            .tool_calls
            .as_mut()
            .unwrap()[0];
        call.id = None;
        call.function.as_mut().unwrap().name = None;
        call.function.as_mut().unwrap().arguments = Some(r#""/a"}"#.into());
        script.insert(3, tail);

        for stream in [false, true] {
            for (choice, parallel) in [
                (
                    json!({"type": "auto", "disable_parallel_tool_use": true}),
                    Some(false),
                ),
                (
                    json!({"type": "any", "disable_parallel_tool_use": true}),
                    Some(false),
                ),
                (
                    json!({"type": "tool", "name": "read_file", "disable_parallel_tool_use": true}),
                    Some(false),
                ),
                (
                    json!({"type": "auto", "disable_parallel_tool_use": false}),
                    Some(true),
                ),
                (Value::Null, None),
            ] {
                let svc = HarnessService::start([script.clone()]).await;
                let response = post_messages(
                    &svc,
                    &json!({
                        "model": MODEL, "max_tokens": 128, "stream": stream,
                        "tools": [tool("read_file")], "tool_choice": choice,
                        "messages": [{"role": "user", "content": "Read /a and /b"}]
                    }),
                )
                .await;
                assert_eq!(response.status(), reqwest::StatusCode::OK);
                let expected_count = if parallel == Some(false) { 1 } else { 2 };
                if stream {
                    let events = parse_json_sse(&response.text().await.unwrap())
                        .await
                        .unwrap();
                    let starts: Vec<_> = events
                        .iter()
                        .filter(|event| {
                            event.event == "content_block_start"
                                && event.data["content_block"]["type"] == "tool_use"
                        })
                        .collect();
                    assert_eq!(starts.len(), expected_count, "choice={choice}");
                    assert_eq!(starts[0].data["content_block"]["name"], "read_file");
                    let mut arguments = BTreeMap::<u64, String>::new();
                    for event in &events {
                        if event.data["delta"]["type"] == "input_json_delta" {
                            arguments
                                .entry(event.data["index"].as_u64().unwrap())
                                .or_default()
                                .push_str(event.data["delta"]["partial_json"].as_str().unwrap());
                        }
                    }
                    assert_eq!(arguments.len(), expected_count);
                    assert_eq!(arguments[&0], r#"{"path":"/a"}"#);
                    assert_eq!(
                        events
                            .iter()
                            .filter(|event| event.event == "content_block_stop")
                            .count(),
                        expected_count
                    );
                    assert_eq!(
                        events
                            .iter()
                            .find(|event| event.event == "message_delta")
                            .unwrap()
                            .data["delta"]["stop_reason"],
                        "tool_use"
                    );
                } else {
                    let body: Value = response.json().await.unwrap();
                    let calls: Vec<_> = body["content"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|block| block["type"] == "tool_use")
                        .collect();
                    assert_eq!(calls.len(), expected_count, "choice={choice}");
                    assert_eq!(calls[0]["name"], "read_file");
                    assert_eq!(calls[0]["input"], json!({"path": "/a"}));
                    assert_eq!(body["stop_reason"], "tool_use");
                }
                let requests = svc.engine.take_requests().await;
                assert_eq!(requests[0].inner.parallel_tool_calls, parallel);
                svc.shutdown().await;
            }
        }
    })
    .await;
}

#[tokio::test]
#[serial]
async fn non_object_tool_inputs_are_suppressed_without_dropping_valid_siblings() {
    temp_env::async_with_vars(ENV, async {
        for stream in [false, true] {
            for keep_valid_sibling in [false, true] {
                let mut script = load_agent_fixture("parallel-tools.sse").await.unwrap();
                for (index, arguments) in [(1, "[]"), (2, "null")] {
                    if index == 2 && keep_valid_sibling {
                        continue;
                    }
                    script[index].data.as_mut().unwrap().inner.choices[0]
                        .delta
                        .tool_calls
                        .as_mut()
                        .unwrap()[0]
                        .function
                        .as_mut()
                        .unwrap()
                        .arguments = Some(arguments.into());
                }
                let svc = HarnessService::start([script]).await;
                let response = post_messages(
                    &svc,
                    &json!({
                        "model": MODEL, "max_tokens": 128, "stream": stream,
                        "tools": [tool("read_file")],
                        "messages": [{"role": "user", "content": "Read /a and /b"}]
                    }),
                )
                .await;
                assert_eq!(response.status(), reqwest::StatusCode::OK);
                let expected_reason = if keep_valid_sibling {
                    "tool_use"
                } else {
                    "end_turn"
                };
                let inputs: Vec<Value> = if stream {
                    let events = parse_json_sse(&response.text().await.unwrap())
                        .await
                        .unwrap();
                    let mut arguments = BTreeMap::<u64, String>::new();
                    for event in &events {
                        if event.data["delta"]["type"] == "input_json_delta" {
                            arguments
                                .entry(event.data["index"].as_u64().unwrap())
                                .or_default()
                                .push_str(event.data["delta"]["partial_json"].as_str().unwrap());
                        }
                    }
                    assert_eq!(
                        events
                            .iter()
                            .filter(|event| event.data["content_block"]["type"] == "tool_use")
                            .count(),
                        usize::from(keep_valid_sibling)
                    );
                    assert_eq!(
                        events
                            .iter()
                            .find(|event| event.event == "message_delta")
                            .unwrap()
                            .data["delta"]["stop_reason"],
                        expected_reason
                    );
                    arguments
                        .values()
                        .map(|raw| serde_json::from_str(raw).unwrap())
                        .collect()
                } else {
                    let body: Value = response.json().await.unwrap();
                    assert_eq!(body["stop_reason"], expected_reason);
                    body["content"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|block| block["type"] == "tool_use")
                        .map(|block| block["input"].clone())
                        .collect()
                };
                let expected = if keep_valid_sibling {
                    vec![json!({"path": "/b"})]
                } else {
                    vec![]
                };
                assert_eq!(inputs, expected);
                svc.shutdown().await;
            }
        }
    })
    .await;
}

#[tokio::test]
#[serial]
async fn parallel_tools_preserve_identity_and_arguments() {
    temp_env::async_with_vars(ENV, async {
        let svc =
            HarnessService::start([load_agent_fixture("parallel-tools.sse").await.unwrap()]).await;
        let response = post_messages(
            &svc,
            &json!({
                "model": MODEL,
                "max_tokens": 128,
                "stream": true,
                "tools": [tool("read_file")],
                "messages": [{"role": "user", "content": "Read /a and /b"}]
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let events = parse_json_sse(&response.text().await.unwrap())
            .await
            .unwrap();

        let starts: Vec<_> = events
            .iter()
            .filter(|event| event.event == "content_block_start")
            .map(|event| {
                (
                    event.data["index"].as_u64().unwrap(),
                    event.data["content_block"]["id"]
                        .as_str()
                        .unwrap()
                        .to_string(),
                    event.data["content_block"]["name"]
                        .as_str()
                        .unwrap()
                        .to_string(),
                )
            })
            .collect();
        assert_eq!(
            starts
                .iter()
                .map(|(index, _, name)| (*index, name.as_str()))
                .collect::<Vec<_>>(),
            vec![(0, "read_file"), (1, "read_file")]
        );
        for (index, id, _) in &starts {
            assert!(
                id.starts_with("toolu_") && id.len() > "toolu_".len(),
                "tool_use id at block {index} must be Anthropic-native, got {id:?}"
            );
        }
        assert_ne!(
            starts[0].1, starts[1].1,
            "parallel tool calls must receive distinct generated ids"
        );

        let mut arguments = BTreeMap::<u64, String>::new();
        for event in &events {
            if event.event == "content_block_delta"
                && event.data["delta"]["type"] == "input_json_delta"
            {
                arguments
                    .entry(event.data["index"].as_u64().unwrap())
                    .or_default()
                    .push_str(event.data["delta"]["partial_json"].as_str().unwrap());
            }
        }
        assert_eq!(arguments.get(&0).unwrap(), r#"{"path":"/a"}"#);
        assert_eq!(arguments.get(&1).unwrap(), r#"{"path":"/b"}"#);

        let mut open_block = None;
        for event in &events {
            match event.event.as_str() {
                "content_block_start" if event.data["content_block"]["type"] == "tool_use" => {
                    assert!(open_block.is_none(), "tool blocks must not overlap");
                    open_block = event.data["index"].as_u64();
                }
                "content_block_delta" if event.data["delta"]["type"] == "input_json_delta" => {
                    assert_eq!(event.data["index"].as_u64(), open_block);
                }
                "content_block_stop" => {
                    assert_eq!(event.data["index"].as_u64(), open_block);
                    open_block = None;
                }
                _ => {}
            }
        }
        assert!(open_block.is_none());

        let stops: Vec<_> = events
            .iter()
            .filter(|event| event.event == "content_block_stop")
            .map(|event| event.data["index"].as_u64().unwrap())
            .collect();
        assert_eq!(stops, vec![0, 1]);

        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn tool_result_round_trip_reaches_the_chat_engine() {
    temp_env::async_with_vars(ENV, async {
        let first_script = load_agent_fixture("thinking-tool.sse").await.unwrap();
        let second_script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start([first_script, second_script]).await;

        let first_response = post_messages(
            &svc,
            &json!({
                "model": MODEL,
                "max_tokens": 2048,
                "stream": false,
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "tools": [tool("list_directory")],
                "messages": [{"role": "user", "content": "List /tmp"}]
            }),
        )
        .await;
        assert_eq!(first_response.status(), reqwest::StatusCode::OK);
        let first_body: Value = first_response.json().await.unwrap();
        let prior_content = first_body["content"].clone();
        let prior_blocks = prior_content.as_array().expect("content must be an array");
        assert!(prior_blocks.iter().any(|block| block["type"] == "thinking"));

        let tool_use = prior_blocks
            .iter()
            .find(|block| block["type"] == "tool_use")
            .expect("missing tool_use block");
        let generated_id = tool_use["id"].as_str().unwrap().to_string();
        assert!(
            generated_id.starts_with("toolu_") && generated_id.len() > "toolu_".len(),
            "non-streamed tool_use id must be Anthropic-native, got {generated_id:?}"
        );
        assert_eq!(tool_use["name"], "list_directory");
        assert_eq!(tool_use["input"], json!({"path": "/tmp"}));

        let second_response = post_messages(
            &svc,
            &json!({
                "model": MODEL,
                "max_tokens": 64,
                "stream": false,
                "tools": [tool("list_directory")],
                "messages": [
                    {"role": "user", "content": "List /tmp"},
                    {"role": "assistant", "content": prior_content},
                    {"role": "user", "content": [{
                        "type": "tool_result",
                        "tool_use_id": generated_id,
                        "content": "a.txt"
                    }]}
                ]
            }),
        )
        .await;
        assert_eq!(second_response.status(), reqwest::StatusCode::OK);
        let second_body: Value = second_response.json().await.unwrap();
        assert_eq!(second_body["content"][0]["text"], "Pong.");

        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 2);
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        match &requests[1].inner.messages[..] {
            [
                ChatCompletionRequestMessage::User(user),
                ChatCompletionRequestMessage::Assistant(assistant),
                ChatCompletionRequestMessage::Tool(tool_result),
            ] => {
                assert!(matches!(
                    &user.content,
                    ChatCompletionRequestUserMessageContent::Text(text) if text == "List /tmp"
                ));
                assert!(matches!(
                    assistant.content.as_ref(),
                    Some(ChatCompletionRequestAssistantMessageContent::Text(text))
                        if text == "I will list it."
                ));
                assert_eq!(
                    assistant
                        .reasoning_content
                        .as_ref()
                        .expect("thinking must reach the chat request")
                        .to_flat_string(),
                    "I should inspect the directory."
                );
                let calls = assistant.tool_calls.as_deref().expect("tool calls missing");
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].id, generated_id);
                assert_eq!(calls[0].function.name, "list_directory");
                assert_eq!(calls[0].function.arguments, r#"{"path":"/tmp"}"#);
                assert_eq!(tool_result.tool_call_id, generated_id);
                assert!(matches!(
                    &tool_result.content,
                    ChatCompletionRequestToolMessageContent::Text(text) if text == "a.txt"
                ));
            }
            other => panic!("unexpected translated round-trip messages: {other:#?}"),
        }

        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn count_tokens_returns_exact_estimate_without_calling_engine() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start(Vec::<Script>::new()).await;
        assert_eq!(
            count_tokens(
                &svc,
                &json!({
                    "model": MODEL,
                    "system": "You are helpful.",
                    "messages": [{
                        "role": "user",
                        "content": "Hello, world! This is a test message."
                    }]
                })
            )
            .await,
            json!({"input_tokens": 19})
        );
        assert!(svc.engine.take_requests().await.is_empty());

        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn count_tokens_uses_visible_tools_and_stays_permissive() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let mut hidden = tool("hidden");
        hidden["defer_loading"] = json!(true);
        let base = json!({"model": MODEL, "messages": [{"role":"user", "content":"Ping."}],
            "tools": [tool("ping")]});
        let mut deferred = base.clone();
        deferred["tools"] = json!([tool("ping"), hidden]);
        assert_eq!(
            count_tokens(&svc, &deferred).await,
            count_tokens(&svc, &base).await
        );

        let mut discovered = deferred.clone();
        discovered["messages"] = json!([
            base["messages"][0],
            {"role":"assistant", "content":[
                {"type":"tool_use", "id":"toolu_search", "name":"ping", "input":{}}
            ]},
            {"role":"user", "content":[{"type":"tool_result", "tool_use_id":"toolu_search",
                "content":[{"type":"tool_reference", "tool_name":"hidden"}]}]}
        ]);
        let mut projected = discovered.clone();
        projected["tools"][1] = tool("hidden");
        projected["messages"][2]["content"][0]["content"] = json!("Available tool: hidden\n");
        let expected = count_tokens(&svc, &projected).await;
        assert_eq!(count_tokens(&svc, &discovered).await, expected);

        let mut unpaired = discovered.clone();
        unpaired["messages"][2]["content"][0]["tool_use_id"] = json!("toolu_missing");
        let mut old_estimate = unpaired.clone();
        old_estimate["tools"][1] = tool("hidden");
        assert_eq!(
            count_tokens(&svc, &unpaired).await,
            count_tokens(&svc, &old_estimate).await
        );

        // Count Tokens used to accept server tools without a schema and ignore
        // arbitrary defer_loading values. Preserve both behaviors.
        let mut permissive = base;
        permissive["tools"] = json!([
            {"name":"web_search", "type":"web_search_20260209", "defer_loading":"legacy"},
            hidden
        ]);
        let mut legacy = permissive.clone();
        legacy["tools"][0]
            .as_object_mut()
            .unwrap()
            .remove("defer_loading");
        legacy["tools"][1] = tool("hidden");
        assert_eq!(
            count_tokens(&svc, &permissive).await,
            count_tokens(&svc, &legacy).await
        );
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}
