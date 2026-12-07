// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Client-supplied Responses history. No item here dispatches a tool or verifies a result.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use dynamo_protocols::types::responses::{
    ComputerCallOutputItemParam, ComputerToolCall, FunctionTool, InputImageContent, InputItem,
    InputParam, Item, OutputStatus, Tool, ToolChoiceOptions, ToolChoiceParam,
    ToolSearchCallItemParam, ToolSearchExecutionType, WebSearchActionSearchSource,
};
use serde::{Deserialize, Serialize, de};
use serde_json::Value;

use super::{NvCreateResponse, ResponsesConversionError, convert_input_image_to_chat_image};
use dynamo_protocols::types::ChatCompletionRequestMessageContentPartImage;

/// async-openai 0.41 only accepts a singular query on an action. Retain the
/// plural wire form separately on input until the pinned type can represent it.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct PluralWebSearchAction {
    #[serde(rename = "type")]
    kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    query: Option<String>,
    queries: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sources: Option<Vec<WebSearchActionSearchSource>>,
}

/// Keep duplicate top-level JSON fields invalid when normalizing the request.
pub(super) fn deserialize_request_object<'de, D: de::Deserializer<'de>>(
    deserializer: D,
) -> Result<Value, D::Error> {
    struct RequestObject;

    impl<'de> de::Visitor<'de> for RequestObject {
        type Value = Value;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a Responses request object")
        }

        fn visit_map<M: de::MapAccess<'de>>(self, mut map: M) -> Result<Value, M::Error> {
            let mut object = serde_json::Map::new();
            while let Some(key) = map.next_key::<String>()? {
                if object.contains_key(&key) {
                    return Err(de::Error::custom("duplicate field in Responses request"));
                }
                object.insert(key, map.next_value()?);
            }
            Ok(Value::Object(object))
        }
    }

    deserializer.deserialize_map(RequestObject)
}

pub(super) fn take_plural_search_actions(
    body: &mut Value,
) -> serde_json::Result<HashMap<usize, PluralWebSearchAction>> {
    let mut actions = HashMap::new();
    if let Some(items) = body.get_mut("input").and_then(Value::as_array_mut) {
        for (index, item) in items.iter_mut().enumerate() {
            if item["type"] == "web_search_call"
                && let Some(action) = item.get_mut("action")
                && action["type"] == "search"
                && action.get("queries").is_some()
            {
                actions.insert(index, serde_json::from_value(action.take())?);
            }
        }
    }
    Ok(actions)
}

pub(super) fn restore_plural_search_actions(
    body: &mut Value,
    actions: &HashMap<usize, PluralWebSearchAction>,
) -> serde_json::Result<()> {
    if let Some(items) = body.get_mut("input").and_then(Value::as_array_mut) {
        for (&index, action) in actions {
            if let Some(item) = items.get_mut(index)
                && item["type"] == "web_search_call"
            {
                item["action"] = serde_json::to_value(action)?;
            }
        }
    }
    Ok(())
}

fn invalid(message: &str) -> anyhow::Error {
    ResponsesConversionError::InvalidArgument(message.to_owned()).into()
}

fn completed(status: Option<OutputStatus>) -> bool {
    matches!(status, None | Some(OutputStatus::Completed))
}

#[derive(Clone, Copy)]
enum PendingCall<'a> {
    Computer(&'a ComputerToolCall),
    Search(&'a ToolSearchCallItemParam),
}

/// Validate call IDs in request order. A result must consume a same-kind call
/// from the current run of calls and results, before another message starts.
/// Tool definitions only come from completed, explicitly client-executed pairs.
pub(super) fn available_tools(req: &NvCreateResponse) -> anyhow::Result<(Cow<'_, [Tool]>, bool)> {
    let declared = req.inner.tools.as_deref().unwrap_or_default();
    let InputParam::Items(items) = &req.inner.input else {
        return Ok((Cow::Borrowed(declared), false));
    };
    let mut available = Cow::Borrowed(declared);
    let mut pending = HashMap::new();
    let mut history_ids = HashSet::new();
    let mut function_ids = HashSet::new();
    let mut declared_functions = None;
    let mut discovered = HashMap::new();
    let mut has_projected_history = false;

    for item in items {
        let call = match item {
            InputItem::Item(Item::ComputerCall(call)) => {
                has_projected_history = true;
                if call.call_id.trim().is_empty() {
                    return Err(invalid(
                        "computer_call history requires a non-empty call_id",
                    ));
                }
                Some((call.call_id.as_str(), PendingCall::Computer(call)))
            }
            InputItem::Item(Item::ToolSearchCall(call)) => {
                has_projected_history = true;
                call.call_id
                    .as_deref()
                    .map(|id| (id, PendingCall::Search(call)))
            }
            InputItem::Item(Item::ComputerCallOutput(output)) => {
                let Some(PendingCall::Computer(call)) = pending.remove(output.call_id.as_str())
                else {
                    return Err(invalid(
                        "computer_call_output must match a preceding unconsumed computer_call in the same turn",
                    ));
                };
                if call.status != OutputStatus::Completed || !completed(output.status) {
                    return Err(invalid(
                        "computer screenshot history requires a completed call and output",
                    ));
                }
                // This history adapter does not implement computer safety approvals.
                // Do not interpret client assertions as authorization to bypass them.
                if match (&call.action, &call.actions) {
                    (Some(_), None) => false,
                    (None, Some(actions)) => actions.is_empty(),
                    _ => true,
                } {
                    return Err(invalid(
                        "paired computer_call requires one action or a non-empty actions list",
                    ));
                }
                if !call.pending_safety_checks.is_empty()
                    || output
                        .acknowledged_safety_checks
                        .as_ref()
                        .is_some_and(|checks| !checks.is_empty())
                {
                    return Err(invalid(
                        "computer screenshot history with safety checks is unsupported",
                    ));
                }
                None
            }
            InputItem::Item(Item::ToolSearchOutput(output)) => {
                has_projected_history = true;
                let pair = output
                    .call_id
                    .as_deref()
                    .and_then(|id| pending.get(id).copied());
                if matches!(pair, Some(PendingCall::Computer(_))) {
                    return Err(invalid("tool_search_output cannot answer a computer_call"));
                }
                if let Some(id) = output.call_id.as_deref() {
                    pending.remove(id);
                }
                if output.execution != Some(ToolSearchExecutionType::Client) {
                    if matches!(pair, Some(PendingCall::Search(call)) if call.execution == Some(ToolSearchExecutionType::Client))
                    {
                        return Err(invalid(
                            "client tool_search_call requires a client tool_search_output",
                        ));
                    }
                    continue;
                }
                let Some(PendingCall::Search(call)) = pair else {
                    return Err(invalid(
                        "client tool_search_output must match a preceding unconsumed tool_search_call in the same turn",
                    ));
                };
                if output
                    .call_id
                    .as_deref()
                    .is_none_or(|id| id.trim().is_empty())
                    || call.execution != Some(ToolSearchExecutionType::Client)
                    || !completed(call.status)
                    || !completed(output.status)
                    || !call.arguments.is_object()
                {
                    return Err(invalid(
                        "client tool_search_output requires a completed client tool-search pair with a non-empty call_id and object arguments",
                    ));
                }
                let declared_functions = declared_functions.get_or_insert_with(|| {
                    declared
                        .iter()
                        .filter_map(|tool| match tool {
                            Tool::Function(function) => Some((function.name.as_str(), function)),
                            _ => None,
                        })
                        .collect::<HashMap<_, _>>()
                });
                for tool in &output.tools {
                    let Tool::Function(function) = tool else {
                        return Err(invalid(
                            "client tool_search_output may load only function tools",
                        ));
                    };
                    validate_discovered_function(function)?;
                    let name = function.name.as_str();
                    if let Some(existing) = declared_functions
                        .get(name)
                        .or_else(|| discovered.get(name))
                    {
                        if *existing != function {
                            return Err(invalid(
                                "client tool_search_output conflicts with an existing function definition",
                            ));
                        }
                    } else {
                        discovered.insert(name, function);
                        if !matches!(
                            req.inner.tool_choice,
                            Some(ToolChoiceParam::Mode(ToolChoiceOptions::None))
                        ) {
                            available.to_mut().push(tool.clone());
                        }
                    }
                }
                None
            }
            InputItem::Item(Item::FunctionCall(call)) => {
                if history_ids.contains(call.call_id.as_str()) {
                    return Err(invalid(
                        "Responses history call_id is shared by different calls",
                    ));
                }
                function_ids.insert(call.call_id.as_str());
                None
            }
            InputItem::Item(Item::FunctionCallOutput(output)) => {
                if history_ids.contains(output.call_id.as_str()) {
                    return Err(invalid(
                        "function_call_output cannot answer a built-in history call",
                    ));
                }
                // Also reserve IDs of ordinary function outputs with no call in input.
                function_ids.insert(output.call_id.as_str());
                None
            }
            InputItem::Item(Item::Reasoning(_)) => None,
            InputItem::Item(Item::WebSearchCall(_)) => {
                has_projected_history = true;
                pending.clear();
                None
            }
            _ => {
                pending.clear();
                None
            }
        };
        if let Some((id, call)) = call {
            if function_ids.contains(id) || !history_ids.insert(id) {
                return Err(invalid(
                    "Responses history call_id is shared by different calls",
                ));
            }
            pending.insert(id, call);
        }
    }
    Ok((available, has_projected_history))
}

fn validate_discovered_function(function: &FunctionTool) -> anyhow::Result<()> {
    use crate::protocols::openai::validate::MAX_FUNCTION_NAME_LENGTH;
    let name = &function.name;
    if name.is_empty()
        || name.len() > MAX_FUNCTION_NAME_LENGTH
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        return Err(invalid(
            "client tool_search_output contains an invalid function name",
        ));
    }
    if function
        .parameters
        .as_ref()
        .is_some_and(|schema| !schema.is_object())
    {
        return Err(invalid(
            "client tool_search_output function parameters must be a JSON Schema object",
        ));
    }
    if function.defer_loading == Some(true) {
        return Err(invalid(
            "client tool_search_output cannot load a deferred function definition",
        ));
    }
    Ok(())
}

pub(super) fn screenshot_image(
    output: &ComputerCallOutputItemParam,
) -> anyhow::Result<ChatCompletionRequestMessageContentPartImage> {
    // The shim does not traverse computer_call_output for remote media policy.
    // Keep its history-only image source inline; use the normal input image
    // path for decoding and model-specific media handling.
    if output.output.file_id.is_some() {
        return Err(invalid(
            "computer_screenshot history does not support file_id",
        ));
    }
    let image_url = output.output.image_url.as_deref().ok_or_else(|| {
        invalid("computer_screenshot history requires an inline base64 image data URL")
    })?;
    validate_inline_screenshot(image_url)?;
    convert_input_image_to_chat_image(&InputImageContent {
        image_url: Some(image_url.to_owned()),
        file_id: None,
        detail: Default::default(),
    })
}

fn validate_inline_screenshot(image_url: &str) -> anyhow::Result<()> {
    const MAX_SCREENSHOT_BYTES: usize = 4 * 1024 * 1024;
    const MAX_BASE64_BYTES: usize = MAX_SCREENSHOT_BYTES.div_ceil(3) * 4;
    let (_, payload) = image_url
        .strip_prefix("data:image/")
        .and_then(|data| data.split_once(";base64,"))
        .filter(|(subtype, _)| {
            !subtype.is_empty()
                && subtype
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'))
        })
        .ok_or_else(|| {
            invalid("computer_screenshot history requires an inline base64 image data URL")
        })?;
    if payload.len() > MAX_BASE64_BYTES {
        return Err(invalid(
            "computer_screenshot history exceeds the 4 MiB decoded size limit",
        ));
    }
    // Validate canonical base64 without decoding or allocating a second copy.
    // Four encoded bytes represent three decoded bytes minus trailing padding.
    fn sextet(byte: u8) -> Option<u8> {
        Some(match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        })
    }
    let unpadded = payload.trim_end_matches('=');
    let padding = payload.len() - unpadded.len();
    if payload.is_empty()
        || !payload.len().is_multiple_of(4)
        || padding > 2
        || !unpadded.bytes().all(|byte| sextet(byte).is_some())
        || (padding > 0
            && unpadded
                .bytes()
                .last()
                .and_then(sextet)
                .is_none_or(|end| end & ((1 << (2 * padding)) - 1) != 0))
    {
        return Err(invalid(
            "computer_screenshot history contains invalid base64",
        ));
    }
    if payload.len() / 4 * 3 - padding > MAX_SCREENSHOT_BYTES {
        return Err(invalid(
            "computer_screenshot history exceeds the 4 MiB decoded size limit",
        ));
    }
    Ok(())
}

pub(super) fn text_record(kind: &str, fields: &impl Serialize) -> anyhow::Result<String> {
    Ok(format!(
        "\n[Client-supplied Responses history: {kind}; unverified]\n{}\n",
        serde_json::to_string(fields)?
            .replace('<', r"\u003c")
            .replace('>', r"\u003e")
    ))
}

#[cfg(test)]
mod tests {
    use super::validate_inline_screenshot;

    #[test]
    fn inline_screenshot_cap_counts_decoded_bytes_including_padding() {
        // 4 MiB leaves one byte in its last base64 group. These payloads have
        // identical encoded lengths but decode to different sizes.
        let prefix = format!(
            "data:image/png;base64,{}",
            "AAAA".repeat((4 * 1024 * 1024) / 3)
        );
        assert!(validate_inline_screenshot(&format!("{prefix}AA==")).is_ok());
        let err = validate_inline_screenshot(&format!("{prefix}AAA=")).unwrap_err();
        assert!(err.to_string().contains("4 MiB"));
        assert!(validate_inline_screenshot("data:image/png;base64,AB==").is_err());
    }
}
