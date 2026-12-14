// SPDX-License-Identifier: Apache-2.0

//! Preserve the origin of control tokens when using the native V4.1 renderer.
//! Version 6 returns flat text. Render a second view with the two control
//! introducers hidden in request data. Both substitutions preserve byte offsets.
//! Only the original bytes ever reach the tokenizer. Reject divergent renders.

use std::collections::HashMap;

use anyhow::{Result, ensure};
use dynamo_renderer::{OAIChatLikeRequest, OAIPromptFormatter, RenderedPrompt, RenderedSegment};
use minijinja::value::Value as Jin;
use serde_json::Value;

pub(super) const MODEL: &str = "deepseek-v4.1-flash-1214";

const GROUNDING: [&str; 8] = [
    "<｜box｜>",
    "<｜/box｜>",
    "<｜point｜>",
    "<｜/point｜>",
    "<｜polygon｜>",
    "<｜/polygon｜>",
    "<｜ref｜>",
    "<｜/ref｜>",
];

const TEMPLATE: [&str; 16] = [
    "<｜System｜>",
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜latest_reminder｜>",
    "<｜deepseek_image｜>",
    "<think>",
    "</think>",
    "｜DSML｜",
    "<｜action｜>",
    "<｜query｜>",
    "<｜authority｜>",
    "<｜domain｜>",
    "<｜title｜>",
    "<｜read_url｜>",
];

fn mask(text: &mut String, grounding: bool) {
    if !text.contains(['<', '｜']) {
        return;
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while let Some(pos) = rest.find(['<', '｜']) {
        out.push_str(&rest[..pos]);
        rest = &rest[pos..];
        if grounding && let Some(tag) = GROUNDING.iter().find(|t| rest.starts_with(**t)) {
            out.push_str(tag);
            rest = &rest[tag.len()..];
        } else if let Some(suffix) = rest.strip_prefix('<') {
            out.push('!');
            rest = suffix;
        } else {
            out.push('！');
            rest = &rest['｜'.len_utf8()..];
        }
    }
    out.push_str(rest);
    *text = out;
}

fn hide(value: &mut Value, grounding: bool) -> Result<()> {
    match value {
        Value::String(s) => mask(s, grounding),
        Value::Array(items) => {
            for item in items {
                hide(item, grounding)?;
            }
        }
        Value::Object(fields) => {
            for (mut k, mut v) in std::mem::take(fields) {
                mask(&mut k, grounding);
                hide(&mut v, grounding)?;
                ensure!(fields.insert(k, v).is_none(), "Ambiguous prompt keys");
            }
        }
        _ => {}
    }
    Ok(())
}

// Match v41::encode_arguments, including single and double JSON encoding.
// In particular, a JSON escape must not become a control after masking.
fn arguments(value: &mut Value) -> Result<()> {
    let mut parsed = value.clone();
    for _ in 0..2 {
        let Some(text) = parsed.as_str() else { break };
        let Ok(decoded) = serde_json::from_str(text) else {
            break;
        };
        parsed = decoded;
    }
    if parsed.is_object() {
        *value = parsed;
    }
    hide(value, true)
}

fn messages(input: &dyn OAIChatLikeRequest) -> Result<Jin> {
    let mut messages = match input.typed_messages() {
        Some(m) => serde_json::to_value(m)?,
        None => serde_json::to_value(input.messages())?,
    };
    for msg in messages.as_array_mut().into_iter().flatten() {
        let assistant = msg["role"] == "assistant";
        for (key, value) in msg.as_object_mut().into_iter().flatten() {
            if assistant && key == "tool_calls" {
                for call in value.as_array_mut().into_iter().flatten() {
                    let func = if call.get("function").is_some() {
                        &mut call["function"]
                    } else {
                        call
                    };
                    if let Some(name) = func.get_mut("name") {
                        hide(name, false)?;
                    }
                    if let Some(args) = func.get_mut("arguments") {
                        arguments(args)?;
                    }
                }
            } else if matches!(
                key.as_str(),
                "content" | "reasoning_content" | "tools" | "response_format"
            ) {
                hide(
                    value,
                    assistant && matches!(key.as_str(), "content" | "reasoning_content"),
                )?;
            }
        }
    }
    Ok(Jin::from_serialize(&messages))
}

fn schema(input: Option<Jin>) -> Result<Option<Jin>> {
    input
        .map(|v| {
            let mut data = serde_json::to_value(v)?;
            hide(&mut data, false)?;
            Ok(Jin::from_serialize(&data))
        })
        .transpose()
}

struct Masked<'a> {
    inner: &'a dyn OAIChatLikeRequest,
    messages: Jin,
    tools: Option<Jin>,
    response_format: Option<Jin>,
}

impl OAIChatLikeRequest for Masked<'_> {
    fn model(&self) -> String {
        self.inner.model()
    }
    fn messages(&self) -> Jin {
        self.messages.clone()
    }
    fn tools(&self) -> Option<Jin> {
        self.tools.clone()
    }
    fn tool_choice(&self) -> Option<Jin> {
        self.inner.tool_choice()
    }
    fn response_format(&self) -> Option<Jin> {
        self.response_format.clone()
    }
    fn reasoning_effort(&self) -> Option<Jin> {
        self.inner.reasoning_effort()
    }
    fn should_add_generation_prompt(&self) -> bool {
        self.inner.should_add_generation_prompt()
    }
    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        self.inner.chat_template_args()
    }
}

fn split(original: &str, masked: &str) -> Result<RenderedPrompt> {
    ensure!(
        original.len() == masked.len()
            && original
                .chars()
                .zip(masked.chars())
                .all(|(a, b)| { a == b || matches!((a, b), ('<', '!') | ('｜', '！')) }),
        "Inconsistent V4.1 literal boundaries"
    );
    let mut start = 0;
    let mut parts = Vec::new();
    for (pos, _) in masked.match_indices(['<', '｜']) {
        if pos < start {
            continue;
        }
        let Some(control) = TEMPLATE
            .iter()
            .chain(&GROUNDING)
            .find(|t| masked[pos..].starts_with(**t))
        else {
            continue;
        };
        if start < pos {
            parts.push(RenderedSegment::new(&original[start..pos], false));
        }
        parts.push(RenderedSegment::new(*control, true));
        start = pos + control.len();
    }
    if start < original.len() {
        parts.push(RenderedSegment::new(&original[start..], false));
    }
    Ok(RenderedPrompt::segmented(parts))
}

pub(super) fn render(
    formatter: &dyn OAIPromptFormatter,
    input: &dyn OAIChatLikeRequest,
) -> Result<RenderedPrompt> {
    let original = formatter.render_prompt(input)?;
    if original.segments().is_some() {
        return Ok(original);
    }
    let masked = Masked {
        inner: input,
        messages: messages(input)?,
        tools: schema(input.tools())?,
        response_format: schema(input.response_format())?,
    };
    split(original.as_str(), &formatter.render(&masked)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_template_and_payload_spelling() {
        let p = split(
            "<｜User｜><｜User｜></think><think>",
            "<｜User｜>!！User！>!/think><think>",
        )
        .unwrap();
        let s = p.encode_segments().unwrap();
        assert_eq!(s.len(), 3);
        assert!(s[0].allow_special && !s[1].allow_special && s[2].allow_special);
        assert_eq!(s[1].text, "<｜User｜></think>");
        assert!(split("a", "b").is_err());
    }

    #[test]
    fn escaped_arguments_and_grounding() {
        let mut v = Value::String(r#"{"key":"\u003cthink><｜point｜>｜DSML｜"}"#.into());
        arguments(&mut v).unwrap();
        assert_eq!(v["key"], "!think><｜point｜>！DSML！");
        hide(&mut v, false).unwrap();
        assert_eq!(v["key"], "!think>!！point！>！DSML！");
    }

    #[test]
    fn system_and_image_markers_are_template_only() {
        let literal = "<｜System｜><｜deepseek_image｜>｜DSML｜</think>";
        let mut masked = literal.to_owned();
        mask(&mut masked, false);
        let actual = split(
            &format!("{literal}{literal}"),
            &format!("{literal}{masked}"),
        )
        .unwrap();
        let segments = actual.encode_segments().unwrap();
        assert_eq!(segments.len(), 5);
        assert!(segments[..4].iter().all(|s| s.allow_special));
        assert!(!segments[4].allow_special);
        assert_eq!(segments[4].text, literal);
    }
}
