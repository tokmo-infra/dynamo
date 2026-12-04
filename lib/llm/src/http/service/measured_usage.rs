// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in gateway accounting. Keep unknown measurements out of successful billing.

use std::{collections::HashSet, pin::Pin};

use dynamo_protocols::types::CompletionUsage;
use dynamo_runtime::protocols::maybe_error::MaybeError;
use dynamo_runtime::{
    error::{DynamoError, ErrorClass},
    pipeline::AsyncEngineContext,
    protocols::annotated::Annotated,
};
use futures::{Stream, StreamExt};

use crate::protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse;

fn protocol_error(message: &str) -> DynamoError {
    DynamoError::builder()
        .class(ErrorClass::BackendProtocol)
        .message(message)
        .build()
}

fn validate(usage: &CompletionUsage, require_cache: bool) -> Result<(), DynamoError> {
    let cached = usage
        .prompt_tokens_details
        .as_ref()
        .and_then(|d| d.cached_tokens);
    if require_cache && cached.is_none() {
        return Err(protocol_error(
            "Measured usage requires a backend cache-read count",
        ));
    }
    if cached.is_some_and(|n| n > usage.prompt_tokens)
        || usage.prompt_tokens.checked_add(usage.completion_tokens) != Some(usage.total_tokens)
        || usage
            .completion_tokens_details
            .as_ref()
            .and_then(|d| d.reasoning_tokens)
            .is_some_and(|n| n > usage.completion_tokens)
    {
        return Err(protocol_error("Backend reported inconsistent token usage"));
    }
    Ok(())
}

/// Withhold only terminal frames (bounded by the requested choice count), not
/// ordinary content. Usage often arrives *after* finish_reason; neither that
/// finish nor a successful protocol terminator may escape before validation.
pub(super) fn enforce(
    stream: impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send + 'static,
    enabled: bool,
    choices: u32,
    context: std::sync::Arc<dyn AsyncEngineContext>,
) -> Pin<Box<dyn Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send>> {
    if !enabled {
        return Box::pin(stream);
    }
    Box::pin(async_stream::stream! {
        futures::pin_mut!(stream);
        let mut finished = HashSet::new();
        let mut terminals = Vec::new();
        let mut trailing_usage = None;
        let mut last_usage = None;
        while let Some(mut chunk) = stream.next().await {
            if chunk.error.is_some() || chunk.event.as_deref() == Some("error") {
                context.stop_generating();
                yield chunk;
                return;
            }
            if let Some(data) = chunk.data.as_ref() {
                if let Some(usage) = &data.inner.usage {
                    if let Err(error) = validate(usage, false) {
                        context.stop_generating();
                        yield Annotated::from_err(error);
                        return;
                    }
                    last_usage = Some(usage.clone());
                }
                let mut terminal = false;
                for choice in &data.inner.choices {
                    if choice.index >= choices || finished.contains(&choice.index) {
                        context.stop_generating();
                        yield Annotated::from_err(protocol_error("Backend emitted a duplicate or invalid choice after termination"));
                        return;
                    }
                    if choice.finish_reason.is_some() {
                        finished.insert(choice.index);
                        terminal = true;
                    }
                }
                if terminal {
                    // A multi-choice chunk may finish one choice while another
                    // keeps streaming. Preserve the latter's per-choice order.
                    if data.inner.choices.iter().any(|choice| choice.finish_reason.is_none()) {
                        let mut pending = chunk.clone();
                        pending.data.as_mut().unwrap().inner.choices.retain(|c| c.finish_reason.is_some());
                        crate::protocols::openai::chat_completions::scrub_synthetic_chunk_metadata(&mut pending);
                        terminals.push(pending);
                        chunk.data.as_mut().unwrap().inner.choices.retain(|c| c.finish_reason.is_none());
                        yield chunk;
                    } else {
                        terminals.push(chunk);
                    }
                    continue;
                }
                if data.inner.choices.is_empty() && data.inner.usage.is_some() && !terminals.is_empty() {
                    trailing_usage = Some(chunk);
                    continue;
                }
            }
            yield chunk;
        }
        if finished.len() != choices as usize || last_usage.is_none() {
            context.stop_generating();
            yield Annotated::from_err(protocol_error("Backend stream ended without terminal choices and measured usage"));
            return;
        }
        if let Err(error) = validate(last_usage.as_ref().unwrap(), true) {
            context.stop_generating();
            yield Annotated::from_err(error);
            return;
        }
        for chunk in terminals { yield chunk; }
        if let Some(chunk) = trailing_usage { yield chunk; }
    })
}
