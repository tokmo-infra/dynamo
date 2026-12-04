<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Gateway backend binding

This fork's `develop/shim-backend-contract` branch adds a model-independent
backend binding for a compatibility gateway. It builds on the pinned
`eed93ed194` source revision; it is not a rebase onto upstream main.

The gateway owns public model aliases, customer parameter defaults and
conflict resolution, media compatibility, customer response projection,
tenant scope and Responses history. Dynamo accepts the effective request,
renders/tokenizes/processes it, executes generation, routes P/D, parses
reasoning/tools, and returns actual results. Configure these capabilities per
binding, never by hard-coding a customer model name in shared routing code.

## HTTP request binding

Use native `/v1/chat/completions`, `/v1/responses` or `/v1/messages`, for both
JSON and SSE. Messages must be enabled with the existing frontend flag.
Pass complete messages/items and inline media supported by the selected
model processor. Expand gateway-owned history before dispatch; send
`store:false` and no `previous_response_id` to the Responses backend.

For measured accounting, enable frontend nvext and send:

```json
{"nvext":{"require_measured_usage":true}}
```

This option is frontend-owned; it does not become a vLLM sampling argument.
Absence/false keeps the upstream compatibility path. It is a fixed binding
choice, not something a public customer request should be allowed to disable.

`X-Tenant-ID` sets the existing cache namespace and overrides body cache salt;
`X-Dynamo-Session-ID` supplies existing session affinity. Neither authenticates
the caller. Rebuild these headers at the gateway. No new deadline header or
capability discovery service is introduced: the gateway enforces its deadline
by cancelling the upstream request.

Responses additionally accepts `stop` using the Chat stop representation. It
is validated and delivered to the same stopping implementation as Chat `stop`
and Messages `stop_sequences`. Native template arguments, tool choices,
structured outputs and sampling continue through their existing implementations;
unsupported engine controls remain explicit errors.

Messages generation controls are translated into the shared Chat request before
dispatch. `thinking.type` resolves the canonical template flags (including an
explicit false for disabled and a mode for adaptive). Enabled thinking requires
`1024 <= budget_tokens < max_tokens`; the budget reaches
`StopConditions.max_thinking_tokens`. `output_config.effort` reaches the shared
reasoning effort and template arguments; `output_config.format` with
`type=json_schema` and an object `schema` reaches `response_format` and the
guided JSON sampling constraint. Invalid controls return a validation error
before generation. A top_k value that cannot fit the backend's signed integer
is rejected rather than wrapping to a disabled sentinel.

These are generic backend semantics, not a vendor's hosted defaults. A gateway
profile remains responsible for documented vendor differences such as ignoring
thinking budgets or normalizing effort aliases. The vLLM sidecar requires a
reasoning parser for explicit thinking budgets and an engine that supports the
corresponding native protocol controls; it must not silently drop them.

## Measured usage and stream termination

The required measurements are total prompt tokens, generated output tokens and
cache-read tokens. Cache-read must be known, including a measured zero, and
must not exceed prompt tokens. The total must equal prompt plus output; known
reasoning tokens must not exceed output tokens. Missing final measurements,
invalid counts, missing choice terminals, duplicate terminated choices and
backend errors cannot emit a successful terminal response. Early counts may
be incomplete; the final counts must satisfy the contract.

Normal content streams immediately. Only terminal frames are withheld until
the final usage and EOF validate. Failure uses the existing typed backend
protocol error path: before HTTP streaming it returns a server error; after
headers it emits the endpoint's error/failed event. No successful Chat finish,
Responses completed, or Messages message_stop is synthesized. Chat's `[DONE]`
is a framing terminator and must never be treated as success after an error.
Invalid streams stop upstream generation; client disconnects propagate through
the existing request cancellation context.

| Endpoint | Measured binding output |
| --- | --- |
| Chat | Native prompt/output/total and `prompt_tokens_details.cached_tokens`; no model-specific aliases |
| Responses | Input includes cached tokens; unknown reasoning detail is **null**, not zero, in JSON and lifecycle SSE |
| Messages | `input_tokens = prompt_tokens - cache_read_input_tokens`; a measured zero cache read remains explicit; unknown cache creation is omitted |

Messages `message_start.usage` is **null** until authoritative backend usage
arrives. Per-delta character/chunk estimates are omitted; deltas with measured
prompt/cache counts retain their real usage. The final
`message_delta.usage` is measured. The gateway adapter must handle this internal
wire extension when producing its public Messages start event. For P/D,
the sidecar provides those counts on the first decode delta, allowing the
gateway to emit the public start before forwarding that delta. A backend that
only supplies final counts cannot promise the same public Messages streaming
behavior and needs a separately validated binding. This binding
must not be exposed as an unchanged public Anthropic wire protocol.

Reasoning counts and cache creation are optional measurements, not invented
zeroes. The binding does not implement cache-write billing, TTL classes or
exact standalone token counting. A model profile that requires those quantities
needs a real backend measurement before it can use this binding.

## Answer-stage string stops with the vLLM sidecar

For a model whose rendered prompt opens a reasoning block, configure the
sidecar with its actual token-stable closing delimiter, for example:

```text
--answer-stop-sequence '</think>'
```

Use the same configuration on the P/D workers in a binding. The sidecar
advertises the delimiter in model runtime metadata; the frontend tokenizes it
with that model's tokenizer. The gate is used only when the rendered prompt
actually starts in reasoning mode and the request has string stops. Disabling
thinking or omitting stops follows the ordinary execution path.

Gated strings are withheld from vLLM's unconditional stop matcher. The frontend
decodes raw token IDs, opens the gate after the delimiter, matches across
chunks and cancels generation through the existing context. EOS/token stops,
minimum tokens and engine output budgets retain their normal semantics. This
does not introduce a general parser for reasoning that opens again later in a
generation; enable it only for a validated model template/delimiter binding.

The sidecar supplies observed output-token counts and the P leg's cached count
on partial gated or strict-accounting chunks so local stops retain measured
usage and Messages need not wait for all generation. Multimodal prompt counts
are withheld until the engine reports expanded prompt information; placeholders
cannot become a successful measured bill. Extra generated
IDs in a returned engine chunk remain counted, even when the visible answer is
trimmed. Aggregated engines that do not report cache hits before local stop
remain unknown and fail measured accounting; do not manufacture zero.

Roll out the matching frontend and sidecar together for this opt-in capability.
Omitted fields preserve the normal mixed-version wire; older components cannot
be assumed to implement gated stops. Existing KV handoff ordering and safe
decode cancellation are retained.

## Validation and remaining integration

`gateway_contract_http` drives real loopback HTTP handlers with a scripted
engine: JSON/SSE on all three endpoints, cold/warm/unknown/invalid usage,
abrupt EOF, multi-choice order, budget finish, streaming progress and disconnect.
`test_stop_behavior` checks split delimiters and stops, EOS and minimum tokens.
Preprocessor tests check rendered thinking on/off and worker wire round trips;
sidecar tests check native gRPC controls, P/D usage and partial local-stop usage.

These tests do not run model weights or prove GPU/KV reclamation. A complete
customer release still requires the gateway adapter and isolated model tests:
thinking/tool/schema combinations, media processor behavior, true cold/warm
cache correlation, cancellation during KV handoff and performance comparison.
Existing standalone token-count endpoints remain estimates where documented;
do not advertise them as exact through this binding.

The local validation set passes 440 tests: 133 sidecar, 1 preprocessor, 19
backend, 101 Messages converter, 118 Responses converter, and 68 HTTP/stop
integration tests. `cargo clippy` for `dynamo-llm` and `dynamo-vllm-sidecar`
with `--no-default-features --lib --locked` also passes, with existing platform
and mocker warnings. No GPU or deployed service is involved.
