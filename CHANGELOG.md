# Changelog

All notable changes to this project will be documented in this file.

## [v0.6.9] - 2026-12-25

Fixes for speech and transcription requests, and warnings in the log when a request fails.

### Highlights

- **Mistral voices**: `/v1/audio/speech` now sends the chosen voice to Mistral.
- **OpenRouter voices**: Voice listings work for speech models behind OpenRouter without declaring them in the config.
- **Failed requests are logged**: A 404 for an unknown model or a request that fails on every target leaves a warning that names the cause.

### Provider Changes

- **Mistral**: Speech requests carry the voice as `voice_id`, the field Mistral's API defines. They used `voice` before.
- **OpenRouter**: Voices are read from `supported_voices` in OpenRouter's model catalog. A list under `[providers.settings.voices]` is used when the catalog names none for the model or cannot be fetched.
- **OpenAI**: `gpt-*-transcribe` models reject `verbose_json`. llmleaf now asks them for `json` instead, so the transcript comes back without language and duration. `whisper-1` still gets `verbose_json`.

### Logging

- `no route for model` is logged as a warning with request id, key and model.
- `request failed on every target` is logged as a warning with request id, key, model and the last upstream error.

## [v0.6.8] - 2026-12-17

Upstream OAuth 2 and workload identity federation, fixes from a security audit, and a refreshed pricing dataset.

### Highlights

- **Upstream OAuth 2**: A `[providers.oauth]` block makes llmleaf mint, cache and refresh upstream access tokens instead of sending a static credential.
- **Workload identity federation**: Anthropic (`jwt_bearer`) and OpenAI (RFC 8693 `token_exchange`) trade an external identity token for a short-lived API token. llmleaf can sign those identity tokens itself with the new `[issuer]`.
- **Security audit fixes**: Closes request-confusion and tenant-isolation holes in the core, the providers and llmleaf-web.
- **Pricing dataset refresh**: Seven new models and one price cut in `GET /v1/models` and cost accounting.

### Authentication

#### Upstream OAuth 2
- Supported grants are `client_credentials`, `refresh_token` (rotated tokens are kept) and `jwt_bearer` (RS256 service-account assertions). Google-format credentials files work too.
- Kinds that accept OAuth 2 tokens bring their own defaults: `azure-openai` (Entra ID via `settings.tenant_id`), `vertex` and `gemini` (Google, with optional `quota_project`), `databricks` (workspace `/oidc/v1/token`), `huggingface` and `llmleaf`.
- Other kinds refuse the block at startup. A pulled topology provider with an invalid block is skipped with a reason.

#### Workload identity federation and the llmleaf issuer
- The identity token comes from `subject_token`, `subject_token_file` (re-read on every exchange) or, with `self_issued`, from llmleaf's `[issuer]`.
- The issuer signs one token per consumer key (`sub = llmleaf:key:<id>`), and llmleaf caches one upstream token per key. `key_params` maps keys to their own federation rule or service account.
- `llmleaf issuer-jwks` prints the issuer's JWKS for upload. With `serve_discovery` llmleaf serves it under the issuer path.
- A pulled topology can no longer name node-local credential files.

### Security

#### Core
- With `batch_id_secret` set, Responses ids are bound to the key that issued them. Continuations travel in a canonical `previous_response` field that is checked against the caller. Provider adapters refuse upstream conversation objects and fallback model lists.
- Every batch line goes through the request intercept hook.
- Usage is priced by the upstream model, not by the model string the consumer sent.
- Realtime refuses `session.update` model switches on both the bridge and the native proxy, and forces the bridge when the intercept hook applies.
- Intercept `keys` and `models` filters accept `*` wildcards like `allowed_models`. A response-phase intercept config is rejected at load.
- JWT identities are namespaced as `oauth:<sub>` and get limiter verdicts and role-scoped model listings. An unknown `kid` no longer falls back to another key, and `leeway` defaults to 0 s.
- New `ModelError::InvalidRequest`: a request llmleaf refuses to send returns 400 and no longer counts against provider health.

#### Providers
- Model, deployment, batch and file ids are encoded as a single URL path segment. Dot segments and control bytes are refused.
- Only one output-token cap reaches the upstream.
- Gemini and Vertex refuse a consumer-supplied `cachedContent`.

#### llmleaf-web
- The terminal requires an operator session, checks `Origin` and starts the shell with a minimal environment.
- OIDC uses the email claim only when `email_verified` is true.
- Usage ingest clamps future timestamps and drops forged cost and token values.
- Fixed a route syntax panic under axum 0.8, a raw-id vs display-name mismatch in the limiter, and integer `SUM` decoding that aborted the limiter pass.

### Pricing dataset

The collector ran against all ten providers. `crates/llmleaf-pricing/data/prices.json` grows from 170 to 177 models. No rows were pruned.

- **OpenAI**: Added `gpt-6.3-astra` ($8 input / $0.40 cached / $40 output per MTok, 1,050,000-token context, 128,000 max output, reasoning), `gpt-6.3-astra-healthcare` and `gpt-6.2-astra-healthcare` (same rates, no published limits).
- **Meta**: Added `muse-ember-1.1` ($0.07 / $0.002 / $0.35). `muse-ember-1.0` drops from $0.10 / $0.004 / $0.50 to the same rates.
- **Mistral**: Added `mistral-5-flash` ($0.21 / $0.025 / $0.60), `mistral-5-nano` ($0.105 / $0.0125 / $0.30) and `mistral-7b` ($0.25 / $0.25). Mistral's pricing page moved to `docs.mistral.ai/inference/pricing`, and the collector follows the redirect.
- Anthropic, Cohere, Moonshot, Z.AI, DeepSeek, MiniMax and Groq had no changes.

## [v0.6.7] - 2026-12-08

Provider compatibility and multimodal release, fixing upstream request rejections, inline image delivery, reasoning replay, and response parsing across all first-party providers.

### Highlights

- **Inline images for Claude & Gemini**: Base64 `data:` image URLs are split into Anthropic `base64` image sources and Gemini `inlineData` parts instead of being forwarded as fetchable URLs (which both APIs reject). Remote URLs keep their existing shape.
- **Claude vision discovery**: Anthropic model listing maps `capabilities.image_input` into `architecture.input_modalities` (`["text", "image"]`) so `GET /v1/models` advertises Claude vision support.
- **Cross-provider upstream API alignment**: Comprehensive fixes for Anthropic, Gemini/Vertex, OpenAI (Chat & Responses), OpenRouter, DeepSeek, Z.AI, Moonshot/Kimi, Perplexity, Cohere, Ollama, and LM Studio against current upstream specs.

### Provider Changes

#### Anthropic
- **Model-aware sampling & tool forcing**:
  - Omit `temperature`, `top_p`, and `top_k` on Claude 4.7+ (which rejects sampling parameters), and drop `top_p` when `temperature` is also set on Claude 4.0–4.6.
  - Downgrade forced `tool_choice` (`required` / named) to `auto` on models that reject forcing (Fable/Mythos 5.1+, Opus 5.5, Sonnet 5.5; Haiku unaffected), and disable manual budget thinking when a tool call is forced.
- **OpenAI-dialect mapping & validation**:
  - Map `reasoning` (effort + `summary` -> adaptive `display: "summarized"`), `parallel_tool_calls: false` -> `disable_parallel_tool_use`, and `user` / `safety_identifier` / `metadata.user_id` -> `metadata.user_id`.
  - Drop no-op foreign fields that Anthropic rejects (`stream_options`, `store: false`, `previous_response_id: null`, `include: ["reasoning.encrypted_content"]`, `n: 1`, `truncation: "disabled"`, `prompt_cache_key`), and fail fast with `Unsupported` on `store: true`, non-null `previous_response_id`, or `n > 1`.
- **Messages & stop reasons**:
  - Merge consecutive `tool` results into a single `user` message; strip empty text blocks and Gemini thought signatures after cross-provider fallback; preserve `thinking.display` when adding `block_binding`.
  - Map `model_context_window_exceeded` to `FinishReason::Length`.

#### Google Gemini & Vertex AI
- **Gemini 3+ thinking & thought signatures**:
  - Emit `thought: true` parts as canonical `StreamChunk::Thinking` instead of answer text, and enable `includeThoughts` when reasoning summaries are requested.
  - Round-trip `thoughtSignature` via tagged `RedactedThinking` blocks (ignored by Anthropic and OpenAI wires on cross-provider fallback), and supply `skip_thought_signature_validator` for Gemini 3+ function calls missing a signature.
  - Map effort to `thinkingLevel` on Gemini 3+ and capped `thinkingBudget` (<= 24,576) on 2.x.
- **Tool calling & JSON Schema**:
  - Merge consecutive tool results into a single `user` turn, look up missing `functionResponse.name` from prior assistant calls by `tool_call_id`, echo call/result `id`s, and default non-object tool `args` to `{}`.
  - Emit tool schemas via `parametersJsonSchema` instead of the OpenAPI subset `parameters`.
- **Cross-dialect mapping, usage, batches & pagination**:
  - Map `response_format` / `text.format` / `output_config.format` (`responseMimeType` + `responseJsonSchema`), `seed`, `presence_penalty`, `frequency_penalty`, `top_k`, `n` (`candidateCount`), and reasoning knobs into `generationConfig`; strip unsupported foreign keys; reject `previous_response_id` and `conversation` as `Unsupported`.
  - Include `thoughtsTokenCount` in completion tokens and `toolUsePromptTokenCount` in prompt tokens; relay `usageMetadata.promptTokenCount` on embeddings.
  - Expand finish-reason mappings (`CONTINUATION` -> `Length`; `MODEL_ARMOR`, `ESCALATION`, `IMAGE_*`, `PUP_LIMITED_DISABLED` -> `ContentFilter`; `MISSING_THOUGHT_SIGNATURE`, `MALFORMED_RESPONSE`, `IMAGE_OTHER`, `NO_IMAGE` -> `Error`).
  - Percent-encode `pageToken` when paginating models (Gemini and Vertex); include required `model` and `displayName` in `batchGenerateContent` requests and read inline results from `response.output` / `metadata.output`.

#### OpenAI Wire, Responses API & Compatible Brands
- **Perplexity**: Migrated default surface from retired Sonar Chat Completions to the Agent API (`https://api.perplexity.ai/v1`, `chat_api = Responses`, live `/v1/models` discovery).
- **OpenAI Chat Completions wire**:
  - Stop sending empty `content: []` arrays on thinking-only assistant turns (`null` with tool calls, `""` otherwise); omit `parameters: null` on parameterless tools; omit `stream_options` on non-streaming (`stream: false`) calls while preserving caller options like `include_obfuscation` when streaming.
  - Detect mid-stream and 2xx-body `{"error": ...}` envelopes and map `finish_reason: "error"` to `FinishReason::Error` (OpenRouter, vLLM, etc.).
  - Relay OpenRouter's `usage.cost` as `cost_usd` and Moonshot/Kimi's top-level `usage.cached_tokens`.
- **OpenAI Responses wire**:
  - Default `detail: "auto"` on `input_image` parts when omitted; emit assistant history messages as plain-string `EasyInputMessage` (avoiding required `id`/`status` on `OutputMessage`); skip Gemini thought signatures on fallback.
  - Downgrade requests with `max_tokens < 16` to Chat Completions; keep `stream_options: { include_obfuscation }` on Responses instead of downgrading.
  - Relay `input_tokens_details.cache_write_tokens`; emit whole tool-call arguments delivered on `output_item.added`, `function_call_arguments.done`, or `output_item.done` without duplicating streamed deltas; parse nested `error.message` on mid-stream error events.
- **Brand-specific reasoning & catalogs**:
  - **OpenRouter**: Parse and replay structured `reasoning_details[]` (`reasoning.text` with signature, `reasoning.summary`, `reasoning.encrypted`).
  - **DeepSeek**: Replay `reasoning_content` on assistant turns and map canonical effort to DeepSeek's `low` / `high` / `max` ladder.
  - **Z.AI / GLM (`zai`, `zai-coding`)**: Replay `reasoning_content`, map effort to `low` / `high` / `max`, and add `glm-5.4`, `glm-5.3`, `glm-5.3-flash`, and `glm-5.3-flashx` to the documented model lists.
  - **Moonshot / Kimi (`moonshot`, `kimi-coding`)**: Replay `reasoning_content` on assistant turns and yield `reasoning_effort` when the caller explicitly sends Moonshot's native `thinking` object.

#### Cohere (v2)
- Round-trip assistant text alongside tool calls via `tool_plan` (including `tool-plan-delta` streaming), supply an empty object schema for parameterless tools, and support `image_url` blocks on user messages.
- Stream and collect `thinking` content blocks (including initial text on `content-start`) and read v2 top-level `usage` (`tokens` / `billed_units` + `cached_tokens`, falling back to `meta`).
- Map `response_format` / `text.format` and `reasoning` / `reasoning_effort` (including `"none"` -> `thinking: { type: "disabled" }`), dropping no-op OpenAI fields that trigger 422s.
- Map `dimensions` -> `output_dimension` on `/v2/embed`, let request-level `input_type` override the instance default, and omit `user`.

#### Ollama & LM Studio
- **Ollama**: Stream `message.thinking` as `StreamChunk::Thinking` and replay assistant thinking text; resolve missing `tool_name` on tool results from prior calls by `tool_call_id`; assign monotonic tool-call indices; move `seed`, `frequency_penalty`, `presence_penalty`, and `top_k` into `options`; map `response_format` / `text.format` to `format`; relay `prompt_eval_cached_count` as `cache_read_tokens`; reject remote image URLs with `Unsupported` instead of silently stripping them.
- **LM Studio**: Preserve the `capabilities` list (LM Studio 0.3.16+) on discovered models.

[v0.6.9]: https://github.com/codefionn/llmleaf/compare/v0.6.8...v0.6.9
[v0.6.8]: https://github.com/codefionn/llmleaf/compare/v0.6.7...v0.6.8
[v0.6.7]: https://github.com/codefionn/llmleaf/compare/v0.6.6...v0.6.7
