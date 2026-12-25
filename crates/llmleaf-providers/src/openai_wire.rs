//! The OpenAI Chat Completions *wire* mapping, shared by every OpenAI-compatible provider.
//!
//! This is the canonical ⇄ OpenAI-JSON translation, factored out so each compatible brand
//! (OpenRouter, Groq, DeepSeek, xAI, Mistral, Together, Fireworks, Perplexity, Azure …)
//! reuses one correct implementation and contributes only its endpoint/auth quirks (decision filter:
//! "A provider quirk goes in that provider's extension, never in the core").

use base64::Engine as _;
use futures::StreamExt;
use llmleaf_model::{
    ChatRequest, ContentPart, Embedding, EmbeddingRequest, EmbeddingResponse, FinishReason,
    Message, Modality, ModelError, ModelInfo, RerankRequest, RerankResponse, RerankResult,
    ResponseStream, Role, SpeechRequest, StreamChunk, Thinking, ToolCallDelta, ToolChoice,
    TranscriptionRequest, TranscriptionResponse, Usage, VoiceInfo,
};
use serde_json::{json, Map, Value};

pub use crate::http::sse_payloads;

/// Canonical request → OpenAI wire JSON. Dialect-specific `extra` fields ride back out verbatim
/// (principle 7).
///
/// `max_tokens_field` selects the output-cap field name per brand: OpenAI/Azure/xAI use
/// `max_completion_tokens` (o-series/reasoning models reject the deprecated `max_tokens`), while
/// most compatible vendors use `max_tokens`.
///
/// `stream` selects the upstream transport: `false` collects the whole response in one shot (the
/// shape used when no incremental output is needed); `true` asks upstream to stream SSE and adds
/// `stream_options.include_usage` so a terminal usage frame still arrives. The `false` branch is
/// byte-identical to the original collect-only mapping.
pub fn request_to_openai(req: &ChatRequest, max_tokens_field: &str, stream: bool) -> Value {
    request_to_openai_with(req, max_tokens_field, ReasoningReplay::Drop, stream)
}

/// How an assistant turn's canonical reasoning parts ([`ContentPart::Thinking`] /
/// [`ContentPart::RedactedThinking`]) are replayed on the chat wire.
///
/// Stock OpenAI Chat Completions has no input field for reasoning, so the default drops these parts at
/// this edge. Some compatible brands *require* the prior reasoning back: DeepSeek's thinking mode
/// answers HTTP 400 when a tool-calling conversation omits `reasoning_content` on earlier assistant
/// turns, and OpenRouter asks for `reasoning_details` to be returned unmodified so signed reasoning
/// (Claude, Gemini thought signatures) survives a tool loop. Those brands opt in; the field names are
/// each brand's documented dialect (principle 7), never sent to a brand that has not opted in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(
    dead_code,
    reason = "the opt-in variants are selected per brand in compat.rs's brand table (not yet wired)"
)]
pub enum ReasoningReplay {
    /// Drop reasoning parts (stock OpenAI and every brand that has not opted in).
    #[default]
    Drop,
    /// One `reasoning_content` string per assistant turn: the open reasoning text, concatenated in
    /// order (DeepSeek thinking mode; OpenRouter accepts it as an alias of `reasoning`).
    ReasoningContent,
    /// OpenRouter's structured shape: the open text under `reasoning` plus a `reasoning_details[]`
    /// array (`reasoning.text` with its `signature`, `reasoning.encrypted` with its `data`), in block
    /// order. It is the same shape llmleaf's own chat surface emits, so signed reasoning round-trips.
    ReasoningDetails,
}

/// [`request_to_openai`] with an explicit [`ReasoningReplay`] policy for assistant-turn reasoning.
/// The brand table picks the policy; the default ([`ReasoningReplay::Drop`]) is byte-identical to
/// [`request_to_openai`].
pub fn request_to_openai_with(
    req: &ChatRequest,
    max_tokens_field: &str,
    reasoning: ReasoningReplay,
    stream: bool,
) -> Value {
    let mut obj = Map::new();
    obj.insert("model".into(), json!(req.model));
    obj.insert(
        "messages".into(),
        Value::Array(
            req.messages
                .iter()
                .map(|m| message_to_openai(m, reasoning))
                .collect(),
        ),
    );
    if let Some(v) = req.max_tokens {
        obj.insert(max_tokens_field.to_string(), json!(v));
    }
    if let Some(v) = req.temperature {
        obj.insert("temperature".into(), json!(v));
    }
    if let Some(v) = req.top_p {
        obj.insert("top_p".into(), json!(v));
    }
    if !req.stop.is_empty() {
        obj.insert("stop".into(), json!(req.stop));
    }
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                let mut function = Map::new();
                function.insert("name".into(), json!(t.name));
                if let Some(desc) = &t.description {
                    function.insert("description".into(), json!(desc));
                }
                // `parameters` is optional on the wire ("omitting it defines a function with an empty
                // parameter list"); a tool declared without a schema is canonical `Null`, and a literal
                // `"parameters": null` is a type error upstream, so it is omitted instead.
                if !t.parameters.is_null() {
                    function.insert("parameters".into(), t.parameters.clone());
                }
                json!({ "type": "function", "function": Value::Object(function) })
            })
            .collect();
        obj.insert("tools".into(), json!(tools));
    }
    if let Some(tc) = &req.tool_choice {
        obj.insert("tool_choice".into(), tool_choice_to_openai(tc));
    }
    if let Some(t) = req.thinking {
        obj.insert("reasoning_effort".into(), json!(thinking_effort(t)));
    }
    // Pass through anything the consumer sent that we don't model (principle 7). `stream_options` is
    // the exception: it qualifies the *upstream transport*, which this mapping chooses (`stream`), not
    // the consumer, so it is handled below.
    for (k, v) in &req.extra {
        if k != "stream_options" {
            obj.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    // The canonical cap went out under `max_tokens_field`; the consumer's spelling of the other alias
    // must not ride along through `extra`, or upstream sees two caps with different values and may
    // honor the larger one.
    if req.max_tokens.is_some() {
        strip_cap_aliases(&mut obj, max_tokens_field);
    }
    obj.insert("stream".into(), json!(stream));
    if stream {
        // Ask upstream to report usage in a terminal SSE frame so the canonical stream still carries
        // token accounting (principle 5: the core relays provider usage, it never counts). Any other
        // option the consumer set (e.g. `include_obfuscation`) is kept.
        let mut opts = match req.extra.get("stream_options") {
            Some(Value::Object(o)) => o.clone(),
            _ => Map::new(),
        };
        opts.insert("include_usage".into(), json!(true));
        obj.insert("stream_options".into(), Value::Object(opts));
    }
    // A collected upstream call (`stream: false`) never carries `stream_options`, even when the
    // consumer streamed and sent one: OpenAI rejects it ("Only set this when you set `stream: true`"),
    // and the gateway re-streams the collected response itself.
    Value::Object(obj)
}

/// Refuse, before any request body is built, pass-through fields that would let an OpenAI-shaped
/// upstream act outside what the core authorized for the calling key:
///   - a non-null `models`: an upstream-side fallback list lets the upstream serve a model the key's
///     allow-list never saw (some routers fall back on any error of the primary, including a
///     moderation refusal the caller can provoke). Fallbacks belong in an llmleaf route;
///   - a non-null raw `previous_response_id`: a continuation must arrive as the canonical
///     [`ChatRequest::previous_response`], so the core's owner check has run on it;
///   - a non-null `conversation`: upstream conversation objects live under the provider credential,
///     which every tenant shares, and llmleaf creates none for a consumer, so any id a consumer can
///     name belongs to the operator or another tenant.
///
/// Each is a [`ModelError::InvalidRequest`]: a client error that no other route should be tried with
/// and that never counts against the provider's health. Every provider that merges `extra` into an
/// OpenAI-shaped body calls this first.
pub fn refuse_shared_state_fields(extra: &Map<String, Value>) -> Result<(), ModelError> {
    let set = |key: &str| extra.get(key).is_some_and(|v| !v.is_null());
    if set("models") {
        return Err(ModelError::InvalidRequest(
            "`models` (an upstream fallback list) is not supported through llmleaf; configure \
             fallbacks as an llmleaf route instead"
                .into(),
        ));
    }
    if set("previous_response_id") {
        return Err(ModelError::InvalidRequest(
            "`previous_response_id` is accepted only on the Responses surface (POST /v1/responses)"
                .into(),
        ));
    }
    if set("conversation") {
        return Err(ModelError::InvalidRequest(
            "`conversation` is not supported through llmleaf; continue with previous_response_id"
                .into(),
        ));
    }
    Ok(())
}

/// The output-cap spellings of the OpenAI chat and Responses wires.
pub(crate) const CAP_ALIASES: [&str; 3] =
    ["max_tokens", "max_completion_tokens", "max_output_tokens"];

/// Remove every output-cap alias except `keep`, the field the canonical `max_tokens` was written to.
/// Call only when the canonical cap is set: then the cap is defined once, by the mapping.
pub(crate) fn strip_cap_aliases(obj: &mut Map<String, Value>, keep: &str) {
    for alias in CAP_ALIASES {
        if alias != keep {
            obj.remove(alias);
        }
    }
}

/// Map the canonical thinking ladder onto OpenAI's `reasoning_effort`. OpenAI exposes only
/// low/medium/high, so the two highest rungs collapse onto `high` (lossy by design — see [`Thinking`]).
/// `pub(crate)` so the Responses wire ([`crate::openai_responses_wire`]) reuses the same lossy mapping
/// for its `reasoning.effort` field rather than duplicating the ladder.
pub(crate) fn thinking_effort(t: Thinking) -> &'static str {
    match t {
        Thinking::Low => "low",
        Thinking::Med => "medium",
        Thinking::High | Thinking::Highx | Thinking::Max => "high",
    }
}

fn tool_choice_to_openai(tc: &ToolChoice) -> Value {
    match tc {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Named(name) => json!({ "type": "function", "function": { "name": name } }),
    }
}

fn message_to_openai(msg: &Message, reasoning: ReasoningReplay) -> Value {
    let role = match msg.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let mut obj = Map::new();
    obj.insert("role".into(), json!(role));

    obj.insert("content".into(), message_content(msg));
    if msg.role == Role::Assistant {
        replay_reasoning(msg, reasoning, &mut obj);
    }

    if !msg.tool_calls.is_empty() {
        let calls: Vec<Value> = msg
            .tool_calls
            .iter()
            .map(|c| {
                json!({
                    "id": c.id,
                    "type": "function",
                    "function": { "name": c.name, "arguments": c.arguments },
                })
            })
            .collect();
        obj.insert("tool_calls".into(), json!(calls));
    }
    if let Some(id) = &msg.tool_call_id {
        obj.insert("tool_call_id".into(), json!(id));
    }
    if let Some(name) = &msg.name {
        obj.insert("name".into(), json!(name));
    }
    Value::Object(obj)
}

/// A message's `content` on the chat wire.
///
/// Reasoning and compaction parts have no chat-wire content shape (reasoning is replayed, when a brand
/// opts in, as a message-level field: [`replay_reasoning`]), so only the remaining parts count:
/// - one text part collapses to a plain string (the common, cheapest case, and the only shape some
///   compatible vendors accept on an assistant turn);
/// - no part left becomes `null` on an assistant turn that carries tool calls (the documented shape)
///   and `""` everywhere else. Never `[]`: OpenAI rejects an empty content array ("expected an array
///   with minimum length 1"), which is exactly what a thinking-only assistant turn before a tool call
///   used to produce;
/// - otherwise an array of typed parts.
fn message_content(msg: &Message) -> Value {
    let mut parts = msg.content.iter().filter(|p| is_wire_content(p));
    let Some(first) = parts.next() else {
        return if msg.role == Role::Assistant && !msg.tool_calls.is_empty() {
            Value::Null
        } else {
            Value::String(String::new())
        };
    };
    let Some(second) = parts.next() else {
        if let ContentPart::Text { text } = first {
            return json!(text);
        }
        return Value::Array(vec![content_part_to_openai(first)]);
    };
    let mut out = vec![
        content_part_to_openai(first),
        content_part_to_openai(second),
    ];
    out.extend(parts.map(content_part_to_openai));
    Value::Array(out)
}

/// Whether a canonical part is carried in the chat wire's `content` array.
fn is_wire_content(part: &ContentPart) -> bool {
    matches!(
        part,
        ContentPart::Text { .. } | ContentPart::ImageUrl { .. } | ContentPart::InputAudio { .. }
    )
}

/// One content part ([`is_wire_content`] parts only) → its typed chat-wire object.
fn content_part_to_openai(part: &ContentPart) -> Value {
    match part {
        ContentPart::Text { text } => json!({ "type": "text", "text": text }),
        ContentPart::ImageUrl { url, detail } => {
            let mut image_url = Map::new();
            image_url.insert("url".into(), json!(url));
            if let Some(detail) = detail {
                image_url.insert("detail".into(), json!(detail));
            }
            json!({ "type": "image_url", "image_url": Value::Object(image_url) })
        }
        ContentPart::InputAudio { data, format } => json!({
            "type": "input_audio",
            "input_audio": { "data": data, "format": format },
        }),
        // Filtered out by `is_wire_content`; reasoning and compaction never reach the content array.
        ContentPart::Thinking { .. }
        | ContentPart::RedactedThinking { .. }
        | ContentPart::Compaction { .. } => Value::Null,
    }
}

/// Replay an assistant turn's reasoning parts as the message-level field the brand's dialect names
/// ([`ReasoningReplay`]). Nothing is added when the turn carries no reasoning, so a turn that never
/// reasoned is sent exactly as before.
fn replay_reasoning(msg: &Message, policy: ReasoningReplay, obj: &mut Map<String, Value>) {
    if policy == ReasoningReplay::Drop {
        return;
    }
    let mut text = String::new();
    let mut details = Vec::new();
    for part in &msg.content {
        match part {
            ContentPart::Thinking {
                thinking,
                signature,
            } => {
                text.push_str(thinking);
                let mut d = Map::new();
                d.insert("type".into(), json!("reasoning.text"));
                d.insert("text".into(), json!(thinking));
                if let Some(sig) = signature {
                    d.insert("signature".into(), json!(sig));
                }
                details.push(Value::Object(d));
            }
            // A Gemini thought signature reads as corrupt encrypted reasoning anywhere else.
            ContentPart::RedactedThinking { data } if !crate::is_gemini_signature(data) => {
                details.push(json!({ "type": "reasoning.encrypted", "data": data }));
            }
            _ => {}
        }
    }
    if details.is_empty() {
        return;
    }
    match policy {
        ReasoningReplay::Drop => {}
        ReasoningReplay::ReasoningContent => {
            // Encrypted blocks have no open text to carry here; the open text is the whole field.
            obj.insert("reasoning_content".into(), Value::String(text));
        }
        ReasoningReplay::ReasoningDetails => {
            if !text.is_empty() {
                obj.insert("reasoning".into(), Value::String(text));
            }
            obj.insert("reasoning_details".into(), Value::Array(details));
        }
    }
}

/// OpenAI response object → canonical chunks (Start, per-choice content/tool calls, Usage, Finish).
pub fn openai_to_chunks(value: Value, fallback_model: &str) -> Vec<StreamChunk> {
    let id = value
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(fallback_model)
        .to_string();

    let mut chunks = vec![StreamChunk::Start { id, model }];

    if let Some(choices) = value.get("choices").and_then(Value::as_array) {
        for choice in choices {
            let index = choice.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
            let message = choice.get("message");

            // Reasoning, ordered ahead of the visible answer it justifies ([`push_reasoning`]).
            if let Some(m) = message {
                push_reasoning(m, index, &mut chunks);
            }

            if let Some(content) = message
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
            {
                if !content.is_empty() {
                    chunks.push(StreamChunk::Content {
                        index,
                        delta: content.to_string(),
                    });
                }
            }

            if let Some(tool_calls) = message
                .and_then(|m| m.get("tool_calls"))
                .and_then(Value::as_array)
            {
                for (i, tc) in tool_calls.iter().enumerate() {
                    let func = tc.get("function");
                    chunks.push(StreamChunk::ToolCall {
                        index,
                        call: ToolCallDelta {
                            index: i as u32,
                            id: tc.get("id").and_then(Value::as_str).map(str::to_owned),
                            name: func
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                            arguments: func
                                .and_then(|f| f.get("arguments"))
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                        },
                    });
                }
            }

            let reason = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .map(map_finish)
                .unwrap_or(FinishReason::Stop);
            chunks.push(StreamChunk::Finish { index, reason });
        }
    }

    if let Some(usage) = value.get("usage").filter(|u| u.is_object()) {
        chunks.push(StreamChunk::Usage(openai_usage(usage)));
    }

    chunks
}

/// An OpenAI-style `usage` object → canonical [`Usage`], shared by the collected and streaming paths.
/// Every field is relayed, never computed (principle 5): cache hits via [`openai_cache_read_tokens`],
/// and OpenRouter's `cost` (the USD amount it charged, "always included" in its usage) as
/// `cost_usd`, the same field the Responses wire relays. Absent cost (stock OpenAI) stays `None` so
/// the pricing dataset can fill it downstream.
fn openai_usage(usage: &Value) -> Usage {
    let count = |k: &str| usage.get(k).and_then(Value::as_u64).unwrap_or(0);
    Usage {
        prompt_tokens: count("prompt_tokens"),
        completion_tokens: count("completion_tokens"),
        total_tokens: count("total_tokens"),
        cost_usd: usage.get("cost").and_then(Value::as_f64),
        cache_read_tokens: openai_cache_read_tokens(usage),
        // OpenAI-wire caching is automatic: there is no client-driven cache write to relay.
        cache_creation_tokens: 0,
    }
}

/// The non-empty reasoning text of one OpenRouter `reasoning_details[]` entry, if it carries any.
fn detail_text(d: &Value) -> Option<&str> {
    match d.get("type").and_then(Value::as_str) {
        Some("reasoning.text") => d.get("text").and_then(Value::as_str),
        Some("reasoning.summary") => d.get("summary").and_then(Value::as_str),
        _ => None,
    }
    .filter(|t| !t.is_empty())
}

/// Reasoning carried on a response `message` or a streaming `delta` → canonical chunks, in order.
///
/// Open text arrives as OpenRouter's `reasoning` or DeepSeek/Moonshot/Z.ai's `reasoning_content`
/// string. OpenRouter additionally sends `reasoning_details[]`, the structured form it asks clients to
/// replay unmodified: `reasoning.text` (`text` + `signature`), `reasoning.summary` (`summary`), and
/// `reasoning.encrypted` (`data`). When the details carry the reasoning text they are the source (so
/// each block's signature lands right after its own text, keeping multi-block order exact) and the
/// duplicate flat string is skipped; otherwise the flat string supplies the text and the details only
/// contribute signatures and encrypted blocks. Stock OpenAI keeps reasoning server-side and sends none.
fn push_reasoning(container: &Value, index: u32, out: &mut Vec<StreamChunk>) {
    let details = container
        .get("reasoning_details")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let text_in_details = details.iter().any(|d| detail_text(d).is_some());
    if !text_in_details {
        if let Some(text) = container
            .get("reasoning")
            .or_else(|| container.get("reasoning_content"))
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
        {
            out.push(StreamChunk::Thinking {
                index,
                delta: text.to_string(),
            });
        }
    }
    for d in details {
        if let Some(text) = detail_text(d) {
            out.push(StreamChunk::Thinking {
                index,
                delta: text.to_string(),
            });
        }
        let field = |k: &str| d.get(k).and_then(Value::as_str).filter(|s| !s.is_empty());
        match d.get("type").and_then(Value::as_str) {
            Some("reasoning.text") => {
                if let Some(signature) = field("signature") {
                    out.push(StreamChunk::ThinkingSignature {
                        index,
                        signature: signature.to_string(),
                    });
                }
            }
            Some("reasoning.encrypted") => {
                if let Some(data) = field("data") {
                    out.push(StreamChunk::RedactedThinking {
                        index,
                        data: data.to_string(),
                    });
                }
            }
            _ => {}
        }
    }
}

/// Cache-read (hit) input tokens from an OpenAI-style `usage` object. OpenAI and OpenRouter (a
/// first-class OpenAI-compatible provider) report this as `prompt_tokens_details.cached_tokens` under
/// automatic prompt caching; DeepSeek reports `prompt_cache_hit_tokens`. Either maps to the canonical
/// cache-read counter; absent (most compatible vendors) → 0.
fn openai_cache_read_tokens(usage: &Value) -> u64 {
    usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .or_else(|| usage.get("prompt_cache_hit_tokens").and_then(Value::as_u64))
        // Moonshot/Kimi report cache hits as a top-level `cached_tokens`.
        .or_else(|| usage.get("cached_tokens").and_then(Value::as_u64))
        .unwrap_or(0)
}

fn map_finish(reason: &str) -> FinishReason {
    match reason {
        "length" => FinishReason::Length,
        "tool_calls" | "function_call" => FinishReason::ToolCalls,
        "content_filter" => FinishReason::ContentFilter,
        // OpenRouter ends a stream that failed after the 200 with `finish_reason: "error"` (alongside a
        // top-level `error` object, see [`openai_error_frame`]); it must not read as a clean stop.
        "error" => FinishReason::Error,
        _ => FinishReason::Stop,
    }
}

// ---------------------------------------------------------------------------------------------
// Incremental streaming (SSE): one `chat.completion.chunk` → canonical chunks
// ---------------------------------------------------------------------------------------------

/// One OpenAI `chat.completion.chunk` (the JSON after `data: `, never `[DONE]`) → canonical chunks.
///
/// The streaming mirror of [`openai_to_chunks`]: it reads `choices[].delta` (not `.message`) and the
/// final `include_usage` frame's top-level `usage`. `seen_start` guards the single opening
/// [`StreamChunk::Start`]: the first frame carries the response id/model and emits it, later frames do
/// not. Streaming tool-call deltas carry their own `index`, so it is read from the frame rather than
/// synthesized by enumeration.
pub fn openai_chunk_to_canonical(
    value: &Value,
    seen_start: &mut bool,
    fallback_model: &str,
) -> Vec<StreamChunk> {
    let mut out = Vec::new();

    if !*seen_start {
        let id = value
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let model = value
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(fallback_model)
            .to_string();
        out.push(StreamChunk::Start { id, model });
        *seen_start = true;
    }

    if let Some(choices) = value.get("choices").and_then(Value::as_array) {
        for choice in choices {
            let index = choice.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
            let delta = choice.get("delta");

            // Reasoning deltas map exactly like the collected mirror above ([`push_reasoning`]).
            if let Some(d) = delta {
                push_reasoning(d, index, &mut out);
            }

            if let Some(content) = delta.and_then(|d| d.get("content")).and_then(Value::as_str) {
                if !content.is_empty() {
                    out.push(StreamChunk::Content {
                        index,
                        delta: content.to_string(),
                    });
                }
            }

            if let Some(tool_calls) = delta
                .and_then(|d| d.get("tool_calls"))
                .and_then(Value::as_array)
            {
                for tc in tool_calls {
                    let func = tc.get("function");
                    out.push(StreamChunk::ToolCall {
                        index,
                        call: ToolCallDelta {
                            index: tc.get("index").and_then(Value::as_u64).unwrap_or(0) as u32,
                            id: tc.get("id").and_then(Value::as_str).map(str::to_owned),
                            name: func
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                            arguments: func
                                .and_then(|f| f.get("arguments"))
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                        },
                    });
                }
            }

            if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                out.push(StreamChunk::Finish {
                    index,
                    reason: map_finish(reason),
                });
            }
        }
    }

    if let Some(usage) = value.get("usage").filter(|u| u.is_object()) {
        out.push(StreamChunk::Usage(openai_usage(usage)));
    }

    out
}

/// Stream an OpenAI-wire SSE chat response into canonical chunks.
///
/// The shared streaming core for every OpenAI-wire provider that asks upstream for `stream:true` — the
/// compat family ([`crate::compat`]) and LM Studio's `/api/v0` ([`crate::lmstudio`]). It owns the rolling
/// SSE buffer, rejoins each `data:` frame via [`sse_payloads`] (a frame split across TCP reads is
/// stitched back together), maps every `chat.completion.chunk` through [`openai_chunk_to_canonical`], and
/// stops at the `[DONE]` sentinel — tokens flow as they arrive (principle 4), never collected then
/// replayed. `model` is the fallback id stamped on the opening [`StreamChunk::Start`] when a frame omits
/// one. A transport error becomes [`ModelError::Unavailable`] (fallback-eligible); an undecodable frame
/// becomes [`ModelError::Mapping`].
pub fn openai_sse_to_stream(body: crate::transport::BytesStream, model: String) -> ResponseStream {
    openai_sse_to_stream_checked(body, model, |_| None)
}

/// [`openai_sse_to_stream`] with a per-frame envelope check, for a brand that can smuggle an error
/// into a 2xx SSE frame (MiniMax's `base_resp` — see [`crate::compat`]). `check` runs on every decoded
/// frame *before* canonical mapping; a `Some(err)` ends the stream with that error instead of mapping
/// the frame. The brand-specific classification lives at the provider edge (the caller passes it in);
/// this shared core only provides the hook, and the plain [`openai_sse_to_stream`] passes a no-op.
pub fn openai_sse_to_stream_checked(
    body: crate::transport::BytesStream,
    model: String,
    check: fn(&Value) -> Option<ModelError>,
) -> ResponseStream {
    Box::pin(async_stream::stream! {
        let mut bytes = body;
        let mut buf: Vec<u8> = Vec::with_capacity(1024);
        let mut seen_start = false;
        let mut done = false;
        while let Some(item) = bytes.next().await {
            let chunk = match item {
                Ok(b) => b,
                Err(e) => {
                    // The transport already mapped this to the canonical taxonomy.
                    yield Err(e);
                    return;
                }
            };
            for payload in sse_payloads(&mut buf, &chunk) {
                if payload == "[DONE]" {
                    done = true;
                    break;
                }
                match serde_json::from_str::<Value>(&payload) {
                    Ok(v) => {
                        if let Some(e) = openai_error_frame(&v).or_else(|| check(&v)) {
                            yield Err(e);
                            return;
                        }
                        for c in openai_chunk_to_canonical(&v, &mut seen_start, &model) {
                            yield Ok(c);
                        }
                    }
                    Err(e) => {
                        yield Err(ModelError::Mapping(e.to_string()));
                        return;
                    }
                }
            }
            if done {
                break;
            }
        }
    })
}

/// An error delivered inside a 2xx body: a frame (or collected body) with a top-level `error` object.
///
/// Once an upstream has sent its 200 headers it can only report a later failure in the body. OpenRouter
/// documents this for Chat Completions: the stream "ends with a chunk that carries a top-level `error`"
/// (`{ code, message, metadata? }`, `code` mirroring an HTTP status) plus `finish_reason: "error"`,
/// and a non-streaming body "may hold only an `error` object with no `choices`". vLLM and other
/// OpenAI-compatible servers use the same `{ "error": { … } }` envelope. Mapping it to an error, rather
/// than a stream that merely stops, keeps a truncated answer from reading as a successful one. The
/// status is the numeric `code` when it is an HTTP error status, else 502 (an upstream failure).
/// `pub` so a collected chat call can apply the same check to its JSON body.
pub fn openai_error_frame(value: &Value) -> Option<ModelError> {
    let err = value.get("error").filter(|e| !e.is_null())?;
    let message = err
        .get("message")
        .and_then(Value::as_str)
        .or_else(|| err.as_str())
        .unwrap_or("upstream reported an error mid-response")
        .to_string();
    let status = err
        .get("code")
        .and_then(Value::as_u64)
        .filter(|c| (400..=599).contains(c))
        .map_or(502, |c| c as u16);
    Some(ModelError::Upstream { status, message })
}

// ---------------------------------------------------------------------------------------------
// Embeddings (`/embeddings`)
// ---------------------------------------------------------------------------------------------

/// Canonical embeddings request → OpenAI wire JSON. We always ask upstream for `float` vectors so the
/// canonical representation stays `Vec<f32>`; the *consumer* surface re-encodes to base64 if asked
/// (a documented edge mapping, not a silent change to what the provider returns).
pub fn embedding_request_to_openai(req: &EmbeddingRequest) -> Value {
    let mut obj = Map::new();
    obj.insert("model".into(), json!(req.model));
    obj.insert("input".into(), json!(req.input));
    obj.insert("encoding_format".into(), json!("float"));
    if let Some(d) = req.dimensions {
        obj.insert("dimensions".into(), json!(d));
    }
    for (k, v) in &req.extra {
        obj.entry(k.clone()).or_insert_with(|| v.clone());
    }
    Value::Object(obj)
}

/// OpenAI embeddings response → canonical [`EmbeddingResponse`]. Vectors are `float` (we requested so);
/// usage carries `prompt_tokens`/`total_tokens` (there is no completion side for embeddings).
pub fn openai_to_embeddings(value: Value, fallback_model: &str) -> EmbeddingResponse {
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(fallback_model)
        .to_string();

    let mut embeddings = Vec::new();
    if let Some(data) = value.get("data").and_then(Value::as_array) {
        for (i, item) in data.iter().enumerate() {
            let index = item
                .get("index")
                .and_then(Value::as_u64)
                .map(|n| n as u32)
                .unwrap_or(i as u32);
            let vector = item
                .get("embedding")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_f64().map(|f| f as f32))
                        .collect()
                })
                .unwrap_or_default();
            embeddings.push(Embedding { index, vector });
        }
    }

    let usage = value
        .get("usage")
        .map(|u| Usage {
            prompt_tokens: u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
            completion_tokens: 0,
            total_tokens: u.get("total_tokens").and_then(Value::as_u64).unwrap_or(0),
            cost_usd: None,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
        })
        .unwrap_or_default();

    EmbeddingResponse {
        model,
        embeddings,
        usage,
    }
}

// ---------------------------------------------------------------------------------------------
// Rerank (`/rerank`)
// ---------------------------------------------------------------------------------------------

/// Canonical rerank request → the Jina/Cohere-compatible `/v1/rerank` JSON that Together, OpenRouter,
/// Jina, Voyage, SiliconFlow and self-hosted vLLM/Infinity/TEI all accept: `{ model, query, documents,
/// top_n?, return_documents? }`. Each document rides out verbatim — a plain string or the structured
/// object the consumer sent (multimodal `{ text?, image? }`) — and dialect-specific `extra` fields
/// (`max_tokens_per_doc`, `truncation`, …) merge back in (principle 7).
pub fn rerank_request_to_openai(req: &RerankRequest) -> Value {
    let mut obj = Map::new();
    obj.insert("model".into(), json!(req.model));
    obj.insert("query".into(), json!(req.query));
    obj.insert("documents".into(), json!(req.documents));
    if let Some(n) = req.top_n {
        obj.insert("top_n".into(), json!(n));
    }
    if let Some(rd) = req.return_documents {
        obj.insert("return_documents".into(), json!(rd));
    }
    for (k, v) in &req.extra {
        obj.entry(k.clone()).or_insert_with(|| v.clone());
    }
    Value::Object(obj)
}

/// Jina/Cohere-compatible `/v1/rerank` response → canonical [`RerankResponse`]. Reads `results[]`
/// (`index`, `relevance_score`, optional echoed `document`) and relays the billed usage: token-billed
/// upstreams (Jina/Voyage/OpenRouter) report `usage.total_tokens`, a Cohere-compatible one (Together)
/// reports `meta.billed_units.search_units` — carried into `total_tokens` as its billed count (the core
/// relays, never computes — principle 5).
pub fn openai_to_rerank(value: Value, fallback_model: &str) -> RerankResponse {
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(fallback_model)
        .to_string();

    let mut results = Vec::new();
    if let Some(items) = value.get("results").and_then(Value::as_array) {
        for (i, item) in items.iter().enumerate() {
            let index = item
                .get("index")
                .and_then(Value::as_u64)
                .map(|n| n as u32)
                .unwrap_or(i as u32);
            let relevance_score = item
                .get("relevance_score")
                .and_then(Value::as_f64)
                .map(|f| f as f32)
                .unwrap_or(0.0);
            // Echoed back only when the consumer asked (`return_documents`); carried verbatim so a
            // structured/multimodal document round-trips unchanged.
            let document = item.get("document").filter(|v| !v.is_null()).cloned();
            results.push(RerankResult {
                index,
                relevance_score,
                document,
            });
        }
    }

    RerankResponse {
        model,
        results,
        usage: rerank_usage(&value),
    }
}

/// Relay a rerank response's billed usage. Prefers a token-billed `usage.total_tokens`; falls back to a
/// Cohere-compatible `meta.billed_units.{search_units,total_tokens,input_tokens}`. Zero when neither is
/// present (never fabricated).
fn rerank_usage(value: &Value) -> Usage {
    let total = value
        .get("usage")
        .and_then(|u| u.get("total_tokens"))
        .and_then(Value::as_u64)
        .or_else(|| {
            let billed = value.get("meta").and_then(|m| m.get("billed_units"))?;
            billed
                .get("search_units")
                .and_then(Value::as_u64)
                .or_else(|| billed.get("total_tokens").and_then(Value::as_u64))
                .or_else(|| billed.get("input_tokens").and_then(Value::as_u64))
        })
        .unwrap_or(0);
    Usage {
        prompt_tokens: total,
        completion_tokens: 0,
        total_tokens: total,
        cost_usd: None,
        cache_read_tokens: 0,
        cache_creation_tokens: 0,
    }
}

// ---------------------------------------------------------------------------------------------
// Speech (`/audio/speech`) and transcription (`/audio/transcriptions`)
// ---------------------------------------------------------------------------------------------

/// Canonical speech request → OpenAI wire JSON. OpenAI's own response is the raw audio file (the
/// provider streams it as bytes), but some OpenAI-wire brands wrap it in JSON — see
/// [`decode_speech_envelope`] for that path.
/// `voice_field` is the name the brand reads the voice from (`voice`, or Mistral's `voice_id`).
pub fn speech_request_to_openai(req: &SpeechRequest, voice_field: &str) -> Value {
    let mut obj = Map::new();
    obj.insert("model".into(), json!(req.model));
    obj.insert("input".into(), json!(req.input));
    obj.insert(voice_field.into(), json!(req.voice));
    if let Some(fmt) = &req.response_format {
        obj.insert("response_format".into(), json!(fmt));
    }
    if let Some(speed) = req.speed {
        obj.insert("speed".into(), json!(speed));
    }
    for (k, v) in &req.extra {
        obj.entry(k.clone()).or_insert_with(|| v.clone());
    }
    Value::Object(obj)
}

/// Lift the audio bytes out of a JSON-enveloped TTS response. Where OpenAI returns the audio file as
/// the raw `POST /v1/audio/speech` body, Mistral instead returns `{ "audio_data": "<base64>" }` — a
/// JSON object with the audio base64-encoded. This decodes that payload back to raw bytes. Returns
/// `None` when there is no decodable `audio_data` string (the caller surfaces that as a mapping error);
/// it is only consulted when the upstream marked the body `application/json`, so a missing field is a
/// genuine schema mismatch, not the ordinary raw-bytes path.
pub fn decode_speech_envelope(value: &Value) -> Option<Vec<u8>> {
    let b64 = value.get("audio_data")?.as_str()?;
    base64::engine::general_purpose::STANDARD.decode(b64).ok()
}

/// OpenAI's documented TTS voice catalog. OpenAI has no list-voices API — the set is published, not
/// fetchable — so it is declared statically here (SOUL: static provider data is a const in the provider,
/// not a bundled dataset). The catalog is per-model: `tts-1`/`tts-1-hd` ship the original six voices;
/// the `gpt-4o`-family speech models add five expressive voices. Other OpenAI-wire brands have no
/// published voice set, so they report the modality unsupported rather than guess.
pub fn openai_voices(model: &str) -> Vec<VoiceInfo> {
    const CLASSIC: &[&str] = &["alloy", "echo", "fable", "onyx", "nova", "shimmer"];
    const EXPRESSIVE: &[&str] = &["ash", "ballad", "coral", "sage", "verse"];
    let mut ids: Vec<&str> = CLASSIC.to_vec();
    if model.contains("gpt-4o") {
        ids.extend_from_slice(EXPRESSIVE);
    }
    ids.into_iter()
        .map(|id| VoiceInfo {
            id: id.to_string(),
            name: None,
            languages: Vec::new(),
            extra: Map::new(),
        })
        .collect()
}

/// The OpenAI speech model id `brand` would serve for `model` when an OpenAI voice catalog applies, or
/// `None` for a brand with no OpenAI voices. A brand either *is* OpenAI directly, or proxies it under a
/// `vendor/model` namespace (OpenRouter's `openai/<model>`), in which case the namespace is stripped so
/// [`openai_voices`] scopes on the real OpenAI model id (e.g. the `gpt-4o` family's expressive voices).
/// Keeping this here puts the namespace quirk in the wire layer every compatible brand already shares
/// (decision filter: a provider quirk lives at the edge, never in the core).
pub fn openai_speech_model<'a>(brand: &str, model: &'a str) -> Option<&'a str> {
    match brand {
        // Azure OpenAI deployments serve OpenAI's own speech models, so the same voice catalog applies
        // (the model here is the deployment name, which only affects the gpt-4o expressive-voice check).
        "openai" | "azure-openai" => Some(model),
        // OpenRouter addresses upstreams as `vendor/model`; its `openai/*` ids reach OpenAI's own
        // speech endpoint, so OpenAI's voice catalog applies to them.
        "openrouter" => model.strip_prefix("openai/"),
        _ => None,
    }
}

/// Mistral's `GET /v1/audio/voices` reply → canonical voices. The body wraps the list in `items`
/// (paginated: `{ "items": [ { id, slug?, name, … } ], "total", … }`); a bare array is tolerated too.
/// The canonical voice id must be what `SpeechRequest::voice` accepts: preset voices are addressed by
/// their `slug` (`en_paul_excited`), while the raw `id` is an opaque uuid — so `slug` wins when present
/// and `id` is the fallback (entries with neither are skipped; a displaced uuid stays in `extra` under
/// its original `id` key). `name` and a string-array `languages` are lifted into the canonical fields,
/// and every other field (e.g. `created_at`, `user_id`) rides through verbatim in `extra`
/// (principle 7) — so the mapping does not depend on Mistral's exact, evolving schema.
pub fn mistral_voices_to_canonical(value: Value) -> Vec<VoiceInfo> {
    let items = match &value {
        Value::Object(obj) => obj.get("items").and_then(Value::as_array).cloned(),
        Value::Array(arr) => Some(arr.clone()),
        _ => None,
    };
    let Some(items) = items else {
        return Vec::new();
    };
    items
        .into_iter()
        .filter_map(|item| {
            let Value::Object(mut obj) = item else {
                return None;
            };
            let as_string = |v: Value| match v {
                Value::String(s) if !s.is_empty() => Some(s),
                _ => None,
            };
            let uuid = obj.remove("id").and_then(as_string);
            let slug = obj.remove("slug").and_then(as_string);
            let id = match (slug, uuid) {
                (Some(slug), Some(uuid)) => {
                    // The slug is the synthesis-time handle; the uuid still rides along verbatim.
                    obj.insert("id".into(), Value::String(uuid));
                    slug
                }
                (Some(slug), None) => slug,
                (None, Some(uuid)) => uuid,
                (None, None) => return None,
            };
            let name = obj.remove("name").and_then(|v| match v {
                Value::String(s) => Some(s),
                _ => None,
            });
            let languages = obj
                .remove("languages")
                .and_then(|v| v.as_array().cloned())
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            // Everything left over is preserved verbatim (created_at, user_id, vendor extras, …).
            Some(VoiceInfo {
                id,
                name,
                languages,
                extra: obj,
            })
        })
        .collect()
}

/// Parse an OpenAI-wire `GET /models` listing into canonical [`ModelInfo`]s. ONE tolerant parser for
/// the whole OpenAI-compatible family: OpenAI returns id-only; OpenRouter adds `context_length`,
/// `pricing` (per-TOKEN strings) and `architecture`; Together is a bare top-level array with `pricing`
/// (per-Mtok numbers) + `context_length`; Groq adds `context_window` + `max_completion_tokens` (plus an
/// `active` flag the provider layer filters on, preserved here verbatim); Cerebras's public catalog nests
/// the caps under `limits` (`max_context_length`/`max_completion_tokens`) and prices per-TOKEN under
/// `pricing.prompt`/`completion`; some surfaces wrap the list under a `models[]` array and key items by
/// `key`; DeepInfra returns a bare array keyed by `model_name`; NIM may report `max_model_len`. This
/// reads the *union* of those shapes and leaves every field a given response omits as `None` — it never
/// guesses (SOUL). Gaps are enhanced downstream from the bundled dataset.
pub fn openai_wire_models_to_canonical(value: Value) -> Vec<ModelInfo> {
    // Wrapper: a bare array (Together), else `data` (OpenAI family), else a `models` array (tolerated).
    let items = match value {
        Value::Array(arr) => arr,
        Value::Object(mut obj) => obj
            .remove("data")
            .or_else(|| obj.remove("models"))
            .and_then(|v| match v {
                Value::Array(a) => Some(a),
                _ => None,
            })
            .unwrap_or_default(),
        _ => Vec::new(),
    };
    items.into_iter().filter_map(model_item_to_info).collect()
}

/// Map one OpenAI-wire model object to [`ModelInfo`]. `None` (skipped) when it has no string id.
fn model_item_to_info(item: Value) -> Option<ModelInfo> {
    let Value::Object(mut obj) = item else {
        return None;
    };
    // id: `id` (OpenAI family), `key` (tolerated alternative), or DeepInfra's documented
    // `model_name`. Required — never fabricated.
    let id = wire_take_str(&mut obj, "id")
        .or_else(|| wire_take_str(&mut obj, "key"))
        .or_else(|| wire_take_str(&mut obj, "model_name"))?;
    let mut info = ModelInfo::new(id);
    info.name = wire_take_str(&mut obj, "name").or_else(|| wire_take_str(&mut obj, "display_name"));
    // xAI's richer `/language-models` response puts modality arrays at the top level. Preserve them
    // in the canonical architecture block so both coarse filtering and fine-grained rendering see
    // the same explicit provider metadata.
    if !obj.contains_key("architecture")
        && (obj.contains_key("input_modalities") || obj.contains_key("output_modalities"))
    {
        obj.insert(
            "architecture".into(),
            json!({
                "input_modalities": obj.get("input_modalities"),
                "output_modalities": obj.get("output_modalities"),
            }),
        );
    }
    info.modality = wire_modality(&obj);
    // The nested `limits` source is Cerebras's public-catalog model-cap object; only its
    // `max_context_length`/`max_completion_tokens` keys are token caps (sibling rate limits like
    // `requests_per_minute` are NOT caps and are left in `extra`). It is probed last, so a brand that
    // reports a cap at top level (or under OpenRouter's `top_provider`) still wins.
    info.max_context = wire_first_u32(
        &obj,
        &[
            "context_window",
            "context_length",
            "max_context_length",
            "max_model_len",
        ],
    )
    .or_else(|| wire_nested_u32(&obj, "top_provider", "context_length"))
    .or_else(|| wire_nested_u32(&obj, "limits", "max_context_length"));
    info.max_output = wire_first_u32(&obj, &["max_completion_tokens", "max_output_tokens"])
        .or_else(|| wire_nested_u32(&obj, "top_provider", "max_completion_tokens"))
        .or_else(|| wire_nested_u32(&obj, "limits", "max_completion_tokens"));
    // Pricing differs by brand AND unit: OpenRouter `pricing.prompt`/`completion` are per-TOKEN decimal
    // STRINGS (×1e6 → per-Mtok); Together `pricing.input`/`output` are per-Mtok NUMBERS (verbatim). A
    // `<0` sentinel ("-1") means "not priced" → None; `0` is a real free rate → Some(0.0).
    if let Some(p) = obj.get("pricing").and_then(Value::as_object) {
        info.input_per_mtok = wire_price(p, "prompt", "input");
        info.output_per_mtok = wire_price(p, "completion", "output");
    }
    // max_thinking stays None — no compat brand's /models publishes a reasoning-budget number.
    // OpenRouter-style param metadata, captured verbatim when reported (other brands omit these):
    // `supported_parameters` is a positive string list — authoritative, so it passes straight through;
    // `default_parameters` is the recommended-values object. Lifted out of `extra` into typed fields so
    // the catalog surface renders them first-class. Their absence leaves the typed fields empty/None,
    // and the catalog computes a list from modality instead.
    if let Some(Value::Array(a)) = obj.remove("supported_parameters") {
        info.supported_parameters = Some(
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect(),
        );
    }
    if let Some(Value::Object(m)) = obj.remove("default_parameters") {
        info.default_parameters = m;
    }
    obj.remove("object"); // structural discriminator, not data
    info.extra = obj;
    Some(info)
}

/// Remove and return a non-empty string field.
fn wire_take_str(obj: &mut Map<String, Value>, key: &str) -> Option<String> {
    match obj.remove(key) {
        Some(Value::String(s)) if !s.is_empty() => Some(s),
        _ => None,
    }
}

/// A token count as u32, accepting a JSON number or a numeric string (some upstreams stringify int64).
fn wire_u32(v: &Value) -> Option<u32> {
    v.as_u64()
        .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
        .map(|n| n.min(u32::MAX as u64) as u32)
}

fn wire_first_u32(obj: &Map<String, Value>, keys: &[&str]) -> Option<u32> {
    keys.iter().find_map(|k| obj.get(*k).and_then(wire_u32))
}

fn wire_nested_u32(obj: &Map<String, Value>, parent: &str, key: &str) -> Option<u32> {
    obj.get(parent)
        .and_then(Value::as_object)
        .and_then(|o| o.get(key))
        .and_then(wire_u32)
}

/// Resolve a price to USD-per-Mtok. `per_token_key` carries an OpenRouter-style per-token value
/// (string or number; scaled ×1e6); `per_mtok_key` carries a Together-style per-Mtok value (verbatim).
/// A negative value is the "unpriced" sentinel → `None`; `0` is a real free rate → `Some(0.0)`.
fn wire_price(p: &Map<String, Value>, per_token_key: &str, per_mtok_key: &str) -> Option<f64> {
    if let Some(x) = p.get(per_token_key).and_then(wire_f64) {
        return (x >= 0.0).then_some(x * 1_000_000.0);
    }
    if let Some(x) = p.get(per_mtok_key).and_then(wire_f64) {
        return (x >= 0.0).then_some(x);
    }
    None
}

fn wire_f64(v: &Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok()))
}

/// Infer modality from explicit catalog signals only — NEVER from an id substring (SOUL: no guessing).
/// `type` (Together and similar), then OpenRouter `architecture.{input,output}_modalities`, then Azure
/// `capabilities`. `None` when no signal is decisive.
fn wire_modality(obj: &Map<String, Value>) -> Option<Modality> {
    if let Some(t) = obj.get("type").and_then(Value::as_str) {
        match t.to_ascii_lowercase().as_str() {
            "chat" | "language" | "code" | "llm" | "vlm" => return Some(Modality::Llm),
            "embedding" | "embeddings" | "embed" => return Some(Modality::Embedding),
            "rerank" | "reranker" | "rank" => return Some(Modality::Rerank),
            _ => {} // image / moderation / … → no canonical modality
        }
    }
    // OpenRouter (and look-alikes) describe a model by the modalities it accepts and emits. Decide from
    // BOTH sides: audio OUT is text→speech (TTS); audio IN with text OUT is speech→text (STT). Without
    // the input side an STT model (audio in, text out — e.g. Voxtral/Whisper) collapses to `llm` and is
    // unreachable via `?type=stt`. Only decide when the output side is reported (we never guess output).
    if let Some(arch) = obj.get("architecture").and_then(Value::as_object) {
        let list = |key: &str| -> Vec<&str> {
            arch.get(key)
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default()
        };
        let has_audio = |m: &[&str]| m.iter().any(|x| *x == "audio" || *x == "speech");
        let has_vision = |m: &[&str]| m.iter().any(|x| *x == "image" || *x == "video");
        let outs = list("output_modalities");
        let ins = list("input_modalities");
        // Decisions is a separate output kind in OpenRouter's catalog. It must win before the
        // general text branch: a decisions model may also accept text, but it does not implement
        // chat and would otherwise be advertised as an LLM.
        if outs.contains(&"decisions") {
            return Some(Modality::Decisions);
        }
        // Vector and score outputs are what llmleaf's own catalog (and OpenRouter's embedding
        // listings) report for embedding and rerank models.
        if outs.contains(&"embeddings") {
            return Some(Modality::Embedding);
        }
        if outs.contains(&"scores") {
            return Some(Modality::Rerank);
        }
        if has_audio(&outs) {
            return Some(Modality::Tts);
        }
        // OpenRouter labels a speech-to-text model's output `transcription` (not `text`) — e.g. Voxtral
        // Mini Transcribe / gpt-4o-transcribe report `modality: "audio->transcription"`. That is an
        // explicit catalog signal (audio in → transcribed text out), so it is STT, not a guess. Without
        // this they fall through to `None` and are unreachable via `?type=stt`.
        if outs.contains(&"transcription") {
            return Some(Modality::Stt);
        }
        if outs.contains(&"text") {
            // Text out with audio in is speech-to-text ONLY when audio is the model's *distinguishing*
            // rich input. A natively-multimodal chat LLM — Gemini (`text+image+video+file+audio->text`),
            // GPT-4o — also accepts audio, but its image/video inputs betray a general language model;
            // classifying it STT would hide the whole Gemini catalog from `?type=llm` (its normal home)
            // and mis-file it under `?type=stt`. A true STT model (Voxtral/Whisper: audio[+text] in, no
            // vision) has no such vision input, so it still resolves to STT.
            return Some(if has_audio(&ins) && !has_vision(&ins) {
                Modality::Stt
            } else {
                Modality::Llm
            });
        }
    }
    if let Some(caps) = obj.get("capabilities").and_then(Value::as_object) {
        let on = |k: &str| caps.get(k).and_then(Value::as_bool).unwrap_or(false);
        // Mistral's `/v1/models` describes each model with a `capabilities` object (Azure reuses the
        // shape with its own keys). These are explicit, dedicated capability flags — not id guesses
        // (SOUL) — and they are the ONLY modality signal Mistral publishes: its `type` is always
        // "base" and it carries no `architecture` block, so without reading them every Mistral model
        // (chat, TTS, STT alike) collapses to `None` and vanishes from `?type=` filters.
        //
        // Dedicated speech synthesis (`audio_speech`) is TTS. A transcription model
        // (`audio_transcription`/`_realtime`) is STT — but only absent `vision`: a general vision LLM
        // that also transcribes stays LLM, mirroring the audio-in guard in the `architecture` path
        // above (Voxtral has no vision, so it still resolves to STT). Bare `audio` is an audio *input*
        // for multimodal chat, not a modality of its own, so it defers to `completion_chat` (→ LLM).
        if on("audio_speech") {
            return Some(Modality::Tts);
        }
        if (on("audio_transcription") || on("audio_transcription_realtime")) && !on("vision") {
            return Some(Modality::Stt);
        }
        if on("embeddings") {
            return Some(Modality::Embedding);
        }
        if on("completion_chat") || on("chat_completion") || on("completion") {
            return Some(Modality::Llm);
        }
    }
    None
}

/// The audio MIME type for a `response_format`, used when the upstream response omits a `Content-Type`.
pub fn audio_content_type(format: Option<&str>) -> &'static str {
    match format.unwrap_or("mp3") {
        "mp3" => "audio/mpeg",
        // OpenAI returns opus framed in an Ogg container, not a raw opus stream.
        "opus" => "audio/ogg",
        "aac" => "audio/aac",
        "flac" => "audio/flac",
        "wav" => "audio/wav",
        "pcm" => "audio/pcm",
        _ => "application/octet-stream",
    }
}

/// OpenAI transcription response (`json`/`verbose_json`) → canonical [`TranscriptionResponse`]. We
/// always drive the upstream toward a JSON shape, so `text` is present; `language`/`duration`/`usage`
/// ride along when the model reports them.
pub fn openai_to_transcription(value: Value) -> TranscriptionResponse {
    let text = value
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let language = value
        .get("language")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let duration = value
        .get("duration")
        .and_then(Value::as_f64)
        .map(|f| f as f32);
    let usage = value
        .get("usage")
        .map(|u| {
            let prompt = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
            let completion = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
            Usage {
                prompt_tokens: prompt,
                completion_tokens: completion,
                total_tokens: u
                    .get("total_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(prompt + completion),
                cost_usd: None,
                cache_read_tokens: 0,
                cache_creation_tokens: 0,
            }
        })
        .unwrap_or_default();
    TranscriptionResponse {
        text,
        language,
        duration,
        usage,
    }
}

/// Canonical transcription request → OpenRouter's JSON `/audio/transcriptions` body. OpenRouter is the
/// one compatible brand that does *not* accept the OpenAI multipart upload here: it wants a JSON body
/// with the audio base64-encoded under `input_audio.data`, tagged with its container `format` (the
/// OpenRouter format token derived from the upload filename). Honoring that exactly is the decision
/// filter "dialect mapping fidelity beats convenience" in practice. Dialect-/provider-specific `extra`
/// fields (e.g. `provider`) ride along verbatim (principle 7); OpenRouter documents no `prompt` or
/// `response_format` on this endpoint, so neither is sent.
pub fn transcription_request_to_openrouter(req: &TranscriptionRequest, format: &str) -> Value {
    let data = base64::engine::general_purpose::STANDARD.encode(&req.audio);
    let mut obj = Map::new();
    obj.insert("model".into(), json!(req.model));
    obj.insert(
        "input_audio".into(),
        json!({ "data": data, "format": format }),
    );
    if let Some(language) = &req.language {
        obj.insert("language".into(), json!(language));
    }
    if let Some(temp) = req.temperature {
        obj.insert("temperature".into(), json!(temp));
    }
    for (k, v) in &req.extra {
        obj.entry(k.clone()).or_insert_with(|| v.clone());
    }
    Value::Object(obj)
}

/// OpenRouter transcription response → canonical [`TranscriptionResponse`]. OpenRouter returns the
/// transcript under `text` and an accounting block whose `seconds` is the audio duration and whose
/// `cost` is the upstream-reported USD price — relayed verbatim, never computed (principle 5).
pub fn openrouter_to_transcription(value: Value) -> TranscriptionResponse {
    let text = value
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let language = value
        .get("language")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let usage_obj = value.get("usage");
    let duration = usage_obj
        .and_then(|u| u.get("seconds"))
        .and_then(Value::as_f64)
        .map(|f| f as f32);
    let usage = usage_obj
        .map(|u| {
            let prompt = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
            let completion = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
            Usage {
                prompt_tokens: prompt,
                completion_tokens: completion,
                total_tokens: u
                    .get("total_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(prompt + completion),
                cost_usd: u.get("cost").and_then(Value::as_f64),
                cache_read_tokens: 0,
                cache_creation_tokens: 0,
            }
        })
        .unwrap_or_default();
    TranscriptionResponse {
        text,
        language,
        duration,
        usage,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_openai_shape_is_id_only_with_extras() {
        // OpenAI's `/models`: `{object:list, data:[{id,object,created,owned_by}]}` → id-only + extras.
        let v = json!({ "object": "list", "data": [
            { "id": "gpt-4o", "object": "model", "created": 1715000000, "owned_by": "openai" }
        ]});
        let out = openai_wire_models_to_canonical(v);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].id, "gpt-4o");
        assert_eq!(out[0].modality, None); // never guessed from the id
        assert_eq!(out[0].max_context, None);
        assert_eq!(out[0].input_per_mtok, None);
        assert_eq!(
            out[0].extra.get("owned_by").and_then(Value::as_str),
            Some("openai")
        );
        assert!(out[0].extra.get("object").is_none()); // structural key dropped
    }

    #[test]
    fn models_openrouter_pricing_is_per_token_string_scaled() {
        // OpenRouter prices are per-TOKEN decimal strings → ×1e6 for per-Mtok; context + modality from
        // its rich fields.
        let v = json!({ "data": [{
            "id": "anthropic/claude-x",
            "context_length": 200000,
            "pricing": { "prompt": "0.000003", "completion": "0.000015" },
            "architecture": { "output_modalities": ["text"] },
            "top_provider": { "max_completion_tokens": 64000 }
        }]});
        let m = &openai_wire_models_to_canonical(v)[0];
        assert_eq!(m.max_context, Some(200000));
        assert_eq!(m.max_output, Some(64000));
        assert_eq!(m.modality, Some(Modality::Llm));
        assert_eq!(m.input_per_mtok, Some(3.0)); // 0.000003 * 1e6
        assert_eq!(m.output_per_mtok, Some(15.0));
    }

    #[test]
    fn models_openrouter_audio_output_is_tts() {
        let v = json!({ "data": [{ "id": "x/tts", "architecture": { "output_modalities": ["audio"] } }]});
        assert_eq!(
            openai_wire_models_to_canonical(v)[0].modality,
            Some(Modality::Tts)
        );
    }

    #[test]
    fn models_openrouter_decisions_output_is_decisions_and_keeps_architecture() {
        // This is the explicit signal emitted by OpenRouter's Decisions catalog. Do not infer
        // this from a model id or provider name.
        let v = json!({ "data": [{
            "id": "typesafe/jev-1.13",
            "architecture": {
                "modality": "text->decisions",
                "input_modalities": ["text"],
                "output_modalities": ["decisions"]
            }
        }]});
        let model = &openai_wire_models_to_canonical(v)[0];
        assert_eq!(model.modality, Some(Modality::Decisions));
        assert_eq!(
            model.extra["architecture"]["output_modalities"],
            json!(["decisions"])
        );
    }

    #[test]
    fn models_without_a_decisions_output_are_not_classified_as_decisions() {
        let v = json!({ "data": [{
            "id": "typesafe/jev-looking-chat-model",
            "architecture": { "output_modalities": ["text"] }
        }]});
        assert_eq!(
            openai_wire_models_to_canonical(v)[0].modality,
            Some(Modality::Llm)
        );
    }

    #[test]
    fn models_openrouter_audio_input_text_output_is_stt() {
        // Voxtral/Whisper-shaped: audio in, text out. Must classify as STT (not LLM) so it is reachable
        // via `?type=stt`; a text-only model with no audio input stays LLM.
        let v = json!({ "data": [
            { "id": "x/voxtral", "architecture": {
                "input_modalities": ["text", "audio"], "output_modalities": ["text"] } },
            { "id": "x/plain", "architecture": {
                "input_modalities": ["text"], "output_modalities": ["text"] } },
        ]});
        let out = openai_wire_models_to_canonical(v);
        assert_eq!(out[0].modality, Some(Modality::Stt));
        assert_eq!(out[1].modality, Some(Modality::Llm));
    }

    #[test]
    fn models_openrouter_multimodal_llm_with_audio_input_is_llm() {
        // Gemini-on-OpenRouter shape: a native-multimodal chat model reports audio AMONG its inputs
        // (`text+image+video+file+audio -> text`). Audio-in must NOT flip it to STT — its image/video
        // input marks it a language model, so it stays LLM and remains listed under `?type=llm` (the
        // regression that hid the entire Gemini catalog from the chat model picker).
        let v = json!({ "data": [
            { "id": "google/gemini-2.5-pro", "architecture": {
                "input_modalities": ["text", "image", "file", "audio", "video"],
                "output_modalities": ["text"] } },
            { "id": "google/gemini-3.5-flash", "architecture": {
                "input_modalities": ["file", "image", "text", "audio", "video"],
                "output_modalities": ["text"] } },
        ]});
        let out = openai_wire_models_to_canonical(v);
        assert_eq!(out[0].modality, Some(Modality::Llm));
        assert_eq!(out[1].modality, Some(Modality::Llm));
    }

    #[test]
    fn models_openrouter_transcription_output_is_stt() {
        // Dedicated transcribe models (Voxtral Mini Transcribe, gpt-4o-transcribe) report
        // `modality: "audio->transcription"` with `output_modalities: ["transcription"]` — not "text".
        // That explicit signal must classify STT so they appear under `?type=stt`.
        let v = json!({ "data": [{ "id": "mistralai/voxtral-mini-transcribe", "architecture": {
            "modality": "audio->transcription",
            "input_modalities": ["audio"], "output_modalities": ["transcription"] } }]});
        assert_eq!(
            openai_wire_models_to_canonical(v)[0].modality,
            Some(Modality::Stt)
        );
    }

    #[test]
    fn models_mistral_capabilities_classify_audio_modalities() {
        // Mistral's `/v1/models` publishes NO `architecture`/arrow signal and always reports
        // `type: "base"` — modality is only knowable from its `capabilities` flags. A dedicated
        // speech model (`audio_speech`) is TTS; a transcription model (`audio_transcription`) is STT;
        // a chat model (`completion_chat`) — even one that also hears audio (`audio: true`) — is LLM.
        // Without reading these, every Mistral audio model collapsed to `None` and never appeared
        // under `?type=tts` / `?type=stt`.
        let v = json!({ "object": "list", "data": [
            { "id": "voxtral-mini-tts", "type": "base",
              "capabilities": { "completion_chat": false, "audio_speech": true } },
            { "id": "voxtral-mini-transcribe", "type": "base",
              "capabilities": { "completion_chat": false, "audio_transcription": true } },
            { "id": "voxtral-small-latest", "type": "base",
              "capabilities": { "completion_chat": true, "audio": true, "vision": false } },
            { "id": "mistral-large-latest", "type": "base",
              "capabilities": { "completion_chat": true, "function_calling": true } },
        ]});
        let out = openai_wire_models_to_canonical(v);
        assert_eq!(out[0].modality, Some(Modality::Tts)); // audio_speech → TTS
        assert_eq!(out[1].modality, Some(Modality::Stt)); // audio_transcription → STT
        assert_eq!(out[2].modality, Some(Modality::Llm)); // audio INPUT chat model stays LLM
        assert_eq!(out[3].modality, Some(Modality::Llm)); // plain chat → LLM
    }

    #[test]
    fn models_mistral_vision_llm_that_transcribes_stays_llm() {
        // A general vision LLM that also advertises transcription must NOT be filed as STT — mirrors
        // the audio-in guard on the `architecture` path (a model with vision is a language model).
        let v = json!({ "data": [{ "id": "pixtral-omni", "type": "base", "capabilities": {
            "completion_chat": true, "vision": true, "audio_transcription": true } }]});
        assert_eq!(
            openai_wire_models_to_canonical(v)[0].modality,
            Some(Modality::Llm)
        );
    }

    #[test]
    fn models_together_bare_array_per_mtok_number_verbatim() {
        // Together returns a BARE top-level array; its `pricing.input/output` are per-Mtok NUMBERS (no
        // scaling); `type` drives modality; `context_length` is top-level.
        let v = json!([
            { "id": "together/llama", "type": "chat", "context_length": 128000,
              "pricing": { "input": 0.2, "output": 0.6 } },
            { "id": "together/embed", "type": "embedding", "context_length": 8192 }
        ]);
        let out = openai_wire_models_to_canonical(v);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].modality, Some(Modality::Llm));
        assert_eq!(out[0].max_context, Some(128000));
        assert_eq!(out[0].input_per_mtok, Some(0.2)); // verbatim, NOT *1e6
        assert_eq!(out[0].output_per_mtok, Some(0.6));
        assert_eq!(out[1].modality, Some(Modality::Embedding));
    }

    #[test]
    fn models_xai_top_level_modalities_become_architecture() {
        let v = json!({ "models": [{
            "id": "grok-current",
            "input_modalities": ["text", "image"],
            "output_modalities": ["text"],
            "aliases": ["grok-latest"]
        }]});
        let out = openai_wire_models_to_canonical(v);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].modality, Some(Modality::Llm));
        assert_eq!(
            out[0].extra["architecture"]["input_modalities"],
            json!(["text", "image"])
        );
        assert_eq!(out[0].extra["aliases"], json!(["grok-latest"]));
    }

    #[test]
    fn models_negative_price_sentinel_is_none_zero_is_some() {
        let v = json!({ "data": [{ "id": "x", "pricing": { "input": -1, "output": 0 } }]});
        let m = &openai_wire_models_to_canonical(v)[0];
        assert_eq!(m.input_per_mtok, None); // "-1" sentinel = not priced
        assert_eq!(m.output_per_mtok, Some(0.0)); // a real free rate
    }

    #[test]
    fn models_groq_context_window_no_id_modality_guess() {
        // Groq exposes `context_window` (read by the tolerant parser) but no modality field — and we do
        // NOT infer modality from the id substring.
        let v = json!({ "data": [{ "id": "whisper-large-v3", "context_window": 448 }]});
        let m = &openai_wire_models_to_canonical(v)[0];
        assert_eq!(m.max_context, Some(448));
        assert_eq!(m.modality, None);
    }

    #[test]
    fn models_groq_full_shape_lifts_caps_and_preserves_active() {
        // Groq's `GET /openai/v1/models` (verbatim from the docs): the standard OpenAI envelope plus the
        // Groq-specific `active`, `context_window`, `public_apps`, `max_completion_tokens`. The tolerant
        // parser lifts the two caps; everything else rides through verbatim in `extra` (principle 7) —
        // including `active`, which the *provider layer* (not this pure parser) reads to drop inactive
        // models. Modality is NOT inferred from the id.
        let v = json!({ "object": "list", "data": [{
            "id": "llama3-8b-8192",
            "object": "model",
            "created": 1693721698,
            "owned_by": "Meta",
            "active": true,
            "context_window": 8192,
            "public_apps": null,
            "max_completion_tokens": 8192
        }]});
        let out = openai_wire_models_to_canonical(v);
        assert_eq!(out.len(), 1);
        let m = &out[0];
        assert_eq!(m.id, "llama3-8b-8192");
        assert_eq!(m.max_context, Some(8192)); // context_window
        assert_eq!(m.max_output, Some(8192)); // max_completion_tokens
        assert_eq!(m.modality, None); // never guessed from the id
        assert_eq!(m.name, None); // Groq reports no display name
                                  // Groq-specific fields survive verbatim (the provider layer reads `active` to filter).
        assert_eq!(m.extra.get("active").and_then(Value::as_bool), Some(true));
        assert_eq!(
            m.extra.get("owned_by").and_then(Value::as_str),
            Some("Meta")
        );
        assert!(m.extra.contains_key("public_apps")); // a JSON null still rides through
        assert!(m.extra.contains_key("created"));
        assert!(m.extra.get("object").is_none()); // structural key dropped
    }

    #[test]
    fn models_cerebras_public_shape_reads_nested_limits_and_per_token_pricing() {
        // Cerebras's public catalog nests the caps under `limits` and prices per-TOKEN under
        // `pricing.prompt`/`completion`; everything else (capabilities, architecture, quantization,
        // owned_by) is preserved verbatim in `extra`. Modality is NOT guessed from `architecture.modality`.
        let v = json!({ "object": "list", "data": [{
            "id": "gpt-oss-120b",
            "object": "model",
            "created": 0,
            "owned_by": "Cerebras",
            "name": "GPT-OSS 120B",
            "pricing": { "prompt": "0.00000025", "completion": "0.00000069" },
            "limits": {
                "max_context_length": 131072,
                "max_completion_tokens": 32768,
                "requests_per_minute": null,
                "tokens_per_minute": null
            },
            "capabilities": { "streaming": true, "function_calling": true, "reasoning": true },
            "architecture": { "modality": "text", "tokenizer": "GPT", "instruct_type": "chatml" },
            "quantization": "fp16",
            "deprecated": false,
            "preview": false
        }]});
        let out = openai_wire_models_to_canonical(v);
        assert_eq!(out.len(), 1);
        let m = &out[0];
        assert_eq!(m.id, "gpt-oss-120b");
        assert_eq!(m.name.as_deref(), Some("GPT-OSS 120B"));
        assert_eq!(m.max_context, Some(131072)); // limits.max_context_length
        assert_eq!(m.max_output, Some(32768)); // limits.max_completion_tokens
        assert!((m.input_per_mtok.unwrap() - 0.25).abs() < 1e-9); // per-token string ×1e6
        assert!((m.output_per_mtok.unwrap() - 0.69).abs() < 1e-9);
        assert_eq!(m.modality, None); // "text" alone is ambiguous — left for downstream enrichment
                                      // The rich fields the authed `/v1/models` lacks survive verbatim (principle 7).
        assert_eq!(
            m.extra.get("owned_by").and_then(Value::as_str),
            Some("Cerebras")
        );
        assert_eq!(
            m.extra.get("quantization").and_then(Value::as_str),
            Some("fp16")
        );
        assert!(m.extra.contains_key("capabilities"));
        assert!(m.extra.contains_key("limits"));
        assert!(m.extra.get("object").is_none()); // structural key dropped
    }

    #[test]
    fn models_openrouter_supported_and_default_parameters_captured() {
        // OpenRouter reports a positive `supported_parameters` list and a `default_parameters` object;
        // both are lifted into typed fields (authoritative passthrough) and must NOT linger in `extra`.
        let v = json!({ "data": [{
            "id": "openai/gpt-5",
            "architecture": { "output_modalities": ["text"] },
            "supported_parameters": ["max_tokens", "tools", "tool_choice", "reasoning", "reasoning_effort"],
            "default_parameters": { "temperature": 1, "top_p": 1 }
        }]});
        let m = &openai_wire_models_to_canonical(v)[0];
        assert_eq!(
            m.supported_parameters,
            Some(vec![
                "max_tokens".to_string(),
                "tools".to_string(),
                "tool_choice".to_string(),
                "reasoning".to_string(),
                "reasoning_effort".to_string(),
            ])
        );
        assert_eq!(m.default_parameters.get("temperature"), Some(&json!(1)));
        // Lifted out of `extra`, not duplicated there.
        assert!(m.extra.get("supported_parameters").is_none());
        assert!(m.extra.get("default_parameters").is_none());
        // OpenRouter reports the positive list only — we never invent a negative one.
        assert!(m.unsupported_parameters.is_empty());
    }

    #[test]
    fn models_wrapper_and_key_id_fallback() {
        // Tolerance: a surface that wraps the list under `models[]` and keys items by `key` still parses.
        let v = json!({ "models": [{ "key": "qwen3", "max_context_length": 32768 }]});
        let m = &openai_wire_models_to_canonical(v)[0];
        assert_eq!(m.id, "qwen3");
        assert_eq!(m.max_context, Some(32768));
    }

    #[test]
    fn models_deepinfra_public_shape_keeps_rich_metadata() {
        let v = json!([{
            "model_name": "meta-llama/Llama-3.3-70B-Instruct",
            "type": "text-generation",
            "reported_type": "chat",
            "description": "A model",
            "max_tokens": 131072,
            "pricing": { "type": "tokens", "input": 0.23, "output": 0.40 },
            "tags": ["featured"],
            "quantization": "fp8",
            "deprecated": false,
            "private": false
        }]);
        let m = &openai_wire_models_to_canonical(v)[0];
        assert_eq!(m.id, "meta-llama/Llama-3.3-70B-Instruct");
        assert!((m.input_per_mtok.unwrap() - 0.23).abs() < 1e-9);
        assert!((m.output_per_mtok.unwrap() - 0.40).abs() < 1e-9);
        // DeepInfra does not define `max_tokens` as a cross-provider context/output field here, so it
        // remains vendor metadata rather than being guessed into a typed cap.
        assert_eq!(m.max_context, None);
        assert_eq!(m.extra.get("max_tokens"), Some(&json!(131072)));
        assert_eq!(m.extra.get("reported_type"), Some(&json!("chat")));
        assert_eq!(m.extra.get("quantization"), Some(&json!("fp8")));
        assert_eq!(m.extra.get("tags"), Some(&json!(["featured"])));
    }

    #[test]
    fn models_nim_shape_lifts_max_model_len_and_keeps_runtime_metadata() {
        let v = json!({ "object": "list", "data": [{
            "id": "meta/llama-3.1-8b-instruct",
            "object": "model",
            "created": 1720000000,
            "owned_by": "nvidia",
            "root": "meta/llama-3.1-8b-instruct",
            "parent": null,
            "max_model_len": 131072
        }]});
        let m = &openai_wire_models_to_canonical(v)[0];
        assert_eq!(m.max_context, Some(131072));
        assert_eq!(m.extra.get("owned_by"), Some(&json!("nvidia")));
        assert_eq!(
            m.extra.get("root"),
            Some(&json!("meta/llama-3.1-8b-instruct"))
        );
        assert_eq!(m.extra.get("parent"), Some(&Value::Null));
    }

    #[test]
    fn models_skips_items_without_id_and_tolerates_empty() {
        assert!(openai_wire_models_to_canonical(json!({})).is_empty());
        assert!(
            openai_wire_models_to_canonical(json!({ "data": [{ "object": "model" }] })).is_empty()
        );
    }

    #[test]
    fn openai_speech_model_recognizes_direct_and_openrouter_namespace() {
        // Direct OpenAI: the model id rides through unchanged.
        assert_eq!(openai_speech_model("openai", "tts-1"), Some("tts-1"));
        // Azure OpenAI deployments serve the same OpenAI voices.
        assert_eq!(
            openai_speech_model("azure-openai", "tts-deploy"),
            Some("tts-deploy")
        );
        // OpenRouter proxying OpenAI: the `openai/` namespace is stripped to the real model id, so the
        // per-model catalog (gpt-4o expressive voices) still resolves.
        assert_eq!(
            openai_speech_model("openrouter", "openai/gpt-4o-mini-tts"),
            Some("gpt-4o-mini-tts")
        );
        // OpenRouter routing to a non-OpenAI vendor has no OpenAI voices.
        assert_eq!(openai_speech_model("openrouter", "google/gemini-tts"), None);
        // A brand with no catalog at all.
        assert_eq!(openai_speech_model("groq", "whatever"), None);
    }

    #[test]
    fn speech_envelope_decodes_mistral_base64_audio() {
        // Mistral wraps the audio in `{ "audio_data": "<base64>" }`. The decoder must hand back the
        // raw bytes — here the three-byte `ID3` MP3 marker, base64 "SUQz".
        let body = json!({ "audio_data": "SUQz" });
        assert_eq!(decode_speech_envelope(&body), Some(b"ID3".to_vec()));
        // No `audio_data`, a non-string value, or invalid base64 → None (caller maps to an error).
        assert_eq!(decode_speech_envelope(&json!({ "other": "x" })), None);
        assert_eq!(decode_speech_envelope(&json!({ "audio_data": 7 })), None);
        assert_eq!(
            decode_speech_envelope(&json!({ "audio_data": "not base64!!" })),
            None
        );
    }

    #[test]
    fn mistral_voices_map_lifts_known_fields_and_passes_the_rest() {
        let body = json!({
            "items": [
                { "id": "aurora", "name": "Aurora", "languages": ["en", "fr"],
                  "created_at": "2025-10-07T20:56:01.974Z", "user_id": null },
                { "id": "basalt", "name": "Basalt" },
                { "name": "no-id-skipped" }
            ],
            "total": 2, "page": 1, "page_size": 1000
        });
        let voices = mistral_voices_to_canonical(body);
        assert_eq!(voices.len(), 2); // the id-less entry is dropped

        assert_eq!(voices[0].id, "aurora");
        assert_eq!(voices[0].name.as_deref(), Some("Aurora"));
        assert_eq!(voices[0].languages, vec!["en", "fr"]);
        // Unknown fields ride through verbatim (principle 7), not lost or hardcoded.
        assert_eq!(
            voices[0].extra.get("created_at").and_then(Value::as_str),
            Some("2025-10-07T20:56:01.974Z")
        );
        assert!(voices[0].extra.contains_key("user_id"));
        // id/name/languages are lifted out, not duplicated into extra.
        assert!(!voices[0].extra.contains_key("id"));
        assert!(!voices[0].extra.contains_key("name"));

        assert_eq!(voices[1].id, "basalt");
        assert!(voices[1].languages.is_empty());
    }

    #[test]
    fn mistral_voices_map_prefers_the_slug_over_the_uuid() {
        // A preset voice is addressed at synthesis time by its slug (`en_paul_excited`); the raw `id`
        // is an opaque uuid. The slug must become the canonical id — a picker that offers uuids
        // offers ids the speech endpoint may not accept — with the uuid preserved verbatim in extra.
        let body = json!({
            "items": [
                { "id": "3fa85f64-5717-4562-b3fc-2c963f66afa6", "slug": "en_paul_excited",
                  "name": "Paul (excited)", "languages": ["en"], "user_id": null },
                { "id": "9b2e4c1a-0d3f-4e5a-8b7c-6d5e4f3a2b1c", "slug": null, "name": "My Clone" },
                { "slug": "fr_margaux_calm" }
            ],
            "total": 3, "page": 1, "page_size": 100
        });
        let voices = mistral_voices_to_canonical(body);
        assert_eq!(voices.len(), 3);

        assert_eq!(voices[0].id, "en_paul_excited");
        assert_eq!(
            voices[0].extra.get("id").and_then(Value::as_str),
            Some("3fa85f64-5717-4562-b3fc-2c963f66afa6")
        );
        assert!(!voices[0].extra.contains_key("slug"));

        // A null slug (a custom clone) falls back to the uuid — the only handle it has.
        assert_eq!(voices[1].id, "9b2e4c1a-0d3f-4e5a-8b7c-6d5e4f3a2b1c");
        assert!(!voices[1].extra.contains_key("id"));

        // Slug-only entries are kept, not dropped for the missing uuid.
        assert_eq!(voices[2].id, "fr_margaux_calm");
    }

    #[test]
    fn mistral_voices_map_tolerates_a_bare_array_and_junk() {
        let bare = json!([{ "id": "solo", "name": "Solo" }]);
        assert_eq!(mistral_voices_to_canonical(bare).len(), 1);
        // Neither object-with-items nor array → empty, never a panic.
        assert!(mistral_voices_to_canonical(json!("nonsense")).is_empty());
        assert!(mistral_voices_to_canonical(json!({ "no_items": true })).is_empty());
    }

    #[test]
    fn openai_voices_scope_is_per_model() {
        // tts-1/tts-1-hd ship the classic six; the gpt-4o family adds five expressive voices.
        assert_eq!(openai_voices("tts-1").len(), 6);
        assert_eq!(openai_voices("gpt-4o-mini-tts").len(), 11);
        // The namespace must be stripped before scoping, else `openai/tts-1` would falsely match gpt-4o.
        let stripped = openai_speech_model("openrouter", "openai/tts-1").unwrap();
        assert_eq!(openai_voices(stripped).len(), 6);
    }

    #[test]
    fn maps_response_to_chunks() {
        let resp = json!({
            "id": "chatcmpl-x",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "hello" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6 }
        });
        let chunks = openai_to_chunks(resp, "gpt-4o");
        assert!(matches!(chunks[0], StreamChunk::Start { .. }));
        assert!(matches!(&chunks[1], StreamChunk::Content { delta, .. } if delta == "hello"));
        assert!(matches!(
            chunks[2],
            StreamChunk::Finish {
                reason: FinishReason::Stop,
                ..
            }
        ));
        assert!(matches!(chunks[3], StreamChunk::Usage(u) if u.total_tokens == 6));
    }

    #[test]
    fn maps_upstream_reasoning_to_thinking_chunks() {
        // Collected: OpenRouter's `message.reasoning` leads the visible answer.
        let resp = json!({
            "id": "chatcmpl-x",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "reasoning": "let me think", "content": "hello" },
                "finish_reason": "stop"
            }]
        });
        let chunks = openai_to_chunks(resp, "gpt-4o");
        assert!(
            matches!(&chunks[1], StreamChunk::Thinking { delta, .. } if delta == "let me think")
        );
        assert!(matches!(&chunks[2], StreamChunk::Content { delta, .. } if delta == "hello"));

        // Streaming: DeepSeek's `delta.reasoning_content` maps the same way.
        let mut seen_start = true;
        let chunks = openai_chunk_to_canonical(
            &json!({ "choices": [{ "index": 0, "delta": { "reasoning_content": "hmm" } }] }),
            &mut seen_start,
            "gpt-4o",
        );
        assert!(
            matches!(chunks.as_slice(), [StreamChunk::Thinking { index: 0, delta }] if delta == "hmm")
        );
    }

    #[test]
    fn request_collapses_single_text_to_string() {
        let req = ChatRequest {
            model: "gpt-4o".into(),
            messages: vec![Message::text(Role::User, "hi")],
            max_tokens: Some(16),
            temperature: None,
            top_p: None,
            stop: vec![],
            stream: false,
            tools: vec![],
            tool_choice: Some(ToolChoice::Required),
            thinking: None,
            previous_response: None,
            extra: Default::default(),
        };
        // Default brand field name.
        let wire = request_to_openai(&req, "max_tokens", false);
        assert_eq!(wire["messages"][0]["content"], "hi");
        assert_eq!(wire["max_tokens"], 16);
        assert_eq!(wire["stream"], false);
        assert!(wire.get("stream_options").is_none());
        assert_eq!(wire["tool_choice"], "required");
        assert!(wire.get("max_completion_tokens").is_none());
    }

    #[test]
    fn request_maps_inline_audio_to_openai_shape() {
        let mut req = sample_req();
        req.messages[0].content = vec![
            ContentPart::Text {
                text: "transcribe this".into(),
            },
            ContentPart::InputAudio {
                data: "UklGRg==".into(),
                format: "wav".into(),
            },
        ];
        let wire = request_to_openai(&req, "max_tokens", false);
        assert_eq!(
            wire["messages"][0]["content"][1],
            json!({
                "type": "input_audio",
                "input_audio": { "data": "UklGRg==", "format": "wav" }
            })
        );
    }

    #[test]
    fn reasoning_brands_use_max_completion_tokens() {
        let req = ChatRequest {
            model: "o3-mini".into(),
            messages: vec![Message::text(Role::User, "hi")],
            max_tokens: Some(32),
            temperature: None,
            top_p: None,
            stop: vec![],
            stream: false,
            tools: vec![],
            tool_choice: None,
            thinking: None,
            previous_response: None,
            extra: Default::default(),
        };
        let wire = request_to_openai(&req, "max_completion_tokens", false);
        assert_eq!(wire["max_completion_tokens"], 32);
        assert!(wire.get("max_tokens").is_none());
        assert!(wire.get("tool_choice").is_none());
    }

    #[test]
    fn thinking_maps_to_reasoning_effort() {
        let effort = |t| {
            let mut req = sample_req();
            req.thinking = Some(t);
            request_to_openai(&req, "max_tokens", false)["reasoning_effort"].clone()
        };
        assert_eq!(effort(Thinking::Low), "low");
        assert_eq!(effort(Thinking::Med), "medium");
        assert_eq!(effort(Thinking::High), "high");
        // OpenAI exposes only three tiers, so the upper rungs collapse onto `high`.
        assert_eq!(effort(Thinking::Highx), "high");
        assert_eq!(effort(Thinking::Max), "high");
        // Absent unless the caller asks for it — extra stays the escape hatch.
        assert!(request_to_openai(&sample_req(), "max_tokens", false)
            .get("reasoning_effort")
            .is_none());
    }

    #[test]
    fn shared_state_fields_are_refused_and_null_is_unset() {
        // Moved from the core: the OpenAI-wire extension owns these field names now.
        for (key, value) in [
            ("models", json!(["anthropic/claude-opus-4.1"])),
            ("previous_response_id", json!("resp_raw")),
            ("conversation", json!({ "id": "conv_x" })),
        ] {
            let mut extra = Map::new();
            extra.insert(key.into(), value);
            assert!(
                matches!(
                    refuse_shared_state_fields(&extra),
                    Err(ModelError::InvalidRequest(_))
                ),
                "{key}"
            );
            extra.insert(key.into(), Value::Null);
            assert!(refuse_shared_state_fields(&extra).is_ok(), "{key}: null");
        }
    }

    fn sample_req() -> ChatRequest {
        ChatRequest {
            model: "gpt-4o".into(),
            messages: vec![Message::text(Role::User, "hi")],
            max_tokens: Some(16),
            temperature: None,
            top_p: None,
            stop: vec![],
            stream: false,
            tools: vec![],
            tool_choice: None,
            thinking: None,
            previous_response: None,
            extra: Default::default(),
        }
    }

    #[test]
    fn tool_without_schema_omits_parameters() {
        let mut req = sample_req();
        req.tools = vec![llmleaf_model::ToolDef {
            name: "now".into(),
            description: None,
            parameters: Value::Null,
        }];
        let wire = request_to_openai(&req, "max_tokens", false);
        let function = &wire["tools"][0]["function"];
        assert_eq!(function["name"], "now");
        // Never `"parameters": null` (a type error upstream); omitted means "no parameters".
        assert!(function.get("parameters").is_none());
    }

    #[test]
    fn stream_options_only_ride_a_streaming_upstream() {
        let mut req = sample_req();
        req.extra.insert(
            "stream_options".into(),
            json!({ "include_usage": false, "include_obfuscation": false }),
        );
        // Collected upstream: OpenAI rejects stream_options without stream:true, so it is not sent.
        let wire = request_to_openai(&req, "max_tokens", false);
        assert_eq!(wire["stream"], false);
        assert!(wire.get("stream_options").is_none());
        // Streaming upstream: include_usage is forced on, the consumer's other options survive.
        let wire = request_to_openai(&req, "max_tokens", true);
        assert_eq!(
            wire["stream_options"],
            json!({ "include_usage": true, "include_obfuscation": false })
        );
    }

    fn assistant(content: Vec<ContentPart>, with_call: bool) -> Message {
        Message {
            role: Role::Assistant,
            content,
            tool_calls: if with_call {
                vec![llmleaf_model::ToolCall {
                    id: "call_1".into(),
                    name: "f".into(),
                    arguments: "{}".into(),
                }]
            } else {
                vec![]
            },
            tool_call_id: None,
            name: None,
        }
    }

    fn thinking(text: &str, sig: Option<&str>) -> ContentPart {
        ContentPart::Thinking {
            thinking: text.into(),
            signature: sig.map(str::to_owned),
        }
    }

    #[test]
    fn content_never_becomes_an_empty_array() {
        let content_of = |m: Message| {
            let mut req = sample_req();
            req.messages = vec![m];
            request_to_openai(&req, "max_tokens", false)["messages"][0]["content"].clone()
        };
        // A thinking-only turn before a tool call used to serialize as `[]` (rejected upstream).
        assert_eq!(
            content_of(assistant(vec![thinking("hmm", Some("sig"))], true)),
            Value::Null
        );
        // No tool calls: null is not legal, so the empty answer is "".
        assert_eq!(
            content_of(assistant(vec![thinking("hmm", None)], false)),
            ""
        );
        assert_eq!(
            content_of(Message {
                content: vec![],
                ..Message::text(Role::User, "")
            }),
            ""
        );
        // Reasoning ahead of the answer still collapses the lone text part to a string.
        assert_eq!(
            content_of(assistant(
                vec![
                    thinking("hmm", None),
                    ContentPart::Text { text: "hi".into() }
                ],
                false
            )),
            "hi"
        );
    }

    #[test]
    fn reasoning_replay_is_opt_in_per_dialect() {
        let mut req = sample_req();
        req.messages.push(assistant(
            vec![
                thinking("a", Some("sig-a")),
                ContentPart::RedactedThinking { data: "enc".into() },
                thinking("b", None),
            ],
            true,
        ));
        let msg = |policy| {
            request_to_openai_with(&req, "max_tokens", policy, false)["messages"][1].clone()
        };

        // Default: stock OpenAI has no reasoning input field.
        let dropped = msg(ReasoningReplay::Drop);
        assert_eq!(
            dropped,
            request_to_openai(&req, "max_tokens", false)["messages"][1]
        );
        assert!(dropped.get("reasoning_content").is_none());
        assert!(dropped.get("reasoning_details").is_none());

        // DeepSeek-style: the open text, in order, as one string.
        assert_eq!(
            msg(ReasoningReplay::ReasoningContent)["reasoning_content"],
            "ab"
        );

        // OpenRouter-style: flat text plus the structured, signed blocks in order.
        let details = msg(ReasoningReplay::ReasoningDetails);
        assert_eq!(details["reasoning"], "ab");
        assert_eq!(
            details["reasoning_details"],
            json!([
                { "type": "reasoning.text", "text": "a", "signature": "sig-a" },
                { "type": "reasoning.encrypted", "data": "enc" },
                { "type": "reasoning.text", "text": "b" },
            ])
        );

        // A turn without reasoning gains no field under any policy.
        let mut plain = sample_req();
        plain.messages.push(Message::text(Role::Assistant, "hi"));
        let wire = request_to_openai_with(
            &plain,
            "max_tokens",
            ReasoningReplay::ReasoningContent,
            false,
        );
        assert!(wire["messages"][1].get("reasoning_content").is_none());
    }

    #[test]
    fn openrouter_reasoning_details_keep_signatures_and_encrypted_blocks() {
        // Collected: the details carry the text, so the duplicate flat `reasoning` is not re-emitted
        // and each signature follows its own block.
        let resp = json!({
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "reasoning": "ab",
                    "reasoning_details": [
                        { "type": "reasoning.text", "text": "a", "signature": "sig-a", "index": 0 },
                        { "type": "reasoning.encrypted", "data": "enc", "index": 1 },
                        { "type": "reasoning.text", "text": "b", "signature": "sig-b", "index": 2 }
                    ],
                    "content": "hi"
                },
                "finish_reason": "stop"
            }]
        });
        let chunks = openai_to_chunks(resp, "m");
        let got: Vec<String> = chunks
            .iter()
            .filter_map(|c| match c {
                StreamChunk::Thinking { delta, .. } => Some(format!("t:{delta}")),
                StreamChunk::ThinkingSignature { signature, .. } => Some(format!("s:{signature}")),
                StreamChunk::RedactedThinking { data, .. } => Some(format!("r:{data}")),
                StreamChunk::Content { delta, .. } => Some(format!("c:{delta}")),
                _ => None,
            })
            .collect();
        assert_eq!(got, ["t:a", "s:sig-a", "r:enc", "t:b", "s:sig-b", "c:hi"]);

        // Streaming: text arrives flat while a later delta carries only the signature.
        let mut seen = true;
        let text = openai_chunk_to_canonical(
            &json!({ "choices": [{ "index": 0, "delta": { "reasoning": "a" } }] }),
            &mut seen,
            "m",
        );
        assert!(matches!(text.as_slice(), [StreamChunk::Thinking { delta, .. }] if delta == "a"));
        let sig = openai_chunk_to_canonical(
            &json!({ "choices": [{ "index": 0, "delta": {
                "reasoning": "",
                "reasoning_details": [{ "type": "reasoning.text", "text": "", "signature": "sig-a" }]
            } }] }),
            &mut seen,
            "m",
        );
        assert!(
            matches!(sig.as_slice(), [StreamChunk::ThinkingSignature { signature, .. }] if signature == "sig-a")
        );
    }

    #[test]
    fn usage_relays_openrouter_cost_and_cache_hits() {
        let mut seen = true;
        let u = openai_chunk_to_canonical(
            &json!({ "choices": [], "usage": {
                "prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12, "cost": 0.0042,
                "prompt_tokens_details": { "cached_tokens": 8 }
            } }),
            &mut seen,
            "m",
        );
        match u.as_slice() {
            [StreamChunk::Usage(usage)] => {
                assert_eq!(usage.cost_usd, Some(0.0042));
                assert_eq!(usage.cache_read_tokens, 8);
                assert_eq!(usage.total_tokens, 12);
            }
            other => panic!("expected usage, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn mid_stream_error_frame_ends_the_stream_with_an_error() {
        let frames = concat!(
            "data: {\"id\":\"gen-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"par\"}}]}\n\n",
            ": OPENROUTER PROCESSING\n\n",
            "data: {\"id\":\"gen-1\",\"error\":{\"code\":502,\"message\":\"Provider disconnected\"},",
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"error\"}]}\n\n",
        );
        let body: crate::transport::BytesStream = Box::pin(futures::stream::iter(vec![Ok(
            bytes::Bytes::from_static(frames.as_bytes()),
        )]));
        let items: Vec<_> = openai_sse_to_stream(body, "m".into()).collect().await;
        assert!(matches!(&items[1], Ok(StreamChunk::Content { delta, .. }) if delta == "par"));
        assert!(matches!(
            items.last(),
            Some(Err(ModelError::Upstream { status: 502, message })) if message == "Provider disconnected"
        ));
        // The terminal reason alone (no error object) is still not a clean stop.
        assert_eq!(map_finish("error"), FinishReason::Error);
        // A non-HTTP code falls back to 502; a null `error` is no error.
        assert!(matches!(
            openai_error_frame(&json!({ "error": { "code": "server_error", "message": "x" } })),
            Some(ModelError::Upstream { status: 502, .. })
        ));
        assert!(openai_error_frame(&json!({ "error": null, "choices": [] })).is_none());
    }

    #[test]
    fn streaming_request_sets_stream_and_usage() {
        let wire = request_to_openai(&sample_req(), "max_tokens", true);
        assert_eq!(wire["stream"], true);
        assert_eq!(wire["stream_options"]["include_usage"], true);
    }

    #[test]
    fn parse_delta_content_and_finish() {
        let mut seen = false;
        // First frame: role only — no content, but emits Start.
        let c0 = openai_chunk_to_canonical(
            &json!({ "id": "chatcmpl-x", "model": "gpt-4o", "choices": [{ "index": 0, "delta": { "role": "assistant" } }] }),
            &mut seen,
            "gpt-4o",
        );
        assert!(
            matches!(c0.as_slice(), [StreamChunk::Start { id, model }] if id == "chatcmpl-x" && model == "gpt-4o")
        );
        // Subsequent content frame: no Start again.
        let c1 = openai_chunk_to_canonical(
            &json!({ "choices": [{ "index": 0, "delta": { "content": "Hel" } }] }),
            &mut seen,
            "gpt-4o",
        );
        assert!(
            matches!(c1.as_slice(), [StreamChunk::Content { index: 0, delta }] if delta == "Hel")
        );
        // Finish frame.
        let c2 = openai_chunk_to_canonical(
            &json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }] }),
            &mut seen,
            "gpt-4o",
        );
        assert!(matches!(
            c2.as_slice(),
            [StreamChunk::Finish {
                index: 0,
                reason: FinishReason::Stop
            }]
        ));
    }

    #[test]
    fn parse_delta_tool_call_and_final_usage() {
        let mut seen = true; // Start already emitted earlier in the stream.
        let tc = openai_chunk_to_canonical(
            &json!({ "choices": [{ "index": 0, "delta": { "tool_calls": [
                { "index": 0, "id": "call_1", "function": { "name": "get_weather", "arguments": "{\"c" } }
            ] } }] }),
            &mut seen,
            "gpt-4o",
        );
        match tc.as_slice() {
            [StreamChunk::ToolCall { index: 0, call }] => {
                assert_eq!(call.index, 0);
                assert_eq!(call.id.as_deref(), Some("call_1"));
                assert_eq!(call.name.as_deref(), Some("get_weather"));
                assert_eq!(call.arguments.as_deref(), Some("{\"c"));
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
        // The terminal include_usage frame: empty choices, top-level usage.
        let u = openai_chunk_to_canonical(
            &json!({ "choices": [], "usage": { "prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12 } }),
            &mut seen,
            "gpt-4o",
        );
        assert!(
            matches!(u.as_slice(), [StreamChunk::Usage(usage)] if usage.total_tokens == 12 && usage.cost_usd.is_none())
        );
    }

    #[test]
    fn sse_payloads_buffers_split_frames() {
        let mut buf = Vec::new();
        // A frame split across two reads, mid-JSON.
        assert!(sse_payloads(&mut buf, b"data: {\"a\":").is_empty());
        let got = sse_payloads(&mut buf, b"1}\n\n");
        assert_eq!(got, vec!["{\"a\":1}".to_string()]);
        // Comment lines and CRLF terminators are skipped/handled; [DONE] is surfaced.
        let got = sse_payloads(&mut buf, b": keep-alive\r\ndata: [DONE]\n\n");
        assert_eq!(got, vec!["[DONE]".to_string()]);
    }

    #[test]
    fn sse_payloads_handles_split_done_sentinel() {
        let mut buf = Vec::new();
        assert!(sse_payloads(&mut buf, b"data: [DO").is_empty());
        let got = sse_payloads(&mut buf, b"NE]\n");
        assert_eq!(got, vec!["[DONE]".to_string()]);
    }

    #[test]
    fn openrouter_transcription_request_carries_base64_audio() {
        let req = TranscriptionRequest {
            model: "mistralai/voxtral-mini-transcribe".into(),
            audio: bytes::Bytes::from_static(b"hello"),
            filename: "clip.mp3".into(),
            language: Some("en".into()),
            prompt: Some("ignored upstream".into()),
            response_format: Some("json".into()),
            temperature: Some(0.0),
            extra: [("provider".to_string(), json!({ "only": ["mistral"] }))]
                .into_iter()
                .collect(),
        };
        let body = transcription_request_to_openrouter(&req, "mp3");

        assert_eq!(body["model"], json!("mistralai/voxtral-mini-transcribe"));
        // Audio rides base64-encoded in a JSON object, never as a multipart part.
        assert_eq!(body["input_audio"]["data"], json!("aGVsbG8=")); // base64("hello")
        assert_eq!(body["input_audio"]["format"], json!("mp3"));
        assert_eq!(body["language"], json!("en"));
        assert_eq!(body["temperature"], json!(0.0));
        // Verbatim passthrough (principle 7); `prompt`/`response_format` are not OpenRouter STT fields.
        assert_eq!(body["provider"], json!({ "only": ["mistral"] }));
        assert!(body.get("prompt").is_none());
        assert!(body.get("response_format").is_none());
    }

    #[test]
    fn openrouter_transcription_response_maps_text_duration_and_cost() {
        let value = json!({
            "text": "Hello, this is a test of speech-to-text transcription.",
            "usage": { "seconds": 9.2, "total_tokens": 113, "input_tokens": 83, "output_tokens": 30, "cost": 0.000508 }
        });
        let out = openrouter_to_transcription(value);
        assert_eq!(
            out.text,
            "Hello, this is a test of speech-to-text transcription."
        );
        assert_eq!(out.duration, Some(9.2)); // OpenRouter reports duration as `usage.seconds`
        assert_eq!(out.usage.prompt_tokens, 83);
        assert_eq!(out.usage.completion_tokens, 30);
        assert_eq!(out.usage.total_tokens, 113);
        assert_eq!(out.usage.cost_usd, Some(0.000508)); // relayed verbatim, never computed
    }

    #[test]
    fn the_canonical_cap_is_the_only_cap_on_the_wire() {
        let mut req = sample_req(); // canonical max_tokens = 16
        req.extra
            .insert("max_completion_tokens".into(), json!(100_000));
        req.extra.insert("max_output_tokens".into(), json!(100_000));
        let wire = request_to_openai(&req, "max_tokens", false);
        assert_eq!(wire["max_tokens"], 16);
        assert!(wire.get("max_completion_tokens").is_none());
        assert!(wire.get("max_output_tokens").is_none());

        req.extra.clear();
        req.extra.insert("max_tokens".into(), json!(100_000));
        let wire = request_to_openai(&req, "max_completion_tokens", false);
        assert_eq!(wire["max_completion_tokens"], 16);
        assert!(wire.get("max_tokens").is_none());

        // With no canonical cap, the consumer's own field rides through untouched.
        req.max_tokens = None;
        let wire = request_to_openai(&req, "max_completion_tokens", false);
        assert_eq!(wire["max_tokens"], 100_000);
        assert!(wire.get("max_completion_tokens").is_none());
    }
}
