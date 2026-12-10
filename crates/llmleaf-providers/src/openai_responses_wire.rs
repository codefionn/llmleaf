//! The OpenAI **Responses** API (`POST /v1/responses`) *wire* mapping — the canonical ⇄ OpenAI-Responses
//! translation, sibling of [`crate::openai_wire`] (which speaks the older `/chat/completions` dialect).
//!
//! OpenAI now treats the Responses API as its primary chat surface: a flat `input[]` of typed items
//! instead of `messages[]`, reasoning as first-class `reasoning` items (replayable across turns when the
//! caller opts out of server-side state), and a typed SSE event stream instead of `chat.completion.chunk`
//! frames. This is a second edge mapping onto the *same* canonical [`ChatRequest`]/[`StreamChunk`] types —
//! no dialect gets a shortcut through the core (principle 3); the Responses-specific knowledge lives here
//! at the edge, exactly like the chat-completions mapping (decision filter: quirks at the edge).
//!
//! llmleaf keeps no node-local conversation database. By default it makes reasoning replayable by carrying
//! encrypted reasoning back out and in; callers may instead opt into an upstream's stored state with
//! `store: true` and continue it using `previous_response_id`.
//!
//! Several upstreams speak this wire, differing only at the edges ([`ResponsesFlavor`]): stock OpenAI —
//! a flavor xAI (whose `POST /responses` is its documented-preferred chat surface) and Azure OpenAI (on
//! its resource-scoped v1 surface) speak verbatim, statelessness defaults included — OpenRouter's beta
//! `POST /responses` (an OpenAI-Responses-compatible surface over its multi-provider
//! router), and Groq's beta `POST /responses`. OpenRouter's dialect additionally carries *open*
//! reasoning — a reasoning item with plaintext `content` and a per-item `signature` (an Anthropic model
//! behind the router needs both replayed) — and reports the upstream cost on `usage.cost`. Groq's
//! dialect carries the same open reasoning but unsigned and never encrypted: it documents `include` (and
//! with it `reasoning.encrypted_content`) as unsupported, so the `include` statelessness default is
//! omitted there. Parsing all of those is unconditional (stock OpenAI simply never sends them);
//! *emitting* replayed reasoning is flavor-gated, because each upstream rejects request fields it does
//! not model.

use futures::StreamExt;
use llmleaf_model::{
    ChatRequest, ContentPart, FinishReason, Message, ModelError, ResponseStream, Role, StreamChunk,
    ToolCall, ToolCallDelta, ToolChoice, Usage,
};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

/// Which Responses-speaking upstream the request body is built for. The wire is shared; only the
/// reasoning-replay capability differs (see the module docs). This is a *brand* property, fixed in
/// [`crate::compat::Brand`] — never sniffed per request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResponsesFlavor {
    /// Stock OpenAI: open reasoning has no request representation (OpenAI keeps reasoning server-side or
    /// encrypted, and rejects unknown item fields), so replay carries only `encrypted_content`. xAI and
    /// Azure OpenAI speak this flavor verbatim (both document `store` and
    /// `include: ["reasoning.encrypted_content"]`, so the statelessness defaults apply unchanged).
    #[default]
    OpenAi,
    /// OpenRouter's beta `POST /responses`: reasoning items carry plaintext `content` and a per-item
    /// `signature`, and both replay — that is what ports reasoning across the router's providers (an
    /// Anthropic model requires the signed thinking block back verbatim).
    OpenRouter,
    /// Groq's beta `POST /responses` (`https://api.groq.com/openai/v1/responses`): reasoning is open
    /// like OpenRouter's — plaintext `content` replays — but never signed (Groq models no `signature`)
    /// and never encrypted (`include`, and with it `reasoning.encrypted_content`, is
    /// documented-unsupported), so the `include` statelessness default is omitted and encrypted replay
    /// items have no representation.
    Groq,
    /// Another llmleaf node's `POST /responses`. Its ingress reads every reasoning shape the
    /// OpenRouter flavor emits, plus encrypted replay items. It also applies its own `store`/`include`
    /// defaults per upstream, and it passes request fields it does not model through to that upstream.
    /// Sending our defaults would put `include` in front of an Anthropic model, which rejects the
    /// unknown field, so this flavor sends neither.
    Llmleaf,
}

impl ResponsesFlavor {
    /// Whether the dialect models *open* (plaintext) reasoning on request `reasoning` items — a prior
    /// turn's thinking replayed as `content` of `reasoning_text` parts. Stock OpenAI rejects it
    /// (reasoning stays server-side or encrypted); OpenRouter and Groq accept back exactly what they
    /// emit.
    fn replays_open_reasoning(self) -> bool {
        matches!(self, Self::OpenRouter | Self::Groq | Self::Llmleaf)
    }

    /// Whether the dialect models the per-item reasoning `signature`. OpenRouter alone — it is what
    /// ports signed reasoning across the router's providers; OpenAI and Groq reject the unknown field.
    fn models_signature(self) -> bool {
        matches!(self, Self::OpenRouter | Self::Llmleaf)
    }

    /// Whether the dialect models encrypted reasoning — the `include: ["reasoning.encrypted_content"]`
    /// statelessness default and `encrypted_content` replay items. Groq documents `include` as
    /// unsupported and never emits encrypted reasoning, so both are omitted there.
    fn models_encrypted_reasoning(self) -> bool {
        matches!(self, Self::OpenAi | Self::OpenRouter | Self::Llmleaf)
    }

    /// Whether we add the `store`/`include` statelessness defaults. An llmleaf upstream adds its own
    /// for the provider it routes to, so the hop must not send them.
    fn sends_stateless_defaults(self) -> bool {
        self != Self::Llmleaf
    }

    /// Whether the dialect can continue a stored response (`previous_response_id`). Groq documents
    /// it as unsupported (along with `store: true`); the others keep response state upstream.
    pub fn continues_stored_responses(self) -> bool {
        self != Self::Groq
    }
}

/// Canonical request → OpenAI **Responses** wire JSON. Dialect-specific `extra` fields ride back out
/// verbatim (principle 7); the two statelessness defaults (`store`, `include`) are the exception — a
/// consumer may override them (see below).
///
/// `stream` selects the upstream transport exactly as [`crate::openai_wire::request_to_openai`] does:
/// `false` collects the whole response in one shot, `true` asks upstream to stream its typed SSE. Unlike
/// the chat wire there is no `stream_options` — the Responses stream always carries usage on its terminal
/// `response.completed` event.
pub fn request_to_openai_responses(
    req: &ChatRequest,
    stream: bool,
    flavor: ResponsesFlavor,
) -> Value {
    let mut obj = Map::new();
    obj.insert("model".into(), json!(req.model));
    // The chat wire's `max_tokens`/`max_completion_tokens` is `max_output_tokens` here.
    if let Some(v) = req.max_tokens {
        obj.insert("max_output_tokens".into(), json!(v));
    }
    if let Some(v) = req.temperature {
        obj.insert("temperature".into(), json!(v));
    }
    if let Some(v) = req.top_p {
        obj.insert("top_p".into(), json!(v));
    }
    // Canonical `stop` has no Responses representation. This function is only reached once the caller has
    // checked `needs_chat_completions` (which lists `stop` among the chat-only features), so a request
    // that gets here already has an empty `stop` — there is nothing to drop and nothing to map.

    // `messages` → the flat `input[]` of typed items, in order. One canonical message can expand into
    // several Responses items (an assistant turn with replayed reasoning + text + tool calls).
    let mut input: Vec<Value> = Vec::new();
    for msg in &req.messages {
        match msg.role {
            Role::System => input.push(json!({ "role": "system", "content": input_content(msg) })),
            Role::User => input.push(json!({ "role": "user", "content": input_content(msg) })),
            Role::Assistant => push_assistant_items(msg, &mut input, flavor),
            // A tool result is a `function_call_output` item keyed by the call it answers.
            Role::Tool => input.push(json!({
                "type": "function_call_output",
                "call_id": msg.tool_call_id.as_deref().unwrap_or_default(),
                "output": msg.text_content(),
            })),
        }
    }
    obj.insert("input".into(), Value::Array(input));

    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                let mut fun = Map::new();
                // Flat in the Responses dialect: `type`/`name`/`parameters` at the top level, not nested
                // under a `function` object like the chat wire.
                fun.insert("type".into(), json!("function"));
                fun.insert("name".into(), json!(t.name));
                if let Some(desc) = &t.description {
                    fun.insert("description".into(), json!(desc));
                }
                fun.insert("parameters".into(), t.parameters.clone());
                // `strict` defaults to TRUE in the Responses dialect (the chat wire defaults it false). A
                // strict-mode schema that isn't strict-clean would start being rejected on the switch to
                // Responses, so send `strict: false` explicitly — schemas keep behaving exactly as they
                // did over chat completions (principle 7: the switch is transparent, not a behavior change).
                fun.insert("strict".into(), json!(false));
                Value::Object(fun)
            })
            .collect();
        obj.insert("tools".into(), json!(tools));
    }
    if let Some(tc) = &req.tool_choice {
        obj.insert("tool_choice".into(), tool_choice_to_responses(tc));
    }
    if let Some(t) = req.thinking {
        // Same lossy ladder as the chat wire's `reasoning_effort`, reused rather than duplicated.
        obj.insert(
            "reasoning".into(),
            json!({ "effort": crate::openai_wire::thinking_effort(t) }),
        );
    }
    obj.insert("stream".into(), json!(stream));
    // A continued response is the canonical `previous_response` (the core has already bound it to the
    // calling key and swapped in the upstream id).
    if let Some(id) = &req.previous_response {
        obj.insert("previous_response_id".into(), json!(id));
    }

    // Pass through anything the consumer sent that we don't model (principle 7). Canonical fields were
    // inserted first, so `or_insert_with` lets a modeled key win over an `extra` collision — same rule
    // as `request_to_openai`.
    for (k, v) in &req.extra {
        obj.entry(k.clone()).or_insert_with(|| v.clone());
    }
    // One cap only: with the canonical cap set as `max_output_tokens`, a chat-wire alias from `extra`
    // would hand upstream a second, different cap.
    if req.max_tokens.is_some() {
        crate::openai_wire::strip_cap_aliases(&mut obj, "max_output_tokens");
    }

    // Statelessness defaults — the ONE place the consumer must be able to override a value we set, so
    // they go in AFTER the `extra` loop with override-aware logic (consumer wins), the reverse of every
    // key above. `store` defaults TRUE upstream, which would have OpenAI silently retain the payload —
    // llmleaf is a stateless proxy and must not let that happen (principles 5, 9), so default it false.
    // With `store: false` there is no server-side reasoning to reference next turn, so ask for the
    // encrypted reasoning inline (`include`): that entry is exactly what makes reasoning replayable
    // across turns for a stateless client (it comes back as a `reasoning` item we echo on the next turn).
    // Flavor-gated: Groq documents `include` as unsupported (its reasoning comes back open, with no
    // encrypted form to ask for), so the default is omitted there — a consumer's explicit `include`
    // still rides through above (their field, principle 7).
    // An llmleaf upstream applies both defaults itself (see [`ResponsesFlavor::Llmleaf`]).
    if flavor.sends_stateless_defaults() {
        obj.entry("store").or_insert(json!(false));
        if flavor.models_encrypted_reasoning() && !obj.contains_key("include") {
            obj.insert("include".into(), json!(["reasoning.encrypted_content"]));
        }
    }

    Value::Object(obj)
}

/// A system/user message's `content`: a bare string for the single-text common case (the cheapest shape,
/// mirroring [`crate::openai_wire`]'s `message_to_openai`), else an array of Responses *input* parts.
fn input_content(msg: &Message) -> Value {
    if msg.content.len() == 1 {
        if let ContentPart::Text { text } = &msg.content[0] {
            return json!(text);
        }
    }
    Value::Array(msg.content.iter().filter_map(input_part).collect())
}

/// One system/user content part → a Responses input part. Reasoning blocks never appear on a
/// system/user turn (they are assistant-only), so they map to nothing here.
fn input_part(p: &ContentPart) -> Option<Value> {
    match p {
        ContentPart::Text { text } => Some(json!({ "type": "input_text", "text": text })),
        ContentPart::ImageUrl { url, detail } => {
            let mut o = Map::new();
            o.insert("type".into(), json!("input_image"));
            // NOTE: `image_url` is a plain STRING in the Responses dialect, not the chat wire's nested
            // `{ "url": … }` object.
            o.insert("image_url".into(), json!(url));
            // `detail` is a REQUIRED field of the Responses `input_image` part (OpenAI's
            // `InputImageContent` and OpenRouter's `InputImage` schemas both list it under
            // `required`), unlike the chat wire where it is optional. When the consumer named none,
            // send `auto`: the value both upstreams document as the default, so the model sees exactly
            // what an omitted detail means on the chat wire (principle 7: no behavior change).
            o.insert("detail".into(), json!(detail.as_deref().unwrap_or("auto")));
            Some(Value::Object(o))
        }
        // The Responses request schema has no input_audio part. `needs_chat_completions` routes any
        // request carrying one to Chat Completions before this mapper runs.
        ContentPart::InputAudio { .. }
        | ContentPart::Thinking { .. }
        | ContentPart::RedactedThinking { .. }
        | ContentPart::Compaction { .. } => None,
    }
}

/// Expand one assistant message into its ordered Responses items: replayed reasoning first, then the
/// visible message, then tool calls — the order the upstream itself emits and the order replay restores.
fn push_assistant_items(msg: &Message, out: &mut Vec<Value>, flavor: ResponsesFlavor) {
    for part in &msg.content {
        match part {
            // Opaque Responses compaction state must be replayed verbatim. The id is part of the
            // upstream item, so keep it alongside the encrypted payload when present.
            ContentPart::Compaction {
                id,
                encrypted_content,
                ..
            } => {
                let mut item = Map::new();
                item.insert("type".into(), json!("compaction"));
                if let Some(id) = id {
                    item.insert("id".into(), json!(id));
                }
                if let Some(data) = encrypted_content {
                    item.insert("encrypted_content".into(), json!(data));
                }
                out.push(Value::Object(item));
            }
            // (a) Each redacted (encrypted) reasoning block replays as its own `reasoning` item — the
            // exact stateless-replay shape our own parse side reads back out (see
            // `openai_responses_to_chunks`), so a client echoing the prior turn round-trips reasoning
            // across turns. Groq models no encrypted reasoning (and never emits one to round-trip), so
            // the block has no request representation there and is dropped like open thinking is on
            // stock OpenAI.
            // A Gemini thought signature (after a fallback away from Gemini) is not OpenAI's encrypted
            // reasoning, and the upstream would reject it as undecryptable; it is left out.
            ContentPart::RedactedThinking { data }
                if flavor.models_encrypted_reasoning() && !crate::is_gemini_signature(data) =>
            {
                out.push(json!({ "type": "reasoning", "summary": [], "encrypted_content": data }));
            }
            // (b) Open `Thinking` text/signature is flavor-gated. Stock OpenAI has NO request
            // representation for it (reasoning stays server-side or encrypted, and a foreign signature
            // means the reasoning came from another vendor and does not port) — drop it, mirroring
            // `content_parts` in `openai_wire.rs`. OpenRouter's beta dialect DOES model it — a
            // `reasoning` item with plaintext `content` and the per-item `signature` — and an Anthropic
            // model behind the router requires exactly that replayed, so emit it there. Groq's dialect
            // replays the same plaintext `content` but models no `signature` (its reasoning is never
            // signed) — an unknown field would be rejected, so it is withheld there.
            ContentPart::Thinking {
                thinking,
                signature,
            } if flavor.replays_open_reasoning() => {
                let mut item = Map::new();
                item.insert("type".into(), json!("reasoning"));
                item.insert("summary".into(), json!([]));
                item.insert(
                    "content".into(),
                    json!([{ "type": "reasoning_text", "text": thinking }]),
                );
                if flavor.models_signature() {
                    if let Some(sig) = signature {
                        item.insert("signature".into(), json!(sig));
                    }
                }
                out.push(Value::Object(item));
            }
            _ => {}
        }
    }
    // (c) The visible answer, if any, as an assistant *input* message with plain-string content
    // (the `EasyInputMessage` shape). The alternative — a `message` item of `output_text` parts — is
    // the *output*-message schema, which requires the upstream's own item `id`: OpenAI's
    // `OutputMessage` lists `id` and `status` as required, and OpenRouter documents that "the `id`
    // and `status` fields are required for any `assistant` role messages" of that shape. The canonical
    // model keeps no upstream item ids to send. The string form needs none, is valid on every
    // Responses flavor, and carries the same text.
    let text = msg.text_content();
    if !text.is_empty() {
        out.push(json!({
            "type": "message",
            "role": "assistant",
            "content": text,
        }));
    }
    // (d) Each tool call as a `function_call` item.
    for c in &msg.tool_calls {
        out.push(json!({
            "type": "function_call",
            "call_id": c.id,
            "name": c.name,
            "arguments": c.arguments,
        }));
    }
}

fn tool_choice_to_responses(tc: &ToolChoice) -> Value {
    match tc {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        // Flat — no nested `function` object, unlike the chat wire's `tool_choice_to_openai`.
        ToolChoice::Named(name) => json!({ "type": "function", "name": name }),
    }
}

/// Chat-completions-only vocabulary the Responses endpoint rejects. Kept as a documented const so the
/// downgrade set is auditable in one place.
const CHAT_ONLY_EXTRA_KEYS: &[&str] = &[
    "response_format",
    "logit_bias",
    "frequency_penalty",
    "presence_penalty",
    "seed",
    "logprobs",
    "n",
    "modalities",
    "audio",
    "prediction",
    "functions",
    "function_call",
    "web_search_options",
    // `stream_options` is NOT listed: it exists on both wires, so it is judged by its contents in
    // [`is_chat_only_extra`].
    "stop",
    "max_completion_tokens",
    "verbosity",
    // The flat chat spelling of the reasoning knob (the Responses dialect nests it as
    // `reasoning.effort`), plus Groq's chat-only reasoning/search vocabulary.
    "reasoning_effort",
    "reasoning_format",
    "search_settings",
];

/// OpenAI's floor for `max_output_tokens`: the `CreateResponse` schema declares `minimum: 16`, and
/// a smaller value is rejected with a 400 (`Invalid 'max_output_tokens': integer below minimum
/// value`). Chat Completions has no such floor, and tiny caps are common (`max_tokens: 1` health
/// probes and classifiers).
const RESPONSES_MIN_MAX_OUTPUT_TOKENS: u32 = 16;

/// Whether this request uses chat-completions-only vocabulary the Responses endpoint rejects — a
/// non-empty canonical `stop`, inline audio, a `max_tokens` below the Responses floor
/// ([`RESPONSES_MIN_MAX_OUTPUT_TOKENS`]), or any `extra` key in [`CHAT_ONLY_EXTRA_KEYS`].
///
/// This is the per-request "use another endpoint" downgrade: a Responses-mode provider that sees such a
/// request serves it over `/chat/completions` instead, transparently, rather than dropping the field
/// (principle 7: no silent dropping of consumer fields — the request is served where its fields are legal).
/// A sub-floor `max_tokens` is never raised to the floor: that would let the model write more than the
/// consumer allowed.
pub fn needs_chat_completions(req: &ChatRequest) -> bool {
    !req.stop.is_empty()
        || req.has_input_audio()
        || req
            .max_tokens
            .is_some_and(|n| n < RESPONSES_MIN_MAX_OUTPUT_TOKENS)
        || req.extra.iter().any(|(k, v)| is_chat_only_extra(k, v))
}

/// Whether one `extra` field is chat-completions-only. `stream_options` exists on BOTH wires with
/// different vocabularies: the Responses `ResponseStreamOptions` models only `include_obfuscation`,
/// while chat's `include_usage` is rejected there. So only a `stream_options` carrying anything else
/// forces the downgrade — a Responses consumer sending `{ "include_obfuscation": false }` stays on
/// Responses (downgrading it would lose its encrypted reasoning, or fail outright when the request
/// [`requires_responses`]).
fn is_chat_only_extra(key: &str, value: &Value) -> bool {
    if key == "stream_options" {
        return match value {
            Value::Object(o) => o.keys().any(|k| k != "include_obfuscation"),
            Value::Null => false,
            _ => true,
        };
    }
    CHAT_ONLY_EXTRA_KEYS.contains(&key)
}

/// Whether this request depends on Responses-only conversation state and therefore must never be
/// downgraded to Chat Completions.
pub fn requires_responses(req: &ChatRequest) -> bool {
    req.previous_response.is_some()
        || req.extra.contains_key("context_management")
        || req.extra.get("store").and_then(Value::as_bool) == Some(true)
        || req.messages.iter().any(|message| {
            message.content.iter().any(|part| {
                matches!(
                    part,
                    ContentPart::RedactedThinking { .. } | ContentPart::Compaction { .. }
                )
            })
        })
}

/// A Responses `usage` object → canonical [`Usage`]. `input_tokens`/`output_tokens` are the Responses
/// dialect's names for prompt/completion; cache hits live under `input_tokens_details.cached_tokens` and
/// cache writes under `input_tokens_details.cache_write_tokens` (both required members of OpenAI's
/// `ResponseUsage` schema; 0 when an upstream omits them); `cost` is OpenRouter's upstream-reported
/// USD price (absent on stock OpenAI). All relayed, never computed (principle 5).
fn responses_usage(usage: &Value) -> Usage {
    Usage {
        prompt_tokens: usage
            .get("input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        completion_tokens: usage
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        total_tokens: usage
            .get("total_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cost_usd: usage.get("cost").and_then(Value::as_f64),
        cache_read_tokens: usage
            .get("input_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_creation_tokens: usage
            .get("input_tokens_details")
            .and_then(|d| d.get("cache_write_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0),
    }
}

/// The terminal finish reason from a Responses `response` object. `completed` is `ToolCalls` when the
/// output carried any `function_call` item (mirroring the chat wire's `tool_calls` finish), else `Stop`;
/// `incomplete` refines by `incomplete_details.reason`; `failed` is `Error`.
fn responses_finish_reason(response: &Value, saw_function_call: bool) -> FinishReason {
    let saw_compaction = response
        .get("output")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items
                .iter()
                .any(|item| item.get("type").and_then(Value::as_str) == Some("compaction"))
        });
    match response.get("status").and_then(Value::as_str) {
        Some("completed") => {
            if saw_function_call {
                FinishReason::ToolCalls
            } else if saw_compaction
                && response
                    .get("output")
                    .and_then(Value::as_array)
                    .is_some_and(|items| {
                        items.iter().all(|item| {
                            item.get("type").and_then(Value::as_str) == Some("compaction")
                        })
                    })
            {
                FinishReason::Compaction
            } else {
                FinishReason::Stop
            }
        }
        Some("incomplete") => match response
            .get("incomplete_details")
            .and_then(|d| d.get("reason"))
            .and_then(Value::as_str)
        {
            Some("max_output_tokens") => FinishReason::Length,
            Some("content_filter") => FinishReason::ContentFilter,
            _ => FinishReason::Stop,
        },
        Some("failed") => FinishReason::Error,
        _ => FinishReason::Stop,
    }
}

/// Complete Responses output items as ordered canonical messages. This is used only when a
/// compaction item occurs or was requested, so the terminal response can replay the exact item
/// sequence even if text was emitted before and after the compaction.
fn output_item_as_message(item: &Value) -> Option<Message> {
    let mut message = Message {
        role: Role::Assistant,
        content: Vec::new(),
        tool_calls: Vec::new(),
        tool_call_id: None,
        name: None,
    };
    match item.get("type").and_then(Value::as_str)? {
        "compaction" => message.content.push(ContentPart::Compaction {
            id: item.get("id").and_then(Value::as_str).map(str::to_owned),
            content: item
                .get("content")
                .and_then(Value::as_str)
                .map(str::to_owned),
            encrypted_content: item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .map(str::to_owned),
            signature: item
                .get("signature")
                .and_then(Value::as_str)
                .map(str::to_owned),
            output_index: None,
        }),
        "message" => {
            for part in item
                .get("content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if part.get("type").and_then(Value::as_str) == Some("output_text") {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        message.content.push(ContentPart::Text {
                            text: text.to_owned(),
                        });
                    }
                }
            }
        }
        "reasoning" => {
            for key in ["summary", "content"] {
                for part in item
                    .get(key)
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        message.content.push(ContentPart::Thinking {
                            thinking: text.to_owned(),
                            signature: None,
                        });
                    }
                }
            }
            if let Some(signature) = item.get("signature").and_then(Value::as_str) {
                if let Some(ContentPart::Thinking { signature: sig, .. }) =
                    message.content.last_mut()
                {
                    *sig = Some(signature.to_owned());
                }
            }
            if let Some(data) = item.get("encrypted_content").and_then(Value::as_str) {
                message.content.push(ContentPart::RedactedThinking {
                    data: data.to_owned(),
                });
            }
        }
        "function_call" => message.tool_calls.push(ToolCall {
            id: item
                .get("call_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            name: item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            arguments: item
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        }),
        _ => return None,
    }
    Some(message)
}

/// The collected (non-streaming) Responses object → canonical chunks — the mirror of
/// [`crate::openai_wire::openai_to_chunks`]. The Responses dialect has no `n`/choices, so the choice
/// index is always 0. Emission order: [`StreamChunk::Start`], the `output[]` items in order, the usage
/// report, then the terminal [`StreamChunk::Finish`].
pub fn openai_responses_to_chunks(value: Value, fallback_model: &str) -> Vec<StreamChunk> {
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

    // A running counter across `function_call` items — the Responses object reports them in order but
    // carries no per-call index, so it is synthesized here (the chat wire does the same by enumeration).
    let mut call_index: u32 = 0;
    let mut saw_function_call = false;

    if let Some(output) = value.get("output").and_then(Value::as_array) {
        let preserve_order = output
            .iter()
            .any(|item| item.get("type").and_then(Value::as_str) == Some("compaction"));
        for (output_index, item) in output.iter().enumerate() {
            match item.get("type").and_then(Value::as_str) {
                Some("compaction") => {
                    chunks.push(StreamChunk::Compaction {
                        index: 0,
                        id: item.get("id").and_then(Value::as_str).map(str::to_owned),
                        delta: item
                            .get("content")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                        encrypted_content: item
                            .get("encrypted_content")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                        signature: item
                            .get("signature")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                        output_index: Some(output_index as u32),
                    });
                }
                Some("reasoning") => {
                    // Reasoning leads the answer it justifies. `summary[].text` (`summary_text`) and
                    // `content[].text` (`reasoning_text`) are open reasoning; a per-item `signature`
                    // (OpenRouter routing an Anthropic model) signs that open text and must survive for
                    // replay; `encrypted_content` is the redacted block we replay verbatim next turn.
                    for key in ["summary", "content"] {
                        if let Some(arr) = item.get(key).and_then(Value::as_array) {
                            for entry in arr {
                                if let Some(t) = entry.get("text").and_then(Value::as_str) {
                                    if !t.is_empty() {
                                        chunks.push(StreamChunk::Thinking {
                                            index: 0,
                                            delta: t.to_string(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                    if let Some(sig) = item.get("signature").and_then(Value::as_str) {
                        if !sig.is_empty() {
                            chunks.push(StreamChunk::ThinkingSignature {
                                index: 0,
                                signature: sig.to_string(),
                            });
                        }
                    }
                    if let Some(data) = item.get("encrypted_content").and_then(Value::as_str) {
                        if !data.is_empty() {
                            chunks.push(StreamChunk::RedactedThinking {
                                index: 0,
                                data: data.to_string(),
                            });
                        }
                    }
                }
                Some("message") => {
                    if let Some(content) = item.get("content").and_then(Value::as_array) {
                        for part in content {
                            // Only `output_text` is visible answer; `refusal` parts are noted but not
                            // emitted as content (they carry no assistant answer).
                            if part.get("type").and_then(Value::as_str) == Some("output_text") {
                                if let Some(t) = part.get("text").and_then(Value::as_str) {
                                    if !t.is_empty() {
                                        chunks.push(StreamChunk::Content {
                                            index: 0,
                                            delta: t.to_string(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                Some("function_call") => {
                    saw_function_call = true;
                    chunks.push(StreamChunk::ToolCall {
                        index: 0,
                        call: ToolCallDelta {
                            index: call_index,
                            id: item
                                .get("call_id")
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                            name: item.get("name").and_then(Value::as_str).map(str::to_owned),
                            arguments: item
                                .get("arguments")
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                        },
                    });
                    call_index += 1;
                }
                // Other item types (`web_search_call`, etc.) carry no canonical output — ignore them.
                _ => {}
            }
            if preserve_order {
                if let Some(message) = output_item_as_message(item) {
                    chunks.push(StreamChunk::OutputItem { index: 0, message });
                }
            }
        }
    }

    if let Some(usage) = value.get("usage") {
        chunks.push(StreamChunk::Usage(responses_usage(usage)));
    }
    chunks.push(StreamChunk::Finish {
        index: 0,
        reason: responses_finish_reason(&value, saw_function_call),
    });

    chunks
}

// ---------------------------------------------------------------------------------------------
// Incremental streaming (SSE): one Responses event JSON → canonical chunks
// ---------------------------------------------------------------------------------------------

/// State threaded through a Responses SSE stream. Unlike the chat wire — whose tool-call deltas each
/// carry their own index — the Responses stream identifies a tool call by its output-item id, so the map
/// from that id to a canonical call index is rebuilt here as `output_item.added` events arrive.
pub struct ResponsesSseState {
    /// Fallback model id stamped on [`StreamChunk::Start`] when the `response.created` event omits one.
    fallback_model: String,
    /// Guards the single opening [`StreamChunk::Start`].
    seen_start: bool,
    /// Output-item id (of a `function_call`) → its canonical tool-call index, and whether any of its
    /// argument text has been emitted yet (see [`flush_whole_arguments`]).
    call_indices: HashMap<String, (u32, bool)>,
    /// Next canonical tool-call index to assign.
    next_call_index: u32,
    /// Whether any `function_call` output item was seen (drives the `completed` → `ToolCalls` finish).
    saw_function_call: bool,
    /// Set once the terminal event (`completed`/`incomplete`/`failed`) has emitted its [`StreamChunk::Finish`].
    finished: bool,
    preserve_order: bool,
}

impl ResponsesSseState {
    /// Fresh state carrying the fallback model for the opening [`StreamChunk::Start`].
    pub fn new(fallback_model: String) -> Self {
        Self {
            fallback_model,
            seen_start: false,
            call_indices: HashMap::new(),
            next_call_index: 0,
            saw_function_call: false,
            finished: false,
            preserve_order: false,
        }
    }

    pub fn preserving_order(mut self) -> Self {
        self.preserve_order = true;
        self
    }

    /// Whether the terminal event has been processed — the stream loop stops once this is set (the
    /// Responses SSE has no `[DONE]` sentinel).
    pub fn is_finished(&self) -> bool {
        self.finished
    }
}

/// One Responses SSE event JSON (the object after `data: `) → canonical chunks. The streaming mirror of
/// [`openai_responses_to_chunks`], dispatched on the event's `"type"` discriminator. Every `data:`
/// payload is a self-describing JSON object, so the SSE `event:` lines can be ignored. A mid-stream
/// `error` event is NOT handled here (this returns only chunks) — [`openai_responses_sse_to_stream`]
/// intercepts it and surfaces an upstream failure, mirroring how [`crate::ollama`] handles its inline
/// error object.
pub fn openai_responses_event_to_canonical(
    value: &Value,
    st: &mut ResponsesSseState,
) -> Vec<StreamChunk> {
    let mut out = Vec::new();
    match value.get("type").and_then(Value::as_str).unwrap_or("") {
        // A second `response.created` (guard false) is ignored — the single `Start` is already out.
        "response.created" if !st.seen_start => {
            let response = value.get("response");
            let id = response
                .and_then(|r| r.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let model = response
                .and_then(|r| r.get("model"))
                .and_then(Value::as_str)
                .unwrap_or(&st.fallback_model)
                .to_string();
            out.push(StreamChunk::Start { id, model });
            st.seen_start = true;
        }
        "response.output_item.added" => {
            if let Some(item) = value.get("item").filter(|i| is_function_call(i)) {
                out.push(open_function_call(item, st));
            }
        }
        "response.function_call_arguments.delta" => {
            if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                let index = match value
                    .get("item_id")
                    .and_then(Value::as_str)
                    .and_then(|id| st.call_indices.get_mut(id))
                {
                    Some((index, streamed)) => {
                        *streamed = true;
                        *index
                    }
                    None => 0,
                };
                out.push(StreamChunk::ToolCall {
                    index: 0,
                    call: ToolCallDelta {
                        index,
                        id: None,
                        name: None,
                        arguments: Some(delta.to_string()),
                    },
                });
            }
        }
        "response.output_text.delta" => {
            if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                out.push(StreamChunk::Content {
                    index: 0,
                    delta: delta.to_string(),
                });
            }
        }
        "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" => {
            if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                out.push(StreamChunk::Thinking {
                    index: 0,
                    delta: delta.to_string(),
                });
            }
        }
        // The whole argument string. Only emitted when no delta carried any of it (see
        // [`flush_whole_arguments`]); otherwise it duplicates what already streamed.
        "response.function_call_arguments.done" => {
            if let (Some(item_id), Some(args)) = (
                value.get("item_id").and_then(Value::as_str),
                value.get("arguments").and_then(Value::as_str),
            ) {
                out.extend(flush_whole_arguments(st, item_id, args));
            }
        }
        "response.output_item.done" if value.get("item").is_some_and(is_function_call) => {
            let item = &value["item"];
            match item.get("id").and_then(Value::as_str) {
                // Opened by `output_item.added`: only arguments that never streamed are still owed.
                Some(item_id) if st.call_indices.contains_key(item_id) => {
                    let args = item.get("arguments").and_then(Value::as_str).unwrap_or("");
                    out.extend(flush_whole_arguments(st, item_id, args));
                }
                // Never opened: an upstream that reports the call only once, complete. Emit it whole.
                Some(_) => out.push(open_function_call(item, st)),
                // No id to correlate with an earlier `added` — emitting could duplicate the call.
                None => {}
            }
            if st.preserve_order {
                if let Some(message) = output_item_as_message(item) {
                    out.push(StreamChunk::OutputItem { index: 0, message });
                }
            }
        }
        "response.output_item.done" => {
            // A completed `reasoning` item carries what only arrives whole: the per-item `signature`
            // signing the streamed reasoning text (OpenRouter routing an Anthropic model — no delta
            // event exists for it), and the redacted block to replay next turn.
            let item = value.get("item");
            if item.and_then(|i| i.get("type")).and_then(Value::as_str) == Some("reasoning") {
                if let Some(sig) = item
                    .and_then(|i| i.get("signature"))
                    .and_then(Value::as_str)
                {
                    if !sig.is_empty() {
                        out.push(StreamChunk::ThinkingSignature {
                            index: 0,
                            signature: sig.to_string(),
                        });
                    }
                }
                if let Some(data) = item
                    .and_then(|i| i.get("encrypted_content"))
                    .and_then(Value::as_str)
                {
                    if !data.is_empty() {
                        out.push(StreamChunk::RedactedThinking {
                            index: 0,
                            data: data.to_string(),
                        });
                    }
                }
            } else if item.and_then(|i| i.get("type")).and_then(Value::as_str) == Some("compaction")
            {
                out.push(StreamChunk::Compaction {
                    index: 0,
                    id: item
                        .and_then(|i| i.get("id"))
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    delta: item
                        .and_then(|i| i.get("content"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    encrypted_content: item
                        .and_then(|i| i.get("encrypted_content"))
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    signature: item
                        .and_then(|i| i.get("signature"))
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    output_index: value
                        .get("output_index")
                        .and_then(Value::as_u64)
                        .map(|n| n as u32),
                });
            }
            if st.preserve_order {
                if let Some(message) = item.and_then(output_item_as_message) {
                    out.push(StreamChunk::OutputItem { index: 0, message });
                }
            }
        }
        "response.completed" | "response.incomplete" | "response.failed" => {
            if let Some(response) = value.get("response") {
                if let Some(usage) = response.get("usage") {
                    out.push(StreamChunk::Usage(responses_usage(usage)));
                }
                out.push(StreamChunk::Finish {
                    index: 0,
                    reason: responses_finish_reason(response, st.saw_function_call),
                });
            }
            st.finished = true;
        }
        // Everything else is a duplicate or structural event with no canonical content:
        // `response.in_progress`, `content_part.*`, the `*.done` text duplicates, `reasoning_summary_part.*`.
        _ => {}
    }
    out
}

fn is_function_call(item: &Value) -> bool {
    item.get("type").and_then(Value::as_str) == Some("function_call")
}

/// Open a new canonical tool call for a `function_call` output item: assign the next call index,
/// register the item id so later argument events resolve to it, and emit its id/name — plus any
/// argument text the item already carries (an upstream may send it whole on `output_item.added`, or
/// report the call only once on `output_item.done`; dropping it would lose the call's arguments).
fn open_function_call(item: &Value, st: &mut ResponsesSseState) -> StreamChunk {
    st.saw_function_call = true;
    let idx = st.next_call_index;
    st.next_call_index += 1;
    let arguments = item
        .get("arguments")
        .and_then(Value::as_str)
        .filter(|a| !a.is_empty())
        .map(str::to_owned);
    if let Some(item_id) = item.get("id").and_then(Value::as_str) {
        st.call_indices
            .insert(item_id.to_string(), (idx, arguments.is_some()));
    }
    StreamChunk::ToolCall {
        index: 0,
        call: ToolCallDelta {
            index: idx,
            id: item
                .get("call_id")
                .and_then(Value::as_str)
                .map(str::to_owned),
            name: item.get("name").and_then(Value::as_str).map(str::to_owned),
            arguments,
        },
    }
}

/// The complete argument string of an already-opened call (from `function_call_arguments.done` or the
/// finished `output_item.done`), emitted ONLY when no `function_call_arguments.delta` carried any of
/// it. OpenAI streams arguments as deltas, but not every upstream on this wire does; this keeps a call
/// whose arguments arrive only whole from reaching the consumer with empty arguments, without ever
/// duplicating text that did stream.
fn flush_whole_arguments(
    st: &mut ResponsesSseState,
    item_id: &str,
    args: &str,
) -> Option<StreamChunk> {
    let (index, streamed) = st.call_indices.get_mut(item_id)?;
    if *streamed || args.is_empty() {
        return None;
    }
    *streamed = true;
    Some(StreamChunk::ToolCall {
        index: 0,
        call: ToolCallDelta {
            index: *index,
            id: None,
            name: None,
            arguments: Some(args.to_owned()),
        },
    })
}

/// Stream an OpenAI **Responses** SSE response into canonical chunks — the Responses mirror of
/// [`crate::openai_wire::openai_sse_to_stream`]. It owns the rolling SSE buffer, rejoins each `data:`
/// frame via [`crate::openai_wire::sse_payloads`] (a frame split across TCP reads is stitched back
/// together), and dispatches every event JSON through [`openai_responses_event_to_canonical`] — tokens
/// flow as they arrive (principle 4). There is no `[DONE]` sentinel: the loop ends once the terminal
/// `response.completed`/`incomplete`/`failed` event arrives (or the transport ends). A mid-stream `error`
/// event surfaces as [`ModelError::Upstream`] (`status: 500`), the same taxonomy [`crate::ollama`] uses
/// for its inline stream error; a transport error rides through verbatim; an undecodable frame becomes
/// [`ModelError::Mapping`].
pub fn openai_responses_sse_to_stream(
    body: crate::transport::BytesStream,
    model: String,
    preserve_order: bool,
) -> ResponseStream {
    Box::pin(async_stream::stream! {
        let mut bytes = body;
        let mut buf: Vec<u8> = Vec::with_capacity(1024);
        let mut st = if preserve_order { ResponsesSseState::new(model).preserving_order() } else { ResponsesSseState::new(model) };
        while let Some(item) = bytes.next().await {
            let chunk = match item {
                Ok(b) => b,
                Err(e) => {
                    // The transport already mapped this to the canonical taxonomy.
                    yield Err(e);
                    return;
                }
            };
            for payload in crate::openai_wire::sse_payloads(&mut buf, &chunk) {
                // The Responses dialect ends on its terminal event, not a `[DONE]` sentinel — but some
                // OpenAI-wire intermediaries append one anyway. Skip it rather than fail the decode.
                if payload == "[DONE]" {
                    continue;
                }
                match serde_json::from_str::<Value>(&payload) {
                    Ok(v) => {
                        // A mid-stream `error` event is an upstream failure, not a parse failure —
                        // surface it the way `crate::ollama` surfaces its inline stream error.
                        if v.get("type").and_then(Value::as_str) == Some("error") {
                            // OpenAI's `ResponseErrorEvent` puts `message` at the top level; some
                            // compatible upstreams nest it as `error.message` (their HTTP error body
                            // shape). Read either before falling back to the raw event.
                            let message = v
                                .get("message")
                                .or_else(|| v.get("error").and_then(|e| e.get("message")))
                                .and_then(Value::as_str)
                                .map(str::to_string)
                                .unwrap_or_else(|| v.to_string());
                            yield Err(ModelError::Upstream { status: 500, message });
                            return;
                        }
                        for c in openai_responses_event_to_canonical(&v, &mut st) {
                            yield Ok(c);
                        }
                    }
                    Err(e) => {
                        yield Err(ModelError::Mapping(e.to_string()));
                        return;
                    }
                }
            }
            if st.is_finished() {
                break;
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmleaf_model::{Message, Thinking, ToolCall, ToolDef};

    fn user_req(text: &str) -> ChatRequest {
        ChatRequest {
            model: "gpt-5".into(),
            messages: vec![Message::text(Role::User, text)],
            max_tokens: Some(64),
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
    fn opaque_compaction_round_trips_through_responses_wire() {
        let response = json!({
            "id": "resp_1", "model": "gpt-5.3-codex", "status": "completed",
            "output": [
                { "type": "compaction", "id": "cmp_1", "encrypted_content": "opaque" },
                { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "done" }] }
            ]
        });
        let chunks = openai_responses_to_chunks(response, "fallback");
        assert!(
            matches!(&chunks[1], StreamChunk::Compaction { id: Some(id), encrypted_content: Some(data), .. } if id == "cmp_1" && data == "opaque")
        );
        assert!(matches!(
            &chunks.last().unwrap(),
            StreamChunk::Finish {
                reason: FinishReason::Stop,
                ..
            }
        ));
        let collected = llmleaf_model::collect_chunks(chunks);
        let mut req = user_req("continue");
        req.model = "gpt-5.3-codex".into();
        req.extra.insert(
            "context_management".into(),
            json!([{"type":"compaction","compact_threshold":200000}]),
        );
        req.messages.insert(
            0,
            Message {
                role: Role::Assistant,
                content: collected.choices[0].compaction.clone(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            },
        );
        assert!(requires_responses(&req));
        let wire = request_to_openai_responses(&req, false, ResponsesFlavor::OpenAi);
        assert_eq!(
            wire["input"][0],
            json!({"type":"compaction","id":"cmp_1","encrypted_content":"opaque"})
        );
        assert_eq!(wire["context_management"], req.extra["context_management"]);
    }

    #[test]
    fn ordered_output_keeps_text_on_both_sides_of_compaction() {
        let response = json!({
            "id":"resp_1", "status":"completed", "output":[
                {"type":"message","role":"assistant","content":[{"type":"output_text","text":"before"}]},
                {"type":"compaction","id":"cmp_1","encrypted_content":"opaque"},
                {"type":"message","role":"assistant","content":[{"type":"output_text","text":"after"}]}
            ]
        });
        let collected = llmleaf_model::collect_chunks(openai_responses_to_chunks(response, "m"));
        let output = &collected.choices[0].output;
        assert_eq!(output.len(), 3);
        assert_eq!(output[0].text_content(), "before");
        assert!(
            matches!(&output[1].content[0], ContentPart::Compaction { id: Some(id), .. } if id == "cmp_1")
        );
        assert_eq!(output[2].text_content(), "after");
    }

    #[test]
    fn sse_compaction_item_survives_until_terminal_response() {
        let mut st = ResponsesSseState::new("gpt-5.3-codex".into());
        let created = openai_responses_event_to_canonical(
            &json!({
                "type": "response.created", "response": {"id":"resp_1","model":"gpt-5.3-codex"}
            }),
            &mut st,
        );
        assert!(matches!(&created[0], StreamChunk::Start { .. }));
        let item = openai_responses_event_to_canonical(
            &json!({
                "type":"response.output_item.done",
                "item":{"type":"compaction","id":"cmp_1","encrypted_content":"opaque"}
            }),
            &mut st,
        );
        assert!(
            matches!(&item[0], StreamChunk::Compaction { id: Some(id), encrypted_content: Some(data), .. } if id == "cmp_1" && data == "opaque")
        );
        let terminal = openai_responses_event_to_canonical(
            &json!({
                "type":"response.completed", "response":{"status":"completed","output":[{"type":"compaction"}]}
            }),
            &mut st,
        );
        assert!(matches!(
            &terminal[0],
            StreamChunk::Finish {
                reason: FinishReason::Compaction,
                ..
            }
        ));
    }

    #[test]
    fn request_maps_core_fields_and_stateless_defaults() {
        let req = user_req("hi");
        let wire = request_to_openai_responses(&req, false, ResponsesFlavor::OpenAi);
        assert_eq!(wire["model"], "gpt-5");
        // `max_tokens` becomes `max_output_tokens`; no chat-wire `max_tokens` leaks through.
        assert_eq!(wire["max_output_tokens"], 64);
        assert!(wire.get("max_tokens").is_none());
        // Single text collapses to a bare string content, mirroring the chat wire.
        assert_eq!(wire["input"][0]["role"], "user");
        assert_eq!(wire["input"][0]["content"], "hi");
        assert_eq!(wire["stream"], false);
        // No `stream_options` on the Responses wire.
        assert!(wire.get("stream_options").is_none());
        // Statelessness defaults: never let the upstream store the payload; make reasoning replayable.
        assert_eq!(wire["store"], false);
        assert_eq!(wire["include"], json!(["reasoning.encrypted_content"]));
    }

    #[test]
    fn stateful_and_encrypted_continuations_require_responses() {
        let mut req = user_req("next");
        req.previous_response = Some("resp_previous".into());
        assert!(requires_responses(&req));

        req.previous_response = None;
        req.extra.clear();
        req.extra.insert("store".into(), json!(true));
        assert!(requires_responses(&req));

        req.extra.clear();
        req.messages.push(Message {
            role: Role::Assistant,
            content: vec![ContentPart::RedactedThinking {
                data: "encrypted".into(),
            }],
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
        });
        assert!(requires_responses(&req));
    }

    #[test]
    fn request_maps_system_user_image_and_tools() {
        let mut req = user_req("describe");
        req.messages = vec![
            Message::text(Role::System, "be terse"),
            Message {
                role: Role::User,
                content: vec![
                    ContentPart::Text {
                        text: "what is this".into(),
                    },
                    ContentPart::ImageUrl {
                        url: "https://img/x.png".into(),
                        detail: Some("high".into()),
                    },
                ],
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
            },
        ];
        req.tools = vec![ToolDef {
            name: "get_weather".into(),
            description: Some("look up weather".into()),
            parameters: json!({ "type": "object" }),
        }];
        req.tool_choice = Some(ToolChoice::Named("get_weather".into()));
        let wire = request_to_openai_responses(&req, false, ResponsesFlavor::OpenAi);

        // System is a bare-string content item.
        assert_eq!(
            wire["input"][0],
            json!({ "role": "system", "content": "be terse" })
        );
        // User multipart: input_text + input_image with a plain-STRING image_url and a detail.
        let user = &wire["input"][1];
        assert_eq!(user["role"], "user");
        assert_eq!(
            user["content"][0],
            json!({ "type": "input_text", "text": "what is this" })
        );
        assert_eq!(
            user["content"][1],
            json!({ "type": "input_image", "image_url": "https://img/x.png", "detail": "high" })
        );
        // Flat tool shape with an explicit `strict: false` (Responses defaults it true).
        assert_eq!(
            wire["tools"][0],
            json!({
                "type": "function",
                "name": "get_weather",
                "description": "look up weather",
                "parameters": { "type": "object" },
                "strict": false
            })
        );
        // Flat tool_choice: no nested `function` object.
        assert_eq!(
            wire["tool_choice"],
            json!({ "type": "function", "name": "get_weather" })
        );
    }

    #[test]
    fn request_replays_reasoning_and_tool_round_trip() {
        // A prior assistant turn: encrypted reasoning + visible text + a tool call, then the tool result.
        let mut req = user_req("continue");
        req.messages = vec![
            Message::text(Role::User, "weather?"),
            Message {
                role: Role::Assistant,
                content: vec![
                    ContentPart::RedactedThinking {
                        data: "ENC1".into(),
                    },
                    ContentPart::Text {
                        text: "let me check".into(),
                    },
                ],
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "get_weather".into(),
                    arguments: "{\"city\":\"Paris\"}".into(),
                }],
                tool_call_id: None,
                name: None,
            },
            Message {
                role: Role::Tool,
                content: vec![ContentPart::Text {
                    text: "sunny".into(),
                }],
                tool_calls: vec![],
                tool_call_id: Some("call_1".into()),
                name: None,
            },
        ];
        let wire = request_to_openai_responses(&req, false, ResponsesFlavor::OpenAi);
        let input = wire["input"].as_array().unwrap();
        // user, reasoning, message, function_call, function_call_output — in that order.
        assert_eq!(input[0]["role"], "user");
        assert_eq!(
            input[1],
            json!({ "type": "reasoning", "summary": [], "encrypted_content": "ENC1" })
        );
        // The assistant text uses the id-free input-message shape (plain string content).
        assert_eq!(
            input[2],
            json!({
                "type": "message",
                "role": "assistant",
                "content": "let me check"
            })
        );
        assert_eq!(
            input[3],
            json!({
                "type": "function_call",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": "{\"city\":\"Paris\"}"
            })
        );
        assert_eq!(
            input[4],
            json!({ "type": "function_call_output", "call_id": "call_1", "output": "sunny" })
        );
    }

    /// An assistant turn with open thinking (text + signature), a redacted block, and visible text —
    /// the replay shape whose handling is the one flavor difference on this wire.
    fn thinking_replay_req() -> ChatRequest {
        let mut req = user_req("go");
        req.messages = vec![Message {
            role: Role::Assistant,
            content: vec![
                ContentPart::Thinking {
                    thinking: "internal".into(),
                    signature: Some("sig".into()),
                },
                ContentPart::RedactedThinking { data: "ENC".into() },
                ContentPart::Text {
                    text: "answer".into(),
                },
            ],
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
        }];
        req
    }

    #[test]
    fn openai_flavor_drops_open_thinking_but_keeps_redacted() {
        // Stock OpenAI: open thinking (text/signature) has no request representation and is dropped;
        // the redacted block replays.
        let req = thinking_replay_req();
        let input = request_to_openai_responses(&req, false, ResponsesFlavor::OpenAi)["input"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(input.len(), 2); // reasoning + message; the open thinking produced nothing
        assert_eq!(input[0]["type"], "reasoning");
        assert_eq!(input[0]["encrypted_content"], "ENC");
        assert_eq!(input[1]["type"], "message");
    }

    #[test]
    fn openrouter_flavor_replays_open_thinking_with_signature() {
        // OpenRouter's beta dialect models open reasoning: the thinking text replays as a `reasoning`
        // item with plaintext `content` and the per-item `signature` (an Anthropic model behind the
        // router requires the signed block back verbatim), ahead of the redacted block and the message.
        let req = thinking_replay_req();
        let input = request_to_openai_responses(&req, false, ResponsesFlavor::OpenRouter)["input"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(input.len(), 3);
        assert_eq!(
            input[0],
            json!({
                "type": "reasoning",
                "summary": [],
                "content": [{ "type": "reasoning_text", "text": "internal" }],
                "signature": "sig",
            })
        );
        assert_eq!(input[1]["encrypted_content"], "ENC");
        assert_eq!(input[2]["type"], "message");

        // Without a signature the item still replays — just unsigned.
        let mut req = user_req("go");
        req.messages = vec![Message {
            role: Role::Assistant,
            content: vec![ContentPart::Thinking {
                thinking: "unsigned".into(),
                signature: None,
            }],
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
        }];
        let input = request_to_openai_responses(&req, false, ResponsesFlavor::OpenRouter)["input"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(input[0]["content"][0]["text"], "unsigned");
        assert!(input[0].get("signature").is_none());
    }

    #[test]
    fn groq_flavor_replays_open_thinking_unsigned_and_drops_encrypted() {
        // Groq's beta dialect: open reasoning replays as plaintext `content` like OpenRouter's, but
        // UNSIGNED (Groq models no `signature`; the foreign signature is withheld, not sent to be
        // rejected) — and the redacted block has no Groq representation (encrypted reasoning does not
        // exist there), so it is dropped.
        let req = thinking_replay_req();
        let wire = request_to_openai_responses(&req, false, ResponsesFlavor::Groq);
        let input = wire["input"].as_array().unwrap();
        assert_eq!(input.len(), 2); // reasoning + message; the redacted block produced nothing
        assert_eq!(
            input[0],
            json!({
                "type": "reasoning",
                "summary": [],
                "content": [{ "type": "reasoning_text", "text": "internal" }],
            })
        );
        assert_eq!(input[1]["type"], "message");
        // The `store: false` statelessness default still applies (Groq accepts false/null); the
        // `include` default does NOT — Groq documents `include` as unsupported.
        assert_eq!(wire["store"], false);
        assert!(wire.get("include").is_none());
    }

    #[test]
    fn groq_flavor_lets_an_explicit_consumer_include_ride_through() {
        // Only OUR `include` statelessness default is withheld for Groq; a consumer's explicit
        // `include` is their field and rides through verbatim (principle 7).
        let mut req = user_req("hi");
        req.extra =
            serde_json::from_value(json!({ "include": ["message.output_text.logprobs"] })).unwrap();
        let wire = request_to_openai_responses(&req, false, ResponsesFlavor::Groq);
        assert_eq!(wire["include"], json!(["message.output_text.logprobs"]));
    }

    #[test]
    fn llmleaf_flavor_replays_all_reasoning_without_stateless_defaults() {
        // The upstream node adds `store`/`include` for its own provider. Sent from here they would
        // ride through to an Anthropic upstream, which rejects them.
        let req = thinking_replay_req();
        let wire = request_to_openai_responses(&req, false, ResponsesFlavor::Llmleaf);
        let input = wire["input"].as_array().unwrap();
        assert_eq!(input.len(), 3);
        assert_eq!(input[0]["signature"], "sig");
        assert_eq!(input[1]["encrypted_content"], "ENC");
        assert_eq!(input[2]["type"], "message");
        assert!(wire.get("store").is_none());
        assert!(wire.get("include").is_none());

        // A consumer's explicit fields still ride through.
        let mut req = user_req("hi");
        req.extra = serde_json::from_value(json!({ "store": true, "include": ["x"] })).unwrap();
        let wire = request_to_openai_responses(&req, false, ResponsesFlavor::Llmleaf);
        assert_eq!(wire["store"], true);
        assert_eq!(wire["include"], json!(["x"]));
    }

    #[test]
    fn request_thinking_maps_to_reasoning_effort() {
        let effort = |t| {
            let mut req = user_req("hi");
            req.thinking = Some(t);
            request_to_openai_responses(&req, false, ResponsesFlavor::OpenAi)["reasoning"]["effort"]
                .clone()
        };
        assert_eq!(effort(Thinking::Low), "low");
        assert_eq!(effort(Thinking::Med), "medium");
        // The upper rungs collapse onto `high`, same lossy ladder as the chat wire.
        assert_eq!(effort(Thinking::Highx), "high");
        assert!(
            request_to_openai_responses(&user_req("hi"), false, ResponsesFlavor::OpenAi)
                .get("reasoning")
                .is_none()
        );
    }

    #[test]
    fn request_extra_passes_through_and_consumer_overrides_stateless_defaults() {
        let mut req = user_req("hi");
        req.extra = serde_json::from_value(json!({
            "prompt_cache_key": "abc",
            "store": true,
            "include": ["reasoning.encrypted_content", "message.output_text.logprobs"]
        }))
        .unwrap();
        req.previous_response = Some("resp_previous".into());
        let wire = request_to_openai_responses(&req, true, ResponsesFlavor::OpenAi);
        // Unmodeled field rides through verbatim (principle 7).
        assert_eq!(wire["prompt_cache_key"], "abc");
        // The consumer's explicit `store`/`include` win over our stateless defaults.
        assert_eq!(wire["store"], true);
        assert_eq!(wire["previous_response_id"], "resp_previous");
        assert_eq!(
            wire["include"],
            json!([
                "reasoning.encrypted_content",
                "message.output_text.logprobs"
            ])
        );
    }

    #[test]
    fn previous_response_id_comes_from_the_canonical_field() {
        let mut req = user_req("next");
        assert!(
            request_to_openai_responses(&req, false, ResponsesFlavor::OpenAi)
                .get("previous_response_id")
                .is_none()
        );
        // The canonical field wins over a stray `extra` key (providers refuse that key before they
        // build a body; the mapper still never lets it override).
        req.previous_response = Some("resp_bound".into());
        req.extra
            .insert("previous_response_id".into(), json!("resp_raw"));
        for flavor in [
            ResponsesFlavor::OpenAi,
            ResponsesFlavor::OpenRouter,
            ResponsesFlavor::Llmleaf,
        ] {
            let wire = request_to_openai_responses(&req, false, flavor);
            assert_eq!(wire["previous_response_id"], "resp_bound");
        }
        assert!(!ResponsesFlavor::Groq.continues_stored_responses());
    }

    #[test]
    fn needs_chat_completions_positives_and_negatives() {
        // A plain request stays on Responses.
        assert!(!needs_chat_completions(&user_req("hi")));
        // A non-empty `stop` forces the chat-completions downgrade.
        let mut req = user_req("hi");
        req.stop = vec!["\n".into()];
        assert!(needs_chat_completions(&req));
        // Chat audio uses the Chat Completions `input_audio` part shape.
        let mut req = user_req("listen");
        req.messages[0].content.push(ContentPart::InputAudio {
            data: "UklGRg==".into(),
            format: "wav".into(),
        });
        assert!(needs_chat_completions(&req));
        // A chat-only `extra` key does too.
        for key in [
            "response_format",
            "logit_bias",
            "logprobs",
            "n",
            "verbosity",
            "reasoning_effort",
            "reasoning_format",
            "search_settings",
        ] {
            let mut req = user_req("hi");
            req.extra.insert(key.into(), json!(true));
            assert!(
                needs_chat_completions(&req),
                "{key} must force the downgrade"
            );
        }
        // An unrelated `extra` key does not.
        let mut req = user_req("hi");
        req.extra.insert("prompt_cache_key".into(), json!("x"));
        assert!(!needs_chat_completions(&req));
    }

    #[test]
    fn collected_response_maps_reasoning_text_toolcall_and_usage() {
        let resp = json!({
            "id": "resp_1",
            "model": "gpt-5",
            "status": "completed",
            "output": [
                { "type": "reasoning", "summary": [{ "type": "summary_text", "text": "think" }],
                  "encrypted_content": "ENC" },
                { "type": "message", "role": "assistant",
                  "content": [{ "type": "output_text", "text": "hello" }] },
                { "type": "function_call", "call_id": "call_1", "name": "get_weather",
                  "arguments": "{\"city\":\"Paris\"}" }
            ],
            "usage": {
                "input_tokens": 9, "output_tokens": 3, "total_tokens": 12,
                "input_tokens_details": { "cached_tokens": 4 }
            }
        });
        let chunks = openai_responses_to_chunks(resp, "fallback");
        assert!(
            matches!(&chunks[0], StreamChunk::Start { id, model } if id == "resp_1" && model == "gpt-5")
        );
        assert!(matches!(&chunks[1], StreamChunk::Thinking { delta, .. } if delta == "think"));
        assert!(matches!(&chunks[2], StreamChunk::RedactedThinking { data, .. } if data == "ENC"));
        assert!(matches!(&chunks[3], StreamChunk::Content { delta, .. } if delta == "hello"));
        match &chunks[4] {
            StreamChunk::ToolCall { index: 0, call } => {
                assert_eq!(call.index, 0);
                assert_eq!(call.id.as_deref(), Some("call_1"));
                assert_eq!(call.name.as_deref(), Some("get_weather"));
                assert_eq!(call.arguments.as_deref(), Some("{\"city\":\"Paris\"}"));
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
        // Usage, then a ToolCalls finish (a function_call was seen), in that terminal order.
        match &chunks[5] {
            StreamChunk::Usage(u) => {
                assert_eq!(u.prompt_tokens, 9);
                assert_eq!(u.completion_tokens, 3);
                assert_eq!(u.total_tokens, 12);
                assert_eq!(u.cache_read_tokens, 4);
            }
            other => panic!("expected Usage, got {other:?}"),
        }
        assert!(matches!(
            chunks[6],
            StreamChunk::Finish {
                reason: FinishReason::ToolCalls,
                ..
            }
        ));
    }

    #[test]
    fn collected_response_incomplete_maps_to_length() {
        let resp = json!({
            "id": "resp_2",
            "model": "gpt-5",
            "status": "incomplete",
            "incomplete_details": { "reason": "max_output_tokens" },
            "output": [
                { "type": "message", "role": "assistant",
                  "content": [{ "type": "output_text", "text": "partial" }] }
            ]
        });
        let chunks = openai_responses_to_chunks(resp, "gpt-5");
        assert!(matches!(&chunks[1], StreamChunk::Content { delta, .. } if delta == "partial"));
        // No usage block → no Usage chunk; the finish is Length.
        assert!(matches!(
            chunks.last().unwrap(),
            StreamChunk::Finish {
                reason: FinishReason::Length,
                ..
            }
        ));
    }

    #[test]
    fn collected_response_maps_openrouter_signature_and_cost() {
        // OpenRouter extras on the same wire: a per-item reasoning `signature` and `usage.cost`. Both
        // relay into the canonical stream (signature after the thinking text it signs, cost verbatim).
        let resp = json!({
            "id": "resp_or",
            "model": "anthropic/claude-4.5-sonnet",
            "status": "completed",
            "output": [
                { "type": "reasoning",
                  "content": [{ "type": "reasoning_text", "text": "mull" }],
                  "signature": "SIG", "format": "anthropic-claude-v1" },
                { "type": "message", "role": "assistant",
                  "content": [{ "type": "output_text", "text": "hi" }] }
            ],
            "usage": {
                "input_tokens": 5, "output_tokens": 2, "total_tokens": 7,
                "cost": 0.00042,
                "cost_details": { "upstream_inference_cost": null }
            }
        });
        let chunks = openai_responses_to_chunks(resp, "fallback");
        assert!(matches!(&chunks[1], StreamChunk::Thinking { delta, .. } if delta == "mull"));
        assert!(
            matches!(&chunks[2], StreamChunk::ThinkingSignature { signature, .. } if signature == "SIG")
        );
        assert!(matches!(&chunks[3], StreamChunk::Content { delta, .. } if delta == "hi"));
        assert!(
            matches!(&chunks[4], StreamChunk::Usage(u) if u.cost_usd == Some(0.00042) && u.total_tokens == 7)
        );
    }

    #[test]
    fn sse_event_sequence_maps_to_canonical_chunks() {
        let mut st = ResponsesSseState::new("gpt-5".into());
        let feed =
            |st: &mut ResponsesSseState, v: Value| openai_responses_event_to_canonical(&v, st);

        // response.created → Start.
        let c = feed(
            &mut st,
            json!({
                "type": "response.created",
                "response": { "id": "resp_9", "model": "gpt-5-2025" }
            }),
        );
        assert!(
            matches!(&c[0], StreamChunk::Start { id, model } if id == "resp_9" && model == "gpt-5-2025")
        );

        // output_item.added(function_call) → an opening ToolCall delta (id + name, no args yet).
        let c = feed(
            &mut st,
            json!({
                "type": "response.output_item.added",
                "item": { "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "get_weather" }
            }),
        );
        match &c[0] {
            StreamChunk::ToolCall { call, .. } => {
                assert_eq!(call.index, 0);
                assert_eq!(call.id.as_deref(), Some("call_1"));
                assert_eq!(call.name.as_deref(), Some("get_weather"));
                assert!(call.arguments.is_none());
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }

        // Two argument deltas, keyed by the same item id → the same call index.
        for frag in ["{\"city\":", "\"Paris\"}"] {
            let c = feed(
                &mut st,
                json!({
                    "type": "response.function_call_arguments.delta",
                    "item_id": "fc_1", "delta": frag
                }),
            );
            assert!(matches!(&c[0], StreamChunk::ToolCall { call, .. }
                if call.index == 0 && call.arguments.as_deref() == Some(frag)));
        }

        // Two output_text deltas → Content.
        for frag in ["Hel", "lo"] {
            let c = feed(
                &mut st,
                json!({ "type": "response.output_text.delta", "delta": frag }),
            );
            assert!(matches!(&c[0], StreamChunk::Content { delta, .. } if delta == frag));
        }

        // reasoning_text delta → Thinking.
        let c = feed(
            &mut st,
            json!({ "type": "response.reasoning_text.delta", "delta": "hmm" }),
        );
        assert!(matches!(&c[0], StreamChunk::Thinking { delta, .. } if delta == "hmm"));

        // output_item.done(reasoning) → the per-item signature (OpenRouter; no delta event exists for
        // it) then the encrypted block, in that order — signature first, since it signs the thinking
        // text already streamed.
        let c = feed(
            &mut st,
            json!({
                "type": "response.output_item.done",
                "item": { "type": "reasoning", "signature": "SIG", "encrypted_content": "ENC" }
            }),
        );
        assert!(
            matches!(&c[0], StreamChunk::ThinkingSignature { signature, .. } if signature == "SIG")
        );
        assert!(matches!(&c[1], StreamChunk::RedactedThinking { data, .. } if data == "ENC"));

        // response.completed → Usage then Finish(ToolCalls); the state marks the stream finished.
        assert!(!st.is_finished());
        let c = feed(
            &mut st,
            json!({
                "type": "response.completed",
                "response": {
                    "id": "resp_9", "status": "completed",
                    "usage": { "input_tokens": 5, "output_tokens": 7, "total_tokens": 12 }
                }
            }),
        );
        assert!(matches!(&c[0], StreamChunk::Usage(u) if u.total_tokens == 12));
        assert!(matches!(
            &c[1],
            StreamChunk::Finish {
                reason: FinishReason::ToolCalls,
                ..
            }
        ));
        assert!(st.is_finished());
    }

    #[test]
    fn image_without_detail_sends_the_documented_auto_default() {
        // `detail` is required on the Responses `input_image` part; absent on the canonical part, the
        // documented default goes out instead of an omitted field.
        let mut req = user_req("x");
        req.messages[0].content = vec![ContentPart::ImageUrl {
            url: "data:image/png;base64,AAAA".into(),
            detail: None,
        }];
        let wire = request_to_openai_responses(&req, false, ResponsesFlavor::OpenAi);
        assert_eq!(
            wire["input"][0]["content"][0],
            json!({ "type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "auto" })
        );
    }

    #[test]
    fn assistant_text_uses_the_id_free_input_message_shape_on_every_flavor() {
        let mut req = user_req("go");
        req.messages = vec![
            Message::text(Role::User, "hi"),
            Message::text(Role::Assistant, "hello"),
            Message::text(Role::User, "again"),
        ];
        for flavor in [
            ResponsesFlavor::OpenAi,
            ResponsesFlavor::OpenRouter,
            ResponsesFlavor::Groq,
            ResponsesFlavor::Llmleaf,
        ] {
            let wire = request_to_openai_responses(&req, false, flavor);
            assert_eq!(
                wire["input"][1],
                json!({ "type": "message", "role": "assistant", "content": "hello" }),
                "{flavor:?}"
            );
        }
    }

    #[test]
    fn sub_floor_max_tokens_downgrades_instead_of_being_raised() {
        // OpenAI rejects `max_output_tokens` < 16; the request goes to chat completions with its cap
        // untouched rather than being sent (400) or silently raised.
        let mut req = user_req("ping");
        req.max_tokens = Some(1);
        assert!(needs_chat_completions(&req));
        req.max_tokens = Some(15);
        assert!(needs_chat_completions(&req));
        req.max_tokens = Some(16);
        assert!(!needs_chat_completions(&req));
        req.max_tokens = None;
        assert!(!needs_chat_completions(&req));
    }

    #[test]
    fn stream_options_downgrades_only_for_chat_vocabulary() {
        let with = |v: Value| {
            let mut req = user_req("hi");
            req.extra.insert("stream_options".into(), v);
            needs_chat_completions(&req)
        };
        // Chat's `include_usage` has no Responses meaning → chat completions.
        assert!(with(json!({ "include_usage": true })));
        assert!(with(
            json!({ "include_usage": true, "include_obfuscation": false })
        ));
        // The Responses-native option (and an empty/null object) stays on Responses.
        assert!(!with(json!({ "include_obfuscation": false })));
        assert!(!with(json!({})));
        assert!(!with(Value::Null));
    }

    #[test]
    fn usage_relays_cache_reads_and_writes() {
        let u = responses_usage(&json!({
            "input_tokens": 100, "output_tokens": 5, "total_tokens": 105,
            "input_tokens_details": { "cached_tokens": 60, "cache_write_tokens": 30 },
            "output_tokens_details": { "reasoning_tokens": 2 }
        }));
        assert_eq!(u.prompt_tokens, 100);
        assert_eq!(u.cache_read_tokens, 60);
        assert_eq!(u.cache_creation_tokens, 30);
        // Absent details stay zero.
        let u =
            responses_usage(&json!({ "input_tokens": 1, "output_tokens": 1, "total_tokens": 2 }));
        assert_eq!(u.cache_creation_tokens, 0);
    }

    /// Every tool-call argument string emitted for call `index`, concatenated.
    fn args_for(chunks: &[StreamChunk], index: u32) -> String {
        chunks
            .iter()
            .filter_map(|c| match c {
                StreamChunk::ToolCall { call, .. } if call.index == index => call.arguments.clone(),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn sse_whole_arguments_are_emitted_once_when_no_delta_streams_them() {
        let mut st = ResponsesSseState::new("m".into());
        let mut all = Vec::new();
        let mut feed = |v: Value| all.extend(openai_responses_event_to_canonical(&v, &mut st));
        let call = |id: &str, name: &str, args: &str| json!({ "type": "function_call", "id": id, "call_id": format!("call_{id}"), "name": name, "arguments": args });
        // Call 0: arguments arrive only whole, on `function_call_arguments.done` and again on
        // `output_item.done` — emitted exactly once.
        feed(json!({ "type": "response.output_item.added", "item": call("a", "f", "") }));
        feed(
            json!({ "type": "response.function_call_arguments.done", "item_id": "a", "arguments": "{\"a\":1}" }),
        );
        feed(json!({ "type": "response.output_item.done", "item": call("a", "f", "{\"a\":1}") }));
        // Call 1: streamed as deltas — the whole string on `done` must not repeat them.
        feed(json!({ "type": "response.output_item.added", "item": call("b", "g", "") }));
        feed(
            json!({ "type": "response.function_call_arguments.delta", "item_id": "b", "delta": "{}" }),
        );
        feed(
            json!({ "type": "response.function_call_arguments.done", "item_id": "b", "arguments": "{}" }),
        );
        feed(json!({ "type": "response.output_item.done", "item": call("b", "g", "{}") }));
        // Call 2: reported only once, complete, on `output_item.done` (no `added`).
        feed(json!({ "type": "response.output_item.done", "item": call("c", "h", "{\"c\":3}") }));
        // Call 3: arguments already whole on `output_item.added`.
        feed(json!({ "type": "response.output_item.added", "item": call("d", "k", "{\"d\":4}") }));
        feed(json!({ "type": "response.output_item.done", "item": call("d", "k", "{\"d\":4}") }));
        feed(json!({ "type": "response.completed", "response": { "status": "completed" } }));

        assert_eq!(args_for(&all, 0), "{\"a\":1}");
        assert_eq!(args_for(&all, 1), "{}");
        assert_eq!(args_for(&all, 2), "{\"c\":3}");
        assert_eq!(args_for(&all, 3), "{\"d\":4}");
        // Call 2 opened with its id and name.
        assert!(all.iter().any(|c| matches!(c, StreamChunk::ToolCall { call, .. }
            if call.index == 2 && call.id.as_deref() == Some("call_c") && call.name.as_deref() == Some("h"))));
        assert!(matches!(
            all.last(),
            Some(StreamChunk::Finish {
                reason: FinishReason::ToolCalls,
                ..
            })
        ));
    }

    #[test]
    fn the_canonical_cap_is_the_only_cap_on_the_responses_wire() {
        let mut req = user_req("hi"); // canonical max_tokens = 64
        req.extra.insert("max_tokens".into(), json!(100_000));
        let wire = request_to_openai_responses(&req, false, ResponsesFlavor::OpenAi);
        assert_eq!(wire["max_output_tokens"], 64);
        assert!(wire.get("max_tokens").is_none());
        assert!(wire.get("max_completion_tokens").is_none());

        // The chat-completions downgrade (`max_completion_tokens` is chat-only) sends one cap too.
        req.extra.clear();
        req.extra
            .insert("max_completion_tokens".into(), json!(100_000));
        assert!(needs_chat_completions(&req));
        let chat = crate::openai_wire::request_to_openai(&req, "max_tokens", false);
        assert_eq!(chat["max_tokens"], 64);
        assert!(chat.get("max_completion_tokens").is_none());
    }
}
