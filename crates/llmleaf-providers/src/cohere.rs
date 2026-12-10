//! Cohere Chat API v2 provider.
//!
//! Close to OpenAI in spirit but distinct in detail: endpoint `/v2/chat`, nucleus sampling is `p`
//! (not `top_p`), the assistant reply is `message.content` (a list of typed `text`/`thinking`
//! blocks), finish reasons use Cohere's vocabulary, and usage is the top-level `usage` object
//! (`tokens`, `billed_units`, `cached_tokens`) on the collected response and on the stream's
//! `message-end` delta. Mapped here. Reference: the OpenAPI spec Cohere generates its docs and SDKs
//! from (<https://github.com/cohere-ai/cohere-developer-experience/blob/main/cohere-openapi.yaml>).
//!
//! Cohere v2 is strict where OpenAI is lenient, and three of its rules shape the mappings below:
//!
//!   - An unknown top-level field is HTTP 422 (`unknown field: parameter 'x' is not a valid field`),
//!     so the other dialects' request knobs cannot ride through verbatim the way they do on
//!     OpenAI-wire brands. [`extra_to_cohere`] maps each one that has a Cohere meaning
//!     (`response_format`, Responses `text.format` and `reasoning`, `reasoning_effort: "none"`),
//!     drops the ones whose intent Cohere's wire already meets (`stream_options`, `store: false`,
//!     `n: 1`, …), and forwards everything else, Cohere's own fields included.
//!   - An assistant turn with `tool_calls` may not carry text content (HTTP 400 `messages with
//!     non-empty 'tool_calls' cannot contain content items of type 'text'`). Cohere puts that text in
//!     `tool_plan`, so canonical assistant text beside tool calls maps to `tool_plan`, and a
//!     response's `tool_plan` maps back to assistant text: the pair round-trips.
//!   - User images are `image_url` content blocks (a web URL or a base64 data URI).

use async_trait::async_trait;
use futures::stream;
use llmleaf_model::{
    ChatRequest, ContentPart, Embedding, EmbeddingRequest, EmbeddingResponse, FinishReason,
    Message, Modality, ModelError, ModelInfo, RerankDocument, RerankRequest, RerankResponse,
    RerankResult, ResponseStream, Role, StreamChunk, Thinking, ToolCallDelta, ToolChoice, ToolDef,
    Usage,
};
use llmleaf_provider::{refuse_previous_response, Provider, ProviderCx};
use serde_json::{json, Map, Value};

use std::sync::Arc;

use crate::http::{json_sse_to_stream, post_json, send_checked};
use crate::transport::{HttpRequest, HttpTransport, Transports};

const DEFAULT_ENDPOINT: &str = "https://api.cohere.com";

pub struct CohereProvider {
    http: Arc<dyn HttpTransport>,
}

impl CohereProvider {
    pub fn new(transports: &Transports) -> Self {
        CohereProvider {
            http: transports.http.clone(),
        }
    }
}

#[async_trait]
impl Provider for CohereProvider {
    fn name(&self) -> &str {
        "cohere"
    }

    /// Enumerate Cohere's catalog via `GET /v1/models` (Bearer auth; this path serves both API
    /// versions even though chat/embed use `/v2`). Paginated via `next_page_token`. Cohere's id field is
    /// literally `name`; modality comes from `endpoints[]`; `context_length` maps; there is no pricing.
    async fn models(&self, cx: &ProviderCx) -> Result<Vec<ModelInfo>, ModelError> {
        let endpoint = cx
            .endpoint
            .as_deref()
            .unwrap_or(DEFAULT_ENDPOINT)
            .trim_end_matches('/');
        let mut out: Vec<ModelInfo> = Vec::new();
        let mut page_token: Option<String> = None;
        for _ in 0..100 {
            let mut url = format!("{endpoint}/v1/models?page_size=1000");
            if let Some(tok) = &page_token {
                url.push_str(&format!("&page_token={tok}"));
            }
            let mut req = HttpRequest::get(&url).header("Accept", "application/json");
            if let Some(cred) = &cx.credential {
                req = req.bearer(cred);
            }
            let value = post_json(&*self.http, req).await?;
            if let Some(items) = value.get("models").and_then(Value::as_array) {
                out.extend(items.iter().filter_map(cohere_model_to_info));
            }
            match value.get("next_page_token").and_then(Value::as_str) {
                Some(tok) if !tok.is_empty() => page_token = Some(tok.to_string()),
                _ => break,
            }
        }
        Ok(out)
    }

    async fn chat(&self, req: ChatRequest, cx: &ProviderCx) -> Result<ResponseStream, ModelError> {
        refuse_previous_response(self.name(), &req)?;
        if req.extra.contains_key("context_management")
            || req.extra.contains_key("compaction")
            || req.has_compaction()
        {
            return Err(ModelError::Unsupported(
                "native API compaction is not supported by this endpoint".into(),
            ));
        }
        if req.has_input_audio() {
            return Err(ModelError::Unsupported(
                "provider 'cohere' does not support audio input in chat".into(),
            ));
        }
        let endpoint = cx
            .endpoint
            .as_deref()
            .unwrap_or(DEFAULT_ENDPOINT)
            .trim_end_matches('/');
        let url = format!("{endpoint}/v2/chat");
        let use_stream = cx.use_upstream_streaming(req.stream, true);
        let mut body = request_to_cohere(&req);
        body["stream"] = json!(use_stream);

        let accept = if use_stream {
            "text/event-stream"
        } else {
            "application/json"
        };
        let mut http_req = HttpRequest::post(&url).header("Accept", accept).json(body);
        if let Some(cred) = &cx.credential {
            http_req = http_req.bearer(cred);
        }

        if use_stream {
            let resp = send_checked(&*self.http, http_req).await?;
            Ok(cohere_sse_to_stream(resp.body, req.model.clone()))
        } else {
            let value = post_json(&*self.http, http_req).await?;
            Ok(Box::pin(stream::iter(
                cohere_to_chunks(value, &req.model).into_iter().map(Ok),
            )))
        }
    }

    async fn embed(
        &self,
        req: EmbeddingRequest,
        cx: &ProviderCx,
    ) -> Result<EmbeddingResponse, ModelError> {
        let endpoint = cx
            .endpoint
            .as_deref()
            .unwrap_or(DEFAULT_ENDPOINT)
            .trim_end_matches('/');
        let url = format!("{endpoint}/v2/embed");
        // `input_type` is mandatory for Cohere v3+ embed models, hence the default. An operator can
        // set it per instance (`search_query` for queries, `classification`, `clustering`, …), and a
        // request's own `input_type` wins over both.
        let input_type = cx.setting_str("input_type").unwrap_or("search_document");
        let body = embedding_request_to_cohere(&req, input_type);

        let mut http_req = HttpRequest::post(&url)
            .header("Accept", "application/json")
            .json(body);
        if let Some(cred) = &cx.credential {
            http_req = http_req.bearer(cred);
        }

        let value = post_json(&*self.http, http_req).await?;
        Ok(cohere_to_embeddings(value, &req.model))
    }

    /// Rerank via Cohere's `POST /v2/rerank` (Bearer auth). Cohere v2 returns only `index` +
    /// `relevance_score` per result (no document echo, no `return_documents` knob) and bills in
    /// *search units* under `meta.billed_units.search_units`.
    async fn rerank(
        &self,
        req: RerankRequest,
        cx: &ProviderCx,
    ) -> Result<RerankResponse, ModelError> {
        let endpoint = cx
            .endpoint
            .as_deref()
            .unwrap_or(DEFAULT_ENDPOINT)
            .trim_end_matches('/');
        let url = format!("{endpoint}/v2/rerank");
        let body = rerank_request_to_cohere(&req);

        let mut http_req = HttpRequest::post(&url)
            .header("Accept", "application/json")
            .json(body);
        if let Some(cred) = &cx.credential {
            http_req = http_req.bearer(cred);
        }

        let value = post_json(&*self.http, http_req).await?;
        Ok(cohere_to_rerank(value, &req.model))
    }
}

/// Canonical rerank request → Cohere `/v2/rerank` JSON. Cohere v2 takes string documents, so each
/// canonical document is rendered to text: a plain string as-is, a structured document by its `text`
/// field (Cohere v2 has no multimodal document input — its compact JSON is the honest fallback rather
/// than dropping it). `return_documents` is not a v2 field and is omitted; other knobs
/// (`max_tokens_per_doc`) ride through `extra`.
fn rerank_request_to_cohere(req: &RerankRequest) -> Value {
    let documents: Vec<Value> = req
        .documents
        .iter()
        .map(|d| match d.as_text() {
            Some(s) => json!(s),
            None => match d {
                RerankDocument::Rich(obj) => json!(Value::Object(obj.clone()).to_string()),
                RerankDocument::Text(s) => json!(s),
            },
        })
        .collect();

    let mut obj = Map::new();
    obj.insert("model".into(), json!(req.model));
    obj.insert("query".into(), json!(req.query));
    obj.insert("documents".into(), Value::Array(documents));
    if let Some(n) = req.top_n {
        obj.insert("top_n".into(), json!(n));
    }
    for (k, v) in &req.extra {
        obj.entry(k.clone()).or_insert_with(|| v.clone());
    }
    Value::Object(obj)
}

fn cohere_to_rerank(value: Value, model: &str) -> RerankResponse {
    let results = value
        .get("results")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .enumerate()
                .map(|(i, item)| {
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
                    RerankResult {
                        index,
                        relevance_score,
                        // Cohere v2 rerank never echoes documents back.
                        document: None,
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    // Cohere bills rerank in *search units* under `meta.billed_units.search_units` — relayed as the
    // billed total (the core relays, never computes — principle 5). There are no token counts.
    let search_units = value
        .get("meta")
        .and_then(|m| m.get("billed_units"))
        .and_then(|b| b.get("search_units"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let usage = Usage {
        prompt_tokens: search_units,
        completion_tokens: 0,
        total_tokens: search_units,
        cost_usd: None,
        cache_read_tokens: 0,
        cache_creation_tokens: 0,
    };

    RerankResponse {
        model: model.to_string(),
        results,
        usage,
    }
}

/// Canonical embedding request → Cohere `/v2/embed` JSON. `dimensions` is Cohere's
/// `output_dimension` (embed-v4 and later). `input_type` is required: a caller's own (Cohere's
/// vocabulary, e.g. `search_query` for a query) wins over the instance default. OpenAI's `user` tag
/// has no Cohere field, and Cohere answers 422 for unknown ones, so it is not forwarded.
fn embedding_request_to_cohere(req: &EmbeddingRequest, default_input_type: &str) -> Value {
    let mut obj = Map::new();
    obj.insert("model".into(), json!(req.model));
    obj.insert("texts".into(), json!(req.input));
    // The canonical vector is `f32`; ask for the float wire encoding explicitly (v2 can return several).
    obj.insert("embedding_types".into(), json!(["float"]));
    if let Some(d) = req.dimensions {
        obj.insert("output_dimension".into(), json!(d));
    }
    for (k, v) in &req.extra {
        if k != "user" {
            obj.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    obj.entry("input_type")
        .or_insert_with(|| json!(default_input_type));
    Value::Object(obj)
}

/// Map one `GET /v1/models` entry to canonical [`ModelInfo`]. `None` (skipped) when it has no `name`
/// (Cohere's id field IS `name`). No separate display name exists, so [`ModelInfo::name`] stays `None`.
fn cohere_model_to_info(m: &Value) -> Option<ModelInfo> {
    let id = m.get("name").and_then(Value::as_str)?;
    let mut info = ModelInfo::new(id);
    // Modality from `endpoints[]`: chat/generate → Llm (wins), embed → Embedding, rerank → Rerank;
    // classify/summarize/rate have no canonical modality → None.
    let endpoints: Vec<&str> = m
        .get("endpoints")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    info.modality = if endpoints.contains(&"chat") || endpoints.contains(&"generate") {
        Some(Modality::Llm)
    } else if endpoints.contains(&"embed") {
        Some(Modality::Embedding)
    } else if endpoints.contains(&"rerank") {
        Some(Modality::Rerank)
    } else {
        None
    };
    info.max_context = m
        .get("context_length")
        .and_then(Value::as_u64)
        .map(|n| n.min(u32::MAX as u64) as u32);
    // No output cap (do NOT use sampling_defaults.max_tokens_per_doc — a RAG doc-truncation default,
    // not a generation cap), no thinking budget, no pricing — all None, enhanced downstream.
    for key in [
        "endpoints",
        "default_endpoints",
        "finetuned",
        "is_deprecated",
        "tokenizer_url",
        "features",
        "sampling_defaults",
    ] {
        if let Some(v) = m.get(key) {
            if !v.is_null() {
                info.extra.insert(key.to_string(), v.clone());
            }
        }
    }
    Some(info)
}

fn cohere_to_embeddings(value: Value, model: &str) -> EmbeddingResponse {
    // v2 nests the requested encodings under `embeddings`; we asked for `float`, so read that list.
    let embeddings = value
        .get("embeddings")
        .and_then(|e| e.get("float"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .enumerate()
                .map(|(i, item)| {
                    let vector = item
                        .as_array()
                        .map(|vs| {
                            vs.iter()
                                .filter_map(Value::as_f64)
                                .map(|f| f as f32)
                                .collect()
                        })
                        .unwrap_or_default();
                    Embedding {
                        index: i as u32,
                        vector,
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    // Cohere reports billed input tokens under `meta.billed_units`; there are no completion tokens
    // for embeddings, so total mirrors the prompt count (the core relays, never computes — principle 5).
    let prompt_tokens = value
        .get("meta")
        .and_then(|m| m.get("billed_units"))
        .and_then(|b| b.get("input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let usage = Usage {
        prompt_tokens,
        completion_tokens: 0,
        total_tokens: prompt_tokens,
        cost_usd: None,
        cache_read_tokens: 0,
        cache_creation_tokens: 0,
    };

    EmbeddingResponse {
        model: model.to_string(),
        embeddings,
        usage,
    }
}

fn request_to_cohere(req: &ChatRequest) -> Value {
    let mut obj = Map::new();
    obj.insert("model".into(), json!(req.model));
    obj.insert(
        "messages".into(),
        Value::Array(req.messages.iter().map(message_to_cohere).collect()),
    );
    if let Some(v) = req.max_tokens {
        obj.insert("max_tokens".into(), json!(v));
    }
    if let Some(v) = req.temperature {
        obj.insert("temperature".into(), json!(v));
    }
    if let Some(v) = req.top_p {
        obj.insert("p".into(), json!(v)); // Cohere names nucleus sampling `p`.
    }
    if !req.stop.is_empty() {
        obj.insert("stop_sequences".into(), json!(req.stop));
    }
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req.tools.iter().map(tool_to_cohere).collect();
        obj.insert("tools".into(), Value::Array(tools));
    }
    if let Some(choice) = req.tool_choice.as_ref().and_then(tool_choice_to_cohere) {
        obj.insert("tool_choice".into(), choice);
    }
    if let Some(t) = req.thinking {
        obj.insert("thinking".into(), thinking_to_cohere(Some(t)));
    }
    extra_to_cohere(&req.extra, &mut obj);
    Value::Object(obj)
}

/// Cohere's `thinking` object for a canonical effort: a token budget, or `disabled` for `None`
/// (the "no reasoning" effort other dialects spell `none`).
fn thinking_to_cohere(t: Option<Thinking>) -> Value {
    match t {
        Some(t) => json!({ "type": "enabled", "token_budget": crate::thinking::budget_tokens(t) }),
        None => json!({ "type": "disabled" }),
    }
}

/// An OpenAI-style effort word → `Some(level)` (`None` inside meaning "reasoning off"), or `None`
/// for a word outside the vocabulary. The same words the chat and Responses surfaces accept.
fn effort_word(word: &str) -> Option<Option<Thinking>> {
    Some(match word {
        "none" => None,
        "minimal" | "low" => Some(Thinking::Low),
        "medium" | "med" => Some(Thinking::Med),
        "high" => Some(Thinking::High),
        "xhigh" | "highx" => Some(Thinking::Highx),
        "max" => Some(Thinking::Max),
        _ => return None,
    })
}

/// Map the consumer's unmodeled fields onto Cohere's wire. Cohere v2 answers HTTP 422 for any
/// top-level field it does not define (`unknown field: parameter 'x' is not a valid field`), so
/// forwarding another dialect's knobs verbatim fails the whole request. Each arm below is a
/// documented dialect mapping (principle 7). Anything not named here, Cohere's own fields
/// (`documents`, `citation_options`, `safety_mode`, `k`, `seed`, `strict_tools`, `priority`, …)
/// as well as asks Cohere cannot serve, is forwarded as sent, so Cohere either honors it or says
/// why not. A canonical field already on the wire wins over an `extra` of the same name.
fn extra_to_cohere(extra: &Map<String, Value>, obj: &mut Map<String, Value>) {
    for (k, v) in extra {
        match k.as_str() {
            // Already met by Cohere's wire: usage always arrives on `message-end`, nothing is
            // stored server-side, and one candidate is the only mode.
            "stream_options" => {}
            "store" if v == &Value::Bool(false) => {}
            "n" if v.as_u64() == Some(1) => {}
            // Caller tags and cache-routing hints. Cohere has no such fields and they never change
            // the output.
            "user"
            | "safety_identifier"
            | "metadata"
            | "prompt_cache_key"
            | "prompt_cache_retention" => {}
            // Cohere has no switch for parallel calls; it may emit several per turn either way, and
            // every dialect already carries a turn's calls as a list.
            "parallel_tool_calls" => {}
            // Codex asks for encrypted reasoning to replay later. Cohere returns none, so the
            // response honestly carries none.
            "include" if is_encrypted_reasoning_only(v) => {}
            "response_format" => {
                obj.entry("response_format")
                    .or_insert_with(|| response_format_to_cohere(v));
            }
            // Responses `text`: `format` is structured output; `verbosity` has no Cohere counterpart.
            "text" => {
                if let Some(format) = v.get("format").and_then(text_format_to_cohere) {
                    obj.entry("response_format").or_insert(format);
                }
            }
            // Responses `reasoning` (left in `extra` when it carries a `summary`) and an off-ladder
            // `reasoning_effort` such as `none`. The effort becomes Cohere's `thinking`; a summary
            // request needs nothing, since Cohere returns the full thinking text.
            "reasoning" | "reasoning_effort" => {
                let word = if k == "reasoning" {
                    v.get("effort").and_then(Value::as_str)
                } else {
                    v.as_str()
                };
                match word.and_then(effort_word) {
                    Some(level) => {
                        obj.entry("thinking")
                            .or_insert_with(|| thinking_to_cohere(level));
                    }
                    // A summary-only `reasoning` object asks for nothing Cohere lacks.
                    None if k == "reasoning" && word.is_none() => {}
                    None => {
                        obj.entry(k.clone()).or_insert_with(|| v.clone());
                    }
                }
            }
            _ => {
                obj.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
    }
}

/// Whether an `include` list asks only for `reasoning.encrypted_content` (what Codex sends).
fn is_encrypted_reasoning_only(v: &Value) -> bool {
    v.as_array().is_some_and(|items| {
        items
            .iter()
            .all(|i| i.as_str() == Some("reasoning.encrypted_content"))
    })
}

/// Chat-completions `response_format` → Cohere's. Cohere spells JSON-schema output as
/// `{"type": "json_object", "json_schema": <schema>}`; OpenAI's `json_schema` type is not in its
/// enum. `text` and `json_object` (with or without Cohere's own `json_schema`) pass through.
fn response_format_to_cohere(v: &Value) -> Value {
    if v.get("type").and_then(Value::as_str) != Some("json_schema") {
        return v.clone();
    }
    match v.pointer("/json_schema/schema") {
        Some(schema) => json!({ "type": "json_object", "json_schema": schema }),
        None => json!({ "type": "json_object" }),
    }
}

/// Responses `text.format` (flat: `{"type": "json_schema", "name", "schema", "strict"}`) → Cohere's
/// `response_format`. `None` for plain text, which is Cohere's default.
fn text_format_to_cohere(format: &Value) -> Option<Value> {
    match format.get("type").and_then(Value::as_str)? {
        "json_schema" => Some(match format.get("schema") {
            Some(schema) => json!({ "type": "json_object", "json_schema": schema }),
            None => json!({ "type": "json_object" }),
        }),
        "json_object" => Some(json!({ "type": "json_object" })),
        _ => None,
    }
}

/// One canonical tool → Cohere's `{type: "function", function: {…}}`. Cohere requires
/// `parameters`; a tool declared without any (legal in OpenAI) takes the empty object schema, which
/// means the same thing. An absent description stays absent rather than going out as `null`.
fn tool_to_cohere(t: &ToolDef) -> Value {
    let mut function = Map::new();
    function.insert("name".into(), json!(t.name));
    if let Some(desc) = &t.description {
        function.insert("description".into(), json!(desc));
    }
    let parameters = if t.parameters.is_null() {
        json!({ "type": "object", "properties": {} })
    } else {
        t.parameters.clone()
    };
    function.insert("parameters".into(), parameters);
    json!({ "type": "function", "function": Value::Object(function) })
}

fn message_to_cohere(msg: &Message) -> Value {
    let role = match msg.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let mut obj = Map::new();
    obj.insert("role".into(), json!(role));

    if msg.role == Role::Tool {
        obj.insert(
            "tool_call_id".into(),
            json!(msg.tool_call_id.clone().unwrap_or_default()),
        );
        // Cohere v2 tool results are a list of `document` content blocks, not a bare string.
        obj.insert(
            "content".into(),
            json!([{ "type": "document", "document": { "data": msg.text_content() } }]),
        );
        return Value::Object(obj);
    }

    let text = msg.text_content();
    if !msg.tool_calls.is_empty() {
        // Cohere rejects text content beside tool calls (HTTP 400 "messages with non-empty
        // 'tool_calls' cannot contain content items of type 'text'") and carries that text as the
        // turn's `tool_plan`, the field its own responses return it in.
        if !text.is_empty() {
            obj.insert("tool_plan".into(), json!(text));
        }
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
        return Value::Object(obj);
    }

    let has_image = msg
        .content
        .iter()
        .any(|p| matches!(p, ContentPart::ImageUrl { .. }));
    if msg.role == Role::User && has_image {
        // Images ride as `image_url` blocks (web URL or base64 data URI), in order with the text.
        obj.insert("content".into(), user_blocks(msg));
    } else if !text.is_empty() {
        // Cohere accepts a plain string for content; use it for the common text-only case.
        obj.insert("content".into(), json!(text));
    }
    Value::Object(obj)
}

/// A user turn's text and images as Cohere content blocks, in their original order.
fn user_blocks(msg: &Message) -> Value {
    let blocks: Vec<Value> = msg
        .content
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text { text } => Some(json!({ "type": "text", "text": text })),
            ContentPart::ImageUrl { url, detail } => {
                let mut image_url = Map::new();
                image_url.insert("url".into(), json!(url));
                if let Some(detail) = detail {
                    image_url.insert("detail".into(), json!(detail));
                }
                Some(json!({ "type": "image_url", "image_url": Value::Object(image_url) }))
            }
            // Audio is refused before mapping; reasoning and compaction parts never sit on a
            // user turn.
            _ => None,
        })
        .collect();
    Value::Array(blocks)
}

/// Cohere v2 supports `tool_choice: REQUIRED | NONE`. Auto is the default (omit); a forced named tool
/// is not expressible, so it falls back to REQUIRED.
fn tool_choice_to_cohere(tc: &ToolChoice) -> Option<Value> {
    match tc {
        ToolChoice::Required | ToolChoice::Named(_) => Some(json!("REQUIRED")),
        ToolChoice::None => Some(json!("NONE")),
        ToolChoice::Auto => None,
    }
}

fn cohere_to_chunks(value: Value, fallback_model: &str) -> Vec<StreamChunk> {
    let id = value
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mut chunks = vec![StreamChunk::Start {
        id,
        model: fallback_model.to_string(),
    }];

    let message = value.get("message");

    // Content blocks in order: `thinking` (reasoning models) becomes canonical thinking, `text` the
    // answer.
    if let Some(blocks) = message
        .and_then(|m| m.get("content"))
        .and_then(Value::as_array)
    {
        for block in blocks {
            push_content_block(block, &mut chunks);
        }
    }
    // A tool-call turn's text is its `tool_plan` (Cohere allows no text content beside tool calls);
    // it is the assistant's text for that turn, so it maps to content, and back to `tool_plan` on
    // replay ([`message_to_cohere`]).
    if let Some(plan) = message
        .and_then(|m| m.get("tool_plan"))
        .and_then(Value::as_str)
        .filter(|plan| !plan.is_empty())
    {
        chunks.push(StreamChunk::Content {
            index: 0,
            delta: plan.to_string(),
        });
    }

    if let Some(tool_calls) = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
    {
        for (i, tc) in tool_calls.iter().enumerate() {
            let func = tc.get("function");
            chunks.push(StreamChunk::ToolCall {
                index: 0,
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

    let reason = value
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(map_finish_reason)
        .unwrap_or(FinishReason::Stop);
    chunks.push(StreamChunk::Finish { index: 0, reason });

    // v2 reports usage in the top-level `usage` object. `meta` is the older home of the same
    // counters and stays a fallback.
    if let Some(usage) = value
        .get("usage")
        .or_else(|| value.get("meta"))
        .and_then(cohere_usage)
    {
        chunks.push(StreamChunk::Usage(usage));
    }

    chunks
}

#[derive(Default)]
struct CohereStreamState {
    model: String,
}

fn cohere_sse_to_stream(
    body: crate::transport::BytesStream,
    fallback_model: String,
) -> ResponseStream {
    json_sse_to_stream(
        body,
        CohereStreamState {
            model: fallback_model,
        },
        cohere_event_to_chunks,
    )
}

fn cohere_event_to_chunks(
    event: &Value,
    state: &mut CohereStreamState,
) -> Result<Vec<StreamChunk>, ModelError> {
    let mut chunks = Vec::new();
    match event.get("type").and_then(Value::as_str) {
        Some("message-start") => {
            chunks.push(StreamChunk::Start {
                id: event
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                model: state.model.clone(),
            });
        }
        // `content-start` opens a block and may already carry its first fragment.
        Some("content-start" | "content-delta") => {
            if let Some(content) = event
                .get("delta")
                .and_then(|delta| delta.get("message"))
                .and_then(|message| message.get("content"))
            {
                push_content_block(content, &mut chunks);
            }
        }
        // The text of a tool-call turn (see [`cohere_to_chunks`]).
        Some("tool-plan-delta") => {
            if let Some(plan) = event
                .get("delta")
                .and_then(|delta| delta.get("message"))
                .and_then(|message| message.get("tool_plan"))
                .and_then(Value::as_str)
                .filter(|plan| !plan.is_empty())
            {
                chunks.push(StreamChunk::Content {
                    index: 0,
                    delta: plan.to_string(),
                });
            }
        }
        Some("tool-call-start") => {
            let index = event.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
            let call = event
                .get("delta")
                .and_then(|delta| delta.get("message"))
                .and_then(|message| message.get("tool_calls"))
                .unwrap_or(&Value::Null);
            chunks.push(StreamChunk::ToolCall {
                index: 0,
                call: ToolCallDelta {
                    index,
                    id: call.get("id").and_then(Value::as_str).map(str::to_owned),
                    name: call
                        .get("function")
                        .and_then(|function| function.get("name"))
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    arguments: call
                        .get("function")
                        .and_then(|function| function.get("arguments"))
                        .and_then(Value::as_str)
                        .filter(|arguments| !arguments.is_empty())
                        .map(str::to_owned),
                },
            });
        }
        Some("tool-call-delta") => {
            let index = event.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
            if let Some(arguments) = event
                .get("delta")
                .and_then(|delta| delta.get("message"))
                .and_then(|message| message.get("tool_calls"))
                .and_then(|call| call.get("function"))
                .and_then(|function| function.get("arguments"))
                .and_then(Value::as_str)
            {
                chunks.push(StreamChunk::ToolCall {
                    index: 0,
                    call: ToolCallDelta {
                        index,
                        id: None,
                        name: None,
                        arguments: Some(arguments.to_string()),
                    },
                });
            }
        }
        Some("message-end") => {
            let delta = event.get("delta").unwrap_or(&Value::Null);
            let reason = delta
                .get("finish_reason")
                .and_then(Value::as_str)
                .map(map_finish_reason)
                .unwrap_or(FinishReason::Stop);
            chunks.push(StreamChunk::Finish { index: 0, reason });
            if let Some(usage) = delta.get("usage").and_then(cohere_usage) {
                chunks.push(StreamChunk::Usage(usage));
            }
        }
        Some("error") => {
            let message = event
                .get("message")
                .or_else(|| event.get("error").and_then(|error| error.get("message")))
                .and_then(Value::as_str)
                .unwrap_or("Cohere stream error")
                .to_string();
            return Err(ModelError::Upstream {
                status: 500,
                message,
            });
        }
        // Block boundaries, citations, and future additive events carry no canonical data.
        _ => {}
    }
    Ok(chunks)
}

/// One content block (or block fragment): `thinking` text → canonical thinking, `text` → content.
/// Shared by the collected response and the stream, whose deltas carry the same two fields.
fn push_content_block(block: &Value, chunks: &mut Vec<StreamChunk>) {
    if let Some(thinking) = block
        .get("thinking")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
    {
        chunks.push(StreamChunk::Thinking {
            index: 0,
            delta: thinking.to_string(),
        });
    }
    if let Some(text) = block
        .get("text")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
    {
        chunks.push(StreamChunk::Content {
            index: 0,
            delta: text.to_string(),
        });
    }
}

/// Cohere's `usage` object → canonical usage. `tokens` holds the true counts and is relayed
/// (`billed_units` is the fallback); `cached_tokens`, the prompt tokens served from Cohere's cache, is
/// the cache-read counter. `None` when neither count object is present.
fn cohere_usage(usage: &Value) -> Option<Usage> {
    let tokens = usage.get("tokens").or_else(|| usage.get("billed_units"))?;
    let prompt = cohere_token_count(tokens.get("input_tokens"));
    let completion = cohere_token_count(tokens.get("output_tokens"));
    Some(Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: prompt + completion,
        cost_usd: None,
        cache_read_tokens: cohere_token_count(usage.get("cached_tokens")),
        cache_creation_tokens: 0,
    })
}

fn cohere_token_count(value: Option<&Value>) -> u64 {
    value
        .and_then(Value::as_u64)
        .or_else(|| value.and_then(Value::as_f64).map(|tokens| tokens as u64))
        .unwrap_or(0)
}

fn map_finish_reason(reason: &str) -> FinishReason {
    // Cohere v2 vocabulary: COMPLETE | STOP_SEQUENCE | MAX_TOKENS | TOOL_CALL | ERROR | TIMEOUT.
    // There is no dedicated content-filter reason.
    match reason {
        "MAX_TOKENS" => FinishReason::Length,
        "TOOL_CALL" => FinishReason::ToolCalls,
        "ERROR" | "TIMEOUT" => FinishReason::Error,
        // "COMPLETE", "STOP_SEQUENCE".
        _ => FinishReason::Stop,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_top_p_to_p() {
        let req = ChatRequest {
            model: "command-r-plus".into(),
            messages: vec![Message::text(Role::User, "hi")],
            max_tokens: None,
            temperature: None,
            top_p: Some(0.9),
            stop: vec![],
            stream: false,
            tools: vec![],
            tool_choice: None,
            thinking: None,
            previous_response: None,
            extra: Default::default(),
        };
        let wire = request_to_cohere(&req);
        // top_p maps to `p`; compare with tolerance (f32 → JSON f64 isn't bit-exact).
        assert!((wire["p"].as_f64().unwrap() - 0.9).abs() < 1e-6);
        assert_eq!(wire["messages"][0]["content"], "hi");
        assert!(wire.get("thinking").is_none());
    }

    #[test]
    fn thinking_sets_token_budget() {
        let req = ChatRequest {
            model: "command-a-reasoning".into(),
            messages: vec![Message::text(Role::User, "hi")],
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: vec![],
            stream: false,
            tools: vec![],
            tool_choice: None,
            thinking: Some(llmleaf_model::Thinking::Low),
            previous_response: None,
            extra: Default::default(),
        };
        let wire = request_to_cohere(&req);
        assert_eq!(wire["thinking"]["type"], "enabled");
        assert_eq!(wire["thinking"]["token_budget"], 1024);
    }

    #[test]
    fn parses_content_blocks_and_usage() {
        let resp = json!({
            "id": "c1",
            "message": { "role": "assistant", "content": [{ "type": "text", "text": "hello" }] },
            "finish_reason": "COMPLETE",
            "meta": { "tokens": { "input_tokens": 7, "output_tokens": 2 } }
        });
        let chunks = cohere_to_chunks(resp, "command-r-plus");
        assert!(matches!(&chunks[1], StreamChunk::Content { delta, .. } if delta == "hello"));
        assert!(matches!(
            chunks[2],
            StreamChunk::Finish {
                reason: FinishReason::Stop,
                ..
            }
        ));
        assert!(matches!(chunks[3], StreamChunk::Usage(u) if u.total_tokens == 9));
    }

    #[test]
    fn stream_events_emit_incremental_tool_arguments() {
        let mut state = CohereStreamState {
            model: "command-r-plus".into(),
        };
        let events = [
            json!({ "type": "message-start", "id": "c1" }),
            json!({
                "type": "tool-call-start",
                "index": 0,
                "delta": { "message": { "tool_calls": {
                    "id": "call_1", "type": "function",
                    "function": { "name": "weather", "arguments": "" }
                } } }
            }),
            json!({
                "type": "tool-call-delta",
                "index": 0,
                "delta": { "message": { "tool_calls": { "function": { "arguments": "{\"city\":" } } } }
            }),
            json!({
                "type": "tool-call-delta",
                "index": 0,
                "delta": { "message": { "tool_calls": { "function": { "arguments": "\"Paris\"}" } } } }
            }),
            json!({
                "type": "message-end",
                "delta": {
                    "finish_reason": "TOOL_CALL",
                    "usage": { "tokens": { "input_tokens": 9.0, "output_tokens": 4.0 } }
                }
            }),
        ];
        let chunks: Vec<_> = events
            .iter()
            .flat_map(|event| cohere_event_to_chunks(event, &mut state).unwrap())
            .collect();
        let response = llmleaf_model::collect_chunks(chunks);
        assert_eq!(response.id, "c1");
        assert_eq!(response.choices[0].tool_calls[0].id, "call_1");
        assert_eq!(
            response.choices[0].tool_calls[0].arguments,
            "{\"city\":\"Paris\"}"
        );
        assert_eq!(
            response.choices[0].finish_reason,
            Some(FinishReason::ToolCalls)
        );
        assert_eq!(response.usage.total_tokens, 13);
    }

    #[test]
    fn builds_embed_request_with_default_input_type() {
        let req = EmbeddingRequest {
            model: "embed-v4.0".into(),
            input: vec!["hello".into(), "world".into()],
            dimensions: None,
            encoding_format: None,
            extra: Default::default(),
        };
        let wire = embedding_request_to_cohere(&req, "search_document");
        assert_eq!(wire["model"], "embed-v4.0");
        assert_eq!(wire["texts"][0], "hello");
        assert_eq!(wire["texts"][1], "world");
        assert_eq!(wire["input_type"], "search_document");
        assert_eq!(wire["embedding_types"][0], "float");
    }

    #[test]
    fn parses_float_embeddings_and_billed_tokens() {
        let resp = json!({
            "embeddings": { "float": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]] },
            "meta": { "billed_units": { "input_tokens": 11 } }
        });
        let out = cohere_to_embeddings(resp, "embed-v4.0");
        assert_eq!(out.embeddings[0].index, 0);
        assert_eq!(out.embeddings[1].index, 1);
        assert_eq!(out.embeddings[0].vector.len(), 3);
        assert!((out.embeddings[1].vector[0] - 0.4).abs() < 1e-6);
        // Embeddings have no completion tokens; total mirrors the billed input count.
        assert_eq!(out.usage.prompt_tokens, 11);
        assert_eq!(out.usage.completion_tokens, 0);
        assert_eq!(out.usage.total_tokens, 11);
    }

    #[test]
    fn builds_rerank_request_with_string_documents() {
        let req = RerankRequest {
            model: "rerank-v3.5".into(),
            query: "capital of france".into(),
            documents: vec![
                RerankDocument::Text("paris".into()),
                RerankDocument::Text("berlin".into()),
            ],
            top_n: Some(1),
            return_documents: Some(true),
            extra: Default::default(),
        };
        let wire = rerank_request_to_cohere(&req);
        assert_eq!(wire["model"], "rerank-v3.5");
        assert_eq!(wire["query"], "capital of france");
        assert_eq!(wire["documents"][0], "paris");
        assert_eq!(wire["top_n"], 1);
        // `return_documents` is not a Cohere v2 field — it must not leak onto the wire.
        assert!(wire.get("return_documents").is_none());
    }

    #[test]
    fn parses_rerank_results_and_search_units() {
        let resp = json!({
            "id": "r1",
            "results": [
                { "index": 1, "relevance_score": 0.98 },
                { "index": 0, "relevance_score": 0.11 },
            ],
            "meta": { "billed_units": { "search_units": 1 } }
        });
        let out = cohere_to_rerank(resp, "rerank-v3.5");
        assert_eq!(out.results.len(), 2);
        assert_eq!(out.results[0].index, 1);
        assert!((out.results[0].relevance_score - 0.98).abs() < 1e-6);
        assert!(out.results[0].document.is_none());
        // Search units are relayed into the billed total (no token counts for rerank).
        assert_eq!(out.usage.total_tokens, 1);
    }

    fn chat_req(messages: Vec<Message>) -> ChatRequest {
        ChatRequest {
            model: "command-a-03-2025".into(),
            messages,
            max_tokens: None,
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
    fn assistant_text_beside_tool_calls_becomes_tool_plan() {
        // Cohere 400s on "messages with non-empty 'tool_calls' cannot contain content items of type
        // 'text'"; the text is the turn's `tool_plan`.
        let mut assistant = Message::text(Role::Assistant, "Let me check the weather.");
        assistant.tool_calls = vec![llmleaf_model::ToolCall {
            id: "call_1".into(),
            name: "get_weather".into(),
            arguments: "{\"city\":\"Tokyo\"}".into(),
        }];
        let wire = request_to_cohere(&chat_req(vec![
            Message::text(Role::User, "weather?"),
            assistant,
        ]));
        let msg = &wire["messages"][1];
        assert_eq!(msg["tool_plan"], "Let me check the weather.");
        assert!(msg.get("content").is_none());
        assert_eq!(
            msg["tool_calls"][0],
            json!({ "id": "call_1", "type": "function",
                    "function": { "name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}" } })
        );
    }

    #[test]
    fn user_images_become_image_url_blocks() {
        let user = Message {
            role: Role::User,
            content: vec![
                ContentPart::Text {
                    text: "what is this?".into(),
                },
                ContentPart::ImageUrl {
                    url: "data:image/png;base64,AAAA".into(),
                    detail: Some("low".into()),
                },
            ],
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
        };
        let wire = request_to_cohere(&chat_req(vec![user]));
        assert_eq!(
            wire["messages"][0]["content"],
            json!([
                { "type": "text", "text": "what is this?" },
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA", "detail": "low" } }
            ])
        );
    }

    #[test]
    fn tools_without_parameters_or_description_stay_valid() {
        let mut req = chat_req(vec![Message::text(Role::User, "hi")]);
        req.tools = vec![ToolDef {
            name: "now".into(),
            description: None,
            parameters: Value::Null,
        }];
        let wire = request_to_cohere(&req);
        let function = &wire["tools"][0]["function"];
        assert!(function.get("description").is_none());
        assert_eq!(
            function["parameters"],
            json!({ "type": "object", "properties": {} })
        );
    }

    #[test]
    fn openai_sdk_extras_do_not_reach_cohere_verbatim() {
        // Cohere 422s on unknown fields. What an OpenAI SDK chat call adds is mapped or met.
        let mut req = chat_req(vec![Message::text(Role::User, "hi")]);
        for (k, v) in [
            ("stream_options", json!({ "include_usage": true })),
            ("user", json!("u-1")),
            ("parallel_tool_calls", json!(true)),
            ("n", json!(1)),
            ("seed", json!(7)),
            ("documents", json!(["doc"])),
            (
                "response_format",
                json!({ "type": "json_schema",
                        "json_schema": { "name": "x", "strict": true,
                                         "schema": { "type": "object", "properties": {} } } }),
            ),
        ] {
            req.extra.insert(k.into(), v);
        }
        let wire = request_to_cohere(&req);
        for dropped in ["stream_options", "user", "parallel_tool_calls", "n"] {
            assert!(wire.get(dropped).is_none(), "{dropped}");
        }
        // Cohere's own fields ride through; JSON-schema output takes Cohere's spelling.
        assert_eq!(wire["seed"], 7);
        assert_eq!(wire["documents"], json!(["doc"]));
        assert_eq!(
            wire["response_format"],
            json!({ "type": "json_object", "json_schema": { "type": "object", "properties": {} } })
        );
    }

    #[test]
    fn codex_responses_extras_map_onto_cohere() {
        let mut req = chat_req(vec![Message::text(Role::User, "hi")]);
        req.extra.insert("store".into(), json!(false));
        req.extra
            .insert("include".into(), json!(["reasoning.encrypted_content"]));
        req.extra.insert("prompt_cache_key".into(), json!("k"));
        req.extra.insert(
            "reasoning".into(),
            json!({ "effort": "medium", "summary": "auto" }),
        );
        req.extra.insert(
            "text".into(),
            json!({ "verbosity": "low",
                    "format": { "type": "json_schema", "name": "x",
                                "schema": { "type": "object" } } }),
        );
        let wire = request_to_cohere(&req);
        for dropped in ["store", "include", "prompt_cache_key", "reasoning", "text"] {
            assert!(wire.get(dropped).is_none(), "{dropped}");
        }
        assert_eq!(
            wire["thinking"],
            json!({ "type": "enabled", "token_budget": 4096 })
        );
        assert_eq!(
            wire["response_format"],
            json!({ "type": "json_object", "json_schema": { "type": "object" } })
        );

        // `none` turns Cohere's default-on reasoning off; asks Cohere cannot serve still go upstream.
        let mut req = chat_req(vec![Message::text(Role::User, "hi")]);
        req.extra.insert("reasoning_effort".into(), json!("none"));
        req.extra.insert("store".into(), json!(true));
        req.extra
            .insert("include".into(), json!(["message.output_text.logprobs"]));
        let wire = request_to_cohere(&req);
        assert_eq!(wire["thinking"], json!({ "type": "disabled" }));
        assert_eq!(wire["store"], true);
        assert_eq!(wire["include"], json!(["message.output_text.logprobs"]));
    }

    #[test]
    fn collected_response_reads_v2_usage_thinking_and_tool_plan() {
        let resp = json!({
            "id": "c2",
            "finish_reason": "TOOL_CALL",
            "message": {
                "role": "assistant",
                "content": [{ "type": "thinking", "thinking": "need weather" }],
                "tool_plan": "I will look it up.",
                "tool_calls": [{ "id": "t1", "type": "function",
                                 "function": { "name": "w", "arguments": "{}" } }]
            },
            "usage": {
                "billed_units": { "input_tokens": 5, "output_tokens": 3 },
                "tokens": { "input_tokens": 12, "output_tokens": 6 },
                "cached_tokens": 4
            }
        });
        let response = llmleaf_model::collect_chunks(cohere_to_chunks(resp, "command-a"));
        let choice = &response.choices[0];
        assert_eq!(
            choice.thinking,
            vec![ContentPart::Thinking {
                thinking: "need weather".into(),
                signature: None
            }]
        );
        assert_eq!(choice.text, "I will look it up.");
        assert_eq!(choice.tool_calls[0].id, "t1");
        assert_eq!(response.usage.prompt_tokens, 12);
        assert_eq!(response.usage.completion_tokens, 6);
        assert_eq!(response.usage.cache_read_tokens, 4);
    }

    #[test]
    fn stream_maps_thinking_and_tool_plan_deltas() {
        let mut state = CohereStreamState {
            model: "command-a-reasoning".into(),
        };
        let events = [
            json!({ "type": "message-start", "id": "c3" }),
            json!({ "type": "content-start", "index": 0,
                    "delta": { "message": { "content": { "type": "thinking", "thinking": "" } } } }),
            json!({ "type": "content-delta", "index": 0,
                    "delta": { "message": { "content": { "thinking": "hmm" } } } }),
            json!({ "type": "content-delta", "index": 1,
                    "delta": { "message": { "content": { "text": "answer" } } } }),
            json!({ "type": "message-end",
                    "delta": { "finish_reason": "COMPLETE",
                               "usage": { "tokens": { "input_tokens": 3, "output_tokens": 2 },
                                          "cached_tokens": 1 } } }),
        ];
        let chunks: Vec<_> = events
            .iter()
            .flat_map(|event| cohere_event_to_chunks(event, &mut state).unwrap())
            .collect();
        assert!(chunks
            .iter()
            .any(|c| matches!(c, StreamChunk::Thinking { delta, .. } if delta == "hmm")));
        let response = llmleaf_model::collect_chunks(chunks);
        assert_eq!(response.choices[0].text, "answer");
        assert_eq!(response.usage.cache_read_tokens, 1);

        let plan = json!({ "type": "tool-plan-delta",
                           "delta": { "message": { "tool_plan": "I will search." } } });
        let chunks = cohere_event_to_chunks(&plan, &mut state).unwrap();
        assert!(
            matches!(&chunks[..], [StreamChunk::Content { delta, .. }] if delta == "I will search.")
        );
    }

    #[test]
    fn embed_maps_dimensions_and_request_input_type() {
        let mut req = EmbeddingRequest {
            model: "embed-v4.0".into(),
            input: vec!["q".into()],
            dimensions: Some(256),
            encoding_format: None,
            extra: Default::default(),
        };
        req.extra.insert("input_type".into(), json!("search_query"));
        req.extra.insert("user".into(), json!("u-1"));
        let wire = embedding_request_to_cohere(&req, "search_document");
        assert_eq!(wire["output_dimension"], 256);
        assert_eq!(wire["input_type"], "search_query");
        assert!(wire.get("user").is_none());
    }
}
