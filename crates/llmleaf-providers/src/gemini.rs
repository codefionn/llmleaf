//! Google Gemini provider (Generative Language API `generateContent`).
//!
//! Distinct dialect: turns are `contents` with `parts`, roles are `user`/`model` (no system role —
//! system text goes in `systemInstruction`), sampling lives under `generationConfig`, and the key is
//! sent in the `x-goog-api-key` header (an OAuth 2 access token from `[providers.oauth]` goes as a
//! bearer instead). All mapped here.
//!
//! The documented mappings that are not one-to-one (principle 7):
//! - **Tool results.** Every run of consecutive tool messages becomes ONE `user` content holding one
//!   `functionResponse` part per result: Gemini answers parallel calls only that way (interleaving
//!   calls and responses is a 400). `functionResponse.name` is required, but OpenAI-dialect tool
//!   results carry only `tool_call_id`, so the name is taken from the assistant call with that id.
//!   Call and result ids are echoed as `functionCall.id` / `functionResponse.id`.
//! - **Thought signatures.** Gemini returns an opaque `thoughtSignature` on response parts and Gemini
//!   3+ rejects (400) a request whose current-turn function calls lack theirs. Each signature leaves as
//!   a [`StreamChunk::RedactedThinking`] whose data is [`SIGNATURE_TAG`], the part it came from
//!   (`fcN` = N-th function call, `part` = a non-call part) and the signature; every consumer surface
//!   replays redacted reasoning (Anthropic `redacted_thinking`, Responses `encrypted_content`). On
//!   the way back the signature is re-attached to that part. Untagged reasoning (another provider's)
//!   is dropped. A function call that arrives with no signature (a client that does not replay
//!   reasoning, or history from another model) gets Google's documented placeholder
//!   [`SKIP_SIGNATURE_VALIDATION`], except on models known to predate Gemini 3.
//! - **Thinking.** The canonical ladder becomes `thinkingLevel` on Gemini 3 and later (a level is a
//!   400 on 2.x) and a `thinkingBudget` otherwise. The OpenAI Responses `reasoning` object and the
//!   Anthropic `thinking` / `output_config.effort` fields map the same way; a requested reasoning
//!   summary or visible Anthropic thinking sets `includeThoughts`, and `thought: true` parts come
//!   back as [`StreamChunk::Thinking`], never as answer text.
//! - **Other consumer fields.** Gemini rejects unknown request fields (`400 Invalid JSON payload
//!   received. Unknown name`), so the consumer-dialect fields in [`MAPPED_EXTRA`] are mapped onto
//!   `generationConfig` and those in [`DROPPED_EXTRA`], which have no Gemini meaning, are consumed
//!   here. Everything else in `extra` (Gemini-native fields such as `safetySettings`) is forwarded
//!   verbatim, and a native `generationConfig` wins key by key.
//! - **Cached contents.** A consumer `cachedContent` (or `cached_content`) is refused with a
//!   [`ModelError::InvalidRequest`], never forwarded. llmleaf creates no cached contents for consumers, so
//!   the only names one could carry belong to the operator or to other tenants under the same
//!   upstream credential.

use async_trait::async_trait;
use futures::stream;
use llmleaf_model::{
    collect_chunks, BatchCounts, BatchHandle, BatchOutcome, BatchResult, BatchResultStream,
    BatchSpec, BatchStatus, ChatRequest, ContentPart, Embedding, EmbeddingRequest,
    EmbeddingResponse, FinishReason, Message, Modality, ModelError, ModelInfo, ResponseStream,
    Role, StreamChunk, Thinking, ToolCall, ToolCallDelta, ToolChoice, ToolDef, Usage,
};
use llmleaf_provider::{
    refuse_previous_response, OAuthClientAuth, OAuthDefaults, Provider, ProviderCx,
};
use serde_json::{json, Map, Value};

use std::sync::Arc;

use crate::http::{json_sse_to_stream, post_json, send_checked};
use crate::transport::{path_segment, percent_encode, HttpRequest, HttpTransport, Transports};

const DEFAULT_ENDPOINT: &str = "https://generativelanguage.googleapis.com/v1beta";

pub struct GeminiProvider {
    http: Arc<dyn HttpTransport>,
}

/// Google's OAuth 2 token endpoint and the scope both the Gemini API and Vertex AI accept. Google's
/// endpoint takes client credentials as form fields.
pub(crate) fn google_oauth_defaults() -> OAuthDefaults {
    OAuthDefaults {
        token_url: Some("https://oauth2.googleapis.com/token".into()),
        scope: Some("https://www.googleapis.com/auth/cloud-platform".into()),
        client_auth: Some(OAuthClientAuth::Post),
        request_format: None,
    }
}

/// Add `x-goog-user-project` from `settings.quota_project` to an OAuth-authenticated Google request.
/// User credentials (an `authorized_user` refresh token) need it to name the project that is billed
/// and whose quota applies; service-account tokens carry their own project and may leave it unset.
pub(crate) fn google_oauth_headers(req: HttpRequest, cx: &ProviderCx) -> HttpRequest {
    match cx.setting_str("quota_project").filter(|p| !p.is_empty()) {
        Some(project) => req.header("x-goog-user-project", project),
        None => req,
    }
}

impl GeminiProvider {
    pub fn new(transports: &Transports) -> Self {
        GeminiProvider {
            http: transports.http.clone(),
        }
    }

    /// This instance's base endpoint (config override or the default), trailing slash trimmed.
    fn endpoint(&self, cx: &ProviderCx) -> String {
        cx.endpoint
            .as_deref()
            .unwrap_or(DEFAULT_ENDPOINT)
            .trim_end_matches('/')
            .to_string()
    }

    /// Apply Gemini's auth. Shared by chat, embeddings, model listing, and batch. A static API key
    /// rides the `x-goog-api-key` header (it keeps the key out of URLs and logs; `?key=` is the
    /// documented alternative). An OAuth 2 access token is a bearer instead.
    fn auth(&self, req: HttpRequest, cx: &ProviderCx) -> HttpRequest {
        match &cx.credential {
            Some(token) if cx.uses_oauth() => google_oauth_headers(req.bearer(token), cx),
            Some(cred) => req.header("x-goog-api-key", cred),
            None => req,
        }
    }
}

#[async_trait]
impl Provider for GeminiProvider {
    fn name(&self) -> &str {
        "gemini"
    }

    /// The Gemini API takes Google OAuth 2 access tokens as well as API keys.
    fn oauth_defaults(&self, _cx: &ProviderCx) -> Option<OAuthDefaults> {
        Some(google_oauth_defaults())
    }

    /// Enumerate Gemini's catalog via `GET /v1beta/models` (header `x-goog-api-key`). The response is
    /// paginated, so loop on `nextPageToken`. Token limits map across (`inputTokenLimit`/
    /// `outputTokenLimit`); modality comes from `supportedGenerationMethods`; there is no pricing.
    async fn models(&self, cx: &ProviderCx) -> Result<Vec<ModelInfo>, ModelError> {
        let base = self.endpoint(cx);
        let mut out: Vec<ModelInfo> = Vec::new();
        let mut page_token: Option<String> = None;
        // Bound the loop so a misbehaving/repeating token cannot spin forever.
        for _ in 0..100 {
            let mut url = format!("{base}/models?pageSize=1000");
            if let Some(tok) = &page_token {
                // Page tokens are opaque and may hold `+`, `/` or `=`; unescaped they corrupt the query.
                url.push_str("&pageToken=");
                url.push_str(&percent_encode(tok));
            }
            let req = self.auth(HttpRequest::get(&url), cx);
            let value = post_json(&*self.http, req).await?;
            if let Some(items) = value.get("models").and_then(Value::as_array) {
                out.extend(items.iter().filter_map(gemini_model_to_info));
            }
            match value.get("nextPageToken").and_then(Value::as_str) {
                Some(tok) if !tok.is_empty() => page_token = Some(tok.to_string()),
                _ => break,
            }
        }
        Ok(out)
    }

    async fn chat(&self, req: ChatRequest, cx: &ProviderCx) -> Result<ResponseStream, ModelError> {
        ensure_supported(&req, self.name())?;
        let endpoint = cx
            .endpoint
            .as_deref()
            .unwrap_or(DEFAULT_ENDPOINT)
            .trim_end_matches('/');
        let use_stream = cx.use_upstream_streaming(req.stream, true);
        let method = if use_stream {
            "streamGenerateContent?alt=sse"
        } else {
            "generateContent"
        };
        let url = format!(
            "{endpoint}/models/{}:{method}",
            path_segment("model id", &req.model)?
        );
        let body = request_to_gemini(&req);

        let http_req = self.auth(HttpRequest::post(&url).json(body), cx);

        if use_stream {
            let resp = send_checked(&*self.http, http_req).await?;
            Ok(gemini_sse_to_stream(resp.body, req.model.clone()))
        } else {
            let value = post_json(&*self.http, http_req).await?;
            Ok(Box::pin(stream::iter(
                gemini_to_chunks(value, &req.model).into_iter().map(Ok),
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
        // batchEmbedContents embeds every input in a single round-trip; the per-request `model` field
        // is mandatory and must carry the `models/` prefix even though it repeats the path's model.
        let url = format!(
            "{endpoint}/models/{}:batchEmbedContents",
            path_segment("model id", &req.model)?
        );
        // `taskType` (RETRIEVAL_DOCUMENT, RETRIEVAL_QUERY, SEMANTIC_SIMILARITY, …) is optional but
        // materially changes embedding quality for Gemini embedding models. Operator-configurable, like
        // Cohere's `input_type`; omitted when unset so Gemini applies its own default.
        let task_type = cx.setting_str("task_type");
        let body = embedding_request_to_gemini(&req, task_type);

        let http_req = self.auth(HttpRequest::post(&url).json(body), cx);

        let value = post_json(&*self.http, http_req).await?;
        Ok(gemini_to_embeddings(value, &req.model))
    }

    /// Submit a batch via Gemini's *inline* batch mode (`:batchGenerateContent`). Each canonical item
    /// maps through the very same [`request_to_gemini`] the live `chat` path uses, tagged with its
    /// `custom_id` under `metadata.key`. Gemini's batch is per-model (the model is in the URL), so all
    /// items use the first item's model — the core already guarantees they routed to this one provider.
    /// The create returns a long-running-operation name (`batches/{id}`); we keep the id past that prefix.
    async fn batch_create(
        &self,
        req: BatchSpec,
        cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        for item in &req.items {
            ensure_supported(&item.request, self.name())?;
        }
        let model = req
            .items
            .first()
            .map(|i| i.request.model.clone())
            .unwrap_or_default();
        let url = format!(
            "{}/models/{}:batchGenerateContent",
            self.endpoint(cx),
            path_segment("model id", &model)?
        );
        let body = batch_request_body(&req, &model);
        let req = self.auth(HttpRequest::post(&url).json(body), cx);
        let value = post_json(&*self.http, req).await?;
        Ok(gemini_batch_to_handle(&value))
    }

    async fn batch_retrieve(
        &self,
        upstream_id: &str,
        cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        let url = format!(
            "{}/batches/{}",
            self.endpoint(cx),
            batch_segment(upstream_id)?
        );
        let req = self.auth(HttpRequest::get(&url), cx);
        let value = post_json(&*self.http, req).await?;
        Ok(gemini_batch_to_handle(&value))
    }

    async fn batch_cancel(
        &self,
        upstream_id: &str,
        cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        // Gemini's cancel returns an empty body, so report the transitional state and let the consumer
        // poll for the terminal one.
        let url = format!(
            "{}/batches/{}:cancel",
            self.endpoint(cx),
            batch_segment(upstream_id)?
        );
        let req = self.auth(HttpRequest::post(&url), cx);
        send_checked(&*self.http, req).await?;
        Ok(BatchHandle {
            id: upstream_id.to_string(),
            status: BatchStatus::Canceling,
            counts: BatchCounts::default(),
            created_at: None,
            expires_at: None,
            ended_at: None,
            endpoint: Some("/v1beta/models:generateContent".to_string()),
            extra: Map::new(),
        })
    }

    /// Stream a batch's results. For an inline batch the results live on the batch object itself
    /// (`response.inlinedResponses`), so this fetches it and maps each entry — keyed by `metadata.key`
    /// (the `custom_id`) — through the same chunk path the chat surface uses.
    async fn batch_results(
        &self,
        upstream_id: &str,
        cx: &ProviderCx,
    ) -> Result<BatchResultStream, ModelError> {
        let url = format!(
            "{}/batches/{}",
            self.endpoint(cx),
            batch_segment(upstream_id)?
        );
        let req = self.auth(HttpRequest::get(&url), cx);
        let value = post_json(&*self.http, req).await?;
        let entries = batch_inlined_responses(&value).cloned().unwrap_or_default();
        let results: Vec<Result<BatchResult, ModelError>> = entries
            .iter()
            .filter_map(gemini_inline_result)
            .map(Ok)
            .collect();
        Ok(Box::pin(stream::iter(results)))
    }
}

/// The path segment of a batch id. Gemini names a batch `batches/{id}`; [`gemini_batch_to_handle`]
/// hands out the bare `{id}`, but a full resource name is accepted too, so the one leading `batches/`
/// is stripped deliberately. Whatever remains must be exactly one segment ([`path_segment`]): an id
/// can never walk to another collection.
fn batch_segment(upstream_id: &str) -> Result<std::borrow::Cow<'_, str>, ModelError> {
    let id = upstream_id.strip_prefix("batches/").unwrap_or(upstream_id);
    path_segment("batch id", id)
}

fn embedding_request_to_gemini(req: &EmbeddingRequest, task_type: Option<&str>) -> Value {
    let requests: Vec<Value> = req
        .input
        .iter()
        .map(|text| {
            let mut obj = Map::new();
            // Gemini requires the `models/` prefix on the per-request model id.
            obj.insert("model".into(), json!(format!("models/{}", req.model)));
            obj.insert("content".into(), json!({ "parts": [{ "text": text }] }));
            // Matryoshka truncation, when the consumer asked for a specific output width.
            if let Some(dims) = req.dimensions {
                obj.insert("outputDimensionality".into(), json!(dims));
            }
            if let Some(task) = task_type {
                obj.insert("taskType".into(), json!(task));
            }
            Value::Object(obj)
        })
        .collect();
    json!({ "requests": requests })
}

fn gemini_to_embeddings(value: Value, model: &str) -> EmbeddingResponse {
    // Response is `{ "embeddings": [ { "values": [..] }, .. ], "usageMetadata": { "promptTokenCount" } }`
    // in input order. Usage is relayed when reported; otherwise it stays at the canonical default (the
    // core never invents counts).
    let prompt_tokens = value
        .pointer("/usageMetadata/promptTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let embeddings = value
        .get("embeddings")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .enumerate()
                .map(|(i, item)| {
                    let vector = item
                        .get("values")
                        .and_then(Value::as_array)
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

    EmbeddingResponse {
        model: model.to_string(),
        embeddings,
        usage: Usage {
            prompt_tokens,
            total_tokens: prompt_tokens,
            ..Usage::default()
        },
    }
}

/// Prefix marking a canonical redacted-reasoning block as a Gemini thought signature (module docs).
/// It keeps another provider's opaque reasoning from being replayed to Gemini as a signature.
const SIGNATURE_TAG: &str = crate::GEMINI_SIGNATURE_TAG;

/// Google's documented placeholder for a function call the API did not generate itself (history
/// from another model, or a client that dropped the signature): it skips signature validation, which
/// Gemini 3+ otherwise enforces with a 400 on every current-turn call.
const SKIP_SIGNATURE_VALIDATION: &str = "skip_thought_signature_validator";

/// The largest `thinkingBudget` every budget-style (2.x) model accepts (2.5 Flash-Lite: 512 to
/// 24576). An out-of-range budget is a 400, not a clamp.
const MAX_THINKING_BUDGET: u64 = 24_576;

/// Consumer-dialect fields this edge maps onto Gemini fields instead of forwarding them.
const MAPPED_EXTRA: &[&str] = &[
    "generationConfig",
    "generation_config",
    "response_format",
    "text",
    "output_config",
    "reasoning",
    "reasoning_effort",
    "thinking",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "top_k",
    "n",
];

/// Consumer-dialect fields (OpenAI chat, OpenAI Responses, Anthropic Messages) with no Gemini
/// equivalent. Gemini rejects unknown fields, so forwarding these would fail every request that
/// carries one (the OpenAI SDK sends `stream_options` on every streamed call). They are transport or
/// account hints for the consumer's own dialect and are consumed here. `store` names a Gemini field
/// too, but there it controls upstream request logging, which is the operator's decision.
const DROPPED_EXTRA: &[&str] = &[
    "stream_options",
    "user",
    "parallel_tool_calls",
    "metadata",
    "store",
    "include",
    "prompt_cache_key",
    "prompt_cache_retention",
    "safety_identifier",
    "service_tier",
    "truncation",
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "max_tool_calls",
    "verbosity",
    "cache_control",
];

/// Map a canonical [`ChatRequest`] onto Gemini's `generateContent` body. `pub(crate)` because the
/// Vertex provider's `generateContent` body is byte-for-byte the same schema (only the URL host/path
/// and auth differ), so it reuses this verbatim rather than duplicating the mapping.
pub(crate) fn request_to_gemini(req: &ChatRequest) -> Value {
    let generation = gemini_generation(&req.model);
    let mut obj = Map::new();

    // System text → systemInstruction (Gemini has no system role).
    let system: String = req
        .messages
        .iter()
        .filter(|m| m.role == Role::System)
        .map(|m| m.text_content())
        .collect::<Vec<_>>()
        .join("\n\n");
    if !system.is_empty() {
        obj.insert(
            "systemInstruction".into(),
            json!({ "parts": [{ "text": system }] }),
        );
    }

    obj.insert(
        "contents".into(),
        Value::Array(contents_to_gemini(&req.messages, generation)),
    );

    let gen = generation_config(req, generation);
    if !gen.is_empty() {
        obj.insert("generationConfig".into(), Value::Object(gen));
    }

    if !req.tools.is_empty() {
        let decls: Vec<Value> = req.tools.iter().map(tool_to_gemini).collect();
        obj.insert("tools".into(), json!([{ "functionDeclarations": decls }]));
    }
    if let Some(tc) = &req.tool_choice {
        // Gemini expresses tool choice via toolConfig.functionCallingConfig.mode (AUTO|ANY|NONE).
        let cfg = match tc {
            ToolChoice::Auto => json!({ "mode": "AUTO" }),
            ToolChoice::None => json!({ "mode": "NONE" }),
            ToolChoice::Required => json!({ "mode": "ANY" }),
            ToolChoice::Named(name) => json!({ "mode": "ANY", "allowedFunctionNames": [name] }),
        };
        obj.insert("toolConfig".into(), json!({ "functionCallingConfig": cfg }));
    }
    for (k, v) in &req.extra {
        if MAPPED_EXTRA.contains(&k.as_str()) || DROPPED_EXTRA.contains(&k.as_str()) {
            continue;
        }
        obj.entry(k.clone()).or_insert_with(|| v.clone());
    }
    Value::Object(obj)
}

/// The Gemini major version in a model id (`gemini-2.5-flash` → 2, `gemini-4-carbon` → 4). `None` for
/// ids that name no version (`gemini-flash-latest`, tuned models); callers then pick the choice that
/// is valid on every generation.
fn gemini_generation(model: &str) -> Option<u32> {
    let rest = &model[model.find("gemini-")? + "gemini-".len()..];
    let digits = rest.split(|c: char| !c.is_ascii_digit()).next()?;
    digits.parse().ok()
}

/// A function declaration. The schema rides as `parametersJsonSchema`, which takes standard JSON
/// Schema: the older `parameters` field is an OpenAPI subset that rejects keywords every OpenAI and
/// Anthropic client sends (`additionalProperties`, `$schema`, `const`) with a 400.
fn tool_to_gemini(tool: &ToolDef) -> Value {
    let mut decl = Map::new();
    decl.insert("name".into(), json!(tool.name));
    if let Some(description) = &tool.description {
        decl.insert("description".into(), json!(description));
    }
    if !tool.parameters.is_null() {
        decl.insert("parametersJsonSchema".into(), tool.parameters.clone());
    }
    Value::Object(decl)
}

/// Build `generationConfig`: the canonical sampling fields, the consumer-dialect fields named in
/// [`MAPPED_EXTRA`], then a caller's native `generationConfig`, which wins key by key.
fn generation_config(req: &ChatRequest, generation: Option<u32>) -> Map<String, Value> {
    let extra = &req.extra;
    let mut gen = Map::new();
    if let Some(v) = req.max_tokens {
        gen.insert("maxOutputTokens".into(), json!(v));
    }
    if let Some(v) = req.temperature {
        gen.insert("temperature".into(), json!(v));
    }
    if let Some(v) = req.top_p {
        gen.insert("topP".into(), json!(v));
    }
    if !req.stop.is_empty() {
        gen.insert("stopSequences".into(), json!(req.stop));
    }
    for (from, to) in [
        ("seed", "seed"),
        ("presence_penalty", "presencePenalty"),
        ("frequency_penalty", "frequencyPenalty"),
        ("top_k", "topK"),
    ] {
        if let Some(v) = extra.get(from).filter(|v| v.is_number()) {
            gen.insert(to.into(), v.clone());
        }
    }
    if let Some(n) = extra.get("n").and_then(Value::as_u64).filter(|&n| n > 1) {
        gen.insert("candidateCount".into(), json!(n));
    }
    if let Some(thinking) = thinking_config(req, generation) {
        gen.insert("thinkingConfig".into(), thinking);
    }
    if let Some(schema) = structured_output(extra) {
        gen.insert("responseMimeType".into(), json!("application/json"));
        if let Some(schema) = schema {
            gen.insert("responseJsonSchema".into(), schema.clone());
        }
    }
    for key in ["generationConfig", "generation_config"] {
        if let Some(Value::Object(native)) = extra.get(key) {
            for (k, v) in native {
                gen.insert(k.clone(), v.clone());
            }
        }
    }
    gen
}

/// `thinkingConfig`, or `None` when nothing asks for one (the model's default then applies). The
/// effort comes from the canonical ladder, else from a Responses `reasoning.effort` or an Anthropic
/// `output_config.effort`, else from an Anthropic `thinking.budget_tokens`.
fn thinking_config(req: &ChatRequest, generation: Option<u32>) -> Option<Value> {
    let leveled = generation.is_some_and(|g| g >= 3);
    let mut cfg = Map::new();
    let rung = req.thinking.or_else(|| dialect_effort(&req.extra));
    let budget = req
        .extra
        .get("thinking")
        .filter(|t| t.get("type").and_then(Value::as_str) == Some("enabled"))
        .and_then(|t| t.get("budget_tokens"))
        .and_then(Value::as_u64);
    match (rung, budget) {
        (Some(t), _) if leveled => {
            cfg.insert("thinkingLevel".into(), json!(thinking_level(t)));
        }
        (Some(t), _) => {
            let budget = u64::from(crate::thinking::budget_tokens(t)).min(MAX_THINKING_BUDGET);
            cfg.insert("thinkingBudget".into(), json!(budget));
        }
        (None, Some(b)) if leveled => {
            cfg.insert(
                "thinkingLevel".into(),
                json!(thinking_level(rung_for_budget(b))),
            );
        }
        (None, Some(b)) => {
            cfg.insert("thinkingBudget".into(), json!(b.min(MAX_THINKING_BUDGET)));
        }
        (None, None) => {}
    }
    if wants_thought_summaries(&req.extra) {
        cfg.insert("includeThoughts".into(), json!(true));
    }
    (!cfg.is_empty()).then_some(Value::Object(cfg))
}

/// The ladder as a Gemini 3+ `thinkingLevel`. `low`, `medium` and `high` are what the Gemini 4
/// models and the Gemini 3.x Flash, Flash-Lite and 3.1 Pro text models share (the older
/// `gemini-3-pro-preview` takes only `low`/`high`). `xhigh` exists only on Gemini 4 Neon and
/// Hydrogen, so the two top rungs collapse onto `high` (lossy by design, like the OpenAI ladder). A
/// caller who wants `xhigh` or `minimal` sends a native `generationConfig.thinkingConfig`.
fn thinking_level(t: Thinking) -> &'static str {
    match t {
        Thinking::Low => "low",
        Thinking::Med => "medium",
        Thinking::High | Thinking::Highx | Thinking::Max => "high",
    }
}

/// The nearest ladder rung for an Anthropic thinking budget (the same rungs as
/// [`crate::thinking::budget_tokens`]).
fn rung_for_budget(budget: u64) -> Thinking {
    match budget {
        0..=1024 => Thinking::Low,
        1025..=4096 => Thinking::Med,
        _ => Thinking::High,
    }
}

/// An effort string from the Responses `reasoning.effort` or the Anthropic `output_config.effort`.
fn dialect_effort(extra: &Map<String, Value>) -> Option<Thinking> {
    let effort = extra
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .or_else(|| extra.get("output_config").and_then(|c| c.get("effort")))?;
    Some(match effort.as_str()? {
        "minimal" | "low" => Thinking::Low,
        "medium" => Thinking::Med,
        "high" => Thinking::High,
        "xhigh" => Thinking::Highx,
        "max" => Thinking::Max,
        _ => return None,
    })
}

/// Whether the consumer asked to see reasoning: a Responses `reasoning.summary` (or the older
/// `generate_summary`) other than `none`, or Anthropic thinking that is not `display: "omitted"`.
fn wants_thought_summaries(extra: &Map<String, Value>) -> bool {
    let summary = |key: &str| {
        extra
            .get("reasoning")
            .and_then(|r| r.get(key))
            .and_then(Value::as_str)
            .is_some_and(|s| s != "none")
    };
    let anthropic = extra.get("thinking").is_some_and(|t| {
        matches!(
            t.get("type").and_then(Value::as_str),
            Some("enabled" | "adaptive")
        ) && t.get("display").and_then(Value::as_str) != Some("omitted")
    });
    summary("summary") || summary("generate_summary") || anthropic
}

/// A JSON-output request from the chat `response_format`, the Responses `text.format`, or the
/// Anthropic `output_config.format`: `Some(Some(schema))` for a JSON schema, `Some(None)` for plain
/// JSON mode, `None` for text.
fn structured_output(extra: &Map<String, Value>) -> Option<Option<&Value>> {
    let format = extra
        .get("response_format")
        .or_else(|| extra.get("text").and_then(|t| t.get("format")))
        .or_else(|| extra.get("output_config").and_then(|c| c.get("format")))?;
    match format.get("type").and_then(Value::as_str)? {
        "json_schema" => Some(
            format
                .pointer("/json_schema/schema")
                .or_else(|| format.get("schema")),
        ),
        "json_object" => Some(None),
        _ => None,
    }
}

/// Map the non-system conversation onto `contents`. A run of tool messages becomes one `user`
/// content (one `functionResponse` per result, in call order), and a message that maps to no parts
/// is left out, since Gemini rejects a content with empty `parts`.
fn contents_to_gemini(messages: &[Message], generation: Option<u32>) -> Vec<Value> {
    let mut contents = Vec::new();
    let mut responses: Vec<Value> = Vec::new();
    for msg in messages.iter().filter(|m| m.role != Role::System) {
        if msg.role == Role::Tool {
            responses.push(function_response_part(msg, messages));
            continue;
        }
        if !responses.is_empty() {
            contents.push(json!({ "role": "user", "parts": std::mem::take(&mut responses) }));
        }
        let content = message_to_gemini(msg, generation);
        if content["parts"].as_array().is_some_and(|p| !p.is_empty()) {
            contents.push(content);
        }
    }
    if !responses.is_empty() {
        contents.push(json!({ "role": "user", "parts": responses }));
    }
    contents
}

/// One tool result as a `functionResponse` part. The name comes from the assistant call the result
/// answers (OpenAI-dialect tool results carry only `tool_call_id`), falling back to the message's own
/// `name`.
fn function_response_part(msg: &Message, messages: &[Message]) -> Value {
    let id = msg.tool_call_id.as_deref().filter(|id| !id.is_empty());
    let name = id
        .and_then(|id| {
            messages
                .iter()
                .flat_map(|m| &m.tool_calls)
                .find(|call| call.id == id)
                .map(|call| call.name.as_str())
        })
        .or(msg.name.as_deref())
        .unwrap_or_default();
    let mut response = Map::new();
    response.insert("name".into(), json!(name));
    if let Some(id) = id {
        response.insert("id".into(), json!(id));
    }
    response.insert("response".into(), json!({ "content": msg.text_content() }));
    json!({ "functionResponse": response })
}

fn message_to_gemini(msg: &Message, generation: Option<u32>) -> Value {
    let model_turn = msg.role == Role::Assistant;
    let role = if model_turn { "model" } else { "user" };
    let mut parts: Vec<Value> = Vec::new();
    let mut signatures = Vec::new();
    for part in &msg.content {
        match part {
            // Gemini rejects an empty text part.
            ContentPart::Text { text } if text.is_empty() => {}
            ContentPart::Text { text } => parts.push(json!({ "text": text })),
            // `fileUri` takes an uploaded/remote file; inline bytes must ride as `inlineData`.
            ContentPart::ImageUrl { url, .. } => {
                parts.push(match crate::split_base64_data_url(url) {
                    Some((mime_type, data)) => {
                        json!({ "inlineData": { "mimeType": mime_type, "data": data } })
                    }
                    None => json!({ "fileData": { "fileUri": url } }),
                })
            }
            ContentPart::InputAudio { data, format } => {
                let mime_type = audio_mime_type(format)
                    .expect("audio format preflighted before Gemini request mapping");
                parts.push(json!({ "inlineData": { "mimeType": mime_type, "data": data } }));
            }
            // Thought summaries are not inputs. Only a Gemini thought signature (tagged, see the module
            // docs) is replayed; another provider's signed or redacted reasoning has no Gemini form.
            ContentPart::Thinking { signature, .. } => {
                signatures.extend(signature.as_deref().and_then(decode_signature));
            }
            ContentPart::RedactedThinking { data } => signatures.extend(decode_signature(data)),
            ContentPart::Compaction { .. } => {}
        }
    }

    let first_call = parts.len();
    parts.extend(msg.tool_calls.iter().map(function_call_part));
    if model_turn {
        attach_signatures(&mut parts, first_call, &signatures);
        // Gemini 3+ validates the first call of every step in the current turn.
        let validated = generation.is_none_or(|g| g >= 3);
        if let Some(Value::Object(first)) = parts.get_mut(first_call).filter(|_| validated) {
            first
                .entry("thoughtSignature")
                .or_insert_with(|| json!(SKIP_SIGNATURE_VALIDATION));
        }
    }

    json!({ "role": role, "parts": parts })
}

/// An assistant tool call as a `functionCall` part. Gemini requires `args` to be an object, so an
/// empty or non-object argument string becomes `{}`.
fn function_call_part(call: &ToolCall) -> Value {
    let args = serde_json::from_str::<Value>(&call.arguments)
        .ok()
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}));
    let mut fc = Map::new();
    fc.insert("name".into(), json!(call.name));
    fc.insert("args".into(), args);
    if !call.id.is_empty() {
        fc.insert("id".into(), json!(call.id));
    }
    json!({ "functionCall": fc })
}

/// Which response part a thought signature came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SignatureSlot {
    /// The N-th function call of the response.
    Call(usize),
    /// A part that is not a function call (Gemini puts it on the last one).
    Part,
}

fn encode_signature(slot: SignatureSlot, signature: &str) -> String {
    match slot {
        SignatureSlot::Call(n) => format!("{SIGNATURE_TAG}fc{n}:{signature}"),
        SignatureSlot::Part => format!("{SIGNATURE_TAG}part:{signature}"),
    }
}

/// The slot and signature of a tagged block; `None` for anything else.
fn decode_signature(data: &str) -> Option<(SignatureSlot, &str)> {
    let (slot, signature) = data.strip_prefix(SIGNATURE_TAG)?.split_once(':')?;
    let slot = match slot {
        "part" => SignatureSlot::Part,
        other => SignatureSlot::Call(other.strip_prefix("fc")?.parse().ok()?),
    };
    (!signature.is_empty()).then_some((slot, signature))
}

/// Put each replayed signature back on the part it came from: the N-th function call, or the last
/// text part. A slot that no longer exists falls back to the first function call. A part keeps the
/// first signature it is given.
fn attach_signatures(parts: &mut [Value], first_call: usize, signatures: &[(SignatureSlot, &str)]) {
    let has_calls = first_call < parts.len();
    for &(slot, signature) in signatures {
        let target = match slot {
            SignatureSlot::Call(n) => Some(first_call + n).filter(|&i| i < parts.len()),
            SignatureSlot::Part => (0..first_call)
                .rev()
                .find(|&i| parts[i].get("text").is_some()),
        }
        .or(has_calls.then_some(first_call));
        if let Some(Value::Object(part)) = target.and_then(|i| parts.get_mut(i)) {
            part.entry("thoughtSignature")
                .or_insert_with(|| json!(signature));
        }
    }
}

/// Gemini's documented audio-input formats. Keep this table explicit rather than inventing
/// `audio/<format>` for an unknown token; an unsupported format should fall through to another
/// provider without a health penalty.
fn audio_mime_type(format: &str) -> Option<&'static str> {
    match format.to_ascii_lowercase().as_str() {
        "wav" => Some("audio/wav"),
        "mp3" => Some("audio/mp3"),
        "aiff" => Some("audio/aiff"),
        "aac" => Some("audio/aac"),
        "ogg" => Some("audio/ogg"),
        "flac" => Some("audio/flac"),
        _ => None,
    }
}

/// Reject, before any network call, what the Gemini wire cannot carry, so the router can fall
/// through without a health penalty: native compaction, an audio format Gemini does not take, and
/// server-side conversation state (a canonical continued response, or a raw `previous_response_id`
/// / `conversation` from another dialect), whose history Gemini never saw. Answering without it would silently lose the context.
///
/// One check here is not a fall-through: a consumer `cachedContent` is a [`ModelError::InvalidRequest`] (see
/// the module docs), because no Gemini-wire route may forward it.
pub(crate) fn ensure_supported(req: &ChatRequest, provider: &str) -> Result<(), ModelError> {
    refuse_previous_response(provider, req)?;
    if req.has_compaction()
        || req.extra.contains_key("context_management")
        || req.extra.contains_key("compaction")
    {
        return Err(ModelError::Unsupported(
            "native API compaction is not supported by this endpoint".into(),
        ));
    }
    for key in ["previous_response_id", "conversation"] {
        if req.extra.get(key).is_some_and(|v| !v.is_null()) {
            return Err(ModelError::Unsupported(format!(
                "provider '{provider}' cannot resume server-side conversation state (`{key}`)"
            )));
        }
    }
    // A cached content lives under the shared upstream credential, and llmleaf never creates one for a
    // consumer: any name a consumer sends points at the operator's or another tenant's cache. Refused as
    // a client error (not `Unsupported`: no other route should be tried with it either).
    for key in ["cachedContent", "cached_content"] {
        if req.extra.contains_key(key) {
            return Err(ModelError::InvalidRequest(format!(
                "`{key}` is not accepted: cached contents are not available through this gateway"
            )));
        }
    }
    for part in req.messages.iter().flat_map(|message| &message.content) {
        if let ContentPart::InputAudio { format, .. } = part {
            if audio_mime_type(format).is_none() {
                return Err(ModelError::Unsupported(format!(
                    "provider '{provider}' does not support chat audio format '{format}'"
                )));
            }
        }
    }
    Ok(())
}

/// Map a Gemini `generateContent` *response* onto canonical [`StreamChunk`]s. `pub(crate)` because
/// Vertex returns the identical response schema (additive Vertex-only fields aside), so its chat path
/// reuses this verbatim.
pub(crate) fn gemini_to_chunks(value: Value, fallback_model: &str) -> Vec<StreamChunk> {
    let id = value
        .get("responseId")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let model = value
        .get("modelVersion")
        .and_then(Value::as_str)
        .unwrap_or(fallback_model)
        .to_string();

    let mut chunks = vec![StreamChunk::Start { id, model }];
    let mut emitted_finish = false;

    if let Some(candidates) = value.get("candidates").and_then(Value::as_array) {
        for candidate in candidates {
            let index = candidate.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
            let mut saw_tool = false;
            let mut tool_index = 0u32;

            for part in candidate_parts(candidate) {
                saw_tool |= part_to_chunks(part, index, &mut tool_index, &mut chunks);
            }

            let reason = if saw_tool {
                FinishReason::ToolCalls
            } else {
                candidate
                    .get("finishReason")
                    .and_then(Value::as_str)
                    .map(map_finish_reason)
                    .unwrap_or(FinishReason::Stop)
            };
            chunks.push(StreamChunk::Finish { index, reason });
            emitted_finish = true;
        }
    }

    // A prompt blocked before generation has no candidates; the block surfaces under
    // `promptFeedback.blockReason`. Always emit a terminal Finish so the stream never ends without
    // one (content_filter when blocked, otherwise a benign stop for an empty/candidate-less reply).
    if !emitted_finish {
        let blocked = value
            .get("promptFeedback")
            .and_then(|f| f.get("blockReason"))
            .and_then(Value::as_str)
            .is_some();
        let reason = if blocked {
            FinishReason::ContentFilter
        } else {
            FinishReason::Stop
        };
        chunks.push(StreamChunk::Finish { index: 0, reason });
    }

    if let Some(usage) = value.get("usageMetadata") {
        chunks.push(StreamChunk::Usage(gemini_usage(usage)));
    }

    chunks
}

/// The `content.parts` of one candidate (empty when it has none, e.g. a terminal stream event).
fn candidate_parts(candidate: &Value) -> &[Value] {
    candidate
        .get("content")
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default()
}

/// Map one response part onto canonical chunks, shared by the unary and streaming paths. Returns
/// whether the part was a function call. A `thought: true` part is reasoning, not answer text. A
/// `thoughtSignature` leaves as a tagged [`StreamChunk::RedactedThinking`] (module docs): before the
/// call it belongs to, or after the text part it rides on (streaming may deliver it on an empty one).
fn part_to_chunks(
    part: &Value,
    index: u32,
    tool_index: &mut u32,
    out: &mut Vec<StreamChunk>,
) -> bool {
    let signature = part
        .get("thoughtSignature")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    if let Some(call) = part.get("functionCall") {
        if let Some(signature) = signature {
            out.push(StreamChunk::RedactedThinking {
                index,
                data: encode_signature(SignatureSlot::Call(*tool_index as usize), signature),
            });
        }
        out.push(StreamChunk::ToolCall {
            index,
            call: ToolCallDelta {
                index: *tool_index,
                // Gemini 3+ returns a per-call id to echo in the functionResponse; older models omit
                // it.
                id: call.get("id").and_then(Value::as_str).map(str::to_owned),
                name: call.get("name").and_then(Value::as_str).map(str::to_owned),
                arguments: call.get("args").map(Value::to_string),
            },
        });
        *tool_index += 1;
        return true;
    }
    if let Some(text) = part
        .get("text")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
    {
        let delta = text.to_string();
        out.push(
            if part.get("thought").and_then(Value::as_bool) == Some(true) {
                StreamChunk::Thinking { index, delta }
            } else {
                StreamChunk::Content { index, delta }
            },
        );
    }
    if let Some(signature) = signature {
        out.push(StreamChunk::RedactedThinking {
            index,
            data: encode_signature(SignatureSlot::Part, signature),
        });
    }
    false
}

/// `usageMetadata` → canonical usage. Thinking tokens are billed as output but are not part of
/// `candidatesTokenCount`, so completion is candidates + thoughts; tool-use prompt tokens (grounding)
/// are input. `promptTokenCount` already includes the cached part, reported as the cache read.
fn gemini_usage(usage: &Value) -> Usage {
    let count = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0);
    let prompt = count("promptTokenCount") + count("toolUsePromptTokenCount");
    let completion = count("candidatesTokenCount") + count("thoughtsTokenCount");
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: usage
            .get("totalTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(prompt + completion),
        cost_usd: None,
        cache_read_tokens: count("cachedContentTokenCount"),
        cache_creation_tokens: 0,
    }
}

#[derive(Default)]
struct GeminiStreamState {
    fallback_model: String,
    seen_start: bool,
    next_tool_indexes: std::collections::BTreeMap<u32, u32>,
    saw_tools: std::collections::BTreeSet<u32>,
    finished: std::collections::BTreeSet<u32>,
}

/// Stream Gemini/Vertex `GenerateContentResponse` SSE objects into canonical deltas. Google emits
/// each text piece as a response part and function calls as soon as they are available; unlike the
/// unary mapper this state machine emits Start and Finish only once across the sequence.
pub(crate) fn gemini_sse_to_stream(
    body: crate::transport::BytesStream,
    fallback_model: String,
) -> ResponseStream {
    json_sse_to_stream(
        body,
        GeminiStreamState {
            fallback_model,
            ..Default::default()
        },
        gemini_event_to_chunks,
    )
}

fn gemini_event_to_chunks(
    event: &Value,
    state: &mut GeminiStreamState,
) -> Result<Vec<StreamChunk>, ModelError> {
    if let Some(error) = event.get("error") {
        let status = error.get("code").and_then(Value::as_u64).unwrap_or(500) as u16;
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("Gemini stream error")
            .to_string();
        return Err(ModelError::Upstream { status, message });
    }

    let mut chunks = Vec::new();
    if !state.seen_start {
        chunks.push(StreamChunk::Start {
            id: event
                .get("responseId")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            model: event
                .get("modelVersion")
                .and_then(Value::as_str)
                .unwrap_or(&state.fallback_model)
                .to_string(),
        });
        state.seen_start = true;
    }

    if let Some(candidates) = event.get("candidates").and_then(Value::as_array) {
        for candidate in candidates {
            let index = candidate.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
            let tool_index = state.next_tool_indexes.entry(index).or_default();
            for part in candidate_parts(candidate) {
                if part_to_chunks(part, index, tool_index, &mut chunks) {
                    state.saw_tools.insert(index);
                }
            }

            if let Some(reason) = candidate.get("finishReason").and_then(Value::as_str) {
                if state.finished.insert(index) {
                    let reason = if state.saw_tools.contains(&index) {
                        FinishReason::ToolCalls
                    } else {
                        map_finish_reason(reason)
                    };
                    chunks.push(StreamChunk::Finish { index, reason });
                }
            }
        }
    }

    if event
        .get("promptFeedback")
        .and_then(|feedback| feedback.get("blockReason"))
        .and_then(Value::as_str)
        .is_some()
        && state.finished.insert(0)
    {
        chunks.push(StreamChunk::Finish {
            index: 0,
            reason: FinishReason::ContentFilter,
        });
    }

    if let Some(usage) = event.get("usageMetadata") {
        chunks.push(StreamChunk::Usage(gemini_usage(usage)));
    }

    Ok(chunks)
}

/// Gemini and Vertex `finishReason` values → canonical. Unknown values are a normal stop.
fn map_finish_reason(reason: &str) -> FinishReason {
    match reason {
        // `CONTINUATION` (Gemini 4 long decode): the per-request output cap cut the answer short. The
        // continuation token has no canonical carrier, so to the consumer this is a length stop.
        "MAX_TOKENS" | "CONTINUATION" => FinishReason::Length,
        "SAFETY"
        | "RECITATION"
        | "BLOCKLIST"
        | "PROHIBITED_CONTENT"
        | "SPII"
        | "IMAGE_SAFETY"
        | "IMAGE_PROHIBITED_CONTENT"
        | "IMAGE_RECITATION"
        | "MODEL_ARMOR"
        | "ESCALATION"
        | "PUP_LIMITED_DISABLED" => FinishReason::ContentFilter,
        // Abnormal terminations — distinct from a clean stop (spec groups these as error cases).
        "MALFORMED_FUNCTION_CALL"
        | "UNEXPECTED_TOOL_CALL"
        | "TOO_MANY_TOOL_CALLS"
        | "MISSING_THOUGHT_SIGNATURE"
        | "MALFORMED_RESPONSE"
        | "IMAGE_OTHER"
        | "NO_IMAGE"
        | "OTHER"
        | "LANGUAGE" => FinishReason::Error,
        // STOP, FINISH_REASON_UNSPECIFIED, and unknown values are a normal stop.
        _ => FinishReason::Stop,
    }
}

/// Map one `GET /v1beta/models` entry to canonical [`ModelInfo`]. `None` (skipped) when it has no
/// `name`. The id is `name` with the `models/` prefix stripped (what the generate API takes).
fn gemini_model_to_info(m: &Value) -> Option<ModelInfo> {
    let raw = m.get("name").and_then(Value::as_str)?;
    let id = raw.strip_prefix("models/").unwrap_or(raw);
    let mut info = ModelInfo::new(id);
    info.name = m
        .get("displayName")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let methods: Vec<&str> = m
        .get("supportedGenerationMethods")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    info.modality = gemini_modality(&methods);
    // Token limits may arrive as JSON numbers or numeric strings (Google occasionally stringifies int64).
    let token = |key: &str| {
        m.get(key)
            .and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
            })
            .map(|n| n.min(u32::MAX as u64) as u32)
    };
    info.max_context = token("inputTokenLimit");
    info.max_output = token("outputTokenLimit");
    // No pricing, no published thinking budget — left None, enhanced from the bundled dataset. Stash
    // the descriptive/capability fields verbatim (principle 7).
    for key in [
        "version",
        "description",
        "supportedGenerationMethods",
        "thinking",
        "temperature",
        "maxTemperature",
        "topP",
        "topK",
        "baseModelId",
    ] {
        if let Some(v) = m.get(key) {
            if !v.is_null() {
                info.extra.insert(key.to_string(), v.clone());
            }
        }
    }
    Some(info)
}

/// Infer modality from `supportedGenerationMethods` — Llm wins over Embedding when both are present;
/// predict-only (Imagen/Veo) and method-less entries are `None`. No id-substring guessing.
fn gemini_modality(methods: &[&str]) -> Option<Modality> {
    let has = |m: &str| methods.contains(&m);
    if has("generateContent") || has("countTokens") || has("batchGenerateContent") {
        Some(Modality::Llm)
    } else if has("embedContent") || has("batchEmbedContents") {
        Some(Modality::Embedding)
    } else {
        None
    }
}

/// The `batchGenerateContent` body: every item through the live chat mapper, keyed by its
/// `custom_id` under `metadata.key`. `displayName` and `model` are required fields of the batch
/// resource (the model repeats the URL's).
fn batch_request_body(req: &BatchSpec, model: &str) -> Value {
    let requests: Vec<Value> = req
        .items
        .iter()
        .map(|item| {
            json!({
                "request": request_to_gemini(&item.request),
                "metadata": { "key": item.custom_id },
            })
        })
        .collect();
    json!({
        "batch": {
            "model": format!("models/{model}"),
            "displayName": "llmleaf-batch",
            "inputConfig": { "requests": { "requests": requests } },
        }
    })
}

/// The inline results of a batch operation: `response.inlinedResponses.inlinedResponses`, where the
/// finished operation carries them. The batch resource in `metadata.output` and a flat array are
/// tolerated too.
fn batch_inlined_responses(value: &Value) -> Option<&Vec<Value>> {
    [
        value.get("response"),
        value.pointer("/response/output"),
        value.pointer("/metadata/output"),
    ]
    .into_iter()
    .flatten()
    .filter_map(|holder| holder.get("inlinedResponses"))
    .map(|ir| ir.get("inlinedResponses").unwrap_or(ir))
    .find_map(Value::as_array)
}

/// A Gemini batch long-running-operation → canonical [`BatchHandle`]. State and counts live under
/// `metadata`; the resource `name` is `batches/{id}` — keep the id past that prefix so retrieve/cancel
/// address it. Instants are RFC-3339 strings (not unix seconds), so the numeric fields stay `None`.
fn gemini_batch_to_handle(value: &Value) -> BatchHandle {
    let id = value
        .get("name")
        .and_then(Value::as_str)
        .map(|n| n.strip_prefix("batches/").unwrap_or(n).to_string())
        .unwrap_or_default();
    let metadata = value.get("metadata");
    let status = metadata
        .and_then(|m| m.get("state"))
        .and_then(Value::as_str)
        .map(map_gemini_batch_state)
        .unwrap_or(BatchStatus::InProgress);
    let counts = metadata
        .and_then(|m| m.get("batchStats"))
        .map(gemini_batch_counts)
        .unwrap_or_default();
    BatchHandle {
        id,
        status,
        counts,
        created_at: None,
        expires_at: None,
        ended_at: None,
        endpoint: Some("/v1beta/models:generateContent".to_string()),
        extra: Map::new(),
    }
}

/// Map a Gemini job-state string onto the canonical ladder. The wire uses `JOB_STATE_*` (cookbook/curl)
/// while the schema lists `BATCH_STATE_*`; match on the suffix so either prefix works.
fn map_gemini_batch_state(s: &str) -> BatchStatus {
    match s.rsplit('_').next().unwrap_or(s) {
        "PENDING" | "RUNNING" => BatchStatus::InProgress,
        "SUCCEEDED" => BatchStatus::Completed,
        "FAILED" => BatchStatus::Failed,
        "CANCELLED" => BatchStatus::Canceled,
        "EXPIRED" => BatchStatus::Expired,
        _ => BatchStatus::InProgress,
    }
}

/// `batchStats` → canonical counts. Google often serializes int64 as JSON *strings*, so read either.
fn gemini_batch_counts(stats: &Value) -> BatchCounts {
    let n = |k: &str| {
        stats
            .get(k)
            .and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
            })
            .unwrap_or(0)
    };
    BatchCounts {
        total: n("requestCount"),
        processing: n("pendingRequestCount"),
        succeeded: n("successfulRequestCount"),
        errored: n("failedRequestCount"),
        canceled: 0,
        expired: 0,
    }
}

/// One inline batch response entry → canonical [`BatchResult`]. Keyed by `metadata.key` (the
/// `custom_id`); a `response` maps through [`gemini_to_chunks`] like a live turn, an `error` becomes an
/// errored outcome. Entries without a key are skipped.
fn gemini_inline_result(entry: &Value) -> Option<BatchResult> {
    let custom_id = entry
        .get("metadata")
        .and_then(|m| m.get("key"))
        .and_then(Value::as_str)?
        .to_string();
    if let Some(err) = entry.get("error").filter(|e| !e.is_null()) {
        let message = err
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| err.to_string());
        return Some(BatchResult {
            custom_id,
            outcome: BatchOutcome::Errored { status: 0, message },
        });
    }
    let response = entry.get("response")?;
    Some(BatchResult {
        custom_id,
        outcome: BatchOutcome::Succeeded(collect_chunks(gemini_to_chunks(response.clone(), ""))),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat(model: &str, messages: Vec<Message>) -> ChatRequest {
        ChatRequest {
            model: model.into(),
            messages,
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: vec![],
            stream: true,
            tools: vec![],
            tool_choice: None,
            thinking: None,
            previous_response: None,
            extra: Default::default(),
        }
    }

    fn assistant_calls(content: Vec<ContentPart>, calls: &[(&str, &str)]) -> Message {
        Message {
            role: Role::Assistant,
            content,
            tool_calls: calls
                .iter()
                .map(|(id, name)| ToolCall {
                    id: (*id).into(),
                    name: (*name).into(),
                    arguments: "{\"city\":\"Paris\"}".into(),
                })
                .collect(),
            tool_call_id: None,
            name: None,
        }
    }

    fn tool_result(id: &str, text: &str) -> Message {
        Message {
            role: Role::Tool,
            content: vec![ContentPart::Text { text: text.into() }],
            tool_calls: vec![],
            tool_call_id: Some(id.into()),
            name: None,
        }
    }

    #[test]
    fn parallel_tool_results_share_one_content_and_take_the_call_name() {
        // OpenAI-dialect tool results carry no name; Gemini requires it and wants every response to
        // a parallel call in ONE content.
        let req = chat(
            "gemini-4-hydrogen",
            vec![
                Message::text(Role::User, "weather in Paris and London?"),
                assistant_calls(vec![], &[("c1", "weather"), ("c2", "time")]),
                tool_result("c1", "15C"),
                tool_result("c2", "noon"),
                Message::text(Role::User, "thanks"),
            ],
        );
        let contents = request_to_gemini(&req)["contents"].clone();
        assert_eq!(contents.as_array().unwrap().len(), 4);
        let calls = &contents[1]["parts"];
        assert_eq!(calls[0]["functionCall"]["id"], "c1");
        assert_eq!(calls[0]["functionCall"]["args"]["city"], "Paris");
        let responses = &contents[2];
        assert_eq!(responses["role"], "user");
        assert_eq!(responses["parts"].as_array().unwrap().len(), 2);
        assert_eq!(responses["parts"][0]["functionResponse"]["name"], "weather");
        assert_eq!(responses["parts"][0]["functionResponse"]["id"], "c1");
        assert_eq!(responses["parts"][1]["functionResponse"]["name"], "time");
        assert_eq!(
            responses["parts"][1]["functionResponse"]["response"]["content"],
            "noon"
        );
        assert_eq!(contents[3]["parts"][0]["text"], "thanks");
    }

    #[test]
    fn thought_signature_round_trips_onto_its_function_call() {
        // Response: the signature rides on the first call; it leaves as tagged redacted reasoning.
        let resp = json!({
            "candidates": [{
                "index": 0,
                "content": { "role": "model", "parts": [
                    { "functionCall": { "id": "c1", "name": "weather", "args": {} },
                      "thoughtSignature": "SIG_A" },
                    { "functionCall": { "id": "c2", "name": "weather", "args": {} } }
                ] },
                "finishReason": "STOP"
            }]
        });
        let collected = collect_chunks(gemini_to_chunks(resp, "gemini-4-carbon"));
        let choice = &collected.choices[0];
        assert_eq!(choice.tool_calls.len(), 2);
        assert_eq!(
            choice.thinking,
            vec![ContentPart::RedactedThinking {
                data: format!("{SIGNATURE_TAG}fc0:SIG_A")
            }]
        );

        // Replay: the collected reasoning goes back on the first call, the second stays unsigned.
        let mut replay = assistant_calls(
            choice.thinking.clone(),
            &[("c1", "weather"), ("c2", "weather")],
        );
        replay.content.push(ContentPart::Text {
            text: "checking".into(),
        });
        let wire = message_to_gemini(&replay, Some(4));
        assert_eq!(wire["parts"][0]["text"], "checking");
        assert!(wire["parts"][0].get("thoughtSignature").is_none());
        assert_eq!(wire["parts"][1]["thoughtSignature"], "SIG_A");
        assert!(wire["parts"][2].get("thoughtSignature").is_none());
    }

    #[test]
    fn unsigned_calls_get_the_documented_placeholder_on_gemini_3_and_later() {
        // A client that dropped reasoning (or history from another model): Gemini 3+ would 400.
        let foreign = ContentPart::Thinking {
            thinking: "claude reasoning".into(),
            signature: Some("anthropic-sig".into()),
        };
        let msg = assistant_calls(vec![foreign], &[("c1", "weather")]);
        for generation in [Some(3), Some(4), None] {
            let wire = message_to_gemini(&msg, generation);
            assert_eq!(wire["parts"].as_array().unwrap().len(), 1);
            assert_eq!(
                wire["parts"][0]["thoughtSignature"],
                SKIP_SIGNATURE_VALIDATION
            );
        }
        // 2.x does not validate signatures; nothing is invented there.
        let wire = message_to_gemini(&msg, Some(2));
        assert!(wire["parts"][0].get("thoughtSignature").is_none());
    }

    #[test]
    fn text_signature_and_thought_parts_map_to_reasoning() {
        let resp = json!({
            "candidates": [{
                "content": { "parts": [
                    { "text": "planning", "thought": true },
                    { "text": "answer", "thoughtSignature": "SIG_T" }
                ] },
                "finishReason": "STOP"
            }]
        });
        let collected = collect_chunks(gemini_to_chunks(resp, "gemini-3.8-flash"));
        let choice = &collected.choices[0];
        // Thought summaries are reasoning, never answer text.
        assert_eq!(choice.text, "answer");
        assert!(
            matches!(&choice.thinking[0], ContentPart::Thinking { thinking, .. } if thinking == "planning")
        );
        assert!(
            matches!(&choice.thinking[1], ContentPart::RedactedThinking { data } if data.ends_with("part:SIG_T"))
        );

        let mut replay = Message::text(Role::Assistant, "answer");
        replay.content.extend(choice.thinking.iter().cloned());
        let wire = message_to_gemini(&replay, Some(3));
        assert_eq!(wire["parts"].as_array().unwrap().len(), 1);
        assert_eq!(wire["parts"][0]["thoughtSignature"], "SIG_T");
    }

    #[test]
    fn streamed_signature_on_an_empty_text_part_is_kept() {
        let mut state = GeminiStreamState::default();
        let chunks = gemini_event_to_chunks(
            &json!({ "candidates": [{ "content": { "parts": [
                { "text": "", "thoughtSignature": "SIG_E" }
            ] }, "finishReason": "STOP" }] }),
            &mut state,
        )
        .unwrap();
        assert!(chunks.iter().any(|c| matches!(c,
            StreamChunk::RedactedThinking { data, .. } if data.ends_with("part:SIG_E"))));
    }

    #[test]
    fn consumer_dialect_fields_are_mapped_or_consumed_not_forwarded() {
        let mut req = chat("gemini-4-neon", vec![Message::text(Role::User, "hi")]);
        req.extra = serde_json::from_value(json!({
            // OpenAI chat SDK
            "stream_options": { "include_usage": true },
            "user": "u-1",
            "parallel_tool_calls": true,
            "seed": 7,
            "presence_penalty": 0.5,
            "response_format": { "type": "json_schema",
                "json_schema": { "name": "x", "schema": { "type": "object", "additionalProperties": false } } },
            // Codex-style Responses
            "store": false,
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": "k",
            "reasoning": { "effort": "medium", "summary": "auto" },
            // Gemini-native: forwarded verbatim
            "safetySettings": [{ "category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE" }],
        }))
        .unwrap();
        let wire = request_to_gemini(&req);
        for dropped in [
            "stream_options",
            "user",
            "parallel_tool_calls",
            "seed",
            "presence_penalty",
            "response_format",
            "store",
            "include",
            "prompt_cache_key",
            "reasoning",
        ] {
            assert!(
                wire.get(dropped).is_none(),
                "{dropped} must not reach Gemini"
            );
        }
        let gen = &wire["generationConfig"];
        assert_eq!(gen["seed"], 7);
        assert_eq!(gen["presencePenalty"], 0.5);
        assert_eq!(gen["responseMimeType"], "application/json");
        assert_eq!(gen["responseJsonSchema"]["additionalProperties"], false);
        assert_eq!(gen["thinkingConfig"]["thinkingLevel"], "medium");
        assert_eq!(gen["thinkingConfig"]["includeThoughts"], true);
        assert!(wire["safetySettings"].is_array());
    }

    #[test]
    fn thinking_uses_levels_from_gemini_3_and_a_native_config_wins() {
        let mut req = chat("gemini-3.8-flash", vec![Message::text(Role::User, "hi")]);
        req.thinking = Some(Thinking::Max);
        let wire = request_to_gemini(&req);
        assert_eq!(
            wire["generationConfig"]["thinkingConfig"],
            json!({ "thinkingLevel": "high" })
        );

        // An unversioned alias gets a budget, which every generation accepts.
        req.model = "gemini-flash-latest".into();
        let wire = request_to_gemini(&req);
        assert_eq!(
            wire["generationConfig"]["thinkingConfig"]["thinkingBudget"],
            24576
        );

        // Anthropic thinking: budget becomes a level, visible thinking asks for summaries.
        let mut anthropic = chat("gemini-4-carbon", vec![Message::text(Role::User, "hi")]);
        anthropic.extra.insert(
            "thinking".into(),
            json!({ "type": "enabled", "budget_tokens": 2048 }),
        );
        let wire = request_to_gemini(&anthropic);
        assert_eq!(
            wire["generationConfig"]["thinkingConfig"],
            json!({ "thinkingLevel": "medium", "includeThoughts": true })
        );
        assert!(wire.get("thinking").is_none());

        anthropic.extra.insert(
            "generationConfig".into(),
            json!({ "thinkingConfig": { "thinkingLevel": "xhigh" } }),
        );
        let wire = request_to_gemini(&anthropic);
        assert_eq!(
            wire["generationConfig"]["thinkingConfig"],
            json!({ "thinkingLevel": "xhigh" })
        );
    }

    #[test]
    fn tools_use_json_schema_parameters() {
        let mut req = chat("gemini-4-hydrogen", vec![Message::text(Role::User, "hi")]);
        req.tools = vec![ToolDef {
            name: "weather".into(),
            description: None,
            parameters: json!({ "type": "object", "additionalProperties": false,
                "$schema": "http://json-schema.org/draft-07/schema#" }),
        }];
        let decl = request_to_gemini(&req)["tools"][0]["functionDeclarations"][0].clone();
        assert_eq!(decl["parametersJsonSchema"]["additionalProperties"], false);
        assert!(decl.get("parameters").is_none());
        assert!(decl.get("description").is_none());
    }

    #[test]
    fn empty_parts_and_contents_are_left_out() {
        let mut empty_assistant = Message::text(Role::Assistant, "");
        empty_assistant.content.push(ContentPart::RedactedThinking {
            data: "foreign".into(),
        });
        let req = chat(
            "gemini-4-hydrogen",
            vec![
                Message::text(Role::User, "hi"),
                empty_assistant,
                Message::text(Role::User, "again"),
            ],
        );
        let contents = request_to_gemini(&req)["contents"].clone();
        assert_eq!(contents.as_array().unwrap().len(), 2);
    }

    #[test]
    fn usage_counts_thoughts_as_output_and_continuation_as_length() {
        let resp = json!({
            "candidates": [{ "content": { "parts": [{ "text": "x" }] }, "finishReason": "CONTINUATION" }],
            "usageMetadata": {
                "promptTokenCount": 10, "toolUsePromptTokenCount": 2, "candidatesTokenCount": 3,
                "thoughtsTokenCount": 20, "cachedContentTokenCount": 4, "totalTokenCount": 35
            }
        });
        let chunks = gemini_to_chunks(resp, "gemini-4-carbon");
        assert!(chunks.iter().any(|c| matches!(
            c,
            StreamChunk::Finish {
                reason: FinishReason::Length,
                ..
            }
        )));
        let usage = chunks.iter().find_map(|c| match c {
            StreamChunk::Usage(u) => Some(*u),
            _ => None,
        });
        let usage = usage.unwrap();
        assert_eq!(usage.prompt_tokens, 12);
        assert_eq!(usage.completion_tokens, 23);
        assert_eq!(usage.total_tokens, 35);
        assert_eq!(usage.cache_read_tokens, 4);
        assert_eq!(
            map_finish_reason("MISSING_THOUGHT_SIGNATURE"),
            FinishReason::Error
        );
    }

    #[test]
    fn server_side_conversation_state_is_unsupported() {
        let mut req = chat("gemini-4-hydrogen", vec![Message::text(Role::User, "hi")]);
        req.extra
            .insert("previous_response_id".into(), json!("resp_1"));
        assert!(matches!(
            ensure_supported(&req, "gemini"),
            Err(ModelError::Unsupported(_))
        ));
        req.extra.insert("previous_response_id".into(), Value::Null);
        assert!(ensure_supported(&req, "gemini").is_ok());
        req.previous_response = Some("resp_1".into());
        assert!(matches!(
            ensure_supported(&req, "gemini"),
            Err(ModelError::Unsupported(_))
        ));
    }

    #[test]
    fn model_generation_parses_versioned_ids_only() {
        assert_eq!(gemini_generation("gemini-2.5-flash"), Some(2));
        assert_eq!(gemini_generation("gemini-3.8-flash"), Some(3));
        assert_eq!(gemini_generation("gemini-4-carbon"), Some(4));
        assert_eq!(gemini_generation("gemini-flash-latest"), None);
        assert_eq!(gemini_generation("tunedModels/my-model"), None);
    }

    #[test]
    fn batch_body_names_the_batch_and_results_are_found() {
        let spec = BatchSpec {
            items: vec![llmleaf_model::BatchItem {
                custom_id: "a".into(),
                request: chat("gemini-4-hydrogen", vec![Message::text(Role::User, "hi")]),
            }],
        };
        let body = batch_request_body(&spec, "gemini-4-hydrogen");
        assert_eq!(body["batch"]["model"], "models/gemini-4-hydrogen");
        assert!(body["batch"]["displayName"].is_string());
        assert_eq!(
            body["batch"]["inputConfig"]["requests"]["requests"][0]["metadata"]["key"],
            "a"
        );

        let op = json!({ "response": { "inlinedResponses": { "inlinedResponses": [{ "metadata": { "key": "a" } }] } } });
        assert_eq!(batch_inlined_responses(&op).unwrap().len(), 1);
        let op =
            json!({ "metadata": { "output": { "inlinedResponses": { "inlinedResponses": [] } } } });
        assert!(batch_inlined_responses(&op).is_some());
    }

    #[test]
    fn builds_contents_and_generation_config() {
        let req = ChatRequest {
            model: "gemini-2.0-flash".into(),
            messages: vec![
                Message::text(Role::System, "be brief"),
                Message::text(Role::User, "hi"),
                Message::text(Role::Assistant, "hello"),
            ],
            max_tokens: Some(256),
            temperature: Some(0.5),
            top_p: None,
            stop: vec![],
            stream: false,
            tools: vec![],
            tool_choice: None,
            thinking: None,
            previous_response: None,
            extra: Default::default(),
        };
        let wire = request_to_gemini(&req);
        assert_eq!(wire["systemInstruction"]["parts"][0]["text"], "be brief");
        assert_eq!(wire["contents"][0]["role"], "user");
        assert_eq!(wire["contents"][1]["role"], "model"); // assistant -> model
        assert_eq!(wire["generationConfig"]["maxOutputTokens"], 256);
        // No thinking requested -> no thinkingConfig.
        assert!(wire["generationConfig"].get("thinkingConfig").is_none());
    }

    #[test]
    fn data_url_image_maps_to_inline_data() {
        let msg = Message {
            role: Role::User,
            content: vec![
                ContentPart::ImageUrl {
                    url: "data:image/jpeg;base64,/9j/4AAQ".into(),
                    detail: None,
                },
                ContentPart::ImageUrl {
                    url: "gs://bucket/cat.png".into(),
                    detail: None,
                },
            ],
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
        };
        let wire = message_to_gemini(&msg, Some(2));
        assert_eq!(
            wire["parts"][0],
            json!({ "inlineData": { "mimeType": "image/jpeg", "data": "/9j/4AAQ" } })
        );
        assert_eq!(
            wire["parts"][1],
            json!({ "fileData": { "fileUri": "gs://bucket/cat.png" } })
        );
    }

    #[test]
    fn maps_inline_audio_to_gemini_inline_data() {
        let req = ChatRequest {
            model: "gemini-2.5-flash".into(),
            messages: vec![Message {
                role: Role::User,
                content: vec![ContentPart::InputAudio {
                    data: "UklGRg==".into(),
                    format: "wav".into(),
                }],
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
            }],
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
        };
        assert!(ensure_supported(&req, "gemini").is_ok());
        assert_eq!(
            request_to_gemini(&req)["contents"][0]["parts"][0],
            json!({
                "inlineData": { "mimeType": "audio/wav", "data": "UklGRg==" }
            })
        );
    }

    #[test]
    fn rejects_unknown_inline_audio_format_before_transport() {
        let mut req = ChatRequest {
            model: "gemini-2.5-flash".into(),
            messages: vec![Message::text(Role::User, "hi")],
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
        };
        req.messages[0].content = vec![ContentPart::InputAudio {
            data: "AAAA".into(),
            format: "opus".into(),
        }];
        assert!(matches!(
            ensure_supported(&req, "gemini"),
            Err(ModelError::Unsupported(message)) if message.contains("opus")
        ));
    }

    #[test]
    fn thinking_sets_thinking_budget() {
        let req = ChatRequest {
            model: "gemini-2.5-flash".into(),
            messages: vec![Message::text(Role::User, "hi")],
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: vec![],
            stream: false,
            tools: vec![],
            tool_choice: None,
            thinking: Some(llmleaf_model::Thinking::Max),
            previous_response: None,
            extra: Default::default(),
        };
        let wire = request_to_gemini(&req);
        // 2.x takes a budget; the top rung is clamped to the range every 2.5 model accepts.
        assert_eq!(
            wire["generationConfig"]["thinkingConfig"]["thinkingBudget"],
            24576
        );
    }

    #[test]
    fn parses_candidate_text_and_usage() {
        let resp = json!({
            "candidates": [{
                "index": 0,
                "content": { "role": "model", "parts": [{ "text": "hello" }] },
                "finishReason": "STOP"
            }],
            "usageMetadata": { "promptTokenCount": 4, "candidatesTokenCount": 1, "totalTokenCount": 5 }
        });
        let chunks = gemini_to_chunks(resp, "gemini-2.0-flash");
        assert!(matches!(&chunks[1], StreamChunk::Content { delta, .. } if delta == "hello"));
        assert!(matches!(
            chunks[2],
            StreamChunk::Finish {
                reason: FinishReason::Stop,
                ..
            }
        ));
        assert!(matches!(chunks[3], StreamChunk::Usage(u) if u.total_tokens == 5));
    }

    #[test]
    fn function_call_sets_tool_finish() {
        let resp = json!({
            "candidates": [{
                "index": 0,
                "content": { "role": "model", "parts": [{ "functionCall": { "name": "get_weather", "args": { "city": "Paris" } } }] },
                "finishReason": "STOP"
            }]
        });
        let chunks = gemini_to_chunks(resp, "gemini-2.0-flash");
        match &chunks[1] {
            StreamChunk::ToolCall { call, .. } => {
                assert_eq!(call.name.as_deref(), Some("get_weather"))
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
        assert!(matches!(
            chunks[2],
            StreamChunk::Finish {
                reason: FinishReason::ToolCalls,
                ..
            }
        ));
    }

    #[test]
    fn stream_events_emit_tool_call_before_terminal_usage() {
        let mut state = GeminiStreamState {
            fallback_model: "gemini-2.0-flash".into(),
            ..Default::default()
        };
        let first = gemini_event_to_chunks(
            &json!({
                "responseId": "r1",
                "modelVersion": "gemini-2.0-flash-001",
                "candidates": [{
                    "index": 0,
                    "content": { "parts": [{
                        "functionCall": { "id": "call_1", "name": "weather", "args": { "city": "Paris" } }
                    }] }
                }]
            }),
            &mut state,
        )
        .unwrap();
        assert!(matches!(&first[0], StreamChunk::Start { id, .. } if id == "r1"));
        assert!(matches!(&first[1], StreamChunk::ToolCall { call, .. }
            if call.id.as_deref() == Some("call_1") && call.arguments.as_deref() == Some("{\"city\":\"Paris\"}")));

        let terminal = gemini_event_to_chunks(
            &json!({
                "candidates": [{ "index": 0, "finishReason": "STOP" }],
                "usageMetadata": {
                    "promptTokenCount": 4,
                    "candidatesTokenCount": 3,
                    "totalTokenCount": 7
                }
            }),
            &mut state,
        )
        .unwrap();
        assert!(matches!(
            terminal[0],
            StreamChunk::Finish {
                reason: FinishReason::ToolCalls,
                ..
            }
        ));
        assert!(matches!(terminal[1], StreamChunk::Usage(usage) if usage.total_tokens == 7));
    }

    #[test]
    fn builds_batch_embed_requests() {
        let req = EmbeddingRequest {
            model: "text-embedding-004".into(),
            input: vec!["hello".into(), "world".into()],
            dimensions: Some(256),
            encoding_format: None,
            extra: Default::default(),
        };
        let wire = embedding_request_to_gemini(&req, Some("RETRIEVAL_DOCUMENT"));
        // One request per input, in order, each carrying the `models/` prefix and the part text.
        assert_eq!(wire["requests"][0]["model"], "models/text-embedding-004");
        assert_eq!(wire["requests"][0]["content"]["parts"][0]["text"], "hello");
        assert_eq!(wire["requests"][1]["content"]["parts"][0]["text"], "world");
        assert_eq!(wire["requests"][0]["outputDimensionality"], 256);
        assert_eq!(wire["requests"][0]["taskType"], "RETRIEVAL_DOCUMENT");
        // taskType is omitted entirely when the operator did not configure one.
        let bare = embedding_request_to_gemini(&req, None);
        assert!(bare["requests"][0].get("taskType").is_none());
    }

    #[test]
    fn parses_batch_embeddings_in_order() {
        let resp = json!({
            "embeddings": [
                { "values": [0.1, 0.2, 0.3] },
                { "values": [0.4, 0.5] }
            ]
        });
        let out = gemini_to_embeddings(resp, "text-embedding-004");
        assert_eq!(out.model, "text-embedding-004");
        assert_eq!(out.embeddings[0].index, 0);
        assert_eq!(out.embeddings[1].index, 1);
        assert_eq!(out.embeddings[0].vector.len(), 3);
        assert!((out.embeddings[1].vector[0] - 0.4).abs() < 1e-6);
        // batchEmbedContents reports no usage.
        assert_eq!(out.usage, Usage::default());
    }

    #[test]
    fn batch_handle_maps_lro_state_and_stats() {
        // State strings use JOB_STATE_*; counts may be JSON strings; the name keeps the id past
        // "batches/".
        let lro = json!({
            "name": "batches/abc123",
            "metadata": {
                "state": "JOB_STATE_RUNNING",
                "batchStats": {
                    "requestCount": "10",
                    "successfulRequestCount": 4,
                    "failedRequestCount": "1",
                    "pendingRequestCount": 5
                }
            }
        });
        let h = gemini_batch_to_handle(&lro);
        assert_eq!(h.id, "abc123");
        assert_eq!(h.status, BatchStatus::InProgress);
        assert_eq!(h.counts.total, 10);
        assert_eq!(h.counts.succeeded, 4);
        assert_eq!(h.counts.errored, 1);
        assert_eq!(h.counts.processing, 5);
        // The schema's BATCH_STATE_* prefix is tolerated too.
        assert_eq!(
            map_gemini_batch_state("BATCH_STATE_SUCCEEDED"),
            BatchStatus::Completed
        );
        assert_eq!(
            map_gemini_batch_state("JOB_STATE_CANCELLED"),
            BatchStatus::Canceled
        );
    }

    #[test]
    fn inline_result_maps_response_and_error() {
        let ok = json!({
            "metadata": { "key": "a" },
            "response": { "candidates": [{ "content": { "parts": [{ "text": "hi" }] } }] }
        });
        let r = gemini_inline_result(&ok).unwrap();
        assert_eq!(r.custom_id, "a");
        match r.outcome {
            BatchOutcome::Succeeded(resp) => assert_eq!(resp.choices[0].text, "hi"),
            other => panic!("expected success, got {other:?}"),
        }

        let err = json!({ "metadata": { "key": "b" }, "error": { "message": "boom" } });
        let r = gemini_inline_result(&err).unwrap();
        assert!(matches!(r.outcome, BatchOutcome::Errored { .. }));

        // No key → skipped.
        assert!(gemini_inline_result(&json!({ "response": {} })).is_none());
    }

    /// A provider over a fake upstream that records every URL it is sent and answers `body`.
    fn recording(body: Value) -> (GeminiProvider, Arc<std::sync::Mutex<Vec<String>>>) {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = seen.clone();
        let http = crate::fake::FakeHttpTransport::new(move |req| {
            log.lock().unwrap().push(req.url.clone());
            Ok(crate::fake::FakeResponse::ok_json(&body))
        });
        let transports = Transports {
            http: Arc::new(http),
            realtime: Arc::new(crate::fake::FakeRealtimeTransport::scripted(Vec::new())),
        };
        (GeminiProvider::new(&transports), seen)
    }

    #[tokio::test]
    async fn model_id_stays_one_path_segment() {
        let (p, seen) = recording(json!({ "candidates": [] }));
        let cx = ProviderCx::default();
        // Streaming upstream is the default, so the method is `streamGenerateContent`.
        let req = &mut chat("gemini-2.5-pro", vec![Message::text(Role::User, "hi")]);
        let _stream = p.chat(req.clone(), &cx).await.unwrap();
        // The reported attack: a wildcard allow-list admits this id, and URL normalization used to
        // turn it into `/models/gemini-2.5-pro`.
        req.model = "gem/gemini-2.0-flash/../gemini-2.5-pro".into();
        let _stream = p.chat(req.clone(), &cx).await.unwrap();
        req.model = "gemini-2.5-pro:countTokens?alt=x#".into();
        let _stream = p.chat(req.clone(), &cx).await.unwrap();
        assert_eq!(
            *seen.lock().unwrap(),
            [
                format!("{DEFAULT_ENDPOINT}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"),
                format!(
                    "{DEFAULT_ENDPOINT}/models/gem%2Fgemini-2.0-flash%2F..%2Fgemini-2.5-pro:streamGenerateContent?alt=sse"
                ),
                format!(
                    "{DEFAULT_ENDPOINT}/models/gemini-2.5-pro%3AcountTokens%3Falt%3Dx%23:streamGenerateContent?alt=sse"
                ),
            ]
        );
        for bad in ["..", ".", "", "gemini\x00"] {
            req.model = bad.into();
            assert!(
                matches!(
                    p.chat(req.clone(), &cx).await,
                    Err(ModelError::InvalidRequest(_))
                ),
                "{bad:?}"
            );
        }
        assert_eq!(seen.lock().unwrap().len(), 3, "a refused id sends nothing");
    }

    #[tokio::test]
    async fn batch_ids_stay_inside_the_batches_collection() {
        let (p, seen) = recording(json!({ "name": "batches/abc" }));
        let cx = ProviderCx::default();
        // The bare id llmleaf hands out and Gemini's full resource name address the same batch.
        assert_eq!(p.batch_retrieve("abc", &cx).await.unwrap().id, "abc");
        p.batch_retrieve("batches/abc", &cx).await.unwrap();
        p.batch_cancel("abc", &cx).await.unwrap();
        p.batch_retrieve("../models/x?y#", &cx).await.unwrap();
        assert_eq!(
            *seen.lock().unwrap(),
            [
                format!("{DEFAULT_ENDPOINT}/batches/abc"),
                format!("{DEFAULT_ENDPOINT}/batches/abc"),
                format!("{DEFAULT_ENDPOINT}/batches/abc:cancel"),
                format!("{DEFAULT_ENDPOINT}/batches/..%2Fmodels%2Fx%3Fy%23"),
            ]
        );
        for bad in ["..", "batches/..", "batches/", "", "a\x1fb"] {
            assert!(matches!(
                p.batch_retrieve(bad, &cx).await,
                Err(ModelError::InvalidRequest(_))
            ));
            assert!(matches!(
                p.batch_cancel(bad, &cx).await,
                Err(ModelError::InvalidRequest(_))
            ));
            assert!(matches!(
                p.batch_results(bad, &cx).await,
                Err(ModelError::InvalidRequest(_))
            ));
        }
        assert_eq!(seen.lock().unwrap().len(), 4);
    }

    #[tokio::test]
    async fn consumer_cached_content_is_refused_before_any_request() {
        let (p, seen) = recording(json!({ "candidates": [] }));
        for key in ["cachedContent", "cached_content"] {
            let mut req = chat("gemini-2.5-pro", vec![Message::text(Role::User, "hi")]);
            req.stream = false;
            req.extra
                .insert(key.into(), json!("cachedContents/another-tenant"));
            assert!(matches!(
                ensure_supported(&req, "gemini"),
                Err(ModelError::InvalidRequest(_))
            ));
            assert!(matches!(
                p.chat(req, &ProviderCx::default()).await,
                Err(ModelError::InvalidRequest(_))
            ));
        }
        assert!(seen.lock().unwrap().is_empty());
        // Other native fields still ride through.
        let mut req = chat("gemini-2.5-pro", vec![Message::text(Role::User, "hi")]);
        req.extra.insert("safetySettings".into(), json!([]));
        assert!(ensure_supported(&req, "gemini").is_ok());
        assert_eq!(request_to_gemini(&req)["safetySettings"], json!([]));
    }
}
