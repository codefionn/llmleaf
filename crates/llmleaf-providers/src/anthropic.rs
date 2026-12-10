//! Anthropic Messages API provider.
//!
//! Its wire format is its own (decision filter: a provider quirk lives in the provider): `system` is
//! a top-level field (not a message), content is a list of typed blocks, auth is the `x-api-key`
//! header plus a required `anthropic-version`, and `max_tokens` is mandatory. All of that is mapped
//! here so the core stays dialect-free.
//!
//! Extended thinking is one more quirk handled here. When the canonical request carries a `thinking`
//! effort, it maps to a `thinking: { type: "enabled", budget_tokens }` block, or on Claude 4.6 and later
//! to `thinking: { type: "adaptive" }` plus `output_config.effort` ([`ThinkingStyle`]: newer models
//! reject `budget_tokens`). Anthropic counts thinking
//! tokens toward `max_tokens` and *requires* `budget_tokens < max_tokens`, so the wire `max_tokens` is
//! raised to the caller's requested response room plus the budget (translating two canonical intents —
//! response cap and thinking budget — onto Anthropic's single combined cap). Anthropic also rejects
//! `temperature`/`top_p` alongside thinking, so both are omitted from the wire when thinking is on.
//! These adjustments apply only when the caller opts in via `thinking`; a request without it is mapped
//! verbatim (no silent mutation — principle 7).
//!
//! `max_tokens` is mandatory on the wire but optional canonically. A request that leaves it unset gets
//! [`DEFAULT_MAX_TOKENS`] of response room on a Claude generation whose output limit is known, and
//! [`FALLBACK_MAX_TOKENS`] otherwise. A Claude id newer than the newest known generation, or with no
//! version in it, is mapped like the newest known one ([`LATEST_KNOWN_GENERATION`]). The total, thinking headroom included, is clamped to that limit.
//! A caller that wants a tighter cap sets `max_tokens` itself.
//!
//! Two more dialect mappings live here. A replayed thinking block is bound to the conversation it
//! came from, and the default for a changed conversation is a 400, so requests ask Anthropic to drop
//! such blocks instead ([`bind_thinking_blocks`]). And a JSON-schema structured-output request in
//! another dialect's shape (Responses `text.format`, chat `response_format`) becomes
//! `output_config.format`, without the schema keywords Anthropic rejects
//! ([`structured_output_format`]).
//!
//! Prompt caching is another such quirk and stays here too. It is opt-in per provider instance via
//! `settings = { prompt_cache = ... }` (config is the base — principle 6); when unset the wire request
//! is left untouched (no silent mutation — principle 7). When enabled, `cache_control` breakpoints are
//! stamped onto the stable prefix (the `system` block — which also caches the `tools` rendered before
//! it — or the tool list when there is no system) and onto the running conversation, so repeat
//! requests read the prefix from Anthropic's cache instead of re-billing it. The cache lifetime
//! defaults to Anthropic's own 5-minute window and can be extended to 1 hour ([`CacheTtl`]).

use async_trait::async_trait;
use futures::stream;
use llmleaf_model::{
    collect_chunks, BatchCounts, BatchHandle, BatchOutcome, BatchResult, BatchResultStream,
    BatchSpec, BatchStatus, ChatRequest, ContentPart, FinishReason, Message, Modality, ModelError,
    ModelInfo, ResponseStream, Role, StreamChunk, Thinking, ToolCallDelta, ToolChoice, Usage,
};
use llmleaf_provider::{
    refuse_previous_response, OAuthDefaults, OAuthRequestFormat, Provider, ProviderCx,
};
use serde_json::{json, Map, Value};

use std::sync::Arc;

use crate::batch::jsonl_result_stream;
use crate::http::{json_sse_to_stream, post_json, send_checked};
use crate::transport::{path_segment, HttpRequest, HttpTransport, Transports};

const DEFAULT_ENDPOINT: &str = "https://api.anthropic.com";
const DEFAULT_VERSION: &str = "2023-06-01";
/// Anthropic requires `max_tokens`. When the canonical request leaves it unset the cap defaults to
/// this much response room on a Claude model whose output limit is known (see [`output_limit`]), so
/// an unset cap means "let the model finish", not "truncate at a few thousand tokens". Thinking counts
/// toward the cap, so a small default cuts a turn off before any visible text.
const DEFAULT_MAX_TOKENS: u32 = 64_000;
/// The default for an id that does not parse as a known Claude generation (Claude 3 naming, or a
/// non-Claude model behind an Anthropic-compatible endpoint). Its limit is unknown, and a cap above
/// the limit is a 400, so this stays at the lowest limit any Messages model has had.
const FALLBACK_MAX_TOKENS: u32 = 4096;
const THRESHOLD_COMPACTION_BETA: &str = "compact-2026-01-12";
const ON_DEMAND_COMPACTION_BETA: &str = "compact-2026-09-04";
/// Lets a request set `thinking.block_binding` (see [`bind_thinking_blocks`]).
const THINKING_BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";

/// The `anthropic-beta` values one wire body needs: its compaction betas plus the thinking-binding
/// beta when the body sets `thinking.block_binding`.
fn request_betas(req: &ChatRequest, body: &Value) -> Vec<&'static str> {
    let mut betas: Vec<&'static str> = compaction_beta(req)
        .into_iter()
        .flat_map(|beta| beta.split(','))
        .collect();
    if body.pointer("/thinking/block_binding").is_some() {
        betas.push(THINKING_BINDING_BETA);
    }
    betas
}

fn compaction_beta(req: &ChatRequest) -> Option<&'static str> {
    let on_demand = req.extra.contains_key("compaction")
        || req.messages.iter().flat_map(|m| &m.content).any(|part| {
            matches!(
                part,
                ContentPart::Compaction {
                    signature: Some(_),
                    ..
                }
            )
        });
    let threshold = req
        .extra
        .get("context_management")
        .and_then(|v| v.get("edits"))
        .and_then(Value::as_array)
        .is_some_and(|edits| {
            edits
                .iter()
                .any(|e| e.get("type").and_then(Value::as_str) == Some("compact_20260112"))
        })
        || req.messages.iter().flat_map(|m| &m.content).any(|part| {
            matches!(
                part,
                ContentPart::Compaction {
                    signature: None,
                    ..
                }
            )
        });
    match (on_demand, threshold) {
        (true, true) => Some("compact-2026-09-04,compact-2026-01-12"),
        (true, false) => Some(ON_DEMAND_COMPACTION_BETA),
        (false, true) => Some(THRESHOLD_COMPACTION_BETA),
        (false, false) => None,
    }
}

fn validate_compaction(req: &ChatRequest) -> Result<(), ModelError> {
    if req.messages.iter().flat_map(|m| &m.content).any(|part| {
        matches!(
            part,
            ContentPart::Compaction {
                encrypted_content: Some(_),
                ..
            }
        )
    }) {
        return Err(ModelError::Unsupported(
            "Anthropic cannot replay an encrypted compaction block from another provider".into(),
        ));
    }
    if req.extra.contains_key("compaction") && req.extra.contains_key("context_management") {
        return Err(ModelError::Mapping(
            "Anthropic compaction and context_management cannot be combined".into(),
        ));
    }
    Ok(())
}

pub struct AnthropicProvider {
    http: Arc<dyn HttpTransport>,
}

impl AnthropicProvider {
    pub fn new(transports: &Transports) -> Self {
        AnthropicProvider {
            http: transports.http.clone(),
        }
    }

    /// The base endpoint for this instance (config override or Anthropic's default), trailing slash
    /// trimmed.
    fn endpoint(&self, cx: &ProviderCx) -> String {
        cx.endpoint
            .as_deref()
            .unwrap_or(DEFAULT_ENDPOINT)
            .trim_end_matches('/')
            .to_string()
    }

    /// Apply Anthropic's auth: the required `anthropic-version` header plus the `x-api-key` credential.
    /// Shared by chat and batch so they authenticate identically.
    fn auth(&self, req: HttpRequest, cx: &ProviderCx) -> HttpRequest {
        let version = cx
            .setting_str("anthropic_version")
            .unwrap_or(DEFAULT_VERSION);
        with_credential(req.header("anthropic-version", version), cx)
    }
}

/// Attach the credential: a static API key rides `x-api-key`; an OAuth access token from workload
/// identity federation (`[providers.oauth]`) goes as `Authorization: Bearer` with no `x-api-key`.
fn with_credential(req: HttpRequest, cx: &ProviderCx) -> HttpRequest {
    match &cx.credential {
        Some(token) if cx.uses_oauth() => req.bearer(token),
        Some(key) => req.header("x-api-key", key),
        None => req,
    }
}

#[async_trait]
impl Provider for AnthropicProvider {
    fn name(&self) -> &str {
        "anthropic"
    }

    /// Workload identity federation: the Claude API trades an external identity token (the
    /// RFC 7523 `jwt_bearer` grant, JSON body) for a short-lived bearer at `{endpoint}/v1/oauth/token`.
    /// The federation rule fixes the scope, so none is requested.
    fn oauth_defaults(&self, cx: &ProviderCx) -> Option<OAuthDefaults> {
        Some(OAuthDefaults {
            token_url: Some(format!("{}/v1/oauth/token", self.endpoint(cx))),
            scope: None,
            client_auth: None,
            request_format: Some(OAuthRequestFormat::Json),
        })
    }

    /// Enumerate Anthropic's catalog via `GET /v1/models` (the same `x-api-key` + `anthropic-version`
    /// auth as chat). The catalog is LLM-only and carries no pricing, so only id/display_name and the
    /// optional `max_input_tokens`/`max_tokens` map across; everything else is enhanced downstream.
    async fn models(&self, cx: &ProviderCx) -> Result<Vec<ModelInfo>, ModelError> {
        // `?limit=1000` returns the whole catalog in one shot (well under the cursor-paginated cap).
        let url = format!("{}/v1/models?limit=1000", self.endpoint(cx));
        let req = self
            .auth(HttpRequest::get(&url), cx)
            .header("anthropic-beta", ON_DEMAND_COMPACTION_BETA);
        let value = post_json(&*self.http, req).await?;
        let models = value
            .get("data")
            .and_then(Value::as_array)
            .map(|items| items.iter().filter_map(anthropic_model_to_info).collect())
            .unwrap_or_default();
        Ok(models)
    }

    async fn chat(&self, req: ChatRequest, cx: &ProviderCx) -> Result<ResponseStream, ModelError> {
        validate_compaction(&req)?;
        validate_foreign_fields(&req)?;
        if req.has_input_audio() {
            return Err(ModelError::Unsupported(
                "provider 'anthropic' does not support audio input in chat".into(),
            ));
        }
        let endpoint = cx
            .endpoint
            .as_deref()
            .unwrap_or(DEFAULT_ENDPOINT)
            .trim_end_matches('/');
        let url = format!("{endpoint}/v1/messages");
        let version = cx
            .setting_str("anthropic_version")
            .unwrap_or(DEFAULT_VERSION);
        let use_stream = cx.use_upstream_streaming(req.stream, true);
        let mut body = request_to_anthropic(&req, prompt_cache(cx));
        body["stream"] = json!(use_stream);

        let betas = request_betas(&req, &body);
        let mut http_req = HttpRequest::post(&url)
            .header("anthropic-version", version)
            .json(body);
        if !betas.is_empty() {
            http_req = http_req.header("anthropic-beta", betas.join(","));
        }
        let http_req = with_credential(http_req, cx);

        if use_stream {
            let resp = send_checked(&*self.http, http_req).await?;
            Ok(anthropic_sse_to_stream(resp.body, req.model.clone()))
        } else {
            let value = post_json(&*self.http, http_req).await?;
            Ok(Box::pin(stream::iter(
                anthropic_to_chunks(value, &req.model).into_iter().map(Ok),
            )))
        }
    }

    /// Submit a Message Batch. Anthropic takes the requests *inline* (no file step), so each canonical
    /// item maps through the very same [`request_to_anthropic`] the live `chat` path uses, wrapped as
    /// `{ custom_id, params }`. The whole submission completes in one call — nothing is held after.
    async fn batch_create(
        &self,
        req: BatchSpec,
        cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        for item in &req.items {
            validate_compaction(&item.request)?;
            validate_foreign_fields(&item.request)?;
        }
        if req.items.iter().any(|item| item.request.has_input_audio()) {
            return Err(ModelError::Unsupported(
                "provider 'anthropic' does not support audio input in chat batches".into(),
            ));
        }
        let url = format!("{}/v1/messages/batches", self.endpoint(cx));
        let cache = prompt_cache(cx);
        let mut betas: Vec<&str> = Vec::new();
        let requests: Vec<Value> = req
            .items
            .iter()
            .map(|item| {
                let params = request_to_anthropic(&item.request, cache);
                betas.extend(request_betas(&item.request, &params));
                json!({
                    "custom_id": item.custom_id,
                    "params": params,
                })
            })
            .collect();
        betas.sort_unstable();
        betas.dedup();
        let mut req = self.auth(
            HttpRequest::post(&url).json(json!({ "requests": requests })),
            cx,
        );
        if !betas.is_empty() {
            req = req.header("anthropic-beta", betas.join(","));
        }
        let value = post_json(&*self.http, req).await?;
        Ok(anthropic_batch_to_handle(&value))
    }

    async fn batch_retrieve(
        &self,
        upstream_id: &str,
        cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        let url = format!(
            "{}/v1/messages/batches/{}",
            self.endpoint(cx),
            path_segment("batch id", upstream_id)?
        );
        let req = self.auth(HttpRequest::get(&url), cx);
        let value = post_json(&*self.http, req).await?;
        Ok(anthropic_batch_to_handle(&value))
    }

    async fn batch_cancel(
        &self,
        upstream_id: &str,
        cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        let url = format!(
            "{}/v1/messages/batches/{}/cancel",
            self.endpoint(cx),
            path_segment("batch id", upstream_id)?
        );
        let req = self.auth(HttpRequest::post(&url), cx);
        let value = post_json(&*self.http, req).await?;
        Ok(anthropic_batch_to_handle(&value))
    }

    /// Stream a batch's results. Anthropic exposes them as JSONL at `…/results`; each line maps to a
    /// canonical [`BatchResult`] by [`anthropic_result_line`].
    async fn batch_results(
        &self,
        upstream_id: &str,
        cx: &ProviderCx,
    ) -> Result<BatchResultStream, ModelError> {
        let url = format!(
            "{}/v1/messages/batches/{}/results",
            self.endpoint(cx),
            path_segment("batch id", upstream_id)?
        );
        let req = self.auth(HttpRequest::get(&url), cx);
        let resp = send_checked(&*self.http, req).await?;
        Ok(jsonl_result_stream(resp.body, anthropic_result_line))
    }
}

/// Canonical request → Anthropic Messages JSON. `cache`, when set, threads the configured prompt-cache
/// TTL through so the stable prefix and the running conversation get `cache_control` breakpoints.
fn request_to_anthropic(req: &ChatRequest, cache: Option<CacheTtl>) -> Value {
    let mut obj = Map::new();
    obj.insert("model".into(), json!(req.model));

    // Extended thinking maps the canonical ladder to a token budget. Anthropic counts thinking tokens
    // toward `max_tokens` and *requires* `budget_tokens < max_tokens`, so raise the cap to fit the
    // budget on top of the response room the caller asked for. With thinking on, Anthropic also rejects
    // `temperature`/`top_p` — both are omitted below. Opt-in via `thinking`; a documented dialect
    // mapping, not silent magic (principle 7). Claude 4.6 and later reject `budget_tokens` and take
    // adaptive thinking plus an effort instead; their thinking still counts toward `max_tokens`, so the
    // budget stays as headroom on the cap.
    //
    // An unset cap defaults to generous response room rather than a small constant: a low default
    // truncates long answers and large tool arguments, and with thinking on it can be spent entirely
    // on thinking. Where the model's output limit is known the total is clamped to it (a cap above the
    // limit is a 400), and a budget-style thinking budget is kept strictly below the cap.
    let generation = claude_generation(&req.model);
    let limit = generation.and_then(output_limit);
    let thinking_style = ThinkingStyle::for_generation(generation);
    let reasoning = foreign_reasoning(&req.extra);
    let thinking = req.thinking.or(reasoning.effort);
    let tool_choice = tool_choice_for_model(req.tool_choice.as_ref(), &req.model, generation);
    // Manual (budget) thinking rejects a forced tool choice with a 400. A forced call skips thinking
    // on the models that accept both (the response opens with the tool call), so the forced call wins
    // here too and the budget is left off.
    let forced_tool = matches!(
        tool_choice,
        Some(ToolChoice::Required | ToolChoice::Named(_))
    );
    let thinking = thinking.filter(|_| !(forced_tool && thinking_style == ThinkingStyle::Budget));
    let mut thinking_budget = thinking.map(crate::thinking::budget_tokens);
    let default_max = limit.map_or(FALLBACK_MAX_TOKENS, |l| l.min(DEFAULT_MAX_TOKENS));
    let effective_max = req.max_tokens.unwrap_or(default_max);
    let mut max_tokens = match thinking_budget {
        Some(budget) => effective_max.saturating_add(budget),
        None => effective_max,
    };
    if let Some(limit) = limit {
        max_tokens = max_tokens.min(limit);
        thinking_budget = thinking_budget.map(|b| b.min(max_tokens.saturating_sub(1)));
    }
    obj.insert("max_tokens".into(), json!(max_tokens));

    // System messages are hoisted to the top-level `system` field, concatenated.
    let system: String = req
        .messages
        .iter()
        .filter(|m| m.role == Role::System)
        .map(|m| m.text_content())
        .collect::<Vec<_>>()
        .join("\n\n");
    let has_system = !system.is_empty();
    if has_system {
        // Cache the stable prefix. A breakpoint on the `system` block also caches `tools` (which
        // Anthropic renders before `system`), so this one marker covers both. Attaching `cache_control`
        // requires emitting `system` as a one-element block list rather than a bare string.
        let system_value = match cache {
            Some(ttl) => {
                json!([{ "type": "text", "text": system, "cache_control": ttl.control() }])
            }
            None => json!(system),
        };
        obj.insert("system".into(), system_value);
    }

    let mut messages: Vec<Value> = Vec::new();
    let mut previous_was_tool = false;
    for m in req.messages.iter().filter(|m| m.role != Role::System) {
        let mut mapped = message_to_anthropic(m, generation.is_some());
        let blocks = mapped["content"].as_array().map_or(0, Vec::len);
        // A message left with no blocks (its only content was an unsigned thinking block or empty
        // text) is invalid on its own, so it goes too.
        if blocks == 0 {
            continue;
        }
        // The chat dialects send one `tool` message per call. Anthropic wants the results of one
        // assistant turn together in a single user message; split across several, the model learns
        // to stop making parallel calls. So consecutive tool results share one user message.
        let is_tool = m.role == Role::Tool;
        if is_tool && previous_was_tool {
            if let (Some(last), Some(new)) = (
                messages
                    .last_mut()
                    .and_then(|l| l["content"].as_array_mut()),
                mapped["content"].as_array_mut(),
            ) {
                last.append(new);
                continue;
            }
        }
        previous_was_tool = is_tool;
        messages.push(mapped);
    }
    // Cache the running conversation: with the breakpoint on the final content block, the whole message
    // prefix is a cache read on the next turn (the standard multi-turn caching pattern).
    if let Some(ttl) = cache {
        mark_last_message(&mut messages, ttl);
    }
    obj.insert("messages".into(), json!(messages));

    // Anthropic rejects sampling params when extended thinking is enabled; omit them in that case.
    // Newer models restrict them further ([`SamplingParams`]).
    let sampling = SamplingParams::for_generation(generation);
    if thinking_budget.is_none() && sampling != SamplingParams::Rejected {
        if let Some(v) = req.temperature {
            obj.insert("temperature".into(), json!(v));
        }
        if let Some(v) = req.top_p {
            if !(sampling == SamplingParams::OneOf && req.temperature.is_some()) {
                obj.insert("top_p".into(), json!(v));
            }
        }
    }
    if !req.stop.is_empty() {
        obj.insert("stop_sequences".into(), json!(req.stop));
    }
    if !req.tools.is_empty() {
        let mut tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                })
            })
            .collect();
        // With no system prompt to carry the prefix breakpoint, cache the (otherwise stable) tool list
        // directly by marking its last entry; with a system prompt the breakpoint there already covers
        // the tools, so they need no separate marker.
        if let Some(ttl) = cache {
            if !has_system {
                if let Some(last) = tools.last_mut().and_then(Value::as_object_mut) {
                    last.insert("cache_control".into(), ttl.control());
                }
            }
        }
        obj.insert("tools".into(), json!(tools));
    }
    if let Some(tc) = &tool_choice {
        obj.insert(
            "tool_choice".into(),
            match tc {
                ToolChoice::Auto => json!({ "type": "auto" }),
                ToolChoice::None => json!({ "type": "none" }),
                ToolChoice::Required => json!({ "type": "any" }),
                ToolChoice::Named(name) => json!({ "type": "tool", "name": name }),
            },
        );
    }
    // The chat and Responses `parallel_tool_calls: false` is Anthropic's `disable_parallel_tool_use`,
    // which rides on `tool_choice` (`auto` when the caller set none). `none` takes no such flag.
    if req.extra.get("parallel_tool_calls") == Some(&Value::Bool(false)) && !req.tools.is_empty() {
        let choice = obj
            .entry("tool_choice")
            .or_insert_with(|| json!({ "type": "auto" }));
        if choice["type"] != "none" {
            choice["disable_parallel_tool_use"] = json!(true);
        }
    }
    if let (Some(t), Some(budget)) = (thinking, thinking_budget) {
        match thinking_style {
            ThinkingStyle::Adaptive { xhigh } => {
                let mut config = json!({ "type": "adaptive" });
                // Responses `reasoning.summary` asks to see the reasoning. From Claude 4.7 on the
                // thinking text is omitted unless `display` says otherwise.
                if reasoning.summary {
                    config["display"] = json!("summarized");
                }
                obj.insert("thinking".into(), config);
                obj.insert(
                    "output_config".into(),
                    json!({ "effort": adaptive_effort(t, xhigh) }),
                );
            }
            ThinkingStyle::Budget => {
                obj.insert(
                    "thinking".into(),
                    json!({ "type": "enabled", "budget_tokens": budget }),
                );
            }
        }
    }
    bind_thinking_blocks(&mut obj, req, thinking, generation);
    if let Some(metadata) = foreign_metadata(&req.extra) {
        obj.insert("metadata".into(), metadata);
    }
    if let Some(format) = structured_output_format(&req.extra) {
        let config = obj
            .entry("output_config")
            .or_insert_with(|| json!({}))
            .as_object_mut();
        if let Some(config) = config {
            config.insert("format".into(), format);
        }
    }
    for (k, v) in &req.extra {
        // The other dialects' fields that were mapped above, or that ask for what Anthropic already
        // does. Anthropic rejects them verbatim (`text: Extra inputs are not permitted`).
        if foreign_field_handled(k, v) {
            continue;
        }
        // Claude 4.7 and later take no sampling parameters at all (see [`SamplingParams`]).
        if k == "top_k" && sampling == SamplingParams::Rejected {
            continue;
        }
        match (obj.get_mut(k), v) {
            // A caller's own `output_config` (a structured-output `format`, an explicit `effort`) is
            // merged over the mapped effort rather than dropped.
            (Some(Value::Object(ours)), Value::Object(theirs)) if k == "output_config" => {
                for (field, value) in theirs {
                    ours.insert(field.clone(), value.clone());
                }
            }
            (Some(_), _) => {}
            (None, _) => {
                obj.insert(k.clone(), v.clone());
            }
        }
    }
    Value::Object(obj)
}

/// Ask Anthropic to drop a replayed thinking block whose conversation changed, where the default is
/// a 400. From Claude Fable 5.2 on (and on newer accounts from Opus 5.5) a thinking block is bound to
/// the `system` prompt, the `tools` and every message before it, so a client that adds a tool, edits
/// the system prompt or compacts its history mid-conversation gets `Invalid signature in thinking
/// block` on the next request. A gateway cannot stop its callers editing history, so it opts into
/// `drop_block`: the request proceeds without the stale blocks.
///
/// Applies to adaptive-thinking models when thinking is requested. From Claude 5 on, an omitted
/// `thinking` already means adaptive, so there the field is also set when the history carries
/// thinking blocks. A caller's own `thinking` in `extra` is left alone.
fn bind_thinking_blocks(
    obj: &mut Map<String, Value>,
    req: &ChatRequest,
    thinking: Option<Thinking>,
    generation: Option<(u32, u32)>,
) {
    if req.extra.contains_key("thinking") {
        return;
    }
    if !matches!(
        ThinkingStyle::for_generation(generation),
        ThinkingStyle::Adaptive { .. }
    ) {
        return;
    }
    let replays_thinking = || {
        req.messages.iter().flat_map(|m| &m.content).any(|part| {
            matches!(
                part,
                ContentPart::Thinking { .. } | ContentPart::RedactedThinking { .. }
            )
        })
    };
    let on_by_default = generation.is_some_and(|g| g >= (5, 0));
    if thinking.is_none() && !(on_by_default && replays_thinking()) {
        return;
    }
    // Keep what the thinking mapping set (`display`), and add the binding.
    let config = obj
        .entry("thinking")
        .or_insert_with(|| json!({ "type": "adaptive" }));
    config["block_binding"] = json!({ "prefix_mismatch_behavior": "drop_block" });
}

/// Map another dialect's structured-output request onto Anthropic's `output_config.format`: the
/// Responses `text.format` or the chat-completions `response_format`, when it is a JSON schema.
/// `None` for plain text and for `json_object`, which Anthropic has no equivalent of.
fn structured_output_format(extra: &Map<String, Value>) -> Option<Value> {
    let responses = extra
        .get("text")
        .and_then(|t| t.get("format"))
        .filter(|f| f.get("type").and_then(Value::as_str) == Some("json_schema"))
        .and_then(|f| f.get("schema"));
    let chat = extra
        .get("response_format")
        .filter(|f| f.get("type").and_then(Value::as_str) == Some("json_schema"))
        .and_then(|f| f.pointer("/json_schema/schema"));
    let mut schema = responses.or(chat)?.clone();
    relax_schema(&mut schema);
    Some(json!({ "type": "json_schema", "schema": schema }))
}

/// What a Responses `reasoning` object (or an off-ladder chat `reasoning_effort`) left in `extra`
/// asks of Claude. The Responses compat layer folds `reasoning` into the canonical ladder only when
/// `effort` is its sole key, so the shape clients such as Codex send, `{ effort, summary }`, arrives
/// here whole.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct ForeignReasoning {
    effort: Option<Thinking>,
    /// `summary` set to anything but `none`: the caller wants to see reasoning.
    summary: bool,
}

/// An OpenAI effort word on the canonical ladder. `none` and unknown words map to nothing.
fn openai_effort(word: &str) -> Option<Thinking> {
    Some(match word {
        "minimal" | "low" => Thinking::Low,
        "medium" => Thinking::Med,
        "high" => Thinking::High,
        "xhigh" => Thinking::Highx,
        "max" => Thinking::Max,
        _ => return None,
    })
}

fn foreign_reasoning(extra: &Map<String, Value>) -> ForeignReasoning {
    let Some(reasoning) = extra.get("reasoning").and_then(Value::as_object) else {
        return ForeignReasoning::default();
    };
    ForeignReasoning {
        effort: reasoning
            .get("effort")
            .and_then(Value::as_str)
            .and_then(openai_effort),
        summary: reasoning
            .get("summary")
            .and_then(Value::as_str)
            .is_some_and(|s| s != "none"),
    }
}

/// Refuse what the Messages API cannot do at all, before any request goes out, so the router can try
/// another provider: a continued response (canonical or a raw `previous_response_id`) and
/// `store: true` need a Responses upstream that keeps response state, and `n > 1` asks for several choices where Anthropic returns one.
fn validate_foreign_fields(req: &ChatRequest) -> Result<(), ModelError> {
    refuse_previous_response("anthropic", req)?;
    if req.extra.get("store") == Some(&Value::Bool(true))
        || req
            .extra
            .get("previous_response_id")
            .is_some_and(|v| !v.is_null())
    {
        return Err(ModelError::Unsupported(
            "provider 'anthropic' keeps no response state (store / previous_response_id)".into(),
        ));
    }
    if req
        .extra
        .get("n")
        .and_then(Value::as_u64)
        .is_some_and(|n| n > 1)
    {
        return Err(ModelError::Unsupported(
            "provider 'anthropic' returns one choice per request (n > 1)".into(),
        ));
    }
    Ok(())
}

/// Whether an `extra` field from the OpenAI chat or Responses dialect is mapped elsewhere in
/// [`request_to_anthropic`] or asks for what the Messages API already does. Such a field is left off
/// the wire, because Anthropic rejects any field it doesn't define (`Extra inputs are not
/// permitted`). Any other value of these fields rides through unchanged, and the upstream answers
/// for it.
///
/// - `text`, `response_format`: mapped to `output_config.format` ([`structured_output_format`]).
/// - `reasoning` with a known or absent effort, `reasoning_effort: "none"`: mapped to `thinking`
///   ([`foreign_reasoning`]); `none` means no thinking was asked for.
/// - `parallel_tool_calls`: `false` maps to `disable_parallel_tool_use`; `true` is the default.
/// - `user`, `safety_identifier`, `metadata`: mapped to `metadata.user_id` ([`foreign_metadata`]).
/// - `stream_options`: shapes the consumer's chat stream, which the gateway encodes itself.
/// - `store: false`, `previous_response_id: null`: Anthropic keeps no response state.
/// - `include: ["reasoning.encrypted_content"]`: signed thinking always comes back.
/// - `n: 1`, `truncation: "disabled"`: the Messages behavior.
/// - `prompt_cache_key`: a cache-routing hint; Anthropic caches by prefix (see [`prompt_cache`]).
fn foreign_field_handled(key: &str, value: &Value) -> bool {
    match key {
        "text" | "response_format" | "stream_options" | "prompt_cache_key" | "metadata" => true,
        "user" | "safety_identifier" => value.is_string(),
        "parallel_tool_calls" => value.is_boolean(),
        "store" => value == &Value::Bool(false),
        "previous_response_id" => value.is_null(),
        "include" => value.as_array().is_some_and(|items| {
            items
                .iter()
                .all(|item| item.as_str() == Some("reasoning.encrypted_content"))
        }),
        "n" => value.as_u64() == Some(1),
        "truncation" => value.as_str() == Some("disabled"),
        "reasoning" => value.as_object().is_some_and(|r| {
            r.get("effort")
                .and_then(Value::as_str)
                .is_none_or(|e| e == "none" || openai_effort(e).is_some())
        }),
        "reasoning_effort" => value.as_str() == Some("none"),
        _ => false,
    }
}

/// Anthropic's `metadata` has a single field, `user_id`. A caller's own `metadata.user_id` wins;
/// otherwise the chat `user` or the Responses `safety_identifier` fills it, both being the same
/// end-user identifier. Other `metadata` keys tag a stored OpenAI response and have no place here.
fn foreign_metadata(extra: &Map<String, Value>) -> Option<Value> {
    let user_id = extra
        .get("metadata")
        .and_then(|m| m.get("user_id"))
        .filter(|v| v.is_string())
        .or_else(|| extra.get("user").filter(|v| v.is_string()))
        .or_else(|| extra.get("safety_identifier").filter(|v| v.is_string()))?;
    Some(json!({ "user_id": user_id }))
}

/// Which sampling parameters a model takes. Claude 4.7 and later reject `temperature`, `top_p` and
/// `top_k` with a 400; Claude 4.0 to 4.6 reject `temperature` and `top_p` together, so
/// `temperature` is kept and `top_p` dropped. Older and non-Claude models take both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SamplingParams {
    Any,
    OneOf,
    Rejected,
}

impl SamplingParams {
    fn for_generation(generation: Option<(u32, u32)>) -> Self {
        match generation {
            Some(v) if v >= (4, 7) => Self::Rejected,
            Some(v) if v >= (4, 0) => Self::OneOf,
            _ => Self::Any,
        }
    }
}

/// The tool choice to send. Claude Fable 5.1 and later, Mythos 5.1 and later, Opus 5.5 and Sonnet
/// 5.5 reject a forced choice (`any`, `tool`) with a 400 ("tool_choice: type \"tool\" and \"any\"
/// are not supported for this model"), so there a forced choice becomes `auto`: the tools stay
/// offered and the model decides. Claude Haiku 5.5, Opus 5 and earlier models accept forcing.
fn tool_choice_for_model(
    choice: Option<&ToolChoice>,
    model: &str,
    generation: Option<(u32, u32)>,
) -> Option<ToolChoice> {
    let rejects_forced =
        generation.is_some_and(|g| g >= (5, 1)) && !model.contains("claude-haiku-");
    match choice {
        Some(ToolChoice::Required | ToolChoice::Named(_)) if rejects_forced => {
            Some(ToolChoice::Auto)
        }
        other => other.cloned(),
    }
}

/// JSON Schema keywords Anthropic's structured outputs reject with a 400.
const UNSUPPORTED_SCHEMA_KEYWORDS: &[&str] = &[
    "maxItems",
    "uniqueItems",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minProperties",
    "maxProperties",
];

/// Remove the constraints Anthropic's structured outputs reject and restate each in the schema's
/// `description`, so the model still sees the limit although the decoder no longer enforces it.
/// `minItems` is kept at 0 or 1, the only values accepted.
fn relax_schema(schema: &mut Value) {
    let Some(obj) = schema.as_object_mut() else {
        return;
    };
    let mut notes = Vec::new();
    for key in UNSUPPORTED_SCHEMA_KEYWORDS {
        if let Some(value) = obj.remove(*key) {
            notes.push(format!("{key}: {value}"));
        }
    }
    if obj
        .get("minItems")
        .and_then(Value::as_u64)
        .is_some_and(|n| n > 1)
    {
        if let Some(value) = obj.remove("minItems") {
            notes.push(format!("minItems: {value}"));
        }
    }
    if !notes.is_empty() {
        let note = format!("({})", notes.join(", "));
        let description = match obj.get("description").and_then(Value::as_str) {
            Some(existing) if !existing.is_empty() => format!("{existing} {note}"),
            _ => note,
        };
        obj.insert("description".into(), json!(description));
    }
    // Recurse into subschemas only. `properties` and `$defs` map names to schemas, so a property
    // that happens to be called `maximum` is not mistaken for the keyword.
    for key in ["properties", "$defs", "definitions"] {
        if let Some(children) = obj.get_mut(key).and_then(Value::as_object_mut) {
            children.values_mut().for_each(relax_schema);
        }
    }
    for key in ["items", "additionalProperties"] {
        if let Some(child) = obj.get_mut(key) {
            relax_schema(child);
        }
    }
    for key in ["anyOf", "allOf", "oneOf"] {
        if let Some(children) = obj.get_mut(key).and_then(Value::as_array_mut) {
            children.iter_mut().for_each(relax_schema);
        }
    }
}

/// How a model takes extended thinking. Claude 4.6 and later want `{ type: "adaptive" }` with
/// `output_config.effort`, and Claude 4.7 and later reject `budget_tokens` with a 400. Older Claude
/// models and non-Claude models behind an Anthropic-compatible endpoint keep `{ type: "enabled",
/// budget_tokens }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkingStyle {
    Budget,
    /// `xhigh` effort arrived with Claude 4.7; 4.6 has no rung between `high` and `max`.
    Adaptive {
        xhigh: bool,
    },
}

impl ThinkingStyle {
    /// Claude 3 naming (`claude-3-5-sonnet-…`) and ids that don't parse as Claude stay on budgets.
    fn for_generation(generation: Option<(u32, u32)>) -> Self {
        match generation {
            None => Self::Budget,
            Some(v) if v < (4, 6) => Self::Budget,
            Some((4, 6)) => Self::Adaptive { xhigh: false },
            Some(_) => Self::Adaptive { xhigh: true },
        }
    }
}

/// The newest Claude generation this mapping was checked against (`GET /v1/models`). A Claude id that
/// is newer, or carries no version at all, is mapped like this one: the newest known behaviour is a
/// far better guess for an unreleased model than the legacy defaults.
const LATEST_KNOWN_GENERATION: (u32, u32) = (5, 5);

/// Read `(major, minor)` from the model id: `claude-<family>-<major>[-<minor>]`, optionally behind a
/// platform prefix (`anthropic.`, `us.anthropic.`) or followed by a date or `@` snapshot suffix.
/// A Claude family id with no parseable version (`claude-mythos-preview`) counts as
/// [`LATEST_KNOWN_GENERATION`]. `None` for the Claude 3 naming (`claude-3-5-sonnet-…`) and for ids
/// that don't parse as Claude.
fn claude_generation(model: &str) -> Option<(u32, u32)> {
    let start = model.find("claude-")?;
    let rest = &model[start + "claude-".len()..];
    let rest = rest.split('@').next().unwrap_or(rest);
    let mut parts = rest.split('-');
    let family = parts.next().unwrap_or_default();
    if family.is_empty() || family.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let Some(major) = parts.next().and_then(|p| p.parse::<u32>().ok()) else {
        return Some(LATEST_KNOWN_GENERATION);
    };
    // A minor version is one or two digits; a longer number is a date snapshot.
    let minor = parts
        .next()
        .filter(|p| p.len() <= 2)
        .and_then(|p| p.parse::<u32>().ok())
        .unwrap_or(0);
    Some((major, minor))
}

/// The most output tokens a Claude generation accepts as `max_tokens`, as `GET /v1/models` reports
/// it: 128k from Claude 4.6 on, which a generation newer than [`LATEST_KNOWN_GENERATION`] inherits,
/// and 64k for the 4.5 models. Claude 4.0 to 4.4 are taken at the lowest limit in that range (Opus 4
/// and 4.1, 32k) so no model in it is sent a cap it rejects. `None` before Claude 4, where the
/// limits were as low as 4096.
fn output_limit(generation: (u32, u32)) -> Option<u32> {
    match generation {
        v if v >= (4, 6) => Some(128_000),
        v if v >= (4, 5) => Some(64_000),
        v if v >= (4, 0) => Some(32_000),
        _ => None,
    }
}

/// The canonical ladder as Anthropic's `output_config.effort`. Without `xhigh`, `Highx` collapses to
/// `high`, the rung below.
fn adaptive_effort(t: Thinking, xhigh: bool) -> &'static str {
    match t {
        Thinking::Low => "low",
        Thinking::Med => "medium",
        Thinking::High => "high",
        Thinking::Highx if xhigh => "xhigh",
        Thinking::Highx => "high",
        Thinking::Max => "max",
    }
}

/// `signed_thinking_only` (set for Claude models) leaves out a thinking block that carries no
/// `signature`. Claude rejects such a block with `thinking.signature: Field required`, which fails
/// the whole request, and a client whose SDK has no field for the Responses item-level `signature`
/// replays every thinking block that way. Dropping the block costs the model its earlier reasoning
/// and keeps the conversation alive.
fn message_to_anthropic(msg: &Message, signed_thinking_only: bool) -> Value {
    // Tool results map to a `tool_result` content block carried by a user-role message.
    if msg.role == Role::Tool {
        return json!({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id.clone().unwrap_or_default(),
                "content": msg.text_content(),
            }],
        });
    }

    let role = if msg.role == Role::Assistant {
        "assistant"
    } else {
        "user"
    };
    let mut blocks: Vec<Value> = msg
        .content
        .iter()
        .filter(|p| {
            !(signed_thinking_only
                && matches!(
                    p,
                    ContentPart::Thinking {
                        signature: None,
                        ..
                    }
                ))
        })
        // Anthropic rejects an empty text block (`text content blocks must be non-empty`), and chat
        // clients send `content: ""` beside an assistant's tool calls. The block carries nothing.
        .filter(|p| !matches!(p, ContentPart::Text { text } if text.is_empty()))
        // A Gemini thought signature (a conversation that fell back from Gemini) would be rejected as
        // a corrupt `redacted_thinking` block.
        .filter(|p| !matches!(p, ContentPart::RedactedThinking { data } if crate::is_gemini_signature(data)))
        .map(|p| match p {
            ContentPart::Text { text } => json!({ "type": "text", "text": text }),
            // Anthropic's `url` source must be fetchable; a `data:` URL there fails the whole request,
            // so inline bytes go out as a `base64` source instead.
            ContentPart::ImageUrl { url, .. } => match crate::split_base64_data_url(url) {
                Some((media_type, data)) => json!({
                    "type": "image",
                    "source": { "type": "base64", "media_type": media_type, "data": data },
                }),
                None => json!({ "type": "image", "source": { "type": "url", "url": url } }),
            },
            // Guarded before request mapping; this arm keeps the mapper exhaustive for tests and makes
            // accidental direct use visibly invalid rather than converting audio into another type.
            ContentPart::InputAudio { .. } => Value::Null,
            // Reasoning blocks ride before the text/tool_use they precede in `content` (the canonical
            // order Anthropic requires). The `signature` is replayed verbatim — without it Anthropic
            // rejects the turn — and is omitted only when the block never carried one.
            ContentPart::Thinking {
                thinking,
                signature,
            } => match signature {
                Some(sig) => {
                    json!({ "type": "thinking", "thinking": thinking, "signature": sig })
                }
                None => json!({ "type": "thinking", "thinking": thinking }),
            },
            ContentPart::RedactedThinking { data } => {
                json!({ "type": "redacted_thinking", "data": data })
            }
            ContentPart::Compaction {
                content, signature, ..
            } => {
                let mut block = json!({ "type": "compaction", "content": content });
                if let Some(signature) = signature {
                    block["signature"] = json!(signature);
                }
                block
            }
        })
        .collect();

    // Assistant tool calls become `tool_use` blocks; arguments parse from the canonical JSON string.
    // They are appended after `content`, so a thinking block in `content` precedes its `tool_use`.
    for call in &msg.tool_calls {
        let input: Value = serde_json::from_str(&call.arguments).unwrap_or_else(|_| json!({}));
        blocks
            .push(json!({ "type": "tool_use", "id": call.id, "name": call.name, "input": input }));
    }

    json!({ "role": role, "content": blocks })
}

/// Anthropic ephemeral prompt-cache TTL. The API offers exactly two cache lifetimes: the default
/// 5-minute window and an extended 1-hour window. Enabling the cache is opt-in per provider instance
/// (`settings = { prompt_cache = ... }`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CacheTtl {
    /// Anthropic's default 5-minute window — expressed on the wire by omitting `ttl`.
    FiveMinutes,
    /// The extended 1-hour window (`ttl: "1h"`).
    OneHour,
}

impl CacheTtl {
    /// Parse a configured TTL. Anthropic recognizes only `"5m"` and `"1h"`; anything else falls back to
    /// the 5-minute default rather than failing the request — caching is best-effort, never a hard
    /// precondition.
    fn parse(raw: &str) -> Self {
        match raw.trim() {
            "1h" => CacheTtl::OneHour,
            _ => CacheTtl::FiveMinutes,
        }
    }

    /// The `cache_control` block to stamp onto a cached content block. 5 minutes is the API default, so
    /// it is expressed by omitting `ttl`; 1 hour names it explicitly.
    fn control(self) -> Value {
        match self {
            CacheTtl::FiveMinutes => json!({ "type": "ephemeral" }),
            CacheTtl::OneHour => json!({ "type": "ephemeral", "ttl": "1h" }),
        }
    }
}

/// Resolve the prompt-cache setting for this instance. `prompt_cache` is opt-in — absent (or `false`)
/// leaves the wire request untouched — and accepts three shapes: `true` (enable, default 5-minute
/// TTL), `"5m"` / `"1h"` (enable with that TTL), or `{ ttl = "1h" }` (enable with that TTL).
fn prompt_cache(cx: &ProviderCx) -> Option<CacheTtl> {
    match cx.settings.get("prompt_cache") {
        Some(Value::Bool(true)) => Some(CacheTtl::FiveMinutes),
        Some(Value::String(s)) => Some(CacheTtl::parse(s)),
        Some(Value::Object(o)) => Some(
            o.get("ttl")
                .and_then(Value::as_str)
                .map(CacheTtl::parse)
                .unwrap_or(CacheTtl::FiveMinutes),
        ),
        _ => None,
    }
}

/// Stamp `cache_control` onto the final content block of the conversation, so the whole message prefix
/// becomes a cache read on the next turn. A no-op when the last message carries no content blocks.
fn mark_last_message(messages: &mut [Value], ttl: CacheTtl) {
    let Some(block) = messages
        .last_mut()
        .and_then(|m| m.get_mut("content"))
        .and_then(Value::as_array_mut)
        .and_then(|blocks| blocks.last_mut())
        .and_then(Value::as_object_mut)
    else {
        return;
    };
    block.insert("cache_control".into(), ttl.control());
}

/// Anthropic response → canonical chunks.
fn anthropic_to_chunks(value: Value, fallback_model: &str) -> Vec<StreamChunk> {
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

    if let Some(blocks) = value.get("content").and_then(Value::as_array) {
        let mut tool_index = 0u32;
        for block in blocks {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(text) = block.get("text").and_then(Value::as_str) {
                        if !text.is_empty() {
                            chunks.push(StreamChunk::Content {
                                index: 0,
                                delta: text.to_string(),
                            });
                        }
                    }
                }
                // Extended-thinking blocks precede text/tool_use in the response and must be replayed
                // in that order, so emit them here as they appear. The `signature` follows the text so
                // a collector reattaches it to the same block; it is opaque and replayed verbatim.
                Some("thinking") => {
                    if let Some(text) = block.get("thinking").and_then(Value::as_str) {
                        chunks.push(StreamChunk::Thinking {
                            index: 0,
                            delta: text.to_string(),
                        });
                    }
                    if let Some(sig) = block.get("signature").and_then(Value::as_str) {
                        chunks.push(StreamChunk::ThinkingSignature {
                            index: 0,
                            signature: sig.to_string(),
                        });
                    }
                }
                Some("redacted_thinking") => {
                    if let Some(data) = block.get("data").and_then(Value::as_str) {
                        chunks.push(StreamChunk::RedactedThinking {
                            index: 0,
                            data: data.to_string(),
                        });
                    }
                }
                Some("compaction") => {
                    chunks.push(StreamChunk::Compaction {
                        output_index: None,
                        index: 0,
                        delta: block
                            .get("content")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                        id: None,
                        encrypted_content: None,
                        signature: block
                            .get("signature")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                    });
                }
                Some("tool_use") => {
                    let arguments = block.get("input").map(|v| v.to_string());
                    chunks.push(StreamChunk::ToolCall {
                        index: 0,
                        call: ToolCallDelta {
                            index: tool_index,
                            id: block.get("id").and_then(Value::as_str).map(str::to_owned),
                            name: block.get("name").and_then(Value::as_str).map(str::to_owned),
                            arguments,
                        },
                    });
                    tool_index += 1;
                }
                _ => {}
            }
        }
    }

    let reason = value
        .get("stop_reason")
        .and_then(Value::as_str)
        .map(map_stop_reason)
        .unwrap_or(FinishReason::Stop);
    chunks.push(StreamChunk::Finish { index: 0, reason });

    if let Some(usage) = value.get("usage") {
        let prompt = usage
            .get("input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let completion = usage
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        // Anthropic reports cache hits/writes as siblings of `input_tokens` (which is the *uncached*
        // input). Relayed straight through to the canonical counters — never folded into `prompt`.
        let cache_read = usage
            .get("cache_read_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cache_creation = usage
            .get("cache_creation_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        chunks.push(StreamChunk::Usage(Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
            cost_usd: None,
            cache_read_tokens: cache_read,
            cache_creation_tokens: cache_creation,
        }));
    }

    chunks
}

#[derive(Default)]
struct AnthropicStreamState {
    model: String,
    usage: Usage,
    finished: bool,
    next_tool_index: u32,
    /// Anthropic indexes all content blocks together; canonical tool indexes count tool calls only.
    tool_indexes: std::collections::BTreeMap<u32, u32>,
    compactions: std::collections::BTreeMap<u32, (String, Option<String>)>,
}

/// Convert Anthropic Messages SSE events to canonical chunks, including raw `input_json_delta`
/// fragments. The fragments remain strings all the way through the core so clients can observe tool
/// arguments as Claude generates them and collection can concatenate the exact same stream.
fn anthropic_sse_to_stream(
    body: crate::transport::BytesStream,
    fallback_model: String,
) -> ResponseStream {
    let state = AnthropicStreamState {
        model: fallback_model,
        ..Default::default()
    };
    json_sse_to_stream(body, state, anthropic_event_to_chunks)
}

fn anthropic_event_to_chunks(
    event: &Value,
    state: &mut AnthropicStreamState,
) -> Result<Vec<StreamChunk>, ModelError> {
    let mut chunks = Vec::new();
    match event.get("type").and_then(Value::as_str) {
        Some("message_start") => {
            let message = event.get("message").unwrap_or(&Value::Null);
            let id = message
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let model = message
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(&state.model)
                .to_string();
            state.model = model.clone();
            if let Some(usage) = message.get("usage") {
                update_anthropic_usage(&mut state.usage, usage);
            }
            chunks.push(StreamChunk::Start { id, model });
        }
        Some("content_block_start") => {
            let block_index = event.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
            let block = event.get("content_block").unwrap_or(&Value::Null);
            match block.get("type").and_then(Value::as_str) {
                Some("tool_use") => {
                    let tool_index = state.next_tool_index;
                    state.next_tool_index += 1;
                    state.tool_indexes.insert(block_index, tool_index);
                    chunks.push(StreamChunk::ToolCall {
                        index: 0,
                        call: ToolCallDelta {
                            index: tool_index,
                            id: block.get("id").and_then(Value::as_str).map(str::to_owned),
                            name: block.get("name").and_then(Value::as_str).map(str::to_owned),
                            arguments: None,
                        },
                    });
                }
                Some("redacted_thinking") => {
                    if let Some(data) = block.get("data").and_then(Value::as_str) {
                        chunks.push(StreamChunk::RedactedThinking {
                            index: 0,
                            data: data.to_string(),
                        });
                    }
                }
                Some("compaction") => {
                    state.compactions.insert(
                        block_index,
                        (
                            block
                                .get("content")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                            block
                                .get("signature")
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                        ),
                    );
                }
                _ => {}
            }
        }
        Some("content_block_delta") => {
            let block_index = event.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
            let delta = event.get("delta").unwrap_or(&Value::Null);
            match delta.get("type").and_then(Value::as_str) {
                Some("text_delta") => {
                    if let Some(text) = delta.get("text").and_then(Value::as_str) {
                        if !text.is_empty() {
                            chunks.push(StreamChunk::Content {
                                index: 0,
                                delta: text.to_string(),
                            });
                        }
                    }
                }
                Some("thinking_delta") => {
                    if let Some(thinking) = delta.get("thinking").and_then(Value::as_str) {
                        chunks.push(StreamChunk::Thinking {
                            index: 0,
                            delta: thinking.to_string(),
                        });
                    }
                }
                Some("signature_delta") => {
                    if let Some(signature) = delta.get("signature").and_then(Value::as_str) {
                        chunks.push(StreamChunk::ThinkingSignature {
                            index: 0,
                            signature: signature.to_string(),
                        });
                    }
                }
                Some("compaction_delta") => {
                    if let Some((content, _)) = state.compactions.get_mut(&block_index) {
                        if let Some(fragment) = delta.get("content").and_then(Value::as_str) {
                            content.push_str(fragment);
                        }
                    }
                }
                Some("input_json_delta") => {
                    if let Some(&tool_index) = state.tool_indexes.get(&block_index) {
                        if let Some(fragment) = delta.get("partial_json").and_then(Value::as_str) {
                            chunks.push(StreamChunk::ToolCall {
                                index: 0,
                                call: ToolCallDelta {
                                    index: tool_index,
                                    id: None,
                                    name: None,
                                    arguments: Some(fragment.to_string()),
                                },
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        Some("content_block_stop") => {
            let block_index = event.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
            if let Some((content, signature)) = state.compactions.remove(&block_index) {
                chunks.push(StreamChunk::Compaction {
                    output_index: None,
                    index: 0,
                    delta: content,
                    id: None,
                    encrypted_content: None,
                    signature,
                });
            }
        }
        Some("message_delta") => {
            let reported_usage = event.get("usage");
            if let Some(usage) = reported_usage {
                update_anthropic_usage(&mut state.usage, usage);
            }
            if let Some(reason) = event
                .get("delta")
                .and_then(|delta| delta.get("stop_reason"))
                .and_then(Value::as_str)
                .map(map_stop_reason)
            {
                if !state.finished {
                    chunks.push(StreamChunk::Finish { index: 0, reason });
                    state.finished = true;
                }
            }
            if reported_usage.is_some() {
                chunks.push(StreamChunk::Usage(state.usage));
            }
        }
        Some("error") => {
            let error = event.get("error").unwrap_or(event);
            let kind = error
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("stream_error");
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("Anthropic stream error");
            let status = match kind {
                "overloaded_error" => 529,
                "rate_limit_error" => 429,
                _ => 500,
            };
            return Err(ModelError::Upstream {
                status,
                message: format!("{kind}: {message}"),
            });
        }
        // `ping`, block-stop, message-stop, and future event types carry no canonical payload.
        _ => {}
    }
    Ok(chunks)
}

fn update_anthropic_usage(out: &mut Usage, usage: &Value) {
    if let Some(tokens) = usage.get("input_tokens").and_then(Value::as_u64) {
        out.prompt_tokens = tokens;
    }
    if let Some(tokens) = usage.get("output_tokens").and_then(Value::as_u64) {
        out.completion_tokens = tokens;
    }
    if let Some(tokens) = usage.get("cache_read_input_tokens").and_then(Value::as_u64) {
        out.cache_read_tokens = tokens;
    }
    if let Some(tokens) = usage
        .get("cache_creation_input_tokens")
        .and_then(Value::as_u64)
    {
        out.cache_creation_tokens = tokens;
    }
    out.total_tokens = out.prompt_tokens + out.completion_tokens;
}

/// Anthropic Message Batch object → canonical [`BatchHandle`]. Anthropic reports instants as ISO-8601
/// strings (not unix seconds), so rather than pull in a date dependency just to reformat them, the
/// numeric instant fields stay `None` and the raw strings ride through verbatim in `extra` (principle 7
/// — never silently dropped). Status maps Anthropic's `processing_status` to the canonical ladder;
/// `ended` means processing is done and results are available, i.e. `Completed`.
/// Map one `GET /v1/models` entry to canonical [`ModelInfo`]. `None` (skipped) when it has no id.
fn anthropic_model_to_info(value: &Value) -> Option<ModelInfo> {
    let id = value.get("id").and_then(Value::as_str)?;
    let mut info = ModelInfo::new(id);
    info.name = value
        .get("display_name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    // The catalog is LLM-only; `type` is always the literal "model" (an object discriminator, NOT a
    // modality), so there is no per-entry modality signal to read — Llm is a safe constant, not a guess.
    info.modality = Some(Modality::Llm);
    // `max_input_tokens`/`max_tokens` are optional and the docs show literal `0` placeholders — treat
    // both `0` and absent as unknown (`None`), never report a 0-token window (no silent magic).
    let positive = |key: &str| {
        value
            .get(key)
            .and_then(Value::as_u64)
            .filter(|&n| n > 0)
            .map(|n| n as u32)
    };
    info.max_context = positive("max_input_tokens");
    info.max_output = positive("max_tokens");
    let on_demand = value
        .pointer("/capabilities/compaction/supported")
        .and_then(Value::as_bool);
    let threshold = value
        .pointer("/capabilities/context_management/compact_20260112/supported")
        .and_then(Value::as_bool);
    info.supports_compaction = match (on_demand, threshold) {
        (None, None) => None,
        _ => Some(on_demand == Some(true) || threshold == Some(true)),
    };
    // Publish image input in the OpenRouter-style `architecture` block that `GET /v1/models` serves,
    // so consumers can tell vision models apart. Only `text` and `image` are listed: llmleaf has no
    // canonical file part, so advertising `pdf_input` as `file` would promise a request it rejects.
    if let Some(image) = value
        .pointer("/capabilities/image_input/supported")
        .and_then(Value::as_bool)
    {
        let inputs: &[&str] = if image { &["text", "image"] } else { &["text"] };
        info.extra.insert(
            "architecture".into(),
            json!({
                "modality": format!("{}->text", inputs.join("+")),
                "input_modalities": inputs,
                "output_modalities": ["text"],
                "tokenizer": "Other",
                "instruct_type": Value::Null,
            }),
        );
    }
    // max_thinking / pricing have no field in this API — left None, enhanced from the bundled dataset.
    for key in ["created_at", "capabilities", "type"] {
        if let Some(v) = value.get(key) {
            if !v.is_null() {
                info.extra.insert(key.to_string(), v.clone());
            }
        }
    }
    Some(info)
}

fn anthropic_batch_to_handle(value: &Value) -> BatchHandle {
    let id = value
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let status = match value.get("processing_status").and_then(Value::as_str) {
        Some("canceling") => BatchStatus::Canceling,
        Some("ended") => BatchStatus::Completed,
        // "in_progress" and anything unrecognized read as still-processing.
        _ => BatchStatus::InProgress,
    };
    let rc = value.get("request_counts");
    let count = |k: &str| {
        rc.and_then(|c| c.get(k))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };
    let processing = count("processing");
    let succeeded = count("succeeded");
    let errored = count("errored");
    let canceled = count("canceled");
    let expired = count("expired");
    let counts = BatchCounts {
        total: processing + succeeded + errored + canceled + expired,
        processing,
        succeeded,
        errored,
        canceled,
        expired,
    };

    let mut extra = Map::new();
    for k in ["created_at", "expires_at", "ended_at"] {
        if let Some(v) = value.get(k) {
            if !v.is_null() {
                extra.insert(k.to_string(), v.clone());
            }
        }
    }

    BatchHandle {
        id,
        status,
        counts,
        created_at: None,
        expires_at: None,
        ended_at: None,
        endpoint: Some("/v1/messages".to_string()),
        extra,
    }
}

/// One line of an Anthropic batch results file → canonical [`BatchResult`]. A `succeeded` result
/// carries a full Messages response, mapped to a [`crate::ChatResponse`] via the same chunk mapping the
/// chat path uses, then folded. A line we cannot read at all is skipped (returns `None`).
fn anthropic_result_line(value: Value) -> Option<BatchResult> {
    let custom_id = value.get("custom_id")?.as_str()?.to_string();
    let result = value.get("result")?;
    let outcome = match result.get("type").and_then(Value::as_str)? {
        "succeeded" => {
            let message = result.get("message")?;
            BatchOutcome::Succeeded(collect_chunks(anthropic_to_chunks(message.clone(), "")))
        }
        "errored" => {
            let message = result
                .get("error")
                .and_then(|e| e.get("error"))
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| result.get("error").map(Value::to_string))
                .unwrap_or_else(|| "errored".to_string());
            BatchOutcome::Errored { status: 0, message }
        }
        "canceled" => BatchOutcome::Canceled,
        "expired" => BatchOutcome::Expired,
        _ => return None,
    };
    Some(BatchResult { custom_id, outcome })
}

fn map_stop_reason(reason: &str) -> FinishReason {
    match reason {
        "compaction" => FinishReason::Compaction,
        "max_tokens" | "model_context_window_exceeded" => FinishReason::Length,
        "tool_use" => FinishReason::ToolCalls,
        "refusal" => FinishReason::ContentFilter,
        // "end_turn", "stop_sequence", and anything else are a normal stop.
        _ => FinishReason::Stop,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmleaf_model::ToolDef;

    fn chat_req(messages: Vec<Message>, tools: Vec<ToolDef>) -> ChatRequest {
        ChatRequest {
            model: "claude-sonnet-4".into(),
            messages,
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: vec![],
            stream: false,
            tools,
            tool_choice: None,
            thinking: None,
            previous_response: None,
            extra: Default::default(),
        }
    }

    fn tool_def(name: &str) -> ToolDef {
        ToolDef {
            name: name.into(),
            description: None,
            parameters: json!({ "type": "object" }),
        }
    }

    fn extra(value: Value) -> Map<String, Value> {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn sampling_params_follow_the_model() {
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.temperature = Some(0.2);
        req.top_p = Some(0.9);
        req.extra = extra(json!({ "top_k": 40 }));

        // Claude 4.7 and later reject all three.
        for model in [
            "claude-opus-4-7",
            "claude-opus-5-5",
            "claude-haiku-5-5",
            "claude-sonnet-5",
        ] {
            req.model = model.into();
            let wire = request_to_anthropic(&req, None);
            assert!(wire.get("temperature").is_none(), "{model}");
            assert!(wire.get("top_p").is_none(), "{model}");
            assert!(wire.get("top_k").is_none(), "{model}");
        }
        // Claude 4.0 to 4.6 take one of temperature and top_p.
        req.model = "claude-sonnet-4-6".into();
        let wire = request_to_anthropic(&req, None);
        assert_eq!(wire["temperature"], json!(0.2f32));
        assert!(wire.get("top_p").is_none());
        assert_eq!(wire["top_k"], 40);
        req.temperature = None;
        let wire = request_to_anthropic(&req, None);
        assert_eq!(wire["top_p"], json!(0.9f32));
        // Claude 3 naming and non-Claude models keep both.
        req.temperature = Some(0.2);
        req.model = "claude-3-5-haiku-latest".into();
        let wire = request_to_anthropic(&req, None);
        assert!(wire.get("temperature").is_some() && wire.get("top_p").is_some());
    }

    #[test]
    fn forced_tool_choice_becomes_auto_where_rejected() {
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![tool_def("f")]);
        req.tool_choice = Some(ToolChoice::Named("f".into()));
        for model in [
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-fable-5-2",
            "claude-mythos-5-1",
        ] {
            req.model = model.into();
            assert_eq!(
                request_to_anthropic(&req, None)["tool_choice"],
                json!({ "type": "auto" }),
                "{model}"
            );
        }
        for model in ["claude-opus-5", "claude-haiku-5-5", "claude-sonnet-4-6"] {
            req.model = model.into();
            assert_eq!(
                request_to_anthropic(&req, None)["tool_choice"],
                json!({ "type": "tool", "name": "f" }),
                "{model}"
            );
        }
    }

    #[test]
    fn forced_tool_choice_skips_budget_thinking() {
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![tool_def("f")]);
        req.model = "claude-haiku-4-5".into();
        req.thinking = Some(Thinking::High);
        req.tool_choice = Some(ToolChoice::Required);
        let wire = request_to_anthropic(&req, None);
        assert_eq!(wire["tool_choice"], json!({ "type": "any" }));
        assert!(wire.get("thinking").is_none());
        // Adaptive thinking accepts a forced choice, so it stays.
        req.model = "claude-opus-4-8".into();
        let wire = request_to_anthropic(&req, None);
        assert_eq!(wire["thinking"]["type"], "adaptive");
    }

    #[test]
    fn openai_dialect_fields_map_or_drop() {
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![tool_def("f")]);
        req.model = "claude-opus-5-5".into();
        req.extra = extra(json!({
            "stream_options": { "include_usage": true },
            "store": false,
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": "conv-1",
            "parallel_tool_calls": false,
            "user": "user-42",
            "n": 1,
            "reasoning": { "effort": "high", "summary": "auto" },
            "metadata": { "trace": "x" },
            "seed": 7,
        }));
        let wire = request_to_anthropic(&req, None);
        for gone in [
            "stream_options",
            "store",
            "include",
            "prompt_cache_key",
            "parallel_tool_calls",
            "user",
            "n",
            "reasoning",
        ] {
            assert!(wire.get(gone).is_none(), "{gone}");
        }
        assert_eq!(wire["metadata"], json!({ "user_id": "user-42" }));
        assert_eq!(
            wire["tool_choice"],
            json!({ "type": "auto", "disable_parallel_tool_use": true })
        );
        assert_eq!(wire["thinking"]["type"], "adaptive");
        assert_eq!(wire["thinking"]["display"], "summarized");
        assert_eq!(
            wire["thinking"]["block_binding"],
            json!({ "prefix_mismatch_behavior": "drop_block" })
        );
        assert_eq!(wire["output_config"]["effort"], "high");
        // No Anthropic meaning and no no-op value: the upstream answers for it.
        assert_eq!(wire["seed"], 7);
        assert!(validate_foreign_fields(&req).is_ok());
    }

    #[test]
    fn response_state_is_refused_before_sending() {
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.extra = extra(json!({ "store": true }));
        assert!(matches!(
            validate_foreign_fields(&req),
            Err(ModelError::Unsupported(_))
        ));
        req.extra = extra(json!({ "previous_response_id": "resp_1" }));
        assert!(matches!(
            validate_foreign_fields(&req),
            Err(ModelError::Unsupported(_))
        ));
        req.extra = Default::default();
        req.previous_response = Some("resp_1".into());
        assert!(matches!(
            validate_foreign_fields(&req),
            Err(ModelError::Unsupported(_))
        ));
        req.previous_response = None;
        req.extra = extra(json!({ "n": 2 }));
        assert!(matches!(
            validate_foreign_fields(&req),
            Err(ModelError::Unsupported(_))
        ));
    }

    #[test]
    fn parallel_tool_results_share_one_user_message() {
        let mut assistant = Message::text(Role::Assistant, "");
        assistant.tool_calls = vec![
            llmleaf_model::ToolCall {
                id: "a".into(),
                name: "f".into(),
                arguments: "{}".into(),
            },
            llmleaf_model::ToolCall {
                id: "b".into(),
                name: "f".into(),
                arguments: "{}".into(),
            },
        ];
        let tool = |id: &str| Message {
            tool_call_id: Some(id.into()),
            ..Message::text(Role::Tool, "ok")
        };
        let req = chat_req(
            vec![
                Message::text(Role::User, "go"),
                assistant,
                tool("a"),
                tool("b"),
                Message::text(Role::User, "next"),
            ],
            vec![tool_def("f")],
        );
        let wire = request_to_anthropic(&req, None);
        let messages = wire["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 4);
        // The empty text beside the tool calls is not sent.
        let blocks = messages[1]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert!(blocks.iter().all(|b| b["type"] == "tool_use"));
        let results = messages[2]["content"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["tool_use_id"], "a");
        assert_eq!(results[1]["tool_use_id"], "b");
        assert_eq!(messages[3]["content"][0]["text"], "next");
    }

    #[test]
    fn gemini_signatures_are_not_replayed_to_claude() {
        let mut assistant = Message::text(Role::Assistant, "done");
        assistant.content.insert(
            0,
            ContentPart::RedactedThinking {
                data: format!("{}part:abc", crate::GEMINI_SIGNATURE_TAG),
            },
        );
        assistant.content.insert(
            0,
            ContentPart::RedactedThinking {
                data: "claude-enc".into(),
            },
        );
        let req = chat_req(vec![Message::text(Role::User, "hi"), assistant], vec![]);
        let wire = request_to_anthropic(&req, None);
        let blocks = wire["messages"][1]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(
            blocks[0],
            json!({ "type": "redacted_thinking", "data": "claude-enc" })
        );
        assert_eq!(blocks[1]["text"], "done");
    }

    #[test]
    fn context_window_stop_is_a_length_finish() {
        assert_eq!(
            map_stop_reason("model_context_window_exceeded"),
            FinishReason::Length
        );
    }

    fn cache_setting(value: Value) -> ProviderCx {
        let mut settings = Map::new();
        settings.insert("prompt_cache".into(), value);
        ProviderCx {
            settings,
            ..Default::default()
        }
    }

    #[test]
    fn hoists_system_and_requires_max_tokens() {
        let req = ChatRequest {
            model: "claude-sonnet-4".into(),
            messages: vec![
                Message::text(Role::System, "be terse"),
                Message::text(Role::User, "hi"),
            ],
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
        let wire = request_to_anthropic(&req, None);
        assert_eq!(wire["system"], "be terse");
        // `claude-sonnet-4` sits in the 4.0 to 4.4 range, whose limit caps the default.
        assert_eq!(wire["max_tokens"], 32_000);
        assert_eq!(wire["messages"].as_array().unwrap().len(), 1); // system not in messages
        assert_eq!(wire["messages"][0]["role"], "user");
    }

    #[test]
    fn thinking_enables_budget_and_drops_sampling() {
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.max_tokens = Some(1000);
        req.temperature = Some(0.7);
        req.top_p = Some(0.9);
        req.thinking = Some(llmleaf_model::Thinking::High);
        let wire = request_to_anthropic(&req, None);

        assert_eq!(wire["thinking"]["type"], "enabled");
        assert_eq!(wire["thinking"]["budget_tokens"], 8192);
        // Anthropic counts thinking toward max_tokens and demands budget < max_tokens, so the cap is
        // raised to the requested response room plus the budget.
        assert_eq!(wire["max_tokens"], 1000 + 8192);
        // ...and sampling params are forbidden alongside thinking, so they are omitted.
        assert!(wire.get("temperature").is_none());
        assert!(wire.get("top_p").is_none());
    }

    #[test]
    fn thinking_is_adaptive_with_effort_on_current_claude() {
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.model = "claude-haiku-5-5".into();
        req.max_tokens = Some(1000);
        req.temperature = Some(0.7);
        req.thinking = Some(Thinking::Highx);
        let wire = request_to_anthropic(&req, None);

        assert_eq!(wire["thinking"]["type"], "adaptive");
        assert_eq!(wire["output_config"], json!({ "effort": "xhigh" }));
        // Adaptive thinking still counts toward max_tokens, so the budget stays as headroom.
        assert_eq!(wire["max_tokens"], 1000 + 16384);
        assert!(wire.get("temperature").is_none());
    }

    #[test]
    fn caller_output_config_merges_over_mapped_effort() {
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.model = "claude-opus-5-5".into();
        req.thinking = Some(Thinking::Low);
        req.extra.insert(
            "output_config".into(),
            json!({ "format": { "type": "json_schema" } }),
        );
        let wire = request_to_anthropic(&req, None);
        assert_eq!(wire["output_config"]["effort"], "low");
        assert_eq!(wire["output_config"]["format"]["type"], "json_schema");
    }

    #[test]
    fn thinking_style_follows_the_model_generation() {
        use ThinkingStyle::*;
        let cases = [
            ("claude-sonnet-4", Budget),
            ("claude-sonnet-4-20250514", Budget),
            ("claude-haiku-4-5", Budget),
            ("claude-opus-4-5@20251101", Budget),
            ("claude-3-7-sonnet-20250219", Budget),
            ("kimi-k2", Budget),
            ("claude-sonnet-4-6", Adaptive { xhigh: false }),
            ("claude-opus-4-7", Adaptive { xhigh: true }),
            ("us.anthropic.claude-opus-4-8", Adaptive { xhigh: true }),
            ("claude-fable-5-1", Adaptive { xhigh: true }),
            ("claude-sonnet-5", Adaptive { xhigh: true }),
            ("claude-haiku-5-5", Adaptive { xhigh: true }),
            ("claude-opus-5-5", Adaptive { xhigh: true }),
            ("claude-fable-5-2", Adaptive { xhigh: true }),
            // Newer than anything known, or unversioned: mapped like the latest known generation.
            ("claude-opus-6", Adaptive { xhigh: true }),
            ("claude-sonnet-7-1-20280101", Adaptive { xhigh: true }),
            ("claude-mythos-preview", Adaptive { xhigh: true }),
        ];
        for (model, style) in cases {
            assert_eq!(
                ThinkingStyle::for_generation(claude_generation(model)),
                style,
                "{model}"
            );
        }
        assert_eq!(adaptive_effort(Thinking::Highx, false), "high");
        assert_eq!(adaptive_effort(Thinking::Med, true), "medium");
    }

    #[test]
    fn unset_cap_defaults_by_generation_and_clamps_to_the_output_limit() {
        let wire_for = |model: &str, max: Option<u32>, thinking: Option<Thinking>| {
            let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
            req.model = model.into();
            req.max_tokens = max;
            req.thinking = thinking;
            request_to_anthropic(&req, None)
        };
        // Current Claude: generous room, plus the thinking headroom, under the 128k limit.
        assert_eq!(
            wire_for("claude-opus-5-5", None, None)["max_tokens"],
            64_000
        );
        assert_eq!(
            wire_for("claude-sonnet-5-5", None, Some(Thinking::Low))["max_tokens"],
            64_000 + 1024
        );
        assert_eq!(
            wire_for("claude-opus-5-5", Some(120_000), Some(Thinking::Max))["max_tokens"],
            128_000
        );
        // Claude 4.5 tops out at 64k, so the headroom cannot push the cap past it.
        let haiku = wire_for("claude-haiku-4-5-20251001", None, Some(Thinking::Max));
        assert_eq!(haiku["max_tokens"], 64_000);
        assert_eq!(haiku["thinking"]["budget_tokens"], 32_768);
        // Claude 4.0 to 4.4: the 32k floor, with the budget kept strictly below the cap.
        let opus4 = wire_for("claude-opus-4-1", None, Some(Thinking::Max));
        assert_eq!(opus4["max_tokens"], 32_000);
        assert_eq!(opus4["thinking"]["budget_tokens"], 31_999);
        // Every current model, and a future or unversioned one, gets the latest known mapping.
        for model in [
            "claude-fable-5-2",
            "claude-haiku-5-5",
            "claude-sonnet-5",
            "claude-opus-4-8",
            "claude-sonnet-4-6",
            "claude-opus-6",
            "claude-mythos-preview",
        ] {
            let wire = wire_for(model, None, Some(Thinking::Low));
            assert_eq!(wire["max_tokens"], 64_000 + 1024, "{model}");
            assert_eq!(wire["thinking"]["type"], "adaptive", "{model}");
        }
        assert_eq!(wire_for("claude-instant-1", None, None)["max_tokens"], 4096);
        // Unknown limit: the conservative fallback, and no clamp on an explicit cap.
        assert_eq!(wire_for("kimi-k2", None, None)["max_tokens"], 4096);
        assert_eq!(
            wire_for("claude-3-7-sonnet-20250219", None, None)["max_tokens"],
            4096
        );
        assert_eq!(
            wire_for("kimi-k2", Some(200_000), None)["max_tokens"],
            200_000
        );
    }

    #[test]
    fn replayed_thinking_blocks_are_dropped_not_rejected_on_a_changed_conversation() {
        let binding = json!({ "prefix_mismatch_behavior": "drop_block" });
        let thinking_part = ContentPart::Thinking {
            thinking: String::new(),
            signature: Some("sig".into()),
        };
        let mut history = Message::text(Role::Assistant, "earlier");
        history.content.insert(0, thinking_part);

        // Thinking requested on an adaptive model: the binding rides along, with its beta.
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.model = "claude-fable-5-2".into();
        req.thinking = Some(Thinking::Low);
        let wire = request_to_anthropic(&req, None);
        assert_eq!(wire["thinking"]["type"], "adaptive");
        assert_eq!(wire["thinking"]["block_binding"], binding);
        assert_eq!(request_betas(&req, &wire), vec![THINKING_BINDING_BETA]);

        // No effort set, but Claude 5 thinks by default and the history replays a block.
        let mut req = chat_req(vec![history.clone()], vec![]);
        req.model = "claude-opus-5-5".into();
        let wire = request_to_anthropic(&req, None);
        assert_eq!(wire["thinking"]["block_binding"], binding);
        assert!(wire.get("output_config").is_none());

        // Nothing to bind: no thinking field, no beta.
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.model = "claude-opus-5-5".into();
        let wire = request_to_anthropic(&req, None);
        assert!(wire.get("thinking").is_none());
        assert!(request_betas(&req, &wire).is_empty());

        // Claude 4.6 to 4.8 run without thinking unless asked, so a replayed block alone must not
        // turn it on. Budget-style models never take the field.
        let mut req = chat_req(vec![history], vec![]);
        req.model = "claude-opus-4-8".into();
        assert!(request_to_anthropic(&req, None).get("thinking").is_none());
        req.model = "claude-haiku-4-5".into();
        req.thinking = Some(Thinking::Low);
        let wire = request_to_anthropic(&req, None);
        assert!(wire["thinking"].get("block_binding").is_none());

        // A caller's own `thinking` wins.
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.model = "claude-opus-5-5".into();
        req.thinking = Some(Thinking::Low);
        req.extra
            .insert("thinking".into(), json!({ "type": "adaptive" }));
        let wire = request_to_anthropic(&req, None);
        assert!(wire["thinking"].get("block_binding").is_none());
    }

    #[test]
    fn unsigned_thinking_is_not_replayed_to_claude() {
        let unsigned = ContentPart::Thinking {
            thinking: String::new(),
            signature: None,
        };
        let signed = ContentPart::Thinking {
            thinking: "kept".into(),
            signature: Some("sig".into()),
        };
        let mut with_call = Message::text(Role::Assistant, "calling");
        with_call.content.insert(0, unsigned.clone());
        with_call.content.insert(1, signed);
        let mut only_thinking = Message::text(Role::Assistant, "");
        only_thinking.content = vec![unsigned.clone()];
        let mut req = chat_req(
            vec![
                Message::text(Role::User, "hi"),
                with_call.clone(),
                only_thinking,
                Message::text(Role::User, "go on"),
            ],
            vec![],
        );
        req.model = "claude-opus-5-5".into();
        let wire = request_to_anthropic(&req, None);
        let messages = wire["messages"].as_array().unwrap();
        // The unsigned block is gone, the signed one stays, and the message that held nothing
        // else is dropped instead of being sent empty.
        assert_eq!(messages.len(), 3);
        let blocks = messages[1]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["signature"], "sig");
        assert_eq!(blocks[1]["type"], "text");

        // A non-Claude model behind this dialect keeps its unsigned reasoning.
        let mut req = chat_req(vec![with_call], vec![]);
        req.model = "kimi-k2".into();
        let wire = request_to_anthropic(&req, None);
        assert_eq!(wire["messages"][0]["content"][0]["type"], "thinking");
        assert!(wire["messages"][0]["content"][0].get("signature").is_none());
    }

    #[test]
    fn structured_output_from_other_dialects_maps_to_output_config_format() {
        let schema = json!({
            "type": "object",
            "properties": {
                "title": { "type": "string", "maxLength": 60, "description": "The title." },
                "maximum": { "type": "integer", "minimum": 0 },
                "tags": { "type": "array", "maxItems": 3, "minItems": 1, "items": { "type": "string", "maxLength": 24 } }
            },
            "required": ["title", "tags"],
            "additionalProperties": false
        });
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.model = "claude-opus-5-5".into();
        req.thinking = Some(Thinking::Low);
        req.extra.insert(
            "text".into(),
            json!({ "format": { "type": "json_schema", "name": "meta", "strict": true, "schema": schema } }),
        );
        let wire = request_to_anthropic(&req, None);
        // The Responses field never reaches the wire; the schema does, next to the mapped effort.
        assert!(wire.get("text").is_none());
        assert_eq!(wire["output_config"]["effort"], "low");
        let format = &wire["output_config"]["format"];
        assert_eq!(format["type"], "json_schema");
        let props = &format["schema"]["properties"];
        // Rejected keywords move into the description; a property merely named like one stays.
        assert!(props["title"].get("maxLength").is_none());
        assert_eq!(props["title"]["description"], "The title. (maxLength: 60)");
        assert_eq!(props["maximum"]["type"], "integer");
        assert!(props["maximum"].get("minimum").is_none());
        assert!(props["tags"].get("maxItems").is_none());
        assert_eq!(props["tags"]["minItems"], 1);
        assert_eq!(props["tags"]["description"], "(maxItems: 3)");
        assert!(props["tags"]["items"].get("maxLength").is_none());
        assert_eq!(format["schema"]["additionalProperties"], false);

        // The chat-completions shape maps the same way, with no effort to merge into.
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.extra.insert(
            "response_format".into(),
            json!({ "type": "json_schema", "json_schema": { "name": "m", "schema": { "type": "object" } } }),
        );
        let wire = request_to_anthropic(&req, None);
        assert!(wire.get("response_format").is_none());
        assert_eq!(wire["output_config"]["format"]["schema"]["type"], "object");

        // Plain text and `json_object` have no Anthropic equivalent: dropped, nothing invented.
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.extra
            .insert("text".into(), json!({ "format": { "type": "text" } }));
        req.extra
            .insert("response_format".into(), json!({ "type": "json_object" }));
        let wire = request_to_anthropic(&req, None);
        assert!(wire.get("text").is_none());
        assert!(wire.get("response_format").is_none());
        assert!(wire.get("output_config").is_none());
    }

    #[test]
    fn no_thinking_keeps_sampling_and_cap() {
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.max_tokens = Some(1000);
        req.temperature = Some(0.7);
        let wire = request_to_anthropic(&req, None);
        assert!(wire.get("thinking").is_none());
        assert_eq!(wire["max_tokens"], 1000);
        // f32 → JSON f64 isn't bit-exact, so compare with tolerance.
        assert!((wire["temperature"].as_f64().unwrap() - 0.7).abs() < 1e-6);
    }

    #[test]
    fn parses_text_and_usage() {
        let resp = json!({
            "id": "msg_1",
            "model": "claude-sonnet-4",
            "content": [{ "type": "text", "text": "hello" }],
            "stop_reason": "end_turn",
            "usage": { "input_tokens": 10, "output_tokens": 5 }
        });
        let chunks = anthropic_to_chunks(resp, "claude-sonnet-4");
        assert!(matches!(&chunks[1], StreamChunk::Content { delta, .. } if delta == "hello"));
        assert!(matches!(
            chunks[2],
            StreamChunk::Finish {
                reason: FinishReason::Stop,
                ..
            }
        ));
        assert!(matches!(chunks[3], StreamChunk::Usage(u) if u.total_tokens == 15));
    }

    #[test]
    fn parses_tool_use() {
        let resp = json!({
            "id": "msg_2",
            "model": "claude-opus-4",
            "content": [{ "type": "tool_use", "id": "tu_1", "name": "get_weather", "input": { "city": "Paris" } }],
            "stop_reason": "tool_use",
            "usage": { "input_tokens": 8, "output_tokens": 12 }
        });
        let chunks = anthropic_to_chunks(resp, "claude-opus-4");
        match &chunks[1] {
            StreamChunk::ToolCall { call, .. } => {
                assert_eq!(call.name.as_deref(), Some("get_weather"));
                assert!(call.arguments.as_deref().unwrap().contains("Paris"));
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
    fn compaction_request_and_signed_replay_keep_native_fields() {
        let mut req = chat_req(vec![Message::text(Role::User, "summarize")], vec![]);
        req.extra
            .insert("compaction".into(), json!({"type":"summarize"}));
        assert_eq!(compaction_beta(&req), Some(ON_DEMAND_COMPACTION_BETA));
        assert_eq!(
            request_to_anthropic(&req, None)["compaction"],
            json!({"type":"summarize"})
        );

        let replay = Message {
            role: Role::Assistant,
            content: vec![ContentPart::Compaction {
                output_index: None,
                id: None,
                content: Some("summary".into()),
                encrypted_content: None,
                signature: Some("signed".into()),
            }],
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
        };
        let req = chat_req(vec![replay, Message::text(Role::User, "continue")], vec![]);
        assert_eq!(compaction_beta(&req), Some(ON_DEMAND_COMPACTION_BETA));
        assert_eq!(
            request_to_anthropic(&req, None)["messages"][0]["content"][0],
            json!({"type":"compaction","content":"summary","signature":"signed"})
        );

        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.extra.insert("context_management".into(), json!({
            "edits":[{"type":"compact_20260112","trigger":{"type":"input_tokens","value":150000}}]
        }));
        assert_eq!(compaction_beta(&req), Some(THRESHOLD_COMPACTION_BETA));
        assert_eq!(
            request_to_anthropic(&req, None)["context_management"],
            req.extra["context_management"]
        );
        req.messages.insert(
            0,
            Message {
                role: Role::Assistant,
                content: vec![ContentPart::Compaction {
                    output_index: None,
                    id: None,
                    content: Some("summary".into()),
                    encrypted_content: None,
                    signature: Some("signed".into()),
                }],
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
            },
        );
        assert_eq!(
            compaction_beta(&req),
            Some("compact-2026-09-04,compact-2026-01-12")
        );
    }

    #[test]
    fn collected_compaction_preserves_signature_and_stop_reason() {
        let response = collect_chunks(anthropic_to_chunks(
            json!({
                "id":"msg_1", "model":"claude-opus-5-5",
                "content":[{"type":"compaction","content":"short history","signature":"sig"}],
                "stop_reason":"compaction"
            }),
            "fallback",
        ));
        assert_eq!(
            response.choices[0].finish_reason,
            Some(FinishReason::Compaction)
        );
        assert_eq!(
            response.choices[0].compaction,
            vec![ContentPart::Compaction {
                output_index: None,
                id: None,
                content: Some("short history".into()),
                encrypted_content: None,
                signature: Some("sig".into()),
            }]
        );
    }

    #[test]
    fn streaming_compaction_deltas_form_one_replayable_block() {
        let mut state = AnthropicStreamState::default();
        let events = [
            json!({"type":"message_start","message":{"id":"msg","model":"claude-opus-5-5"}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"compaction","content":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"compaction_delta","content":"short "}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"compaction_delta","content":"history"}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"compaction"}}),
        ];
        let chunks: Vec<_> = events
            .iter()
            .flat_map(|event| anthropic_event_to_chunks(event, &mut state).unwrap())
            .collect();
        assert_eq!(
            collect_chunks(chunks).choices[0].compaction,
            vec![ContentPart::Compaction {
                output_index: None,
                id: None,
                content: Some("short history".into()),
                encrypted_content: None,
                signature: None,
            }]
        );
    }

    #[test]
    fn data_url_image_becomes_base64_source_and_remote_url_stays_url() {
        let msg = Message {
            role: Role::User,
            content: vec![
                ContentPart::ImageUrl {
                    url: "data:image/png;base64,iVBORw0KGgo=".into(),
                    detail: None,
                },
                ContentPart::ImageUrl {
                    url: "https://example.com/cat.png".into(),
                    detail: None,
                },
            ],
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
        };
        let wire = message_to_anthropic(&msg, false);
        assert_eq!(
            wire["content"][0],
            json!({ "type": "image", "source": {
                "type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo=" } })
        );
        assert_eq!(
            wire["content"][1],
            json!({ "type": "image", "source": { "type": "url", "url": "https://example.com/cat.png" } })
        );
    }

    #[test]
    fn catalog_image_input_capability_becomes_architecture() {
        let vision = anthropic_model_to_info(&json!({"id":"claude-opus-5-5","capabilities":{
            "image_input":{"supported":true},"pdf_input":{"supported":true}}}))
        .unwrap();
        assert_eq!(
            vision.extra["architecture"]["input_modalities"],
            json!(["text", "image"])
        );
        assert_eq!(
            vision.extra["architecture"]["output_modalities"],
            json!(["text"])
        );
        let text_only = anthropic_model_to_info(&json!({"id":"claude-old","capabilities":{
            "image_input":{"supported":false}}}))
        .unwrap();
        assert_eq!(
            text_only.extra["architecture"]["input_modalities"],
            json!(["text"])
        );
        // No capability tree: nothing is claimed, the dataset may fill it in.
        let unknown = anthropic_model_to_info(&json!({"id":"claude-x"})).unwrap();
        assert!(!unknown.extra.contains_key("architecture"));
    }

    #[test]
    fn catalog_compaction_capability_is_reported_when_present() {
        let yes = anthropic_model_to_info(&json!({"id":"claude-opus-5-5","capabilities":{
            "compaction":{"supported":true,"summarize":{"supported":true}}
        }}))
        .unwrap();
        assert_eq!(yes.supports_compaction, Some(true));
        let no = anthropic_model_to_info(&json!({"id":"claude-old","capabilities":{
            "compaction":{"supported":false}
        }}))
        .unwrap();
        assert_eq!(no.supports_compaction, Some(false));
        let threshold_only =
            anthropic_model_to_info(&json!({"id":"threshold-only", "capabilities":{
                "compaction":{"supported":false},
                "context_management":{"compact_20260112":{"supported":true}}
            }}))
            .unwrap();
        assert_eq!(threshold_only.supports_compaction, Some(true));
    }

    #[test]
    fn rejects_incompatible_compaction_before_transport() {
        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.extra
            .insert("compaction".into(), json!({"type":"summarize"}));
        req.extra
            .insert("context_management".into(), json!({"edits":[]}));
        assert!(matches!(
            validate_compaction(&req),
            Err(ModelError::Mapping(_))
        ));

        let mut req = chat_req(vec![Message::text(Role::User, "hi")], vec![]);
        req.messages[0].content.push(ContentPart::Compaction {
            output_index: None,
            id: Some("opaque".into()),
            content: None,
            encrypted_content: Some("ciphertext".into()),
            signature: None,
        });
        assert!(matches!(
            validate_compaction(&req),
            Err(ModelError::Unsupported(_))
        ));
    }

    #[test]
    fn stream_events_emit_incremental_tool_arguments_and_usage() {
        let mut state = AnthropicStreamState {
            model: "fallback".into(),
            ..Default::default()
        };
        let events = [
            json!({
                "type": "message_start",
                "message": {
                    "id": "msg_stream",
                    "model": "claude-sonnet-4",
                    "usage": { "input_tokens": 8, "output_tokens": 1 }
                }
            }),
            json!({
                "type": "content_block_start",
                "index": 1,
                "content_block": { "type": "tool_use", "id": "tu_1", "name": "weather", "input": {} }
            }),
            json!({
                "type": "content_block_delta",
                "index": 1,
                "delta": { "type": "input_json_delta", "partial_json": "{\"city\":\"Par" }
            }),
            json!({
                "type": "content_block_delta",
                "index": 1,
                "delta": { "type": "input_json_delta", "partial_json": "is\"}" }
            }),
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": "tool_use" },
                "usage": { "output_tokens": 6 }
            }),
        ];
        let chunks: Vec<_> = events
            .iter()
            .flat_map(|event| anthropic_event_to_chunks(event, &mut state).unwrap())
            .collect();

        assert!(matches!(&chunks[1], StreamChunk::ToolCall { call, .. }
            if call.id.as_deref() == Some("tu_1") && call.name.as_deref() == Some("weather") && call.arguments.is_none()));
        assert!(matches!(&chunks[2], StreamChunk::ToolCall { call, .. }
            if call.arguments.as_deref() == Some("{\"city\":\"Par")));
        assert!(matches!(&chunks[3], StreamChunk::ToolCall { call, .. }
            if call.arguments.as_deref() == Some("is\"}")));
        let response = collect_chunks(chunks);
        assert_eq!(
            response.choices[0].tool_calls[0].arguments,
            "{\"city\":\"Paris\"}"
        );
        assert_eq!(
            response.choices[0].finish_reason,
            Some(FinishReason::ToolCalls)
        );
        assert_eq!(response.usage.total_tokens, 14);
    }

    #[test]
    fn parses_thinking_signature_and_redacted() {
        let resp = json!({
            "id": "msg_3",
            "model": "claude-opus-4-8",
            "content": [
                { "type": "thinking", "thinking": "step by step", "signature": "sig-xyz" },
                { "type": "redacted_thinking", "data": "ENC" },
                { "type": "text", "text": "answer" },
                { "type": "tool_use", "id": "tu_2", "name": "f", "input": {} }
            ],
            "stop_reason": "tool_use",
            "usage": { "input_tokens": 1, "output_tokens": 2 }
        });
        let chunks = anthropic_to_chunks(resp, "claude-opus-4-8");
        // Reasoning chunks come first and in order: thinking text, its signature, then redacted.
        assert!(
            matches!(&chunks[1], StreamChunk::Thinking { delta, .. } if delta == "step by step")
        );
        assert!(
            matches!(&chunks[2], StreamChunk::ThinkingSignature { signature, .. } if signature == "sig-xyz")
        );
        assert!(matches!(&chunks[3], StreamChunk::RedactedThinking { data, .. } if data == "ENC"));
        assert!(matches!(&chunks[4], StreamChunk::Content { delta, .. } if delta == "answer"));
        assert!(matches!(&chunks[5], StreamChunk::ToolCall { .. }));
    }

    #[test]
    fn serializes_thinking_with_signature_before_tool_use() {
        let assistant = Message {
            role: Role::Assistant,
            content: vec![
                ContentPart::Thinking {
                    thinking: "reasoning".into(),
                    signature: Some("sig-abc".into()),
                },
                ContentPart::Text {
                    text: "calling tool".into(),
                },
            ],
            tool_calls: vec![llmleaf_model::ToolCall {
                id: "tu_1".into(),
                name: "get_weather".into(),
                arguments: "{\"city\":\"Paris\"}".into(),
            }],
            tool_call_id: None,
            name: None,
        };
        let req = chat_req(vec![assistant], vec![]);
        let wire = request_to_anthropic(&req, None);
        let blocks = wire["messages"][0]["content"].as_array().unwrap();
        // The on-tool-call case: thinking (with signature) leads, then text, then the tool_use it
        // justifies — the exact order Anthropic requires to accept a continued thinking+tool turn.
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[0]["type"], "thinking");
        assert_eq!(blocks[0]["thinking"], "reasoning");
        assert_eq!(blocks[0]["signature"], "sig-abc");
        assert_eq!(blocks[1]["type"], "text");
        assert_eq!(blocks[2]["type"], "tool_use");
        assert_eq!(blocks[2]["id"], "tu_1");
    }

    #[test]
    fn serializes_thinking_without_signature_omits_the_field() {
        let assistant = Message {
            role: Role::Assistant,
            content: vec![ContentPart::Thinking {
                thinking: "bare".into(),
                signature: None,
            }],
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
        };
        // A non-Claude model: Claude itself is never sent an unsigned block (see
        // `unsigned_thinking_is_not_replayed_to_claude`).
        let mut req = chat_req(vec![assistant], vec![]);
        req.model = "kimi-k2".into();
        let wire = request_to_anthropic(&req, None);
        let block = &wire["messages"][0]["content"][0];
        assert_eq!(block["type"], "thinking");
        assert_eq!(block["thinking"], "bare");
        assert!(block.get("signature").is_none());
    }

    #[test]
    fn prompt_cache_setting_shapes() {
        assert_eq!(
            prompt_cache(&cache_setting(json!(true))),
            Some(CacheTtl::FiveMinutes)
        );
        assert_eq!(
            prompt_cache(&cache_setting(json!("5m"))),
            Some(CacheTtl::FiveMinutes)
        );
        assert_eq!(
            prompt_cache(&cache_setting(json!("1h"))),
            Some(CacheTtl::OneHour)
        );
        assert_eq!(
            prompt_cache(&cache_setting(json!({ "ttl": "1h" }))),
            Some(CacheTtl::OneHour)
        );
        assert_eq!(prompt_cache(&cache_setting(json!(false))), None);
        // An absent setting disables caching (the wire request is left untouched).
        assert_eq!(prompt_cache(&ProviderCx::default()), None);
    }

    #[test]
    fn caches_system_prefix_and_conversation() {
        let req = chat_req(
            vec![
                Message::text(Role::System, "be terse"),
                Message::text(Role::User, "hi"),
            ],
            vec![],
        );
        let wire = request_to_anthropic(&req, Some(CacheTtl::FiveMinutes));
        // System becomes a one-block list carrying a 5-minute (ttl-less) breakpoint.
        let sys = &wire["system"][0];
        assert_eq!(sys["text"], "be terse");
        assert_eq!(sys["cache_control"], json!({ "type": "ephemeral" }));
        // The last (here only) message also carries a breakpoint on its final content block.
        let last = wire["messages"].as_array().unwrap().last().unwrap();
        let block = last["content"].as_array().unwrap().last().unwrap();
        assert_eq!(block["cache_control"], json!({ "type": "ephemeral" }));
    }

    #[test]
    fn cache_ttl_one_hour_names_ttl() {
        let req = chat_req(
            vec![
                Message::text(Role::System, "sys"),
                Message::text(Role::User, "hi"),
            ],
            vec![],
        );
        let wire = request_to_anthropic(&req, Some(CacheTtl::OneHour));
        assert_eq!(
            wire["system"][0]["cache_control"],
            json!({ "type": "ephemeral", "ttl": "1h" })
        );
    }

    #[test]
    fn caches_tool_list_when_no_system() {
        let tool = ToolDef {
            name: "get_weather".into(),
            description: Some("weather".into()),
            parameters: json!({ "type": "object" }),
        };
        let req = chat_req(vec![Message::text(Role::User, "hi")], vec![tool]);
        let wire = request_to_anthropic(&req, Some(CacheTtl::FiveMinutes));
        // With no system prompt, the prefix breakpoint lands on the last tool instead.
        let tools = wire["tools"].as_array().unwrap();
        assert_eq!(
            tools.last().unwrap()["cache_control"],
            json!({ "type": "ephemeral" })
        );
        assert!(wire.get("system").is_none());
    }

    #[test]
    fn no_cache_control_when_disabled() {
        let req = chat_req(
            vec![
                Message::text(Role::System, "sys"),
                Message::text(Role::User, "hi"),
            ],
            vec![],
        );
        let wire = request_to_anthropic(&req, None);
        // System stays a bare string; nothing anywhere is stamped with cache_control.
        assert_eq!(wire["system"], "sys");
        assert!(!wire.to_string().contains("cache_control"));
    }

    /// A provider over a fake upstream that records every URL it is sent and answers `body`.
    fn recording(body: Value) -> (AnthropicProvider, Arc<std::sync::Mutex<Vec<String>>>) {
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
        (AnthropicProvider::new(&transports), seen)
    }

    #[tokio::test]
    async fn batch_ids_stay_inside_the_batches_collection() {
        let (p, seen) =
            recording(json!({ "id": "msgbatch_1", "processing_status": "in_progress" }));
        let cx = ProviderCx::default();
        p.batch_retrieve("msgbatch_1", &cx).await.unwrap();
        p.batch_cancel("msgbatch_1", &cx).await.unwrap();
        p.batch_retrieve("../../v1/organizations/api_keys?limit=100#", &cx)
            .await
            .unwrap();
        assert_eq!(
            *seen.lock().unwrap(),
            [
                "https://api.anthropic.com/v1/messages/batches/msgbatch_1",
                "https://api.anthropic.com/v1/messages/batches/msgbatch_1/cancel",
                "https://api.anthropic.com/v1/messages/batches/..%2F..%2Fv1%2Forganizations%2Fapi_keys%3Flimit%3D100%23",
            ]
        );
        for bad in ["..", ".", "", "ant\x1f../x"] {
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
        assert_eq!(seen.lock().unwrap().len(), 3);
    }
}
