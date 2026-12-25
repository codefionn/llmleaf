//! One config-driven provider for the entire OpenAI-compatible family.
//!
//! Every brand here speaks the same wire format ([`crate::openai_wire`]); they differ only in
//! endpoint, auth header, URL shape, and a couple of optional headers. So instead of N near-identical
//! structs we have one [`OpenAiCompatProvider`] parameterized by a small [`Brand`] table. Adding a new
//! compatible vendor is a single row — no new mapping code. This is the SOUL "push work to the edges"
//! decision filter in practice: quirks live in the provider layer, the core stays oblivious.

use async_trait::async_trait;
use futures::{stream, StreamExt};
use llmleaf_model::{
    collect_chunks, AudioChunk, AudioStream, BatchCounts, BatchHandle, BatchItem, BatchOutcome,
    BatchResult, BatchResultStream, BatchSpec, BatchStatus, ChatRequest, DecisionsRequest,
    DecisionsResponse, EmbeddingRequest, EmbeddingResponse, Modality, ModelError, ModelInfo,
    RerankRequest, RerankResponse, ResponseStream, SpeechRequest, Thinking, TranscriptionRequest,
    TranscriptionResponse, VoiceInfo,
};
use llmleaf_provider::{
    refuse_previous_response, OAuthClientAuth, OAuthDefaults, OAuthRequestFormat, Provider,
    ProviderCx, RealtimeParams, RealtimePeer,
};
use serde_json::{json, Map, Value};

use std::sync::Arc;

use crate::batch::{build_jsonl, jsonl_result_stream};
use crate::decisions::{decisions_request_to_wire, decisions_response_from_wire};
use crate::http::{post_json, send_checked};
use crate::openai_responses_wire::{
    needs_chat_completions, openai_responses_sse_to_stream, openai_responses_to_chunks,
    request_to_openai_responses, requires_responses, ResponsesFlavor,
};
use crate::openai_wire::{
    audio_content_type, decode_speech_envelope, embedding_request_to_openai,
    mistral_voices_to_canonical, openai_error_frame, openai_speech_model, openai_sse_to_stream,
    openai_sse_to_stream_checked, openai_to_chunks, openai_to_embeddings, openai_to_rerank,
    openai_to_transcription, openai_voices, openai_wire_models_to_canonical,
    openrouter_to_transcription, refuse_shared_state_fields, request_to_openai_with,
    rerank_request_to_openai, speech_request_to_openai, transcription_request_to_openrouter,
    ReasoningReplay,
};
use crate::transport::{
    path_segment, HttpRequest, HttpTransport, MultipartForm, RealtimeTransport, Transports,
};

/// How a brand presents its API key.
#[derive(Clone, Copy, Debug)]
pub enum AuthStyle {
    /// `Authorization: Bearer <key>` — the OpenAI default.
    Bearer,
    /// A bespoke header carrying the raw key (e.g. Azure's `api-key`).
    ApiKeyHeader(&'static str),
}

/// A brand's upstream OAuth 2 support: whether it accepts OAuth 2 access tokens as `Authorization:
/// Bearer`, and whose identity platform fills the token-request defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrandOAuth {
    /// Static API keys only.
    Unsupported,
    /// Microsoft Entra ID: `login.microsoftonline.com/{settings.tenant_id}`, Cognitive Services scope.
    AzureEntra,
    /// Databricks OAuth M2M: the workspace's `/oidc/v1/token`, `all-apis` scope.
    Databricks,
    /// Hugging Face OAuth apps: `huggingface.co/oauth/token`.
    HuggingFace,
    /// OpenAI workload identity federation: an RFC 8693 token exchange at `auth.openai.com`.
    OpenAi,
    /// Accepts OAuth 2 bearers but brings no defaults: the operator names the token endpoint.
    Generic,
}

/// Which batch dialect a brand's upstream speaks. The OpenAI-wire family is *not* uniform here: most
/// brands that speak OpenAI chat have no batch API at all, a few mirror OpenAI's `/v1/batches` +
/// `/v1/files` exactly, and Mistral has its own `/v1/batch/jobs` shape. Batch is therefore opt-in per
/// brand (default [`BatchFlavor::Unsupported`]), enabled only where the wire is confirmed to match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchFlavor {
    /// No batch API (the default): [`Provider::batch_create`] et al. return `Unsupported`.
    Unsupported,
    /// OpenAI's reference shape: upload JSONL to `/files` (purpose=batch) → `POST /batches` →
    /// `GET /batches/{id}` → results via the output file. Covers OpenAI, Groq, Moonshot.
    OpenAi,
    /// Mistral's "jobs" shape: upload JSONL to `/files` (purpose=batch) → `POST /batch/jobs` →
    /// `GET /batch/jobs/{id}` → results via the output file.
    MistralJobs,
    /// Together's shape: OpenAI-wire, but the file upload uses `purpose=batch-api`, the create body
    /// omits `completion_window`, the create *response* wraps the batch under a `job` key, and there is
    /// no `request_counts` object. Per-request bodies and result lines are OpenAI-shaped.
    Together,
    /// Baidu AI Cloud Qianfan's OpenAI-shaped batch API. Its transport and result objects match the
    /// OpenAI flavor, but JSONL request lines and the create body's `endpoint` name the versioned
    /// `/v2/chat/completions` path (or `/v1` when an international endpoint override is used).
    Qianfan,
    /// Azure OpenAI's shape: OpenAI-wire result/line bodies, but batch is resource-scoped at
    /// `/openai/batches` (never deployment-scoped) with an `?api-version=` query, files at
    /// `/openai/files`, and the create `endpoint` is `/chat/completions` (no `/v1`). Per-line
    /// `body.model` is the deployment name. Auth is the `api-key` header (already set by [`AuthStyle`]).
    AzureOpenAi,
}

/// How a brand builds its request URL.
#[derive(Clone, Copy, Debug)]
pub enum UrlStyle {
    /// `<endpoint>/chat/completions` — the OpenAI default.
    Standard,
    /// `<endpoint>/openai/deployments/<model>/chat/completions?api-version=<v>` — Azure OpenAI.
    Azure,
}

/// Which chat wire a brand serves. OpenAI-wire is not uniform here: OpenAI and xAI have made the
/// Responses API (`POST /responses`) their primary chat surface, while the rest of the family still
/// defaults to the older `/chat/completions`. This selects the request/response mapping and the endpoint
/// path; the choice is a brand default an operator can override per instance via `settings.chat_api`
/// and, for audio-bearing requests only, `settings.chat_with_audio_input_api`. A request can also
/// transparently fall back to [`ChatApi::Completions`] when it carries chat-only fields the Responses
/// endpoint rejects (see [`crate::openai_responses_wire::needs_chat_completions`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatApi {
    /// The classic `/chat/completions` dialect ([`crate::openai_wire`]).
    Completions,
    /// OpenAI's Responses API `/responses` ([`crate::openai_responses_wire`]).
    Responses,
}

/// Cerebras's *public*, unauthenticated model catalog (`GET /public/v1/models`). Far richer than the
/// authed `/v1/models` (which lists ids only): it reports per-token `pricing`, nested `limits`
/// (`max_context_length`, `max_completion_tokens`, rate limits), `capabilities`, `architecture`, and
/// `quantization`. This is the "specific" Cerebras list endpoint — selected via
/// [`Brand::models_url_override`] and read by the shared [`crate::openai_wire::openai_wire_models_to_canonical`].
/// It is on a different host path than the chat base, so it is a fixed URL rather than `<endpoint>/models`.
const CEREBRAS_PUBLIC_MODELS_URL: &str = "https://api.cerebras.ai/public/v1/models";

/// DeepInfra's public rich catalog is not mounted below its OpenAI-compatible `/v1/openai` base.
/// It needs no authentication and returns a bare array whose model identifier is `model_name`.
const DEEPINFRA_PUBLIC_MODELS_URL: &str = "https://api.deepinfra.com/models/list";

/// xAI's richer language-model listing includes modalities and aliases in addition to the standard
/// `/models` fields. The shared tolerant parser accepts its `models` wrapper.
const XAI_LANGUAGE_MODELS_URL: &str = "https://api.x.ai/v1/language-models";

/// Exact chat IDs in Z.AI's published chat-completion `model` enum. GLM-OCR belongs to layout
/// parsing, not chat. Source (checked 2026-12-08; GLM-5.4 and the GLM-5.3 family now appear in the
/// general endpoint's enum): <https://docs.z.ai/api-reference/llm/chat-completion>
const ZAI_MODELS: &[&str] = &[
    "glm-5.4",
    "glm-5.3",
    "glm-5.3-flash",
    "glm-5.3-flashx",
    "glm-5.2",
    "glm-5.1",
    "glm-5-turbo",
    "glm-5",
    "glm-4.7",
    "glm-4.7-flash",
    "glm-4.7-flashx",
    "glm-4.6",
    "glm-4.5",
    "glm-4.5-air",
    "glm-4.5-x",
    "glm-4.5-airx",
    "glm-4.5-flash",
    "glm-4-32b-0414-128k",
    "glm-5v-turbo",
    "glm-4.6v",
    "autoglm-phone-multilingual",
    "glm-4.6v-flash",
    "glm-4.6v-flashx",
    "glm-4.5v",
];

/// Current GLM Coding Plan IDs ("All plans support GLM-5.4, GLM-5.3 and GLM-5.3-Flash"). The older
/// rows remain callable compatibility IDs. Source: <https://docs.z.ai/devpack/faq>
const ZAI_CODING_MODELS: &[&str] = &[
    "glm-5.4",
    "glm-5.3",
    "glm-5.3-flash",
    "glm-5-turbo",
    "glm-4.7",
    "glm-5.2",
    "glm-5.1",
];

const MINIMAX_MODELS: &[&str] = &[
    "MiniMax-M2.7",
    "MiniMax-M2.7-highspeed",
    "MiniMax-M2.5",
    "MiniMax-M2.5-highspeed",
    "MiniMax-M2.1",
    "MiniMax-M2.1-highspeed",
    "MiniMax-M2",
    "M2-her",
];
const MINIMAX_TOKEN_PLAN_MODELS: &[&str] = &["MiniMax-M2.7", "MiniMax-M2.7-highspeed"];

/// Kimi Code IDs; K3, 1M context, and HighSpeed availability depend on membership tier.
/// Source: <https://www.kimi.com/code/docs/en/kimi-code/models.html>
const KIMI_CODING_MODELS: &[&str] = &[
    "k3",
    "k3-256k",
    "kimi-for-coding",
    "kimi-for-coding-highspeed",
];

fn documented_models(brand: &Brand) -> Option<Vec<ModelInfo>> {
    let ids = brand.documented_models?;
    Some(
        ids.iter()
            .map(|id| {
                let mut info = ModelInfo::new(*id);
                info.modality = Some(Modality::Llm);
                if !brand.allow_pricing_enrichment {
                    info.allow_pricing_enrichment = Some(false);
                }
                info
            })
            .collect(),
    )
}

/// The per-brand quirk table. Endpoints are *defaults*: an operator may override `endpoint` in config.
#[derive(Clone, Copy, Debug)]
pub struct Brand {
    pub name: &'static str,
    pub default_endpoint: &'static str,
    pub auth: AuthStyle,
    pub url_style: UrlStyle,
    /// Azure-only default `api-version` (empty for non-Azure brands).
    pub default_api_version: &'static str,
    /// Output-cap field name. `max_completion_tokens` for OpenAI/Azure/xAI (their o-series/reasoning
    /// models reject the deprecated `max_tokens`); `max_tokens` for the rest.
    pub max_tokens_field: &'static str,
    /// Whether this brand's upstream serves real SSE streaming (`stream:true` +
    /// `stream_options.include_usage`). Default `true`; a couple of local servers that may choke on
    /// `stream_options` keep the collect-then-rechunk path (`false`).
    pub supports_stream: bool,
    /// Whether this brand's Chat Completions surface accepts `input_audio` content parts. Kept
    /// conservative: only documented brands opt in; an operator can enable a compatible/self-hosted
    /// endpoint with `settings.audio_input = true`.
    pub audio_input: bool,
    /// Whether this brand exposes a native OpenAI-Realtime WebSocket upstream (OpenAI and llmleaf). When
    /// `false`, [`Provider::realtime`] returns `Unsupported` and the core bridges over chat streaming.
    pub realtime_native: bool,
    /// Whether `/audio/transcriptions` takes OpenRouter's JSON+base64 body instead of the OpenAI
    /// multipart upload. `true` only for OpenRouter, whose endpoint rejects `multipart/form-data`.
    pub transcription_json_base64: bool,
    /// Whether this brand's upstream exposes a real `GET /audio/voices` listing (Mistral does). When
    /// `true`, [`Provider::voices`] fetches the live catalog; when `false`, voices come from a documented
    /// static catalog (OpenAI) or an operator-declared one, never a guess.
    pub voices_api: bool,
    /// Whether this brand's `GET /models` catalog names each speech model's voices under
    /// `supported_voices` (OpenRouter does). [`Provider::voices`] then reads them from there.
    pub catalog_voices: bool,
    /// The request field `/audio/speech` reads the voice from: `voice` everywhere except Mistral, whose
    /// schema calls it `voice_id` and ignores an unknown `voice`.
    pub speech_voice_field: &'static str,
    /// Whether this brand's upstream exposes a usable `GET /models` listing. When `true`,
    /// [`Provider::models`] fetches the live catalog and parses it tolerantly (OpenAI id-only,
    /// OpenRouter context+pricing, Together's bare array, Cerebras's rich public catalog, …). When
    /// `false`, [`Brand::documented_models`] is used if present; otherwise the namespace remains
    /// honestly non-enumerable rather than guessing a catalog.
    pub models_api: bool,
    /// Exact documented model IDs used only when the upstream has no usable list-models endpoint.
    pub documented_models: Option<&'static [&'static str]>,
    /// Whether documented rows may inherit USD rates from the bundled dataset. Subscription plans
    /// disable this because their quota/credit billing differs from pay-as-you-go rates.
    pub allow_pricing_enrichment: bool,
    /// A fixed, brand-specific list-models URL that overrides the default `<endpoint>/models`. Used for
    /// unauthenticated public catalogs on a different host/path than inference: Cerebras's rich public
    /// endpoint ([`CEREBRAS_PUBLIC_MODELS_URL`]) and DeepInfra's ([`DEEPINFRA_PUBLIC_MODELS_URL`]).
    /// `None` (the default) builds the standard per-endpoint URL
    /// ([`OpenAiCompatProvider::models_url`]). Only consulted when `models_api` is `true`.
    pub models_url_override: Option<&'static str>,
    /// Extra query string appended to the default `<endpoint>/models` URL (no leading `?`/`&` — the
    /// builder picks the right separator). Needed for brands whose `GET /models` hides part of the
    /// catalog behind a filter that defaults to a subset: OpenRouter defaults `output_modalities=text`,
    /// so TTS models (audio output) are omitted unless `output_modalities=all` is sent — without this
    /// the catalog can never enumerate a text-to-speech model. Empty (the default) appends nothing.
    /// Ignored when [`Brand::models_url_override`] is set (that URL is used verbatim).
    pub models_query: &'static str,
    /// Whether this brand's `/models` listing flags decommissioned models with `active: false` and they
    /// should be omitted from the catalog. Groq is the one brand that does this — its listing keeps a
    /// model for a grace period after it is retired, marked `active: false`; advertising it as a live
    /// model would let a consumer route to one that no longer serves. Default `false`: every other
    /// brand's listing carries no such flag, so nothing is dropped and the shared parser's "never drop an
    /// id-bearing model" contract is unaffected. The drop happens in the provider layer (the `active`
    /// flag rides verbatim in `extra` via [`crate::openai_wire::openai_wire_models_to_canonical`]), never
    /// in that shared parser — the quirk stays at the edge. Only consulted when `models_api` is `true`.
    pub filter_inactive_models: bool,
    /// Whether this brand's upstream wraps every response — success and failure alike, even at HTTP
    /// 200 — in MiniMax's legacy `base_resp` envelope (`{"status_code": N, "status_msg": "…"}`), where
    /// a non-zero `status_code` IS the error regardless of the HTTP status. When `true`, chat and
    /// embeddings responses are classified through [`base_resp_error`] before canonical mapping (a
    /// JSON body answering a stream request is detected by content type), so a smuggled quota/auth
    /// error surfaces as the honest [`ModelError::Upstream`] it stands for instead of an empty
    /// response or a `Mapping` error. `false` (the default) adds no check — no other brand ships the
    /// envelope, and the shared parsers stay quirk-free (the drop happens at this provider edge).
    pub base_resp_envelope: bool,
    /// Whether this brand's upstream serves a Jina/Cohere-compatible `/v1/rerank` endpoint. `true` for
    /// Together and OpenRouter (both document one); `false` (the default) leaves [`Provider::rerank`]
    /// returning `Unsupported` — which routing falls past *without* a health penalty — unless an operator
    /// opts a self-hosted OpenAI-wire base (vLLM/Infinity/TEI/…) in with `settings.rerank_api = true`.
    /// The quirk stays at this edge; the shared rerank wire mapping in [`crate::openai_wire`] is uniform.
    pub rerank_api: bool,
    /// Which batch dialect this brand speaks (default [`BatchFlavor::Unsupported`]).
    pub batch_flavor: BatchFlavor,
    /// Which chat wire this brand serves by default ([`ChatApi::Completions`] for most brands;
    /// OpenAI, Meta, xAI, and Perplexity use the Responses API as their primary surface). Overridable
    /// per instance via `settings.chat_api`, with `settings.chat_with_audio_input_api` taking
    /// precedence for audio.
    pub chat_api: ChatApi,
    /// Which Responses-wire flavor the brand's `POST /responses` endpoint speaks (see
    /// [`ResponsesFlavor`]): [`ResponsesFlavor::OpenRouter`] for OpenRouter's beta endpoint (open
    /// reasoning + signature replay), [`ResponsesFlavor::Groq`] for Groq, [`ResponsesFlavor::Llmleaf`]
    /// for a chained llmleaf node, [`ResponsesFlavor::OpenAi`] for everyone else. Only consulted when
    /// the effective chat API is [`ChatApi::Responses`].
    pub responses_flavor: ResponsesFlavor,
    /// How this brand's Chat Completions surface wants a prior assistant turn's reasoning back
    /// ([`ReasoningReplay`], applied by the shared wire mapping). Stock OpenAI has no input field for
    /// it, so the default drops it. These vendors document a field and, for thinking models in a tool
    /// loop, answer HTTP 400 when it is missing:
    /// - DeepSeek ([`ReasoningReplay::ReasoningContent`]): "for requests that include tools, the
    ///   reasoning_content must be fully passed back to the API in all subsequent requests"
    ///   (<https://api-docs.deepseek.com/guides/thinking_mode>).
    /// - Moonshot/Kimi (`ReasoningContent`): "you must keep the reasoning_content from the assistant
    ///   message in the current turn's tool call within the context, otherwise an error will be
    ///   thrown" (<https://platform.kimi.ai/docs/guide/use-thinking-models>).
    /// - Z.AI (`ReasoningContent`): Preserved Thinking replays prior `reasoning_content` verbatim
    ///   (<https://docs.z.ai/guides/capabilities/thinking-mode>).
    /// - OpenRouter ([`ReasoningReplay::ReasoningDetails`]): `reasoning_details` must come back
    ///   unmodified so signed reasoning (Claude signatures, Gemini 3 thought signatures, which Gemini
    ///   3 validates strictly on function calling) survives a tool loop
    ///   (<https://openrouter.ai/docs/use-cases/reasoning-tokens>).
    pub reasoning_replay: ReasoningReplay,
    /// A brand-specific `reasoning_effort` vocabulary for the canonical [`Thinking`] ladder on Chat
    /// Completions, overriding the shared OpenAI low/medium/high mapping. `None` (the default) keeps
    /// the shared mapping. Used where the vendor's accepted set differs and the shared spelling is
    /// either rejected or loses the top rung (DeepSeek: [`deepseek_effort`]; Z.AI: [`zai_effort`]).
    pub reasoning_effort_ladder: Option<fn(Thinking) -> &'static str>,
    /// Whether this brand's upstream accepts OAuth 2 access tokens in place of its API key, and which
    /// identity platform supplies the token-request defaults. [`BrandOAuth::Unsupported`] (the
    /// default) refuses a `[providers.oauth]` block for the brand.
    pub oauth: BrandOAuth,
}

impl Brand {
    /// Resolve a config `kind` to its quirk table. Returns `None` for kinds this build doesn't know.
    pub fn for_kind(kind: &str) -> Option<Brand> {
        // `b` = legacy `max_tokens`; `bc` = current `max_completion_tokens`.
        let b = |name, default_endpoint, auth| Brand {
            name,
            default_endpoint,
            auth,
            url_style: UrlStyle::Standard,
            default_api_version: "",
            max_tokens_field: "max_tokens",
            supports_stream: true,
            audio_input: false,
            realtime_native: false,
            transcription_json_base64: false,
            voices_api: false,
            catalog_voices: false,
            speech_voice_field: "voice",
            models_api: false,
            documented_models: None,
            allow_pricing_enrichment: true,
            models_url_override: None,
            models_query: "",
            filter_inactive_models: false,
            base_resp_envelope: false,
            rerank_api: false,
            batch_flavor: BatchFlavor::Unsupported,
            chat_api: ChatApi::Completions,
            responses_flavor: ResponsesFlavor::OpenAi,
            reasoning_replay: ReasoningReplay::Drop,
            reasoning_effort_ladder: None,
            oauth: BrandOAuth::Unsupported,
        };
        let bc = |name, default_endpoint, auth| Brand {
            name,
            default_endpoint,
            auth,
            url_style: UrlStyle::Standard,
            default_api_version: "",
            max_tokens_field: "max_completion_tokens",
            supports_stream: true,
            audio_input: false,
            realtime_native: false,
            transcription_json_base64: false,
            voices_api: false,
            catalog_voices: false,
            speech_voice_field: "voice",
            models_api: false,
            documented_models: None,
            allow_pricing_enrichment: true,
            models_url_override: None,
            models_query: "",
            filter_inactive_models: false,
            base_resp_envelope: false,
            rerank_api: false,
            batch_flavor: BatchFlavor::Unsupported,
            chat_api: ChatApi::Completions,
            responses_flavor: ResponsesFlavor::OpenAi,
            reasoning_replay: ReasoningReplay::Drop,
            reasoning_effort_ladder: None,
            oauth: BrandOAuth::Unsupported,
        };
        Some(match kind {
            // OpenAI has a native Realtime WebSocket upstream, and its primary chat surface is now the
            // Responses API (`POST /responses`) — every OpenAI chat model serves on it, so it is the
            // brand default (an operator can pin it back with `chat_api`).
            "openai" => Brand {
                realtime_native: true,
                // Workload identity federation: an external identity token (Kubernetes, CI, a cloud
                // ID token) exchanged for a short-lived API token at auth.openai.com.
                oauth: BrandOAuth::OpenAi,
                models_api: true,
                batch_flavor: BatchFlavor::OpenAi,
                chat_api: ChatApi::Responses,
                audio_input: true,
                ..bc("openai", "https://api.openai.com/v1", AuthStyle::Bearer)
            },
            // Meta Model API superseded the retired hosted Llama API. Its primary surface is the
            // OpenAI-compatible Responses API, with Chat Completions available as an operator override.
            // The authenticated `/models` catalog is OpenAI-shaped and may additionally carry an
            // optional `metadata` object; the tolerant shared parser preserves that object verbatim.
            "meta" | "meta-ai" | "meta-model-api" | "muse" => Brand {
                models_api: true,
                chat_api: ChatApi::Responses,
                ..bc("meta", "https://api.meta.ai/v1", AuthStyle::Bearer)
            },
            // OpenRouter's `/audio/transcriptions` takes a JSON body with base64 audio, not the OpenAI
            // multipart upload every other brand uses — flag it so `transcribe` sends the right shape.
            "openrouter" => Brand {
                transcription_json_base64: true,
                catalog_voices: true,
                models_api: true,
                audio_input: true,
                // OpenRouter serves `POST /api/v1/rerank` (Cohere/Jina-shaped, documents may be
                // multimodal objects) — routed to the shared rerank wire.
                rerank_api: true,
                // OpenRouter's `/models` defaults to `output_modalities=text`; without `=all` the
                // catalog omits TTS models (audio output), so a speech model could never be listed.
                models_query: "output_modalities=all",
                // OpenRouter serves its own Responses endpoint (`POST /api/v1/responses`, currently
                // beta) in the OpenRouter flavor: open reasoning + per-item signatures replay across
                // its providers, and usage carries the routed cost. The default chat wire stays
                // completions while the endpoint is beta — opt in with `chat_api = "responses"`.
                responses_flavor: ResponsesFlavor::OpenRouter,
                // Signed reasoning (Claude/Gemini behind the router) must round-trip on tool loops.
                reasoning_replay: ReasoningReplay::ReasoningDetails,
                ..b(
                    "openrouter",
                    "https://openrouter.ai/api/v1",
                    AuthStyle::Bearer,
                )
            },
            // Requesty is a multi-provider gateway like OpenRouter: OpenAI wire, `provider/model`
            // ids (e.g. `openai/gpt-4o`), and the same HTTP-Referer/X-Title attribution headers
            // (carried by the passthrough settings). Its router normalizes `max_tokens`.
            "requesty" => Brand {
                models_api: true,
                ..b(
                    "requesty",
                    "https://router.requesty.ai/v1",
                    AuthStyle::Bearer,
                )
            },
            // Amazon Bedrock's OpenAI-compatible "Mantle" data-plane surface. The endpoint is
            // regional, so operators supply the full `/v1` base (for example
            // `https://bedrock-mantle.us-east-1.api.aws/v1`). Bedrock API keys authenticate as plain
            // bearer tokens; IAM/SigV4 and the native Converse dialect are deliberately separate
            // future transport work.
            "bedrock" | "amazon-bedrock" | "aws-bedrock" => Brand {
                models_api: true,
                ..b("bedrock", "", AuthStyle::Bearer)
            },
            // Hugging Face's multi-backend router is OpenAI-compatible and uses provider-selection
            // suffixes in the model id (`:fastest`, `:cheapest`, or an explicit backend).
            "huggingface" | "hugging-face" | "hf" => Brand {
                models_api: true,
                // Hugging Face OAuth access tokens (an OAuth app granted the `inference-api` scope)
                // authenticate the router like a user access token does.
                oauth: BrandOAuth::HuggingFace,
                ..b(
                    "huggingface",
                    "https://router.huggingface.co/v1",
                    AuthStyle::Bearer,
                )
            },
            // DeepInfra's OpenAI facade covers chat and embeddings. Its public catalog lives outside
            // this `/v1/openai` base, returns a bare array, and keys entries by `model_name`; the shared
            // tolerant catalog parser understands that shape and preserves its rich vendor fields.
            "deepinfra" | "deep-infra" => Brand {
                models_api: true,
                models_url_override: Some(DEEPINFRA_PUBLIC_MODELS_URL),
                ..b(
                    "deepinfra",
                    "https://api.deepinfra.com/v1/openai",
                    AuthStyle::Bearer,
                )
            },
            // Workers AI's compatible URL contains the customer's account id, so the endpoint is
            // required in config: `https://api.cloudflare.com/client/v4/accounts/<id>/ai/v1`.
            "cloudflare" | "workers-ai" | "cloudflare-workers-ai" => {
                b("cloudflare", "", AuthStyle::Bearer)
            }
            // OCI's compatible surface is regional; use the full regional `/openai/v1` endpoint and
            // a Generative AI service API key. OCI IAM request signing is later transport work.
            "oci" | "oracle" | "oci-generative-ai" => b("oci", "", AuthStyle::Bearer),
            // A Databricks workspace is tenant-specific. The configured endpoint is its OpenAI client
            // base (currently `https://<workspace>/ai-gateway/mlflow/v1`), immediately preceding
            // `/chat/completions`.
            // Besides personal access tokens it takes OAuth M2M tokens from the workspace's own
            // `/oidc/v1/token` endpoint (service principal + `all-apis` scope).
            "databricks" | "databricks-model-serving" => Brand {
                oauth: BrandOAuth::Databricks,
                ..b("databricks", "", AuthStyle::Bearer)
            },
            // NIM 2.x exposes the vLLM OpenAI-compatible surface. Local deployments conventionally
            // listen on :8000; an endpoint override addresses remote or differently bound instances.
            "nvidia-nim" | "nim" => Brand {
                models_api: true,
                ..b("nvidia-nim", "http://localhost:8000/v1", AuthStyle::Bearer)
            },
            // Groq lists models at `<base>/models` (its base already carries `/openai/v1`, so the
            // standard `<endpoint>/models` shape resolves to `https://api.groq.com/openai/v1/models`) and
            // mirrors OpenAI's batch shape. Its listing is the one that flags retired-but-still-listed
            // models with `active: false` — drop those so the catalog only advertises live models.
            // Groq also serves its own Responses API (the standard `<endpoint>/responses` shape resolves
            // to the documented `https://api.groq.com/openai/v1/responses`), speaking the Groq flavor:
            // open unsigned reasoning replay, no `include`/encrypted reasoning. It is beta, so like
            // OpenRouter the default stays chat completions — opt in with `chat_api = "responses"`.
            "groq" => Brand {
                models_api: true,
                filter_inactive_models: true,
                batch_flavor: BatchFlavor::OpenAi,
                responses_flavor: ResponsesFlavor::Groq,
                ..b("groq", "https://api.groq.com/openai/v1", AuthStyle::Bearer)
            },
            // DeepSeek's base has no `/v1` segment (verified against official docs). Thinking mode
            // (on by default for current models) requires earlier reasoning back on tool-call turns, and
            // its `reasoning_effort` vocabulary is none/low/high/max — see the two fields below.
            "deepseek" => Brand {
                models_api: true,
                reasoning_replay: ReasoningReplay::ReasoningContent,
                reasoning_effort_ladder: Some(deepseek_effort),
                ..b("deepseek", "https://api.deepseek.com", AuthStyle::Bearer)
            },
            // Baidu AI Cloud Qianfan's current mainland API is OpenAI-compatible at `/v2`: API keys
            // use bearer auth, chat streams accept `stream_options.include_usage`, embeddings and
            // the rich model catalog use the standard paths, and `/rerank` uses the shared
            // Jina/Cohere-shaped request/response mapping. The international service exposes the
            // same core wire at `https://api.baiduqianfan.ai/v1` via an `endpoint` override.
            "baidu" | "qianfan" | "baidu-qianfan" | "baidu-ai-cloud" => Brand {
                models_api: true,
                rerank_api: true,
                batch_flavor: BatchFlavor::Qianfan,
                ..b(
                    "baidu-qianfan",
                    "https://qianfan.baidubce.com/v2",
                    AuthStyle::Bearer,
                )
            },
            // xAI deprecates max_tokens in favor of max_completion_tokens. Its Responses API
            // (`https://api.x.ai/v1/responses`) is its documented-preferred chat surface ("the preferred
            // way of interacting with our models via API") and speaks the stock OpenAI flavor — `store`
            // and `include: ["reasoning.encrypted_content"]` are both documented, so the statelessness
            // defaults apply verbatim — so like OpenAI it is the brand default. The 404/405 downgrade
            // still covers an upstream without it, and an operator can pin `chat_api = "completions"`.
            "xai" | "grok" => Brand {
                chat_api: ChatApi::Responses,
                models_api: true,
                models_url_override: Some(XAI_LANGUAGE_MODELS_URL),
                ..bc("xai", "https://api.x.ai/v1", AuthStyle::Bearer)
            },
            // Mistral exposes a real `GET /v1/audio/voices` listing — fetch it live. Its batch API is
            // its own "jobs" dialect (`/v1/batch/jobs`), not OpenAI's `/v1/batches`.
            "mistral" => Brand {
                voices_api: true,
                speech_voice_field: "voice_id",
                models_api: true,
                batch_flavor: BatchFlavor::MistralJobs,
                ..b("mistral", "https://api.mistral.ai/v1", AuthStyle::Bearer)
            },
            // api.together.ai is canonical; api.together.xyz is the SDK-default alias (same API).
            "together" => Brand {
                models_api: true,
                // Together serves `POST /v1/rerank`, Cohere-compatible.
                rerank_api: true,
                batch_flavor: BatchFlavor::Together,
                ..b("together", "https://api.together.ai/v1", AuthStyle::Bearer)
            },
            "fireworks" => b(
                "fireworks",
                "https://api.fireworks.ai/inference/v1",
                AuthStyle::Bearer,
            ),
            // Another llmleaf node. Its consumer surface is the OpenAI wire this table already speaks,
            // so every modality rides the shared mappings: an OpenRouter-shaped `/models` catalog,
            // `input_audio` chat parts, Jina/Cohere `/rerank`, multipart transcription, and a native
            // OpenAI-Realtime `/realtime` socket. Its `/responses` replays signed open reasoning
            // verbatim, which keeps Anthropic thinking intact across the hop, so that is the default
            // chat wire. Decisions, voices, and batch use llmleaf's own paths and shapes;
            // [`crate::LlmleafProvider`] owns those.
            "llmleaf" => Brand {
                models_api: true,
                audio_input: true,
                rerank_api: true,
                realtime_native: true,
                chat_api: ChatApi::Responses,
                responses_flavor: ResponsesFlavor::Llmleaf,
                // A node running `[oauth]` validates JWT bearers from its identity provider, so a
                // client-credentials token from that IdP authenticates this hop.
                oauth: BrandOAuth::Generic,
                ..bc("llmleaf", "http://localhost:8080/v1", AuthStyle::Bearer)
            },
            // Perplexity retired its Sonar Chat Completions models on 2026-09-27; the successor is
            // the Agent API (`POST /v1/agent`), which also answers at `POST /v1/responses` as an
            // OpenAI-Responses-compatible alias and lists its (third-party, `provider/model`) ids at
            // `GET /v1/models` in the OpenAI list shape. Docs: "use https://api.perplexity.ai/v1"
            // (<https://docs.perplexity.ai/docs/agent-api/openai-compatibility>). A deployment still on
            // the old surface pins `endpoint = "https://api.perplexity.ai"` + `chat_api = "completions"`.
            "perplexity" => Brand {
                models_api: true,
                chat_api: ChatApi::Responses,
                ..b(
                    "perplexity",
                    "https://api.perplexity.ai/v1",
                    AuthStyle::Bearer,
                )
            },
            // NOTE: Ollama and LM Studio are NOT here — they are first-class native providers (their
            // own `/api/*` and `/api/v0/*` dialects), built directly in `lib.rs::build`, not OpenAI-wire
            // shims over this table.
            // Cerebras documents max_completion_tokens (its reasoning models count thinking tokens). Its
            // richest model catalog is the *public*, unauthenticated `/public/v1/models` — pricing,
            // context/output limits, and capability flags — far more than the id-only authed
            // `/v1/models`; point list-models at that specific endpoint (read by the shared wire parser).
            "cerebras" => Brand {
                models_api: true,
                models_url_override: Some(CEREBRAS_PUBLIC_MODELS_URL),
                ..bc("cerebras", "https://api.cerebras.ai/v1", AuthStyle::Bearer)
            },
            // Z.AI (Zhipu GLM), international host. The /api/paas/v4 base already carries the version
            // segment — unlike the OpenAI default there is no trailing /v1 to append. Mainland China
            // serves the same wire at https://open.bigmodel.cn/api/paas/v4 (an `endpoint` override).
            // Thinking is on by default and GLM-5.4+ preserves it across turns, so earlier
            // `reasoning_content` replays; GLM-5.3/5.4 accept only low/high/max effort.
            "zai" | "z.ai" | "glm" => Brand {
                documented_models: Some(ZAI_MODELS),
                reasoning_replay: ReasoningReplay::ReasoningContent,
                reasoning_effort_ladder: Some(zai_effort),
                ..b("zai", "https://api.z.ai/api/paas/v4", AuthStyle::Bearer)
            },
            // Z.AI's GLM Coding Plan (subscription): the same wire as `zai` on a dedicated base — the
            // plan serves ONLY at /api/coding/paas/v4 (mainland override:
            // https://open.bigmodel.cn/api/coding/paas/v4), and its keys are rejected on the general
            // endpoint exactly as general keys are rejected here (business codes 1315/1311). A distinct
            // kind, not an alias of `zai`, because the two differ in the one thing a kind defaults: the
            // endpoint.
            "zai-coding" | "glm-coding" => Brand {
                documented_models: Some(ZAI_CODING_MODELS),
                allow_pricing_enrichment: false,
                reasoning_replay: ReasoningReplay::ReasoningContent,
                reasoning_effort_ladder: Some(zai_effort),
                ..b(
                    "zai-coding",
                    "https://api.z.ai/api/coding/paas/v4",
                    AuthStyle::Bearer,
                )
            },
            // Moonshot (Kimi, incl. Kimi K2), international host. Its API deprecates max_tokens in
            // favor of max_completion_tokens. Mainland China serves the same wire at
            // https://api.moonshot.cn/v1 (an `endpoint` override). NOTE: the factory wraps this row
            // (and `kimi-coding`) in [`crate::MoonshotProvider`], which rewrites tool JSON schemas
            // into Moonshot's "flavored" subset before the shared wire mapping sends them.
            "moonshot" | "kimi" | "kimi-k2" => Brand {
                models_api: true,
                batch_flavor: BatchFlavor::OpenAi,
                // Kimi thinking models 400 on a tool-call turn missing its `reasoning_content`.
                reasoning_replay: ReasoningReplay::ReasoningContent,
                ..bc("moonshot", "https://api.moonshot.ai/v1", AuthStyle::Bearer)
            },
            // Moonshot's "Kimi for Coding" subscription: the same OpenAI wire on a dedicated host+path
            // (keys come from kimi.com/code/console, not the platform console, and are not
            // interchangeable with pay-as-you-go `moonshot` keys). No list-models API is documented
            // there, so use Kimi's published membership catalog; tier-gated rows can still return 401
            // for a particular key.
            "kimi-coding" | "kimi-for-coding" => Brand {
                documented_models: Some(KIMI_CODING_MODELS),
                allow_pricing_enrichment: false,
                reasoning_replay: ReasoningReplay::ReasoningContent,
                ..bc(
                    "kimi-coding",
                    "https://api.kimi.com/coding/v1",
                    AuthStyle::Bearer,
                )
            },
            // MiniMax, international host (mainland: https://api.minimaxi.com/v1 — note the extra `i` —
            // via an `endpoint` override). OpenAI chat wire with `max_completion_tokens` (`max_tokens`
            // is its documented-deprecated alias), but its legacy `base_resp` envelope survives on this
            // surface: errors can arrive as HTTP 200 with a non-zero `base_resp.status_code`, so
            // responses are classified through `base_resp_error` before mapping. `GET /models` returns
            // 404, so exact documented catalogs are used. The Token Plan subscription (né "Coding Plan")
            // rides the SAME host and paths — only the key differs (plan-bound `sk-cp…` keys, not
            // interchangeable with pay-as-you-go keys) — so the subscription kinds resolve to this
            // identical row rather than implying an endpoint difference that does not exist.
            "minimax" => Brand {
                base_resp_envelope: true,
                documented_models: Some(MINIMAX_MODELS),
                ..bc("minimax", "https://api.minimax.io/v1", AuthStyle::Bearer)
            },
            "minimax-coding" | "minimax-token-plan" => Brand {
                base_resp_envelope: true,
                documented_models: Some(MINIMAX_TOKEN_PLAN_MODELS),
                allow_pricing_enrichment: false,
                ..bc("minimax", "https://api.minimax.io/v1", AuthStyle::Bearer)
            },
            "azure-openai" | "azure" => Brand {
                name: "azure-openai",
                default_endpoint: "",
                auth: AuthStyle::ApiKeyHeader("api-key"),
                url_style: UrlStyle::Azure,
                default_api_version: "2024-10-21",
                max_tokens_field: "max_completion_tokens",
                supports_stream: true,
                audio_input: false,
                // Azure's realtime surface uses a different URL/auth shape — bridge it for now.
                realtime_native: false,
                transcription_json_base64: false,
                voices_api: false,
                catalog_voices: false,
                speech_voice_field: "voice",
                // Azure lists models at the resource root (`/openai/models?api-version=`), not under a
                // deployment — `models_url` builds that, NOT `url_for`.
                models_api: true,
                documented_models: None,
                allow_pricing_enrichment: true,
                models_url_override: None,
                models_query: "",
                // Azure's listing carries no `active` flag — nothing to filter.
                filter_inactive_models: false,
                base_resp_envelope: false,
                // Azure OpenAI has no documented rerank endpoint.
                rerank_api: false,
                // Azure batch is resource-scoped (`/openai/batches?api-version=`), not under the
                // deployment URL its chat uses — handled by the AzureOpenAi batch flavor.
                batch_flavor: BatchFlavor::AzureOpenAi,
                // Azure serves the Responses API only on its *v1* surface — resource-scoped
                // (`<endpoint>/openai/v1/responses`, built by `responses_url`; the deployment name rides
                // in the body `model`), never the deployment-scoped shape chat completions uses. That
                // surface is region- and feature-gated, so the brand default stays chat completions; an
                // operator opts a resource in with `chat_api = "responses"` (the 404/405 downgrade covers
                // a resource where the surface isn't enabled). The wire is stock OpenAI, including the
                // store/include statelessness defaults.
                chat_api: ChatApi::Completions,
                responses_flavor: ResponsesFlavor::OpenAi,
                reasoning_replay: ReasoningReplay::Drop,
                reasoning_effort_ladder: None,
                // Microsoft Entra ID tokens (scope `https://cognitiveservices.azure.com/.default`) work
                // in place of the `api-key` header and are the keyless way Azure recommends.
                oauth: BrandOAuth::AzureEntra,
            },
            _ => return None,
        })
    }

    /// The kinds this generic provider can serve.
    pub fn kinds() -> &'static [&'static str] {
        &[
            "openai",
            "meta",
            "meta-ai",
            "meta-model-api",
            "muse",
            "openrouter",
            "requesty",
            "bedrock",
            "amazon-bedrock",
            "aws-bedrock",
            "huggingface",
            "hugging-face",
            "hf",
            "deepinfra",
            "deep-infra",
            "cloudflare",
            "workers-ai",
            "cloudflare-workers-ai",
            "oci",
            "oracle",
            "oci-generative-ai",
            "databricks",
            "databricks-model-serving",
            "nvidia-nim",
            "nim",
            "groq",
            "deepseek",
            "baidu",
            "qianfan",
            "baidu-qianfan",
            "baidu-ai-cloud",
            "xai",
            "grok",
            "mistral",
            "together",
            "fireworks",
            "llmleaf",
            "perplexity",
            "cerebras",
            "zai",
            "z.ai",
            "glm",
            "zai-coding",
            "glm-coding",
            "moonshot",
            "kimi",
            "kimi-k2",
            "kimi-coding",
            "kimi-for-coding",
            "minimax",
            "minimax-coding",
            "minimax-token-plan",
            "azure-openai",
            "azure",
        ]
    }
}

/// The `scheme://host[:port]` origin of an absolute URL, or `None` when `url` has no scheme.
fn url_origin(url: &str) -> Option<&str> {
    let after_scheme = url.find("://")? + 3;
    let end = url[after_scheme..]
        .find(['/', '?', '#'])
        .map_or(url.len(), |i| after_scheme + i);
    (end > after_scheme).then(|| &url[..end])
}

/// A ready-to-use OpenAI-compatible provider for one [`Brand`].
#[derive(Clone)]
pub struct OpenAiCompatProvider {
    http: Arc<dyn HttpTransport>,
    realtime: Arc<dyn RealtimeTransport>,
    brand: Brand,
}

impl OpenAiCompatProvider {
    pub fn new(brand: Brand, transports: &Transports) -> Self {
        OpenAiCompatProvider {
            http: transports.http.clone(),
            realtime: transports.realtime.clone(),
            brand,
        }
    }

    /// Construct directly from a config `kind`, or `None` if unknown.
    pub fn for_kind(kind: &str, transports: &Transports) -> Option<Self> {
        Brand::for_kind(kind).map(|brand| Self::new(brand, transports))
    }

    /// Build the URL for an OpenAI-wire operation (`chat/completions`, `embeddings`, `audio/speech`,
    /// `audio/transcriptions`). Standard brands append the path; Azure addresses it under a per-model
    /// deployment. One shape serves every modality (decision filter: quirks in one place).
    ///
    /// The Azure deployment name comes from the request's model id, so it goes through
    /// [`path_segment`]: a crafted id must not reach another deployment or path.
    fn url_for(&self, cx: &ProviderCx, model: &str, op: &str) -> Result<String, ModelError> {
        let endpoint = cx
            .endpoint
            .as_deref()
            .unwrap_or(self.brand.default_endpoint)
            .trim_end_matches('/');
        match self.brand.url_style {
            UrlStyle::Standard => Ok(format!("{endpoint}/{op}")),
            UrlStyle::Azure => {
                let api_version = cx
                    .setting_str("api_version")
                    .unwrap_or(self.brand.default_api_version);
                let deployment = path_segment("deployment", model)?;
                Ok(format!(
                    "{endpoint}/openai/deployments/{deployment}/{op}?api-version={api_version}"
                ))
            }
        }
    }

    fn build_url(&self, cx: &ProviderCx, model: &str) -> Result<String, ModelError> {
        self.url_for(cx, model, "chat/completions")
    }

    /// Decisions is an alpha sibling of OpenRouter's `/api/v1` API, not an operation below it.
    /// An endpoint override ending in `/v1` follows the same sibling rule; other overrides are
    /// treated as an API root and receive `/alpha/decisions` directly.
    fn decisions_url(&self, cx: &ProviderCx) -> String {
        let endpoint = cx
            .endpoint
            .as_deref()
            .unwrap_or(self.brand.default_endpoint)
            .trim_end_matches('/');
        let root = endpoint.strip_suffix("/v1").unwrap_or(endpoint);
        format!("{root}/alpha/decisions")
    }

    /// The Responses API URL (`POST /responses`). Standard brands append the path to the base like any
    /// other op. Azure is NOT [`Self::url_for`]'s deployment-scoped shape: its Responses API serves only
    /// on the *v1* surface, resource-scoped (`<endpoint>/openai/v1/responses`), with the deployment name
    /// riding in the body `model`. The v1 GA surface takes no `api-version` — the classic data-plane
    /// versions (`settings.api_version`, e.g. `2024-10-21`) are not valid there and must not leak onto
    /// this URL — but an operator can pin one (e.g. `preview`, for preview-only features) via the
    /// dedicated `settings.responses_api_version`. The base is [`Self::batch_endpoint`] — the shared
    /// "config override or brand default, trailing slash trimmed" resolution `models_url` also reuses.
    fn responses_url(&self, cx: &ProviderCx) -> String {
        let e = self.batch_endpoint(cx);
        match self.brand.url_style {
            UrlStyle::Standard => format!("{e}/responses"),
            UrlStyle::Azure => match cx.setting_str("responses_api_version") {
                Some(v) => format!("{e}/openai/v1/responses?api-version={v}"),
                None => format!("{e}/openai/v1/responses"),
            },
        }
    }

    /// Resolve the effective chat API for a request: the brand default, overridden by the operator's
    /// `settings.chat_api`, then by `settings.chat_with_audio_input_api` for a request containing
    /// inline audio. Finally, requests carrying other chat-completions-only features are downgraded to
    /// `/chat/completions`.
    ///
    /// The setting accepts `"responses"` and `"chat_completions"`/`"completions"`; any other value is
    /// ignored and the brand default stands (an operator typo must never silently change the wire). This
    /// lets an operator opt any OpenAI-wire brand (groq, fireworks, openrouter, azure, …) into Responses,
    /// or pin OpenAI/xAI back to chat completions. The audio-specific override accepts the same values
    /// and wins only for audio-bearing requests, allowing ordinary chat to stay on Responses.
    fn effective_chat_api(&self, cx: &ProviderCx, req: &ChatRequest) -> ChatApi {
        let mut api = self.configured_chat_api(cx);
        if req.has_input_audio() {
            match cx.setting_str("chat_with_audio_input_api") {
                Some("responses") => return ChatApi::Responses,
                Some("chat_completions") | Some("completions") => {
                    return ChatApi::Completions;
                }
                _ => {} // absent/unrecognized: retain the automatic downgrade for compatibility.
            }
        }
        if requires_responses(req) {
            return ChatApi::Responses;
        }
        if api == ChatApi::Responses && needs_chat_completions(req) {
            api = ChatApi::Completions;
        }
        api
    }

    /// The chat API this instance is configured for, before any per-request choice: the brand default,
    /// overridden by the operator's `settings.chat_api`.
    fn configured_chat_api(&self, cx: &ProviderCx) -> ChatApi {
        match cx.setting_str("chat_api") {
            Some("responses") => ChatApi::Responses,
            Some("chat_completions") | Some("completions") => ChatApi::Completions,
            _ => self.brand.chat_api, // absent or unrecognized: keep the brand default.
        }
    }

    /// Whether this request can continue a stored response here. Only an instance configured for the
    /// Responses API is known to serve it (a chat-completions brand may have no `/responses` at all),
    /// the request must actually go out over that API, and the flavor must keep response state.
    fn continues_stored_responses(&self, cx: &ProviderCx, chat_api: ChatApi) -> bool {
        chat_api == ChatApi::Responses
            && self.configured_chat_api(cx) == ChatApi::Responses
            && self.brand.responses_flavor.continues_stored_responses()
    }

    /// Annotate a live or static catalog using the same capability decision as route metadata.
    /// A provider-wide opt-in applies only to language models (or id-only rows with no modality).
    fn mark_compaction_support(&self, cx: &ProviderCx, models: &mut [ModelInfo]) {
        for model in models {
            let supported = self.supports_compaction(&model.id, cx);
            model.supports_compaction = if supported == Some(true)
                && model
                    .modality
                    .is_some_and(|modality| modality != Modality::Llm)
            {
                Some(false)
            } else {
                supported
            };
        }
    }

    /// Whether this instance serves rerank: the brand default ([`Brand::rerank_api`], true for Together
    /// and OpenRouter), or an operator opting a self-hosted OpenAI-wire base (vLLM/Infinity/TEI) in with
    /// `settings.rerank_api = true`. A `false`/absent setting keeps the brand default; only an explicit
    /// `true` enables it where the brand does not (an operator typo must never silently change behavior).
    fn rerank_enabled(&self, cx: &ProviderCx) -> bool {
        self.brand.rerank_api
            || cx
                .settings
                .get("rerank_api")
                .and_then(Value::as_bool)
                .unwrap_or(false)
    }

    /// Whether this provider instance accepts audio inside chat messages. Brand defaults cover the
    /// documented OpenAI/OpenRouter surfaces; explicit configuration lets an OpenAI-compatible
    /// deployment opt in without teaching the shared mapper another brand.
    fn audio_input_enabled(&self, cx: &ProviderCx) -> bool {
        self.brand.audio_input
            || cx
                .settings
                .get("audio_input")
                .and_then(Value::as_bool)
                .unwrap_or(false)
    }

    /// The classic `/chat/completions` chat path. A collected upstream call is re-chunked; an incremental
    /// call parses SSE so tokens flow as they arrive (principle 4). The provider policy chooses the
    /// upstream mode, and the canonical boundary is a stream either way.
    ///
    /// Takes `&ChatRequest` (it only reads it): this lets [`Provider::chat`] borrow one request across
    /// both wire paths so the Responses→Completions endpoint downgrade needs no clone of the whole
    /// request (principle 1 — the only allocation is the `req.model` `String` the SSE model-id fallback
    /// already required).
    async fn chat_completions(
        &self,
        req: &ChatRequest,
        cx: &ProviderCx,
    ) -> Result<ResponseStream, ModelError> {
        let url = self.build_url(cx, &req.model)?;
        if !cx.use_upstream_streaming(req.stream, self.brand.supports_stream) {
            let body = self.chat_body(req, false);
            let http_req = self.apply_auth(HttpRequest::post(&url).json(body), cx);
            let value = post_json(&*self.http, http_req).await?;
            if let Some(err) = self.envelope_error(&value) {
                return Err(err);
            }
            let chunks = openai_to_chunks(value, &req.model);
            return Ok(Box::pin(stream::iter(chunks.into_iter().map(Ok))));
        }
        let body = self.chat_body(req, true);
        let http_req = self.apply_auth(HttpRequest::post(&url).json(body), cx);
        let resp = send_checked(&*self.http, http_req).await?;
        if self.brand.base_resp_envelope {
            // MiniMax can answer a stream request with a plain JSON body at HTTP 200 — its `base_resp`
            // error envelope, or (defensively) a complete non-streamed completion. An SSE parse of a
            // bare JSON object yields zero frames, which would surface as an empty response; detect the
            // JSON body by content type, classify the envelope, and re-chunk a success (principle 4:
            // the canonical boundary stays a stream). A real SSE stream gets the same per-frame check,
            // since output moderation/quota can trip mid-stream inside a 200.
            let is_json = resp
                .header("content-type")
                .is_some_and(|ct| ct.contains("application/json"));
            if is_json {
                let bytes = resp.collect_body().await?;
                let value: Value = serde_json::from_slice(&bytes)
                    .map_err(|e| ModelError::Mapping(e.to_string()))?;
                if let Some(err) = base_resp_error(&value) {
                    return Err(err);
                }
                let chunks = openai_to_chunks(value, &req.model);
                return Ok(Box::pin(stream::iter(chunks.into_iter().map(Ok))));
            }
            return Ok(openai_sse_to_stream_checked(
                resp.body,
                req.model.clone(),
                base_resp_error,
            ));
        }
        Ok(openai_sse_to_stream(resp.body, req.model.clone()))
    }

    /// The Chat Completions body for this brand: the shared [`request_to_openai_with`] mapping with
    /// this brand's [`Brand::reasoning_replay`] policy, plus its documented `reasoning_effort`
    /// vocabulary ([`Brand::reasoning_effort_ladder`]). Shared by live chat and batch lines so both
    /// send the same wire. A brand with neither quirk gets exactly [`request_to_openai`]'s body.
    ///
    /// [`request_to_openai`]: crate::openai_wire::request_to_openai
    fn chat_body(&self, req: &ChatRequest, stream: bool) -> Value {
        let mut body = request_to_openai_with(
            req,
            self.brand.max_tokens_field,
            self.brand.reasoning_replay,
            stream,
        );
        if let (Some(ladder), Some(thinking)) = (self.brand.reasoning_effort_ladder, req.thinking) {
            // Overwrites the shared spelling the wire mapping inserted for the same canonical knob.
            body["reasoning_effort"] = json!(ladder(thinking));
        }
        body
    }

    /// Classify a collected JSON body that arrived with a 2xx status but is really an error: the
    /// brand's `base_resp` envelope ([`base_resp_error`]) when it carries one, then the OpenAI-wire
    /// `{"error": {...}}` object ([`openai_error_frame`]). OpenRouter documents that an upstream
    /// failure after its 200 was committed comes back as such a body, which would otherwise map to an
    /// empty response. A successful body has no non-null top-level `error`, so this is one key lookup.
    fn envelope_error(&self, value: &Value) -> Option<ModelError> {
        if self.brand.base_resp_envelope {
            if let Some(err) = base_resp_error(value) {
                return Some(err);
            }
        }
        openai_error_frame(value)
    }

    /// The OpenAI Responses API (`POST /responses`) chat path — the mirror of [`Self::chat_completions`]
    /// over the Responses wire ([`crate::openai_responses_wire`]), with the same policy-selected
    /// collected/incremental split. The URL comes from [`Self::responses_url`] — for
    /// [`UrlStyle::Azure`] that is the resource-scoped v1 surface, not the deployment shape chat
    /// completions uses.
    ///
    /// Borrows `&ChatRequest` for the same reason as [`Self::chat_completions`]: one request served over
    /// either wire with no per-retry clone.
    async fn chat_responses(
        &self,
        req: &ChatRequest,
        cx: &ProviderCx,
    ) -> Result<ResponseStream, ModelError> {
        let url = self.responses_url(cx);
        let flavor = self.brand.responses_flavor;
        if !cx.use_upstream_streaming(req.stream, self.brand.supports_stream) {
            let body = request_to_openai_responses(req, false, flavor);
            let http_req = self.apply_auth(HttpRequest::post(&url).json(body), cx);
            let value = post_json(&*self.http, http_req).await?;
            let chunks = openai_responses_to_chunks(value, &req.model);
            return Ok(Box::pin(stream::iter(chunks.into_iter().map(Ok))));
        }
        let body = request_to_openai_responses(req, true, flavor);
        let http_req = self.apply_auth(HttpRequest::post(&url).json(body), cx);
        let resp = send_checked(&*self.http, http_req).await?;
        Ok(openai_responses_sse_to_stream(
            resp.body,
            req.model.clone(),
            req.extra.contains_key("context_management"),
        ))
    }

    /// Apply the brand's auth header and the brand-agnostic passthrough headers (org id, OpenRouter
    /// attribution). Shared by every modality so they authenticate identically.
    fn apply_auth(&self, mut req: HttpRequest, cx: &ProviderCx) -> HttpRequest {
        // An OAuth 2 access token is always a bearer, even for brands whose static key rides a
        // bespoke header (Azure's `api-key`).
        let style = if cx.uses_oauth() {
            AuthStyle::Bearer
        } else {
            self.brand.auth
        };
        req = match style {
            AuthStyle::Bearer => match &cx.credential {
                Some(c) => req.bearer(c),
                None => req,
            },
            AuthStyle::ApiKeyHeader(h) => match &cx.credential {
                Some(c) => req.header(h, c),
                None => req,
            },
        };
        if let Some(org) = cx.setting_str("organization") {
            req = req.header("OpenAI-Organization", org);
        }
        if let Some(referer) = cx.setting_str("http_referer") {
            req = req.header("HTTP-Referer", referer); // OpenRouter attribution
        }
        if let Some(title) = cx.setting_str("x_title") {
            req = req.header("X-Title", title); // OpenRouter attribution
        }
        req
    }

    /// Fetch a brand's live voice catalog from its `GET /audio/voices` endpoint (Mistral). The listing
    /// is account-wide (no model parameter) and offset-paginated (`{ items, total, … }`). Two upstream
    /// quirks shape the request: `type=all` is passed EXPLICITLY — the server-side default can exclude
    /// the preset voices, which reads as an empty catalog on an account with no custom voices — and the
    /// page size stays modest (the old single `limit=1000` shot gambled on an undocumented cap) with
    /// `offset` following the reported `total`. The page loop is bounded and duplicate-guarded, so an
    /// upstream that ignores `offset` terminates instead of looping. Reuses the shared auth + failure
    /// taxonomy, so a transport error is fallback-eligible exactly like any other call.
    async fn fetch_voices(&self, cx: &ProviderCx) -> Result<Vec<VoiceInfo>, ModelError> {
        const PAGE_LIMIT: u64 = 100;
        const PAGE_CAP: usize = 20;
        let base = self.url_for(cx, "", "audio/voices")?;
        let mut voices: Vec<VoiceInfo> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut offset = 0u64;
        for _ in 0..PAGE_CAP {
            let url = format!("{base}?type=all&limit={PAGE_LIMIT}&offset={offset}");
            let req = self.apply_auth(HttpRequest::get(&url), cx);
            let value = post_json(&*self.http, req).await?;
            let fetched = value
                .get("items")
                .and_then(Value::as_array)
                .map_or(0, |a| a.len() as u64);
            let total = value.get("total").and_then(Value::as_u64);
            let before = voices.len();
            voices.extend(
                mistral_voices_to_canonical(value)
                    .into_iter()
                    .filter(|v| seen.insert(v.id.clone())),
            );
            offset += fetched;
            // Stop on an empty or fully-duplicate page, or once the reported total is covered; a
            // body without `total` (e.g. a bare array) means the first page was the whole catalog.
            if fetched == 0 || voices.len() == before || total.is_none_or(|t| offset >= t) {
                break;
            }
        }
        Ok(voices)
    }

    /// The list-models URL: a fixed public-catalog override when set (Cerebras and DeepInfra, both on a
    /// different host/path than chat and therefore independent of `endpoint`); otherwise
    /// `<endpoint>/models` for standard brands, or — for Azure — the resource root
    /// (`<endpoint>/openai/models?api-version=`), NOT under a deployment like `url_for` would (the same
    /// resource-scoped shape `batch_collection` uses).
    fn models_url(&self, cx: &ProviderCx) -> String {
        if let Some(url) = self.brand.models_url_override {
            return url.to_string();
        }
        let e = self.batch_endpoint(cx);
        let mut url = match self.brand.url_style {
            UrlStyle::Standard => format!("{e}/models"),
            UrlStyle::Azure => {
                let api_version = cx
                    .setting_str("api_version")
                    .unwrap_or(self.brand.default_api_version);
                format!("{e}/openai/models?api-version={api_version}")
            }
        };
        // A brand-specific catalog filter (e.g. OpenRouter's `output_modalities=all`); pick `&` when the
        // base already carries a query (Azure's `api-version`), `?` otherwise.
        if !self.brand.models_query.is_empty() {
            url.push(if url.contains('?') { '&' } else { '?' });
            url.push_str(self.brand.models_query);
        }
        url
    }

    /// Fetch and parse the brand's upstream `GET /models` catalog. Reuses the shared auth + failure
    /// taxonomy (a transport error stays fallback-eligible); the tolerant parser reads whatever fields
    /// the brand reports and leaves the rest `None`.
    async fn fetch_models(&self, cx: &ProviderCx) -> Result<Vec<ModelInfo>, ModelError> {
        let url = self.models_url(cx);
        // A `models_url_override` is, by its documented contract, an *unauthenticated* public catalog
        // (Cerebras or DeepInfra) — fetch it anonymously; sending a stray bearer to a documented
        // no-auth endpoint is pointless at best. Standard `<endpoint>/models` still authenticates like
        // every other call.
        let request = HttpRequest::get(&url);
        let request = if self.brand.models_url_override.is_some() {
            request
        } else {
            self.apply_auth(request, cx)
        };
        let value = post_json(&*self.http, request).await?;
        Ok(drop_inactive(
            &self.brand,
            openai_wire_models_to_canonical(value),
        ))
    }

    /// The voices the brand's own model catalog publishes for `model` (`supported_voices`, see
    /// [`Brand::catalog_voices`]). Asks for the speech slice of the catalog only. Empty when the model
    /// is not listed or names no voices.
    async fn fetch_catalog_voices(
        &self,
        model: &str,
        cx: &ProviderCx,
    ) -> Result<Vec<VoiceInfo>, ModelError> {
        let url = format!(
            "{}/models?output_modalities=speech",
            self.batch_endpoint(cx)
        );
        let request = self.apply_auth(HttpRequest::get(&url), cx);
        let value = post_json(&*self.http, request).await?;
        Ok(value
            .get("data")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .find(|m| m.get("id").and_then(Value::as_str) == Some(model))
            .and_then(|m| m.get("supported_voices"))
            .and_then(Value::as_array)
            .map(|voices| voices.iter().filter_map(voice_from_value).collect())
            .unwrap_or_default())
    }

    /// `Unsupported` for a brand with no batch API — the guard every batch method runs first so an
    /// override of the trait default still falls through to the next target without a health penalty.
    fn ensure_batch(&self) -> Result<(), ModelError> {
        if self.brand.batch_flavor == BatchFlavor::Unsupported {
            return Err(ModelError::Unsupported(format!(
                "provider '{}' does not support batch",
                self.brand.name
            )));
        }
        Ok(())
    }

    /// This instance's base endpoint (config override or brand default), trailing slash trimmed. Batch
    /// builds its own URLs from this rather than via [`Self::url_for`], because Azure batch is
    /// resource-scoped (`/openai/batches`), not under the deployment URL its chat uses.
    fn batch_endpoint(&self, cx: &ProviderCx) -> String {
        cx.endpoint
            .as_deref()
            .unwrap_or(self.brand.default_endpoint)
            .trim_end_matches('/')
            .to_string()
    }

    /// The `?api-version=…` query Azure batch requires on every call (empty for every other flavor).
    fn batch_query(&self, cx: &ProviderCx) -> String {
        match self.brand.batch_flavor {
            BatchFlavor::AzureOpenAi => {
                let v = cx
                    .setting_str("api_version")
                    .unwrap_or(self.brand.default_api_version);
                format!("?api-version={v}")
            }
            _ => String::new(),
        }
    }

    /// The batch-jobs collection base (no id, no query): `/batch/jobs` for Mistral, `/openai/batches`
    /// for Azure, `/batches` for the OpenAI-wire flavors.
    fn batch_collection(&self, cx: &ProviderCx) -> String {
        let e = self.batch_endpoint(cx);
        match self.brand.batch_flavor {
            BatchFlavor::MistralJobs => format!("{e}/batch/jobs"),
            BatchFlavor::AzureOpenAi => format!("{e}/openai/batches"),
            _ => format!("{e}/batches"),
        }
    }

    /// The files base (no id, no query): `/openai/files` for Azure, `/files` otherwise.
    fn batch_files(&self, cx: &ProviderCx) -> String {
        let e = self.batch_endpoint(cx);
        match self.brand.batch_flavor {
            BatchFlavor::AzureOpenAi => format!("{e}/openai/files"),
            _ => format!("{e}/files"),
        }
    }

    /// The multipart `purpose` for the input file upload (`batch-api` for Together, `batch` otherwise).
    fn batch_purpose(&self) -> &'static str {
        match self.brand.batch_flavor {
            BatchFlavor::Together => "batch-api",
            _ => "batch",
        }
    }

    /// The endpoint recorded inside OpenAI-shaped JSONL lines and the create request. Qianfan's
    /// mainland API uses `/v2`; its international OpenAI-compatible base uses `/v1`, so preserve the
    /// version from an operator endpoint override instead of hard-coding one market's path.
    fn batch_chat_path(&self, cx: &ProviderCx) -> String {
        match self.brand.batch_flavor {
            BatchFlavor::Qianfan => {
                let version = if self.batch_endpoint(cx).ends_with("/v1") {
                    "v1"
                } else {
                    "v2"
                };
                format!("/{version}/chat/completions")
            }
            BatchFlavor::AzureOpenAi => "/chat/completions".to_string(),
            _ => "/v1/chat/completions".to_string(),
        }
    }

    /// One canonical item → this flavor's JSONL input line. The request body is built by the very same
    /// [`request_to_openai`] the live chat path uses; only the line envelope differs (OpenAI/Azure wrap
    /// it with `method`/`url`; Mistral/Together carry just `custom_id` + `body`).
    fn batch_line(&self, item: &BatchItem, cx: &ProviderCx) -> Value {
        let body = self.chat_body(&item.request, false);
        match self.brand.batch_flavor {
            BatchFlavor::OpenAi | BatchFlavor::Qianfan | BatchFlavor::AzureOpenAi => json!({
                "custom_id": item.custom_id,
                "method": "POST",
                "url": self.batch_chat_path(cx),
                "body": body,
            }),
            _ => json!({ "custom_id": item.custom_id, "body": body }),
        }
    }

    /// Upload a JSONL batch input file and return the upstream file id.
    async fn upload_batch_file(
        &self,
        cx: &ProviderCx,
        jsonl: Vec<u8>,
    ) -> Result<String, ModelError> {
        let url = format!("{}{}", self.batch_files(cx), self.batch_query(cx));
        let form = MultipartForm::new()
            .text("purpose", self.batch_purpose())
            .bytes(
                "file",
                Some("batch.jsonl".to_string()),
                Some("application/jsonl".to_string()),
                jsonl.into(),
            );
        let req = self.apply_auth(HttpRequest::post(&url).multipart(form), cx);
        let value = post_json(&*self.http, req).await?;
        value
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| ModelError::Mapping("file upload response had no id".into()))
    }

    /// Fetch the raw upstream batch object (shared by retrieve and by results, which reads its output
    /// file id).
    async fn fetch_batch_value(
        &self,
        cx: &ProviderCx,
        upstream_id: &str,
    ) -> Result<Value, ModelError> {
        let url = format!(
            "{}/{}{}",
            self.batch_collection(cx),
            path_segment("batch id", upstream_id)?,
            self.batch_query(cx)
        );
        let req = self.apply_auth(HttpRequest::get(&url), cx);
        post_json(&*self.http, req).await
    }
}

/// Operator-declared voices for an upstream `model`, read from the provider's `settings.voices` table.
/// The config fallback for an upstream with no documented catalog and no live voices API — e.g. a TTS
/// model reached through OpenRouter. The table maps an upstream model id to either a list of voice-id
/// strings or a list of `{ id, name?, languages? }` tables:
///
/// ```toml
/// [providers.settings.voices]
/// "mistralai/voxtral-mini-tts-2603" = ["aurora", "basalt"]
/// "some/other-tts" = [{ id = "nia", name = "Nia", languages = ["en", "sw"] }]
/// ```
///
/// Returns `None` when nothing usable is declared for `model`, so the caller reports the modality
/// unsupported rather than an empty catalog.
fn declared_voices(cx: &ProviderCx, model: &str) -> Option<Vec<VoiceInfo>> {
    let entry = cx
        .settings
        .get("voices")?
        .as_object()?
        .get(model)?
        .as_array()?;
    let voices: Vec<VoiceInfo> = entry.iter().filter_map(voice_from_value).collect();
    (!voices.is_empty()).then_some(voices)
}

/// One declared voice → [`VoiceInfo`]. Accepts a bare id string or a `{ id, name?, languages? }` table;
/// anything else (or a table missing a string `id`) is skipped.
fn voice_from_value(v: &Value) -> Option<VoiceInfo> {
    match v {
        Value::String(id) => Some(VoiceInfo {
            id: id.clone(),
            name: None,
            languages: Vec::new(),
            extra: Map::new(),
        }),
        Value::Object(obj) => {
            let id = obj.get("id")?.as_str()?.to_string();
            let name = obj.get("name").and_then(Value::as_str).map(str::to_string);
            let languages = obj
                .get("languages")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            Some(VoiceInfo {
                id,
                name,
                languages,
                extra: Map::new(),
            })
        }
        _ => None,
    }
}

/// An OpenAI/Mistral batch object → canonical [`BatchHandle`]. Both flavors report unix-second instants
/// and an `id`/`status`; counts and the output-file key differ and are normalized below. Upstream file
/// ids are deliberately *not* carried in `extra` — the consumer fetches results via llmleaf's own
/// `/results` route, so an opaque-free upstream id must never leak.
pub(crate) fn batch_value_to_handle(value: &Value) -> BatchHandle {
    let id = value
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let status = value
        .get("status")
        .or_else(|| value.get("processing_status"))
        .and_then(Value::as_str)
        .map(map_batch_status)
        .unwrap_or(BatchStatus::InProgress);
    let as_unix = |k: &str| value.get(k).and_then(Value::as_u64);
    BatchHandle {
        id,
        status,
        counts: batch_counts(value),
        created_at: as_unix("created_at"),
        expires_at: as_unix("expires_at"),
        ended_at: as_unix("completed_at").or_else(|| as_unix("ended_at")),
        endpoint: value
            .get("endpoint")
            .and_then(Value::as_str)
            .map(str::to_string),
        extra: Map::new(),
    }
}

/// Normalize a batch status string from either dialect onto the canonical ladder. The two vocabularies
/// (OpenAI's lowercase set, Mistral's uppercase `RUNNING`/`SUCCESS`/…) do not collide.
fn map_batch_status(s: &str) -> BatchStatus {
    match s.to_ascii_lowercase().as_str() {
        "validating" => BatchStatus::Validating,
        "in_progress" | "running" | "queued" => BatchStatus::InProgress,
        "finalizing" => BatchStatus::Finalizing,
        "completed" | "success" | "done" => BatchStatus::Completed,
        "failed" => BatchStatus::Failed,
        "expired" | "timeout_exceeded" => BatchStatus::Expired,
        "cancelling" | "cancellation_requested" | "stopping" => BatchStatus::Canceling,
        "cancelled" | "canceled" | "stopped" => BatchStatus::Canceled,
        _ => BatchStatus::InProgress,
    }
}

/// Per-request counts from either dialect. OpenAI nests `request_counts { total, completed, failed }`;
/// Mistral reports flat `*_requests` fields. `processing` is inferred as the remainder.
fn batch_counts(value: &Value) -> BatchCounts {
    let (total, succeeded, errored) = if let Some(rc) = value.get("request_counts") {
        let g = |k: &str| rc.get(k).and_then(Value::as_u64).unwrap_or(0);
        (g("total"), g("completed"), g("failed"))
    } else {
        let g = |k: &str| value.get(k).and_then(Value::as_u64).unwrap_or(0);
        (
            g("total_requests"),
            g("succeeded_requests"),
            g("failed_requests"),
        )
    };
    BatchCounts {
        total,
        succeeded,
        errored,
        processing: total.saturating_sub(succeeded + errored),
        canceled: 0,
        expired: 0,
    }
}

/// The result files to stream for a completed batch, in emit order: the *output* file (succeeded
/// requests) then the *error* file (per-request failures). Each file-based flavor names them with one of
/// these key pairs (OpenAI/Azure/Together use `*_file_id`, Mistral uses `*_file`); an absent file is
/// skipped. Reading *both* is what keeps a failed request from disappearing — its line lives only in the
/// error file, never in the output file.
fn batch_result_file_ids(batch: &Value) -> Vec<String> {
    [
        ["output_file_id", "output_file"],
        ["error_file_id", "error_file"],
    ]
    .iter()
    .filter_map(|keys| {
        keys.iter()
            .find_map(|k| batch.get(*k).and_then(Value::as_str))
            .map(str::to_string)
    })
    .collect()
}

/// One line of an OpenAI/Mistral batch output file → canonical [`BatchResult`]. A success carries the
/// response body (an OpenAI-wire chat completion) mapped through the same chunk path the chat surface
/// uses, then folded; a top-level `error` or a ≥400 status code becomes an `Errored` outcome.
pub(crate) fn openai_batch_result_line(value: Value) -> Option<BatchResult> {
    let custom_id = value.get("custom_id")?.as_str()?.to_string();
    if let Some(err) = value.get("error") {
        if !err.is_null() {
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
    }
    let response = value.get("response")?;
    let status = response
        .get("status_code")
        .and_then(Value::as_u64)
        .unwrap_or(200) as u16;
    let body = response.get("body")?;
    if status >= 400 {
        let message = body
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| body.to_string());
        return Some(BatchResult {
            custom_id,
            outcome: BatchOutcome::Errored { status, message },
        });
    }
    Some(BatchResult {
        custom_id,
        outcome: BatchOutcome::Succeeded(collect_chunks(openai_to_chunks(body.clone(), ""))),
    })
}

/// DeepSeek's `reasoning_effort` vocabulary: `none | low | high | max` (default `high`), per
/// <https://api-docs.deepseek.com/api/create-chat-completion>. Its thinking-mode guide folds
/// `medium` and `xhigh` into `high`, so the ladder sends that documented result directly and keeps
/// the top rung as DeepSeek's real `max` instead of the shared mapping's `high`.
fn deepseek_effort(thinking: Thinking) -> &'static str {
    match thinking {
        Thinking::Low => "low",
        Thinking::Med | Thinking::High | Thinking::Highx => "high",
        Thinking::Max => "max",
    }
}

/// Z.AI's `reasoning_effort` vocabulary. GLM-5.3/5.4 accept only `low | high | max` (default
/// `max`); GLM-5.2 documents `medium → high` and `xhigh → max`. Sending those documented targets
/// keeps `medium` from being rejected on the newer models
/// (<https://docs.z.ai/api-reference/llm/chat-completion>).
fn zai_effort(thinking: Thinking) -> &'static str {
    match thinking {
        Thinking::Low => "low",
        Thinking::Med | Thinking::High => "high",
        Thinking::Highx | Thinking::Max => "max",
    }
}

/// Drop the models a brand's listing marks inactive ([`Brand::filter_inactive_models`]). Groq keeps a
/// decommissioned model in its `/models` response for a grace period, flagged `active: false`; this omits
/// exactly those so the catalog never advertises a model that no longer serves. The flag rides verbatim in
/// `extra` (the shared parser preserves it; the drop is this provider-layer quirk, not the parser's). Only
/// an explicit `active: false` drops a model — an absent or `true` flag keeps it, so this is a no-op for
/// every brand whose listing has no such field. Pure (no I/O) so the policy is unit-testable.
fn drop_inactive(brand: &Brand, mut models: Vec<ModelInfo>) -> Vec<ModelInfo> {
    if brand.filter_inactive_models {
        models.retain(|m| m.extra.get("active").and_then(Value::as_bool) != Some(false));
    }
    models
}

/// Classify MiniMax's `base_resp` envelope ([`Brand::base_resp_envelope`]): every response — success
/// and failure, even at HTTP 200 — carries `{"base_resp": {"status_code": N, "status_msg": "…"}}`,
/// and a non-zero `status_code` IS the error regardless of the HTTP status. Map the documented
/// business code to the HTTP status it stands for, so a smuggled quota error is retried/fallback-
/// handled exactly like an honest 429 and an auth error surfaces as the 401 it is. An absent envelope
/// or `status_code: 0` is success (`None`). Pure (no I/O) so the mapping is unit-testable; the quirk
/// stays at this provider edge, never in the shared wire parsers.
fn base_resp_error(value: &Value) -> Option<ModelError> {
    let resp = value.get("base_resp")?;
    let code = resp.get("status_code").and_then(Value::as_i64).unwrap_or(0);
    if code == 0 {
        return None;
    }
    let message = resp
        .get("status_msg")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    // The documented code table (platform.minimax.io/docs/api-reference/errorcode): 1004/2049 auth,
    // 1008 insufficient balance, 1002 rate limit / 1041 connection limit / 2056 quota exhausted,
    // 1026 input flagged / 1027 output flagged / 1039 token limit / 1042 invisible-character ratio /
    // 2013 invalid params, 1001 timeout; everything else (1000/1013/1024/1033/…) is upstream-internal.
    let status = match code {
        1004 | 2049 => 401,
        1008 => 402,
        1002 | 1041 | 2056 => 429,
        1026 | 1027 | 1039 | 1042 | 2013 => 400,
        1001 => 504,
        _ => 500,
    };
    Some(ModelError::Upstream {
        status,
        message: format!("minimax base_resp {code}: {message}"),
    })
}

#[async_trait]
impl Provider for OpenAiCompatProvider {
    fn name(&self) -> &str {
        self.brand.name
    }

    fn oauth_defaults(&self, cx: &ProviderCx) -> Option<OAuthDefaults> {
        match self.brand.oauth {
            BrandOAuth::Unsupported => None,
            BrandOAuth::Generic => Some(OAuthDefaults::default()),
            BrandOAuth::AzureEntra => Some(OAuthDefaults {
                token_url: cx
                    .setting_str("tenant_id")
                    .filter(|t| !t.is_empty())
                    .map(|tenant| {
                        format!("https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token")
                    }),
                scope: Some("https://cognitiveservices.azure.com/.default".into()),
                client_auth: Some(OAuthClientAuth::Post),
                request_format: None,
            }),
            BrandOAuth::Databricks => Some(OAuthDefaults {
                // The workspace issues its own tokens: `https://<workspace>/oidc/v1/token`.
                token_url: cx
                    .endpoint
                    .as_deref()
                    .and_then(url_origin)
                    .map(|origin| format!("{origin}/oidc/v1/token")),
                scope: Some("all-apis".into()),
                client_auth: Some(OAuthClientAuth::Basic),
                request_format: None,
            }),
            BrandOAuth::HuggingFace => Some(OAuthDefaults {
                token_url: Some("https://huggingface.co/oauth/token".into()),
                scope: None,
                client_auth: None,
                request_format: None,
            }),
            BrandOAuth::OpenAi => Some(OAuthDefaults {
                // Workload identity federation: an RFC 8693 token exchange with a JSON body.
                token_url: Some("https://auth.openai.com/oauth/token".into()),
                scope: None,
                client_auth: None,
                request_format: Some(OAuthRequestFormat::Json),
            }),
        }
    }

    async fn chat(&self, req: ChatRequest, cx: &ProviderCx) -> Result<ResponseStream, ModelError> {
        refuse_shared_state_fields(&req.extra)?;
        if req.messages.iter().flat_map(|m| &m.content).any(|part| {
            matches!(
                part,
                llmleaf_model::ContentPart::Compaction {
                    content: Some(_),
                    ..
                } | llmleaf_model::ContentPart::Compaction {
                    signature: Some(_),
                    ..
                } | llmleaf_model::ContentPart::Compaction {
                    encrypted_content: None,
                    ..
                }
            )
        }) {
            return Err(ModelError::Unsupported(
                "OpenAI Responses can replay only encrypted compaction items".into(),
            ));
        }
        if req.has_input_audio() && !self.audio_input_enabled(cx) {
            return Err(ModelError::Unsupported(format!(
                "provider '{}' does not support audio input in chat",
                self.brand.name
            )));
        }
        // Endpoint selection is the only thing this level decides; each wire path owns its own mapping.
        // The helpers borrow `&req`, so the Responses→Completions retry below reuses the same request
        // with no clone of the whole `ChatRequest` (principle 1: every allocation justified).
        let chat_api = self.effective_chat_api(cx, &req);
        if chat_api == ChatApi::Responses && needs_chat_completions(&req) {
            return Err(ModelError::Unsupported(format!(
                "provider '{}' is configured for the Responses API, which cannot represent this \
                 chat request; set settings.chat_with_audio_input_api = \"chat_completions\" or \
                 settings.chat_api = \"chat_completions\"",
                self.brand.name
            )));
        }
        if !self.continues_stored_responses(cx, chat_api) {
            refuse_previous_response(self.brand.name, &req)?;
        }
        match chat_api {
            ChatApi::Completions => self.chat_completions(&req, cx).await,
            // An operator can opt any OpenAI-wire brand into Responses (`settings.chat_api`), but a
            // brand/deployment that turns out not to serve `POST /responses` must degrade to the endpoint
            // that is universally served rather than hard-fail (principle 8: fail toward availability).
            // Only 404/405 trigger it — they mean "no such endpoint here" and arrive from
            // `send_checked`/`post_json` as `Upstream{status}` *before* any SSE byte has flowed, so the
            // retry can never splice into a half-streamed response. The request itself is never mutated,
            // only the endpoint choice — the same transparent nature as the per-request
            // `needs_chat_completions` downgrade (principle 7: a documented mapping, not silent magic).
            // Every other status (401/429/5xx) keeps its meaning and stays fallback-eligible at the
            // engine's provider-chain level, not here: the engine still sees one `chat()` that either
            // succeeds or fails once (no double health penalty, no duplicate events).
            ChatApi::Responses => match self.chat_responses(&req, cx).await {
                Err(ModelError::Upstream {
                    status: 404 | 405, ..
                }) if !requires_responses(&req) => self.chat_completions(&req, cx).await,
                other => other,
            },
        }
    }

    async fn embed(
        &self,
        req: EmbeddingRequest,
        cx: &ProviderCx,
    ) -> Result<EmbeddingResponse, ModelError> {
        let url = self.url_for(cx, &req.model, "embeddings")?;
        let body = embedding_request_to_openai(&req);
        let http_req = self.apply_auth(HttpRequest::post(&url).json(body), cx);
        let value = post_json(&*self.http, http_req).await?;
        if let Some(err) = self.envelope_error(&value) {
            return Err(err);
        }
        Ok(openai_to_embeddings(value, &req.model))
    }

    async fn decisions(
        &self,
        req: DecisionsRequest,
        cx: &ProviderCx,
    ) -> Result<DecisionsResponse, ModelError> {
        if self.brand.name != "openrouter" {
            return Err(ModelError::Unsupported(format!(
                "provider '{}' does not support decisions",
                self.brand.name
            )));
        }
        let url = self.decisions_url(cx);
        let request = self.apply_auth(
            HttpRequest::post(url).json(decisions_request_to_wire(&req)),
            cx,
        );
        let response = post_json(&*self.http, request).await?;
        decisions_response_from_wire(response, &req.model)
    }

    async fn rerank(
        &self,
        req: RerankRequest,
        cx: &ProviderCx,
    ) -> Result<RerankResponse, ModelError> {
        // Opt-in per brand (Together/OpenRouter) or per instance (`settings.rerank_api`). A brand
        // without it returns `Unsupported`, which routing falls past *without* a health penalty — the
        // same fall-through the other optional modalities use.
        if !self.rerank_enabled(cx) {
            return Err(ModelError::Unsupported(format!(
                "provider '{}' does not support rerank",
                self.brand.name
            )));
        }
        let url = self.url_for(cx, &req.model, "rerank")?;
        let body = rerank_request_to_openai(&req);
        let http_req = self.apply_auth(HttpRequest::post(&url).json(body), cx);
        let value = post_json(&*self.http, http_req).await?;
        if let Some(err) = self.envelope_error(&value) {
            return Err(err);
        }
        Ok(openai_to_rerank(value, &req.model))
    }

    async fn speech(&self, req: SpeechRequest, cx: &ProviderCx) -> Result<AudioStream, ModelError> {
        let url = self.url_for(cx, &req.model, "audio/speech")?;
        let body = speech_request_to_openai(&req, self.brand.speech_voice_field);
        let http_req = self.apply_auth(HttpRequest::post(&url).json(body), cx);
        let resp = send_checked(&*self.http, http_req).await?;

        let upstream_ct = resp.header("content-type").map(str::to_owned);

        // Most OpenAI-wire brands stream the audio file as the raw response body. A few (Mistral)
        // instead return a JSON envelope with the audio base64-encoded under `audio_data` — a body
        // marked `application/json`, not a streamable audio file. Detect that and decode it into a
        // single audio frame; the content type comes from the requested format, since the JSON header
        // describes the envelope, not the audio inside it.
        if upstream_ct
            .as_deref()
            .is_some_and(|ct| ct.contains("application/json"))
        {
            let bytes = resp.collect_body().await?;
            let value: Value =
                serde_json::from_slice(&bytes).map_err(|e| ModelError::Mapping(e.to_string()))?;
            let audio = decode_speech_envelope(&value).ok_or_else(|| {
                ModelError::Mapping(
                    "speech response was JSON without a decodable `audio_data` field".into(),
                )
            })?;
            let content_type = audio_content_type(req.response_format.as_deref()).to_string();
            let opened = stream::once(async move { Ok(AudioChunk::Start { content_type }) });
            let data = stream::once(async move { Ok(AudioChunk::Data(audio.into())) });
            let closed = stream::once(async { Ok(AudioChunk::Finish) });
            return Ok(Box::pin(opened.chain(data).chain(closed)));
        }

        // Prefer the upstream's own Content-Type; fall back to the requested format's MIME.
        let content_type = upstream_ct
            .unwrap_or_else(|| audio_content_type(req.response_format.as_deref()).to_string());

        // Frame the byte stream as a canonical audio stream: Start → Data* → Finish. The transport body
        // already yields canonical `ModelError`s, so the frames flow through unchanged.
        let data = resp.body.map(|chunk| chunk.map(AudioChunk::Data));
        let opened = stream::once(async move { Ok(AudioChunk::Start { content_type }) });
        let closed = stream::once(async { Ok(AudioChunk::Finish) });
        Ok(Box::pin(opened.chain(data).chain(closed)))
    }

    async fn voices(&self, model: &str, cx: &ProviderCx) -> Result<Vec<VoiceInfo>, ModelError> {
        // Resolution order (the operator's chosen policy): a real catalog first — documented or live —
        // then an operator-declared catalog as the fallback.
        //
        // 1. A *documented* static catalog. Today that is OpenAI's published voice set — applied when
        //    this brand IS OpenAI, when it proxies OpenAI under a namespace (OpenRouter's
        //    `openai/<model>`), or for Azure OpenAI deployments (which serve the same voices).
        if let Some(model) = openai_speech_model(self.brand.name, model) {
            return Ok(openai_voices(model));
        }
        // 2. A *live* catalog, for a brand whose upstream exposes a real `GET /audio/voices` (Mistral).
        //    The fetched list is authoritative; only if the call fails do we fall back to a declared one
        //    (else surface the upstream error) — config is a genuine fallback, never a silent mask.
        if self.brand.voices_api {
            return match self.fetch_voices(cx).await {
                Ok(voices) => Ok(voices),
                Err(e) => declared_voices(cx, model).ok_or(e),
            };
        }
        // 3. The brand's model catalog, when it publishes voices per model (OpenRouter). Not every
        //    speech model there names any, so an empty answer moves on to the declared list.
        let mut catalog_error = None;
        if self.brand.catalog_voices {
            match self.fetch_catalog_voices(model, cx).await {
                Ok(voices) if !voices.is_empty() => return Ok(voices),
                Ok(_) => {}
                Err(e) => catalog_error = Some(e),
            }
        }
        // 4. Config-declared fallback. For an upstream llmleaf cannot enumerate itself, the operator —
        //    who knows their deployment's ground truth — declares the voices under
        //    `[providers.settings.voices]`. We return exactly what they declared; we never guess a voice
        //    id (a wrong one would only fail at synthesis).
        if let Some(voices) = declared_voices(cx, model) {
            return Ok(voices);
        }
        if let Some(e) = catalog_error {
            return Err(e);
        }
        Err(ModelError::Unsupported(format!(
            "provider '{}' does not list voices for '{model}' \
             (no documented or live catalog; declare them under [providers.settings.voices])",
            self.brand.name
        )))
    }

    fn supports_compaction(&self, model: &str, cx: &ProviderCx) -> Option<bool> {
        Some(
            cx.settings
                .get("supports_compaction")
                .and_then(Value::as_bool)
                .unwrap_or(self.brand.name == "openai" && model == "gpt-5.3-codex"),
        )
    }

    async fn models(&self, cx: &ProviderCx) -> Result<Vec<ModelInfo>, ModelError> {
        // Prefer a provider's documented static catalog when no usable listing endpoint exists.
        if let Some(mut models) = documented_models(&self.brand) {
            self.mark_compaction_support(cx, &mut models);
            return Ok(models);
        }
        // Only remaining brands with a confirmed `GET /models` enumerate; others stay Unsupported so
        // the listing surface shows their namespace as non-enumerable rather than guessing a catalog.
        if !self.brand.models_api {
            return Err(ModelError::Unsupported(format!(
                "provider '{}' does not list models",
                self.brand.name
            )));
        }
        let mut models = self.fetch_models(cx).await?;
        self.mark_compaction_support(cx, &mut models);
        Ok(models)
    }

    async fn transcribe(
        &self,
        req: TranscriptionRequest,
        cx: &ProviderCx,
    ) -> Result<TranscriptionResponse, ModelError> {
        let url = self.url_for(cx, &req.model, "audio/transcriptions")?;

        // OpenRouter diverges here: its `/audio/transcriptions` rejects the OpenAI multipart upload and
        // wants a JSON body with the audio base64-encoded under `input_audio`. Honor that exactly
        // (decision filter: dialect mapping fidelity beats convenience) and parse its `{text, usage}`
        // reply; every other brand keeps the OpenAI multipart shape below. The subtitle/plain
        // `response_format`s (`srt`/`vtt`) have no equivalent on this endpoint, so it only yields JSON.
        if self.brand.transcription_json_base64 {
            let body = transcription_request_to_openrouter(&req, audio_format_token(&req.filename));
            let http_req = self.apply_auth(HttpRequest::post(&url).json(body), cx);
            let value = post_json(&*self.http, http_req).await?;
            return Ok(openrouter_to_transcription(value));
        }

        // The subtitle/plain formats (`text`, `srt`, `vtt`) return a non-JSON body; ask the upstream for
        // exactly what the consumer wants and pass that body through verbatim — that is the *faithful*
        // mapping (the surface returns it as-is). JSON shapes (`json`/`verbose_json`) parse into the
        // canonical transcript; an unset format defaults to `json`.
        let text_body = matches!(req.response_format.as_deref(), Some("text" | "srt" | "vtt"));
        let upstream_format = match req.response_format.as_deref().unwrap_or("json") {
            // OpenAI's `gpt-*-transcribe` models answer 400 to `verbose_json`. `json` carries the same
            // transcript, without the language and duration these models do not report.
            "verbose_json" if transcribes_plain_json_only(&req.model) => "json",
            format => format,
        };

        let mut form = MultipartForm::new()
            .text("model", req.model.clone())
            .text("response_format", upstream_format)
            .bytes(
                "file",
                Some(req.filename.clone()),
                Some(guess_audio_mime(&req.filename).to_string()),
                req.audio.clone(),
            );
        if let Some(language) = &req.language {
            form = form.text("language", language);
        }
        if let Some(prompt) = &req.prompt {
            form = form.text("prompt", prompt);
        }
        if let Some(temp) = req.temperature {
            form = form.text("temperature", temp.to_string());
        }
        for (k, v) in &req.extra {
            if let Some(s) = v.as_str() {
                form = form.text(k, s);
            }
        }

        let http_req = self.apply_auth(HttpRequest::post(&url).multipart(form), cx);
        if text_body {
            // Verbatim subtitle/plain body — carried in the canonical transcript's `text`, re-emitted
            // unchanged by the consumer surface for `text`/`srt`/`vtt`.
            let resp = send_checked(&*self.http, http_req).await?;
            let bytes = resp.collect_body().await?;
            let text = String::from_utf8_lossy(&bytes).into_owned();
            Ok(TranscriptionResponse {
                text,
                language: None,
                duration: None,
                usage: Default::default(),
            })
        } else {
            let value = post_json(&*self.http, http_req).await?;
            Ok(openai_to_transcription(value))
        }
    }

    /// Submit a batch. The file-based dialects (OpenAI, Mistral) both upload a JSONL file then create a
    /// job referencing it — entirely within this one call, holding nothing afterward (principle 5). The
    /// per-line bodies reuse [`request_to_openai`]; only the line envelope and the create body differ by
    /// flavor.
    async fn batch_create(
        &self,
        req: BatchSpec,
        cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        self.ensure_batch()?;
        // Batch lines go out over the chat-completions wire, which cannot continue a stored response.
        for item in &req.items {
            refuse_shared_state_fields(&item.request.extra)?;
            refuse_previous_response(self.brand.name, &item.request)?;
        }
        if req.items.iter().any(|item| item.request.has_input_audio())
            && !self.audio_input_enabled(cx)
        {
            return Err(ModelError::Unsupported(format!(
                "provider '{}' does not support audio input in chat batches",
                self.brand.name
            )));
        }
        let jsonl = build_jsonl(req.items.iter().map(|item| self.batch_line(item, cx)));
        let file_id = self.upload_batch_file(cx, jsonl).await?;
        let url = format!("{}{}", self.batch_collection(cx), self.batch_query(cx));
        let body = match self.brand.batch_flavor {
            BatchFlavor::OpenAi | BatchFlavor::Qianfan => json!({
                "input_file_id": file_id,
                "endpoint": self.batch_chat_path(cx),
                "completion_window": "24h",
            }),
            // Azure's create `endpoint` drops the `/v1` segment; the deployment is per-line in the file.
            BatchFlavor::AzureOpenAi => json!({
                "input_file_id": file_id,
                "endpoint": "/chat/completions",
                "completion_window": "24h",
            }),
            // Together omits completion_window (fixed 24h upstream).
            BatchFlavor::Together => json!({
                "input_file_id": file_id,
                "endpoint": "/v1/chat/completions",
            }),
            // Mistral's job takes the file in an array and a single model for the whole batch (the core
            // guarantees every item routed to this one provider).
            BatchFlavor::MistralJobs => json!({
                "input_files": [file_id],
                "endpoint": "/v1/chat/completions",
                "model": req.items.first().map(|i| i.request.model.as_str()).unwrap_or_default(),
            }),
            BatchFlavor::Unsupported => unreachable!("guarded by ensure_batch"),
        };
        let http_req = self.apply_auth(HttpRequest::post(&url).json(body), cx);
        let value = post_json(&*self.http, http_req).await?;
        // Together wraps the created batch under a `job` key (`{job:{…}, warning}`); unwrap it. Every
        // other flavor returns the batch object directly.
        let value = match self.brand.batch_flavor {
            BatchFlavor::Together => value.get("job").cloned().unwrap_or(value),
            _ => value,
        };
        Ok(batch_value_to_handle(&value))
    }

    async fn batch_retrieve(
        &self,
        upstream_id: &str,
        cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        self.ensure_batch()?;
        let value = self.fetch_batch_value(cx, upstream_id).await?;
        Ok(batch_value_to_handle(&value))
    }

    async fn batch_cancel(
        &self,
        upstream_id: &str,
        cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        self.ensure_batch()?;
        let url = format!(
            "{}/{}/cancel{}",
            self.batch_collection(cx),
            path_segment("batch id", upstream_id)?,
            self.batch_query(cx)
        );
        let req = self.apply_auth(HttpRequest::post(&url), cx);
        let value = post_json(&*self.http, req).await?;
        Ok(batch_value_to_handle(&value))
    }

    /// Stream a batch's results. Every file-based flavor splits results across two files: an *output*
    /// file holding the succeeded requests and an *error* file holding the per-request failures
    /// (OpenAI/Azure/Together/Mistral all do this). We fetch the batch object, then stream both files —
    /// output first, then errors — concatenated, so a request that failed still surfaces as an `Errored`
    /// outcome instead of silently vanishing from the result set. Each line maps via the shared
    /// [`openai_batch_result_line`]; the error file's lines carry a non-null `error`, which that mapper
    /// already turns into an `Errored` outcome. Files are fetched lazily as the stream is consumed
    /// (principle 4 — the error file's connection isn't even opened until the output file is drained).
    async fn batch_results(
        &self,
        upstream_id: &str,
        cx: &ProviderCx,
    ) -> Result<BatchResultStream, ModelError> {
        self.ensure_batch()?;
        let batch = self.fetch_batch_value(cx, upstream_id).await?;
        let file_ids = batch_result_file_ids(&batch);
        if file_ids.is_empty() {
            return Err(ModelError::Mapping("batch has no output file yet".into()));
        }
        // Build one authed GET per file now (sync, no I/O); each is sent lazily inside the stream below.
        let files = self.batch_files(cx);
        let query = self.batch_query(cx);
        // The file ids come from the upstream batch object, but they still land in a path: one segment each.
        let requests = file_ids
            .iter()
            .map(|id| {
                let id = path_segment("file id", id)?;
                Ok(self.apply_auth(HttpRequest::get(format!("{files}/{id}/content{query}")), cx))
            })
            .collect::<Result<Vec<HttpRequest>, ModelError>>()?;
        let http = self.http.clone();
        Ok(Box::pin(async_stream::stream! {
            for req in requests {
                let resp = match send_checked(&*http, req).await {
                    Ok(r) => r,
                    Err(e) => {
                        yield Err(e);
                        return;
                    }
                };
                let mut lines = jsonl_result_stream(resp.body, openai_batch_result_line);
                while let Some(item) = lines.next().await {
                    yield item;
                }
            }
        }))
    }

    fn supports_realtime(&self) -> bool {
        self.brand.realtime_native
    }

    async fn realtime(
        &self,
        params: RealtimeParams,
        peer: RealtimePeer,
        cx: &ProviderCx,
    ) -> Result<(), ModelError> {
        // Only OpenAI and llmleaf have a native Realtime WS upstream; every other compatible brand
        // declares it unsupported so the core bridges over chat streaming (no health penalty).
        if !self.brand.realtime_native {
            return Err(ModelError::Unsupported(format!(
                "provider '{}' has no native realtime transport",
                self.brand.name
            )));
        }
        let endpoint = cx
            .endpoint
            .as_deref()
            .unwrap_or(self.brand.default_endpoint);
        let credential = cx
            .credential
            .as_deref()
            .ok_or_else(|| ModelError::Unavailable("realtime requires a credential".to_string()))?;
        // The OpenAI-specific header knowledge lives here in the provider; the transport is
        // dialect-neutral — it just pumps frames over the dialed socket (principle 7).
        let url = crate::realtime_ws::build_ws_url(endpoint, &params.model);
        let mut headers = vec![("Authorization".to_string(), format!("Bearer {credential}"))];
        if let Some(sid) = cx.setting_str("safety_identifier") {
            headers.push(("openai-safety-identifier".to_string(), sid.to_string()));
        }
        self.realtime.run(url, headers, peer).await
    }
}

/// Whether `model` is one of OpenAI's `gpt-*-transcribe` models, which only take the `json` transcript
/// format (Whisper takes them all).
fn transcribes_plain_json_only(model: &str) -> bool {
    model.starts_with("gpt-") && model.contains("-transcribe")
}

/// Best-effort MIME from a filename extension — providers detect the container by extension, but a
/// sensible `Content-Type` on the multipart part keeps strict gateways happy.
fn guess_audio_mime(filename: &str) -> &'static str {
    match filename
        .rsplit('.')
        .next()
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("mp3") => "audio/mpeg",
        Some("wav") => "audio/wav",
        Some("flac") => "audio/flac",
        Some("ogg") | Some("oga") => "audio/ogg",
        Some("webm") => "audio/webm",
        Some("m4a") | Some("mp4") => "audio/mp4",
        Some("mpeg") | Some("mpga") => "audio/mpeg",
        _ => "application/octet-stream",
    }
}

/// The OpenRouter `input_audio.format` token for an upload, by filename extension. OpenRouter accepts
/// `wav | mp3 | flac | m4a | ogg | webm | aac`; anything unrecognized falls back to `mp3`.
fn audio_format_token(filename: &str) -> &'static str {
    match filename
        .rsplit('.')
        .next()
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("wav") => "wav",
        Some("flac") => "flac",
        Some("m4a") | Some("mp4") => "m4a",
        Some("ogg") | Some("oga") => "ogg",
        Some("webm") => "webm",
        Some("aac") => "aac",
        Some("mp3") | Some("mpeg") | Some("mpga") => "mp3",
        _ => "mp3",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openrouter_models_url_requests_all_output_modalities() {
        // OpenRouter's `/models` defaults to `output_modalities=text`, hiding TTS (audio-output)
        // models; the brand must ask for `=all` so a speech model can be enumerated at all.
        let p = OpenAiCompatProvider::for_kind("openrouter", &crate::transport::Transports::fake())
            .unwrap();
        assert_eq!(
            p.models_url(&ProviderCx::default()),
            "https://openrouter.ai/api/v1/models?output_modalities=all"
        );
        // A brand without the quirk keeps the bare `<endpoint>/models` URL — no stray filter.
        let p = OpenAiCompatProvider::for_kind("openai", &crate::transport::Transports::fake())
            .unwrap();
        assert!(!p
            .models_url(&ProviderCx::default())
            .contains("output_modalities"));
    }

    #[tokio::test]
    async fn voices_fall_back_to_config_declared_for_unknown_upstream() {
        // OpenRouter proxying a Mistral TTS model: no documented catalog, no live API — the operator
        // declares the voices under settings.voices, keyed by the upstream model id.
        let p = OpenAiCompatProvider::for_kind("openrouter", &crate::transport::Transports::fake())
            .unwrap();
        let cx = ProviderCx {
            settings: serde_json::from_value(serde_json::json!({
                "voices": {
                    "mistralai/voxtral-mini-tts-2603": [
                        "aurora",
                        { "id": "basalt", "name": "Basalt", "languages": ["en", "fr"] }
                    ]
                }
            }))
            .unwrap(),
            ..Default::default()
        };

        let voices = p
            .voices("mistralai/voxtral-mini-tts-2603", &cx)
            .await
            .unwrap();
        assert_eq!(voices.len(), 2);
        assert_eq!(voices[0].id, "aurora");
        assert_eq!(voices[0].name, None);
        assert_eq!(voices[1].id, "basalt");
        assert_eq!(voices[1].name.as_deref(), Some("Basalt"));
        assert_eq!(voices[1].languages, vec!["en", "fr"]);

        // A model with nothing declared still reports unsupported (not an empty catalog).
        assert!(matches!(
            p.voices("mistralai/other", &cx).await,
            Err(ModelError::Unsupported(_))
        ));
    }

    #[tokio::test]
    async fn openrouter_voices_come_from_its_speech_catalog() {
        let http = crate::fake::FakeHttpTransport::new(|req| {
            assert!(
                req.url.ends_with("/models?output_modalities=speech"),
                "{}",
                req.url
            );
            Ok(crate::fake::FakeResponse::ok_json(
                &serde_json::json!({ "data": [
                    { "id": "hexgrad/kokoro-82m", "supported_voices": ["af_alloy", "af_bella"] },
                    { "id": "fish-audio/s1", "supported_voices": null }
                ]}),
            ))
        });
        let p = OpenAiCompatProvider::for_kind("openrouter", &http_only(http)).unwrap();
        let cx = voices_cx();
        let voices = p.voices("hexgrad/kokoro-82m", &cx).await.unwrap();
        let ids: Vec<&str> = voices.iter().map(|v| v.id.as_str()).collect();
        assert_eq!(ids, ["af_alloy", "af_bella"]);
        // A speech model the catalog names no voices for is not an empty catalog.
        assert!(matches!(
            p.voices("fish-audio/s1", &cx).await,
            Err(ModelError::Unsupported(_))
        ));
    }

    fn http_only(http: crate::fake::FakeHttpTransport) -> crate::transport::Transports {
        crate::transport::Transports {
            http: std::sync::Arc::new(http),
            realtime: std::sync::Arc::new(crate::fake::FakeRealtimeTransport::scripted(Vec::new())),
        }
    }

    #[tokio::test]
    async fn speech_names_the_voice_the_way_each_brand_reads_it() {
        for (kind, field, other) in [
            ("mistral", "voice_id", "voice"),
            ("openai", "voice", "voice_id"),
            ("openrouter", "voice", "voice_id"),
        ] {
            let http = crate::fake::FakeHttpTransport::new(move |req| {
                let crate::transport::HttpBody::Json(body) = &req.body else {
                    panic!("speech is a JSON request");
                };
                assert_eq!(body[field], "en_paul_happy", "{kind}");
                assert!(body.get(other).is_none(), "{kind}");
                Ok(crate::fake::FakeResponse::ok_json(
                    &serde_json::json!({ "audio_data": "SUQz" }),
                ))
            });
            let p = OpenAiCompatProvider::for_kind(kind, &http_only(http)).unwrap();
            let req = SpeechRequest {
                model: "tts".into(),
                input: "hi".into(),
                voice: "en_paul_happy".into(),
                response_format: Some("mp3".into()),
                speed: None,
                extra: Map::new(),
            };
            let stream = p.speech(req, &voices_cx()).await.unwrap();
            let audio = llmleaf_model::collect_audio(stream).await.unwrap();
            assert_eq!(&audio.data[..], b"ID3");
        }
    }

    #[tokio::test]
    async fn gpt_transcribe_models_are_asked_for_plain_json() {
        for (model, format) in [
            ("gpt-4o-transcribe", "json"),
            ("gpt-4o-mini-transcribe-2025-12-15", "json"),
            ("whisper-1", "verbose_json"),
        ] {
            let http = crate::fake::FakeHttpTransport::new(move |req| {
                let crate::transport::HttpBody::Multipart(form) = &req.body else {
                    panic!("OpenAI transcription is multipart");
                };
                let sent = form.parts.iter().find_map(|p| match p {
                    crate::transport::MultipartPart::Text { name, value }
                        if name == "response_format" =>
                    {
                        Some(value.as_str())
                    }
                    _ => None,
                });
                assert_eq!(sent, Some(format), "{model}");
                Ok(crate::fake::FakeResponse::ok_json(
                    &serde_json::json!({ "text": "hello" }),
                ))
            });
            let p = OpenAiCompatProvider::for_kind("openai", &http_only(http)).unwrap();
            let req = TranscriptionRequest {
                model: model.into(),
                audio: bytes::Bytes::from_static(b"RIFF"),
                filename: "audio.wav".into(),
                language: None,
                prompt: None,
                response_format: Some("verbose_json".into()),
                temperature: None,
                extra: Map::new(),
            };
            assert_eq!(p.transcribe(req, &voices_cx()).await.unwrap().text, "hello");
        }
    }

    #[tokio::test]
    async fn voices_documented_catalog_wins_over_config() {
        // The OpenAI namespace resolves to the documented catalog even if config also declares voices —
        // the live/documented source takes precedence; config is only a fallback.
        let p = OpenAiCompatProvider::for_kind("openrouter", &crate::transport::Transports::fake())
            .unwrap();
        let cx = ProviderCx {
            settings: serde_json::from_value(serde_json::json!({
                "voices": { "openai/tts-1": ["should-not-be-used"] }
            }))
            .unwrap(),
            ..Default::default()
        };
        let voices = p.voices("openai/tts-1", &cx).await.unwrap();
        assert_eq!(voices.len(), 6); // OpenAI classic catalog, not the single declared id
        assert!(voices.iter().any(|v| v.id == "alloy"));
    }

    /// A scripted Mistral voices upstream: serves `total` synthetic voices in `page` slices, honoring
    /// (or, when `ignore_offset`, deliberately dropping) the request's `offset` — and asserts every
    /// request carries the explicit `type=all` (the server default can hide presets) plus auth.
    fn voices_upstream(total: usize, ignore_offset: bool) -> crate::fake::FakeHttpTransport {
        crate::fake::FakeHttpTransport::new(move |req| {
            assert!(
                req.url.contains("type=all"),
                "voices fetch must request presets explicitly: {}",
                req.url
            );
            assert!(req
                .headers
                .iter()
                .any(|(n, v)| n == "Authorization" && v == "Bearer test-key"));
            let offset: usize = if ignore_offset {
                0
            } else {
                req.url
                    .split("offset=")
                    .nth(1)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0)
            };
            let items: Vec<serde_json::Value> = (offset..total.min(offset + 100))
                .map(|i| serde_json::json!({ "id": format!("uuid-{i}"), "slug": format!("voice_{i}") }))
                .collect();
            Ok(crate::fake::FakeResponse::ok_json(&serde_json::json!({
                "items": items, "total": total, "page": 1, "page_size": 100
            })))
        })
    }

    fn voices_cx() -> ProviderCx {
        ProviderCx {
            credential: Some("test-key".into()),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn mistral_voices_follow_pagination_to_the_total() {
        // 250 voices at 100 per page → three requests, every voice listed exactly once. The old
        // single `limit=1000` shot both gambled on an undocumented page cap and silently truncated
        // anything past it.
        let transports = crate::transport::Transports {
            http: std::sync::Arc::new(voices_upstream(250, false)),
            realtime: std::sync::Arc::new(crate::fake::FakeRealtimeTransport::scripted(Vec::new())),
        };
        let p = OpenAiCompatProvider::for_kind("mistral", &transports).unwrap();
        let voices = p
            .voices("voxtral-mini-tts-2603", &voices_cx())
            .await
            .unwrap();
        assert_eq!(voices.len(), 250);
        assert_eq!(voices[0].id, "voice_0");
        assert_eq!(voices[249].id, "voice_249");
    }

    #[tokio::test]
    async fn mistral_voices_terminate_on_an_offset_ignoring_upstream() {
        // An upstream that repeats the first page regardless of `offset` must terminate with one
        // page's unique voices — the duplicate guard, not the page cap, ends the loop.
        let transports = crate::transport::Transports {
            http: std::sync::Arc::new(voices_upstream(250, true)),
            realtime: std::sync::Arc::new(crate::fake::FakeRealtimeTransport::scripted(Vec::new())),
        };
        let p = OpenAiCompatProvider::for_kind("mistral", &transports).unwrap();
        let voices = p
            .voices("voxtral-mini-tts-2603", &voices_cx())
            .await
            .unwrap();
        assert_eq!(voices.len(), 100);
    }

    #[tokio::test]
    async fn mistral_voices_fall_back_to_declared_when_the_live_fetch_fails() {
        // The live catalog is authoritative, but an upstream failure lands on the operator-declared
        // list (config is a genuine fallback) — and only then.
        let transports = crate::transport::Transports {
            http: std::sync::Arc::new(crate::fake::FakeHttpTransport::status(
                500,
                r#"{"detail":"boom"}"#,
            )),
            realtime: std::sync::Arc::new(crate::fake::FakeRealtimeTransport::scripted(Vec::new())),
        };
        let p = OpenAiCompatProvider::for_kind("mistral", &transports).unwrap();
        let cx = ProviderCx {
            credential: Some("test-key".into()),
            settings: serde_json::from_value(serde_json::json!({
                "voices": { "voxtral-mini-tts-2603": ["en_paul_excited"] }
            }))
            .unwrap(),
            ..Default::default()
        };
        let voices = p.voices("voxtral-mini-tts-2603", &cx).await.unwrap();
        assert_eq!(voices.len(), 1);
        assert_eq!(voices[0].id, "en_paul_excited");

        // With nothing declared the upstream error surfaces — never an invented empty catalog.
        assert!(p
            .voices("voxtral-mini-tts-2603", &voices_cx())
            .await
            .is_err());
    }

    #[test]
    fn only_mistral_advertises_a_live_voices_api() {
        assert!(Brand::for_kind("mistral").unwrap().voices_api);
        // Brands with no real list-voices endpoint must not claim one (they'd fetch a 404).
        for kind in ["openai", "openrouter", "groq", "azure-openai", "together"] {
            assert!(
                !Brand::for_kind(kind).unwrap().voices_api,
                "{kind} should not advertise a voices API"
            );
        }
    }

    #[test]
    fn known_kinds_resolve() {
        for kind in Brand::kinds() {
            assert!(
                Brand::for_kind(kind).is_some(),
                "kind {kind} should resolve"
            );
        }
        assert!(Brand::for_kind("not-a-provider").is_none());
    }

    #[test]
    fn azure_url_embeds_deployment_and_version() {
        let p =
            OpenAiCompatProvider::for_kind("azure", &crate::transport::Transports::fake()).unwrap();
        let cx = ProviderCx {
            endpoint: Some("https://my-res.openai.azure.com".into()),
            ..Default::default()
        };
        let url = p.build_url(&cx, "gpt-4o-deploy").unwrap();
        assert_eq!(
            url,
            "https://my-res.openai.azure.com/openai/deployments/gpt-4o-deploy/chat/completions?api-version=2024-10-21"
        );
    }

    #[test]
    fn standard_url_appends_chat_completions() {
        let p =
            OpenAiCompatProvider::for_kind("groq", &crate::transport::Transports::fake()).unwrap();
        let url = p
            .build_url(&ProviderCx::default(), "llama-3.3-70b")
            .unwrap();
        assert_eq!(url, "https://api.groq.com/openai/v1/chat/completions");
    }

    #[test]
    fn cerebras_lists_models_from_its_public_endpoint() {
        // Cerebras's richest catalog is the unauthenticated public endpoint, not the id-only
        // authed `/v1/models` — the brand advertises listing and points at that fixed URL.
        let brand = Brand::for_kind("cerebras").unwrap();
        assert!(brand.models_api);
        assert_eq!(
            brand.models_url_override,
            Some("https://api.cerebras.ai/public/v1/models")
        );
        let p = OpenAiCompatProvider::for_kind("cerebras", &crate::transport::Transports::fake())
            .unwrap();
        assert_eq!(
            p.models_url(&ProviderCx::default()),
            "https://api.cerebras.ai/public/v1/models"
        );
        // The public catalog is a fixed host path; an operator `endpoint` override (which redirects
        // chat) must NOT redirect it.
        let cx = ProviderCx {
            endpoint: Some("https://proxy.example/v1".into()),
            ..Default::default()
        };
        assert_eq!(
            p.models_url(&cx),
            "https://api.cerebras.ai/public/v1/models"
        );
    }

    #[test]
    fn standard_brands_list_models_under_their_endpoint() {
        // No override → the default `<endpoint>/models` shape (and Azure's resource-scoped variant).
        let oa = OpenAiCompatProvider::for_kind("openai", &crate::transport::Transports::fake())
            .unwrap();
        assert!(Brand::for_kind("openai")
            .unwrap()
            .models_url_override
            .is_none());
        assert_eq!(
            oa.models_url(&ProviderCx::default()),
            "https://api.openai.com/v1/models"
        );
        let az =
            OpenAiCompatProvider::for_kind("azure", &crate::transport::Transports::fake()).unwrap();
        let az_cx = ProviderCx {
            endpoint: Some("https://my-res.openai.azure.com".into()),
            ..Default::default()
        };
        assert_eq!(
            az.models_url(&az_cx),
            "https://my-res.openai.azure.com/openai/models?api-version=2024-10-21"
        );
    }

    #[test]
    fn newly_enabled_live_catalogs_use_their_documented_urls() {
        let transports = crate::transport::Transports::fake();
        for (kind, expected) in [
            ("requesty", "https://router.requesty.ai/v1/models"),
            ("deepseek", "https://api.deepseek.com/models"),
        ] {
            let brand = Brand::for_kind(kind).unwrap();
            assert!(brand.models_api, "{kind}");
            let provider = OpenAiCompatProvider::for_kind(kind, &transports).unwrap();
            assert_eq!(
                provider.models_url(&ProviderCx::default()),
                expected,
                "{kind}"
            );
        }

        let xai = Brand::for_kind("xai").unwrap();
        assert!(xai.models_api);
        assert_eq!(xai.models_url_override, Some(XAI_LANGUAGE_MODELS_URL));
        let provider = OpenAiCompatProvider::for_kind("xai", &transports).unwrap();
        assert_eq!(
            provider.models_url(&ProviderCx::default()),
            "https://api.x.ai/v1/language-models"
        );
    }

    #[test]
    fn groq_lists_models_from_its_openai_v1_endpoint() {
        // Groq enumerates models at the standard `<endpoint>/models`; because its base already carries
        // `/openai/v1`, that resolves to Groq's documented list-models URL. No fixed override (unlike
        // Cerebras): an operator `endpoint` override redirects listing along with chat.
        let brand = Brand::for_kind("groq").unwrap();
        assert!(brand.models_api);
        assert!(brand.models_url_override.is_none());
        let p =
            OpenAiCompatProvider::for_kind("groq", &crate::transport::Transports::fake()).unwrap();
        assert_eq!(
            p.models_url(&ProviderCx::default()),
            "https://api.groq.com/openai/v1/models"
        );
        let cx = ProviderCx {
            endpoint: Some("https://proxy.example/openai/v1".into()),
            ..Default::default()
        };
        assert_eq!(p.models_url(&cx), "https://proxy.example/openai/v1/models");
    }

    #[test]
    fn only_groq_filters_inactive_models() {
        // Groq is the one brand whose listing flags retired models with `active:false`; it alone filters.
        assert!(Brand::for_kind("groq").unwrap().filter_inactive_models);
        for kind in [
            "openai",
            "openrouter",
            "mistral",
            "together",
            "cerebras",
            "azure",
        ] {
            assert!(
                !Brand::for_kind(kind).unwrap().filter_inactive_models,
                "{kind} must not drop models"
            );
        }
    }

    #[test]
    fn drop_inactive_omits_only_explicit_false_for_filtering_brands() {
        // Build three parsed entries: live (active:true), retired (active:false), and one with no flag.
        let entry = |id: &str, active: Option<bool>| {
            let mut m = ModelInfo::new(id);
            if let Some(a) = active {
                m.extra.insert("active".into(), json!(a));
            }
            m
        };
        let models = || {
            vec![
                entry("live", Some(true)),
                entry("retired", Some(false)),
                entry("no-flag", None),
            ]
        };

        // Groq filters: the retired model is dropped; live and flag-less ones are kept.
        let groq = Brand::for_kind("groq").unwrap();
        let kept: Vec<String> = drop_inactive(&groq, models())
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(kept, ["live", "no-flag"]);

        // A non-filtering brand keeps everything — even an `active:false` entry rides through untouched.
        let openai = Brand::for_kind("openai").unwrap();
        assert_eq!(drop_inactive(&openai, models()).len(), 3);
    }

    #[test]
    fn reasoning_brands_select_max_completion_tokens() {
        assert_eq!(
            Brand::for_kind("openai").unwrap().max_tokens_field,
            "max_completion_tokens"
        );
        assert_eq!(
            Brand::for_kind("meta").unwrap().max_tokens_field,
            "max_completion_tokens"
        );
        assert_eq!(
            Brand::for_kind("xai").unwrap().max_tokens_field,
            "max_completion_tokens"
        );
        assert_eq!(
            Brand::for_kind("azure").unwrap().max_tokens_field,
            "max_completion_tokens"
        );
        assert_eq!(
            Brand::for_kind("cerebras").unwrap().max_tokens_field,
            "max_completion_tokens"
        );
        assert_eq!(
            Brand::for_kind("moonshot").unwrap().max_tokens_field,
            "max_completion_tokens"
        );
        // Broadest-compatibility brands keep legacy max_tokens.
        assert_eq!(
            Brand::for_kind("groq").unwrap().max_tokens_field,
            "max_tokens"
        );
        assert_eq!(
            Brand::for_kind("zai").unwrap().max_tokens_field,
            "max_tokens"
        );
    }

    #[test]
    fn aliases_resolve_to_canonical_brand() {
        assert_eq!(Brand::for_kind("meta-ai").unwrap().name, "meta");
        assert_eq!(Brand::for_kind("meta-model-api").unwrap().name, "meta");
        assert_eq!(Brand::for_kind("muse").unwrap().name, "meta");
        assert_eq!(Brand::for_kind("z.ai").unwrap().name, "zai");
        assert_eq!(Brand::for_kind("glm").unwrap().name, "zai");
        assert_eq!(Brand::for_kind("kimi").unwrap().name, "moonshot");
        assert_eq!(Brand::for_kind("kimi-k2").unwrap().name, "moonshot");
        assert_eq!(Brand::for_kind("glm-coding").unwrap().name, "zai-coding");
        assert_eq!(
            Brand::for_kind("kimi-for-coding").unwrap().name,
            "kimi-coding"
        );
        assert_eq!(Brand::for_kind("minimax-coding").unwrap().name, "minimax");
        assert_eq!(
            Brand::for_kind("minimax-token-plan").unwrap().name,
            "minimax"
        );
    }

    #[test]
    fn requesty_routes_through_the_gateway() {
        let brand = Brand::for_kind("requesty").unwrap();
        assert!(matches!(brand.auth, AuthStyle::Bearer));
        // Gateway, like OpenRouter: normalizes the legacy max_tokens field, no native batch/voices.
        assert_eq!(brand.max_tokens_field, "max_tokens");
        assert!(!brand.voices_api);
        assert_eq!(brand.batch_flavor, BatchFlavor::Unsupported);
        let p = OpenAiCompatProvider::for_kind("requesty", &crate::transport::Transports::fake())
            .unwrap();
        let url = p
            .build_url(&ProviderCx::default(), "openai/gpt-4o")
            .unwrap();
        assert_eq!(url, "https://router.requesty.ai/v1/chat/completions");
    }

    #[test]
    fn additional_openai_wire_providers_build_their_documented_urls() {
        let transports = crate::transport::Transports::fake();

        let hf = OpenAiCompatProvider::for_kind("huggingface", &transports).unwrap();
        assert_eq!(
            hf.build_url(&ProviderCx::default(), "openai/gpt-oss-120b:fastest")
                .unwrap(),
            "https://router.huggingface.co/v1/chat/completions"
        );
        assert_eq!(
            hf.models_url(&ProviderCx::default()),
            "https://router.huggingface.co/v1/models"
        );

        let deepinfra = OpenAiCompatProvider::for_kind("deepinfra", &transports).unwrap();
        assert_eq!(
            deepinfra
                .build_url(&ProviderCx::default(), "meta-llama/Llama-3.3-70B-Instruct")
                .unwrap(),
            "https://api.deepinfra.com/v1/openai/chat/completions"
        );
        assert_eq!(
            deepinfra.models_url(&ProviderCx::default()),
            "https://api.deepinfra.com/models/list"
        );

        let nim = OpenAiCompatProvider::for_kind("nim", &transports).unwrap();
        assert_eq!(
            nim.build_url(&ProviderCx::default(), "meta/llama-3.1-8b-instruct")
                .unwrap(),
            "http://localhost:8000/v1/chat/completions"
        );
        assert_eq!(
            nim.models_url(&ProviderCx::default()),
            "http://localhost:8000/v1/models"
        );

        let qianfan = OpenAiCompatProvider::for_kind("baidu-qianfan", &transports).unwrap();
        assert_eq!(
            qianfan
                .build_url(&ProviderCx::default(), "ernie-4.5-turbo-32k")
                .unwrap(),
            "https://qianfan.baidubce.com/v2/chat/completions"
        );
        assert_eq!(
            qianfan.models_url(&ProviderCx::default()),
            "https://qianfan.baidubce.com/v2/models"
        );
    }

    #[test]
    fn account_and_region_scoped_providers_use_the_configured_endpoint() {
        let transports = crate::transport::Transports::fake();
        let cases = [
            ("bedrock", "https://bedrock-mantle.eu-central-1.api.aws/v1"),
            (
                "cloudflare",
                "https://api.cloudflare.com/client/v4/accounts/account-id/ai/v1",
            ),
            (
                "oci",
                "https://inference.generativeai.eu-frankfurt-1.oci.oraclecloud.com/openai/v1",
            ),
            (
                "databricks",
                "https://workspace.cloud.databricks.com/ai-gateway/mlflow/v1",
            ),
        ];
        for (kind, endpoint) in cases {
            let p = OpenAiCompatProvider::for_kind(kind, &transports).unwrap();
            let cx = ProviderCx {
                endpoint: Some(endpoint.into()),
                ..Default::default()
            };
            assert_eq!(
                p.build_url(&cx, "model").unwrap(),
                format!("{endpoint}/chat/completions"),
                "{kind}"
            );
            assert!(matches!(
                Brand::for_kind(kind).unwrap().auth,
                AuthStyle::Bearer
            ));
        }
    }

    #[test]
    fn additional_provider_aliases_resolve_to_canonical_names() {
        for (alias, canonical) in [
            ("amazon-bedrock", "bedrock"),
            ("aws-bedrock", "bedrock"),
            ("hugging-face", "huggingface"),
            ("hf", "huggingface"),
            ("deep-infra", "deepinfra"),
            ("workers-ai", "cloudflare"),
            ("cloudflare-workers-ai", "cloudflare"),
            ("oracle", "oci"),
            ("oci-generative-ai", "oci"),
            ("databricks-model-serving", "databricks"),
            ("nim", "nvidia-nim"),
            ("baidu", "baidu-qianfan"),
            ("qianfan", "baidu-qianfan"),
            ("baidu-ai-cloud", "baidu-qianfan"),
        ] {
            assert_eq!(Brand::for_kind(alias).unwrap().name, canonical, "{alias}");
        }
    }

    #[tokio::test]
    async fn deepinfra_fetches_its_public_rich_catalog_without_inference_auth() {
        let http = crate::fake::FakeHttpTransport::new(|req| {
            assert_eq!(req.url, "https://api.deepinfra.com/models/list");
            assert!(
                req.headers.iter().all(|(name, _)| name != "Authorization"),
                "the documented public catalog must not receive the inference bearer token"
            );
            Ok(crate::fake::FakeResponse::ok_json(&json!([{
                "model_name": "meta-llama/Llama-3.3-70B-Instruct",
                "type": "text-generation",
                "pricing": { "type": "tokens", "input": 0.23, "output": 0.40 },
                "max_tokens": 131072,
                "deprecated": false
            }])))
        });
        let transports = crate::transport::Transports {
            http: std::sync::Arc::new(http),
            realtime: std::sync::Arc::new(crate::fake::FakeRealtimeTransport::scripted(Vec::new())),
        };
        let p = OpenAiCompatProvider::for_kind("deepinfra", &transports).unwrap();
        let models = p
            .models(&ProviderCx {
                credential: Some("secret-inference-key".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "meta-llama/Llama-3.3-70B-Instruct");
        assert_eq!(models[0].extra.get("max_tokens"), Some(&json!(131072)));
    }

    #[tokio::test]
    async fn zai_base_and_documented_general_catalog_are_exact() {
        // The /api/paas/v4 base must NOT gain an extra /v1 — chat/completions appends directly.
        let p =
            OpenAiCompatProvider::for_kind("zai", &crate::transport::Transports::fake()).unwrap();
        let url = p.build_url(&ProviderCx::default(), "glm-4.6").unwrap();
        assert_eq!(url, "https://api.z.ai/api/paas/v4/chat/completions");
        let models = p.models(&ProviderCx::default()).await.unwrap();
        assert_eq!(models.len(), 24);
        assert!(models
            .iter()
            .any(|model| model.id == "autoglm-phone-multilingual"));
        assert!(models.iter().any(|model| model.id == "glm-5.4"));
        assert!(models.iter().any(|model| model.id == "glm-5.3"));
        assert!(!models.iter().any(|model| model.id == "glm-ocr"));
        assert!(models
            .iter()
            .all(|model| model.modality == Some(Modality::Llm)));
    }

    #[test]
    fn qianfan_brand_exposes_documented_openai_wire_capabilities() {
        for kind in ["baidu", "qianfan", "baidu-qianfan", "baidu-ai-cloud"] {
            let brand = Brand::for_kind(kind).unwrap();
            assert_eq!(brand.name, "baidu-qianfan", "{kind}");
            assert_eq!(
                brand.default_endpoint, "https://qianfan.baidubce.com/v2",
                "{kind}"
            );
            assert!(matches!(brand.auth, AuthStyle::Bearer), "{kind}");
            assert_eq!(brand.max_tokens_field, "max_tokens", "{kind}");
            assert!(brand.supports_stream, "{kind}");
            assert!(brand.models_api, "{kind}");
            assert!(brand.rerank_api, "{kind}");
            assert_eq!(brand.batch_flavor, BatchFlavor::Qianfan, "{kind}");
            assert_eq!(brand.chat_api, ChatApi::Completions, "{kind}");
        }
    }

    #[test]
    fn qianfan_batch_statuses_map_to_the_canonical_ladder() {
        assert_eq!(map_batch_status("Running"), BatchStatus::InProgress);
        assert_eq!(map_batch_status("Done"), BatchStatus::Completed);
        assert_eq!(map_batch_status("Stopping"), BatchStatus::Canceling);
        assert_eq!(map_batch_status("Stopped"), BatchStatus::Canceled);
        assert_eq!(map_batch_status("Failed"), BatchStatus::Failed);
        assert_eq!(map_batch_status("Expired"), BatchStatus::Expired);
    }

    #[tokio::test]
    async fn zai_coding_plan_serves_from_its_dedicated_base_and_lists_documented_models() {
        // The GLM Coding Plan subscription is its own kind because the endpoint is the difference:
        // coding-plan keys serve ONLY at /api/coding/paas/v4. Everything else matches `zai`.
        let p = OpenAiCompatProvider::for_kind("zai-coding", &crate::transport::Transports::fake())
            .unwrap();
        let url = p.build_url(&ProviderCx::default(), "glm-4.6").unwrap();
        assert_eq!(url, "https://api.z.ai/api/coding/paas/v4/chat/completions");
        let brand = Brand::for_kind("zai-coding").unwrap();
        assert_eq!(brand.max_tokens_field, "max_tokens");
        assert!(!brand.models_api);

        let models = p.models(&ProviderCx::default()).await.unwrap();
        assert_eq!(
            models
                .iter()
                .map(|model| model.id.as_str())
                .collect::<Vec<_>>(),
            [
                "glm-5.4",
                "glm-5.3",
                "glm-5.3-flash",
                "glm-5-turbo",
                "glm-4.7",
                "glm-5.2",
                "glm-5.1"
            ]
        );
        assert!(models
            .iter()
            .all(|model| model.modality == Some(Modality::Llm)));
        assert!(models
            .iter()
            .all(|model| model.allow_pricing_enrichment == Some(false)));
    }

    #[tokio::test]
    async fn kimi_coding_subscription_serves_and_lists_membership_catalog() {
        // "Kimi for Coding" keys come from kimi.com/code/console and serve only on api.kimi.com's
        // /coding/v1 base — a different host than pay-as-you-go `moonshot`. Same reasoning-era
        // max_completion_tokens field; the host has no list API, so model discovery is documented.
        let p =
            OpenAiCompatProvider::for_kind("kimi-coding", &crate::transport::Transports::fake())
                .unwrap();
        let url = p
            .build_url(&ProviderCx::default(), "kimi-for-coding")
            .unwrap();
        assert_eq!(url, "https://api.kimi.com/coding/v1/chat/completions");
        let brand = Brand::for_kind("kimi-coding").unwrap();
        assert_eq!(brand.max_tokens_field, "max_completion_tokens");
        assert!(!brand.models_api);
        assert_eq!(brand.batch_flavor, BatchFlavor::Unsupported);
        let models = p.models(&ProviderCx::default()).await.unwrap();
        assert_eq!(
            models
                .iter()
                .map(|model| model.id.as_str())
                .collect::<Vec<_>>(),
            [
                "k3",
                "k3-256k",
                "kimi-for-coding",
                "kimi-for-coding-highspeed"
            ]
        );
        assert!(models
            .iter()
            .all(|model| model.allow_pricing_enrichment == Some(false)));
    }

    #[tokio::test]
    async fn minimax_kinds_share_endpoint_but_use_plan_appropriate_catalogs() {
        // MiniMax's Token Plan (né Coding Plan) rides the same host and paths as pay-as-you-go —
        // only the key differs — so every subscription kind resolves to the identical brand row
        // rather than implying an endpoint difference that does not exist.
        for kind in ["minimax", "minimax-coding", "minimax-token-plan"] {
            let brand = Brand::for_kind(kind).unwrap();
            assert_eq!(brand.name, "minimax", "{kind}");
            assert_eq!(
                brand.default_endpoint, "https://api.minimax.io/v1",
                "{kind}"
            );
            assert!(brand.base_resp_envelope, "{kind}");
            assert_eq!(brand.max_tokens_field, "max_completion_tokens", "{kind}");
            // No public `GET /models` (404) — availability comes from documented static IDs.
            assert!(!brand.models_api, "{kind}");
        }
        let p = OpenAiCompatProvider::for_kind("minimax", &crate::transport::Transports::fake())
            .unwrap();
        let url = p.build_url(&ProviderCx::default(), "MiniMax-M3").unwrap();
        assert_eq!(url, "https://api.minimax.io/v1/chat/completions");
        let payg = p.models(&ProviderCx::default()).await.unwrap();
        assert_eq!(payg.len(), 8);
        assert!(payg.iter().any(|model| model.id == "M2-her"));
        assert!(payg
            .iter()
            .all(|model| model.allow_pricing_enrichment.is_none()));

        for kind in ["minimax-coding", "minimax-token-plan"] {
            let provider =
                OpenAiCompatProvider::for_kind(kind, &crate::transport::Transports::fake())
                    .unwrap();
            let plan = provider.models(&ProviderCx::default()).await.unwrap();
            assert_eq!(
                plan.iter()
                    .map(|model| model.id.as_str())
                    .collect::<Vec<_>>(),
                ["MiniMax-M2.7", "MiniMax-M2.7-highspeed"],
                "{kind}"
            );
            assert!(plan
                .iter()
                .all(|model| model.allow_pricing_enrichment == Some(false)));
        }
    }

    #[test]
    fn perplexity_targets_the_agent_api_responses_alias_and_live_catalog() {
        // Sonar Chat Completions retired on 2026-09-27; the Agent API answers the OpenAI Responses
        // alias at /v1/responses and lists models at /v1/models.
        let brand = Brand::for_kind("perplexity").unwrap();
        assert_eq!(brand.chat_api, ChatApi::Responses);
        assert_eq!(brand.responses_flavor, ResponsesFlavor::OpenAi);
        assert!(brand.models_api);
        assert!(brand.documented_models.is_none());
        let p = OpenAiCompatProvider::for_kind("perplexity", &crate::transport::Transports::fake())
            .unwrap();
        let cx = ProviderCx::default();
        assert_eq!(
            p.responses_url(&cx),
            "https://api.perplexity.ai/v1/responses"
        );
        assert_eq!(p.models_url(&cx), "https://api.perplexity.ai/v1/models");
        // An operator still on the legacy surface pins both back.
        let legacy = ProviderCx {
            endpoint: Some("https://api.perplexity.ai".into()),
            settings: serde_json::from_value(json!({ "chat_api": "completions" })).unwrap(),
            ..Default::default()
        };
        assert_eq!(
            p.build_url(&legacy, "sonar").unwrap(),
            "https://api.perplexity.ai/chat/completions"
        );
    }

    #[test]
    fn only_minimax_carries_the_base_resp_envelope() {
        assert!(Brand::for_kind("minimax").unwrap().base_resp_envelope);
        for kind in ["openai", "zai", "zai-coding", "moonshot", "kimi-coding"] {
            assert!(
                !Brand::for_kind(kind).unwrap().base_resp_envelope,
                "{kind} must not pay the envelope check"
            );
        }
    }

    #[test]
    fn base_resp_codes_map_to_the_http_status_they_stand_for() {
        let err = |code: i64| {
            base_resp_error(&json!({
                "base_resp": { "status_code": code, "status_msg": "msg" }
            }))
        };
        let status = |code: i64| match err(code) {
            Some(ModelError::Upstream { status, .. }) => status,
            other => panic!("code {code} should classify as Upstream, got {other:?}"),
        };
        assert_eq!(status(1004), 401); // auth failure
        assert_eq!(status(2049), 401); // invalid API key
        assert_eq!(status(1008), 402); // insufficient balance
        assert_eq!(status(1002), 429); // rate limit
        assert_eq!(status(2056), 429); // quota exhausted
        assert_eq!(status(2013), 400); // invalid params
        assert_eq!(status(1001), 504); // timeout
        assert_eq!(status(1013), 500); // internal service error
                                       // The message carries the business code + upstream text for the event stream.
        match err(1002) {
            Some(ModelError::Upstream { message, .. }) => {
                assert_eq!(message, "minimax base_resp 1002: msg");
            }
            other => panic!("expected Upstream, got {other:?}"),
        }
        // `status_code: 0` (and an envelope-free body) is success, not an error.
        assert!(err(0).is_none());
        assert!(base_resp_error(&json!({ "choices": [] })).is_none());
    }

    #[test]
    fn only_openrouter_uses_json_base64_transcription() {
        // OpenRouter's transcription endpoint takes JSON+base64; every other brand stays multipart.
        assert!(
            Brand::for_kind("openrouter")
                .unwrap()
                .transcription_json_base64
        );
        for kind in ["openai", "groq", "azure", "mistral", "together"] {
            assert!(
                !Brand::for_kind(kind).unwrap().transcription_json_base64,
                "{kind} must keep the OpenAI multipart transcription shape"
            );
        }
    }

    #[test]
    fn audio_format_token_maps_by_extension() {
        assert_eq!(audio_format_token("clip.mp3"), "mp3");
        assert_eq!(audio_format_token("clip.WAV"), "wav"); // case-insensitive
        assert_eq!(audio_format_token("clip.m4a"), "m4a");
        assert_eq!(audio_format_token("clip.oga"), "ogg");
        assert_eq!(audio_format_token("noext"), "mp3"); // unknown → mp3
    }

    #[test]
    fn batch_flavor_assignment() {
        use BatchFlavor::*;
        let f = |k: &str| Brand::for_kind(k).unwrap().batch_flavor;
        assert_eq!(f("openai"), OpenAi);
        assert_eq!(f("groq"), OpenAi);
        assert_eq!(f("moonshot"), OpenAi);
        assert_eq!(f("mistral"), MistralJobs);
        assert_eq!(f("together"), Together);
        assert_eq!(f("qianfan"), Qianfan);
        assert_eq!(f("azure"), AzureOpenAi);
        // Brands with no batch API stay unsupported.
        assert_eq!(f("deepseek"), Unsupported);
        assert_eq!(f("openrouter"), Unsupported);
        assert_eq!(f("perplexity"), Unsupported);
    }

    #[test]
    fn batch_urls_and_purpose_by_flavor() {
        // OpenAI-wire: /batches + /files, no query, purpose "batch", line carries method/url.
        let oa = OpenAiCompatProvider::for_kind("openai", &crate::transport::Transports::fake())
            .unwrap();
        let cx = ProviderCx::default();
        assert_eq!(
            oa.batch_collection(&cx),
            "https://api.openai.com/v1/batches"
        );
        assert_eq!(oa.batch_files(&cx), "https://api.openai.com/v1/files");
        assert_eq!(oa.batch_query(&cx), "");
        assert_eq!(oa.batch_purpose(), "batch");

        // Together: own purpose, OpenAI-wire URLs.
        let tg = OpenAiCompatProvider::for_kind("together", &crate::transport::Transports::fake())
            .unwrap();
        assert_eq!(tg.batch_purpose(), "batch-api");
        assert_eq!(
            tg.batch_collection(&cx),
            "https://api.together.ai/v1/batches"
        );

        // Mistral: jobs path.
        let ms = OpenAiCompatProvider::for_kind("mistral", &crate::transport::Transports::fake())
            .unwrap();
        assert_eq!(
            ms.batch_collection(&cx),
            "https://api.mistral.ai/v1/batch/jobs"
        );

        // Qianfan: OpenAI-shaped resources under its current `/v2` base.
        let qf = OpenAiCompatProvider::for_kind("qianfan", &crate::transport::Transports::fake())
            .unwrap();
        assert_eq!(
            qf.batch_collection(&cx),
            "https://qianfan.baidubce.com/v2/batches"
        );
        assert_eq!(qf.batch_files(&cx), "https://qianfan.baidubce.com/v2/files");
        assert_eq!(qf.batch_chat_path(&cx), "/v2/chat/completions");
        let intl_cx = ProviderCx {
            endpoint: Some("https://api.baiduqianfan.ai/v1".into()),
            ..Default::default()
        };
        assert_eq!(qf.batch_chat_path(&intl_cx), "/v1/chat/completions");

        // Azure: resource-scoped /openai/batches with ?api-version, operator endpoint.
        let az =
            OpenAiCompatProvider::for_kind("azure", &crate::transport::Transports::fake()).unwrap();
        let az_cx = ProviderCx {
            endpoint: Some("https://my-res.openai.azure.com".into()),
            ..Default::default()
        };
        assert_eq!(
            az.batch_collection(&az_cx),
            "https://my-res.openai.azure.com/openai/batches"
        );
        assert_eq!(
            az.batch_files(&az_cx),
            "https://my-res.openai.azure.com/openai/files"
        );
        assert_eq!(az.batch_query(&az_cx), "?api-version=2024-10-21");
    }

    #[test]
    fn batch_line_envelope_by_flavor() {
        use llmleaf_model::{BatchItem, ChatRequest, Message, Role};
        let item = BatchItem {
            custom_id: "x".into(),
            request: ChatRequest {
                model: "m".into(),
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
            },
        };
        // OpenAI/Azure wrap with method + url.
        let oa = OpenAiCompatProvider::for_kind("openai", &crate::transport::Transports::fake())
            .unwrap()
            .batch_line(&item, &ProviderCx::default());
        assert_eq!(oa["method"], "POST");
        assert_eq!(oa["url"], "/v1/chat/completions");
        assert_eq!(oa["custom_id"], "x");
        assert!(oa["body"]["model"] == "m");
        // Together/Mistral carry just custom_id + body.
        let tg = OpenAiCompatProvider::for_kind("together", &crate::transport::Transports::fake())
            .unwrap()
            .batch_line(&item, &ProviderCx::default());
        assert!(tg.get("method").is_none());
        assert_eq!(tg["custom_id"], "x");
        assert_eq!(tg["body"]["model"], "m");

        // Qianfan keeps the OpenAI envelope but names its documented `/v2` operation.
        let qf = OpenAiCompatProvider::for_kind("qianfan", &crate::transport::Transports::fake())
            .unwrap()
            .batch_line(&item, &ProviderCx::default());
        assert_eq!(qf["method"], "POST");
        assert_eq!(qf["url"], "/v2/chat/completions");
        assert_eq!(qf["body"]["model"], "m");
    }

    #[test]
    fn batch_results_read_output_then_error_file() {
        // Both files present → output first, error second (so failures never go missing).
        let v = json!({ "output_file_id": "out", "error_file_id": "err" });
        assert_eq!(batch_result_file_ids(&v), ["out", "err"]);
        // Mistral's key names (`*_file`) work via the fallback.
        let v = json!({ "output_file": "o", "error_file": "e" });
        assert_eq!(batch_result_file_ids(&v), ["o", "e"]);
        // A fully-failed batch may have only an error file — it must still be streamed.
        let v = json!({ "error_file_id": "err" });
        assert_eq!(batch_result_file_ids(&v), ["err"]);
        // Output only (the common success case) is unchanged.
        let v = json!({ "output_file_id": "out" });
        assert_eq!(batch_result_file_ids(&v), ["out"]);
        // No files yet → empty, which the caller turns into "no output file yet".
        assert!(batch_result_file_ids(&json!({})).is_empty());
    }

    fn chat_req(model: &str) -> ChatRequest {
        use llmleaf_model::{Message, Role};
        ChatRequest {
            model: model.into(),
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
        }
    }

    fn cx_with_chat_api(value: &str) -> ProviderCx {
        ProviderCx {
            settings: serde_json::from_value(json!({ "chat_api": value })).unwrap(),
            ..Default::default()
        }
    }

    #[test]
    fn openai_defaults_to_responses_others_to_completions() {
        // OpenAI, Meta, xAI, and Perplexity (Agent API) document the Responses API as their primary
        // chat surface — brand default.
        for kind in [
            "openai",
            "meta",
            "meta-ai",
            "muse",
            "xai",
            "grok",
            "perplexity",
        ] {
            assert_eq!(
                Brand::for_kind(kind).unwrap().chat_api,
                ChatApi::Responses,
                "{kind} must default to the Responses API"
            );
        }
        // Every other OpenAI-wire brand — and Azure — defaults to chat completions. OpenRouter and
        // Groq because their Responses endpoints are beta; Azure because its v1 Responses surface is
        // region/feature-gated. All stay opt-in (`chat_api = "responses"`).
        for kind in ["openrouter", "groq", "together", "deepseek", "azure"] {
            assert_eq!(
                Brand::for_kind(kind).unwrap().chat_api,
                ChatApi::Completions,
                "{kind} must default to chat completions"
            );
        }
        // OpenRouter's `/responses` endpoint speaks the OpenRouter flavor (open reasoning + signature
        // replay) and Groq's speaks the Groq flavor (open unsigned reasoning, no `include`); everyone
        // else's is stock OpenAI.
        assert_eq!(
            Brand::for_kind("openrouter").unwrap().responses_flavor,
            ResponsesFlavor::OpenRouter
        );
        assert_eq!(
            Brand::for_kind("groq").unwrap().responses_flavor,
            ResponsesFlavor::Groq
        );
        assert_eq!(
            Brand::for_kind("llmleaf").unwrap().responses_flavor,
            ResponsesFlavor::Llmleaf
        );
        for kind in ["openai", "meta", "xai", "together", "deepseek", "azure"] {
            assert_eq!(
                Brand::for_kind(kind).unwrap().responses_flavor,
                ResponsesFlavor::OpenAi,
                "{kind} must speak the stock OpenAI Responses flavor"
            );
        }
    }

    #[test]
    fn audio_input_is_enabled_only_for_known_or_opted_in_chat_wires() {
        let t = crate::transport::Transports::fake();
        let openai = OpenAiCompatProvider::for_kind("openai", &t).unwrap();
        let openrouter = OpenAiCompatProvider::for_kind("openrouter", &t).unwrap();
        let groq = OpenAiCompatProvider::for_kind("groq", &t).unwrap();
        assert!(openai.audio_input_enabled(&ProviderCx::default()));
        assert!(openrouter.audio_input_enabled(&ProviderCx::default()));
        assert!(!groq.audio_input_enabled(&ProviderCx::default()));

        let opted_in = ProviderCx {
            settings: serde_json::from_value(json!({ "audio_input": true })).unwrap(),
            ..Default::default()
        };
        assert!(groq.audio_input_enabled(&opted_in));
    }

    #[test]
    fn responses_url_standard_and_azure_v1() {
        let t = crate::transport::Transports::fake();
        // Standard brands append `/responses` to the base — xAI's documented URL.
        let xai = OpenAiCompatProvider::for_kind("xai", &t).unwrap();
        assert_eq!(
            xai.responses_url(&ProviderCx::default()),
            "https://api.x.ai/v1/responses"
        );
        // Azure: resource-scoped on the v1 surface — NOT the deployment-scoped chat shape, and with NO
        // api-version by default (the v1 GA surface takes none).
        let az =
            OpenAiCompatProvider::for_kind("azure", &crate::transport::Transports::fake()).unwrap();
        let cx = ProviderCx {
            endpoint: Some("https://my-res.openai.azure.com".into()),
            ..Default::default()
        };
        assert_eq!(
            az.responses_url(&cx),
            "https://my-res.openai.azure.com/openai/v1/responses"
        );
        // The classic data-plane `api_version` (chat's deployment surface) must NOT leak onto the v1
        // URL; the dedicated `responses_api_version` pins one when an operator needs preview features.
        let cx = ProviderCx {
            endpoint: Some("https://my-res.openai.azure.com".into()),
            settings: serde_json::from_value(json!({
                "api_version": "2024-10-21",
                "responses_api_version": "preview"
            }))
            .unwrap(),
            ..Default::default()
        };
        assert_eq!(
            az.responses_url(&cx),
            "https://my-res.openai.azure.com/openai/v1/responses?api-version=preview"
        );
    }

    #[test]
    fn effective_chat_api_honors_brand_default_and_settings_override() {
        let t = crate::transport::Transports::fake();
        let openai = OpenAiCompatProvider::for_kind("openai", &t).unwrap();
        let groq = OpenAiCompatProvider::for_kind("groq", &t).unwrap();
        let default_cx = ProviderCx::default();

        // Brand default with no setting.
        assert_eq!(
            openai.effective_chat_api(&default_cx, &chat_req("gpt-5")),
            ChatApi::Responses
        );
        assert_eq!(
            groq.effective_chat_api(&default_cx, &chat_req("llama")),
            ChatApi::Completions
        );

        // Settings override both directions: pin OpenAI back to completions; opt groq into responses.
        assert_eq!(
            openai.effective_chat_api(&cx_with_chat_api("chat_completions"), &chat_req("gpt-5")),
            ChatApi::Completions
        );
        assert_eq!(
            openai.effective_chat_api(&cx_with_chat_api("completions"), &chat_req("gpt-5")),
            ChatApi::Completions
        );
        assert_eq!(
            groq.effective_chat_api(&cx_with_chat_api("responses"), &chat_req("llama")),
            ChatApi::Responses
        );

        // An unrecognized setting is ignored — the brand default stands (no silent wire change).
        assert_eq!(
            openai.effective_chat_api(&cx_with_chat_api("nonsense"), &chat_req("gpt-5")),
            ChatApi::Responses
        );
    }

    #[test]
    fn compaction_catalog_requires_documented_model_and_native_provider() {
        let openai = OpenAiCompatProvider::for_kind("openai", &Transports::fake()).unwrap();
        let mut models = vec![ModelInfo::new("gpt-5.3-codex"), ModelInfo::new("gpt-5")];
        openai.mark_compaction_support(&ProviderCx::default(), &mut models);
        assert_eq!(models[0].supports_compaction, Some(true));
        assert_eq!(models[1].supports_compaction, Some(false));
        let mut req = chat_req("gpt-5.3-codex");
        req.extra.insert(
            "context_management".into(),
            json!([{"type":"compaction","compact_threshold":1000}]),
        );
        assert_eq!(
            openai.effective_chat_api(&cx_with_chat_api("chat_completions"), &req),
            ChatApi::Responses
        );
        assert_eq!(models[0].supports_compaction, Some(true));

        let xai = OpenAiCompatProvider::for_kind("xai", &Transports::fake()).unwrap();
        xai.mark_compaction_support(&ProviderCx::default(), &mut models);
        assert_eq!(models[0].supports_compaction, Some(false));
    }

    #[test]
    fn compaction_setting_overrides_documented_support_only_when_boolean() {
        let transports = Transports::fake();
        let openai = OpenAiCompatProvider::for_kind("openai", &transports).unwrap();
        let compatible = OpenAiCompatProvider::for_kind("openrouter", &transports).unwrap();
        let mut cx = ProviderCx::default();
        assert_eq!(openai.supports_compaction("gpt-5.3-codex", &cx), Some(true));
        assert_eq!(compatible.supports_compaction("other", &cx), Some(false));

        cx.settings
            .insert("supports_compaction".into(), json!(true));
        assert_eq!(compatible.supports_compaction("other", &cx), Some(true));
        cx.settings
            .insert("supports_compaction".into(), json!(false));
        assert_eq!(
            openai.supports_compaction("gpt-5.3-codex", &cx),
            Some(false)
        );
        cx.settings
            .insert("supports_compaction".into(), json!("true"));
        assert_eq!(openai.supports_compaction("gpt-5.3-codex", &cx), Some(true));
        assert_eq!(compatible.supports_compaction("other", &cx), Some(false));
    }

    #[tokio::test]
    async fn compaction_setting_reaches_live_compatible_model_catalog() {
        let http = crate::fake::FakeHttpTransport::new(|req| {
            assert!(req.url.starts_with("https://custom.example/v1/models"));
            Ok(crate::fake::FakeResponse::ok_json(&json!({"data": [
                {"id":"custom/chat","type":"chat"},
                {"id":"custom/embed","type":"embedding"},
                {"id":"custom/id-only"}
            ]})))
        });
        let transports = Transports {
            http: Arc::new(http),
            realtime: Arc::new(crate::fake::FakeRealtimeTransport::scripted(Vec::new())),
        };
        let provider = OpenAiCompatProvider::for_kind("openrouter", &transports).unwrap();
        let mut cx = ProviderCx {
            endpoint: Some("https://custom.example/v1".into()),
            ..ProviderCx::default()
        };
        cx.settings
            .insert("supports_compaction".into(), json!(true));
        let models = provider.models(&cx).await.unwrap();
        assert_eq!(models.len(), 3);
        assert_eq!(models[0].supports_compaction, Some(true));
        assert_eq!(models[1].supports_compaction, Some(false));
        assert_eq!(models[2].supports_compaction, Some(true));
    }

    #[test]
    fn effective_chat_api_downgrades_per_request_for_chat_only_fields() {
        let t = crate::transport::Transports::fake();
        let openai = OpenAiCompatProvider::for_kind("openai", &t).unwrap();
        let cx = ProviderCx::default();

        // A canonical `stop` has no Responses representation → serve this request over chat completions.
        let mut req = chat_req("gpt-5");
        req.stop = vec!["\n".into()];
        assert_eq!(openai.effective_chat_api(&cx, &req), ChatApi::Completions);

        // Stateful continuation must not be sent to Chat Completions, even when an operator pinned it.
        let mut req = chat_req("gpt-5");
        req.previous_response = Some("resp_previous".into());
        assert_eq!(
            openai.effective_chat_api(&cx_with_chat_api("chat_completions"), &req),
            ChatApi::Responses
        );

        // A chat-only `extra` field (`response_format`) forces the same downgrade.
        let mut req = chat_req("gpt-5");
        req.extra
            .insert("response_format".into(), json!({ "type": "json_object" }));
        assert_eq!(openai.effective_chat_api(&cx, &req), ChatApi::Completions);

        // An operator opting groq into responses still downgrades a chat-only request.
        let groq = OpenAiCompatProvider::for_kind("groq", &t).unwrap();
        let mut req = chat_req("llama");
        req.stop = vec!["\n".into()];
        assert_eq!(
            groq.effective_chat_api(&cx_with_chat_api("responses"), &req),
            ChatApi::Completions
        );

        let mut audio_req = chat_req("gpt-audio");
        audio_req.messages[0]
            .content
            .push(llmleaf_model::ContentPart::InputAudio {
                data: "UklGRg==".into(),
                format: "wav".into(),
            });

        // The audio-specific API wins without changing the provider's ordinary chat API.
        let audio_responses = ProviderCx {
            settings: serde_json::from_value(json!({
                "chat_api": "responses",
                "chat_with_audio_input_api": "responses"
            }))
            .unwrap(),
            ..Default::default()
        };
        assert_eq!(
            openai.effective_chat_api(&audio_responses, &audio_req),
            ChatApi::Responses
        );

        let audio_completions = ProviderCx {
            settings: serde_json::from_value(json!({
                "chat_api": "responses",
                "chat_with_audio_input_api": "chat_completions"
            }))
            .unwrap(),
            ..Default::default()
        };
        assert_eq!(
            openai.effective_chat_api(&audio_completions, &audio_req),
            ChatApi::Completions
        );
    }

    #[tokio::test]
    async fn audio_specific_responses_setting_rejects_instead_of_dropping_audio() {
        let t = crate::transport::Transports::fake();
        let openai = OpenAiCompatProvider::for_kind("openai", &t).unwrap();
        let mut req = chat_req("gpt-audio");
        req.messages[0]
            .content
            .push(llmleaf_model::ContentPart::InputAudio {
                data: "UklGRg==".into(),
                format: "wav".into(),
            });
        let cx = ProviderCx {
            settings: serde_json::from_value(json!({
                "chat_api": "responses",
                "chat_with_audio_input_api": "responses"
            }))
            .unwrap(),
            ..Default::default()
        };
        assert!(matches!(
            openai.chat(req, &cx).await,
            Err(ModelError::Unsupported(message))
                if message.contains("chat_with_audio_input_api")
        ));
    }

    fn reasoning_tool_turn(thinking: Option<Thinking>) -> ChatRequest {
        use llmleaf_model::{ContentPart, Message, Role, ToolCall};
        let assistant = Message {
            role: Role::Assistant,
            content: vec![
                ContentPart::Thinking {
                    thinking: "check the ".into(),
                    signature: None,
                },
                ContentPart::Thinking {
                    thinking: "weather".into(),
                    signature: None,
                },
                ContentPart::Text {
                    text: "Looking it up.".into(),
                },
            ],
            tool_calls: vec![ToolCall {
                id: "call_1".into(),
                name: "weather".into(),
                arguments: "{}".into(),
            }],
            tool_call_id: None,
            name: None,
        };
        let tool_only = Message {
            role: Role::Assistant,
            content: vec![ContentPart::Thinking {
                thinking: "again".into(),
                signature: None,
            }],
            tool_calls: vec![ToolCall {
                id: "call_2".into(),
                name: "weather".into(),
                arguments: "{}".into(),
            }],
            tool_call_id: None,
            name: None,
        };
        let mut result = Message::text(Role::Tool, "sunny");
        result.tool_call_id = Some("call_1".into());
        ChatRequest {
            model: "m".into(),
            messages: vec![
                Message::text(Role::User, "weather?"),
                assistant,
                result,
                tool_only,
                Message::text(Role::Assistant, "plain"),
            ],
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: vec![],
            stream: false,
            tools: vec![],
            tool_choice: None,
            thinking,
            previous_response: None,
            extra: Default::default(),
        }
    }

    #[test]
    fn thinking_vendors_get_reasoning_content_back_on_assistant_turns() {
        // DeepSeek/Kimi answer 400 on a tool-loop turn whose assistant message lacks the
        // `reasoning_content` they returned; Z.AI's Preserved Thinking replays it the same way. The
        // brand row picks the policy; the shared wire mapping applies it.
        let req = reasoning_tool_turn(None);
        for kind in ["deepseek", "moonshot", "kimi-coding", "zai", "zai-coding"] {
            let p = OpenAiCompatProvider::for_kind(kind, &crate::transport::Transports::fake())
                .unwrap();
            let body = p.chat_body(&req, true);
            let msgs = body["messages"].as_array().unwrap();
            assert_eq!(msgs[1]["reasoning_content"], "check the weather", "{kind}");
            // The remaining single text part is the plain string the vendor itself returns.
            assert_eq!(msgs[1]["content"], "Looking it up.", "{kind}");
            assert_eq!(msgs[1]["tool_calls"][0]["id"], "call_1", "{kind}");
            // A reasoning-only tool-call turn carries null content, not an empty parts array.
            assert_eq!(msgs[3]["reasoning_content"], "again", "{kind}");
            assert!(msgs[3]["content"].is_null(), "{kind}");
            // Turns without thinking are untouched.
            assert!(msgs[0].get("reasoning_content").is_none(), "{kind}");
            assert!(msgs[2].get("reasoning_content").is_none(), "{kind}");
            assert_eq!(
                msgs[4],
                json!({ "role": "assistant", "content": "plain" }),
                "{kind}"
            );
        }
        // OpenRouter replays its structured `reasoning_details` instead.
        let p = OpenAiCompatProvider::for_kind("openrouter", &crate::transport::Transports::fake())
            .unwrap();
        let body = p.chat_body(&req, false);
        assert_eq!(body["messages"][1]["reasoning"], "check the weather");
        assert_eq!(
            body["messages"][1]["reasoning_details"][0]["type"],
            "reasoning.text"
        );
        assert!(body["messages"][1].get("reasoning_content").is_none());
        // Everyone else keeps the shared mapping, which has no field for open reasoning.
        for kind in ["openai", "groq", "mistral", "together", "cerebras"] {
            let p = OpenAiCompatProvider::for_kind(kind, &crate::transport::Transports::fake())
                .unwrap();
            let body = p.chat_body(&req, false);
            assert_eq!(
                body,
                crate::openai_wire::request_to_openai(&req, p.brand.max_tokens_field, false),
                "{kind}"
            );
            assert!(
                body["messages"][1].get("reasoning_content").is_none(),
                "{kind}"
            );
        }
    }

    #[test]
    fn batch_lines_replay_reasoning_content_too() {
        let item = BatchItem {
            custom_id: "x".into(),
            request: reasoning_tool_turn(None),
        };
        let line =
            OpenAiCompatProvider::for_kind("moonshot", &crate::transport::Transports::fake())
                .unwrap()
                .batch_line(&item, &ProviderCx::default());
        assert_eq!(
            line["body"]["messages"][1]["reasoning_content"],
            "check the weather"
        );
    }

    #[test]
    fn vendor_effort_ladders_send_only_documented_values() {
        let effort = |kind: &str, t: Thinking| {
            let p = OpenAiCompatProvider::for_kind(kind, &crate::transport::Transports::fake())
                .unwrap();
            p.chat_body(&reasoning_tool_turn(Some(t)), false)["reasoning_effort"].clone()
        };
        // DeepSeek: none | low | high | max.
        assert_eq!(effort("deepseek", Thinking::Low), "low");
        assert_eq!(effort("deepseek", Thinking::Med), "high");
        assert_eq!(effort("deepseek", Thinking::Highx), "high");
        assert_eq!(effort("deepseek", Thinking::Max), "max");
        // Z.AI GLM-5.3/5.4: low | high | max.
        for kind in ["zai", "zai-coding"] {
            assert_eq!(effort(kind, Thinking::Low), "low");
            assert_eq!(effort(kind, Thinking::Med), "high");
            assert_eq!(effort(kind, Thinking::High), "high");
            assert_eq!(effort(kind, Thinking::Highx), "max");
            assert_eq!(effort(kind, Thinking::Max), "max");
        }
        // The shared OpenAI vocabulary is unchanged elsewhere.
        assert_eq!(effort("groq", Thinking::Med), "medium");
        assert_eq!(effort("mistral", Thinking::Max), "high");
        // No canonical thinking → no ladder output (a consumer's own `reasoning_effort` in `extra` is
        // left exactly as sent).
        let mut req = reasoning_tool_turn(None);
        req.extra.insert("reasoning_effort".into(), json!("none"));
        let p = OpenAiCompatProvider::for_kind("deepseek", &crate::transport::Transports::fake())
            .unwrap();
        assert_eq!(p.chat_body(&req, false)["reasoning_effort"], "none");
    }

    #[tokio::test]
    async fn collected_200_error_body_surfaces_as_upstream_error() {
        use crate::fake::{FakeHttpTransport, FakeRealtimeTransport, FakeResponse};
        let http = FakeHttpTransport::new(|_| {
            Ok(FakeResponse::ok_json(&json!({
                "error": { "code": 429, "message": "Provider returned error" }
            })))
        });
        let transports = crate::transport::Transports {
            http: Arc::new(http),
            realtime: Arc::new(FakeRealtimeTransport::scripted(Vec::new())),
        };
        let p = OpenAiCompatProvider::for_kind("openrouter", &transports).unwrap();
        let cx = ProviderCx {
            settings: serde_json::from_value(json!({ "upstream_streaming": "never" })).unwrap(),
            ..Default::default()
        };
        let err = match p.chat(reasoning_tool_turn(None), &cx).await {
            Err(e) => e,
            Ok(_) => panic!("a 200 {{error}} body must not become an empty response"),
        };
        assert!(
            matches!(err, ModelError::Upstream { status: 429, .. }),
            "{err:?}"
        );
        // A normal body, and MiniMax's envelope, keep their existing classification.
        assert!(p
            .envelope_error(&json!({ "choices": [], "error": null }))
            .is_none());
        let mm = OpenAiCompatProvider::for_kind("minimax", &crate::transport::Transports::fake())
            .unwrap();
        assert!(matches!(
            mm.envelope_error(&json!({ "base_resp": { "status_code": 1004, "status_msg": "x" } })),
            Some(ModelError::Upstream { status: 401, .. })
        ));
    }

    /// A provider over a fake upstream that records every URL it is sent and answers `body`.
    fn recording(body: Value) -> (OpenAiCompatProvider, Arc<std::sync::Mutex<Vec<String>>>) {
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
        (
            OpenAiCompatProvider::for_kind("openai", &transports).unwrap(),
            seen,
        )
    }

    #[test]
    fn azure_deployment_stays_one_path_segment() {
        let p =
            OpenAiCompatProvider::for_kind("azure-openai", &crate::transport::Transports::fake())
                .unwrap();
        let cx = ProviderCx {
            endpoint: Some("https://my-res.openai.azure.com".into()),
            ..Default::default()
        };
        assert_eq!(
            p.build_url(&cx, "gpt-4o-deploy").unwrap(),
            "https://my-res.openai.azure.com/openai/deployments/gpt-4o-deploy/chat/completions?api-version=2024-10-21"
        );
        assert_eq!(
            p.url_for(&cx, "other/../../files?x#", "embeddings").unwrap(),
            "https://my-res.openai.azure.com/openai/deployments/other%2F..%2F..%2Ffiles%3Fx%23/embeddings?api-version=2024-10-21"
        );
        for bad in ["..", ".", "", "d\x1f"] {
            assert!(matches!(
                p.build_url(&cx, bad),
                Err(ModelError::InvalidRequest(_))
            ));
        }
        // Standard brands carry the model in the body, never the path.
        let groq =
            OpenAiCompatProvider::for_kind("groq", &crate::transport::Transports::fake()).unwrap();
        assert_eq!(
            groq.build_url(&ProviderCx::default(), "a/../b").unwrap(),
            "https://api.groq.com/openai/v1/chat/completions"
        );
    }

    #[tokio::test]
    async fn forged_batch_id_cannot_leave_the_batches_collection() {
        let (p, seen) = recording(json!({
            "id": "batch_abc",
            "status": "completed",
            "output_file_id": "file-out"
        }));
        let cx = ProviderCx::default();
        p.batch_retrieve("batch_abc", &cx).await.unwrap();
        // The reported attack, minus the control byte the core's id decoding would carry.
        p.batch_retrieve("../organization/admin_api_keys?limit=100#", &cx)
            .await
            .unwrap();
        p.batch_cancel("batch_abc", &cx).await.unwrap();
        assert_eq!(
            *seen.lock().unwrap(),
            [
                "https://api.openai.com/v1/batches/batch_abc",
                "https://api.openai.com/v1/batches/..%2Forganization%2Fadmin_api_keys%3Flimit%3D100%23",
                "https://api.openai.com/v1/batches/batch_abc/cancel",
            ]
        );
        for bad in [
            "..",
            ".",
            "",
            "oai\x1f../organization/admin_api_keys?limit=100#",
        ] {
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

    #[tokio::test]
    async fn upstream_file_ids_are_one_path_segment_too() {
        let (p, _) = recording(json!({
            "id": "batch_abc",
            "status": "completed",
            "output_file_id": ".."
        }));
        assert!(matches!(
            p.batch_results("batch_abc", &ProviderCx::default()).await,
            Err(ModelError::InvalidRequest(_))
        ));
    }
}
