//! The extension boundary (SOUL.md principle 2: "The core knows no provider").
//!
//! The core depends only on this crate's [`Provider`] trait and [`ProviderRegistry`]. It never
//! names a concrete provider. First-party providers are compiled-in implementations of [`Provider`]
//! (zero overhead); third-party providers are WASM plugins that present the same trait across the
//! sandbox boundary. Both register into a [`ProviderRegistry`] that the binary hands to the core.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use llmleaf_model::{
    AudioStream, BatchHandle, BatchResultStream, BatchSpec, ChatRequest, DecisionsRequest,
    DecisionsResponse, EmbeddingRequest, EmbeddingResponse, ModelError, ModelInfo, RerankRequest,
    RerankResponse, ResponseStream, SpeechRequest, TranscriptionRequest, TranscriptionResponse,
    VoiceInfo,
};
use serde_json::{Map, Value};
use tokio::sync::mpsc;

/// A provider: something that can serve a canonical request for one of llmleaf's modalities. The chat
/// modality is mandatory; embeddings, speech synthesis, and transcription are opt-in — a provider
/// overrides only the methods it actually supports (SOUL "implement this in providers supporting
/// this"). The defaults return [`ModelError::Unsupported`], which routing falls past *without*
/// penalizing health (it is not a failure — the provider simply lacks the modality).
///
/// Implementations live entirely outside the core.
#[async_trait]
pub trait Provider: Send + Sync {
    /// Stable identifier used by routing and config to refer to this provider instance.
    fn name(&self) -> &str;

    /// Serve a chat request. The returned stream is the canonical internal representation; how the
    /// provider talks to its upstream (streaming or not) is its own business (principle 4 holds at
    /// the core boundary regardless).
    async fn chat(&self, req: ChatRequest, cx: &ProviderCx) -> Result<ResponseStream, ModelError>;

    /// Embed one or more inputs. Opt-in: the default declares the modality unsupported.
    async fn embed(
        &self,
        _req: EmbeddingRequest,
        _cx: &ProviderCx,
    ) -> Result<EmbeddingResponse, ModelError> {
        Err(unsupported(self.name(), "embeddings"))
    }

    /// Rank a query's candidate documents by relevance. Opt-in: the default declares the modality
    /// unsupported, which routing falls past *without* penalizing health (the provider is not
    /// degraded — it simply lacks the modality).
    async fn rerank(
        &self,
        _req: RerankRequest,
        _cx: &ProviderCx,
    ) -> Result<RerankResponse, ModelError> {
        Err(unsupported(self.name(), "rerank"))
    }

    /// Evaluate typed decisions questions against a state. Opt-in like other batch modalities.
    async fn decisions(
        &self,
        _req: DecisionsRequest,
        _cx: &ProviderCx,
    ) -> Result<DecisionsResponse, ModelError> {
        Err(unsupported(self.name(), "decisions"))
    }

    /// Synthesize speech (text-to-speech). Opt-in: the default declares the modality unsupported.
    async fn speech(
        &self,
        _req: SpeechRequest,
        _cx: &ProviderCx,
    ) -> Result<AudioStream, ModelError> {
        Err(unsupported(self.name(), "speech synthesis"))
    }

    /// List the voices a speech `model` can synthesize with — what a consumer would put in
    /// [`SpeechRequest::voice`]. Opt-in: the default declares the modality unsupported, which routing
    /// falls past without penalizing health (same fall-through as the other optional modalities). A
    /// static-catalog provider returns a compiled-in list (e.g. OpenAI's documented voices); a provider
    /// whose upstream exposes a live voices API fetches it here. `model` is the upstream model id routing
    /// resolved, so a provider may scope the catalog per model.
    async fn voices(&self, _model: &str, _cx: &ProviderCx) -> Result<Vec<VoiceInfo>, ModelError> {
        Err(unsupported(self.name(), "voice listing"))
    }

    /// Enumerate the models this provider serves — its upstream catalog, for the model-listing surface
    /// (`GET /v1/models`). Opt-in: the default declares it unsupported, which the listing falls past
    /// *without* penalizing health (a provider that cannot enumerate its catalog is not degraded — the
    /// listing simply shows its namespace as non-enumerable). A provider may fetch a live list-models
    /// API or return an exact documented static catalog when no usable listing endpoint exists. It
    /// returns each model with whatever metadata the source reports; missing fields stay `None` (NEVER
    /// guessed — gaps are enhanced downstream from the bundled dataset). Unlike [`Self::voices`] this
    /// takes no model: it lists the whole catalog, so the listing surface can pass an upstream
    /// provider's models through by prefix.
    async fn models(&self, _cx: &ProviderCx) -> Result<Vec<ModelInfo>, ModelError> {
        Err(unsupported(self.name(), "model listing"))
    }

    /// Whether this provider can compact context through its model API. `None` means the provider
    /// cannot establish the capability for this model; the caller may retain other catalog evidence.
    /// Providers with documented support or an operator setting can answer without fetching `/models`.
    fn supports_compaction(&self, _model: &str, _cx: &ProviderCx) -> Option<bool> {
        None
    }

    /// Transcribe audio (speech-to-text). Opt-in: the default declares the modality unsupported.
    async fn transcribe(
        &self,
        _req: TranscriptionRequest,
        _cx: &ProviderCx,
    ) -> Result<TranscriptionResponse, ModelError> {
        Err(unsupported(self.name(), "transcription"))
    }

    /// Submit an asynchronous batch job to this provider's native batch API. Opt-in: the default
    /// declares the modality unsupported, which routing falls past *without* penalizing health (the
    /// same fall-through as the other optional modalities — the provider is not degraded, it simply
    /// offers no batch endpoint). The returned [`BatchHandle::id`] is the provider's *upstream* batch
    /// id; the core wraps it into an opaque, provider-encoding token before it reaches a consumer.
    async fn batch_create(
        &self,
        _req: BatchSpec,
        _cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        Err(unsupported(self.name(), "batch"))
    }

    /// Fetch the current status of a previously submitted batch. `upstream_id` is the provider's own
    /// batch id (the core has already decoded it from the opaque token). Opt-in like [`Self::batch_create`].
    async fn batch_retrieve(
        &self,
        _upstream_id: &str,
        _cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        Err(unsupported(self.name(), "batch"))
    }

    /// Stream the results of a completed batch, one [`llmleaf_model::BatchResult`] per request, parsed
    /// incrementally from the provider's result file (principle 4 — never buffered whole). `upstream_id`
    /// is the provider's own batch id. Opt-in like [`Self::batch_create`].
    async fn batch_results(
        &self,
        _upstream_id: &str,
        _cx: &ProviderCx,
    ) -> Result<BatchResultStream, ModelError> {
        Err(unsupported(self.name(), "batch"))
    }

    /// Request cancellation of an in-flight batch. `upstream_id` is the provider's own batch id.
    /// Returns the updated handle. Opt-in like [`Self::batch_create`].
    async fn batch_cancel(
        &self,
        _upstream_id: &str,
        _cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        Err(unsupported(self.name(), "batch"))
    }

    /// Whether this provider can serve a *native* realtime session ([`Self::realtime`]). The core uses
    /// this as a cheap pre-check to pick the native path over its own protocol bridge, without opening a
    /// peer first. Default `false`; a provider that overrides `realtime` overrides this too.
    fn supports_realtime(&self) -> bool {
        false
    }

    /// Proxy a *native* realtime session (e.g. OpenAI's Realtime WebSocket) to this provider's
    /// upstream. Opt-in: the default declares it unsupported, so the core falls through to its own
    /// protocol bridge for providers without a native realtime transport — the same `Unsupported`
    /// fall-through that routing already uses for the other optional modalities (it is not a failure
    /// and never penalizes health). The provider owns the upstream connection and pumps [`RealtimePeer`]
    /// frames **verbatim** in both directions (principle 7: transparent — the core never inspects a
    /// native provider's frames, it only transports them) until either side closes, then returns.
    async fn realtime(
        &self,
        _params: RealtimeParams,
        _peer: RealtimePeer,
        _cx: &ProviderCx,
    ) -> Result<(), ModelError> {
        Err(unsupported(self.name(), "realtime"))
    }

    /// Whether this provider's upstream accepts OAuth 2 access tokens, and the defaults it brings for
    /// the token request (token endpoint, scope, client authentication). `None` (the default) means
    /// the upstream only takes static keys, so a `[providers.oauth]` block on this kind is refused at
    /// startup. Providers that return `Some` must send [`ProviderCx::credential`] as
    /// `Authorization: Bearer` whenever [`ProviderCx::uses_oauth`] is true. `cx` lets a default
    /// depend on the instance (a tenant id in settings, a workspace host in the endpoint).
    fn oauth_defaults(&self, _cx: &ProviderCx) -> Option<OAuthDefaults> {
        None
    }

    /// A cheap liveness signal. Default: assume up. The core uses this only as one input to its own
    /// node-local health decisions (principle 9) — it is never authoritative across nodes.
    async fn health(&self) -> Health {
        Health::Up
    }
}

/// One frame on a realtime WebSocket. Kept opaque on purpose: the native realtime path proxies frames
/// straight through (principle 7), so the boundary type between the core and a native provider carries
/// no dialect — text frames hold the realtime JSON events, binary frames hold things like raw audio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RealtimeWire {
    /// A text frame (realtime JSON events are text frames).
    Text(String),
    /// A binary frame (e.g. raw audio on the native path).
    Binary(Bytes),
    /// The peer closed the connection.
    Close,
}

/// Parameters for opening a realtime session, derived from the consumer handshake by the core. `model`
/// is the upstream model id routing already resolved from the consumer's logical model.
#[derive(Debug, Clone, Default)]
pub struct RealtimeParams {
    pub model: String,
}

/// A bidirectional, dialect-opaque frame channel between the core's consumer socket and a provider's
/// upstream. The core builds the channel pair and hands one [`RealtimePeer`] to the provider; the
/// provider reads consumer frames from `inbound` and writes upstream frames to `outbound`, pumping in
/// both directions until either side closes. Using plain `mpsc` keeps `llmleaf-provider` free of an
/// async-trait duplex and of any runtime.
pub struct RealtimePeer {
    /// Frames arriving from the consumer (consumer → provider).
    pub inbound: mpsc::Receiver<RealtimeWire>,
    /// Frames to deliver to the consumer (provider → consumer).
    pub outbound: mpsc::Sender<RealtimeWire>,
}

/// Build the canonical "this provider lacks that modality" error, phrased consistently everywhere.
fn unsupported(provider: &str, capability: &str) -> ModelError {
    ModelError::Unsupported(format!(
        "provider '{provider}' does not support {capability}"
    ))
}

/// Refuse a chat request that continues a stored response ([`ChatRequest::previous_response`]) on a
/// provider that cannot carry it upstream. Answering without the stored context would silently lose
/// the conversation (principle 7), so the request is declared [`ModelError::Unsupported`]: routing
/// falls past this provider without a health penalty. Every provider that cannot honor the field
/// calls this before building a request body.
pub fn refuse_previous_response(provider: &str, req: &ChatRequest) -> Result<(), ModelError> {
    match req.previous_response {
        Some(_) => Err(unsupported(provider, "continuing a stored response")),
        None => Ok(()),
    }
}

/// Per-call context handed to a provider. Carries resolved credentials and instance settings drawn
/// from config — the provider never reads global config or the core's state itself.
#[derive(Debug, Clone, Default)]
pub struct ProviderCx {
    /// The request id, for correlation in logs/events.
    pub request_id: String,
    /// Resolved secret (e.g. a provider API key), already dereferenced from any env indirection.
    pub credential: Option<String>,
    /// Base endpoint / URL override for this provider instance.
    pub endpoint: Option<String>,
    /// Free-form provider-specific settings from config (org id, api version, etc.).
    pub settings: Map<String, Value>,
    /// Upstream OAuth 2 client settings for this instance (`[providers.oauth]`), already resolved from
    /// any `env:` indirection. `Some` means the instance authenticates upstream with short-lived OAuth 2
    /// access tokens instead of a static key: the OAuth wrapper in the providers crate mints and caches
    /// the token and hands the inner provider a context whose [`Self::credential`] is that access token.
    /// The inner provider then presents it as `Authorization: Bearer`, even when its static key rides a
    /// bespoke header. See [`Self::uses_oauth`].
    pub oauth: Option<Arc<OAuthClientConfig>>,
    /// The consumer key the request runs for (its display id), set only for instances whose upstream
    /// identity is minted per key ([`SelfIssued`]): the OAuth wrapper names it as the token's subject
    /// and caches one upstream token per key. `None` everywhere else, so other providers never pay
    /// for the copy.
    pub principal: Option<String>,
}

impl ProviderCx {
    pub fn setting_str(&self, key: &str) -> Option<&str> {
        self.settings.get(key).and_then(Value::as_str)
    }

    /// Whether [`Self::credential`] is an OAuth 2 access token (send it as `Authorization: Bearer`)
    /// rather than the provider's static API key.
    pub fn uses_oauth(&self) -> bool {
        self.oauth.is_some()
    }

    /// Decide whether one chat call should use the provider's incremental upstream transport.
    ///
    /// `settings.upstream_streaming` is a per-provider-instance policy:
    /// - `always` (default): stream upstream even for a consumer that wants a collected response;
    /// - `when_requested`: stream upstream only when the consumer requested streaming;
    /// - `never`: use the provider's collected upstream endpoint for every request.
    ///
    /// `supported` is the implementation/brand capability floor: configuration can decline a
    /// capability, never invent one. An absent or unrecognised setting keeps the safe historical
    /// default (`always`) so a typo cannot silently disable thinking or reduce an upstream output cap.
    pub fn use_upstream_streaming(&self, requested: bool, supported: bool) -> bool {
        if !supported {
            return false;
        }
        match self.setting_str("upstream_streaming") {
            Some("never") => false,
            Some("when_requested") => requested,
            Some("always") | None | Some(_) => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cx(policy: Option<&str>) -> ProviderCx {
        let mut cx = ProviderCx::default();
        if let Some(policy) = policy {
            cx.settings
                .insert("upstream_streaming".into(), json!(policy));
        }
        cx
    }

    #[test]
    fn upstream_streaming_defaults_to_always_when_supported() {
        assert!(cx(None).use_upstream_streaming(false, true));
        assert!(cx(Some("always")).use_upstream_streaming(false, true));
        assert!(!cx(None).use_upstream_streaming(true, false));
    }

    #[test]
    fn upstream_streaming_can_follow_the_consumer_or_be_disabled() {
        let conditional = cx(Some("when_requested"));
        assert!(!conditional.use_upstream_streaming(false, true));
        assert!(conditional.use_upstream_streaming(true, true));
        assert!(!cx(Some("never")).use_upstream_streaming(true, true));
    }

    #[test]
    fn invalid_upstream_streaming_policy_fails_safe_to_always() {
        assert!(cx(Some("sometimes")).use_upstream_streaming(false, true));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Health {
    Up,
    Degraded,
    Down,
}

/// Builds a provider instance from its `kind` string. The same `kind` → implementation mapping the
/// binary applies to the config base at startup, packaged as a handle so the pulled control plane can
/// instantiate providers at runtime (a pulled topology's providers behave exactly like file-configured
/// ones). Lives on the extension boundary like [`ProviderRegistry`]: the core only ever calls the
/// trait, it never names a kind itself (principle 2).
pub trait ProviderFactory: Send + Sync {
    /// Instantiate the implementation registered for `kind`, or `None` when the kind is unknown.
    fn build(&self, kind: &str) -> Option<Arc<dyn Provider>>;

    /// Instantiate `kind` wrapped so it authenticates upstream with OAuth 2 access tokens minted from
    /// the instance's [`ProviderCx::oauth`] settings. Used for instances whose config carries a
    /// `[providers.oauth]` block. `Err` names why it cannot: an unknown kind, or a kind whose upstream
    /// does not take OAuth 2 tokens. The default refuses, so a factory without OAuth support never
    /// silently sends a static key where the operator configured OAuth.
    fn build_oauth(&self, kind: &str) -> Result<Arc<dyn Provider>, String> {
        Err(format!(
            "provider kind '{kind}' cannot use upstream OAuth 2 with this provider factory"
        ))
    }
}

/// How the client authenticates itself to the token endpoint (RFC 6749 §2.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OAuthClientAuth {
    /// `Authorization: Basic base64(client_id:client_secret)` (`client_secret_basic`).
    Basic,
    /// `client_id` and `client_secret` as form fields in the request body (`client_secret_post`).
    Post,
}

/// The OAuth 2 grant used to obtain upstream access tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OAuthGrant {
    /// RFC 6749 §4.4: trade a client id + secret for a token (machine-to-machine).
    ClientCredentials,
    /// RFC 6749 §6: trade a long-lived refresh token for a fresh access token.
    RefreshToken,
    /// RFC 7523 §2.1: trade a JWT assertion for a token. The assertion is either signed here with a
    /// private key (the service-account flow) or an external identity token from
    /// [`OAuthClientConfig::subject_token`] / [`OAuthClientConfig::subject_token_file`] (workload
    /// identity federation, as Anthropic's token endpoint runs it).
    JwtBearer,
    /// RFC 8693: exchange an external identity token (a Kubernetes service-account token, a CI OIDC
    /// token, a cloud ID token) for an access token. Workload identity federation as OpenAI runs it.
    TokenExchange,
}

/// How the token request body is encoded. RFC 6749 says form; some federation endpoints take JSON.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OAuthRequestFormat {
    /// `application/x-www-form-urlencoded` (the RFC 6749 default).
    Form,
    /// `application/json`, every field a string.
    Json,
}

/// Resolved upstream OAuth 2 client settings for one provider instance: what `[providers.oauth]`
/// says, with every `env:` reference already read. Data only; the providers crate owns the token
/// request and the cache. Unset fields fall back to the provider's [`OAuthDefaults`] or, with a
/// `credentials_file`, to that file.
#[derive(Clone, PartialEq, Eq, Default)]
pub struct OAuthClientConfig {
    /// The grant. `None` only when `credentials_file` is set: the file's `type` picks it.
    pub grant: Option<OAuthGrant>,
    /// Token endpoint. `None` uses the provider default or the credentials file's `token_uri`.
    pub token_url: Option<String>,
    pub client_id: Option<String>,
    pub client_secret: Option<String>,
    pub refresh_token: Option<String>,
    /// `jwt_bearer`: the assertion's `iss` (a service account's email).
    pub issuer: Option<String>,
    /// `jwt_bearer`: the assertion's `sub` (domain-wide delegation); omitted when unset.
    pub subject: Option<String>,
    /// `jwt_bearer`: the PEM-encoded RSA private key that signs the assertion (RS256).
    pub private_key: Option<String>,
    /// `jwt_bearer`: the `kid` header of the assertion.
    pub key_id: Option<String>,
    /// An external identity token, used as the `jwt_bearer` assertion or the `token_exchange`
    /// subject token.
    pub subject_token: Option<String>,
    /// Path to a file holding the external identity token (a projected Kubernetes service-account
    /// token, a CI OIDC token). Re-read on every token request, since the platform rotates it.
    pub subject_token_file: Option<String>,
    /// `token_exchange`: the RFC 8693 `subject_token_type` URN. `None` means
    /// `urn:ietf:params:oauth:token-type:jwt`.
    pub subject_token_type: Option<String>,
    /// Extra token-request fields, sent as given (federation rule, organization, workspace ids).
    pub extra_params: Vec<(String, String)>,
    /// `None` uses the provider default, else [`OAuthRequestFormat::Form`].
    pub request_format: Option<OAuthRequestFormat>,
    /// Mint the subject token from llmleaf's own issuer (`[issuer]`) instead of reading one: llmleaf
    /// acts as the identity provider the upstream federates with. `None` ⇒ `subject_token` /
    /// `subject_token_file` (or no subject token at all).
    pub self_issued: Option<SelfIssued>,
    /// Path to a JSON credentials file (`service_account` or `authorized_user` key file format). Read
    /// on each token request, so a rotated key on disk takes effect at the next refresh.
    pub credentials_file: Option<String>,
    /// Space-separated scopes. `None` uses the provider default.
    pub scope: Option<String>,
    /// Extra `audience` token-request parameter (Auth0 and similar).
    pub audience: Option<String>,
    /// RFC 8707 `resource` token-request parameter.
    pub resource: Option<String>,
    /// `None` uses the provider default, else [`OAuthClientAuth::Basic`].
    pub client_auth: Option<OAuthClientAuth>,
    /// Refresh this many seconds before the token expires.
    pub refresh_skew_secs: u64,
}

// Never print secrets: the client secret, refresh token, and private key are redacted.
impl std::fmt::Debug for OAuthClientConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let redact = |o: &Option<String>| o.as_ref().map(|_| "****");
        f.debug_struct("OAuthClientConfig")
            .field("grant", &self.grant)
            .field("token_url", &self.token_url)
            .field("client_id", &self.client_id)
            .field("client_secret", &redact(&self.client_secret))
            .field("refresh_token", &redact(&self.refresh_token))
            .field("issuer", &self.issuer)
            .field("subject", &self.subject)
            .field("private_key", &redact(&self.private_key))
            .field("key_id", &self.key_id)
            .field("subject_token", &redact(&self.subject_token))
            .field("subject_token_file", &self.subject_token_file)
            .field("subject_token_type", &self.subject_token_type)
            .field(
                "extra_params",
                &self.extra_params.iter().map(|(k, _)| k).collect::<Vec<_>>(),
            )
            .field("request_format", &self.request_format)
            .field("self_issued", &self.self_issued)
            .field("credentials_file", &self.credentials_file)
            .field("scope", &self.scope)
            .field("audience", &self.audience)
            .field("resource", &self.resource)
            .field("client_auth", &self.client_auth)
            .field("refresh_skew_secs", &self.refresh_skew_secs)
            .finish()
    }
}

/// What a provider that accepts OAuth 2 tokens contributes to the token request when the operator
/// leaves a field unset. See [`Provider::oauth_defaults`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OAuthDefaults {
    /// The token endpoint, when the provider has a fixed or derivable one.
    pub token_url: Option<String>,
    /// The scope the upstream API wants.
    pub scope: Option<String>,
    /// How the provider's identity platform expects the client to authenticate.
    pub client_auth: Option<OAuthClientAuth>,
    /// How the provider's token endpoint wants the request body encoded.
    pub request_format: Option<OAuthRequestFormat>,
}

/// llmleaf's own token issuer (`[issuer]`), resolved: the signing material the providers crate
/// needs to mint the identity tokens it trades upstream when llmleaf is the identity provider an
/// upstream federates with (workload identity federation).
#[derive(Clone, PartialEq, Eq)]
pub struct IssuerKey {
    /// The `iss` claim: the issuer URL registered with the upstream.
    pub issuer: String,
    /// JWS algorithm of [`Self::private_key`]: `"RS256"` or `"ES256"`.
    pub algorithm: String,
    /// The `kid` header; the upstream picks the verification key from the issuer's JWKS by it.
    pub key_id: String,
    /// PEM-encoded private signing key.
    pub private_key: String,
    /// Lifetime of each minted identity token (`exp - iat`).
    pub token_lifetime_secs: u64,
}

impl std::fmt::Debug for IssuerKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IssuerKey")
            .field("issuer", &self.issuer)
            .field("algorithm", &self.algorithm)
            .field("key_id", &self.key_id)
            .field("private_key", &"<redacted>")
            .field("token_lifetime_secs", &self.token_lifetime_secs)
            .finish()
    }
}

/// One provider instance's self-issued subject: llmleaf signs an identity token with
/// [`IssuerKey`] whose `sub` is `llmleaf:key:<key id>` (or `llmleaf:provider:<instance>` for a
/// call with no consumer key), then trades it upstream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelfIssued {
    pub issuer: Arc<IssuerKey>,
    /// The provider instance's config name, carried as the `llmleaf_provider` claim.
    pub provider: String,
    /// The token's `aud` claim. `None` ⇒ omitted.
    pub audience: Option<String>,
    /// Per-key token-request fields (e.g. a federation rule or service account per team), first
    /// match wins, layered over [`OAuthClientConfig::extra_params`].
    pub key_params: Vec<OAuthKeyParams>,
}

/// Token-request fields for the consumer keys matching [`Self::keys`].
#[derive(Clone, PartialEq, Eq)]
pub struct OAuthKeyParams {
    /// Key display ids; a trailing `*` matches by prefix.
    pub keys: Vec<String>,
    pub extra_params: Vec<(String, String)>,
}

impl OAuthKeyParams {
    pub fn matches(&self, key: &str) -> bool {
        self.keys
            .iter()
            .any(|pattern| match pattern.strip_suffix('*') {
                Some(prefix) => key.starts_with(prefix),
                None => pattern == key,
            })
    }
}

impl std::fmt::Debug for OAuthKeyParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OAuthKeyParams")
            .field("keys", &self.keys)
            .field(
                "extra_params",
                &self.extra_params.iter().map(|(k, _)| k).collect::<Vec<_>>(),
            )
            .finish()
    }
}

/// The set of provider instances available to a node, keyed by their config name.
///
/// Built once by the binary from config + first-party/WASM factories, then shared read-only with
/// the core. Lookups on the hot path are a plain map get — no arithmetic, no I/O.
#[derive(Default, Clone)]
pub struct ProviderRegistry {
    providers: HashMap<String, Arc<dyn Provider>>,
}

impl ProviderRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a provider instance under `name` (its config name, which may differ from the
    /// implementation's own `name()` when an operator runs two instances of the same kind).
    pub fn register(&mut self, name: impl Into<String>, provider: Arc<dyn Provider>) {
        self.providers.insert(name.into(), provider);
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Provider>> {
        self.providers.get(name).cloned()
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.providers.keys().map(String::as_str)
    }
}
