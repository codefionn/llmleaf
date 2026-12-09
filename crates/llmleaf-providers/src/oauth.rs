//! Upstream OAuth 2: mint, cache, and refresh access tokens for providers whose upstream accepts them.
//!
//! A provider instance with a `[providers.oauth]` block is built wrapped in [`OAuthProvider`]. Before
//! each call the wrapper puts a current access token into the context's `credential`, and the inner
//! provider sends it as `Authorization: Bearer` (it sees [`ProviderCx::uses_oauth`]). The inner
//! provider supplies the defaults its identity platform needs through [`Provider::oauth_defaults`]
//! (Google's token endpoint, Azure's Cognitive Services scope, a Databricks workspace's `/oidc/v1/token`),
//! so the operator only names what is specific to their tenant.
//!
//! Supported grants:
//!   - `client_credentials` (RFC 6749 §4.4), with `client_secret_basic` or `client_secret_post`;
//!   - `refresh_token` (RFC 6749 §6), keeping a rotated refresh token the endpoint hands back;
//!   - `jwt_bearer` (RFC 7523 §2.1), either an RS256 assertion signed with a private key (the
//!     service-account flow) or an external identity token passed through as the assertion
//!     (Anthropic's workload identity federation). A Google-format JSON `credentials_file`
//!     (`service_account` or `authorized_user`) fills in the fields of the matching grant;
//!   - `token_exchange` (RFC 8693), trading an external identity token for an access token (OpenAI's
//!     workload identity federation).
//!
//! Workload identity federation reads the external token from `subject_token` or, re-read on each
//! request, `subject_token_file` (a projected Kubernetes service-account token, a CI OIDC token).
//! `extra_params` carries the federation ids, and a JSON request body is available for endpoints
//! that take one.
//!
//! ## The hot path
//!
//! The token is cached per instance. The warm path is a read lock, an `Instant` comparison, and a
//! clone of the context with the token in it. That clone (the settings map and the token string) is
//! the one allocation this adds per call, and only OAuth instances pay it: the [`Provider`] trait
//! lends `&ProviderCx`, so the token cannot be written into the caller's context in place. A
//! `credentials_file` is read with blocking `std::fs` on each token request; that happens once per
//! token lifetime (typically an hour), not per call, and the file is a few kilobytes. A refresh starts `refresh_skew_secs` before expiry and
//! is single-flight: the request that wins the refresh lock pays the token round-trip, and concurrent
//! requests keep using the still-valid token meanwhile. If a refresh fails while the old token is still
//! valid, the old token serves until it expires. A failed token request with no usable token is
//! [`ModelError::Unavailable`], so routing falls back to the next target and penalizes this one.
//!
//! An upstream `401` on a token older than [`MIN_TOKEN_AGE_BEFORE_INVALIDATE`] drops it, so a token
//! revoked before its `expires_in` is replaced on the next request. The age floor keeps an upstream that
//! rejects every token (a missing role assignment, say) from turning each request into a token request.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use base64::Engine as _;
use llmleaf_model::{
    AudioStream, BatchHandle, BatchResultStream, BatchSpec, ChatRequest, DecisionsRequest,
    DecisionsResponse, EmbeddingRequest, EmbeddingResponse, ModelError, ModelInfo, RerankRequest,
    RerankResponse, ResponseStream, SpeechRequest, TranscriptionRequest, TranscriptionResponse,
    VoiceInfo,
};
use llmleaf_provider::{
    Health, OAuthClientAuth, OAuthClientConfig, OAuthDefaults, OAuthGrant, OAuthRequestFormat,
    Provider, ProviderCx, RealtimeParams, RealtimePeer, SelfIssued,
};
use serde_json::{json, Value};

use crate::http::post_json;
use crate::transport::{HttpRequest, HttpTransport};

/// Lifetime assumed when a token response carries no `expires_in`.
const DEFAULT_TOKEN_LIFETIME_SECS: u64 = 3600;

/// Lifetime of a signed JWT-bearer assertion. Google caps it at one hour.
const ASSERTION_LIFETIME_SECS: u64 = 3600;

/// A token younger than this is not dropped on an upstream `401` (see the module docs).
pub const MIN_TOKEN_AGE_BEFORE_INVALIDATE: Duration = Duration::from_secs(60);

const JWT_BEARER_GRANT_TYPE: &str = "urn:ietf:params:oauth:grant-type:jwt-bearer";
const TOKEN_EXCHANGE_GRANT_TYPE: &str = "urn:ietf:params:oauth:grant-type:token-exchange";

/// Longest token-endpoint error body quoted in an error message.
const MAX_ERROR_EXCERPT: usize = 512;

/// A provider wrapped to authenticate upstream with OAuth 2 access tokens. See the module docs.
pub struct OAuthProvider {
    inner: Arc<dyn Provider>,
    http: Arc<dyn HttpTransport>,
    /// One token slot per upstream identity. Every call shares the `""` slot unless the instance
    /// mints its identity per consumer key (`self_issued`): then each key has its own slot, since the
    /// upstream token acts for that key's service account. The hot path takes the read lock and bumps
    /// an `Arc`; a write happens only the first time a key is seen.
    slots: RwLock<HashMap<String, Arc<TokenSlot>>>,
    /// The `""` slot, held outside the map so instances without per-key identities skip the lock
    /// and the hash.
    shared: Arc<TokenSlot>,
}

/// Prune token slots once the map grows past this many (see [`OAuthProvider::slot`]).
const SLOT_PRUNE_THRESHOLD: usize = 1024;

/// One upstream identity's token and its single-flight refresh guard.
#[derive(Default)]
struct TokenSlot {
    cache: RwLock<Option<CachedToken>>,
    /// Single-flight guard for token requests. `tokio::sync::Mutex` needs no Tokio runtime, so it
    /// works on the Compio data plane too.
    refresh: tokio::sync::Mutex<()>,
}

struct CachedToken {
    /// The settings the token was minted for. A topology pull that changes them makes it stale.
    cfg: Arc<OAuthClientConfig>,
    access_token: String,
    issued_at: Instant,
    refresh_at: Instant,
    expires_at: Instant,
    /// A refresh token the endpoint rotated in. It replaces the configured one for the next refresh.
    rotated_refresh_token: Option<String>,
}

/// A parsed token-endpoint response.
#[derive(Debug, PartialEq, Eq)]
struct IssuedToken {
    access_token: String,
    expires_in: u64,
    refresh_token: Option<String>,
}

fn same_config(a: &Arc<OAuthClientConfig>, b: &Arc<OAuthClientConfig>) -> bool {
    Arc::ptr_eq(a, b) || **a == **b
}

impl TokenSlot {
    /// The cached token for `cfg`, if `now` is before its refresh point (`fresh`) or its expiry.
    fn cached(&self, cfg: &Arc<OAuthClientConfig>, now: Instant, fresh: bool) -> Option<String> {
        let guard = self.cache.read().unwrap_or_else(|p| p.into_inner());
        let entry = guard.as_ref().filter(|c| same_config(&c.cfg, cfg))?;
        let deadline = if fresh {
            entry.refresh_at
        } else {
            entry.expires_at
        };
        (now < deadline).then(|| entry.access_token.clone())
    }

    fn rotated_refresh_token(&self, cfg: &Arc<OAuthClientConfig>) -> Option<String> {
        let guard = self.cache.read().unwrap_or_else(|p| p.into_inner());
        guard
            .as_ref()
            .filter(|c| same_config(&c.cfg, cfg))
            .and_then(|c| c.rotated_refresh_token.clone())
    }

    fn store(&self, cfg: &Arc<OAuthClientConfig>, issued: IssuedToken, issued_at: Instant) {
        let lifetime = issued.expires_in.max(1);
        // Never refresh earlier than halfway: a short-lived token would otherwise refresh on every call.
        let skew = cfg.refresh_skew_secs.min(lifetime / 2);
        let mut guard = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let rotated = issued.refresh_token.or_else(|| {
            guard
                .as_ref()
                .filter(|c| same_config(&c.cfg, cfg))
                .and_then(|c| c.rotated_refresh_token.clone())
        });
        *guard = Some(CachedToken {
            cfg: cfg.clone(),
            access_token: issued.access_token,
            issued_at,
            refresh_at: issued_at + Duration::from_secs(lifetime - skew),
            expires_at: issued_at + Duration::from_secs(lifetime),
            rotated_refresh_token: rotated,
        });
    }

    /// Drop the cached token after the upstream rejected it with `401`, keeping any rotated refresh
    /// token. A token younger than [`MIN_TOKEN_AGE_BEFORE_INVALIDATE`] stays.
    fn invalidate(&self, cfg: &Arc<OAuthClientConfig>) {
        let now = Instant::now();
        let mut guard = self.cache.write().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = guard.as_mut().filter(|c| same_config(&c.cfg, cfg)) {
            if now.duration_since(entry.issued_at) >= MIN_TOKEN_AGE_BEFORE_INVALIDATE {
                entry.refresh_at = now;
                entry.expires_at = now;
            }
        }
    }

    /// Whether the slot holds nothing worth keeping: no token, or an expired one with no rotated
    /// refresh token.
    fn is_spent(&self, now: Instant) -> bool {
        let guard = self.cache.read().unwrap_or_else(|p| p.into_inner());
        guard
            .as_ref()
            .is_none_or(|c| c.expires_at <= now && c.rotated_refresh_token.is_none())
    }
}

/// The slot key for a call: the consumer key for a per-key (`self_issued`) identity, else `""`.
fn slot_key<'a>(cx: &'a ProviderCx, cfg: &OAuthClientConfig) -> &'a str {
    match (&cfg.self_issued, &cx.principal) {
        (Some(_), Some(principal)) => principal,
        _ => "",
    }
}

impl OAuthProvider {
    pub fn new(inner: Arc<dyn Provider>, http: Arc<dyn HttpTransport>) -> Self {
        OAuthProvider {
            inner,
            http,
            slots: RwLock::new(HashMap::new()),
            shared: Arc::default(),
        }
    }

    fn slot(&self, key: &str) -> Arc<TokenSlot> {
        if key.is_empty() {
            return self.shared.clone();
        }
        if let Some(slot) = self
            .slots
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(key)
        {
            return slot.clone();
        }
        let mut slots = self.slots.write().unwrap_or_else(|p| p.into_inner());
        if slots.len() >= SLOT_PRUNE_THRESHOLD && !slots.contains_key(key) {
            // Keys come and go with the roster; drop slots nobody is using that hold no live token.
            let now = Instant::now();
            slots.retain(|_, slot| Arc::strong_count(slot) > 1 || !slot.is_spent(now));
        }
        slots.entry(key.to_string()).or_default().clone()
    }

    /// A current access token for `cfg`, from the cache or a token request.
    async fn token(
        &self,
        cx: &ProviderCx,
        cfg: &Arc<OAuthClientConfig>,
    ) -> Result<String, ModelError> {
        let slot = self.slot(slot_key(cx, cfg));
        if let Some(token) = slot.cached(cfg, Instant::now(), true) {
            return Ok(token);
        }
        let _guard = match slot.refresh.try_lock() {
            Ok(guard) => guard,
            Err(_) => {
                // Another request is refreshing; a still-valid token serves meanwhile.
                if let Some(token) = slot.cached(cfg, Instant::now(), false) {
                    return Ok(token);
                }
                slot.refresh.lock().await
            }
        };
        let started = Instant::now();
        if let Some(token) = slot.cached(cfg, started, true) {
            return Ok(token);
        }
        let defaults = self.inner.oauth_defaults(cx).unwrap_or_default();
        let rotated = slot.rotated_refresh_token(cfg);
        let principal = cx
            .principal
            .as_deref()
            .filter(|_| cfg.self_issued.is_some());
        let result = async {
            let request = token_request_for(cfg, &defaults, rotated, unix_now(), principal)?;
            let url = request.url.clone();
            let value = post_json(&*self.http, request)
                .await
                .map_err(|e| token_endpoint_error(&url, e))?;
            parse_token_response(&value)
        }
        .await;
        match result {
            Ok(issued) => {
                let token = issued.access_token.clone();
                // Count the lifetime from before the request, so the cache never outlives the token.
                slot.store(cfg, issued, started);
                tracing::debug!(provider = self.inner.name(), "minted upstream OAuth token");
                Ok(token)
            }
            Err(error) => match slot.cached(cfg, Instant::now(), false) {
                Some(token) => {
                    tracing::warn!(provider = self.inner.name(), %error,
                        "upstream OAuth token refresh failed; using the current token until it expires");
                    Ok(token)
                }
                None => Err(error),
            },
        }
    }

    /// The context the inner provider sees: `credential` replaced by a current access token. Without
    /// `oauth` settings (not reachable through the engine, which wraps only instances that have
    /// them) the context passes through unchanged.
    async fn authorize(&self, cx: &ProviderCx) -> Result<ProviderCx, ModelError> {
        let mut authed = cx.clone();
        if let Some(cfg) = &cx.oauth {
            authed.credential = Some(self.token(cx, cfg).await?);
        }
        Ok(authed)
    }

    /// React to the inner call's outcome: an upstream `401` drops the token so the next call mints one.
    fn observe<T>(&self, cx: &ProviderCx, result: &Result<T, ModelError>) {
        if let (Some(cfg), Err(ModelError::Upstream { status: 401, .. })) = (&cx.oauth, result) {
            self.slot(slot_key(cx, cfg)).invalidate(cfg);
        }
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn config_error(message: impl std::fmt::Display) -> ModelError {
    ModelError::Unavailable(format!("upstream OAuth: {message}"))
}

/// A token-endpoint failure is the provider being unreachable for this node, not the consumer's
/// request being wrong: report it as `Unavailable` (fallback-eligible) with the endpoint's answer.
fn token_endpoint_error(url: &str, error: ModelError) -> ModelError {
    let detail = match error {
        ModelError::Upstream { status, message } => {
            let mut excerpt: String = message.chars().take(MAX_ERROR_EXCERPT).collect();
            if excerpt.len() < message.len() {
                excerpt.push('…');
            }
            format!("HTTP {status}: {excerpt}")
        }
        other => other.to_string(),
    };
    config_error(format_args!("token request to {url} failed: {detail}"))
}

/// The grant fields a Google-format JSON credentials file supplies.
#[derive(Debug, Default, PartialEq, Eq)]
struct FileCredentials {
    grant: Option<OAuthGrant>,
    token_url: Option<String>,
    client_id: Option<String>,
    client_secret: Option<String>,
    refresh_token: Option<String>,
    issuer: Option<String>,
    private_key: Option<String>,
    key_id: Option<String>,
}

/// Read a Google-format credentials file: `service_account` maps to the JWT-bearer grant,
/// `authorized_user` (what `gcloud auth application-default login` writes) to the refresh grant.
fn load_credentials_file(path: &str) -> Result<FileCredentials, ModelError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| config_error(format_args!("reading credentials_file '{path}': {e}")))?;
    parse_credentials_file(&text)
        .map_err(|e| config_error(format_args!("credentials_file '{path}': {e}")))
}

fn parse_credentials_file(text: &str) -> Result<FileCredentials, String> {
    let value: Value = serde_json::from_str(text).map_err(|e| format!("not JSON: {e}"))?;
    let field = |name: &str| value.get(name).and_then(Value::as_str).map(str::to_string);
    match value.get("type").and_then(Value::as_str) {
        Some("service_account") => Ok(FileCredentials {
            grant: Some(OAuthGrant::JwtBearer),
            token_url: field("token_uri"),
            issuer: field("client_email"),
            private_key: field("private_key"),
            key_id: field("private_key_id"),
            ..FileCredentials::default()
        }),
        Some("authorized_user") => Ok(FileCredentials {
            grant: Some(OAuthGrant::RefreshToken),
            token_url: field("token_uri"),
            client_id: field("client_id"),
            client_secret: field("client_secret"),
            refresh_token: field("refresh_token"),
            ..FileCredentials::default()
        }),
        Some(other) => Err(format!(
            "type '{other}' is not supported (use a service_account or authorized_user file)"
        )),
        None => Err("missing `type`".into()),
    }
}

/// `application/x-www-form-urlencoded` encoding of one value (RFC 6749 Appendix B), used for the
/// client id and secret inside HTTP Basic credentials.
fn form_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(b as char)
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// A PEM key pasted into an environment variable often carries literal `\n` sequences instead of
/// newlines. Restore them so the PEM parser sees a real PEM.
fn normalize_pem(key: &str) -> std::borrow::Cow<'_, str> {
    if !key.contains('\n') && key.contains("\\n") {
        std::borrow::Cow::Owned(key.replace("\\n", "\n"))
    } else {
        std::borrow::Cow::Borrowed(key)
    }
}

/// Sign the RFC 7523 assertion: `iss`, `aud` (the token endpoint), `iat`/`exp`, the optional `sub`,
/// and the requested scope as a `scope` claim (where Google reads it).
fn sign_assertion(
    issuer: &str,
    subject: Option<&str>,
    audience: &str,
    scope: Option<&str>,
    private_key: &str,
    key_id: Option<&str>,
    now: u64,
) -> Result<String, ModelError> {
    use jsonwebtoken::{encode, Algorithm, EncodingKey, Header};
    let key = EncodingKey::from_rsa_pem(normalize_pem(private_key).as_bytes())
        .map_err(|e| config_error(format_args!("private_key is not an RSA PEM key: {e}")))?;
    let mut header = Header::new(Algorithm::RS256);
    header.kid = key_id.map(str::to_string);
    let mut claims = json!({
        "iss": issuer,
        "aud": audience,
        "iat": now,
        "exp": now + ASSERTION_LIFETIME_SECS,
    });
    if let Some(sub) = subject {
        claims["sub"] = json!(sub);
    }
    if let Some(scope) = scope {
        claims["scope"] = json!(scope);
    }
    encode(&header, &claims, &key)
        .map_err(|e| config_error(format_args!("signing the JWT assertion: {e}")))
}

#[cfg(test)]
fn token_request(
    cfg: &OAuthClientConfig,
    defaults: &OAuthDefaults,
    rotated_refresh_token: Option<String>,
    now: u64,
) -> Result<HttpRequest, ModelError> {
    token_request_for(cfg, defaults, rotated_refresh_token, now, None)
}

/// Build the token request for `cfg`, filling gaps from the credentials file and the provider's
/// defaults. `principal` is the consumer key a `self_issued` identity token is minted for. Pure
/// apart from reading the credentials or subject token file, so it is unit-tested directly.
fn token_request_for(
    cfg: &OAuthClientConfig,
    defaults: &OAuthDefaults,
    rotated_refresh_token: Option<String>,
    now: u64,
    principal: Option<&str>,
) -> Result<HttpRequest, ModelError> {
    let file = match cfg.credentials_file.as_deref() {
        Some(path) => load_credentials_file(path)?,
        None => FileCredentials::default(),
    };
    let grant = cfg
        .grant
        .or(file.grant)
        .ok_or_else(|| config_error("no grant configured"))?;
    let token_url = cfg
        .token_url
        .clone()
        .or(file.token_url)
        .or_else(|| defaults.token_url.clone())
        .ok_or_else(|| {
            config_error(
                "no token endpoint: set [providers.oauth].token_url (Azure: or settings.tenant_id; \
                 Databricks: or the workspace endpoint)",
            )
        })?;
    let client_id = cfg.client_id.clone().or(file.client_id);
    let client_secret = cfg.client_secret.clone().or(file.client_secret);
    let scope = cfg.scope.clone().or_else(|| defaults.scope.clone());
    let required = |value: Option<String>, name: &str| {
        value.filter(|v| !v.is_empty()).ok_or_else(|| {
            config_error(format_args!(
                "`{name}` is empty (is its environment variable set?)"
            ))
        })
    };

    let mut form: Vec<(String, String)> = Vec::new();
    let mut push = |k: &str, v: String| form.push((k.to_string(), v));
    let mut client_auth_needed = false;
    match grant {
        OAuthGrant::ClientCredentials => {
            push("grant_type", "client_credentials".into());
            if let Some(scope) = &scope {
                push("scope", scope.clone());
            }
            required(client_id.clone(), "client_id")?;
            required(client_secret.clone(), "client_secret")?;
            client_auth_needed = true;
        }
        OAuthGrant::RefreshToken => {
            push("grant_type", "refresh_token".into());
            let refresh = rotated_refresh_token
                .or_else(|| cfg.refresh_token.clone())
                .or(file.refresh_token);
            push("refresh_token", required(refresh, "refresh_token")?);
            // Only an explicit scope narrows a refresh: a provider default the user never granted
            // would turn the refresh into an `invalid_scope` error.
            if let Some(scope) = &cfg.scope {
                push("scope", scope.clone());
            }
        }
        // Workload identity federation (Anthropic's form): the external identity token is the
        // assertion as is.
        OAuthGrant::JwtBearer if has_subject_token(cfg) => {
            push("grant_type", JWT_BEARER_GRANT_TYPE.into());
            push("assertion", subject_token(cfg, principal, now)?);
        }
        OAuthGrant::TokenExchange => {
            push("grant_type", TOKEN_EXCHANGE_GRANT_TYPE.into());
            push("subject_token", subject_token(cfg, principal, now)?);
            push(
                "subject_token_type",
                subject_token_type_urn(cfg.subject_token_type.as_deref()),
            );
            if let Some(scope) = &scope {
                push("scope", scope.clone());
            }
        }
        OAuthGrant::JwtBearer => {
            let issuer = required(cfg.issuer.clone().or(file.issuer), "issuer")?;
            let key = required(cfg.private_key.clone().or(file.private_key), "private_key")?;
            let key_id = cfg.key_id.clone().or(file.key_id);
            let assertion = sign_assertion(
                &issuer,
                cfg.subject.as_deref(),
                &token_url,
                scope.as_deref(),
                &key,
                key_id.as_deref(),
                now,
            )?;
            push("grant_type", JWT_BEARER_GRANT_TYPE.into());
            push("assertion", assertion);
        }
    }
    if let Some(audience) = &cfg.audience {
        push("audience", audience.clone());
    }
    if let Some(resource) = &cfg.resource {
        push("resource", resource.clone());
    }
    for (key, value) in extra_params(cfg, principal) {
        push(key, value.to_string());
    }

    let mut request = HttpRequest::post(&token_url).header("Accept", "application/json");
    match (
        client_id.filter(|v| !v.is_empty()),
        client_secret.filter(|v| !v.is_empty()),
    ) {
        (Some(id), Some(secret)) => {
            let style = cfg
                .client_auth
                .or(defaults.client_auth)
                .unwrap_or(OAuthClientAuth::Basic);
            match style {
                OAuthClientAuth::Basic => {
                    let pair = format!("{}:{}", form_encode(&id), form_encode(&secret));
                    let encoded = base64::engine::general_purpose::STANDARD.encode(pair);
                    request = request.header("Authorization", format!("Basic {encoded}"));
                }
                OAuthClientAuth::Post => {
                    form.push(("client_id".into(), id));
                    form.push(("client_secret".into(), secret));
                }
            }
        }
        // A public client (no secret) identifies itself in the body.
        (Some(id), None) if !client_auth_needed => form.push(("client_id".into(), id)),
        _ => {}
    }
    let format = cfg
        .request_format
        .or(defaults.request_format)
        .unwrap_or(OAuthRequestFormat::Form);
    Ok(match format {
        OAuthRequestFormat::Form => request.form(form),
        OAuthRequestFormat::Json => request.json(Value::Object(
            form.into_iter()
                .map(|(k, v)| (k, Value::String(v)))
                .collect(),
        )),
    })
}

fn has_subject_token(cfg: &OAuthClientConfig) -> bool {
    cfg.self_issued.is_some() || cfg.subject_token.is_some() || cfg.subject_token_file.is_some()
}

/// `extra_params`, with the first `key_params` entry matching `principal` layered on top.
fn extra_params<'a>(
    cfg: &'a OAuthClientConfig,
    principal: Option<&str>,
) -> Vec<(&'a str, &'a str)> {
    let mut params: Vec<(&str, &str)> = cfg
        .extra_params
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let overrides = cfg
        .self_issued
        .as_ref()
        .zip(principal)
        .and_then(|(si, key)| si.key_params.iter().find(|e| e.matches(key)));
    for (key, value) in overrides.into_iter().flat_map(|e| &e.extra_params) {
        match params.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = value,
            None => params.push((key, value)),
        }
    }
    params
}

/// The subject token: minted by llmleaf's own issuer (`self_issued`), or read from config.
fn subject_token(
    cfg: &OAuthClientConfig,
    principal: Option<&str>,
    now: u64,
) -> Result<String, ModelError> {
    match &cfg.self_issued {
        Some(si) => sign_self_issued(si, principal, now),
        None => load_subject_token(cfg),
    }
}

/// Mint an identity token as llmleaf's `[issuer]`: `sub` names the consumer key (or, for a call
/// with none, the provider instance), and `llmleaf_key` / `llmleaf_provider` carry the same as plain
/// claims for upstream rules that match on claims. A fresh `jti` makes each token single-use.
fn sign_self_issued(
    si: &SelfIssued,
    principal: Option<&str>,
    now: u64,
) -> Result<String, ModelError> {
    use jsonwebtoken::{Algorithm, EncodingKey, Header};
    let key = &si.issuer;
    let algorithm: Algorithm = key.algorithm.parse().map_err(|_| {
        config_error(format_args!(
            "unsupported issuer algorithm '{}'",
            key.algorithm
        ))
    })?;
    let encoding = match algorithm {
        Algorithm::ES256 => EncodingKey::from_ec_pem(key.private_key.as_bytes()),
        _ => EncodingKey::from_rsa_pem(key.private_key.as_bytes()),
    }
    .map_err(|e| config_error(format_args!("[issuer] signing key: {e}")))?;
    let mut header = Header::new(algorithm);
    header.kid = Some(key.key_id.clone());
    header.typ = Some("JWT".into());
    let subject = match principal {
        Some(k) => format!("llmleaf:key:{k}"),
        None => format!("llmleaf:provider:{}", si.provider),
    };
    let mut claims = serde_json::json!({
        "iss": key.issuer,
        "sub": subject,
        "iat": now,
        "nbf": now,
        "exp": now + key.token_lifetime_secs,
        "jti": new_jti(now),
        "llmleaf_provider": si.provider,
    });
    if let Some(audience) = &si.audience {
        claims["aud"] = Value::String(audience.clone());
    }
    if let Some(k) = principal {
        claims["llmleaf_key"] = Value::String(k.to_string());
    }
    jsonwebtoken::encode(&header, &claims, &encoding)
        .map_err(|e| config_error(format_args!("signing the identity token: {e}")))
}

/// A token id unique across calls and nodes. `RandomState` draws its keys from the OS once per
/// thread and steps them per instance, so two nodes never share the sequence.
fn new_jti(now: u64) -> String {
    use std::hash::{BuildHasher, Hasher};
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut words = [0u64; 2];
    for word in &mut words {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u64(now);
        hasher.write_u64(seq);
        *word = hasher.finish();
    }
    format!("{:016x}{:016x}", words[0], words[1])
}

/// The external identity token for workload identity federation: inline (often `env:`), or read
/// from its file on every request, because the platform that writes it (kubelet, a CI runner)
/// rotates it in place.
fn load_subject_token(cfg: &OAuthClientConfig) -> Result<String, ModelError> {
    let token = match (&cfg.subject_token, &cfg.subject_token_file) {
        (Some(token), _) => token.trim().to_string(),
        (None, Some(path)) => std::fs::read_to_string(path)
            .map_err(|e| config_error(format_args!("reading subject_token_file '{path}': {e}")))?
            .trim()
            .to_string(),
        (None, None) => String::new(),
    };
    if token.is_empty() {
        return Err(config_error(
            "the subject token is empty (set subject_token or subject_token_file)",
        ));
    }
    Ok(token)
}

/// RFC 8693 `subject_token_type`: the short names `jwt`, `id_token`, and `access_token` expand to
/// their URNs; anything else is sent as given. Unset means `jwt`.
fn subject_token_type_urn(kind: Option<&str>) -> String {
    match kind.unwrap_or("jwt") {
        "jwt" => "urn:ietf:params:oauth:token-type:jwt".into(),
        "id_token" | "id" => "urn:ietf:params:oauth:token-type:id_token".into(),
        "access_token" => "urn:ietf:params:oauth:token-type:access_token".into(),
        other => other.to_string(),
    }
}

/// Parse a successful token response. `expires_in` may be a number or (Azure AD v1) a string.
fn parse_token_response(value: &Value) -> Result<IssuedToken, ModelError> {
    let access_token = value
        .get("access_token")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
        .ok_or_else(|| config_error("token response has no access_token"))?
        .to_string();
    let expires_in = match value.get("expires_in") {
        Some(Value::Number(n)) => n.as_u64(),
        Some(Value::String(s)) => s.trim().parse().ok(),
        _ => None,
    }
    .unwrap_or(DEFAULT_TOKEN_LIFETIME_SECS);
    let refresh_token = value
        .get("refresh_token")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
        .map(str::to_string);
    Ok(IssuedToken {
        access_token,
        expires_in,
        refresh_token,
    })
}

#[async_trait]
impl Provider for OAuthProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    async fn chat(&self, req: ChatRequest, cx: &ProviderCx) -> Result<ResponseStream, ModelError> {
        let authed = self.authorize(cx).await?;
        let result = self.inner.chat(req, &authed).await;
        self.observe(cx, &result);
        result
    }

    async fn embed(
        &self,
        req: EmbeddingRequest,
        cx: &ProviderCx,
    ) -> Result<EmbeddingResponse, ModelError> {
        let authed = self.authorize(cx).await?;
        let result = self.inner.embed(req, &authed).await;
        self.observe(cx, &result);
        result
    }

    async fn rerank(
        &self,
        req: RerankRequest,
        cx: &ProviderCx,
    ) -> Result<RerankResponse, ModelError> {
        let authed = self.authorize(cx).await?;
        let result = self.inner.rerank(req, &authed).await;
        self.observe(cx, &result);
        result
    }

    async fn decisions(
        &self,
        req: DecisionsRequest,
        cx: &ProviderCx,
    ) -> Result<DecisionsResponse, ModelError> {
        let authed = self.authorize(cx).await?;
        let result = self.inner.decisions(req, &authed).await;
        self.observe(cx, &result);
        result
    }

    async fn speech(&self, req: SpeechRequest, cx: &ProviderCx) -> Result<AudioStream, ModelError> {
        let authed = self.authorize(cx).await?;
        let result = self.inner.speech(req, &authed).await;
        self.observe(cx, &result);
        result
    }

    async fn voices(&self, model: &str, cx: &ProviderCx) -> Result<Vec<VoiceInfo>, ModelError> {
        let authed = self.authorize(cx).await?;
        let result = self.inner.voices(model, &authed).await;
        self.observe(cx, &result);
        result
    }

    async fn models(&self, cx: &ProviderCx) -> Result<Vec<ModelInfo>, ModelError> {
        let authed = self.authorize(cx).await?;
        let result = self.inner.models(&authed).await;
        self.observe(cx, &result);
        result
    }

    fn supports_compaction(&self, model: &str, cx: &ProviderCx) -> Option<bool> {
        self.inner.supports_compaction(model, cx)
    }

    async fn transcribe(
        &self,
        req: TranscriptionRequest,
        cx: &ProviderCx,
    ) -> Result<TranscriptionResponse, ModelError> {
        let authed = self.authorize(cx).await?;
        let result = self.inner.transcribe(req, &authed).await;
        self.observe(cx, &result);
        result
    }

    async fn batch_create(
        &self,
        req: BatchSpec,
        cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        let authed = self.authorize(cx).await?;
        let result = self.inner.batch_create(req, &authed).await;
        self.observe(cx, &result);
        result
    }

    async fn batch_retrieve(
        &self,
        upstream_id: &str,
        cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        let authed = self.authorize(cx).await?;
        let result = self.inner.batch_retrieve(upstream_id, &authed).await;
        self.observe(cx, &result);
        result
    }

    async fn batch_results(
        &self,
        upstream_id: &str,
        cx: &ProviderCx,
    ) -> Result<BatchResultStream, ModelError> {
        let authed = self.authorize(cx).await?;
        let result = self.inner.batch_results(upstream_id, &authed).await;
        self.observe(cx, &result);
        result
    }

    async fn batch_cancel(
        &self,
        upstream_id: &str,
        cx: &ProviderCx,
    ) -> Result<BatchHandle, ModelError> {
        let authed = self.authorize(cx).await?;
        let result = self.inner.batch_cancel(upstream_id, &authed).await;
        self.observe(cx, &result);
        result
    }

    fn supports_realtime(&self) -> bool {
        self.inner.supports_realtime()
    }

    async fn realtime(
        &self,
        params: RealtimeParams,
        peer: RealtimePeer,
        cx: &ProviderCx,
    ) -> Result<(), ModelError> {
        let authed = self.authorize(cx).await?;
        let result = self.inner.realtime(params, peer, &authed).await;
        self.observe(cx, &result);
        result
    }

    fn oauth_defaults(&self, cx: &ProviderCx) -> Option<OAuthDefaults> {
        self.inner.oauth_defaults(cx)
    }

    async fn health(&self) -> Health {
        self.inner.health().await
    }
}

#[cfg(test)]
impl OAuthProvider {
    /// Edit the cached token in place (tests move its clock points instead of sleeping).
    fn with_cached(&self, f: impl FnOnce(&mut CachedToken)) {
        self.with_cached_for("", f);
    }

    /// Edit the cached token of one consumer key's slot (`""` is the shared slot).
    fn with_cached_for(&self, key: &str, f: impl FnOnce(&mut CachedToken)) {
        let slot = self.slot(key);
        let mut guard = slot.cache.write().unwrap();
        f(guard.as_mut().expect("a token is cached"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::{FakeHttpTransport, FakeRealtimeTransport, FakeResponse};
    use crate::transport::{HttpBody, Transports};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;

    const TEST_PRIVATE_KEY: &str = include_str!("../testdata/oauth-test-rsa-private.pem");
    const TEST_PUBLIC_KEY: &str = include_str!("../testdata/oauth-test-rsa-public.pem");

    /// A fake upstream with a token endpoint at `token_url`. Token requests answer `tok-1`, `tok-2`, …
    /// (or fail while `fail_tokens` is set); every other request answers `upstream`, or 401 when its
    /// bearer is listed in `rejected`.
    struct Upstream {
        token_url: String,
        token_calls: AtomicUsize,
        fail_tokens: AtomicBool,
        rotate_to: Mutex<Option<String>>,
        rejected: Mutex<Vec<String>>,
        requests: Mutex<Vec<HttpRequest>>,
        upstream: Value,
    }

    impl Upstream {
        fn new(token_url: &str, upstream: Value) -> Arc<Self> {
            Arc::new(Upstream {
                token_url: token_url.into(),
                token_calls: AtomicUsize::new(0),
                fail_tokens: AtomicBool::new(false),
                rotate_to: Mutex::new(None),
                rejected: Mutex::new(Vec::new()),
                requests: Mutex::new(Vec::new()),
                upstream,
            })
        }

        fn transports(self: &Arc<Self>) -> Transports {
            let me = self.clone();
            Transports {
                http: Arc::new(FakeHttpTransport::new(move |req| me.answer(req))),
                realtime: Arc::new(FakeRealtimeTransport::scripted(Vec::new())),
            }
        }

        fn answer(&self, req: &HttpRequest) -> Result<FakeResponse, ModelError> {
            self.requests.lock().unwrap().push(req.clone());
            if req.url == self.token_url {
                if self.fail_tokens.load(Ordering::SeqCst) {
                    return Ok(FakeResponse::status(400, r#"{"error":"invalid_client"}"#));
                }
                let n = self.token_calls.fetch_add(1, Ordering::SeqCst) + 1;
                let mut body = json!({"access_token": format!("tok-{n}"), "token_type": "Bearer", "expires_in": 3600});
                if let Some(rt) = self.rotate_to.lock().unwrap().clone() {
                    body["refresh_token"] = json!(rt);
                }
                return Ok(FakeResponse::ok_json(&body));
            }
            let bearer = header(req, "authorization").unwrap_or_default();
            if self
                .rejected
                .lock()
                .unwrap()
                .iter()
                .any(|t| bearer == format!("Bearer {t}"))
            {
                return Ok(FakeResponse::status(401, "expired"));
            }
            Ok(FakeResponse::ok_json(&self.upstream))
        }

        fn token_requests(&self) -> Vec<HttpRequest> {
            let all = self.requests.lock().unwrap();
            all.iter()
                .filter(|r| r.url == self.token_url)
                .cloned()
                .collect()
        }

        fn upstream_requests(&self) -> Vec<HttpRequest> {
            let all = self.requests.lock().unwrap();
            all.iter()
                .filter(|r| r.url != self.token_url)
                .cloned()
                .collect()
        }
    }

    fn header(req: &HttpRequest, name: &str) -> Option<String> {
        req.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.clone())
    }

    fn form(req: &HttpRequest) -> Vec<(String, String)> {
        match &req.body {
            HttpBody::Form(fields) => fields.0.clone(),
            HttpBody::Json(Value::Object(map)) => map
                .iter()
                .map(|(k, v)| (k.clone(), v.as_str().expect("string field").to_string()))
                .collect(),
            other => panic!("token request body is neither form nor JSON object: {other:?}"),
        }
    }

    fn field(req: &HttpRequest, name: &str) -> Option<String> {
        form(req)
            .into_iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v)
    }

    fn client_credentials(token_url: Option<&str>) -> OAuthClientConfig {
        OAuthClientConfig {
            grant: Some(OAuthGrant::ClientCredentials),
            token_url: token_url.map(str::to_string),
            client_id: Some("app".into()),
            client_secret: Some("shh".into()),
            refresh_skew_secs: 300,
            ..OAuthClientConfig::default()
        }
    }

    fn cx_with(oauth: OAuthClientConfig, endpoint: &str) -> ProviderCx {
        ProviderCx {
            endpoint: Some(endpoint.into()),
            oauth: Some(Arc::new(oauth)),
            ..ProviderCx::default()
        }
    }

    /// Build `kind` through the public factory and keep a handle on the concrete wrapper.
    fn wrapped(kind: &str, transports: &Transports) -> OAuthProvider {
        let inner = crate::build(kind, transports).expect("known kind");
        OAuthProvider::new(inner, transports.http.clone())
    }

    #[tokio::test]
    async fn azure_mints_one_entra_token_and_sends_it_as_bearer() {
        let token_url = "https://login.microsoftonline.com/tenant-1/oauth2/v2.0/token";
        let up = Upstream::new(token_url, json!({"data": [{"id": "gpt-4o"}]}));
        let provider = crate::build_oauth("azure", &up.transports()).expect("azure takes OAuth");
        let mut cx = cx_with(client_credentials(None), "https://res.openai.azure.com");
        cx.settings.insert("tenant_id".into(), json!("tenant-1"));

        provider.models(&cx).await.expect("first listing");
        provider.models(&cx).await.expect("second listing");

        let tokens = up.token_requests();
        assert_eq!(tokens.len(), 1, "the second call reuses the cached token");
        let t = &tokens[0];
        assert_eq!(
            field(t, "grant_type").as_deref(),
            Some("client_credentials")
        );
        assert_eq!(
            field(t, "scope").as_deref(),
            Some("https://cognitiveservices.azure.com/.default")
        );
        // Entra takes the client credentials as form fields (the Azure default).
        assert_eq!(field(t, "client_id").as_deref(), Some("app"));
        assert_eq!(field(t, "client_secret").as_deref(), Some("shh"));
        assert_eq!(header(t, "authorization"), None);

        for req in up.upstream_requests() {
            assert_eq!(
                header(&req, "authorization").as_deref(),
                Some("Bearer tok-1")
            );
            assert_eq!(
                header(&req, "api-key"),
                None,
                "no static key header with OAuth"
            );
        }
    }

    #[tokio::test]
    async fn refresh_is_due_before_expiry_and_a_failed_refresh_keeps_the_valid_token() {
        let up = Upstream::new("https://idp.test/token", json!({"data": []}));
        let provider = wrapped("llmleaf", &up.transports());
        let cx = cx_with(
            client_credentials(Some("https://idp.test/token")),
            "https://node.test/v1",
        );

        provider.models(&cx).await.unwrap();
        provider.with_cached(|c| c.refresh_at = Instant::now() - Duration::from_secs(1));
        provider.models(&cx).await.unwrap();
        assert_eq!(
            up.token_calls.load(Ordering::SeqCst),
            2,
            "refresh point passed"
        );

        up.fail_tokens.store(true, Ordering::SeqCst);
        provider.with_cached(|c| c.refresh_at = Instant::now() - Duration::from_secs(1));
        provider
            .models(&cx)
            .await
            .expect("still-valid token serves through a failed refresh");
        let last = up.upstream_requests().pop().unwrap();
        assert_eq!(
            header(&last, "authorization").as_deref(),
            Some("Bearer tok-2")
        );

        provider.with_cached(|c| c.expires_at = Instant::now() - Duration::from_secs(1));
        let err = provider
            .models(&cx)
            .await
            .expect_err("no usable token left");
        match err {
            ModelError::Unavailable(msg) => {
                assert!(msg.contains("HTTP 400"), "{msg}");
                assert!(msg.contains("invalid_client"), "{msg}");
            }
            other => panic!("expected Unavailable, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn an_upstream_401_drops_an_aged_token_but_not_a_fresh_one() {
        let up = Upstream::new("https://idp.test/token", json!({"data": []}));
        let provider = wrapped("llmleaf", &up.transports());
        let cx = cx_with(
            client_credentials(Some("https://idp.test/token")),
            "https://node.test/v1",
        );
        up.rejected.lock().unwrap().push("tok-1".into());

        let err = provider.models(&cx).await.expect_err("tok-1 is rejected");
        assert!(matches!(err, ModelError::Upstream { status: 401, .. }));
        // A fresh token is kept: an upstream that rejects every token must not cost a token request
        // per call.
        let _ = provider.models(&cx).await;
        assert_eq!(up.token_calls.load(Ordering::SeqCst), 1);

        provider
            .with_cached(|c| c.issued_at = Instant::now() - MIN_TOKEN_AGE_BEFORE_INVALIDATE * 2);
        let _ = provider.models(&cx).await; // 401 again, now on an aged token: dropped
        provider.models(&cx).await.expect("tok-2 is accepted");
        assert_eq!(up.token_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn a_rotated_refresh_token_replaces_the_configured_one() {
        let up = Upstream::new("https://idp.test/token", json!({"data": []}));
        *up.rotate_to.lock().unwrap() = Some("rt-2".into());
        let provider = wrapped("llmleaf", &up.transports());
        let cfg = OAuthClientConfig {
            grant: Some(OAuthGrant::RefreshToken),
            token_url: Some("https://idp.test/token".into()),
            refresh_token: Some("rt-1".into()),
            client_id: Some("public-app".into()),
            refresh_skew_secs: 300,
            ..OAuthClientConfig::default()
        };
        let cx = cx_with(cfg, "https://node.test/v1");

        provider.models(&cx).await.unwrap();
        provider.with_cached(|c| c.refresh_at = Instant::now() - Duration::from_secs(1));
        provider.models(&cx).await.unwrap();

        let tokens = up.token_requests();
        assert_eq!(field(&tokens[0], "refresh_token").as_deref(), Some("rt-1"));
        assert_eq!(field(&tokens[1], "refresh_token").as_deref(), Some("rt-2"));
        // A public client names itself in the body; no scope was configured, so none is sent.
        assert_eq!(
            field(&tokens[0], "client_id").as_deref(),
            Some("public-app")
        );
        assert_eq!(field(&tokens[0], "scope"), None);
    }

    #[tokio::test]
    async fn gemini_with_oauth_sends_a_bearer_and_the_quota_project() {
        let token_url = "https://oauth2.googleapis.com/token";
        let up = Upstream::new(token_url, json!({"models": []}));
        let provider = crate::build_oauth("gemini", &up.transports()).unwrap();
        let mut cx = cx_with(
            client_credentials(None),
            "https://generativelanguage.googleapis.com/v1beta",
        );
        cx.settings
            .insert("quota_project".into(), json!("billing-proj"));

        provider.models(&cx).await.unwrap();

        let token = &up.token_requests()[0];
        assert_eq!(
            field(token, "scope").as_deref(),
            Some("https://www.googleapis.com/auth/cloud-platform")
        );
        let req = &up.upstream_requests()[0];
        assert_eq!(
            header(req, "authorization").as_deref(),
            Some("Bearer tok-1")
        );
        assert_eq!(
            header(req, "x-goog-user-project").as_deref(),
            Some("billing-proj")
        );
        assert_eq!(header(req, "x-goog-api-key"), None);
    }

    #[test]
    fn jwt_bearer_assertion_is_rs256_signed_with_the_expected_claims() {
        let cfg = OAuthClientConfig {
            grant: Some(OAuthGrant::JwtBearer),
            token_url: Some("https://oauth2.googleapis.com/token".into()),
            issuer: Some("svc@proj.iam.gserviceaccount.com".into()),
            subject: Some("admin@example.com".into()),
            private_key: Some(TEST_PRIVATE_KEY.into()),
            key_id: Some("kid-1".into()),
            ..OAuthClientConfig::default()
        };
        let defaults = OAuthDefaults {
            scope: Some("https://www.googleapis.com/auth/cloud-platform".into()),
            ..OAuthDefaults::default()
        };
        let now = unix_now();
        let req = token_request(&cfg, &defaults, None, now).unwrap();
        assert_eq!(
            field(&req, "grant_type").as_deref(),
            Some(JWT_BEARER_GRANT_TYPE)
        );
        assert_eq!(
            field(&req, "scope"),
            None,
            "the scope rides inside the assertion"
        );

        let assertion = field(&req, "assertion").unwrap();
        let header = jsonwebtoken::decode_header(&assertion).unwrap();
        assert_eq!(header.alg, jsonwebtoken::Algorithm::RS256);
        assert_eq!(header.kid.as_deref(), Some("kid-1"));
        let mut validation = jsonwebtoken::Validation::new(jsonwebtoken::Algorithm::RS256);
        validation.set_audience(&["https://oauth2.googleapis.com/token"]);
        validation.set_issuer(&["svc@proj.iam.gserviceaccount.com"]);
        let key = jsonwebtoken::DecodingKey::from_rsa_pem(TEST_PUBLIC_KEY.as_bytes()).unwrap();
        let claims = jsonwebtoken::decode::<Value>(&assertion, &key, &validation)
            .expect("the assertion verifies with the matching public key")
            .claims;
        assert_eq!(claims["sub"], "admin@example.com");
        assert_eq!(
            claims["scope"],
            "https://www.googleapis.com/auth/cloud-platform"
        );
        assert_eq!(claims["exp"], json!(now + ASSERTION_LIFETIME_SECS));
    }

    #[test]
    fn an_escaped_pem_from_an_environment_variable_still_signs() {
        let escaped = TEST_PRIVATE_KEY.replace('\n', "\\n");
        assert!(sign_assertion("iss", None, "aud", None, &escaped, None, 1).is_ok());
    }

    fn temp_credentials(name: &str, body: &Value) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "llmleaf-oauth-test-{}-{name}.json",
            std::process::id()
        ));
        std::fs::write(&path, serde_json::to_vec(body).unwrap()).unwrap();
        path
    }

    #[test]
    fn a_service_account_file_runs_the_jwt_bearer_grant_against_its_token_uri() {
        let path = temp_credentials(
            "sa",
            &json!({
                "type": "service_account",
                "client_email": "svc@proj.iam.gserviceaccount.com",
                "private_key": TEST_PRIVATE_KEY,
                "private_key_id": "kid-file",
                "token_uri": "https://oauth2.example.test/token",
            }),
        );
        let cfg = OAuthClientConfig {
            credentials_file: Some(path.to_string_lossy().into_owned()),
            ..OAuthClientConfig::default()
        };
        let defaults = crate::gemini::google_oauth_defaults();
        let req = token_request(&cfg, &defaults, None, unix_now());
        std::fs::remove_file(&path).unwrap();
        let req = req.unwrap();
        assert_eq!(req.url, "https://oauth2.example.test/token");
        assert_eq!(
            field(&req, "grant_type").as_deref(),
            Some(JWT_BEARER_GRANT_TYPE)
        );
        let header = jsonwebtoken::decode_header(field(&req, "assertion").unwrap()).unwrap();
        assert_eq!(header.kid.as_deref(), Some("kid-file"));
    }

    #[test]
    fn an_authorized_user_file_refreshes_with_post_credentials_and_no_default_scope() {
        let path = temp_credentials(
            "user",
            &json!({
                "type": "authorized_user",
                "client_id": "cid.apps.googleusercontent.com",
                "client_secret": "csecret",
                "refresh_token": "1//refresh",
            }),
        );
        let cfg = OAuthClientConfig {
            credentials_file: Some(path.to_string_lossy().into_owned()),
            ..OAuthClientConfig::default()
        };
        let req = token_request(&cfg, &crate::gemini::google_oauth_defaults(), None, 0);
        std::fs::remove_file(&path).unwrap();
        let req = req.unwrap();
        assert_eq!(req.url, "https://oauth2.googleapis.com/token");
        assert_eq!(field(&req, "grant_type").as_deref(), Some("refresh_token"));
        assert_eq!(field(&req, "refresh_token").as_deref(), Some("1//refresh"));
        assert_eq!(field(&req, "client_secret").as_deref(), Some("csecret"));
        assert_eq!(field(&req, "scope"), None);
    }

    #[test]
    fn unsupported_credential_file_types_are_named() {
        let err = parse_credentials_file(r#"{"type":"external_account"}"#).unwrap_err();
        assert!(err.contains("external_account"), "{err}");
    }

    #[test]
    fn basic_client_auth_form_encodes_the_credentials() {
        let cfg = OAuthClientConfig {
            client_id: Some("id:1".into()),
            client_secret: Some("s cret/+".into()),
            ..client_credentials(Some("https://idp.test/token"))
        };
        let req = token_request(&cfg, &OAuthDefaults::default(), None, 0).unwrap();
        let expected = base64::engine::general_purpose::STANDARD.encode("id%3A1:s+cret%2F%2B");
        assert_eq!(
            header(&req, "authorization"),
            Some(format!("Basic {expected}"))
        );
        assert_eq!(field(&req, "client_secret"), None);
        assert_eq!(header(&req, "accept").as_deref(), Some("application/json"));
    }

    #[test]
    fn audience_and_resource_ride_the_token_request() {
        let cfg = OAuthClientConfig {
            audience: Some("https://api.upstream".into()),
            resource: Some("https://api.upstream/v1".into()),
            ..client_credentials(Some("https://idp.test/token"))
        };
        let req = token_request(&cfg, &OAuthDefaults::default(), None, 0).unwrap();
        assert_eq!(
            field(&req, "audience").as_deref(),
            Some("https://api.upstream")
        );
        assert_eq!(
            field(&req, "resource").as_deref(),
            Some("https://api.upstream/v1")
        );
    }

    #[test]
    fn a_missing_token_endpoint_or_secret_is_reported_by_name() {
        let err = token_request(
            &client_credentials(None),
            &OAuthDefaults::default(),
            None,
            0,
        )
        .unwrap_err();
        assert!(
            matches!(&err, ModelError::Unavailable(m) if m.contains("token_url")),
            "{err:?}"
        );

        let cfg = OAuthClientConfig {
            client_secret: None,
            ..client_credentials(Some("https://idp.test/token"))
        };
        let err = token_request(&cfg, &OAuthDefaults::default(), None, 0).unwrap_err();
        assert!(
            matches!(&err, ModelError::Unavailable(m) if m.contains("client_secret")),
            "{err:?}"
        );
    }

    #[test]
    fn token_responses_accept_string_lifetimes_and_default_a_missing_one() {
        let parsed =
            parse_token_response(&json!({"access_token": "a", "expires_in": "599"})).unwrap();
        assert_eq!(parsed.expires_in, 599);
        let parsed = parse_token_response(&json!({"access_token": "a"})).unwrap();
        assert_eq!(parsed.expires_in, DEFAULT_TOKEN_LIFETIME_SECS);
        assert!(parse_token_response(&json!({"token_type": "Bearer"})).is_err());
    }

    #[test]
    fn build_oauth_accepts_oauth_kinds_and_refuses_the_rest() {
        let transports = Transports::fake();
        for kind in [
            "azure",
            "azure-openai",
            "vertex",
            "gemini",
            "databricks",
            "huggingface",
            "llmleaf",
        ] {
            assert!(
                crate::build_oauth(kind, &transports).is_ok(),
                "{kind} takes OAuth"
            );
        }
        for kind in ["anthropic", "claude", "openai"] {
            assert!(
                crate::build_oauth(kind, &transports).is_ok(),
                "{kind} takes WIF tokens"
            );
        }
        for kind in ["groq", "cohere", "mistral", "deepseek"] {
            let err = crate::build_oauth(kind, &transports)
                .err()
                .expect("refused");
            assert!(err.contains("does not accept OAuth 2"), "{err}");
            assert!(
                err.contains("vertex"),
                "the error lists the kinds that do: {err}"
            );
        }
        assert!(crate::build_oauth("no-such-kind", &transports)
            .err()
            .unwrap()
            .contains("unknown provider kind"));
    }

    #[test]
    fn databricks_and_azure_derive_their_token_endpoints() {
        let transports = Transports::fake();
        let databricks = crate::build("databricks", &transports).unwrap();
        let cx = ProviderCx {
            endpoint: Some("https://dbc-1.cloud.databricks.com/serving-endpoints".into()),
            ..ProviderCx::default()
        };
        let d = databricks.oauth_defaults(&cx).unwrap();
        assert_eq!(
            d.token_url.as_deref(),
            Some("https://dbc-1.cloud.databricks.com/oidc/v1/token")
        );
        assert_eq!(d.scope.as_deref(), Some("all-apis"));

        let azure = crate::build("azure", &transports).unwrap();
        assert_eq!(
            azure
                .oauth_defaults(&ProviderCx::default())
                .unwrap()
                .token_url,
            None
        );
    }

    fn temp_token_file(name: &str, token: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "llmleaf-oauth-test-{}-{name}.jwt",
            std::process::id()
        ));
        std::fs::write(&path, token).unwrap();
        path
    }

    #[tokio::test]
    async fn anthropic_federation_posts_the_identity_token_as_a_json_jwt_bearer_assertion() {
        let token_url = "https://api.anthropic.com/v1/oauth/token";
        let up = Upstream::new(token_url, json!({"data": []}));
        let provider = crate::build_oauth("anthropic", &up.transports()).unwrap();
        let path = temp_token_file("anthropic", "eyJ.k8s-token-1.sig\n");
        let cfg = OAuthClientConfig {
            grant: Some(OAuthGrant::JwtBearer),
            subject_token_file: Some(path.to_string_lossy().into_owned()),
            extra_params: vec![
                ("federation_rule_id".into(), "fdrl_1".into()),
                ("organization_id".into(), "org-uuid".into()),
                ("workspace_id".into(), "wrkspc_1".into()),
            ],
            refresh_skew_secs: 300,
            ..OAuthClientConfig::default()
        };
        let cx = ProviderCx {
            oauth: Some(Arc::new(cfg)),
            ..ProviderCx::default()
        };

        provider
            .models(&cx)
            .await
            .expect("listing with a federated token");
        std::fs::remove_file(&path).unwrap();

        let token = &up.token_requests()[0];
        assert!(
            matches!(token.body, HttpBody::Json(_)),
            "Anthropic takes a JSON body"
        );
        assert_eq!(
            field(token, "grant_type").as_deref(),
            Some(JWT_BEARER_GRANT_TYPE)
        );
        assert_eq!(
            field(token, "assertion").as_deref(),
            Some("eyJ.k8s-token-1.sig")
        );
        assert_eq!(
            field(token, "federation_rule_id").as_deref(),
            Some("fdrl_1")
        );
        assert_eq!(field(token, "organization_id").as_deref(), Some("org-uuid"));
        assert_eq!(field(token, "workspace_id").as_deref(), Some("wrkspc_1"));
        assert_eq!(
            field(token, "scope"),
            None,
            "the federation rule fixes the scope"
        );
        assert_eq!(
            header(token, "authorization"),
            None,
            "no client authentication"
        );

        let req = &up.upstream_requests()[0];
        assert_eq!(
            header(req, "authorization").as_deref(),
            Some("Bearer tok-1")
        );
        assert_eq!(header(req, "x-api-key"), None);
        assert!(header(req, "anthropic-version").is_some());
    }

    #[tokio::test]
    async fn a_subject_token_file_is_reread_on_every_exchange() {
        let up = Upstream::new("https://auth.openai.com/oauth/token", json!({"data": []}));
        let provider = wrapped("openai", &up.transports());
        let path = temp_token_file("reread", "id-token-1");
        let cfg = OAuthClientConfig {
            grant: Some(OAuthGrant::TokenExchange),
            subject_token_file: Some(path.to_string_lossy().into_owned()),
            refresh_skew_secs: 300,
            ..OAuthClientConfig::default()
        };
        let cx = cx_with(cfg, "https://api.openai.com/v1");

        provider.models(&cx).await.unwrap();
        std::fs::write(&path, "id-token-2").unwrap();
        provider.with_cached(|c| c.refresh_at = Instant::now() - Duration::from_secs(1));
        provider.models(&cx).await.unwrap();
        std::fs::remove_file(&path).unwrap();

        let tokens = up.token_requests();
        assert_eq!(
            field(&tokens[0], "subject_token").as_deref(),
            Some("id-token-1")
        );
        assert_eq!(
            field(&tokens[1], "subject_token").as_deref(),
            Some("id-token-2")
        );
    }

    #[tokio::test]
    async fn openai_federation_is_an_rfc8693_json_token_exchange() {
        let up = Upstream::new("https://auth.openai.com/oauth/token", json!({"data": []}));
        let provider = crate::build_oauth("openai", &up.transports()).unwrap();
        let cfg = OAuthClientConfig {
            grant: Some(OAuthGrant::TokenExchange),
            subject_token: Some("gcp-id-token".into()),
            subject_token_type: Some("id_token".into()),
            extra_params: vec![
                ("identity_provider_id".into(), "idp-123".into()),
                ("service_account_id".into(), "sa-456".into()),
            ],
            refresh_skew_secs: 300,
            ..OAuthClientConfig::default()
        };
        let cx = cx_with(cfg, "https://api.openai.com/v1");

        provider.models(&cx).await.unwrap();

        let token = &up.token_requests()[0];
        assert!(
            matches!(token.body, HttpBody::Json(_)),
            "OpenAI takes a JSON body"
        );
        assert_eq!(
            field(token, "grant_type").as_deref(),
            Some(TOKEN_EXCHANGE_GRANT_TYPE)
        );
        assert_eq!(
            field(token, "subject_token").as_deref(),
            Some("gcp-id-token")
        );
        assert_eq!(
            field(token, "subject_token_type").as_deref(),
            Some("urn:ietf:params:oauth:token-type:id_token")
        );
        assert_eq!(
            field(token, "identity_provider_id").as_deref(),
            Some("idp-123")
        );
        assert_eq!(
            field(token, "service_account_id").as_deref(),
            Some("sa-456")
        );
        let req = &up.upstream_requests()[0];
        assert_eq!(
            header(req, "authorization").as_deref(),
            Some("Bearer tok-1")
        );
    }

    #[test]
    fn token_exchange_defaults_to_a_form_jwt_subject_and_rejects_an_empty_token() {
        let cfg = OAuthClientConfig {
            grant: Some(OAuthGrant::TokenExchange),
            token_url: Some("https://idp.test/token".into()),
            subject_token: Some("jwt-1".into()),
            audience: Some("upstream".into()),
            ..OAuthClientConfig::default()
        };
        let req = token_request(&cfg, &OAuthDefaults::default(), None, 0).unwrap();
        assert!(matches!(req.body, HttpBody::Form(_)));
        assert_eq!(
            field(&req, "subject_token_type").as_deref(),
            Some("urn:ietf:params:oauth:token-type:jwt")
        );
        assert_eq!(field(&req, "audience").as_deref(), Some("upstream"));

        let empty = OAuthClientConfig {
            subject_token: Some("  ".into()),
            ..cfg
        };
        let err = token_request(&empty, &OAuthDefaults::default(), None, 0).unwrap_err();
        assert!(
            matches!(&err, ModelError::Unavailable(m) if m.contains("subject token")),
            "{err:?}"
        );
    }

    fn issuer_key() -> Arc<llmleaf_provider::IssuerKey> {
        Arc::new(llmleaf_provider::IssuerKey {
            issuer: "https://llmleaf.test".into(),
            algorithm: "RS256".into(),
            key_id: "kid-1".into(),
            private_key: TEST_PRIVATE_KEY.into(),
            token_lifetime_secs: 1800,
        })
    }

    fn decode_identity_token(token: &str) -> (jsonwebtoken::Header, Value) {
        let mut validation = jsonwebtoken::Validation::new(jsonwebtoken::Algorithm::RS256);
        validation.set_audience(&["https://api.anthropic.com"]);
        validation.set_issuer(&["https://llmleaf.test"]);
        let data = jsonwebtoken::decode::<Value>(
            token,
            &jsonwebtoken::DecodingKey::from_rsa_pem(TEST_PUBLIC_KEY.as_bytes()).unwrap(),
            &validation,
        )
        .expect("identity token verifies against the issuer's public key");
        (data.header, data.claims)
    }

    #[tokio::test]
    async fn self_issued_identity_mints_one_upstream_token_per_consumer_key() {
        let up = Upstream::new(
            "https://api.anthropic.com/v1/oauth/token",
            json!({"data": []}),
        );
        let provider = wrapped("anthropic", &up.transports());
        let cfg = Arc::new(OAuthClientConfig {
            grant: Some(OAuthGrant::JwtBearer),
            extra_params: vec![
                ("federation_rule_id".into(), "fdrl_default".into()),
                ("organization_id".into(), "org".into()),
            ],
            self_issued: Some(SelfIssued {
                issuer: issuer_key(),
                provider: "claude".into(),
                audience: Some("https://api.anthropic.com".into()),
                key_params: vec![llmleaf_provider::OAuthKeyParams {
                    keys: vec!["team-a-*".into()],
                    extra_params: vec![("federation_rule_id".into(), "fdrl_team_a".into())],
                }],
            }),
            refresh_skew_secs: 300,
            ..OAuthClientConfig::default()
        });
        let cx = |key: &str| ProviderCx {
            oauth: Some(cfg.clone()),
            principal: Some(key.into()),
            ..ProviderCx::default()
        };

        provider.models(&cx("team-a-alice")).await.unwrap();
        provider.models(&cx("team-a-alice")).await.unwrap();
        provider.models(&cx("bob")).await.unwrap();

        let tokens = up.token_requests();
        assert_eq!(
            tokens.len(),
            2,
            "one exchange per key; the second alice call is cached"
        );
        let (jwt_header, alice) = decode_identity_token(&field(&tokens[0], "assertion").unwrap());
        assert_eq!(jwt_header.kid.as_deref(), Some("kid-1"));
        assert_eq!(alice["sub"], "llmleaf:key:team-a-alice");
        assert_eq!(alice["llmleaf_key"], "team-a-alice");
        assert_eq!(alice["llmleaf_provider"], "claude");
        assert_eq!(
            alice["exp"].as_u64().unwrap() - alice["iat"].as_u64().unwrap(),
            1800
        );
        assert_eq!(
            field(&tokens[0], "federation_rule_id").as_deref(),
            Some("fdrl_team_a")
        );
        assert_eq!(field(&tokens[0], "organization_id").as_deref(), Some("org"));

        let (_, bob) = decode_identity_token(&field(&tokens[1], "assertion").unwrap());
        assert_eq!(bob["sub"], "llmleaf:key:bob");
        assert_ne!(alice["jti"], bob["jti"]);
        assert_eq!(
            field(&tokens[1], "federation_rule_id").as_deref(),
            Some("fdrl_default")
        );

        let calls = up.upstream_requests();
        let bearer = |i: usize| header(&calls[i], "authorization");
        assert_eq!(bearer(0).as_deref(), Some("Bearer tok-1"));
        assert_eq!(bearer(1).as_deref(), Some("Bearer tok-1"));
        assert_eq!(
            bearer(2).as_deref(),
            Some("Bearer tok-2"),
            "bob gets his own token"
        );
    }

    #[test]
    fn a_self_issued_call_without_a_key_names_the_provider_instance() {
        let cfg = OAuthClientConfig {
            grant: Some(OAuthGrant::TokenExchange),
            token_url: Some("https://auth.openai.com/oauth/token".into()),
            self_issued: Some(SelfIssued {
                issuer: issuer_key(),
                provider: "openai-wif".into(),
                audience: Some("https://api.anthropic.com".into()),
                key_params: Vec::new(),
            }),
            ..OAuthClientConfig::default()
        };
        let req = token_request(&cfg, &OAuthDefaults::default(), None, unix_now()).unwrap();
        let (_, claims) = decode_identity_token(&field(&req, "subject_token").unwrap());
        assert_eq!(claims["sub"], "llmleaf:provider:openai-wif");
        assert!(claims.get("llmleaf_key").is_none());
    }
}
