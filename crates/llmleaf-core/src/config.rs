//! Configuration — the immutable base of the core (SOUL.md principle 6: "Config is the base; the
//! pulled control plane is a layer"). Everything the core needs to run is defined here: providers,
//! routes, compat surfaces, base keys, and *which* control endpoints to pull from and push to. The
//! core must be fully operable from a config file alone; runtime state (the pulled key roster and
//! verdict overlay) is refreshed into a node-local cache, but the config only ever *names* those
//! endpoints — it never depends on them being up. Omit `[control]` and the file `[[keys]]` are the
//! whole roster.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("reading config {path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("parsing config: {0}")]
    Parse(#[from] toml::de::Error),
    /// A post-parse integrity check failed (e.g. a `[control.*]` sub-table names an `auth` id that no
    /// `[[control.auth]]` defines, or two auth entries share an id). Caught at load so a typo'd
    /// reference fails fast rather than silently sending no credential.
    #[error("invalid config: {0}")]
    Invalid(String),
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub server: ServerConfig,
    /// Provider *instances*. The core stores these opaquely; the binary's factory turns each into a
    /// concrete `Provider` keyed on [`ProviderConfig::kind`]. The core never matches on `kind`.
    pub providers: Vec<ProviderConfig>,
    /// Logical-model routes with ordered fallback targets.
    pub routes: Vec<RouteConfig>,
    /// Base consumer keys (principle 6: config is the base). When `[control.identity]` is configured
    /// the pulled roster layers on top; with no control plane these are the entire roster.
    pub keys: Vec<KeyConfig>,
    /// Outbound control-plane integrations. Omitted entirely ⇒ pure data-plane from config alone.
    #[serde(default)]
    pub control: ControlConfig,
    /// Optional OAuth2 resource-server auth: validate consumer-presented JWT access tokens as a second,
    /// additive scheme beside `[[keys]]`. Omitted ⇒ only static keys authenticate. Parsed even without
    /// the `oauth` build feature (so config files stay portable); a build lacking the feature refuses to
    /// start when this is set, rather than silently ignoring it.
    #[serde(default)]
    pub oauth: Option<OAuthConfig>,
    /// Optional: llmleaf as its own identity provider for upstream workload identity federation
    /// (`[providers.oauth] self_issued = true`). Like `[oauth]`, needs the `oauth` build feature.
    #[serde(default)]
    pub issuer: Option<IssuerConfig>,
}

impl Config {
    pub fn from_toml_str(s: &str) -> Result<Self, ConfigError> {
        let cfg: Config = toml::from_str(s)?;
        cfg.control.validate()?;
        cfg.validate_keys()?;
        cfg.validate_providers()?;
        Ok(cfg)
    }

    /// Post-parse integrity check on `[[providers]]`: every `[providers.oauth]` block names a grant
    /// and carries the fields that grant needs, so a half-configured OAuth client fails at load
    /// instead of on the first request.
    fn validate_providers(&self) -> Result<(), ConfigError> {
        if let Some(issuer) = &self.issuer {
            issuer
                .validate()
                .map_err(|e| ConfigError::Invalid(format!("[issuer]: {e}")))?;
        }
        for p in &self.providers {
            if let Some(oauth) = &p.oauth {
                oauth.validate().map_err(|e| {
                    ConfigError::Invalid(format!("[providers.oauth] of '{}': {e}", p.name))
                })?;
                if oauth.self_issued && self.issuer.is_none() {
                    return Err(ConfigError::Invalid(format!(
                        "[providers.oauth] of '{}': self_issued needs an [issuer] section",
                        p.name
                    )));
                }
            }
        }
        Ok(())
    }

    /// Post-parse integrity check on `[[keys]]`: key ids are unique, and so are the *display* ids
    /// (`name` if set, else the key id). Display-id uniqueness is load-bearing, not cosmetic:
    /// events, `/v1/models` scoping, and the signed batch-id owner binding
    /// (`[server].batch_id_secret`) all address a key by its display id, so two keys sharing one
    /// would be indistinguishable — including for cross-tenant batch ownership. Caught at load so a
    /// duplicated `name` fails fast rather than silently aliasing one key to another's scope.
    fn validate_keys(&self) -> Result<(), ConfigError> {
        let mut ids = HashSet::with_capacity(self.keys.len());
        let mut displays = HashSet::with_capacity(self.keys.len());
        for k in &self.keys {
            if crate::keys::has_control_bytes(&k.id)
                || k.name
                    .as_deref()
                    .is_some_and(crate::keys::has_control_bytes)
            {
                return Err(ConfigError::Invalid(format!(
                    "key id '{}' / name contains ASCII control bytes; ids and names must be plain \
                     printable text (the signed batch-id format splits fields on 0x1f)",
                    k.id
                )));
            }
            // `:` is reserved: the bearer splits `id:password` on the first colon, and JWT identities
            // are `oauth:<claim>` — a static display id with a colon could alias one.
            if k.id.contains(':') || k.name.as_deref().is_some_and(|n| n.contains(':')) {
                return Err(ConfigError::Invalid(format!(
                    "key id '{}' / name contains ':'; ':' is reserved (the bearer splits id:password \
                     on it, and OAuth identities are namespaced 'oauth:<claim>')",
                    k.id
                )));
            }
            if !ids.insert(k.id.as_str()) {
                return Err(ConfigError::Invalid(format!(
                    "duplicate key id '{}'; ids must be unique",
                    k.id
                )));
            }
            let display = k.name.as_deref().unwrap_or(&k.id);
            if !displays.insert(display) {
                return Err(ConfigError::Invalid(format!(
                    "duplicate key display id '{display}' (key '{}' collides); `name` values must \
                     be unique across [[keys]] — events, model scoping, and batch ownership address \
                     keys by display id",
                    k.id
                )));
            }
        }
        Ok(())
    }

    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_toml_str(&text)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    /// Socket address the consumer + admin + event surfaces bind to.
    pub listen: String,
    /// Token guarding the admin API and event stream. `None` ⇒ those surfaces are disabled
    /// (config-only operation is still fully possible — principle 6). Held in memory only as a
    /// SHA-256 digest, never as the plaintext token.
    pub admin_token: Option<Secret>,
    /// Secret keying the HMAC signature on opaque batch ids (`[batch_id](crate::batch_id)`). When
    /// set, a batch id embeds its creating key's id and a tamper-evident tag, so the
    /// retrieve/cancel/results surfaces (which authenticate identity only) can refuse any key but
    /// the owner — a learned or guessed upstream id is then useless to another tenant. Every node of
    /// a deployment must share the SAME secret (via `env:` indirection) so an id minted on one node
    /// verifies on all of them (principle 9). `None` ⇒ legacy unsigned ids: batches are protected
    /// only by the unguessability of the upstream id (the engine warns at startup).
    #[serde(default)]
    pub batch_id_secret: Option<Secret>,
    /// Capacity of the in-memory event broadcast ring. Bounded on purpose: the core never stores
    /// events, it relays them; slow consumers lose the oldest, they never back-pressure the hot path.
    pub event_buffer: usize,
    /// Include full canonical payloads in lifecycle events (principle: "configurably including full
    /// payloads so bolt-ons have everything they need"). Off by default — opt-in for archival/replay.
    pub include_payloads: bool,
    /// How long (seconds) a node skips a provider after it fails a request. Node-local, principle 9.
    pub fallback_cooldown_secs: u64,
    /// Upper bound (milliseconds) on how long the hot path may *wait* for rate-limit capacity when
    /// every target on a chain is saturated (see [`RateLimitConfig`]). The engine first falls through
    /// the fallback chain; only if all targets are over their limit does it sleep until the soonest one
    /// frees up, capped here. `0` ⇒ never wait (fall through, then reject with `429` immediately). This
    /// is latency the operator opts into knowingly (principle 1: the hot path is sacred — waiting is
    /// bounded and off by default-ish, never unbounded queueing).
    pub rate_limit_max_wait_ms: u64,
    /// Maximum inbound request body size, in bytes. A multimodal chat request inlines images as
    /// base64 `data:` URIs, which easily exceed axum's 2 MiB default and would otherwise 413
    /// ("Payload Too Large"), so the default here is a generous 32 MiB. Raise it for larger image or
    /// audio payloads; lower it to cap memory per request.
    pub max_body_bytes: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            listen: "127.0.0.1:8080".to_string(),
            admin_token: None,
            batch_id_secret: None,
            event_buffer: 1024,
            include_payloads: false,
            fallback_cooldown_secs: 15,
            rate_limit_max_wait_ms: 5000,
            // 32 MiB — comfortably fits base64-inlined images in a multimodal request (axum's 2 MiB
            // default 413s them).
            max_body_bytes: 32 * 1024 * 1024,
        }
    }
}

// `PartialEq` is load-bearing: the pulled `[control.topology]` layer is reconciled by *diffing* a
// fresh pull against the previously installed one, so unchanged providers keep their live node-local
// state (rate buckets, cooldowns) across a swap.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderConfig {
    /// Instance name; routing targets refer to this.
    pub name: String,
    /// Which provider implementation to instantiate. Interpreted by the binary's factory, never by
    /// the core (principle 2).
    pub kind: String,
    #[serde(default)]
    pub endpoint: Option<String>,
    #[serde(default)]
    pub credential: Option<Secret>,
    /// Optional namespace prefix. When set, any request for `<prefix>/<model>` that no explicit
    /// route already claims resolves to this provider, with the upstream model id being everything
    /// after the `<prefix>/` segment. Lets a provider expose its whole catalog without a route per
    /// model. Explicit routes always win; among providers the longest matching prefix wins.
    #[serde(default)]
    pub prefix: Option<String>,
    /// Free-form provider-specific settings passed through to the extension.
    #[serde(default)]
    pub settings: Map<String, Value>,
    /// Provider-global rate limits (node-local flow control — principle 9). Applies to *every* request
    /// routed to this instance, across all its models. Omitted ⇒ no global limit. See [`RateLimitConfig`].
    #[serde(default)]
    pub limits: Option<RateLimitConfig>,
    /// Per-model rate limits, keyed by the **upstream** model id (the id this provider sees, i.e. a
    /// route target's `model`, not the consumer's logical model). A request must pass *both* the
    /// provider-global [`Self::limits`] *and* the matching per-model entry (if any) — they compose, the
    /// stricter binds. A model absent from this map is governed by the global limit alone. Empty ⇒ no
    /// per-model limits.
    #[serde(default)]
    pub model_limits: HashMap<String, RateLimitConfig>,
    /// Upstream OAuth 2: authenticate to this provider with short-lived access tokens minted from
    /// these client settings instead of the static `credential`. Only kinds whose upstream accepts
    /// OAuth 2 tokens allow it (the binary refuses the rest at startup). See [`ProviderOAuthConfig`].
    #[serde(default)]
    pub oauth: Option<ProviderOAuthConfig>,
}

/// `[providers.oauth]`: how a provider instance obtains upstream OAuth 2 access tokens. Pure data;
/// the token request and the token cache live in the providers crate (principle 2), and the core
/// only carries the resolved settings to the provider through `ProviderCx`.
///
/// ```toml
/// [providers.oauth]
/// grant = "client_credentials"          # | "refresh_token" | "jwt_bearer"
/// token_url = "https://login.example.com/oauth2/token"   # optional when the kind has a default
/// client_id = "env:CLIENT_ID"
/// client_secret = "env:CLIENT_SECRET"
/// scope = "api://upstream/.default"     # optional when the kind has a default
/// ```
///
/// A JSON credentials file (`credentials_file`, the common `service_account` / `authorized_user` key
/// file format) can stand in for the grant fields; the providers crate reads it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderOAuthConfig {
    /// The grant. May be omitted only when `credentials_file` is set (the file's `type` decides).
    #[serde(default)]
    pub grant: Option<OAuthGrantKind>,
    /// Token endpoint. Omitted ⇒ the provider kind's default, or the credentials file's `token_uri`.
    #[serde(default)]
    pub token_url: Option<String>,
    /// OAuth client id. `env:VAR` indirection applies.
    #[serde(default)]
    pub client_id: Option<Secret>,
    /// OAuth client secret. `env:VAR` indirection applies.
    #[serde(default)]
    pub client_secret: Option<Secret>,
    /// Long-lived refresh token for the `refresh_token` grant. `env:VAR` indirection applies. A
    /// rotated refresh token returned by the token endpoint replaces it in memory.
    #[serde(default)]
    pub refresh_token: Option<Secret>,
    /// `jwt_bearer`: the assertion issuer (`iss`), e.g. a service account's email.
    #[serde(default)]
    pub issuer: Option<String>,
    /// `jwt_bearer`: the assertion subject (`sub`) for delegated access. Omitted ⇒ no `sub` claim.
    #[serde(default)]
    pub subject: Option<String>,
    /// `jwt_bearer`: the PEM RSA private key that signs the assertion (RS256). `env:VAR` applies.
    #[serde(default)]
    pub private_key: Option<Secret>,
    /// `jwt_bearer`: the assertion's `kid` header.
    #[serde(default)]
    pub key_id: Option<String>,
    /// Workload identity federation: an external identity token, sent as the `jwt_bearer` assertion
    /// or the `token_exchange` subject token. `env:VAR` indirection applies.
    #[serde(default)]
    pub subject_token: Option<Secret>,
    /// Workload identity federation: a file holding the external identity token (a projected
    /// Kubernetes service-account token, a CI OIDC token), re-read on every token request.
    #[serde(default)]
    pub subject_token_file: Option<String>,
    /// `token_exchange`: the subject token type, `"jwt"` (default), `"id_token"`, or a full RFC 8693
    /// URN.
    #[serde(default)]
    pub subject_token_type: Option<String>,
    /// Extra token-request fields sent as given, e.g. `federation_rule_id` and `organization_id`.
    /// `env:VAR` indirection applies to the values.
    #[serde(default)]
    pub extra_params: std::collections::BTreeMap<String, Secret>,
    /// Token-request body encoding: `"form"` or `"json"`. Omitted ⇒ the provider kind's default,
    /// else `"form"`.
    #[serde(default)]
    pub request_format: Option<OAuthRequestFormatKind>,
    /// Path to a JSON credentials file (`service_account` or `authorized_user` key file format), read
    /// on each token request so a rotated file takes effect at the next refresh.
    #[serde(default)]
    pub credentials_file: Option<String>,
    /// Space-separated scopes. Omitted ⇒ the provider kind's default (if any).
    #[serde(default)]
    pub scope: Option<String>,
    /// Extra `audience` parameter on the token request (Auth0 and similar).
    #[serde(default)]
    pub audience: Option<String>,
    /// RFC 8707 `resource` parameter on the token request.
    #[serde(default)]
    pub resource: Option<String>,
    /// How the client authenticates to the token endpoint: `"basic"` (HTTP Basic) or `"post"` (form
    /// fields). Omitted ⇒ the provider kind's default, else `"basic"`.
    #[serde(default)]
    pub client_auth: Option<OAuthClientAuthKind>,
    /// Refresh this many seconds before the access token expires (default 300).
    #[serde(default = "default_oauth_refresh_skew_secs")]
    pub refresh_skew_secs: u64,
    /// Mint the subject token from llmleaf's own `[issuer]`: llmleaf is the identity provider the
    /// upstream federates with. Each consumer key gets its own identity token (`sub =
    /// "llmleaf:key:<key id>"`) and its own upstream access token.
    #[serde(default)]
    pub self_issued: bool,
    /// `self_issued`: the identity token's `aud` claim. Omitted ⇒ no `aud`.
    #[serde(default)]
    pub self_issued_audience: Option<String>,
    /// `self_issued`: token-request fields per consumer key (a federation rule or service account per
    /// team). The first entry whose `keys` match wins and layers over `extra_params`.
    #[serde(default)]
    pub key_params: Vec<OAuthKeyParamsConfig>,
}

/// `[[providers.oauth.key_params]]`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OAuthKeyParamsConfig {
    /// Consumer key display ids; a trailing `*` matches by prefix (`"team-a-*"`).
    pub keys: Vec<String>,
    /// Token-request fields for those keys. `env:VAR` indirection applies.
    pub extra_params: std::collections::BTreeMap<String, Secret>,
}

/// `[issuer]`: llmleaf as its own identity provider. llmleaf signs short-lived identity tokens for
/// `[providers.oauth] self_issued = true` instances and trades them upstream (workload identity
/// federation), so no upstream API key is stored anywhere. The upstream learns the public key either
/// from an uploaded JWKS (`llmleaf issuer-jwks` prints it) or, with `serve_discovery`, from the
/// OIDC discovery document and JWKS llmleaf serves under the issuer URL.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IssuerConfig {
    /// The `iss` claim, registered as the issuer URL upstream. With `serve_discovery` it must be the
    /// public HTTPS URL this node is reached at (path allowed).
    pub issuer: String,
    /// PEM private key, RSA (RS256) or P-256 (ES256). `env:VAR` indirection applies.
    #[serde(default)]
    pub signing_key: Option<Secret>,
    /// Path to the PEM private key, read at startup.
    #[serde(default)]
    pub signing_key_file: Option<String>,
    /// The `kid` header. Omitted ⇒ the key's RFC 7638 SHA-256 thumbprint.
    #[serde(default)]
    pub key_id: Option<String>,
    /// Lifetime of each identity token in seconds (default 1800). Some upstreams cap the access
    /// token they mint at a multiple of the identity token's remaining lifetime; 1800 leaves room
    /// for a one-hour upstream token there.
    #[serde(default = "default_issuer_token_lifetime_secs")]
    pub token_lifetime_secs: u64,
    /// Serve `<issuer path>/.well-known/openid-configuration` and `/.well-known/jwks.json`
    /// (unauthenticated, public keys only), so the upstream fetches and refreshes the keys itself.
    #[serde(default)]
    pub serve_discovery: bool,
    /// Further public JWKs to publish beside the signing key (a key being rotated in or out).
    #[serde(default)]
    pub extra_jwks: Vec<serde_json::Value>,
}

fn default_issuer_token_lifetime_secs() -> u64 {
    1800
}

impl IssuerConfig {
    /// Structural checks that need no crypto; the key itself is parsed by `crate::issuer`.
    pub fn validate(&self) -> Result<(), String> {
        let scheme_ok = self.issuer.starts_with("https://")
            || (!self.serve_discovery && self.issuer.starts_with("http://"));
        if !scheme_ok {
            return Err(format!(
                "issuer '{}' must be an https URL{}",
                self.issuer,
                if self.serve_discovery {
                    " when serve_discovery is on"
                } else {
                    " (or http)"
                }
            ));
        }
        if self.issuer.contains(['?', '#']) {
            return Err("issuer may not carry a query or fragment".into());
        }
        match (&self.signing_key, &self.signing_key_file) {
            (Some(_), Some(_)) => {
                return Err("set signing_key or signing_key_file, not both".into());
            }
            (None, None) => return Err("set signing_key or signing_key_file".into()),
            _ => {}
        }
        if !(60..=86_400).contains(&self.token_lifetime_secs) {
            return Err("token_lifetime_secs must be between 60 and 86400".into());
        }
        if let Some(i) = self.extra_jwks.iter().position(|k| {
            !k.get("kty").is_some_and(serde_json::Value::is_string) || k.get("d").is_some()
        }) {
            return Err(format!(
                "extra_jwks[{i}] must be a public JWK object (a `kty` and no private `d`)"
            ));
        }
        Ok(())
    }

    /// The PEM signing key, from `signing_key` or `signing_key_file`.
    pub fn signing_key_pem(&self) -> Result<String, String> {
        let pem = match (&self.signing_key, &self.signing_key_file) {
            (Some(secret), _) => secret
                .resolve()
                .ok_or("signing_key is empty (is its environment variable set?)")?,
            (None, Some(path)) => std::fs::read_to_string(path)
                .map_err(|e| format!("reading signing_key_file '{path}': {e}"))?,
            (None, None) => return Err("set signing_key or signing_key_file".into()),
        };
        // A PEM pasted into an env var often arrives with literal `\n` escapes.
        Ok(pem.trim().replace("\\n", "\n"))
    }
}

/// `[providers.oauth].grant`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OAuthGrantKind {
    ClientCredentials,
    RefreshToken,
    JwtBearer,
    TokenExchange,
}

/// `[providers.oauth].request_format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OAuthRequestFormatKind {
    Form,
    Json,
}

/// Token-request fields llmleaf sets itself; `extra_params` may not override them.
const RESERVED_OAUTH_PARAMS: &[&str] = &[
    "grant_type",
    "assertion",
    "subject_token",
    "subject_token_type",
    "client_id",
    "client_secret",
    "refresh_token",
    "scope",
    "audience",
    "resource",
];

/// `[providers.oauth].client_auth`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OAuthClientAuthKind {
    Basic,
    Post,
}

impl ProviderOAuthConfig {
    /// Check that the grant is named (or implied by a credentials file) and that its required fields
    /// are present. Runs at config load and on every pulled topology provider.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(url) = &self.token_url {
            if !(url.starts_with("https://") || url.starts_with("http://")) {
                return Err(format!("token_url '{url}' must be an http(s) URL"));
            }
        }
        if let Some(key) = self
            .extra_params
            .keys()
            .find(|k| RESERVED_OAUTH_PARAMS.contains(&k.as_str()))
        {
            return Err(format!(
                "extra_params may not set `{key}`; use the dedicated field"
            ));
        }
        for (i, entry) in self.key_params.iter().enumerate() {
            if entry.keys.is_empty() {
                return Err(format!("key_params[{i}].keys is empty"));
            }
            if let Some(key) = entry
                .extra_params
                .keys()
                .find(|k| RESERVED_OAUTH_PARAMS.contains(&k.as_str()))
            {
                return Err(format!(
                    "key_params[{i}].extra_params may not set `{key}`; use the dedicated field"
                ));
            }
        }
        if !self.self_issued {
            if self.self_issued_audience.is_some() {
                return Err("self_issued_audience needs self_issued = true".into());
            }
            if !self.key_params.is_empty() {
                return Err(
                    "key_params needs self_issued = true (tokens are minted per key)".into(),
                );
            }
        } else {
            let clashing = [
                ("subject_token", self.subject_token.is_some()),
                ("subject_token_file", self.subject_token_file.is_some()),
                ("private_key", self.private_key.is_some()),
                ("issuer", self.issuer.is_some()),
                ("credentials_file", self.credentials_file.is_some()),
            ];
            if let Some((field, _)) = clashing.iter().find(|(_, set)| *set) {
                return Err(format!(
                    "self_issued mints the subject token from [issuer]; remove `{field}`"
                ));
            }
        }
        let has_subject =
            self.self_issued || self.subject_token.is_some() || self.subject_token_file.is_some();
        if self.subject_token.is_some() && self.subject_token_file.is_some() {
            return Err("set `subject_token` or `subject_token_file`, not both".into());
        }
        if has_subject
            && !matches!(
                self.grant,
                Some(OAuthGrantKind::JwtBearer | OAuthGrantKind::TokenExchange)
            )
        {
            return Err(
                "a subject token is used only by the jwt_bearer and token_exchange grants".into(),
            );
        }
        if self.subject_token_type.is_some() && self.grant != Some(OAuthGrantKind::TokenExchange) {
            return Err("subject_token_type applies only to the token_exchange grant".into());
        }
        if self.credentials_file.is_some() {
            // The file carries the grant's credentials; a second source would leave it ambiguous
            // which one is used.
            let clashing = [
                ("client_secret", self.client_secret.is_some()),
                ("refresh_token", self.refresh_token.is_some()),
                ("issuer", self.issuer.is_some()),
                ("private_key", self.private_key.is_some()),
                ("key_id", self.key_id.is_some()),
                ("subject_token", self.subject_token.is_some()),
                ("subject_token_file", self.subject_token_file.is_some()),
            ];
            if let Some((field, _)) = clashing.iter().find(|(_, set)| *set) {
                return Err(format!(
                    "credentials_file supplies the grant credentials; remove `{field}`"
                ));
            }
            if self.grant == Some(OAuthGrantKind::ClientCredentials) {
                return Err(
                    "credentials_file runs the jwt_bearer or refresh_token grant, not \
                     client_credentials"
                        .into(),
                );
            }
            return Ok(());
        }
        let missing = |field: &str| Err(format!("grant needs `{field}`"));
        match self.grant {
            None => Err(
                "set `grant` (client_credentials, refresh_token, jwt_bearer, or \
                 token_exchange) or `credentials_file`"
                    .into(),
            ),
            Some(OAuthGrantKind::TokenExchange) => {
                if !has_subject {
                    return missing("subject_token, subject_token_file, or self_issued");
                }
                Ok(())
            }
            Some(OAuthGrantKind::JwtBearer) if has_subject => {
                if self.private_key.is_some() {
                    return Err("jwt_bearer takes a subject token or a private_key to sign \
                                one, not both"
                        .into());
                }
                Ok(())
            }
            Some(OAuthGrantKind::ClientCredentials) => {
                if self.client_id.is_none() {
                    return missing("client_id");
                }
                if self.client_secret.is_none() {
                    return missing("client_secret");
                }
                Ok(())
            }
            Some(OAuthGrantKind::RefreshToken) => {
                if self.refresh_token.is_none() {
                    return missing("refresh_token");
                }
                Ok(())
            }
            Some(OAuthGrantKind::JwtBearer) => {
                if self.issuer.is_none() {
                    return missing("issuer (or subject_token / subject_token_file)");
                }
                if self.private_key.is_none() {
                    return missing("private_key");
                }
                Ok(())
            }
        }
    }

    /// Read every `env:` reference and hand back the provider-facing settings. An unset variable
    /// leaves its field empty; the token request then fails with a message naming the field.
    ///
    /// `provider` is the instance's config name and `issuer` llmleaf's resolved `[issuer]`, both used
    /// only by `self_issued`. Without an issuer a `self_issued` block resolves with no subject token
    /// source, so its token requests fail; config load and topology install reject that case first.
    pub fn resolve(
        &self,
        provider: &str,
        issuer: Option<&std::sync::Arc<llmleaf_provider::IssuerKey>>,
    ) -> llmleaf_provider::OAuthClientConfig {
        use llmleaf_provider::{OAuthClientAuth, OAuthGrant};
        let secret = |s: &Option<Secret>| s.as_ref().and_then(Secret::resolve);
        let params = |m: &std::collections::BTreeMap<String, Secret>| {
            m.iter()
                .filter_map(|(k, v)| v.resolve().map(|v| (k.clone(), v)))
                .collect::<Vec<_>>()
        };
        let self_issued =
            issuer
                .filter(|_| self.self_issued)
                .map(|issuer| llmleaf_provider::SelfIssued {
                    issuer: issuer.clone(),
                    provider: provider.to_string(),
                    audience: self.self_issued_audience.clone(),
                    key_params: self
                        .key_params
                        .iter()
                        .map(|e| llmleaf_provider::OAuthKeyParams {
                            keys: e.keys.clone(),
                            extra_params: params(&e.extra_params),
                        })
                        .collect(),
                });
        llmleaf_provider::OAuthClientConfig {
            self_issued,
            grant: self.grant.map(|g| match g {
                OAuthGrantKind::ClientCredentials => OAuthGrant::ClientCredentials,
                OAuthGrantKind::RefreshToken => OAuthGrant::RefreshToken,
                OAuthGrantKind::JwtBearer => OAuthGrant::JwtBearer,
                OAuthGrantKind::TokenExchange => OAuthGrant::TokenExchange,
            }),
            token_url: self.token_url.clone(),
            client_id: secret(&self.client_id),
            client_secret: secret(&self.client_secret),
            refresh_token: secret(&self.refresh_token),
            issuer: self.issuer.clone(),
            subject: self.subject.clone(),
            private_key: secret(&self.private_key),
            key_id: self.key_id.clone(),
            subject_token: secret(&self.subject_token),
            subject_token_file: self.subject_token_file.clone(),
            subject_token_type: self.subject_token_type.clone(),
            extra_params: params(&self.extra_params),
            request_format: self.request_format.map(|f| match f {
                OAuthRequestFormatKind::Form => llmleaf_provider::OAuthRequestFormat::Form,
                OAuthRequestFormatKind::Json => llmleaf_provider::OAuthRequestFormat::Json,
            }),
            credentials_file: self.credentials_file.clone(),
            scope: self.scope.clone(),
            audience: self.audience.clone(),
            resource: self.resource.clone(),
            client_auth: self.client_auth.map(|a| match a {
                OAuthClientAuthKind::Basic => OAuthClientAuth::Basic,
                OAuthClientAuthKind::Post => OAuthClientAuth::Post,
            }),
            refresh_skew_secs: self.refresh_skew_secs,
        }
    }
}

fn default_oauth_refresh_skew_secs() -> u64 {
    300
}

/// Node-local rate limits for one scope (a provider instance, or one of its models). Each dimension is
/// independently optional; an omitted dimension is unlimited. This is *flow control toward the upstream*
/// — the same node-local HA family as `fallback_cooldown_secs` (principles 8 and 9), NOT per-key usage
/// accounting (principle 5, which the pulled `[control.limits]` verdicts own). Enforcement is a fast,
/// allocation-free local check on the hot path (principle 1); it never counts usage for billing.
///
/// **Multi-node (principle 9):** every node enforces its *own* slice with no cross-node coordination, so
/// a cluster-wide cap should be divided by the node count (or treated as approximate) — exactly like the
/// node-local cooldown.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RateLimitConfig {
    /// Max requests per minute (a token bucket whose burst capacity is this value). Omitted ⇒ unlimited.
    #[serde(default)]
    pub requests_per_min: Option<u64>,
    /// Max provider-reported tokens per minute (a token bucket). Debited when usage is observed — token
    /// cost is not known at admission — so a burst may overshoot and then throttle until the bucket
    /// refills. Omitted ⇒ unlimited.
    #[serde(default)]
    pub tokens_per_min: Option<u64>,
    /// Max simultaneous in-flight requests (a semaphore). A permit is held for the life of the request's
    /// stream and released when it ends. Omitted ⇒ unlimited.
    #[serde(default)]
    pub max_concurrent: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteConfig {
    /// The logical model id consumers request.
    pub model: String,
    /// Ordered list of provider targets. Order *is* the fallback chain (principle 8).
    pub targets: Vec<Target>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    /// Provider instance name (matches a [`ProviderConfig::name`]).
    pub provider: String,
    /// Upstream model id. Defaults to the route's logical model when omitted.
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeyConfig {
    /// Stable, non-secret key identifier — the `key-id` half of the consumer token and the log-safe id
    /// the core stamps onto every event for this key. Consumers present `Authorization: Bearer
    /// <base64(id:password)>`; the core decodes it, looks the key up by `id`, and verifies the password
    /// against [`KeyConfig::pw_hash`]. (HTTP-Basic shape: the split is on the first `:`, so `id` cannot
    /// contain a colon but the password may.)
    pub id: String,
    /// The key's password, **hashed** — never the plaintext. A standard Unix/crypt(3) MCF string, e.g.
    /// bcrypt from `htpasswd -bnBC 12 <id> <password>` (`$2y$…`), or a `$1$`/`$5$`/`$6$` shadow hash.
    /// Supports `env:VAR` indirection; a key whose `env:` var is unset is skipped at load.
    pub pw_hash: Secret,
    /// Optional human-friendly label. Defaults to [`KeyConfig::id`] when omitted.
    #[serde(default)]
    pub name: Option<String>,
    /// Static model allow-list. `None` ⇒ all models this node routes; a list containing a bare
    /// `"*"` means the same (the OAuth role-mapping convention). Entries may use `*` as a wildcard
    /// matching any run of characters — `"gpt-*"`, `"openrouter/openai/*"` — alongside exact ids.
    /// A gatekeeper verdict can further restrict at runtime, but never widen past this base.
    #[serde(default)]
    pub allowed_models: Option<Vec<String>>,
}

/// OAuth2 resource-server config: validate consumer-presented JWT access tokens against an identity
/// provider's signing keys (JWKS), authorize models by mapping a roles/groups claim to model sets, and
/// optionally confirm liveness via RFC 7662 introspection. A second, *additive* consumer-auth scheme
/// beside `[[keys]]` — a bearer that is a JWT (three dot-separated segments) is validated here;
/// anything else falls through to the static key store.
///
/// Like keys, this is base authentication config (principle 6): an inline `jwks` makes the JWT path
/// fully operable from the config file alone; naming a `jwks_uri` lets the control plane refresh the
/// signing keys on an interval (analogous to `[[keys]]` seeding the roster that `[control.identity]`
/// refreshes).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OAuthConfig {
    /// Expected `iss` claim; also the OIDC discovery base (`<issuer>/.well-known/openid-configuration`)
    /// the control plane uses to find `jwks_uri`/introspection when those are not given explicitly.
    pub issuer: String,
    /// Accepted `aud` claim values. A token whose audience matches none is rejected.
    pub audience: Vec<String>,
    /// Explicit JWKS endpoint. `None` ⇒ the control plane discovers it from `issuer`.
    #[serde(default)]
    pub jwks_uri: Option<String>,
    /// Inline JWKS (RFC 7517 `{"keys":[...]}`): the config-base signing keys, so the JWT path works with
    /// no control plane (principle 6). A configured `jwks_uri` pull replaces this set at runtime.
    #[serde(default)]
    pub jwks: Option<Value>,
    /// Allowed signing algorithms (allow-list). Defaults to `["RS256","ES256"]`. `none`/HS* are refused.
    #[serde(default = "default_oauth_algorithms")]
    pub algorithms: Vec<String>,
    /// Claim whose value names the caller. The log-safe identity (the `KeyId` stamped on events, and
    /// the id limiter verdicts and `key_params` address) is `"oauth:" + value`, so it can never alias a
    /// `[[keys]]` id or name (those may not contain `:`). An empty value, or one with control bytes,
    /// is rejected. Default `sub`.
    #[serde(default = "default_identity_claim")]
    pub identity_claim: String,
    /// Claim holding the caller's roles/groups (a JSON array of strings, or a space-delimited string).
    /// Default `roles`.
    #[serde(default = "default_roles_claim")]
    pub roles_claim: String,
    /// Role/group → allowed models. A token's allowed set is the union over its roles. A role mapped to
    /// `["*"]` grants every model the node routes; entries may use `*` as a wildcard (`"gpt-*"`,
    /// `"openrouter/openai/*"`); a token bearing no mapped role can use no model.
    #[serde(default)]
    pub role_models: HashMap<String, Vec<String>>,
    /// JWKS refresh interval (seconds) for the control-plane pull. The first pull primes before the
    /// listener opens (fail-closed cold start).
    #[serde(default = "default_jwks_refresh_secs")]
    pub jwks_refresh_secs: u64,
    /// Per JWKS-fetch timeout, ms.
    #[serde(default = "default_pull_timeout_ms")]
    pub timeout_ms: u64,
    /// Cold-start posture when the JWKS pull is unreachable and no inline `jwks` seeded the cache: like
    /// identity, FAILS CLOSED by default (an empty key set validates nothing, so it admits no one).
    #[serde(default = "default_on_error_deny")]
    pub on_error: OnError,
    /// Optional RFC 7662 token introspection (revocation). Omitted ⇒ liveness rests on the JWT `exp`.
    #[serde(default)]
    pub introspection: Option<IntrospectionConfig>,
    /// Clock-skew leeway (seconds) on the `exp` and `nbf` checks. Default 0: a token stops working the
    /// second it expires. Raise it only to absorb known clock drift between the IdP and this node.
    #[serde(default)]
    pub leeway_secs: u64,
}

/// RFC 7662 token introspection: POST the access token to the IdP and trust its `active` answer, cached
/// per token for `cache_ttl_secs` so the hot path is not a network round-trip per request.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntrospectionConfig {
    /// Introspection endpoint. Required.
    pub url: String,
    /// Credential for the introspection call (the resource server's client secret / bearer). `env:`
    /// indirection supported.
    #[serde(default)]
    pub credential: Option<Secret>,
    /// How long an `active` result is trusted before re-introspecting, seconds.
    #[serde(default = "default_introspect_cache_ttl_secs")]
    pub cache_ttl_secs: u64,
    /// Per-call timeout, ms.
    #[serde(default = "default_pull_timeout_ms")]
    pub timeout_ms: u64,
}

/// Outbound control-plane integration (SOUL.md principle 5, inverted model). Every sub-table is
/// independently optional: omit one ⇒ that hook is disabled ⇒ the core falls back to the config base
/// ([`Config::keys`]) alone, so config-only operation stays fully possible (principle 6). The core
/// PULLS identity and limits on an interval and caches them node-locally (principle 9: each node holds
/// its own derived state, dropped freely, rebuilt on demand); it PUSHES usage out async and never
/// waits on it; it optionally calls one SYNC intercept hook in-flight (the single sanctioned hot-path
/// insertion, principle 1).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ControlConfig {
    /// Named, reusable outbound auth schemes. Each entry carries a stable `id`; any sub-table below
    /// attaches one with `auth = "<id>"`, so a credential is defined *once* here and shared across
    /// identity/limits/usage/intercept rather than repeated inline. Two schemes (see [`AuthScheme`]):
    /// a standard HTTP `bearer` (`Authorization: Bearer <token>`) or a custom `header`
    /// (`<name>: <value>`). Empty ⇒ sub-tables fall back to their inline `credential` (a bare bearer).
    /// A sub-table may set `auth` *or* `credential`, never both (rejected at load).
    pub auth: Vec<AuthConfig>,
    /// Key identity source (who exists, password hash, base allow-list). Disabled when omitted ⇒ keys
    /// come only from file `[[keys]]`. This is *authentication*: a control-plane blip would admit
    /// unknown callers, so a cold cache FAILS CLOSED by default (`on_error = "deny"`), unlike limits.
    pub identity: Option<IdentitySource>,
    /// Verdict/limits source (the mutable overlay: block, suspend, narrow models). Disabled when
    /// omitted ⇒ every authenticated key runs with an empty verdict. This is *policy on an
    /// already-authenticated key*, so it FAILS OPEN by default (`on_error = "allow"`): a blip keeps the
    /// last-good verdicts serving (principle 8).
    pub limits: Option<LimitsSource>,
    /// Dynamic topology source: provider instances + routes the control plane layers on top of the
    /// file base. Disabled when omitted ⇒ the file `[[providers]]`/`[[routes]]` are the whole topology.
    /// Each pull is *diffed* against the previously installed layer — new entries are added, vanished
    /// ones removed (their node-local state cleaned up), changed ones rebuilt — while untouched
    /// providers keep their live rate buckets and cooldowns. Fails OPEN: a failed pull keeps the
    /// last-good layer (principle 8); the file base is never touched (principle 6).
    pub topology: Option<TopologySource>,
    /// Usage/lifecycle push sink. Disabled when omitted ⇒ events are emitted to the in-process bus and
    /// dropped with no subscriber, exactly as today. Async, batched, never back-pressures the hot path.
    pub usage: Option<UsageSink>,
    /// In-flight sync intercept hook. Disabled when omitted (or with no `phases`) ⇒ no payload is ever
    /// shipped off-node on the hot path. Opt-in per route/key; the operator pays its latency knowingly.
    pub intercept: Option<InterceptHook>,
}

impl ControlConfig {
    /// Post-parse integrity check ([`Config::from_toml_str`] runs it): `[[control.auth]]` ids are
    /// unique, and every sub-table's `auth = "<id>"` reference names a defined id and does not also set
    /// an inline `credential` (the two are mutually exclusive — pick the central reference or the
    /// inline shorthand, not both).
    fn validate(&self) -> Result<(), ConfigError> {
        // Response-phase screening is not wired into the engine. Accepting the phase would let an
        // operator believe responses are screened while none are; refuse it at load instead.
        if self
            .intercept
            .as_ref()
            .is_some_and(|h| h.phases.contains(&InterceptPhase::Response))
        {
            return Err(ConfigError::Invalid(
                "[control.intercept] phases = [\"response\"] is not supported yet: only \"request\" \
                 screening is implemented"
                    .to_string(),
            ));
        }
        let mut seen = HashSet::with_capacity(self.auth.len());
        for a in &self.auth {
            if a.id.trim().is_empty() {
                return Err(ConfigError::Invalid(
                    "a [[control.auth]] entry has an empty `id`".to_string(),
                ));
            }
            if !seen.insert(a.id.as_str()) {
                return Err(ConfigError::Invalid(format!(
                    "duplicate [[control.auth]] id `{}`",
                    a.id
                )));
            }
            // A custom header name must be a legal HTTP field-name; otherwise reqwest rejects it only at
            // send time, so every outbound control call would fail silently. Catch the typo at load.
            if let AuthScheme::Header { header, .. } = &a.scheme {
                if !is_valid_header_name(header) {
                    return Err(ConfigError::Invalid(format!(
                        "[[control.auth]] id `{}` has invalid header name `{header}` (must be a \
                         non-empty HTTP token: letters, digits, and any of !#$%&'*+-.^_`|~)",
                        a.id
                    )));
                }
            }
        }
        // (sub-table label, its `auth` reference, whether it also set an inline `credential`).
        let refs = [
            (
                "control.identity",
                self.identity.as_ref().and_then(|s| s.auth.as_deref()),
                self.identity
                    .as_ref()
                    .is_some_and(|s| s.credential.is_some()),
            ),
            (
                "control.limits",
                self.limits.as_ref().and_then(|s| s.auth.as_deref()),
                self.limits.as_ref().is_some_and(|s| s.credential.is_some()),
            ),
            (
                "control.topology",
                self.topology.as_ref().and_then(|s| s.auth.as_deref()),
                self.topology
                    .as_ref()
                    .is_some_and(|s| s.credential.is_some()),
            ),
            (
                "control.usage",
                self.usage.as_ref().and_then(|s| s.auth.as_deref()),
                self.usage.as_ref().is_some_and(|s| s.credential.is_some()),
            ),
            (
                "control.intercept",
                self.intercept.as_ref().and_then(|s| s.auth.as_deref()),
                self.intercept
                    .as_ref()
                    .is_some_and(|s| s.credential.is_some()),
            ),
        ];
        for (label, reference, has_credential) in refs {
            let Some(id) = reference else { continue };
            if has_credential {
                return Err(ConfigError::Invalid(format!(
                    "[{label}] sets both `auth` and `credential`; use one"
                )));
            }
            if !self.auth.iter().any(|a| a.id == id) {
                return Err(ConfigError::Invalid(format!(
                    "[{label}] references unknown auth id `{id}` — define it in [[control.auth]]"
                )));
            }
        }
        Ok(())
    }

    /// The resolved auth a sub-table should attach to its outbound calls: the scheme named by its
    /// `auth = "<id>"` reference (looked up in [`ControlConfig::auth`]) when set, otherwise its inline
    /// `credential` as a bare bearer. `env:VAR` indirection is applied. `None` ⇒ no auth header.
    ///
    /// Callers (in `llmleaf-control`) attach the result to the HTTP request — the core itself stays
    /// HTTP-client-free (principle 2). References are assumed valid: [`ControlConfig::validate`] (run at
    /// load) already rejected dangling ids and the `auth`+`credential` both-set case, so a `None` from a
    /// set reference means only that an `env:` var resolved to nothing.
    pub fn resolve_auth(
        &self,
        reference: Option<&str>,
        fallback: Option<&Secret>,
    ) -> Option<ResolvedAuth> {
        match reference {
            Some(id) => self
                .auth
                .iter()
                .find(|a| a.id == id)
                .and_then(|a| a.scheme.resolve()),
            None => fallback.and_then(Secret::resolve).map(ResolvedAuth::Bearer),
        }
    }
}

/// A named, reusable control-plane auth scheme. Defined once in `[[control.auth]]`, referenced by
/// `auth = "<id>"` from any `[control.*]` sub-table so the same credential is shared, not repeated.
#[derive(Debug, Clone, Deserialize)]
pub struct AuthConfig {
    /// Stable identifier a sub-table references via `auth = "<id>"`. Unique within `[[control.auth]]`.
    pub id: String,
    /// How the credential is presented on the wire (`kind = "bearer"` | `"header"`).
    #[serde(flatten)]
    pub scheme: AuthScheme,
}

/// The wire form of a control-plane credential. `kind = "bearer"` ⇒ `Authorization: Bearer <token>`
/// (the conventional HTTP bearer); `kind = "header"` ⇒ an arbitrary `<header>: <value>` for control
/// planes that authenticate on a custom header (e.g. `X-API-Key`). Both resolve `env:VAR` indirection.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum AuthScheme {
    /// Standard HTTP bearer auth.
    Bearer {
        /// The bearer token. `env:VAR` indirection supported.
        token: Secret,
    },
    /// A custom header carrying the credential, e.g. `X-API-Key: <value>`.
    Header {
        /// The header name (e.g. `X-API-Key`).
        header: String,
        /// The header value. `env:VAR` indirection supported.
        value: Secret,
    },
}

impl AuthScheme {
    /// Resolve `env:VAR` indirection into a concrete, ready-to-attach [`ResolvedAuth`]. `None` when the
    /// underlying secret's `env:` var is unset (the credential is simply absent, like an unset key).
    fn resolve(&self) -> Option<ResolvedAuth> {
        match self {
            AuthScheme::Bearer { token } => token.resolve().map(ResolvedAuth::Bearer),
            AuthScheme::Header { header, value } => {
                value.resolve().map(|value| ResolvedAuth::Header {
                    name: header.clone(),
                    value,
                })
            }
        }
    }
}

/// A control-plane auth resolved to concrete strings (env indirection applied), ready for the outbound
/// HTTP client to attach. Produced by [`ControlConfig::resolve_auth`]; attached in `llmleaf-control`
/// (the core stays HTTP-client-free — principle 2).
#[derive(Clone, PartialEq, Eq)]
pub enum ResolvedAuth {
    /// `Authorization: Bearer <token>`.
    Bearer(String),
    /// A custom header: `<name>: <value>`.
    Header { name: String, value: String },
}

// Never print a resolved credential's contents — mirrors [`Secret`]'s redacting `Debug`. The header
// *name* is not secret (it's a fixed identifier like `X-API-Key`); the bearer token and header value
// are. Guards the secret-redaction invariant against a future `?`-format of any struct holding this.
impl std::fmt::Debug for ResolvedAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ResolvedAuth::Bearer(_) => f.write_str("Bearer(****)"),
            ResolvedAuth::Header { name, .. } => {
                write!(f, "Header {{ name: {name:?}, value: **** }}")
            }
        }
    }
}

/// Whether a hook lets traffic through or refuses it when the control API is unreachable or errors.
/// Per-hook, with security-appropriate defaults (identity ⇒ [`OnError::Deny`], everything else ⇒
/// [`OnError::Allow`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnError {
    /// Fail toward availability (principle 8): keep the last-good cache and admit. The default for
    /// limits and intercept.
    Allow,
    /// Fail closed: refuse. The default for identity — a cold cache here is an unauthenticated request.
    Deny,
}

/// PULL: key identity. Polled every `refresh_secs`; the response replaces the node-local identity
/// cache (a snapshot swap, principle 9). A failed poll retains the last-good cache.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdentitySource {
    /// Endpoint the core GETs the key roster from. Required.
    pub url: String,
    /// Inline bearer credential sent as `Authorization: Bearer <secret>`. `env:VAR` indirection
    /// supported. The shorthand for the common case; for a shared or custom-header scheme set `auth`
    /// instead (the two are mutually exclusive).
    #[serde(default)]
    pub credential: Option<Secret>,
    /// Reference a central `[[control.auth]]` entry by its `id`, instead of an inline `credential`.
    /// Lets several sub-tables share one bearer/custom-header scheme. Mutually exclusive with
    /// `credential`; an unknown id is rejected at load.
    #[serde(default)]
    pub auth: Option<String>,
    /// Poll interval, seconds. The first poll runs at startup, before the listener accepts traffic, so a
    /// cold node never serves on an empty identity cache.
    #[serde(default = "default_identity_refresh_secs")]
    pub refresh_secs: u64,
    /// Per-request timeout, ms. A poll that exceeds it counts as a failure (last-good cache retained).
    #[serde(default = "default_pull_timeout_ms")]
    pub timeout_ms: u64,
    /// What an unreachable control API means on *cold start* (no last-good cache yet). FAILS CLOSED by
    /// default: an empty identity cache must reject, never admit. A warm node always serves last-good.
    #[serde(default = "default_on_error_deny")]
    pub on_error: OnError,
}

/// PULL: verdicts/limits. Same shape as identity but fails OPEN by default. Polled every `refresh_secs`;
/// the response replaces the node-local verdict overlay. A key absent from the response carries an empty
/// verdict (no restriction); a verdict only narrows, never widens past the config/identity base.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimitsSource {
    /// Endpoint the core GETs the verdict roster from. Required. May equal `identity.url`.
    pub url: String,
    #[serde(default)]
    pub credential: Option<Secret>,
    /// Reference a central `[[control.auth]]` entry by `id` instead of an inline `credential` (bearer
    /// or custom-header). Mutually exclusive with `credential`.
    #[serde(default)]
    pub auth: Option<String>,
    #[serde(default = "default_limits_refresh_secs")]
    pub refresh_secs: u64,
    #[serde(default = "default_pull_timeout_ms")]
    pub timeout_ms: u64,
    /// Policy on an authenticated key, so FAILS OPEN by default: a blip keeps last-good verdicts (or no
    /// verdict on cold start) rather than blocking paying traffic (principle 8).
    #[serde(default = "default_on_error_allow")]
    pub on_error: OnError,
}

/// PULL: dynamic topology — provider instances + routes. The response carries `{"providers": […],
/// "routes": […]}` in exactly the shapes of the file `[[providers]]`/`[[routes]]`; the core diffs it
/// against the previously pulled layer and reconciles (add / update / remove), never touching the file
/// base. Always fails OPEN — this is availability-additive config, not authentication: a failed pull
/// keeps the last-good dynamic layer, and a cold node simply runs from the file base alone. Note the
/// converse: a *successful* pull with empty lists deliberately removes every dynamic resource (the
/// controller declared none).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TopologySource {
    /// Endpoint the core GETs the topology from. Required.
    pub url: String,
    #[serde(default)]
    pub credential: Option<Secret>,
    /// Reference a central `[[control.auth]]` entry by `id` instead of an inline `credential` (bearer
    /// or custom-header). Mutually exclusive with `credential`.
    #[serde(default)]
    pub auth: Option<String>,
    #[serde(default = "default_topology_refresh_secs")]
    pub refresh_secs: u64,
    #[serde(default = "default_pull_timeout_ms")]
    pub timeout_ms: u64,
}

/// PUSH: usage/lifecycle events. The core batches and POSTs; it never blocks the hot path on the sink.
/// Buffering and payload inclusion are governed by the in-process bus (`server.event_buffer`,
/// `server.include_payloads`) the reporter subscribes to — a full ring drops oldest for a slow sink.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UsageSink {
    /// Endpoint the core POSTs event batches to. Required.
    pub url: String,
    #[serde(default)]
    pub credential: Option<Secret>,
    /// Reference a central `[[control.auth]]` entry by `id` instead of an inline `credential` (bearer
    /// or custom-header). Mutually exclusive with `credential`.
    #[serde(default)]
    pub auth: Option<String>,
    /// Flush a batch at most this often, ms (whichever of `batch_ms`/`batch_max` trips first).
    #[serde(default = "default_batch_ms")]
    pub batch_ms: u64,
    /// Flush early once this many events accrue. Bounds batch size and tail latency to the sink.
    #[serde(default = "default_batch_max")]
    pub batch_max: usize,
    /// Per-flush timeout, ms.
    #[serde(default = "default_push_timeout_ms")]
    pub timeout_ms: u64,
}

/// SYNC: the one configurable hot-path insertion (principle 1, "the single sanctioned insertion is a
/// sync interceptor"). The core POSTs `{phase,key,model,payload}` and waits for `pass|block|rewrite`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InterceptHook {
    /// Endpoint the core POSTs the in-flight payload to. Required.
    pub url: String,
    #[serde(default)]
    pub credential: Option<Secret>,
    /// Reference a central `[[control.auth]]` entry by `id` instead of an inline `credential` (bearer
    /// or custom-header). Mutually exclusive with `credential`.
    #[serde(default)]
    pub auth: Option<String>,
    /// Which phases to intercept. Empty ⇒ the hook never fires (disabled by data). Opt-in is explicit.
    #[serde(default)]
    pub phases: Vec<InterceptPhase>,
    /// Restrict to these key display ids. `None` ⇒ every key (still gated by `phases`). Entries may
    /// use `*` wildcards exactly like `allowed_models` (e.g. `"team-a-*"`, `"oauth:*"`).
    #[serde(default)]
    pub keys: Option<Vec<String>>,
    /// Restrict to these logical models. `None` ⇒ every model. Entries may use `*` wildcards exactly
    /// like `allowed_models` (e.g. `"gem/gemini-2.5-*"`), so a hook can cover what an allow-list grants.
    #[serde(default)]
    pub models: Option<Vec<String>>,
    /// Per-call timeout, ms. The operator pays this latency knowingly. Kept tight by default.
    #[serde(default = "default_intercept_timeout_ms")]
    pub timeout_ms: u64,
    /// A timed-out/unreachable hook FAILS OPEN by default (pass): availability over screening. Set
    /// `deny` for a hard security gate that must never be bypassed by an outage.
    #[serde(default = "default_on_error_allow")]
    pub on_error: OnError,
}

/// When the sync intercept hook fires. Mirrors the lifecycle boundaries the event stream already names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterceptPhase {
    /// Before the request is routed — block or rewrite the inbound payload.
    Request,
    /// After the response collects — block or rewrite the outbound payload.
    Response,
}

fn default_identity_refresh_secs() -> u64 {
    30
}
fn default_limits_refresh_secs() -> u64 {
    5
}
fn default_topology_refresh_secs() -> u64 {
    30
}
fn default_pull_timeout_ms() -> u64 {
    2000
}
fn default_push_timeout_ms() -> u64 {
    5000
}
fn default_intercept_timeout_ms() -> u64 {
    1000
}
fn default_batch_ms() -> u64 {
    1000
}
fn default_batch_max() -> usize {
    256
}
fn default_on_error_allow() -> OnError {
    OnError::Allow
}
fn default_on_error_deny() -> OnError {
    OnError::Deny
}
fn default_oauth_algorithms() -> Vec<String> {
    vec!["RS256".to_string(), "ES256".to_string()]
}
fn default_identity_claim() -> String {
    "sub".to_string()
}
fn default_roles_claim() -> String {
    "roles".to_string()
}
fn default_jwks_refresh_secs() -> u64 {
    3600
}
fn default_introspect_cache_ttl_secs() -> u64 {
    30
}

/// Whether `name` is a valid HTTP field-name (RFC 7230 token): non-empty and every byte a `tchar`.
/// Used to validate a custom-header auth scheme at config load, so a malformed name fails fast rather
/// than erroring on every outbound control request at send time.
fn is_valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}

/// A secret value that is either a literal or an `env:VAR` reference resolved at load time. Keeps
/// real credentials out of the config file when desired. Equality compares the *unresolved* form (the
/// literal or the `env:` reference), never resolved secrets — used only to detect config changes.
#[derive(Clone, PartialEq, Deserialize)]
#[serde(transparent)]
pub struct Secret(String);

impl Secret {
    pub fn new(s: impl Into<String>) -> Self {
        Secret(s.into())
    }

    /// Resolve to the concrete secret. `env:VAR` reads the environment; anything else is literal.
    pub fn resolve(&self) -> Option<String> {
        match self.0.strip_prefix("env:") {
            Some(var) => std::env::var(var).ok(),
            None => Some(self.0.clone()),
        }
    }
}

// Never print a secret's contents.
impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Secret(****)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimal_config_uses_defaults() {
        let cfg = Config::from_toml_str("").unwrap();
        assert_eq!(cfg.server.listen, "127.0.0.1:8080");
        assert!(cfg.providers.is_empty());
    }

    #[test]
    fn response_phase_interception_is_refused_at_load() {
        let toml = r#"
            [control.intercept]
            url = "http://screen.internal/intercept"
            phases = ["request", "response"]
        "#;
        let err = Config::from_toml_str(toml).unwrap_err().to_string();
        assert!(err.contains("response"), "{err}");
        let ok = r#"
            [control.intercept]
            url = "http://screen.internal/intercept"
            phases = ["request"]
        "#;
        assert!(Config::from_toml_str(ok).is_ok());
    }

    #[test]
    fn full_config_round_trips() {
        let toml = r#"
            [server]
            listen = "0.0.0.0:9000"
            admin_token = "env:LLMLEAF_ADMIN"

            [[providers]]
            name = "openai-main"
            kind = "openai"
            endpoint = "https://api.openai.com/v1"
            credential = "env:OPENAI_API_KEY"
            settings = { organization = "org-x" }

            [[routes]]
            model = "gpt-4o"
            targets = [
              { provider = "openai-main", model = "gpt-4o" },
              { provider = "echo" },
            ]

            [[keys]]
            id = "ci"
            pw_hash = "$2y$04$IcVq6nhz5Tf85lBpWclgKeDjWxWMHlIXLE696.T7m9Eg12HekWFJO"
            name = "ci-team"
            allowed_models = ["gpt-4o"]
        "#;
        let cfg = Config::from_toml_str(toml).unwrap();
        assert_eq!(cfg.server.listen, "0.0.0.0:9000");
        assert_eq!(cfg.providers[0].kind, "openai");
        assert_eq!(cfg.routes[0].targets.len(), 2);
        assert_eq!(cfg.routes[0].targets[1].model, None);
        assert_eq!(cfg.keys[0].id, "ci");
        assert_eq!(cfg.keys[0].name.as_deref(), Some("ci-team"));
        assert_eq!(
            cfg.keys[0].pw_hash.resolve().as_deref(),
            Some("$2y$04$IcVq6nhz5Tf85lBpWclgKeDjWxWMHlIXLE696.T7m9Eg12HekWFJO")
        );
    }

    #[test]
    fn provider_rate_limits_parse_with_defaults_and_per_model() {
        let toml = r#"
            [server]
            rate_limit_max_wait_ms = 2000

            [[providers]]
            name = "openai-main"
            kind = "openai"

            [providers.limits]
            requests_per_min = 10000
            tokens_per_min = 2000000
            max_concurrent = 200

            [providers.model_limits."gpt-4o"]
            requests_per_min = 5000
            max_concurrent = 100
        "#;
        let cfg = Config::from_toml_str(toml).unwrap();
        assert_eq!(cfg.server.rate_limit_max_wait_ms, 2000);
        let p = &cfg.providers[0];
        let g = p.limits.as_ref().unwrap();
        assert_eq!(g.requests_per_min, Some(10000));
        assert_eq!(g.tokens_per_min, Some(2000000));
        assert_eq!(g.max_concurrent, Some(200));
        let m = &p.model_limits["gpt-4o"];
        assert_eq!(m.requests_per_min, Some(5000));
        assert_eq!(m.tokens_per_min, None); // omitted dimension ⇒ unlimited
        assert_eq!(m.max_concurrent, Some(100));
    }

    #[test]
    fn provider_without_limits_defaults_to_none() {
        let cfg = Config::from_toml_str(
            r#"
            [[providers]]
            name = "echo"
            kind = "echo"
        "#,
        )
        .unwrap();
        assert!(cfg.providers[0].limits.is_none());
        assert!(cfg.providers[0].model_limits.is_empty());
        // The wait cap has a sane non-zero default (waiting is the chosen over-limit behavior).
        assert_eq!(cfg.server.rate_limit_max_wait_ms, 5000);
    }

    #[test]
    fn unknown_field_in_rate_limit_is_rejected() {
        let err = Config::from_toml_str(
            r#"
            [[providers]]
            name = "p"
            kind = "echo"
            [providers.limits]
            requests_per_min = 1
            bogus = 2
        "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Parse(_)), "got {err:?}");
    }

    #[test]
    fn no_control_section_is_default() {
        let cfg = Config::from_toml_str("").unwrap();
        assert!(cfg.control.identity.is_none());
        assert!(cfg.control.limits.is_none());
        assert!(cfg.control.topology.is_none());
        assert!(cfg.control.usage.is_none());
        assert!(cfg.control.intercept.is_none());
    }

    #[test]
    fn control_topology_parses_with_defaults_and_validates_auth() {
        let cfg = Config::from_toml_str(
            r#"
            [control.topology]
            url = "https://ctl/topology"
            credential = "env:LLMLEAF_CONTROL_TOKEN"
        "#,
        )
        .unwrap();
        let topo = cfg.control.topology.unwrap();
        assert_eq!(topo.url, "https://ctl/topology");
        assert_eq!(topo.refresh_secs, 30); // default
        assert_eq!(topo.timeout_ms, 2000); // default

        // The auth-reference integrity checks cover the topology sub-table like every other one.
        let err = Config::from_toml_str(
            r#"
            [control.topology]
            url = "https://ctl/topology"
            auth = "missing"
        "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)), "got {err:?}");
    }

    #[test]
    fn provider_oauth_block_parses_and_resolves_env_secrets() {
        std::env::set_var("LLMLEAF_TEST_OAUTH_SECRET", "from-env");
        let cfg = Config::from_toml_str(
            r#"
            [[providers]]
            name = "azure-main"
            kind = "azure-openai"
            endpoint = "https://res.openai.azure.com"
            settings = { tenant_id = "tenant-1" }

            [providers.oauth]
            grant = "client_credentials"
            client_id = "app"
            client_secret = "env:LLMLEAF_TEST_OAUTH_SECRET"
            client_auth = "post"
            "#,
        )
        .expect("oauth provider parses");
        let oauth = cfg.providers[0].oauth.as_ref().expect("oauth block");
        assert_eq!(oauth.grant, Some(OAuthGrantKind::ClientCredentials));
        assert_eq!(oauth.refresh_skew_secs, 300);
        let resolved = oauth.resolve("p", None);
        assert_eq!(resolved.client_secret.as_deref(), Some("from-env"));
        assert_eq!(
            resolved.client_auth,
            Some(llmleaf_provider::OAuthClientAuth::Post)
        );
        assert!(
            !format!("{resolved:?}").contains("from-env"),
            "Debug redacts secrets"
        );
    }

    #[test]
    fn provider_oauth_block_is_validated_at_load() {
        let load = |block: &str| {
            Config::from_toml_str(&format!(
                "[[providers]]\nname = \"p\"\nkind = \"vertex\"\n[providers.oauth]\n{block}"
            ))
        };
        let err = |block: &str| load(block).expect_err(block).to_string();

        assert!(err("scope = \"x\"").contains("set `grant`"));
        assert!(err("grant = \"client_credentials\"\nclient_id = \"a\"").contains("client_secret"));
        assert!(err("grant = \"refresh_token\"").contains("refresh_token"));
        assert!(err("grant = \"jwt_bearer\"\nissuer = \"svc\"").contains("private_key"));
        assert!(err("credentials_file = \"/k.json\"\nprivate_key = \"k\"")
            .contains("remove `private_key`"));
        assert!(
            err("credentials_file = \"/k.json\"\ngrant = \"client_credentials\"")
                .contains("not client_credentials")
        );
        assert!(
            err("grant = \"refresh_token\"\nrefresh_token = \"r\"\ntoken_url = \"idp\"")
                .contains("http(s) URL")
        );
        assert!(
            load("grant = \"refresh_token\"\nrefresh_tokn = \"r\"").is_err(),
            "unknown fields are rejected"
        );

        load("credentials_file = \"/etc/llmleaf/sa.json\"")
            .expect("a credentials file alone is enough");
        load("grant = \"jwt_bearer\"\nissuer = \"svc\"\nprivate_key = \"env:SA_KEY\"")
            .expect("jwt_bearer");
    }

    #[test]
    fn self_issued_blocks_and_the_issuer_section_are_validated() {
        let with_issuer = |issuer: &str, oauth: &str| {
            Config::from_toml_str(&format!(
                "{issuer}\n[[providers]]\nname = \"p\"\nkind = \"anthropic\"\n\
                 [providers.oauth]\n{oauth}"
            ))
        };
        let issuer = "[issuer]\nissuer = \"https://llmleaf.test\"\nsigning_key_file = \"/k.pem\"";
        let cfg = with_issuer(
            issuer,
            "grant = \"jwt_bearer\"\nself_issued = true\nself_issued_audience = \"aud\"\n\
             [[providers.oauth.key_params]]\nkeys = [\"team-a-*\"]\n\
             extra_params = { federation_rule_id = \"fdrl_a\" }",
        )
        .expect("self_issued block parses");
        let oauth = cfg.providers[0].oauth.as_ref().unwrap();
        assert!(oauth.self_issued);
        assert_eq!(cfg.issuer.as_ref().unwrap().token_lifetime_secs, 1800);
        assert!(
            oauth.resolve("p", None).self_issued.is_none(),
            "no issuer key, no self-issued subject"
        );

        let err = |issuer: &str, oauth: &str| with_issuer(issuer, oauth).unwrap_err().to_string();
        assert!(err("", "grant = \"jwt_bearer\"\nself_issued = true").contains("[issuer] section"));
        assert!(err(
            issuer,
            "grant = \"jwt_bearer\"\nself_issued = true\nsubject_token = \"t\""
        )
        .contains("remove `subject_token`"));
        assert!(err(issuer, "grant = \"client_credentials\"\nclient_id = \"a\"\nclient_secret = \"b\"\nself_issued = true")
            .contains("only by the jwt_bearer and token_exchange"));
        assert!(err(
            issuer,
            "grant = \"token_exchange\"\nsubject_token = \"t\"\nself_issued_audience = \"a\""
        )
        .contains("needs self_issued"));
        assert!(err(
            "[issuer]\nissuer = \"https://i\"\nsigning_key = \"k\"\nsigning_key_file = \"/k\"",
            "grant = \"token_exchange\"\nself_issued = true"
        )
        .contains("not both"));
        assert!(err(
            "[issuer]\nissuer = \"http://i\"\nsigning_key = \"k\"\nserve_discovery = true",
            "grant = \"token_exchange\"\nself_issued = true"
        )
        .contains("https"));
    }

    #[test]
    fn workload_identity_federation_blocks_parse_and_validate() {
        let load = |kind: &str, block: &str| {
            Config::from_toml_str(&format!(
                "[[providers]]\nname = \"p\"\nkind = \"{kind}\"\n[providers.oauth]\n{block}"
            ))
        };
        let cfg = load(
            "anthropic",
            r#"grant = "jwt_bearer"
            subject_token_file = "/var/run/secrets/anthropic/token"
            extra_params = { federation_rule_id = "fdrl_1", organization_id = "org" }"#,
        )
        .expect("anthropic federation parses");
        let resolved = cfg.providers[0].oauth.as_ref().unwrap().resolve("p", None);
        assert_eq!(
            resolved.extra_params,
            vec![
                ("federation_rule_id".to_string(), "fdrl_1".to_string()),
                ("organization_id".to_string(), "org".to_string()),
            ]
        );
        load(
            "openai",
            r#"grant = "token_exchange"
            subject_token = "env:GCP_ID_TOKEN"
            subject_token_type = "id_token"
            request_format = "json"
            extra_params = { identity_provider_id = "idp", service_account_id = "sa" }"#,
        )
        .expect("openai token exchange parses");

        let err = |block: &str| load("openai", block).expect_err(block).to_string();
        assert!(err("grant = \"token_exchange\"").contains("subject_token"));
        assert!(err(
            "grant = \"token_exchange\"\nsubject_token = \"a\"\nsubject_token_file = \"/t\""
        )
        .contains("not both"));
        assert!(err("grant = \"client_credentials\"\nclient_id = \"a\"\nclient_secret = \"b\"\nsubject_token = \"t\"")
            .contains("only by the jwt_bearer and token_exchange"));
        assert!(
            err("grant = \"jwt_bearer\"\nsubject_token = \"t\"\nprivate_key = \"k\"")
                .contains("not both")
        );
        assert!(err("grant = \"token_exchange\"\nsubject_token = \"t\"\nextra_params = { grant_type = \"x\" }")
            .contains("extra_params may not set `grant_type`"));
        assert!(
            err("grant = \"jwt_bearer\"\nsubject_token = \"t\"\nsubject_token_type = \"jwt\"")
                .contains("only to the token_exchange")
        );
        assert!(err(
            "credentials_file = \"/k.json\"\ngrant = \"jwt_bearer\"\nsubject_token = \"t\""
        )
        .contains("remove `subject_token`"));
    }

    #[test]
    fn no_oauth_section_is_default() {
        assert!(Config::from_toml_str("").unwrap().oauth.is_none());
    }

    #[test]
    fn oauth_section_parses_with_defaults_and_overrides() {
        let toml = r#"
            [oauth]
            issuer = "https://idp.example.com/"
            audience = ["llmleaf"]
            jwks_uri = "https://idp.example.com/jwks"

            [oauth.role_models]
            "llmleaf-power" = ["gpt-4o", "claude-opus-4"]
            "llmleaf-basic" = ["gpt-4o-mini"]

            [oauth.introspection]
            url = "https://idp.example.com/introspect"
            credential = "env:LLMLEAF_INTROSPECT_SECRET"
            cache_ttl_secs = 15
        "#;
        let cfg = Config::from_toml_str(toml).unwrap();
        let oauth = cfg.oauth.expect("oauth parses");
        assert_eq!(oauth.issuer, "https://idp.example.com/");
        assert_eq!(oauth.audience, vec!["llmleaf".to_string()]);
        assert_eq!(
            oauth.jwks_uri.as_deref(),
            Some("https://idp.example.com/jwks")
        );
        // Defaults.
        assert_eq!(
            oauth.algorithms,
            vec!["RS256".to_string(), "ES256".to_string()]
        );
        assert_eq!(oauth.identity_claim, "sub");
        assert_eq!(oauth.roles_claim, "roles");
        assert_eq!(oauth.jwks_refresh_secs, 3600);
        assert_eq!(oauth.on_error, OnError::Deny); // authentication fails closed by default
                                                   // Role mapping + introspection override.
        assert_eq!(
            oauth.role_models["llmleaf-power"],
            vec!["gpt-4o", "claude-opus-4"]
        );
        let intro = oauth.introspection.expect("introspection parses");
        assert_eq!(intro.url, "https://idp.example.com/introspect");
        assert_eq!(intro.cache_ttl_secs, 15);
        assert_eq!(intro.timeout_ms, 2000); // default
    }

    #[test]
    fn duplicate_key_ids_are_rejected_at_load() {
        let toml = r#"
            [[keys]]
            id = "dup"
            pw_hash = "$2y$04$abc"

            [[keys]]
            id = "dup"
            pw_hash = "$2y$04$def"
        "#;
        let err = Config::from_toml_str(toml).unwrap_err();
        assert!(
            matches!(err, ConfigError::Invalid(ref m) if m.contains("duplicate key id 'dup'")),
            "{err}"
        );
    }

    #[test]
    fn duplicate_key_display_names_are_rejected_at_load() {
        // Distinct ids but the same effective display id (`name` wins over id) — the ambiguity the
        // startup check exists to catch.
        let toml = r#"
            [[keys]]
            id = "a"
            pw_hash = "$2y$04$abc"
            name = "team"

            [[keys]]
            id = "b"
            pw_hash = "$2y$04$def"
            name = "team"
        "#;
        let err = Config::from_toml_str(toml).unwrap_err();
        assert!(
            matches!(err, ConfigError::Invalid(ref m) if m.contains("duplicate key display id 'team'")),
            "{err}"
        );

        // A `name` colliding with another key's *id* is the same display-id clash.
        let toml = r#"
            [[keys]]
            id = "team"
            pw_hash = "$2y$04$abc"

            [[keys]]
            id = "b"
            pw_hash = "$2y$04$def"
            name = "team"
        "#;
        assert!(Config::from_toml_str(toml).is_err());

        // Distinct display ids pass.
        let toml = r#"
            [[keys]]
            id = "a"
            pw_hash = "$2y$04$abc"
            name = "team-a"

            [[keys]]
            id = "b"
            pw_hash = "$2y$04$def"
        "#;
        assert!(Config::from_toml_str(toml).is_ok());
    }

    #[test]
    fn colon_in_key_id_or_name_is_rejected_at_load() {
        // A name like "oauth:alice" would share a display id with the JWT identity of `sub = alice`.
        for keys in ["id = \"a\"\nname = \"oauth:alice\"", "id = \"oauth:alice\""] {
            let toml = format!("[[keys]]\n{keys}\npw_hash = \"$2y$04$abc\"\n");
            let err = Config::from_toml_str(&toml).unwrap_err();
            assert!(
                matches!(err, ConfigError::Invalid(ref m) if m.contains("':' is reserved")),
                "{err}"
            );
        }
        let ok = "[[keys]]\nid = \"a\"\nname = \"team-a\"\npw_hash = \"$2y$04$abc\"\n";
        assert!(Config::from_toml_str(ok).is_ok());
    }

    #[test]
    fn oauth_leeway_defaults_to_zero_and_parses() {
        let base = "[oauth]\nissuer = \"https://idp.test/\"\naudience = [\"llmleaf\"]\n";
        let cfg = Config::from_toml_str(base).unwrap();
        assert_eq!(cfg.oauth.unwrap().leeway_secs, 0);
        let cfg = Config::from_toml_str(&format!("{base}leeway_secs = 30\n")).unwrap();
        assert_eq!(cfg.oauth.unwrap().leeway_secs, 30);
    }

    #[test]
    fn control_section_parses_with_defaults_and_overrides() {
        let toml = r#"
            [control.identity]
            url = "https://ctl/keys"
            credential = "env:LLMLEAF_CONTROL_TOKEN"

            [control.limits]
            url = "https://ctl/verdicts"
            refresh_secs = 3
            on_error = "deny"

            [control.usage]
            url = "https://ctl/usage"
            batch_max = 64

            [control.intercept]
            url = "https://ctl/screen"
            phases = ["request"]
            keys = ["demo-team"]
        "#;
        let cfg = Config::from_toml_str(toml).unwrap();

        let identity = cfg.control.identity.unwrap();
        assert_eq!(identity.url, "https://ctl/keys");
        assert_eq!(identity.refresh_secs, 30); // default
        assert_eq!(identity.on_error, OnError::Deny); // identity default fails closed
        assert_eq!(
            identity.credential.unwrap().resolve(),
            std::env::var("LLMLEAF_CONTROL_TOKEN").ok()
        );

        let limits = cfg.control.limits.unwrap();
        assert_eq!(limits.refresh_secs, 3); // override
        assert_eq!(limits.on_error, OnError::Deny); // override (default would be Allow)

        let usage = cfg.control.usage.unwrap();
        assert_eq!(usage.batch_max, 64);
        assert_eq!(usage.batch_ms, 1000); // default

        let intercept = cfg.control.intercept.unwrap();
        assert_eq!(intercept.phases, vec![InterceptPhase::Request]);
        assert_eq!(
            intercept.keys.as_deref(),
            Some(["demo-team".to_string()].as_slice())
        );
        assert_eq!(intercept.on_error, OnError::Allow); // intercept default fails open
    }

    #[test]
    fn control_auth_registry_parses_both_schemes() {
        let toml = r#"
            [[control.auth]]
            id = "ctl-bearer"
            kind = "bearer"
            token = "s3cret-token"

            [[control.auth]]
            id = "ctl-header"
            kind = "header"
            header = "X-API-Key"
            value = "s3cret-value"
        "#;
        let cfg = Config::from_toml_str(toml).unwrap();
        assert_eq!(cfg.control.auth.len(), 2);
        assert!(matches!(
            cfg.control.auth[0].scheme,
            AuthScheme::Bearer { .. }
        ));
        assert!(matches!(
            cfg.control.auth[1].scheme,
            AuthScheme::Header { .. }
        ));
    }

    #[test]
    fn control_sub_table_resolves_referenced_auth() {
        let toml = r#"
            [[control.auth]]
            id = "ctl-bearer"
            kind = "bearer"
            token = "tok"

            [[control.auth]]
            id = "ctl-header"
            kind = "header"
            header = "X-API-Key"
            value = "val"

            [control.identity]
            url = "https://ctl/keys"
            auth = "ctl-bearer"

            [control.usage]
            url = "https://ctl/usage"
            auth = "ctl-header"
        "#;
        let cfg = Config::from_toml_str(toml).unwrap();
        let ctl = &cfg.control;

        let identity = ctl.identity.as_ref().unwrap();
        assert_eq!(
            ctl.resolve_auth(identity.auth.as_deref(), identity.credential.as_ref()),
            Some(ResolvedAuth::Bearer("tok".to_string()))
        );

        let usage = ctl.usage.as_ref().unwrap();
        assert_eq!(
            ctl.resolve_auth(usage.auth.as_deref(), usage.credential.as_ref()),
            Some(ResolvedAuth::Header {
                name: "X-API-Key".to_string(),
                value: "val".to_string(),
            })
        );
    }

    #[test]
    fn inline_credential_resolves_as_bearer_without_reference() {
        let cfg = Config::from_toml_str(
            r#"
            [control.limits]
            url = "https://ctl/verdicts"
            credential = "inline-tok"
        "#,
        )
        .unwrap();
        let limits = cfg.control.limits.as_ref().unwrap();
        assert_eq!(
            cfg.control
                .resolve_auth(limits.auth.as_deref(), limits.credential.as_ref()),
            Some(ResolvedAuth::Bearer("inline-tok".to_string()))
        );
    }

    #[test]
    fn dangling_auth_reference_is_rejected() {
        let err = Config::from_toml_str(
            r#"
            [control.identity]
            url = "https://ctl/keys"
            auth = "missing"
        "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)), "got {err:?}");
    }

    #[test]
    fn auth_and_credential_both_set_is_rejected() {
        let err = Config::from_toml_str(
            r#"
            [[control.auth]]
            id = "a"
            kind = "bearer"
            token = "t"

            [control.identity]
            url = "https://ctl/keys"
            auth = "a"
            credential = "also-this"
        "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)), "got {err:?}");
    }

    #[test]
    fn invalid_header_name_is_rejected() {
        let err = Config::from_toml_str(
            r#"
            [[control.auth]]
            id = "h"
            kind = "header"
            header = "X Api Key"
            value = "v"
        "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)), "got {err:?}");
        // A legal token header name passes.
        assert!(Config::from_toml_str(
            r#"
            [[control.auth]]
            id = "h"
            kind = "header"
            header = "X-Api-Key"
            value = "v"
        "#,
        )
        .is_ok());
    }

    #[test]
    fn empty_auth_id_is_rejected() {
        let err = Config::from_toml_str(
            r#"
            [[control.auth]]
            id = ""
            kind = "bearer"
            token = "t"
        "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)), "got {err:?}");
    }

    #[test]
    fn unknown_field_in_auth_entry_is_rejected() {
        let err = Config::from_toml_str(
            r#"
            [[control.auth]]
            id = "a"
            kind = "bearer"
            token = "t"
            bogus = "x"
        "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Parse(_)), "got {err:?}");
    }

    #[test]
    fn resolved_auth_debug_redacts_secrets() {
        let bearer = format!("{:?}", ResolvedAuth::Bearer("s3cret-token".to_string()));
        assert!(!bearer.contains("s3cret-token"), "{bearer}");
        let header = format!(
            "{:?}",
            ResolvedAuth::Header {
                name: "X-Api-Key".to_string(),
                value: "s3cret-value".to_string(),
            }
        );
        assert!(!header.contains("s3cret-value"), "{header}");
        // The (non-secret) header name is still visible for diagnostics.
        assert!(header.contains("X-Api-Key"), "{header}");
    }

    #[test]
    fn duplicate_auth_id_is_rejected() {
        let err = Config::from_toml_str(
            r#"
            [[control.auth]]
            id = "dup"
            kind = "bearer"
            token = "t1"

            [[control.auth]]
            id = "dup"
            kind = "bearer"
            token = "t2"
        "#,
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)), "got {err:?}");
    }
}
