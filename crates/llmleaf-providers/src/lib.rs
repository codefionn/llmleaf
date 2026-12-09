//! First-party, compiled-in providers (SOUL.md principle 2: first-party providers are compiled Rust
//! trait implementations, zero overhead).
//!
//! This crate is deliberately **not** a dependency of the core. The binary wires these into a
//! [`ProviderRegistry`] via [`build`], keyed on the config `kind`. Third-party providers will arrive
//! as WASM plugins presenting the same [`llmleaf_provider::Provider`] trait across the sandbox — they
//! register through the same registry, so the core stays oblivious to either flavor.
//!
//! Two shapes of provider live here:
//!   - the **OpenAI-compatible family** ([`compat`]) — one config-driven provider over a quirk table,
//!     covering OpenAI, Meta Model API, OpenRouter, Groq, DeepSeek, xAI, Mistral, Together, Fireworks,
//!     Perplexity, Cerebras, Z.AI (GLM, incl. the Coding Plan), MiniMax (incl. the Token Plan), Amazon
//!     Bedrock, Hugging Face Inference Providers, DeepInfra, Cloudflare Workers AI, OCI Generative AI,
//!     Databricks Model Serving, NVIDIA NIM, Baidu AI Cloud Qianfan, and Azure OpenAI.
//!     Moonshot (Kimi, incl. Kimi for Coding) rides the same table for endpoint/auth/batch but is
//!     wrapped by [`moonshot`], which rewrites tool JSON schemas into the upstream's "flavored"
//!     subset;
//!   - **distinct-dialect providers** — Anthropic, Google Gemini, Google Vertex AI, Cohere, Ollama (its
//!     native `/api/*` surface), and LM Studio (its native `/api/v0/*` surface) — each a native mapping
//!     module because its wire format is its own thing. (Vertex reuses Gemini's body mapping but owns
//!     its own transport: OAuth2 bearer, a project/location publisher URL, and the `:predict`
//!     embeddings dialect. LM Studio reuses the OpenAI-wire chat/embeddings mapping but owns its
//!     `/api/v0` transport and rich model catalog.)
//!   - **another llmleaf node** ([`llmleaf`]) — the `llmleaf` compat row for the OpenAI-wire
//!     operations, plus llmleaf's own decisions, voices, and inline batch endpoints.

use std::sync::Arc;

use llmleaf_provider::Provider;

mod anthropic;
mod baidu;
mod batch;
mod cohere;
mod compat;
mod decisions;
mod gemini;
mod http;
mod llmleaf;
mod lmstudio;
mod meta;
mod mock;
mod moonshot;
mod oauth;
mod ollama;
mod openai_responses_wire;
mod openai_wire;
mod realtime_ws;
mod thinking;
pub mod transport;
mod typesafe;
mod vertex;

/// Injectable fakes for unit tests, benches, and the seeded simulation — never compiled into the
/// binary (the `test-support` feature is enabled only by `llmleaf-bench`/`llmleaf-simulation` and the
/// crate's own tests). They satisfy [`transport::HttpTransport`]/[`transport::RealtimeTransport`] with
/// canned responses or seeded errors, so a real provider's build+parse path runs without a network.
#[cfg(any(test, feature = "test-support"))]
pub mod fake;

/// Integration-style round-trip tests that drive the *real* provider implementations through the
/// injectable fake transport: a canned upstream response (or seeded error) goes in, the provider's
/// request-build + response-parse path runs end to end, and the canonical output (or the exact
/// [`llmleaf_model::ModelError`] variant) is asserted. No network, no live keys — see [`crate::fake`].
#[cfg(test)]
mod roundtrip;

pub use anthropic::AnthropicProvider;
pub use baidu::BaiduProvider;
pub use cohere::CohereProvider;
pub use compat::{Brand, ChatApi, OpenAiCompatProvider};
pub use gemini::GeminiProvider;
pub use llmleaf::LlmleafProvider;
pub use lmstudio::LmStudioProvider;
pub use meta::MetaProvider;
pub use mock::EchoProvider;
pub use moonshot::MoonshotProvider;
pub use oauth::OAuthProvider;
pub use ollama::OllamaProvider;
pub use openai_responses_wire::ResponsesFlavor;
pub use transport::{
    HttpRequest, HttpResponse, HttpTransport, Method, RealtimeTransport, ReqwestTransport,
    Transports,
};
pub use typesafe::TypeSafeProvider;
pub use vertex::VertexProvider;

/// Instantiate a first-party provider by its config `kind`. Returns `None` for unknown kinds so the
/// binary can produce a clear startup error. This is the factory the core must never contain.
pub fn build(kind: &str, transports: &Transports) -> Option<Arc<dyn Provider>> {
    match kind {
        "echo" | "mock" => Some(Arc::new(EchoProvider)),
        "anthropic" | "claude" => Some(Arc::new(AnthropicProvider::new(transports))),
        "gemini" | "google" => Some(Arc::new(GeminiProvider::new(transports))),
        // Vertex AI: the enterprise Gemini surface (OAuth2 bearer, project/location publisher path).
        "vertex" | "vertex-ai" | "google-vertex" => Some(Arc::new(VertexProvider::new(transports))),
        "cohere" => Some(Arc::new(CohereProvider::new(transports))),
        "meta" | "meta-ai" | "meta-model-api" | "muse" => {
            Some(Arc::new(MetaProvider::new(transports)))
        }
        // Local runtimes with their own native APIs (NOT the OpenAI-compat shims): Ollama's `/api/*`
        // (NDJSON streaming, native model management) and LM Studio's `/api/v0/*` (rich catalog).
        "ollama" => Some(Arc::new(OllamaProvider::new(transports))),
        "lmstudio" | "lm-studio" => Some(Arc::new(LmStudioProvider::new(transports))),
        "typesafe" | "jev" => Some(Arc::new(TypeSafeProvider::new(transports))),
        // Another llmleaf node: the `llmleaf` compat row plus its own decisions/voices/batch paths.
        "llmleaf" => Some(Arc::new(LlmleafProvider::new(transports))),
        // Baidu and Moonshot kinds resolve to thin provider-edge wrappers around their compat rows:
        // Baidu normalizes CNY catalog pricing and blocks incompatible audio dialects; Moonshot
        // rewrites tool JSON schemas into the upstream's "flavored" subset. Everything else falls
        // through to the plain OpenAI-compatible family table.
        other => BaiduProvider::for_kind(other, transports)
            .map(|p| Arc::new(p) as Arc<dyn Provider>)
            .or_else(|| {
                MoonshotProvider::for_kind(other, transports)
                    .map(|p| Arc::new(p) as Arc<dyn Provider>)
            })
            .or_else(|| {
                OpenAiCompatProvider::for_kind(other, transports)
                    .map(|p| Arc::new(p) as Arc<dyn Provider>)
            }),
    }
}

/// Instantiate `kind` wrapped in [`OAuthProvider`], for an instance with a `[providers.oauth]` block.
/// `Err` when the kind is unknown or its upstream does not accept OAuth 2 access tokens, naming the
/// kinds that do.
pub fn build_oauth(kind: &str, transports: &Transports) -> Result<Arc<dyn Provider>, String> {
    let inner = build(kind, transports).ok_or_else(|| format!("unknown provider kind '{kind}'"))?;
    if inner
        .oauth_defaults(&llmleaf_provider::ProviderCx::default())
        .is_none()
    {
        return Err(format!(
            "provider kind '{kind}' does not accept OAuth 2 access tokens upstream (kinds that do: {})",
            oauth_kinds(transports).join(", ")
        ));
    }
    Ok(Arc::new(OAuthProvider::new(inner, transports.http.clone())))
}

/// The known kinds whose upstream accepts OAuth 2 access tokens (for diagnostics).
pub fn oauth_kinds(transports: &Transports) -> Vec<&'static str> {
    let cx = llmleaf_provider::ProviderCx::default();
    known_kinds()
        .into_iter()
        .filter(|kind| build(kind, transports).is_some_and(|p| p.oauth_defaults(&cx).is_some()))
        .collect()
}

/// The set of `kind`s this build knows how to instantiate (for diagnostics).
pub fn known_kinds() -> Vec<&'static str> {
    let mut kinds = vec![
        "echo",
        "anthropic",
        "claude",
        "gemini",
        "google",
        "vertex",
        "vertex-ai",
        "google-vertex",
        "cohere",
        "ollama",
        "lmstudio",
        "lm-studio",
        "typesafe",
        "jev",
    ];
    kinds.extend_from_slice(Brand::kinds());
    kinds
}

/// Prefix that marks a canonical [`llmleaf_model::ContentPart::RedactedThinking`] block as a Gemini
/// thought signature (see `gemini.rs`). Gemini signatures ride as redacted reasoning so every consumer
/// dialect replays them, but no other upstream can read one: Anthropic would reject it as a corrupt
/// `redacted_thinking` block and OpenAI as undecryptable `encrypted_content`. So after a fallback away
/// from Gemini mid-conversation, every other wire leaves such a block out ([`is_gemini_signature`]).
pub(crate) const GEMINI_SIGNATURE_TAG: &str = "gemini-thought-signature:";

/// Whether a redacted-reasoning payload is a Gemini thought signature ([`GEMINI_SIGNATURE_TAG`]).
pub(crate) fn is_gemini_signature(data: &str) -> bool {
    data.starts_with(GEMINI_SIGNATURE_TAG)
}

/// Split a base64 `data:` URL into its media type and payload: `data:image/png;base64,AAAA` gives
/// `("image/png", "AAAA")`. Parameters between the media type and `;base64` are dropped. `None` for
/// anything else: a remote URL, a non-base64 data URL, or one with no media type. Providers whose wire
/// format has a separate inline-bytes shape (Anthropic `base64` image source, Gemini `inlineData`)
/// use this, because they reject a `data:` URL where they expect a fetchable one.
pub(crate) fn split_base64_data_url(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (head, data) = rest.split_once(";base64,")?;
    let mime = head.split(';').next().unwrap_or_default().trim();
    (!mime.is_empty() && !data.is_empty()).then_some((mime, data))
}

#[cfg(test)]
mod data_url_tests {
    use super::split_base64_data_url as split;

    #[test]
    fn splits_base64_data_urls_only() {
        assert_eq!(
            split("data:image/png;base64,QUJD"),
            Some(("image/png", "QUJD"))
        );
        assert_eq!(
            split("data:image/svg+xml;charset=utf-8;base64,QUJD"),
            Some(("image/svg+xml", "QUJD"))
        );
        assert_eq!(split("https://x/y.png"), None);
        assert_eq!(split("data:text/plain,hello"), None);
        assert_eq!(split("data:;base64,QUJD"), None);
    }
}
