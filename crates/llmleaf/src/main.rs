//! The llmleaf binary.
//!
//! Its whole job is wiring (SOUL.md: "The binary — load config, build the registry, spawn control
//! tasks, serve"):
//!   1. load the config file (the immutable base — principle 6),
//!   2. build the provider registry from `config.providers` using the first-party factory,
//!   3. build the core state, spawn the outbound control tasks (`llmleaf-control`), and serve.
//!
//! The core itself never names a provider and does no outbound control HTTP; this is the one place
//! `kind` strings become instances and the one place the control client is wired in.

use std::process::ExitCode;
use std::sync::Arc;

use llmleaf_core::Config;
use llmleaf_provider::{Provider, ProviderFactory, ProviderRegistry};
use tokio_util::sync::CancellationToken;

/// The binary's `kind` → implementation mapping as a [`ProviderFactory`] handle: the exact mapping
/// applied to the config base at startup, handed to the control plane so a `[control.topology]` pull
/// can instantiate providers at runtime that behave identically to file-configured ones. Owns the
/// production transports, so every instance — startup or pulled — shares the same network clients.
struct FirstPartyFactory {
    transports: llmleaf_providers::Transports,
}

impl ProviderFactory for FirstPartyFactory {
    fn build(&self, kind: &str) -> Option<Arc<dyn Provider>> {
        llmleaf_providers::build(kind, &self.transports)
    }

    fn build_oauth(&self, kind: &str) -> Result<Arc<dyn Provider>, String> {
        llmleaf_providers::build_oauth(kind, &self.transports)
    }
}

/// Embedded dev config used only when no config file is present, so `cargo run` works out of the box.
/// Loud warning at startup makes clear this is not for production.
const DEV_CONFIG: &str = r#"
[server]
listen = "127.0.0.1:8080"
admin_token = "dev-admin"
batch_id_secret = "dev-batch-secret"

[[providers]]
name = "echo"
kind = "echo"

[[routes]]
model = "echo"
targets = [{ provider = "echo" }]

# Dev key. `pw_hash` is bcrypt of "s3cret" (cost 4); a consumer authenticates with
#   Authorization: Bearer bG9jYWwtZGV2OnMzY3JldA==   # = base64("local-dev:s3cret")
[[keys]]
id = "local-dev"
pw_hash = "$2y$04$IcVq6nhz5Tf85lBpWclgKeDjWxWMHlIXLE696.T7m9Eg12HekWFJO"
name = "local-dev"
"#;

#[compio::main]
async fn main() -> ExitCode {
    // Compio's rustls transport is built with the `ring` provider. Install it before config loading
    // or any Cyper/WebSocket client can construct a TLS configuration; other workspace members may
    // enable a second rustls provider through development-only dependencies.
    let _ = compio::rustls::crypto::ring::default_provider().install_default();

    // `llmleaf issuer-jwks [config]`: print the `[issuer]` public JWKS for uploading to an
    // upstream's federation issuer, then exit. Runs before logging is set up, so stdout carries
    // only the JWKS and can be redirected into a file.
    if std::env::args().nth(1).as_deref() == Some("issuer-jwks") {
        return match print_issuer_jwks() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("llmleaf issuer-jwks: {e}");
                ExitCode::FAILURE
            }
        };
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            tracing::error!("fatal: {e}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let config = load_config(std::env::args().nth(1))?;

    // Build the registry from config. The binary owns the `kind` → implementation mapping, and wires
    // the production transports (reqwest for HTTP, tungstenite for realtime) into every provider — the
    // single place a real network client is injected (tests/benches/sim inject fakes instead). The
    // same mapping, as `factory`, is handed to the control tasks so a pulled `[control.topology]`
    // builds its providers identically.
    let factory: Arc<dyn ProviderFactory> = Arc::new(FirstPartyFactory {
        transports: llmleaf_providers::Transports::real(),
    });
    let mut registry = ProviderRegistry::new();
    for p in &config.providers {
        let provider = if p.oauth.is_some() {
            // `[providers.oauth]`: wrap the instance so it mints and refreshes upstream OAuth 2 tokens.
            factory
                .build_oauth(&p.kind)
                .map_err(|e| format!("provider '{}': {e}", p.name))?
        } else {
            factory.build(&p.kind).ok_or_else(|| {
                format!(
                    "unknown provider kind '{}' for '{}'. known kinds: {:?}",
                    p.kind,
                    p.name,
                    llmleaf_providers::known_kinds()
                )
            })?
        };
        tracing::info!(name = %p.name, kind = %p.kind, oauth = p.oauth.is_some(), "registered provider");
        registry.register(p.name.clone(), provider);
    }

    // Build the optional sync interceptor (reqwest-backed) and the core state. The interceptor must be
    // wired into the engine at construction, so it is built before the state.
    let interceptor = llmleaf_control::build_interceptor(&config.control);
    let state = llmleaf_core::build_state_with(&config, Arc::new(registry), interceptor)?;
    let listen = config.server.listen.clone();

    // Spawn the outbound control tasks (only those configured). Identity priming runs synchronously
    // inside `start`, before we serve, so a cold node never opens on an empty identity cache.
    let shutdown = CancellationToken::new();
    let control = llmleaf_control::start(
        &config.control,
        state.keys.clone(),
        &state.events,
        Some(llmleaf_control::TopologyTarget {
            engine: state.engine.clone(),
            factory,
        }),
        shutdown.clone(),
    )
    .await;

    // OAuth2 resource server (`[oauth]`): prime the JWKS pull and wire RFC 7662 introspection before
    // serving, so a cold node fails closed on an empty key set (mirrors identity priming inside `start`).
    let mut oauth_handles = Vec::new();
    if let Some(oauth_cfg) = &config.oauth {
        if let Some(verifier) = state.oauth.clone() {
            oauth_handles =
                llmleaf_control::start_oauth(oauth_cfg, verifier, shutdown.clone()).await;
        }
    }

    // Serve with graceful shutdown wired to ctrl-c / SIGTERM, which also cancels the control tasks.
    let shutdown_signal = {
        let token = shutdown.clone();
        async move {
            wait_for_shutdown().await;
            tracing::info!("shutdown signal received; draining");
            token.cancel();
        }
    };
    let result = llmleaf_core::serve_with_state(state, &listen, shutdown_signal).await;

    // The listener has stopped; make sure the background tasks are cancelled and drained.
    shutdown.cancel();
    control.join().await;
    for h in oauth_handles {
        let _ = h.await;
    }
    result
}

/// Resolve when the process should begin shutting down: ctrl-c on any platform, plus SIGTERM on unix.
async fn wait_for_shutdown() {
    let ctrl_c = async {
        let _ = compio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    {
        tokio::select! {
            _ = ctrl_c => {}
            _ = compio::signal::unix::signal(libc::SIGTERM) => {}
        }
    }
    #[cfg(not(unix))]
    {
        ctrl_c.await;
    }
}

fn print_issuer_jwks() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let config = load_config(std::env::args().nth(2))?;
    let issuer = config
        .issuer
        .as_ref()
        .ok_or("the config has no [issuer] section")?;
    let jwks = llmleaf_core::issuer::jwks(issuer)?;
    println!("{jwks:#}");
    Ok(())
}

/// Resolve the config: an explicit path argument, else `LLMLEAF_CONFIG`, else `./llmleaf.toml`,
/// else the embedded dev config.
fn load_config(
    path_arg: Option<String>,
) -> Result<Config, Box<dyn std::error::Error + Send + Sync>> {
    let explicit = path_arg.or_else(|| std::env::var("LLMLEAF_CONFIG").ok());

    if let Some(path) = explicit {
        tracing::info!(%path, "loading config");
        return Ok(Config::from_path(&path)?);
    }

    let default_path = "llmleaf.toml";
    if std::path::Path::new(default_path).exists() {
        tracing::info!(path = default_path, "loading config");
        return Ok(Config::from_path(default_path)?);
    }

    tracing::warn!("no config file found — starting with the embedded DEV config (echo provider, key 'sk-local'). NOT for production.");
    Ok(Config::from_toml_str(DEV_CONFIG)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The embedded dev fallback must always parse (it runs when no config file is found).
    #[test]
    fn dev_config_parses() {
        Config::from_toml_str(DEV_CONFIG).expect("DEV_CONFIG parses");
    }

    /// The shipped, documented example must parse with `deny_unknown_fields` — so a typo or a stale key
    /// in the example we point operators at fails CI, not their first run. Covers the rate-limit blocks.
    #[test]
    fn shipped_example_config_parses() {
        let toml = include_str!("../../../llmleaf.example.toml");
        let cfg = Config::from_toml_str(toml).expect("llmleaf.example.toml parses");
        let openai = cfg
            .providers
            .iter()
            .find(|p| p.name == "openai-main")
            .expect("example declares openai-main");
        let limits = openai
            .limits
            .as_ref()
            .expect("example documents [providers.limits]");
        assert_eq!(limits.requests_per_min, Some(10000));
        assert!(openai.model_limits.contains_key("gpt-4o"));
        assert_eq!(cfg.server.rate_limit_max_wait_ms, 5000);
    }
}
