//! The shared server state, threaded into axum handlers (`State<AppState>`) and provided into the Leptos
//! reactive context so server functions can reach the DB, config, and outbound HTTP client.

use std::sync::Arc;

use axum::extract::FromRef;
use leptos::prelude::LeptosOptions;

use crate::config::WebConfig;
use crate::db::Db;
use crate::terminal::TerminalManager;

#[derive(Clone)]
pub struct AppState {
    pub leptos_options: LeptosOptions,
    pub db: Db,
    pub config: Arc<WebConfig>,
    /// Outbound HTTP for OIDC + the core admin GETs (rustls; the workspace TLS backend).
    pub http: reqwest::Client,
    /// The resolved operator master-password hash (config or DEV fallback), verified at login.
    pub master_hash: Arc<Option<String>>,
    /// Workspace-agent-owned PTY manager (each tab is a real PTY in /workspace, not host pwd).
    pub terminal: TerminalManager,
}

// `leptos_routes`/`with_state` need `LeptosOptions: FromRef<AppState>`.
impl FromRef<AppState> for LeptosOptions {
    fn from_ref(state: &AppState) -> Self {
        state.leptos_options.clone()
    }
}

#[cfg(test)]
impl AppState {
    /// A state for handler tests: in-memory DB, config from `toml`.
    pub(crate) async fn for_test(toml: &str) -> Self {
        Self {
            leptos_options: LeptosOptions::builder().output_name("test").build(),
            db: crate::db::connect("sqlite::memory:").await.unwrap(),
            config: Arc::new(WebConfig::from_toml_str(toml).unwrap()),
            http: reqwest::Client::new(),
            master_hash: Arc::new(None),
            terminal: TerminalManager::new(),
        }
    }
}
