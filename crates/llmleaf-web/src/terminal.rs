//! Workspace-agent-owned PTY manager.
//!
//! Every terminal tab is a real PTY spawned **inside the workspace** (cwd = workspace root),
//! never in the host's binary directory. The desktop host (scriptschnellng) is a relay only.
//! This fixes two bugs:
//! 1. local tabs landing in the host's pwd
//! 2. remote agents having no host to fork — they POST /create + WS /attach to this service
//!
//! Design:
//! - one PTY per tab id (no singleton), per-tab HISTFILE
//! - the shell starts from a minimal allow-listed environment ([`SHELL_ENV_ALLOWLIST`]), never the
//!   server's own: secrets handed to llmleaf-web via env (control token, OIDC client secret, ...) stay
//!   out of the PTY
//! - auth is an operator session cookie only. The machine control token (`[control].token`) is NOT a
//!   terminal credential: every core node holds it, and a shell is far more than those nodes need.
//!   The only other way in is the explicit `[control].allow_unauthenticated` dev opt-in.
//! - the WebSocket attach additionally refuses a cross-origin `Origin` (cookie auth alone would let any
//!   page the operator visits open the shell — cross-site WebSocket hijacking)
//! - workspace root resolved as WORKSPACE_FOLDER -> /workspace -> current_dir

use std::collections::HashMap;
use std::ffi::OsString;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use axum_extra::extract::cookie::CookieJar;
use portable_pty::{CommandBuilder, MasterPty, PtySize};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use uuid::Uuid;

// ---------- public state ----------

#[derive(Clone)]
pub struct TerminalManager {
    inner: Arc<RwLock<HashMap<Uuid, TerminalSession>>>,
    workspace_root: PathBuf,
}

struct TerminalSession {
    id: Uuid,
    cwd: PathBuf,
    master: Arc<Mutex<Box<dyn MasterPty + Send>>>,
    child: Arc<Mutex<Box<dyn portable_pty::Child + Send + Sync>>>,
    writer: Arc<Mutex<Box<dyn Write + Send>>>,
    histfile: PathBuf,
    // broadcast output to all attachers; input via writer
    output_tx: tokio::sync::broadcast::Sender<Vec<u8>>,
}

#[derive(Serialize)]
struct CreateResp {
    id: Uuid,
    cwd: String,
    pid: Option<u32>,
}

#[derive(Serialize)]
struct ListResp {
    sessions: Vec<SessionInfo>,
}

#[derive(Serialize)]
struct SessionInfo {
    id: Uuid,
    cwd: String,
    histfile: String,
}

#[derive(Deserialize)]
struct CreateReq {
    #[serde(default)]
    cols: Option<u16>,
    #[serde(default)]
    rows: Option<u16>,
}

// ---------- helpers ----------

fn workspace_root() -> PathBuf {
    if let Ok(p) = std::env::var("WORKSPACE_FOLDER") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return pb;
        }
    }
    if Path::new("/workspace").exists() {
        return PathBuf::from("/workspace");
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn histfile_for(id: Uuid) -> PathBuf {
    let base = std::env::var("TMPDIR").unwrap_or_else(|_| "/tmp/agent-session".to_string());
    PathBuf::from(base).join(format!("history.{id}"))
}

fn shell_program() -> String {
    std::env::var("SHELL").unwrap_or_else(|_| "bash".to_string())
}

/// The only server environment variables a terminal shell inherits: non-secret login basics. Everything
/// else the server process carries (`LLMLEAF_*`, `env:`-referenced secrets, cloud credentials, ...) is
/// dropped. `TERM`, `HISTFILE` and `PWD` are set explicitly on top.
const SHELL_ENV_ALLOWLIST: &[&str] = &[
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "TZ",
];

/// Used when the server itself runs without a `PATH`, so the shell can still find basic tools.
const FALLBACK_PATH: &str = "/usr/local/bin:/usr/bin:/bin";

/// Build the shell command with a cleared environment: only [`SHELL_ENV_ALLOWLIST`] entries (read via
/// `lookup`, the process env in production) plus the terminal's own `TERM`/`HISTFILE`/`PWD`.
fn shell_command(
    program: &str,
    cwd: &Path,
    histfile: &Path,
    lookup: impl Fn(&str) -> Option<OsString>,
) -> CommandBuilder {
    let mut cmd = CommandBuilder::new(program);
    // `CommandBuilder::new` snapshots the whole process env; start from nothing instead.
    cmd.env_clear();
    for &key in SHELL_ENV_ALLOWLIST {
        if let Some(val) = lookup(key) {
            cmd.env(key, val);
        }
    }
    if cmd.get_env("PATH").is_none() {
        cmd.env("PATH", FALLBACK_PATH);
    }
    cmd.cwd(cwd);
    cmd.env("TERM", "xterm-256color");
    cmd.env("HISTFILE", histfile);
    cmd.env("PWD", cwd);
    cmd
}

impl Default for TerminalManager {
    fn default() -> Self {
        Self::new()
    }
}

impl TerminalManager {
    pub fn new() -> Self {
        let root = workspace_root();
        // ensure history dir exists
        let _ = std::fs::create_dir_all(
            std::env::var("TMPDIR").unwrap_or_else(|_| "/tmp/agent-session".to_string()),
        );
        tracing::info!(workspace = %root.display(), "terminal manager: workspace root");
        Self {
            inner: Arc::new(RwLock::new(HashMap::new())),
            workspace_root: root,
        }
    }

    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    async fn create(&self, cols: u16, rows: u16) -> Result<CreateResp, String> {
        let id = Uuid::new_v4();
        let histfile = histfile_for(id);
        // touch histfile
        let _ = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&histfile);

        let pty_system = portable_pty::native_pty_system();
        let pair = pty_system
            .openpty(PtySize {
                rows,
                cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .map_err(|e| format!("openpty: {e}"))?;

        let cmd = shell_command(&shell_program(), &self.workspace_root, &histfile, |key| {
            std::env::var_os(key)
        });

        let child = pair
            .slave
            .spawn_command(cmd)
            .map_err(|e| format!("spawn: {e}"))?;
        // Try to get pid if available (some impls expose it)
        let pid: Option<u32> = None; // portable-pty Child pid not exposed on all versions

        let master_box: Box<dyn MasterPty + Send> = pair.master;
        let writer: Box<dyn Write + Send> = master_box
            .take_writer()
            .map_err(|e| format!("take_writer: {e}"))?;
        let master: Arc<Mutex<Box<dyn MasterPty + Send>>> = Arc::new(Mutex::new(master_box));
        let writer_arc: Arc<Mutex<Box<dyn Write + Send>>> = Arc::new(Mutex::new(writer));
        let child_arc: Arc<Mutex<Box<dyn portable_pty::Child + Send + Sync>>> =
            Arc::new(Mutex::new(child));

        let (output_tx, _) = tokio::sync::broadcast::channel::<Vec<u8>>(256);

        // spawn reader thread -> broadcast
        {
            let master_clone = master.clone();
            let tx = output_tx.clone();
            std::thread::spawn(move || {
                // take a reader; portable-pty wants a dedicated reader handle
                let reader = {
                    let m = master_clone.lock().unwrap();
                    m.try_clone_reader()
                };
                let mut reader = match reader {
                    Ok(r) => r,
                    Err(e) => {
                        tracing::error!("pty reader clone failed: {e}");
                        return;
                    }
                };
                let mut buf = [0u8; 4096];
                loop {
                    match reader.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            let _ = tx.send(buf[..n].to_vec());
                        }
                        Err(e) => {
                            tracing::debug!("pty reader ended: {e}");
                            break;
                        }
                    }
                }
            });
        }

        let session = TerminalSession {
            id,
            cwd: self.workspace_root.clone(),
            master,
            child: child_arc,
            writer: writer_arc,
            histfile: histfile.clone(),
            output_tx: output_tx.clone(),
        };

        let cwd_str = self.workspace_root.to_string_lossy().to_string();
        self.inner.write().await.insert(id, session);

        tracing::info!(%id, cwd = %cwd_str, histfile = %histfile.display(), "terminal created");

        Ok(CreateResp {
            id,
            cwd: cwd_str,
            pid,
        })
    }

    async fn list(&self) -> Vec<SessionInfo> {
        let map = self.inner.read().await;
        map.values()
            .map(|s| SessionInfo {
                id: s.id,
                cwd: s.cwd.to_string_lossy().to_string(),
                histfile: s.histfile.to_string_lossy().to_string(),
            })
            .collect()
    }

    async fn remove(&self, id: Uuid) -> bool {
        let mut map = self.inner.write().await;
        if let Some(sess) = map.remove(&id) {
            // try to kill child
            if let Ok(mut c) = sess.child.lock() {
                let _ = c.kill();
            }
            tracing::info!(%id, "terminal removed");
            true
        } else {
            false
        }
    }
}

// ---------- auth: operator session cookie only ----------

/// Gate for every `/api/terminal/*` handler. Only a valid operator session opens a shell. The machine
/// control token is deliberately NOT accepted: it is held by every core node and sent on every
/// identity/verdict pull and usage push, so accepting it would hand a server-user shell to anything that
/// can read a core node's config. `[control].allow_unauthenticated` is the explicit dev opt-in.
async fn require_terminal_auth(
    state: &crate::state::AppState,
    jar: &CookieJar,
) -> Result<(), (StatusCode, Json<serde_json::Value>)> {
    if let Some(c) = jar.get(crate::auth::COOKIE) {
        if let Ok(Some(_sess)) = crate::db::session::lookup_session(&state.db, c.value()).await {
            return Ok(());
        }
    }

    // No session. Only an *explicit* dev opt-in opens the shell without auth (this endpoint spawns a
    // real PTY: unauth = RCE).
    if state.config.control.allow_unauthenticated {
        return Ok(());
    }

    Err((
        StatusCode::UNAUTHORIZED,
        Json(serde_json::json!({ "error": "terminal: operator session required" })),
    ))
}

/// A browser always sends `Origin` on a WebSocket handshake, and cookies ride along even when the page
/// is on another origin. Refuse an `Origin` whose authority differs from `Host`; a request without
/// `Origin` is not from a browser page, so the cookie check alone decides.
fn same_origin(headers: &HeaderMap) -> bool {
    let Some(origin) = headers.get(axum::http::header::ORIGIN) else {
        return true;
    };
    let host = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok());
    let authority = origin
        .to_str()
        .ok()
        .and_then(|o| o.split_once("://"))
        .map(|(_, rest)| rest.trim_end_matches('/'));
    matches!((authority, host), (Some(a), Some(h)) if a.eq_ignore_ascii_case(h))
}

// ---------- handlers ----------

async fn create_handler(
    State(state): State<crate::state::AppState>,
    jar: CookieJar,
    Json(req): Json<Option<CreateReq>>,
) -> Response {
    if let Err(resp) = require_terminal_auth(&state, &jar).await {
        return resp.into_response();
    }
    let manager = state.terminal.clone();
    let cols = req.as_ref().and_then(|r| r.cols).unwrap_or(80);
    let rows = req.as_ref().and_then(|r| r.rows).unwrap_or(24);
    match manager.create(cols, rows).await {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e })),
        )
            .into_response(),
    }
}

async fn list_handler(State(state): State<crate::state::AppState>, jar: CookieJar) -> Response {
    if let Err(resp) = require_terminal_auth(&state, &jar).await {
        return resp.into_response();
    }
    let sessions = state.terminal.list().await;
    Json(ListResp { sessions }).into_response()
}

async fn delete_handler(
    State(state): State<crate::state::AppState>,
    jar: CookieJar,
    AxumPath(id): AxumPath<Uuid>,
) -> Response {
    if let Err(resp) = require_terminal_auth(&state, &jar).await {
        return resp.into_response();
    }
    if state.terminal.remove(id).await {
        Json(serde_json::json!({ "removed": id })).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": "not found" })),
        )
            .into_response()
    }
}

async fn attach_handler(
    State(state): State<crate::state::AppState>,
    headers: HeaderMap,
    jar: CookieJar,
    AxumPath(id): AxumPath<Uuid>,
    ws: WebSocketUpgrade,
) -> Response {
    // WS upgrade auth must be checked before upgrade; we cannot do async DB lookup after upgrade easily,
    // so we check here.
    if !same_origin(&headers) {
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "error": "terminal: cross-origin attach refused" })),
        )
            .into_response();
    }
    if let Err(resp) = require_terminal_auth(&state, &jar).await {
        return resp.into_response();
    }
    // verify session exists
    {
        let map = state.terminal.inner.read().await;
        if !map.contains_key(&id) {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({ "error": "terminal not found" })),
            )
                .into_response();
        }
    }
    let manager = state.terminal.clone();
    ws.on_upgrade(move |socket| handle_ws(socket, manager, id))
}

async fn handle_ws(mut socket: WebSocket, manager: TerminalManager, id: Uuid) {
    // Grab stored writer and output subscriber
    let (writer, mut rx) = {
        let map = manager.inner.read().await;
        let sess = match map.get(&id) {
            Some(s) => s,
            None => {
                let _ = socket
                    .send(Message::Text("terminal not found".into()))
                    .await;
                return;
            }
        };
        let rx = sess.output_tx.subscribe();
        let writer = sess.writer.clone();
        (writer, rx)
    };

    // Split WS into send/recv halves via tasks
    // Task 1: pty output -> WS
    let mut ws_send = socket;
    // We need to handle both directions. Use tokio::select with a single socket: we will loop.

    loop {
        tokio::select! {
            // pty -> ws
            out = rx.recv() => {
                match out {
                    Ok(bytes) => {
                        // Send as binary; xterm.js expects text, but binary is fine for raw bytes
                        if ws_send
                            .send(Message::Binary(bytes.into()))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                }
            }
            // ws -> pty
            msg = ws_send.recv() => {
                match msg {
                    Some(Ok(Message::Text(text))) => {
                        // Check for resize control message: {"resize":{"cols":80,"rows":24}}
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
                            if let Some(resize) = val.get("resize") {
                                if let (Some(cols), Some(rows)) = (resize.get("cols").and_then(|v| v.as_u64()), resize.get("rows").and_then(|v| v.as_u64())) {
                                    let map = manager.inner.read().await;
                                    if let Some(sess) = map.get(&id) {
                                        let _ = sess.master.lock().unwrap().resize(PtySize {
                                            cols: cols as u16,
                                            rows: rows as u16,
                                            pixel_width: 0,
                                            pixel_height: 0,
                                        });
                                    }
                                    continue;
                                }
                            }
                        }
                        // otherwise treat as input
                        if let Ok(mut w) = writer.lock() {
                            let _ = w.write_all(text.as_bytes());
                        }
                    }
                    Some(Ok(Message::Binary(bin))) => {
                        if let Ok(mut w) = writer.lock() {
                            let _ = w.write_all(&bin);
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(Message::Ping(p))) => {
                        let _ = ws_send.send(Message::Pong(p)).await;
                    }
                    Some(Ok(Message::Pong(_))) => {}
                    Some(Err(_)) => break,
                }
            }
        }
    }
    tracing::info!(%id, "terminal ws detached");
}

pub fn router() -> Router<crate::state::AppState> {
    Router::new()
        .route("/api/terminal/create", post(create_handler))
        .route("/api/terminal/list", get(list_handler))
        .route("/api/terminal/{id}", delete(delete_handler))
        .route("/api/terminal/{id}/attach", get(attach_handler))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::AppState;

    fn lookup_with_secrets(key: &str) -> Option<OsString> {
        match key {
            "PATH" => Some("/usr/bin:/bin".into()),
            "HOME" => Some("/home/op".into()),
            "LLMLEAF_CONTROL_TOKEN" | "OIDC_CLIENT_SECRET" | "AWS_SECRET_ACCESS_KEY" => {
                Some("hunter2".into())
            }
            _ => None,
        }
    }

    #[test]
    fn shell_env_is_allowlisted_not_inherited() {
        let cmd = shell_command(
            "bash",
            Path::new("/workspace"),
            Path::new("/tmp/h"),
            lookup_with_secrets,
        );
        let env: HashMap<&str, &str> = cmd.iter_full_env_as_str().collect();
        assert_eq!(env.get("PATH"), Some(&"/usr/bin:/bin"));
        assert_eq!(env.get("HOME"), Some(&"/home/op"));
        assert_eq!(env.get("TERM"), Some(&"xterm-256color"));
        assert_eq!(env.get("HISTFILE"), Some(&"/tmp/h"));
        assert_eq!(env.get("PWD"), Some(&"/workspace"));
        assert!(
            !env.values().any(|v| *v == "hunter2"),
            "secret leaked: {env:?}"
        );
        // Nothing from the real process env survives either (it always has more than this).
        for key in env.keys() {
            assert!(
                SHELL_ENV_ALLOWLIST.contains(key) || ["TERM", "HISTFILE", "PWD"].contains(key),
                "unexpected env var {key}"
            );
        }
    }

    #[test]
    fn shell_env_falls_back_to_a_basic_path() {
        let cmd = shell_command("sh", Path::new("/w"), Path::new("/h"), |_| None);
        assert_eq!(
            cmd.get_env("PATH"),
            Some(std::ffi::OsStr::new(FALLBACK_PATH))
        );
    }

    #[test]
    fn same_origin_check() {
        let mut h = HeaderMap::new();
        assert!(same_origin(&h), "no Origin: not a browser page");
        h.insert("host", "ops.example:3000".parse().unwrap());
        h.insert("origin", "https://ops.example:3000".parse().unwrap());
        assert!(same_origin(&h));
        h.insert("origin", "https://evil.example".parse().unwrap());
        assert!(!same_origin(&h));
        h.insert("origin", "null".parse().unwrap());
        assert!(!same_origin(&h));
    }

    /// Serve `router()` on an ephemeral port. Building the router is itself a check: axum 0.8 panics
    /// on the old `:id` path syntax.
    async fn serve(state: AppState) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, router().with_state(state))
                .await
                .unwrap();
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn control_token_does_not_open_the_terminal() {
        let st = AppState::for_test("[control]\ntoken = \"machine-token\"\n").await;
        let session = crate::db::session::create_session(&st.db, "op", "password", 3600)
            .await
            .unwrap();
        let base = serve(st).await;
        let http = reqwest::Client::new();
        let id = Uuid::new_v4();

        // The core's bearer token: refused on every terminal route, including the `{id}` ones (a 401,
        // not a router 404, proves the route matched).
        for req in [
            http.get(format!("{base}/api/terminal/list")),
            http.post(format!("{base}/api/terminal/create"))
                .json(&serde_json::json!({})),
            http.delete(format!("{base}/api/terminal/{id}")),
            http.get(format!("{base}/api/terminal/{id}/attach"))
                .header("connection", "upgrade")
                .header("upgrade", "websocket")
                .header("sec-websocket-version", "13")
                .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ=="),
        ] {
            let resp = req.bearer_auth("machine-token").send().await.unwrap();
            assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        }

        // An operator session still works.
        let cookie = format!("{}={session}", crate::auth::COOKIE);
        let resp = http
            .get(format!("{base}/api/terminal/list"))
            .header("cookie", &cookie)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let resp = http
            .delete(format!("{base}/api/terminal/{id}"))
            .header("cookie", &cookie)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND); // authed, routed, no such terminal
    }

    #[tokio::test]
    async fn dev_opt_in_still_opens_without_credentials() {
        let base =
            serve(AppState::for_test("[control]\nallow_unauthenticated = true\n").await).await;
        let resp = reqwest::get(format!("{base}/api/terminal/list"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }
}
