//! The machine-facing control endpoints — the heart of the inverted control plane (SOUL.md principle
//! 5). The core is always the client; this app only *serves what the core pulls* and *receives what the
//! core pushes*. There is NO endpoint here that reaches into the core.
//!
//!   - `GET  /llmleaf/keys`     → identity roster the core's `IdentityRefresher` pulls.
//!   - `GET  /llmleaf/verdicts` → verdict overlay the core's `VerdictRefresher` pulls.
//!   - `POST /llmleaf/usage`    ← usage/lifecycle batch the core's `UsageReporter` pushes.
//!
//! All three are guarded by the optional shared bearer token (`[control].token`). Identity/verdicts are
//! read-only; usage is append-only, and each pushed event is range-checked before it is stored (see
//! [`db::usage::IngestReport`]): a far-future `ts_ms` is clamped to now, stale events and
//! negative/non-finite/absurd cost or token counts are dropped. None of them can mutate the core.

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};

use crate::db;
use crate::state::AppState;
use crate::wire::{IdentityResponse, UsageBatch, VerdictResponse};

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/llmleaf/keys", get(identity))
        .route("/llmleaf/verdicts", get(verdicts))
        .route("/llmleaf/usage", post(usage))
}

/// Verify the `Authorization: Bearer <token>` against `[control].token`. With no (resolvable) token
/// configured the surface is **closed** (503) unless the operator explicitly set
/// `[control].allow_unauthenticated = true` — a missing secret must never silently mean "open".
/// A mismatch is `401`. Constant-time compare so the token isn't a timing oracle.
// The Err carries a ready axum `Response` (the 401) — intentional; it's returned straight to the client.
#[allow(clippy::result_large_err)]
fn check_auth(state: &AppState, headers: &HeaderMap) -> Result<(), Response> {
    let Some(expected) = state
        .config
        .control
        .token
        .as_ref()
        .and_then(|s| s.resolve())
    else {
        if state.config.control.allow_unauthenticated {
            return Ok(()); // explicit dev opt-in (logged at startup)
        }
        tracing::warn!(
            "control endpoint called with no [control].token configured — refusing (set \
             allow_unauthenticated = true only for local development)"
        );
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "error": "control token not configured; endpoint disabled" })),
        )
            .into_response());
    };
    let presented = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    match presented {
        Some(tok) if tokens_match(tok, &expected) => Ok(()),
        _ => Err((
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({ "error": "invalid control token" })),
        )
            .into_response()),
    }
}

/// Constant-time token comparison that does NOT leak the token length. Both sides are SHA-256'd to a
/// fixed 32 bytes first, so the byte-wise compare always runs over equal lengths regardless of the
/// presented token's length (a plain length check would be a timing oracle on the secret's length).
fn tokens_match(presented: &str, expected: &str) -> bool {
    use sha2::{Digest, Sha256};
    let a = Sha256::digest(presented.as_bytes());
    let b = Sha256::digest(expected.as_bytes());
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

async fn identity(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_auth(&state, &headers) {
        return resp;
    }
    match db::keys::roster(&state.db).await {
        Ok(keys) => Json(IdentityResponse { keys }).into_response(),
        Err(e) => db_error(e),
    }
}

async fn verdicts(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_auth(&state, &headers) {
        return resp;
    }
    match db::keys::verdicts(&state.db).await {
        Ok(verdicts) => Json(VerdictResponse { verdicts }).into_response(),
        Err(e) => db_error(e),
    }
}

async fn usage(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(batch): Json<UsageBatch>,
) -> Response {
    if let Err(resp) = check_auth(&state, &headers) {
        return resp;
    }
    match db::usage::ingest(&state.db, &batch.events).await {
        Ok(report) => Json(report).into_response(),
        Err(e) => db_error(e),
    }
}

fn db_error(e: sqlx::Error) -> Response {
    tracing::error!(error = %e, "control endpoint db error");
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(serde_json::json!({ "error": "internal error" })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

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
    async fn usage_push_clamps_forged_future_events() {
        let st = AppState::for_test("[control]\ntoken = \"t\"\n").await;
        let base = serve(st).await;
        let now = db::now_ms();
        let body = serde_json::json!({ "events": [
            { "ts_ms": 9_999_999_999_999u64, "event": "usage", "id": "r", "key": "k", "model": "m",
              "usage": { "total_tokens": 1, "cost_usd": 1000.0 } },
            { "ts_ms": now, "event": "usage", "id": "r", "key": "k", "model": "m",
              "usage": { "total_tokens": 1, "cost_usd": -5.0 } },
            { "ts_ms": now, "event": "request_started", "id": "r", "key": "k", "model": "m" },
        ]});
        let resp = reqwest::Client::new()
            .post(format!("{base}/llmleaf/usage"))
            .bearer_auth("t")
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let report: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(
            report,
            serde_json::json!({ "ingested": 2, "clamped": 1, "dropped": 1 })
        );
    }

    #[tokio::test]
    async fn named_key_verdict_is_served_under_raw_id() {
        let st = AppState::for_test("[control]\ntoken = \"t\"\n").await;
        db::keys::create(&st.db, "key-7f3a", "$2y$12$h", Some("Team A"), &[])
            .await
            .unwrap();
        // What the limiter does for an event naming "Team A".
        let ids = db::keys::key_ids(&st.db).await.unwrap();
        let raw = ids.raw_for_event_key("Team A").unwrap();
        db::keys::limiter_suspend(&st.db, raw, 9_999_999_999)
            .await
            .unwrap();

        let base = serve(st).await;
        let resp: serde_json::Value = reqwest::Client::new()
            .get(format!("{base}/llmleaf/verdicts"))
            .bearer_auth("t")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            resp["verdicts"]["key-7f3a"]["suspended_until"],
            serde_json::json!(9_999_999_999u64)
        );
    }
}
