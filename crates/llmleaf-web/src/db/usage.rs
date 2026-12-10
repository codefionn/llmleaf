//! Ingest of the pushed usage/lifecycle events, and the aggregate queries the dashboards run over them.
//! The web app is the downstream "others account" half of SOUL.md principle 5: the core observes and
//! forgets; here we store and aggregate.

use serde::Serialize;
use sqlx::{QueryBuilder, Row, Sqlite};

use super::{now_ms, now_secs, Db};
use crate::dto::{EventRow, UsageBy, UsagePoint, UsageTotals};
use crate::wire::{Envelope, Event};

/// Events older than this are pruned by the limiter's housekeeping, and refused at ingest (they would
/// be pruned on the next pass anyway).
pub const EVENT_RETENTION_SECS: u64 = 90 * 86_400;
/// How far ahead of this server's clock a pushed `ts_ms` may be (core-node clock skew). Anything later
/// is clamped to "now": stored verbatim, a far-future event would never age out of retention or out of
/// the limiter's windows, so one forged cost event could suspend a key forever.
pub const MAX_FUTURE_SKEW_MS: u64 = 5 * 60 * 1000;
/// Per-event token ceiling. Far above any real request, and low enough that SQLite's integer `SUM`
/// can't overflow (which would fail every limiter pass) and the `u64 -> i64` store can't wrap negative.
const MAX_EVENT_TOKENS: u64 = 1 << 40;
/// Per-event cost ceiling in USD. No single request costs this; a larger value is forged or broken.
const MAX_EVENT_COST_USD: f64 = 1e6;

/// What [`ingest`] did with a pushed batch. Returned to the pusher as the response body.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct IngestReport {
    /// Rows written (including clamped ones).
    pub ingested: u64,
    /// Events whose `ts_ms` was too far in the future and was stored as "now".
    pub clamped: u64,
    /// Events refused: older than retention, or carrying negative/non-finite/absurd cost or tokens.
    pub dropped: u64,
}

/// The `ts_ms` to store for an event, or `None` to drop it. Returns `(ts, clamped)`.
fn admit_ts(ts_ms: u64, now_ms: u64) -> Option<(u64, bool)> {
    let oldest = now_ms.saturating_sub(EVENT_RETENTION_SECS * 1000);
    if ts_ms < oldest {
        return None;
    }
    if ts_ms > now_ms.saturating_add(MAX_FUTURE_SKEW_MS) {
        return Some((now_ms, true));
    }
    Some((ts_ms, false))
}

/// Whether an event's accounting fields are sane: cost finite, non-negative and bounded; token counts
/// bounded. Only `usage` events carry them.
fn accounting_ok(event: &Event) -> bool {
    let Event::Usage { usage, .. } = event else {
        return true;
    };
    let cost_ok = usage
        .cost_usd
        .is_none_or(|c| c.is_finite() && (0.0..=MAX_EVENT_COST_USD).contains(&c));
    let tokens_ok = [
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.total_tokens,
    ]
    .iter()
    .all(|&t| t <= MAX_EVENT_TOKENS);
    cost_ok && tokens_ok
}

/// Insert a pushed batch of events in one transaction. Unknown variants are stored as `kind='unknown'`.
/// Each event is checked first (see [`IngestReport`]): a bad event is dropped on its own, never the
/// whole batch, because the core discards a batch the sink rejects.
pub async fn ingest(db: &Db, events: &[Envelope]) -> Result<IngestReport, sqlx::Error> {
    let now = now_ms();
    let mut report = IngestReport::default();
    let mut tx = db.begin().await?;
    for env in events {
        let admitted = admit_ts(env.ts_ms, now).filter(|_| accounting_ok(&env.event));
        let Some((ts, clamped)) = admitted else {
            report.dropped += 1;
            continue;
        };
        report.clamped += clamped as u64;
        let ts = ts as i64;
        let (kind, request_id, key_id, model, provider, pt, ct, tt, cost, detail) =
            decompose(&env.event);
        sqlx::query(
            "INSERT INTO events
               (ts_ms, kind, request_id, key_id, model, provider,
                prompt_tokens, completion_tokens, total_tokens, cost, detail)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(ts)
        .bind(kind)
        .bind(request_id)
        .bind(key_id)
        .bind(model)
        .bind(provider)
        .bind(pt)
        .bind(ct)
        .bind(tt)
        .bind(cost)
        .bind(detail)
        .execute(&mut *tx)
        .await?;
        report.ingested += 1;
    }
    tx.commit().await?;
    if report.clamped + report.dropped > 0 {
        tracing::warn!(
            clamped = report.clamped,
            dropped = report.dropped,
            "usage push carried out-of-range events (future ts clamped; stale or bad-accounting \
             events dropped)"
        );
    }
    Ok(report)
}

type Decomposed = (
    &'static str,   // kind
    Option<String>, // request_id
    Option<String>, // key_id
    Option<String>, // model
    Option<String>, // provider
    i64,            // prompt_tokens
    i64,            // completion_tokens
    i64,            // total_tokens
    f64,            // cost
    Option<String>, // detail
);

fn decompose(event: &Event) -> Decomposed {
    match event {
        Event::RequestStarted { id, key, model, .. } => (
            "request_started",
            Some(id.clone()),
            Some(key.clone()),
            Some(model.clone()),
            None,
            0,
            0,
            0,
            0.0,
            None,
        ),
        Event::RequestRouted {
            id,
            provider,
            upstream_model,
        } => (
            "request_routed",
            Some(id.clone()),
            None,
            None,
            Some(provider.clone()),
            0,
            0,
            0,
            0.0,
            Some(upstream_model.clone()),
        ),
        Event::Usage {
            id,
            key,
            model,
            usage,
        } => (
            "usage",
            Some(id.clone()),
            Some(key.clone()),
            Some(model.clone()),
            None,
            usage.prompt_tokens as i64,
            usage.completion_tokens as i64,
            usage.total_tokens as i64,
            usage.cost_usd.unwrap_or(0.0),
            Some(format!("{} tok", usage.total_tokens)),
        ),
        Event::RequestCompleted { id, finish } => (
            "request_completed",
            Some(id.clone()),
            None,
            None,
            None,
            0,
            0,
            0,
            0.0,
            finish.clone(),
        ),
        Event::RequestFailed { id, error } => (
            "request_failed",
            Some(id.clone()),
            None,
            None,
            None,
            0,
            0,
            0,
            0.0,
            Some(error.clone()),
        ),
        Event::ProviderHealth { provider, status } => (
            "provider_health",
            None,
            None,
            None,
            Some(provider.clone()),
            0,
            0,
            0,
            0.0,
            Some(status.clone()),
        ),
        Event::Unknown => ("unknown", None, None, None, None, 0, 0, 0, 0.0, None),
    }
}

/// `requests` counts `request_started`; token/cost sums come from `usage` rows. Combined into one pass.
/// Cost sums use `ELSE 0.0`: with `ELSE 0` a window holding no `usage` row sums to an INTEGER, which
/// fails to decode as `f64`.
const TOTALS_SELECT: &str = "
    COALESCE(SUM(CASE WHEN kind='request_started' THEN 1 ELSE 0 END), 0) AS requests,
    COALESCE(SUM(CASE WHEN kind='usage' THEN prompt_tokens ELSE 0 END), 0) AS pt,
    COALESCE(SUM(CASE WHEN kind='usage' THEN completion_tokens ELSE 0 END), 0) AS ct,
    COALESCE(SUM(CASE WHEN kind='usage' THEN total_tokens ELSE 0 END), 0) AS tt,
    COALESCE(SUM(CASE WHEN kind='usage' THEN cost ELSE 0.0 END), 0.0) AS cost
";

fn row_to_totals(r: &sqlx::sqlite::SqliteRow) -> UsageTotals {
    UsageTotals {
        requests: r.get::<i64, _>("requests") as u64,
        prompt_tokens: r.get::<i64, _>("pt") as u64,
        completion_tokens: r.get::<i64, _>("ct") as u64,
        total_tokens: r.get::<i64, _>("tt") as u64,
        cost: r.get::<f64, _>("cost"),
    }
}

/// Totals over events with `ts_ms >= since_ms` (pass 0 for all-time).
pub async fn totals_since(db: &Db, since_ms: u64) -> Result<UsageTotals, sqlx::Error> {
    let mut query = QueryBuilder::<Sqlite>::new("SELECT ");
    query
        .push(TOTALS_SELECT)
        .push(" FROM events WHERE ts_ms >= ")
        .push_bind(since_ms as i64);
    let row = query.build().fetch_one(db).await?;
    Ok(row_to_totals(&row))
}

/// A time series bucketed at `bucket_ms`, from `since_ms` to now.
pub async fn series(
    db: &Db,
    since_ms: u64,
    bucket_ms: u64,
) -> Result<Vec<UsagePoint>, sqlx::Error> {
    let bucket = bucket_ms.max(1) as i64;
    let sql = "
        SELECT (ts_ms / ?) * ? AS bucket,
               COALESCE(SUM(CASE WHEN kind='request_started' THEN 1 ELSE 0 END), 0) AS requests,
               COALESCE(SUM(CASE WHEN kind='usage' THEN total_tokens ELSE 0 END), 0) AS tokens,
               COALESCE(SUM(CASE WHEN kind='usage' THEN cost ELSE 0.0 END), 0.0) AS cost
        FROM events WHERE ts_ms >= ?
        GROUP BY bucket ORDER BY bucket";
    let rows = sqlx::query(sql)
        .bind(bucket)
        .bind(bucket)
        .bind(since_ms as i64)
        .fetch_all(db)
        .await?;
    Ok(rows
        .iter()
        .map(|r| UsagePoint {
            bucket_ms: r.get::<i64, _>("bucket") as u64,
            requests: r.get::<i64, _>("requests") as u64,
            total_tokens: r.get::<i64, _>("tokens") as u64,
            cost: r.get::<f64, _>("cost"),
        })
        .collect())
}

/// Usage grouped by a column (`model` or `key_id`), highest-cost first, limited.
async fn by_column(
    db: &Db,
    column: &str,
    since_ms: u64,
    limit: u32,
) -> Result<Vec<UsageBy>, sqlx::Error> {
    // `column` is a fixed internal literal ("model" | "key_id"), never user input — safe to interpolate.
    let mut query = QueryBuilder::<Sqlite>::new("SELECT COALESCE(");
    query
        .push(column)
        .push(", '(unattributed)') AS label, ")
        .push(TOTALS_SELECT)
        .push(" FROM events WHERE ts_ms >= ")
        .push_bind(since_ms as i64)
        .push(" AND (kind='usage' OR kind='request_started') GROUP BY ")
        .push(column)
        .push(" ORDER BY cost DESC, tt DESC LIMIT ")
        .push_bind(limit as i64);
    let rows = query.build().fetch_all(db).await?;
    Ok(rows
        .iter()
        .map(|r| UsageBy {
            label: r.get::<String, _>("label"),
            totals: row_to_totals(r),
        })
        .collect())
}

pub async fn by_model(db: &Db, since_ms: u64, limit: u32) -> Result<Vec<UsageBy>, sqlx::Error> {
    by_column(db, "model", since_ms, limit).await
}

pub async fn by_key(db: &Db, since_ms: u64, limit: u32) -> Result<Vec<UsageBy>, sqlx::Error> {
    by_column(db, "key_id", since_ms, limit).await
}

/// The most recent `limit` events, newest first, for the event-log table.
pub async fn recent(db: &Db, limit: u32) -> Result<Vec<EventRow>, sqlx::Error> {
    let rows = sqlx::query(
        "SELECT ts_ms, kind, request_id, key_id, model, provider, total_tokens, detail
         FROM events ORDER BY id DESC LIMIT ?",
    )
    .bind(limit as i64)
    .fetch_all(db)
    .await?;
    Ok(rows
        .iter()
        .map(|r| {
            let kind: String = r.get("kind");
            let tokens: i64 = r.get("total_tokens");
            let mut detail: String = r.get::<Option<String>, _>("detail").unwrap_or_default();
            if kind == "usage" && detail.is_empty() {
                detail = format!("{tokens} tok");
            }
            EventRow {
                ts_ms: r.get::<i64, _>("ts_ms") as u64,
                kind,
                request_id: r.get::<Option<String>, _>("request_id").unwrap_or_default(),
                key: r.get::<Option<String>, _>("key_id"),
                model: r.get::<Option<String>, _>("model"),
                provider: r.get::<Option<String>, _>("provider"),
                detail,
            }
        })
        .collect())
}

/// Limiter input: a key's `usage` cost and `request_started` count since `since_ms`. `event_key` is the
/// key as events name it (its display id: the name if set, else the raw id), see
/// [`super::keys::KeyIds::event_key_for_raw`].
pub async fn key_window(
    db: &Db,
    event_key: &str,
    since_ms: u64,
) -> Result<(f64, u64), sqlx::Error> {
    let row = sqlx::query(
        "SELECT COALESCE(SUM(CASE WHEN kind='usage' THEN cost ELSE 0.0 END), 0.0) AS cost,
                COALESCE(SUM(CASE WHEN kind='request_started' THEN 1 ELSE 0 END), 0) AS requests
         FROM events WHERE key_id = ? AND ts_ms >= ?",
    )
    .bind(event_key)
    .bind(since_ms as i64)
    .fetch_one(db)
    .await?;
    Ok((
        row.get::<f64, _>("cost"),
        row.get::<i64, _>("requests") as u64,
    ))
}

/// Distinct event keys (display ids, not raw ids) seen on the event stream since `since_ms` (limiter
/// scan scope; map them with [`super::keys::KeyIds::raw_for_event_key`]).
pub async fn active_keys(db: &Db, since_ms: u64) -> Result<Vec<String>, sqlx::Error> {
    let rows =
        sqlx::query("SELECT DISTINCT key_id FROM events WHERE key_id IS NOT NULL AND ts_ms >= ?")
            .bind(since_ms as i64)
            .fetch_all(db)
            .await?;
    Ok(rows.iter().map(|r| r.get::<String, _>("key_id")).collect())
}

/// Delete events older than `ts_ms`. Optional retention housekeeping; returns rows removed.
pub async fn prune_before(db: &Db, ts_ms: u64) -> Result<u64, sqlx::Error> {
    let res = sqlx::query("DELETE FROM events WHERE ts_ms < ?")
        .bind(ts_ms as i64)
        .execute(db)
        .await?;
    Ok(res.rows_affected())
}

/// Convenience: window start `secs` seconds before now, in ms (saturating).
pub fn since_secs_ago(secs: u64) -> u64 {
    now_secs().saturating_sub(secs) * 1000
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::now_ms;
    use crate::wire::Usage;

    async fn mem() -> Db {
        super::super::connect("sqlite::memory:").await.unwrap()
    }

    fn ev(ts_ms: u64, event: Event) -> Envelope {
        Envelope { ts_ms, event }
    }

    #[tokio::test]
    async fn ingest_and_totals() {
        let db = mem().await;
        // Recent timestamps: anything older than retention is refused at ingest.
        let t0 = now_ms() - 60_000;
        let batch = vec![
            ev(
                t0 + 1000,
                Event::RequestStarted {
                    id: "r1".into(),
                    key: "k1".into(),
                    model: "gpt-4o".into(),
                    request: None,
                },
            ),
            ev(
                t0 + 1100,
                Event::Usage {
                    id: "r1".into(),
                    key: "k1".into(),
                    model: "gpt-4o".into(),
                    usage: Usage {
                        prompt_tokens: 10,
                        completion_tokens: 20,
                        total_tokens: 30,
                        cost_usd: Some(0.5),
                    },
                },
            ),
            ev(
                t0 + 1200,
                Event::RequestCompleted {
                    id: "r1".into(),
                    finish: Some("stop".into()),
                },
            ),
            ev(
                t0 + 2000,
                Event::RequestStarted {
                    id: "r2".into(),
                    key: "k2".into(),
                    model: "demo".into(),
                    request: None,
                },
            ),
            ev(
                t0 + 2100,
                Event::Usage {
                    id: "r2".into(),
                    key: "k2".into(),
                    model: "demo".into(),
                    usage: Usage {
                        prompt_tokens: 5,
                        completion_tokens: 5,
                        total_tokens: 10,
                        cost_usd: Some(0.1),
                    },
                },
            ),
        ];
        let report = ingest(&db, &batch).await.unwrap();
        assert_eq!(
            report,
            IngestReport {
                ingested: 5,
                clamped: 0,
                dropped: 0
            }
        );

        let t = totals_since(&db, 0).await.unwrap();
        assert_eq!(t.requests, 2);
        assert_eq!(t.total_tokens, 40);
        assert!((t.cost - 0.6).abs() < 1e-9);

        let by_model = by_model(&db, 0, 10).await.unwrap();
        assert_eq!(by_model.len(), 2);
        assert_eq!(by_model[0].label, "gpt-4o"); // higher cost first

        let (cost, reqs) = key_window(&db, "k1", 0).await.unwrap();
        assert!((cost - 0.5).abs() < 1e-9);
        assert_eq!(reqs, 1);

        // An empty window, and one with requests but no usage rows, both decode (cost is REAL 0.0,
        // not INTEGER 0).
        assert_eq!(key_window(&db, "k1", t0 + 1150).await.unwrap(), (0.0, 0));
        let started_only = [ev(
            t0 + 3000,
            Event::RequestStarted {
                id: "r3".into(),
                key: "k3".into(),
                model: "demo".into(),
                request: None,
            },
        )];
        ingest(&db, &started_only).await.unwrap();
        assert_eq!(key_window(&db, "k3", 0).await.unwrap(), (0.0, 1));
        assert_eq!(totals_since(&db, t0 + 2500).await.unwrap().cost, 0.0);
        assert_eq!(series(&db, t0 + 2500, 60_000).await.unwrap()[0].cost, 0.0);

        let recent = recent(&db, 10).await.unwrap();
        assert_eq!(recent.len(), 6);
        assert_eq!(recent[0].request_id, "r3"); // newest first
    }

    fn usage_ev(ts_ms: u64, key: &str, usage: Usage) -> Envelope {
        ev(
            ts_ms,
            Event::Usage {
                id: "r".into(),
                key: key.into(),
                model: "m".into(),
                usage,
            },
        )
    }

    fn cost(c: f64) -> Usage {
        Usage {
            total_tokens: 1,
            cost_usd: Some(c),
            ..Usage::default()
        }
    }

    #[tokio::test]
    async fn far_future_event_is_clamped_and_ages_out() {
        let db = mem().await;
        let report = ingest(&db, &[usage_ev(9_999_999_999_999, "victim", cost(100.0))])
            .await
            .unwrap();
        assert_eq!((report.ingested, report.clamped), (1, 1));
        let stored: i64 = sqlx::query_scalar("SELECT MAX(ts_ms) FROM events")
            .fetch_one(&db)
            .await
            .unwrap();
        assert!(stored as u64 <= now_ms());
        // It is an ordinary "now" event: pruning past it removes it, so it can't pin a cap forever.
        assert_eq!(prune_before(&db, now_ms() + 1).await.unwrap(), 1);
        assert_eq!(key_window(&db, "victim", 0).await.unwrap().0, 0.0);
    }

    #[tokio::test]
    async fn small_clock_skew_is_kept_verbatim() {
        let db = mem().await;
        let ahead = now_ms() + 60_000; // a core node one minute fast
        let report = ingest(&db, &[usage_ev(ahead, "k", cost(1.0))])
            .await
            .unwrap();
        assert_eq!(
            report,
            IngestReport {
                ingested: 1,
                clamped: 0,
                dropped: 0
            }
        );
        let stored: i64 = sqlx::query_scalar("SELECT ts_ms FROM events")
            .fetch_one(&db)
            .await
            .unwrap();
        assert_eq!(stored as u64, ahead);
    }

    #[tokio::test]
    async fn bad_events_are_dropped_individually() {
        let db = mem().await;
        let now = now_ms();
        let huge = Usage {
            total_tokens: u64::MAX, // would wrap to -1 as i64 and overflow SUM
            ..Usage::default()
        };
        let batch = [
            usage_ev(now, "k", cost(-50.0)),
            usage_ev(now, "k", cost(f64::NAN)),
            usage_ev(now, "k", cost(f64::INFINITY)),
            usage_ev(now, "k", cost(1e300)),
            usage_ev(now, "k", huge),
            usage_ev(now - (EVENT_RETENTION_SECS + 60) * 1000, "k", cost(1.0)), // stale
            usage_ev(now, "k", cost(0.25)),                                     // legit
        ];
        let report = ingest(&db, &batch).await.unwrap();
        assert_eq!(
            report,
            IngestReport {
                ingested: 1,
                clamped: 0,
                dropped: 6
            }
        );
        let (c, _) = key_window(&db, "k", 0).await.unwrap();
        assert!((c - 0.25).abs() < 1e-9);
    }

    #[tokio::test]
    async fn real_core_payload_is_accepted_whole() {
        // The wire.rs contract body, with timestamps moved to "now".
        let t = now_ms();
        let body = format!(
            r#"{{ "events": [
                {{ "ts_ms": {t}, "event": "request_started", "id": "r1", "key": "demo-team", "model": "gpt-4o" }},
                {{ "ts_ms": {t}, "event": "request_routed", "id": "r1", "provider": "openai-main", "upstream_model": "gpt-4o" }},
                {{ "ts_ms": {t}, "event": "usage", "id": "r1", "key": "demo-team", "model": "gpt-4o",
                  "usage": {{ "prompt_tokens": 12, "completion_tokens": 34, "total_tokens": 46, "cost_usd": 0.0009 }} }},
                {{ "ts_ms": {t}, "event": "request_completed", "id": "r1", "finish": "stop" }},
                {{ "ts_ms": {t}, "event": "some_future_event", "whatever": 5 }}
            ] }}"#
        );
        let batch: crate::wire::UsageBatch = serde_json::from_str(&body).unwrap();
        let db = mem().await;
        let report = ingest(&db, &batch.events).await.unwrap();
        assert_eq!(
            report,
            IngestReport {
                ingested: 5,
                clamped: 0,
                dropped: 0
            }
        );
    }
}
