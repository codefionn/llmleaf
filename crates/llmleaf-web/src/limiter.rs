//! The automated limiter — the canonical bolt-on (SOUL.md: "Gatekeeper / limiter (a role, not a
//! component)"). A background loop turns the pushed usage into verdicts the core then PULLS. It also
//! does housekeeping (expired sessions / abandoned OIDC flows). Disabled ⇒ verdicts are operator-set
//! only; the loop still does housekeeping.
//!
//! Policy is deliberately simple and node-local: a rolling 30-day per-key cost cap and a 24h per-key
//! request cap. When a key trips a cap the limiter *suspends* it (never blocks — a block is an operator
//! decision); once the key falls back under the cap a later pass lifts the limiter-set suspension. The
//! limiter only ever touches suspensions it set (`verdict_source='limiter'`), never an operator's.
//!
//! Key naming: the core reports usage under a key's *display id* (its name if set, else its id), while
//! verdicts are served and stored under the *raw id*. The pass works in raw ids and translates with
//! [`db::keys::KeyIds`] at the two edges: event key → raw id for the scan scope, raw id → event key
//! for the window sums.

use std::sync::Arc;
use std::time::Duration;

use tokio::task::JoinHandle;
use tokio::time::{interval, MissedTickBehavior};
use tokio_util::sync::CancellationToken;

use crate::config::WebConfig;
use crate::db::usage::{since_secs_ago, EVENT_RETENTION_SECS};
use crate::db::{self, now_secs, Db};

const DAY_SECS: u64 = 86_400;
const COST_WINDOW_SECS: u64 = 30 * DAY_SECS;

/// Spawn the limiter + housekeeping loop. Ticks every `limiter.interval_secs`.
pub fn spawn(config: Arc<WebConfig>, db: Db, shutdown: CancellationToken) -> JoinHandle<()> {
    tokio::spawn(async move {
        let period = Duration::from_secs(config.limiter.interval_secs.max(1));
        let mut tick = interval(period);
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = shutdown.cancelled() => break,
                _ = tick.tick() => {
                    if let Err(e) = pass(&config, &db).await {
                        tracing::warn!(error = %e, "limiter pass failed");
                    }
                }
            }
        }
        tracing::info!("limiter loop stopped");
    })
}

/// One pass: housekeeping always, then the cap policy when enabled.
async fn pass(config: &WebConfig, db: &Db) -> Result<(), sqlx::Error> {
    let _ = db::session::prune_sessions(db).await;
    let _ = db::session::prune_oidc_flows(db, DAY_SECS * 1000).await;
    let _ = db::usage::prune_before(db, since_secs_ago(EVENT_RETENTION_SECS)).await;

    if !config.limiter.enabled {
        return Ok(());
    }
    let cost_cap = config.limiter.monthly_cost_cap;
    let req_cap = config.limiter.daily_request_cap;
    if cost_cap <= 0.0 && req_cap == 0 {
        return Ok(()); // enabled but no caps set — nothing to enforce
    }

    let now = now_secs();
    let cost_window = since_secs_ago(COST_WINDOW_SECS);
    let req_window = since_secs_ago(DAY_SECS);

    // Scan (by RAW id) keys with recent activity AND keys the limiter currently has suspended — the
    // latter so a quiet key whose spend has aged out still gets its auto-suspension lifted. Event keys
    // that match no roster key (config-file keys, deleted keys) have no verdict row to set.
    let ids = db::keys::key_ids(db).await?;
    let mut scope: std::collections::HashSet<String> = db::usage::active_keys(db, cost_window)
        .await?
        .iter()
        .filter_map(|event_key| ids.raw_for_event_key(event_key))
        .map(str::to_owned)
        .collect();
    scope.extend(db::keys::limiter_suspended_ids(db).await?);

    for key in scope {
        let Some(event_key) = ids.event_key_for_raw(&key) else {
            // Shadowed by a display-id collision (the core drops it), so it has no traffic to meter.
            db::keys::limiter_clear(db, &key).await?;
            continue;
        };
        let (cost30, _) = db::usage::key_window(db, event_key, cost_window).await?;
        let (_, reqs24) = db::usage::key_window(db, event_key, req_window).await?;

        let mut suspend_until: Option<u64> = None;
        if cost_cap > 0.0 && cost30 >= cost_cap {
            // Re-evaluated each pass; stays suspended while over, lifted once back under.
            suspend_until = Some(now + DAY_SECS);
        }
        if req_cap > 0 && reqs24 >= req_cap {
            let midnight = ((now / DAY_SECS) + 1) * DAY_SECS;
            suspend_until = Some(suspend_until.map_or(midnight, |u| u.max(midnight)));
        }

        match suspend_until {
            Some(until) => {
                db::keys::limiter_suspend(db, &key, until).await?;
                tracing::info!(key = %key, until, cost30, reqs24, "limiter suspended key");
            }
            None => db::keys::limiter_clear(db, &key).await?,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{LimiterSection, WebConfig};
    use crate::wire::{Envelope, Event, Usage};

    fn cfg(cost_cap: f64, req_cap: u64) -> WebConfig {
        let mut c = WebConfig::from_toml_str("").unwrap();
        c.limiter = LimiterSection {
            enabled: true,
            interval_secs: 30,
            monthly_cost_cap: cost_cap,
            daily_request_cap: req_cap,
        };
        c
    }

    async fn mem() -> Db {
        db::connect("sqlite::memory:").await.unwrap()
    }

    #[tokio::test]
    async fn cost_cap_suspends_then_clears() {
        let db = mem().await;
        db::keys::create(&db, "spend", "$2y$12$h", None, &[])
            .await
            .unwrap();
        // One expensive usage event "now".
        let now_ms = db::now_ms();
        db::usage::ingest(
            &db,
            &[
                Envelope {
                    ts_ms: now_ms,
                    event: Event::RequestStarted {
                        id: "r".into(),
                        key: "spend".into(),
                        model: "m".into(),
                        request: None,
                    },
                },
                Envelope {
                    ts_ms: now_ms,
                    event: Event::Usage {
                        id: "r".into(),
                        key: "spend".into(),
                        model: "m".into(),
                        usage: Usage {
                            prompt_tokens: 1,
                            completion_tokens: 1,
                            total_tokens: 2,
                            cost_usd: Some(10.0),
                        },
                    },
                },
            ],
        )
        .await
        .unwrap();

        // Cap of $5 — the $10 spend trips it.
        pass(&cfg(5.0, 0), &db).await.unwrap();
        let v = db::keys::verdicts(&db).await.unwrap();
        assert!(v.get("spend").and_then(|x| x.suspended_until).is_some());

        // Drop the spend below the cap by pruning the events, then a pass clears the suspension.
        db::usage::prune_before(&db, now_ms + 1).await.unwrap();
        pass(&cfg(5.0, 0), &db).await.unwrap();
        let v = db::keys::verdicts(&db).await.unwrap();
        assert!(v.get("spend").and_then(|x| x.suspended_until).is_none());
    }

    fn started(ts_ms: u64, key: &str) -> Envelope {
        Envelope {
            ts_ms,
            event: Event::RequestStarted {
                id: "r".into(),
                key: key.into(),
                model: "m".into(),
                request: None,
            },
        }
    }

    fn spent(ts_ms: u64, key: &str, cost_usd: f64) -> Envelope {
        Envelope {
            ts_ms,
            event: Event::Usage {
                id: "r".into(),
                key: key.into(),
                model: "m".into(),
                usage: Usage {
                    total_tokens: 1,
                    cost_usd: Some(cost_usd),
                    ..Usage::default()
                },
            },
        }
    }

    #[tokio::test]
    async fn named_key_trips_cost_cap_under_its_raw_id() {
        let db = mem().await;
        // A named key: the core reports its usage as "Team A", verdicts address it as "key-7f3a".
        db::keys::create(&db, "key-7f3a", "$2y$12$h", Some("Team A"), &[])
            .await
            .unwrap();
        let now = db::now_ms();
        db::usage::ingest(&db, &[started(now, "Team A"), spent(now, "Team A", 10.0)])
            .await
            .unwrap();

        pass(&cfg(5.0, 0), &db).await.unwrap();
        let v = db::keys::verdicts(&db).await.unwrap();
        assert!(v["key-7f3a"].suspended_until.is_some(), "{v:?}");
        assert!(!v.contains_key("Team A"));

        // Spend ages out: the lift path finds the key by raw id too.
        db::usage::prune_before(&db, now + 1).await.unwrap();
        pass(&cfg(5.0, 0), &db).await.unwrap();
        assert!(db::keys::verdicts(&db).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn named_key_trips_request_cap() {
        let db = mem().await;
        db::keys::create(&db, "key-1", "$2y$12$h", Some("batch-jobs"), &[])
            .await
            .unwrap();
        let now = db::now_ms();
        let events: Vec<_> = (0..3).map(|_| started(now, "batch-jobs")).collect();
        db::usage::ingest(&db, &events).await.unwrap();
        pass(&cfg(0.0, 3), &db).await.unwrap();
        let v = db::keys::verdicts(&db).await.unwrap();
        assert!(v["key-1"].suspended_until.is_some(), "{v:?}");
    }

    #[tokio::test]
    async fn events_under_a_raw_id_do_not_meter_a_named_key() {
        // Once a key has a name the core never reports it by raw id; spend booked under the raw id
        // (from an unrelated key or config entry of that name) must not suspend it.
        let db = mem().await;
        db::keys::create(&db, "key-1", "$2y$12$h", Some("Team A"), &[])
            .await
            .unwrap();
        let now = db::now_ms();
        db::usage::ingest(&db, &[spent(now, "key-1", 10.0)])
            .await
            .unwrap();
        pass(&cfg(5.0, 0), &db).await.unwrap();
        assert!(db::keys::verdicts(&db).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn display_id_collision_resolves_like_the_core() {
        // "b" is named "a", colliding with key "a"'s display id; the core keeps the first by id ("a").
        let db = mem().await;
        db::keys::create(&db, "a", "$2y$12$h", None, &[])
            .await
            .unwrap();
        db::keys::create(&db, "b", "$2y$12$h", Some("a"), &[])
            .await
            .unwrap();
        let now = db::now_ms();
        db::usage::ingest(&db, &[spent(now, "a", 10.0)])
            .await
            .unwrap();
        pass(&cfg(5.0, 0), &db).await.unwrap();
        let v = db::keys::verdicts(&db).await.unwrap();
        assert!(v["a"].suspended_until.is_some());
        assert!(!v.contains_key("b"));
    }
}
