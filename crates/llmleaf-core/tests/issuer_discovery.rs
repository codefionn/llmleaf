//! `[issuer] serve_discovery`: the router serves the OIDC discovery document and JWKS under the
//! issuer URL's path, unauthenticated, and nothing when discovery is off.
#![cfg(feature = "oauth")]

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use llmleaf_core::{build_router, build_state, Config};
use llmleaf_provider::ProviderRegistry;
use serde_json::Value;
use tower::ServiceExt;

const KEY: &str = include_str!("../../llmleaf-providers/testdata/oauth-test-rsa-private.pem");

fn app(serve_discovery: bool) -> axum::Router {
    let config = Config::from_toml_str(&format!(
        "[issuer]\nissuer = \"https://llmleaf.example.com/idp\"\nsigning_key = '''{KEY}'''\n\
         key_id = \"k1\"\nserve_discovery = {serve_discovery}\n"
    ))
    .expect("config parses");
    build_router(build_state(&config, Arc::new(ProviderRegistry::new())).expect("state builds"))
}

async fn get(app: &axum::Router, path: &str) -> (StatusCode, Option<Value>) {
    let resp = app
        .clone()
        .oneshot(Request::get(path).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).ok())
}

#[tokio::test]
async fn discovery_and_jwks_are_served_under_the_issuer_path() {
    let app = app(true);
    let (status, discovery) = get(&app, "/idp/.well-known/openid-configuration").await;
    assert_eq!(status, StatusCode::OK);
    let discovery = discovery.unwrap();
    assert_eq!(discovery["issuer"], "https://llmleaf.example.com/idp");
    assert_eq!(
        discovery["jwks_uri"],
        "https://llmleaf.example.com/idp/.well-known/jwks.json"
    );

    let (status, jwks) = get(&app, "/idp/.well-known/jwks.json").await;
    assert_eq!(status, StatusCode::OK);
    let key = &jwks.unwrap()["keys"][0];
    assert_eq!(key["kid"], "k1");
    assert_eq!(key["kty"], "RSA");
    assert!(key.get("d").is_none(), "only the public half is published");
}

#[tokio::test]
async fn nothing_is_served_with_discovery_off() {
    let (status, _) = get(&app(false), "/idp/.well-known/jwks.json").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[test]
fn an_unusable_signing_key_stops_startup() {
    let config =
        Config::from_toml_str("[issuer]\nissuer = \"https://i\"\nsigning_key = \"not a key\"\n")
            .unwrap();
    let err = build_state(&config, Arc::new(ProviderRegistry::new()))
        .err()
        .expect("startup refuses the key")
        .to_string();
    assert!(err.contains("[issuer]"), "{err}");
}
