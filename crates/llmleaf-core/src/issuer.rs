//! llmleaf as its own identity provider (`[issuer]`).
//!
//! An upstream that runs workload identity federation trusts identity tokens from an issuer it has
//! registered. With `[issuer]` llmleaf is that issuer: the providers crate signs a
//! short-lived token per consumer key with the key resolved here and trades it for an upstream access
//! token. This module owns the parts that are not per request: reading and checking the signing key,
//! its public JWK (for `llmleaf issuer-jwks` and the uploaded-JWKS setup), and the OIDC discovery
//! documents served with `serve_discovery`.

use jsonwebtoken::jwk::{Jwk, PublicKeyUse, ThumbprintHash};
use jsonwebtoken::{Algorithm, EncodingKey, Header};
use serde_json::{json, Value};

use crate::config::IssuerConfig;
use llmleaf_provider::IssuerKey;

/// Claims every self-issued token may carry, advertised in the discovery document.
const CLAIMS: &[&str] = &[
    "iss",
    "sub",
    "aud",
    "iat",
    "nbf",
    "exp",
    "jti",
    "llmleaf_key",
    "llmleaf_provider",
];

struct Loaded {
    pem: String,
    algorithm: Algorithm,
    jwk: Jwk,
}

fn load(cfg: &IssuerConfig) -> Result<Loaded, String> {
    let pem = cfg.signing_key_pem()?;
    let (key, algorithm) = if let Ok(key) = EncodingKey::from_rsa_pem(pem.as_bytes()) {
        (key, Algorithm::RS256)
    } else if let Ok(key) = EncodingKey::from_ec_pem(pem.as_bytes()) {
        (key, Algorithm::ES256)
    } else {
        return Err("signing key is not an RSA or PKCS#8 P-256 EC private key in PEM form".into());
    };
    // Sign once now, so a key the algorithm cannot use (a P-384 curve, say) fails at startup and
    // not on the first upstream call.
    jsonwebtoken::encode(&Header::new(algorithm), &json!({}), &key).map_err(|e| {
        format!("signing key cannot sign {algorithm:?}: {e} (EC keys must be P-256)")
    })?;
    let mut jwk = Jwk::from_encoding_key(&key, algorithm)
        .map_err(|e| format!("deriving the public key: {e}"))?;
    let key_id = match &cfg.key_id {
        Some(kid) => kid.clone(),
        None => jwk
            .thumbprint(ThumbprintHash::SHA256)
            .map_err(|e| format!("computing the key thumbprint: {e}"))?,
    };
    jwk.common.key_id = Some(key_id);
    jwk.common.public_key_use = Some(PublicKeyUse::Signature);
    Ok(Loaded {
        pem,
        algorithm,
        jwk,
    })
}

/// Read and check the signing key and hand back what the providers crate signs with.
pub fn resolve_key(cfg: &IssuerConfig) -> Result<IssuerKey, String> {
    let loaded = load(cfg)?;
    Ok(IssuerKey {
        issuer: cfg.issuer.clone(),
        algorithm: format!("{:?}", loaded.algorithm),
        key_id: loaded.jwk.common.key_id.clone().unwrap_or_default(),
        private_key: loaded.pem,
        token_lifetime_secs: cfg.token_lifetime_secs,
    })
}

/// The public JWKS (`{"keys": [...]}`): the signing key's public half, then `extra_jwks`. Upload this
/// to the upstream's federation issuer, or let it fetch it with `serve_discovery`.
pub fn jwks(cfg: &IssuerConfig) -> Result<Value, String> {
    let loaded = load(cfg)?;
    let mut keys =
        vec![serde_json::to_value(&loaded.jwk).map_err(|e| format!("encoding the JWK: {e}"))?];
    keys.extend(cfg.extra_jwks.iter().cloned());
    Ok(json!({ "keys": keys }))
}

/// The discovery documents, pre-rendered once at startup, and the paths they are served under.
#[derive(Debug, Clone)]
pub struct IssuerDocs {
    pub discovery_path: String,
    pub jwks_path: String,
    pub discovery: String,
    pub jwks: String,
}

/// Render the documents for `serve_discovery`. `None` when discovery is off.
pub fn docs(cfg: &IssuerConfig) -> Result<Option<IssuerDocs>, String> {
    if !cfg.serve_discovery {
        return Ok(None);
    }
    let loaded = load(cfg)?;
    let base = cfg.issuer.trim_end_matches('/');
    let path = issuer_path(base);
    let discovery = json!({
        "issuer": cfg.issuer,
        "jwks_uri": format!("{base}/.well-known/jwks.json"),
        "response_types_supported": ["id_token"],
        "subject_types_supported": ["public"],
        "id_token_signing_alg_values_supported": [format!("{:?}", loaded.algorithm)],
        "claims_supported": CLAIMS,
    });
    Ok(Some(IssuerDocs {
        discovery_path: format!("{path}/.well-known/openid-configuration"),
        jwks_path: format!("{path}/.well-known/jwks.json"),
        discovery: discovery.to_string(),
        jwks: jwks(cfg)?.to_string(),
    }))
}

/// The path part of an issuer URL without a trailing slash: `""` for `https://h`, `"/a/b"` for
/// `https://h/a/b/`.
fn issuer_path(base: &str) -> &str {
    let after_scheme = base.split_once("://").map_or(base, |(_, rest)| rest);
    after_scheme
        .find('/')
        .map_or("", |i| after_scheme[i..].trim_end_matches('/'))
}

#[cfg(test)]
mod tests {
    use super::*;
    use jsonwebtoken::{DecodingKey, Validation};

    const RSA_KEY: &str =
        include_str!("../../llmleaf-providers/testdata/oauth-test-rsa-private.pem");

    fn config(extra: &str) -> IssuerConfig {
        toml::from_str(&format!(
            "issuer = \"https://llmleaf.example.com/idp/\"\nsigning_key = '''{RSA_KEY}'''\n{extra}"
        ))
        .unwrap()
    }

    #[test]
    fn resolves_an_rsa_key_with_a_thumbprint_kid() {
        let key = resolve_key(&config("")).unwrap();
        assert_eq!(key.algorithm, "RS256");
        assert_eq!(key.key_id.len(), 43, "base64url SHA-256 thumbprint");
        assert_eq!(key.token_lifetime_secs, 1800);
        let pinned = resolve_key(&config("key_id = \"k1\"")).unwrap();
        assert_eq!(pinned.key_id, "k1");
    }

    #[test]
    fn the_published_jwks_verifies_tokens_signed_with_the_key() {
        let cfg =
            config("extra_jwks = [{ kty = \"RSA\", kid = \"old\", n = \"AQAB\", e = \"AQAB\" }]");
        let key = resolve_key(&cfg).unwrap();
        let set: jsonwebtoken::jwk::JwkSet = serde_json::from_value(jwks(&cfg).unwrap()).unwrap();
        assert_eq!(set.keys.len(), 2);
        let jwk = set
            .find(&key.key_id)
            .expect("signing key published under its kid");

        let mut header = Header::new(Algorithm::RS256);
        header.kid = Some(key.key_id.clone());
        let token = jsonwebtoken::encode(
            &header,
            &json!({"sub": "llmleaf:key:alice", "exp": 4_000_000_000u64}),
            &EncodingKey::from_rsa_pem(key.private_key.as_bytes()).unwrap(),
        )
        .unwrap();
        let mut validation = Validation::new(Algorithm::RS256);
        validation.validate_aud = false;
        let decoded = jsonwebtoken::decode::<Value>(
            &token,
            &DecodingKey::from_jwk(jwk).unwrap(),
            &validation,
        )
        .unwrap();
        assert_eq!(decoded.claims["sub"], "llmleaf:key:alice");
    }

    #[test]
    fn discovery_documents_live_under_the_issuer_path() {
        assert!(docs(&config("")).unwrap().is_none(), "off by default");
        let docs = docs(&config("serve_discovery = true")).unwrap().unwrap();
        assert_eq!(docs.discovery_path, "/idp/.well-known/openid-configuration");
        assert_eq!(docs.jwks_path, "/idp/.well-known/jwks.json");
        let discovery: Value = serde_json::from_str(&docs.discovery).unwrap();
        assert_eq!(discovery["issuer"], "https://llmleaf.example.com/idp/");
        assert_eq!(
            discovery["jwks_uri"],
            "https://llmleaf.example.com/idp/.well-known/jwks.json"
        );
        assert_eq!(issuer_path("https://h"), "");
    }

    #[test]
    fn a_non_key_is_refused() {
        let cfg: IssuerConfig = toml::from_str(
            "issuer = \"https://i\"\nsigning_key = \"-----BEGIN PRIVATE KEY-----\\nAAAA\\n-----END PRIVATE KEY-----\"",
        )
        .unwrap();
        assert!(resolve_key(&cfg).unwrap_err().contains("not an RSA"));
    }
}
