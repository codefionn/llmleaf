//! The provider transport seam — the "client of the provider clients".
//!
//! Every first-party provider speaks its upstream over HTTP (and, for native realtime, a WebSocket).
//! Historically each built a concrete HTTP request directly and owned its client, so the
//! real request-mapping and response-parsing code could only run against a live network. This module
//! lifts that boundary onto traits: [`HttpTransport`] (request → response) and [`RealtimeTransport`]
//! (a pumped WebSocket session). Production wires the real [`ReqwestTransport`] +
//! [`crate::realtime_ws::TungsteniteRealtimeTransport`]; tests, benches, and the seeded simulation
//! inject fakes that return canned responses or seeded errors — so a provider's build+parse path can be
//! unit-tested, benchmarked (time + allocations), and driven through typical upstream failures.
//!
//! The canonical failure taxonomy stays centralized in [`crate::http`]: the transport reports transport
//! failures as [`ModelError::Unavailable`]; status/parse classification (`Upstream`/`Mapping`) happens
//! in `post_json`/`send_checked` exactly as before.

use std::borrow::Cow;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use futures::{Stream, StreamExt, TryStreamExt};
use llmleaf_model::ModelError;
use llmleaf_provider::RealtimePeer;
use serde_json::Value;

/// HTTP method — the providers only ever GET or POST.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Get,
    Post,
}

/// A transport-neutral outbound request the provider edge builds; the [`HttpTransport`] executes it.
/// Query parameters are baked into `url` (as every provider already does), so there is no separate
/// query field.
///
/// `Debug` is hand-written to redact credential header values (see [`is_credential_header`]): the
/// derived impl would happily print live API keys into a panic message or a future `{:#?}` log line.
#[derive(Clone)]
pub struct HttpRequest {
    pub method: Method,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: HttpBody,
}

/// Whether a header carries a credential (`Authorization`, `x-api-key`, `x-goog-api-key`, custom
/// control headers, cookies…). Conservative by name on purpose: anything that smells like a key,
/// token, secret or auth is redacted from debug output.
fn is_credential_header(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n == "authorization"
        || n == "cookie"
        || n.contains("key")
        || n.contains("token")
        || n.contains("secret")
        || n.contains("auth")
}

impl std::fmt::Debug for HttpRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let headers: Vec<(&str, &str)> = self
            .headers
            .iter()
            .map(|(k, v)| {
                (
                    k.as_str(),
                    if is_credential_header(k) {
                        "<redacted>"
                    } else {
                        v.as_str()
                    },
                )
            })
            .collect();
        f.debug_struct("HttpRequest")
            .field("method", &self.method)
            .field("url", &self.url)
            .field("headers", &headers)
            .field("body", &self.body)
            .finish()
    }
}

impl HttpRequest {
    pub fn get(url: impl Into<String>) -> Self {
        Self {
            method: Method::Get,
            url: url.into(),
            headers: Vec::new(),
            body: HttpBody::Empty,
        }
    }

    pub fn post(url: impl Into<String>) -> Self {
        Self {
            method: Method::Post,
            url: url.into(),
            headers: Vec::new(),
            body: HttpBody::Empty,
        }
    }

    /// Add a header (chainable). Mirrors a conventional HTTP request builder. Takes `AsRef<str>` so a
    /// `&String` credential, a `&str`, or a `String` all work at the call site without conversion.
    pub fn header(mut self, name: impl AsRef<str>, value: impl AsRef<str>) -> Self {
        self.headers
            .push((name.as_ref().to_string(), value.as_ref().to_string()));
        self
    }

    /// Add an `Authorization: Bearer <token>` header. Accepts `&str` or `&String`.
    pub fn bearer(self, token: impl AsRef<str>) -> Self {
        self.header("Authorization", format!("Bearer {}", token.as_ref()))
    }

    /// Set a JSON body (the common case).
    pub fn json(mut self, value: Value) -> Self {
        self.body = HttpBody::Json(value);
        self
    }

    /// Set a multipart body (file upload / transcription).
    pub fn multipart(mut self, form: MultipartForm) -> Self {
        self.body = HttpBody::Multipart(form);
        self
    }

    /// Set an `application/x-www-form-urlencoded` body (OAuth 2 token requests).
    pub fn form(mut self, pairs: Vec<(String, String)>) -> Self {
        self.body = HttpBody::Form(FormFields(pairs));
        self
    }
}

/// RFC 3986 unreserved bytes: the only ones [`percent_encode`] passes through.
fn is_unreserved(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~')
}

/// Bytes a single path segment keeps literal: unreserved plus `@`. RFC 3986 allows `@` in a path
/// segment and it delimits nothing there; Vertex's versioned publisher ids (`textembedding-gecko@003`)
/// carry it, and those URLs stay byte-identical to the ids the operator configured.
fn is_segment_safe(b: u8) -> bool {
    is_unreserved(b) || b == b'@'
}

/// Percent-encode every byte `keep` rejects. Borrows when nothing needs encoding, so an ordinary model
/// or batch id costs one byte scan and no allocation.
fn encode_with(value: &str, keep: fn(u8) -> bool) -> Cow<'_, str> {
    if value.bytes().all(keep) {
        return Cow::Borrowed(value);
    }
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(value.len() + 16);
    for b in value.bytes() {
        if keep(b) {
            out.push(char::from(b));
        } else {
            out.push('%');
            out.push(char::from(HEX[usize::from(b >> 4)]));
            out.push(char::from(HEX[usize::from(b & 0x0F)]));
        }
    }
    Cow::Owned(out)
}

/// Percent-encode a query-string value: RFC 3986 unreserved bytes pass, every other byte becomes `%XX`.
pub fn percent_encode(value: &str) -> Cow<'_, str> {
    encode_with(value, is_unreserved)
}

/// Turn a consumer- or upstream-supplied value (a model id, a deployment name, a batch or file id) into
/// exactly ONE URL path segment, or refuse it.
///
/// Every provider that puts such a value into a URL path goes through here. Without it, a model id like
/// `gemini-2.0-flash/../gemini-2.5-pro` is normalized by the URL parser into a different resource, and
/// `?` or `#` inject a query or fragment, so a consumer could reach any path the upstream credential
/// can. The rules:
/// - empty, `.`, `..`, or any ASCII control byte is a [`ModelError::InvalidRequest`] (the request cannot be
///   mapped onto this upstream; nothing is sent);
/// - every byte outside RFC 3986 unreserved and `@` is percent-encoded, so `/`, `?`, `#`, `%`, `:` and
///   spaces become `%XX`. Encoding `%` also defuses an already-encoded `%2e%2e`.
///
/// Legitimate ids (letters, digits, `-`, `_`, `.`, `~`, `@`) pass through unchanged and unallocated.
pub fn path_segment<'a>(what: &str, value: &'a str) -> Result<Cow<'a, str>, ModelError> {
    if value.is_empty() || value == "." || value == ".." {
        return Err(ModelError::InvalidRequest(format!(
            "{what} {value:?} is not a valid upstream path segment"
        )));
    }
    if value.bytes().any(|b| b.is_ascii_control()) {
        return Err(ModelError::InvalidRequest(format!(
            "{what} {value:?} contains a control character"
        )));
    }
    Ok(encode_with(value, is_segment_safe))
}

/// The request body.
#[derive(Debug, Clone)]
pub enum HttpBody {
    Empty,
    Json(Value),
    Multipart(MultipartForm),
    /// URL-encoded form fields. Only the OAuth 2 token request uses it, and its values are client
    /// secrets and refresh tokens, so `Debug` prints the field names alone.
    Form(FormFields),
}

/// URL-encoded form fields whose `Debug` shows names only (the values are often secrets).
#[derive(Clone, Default, PartialEq, Eq)]
pub struct FormFields(pub Vec<(String, String)>);

impl std::fmt::Debug for FormFields {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries(self.0.iter().map(|(k, _)| k))
            .finish()
    }
}

/// A transport-neutral multipart form (the production implementation converts it to `cyper::multipart::Form`).
#[derive(Debug, Clone, Default)]
pub struct MultipartForm {
    pub parts: Vec<MultipartPart>,
}

impl MultipartForm {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn text(mut self, name: impl AsRef<str>, value: impl AsRef<str>) -> Self {
        self.parts.push(MultipartPart::Text {
            name: name.as_ref().to_string(),
            value: value.as_ref().to_string(),
        });
        self
    }

    pub fn bytes(
        mut self,
        name: impl Into<String>,
        filename: Option<String>,
        mime: Option<String>,
        data: Bytes,
    ) -> Self {
        self.parts.push(MultipartPart::Bytes {
            name: name.into(),
            filename,
            mime,
            data,
        });
        self
    }
}

#[derive(Debug, Clone)]
pub enum MultipartPart {
    Text {
        name: String,
        value: String,
    },
    Bytes {
        name: String,
        filename: Option<String>,
        mime: Option<String>,
        data: Bytes,
    },
}

/// A streaming response body. Items are already mapped to the canonical [`ModelError`] (the transport
/// converts a mid-stream transport failure to [`ModelError::Unavailable`]), so the SSE/NDJSON/JSONL/audio
/// consumers downstream see canonical errors only — never a client-specific error.
pub type BytesStream = Pin<Box<dyn Stream<Item = Result<Bytes, ModelError>> + Send>>;

/// An executed response: status + headers + a streaming body. `post_json` collects the body; streaming
/// callers (SSE chat, audio, batch-results) consume it incrementally.
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: BytesStream,
}

impl HttpResponse {
    /// Whether the status is 2xx.
    pub fn is_success(&self) -> bool {
        (200..=299).contains(&self.status)
    }

    /// Case-insensitive response-header lookup (e.g. the audio `Content-Type` probe).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Drain the entire body into one buffer (used by `post_json` and by collect-only callers).
    /// Bounded by [`MAX_COLLECTED_BODY_BYTES`]: a hostile or broken upstream streaming an endless
    /// body must not OOM the proxy.
    pub async fn collect_body(self) -> Result<Bytes, ModelError> {
        let mut body = self.body;
        let mut buf: Vec<u8> = Vec::new();
        while let Some(chunk) = body.next().await {
            let chunk = chunk?;
            if buf.len() + chunk.len() > MAX_COLLECTED_BODY_BYTES {
                return Err(ModelError::Unavailable(format!(
                    "response body exceeds {MAX_COLLECTED_BODY_BYTES} bytes"
                )));
            }
            buf.extend_from_slice(&chunk);
        }
        Ok(Bytes::from(buf))
    }
}

/// Upper bound on any fully-collected upstream response body (JSON responses, error excerpts).
/// Streaming consumers (SSE, JSONL, audio) are not affected — they never buffer the whole body.
pub const MAX_COLLECTED_BODY_BYTES: usize = 64 * 1024 * 1024;

/// A [`cyper::redirect::Policy`] that follows at most `max` hops and **only within one origin**
/// (same scheme + host + port).
///
/// This is a credential-leak guard: cyper strips only `Authorization`/`Cookie`-style headers when a
/// redirect crosses hosts, but provider credentials ride custom headers (`x-api-key`,
/// `x-goog-api-key`, `api-key`, …) which would be replayed to whatever host the redirect names.
/// Requiring the same origin keeps every credential on the configured endpoint, and requiring the
/// same scheme blocks https→http downgrades. Cross-origin `Location`s fail the request instead.
pub fn same_origin_redirects(max: usize) -> cyper::redirect::Policy {
    cyper::redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() > max {
            return attempt.error("too many redirects");
        }
        let hop_is_same_origin = attempt.previous().last().is_some_and(|prev| {
            prev.scheme() == attempt.url().scheme()
                && prev.host_str() == attempt.url().host_str()
                && prev.port_or_known_default() == attempt.url().port_or_known_default()
        });
        if hop_is_same_origin {
            attempt.follow()
        } else {
            attempt.error("cross-origin redirect refused (credential protection)")
        }
    })
}

/// The outbound HTTP transport a provider executes its requests through.
#[async_trait]
pub trait HttpTransport: Send + Sync {
    async fn execute(&self, req: HttpRequest) -> Result<HttpResponse, ModelError>;
}

/// The native-realtime transport: dial the upstream WebSocket and pump frames between the consumer
/// [`RealtimePeer`] and the upstream **verbatim** (principle 7) until either side closes. Keeping the
/// pump inside the transport lets the real impl reuse a duplex socket split while a fake scripts the
/// upstream side without a server.
#[async_trait]
pub trait RealtimeTransport: Send + Sync {
    async fn run(
        &self,
        url: String,
        headers: Vec<(String, String)>,
        peer: RealtimePeer,
    ) -> Result<(), ModelError>;
}

/// The transports injected into every provider at construction. Cheap to clone (all `Arc`).
#[derive(Clone)]
pub struct Transports {
    pub http: Arc<dyn HttpTransport>,
    pub realtime: Arc<dyn RealtimeTransport>,
}

impl Transports {
    /// The production transports: Compio-native HTTP and WebSocket clients.
    pub fn real() -> Self {
        Self {
            http: Arc::new(ReqwestTransport::new()),
            realtime: Arc::new(crate::realtime_ws::TungsteniteRealtimeTransport),
        }
    }
}

/// The production HTTP transport: a shared Compio-compatible `cyper::Client`.
pub struct ReqwestTransport {
    client: cyper::Client,
}

impl ReqwestTransport {
    pub fn new() -> Self {
        Self {
            client: cyper::Client::builder()
                // Credential protection: never follow a redirect off the request's origin (see
                // [`same_origin_redirects`]) — a hostile upstream must not be able to 302 the
                // provider API key to a third party.
                .redirect(same_origin_redirects(5))
                .build()
                .expect("cyper client configuration is valid"),
        }
    }

    /// Reuse a caller-built client (e.g. with custom timeouts/proxy).
    pub fn with_client(client: cyper::Client) -> Self {
        Self { client }
    }
}

impl Default for ReqwestTransport {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl HttpTransport for ReqwestTransport {
    async fn execute(&self, req: HttpRequest) -> Result<HttpResponse, ModelError> {
        let mut builder = match req.method {
            Method::Get => self.client.get(&req.url),
            Method::Post => self.client.post(&req.url),
        }
        .map_err(|e| ModelError::Unavailable(e.to_string()))?;
        for (name, value) in &req.headers {
            builder = builder
                .header(name, value)
                .map_err(|e| ModelError::Unavailable(e.to_string()))?;
        }
        builder = match req.body {
            HttpBody::Empty => builder,
            HttpBody::Json(ref v) => builder
                .json(v)
                .map_err(|e| ModelError::Unavailable(e.to_string()))?,
            HttpBody::Multipart(form) => builder
                .multipart(to_reqwest_form(form))
                .map_err(|e| ModelError::Unavailable(e.to_string()))?,
            HttpBody::Form(ref fields) => builder
                .form(&fields.0)
                .map_err(|e| ModelError::Unavailable(e.to_string()))?,
        };

        let resp = builder
            .send()
            .await
            .map_err(|e| ModelError::Unavailable(e.to_string()))?;
        let status = resp.status().as_u16();
        let headers = resp
            .headers()
            .iter()
            .filter_map(|(k, v)| {
                v.to_str()
                    .ok()
                    .map(|v| (k.as_str().to_string(), v.to_string()))
            })
            .collect();
        let body = resp
            .bytes_stream()
            .map_err(|e| ModelError::Unavailable(e.to_string()))
            .boxed();
        Ok(HttpResponse {
            status,
            headers,
            body,
        })
    }
}

/// Convert the neutral multipart form to a `cyper::multipart::Form`. The provider passes known-good
/// MIME strings; if one is somehow rejected we fall back to a part without an explicit MIME rather than
/// panicking (the body still rides with its filename).
fn to_reqwest_form(form: MultipartForm) -> cyper::multipart::Form {
    let mut out = cyper::multipart::Form::new();
    for part in form.parts {
        match part {
            MultipartPart::Text { name, value } => out = out.text(name, value),
            MultipartPart::Bytes {
                name,
                filename,
                mime,
                data,
            } => {
                let make_part = || {
                    let mut p = cyper::multipart::Part::bytes(data.to_vec());
                    if let Some(fname) = &filename {
                        p = p.file_name(fname.clone());
                    }
                    p
                };
                let mut p = make_part();
                if let Some(m) = &mime {
                    if let Ok(mime) = m.parse() {
                        p = p.mime(mime);
                    }
                }
                out = out.part(name, p);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_ids_pass_through_unallocated() {
        for id in [
            "gemini-2.5-pro",
            "gpt-4o-deploy",
            "textembedding-gecko@003",
            "msgbatch_01HkcTjaV5uDC8jWR4ZsDV8d",
            "batch_6a9c-41f2",
            "file-abc.v1~x",
        ] {
            let seg = path_segment("id", id).unwrap();
            assert!(matches!(seg, Cow::Borrowed(_)), "{id}");
            assert_eq!(seg, id);
        }
    }

    #[test]
    fn traversal_query_and_fragment_are_encoded_into_one_segment() {
        assert_eq!(
            path_segment("model id", "gem/gemini-2.0-flash/../gemini-2.5-pro").unwrap(),
            "gem%2Fgemini-2.0-flash%2F..%2Fgemini-2.5-pro"
        );
        assert_eq!(
            path_segment("batch id", "../organization/admin_api_keys?limit=100#").unwrap(),
            "..%2Forganization%2Fadmin_api_keys%3Flimit%3D100%23"
        );
        assert_eq!(path_segment("id", "a:b c%2e").unwrap(), "a%3Ab%20c%252e");
        assert_eq!(path_segment("id", "%2e%2e").unwrap(), "%252e%252e");
        assert_eq!(path_segment("id", "é").unwrap(), "%C3%A9");
    }

    #[test]
    fn dot_segments_empty_and_control_bytes_are_refused() {
        for bad in ["", ".", "..", "a\x1fb", "oai\x1f../x", "a\nb", "a\u{7f}"] {
            let err = path_segment("batch id", bad).unwrap_err();
            assert!(matches!(err, ModelError::InvalidRequest(_)), "{bad:?}");
        }
        // Three dots is an ordinary name, not a dot segment.
        assert_eq!(path_segment("id", "...").unwrap(), "...");
    }

    #[test]
    fn query_values_encode_everything_outside_unreserved() {
        assert_eq!(percent_encode("ab+/=c-_.~"), "ab%2B%2F%3Dc-_.~");
        assert_eq!(percent_encode("a@b&c#d"), "a%40b%26c%23d");
        assert!(matches!(percent_encode("plain"), Cow::Borrowed("plain")));
    }
}
