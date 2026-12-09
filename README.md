# llmleaf

![Logo of llm-leaf: a leaf](./logo.png)

llmleaf is a llm proxy. It proxies different llm providers and their slighty
different apis and converts it to a single api surface (enhanced
*openai-compatible* or anthropic).

The origin of this project is that other AI gateways focus on being all
encompassing and *fast*. I wanted a project that is slim, focused and near
native performance instead.

## Goals:

- fast
- efficient
- light-weight
- extensible

![Memory consumption in kubernetes cluster with actual traffic](./memory_usage.jpeg)

## Features

- Stable API endpoints for AI generation (OpenAI compatible, OpenRouter like
  and Anthropic Message API compatbile)
- Endpoint types: chat, embeddings, rerank, decisions, text-to-speech,
  speech-to-text, realtime (WebSocket), batch jobs
- Supported modalities: image, audio, video and of course text (though mainly
  image and text support is focused on)
- Health-aware AI endpoint switchover
- No shared state between instances, which simplifies hosting multiple
  instances greatly
- Prompt caching
- Reasoning effort selection
- Web socket support (also for SSE and even simple request-response providers)
- Great model list endpoint with all the information you need even from
  providers that don't support this!

Please use web sockets, it fixes latency and prompt caching issues.

### Supported providers

- **Native dialects:** Anthropic, Google Gemini, Vertex AI, Cohere, Ollama, LM Studio.
- **Decisions:** TypeSafe JEV (`typesafe`, alias `jev`) and OpenRouter.
- **Another llmleaf node** (`llmleaf`): chains nodes, e.g. a regional node in front of a central
  gateway. Every modality maps through, and realtime sessions use the upstream's WebSocket with an
  HTTP chat fallback.
- **OpenAI-wire family:** OpenAI, Meta Model API (Muse), OpenRouter, Requesty, Groq, DeepSeek, xAI (Grok), Mistral,
  Together, Fireworks, Perplexity, Cerebras, Z.AI (GLM), Moonshot (Kimi), MiniMax, Amazon Bedrock,
  Hugging Face Inference Providers, DeepInfra, Cloudflare Workers AI, OCI Generative AI,
  Databricks Model Serving, NVIDIA NIM, Baidu AI Cloud Qianfan, Azure OpenAI.
  Moonshot additionally gets a dedicated provider layer that rewrites tool JSON schemas into the
  upstream's restricted "moonshot flavored JSON schema" (standard Pydantic/zod output otherwise 400s).
  Subscription plans ride dedicated kinds where the vendor gives them their own endpoint:
  `zai-coding` (GLM Coding Plan, `/api/coding/paas/v4`) and `kimi-coding` (Kimi for Coding,
  `api.kimi.com/coding/v1`); MiniMax's Token Plan shares the standard endpoint, so
  `minimax-token-plan` is an alias of `minimax` (only the key differs).
- `echo` for local testing.

### Upstream OAuth 2

Providers whose upstream takes OAuth 2 access tokens can authenticate with them instead of a static
key: Anthropic and OpenAI (workload identity federation), Azure OpenAI (Microsoft Entra ID), Vertex
AI and the Gemini API (Google service accounts or user credentials), Databricks (OAuth M2M), Hugging
Face (OAuth apps), and another llmleaf node that validates JWTs with `[oauth]`. Add a `[providers.oauth]` block and llmleaf mints the token,
caches it, and refreshes it before it expires. The kind fills in its identity platform's token
endpoint and scope, so the block usually holds only your client credentials:

```toml
[[providers]]
name = "azure"
kind = "azure-openai"
endpoint = "https://my-resource.openai.azure.com"
settings = { tenant_id = "00000000-0000-0000-0000-000000000000" }

[providers.oauth]
grant = "client_credentials"
client_id = "env:AZURE_CLIENT_ID"
client_secret = "env:AZURE_CLIENT_SECRET"
```

Grants: `client_credentials`, `refresh_token` (a rotated refresh token is kept), `jwt_bearer` (an
RS256 assertion signed here, or an external identity token passed through), and `token_exchange`
(RFC 8693). A Google JSON key file works as is: `credentials_file = "/etc/llmleaf/sa.json"`.

Workload identity federation trades a token your platform already issues (a Kubernetes projected
service-account token, a GitHub Actions OIDC token, a cloud ID token) for a short-lived Anthropic or
OpenAI API token, so no API key is stored anywhere. llmleaf re-reads `subject_token_file` on every
exchange, so the platform's rotation is picked up:

```toml
[[providers]]
name = "anthropic"
kind = "anthropic"

[providers.oauth]
grant = "jwt_bearer"
subject_token_file = "/var/run/secrets/anthropic/token"
extra_params = { federation_rule_id = "fdrl_...", organization_id = "..." }
```

OpenAI takes `grant = "token_exchange"` with `extra_params = { identity_provider_id = "...",
service_account_id = "..." }`.

llmleaf can also be the identity provider itself. With an `[issuer]` section it signs a short-lived
token for each consumer key (`sub = "llmleaf:key:<key id>"`) and trades it upstream, so agents keep
using their llmleaf keys while each key acts as its own upstream service account:

```toml
[issuer]
issuer = "https://llmleaf.example.com"
signing_key_file = "/etc/llmleaf/issuer.pem"   # RSA or P-256 (PKCS#8)
serve_discovery = true                          # optional: serve /.well-known/openid-configuration

[[providers]]
name = "claude"
kind = "anthropic"

[providers.oauth]
grant = "jwt_bearer"
self_issued = true
extra_params = { federation_rule_id = "fdrl_default", organization_id = "..." }

[[providers.oauth.key_params]]          # a different rule (service account) for team A
keys = ["team-a-*"]
extra_params = { federation_rule_id = "fdrl_team_a" }
```

Register the issuer upstream with the JWKS from `llmleaf issuer-jwks [config]`, or, with
`serve_discovery`, let the upstream fetch it from llmleaf (it must then be reachable over public
HTTPS). A kind that only takes static keys refuses the block at
startup. `llmleaf.example.toml` lists every field.

## Quick start

```sh
# Run with the embedded dev config (echo provider, key `local-dev:s3cret`)
cargo run -p llmleaf

# …or point at your own config
cargo run -p llmleaf -- llmleaf.toml
```

Copy `llmleaf.example.toml`, fill in provider credentials (use `env:VAR` indirection — secrets
never live in the file), and pass it as the argument. Container image: `docker buildx bake image`
(listens on `:8080`). Send a request:

```sh
curl localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $(printf 'local-dev:s3cret' | base64)" \
  -d '{"model":"demo","messages":[{"role":"user","content":"hi"}]}'
```

> Base64 the `id:password` credential with **no trailing newline** — use `printf` (or `base64 -w0`),
> not `echo`. A stray newline is encoded into the value, so the decoded password becomes `pw\n` and
> fails the hash check → `401 unknown api key`, even when the configured `pw_hash` is correct.

See `llmleaf.example.toml` for the full configuration surface (providers, routes, keys, control plane).

## API surface

Consumer endpoints (OpenAI-compatible unless noted):

| Endpoint | Purpose |
|----------|---------|
| `POST /v1/chat/completions` | Chat (SSE streaming) |
| `POST /v1/messages` | Anthropic Messages dialect |
| `POST /v1/responses` | OpenAI Responses dialect (encrypted stateless replay and proxied `store`/`previous_response_id`; GET remains a 404-by-design stub) |
| `POST /v1/embeddings` | Embeddings |
| `POST /v1/rerank` | Rerank (Cohere/Jina/OpenRouter dialect) |
| `POST /v1/decisions`, `POST /api/alpha/decisions`, `POST /v1/systemone` | Decisions (OpenRouter and TypeSafe JEV dialect) |
| `POST /v1/audio/speech`, `GET /v1/audio/voices` | Text-to-speech |
| `POST /v1/audio/transcriptions` | Speech-to-text |
| `GET /v1/realtime` | OpenAI Realtime (WebSocket) |
| `POST /v1/batches`, `GET /v1/batches/{id}[/results]` | Batch jobs (ids HMAC-signed + owner-bound with `[server].batch_id_secret`) |
| `GET /v1/models`, `GET /v1/openapi.json`, `GET /healthz` | Discovery & health |

Read-only admin (optional token): `GET /admin/routes`, `/admin/health`, `/admin/keys`.
Official client SDKs for 6 languages live in [`clients/`](clients/).

Native API compaction is opt-in. `GET /v1/models` includes `supports_compaction` for every entry.
The flag uses the primary provider's model capabilities and configured API. Without an override,
it is `false` when support is unconfirmed, including when the provider catalog cannot be fetched.

For an OpenAI-compatible provider whose API supports native Responses compaction, declare it with
`settings = { chat_api = "responses", supports_compaction = true }`. This overrides the catalog flag
for that provider's language models, including configured routes whose upstream catalog is unavailable.
Set `supports_compaction = false` to report no support. Omit the setting to use detected support.
Compaction still requires an explicit request setting and an upstream that implements it.

For Claude, send `compaction: {"type":"summarize"}` to `/v1/messages` for on-demand compaction,
or `context_management: {"edits":[{"type":"compact_20260112"}]}` for threshold compaction.
llmleaf sends the required beta header and preserves returned compaction blocks and signatures.
For on-demand compaction, replace the summarized transcript with the returned block, keep the
same system prompt and tools, then append the next turn. See the
[Claude compaction docs](https://platform.claude.com/docs/en/build-with-claude/compaction).

For OpenAI Responses, send `context_management: [{"type":"compaction","compact_threshold":200000}]`
to `/v1/responses`. Replay the returned encrypted compaction items with their IDs, or continue
with `previous_response_id`. llmleaf preserves those items in collected and streaming responses.
This supports inline compaction. The standalone `/v1/responses/compact` endpoint is not exposed.
See the [OpenAI compaction docs](https://developers.openai.com/api/docs/guides/compaction).

The chat-completions surface accepts these native request fields for routes that support them.
It returns compaction blocks in the `message.compaction` array or streamed `delta.compaction`
array. Replay those blocks as `message.compaction` on the next request.

### Decisions

Send `model`, `state`, and named `questions` to `/v1/decisions`. The OpenRouter path
`/api/alpha/decisions` and JEV path `/v1/systemone` accept the same body. Questions can
use `noul`, `choice`, or `score`, including structured instructions and criteria.
Responses preserve answers, probabilities, confidence, and provider-reported usage.

The `jev` route in `llmleaf.example.toml` uses OpenRouter. To call TypeSafe directly,
add a provider with `kind = "typesafe"`, `credential = "env:TYPESAFE_API_KEY"`, and
route to it with upstream model `jev-latest`. The `jev` provider kind is an alias
for `typesafe`. Decisions use the same key permissions and fallback rules as chat.
Set `LLMLEAF_API_KEY` to a consumer bearer token allowed to use the `jev` route.

```sh
curl localhost:8080/v1/decisions \
  -H "Authorization: Bearer $LLMLEAF_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"jev","state":"The export button does nothing.","questions":{"bug":{"type":"noul","instructions":"Does this report broken software?"}}}'
```

Use `GET /v1/models?type=decisions` to list models identified as producing decisions.
Their `architecture.output_modalities` contains `"decisions"`, and their
`architecture.modality` is `"text->decisions"`. Configured aliases use metadata from
their primary upstream target. Models without known metadata are excluded from
this filter, including pinned TypeSafe versions absent from its catalog.

API references: [OpenRouter decisions](https://openrouter.ai/docs/api/api-reference/alphadecisions/submit-a-decisions-questions-and-answers-request)
and [TypeSafe JEV](https://docs.typesafe.ai/api).

For an example with all three question types, run
`cargo run -p llmleaf --example decisions -- --state "The export button does nothing."`
against a server with the `jev` route configured.

## Architecture

Two strictly separated planes. The **core** (data plane) is a Compio/Cyper server: ingress,
control-plane background I/O, and provider HTTP run on Compio. The separate `llmleaf-web`
control-plane app intentionally remains Tokio/Axum; its narrow compatibility bridges never put a
Tokio reactor or I/O loop in the data plane. The control plane is reached only outbound — the core
pulls identity/verdicts/topology and pushes usage, never the reverse. A pulled topology
(`[control.topology]`) lets the controller also serve provider and route configuration, diffed
against the previous pull on every refresh so resources are added, updated, and removed
incrementally on top of the immutable config file. See [SOUL.md](SOUL.md) for the full design
constitution. To build a compatible controller, see the
[external control-plane implementation guide](docs/external-control-plane.md).

```mermaid
flowchart LR
  Cons["Consumers<br/>OpenAI · OpenRouter · Anthropic"] --> Surf["Compat surfaces"]
  subgraph Core["llmleaf core — data plane"]
    direction LR
    Surf --> Auth["authenticate"] --> In["map in"] --> Route["route + fallback"] --> Stream["stream"] --> Out["map out"] --> Ev["emit events"]
  end
  Route --> Prov["Providers<br/>compiled-in traits · WASM plugins"]
  Prov --> Up["LLM providers"]
  Ctrl[["Control plane (outbound)"]]
  Auth -. "pull identity / verdicts" .-> Ctrl
  Route -. "pull topology (providers + routes)" .-> Ctrl
  Ev -. "push usage" .-> Ctrl
```

## AI Disclosure
This project is being developed with AI assistance.

## License

Copyright (C) 2026 Fionn Langhans <fionnlanghans@codefionn.eu>.

llmleaf and its clients are dual-licensed under either the
[MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), at your option.
