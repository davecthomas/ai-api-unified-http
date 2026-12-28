# ai-api-unified-http 3.10.0

HTTP interface to the [ai-api-unified](https://github.com/davecthomas/ai-api-unified)
Python library, for web apps and other non-Python consumers. One implementation
of provider logic, pricing, model lifecycle, and middleware — exposed over
REST, with TypeScript clients generated from the OpenAPI spec.

Every documented endpoint is live. See
[docs/requirements.md](docs/requirements.md) for scope and
[docs/technical-design.md](docs/technical-design.md) for the endpoint-to-library
mapping.

## Architecture

```mermaid
flowchart TB
    client["Browser / web app"]

    subgraph gcp["Google Cloud"]
        run["<b>ai-api-unified-http</b><br/>this repo, on Cloud Run<br/>auth → rate limit → caller context → routes"]
        lib["ai-api-unified"]
        secrets["Secret Manager"]
        logs["Cloud Logging"]
        build["Cloud Build → Artifact Registry"]
    end

    providers["Anthropic · OpenAI · Google · Bedrock · Voyage"]

    client -->|"fetch + SSE, Bearer key"| run
    run -->|"in-process import"| lib
    secrets -->|"provider keys"| run
    lib -->|"cost events"| logs
    build -.->|"image"| run
    lib --> providers

    style run stroke-width:4px
```

The service is a thin adapter. Provider logic, pricing, lifecycle enforcement,
and middleware all stay in the library.

## Setup

Requires Python `>=3.11,<3.14` and [Poetry](https://python-poetry.org/). The
provider SDKs arrive as extras of the pinned library, so there is nothing
separate to install.

```bash
poetry install --extras dev
make env            # copies a .env from a sibling ai_api_unified checkout, if you have one
```

`make env` looks for a checkout of the library beside this one and copies its
`.env`, because the provider variable names are identical, so a file that works
there works here. With no such checkout it says so and points at
[`env_template`](env_template), which is the path that needs nothing but this
repo. Either way it refuses to overwrite an existing `.env`.

`.env` holds secrets and the service's own settings. Everything else the
library needs (engines and default models, the fallback chain, the thinking
level, the voice engine, the middleware profile) lives in
[`config/models.json`](config/models.json), the library's `models.json`
format, which the service points the library at when `AI_MODELS_CONFIG` is
unset. The shipped file selects `claude` for completions, Gemini embeddings,
images, and video, and OpenAI voice, with cost emission on. Every capability
needs its engine here: the library has no default provider for images or
video, and a deployment sets no selection keys in its environment. Edit the
file to change a default, and check it with the library's validator:

```bash
poetry run python -m ai_api_unified.config_schema validate config/models.json
```

`AI_MODELS_ENV` picks an entry under `environments` in the file and merges it
over the rest (objects merge; lists and values replace). The shipped `dev`
entry makes Gemini the completions engine with an OpenAI fallback, for local
work; production sets no `AI_MODELS_ENV` and gets the file as written. For
your own local choices, put `AI_MODELS_ENV=dev` in `.env` and edit that
entry, rather than setting selection keys.

The pre-3.x selection keys (`COMPLETIONS_ENGINE`, `COMPLETIONS_FALLBACKS`,
`AI_VOICE_ENGINE`, ...) still work and still win over the file, which is what
a startup warning like `COMPLETIONS_FALLBACKS is set in the environment or
.env` means. To clear it, move each value into the `dev` entry (or the
shipped defaults), comment the line out of `.env`, and set
`AI_MODELS_ENV=dev`. Don't follow the warning's own advice to run the
library's `migrate2json.py` here. It writes a `./models.json` this service
does not read, because the service points `AI_MODELS_CONFIG` at
`config/models.json`. Run with `--out config/models.json --force`, it
overwrites the shipped file and drops its middleware list, and then the
service refuses to start because no cost events would be emitted.

`.env` is a local-development convenience. It is read at startup when present,
and real environment variables always win, so a deployment supplying its own
configuration is never overridden. Deployments ship no `.env` — see
[Deploy](#deploy).

### Startup checks

The service checks its configuration before it takes a request, so a mistake
stops the deploy rather than failing calls later. It refuses to start when:

- **An `HTTP_*` setting has a value of the wrong kind** (2.5.0). Numbers must
  be whole numbers of 0 or more (`HTTP_SECRET_CACHE_SECONDS` may have a
  decimal point). On/off settings take `1`, `true`, `yes`, `0`, `false` or
  `no`. `HTTP_SECRET_BACKEND` takes `gcp` or `file`. `HTTP_MCP_SERVERS` and
  `HTTP_FILE_SEARCH_STORES` must be JSON objects. Before 2.5.0 a bad number
  quietly became the default and an unknown on/off value read as off. The
  error names every bad setting at once; it never repeats the value of one
  that can hold a secret. An `HTTP_*` name the service does not read gets a
  warning naming the closest real one, such as `HTTP_RATE_LIMT ... did you
  mean HTTP_RATE_LIMIT?`.
- **Cost events would be lost**, or **authentication is not configured** (see
  [Middleware and cost events](#middleware-and-cost-events) and
  [Authentication](#authentication)).
- **The fallback chain names an engine or a reason that does not exist** (see
  [Model fallback](#model-fallback)).
- **The router's `followup` is `"ratchet"`** (2.5.0). See
  [Difficulty routing](#difficulty-routing).
- **A default model is retired or missing** (2.5.0). Startup builds the
  default completions, image and video clients, all at once, waiting at most
  30 seconds for each. It refuses a default the library's catalog lists as
  retired, one the provider answers 404 for, and a completions default the
  library's model check finds missing. With `model_check.mode` set to
  `"strict"`, a missing fallback, tier or classifier model is refused too,
  since strict mode fails every `auto` call over it; under the default,
  `"prune"`, the library drops it with a warning. A missing provider key, a
  timeout or an outage only logs a warning: a deployment may never use images,
  and an outage passes. The builds also warm the clients the first requests
  use.

### The service's secret

Some features need a secret that only this service knows: a long random value
in the `HTTP_USER_TOKEN_SECRETS` setting. It never leaves the service. The
service uses it to stamp what it hands out, and checks the stamp when it comes
back. Only the service can make a stamp that matches.

You need it for:

- **Batches** (3.0.0). The service stamps each batch id for the app that
  submitted it, so only that app can read, collect or cancel the batch.
  Without the secret, every `/v1/batches` endpoint answers 503. See
  [Batches](#batches).
- **User tokens.** Without the secret, `POST /v1/user-tokens` answers 503. See
  [User tokens](#user-tokens-one-user-from-a-browser).
- **Code sandboxes kept across turns.** See [Built-in tools](#built-in-tools).

Make one with:

```bash
openssl rand -hex 32
```

It must be at least 32 characters. Keep it in the environment, never in a file
in the repo. Locally, put it in `.env`. On Google Cloud, `make
gcp-service-secret` creates it in Secret Manager (see [Deploy](#deploy)). On
another host, store it with your other secrets.

To change it, put the new value first and keep the old one after a comma:
`HTTP_USER_TOKEN_SECRETS=new,old`. The first value stamps, and the service
accepts every value listed. Drop the old value once you have collected its
batches and its tokens have expired. If you drop it sooner, every batch id and
token it stamped stops working.

Startup logs whether batches and user tokens are on.

### Authentication

Every `/v1` endpoint spends provider credits, and callers never hold provider
keys, so an unauthenticated endpoint lets anyone spend against your provider
account. The service refuses to start unless authentication is configured or
explicitly turned off.

`HTTP_API_KEYS` takes comma-separated entries, each `label:key` or a bare
`key`. The label names the calling application in logs and authenticates
nothing. Several keys can be live at once, so a caller can be rotated or
revoked without disturbing the rest.

```bash
HTTP_API_KEYS="webapp:$(openssl rand -hex 32),batch:$(openssl rand -hex 32)"
curl -H "Authorization: Bearer $KEY" "http://localhost:8080/v1/models?engine=claude"
```

`/health`, `/healthz`, `/readyz`, `/openapi.json`, `/docs`, and `/redoc` need
no key.
Health answers load balancers that hold no credential, and the OpenAPI document
is what the TypeScript client is generated from.

`HTTP_AUTH_DISABLED=1` turns authentication off for local work, and the service
warns on every start that any caller can spend credits.

### Rate limiting

`HTTP_RATE_LIMIT` caps requests per key per window, defaulting to 60 per 60
seconds. Authentication answers who may call; this answers how much they may
spend. A leaked key otherwise runs up an unbounded bill.

With `HTTP_REDIS_URL` set, the count lives in Redis, so every worker and every
instance shares one budget per key. Without it, the count lives in process
memory and is per worker: the effective ceiling is the limit times the number
of workers and instances. If Redis is set but unreachable, requests are counted
per worker and served, and a warning is logged. `HTTP_RATE_LIMIT=0` disables
the limiter.

Responses carry `X-RateLimit-Limit` and `X-RateLimit-Remaining`; a 429 adds
`Retry-After`.

Requests that fail authentication are counted too, against the caller's
address, and answer 429 once that address is over budget. They never reach the
per-key counter, so without this a caller holding no key could retry without
limit and spend the deployment's log budget doing it.

The address comes from the socket by default. Behind a proxy that is the
proxy, putting every caller in one bucket, so set `HTTP_CLIENT_IP_FROM_XFF=1`
to read `X-Forwarded-For` instead. Only its last entry is read, because a
proxy appends the address it accepted the connection from and everything
earlier is whatever the client sent. `make gcp-deploy` sets this.

### Request size

`HTTP_MAX_REQUEST_BYTES` caps the request body, defaulting to 1 MiB, and a
larger one is refused with 413 before the body is read. The rate limiter
bounds how often a caller spends and says nothing about how much any one call
costs, so without this a single request can cost more than the rest of the
window put together.

The routes that take images and files (`/v1/completions`, `/v1/structured`,
`/v1/conversations/turn`, `/openai/v1/chat/completions`,
`/openai/v1/responses`, and from 3.6.0 `/v1/videos`) use
`HTTP_MAX_MEDIA_REQUEST_BYTES` instead, 28 MiB by default (from 1.38.0). That
fits the library's 20 MB of inline media per
message once base64 grows it by a third. It is never below
`HTTP_MAX_REQUEST_BYTES`, and `HTTP_MAX_REQUEST_BYTES=0` turns both off.

The larger limit is for images and PDFs only (from 1.40.1). Everything else
in the request, text files included since they reach the model as text, is
held to `HTTP_MAX_REQUEST_BYTES`, and more is a 413. A body sent chunked,
without `Content-Length`, is also held to `HTTP_MAX_REQUEST_BYTES`, because
it has to be read before authentication can refuse it; a media upload over
that declares its length, which HTTP clients do for a JSON body.

A request that arrives chunked declares no length, so the service reads its
body up to the limit before the route sees it and answers 413 as soon as it
goes over. The per-field limits in the OpenAPI document apply once the body is
parsed. Those limits — 200,000 characters for a prompt, 256 embedding inputs, 500 messages —
are part of the published contract rather than deployment configuration, since
the generated client is built from that document and would otherwise differ
per deployment.

### Run grants

A run grant lets an agent make model calls for one run without holding an API
key. The application that starts the run (the issuer) asks for a grant with
its API key and gets back a **grant key**, which it hands to the agent. The
grant key:

- opens only `POST /v1/conversations/turn`; every other endpoint answers 403
- runs every turn on the grant's engine and model, whatever the request body
  names, so the body can leave `engine` and `model` out. A turn never moves
  to a [fallback model](#model-fallback) (3.0.0), so the spend limit counts
  every turn.
- stops working once the run has spent its `spend_limit_usd` (402
  `run_grant_spend_limit`), when the grant expires, or when the issuer
  revokes it (401)
- cannot use [built-in tools](#built-in-tools)
  (403): web fetch reads any URL the conversation names, which would take the
  run past its sandbox

Grants need Redis, because the service runs as several processes and a grant
issued by one must work on all of them. Set `HTTP_REDIS_URL`; without it the
service runs as before and `/v1/run-grants` answers 503. `HTTP_REDIS_PREFIX`
(default `ai-api-unified-http:`) namespaces the keys. Redis stores a hash of
each grant key, never the key itself.

```bash
# The issuer asks for a grant. The response holds the grant key, once.
curl -X POST http://localhost:8080/v1/run-grants \
  -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"run_id": "run-42", "engine": "claude", "model": "claude-haiku-4-5",
       "spend_limit_usd": "0.50", "ttl_seconds": 900, "workflow_id": "task-42"}'

# The agent makes turns with the grant key.
curl -X POST http://localhost:8080/v1/conversations/turn \
  -H "Authorization: Bearer $GRANT_KEY" -H 'content-type: application/json' \
  -d '{"system_prompt": "Be brief.", "messages": [{"role": "user", "content": "hi"}]}'

# The issuer reads the spend, then revokes the grant when the run ends.
curl http://localhost:8080/v1/run-grants/run-42 -H "Authorization: Bearer $KEY"
curl -X DELETE http://localhost:8080/v1/run-grants/run-42 -H "Authorization: Bearer $KEY"
```

Each turn response made with a grant key carries `run_grant`: the run's spend
so far, this turn included, and its limit. The check runs before each turn,
and a turn's cost is known only after it. From 1.40.4 a run takes one turn at
a time: a second turn sent while one is in flight gets 429
`run_grant_turn_in_flight` with `Retry-After: 1`, so a run passes its limit by
at most one turn. A turn that fails after the provider billed it (a cut-off
tool call, an output guardrail block) is charged what it cost, and every turn
is charged the request's whole billed total, discarded attempts included. A
turn's slot renews while it runs and frees itself within 30 seconds if an
instance never releases it. A turn answered
from the response cache adds nothing.

More rules:

- **Asking again for a live `run_id` with the same terms** returns a new key
  for the same grant, and earlier keys keep working, so an issuer can retry
  the request safely. Other terms or another issuer get 409.
- **An issuer sees only its own grants.** Another key's grant answers 404.
- **Revoking twice is fine.** The second answers 200 with `revoked: false`.
- **The grant attributes the cost.** Its `caller_id`, `session_id`,
  `workflow_id` and `tags` go on every cost event, with a `run_id` tag, and
  the `X-Caller-Id`, `X-Session-Id` and `X-Workflow-Id` headers are ignored.
- **Each run has its own request-rate budget**, so many runs from one issuer
  do not share the issuer's.
- **The model must have token pricing**, or the spend could not be counted,
  and the grant request answers 400.

### Model profiles: a caller's own provider keys

By default the service calls every provider with its own keys, from its
environment. An application whose users each bring their own provider keys
registers a **model profile** per user. A call made under a profile is served
with that user's keys and no other.

This is off until you configure it. With `HTTP_SECRET_BACKEND` unset and no
profile named, every call runs as it always has, on the service's keys.

A profile is a models document in the library's `models.json` format. It names
each provider key by a `credential_ref` and never holds a key:

```json
{
  "providers": {
    "anthropic": {"credential_ref": "user-42-anthropic"},
    "openai": {"credential_ref": "user-42-openai"}
  },
  "completions": {"fallbacks": ["claude:claude-haiku-5-5", "openai:gpt-6-luna"]},
  "deny": ["claude:claude-opus-*"]
}
```

A user has at most one key per provider: `openai`, `anthropic`, `google`,
`openai_compatible`, `azure_openai`, `azure_speech`, `aws` (from 1.27.0), and
`voyage`, `elevenlabs`, and `typesafe` for `jev` (from 1.27.1). The `aws`
secret is JSON, not a key string:

```json
{"access_key_id": "AKIA...", "secret_access_key": "...", "session_token": "...", "region": "us-east-1"}
```

`session_token` and `region` are optional. The region falls back to the
service's `AWS_REGION`. Any other field, or a secret that is not this JSON,
is refused when the profile is registered, with 424
`profile_credential_invalid`.

```bash
# Register it. Idempotent: the same document again changes nothing and returns
# the same content_hash, so an issuer can send its copy before every use.
curl -X PUT http://localhost:8080/v1/model-profiles/user-42 \
  -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d @profile.json

# A run served with that user's keys.
curl -X POST http://localhost:8080/v1/run-grants \
  -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"run_id": "run-42", "engine": "claude", "model": "claude-sonnet-5-5",
       "spend_limit_usd": "0.50", "profile_id": "user-42"}'

# One call of the application's own, served with that user's keys.
curl -X POST http://localhost:8080/v1/structured \
  -H "Authorization: Bearer $KEY" -H "X-Model-Profile: user-42" \
  -H 'content-type: application/json' -d @request.json
```

**What a profile decides.** Its keys, its fallback chain
(`completions.fallbacks`), its `allow` and `deny` lists and its thinking
level. The service's own chain is not applied to a profile's call. A fallback
on a provider the profile names no `credential_ref` for is dropped.

**What it does not decide.** The engine and model of a call are the request's,
or the run grant's pin. A profile's `router` section applies only when the
request asks for routing with `engine: "auto"` (see
[Difficulty routing](#difficulty-routing)); a call that names a model runs on
it. `providers.*`
settings other than `credential_ref`, `completions.retry_policy` and
`middleware` stay the service's own.

**Naming a profile.**

- A run grant: `profile_id` on `POST /v1/run-grants`. The grant records the
  profile and the `content_hash` of its version at issue (`profile_hash`), and
  every turn of the run uses that version. A profile replaced or deleted
  later does not change a live run; revoke the grant to stop one. Asking again
  for a live `run_id` with another `profile_id`, or with none, answers 409.
  The grant is refused at issue when the profile names no key for the pinned
  engine's provider, or when that key cannot reach the pinned model.
- A call with an API key: the `X-Model-Profile: <profile_id>` header on
  `POST /v1/completions`, `/v1/structured`, `/v1/conversations/turn`, and,
  from 1.27.0, `/v1/embeddings`, `/v1/tokens/count`, `/v1/images`,
  `/v1/videos`, `/v1/speech`, `GET /v1/voices`, and the OpenAI-compatible
  `/openai/v1/chat/completions` and `/openai/v1/embeddings`, from 1.37.0
  `POST /v1/route`, from 1.41.0 `POST /v1/transcriptions` and
  `GET /v1/transcriptions/engines`, and from 1.42.0
  `GET /v1/speech-to-speech/capabilities` and the `WS /v1/speech-to-speech`
  upgrade, and from 3.6.0 the four `/v1/classify/` routes,
  `POST /v1/route/preview`, `POST /v1/embeddings/multimodal` and
  `GET /v1/embeddings/capabilities`, and from 3.8.0 `/v1/speech/stream`,
  `/v1/speech/dialogue` and `/v1/speech/dialogue/stream`. The profile's
  current version is used. On any other endpoint, batches included, the
  header answers 400 `model_profile_not_supported`, since the call would run
  on the service's own keys.
- Images take their engine from the profile's `images.engine`. Voice takes the
  request's `engine` (3.6.0), else the profile's `voice.engine`, and a video request with no `engine` takes `videos.engine`.
  With none set, the library's default engine for the capability is used,
  and it still needs a key in the profile. A video job runs to the end on the
  client built for its request; the key is never stored with the job.
- Never the agent. A grant key that sends `X-Model-Profile` answers 403, and
  no request body names a profile or a key.

An API key sees and uses only the profiles registered under its own label.
The label is therefore what separates one application's profiles and secrets
from another's: give every key in `HTTP_API_KEYS` its own label. Keys with no
label share the label `unnamed`, and so share profiles.
Profiles live in Redis with the run grants, so they need `HTTP_REDIS_URL`.

**Where the keys are.** `HTTP_SECRET_BACKEND` names the store:

| Backend | Settings | The key for `(label, credential_ref)` is |
|---|---|---|
| `gcp` | `HTTP_SECRET_GCP_PROJECT` (required), `HTTP_SECRET_PREFIX` (default `aiapi-`) | the latest version of Secret Manager secret `<prefix><label>--<credential_ref>` |
| `file` | `HTTP_SECRET_DIR` (required) | the content of the file `<dir>/<label>/<credential_ref>` |

`<label>` is the label of the API key that registered the profile, so one
application can never name another's secret. A `credential_ref` is letters,
digits, `.`, `_` and `-`, starts and ends with a letter or digit, and holds no
`--`. With `gcp`, the label and the reference may not contain `.`, which
Secret Manager ids do not allow.

For `gcp` the service authenticates with Application Default Credentials: the
service account of the VM or of the Cloud Run service. That account needs
`roles/secretmanager.secretAccessor` on the secrets (grant it per secret, or
on the project with an IAM condition on the `<prefix><label>--` name prefix).
A Compute Engine VM also needs the `cloud-platform` access scope.

```bash
printf '%s' "$USER_ANTHROPIC_KEY" | gcloud secrets create \
  aiapi-muxxy--user-42-anthropic --project "$PROJECT" --data-file=-
```

A key is kept in the service's memory for `HTTP_SECRET_CACHE_SECONDS` (default
300; 0 reads the store every time), so a rotated key is picked up within that
time. Registering a profile always reads the store. `HTTP_PROFILE_POOL_MAX`
(default 256) bounds how many profile clients a worker keeps.

A key is never written to a profile, a log line, an error, a cache key or
Redis. Only the secret store and this process's memory hold it.

**When a key fails.** The call fails. The service's own key is never used in
its place. These answer with `profile_id` and, where one key is at fault,
`credential_ref` in the error body:

| Status | `error` | Meaning |
|---|---|---|
| 424 | `credential_unavailable` | The secret is missing, empty, disabled, or the service's account may not read it |
| 424 | `credential_rejected` | The provider refused the key (its 401 or 403) |
| 424 | `credential_quota_exhausted` | The key's account is out of quota or credit |
| 424 | `profile_missing_credential` | The profile names no `credential_ref` for the engine's provider |
| 424 | `profile_engine_unsupported` | The engine does not take a per-caller key (such as `ollama`) |
| 424 | `profile_credential_invalid` | The `aws` secret is not the credentials JSON above |
| 424 | `profile_client_unavailable` | No client could be built with the key: the model is denied, retired, or the key cannot reach it |
| 404 | `model_profile_not_found` | No such profile under this API key |
| 409 | `model_profile_unavailable` | The version a grant was issued with is no longer stored; issue a new grant |
| 400 | `invalid_model_profile` | The document or a `credential_ref` is not valid, or the `router` sets `followup: "ratchet"` (see [Difficulty routing](#difficulty-routing)) |
| 503 | `secret_store_not_configured`, `secret_store_unavailable` | No backend is set, or it could not be reached |

A provider rate limit on the user's key stays 429 `provider_rate_limited`.
A streamed completion reports a failure in its terminal `error` event, as
without a profile.

**Cost.** Every cost event of a profile's call carries `tag_profile_id` and
`tag_credential_ref` (the reference of the key the requested engine used), so
spend can be reported per user and per key. The model check, the cooldowns
and the response cache are kept per user's keys: one user's rate limit,
rejected key or cached answer never affects another.

### Cost attribution per end user

An API key identifies a calling *application*, so a web app serving a thousand
users holds one key and produces one undifferentiated spend total. Three
optional headers split it:

| Header | Lands in the cost event as |
|---|---|
| `X-Caller-Id` | `caller_id`, prefixed with the key's label |
| `X-Session-Id` | `tag_session_id` |
| `X-Workflow-Id` | `tag_workflow_id` |
| `X-Team-Id` | `tag_team` (from 1.25.0) |
| `X-Project-Id` | `tag_project` (from 1.25.0) |

```bash
curl -H "Authorization: Bearer $KEY" -H "X-Caller-Id: user-42" ...
# cost event: {"caller_id": "webapp:user-42", "usd_cost": "0.000035", ...}
```

The caller id is prefixed with the API key's label, so two applications that
both number their users from one stay apart in the record. Without the header,
spend attributes to the application alone.

These identifiers attribute spend; they grant nothing. The service cannot
verify that `X-Caller-Id: user-42` is user 42, since the calling application
asserts it. That is sound for splitting a bill among a trusted caller's own
users and useless as access control, which remains the API key's job.

Values are length-bounded and stripped of control characters, since they reach
log lines and cost records. Send an opaque, stable id; an email address or a
name would end up in the cost sink.

A grant key's run takes all of these from its grant, never from headers: put
`team` and `project` in the grant's `tags`. A user token takes the caller from
the token (see below).

### Your own tags on a call's events

From 1.45.0, with ai-api-unified 4.11.0, every route that calls a model takes
an optional `tags` object. Use it to attach your own data about the call,
such as your customer, end-user or project ids. The library adds each tag to
every log event the call emits (input, output, error and cost) as a
`tag_<name>` field, so you can filter logs and split spend by it.

```bash
curl -H "Authorization: Bearer $KEY" -d '{"engine": "claude", "prompt": "hi",
  "tags": {"customer_id": "c-42", "feature": "summaries", "attempt": 2}}' \
  .../v1/completions
# cost event: {..., "tag_customer_id": "c-42", "tag_feature": "summaries",
#              "tag_attempt": "2"}
```

- **Rules.** At most 20 tags. Names are 1 to 64 lowercase letters, digits or
  underscores. Values are strings, numbers or booleans (logged as `true` or
  `false`), at most 128 characters as text, not blank, with no control
  characters. Nested objects and lists are refused.
- **Names the service sets are refused,** so a client cannot overwrite them:
  `team`, `project`, `run_id`, `profile_id`, `credential_ref`, `tenant` and
  `purpose` (which the library copies to top-level cost event fields), a run
  grant's own tags, and the library's `RESERVED_OBSERVABILITY_TAG_KEYS`
  (`caller_id`,
  `session_id`, `workflow_id`, `request_id`, `service`, `config_id`,
  `config_version`, `config_env`, `route_id`, `route_tier`, `route_method`,
  `router_role`, `candidate_index`, `model_pin`, `classifier_role`,
  `guardrail_check`, `guardrail_flags`, `speech_session_id`). Use a name of
  your own, such as `customer_project`.
- **What a call is for has its own field.** From 3.6.0 send `purpose` beside
  `tags`, not as a tag; see
  [The request id and record of an answer](#the-request-id-and-record-of-an-answer).
- **A refused tag is a 400** `invalid_tags`, checked before anything is
  spent. The body's `tag` names the tag at fault; it is absent when the tags
  as a whole are wrong (more than 20).
- **Send opaque ids,** never an email address or a name: values reach log
  lines and the cost sink as sent.
- Tags are never sent to the provider and are not part of the response cache
  key. A stream carries them to its last event, and a video job to its end.
  Batches carry them on the submission only.
- **Who may tag.** An API key, a user token and a run grant's key all may.
  Tags label the caller's own events and never move spend between the
  rollups' groups, which are key, team, project, user and model. Like
  `X-Caller-Id`, a tag is the caller's assertion: a browser or a sandbox
  can send any name that is not reserved. Split your own trusted traffic
  by tags; do not bill a customer on a tag a browser or a sandbox sent.
- `/openai/v1/chat/completions` and `/openai/v1/responses` read OpenAI's
  `metadata` as the call's tags. OpenAI accepts metadata these rules refuse
  (mixed-case names, values up to 512 characters), so such metadata is left
  off the events with a warning, and the request is served.
- Speech-to-speech takes `tags` in `session.start`; they cover the whole
  session.
- **OpenTelemetry.** Exported logs carry the tags in their payload. With the
  library's `structured_fields` on, add `"structured_field_allowlist":
  ["tag_*"]` to the observability settings to export them as attributes and
  on spans; they stay out otherwise, as caller ids do.
- On ai-api-unified before 4.11.0 a request with tags is refused with 400
  `invalid_tags`, and OpenAI `metadata` is ignored; requests without tags
  are served as before.

### User tokens: one user, from a browser

An API key cannot go to a browser: it opens every endpoint on the
application's budget, and `X-Caller-Id` is whatever the browser sends. Instead,
the application's backend mints a short-lived token for a user it has signed
in, and the browser calls the service with that token:

```bash
curl -X POST "$BASE/v1/user-tokens" -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user-42", "capabilities": ["completions"],
       "models": ["claude", "auto"], "ttl_seconds": 900}'
# {"token": "ut_...", "expires_at": "...", ...}
```

The service enforces what the token says, whatever the browser sends:

- **The user.** Every call is attributed to `<key label>:<user_id>`.
  `X-Caller-Id`, OpenAI's `user` field, and the `X-Team-Id` and `X-Project-Id`
  headers are ignored. Images, video, and speech it produces are stored under
  the user, so another user of the same application cannot fetch them.
- **The capabilities.** `completions` opens completions, structured output,
  conversation turns, token counts, route previews (3.6.0), and
  OpenAI-compatible chat; `embeddings` the embeddings routes; `classification` (3.6.0) the
  [classify routes](#classification); `images`, `videos`, and `speech` their
  routes and the artifacts they produce; `speech_to_speech` the
  [speech-to-speech socket](#speech-to-speech) and its capabilities. Anything
  else, minting tokens and run grants
  included, answers 403. `GET /openai/v1/models` is always open.
- **The models.** `models` lists `<engine>` for any of an engine's models,
  `<engine>:<model>` for one, and `auto` for
  [difficulty routing](#difficulty-routing). A completions, embeddings or
  classification call outside the list answers 403. A request that leaves
  `model` out needs the bare engine. A classification call may leave `engine`
  out, but not with a token that has a list: it answers 403 until the request
  names its engine. A speech or `/v1/voices` request that names its
  `engine` (3.6.0) must have it on the list too; one that names none uses the
  deployment's voice engine. Omit `models` to allow any. A call made with a token that has
  a `models` list never moves to a [fallback model](#model-fallback) (3.0.0):
  the service checked the list against the model the request named.
- **The profile.** `profile_id` names one of the key's model profiles, which
  the token's calls run under. `X-Model-Profile` with a token answers 403.
- **The lifetime.** 15 minutes by default, at most an hour.
- **The rate limit.** Each user counts on their own, so one browser cannot
  spend the application's whole budget.

The service signs each token with [its secret](#the-services-secret) and
stores none of them. To change the secret, put the new value first and remove
the old one an hour later, once its tokens have expired. Removing the issuing
API key from `HTTP_API_KEYS` ends its tokens too.

`POST /v1/user-tokens/revoke` with `{"user_id": ...}` refuses every token the
key minted for that user up to now. It needs `HTTP_REDIS_URL`. With Redis set,
every token request checks it, and a Redis that cannot be reached answers 503
rather than accept a token that may be revoked.

### Cost rollups

From 1.25.0, with `HTTP_REDIS_URL` set, each request's cost is added to
per-day counters in Redis, and `GET /v1/costs/summary` reads them back:

```bash
curl -H "Authorization: Bearer $KEY" \
  "https://<host>/v1/costs/summary?group_by=team&from=2026-11-01&to=2026-11-30"
```

```json
{
  "from": "2026-11-01", "to": "2026-11-30", "group_by": "team", "currency": "USD",
  "total": {"usd": "412.18", "requests": 18234, "failed": 41,
            "unpriced_requests": 0, "estimated_requests": 3,
            "input_tokens": 9123456, "output_tokens": 812345},
  "groups": [{"key": "search", "usd": "301.02", "requests": 12011, ...}]
}
```

- **`group_by`** is `user`, `team`, `project`, `key`, or `model`. `team`,
  `project`, and `user` also work as filters. Days are UTC, both ends are
  included, and a range is at most 400 days.
- **Dimensions.** The user is the caller id after the key label. The team is
  the `team` tag, or the key label without one. The project is the `project`
  tag, or `none`. The model is the `engine:model` that served the request.
- **Visibility.** An API key sees only the spend made with its own label. A
  key in `HTTP_ADMIN_KEYS` opens this route too and sees every key.
- **What is counted.** Each request is counted once, from its
  `ai_api_request_cost` event. A request the library could not fully price
  counts its priced part and adds to `unpriced_requests`. From 2.3.0
  (library 4.17.0) a request with a call priced from estimated tokens, a
  stream its caller left before OpenAI or Bedrock reported usage, adds to
  `estimated_requests`; its cost is in `usd`. Days counted before 2.3.0 show
  0 there.
- **Batches and transcriptions** count from 3.7.0 (library 4.28.0 and
  4.29.0), so requests and spend rise on the day you upgrade. A batch's cost
  is known when its results are fetched, so it counts on the day of the first
  fetch that succeeds, once however often the results are fetched. It goes to
  the caller, team and project of that fetch; send `X-Team-Id` and
  `X-Project-Id` with it, since tags on the submit call are not carried over.
  A batch whose results are never fetched is not counted.
- **Token counts.** A call to `/v1/tokens/count` counts as a request that cost
  nothing. From 3.7.0 the tokens it measured are not added to `input_tokens`.
- **Durability.** Counters are written from an in-process queue once a
  second, so the request path never waits on Redis. If Redis fails, that batch
  is dropped and logged as `cost_rollup.dropped`; the JSONL sink still has
  the spend.
- **Retention.** Counters expire after `HTTP_COST_ROLLUP_RETENTION_DAYS`, 400
  by default.
- Without `HTTP_REDIS_URL` the route answers 503 `cost_rollup_unavailable`.

### Middleware and cost events

Both belong to the library, configured by the `middleware` list in
[`config/models.json`](config/models.json). The
[library README](https://github.com/davecthomas/ai-api-unified) documents what
that list can contain. A YAML profile named by the library's deprecated
`AI_MIDDLEWARE_CONFIG_PATH` still wins over the file, and the startup check
below reads whichever one the library is using.

The service adds two behaviors:

- **It refuses to start when cost events would be lost.** The library emits one
  event per call, and `emit_cost` defaults to false, so a profile without it
  publishes nothing. Startup checks the resolved setting and the handler, then
  fails with `CostEventNotCapturedError` naming the fix.
- **PII redaction is off in the shipped profile.** Turn it on with
  `pii_redaction.enabled` in `config/models.json`; the setting is
  process-wide. From 2.4.0 (library 4.20.0) what it allows depends on its
  `direction`:
  - `input_only`, the shipped direction: the prompt, the system prompt and
    the caller's messages are redacted before they leave, including text
    files and the names of media parts (file bytes are not changed). The
    model's own earlier turns go back as they are. Streaming, conversations
    and built-in tools all work. Before 4.20.0 streaming calls returned 400
    and conversations were refused. From 3.0.1 (library 4.20.4) the router's
    classifier reads the redacted text too, on `/v1/route` and on routed
    calls, and so does each Claude batch request's system prompt.
  - `output_only` or `input_output`: the reply's `text` and `thinking_text`
    are redacted too. A streaming call returns 400, since redaction cannot
    be guaranteed across chunks. Conversation turns carry no
    `conversation_token`, because the token would hold the model's
    unredacted turn. From 3.0.1 (library 4.20.4) built-in tools' results
    are redacted too: each source's URL and title, and each built-in tool
    call's input, output and file names. Images and other binary files keep
    their bytes. Tool call arguments come back as the provider returned
    them, because your own tool runs on them.

`HTTP_COST_LOG_PATH` sets where cost events go. It defaults to the file
`cost-events.jsonl`, one JSON object per line. Set it to `-` (3.1.0) to write
each event as one JSON line to standard output instead. The image sets `-`,
so on Cloud Run each event lands in Cloud Logging with its fields, such as
`jsonPayload.usd_cost`, which you can filter and sum. The plain log line for
each event stays too, so OpenTelemetry log export still receives it. Filter
on `jsonPayload.event` to count each event once. Startup refuses to run when
the file cannot be written (3.1.0).

Two kinds of event land there. `ai_api_call_cost` is one provider call, as
before. `ai_api_request_cost` (library 3.3.0) is one request: its `calls`
list holds every provider call the request made (a failed attempt, each
fallback, a classifier), `total_usd` sums them, `wasted_usd` is what was
billed for answers nobody used, and `served_by` names the call whose answer
came back. Both carry the caller headers as `caller_id` and `tag_*` fields.

From 3.5.0 (library 4.26.0) each call says which model answered. `model` is
still the one asked for. Beside it, each item in `calls` and each
`ai_api_call_cost` event has two more fields:

- `provider_reported_model`: the exact model the provider named in its
  answer, such as a dated version of an alias.
- `provider_response_id`: the provider's own id for the answer.

Each is always present, and null when the provider reported none or the call
failed. `model` is never copied into them, so null means unknown, not "the
same as `model`". What each engine reports:

| Engine | `provider_reported_model` | `provider_response_id` |
| --- | --- | --- |
| `openai`, `openai-responses`, `azure-openai`, `openai-compatible`, `claude`, `google-gemini` | yes | yes |
| `bedrock` | null: Converse names no model | the AWS request id |
| OpenAI embeddings | yes | null |
| Gemini 3.8 speech (3.10.0) | yes | yes |
| Other embeddings, classification, images, video, other voice | null | null |

Neither field holds prompt or answer text.

From 3.6.0 (library 4.27.0) the `request_id` of these events is the HTTP
request's id: the one in the `X-Request-Id` response header and in the
answer's `request_id`, and the caller's own when a service key sent one. Each
`ai_api_call_cost` event has it as `tag_request_id`, and a response cache
hit's event has it too. Before 3.6.0 the library made the id and no answer
returned it. A routed call keeps the router's id as `tag_route_id`. See
[The request id and record of an answer](#the-request-id-and-record-of-an-answer).

From 3.7.0 (library 4.28.0) every fetch of a batch's results writes a
`get_batch_results` event with the whole batch's cost. The `calls` item in it
has a `batch_id`. When you sum these events yourself, count each `batch_id`
once. `/v1/costs/summary` does that already.

### OpenTelemetry

From 1.26.0 the service exports traces, metrics, and logs over OTLP (HTTP)
when an endpoint is set. Nothing is exported otherwise. It uses the standard
variables:

| Variable | Effect |
| --- | --- |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Turns on all three signals, such as `http://collector:4318` |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_ENDPOINT` | Turns on one signal at its own URL |
| `OTEL_{TRACES,METRICS,LOGS}_EXPORTER=none` | Turns one signal off |
| `OTEL_SDK_DISABLED=true` | Turns everything off |
| `OTEL_EXPORTER_OTLP_HEADERS` | Auth headers for the collector |
| `OTEL_SERVICE_NAME` | Defaults to `ai-api-unified-http` |

- **Spans and metrics.** The shipped `config/models.json` turns on the
  library's `opentelemetry` setting, so each provider call records a GenAI
  span (`chat gpt-6.1-sol`) and the `gen_ai.client.*` metrics. The library
  README lists them. A span never carries a prompt, a response, or a key.
  From 3.5.0 (library 4.26.0) the span of a call that succeeded carries
  `gen_ai.response.model` and `gen_ai.response.id` when the provider
  reported them.
- **Logs.** Every record at `LOG_LEVEL` or above on the root logger is
  exported, cost events included. Turn on the library's `structured_fields`
  in the observability settings when exporting logs: each library event then
  exports as its event name with `ai_api_unified.*` attributes, and caller
  ids stay out unless `structured_field_allowlist` names them. Without it,
  the payload is exported as message text, and startup logs a warning.
- The cost sink and cost rollups read the full payload either way, and
  leave out the `ai_api_unified.*` copies.
- Each gunicorn worker installs its own exporters after the fork and flushes
  them on shutdown.

### Response cache

The shipped profile turns on the library's response cache (library 3.23.0):
an identical request returns the stored answer without reaching the router
or the provider, for completions, structured output, conversations,
embeddings, and classifications, an hour for generated text and a day for
embeddings and classifications. Streaming is never cached. The library
README, "Response caching", has the key rules.

From 3.6.0 a request chooses how it uses the cache with `cache`, on
`/v1/completions`, `/v1/structured`, `/v1/conversations/turn`,
`/v1/embeddings` and the `/v1/classify/` routes:

| `cache` | Reads a stored answer | Stores the new answer |
| --- | --- | --- |
| `"on"` (the default) | yes | yes |
| `"off"` | no | no |
| `"bypass"` | no | yes, replacing the stored one |

Use `"off"` for a fresh answer every time, such as a second opinion on the
same prompt. The option is never sent to the provider and is not part of the
cache key. Before 3.6.0 this section told callers to send it in
`provider_options`, which no request accepted.

The cache is in memory and per worker, like the rate limiter: each worker
fills its own, so a request can miss on one worker after hitting on another.
A hit answers with `cache_hit: true`, `usd_cost: "0"`, and `usd_saved` (what
the original call cost) on the completions, structured, and conversation
responses. Hits are also metered as `ai_api_request_cost` events with the
same two fields, under the caller's headers, so the cost sink shows what
caching saves per caller.

Two operator endpoints show and clear it, behind `HTTP_ADMIN_KEYS` (same
`label:key` form as `HTTP_API_KEYS`; a client key never opens them, and with
no admin keys set they answer 403):

```bash
curl -s -H "Authorization: Bearer $ADMIN_KEY" $URL/v1/admin/cache | jq
curl -s -X DELETE -H "Authorization: Bearer $ADMIN_KEY" "$URL/v1/admin/cache?operation=embeddings"
```

`GET` returns counters (hits, misses, `usd_saved`, per operation) and the
live entries as metadata: key hash, operation, engine, model, stored time,
seconds left, what one hit saves, size. Never a prompt or an answer. Both
describe the worker that answered the request; with a shared store they
describe everyone's.

### Guardrails

Library 3.24.0 can check every request and every answer on
`/v1/completions`, `/v1/structured`, and `/v1/conversations/turn` before
the caller sees either. Off unless an operator turns it on: the shipped
`config/models.json` carries a `guardrails` entry with `"enabled": false`
and settings to start from, and the library README, "Guardrails", documents
every field.

- **`prompt_injection`** asks the deployment's classifier whether the text
  tries to override, ignore, or extract the instructions, unless a provider
  backend below is configured for it. Input only, as shipped. The classifier
  is `classifier` in `config/models.json`; from library 3.33.0 it can be
  TypeSafe's Jev (`"engine": "jev"`), which reads `TYPESAFE_API_KEY` from the
  service environment like the other provider keys. `make gcp-deploy` does not
  mount that key, so a Cloud Run deploy using Jev adds it to the Makefile's
  `SECRET_KEYS` and `--set-secrets`. From library 4.10.0 (service 1.44.2) it
  can be Google's Gemini Decisions (`"engine": "google-gemini-decisions"`,
  model `gemini-decision-1`), which returns calibrated probabilities. It uses
  `GOOGLE_GEMINI_API_KEY`, which a Cloud Run deploy already mounts, even when
  `GOOGLE_AUTH_METHOD` is `service_account`. It also works as the classifier
  in a `/v1/route` router document.
- **`harmful_content`** uses OpenAI's Moderation endpoint (free) when
  `OPENAI_API_KEY` is set, else the next configured backend below, else the
  classifier.
- **`custom`** rules: `terms` and `patterns` that cost nothing, or a yes/no
  `question` for the classifier.
- **Who pays** (library 3.44.0): on a call under a model profile, the
  classifier runs on the profile's key for its provider (`typesafe` for
  Jev) and OpenAI Moderation on the profile's `openai` key, when the
  profile has them. Without one, and for the other moderation backends,
  the checks run on the service's keys.
- **Tool results** (library 3.28.0): on `/v1/conversations/turn`, each new
  tool result in `messages` (one after the model's last turn) gets its own
  `prompt_injection` pass. A tool should return data, so text in it
  addressed to the assistant is suspect, while instructions meant for a
  person (a recipe, a notice) pass. Neutral `tool_result` messages (see
  [Conversations are stateless](#conversations-are-stateless)) are checked
  after the service converts them to the engine's shape, and results sent
  in an engine's own shape are checked as sent. `prompt_injection.tool_results`
  sets their own `threshold` and `action`.

A check that fires either **blocks** or **flags**, per `on_fail` or its own
`action`. A block answers **422 `guardrail_blocked`** with `guardrail_check`
and `guardrail_direction` (`input`: the caller's text; `output`: the model's
answer) in the error body, plus `guardrail_source` (`request` or
`tool_result`) and, for a tool result, `guardrail_tool_call_ids`: drop or
redact those results and send the turn again. No fallback moves a blocked
call to another model, and retrying it unchanged blocks again. A flag lets
the call through and lists the check in `guardrail_flags` on the response;
a flagged tool result also lists its call id in the turn's
`guardrail_flagged_tool_calls`. Neither the error
body, the response, nor any log line carries the text a check read.

Streams get the input checks only. On a plain engine the check runs before
the stream opens, so a block is the same 422. Behind a fallback chain it runs
at the first chunk, after the 200 status line is sent, so the block arrives
as the stream's `error` event with `error: "guardrail_blocked"` and the same
fields. `on_error` decides what
a check that cannot run does (a classifier outage): `block` refuses the
call, `allow` lets it through with a warning.

The classifier calls a check makes are metered as classifier-role line items
on the request's cost event, so the sink shows what checking costs per
caller. A response-cache hit skips the output checks: the stored answer was
checked when it was stored.

**Moderation backends (library 3.25.0).** Besides OpenAI Moderation and the
classifier, a check can run on another provider's moderation service. Each
counts as configured when it has what the table lists; keys go in the
environment, everything else under `settings.backends` in the guardrails
entry.

| Backend | Serves | Configured when |
|---|---|---|
| `openai_moderation` | `harmful_content` | `OPENAI_API_KEY` is set |
| `mistral_moderation` | `harmful_content` | `MISTRAL_API_KEY` is set |
| `azure_content_safety` | both (Prompt Shields for `prompt_injection`) | `AZURE_CONTENT_SAFETY_KEY`, and an endpoint in `settings.backends.azure_content_safety.endpoint` or `AZURE_CONTENT_SAFETY_ENDPOINT` |
| `bedrock_guardrails` | both (`PROMPT_ATTACK` for `prompt_injection`) | `settings.backends.bedrock_guardrails.guardrail_id` names a guardrail in the account; AWS credentials from the usual chain |
| `google_moderation` | `harmful_content` | `GOOGLE_CLOUD_LANGUAGE_API_KEY` (a Cloud API key with the Natural Language API enabled) |
| `classifier` | both | always; the fallback for `auto` |

With `backend: "auto"`, `harmful_content` takes the first configured one in
the order OpenAI, Mistral, Azure, Bedrock, Google, and `prompt_injection`
the first of Azure, Bedrock, then the classifier. This service holds
`OPENAI_API_KEY`, so `auto` keeps harmful content on OpenAI Moderation
whatever else is configured; to use another provider, name it as the
check's `backend`. `settings.backends.timeout_seconds` (10 as shipped)
bounds each backend call.

None of these keys is in the deploy. `make gcp-deploy` mounts a fixed list
of secrets, and naming one that does not exist in Secret Manager fails the
deploy, so a deployment that wants one adds the secret and its
`--set-secrets` entry deliberately.

### When a provider error is not wrapped

The library translates provider failures into its own exception hierarchy on
most paths and not on all of them: a malformed batch id arrives as the
provider SDK's own exception, which matches no handler and would otherwise
reach the caller as a 500 for what is plainly their own 400.

Anything carrying both an HTTP status and the response it came from is
therefore classified the same way a wrapped failure is, so the status a caller
sees does not depend on which library path happened to raise. An exception
without that pair stays a 500, because a genuine defect must not be reported as
a provider problem.

## Run

```bash
make serve          # http://localhost:8080, API key: local-dev-key, admin key: local-admin-key
make smoke          # live checks against a running server
make smoke-cache    # live response cache demo: miss, hit, admin view, clear
make test-cache     # the response cache and admin endpoint tests only
```

`make help` lists every target. `make smoke` calls real providers and costs a
small amount; it checks health, an unkeyed 401, buffered and streaming
completions, the model catalog, and a malformed-body 422.

- `/docs` — interactive API docs
- `/openapi.json` — the spec TypeScript clients are generated from

## Deploy

Deploys to Google Cloud Run, into your own project with your own provider
keys. The image is a plain container, so any container host will run it.
From 3.1.0 it runs as a user that can write `/artifacts`, and it sets
`HTTP_ARTIFACT_DIR=/artifacts` and `HTTP_COST_LOG_PATH=-`. Generated files
then work with no setup, but they stay inside that one container and are
never deleted. Mount a volume or bucket at `/artifacts`, as `make gcp-deploy`
does. On Cloud Run this matters more: the container's files are held in
memory, so startup logs a warning when `/artifacts` is not a mounted volume.
A deploy from the Cloud Run button has no bucket, so it gets that warning.

Scales to zero, wakes in seconds, and the always-free tier covers 2M requests
and 180k vCPU-seconds a month. A billing account is required even inside the
free tier.

[![Run on Google Cloud](https://deploy.cloud.run/button.svg)](https://deploy.cloud.run/?git_repo=https://github.com/davecthomas/ai-api-unified-http)

The button runs in a browser and prompts for the keys listed in
[`app.json`](app.json). It needs no local tooling.

From a checkout, with `gcloud` installed:

```bash
gcloud auth login
make gcp-project PROJECT=your-project-id BILLING=0000-0000-0000   # once
make gcp-secrets PROJECT=your-project-id
make gcp-service-secret PROJECT=your-project-id                   # once
make gcp-deploy  PROJECT=your-project-id
```

`make gcp-service-secret` creates [the service's secret](#the-services-secret)
in Secret Manager from a random value, and lets the service read it. If the
secret already exists, it leaves it alone. `make gcp-deploy` gives it to the
service, and the deploy fails while it is missing. So a project set up before
3.0.0 runs `make gcp-service-secret` once before its next deploy. A project
that wants neither batches nor user tokens deploys with `SERVICE_SECRET=`
(empty).

Generated images and video need a bucket, created once:

```bash
make gcp-artifacts PROJECT=your-project-id
```

`make gcp-deploy` mounts it at `/artifacts`.

`make gcp-secrets` reads the local `.env`, writes each provider key to Secret
Manager, and grants the runtime service account access. Keys reach the
container as mounted secrets, so nothing sensitive lands in the image or in the
service's environment configuration.

`make gcp-deploy` also mounts `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`
for Bedrock, speech-to-speech on Nova Sonic included, and sets `AWS_REGION`
(`us-east-1`). They belong to an IAM user that may only invoke Bedrock
models, so they go into Secret Manager by hand, with the runtime service
account granted `roles/secretmanager.secretAccessor`. `make gcp-secrets`
never writes them: a developer's `.env` holds that developer's own AWS keys.
A project without them deploys with `AWS_SECRETS=` (empty).

`make gcp-deploy` builds with Cloud Build, so no local Docker is needed.
Pass `FALLBACKS=openai:gpt-5.6-luna,google-gemini` to deploy with a
[fallback chain](#model-fallback); each engine in it needs its key among the
secrets.

Cloud Run answers `/healthz` at its own frontend and never forwards it to the
container. Use `/health` for health checks there; both paths return the same
body everywhere else.

`/readyz` answers 200 once startup has finished and, when `HTTP_REDIS_URL` is
set, Redis answers a ping; otherwise 503. The body names each check as `ok`,
`failed`, or `not_configured`, with no error text. Use it as the startup probe,
so an instance that cannot reach its Redis, such as one missing its VPC
connector, never takes traffic. Do not use it as the liveness probe: a Redis
outage reaches every instance alike, and restarting them does not fix it. It
calls no provider.

### Development defaults, and what production needs

The deploy is sized for a development instance, because that is what most
people running this have. Every setting below is a make variable, so
production is an override rather than an edit.

**`MAX_INSTANCES=1`.** A ceiling on how much this can ever cost, and it is
also what makes the rate limit mean what it says: the counter is per process,
so N instances admit N times the configured limit. Raise it when real traffic
needs the throughput, and raise `HTTP_RATE_LIMIT` deliberately rather than by
accident.

**`REQUEST_TIMEOUT=900`.** Fifteen minutes, which covers a ten-minute progress
stream with headroom. Cloud Run permits an hour; a longer ceiling mostly means
a stuck request can bill for longer. The timeout bounds a WebSocket too, so it
must stay above `HTTP_SPEECH_TO_SPEECH_MAX_SECONDS` (480 by default), or Cloud
Run cuts a speech-to-speech session before it can end cleanly.

**`CPU_ALWAYS_ON` unset.** This is the one worth understanding. Cloud Run bills
CPU only while a request is in flight, and CPU is allocated per instance rather
than per request. A video job runs on a background thread after its response is
sent, so it advances while *any* request is in flight — a status poll, or an
open progress stream — and stalls when nothing is.

For someone watching a progress bar that is fine, and free. It is not fine for
fire-and-forget: start a video, close the tab, and the job may sit where you
left it. `CPU_ALWAYS_ON=1` bills for the instance's whole lifetime instead,
which for scattered use can mean hours of CPU a day and pushes past Cloud Run's
free allowance. Set it when jobs have to finish unattended, not before.

Images are unaffected: they generate inside the request that asked for them.

```bash
make gcp-deploy PROJECT=your-project-id                       # development
make gcp-deploy PROJECT=your-project-id \
  MAX_INSTANCES=5 CPU_ALWAYS_ON=1 CORS_ORIGINS=https://your.app   # production
```

Two other costs are worth naming. `HTTP_ARTIFACT_TTL_SECONDS` and the bucket's
lifecycle rule decide how long generated media is stored and therefore billed;
a day is enough to fetch something and short enough to forget about. And the
service scales to zero, so an idle deployment costs nothing but the bucket,
which costs nothing while it is empty.

### Deploying from CI

A deploy is dispatched by hand, from the release's tag, and runs the same
`make gcp-deploy` a human runs, so a deploy from CI and one from a laptop
cannot drift apart:

```bash
gh workflow run deploy.yml --ref v1.42.0 -f confirm=deploy
```

Neither a merge nor a tag deploys. A deploy is the step worth being deliberate
about, and deploying on every merge would put a README typo into production.

The workflow holds no credential. GitHub signs a token naming the repository
and ref, Google checks it and returns an access token that lasts minutes. A
service account key would do the same job and never expire.

```bash
make gcp-cicd PROJECT=your-project-id   # once
```

That creates the identity pool, a deploy service account, and a binding that
names this repository, so a token minted by any other workflow matches nothing.
It prints three values for **Settings → Secrets and variables → Actions →
Variables**: `GCP_PROJECT`, `GCP_WIF_PROVIDER`, and `GCP_DEPLOY_SA`. They name
a project rather than granting anything, which is why they are variables and
not secrets.

Two checks guard the deploy. A run from a tag requires the tag to match
`__version__`, or a release would deploy an image whose `/health` reports a
different version. And after
deploying, `/health` is polled until it reports the version just built, so a
green run means the new revision is serving rather than that the API call
returned.

Actions is free here: this repository is public, and GitHub charges nothing for
standard runners on public repositories.

## API surface

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/completions` | Text completion; `"stream": true` for SSE |
| POST | `/v1/structured` | Schema-validated structured output |
| POST | `/v1/conversations/turn` | One stateless, tool-capable turn; also opened by a grant key |
| POST | `/v1/run-grants` | Issue a run grant and its grant key |
| GET | `/v1/run-grants/{run_id}` | A run grant and its spend |
| DELETE | `/v1/run-grants/{run_id}` | Revoke a run grant and all its keys |
| PUT | `/v1/model-profiles/{profile_id}` | Register or replace a model profile |
| GET | `/v1/model-profiles/{profile_id}` | A model profile and its document |
| DELETE | `/v1/model-profiles/{profile_id}` | Delete a model profile |
| POST | `/v1/embeddings` | Embedding vectors |
| POST | `/v1/embeddings/multimodal` | One vector for text and media together |
| GET | `/v1/embeddings/capabilities` | What an embeddings model reads and returns |
| POST | `/v1/classify/choice` | Pick one of the given options for a text |
| POST | `/v1/classify/predicate` | How likely a condition is to hold for a text |
| POST | `/v1/classify/score` | Place a text on an ordered scale |
| GET | `/v1/classify/capabilities?engine=&model=` | Which questions a classification engine answers |
| POST | `/v1/tokens/count` | Provider-side token count of a prompt, with its `system_prompt` and `attachments` |
| GET | `/v1/models?engine=` | Model catalog: lifecycle and pricing |
| GET | `/v1/catalog` | Every engine and model the library supports |
| POST | `/v1/route` | Pick a router tier for a request without answering it |
| POST | `/v1/route/preview` | Which model a request would go to, and the most it should cost |
| POST | `/v1/batches` | Submit many prompts as one job, at batch pricing |
| GET | `/v1/batches/{id}?engine=` | Batch status and counts |
| GET | `/v1/batches/{id}/results?engine=` | Per-request results, once ended |
| POST | `/v1/batches/{id}/cancel?engine=` | Ask the provider to cancel |
| POST | `/v1/images` | Generate images; returns references, not bytes |
| POST | `/v1/videos` | Start a video generation; returns a job |
| GET | `/v1/videos/{id}` | Job status and progress |
| GET | `/v1/videos/{id}/events` | Progress as it changes (SSE) |
| GET | `/v1/artifacts/{id}/content` | Stream the bytes, resumably |
| GET | `/v1/voices` | Voices, models, formats, and what each model supports |
| POST | `/v1/speech` | Synthesize speech; returns a reference, not bytes |
| POST | `/v1/speech/stream` | Speak text and send the audio as it is made (SSE) |
| POST | `/v1/speech/dialogue` | Speak a dialogue, each speaker in their own voice; returns a reference |
| POST | `/v1/speech/dialogue/stream` | Speak a dialogue and send the audio as it is made (SSE) |
| GET | `/v1/transcriptions/engines` | Engines that transcribe, and which this caller has keys for |
| POST | `/v1/transcriptions` | Speech to text, falling back across engines |
| GET | `/v1/speech-to-speech/capabilities` | Voices, sample rates and features of the caller's speech-to-speech model |
| WS | `/v1/speech-to-speech` | A live spoken conversation with one model |
| GET | `/v1/admin/cache` | Response cache counters and entries (admin key) |
| DELETE | `/v1/admin/cache` | Clear the response cache (admin key) |
| GET | `/v1/admin/provider-organization` | The provider account an engine bills (admin key) |
| GET | `/health`, `/healthz` | Liveness and versions |
| GET | `/readyz` | Readiness: startup finished, Redis reachable |
| POST | `/v1/user-tokens` | Mint a short-lived token for one end user |
| POST | `/v1/user-tokens/revoke` | Revoke a user's tokens |
| GET | `/v1/costs/summary` | Spend by user, team, project, key, or model |
| POST | `/openai/v1/chat/completions` | OpenAI chat completions; also opened by a grant key |
| POST | `/openai/v1/embeddings` | OpenAI embeddings |
| GET | `/openai/v1/models` | OpenAI model list |

### Errors

Every error body has a machine-readable `error` code and a `detail` message.
From 3.6.0 it also has the request's `request_id`, the same id as the
`X-Request-Id` response header (see
[The request id and record of an answer](#the-request-id-and-record-of-an-answer)):

```json
{"error": "not_found", "detail": "No model profile 'user-42'.",
 "request_id": "5f0c1d6e2b7a4c0f9a3e8d1b6c4f2a70"}
```

Many errors carry a more specific code, listed with their endpoint, such as
`guardrail_blocked` or `credential_rejected`. The rest use a code for their
status (2.5.0; before it, these bodies had `detail` alone):

| Status | `error` |
|---|---|
| 400 | `invalid_request` |
| 401 | `unauthorized` |
| 403 | `forbidden` |
| 404 | `not_found` |
| 405 | `method_not_allowed` |
| 409 | `conflict` |
| 413 | `request_too_large` |
| 422 | `invalid_request` |
| 429 | `rate_limited` |
| 499 | `client_disconnected` |
| 502 | `provider_error` |
| 503 | `service_unavailable` |

Another 4xx is `request_failed`, another 5xx `server_error`. A 422 for a
request body that does not match the schema keeps FastAPI's list of fields in
`detail`, each with `loc`, `msg` and `type`. The OpenAI-compatible routes put
the same code in OpenAI's `error.code`.

**A failed request can still cost money.** From 3.7.0 (library 4.30.0) the
error body of a request that reached a provider also has:

- `usd_total`: what its calls cost. `"0"` means the provider charged for none
  of them. Null means it charged for one with no known price, so the cost is
  unknown.
- `billed_calls`, `failed_calls`, `unpriced_calls` and (3.10.0)
  `estimated_calls`, and `calls`, the same list an answer has.
- `usage`: the tokens billed for an answer that could not be returned. That
  is one cut off at the token limit, one that is not the JSON asked for, or a
  refusal the provider bills. Null otherwise.

```json
{"error": "provider_refused", "detail": "...", "request_id": "5f0c...",
 "usage": {"input_tokens": 1000, "output_tokens": 100, ...},
 "usd_total": "0.0015", "billed_calls": 1, "failed_calls": 1,
 "unpriced_calls": 0, "calls": [{"model": "claude-haiku-4-5", "billed": true, ...}]}
```

Claude bills some refusals and not others: those where it had started
answering, and those in the categories `bio`, `frontier_llm` and
`reasoning_extraction`. A category the library does not know counts as
billed. An error that made no provider call has none of these fields. The
last `error` event of a stream has them too, and the OpenAI-compatible
routes put the totals under `ai_api_unified`, beside `error`.

From 3.2.0 (library 4.22.0) the `claude` engine offers `claude-opus-5-6` and
`claude-sonnet-5-6` beside the 5.5 models. Either can give up on a strict tool
or a response schema. The call is then a 502 with `fallback_reason`
`invalid_output` and no partial answer. A stream that has already sent text
ends with one `error` event instead, so discard that text. The call still
counts toward cost and a run's spend limit, and sending it again can succeed.
`claude-opus-5-6` needs 30-day data retention on the provider account; without
it, keep `claude-opus-5-5`.

A provider's error message can quote part of the key a call used, and that key
is the service's. So no error message shows a key (3.0.0). The service
describes a refused key or an empty account in its own words. In any other
message, the provider keys the service holds, and anything shaped like a key,
become `[redacted]`. This covers error bodies, stream errors, video job errors,
transcription attempts and batch item errors.

### OpenAI-compatible endpoints

From 1.24.0 an OpenAI SDK, or any tool built on one, calls the service with
one setting. The routes take and return OpenAI's own shapes, and run the same
library calls as the native routes, so profiles, run grants, fallbacks,
guardrails, and cost events work the same way.

```python
from openai import OpenAI

client = OpenAI(base_url="https://<host>/openai/v1", api_key="<service key>")
client.chat.completions.create(
    model="claude:claude-sonnet-5-5",
    messages=[{"role": "user", "content": "Hello"}],
)
```

- **Model ids** are `<engine>:<model>`, or a bare `<engine>` for its default
  model. `GET /openai/v1/models` lists every id chat and embeddings accept:
  the configured models, `auto`, every engine bare, and `<engine>:<model>` for
  each model the `claude`, `openai`, `openai-responses`, `google-gemini` and
  `bedrock` engines name (the other Bedrock engines take the same models).
  Ids the deployment's `allow` and `deny` lists refuse are left out. A client
  that checks its configured model against this list, as ai-api-unified's
  `openai-compatible` engine does, finds any of them.
  A chat request with no `model`, or `model: "auto"`, is routed by difficulty
  (see [Difficulty routing](#difficulty-routing)), and the response's `model`
  names the model that answered.
- **Headers.** `X-Model-Profile`, `X-Caller-Id`, `X-Session-Id`, and
  `X-Workflow-Id` work as on the native routes; send them with the SDK's
  `default_headers`. Without `X-Caller-Id`, the request's `user` field
  attributes the call.
- **Metadata** (from 1.45.0). Chat and Responses `metadata` becomes the
  call's tags (see [Your own tags](#your-own-tags-on-a-calls-events)).
  Metadata the tag rules refuse is left off the events, never refused.
- **Mapped fields.** System and developer messages become the system prompt.
  Function tools, `tool_choice`, `max_completion_tokens` (or `max_tokens`),
  `response_format` (`json_schema`, `json_object`), and `reasoning_effort` are
  mapped. `temperature` (0 to 2) goes to the library's own argument from
  1.39.0: each engine sends it through its own field or drops it where the
  model takes only its default (Claude on the current Anthropic API, OpenAI
  reasoning models), and `ai_api_unified.temperature` says which. `top_p`,
  `stop`, and `seed` are passed to the engine as provider options.
- **Reasoning text** (from 1.39.0). Send `include_reasoning: true` (from an
  OpenAI SDK, `extra_body={"include_reasoning": True}`) and the message
  carries the model's reasoning as `reasoning_content`, where the provider
  returns it. On `/openai/v1/responses`, `reasoning: {"summary": "auto"}`
  returns it as a `reasoning` output item. Off by default: reasoning can
  repeat the system prompt, and no guardrail or redaction reads it.
- **Refused fields.** `n` above 1, `logprobs`, `top_logprobs`, `logit_bias`,
  `audio`, `modalities`, `prediction`, and `parallel_tool_calls: false` are a
  400 naming the field. `tool_choice: "required"` with one tool forces that
  tool. With several, it requires one of them on library 3.43.0 and later
  (`AI_TOOL_CHOICE_ANY`); on an earlier library it is a 400.
- **Images and files** (from 1.38.0, library 4.1.0). A user message may carry
  `image_url` parts and `file` parts with `file_data` (and `filename`), as data
  URLs (`data:<mime>;base64,...`). They go on the library's conversation call
  as its provider-neutral media parts, so they work with earlier turns,
  `tools`, `response_format`, and the sampling fields, on every engine, and a
  fallback or the router can move them. Accepted: PNG, JPEG, GIF, and WebP
  images, PDF, and text files (`text/*`, JSON, XML). Up to 20 MB of media per
  message; see "Request size" for the body limit. The service does not fetch a
  remote URL, and `file_id` is a 400.
- **Tool loops.** The first tool call's `id` carries the turn after `~`, so
  Claude, Gemini, and Bedrock get their own turn back exactly, thinking blocks
  and thought signatures included. Send assistant messages and tool call ids
  back unchanged. An assistant tool call this service did not return is
  accepted only on the `openai` engine.
- **Streaming.** `stream: true` returns OpenAI's chunk stream, ending with
  `data: [DONE]`; `stream_options.include_usage` adds the usage chunk, which
  carries the outcome. From 1.40.0 every request streams on the library's
  conversation stream, history, tools, media, and sampling included: text
  deltas as they arrive (`reasoning_content` deltas with
  `include_reasoning`), then tool calls whole. From 2.2.0 (library 4.16.0)
  every engine streams as the model writes; before, only Claude did and the
  others sent the turn as one piece. SSE keepalive comments (`: keepalive`)
  go out every 15 seconds while nothing else does. A client
  that disconnects closes the provider stream. Three cases run first and
  are then sent as chunks: a grant key (its spend is recorded per turn), a
  deployment whose guardrails check output (a stream would skip the check),
  and `response_format` (structured output has no stream).
  From 1.40.2 the route waits up to 10 seconds for the stream's first event
  before it answers. An error before any output (a refused `tool_choice`,
  media the model cannot take, a blocked input) is then the same 4xx the
  buffered call returns; an error after output still ends the stream with
  one error frame. A streamed response carries no `X-AI-Cost-USD` header,
  since its cost is known only at the end: read `ai_api_unified.usd_cost` on
  the last chunk. A routed request's closing chunks name the model that
  answered.
- **Cost and routing.** A chat response carries an `ai_api_unified` object
  beside OpenAI's fields: the `engine` and `model` that answered,
  `served_by_fallback`, `route_tier`, `route_method`, `thinking`, `usd_cost`,
  and `usd_total`. OpenAI SDKs keep unknown keys, so it reads as
  `response.model_extra["ai_api_unified"]` in Python. A stream carries it on
  its last chunk: the usage chunk when `include_usage` is set, else the finish
  chunk. A live stream leaves `thinking` null. The `X-AI-Cost-USD` header
  still carries `usd_cost` on buffered responses.
- **Errors** use OpenAI's shape, `{"error": {"message", "type", "param",
  "code"}}`, with the same status codes as the native routes.
- **Embeddings** take a string or a list of strings, and `encoding_format`
  `float` or `base64`. Token arrays and `dimensions` are a 400; the engine's
  configured dimensions apply.

These routes are listed in `/openapi.json` under the `openai-compatible` tag,
with their request shapes. Their responses are OpenAI's and are not modeled
there, so OpenAI's SDKs remain their clients.

#### The Responses API

`POST /openai/v1/responses` serves OpenAI's Responses API, which OpenAI's SDKs
and its Agents SDK call by default:

```python
response = client.responses.create(
    model="auto", instructions="Be brief.", input="What is 2 + 2?"
)
print(response.output_text)
```

Each request is translated to the chat request above and run by the chat
route, so everything that route does applies: model ids and `auto`, profiles,
grant keys, user tokens, images, fallbacks, guardrails, and the
`ai_api_unified` outcome object.

- **Mapped fields.** `instructions`, `input` (a string, or message,
  `function_call`, and `function_call_output` items), function `tools`,
  `tool_choice`, `max_output_tokens`, `reasoning.effort`, `text.format`
  (`json_schema`, `json_object`), `temperature`, `top_p`, and `user` or
  `safety_identifier`. Input content takes `input_text`, `input_image`, and
  `input_file` parts, under the chat route's rules for images and files.
- **Function calls.** Send earlier output items back in `input`, unchanged:
  the first `call_id` of a turn carries the turn after `~`, as a chat tool
  call id does. Reasoning items sent back are ignored.
- **Not stored.** Responses are not kept, so `previous_response_id`,
  `conversation`, and `background` are a 400. OpenAI's built-in tools (web
  search, file search, code interpreter, and the rest) are a 400 naming the
  tool; only function tools run here.
- **Streaming.** `stream: true` sends Responses events: `response.created`,
  output item and content part events, `response.output_text.delta`,
  function call argument events, and `response.completed` carrying the whole
  response with its usage and outcome. It follows the chat route's stream,
  keepalive comments included, so what streams there streams here. A
  failure mid-stream ends with `error` and `response.failed`.
- **Errors** name the Responses field: `input`, `max_output_tokens`,
  `text.format`, `reasoning.effort`.

### What a call cost

`/v1/structured` and `/v1/conversations/turn` return `usd_cost` alongside
`usage`, priced from the tokens the provider reported. No extra provider call
is made, so it costs nothing to read.

It is a string, for the reason the pricing rates are strings: these are
decimal money values that binary floating point cannot hold exactly. A model
with no rates in the registry reports `null`, never `0` — the library's own
cost helper returns 0.0 for an unpriced model, and a caller cannot tell that
apart from a call that was genuinely free. Compare it as a number rather than
a string: the scale follows whichever rates contributed, so a zero cost may
render `0` or `0.00`.

**Prompt caching is priced, and it is not a discount on every line.** Reading
from a cache is cheaper than ordinary input; *writing* to one is dearer, and a
one-hour cache costs more to fill than a five-minute one. `usage` reports
`cached_input_tokens`, `cache_write_5m_tokens`, and `cache_write_1h_tokens`
separately, `usd_cost` prices all three, and `/v1/models` publishes the rates.
A caller warming a large cache would otherwise see a figure understated by
orders of magnitude rather than slightly. From 2.3.0 (library 4.17.0) OpenAI's
own cache writes, from GPT-5.6 on, are reported as `cache_write_30m_tokens`
and `cache_write_12h_tokens` and priced at their rates
(`cache_write_30m_per_1m`, `cache_write_12h_per_1m`). Unlike Anthropic's
writes, they are already counted in `input_tokens`.

**Long prompts cost more on some models.** From 2.3.0 a request above a
model's long-prompt threshold is priced at the provider's higher rate: Claude
Haiku 5.5 above 100K prompt tokens, Gemini 3.1 Pro above 200K, and OpenAI
from GPT-5.4 above 272K (not mini or nano). A turn the library resumed is
several requests, each priced alone, so `usd_cost` follows the request cost
report there, not the turn's summed `usage`.

**OpenAI keeps nothing.** From 2.3.0 (library 4.17.0) every OpenAI call is
sent with `store: false`, so OpenAI does not keep it for later retrieval;
before, it kept Responses API calls for 30 days. A conversation's history
still works: OpenAI returns a reasoning model's reasoning encrypted, and the
next turn sends it back, so nothing has to be looked up by id.

A buffered `/v1/completions` call reports `usage` and `usd_cost` too, from the
envelope the library's `send_prompt_with_result` returns (3.16.0). A stream's
`done` event names the model that answered and carries `usd_cost`,
`usd_total`, `route_tier`, and `route_method`, read from the request's cost
report once the stream has ended. It does not carry `usage` or `thinking`.

`usd_cost` is the answering call alone. `usd_total` is everything the request
cost: the answering call, a router's classifier call, and any attempts that
failed first. `usd_total` is null when any of those calls was unpriced.

Completions, structured output, and conversation turns also report
`thinking`, the level the model ran with after the nearest-level rule, and
`route_tier` and `route_method` when the request was routed.

When a fallback answered (see [Model fallback](#model-fallback)), `usd_cost`
is priced at the fallback's rates, not the requested model's.

A call that used [built-in tools](#built-in-tools) adds their fee to
`usd_cost`, and reports it alone in `builtin_tool_usd`. A tool with no per-use
price on record makes both null.

### The request id and record of an answer

From 3.6.0 (library 4.27.0) every request has an id, and every answer that
called a provider says which model answered and what each call cost.

**The id.** Every response carries it in the `X-Request-Id` header: a 200, a
401, a 500, and a stream, where it is sent before the first event. A browser
page can read it. Every JSON answer and every error body has it as
`request_id` too. It is the `request_id` of the request's
`ai_api_request_cost` event in the [cost file](#middleware-and-cost-events),
and `tag_request_id` on each call's `ai_api_call_cost` event. Keep it beside
whatever the call was for, and you can later find what that answer cost and
which model gave it.

```bash
curl -i -H "Authorization: Bearer $KEY" -H "X-Request-Id: decision:8841" \
  -d '{"engine": "claude", "prompt": "hi"}' "$BASE/v1/completions"
# X-Request-Id: decision:8841
# {"text": "...", "request_id": "decision:8841",
#  "provider": "anthropic", "model": "claude-sonnet-5-6",
#  "provider_reported_model": "claude-sonnet-5-6-20261101",
#  "provider_response_id": "msg_01...", "usd_cost": "0.0038", "usd_total": "0.0038",
#  "calls": [{"call_id": "...", "provider_engine": "claude", "served": true, ...}], ...}
# cost file: {"event": "ai_api_request_cost", "request_id": "decision:8841", ...}
```

- **Choosing the id.** Send your own in `X-Request-Id` and the service uses
  it. It must start with a letter or digit and hold at most 128 letters,
  digits, `.`, `_`, `:` or `-`. Any other value is ignored, and the service
  makes an id (32 hex characters); the response header always says which id
  was used. Making it unique is up to you: two requests sent with one id
  write two records with that id.
- **Who may choose it.** A caller with a service API key. A
  [run grant](#run-grants) key and a [user token](#user-tokens-one-user-from-a-browser)
  cannot: each is handed to code the application does not run, and one that
  could choose the id could write its spend under another request's. Their
  header is ignored and they get the service's id.
- **A request that never reached a provider** (a 401, a 422, a refused tag)
  has an id and no cost event. The id still names it in the service's logs:
  an unhandled 500 logs its traceback under the same id.
- **One request can write several records.** A video job's submit and
  download are separate library requests. They carry the same id, and the
  answer reads them as one.
- **Counting tokens is free.** `/v1/tokens/count` returns the id and no cost.
  Its `ai_api_request_cost` event has a `total_usd` of 0 and no billed call,
  and from 3.7.0 it writes no `ai_api_call_cost` event.
- **A video job** keeps the id of the request that created it. Every read of
  the job returns that id as `request_id`, while the read's own
  `X-Request-Id` header is the read's.
- **A speech-to-speech session** has one id for the whole session, in its
  `session.started` frame. A service key chooses it by sending
  `X-Request-Id` with the handshake. The session's own cost event is found
  by `session_id`.
- **The OpenAI-compatible routes** return the id in the `X-Request-Id`
  header and keep OpenAI's body shape.

**Which model answered.** `model` is the model asked for.
`provider_reported_model` is the exact model the provider named in its
answer, such as the dated version behind an alias, and `provider_response_id`
is the provider's own id for the answer (on Bedrock, the AWS request id).
Both are null when the provider reported none, and `model` is never copied
into them; the table under
[Middleware and cost events](#middleware-and-cost-events) says which engine
reports what. `provider` is the vendor.

**Every call.** `calls` lists each provider call the request made, in order:
an attempt that failed, each fallback, the router's classifier. Each has
what the cost event has for it (`call_id`, `role`, `provider_engine`, `model`,
`provider_reported_model`, `provider_response_id`, `outcome`, `error_type`,
`fallback_reason`, tokens, `usd_cost`, `served`), plus what that event leaves
out: `provider`, `operation`, `elapsed_ms`, `route_method`,
`cached_input_tokens`, `billed` (3.7.0) and `estimated` (3.10.0), which says
the call's tokens and cost are the library's estimate. A failed call has its
error's class name and never its message. `usd_wasted` is what
was billed for answers that were not returned, and `usd_classifier` is the
router's classifier calls; both are part of `usd_total`.

The record's own facts are there as well: `request_operation` (the library
call made), `request_started_at_utc`, `request_elapsed_ms`, and the counts
`billed_calls`, `failed_calls`, `unpriced_calls` and `estimated_calls`.
`billed_calls` counts every call the provider charged for, and
`unpriced_calls` the ones among them with no known amount: the model has no
price on record, or (3.7.0) the provider answered and reported no usage.
While `unpriced_calls` is above zero, `usd_total` is null. An
estimated call was priced from estimated tokens, as a stream closed before
the provider reported its usage is. The record's status is not repeated: an
answer is a request that ended `ok`, and a failed one is an error body.
`config_id` is a hash of the configuration that built the client which
answered, so two answers with one `config_id` were served under the same
setup, and `config_version` is the deployment's own label for it. On
`/v1/route`, `config_id` is the router's.

The record holds no prompt text, no answer text and no exception message.
It does not repeat your own labels (caller, session, workflow, tags): you
sent them, and a run grant's sandbox must not read the labels its issuer put
on the grant.

| Answer | Carries |
|---|---|
| `/v1/completions`, `/v1/structured`, `/v1/conversations/turn`, and the `done` event of their streams | the id, which model answered, `calls`, `usd_cost`, `usd_total`, `usd_wasted`, `usd_classifier` |
| `/v1/embeddings`, `/v1/classify/*`, `/v1/images`, `/v1/speech`, `/v1/speech/dialogue` (3.8.0) | the same, with `usd_cost` and `usd_total` from the library's record |
| `/v1/speech/stream`, `/v1/speech/dialogue/stream` (3.8.0) | the same, in the `done` event |
| `/v1/transcriptions` | the same, from 3.7.0; before it, the id alone |
| `/v1/batches/{batch_id}/results` | the same, from 3.7.0, for the whole batch |
| `/v1/videos` and `/v1/videos/{id}` | the same, for the job; the cost fills in as the job's calls finish |
| `/v1/route` | the id and the classifier's `calls`; no model answers |
| `/v1/tokens/count`, `/v1/batches` and a batch's status | the id |
| An error body | the id and, from 3.7.0, what the request cost when it reached a provider |

**Cost on the other routes.** Embeddings, classification, images, speech
and video return `usd_cost` (the answering call) and
`usd_total` (everything the request spent) from 3.6.0. The amounts are the
library's own, from its record; the service prices nothing here. Both are
`"0"` for an answer served from the [response cache](#response-cache). Each
is null when the model has no price on record or the provider reported
nothing to price, never `0`.

**Speech and transcription.** From 3.10.0 (library 4.33.0) every speech and
transcription model has a cost but one, and each is priced the way its
provider bills it:

| Models | Priced from |
| --- | --- |
| Gemini 3.8 speech, `gpt-realtime-*`, `gpt-4o-mini-tts`, Gemini transcription | the tokens the provider reports |
| Older Gemini speech models | tokens the library estimates, so the call counts in `estimated_calls` |
| ElevenLabs, Azure, `tts-1`, `tts-1-hd` | the characters sent |
| `gpt-transcribe`, `scribe_v2`, Google Cloud Speech-to-Text | the length of the audio |

Azure publishes no price for the HD form of the OpenAI voices (`openai_hd`),
so those calls count in `unpriced_calls`. The prices are the providers'
published ones, before any discount or free allowance. Google doubles its
Gemini 3.8 speech prices on 2027-01-01, and calls cost the new price from that
day (UTC) with no upgrade. Before 3.10.0 only `gpt-realtime-*` and Gemini
transcription had a cost, so spend in `/v1/costs/summary` rises on the day of
the upgrade.

Before 3.6.0 a speech call was missing from the cost file and from
[`/v1/costs/summary`](#cost-rollups), its cost included when it had one. It
is in both now, so a rollup that covers the upgrade shows speech spend
starting on that day.

**More about how a call ran.** Completions, structured output and
conversation turns also return, from 3.6.0:

- `usage.reasoning_tokens`: tokens the model spent thinking, when the
  provider reports them apart. They are already counted in `output_tokens`.
- `usage.audio_input_tokens` and `usage.cached_audio_input_tokens` (3.7.0):
  the audio share of `input_tokens` and of `cached_input_tokens`, when the
  provider reports it (Gemini). Some models price audio apart; `/v1/models`
  and `/v1/catalog` give those rates as `audio_input_per_1m` and
  `cached_audio_input_per_1m`. OpenAI's shape has the first as
  `prompt_tokens_details.audio_tokens`.
- `route_confidence`: the router classifier's confidence in the tier it
  picked, from 0 to 1.
- `model_pin`: the `engine:model` the call was pinned to, when it was.
- `thinking_resolution`: the level asked for beside the one applied
  (`requested`, `applied`, `exact`, `reason`). `thinking` stays the applied
  level alone.

A stream of `/v1/completions` has the id and the record in its `done` event,
and no `route_confidence`, `model_pin` or `thinking_resolution`: the library
gives those on a result, and that stream has none. A streamed conversation
turn has them all.

**What a call is for.** Every route that calls a model takes an optional
`purpose`, the library's per-call purpose hint: a short fixed label such as
`summarize_ticket`. It becomes the top-level `purpose` field of the call's
cost events, so spend can be split by it. At most 128 characters, not blank.
Only a service API key may set it; from a run grant key or a user token it
is a 400 `invalid_tags` whose `tag` is `purpose`. It is never sent to the
provider.

### Difficulty routing

Send `engine: "auto"` to `/v1/completions`, `/v1/structured`, or
`/v1/conversations/turn` and the library's difficulty router picks the model:
a classifier places the request in one of the router's tiers, such as easy,
medium, or hard, and the tier's model answers. `model` is ignored. On the
OpenAI-compatible route, leave `model` out or send `"auto"`.

The router is the request's model profile's `router` section, with the
profile's keys. Without a profile it is the `router` section of the service's
own `models.json`. With no router configured, `auto` runs on the configured
default model. A request that names an engine is never routed, even when a
router is configured.

The router's `followup` must be `"reclassify"`, the default (2.5.0). The
library's `"ratchet"` never routes a follow-up turn below the tier of the
client's last call, and keeps that tier on the client. This service shares one
routing client across conversations, so one conversation's tier would raise
the next one's. The service refuses to start with `"ratchet"` in its own
`models.json`, and refuses a model profile that sets it, when the profile is
registered or used. `POST /v1/route` builds a new router for each request, so
it takes either.

The response names the model that answered in `engine` and `model`, the tier
in `route_tier`, and how the tier was chosen in `route_method`. `usd_cost` is
priced at the answering model, and `usd_total` adds the classifier call.

**Choosing for one call** (3.6.0). With `engine: "auto"`:

| Field | Does | On |
|---|---|---|
| `route` | Sends the call to a tier by name, or to the `default` chain, without classifying it | `/v1/completions`, `/v1/structured`, `/v1/conversations/turn` |
| `pin` | Answers with one of the router's own models, as `engine:model`, without classifying; it still falls back along that model's chain. Not with `stream` | the same three |
| `route_floor` | The lowest tier the router may pick | `/v1/structured`, `/v1/conversations/turn` |
| `route_ceiling` | The highest tier it may pick, or move to when a tier fails | the same two |

To hold a conversation at its tier, send the last answer's `route_tier` as
`route_floor`. A tier or model the router does not have, a floor above the
ceiling, or any of these on a request that names an engine answers 400. The
library lets a pin name any model; here it must be one of the router's,
because each new name would add a client to the router every caller shares. To
use another model, send `engine` and `model`: the call starts there and falls
back along the deployment's chain.

**Preview** (3.6.0). `POST /v1/route/preview` takes an `engine`, a `prompt` or
`messages`, and the fields above except `pin`, and says where the call would
go without sending it: `tier`, `method`, `confidence`, `engine`, `model`,
`thinking`, `input_tokens`, and two amounts. `usd_input` is the prompt's cost
and `usd_max` adds a full `max_response_tokens` answer, the most the first
model should cost. The classifier's call is real, and `usd_cost` is what it
cost. `count_tokens: true` has the provider count the prompt where the engine
can; otherwise the count is an estimate, as `input_token_source` says. A user
token needs the `completions` capability.

**Classify only** (1.37.0). A caller that runs the tier's candidates itself
sends its router document to `POST /v1/route` and gets the tier back without
an answer:

```json
{"router": {"tiers": [{"name": "standard", "description": "One module.",
                       "candidates": [{"engine": "harness", "model": "pi-lean/claude:claude-sonnet-5"}]},
                      {"name": "complex", "description": "Cross-module work.",
                       "candidates": [{"engine": "harness", "model": "pi-careful/claude:claude-opus-5-5"}]}],
            "default_tier": "standard",
            "classifier": {"engine": "jev", "fallbacks": [{"engine": "claude", "model": "claude-haiku-5-5"}]}},
 "prompt": "Rename one function.",
 "provider_options": {"route_floor": "standard"}}
```

From 3.6.0 it takes `messages` too, with or instead of `prompt`.

The router document has the same shape as `router` in `models.json`. The
answer gives `tier`, `method`, `confidence`, the deciding `classifier`,
`candidates` as `engine:model` strings, `thinking`, and `usd_cost`, which is
what classifying cost. Candidates are returned as the document names them and
are never built, so they may name engines this service does not have. The
classifier and its fallbacks run on this service's keys, or the profile's, so
the document may not set `base_url` on them (400); a custom endpoint belongs
in a model profile.

With `X-Model-Profile`, the classifier and its fallbacks run on the profile's
keys (`typesafe` for Jev), and the cost goes to the profile. A fallback the
profile has no key for is skipped, and a main classifier without one sends
every request to `default_tier`. Without a profile, the service's own keys
are used. Run grant keys and user tokens cannot call this endpoint.

### Provider settings

From 3.6.0 `/v1/structured` and `/v1/conversations/turn` take
`provider_options`, settings that go to the provider as they are: `top_p`,
`top_k`, `seed`, `stop`, `stop_sequences`, `frequency_penalty`,
`presence_penalty`, `parallel_tool_calls`, `truncation` and `verbosity`. A
provider refuses a setting it does not have, and a fallback model is sent the
same ones.

Any other name answers 400.

### Structured output schemas

`/v1/structured` and the OpenAI-compatible `response_format` pass your JSON
schema to the engine unchanged, except where Claude refuses part of it. From
1.45.3, with ai-api-unified 4.11.1, the limits Claude rejects (such as
`minItems` above 1 and `maxItems` on arrays) are moved into the field's
description as guidance rather than sent as constraints, so the request
succeeds. The answer is then not checked against those limits: when the
engine is Claude, check counts and ranges yourself.

From 3.5.0 (library 4.26.0) `/v1/structured` works on the Claude 5 models on
the `bedrock` engine: Fable 5.1 and 5.2, Opus 5, 5.5 and 5.6, Sonnet 5, 5.5
and 5.6, and Haiku 5.5. Before, the library refused them without calling
AWS. AWS limits a schema to 12 optional fields and 16 fields with more than
one type. Its first call with a new schema can take about 90 seconds, so the
library waits up to 150 seconds for these calls unless the request sets
`request_timeout_seconds`.

### Prompt caching

`/v1/completions` (buffered and streamed), `/v1/structured`,
`/v1/conversations/turn`, and each item of `/v1/batches` accept
`prompt_cache`. It marks the system prompt and tool definitions as a prefix
the provider may reuse on the next call:

```json
{"engine": "claude", "system_prompt": "<long, unchanging instructions>",
 "prompt": "...", "prompt_cache": {"retention": "default"}}
```

Each engine maps it to its own control. `claude` sets a cache breakpoint on
the system prompt, and on conversation turns also caches the growing history.
`openai` and `openai-responses` send `key` as the prompt cache key.
`google-gemini` caches repeated prefixes by itself and ignores the hint, as
does `openai-compatible`. An engine that cannot honor it ignores it rather
than refusing, because caching changes cost and latency, never the answer.

`retention: "extended"` asks for the longer window where the model offers
one: an hour on Anthropic, 24 hours on OpenAI. On Anthropic an extended write
bills at twice the input rate, against 1.25 times for the default, so it pays
off only when calls sharing the prefix arrive more than about five minutes
apart.

A hit needs the prefix to match byte for byte. A timestamp or request id in
the system prompt defeats it. Whether a call hit shows in
`usage.cached_input_tokens`, and `usd_cost` prices the reads and writes.

### Thinking

Library 3.5.0 states how much a model should think as one provider-neutral
level, `off`, `minimal`, `low`, `medium`, `high`, or `max`, and maps it onto
each provider's own control (Anthropic effort, OpenAI `reasoning_effort`,
Gemini `thinking_level` or a budget). **The default is `medium` on every
model with a thinking control**, a change from 2.x, where thinking was off
unless a caller set a provider option: a Claude or Gemini call now spends
thinking tokens by default, with the latency and cost that brings.

The deployment's level is `completions.thinking` in `config/models.json`.
`/v1/completions`, `/v1/structured`, and `/v1/conversations/turn` take
`thinking` to change it for one call:

```json
{"engine": "claude", "prompt": "What is 2 + 2?", "thinking": "off"}
```

A model that cannot honor a level exactly applies the nearest one it supports
(ties go lower), and `off` on a model whose thinking is always on applies its
lowest level. A forced `tool_choice` turns thinking off on the models that
require that.

### Model fallback

A deployment can name backup models, tried in order when the requested one
cannot serve a request. The chain is the library's (ai-api-unified 3.22.0),
configured in `config/models.json`:

```json
"completions": {
  "engine": "claude",
  "fallbacks": ["claude:claude-sonnet-5", "openai:gpt-5.6-luna", "google-gemini"],
  "fallback_on": "unavailable,rate_limited,quota_exhausted,auth_rejected",
  "retry_policy": "default",
  "cooldown": true
}
```

Each fallback engine needs its own provider key. `COMPLETIONS_FALLBACKS` and
`COMPLETIONS_FALLBACK_ON` in the environment still override the file, which
is how `make gcp-deploy FALLBACKS=...` sets a chain without editing it.

The chain sits behind whatever engine a request names, and a pair naming the
requested model itself is skipped. The service refuses to start if the chain
names an engine or a reason that does not exist, so a typo surfaces at deploy
time rather than during an outage.

Some calls never fall back (3.0.0). A turn made with a
[run grant](#run-grants) key stays on the grant's model, so the spend limit
counts every turn. A call made with a
[user token](#user-tokens-one-user-from-a-browser) that has a `models` list
stays on the model the list allowed. Either one gets the error instead.

| Reason | Fails over by default | Typical causes |
|---|---|---|
| `unavailable` | yes | 5xx, Anthropic 529 overloaded, a failed connection |
| `rate_limited` | yes | 429 after the provider's own backoff ran out |
| `quota_exhausted` | yes | out of credit or quota, an Anthropic workspace spend cap, OpenAI `billing_hard_limit_reached` |
| `auth_rejected` | yes | 401/403, a revoked key, a disabled organization, expired AWS credentials |
| `model_unavailable` | no | 404, an unknown or retired model id |
| `timeout` | no | the request's `request_timeout_seconds` passed with no answer |

Validation errors and refusals never fail over. `model_unavailable` is off
because an unknown model id usually means a typo that a working fallback would
hide. `auth_rejected` is on because a revoked key otherwise takes a provider
out entirely; the library logs every failover, so a rejected key still shows
up while traffic keeps flowing. Leave it out of `fallback_on` to make a bad
key fail loudly instead.

**Same account.** After a spend cap or a rejected key, the provider's other
models would fail the same way, so the chain skips the rest of that account
and goes to the next provider. Per-model limits (a Gemini daily quota, Bedrock
model access) keep the account's other models in play. The error body's
`account_wide` says which kind a failure was.

**Cooldown.** A model that failed with one of these reasons rests before it
is tried again (library 3.7.0): 30 seconds after `unavailable`,
`rate_limited`, or `timeout`, five minutes after `quota_exhausted` or
`model_unavailable`, an hour after `auth_rejected`. A request during the rest
starts at the next model instead of paying the failed one's backoff again,
and the response reports it as `served_by_fallback` although the requested
model was never asked. A resting model is tried last, never dropped, so a
cooldown cannot fail a request the chain could have served. The bench is per
process and ends as soon as the model serves a request. `"cooldown": false`
restores the old behaviour, and
`{"enabled": true, "seconds": {"rate_limited": 10}}` tunes one reason.

**Timeouts.** `timeout` is off by default because the deadline is yours, and
each candidate adds its own wait. To treat a provider that hangs as an outage,
add `timeout` to `fallback_on`, then send a short `request_timeout_seconds`
with `"retry_policy": "none"`. Without the latter, the Anthropic and OpenAI
SDKs retry a timeout twice before the chain sees it. `retry_policy` is
accepted on `/v1/structured` and `/v1/conversations/turn`. The library offers
no per-call setting for a plain text prompt, so for `/v1/completions` set
`completions.retry_policy` to `none` on the deployment. A timeout that reaches
the caller is a 504 `provider_timeout`. `request_timeout_seconds` must be above
0; from 1.23.0 any other value is a 422. A streamed completion doesn't accept
it; on a streamed turn it limits the wait for each piece (from 2.2.0).

**Bedrock.** From 1.23.0 the Bedrock engines work on the buffered routes and
in a fallback chain, for example `"bedrock:amazon.nova-lite-v1:0"`. They use
the AWS credential chain and `AWS_REGION` (`us-east-1` by default);
[`env_template`](env_template) lists the variables, and `make gcp-deploy` sets
none of them. On Bedrock, `request_timeout_seconds` is the connection's read
timeout. `retry_policy` does not control boto3's own retries: set
`AWS_MAX_ATTEMPTS=1` to turn them off. From 1.27.0 a Bedrock engine runs
under a model profile with the profile's `aws` credentials.

**Gemini model names.** From 1.23.0 a `google-gemini` model the library does
not list is sent to Gemini as given. Before, `gemini-3.8-flash` answered in
its place. If Gemini does not serve the name, the shipped model check
(`model_check.mode` `prune`) refuses it with a 503 `provider_not_configured`,
as it did before. With the check off, or when it could not get an answer, the
response is a 400 `provider_rejected_request`. Under a model profile either
case is a 424 `profile_client_unavailable`. An unlisted model has no price, so
`usd_cost` is null and a run grant refuses it.

**A retired model.** From 2.3.0 (ai-api-unified 4.17.0, with 4.16.1) the
library refuses a model its provider has withdrawn, such as `gpt-5` or
`claude-sonnet-4-5`, when its client is built, before any call. A model the
request named answers 400 `model_retired`, and `detail` names the
replacement. A retired model the deployment's own config names is the
deployment's to fix: 503 `provider_not_configured`.

**An engine with no model.** From 1.45.3 (ai-api-unified 4.11.1) a request
that names an engine but no model gets that engine's own default model,
never the configured model of another engine. `azure-openai` and
`openai-compatible` have no default, so name a model with them. Without one,
the response is a 400 `invalid_request` ("needs a model") from 1.45.4
(ai-api-unified 4.12.0); 1.45.3 and earlier answered 503
`provider_not_configured`. When the
deployment picked the engine (`"engine": "auto"`), or a model profile's own
default did, a missing model is the deployment's or the profile's fault: a
503, or under a profile a 424 `profile_client_unavailable`.

`/v1/completions` (buffered and streamed), `/v1/structured`, and
`/v1/conversations/turn` take part. Responses name the model that actually
answered:

```json
{"text": "...", "engine": "openai", "model": "gpt-5.6-luna",
 "served_by_fallback": true}
```

A stream reports the same three fields in its `done` event, and it fails over
only before its first chunk. `usd_cost` is priced at the model that answered.
When every model fails, the error body carries the last one's `engine`, its
`fallback_reason`, and `account_wide`.

Send `"fallback": false` on a request when only the requested model will do.
Batches, token counts, and the model catalogue always use the requested
engine.

**Conversations.** A turn that failed over returns a `conversation_token` in
the fallback's shape. Keep sending the engine you asked for; `engine` in each
response tells you which served. While the history is plain text, a turn can
go to any model in the chain. Once it holds a provider's own content, such as
a tool call, only that provider's models can read it: a turn then fails over
among that provider's models in the chain (Opus to Sonnet) and skips the rest.

Every failover is logged by the library at ERROR (`FALLBACK: ...`), and each
request a fallback served at WARNING (`FALLBACK SERVED: ...`), with structured
fields a log pipeline can alert on.

### Embedding queries and documents

`/v1/embeddings` takes an optional `input_type`, forwarded to the provider
unchanged. Voyage embeds a search query differently from a stored document,
so an index built without it and searched with it returns worse matches.
Engines that do not distinguish the two, Gemini among them, ignore it.

Gemini takes a task type instead, set for the whole deployment with
`embeddings.task_type` in `config/models.json` (library 4.20.0), for example
`RETRIEVAL_DOCUMENT`. Unset, the request carries none. It changes the vectors
on gemini-embedding-001, so set it only when the stored index was built with
the same task type; gemini-embedding-2 ignores it.

**Media (3.6.0).** `POST /v1/embeddings/multimodal` gives one vector for a
text, images and other media taken together. `google-gemini` is the engine
that has a model for it. An attachment is written as on a
[prompt](#attaching-an-image-or-a-document-to-a-prompt): an artifact id, or
base64 `data` with its `mime_type`. What the model cannot read is a 400.

```bash
curl -X POST "$BASE/v1/embeddings/multimodal" -H "Authorization: Bearer $KEY" \
  -H 'content-type: application/json' -d '{
    "engine": "google-gemini", "text": "a red bicycle",
    "attachments": [{"mime_type": "image/png", "data": "<base64>"}]
  }'
```

`GET /v1/embeddings/capabilities?engine=<engine>&model=<name>` says what a
model reads, the vector sizes it makes and its limits.

### Classification

From 3.6.0 three routes answer a narrow question about one text, through the
library's classifiers. They cost less than asking a chat model the same
thing, and the answer is always one of the options you gave.

```bash
# Pick one of your options.
curl -X POST "$BASE/v1/classify/choice" -H "Authorization: Bearer $KEY" \
  -H 'content-type: application/json' \
  -d '{"text": "I was charged twice this month",
       "choices": [{"value": "billing", "description": "An invoice or a charge."},
                   {"value": "outage", "description": "Something is down."}],
       "instructions": "Pick the support queue."}'
# -> {"question_type": "choice", "choice": "billing", "confidence": 0.97,
#     "probabilities": {"billing": 0.97, "outage": 0.03}, "refused": false,
#     "engine": "openai-decisions", "model": "gpt-6-luna",
#     "usage": {"input_tokens": 61, "output_tokens": 2, ...},
#     "usd_cost": "0.0000131", "request_id": "...", ...}

# How likely is it that a condition holds?
curl -X POST "$BASE/v1/classify/predicate" ... \
  -d '{"text": "refund me now", "instructions": "Is the writer angry?"}'
# -> {"question_type": "predicate", "probability": 0.86, ...}

# Where on a scale?
curl -X POST "$BASE/v1/classify/score" ... \
  -d '{"text": "the whole site is down",
       "levels": [{"label": "low"}, {"label": "medium"}, {"label": "high"}]}'
# -> {"question_type": "score", "choice": "high", "score": 1.0, ...}
```

- **The question.** `choices` takes two or more options with distinct
  `value`s; `levels` takes two or more with distinct `label`s, lowest first.
  Each may have a `description`, which the classifier reads. `instructions`
  is optional guidance on a choice or a score, and is the condition itself
  on a predicate, where it is required. Each route also takes
  `request_timeout_seconds`, `tags`, `purpose` and `cache`.
- **The answer.** `choice` is the picked option's `value`, or the picked
  level's `label`. `probability` answers a predicate. `score` is the level's
  position from 0 (the first) to 1 (the last). `confidence` and
  `probabilities` are there when the engine reports them. `raw_text` is the
  provider's text behind the answer, for debugging; do not parse it.
- **A refusal is an answer.** A classifier that declines returns 200 with
  `refused: true` and nulls. The call was made and may have been billed.
- **The engine.** `engine` is optional. `openai-decisions` and
  `google-gemini-decisions` are the providers' own classifiers, and `jev` is
  TypeSafe's, which answers choice questions only. A completions engine
  token (`openai`, `openai-responses`, `openai-compatible`, `claude`,
  `google-gemini`, `bedrock`) classifies through that engine's structured
  output. With none named, the deployment's classifier answers: the
  `classifier` section of `config/models.json`, else `openai-decisions` when
  the deployment holds an OpenAI key. The answer's `engine` and `model` say
  which one served.
- **What an engine can answer.** `GET /v1/classify/capabilities?engine=`
  returns `supports_choice`, `supports_predicate`, `supports_score`,
  `max_choices`, `max_input_chars` and the engine's `pricing`. It asks no
  provider anything and costs nothing. A question the engine cannot answer,
  or more options than it takes, is a 400 naming the reason.
- **Long text is cut.** An engine reads at most `max_input_chars` (6,000
  unless the engine says otherwise): the first two thirds and the last third
  of that many characters. A label rarely needs the middle of a long text,
  and every character is billed.
- **Cost and the record.** The answer has `usage`, `usd_cost`, `usd_total`
  and the [request's record](#the-request-id-and-record-of-an-answer).
  `token_source` says where the counts came from: `provider`, `estimated`,
  or `none` when the call could not be metered, in which case the amounts
  are null.
- **The response cache** answers an identical question for a day on the
  shipped profile: `cache_hit: true`, `usd_cost: "0"`, and `usd_saved`. Send
  `"cache": "off"` to ask again.
- **Who may call.** A service API key. A user token needs the
  `classification` capability, and its `models` list is checked against the
  engine and model named. A run grant key cannot: it opens conversation
  turns only. The routes take `X-Model-Profile`, and then run on the
  profile's keys with the profile's `classifier` section as the default.
- **Text only.** No engine reads images today (`supports_images` is false
  for all of them), so the routes take none.

### Images and video

Both produce bytes far too large for a JSON body, so a generating call returns
a **manifest** and the bytes are fetched separately.

That split is what buys two things. `Content-Length` on the fetch lets a client
draw a real progress bar, and `Range` lets a failed transfer resume — which
matters because generation is the expensive half and has already been paid for
by the time bytes exist.

Bedrock has no image or video model from 3.3.0 (library 4.23.1): Amazon retired
Nova Canvas and Nova Reel on 2026-09-30. A request that names one answers 400
`model_retired`. A deployment that names one as its default in `models.json`
does not start. One that sets only `"engine": "bedrock"` starts with a warning,
and its requests that leave `model` out answer 503.

```bash
# Images are generated inline; they take seconds.
curl -X POST "$BASE/v1/images" -H "Authorization: Bearer $KEY" \
  -H 'content-type: application/json' \
  -d '{"prompt": "a red bicycle", "num_images": 2}'
# -> {"artifacts": [{"artifact_id": "...", "size_bytes": 1841203,
#                    "mime_type": "image/png",
#                    "url_path": "/v1/artifacts/.../content"}, ...]}

curl "$BASE/v1/artifacts/<id>/content" -H "Authorization: Bearer $KEY" -o out.png
```

The shipped `config/models.json` generates images with `gemini-nano-banana-3`
and video with `gemini-omni-1.2-flash` (from 2.3.0, library 4.17.0). Google
retired the models it named before, `imagen-4.0-ultra-generate-001` on
2026-08-17 and `veo-3.1-lite-generate-preview` on 2026-10-22, and a client for
a retired model is refused when it is built.

`image_format` is a request. Gemini's image models answer in PNG or JPEG
whatever is asked, so from 2.3.0 each artifact's `mime_type` (and the
`Content-Type` it is served with) is read from its bytes, and the requested
format is used only for bytes of no known image type.

Gemini Omni Flash makes one video of 3 to 15 seconds per job and refuses
`seed`. The library asks Google to keep each Omni request (`store: true` on
Google's Interactions API), so Google holds the prompt and the video for
that API's retention period. A job that asks for something the model refuses fails before
anything is billed, and its `error` says what was refused. The Veo models
need Vertex AI, which the shipped config does not use.

Video takes minutes, which is longer than a request should live, so it is a job:

```bash
curl -X POST "$BASE/v1/videos" -H "Authorization: Bearer $KEY" \
  -H 'content-type: application/json' -d '{"prompt": "a sunset", "duration_seconds": 5}'
# -> {"job_id": "...", "status": "queued", "percent": 0.0, "estimated": true}

curl "$BASE/v1/videos/<job_id>" -H "Authorization: Bearer $KEY"
curl -N "$BASE/v1/videos/<job_id>/events" -H "Authorization: Bearer $KEY"
```

#### Settings one engine has

From 3.6.0 a request can use the settings its engine has beyond the common
ones. One the engine does not have, or a value it refuses, answers 400 before
a job is made.

| Field | On | Does |
|---|---|---|
| `aspect_ratio` | Gemini images | `1:1`, `3:4`, `4:3`, `9:16` or `16:9`, rather than the ratio nearest `width` and `height` |
| `person_generation` | Gemini images, Veo | Whether people may appear |
| `image`, `last_frame_image` | Omni, Veo | The first frame, and the last |
| `reference_images` | Omni, Veo | People, things or a style to keep |
| `num_videos` | Veo | Up to 4 videos in one job |
| `negative_prompt`, `generate_audio`, `enhance_prompt`, `compression_quality` | Veo | As Google describes them |

An image goes in as `{"artifact_id": "..."}`, one of your own artifacts, or as
`{"mime_type": "image/png", "data": "<base64>"}`. A path or an address is not
taken, since the service would read it with its own access. `/v1/videos` takes
bodies up to `HTTP_MAX_MEDIA_REQUEST_BYTES`.

A finished video's artifact also carries `width`, `height`,
`duration_seconds`, `fps` and `has_audio`, each null when the engine does not
say. An `aspect_ratio` or `resolution` left out of a request now takes the
engine's default; before 3.6.0 it was sent as unset, and that default was
skipped.

**Before 3.6.0 no video job could finish.** Each ended with "returned no video
data": the service looked for the video's bytes on the library's result, which
has the path of a file instead. By then the provider had made the video.

#### Two kinds of progress

They are different problems and they have different answers.

**While generating, there are no bytes to measure**, so the service publishes a
figure. `/v1/videos/{id}/events` emits a `progress` event whenever it changes:

```
event: progress
data: {"job_id":"...","status":"generating","percent":42.0,"estimated":true}
```

`estimated` is the field to read. When a provider reports progress it is
`false` and the number is measured. When one does not — and many do not — the
service derives it from elapsed time, says so, and never lets a guess reach
100. Render a confident bar on a measured figure and a hedged one otherwise.

**While transferring, the client measures it** and needs nothing from the
service but an honest length:

```js
const res = await fetch(urlPath, {headers: {Authorization: `Bearer ${key}`}});
const total = +res.headers.get("Content-Length");
const reader = res.body.getReader();
let received = 0;
while (true) {
  const {done, value} = await reader.read();
  if (done) break;
  received += value.length;
  setProgress(received / total);
}
```

#### Resuming a failed transfer

`Accept-Ranges: bytes` is always sent. A client that kept what it received asks
for the rest:

```bash
curl -H "Range: bytes=1048576-" "$BASE/v1/artifacts/<id>/content" -H "Authorization: Bearer $KEY"
# 206, with Content-Range: bytes 1048576-8388607/8388608
```

A range that cannot be satisfied serves the whole body rather than failing, so
a client whose retry logic guesses wrong still gets its artifact.

#### Where artifacts live

In a bucket mounted at `HTTP_ARTIFACT_DIR`, not in the container. Cloud Run's
filesystem is in-memory, so a video would consume the instance's own memory
budget, and with several instances a retry usually reaches one that never held
the bytes.

Artifacts are namespaced by the API key's label, so one caller cannot fetch
another's by holding an id, and ids are random rather than sequential.
`HTTP_ARTIFACT_TTL_SECONDS` sets how long they are served, defaulting to a day;
the bucket's own lifecycle rule does the deleting, because a service that
scales to zero cannot be relied on to sweep.

Locally, `HTTP_ARTIFACT_DIR` is any writable directory and everything works the
same way.

### Attaching an image or a document to a prompt

`/v1/completions` takes `attachments`. Images work on the streaming path as
well as the buffered one. A PDF or a text file (from 1.38.0) goes on the
library's conversation call instead, and from 1.40.0 streams with the same
`chunk` and `done` events.

```bash
curl -X POST "$BASE/v1/completions" -H "Authorization: Bearer $KEY" \
  -H 'content-type: application/json' -d '{
    "engine": "claude",
    "prompt": "What is in this picture?",
    "attachments": [{"mime_type": "image/png", "data": "iVBORw0KGgo..."}]
  }'
```

An attachment carries bytes as base64, or names something already in the
artifact store:

```json
{"attachments": [{"artifact_id": "Qd23KHcxeC5PD2Yh..."}]}
```

That second form is how an image this service generated gets asked about
without being downloaded and uploaded again, and it is scoped to the caller who
created it — another caller's id is a 404, exactly as fetching it directly
would be.

**Which types a model accepts is the library's decision, not this service's.**
Today that is PNG, JPEG, GIF, and WebP images, PDF, and text files (`text/*`,
JSON, XML). Anything else comes back as a 400 quoting the library's reason, so
support widening upstream widens this endpoint with no change here.

The library caps media at 20 MB per message. Base64 grows it by a third, so
these routes take bodies up to `HTTP_MAX_MEDIA_REQUEST_BYTES` (28 MiB by
default) instead of the general 1 MiB; see "Request size". An `artifact_id`
attachment puts no weight in the body at all.

### Images and documents in a conversation turn

`/v1/conversations/turn` (and `/v1/structured`'s `messages`) take the
library's provider-neutral media parts in a user message's `content`, from
1.38.0 (library 4.1.0):

```json
{"system_prompt": "Be brief.", "messages": [{"role": "user", "content": [
  {"type": "text", "text": "Does this contract renew automatically?"},
  {"type": "media", "mime_type": "application/pdf", "data": "JVBERi0x...", "filename": "contract.pdf"},
  {"type": "media", "mime_type": "image/png", "data": "iVBORw0KGgo..."}
]}]}
```

Every engine translates them, so the same history works with tools, a
fallback chain, and the router. Keep sending the message unchanged on later
turns: the provider reads the media again each turn and bills it as input.

### Streaming a conversation turn

From 1.40.0, `/v1/conversations/turn` takes `stream: true` and answers over
SSE: `chunk` events with text pieces (and `thinking` pieces with
`include_thinking`), then one `done` event carrying the same body a buffered
turn returns (tool calls, `conversation_token`, usage, `usd_cost`), or one
`error` event.

```text
event: chunk
data: {"text": "The contract renews"}

event: done
data: {"text": "The contract renews yearly.", "tool_calls": [], "finish_reason": "complete", ...}
```

- From 2.2.0 (library 4.16.0) every engine streams the turn as the model
  writes it: Claude, OpenAI (both engines), Gemini and Bedrock. Before, only
  Claude did and the others sent the turn as one piece when it was done.
  Piece sizes vary: OpenAI can send a web search answer in a few large
  pieces, and a short answer in one. A silent stretch carries SSE keepalive
  comments (`: keepalive`) every 15 seconds, so an idle-timeout proxy does
  not drop a long turn.
- A failure after text has gone out ends the stream with one `error` event.
  From 2.2.0 that can happen on every engine, not only Claude: a provider
  stream cut short, or a turn stopped in the middle of a tool call (length
  limit, content filter). The event's `error` is `stream_failed` (or
  `provider_refused`, `turn_paused`), and from 2.2.0 its `detail` is the
  provider's message, as a buffered call's error body has it. A refused key,
  an exhausted account and a guardrail block are the exceptions: their
  detail is written by the service, since the message can quote a key. From
  2.2.0 that holds on buffered calls too: a 502 `provider_auth_failed` or a
  quota failure no longer carries the provider's message, and its `error`
  and `fallback_reason` still say which it was. A fallback
  chain moves to another model only before the first event.
- `request_timeout_seconds` on a streamed turn limits the wait for each
  piece, not the whole answer. The service's own request limit (900 seconds
  on Cloud Run) caps the whole.
- A turn the client stops reading is metered with the tokens reported so
  far. OpenAI and Bedrock report them only at the end. In 2.2.0 such a turn
  showed no cost there; from 2.3.0 (library 4.17.0) its tokens are estimated
  from the text sent and received, and its cost event says
  `estimated: true` and adds to `estimated_requests` in
  `/v1/costs/summary`. Each such turn also logs a warning ("stopped before
  its final event") naming the caller and engine.
- On Bedrock a streamed turn calls ConverseStream, which needs the
  `bedrock:InvokeModelWithResponseStream` permission; a streamed completion
  already did.
- A client that disconnects closes the provider stream at once.
- A grant key (its spend is recorded per turn) and a deployment whose
  guardrails check output (a stream skips that check) get the same events,
  in one piece, after the turn has run.

### Temperature and reasoning text

From 1.39.0 (library 4.0.0), `/v1/conversations/turn` and `/v1/structured`
take `temperature` (0 to 2). Each engine sends it through its own field and
caps it at its maximum (1.0 on Bedrock). Models that take only their default
drop it: Claude on the current Anthropic API, OpenAI reasoning models, and
Claude on Bedrock while it thinks. The response's `temperature` says what
happened:

```json
"temperature": {"requested": 0.3, "applied": null, "reason": "api_version_rejects_temperature"}
```

`/v1/conversations/turn` also takes `include_thinking: true`, which returns
the model's reasoning for the turn as `thinking_text` (summarized on some
providers). It is off by default, and the service does not return reasoning
an engine produced unasked: it can repeat the system prompt, and no guardrail
or redaction reads it. An OpenAI Responses summary needs a verified OpenAI
organization.

### Built-in tools

A built-in tool is one the provider defines, such as web search or a code
sandbox. The request names it and writes no schema for it. The provider runs
most of them during the call. Four (`shell`, `text_editor`, `apply_patch`,
`memory`) are run by the caller: the turn asks, and the caller's code does
the work. This service never runs one itself. From 2.1.0, on ai-api-unified
4.15.0:

| Kind | What the model can do | Runs on | `claude` | `openai-responses` | `google-gemini` | `bedrock` |
|---|---|---|---|---|---|---|
| `web_search` | Search the web and cite the pages it used | Provider | Yes | Yes | Yes | Nova 2 |
| `web_fetch` | Read the page at a URL | Provider | Yes | | Yes | |
| `code_execution` | Write code and run it in a sandbox | Provider | Yes | Yes | Yes | Nova 2 |
| `file_search` | Search a file store the deployment names | Provider | | Yes | Yes | |
| `image_generation` | Make or edit an image | Provider | | Yes | | |
| `maps` | Look up places | Provider | | | Yes | |
| `mcp` | Call the tools of an MCP server the deployment names | Provider | Yes | Yes | | |
| `tool_search` | Find the caller's own tools marked `defer_loading` | Provider | Yes | Yes | | |
| `advisor` | Ask a stronger model for advice | Provider | Yes | | | |
| `shell` | Ask the caller to run a shell command | Caller | Yes | Yes | | Claude 4 and later |
| `text_editor` | Ask the caller to view or edit a file | Caller | Yes | | | Claude 4 and later |
| `apply_patch` | Ask the caller to change a file | Caller | | Yes | | |
| `memory` | Ask the caller to read or write its memory files | Caller | Yes | | | Claude 4 and later |

The plain `openai` engine (Chat Completions) and Azure OpenAI have none; use
`openai-responses`.

**Off until a deployment allows them.** The shipped `config/models.json`
denies them all:

```json
"completions": {"builtin_tools": {"deny": ["*"]}}
```

A caller marks its own tools for `tool_search` with `"defer_loading": true` on
an entry of `tools` (from 3.6.0). Before that the field was dropped, and
`tool_search` had nothing to find.

A deployment opens the ones it wants with the library's allow and deny lists:
entries are `engine:kind` globs (`claude:web_search`, `web_fetch` for every
engine, `bedrock` for all of an engine's), and deny wins over allow. An entry
can also name one version of a tool by the provider's name
(`claude:web_search_20250305`, `claude:tool_search_tool_regex_*`); it covers
every request that would send that version. A models.json with no
`completions.builtin_tools` section, or one the service cannot read, allows
none (403): the library on its own would read a missing section as allowing
all. Check an edit with `poetry run python -m ai_api_unified.config_schema validate
config/models.json`. They are off by default because:

- Uses cost money on top of tokens.
- What a tool reads (a web page, an MCP reply, a stored file) reaches the
  model without passing the input guardrails. A page can carry instructions
  aimed at the model, which matters most when the same turn offers tools that
  change something.

A model profile's document has its own lists. They can narrow the
deployment's and never widen them: a tool the deployment denies is refused on
a profile's call too, and when the deployment's models.json cannot be read, a
profile's call gets no tool. A run grant's turns cannot use built-in tools at all
(403): web fetch reads any URL the conversation names, which would take the
run past its sandbox.

**The request.** `/v1/completions` and `/v1/conversations/turn` take
`builtin_tools`, buffered or streamed. Each entry is a kind name, or an
object:

```bash
curl "$BASE/v1/conversations/turn" -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d '{
  "engine": "claude",
  "system_prompt": "Answer briefly.",
  "messages": [{"role": "user", "content": "What is the latest release of ai-api-unified?"}],
  "builtin_tools": [{"kind": "web_search", "max_uses": 3, "allowed_domains": ["pypi.org"]}]
}'
# {"text": "...", "builtin_tool_uses": {"web_search": 1},
#  "sources": [{"url": "https://pypi.org/project/ai-api-unified/", "title": "ai-api-unified"}],
#  "builtin_tool_calls": [{"id": "srvtoolu_01", "kind": "web_search", "ok": true,
#                          "input": {"query": "ai-api-unified latest release"}, "output": null, "files": []}],
#  "builtin_tool_usd": "0.01", "usd_cost": "0.0142", ...}
```

| Field | Meaning |
|---|---|
| `kind` | One of the kinds above. A provider's own tool name is not taken (422). |
| `max_uses` | The most times the tool may run on this call. At least 1. |
| `allowed_domains`, `blocked_domains` | Bare domains (`pypi.org`), 1 to 100, never both. An empty list is refused: to the provider it would mean no filter. |
| `options` | Any other option, by a name the model's spec lists (below). |
| `server` | On `mcp`, required: an MCP server this deployment names. |
| `store` | On `file_search`, required: a file store this deployment names. |

An option the model's spec does not list is a 400, even one the provider
takes: an unlisted field can name a resource no check here reads. So are the
options this service owns: an MCP server's `server_url`, `server_label` and
`authorization`, and a file store's ids, which come from the deployment; a
tool's `type`; and the options that name a provider sandbox (`container` on
`code_execution`, `environment` on `shell`). Every caller shares the
deployment's provider key, so another caller's sandbox or store id would
reach that caller's files. A kind the model has no spec for takes no
options. An `advisor` names its `model` (400 without one), and the model
must be on a user token's `models` list, as the call's own model must (403). A kind is listed once, except `mcp`, once per
server. Gemini's tools cannot share a turn with the request's `tools`, and
`maps` and `file_search` each need a call of their own.

**One model per checked call.** These checks are made against the model that
serves the call. So a model profile's call that offers built-in tools, and
any call whose entries set `options`, `server` or `store`, runs on its first
model with `fallback` off, and `engine: "auto"` cannot make one (400). So does
OpenAI's `code_execution` kind on a deployment without
`HTTP_USER_TOKEN_SECRETS`, which only a named engine can refuse. A call
that names only kinds and typed fields keeps its fallback chain: the library
moves it only to a model that has the tools and that the deployment allows
them on.

**What a model offers.** `GET /v1/models?engine=<engine>&model=<model>`
reports `capabilities.builtin_tool_specs`: the kinds the model has and this
deployment allows, each with `runs_on` (`provider` or `caller`), a
`description`, its `options` (`name`, `type`, `required`, `description`),
`with_own_tools` (whether it can share a turn with the request's `tools`),
and `beta`. Build a picker from it rather than from a list: a kind the
library adds later appears without a client change. `mcp` appears only when
the deployment names a server, and `file_search` only when it names a store
for the engine; `capabilities.mcp_servers` and
`capabilities.file_search_stores` list their names. Options the service owns
are not listed. A kind every request would refuse is not listed either: none
at all when models.json sets no `completions.builtin_tools`, and no OpenAI
`code_execution` without `HTTP_USER_TOKEN_SECRETS`.

**MCP servers and file stores.** The deployment names them; a caller picks
one by name:

```bash
HTTP_MCP_SERVERS='{"docs": {"url": "https://mcp.example.com/mcp", "authorization_env": "DOCS_MCP_TOKEN", "allowed_tools": ["search", "read"]}}'
HTTP_FILE_SEARCH_STORES='{"handbook": {"openai-responses": ["vs_abc123"], "google-gemini": ["fileSearchStores/handbook"]}}'
```

An MCP server takes an `https` `url`, the name of the environment variable
holding its token (`authorization_env`; the token itself never goes in the
setting), and optionally `allowed_tools`, which a request can narrow and
never widen: a request's `allowed_tools` is a non-empty list of names from
the server's. A store maps each engine (`openai-responses`, `google-gemini`)
to its provider store ids. A malformed setting, or an `authorization_env`
that is not set, stops the service at startup. A model profile's call cannot
use either: they belong to the deployment's own provider keys.

**Tools the caller runs.** On a turn, a caller-run tool comes back in
`tool_calls` with `builtin_tool` set to its kind, and the caller answers it
like any tool call, with a `tool_result` on the next turn. An MCP call on
`openai-responses` with `"options": {"require_approval": "always"}` arrives
the same way, marked `mcp`; answer it with `{"approve": true}`. A completion
has no turn to answer on, so it refuses those tools with a 400, before any
provider call. `shell`, `text_editor`, `memory` and `apply_patch` run on the
caller on every engine that has them, so a completion refuses them under
`auto` and behind a fallback chain too; only options that move one to the
provider (OpenAI's `shell` with an `environment`) let it through, on the one
model they are checked against.

**What comes back.** Completions and turns return `builtin_tool_uses` (uses
by kind), `sources` (the pages the answer cites, each once; on Gemini the
`url` is a Google redirect and the title is the site's domain),
`builtin_tool_calls` (each provider-run use: `id`, `kind`, `ok`, `input`,
`output`, and `files`), and `builtin_tool_usd`. A file the tool returned
inline has its bytes, base64, in `data` with its `mime_type`. A file the
provider keeps, such as one code wrote in its sandbox, has only a `file_id`
(and `container_id`): this service does not download it. A stream carries
the fields on its `done` event. From 2.2.0 a stream with built-in tools sends
text as it arrives on every engine that has them.

**Errors.**

| Status and `error` | When |
|---|---|
| 403 `builtin_tool_denied` | The deployment's lists deny the kind. `builtin_tool` names it, `denial_reason` gives the pattern, `engine` the engine. |
| 403 `model_denied` | An `advisor`'s `model` is a model the deployment denies. |
| 403 | A run grant's turn offers a built-in tool. |
| 400 `invalid_request` | The model lacks the kind or a typed option, or a completion's model asked the caller to run a tool. |
| 403 | An `advisor`'s `model` is not on the user token's `models` list. |
| 400 | An option or name this section refuses, a caller-run tool on a completion, a call that must run on one model routed with `auto`, OpenAI `code_execution` on a deployment without `HTTP_USER_TOKEN_SECRETS`, or a history naming a sandbox that was not issued to the caller. `detail` says which. |
| 422 | A field the request schema refuses: an unknown kind or entry field, an empty domain list. |
| 422 `provider_refused` | The model declined a completion. |
| 502 `turn_paused` | A completion's tool run was still paused after the library's resumes (below). |

On a stream that has already sent text, `provider_refused` and
`turn_paused` arrive as the last `error` event, carrying the `sources` and
`builtin_tool_calls` that text may cite.

**What it costs.** The fee is added to `usd_cost` and `usd_total`, and
`builtin_tool_usd` reports it alone. Rates are list prices (the library's
table): web search is $10 per 1,000 on Claude and OpenAI, $14 per 1,000
queries on Gemini 3 and later, and $30 per 1,000 on Amazon Nova; OpenAI's
file search is $2.50 per 1,000 calls. OpenAI and Gemini report no billed
count, so the library counts the uses in the response and their fee is an
estimate. Web fetch costs tokens only. Code
execution, image generation and the advisor are billed by time, size or
another model's tokens, with no per-use price on record, so a call that used
one has `builtin_tool_usd`, `usd_cost` and `usd_total` null while the uses
are still counted. The cost events name those kinds in
`builtin_tool_unpriced`. A call that offers a built-in tool is never answered
from the response cache.

**Long runs and sandboxes.** Anthropic can pause a long tool run.
The library resumes it up to five times, and a turn still paused after that
comes back with `finish_reason: "paused"`. To continue it, send the
conversation again with that turn's `conversation_token` as the last
assistant message, no new user message, and the same `builtin_tools`. A turn
that ran code keeps its sandbox, and its files, for later turns. Every caller
shares the provider key, so each sandbox id in a `conversation_token` is
sealed for the caller it was issued to (stamped with [the service's secret](#the-services-secret))
and works only for that caller: the Claude assistant message's
`container_id`, and on OpenAI the `container_id` of a `code_interpreter_call`,
a hosted `shell_call`'s environment and a cited container file. Any other
sandbox id on a Claude assistant message is dropped, and the next turn starts
a fresh sandbox. Any other sandbox id in an OpenAI item makes the history a
400, since OpenAI needs it to replay the item. The arguments of a tool call
are left as they are, so a tool of the caller's that takes a `container_id`
keeps it. A deployment without `HTTP_USER_TOKEN_SECRETS` keeps no Claude
sandbox between turns, so a paused Claude `code_execution` turn cannot be
continued in its sandbox there, and it refuses OpenAI `code_execution`. A
provider file id (`builtin_tool_calls[].files[].file_id`) is not sealed: it
names a file under the shared provider key, so keep it to the caller it was
returned to. `/v1/route`
refuses a `provider_options` that names a `container`, `container_id` or
`environment` at any depth. A completion cannot be continued, so a paused one
is a 502 `turn_paused` that points to `/v1/conversations/turn`.

**History items.** An OpenAI history may replay the items a turn returned,
and the items that answer a call in it. It may not hold an item that would
change the request rather than replay it: `additional_tools`,
`item_reference`, `configuration_update` and any other type a response does
not return are a 400, and so is a typed item with the `assistant` role, and
an entry without a `type` that has no `role` or carries an `id` (OpenAI reads
one as an `item_reference`). A
`tool_search_output`, whether the caller wrote it or a tool result answering
a `tool_search_call` became one, may load only `function` and `custom` tools
and namespaces of them. An `mcp_list_tools`, `mcp_approval_request` or
`mcp_call` item must name a server this deployment has, and only tools in its
`allowed_tools`: while a tool list is in context OpenAI does not fetch the
server's own. The library sends history to OpenAI as written, so
any of these would otherwise reach the provider past the deployment's policy,
the options allowlist and the sandbox seal. The check applies on
`/v1/conversations/turn`, `/v1/structured` (which also checks sandbox ids)
and the OpenAI-compatible routes.

**Amazon Nova.** Web search runs in US regions only, on a US inference
profile (`us.amazon.nova-2-lite-v1:0`). Nova can spend its token limit on
reasoning and return no text; raise `max_response_tokens` if an answer comes
back empty.

**PII redaction.** From 2.4.0 (library 4.20.0) built-in tools work with the
PII redaction middleware on. Both routes send built-in tools on a
conversation call, which the library refused under redaction before. From
3.0.1 (library 4.20.4) output redaction covers what they return: sources,
inputs, outputs and file names.

`/v1/structured` does not take built-in tools, because the library runs none
on a structured call; it answers `builtin_tools` with a 400 rather than
ignore it. Search first, then pass the answer to it. The OpenAI-compatible
routes do not take built-in tools; `/openai/v1/responses` still refuses a
`web_search` tool by name.

### Speech

Voice engines differ more than any other capability here, so read the catalogue
before building a request:

```bash
curl "$BASE/v1/voices" -H "Authorization: Bearer $KEY"
curl "$BASE/v1/voices?locale=en-GB" -H "Authorization: Bearer $KEY"
```

It reports the engine's own answers: its voices, the formats it produces, its
defaults, and what it supports. Those differ enough to matter, between engines
and between one engine's models: on Google, some models send speech as it is
made and speak a dialogue, and some do neither.

**Voices.** Each entry in `voices` is one voice in one locale, and a response
holds at most 200, because one engine publishes several thousand.
`total_voices` is the real count. From 3.9.0 every voice is listed once before
any is listed again in another locale, and `next_offset` says where the next
page starts: send it back as `/v1/voices?offset=200`. It is null on the last
page. `locale` returns only that locale's voices.

**Engines.** From 3.6.0 a speech request names its voice engine with `engine`:
`openai`, `google`, `azure` or `elevenlabs`. `GET /v1/voices?engine=<engine>`
describes one. Without it the deployment's `voice.engine` speaks, and
`voice.model` applies to that engine alone. An engine whose key the
deployment does not hold (`ELEVEN_LABS_API_KEY` for `elevenlabs`;
`MICROSOFT_COGNITIVE_SERVICES_API_KEY` and
`MICROSOFT_COGNITIVE_SERVICES_REGION` for `azure`) answers 503
`provider_not_configured`.

**Models.** From 1.46.0 (ai-api-unified 4.13.0) `models` lists the engine's
speech models, each with `name`, `display_name`, `description`, `is_default`
and its own `capabilities`; `default_model` names the one a request without
`model` gets. `/v1/voices?model=<name>` describes that model, and its
`capabilities`, voices and formats become the top-level ones. From 3.10.0 each
also has its `pricing`, null when there is no price on record. A speech request
chooses one with `model`, and the response names the model that spoke. On
`openai`, from 2.0.0 (ai-api-unified 4.14.0):

| Model | Notes |
|---|---|
| `gpt-realtime-2.1-mini` | The default. Takes `emotion_prompt`. Speaking rate 0.25 to 1.5. |
| `gpt-realtime-2.1` | The larger Realtime model, at about three times the price. Same limits. |
| `tts-1-hd` | Until 2027-01-06. The default before 2.0.0. Speaking rate 0.25 to 4.0. |
| `tts-1` | Until 2027-01-06. Standard quality. |
| `gpt-4o-mini-tts` | Until 2027-01-06. Takes `emotion_prompt`. |

A name the engine does not list is a 400 that lists its models; a model the
allow/deny lists refuse is a 403. From 3.6.0 `capabilities` has every field the
library describes, including the languages, locales and formats a model lists.
The allow/deny lists are checked again on each call, so
on `azure`, where the voice decides the model, a voice from a denied family is
a 403 `model_denied` when it is used. `model_selectable` says whether the engine
takes `model` at all: the `azure` engine lists its models but chooses one from
the voice, and refuses `model` with a 400. `voice.model` in
`config/models.json` sets the deployment's default; a name the engine does not
have there is a 503.

**OpenAI shuts down `tts-1-hd`, `tts-1` and `gpt-4o-mini-tts` on
2027-01-06.** The models it names to replace them, `gpt-realtime-2.1-mini` and
`gpt-realtime-2.1`, speak only over a Realtime connection, and from 2.0.0 the
`openai` engine speaks with the mini model unless a request or `voice.model`
names another. What changes for a caller that names no model:

| | Before 2.0.0 | From 2.0.0 |
|---|---|---|
| Default model | `tts-1-hd` | `gpt-realtime-2.1-mini` |
| Default format | `flac_24000` | `wav_linear16_24000` |
| Voices | include `fable`, `nova`, `onyx` | those three are gone; `ballad`, `cedar`, `marin`, `verse` are new |
| `speaking_rate` | 0.25 to 4.0 | 0.25 to 1.5; outside it is a 400 |
| Cost report | no dollar cost | tokens and dollars |

The Realtime models are conversation models, so the library reads a text in
pieces of up to 500 characters, compares each piece's transcript with the
text, and reads a piece again when they differ, up to five tries. A reading
that stays wrong is a 502. A 4,000-character text takes about 25 seconds, where
`tts-1-hd` took 20. These models return raw audio: WAV needs no encoder, and
MP3, Opus, AAC and FLAC are encoded with ffmpeg, which the service image
carries (the `imageio-ffmpeg` dependency, linked into PATH as `ffmpeg`). A
deployment run without an `ffmpeg` on PATH offers only WAV on these models,
and `/v1/voices?model=<name>` says so. The older models report a deprecation
warning when their client is built until their shutdown date.

Raw audio is large: a 20,000-character text is about 20 minutes, or 64 MB of
WAV, and synthesis holds several copies of it. So each worker synthesizes at
most 20,000 characters of text at once, on every engine. The limit is per
worker: the deployment runs one worker on 512 MiB (`WEB_CONCURRENCY=1`), and
the image's default of two workers needs about 1 GiB. A request that would
go over waits for the ones ahead of it, first come first served; short texts
run side by side. A request that has not started after 10 minutes is answered
503 with `Retry-After: 60`, and one whose caller disconnects while it waits is
dropped without being synthesized. Blank `text` is a 400.

```bash
curl -X POST "$BASE/v1/speech" -H "Authorization: Bearer $KEY" \
  -H 'content-type: application/json' \
  -d '{"text": "The quick brown fox.", "voice_id": "marin",
       "audio_format": "mp3_24000"}'
# -> {"artifact": {"artifact_id": "...", "mime_type": "audio/mpeg",
#                  "size_bytes": 48213, "url_path": "/v1/artifacts/.../content"},
#     "model": "gpt-realtime-2.1-mini", "duration_seconds": 1.8, ...}
```

The clip is stored rather than inlined, like a generated image, so it is
fetched with a progress bar and a resumable range.

`emotion_prompt` and `use_ssml` are refused with a 400 when the model that
would speak reports no support for them, and so is a `speaking_rate` outside
the model's `min_speaking_rate` to `max_speaking_rate`. Sending them anyway would be
synthesized, billed, and the instruction silently dropped.

**Speech as it is made (3.8.0).** `POST /v1/speech/stream` sends the audio
while the model is still speaking, so playback can start before the rest is
ready. It works with the models whose `capabilities` in `/v1/voices` have
`supports_audio_chunks`, today Google's `gemini-3.8-flash-tts` and
`gemini-3.8-flash-lite-tts`; any other is a 400. (`supports_streaming` is
another thing: how the library fetches a whole clip.) `/v1/catalog` says the
same for every model at once, in the `speech` of its `text_to_speech` use.

```bash
curl -N -X POST "$BASE/v1/speech/stream" -H "Authorization: Bearer $KEY" \
  -H 'content-type: application/json' \
  -d '{"engine": "google", "model": "gemini-3.8-flash-tts",
       "text": "The quick brown fox.", "voice_id": "Kore",
       "emotion_prompt": "calm"}'
# event: start
# data: {"engine":"google","model":"gemini-3.8-flash-tts","voice_id":"Kore",
#        "audio_format":{"key":"pcm_24000","sample_rate_hz":24000,...}}
# event: audio
# data: {"audio":"<base64>"}
# event: done
# data: {"engine":"google","chunks":14,"size_bytes":96000,"request_id":"...",...}
```

| Event | Carries |
|---|---|
| `start` | The engine, model and voice, and the `audio_format` of the pieces |
| `audio` | One piece of audio, base64 in `audio`. Joined in order, the pieces are the whole clip |
| `done` | `chunks`, `size_bytes`, and the [request's record](#the-request-id-and-record-of-an-answer) with its cost |
| `error` | `error`, `detail`, `chunks_delivered`, and what the request cost |

- **The format is the model's.** Today it is `pcm_24000`: raw 16-bit
  little-endian mono samples at 24 kHz, with no file header. `audio_format`,
  `speaking_rate` and `use_ssml` are therefore refused here with a 422.
- **Nothing is stored.** For a clip to fetch later, use `/v1/speech`.
- **A failure before the first audio is an HTTP error**, with the status
  `/v1/speech` would give, when it comes within 10 seconds. After that, or
  once audio has been sent, it is an `error` event, and the audio before it is
  incomplete. A stream is never retried once audio has been sent. A long
  silence sends an SSE comment (`: keepalive`), which clients ignore.
- **Closing the connection stops the speech.** The provider still bills the
  audio it had made.
- **A stream waits its turn too**, but counts a third of its characters
  against the worker's 20,000, because it holds one copy of the audio at most.

**Several speakers (3.8.0).** `POST /v1/speech/dialogue` speaks a dialogue in
one request, each speaker in their own voice, and stores it as `/v1/speech`
does. `POST /v1/speech/dialogue/stream` sends it as it is made, with the events
above; its `start` has `speaker_voices` in place of `voice_id`.

```bash
curl -X POST "$BASE/v1/speech/dialogue" -H "Authorization: Bearer $KEY" \
  -H 'content-type: application/json' \
  -d '{"engine": "google", "model": "gemini-3.8-flash-tts",
       "turns": [{"speaker": "Ann", "text": "Is it ready?", "style": "eager"},
                 {"speaker": "Ben", "text": "Almost."}],
       "speaker_voices": {"Ann": "Kore", "Ben": "Puck"},
       "audio_format": "mp3_24000"}'
```

`speaker_voices` gives each speaker a `voice_id` from `/v1/voices`. A name and
a `style` are not read aloud. The models with `supports_multi_speaker` take a
dialogue of up to `max_speakers` speakers, two today; more is a 400, and so is
a speaker with no voice. The texts and styles together are at most 20,000
characters.

**When Google sends no speech.** On every speech route, an answer with no audio,
or streamed audio in a format other than the one promised, is a 502
`provider_error`, and a text Google blocks is a 422 `provider_refused` whose
`detail` gives its reason. Before 3.8.1 each was a 500.

**When speech ends early.** From 3.10.0, speech that Google stops before the
end of the text is an error too: a 422 `provider_refused` when Google blocked
the rest, otherwise a 502 `provider_error`. So is a stream whose connection
to Google is cut. A stream sends the audio it has,
then an `error` event in place of `done`. Google bills that audio, so the
error has its cost. Before 3.10.0 the part that was spoken came back as if it
were whole.

`voice.engine` in `config/models.json` selects the engine and has no default;
without it every speech endpoint answers 503 naming the setting. The shipped file sets
`openai`, so a deployment serves voice out of the box; synthesis needs
`OPENAI_API_KEY`, which the deploy already mounts. The deprecated
`AI_VOICE_ENGINE` key still overrides the file.

### Speech to text

`POST /v1/transcriptions` turns a recording into text. It tries `openai`,
then `google` (or the order in `engines`), and moves to the next engine when
one rejects its key, is rate limited, is out of quota, or is down. Under a
model profile, each engine uses the profile's key for its provider, and an
engine the profile has no key for is skipped. With a Gemini API key the
`google` engine transcribes through a Gemini model, so Cloud Speech-to-Text
does not need to be enabled. With `GOOGLE_AUTH_METHOD=service_account` and no
key, `google` uses Cloud Speech-to-Text instead, which needs `ffprobe` to
read the audio first. The image does not include `ffprobe`, so on the image
that engine fails and the call moves on to the next engine, if there is
one. Use a Gemini API key for `google` in the image. Browser recordings go as they are:
`audio/webm;codecs=opus` from Chrome and Firefox, `audio/mp4` from Safari.

```bash
curl "$BASE/v1/transcriptions/engines" -H "Authorization: Bearer $KEY" \
  -H "X-Model-Profile: user-42"
# -> {"engines": ["openai", "google"], "available": ["google"]}

curl -X POST "$BASE/v1/transcriptions" -H "Authorization: Bearer $KEY" \
  -H "X-Model-Profile: user-42" -H 'content-type: application/json' \
  -d "{\"audio_base64\": \"$(base64 -i clip.webm)\", \"mime_type\": \"audio/webm;codecs=opus\", \"language\": \"en\"}"
# -> {"text": "...", "engine": "google", "model": "gemini-3.5-flash-lite",
#     "input_tokens": 139, "output_tokens": 11, "audio_input_tokens": 94,
#     "attempts": []}
```

From 3.6.0, `models` names the model each engine uses, such as
`{"openai": "gpt-transcribe"}`; an engine left out uses its default, and
naming one the request does not try answers 400. `fallback_reasons` lists the
failures that move on to the next engine (`rate_limited`, `quota_exhausted`,
`unavailable`, `model_unavailable`, `auth_rejected`, `timeout`,
`invalid_output`, `run_failed`). Without it the first five do.

From 3.7.0 (library 4.29.0) the answer has the cost and `calls` of every
engine it reached. From 3.10.0 every engine's own model has a price, so
`usd_cost` is set when the provider reports the tokens or the length it bills;
before, only Gemini's was. The response also carries
`audio_seconds` or token counts where the provider reports them. Empty,
oversized (over 19 MB), or unsupported audio answers 400 before any engine is
called; when every engine fails, 502 names each attempt and says
[what they cost](#errors). A user token needs
the `speech` capability.

Synthesis works on the OpenAI path from library 2.24.0, which fixed the
`AIVoiceOpenAI` defect that made it raise for every caller. The Google path
still needs the Cloud Text-to-Speech API reachable by the configured
credential, which a service-account-bound API key cannot do.

### Speech to speech

`WS /v1/speech-to-speech` holds a live spoken conversation with one model:
microphone PCM in, the model's voice out, with transcripts, barge-in, tool
calls and running usage as JSON frames alongside. The engine is Amazon Nova
Sonic on Bedrock, set in models.json's `speech_to_speech` section. The client
opens the socket, sends `session.start`, then streams audio until it sends
`session.end`.

```js
const ws = new WebSocket("wss://your.host/v1/speech-to-speech");
ws.binaryType = "arraybuffer";
ws.onopen = () => ws.send(JSON.stringify({
  type: "session.start", authorization: `Bearer ${userToken}`,
  system_prompt: "Answer in one short sentence.",
}));
ws.onmessage = (m) => typeof m.data === "string"
  ? handleFrame(JSON.parse(m.data))  // session.started, transcript, interrupted, ...
  : play(new Int16Array(m.data));    // 24 kHz PCM
// then ws.send(pcm16kChunk) every ~32 ms, silence included, for the whole session
```

`GET /v1/speech-to-speech/capabilities` lists the model's voices, sample rates
and features before a session, and needs no provider credentials to do so.
From 1.43.0, with ai-api-unified 4.6.0, a session can choose its
`turn_detection` (`server`, `semantic`, or `manual` push to talk, ended by a
`turn.end` frame), send the model a picture in an `image` frame, and receives
a `session.idle_warning` a minute before the provider ends a quiet session.
On an older library those frames are refused with 4400.
From 1.44.0 `session.start` and the capabilities route take an `engine`, such
as `openai-realtime` with ai-api-unified 4.7.0, and a session can choose its
`context_overflow` (`truncate` or `error`). `usage` frames add image tokens,
cached input tokens and transcribed seconds.
From 1.45.0 `session.start` takes `tags`, which label the whole session's
events; a refused tag closes with 4400 `invalid_tags`.
A browser authenticates in `session.start`
with a user token holding the `speech_to_speech` capability, from an origin in
`HTTP_CORS_ORIGINS`. A server can use the upgrade's `Authorization` header
instead. Opening a session counts against the caller's rate limit.
`HTTP_SPEECH_TO_SPEECH_MAX_SESSIONS` (default 20) caps the sessions one key
holds open at once, and `HTTP_SPEECH_TO_SPEECH_MAX_SECONDS` (default 480) is
the longest a session runs. Each session is one cost event, attributed to the
caller. [docs/speech-to-speech.md](docs/speech-to-speech.md) is the full frame
contract, with close codes and error codes.

### Batches

Providers that support batch charge roughly half the interactive rate and
return results in hours rather than seconds. Submit, poll, and collect are
separate calls, and the caller keeps the `batch_id`.

```bash
curl -X POST "$BASE/v1/batches" -H "Authorization: Bearer $KEY" \
  -H 'content-type: application/json' -d '{
    "engine": "claude",
    "requests": [{"custom_id": "row-1", "prompt": "Classify: ..."}]
  }'
# -> {"batch_id": "claude:msgbatch_01ab~Qm9v...", "status": "in_progress", ...}

curl "$BASE/v1/batches/$BATCH_ID?engine=claude"          -H "Authorization: Bearer $KEY"
curl "$BASE/v1/batches/$BATCH_ID/results?engine=claude"  -H "Authorization: Bearer $KEY"
```

A batch id works only for the app that submitted the batch (3.0.0). Every
app's batches go to the same provider account, on the service's keys. So the
`batch_id` you get is the provider's id plus a stamp made for your app with
[the service's secret](#the-services-secret). Status, results and cancel take
only an id stamped for the app asking, with the same `engine`. Any other id
gets a 404, as if the batch did not exist. The service tells apps apart by
the label on their key in `HTTP_API_KEYS`. Keys with no label all count as one
app, `unnamed`, so give each app's key its own label. Without the secret,
every batch endpoint answers 503. An id from before 3.0.0 has no stamp and gets a 404, so
collect earlier batches before you upgrade.

`engine` travels with the id on every call. A batch lives inside one provider's
account, so the id alone does not say which client can ask about it.

Results correlate by `custom_id`, not by position: providers return them in
their own order. An item can fail while the batch ends normally, so read each
item's `status` before its `text`.

From 3.7.0 (library 4.28.0) the results say what the batch cost. `usd_cost`
and `usd_total` are the whole batch at the provider's batch rate, half the
list price on Claude, and `calls` has one item for it, with the `batch_id`.
When the library could price only some of the requests, that item's
`unpriced_requests` says how many `usd_cost` leaves out, and `usd_total` is
null. The submit and status calls have no cost: the tokens arrive with the
results. Fetching the results again returns the same amounts, not a second
charge, and [`/v1/costs/summary`](#cost-rollups) counts the batch once.

Each result carries its `usage`, which includes cache reads and writes when
the provider reports them, and from 3.7.0:

- `provider_reported_model`: the exact model that answered the request.
- `builtin_tool_uses`: how often each built-in tool ran, such as
  `{"web_search": 2}`.
- `uncharged`: true when Claude declined the request and Anthropic does not
  bill it. `usage` still has its tokens, so leave them out of any cost you
  work out from `usage`.

From 3.6.0 a request in a batch takes its own `thinking` level, and the
submit answer's `thinking` says, by `custom_id`, the level each request asked
for and the one it was sent with. A later status call has none: the provider
does not keep it. A batch also returns `provider_model_name`, the model the
provider ran it on, and `provider_metadata`, whatever else the provider
reported, on the batch and on each result. Its keys are the provider's and
can change; a value JSON cannot carry is given as text.

The library's blocking `run_batch` is not exposed. Behind an HTTP endpoint it
would hold a connection open for hours and lose everything if it dropped.

A batch of 1,000 prompts will exceed the 1 MiB `HTTP_MAX_REQUEST_BYTES`
default long before it reaches the 1,000-item cap, so a deployment submitting
large batches raises that setting.

### Model catalog

`engine` is required. Listing every engine would construct a client per engine
on one request, and construction re-reads configuration and makes a network
round trip on Gemini.

`models` and `catalog` are reported separately. `models` is what the provider
says is available now; `catalog` is the library's registry — lifecycle status,
sunset date, replacement, pricing. A model can appear in one and not the other,
and a provider model with no catalog entry is uncatalogued, which is not the
same as free.

On Gemini, `models` is checked against the provider's live catalogue from
library 2.26.1, and the answer is cached for 15 minutes on the pooled client.
Before that it was a static list naming the four Gemini 2.0 models, which
Google has retired: they were advertised here while a call to one answered 404.

Pricing rates are strings. They are decimal money values, and binary floating
point cannot hold them exactly: `0.075` arriving as `0.07499999999999999` would
be wrong in a field used to compute cost.

From 3.6.0 each `catalog` entry has `description`, `description_source` and
`description_url`: the text [`GET /v1/catalog`](#the-librarys-whole-catalog)
gives for the model, to show a person. `published` means it is quoted from
the page at `description_url`; `library` means it is the library's sentence
for the model's capability. Show it and do not match on it.

`capabilities` describes one model, named in `model`: the engine's default, or
the one `?model=<name>` asks for. It is one model because the library reports
capabilities per client. `capabilities.builtin_tool_specs` holds the
[built-in tools](#built-in-tools) that model has and this deployment allows,
by kind, with the options each takes; a client shows a tool picker only when
it is not empty. `capabilities.mcp_servers` and
`capabilities.file_search_stores` name the MCP servers and file stores a
request may pick.

From 3.6.0 `capabilities` also says what the library knows of the model: its
context window, knowledge cutoff, the data types it reads, its `thinking`
levels, and whether it streams, uses tools, returns structured output, counts
tokens, batches and caches prompts. A field the library does not state is
null.

```bash
curl "$BASE/v1/models?engine=claude&model=claude-sonnet-5-5" -H "Authorization: Bearer $KEY"
# {..., "model": "claude-sonnet-5-5",
#  "capabilities": {"builtin_tool_specs": {"web_search": {"kind": "web_search", "runs_on": "provider",
#      "provider_type": "web_search_20250305", "description": "...", "with_own_tools": true, "beta": false,
#      "options": [{"name": "max_uses", "type": "integer", "required": false, "description": "..."}, ...]}},
#   "mcp_servers": [], "file_search_stores": []}}
```

### The library's whole catalog

`GET /v1/catalog` (3.3.0, library 4.23.1) returns every engine and model the
library supports, in one call. It needs an API key, like every `/v1` route; a
user token or a grant key answers 403. It builds no client and calls no
provider.

It says what the library supports, not what this deployment allows. It ignores
the allow and deny lists, the models set in `models.json`, and which provider
keys are set. It also lists engines whose packages the image does not install,
such as Voyage. For what one engine offers this deployment now, use
`GET /v1/models`.

```bash
curl "$BASE/v1/catalog" -H "Authorization: Bearer $KEY"
# {"library_version": "4.27.0",
#  "engines": [{"capability": "completions", "engine": "claude", "provider": "anthropic",
#               "default_model": "...", "has_known_models": true, "models": ["..."], "alias_of": null}, ...],
#  "models": [{"provider": "openai", "model": "gpt-6-luna", "status": "active",
#              "sunset_date": null, "recommended_replacement": null,
#              "description": "...", "description_source": "published",
#              "description_url": "https://...",
#              "uses": [{"capability": "completions", "engines": ["openai", "openai-responses"],
#                        "pricing": {...}, "purpose": "...", "input_usd_per_1m_tokens": "0.10",
#                        "output_usd_per_1m_tokens": "0.50"}, ...],
#              "capabilities": ["completions", "classification"]}, ...],
#  "descriptions_checked_on": "2026-12-25",
#  "service_version": "3.6.0"}
```

- **Descriptions.** From 3.4.0 (library 4.24.0) each model has a
  `description` to show in a model picker. When `description_source` is
  `published`, it is a sentence or two quoted from the page in
  `description_url`, which is usually the provider's. When it is `library`,
  nothing usable is published: `description` is the library's sentence for
  the model's capability, and `description_url` is null. Each use has a
  `purpose`: the library's sentence for that capability, the same for every
  model. `descriptions_checked_on` is the day the library last found every
  quote on its page. A quote is the publisher's own words, so a claim such as
  "most capable" can be older than the provider's newest model. The wording
  changes between library versions, so show it and do not match on it.
  From 3.6.0 each `catalog` entry of `GET /v1/models` carries the same
  `description`, `description_source` and `description_url`.
- **Lifecycle.** Read `status`, `sunset_date` and `recommended_replacement`
  from the top-level `models`, which includes retired models. An engine's own
  `models` leaves most of them out. On an `active` model, `sunset_date` is the
  earliest day the provider may withdraw it, for planning only. A model the
  library has no lifecycle record for is reported `active`.
- **Defaults.** `default_model` is the library's default, not one set in
  `models.json`. It is null when a request must name a model.
- **Unknown models.** `has_known_models` is false for `openai-compatible` and
  `azure-openai`, whose models depend on the server they point at.
- **Prices.** They are strings, as in `/v1/models`. Each token price is null
  when the model has none: an embedding model has no output price. For text to
  speech, the input price is the rate for text. `pricing` holds the full
  price in the `unit` the provider bills: tokens, characters, minutes, seconds
  or images. Its `upcoming` has token prices a provider has announced, and the
  day they start; from that day (UTC) they are the price. From 3.10.0
  `/v1/models` and `/v1/voices` have the same fields.
- **Uses.** One model can have two `uses` with the same capability at
  different prices. `gpt-6-luna` classifies through `openai-decisions` at one
  price and through `openai` at another. Match a use by its `engines` too.
- **Voice.** It is split into `text_to_speech` and `speech_to_text`.
- **Classification.** The [`/v1/classify`](#classification) routes, a
  [router](#difficulty-routing) and a [guardrail](#guardrails) use those
  models.

The image prints the same document with no server, no keys and no network, so
a deployment check can read it before a deploy:

```bash
docker run --rm --network none ghcr.io/davecthomas/ai-api-unified-http:3.7.0 \
  python -m ai_api_unified_http.catalog > catalog.json
```

From a checkout, run `poetry run python -m ai_api_unified_http.catalog`.

### Conversations are stateless

Each turn carries the full history, and the caller executes any tools the model
asks for. A turn response includes `conversation_token`; replay it by placing
it as the content of an assistant message, in the position that turn occurred:

```json
{"messages": [
  {"role": "user", "content": "first question"},
  {"role": "assistant", "content": "v2.eyJtZXNzYWdl..."},
  {"role": "user", "content": "follow up"}
]}
```

Ordering is yours, because only you know where a new user message belongs
relative to the previous assistant turn. Echo the token without parsing it: it
carries provider-specific content whose shape changes with the engine and the
library version. A token from a version the service no longer accepts is
rejected with a 400.

Answer a tool call with one message per result, after the assistant message
that asked for it, in the same shape on every engine:

```json
{"messages": [
  {"role": "user", "content": "read notes.txt"},
  {"role": "assistant", "content": "v2.eyJtZXNzYWdl..."},
  {"type": "tool_result", "tool_call_id": "toolu_01A", "result": {"output": "..."}, "is_error": false}
]}
```

`tool_call_id` is the `id` of the tool call from the turn response, and
`result` is any JSON object. From 1.19.0 the service builds the serving
engine's own tool-result message from it. A turn a fallback answered gets its
results in that fallback engine's shape, and results that answer one turn go
to Claude and Gemini as one message, which Gemini requires. A tool result already in an engine's own shape still passes through
unchanged. A malformed `tool_result` is answered with 400 before any provider
call.

From 1.11.0 the token holds the turn in the answering engine's own replay
shape. Before that, an OpenAI or Gemini token could not be replayed at all:
the second turn came back as a 400 from the provider. Claude tokens from
earlier versions (`v1.`) are still accepted.

A deployment whose PII redaction covers output returns no token (from
2.4.0): the token would carry the model's unredacted turn. Continue such a
conversation by sending the turn's `text` as the assistant message. A tool
loop needs a deployment that redacts input only, since without the token
only an OpenAI engine can take the turn back.

From 2.3.1 (library 4.18.0) a Bedrock turn whose reasoning came back
encrypted gets a token starting `v3.`. Before, packing that turn failed and
the request answered 500. Other turns still get `v2.` tokens. Treat both
the same: echo the token back as it is. A turn a fallback answered now
replays to that fallback engine on any instance. Before, an instance that
had not yet used the fallback sent the history to the primary, which
rejected it.

`tool_choice` forces the model to call the named tool. Claude Opus 5.5 and
Fable 5.1 refuse any forced choice, so a turn setting one on those models is
answered with 400 before it reaches the provider. Leave it unset and name the tool in the prompt instead.

That shape reaches every engine from library 2.26.1. Gemini rejected a string
`content` in its own client before, so this endpoint and `/v1/structured`
answered 500 for a Gemini caller sending history; both now return a turn.

## Versioning

The `/v1/` URI prefix bumps only on breaking request or response shapes, and
`/v1` and `/v2` can run side by side during a migration.

The service version follows semver, independently of both the URI prefix and
the pinned library. Patch for fixes and internal changes, minor for new
endpoints or fields, major for breaking deploy or config changes.
`tests/test_version_sync.py` fails when `pyproject.toml`,
`src/ai_api_unified_http/__version__.py`, and the title of this file disagree.

Every merge to `main` is tagged `vX.Y.Z`, the version it set, on its merge
commit. A tag records the release and deploys nothing; deploying it is the
separate step in [Deploying from CI](#deploying-from-ci). There is no PyPI
publish step.

## TypeScript client

The service describes itself at `/openapi.json`: every endpoint, every field
you can send, every field that comes back. A tool reads that description and
writes the TypeScript for you. That is what "generated" means here — nobody
types the request and response shapes by hand, so they cannot disagree with the
service.

Whoever calls the API gets an editor that knows the field names:

```js
// hand-written: nothing checks this, and the typo ships
fetch("/v1/completions", { body: JSON.stringify({ engine: "claude", promt: "hi" }) });

// generated: the typo is an error before the code runs
client.raw.POST("/v1/completions", { body: { engine: "claude", promt: "hi" } });
```

Responses work the same way. `data.text` autocompletes because the tool read
the spec and knows the field exists.

[`clients/typescript`](clients/typescript) holds the client.

```ts
const client = createAiApiClient({ baseUrl, apiKey, caller: { callerId: "user-42" } });
const { data, error } = await client.raw.POST("/v1/completions", {
  body: { engine: "claude", prompt: "Name three primary colors." },
});
```

```bash
make client         # regenerate after changing any request or response shape
```

CI regenerates the spec and the client on every pull request and fails when the
committed output has moved. Streaming is hand-written, because server-sent
events are outside what OpenAPI describes.

## Browser console

[ai-api-unified-http-webapp](https://github.com/davecthomas/ai-api-unified-http-webapp)
drives every endpoint from editable inputs, renders SSE as it arrives, and
holds conversation history in the page. It is a separate repo so this one holds
only the service, and so the two version independently.

Nothing here depends on it, and it needs no checkout of this repo: it is a
static page that calls whichever service URL it is given, including a
deployment. Its README covers running it.

What this repo owes it is the CORS origin. `http://localhost:3000` is admitted
by default, which is where that console serves; deployments set
`HTTP_CORS_ORIGINS` to their real origins. Never set it to `*`: any site's
page could then call the service with a token it holds.

From an admitted origin, a page may use every method the service serves
(GET, POST, and from 1.45.2 PUT and DELETE, for model profiles, run grant
revocation and the admin cache) and send any request header, so the
service's own headers and OpenAI's JavaScript SDK (with a
[user token](#user-tokens-one-user-from-a-browser)) work from a browser. A
page can read `X-AI-Cost-USD`, `X-RateLimit-Limit`, `X-RateLimit-Remaining`,
and `Retry-After` on its responses. Cookies are never sent: authentication is
the bearer header alone.
