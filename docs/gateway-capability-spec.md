# Gateway capability spec: OpenAI compatibility, per-user keys everywhere, cost rollups, Azure OpenAI

Status: proposed, 2026-12-02. Covers four features. Each one fills out a
capability that the ai-api-unified-http service or the ai_api_unified library
already has in part.

| # | Feature | Where | Scorecard |
| --- | --- | --- | --- |
| 1 | OpenAI-compatible endpoints | ai-api-unified-http service | r0-3 3→5, r8-0 4→5 |
| 2 | Per-user provider keys for every capability | ai_api_unified library, then the service | r6-1 3→5 |
| 3 | Cost rollups by user, team, and project | ai-api-unified-http service | r5-0 3→5 |
| 4 | Azure OpenAI completions | ai_api_unified library, then the service | |

Rules that hold across all four:

- Provider keys never leave the ai-api-unified-http service or a secret
  store. No log, span, response body, or error carries one.
- Existing routes and request shapes do not change, so every service change
  is a minor version.
- Each library feature is an optional extra or needs no new dependency.

## 1. OpenAI-compatible endpoints (ai-api-unified-http service)

### What exists

The ai-api-unified-http service has its own request shapes:
`POST /v1/completions` takes one `prompt`, `POST /v1/conversations/turn` takes
`system_prompt` plus `messages` and `tools`, and `POST /v1/embeddings` takes
`inputs` and returns `vectors`. An OpenAI SDK cannot call any of them. Two of
OpenAI's paths, `/v1/completions` and `/v1/embeddings`, are already taken by
the native routes with different shapes.

### Design

A second router mounted at **`/openai/v1`**, so an OpenAI SDK points at the
service with one setting and the native `/v1` routes stay as they are:

```python
from openai import OpenAI

client = OpenAI(base_url="https://<host>/openai/v1", api_key="<service key>")
client.chat.completions.create(model="claude:claude-sonnet-5-5", messages=[...])
```

Routes:

| Route | Maps to |
| --- | --- |
| `POST /openai/v1/chat/completions` | `asend_conversation`, or `asend_structured_output` when `response_format` is a JSON schema |
| `POST /openai/v1/embeddings` | `agenerate_embeddings_batch` |
| `GET /openai/v1/models` | the service's model catalog, as `{object: "list", data: [{id, object: "model", owned_by}]}` |

**Model names.** The `model` field is `<engine>:<model>`, the form the
ai_api_unified library already uses for fallback candidates, such as
`claude:claude-sonnet-5-5` or `google-gemini:gemini-embedding-001`. A bare
`<engine>` uses that engine's default model from models.json. Anything else
is a 404 `model_not_found`. `GET /openai/v1/models` lists the ids in this
form, so a client can discover them.

**Auth and attribution.** OpenAI SDKs already send
`Authorization: Bearer <key>`, so the existing API keys work unchanged.
`X-Model-Profile`, `X-Caller-Id`, `X-Session-Id`, `X-Workflow-Id`, and the new
`X-Team-Id` and `X-Project-Id` (feature 3) are read as on the native routes;
OpenAI SDKs send them through `default_headers`. The request's `user` field
is treated like `X-Caller-Id` when that header is absent. A run grant key is
accepted on chat completions: the grant pins the engine and model, so the
request's `model` must match the grant's or be omitted, and the grant's spend
limit applies as on the turn route.

**Chat request mapping.**

| OpenAI field | Library argument |
| --- | --- |
| `system` and `developer` messages | joined into `system_prompt` |
| `user`, `assistant`, `tool` messages, `tool_calls` | `messages`, in the library's neutral tool-call form |
| `tools` (type `function`) | `AITool(name, description, input_schema, strict)` |
| `tool_choice`: `auto`, `none`, `required`, or a named function | `tool_choice` |
| `max_completion_tokens`, or `max_tokens` | `max_response_tokens` |
| `response_format` `json_schema` | `asend_structured_output` with that schema |
| `response_format` `json_object` | `asend_structured_output` with an open object schema |
| `temperature`, `top_p`, `stop`, `seed` | `provider_options`, passed to engines that take those names |
| `reasoning_effort` | the library's `thinking` level |
| `stream`, `stream_options.include_usage` | see Streaming |

Fields with no equivalent are a 400 `unsupported_parameter` naming the field:
`n` above 1, `logprobs`, `top_logprobs`, `logit_bias`, `audio`,
`modalities`, `prediction`, `parallel_tool_calls: false`, and image or file
content parts until the native routes' attachment handling is wired in. A
silent drop would change what the caller asked for.

**Chat response.** `{id: "chatcmpl-<call id>", object: "chat.completion",
created, model, choices: [{index: 0, message: {role: "assistant", content,
tool_calls}, finish_reason}], usage}`.

- `model` echoes the request's model id.
- `finish_reason` maps the library's values: complete → `stop`, length →
  `length`, tool use → `tool_calls`, refusal → `content_filter`.
- `usage` carries `prompt_tokens`, `completion_tokens`, `total_tokens`,
  `prompt_tokens_details.cached_tokens`, and
  `completion_tokens_details.reasoning_tokens` when reported.
- The call's cost goes in an `X-AI-Cost-USD` response header, so the body
  stays exactly OpenAI's shape.

**Streaming.** `stream: true` returns OpenAI's server-sent events:
`data: {chat.completion.chunk}` frames, then `data: [DONE]`. With
`stream_options.include_usage`, a final chunk with empty `choices` carries
`usage`.

- A request with one user message, an optional system prompt, and no tools
  streams live through the library's `send_prompt_streaming`.
- Any other request runs buffered and is sent as a stream of one content
  chunk, then the tool-call chunks, then the finish chunk. Clients that
  always stream keep working. True streaming for conversations and tools
  needs a library streaming conversation API, which is outside this spec.
- An error after the first frame is sent as one
  `data: {"error": {...}}` frame, then the stream ends without `[DONE]`.

**Embeddings.** Request `{model, input, dimensions, encoding_format}`.
`input` is a string or a list of strings. Token-array input is a 400.
`encoding_format: "base64"` returns little-endian float32 bytes in base64.
Response `{object: "list", data: [{object: "embedding", index, embedding}],
model, usage: {prompt_tokens, total_tokens}}`.

**Errors.** OpenAI's shape, `{"error": {"message", "type", "param", "code"}}`.
The HTTP status is the same as the native route's for the same failure:

| Native error | `type` |
| --- | --- |
| 400 and 422 | `invalid_request_error` |
| 401 | `authentication_error` |
| 402 grant spend limit | `insufficient_quota` |
| 404 | `not_found_error` |
| 429 | `rate_limit_error` |
| 424 profile credential | `invalid_request_error`, with the native code in `code` |
| 5xx | `api_error` |

**OpenAPI.** The routes are left out of `/openapi.json` with
`include_in_schema=False`. OpenAI's SDKs are their clients, and the generated
TypeScript client stays the native API's.

### Tests

- The official `openai` Python package, pointed at the FastAPI test client
  through `http_client`: chat with and without tools, a multi-turn tool loop,
  structured output, buffered and live streaming with usage, embeddings in
  float and base64, and model listing.
- The error mapping table, one case per row.
- Every unsupported field is rejected by name.

## 2. Per-user provider keys for every capability (library, then service)

### What exists

ai_api_unified 3.32.0 added per-call keys, but only for completions and
classification. `AIFactory.get_ai_completions_client(..., api_keys=,
credential_id=)` resolves an `AICredentials` and passes `api_key=` to the
engine's constructor. Allowed providers are `openai`, `anthropic`, `google`,
and `openai_compatible`. The ai-api-unified-http service honors model
profiles only on `/v1/completions`, `/v1/structured`, and
`/v1/conversations/turn`, and answers 400 `model_profile_not_supported`
everywhere else. Bedrock under a profile is a 424 `profile_engine_unsupported`.

Gaps in the library:

- `get_ai_embedding_client`, `get_ai_images_client`, `get_ai_video_client`,
  and `get_ai_voice_client` take no `api_keys` or `credential_id`.
- `AiOpenAIEmbeddings` and `AIVoiceOpenAI` read `OPENAI_API_KEY` from the
  environment and never take a key.
- The Gemini embeddings, images, videos, and voice engines never pass a key to
  `get_client`. The images and videos engines would silently ignore an
  `api_key` keyword, because `AIBase.__init__` swallows unknown keywords, and
  then use the environment's key. That is the most dangerous gap: a caller
  would be billed to the service's account without any error.
- Voyage, ElevenLabs, and Azure Speech read keys only from the environment.
- Bedrock engines use boto3's default credential chain, and `AICredentials`
  holds one string per provider, which cannot hold AWS credentials.
- The embeddings, images, and videos model check probes with the
  environment's credentials.

### Design: ai_api_unified library

**Credentials.** `api_keys` values become `str | AIAwsCredentials`.
`AIAwsCredentials(access_key_id, secret_access_key, session_token=None,
region=None)` is a frozen model whose repr hides every value and which refuses
pickling, like `AICredentials`. New credential providers:

| Provider | Value | Engines |
| --- | --- | --- |
| `aws` | `AIAwsCredentials` | `bedrock`, `anthropic` (Claude on Bedrock), `titan`, Nova images and videos |
| `voyage` | key | `voyage` |
| `elevenlabs` | key | `elevenlabs` |
| `azure_speech` | key; region stays in settings | `azure` TTS |
| `azure_openai` | key | `azure-openai` (feature 4) |
| `typesafe` | key | `jev` |

`providers.<name>.credential_ref` is added to `providers.aws`,
`providers.azure_speech`, and the new providers in models.json, and the schema
is regenerated.

**Factory.** `get_ai_embedding_client`, `get_ai_images_client`,
`get_ai_video_client`, and `get_ai_voice_client` gain the same keyword-only
`config`, `api_keys`, and `credential_id` as `get_ai_completions_client`, with
the same rules:

- A per-call key is required for the chosen engine. It never falls back to
  the environment.
- `credential_id` is stamped on the client, so the response cache, cooldowns,
  and the model-check memo keep each caller apart.
- An engine that cannot take a per-call key raises
  `AiProviderConfigurationError` naming the engine. It never runs on the
  environment's key.

**Engines.** Each engine takes `api_key` (or `aws_credentials`) as a
constructor keyword and builds its SDK client from it:

- `AiOpenAIEmbeddings` and `AIVoiceOpenAI` go through `AIOpenAIBase`, which
  already takes `api_key`.
- Gemini embeddings, images, videos, and voice pass the key to `get_client`.
  A key forces API-key auth, as on completions. Per-user Vertex AI service
  accounts are out of scope: a per-call Google credential is an API key.
- Voyage, ElevenLabs, Azure Speech, and TypeSafe take the key directly.
- `AIBedrockBase` builds a `boto3.Session` from `AIAwsCredentials` and creates
  every client from it: runtime, control plane, S3 for Nova Reel, STS and IAM
  for the organization lookup. `AiTitanEmbeddings` moves onto
  `AIBedrockBase`. The per-timeout runtime clients come from the same
  session.
- `AIBase.__init__` stops swallowing `api_key`: an engine that does not
  declare it raises `TypeError`. This closes the silent-fallback gap above.

**Model check.** `_check_capability_model` passes the call's credentials to
the checker, and the Bedrock probe takes `AIAwsCredentials`, so a check runs
with the caller's account and is cached under its `credential_id`.

**Stays process-wide.** The Bedrock Guardrails moderation client is the
service's own safety control and keeps the process credentials. Provider
settings such as base URLs and regions stay in the environment, as on
completions.

### Design: ai-api-unified-http service

- `PROFILE_PATHS` adds `/v1/embeddings`, `/v1/images`, `/v1/videos`,
  `/v1/speech`, `/v1/voices`, `/v1/tokens/count`, and the OpenAI-compatible
  routes. Batches stay out of scope, because a batch job outlives the request
  that holds the key.
- `get_embeddings_client`, `get_images_client`, `get_video_client`, and
  `get_voice_client` take the request's `ProfileScope`. Their client pools key
  on the profile hash and `credential_id`, as completions pools do.
- A video job stores its profile id and hash, and a poll re-resolves the key
  from the secret store. A key is never kept in the job record.
- An AWS credential secret is JSON:
  `{"access_key_id", "secret_access_key", "session_token", "region"}`. A
  secret that does not parse is a 424 `profile_credential_invalid` at
  `PUT /v1/model-profiles/{id}` time, as with other unreadable secrets.
- Bedrock leaves the `profile_engine_unsupported` list.

### Tests

- Library: for every engine, a per-call key reaches its SDK client
  constructor, and the environment's key is never read. Test this by setting a
  different environment key and asserting it never reaches a fake SDK
  client.
- Library: an engine without per-call support raises; images and videos no
  longer swallow `api_key`.
- Library: two `credential_id` values never share a response-cache entry,
  cooldown, model-check result, or Bedrock session.
- Service: each newly profiled route resolves the caller's key, and a profile
  missing a ref is a 424 on each route.

## 3. Cost rollups by user, team, and project (ai-api-unified-http service)

### What exists

The ai_api_unified library emits `ai_api_call_cost` and
`ai_api_request_cost` events. The ai-api-unified-http service appends them to
a JSONL file per instance. On Cloud Run that file is in memory and is lost on
restart, gunicorn workers append to it without a lock, and nothing reads it
back. `caller_id` is `<key label>:<X-Caller-Id>`. There is no team or project
field, and docs/requirements.md asks for a "durable, queryable destination".

### Design

**Dimensions.**

| Dimension | Source, first match wins |
| --- | --- |
| user | the run grant's `caller_id`, else `X-Caller-Id`, else the OpenAI `user` field |
| team | the grant's `tags.team`, else a new `X-Team-Id` header, else the API key label |
| project | the grant's `tags.project`, else a new `X-Project-Id` header, else `none` |
| key | the API key label, always |
| engine, model | the request event's `served_by` |

The new headers are sanitized like `X-Caller-Id`. They are added to the
observability tags, so they also reach every cost event, and to the CORS
allowed headers.

**Store.** Redis, which the service already uses for run grants and
profiles. Only `ai_api_request_cost` events are counted, because a request
event already sums its calls and counting both would double the spend.

- A logging handler on the cost topic puts each request event on an
  in-process queue, and a background task writes batches to Redis once a
  second. The request path never waits on Redis.
- Each event increments, in one pipeline, one hash per UTC day and distinct
  (key, team, project, user, model) combination, and adds the combination to
  that day's set. Fields are `usd_pico` (picodollars, as run grant spend),
  `requests`, `failed`, `unpriced_requests`, `input_tokens`, and
  `output_tokens`. A summary reads each day's combinations and aggregates,
  so any dimension can be filtered while grouping on another.
- Keys expire after `HTTP_COST_ROLLUP_RETENTION_DAYS`, 400 by default.
- The JSONL sink stays as the full record. The rollup is the queryable
  summary.
- If Redis is unreachable, the batch is logged and dropped, and
  `ai_api_unified_http.cost_rollup.dropped` is logged with the count. The
  JSONL record still has the spend.
- With no `HTTP_REDIS_URL`, rollups are off and the summary route answers
  503 `cost_rollup_unavailable`.

**API.** `GET /v1/costs/summary?group_by=user|team|project|key|model&from=YYYY-MM-DD&to=YYYY-MM-DD`
with optional `team`, `project`, and `user` filters. The range is at most 400
days. It returns:

```json
{
  "from": "2026-11-01",
  "to": "2026-11-30",
  "group_by": "team",
  "currency": "USD",
  "total": {"usd": "412.18", "requests": 18234, "failed": 41},
  "groups": [
    {"key": "search", "usd": "301.02", "requests": 12011, "failed": 9,
     "input_tokens": 9123456, "output_tokens": 812345}
  ]
}
```

Money is a decimal string, as in the cost events. Visibility follows the key:
an admin key (`HTTP_ADMIN_KEYS`) sees every group, and any other key sees only
spend made with its own label. The route is in the OpenAPI document, so the
TypeScript client gains it.

**Not counted.** Spend the library never prices, such as models missing from
the pricing registry or response-cache hits, is counted as requests with zero
dollars. The response includes an `unpriced_requests` count so the gap is
visible.

### Tests

- A fake Redis: three requests across two teams roll up correctly by team,
  user, and model; and `ai_api_call_cost` events are not counted.
- Day boundaries in UTC, retention set on each key, and filters.
- A non-admin key sees only its label. Without Redis the route is a 503, and
  requests still succeed.
- Redis failing during a flush drops the batch, logs the count, and never
  fails a request.

## 4. Azure OpenAI completions (library, then service)

### What exists

The ai_api_unified library has Azure Speech for text to speech and Azure
Content Safety as a guardrail, but no Azure OpenAI. The `openai-compatible`
engine builds a plain `OpenAI` client, which fits Azure's v1 API, but it has
no Entra ID auth, no deployment-to-model pricing, and no Azure settings.

### Design: ai_api_unified library

A new completions engine, **`azure-openai`**, subclassing
`AiOpenAICompletions` so it inherits chat completions, tools, structured
output, streaming, and async. Azure's v1 API takes the plain `OpenAI` client
at `https://<resource>.openai.azure.com/openai/v1/`, with the deployment name
as `model` and no `api-version` parameter
([Microsoft Learn](https://learn.microsoft.com/en-us/azure/foundry/openai/api-version-lifecycle)).

| Setting | Meaning |
| --- | --- |
| `AZURE_OPENAI_ENDPOINT` | resource URL; the engine appends `/openai/v1/` |
| `AZURE_OPENAI_API_KEY` | key auth, the default |
| `AZURE_OPENAI_AUTH` | `api_key` (default) or `entra_id` |
| `AZURE_OPENAI_TOKEN_SCOPE` | Entra ID scope, default `https://cognitiveservices.azure.com/.default` |

- Entra ID uses `azure-identity`'s `DefaultAzureCredential` through
  `get_bearer_token_provider`, passed as the client's `api_key` so the SDK
  refreshes the token before each request. It needs the new `azure_openai`
  extra (`openai`, `azure-identity`). Key auth needs only the `openai` extra.
- **Deployments and pricing.** A deployment name is chosen by the customer,
  so the pricing registry cannot know it. `providers.azure_openai.deployments`
  in models.json maps each deployment to its base OpenAI model, such as
  `{"prod-gpt": "gpt-6.1"}`. Cost uses Azure's price for that model, which
  is OpenAI's list price unless the registry has an `azure_openai` entry. An
  unmapped deployment runs unpriced, with a warning at build time.
- The engine turns off the OpenAI organization lookup, which Azure does not
  serve, and reports provider name `azure.ai.openai` in OpenTelemetry spans.
- **Model check.** Azure's data plane cannot list deployments, so the check
  reports `unchecked` instead of probing. A wrong deployment name fails on
  the first call with the provider's 404.
- **Per-user keys.** The `azure_openai` credential provider (feature 2) takes
  a key. Entra ID stays process-wide.
- **Not in this spec:** the Responses API on Azure, Azure embeddings, and
  Azure images. They can follow the same pattern later.

### Design: ai-api-unified-http service

The engine works on every completions route, and on the OpenAI-compatible
routes as `azure-openai:<deployment>`, once the service pins the library
release. A profile can name `providers.azure_openai.credential_ref`. The
service's Cloud Run settings gain the `AZURE_OPENAI_*` variables as optional
secrets.

### Tests

- A fake `OpenAI` client: the base URL is built from the endpoint, key and
  Entra ID auth both reach the client, deployment pricing resolves, and an
  unmapped deployment warns and runs unpriced.
- A live test in `*_nonmock.py`, skipped without `AZURE_OPENAI_ENDPOINT`.

## Build plan

Order is chosen so nothing waits on a library publish until it must.

| Step | Repo | PR | Depends on |
| --- | --- | --- | --- |
| 1 | ai-api-unified-http | OpenAI-compatible endpoints (minor) | none: uses the current library |
| 2 | ai-api-unified-http | Cost rollups and the team and project headers (minor) | none |
| 3 | ai_api_unified | Azure OpenAI completions engine (minor) | none |
| 4 | ai_api_unified | Per-call credentials for embeddings, images, videos, and voice; stop swallowing `api_key` (minor) | none |
| 5 | ai_api_unified | AWS credentials for Bedrock engines (minor) | step 4 |
| 6 | release | Publish the library once, with the OpenTelemetry work from 3.35.0 and 3.36.0 | steps 3 to 5, and approval |
| 7 | ai-api-unified-http | Pin the new library; profiles on every capability; Bedrock and Azure under profiles; OpenTelemetry setup | step 6 |

Steps 1 and 2 move scorecard rows r0-3, r8-0, and r5-0 with no library
release. Row r6-1 moves at step 7.
