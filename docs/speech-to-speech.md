# Speech to speech

A live spoken conversation with one model over one WebSocket. The client
streams microphone audio in, and the model's spoken reply streams back, with
transcripts, tool calls and running usage alongside. The first engine is
Amazon Nova Sonic on Bedrock (`nova-sonic`), with the models
`amazon.nova-2-5-sonic` (the default) and `amazon.nova-2-sonic-v1:0`.

This document is the contract for `GET /v1/speech-to-speech/capabilities` and
`WS /v1/speech-to-speech`, added in 1.42.0. It needs ai-api-unified 4.5.0 with
its `bedrock_speech` extra. From 1.44.1 the service pins 4.9.0, with the
`openai_speech` extra too, so every feature below is on: turn detection,
images, idle warnings, `openai-realtime`, and context overflow.

## Before a session: capabilities

```bash
curl "$BASE/v1/speech-to-speech/capabilities" -H "Authorization: Bearer $KEY"
# -> {"engine": "nova-sonic", "model": "amazon.nova-2-5-sonic",
#     "input_sample_rates": [8000, 16000, 24000], "output_sample_rates": [...],
#     "voices": [{"voice_id": "matthew", "locale": "en-US", "gender": "male",
#                 "polyglot": false, "other_locales": []}, ...],
#     "default_voice_id": "matthew", "supports_interruption": true, ...,
#     "max_session_seconds": 480, "pricing": {...}, "text_token_rates": {...}}
```

`?model=` describes a model other than the caller's default, and `?engine=`
an engine other than the caller's default, such as `openai-realtime` (from
1.44.0, with ai-api-unified 4.7.0). The answer is
for the caller's model profile when `X-Model-Profile` (or a user token's
profile) names one. `max_session_seconds` is when the service ends a
session: the model's limit, or `HTTP_SPEECH_TO_SPEECH_MAX_SECONDS` when that
is lower. A model the configuration's allow/deny policy refuses answers 403.
For Nova Sonic the answer needs no provider credentials: the voices, rates
and limits are the library's own catalog, so it comes back even where a
session could not open, such as a deployment without AWS credentials. The
`openai-realtime` client is not built without `OPENAI_API_KEY`, so describing
it answers 503 `provider_not_configured` where the key is unset.

From ai-api-unified 4.6.0 the answer also carries:

- `native_input_sample_rates`, `native_output_sample_rates`: the rates the
  model itself takes and speaks. Any other rate in `input_sample_rates` or
  `output_sample_rates` is converted for it.
- `turn_detection_modes`: what `session.start`'s `turn_detection` may name,
  the default first.
- `supports_image_input`: whether the session takes `image` frames.
- `idle_timeout_seconds`: how long the provider lets a session go without the
  user speaking or typing (Nova Sonic: 295), or null for no such limit.

From 4.7.0 it also carries `context_overflow_modes`: what `session.start`'s
`context_overflow` may name, the default first.

On an older library these are null, and `supports_image_input` is false.

## Connecting

Open `WS /v1/speech-to-speech` and send `session.start` within 10 seconds.
The socket closes with 4408 otherwise.

The key or user token goes in one of two places, never both:

- the upgrade request's `Authorization: Bearer <key>` header, for a server
  client; or
- `session.start`'s `authorization` field, `"Bearer <key>"`, for a browser,
  which cannot set headers on a WebSocket.

A key in the query string is never read: it would be written to every access
log between the client and the service. Grant keys open no socket.

A browser's `Origin` must be one of `HTTP_CORS_ORIGINS`. A socket from any
other origin is refused before the handshake completes (close 4403), since
browsers apply no CORS check to WebSockets. Clients that send no `Origin`,
such as servers, are not checked.

A user token needs the `speech_to_speech` capability. The `speech` capability
covers synthesis and transcription only.

## Client to server

Binary frames carry the microphone: 16-bit signed little-endian mono PCM at
`input_sample_rate_hertz`, about 32 ms per frame (1,024 bytes at 16 kHz). A
frame holds at most 128 KiB and a whole number of samples.

**Keep sending audio for the whole session, silence included.** Nova plays the
reply on a clock driven by the input audio. The assistant's final transcript,
and the detection of a barge-in, both depend on audio arriving while the
reply plays. A client that mutes by sending nothing stalls the conversation.

Text frames are JSON:

`session.start`, first and once:

| Field | Default | |
|---|---|---|
| `authorization` | | `"Bearer <key or user token>"` when the header is not set |
| `engine` | the profile's, else the deployment's | `nova-sonic`, or `openai-realtime` with ai-api-unified 4.7.0 |
| `model` | the profile's, else the deployment's | `speech_to_speech.model` in models.json |
| `system_prompt` | none | |
| `voice_id` | the model's default | one of the capabilities' `voices` |
| `input_sample_rate_hertz` | 16000 | one of `input_sample_rates` |
| `output_sample_rate_hertz` | 24000 | one of `output_sample_rates` |
| `turn_detection_sensitivity` | the model's | `high`, `medium` or `low` |
| `turn_detection` | the model's first mode | one of `turn_detection_modes`: `server` (voice activity), `semantic` (the model judges when the user is done), or `manual` (push to talk: the client ends each turn with `turn.end`) |
| `context_overflow` | the model's first mode | one of `context_overflow_modes`: `truncate` (drop the oldest turns) or `error` (end the session). Refused with 4400 before ai-api-unified 4.7.0 |
| `max_output_tokens` | the model's | |
| `temperature`, `top_p` | the model's | when `supports_sampling_parameters` |
| `history` | `[]` | `[{"role": "user" or "assistant", "text": ...}]` to continue from |
| `tools` | `[]` | `{"name", "description", "input_schema"}`, as `/v1/conversations/turn` takes them |
| `tool_choice` | the model's | a tool's name |
| `tags` | none | your own labels for the session's events, such as `{"customer_id": "c-42"}`; the rules of the native routes' `tags` apply (README, "Your own tags on a call's events"). Refused with 4400 `invalid_tags` before ai-api-unified 4.11.0 or when a tag breaks a rule |

`text`: `{"type": "text", "text": "..."}`, typed input mid-session.

`tool_result`: `{"type": "tool_result", "tool_call_id": "...", "result": {...}
or "...", "is_error": false}`, the answer to a `tool_call`. The service runs no
tools: the client does, and answers each call once. An id the model did not
send, or one already answered, ends the session with 4400.

`turn.end`: `{"type": "turn.end"}`, in `manual` turn detection only: the
user has finished speaking, and the model answers what it heard since the
last turn. Keep streaming audio afterwards as usual. In another mode it ends
the session with 4400 `turn_end_unsupported`.

`image`: `{"type": "image", "data": "<base64>", "mime_type": "image/jpeg"}`, a
picture for the model to see, when `supports_image_input`. The frame counts
against the text-frame size limit. A model that takes no images, data that is
not base64, or a type outside `image/*` ends the session with 4400.

`session.end`: `{"type": "session.end"}`. The service asks the model to
finish, forwards what it still sends (the final usage included), then sends
`session.ended` and closes with 1000.

## Server to client

Binary frames carry the model's voice: 16-bit signed little-endian mono PCM at
`output_sample_rate_hertz`.

Text frames are JSON:

| Frame | Fields | When |
|---|---|---|
| `session.started` | `session_id`, `model`, `engine`, `input_sample_rate_hertz`, `output_sample_rate_hertz`, `voice_id`, `max_session_seconds`, `turn_detection`, `context_overflow` | the session is open: start sending audio. `turn_detection` is null on a library before 4.6.0, `context_overflow` before 4.7.0 |
| `session.idle_warning` | `seconds_remaining` | the provider ends the session that soon unless the user speaks or types |
| `transcript` | `role`, `text`, `final` | text of what either side said |
| `user_speech_started` | | the user began talking |
| `user_speech_ended` | | the user stopped |
| `interrupted` | | the user talked over the reply: stop playing it now |
| `turn_end` | | all of the reply's audio has arrived |
| `tool_call` | `tool_call_id`, `name`, `input` | run the tool, answer with `tool_result` |
| `usage` | `input_speech_tokens`, `input_text_tokens`, `output_speech_tokens`, `output_text_tokens`, `input_image_tokens`, `cached_input_speech_tokens`, `cached_input_text_tokens`, `cached_input_image_tokens`, `transcription_audio_seconds`, `usd_cost` | running totals, after each provider report. The `cached_` counts are the parts of the input counts read from the provider's prompt cache. The fields after `output_text_tokens` are 0 before ai-api-unified 4.7.0 |
| `session.ended` | `reason`, `usage` | the session is closed; the socket closes next |
| `error` | `code`, `message` | why the session was refused or failed; `session.ended` (if a session opened) and the close follow |

Notes on the events:

- An assistant `transcript` arrives first with `final: false`, before its
  audio, as a preview. The `final: true` text is what was actually spoken,
  sent once its playback would have ended, and is cut short by a barge-in.
- `turn_end` means the audio has arrived, not that it has played. The client
  may still be playing it, and `interrupted` can follow `turn_end`: drop
  whatever audio is still queued when it does.
- `usd_cost` is a decimal string, or null when the model is not priced. Text
  tokens (system prompt, history, typed input, tool results, transcripts) are
  priced at `text_token_rates` when the capabilities give them.
- `session.ended`'s `reason` is one of:
  - `client`: the client sent `session.end` or disconnected.
  - `max_duration`: the session reached its length limit, whether the
    service ended it at `max_session_seconds` or the provider at its own cap.
  - `idle`: the provider ended it after too long without user input.
  - `provider_closed`: the provider ended the stream for another reason.
  - `error`: the session failed.

  The first four close with 1000.

## Close codes

| Code | Meaning | Typical `error.code` |
|---|---|---|
| 1000 | Normal close after `session.ended` | |
| 4400 | A bad frame or a session config the model cannot serve | `invalid_frame`, `session_start_required`, `duplicate_authorization`, `invalid_session_config`, `invalid_tags`, `invalid_audio`, `audio_frame_too_large`, `frame_too_large`, `session_already_started`, `unknown_tool_call`, `text_input_unsupported`, `turn_end_unsupported`, `image_input_unsupported`, `invalid_image`, `provider_rejected_request` |
| 4401 | No valid key or token | `unauthorized` |
| 4403 | The caller may not use this, or the model is denied | `forbidden`, `model_denied`, a refused `Origin` (no error frame) |
| 4408 | No `session.start` within 10 seconds | `start_timeout` |
| 4429 | The caller's rate limit, its session cap, or the provider's throttling | `rate_limited`, `too_many_sessions`, `provider_rate_limited` |
| 1011 | The provider or the service failed | `provider_error`, `provider_auth_failed`, `provider_not_configured`, `internal_error` |

Failures are classified as the HTTP endpoints classify them, so a code means
the same here as in an HTTP error body. Bedrock reports throttling and
refusals on the stream's first read, after `session.started`, so they arrive
as `error`, `session.ended` with reason `error`, and the close.

## Limits

- **Rate limit.** Opening a session counts as one request against the
  caller's `HTTP_RATE_LIMIT` budget. A socket that never authenticates
  (a start timeout or a bad first frame) counts against its address, as an
  unauthenticated HTTP request does.
- **Open sessions.** `HTTP_SPEECH_TO_SPEECH_MAX_SESSIONS` (default 20, `0`
  for no cap) is how many sessions one API key may hold open at once, its
  users' tokens included. With `HTTP_REDIS_URL` set the count is shared across
  instances. A slot whose session never released it expires 60 seconds after
  the session's limit.
- **Duration.** `HTTP_SPEECH_TO_SPEECH_MAX_SECONDS` (default 480, Nova
  Sonic's own limit) caps a session below its model's limit. At the cap the
  service asks the model to finish, forwards its last events, and ends with
  reason `max_duration`. If Nova reaches its own cap first, the reason is the
  same.
- **Idle.** Nova Sonic ends a session about 4 minutes 50 seconds after the
  user last spoke or sent text. Silence does not count as speech: streaming
  it keeps the playback clock running, but it does not keep the session open.
  The session ends with reason `idle` and close code 1000. Its usage up to
  then is reported and billed. When the capabilities give
  `idle_timeout_seconds`, a `session.idle_warning` frame comes 60 seconds
  before that end, once per quiet stretch: again only after the user has
  spoken or typed and gone quiet again.
- **Cloud Run.** The request timeout bounds a WebSocket too. It must exceed
  the session limit, or the platform cuts the socket before `session.ended`.
  The Makefile deploys with 900 seconds.

## Cost

Each session is one cost event (`operation: speech_to_speech_session`),
attributed like any call: to `<key label>:<X-Caller-Id>`, or to the user a
token names, with `X-Team-Id`, `X-Project-Id` and the model profile's tags.
Its tags include `speech_session_id`, which matches `session.started`. The
event is written when the session closes, however it closes, and its cost is
the final `usage`.

## What is never logged

Audio, transcripts, typed text, tool inputs and results, and the system
prompt. The service logs a session's id, key label, model, end reason,
duration and token counts.
