# src/ai_api_unified_http/schemas.py

"""
Request and response schemas for the v1 API.

These models are the published contract: the OpenAPI document is generated
from them, and the TypeScript client from that. Field names mirror the
ai-api-unified call signatures they map onto (see docs/technical-design.md).
"""

import re
from typing import Annotated, Any, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from .request_record import current_request_id

# Ceilings on caller-supplied collections and text.
#
# These are part of the API contract rather than deployment configuration, and
# deliberately so: they appear in the OpenAPI document, which is published and
# is what the TypeScript client is generated from. A limit that varied per
# deployment would make the spec, and therefore the generated client,
# deployment-specific. `HTTP_MAX_REQUEST_BYTES` is the tunable ceiling; these
# bound the shape.
MAX_PROMPT_CHARS: Final[int] = 200_000
MAX_SYSTEM_PROMPT_CHARS: Final[int] = 50_000
MAX_EMBEDDING_INPUTS: Final[int] = 256
MAX_CONVERSATION_MESSAGES: Final[int] = 500

# Batch submissions carry many prompts in one body, so this interacts with
# HTTP_MAX_REQUEST_BYTES: a batch near this count will exceed the 1 MiB default
# and be refused with 413 long before the count is reached. Raise that setting
# on a deployment that submits large batches.
MAX_BATCH_REQUESTS: Final[int] = 1_000

# Each image is generated, fetched, and written to the artifact store before
# the response returns, so this bounds how long one request can take as much as
# how much it can cost.
MAX_IMAGES_PER_REQUEST: Final[int] = 4

# Attachments on a completion. The library caps the decoded bytes itself, at 20
# MB per item and in total, so this bounds only how many the service will
# decode before handing them over.
MAX_ATTACHMENTS: Final[int] = 8

# Longest text one speech request will synthesize.
MAX_SPEECH_CHARS: Final[int] = 20_000

# Voice entries returned by the catalogue in one response. Google publishes over
# two thousand, so the whole list is a payload rather than a menu. The response
# reports the true total and where the next page starts, and `locale` narrows it.
MAX_VOICES_RETURNED: Final[int] = 200

AUTO_ENGINE_DESCRIPTION: Final[str] = (
    "On completions, structured output, and conversation turns, 'auto' lets "
    "the difficulty router pick the model: the router of the request's model "
    "profile, else the deployment's. `model` is then ignored. With no router "
    "configured, 'auto' runs on the configured default model. The response "
    "names the model that answered and the tier it was placed in."
)


# Typed loosely so the library's rules, not the schema, refuse a bad tag:
# every refusal is then one 400 invalid_tags naming the tag. The published
# schema still says what a tag may hold.
TagsObject = Annotated[
    dict[str, Any],
    WithJsonSchema(
        {
            "type": "object",
            "maxProperties": 20,
            "propertyNames": {"pattern": "^[a-z0-9_]{1,64}$"},
            "additionalProperties": {
                "anyOf": [
                    {"type": "string", "maxLength": 128},
                    {"type": "integer"},
                    {"type": "number"},
                    {"type": "boolean"},
                ]
            },
        }
    ),
]


class TaggedRequest(BaseModel):
    """The `tags` every request that calls a model accepts."""

    tags: TagsObject | None = Field(
        default=None,
        description=(
            "Your own data about this call, such as your customer, end-user "
            "or project ids, added to every log and cost event it emits as "
            "`tag_<name>` fields, so you can filter logs and split spend by "
            "it. Send opaque ids, never emails or names: values are logged as "
            "sent. At most 20 tags; names are 1 to 64 lowercase letters, "
            "digits or underscores; values are strings, numbers or booleans, "
            "at most 128 characters as text and not blank. Names the service "
            "sets itself are refused, so use your own (`customer_project`, "
            "not `project`): team, project, run_id, profile_id, "
            "credential_ref, tenant, purpose, a run grant's own tags, and "
            "the library's "
            "RESERVED_OBSERVABILITY_TAG_KEYS (caller_id, session_id, "
            "workflow_id, request_id, service, config_id, config_version, "
            "config_env, route_id, route_tier, route_method, router_role, "
            "candidate_index, model_pin, classifier_role, guardrail_check, "
            "guardrail_flags, speech_session_id). A refused "
            "tag is a 400 `invalid_tags` whose `tag` names it. Tags are never "
            "sent to the provider and are not part of the cache key."
        ),
        examples=[{"feature": "summaries", "ab_bucket": "b", "attempt": 2}],
    )
    purpose: str | None = Field(
        default=None,
        max_length=128,
        description=(
            "What this call is for, such as `summarize_ticket`: the "
            "library's per-call purpose hint. It is the top-level `purpose` "
            "field of the call's cost events, so spend can be split by it. "
            "A short fixed label, not free text: at most 128 characters, not "
            "blank. Only a service API key may set it; from a run grant key "
            "or a user token it is a 400 `invalid_tags` whose `tag` is "
            "`purpose`. Never sent to the provider."
        ),
        examples=["summarize_ticket"],
    )


CacheMode = Literal["on", "off", "bypass"]


class CachedRequest(BaseModel):
    """The `cache` option of a request the response cache can answer."""

    cache: CacheMode | None = Field(
        default=None,
        description=(
            "How this call uses the response cache, where the deployment "
            "has it on. `on` (the default) answers an identical request "
            "from the cache and stores a new answer. `off` neither reads "
            "nor writes: use it for a fresh answer every time. `bypass` "
            "skips the lookup and replaces the stored answer. Never sent to "
            "the provider. A stream is never cached, whatever this says."
        ),
    )


class RoutedRequest(BaseModel):
    """The choices a request may make for itself when the router answers it."""

    route: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "Send this call to a tier of the router by name, without "
            "classifying it, or to its `default` chain. Needs engine `auto` "
            "and a router; a tier it does not have is a 400."
        ),
    )
    pin: str | None = Field(
        default=None,
        max_length=300,
        description=(
            "Answer this call with one of the router's own models, as "
            "`engine:model`, without classifying it. It still falls back "
            "along the chain that holds the model. Needs engine `auto`. To "
            "use any other model, send `engine` and `model`. Not with "
            "`stream`."
        ),
    )


class TunedRequest(RoutedRequest):
    """The router's limits and the provider settings of one call."""

    route_floor: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "The lowest tier the router may pick for this call. Send the "
            "last turn's `route_tier` to keep a conversation from dropping "
            "to a lesser model on a short follow-up."
        ),
    )
    route_ceiling: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "The highest tier the router may pick for this call; a tier "
            "that fails does not move above it either."
        ),
    )
    provider_options: dict[str, Any] | None = Field(
        default=None,
        max_length=20,
        description=(
            "Settings sent to the provider as they are: `top_p`, `top_k`, "
            "`seed`, `stop`, `stop_sequences`, `frequency_penalty`, "
            "`presence_penalty`, `parallel_tool_calls`, `truncation` and "
            "`verbosity`. A provider refuses one it does not have, and a "
            "fallback model gets the same ones. Any other name is a 400."
        ),
    )


class EngineSelection(BaseModel):
    """Common provider-selection fields accepted by every model-invoking route."""

    engine: str = Field(
        description=(
            "Completions engine token, e.g. 'openai', 'claude', 'google-gemini'. "
            + AUTO_ENGINE_DESCRIPTION
        )
    )
    model: str | None = Field(
        default=None,
        description="Model name; omit to use the engine's default model.",
    )


class Attachment(BaseModel):
    """One non-text input attached to a prompt.

    The bytes come from one of two places and exactly one must be given.
    `data` carries them base64-encoded, which is what a JSON body allows.
    `artifact_id` names something already in the artifact store, so an image
    this service generated can be asked about without being downloaded and
    uploaded again.

    Which attachment types a model accepts is the library's decision, not this
    service's: it validates the MIME type against what the provider path
    supports and refuses the rest. Today that is images. A request carrying
    anything else comes back as a 400 quoting the library's own reason, and
    widening upstream widens this endpoint without a change here.
    """

    mime_type: str | None = Field(
        default=None,
        description=(
            "Content type of the attached bytes, required with `data`. Taken "
            "from the stored artifact when `artifact_id` is used instead."
        ),
    )
    data: str | None = Field(
        default=None,
        description="Base64-encoded bytes. Mutually exclusive with artifact_id.",
    )
    artifact_id: str | None = Field(
        default=None,
        description=(
            "An artifact previously returned by /v1/images or /v1/videos, read "
            "from the store instead of being re-uploaded. Only the caller who "
            "created it can attach it."
        ),
    )


class PromptCache(BaseModel):
    """A request to cache the stable start of a prompt.

    Marks the system prompt and any tool definitions as a prefix the provider
    may reuse on the next call. Caching changes cost and latency, never the
    answer, so an engine that has no such control ignores the request rather
    than refusing it:

    - `claude` sets a cache breakpoint on the system prompt. On conversation
      turns it also caches the growing history.
    - `openai` and `openai-responses` send `key` as the prompt cache key.
    - `google-gemini` caches repeated prefixes on its own and needs no hint.

    A hit needs the prefix to be byte-identical, so keep timestamps, request
    ids, and other per-call values out of the system prompt. Whether a call
    hit the cache shows in `usage.cached_input_tokens`, and the cost of
    writing it in the `cache_write_*` counts.
    """

    retention: Literal["default", "extended"] = Field(
        default="default",
        description=(
            "'default' is the provider's standard window (about five minutes "
            "on Anthropic). 'extended' asks for the longer one where the model "
            "offers it: one hour on Anthropic, 24 hours on OpenAI. Anthropic "
            "bills an extended write at twice the input rate against 1.25x "
            "for default, so it pays off only when calls sharing the prefix "
            "arrive more than about five minutes apart."
        ),
    )
    key: str | None = Field(
        default=None,
        max_length=256,
        description=(
            "Routing key grouping calls that share a prefix. Used by OpenAI; "
            "other engines ignore it."
        ),
    )


PROMPT_CACHE_DESCRIPTION: Final[str] = (
    "Ask the provider to cache the system prompt and tool definitions for "
    "reuse. Engines without a cache control ignore it."
)

FALLBACK_DESCRIPTION: Final[str] = (
    "Whether the request may be retried on the deployment's fallback chain "
    "(completions.fallbacks in models.json) when the requested model is "
    "overloaded, rate limited past its backoff, or out of quota. Set false "
    "when only the requested model will do. Has no effect on a deployment "
    "with no chain. A candidate that failed recently is resting, and a "
    "request during its rest starts on the next candidate without asking it. "
    "Ignored, and treated as false, on a call made with a run grant key or "
    "with a user token that has a models list: such a call stays on the "
    "model it was checked against."
)

RETRY_POLICY_DESCRIPTION: Final[str] = (
    "'none' sends one attempt per model instead of the provider's own retry "
    "schedule (the Anthropic and OpenAI SDKs retry a 429, a 5xx, or a "
    "timeout twice). Pair it with a short request_timeout_seconds on a "
    "deployment whose completions.fallback_on includes 'timeout', so a hung "
    "model fails over in seconds rather than after three full deadlines. "
    "Omit it for the deployment's completions.retry_policy."
)

REQUEST_TIMEOUT_DESCRIPTION: Final[str] = (
    "Timeout for each provider attempt, in seconds. Must be above 0. Retries "
    "and fallbacks each get their own, so the whole request can take longer. "
    "On the Bedrock engines it is the read timeout of the AWS connection. "
    "Omit it for the provider SDK's own timeout."
)

ThinkingLevel = Literal["off", "minimal", "low", "medium", "high", "max"]

TEMPERATURE_DESCRIPTION: Final[str] = (
    "Sampling temperature, 0 to 2. Each engine sends it through its own field "
    "and caps it at its maximum (1.0 on Bedrock). Models that take only their "
    "default drop it: Claude on the current Anthropic API, OpenAI reasoning "
    "models, and Claude on Bedrock while it thinks. The response's "
    "`temperature` records what was sent and why."
)
INCLUDE_THINKING_DESCRIPTION: Final[str] = (
    "Return the model's reasoning for the turn in `thinking_text`, summarized "
    "on some providers. Off by default: reasoning can repeat the system "
    "prompt, and no guardrail or redaction reads it. Newer Claude models, "
    "Gemini, and the OpenAI Responses API produce it only when asked; an "
    "OpenAI Responses summary needs a verified OpenAI organization."
)


class TemperatureResolution(BaseModel):
    """What a call asked for as temperature and what the engine sent."""

    requested: float
    applied: float | None = Field(
        default=None, description="The value sent; null when it was dropped."
    )
    reason: str | None = Field(
        default=None,
        description=(
            "Why they differ: model_rejects_temperature, thinking_on, "
            "clamped_to_provider_max, provider_option, "
            "api_version_rejects_temperature, or no_temperature_control."
        ),
    )


THINKING_DESCRIPTION: Final[str] = (
    "How much the model thinks before answering, as one provider-neutral "
    "level the library maps onto each provider's own control (Anthropic "
    "effort, OpenAI reasoning_effort, Gemini thinking_level or budget). "
    "Omit it for the deployment's level, completions.thinking in "
    "models.json, which is 'medium' unless changed: thinking is on by "
    "default, and it adds output tokens, latency, and cost. 'off' turns it "
    "off where the model allows. A model that cannot honor a level exactly "
    "applies the nearest one it supports."
)

SERVED_BY_FALLBACK_DESCRIPTION: Final[str] = (
    "True when the requested model failed and a fallback answered. `engine` "
    "and `model` then name the fallback, and `usd_cost` is priced at it."
)


# The library's AIBuiltinToolKind values; a test keeps them equal.
BuiltinToolKind = Literal[
    "web_search",
    "web_fetch",
    "code_execution",
    "file_search",
    "image_generation",
    "maps",
    "mcp",
    "tool_search",
    "advisor",
    "shell",
    "text_editor",
    "apply_patch",
    "memory",
]

# Longest domain filter the library takes (OpenAI's limit, the lowest).
MAX_BUILTIN_TOOL_DOMAINS: Final[int] = 100
# Most built-in tools one request may offer. Every kind once, plus room for
# several MCP servers, which repeat the kind.
MAX_BUILTIN_TOOLS: Final[int] = 16
# Most options one built-in tool entry may set.
MAX_BUILTIN_TOOL_OPTIONS: Final[int] = 16
# A configured MCP server's or file store's name.
BUILTIN_TOOL_RESOURCE_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"

BUILTIN_TOOLS_DESCRIPTION: Final[str] = (
    "Tools the provider has for the model, each a kind name or an object "
    "with options. `capabilities.builtin_tool_specs` from GET "
    "/v1/models?engine=<engine>&model=<model> lists the kinds this "
    "deployment allows on that model and the options each takes; a kind "
    "the deployment denies is a 403 (`builtin_tool_denied`), and one the "
    "model lacks or an option it does not list is a 400. Most kinds the "
    "provider runs during the call. Shell, text_editor, apply_patch and "
    "memory are run by the caller: the turn returns them as `tool_calls` "
    "with `builtin_tool` set, and the caller answers them as any tool call; "
    "a completion refuses them. MCP and file_search take only a server or "
    "store this deployment names. Uses are billed on top of tokens. What a "
    "tool reads reaches the model without passing the input guardrails, so "
    "a web page can carry instructions aimed at it. Refused (403) on a run "
    "grant's turns."
)


class BuiltinTool(BaseModel):
    """A built-in tool with options; a bare kind name is the tool without them."""

    model_config = ConfigDict(extra="forbid")

    kind: BuiltinToolKind
    max_uses: int | None = Field(
        default=None,
        ge=1,
        description="Most times the model may use the tool in this call.",
    )
    allowed_domains: list[str] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_BUILTIN_TOOL_DOMAINS,
        description=(
            "Only these domains are searched or fetched. Bare domains such "
            "as 'example.com', no scheme. Set this or blocked_domains, not "
            "both. Never empty: an empty allow list would mean no filter."
        ),
    )
    blocked_domains: list[str] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_BUILTIN_TOOL_DOMAINS,
        description="These domains are never searched or fetched.",
    )
    options: dict[str, Any] | None = Field(
        default=None,
        max_length=MAX_BUILTIN_TOOL_OPTIONS,
        description=(
            "The tool's other options, by the names its spec lists in "
            "`capabilities.builtin_tool_specs` (`search_context_size`, "
            "`size`, `allowed_tools`, ...). A name the spec does not list is "
            "a 400."
        ),
    )
    server: str | None = Field(
        default=None,
        pattern=BUILTIN_TOOL_RESOURCE_PATTERN,
        description=(
            "On mcp, and required there: the MCP server, by the name this "
            "deployment gives it (`capabilities.mcp_servers`). The service "
            "supplies its address and credentials."
        ),
    )
    store: str | None = Field(
        default=None,
        pattern=BUILTIN_TOOL_RESOURCE_PATTERN,
        description=(
            "On file_search, and required there: the file store, by the "
            "name this deployment gives it (`capabilities.file_search_stores`)."
        ),
    )


class WebSource(BaseModel):
    """A web page a built-in tool gave the model for its answer."""

    url: str = Field(
        description=(
            "The page's address. Gemini gives a Google redirect address that "
            "leads to the page."
        )
    )
    title: str | None = Field(
        default=None,
        description="The page's title, or its domain; null when the provider gives neither.",
    )


class BuiltinToolFile(BaseModel):
    """A file a provider-run tool produced: a generated image, a chart."""

    mime_type: str | None = Field(
        default=None, description="The file's type, when the provider says."
    )
    data: str | None = Field(
        default=None,
        description="The file's bytes, base64. Null when only `file_id` is given.",
    )
    file_id: str | None = Field(
        default=None,
        description=(
            "The provider's id for a file it keeps instead of returning, such "
            "as one code wrote in its sandbox. This service does not download "
            "it; with `data` null, the file is not available through it."
        ),
    )
    container_id: str | None = Field(
        default=None, description="The provider sandbox that holds `file_id`."
    )
    name: str | None = Field(default=None, description="The file's name, when given.")


class BuiltinToolCall(BaseModel):
    """One use of a provider-run built-in tool during the call."""

    id: str | None = Field(default=None, description="The provider's id for the use.")
    kind: str = Field(description="The tool's kind, e.g. 'code_execution'.")
    ok: bool = Field(default=True, description="False when the use failed.")
    input: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "What the model asked the tool for: a query, code, a URL. Field "
            "names are the provider's."
        ),
    )
    output: str | None = Field(
        default=None, description="Text the tool returned, when it returns text."
    )
    files: list[BuiltinToolFile] = Field(
        default_factory=list, description="Files the tool produced."
    )


class BuiltinToolOutcome(BaseModel):
    """What a call's built-in tools did and cost."""

    builtin_tool_uses: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "How many times each provider-run built-in tool ran, by kind, "
            'e.g. {"web_search": 2}. A kind offered and not used is absent.'
        ),
    )
    sources: list[WebSource] = Field(
        default_factory=list,
        description="The web pages the answer cites, each once, in the order first cited.",
    )
    builtin_tool_calls: list[BuiltinToolCall] = Field(
        default_factory=list,
        description="Each use of a provider-run built-in tool, in order.",
    )
    builtin_tool_usd: str | None = Field(
        default=None,
        description=(
            "The fee for the answer's built-in tool uses in USD, as a decimal "
            "string, already included in `usd_cost`. Null when no tool ran, "
            "or when a tool that ran has no per-use price on record (a code "
            "sandbox billed by time, an image billed by size, Amazon Nova's "
            "search), which makes `usd_cost` null too."
        ),
    )


class CompletionRequest(EngineSelection, TaggedRequest, CachedRequest, RoutedRequest):
    prompt: str = Field(max_length=MAX_PROMPT_CHARS)
    attachments: list[Attachment] | None = Field(
        default=None,
        max_length=MAX_ATTACHMENTS,
        description=(
            "Non-text inputs to send with the prompt. Works on the streaming "
            "path as well as the buffered one. Base64 inflates by a third, so "
            "an attachment sent as `data` counts against "
            "HTTP_MAX_REQUEST_BYTES (1 MiB by default) and will be refused "
            "with 413 well before the library's own 20 MB cap; an "
            "`artifact_id` carries no body weight at all."
        ),
    )
    system_prompt: str | None = Field(default=None, max_length=MAX_SYSTEM_PROMPT_CHARS)
    max_response_tokens: int | None = None
    request_timeout_seconds: float | None = Field(
        default=None, gt=0, description=REQUEST_TIMEOUT_DESCRIPTION
    )
    prompt_cache: PromptCache | None = Field(
        default=None, description=PROMPT_CACHE_DESCRIPTION
    )
    thinking: ThinkingLevel | None = Field(
        default=None, description=THINKING_DESCRIPTION
    )
    fallback: bool = Field(default=True, description=FALLBACK_DESCRIPTION)
    builtin_tools: list[BuiltinToolKind | BuiltinTool] | None = Field(
        default=None,
        max_length=MAX_BUILTIN_TOOLS,
        description=BUILTIN_TOOLS_DESCRIPTION,
    )
    stream: bool = Field(
        default=False,
        description="When true the response is text/event-stream (SSE). With "
        "PII redaction on input only, the prompt is redacted before the stream "
        "opens. While redaction covers output, a stream is refused with 400.",
    )


class StructuredRequest(EngineSelection, TaggedRequest, CachedRequest, TunedRequest):
    prompt: str | None = Field(default=None, max_length=MAX_PROMPT_CHARS)
    messages: list[dict[str, Any]] | None = Field(
        default=None, max_length=MAX_CONVERSATION_MESSAGES
    )
    system_prompt: str | None = Field(default=None, max_length=MAX_SYSTEM_PROMPT_CHARS)
    response_schema: dict[str, Any] = Field(
        description=(
            "JSON schema the completion must validate against. Claude refuses "
            "some limits, such as minItems above 1 and maxItems; from "
            "ai-api-unified 4.11.1 they are moved into the field's description "
            "as guidance, and the answer is not checked against them. Check "
            "counts and ranges yourself when the engine is Claude."
        )
    )
    temperature: float | None = Field(
        default=None, ge=0, le=2, description=TEMPERATURE_DESCRIPTION
    )
    max_response_tokens: int | None = None
    request_timeout_seconds: float | None = Field(
        default=None, gt=0, description=REQUEST_TIMEOUT_DESCRIPTION
    )
    prompt_cache: PromptCache | None = Field(
        default=None, description=PROMPT_CACHE_DESCRIPTION
    )
    thinking: ThinkingLevel | None = Field(
        default=None, description=THINKING_DESCRIPTION
    )
    fallback: bool = Field(default=True, description=FALLBACK_DESCRIPTION)
    retry_policy: Literal["default", "none"] | None = Field(
        default=None, description=RETRY_POLICY_DESCRIPTION
    )
    builtin_tools: list[BuiltinToolKind | BuiltinTool] | None = Field(
        default=None,
        description=(
            "Not taken here, and a request that sets it is a 400: the library "
            "runs no built-in tool on a structured call. Search with "
            "/v1/completions or /v1/conversations/turn, then pass the answer "
            "here. Accepted as a field so it is refused, not silently ignored."
        ),
    )


CACHE_HIT_DESCRIPTION: Final[str] = (
    "True when the response cache answered and no provider was called; "
    '`usd_cost` is then "0" and `usd_saved` is what the original call cost.'
)
USD_SAVED_DESCRIPTION: Final[str] = (
    "On a cache hit, the original call's cost in USD as a decimal string; "
    "null otherwise, or when that call was unpriced."
)
GUARDRAIL_FLAGS_DESCRIPTION: Final[str] = (
    "Names of the deployment's guardrail checks that fired with action "
    "'flag' on this call, on the request or the answer. The call went "
    "through; a check set to block answers 422 guardrail_blocked instead. "
    "Empty when no check fired or guardrails are off."
)
USD_COST_DESCRIPTION: Final[str] = (
    "Cost of this call in USD, priced from the usage above plus any built-in "
    "tool fee, or null when the model carries no token rates in the registry "
    "or a built-in tool it used has no price on record. A string for the same "
    "reason the rates are strings: these are decimal money values, and binary "
    "floating point cannot hold them exactly. Null is not zero — null means "
    "the price is unknown, and a call that genuinely cost nothing reports a "
    "numeric zero."
)


class TokenUsage(BaseModel):
    """Token counts for one call, as the provider reported them.

    Every field is optional because not every provider reports every count,
    and the library passes through what it was given rather than inventing
    zeros that would read as measured values.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = Field(
        default=None,
        description="Input tokens served from cache, billed at the cached rate.",
    )
    cache_write_5m_tokens: int | None = Field(
        default=None,
        description="Tokens written to a five-minute cache, billed above the input rate.",
    )
    cache_write_1h_tokens: int | None = Field(
        default=None,
        description="Tokens written to a one-hour cache, billed further above it.",
    )
    cache_write_30m_tokens: int | None = Field(
        default=None,
        description=(
            "OpenAI: tokens written to a 30-minute prompt cache, billed above "
            "the input rate. Already counted in input_tokens."
        ),
    )
    cache_write_12h_tokens: int | None = Field(
        default=None,
        description=(
            "OpenAI: tokens written to a 12-hour prompt cache, billed further "
            "above it. Already counted in input_tokens."
        ),
    )
    reasoning_tokens: int | None = Field(
        default=None,
        description=(
            "Tokens the model spent thinking, when the provider reports them "
            "apart. Already counted in output_tokens."
        ),
    )
    audio_input_tokens: int | None = Field(
        default=None,
        description=(
            "The audio share of input_tokens, when the provider reports it "
            "apart (Gemini). Some models bill it at its own rate."
        ),
    )
    cached_audio_input_tokens: int | None = Field(
        default=None,
        description="The audio share of cached_input_tokens, reported the same way.",
    )
    total_tokens: int | None = None


class RequestCall(BaseModel):
    """One provider call a request made, as its cost event lists it.

    A request can make several: an attempt that failed, each fallback, the
    router's classifier. The fields are the ones in the `calls` list of the
    request's `ai_api_request_cost` event, plus what that list leaves out of
    the library's record of the call: `provider`, `operation`, `elapsed_ms`,
    `route_method`, `cached_input_tokens` and `billed`. A field the library
    adds to the event's list is served here too.
    """

    model_config = ConfigDict(extra="allow")

    call_id: str = Field(
        description="The id of the call's own `ai_api_call_cost` event."
    )
    role: str = Field(
        description="`classifier` for the router's classifier call, else `attempt`."
    )
    provider: str | None = Field(
        default=None, description="The vendor: openai, anthropic, google, ..."
    )
    provider_engine: str = Field(description="The engine the call was made on.")
    model: str | None = Field(default=None, description="The model asked for.")
    provider_reported_model: str | None = Field(
        default=None,
        description=(
            "The exact model the provider named in its answer. Null when it "
            "named none or the call failed; never a copy of `model`."
        ),
    )
    provider_response_id: str | None = Field(
        default=None,
        description=(
            "The provider's own id for the answer. Null when it gave none or "
            "the call failed."
        ),
    )
    operation: str | None = Field(
        default=None,
        description="The library call that made this provider call.",
    )
    elapsed_ms: float | None = Field(
        default=None, description="How long the provider call took."
    )
    route_tier: str | None = None
    route_method: str | None = Field(
        default=None,
        description="How the router chose the call's tier, on a routed call.",
    )
    outcome: str = Field(description="`ok` or `error`.")
    error_type: str | None = Field(
        default=None,
        description="The exception's class name when the call failed. Never its message.",
    )
    fallback_reason: str | None = None
    input_tokens: int | None = None
    cached_input_tokens: int | None = Field(
        default=None,
        description="Input tokens the provider read from its prompt cache.",
    )
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    usd_cost: str | None = Field(
        default=None,
        description=(
            "The call's cost in USD as a decimal string. Null when the "
            "provider charged nothing (`billed` is false), the model is "
            "unpriced, or no usage was reported (`billed` is true)."
        ),
    )
    billed: bool | None = Field(
        default=None,
        description=(
            "Whether the provider charged for the call. True with a null "
            "`usd_cost` is a charge of unknown size, not a free call."
        ),
    )
    estimated: bool | None = Field(
        default=None,
        description=(
            "Whether the library estimated the call's tokens, and so its cost, "
            "because the provider did not report them in full."
        ),
    )
    unpriced_requests: int | None = Field(
        default=None,
        description=(
            "On a call made of several requests (a batch, or long audio that "
            "failed partway), how many billed ones `usd_cost` leaves out. "
            "Null when it leaves out none."
        ),
    )
    batch_id: str | None = Field(
        default=None,
        description=(
            "On a fetch of a batch's results, the batch's id, as the submit "
            "call returned it. Every fetch lists the batch's full cost, so "
            "count one call per `batch_id`."
        ),
    )
    pricing_source: str | None = None
    pricing_effective_date: str | None = None
    served: bool = Field(
        default=False,
        description="True for the call whose answer the request returned.",
    )


REQUEST_ID_DESCRIPTION: Final[str] = (
    "The request's id, also in the `X-Request-Id` response header. It is "
    "`request_id` in the request's `ai_api_request_cost` event in the cost "
    "file and `tag_request_id` on each call's `ai_api_call_cost` event, so "
    "keep it beside what the call was for. A caller with a service API key "
    "chooses it by sending `X-Request-Id`; otherwise the service makes one."
)


class RequestRecord(BaseModel):
    """The request's record: its id, which model answered, and its calls.

    The library writes this record to the cost file as one
    `ai_api_request_cost` event. It holds no prompt text, no answer text and
    no exception message.
    """

    request_id: str | None = Field(default=None, description=REQUEST_ID_DESCRIPTION)
    provider: str | None = Field(
        default=None,
        description="The vendor whose model answered: openai, anthropic, google, ...",
    )
    provider_reported_model: str | None = Field(
        default=None,
        description=(
            "The exact model the provider named in the answer, such as the "
            "dated version behind an alias. `model` is the one asked for. "
            "Null when the provider named none: Bedrock, and every image, "
            "video, voice and classification call. Never a copy of `model`, "
            "so null means unknown."
        ),
    )
    provider_response_id: str | None = Field(
        default=None,
        description=(
            "The provider's own id for the answer; on Bedrock, the AWS "
            "request id. Null when the provider gave none."
        ),
    )
    usd_classifier: str | None = Field(
        default=None,
        description=(
            "What the router's classifier calls cost in USD, as a decimal "
            "string; part of `usd_total`. Null without a record or when a "
            "call was unpriced."
        ),
    )
    usd_wasted: str | None = Field(
        default=None,
        description=(
            "What was billed for answers the request did not return, such as "
            "an attempt before a fallback, in USD as a decimal string; part "
            "of `usd_total`. Null without a record or when a call was "
            "unpriced."
        ),
    )
    calls: list[RequestCall] = Field(
        default_factory=list,
        description=(
            "Every provider call the request made, in order. Empty on a "
            "cache hit, which made none."
        ),
    )
    request_operation: str | None = Field(
        default=None,
        description=(
            "The record's `operation`: the library call that was made, such "
            "as `asend_conversation`. Null without a record."
        ),
    )
    request_started_at_utc: str | None = Field(
        default=None,
        description="When the library opened the request, ISO 8601 UTC.",
    )
    request_elapsed_ms: float | None = Field(
        default=None,
        description=(
            "How long the request was open in the library, in milliseconds: "
            "every attempt, fallback and classifier call included."
        ),
    )
    billed_calls: int | None = Field(
        default=None,
        description=(
            "How many of `calls` the provider charged for, whether or not "
            "the library could price them."
        ),
    )
    failed_calls: int | None = Field(
        default=None, description="How many of `calls` ended in an error."
    )
    unpriced_calls: int | None = Field(
        default=None,
        description=(
            "How many billed calls have an amount the library could not "
            "price: the model has no price on record, or the provider "
            "reported no usage. Above zero, the request's totals are null: "
            "the cost is unknown, not zero."
        ),
    )
    estimated_calls: int | None = Field(
        default=None,
        description=(
            "How many calls were priced from estimated tokens, as a stream "
            "closed before the provider reported its usage is."
        ),
    )
    config_id: str | None = Field(
        default=None,
        description=(
            "A hash of the configuration that built the client which "
            "answered: its engine, model, fallback chain and router. Two "
            "answers with one `config_id` were served under the same setup."
        ),
    )
    config_version: str | None = Field(
        default=None,
        description="The `config_version` label of the deployment's models document.",
    )


class MediaOutcome(RequestRecord):
    """The record and cost of an answer that carries no token usage.

    The amounts are the library's own, from the request's record. The
    service prices nothing here.
    """

    usd_cost: str | None = Field(
        default=None,
        description=(
            'What the answering call cost in USD, as a decimal string. "0" '
            "for an answer served from the response cache. Null when the "
            "model is unpriced or the provider reported nothing to price."
        ),
    )
    usd_total: str | None = Field(
        default=None,
        description=(
            "Everything the request spent in USD, as a decimal string: "
            "`usd_cost` plus any attempt that was billed and not used. Null "
            "when any call was unpriced."
        ),
    )


class ThinkingResolution(BaseModel):
    """The thinking level a call asked for and the one the engine applied."""

    requested: str = Field(
        description="The level from the request, or the deployment's when it set none."
    )
    applied: str | None = Field(
        default=None,
        description="The level sent; null when the model has no thinking control.",
    )
    exact: bool = Field(description="True when `applied` is `requested`.")
    reason: str | None = Field(
        default=None,
        description=(
            "Why they differ: unsupported_level, no_thinking_control, or an "
            "engine's own reason such as forced_tool_choice."
        ),
    )


class CallOutcome(RequestRecord):
    """How a model call was routed and run, and everything it cost."""

    route_tier: str | None = Field(
        default=None,
        description=(
            "The difficulty tier the router placed the request in, such as "
            "'easy', 'medium', or 'hard'. Null when the request was not "
            "routed: it named its engine, or no router is configured."
        ),
    )
    route_method: str | None = Field(
        default=None,
        description=(
            "How the tier was chosen: 'classifier'; 'low_confidence' or "
            "'default' when the classifier was unsure or unavailable; "
            "'floor' or 'ceiling' when a limit moved the pick; 'pinned' or "
            "'override' when the request fixed the tier. Null when the "
            "request was not routed."
        ),
    )
    route_confidence: float | None = Field(
        default=None,
        description=(
            "The router classifier's confidence in the tier it picked, from "
            "0 to 1. Null when the request was not routed, the classifier "
            "did not run, or it reported none."
        ),
    )
    model_pin: str | None = Field(
        default=None,
        description="The `engine:model` the call was pinned to; null when it was not.",
    )
    thinking: str | None = Field(
        default=None,
        description=(
            "The thinking level the model ran with, after the nearest-level "
            "rule. Null when the model has no thinking control."
        ),
    )
    thinking_resolution: ThinkingResolution | None = Field(
        default=None,
        description=(
            "The level asked for beside the one applied, and why they "
            "differ. Null on a stream of `/v1/completions`, whose record "
            "does not carry it."
        ),
    )
    usd_total: str | None = Field(
        default=None,
        description=(
            "Everything this request cost in USD, as a decimal string: the "
            "answering call, the router's classifier call, and any attempts "
            "that failed before it. `usd_cost` is the answering call alone. "
            "Null when any call in the request was unpriced."
        ),
    )


class CompletionResponse(CallOutcome, BuiltinToolOutcome):
    """Buffered completion result.

    Sent with the library's `asend_prompt_with_result`, whose envelope says
    which engine and model answered and what the call used, so this response
    carries usage and cost like `/v1/structured` and `/v1/conversations/turn`.
    There is no finish reason: the text call does not report one.
    """

    text: str = Field(description="Generated completion text.")
    engine: str = Field(description="Engine that served the request.")
    model: str | None = Field(
        default=None,
        description=("Model that served the request, or null for the engine default."),
    )
    served_by_fallback: bool = Field(
        default=False, description=SERVED_BY_FALLBACK_DESCRIPTION
    )
    usage: TokenUsage = Field(
        default_factory=TokenUsage,
        description="Token counts of the call that answered.",
    )
    usd_cost: str | None = Field(default=None, description=USD_COST_DESCRIPTION)
    cache_hit: bool = Field(default=False, description=CACHE_HIT_DESCRIPTION)
    usd_saved: str | None = Field(default=None, description=USD_SAVED_DESCRIPTION)
    guardrail_flags: list[str] = Field(
        default_factory=list, description=GUARDRAIL_FLAGS_DESCRIPTION
    )


class StructuredResponse(CallOutcome):
    """Schema-validated structured output.

    `data` is null whenever `finish_reason` is not `complete`: the model was
    cut off by the token budget or refused. Read `finish_reason` before `data`,
    or a truncated response is indistinguishable from an empty result.
    """

    data: dict[str, Any] | None = Field(
        default=None,
        description="Parsed object, or null when finish_reason is not 'complete'.",
    )
    temperature: TemperatureResolution | None = Field(
        default=None,
        description="What the request's temperature became; null when it set none.",
    )
    finish_reason: str = Field(
        description="One of: complete, length, tool_use, refusal."
    )
    usage: TokenUsage
    usd_cost: str | None = Field(default=None, description=USD_COST_DESCRIPTION)
    cache_hit: bool = Field(default=False, description=CACHE_HIT_DESCRIPTION)
    usd_saved: str | None = Field(default=None, description=USD_SAVED_DESCRIPTION)
    guardrail_flags: list[str] = Field(
        default_factory=list, description=GUARDRAIL_FLAGS_DESCRIPTION
    )
    raw_text: str = Field(
        description="Model output before parsing, for diagnosing a null data field."
    )
    engine: str
    model: str | None = None
    served_by_fallback: bool = Field(
        default=False, description=SERVED_BY_FALLBACK_DESCRIPTION
    )


class ToolCall(BaseModel):
    """A tool the model wants invoked.

    The service never executes these. The caller runs the tool and sends the
    result back on the next turn, which is what keeps the service stateless
    and keeps tool execution inside the caller's own trust boundary.
    """

    id: str = Field(description="Echo this back when returning the tool result.")
    name: str
    input: dict[str, Any]
    builtin_tool: str | None = Field(
        default=None,
        description=(
            "Set when the call is for a built-in tool the caller runs "
            "(shell, text_editor, apply_patch, memory), to that kind; the "
            "caller runs it and answers it as any tool call. Also 'mcp' when "
            "an MCP server asks the caller to approve a call. Null for the "
            "caller's own tools."
        ),
    )


RUN_ID_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
# Kept equal to profiles.PROFILE_ID_PATTERN; a test compares them.
PROFILE_ID_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
USD_AMOUNT_PATTERN: Final[str] = r"^[0-9]{1,6}(\.[0-9]{1,12})?$"
TAG_NAME_PATTERN: Final[str] = r"^[a-z][a-z0-9_]{0,31}$"
MAX_GRANT_TAGS: Final[int] = 16
MAX_GRANT_TTL_SECONDS: Final[int] = 24 * 60 * 60


class RunGrantSpend(BaseModel):
    """A run's spend against its grant, as of the response it rides on."""

    run_id: str
    spent_usd: str = Field(description="Spend so far, as an exact decimal string.")
    spend_limit_usd: str
    expires_at: str = Field(description="ISO 8601, UTC.")


class RunGrantRequest(BaseModel):
    """Ask for a run grant. The response carries the grant key for the sandbox."""

    run_id: str = Field(
        pattern=RUN_ID_PATTERN,
        description=(
            "The run this grant is for, chosen by the caller. Asking again for a "
            "live run_id with the same terms returns a new key for the same grant."
        ),
    )
    engine: str = Field(description="Completions engine every turn runs on.")
    model: str | None = Field(
        default=None,
        description="Model every turn runs on; omit for the engine's default.",
    )
    spend_limit_usd: str = Field(
        pattern=USD_AMOUNT_PATTERN,
        description=(
            "Turns are refused once the run has spent this much, as a decimal "
            "string, e.g. '0.50'."
        ),
    )
    ttl_seconds: int = Field(
        default=3600,
        ge=1,
        le=MAX_GRANT_TTL_SECONDS,
        description="Lifetime of the grant and its keys.",
    )
    caller_id: str | None = Field(
        default=None,
        description="Stamped on the run's cost events, in place of X-Caller-Id.",
    )
    session_id: str | None = Field(
        default=None,
        description="Stamped on the run's cost events, in place of X-Session-Id.",
    )
    workflow_id: str | None = Field(
        default=None,
        description="Stamped on the run's cost events, in place of X-Workflow-Id.",
    )
    tags: dict[str, str] = Field(
        default_factory=dict,
        max_length=MAX_GRANT_TAGS,
        description="Extra tags on the run's cost events, emitted as tag_<name>.",
    )
    profile_id: str | None = Field(
        default=None,
        pattern=PROFILE_ID_PATTERN,
        description=(
            "A model profile registered with PUT /v1/model-profiles/{profile_id}. "
            "Every turn of the run is then served with that profile's provider "
            "keys and fallback chain, in the version current when the grant is "
            "issued. Omit to run on the service's own keys."
        ),
    )

    @field_validator("tags")
    @classmethod
    def _tag_names(cls, value: dict[str, str]) -> dict[str, str]:
        for name in value:
            if not re.match(TAG_NAME_PATTERN, name):
                raise ValueError(f"tag name {name!r} must match {TAG_NAME_PATTERN}")
        return value


class RunGrantResponse(BaseModel):
    """A run grant. `grant_key` is present only on the response that issued it."""

    run_id: str
    grant_key: str | None = Field(
        default=None,
        description=(
            "Present once, on the response that issued it. Give it to the run as "
            "its bearer key. The service keeps only a hash and cannot show it again."
        ),
    )
    created: bool = Field(
        default=False,
        description="True when this call created the grant, false when it added a key.",
    )
    engine: str
    model: str
    spend_limit_usd: str
    spent_usd: str
    expires_at: str = Field(description="ISO 8601, UTC.")
    profile_id: str | None = Field(
        default=None, description="The model profile the run is served under, if any."
    )
    profile_hash: str | None = Field(
        default=None,
        description=(
            "The content hash of the profile version the grant was issued with. "
            "A profile edited later does not change this run."
        ),
    )


class ModelProfileResponse(BaseModel):
    """A registered model profile."""

    profile_id: str
    content_hash: str = Field(
        description=(
            "SHA-256 of the stored document. Registering the same document "
            "again returns the same hash and changes nothing."
        )
    )
    created: bool = Field(
        default=False, description="True when this call created the profile."
    )
    changed: bool = Field(
        default=False,
        description="True when this call stored a document that differs from the last.",
    )
    updated_at: str = Field(description="ISO 8601, UTC, of the last change.")
    credential_refs: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Provider to the credential_ref the profile names for it. "
            "References only; the service never returns a key."
        ),
    )
    document: dict[str, Any] | None = Field(
        default=None,
        description="The stored document. Present on GET; omitted on PUT.",
    )


class ModelProfileDeleteResponse(BaseModel):
    profile_id: str
    deleted: bool = Field(
        description="True when a profile was removed, false when there was none."
    )


class RunGrantRevokeResponse(BaseModel):
    run_id: str
    revoked: bool = Field(
        description="True when a live grant was ended, false when there was none."
    )
    spent_usd: str = Field(description="What the run spent, at revocation.")


UserTokenCapability = Literal[
    "completions",
    "embeddings",
    "classification",
    "images",
    "videos",
    "speech",
    "speech_to_speech",
]


class UserTokenRequest(BaseModel):
    """Mint a short-lived token for one end user, to hand to a browser."""

    user_id: str = Field(
        min_length=1,
        max_length=128,
        description=(
            "The application's opaque id for the user. Every call made with "
            "the token is attributed to it, whatever X-Caller-Id says."
        ),
    )
    capabilities: list[UserTokenCapability] = Field(
        default_factory=lambda: ["completions"],
        min_length=1,
        description=(
            "What the token opens. 'completions' covers completions, "
            "structured output, conversation turns, token counts, and "
            "OpenAI-compatible chat; 'embeddings' both embeddings routes; "
            "'classification' the three classify routes and their "
            "capabilities route; "
            "'images', 'videos', and 'speech' their routes and the artifacts "
            "they produce; 'speech_to_speech' the live speech-to-speech "
            "socket and its capabilities route."
        ),
    )
    models: list[str] | None = Field(
        default=None,
        max_length=64,
        description=(
            "The completions, embeddings and classification models the token "
            "may call: "
            "'<engine>' for any of an engine's models, '<engine>:<model>' for "
            "one, 'auto' for difficulty routing. A speech or voices request "
            "that names its engine is checked too. Null allows any."
        ),
    )
    profile_id: str | None = Field(
        default=None,
        description=(
            "A model profile of the issuing key that the token's calls run "
            "under. X-Model-Profile cannot be sent with the token."
        ),
    )
    ttl_seconds: int = Field(
        default=900,
        ge=1,
        le=3600,
        description="How long the token lives: 15 minutes by default, at most an hour.",
    )


class UserTokenResponse(BaseModel):
    token: str = Field(
        description=(
            "Send as `Authorization: Bearer <token>`. Opaque; do not parse it."
        )
    )
    user_id: str
    capabilities: list[str]
    models: list[str] | None = None
    profile_id: str | None = None
    expires_at: str = Field(description="ISO 8601 UTC time the token stops working.")


class UserTokenRevokeRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)


class UserTokenRevokeResponse(BaseModel):
    user_id: str
    revoked_at: str = Field(
        description=(
            "ISO 8601 UTC time. Every token for the user issued at or before "
            "it is refused."
        )
    )


class ConversationTurnResponse(CallOutcome, BuiltinToolOutcome):
    """One assistant turn.

    `conversation_token` is opaque. Store it and echo it back on the next turn
    without inspecting it: it carries provider-specific content whose shape
    changes with the engine and the library version, and parsing it would turn
    a provider's internal representation into this service's contract.
    """

    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str = Field(
        description=(
            "One of: complete, length, tool_use, refusal, paused. 'paused' "
            "(Claude with built-in tools): the provider paused a long tool "
            "run. Send the conversation again with this turn's "
            "conversation_token as the last message and no new user message "
            "to continue it."
        )
    )
    thinking_text: str | None = Field(
        default=None,
        description=(
            "The model's reasoning for the turn, when the request set "
            "include_thinking and the provider returned some; else null."
        ),
    )
    temperature: TemperatureResolution | None = Field(
        default=None,
        description="What the request's temperature became; null when it set none.",
    )
    usage: TokenUsage
    usd_cost: str | None = Field(default=None, description=USD_COST_DESCRIPTION)
    cache_hit: bool = Field(default=False, description=CACHE_HIT_DESCRIPTION)
    usd_saved: str | None = Field(default=None, description=USD_SAVED_DESCRIPTION)
    guardrail_flags: list[str] = Field(
        default_factory=list, description=GUARDRAIL_FLAGS_DESCRIPTION
    )
    guardrail_flagged_tool_calls: list[str] = Field(
        default_factory=list,
        description=(
            "Ids of the tool calls whose results a flagging prompt_injection "
            "check fired on this turn. Each new tool result (one after the "
            "model's last turn) is checked on its own, as data that should "
            "carry no instructions for the assistant."
        ),
    )
    conversation_token: str | None = Field(
        default=None,
        description=(
            "Opaque. Echo back verbatim as previous_turn_token on the next "
            "turn. Never parse it; the encoding is an implementation detail "
            "that changes between service versions."
        ),
    )
    engine: str
    model: str | None = None
    served_by_fallback: bool = Field(
        default=False, description=SERVED_BY_FALLBACK_DESCRIPTION
    )
    run_grant: RunGrantSpend | None = Field(
        default=None,
        description=(
            "Present when the request used a grant key: the run's spend so far, "
            "this turn included, and its limit."
        ),
    )


class ToolSchema(BaseModel):
    """Mirror of ai_api_unified.AITool — a schema, never executable code."""

    name: str
    description: str
    input_schema: dict[str, Any]
    strict: bool = False
    defer_loading: bool = Field(
        default=False,
        description=(
            "Keep the tool out of the model's context until the `tool_search` "
            "built-in tool loads it, so a long tool list costs few input "
            "tokens until a tool is needed. Send `tool_search` in "
            "`builtin_tools` with it. An engine with no tool search sends the "
            "tool as usual."
        ),
    )


class ConversationTurnRequest(
    EngineSelection, TaggedRequest, CachedRequest, TunedRequest
):
    engine: str | None = Field(
        default=None,
        description=(
            "Completions engine token, e.g. 'openai', 'claude', 'google-gemini'. "
            "Required with an API key. With a grant key, the run grant names the "
            "engine and model, and these two fields are ignored. "
            + AUTO_ENGINE_DESCRIPTION
        ),
    )
    system_prompt: str = Field(max_length=MAX_SYSTEM_PROMPT_CHARS)
    messages: list[dict[str, Any]] = Field(
        max_length=MAX_CONVERSATION_MESSAGES,
        description=(
            "Full conversation history; the service holds no state between "
            "turns. Replay a previous assistant turn by placing its "
            "conversation_token as the content of an assistant message, in "
            "the position it occurred: "
            '{"role": "assistant", "content": "<conversation_token>"}. '
            "Ordering is yours, because only you know where a new user "
            "message belongs relative to it. Answer each tool call with "
            '{"type": "tool_result", "tool_call_id": "<tool call id>", '
            '"result": {...}, "is_error": false} after that assistant '
            "message. The service builds the serving engine's own tool-result "
            "message from it, so the same shape works on every engine."
        ),
    )
    tools: list[ToolSchema] | None = None
    tool_choice: str | None = Field(
        default=None,
        description=(
            "Name of a tool the model must call. Claude Opus 5.5 and Fable 5.1 "
            "refuse any forced choice, and a request setting one on those "
            "models is answered with 400 before it reaches the provider."
        ),
    )
    builtin_tools: list[BuiltinToolKind | BuiltinTool] | None = Field(
        default=None,
        max_length=MAX_BUILTIN_TOOLS,
        description=(
            BUILTIN_TOOLS_DESCRIPTION
            + " A tool shares a turn with `tools` only when its spec has "
            "`with_own_tools`; Gemini's tools do not."
        ),
    )
    temperature: float | None = Field(
        default=None, ge=0, le=2, description=TEMPERATURE_DESCRIPTION
    )
    include_thinking: bool = Field(
        default=False, description=INCLUDE_THINKING_DESCRIPTION
    )
    stream: bool = Field(
        default=False,
        description=(
            "Stream the turn over SSE: `chunk` events with text pieces "
            "(`thinking` pieces too with include_thinking), then one `done` "
            "event carrying the same body a buffered turn returns, or one "
            "`error` event. Every engine streams the turn as the model "
            "writes it. A grant key, or a deployment whose guardrails check "
            "output, gets the same events in one piece. While PII redaction "
            "covers output, a stream is refused with 400."
        ),
    )
    max_response_tokens: int | None = None
    request_timeout_seconds: float | None = Field(
        default=None, gt=0, description=REQUEST_TIMEOUT_DESCRIPTION
    )
    prompt_cache: PromptCache | None = Field(
        default=None, description=PROMPT_CACHE_DESCRIPTION
    )
    thinking: ThinkingLevel | None = Field(
        default=None, description=THINKING_DESCRIPTION
    )
    fallback: bool = Field(default=True, description=FALLBACK_DESCRIPTION)
    retry_policy: Literal["default", "none"] | None = Field(
        default=None, description=RETRY_POLICY_DESCRIPTION
    )


class EmbeddingsRequest(TaggedRequest, CachedRequest):
    engine: str = Field(
        description="Embeddings engine token, e.g. 'openai', 'google-gemini', 'voyage'."
    )
    model: str | None = None
    inputs: list[str] = Field(
        max_length=MAX_EMBEDDING_INPUTS,
        description="Texts to embed; one vector per input.",
    )
    input_type: str | None = Field(
        default=None,
        description=(
            "What the text is for, typically 'query' or 'document'. Voyage and "
            "Gemini embed a search query differently from a stored document, "
            "so a retrieval index built without this and searched with it "
            "returns worse matches. Forwarded to the provider unchanged; "
            "engines that do not use it ignore it."
        ),
    )


class MultimodalEmbeddingRequest(TaggedRequest):
    """Text and media to embed together, as one vector."""

    engine: str = Field(
        description=(
            "An embeddings engine with a model that reads media; "
            "'google-gemini' is the one that has it."
        )
    )
    model: str | None = None
    text: str | None = Field(default=None, max_length=MAX_PROMPT_CHARS)
    attachments: list[Attachment] | None = Field(
        default=None,
        max_length=MAX_ATTACHMENTS,
        description="Images, video, audio or PDFs, where the model reads them.",
    )


class TokenCountRequest(EngineSelection, TaggedRequest):
    prompt: str = Field(max_length=MAX_PROMPT_CHARS)
    system_prompt: str | None = Field(
        default=None,
        max_length=MAX_SYSTEM_PROMPT_CHARS,
        description=(
            "Counted with the prompt. Without one the count includes the "
            "library's own default system prompt, as a completion sends it."
        ),
    )
    attachments: list[Attachment] | None = Field(
        default=None,
        max_length=MAX_ATTACHMENTS,
        description=(
            "Non-text inputs to count with the prompt, as on " "/v1/completions."
        ),
    )


class EmbeddingVector(BaseModel):
    """One input's embedding, paired with the index of the input it came from.

    The index is explicit rather than positional-by-convention so a caller can
    reorder or filter without losing the mapping back to their inputs.
    """

    index: int
    embedding: list[float]


class EmbeddingsResponse(MediaOutcome):
    vectors: list[EmbeddingVector]
    engine: str
    model: str | None = None
    dimensions: int | None = Field(
        default=None, description="Length of each vector, when any were returned."
    )


class TokenCountResponse(BaseModel):
    token_count: int = Field(description="Provider-side count for the prompt.")
    engine: str
    model: str | None = None
    request_id: str | None = Field(default=None, description=REQUEST_ID_DESCRIPTION)


class TokenRates(BaseModel):
    """Per-million-token prices.

    Serialized as strings, not floats. These are decimal money values, and
    binary floating point cannot represent them exactly — a rate of 0.075
    becoming 0.07499999999999999 in JSON would be wrong in a field callers may
    use to compute or display cost.
    """

    input_per_1m: str
    output_per_1m: str | None = None
    cached_input_per_1m: str | None = None
    cache_write_5m_per_1m: str | None = None
    cache_write_1h_per_1m: str | None = None
    cache_write_30m_per_1m: str | None = None
    cache_write_12h_per_1m: str | None = None
    audio_input_per_1m: str | None = Field(
        default=None,
        description=(
            "Audio input, on a model that prices it apart. Null means audio "
            "bills at `input_per_1m`."
        ),
    )
    cached_audio_input_per_1m: str | None = Field(
        default=None,
        description=(
            "Audio read from a cache, on a model that prices it apart. Null "
            "means it bills at `cached_input_per_1m`."
        ),
    )
    reasoning_per_1m: str | None = Field(
        default=None,
        description="Thinking tokens, on a model that prices them apart.",
    )


class PricingTier(BaseModel):
    """A rate that applies under one condition, such as a long prompt."""

    label: str = Field(description="The condition, e.g. `context>200k` or `1080p`.")
    above_input_tokens: int | None = Field(
        default=None,
        description=(
            "The whole request bills at this tier when its prompt is longer "
            "than this. Null when the tier does not depend on length."
        ),
    )
    token_rates: TokenRates | None = None
    per_unit_usd: str | None = None


class UpcomingRates(BaseModel):
    """Token prices a provider has announced, and the day they start."""

    effective_date: str
    token_rates: TokenRates


class ModelPricing(BaseModel):
    """What a model costs, in the unit its provider bills.

    One price is set to match `unit`: `token_rates` for tokens, or the `per_`
    field for characters, minutes, seconds or images. Prices are strings.
    """

    unit: str = Field(description="One of: token, character, minute, second, image.")
    currency: str
    effective_date: str
    source: str
    confidence: str
    token_rates: TokenRates | None = None
    per_1m_characters_usd: str | None = None
    per_minute_usd: str | None = None
    per_second_usd: str | None = None
    per_image_usd: str | None = None
    tiers: list[PricingTier] = Field(default_factory=list)
    upcoming: UpcomingRates | None = Field(
        default=None,
        description=(
            "Prices the provider has announced. They replace `token_rates` on "
            "their `effective_date` (UTC), here and in what a call costs."
        ),
    )
    notes: str | None = None


class EmbeddingsCapabilitiesResponse(BaseModel):
    """What one embeddings model reads, and the sizes it takes and returns."""

    engine: str
    model: str | None = None
    supported_data_types: list[str]
    default_dimensions: int
    min_dimensions: int | None = None
    max_dimensions: int | None = None
    recommended_dimensions: list[int] = Field(default_factory=list)
    max_input_tokens: int | None = None
    max_batch_size: int | None = None
    max_images_per_request: int | None = None
    max_video_seconds: int | None = None
    max_audio_seconds: int | None = None
    pricing: ModelPricing | None = None


class ModelInfo(BaseModel):
    """Catalog entry for one model.

    `status` and `sunset_date` are the fields worth reading before pinning a
    model: the library refuses retired models outright, and a deprecated one
    names its replacement.
    """

    provider: str
    model: str
    status: str = Field(description="One of: active, deprecated, retired.")
    sunset_date: str | None = None
    recommended_replacement: str | None = None
    pricing: ModelPricing | None = None
    description: str | None = Field(
        default=None,
        description=(
            "What the model is for, as text to show a person; the same text "
            "`GET /v1/catalog` gives. The wording changes between library "
            "versions, so show it and do not match on it."
        ),
    )
    description_source: str | None = Field(
        default=None,
        description=(
            "`published` when the description is quoted from the page at "
            "`description_url`, usually the provider's; `library` when it is "
            "the library's sentence for the model's capability."
        ),
    )
    description_url: str | None = Field(
        default=None,
        description="The page a published description is quoted from, else null.",
    )


class BuiltinToolOptionSpec(BaseModel):
    """One option a built-in tool takes on a model."""

    name: str = Field(description="The option's name, as a request sets it.")
    type: str = Field(
        description=(
            "integer, number, string, boolean, string_list, object, or " "object_list."
        )
    )
    required: bool = Field(
        default=False, description="True when a request must set it."
    )
    description: str = ""


class BuiltinToolSpec(BaseModel):
    """One built-in tool a model offers on this deployment."""

    kind: str
    runs_on: Literal["provider", "caller"] = Field(
        description=(
            "'provider' when the provider runs it during the call; 'caller' "
            "when the turn returns it as a tool call for the caller to run."
        )
    )
    provider_type: str = Field(description="The provider's own name for the tool.")
    description: str = ""
    options: list[BuiltinToolOptionSpec] = Field(
        default_factory=list,
        description=(
            "The options a request may set. `max_uses`, `allowed_domains` "
            "and `blocked_domains` are fields of the entry; the rest go in "
            "its `options`. Options that name a server or store are the "
            "service's to fill and are not listed."
        ),
    )
    with_own_tools: bool = Field(
        default=True,
        description="True when the tool may share a turn with the request's `tools`.",
    )
    beta: bool = Field(
        default=False, description="True when the provider marks it beta."
    )


class ModelCapabilities(BaseModel):
    """What one completions model can do on this deployment."""

    builtin_tool_specs: dict[str, BuiltinToolSpec] = Field(
        default_factory=dict,
        description=(
            "Built-in tools the model has and this deployment allows, by "
            "kind, for a request's `builtin_tools`. Empty when the "
            "deployment allows none (the stock models.json denies all) or "
            "the model has none. mcp appears only when the deployment names "
            "an MCP server, and file_search only when it names a store for "
            "the engine."
        ),
    )
    mcp_servers: list[str] = Field(
        default_factory=list,
        description="The MCP servers a request may name in an mcp entry's `server`.",
    )
    file_search_stores: list[str] = Field(
        default_factory=list,
        description=(
            "The file stores a request may name in a file_search entry's "
            "`store` on this engine."
        ),
    )
    context_window_length: int | None = Field(
        default=None, description="The most input and output tokens together."
    )
    knowledge_cutoff_date: str | None = None
    reasoning: bool | None = Field(
        default=None, description="True for a model that thinks before it answers."
    )
    thinking_levels: list[str] | None = Field(
        default=None,
        description=(
            "The `thinking` levels the model takes exactly; another is moved "
            "to the nearest. Without `off`, the model always thinks. Null "
            "when it takes none."
        ),
    )
    supported_data_types: list[str] | None = Field(
        default=None, description="What it reads: text, image, pdf and the like."
    )
    accepts_conversation_images: bool | None = None
    supports_streaming: bool | None = None
    supports_tool_use: bool | None = None
    supports_structured_output: bool | None = None
    supports_token_counting: bool | None = Field(
        default=None, description="Whether /v1/tokens/count works on it."
    )
    supports_batch: bool | None = Field(
        default=None, description="Whether /v1/batches works on it."
    )
    supports_prompt_cache_hint: bool | None = Field(
        default=None, description="Whether it acts on a request's `prompt_cache`."
    )
    implicit_prompt_caching: bool | None = Field(
        default=None, description="Whether the provider caches prefixes unasked."
    )
    supports_data_residency_constraint: bool | None = None


class ModelsResponse(BaseModel):
    """Model catalog for one engine.

    `models` lists what the provider reports as available right now.
    `catalog` carries the library's registry entries — lifecycle and pricing —
    which cover models the provider may not list and omit models the registry
    has not catalogued. The two are reported separately rather than merged,
    because a model missing from one is a different fact than a model missing
    from the other.
    """

    engine: str
    models: list[str]
    catalog: list[ModelInfo]
    model: str | None = Field(
        default=None,
        description=(
            "The model `capabilities` describes: the request's `model`, else "
            "the engine's default."
        ),
    )
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)


class NotImplementedResponse(BaseModel):
    """Body returned by every endpoint that is scaffolded but not yet live."""

    error: str = "not_implemented"
    endpoint: str
    detail: str = "Planned for a future release; see docs/requirements.md."


class BatchRequestItem(BaseModel):
    """One prompt in a batch, carrying the caller's own identifier.

    `custom_id` is how a result is matched back to its request. Providers
    return results in their own order, so position cannot be relied on.
    """

    custom_id: str = Field(
        max_length=128,
        description="Caller's identifier for this item; must be unique in the batch.",
    )
    prompt: str = Field(max_length=MAX_PROMPT_CHARS)
    system_prompt: str | None = Field(default=None, max_length=MAX_SYSTEM_PROMPT_CHARS)
    max_response_tokens: int | None = None
    prompt_cache: PromptCache | None = Field(
        default=None, description=PROMPT_CACHE_DESCRIPTION
    )
    thinking: ThinkingLevel | None = Field(
        default=None,
        description=(
            "This request's thinking level; omit it for the deployment's. "
            "The answer's `thinking` says, by `custom_id`, the level each "
            "request was sent with."
        ),
    )


class BatchSubmitRequest(EngineSelection, TaggedRequest):
    """A batch of prompts submitted as one job.

    Batch pricing is roughly half of interactive at the providers that offer
    it, in exchange for latency measured in hours rather than seconds.
    """

    requests: list[BatchRequestItem] = Field(
        max_length=MAX_BATCH_REQUESTS,
        description="Prompts to run; each needs a custom_id unique within the batch.",
    )


class BatchJobResponse(BaseModel):
    """A batch's identity and current state.

    `batch_id` has to be presented with the same `engine` and `model` on every
    later call. A batch lives inside one provider's account, and the client
    that can ask about it is the one built for that engine, so the id alone
    does not identify it. It is the library's id with a stamp for the caller
    that submitted it (`<library id>~<stamp>`), and it works only for that
    caller (3.0.0).

    Counts are optional because providers report different subsets, and the
    library passes through what it was given rather than inventing zeros that
    would read as measured values.
    """

    batch_id: str
    provider_batch_id: str | None = None
    status: str = Field(
        description=(
            "One of: in_progress, canceling, ended, failed, expired, canceled. "
            "Results are available once the status is ended."
        )
    )
    request_count: int | None = None
    succeeded_count: int | None = None
    errored_count: int | None = None
    canceled_count: int | None = None
    expired_count: int | None = None
    processing_count: int | None = None
    submitted_at_utc: str | None = Field(
        default=None, description="ISO 8601 UTC timestamp, or null."
    )
    ended_at_utc: str | None = Field(
        default=None, description="ISO 8601 UTC timestamp, or null."
    )
    engine: str
    model: str | None = None
    provider_model_name: str | None = Field(
        default=None,
        description="The model the provider ran the batch on, when it named one.",
    )
    thinking: dict[str, ThinkingResolution] = Field(
        default_factory=dict,
        description=(
            "By `custom_id`: the thinking level each request asked for and "
            "the one it was sent with. Filled by the submit call; a later "
            "status call has none, since the provider does not keep it."
        ),
    )
    provider_metadata: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "What else the provider reported about the batch, as the library "
            "passes it on. The keys are the provider's and can change."
        ),
    )
    request_id: str | None = Field(default=None, description=REQUEST_ID_DESCRIPTION)


class BatchResultItem(BaseModel):
    """One request's outcome.

    Work out an item's own cost from `usage` only when `uncharged` is false,
    and at the provider's batch rate. The whole batch's cost is on the
    answer.

    An item can fail while the batch as a whole ends normally, so `status` is
    per item and `text` is null unless it succeeded.
    """

    custom_id: str
    status: str = Field(description="One of: succeeded, errored, canceled, expired.")
    text: str | None = None
    error_message: str | None = None
    usage: TokenUsage
    uncharged: bool = Field(
        default=False,
        description=(
            "True when Claude declined the request and Anthropic does not "
            "bill it. `usage` still has the tokens it counted, so leave them "
            "out of any cost you work out."
        ),
    )
    provider_reported_model: str | None = Field(
        default=None,
        description=(
            "The exact model the provider says answered this request. Null "
            "when it named none."
        ),
    )
    builtin_tool_uses: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "How many times each provider-run built-in tool ran on this "
            'request, by kind, e.g. {"web_search": 2}.'
        ),
    )
    provider_metadata: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "What else the provider reported about this request, as the "
            "library passes it on. The keys are the provider's and can change."
        ),
    )


class BatchResultsResponse(MediaOutcome):
    """Every result for an ended batch, and what the batch cost.

    Correlate by `custom_id`. Provider order is not request order.

    `usd_cost` and `usd_total` are the whole batch, at the provider's batch
    rate. Fetching the results again returns the same amounts for the same
    batch, not a second charge.
    """

    batch_id: str
    results: list[BatchResultItem]
    engine: str
    model: str | None = None


# Each video is fetched and stored before its job is ready.
MAX_VIDEOS_PER_REQUEST: Final[int] = 4
MAX_VIDEO_REFERENCE_IMAGES: Final[int] = 14


class ImageRequest(TaggedRequest):
    """A prompt and the shape of the images wanted from it."""

    prompt: str = Field(max_length=MAX_PROMPT_CHARS)
    model: str | None = Field(
        default=None, description="Image model, or null for the configured default."
    )
    width: int | None = Field(default=None, ge=64, le=4096)
    height: int | None = Field(default=None, ge=64, le=4096)
    image_format: str = Field(
        default="png",
        description=(
            "One of: png, jpeg, webp. A request: Gemini's image models answer "
            "in PNG or JPEG whatever is asked, and each artifact's mime_type "
            "says what it is."
        ),
    )
    quality: str = Field(default="medium", description="Provider quality hint.")
    background: str = Field(default="auto", description="Provider background hint.")
    num_images: int = Field(
        default=1,
        ge=1,
        le=MAX_IMAGES_PER_REQUEST,
        description=(
            "How many images to generate. Capped because each one is fetched "
            "and stored before the response returns."
        ),
    )
    aspect_ratio: str | None = Field(
        default=None,
        max_length=16,
        description=(
            "`1:1`, `3:4`, `4:3`, `9:16` or `16:9`, on Gemini. Without it "
            "the ratio nearest `width` and `height` is used."
        ),
    )
    person_generation: str | None = Field(
        default=None,
        max_length=32,
        description=(
            "Whether people may be drawn, on Gemini: `dont_allow`, "
            "`allow_adult` (its default) or `allow_all`. Google takes it "
            "only from a deployment that signs in with a service account."
        ),
    )


class ArtifactRef(BaseModel):
    """Where to fetch one generated artifact, and how big it is.

    The bytes are not inlined. They are fetched from `/v1/artifacts/{id}/content`,
    which sends `Content-Length` so a client can draw a real progress bar, and
    honours `Range` so a failed transfer resumes instead of restarting.
    """

    artifact_id: str
    mime_type: str
    size_bytes: int = Field(
        description="Exact byte count, matching the Content-Length of a full fetch."
    )
    kind: str = Field(description="One of: image, video.")
    url_path: str = Field(
        description="Path to fetch the bytes from, relative to the service root."
    )
    width: int | None = Field(
        default=None, description="A video's width in pixels, when the engine says."
    )
    height: int | None = Field(
        default=None, description="A video's height in pixels, when the engine says."
    )
    duration_seconds: float | None = Field(
        default=None, description="A video's length, when the engine says."
    )
    fps: float | None = Field(
        default=None, description="A video's frame rate, when the engine says."
    )
    has_audio: bool | None = Field(
        default=None, description="Whether a video has sound, when the engine says."
    )


class ImageResponse(MediaOutcome):
    """What a generation produced, without the bytes."""

    artifacts: list[ArtifactRef]
    engine: str | None = None
    model: str | None = None


class VideoRequest(TaggedRequest):
    """A prompt and the shape of the video wanted from it."""

    prompt: str = Field(max_length=MAX_PROMPT_CHARS)
    engine: str | None = Field(
        default=None, description="Video engine, or null for the configured default."
    )
    model: str | None = None
    duration_seconds: int | None = Field(default=None, ge=1, le=60)
    aspect_ratio: str | None = None
    resolution: str | None = None
    fps: int | None = Field(default=None, ge=1, le=120)
    seed: int | None = None
    output_format: str = Field(default="mp4")
    num_videos: int | None = Field(
        default=None,
        ge=1,
        le=MAX_VIDEOS_PER_REQUEST,
        description="How many videos to make. Veo makes several; Omni makes one.",
    )
    image: Attachment | None = Field(
        default=None,
        description=(
            "The first frame. Like every image here, it is an artifact of "
            "yours by `artifact_id`, or base64 `data` with its `mime_type`. "
            "A file on the server or an address is not taken."
        ),
    )
    last_frame_image: Attachment | None = Field(
        default=None, description="The last frame, with `image` as the first."
    )
    reference_images: list[Attachment] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_VIDEO_REFERENCE_IMAGES,
        description="Images of the people, things or style to keep.",
    )
    negative_prompt: str | None = Field(
        default=None,
        max_length=MAX_PROMPT_CHARS,
        description="What to keep out of the video, on Veo.",
    )
    person_generation: str | None = Field(
        default=None,
        max_length=32,
        description="`dont_allow` or `allow_adult`, on Veo.",
    )
    generate_audio: bool | None = Field(
        default=None, description="Whether to make sound with the video."
    )
    enhance_prompt: bool | None = Field(
        default=None, description="Whether Veo may rewrite the prompt first."
    )
    compression_quality: str | None = Field(
        default=None, max_length=32, description="`OPTIMIZED` or `LOSSLESS`, on Veo."
    )


class JobResponse(MediaOutcome):
    """A generation job's progress.

    `percent` is a number a UI can render directly. `estimated` says whether it
    was measured or derived: providers do not all report progress, so an
    estimate from elapsed time is offered rather than nothing, and is labelled
    so a caller can present it honestly. An estimate never reaches 100 — only
    the job finishing sets that.

    `request_id` is the id of the request that created the job, on every
    read of it. The job's provider calls are recorded under that id. The
    cost fields fill in as those calls finish: null while the job is queued,
    and complete once it is ready or failed.
    """

    job_id: str
    status: str = Field(description="One of: queued, generating, ready, failed.")
    percent: float = Field(description="Completion in [0, 100].")
    estimated: bool = Field(
        description="True when percent is derived from elapsed time, not reported."
    )
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    error: str | None = None
    engine: str | None = None
    model: str | None = None


class VoiceInfo(BaseModel):
    """One voice a caller can ask for by id."""

    voice_id: str
    voice_name: str | None = None
    language: str | None = None
    accent: str | None = None
    locale: str | None = None
    gender: str | None = None


class AudioFormatInfo(BaseModel):
    """One output format this engine can produce."""

    key: str = Field(description="Pass this back as `audio_format`.")
    description: str | None = None
    file_extension: str | None = None
    sample_rate_hz: int | None = None


class VoiceCapabilities(BaseModel):
    """What the configured voice engine can and cannot do.

    Engines differ enough that a caller cannot assume, and so do the models
    of one engine: on Google, some send speech as it is made and speak a
    dialogue, and some do neither. Reading this before building a request
    avoids finding out by being refused.
    """

    supports_ssml: bool | None = None
    supports_streaming: bool | None = Field(
        default=None,
        description=(
            "Whether the library asks the provider for a stream when it "
            "makes a whole clip. It does not say whether /v1/speech/stream "
            "works: `supports_audio_chunks` does."
        ),
    )
    supports_audio_chunks: bool | None = Field(
        default=None,
        description="Whether /v1/speech/stream works with the model.",
    )
    audio_chunk_format: AudioFormatInfo | None = Field(
        default=None,
        description=(
            "The format of the audio the stream routes send; null when the "
            "model does not stream."
        ),
    )
    supports_multi_speaker: bool | None = Field(
        default=None,
        description="Whether /v1/speech/dialogue works with the model.",
    )
    max_speakers: int | None = Field(
        default=None,
        description=(
            "The most speakers one dialogue can have. 1 means the model "
            "reads with one voice."
        ),
    )
    supports_speech_to_text: bool | None = None
    supports_emotion_control: bool | None = None
    supports_word_timestamps: bool | None = None
    min_speaking_rate: float | None = None
    max_speaking_rate: float | None = None
    supported_languages: list[str] | None = Field(
        default=None,
        description="Language codes the engine speaks, when it lists them.",
    )
    supported_locales: list[str] | None = Field(
        default=None, description="Locales the engine speaks, when it lists them."
    )
    supported_audio_formats: list[AudioFormatInfo] | None = Field(
        default=None, description="Audio formats the engine can return."
    )
    supports_custom_voice: bool | None = None
    supports_prosody_settings: bool | None = None
    supports_viseme_events: bool | None = None
    supports_batch_synthesis: bool | None = None
    supports_pronunciation_lexicon: bool | None = None
    supports_audio_profiles: bool | None = None


class VoiceModelInfo(BaseModel):
    """One speech model the engine offers, and what it supports."""

    name: str = Field(description="The value to send as `model` to /v1/speech.")
    display_name: str | None = None
    description: str | None = Field(
        default=None,
        description="The engine's own words: quality, cost, or a retirement date.",
    )
    is_default: bool = Field(
        description="The model a request that names none gets, unless "
        "`voice.model` names another; `default_model` says which."
    )
    pricing: ModelPricing | None = Field(
        default=None,
        description="What the model costs. Null when there is no price on record.",
    )
    capabilities: VoiceCapabilities


class VoiceCatalogResponse(BaseModel):
    """Everything needed to build a speech request for this deployment."""

    engine: str
    model: str | None = Field(
        default=None,
        description=(
            "The model this catalog describes: the `model` query parameter, "
            "or `default_model`. `capabilities` are this model's."
        ),
    )
    models: list[VoiceModelInfo] = Field(
        default_factory=list,
        description=(
            "The engine's speech models, each with its own capabilities. When "
            "`model_selectable` is true, a speech request chooses one with "
            "`model`."
        ),
    )
    model_selectable: bool = Field(
        default=False,
        description=(
            "Whether a speech request may name `model`. False when the engine "
            "chooses the model from the voice (azure), which refuses `model`."
        ),
    )
    default_model: str | None = Field(
        default=None,
        description="The model a speech request that names none gets.",
    )
    voices: list[VoiceInfo] = Field(
        description=(
            "One page of voices, one entry per voice and locale. Every voice "
            "is listed once before any is listed again in another locale."
        )
    )
    total_voices: int = Field(
        description=(
            "How many entries the engine has, which may exceed the number "
            "returned. A voice counts once for each locale it is listed in. "
            "Narrow with the `locale` query parameter."
        )
    )
    next_offset: int | None = Field(
        default=None,
        description=(
            "Where the next page starts: send it back as the `offset` query "
            "parameter. Null when this page is the last."
        ),
    )
    audio_formats: list[AudioFormatInfo]
    capabilities: VoiceCapabilities
    default_voice_id: str | None = None
    default_audio_format: str | None = None


class SpeechModelChoice(TaggedRequest):
    """The voice engine and model a speech request may name."""

    engine: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "The voice engine: `openai`, `google`, `azure` or `elevenlabs`. "
            "Omit for the deployment's. It must have credentials here."
        ),
    )
    model: str | None = Field(
        default=None,
        max_length=200,
        description=(
            "A `models.name` from /v1/voices; omit for `default_model`. A name "
            "the engine does not list is refused with a 400, and one the "
            "deployment's allow/deny lists refuse with a 403. The azure "
            "engine chooses its own model and refuses this field."
        ),
    )


class SpeechRequest(SpeechModelChoice):
    """Text to synthesize, and how it should sound.

    The result is stored rather than inlined, exactly as a generated image is,
    so it comes back as a reference and is fetched with a progress bar and a
    resumable range.
    """

    text: str = Field(max_length=MAX_SPEECH_CHARS)
    voice_id: str | None = Field(
        default=None, description="From /v1/voices; omit for the engine's default."
    )
    audio_format: str | None = Field(
        default=None,
        description="An `audio_formats.key` from /v1/voices; omit for the default.",
    )
    speaking_rate: float = Field(default=1.0, gt=0.0, le=4.0)
    use_ssml: bool = Field(
        default=False,
        description=(
            "Treat the text as SSML. Refused when the model reports no SSML " "support."
        ),
    )
    emotion_prompt: str | None = Field(
        default=None,
        description=(
            "Direction for delivery, e.g. 'sound cheerful'. Refused when the "
            "model reports no emotion control."
        ),
    )


class SpeechResponse(MediaOutcome):
    """A synthesized clip, addressed rather than inlined."""

    artifact: ArtifactRef
    engine: str
    model: str | None = Field(
        default=None, description="The speech model that spoke the clip."
    )
    voice_id: str | None = None
    audio_format: str | None = None
    duration_seconds: float | None = Field(
        default=None, description="Length of the clip, when the engine can measure it."
    )


class SpeechStreamRequest(SpeechModelChoice):
    """Text to speak and send as it is made.

    The model decides the audio's format, and speaks at its own rate, so
    `audio_format`, `speaking_rate` and `use_ssml` are refused here rather
    than dropped.
    """

    model_config = ConfigDict(extra="forbid")

    text: str = Field(max_length=MAX_SPEECH_CHARS)
    voice_id: str | None = Field(
        default=None, description="From /v1/voices; omit for the engine's default."
    )
    emotion_prompt: str | None = Field(
        default=None,
        description=(
            "Direction for delivery, e.g. 'sound cheerful'. Refused when the "
            "model reports no emotion control."
        ),
    )


# A speaker's name in a dialogue. Trimmed as the library trims it, so the
# turns and `speaker_voices` still match.
SpeakerName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]


class SpeechDialogueTurn(BaseModel):
    """One thing one speaker says."""

    model_config = ConfigDict(extra="forbid")

    speaker: SpeakerName = Field(
        description="A key of `speaker_voices`. It is not read aloud."
    )
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = (
        Field(description="What the speaker says.")
    )
    style: str | None = Field(
        default=None,
        description="How to say it, e.g. 'calm, amused'. It is not read aloud.",
    )


class SpeechDialogueStreamRequest(SpeechModelChoice):
    """A dialogue to speak and send as it is made, each speaker in their own voice."""

    model_config = ConfigDict(extra="forbid")

    turns: list[SpeechDialogueTurn] = Field(
        min_length=1,
        description=(
            "What is said, in order. The texts and styles together are at "
            f"most {MAX_SPEECH_CHARS:,} characters."
        ),
    )
    speaker_voices: dict[SpeakerName, str] = Field(
        description=(
            "The `voice_id` of each speaker, by the name the turns use. A "
            "speaker with no voice is a 400, and so are more speakers than "
            "the model's `max_speakers`. A voice no turn uses is ignored."
        ),
        examples=[{"Ann": "Kore", "Ben": "Puck"}],
    )

    @property
    def chars(self) -> int:
        """The characters sent to the engine to be spoken or followed."""
        return sum(len(turn.text) + len(turn.style or "") for turn in self.turns)

    @model_validator(mode="after")
    def _within_the_limit(self) -> Self:
        """Hold a dialogue to the limit one text has."""
        if self.chars > MAX_SPEECH_CHARS:
            raise ValueError(
                f"The dialogue has {self.chars:,} characters of text and "
                f"style; the most is {MAX_SPEECH_CHARS:,}."
            )
        return self


class SpeechDialogueRequest(SpeechDialogueStreamRequest):
    """A dialogue to speak and store, each speaker in their own voice."""

    audio_format: str | None = Field(
        default=None,
        description="An `audio_formats.key` from /v1/voices; omit for the default.",
    )


class SpeechDialogueResponse(MediaOutcome):
    """A stored dialogue, addressed rather than inlined."""

    artifact: ArtifactRef
    engine: str
    model: str | None = Field(
        default=None, description="The speech model that spoke the dialogue."
    )
    speaker_voices: dict[str, str] = Field(
        description="The `voice_id` each speaker had, in speaking order."
    )
    audio_format: str | None = None
    duration_seconds: float | None = Field(
        default=None, description="Length of the clip, when the engine can measure it."
    )


# Base64 of the library's 19 MB audio limit, rounded up.
MAX_TRANSCRIPTION_BASE64_CHARS: Final[int] = 27_000_000


TranscriptionFallbackReason = Literal[
    "unavailable",
    "rate_limited",
    "quota_exhausted",
    "model_unavailable",
    "auth_rejected",
    "timeout",
    "invalid_output",
    "run_failed",
]


class TranscriptionRequest(TaggedRequest):
    """Recorded audio to turn into text.

    The engines are tried in order. Under a model profile, only engines the
    profile holds a key for are tried; with none, the service's own keys.
    """

    audio_base64: str = Field(
        min_length=1,
        max_length=MAX_TRANSCRIPTION_BASE64_CHARS,
        description="The recording, base64-encoded.",
    )
    mime_type: str = Field(
        max_length=200,
        description=(
            "The recording's type as the browser reports it, e.g. "
            "`audio/webm;codecs=opus` or Safari's `audio/mp4`."
        ),
    )
    language: str | None = Field(
        default=None,
        max_length=35,
        description="Optional language hint, e.g. `en` or `en-US`.",
    )
    engines: list[str] | None = Field(
        default=None,
        max_length=4,
        description=(
            "Engines to try, in order. Omit for the default order "
            "(`openai`, then `google`)."
        ),
    )
    models: dict[str, str] | None = Field(
        default=None,
        max_length=4,
        description=(
            "The model each engine transcribes with, by engine token, such "
            'as `{"openai": "gpt-transcribe"}`. An engine left out uses '
            "its default. Naming an engine that is not tried is a 400."
        ),
    )
    fallback_reasons: list[TranscriptionFallbackReason] | None = Field(
        default=None,
        max_length=8,
        description=(
            "The failures that move on to the next engine. Omit for the "
            "library's: rate_limited, quota_exhausted, unavailable, "
            "model_unavailable and auth_rejected. Any other failure is the "
            "answer. An empty list tries the first engine only."
        ),
    )


class TranscriptionAttempt(BaseModel):
    """An engine that failed before the next one was tried."""

    engine: str
    model: str
    error_type: str
    message: str
    status_code: int | None = None
    fallback_reason: str | None = None


class TranscriptionResponse(MediaOutcome):
    """The transcript and which engine and model produced it.

    `calls` lists every engine that was reached, failed ones included, and
    `attempts` says why each failed one did. A Gemini model has a price. A
    model with none on record, as OpenAI's transcription models have, counts
    in `unpriced_calls`, and `usd_cost` and `usd_total` are then null: the
    cost is unknown, not zero.
    """

    text: str
    engine: str
    model: str
    audio_seconds: float | None = Field(
        default=None, description="Audio length, when the provider reports it."
    )
    audio_input_tokens: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    attempts: list[TranscriptionAttempt] = Field(default_factory=list)


class TranscriptionEnginesResponse(BaseModel):
    """Which engines can transcribe, and which this caller has keys for."""

    engines: list[str] = Field(description="Every engine that supports it, in order.")
    available: list[str] = Field(
        description=(
            "The engines this caller can use, in order: under a profile, the "
            "ones it holds a key for; transcription is on when this is not "
            "empty."
        )
    )


# --- Speech to speech ----------------------------------------------------------
#
# The capabilities route is HTTP and is in /openapi.json. The socket's frames
# are not: OpenAPI does not describe WebSockets. docs/speech-to-speech.md is
# their contract, and these models are what the route validates and sends.

# The tools one session may offer.
MAX_SPEECH_TOOLS: Final[int] = 64
# A bearer key or user token, as session.start carries it.
MAX_AUTHORIZATION_CHARS: Final[int] = 4096


class SpeechToSpeechVoice(BaseModel):
    """One voice a speech-to-speech model answers in."""

    voice_id: str
    locale: str
    gender: str | None = None
    polyglot: bool = Field(
        default=False, description="Speaks every language the model does."
    )
    other_locales: list[str] = Field(
        default_factory=list,
        description="Locales the voice also speaks, besides `locale`.",
    )


TurnDetectionMode = Literal["server", "semantic", "manual"]
ContextOverflowMode = Literal["truncate", "error"]


class SpeechToSpeechCapabilitiesResponse(BaseModel):
    """What the caller's speech-to-speech model supports.

    Read before opening a session: a session.start that asks for a rate,
    voice, or feature the model lacks is refused with close code 4400.
    """

    engine: str = Field(description="Engine token, e.g. `nova-sonic`.")
    model: str
    context_window_length: int
    max_output_tokens: int | None = None
    input_sample_rates: list[int] = Field(
        description="Rates, in hertz, the socket accepts input PCM at."
    )
    output_sample_rates: list[int] = Field(
        description="Rates, in hertz, the model can speak at."
    )
    voices: list[SpeechToSpeechVoice]
    default_voice_id: str | None = None
    languages: list[str]
    supports_text_input: bool
    supports_tool_use: bool
    supports_async_tool_calls: bool = Field(
        description="The model keeps talking while a tool runs."
    )
    supports_interruption: bool
    supports_transcripts: bool
    supports_turn_detection_sensitivity: bool
    supports_sampling_parameters: bool = Field(
        description="session.start may set temperature and top_p."
    )
    supports_history: bool
    max_session_seconds: int = Field(
        description=(
            "When the service ends a session: the model's own limit, or the "
            "deployment's HTTP_SPEECH_TO_SPEECH_MAX_SECONDS when that is lower."
        )
    )
    max_concurrent_sessions: int | None = Field(
        default=None,
        description=(
            "Sessions the provider allows one account at once per region, "
            "when it states a limit."
        ),
    )
    regions: list[str]
    pricing: ModelPricing | None = Field(
        default=None, description="Speech-token rates, when the model is priced."
    )
    text_token_rates: TokenRates | None = Field(
        default=None,
        description=(
            "Rates for text tokens: the system prompt, history, typed input, "
            "tool results and transcripts. Null bills them at the speech rates."
        ),
    )
    native_input_sample_rates: list[int] | None = Field(
        default=None,
        description=(
            "Rates the model itself takes; input at another of "
            "`input_sample_rates` is converted. Null when unknown."
        ),
    )
    native_output_sample_rates: list[int] | None = Field(
        default=None,
        description=(
            "Rates the model itself speaks at; output at another of "
            "`output_sample_rates` is converted. Null when unknown."
        ),
    )
    turn_detection_modes: list[TurnDetectionMode] | None = Field(
        default=None,
        description=(
            "Modes session.start's `turn_detection` may name, the default "
            "first: `server` (voice activity), `semantic` (the model judges "
            "when the user is done), `manual` (the client ends each turn with "
            "a turn.end frame). Null when the mode cannot be chosen."
        ),
    )
    supports_image_input: bool = Field(
        default=False, description="The session takes image frames."
    )
    idle_timeout_seconds: int | None = Field(
        default=None,
        description=(
            "How long the provider lets a session go without the user "
            "speaking or typing before it ends it (`session.ended` reason "
            "`idle`). A session.idle_warning frame comes about 60 seconds "
            "before. Null when the model states no such limit."
        ),
    )
    context_overflow_modes: list[ContextOverflowMode] | None = Field(
        default=None,
        description=(
            "What session.start's `context_overflow` may name, the default "
            "first: `truncate` drops the oldest turns, `error` ends the "
            "session. Null when the mode cannot be chosen."
        ),
    )


class SpeechToSpeechHistoryMessage(BaseModel):
    """One earlier exchange a session continues from."""

    role: Literal["user", "assistant"]
    text: str = Field(max_length=MAX_PROMPT_CHARS)


class SessionStartFrame(TaggedRequest):
    """The client's first frame: who it is and how the session starts."""

    type: Literal["session.start"]
    authorization: str | None = Field(
        default=None,
        max_length=MAX_AUTHORIZATION_CHARS,
        repr=False,
        description=(
            "`Bearer <key or user token>`, for a client that cannot set the "
            "upgrade request's Authorization header. Never both."
        ),
    )
    engine: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "The speech-to-speech engine, such as `nova-sonic` or "
            "`openai-realtime`. Unset takes the profile's, else the "
            "deployment's."
        ),
    )
    model: str | None = Field(default=None, max_length=200)
    system_prompt: str | None = Field(default=None, max_length=MAX_SYSTEM_PROMPT_CHARS)
    voice_id: str | None = Field(default=None, max_length=200)
    input_sample_rate_hertz: int = Field(default=16000, gt=0)
    output_sample_rate_hertz: int = Field(default=24000, gt=0)
    turn_detection_sensitivity: Literal["high", "medium", "low"] | None = None
    turn_detection: TurnDetectionMode | None = Field(
        default=None,
        description=(
            "How the model tells the user is done; one of the capabilities' "
            "`turn_detection_modes`. Unset takes the model's default."
        ),
    )
    context_overflow: ContextOverflowMode | None = Field(
        default=None,
        description=(
            "What happens when the conversation outgrows the model's "
            "context; one of the capabilities' `context_overflow_modes`. "
            "Unset takes the model's default."
        ),
    )
    max_output_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    history: list[SpeechToSpeechHistoryMessage] = Field(
        default_factory=list, max_length=MAX_CONVERSATION_MESSAGES
    )
    tools: list[ToolSchema] = Field(default_factory=list, max_length=MAX_SPEECH_TOOLS)
    tool_choice: str | None = Field(default=None, max_length=200)


class TextFrame(BaseModel):
    """Typed user input, mid-session."""

    type: Literal["text"]
    text: str = Field(min_length=1, max_length=MAX_SPEECH_CHARS)


class ToolResultFrame(BaseModel):
    """The answer to one tool_call the model sent."""

    type: Literal["tool_result"]
    tool_call_id: str = Field(min_length=1, max_length=256)
    result: dict[str, Any] | str
    is_error: bool = False


class SessionEndFrame(BaseModel):
    """The client is done; the service closes the session."""

    type: Literal["session.end"]


class TurnEndFrame(BaseModel):
    """The user has finished speaking, in `manual` turn detection (push to
    talk). The model answers what it heard since the last turn."""

    type: Literal["turn.end"]


class ImageFrame(BaseModel):
    """A picture for the model to see, when `supports_image_input`."""

    type: Literal["image"]
    data: str = Field(min_length=1, description="The image, base64-encoded.")
    mime_type: str = Field(
        pattern=r"^image/[A-Za-z0-9.+-]+$",
        max_length=100,
        description="The image's type, e.g. `image/jpeg`.",
    )


ClientFrame = Annotated[
    SessionStartFrame
    | TextFrame
    | ToolResultFrame
    | SessionEndFrame
    | TurnEndFrame
    | ImageFrame,
    Field(discriminator="type"),
]


class SpeechToSpeechUsage(BaseModel):
    """A session's token counts so far, and their cost."""

    input_speech_tokens: int = 0
    input_text_tokens: int = 0
    output_speech_tokens: int = 0
    output_text_tokens: int = 0
    input_image_tokens: int = Field(default=0, description="Tokens of images sent.")
    cached_input_speech_tokens: int = Field(
        default=0,
        description="The part of input_speech_tokens read from the prompt cache.",
    )
    cached_input_text_tokens: int = Field(
        default=0, description="The part of input_text_tokens read from the cache."
    )
    cached_input_image_tokens: int = Field(
        default=0, description="The part of input_image_tokens read from the cache."
    )
    transcription_audio_seconds: float = Field(
        default=0.0,
        description=(
            "Seconds of user speech a separate transcription model wrote "
            "out, billed per minute. 0 when the model transcribes itself."
        ),
    )
    usd_cost: str | None = Field(
        default=None,
        description="Decimal USD as a string; null when the model is not priced.",
    )


class SessionStartedFrame(BaseModel):
    """The session is open; send audio."""

    type: Literal["session.started"] = "session.started"
    session_id: str
    request_id: str | None = Field(
        default=None,
        description=(
            "The session's request id: `request_id` on any request record "
            "the library opens during the session. A caller with a service "
            "API key chooses it by sending `X-Request-Id` with the "
            "handshake. The session's own cost event is found by "
            "`session_id`."
        ),
    )
    model: str
    engine: str
    input_sample_rate_hertz: int
    output_sample_rate_hertz: int
    voice_id: str | None
    max_session_seconds: int
    turn_detection: TurnDetectionMode | None = Field(
        default=None, description="The session's turn detection; null when unknown."
    )
    context_overflow: ContextOverflowMode | None = Field(
        default=None,
        description="What the session does when its context fills; null when unknown.",
    )


class IdleWarningFrame(BaseModel):
    """The provider ends the session soon unless the user speaks or types.

    Sent once per quiet stretch, about 60 seconds before the capabilities'
    `idle_timeout_seconds`. Silence sent as audio does not count as speech.
    """

    type: Literal["session.idle_warning"] = "session.idle_warning"
    seconds_remaining: int


class TranscriptFrame(BaseModel):
    """Text of what one side said; `final` False is a preview."""

    type: Literal["transcript"] = "transcript"
    role: Literal["user", "assistant"]
    text: str
    final: bool


class ToolCallFrame(BaseModel):
    """The model wants a tool run; answer with a tool_result frame."""

    type: Literal["tool_call"] = "tool_call"
    tool_call_id: str
    name: str
    input: dict[str, Any]


class UsageFrame(SpeechToSpeechUsage):
    """Running usage, after each provider report."""

    type: Literal["usage"] = "usage"


SessionEndReason = Literal["client", "max_duration", "idle", "provider_closed", "error"]


class SessionEndedFrame(BaseModel):
    """The session is closed; the socket closes next."""

    type: Literal["session.ended"] = "session.ended"
    reason: SessionEndReason
    usage: SpeechToSpeechUsage


class ErrorFrame(BaseModel):
    """Why the session was refused or ended; the socket closes next."""

    type: Literal["error"] = "error"
    code: str
    message: str


class ErrorResponse(BaseModel):
    """Uniform failure body for every error the service maps from the library.

    `provider_status` is the provider's own HTTP status when one was reported.
    It is present for diagnosis and never equals the status of this response:
    a provider 500 surfaces as a 502 here, and a provider 401 as a 502 too,
    since callers hold no provider credentials.
    """

    error: str = Field(description="Machine-readable error code.")
    detail: str = Field(description="Human-readable cause.")
    request_id: str | None = Field(
        # Filled in wherever an error body is built, so no refusal is
        # without it: authentication, rate limits and size limits build
        # their own.
        default_factory=current_request_id,
        description=(
            "The request's id, also in the `X-Request-Id` response header. "
            "When the request reached a provider call, it is `request_id` in "
            "the `ai_api_request_cost` event that says what the failed "
            "request cost. A request refused before any provider call has no "
            "event; the id still names it in the service's logs."
        ),
    )
    engine: str | None = Field(
        default=None, description="Engine token that failed, when known."
    )
    guardrail_check: str | None = Field(
        default=None,
        description=(
            "On guardrail_blocked, the check that fired: prompt_injection, "
            "harmful_content, or a custom check's name. Never the text it read."
        ),
    )
    guardrail_direction: str | None = Field(
        default=None,
        description=(
            "On guardrail_blocked, 'input' when the request was refused and "
            "'output' when the model's answer was."
        ),
    )
    guardrail_source: str | None = Field(
        default=None,
        description=(
            "On guardrail_blocked, 'request' when the caller's own text fired "
            "and 'tool_result' when a tool result in the history did."
        ),
    )
    guardrail_tool_call_ids: list[str] = Field(
        default_factory=list,
        description=(
            "On a tool_result block, the ids of the tool calls whose results "
            "fired. Drop or redact those results and send the turn again; "
            "unchanged, it blocks again."
        ),
    )
    provider_status: int | None = Field(
        default=None,
        description="HTTP status reported by the provider, when one was reported.",
    )
    builtin_tool: str | None = Field(
        default=None,
        description=(
            "On builtin_tool_denied, the kind the deployment refused; absent "
            "otherwise."
        ),
    )
    denial_reason: str | None = Field(
        default=None,
        description=(
            "On builtin_tool_denied, why: the deny pattern that matched, or "
            "that the kind is not on the allow list; absent otherwise."
        ),
    )
    profile_id: str | None = Field(
        default=None,
        description="The model profile the failed call ran under, when it ran under one.",
    )
    credential_ref: str | None = Field(
        default=None,
        description=(
            "On a failure of a profile's own provider key (missing, unreadable, "
            "rejected, or out of quota), the reference that names it. Never the key."
        ),
    )
    fallback_reason: str | None = Field(
        default=None,
        description=(
            "Why the provider failure might be served by another model: "
            "unavailable, rate_limited, quota_exhausted, auth_rejected, "
            "model_unavailable, or timeout. Null when another model would "
            "fail the same way (a validation error, a refusal). On a "
            "deployment with a fallback chain, the failure is from the last "
            "model tried."
        ),
    )
    tag: str | None = Field(
        default=None,
        description=(
            "On invalid_tags, the tag that broke a rule; absent when the "
            "tags as a whole did (too many, or not an object)."
        ),
    )
    account_wide: bool | None = Field(
        default=None,
        description=(
            "With a fallback_reason: true when every model on the same "
            "provider account would fail the same way (a spend cap, a "
            "rejected key), false when the failure is scoped to this model. "
            "Null when there is no reason."
        ),
    )
    usage: TokenUsage | None = Field(
        default=None,
        description=(
            "The tokens the provider billed for an answer that could not be "
            "returned: one cut off at the token limit, one that is not the "
            "JSON asked for, or a refusal the provider bills. Null when it "
            "billed none or did not say; `calls` has each call's tokens."
        ),
    )
    usd_total: str | None = Field(
        default=None,
        description=(
            "What the failed request cost in USD, as a decimal string. "
            '"0" when the provider charged for none of its calls. Null when '
            "it charged for one with no known price (`unpriced_calls` is "
            "above zero): unknown, not free."
        ),
    )
    billed_calls: int | None = Field(
        default=None, description="How many of `calls` the provider charged for."
    )
    failed_calls: int | None = Field(
        default=None, description="How many of `calls` ended in an error."
    )
    unpriced_calls: int | None = Field(
        default=None,
        description="How many billed calls the library could not price.",
    )
    estimated_calls: int | None = Field(
        default=None,
        description=(
            "How many billed calls were priced from estimated tokens, as "
            "speech whose connection was lost partway is."
        ),
    )
    calls: list[RequestCall] = Field(
        default_factory=list,
        description=(
            "Every provider call the request made before it failed, in "
            "order, as an answer's `calls` lists them. The cost fields and "
            "this list are absent when no provider call was made."
        ),
    )

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        """Dump the body, leaving out the profile fields when they are unset.

        They were added after callers began comparing this body's keys, so a
        failure of a call that named no profile keeps the body it always had.
        `tag`, `builtin_tool` and `denial_reason` are left out the same way
        when unset, and so are the cost fields when the request made no
        provider call. Every error response is built from this method's
        result.
        """
        body: dict[str, Any] = super().model_dump(**kwargs)
        if not self.calls:
            for name in (
                "usage",
                "usd_total",
                "billed_calls",
                "failed_calls",
                "unpriced_calls",
                "estimated_calls",
                "calls",
            ):
                body.pop(name, None)
        for name in (
            "profile_id",
            "credential_ref",
            "tag",
            "builtin_tool",
            "denial_reason",
        ):
            if body.get(name) is None:
                body.pop(name, None)
        return body


class CacheOperationStats(BaseModel):
    """Hits, misses, and savings for one cache operation, this process."""

    hits: int
    misses: int
    usd_saved: str = Field(description="USD the hits saved, as a decimal string.")

    @field_validator("usd_saved", mode="before")
    @classmethod
    def _money_as_text(cls, value: object) -> object:
        return str(value) if value is not None else "0"


class CacheStats(BaseModel):
    """The response cache as the answering worker sees it.

    Counters start at zero when the worker starts. `entries` is null when the
    configured store cannot enumerate its contents.
    """

    enabled: bool
    store: str = Field(description="Class name of the store in use.")
    entries: int | None = Field(description="Live entries, or null if unknown.")
    hits: int
    misses: int
    usd_saved: str = Field(description="USD every hit saved, as a decimal string.")
    by_operation: dict[str, CacheOperationStats] = Field(default_factory=dict)

    @field_validator("usd_saved", mode="before")
    @classmethod
    def _money_as_text(cls, value: object) -> object:
        return str(value) if value is not None else "0"


class CacheEntry(BaseModel):
    """One live cache entry, as metadata. Never the request or the answer."""

    key: str = Field(description="Store key: a hash, not the request.")
    operation: str | None
    engine: str | None
    model: str | None
    created_at: str | None
    expires_in_seconds: float
    usd: str | None = Field(description="What one hit saves, as a decimal string.")
    bytes: int

    @field_validator("usd", mode="before")
    @classmethod
    def _money_as_text(cls, value: object) -> object:
        return str(value) if value is not None else None


class CacheResponse(BaseModel):
    stats: CacheStats
    entries: list[CacheEntry]


class ProviderOrganizationResponse(BaseModel):
    """The provider account that is billed for an engine's calls."""

    engine: str
    org_id: str | None = None
    org_name: str | None = None
    source: str = Field(
        description=(
            "How it was found: `none` when the engine cannot say, else the "
            "library's name for the lookup, such as `admin_api`."
        )
    )
    requirement: str | None = Field(
        default=None, description="What would let the engine say more, if anything."
    )


class CacheClearResponse(BaseModel):
    removed: int
    operation: str | None


class HealthResponse(BaseModel):
    status: str
    service_version: str
    api_version: str
    library_version: str


class ReadinessResponse(BaseModel):
    """Whether this instance can take traffic.

    Names each check and its state, never an error message: the endpoint
    takes no key.
    """

    status: Literal["ready", "not_ready"]
    checks: dict[str, Literal["ok", "failed", "not_configured"]] = Field(
        description=(
            "'startup': the service finished starting. 'redis': the Redis "
            "that run grants, profiles, user token revocation, the shared "
            "rate limit, and cost rollups use answered a ping."
        )
    )


class CostCounters(BaseModel):
    """Spend and counts for a set of requests. Money is a decimal string."""

    usd: str
    requests: int
    failed: int
    unpriced_requests: int = Field(
        description="Requests with at least one call the library could not price."
    )
    estimated_requests: int = Field(
        default=0,
        description=(
            "Requests with at least one call priced from estimated tokens: a "
            "stream its caller left before the provider reported usage."
        ),
    )
    input_tokens: int
    output_tokens: int


class CostGroup(CostCounters):
    key: str = Field(description="The group's value of the group_by dimension.")


class CostSummaryResponse(BaseModel):
    """Spend in a date range, grouped by one dimension."""

    from_date: str = Field(alias="from")
    to_date: str = Field(alias="to")
    group_by: Literal["user", "team", "project", "key", "model"]
    currency: str = "USD"
    total: CostCounters
    groups: list[CostGroup]

    model_config = {"populate_by_name": True}


class RouteRequest(TaggedRequest):
    """A request to pick a tier without answering it."""

    router: dict[str, Any] = Field(
        description=(
            "The router document, as `router` in models.json: tiers with "
            "their candidates, default_tier, and the classifier. Candidates "
            "are returned as given and never run, so they may name engines "
            "the service does not have."
        )
    )
    prompt: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_PROMPT_CHARS,
        description="The request to place. Send this, `messages` or both.",
    )
    messages: list[dict[str, Any]] | None = Field(
        default=None,
        description=(
            "A conversation to place, as on /v1/conversations/turn. A "
            "history with one engine's tool calls in it stays with that "
            "engine's family, as a turn would."
        ),
    )
    provider_options: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Routing options such as route, route_floor, and route_ceiling, "
            "as the library accepts them."
        ),
    )


class RoutePreviewRequest(EngineSelection, TaggedRequest):
    """A request to say where a call would go, and what it could cost."""

    prompt: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_PROMPT_CHARS,
        description="The request to preview. Send this, `messages` or both.",
    )
    messages: list[dict[str, Any]] | None = Field(
        default=None,
        description="A conversation to preview, as on /v1/conversations/turn.",
    )
    system_prompt: str | None = Field(default=None, max_length=MAX_SYSTEM_PROMPT_CHARS)
    max_response_tokens: int | None = Field(
        default=None,
        ge=1,
        description=(
            "The answer length `usd_max` assumes. Omit for the engine's default."
        ),
    )
    route: str | None = Field(
        default=None, max_length=64, description="As on /v1/conversations/turn."
    )
    route_floor: str | None = Field(
        default=None, max_length=64, description="As on /v1/conversations/turn."
    )
    route_ceiling: str | None = Field(
        default=None, max_length=64, description="As on /v1/conversations/turn."
    )
    count_tokens: bool = Field(
        default=False,
        description=(
            "Ask the provider to count the prompt where the engine can, "
            "rather than estimating from its length."
        ),
    )
    fallback: bool = Field(default=True, description=FALLBACK_DESCRIPTION)


class RoutePreviewResponse(RequestRecord):
    """Where the call would go first, and the most it should cost.

    No model answers, so the record's answering-call fields are null; `calls`
    lists the classifier's calls, which are real and billed.
    """

    tier: str | None = Field(
        default=None,
        description="The router's tier; null off a router or on its default chain.",
    )
    method: str = Field(
        description=(
            "How the tier was chosen, as in `route_method`; `direct` when no "
            "router was asked."
        )
    )
    confidence: float | None = Field(
        default=None, description="The classifier's confidence, when it gave one."
    )
    engine: str = Field(description="The engine that would answer first.")
    model: str | None = Field(
        default=None, description="The model that would answer first."
    )
    thinking: str | None = Field(
        default=None, description="The thinking level that model would apply."
    )
    input_tokens: int = Field(description="The prompt's input tokens.")
    input_token_source: str = Field(
        description="`provider` when the provider counted them, else `estimated`."
    )
    max_output_tokens: int = Field(description="The answer length `usd_max` assumes.")
    usd_input: str | None = Field(
        default=None,
        description="What the input would cost. Null when the model is unpriced.",
    )
    usd_max: str | None = Field(
        default=None,
        description=(
            "The input and a full-length answer, thinking included: the most "
            "the first model should cost. A fallback adds to it. Null when "
            "the model is unpriced."
        ),
    )
    pricing_source: str | None = None
    pricing_effective_date: str | None = None
    usd_cost: str = Field(description="What the preview itself spent classifying.")


class RouteResponse(RequestRecord):
    """Where the router sends the request, and what classifying cost.

    No model answers on this route, so the record's answering-call fields
    (`provider`, `provider_reported_model`, `provider_response_id`) are
    null; `calls` lists the classifier's calls.
    """

    tier: str | None = Field(description="The tier picked.")
    method: str = Field(
        description=(
            "How the tier was chosen: classifier, low_confidence, floor, "
            "ceiling, override, or default."
        )
    )
    confidence: float | None = Field(
        default=None, description="The classifier's confidence, when it gave one."
    )
    classifier: str | None = Field(
        default=None,
        description=(
            "engine:model of the classifier whose answer picked the tier; "
            "None when none did."
        ),
    )
    candidates: list[str] = Field(
        description="The tier's candidates in order, as engine:model strings."
    )
    thinking: str | None = Field(
        default=None, description="The tier's thinking level, else the router's."
    )
    usd_cost: str = Field(
        description="What the classifier calls cost, every attempt included."
    )
    config_id: str | None = None


# --- Classification ------------------------------------------------------------

MAX_CLASSIFICATION_OPTIONS: Final[int] = 200
MAX_CLASSIFICATION_LABEL_CHARS: Final[int] = 200
MAX_CLASSIFICATION_DESCRIPTION_CHARS: Final[int] = 2_000


class ClassificationChoice(BaseModel):
    """One option a choice question offers."""

    value: str = Field(
        min_length=1,
        max_length=MAX_CLASSIFICATION_LABEL_CHARS,
        description="What the answer's `choice` is when this option is picked.",
    )
    description: str = Field(
        default="",
        max_length=MAX_CLASSIFICATION_DESCRIPTION_CHARS,
        description="What the option means, shown to the classifier.",
    )


class ClassificationLevel(BaseModel):
    """One step on a score question's scale."""

    label: str = Field(
        min_length=1,
        max_length=MAX_CLASSIFICATION_LABEL_CHARS,
        description="The level's name; the answer's `choice` when it is picked.",
    )
    description: str = Field(
        default="",
        max_length=MAX_CLASSIFICATION_DESCRIPTION_CHARS,
        description="What the level means, shown to the classifier.",
    )


class ClassifyRequest(TaggedRequest, CachedRequest):
    """What every classification question carries."""

    engine: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "Classification engine token. `openai-decisions` and "
            "`google-gemini-decisions` are the providers' own classifiers and "
            "`jev` is TypeSafe's. A completions engine token (`openai`, "
            "`openai-responses`, `openai-compatible`, `claude`, "
            "`google-gemini`, `bedrock`) classifies through that engine's "
            "structured output. Omit it for the deployment's classifier: the "
            "`classifier` section of its models document, else "
            "`openai-decisions` when it holds an OpenAI key."
        ),
    )
    model: str | None = Field(
        default=None,
        max_length=200,
        description="Model name; omit to use the engine's default model.",
    )
    text: str = Field(
        min_length=1,
        max_length=MAX_PROMPT_CHARS,
        description=(
            "The input to classify. The engine reads at most "
            "`max_input_chars` of it (see GET /v1/classify/capabilities): "
            "longer text is cut to its head and tail."
        ),
    )
    request_timeout_seconds: float | None = Field(
        default=None, gt=0, description=REQUEST_TIMEOUT_DESCRIPTION
    )


class ClassifyChoiceRequest(ClassifyRequest):
    """Pick one of the given options for the text."""

    choices: list[ClassificationChoice] = Field(
        min_length=2,
        max_length=MAX_CLASSIFICATION_OPTIONS,
        description=(
            "Two or more options with distinct values. An engine can allow "
            "fewer than this route does: see `max_choices` on GET "
            "/v1/classify/capabilities."
        ),
    )
    instructions: str | None = Field(
        default=None,
        max_length=MAX_SYSTEM_PROMPT_CHARS,
        description="Optional guidance on how to choose.",
    )


class ClassifyPredicateRequest(ClassifyRequest):
    """Say how likely it is that a condition holds for the text."""

    instructions: str = Field(
        min_length=1,
        max_length=MAX_SYSTEM_PROMPT_CHARS,
        description="The condition, as a yes or no question about the text.",
    )


class ClassifyScoreRequest(ClassifyRequest):
    """Place the text on an ordered scale."""

    levels: list[ClassificationLevel] = Field(
        min_length=2,
        max_length=MAX_CLASSIFICATION_OPTIONS,
        description="Two or more levels with distinct labels, lowest first.",
    )
    instructions: str | None = Field(
        default=None,
        max_length=MAX_SYSTEM_PROMPT_CHARS,
        description="Optional guidance on how to rate.",
    )


class ClassificationResponse(MediaOutcome):
    """What the classifier decided, and what the call cost."""

    question_type: Literal["choice", "predicate", "score"]
    choice: str | None = Field(
        default=None,
        description=(
            "The option picked, or for a score question the level picked. "
            "Null for a predicate question and when the classifier refused."
        ),
    )
    probability: float | None = Field(
        default=None,
        description="Predicate questions: the probability that the condition holds.",
    )
    score: float | None = Field(
        default=None,
        description=(
            "Score questions: the position on the scale from 0 (the first "
            "level) to 1 (the last)."
        ),
    )
    confidence: float | None = Field(
        default=None,
        description="The classifier's confidence in its answer, when it reports one.",
    )
    probabilities: dict[str, float] | None = Field(
        default=None,
        description=(
            "The probability of each option or level, when the classifier "
            "reports them."
        ),
    )
    refused: bool = Field(
        default=False,
        description=(
            "True when the classifier declined to answer. The call succeeded "
            "and may have been billed; `choice`, `probability` and `score` "
            "are null."
        ),
    )
    raw_text: str = Field(
        default="",
        description=(
            "The provider's text behind the answer, for debugging. Do not "
            "parse it: its form differs by engine."
        ),
    )
    usage: TokenUsage
    token_source: str = Field(
        description=(
            "Where the token counts came from: `provider`, `estimated`, or "
            "`none` when the call could not be metered."
        )
    )
    engine: str | None = Field(
        default=None, description="The engine that served the call."
    )
    model: str | None = Field(
        default=None, description="The model that served the call."
    )
    latency_ms: float = Field(description="How long the provider call took.")
    cache_hit: bool = Field(
        default=False,
        description="True when the response cache answered and no provider was called.",
    )
    usd_saved: str | None = Field(
        default=None,
        description="On a cache hit, what the original call cost in USD.",
    )


class ClassifierCapabilitiesResponse(BaseModel):
    """What a classification engine and model can answer."""

    engine: str | None = Field(description="The engine described.")
    model: str | None = Field(description="The model described.")
    supports_choice: bool = Field(description="Answers POST /v1/classify/choice.")
    supports_predicate: bool = Field(description="Answers POST /v1/classify/predicate.")
    supports_score: bool = Field(description="Answers POST /v1/classify/score.")
    supports_images: bool = Field(
        description=(
            "Whether the engine reads images beside text. No engine does "
            "today, and the classify routes take text only."
        )
    )
    max_choices: int | None = Field(
        default=None,
        description="The most options one choice question may offer; null for no limit.",
    )
    max_input_chars: int | None = Field(
        default=None,
        description=(
            "The characters the engine reads. Longer text is cut to its "
            "first two thirds and last third of this many. Null for no cap."
        ),
    )
    pricing: ModelPricing | None = Field(
        default=None, description="The rates a call is priced at, when known."
    )
