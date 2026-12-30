# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``openai-responses`` adapter: the OpenAI Responses API, through the ``openai`` SDK.

It serves OpenAI, Azure OpenAI's v1 endpoint and compatible servers that
speak the Responses API (such as vLLM). ``OpenAIResponsesSettings`` is its
config schema.

How turns map onto the Responses API (every turn becomes items of ``input``;
the top-level ``instructions`` field can't keep instructions in place):

- ``Instructions`` become a ``developer`` (or ``system``) message in place.
- An ``Input`` becomes items in the order of its parts: a
  ``function_call_output`` for each tool result (with ``input_text``,
  ``input_image`` and ``input_file`` parts when it holds media), and a
  ``user`` message for each run of other parts.
- Images map to ``input_image`` and PDFs to ``input_file`` (inline or a link);
  the API takes no audio or video.
- An ``Output`` of this adapter goes back as the exact items the API returned
  (each part's ``native``), reasoning with its encrypted content; parts
  written elsewhere are rebuilt, and reasoning without its item is left out.
  With ``store`` off (the default), encrypted reasoning is asked for when the
  model reasons (``_reasons``) or the request sends reasoning back.
- ``CacheBoundary`` sends nothing, unless ``prompt_cache_options`` asks for
  ``explicit`` mode: then the input content part before each of the last four
  boundaries gets a ``prompt_cache_breakpoint``.
- An ``output_type`` is asked for as ``text_format`` says (``json_schema``,
  ``json_object``, or unset: only an instruction with the schema). Without
  ``json_schema`` the instruction ends the last user input (a new user
  message when the input ends otherwise), not a trailing ``developer``
  message, which some servers take only at the start. The answer
  is the text of the ``final_answer`` messages, else of those that are not
  ``commentary``.
- With ``image_generation`` set, the API's built-in tool is sent, and each
  ``image_generation_call`` becomes an ``Image`` part and an empty ``Text``
  part holding the item, which goes back with that image. A request with
  ``tool_use="must_not"`` uses no tool, the built-in one included: beside
  the request's tools it goes with ``tool_choice`` ``"none"``, without
  them it is left out.

What fails: content the API can't take is ``BadRequest`` before sending. A
reply cut off at ``max_output_tokens`` raises ``OutputLimit``; a
``content_filter`` stop or a refusal raises ``Refused``, both with the partial
response; another incomplete reply is ``BadRequest``. An answer that does not
fit the ``output_type`` raises ``InvalidOutput`` with the response. A reply that is not a
response (a body that is not JSON, or JSON that is not an object) is
``BadRequest``. A ``failed`` response and SDK and HTTP errors map to
``ModelError`` subclasses. Other exceptions are bugs and propagate.

The config schema names the request fields an entry may set as the API does
(``ResponsesRequestFields``: ``temperature``, ``reasoning: {summary, context,
mode}``, ``text: {verbosity}``, ``store``, ``extra_body``...).
``reasoning_level`` is sent as ``reasoning.effort``, unless
``reasoning_settings`` has request fields for that level;
``max_output_tokens`` is sent as is. The adapter merges what it derives
(``text.format``, ``reasoning.effort``, ``include``) into those fields.
A chosen level's fields replace the entry's (``effective_settings``), and the
adapter reads only those settings.

The client: SDK retries are off (the ``LLM`` class is the only retry owner);
HTTP clients passed in are borrowed and never closed, so adapters can share a
connection pool (``connection_options`` builds the SDK's default pair).
``prompt_cache_key`` goes with every request: the request's ``cache_key``
(its conversation), else the setting, else a random key per adapter instance. ``cost_usd`` is read from the usage path
``cost_field`` names; unset, the cost is unknown.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, ClassVar, Literal

import httpx
import openai
from openai.types.responses import Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from nooa._immutable_json import json_containers
from nooa.llm.adapter import LLMAdapterBase
from nooa.llm.adapters._shared import (
    RejectedMedia,
    StandardSettings,
    add_input_text,
    check_extra_fields,
    check_standard_settings,
    check_tool_name,
    context_exceeded,
    effective_settings,
    has_media,
    image_error,
    invalid_output,
    json_instruction,
    keep_last_breakpoints,
    merge_fields,
    plain_call_id,
    read_api_key,
    refuse_https_downgrade,
    request_fields,
    retry_after,
    should_not_retry,
    stated_media_limit,
    strip_fence,
    tool_schema,
    usage_count,
)
from nooa.llm.capabilities import Capabilities, normalized_mime
from nooa.llm.errors import (
    AuthError,
    BadRequest,
    CallTimeout,
    ConfigError,
    ContextExceeded,
    MediaLimit,
    MediaRejected,
    ModelError,
    OutputLimit,
    RateLimited,
    Refused,
    Transient,
)
from nooa.llm.types import (
    CacheBoundary,
    Content,
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    OutputPart,
    Reasoning,
    Text,
    Tool,
    ToolCall,
    ToolResult,
)
from nooa.media import Audio, File, Image, Media, Video

__all__ = [
    "OpenAIResponsesAdapter",
    "OpenAIResponsesSettings",
    "ResponsesReasoning",
    "ResponsesRequestFields",
    "ResponsesText",
    "connection_options",
]

ADAPTER_NAME = "openai-responses"
_PDF = "application/pdf"
_MAX_CACHE_BREAKPOINTS = 4
"""The most explicit ``prompt_cache_breakpoint`` marks the API takes per request."""
_IMAGE_DETAILS = frozenset({"auto", "low", "high", "original"})
_IMAGE_TYPES = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}
_ENCRYPTED_REASONING = "reasoning.encrypted_content"
_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_ANSWER_FIELD = "value"
"""The property a non-object answer is wrapped in, so the schema's root is an object."""


class ResponsesReasoning(BaseModel):
    """The request's ``reasoning`` object; ``effort`` comes from ``reasoning_level``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: Literal["auto", "concise", "detailed"] | None = Field(
        default=None, description="Ask for a readable summary of the reasoning"
    )
    context: Literal["auto", "current_turn", "all_turns"] | None = Field(
        default=None, description="Which earlier reasoning items the model sees on later turns"
    )
    mode: str | None = Field(
        default=None, min_length=1, description="Reasoning execution mode, such as standard or pro"
    )


class ResponsesText(BaseModel):
    """The request's ``text`` object; ``format`` comes from the request's output type."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verbosity: Literal["low", "medium", "high"] | None = None


class PromptCacheOptions(BaseModel):
    """The request's ``prompt_cache_options``.

    ``mode`` ``explicit`` turns OpenAI's own (implicit) breakpoint off; the
    adapter then marks the input content part before each ``CacheBoundary``.
    Fields left ``None`` are not sent.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["implicit", "explicit"] | None = None
    ttl: Literal["30m"] | None = None


class ResponsesRequestFields(BaseModel):
    """The Responses API request fields an entry may set, named as the API names them.

    A field left ``None`` is not sent, so the server's default applies.
    ``store`` is always sent: off, earlier reasoning goes back encrypted.
    ``prompt_cache_retention`` is deprecated by the API in favour of
    ``prompt_cache_options.ttl``; it is the only way to ask for 24-hour
    retention. ``extra_body`` holds other request fields, sent as given; it
    may not name a field the adapter sets itself.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    reasoning: ResponsesReasoning | None = None
    text: ResponsesText | None = None
    store: bool = Field(
        default=False,
        description="Let the server keep responses; off, earlier reasoning is sent back encrypted",
    )
    truncation: Literal["auto", "disabled"] | None = None
    service_tier: Literal["auto", "default", "flex", "scale", "priority", "fast"] | None = None
    prompt_cache_options: PromptCacheOptions | None = Field(
        default=None,
        description="Prompt caching options; mode explicit marks each CacheBoundary",
    )
    prompt_cache_retention: Literal["in_memory", "24h"] | None = None
    safety_identifier: str | None = Field(default=None, min_length=1)
    metadata: dict[str, str] | None = None
    extra_body: dict[str, Any] | None = None


class OpenAIResponsesSettings(StandardSettings, ResponsesRequestFields):
    """The ``openai-responses`` config schema: the settings of one entry, in OpenAI's terms.

    The request fields (``ResponsesRequestFields``), the reasoning level and
    the reply ceiling are fixed here, when the LLM is loaded; a request never
    changes them. ``reasoning_settings`` maps a reasoning level to the
    request fields it sends instead of ``reasoning.effort``.

    ``text_format`` is how an ``output_type`` is asked for: ``json_schema``
    (a strict schema where the schema allows it), ``json_object``, or unset
    (only an instruction with the schema). ``image_generation`` holds the
    options of the API's ``image_generation`` tool (``{}`` for its defaults);
    set, the model may generate images.

    The endpoint and its client (``base_url``, ``api_key_env``,
    ``organization``, ``project``, ``timeout``, ``default_headers``,
    ``cache_key_header``) are not request fields, so a reasoning level can't
    change them. Without ``api_key_env`` the SDK gets a fixed placeholder
    key; ``timeout`` defaults to 600 seconds. ``cost_field`` is the dotted
    path of the cost in the reply's usage; unset, the cost is unknown.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1, description="Model name the server knows")
    base_url: str = Field(default=_DEFAULT_BASE_URL, min_length=1)
    api_key_env: str | None = Field(
        default="OPENAI_API_KEY",
        description="Environment variable holding the API key; None for servers without keys",
    )
    organization: str | None = None
    project: str | None = None
    timeout: float = Field(default=600.0, gt=0, description="Seconds per request")
    default_headers: dict[str, str] = Field(default_factory=dict)
    cache_key_header: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "HTTP header that also carries the prompt cache key, for routers that "
            "keep one key's requests on one server; unset: not sent"
        ),
    )
    cost_field: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Dotted path into the reply's usage object of the cost in USD, such as "
            "'cost' or 'cost_details.upstream_inference_cost'; an endpoint-specific "
            "extra that Connect writes. Unset: the cost is unknown"
        ),
    )
    reasoning_settings: dict[str, ResponsesRequestFields] = Field(
        default_factory=dict,
        description="Request fields to send per reasoning level, instead of reasoning.effort",
    )
    instruction_role: Literal["developer", "system"] = "developer"
    parallel_tool_calls: bool | None = None
    prompt_cache_key: str | None = Field(
        default=None,
        min_length=1,
        description="Groups requests for prompt caching when the request has no cache_key; "
        "unset, each adapter makes its own",
    )
    text_format: Literal["json_schema", "json_object"] | None = Field(
        default=None, description="How an output type is asked for; unset, by instruction only"
    )
    image_generation: dict[str, Any] | None = Field(
        default=None,
        description="Options of the image_generation tool; set, the model may generate images",
    )

    @field_validator("base_url")
    @classmethod
    def _strip_slash(cls, value: str) -> str:
        return value.rstrip("/")


_OWNED_FIELDS = frozenset(
    {
        *ResponsesRequestFields.model_fields,
        "max_output_tokens",
        "model",
        "input",
        "instructions",
        "previous_response_id",
        "conversation",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "include",
        "prompt_cache_key",
        "stream",
        "stream_options",
        "background",
        "context_management",
    }
    - {"extra_body"}
)
"""The request fields the adapter sets itself, that would change the
conversation it sends (``instructions``, ``previous_response_id``,
``conversation``, ``context_management``) or that start a background job
(``background``), whose reply this adapter can't take; ``extra_body`` may not
name them."""


class OpenAIResponsesAdapter(LLMAdapterBase):
    """Adapter for the OpenAI Responses API; see the module docstring.

    Building it checks the capabilities (the API key is read at each request,
    and the SDK clients are built at the first one): what this
    adapter can't serve (audio or video input, media output other than the
    images ``image_generation`` makes) is a ``ConfigError``. ``http_client``
    and ``sync_http_client`` are borrowed, for shared connection pools and tests.
    """

    connection_settings: ClassVar[tuple[str, ...]] = (
        "api_key_env",
        "organization",
        "project",
        "default_headers",
    )
    """Settings whose values give a load its own connections and limiter key."""

    def __init__(
        self,
        settings: OpenAIResponsesSettings,
        capabilities: Capabilities,
        *,
        http_client: httpx.AsyncClient | None = None,
        sync_http_client: httpx.Client | None = None,
    ) -> None:
        check_standard_settings(ADAPTER_NAME, settings, capabilities)
        # the adapter reads only the effective settings: the chosen level's
        # request fields in place of the entry's
        settings = effective_settings(ADAPTER_NAME, settings)
        _check_capabilities(capabilities, settings)
        for fields in (settings, *settings.reasoning_settings.values()):
            check_extra_fields(ADAPTER_NAME, "extra_body", fields.extra_body or {}, _OWNED_FIELDS)
        self.settings = settings
        self.capabilities = capabilities
        self._rejected = RejectedMedia()  # the attachments this model refused
        self.max_output_tokens = settings.max_output_tokens  # the ceiling sent, as it is
        self._options = _sdk_options(settings)
        # The SDK's own clients would follow a redirect from https to http with every header.
        if http_client is None:
            http_client = refuse_https_downgrade(openai.DefaultAsyncHttpxClient())
        if sync_http_client is None:
            sync_http_client = refuse_https_downgrade(openai.DefaultHttpxClient())
        self._http_client = http_client
        self._sync_http_client = sync_http_client
        # the SDK clients: each built at its first request, with the key read then
        self._client: openai.AsyncOpenAI | None = None
        self._sync_client: openai.OpenAI | None = None
        self._prompt_cache_key = settings.prompt_cache_key or uuid.uuid4().hex

    def _cache_key(self, request: LLMRequest) -> str:
        """The prompt cache key: the request's conversation, else the setting or a random key."""
        return request.cache_key or self._prompt_cache_key

    def send(self, request: LLMRequest) -> LLMResponse:
        """Send ``request``; a refused attachment is left out and the call made once more."""
        self._build_sync_client()
        return self._rejected.send(request, self._calibrating(self._send_once))

    async def asend(self, request: LLMRequest) -> LLMResponse:
        """Async twin of ``send``."""
        self._build_client()
        return await self._rejected.asend(request, self._acalibrating(self._asend_once))

    def _build_sync_client(self) -> None:
        """Build the sync SDK client at the first request; an unset key variable raises ``ConfigError``."""
        if self._sync_client is None:
            self._sync_client = openai.OpenAI(
                api_key=self._key(), **self._options, http_client=self._sync_http_client
            )

    def _build_client(self) -> None:
        """Async twin of ``_build_sync_client``."""
        if self._client is None:
            self._client = openai.AsyncOpenAI(
                api_key=self._key(), **self._options, http_client=self._http_client
            )

    def _key(self) -> str:
        """The API key; without a key variable the SDK gets a placeholder."""
        return read_api_key(ADAPTER_NAME, self.settings.api_key_env) or "no-key"

    def _send_once(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` as one Responses API call."""
        assert self._sync_client is not None  # built by send
        body, wrapped = self._body(request)
        with _sdk_errors(request):
            response = self._sync_client.responses.create(**body)
        return self._response(request, response, wrapped)

    async def _asend_once(self, request: LLMRequest) -> LLMResponse:
        """Async twin of ``_send_once``."""
        assert self._client is not None  # built by asend
        body, wrapped = self._body(request)
        with _sdk_errors(request):
            response = await self._client.responses.create(**body)
        return self._response(request, response, wrapped)

    # ---- request ----

    def _body(self, request: LLMRequest) -> tuple[dict[str, Any], bool]:
        """The keyword arguments of ``responses.create``, and whether the answer is wrapped."""
        settings = self.settings
        items: list[dict[str, Any]] = []
        options = settings.prompt_cache_options
        explicit_cache = options is not None and options.mode == "explicit"
        marks: list[dict[str, Any]] = []
        wire_ids = _wire_call_ids(request)
        for turn in request.turns:
            if isinstance(turn, Instructions):
                items.append(_message(settings.instruction_role, turn.text))
            elif isinstance(turn, Input):
                items.extend(_input_items(turn, wire_ids))
            elif isinstance(turn, Output):
                items.extend(_output_items(turn, settings.store))
            elif isinstance(turn, CacheBoundary) and explicit_cache:
                _add_mark(marks, _mark_cache_breakpoint(items))
            # otherwise OpenAI caches prompt prefixes on its own
        keep_last_breakpoints(marks, "prompt_cache_breakpoint", _MAX_CACHE_BREAKPOINTS)
        body: dict[str, Any] = {
            "model": settings.model,
            "input": items,
            **request_fields(settings, ResponsesRequestFields),
        }
        tools = [_tool(tool) for tool in request.tools]
        # must_not means no tool, the built-in one too: without request tools
        # it is left out, beside them tool_choice "none" covers it
        if settings.image_generation is not None and (tools or request.tool_use != "must_not"):
            tools.append({**settings.image_generation, "type": "image_generation"})
        if tools:
            body["tools"] = tools
            merge_fields(body, {"parallel_tool_calls": settings.parallel_tool_calls})
            if request.tool_use == "must_not":
                body["tool_choice"] = "none"
        text: dict[str, Any] = {}
        wrapped = False
        if request.output_type is not None:
            wrapped = self._structured_output(request.output_type, body, text)
        level = settings.reasoning_level
        effort = None if level is None or level in settings.reasoning_settings else level
        replays_reasoning = any(item.get("type") == "reasoning" for item in items)
        encrypted = not body["store"] and (self._reasons() or replays_reasoning)
        merge_fields(
            body,
            {
                "text": text or None,
                "reasoning": {"effort": effort} if effort is not None else None,
                "max_output_tokens": settings.max_output_tokens,
                "include": [_ENCRYPTED_REASONING] if encrypted else None,
                "prompt_cache_key": self._cache_key(request),
            },
        )
        if headers := _request_headers(settings, self._cache_key(request)):
            body["extra_headers"] = headers
        return body, wrapped

    def _reasons(self) -> bool:
        """Whether the model reasons: its capabilities list reasoning levels.

        Only then is encrypted reasoning asked for, as OpenAI rejects that
        request on models that don't reason.
        """
        return bool(self.capabilities.reasoning_levels)

    def _structured_output(
        self, output_type: type[BaseModel], body: dict[str, Any], text: dict[str, Any]
    ) -> bool:
        """Ask for ``output_type`` in ``text``; whether its schema is wrapped in an object."""
        output_format = self.settings.text_format
        schema, wrapped = _output_schema(output_type, output_format)
        if output_format == "json_schema":
            text["format"] = {"type": "json_schema", **_json_schema_format(output_type, schema)}
            return wrapped
        if output_format == "json_object":
            text["format"] = {"type": "json_object"}
        add_input_text(body["input"], json_instruction(schema))
        return wrapped

    # ---- response ----

    def _response(self, request: LLMRequest, response: Any, wrapped: bool) -> LLMResponse:
        """The response for ``response``: parsed, or the failure it stands for."""
        if not isinstance(response, Response):
            raise BadRequest(
                f"{ADAPTER_NAME}: invalid reply: expected a Response object, "
                f"got {type(response).__name__}"
            )
        status = response.status
        if status == "failed":
            raise _response_failure(response.error)
        if response.output is None:  # the SDK does not check the reply's shape
            raise BadRequest(f"{ADAPTER_NAME}: invalid reply: it has no output")
        parts: list[OutputPart] = []
        answer: list[tuple[str | None, str]] = []
        refusal = ""
        calls = 0
        for item in response.output:
            kind = item.type
            if kind == "message":
                text, item_refusal = _message_text(item)
                answer.append((item.phase, text))
                refusal = refusal or item_refusal
                parts.append(Text(text=text or item_refusal, native=_native(item)))
            elif kind == "function_call":
                parts.append(
                    ToolCall(
                        # the full id stays in ``native`` for this model's replay
                        id=plain_call_id(item.call_id) or item.call_id,
                        name=item.name,
                        arguments=item.arguments,
                        native=_native(item),
                    )
                )
                calls += 1
            elif kind == "reasoning":
                parts.append(Reasoning(text=_reasoning_text(item), native=_native(item)))
            elif kind == "image_generation_call":
                parts.extend(self._image_parts(item))
            # other items are built-in tools this adapter never asks for
        result = LLMResponse(
            output=Output(parts=tuple(parts)),
            raw_response=response,
            usage=_usage(response.usage, self.settings.cost_field),
            model_name=response.model or self.settings.model,
        )
        reason = _incomplete_reason(response)
        if status == "incomplete" and reason not in ("max_output_tokens", "content_filter"):
            raise BadRequest(f"{ADAPTER_NAME}: the reply is incomplete (reason: {reason})")
        return _finish(
            request,
            result,
            reason=reason,
            refusal=refusal,
            has_calls=calls > 0,
            answer=_answer_text(answer),
            wrapped=wrapped,
        )

    def _image_parts(self, item: Any) -> list[OutputPart]:
        """The ``Image`` of an ``image_generation_call`` item and the item without its image.

        An item without its image (an incomplete reply) is left out.
        """
        data = item.result
        if not data:
            return []
        output_format = getattr(item, "output_format", None)
        if output_format not in _IMAGE_TYPES:
            output_format = (self.settings.image_generation or {}).get("output_format", "png")
        media_type = _IMAGE_TYPES.get(str(output_format), "image/png")
        native = _native(item)
        native.pop("result", None)
        return [
            Image(data_url=f"data:{media_type};base64,{data}", media_type=media_type),
            Text(text="", native=native),
        ]


# ---- client ----


def _sdk_options(settings: OpenAIResponsesSettings) -> dict[str, Any]:
    """The SDK client options for ``settings`` but the API key, without SDK retries.

    SDK retries are off: the ``LLM`` class is the only retry owner. The key
    is read at each request; the SDK clients are built at the first one, with
    the HTTP clients passed in, which are borrowed and never closed (else the
    adapter's own, which refuse a redirect from https to http).
    """
    return {
        "organization": settings.organization,
        "project": settings.project,
        "base_url": settings.base_url,
        "max_retries": 0,
        "default_headers": settings.default_headers or None,
        "timeout": settings.timeout,
    }


def connection_options() -> dict[str, Any]:
    """A new pair of the SDK's default HTTP clients, as adapter options.

    Adapters given the pair share its connection pool and never close it;
    whoever builds the pair closes it.
    """
    return {
        "http_client": refuse_https_downgrade(openai.DefaultAsyncHttpxClient()),
        "sync_http_client": refuse_https_downgrade(openai.DefaultHttpxClient()),
    }


def _request_headers(settings: OpenAIResponsesSettings, prompt_cache_key: str) -> dict[str, Any]:
    """The ``extra_headers`` of each request.

    ``cache_key_header``, unless ``default_headers`` sets it (in any case),
    carries the prompt cache key.
    """
    header = settings.cache_key_header
    if header is None or header.lower() in {h.lower() for h in settings.default_headers}:
        return {}
    return {header: prompt_cache_key}


# ---- capabilities ----


def _check_capabilities(capabilities: Capabilities, settings: OpenAIResponsesSettings) -> None:
    """Raise ``ConfigError`` when ``capabilities`` list something this adapter can't serve."""
    problems = []
    for key in capabilities.media_input:
        if key.startswith("image/") or key == _PDF:
            continue
        problems.append(f"{key} (the API takes images and PDFs only)")
    other = [key for key in capabilities.media_output if not key.startswith("image/")]
    if other:
        problems.append(f"{', '.join(other)} output (the API produces images only)")
    if capabilities.produces("image") and settings.image_generation is None:
        problems.append("image output without the image_generation setting")
    if settings.image_generation is not None:
        output_format = str(settings.image_generation.get("output_format", "png"))
        produced = _IMAGE_TYPES.get(output_format)
        wrong = [
            key
            for key in capabilities.media_output
            if key.startswith("image/") and key != "image/*" and normalized_mime(key) != produced
        ]
        if wrong:
            problems.append(
                f"{', '.join(wrong)} output (the image format {output_format} produces "
                f"{produced or 'another type'})"
            )
    if problems:
        raise ConfigError(
            f"{ADAPTER_NAME} can't send what the capabilities list: {'; '.join(problems)}"
        )


# ---- request helpers ----


def _message(role: str, text: str) -> dict[str, Any]:
    return {"type": "message", "role": role, "content": text}


def _wire_call_ids(request: LLMRequest) -> dict[str, str]:
    """The ``call_id`` each earlier call went out with, where it differs from the call's id.

    A call keeps its own item in ``native``; that item can hold the id as the
    server wrote it (a Gemini signature appended by a proxy, see
    ``plain_call_id``). The call's output must name the same ``call_id``.
    """
    wire_ids: dict[str, str] = {}
    for turn in request.turns:
        if not isinstance(turn, Output):
            continue
        for part in turn.parts:
            if isinstance(part, ToolCall) and isinstance(part.native, Mapping):
                call_id = part.native.get("call_id")
                if isinstance(call_id, str) and call_id != part.id:
                    wire_ids[part.id] = call_id
    return wire_ids


def _input_items(turn: Input, wire_ids: Mapping[str, str]) -> list[dict[str, Any]]:
    """Items for an input, in order: tool outputs, and user messages for the rest."""
    items: list[dict[str, Any]] = []
    user: list[dict[str, Any]] = []
    for part in turn.parts:
        if not isinstance(part, ToolResult):
            user.append(_content_part(part))
            continue
        if user:
            items.append({"type": "message", "role": "user", "content": user})
            user = []
        output: Any = part.content
        if not isinstance(output, str):
            if all(isinstance(item, str) for item in output):
                output = "\n".join(output)
            else:
                output = [_content_part(item) for item in output]
        items.append(
            {
                "type": "function_call_output",
                "call_id": wire_ids.get(part.tool_call_id, part.tool_call_id),
                "output": output,
            }
        )
    if user:
        items.append({"type": "message", "role": "user", "content": user})
    return items


def _content_part(item: Content) -> dict[str, Any]:
    """One input content part for a text or media item."""
    if isinstance(item, str):
        return {"type": "input_text", "text": item}
    inline = item.data_url[:5].lower() == "data:"
    if isinstance(item, Image):
        detail = item.vendor_metadata.get("detail")
        return {
            "type": "input_image",
            "image_url": item.data_url,
            "detail": detail if isinstance(detail, str) and detail in _IMAGE_DETAILS else "auto",
        }
    if isinstance(item, File) and normalized_mime(item.media_type) == _PDF:
        if not inline:
            return {"type": "input_file", "file_url": item.data_url}
        filename = str(item.vendor_metadata.get("filename") or "document.pdf")
        return {"type": "input_file", "filename": filename, "file_data": item.data_url}
    if isinstance(item, (Audio, Video)):
        raise _unsendable(item, "the API takes no audio or video input")
    raise _unsendable(item, "the API takes no such content")


def _output_items(turn: Output, store: bool) -> list[dict[str, Any]]:
    """The items of an earlier output: each part's own item when it has one.

    With ``store`` off, a reasoning item without its encrypted content is left
    out: the API could only look it up among stored responses, and fails.
    """
    items: list[dict[str, Any]] = []
    image: Image | None = None
    for part in turn.parts:
        if isinstance(part, (Image, Audio, Video)):
            image = part if isinstance(part, Image) else None
            continue  # an image goes back inside the image_generation_call item after it
        if part.native is not None:
            item = json_containers(part.native)
            if not store and item.get("type") == "reasoning" and not item.get("encrypted_content"):
                continue
            if item.get("type") == "image_generation_call":
                if image is None:
                    continue  # the item can't go back without its image
                item["result"] = image.data_url.partition(",")[2]
            items.append(item)
        elif isinstance(part, Text):
            if part.text:
                items.append(_message("assistant", part.text))
        elif isinstance(part, ToolCall):
            items.append(
                {
                    "type": "function_call",
                    "call_id": part.id,
                    "name": part.name,
                    "arguments": part.arguments,
                }
            )
        # reasoning without its item can't be sent back
        image = None
    return items


def _unsendable(item: Media, reason: str) -> ModelError:
    """``BadRequest`` for a media item the API can't take."""
    # type and media type only: the item's repr reads its data, which may be malformed
    return BadRequest(
        f"{ADAPTER_NAME} can't send {type(item).__name__} {item.media_type}: {reason}"
    )


def _add_mark(marks: list[dict[str, Any]], part: dict[str, Any] | None) -> None:
    """Add a part that got a cache breakpoint to ``marks``, once."""
    if part is not None and all(part is not mark for mark in marks):
        marks.append(part)


_BREAKPOINT_PARTS = frozenset({"input_text", "input_image", "input_file"})


def _mark_cache_breakpoint(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Put an explicit ``prompt_cache_breakpoint`` on the last input content part of ``items``.

    Only input content takes the mark (not assistant output). Text content
    becomes one ``input_text`` part, so it can carry the mark. Returns the
    marked part, or ``None``.
    """
    for item in reversed(items):
        if item.get("type") == "function_call_output":
            key = "output"
        elif item.get("type") == "message" and item.get("role") != "assistant":
            key = "content"
        else:
            continue
        content = item.get(key)
        if isinstance(content, str) and content:
            content = item[key] = [{"type": "input_text", "text": content}]
        if not isinstance(content, list):
            continue
        for part in reversed(content):
            if isinstance(part, dict) and part.get("type") in _BREAKPOINT_PARTS:
                part["prompt_cache_breakpoint"] = {"mode": "explicit"}
                return part
    return None


def _tool(tool: Tool) -> dict[str, Any]:
    check_tool_name(ADAPTER_NAME, tool.name)
    schema = tool_schema(tool)
    strict = _strict_schema(schema)
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": strict if strict is not None else schema,
        "strict": strict is not None,
    }


# ---- JSON schemas ----


def _output_schema(
    output_type: type[BaseModel], output_format: str | None
) -> tuple[dict[str, Any], bool]:
    """The schema to ask for ``output_type`` with, and whether it is wrapped.

    Both formats take an object root only, so with a format a type whose
    schema is not an object is asked for inside one (``_wrapped_schema``).
    """
    schema = output_type.model_json_schema()
    wrapped = _wrapped_schema(schema) if output_format is not None else None
    return (wrapped or schema), wrapped is not None


def _json_schema_format(output_type: type[BaseModel], schema: dict[str, Any]) -> dict[str, Any]:
    """The name, schema and strict flag of a ``json_schema`` format: strict when it can be."""
    strict = _strict_schema(schema)
    return {
        "name": _schema_name(output_type),
        "schema": strict if strict is not None else schema,
        "strict": strict is not None,
    }


def _schema_name(output_type: type[BaseModel]) -> str:
    """The output type's name, cut to what OpenAI takes as a schema name (``[A-Za-z0-9_-]{1,64}``)."""
    name = re.sub(r"[^A-Za-z0-9_-]", "_", output_type.__name__)[:64]
    return name or "answer"


def _wrapped_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
    """``schema`` as the ``value`` property of an object, or ``None`` when its root is one.

    OpenAI's response formats (``json_schema``, strict or not, and
    ``json_object``) take an object at the root only, so an output type whose
    schema is a list or a union (a ``RootModel``) is asked for inside an
    object; ``_unwrapped_answer`` takes the answer back out. ``$defs`` move to
    the new root, so ``$ref`` paths still point to them.
    """
    if schema.get("type") == "object" and "anyOf" not in schema:
        return None
    inner = dict(schema)
    defs: dict[str, Any] = {key: inner.pop(key) for key in ("$defs", "definitions") if key in inner}
    return {
        "type": "object",
        "properties": {_ANSWER_FIELD: inner},
        "required": [_ANSWER_FIELD],
        "additionalProperties": False,
        **defs,
    }


def _unwrapped_answer(text: str) -> str:
    """The JSON of the ``value`` in an answer to a ``_wrapped_schema``; else ``text`` as it is.

    An answer that is not such an object is returned unchanged, so validating
    it into the output type fails as any other answer that does not fit.
    """
    try:
        answer = json.loads(text)
    except ValueError:
        return text
    if isinstance(answer, dict) and set(answer) == {_ANSWER_FIELD}:
        return json.dumps(answer[_ANSWER_FIELD])
    return text


class _NotStrict(Exception):
    """The schema can't be sent in strict mode."""


# A strict schema needs one of these: a type, or what stands for one.
_TYPED_KEYWORDS = frozenset({"type", "anyOf", "$ref", "enum", "const"})
_UNWALKED_KEYWORDS = frozenset(
    {
        "oneOf",
        "not",
        "if",
        "then",
        "else",
        "discriminator",
        "prefixItems",
        "additionalItems",
        "contains",
        "patternProperties",
        "propertyNames",
        "dependentSchemas",
        "dependencies",
        "unevaluatedProperties",
        "unevaluatedItems",
    }
)
"""Keywords that hold schemas the walk does not visit; a schema with one is not strict."""


def _strict_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
    """``schema`` made fit for strict mode, or ``None`` when it can't be.

    Strict mode is OpenAI's (structured outputs and strict function tools).
    It needs every object to list all its properties as required and to
    forbid others. Like the openai SDK's own conversion, this walks only
    the schema's keywords (``$defs``, ``properties``, ``items``, ``anyOf``,
    ``allOf``), sets ``additionalProperties: false`` on nodes of type
    ``object``, drops ``null`` defaults and replaces a ``$ref`` that has other
    keys beside it (a nested model with a description, or the root of a
    recursive model) with the schema it points to. Unlike the SDK it does not
    make optional fields required, which would change the type: a schema with
    optional fields or open objects (such as ``dict`` fields), or a ``$ref``
    with other keys inside the schema it points to, is sent as it is,
    without strict mode. So is a schema with a keyword the walk does not
    visit (``oneOf`` and ``discriminator`` of a discriminated union,
    ``prefixItems`` of a tuple, ``not``, ``if``/``then``/``else``,
    ``patternProperties`` and the like), since its subschemas would stay
    unchecked. So is a schema with a node that has no type (an ``Any`` field gives ``{}``). So is a schema whose root is not an object (a list or a
    union), an ``allOf`` with more than one schema, and a one-schema ``allOf``
    whose keys differ from the same keys beside it (merging them would drop a
    constraint). Plain ``$ref`` nodes are kept, so recursive models stay strict.
    """
    root = json.loads(json.dumps(schema))  # a deep copy; the walk changes it in place
    try:
        strict = _strict_node(root, root, ())
    except _NotStrict:
        return None
    if strict.get("type") != "object" or "anyOf" in strict:
        return None  # strict mode needs an object at the root, not a list or a union
    return strict


def _strict_node(
    node: Any, root: dict[str, Any], expanding: tuple[str, ...], typed: bool = True
) -> dict[str, Any]:
    # ``typed=False``: an ``allOf`` branch, merged into a node that has the type.
    if not isinstance(node, dict):
        raise _NotStrict("a schema that is not an object")
    unwalked = _UNWALKED_KEYWORDS.intersection(node)
    if unwalked:
        raise _NotStrict(f"keywords the walk does not visit: {sorted(unwalked)}")
    for keyword in ("$defs", "definitions"):
        defs = node.get(keyword)
        if isinstance(defs, dict):
            for name, sub in defs.items():
                defs[name] = _strict_node(sub, root, expanding)
    ref = node.get("$ref")
    if isinstance(ref, str) and len(node) > 1:
        if ref in expanding:
            raise _NotStrict(f"{ref} expands into itself")
        target = json.loads(json.dumps(_resolve_ref(root, ref)))  # copied before node changes
        rest = {key: value for key, value in node.items() if key != "$ref"}
        node.clear()
        node.update({**target, **rest})  # the node's own keys win
        return _strict_node(node, root, (*expanding, ref), typed)
    if node.get("type") == "object":
        properties = node.get("properties", {})
        if not isinstance(properties, dict):
            raise _NotStrict("properties that are not an object")
        if set(node.get("required", ())) != set(properties):
            raise _NotStrict("an optional property")
        if node.get("additionalProperties", False) is not False:
            raise _NotStrict("an open object")
        node["additionalProperties"] = False
    properties = node.get("properties")
    if isinstance(properties, dict):
        for name, sub in properties.items():
            properties[name] = _strict_node(sub, root, expanding)
    items = node.get("items")
    if isinstance(items, dict):
        node["items"] = _strict_node(items, root, expanding)
    elif items is True:
        raise _NotStrict("unconstrained items")  # like ``items: {}``, no type
    elif items is not None and not isinstance(items, bool):
        raise _NotStrict("items that are not one schema")
    for keyword in ("anyOf", "allOf"):
        variants = node.get(keyword)
        if isinstance(variants, list):
            node[keyword] = [
                _strict_node(sub, root, expanding, typed=keyword == "anyOf") for sub in variants
            ]
    all_of = node.pop("allOf", None)
    if all_of is not None:
        if not isinstance(all_of, list) or len(all_of) != 1:
            raise _NotStrict("an allOf with several schemas")  # strict mode has no allOf
        branch = all_of[0]
        if any(key in node and node[key] != value for key, value in branch.items()):
            raise _NotStrict("an allOf that adds to a constraint beside it")
        node.update(branch)
    if typed and not _TYPED_KEYWORDS.intersection(node):
        # An unconstrained schema (``{}``, from an ``Any`` field) has no type,
        # which strict mode requires of every schema.
        raise _NotStrict("a schema without a type")
    if "default" in node and node["default"] is None:
        node.pop("default")
    return node


def _resolve_ref(root: dict[str, Any], ref: str) -> dict[str, Any]:
    if not ref.startswith("#/"):
        raise _NotStrict(f"a $ref outside the schema: {ref}")
    target: Any = root
    for key in ref[2:].split("/"):
        if not isinstance(target, dict) or key not in target:
            raise _NotStrict(f"a $ref that points nowhere: {ref}")
        target = target[key]
    if not isinstance(target, dict):
        raise _NotStrict(f"a $ref to something that is not a schema: {ref}")
    return target


# ---- response helpers ----


def _finish(
    request: LLMRequest,
    response: LLMResponse,
    *,
    reason: object,
    refusal: str,
    has_calls: bool,
    answer: str,
    wrapped: bool,
) -> LLMResponse:
    """``response``, parsed when the request has an output type, or the failure it is.

    ``reason`` is why the reply stopped. A reply cut off at
    ``max_output_tokens`` raises ``OutputLimit``, a ``content_filter`` stop
    or a refusal ``Refused``, both with the partial response. A reply that
    calls tools is not the answer yet, unless the request said
    ``tool_use="must_not"`` (the ``LLM`` class removes the calls).
    """
    if reason == "max_output_tokens":
        raise OutputLimit(
            f"{ADAPTER_NAME}: the reply was cut off at the reply ceiling", partial=response
        )
    if reason == "content_filter":
        raise Refused(
            f"{ADAPTER_NAME}: the content filter stopped the reply",
            reason="content_filter",
            partial=response,
        )
    if refusal:
        raise Refused(
            f"{ADAPTER_NAME}: the model refused: {refusal}", reason=refusal, partial=response
        )
    if request.output_type is None:
        return response
    if has_calls and (request.tool_use != "must_not" or not answer):
        return response
    parsed = _parse_answer(request.output_type, answer, response, wrapped=wrapped)
    return response.model_copy(update={"parsed": parsed})


def _parse_answer(
    output_type: type[BaseModel], text: str, response: LLMResponse, *, wrapped: bool
) -> BaseModel:
    """The answer validated into ``output_type``; ``InvalidOutput`` when it does not fit.

    ``wrapped``: the answer was asked for inside an object (``_output_schema``).
    ``response`` is the reply, carried by ``InvalidOutput``.
    """
    answer = strip_fence(text)
    if wrapped:
        answer = _unwrapped_answer(answer)
    try:
        return output_type.model_validate_json(answer)
    except ValidationError as exc:
        raise invalid_output(ADAPTER_NAME, output_type, exc, response) from exc


def _native(item: Any) -> dict[str, Any]:
    """An output item as the API takes it back in ``input``."""
    dumped: dict[str, Any] = item.model_dump(mode="json", exclude_none=True)
    return dumped


def _message_text(item: Any) -> tuple[str, str]:
    """The text and the refusal of an assistant message item."""
    texts = [c.text for c in item.content if c.type == "output_text"]
    refusals = [c.refusal for c in item.content if c.type == "refusal"]
    return "".join(texts), "".join(refusals)


def _answer_text(messages: list[tuple[str | None, str]]) -> str:
    """The answer among the reply's messages (``phase`` and text, in order).

    The ``final_answer`` messages when there are any, else every message that
    is not ``commentary``, joined by a newline.
    """
    final = [text for phase, text in messages if phase == "final_answer"]
    if not final:
        final = [text for phase, text in messages if phase != "commentary"]
    return "\n".join(text for text in final if text)


def _reasoning_text(item: Any) -> str:
    """The readable summary of a reasoning item, else its reasoning text."""
    summary = [s.text for s in item.summary or [] if s.text]
    if summary:
        return "\n\n".join(summary)
    return "\n\n".join(c.text for c in item.content or [] if c.text)


def _incomplete_reason(response: Any) -> object:
    if response.status != "incomplete" or response.incomplete_details is None:
        return None
    return response.incomplete_details.reason


def _usage(usage: Any, cost_field: str | None) -> LLMUsage | None:
    """The usage of a reply; a count the reply leaves out is ``None``."""
    if usage is None:
        return None
    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    return LLMUsage(
        input_tokens=usage_count(getattr(usage, "input_tokens", None)),
        output_tokens=usage_count(getattr(usage, "output_tokens", None)),
        cached_input_tokens=usage_count(getattr(input_details, "cached_tokens", None)),
        cache_write_input_tokens=usage_count(getattr(input_details, "cache_write_tokens", None)),
        reasoning_tokens=usage_count(getattr(output_details, "reasoning_tokens", None)),
        cost_usd=_usage_cost(usage, cost_field),
    )


def _usage_cost(usage: Any, cost_field: str | None) -> float | None:
    """The cost in USD at the dotted path ``cost_field`` of a reply's usage, else ``None``.

    Each step reads a field of an SDK object (defined by the API or not) or a
    key of a mapping. A missing value is unknown (``None``), never 0.
    """
    if cost_field is None:
        return None
    value: object = usage
    for key in cost_field.split("."):
        if isinstance(value, Mapping):
            value = value.get(key)
        elif isinstance(value, BaseModel):
            extra = value.model_extra or {}
            value = extra[key] if key in extra else getattr(value, key, None)
        else:
            return None
    return value  # type: ignore[return-value]  # LLMUsage validates it


# ---- errors ----

_CODE_FAILURES: dict[str, type[ModelError]] = {
    "context_length_exceeded": ContextExceeded,
    "string_above_max_length": ContextExceeded,
    "model_not_found": ConfigError,
    "unsupported_parameter": ConfigError,
    "unsupported_value": ConfigError,
    "insufficient_quota": ConfigError,
    "billing_hard_limit_reached": ConfigError,
    "billing_not_active": ConfigError,
    "invalid_image": MediaRejected,
    "invalid_image_format": MediaRejected,
    "invalid_base64_image": MediaRejected,
    "invalid_image_url": MediaRejected,
    "invalid_image_mode": MediaRejected,
    "image_parse_error": MediaRejected,
    "image_too_small": MediaRejected,
    "empty_image_file": MediaRejected,
    "failed_to_download_image": MediaRejected,
    "image_file_not_found": MediaRejected,
    "unsupported_image_media_type": MediaRejected,
    "image_content_policy_violation": MediaRejected,
    "image_too_large": MediaLimit,
    "image_file_too_large": MediaLimit,
    "too_many_images": MediaLimit,
}
"""Error codes of HTTP errors (image codes included), and their failure classes."""

_RESPONSE_CODE_FAILURES: dict[str, type[ModelError]] = {
    **_CODE_FAILURES,
    "server_error": Transient,
    "rate_limit_exceeded": RateLimited,
    "vector_store_timeout": CallTimeout,
}
"""Error codes of a ``failed`` response, and their failure classes."""

_CEILING_FIELD = "max_output_tokens"
"""The request field of the reply ceiling, as error messages name it."""

_CONTEXT_PHRASES = (
    "maximum context length",
    "context length",
    "context_length",
    "context window",
    "prompt is too long",
    "too many tokens",
)
_CEILING_VALUE = re.compile(r"too large:\s*(\d+)")
_CONTEXT_WINDOW = re.compile(r"maximum context length is (\d+)")


def _response_failure(error: Any) -> ModelError:
    """The failure for a response the API returned with status ``failed``."""
    code = str(error.code or "") if error is not None else ""
    message = str(error.message or "") if error is not None else ""
    cls = _RESPONSE_CODE_FAILURES.get(code, BadRequest)
    detail = f": {message}" if message else ""
    text = f"{ADAPTER_NAME}: the response failed{f' ({code})' if code else ''}{detail}"
    if cls is MediaLimit:
        return _media_failure(text, message)
    if cls is ContextExceeded:
        return context_exceeded(text, message)
    return cls(text)


@contextmanager
def _sdk_errors(request: LLMRequest) -> Iterator[None]:
    """Raise the ``ModelError`` for an SDK or HTTP error, or a reply body the SDK could not decode."""
    try:
        yield
    except (openai.OpenAIError, httpx.HTTPError) as exc:
        raise _failure(exc, request) from exc
    except ValueError as exc:  # a reply body the SDK could not decode
        raise _invalid_reply(exc) from exc


def _failure(exc: openai.OpenAIError | httpx.HTTPError, request: LLMRequest) -> ModelError:
    """The ``ModelError`` that stands for an SDK or HTTP exception.

    The message names the HTTP status and error code; ``retry-after-ms`` and
    ``Retry-After`` are honoured, and ``x-should-retry: false`` makes a
    transient status ``BadRequest``.
    """
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        # the SDK unwrapped the body's "error" object and read its code and type
        code = str(exc.code or exc.type or "")
        body = exc.body
        message = str((body.get("message") if isinstance(body, Mapping) else body) or "")
        cls = _status_failure(status, code, message, request)
        if cls in (Transient, CallTimeout) and should_not_retry(exc.response.headers):
            cls = BadRequest
        detail = f": {message}" if message else ""
        text = f"{ADAPTER_NAME}: HTTP {status}{f' {code}' if code else ''}{detail}"
        wait = retry_after(exc.response.headers)
        if cls is MediaLimit:
            return _media_failure(text, message, retry_after=wait)
        if cls is ContextExceeded:
            return context_exceeded(text, message, retry_after=wait)
        return cls(text, retry_after=wait)
    if isinstance(exc, (openai.APITimeoutError, httpx.TimeoutException)):
        return CallTimeout(f"{ADAPTER_NAME}: the request timed out")
    if isinstance(exc, (openai.APIConnectionError, httpx.TransportError)):
        cause = exc.__cause__ or exc
        return Transient(f"{ADAPTER_NAME}: connection failed: {cause}")
    return BadRequest(f"{ADAPTER_NAME}: the call failed: {type(exc).__name__}: {exc}")


def _invalid_reply(exc: ValueError) -> BadRequest:
    """The failure for a reply body the SDK could not decode, such as one that is not JSON."""
    return BadRequest(f"{ADAPTER_NAME}: invalid reply: {type(exc).__name__}: {exc}")


def _media_failure(text: str, message: str, *, retry_after: float | None = None) -> MediaLimit:
    """``MediaLimit`` with the image count the provider's error ``message`` states, if any."""
    return MediaLimit(text, limit=stated_media_limit(message), retry_after=retry_after)


def _status_failure(status: int, code: str, message: str, request: LLMRequest) -> type[ModelError]:
    """The failure class of an HTTP error, from its error code, status and message."""
    if code in _CODE_FAILURES:
        return _CODE_FAILURES[code]
    if status == 429:
        return RateLimited
    if status == 408:
        return CallTimeout
    if status == 409 or status >= 500:
        return Transient
    if status in (401, 403):
        return AuthError
    if status == 404:
        return ConfigError
    if status == 413:
        return MediaLimit if has_media(request) else ContextExceeded
    text = message.lower()
    # The reply ceiling first: vLLM says "max_output_tokens is too large ...
    # maximum context length", which is about the ceiling set at load, not the
    # prompt, unless the ceiling it states fits the window: then the prompt
    # and the ceiling only exceed it together, and a shorter prompt fits.
    if _CEILING_FIELD in text and ("too large" in text or "at most" in text or "exceed" in text):
        if _ceiling_alone_fits(text):
            return ContextExceeded
        return ConfigError  # the reply ceiling set at load is above what the model allows
    if any(phrase in text for phrase in _CONTEXT_PHRASES):
        return ContextExceeded
    media_error = image_error(text)
    if media_error is not None:
        return media_error
    return BadRequest


def _ceiling_alone_fits(text: str) -> bool:
    """Whether an error about a too-large reply ceiling states a ceiling that fits the window.

    vLLM says ``'max_output_tokens' is too large: 4096. This model's maximum
    context length is 32768 tokens and your request has 30000 input tokens``
    both when the ceiling alone exceeds the window and when only the prompt
    and the ceiling together do. Only when the message states both numbers
    and the ceiling is at most the window is it the prompt that is too long;
    otherwise (no numbers) this is ``False``. ``text`` is lower case.
    """
    ceiling = _CEILING_VALUE.search(text)
    window = _CONTEXT_WINDOW.search(text)
    if ceiling is None or window is None:
        return False
    return int(ceiling.group(1)) <= int(window.group(1))
