# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``litellm-chat`` adapter: any model LiteLLM routes, in the Chat Completions format.

It calls ``litellm.acompletion`` / ``litellm.completion`` with Chat Completions
messages; LiteLLM turns them into the provider's own API (Anthropic, Bedrock,
Gemini, Vertex, Mistral, ...). It covers providers that have no adapter of
their own yet. ``LiteLLMChatSettings`` is its config schema.

How the request maps onto Chat Completions messages:

- ``Instructions`` become a ``system`` (or ``developer``, see
  ``instruction_role``) message at their place in the turns. Providers whose
  API has one system field (Anthropic, Gemini) get all of them there, joined
  in order: LiteLLM moves them.
- An ``Input`` becomes ``tool`` messages for its tool results, then one
  ``user`` message with the rest of its parts. Tool messages take only text
  on many providers, so media in a tool result go into that ``user`` message,
  each group after a line naming the tool call it belongs to. (LiteLLM joins
  tool results and the next user message into one user turn for providers
  such as Anthropic, so the media stay right next to their result.)
- Images become ``image_url`` parts (data URL or link), audio
  ``input_audio`` parts (inline WAV or MP3), PDFs ``file`` parts (inline) and
  video ``file`` parts (``file_data`` inline, ``file_id`` for a link), the
  shape LiteLLM turns into each provider's own media blocks. Anything else
  fails with ``BadRequest`` before sending; the ``LLM`` class's history rule
  already replaced media the model can't take with a note. Two
  ``vendor_metadata`` keys are read: an image's ``detail`` (``auto``, ``low``
  or ``high``) and a PDF's ``filename`` (default ``document.pdf``).
- An ``Output`` becomes an ``assistant`` message with its text parts joined
  by a newline and its tool calls (arguments sent exactly as the model wrote
  them). The reasoning LiteLLM returned (``thinking_blocks`` with their
  signatures, ``reasoning_content``) is kept as the ``native`` data of a
  ``Reasoning`` part and put back on the assistant message unchanged; LiteLLM
  turns ``thinking_blocks`` back into Anthropic's signed thinking blocks.
  ``reasoning_content`` goes back too: DeepSeek's tool loops need it.
  A tool call's ``provider_specific_fields`` (where LiteLLM keeps Gemini's
  thought signature) are kept as the ``ToolCall``'s ``native`` data and sent
  back the same way. The ``LLM`` class's history rule drops all of it when
  another adapter or model wrote the output.
- ``CacheBoundary`` puts ``cache_control: {"type": "ephemeral"}`` on the last
  content part before it (only on the last four boundaries: Anthropic takes
  at most four breakpoints per request). LiteLLM sends the mark to providers
  with explicit prompt caching (Anthropic, Bedrock) and strips it for
  OpenAI, which caches on its own. The ``cache_marks`` setting (on by
  default) turns the marks off: for ``gemini/`` and ``vertex_ai/`` models
  LiteLLM turns them into Gemini context caching, extra API calls that
  create a cache billed for its storage, while Gemini 2.5 already caches on
  its own, so entries for those models set it false.
- ``prompt_cache_key`` is passed only to providers whose LiteLLM route
  takes it (``litellm.get_supported_openai_params`` lists it: OpenAI,
  Azure, DeepSeek, vLLM, OpenRouter, a LiteLLM proxy, ...); others (such as
  Anthropic and Gemini) would fail with an unsupported parameter, so they
  don't get it. When the setting is unset, each adapter makes its own
  random key, so the requests of one loaded ``LLM`` share a prompt cache.
- Tools are sent without a tool choice when the request's ``tool_use`` is
  ``may``: the model may call any of them. With ``must_not`` the tools stay
  in the request (the prompt prefix, and so the cache, stays the same) with
  ``tool_choice: "none"``.
- An ``output_type`` becomes a strict ``json_schema`` response format when
  the ``response_format`` setting is ``json_schema`` (LiteLLM translates it,
  for example into Anthropic's ``output_format``), else ``json_object`` with
  the schema in a last instruction message when it is ``json_object``, else
  (unset) only that instruction. The answer is validated into the type; a
  reply that calls tools is not the answer yet, so its ``parsed`` is
  ``None``.
- Earlier media outputs: an ``Audio`` part's transcript goes back as the
  reference to that audio (``audio: {id}``, OpenAI's shape, which LiteLLM
  passes on) until its ``expires_at``, after that as text; ``Image`` and
  ``Audio`` parts themselves are not sent (assistant messages take no
  media).

Tool-call ids made of letters, digits, ``_`` and ``-`` are sent as they
are; any other id is replaced by a stable hash of it (``call_`` and 24 hex
digits), the same for a call and its result. LiteLLM's own rewrite of such
ids is not one-to-one (``call.1`` and ``call_1`` would become one id), so
it never applies.

A reply cut off at the reply ceiling (finish reason ``length``)
raises ``OutputLimit`` with the partial response. One stopped by the content
filter (``content_filter``) or carrying a refusal (which LiteLLM keeps among
the message's provider-specific fields) raises ``Refused`` with the partial
response; so does an error LiteLLM raises as a content-policy violation.
Any other finish reason, or none, is a complete reply, if it holds
something: LiteLLM reports many provider failures (Gemini's malformed
function call, reasons it doesn't know) as ``stop``, so a reply with no
text, tool call or media fails with ``BadRequest``; so does one without
choices. The cost is the ``response_cost`` LiteLLM computed for the call, else
``litellm.completion_cost`` of the response: LiteLLM's estimate from
its price table (``None``, unknown, when it has none: never a stand-in 0).
LiteLLM loads that table from the network when it is imported unless
``LITELLM_LOCAL_MODEL_COST_MAP=True``,
which makes it use its packaged copy (the tests set it).

The key: ``api_key_env`` names the variable that holds it; a missing one is
``ConfigError``. With ``api_key_env=None`` LiteLLM looks for the provider's own
variable; a missing key there is ``ConfigError`` when the openai SDK reports it
(``openai/`` models) and ``AuthError`` when LiteLLM's own client raises it as an
authentication error. For a gateway on ``openai/`` that wants its own key,
set ``api_key_env`` to the gateway key's variable: the openai SDK sends no
request without a key.

Media output, in the shapes LiteLLM returns: images in ``message.images``
(image generation models through ``modalities`` with ``image``, for example
Gemini's) become ``Image`` parts; ``message.audio`` (``modalities`` with
``audio`` and the ``audio`` setting, OpenAI's audio models) becomes an
``Audio`` part followed by a ``Text`` part with its transcript, whose
``native`` data keeps the audio's id and expiry. Capabilities may list
image or audio types (``image/*``, ``audio/*`` or exact types) in
``media_output`` only when ``modalities`` asks for that kind (and, for
audio, ``audio`` is set); video output is not supported.

The request fields of an entry (``LiteLLMChatRequestFields``: sampling,
stop sequences, ``modalities``, ``audio``, ``extra_body``, ...) are passed
as the ``litellm.completion`` keyword arguments of the same name, and so
are the connection settings ``api_base``, ``api_version`` and
``extra_headers``; those are not request fields, so a reasoning level can't
change the endpoint or headers. ``reasoning_level`` is passed as ``reasoning_effort`` (LiteLLM maps it
to each provider's control) unless ``reasoning_settings`` has request fields
for that level, and ``max_output_tokens`` as ``max_tokens``. Settings
LiteLLM has no named argument for go into ``litellm_params``: for example
``vertex_project``, ``vertex_location``, ``vertex_credentials``,
``aws_region_name`` or ``aws_profile_name``, so two entries can use
different projects or regions. Keys the adapter sets itself (or that are
request fields) are rejected when the settings load. ``extra_body`` goes
into the provider's request body as given; a field the adapter sets itself
(the model, the messages, the tools and tool choice, the response format,
sampling and reasoning, and their Anthropic and Gemini names) is
``ConfigError`` when the adapter is built, since it would replace the
adapter's value.


Retries are the ``LLM`` class's job: every call passes ``num_retries=0``,
``max_retries=0`` and an empty ``retry_policy`` (which blocking calls read
instead of a process-wide ``litellm.num_retries``; it is not sent), so
neither LiteLLM nor the provider SDK under it retries. One limit of LiteLLM
remains: its own async HTTP client (used for most providers other than
OpenAI) reconnects once, right away, after a refused or dropped connection.

This adapter never changes LiteLLM's process-wide settings; everything is
passed per call. Some of them still apply when other code sets them:

- after a failed blocking call LiteLLM itself sets ``litellm.num_retries``
  to ``None``, so these calls can reset a value other code set;
- ``litellm.drop_params=True`` makes LiteLLM leave out settings the
  provider doesn't take, instead of failing the call, even when the
  adapter's ``drop_params`` setting is off;
- global ``litellm.callbacks`` (such as NOOA's LiteLLM tracing) and the
  OpenInference LiteLLM instrumentation also see the adapter's calls, so a
  call can be traced next to the ``LLM`` class's own trace.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

import httpx
import litellm
import openai
from litellm import exceptions as litellm_errors
from litellm.types.router import RetryPolicy
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from nooa._immutable_json import json_containers
from nooa.llm.adapters._shared import (
    StandardSettings,
    check_extra_fields,
    check_standard_settings,
    check_tool_name,
    effective_settings,
    has_media,
    json_instruction,
    keep_last_breakpoints,
    merge_fields,
    read_api_key,
    request_fields,
    retry_after,
    should_not_retry,
    stated_media_limit,
    strip_fence,
    tool_schema,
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
    ToolCall,
    ToolResult,
)
from nooa.media import Audio, File, Image, Media, Video
from nooa.media_inputs import INPUT_AUDIO_FORMATS, audio_format_name

__all__ = ["AudioOutput", "LiteLLMChatAdapter", "LiteLLMChatSettings"]

ADAPTER_NAME = "litellm-chat"
_PDF = "application/pdf"
_MAX_CACHE_BREAKPOINTS = 4
"""The most ``cache_control`` breakpoints per request: the limit of the Anthropic
and Bedrock APIs, where LiteLLM sends these marks."""
# the media type of each audio output format
_AUDIO_OUTPUT_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "opus": "audio/ogg",
    "aac": "audio/aac",
    "pcm16": "audio/pcm",
}
_REASONING_FIELDS = ("thinking_blocks", "reasoning_content")
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")
# Request fields the adapter sets itself, in the OpenAI format LiteLLM takes
# and in the names LiteLLM's Anthropic and Gemini routes send them under;
# ``extra_body`` can't set them (it would replace the adapter's value).
_OWNED_FIELDS = frozenset(
    {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "top_k",
        "frequency_penalty",
        "presence_penalty",
        "stop",
        "seed",
        "user",
        "reasoning_effort",
        "modalities",
        "audio",
        "prompt_cache_key",
        "stream",
        "stream_options",
        "n",
        # Anthropic
        "system",
        "thinking",
        "output_format",
        "output_config",
        "stop_sequences",
        # Gemini
        "contents",
        "systemInstruction",
        "system_instruction",
        "generationConfig",
        "generation_config",
        "toolConfig",
        "tool_config",
    }
)
# Keyword arguments the adapter sets itself (or that change the reply's shape);
# ``litellm_params`` can't set them. The request fields are added below.
_ADAPTER_PARAMS = frozenset(
    {
        "model",
        "messages",
        "timeout",
        "num_retries",
        "max_retries",
        "retry_policy",
        "drop_params",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "base_url",
        "api_base",
        "api_version",
        "extra_headers",
        "api_key",
        "max_tokens",
        "max_completion_tokens",
        "reasoning_effort",
        "prompt_cache_key",
        "stream",
        "stream_options",
        "n",
        "mock_response",
    }
)


class AudioOutput(BaseModel):
    """The ``audio`` parameter, in OpenAI's terms: the voice and format of audio output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    voice: str | dict[str, str] = Field(description="A voice name, or {id: ...} for a custom one")
    format: Literal["wav", "aac", "mp3", "flac", "opus", "pcm16"] = "wav"


class LiteLLMChatRequestFields(BaseModel):
    """The request fields an entry may set, named as ``litellm.completion`` names them.

    A field left ``None`` is not passed, so LiteLLM's (and the provider's)
    default applies. ``extra_body`` goes into the provider's request body as
    given; it may not name a field the adapter sets itself.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    top_k: int | None = Field(default=None, gt=0)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    stop: str | list[str] | None = Field(default=None, description="Stop sequence(s)")
    seed: int | None = None
    user: str | None = Field(default=None, min_length=1, description="End-user id for the provider")
    modalities: tuple[Literal["text", "audio", "image"], ...] | None = Field(
        default=None, description="Output kinds to ask for, e.g. [text, audio] or [image, text]"
    )
    audio: AudioOutput | None = Field(default=None, description="Voice and format of audio output")
    extra_body: dict[str, Any] | None = Field(
        default=None, description="Extra request-body fields, sent to the provider as given"
    )


_RESERVED_PARAMS = _ADAPTER_PARAMS | set(LiteLLMChatRequestFields.model_fields)
# The settings that pick the endpoint and connection, passed to LiteLLM as
# they are; they are not request fields, so a reasoning level can't set them.
_CONNECTION_FIELDS = frozenset({"api_base", "api_version", "extra_headers"})


class LiteLLMChatSettings(StandardSettings, LiteLLMChatRequestFields):
    """The ``litellm-chat`` config schema: the settings of one entry, in LiteLLM's terms.

    The request fields (``LiteLLMChatRequestFields``), the reasoning level
    (sent as ``reasoning_effort``) and the reply ceiling (sent as
    ``max_tokens``) are fixed here, when the LLM is loaded; a request never
    changes them. ``reasoning_settings`` maps a reasoning level to the
    request fields it sends instead of ``reasoning_effort``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(
        min_length=1,
        description="LiteLLM model string with its provider prefix, e.g. anthropic/claude-sonnet-4-5",
    )
    api_key_env: str | None = Field(
        default=None,
        description="Environment variable holding the API key; None: LiteLLM's own lookup",
    )
    timeout: float = Field(default=600.0, gt=0, description="Seconds per request")
    api_base: str | None = Field(
        default=None, min_length=1, description="Endpoint URL; None: LiteLLM's default"
    )
    api_version: str | None = Field(default=None, description="API version, e.g. for Azure")
    extra_headers: dict[str, str] | None = Field(
        default=None, description="HTTP headers sent with every request"
    )
    reasoning_settings: dict[str, LiteLLMChatRequestFields] = Field(
        default_factory=dict,
        description="Request fields to send per reasoning level, instead of reasoning_effort",
    )
    instruction_role: Literal["system", "developer"] = "system"
    parallel_tool_calls: bool | None = None
    prompt_cache_key: str | None = Field(
        default=None,
        min_length=1,
        description="Groups requests for prompt caching where the provider takes it; "
        "None: a random key per adapter",
    )
    response_format: Literal["json_schema", "json_object"] | None = Field(
        default=None,
        description="How an output type is asked for: a strict json_schema response format, "
        "json_object plus the schema in an instruction, or None for the instruction only",
    )
    cache_marks: bool = Field(
        default=True,
        description="Put cache_control marks at cache boundaries. LiteLLM turns marks into "
        "billed Gemini/Vertex context caching, so entries for those models set it false",
    )
    drop_params: bool = Field(
        default=False,
        description="Let LiteLLM leave out settings the provider doesn't take "
        "instead of failing the call",
    )
    litellm_params: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra keyword arguments of litellm.completion, such as vertex_project, "
        "vertex_location, vertex_credentials, aws_region_name or aws_profile_name",
    )

    @model_validator(mode="after")
    def _check_audio(self) -> LiteLLMChatSettings:
        if self.modalities is not None and "audio" in self.modalities and self.audio is None:
            raise ValueError("modalities with audio need the audio setting (voice and format)")
        return self

    @field_validator("litellm_params")
    @classmethod
    def _no_reserved_params(cls, value: dict[str, Any]) -> dict[str, Any]:
        reserved = sorted(set(value) & _RESERVED_PARAMS)
        if reserved:
            raise ValueError(
                f"litellm_params can't set {', '.join(reserved)}: the adapter sets "
                "them itself (use the settings of the same name, if any)"
            )
        return value


class LiteLLMChatAdapter:
    """Adapter for any model LiteLLM routes, in the Chat Completions format.

    See the module docstring. The API key is read from
    ``settings.api_key_env`` here, once, when it is set; a missing key raises
    ``ConfigError``. So do capabilities this adapter can't
    serve (audio or PDFs as links, video output, or media output the
    settings don't ask for).
    """

    connection_settings: ClassVar[tuple[str, ...]] = ("api_key_env", "api_version", "extra_headers")
    """Settings whose values give a load its own connections and limiter key."""

    def __init__(self, settings: LiteLLMChatSettings, capabilities: Capabilities) -> None:
        check_standard_settings(ADAPTER_NAME, settings, capabilities)
        settings = effective_settings(ADAPTER_NAME, settings)
        _check_capabilities(capabilities, settings)
        self._api_key = read_api_key(ADAPTER_NAME, settings.api_key_env)
        self.settings = settings
        self.capabilities = capabilities
        self.max_output_tokens = settings.max_output_tokens
        for fields in (settings, *settings.reasoning_settings.values()):
            check_extra_fields(ADAPTER_NAME, "extra_body", fields.extra_body or {}, _OWNED_FIELDS)
        route = _route(settings)
        self._prompt_cache_key: str | None = settings.prompt_cache_key or uuid.uuid4().hex
        if not _takes_prompt_cache_key(route):
            self._prompt_cache_key = None

    def send(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` as one ``litellm.completion`` call."""
        kwargs = self._kwargs(request)
        try:
            completion = litellm.completion(**kwargs)
        except _LIBRARY_ERRORS as exc:
            raise _failure(exc, request) from exc
        return self._response(request, completion)

    async def asend(self, request: LLMRequest) -> LLMResponse:
        """Async twin of ``send``, through ``litellm.acompletion``."""
        kwargs = self._kwargs(request)
        try:
            completion = await litellm.acompletion(**kwargs)
        except _LIBRARY_ERRORS as exc:
            raise _failure(exc, request) from exc
        return self._response(request, completion)

    # ---- request ----

    def _kwargs(self, request: LLMRequest) -> dict[str, Any]:
        """The keyword arguments of ``litellm.acompletion`` for ``request``.

        Every message is built fresh: LiteLLM changes the messages it is given.
        """
        settings = self.settings
        messages: list[dict[str, Any]] = []
        marks: list[dict[str, Any]] = []
        now = time.time()
        for turn in request.turns:
            if isinstance(turn, Instructions):
                messages.append({"role": settings.instruction_role, "content": turn.text})
            elif isinstance(turn, Input):
                messages.extend(_input_messages(turn))
            elif isinstance(turn, Output):
                message = _assistant_message(turn, now)
                if message is not None:
                    messages.append(message)
            elif isinstance(turn, CacheBoundary) and settings.cache_marks:
                part = _mark_cache_breakpoint(messages)
                if part is not None and all(part is not mark for mark in marks):
                    marks.append(part)
        keep_last_breakpoints(marks, "cache_control", _MAX_CACHE_BREAKPOINTS)
        kwargs: dict[str, Any] = {
            "model": settings.model,
            "messages": messages,
            "timeout": settings.timeout,
            "num_retries": 0,  # the LLM class is the only retry owner
            "max_retries": 0,
            # an empty policy: blocking calls take their retry count from it
            # instead of a process-wide litellm.num_retries (it is not sent)
            "retry_policy": RetryPolicy(),
            "drop_params": settings.drop_params,
        }
        if request.tools:
            kwargs["tools"] = [_tool(tool) for tool in request.tools]
            merge_fields(kwargs, {"parallel_tool_calls": settings.parallel_tool_calls})
            if request.tool_use == "must_not":
                kwargs["tool_choice"] = "none"
        if request.output_type is not None:
            self._structured_output(request.output_type, kwargs)
        level = settings.reasoning_level
        merge_fields(
            kwargs,
            {
                **settings.model_dump(include=_CONNECTION_FIELDS, exclude_none=True),
                **request_fields(settings, LiteLLMChatRequestFields),
                "reasoning_effort": None if level in settings.reasoning_settings else level,
                "max_tokens": settings.max_output_tokens,
                "prompt_cache_key": self._prompt_cache_key,
                "api_key": self._api_key,
            },
        )
        for key, value in settings.litellm_params.items():
            kwargs[key] = json_containers(value)
        return kwargs

    def _structured_output(self, output_type: type[BaseModel], kwargs: dict[str, Any]) -> None:
        schema = output_type.model_json_schema()
        response_format = self.settings.response_format
        if response_format == "json_schema":
            strict = _strict_schema(schema)
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": _schema_name(output_type),
                    "schema": strict if strict is not None else schema,
                    "strict": strict is not None,
                },
            }
            return
        if response_format == "json_object":
            kwargs["response_format"] = {"type": "json_object"}
        kwargs["messages"].append(
            {"role": self.settings.instruction_role, "content": json_instruction(schema)}
        )

    # ---- response ----

    def _response(self, request: LLMRequest, completion: Any) -> LLMResponse:
        if not completion.choices:
            raise BadRequest(f"{ADAPTER_NAME}: the provider returned no choices")
        choice = completion.choices[0]
        message = choice.message
        content = message.content
        refusal = _refusal(message)
        parts: list[OutputPart] = []
        reasoning = _reasoning_part(message)
        if reasoning is not None:
            parts.append(reasoning)
        if content:
            parts.append(Text(text=content))
        elif refusal:
            parts.append(Text(text=refusal))
        parts.extend(_image_parts(getattr(message, "images", None)))
        parts.extend(self._audio_parts(getattr(message, "audio", None)))
        for call in message.tool_calls or []:
            fields = _without_nulls(getattr(call, "provider_specific_fields", None))
            parts.append(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=call.function.arguments,
                    native={"provider_specific_fields": fields} if fields else None,
                )
            )
        has_calls = any(isinstance(p, ToolCall) for p in parts)
        response = LLMResponse(
            output=Output(parts=tuple(parts)),
            raw_response=completion,
            # LiteLLM leaves ``usage`` off a response that reports none
            usage=_usage(getattr(completion, "usage", None), completion),
            model_name=completion.model or self.settings.model,
        )
        reason = choice.finish_reason
        if reason == "length":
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
        if not content and not has_calls and not any(isinstance(p, Media) for p in parts):
            # nothing readable came back; LiteLLM reports many provider
            # failures (a malformed function call, an unknown reason) as "stop"
            raise BadRequest(
                f"{ADAPTER_NAME}: the reply holds no text, tool call or media "
                f"(finish reason {reason!r})",
            )
        if request.output_type is None:
            return response
        if has_calls and (request.tool_use != "must_not" or not content):
            # a reply to a tool-enabled request is parsed once the calls are
            # done; under must_not the LLM class drops the calls, and a reply
            # holding only calls fails there
            return response
        return response.model_copy(update={"parsed": _parse(request.output_type, content)})

    def _audio_parts(self, audio: Any) -> list[OutputPart]:
        """The ``Audio`` part and its transcript for the reply's ``message.audio``."""
        if audio is None:
            return []
        output_format = self.settings.audio.format if self.settings.audio else "wav"
        media_type = _AUDIO_OUTPUT_TYPES[output_format]
        native = {"audio_id": audio.id, "expires_at": audio.expires_at}
        return [
            Audio(data_url=f"data:{media_type};base64,{audio.data}", media_type=media_type),
            Text(text=audio.transcript or "", native=native),
        ]


def _route(settings: LiteLLMChatSettings) -> tuple[str, str] | None:
    """The model and provider LiteLLM routes the entry to, found as ``litellm.completion`` does.

    ``None`` for a model LiteLLM can't route (the call then fails on its own).
    """
    try:
        model, provider, _, _ = litellm.get_llm_provider(
            settings.model,
            custom_llm_provider=settings.litellm_params.get("custom_llm_provider"),
            api_base=settings.api_base,
        )
    except litellm_errors.BadRequestError:
        return None
    return model, provider


def _takes_prompt_cache_key(route: tuple[str, str] | None) -> bool:
    """Whether LiteLLM's route for the model takes ``prompt_cache_key``."""
    if route is None:
        return False
    model, provider = route
    try:
        supported = litellm.get_supported_openai_params(model=model, custom_llm_provider=provider)
    except litellm_errors.BadRequestError:
        return False
    return "prompt_cache_key" in (supported or ())


# ---- capabilities ----


def _check_capabilities(capabilities: Capabilities, settings: LiteLLMChatSettings) -> None:
    """Raise ``ConfigError`` when ``capabilities`` list something this adapter can't serve."""
    problems = []
    for key, support in capabilities.media_input.items():
        kind = key.split("/")[0]
        if kind in ("image", "video"):
            continue
        if kind == "audio":
            if support.url:
                problems.append(f"{key} as links (audio is sent inline only)")
            if key != "audio/*" and audio_format_name(key) not in INPUT_AUDIO_FORMATS:
                problems.append(f"{key} (audio is sent as WAV or MP3 only)")
        elif key == _PDF:
            if support.url:
                problems.append(f"{key} as links (PDFs are sent inline only)")
        else:
            problems.append(f"{key} (the adapter sends images, audio, video and PDFs only)")
    kinds = ("image", "audio", "video")
    other_output = [key for key in capabilities.media_output if key.split("/")[0] not in kinds]
    if other_output:
        problems.append(f"media output {', '.join(other_output)} (only images and audio)")
    if capabilities.produces("video"):
        problems.append("video output (LiteLLM returns no video in a chat reply)")
    asked = set(settings.modalities or ())
    if capabilities.produces("image") and "image" not in asked:
        problems.append("image output without image in modalities")
    if capabilities.produces("audio") and ("audio" not in asked or settings.audio is None):
        problems.append("audio output without audio in modalities and the audio setting")
    if problems:
        raise ConfigError(
            f"{ADAPTER_NAME} can't send what the capabilities list: {'; '.join(problems)}"
        )


# ---- request helpers ----


def _input_messages(turn: Input) -> list[dict[str, Any]]:
    """Tool messages for the tool results, then one user message with the rest."""
    messages: list[dict[str, Any]] = []
    user: list[dict[str, Any]] = []
    for part in turn.parts:
        if not isinstance(part, ToolResult):
            user.append(_content_part(part))
            continue
        call_id = _wire_id(part.tool_call_id)
        if isinstance(part.content, str):
            messages.append(_tool_message(call_id, part.content))
            continue
        texts = [item for item in part.content if isinstance(item, str)]
        media = [item for item in part.content if not isinstance(item, str)]
        text = "\n".join(texts)
        if media:
            note = "[the media of this result follow in the next user message]"
            text = f"{text}\n{note}" if text else note
            user.append({"type": "text", "text": f"[media of tool result {call_id}]"})
            user.extend(_content_part(item) for item in media)
        messages.append(_tool_message(call_id, text))
    if user:
        messages.append({"role": "user", "content": user})
    return messages


def _wire_id(tool_call_id: str) -> str:
    """The id sent for a tool call and its result: the id itself, or a stable hash of it.

    Ids with characters other than letters, digits, ``_`` and ``-`` (which
    Anthropic, Bedrock and others reject) become ``call_`` and 24 hex digits
    of their SHA-256, the same for a call and its result. LiteLLM's own
    rewrite of such ids can map two ids onto one, so it never gets to see one.
    """
    if _SAFE_ID.fullmatch(tool_call_id):
        return tool_call_id
    return "call_" + hashlib.sha256(tool_call_id.encode()).hexdigest()[:24]


def _tool_message(tool_call_id: str, text: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": tool_call_id, "content": text}


def _content_part(item: Content) -> dict[str, Any]:
    """One user-message content part for a text or media item."""
    if isinstance(item, str):
        return {"type": "text", "text": item}
    inline = item.data_url[:5].lower() == "data:"
    if isinstance(item, Image):
        image: dict[str, Any] = {"url": item.data_url}
        detail = item.vendor_metadata.get("detail")
        if detail in ("auto", "low", "high"):
            image["detail"] = detail
        return {"type": "image_url", "image_url": image}
    if isinstance(item, Audio):
        audio_format = audio_format_name(item.media_type)
        if not inline or audio_format not in INPUT_AUDIO_FORMATS:
            raise _unsendable(item, "audio must be inline WAV or MP3")
        return {
            "type": "input_audio",
            "input_audio": {"data": _base64(item), "format": audio_format},
        }
    if isinstance(item, Video):
        source = "file_data" if inline else "file_id"
        video: dict[str, Any] = {source: item.data_url}
        if item.media_type:
            video["format"] = item.media_type.lower()
        return {"type": "file", "file": video}
    if isinstance(item, File) and normalized_mime(item.media_type) == _PDF:
        if not inline:
            raise _unsendable(item, "PDFs must be inline")
        filename = str(item.vendor_metadata.get("filename") or "document.pdf")
        return {"type": "file", "file": {"filename": filename, "file_data": item.data_url}}
    raise _unsendable(item, "LiteLLM takes no such content")


def _unsendable(item: Media, reason: str) -> ModelError:
    # the type and media type only: the repr would read the data
    return BadRequest(
        f"{ADAPTER_NAME} can't send {type(item).__name__} {item.media_type}: {reason}"
    )


def _base64(item: Media) -> str:
    try:
        return item.base64_data()
    except ValueError:
        raise _unsendable(item, "inline content must be base64") from None


def _assistant_message(turn: Output, now: float) -> dict[str, Any] | None:
    """The assistant message for an earlier output, with its reasoning put back.

    Text parts are joined by a newline. Reasoning without ``native`` data is
    left out, and so is an output that holds only reasoning. A transcript of
    audio the model produced goes back as the reference to that audio while
    it is kept (before ``expires_at``), else as text; media parts are not
    sent.
    """
    texts = []
    audio_id = None
    for part in turn.parts:
        if not isinstance(part, Text):
            continue
        reference = _audio_reference(part, now)
        if reference is not None and audio_id is None:
            audio_id = reference
        else:
            texts.append(part.text)
    text = "\n".join(texts)
    calls = []
    for part in turn.parts:
        if isinstance(part, ToolCall):
            call: dict[str, Any] = {
                "id": _wire_id(part.id),
                "type": "function",
                "function": {"name": part.name, "arguments": part.arguments},
            }
            if isinstance(part.native, Mapping):
                fields = part.native.get("provider_specific_fields")
                if isinstance(fields, Mapping):
                    call["provider_specific_fields"] = json_containers(fields)
            calls.append(call)
    if not text and not calls and audio_id is None:
        return None
    message: dict[str, Any] = {"role": "assistant", "content": text or None}
    if audio_id is not None:
        message["audio"] = {"id": audio_id}
    for part in turn.parts:
        if isinstance(part, Reasoning) and isinstance(part.native, Mapping):
            for key in _REASONING_FIELDS:
                value = part.native.get(key)
                if key == "thinking_blocks" and isinstance(value, (list, tuple)):
                    message.setdefault(key, []).extend(json_containers(value))
                elif key == "reasoning_content" and isinstance(value, str):
                    message[key] = message.get(key, "") + value
    if calls:
        message["tool_calls"] = calls
    return message


def _audio_reference(part: Text, now: float) -> str | None:
    """The id of the audio a transcript part stands for, while the provider still keeps it."""
    native = part.native
    if not isinstance(native, Mapping) or not isinstance(native.get("audio_id"), str):
        return None
    expires_at = native.get("expires_at")
    if isinstance(expires_at, int | float) and expires_at <= now:
        return None
    return native["audio_id"]


_MARKABLE_PARTS = frozenset({"text", "image_url", "input_audio", "file"})


def _mark_cache_breakpoint(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Put ``cache_control`` on the last content part of ``messages``; return that part.

    Text content becomes one text part, so it can carry the mark. Messages
    without content (an assistant turn with only tool calls) are passed
    over; with nothing to mark, nothing changes.
    """
    for message in reversed(messages):
        content = message.get("content")
        if isinstance(content, str) and content:
            content = message["content"] = [{"type": "text", "text": content}]
        if not isinstance(content, list):
            continue
        for part in reversed(content):
            if part.get("type") in _MARKABLE_PARTS:
                part["cache_control"] = {"type": "ephemeral"}
                return part
    return None


def _tool(tool: Any) -> dict[str, Any]:
    check_tool_name(ADAPTER_NAME, tool.name)
    schema = tool_schema(tool)
    strict = _strict_schema(schema)
    function: dict[str, Any] = {
        "name": tool.name,
        "description": tool.description,
        "parameters": strict if strict is not None else schema,
    }
    if strict is not None:
        function["strict"] = True
    return {"type": "function", "function": function}


def _without_nulls(value: object) -> dict[str, Any]:
    """The entries of a mapping whose value is not ``null`` (empty for anything else)."""
    if not isinstance(value, Mapping):
        return {}
    return {key: item for key, item in value.items() if item is not None}


def _refusal(message: BaseModel) -> str | None:
    """The refusal text LiteLLM keeps among the message's provider-specific fields."""
    refusal = _without_nulls(getattr(message, "provider_specific_fields", None)).get("refusal")
    return refusal if isinstance(refusal, str) and refusal else None


def _reasoning_part(message: BaseModel) -> Reasoning | None:
    """The reasoning of the message, with what must go back to the provider as ``native``.

    ``reasoning_content`` is the readable text; ``thinking_blocks`` are the
    provider's (signed or redacted) blocks. Both are kept as received.
    """
    native: dict[str, Any] = {}
    blocks = getattr(message, "thinking_blocks", None)
    if blocks:
        native["thinking_blocks"] = blocks
    text = getattr(message, "reasoning_content", None)
    if text:
        native["reasoning_content"] = text
    if not native:
        return None
    return Reasoning(text=text or "", native=native)


def _image_parts(images: Any) -> list[Image]:
    """The ``Image`` parts for the reply's ``message.images`` (data URLs or links)."""
    parts = []
    for item in images or []:
        url = item["image_url"]["url"]
        if url[:5].lower() == "data:":
            media_type = url[5:].split(";", 1)[0].split(",", 1)[0]
            parts.append(Image(data_url=url, media_type=media_type or "image/png"))
        else:
            parts.append(Image.from_url(url))
    return parts


def _parse(output_type: type[BaseModel], content: str | None) -> BaseModel:
    """The answer validated into ``output_type``; an answer that does not fit is ``BadRequest``."""
    try:
        return output_type.model_validate_json(strip_fence(content or ""))
    except ValidationError as exc:
        raise BadRequest(
            f"{ADAPTER_NAME}: the answer does not fit {output_type.__name__}: "
            f"{exc.error_count()} validation error(s)",
        ) from exc


def _either(first: int | None, second: int | None) -> int | None:
    """The first count when it is above 0, else the second when known, else the first.

    LiteLLM reports cache counts in two places, and a provider fills only one.
    """
    return first if first else (second if second is not None else first)


def _usage(usage: Any, completion: Any) -> LLMUsage | None:
    """Usage in LiteLLM's terms: ``prompt_tokens`` counts all input, cached input included.

    A count the reply leaves out is ``None``. LiteLLM can't always tell:
    its ``Usage`` fills a missing ``prompt_tokens`` or ``completion_tokens``
    with 0, and its translation of some providers' replies fills absent
    cache and reasoning details with 0, so such a 0 may mean "not reported".
    A details object that is missing leaves its counts ``None``.
    """
    if usage is None:
        return None
    prompt = getattr(usage, "prompt_tokens_details", None)
    details = getattr(usage, "completion_tokens_details", None)
    return LLMUsage(
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        cached_input_tokens=_either(
            getattr(prompt, "cached_tokens", None),
            getattr(usage, "cache_read_input_tokens", None),
        ),
        cache_write_input_tokens=_either(
            getattr(prompt, "cache_write_tokens", None),
            getattr(usage, "cache_creation_input_tokens", None),
        ),
        reasoning_tokens=getattr(details, "reasoning_tokens", None),
        cost_usd=_cost(completion),
    )


def _cost(completion: Any) -> float | None:
    """LiteLLM's estimate of the response cost in USD, or ``None`` when it has none.

    The ``response_cost`` LiteLLM computed for the call (in the response's
    ``_hidden_params``) comes first; otherwise ``litellm.completion_cost``,
    which raises a plain ``Exception`` for a model its price table doesn't
    list, so any exception there means "no estimate".
    """
    hidden = getattr(completion, "_hidden_params", None) or {}
    if hidden.get("response_cost") is not None:
        return hidden["response_cost"]
    try:
        return litellm.completion_cost(completion_response=completion)
    except Exception:  # noqa: BLE001 - LiteLLM's "model not mapped" is a plain Exception
        return None


# ---- OpenAI's JSON schema rules (LiteLLM's Chat Completions format follows them) ----


def _schema_name(output_type: type[BaseModel]) -> str:
    """The output type's name, cut to what OpenAI takes as a schema name (``[A-Za-z0-9_-]{1,64}``)."""
    # snapshot: allow OpenAI schema names have a 64-character protocol limit
    name = re.sub(r"[^A-Za-z0-9_-]", "_", output_type.__name__)[:64]
    return name or "answer"


class _NotStrict(Exception):
    """The schema can't be sent in strict mode."""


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

    Strict mode is OpenAI's (structured outputs and strict function tools),
    which LiteLLM takes in the Chat Completions format. It needs
    every object to list all its properties as required and
    to forbid others. Like the openai SDK's own conversion, this walks only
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
    unchecked. So is a schema whose root is not an object (a list or a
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


def _strict_node(node: Any, root: dict[str, Any], expanding: tuple[str, ...]) -> dict[str, Any]:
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
        return _strict_node(node, root, (*expanding, ref))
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
    elif items is not None and not isinstance(items, bool):
        raise _NotStrict("items that are not one schema")
    for keyword in ("anyOf", "allOf"):
        variants = node.get(keyword)
        if isinstance(variants, list):
            node[keyword] = [_strict_node(sub, root, expanding) for sub in variants]
    all_of = node.pop("allOf", None)
    if all_of is not None:
        if not isinstance(all_of, list) or len(all_of) != 1:
            raise _NotStrict("an allOf with several schemas")  # strict mode has no allOf
        branch = all_of[0]
        if any(key in node and node[key] != value for key, value in branch.items()):
            raise _NotStrict("an allOf that adds to a constraint beside it")
        node.update(branch)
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


# ---- errors ----

# LiteLLM raises its own exceptions, which subclass the openai SDK's; the
# budget error is the one that doesn't. Only these are mapped: any other
# exception is a bug and propagates (the LLM class reports it).
_LIBRARY_ERRORS = (openai.OpenAIError, httpx.HTTPError, litellm_errors.BudgetExceededError)

_CONTEXT_PHRASES = (
    "maximum context length",
    "context length",
    "context_length",
    "context window",
    "prompt is too long",
    "too many tokens",
    "input is too long",
)
# a request too large in bytes (Anthropic's 413, which LiteLLM reports as 400)
_TOO_LARGE_PHRASES = ("request_too_large", "request exceeds the maximum allowed number of bytes")
_BILLING_PHRASES = (
    "exceeded your current quota",
    "credit balance is too low",
    "billing",
    "insufficient_quota",
    "payment required",
)
# OpenAI's error codes for a spent quota or a billing problem: a 429 with one
# of these is a billing failure, not a rate limit
_BILLING_CODES = frozenset(
    {
        "insufficient_quota",
        "billing_hard_limit_reached",
        "billing_not_active",
        "billing_error",
        "enforced_spend_limit_reached",
    }
)
_WORD = re.compile(r"\w+")
# LiteLLM's message for a reply without choices, which it raises as a 500
_NO_CHOICES_PHRASE = "response with no 'choices'"


def _failure(exc: BaseException, request: LLMRequest) -> ModelError:
    """The ``ModelError`` that stands for a LiteLLM exception.

    LiteLLM has already classified the provider's failure: its exception
    class and ``status_code`` decide, with Retry-After and
    ``x-should-retry`` read from the response headers it keeps
    (``litellm_response_headers``). Within a status, phrases of LiteLLM's
    message tell the context window, media and billing failures apart.
    ``APIConnectionError`` is ``Transient``: LiteLLM raises it for a failure
    that has no status code, which on several routes (Gemini and Vertex
    among them) is a refused or dropped connection, and for a 502 from
    Vertex. A failure inside LiteLLM in that class gets the bounded retries
    before it is raised. The openai SDK's ``APIConnectionError`` and
    ``httpx``'s transport errors that LiteLLM let through are ``Transient``
    too.
    """
    message = _message(exc)
    if isinstance(exc, litellm_errors.BudgetExceededError):
        return ConfigError(f"{ADAPTER_NAME}: the LiteLLM budget is spent: {message}")
    if isinstance(exc, (litellm_errors.Timeout, openai.APITimeoutError, httpx.TimeoutException)):
        return CallTimeout(f"{ADAPTER_NAME}: the request timed out")
    if isinstance(
        exc, (litellm_errors.APIConnectionError, openai.APIConnectionError, httpx.TransportError)
    ):
        return Transient(f"{ADAPTER_NAME}: connection failed: {message}")
    if "missing credentials" in message.lower() or type(exc) is openai.OpenAIError:
        return ConfigError(f"{ADAPTER_NAME}: {message}")
    status = getattr(exc, "status_code", None)
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
    headers = _headers(exc)
    if isinstance(exc, litellm_errors.ContextWindowExceededError):
        cls: type[ModelError] = ContextExceeded
    elif isinstance(exc, litellm_errors.ContentPolicyViolationError):
        cls = Refused
    elif isinstance(exc, litellm_errors.ImageFetchError):
        cls = MediaRejected
    elif isinstance(exc, litellm_errors.UnsupportedParamsError):
        cls = ConfigError
    elif not isinstance(status, int):
        cls = BadRequest
    elif status == 500 and (type(exc) is litellm_errors.APIError or _NO_CHOICES_PHRASE in message):
        cls = BadRequest  # LiteLLM's own failure or check of the reply, not the server's
    elif status == 429 and _billing_code(exc, message):
        cls = ConfigError  # a spent quota or a billing problem: retrying can't help
    else:
        cls = _status_class(status, message, request)
    if cls in (Transient, CallTimeout) and should_not_retry(headers):
        cls = BadRequest
    prefix = f"HTTP {status}: " if isinstance(status, int) else ""
    text = f"{ADAPTER_NAME}: {prefix}{message}"
    wait = retry_after(headers)
    if cls is MediaLimit:
        return MediaLimit(text, limit=stated_media_limit(message), retry_after=wait)
    return cls(text, retry_after=wait)


def _billing_code(exc: BaseException, message: str) -> bool:
    """Whether the failure carries one of OpenAI's billing error codes.

    LiteLLM keeps only the error's message and replaces its ``code`` with the
    status, so the provider's code is read from the exceptions it chained
    (the openai SDK's, whose ``code`` and ``body`` hold it) and from the
    words of LiteLLM's message.
    """
    if _BILLING_CODES.intersection(_WORD.findall(message)):
        return True
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        body = getattr(current, "body", None)
        codes = (
            getattr(current, "code", None),
            body.get("code") if isinstance(body, dict) else None,
        )
        if any(isinstance(code, str) and code in _BILLING_CODES for code in codes):
            return True
        current = current.__cause__ or current.__context__
    return False


def _message(exc: BaseException) -> str:
    message = getattr(exc, "message", None)
    return str(message) if message else str(exc)


def _headers(exc: BaseException) -> Mapping[str, str]:
    """The response headers LiteLLM kept with ``exc``, or none."""
    headers = getattr(exc, "litellm_response_headers", None)
    if headers is None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
    return headers if isinstance(headers, Mapping) else {}


def _status_class(status: int, message: str, request: LLMRequest) -> type[ModelError]:
    """The failure class of an HTTP ``status``, told apart by phrases of LiteLLM's ``message``."""
    text = message.lower()
    billing = 400 <= status < 500 and status != 429
    if status == 402 or (billing and any(phrase in text for phrase in _BILLING_PHRASES)):
        # billing and quota: retrying can't help. A 429 stays a rate limit
        # unless it carries a billing code (see ``_failure``): Gemini's
        # per-minute rate limits mention quota and billing too. A 5xx stays
        # a server failure even if its message mentions billing.
        return ConfigError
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
    if status == 413 or any(phrase in text for phrase in _TOO_LARGE_PHRASES):
        return MediaLimit if has_media(request) else ContextExceeded
    if any(phrase in text for phrase in _CONTEXT_PHRASES):
        return ContextExceeded
    if ("max_tokens" in text or "max_completion_tokens" in text or "output tokens" in text) and (
        "too large" in text or "at most" in text or "exceed" in text or "maximum" in text
    ):
        return ConfigError  # the reply ceiling set at load is above what the model allows
    if "image" in text:
        if "too large" in text or "too many" in text or "exceed" in text:
            return MediaLimit
        if "invalid" in text or "unsupported" in text or "could not" in text:
            return MediaRejected
    return BadRequest
