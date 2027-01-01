# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``openai-chat`` adapter: the OpenAI Chat Completions API, through the ``openai`` SDK.

It serves OpenAI and the servers that speak the same API (Azure OpenAI's v1
endpoint, OpenRouter, vLLM, SGLang, NVIDIA Inference Hub, Gemini's
OpenAI-compatible endpoint). ``OpenAIChatSettings`` is its config schema.

How turns map onto Chat Completions:

- ``Instructions`` become a ``system`` (or ``developer``) message in place.
- An ``Input`` becomes ``tool`` messages for its tool results, then one
  ``user`` message. Tool messages take only text, so the media of a tool
  result follow in that user message, after a line naming the call.
- Images map to ``image_url``, audio to ``input_audio`` (inline WAV or MP3),
  PDFs to inline ``file`` parts and video to ``video_url`` (vLLM takes it).
- An ``Output`` becomes an ``assistant`` message. Fields the API does not
  define (such as ``reasoning_content``, or Gemini's ``extra_content`` on a
  tool call) are kept as ``native`` data and sent back unchanged. Audio the
  model produced goes back as the API's ``audio: {id}`` reference until it
  expires, then as its transcript. Images the model produced (``images`` in
  the reply, as OpenRouter's image models send them, with ``modalities``
  [image, text]) become ``Image`` parts and are not sent back.
- Tool-call ids longer than the API's 40 characters are sent as ``call_`` and
  32 hex digits of their SHA-256, in the call and its result alike.
- ``CacheBoundary`` sends nothing, unless ``prompt_cache_options`` asks for
  ``explicit`` mode: then the content part before each of the last four
  boundaries gets a ``prompt_cache_breakpoint``.
- An ``output_type`` is asked for as ``response_format`` says: ``json_schema``
  (the default), ``json_object`` plus an instruction with the schema, or
  ``None`` for the instruction only. The instruction goes at the end of the
  last user message (or in a new one), never in a trailing system message:
  many servers take system messages only at the start.
- ``reasoning_level`` is sent as ``reasoning_effort``, unless
  ``reasoning_settings`` has request fields for that level.
- ``max_output_tokens`` is sent as ``max_completion_tokens`` only;
  ``litellm-chat`` serves the servers that take only ``max_tokens``.

What fails: content the API can't take is ``BadRequest`` before sending. A
reply cut off at the ceiling (``length``) raises ``OutputLimit``; a
``content_filter`` stop or a refusal raises ``Refused``, both with the partial
response. An answer that does not fit the ``output_type`` raises
``InvalidOutput`` with the response. A reply without choices is
``BadRequest``, and so is a reply that
is not a chat completion (a body that is not JSON, or JSON that is not an
object). SDK and HTTP errors map to ``ModelError`` subclasses. Other
exceptions are bugs and propagate.

The config schema names the request fields an entry may set as the API
does (``ChatRequestFields``: ``temperature``, ``stop``, ``audio``,
``extra_body``...). A tool call
without an id (Gemini's endpoint sends ``""``) gets ``call_<n>``, ``n``
its position in the reply, with a ``_<k>`` suffix when another call of the
reply or the history already has that id.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import Mapping
from typing import Any, ClassVar, Literal, cast

import httpx
import openai
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from nooa._immutable_json import json_containers
from nooa.llm.adapter import LLMAdapterBase
from nooa.llm.adapters._shared import (
    RejectedMedia,
    StandardSettings,
    add_user_text,
    call_ids,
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
    new_call_id,
    plain_call_id,
    read_api_key,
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
    ContinuableOutputLimit,
    MediaLimit,
    MediaRejected,
    ModelError,
    OutputLimit,
    PrefillRejected,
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

__all__ = [
    "AudioOutput",
    "ChatRequestFields",
    "OpenAIChatAdapter",
    "OpenAIChatSettings",
    "connection_options",
]

ADAPTER_NAME = "openai-chat"
_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_PDF = "application/pdf"
_MAX_CACHE_BREAKPOINTS = 4
"""The most explicit ``prompt_cache_breakpoint`` marks the API takes per request."""
_AUDIO_OUTPUT_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "opus": "audio/ogg",
    "aac": "audio/aac",
    "pcm16": "audio/pcm",
}


class AudioOutput(BaseModel):
    """The request's ``audio`` parameter: the voice and format of audio output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    voice: str | dict[str, str] = Field(description="A voice name, or {id: ...} for a custom one")
    format: Literal["wav", "aac", "mp3", "flac", "opus", "pcm16"] = "wav"


class PromptCacheOptions(BaseModel):
    """The request's ``prompt_cache_options``.

    ``mode`` ``explicit`` turns OpenAI's own (implicit) breakpoint off; the
    adapter then marks the end of the prompt before each ``CacheBoundary``.
    Fields left ``None`` are not sent.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["implicit", "explicit"] | None = None
    ttl: Literal["30m"] | None = None


class ChatRequestFields(BaseModel):
    """The Chat Completions request fields an entry may set, named as the API names them.

    A field left ``None`` is not sent, so the server's default applies.
    ``extra_body`` holds request fields for compatible servers, sent as
    given; it may not name a field the adapter sets itself.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    stop: tuple[str, ...] | None = None
    seed: int | None = None
    verbosity: Literal["low", "medium", "high"] | None = None
    modalities: tuple[Literal["text", "audio", "image"], ...] | None = Field(
        default=None, description="Output kinds to ask for, e.g. [text, audio] or [image, text]"
    )
    audio: AudioOutput | None = Field(default=None, description="Voice and format of audio output")
    service_tier: str | None = None
    prompt_cache_options: PromptCacheOptions | None = Field(
        default=None,
        description="Prompt caching options; mode explicit marks each CacheBoundary",
    )
    prompt_cache_retention: Literal["in_memory", "24h"] | None = None
    store: bool | None = None
    safety_identifier: str | None = Field(default=None, min_length=1)
    metadata: dict[str, str] | None = None
    extra_body: dict[str, Any] | None = None


class OpenAIChatSettings(StandardSettings, ChatRequestFields):
    """The ``openai-chat`` config schema: the settings of one entry, in OpenAI's terms.

    The request fields (``ChatRequestFields``), the reasoning level and the
    reply ceiling are fixed here, when the LLM is loaded; a request never
    changes them. ``reasoning_settings`` maps a reasoning level to the
    request fields it sends instead of ``reasoning_effort``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1, description="Model name the server knows")
    base_url: str = Field(default=_DEFAULT_BASE_URL, min_length=1)
    assistant_prefill: bool = Field(
        default=False,
        description="Enable only on servers that honor continue_final_message and add_generation_prompt",
    )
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
    reasoning_field: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Message field the server puts readable reasoning text in, such as "
            "'reasoning_content' or 'reasoning'; an endpoint-specific extra that "
            "Connect writes. Unset: no readable reasoning text"
        ),
    )
    reasoning_settings: dict[str, ChatRequestFields] = Field(
        default_factory=dict,
        description="Request fields to send per reasoning level, instead of reasoning_effort",
    )
    instruction_role: Literal["system", "developer"] = "system"
    parallel_tool_calls: bool | None = None
    response_format: Literal["json_schema", "json_object"] | None = Field(
        default="json_schema",
        description="How an output type is asked for: a json_schema response format, "
        "json_object plus the schema in the last user message, or None for that instruction only",
    )
    prompt_cache_key: str | None = Field(
        default=None,
        min_length=1,
        description="Groups requests for prompt caching when the request has no cache_key; "
        "unset: a new random key per adapter",
    )

    @field_validator("base_url")
    @classmethod
    def _strip_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @property
    def audio_output(self) -> bool:
        """Whether the request asks for audio output."""
        return self.modalities is not None and "audio" in self.modalities


_OWNED_FIELDS = frozenset(
    {
        *ChatRequestFields.model_fields,
        "model",
        "messages",
        "tools",
        "tool_choice",
        "functions",  # the old form of tools and tool_choice
        "function_call",
        "parallel_tool_calls",
        "response_format",
        "prompt_cache_key",
        "reasoning_effort",
        "max_completion_tokens",
        "max_tokens",
        "stream",
        "stream_options",
        "continue_final_message",
        "add_generation_prompt",
    }
    - {"extra_body"}
)
"""The request fields the adapter sets itself; ``extra_body`` may not name them."""


def connection_options() -> dict[str, Any]:
    """A new pair of the SDK's default HTTP clients, as adapter options.

    Adapters given the pair share its connection pool and never close it;
    whoever builds the pair closes it.
    """
    return {
        "http_client": openai.DefaultAsyncHttpxClient(),
        "sync_http_client": openai.DefaultHttpxClient(),
    }


class OpenAIChatAdapter(LLMAdapterBase):
    """Adapter for the OpenAI Chat Completions API; see the module docstring.

    Building it checks the capabilities (the API key is read at each request,
    and the SDK clients are built at the first one): what this
    adapter can't serve (media other than images, audio, video and PDFs, audio
    other than WAV and MP3, audio or PDF links, media output other than images
    and the audio the settings turn on) is a ``ConfigError``. ``http_client`` and
    ``sync_http_client`` are borrowed, for shared connection pools and tests.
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
        settings: OpenAIChatSettings,
        capabilities: Capabilities,
        *,
        http_client: httpx.AsyncClient | None = None,
        sync_http_client: httpx.Client | None = None,
    ) -> None:
        check_standard_settings(ADAPTER_NAME, settings, capabilities)
        settings = effective_settings(ADAPTER_NAME, settings)  # the only settings read below
        # checked on the level's settings: a level may set modalities or audio
        if settings.audio_output and settings.audio is None:
            raise ConfigError(
                f"{ADAPTER_NAME}: modalities with audio need the audio setting (voice and format)"
            )
        _check_capabilities(capabilities, settings)
        for fields in (settings, *settings.reasoning_settings.values()):
            check_extra_fields(ADAPTER_NAME, "extra_body", fields.extra_body or {}, _OWNED_FIELDS)
        # the SDK client options but the key, which is read at each request
        self._options: dict[str, Any] = {
            "organization": settings.organization,
            "project": settings.project,
            "base_url": settings.base_url,
            "max_retries": 0,  # the LLM class is the only retry owner
            "default_headers": settings.default_headers or None,
            "timeout": settings.timeout,
        }
        self.settings = settings
        self.capabilities = capabilities
        self.supports_assistant_prefill = settings.assistant_prefill
        self._rejected = RejectedMedia()  # the attachments this model refused
        self.max_output_tokens = settings.max_output_tokens
        self._prompt_cache_key = settings.prompt_cache_key or uuid.uuid4().hex
        self._http_client = http_client
        self._sync_http_client = sync_http_client
        # the SDK clients: each built at its first request, with the key read then
        self._client: openai.AsyncOpenAI | None = None
        self._sync_client: openai.OpenAI | None = None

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
        """Send ``request`` as one Chat Completions call."""
        assert self._sync_client is not None  # built by send
        body, wrapped = self._body(request)
        try:
            completion = self._sync_client.chat.completions.create(**body)
        except (openai.OpenAIError, httpx.HTTPError) as exc:
            raise self._request_failure(exc, request) from exc
        except ValueError as exc:  # a reply body the SDK could not decode
            raise _invalid_reply(exc) from exc
        return self._response(request, completion, wrapped)

    async def _asend_once(self, request: LLMRequest) -> LLMResponse:
        """Async twin of ``_send_once``."""
        assert self._client is not None  # built by asend
        body, wrapped = self._body(request)
        try:
            completion = await self._client.chat.completions.create(**body)
        except (openai.OpenAIError, httpx.HTTPError) as exc:
            raise self._request_failure(exc, request) from exc
        except ValueError as exc:  # a reply body the SDK could not decode
            raise _invalid_reply(exc) from exc
        return self._response(request, completion, wrapped)

    def _request_failure(
        self, exc: openai.OpenAIError | httpx.HTTPError, request: LLMRequest
    ) -> ModelError:
        failure = _failure(exc, request)
        if (
            request.assistant_prefill
            and isinstance(exc, openai.APIStatusError)
            and exc.status_code in (400, 422)
            and not isinstance(failure, ContextExceeded)
        ):
            self.supports_assistant_prefill = False
            logging.getLogger(__name__).warning(
                "Assistant prefill rejected (HTTP %d), disabling it for this adapter",
                exc.status_code,
            )
            return PrefillRejected(str(failure))
        return failure

    # ---- request ----

    def _body(self, request: LLMRequest) -> tuple[dict[str, Any], bool]:
        """The keyword arguments of ``chat.completions.create``, and whether the answer is wrapped."""
        settings = self.settings
        messages: list[dict[str, Any]] = []
        options = settings.prompt_cache_options
        explicit_cache = options is not None and options.mode == "explicit"
        marks: list[dict[str, Any]] = []
        turns = request.turns
        if request.assistant_prefill:
            # Move the open turn past trailing instructions and cache hints.
            # A new input or an edited prefix requires normal feedback instead.
            i = len(turns) - 1
            while i >= 0 and isinstance(turns[i], (Instructions, CacheBoundary)):
                i -= 1
            if not self.supports_assistant_prefill or i < 0 or not isinstance(turns[i], Output):
                raise PrefillRejected("No trailing assistant turn to continue")
            turns = (*turns[:i], *turns[i + 1 :], turns[i])
        for turn in turns:
            if isinstance(turn, Instructions):
                messages.append({"role": settings.instruction_role, "content": turn.text})
            elif isinstance(turn, Input):
                messages.extend(_input_messages(turn))
            elif isinstance(turn, Output):
                message = _assistant_message(turn, time.time())
                if message is not None:
                    messages.append(message)
            elif isinstance(turn, CacheBoundary) and explicit_cache:
                part = _mark_cache_breakpoint(messages)
                if part is not None and all(part is not mark for mark in marks):
                    marks.append(part)
            # otherwise OpenAI caches prompt prefixes on its own
        keep_last_breakpoints(marks, "prompt_cache_breakpoint", _MAX_CACHE_BREAKPOINTS)
        body: dict[str, Any] = {
            "model": settings.model,
            "messages": messages,
            **request_fields(settings, ChatRequestFields),
        }
        if request.assistant_prefill:
            if (
                not messages
                or messages[-1]["role"] != "assistant"
                or messages[-1].get("content") != request.assistant_prefill
                or messages[-1].get("tool_calls")
            ):
                raise PrefillRejected("Expected the exact cut-off assistant text")
            merge_fields(
                body,
                {"extra_body": {"continue_final_message": True, "add_generation_prompt": False}},
            )
        level = settings.reasoning_level
        merge_fields(
            body,
            {
                "reasoning_effort": None if level in settings.reasoning_settings else level,
                "max_completion_tokens": settings.max_output_tokens,
                "prompt_cache_key": self._cache_key(request),
            },
        )
        if request.tools:
            body["tools"] = [_tool(tool) for tool in request.tools]
            merge_fields(body, {"parallel_tool_calls": settings.parallel_tool_calls})
            if request.tool_use == "must_not":
                body["tool_choice"] = "none"
        wrapped = False
        if request.output_type is not None:
            wrapped = self._structured_output(
                request.output_type, body, assistant_prefill=request.assistant_prefill
            )
        header = settings.cache_key_header
        if header is not None and header.lower() not in {
            name.lower() for name in settings.default_headers
        }:
            body["extra_headers"] = {header: self._cache_key(request)}
        return body, wrapped

    def _structured_output(
        self,
        output_type: type[BaseModel],
        body: dict[str, Any],
        *,
        assistant_prefill: str | None = None,
    ) -> bool:
        """Ask for ``output_type`` in ``body``; whether its schema is wrapped in an object."""
        schema = output_type.model_json_schema()
        response_format = self.settings.response_format
        # both formats take an object root only
        wrapped = _wrapped_schema(schema) if response_format is not None else None
        schema = wrapped or schema
        if response_format == "json_schema":
            strict = _strict_schema(schema)
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": _schema_name(output_type),
                    "schema": strict if strict is not None else schema,
                    "strict": strict is not None,
                },
            }
            return wrapped is not None
        if assistant_prefill:
            raise PrefillRejected(
                "Assistant prefill with structured output requires json_schema response_format"
            )
        if response_format == "json_object":
            body["response_format"] = {"type": "json_object"}
        add_user_text(body["messages"], json_instruction(schema))
        return wrapped is not None

    # ---- response ----

    def _response(self, request: LLMRequest, completion: Any, wrapped: bool) -> LLMResponse:
        """The response for ``completion``: parsed, or the failure it stands for."""
        if not isinstance(completion, ChatCompletion):
            raise BadRequest(
                f"{ADAPTER_NAME}: invalid reply: expected a ChatCompletion object, "
                f"got {type(completion).__name__}"
            )
        if not completion.choices:
            raise BadRequest(f"{ADAPTER_NAME}: the server returned no choices")
        choice = completion.choices[0]
        message = choice.message
        content = message.content
        refusal = message.refusal
        parts: list[OutputPart] = []
        extras = _extras(message)
        images = extras.pop("images", None)  # generated images: parts, not data to send back
        reasoning = _reasoning_text(extras, self.settings.reasoning_field)
        if reasoning or extras:
            parts.append(Reasoning(text=reasoning, native=extras or None))
        if content:
            parts.append(Text(text=content))
        parts.extend(_image_parts(images))
        parts.extend(self._audio_parts(message.audio))
        reason = choice.finish_reason
        # a custom (non-function) tool call is left out; NOOA tools are functions
        calls = [call for call in message.tool_calls or [] if call.type == "function"]
        ids = [plain_call_id(call.id) for call in calls]
        taken = call_ids(request) | {call_id for call_id in ids if call_id}
        for i, call in enumerate(calls):
            parts.append(
                ToolCall(
                    id=ids[i] or new_call_id(i, taken),
                    name=call.function.name,
                    arguments=call.function.arguments,
                    native=_extras(call) or None,
                )
            )
        response = LLMResponse(
            output=Output(parts=tuple(parts)),
            raw_response=completion,
            usage=_usage(completion.usage, self.settings.cost_field),
            model_name=completion.model or self.settings.model,
        )
        if reason == "length":
            limit = OutputLimit
            if (
                self.supports_assistant_prefill
                and content
                and not (message.tool_calls or images or message.audio)
            ):
                limit = ContinuableOutputLimit
            raise limit(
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
        has_calls = any(isinstance(p, ToolCall) for p in parts)
        if request.output_type is None:
            return response
        if has_calls and (request.tool_use != "must_not" or not content):
            # A turn that calls tools is not the answer yet. With "must_not"
            # the LLM class removes the calls, and reports a reply of calls only.
            return response
        parse_text = (
            f"{request.assistant_prefill}{content or ''}" if request.assistant_prefill else content
        )
        parsed = _parse(request.output_type, parse_text, response, wrapped=wrapped)
        return response.model_copy(update={"parsed": parsed})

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


# ---- capabilities ----


def _check_capabilities(capabilities: Capabilities, settings: OpenAIChatSettings) -> None:
    """Raise ``ConfigError`` when ``capabilities`` list something this adapter can't serve."""
    problems = []
    for key, support in capabilities.media_input.items():
        kind = key.split("/")[0]
        if kind in ("image", "video"):
            continue
        if kind == "audio":
            if support.url:
                problems.append(f"{key} as links (the API takes audio inline only)")
            if audio_format_name(key) not in INPUT_AUDIO_FORMATS:
                problems.append(
                    f"{key} (the API takes WAV and MP3 audio only; list audio/wav and audio/mpeg)"
                )
        elif key == _PDF:
            if support.url:
                problems.append(f"{key} as links (the API takes PDFs inline only)")
        else:
            problems.append(f"{key} (the API takes images, audio, video and PDFs only)")
    other_output = [
        key for key in capabilities.media_output if key.split("/")[0] not in ("image", "audio")
    ]
    if other_output:
        problems.append(
            f"media output {', '.join(other_output)} (the API produces only images and audio)"
        )
    if capabilities.produces("image") and "image" not in (settings.modalities or ()):
        problems.append("image output without image in modalities")
    if settings.audio is not None:
        produced = _AUDIO_OUTPUT_TYPES[settings.audio.format]
        wrong = [
            key
            for key in capabilities.media_output
            if key.startswith("audio/") and key != "audio/*" and normalized_mime(key) != produced
        ]
        if wrong:
            problems.append(
                f"media output {', '.join(wrong)} (the audio format "
                f"{settings.audio.format} produces {produced})"
            )
    if capabilities.produces("audio") and not settings.audio_output:
        problems.append("audio output without modalities [text, audio] and the audio setting")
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
        if isinstance(part.content, str):
            messages.append(_tool_message(part.tool_call_id, part.content))
            continue
        tool_call_id = _wire_id(part.tool_call_id)
        texts = [item for item in part.content if isinstance(item, str)]
        media = [item for item in part.content if not isinstance(item, str)]
        text = "\n".join(texts)
        if media:
            note = "[the media of this result follow in the next user message]"
            text = f"{text}\n{note}" if text else note
            user.append({"type": "text", "text": f"[media of tool result {tool_call_id}]"})
            user.extend(_content_part(item) for item in media)
        messages.append(_tool_message(part.tool_call_id, text))
    if user:
        messages.append({"role": "user", "content": user})
    return messages


def _tool_message(tool_call_id: str, text: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": _wire_id(tool_call_id), "content": text}


_MAX_ID_LENGTH = 40  # the longest tool-call id Chat Completions takes


def _wire_id(tool_call_id: str) -> str:
    """The tool-call id to send: ``tool_call_id`` itself, or a short stable stand-in if too long."""
    if len(tool_call_id) <= _MAX_ID_LENGTH:
        return tool_call_id
    digest = hashlib.sha256(tool_call_id.encode()).hexdigest()
    return f"call_{digest[:32]}"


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
        return {"type": "video_url", "video_url": {"url": item.data_url}}
    if isinstance(item, File) and normalized_mime(item.media_type) == _PDF:
        if not inline:
            raise _unsendable(item, "PDFs must be inline")
        filename = str(item.vendor_metadata.get("filename") or "document.pdf")
        return {"type": "file", "file": {"filename": filename, "file_data": item.data_url}}
    raise _unsendable(item, "the API takes no such content")


def _unsendable(item: Media, reason: str) -> ModelError:
    # type and media type only: the item's repr reads its data, which may be malformed
    return BadRequest(
        f"{ADAPTER_NAME} can't send {type(item).__name__} {item.media_type}: {reason}"
    )


def _base64(item: Media) -> str:
    try:
        return item.base64_data()
    except ValueError as exc:
        raise _unsendable(item, "inline content must be base64") from exc


def _assistant_message(turn: Output, now: float) -> dict[str, Any] | None:
    """The assistant message for an earlier output, with the server's own fields put back.

    Reasoning without ``native`` data is left out (``None`` when nothing is
    left). An audio transcript goes back as the reference to its audio until
    ``expires_at``, else as text; ``Audio`` parts are not sent.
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
            call = {
                "id": _wire_id(part.id),
                "type": "function",
                "function": {"name": part.name, "arguments": part.arguments},
            }
            if isinstance(part.native, Mapping):
                call = {**cast(dict[str, Any], json_containers(part.native)), **call}
            calls.append(call)
    message: dict[str, Any] = {}
    for part in turn.parts:
        if isinstance(part, Reasoning) and isinstance(part.native, Mapping):
            message.update(cast(dict[str, Any], json_containers(part.native)))
    if not text and not calls and audio_id is None and not message:
        return None  # it held only reasoning without the server's fields to send back
    message.update({"role": "assistant", "content": text or None})
    if audio_id is not None:
        message["audio"] = {"id": audio_id}
    if calls:
        message["tool_calls"] = calls
    return message


def _audio_reference(part: Text, now: float) -> str | None:
    """The id of the audio a transcript part stands for, while the API still keeps it."""
    native = part.native
    if not isinstance(native, Mapping) or not isinstance(native.get("audio_id"), str):
        return None
    expires_at = native.get("expires_at")
    if isinstance(expires_at, int | float) and expires_at <= now:
        return None
    return native["audio_id"]


_BREAKPOINT_PARTS = frozenset({"text", "image_url", "input_audio", "file"})


def _mark_cache_breakpoint(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Put an explicit ``prompt_cache_breakpoint`` on the last content part that takes one.

    Text content becomes one text part, so it can carry the mark. Returns the
    marked part, or ``None``.
    """
    for message in reversed(messages):
        content = message.get("content")
        if isinstance(content, str) and content:
            text_part: dict[str, Any] = {"type": "text", "text": content}
            content = message["content"] = [text_part]
        if not isinstance(content, list):
            continue
        for part in reversed(content):
            if part.get("type") in _BREAKPOINT_PARTS:
                part["prompt_cache_breakpoint"] = {"mode": "explicit"}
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


# ---- OpenAI's JSON schema rules ----

_ANSWER_FIELD = "value"
"""The property a non-object answer is wrapped in, so the schema's root is an object."""


def _schema_name(output_type: type[BaseModel]) -> str:
    """The output type's name, cut to what OpenAI takes as a schema name (``[A-Za-z0-9_-]{1,64}``)."""
    # snapshot: allow OpenAI schema names have a 64-character protocol limit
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
    defs = {key: inner.pop(key) for key in ("$defs", "definitions") if key in inner}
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

_ANNOTATION_KEYWORDS = frozenset({"title", "description", "default", "examples"})
"""Keys beside a ``$ref`` that may replace the referenced schema's own; they constrain nothing."""


def _strict_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
    """``schema`` made fit for strict mode, or ``None`` when it can't be.

    Strict mode is OpenAI's (structured outputs and strict function tools).
    It needs every object to list all its properties as required and
    to forbid others. Like the openai SDK's own conversion, this walks only
    the schema's keywords (``$defs``, ``properties``, ``items``, ``anyOf``,
    ``allOf``), sets ``additionalProperties: false`` on nodes of type
    ``object``, drops ``null`` defaults and replaces a ``$ref`` that has other
    keys beside it (a nested model with a description, or the root of a
    recursive model) with the schema it points to. Unlike the SDK it does not
    make optional fields required, which would change the type: a schema with
    optional fields or open objects (such as ``dict`` fields), a ``$ref``
    with other keys inside the schema it points to, or a ``$ref`` whose
    sibling keys change a constraint of the schema it points to (other than
    ``title``, ``description``, ``default`` and ``examples``), is sent as it is,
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
        if any(
            key in target and target[key] != value
            for key, value in rest.items()
            if key not in _ANNOTATION_KEYWORDS
        ):
            raise _NotStrict("a $ref whose siblings change a constraint")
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


def _extras(item: Any) -> dict[str, Any]:
    """The fields of a reply object that the API does not define, as received.

    Fields whose value is ``null`` carry nothing and are left out.
    """
    extra = getattr(item, "model_extra", None) or {}
    return {key: value for key, value in extra.items() if value is not None}


def _image_parts(images: Any) -> list[Image]:
    """The ``Image`` parts for the reply's ``message.images`` (data URLs or links).

    OpenRouter's image models answer with ``images``: a list of
    ``{"type": "image_url", "image_url": {"url": ...}}``.
    """
    parts = []
    for item in images or []:
        url = item["image_url"]["url"]
        if url[:5].lower() == "data:":
            media_type = url[5:].split(";", 1)[0].split(",", 1)[0]
            parts.append(Image(data_url=url, media_type=media_type or "image/png"))
        else:
            parts.append(Image.from_url(url))
    return parts


def _reasoning_text(extras: Mapping[str, Any], field: str | None) -> str:
    """The readable reasoning in the message field ``field`` names, else ``""``."""
    value = extras.get(field) if field is not None else None
    return value if isinstance(value, str) else ""


def _parse(
    output_type: type[BaseModel], content: str | None, response: LLMResponse, *, wrapped: bool
) -> BaseModel:
    """The answer validated into ``output_type``; ``InvalidOutput`` when it does not fit.

    ``wrapped``: the answer was asked for inside an object (``_wrapped_schema``).
    ``response`` is the reply, carried by ``InvalidOutput``.
    """
    text = strip_fence(content or "")
    if wrapped:
        text = _unwrapped_answer(text)
    try:
        return output_type.model_validate_json(text)
    except ValidationError as exc:
        raise invalid_output(ADAPTER_NAME, output_type, exc, response) from exc


def _usage(usage: Any, cost_field: str | None) -> LLMUsage | None:
    if usage is None:
        return None
    prompt = getattr(usage, "prompt_tokens_details", None)
    completion = getattr(usage, "completion_tokens_details", None)
    cost = _field(usage, cost_field) if cost_field is not None else None
    return LLMUsage(
        input_tokens=usage_count(getattr(usage, "prompt_tokens", None)),
        output_tokens=usage_count(getattr(usage, "completion_tokens", None)),
        cached_input_tokens=usage_count(getattr(prompt, "cached_tokens", None)),
        cache_write_input_tokens=usage_count(getattr(prompt, "cache_write_tokens", None)),
        reasoning_tokens=usage_count(getattr(completion, "reasoning_tokens", None)),
        cost_usd=cost,  # pyright: ignore[reportArgumentType]  (LLMUsage validates it)
    )


def _field(item: Any, path: str) -> object:
    """The value at the dotted ``path`` in a reply object, else ``None``.

    Each step reads a field of an SDK object (one the API defines or one it
    does not) or a key of a mapping.
    """
    value: object = item
    for key in path.split("."):
        if isinstance(value, Mapping):
            value = value.get(key)
        elif isinstance(value, BaseModel):
            extra = value.model_extra or {}
            value = extra[key] if key in extra else getattr(value, key, None)
        else:
            return None
    return value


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


def _ceiling_alone_fits(message: str) -> bool:
    """Whether an error about a too-large reply ceiling states a ceiling that fits the window.

    vLLM says ``'max_tokens' is too large: 4096. This model's maximum
    context length is 32768 tokens and your request has 30000 input
    tokens`` both when the ceiling alone exceeds the window and when only
    the prompt and the ceiling together do. Only when the message states
    both numbers and the ceiling is at most the window is it the prompt
    that is too long; otherwise (no numbers) this is ``False``.
    """
    text = message.lower()
    ceiling = _CEILING_VALUE.search(text)
    window = _CONTEXT_WINDOW.search(text)
    if ceiling is None or window is None:
        return False
    return int(ceiling.group(1)) <= int(window.group(1))


def _failure(exc: openai.OpenAIError | httpx.HTTPError, request: LLMRequest) -> ModelError:
    """The ``ModelError`` that stands for an SDK or HTTP exception.

    Only those are mapped (beside a reply body the SDK could not decode, see
    ``_invalid_reply``); any other exception is a bug and propagates (the
    ``LLM`` class reports it).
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
            return MediaLimit(text, limit=stated_media_limit(message), retry_after=wait)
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


def _status_failure(status: int, code: str, message: str, request: LLMRequest) -> type[ModelError]:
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
    # The reply ceiling first: vLLM says "max_tokens is too large ... maximum
    # context length", which is about the ceiling set at load, not the prompt,
    # unless the ceiling it states fits the window: then the prompt and the
    # ceiling only exceed it together, and a shorter prompt fits.
    if ("max_tokens" in text or "max_completion_tokens" in text) and (
        "too large" in text or "at most" in text or "exceed" in text
    ):
        if _ceiling_alone_fits(text):
            return ContextExceeded
        return ConfigError  # the reply ceiling set at load is above what the model allows
    if any(phrase in text for phrase in _CONTEXT_PHRASES):
        return ContextExceeded
    media_error = image_error(text)
    if media_error is not None:
        return media_error
    return BadRequest
