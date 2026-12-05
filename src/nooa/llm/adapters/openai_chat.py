# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``openai-chat`` adapter: the OpenAI Chat Completions API, through the ``openai`` SDK.

It serves OpenAI and every server that speaks the same API (Azure OpenAI's
v1 endpoint, OpenRouter, vLLM, SGLang, NVIDIA Inference Hub, Gemini's
OpenAI-compatible endpoint). ``OpenAIChatSettings`` is its config schema.

How the request maps onto Chat Completions:

- ``Instructions`` become a ``system`` (or ``developer``, see
  ``instruction_role``) message at their place in the turns.
- An ``Input`` becomes ``tool`` messages for its tool results, then one
  ``user`` message with the rest of its parts. Tool messages take only text,
  so media in a tool result go into that ``user`` message, each group after
  a line naming the tool call it belongs to.
- Images become ``image_url`` parts (data URL or link), audio
  ``input_audio`` parts (inline WAV or MP3), PDFs ``file`` parts (inline) and
  video ``video_url`` parts (a part some compatible servers such as vLLM take;
  OpenAI itself takes no video). Anything else fails with ``BadRequest``
  before sending; the ``LLM`` class's history rule already replaced media the
  model can't take with a note. Two ``vendor_metadata`` keys are read: an
  image's ``detail`` (``auto``, ``low`` or ``high``; other values are not
  sent) and a PDF's ``filename`` (default ``document.pdf``).
- An ``Output`` becomes an ``assistant`` message with its text parts joined
  by a newline and its tool calls (arguments sent exactly as the model wrote
  them). OpenAI itself returns no reasoning to send back; a ``Reasoning``
  part without ``native`` data is left out. Audio the model produced goes
  back as the API's reference to it (``audio: {id}``) until the API's
  ``expires_at``, after that as its transcript; the ``Audio`` part itself is
  not sent (assistant messages take no audio content).
- Compatible servers add fields the API does not define, to the assistant
  message (such as ``reasoning_content`` or ``reasoning_details``) or to a
  tool call (such as ``extra_content``, where Gemini keeps its thought
  signature). The adapter keeps every such field it does not know, with its
  value as received: message fields in the ``native`` data of a
  ``Reasoning`` part, tool-call fields in the ``ToolCall``'s ``native`` data.
  It sends them back unchanged in the assistant message of a later request;
  the ``LLM`` class's history rule drops them when another adapter or model
  wrote the output.
- ``CacheBoundary`` sends nothing by default: OpenAI caches long prompt
  prefixes on its own. With ``prompt_cache_options`` in ``explicit`` mode,
  the last content part before each boundary gets an explicit
  ``prompt_cache_breakpoint``; the API takes at most four per request, so
  only the last four boundaries are marked.
- An ``output_type`` becomes a strict ``json_schema`` response format when
  the ``response_format`` setting is ``json_schema``, ``json_object`` with
  the schema in a last instruction message when it is ``json_object``, and
  only that instruction when it is unset (for servers with neither). The
  answer is validated into the type; a reply that calls tools is not the
  answer yet, so its ``parsed`` is ``None``.
- Tools are sent without a ``tool_choice``: the model may call one of them
  or answer (the API's default, ``auto``).

Audio output: with ``modalities`` including ``audio`` and the ``audio``
setting (voice and format, in OpenAI's terms), the reply's ``message.audio``
becomes an ``Audio`` part (the format's media type) followed by a ``Text``
part with its transcript, whose ``native`` data keeps the audio's id and
expiry for the replay above. Capabilities may list ``audio`` in
``media_output`` only with those settings, and no other kind.

Chat Completions takes tool-call ids of at most 40 characters, but a history
written by another provider can hold longer ones. Such an id is sent as
``call_`` and the first 32 hex digits of its SHA-256, in the assistant
message and in its tool result alike, so the pair still matches and the
same id always maps to the same short one. Shorter ids are sent as they are,
and ids in the reply are kept as the model wrote them.

A tool call without an id (some compatible servers send none) gets
``call_<n>``, ``n`` being its position in the reply, so its tool result can
name it. A reply cut off at the reply ceiling (finish reason ``length``)
raises ``OutputLimit`` with the partial response; one stopped by the
content filter (``content_filter``) or carrying the model's ``refusal``
raises ``Refused``, with the refusal or ``content_filter`` as its reason and
the partial response. Any other finish reason, or none, is a complete
reply. A reply that does not have the shape of the API's response fails
with ``BadRequest``.

The reply ceiling is always sent as ``max_completion_tokens``: servers that
only accept ``max_tokens`` are not supported by this adapter (``litellm-chat``
covers those).

``prompt_cache_key`` is sent with every request: OpenAI routes requests with
the same key and prompt prefix to the same cache. Left unset, each adapter
instance makes its own random key, so each loaded ``LLM`` has its own cache
routing; an entry that sets it shares the key.

Retries are the ``LLM`` class's job: the SDK clients are built with
``max_retries=0``. HTTP clients passed in are borrowed: the adapter never
closes them, so several adapters can share one connection pool
(``connection_options`` builds such a pair).
"""

from __future__ import annotations

import hashlib
import math
import time
import uuid
from collections.abc import Mapping
from typing import Any, Literal

import httpx
import openai
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from nooa._immutable_json import json_containers
from nooa.llm.adapters._openai_schema import schema_name, strict_schema
from nooa.llm.adapters._shared import (
    check_tool_name,
    has_media,
    json_instruction,
    keep_last_breakpoints,
    read_api_key,
    retry_after,
    should_not_retry,
    strip_fence,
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

__all__ = ["AudioOutput", "OpenAIChatAdapter", "OpenAIChatSettings", "connection_options"]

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


class OpenAIChatSettings(BaseModel):
    """The ``openai-chat`` config schema: the settings of one entry, in OpenAI's terms.

    Sampling, reasoning and the reply ceiling are fixed here, when the LLM is
    loaded; a request never changes them. Settings left ``None`` are not sent,
    so the server's default applies.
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

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    stop: tuple[str, ...] = ()
    seed: int | None = None
    max_completion_tokens: int | None = Field(default=None, gt=0, description="Reply ceiling")
    reasoning_effort: str | None = Field(default=None, min_length=1)
    verbosity: Literal["low", "medium", "high"] | None = None
    instruction_role: Literal["system", "developer"] = "system"
    parallel_tool_calls: bool | None = None
    response_format: Literal["json_schema", "json_object"] | None = Field(
        default=None,
        description="How an output type is asked for; unset: only an instruction with the schema",
    )
    modalities: tuple[Literal["text", "audio"], ...] | None = None
    audio: AudioOutput | None = Field(default=None, description="Voice and format of audio output")
    service_tier: str | None = None
    prompt_cache_options: PromptCacheOptions | None = Field(
        default=None,
        description="Prompt caching options; mode explicit marks each CacheBoundary",
    )
    prompt_cache_retention: Literal["in_memory", "24h"] | None = None
    prompt_cache_key: str | None = Field(
        default=None,
        min_length=1,
        description="Groups requests for prompt caching; unset: a new random key per adapter",
    )
    store: bool | None = None
    safety_identifier: str | None = Field(default=None, min_length=1)
    metadata: dict[str, str] | None = None
    extra_body: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra request fields for compatible servers, sent as given",
    )

    @field_validator("base_url")
    @classmethod
    def _strip_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @model_validator(mode="after")
    def _check_audio(self) -> OpenAIChatSettings:
        if self.modalities is not None and "audio" in self.modalities and self.audio is None:
            raise ValueError("modalities with audio need the audio setting (voice and format)")
        return self

    @property
    def audio_output(self) -> bool:
        """Whether the request asks for audio output."""
        return self.modalities is not None and "audio" in self.modalities


def connection_options() -> dict[str, Any]:
    """A new pair of the SDK's default HTTP clients, as adapter options.

    Adapters given the pair share its connection pool and never close it;
    whoever builds the pair closes it.
    """
    return {
        "http_client": openai.DefaultAsyncHttpxClient(),
        "sync_http_client": openai.DefaultHttpxClient(),
    }


class OpenAIChatAdapter:
    """Adapter for the OpenAI Chat Completions API; see the module docstring.

    The API key is read from ``settings.api_key_env`` here, once; a missing
    key raises ``ConfigError``. So do capabilities this
    adapter can't serve (media types other than images, audio, video and
    PDFs, audio other than WAV and MP3, audio or PDFs as links, media output other than
    audio, or audio output the settings don't turn on). ``http_client`` and ``sync_http_client`` replace the SDK's own
    HTTP clients, for shared connection pools and for tests; the adapter
    never closes them.
    """

    def __init__(
        self,
        settings: OpenAIChatSettings,
        capabilities: Capabilities,
        *,
        http_client: httpx.AsyncClient | None = None,
        sync_http_client: httpx.Client | None = None,
    ) -> None:
        _check_capabilities(capabilities, settings)
        # without a key variable the SDK still needs some key; each request drops the header
        api_key = read_api_key(ADAPTER_NAME, settings.api_key_env) or "no-key"
        options: dict[str, Any] = {
            "api_key": api_key,
            "organization": settings.organization,
            "project": settings.project,
            "base_url": settings.base_url,
            "timeout": settings.timeout,
            "max_retries": 0,  # the LLM class is the only retry owner
            "default_headers": settings.default_headers or None,
        }
        self.settings = settings
        self.capabilities = capabilities
        self._prompt_cache_key = settings.prompt_cache_key or uuid.uuid4().hex
        self._client = openai.AsyncOpenAI(**options, http_client=http_client)
        self._sync_client = openai.OpenAI(**options, http_client=sync_http_client)

    def send(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` as one Chat Completions call."""
        body = self._body(request)
        try:
            completion = self._sync_client.chat.completions.create(**body)
        except (openai.OpenAIError, httpx.HTTPError) as exc:
            raise _failure(exc, request) from exc
        return self._response(request, completion)

    async def asend(self, request: LLMRequest) -> LLMResponse:
        """Async twin of ``send``."""
        body = self._body(request)
        try:
            completion = await self._client.chat.completions.create(**body)
        except (openai.OpenAIError, httpx.HTTPError) as exc:
            raise _failure(exc, request) from exc
        return self._response(request, completion)

    # ---- request ----

    def _body(self, request: LLMRequest) -> dict[str, Any]:
        """The keyword arguments of ``chat.completions.create`` for ``request``."""
        settings = self.settings
        messages: list[dict[str, Any]] = []
        options = settings.prompt_cache_options
        explicit_cache = options is not None and options.mode == "explicit"
        marks: list[dict[str, Any]] = []
        for turn in request.turns:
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
        body: dict[str, Any] = {"model": settings.model, "messages": messages}
        if request.tools:
            body["tools"] = [_tool(tool) for tool in request.tools]
            if settings.parallel_tool_calls is not None:
                body["parallel_tool_calls"] = settings.parallel_tool_calls
        if request.output_type is not None:
            self._structured_output(request.output_type, body)
        for key in (
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "reasoning_effort",
            "verbosity",
            "service_tier",
            "prompt_cache_retention",
            "store",
            "safety_identifier",
            "metadata",
        ):
            value = getattr(settings, key)
            if value is not None:
                body[key] = value
        body["prompt_cache_key"] = self._prompt_cache_key
        if settings.modalities is not None:
            body["modalities"] = list(settings.modalities)
        if settings.audio is not None:
            body["audio"] = settings.audio.model_dump()
        if options is not None and (cache := options.model_dump(exclude_none=True)):
            body["prompt_cache_options"] = cache
        if settings.stop:
            body["stop"] = list(settings.stop)
        if settings.max_completion_tokens is not None:
            body["max_completion_tokens"] = settings.max_completion_tokens
        if settings.extra_body:
            body["extra_body"] = settings.extra_body
        if settings.api_key_env is None:
            body["extra_headers"] = {"Authorization": openai.omit}
        return body

    def _structured_output(self, output_type: type[BaseModel], body: dict[str, Any]) -> None:
        schema = output_type.model_json_schema()
        response_format = self.settings.response_format
        if response_format == "json_schema":
            strict = strict_schema(schema)
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name(output_type),
                    "schema": strict if strict is not None else schema,
                    "strict": strict is not None,
                },
            }
            return
        if response_format == "json_object":
            body["response_format"] = {"type": "json_object"}
        body["messages"].append(
            {"role": self.settings.instruction_role, "content": json_instruction(schema)}
        )

    # ---- response ----

    def _response(self, request: LLMRequest, completion: Any) -> LLMResponse:
        """The response for ``completion``; a reply without the API's shape is ``BadRequest``.

        The SDK does not validate replies, so the mapping checks the shape it
        reads, and the reply's values are validated as they go into the
        response's types. Any other exception is a bug and propagates.
        """
        try:
            return self._map_response(request, completion)
        except ValidationError as exc:
            raise _bad_shape(f"{exc.error_count()} invalid value(s): {exc}") from exc

    def _map_response(self, request: LLMRequest, completion: Any) -> LLMResponse:
        choices = getattr(completion, "choices", None)
        if not isinstance(choices, list):
            raise _bad_shape("no list of choices")
        if not choices:
            raise BadRequest(f"{ADAPTER_NAME}: the server returned no choices")
        choice = choices[0]
        message = getattr(choice, "message", None)
        if not isinstance(message, BaseModel):  # the SDK keeps a value it can't read as is
            raise _bad_shape("a choice without a message")
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls is not None and not isinstance(tool_calls, list):
            raise _bad_shape("tool_calls that are not a list")
        content = getattr(message, "content", None)
        refusal = getattr(message, "refusal", None)
        parts: list[OutputPart] = []
        extras = _extras(message)
        reasoning = _reasoning_text(extras)
        if reasoning or extras:
            parts.append(Reasoning(text=reasoning, native=extras or None))
        if content:
            parts.append(Text(text=content))
        parts.extend(self._audio_parts(getattr(message, "audio", None)))
        for index, call in enumerate(tool_calls or []):
            function = getattr(call, "function", None)
            if function is None:  # a custom (non-function) tool call; NOOA tools are functions
                continue
            parts.append(
                ToolCall(
                    id=getattr(call, "id", None) or f"call_{index}",
                    name=getattr(function, "name", None),
                    arguments=getattr(function, "arguments", None),
                    native=_extras(call) or None,
                )
            )
        response = LLMResponse(
            output=Output(parts=tuple(parts)),
            raw_response=completion,
            usage=_usage(getattr(completion, "usage", None)),
            model_name=getattr(completion, "model", None) or self.settings.model,
        )
        reason = getattr(choice, "finish_reason", None)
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
        has_calls = any(isinstance(p, ToolCall) for p in parts)
        if request.output_type is None or has_calls:
            return response
        return response.model_copy(update={"parsed": _parse(request.output_type, content)})

    def _audio_parts(self, audio: Any) -> list[OutputPart]:
        """The ``Audio`` part and its transcript for the reply's ``message.audio``."""
        if audio is None:
            return []
        data = getattr(audio, "data", None)
        audio_id = getattr(audio, "id", None)
        if not isinstance(data, str) or not isinstance(audio_id, str):
            raise _bad_shape("audio without data or id")
        output_format = self.settings.audio.format if self.settings.audio else "wav"
        media_type = _AUDIO_OUTPUT_TYPES[output_format]
        native = {"audio_id": audio_id, "expires_at": getattr(audio, "expires_at", None)}
        return [
            Audio(data_url=f"data:{media_type};base64,{data}", media_type=media_type),
            Text(text=getattr(audio, "transcript", None) or "", native=native),
        ]


def _bad_shape(detail: str) -> ModelError:
    return BadRequest(f"{ADAPTER_NAME}: the server's reply does not have the API's shape: {detail}")


# ---- capabilities ----


def _check_capabilities(capabilities: Capabilities, settings: OpenAIChatSettings) -> None:
    """Raise ``ConfigError`` when ``capabilities`` list something this adapter can't serve."""
    problems = []
    for key, support in capabilities.media.items():
        kind = key.split("/")[0]
        if kind in ("image", "video"):
            continue
        if kind == "audio":
            if support.url:
                problems.append(f"{key} as links (the API takes audio inline only)")
            if key != "audio/*" and audio_format_name(key) not in INPUT_AUDIO_FORMATS:
                problems.append(f"{key} (the API takes WAV and MP3 audio only)")
        elif key == _PDF:
            if support.url:
                problems.append(f"{key} as links (the API takes PDFs inline only)")
        else:
            problems.append(f"{key} (the API takes images, audio, video and PDFs only)")
    other_output = sorted(set(capabilities.media_output) - {"audio"})
    if other_output:
        problems.append(f"media output {', '.join(other_output)} (the API produces only audio)")
    if "audio" in capabilities.media_output and not settings.audio_output:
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
    return BadRequest(f"{ADAPTER_NAME} can't send {item!r}: {reason}")


def _base64(item: Media) -> str:
    try:
        return item.base64_data()
    except ValueError as exc:
        raise _unsendable(item, "inline content must be base64") from exc


def _assistant_message(turn: Output, now: float) -> dict[str, Any] | None:
    """The assistant message for an earlier output, with the server's own fields put back.

    Text parts are joined by a newline. Reasoning without ``native`` data is
    left out. A transcript of audio the model produced goes back as the
    reference to that audio while the API keeps it (before ``expires_at``),
    else as text; ``Audio`` parts are not sent.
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
                call = {**json_containers(part.native), **call}
            calls.append(call)
    if not text and not calls and audio_id is None:
        return None  # it held only reasoning, which needs a message to go with
    message: dict[str, Any] = {}
    for part in turn.parts:
        if isinstance(part, Reasoning) and isinstance(part.native, Mapping):
            message.update(json_containers(part.native))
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
    """Put an explicit ``prompt_cache_breakpoint`` on the last content part of ``messages``.

    Text content becomes one text part, so it can carry the mark. Parts that
    can't carry one (``video_url``) and messages without content are passed
    over; with nothing to mark, nothing changes. Returns the marked part.
    """
    for message in reversed(messages):
        content = message.get("content")
        if isinstance(content, str) and content:
            content = message["content"] = [{"type": "text", "text": content}]
        if not isinstance(content, list):
            continue
        for part in reversed(content):
            if part.get("type") in _BREAKPOINT_PARTS:
                part["prompt_cache_breakpoint"] = {"mode": "explicit"}
                return part
    return None


def _tool(tool: Any) -> dict[str, Any]:
    check_tool_name(ADAPTER_NAME, tool.name)
    schema = tool.parameters_model.model_json_schema()
    strict = strict_schema(schema)
    function: dict[str, Any] = {
        "name": tool.name,
        "description": tool.description,
        "parameters": strict if strict is not None else schema,
    }
    if strict is not None:
        function["strict"] = True
    return {"type": "function", "function": function}


# ---- response helpers ----


def _extras(item: Any) -> dict[str, Any]:
    """The fields of a reply object that the API does not define, as received.

    Fields whose value is ``null`` carry nothing and are left out.
    """
    extra = getattr(item, "model_extra", None) or {}
    return {key: value for key, value in extra.items() if value is not None}


def _reasoning_text(extras: Mapping[str, Any]) -> str:
    """Readable reasoning that compatible servers add to the message, if any.

    vLLM and SGLang call it ``reasoning_content``, OpenRouter ``reasoning``.
    """
    for key in ("reasoning_content", "reasoning"):
        value = extras.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _parse(output_type: type[BaseModel], content: str | None) -> BaseModel:
    """The answer validated into ``output_type``; ``BadRequest`` when it does not fit."""
    text = strip_fence(content or "")
    try:
        return output_type.model_validate_json(text)
    except ValidationError as exc:
        raise BadRequest(
            f"{ADAPTER_NAME}: the answer does not fit {output_type.__name__}: "
            f"{exc.error_count()} validation error(s)",
        ) from exc


def _usage(usage: Any) -> LLMUsage | None:
    if usage is None:
        return None
    prompt = getattr(usage, "prompt_tokens_details", None)
    completion = getattr(usage, "completion_tokens_details", None)
    cost = (getattr(usage, "model_extra", None) or {}).get("cost")  # OpenRouter, in USD
    return LLMUsage(
        input_tokens=getattr(usage, "prompt_tokens", None) or 0,
        output_tokens=getattr(usage, "completion_tokens", None) or 0,
        cached_input_tokens=(getattr(prompt, "cached_tokens", None) or 0),
        cache_write_input_tokens=(getattr(prompt, "cache_write_tokens", None) or 0),
        reasoning_tokens=(getattr(completion, "reasoning_tokens", None) or 0),
        cost_usd=_cost(cost),
    )


def _cost(value: object) -> float | None:
    """The cost in USD a server sent (OpenRouter's ``usage.cost``), else ``None``.

    Most servers send none: the cost is then unknown, not 0.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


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


def _failure(exc: openai.OpenAIError | httpx.HTTPError, request: LLMRequest) -> ModelError:
    """The ``ModelError`` that stands for an SDK or HTTP exception.

    Only those are mapped; any other exception is a bug and propagates (the
    ``LLM`` class reports it).
    """
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        code, message = _error_details(exc.body)
        cls = _status_failure(status, code, message, request)
        if cls in (Transient, CallTimeout) and should_not_retry(exc.response.headers):
            cls = BadRequest
        detail = f": {message}" if message else ""
        return cls(
            f"{ADAPTER_NAME}: HTTP {status}{f' {code}' if code else ''}{detail}",
            retry_after=retry_after(exc.response.headers),
        )
    if isinstance(exc, (openai.APITimeoutError, httpx.TimeoutException)):
        return CallTimeout(f"{ADAPTER_NAME}: the request timed out")
    if isinstance(exc, (openai.APIConnectionError, httpx.TransportError)):
        cause = exc.__cause__ or exc
        return Transient(f"{ADAPTER_NAME}: connection failed: {cause}")
    return BadRequest(f"{ADAPTER_NAME}: the call failed: {type(exc).__name__}: {exc}")


def _error_details(body: object) -> tuple[str, str]:
    """The error code (or type) and message of an error body."""
    if isinstance(body, Mapping) and isinstance(body.get("error"), Mapping):
        body = body["error"]
    if not isinstance(body, Mapping):
        return "", str(body or "")
    code = body.get("code") or body.get("type") or ""
    message = body.get("message") or ""
    return str(code), str(message)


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
    # context length", which is about the ceiling set at load, not the prompt.
    if ("max_tokens" in text or "max_completion_tokens" in text) and (
        "too large" in text or "at most" in text or "exceed" in text
    ):
        return ConfigError  # the reply ceiling set at load is above what the model allows
    if any(phrase in text for phrase in _CONTEXT_PHRASES):
        return ContextExceeded
    if "image" in text:
        if "too large" in text or "too many" in text or "exceed" in text:
            return MediaLimit
        if "invalid" in text or "unsupported" in text or "could not" in text:
            return MediaRejected
    return BadRequest
