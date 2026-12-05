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
  fails with ``bad_request`` before sending; the ``LLM`` class's history rule
  already replaced media the model can't take with a note. Two
  ``vendor_metadata`` keys are read: an image's ``detail`` (``auto``, ``low``
  or ``high``) and a PDF's ``filename`` (default ``document.pdf``).
- An ``Output`` becomes an ``assistant`` message with its text parts joined
  by a newline and its tool calls (arguments sent exactly as the model wrote
  them). The reasoning LiteLLM returned (``thinking_blocks`` with their
  signatures, ``reasoning_content``) is kept as the ``native`` data of a
  ``Reasoning`` part and put back on the assistant message unchanged; LiteLLM
  turns ``thinking_blocks`` back into Anthropic's signed thinking blocks.
  ``reasoning_content`` goes back unless ``send_reasoning_content=False``:
  DeepSeek's tool loops need it, but some servers reject it in input.
  A tool call's ``provider_specific_fields`` (where LiteLLM keeps Gemini's
  thought signature) are kept as the ``ToolCall``'s ``native`` data and sent
  back the same way. The ``LLM`` class's history rule drops all of it when
  another adapter or model wrote the output.
- ``CacheBoundary`` puts ``cache_control: {"type": "ephemeral"}`` on the last
  content part before it (only on the last four boundaries: Anthropic takes
  at most four breakpoints per request). LiteLLM sends the mark to providers
  with explicit prompt caching (Anthropic, Bedrock) and strips it for
  OpenAI, which caches on its own. No marks go to ``gemini/`` and
  ``vertex_ai/`` models: there LiteLLM turns them into Gemini context
  caching, extra API calls that create a cache billed for its storage,
  while Gemini 2.5 already caches on its own. ``cache_control=False`` sends
  no marks, for servers that reject the field.
- An ``output_type`` becomes a strict ``json_schema`` response format when
  the capabilities list ``json_schema`` (LiteLLM translates it, for example
  into Anthropic's ``output_format``), else ``json_object`` with the schema
  in a last instruction message when they list ``json_object``, else only
  that instruction. The answer is validated into the type; a reply that calls
  tools is not the answer yet, so its ``parsed`` is ``None``.

Tool-call ids made of letters, digits, ``_`` and ``-`` are sent as they
are; any other id is replaced by a stable hash of it (``call_`` and 24 hex
digits), the same for a call and its result. LiteLLM's own rewrite of such
ids is not one-to-one (``call.1`` and ``call_1`` would become one id), so
it never applies.

A tool call without an id gets ``call_<n>``, ``n`` being its position in the
reply. The finish reason is ``tool_calls`` when the reply calls tools,
``length`` when it was cut off at the reply ceiling, ``stop`` for ``stop``
(or no reason) with some text or a refusal, and ``error`` for anything else:
the content filter, or a reply with no text, tool call or refusal. LiteLLM
reports many provider failures (Gemini's malformed function call, reasons
it doesn't know) as ``stop``, so an empty reply is the only sign of them;
with an ``output_type`` it fails with ``bad_request``. A reply that does
not have the shape of a LiteLLM response fails with ``bad_request``. The
cost is ``litellm.completion_cost`` of the response, LiteLLM's estimate from
its price table (0 when it has none). LiteLLM loads that table from the
network when it is imported unless ``LITELLM_LOCAL_MODEL_COST_MAP=True``,
which makes it use its packaged copy (the tests set it).

The key: ``api_key_env`` names the variable that holds it; a missing one is
``config``. With ``api_key_env=None`` LiteLLM looks for the provider's own
variable; a missing key there is ``config`` when the openai SDK reports it
(``openai/`` models) and ``auth`` when LiteLLM's own client raises it as an
authentication error. For a gateway on ``openai/`` that wants its own key,
set ``api_key_env`` to the gateway key's variable: the openai SDK sends no
request without a key.

Settings LiteLLM has no Chat Completions field for go into
``litellm_params``, passed as keyword arguments of ``litellm.completion``:
for example ``vertex_project``, ``vertex_location``, ``vertex_credentials``,
``aws_region_name`` or ``aws_profile_name``, so two entries can use
different projects or regions. Keys the adapter sets itself are rejected
when the settings load. ``extra_body`` instead goes into the provider's
request body as given.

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
- ``litellm.drop_params=True`` wins over the per-call ``drop_params=False``;
- global ``litellm.callbacks`` (such as NOOA's LiteLLM tracing) and the
  OpenInference LiteLLM instrumentation also see the adapter's calls, so a
  call can be traced next to the ``LLM`` class's own trace.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Literal

import httpx
import litellm
import openai
from litellm import exceptions as litellm_errors
from litellm.types.router import RetryPolicy
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from nooa.llm.capabilities import Capabilities
from nooa.llm.errors import FailureKind, LLMFailure
from nooa.llm.types import (
    CacheBoundary,
    Content,
    FinishReason,
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    Reasoning,
    Text,
    ToolCall,
    ToolResult,
)
from nooa.media import Audio, File, Image, Media, Video

__all__ = ["ADAPTER_NAME", "LiteLLMChatAdapter", "LiteLLMChatSettings"]

ADAPTER_NAME = "litellm-chat"
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_AUDIO_FORMATS = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
}
_STRUCTURED_FORMATS = frozenset({"json_schema", "json_object"})
_MAX_BREAKPOINTS = 4  # Anthropic's limit of cache_control marks per request
_REASONING_FIELDS = ("thinking_blocks", "reasoning_content")
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")
# Providers whose LiteLLM path turns cache_control into Gemini context caching
# (extra calls that create a billed cache), so the adapter sends no marks there.
_CONTEXT_CACHING_PREFIXES = frozenset({"gemini", "vertex_ai", "vertex_ai_beta"})
# Settings passed under their own name when they are set.
_OPTIONAL_PARAMS = (
    "api_base",
    "api_version",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "frequency_penalty",
    "presence_penalty",
    "stop",
    "seed",
    "user",
)
# Keyword arguments the adapter sets itself (or that change the reply's shape);
# ``litellm_params`` can't set them.
_RESERVED_PARAMS = frozenset(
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
        "api_base",
        "base_url",
        "api_key",
        "api_version",
        "extra_headers",
        "extra_body",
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
        "stream",
        "stream_options",
        "n",
        "mock_response",
    }
)


class LiteLLMChatSettings(BaseModel):
    """The ``litellm-chat`` config schema: the settings of one entry, in LiteLLM's terms.

    Sampling, reasoning and the reply ceiling are fixed here, when the LLM is
    loaded; a request never changes them. Settings left ``None`` are not
    passed, so LiteLLM's (and the provider's) default applies.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(
        min_length=1,
        description="LiteLLM model string with its provider prefix, e.g. anthropic/claude-sonnet-4-5",
    )
    api_base: str | None = Field(
        default=None, min_length=1, description="Endpoint URL; None: LiteLLM's default"
    )
    api_key_env: str | None = Field(
        default=None,
        description="Environment variable holding the API key; None: LiteLLM's own lookup",
    )
    api_version: str | None = Field(default=None, description="API version, e.g. for Azure")
    timeout: float = Field(default=600.0, gt=0, description="Seconds per request")
    extra_headers: dict[str, str] = Field(default_factory=dict)

    max_tokens: int | None = Field(default=None, gt=0, description="Reply ceiling")
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    top_k: int | None = Field(default=None, gt=0)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    stop: str | list[str] | None = Field(default=None, description="Stop sequence(s)")
    seed: int | None = None
    user: str | None = Field(default=None, min_length=1, description="End-user id for the provider")
    reasoning_effort: str | None = Field(
        default=None, min_length=1, description="LiteLLM maps it to each provider's control"
    )
    instruction_role: Literal["system", "developer"] = "system"
    parallel_tool_calls: bool | None = None
    drop_params: bool = Field(
        default=False,
        description="Let LiteLLM leave out parameters the provider doesn't take, "
        "instead of failing with config",
    )
    cache_control: bool = Field(
        default=True,
        description="Mark each CacheBoundary with cache_control (never sent to Gemini or Vertex AI)",
    )
    send_reasoning_content: bool = Field(
        default=True,
        description="Send reasoning_content back on earlier assistant messages "
        "(DeepSeek tool loops need it; some servers reject it)",
    )
    extra_body: dict[str, Any] = Field(
        default_factory=dict, description="Extra request-body fields, sent to the provider as given"
    )
    litellm_params: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra keyword arguments of litellm.completion, such as vertex_project, "
        "vertex_location, vertex_credentials, aws_region_name or aws_profile_name",
    )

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
    ``LLMFailure`` of kind ``config``. So do capabilities this adapter can't
    send (audio or PDFs as links, unknown structured-output formats).
    """

    def __init__(self, settings: LiteLLMChatSettings, capabilities: Capabilities) -> None:
        _check_capabilities(capabilities)
        self._api_key: str | None = None
        if settings.api_key_env is not None:
            self._api_key = os.environ.get(settings.api_key_env, "")
            if not self._api_key:
                raise LLMFailure(
                    "config",
                    f"{ADAPTER_NAME}: the API key variable {settings.api_key_env} is not set",
                )
        self.settings = settings
        self.capabilities = capabilities
        self.replay_scope = f"{ADAPTER_NAME}:{settings.api_base or 'default'}:{settings.model}"
        provider = settings.model.split("/", 1)[0].lower()
        self._cache_marks = settings.cache_control and provider not in _CONTEXT_CACHING_PREFIXES

    async def send(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` as one ``litellm.acompletion`` call."""
        kwargs = self._kwargs(request)
        try:
            completion = await litellm.acompletion(**kwargs)
        except _LIBRARY_ERRORS as exc:
            raise _failure(exc, request) from exc
        return self._response(request, completion)

    def send_sync(self, request: LLMRequest) -> LLMResponse:
        """Blocking twin of ``send``, through ``litellm.completion``."""
        kwargs = self._kwargs(request)
        try:
            completion = litellm.completion(**kwargs)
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
        for turn in request.turns:
            if isinstance(turn, Instructions):
                messages.append({"role": settings.instruction_role, "content": turn.text})
            elif isinstance(turn, Input):
                messages.extend(_input_messages(turn))
            elif isinstance(turn, Output):
                message = _assistant_message(turn, settings.send_reasoning_content)
                if message is not None:
                    messages.append(message)
            elif isinstance(turn, CacheBoundary) and self._cache_marks:
                part = _mark_cache_breakpoint(messages)
                if part is not None and all(part is not mark for mark in marks):
                    marks.append(part)
        _keep_last_breakpoints(marks)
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
            kwargs["tool_choice"] = _tool_choice(request.tool_choice)
            if settings.parallel_tool_calls is not None:
                kwargs["parallel_tool_calls"] = settings.parallel_tool_calls
        if request.output_type is not None:
            self._structured_output(request.output_type, kwargs)
        for key in _OPTIONAL_PARAMS:
            value = getattr(settings, key)
            if value is not None:
                kwargs[key] = list(value) if isinstance(value, list) else value
        if settings.reasoning_effort is not None:
            kwargs["reasoning_effort"] = settings.reasoning_effort
        if self._api_key is not None:
            kwargs["api_key"] = self._api_key
        if settings.extra_headers:
            kwargs["extra_headers"] = dict(settings.extra_headers)
        if settings.extra_body:
            kwargs["extra_body"] = _plain(settings.extra_body)
        for key, value in settings.litellm_params.items():
            kwargs[key] = _plain(value)
        return kwargs

    def _structured_output(self, output_type: type[BaseModel], kwargs: dict[str, Any]) -> None:
        schema = output_type.model_json_schema()
        formats = self.capabilities.structured_output
        if "json_schema" in formats:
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
        if "json_object" in formats:
            kwargs["response_format"] = {"type": "json_object"}
        kwargs["messages"].append(
            {
                "role": self.settings.instruction_role,
                "content": "Answer with only one JSON object that fits this JSON schema, "
                "with no other text:\n" + json.dumps(schema),
            }
        )

    # ---- response ----

    def _response(self, request: LLMRequest, completion: Any) -> LLMResponse:
        """The response for ``completion``; a reply without the expected shape is ``bad_request``.

        The mapping checks the shape it reads, and the reply's values are
        validated as they go into the response's types. Any other exception
        is a bug and propagates.
        """
        try:
            return self._map_response(request, completion)
        except ValidationError as exc:
            raise _bad_shape(f"{exc.error_count()} invalid value(s): {exc}") from exc

    def _map_response(self, request: LLMRequest, completion: Any) -> LLMResponse:
        if not isinstance(completion, litellm.ModelResponse):
            raise _bad_shape(f"a {type(completion).__name__}, not a ModelResponse")
        choices = getattr(completion, "choices", None)
        if not isinstance(choices, list):
            raise _bad_shape("no list of choices")
        if not choices:
            raise LLMFailure("bad_request", f"{ADAPTER_NAME}: the provider returned no choices")
        choice = choices[0]
        message = getattr(choice, "message", None)
        if not isinstance(message, BaseModel):
            raise _bad_shape("a choice without a message")
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls is not None and not isinstance(tool_calls, list):
            raise _bad_shape("tool_calls that are not a list")
        content = getattr(message, "content", None)
        refusal = _refusal(message)
        parts: list[Text | ToolCall | Reasoning] = []
        reasoning = _reasoning_part(message)
        if reasoning is not None:
            parts.append(reasoning)
        if content:
            parts.append(Text(text=content))
        elif refusal:
            parts.append(Text(text=refusal))
        for index, call in enumerate(tool_calls or []):
            function = getattr(call, "function", None)
            if function is None:
                raise _bad_shape("a tool call without a function")
            fields = _without_nulls(getattr(call, "provider_specific_fields", None))
            parts.append(
                ToolCall(
                    id=getattr(call, "id", None) or f"call_{index}",
                    name=getattr(function, "name", None),
                    arguments=getattr(function, "arguments", None),
                    native={"provider_specific_fields": fields} if fields else None,
                )
            )
        has_calls = any(isinstance(p, ToolCall) for p in parts)
        reason = getattr(choice, "finish_reason", None)
        finish = _finish_reason(reason, has_calls)
        if finish == "stop" and not content and not refusal and not has_calls:
            # nothing readable came back; LiteLLM reports many provider
            # failures (a malformed function call, an unknown reason) as "stop"
            finish = "error"
        parsed = None
        if request.output_type is not None and not has_calls:
            parsed = _parse(
                request.output_type, content, refusal, finish, reason == "content_filter"
            )
        return LLMResponse(
            output=Output(parts=tuple(parts), replay_scope=self.replay_scope),
            parsed=parsed,
            raw_response=completion,
            finish_reason=finish,
            usage=_usage(getattr(completion, "usage", None), completion),
            model_name=getattr(completion, "model", None) or self.settings.model,
        )


def _bad_shape(detail: str) -> LLMFailure:
    return LLMFailure(
        "bad_request",
        f"{ADAPTER_NAME}: the reply does not have the shape of a LiteLLM response: {detail}",
    )


# ---- capabilities ----


def _check_capabilities(capabilities: Capabilities) -> None:
    """Raise ``config`` when ``capabilities`` list something this adapter can't send."""
    media = capabilities.media
    problems = []
    if media.audio is not None and media.audio.url:
        problems.append("audio as links (audio is sent inline only)")
    if media.pdf is not None and media.pdf.url:
        problems.append("PDFs as links (PDFs are sent inline only)")
    unknown = sorted(set(capabilities.structured_output) - _STRUCTURED_FORMATS)
    if unknown:
        problems.append(f"structured-output formats {', '.join(unknown)}")
    if problems:
        raise LLMFailure(
            "config", f"{ADAPTER_NAME} can't send what the capabilities list: {'; '.join(problems)}"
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
        audio_format = _AUDIO_FORMATS.get(item.media_type.lower())
        if not inline or audio_format is None:
            raise _unsendable(item, "audio must be inline WAV or MP3")
        return {
            "type": "input_audio",
            "input_audio": {"data": item.data_url.split(",", 1)[1], "format": audio_format},
        }
    if isinstance(item, Video):
        source = "file_data" if inline else "file_id"
        video: dict[str, Any] = {source: item.data_url}
        if item.media_type:
            video["format"] = item.media_type.lower()
        return {"type": "file", "file": video}
    if isinstance(item, File) and item.media_type.lower() == "application/pdf":
        if not inline:
            raise _unsendable(item, "PDFs must be inline")
        filename = str(item.vendor_metadata.get("filename") or "document.pdf")
        return {"type": "file", "file": {"filename": filename, "file_data": item.data_url}}
    raise _unsendable(item, "LiteLLM takes no such content")


def _unsendable(item: Media, reason: str) -> LLMFailure:
    return LLMFailure("bad_request", f"{ADAPTER_NAME} can't send {item!r}: {reason}")


def _assistant_message(turn: Output, send_reasoning_content: bool) -> dict[str, Any] | None:
    """The assistant message for an earlier output, with its reasoning put back.

    Text parts are joined by a newline. Reasoning without ``native`` data is
    left out, and so is an output that holds only reasoning;
    ``reasoning_content`` only goes back when ``send_reasoning_content`` is set.
    """
    text = "\n".join(part.text for part in turn.parts if isinstance(part, Text))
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
                    call["provider_specific_fields"] = _plain(fields)
            calls.append(call)
    if not text and not calls:
        return None
    message: dict[str, Any] = {"role": "assistant", "content": text or None}
    for part in turn.parts:
        if isinstance(part, Reasoning) and isinstance(part.native, Mapping):
            for key in _REASONING_FIELDS:
                value = part.native.get(key)
                if key == "thinking_blocks" and isinstance(value, (list, tuple)):
                    message.setdefault(key, []).extend(_plain(value))
                elif (
                    key == "reasoning_content" and send_reasoning_content and isinstance(value, str)
                ):
                    message[key] = message.get(key, "") + value
    if calls:
        message["tool_calls"] = calls
    return message


def _plain(value: Any) -> Any:
    """A fresh copy of a JSON value (such as frozen ``native`` data) as plain dicts and lists."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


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


def _keep_last_breakpoints(marks: list[dict[str, Any]]) -> None:
    """Take the mark off all but the last ``_MAX_BREAKPOINTS`` of ``marks`` (in prompt order)."""
    for part in marks[: max(0, len(marks) - _MAX_BREAKPOINTS)]:
        part.pop("cache_control", None)


def _tool(tool: Any) -> dict[str, Any]:
    if not _TOOL_NAME.fullmatch(tool.name):
        raise LLMFailure(
            "bad_request",
            f"{ADAPTER_NAME}: tool name {tool.name!r} must be 1-64 letters, digits, '_' or '-'",
        )
    schema = tool.parameters_model.model_json_schema()
    strict = _strict_schema(schema)
    function: dict[str, Any] = {
        "name": tool.name,
        "description": tool.description,
        "parameters": strict if strict is not None else schema,
    }
    if strict is not None:
        function["strict"] = True
    return {"type": "function", "function": function}


def _tool_choice(choice: str) -> Any:
    if choice in ("auto", "required", "none"):
        return choice
    return {"type": "function", "function": {"name": choice}}


class _NotStrict(Exception):
    """The schema can't be sent in strict mode."""


def _strict_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
    """``schema`` made fit for strict mode, or ``None`` when it can't be.

    Strict mode needs every object to list all its properties as required and
    to forbid others. The walk covers ``$defs``, ``properties``, ``items``,
    ``anyOf`` and ``allOf``: it sets ``additionalProperties: false`` on
    objects, drops ``null`` defaults and replaces a ``$ref`` that has other
    keys beside it with the schema it points to. A schema with optional
    fields or open objects (such as ``dict`` fields) is sent as it is,
    without strict mode, as making them required would change the type.
    Plain ``$ref`` nodes are kept, so recursive models stay strict.
    """
    root = json.loads(json.dumps(schema))  # a deep copy; the walk changes it in place
    try:
        return _strict_node(root, root, ())
    except _NotStrict:
        return None


def _strict_node(node: Any, root: dict[str, Any], expanding: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(node, dict):
        raise _NotStrict("a schema that is not an object")
    for keyword in ("$defs", "definitions"):
        defs = node.get(keyword)
        if isinstance(defs, dict):
            for name, sub in defs.items():
                defs[name] = _strict_node(sub, root, expanding)
    ref = node.get("$ref")
    if isinstance(ref, str) and len(node) > 1:
        if ref in expanding:
            raise _NotStrict(f"{ref} expands into itself")
        target = json.loads(json.dumps(_resolve_ref(root, ref)))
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
    for keyword in ("anyOf", "allOf"):
        variants = node.get(keyword)
        if isinstance(variants, list):
            node[keyword] = [_strict_node(sub, root, expanding) for sub in variants]
    all_of = node.get("allOf")
    if isinstance(all_of, list) and len(all_of) == 1:
        node.pop("allOf")
        node.update(all_of[0])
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


def _schema_name(output_type: type[BaseModel]) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]", "_", output_type.__name__)[:64]
    return name or "answer"


# ---- response helpers ----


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
    if blocks is not None:
        if not isinstance(blocks, list):
            raise _bad_shape("thinking_blocks that are not a list")
        if blocks:
            native["thinking_blocks"] = blocks
    text = getattr(message, "reasoning_content", None)
    if text is not None and not isinstance(text, str):
        raise _bad_shape("reasoning_content that is not a string")
    if text:
        native["reasoning_content"] = text
    if not native:
        return None
    return Reasoning(text=text or "", native=native)


def _finish_reason(reason: object, has_tool_calls: bool) -> FinishReason:
    """The finish reason; ``error`` for the content filter or an unknown reason.

    A missing reason counts as a normal stop.
    """
    if reason == "length":
        return "length"
    if reason == "content_filter":
        return "error"
    if has_tool_calls:
        return "tool_calls"  # some providers say "stop" (or nothing) with tool calls
    if reason in (None, "stop", "tool_calls", "function_call"):
        return "stop"
    return "error"  # rare: LiteLLM turns reasons it doesn't know into "stop"


def _parse(
    output_type: type[BaseModel],
    content: str | None,
    refusal: str | None,
    finish: FinishReason,
    filtered: bool,
) -> BaseModel:
    """The answer validated into ``output_type``, or the failure that explains why not."""
    if refusal and not content:
        raise LLMFailure("bad_request", f"{ADAPTER_NAME}: the model refused: {refusal}")
    if not content and finish == "error" and not filtered:
        raise LLMFailure("bad_request", f"{ADAPTER_NAME}: the reply holds no answer")
    text = _strip_fence(content or "")
    try:
        return output_type.model_validate_json(text)
    except ValidationError as exc:
        if finish == "length":
            raise LLMFailure(
                "output_limit",
                f"{ADAPTER_NAME}: the answer was cut off at the reply ceiling "
                f"before it fit {output_type.__name__}",
            ) from exc
        if filtered:
            raise LLMFailure(
                "bad_request",
                f"{ADAPTER_NAME}: the content filter stopped the answer "
                f"before it fit {output_type.__name__}",
            ) from exc
        raise LLMFailure(
            "bad_request",
            f"{ADAPTER_NAME}: the answer does not fit {output_type.__name__}: "
            f"{exc.error_count()} validation error(s)",
        ) from exc


def _strip_fence(text: str) -> str:
    """The JSON inside a Markdown code fence, for answers without a response format."""
    match = re.fullmatch(r"\s*```(?:json)?\s*\n(.*)\n\s*```\s*", text, re.DOTALL)
    return match.group(1) if match else text


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _usage(usage: Any, completion: Any) -> LLMUsage | None:
    """Usage in LiteLLM's terms: ``prompt_tokens`` counts all input, cached input included."""
    if usage is None:
        return None
    prompt = getattr(usage, "prompt_tokens_details", None)
    details = getattr(usage, "completion_tokens_details", None)
    cached = _count(getattr(prompt, "cached_tokens", None)) or _count(
        getattr(usage, "cache_read_input_tokens", None)
    )
    written = _count(getattr(prompt, "cache_write_tokens", None)) or _count(
        getattr(usage, "cache_creation_input_tokens", None)
    )
    return LLMUsage(
        input_tokens=_count(getattr(usage, "prompt_tokens", None)),
        output_tokens=_count(getattr(usage, "completion_tokens", None)),
        cached_input_tokens=cached,
        cache_write_input_tokens=written,
        reasoning_tokens=_count(getattr(details, "reasoning_tokens", None)),
        cost_usd=_cost(completion),
    )


def _cost(completion: Any) -> float:
    """LiteLLM's estimate of the response cost in USD, or 0 when it has none.

    ``litellm.completion_cost`` raises a plain ``Exception`` for a model its
    price table doesn't list, so any exception there means "no estimate".
    """
    try:
        cost = litellm.completion_cost(completion_response=completion)
    except Exception:  # noqa: BLE001 - LiteLLM's "model not mapped" is a plain Exception
        return 0.0
    if isinstance(cost, bool) or not isinstance(cost, int | float):
        return 0.0
    return float(cost) if math.isfinite(cost) and cost >= 0 else 0.0


# ---- errors ----

# LiteLLM raises its own exceptions, which subclass the openai SDK's; the
# budget error is the one that doesn't. Only these are mapped: any other
# exception is a bug and propagates (the LLM class reports it).
_LIBRARY_ERRORS = (openai.OpenAIError, httpx.HTTPError, litellm_errors.BudgetExceededError)

_CODE_KINDS: dict[str, FailureKind] = {
    "context_length_exceeded": "context_window",
    "string_above_max_length": "context_window",
    "model_not_found": "config",
    "unsupported_parameter": "config",
    "unsupported_value": "config",
    "insufficient_quota": "config",
    "billing_hard_limit_reached": "config",
    "billing_not_active": "config",
    "billing_error": "config",
    "enforced_spend_limit_reached": "config",
    "invalid_image": "media_rejected",
    "invalid_image_format": "media_rejected",
    "invalid_image_url": "media_rejected",
    "image_parse_error": "media_rejected",
    "unsupported_image_media_type": "media_rejected",
    "image_content_policy_violation": "media_rejected",
    "image_too_large": "media_limit",
    "too_many_images": "media_limit",
    "request_too_large": "context_window",  # Anthropic's 413; media_limit with media
    "not_found_error": "config",
    "authentication_error": "auth",
    "permission_error": "auth",
    "rate_limit_error": "rate_limit",
    "overloaded_error": "transient",
}
_CONTEXT_PHRASES = (
    "maximum context length",
    "context length",
    "context_length",
    "context window",
    "prompt is too long",
    "too many tokens",
    "input is too long",
)
_BILLING_PHRASES = (
    "exceeded your current quota",
    "credit balance is too low",
    "billing",
    "insufficient_quota",
    "payment required",
)


def _chain(exc: BaseException) -> Iterator[BaseException]:
    """``exc`` and the exceptions it was raised from or while handling, outermost first."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _is_library_class(exc: BaseException) -> bool:
    module = type(exc).__module__
    return module.split(".", 1)[0] in ("litellm", "openai", "httpx", "httpcore", "aiohttp")


def _failure(exc: BaseException, request: LLMRequest) -> LLMFailure:
    """The ``LLMFailure`` that stands for a LiteLLM, openai SDK or HTTP exception.

    LiteLLM's exception classes and ``status_code`` don't always match what
    the provider said (some HTTP statuses become a ``BadRequestError`` or a
    500), so the mapping reads what LiteLLM raised the exception from: the
    HTTP response (its real status, headers and error body), or the
    transport failure (connection or timeout, without a status). A failure
    inside LiteLLM itself (it wraps those into its own classes) is
    ``bad_request``, which is not retried.
    """
    chain = list(_chain(exc))
    response = next((e.response for e in chain if isinstance(e, httpx.HTTPStatusError)), None)
    if response is None:
        response = next(
            (
                e.response
                for e in chain
                if isinstance(e, openai.APIStatusError) and type(e).__module__.startswith("openai")
            ),
            None,
        )
    if response is not None:
        return _status_failure(exc, response, request)
    if isinstance(exc, litellm_errors.BudgetExceededError):
        return LLMFailure("config", f"{ADAPTER_NAME}: the LiteLLM budget is spent: {exc}")
    if any(isinstance(e, (httpx.TimeoutException, openai.APITimeoutError)) for e in chain):
        return LLMFailure("timeout", f"{ADAPTER_NAME}: the request timed out")
    transport = next(
        (
            e
            for e in chain
            if isinstance(e, httpx.TransportError)
            or (
                isinstance(e, openai.APIConnectionError) and type(e).__module__.startswith("openai")
            )
        ),
        None,
    )
    if transport is not None:
        return LLMFailure("transient", f"{ADAPTER_NAME}: connection failed: {transport}")
    message = _message(exc)
    inner = next((e for e in chain[1:] if not _is_library_class(e)), None)
    if inner is not None:
        return LLMFailure(
            "bad_request",
            f"{ADAPTER_NAME}: LiteLLM failed before or after the call: "
            f"{type(inner).__name__}: {inner}",
        )
    return LLMFailure(_no_response_kind(exc, chain, message, request), f"{ADAPTER_NAME}: {message}")


def _no_response_kind(
    exc: BaseException, chain: list[BaseException], message: str, request: LLMRequest
) -> FailureKind:
    """The kind of an error LiteLLM raised without an HTTP answer in its chain.

    The openai SDK's bare ``OpenAIError`` is its client-setup error (such as
    missing credentials), so it is ``config``. Otherwise the status code of
    the innermost LiteLLM exception decides, with the same table as for HTTP
    answers; LiteLLM's generic ``APIError`` with 500 is its own failure
    (such as a reply without choices), so it is ``bad_request``.
    """
    if (
        any(type(e) is openai.OpenAIError for e in chain)
        or "missing credentials" in message.lower()
    ):
        return "config"
    if isinstance(exc, litellm_errors.ContextWindowExceededError):
        return "context_window"
    if isinstance(exc, litellm_errors.UnsupportedParamsError):
        return "config"
    origin = next(
        (e for e in reversed(chain) if isinstance(getattr(e, "status_code", None), int)), None
    )
    if origin is None:
        return "bad_request"
    status: int = origin.status_code  # type: ignore[attr-defined]
    if type(origin) is litellm_errors.APIError and status == 500:
        return "bad_request"
    return _status_kind(status, "", message, request)


def _status_failure(
    exc: BaseException, response: httpx.Response, request: LLMRequest
) -> LLMFailure:
    status = response.status_code
    code, body_message = _error_details(response)
    message = body_message or _message(exc)
    if isinstance(exc, litellm_errors.ContextWindowExceededError):
        kind: FailureKind = "context_window"
    elif isinstance(exc, litellm_errors.ImageFetchError):
        kind = "media_rejected"
    else:
        kind = _status_kind(status, code, message, request)
    if kind in ("transient", "timeout") and _should_not_retry(response.headers):
        kind = "bad_request"
    detail = f": {message}" if message else ""
    return LLMFailure(
        kind,
        f"{ADAPTER_NAME}: HTTP {status}{f' {code}' if code else ''}{detail}",
        retry_after=_retry_after(response.headers),
        status_code=status,
    )


def _message(exc: BaseException) -> str:
    message = getattr(exc, "message", None)
    return str(message) if message else str(exc)


def _error_details(response: httpx.Response) -> tuple[str, str]:
    """The error code (or type) and message of an error response's JSON body."""
    try:
        body: object = json.loads(response.content or b"null")
    except (ValueError, httpx.HTTPError):  # not JSON, or the body can't be read
        return "", ""
    if isinstance(body, list) and body:
        body = body[0]  # some providers answer with a list of errors
    if isinstance(body, Mapping) and isinstance(body.get("error"), Mapping):
        body = body["error"]
    if not isinstance(body, Mapping):
        return "", ""
    code = body.get("code") or body.get("type") or body.get("status") or ""
    message = body.get("message") or ""
    return str(code), str(message)


def _status_kind(status: int, code: str, message: str, request: LLMRequest) -> FailureKind:
    text = message.lower()
    if status == 402 or (status != 429 and any(phrase in text for phrase in _BILLING_PHRASES)):
        # billing and quota: retrying can't help. A 429 is decided by its code
        # alone: Gemini's per-minute rate limits mention quota and billing too
        return "config"
    if code in _CODE_KINDS:
        kind = _CODE_KINDS[code]
        if kind == "context_window" and status == 413 and _has_media(request):
            return "media_limit"
        return kind
    if status == 429:
        return "rate_limit"
    if status == 408:
        return "timeout"
    if status == 409 or status >= 500:
        return "transient"
    if status in (401, 403):
        return "auth"
    if status == 404:
        return "config"
    if status == 413:
        return "media_limit" if _has_media(request) else "context_window"
    if any(phrase in text for phrase in _CONTEXT_PHRASES):
        return "context_window"
    if ("max_tokens" in text or "max_completion_tokens" in text or "output tokens" in text) and (
        "too large" in text or "at most" in text or "exceed" in text or "maximum" in text
    ):
        return "config"  # the reply ceiling set at load is above what the model allows
    if "image" in text:
        if "too large" in text or "too many" in text or "exceed" in text:
            return "media_limit"
        if "invalid" in text or "unsupported" in text or "could not" in text:
            return "media_rejected"
    return "bad_request"


def _should_not_retry(headers: Mapping[str, str]) -> bool:
    """True when the server says, with ``x-should-retry: false``, that a retry can't help."""
    return headers.get("x-should-retry", "").strip().lower() == "false"


def _has_media(request: LLMRequest) -> bool:
    for turn in request.turns:
        if not isinstance(turn, Input):
            continue
        for part in turn.parts:
            content = part.content if isinstance(part, ToolResult) else (part,)
            if isinstance(content, tuple) and any(isinstance(c, Media) for c in content):
                return True
    return False


def _retry_after(headers: Mapping[str, str]) -> float | None:
    """Seconds to wait from ``retry-after-ms`` or ``retry-after`` (seconds or a date)."""
    raw_ms = headers.get("retry-after-ms")
    if raw_ms is not None:
        try:
            value = float(raw_ms) / 1000
        except ValueError:
            value = math.nan
        if math.isfinite(value) and value >= 0:
            return value
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        try:
            date = parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            return None
        if date.tzinfo is None:
            return None
        value = max(0.0, (date - datetime.now(UTC)).total_seconds())
    return value if math.isfinite(value) and value >= 0 else None
