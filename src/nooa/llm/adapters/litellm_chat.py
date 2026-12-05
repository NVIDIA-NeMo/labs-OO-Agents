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

from collections.abc import Mapping
from typing import Any, Literal

import litellm
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from nooa.llm.adapters._litellm_common import (
    LIBRARY_ERRORS,
    check_litellm_params,
    check_tool_name,
    cost,
    count,
    failure,
    json_instruction,
    keep_last_breakpoints,
    no_retry_kwargs,
    parse_answer,
    plain,
    read_api_key,
    schema_name,
    strict_schema,
    takes_cache_marks,
    wire_id,
)
from nooa.llm.capabilities import Capabilities
from nooa.llm.errors import LLMFailure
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
_AUDIO_FORMATS = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
}
_STRUCTURED_FORMATS = frozenset({"json_schema", "json_object"})
_REASONING_FIELDS = ("thinking_blocks", "reasoning_content")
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
        return check_litellm_params(value, _RESERVED_PARAMS)


class LiteLLMChatAdapter:
    """Adapter for any model LiteLLM routes, in the Chat Completions format.

    See the module docstring. The API key is read from
    ``settings.api_key_env`` here, once, when it is set; a missing key raises
    ``LLMFailure`` of kind ``config``. So do capabilities this adapter can't
    send (audio or PDFs as links, unknown structured-output formats).
    """

    def __init__(self, settings: LiteLLMChatSettings, capabilities: Capabilities) -> None:
        _check_capabilities(capabilities)
        self._api_key = read_api_key(ADAPTER_NAME, settings.api_key_env)
        self.settings = settings
        self.capabilities = capabilities
        self.replay_scope = f"{ADAPTER_NAME}:{settings.api_base or 'default'}:{settings.model}"
        self._cache_marks = takes_cache_marks(settings.model, settings.cache_control)

    async def send(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` as one ``litellm.acompletion`` call."""
        kwargs = self._kwargs(request)
        try:
            completion = await litellm.acompletion(**kwargs)
        except LIBRARY_ERRORS as exc:
            raise failure(exc, request, ADAPTER_NAME) from exc
        return self._response(request, completion)

    def send_sync(self, request: LLMRequest) -> LLMResponse:
        """Blocking twin of ``send``, through ``litellm.completion``."""
        kwargs = self._kwargs(request)
        try:
            completion = litellm.completion(**kwargs)
        except LIBRARY_ERRORS as exc:
            raise failure(exc, request, ADAPTER_NAME) from exc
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
        keep_last_breakpoints(marks)
        kwargs: dict[str, Any] = {
            "model": settings.model,
            "messages": messages,
            "timeout": settings.timeout,
            **no_retry_kwargs(),  # the LLM class is the only retry owner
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
            kwargs["extra_body"] = plain(settings.extra_body)
        for key, value in settings.litellm_params.items():
            kwargs[key] = plain(value)
        return kwargs

    def _structured_output(self, output_type: type[BaseModel], kwargs: dict[str, Any]) -> None:
        schema = output_type.model_json_schema()
        formats = self.capabilities.structured_output
        if "json_schema" in formats:
            strict = strict_schema(schema)
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name(output_type),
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
                "content": json_instruction(schema),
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
            parsed = parse_answer(
                ADAPTER_NAME,
                request.output_type,
                content,
                refusal,
                finish,
                reason == "content_filter",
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
        call_id = wire_id(part.tool_call_id)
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
                "id": wire_id(part.id),
                "type": "function",
                "function": {"name": part.name, "arguments": part.arguments},
            }
            if isinstance(part.native, Mapping):
                fields = part.native.get("provider_specific_fields")
                if isinstance(fields, Mapping):
                    call["provider_specific_fields"] = plain(fields)
            calls.append(call)
    if not text and not calls:
        return None
    message: dict[str, Any] = {"role": "assistant", "content": text or None}
    for part in turn.parts:
        if isinstance(part, Reasoning) and isinstance(part.native, Mapping):
            for key in _REASONING_FIELDS:
                value = part.native.get(key)
                if key == "thinking_blocks" and isinstance(value, (list, tuple)):
                    message.setdefault(key, []).extend(plain(value))
                elif (
                    key == "reasoning_content" and send_reasoning_content and isinstance(value, str)
                ):
                    message[key] = message.get(key, "") + value
    if calls:
        message["tool_calls"] = calls
    return message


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


def _tool_choice(choice: str) -> Any:
    if choice in ("auto", "required", "none"):
        return choice
    return {"type": "function", "function": {"name": choice}}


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


def _usage(usage: Any, completion: Any) -> LLMUsage | None:
    """Usage in LiteLLM's terms: ``prompt_tokens`` counts all input, cached input included."""
    if usage is None:
        return None
    prompt = getattr(usage, "prompt_tokens_details", None)
    details = getattr(usage, "completion_tokens_details", None)
    cached = count(getattr(prompt, "cached_tokens", None)) or count(
        getattr(usage, "cache_read_input_tokens", None)
    )
    written = count(getattr(prompt, "cache_write_tokens", None)) or count(
        getattr(usage, "cache_creation_input_tokens", None)
    )
    return LLMUsage(
        input_tokens=count(getattr(usage, "prompt_tokens", None)),
        output_tokens=count(getattr(usage, "completion_tokens", None)),
        cached_input_tokens=cached,
        cache_write_input_tokens=written,
        reasoning_tokens=count(getattr(details, "reasoning_tokens", None)),
        cost_usd=cost(completion),
    )
