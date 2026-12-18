# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``litellm-responses`` adapter: models LiteLLM routes, in the Responses API format.

It calls ``litellm.aresponses`` / ``litellm.responses`` with OpenAI Responses
input items and reads the Responses output items LiteLLM returns.
``LiteLLMResponsesSettings`` is its config schema.

Which providers it is for. LiteLLM takes a Responses request two ways:

- **natively**, for providers whose own API is the Responses API (``openai/``,
  ``azure/``, ``hosted_vllm/``, ``xai/``, ``openrouter/``, ``litellm_proxy/``
  and others LiteLLM has a Responses config for): the items go to the
  provider's ``/responses`` endpoint as they are, through LiteLLM's own HTTP
  client. Reasoning items with their encrypted content, ``store``,
  ``include``, ``truncation``, ``service_tier`` and ``text.verbosity`` all
  reach the provider. This is what the adapter is meant for: the Responses
  API through LiteLLM's routing, keys and callbacks.
- **through LiteLLM's chat bridge**, for every other provider (``anthropic/``,
  ``gemini/``, ``vertex_ai/``, ``bedrock/``, ``deepseek/``, ...): LiteLLM turns
  the items into Chat Completions messages, calls ``litellm.completion`` and
  turns the reply back into Responses items. It works, but for those
  providers the ``litellm-chat`` adapter is the better choice, as it uses the
  format LiteLLM really speaks to them. What the bridge loses:
  ``store``, ``include``, ``truncation``, ``service_tier``,
  ``text.verbosity`` and ``reasoning.summary`` are not passed on;
  the reply only tells whether it was complete, so a reply cut off at the
  reply ceiling, stopped by the content filter or refused all come back as
  an incomplete reply without a reason. The adapter reads such a reply as
  cut off (``OutputLimit``) only when ``max_output_tokens`` is set and the
  reply used all of it; otherwise it can't tell why the reply stopped and
  raises ``BadRequest``. So through the bridge, set ``max_output_tokens`` to
  tell a cut-off reply apart, or use ``litellm-chat``, which reads the
  provider's own finish reason. PDFs in a tool result are dropped by the bridge, so
  the adapter sends them in a user message right after the tool outputs
  (images stay in the result). Signed thinking (Anthropic) comes back as the
  ``encrypted_content`` of a reasoning item, which LiteLLM writes and reads
  itself, and a readable reasoning text (DeepSeek) as its content; both go
  back unchanged.

Whether a model goes through the bridge is LiteLLM's own routing fact, read
once when the adapter is built, the way LiteLLM's dispatch reads
it: the model starts with ``openai/chat_completions/``, ``litellm_params``
sets ``use_chat_completions_api``, or the provider (found from the model
string or ``custom_llm_provider``, not from ``api_base``) has no Responses
config in LiteLLM. The route is fixed by the model string and
``litellm_params``; the ``LLM`` class's replay scope (adapter, endpoint and
model) does not include ``litellm_params``, so two entries that differ only
in ``use_chat_completions_api`` or ``custom_llm_provider`` should not share a
history.

How the request maps onto Responses items (every turn becomes items of
``input``; the one-text ``instructions`` field is not used, so instructions
stay at their place):

- ``Instructions`` become a ``developer`` (or ``system``, see
  ``instruction_role``) message at their place in the turns.
- An ``Input`` becomes items in the order of its parts: each tool result a
  ``function_call_output`` item, and each run of other parts one ``user``
  message. A tool result's output is its text, or a list of ``input_text``,
  ``input_image`` and ``input_file`` parts when it holds media.
- Images become ``input_image`` parts (data URL or link; a ``detail`` in
  ``vendor_metadata`` is kept) and PDFs ``input_file`` parts (inline data
  with a ``filename``, default ``document.pdf``, or a link). Audio and video
  fail with ``BadRequest`` before sending, as does anything else; the
  ``LLM`` class's history rule already replaced media the model can't take
  with a note.
- An ``Output`` this adapter produced goes back as the items LiteLLM
  returned, exactly: messages, ``function_call`` items (with any
  ``provider_specific_fields``, where LiteLLM keeps Gemini's thought
  signature) and ``reasoning`` items. Each part's ``native`` holds its item.
  Parts without ``native`` (another adapter or model wrote them) become an
  assistant message or a ``function_call`` item; reasoning without
  ``native`` can't be sent and is left out. Earlier image, audio or video
  outputs (another adapter's) are not sent.
- With ``store`` off (the default) a native provider keeps nothing between
  calls, so the request asks for ``reasoning.encrypted_content`` when the
  model reasons (its capabilities list reasoning levels) or the request
  sends reasoning back. A
  reasoning item without encrypted content (received while ``store`` was
  on) can't be found by a native provider then, so it is left out; through
  the bridge it is kept, as the bridge sends its text back.
- ``CacheBoundary`` sends nothing to native providers, which cache prompt
  prefixes on their own (OpenAI's API would reject the mark). Through the
  bridge it puts ``cache_control: {"type": "ephemeral"}`` on the last
  content part of a message before it, which LiteLLM passes to providers
  with explicit prompt caching (Anthropic, Bedrock), only on the last four
  boundaries; tool outputs are passed over, as the bridge drops marks
  there. The ``cache_marks`` setting (on by default) turns the marks off:
  LiteLLM turns them into billed Gemini or Vertex AI context caching, so
  entries for those models set it false.
- A prompt cache key goes with every call where LiteLLM takes it: the
  ``prompt_cache_key`` setting, or else a random key each adapter makes
  once, so the calls of one loaded ``LLM`` share a cache. It is passed on a
  native route when the provider's Responses config lists it (OpenAI,
  Azure, xAI, vLLM, OpenRouter, a LiteLLM proxy), through the bridge when
  the provider's chat route does (DeepSeek, but not Anthropic or Gemini).
  Elsewhere LiteLLM would fail the call with an unsupported parameter.
- A request with tools lets the model call one; no ``tool_choice`` is sent.
  With the request's ``tool_use`` set to ``must_not`` the tools stay in the
  request (the same prefix, so the cache stays warm) with
  ``tool_choice: "none"``.
- An ``output_type`` is sent as the ``text_format`` setting says: a
  ``json_schema`` text format (strict when the schema allows it), or
  ``json_object`` with the schema in a last instruction message, or
  (unset) only that instruction. A reply that calls
  tools is not the answer yet, so its ``parsed`` is ``None``; under
  ``must_not`` its text is parsed (the ``LLM`` class drops the calls). The answer is
  the text of the reply's ``final_answer`` messages; without those, of its
  messages that are not ``commentary``, joined by a newline.

Tool-call ids made of letters, digits, ``_`` and ``-`` are sent as they are;
any other id is replaced by a stable hash of it, the same for a call and its
result (the bridge's providers reject such ids, and LiteLLM's own rewrite
is not one-to-one).

A reply cut off at ``max_output_tokens`` (or, without a reason, one that
used all of it) raises ``OutputLimit`` with the partial response; a refusal
message or an incomplete reply stopped by the content filter raises
``Refused`` with the partial response; any other incomplete reply, and a
reply with no text or tool call (nothing readable came back), is
``BadRequest``. A ``failed`` status maps its error code to a failure class.
Built-in tools are never asked for, so the adapter produces no media
(``media_output`` in the capabilities is a ``ConfigError``). Usage counts
all input (cached input included) as ``input_tokens`` and reasoning inside
``output_tokens``, a count the reply leaves out being ``None``; the cost is
LiteLLM's estimate from its price table (``None``, unknown, when it has none).

The request fields of an entry (``LiteLLMResponsesRequestFields``) are
passed as the ``litellm.responses`` keyword arguments of the same name;
the adapter merges in ``text.format`` (from the output type),
``reasoning.effort`` (from ``reasoning_level``, unless
``reasoning_settings`` has request fields for that level),
``max_output_tokens``, ``include`` and the prompt cache key.

The connection settings (``api_base``, ``api_version``, ``extra_headers``)
are passed on every call; they are not request fields, so a reasoning level
can't change them. ``api_key_env`` names the key's variable (``None``:
LiteLLM's own lookup); keys the adapter sets itself are rejected in
``litellm_params``; every call passes ``num_retries=0``, ``max_retries=0``
and an empty ``retry_policy``, so the ``LLM`` class is the only retry owner.
LiteLLM's exceptions are mapped by their class and ``status_code`` (with
the response headers LiteLLM keeps for Retry-After), as LiteLLM classified
the provider's failure. ``extra_body`` can't set a field the adapter sets
itself (the Responses fields, and on the bridge the chat fields LiteLLM
turns them into): that is ``ConfigError`` when the adapter is built.
``drop_params`` is passed per call. The adapter never changes LiteLLM's
process-wide settings: a process-wide ``litellm.drop_params`` or global
callbacks still apply to its calls.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

import httpx
import litellm
import openai
from litellm import exceptions as litellm_errors
from litellm.types.router import RetryPolicy
from litellm.utils import ProviderConfigManager
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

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
    Reasoning,
    Text,
    ToolCall,
    ToolResult,
)
from nooa.media import Audio, File, Image, Media, Video

__all__ = ["LiteLLMResponsesAdapter", "LiteLLMResponsesSettings"]

ADAPTER_NAME = "litellm-responses"
_PDF = "application/pdf"
_MAX_CACHE_BREAKPOINTS = 4
"""The most ``cache_control`` breakpoints per request: the limit of the Anthropic
and Bedrock APIs, where LiteLLM's chat bridge sends these marks."""
_IMAGE_DETAILS = frozenset({"auto", "low", "high", "original"})
_ENCRYPTED_REASONING = "reasoning.encrypted_content"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")
# Request fields the adapter sets itself: the Responses fields, and on the
# chat bridge the chat fields LiteLLM turns them into, in the OpenAI format
# and in the names LiteLLM's Anthropic and Gemini routes send them under;
# ``extra_body`` can't set them (it would replace the adapter's value).
_OWNED_FIELDS = frozenset(
    {
        # Responses
        "input",
        "instructions",
        "previous_response_id",
        "conversation",
        "store",
        "text",
        "reasoning",
        "include",
        "max_output_tokens",
        "truncation",
        "service_tier",
        "prompt_cache_options",
        "background",
        # Chat Completions, on the bridge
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
        # Anthropic, on the bridge
        "system",
        "thinking",
        "output_format",
        "output_config",
        "stop_sequences",
        # Gemini, on the bridge
        "contents",
        "systemInstruction",
        "system_instruction",
        "generationConfig",
        "generation_config",
        "toolConfig",
        "tool_config",
    }
)
# LiteLLM's routing prefixes for the Responses API (see ``_native_route``).
_OPENAI_CHAT_PREFIX = "openai/chat_completions/"
_RESPONSES_PREFIX = "responses/"
# The request fields of the reply ceiling: the Responses one, and the Chat
# Completions ones of the bridge; an error saying one is too large is a ConfigError.
_CEILING_FIELDS = ("max_tokens", "max_completion_tokens", "max_output_tokens")
# Keyword arguments the adapter sets itself (or that change the reply's shape
# or the conversation's state, or select the endpoint); ``litellm_params``
# can't set them. The request fields are added below.
_ADAPTER_PARAMS = frozenset(
    {
        "model",
        "input",
        "instructions",
        "include",
        "previous_response_id",
        "conversation",
        "prompt",
        "background",
        "stream",
        "stream_options",
        "text_format",
        "reasoning_effort",
        "prompt_cache_key",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "max_output_tokens",
        "max_tokens",
        "timeout",
        "num_retries",
        "max_retries",
        "retry_policy",
        "drop_params",
        "base_url",
        "api_base",
        "api_version",
        "extra_headers",
        "api_key",
        "mock_response",
    }
)


class LiteLLMResponsesReasoning(BaseModel):
    """The ``reasoning`` field; its ``effort`` comes from ``reasoning_level``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: Literal["auto", "concise", "detailed"] | None = Field(
        default=None, description="Ask for a readable summary of the reasoning"
    )


class LiteLLMResponsesText(BaseModel):
    """The ``text`` field; its ``format`` comes from the request's output type."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verbosity: Literal["low", "medium", "high"] | None = Field(
        default=None, description="How long the answer may be"
    )


class LiteLLMResponsesRequestFields(BaseModel):
    """The request fields an entry may set, named as ``litellm.responses`` names them.

    A field left ``None`` is not passed, so LiteLLM's (and the provider's)
    default applies. ``store`` is always passed: off, earlier reasoning goes
    back encrypted. Through the chat bridge ``store``, ``truncation``,
    ``service_tier``, ``text.verbosity`` and ``reasoning.summary`` have no
    effect (see the module docstring). ``extra_body`` goes into the
    provider's request body as given; it may not name a field the adapter
    sets itself.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    reasoning: LiteLLMResponsesReasoning | None = None
    text: LiteLLMResponsesText | None = None
    store: bool = Field(
        default=False,
        description="Let the provider keep responses; off, earlier reasoning is sent back encrypted",
    )
    truncation: Literal["auto", "disabled"] | None = None
    service_tier: Literal["auto", "default", "flex", "scale", "priority"] | None = None
    user: str | None = Field(default=None, min_length=1, description="End-user id for the provider")
    extra_body: dict[str, Any] | None = Field(
        default=None, description="Extra request-body fields, sent to the provider as given"
    )


_RESERVED_PARAMS = _ADAPTER_PARAMS | set(LiteLLMResponsesRequestFields.model_fields)


class LiteLLMResponsesSettings(StandardSettings, LiteLLMResponsesRequestFields):
    """The ``litellm-responses`` config schema: the settings of one entry, in LiteLLM's terms.

    The request fields (``LiteLLMResponsesRequestFields``), the reasoning
    level (sent as ``reasoning.effort``) and the reply ceiling (sent as
    ``max_output_tokens``) are fixed here, when the LLM is loaded; a request
    never changes them. ``reasoning_settings`` maps a reasoning level to the
    request fields it sends instead of ``reasoning.effort``. The connection
    (``api_base``, ``api_version``, ``extra_headers``) is not a request
    field, so a reasoning level can't change it.

    Not offered: ``previous_response_id`` and ``background`` (each call
    sends the whole conversation and waits for the reply), ``metadata``
    (LiteLLM reads that keyword for its own logging), ``max_tool_calls``
    (it limits built-in tools, which this adapter never sends) and
    ``top_logprobs``. Other request fields can go in ``extra_body``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(
        min_length=1,
        description="LiteLLM model string with its provider prefix, e.g. openai/gpt-5",
    )
    api_key_env: str | None = Field(
        default=None,
        description="Environment variable holding the API key; None: LiteLLM's own lookup",
    )
    api_base: str | None = Field(
        default=None, min_length=1, description="Endpoint URL; None: LiteLLM's default"
    )
    api_version: str | None = Field(default=None, description="API version, e.g. for Azure")
    extra_headers: dict[str, str] | None = Field(
        default=None, description="HTTP headers sent with every request"
    )
    timeout: float = Field(default=600.0, gt=0, description="Seconds per request")
    reasoning_settings: dict[str, LiteLLMResponsesRequestFields] = Field(
        default_factory=dict,
        description="Request fields to send per reasoning level, instead of reasoning.effort",
    )
    instruction_role: Literal["developer", "system"] = "developer"
    parallel_tool_calls: bool | None = None
    prompt_cache_key: str | None = Field(
        default=None,
        min_length=1,
        description="Groups requests for prompt caching where the route takes it; "
        "None: each adapter makes its own random key",
    )
    text_format: Literal["json_schema", "json_object"] | None = Field(
        default=None,
        description="How an output type is asked for: a json_schema text format, json_object "
        "(plus the schema in an instruction), or None: the schema in an instruction only",
    )
    cache_marks: bool = Field(
        default=True,
        description="Put cache_control marks at cache boundaries on the chat bridge. LiteLLM "
        "turns marks into billed Gemini/Vertex context caching, so entries for those set false",
    )
    drop_params: bool = Field(
        default=False,
        description="Let LiteLLM leave out settings the provider doesn't take instead of "
        "failing the call (passed per call, never set process-wide)",
    )
    litellm_params: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra keyword arguments of litellm.responses, such as vertex_project, "
        "aws_region_name or use_chat_completions_api",
    )

    @field_validator("litellm_params")
    @classmethod
    def _no_reserved_params(cls, value: dict[str, Any]) -> dict[str, Any]:
        taken = sorted(set(value) & _RESERVED_PARAMS)
        if taken:
            raise ValueError(
                f"litellm_params can't set {', '.join(taken)}: the adapter sets "
                "them itself (use the settings of the same name, if any)"
            )
        return value


class LiteLLMResponsesAdapter:
    """Adapter for models LiteLLM routes, in the Responses API format.

    See the module docstring. The API key is read from
    ``settings.api_key_env`` here, once, when it is set; a missing key raises
    ``ConfigError``. So do capabilities this adapter can't
    serve (media types other than images and PDFs, media output).
    """

    connection_settings: ClassVar[tuple[str, ...]] = ("api_key_env", "api_version", "extra_headers")
    """Settings whose values give a load its own connections and limiter key."""

    def __init__(self, settings: LiteLLMResponsesSettings, capabilities: Capabilities) -> None:
        _check_capabilities(capabilities)
        check_standard_settings(ADAPTER_NAME, settings, capabilities)
        settings = effective_settings(ADAPTER_NAME, settings)
        self._api_key = read_api_key(ADAPTER_NAME, settings.api_key_env)
        self.settings = settings
        self.capabilities = capabilities
        self.max_output_tokens = settings.max_output_tokens
        for fields in (settings, *settings.reasoning_settings.values()):
            check_extra_fields(ADAPTER_NAME, "extra_body", fields.extra_body or {}, _OWNED_FIELDS)
        route = _native_route(settings)
        self._bridged = route is None
        self._prompt_cache_key: str | None = settings.prompt_cache_key or uuid.uuid4().hex
        if not _takes_prompt_cache_key(settings, route):
            self._prompt_cache_key = None
        self._cache_marks = self._bridged and settings.cache_marks

    def send(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` as one ``litellm.responses`` call."""
        kwargs = self._kwargs(request)
        try:
            response = litellm.responses(**kwargs)
        except _LIBRARY_ERRORS as exc:
            raise _failure(exc, request) from exc
        return self._response(request, response)

    async def asend(self, request: LLMRequest) -> LLMResponse:
        """Async twin of ``send``, through ``litellm.aresponses``."""
        kwargs = self._kwargs(request)
        try:
            response = await litellm.aresponses(**kwargs)
        except _LIBRARY_ERRORS as exc:
            raise _failure(exc, request) from exc
        return self._response(request, response)

    # ---- request ----

    def _kwargs(self, request: LLMRequest) -> dict[str, Any]:
        """The keyword arguments of ``litellm.aresponses`` for ``request``.

        Every item is built fresh: LiteLLM changes the input it is given.
        """
        settings = self.settings
        items: list[dict[str, Any]] = []
        marks: list[dict[str, Any]] = []
        for turn in request.turns:
            if isinstance(turn, Instructions):
                items.append(_message(settings.instruction_role, turn.text))
            elif isinstance(turn, Input):
                items.extend(_input_items(turn, self._bridged))
            elif isinstance(turn, Output):
                items.extend(
                    _output_items(turn, keep_plain_reasoning=settings.store or self._bridged)
                )
            elif isinstance(turn, CacheBoundary) and self._cache_marks:
                part = _mark_cache_breakpoint(items)
                if part is not None and all(part is not mark for mark in marks):
                    marks.append(part)
        keep_last_breakpoints(marks, "cache_control", _MAX_CACHE_BREAKPOINTS)
        kwargs: dict[str, Any] = {
            "model": settings.model,
            "input": items,
            "timeout": settings.timeout,
            # the LLM class is the only retry owner: num_retries and
            # max_retries turn LiteLLM's and the provider SDK's retries off;
            # the empty retry_policy makes blocking calls take their retry
            # count from it instead of a process-wide litellm.num_retries
            # (it is not sent)
            "num_retries": 0,
            "max_retries": 0,
            "retry_policy": RetryPolicy(),
            "drop_params": settings.drop_params,
            **request_fields(settings, LiteLLMResponsesRequestFields),
        }
        if request.tools:
            kwargs["tools"] = [_tool(tool) for tool in request.tools]
            merge_fields(kwargs, {"parallel_tool_calls": settings.parallel_tool_calls})
            if request.tool_use == "must_not":
                kwargs["tool_choice"] = "none"
        text: dict[str, Any] = {}
        if request.output_type is not None:
            self._structured_output(request.output_type, items, text)
        level = settings.reasoning_level
        effort = None if level is None or level in settings.reasoning_settings else level
        replays_reasoning = any(item.get("type") == "reasoning" for item in items)
        encrypted = not settings.store and (self._reasons() or replays_reasoning)
        merge_fields(
            kwargs,
            {
                "text": text or None,
                "reasoning": {"effort": effort} if effort else None,
                "max_output_tokens": settings.max_output_tokens,
                "include": [_ENCRYPTED_REASONING] if encrypted else None,
                "prompt_cache_key": self._prompt_cache_key,
                "api_key": self._api_key,
                "api_base": settings.api_base,
                "api_version": settings.api_version,
                "extra_headers": settings.extra_headers,
            },
        )
        for key, value in settings.litellm_params.items():
            kwargs[key] = json_containers(value)
        return kwargs

    def _reasons(self) -> bool:
        """Whether the model reasons: its capabilities list reasoning levels.

        Only then is encrypted reasoning asked for; OpenAI rejects the request
        for it on models that don't reason.
        """
        return bool(self.capabilities.reasoning_levels)

    def _structured_output(
        self, output_type: type[BaseModel], items: list[dict[str, Any]], text: dict[str, Any]
    ) -> None:
        schema = output_type.model_json_schema()
        text_format = self.settings.text_format
        if text_format == "json_schema":
            strict = _strict_schema(schema)
            text["format"] = {
                "type": "json_schema",
                "name": _schema_name(output_type),
                "schema": strict if strict is not None else schema,
                "strict": strict is not None,
            }
            return
        if text_format == "json_object":
            text["format"] = {"type": "json_object"}
        items.append(_message(self.settings.instruction_role, json_instruction(schema)))

    # ---- response ----

    def _response(self, request: LLMRequest, response: Any) -> LLMResponse:
        if response.status == "failed":
            raise _response_failure(response.error)
        parts: list[Text | ToolCall | Reasoning] = []
        answer: list[tuple[str | None, str]] = []
        refusal = ""
        calls = 0
        for item in response.output:
            kind = _field(item, "type")
            if kind == "message":
                text, item_refusal = _message_text(item)
                if not text and not item_refusal:
                    continue  # the bridge writes an empty message next to tool calls
                answer.append((_field(item, "phase"), text))
                refusal = refusal or item_refusal
                parts.append(Text(text=text or item_refusal, native=_native(item)))
            elif kind == "function_call":
                native = _native(item)
                parts.append(
                    ToolCall(
                        id=_field(item, "call_id"),
                        name=_field(item, "name"),
                        arguments=_field(item, "arguments"),
                        native=native,
                    )
                )
                calls += 1
            elif kind == "reasoning":
                parts.append(Reasoning(text=_reasoning_text(item), native=_native(item)))
            # other items are built-in tools, which this adapter never asks for
        usage = _usage(getattr(response, "usage", None), response)
        result = LLMResponse(
            output=Output(parts=tuple(parts)),
            raw_response=response,
            usage=usage,
            model_name=getattr(response, "model", None) or self.settings.model,
        )
        _check_complete(response, result, refusal, self.settings.max_output_tokens)
        if not calls and not any(text for _, text in answer):
            raise BadRequest(f"{ADAPTER_NAME}: the reply holds no text or tool call")
        if request.output_type is None:
            return result
        if calls and (request.tool_use != "must_not" or not any(t for _, t in answer)):
            # a reply to a tool-enabled request is parsed once the calls are
            # done; under must_not the LLM class drops the calls, and a reply
            # holding only calls fails there
            return result
        parsed = _parse_answer(request.output_type, _answer_text(answer))
        return result.model_copy(update={"parsed": parsed})


def _native_route(settings: LiteLLMResponsesSettings) -> tuple[str, Any] | None:
    """LiteLLM's Responses route for this model: ``(model, Responses config)``, or ``None``.

    ``None`` means LiteLLM sends the requests through its chat bridge. The
    same steps LiteLLM's ``responses`` dispatch takes: an
    ``openai/chat_completions/`` prefix becomes ``openai/`` and asks for the
    bridge, as ``use_chat_completions_api`` does; the provider is found from
    the model alone (``custom_llm_provider`` when given; ``api_base`` plays no
    part there), the model is then resolved for that provider and a leading
    ``responses/`` is dropped; the model is bridged when that provider has no
    Responses config. A model LiteLLM can't place counts as bridged (its
    calls fail with LiteLLM's own error).
    """
    params = settings.litellm_params
    model = settings.model
    bridge = bool(params.get("use_chat_completions_api"))
    if model.startswith(_OPENAI_CHAT_PREFIX) and len(model) > len(_OPENAI_CHAT_PREFIX):
        model = "openai/" + model[len(_OPENAI_CHAT_PREFIX) :]
        bridge = True
    if bridge:
        return None
    try:
        provider = params.get("custom_llm_provider")
        if provider is None:
            provider = litellm.get_llm_provider(model=model)[1]
        model, provider, _, _ = litellm.get_llm_provider(
            model=model, custom_llm_provider=provider, api_base=settings.api_base
        )
    except _LIBRARY_ERRORS:
        return None
    model = model.removeprefix(_RESPONSES_PREFIX)
    config = ProviderConfigManager.get_provider_responses_api_config(provider=provider, model=model)
    return None if config is None else (model, config)


def _takes_prompt_cache_key(
    settings: LiteLLMResponsesSettings, route: tuple[str, Any] | None
) -> bool:
    """Whether LiteLLM takes ``prompt_cache_key`` on this model's route.

    A native route takes it when the provider's Responses config lists it
    (OpenAI, Azure, xAI, vLLM, OpenRouter, a LiteLLM proxy); the bridge when
    the provider's chat route does (not Anthropic or Gemini). Elsewhere
    LiteLLM fails the call with an unsupported parameter.
    """
    if route is None:
        return _bridge_takes_prompt_cache_key(settings)
    model, config = route
    return "prompt_cache_key" in (config.get_supported_openai_params(model) or ())


def _bridge_takes_prompt_cache_key(settings: LiteLLMResponsesSettings) -> bool:
    """Whether the chat route LiteLLM's bridge sends this model's requests on takes the key.

    The route is found as ``litellm.completion`` finds it;
    ``litellm.get_supported_openai_params`` lists the key for DeepSeek, vLLM,
    OpenRouter and others, not for Anthropic or Gemini. A model LiteLLM
    can't route gets no key (its calls then fail on their own).
    """
    model = settings.model
    if model.startswith(_OPENAI_CHAT_PREFIX):
        model = "openai/" + model[len(_OPENAI_CHAT_PREFIX) :]
    try:
        name, provider, _, _ = litellm.get_llm_provider(
            model,
            custom_llm_provider=settings.litellm_params.get("custom_llm_provider"),
            api_base=settings.api_base,
        )
        supported = litellm.get_supported_openai_params(model=name, custom_llm_provider=provider)
    except litellm_errors.BadRequestError:
        return False
    return "prompt_cache_key" in (supported or ())


# ---- capabilities ----


def _check_capabilities(capabilities: Capabilities) -> None:
    """Raise ``ConfigError`` when ``capabilities`` list something this adapter can't send."""
    problems = []
    for key in capabilities.media_input:
        if key.startswith("image/") or key == _PDF:
            continue
        problems.append(f"{key} (the Responses format takes images and PDFs only)")
    if capabilities.media_output:
        problems.append("media output (the adapter asks for no built-in tools)")
    if problems:
        raise ConfigError(
            f"{ADAPTER_NAME} can't send what the capabilities list: {'; '.join(problems)}"
        )


# ---- request helpers ----


def _message(role: str, text: str) -> dict[str, Any]:
    return {"type": "message", "role": role, "content": text}


def _input_items(turn: Input, bridged: bool) -> list[dict[str, Any]]:
    """Items for an input, in order: tool outputs, and user messages for the rest.

    Through the bridge, which drops files from tool outputs, a tool result's
    PDFs go into a user message right after its output, after a line naming
    the tool call they belong to.
    """
    items: list[dict[str, Any]] = []
    user: list[dict[str, Any]] = []
    for part in turn.parts:
        if not isinstance(part, ToolResult):
            user.append(_content_part(part))
            continue
        if user:
            items.append({"type": "message", "role": "user", "content": user})
            user = []
        call_id = _wire_id(part.tool_call_id)
        output: Any = part.content
        moved: list[dict[str, Any]] = []
        if not isinstance(output, str):
            if all(isinstance(item, str) for item in output):
                output = "\n".join(output)
            else:
                output = [_content_part(item) for item in output]
                if bridged:
                    moved = [p for p in output if p["type"] == "input_file"]
                    output = [p for p in output if p["type"] != "input_file"]
                    if moved:
                        note = "[the files of this result follow in the next user message]"
                        output.append({"type": "input_text", "text": note})
        items.append({"type": "function_call_output", "call_id": call_id, "output": output})
        if moved:
            label = {"type": "input_text", "text": f"[files of tool result {call_id}]"}
            items.append({"type": "message", "role": "user", "content": [label, *moved]})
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
            "detail": detail if detail in _IMAGE_DETAILS else "auto",
        }
    if isinstance(item, File) and normalized_mime(item.media_type) == _PDF:
        if not inline:
            return {"type": "input_file", "file_url": item.data_url}
        filename = str(item.vendor_metadata.get("filename") or "document.pdf")
        return {"type": "input_file", "filename": filename, "file_data": item.data_url}
    if isinstance(item, (Audio, Video)):
        raise _unsendable(item, "the Responses format takes no audio or video input")
    raise _unsendable(item, "the Responses format takes no such content")


def _unsendable(item: Media, reason: str) -> ModelError:
    # the type and media type only: the repr would read the data
    kind = f"{type(item).__name__} ({item.media_type})"
    return BadRequest(f"{ADAPTER_NAME} can't send {kind}: {reason}")


def _output_items(turn: Output, *, keep_plain_reasoning: bool) -> list[dict[str, Any]]:
    """The items of an earlier output: each part's own item when it has one.

    A reasoning item without its encrypted content is left out unless
    ``keep_plain_reasoning`` (``store`` on, or the chat bridge): a native
    provider could only look it up among stored responses, and fails.
    """
    items: list[dict[str, Any]] = []
    for part in turn.parts:
        if isinstance(part, Media):
            continue  # media of earlier outputs is not sent back
        if isinstance(part.native, Mapping):
            item = json_containers(part.native)
            kind = item.get("type")
            if kind == "reasoning" and not keep_plain_reasoning:
                if not item.get("encrypted_content"):
                    continue
            if kind == "function_call" and isinstance(item.get("call_id"), str):
                item["call_id"] = _wire_id(item["call_id"])
            items.append(item)
        elif isinstance(part, Text):
            if part.text:
                items.append(_message("assistant", part.text))
        elif isinstance(part, ToolCall):
            items.append(
                {
                    "type": "function_call",
                    "call_id": _wire_id(part.id),
                    "name": part.name,
                    "arguments": part.arguments,
                }
            )
        # reasoning without its item can't be sent back
    return items


_MARKABLE_PARTS = frozenset({"input_text", "input_image", "input_file", "output_text"})


def _mark_cache_breakpoint(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Put ``cache_control`` on the last content part of a message in ``items``; return that part.

    Text content becomes one text part, so it can carry the mark. Tool
    outputs, function calls and reasoning items are passed over (the bridge
    drops marks there); with nothing to mark, nothing changes.
    """
    for item in reversed(items):
        if item.get("type") != "message":
            continue
        content = item.get("content")
        if isinstance(content, str) and content:
            kind = "output_text" if item.get("role") == "assistant" else "input_text"
            content = item["content"] = [{"type": kind, "text": content}]
        if not isinstance(content, list):
            continue
        for part in reversed(content):
            if isinstance(part, dict) and part.get("type") in _MARKABLE_PARTS:
                part["cache_control"] = {"type": "ephemeral"}
                return part
    return None


def _tool(tool: Any) -> dict[str, Any]:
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
    which LiteLLM takes in the same form. It needs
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


# ---- response helpers ----


def _field(item: Any, name: str) -> Any:
    """A field of an output item; LiteLLM returns typed objects or, rarely, plain dicts."""
    if isinstance(item, Mapping):
        return item.get(name)
    return getattr(item, name, None)


def _native(item: Any) -> dict[str, Any]:
    """An output item as the Responses API takes it back in ``input``."""
    if isinstance(item, BaseModel):
        dumped: dict[str, Any] = item.model_dump(mode="json", exclude_none=True)
        return dumped
    return {key: json_containers(value) for key, value in item.items() if value is not None}


def _message_text(item: Any) -> tuple[str, str]:
    """The text and the refusal of an assistant message item."""
    texts: list[str] = []
    refusals: list[str] = []
    for content in _items(item, "content"):
        kind = _field(content, "type")
        if kind == "output_text":
            texts.append(_text(content, "text"))
        elif kind == "refusal":
            refusals.append(_text(content, "refusal"))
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
    summary = [text for s in _items(item, "summary") if (text := _text(s, "text"))]
    if summary:
        return "\n\n".join(summary)
    return "\n\n".join(text for c in _items(item, "content") if (text := _text(c, "text")))


def _items(item: Any, name: str) -> list[Any]:
    """The list in field ``name`` of a reply object (empty when absent)."""
    return _field(item, name) or []


def _text(item: Any, name: str) -> str:
    """The text in field ``name`` of a reply object (empty when absent)."""
    return _field(item, name) or ""


def _incomplete_reason(response: Any) -> object:
    if getattr(response, "status", None) != "incomplete":
        return None
    return _field(getattr(response, "incomplete_details", None), "reason")


def _check_complete(response: Any, partial: LLMResponse, refusal: str, ceiling: int | None) -> None:
    """Raise the failure for a reply that is not a whole answer; ``partial`` goes with it.

    Cut off at the ceiling: ``OutputLimit``. An incomplete reply without a
    reason (what the bridge returns for every incomplete reply) counts as cut
    off when ``max_output_tokens`` is set and the reply used all of it.
    Stopped by the content filter, or a refusal message: ``Refused``. Any
    other incomplete reply: ``BadRequest`` (why it stopped is unknown).
    """
    if getattr(response, "status", None) == "incomplete":
        reason = _incomplete_reason(response)
        usage = partial.usage
        if reason == "max_output_tokens" or (
            reason is None
            and ceiling is not None
            and usage is not None
            and usage.output_tokens is not None
            and usage.output_tokens >= ceiling
        ):
            raise OutputLimit(
                f"{ADAPTER_NAME}: the reply was cut off at the reply ceiling", partial=partial
            )
        if reason == "content_filter":
            raise Refused(
                f"{ADAPTER_NAME}: the content filter stopped the reply",
                reason="content_filter",
                partial=partial,
            )
        detail = f" ({reason})" if reason else ""
        raise BadRequest(f"{ADAPTER_NAME}: the reply is incomplete{detail}")
    if refusal:
        raise Refused(
            f"{ADAPTER_NAME}: the model refused: {refusal}", reason=refusal, partial=partial
        )


def _usage(usage: Any, response: Any) -> LLMUsage | None:
    """Usage in Responses terms: ``input_tokens`` counts all input, cached input included.

    A count the reply leaves out is ``None``. LiteLLM can't always tell: its
    usage objects (natively, and the bridge's translation of a chat reply)
    can fill a missing count or details object with 0, so such a 0 may mean
    "not reported".
    """
    if usage is None:
        return None
    details = _field(usage, "input_tokens_details")
    output = _field(usage, "output_tokens_details")
    return LLMUsage(
        input_tokens=_field(usage, "input_tokens"),
        output_tokens=_field(usage, "output_tokens"),
        cached_input_tokens=_field(details, "cached_tokens"),
        cache_write_input_tokens=_field(details, "cache_write_tokens"),
        reasoning_tokens=_field(output, "reasoning_tokens"),
        cost_usd=_cost(response),
    )


def _parse_answer(output_type: type[BaseModel], content: str | None) -> BaseModel:
    """The answer validated into ``output_type``; an answer that does not fit is ``BadRequest``.

    Cut-off and refused replies never get here: the adapter raises
    ``OutputLimit`` and ``Refused`` for them first.
    """
    try:
        return output_type.model_validate_json(strip_fence(content or ""))
    except ValidationError as exc:
        raise BadRequest(
            f"{ADAPTER_NAME}: the answer does not fit {output_type.__name__}: "
            f"{exc.error_count()} validation error(s)",
        ) from exc


def _cost(response: Any) -> float | None:
    """LiteLLM's estimate of the response cost in USD, or ``None`` when it has none.

    The ``response_cost`` LiteLLM computed for the call (in the response's
    ``_hidden_params``) comes first; otherwise ``litellm.completion_cost``,
    which raises a plain ``Exception`` for a model its price table doesn't
    list, so any exception there means "no estimate".
    """
    hidden = getattr(response, "_hidden_params", None) or {}
    if hidden.get("response_cost") is not None:
        return hidden["response_cost"]
    try:
        return litellm.completion_cost(completion_response=response)
    except Exception:  # noqa: BLE001 - LiteLLM's "model not mapped" is a plain Exception
        return None


# ---- errors ----


def _response_failure(error: Any) -> ModelError:
    """The failure for a response returned with status ``failed``."""
    code = str(_field(error, "code") or "")
    message = str(_field(error, "message") or "")
    cls = _CODE_FAILURES.get(code, BadRequest)
    detail = f": {message}" if message else ""
    return cls(f"{ADAPTER_NAME}: the response failed{f' ({code})' if code else ''}{detail}")


# LiteLLM raises its own exceptions, which subclass the openai SDK's; the
# budget error is the one that doesn't. Only these are mapped: any other
# exception is a bug and propagates (the LLM class reports it).
_LIBRARY_ERRORS = (openai.OpenAIError, httpx.HTTPError, litellm_errors.BudgetExceededError)
# OpenAI's error codes for a spent quota or a billing problem: a failed
# response or a 429 with one of these is a billing failure, not a rate limit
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
# Error codes of a failed response.
_CODE_FAILURES: dict[str, type[ModelError]] = {
    "context_length_exceeded": ContextExceeded,
    "string_above_max_length": ContextExceeded,
    "model_not_found": ConfigError,
    "unsupported_parameter": ConfigError,
    "unsupported_value": ConfigError,
    **dict.fromkeys(_BILLING_CODES, ConfigError),
    "invalid_image": MediaRejected,
    "invalid_image_format": MediaRejected,
    "invalid_image_url": MediaRejected,
    "image_parse_error": MediaRejected,
    "unsupported_image_media_type": MediaRejected,
    "image_content_policy_violation": MediaRejected,
    "image_too_large": MediaLimit,
    "too_many_images": MediaLimit,
    "request_too_large": ContextExceeded,  # Anthropic's 413; MediaLimit with media
    "not_found_error": ConfigError,
    "authentication_error": AuthError,
    "permission_error": AuthError,
    "rate_limit_error": RateLimited,
    "overloaded_error": Transient,
    "server_error": Transient,
    "rate_limit_exceeded": RateLimited,
    "vector_store_timeout": CallTimeout,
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
# a request too large in bytes (Anthropic's 413, which LiteLLM reports as 400)
_TOO_LARGE_PHRASES = ("request_too_large", "request exceeds the maximum allowed number of bytes")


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
    message = _error_message(exc)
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
    elif type(exc) is litellm_errors.APIError and status == 500:
        cls = BadRequest  # LiteLLM's generic error: its own failure, not the server's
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


def _error_message(exc: BaseException) -> str:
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
    if (any(field in text for field in _CEILING_FIELDS) or "output tokens" in text) and (
        "too large" in text or "at most" in text or "exceed" in text or "maximum" in text
    ):
        return ConfigError  # the reply ceiling set at load is above what the model allows
    if "image" in text:
        if "too large" in text or "too many" in text or "exceed" in text:
            return MediaLimit
        if "invalid" in text or "unsupported" in text or "could not" in text:
            return MediaRejected
    return BadRequest
