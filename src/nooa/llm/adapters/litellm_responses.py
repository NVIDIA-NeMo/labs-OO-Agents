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
  ``text.verbosity`` and the reasoning summary setting are not passed on;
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
  model reasons (its capabilities list reasoning levels, or
  ``reasoning_effort`` is set) or the request sends reasoning back. A
  reasoning item without encrypted content (received while ``store`` was
  on) can't be found by a native provider then, so it is left out; through
  the bridge it is kept, as the bridge sends its text back.
- ``CacheBoundary`` sends nothing to native providers, which cache prompt
  prefixes on their own (OpenAI's API would reject the mark). Through the
  bridge it puts ``cache_control: {"type": "ephemeral"}`` on the last
  content part of a message before it, which LiteLLM passes to providers
  with explicit prompt caching (Anthropic, Bedrock), only on the last four
  boundaries; tool outputs are passed over, as the bridge drops marks
  there. As in ``litellm-chat``, ``gemini/`` and ``vertex_ai/`` models get no
  marks.
- A prompt cache key goes with every call where LiteLLM takes it: the
  ``prompt_cache_key`` setting, or else a random key each adapter makes
  once, so the calls of one loaded ``LLM`` share a cache. It is passed on a
  native route when the provider's Responses config lists it (OpenAI,
  Azure, xAI, vLLM, OpenRouter, a LiteLLM proxy), through the bridge when
  the provider's chat route does (DeepSeek, but not Anthropic or Gemini).
  Elsewhere LiteLLM would fail the call with an unsupported parameter.
- A request with tools lets the model call one; no ``tool_choice`` is sent.
- An ``output_type`` is sent as the ``text_format`` setting says: a
  ``json_schema`` text format (strict when the schema allows it), or
  ``json_object`` with the schema in a last instruction message, or
  (unset) only that instruction. A reply that calls
  tools is not the answer yet, so its ``parsed`` is ``None``. The answer is
  the text of the reply's ``final_answer`` messages; without those, of its
  messages that are not ``commentary``, joined by a newline.

Tool-call ids made of letters, digits, ``_`` and ``-`` are sent as they are;
any other id is replaced by a stable hash of it, the same for a call and its
result (as in ``litellm-chat``: the bridge's providers reject such ids, and
LiteLLM's own rewrite is not one-to-one).

A function call without a ``call_id`` gets ``call_<n>``, ``n`` being its
position among the reply's calls. A reply cut off at ``max_output_tokens``
(or, without a reason, one that used all of it) raises ``OutputLimit`` with
the partial response; a refusal message or an incomplete reply stopped by
the content filter raises ``Refused`` with the partial response; any other
incomplete reply, and a reply with no text or tool call (nothing readable
came back), is ``BadRequest``. Built-in tools are never asked for, so the
adapter produces no media (``media_output`` in the capabilities is a
``ConfigError``). A reply that does not have the shape of a Responses API response fails
with ``BadRequest``: a body that is not a response object, ``output`` that is
not a list, a status other than ``completed``, ``incomplete`` or ``failed``
(such as ``queued``, ``in_progress`` or ``cancelled``), or a ``failed`` status
without an error; a ``failed`` status maps its error code to a failure class. Any
other exception in the mapping is a bug and propagates. Usage counts all
input (cached input included) as ``input_tokens`` and reasoning inside
``output_tokens``; the cost is LiteLLM's
estimate from its price table (``None``, unknown, when it has none).

Keys, ``litellm_params``, ``extra_body``, ``drop_params``, retries and
errors work as in ``litellm-chat`` (the helpers are shared): ``api_key_env`` names the key's
variable (``None``: LiteLLM's own lookup); keys the adapter sets itself are
rejected in ``litellm_params``; every call passes ``num_retries=0``,
``max_retries=0`` and an empty ``retry_policy``; LiteLLM's, openai SDK and HTTP
exceptions are mapped by what they were raised from. The adapter never
changes LiteLLM's process-wide settings; the same caveats about
``litellm.drop_params``, ``litellm.num_retries`` and global callbacks apply.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Any, Literal

import litellm
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.utils import ProviderConfigManager
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from nooa._immutable_json import json_containers
from nooa.llm.adapters._litellm_common import (
    CHAT_CEILING_FIELDS,
    CODE_FAILURES,
    LIBRARY_ERRORS,
    chat_takes_prompt_cache_key,
    check_litellm_params,
    cost,
    count,
    failure,
    no_retry_kwargs,
    parse_answer,
    takes_cache_marks,
    wire_id,
)
from nooa.llm.adapters._openai_schema import schema_name, strict_schema
from nooa.llm.adapters._shared import (
    check_tool_name,
    json_instruction,
    keep_last_breakpoints,
    read_api_key,
)
from nooa.llm.capabilities import Capabilities, normalized_mime
from nooa.llm.errors import (
    BadRequest,
    CallTimeout,
    ConfigError,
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
_DONE_STATUSES = frozenset({"completed", "incomplete"})
# LiteLLM's routing prefixes for the Responses API (see ``_native_route``).
_OPENAI_CHAT_PREFIX = "openai/chat_completions/"
_RESPONSES_PREFIX = "responses/"
_CEILING_FIELDS = (*CHAT_CEILING_FIELDS, "max_output_tokens")
# Settings passed under their own name when they are set.
_OPTIONAL_PARAMS = (
    "api_base",
    "api_version",
    "max_output_tokens",
    "temperature",
    "top_p",
    "truncation",
    "service_tier",
    "user",
)
# Keyword arguments the adapter sets itself (or that change the reply's shape
# or the conversation's state); ``litellm_params`` can't set them.
_RESERVED_PARAMS = frozenset(
    {
        "model",
        "input",
        "instructions",
        "include",
        "store",
        "previous_response_id",
        "conversation",
        "prompt",
        "background",
        "stream",
        "stream_options",
        "text",
        "text_format",
        "reasoning",
        "reasoning_effort",
        "prompt_cache_key",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "max_output_tokens",
        "max_tokens",
        "temperature",
        "top_p",
        "truncation",
        "service_tier",
        "user",
        "timeout",
        "num_retries",
        "max_retries",
        "retry_policy",
        "drop_params",
        "api_base",
        "base_url",
        "api_key",
        "api_version",
        "extra_headers",
        "extra_body",
        "mock_response",
    }
)


class LiteLLMResponsesSettings(BaseModel):
    """The ``litellm-responses`` config schema: the settings of one entry, in LiteLLM's terms.

    Sampling, reasoning and the reply ceiling are fixed here, when the LLM is
    loaded; a request never changes them. Settings left ``None`` are not
    passed, so LiteLLM's (and the provider's) default applies. Through the
    chat bridge ``store``, ``truncation``, ``service_tier``, ``verbosity``
    and ``reasoning_summary`` have no effect (see the module docstring).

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

    max_output_tokens: int | None = Field(default=None, gt=0, description="Reply ceiling")
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    reasoning_effort: str | None = Field(
        default=None, min_length=1, description="reasoning.effort; the bridge maps it per provider"
    )
    reasoning_summary: Literal["auto", "concise", "detailed"] | None = Field(
        default=None, description="Ask for a readable summary of the reasoning"
    )
    verbosity: Literal["low", "medium", "high"] | None = Field(
        default=None, description="text.verbosity: how long the answer may be"
    )
    instruction_role: Literal["developer", "system"] = "developer"
    store: bool = Field(
        default=False,
        description="Let the provider keep responses; off, earlier reasoning is sent back encrypted",
    )
    truncation: Literal["auto", "disabled"] | None = None
    parallel_tool_calls: bool | None = None
    service_tier: Literal["auto", "default", "flex", "scale", "priority"] | None = None
    user: str | None = Field(default=None, min_length=1, description="End-user id for the provider")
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
    drop_params: bool = Field(
        default=False,
        description="Let LiteLLM leave out settings the provider doesn't take instead of "
        "failing the call (passed per call, never set process-wide)",
    )
    extra_body: dict[str, Any] = Field(
        default_factory=dict, description="Extra request-body fields, sent to the provider as given"
    )
    litellm_params: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra keyword arguments of litellm.responses, such as vertex_project, "
        "aws_region_name or use_chat_completions_api",
    )

    @field_validator("litellm_params")
    @classmethod
    def _no_reserved_params(cls, value: dict[str, Any]) -> dict[str, Any]:
        return check_litellm_params(value, _RESERVED_PARAMS)


class LiteLLMResponsesAdapter:
    """Adapter for models LiteLLM routes, in the Responses API format.

    See the module docstring. The API key is read from
    ``settings.api_key_env`` here, once, when it is set; a missing key raises
    ``ConfigError``. So do capabilities this adapter can't
    serve (media types other than images and PDFs, media output).
    """

    def __init__(self, settings: LiteLLMResponsesSettings, capabilities: Capabilities) -> None:
        _check_capabilities(capabilities)
        self._api_key = read_api_key(ADAPTER_NAME, settings.api_key_env)
        self.settings = settings
        self.capabilities = capabilities
        route = _native_route(settings)
        self._bridged = route is None
        self._prompt_cache_key: str | None = settings.prompt_cache_key or uuid.uuid4().hex
        if not _takes_prompt_cache_key(settings, route):
            self._prompt_cache_key = None
        self._cache_marks = self._bridged and takes_cache_marks(settings.model)

    def send(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` as one ``litellm.responses`` call."""
        kwargs = self._kwargs(request)
        try:
            response = litellm.responses(**kwargs)
        except LIBRARY_ERRORS as exc:
            raise _failure(exc, request) from exc
        return self._response(request, response)

    async def asend(self, request: LLMRequest) -> LLMResponse:
        """Async twin of ``send``, through ``litellm.aresponses``."""
        kwargs = self._kwargs(request)
        try:
            response = await litellm.aresponses(**kwargs)
        except LIBRARY_ERRORS as exc:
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
            "store": settings.store,
            "timeout": settings.timeout,
            **no_retry_kwargs(),  # the LLM class is the only retry owner
            "drop_params": settings.drop_params,
        }
        if request.tools:
            kwargs["tools"] = [_tool(tool) for tool in request.tools]
            if settings.parallel_tool_calls is not None:
                kwargs["parallel_tool_calls"] = settings.parallel_tool_calls
        text: dict[str, Any] = {}
        if request.output_type is not None:
            self._structured_output(request.output_type, items, text)
        if settings.verbosity is not None:
            text["verbosity"] = settings.verbosity
        if text:
            kwargs["text"] = text
        reasoning: dict[str, Any] = {}
        if settings.reasoning_effort is not None:
            reasoning["effort"] = settings.reasoning_effort
        if settings.reasoning_summary is not None:
            reasoning["summary"] = settings.reasoning_summary
        if reasoning:
            kwargs["reasoning"] = reasoning
        replays_reasoning = any(item.get("type") == "reasoning" for item in items)
        if not settings.store and (self._reasons() or replays_reasoning):
            kwargs["include"] = [_ENCRYPTED_REASONING]
        for key in _OPTIONAL_PARAMS:
            value = getattr(settings, key)
            if value is not None:
                kwargs[key] = value
        if self._prompt_cache_key is not None:
            kwargs["prompt_cache_key"] = self._prompt_cache_key
        if self._api_key is not None:
            kwargs["api_key"] = self._api_key
        if settings.extra_headers:
            kwargs["extra_headers"] = dict(settings.extra_headers)
        if settings.extra_body:
            kwargs["extra_body"] = json_containers(settings.extra_body)
        for key, value in settings.litellm_params.items():
            kwargs[key] = json_containers(value)
        return kwargs

    def _reasons(self) -> bool:
        """Whether the model reasons: it lists reasoning levels, or one is set.

        Only then is encrypted reasoning asked for; OpenAI rejects the request
        for it on models that don't reason. This assumes the capabilities of a
        reasoning model list its reasoning levels.
        """
        return (
            bool(self.capabilities.reasoning_levels) or self.settings.reasoning_effort is not None
        )

    def _structured_output(
        self, output_type: type[BaseModel], items: list[dict[str, Any]], text: dict[str, Any]
    ) -> None:
        schema = output_type.model_json_schema()
        text_format = self.settings.text_format
        if text_format == "json_schema":
            strict = strict_schema(schema)
            text["format"] = {
                "type": "json_schema",
                "name": schema_name(output_type),
                "schema": strict if strict is not None else schema,
                "strict": strict is not None,
            }
            return
        if text_format == "json_object":
            text["format"] = {"type": "json_object"}
        items.append(_message(self.settings.instruction_role, json_instruction(schema)))

    # ---- response ----

    def _response(self, request: LLMRequest, response: Any) -> LLMResponse:
        """The response for ``response``; a reply without the API's shape is ``BadRequest``.

        The mapping checks the shape it reads, and the reply's values are
        validated as they go into the response's types. Any other exception
        is a bug and propagates.
        """
        try:
            return self._map_response(request, response)
        except ValidationError as exc:
            raise _bad_shape(f"{exc.error_count()} invalid value(s): {exc}") from exc

    def _map_response(self, request: LLMRequest, response: Any) -> LLMResponse:
        if not isinstance(response, ResponsesAPIResponse):
            raise _bad_shape(f"a {type(response).__name__}, not a ResponsesAPIResponse")
        status = getattr(response, "status", None)
        if status == "failed":
            error = getattr(response, "error", None)
            if error is None:
                raise _bad_shape("a failed response without an error")
            raise _response_failure(error)
        if status is not None and status not in _DONE_STATUSES:
            raise _bad_shape(f"the response is {status}, not completed")
        output = getattr(response, "output", None)
        if not isinstance(output, list):
            raise _bad_shape("no list of output items")
        parts: list[Text | ToolCall | Reasoning] = []
        answer: list[tuple[str | None, str]] = []
        refusal = ""
        calls = 0
        for item in output:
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
                call_id = _field(item, "call_id") or f"call_{calls}"
                native["call_id"] = call_id  # sent back with the id its tool result names
                parts.append(
                    ToolCall(
                        id=call_id,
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
        if request.output_type is None or calls:
            return result
        parsed = parse_answer(ADAPTER_NAME, request.output_type, _answer_text(answer))
        return result.model_copy(update={"parsed": parsed})


def _bad_shape(detail: str) -> ModelError:
    return BadRequest(
        f"{ADAPTER_NAME}: the reply does not have the shape of a Responses API response: {detail}",
    )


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
    except LIBRARY_ERRORS:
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
        model = settings.model
        if model.startswith(_OPENAI_CHAT_PREFIX):
            model = "openai/" + model[len(_OPENAI_CHAT_PREFIX) :]
        return chat_takes_prompt_cache_key(
            model, settings.litellm_params.get("custom_llm_provider"), settings.api_base
        )
    model, config = route
    return "prompt_cache_key" in (config.get_supported_openai_params(model) or ())


# ---- capabilities ----


def _check_capabilities(capabilities: Capabilities) -> None:
    """Raise ``ConfigError`` when ``capabilities`` list something this adapter can't send."""
    problems = []
    for key in capabilities.media:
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
        call_id = wire_id(part.tool_call_id)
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
    return BadRequest(f"{ADAPTER_NAME} can't send {item!r}: {reason}")


def _output_items(turn: Output, *, keep_plain_reasoning: bool) -> list[dict[str, Any]]:
    """The items of an earlier output: each part's own item when it has one.

    A reasoning item without its encrypted content is left out unless
    ``keep_plain_reasoning`` (``store`` on, or the chat bridge): a native
    provider could only look it up among stored responses, and fails.
    """
    items: list[dict[str, Any]] = []
    for part in turn.parts:
        if isinstance(part.native, Mapping):
            item = json_containers(part.native)
            kind = item.get("type")
            if kind == "reasoning" and not keep_plain_reasoning:
                if not item.get("encrypted_content"):
                    continue
            if kind == "function_call" and isinstance(item.get("call_id"), str):
                item["call_id"] = wire_id(item["call_id"])
            items.append(item)
        elif isinstance(part, Text):
            if part.text:
                items.append(_message("assistant", part.text))
        elif isinstance(part, ToolCall):
            items.append(
                {
                    "type": "function_call",
                    "call_id": wire_id(part.id),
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
    schema = tool.parameters_model.model_json_schema()
    strict = strict_schema(schema)
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": strict if strict is not None else schema,
        "strict": strict is not None,
    }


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
    if isinstance(item, Mapping):
        return {key: json_containers(value) for key, value in item.items() if value is not None}
    raise _bad_shape(f"an output item that is a {type(item).__name__}")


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
    """The list in field ``name`` of a reply object; anything else fails as a wrong shape."""
    value = _field(item, name)
    if value is None:
        return []
    if not isinstance(value, list):
        raise _bad_shape(f"{name} that is not a list")
    return value


def _text(item: Any, name: str) -> str:
    """The text in field ``name`` of a reply object; anything but text fails as a wrong shape."""
    value = _field(item, name)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise _bad_shape(f"{name} that is not text")
    return value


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
    """Usage in Responses terms: ``input_tokens`` counts all input, cached input included."""
    if usage is None:
        return None
    details = _field(usage, "input_tokens_details")
    output = _field(usage, "output_tokens_details")
    return LLMUsage(
        input_tokens=count(_field(usage, "input_tokens")),
        output_tokens=count(_field(usage, "output_tokens")),
        cached_input_tokens=count(_field(details, "cached_tokens")),
        cache_write_input_tokens=count(_field(details, "cache_write_tokens")),
        reasoning_tokens=count(_field(output, "reasoning_tokens")),
        cost_usd=cost(response),
    )


# ---- errors ----

_RESPONSE_CODE_FAILURES: dict[str, type[ModelError]] = {
    **CODE_FAILURES,
    "server_error": Transient,
    "rate_limit_exceeded": RateLimited,
    "vector_store_timeout": CallTimeout,
}


def _response_failure(error: Any) -> ModelError:
    """The failure for a response returned with status ``failed``."""
    code = str(_field(error, "code") or "")
    message = str(_field(error, "message") or "")
    cls = _RESPONSE_CODE_FAILURES.get(code, BadRequest)
    detail = f": {message}" if message else ""
    return cls(f"{ADAPTER_NAME}: the response failed{f' ({code})' if code else ''}{detail}")


def _failure(exc: BaseException, request: LLMRequest) -> ModelError:
    return failure(exc, request, ADAPTER_NAME, _CEILING_FIELDS)
