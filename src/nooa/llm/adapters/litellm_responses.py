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
  the reply's finish reason only tells whether it was complete, so a reply
  cut off at the reply ceiling, stopped by the content filter or refused all
  come back as an incomplete reply without a reason. The adapter reads such
  a reply as cut off (finish reason ``length``; an answer for an output type
  then fails with ``output_limit``) only when ``max_output_tokens`` is set
  and the reply used all of it; otherwise its finish reason is ``error`` and
  an answer for an output type fails with ``bad_request``. So through the
  bridge, set ``max_output_tokens`` to tell a cut-off reply apart, or use
  ``litellm-chat``, which reads the provider's own finish reason. PDFs in a tool result are dropped by the bridge, so
  the adapter sends them in a user message right after the tool outputs
  (images stay in the result). Signed thinking (Anthropic) comes back as the
  ``encrypted_content`` of a reasoning item, which LiteLLM writes and reads
  itself, and a readable reasoning text (DeepSeek) as its content; both go
  back unchanged.

Whether a model goes through the bridge is LiteLLM's own routing fact, read
once when the adapter is built (``bridged``) the way LiteLLM's dispatch reads
it: the model starts with ``openai/chat_completions/``, ``litellm_params``
sets ``use_chat_completions_api``, or the provider (found from the model
string or ``custom_llm_provider``, not from ``api_base``) has no Responses
config in LiteLLM. ``bridged`` is part of ``replay_scope``, as the two routes
write different items.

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
  fail with ``bad_request`` before sending, as does anything else; the
  ``LLM`` class's history rule already replaced media the model can't take
  with a note.
- An ``Output`` this adapter produced goes back as the items LiteLLM
  returned, exactly: messages, ``function_call`` items (with any
  ``provider_specific_fields``, where LiteLLM keeps Gemini's thought
  signature) and ``reasoning`` items. Each part's ``native`` holds its item.
  Parts without ``native`` (another adapter or model wrote them) become an
  assistant message or a ``function_call`` item; reasoning without
  ``native`` can't be sent and is left out.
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
  marks, and ``cache_control=False`` sends none.
- An ``output_type`` becomes a strict ``json_schema`` text format when the
  capabilities list ``json_schema`` (and the schema allows strict mode),
  else ``json_object`` with the schema in a last instruction message when
  they list ``json_object``, else only that instruction. A reply that calls
  tools is not the answer yet, so its ``parsed`` is ``None``. The answer is
  the text of the reply's ``final_answer`` messages; without those, of its
  messages that are not ``commentary``, joined by a newline.

Tool-call ids made of letters, digits, ``_`` and ``-`` are sent as they are;
any other id is replaced by a stable hash of it, the same for a call and its
result (as in ``litellm-chat``: the bridge's providers reject such ids, and
LiteLLM's own rewrite is not one-to-one).

A function call without a ``call_id`` gets ``call_<n>``, ``n`` being its
position among the reply's calls. The finish reason is ``length`` for a reply
cut off at ``max_output_tokens`` (or, without a reason, one that used all of
it) and ``error`` for any other incomplete reply,
and for a reply with no text, refusal or tool call (nothing readable came
back). A reply that does not have the shape of a Responses API response fails
with ``bad_request``: a body that is not a response object, ``output`` that is
not a list, a status other than ``completed``, ``incomplete`` or ``failed``
(such as ``queued``, ``in_progress`` or ``cancelled``), or a ``failed`` status
without an error; a ``failed`` status maps its error code to a kind. Any
other exception in the mapping is a bug and propagates. Usage counts all
input (cached input included) as ``input_tokens``; the cost is LiteLLM's
estimate from its price table (0 when it has none).

Keys, ``litellm_params``, ``extra_body``, retries and errors work as in
``litellm-chat`` (the helpers are shared): ``api_key_env`` names the key's
variable (``None``: LiteLLM's own lookup); keys the adapter sets itself are
rejected in ``litellm_params``; every call passes ``num_retries=0``,
``max_retries=0`` and an empty ``retry_policy``; LiteLLM's, openai SDK and HTTP
exceptions are mapped by what they were raised from. The adapter never
changes LiteLLM's process-wide settings; the same caveats about
``litellm.drop_params``, ``litellm.num_retries`` and global callbacks apply.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import litellm
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.utils import ProviderConfigManager
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from nooa.llm.adapters._litellm_common import (
    CHAT_CEILING_FIELDS,
    CODE_KINDS,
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

__all__ = ["ADAPTER_NAME", "LiteLLMResponsesAdapter", "LiteLLMResponsesSettings"]

ADAPTER_NAME = "litellm-responses"
_IMAGE_DETAILS = frozenset({"auto", "low", "high", "original"})
_STRUCTURED_FORMATS = frozenset({"json_schema", "json_object"})
_ENCRYPTED_REASONING = "reasoning.encrypted_content"
_DONE_STATUSES = frozenset({"completed", "incomplete"})
# LiteLLM's routing prefixes for the Responses API (see ``_bridged``).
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
    drop_params: bool = Field(
        default=False,
        description="Let LiteLLM leave out parameters the provider doesn't take, "
        "instead of failing with config",
    )
    cache_control: bool = Field(
        default=True,
        description="Mark each CacheBoundary with cache_control through the chat bridge "
        "(never sent to native providers, Gemini or Vertex AI)",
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
    ``LLMFailure`` of kind ``config``. So do capabilities this adapter can't
    send (audio, video, unknown structured-output formats). ``bridged`` says
    whether LiteLLM sends the requests through its chat bridge.
    """

    def __init__(self, settings: LiteLLMResponsesSettings, capabilities: Capabilities) -> None:
        _check_capabilities(capabilities)
        self._api_key = read_api_key(ADAPTER_NAME, settings.api_key_env)
        self.settings = settings
        self.capabilities = capabilities
        self.bridged = _bridged(settings)
        # Native and bridged items differ (the bridge writes its own reasoning items).
        route = "bridged" if self.bridged else "native"
        self.replay_scope = (
            f"{ADAPTER_NAME}:{route}:{settings.api_base or 'default'}:{settings.model}"
        )
        self._cache_marks = self.bridged and takes_cache_marks(
            settings.model, settings.cache_control
        )

    async def send(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` as one ``litellm.aresponses`` call."""
        kwargs = self._kwargs(request)
        try:
            response = await litellm.aresponses(**kwargs)
        except LIBRARY_ERRORS as exc:
            raise _failure(exc, request) from exc
        return self._response(request, response)

    def send_sync(self, request: LLMRequest) -> LLMResponse:
        """Blocking twin of ``send``, through ``litellm.responses``."""
        kwargs = self._kwargs(request)
        try:
            response = litellm.responses(**kwargs)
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
                items.extend(_input_items(turn, self.bridged))
            elif isinstance(turn, Output):
                items.extend(
                    _output_items(turn, keep_plain_reasoning=settings.store or self.bridged)
                )
            elif isinstance(turn, CacheBoundary) and self._cache_marks:
                part = _mark_cache_breakpoint(items)
                if part is not None and all(part is not mark for mark in marks):
                    marks.append(part)
        keep_last_breakpoints(marks)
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
            kwargs["tool_choice"] = _tool_choice(request.tool_choice)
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
        if self._api_key is not None:
            kwargs["api_key"] = self._api_key
        if settings.extra_headers:
            kwargs["extra_headers"] = dict(settings.extra_headers)
        if settings.extra_body:
            kwargs["extra_body"] = plain(settings.extra_body)
        for key, value in settings.litellm_params.items():
            kwargs[key] = plain(value)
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
        formats = self.capabilities.structured_output
        if "json_schema" in formats:
            strict = strict_schema(schema)
            text["format"] = {
                "type": "json_schema",
                "name": schema_name(output_type),
                "schema": strict if strict is not None else schema,
                "strict": strict is not None,
            }
            return
        if "json_object" in formats:
            text["format"] = {"type": "json_object"}
        items.append(_message(self.settings.instruction_role, json_instruction(schema)))

    # ---- response ----

    def _response(self, request: LLMRequest, response: Any) -> LLMResponse:
        """The response for ``response``; a reply without the API's shape is ``bad_request``.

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
        finish = _finish_reason(response, calls > 0, usage, self.settings.max_output_tokens)
        if finish == "stop" and not answer:
            finish = "error"  # nothing readable came back
        parsed = None
        if request.output_type is not None and not calls:
            parsed = parse_answer(
                ADAPTER_NAME,
                request.output_type,
                _answer_text(answer),
                refusal,
                finish,
                _incomplete_reason(response) == "content_filter",
            )
        return LLMResponse(
            output=Output(parts=tuple(parts), replay_scope=self.replay_scope),
            parsed=parsed,
            raw_response=response,
            finish_reason=finish,
            usage=usage,
            model_name=getattr(response, "model", None) or self.settings.model,
        )


def _bad_shape(detail: str) -> LLMFailure:
    return LLMFailure(
        "bad_request",
        f"{ADAPTER_NAME}: the reply does not have the shape of a Responses API response: {detail}",
    )


def _bridged(settings: LiteLLMResponsesSettings) -> bool:
    """Whether LiteLLM sends this model's requests through its chat bridge.

    The same steps LiteLLM's ``responses`` dispatch takes: an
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
        return True
    try:
        provider = params.get("custom_llm_provider")
        if provider is None:
            provider = litellm.get_llm_provider(model=model)[1]
        model, provider, _, _ = litellm.get_llm_provider(
            model=model, custom_llm_provider=provider, api_base=settings.api_base
        )
    except LIBRARY_ERRORS:
        return True
    model = model.removeprefix(_RESPONSES_PREFIX)
    config = ProviderConfigManager.get_provider_responses_api_config(provider=provider, model=model)
    return config is None


# ---- capabilities ----


def _check_capabilities(capabilities: Capabilities) -> None:
    """Raise ``config`` when ``capabilities`` list something this adapter can't send."""
    media = capabilities.media
    problems = []
    if media.audio is not None:
        problems.append("audio (the Responses format takes no audio input)")
    if media.video is not None:
        problems.append("video (the Responses format takes no video input)")
    unknown = sorted(set(capabilities.structured_output) - _STRUCTURED_FORMATS)
    if unknown:
        problems.append(f"structured-output formats {', '.join(unknown)}")
    if problems:
        raise LLMFailure(
            "config", f"{ADAPTER_NAME} can't send what the capabilities list: {'; '.join(problems)}"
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
    if isinstance(item, File) and item.media_type.lower() == "application/pdf":
        if not inline:
            return {"type": "input_file", "file_url": item.data_url}
        filename = str(item.vendor_metadata.get("filename") or "document.pdf")
        return {"type": "input_file", "filename": filename, "file_data": item.data_url}
    if isinstance(item, (Audio, Video)):
        raise _unsendable(item, "the Responses format takes no audio or video input")
    raise _unsendable(item, "the Responses format takes no such content")


def _unsendable(item: Media, reason: str) -> LLMFailure:
    return LLMFailure("bad_request", f"{ADAPTER_NAME} can't send {item!r}: {reason}")


def _output_items(turn: Output, *, keep_plain_reasoning: bool) -> list[dict[str, Any]]:
    """The items of an earlier output: each part's own item when it has one.

    A reasoning item without its encrypted content is left out unless
    ``keep_plain_reasoning`` (``store`` on, or the chat bridge): a native
    provider could only look it up among stored responses, and fails.
    """
    items: list[dict[str, Any]] = []
    for part in turn.parts:
        if isinstance(part.native, Mapping):
            item = plain(part.native)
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


def _tool_choice(choice: str) -> Any:
    if choice in ("auto", "required", "none"):
        return choice
    return {"type": "function", "name": choice}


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
        return {key: plain(value) for key, value in item.items() if value is not None}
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


def _finish_reason(
    response: Any, has_tool_calls: bool, usage: LLMUsage | None, ceiling: int | None
) -> FinishReason:
    """``length`` when cut off at the ceiling, ``error`` for any other incomplete reply.

    An incomplete reply without a reason (what the bridge returns for every
    incomplete reply) counts as cut off when ``max_output_tokens`` is set and
    the reply used all of it.
    """
    if getattr(response, "status", None) == "incomplete":
        reason = _incomplete_reason(response)
        if reason == "max_output_tokens":
            return "length"
        if (
            reason is None
            and ceiling is not None
            and usage is not None
            and usage.output_tokens >= ceiling
        ):
            return "length"
        return "error"  # the content filter, no reason (the bridge) or one not defined
    if has_tool_calls:
        return "tool_calls"
    return "stop"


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

_RESPONSE_CODE_KINDS: dict[str, FailureKind] = {
    **CODE_KINDS,
    "server_error": "transient",
    "rate_limit_exceeded": "rate_limit",
    "vector_store_timeout": "timeout",
}


def _response_failure(error: Any) -> LLMFailure:
    """The failure for a response returned with status ``failed``."""
    code = str(_field(error, "code") or "")
    message = str(_field(error, "message") or "")
    kind = _RESPONSE_CODE_KINDS.get(code, "bad_request")
    detail = f": {message}" if message else ""
    return LLMFailure(
        kind, f"{ADAPTER_NAME}: the response failed{f' ({code})' if code else ''}{detail}"
    )


def _failure(exc: BaseException, request: LLMRequest) -> LLMFailure:
    return failure(exc, request, ADAPTER_NAME, _CEILING_FIELDS)
