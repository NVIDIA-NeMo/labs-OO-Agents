# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``anthropic-messages`` adapter: the Anthropic Messages API, through the ``anthropic`` SDK.

It serves Anthropic and gateways that speak the same API.
``AnthropicMessagesSettings`` is its config schema.

How the request maps onto the Messages API:

- The API has one top-level ``system`` field. ``Instructions`` before the
  first ``Input`` or ``Output`` go there, as text blocks in order.
  Instructions later in the turns are kept at their place: they become a
  text block ``<instructions>...</instructions>`` in the user message at that
  point, so the cached prefix before them stays the same.
- Turns must alternate between ``user`` and ``assistant``: an ``Input`` and
  late instructions become user content, an ``Output`` assistant content, and
  consecutive messages of the same role are merged into one (a turn with
  nothing to send, such as only empty text, adds no message). In each user
  message, ``tool_result`` blocks come first, as the API requires, then the
  other blocks in order.
- Images become ``image`` blocks (base64 for PNG, JPEG, GIF and WebP, or a
  URL); PDFs ``document`` blocks (base64 or URL). A tool result's content may
  hold text, images and PDFs. The API takes no audio or video: capabilities
  that list them fail at construction, and such content in a request fails
  with ``BadRequest`` before sending. Empty text is left out (the API
  rejects empty text blocks).
- An ``Output`` becomes assistant content in order: text blocks, ``tool_use``
  blocks (``input`` is the arguments parsed as JSON; arguments that are not
  a JSON object, for example cut-off JSON from another provider, are sent as
  ``{"invalid_json_arguments": "<the text>"}`` so the model still sees what
  was written) and the ``thinking`` and ``redacted_thinking`` blocks kept in
  ``Reasoning.native``, sent back exactly as received, signature included.
  Reasoning without such data is left out.
- Tool-call ids the API can't take (it allows only letters, digits, ``_``
  and ``-``) are replaced by ``toolu_`` and a hash of the id, the same for
  the call and its result, so a history written by another provider still
  pairs up.
- ``CacheBoundary`` puts ``cache_control`` (``ephemeral``, with
  ``cache_ttl`` when set) on the last block before it that can carry one (not
  thinking). The API takes at most four breakpoints per request: the last
  four are kept (three with ``automatic_cache``, which uses one).
- A request with no ``Input`` or ``Output`` to send (only instructions, say)
  fails with ``BadRequest`` before sending: the API needs a message.
- Tools become ``{name, description, input_schema}``; the model may call
  any of them (the API's default tool choice, ``auto``; with
  ``disable_parallel_tool_use`` on, ``tool_choice`` carries only that
  flag). A request with ``tool_use="must_not"`` keeps its tools and sends
  ``tool_choice: {"type": "none"}``. With the ``structured_outputs`` setting on (the API's structured
  outputs, which also make strict tool use), tool schemas that fit are sent
  with ``strict: true``. A recursive model's schema, a top-level ``$ref``,
  gets its definition put at the top, so ``input_schema`` has ``type:
  object``.
- An ``output_type`` becomes ``output_config.format`` (a JSON schema) when
  ``structured_outputs`` is on and the schema fits; otherwise the schema
  goes in a last instruction (placed like late instructions). The answer is
  validated into the type; a reply that calls tools is not the answer yet,
  so its ``parsed`` is ``None``, unless the request said
  ``tool_use="must_not"``: then its text is the answer and is parsed (the
  ``LLM`` class removes the calls).
- The request fields an entry sets (``AnthropicRequestFields``) are sent as
  named. ``reasoning_level`` is sent as ``output_config.effort``, unless
  ``reasoning_settings`` has request fields for that level; then those are
  sent instead. ``max_output_tokens`` is sent as ``max_tokens``; the API
  requires one, so unset it is ``capabilities.max_output_tokens``.
- Thinking is sent ``disabled`` when the request continues a tool loop
  (trailing tool results) whose assistant turn calls tools without a leading
  thinking block, as after a turn another model wrote: the API rejects such
  a turn with thinking on. Limits (not checked against the live API): some
  models reject ``disabled`` with HTTP 400, and an ``effort`` level may not
  be allowed with thinking off; such a request then fails with
  ``BadRequest``.

How replies map back:

- Text, ``tool_use``, ``thinking`` and ``redacted_thinking`` blocks become
  ``Text``, ``ToolCall`` and ``Reasoning`` parts. The adapter runs client
  tools only: server-tool blocks (from server tools added through
  ``extra_body``) and other unknown blocks are dropped, and a reply with no
  text or tool call left fails with ``BadRequest``.
- The stop reason decides whether the reply is complete. ``max_tokens``
  (the reply ceiling) raises ``OutputLimit`` with the partial response.
  ``pause_turn`` raises ``OutputLimit`` too: the API paused a long turn to
  be continued by sending it back, which this adapter does not do, so the
  turn is cut off; the partial response holds what was written.
  ``model_context_window_exceeded`` raises ``ContextExceeded`` (the reply
  ran into the context window; a shorter history is the remedy). ``refusal``
  raises ``Refused`` with the partial response (its reason is the text
  the model wrote, if any). Any other stop reason (``end_turn``,
  ``stop_sequence``, ``tool_use``, an unknown one or none) is a complete
  reply. Tool calls are the reply's ``ToolCall`` parts.

``LLMUsage.input_tokens`` is all input tokens of the call, cached ones
included: Anthropic's ``input_tokens`` counts only the uncached ones, so the
adapter adds ``cache_read_input_tokens`` and
``cache_creation_input_tokens``, which are also reported as
``cached_input_tokens`` and ``cache_write_input_tokens``. Anthropic's
``output_tokens`` already counts thinking tokens, so it is
``LLMUsage.output_tokens`` as it is; ``reasoning_tokens`` is the thinking
share when the API reports one (``output_tokens_details.thinking_tokens``),
else ``None`` (not reported). A cache count the reply leaves out adds
nothing to ``input_tokens``, and ``input_tokens`` is ``None`` when
Anthropic's own ``input_tokens`` is.
``LLMUsage.cost_usd`` is always ``None`` (unknown): the API reports no cost.

Retries are the ``LLM`` class's job: the SDK clients are built with
``max_retries=0``. Tracing is too: the SDK's own OpenTelemetry spans are off.
HTTP clients passed in are borrowed: the adapter never closes them, so
several adapters can share one connection pool (``connection_options``
builds such a pair). The API has no prompt cache key; caching follows the
cache boundaries.

Other notes:

- With ``api_key_env: None`` the key is the placeholder ``no-key``; a
  gateway's own auth header goes in ``default_headers``.
- Calls are not streamed. ``timeout`` defaults to 600 seconds: without a
  timeout the SDK refuses, before sending, a non-streamed call whose
  ``max_tokens`` could take longer than ten minutes. A reply that takes
  longer than ``timeout`` fails with ``CallTimeout``.
- ``extra_body`` may not name a request field the adapter or the entry's
  settings set (the model, the messages, the tools and tool policy,
  ``max_tokens``, thinking, ``output_config``...): that is a ``ConfigError``
  when the adapter is built. Other fields pass.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

import anthropic
import httpx2
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from nooa._immutable_json import json_containers
from nooa.llm.adapters._shared import (
    StandardSettings,
    check_extra_fields,
    check_standard_settings,
    check_tool_name,
    effective_settings,
    has_media,
    json_instruction,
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
    Tool,
    ToolCall,
    ToolResult,
)
from nooa.media import Audio, File, Image, Media, Video

__all__ = [
    "AnthropicMessagesAdapter",
    "AnthropicMessagesSettings",
    "AnthropicMetadata",
    "AnthropicRequestFields",
    "ThinkingSettings",
    "connection_options",
]

ADAPTER_NAME = "anthropic-messages"
_DEFAULT_BASE_URL = "https://api.anthropic.com"
_TOOL_ID = re.compile(r"^[A-Za-z0-9_-]+$")
_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})
_PDF = "application/pdf"
_MAX_BREAKPOINTS = 4
"""The most ``cache_control`` breakpoints the Messages API takes per request."""
_REPLAYED_BLOCKS = frozenset({"thinking", "redacted_thinking"})


class ThinkingSettings(BaseModel):
    """The request's ``thinking`` field: extended thinking, in the API's terms.

    ``enabled`` needs ``budget_tokens`` (at least 1024, below ``max_tokens``);
    ``adaptive`` lets the model decide how much to think (pair it with
    ``effort``); ``disabled`` turns thinking off; ``between_tools`` also turns
    it off, but short progress notes the model writes between tool calls come
    back as thinking blocks. ``display`` ``omitted`` returns thinking blocks
    without their text (the signature still comes back). Fields left ``None``
    are not sent.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["enabled", "adaptive", "disabled", "between_tools"]
    budget_tokens: int | None = Field(default=None, ge=1024)
    display: Literal["summarized", "omitted"] | None = None

    @model_validator(mode="after")
    def _check_budget(self) -> ThinkingSettings:
        if self.type == "enabled" and self.budget_tokens is None:
            raise ValueError("thinking type 'enabled' needs budget_tokens")
        if self.type != "enabled" and self.budget_tokens is not None:
            raise ValueError("budget_tokens goes only with thinking type 'enabled'")
        if self.type in ("disabled", "between_tools") and self.display is not None:
            raise ValueError(f"display does not go with thinking type {self.type!r}")
        return self


class AnthropicMetadata(BaseModel):
    """The request's ``metadata`` object."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    user_id: str | None = Field(default=None, min_length=1, description="An opaque end-user id")


class AnthropicRequestFields(BaseModel):
    """The Messages request fields an entry may set, named as the API names them.

    A field left ``None`` is not sent, so the API's default applies. The
    current Messages API (and SDK) has no sampling parameters
    (``temperature``, ``top_p``, ``top_k``); a gateway or older model that
    still takes them gets them through ``extra_body``, which is sent as
    given and may not name a field the adapter sets itself.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    thinking: ThinkingSettings | None = None
    stop_sequences: tuple[str, ...] | None = None
    service_tier: Literal["auto", "standard_only"] | None = None
    metadata: AnthropicMetadata | None = None
    extra_body: dict[str, Any] | None = Field(
        default=None,
        description="Extra request fields, sent as given; server tools added here are "
        "not supported (the adapter reads client tool calls only)",
    )


class AnthropicMessagesSettings(StandardSettings, AnthropicRequestFields):
    """The ``anthropic-messages`` config schema: the settings of one entry, in Anthropic's terms.

    The request fields (``AnthropicRequestFields``), the reasoning level and
    the reply ceiling are fixed here, when the LLM is loaded; a request never
    changes them. ``reasoning_settings`` maps a reasoning level to the
    request fields it sends instead of ``output_config.effort``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1, description="Model name the API knows")
    base_url: str = Field(default=_DEFAULT_BASE_URL, min_length=1)
    api_key_env: str | None = Field(
        default="ANTHROPIC_API_KEY",
        description="Environment variable holding the API key; None for gateways that "
        "authenticate through default_headers",
    )
    timeout: float = Field(
        default=600,
        gt=0,
        description="Seconds per request; the SDK needs one for non-streamed calls "
        "with a large max_tokens",
    )
    default_headers: dict[str, str] = Field(
        default_factory=dict,
        description="Headers sent with each request",
    )
    reasoning_settings: dict[str, AnthropicRequestFields] = Field(
        default_factory=dict,
        description="Request fields to send per reasoning level, instead of output_config.effort",
    )
    cache_ttl: Literal["5m", "1h"] | None = Field(
        default=None, description="Lifetime of the cache breakpoints; None is the API's 5m"
    )
    automatic_cache: bool = Field(
        default=False,
        description="Send a top-level cache_control, so the API caches the whole prompt",
    )
    structured_outputs: bool = Field(
        default=False,
        description="Use the API's structured outputs: output_config.format for output "
        "types and strict: true for tools whose schema fits; off sends the schema in an "
        "instruction and tools without strict",
    )
    disable_parallel_tool_use: bool = Field(
        default=False,
        description="Let the model call at most one tool per reply (tool_choice's flag)",
    )
    extra_headers: dict[str, str] = Field(
        default_factory=dict,
        description="Headers sent with each request, such as anthropic-beta",
    )

    @field_validator("base_url")
    @classmethod
    def _strip_slash(cls, value: str) -> str:
        return value.rstrip("/")


_OWNED_FIELDS = frozenset(
    {
        *AnthropicRequestFields.model_fields,
        "model",
        "max_tokens",
        "messages",
        "system",
        "tools",
        "tool_choice",
        "output_config",
        "cache_control",
        "stream",
    }
    - {"extra_body"}
)
"""The request fields the adapter sets itself; ``extra_body`` may not name them."""


def connection_options() -> dict[str, Any]:
    """A new pair of the SDK's default HTTP clients (``httpx2``), as adapter options.

    Adapters given the pair share its connection pool and never close it;
    whoever builds the pair closes it.
    """
    return {
        "http_client": anthropic.DefaultAsyncHttpxClient(),
        "sync_http_client": anthropic.DefaultHttpxClient(),
    }


class AnthropicMessagesAdapter:
    """Adapter for the Anthropic Messages API; see the module docstring.

    The API key is read from ``settings.api_key_env`` here, once; a missing
    key raises ``ConfigError``. So do capabilities this adapter can't send
    (audio, video, image types the API does not take) or produce (any
    ``media_output``: the API returns text only), a reasoning level or
    ceiling the capabilities don't allow, and no ceiling at all (neither
    ``max_output_tokens`` nor ``capabilities.max_output_tokens``).
    ``http_client`` and ``sync_http_client`` replace the SDK's own HTTP
    clients (``httpx2``, which the SDK is built on), for shared connection
    pools and for tests; the adapter never closes them.
    """

    connection_settings: ClassVar[tuple[str, ...]] = ("api_key_env", "default_headers")
    """Settings whose values give a load its own connections and limiter key."""

    def __init__(
        self,
        settings: AnthropicMessagesSettings,
        capabilities: Capabilities,
        *,
        http_client: httpx2.AsyncClient | None = None,
        sync_http_client: httpx2.Client | None = None,
    ) -> None:
        _check_capabilities(capabilities)
        check_standard_settings(ADAPTER_NAME, settings, capabilities)
        settings = effective_settings(ADAPTER_NAME, settings)
        for fields in (settings, *settings.reasoning_settings.values()):
            check_extra_fields(ADAPTER_NAME, "extra_body", fields.extra_body or {}, _OWNED_FIELDS)
        # the ceiling sent: the API requires one
        ceiling = settings.max_output_tokens or capabilities.max_output_tokens
        if ceiling is None:
            raise ConfigError(f"{ADAPTER_NAME}: set max_output_tokens (the API needs a ceiling)")
        options: dict[str, Any] = {
            # without a key variable: a placeholder, so the SDK looks for no credentials
            "api_key": read_api_key(ADAPTER_NAME, settings.api_key_env) or "no-key",
            "base_url": settings.base_url,
            "max_retries": 0,  # the LLM class is the only retry owner
            "default_headers": settings.default_headers or None,
            "open_telemetry": False,  # tracing is the LLM class's job
            "timeout": settings.timeout,
        }
        self.settings = settings
        self.capabilities = capabilities
        self.max_output_tokens: int = ceiling
        self._client = anthropic.AsyncAnthropic(**options, http_client=http_client)
        self._sync_client = anthropic.Anthropic(**options, http_client=sync_http_client)

    def send(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` as one Messages call."""
        body = self._body(request)
        try:
            message = self._sync_client.messages.create(**body)
        except (anthropic.AnthropicError, httpx2.HTTPError) as exc:
            raise _failure(exc, request) from exc
        return self._response(request, message)

    async def asend(self, request: LLMRequest) -> LLMResponse:
        """Async twin of ``send``."""
        body = self._body(request)
        try:
            message = await self._client.messages.create(**body)
        except (anthropic.AnthropicError, httpx2.HTTPError) as exc:
            raise _failure(exc, request) from exc
        return self._response(request, message)

    # ---- request ----

    def _body(self, request: LLMRequest) -> dict[str, Any]:
        """The keyword arguments of ``messages.create`` for ``request``."""
        settings = self.settings
        wire = _Wire()
        for turn in request.turns:
            if isinstance(turn, Instructions):
                wire.instructions(turn.text)
            elif isinstance(turn, Input):
                wire.input(turn)
            elif isinstance(turn, Output):
                wire.output(turn)
            elif isinstance(turn, CacheBoundary):
                wire.boundary()
        if not wire.messages:  # checked before a schema instruction would become a message
            raise BadRequest(
                f"{ADAPTER_NAME}: the request has no input or output turn to send "
                "(the API needs at least one message; instructions alone go to system)",
            )
        output_format = None
        if request.output_type is not None:
            output_format = self._output_format(request.output_type)
            if output_format is None:
                schema = request.output_type.model_json_schema()
                wire.instructions(json_instruction(schema), late=True)
        limit = _MAX_BREAKPOINTS - (1 if settings.automatic_cache else 0)
        cache_control = merge_fields({"type": "ephemeral"}, {"ttl": settings.cache_ttl})
        system, messages = wire.finish(cache_control, limit)
        body: dict[str, Any] = {
            "model": settings.model,
            "messages": messages,
            **request_fields(settings, AnthropicRequestFields),
        }
        level = settings.reasoning_level
        effort = None if level in settings.reasoning_settings else level
        output_config = merge_fields({}, {"effort": effort, "format": output_format})
        merge_fields(
            body,
            {
                "max_tokens": self.max_output_tokens,
                "system": system or None,
                "output_config": output_config or None,
                "cache_control": cache_control if settings.automatic_cache else None,
                "extra_headers": settings.extra_headers or None,
            },
        )
        if request.tools:
            strict = settings.structured_outputs
            body["tools"] = [_tool(tool, strict) for tool in request.tools]
            if request.tool_use == "must_not":
                body["tool_choice"] = {"type": "none"}
            elif settings.disable_parallel_tool_use:
                body["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
        thinking = body.get("thinking")
        if thinking and thinking["type"] in ("enabled", "adaptive"):
            if _unthought_tool_loop(messages):
                # A tool loop whose assistant turn does not start with thinking
                # (written by another model) can't go on with thinking on.
                body["thinking"] = {"type": "disabled"}
        return body

    def _output_format(self, output_type: type[BaseModel]) -> dict[str, Any] | None:
        """``output_config.format`` for ``output_type``, or ``None`` to ask in an instruction."""
        if not self.settings.structured_outputs:
            return None
        schema = _strict_schema(_object_schema(output_type.model_json_schema()))
        if schema is None:
            return None
        return {"type": "json_schema", "schema": schema}

    # ---- response ----

    def _response(self, request: LLMRequest, message: Any) -> LLMResponse:
        parts: list[Text | ToolCall | Reasoning] = []
        dropped = False
        for block in message.content:
            kind = block.type
            if kind == "text":
                parts.append(Text(text=block.text))
            elif kind == "tool_use":
                arguments = json.dumps(block.input, separators=(",", ":"), ensure_ascii=False)
                parts.append(ToolCall(id=block.id, name=block.name, arguments=arguments))
            elif kind == "thinking":
                native = {
                    "type": "thinking",
                    "thinking": block.thinking,
                    "signature": block.signature,
                }
                parts.append(Reasoning(text=block.thinking, native=native))
            elif kind == "redacted_thinking":
                parts.append(Reasoning(native={"type": "redacted_thinking", "data": block.data}))
            else:
                dropped = True  # server-tool and other blocks: the adapter runs client tools only
        has_calls = any(isinstance(p, ToolCall) for p in parts)
        response = LLMResponse(
            output=Output(parts=tuple(parts)),
            raw_response=message,
            usage=_usage(message.usage),
            model_name=message.model or self.settings.model,
        )
        _check_stop(message.stop_reason, parts, response)
        if dropped and not has_calls and not any(isinstance(p, Text) for p in parts):
            raise BadRequest(  # nothing this adapter can read came back
                f"{ADAPTER_NAME}: the reply holds only blocks this adapter does not read "
                "(server tools are not supported)",
            )
        if request.output_type is None:
            return response
        if has_calls and (
            request.tool_use != "must_not" or not any(isinstance(p, Text) for p in parts)
        ):
            # A turn that calls tools is not the answer yet. With "must_not"
            # the LLM class removes the calls, and reports a reply of calls only.
            return response
        return response.model_copy(update={"parsed": _parse(request.output_type, parts)})


# ---- capabilities ----


def _check_capabilities(capabilities: Capabilities) -> None:
    """Raise ``ConfigError`` when ``capabilities`` list something this adapter can't send."""
    problems = []
    for key in capabilities.media_input:
        if key in _IMAGE_TYPES or key in ("image/*", _PDF):
            continue
        problems.append(f"{key} (the API takes PNG, JPEG, GIF and WebP images and PDFs only)")
    if capabilities.media_output:
        problems.append("media output (the API returns text only)")
    if problems:
        raise ConfigError(f"{ADAPTER_NAME} can't send what is configured: {'; '.join(problems)}")


# ---- request helpers ----


class _Message:
    """One wire message being built; a user message keeps its tool results first."""

    def __init__(self, role: str) -> None:
        self.role = role
        self.results: list[dict[str, Any]] = []
        self.blocks: list[dict[str, Any]] = []

    def content(self) -> list[dict[str, Any]]:
        return [*self.results, *self.blocks]


class _Wire:
    """Builds ``system`` and ``messages`` from the turns in order."""

    def __init__(self) -> None:
        self.system: list[dict[str, Any]] = []
        self.messages: list[_Message] = []
        self.marks: list[dict[str, Any]] = []

    def _message(self, role: str) -> _Message:
        """The message to add to; called only once a block lands, so roles alternate."""
        if not self.messages or self.messages[-1].role != role:
            self.messages.append(_Message(role))
        return self.messages[-1]

    def instructions(self, text: str, *, late: bool = False) -> None:
        if not text:
            return
        if not late and not self.messages:
            self.system.append({"type": "text", "text": text})
            return
        wrapped = f"<instructions>\n{text}\n</instructions>"
        self._message("user").blocks.append({"type": "text", "text": wrapped})

    def input(self, turn: Input) -> None:
        results: list[dict[str, Any]] = []
        blocks: list[dict[str, Any]] = []
        for part in turn.parts:
            if isinstance(part, ToolResult):
                results.append(_tool_result(part))
            elif (block := _content_block(part)) is not None:
                blocks.append(block)
        if not results and not blocks:
            return
        message = self._message("user")
        # The API needs tool results first in a user message, so they go before
        # blocks already in this message. If one of those blocks is marked for the
        # cache, the prefix before the mark changes and that entry is not reused.
        message.results.extend(results)
        message.blocks.extend(blocks)

    def output(self, turn: Output) -> None:
        blocks = [block for part in turn.parts if (block := _output_block(part)) is not None]
        if blocks:
            self._message("assistant").blocks.extend(blocks)

    def boundary(self) -> None:
        """Mark the last block so far that can carry ``cache_control``."""
        candidates: list[dict[str, Any]] = []
        if self.messages:
            for message in reversed(self.messages):
                candidates.extend(reversed(message.content()))
        candidates.extend(reversed(self.system))
        for block in candidates:
            if block.get("type") not in _REPLAYED_BLOCKS:
                if not any(block is mark for mark in self.marks):
                    self.marks.append(block)
                return

    def finish(
        self, cache_control: dict[str, Any], limit: int
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        for block in self.marks[-limit:] if limit > 0 else ():
            block["cache_control"] = dict(cache_control)
        messages = [
            {"role": message.role, "content": content}
            for message in self.messages
            if (content := message.content())
        ]
        return self.system, messages


def _unthought_tool_loop(messages: list[dict[str, Any]]) -> bool:
    """Whether the request continues a tool loop whose assistant turn has no leading thinking.

    With thinking on, the API needs the assistant turn before trailing tool
    results to start with a thinking block when it calls tools.
    """
    if len(messages) < 2 or messages[-1]["role"] != "user":
        return False
    if not any(block.get("type") == "tool_result" for block in messages[-1]["content"]):
        return False
    previous = messages[-2]
    if previous["role"] != "assistant":
        return False
    blocks = previous["content"]
    calls_tools = any(block.get("type") == "tool_use" for block in blocks)
    return calls_tools and blocks[0].get("type") not in _REPLAYED_BLOCKS


def _wire_id(tool_call_id: str) -> str:
    """``tool_call_id`` if the API takes it, else a stable id made from its hash."""
    if _TOOL_ID.fullmatch(tool_call_id):
        return tool_call_id
    return "toolu_" + hashlib.sha256(tool_call_id.encode()).hexdigest()[:32]


def _tool_result(result: ToolResult) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": _wire_id(result.tool_call_id)}
    if isinstance(result.content, str):
        block["content"] = result.content
    else:
        block["content"] = [
            content for item in result.content if (content := _content_block(item)) is not None
        ]
    return block


def _content_block(item: Content) -> dict[str, Any] | None:
    """The content block for a text or media item; ``None`` for empty text."""
    if isinstance(item, str):
        return {"type": "text", "text": item} if item else None
    inline = item.data_url[:5].lower() == "data:"
    if isinstance(item, Image):
        if not inline:
            return {"type": "image", "source": {"type": "url", "url": item.data_url}}
        mime = normalized_mime(item.media_type)
        if mime not in _IMAGE_TYPES:
            raise _unsendable(item, "images must be PNG, JPEG, GIF or WebP")
        source = {"type": "base64", "media_type": mime, "data": _base64(item)}
        return {"type": "image", "source": source}
    if isinstance(item, File) and normalized_mime(item.media_type) == _PDF:
        if not inline:
            return {"type": "document", "source": {"type": "url", "url": item.data_url}}
        source = {"type": "base64", "media_type": _PDF, "data": _base64(item)}
        return {"type": "document", "source": source}
    raise _unsendable(item, "the API takes no such content")


def _unsendable(item: Media, reason: str) -> ModelError:
    # the type and media type only: the repr reads the data
    kind = f"{type(item).__name__} ({item.media_type})"
    return BadRequest(f"{ADAPTER_NAME} can't send {kind}: {reason}")


def _base64(item: Media) -> str:
    try:
        return item.base64_data()
    except ValueError:
        raise _unsendable(item, "inline content must be base64") from None


def _output_block(part: OutputPart) -> dict[str, Any] | None:
    """The assistant block for an earlier output part; ``None`` when nothing goes back."""
    if isinstance(part, (Image, Audio, Video)):
        return None  # the API returns no media; another model's media are notes by now
    if isinstance(part, Text):
        return {"type": "text", "text": part.text} if part.text else None
    if isinstance(part, ToolCall):
        return {
            "type": "tool_use",
            "id": _wire_id(part.id),
            "name": part.name,
            "input": _tool_input(part.arguments),
        }
    native = part.native
    if isinstance(native, Mapping) and native.get("type") in _REPLAYED_BLOCKS:
        return json_containers(native)
    return None  # reasoning without Anthropic's data has nothing to send back


def _tool_input(arguments: str) -> dict[str, Any]:
    try:
        value = json.loads(arguments) if arguments.strip() else {}
    except ValueError:
        value = None
    if isinstance(value, dict):
        return value
    return {"invalid_json_arguments": arguments}


def _tool(tool: Tool, strict: bool) -> dict[str, Any]:
    check_tool_name(ADAPTER_NAME, tool.name)
    schema = _object_schema(tool_schema(tool))
    strict_schema = _strict_schema(schema) if strict else None
    wire: dict[str, Any] = {
        "name": tool.name,
        "description": tool.description,
        "input_schema": strict_schema if strict_schema is not None else schema,
    }
    if strict_schema is not None:
        wire["strict"] = True
    return wire


def _object_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """``schema`` with ``type: object`` at the top, as ``input_schema`` asks.

    A recursive model's schema is a ``$ref`` into ``$defs``; the referenced
    definition is put at the top level, with the ``$defs`` kept for the
    references inside it.
    """
    ref = schema.get("$ref")
    defs = schema.get("$defs")
    if "type" in schema or not isinstance(ref, str) or not isinstance(defs, Mapping):
        return schema
    target = defs.get(ref.removeprefix("#/$defs/")) if ref.startswith("#/$defs/") else None
    if not isinstance(target, Mapping) or target.get("type") != "object":
        return schema
    rest = {key: value for key, value in schema.items() if key not in ("$ref", "$defs")}
    return {**target, **rest, "$defs": defs}


def _strict_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
    """``schema`` in the form the API's structured outputs take, or ``None`` when it can't be.

    The SDK's ``transform_schema`` does the conversion (every object gets
    ``additionalProperties: false``; keywords the API does not take move into
    the description, and the local validation still checks them). An open
    object (such as a ``dict`` field) would be closed by that, which changes
    the type, so a schema with one is not sent strict; nor is one the SDK
    can't convert.
    """
    if _has_open_object(schema):
        return None
    try:
        return anthropic.transform_schema(json.loads(json.dumps(schema)))
    except (TypeError, ValueError):
        return None


_NAME_MAPS = frozenset({"properties", "$defs", "definitions", "patternProperties"})
"""Keywords whose value maps names to schemas: the names are not keywords."""


def _has_open_object(node: Any) -> bool:
    if isinstance(node, list):
        return any(_has_open_object(value) for value in node)
    if not isinstance(node, Mapping):
        return False
    extra = node.get("additionalProperties")
    if extra is not None and extra is not False:
        return True
    for key, value in node.items():
        if key in _NAME_MAPS and isinstance(value, Mapping):
            if any(_has_open_object(sub) for sub in value.values()):
                return True
        elif _has_open_object(value):
            return True
    return False


# ---- response helpers ----


def _check_stop(
    stop_reason: Any, parts: list[Text | ToolCall | Reasoning], response: LLMResponse
) -> None:
    """Raise the failure a stop reason stands for; other stop reasons are a complete reply."""
    if stop_reason == "max_tokens":
        raise OutputLimit(
            f"{ADAPTER_NAME}: the reply was cut off at the reply ceiling", partial=response
        )
    if stop_reason == "pause_turn":
        # The API paused a long turn, to be continued by sending it back; this
        # adapter does not continue turns, so the reply is cut off here.
        raise OutputLimit(
            f"{ADAPTER_NAME}: the model paused its turn before it finished (pause_turn)",
            partial=response,
        )
    if stop_reason == "model_context_window_exceeded":
        raise ContextExceeded(
            f"{ADAPTER_NAME}: the reply was cut off at the model's context window",
        )
    if stop_reason == "refusal":
        text = "".join(part.text for part in parts if isinstance(part, Text)).strip()
        raise Refused(
            f"{ADAPTER_NAME}: the model refused{f': {text}' if text else ''}",
            reason=text or None,
            partial=response,
        )


def _parse(output_type: type[BaseModel], parts: list[Text | ToolCall | Reasoning]) -> BaseModel:
    """The answer validated into ``output_type``; an answer that does not fit is ``BadRequest``."""
    text = "".join(part.text for part in parts if isinstance(part, Text))
    try:
        return output_type.model_validate_json(strip_fence(text))
    except ValidationError as exc:
        raise BadRequest(
            f"{ADAPTER_NAME}: the answer does not fit {output_type.__name__}: "
            f"{exc.error_count()} validation error(s)",
        ) from exc


def _usage(usage: Any) -> LLMUsage | None:
    """Usage with ``input_tokens`` counting all input, cached and cache-written included."""
    if usage is None:
        return None
    cached = getattr(usage, "cache_read_input_tokens", None)
    written = getattr(usage, "cache_creation_input_tokens", None)
    uncached = getattr(usage, "input_tokens", None)
    details = getattr(usage, "output_tokens_details", None)
    return LLMUsage(
        input_tokens=None if uncached is None else uncached + (cached or 0) + (written or 0),
        output_tokens=getattr(usage, "output_tokens", None),
        cached_input_tokens=cached,
        cache_write_input_tokens=written,
        reasoning_tokens=getattr(details, "thinking_tokens", None),
    )


# ---- errors ----

_CONTEXT_PHRASES = (
    "prompt is too long",
    "context limit",
    "context window",
    "context length",
    "too many tokens",
)
_MEDIA_WORDS = ("image", "pdf", "document")
_LIMIT_WORDS = ("too large", "too many", "exceed", "maximum", "too big")
_REJECT_WORDS = (
    "invalid",
    "not valid",
    "could not",
    "unable to",
    "unsupported",
    "does not match",
    "corrupt",
)


def _failure(exc: anthropic.AnthropicError | httpx2.HTTPError, request: LLMRequest) -> ModelError:
    """The ``ModelError`` that stands for an SDK or HTTP exception.

    Only those are mapped; any other exception is a bug and propagates (the
    ``LLM`` class reports it).
    """
    if isinstance(exc, anthropic.APIStatusError):
        status = exc.status_code
        error_type, code, message = _error_details(exc)
        cls = _status_failure(status, error_type, code, message, request)
        if cls in (Transient, CallTimeout) and should_not_retry(exc.response.headers):
            cls = BadRequest
        label = code or error_type
        detail = f": {message}" if message else ""
        text = f"{ADAPTER_NAME}: HTTP {status}{f' {label}' if label else ''}{detail}"
        wait = retry_after(exc.response.headers)
        if cls is MediaLimit:
            return MediaLimit(text, limit=stated_media_limit(message), retry_after=wait)
        return cls(text, retry_after=wait)
    if isinstance(exc, (anthropic.APITimeoutError, httpx2.TimeoutException)):
        return CallTimeout(f"{ADAPTER_NAME}: the request timed out")
    if isinstance(exc, (anthropic.APIConnectionError, httpx2.TransportError)):
        cause = exc.__cause__ or exc
        return Transient(f"{ADAPTER_NAME}: connection failed: {cause}")
    if isinstance(exc, anthropic.CredentialsError):
        return ConfigError(f"{ADAPTER_NAME}: credentials: {exc}")
    return BadRequest(f"{ADAPTER_NAME}: the call failed: {type(exc).__name__}: {exc}")


def _error_details(exc: anthropic.APIStatusError) -> tuple[str, str, str]:
    """The error type, error code and message of an error response."""
    body = exc.body
    error = body.get("error") if isinstance(body, Mapping) else None
    if not isinstance(error, Mapping):
        return "", "", str(body or "")
    details = error.get("details")
    code = details.get("error_code") if isinstance(details, Mapping) else None
    return str(error.get("type") or ""), str(code or ""), str(error.get("message") or "")


def _status_failure(
    status: int, error_type: str, code: str, message: str, request: LLMRequest
) -> type[ModelError]:
    text = message.lower()
    if error_type == "billing_error" or code == "enforced_spend_limit_reached" or status == 402:
        return ConfigError  # never retried: waiting does not add credit
    if "credit balance" in text:
        return ConfigError
    if status == 429 or error_type == "rate_limit_error":
        return RateLimited
    if status == 408 or status == 504 or error_type == "timeout_error":
        return CallTimeout
    if status == 529 or error_type in ("overloaded_error", "api_error"):
        return Transient
    if status == 409 or status >= 500:
        return Transient
    if status in (401, 403):
        return AuthError
    if status == 404:
        return ConfigError
    if status == 413:
        return MediaLimit if has_media(request) else ContextExceeded
    if any(phrase in text for phrase in _CONTEXT_PHRASES):
        return ContextExceeded
    if "max_tokens" in text and ("maximum" in text or "exceed" in text or ">" in text):
        return ConfigError  # the reply ceiling set at load is above what the model allows
    if any(word in text for word in _MEDIA_WORDS):
        if any(word in text for word in _LIMIT_WORDS):
            return MediaLimit
        if any(word in text for word in _REJECT_WORDS):
            return MediaRejected
    return BadRequest
