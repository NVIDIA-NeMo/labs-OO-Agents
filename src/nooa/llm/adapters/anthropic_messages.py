# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``anthropic-messages`` adapter: the Anthropic Messages API, through the ``anthropic`` SDK.

It serves Anthropic and gateways that speak the same API.
``AnthropicMessagesSettings`` is its config schema.

How the request maps onto the Messages API:

- The API has one top-level ``system`` field. ``Instructions`` before the
  first ``Input`` or ``Output`` go there, as text blocks in order.
  Instructions later in the turns are kept at their place by default
  (``mid_conversation_instructions: user``): they become a text block
  ``<instructions>...</instructions>`` in the user message at that point.
  With ``mid_conversation_instructions: system`` they are appended to the
  ``system`` field instead, in order (their position is lost, and the
  cached prefix changes with each one).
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
  with ``bad_request`` before sending. Empty text is left out (the API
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
  fails with ``bad_request`` before sending: the API needs a message.
- Tools become ``{name, description, input_schema}``; ``tool_choice`` maps to
  ``auto``, ``any``, ``none`` or ``{type: tool, name}``. When the capabilities
  list ``json_schema`` (the API's structured outputs, which also make strict
  tool use), tool schemas that fit are sent with ``strict: true``. A
  recursive model's schema, a top-level ``$ref``, gets its definition put at
  the top, so ``input_schema`` has ``type: object``.
- An ``output_type`` becomes ``output_config.format`` (a JSON schema) when
  the capabilities list ``json_schema`` and the schema fits; otherwise the
  schema goes in a last instruction (placed like late instructions). The
  answer is validated into the type; a reply that calls tools is not the
  answer yet, so its ``parsed`` is ``None``.
- Extended thinking forbids forcing a tool (``required`` or a named tool):
  for such a request with ``thinking`` ``enabled`` or ``adaptive``, the
  adapter sends ``thinking: {type: disabled}``, so the tool choice is
  honoured. Limits (not checked against the live API): some models reject
  ``disabled`` with HTTP 400, and an ``effort`` level may not be allowed with
  thinking off; forcing a tool then fails with ``bad_request``. With
  ``thinking`` unset the model's default applies, and if that default thinks,
  a forced tool can get the same 400; set ``thinking`` explicitly for such
  models.

How replies map back:

- Text, ``tool_use``, ``thinking`` and ``redacted_thinking`` blocks become
  ``Text``, ``ToolCall`` and ``Reasoning`` parts. The adapter runs client
  tools only: server-tool blocks (from server tools added through
  ``extra_body``) and other unknown blocks are dropped, a ``pause_turn``
  can't be continued, and a reply with no text or tool call left finishes
  with ``error``.
- ``end_turn`` and ``stop_sequence`` finish with ``stop``; ``tool_use`` (or
  any tool call) with ``tool_calls``; ``max_tokens``,
  ``model_context_window_exceeded`` and ``pause_turn`` with ``length``; a
  refusal, no stop reason or an unknown one with ``error``. An answer that
  does not fit the output type fails with ``context_window`` after
  ``model_context_window_exceeded`` and ``output_limit`` after
  ``max_tokens`` or ``pause_turn``.
- A reply without the API's shape (not an object, no list of content blocks,
  a block without a type, values of the wrong type) fails with
  ``bad_request``; any other exception while mapping is a bug and
  propagates.

``LLMUsage.input_tokens`` is all input tokens of the call, cached ones
included (as Chat Completions' ``prompt_tokens``): Anthropic's
``input_tokens`` counts only the uncached ones, so the adapter adds
``cache_read_input_tokens`` and ``cache_creation_input_tokens``, which are
also reported as ``cached_input_tokens`` and ``cache_write_input_tokens``.

Retries are the ``LLM`` class's job: the SDK clients are built with
``max_retries=0``. Tracing is too: the SDK's own OpenTelemetry spans are off.

Other notes:

- With ``api_key_env: None`` the SDK's placeholder key is not sent: its
  ``Authorization`` and ``X-Api-Key`` headers are dropped, except one that
  ``default_headers`` or ``extra_headers`` set (names compared ignoring case),
  so a gateway's own auth header goes out.
- Calls are not streamed. A reply with a large ``max_tokens`` (tens of
  thousands of tokens, thinking included) can take longer than ``timeout``
  (600 s by default) and then fails with ``timeout``; raise ``timeout`` for
  such entries.
- The SDK reads ``ANTHROPIC_CUSTOM_HEADERS`` from the environment (one
  ``Name: value`` per line) and adds those headers to every request;
  ``default_headers`` win over them. Keep that variable unset where the
  config entry alone should decide the headers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Literal

import anthropic
import httpx2
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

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
    Tool,
    ToolCall,
    ToolResult,
)
from nooa.media import File, Image, Media

__all__ = [
    "ADAPTER_NAME",
    "AnthropicMessagesAdapter",
    "AnthropicMessagesSettings",
    "ThinkingSettings",
]

ADAPTER_NAME = "anthropic-messages"
_DEFAULT_BASE_URL = "https://api.anthropic.com"
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_TOOL_ID = re.compile(r"^[A-Za-z0-9_-]+$")
_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})
_MIME_ALIASES = {"image/jpg": "image/jpeg"}
_PDF = "application/pdf"
_MAX_BREAKPOINTS = 4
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

    @property
    def on(self) -> bool:
        """True when the model thinks before it answers (``enabled`` or ``adaptive``)."""
        return self.type in ("enabled", "adaptive")


class AnthropicMessagesSettings(BaseModel):
    """The ``anthropic-messages`` config schema: the settings of one entry, in Anthropic's terms.

    Thinking, effort, stop sequences and the reply ceiling are fixed here,
    when the LLM is loaded; a request never changes them. Settings left
    ``None`` are not sent, so the API's default applies. The current Messages
    API (and SDK) has no sampling parameters (``temperature``, ``top_p``,
    ``top_k``); a gateway or older model that still takes them gets them
    through ``extra_body``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1, description="Model name the API knows")
    base_url: str = Field(default=_DEFAULT_BASE_URL, min_length=1)
    api_key_env: str | None = Field(
        default="ANTHROPIC_API_KEY",
        description="Environment variable holding the API key; None for gateways that "
        "authenticate through default_headers",
    )
    timeout: float = Field(default=600.0, gt=0, description="Seconds per request")
    default_headers: dict[str, str] = Field(
        default_factory=dict,
        description="Headers sent with each request; the SDK also adds those in "
        "ANTHROPIC_CUSTOM_HEADERS (these win)",
    )

    max_tokens: int = Field(
        default=8192,
        gt=0,
        description="Reply ceiling (the API requires one); thinking tokens count toward it",
    )
    stop_sequences: tuple[str, ...] = ()
    thinking: ThinkingSettings | None = None
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = Field(
        default=None, description="output_config.effort: how much effort the model spends"
    )
    cache_ttl: Literal["5m", "1h"] | None = Field(
        default=None, description="Lifetime of the cache breakpoints; None is the API's 5m"
    )
    automatic_cache: bool = Field(
        default=False,
        description="Send a top-level cache_control, so the API caches the whole prompt",
    )
    mid_conversation_instructions: Literal["user", "system"] = Field(
        default="user",
        description="Where instructions after the first turn go: a user text block at "
        "their place, or the system field",
    )
    disable_parallel_tool_use: bool | None = None
    service_tier: Literal["auto", "standard_only"] | None = None
    metadata_user_id: str | None = Field(
        default=None, min_length=1, description="metadata.user_id: an opaque id of the end user"
    )
    extra_headers: dict[str, str] = Field(
        default_factory=dict,
        description="Headers sent with each request, such as anthropic-beta",
    )
    extra_body: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra request fields, sent as given; server tools added here are "
        "not supported (the adapter reads client tool calls only)",
    )

    @field_validator("base_url")
    @classmethod
    def _strip_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @model_validator(mode="after")
    def _check_thinking(self) -> AnthropicMessagesSettings:
        thinking = self.thinking
        if thinking is None or not thinking.on:
            return self
        if thinking.budget_tokens is not None and thinking.budget_tokens >= self.max_tokens:
            raise ValueError("thinking.budget_tokens must be below max_tokens")
        return self


class AnthropicMessagesAdapter:
    """Adapter for the Anthropic Messages API; see the module docstring.

    The API key is read from ``settings.api_key_env`` here, once; a missing
    key raises ``LLMFailure`` of kind ``config``. So do capabilities this
    adapter can't send (audio, video, image types the API does not take,
    structured-output formats other than ``json_schema``), a ``max_tokens``
    above the capabilities' ``max_output_tokens`` and an ``effort`` that is
    not in a non-empty ``reasoning_levels``.
    ``http_client`` and ``sync_http_client`` replace the SDK's own HTTP
    clients (``httpx2``, which the SDK is built on), for shared connection
    pools and for tests.
    """

    def __init__(
        self,
        settings: AnthropicMessagesSettings,
        capabilities: Capabilities,
        *,
        http_client: httpx2.AsyncClient | None = None,
        sync_http_client: httpx2.Client | None = None,
    ) -> None:
        _check_capabilities(capabilities, settings)
        api_key = "no-key"  # passed so the SDK looks for no credentials; requests drop it
        if settings.api_key_env is not None:
            api_key = os.environ.get(settings.api_key_env, "")
            if not api_key:
                raise LLMFailure(
                    "config",
                    f"{ADAPTER_NAME}: the API key variable {settings.api_key_env} is not set",
                )
        options: dict[str, Any] = {
            "api_key": api_key,
            "base_url": settings.base_url,
            "timeout": settings.timeout,
            "max_retries": 0,  # the LLM class is the only retry owner
            "default_headers": settings.default_headers or None,
            "open_telemetry": False,  # tracing is the LLM class's job
        }
        self.settings = settings
        self.capabilities = capabilities
        self.replay_scope = f"{ADAPTER_NAME}:{settings.base_url}:{settings.model}"
        self._client = anthropic.AsyncAnthropic(**options, http_client=http_client)
        self._sync_client = anthropic.Anthropic(**options, http_client=sync_http_client)

    async def send(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` as one Messages call."""
        body = self._body(request)
        try:
            message = await self._client.messages.create(**body)
        except (anthropic.AnthropicError, httpx2.HTTPError) as exc:
            raise _failure(exc, request) from exc
        return self._response(request, message)

    def send_sync(self, request: LLMRequest) -> LLMResponse:
        """Blocking twin of ``send``."""
        body = self._body(request)
        try:
            message = self._sync_client.messages.create(**body)
        except (anthropic.AnthropicError, httpx2.HTTPError) as exc:
            raise _failure(exc, request) from exc
        return self._response(request, message)

    # ---- request ----

    def _body(self, request: LLMRequest) -> dict[str, Any]:
        """The keyword arguments of ``messages.create`` for ``request``."""
        settings = self.settings
        wire = _Wire(settings.mid_conversation_instructions)
        for turn in request.turns:
            if isinstance(turn, Instructions):
                wire.instructions(turn.text)
            elif isinstance(turn, Input):
                wire.input(turn)
            elif isinstance(turn, Output):
                wire.output(turn)
            elif isinstance(turn, CacheBoundary):
                wire.boundary()
        output_format = None
        if request.output_type is not None:
            output_format = self._output_format(request.output_type)
            if output_format is None:
                wire.instructions(_schema_instruction(request.output_type), late=True)
        limit = _MAX_BREAKPOINTS - (1 if settings.automatic_cache else 0)
        cache_control = _cache_control(settings.cache_ttl)
        system, messages = wire.finish(cache_control, limit)
        if not messages:
            raise LLMFailure(
                "bad_request",
                f"{ADAPTER_NAME}: the request has no input or output turn to send "
                "(the API needs at least one message; instructions alone go to system)",
            )
        body: dict[str, Any] = {
            "model": settings.model,
            "max_tokens": settings.max_tokens,
            "messages": messages,
            "timeout": settings.timeout,
        }
        if system:
            body["system"] = system
        forced = bool(request.tools) and request.tool_choice not in ("auto", "none")
        if request.tools:
            strict = "json_schema" in self.capabilities.structured_output
            body["tools"] = [_tool(tool, strict) for tool in request.tools]
            body["tool_choice"] = _tool_choice(
                request.tool_choice, settings.disable_parallel_tool_use
            )
        if settings.thinking is not None:
            if forced and settings.thinking.on:
                body["thinking"] = {"type": "disabled"}  # thinking can't force a tool
            else:
                body["thinking"] = settings.thinking.model_dump(exclude_none=True)
        output_config: dict[str, Any] = {}
        if settings.effort is not None:
            output_config["effort"] = settings.effort
        if output_format is not None:
            output_config["format"] = output_format
        if output_config:
            body["output_config"] = output_config
        if settings.service_tier is not None:
            body["service_tier"] = settings.service_tier
        if settings.stop_sequences:
            body["stop_sequences"] = list(settings.stop_sequences)
        if settings.metadata_user_id is not None:
            body["metadata"] = {"user_id": settings.metadata_user_id}
        if settings.automatic_cache:
            body["cache_control"] = cache_control
        headers: dict[str, Any] = dict(settings.extra_headers)
        if settings.api_key_env is None:
            # drop the SDK's placeholder key, but not a header the gateway's auth sets
            given = {name.lower() for name in (*settings.default_headers, *headers)}
            for name in ("Authorization", "X-Api-Key"):
                if name.lower() not in given:
                    headers[name] = anthropic.omit
        if headers:
            body["extra_headers"] = headers
        if settings.extra_body:
            body["extra_body"] = settings.extra_body
        return body

    def _output_format(self, output_type: type[BaseModel]) -> dict[str, Any] | None:
        """``output_config.format`` for ``output_type``, or ``None`` to ask in an instruction."""
        if "json_schema" not in self.capabilities.structured_output:
            return None
        schema = _strict_schema(_object_schema(output_type.model_json_schema()))
        if schema is None:
            return None
        return {"type": "json_schema", "schema": schema}

    # ---- response ----

    def _response(self, request: LLMRequest, message: Any) -> LLMResponse:
        """The response for ``message``; a reply without the API's shape is ``bad_request``.

        The SDK does not validate replies, so the mapping checks the shape it
        reads, and the reply's values are validated as they go into the
        response's types. Any other exception is a bug and propagates.
        """
        try:
            return self._map_response(request, message)
        except ValidationError as exc:
            raise _bad_shape(f"{exc.error_count()} invalid value(s): {exc}") from exc

    def _map_response(self, request: LLMRequest, message: Any) -> LLMResponse:
        if not isinstance(message, BaseModel):  # the SDK keeps a body it can't read as is
            raise _bad_shape("the body is not an object")
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            raise _bad_shape("no list of content blocks")
        parts: list[Text | ToolCall | Reasoning] = []
        dropped = False
        for block in content:
            kind = getattr(block, "type", None) if isinstance(block, BaseModel) else None
            if not isinstance(kind, str):
                raise _bad_shape("a content block without a type")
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
        stop_reason = getattr(message, "stop_reason", None)
        finish = _finish_reason(stop_reason, has_calls)
        if dropped and not has_calls and not any(isinstance(p, Text) for p in parts):
            finish = "error"  # nothing this adapter can read came back
        parsed = None
        if request.output_type is not None and not has_calls:
            parsed = _parse(request.output_type, parts, stop_reason, finish)
        return LLMResponse(
            output=Output(parts=tuple(parts), replay_scope=self.replay_scope),
            parsed=parsed,
            raw_response=message,
            finish_reason=finish,
            usage=_usage(getattr(message, "usage", None)),
            model_name=getattr(message, "model", None) or self.settings.model,
        )


def _bad_shape(detail: str) -> LLMFailure:
    return LLMFailure(
        "bad_request", f"{ADAPTER_NAME}: the server's reply does not have the API's shape: {detail}"
    )


# ---- capabilities ----


def _check_capabilities(capabilities: Capabilities, settings: AnthropicMessagesSettings) -> None:
    """Raise ``config`` when ``capabilities`` list something this adapter can't send."""
    media = capabilities.media
    problems = []
    if media.audio is not None:
        problems.append("audio (the API takes none)")
    if media.video is not None:
        problems.append("video (the API takes none)")
    if media.image is not None:
        unknown = sorted({_mime(m) for m in media.image.mime_types} - _IMAGE_TYPES)
        if unknown:
            problems.append(f"image types {', '.join(unknown)}")
    if media.pdf is not None and media.pdf.mime_types:
        if {m.lower() for m in media.pdf.mime_types} - {_PDF}:
            problems.append("document types other than application/pdf")
    unknown_formats = sorted(set(capabilities.structured_output) - {"json_schema"})
    if unknown_formats:
        problems.append(f"structured-output formats {', '.join(unknown_formats)}")
    ceiling = capabilities.max_output_tokens
    if ceiling is not None and settings.max_tokens > ceiling:
        problems.append(f"max_tokens {settings.max_tokens} above the model's {ceiling}")
    levels = capabilities.reasoning_levels
    if settings.effort is not None and levels and settings.effort not in levels:
        problems.append(f"effort {settings.effort} not in the model's {', '.join(levels)}")
    if problems:
        raise LLMFailure(
            "config", f"{ADAPTER_NAME} can't send what is configured: {'; '.join(problems)}"
        )


def _mime(media_type: str) -> str:
    mime = media_type.lower()
    return _MIME_ALIASES.get(mime, mime)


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

    def __init__(self, late_instructions: Literal["user", "system"]) -> None:
        self.late_instructions = late_instructions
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
        if (not late and not self.messages) or self.late_instructions == "system":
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
        # Results go before blocks already in this message, maybe one marked for the
        # cache: the marked prefix only grows, so the cached part stays valid.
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


def _cache_control(ttl: str | None) -> dict[str, Any]:
    control: dict[str, Any] = {"type": "ephemeral"}
    if ttl is not None:
        control["ttl"] = ttl
    return control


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
        mime = _mime(item.media_type)
        if mime not in _IMAGE_TYPES:
            raise _unsendable(item, "images must be PNG, JPEG, GIF or WebP")
        source = {"type": "base64", "media_type": mime, "data": _base64(item)}
        return {"type": "image", "source": source}
    if isinstance(item, File) and item.media_type.lower() == _PDF:
        if not inline:
            return {"type": "document", "source": {"type": "url", "url": item.data_url}}
        source = {"type": "base64", "media_type": _PDF, "data": _base64(item)}
        return {"type": "document", "source": source}
    raise _unsendable(item, "the API takes no such content")


def _unsendable(item: Media, reason: str) -> LLMFailure:
    return LLMFailure("bad_request", f"{ADAPTER_NAME} can't send {item!r}: {reason}")


def _base64(item: Media) -> str:
    header, _, data = item.data_url.partition(",")
    if not header.lower().endswith(";base64"):
        raise _unsendable(item, "inline content must be base64")
    return data


def _output_block(part: Text | ToolCall | Reasoning) -> dict[str, Any] | None:
    """The assistant block for an earlier output part; ``None`` when nothing goes back."""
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
        return _plain(native)
    return None  # reasoning without Anthropic's data has nothing to send back


def _tool_input(arguments: str) -> dict[str, Any]:
    try:
        value = json.loads(arguments) if arguments.strip() else {}
    except ValueError:
        value = None
    if isinstance(value, dict):
        return value
    return {"invalid_json_arguments": arguments}


def _plain(value: Any) -> Any:
    """A JSON value of ``native`` data (kept frozen) as plain dicts and lists."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _tool(tool: Tool, strict: bool) -> dict[str, Any]:
    if not _TOOL_NAME.fullmatch(tool.name):
        raise LLMFailure(
            "bad_request",
            f"{ADAPTER_NAME}: tool name {tool.name!r} must be 1-64 letters, digits, '_' or '-'",
        )
    schema = _object_schema(tool.parameters_model.model_json_schema())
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


def _tool_choice(choice: str, disable_parallel: bool | None) -> dict[str, Any]:
    if choice == "none":
        return {"type": "none"}
    if choice == "auto":
        wire: dict[str, Any] = {"type": "auto"}
    elif choice == "required":
        wire = {"type": "any"}
    else:
        wire = {"type": "tool", "name": choice}
    if disable_parallel is not None:
        wire["disable_parallel_tool_use"] = disable_parallel
    return wire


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


def _has_open_object(node: Any) -> bool:
    if isinstance(node, Mapping):
        extra = node.get("additionalProperties")
        if extra is not None and extra is not False:
            return True
        return any(_has_open_object(value) for value in node.values())
    if isinstance(node, list):
        return any(_has_open_object(value) for value in node)
    return False


def _schema_instruction(output_type: type[BaseModel]) -> str:
    return (
        "Answer with only one JSON object that fits this JSON schema, with no other text:\n"
        + json.dumps(output_type.model_json_schema())
    )


# ---- response helpers ----


def _finish_reason(reason: Any, has_tool_calls: bool) -> FinishReason:
    """The finish reason; a refusal, no reason (the API always sends one) or an unknown one is ``error``."""
    if reason in ("max_tokens", "model_context_window_exceeded", "pause_turn"):
        return "length"  # the turn is not finished
    if reason == "refusal":
        return "error"
    if has_tool_calls or reason == "tool_use":
        return "tool_calls"
    if reason in ("end_turn", "stop_sequence"):
        return "stop"
    return "error"


def _parse(
    output_type: type[BaseModel],
    parts: list[Text | ToolCall | Reasoning],
    stop_reason: Any,
    finish: FinishReason,
) -> BaseModel:
    """The answer validated into ``output_type``, or the failure that explains why not."""
    text = "".join(part.text for part in parts if isinstance(part, Text))
    if stop_reason == "refusal":
        raise LLMFailure("bad_request", f"{ADAPTER_NAME}: the model refused: {text}")
    try:
        return output_type.model_validate_json(_strip_fence(text))
    except ValidationError as exc:
        name = output_type.__name__
        if stop_reason == "model_context_window_exceeded":
            raise LLMFailure(
                "context_window",
                f"{ADAPTER_NAME}: the answer was cut off at the model's context window "
                f"before it fit {name}",
            ) from exc
        if stop_reason == "pause_turn":
            raise LLMFailure(
                "output_limit",
                f"{ADAPTER_NAME}: the model paused its turn before the answer fit {name}",
            ) from exc
        if finish == "length":
            raise LLMFailure(
                "output_limit",
                f"{ADAPTER_NAME}: the answer was cut off at the reply ceiling before it fit {name}",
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


def _usage(usage: Any) -> LLMUsage | None:
    """Usage with ``input_tokens`` counting all input, cached and cache-written included."""
    if usage is None:
        return None
    if not isinstance(usage, BaseModel):
        raise _bad_shape("usage that is not an object")
    cached = _count(usage, "cache_read_input_tokens")
    written = _count(usage, "cache_creation_input_tokens")
    details = getattr(usage, "output_tokens_details", None)
    return LLMUsage(
        input_tokens=_count(usage, "input_tokens") + cached + written,
        output_tokens=_count(usage, "output_tokens"),
        cached_input_tokens=cached,
        cache_write_input_tokens=written,
        reasoning_tokens=_count(details, "thinking_tokens") if details is not None else 0,
    )


def _count(holder: Any, name: str) -> int:
    value = getattr(holder, name, None)
    if value is None:
        return 0
    if not isinstance(value, int) or isinstance(value, bool):
        raise _bad_shape(f"{name} that is not a whole number")
    return value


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


def _failure(exc: anthropic.AnthropicError | httpx2.HTTPError, request: LLMRequest) -> LLMFailure:
    """The ``LLMFailure`` that stands for an SDK or HTTP exception.

    Only those are mapped; any other exception is a bug and propagates (the
    ``LLM`` class reports it).
    """
    if isinstance(exc, anthropic.APIStatusError):
        status = exc.status_code
        error_type, code, message = _error_details(exc)
        kind = _status_kind(status, error_type, code, message, request)
        if kind in ("transient", "timeout") and _should_not_retry(exc.response.headers):
            kind = "bad_request"
        label = code or error_type
        detail = f": {message}" if message else ""
        return LLMFailure(
            kind,
            f"{ADAPTER_NAME}: HTTP {status}{f' {label}' if label else ''}{detail}",
            retry_after=_retry_after(exc.response.headers),
            status_code=status,
        )
    if isinstance(exc, (anthropic.APITimeoutError, httpx2.TimeoutException)):
        return LLMFailure("timeout", f"{ADAPTER_NAME}: the request timed out")
    if isinstance(exc, (anthropic.APIConnectionError, httpx2.TransportError)):
        cause = exc.__cause__ or exc
        return LLMFailure("transient", f"{ADAPTER_NAME}: connection failed: {cause}")
    if isinstance(exc, anthropic.CredentialsError):
        return LLMFailure("config", f"{ADAPTER_NAME}: credentials: {exc}")
    return LLMFailure(
        "bad_request", f"{ADAPTER_NAME}: the call failed: {type(exc).__name__}: {exc}"
    )


def _error_details(exc: anthropic.APIStatusError) -> tuple[str, str, str]:
    """The error type, error code and message of an error response."""
    body = exc.body
    error = body.get("error") if isinstance(body, Mapping) else None
    if not isinstance(error, Mapping):
        return "", "", str(body or "")
    details = error.get("details")
    code = details.get("error_code") if isinstance(details, Mapping) else None
    return str(error.get("type") or ""), str(code or ""), str(error.get("message") or "")


def _status_kind(
    status: int, error_type: str, code: str, message: str, request: LLMRequest
) -> FailureKind:
    text = message.lower()
    if error_type == "billing_error" or code == "enforced_spend_limit_reached" or status == 402:
        return "config"  # never retried: waiting does not add credit
    if "credit balance" in text:
        return "config"
    if status == 429 or error_type == "rate_limit_error":
        return "rate_limit"
    if status == 408 or status == 504 or error_type == "timeout_error":
        return "timeout"
    if status == 529 or error_type in ("overloaded_error", "api_error"):
        return "transient"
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
    if "max_tokens" in text and ("maximum" in text or "exceed" in text or ">" in text):
        return "config"  # the reply ceiling set at load is above what the model allows
    if any(word in text for word in _MEDIA_WORDS):
        if any(word in text for word in _LIMIT_WORDS):
            return "media_limit"
        if any(word in text for word in _REJECT_WORDS):
            return "media_rejected"
    return "bad_request"


def _should_not_retry(headers: Mapping[str, str]) -> bool:
    """True when the server says, with ``x-should-retry: false``, that a retry can't help.

    A status that is otherwise transient then maps to ``bad_request``, which
    the ``LLM`` class does not retry; 429 stays ``rate_limit``.
    """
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
