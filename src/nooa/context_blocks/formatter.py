# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Formatters for context blocks and provider output.

Two orthogonal formatters:

1. :class:`BlockFormatter` — turns a list of resolved blocks (both system-role
   context blocks and event blocks) into a neutral ``list[RenderedMessage]``.
   Owns semantic choices: how each block is wrapped (XML / Markdown / plain),
   how events are serialized, how system blocks are concatenated into a single
   system message.

2. :class:`ProviderFormatter` — a thin syntactic adapter that reshapes the
   neutral message list into the OpenAI-compatible ``list[dict]`` that
   UnifiedLLM accepts (:class:`OpenAIProviderFormatter`, also the shape of
   traces and relays), or into the turns of a ``nooa.llm`` request
   (:class:`TurnsProviderFormatter`). Provider-specific wire translation
   happens downstream (LiteLLM, the client's own projection, or a
   ``nooa.llm`` adapter), never here.

This split keeps the "format" axis (XML / Markdown / Plain) orthogonal to the
message-shape axis. Neither knows about the other.
"""

import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import StrEnum
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    from nooa.config.truncation_config import FormatConfig
    from nooa.llm_types import LLMResponse

from nooa.agentdoc import pformat
from nooa.context_blocks.events import (
    CODEACT_INLINE_RETURN,
    EventBase,
    LiveContextSnapshot,
    ToolCallEvent,
)
from nooa.context_blocks.exceptions import UnsupportedContextLayout
from nooa.context_blocks.models import (
    RenderedMessage,
    ResolvedBlock,
    Role,
    ToolCallInfo,
)


def assistant_message(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """``nooa.llm_types.assistant_message``, imported late to avoid an import cycle.

    ``nooa.llm_types`` imports ``nooa.llm``, whose media types import the
    runtime, which imports this package.
    """
    from nooa.llm_types import assistant_message as build

    return build(*args, **kwargs)


def _is_llm_response(event: EventBase | None) -> TypeGuard["LLMResponse"]:
    """Recognize the public assistant IR without exposing its provider internals.

    The formatter owns event-to-message semantics. Keeping this dispatch here
    avoids assistant-specific hooks on every EventBase subclass. The lazy import
    avoids the cycle through LLMResponse's EventBase definition.
    """
    from nooa.llm_types import LLMResponse

    return isinstance(event, LLMResponse)


class FormatType(StrEnum):
    """Format type identifier used for block-level truncation."""

    XML = "xml"
    MARKDOWN = "markdown"
    PLAIN = "plain"


FORMAT_XML = FormatType.XML
FORMAT_MARKDOWN = FormatType.MARKDOWN
FORMAT_PLAIN = FormatType.PLAIN


# ---------------------------------------------------------------------------
# BlockFormatter — blocks → neutral message list
# ---------------------------------------------------------------------------


class BlockFormatter(ABC):
    """Turn resolved blocks into a neutral list of :class:`RenderedMessage`.

    Subclasses implement :meth:`format` to decide both the ordering of messages
    and the wrapping of each block's content. The stock implementations
    partition by ``block.role``: SYSTEM blocks concatenate into a single system
    message, event blocks emit per-event messages.
    """

    @property
    @abstractmethod
    def format_type(self) -> FormatType:
        """Return format type (FORMAT_XML / FORMAT_MARKDOWN / FORMAT_PLAIN).

        Used by :func:`render_context` to pick the right block-level truncation
        strategy for oversized content.
        """
        ...

    @abstractmethod
    def format(self, blocks: list[ResolvedBlock]) -> list[RenderedMessage]:
        """Convert all resolved blocks into a neutral message list.

        Args:
            blocks: All resolved blocks, already truncated and with event
                content pre-serialized by :func:`render_context`. System
                blocks appear before event blocks.

        Returns:
            A list of :class:`RenderedMessage`, in final display order.
        """
        ...

    def format_event(
        self,
        event: EventBase,
        event_format: "FormatConfig | None" = None,
    ) -> str:
        """Serialize a non-tool-call event into string content.

        Called by :func:`render_context` to materialize event content as a
        string. ToolCallEvents are handled structurally by :meth:`format` —
        they are not routed through ``format_event``.

        ASSISTANT-role events (``Message``, ``Reasoning``, ``LLMResponse``) with
        string content replay verbatim — no ``EventName(...)`` repr — so the
        model's past turns look exactly like what it naturally emits.
        Non-string content (e.g. structured Pydantic models from Predict)
        falls through to ``pformat`` like other events.

        Everything else uses :func:`pformat` with structural bounds
        (``max_string``, ``max_length``, ``max_depth``) from ``event_format``.
        No OOM-safety cap is applied here — that belongs to L2 (stdout/stderr
        capture).
        """
        if _is_llm_response(event):
            return event.replay_content
        if isinstance(event, LiveContextSnapshot):
            return event.content  # exactly what the model saw, no repr
        if event.event_role is Role.ASSISTANT:
            content = getattr(event, "content", None)
            if isinstance(content, str):
                return content
        kwargs: dict[str, Any] = {}
        if event_format is not None:
            kwargs.update(event_format.model_dump())
        return pformat(event, **kwargs)

    def format_description(self) -> str:
        """Return a human-readable description of the block format.

        Embedded in the default agent system prompt so the LLM understands
        how context blocks are structured. Subclasses should override.
        """
        return ""


# ---------------------------------------------------------------------------
# Helpers shared by the stock BlockFormatters
# ---------------------------------------------------------------------------


def _xml_system_block(block: ResolvedBlock) -> str:
    """Wrap a system block's content in an XML tag, labelled with its ``expr`` if set."""
    attrs = f' expr="{block.metadata.expr}"' if block.metadata.expr else ""
    return f"<{block.key}{attrs}>\n{block.content}\n</{block.key}>"


def _xml_message_content(block: ResolvedBlock) -> str:
    """Wrap an event block's content with a minimal role tag carrying metadata.

    * ``<sys>`` — USER-role events are framework-generated feedback to
      the LLM (``Task`` prompts, ``PythonOutput`` cells, ``Error`` /
      ``Feedback``, etc.). They share one wrapper because the event's
      class name is already inside the rendered content
      (``PythonOutput(...)``, ``Task(...)``) — nothing is lost, and the
      tag stays uniform across event types.
    * ASSISTANT-role events (``Message``, ``Reasoning``, ``LLMResponse``)
      are the LLM's own outputs: they pass through **unwrapped** so the
      model's past turns replay exactly as it produced them. Wrapping
      them (the old ``<agent>`` tag) taught models to emit
      ``<agent>...</agent>`` literally in new outputs.

    Other roles fall back to ``{role}_message`` (rare — events mostly
    carry USER or ASSISTANT).
    """
    if block.role == Role.ASSISTANT:
        return block.content
    if isinstance(block.event, LiveContextSnapshot):
        return block.content  # the snapshot is its own envelope; no <sys> wrapper
    role_label = "sys" if block.role == Role.USER else f"{block.role.value}_message"
    attrs: list[str] = []
    if block.metadata.expr:
        attrs.append(f'expr="{block.metadata.expr}"')
    if block.metadata.tag:
        attrs.append(f'tag="{block.metadata.tag}"')
    attr_str = (" " + " ".join(attrs)) if attrs else ""
    return f"<{role_label}{attr_str}>\n{block.content}\n</{role_label}>"


def _markdown_system_block(block: ResolvedBlock) -> str:
    header = block.key.replace("_", " ").title()
    inline_meta = ""
    if block.metadata.expr:
        inline_meta = ' `{"expr": "' + block.metadata.expr + '"}`'
    return f"# {header}{inline_meta}\n\n{block.content}"


def _markdown_message_content(block: ResolvedBlock) -> str:
    role_label = block.role.value.replace("_", " ").title() + " Message"
    meta_parts: list[str] = []
    if block.metadata.expr:
        meta_parts.append(f'"expr": "{block.metadata.expr}"')
    if block.metadata.tag:
        meta_parts.append(f'"tag": "{block.metadata.tag}"')
    inline_meta = (" `{" + ", ".join(meta_parts) + "}`") if meta_parts else ""
    return f"### {role_label}{inline_meta}\n\n{block.content}"


def _tool_result_message(event: ToolCallEvent) -> RenderedMessage:
    """Project one execution event into a provider-neutral tool result."""
    if event.result is None:
        raise UnsupportedContextLayout(f"ToolCallEvent {event.tool_call_id!r} has no result")
    return RenderedMessage(
        role=Role.TOOL,
        content=event.result.content,
        tool_call_id=event.tool_call_id,
    )


def _event_block_to_messages(
    block: ResolvedBlock,
    *,
    wrap_content: "Callable[[ResolvedBlock], str] | None",
) -> list[RenderedMessage]:
    """Convert a single event block into one or two :class:`RenderedMessage`s.

    ToolCallEvents fan out into an assistant tool-call message and a tool
    result message. Other events produce a single role-tagged message with
    wrapped content.

    Non-tool messages carry a one-element ``parts=[BlockPart(...)]`` so
    the journal publisher can content-address each event independently —
    repeated events across turns hash identically and don't retransmit.
    """
    from nooa.context_blocks.models import BlockPart

    if _is_llm_response(block.event):
        event = block.event
        if event.is_empty:
            return []
        # The event hook emits a portable replacement when rendering omits calls
        # or edits text, so incomplete turns cannot retain native authority.
        return [
            RenderedMessage(
                role=Role.ASSISTANT,
                content=block.content,
                reasoning=event.reasoning,
                replay_message=event,
            )
        ]

    if isinstance(block.event, ToolCallEvent):
        event = block.event
        if event.metadata.get("synthetic_type") == CODEACT_INLINE_RETURN:
            # Inline return_result() ran inside a Python cell. CodeAct records its
            # value for traces, but the provider never issued a separate return_result
            # tool call. Replaying this marker would invent an assistant turn/tool
            # pair (and duplicate the cell's completion) in subsequent prompts.
            return []
        return [
            RenderedMessage(
                role=Role.ASSISTANT,
                tool_calls=(
                    ToolCallInfo(
                        id=event.tool_call_id,
                        name=event.name,
                        arguments=event.arguments,
                    ),
                ),
            ),
            _tool_result_message(event),
        ]

    # Non-tool event
    content = (
        wrap_content(block)
        if wrap_content is not None
        and (block.event is None or block.metadata.expr or block.metadata.tag)
        else (block.content or "")
    )
    images = getattr(block.event, "images", None) if block.event is not None else None
    return [
        RenderedMessage(
            role=block.role,
            content=content,
            parts=[BlockPart(key=block.key, content=content)],
            images=images,
        )
    ]


def _event_blocks_to_messages(
    blocks: list[ResolvedBlock],
    *,
    wrap_content: "Callable[[ResolvedBlock], str] | None",
) -> list[RenderedMessage]:
    """Project the public event-list IR into neutral conversation turns.

    ``LLMResponse`` is the canonical assistant turn. Linked ``ToolCallEvent``
    objects describe executions of calls from that turn; they are not separate
    assistant turns. Grouping here preserves the provider's call batch and
    prevents call/result interleaving from changing its meaning.

    Legacy and synthetic ``ToolCallEvent`` objects without a response link
    remain independently renderable. Linked executions are only projected as
    part of a complete canonical response/result batch.
    """
    return [
        message
        for projection in _event_block_projections(blocks, wrap_content=wrap_content)
        for message in projection
    ]


def _event_block_projections(
    blocks: list[ResolvedBlock],
    *,
    wrap_content: "Callable[[ResolvedBlock], str] | None",
) -> list[list[RenderedMessage]]:
    """Project each input position, keeping canonical tool batches atomic.

    A replayable ``LLMResponse`` expands at its own position to the assistant
    call batch followed by all linked results. Linked execution sidecars then
    project to an empty list at their stored positions.
    """
    replayable_turn_ids = {
        block.event.id
        for block in blocks
        if _is_llm_response(block.event) and block.event.replay_tool_calls
    }
    executions: dict[str, dict[str, ToolCallEvent]] = {}
    for block in blocks:
        event = block.event
        if (
            isinstance(event, ToolCallEvent)
            and event.llm_response_id is not None
            and event.llm_response_id in replayable_turn_ids
        ):
            executions.setdefault(event.llm_response_id, {})[event.tool_call_id] = event

    projections: list[list[RenderedMessage]] = []
    for block in blocks:
        event = block.event
        if _is_llm_response(event) and event.replay_tool_calls:
            by_call_id = executions.get(event.id, {})
            # Old archives/direct constructions can contain duplicate ids.
            # They cannot be paired with executions, even when one id matches.
            calls = event.replay_tool_calls
            if len({call.id for call in calls}) != len(calls) or any(
                call.id not in by_call_id or by_call_id[call.id].result is None
                for call in event.replay_tool_calls
            ):
                raise UnsupportedContextLayout(
                    f"LLMResponse {event.id!r} has an incomplete execution batch; "
                    "select history through replayable()"
                )
            projection = [
                RenderedMessage(
                    role=Role.ASSISTANT,
                    content=block.content,
                    reasoning=event.reasoning,
                    tool_calls=tuple(
                        ToolCallInfo(id=call.id, name=call.name, arguments=call.arguments)
                        for call in event.replay_tool_calls
                    ),
                    replay_message=event,
                )
            ]
            for call in event.replay_tool_calls:
                projection.append(_tool_result_message(by_call_id[call.id]))
            projections.append(projection)
            continue

        # A linked execution renders inside its response's batch. Without that
        # response it would be a result for a call the model never sees.
        if isinstance(event, ToolCallEvent) and event.llm_response_id is not None:
            if event.llm_response_id not in replayable_turn_ids:
                raise UnsupportedContextLayout(
                    f"ToolCallEvent {event.tool_call_id!r} is linked to a response "
                    "outside the selection; select history through replayable()"
                )
            projections.append([])
            continue

        projections.append(_event_block_to_messages(block, wrap_content=wrap_content))
    return projections


def _build_messages(
    blocks: list[ResolvedBlock],
    *,
    wrap_system: "Callable[[ResolvedBlock], str]",
    wrap_message: "Callable[[ResolvedBlock], str] | None",
    system_separator: str = "\n\n",
) -> list[RenderedMessage]:
    """Common BlockFormatter.format() body used by XML and Markdown variants.

    Preserves input positions. Adjacent materialized blocks with the same role
    coalesce into one block-aware message. Canonical assistant tool-call turns
    expand atomically at the source response position.
    """
    if not blocks:
        return []

    from nooa.context_blocks.models import BlockPart, TextPart

    projections = _event_block_projections(blocks, wrap_content=wrap_message)
    messages: list[RenderedMessage] = []
    pending_blocks: list[ResolvedBlock] = []

    def flush_blocks() -> None:
        if not pending_blocks:
            return
        rendered = [wrap_system(block) for block in pending_blocks]
        parts: list[TextPart | BlockPart] = []
        for i, (block, content) in enumerate(zip(pending_blocks, rendered, strict=True)):
            if i:
                parts.append(TextPart(text=system_separator))
            parts.append(BlockPart(key=block.key, content=content))
        messages.append(
            RenderedMessage(
                role=pending_blocks[0].role,
                content=system_separator.join(rendered),
                parts=parts,
            )
        )
        pending_blocks.clear()

    for block, projection in zip(blocks, projections, strict=True):
        if block.event is None:
            if pending_blocks and pending_blocks[0].role != block.role:
                flush_blocks()
            pending_blocks.append(block)
            continue
        if not projection:
            continue
        flush_blocks()
        messages.extend(projection)
    flush_blocks()
    return messages


# ---------------------------------------------------------------------------
# Stock BlockFormatters
# ---------------------------------------------------------------------------


class XMLBlockFormatter(BlockFormatter):
    """Wrap each system block in an XML tag; wrap each event in a role tag.

    Example system output::

        <notes expr="self.context['notes']">
        Here are my notes...
        </notes>

    Example event output::

        <sys tag="1">
        Hello world
        </sys>
    """

    @property
    def format_type(self) -> FormatType:
        return FORMAT_XML

    def format_description(self) -> str:
        return (
            "Your prompt is organized in XML context blocks: `<name>CONTENT</name>`.\n"
            'A block with an `expr="..."` attribute shows the Python expression '
            "that produces its content.\n"
            'Event history: system entries in `<sys tag="N">`; '
            'reference via `self.events["N"]`. Your own messages appear '
            "as plain assistant turns."
        )

    def format(self, blocks: list[ResolvedBlock]) -> list[RenderedMessage]:
        return _build_messages(
            blocks,
            wrap_system=_xml_system_block,
            wrap_message=_xml_message_content,
        )


class MarkdownBlockFormatter(BlockFormatter):
    """Render each system block as a Markdown section; wrap events with Markdown headers.

    Example system output::

        # Notes `{"expr": "self.context['notes']"}`

        Here are my notes...
    """

    @property
    def format_type(self) -> FormatType:
        return FORMAT_MARKDOWN

    def format_description(self) -> str:
        return (
            "Your prompt is organized in context blocks with markdown headers: "
            "`# Block Name`.\n"
            'A block with an inline `{"expr": "..."}` annotation shows the Python '
            "expression that produces its content."
        )

    def format(self, blocks: list[ResolvedBlock]) -> list[RenderedMessage]:
        return _build_messages(
            blocks,
            wrap_system=_markdown_system_block,
            wrap_message=_markdown_message_content,
        )


# ---------------------------------------------------------------------------
# ProviderFormatter — neutral messages → provider wire format
# ---------------------------------------------------------------------------


class ProviderFormatter(ABC):
    """Reshape a neutral :class:`RenderedMessage` list into provider wire format.

    Thin syntactic adapter: does not wrap content, does not re-order, does not
    decide what goes where. Just translates message shape and tool-call
    conventions to the target API.
    """

    @abstractmethod
    def format(self, messages: list[RenderedMessage]) -> Any:
        """Return provider-specific output for this message list."""
        ...


def _append_openai_image_message(out: list[dict], msg: RenderedMessage) -> None:
    content_parts: list[dict] = [{"type": "text", "text": msg.content or ""}]
    content_parts.extend(msg.images or [])
    out.append({"role": msg.role.value, "content": content_parts})


def _with_reasoning(message: dict[str, Any], reasoning: str | None) -> dict[str, Any]:
    """Portable reasoning on synthetic messages needs no native-state carrier."""
    if reasoning:
        message["reasoning_content"] = reasoning
    return message


class OpenAIProviderFormatter(ProviderFormatter):
    """Emit OpenAI-compatible messages (``list[dict]``)."""

    def format(self, messages: list[RenderedMessage]) -> list[dict]:
        out: list[dict] = []
        for msg in messages:
            if msg.replay_message is not None:
                out.append(
                    msg.replay_message.render_message(
                        msg.content, msg.tool_calls, reasoning=msg.reasoning
                    )
                )
            elif msg.role in (Role.RUNTIME_EVENT, Role.METADATA):
                raise UnsupportedContextLayout(
                    f"OpenAI cannot represent context role {msg.role.value!r}"
                )
            elif msg.tool_calls:
                out.append(
                    assistant_message(
                        msg.content, tool_calls=msg.tool_calls, reasoning=msg.reasoning
                    )
                )
            elif msg.tool_call_id is not None:
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id,
                        "content": msg.content or "",
                    }
                )
            elif msg.images:
                _append_openai_image_message(out, msg)
            elif msg.role is Role.ASSISTANT:
                out.append(assistant_message(msg.content, reasoning=msg.reasoning))
            else:
                out.append(
                    _with_reasoning(
                        {"role": msg.role.value, "content": msg.content or ""},
                        msg.reasoning,
                    )
                )
        return out


class _CallIds:
    """Ids for tool calls stored without one, and for the results that answer them.

    ``nooa.llm`` needs an id on every call and result. A call stored without
    one gets a stand-in (from its event, or ``nooa_call_<n>`` counted along
    the request, skipping the ids in ``reserved``: those the request already
    uses); results with an empty id take the stand-ins in call order.
    """

    def __init__(self, reserved: set[str] | None = None) -> None:
        self._count = 0
        self._pending: list[str] = []
        self._reserved = set(reserved or ())

    def _new(self) -> str:
        while True:
            self._count += 1
            stand_in = f"nooa_call_{self._count}"
            if stand_in not in self._reserved:
                self._reserved.add(stand_in)
                return stand_in

    def call(self, call_id: str, stand_in: str | None = None) -> str:
        if call_id:
            return call_id
        if stand_in is None:
            stand_in = self._new()
        self._pending.append(stand_in)
        return stand_in

    def result(self, call_id: str) -> str:
        if call_id:
            return call_id
        if self._pending:
            return self._pending.pop(0)
        return self._new()


class TurnsProviderFormatter(ProviderFormatter):
    """Emit the turns of a ``nooa.llm.LLMRequest`` (``tuple[Turn, ...]``).

    The same rendered messages as :class:`OpenAIProviderFormatter`, as
    ``nooa.llm`` turns:

    - system messages become ``Instructions``, at their place;
    - user and other input messages become ``Input``; stored media (LiteLLM
      content blocks) become ``nooa.media`` objects here, the stored events
      keep their blocks;
    - a stored assistant turn (``LLMResponse``) rendered unchanged becomes its
      ``output`` (parts and ``replay_scope`` as stored); an edited one, and
      any assistant message without a stored turn, becomes an ``Output``
      without ``replay_scope``, so no provider data goes with it;
    - tool results become ``ToolResult`` parts; consecutive results share one
      ``Input``;
    - the cache boundary becomes ``nooa.llm.CacheBoundary``.

    Tool calls stored without an id get a stand-in id, and their results the
    same one.
    """

    def format(self, messages: list[RenderedMessage]) -> tuple[Any, ...]:
        from nooa.llm.types import CacheBoundary as Boundary
        from nooa.llm.types import Input, Instructions, ToolResult
        from nooa.llm_types import CacheBoundary, LLMResponse
        from nooa.runtime.media_capture import content_block_to_media

        turns: list[Any] = []
        ids = _CallIds(_request_call_ids(messages))
        for msg in messages:
            replay = msg.replay_message
            if isinstance(replay, CacheBoundary):
                turns.append(Boundary())
            elif isinstance(replay, LLMResponse):
                kept = replay.render_message(msg.content, msg.tool_calls, reasoning=msg.reasoning)
                if kept is replay:
                    for index, part in enumerate(replay.parts):
                        if part.kind == "tool_call" and not part.id:
                            ids.call("", replay.fallback_call_id(index))
                    turns.append(replay.output)
                else:
                    turns.append(_synthetic_output(msg, ids))
            elif msg.role in (Role.RUNTIME_EVENT, Role.METADATA):
                raise UnsupportedContextLayout(
                    f"nooa.llm turns cannot represent context role {msg.role.value!r}"
                )
            elif msg.tool_calls or msg.role is Role.ASSISTANT:
                turns.append(_synthetic_output(msg, ids))
            elif msg.tool_call_id is not None:
                result = ToolResult(
                    tool_call_id=ids.result(msg.tool_call_id), content=msg.content or ""
                )
                last = turns[-1] if turns else None
                if isinstance(last, Input) and all(
                    isinstance(part, ToolResult) for part in last.parts
                ):
                    turns[-1] = Input(parts=(*last.parts, result))
                else:
                    turns.append(Input(parts=(result,)))
            elif msg.role is Role.SYSTEM:
                turns.append(Instructions(text=msg.content or ""))
            else:
                media = tuple(content_block_to_media(block) for block in msg.images or ())
                text: tuple[str, ...] = (msg.content or "",) if msg.content or not media else ()
                turns.append(Input(parts=(*text, *media)))
        return tuple(turns)


def _request_call_ids(messages: list[RenderedMessage]) -> set[str]:
    """Every tool call id the messages already use: no stand-in may take one."""
    from nooa.llm_types import LLMResponse

    used: set[str] = set()
    for msg in messages:
        used.update(call.id for call in msg.tool_calls if call.id)
        if msg.tool_call_id:
            used.add(msg.tool_call_id)
        if isinstance(msg.replay_message, LLMResponse):
            used.update(
                part.id for part in msg.replay_message.parts if part.kind == "tool_call" and part.id
            )
    return used


def _synthetic_output(msg: RenderedMessage, ids: _CallIds) -> Any:
    """An ``Output`` from a message's public fields, without provider data."""
    from nooa.llm.types import Output, Reasoning, Text, ToolCall

    parts: list[Any] = []
    if msg.reasoning:
        parts.append(Reasoning(text=msg.reasoning))
    if msg.content or not msg.tool_calls:
        parts.append(Text(text=msg.content or ""))
    for call in msg.tool_calls:
        arguments = call.arguments
        parts.append(
            ToolCall(
                id=ids.call(call.id),
                name=call.name or "unknown_tool",
                arguments=arguments if isinstance(arguments, str) else json.dumps(arguments),
            )
        )
    return Output(parts=tuple(parts), replay_scope=None)
