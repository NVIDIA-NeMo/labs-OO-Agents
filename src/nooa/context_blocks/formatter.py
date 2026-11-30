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
   UnifiedLLM accepts. Provider-specific wire translation happens downstream
   (LiteLLM, or the client's own projection), never here.

This split keeps the "format" axis (XML / Markdown / Plain) orthogonal to the
message-shape axis. Neither knows about the other.
"""

import logging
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
from nooa.context_blocks.models import (
    RenderedMessage,
    ResolvedBlock,
    Role,
    ToolCallInfo,
)
from nooa.llm_types import assistant_message

logger = logging.getLogger(__name__)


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

    cell_output_in_tool_result: bool = True
    """Show a Python cell's output as its tool result when nothing the model
    sees came between the call and the output; ``False`` keeps the receipt and
    shows the output as its own message."""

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
    """Wrap a system block's content in an XML tag.

    ``expr=`` is only emitted for blocks produced by
    :meth:`ContextApi.set_dynamic` — static blocks, framework blocks, and
    strategy overrides render without the attribute so the prompt doesn't
    leak internal accessor syntax the LLM can't use.
    """
    show_expr = block.metadata.source_dynamic and block.metadata.expr
    attrs = f' expr="{block.metadata.expr}"' if show_expr else ""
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
    if block.metadata.source_dynamic and block.metadata.expr:
        attrs.append(f'expr="{block.metadata.expr}"')
    if block.metadata.tag:
        attrs.append(f'tag="{block.metadata.tag}"')
    attr_str = (" " + " ".join(attrs)) if attrs else ""
    return f"<{role_label}{attr_str}>\n{block.content}\n</{role_label}>"


def _markdown_system_block(block: ResolvedBlock) -> str:
    header = block.key.replace("_", " ").title()
    inline_meta = ""
    if block.metadata.source_dynamic and block.metadata.expr:
        inline_meta = ' `{"expr": "' + block.metadata.expr + '"}`'
    return f"# {header}{inline_meta}\n\n{block.content}"


def _markdown_message_content(block: ResolvedBlock) -> str:
    role_label = block.role.value.replace("_", " ").title() + " Message"
    meta_parts: list[str] = []
    if block.metadata.source_dynamic and block.metadata.expr:
        meta_parts.append(f'"expr": "{block.metadata.expr}"')
    if block.metadata.tag:
        meta_parts.append(f'"tag": "{block.metadata.tag}"')
    inline_meta = (" `{" + ", ".join(meta_parts) + "}`") if meta_parts else ""
    return f"### {role_label}{inline_meta}\n\n{block.content}"


def _tool_result_message(event: ToolCallEvent, content: str | None = None) -> RenderedMessage:
    """Project one execution event into a provider-neutral tool result.

    ``content``, when given, replaces the recorded result (a cell's output).
    """
    if content is None and event.result is not None:
        content = event.result.content
    elif content is None:
        logger.warning(
            "ToolCallEvent %s has result=None — emitting placeholder tool_result "
            "to prevent context corruption.",
            event.tool_call_id,
        )
        content = "(no result recorded)"
    return RenderedMessage(
        role=Role.TOOL,
        content=content,
        tool_call_id=event.tool_call_id,
    )


def _message_content(
    block: ResolvedBlock, wrap_content: "Callable[[ResolvedBlock], str] | None"
) -> str:
    """The text of a non-tool event's message, wrapped when it carries a tag or expr."""
    if wrap_content is not None and (block.metadata.expr or block.metadata.tag):
        return wrap_content(block)
    return block.content or ""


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
    content = _message_content(block, wrap_content)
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
    cell_output_in_tool_result: bool = True,
) -> list[RenderedMessage]:
    """Project the public event-list IR into neutral conversation turns.

    ``LLMResponse`` is the canonical assistant turn. Linked ``ToolCallEvent``
    objects describe executions of calls from that turn; they are not separate
    assistant turns. Grouping here preserves the provider's call batch and
    prevents call/result interleaving from changing its meaning.

    Legacy and synthetic ``ToolCallEvent`` objects without a response link
    remain independently renderable. Linked executions are only projected as
    part of a complete canonical response/result batch.

    With ``cell_output_in_tool_result``, a Python cell's output that is the
    next block the model sees after its call becomes that call's tool result
    and is not shown again. A cell that ran a generation method of the same
    agent has that method's events in between: a request already showed its
    receipt, so it keeps it and the output follows as its own message.
    """
    from nooa.events import PythonOutput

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

    # Call id -> index of the output block shown as its tool result. Blocks the
    # model never sees do not count as in between.
    cell_outputs: dict[str, int] = {}
    if cell_output_in_tool_result:
        hidden = (Role.RUNTIME_EVENT, Role.METADATA)
        seen = [i for i, b in enumerate(blocks) if b.role not in hidden]
        for before, index in zip(seen, seen[1:], strict=False):
            call, output = blocks[before].event, blocks[index].event
            if (
                isinstance(call, ToolCallEvent)
                and isinstance(output, PythonOutput)
                and output.tool_call_id == call.tool_call_id
                and not output.images
            ):
                cell_outputs[call.tool_call_id] = index
    moved: set[int] = set()

    def tool_result(event: ToolCallEvent) -> RenderedMessage:
        index = cell_outputs.get(event.tool_call_id)
        if index is None:
            return _tool_result_message(event)
        moved.add(index)  # only an output whose result is rendered is skipped
        return _tool_result_message(event, _message_content(blocks[index], wrap_content))

    messages: list[RenderedMessage] = []
    for index, block in enumerate(blocks):
        if index in moved:
            continue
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
                logger.warning(
                    "LLMResponse %s has an incomplete visible execution batch — "
                    "omitting the assistant tool-call turn from replay.",
                    event.id,
                )
                continue
            messages.append(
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
            )
            for call in event.replay_tool_calls:
                messages.append(tool_result(by_call_id[call.id]))
            continue

        # A linked execution is not an independent assistant turn. If its
        # source response was filtered out (or its batch is incomplete), fail
        # closed instead of fabricating provider history from the sidecar.
        if isinstance(event, ToolCallEvent) and event.llm_response_id is not None:
            continue

        rendered = _event_block_to_messages(block, wrap_content=wrap_content)
        if isinstance(event, ToolCallEvent) and len(rendered) == 2:
            rendered[1] = tool_result(event)
        messages.extend(rendered)
    return messages


def _build_messages(
    blocks: list[ResolvedBlock],
    *,
    wrap_system: "Callable[[ResolvedBlock], str]",
    wrap_message: "Callable[[ResolvedBlock], str] | None",
    system_separator: str = "\n\n",
    cell_output_in_tool_result: bool = True,
) -> list[RenderedMessage]:
    """Common BlockFormatter.format() body used by XML and Markdown variants.

    Always emits a SYSTEM message (empty content if no SYSTEM blocks) unless the
    input is completely empty. This matches the old renderer's behavior of
    always including a system slot for providers that expect one.

    The SYSTEM message is emitted with block-aware ``parts`` so the journal
    publisher can separate each block's content for dedup/hashing.
    """
    if not blocks:
        return []

    from nooa.context_blocks.models import BlockPart, TextPart

    system_blocks = [b for b in blocks if b.role == Role.SYSTEM]
    event_blocks = [b for b in blocks if b.role != Role.SYSTEM]

    system_rendered = [wrap_system(b) for b in system_blocks]
    system_content = system_separator.join(system_rendered)

    system_parts: list[TextPart | BlockPart] = []
    for i, (block, rendered) in enumerate(zip(system_blocks, system_rendered, strict=True)):
        if i > 0:
            system_parts.append(TextPart(text=system_separator))
        system_parts.append(BlockPart(key=block.key, content=rendered))

    messages: list[RenderedMessage] = [
        RenderedMessage(
            role=Role.SYSTEM,
            content=system_content,
            parts=system_parts if system_parts else None,
        )
    ]
    messages.extend(
        _event_blocks_to_messages(
            event_blocks,
            wrap_content=wrap_message,
            cell_output_in_tool_result=cell_output_in_tool_result,
        )
    )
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

        <user_message expr='self.events["1"]' tag="1">
        Hello world
        </user_message>
    """

    @property
    def format_type(self) -> FormatType:
        return FORMAT_XML

    def format_description(self) -> str:
        return (
            "Your prompt is organized in XML context blocks: `<name>CONTENT</name>`.\n"
            "Blocks produced by `self.context.set_dynamic()` carry an "
            '`expr="..."` attribute whose value is the Python expression '
            "re-evaluated each turn.\n"
            'Event history: system entries in `<sys tag="N">`; '
            'reference via `self.events["N"]`. Your own messages appear '
            "as plain assistant turns."
        )

    def format(self, blocks: list[ResolvedBlock]) -> list[RenderedMessage]:
        return _build_messages(
            blocks,
            wrap_system=_xml_system_block,
            wrap_message=_xml_message_content,
            cell_output_in_tool_result=self.cell_output_in_tool_result,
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
            "Blocks produced by `self.context.set_dynamic()` carry an inline "
            '`{"expr": "..."}` annotation whose value is the Python expression '
            "re-evaluated each turn."
        )

    def format(self, blocks: list[ResolvedBlock]) -> list[RenderedMessage]:
        return _build_messages(
            blocks,
            wrap_system=_markdown_system_block,
            wrap_message=_markdown_message_content,
            cell_output_in_tool_result=self.cell_output_in_tool_result,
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
                if msg.role in (Role.RUNTIME_EVENT, Role.METADATA):
                    continue
                out.append(
                    _with_reasoning(
                        {"role": msg.role.value, "content": msg.content or ""},
                        msg.reasoning,
                    )
                )
        return out
