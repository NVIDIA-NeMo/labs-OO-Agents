# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarization agents for NVIDIA OO Agents.

This module provides agent-based event summarization following the NVIDIA OO Agents pattern.
Summarizers are proper agents that subscribe to a parent's event manager and use
LLM-generated code to produce summaries.

Example:
    from nooa import Agent
    from nooa.agents import TokenBudgetSummarizer

    class MyAgent(Agent, llm=my_llm):
        async def chat(self, message: str) -> str:
            '''Process a chat message.'''
            ...

    # Create agent and install summarizer
    agent = MyAgent()
    from nooa.config.summarizer_config import TokenBudgetConfig
    TokenBudgetSummarizer.install(agent, config=TokenBudgetConfig(max_tokens=80_000))
"""

import asyncio
import contextvars
import json
import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Annotated, Any, cast

from nooa.agent import Agent
from nooa.agentdoc import hidden
from nooa.config.strategy_config import PredictConfig
from nooa.decorators import strategy
from nooa.metaclass import no_trace
from nooa.runtime._legacy_llm import legacy_incomplete
from nooa.strategies import PredictStrategy

logger = logging.getLogger(__name__)

_in_summary_fork = contextvars.ContextVar("in_summary_fork", default=False)
# Upper bound on the summary requests of one forced compaction (compact_now).
_MAX_COMPACTION_PASSES = 6


@hidden
def summary_fork_active() -> bool:
    """Whether this task is running best-effort compaction, not parent execution.

    Shared-client integrations can distinguish contained summary failures from
    terminal parent failures. Summary replies never execute parent tools.
    """
    return _in_summary_fork.get()


if TYPE_CHECKING:
    from nooa.config.summarizer_config import MethodSummarizerConfig, TokenBudgetConfig
    from nooa.events import AfterTurn, EventBase
    from nooa.llm import LLM
    from nooa.runtime.event_manager import EventManager


class SummarizationAgent(Agent):
    """Base class for summarization subagents.

    Summarizers subscribe to a parent agent's event manager and produce
    summaries when triggered. The actual summarization logic is LLM-generated.

    Subclasses define:
    - When to summarize (override _should_summarize)
    - What range to summarize (override _compute_range)

    The base class handles:
    - Event subscription to target_event_manager
    - Background task management
    - Applying summaries at safe boundaries (before_turn)
    - Clearing own events after each summarize() call (stateless)

    Configuration uses Annotated types for self-documentation:
        max_tokens: Annotated[int, "Description"] = 100_000
    """

    # Event manager whose events will be summarized. Wired automatically by the parent Agent.
    target_event_manager: Annotated["EventManager | None", hidden] = None

    # Parent agent. Used to read runtime-computed context stats for accurate
    # token counting. Hidden from the LLM.
    _target_agent: Annotated["Agent | None", hidden] = None

    # Config must be set by subclasses (TokenBudgetSummarizer, MethodSummarizer set self.config
    # in __init__). The base class provides this sentinel to prevent AttributeError if a
    # subclass forgets to set it or if the base is instantiated directly.
    config: Annotated[Any, hidden] = None

    # Background task state
    _pending_task: Annotated[asyncio.Task[Any] | None, hidden]
    _pending_range: Annotated[tuple[str, str] | None, hidden]
    _pending_summary: Annotated[str | None, hidden]
    _unsub_before: Annotated[Callable[[], None] | None, hidden]
    _unsub_after: Annotated[Callable[[], None] | None, hidden]
    _unsub_close: Annotated[Callable[[], None] | None, hidden] = None

    @classmethod
    def install(cls, agent: Agent, **kwargs: Any) -> "SummarizationAgent":
        """Install this summarizer on an agent.

        The summarizer is stored on the agent, so you don't need to keep
        a reference to it - its lifetime is tied to the agent's lifetime.

        Args:
            agent: Agent to attach to. The summarizer:
                   - Follows the parent's current LLM (unless explicitly overridden)
                   - Attaches to agent's event manager automatically
            **kwargs: Passed to constructor (use config= on subclasses)

        Returns:
            The installed summarizer (usually not needed)

        Example:
            from nooa.config.summarizer_config import TokenBudgetConfig
            agent = MyAgent(llm=my_llm)
            TokenBudgetSummarizer.install(agent, config=TokenBudgetConfig(max_tokens=80_000))
        """
        summarizer = cls(agent, **kwargs)

        # Store on agent to prevent GC - lifetime tied to agent
        if not hasattr(agent, "_summarizers"):
            agent._summarizers = []  # type: ignore[attr-defined]
        agent._summarizers.append(summarizer)  # type: ignore[attr-defined]

        return summarizer

    def __init__(self, agent: Agent, **kwargs: Any) -> None:
        """Initialize summarization agent attached to a parent agent.

        Prefer using the `install()` class method instead of direct construction.

        Args:
            agent: Parent agent to attach to. The summarizer:
                   - Follows the parent's current LLM (unless explicitly overridden)
                   - Attaches to agent's event manager automatically
            **kwargs: Passed through to Agent.__init__ (e.g. llm=)
        """
        # Default summaries follow later parent model switches as well.
        self._inherits_parent_llm = "llm" not in kwargs
        # A summarizer that follows its parent's LLM may be built before the
        # parent has one only if the parent may itself wait for one (an
        # interactive agent whose host sets it later). Otherwise, with no LLM
        # anywhere, it fails at construction like a plain Agent.
        self._llm_optional = self._inherits_parent_llm and agent._llm_optional
        if agent._llm is not None:
            kwargs.setdefault("llm", agent._llm)
        self.target_event_manager = agent.event_manager
        self._target_agent = agent
        self._summary_llm_override: contextvars.ContextVar[LLM | None] = contextvars.ContextVar(
            f"summary_llm_override_{id(self)}", default=None
        )

        # Extract annotated class attributes from kwargs (max_tokens, preserve_recent, etc.)
        # Skip descriptors (e.g. Agent's ``llm`` property): they are not summarizer
        # config fields and must pass through to ``Agent.__init__`` (which resolves
        # ``llm`` itself). Assigning to a read-only property would also raise.
        for name in list(kwargs.keys()):
            if hasattr(self.__class__, name) and not isinstance(
                getattr(type(self), name, None), property
            ):
                setattr(self, name, kwargs.pop(name))

        super().__init__(**kwargs)

        # Background task state
        self._pending_task: asyncio.Task[Any] | None = None
        self._pending_range: tuple[str, str] | None = None
        self._pending_summary: str | None = None

        # Unsubscribe functions for cleanup
        self._unsub_before: Callable[[], None] | None = None
        self._unsub_after: Callable[[], None] | None = None

        # Install event subscriptions
        self._install()

    @hidden
    @no_trace
    def set_llm(self, llm: "LLM") -> None:
        """Select a fixed summary LLM, opting out of parent model switches."""
        super().set_llm(llm)
        self._inherits_parent_llm = False

    @hidden
    @no_trace
    def _summary_llm(self) -> "LLM":
        """Resolve the LLM for standalone summaries and their input budget."""
        override = self._summary_llm_override.get()
        if override is not None:
            return override
        if self._inherits_parent_llm:
            assert self._target_agent is not None
            return self._target_agent.llm
        return self.llm

    @hidden
    @no_trace
    def _install(self) -> None:
        """Subscribe to target event manager.

        Called automatically if target_event_manager is set at creation,
        or by parent Agent after wiring target_event_manager.
        """
        if self.target_event_manager is None:
            raise ValueError("Cannot install: target_event_manager is None")

        self._unsub_before = self.target_event_manager.on("BeforeTurn", self._handle_before_turn)
        self._unsub_after = self.target_event_manager.on("AfterTurn", self._handle_after_turn)
        self._unsub_close = self.target_event_manager.on_close(self.aclose)

    @hidden
    @no_trace
    def _uninstall(self) -> None:
        """Unsubscribe from target event manager and cancel pending tasks."""
        if self._unsub_close:
            self._unsub_close()
            self._unsub_close = None
        if self._unsub_before:
            self._unsub_before()
            self._unsub_before = None
        if self._unsub_after:
            self._unsub_after()
            self._unsub_after = None
        if self._pending_task and not self._pending_task.done():
            self._pending_task.cancel()
            self._pending_task = None

    @hidden
    @no_trace
    async def aclose(self) -> None:
        """Stop subscriptions and await cancellation before the shared client closes."""
        task = self._pending_task
        self._uninstall()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        self._pending_task = None
        self._pending_range = None
        self._pending_summary = None

    # -------------------------------------------------------------------------
    # Event handlers
    # -------------------------------------------------------------------------

    @hidden
    @no_trace
    def _handle_before_turn(self, event: "EventBase") -> None:
        """Apply any pending summary before the next turn."""
        self._apply_pending_summary()

    @hidden
    @no_trace
    def _handle_after_turn(self, event: "EventBase") -> None:
        """Check whether to schedule a summarization.

        Never applies pending summaries — that's ``_handle_before_turn``'s
        job. Keeping the two phases separate means ``_should_summarize``
        always reads ``agent.context_stats`` from the most recent
        ``_build_messages()`` call, which reflects the actual event list
        the LLM just saw. Applying a collapse inside this same handler (as
        earlier versions did) left stats stale for the immediate
        ``_should_summarize`` call and produced the cascade pattern where
        a fresh summary was followed seconds later by another over a
        handful of newly-added events.

        Dedup guard skips while ANY pending state exists — running OR
        done-but-not-yet-applied. Without this, a task that finished mid
        -turn would be overwritten by a new schedule call, losing the
        waiting-to-apply summary.
        """
        from nooa.events import AfterTurn as _AfterTurn

        if self._pending_task is not None:
            return

        if not isinstance(event, _AfterTurn):
            return

        if self._should_summarize(event):
            range_result = self._compute_range(event)
            if range_result is not None:
                start_tag, end_tag = range_result
                self._schedule_summarization(start_tag, end_tag)

    # -------------------------------------------------------------------------
    # Override in subclasses
    # -------------------------------------------------------------------------

    @hidden
    @no_trace
    def _should_summarize(self, event: "AfterTurn") -> bool:
        """Decide if summarization is needed.

        Override in subclasses to implement policy logic.

        Args:
            event: The AfterTurn that triggered this check

        Returns:
            True if summarization should be scheduled
        """
        return False

    @hidden
    @no_trace
    def _compute_range(self, event: "AfterTurn") -> tuple[str, str] | None:
        """Compute the range of events to summarize.

        Override in subclasses to implement policy logic.

        Args:
            event: The AfterTurn that triggered this check

        Returns:
            (start_tag, end_tag) tuple, or None to skip summarization
        """
        return None

    # -------------------------------------------------------------------------
    # LLM-generated summarization
    # -------------------------------------------------------------------------

    # The source document is rendered explicitly by _render_range_to_markdown().
    # Do not use a method-level unbounded TruncationConfig here: that would also
    # re-render unrelated context events in this generation with unbounded event_format.
    @strategy(
        PredictStrategy(PredictConfig(max_param_chars=None)), llm=lambda self: self._summary_llm()
    )
    async def summarize(self, history_markdown: str, target_chars: int) -> str:
        """Summarize the `history_markdown` parameter into approximately {target_chars} characters.

        Structure your summary as:

        **Summary:**

        **Topics:** [2-4 bullet points]

        **Outcomes:** [Decisions, conclusions - preserve exact numbers/terms]

        **State:** [Current status, pending items]

        KEEP: Decisions, numbers, technical terms, conclusions
        COMPRESS: Discussions (themes only), Q&A (essence only)
        OMIT: Greetings, process details, resolved errors

        Target length: ~{target_chars} characters
        """
        # NOTE: Don't include {history_markdown} inline in the docstring - the
        # strategy already shows all parameters in the "Input parameters" section.
        # Including it here would duplicate the content and waste tokens.
        ...

    # -------------------------------------------------------------------------
    # Background task management
    # -------------------------------------------------------------------------

    @hidden
    @no_trace
    def _schedule_summarization(self, start_tag: str, end_tag: str) -> None:
        """Schedule async summarization as a background task."""
        if self.target_event_manager is None:
            return

        self._pending_range = (start_tag, end_tag)
        self._pending_task = asyncio.create_task(self._run_summarization(None, start_tag, end_tag))

    @hidden
    @no_trace
    async def _run_summarization(
        self, history_markdown: str | None, start_tag: str, end_tag: str
    ) -> None:
        """Render and summarize with one task-local resolved client."""
        summary_llm = self._summary_llm()
        override_token = self._summary_llm_override.set(summary_llm)
        try:
            if history_markdown is None:
                history_markdown = self._render_range_to_markdown(start_tag, end_tag)
            assert history_markdown is not None
            logger.debug(
                f"Scheduling summarization: {start_tag} -> {end_tag} "
                f"({len(history_markdown)} chars)"
            )
            summary = await self.summarize(history_markdown, self.config.target_chars)
            self._pending_summary = summary
            logger.debug(
                f"Summarization complete: {start_tag} -> {end_tag} (summary: {len(summary)} chars)"
            )
        except Exception as e:
            # Log error but don't crash - summarization is best-effort
            logger.warning(f"Summarization failed: {e}")
            self._pending_summary = None
        finally:
            self._summary_llm_override.reset(override_token)
            # Clear our own events to stay stateless
            self.event_manager.clear()

    @hidden
    @no_trace
    def _compaction_keep(self) -> int:
        """How many of the most recent events a forced compaction keeps as they are."""
        keep = getattr(getattr(self, "config", None), "preserve_recent", None)
        return keep if isinstance(keep, int) and keep >= 0 else 2

    @hidden
    @no_trace
    async def compact_now(self) -> bool:
        """Summarize the older history now and apply it at once; True if the history changed.

        The runtime calls this when the model refused a request as too long
        for its context window (forced compaction); it then rebuilds the
        request and sends it once more. Every event older than the most
        recent ones (``preserve_recent`` of the config, else 2) collapses
        into summaries. A summary still running is awaited and applied first.

        The older history is usually too long for one summary request too, so
        it is summarized in passes, oldest first: each pass takes the oldest
        events that fit the summary LLM's input budget (``_input_token_budget``,
        its context window less the reply reserve) and collapses them into one
        summary, which the next pass summarizes again with the following
        events. A pass that fails is tried once more with half as much. At most
        ``_MAX_COMPACTION_PASSES`` passes; a failure leaves the history as the
        passes before it left it. Returns False when nothing changed.
        """
        manager = self.target_event_manager
        if manager is None or _in_summary_fork.get():
            return False
        if self._pending_task is not None:
            await asyncio.gather(self._pending_task, return_exceptions=True)
            self._apply_pending_summary()
        budget = self._input_token_budget()
        count = self._input_token_counter()
        keep = self._compaction_keep()
        changed = False
        for _ in range(_MAX_COMPACTION_PASSES):
            pairs = list(manager.items())
            selected = pairs[:-keep] if keep else pairs
            # After a pass the summary is the oldest event: done once it is alone.
            if not selected or (changed and len(selected) < 2):
                break
            chunk, size = self._compaction_chunk(selected, budget, count, merge=changed)
            start, end = chunk[0][0], chunk[-1][0]
            try:
                text = self._render_range_to_markdown(start, end, model_visible_only=True)
            except Exception:
                logger.warning(
                    "Could not prepare the summary source; history is unchanged", exc_info=True
                )
                break
            summary = await self._forced_summary(text, start, end) if text else None
            if not summary:
                if len(chunk) <= (2 if changed else 1):
                    break  # nothing smaller left to try
                budget = max(1, size // 2)
                continue
            try:
                manager.collapse(start, end, summary)
            except Exception:
                logger.warning("Failed to apply the forced summary", exc_info=True)
                break
            changed = True
            if end == selected[-1][0]:
                break
        return changed

    @hidden
    @no_trace
    def _compaction_chunk(
        self,
        selected: list[tuple[str, "EventBase"]],
        budget: int | None,
        count: "Callable[[str], int]",
        *,
        merge: bool,
    ) -> tuple[list[tuple[str, "EventBase"]], int]:
        """The oldest events of ``selected`` that fit ``budget`` tokens, and their size.

        Sized like ``_render_range_to_markdown`` renders them. At least one
        event, or two when ``merge`` (the first is the previous pass's summary,
        which alone makes no progress). Without a budget, all of ``selected``.
        """
        rendered = self._rendered_events(selected, model_visible_only=True)
        sizes = {tag: count(text) + 4 for tag, text in rendered}
        minimum = 2 if merge else 1
        chunk: list[tuple[str, EventBase]] = []
        used = 0
        for tag, event in selected:
            cost = sizes.get(tag, 0)
            if budget is not None and len(chunk) >= minimum and used + cost > budget:
                break
            chunk.append((tag, event))
            used += cost
        return chunk, used

    @hidden
    @no_trace
    async def _forced_summary(self, text: str, start: str, end: str) -> str | None:
        """Summarize ``text`` (events ``start``..``end``) as a separate task; None on failure."""
        from nooa.context_blocks.scoped import _scoped_blocks_var
        from nooa.runtime.actor import _decorator_context_var

        # A separate task, not a nested continuation of the parent's prompt.
        token = _in_summary_fork.set(True)
        decorator_token = _decorator_context_var.set(None)
        scoped_token = _scoped_blocks_var.set(None)
        try:
            await self._run_summarization(text, start, end)
        finally:
            _scoped_blocks_var.reset(scoped_token)
            _decorator_context_var.reset(decorator_token)
            _in_summary_fork.reset(token)
        summary, self._pending_summary = self._pending_summary, None
        return summary if isinstance(summary, str) and summary.strip() else None

    @hidden
    @no_trace
    def _apply_pending_summary(self) -> None:
        """Apply a completed summary to the target event manager.

        Called only from ``_handle_before_turn``. Running exclusively at
        the turn boundary guarantees the next ``_build_messages()`` sees
        the collapsed event list, so the subsequent ``_should_summarize``
        check at AfterTurn reads fresh stats — no cascade from stale
        cached totals possible.
        """
        if self._pending_task is None:
            return

        if not self._pending_task.done():
            return

        # Get the result (summary is stored in _pending_summary by _run_summarization)
        if self._pending_summary is not None and self._pending_range is not None:
            start_tag, end_tag = self._pending_range
            try:
                assert self.target_event_manager is not None
                self.target_event_manager.collapse(start_tag, end_tag, self._pending_summary)
                logger.debug(f"Applied summary: {start_tag} -> {end_tag}")
            except Exception as e:
                logger.warning(f"Failed to apply summary: {e}")

        # Clear pending state
        self._pending_task = None
        self._pending_range = None
        self._pending_summary = None

    # -------------------------------------------------------------------------
    # Utility methods
    # -------------------------------------------------------------------------

    @hidden
    @no_trace
    def _get_events_in_range(self, start_tag: str, end_tag: str) -> list[tuple[str, "EventBase"]]:
        """Get events between start_tag and end_tag (inclusive).

        Internal ``@hidden`` helper for the agent's own Python methods to
        investigate raw events. Not part of the generated-code surface (the
        agent runs single-shot PredictStrategy, which executes no code).

        Args:
            start_tag: First event tag in the range
            end_tag: Last event tag in the range

        Returns:
            List of (tag, event) tuples
        """
        if self.target_event_manager is None:
            return []

        result = []
        # keys() returns tags in chronological (insertion) order
        tags = self.target_event_manager.keys()

        in_range = False
        for tag in tags:
            if tag == start_tag:
                in_range = True
            if in_range:
                event = self.target_event_manager[tag]
                result.append((tag, event))
            if tag == end_tag:
                break

        return result

    @hidden
    @no_trace
    def _rendered_events(
        self, events: "Sequence[tuple[str, EventBase]]", *, model_visible_only: bool = False
    ) -> list[tuple[str, str]]:
        """``(tag, markdown)`` of each event as the summary source shows it.

        ``model_visible_only`` skips records the model never sees (metadata,
        runtime and empty events).
        """
        if model_visible_only:
            from nooa.context_view import is_model_visible

            events = [(tag, event) for tag, event in events if is_model_visible(event)]
        if not events:
            return []

        from nooa.context_blocks import (
            BlockMetadata,
            ResolvedBlock,
            Role,
            format_message_content,
        )
        from nooa.context_blocks.utils import truncating_pformat

        event_format = None
        if self._target_agent is not None:
            target_truncation = getattr(self._target_agent, "_truncation", None)
            if target_truncation is not None:
                event_format = target_truncation.event_format
        format_kwargs = event_format.model_dump() if event_format is not None else {}

        rendered: list[tuple[str, str]] = []
        for tag, event in events:
            event_role = getattr(event, "_role", Role.USER)
            body = truncating_pformat(event, **format_kwargs)
            block = ResolvedBlock(
                key=f"event_{tag}",
                content=body,
                role=event_role,
                metadata=BlockMetadata(tag=str(tag)),
            )
            rendered.append((tag, format_message_content(block, "markdown")))
        return rendered

    @hidden
    @no_trace
    def _render_range_to_markdown(
        self, start_tag: str, end_tag: str, *, model_visible_only: bool = False
    ) -> str:
        """Render events in range to markdown for LLM consumption.

        Uses context-blocks MarkdownBlockFormatter for consistent rendering
        with proper truncation and pformat handling.

        Args:
            start_tag: First event tag in the range
            end_tag: Last event tag in the range
            model_visible_only: Skip records the model never sees (metadata,
                runtime and empty events).

        Returns:
            Markdown-formatted events section
        """
        if self.target_event_manager is None:
            return ""

        events = self._get_events_in_range(start_tag, end_tag)
        rendered = [
            text for _, text in self._rendered_events(events, model_visible_only=model_visible_only)
        ]
        if not rendered:
            return ""

        # Total-input cap. Per-event ``event_format`` bounds each event's fields,
        # but the SUM across a long range can still exceed the summarizer's own
        # model context window — the summarize() call then 400s ("prompt is too
        # long") and compaction can never make progress. Keep the NEWEST events
        # (most relevant to a resume summary) under a token budget and head-drop
        # the oldest with an explicit marker, so the single summarize() call
        # always fits. See _input_token_budget for the budget derivation.
        budget = self._input_token_budget()
        if budget is not None:
            count = self._input_token_counter()
            kept: list[str] = []
            used = 0
            dropped = 0
            sep = 4  # "\n\n" between parts, counted approximately
            # Walk newest -> oldest so the most recent survive the cap.
            for part in reversed(rendered):
                cost = count(part) + sep
                if used + cost > budget and kept:
                    dropped = len(rendered) - len(kept)
                    break
                kept.append(part)
                used += cost
            if dropped:
                kept.reverse()
                marker = (
                    f"[... {dropped} older event(s) omitted to fit the summarizer's "
                    f"input budget; summarize what remains ...]"
                )
                return "\n\n".join([marker, *kept])
            # No drop: kept is newest-first; restore chronological order.
            rendered = list(reversed(kept))

        return "\n\n".join(rendered)

    @hidden
    @no_trace
    def _input_token_counter(self) -> "Callable[[str], int]":
        """Token counter for sizing the summarizer's own input.

        Prefer the summarizer LLM's ``count_tokens``; fall back to the shared
        char-approximate counter so the cap still applies when no counter is set.
        """
        llm = self._summary_llm()
        counter = getattr(llm, "count_tokens", None)
        if callable(counter):
            return cast(Callable[[str], int], counter)
        from nooa.token_counter import char_approximate_token_counter

        return char_approximate_token_counter

    @hidden
    @no_trace
    def _input_token_budget(self) -> int | None:
        """Max tokens for the rendered summarization input (history_markdown).

        ~70% of the summarizer model's usable input window, leaving headroom for the
        summarize() method's own prompt scaffolding (docstring, instructions,
        target_chars) and the completion. ``None`` (no cap) when the model
        window can't be determined — never wipe the input on a misconfig; the
        API error path is still the backstop."""
        return context_budget(self._summary_llm(), percent=0.7, fallback=None)


# =============================================================================
# Helper Functions
# =============================================================================
def context_budget(
    llm: Any,
    percent: float = 0.8,
    fallback: int | None = 100_000,
    *,
    fallback_reserve: int = 0,
) -> int | None:
    """Calculate a percentage of the usable input window, after the reply reserve.

    Args:
        llm: The LLM; its window is ``capabilities.context_window`` (an object
             with a ``context_window`` attribute also works)
        percent: Fraction of context to use (0.0-1.0), default 0.8 (80%)
        fallback: Value returned when the window is unknown
        fallback_reserve: Planning reserve for the reply (the reply ceiling is
             fixed when the LLM is loaded and is not known here).

    Returns:
        Token budget as integer.

    Example:
        TokenBudgetSummarizer.install(
            agent, config=TokenBudgetConfig(max_tokens=context_budget(my_llm, 0.8))
        )
    """
    if percent <= 0:
        raise ValueError("percent must be > 0")

    from nooa.runtime.context_limits import llm_context_limits

    limit = llm_context_limits(llm, fallback_reserve=fallback_reserve).usable_input_tokens
    return max(1, int(limit * percent)) if limit is not None else fallback


# =============================================================================
# Example Summarizers (Good Defaults)
# =============================================================================
class TokenBudgetSummarizer(SummarizationAgent):
    """Compact stored history when provider input usage exceeds the budget.

    Every event older than the ``preserve_recent`` most recent ones, as stored
    before the over-budget request, collapses into one summary. The default views
    reuse the parent's request prefix; any other view gets a dedicated request
    built from the range's model-visible stored events, since a custom view may
    not have shown them. The agent waits for summary generation, then applies it
    at BeforeTurn if the range's event ids are unchanged.
    """

    _unsub_llm: Annotated[Callable[[], None] | None, hidden] = None
    _pending_source: Annotated[tuple[tuple[str, str], ...] | None, hidden] = None
    _failed_summaries: Annotated[int, hidden] = 0
    _automatic_context_budget: Annotated[bool, hidden] = False
    _automatic_context_budget_percent: Annotated[float, hidden] = 0.8

    @hidden
    @no_trace
    def _install(self) -> None:
        if self.target_event_manager is None:
            raise ValueError("Cannot install: target_event_manager is None")
        self._unsub_before = self.target_event_manager.on("BeforeTurn", self._handle_before_turn)
        self._unsub_llm = self.target_event_manager.intercept("llm_call", self._compact_after_call)
        self._unsub_close = self.target_event_manager.on_close(self.aclose)
        self.event_manager.intercept("llm_call", self._validate_summary_response)

    @hidden
    @no_trace
    async def _validate_summary_response(self, ctx: Any, nxt: Any) -> Any:
        from nooa.events import Task

        tasks = [event.id for event in self.event_manager.values() if isinstance(event, Task)]
        if not tasks:
            raise RuntimeError("Summary source task is no longer active")
        ctx = await nxt(ctx)
        active_ids = {event.id for event in self.event_manager.values()}
        if not all(task_id in active_ids for task_id in tasks):
            raise RuntimeError("Summary source task changed during dispatch")
        # A cut-off or refused reply raises OutputLimit or Refused.
        # TODO(remove-unifiedllm): an old client returns them as finish_reason length/error.
        if ctx.response is None or legacy_incomplete(ctx.response):
            raise RuntimeError("Summary response did not complete")
        return ctx

    @hidden
    @no_trace
    def _uninstall(self) -> None:
        if self._unsub_llm:
            self._unsub_llm()
            self._unsub_llm = None
        self._pending_source = None
        super()._uninstall()

    @hidden
    @no_trace
    def _select_source(
        self, pairs: Sequence[tuple[str, "EventBase"]]
    ) -> tuple[tuple[str, str], ...]:
        """Select every event older than the preserved recent ones."""
        keep = self.config.preserve_recent
        selected = pairs[:-keep] if keep else pairs
        return tuple((tag, event.id) for tag, event in selected)

    @hidden
    @no_trace
    async def _compact_after_call(self, ctx: Any, nxt: Any) -> Any:
        """Observe usage; compact stored state rather than the parent's projection."""
        from nooa.context_view import is_model_visible

        if _in_summary_fork.get() or self._pending_task is not None or self._unsub_llm is None:
            return await nxt(ctx)
        # Fix the candidate events before dispatch so responses and tool work from
        # this turn are excluded. Completed events are immutable; references suffice.
        pairs = (
            tuple(self.target_event_manager.items())
            if ctx.client is not None and self.target_event_manager is not None
            else ()
        )
        ctx = await nxt(ctx)
        if self._automatic_context_budget and ctx.client is not None:
            budget = context_budget(
                ctx.client,
                self._automatic_context_budget_percent,
                fallback_reserve=ctx.runtime.truncation_config.response_reserve_tokens,
            )
            self.config = self.config.model_copy(update={"max_tokens": budget})
        usage = ctx.response.usage if ctx.response is not None else None
        if (
            self._unsub_llm is None
            or self._pending_task is not None
            or not pairs
            or usage is None
            or usage.input_tokens <= self.config.max_tokens
            or ctx.client is None
        ):
            return ctx
        source = self._select_source(pairs)
        if not source:
            return ctx
        # Reuse the parent request only when it carries every event to summarize.
        reuse_prefix = all(
            event.id in ctx.event_ids
            for _, event in pairs[: len(source)]
            if is_model_visible(event)
        )
        start, end = source[0][0], source[-1][0]
        text = ""
        if not reuse_prefix:
            try:
                text = self._render_range_to_markdown(start, end, model_visible_only=True)
            except Exception:
                logger.warning(
                    "Could not prepare summary source; history is unchanged", exc_info=True
                )
                return ctx
            if not text:
                return ctx
        self._pending_source = source
        self._pending_range = (start, end)
        if reuse_prefix:
            self._pending_task = asyncio.create_task(self._run_cached_summary(ctx))
        else:
            self._pending_task = asyncio.create_task(self._run_state_summary(text, ctx.client))
        # Match harness compaction on main: pause this invocation, but apply the
        # completed summary only at the next BeforeTurn boundary.
        await self._pending_task
        return ctx

    @hidden
    @no_trace
    async def _run_cached_summary(self, ctx: Any) -> None:
        """Append a summary instruction to the completed default-view request."""
        from nooa.llm import Input, Text, ToolCall
        from nooa.runtime.middleware import LLMCallContext

        token = _in_summary_fork.set(True)
        try:
            assert self._pending_range is not None
            assert self.target_event_manager is not None
            start, end = self._pending_range
            instruction = Input(
                parts=(
                    f"Summarize only events {start} through {end} in approximately "
                    f"{self.config.target_chars} characters. Other events are context only. "
                    "Preserve decisions, exact values, constraints, outcomes and pending work. "
                    "Return the memory summary as text, not an answer to the original task. "
                    "Do not execute tools or code.",
                )
            )
            # Same turns and tools (the cached prefix), no output type.
            request = ctx.request.model_copy(
                update={"turns": (*ctx.request.turns, instruction), "output_type": None}
            )
            fork = ctx.model_copy(update={"request": request, "response": None})

            async def dispatch(call: Any) -> Any:
                from nooa.runtime.token_usage import acall_counting

                call.response = await acall_counting(call.client, call.request)
                return call

            result = cast(
                LLMCallContext,
                await self.target_event_manager.run_middleware("llm_call", fork, dispatch),
            )
            response = result.response
            # TODO(remove-unifiedllm): an old client's cut-off or refused reply.
            if response is None or legacy_incomplete(response):
                raise ValueError("Summary response did not complete")
            parts = response.output.parts
            text: Any = "".join(part.text for part in parts if isinstance(part, Text))
            calls = [part for part in parts if isinstance(part, ToolCall)]
            if calls:
                if len(calls) != 1 or calls[0].name != "return_result":
                    raise ValueError("Summary requested executable tools")
                text = json.loads(calls[0].arguments).get("result")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Summary must be nonempty text")
            self._pending_summary = text
            self._failed_summaries = 0
        except Exception:
            logger.warning("Cache-sharing summary failed; history is unchanged", exc_info=True)
            self._record_summary_failure()
        finally:
            _in_summary_fork.reset(token)

    @hidden
    @no_trace
    async def _run_state_summary(self, text: str, client: "LLM") -> None:
        from nooa.context_blocks.scoped import _scoped_blocks_var
        from nooa.runtime.actor import _decorator_context_var

        token = self._summary_llm_override.set(client)
        activity_token = _in_summary_fork.set(True)
        # This is a separate task, not a nested continuation of the parent prompt.
        decorator_token = _decorator_context_var.set(None)
        scoped_token = _scoped_blocks_var.set(None)
        try:
            summary = await self.summarize(text, self.config.target_chars)
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError("Summary must be nonempty text")
            self._pending_summary = summary
            self._failed_summaries = 0
        except Exception:
            logger.warning("Summary failed; history is unchanged", exc_info=True)
            self._record_summary_failure()
        finally:
            _scoped_blocks_var.reset(scoped_token)
            _decorator_context_var.reset(decorator_token)
            _in_summary_fork.reset(activity_token)
            self._summary_llm_override.reset(token)
            self.event_manager.clear()

    @hidden
    @no_trace
    def _record_summary_failure(self) -> None:
        self._pending_summary = None
        self._failed_summaries += 1
        if self._failed_summaries >= 2 and self._unsub_llm is not None:
            self._unsub_llm()
            self._unsub_llm = None
            logger.warning(
                "Token-budget summarization disabled after two consecutive failures; "
                "history is unchanged. Fix the cause before reinstalling."
            )

    @hidden
    @no_trace
    def _apply_pending_summary(self) -> None:
        if self._pending_task is not None and self._pending_task.done():
            if self._pending_source and self._pending_range:
                try:
                    pairs = self._get_events_in_range(*self._pending_range)
                    current = tuple((tag, event.id) for tag, event in pairs)
                except Exception:
                    current = ()
                if current != self._pending_source:
                    logger.warning("Discarding stale summary: source events changed")
                    self._pending_summary = None
            self._pending_source = None
        super()._apply_pending_summary()

    @classmethod
    def install(
        cls, agent: Agent, *, config: "TokenBudgetConfig | None" = None, **kwargs: Any
    ) -> SummarizationAgent:
        """Install state compaction using the parent's effective client."""
        if kwargs:
            raise TypeError(
                "TokenBudgetSummarizer.install() got unexpected keyword arguments: "
                f"{sorted(kwargs)}. Use config=TokenBudgetConfig(...); the client comes from the parent."
            )
        return super().install(agent, config=config)

    def __init__(self, agent: Agent, **kwargs: Any) -> None:
        from nooa.config.summarizer_config import TokenBudgetConfig as _TBC

        config = kwargs.pop("config", None)
        if "llm" in kwargs:
            raise TypeError("TokenBudgetSummarizer uses the parent's effective client; remove llm=")
        self.config = config or _TBC()
        super().__init__(agent, **kwargs)


class MethodSummarizer(SummarizationAgent):
    """Summarize after each method call completes.

    Trigger: event.is_final == True (method completed)
    Action: Summarize all events from that method's generation_id

    Summary input comes from stored history, independently of context views.

    Example:
        from nooa.config.summarizer_config import MethodSummarizerConfig
        agent = MyAgent(llm=my_llm)
        MethodSummarizer.install(agent, config=MethodSummarizerConfig(min_events=5))
    """

    @classmethod
    def install(
        cls, agent: Agent, *, config: "MethodSummarizerConfig | None" = None, **kwargs: Any
    ) -> SummarizationAgent:
        """Install with a MethodSummarizerConfig.

        Args:
            agent: Agent to attach to.
            config: MethodSummarizerConfig instance.
            **kwargs: Only 'llm' is allowed; all other flat kwargs raise TypeError.
        """
        unknown = set(kwargs) - {"llm"}
        if unknown:
            raise TypeError(
                f"MethodSummarizer.install() got unexpected keyword arguments: "
                f"{sorted(unknown)}. Use config=MethodSummarizerConfig(...) instead."
            )
        return super().install(agent, config=config, **kwargs)

    def __init__(self, agent: Agent, **kwargs: Any) -> None:
        from nooa.config.summarizer_config import MethodSummarizerConfig as _MSC

        config = kwargs.pop("config", None)
        self.config = config or _MSC()
        super().__init__(agent, **kwargs)

    @hidden
    @no_trace
    def _should_summarize(self, event: "AfterTurn") -> bool:
        """Trigger on method completion."""
        if not event.is_final:
            return False

        # Optionally exclude root calls
        if self.config.exclude_root and self._is_root_call(event):
            return False

        return True

    @hidden
    @no_trace
    def _compute_range(self, event: "AfterTurn") -> tuple[str, str] | None:
        """Summarize all events from this method invocation (including children).

        Uses call_id from the event field to find the range. Child method calls
        (nested call_ids) are included because they fall chronologically between
        the first and last event with the parent call_id.
        """
        if self.target_event_manager is None:
            return None

        call_id = event.call_id
        if call_id is None:
            return None

        # Find first and last tags with this call_id.
        # Events from child calls (different call_ids) are interleaved
        # chronologically, so the range naturally includes them.
        first_tag: str | None = None
        last_tag: str | None = None
        match_count = 0
        for tag in self.target_event_manager.keys():
            evt = self.target_event_manager[tag]
            if evt.call_id == call_id:
                if first_tag is None:
                    first_tag = tag
                last_tag = tag
                match_count += 1

        if match_count < self.config.min_events:
            return None

        return (first_tag, last_tag)  # type: ignore[return-value]

    @hidden
    @no_trace
    def _is_root_call(self, event: "AfterTurn") -> bool:
        """Check if this is a root (top-level) method call."""
        # Root calls typically don't have a parent generation context
        # This is a heuristic - could be refined based on actual context
        return event.turn_number == 1 and event.is_final
