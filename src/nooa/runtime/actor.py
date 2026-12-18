# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Actor runtime: serialized execution with signal queue."""

import ast
import asyncio
import contextvars
import copy
import dataclasses
import hashlib
import inspect
import io
import json
import logging
import math
import re as _re
import types
import warnings
from collections.abc import Awaitable, Callable, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from pydantic import BaseModel

from nooa.agentdoc.introspect import methods, variables
from nooa.config.effective import (
    _current_config_owner_var,
    _current_configs_var,
    _current_truncation_config_var,
    layer_configs,
)
from nooa.context_blocks import ContextAssemblyError, render_context
from nooa.context_blocks.events import ToolCallEvent
from nooa.context_blocks.scoped import _scoped_blocks_var
from nooa.snapshot import SharedTextStream, render_output

if TYPE_CHECKING:
    from nooa.config.truncation_config import CaptureConfig, TruncationConfig
    from nooa.context_blocks.models import ContextWindowStats
    from nooa.decisions import (
        DecisionRequest,
        DecisionResponse,
        UnifiedDecisionModel,
    )
    from nooa.runtime.restrictions import RestrictionsConfig
    from nooa.unifiedllm.limits import ContextLimits

# A module reference, not a name import: when nooa.errors is imported first, it loads
# this module (see below) before it defines SummarizationError, which is therefore
# looked up when an error is caught.
from nooa import errors as _errors

# A module reference, not a name import: nooa.errors.formatting loads nooa.config,
# which loads this module, so when nooa.errors is imported first the formatting
# module is still partially initialized here.
from nooa.errors import formatting as _error_formatting
from nooa.events import (
    DecisionCallEnd,
    DecisionCallStart,
    DecisionRecord,
    EventBase,
    ExecutionResult,
    ExecutionSignal,
    LLMCallEnd,
    LLMCallStart,
    Summary,
    SystemPrompt,
)
from nooa.llm_types import CacheBoundary, LLMResponse, LLMUsage
from nooa.runtime.cell_deadline import run_with_deadline
from nooa.runtime.context_vars import (
    _current_event_format_var,
    _generation_call_var,
    _in_exec_middleware,
    _in_generation_session,
    _parent_agent_var,
    capture_overflow,
)
from nooa.runtime.execution_namespace import RUNTIME_NAMES, ExecutionNamespace
from nooa.runtime.harness_metrics import (
    HarnessMetrics,
    get_harness_metrics,
    llm_metric_event_handler,
    restore_harness_metrics,
    start_harness_metrics,
)
from nooa.runtime.hooks import LLMCallObservation, call_after_hook, call_before_hook
from nooa.runtime.request_recovery import RequestRecovery, request_recoveries_for

logger = logging.getLogger(__name__)

_MISSING = object()


def _derive_prompt_cache_key(agent_id: str, strategy_tag: str) -> str:
    """Return a stable cache shard key within the OpenAI 64-character limit."""
    digest = hashlib.blake2s(
        f"{agent_id}-{strategy_tag}".encode(),
        digest_size=16,
    ).hexdigest()
    return f"nooa-{digest}"


@contextmanager
def _harness_metrics_lifecycle(should_trace: bool):
    """Start harness metrics + unifiedllm bridge, flush/restore on exit.

    Yields hm (a HarnessMetrics instance, or None if should_trace is False).
    """
    _hm, _prev_hm = start_harness_metrics() if should_trace else (None, None)
    _llm_cb_token = None
    if _hm is not None:
        try:
            from nooa.unifiedllm.unifiedllm import _llm_metrics_callback

            _llm_cb_token = _llm_metrics_callback.set(_make_llm_metrics_bridge(_hm))
        except ImportError:
            pass
    try:
        yield _hm
    finally:
        if _hm is not None:
            try:
                _hm.flush_to_span()
            finally:
                if _prev_hm is not None:
                    restore_harness_metrics(_prev_hm)
        if _llm_cb_token is not None:
            try:
                from nooa.unifiedllm.unifiedllm import _llm_metrics_callback

                _llm_metrics_callback.reset(_llm_cb_token)
            except ImportError:
                pass


def _make_llm_metrics_bridge(hm: "HarnessMetrics") -> Callable[[str, Any], None]:
    """Create a callback that bridges unifiedllm metric events to HarnessMetrics."""
    from nooa.runtime.token_usage import accumulate_tokens

    def _handle_token_usage(usage: Any) -> None:
        normalized = LLMUsage.from_provider(usage)
        if normalized is not None:
            accumulate_tokens(
                input_tokens=normalized.input_tokens,
                output_tokens=normalized.output_tokens,
            )

    _dispatch: dict[str, Callable[[Any], None]] = {
        "think_tag_extracted": lambda _: hm.record_think_tag_extracted(),
        "malformed_think_tag_fixed": lambda _: hm.record_malformed_think_tag(),
        "json_fence_removed": lambda _: hm.record_json_fence_removed(),
        "json_control_chars_removed": lambda _: hm.record_json_control_chars_removed(),
        "json_escape_fixed": lambda _: hm.record_json_escape_fixed(),
        "json_nested_extraction": lambda _: hm.record_json_nested_extraction(),
        "json_double_decoded": lambda _: hm.record_json_double_decoded(),
        "reasoning_as_structured_output": lambda _: hm.record_reasoning_as_structured_output(),
        "token_usage": _handle_token_usage,
        "llm_queue": lambda detail: hm.record_llm_queue(detail),
    }

    def bridge(event: str, detail: Any = None) -> None:
        handler = _dispatch.get(event)
        if handler:
            handler(detail)
            return
        registered = llm_metric_event_handler(event)  # a package's event (e.g. media)
        if registered is not None:
            registered(hm, detail)
        else:
            logger.debug("[HARNESS_METRICS] Unknown LLM metric event: %s", event)

    return bridge


# Suppress SyntaxWarning for invalid escape sequences (e.g. '\s' instead of r'\s')
# in LLM-generated code.  The string value is identical either way, so the warning
# is pure noise — and showing it to the LLM just wastes a turn trying to "fix" it.
# Other warnings (RuntimeWarning, DeprecationWarning, …) are unaffected.
warnings.filterwarnings(
    "ignore",
    message=r"invalid escape sequence",
    category=SyntaxWarning,
)


def _dynamic_context_trace_snapshot(items: tuple[Any, ...], messages: list[Any]) -> str:
    """Capture rendered trailing context blocks without adding trace-only markup."""
    if not items or not messages:
        return ""

    from nooa.context_blocks.models import BlockPart
    from nooa.context_blocks.roles import Role
    from nooa.context_view import Block

    if not isinstance(items[-1], Block) or items[-1].role != Role.USER:
        return ""
    message = messages[-1]
    if message.role != Role.USER or not message.parts:
        return ""
    blocks = [part.content for part in message.parts if isinstance(part, BlockPart)]
    return (message.content or "") if blocks else ""


def _record_system_prompt(event_manager: Any, messages: list[Any], generation_id: str) -> None:
    """Record the rendered system prompt for observability consumers (e.g. ATIF).

    Emits a :class:`SystemPrompt` event carrying ``messages[0].content``.
    ``record=False`` keeps the snapshot out of the LLM-visible event timeline.
    """
    if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
        content = messages[0].get("content", "")
        if not isinstance(content, str):
            content = str(content)
        event_manager.add(
            SystemPrompt(content=content, generation_id=generation_id),
            record=False,
        )


# ---------------------------------------------------------------------------
# Shared collapse/archival helpers (L4 boundary + error-driven archival)
# ---------------------------------------------------------------------------

# When the LLM API returns a context-window error, archive events until utilization
# drops to this fraction of the token budget cap. Lower = more headroom before re-triggering.
_ARCHIVE_TARGET_UTILIZATION = 0.60

# Cold-start chars→tokens ratio (~4 chars per token) used before any provider
# response has calibrated _tokens_per_char from real usage.
_DEFAULT_TOKENS_PER_CHAR = 0.25


def _payload_chars(value: Any) -> int:
    """Characters of the text in one serialized request value (messages, parts, tool calls).

    Counts string values (dict keys and wire syntax are not counted: the calibrated
    ratio absorbs that constant overhead). Inline ``data:`` URLs and bytes (images,
    files) count 0: providers bill them by size class, not by characters.
    """
    if isinstance(value, str):
        return 0 if value.startswith("data:") else len(value)
    if value is None or isinstance(value, (bool, bytes, bytearray, CacheBoundary)):
        return 0
    if isinstance(value, Mapping):
        return sum(_payload_chars(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_payload_chars(item) for item in value)
    if isinstance(value, BaseModel):
        return _payload_chars(value.model_dump(mode="json"))
    return len(str(value))


def _tool_schema_chars(tool: Any) -> int:
    """Characters of one tool's schema as sent: name, description and JSON parameter schema."""
    try:
        if isinstance(tool, Mapping):
            return len(json.dumps(tool, default=str))
        get_schema = getattr(tool, "get_parameter_schema", None)
        if get_schema is not None:
            return (
                len(getattr(tool, "name", "") or "")
                + len(getattr(tool, "description", "") or "")
                + len(json.dumps(get_schema(), default=str))
            )
    except Exception:  # noqa: BLE001 - sizing must never fail a request
        pass
    return len(str(tool))


def _request_chars(messages: Any, tools: Any) -> int:
    """Characters of a request as sent: message text (tool-call arguments and results included)
    plus tool schemas. The pre-dispatch guard's size basis (see ``_guard_context_window``)."""
    return _payload_chars(messages) + sum(_tool_schema_chars(tool) for tool in tools or ())


def _tool_call_chars(event: Any) -> int:
    """Characters of a ToolCallEvent's call and result, which its rendered block leaves out."""
    try:
        arguments = json.dumps(event.arguments, default=str)
    except Exception:  # noqa: BLE001
        arguments = str(event.arguments)
    result = event.result.content if event.result is not None else ""
    return len(event.name) + len(arguments) + len(result or "")


def _replay_safe_cut(event_manager: Any, active_tags: list[str], n: int, limit: int) -> int:
    """Return a cut near ``n`` (archive ``active_tags[:cut]``) that splits no replay unit.

    A replay unit is a tool-call ``LLMResponse`` plus the ``ToolCallEvent``s whose
    ``llm_response_id`` names it. Units can interleave (a nested generation on the
    same history adds its own turns while the parent's call runs), so overlapping
    unit spans are merged first. The cut moves forward past the merged span it
    splits, or back to that span's start when moving forward would pass ``limit``.

    A unit still being executed is never archived: the newest tool-call response
    of a generation below the current one on the generation stack (that
    generation is suspended in one of its calls and appends more executions
    later). ``limit`` drops to that unit's start.
    """
    ancestors = set(_get_generation_id_stack()[:-1])
    spans: dict[str, list[int]] = {}
    open_units: dict[str, str] = {}  # suspended generation id -> its newest tool-call response
    for index, tag in enumerate(active_tags):
        event = event_manager[tag]
        if isinstance(event, LLMResponse) and event.replay_tool_calls:
            unit = event.id
            if event.generation_id and event.generation_id in ancestors:
                open_units[event.generation_id] = unit
        elif isinstance(event, ToolCallEvent) and event.llm_response_id is not None:
            unit = event.llm_response_id
        else:
            continue
        span = spans.setdefault(unit, [index, index])
        span[0] = min(span[0], index)
        span[1] = max(span[1], index)
    for unit in open_units.values():
        limit = min(limit, spans[unit][0])

    cut = max(0, min(n, limit))
    for start, end in _merge_spans(spans.values()):
        if start < cut <= end:
            return end + 1 if end + 1 <= limit else start
    return cut


def _merge_spans(spans: Any) -> list[tuple[int, int]]:
    """Return the inclusive ``[start, end]`` index spans merged into disjoint sorted intervals."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _collapse_oldest(
    event_manager: Any,
    active_tags: list[str],
    target: int,
    summary_text: str,
    *,
    log_prefix: str = "collapse",
    reason: str | None = None,
    limit: int | None = None,
) -> int:
    """Collapse the *target* oldest active events in one shot.

    Collapses a single contiguous range from the start of active_tags,
    producing one summary event instead of many tiny fragments.

    The range never ends inside a replay unit (a tool-call ``LLMResponse`` and
    the ``ToolCallEvent``s linked to it; see ``_replay_safe_cut``): it grows to
    the unit's end, or, when that would pass ``limit`` (most events the caller
    allows, default all), shrinks to before the unit. Otherwise ``replayable()``
    would drop the kept half and the model would lose an executed action. A
    turn still executing in a suspended outer generation is never archived.

    Returns the number of events actually archived. A range that is a single
    existing ``Summary`` archives nothing (``EventManager.collapse`` would only
    rewrite that summary's text), so it is left alone and 0 is returned.
    """
    if target <= 0:
        return 0
    limit = len(active_tags) if limit is None else min(limit, len(active_tags))
    n = _replay_safe_cut(event_manager, active_tags, min(target, limit), limit)
    if n <= 0:
        return 0
    if n == 1 and isinstance(event_manager[active_tags[0]], Summary):
        return 0
    try:
        if reason is None:
            event_manager.collapse(active_tags[0], active_tags[n - 1], summary_text=summary_text)
        else:
            event_manager.collapse(
                active_tags[0], active_tags[n - 1], summary_text=summary_text, reason=reason
            )
        return n
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "%s failed for %s..%s: %s", log_prefix, active_tags[0], active_tags[n - 1], exc
        )
        return 0


# ---------------------------------------------------------------------------
# ContextWindowExceededError recovery helpers
# ---------------------------------------------------------------------------

_MIN_RECOVERY_OUTPUT_TOKENS = 1024

# Pre-dispatch guard: archive-and-rebuild passes before sending a request that
# is estimated not to fit (input + reply reserve + margin > window). Bounded;
# if it still does not fit, the request is sent and error-driven recovery runs.
_CONTEXT_GUARD_MAX_PASSES = 3


def _context_window_margin(ctx_window: int) -> int:
    """Safety margin under the context window: 2% of it, at least 256 tokens."""
    return max(int(ctx_window * 0.02), 256)


_PROMPT_TOKENS_RE = _re.compile(
    r"(?:prompt|request)[^0-9]*"
    # "contains/has N tokens" (OpenAI/NVIDIA) OR
    # "is too long: N tokens" (Anthropic / Azure-Anthropic gateway)
    r"(?:contains?|has|is\s+too\s+long\s*:?)\s+(?:at\s+least\s+)?(\d[\d,]*)\s*(?:input\s+)?tokens",
    _re.IGNORECASE,
)

_CONTEXT_WINDOW_TOKENS_RE = _re.compile(
    r"maximum\s+context\s+length\s+is\s+(\d[\d,]*)\s+tokens"
    r"|context\s+window\s+of\s+(?:this\s+model\s+is\s+)?(\d[\d,]*)\s+tokens"
    r"|(\d[\d,]*)\s+tokens\s*>\s*(\d[\d,]*)\s+maximum",
    _re.IGNORECASE,
)


def _is_context_window_error(exc: BaseException) -> bool:
    """Recognize context-window errors using typed and provider-normalized signals."""
    try:
        from litellm.exceptions import ContextWindowExceededError
    except Exception:  # pragma: no cover - litellm is optional at import time
        ContextWindowExceededError = None  # type: ignore[assignment]

    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if ContextWindowExceededError is not None and isinstance(cur, ContextWindowExceededError):
            return True

        name = type(cur).__name__.lower()
        msg = str(cur).lower()
        if (
            "contextwindowexceeded" in name
            or "context length" in msg
            or "context_length_exceeded" in msg
            or "context window" in msg
            # Anthropic / Azure-Anthropic gateway phrasing, surfaced as a
            # BadRequestError rather than a typed ContextWindowExceededError:
            #   "prompt is too long: 1017198 tokens > 1000000 maximum"
            or "prompt is too long" in msg
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _parse_prompt_tokens(exc: BaseException) -> int | None:
    """Extract prompt token count from a ContextWindowExceededError chain."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        m = _PROMPT_TOKENS_RE.search(str(cur))
        if m:
            return int(m.group(1).replace(",", ""))
        cur = cur.__cause__ or cur.__context__
    return None


def _parse_context_window_tokens(exc: BaseException) -> int | None:
    """Extract model context-window size from a ContextWindowExceededError chain."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        m = _CONTEXT_WINDOW_TOKENS_RE.search(str(cur))
        if m:
            # Alternatives capture either the window directly or "input > maximum".
            for group in reversed(m.groups()):
                if group:
                    return int(group.replace(",", ""))
        cur = cur.__cause__ or cur.__context__
    return None


def _context_window_for_error(
    llm_client: Any, exc: BaseException, params: dict[str, Any] | None = None
) -> int | None:
    """Return the provider-reported context window, falling back to the client."""
    reported = _parse_context_window_tokens(exc)
    if reported:
        return reported
    if params is not None:
        from nooa.unifiedllm.limits import context_limits_for

        return context_limits_for(llm_client, params).context_window
    return getattr(llm_client, "context_window", None)


def _compute_reduced_max_tokens(
    exc: BaseException,
    ctx_window: int | None,
    original_max_tokens: int | None,
) -> int | None:
    """Compute reduced max_tokens for context window recovery.

    Returns the reduced value, or None if recovery is not possible.
    """
    prompt_tok = _parse_prompt_tokens(exc)
    if ctx_window and prompt_tok:
        margin = _context_window_margin(ctx_window)
        reduced = ctx_window - prompt_tok - margin
    elif ctx_window and original_max_tokens:
        reduced = original_max_tokens // 2
    else:
        return None
    if original_max_tokens:
        reduced = min(reduced, original_max_tokens)
    if reduced < _MIN_RECOVERY_OUTPUT_TOKENS:
        return None
    return reduced


def _strip_blocked_modules(
    exec_globals: dict[str, Any],
    blocked_modules: frozenset[str],
) -> dict[str, Any]:
    """Remove blocked modules and their members from exec_globals."""
    from nooa.runtime.restrictions import is_from_blocked_module

    if not blocked_modules:
        return exec_globals
    filtered = {
        name: obj
        for name, obj in exec_globals.items()
        if not is_from_blocked_module(obj, blocked_modules)
    }
    removed_count = len(exec_globals) - len(filtered)
    if removed_count > 0:
        hm = get_harness_metrics()
        removed = set(exec_globals) - set(filtered)
        for name in removed:
            hm.blocked_module_removed(name)
    return filtered


# Context variables for current generation context (per-task, not per-runtime)
# This allows parallel nested calls via asyncio.gather to work correctly
_current_call_var: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "current_call", default=None
)
_current_method_var: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "current_method", default=None
)
_current_llm_var: contextvars.ContextVar[Any] = contextvars.ContextVar("current_llm", default=None)
_current_decision_model_var: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "current_decision_model", default=None
)
_current_llm_model_name_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_llm_model_name", default=None
)
_current_llm_selection_source_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_llm_selection_source", default=None
)

# Context variable for the resolved truncation config for the current generation call.
# Set by _execute_with_generation() so that method-level @strategy(truncation=...)
# overrides are visible to nooa.config.effective(TruncationConfig) (and so to
# runtime.truncation_config) throughout strategy execution. Defined in
# nooa.config.effective, the one place that encodes the override rule
# (imported above as _current_truncation_config_var).

# Context variable for current strategy being executed
_current_strategy_var: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "current_strategy", default=None
)

# Complete context view selected for the current generation call.
_current_context_view_var: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "current_context_view", default=None
)

# Context variable for inherited decorator context.
# Set by _execute_with_generation() so that @strategy(context={...})
# blocks propagate to nested method calls on the same agent.
# Read by _prepare_context() and captured on CurrentCall for the selected view.
_decorator_context_var: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "decorator_context", default=None
)

# Task-local stdout/stderr buffers for async-safe capture
# Contextvars are per-task, so parallel async executions get isolated buffers
_stdout_buffer_var: contextvars.ContextVar[io.StringIO | SharedTextStream | Any | None] = (
    contextvars.ContextVar("stdout_buffer", default=None)
)
_stderr_buffer_var: contextvars.ContextVar[io.StringIO | SharedTextStream | Any | None] = (
    contextvars.ContextVar("stderr_buffer", default=None)
)

# Re-export image buffer ContextVar so it's set alongside stdout/stderr
# Agent call stack - defined in context_vars.py to avoid circular imports.
from nooa.runtime.context_vars import _get_agent_call_stack  # noqa: E402

# Task-local stack for generation ID tracking.
# Uses immutable tuples for parallel task isolation (same pattern as agent call stack).
_generation_id_stack_var: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "generation_id_stack", default=()
)


def _get_generation_id_stack() -> tuple[str, ...]:
    """Get the generation ID stack for the current async context.

    Returns an immutable tuple - use _push_generation_id() and _pop_generation_id()
    for stack operations.
    """
    return _generation_id_stack_var.get()


def _push_generation_id(generation_id: str) -> None:
    """Push a generation_id to the stack.

    Creates a new immutable tuple with the added value. This ensures parallel
    tasks (via asyncio.gather) each have their own isolated stack - pushing
    in one task doesn't affect sibling tasks.
    """
    current = _generation_id_stack_var.get()
    _generation_id_stack_var.set((*current, generation_id))


def _pop_generation_id() -> str | None:
    """Pop from the generation ID stack.

    Creates a new immutable tuple without the last element.
    Returns the popped value or None if stack is empty.
    """
    current = _generation_id_stack_var.get()
    if not current:
        return None
    popped = current[-1]
    _generation_id_stack_var.set(current[:-1])
    return popped


def _make_capture_stream(limit: int, config: "TruncationConfig") -> SharedTextStream:
    """A cell's stdout or stderr capture: ``limit`` chars kept (head and tail), several writers.

    ``config``: the agent's resolved ``TruncationConfig``. The tail is
    ``config.capture.tail`` chars (``None``: half). The whole stream also
    goes to an overflow file only when ``config.overflow_files`` (the off
    switch) and ``config.capture.file_backed`` are both on: in the folder
    the session set in ``capture_overflow``, else ``OverflowDir.default()``
    (none, memory only, when that cannot be created). With
    ``overflow_files`` off it never touches ``nooa.overflow``.
    Read it with ``_render_capture``.
    """
    capture = config.capture
    tail = capture.tail if capture.tail is not None else limit // 2
    folder = None
    if config.overflow_files and capture.file_backed:
        from nooa.overflow import OverflowDir

        folder = capture_overflow.get()
        if folder is None:
            folder = OverflowDir.default()
    return SharedTextStream(unit="chars", head=limit - tail, tail=tail, overflow=folder)


def _render_capture(stream: Any, capture: "CaptureConfig") -> str:
    """A capture stream (or a lease of one) in ``render_output``'s notation, with the config's note."""
    return render_output(stream.snapshot(), note=capture.unrecoverable_hint)


@dataclasses.dataclass(frozen=True)
class _BuiltRequest:
    """One request as the view built it: the messages and what they were built from."""

    messages: list[dict[str, Any] | LLMResponse | CacheBoundary]
    # Ids of the events the view placed in this request.
    event_ids: frozenset[str]
    # The trailing context, as recorded on the response for tracing.
    dynamic_context: str
    stats: "ContextWindowStats"
    # The pre-dispatch guard's size basis (``_request_chars``): characters of the
    # messages as sent (tool-call arguments and results included) plus tool schemas.
    request_chars: int = 0
    # The events' share of ``request_chars``: rendered event text plus each
    # ToolCallEvent's call and result (its rendered block is empty).
    events_chars: int = 0


class _TopLevelReturnFinder(ast.NodeVisitor):
    """Find return statements at the top level, not inside nested functions/classes.

    This avoids false positives where a return inside a nested function definition
    would incorrectly prevent implicit return transformation at the top level.
    """

    def __init__(self) -> None:
        self.found = False

    def visit_Return(self, node: ast.Return) -> None:
        self.found = True

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        # Do not recurse into nested function definitions
        pass

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        # Do not recurse into nested async function definitions
        pass

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        # Do not recurse into class definitions
        pass


def _has_top_level_return(tree: ast.Module) -> bool:
    """Check if the AST has any explicit return statements at the top level.

    Does not recurse into nested function/class definitions, only checks
    top-level statements and their non-function/class children.

    Args:
        tree: Parsed AST module

    Returns:
        True if there's an explicit return at the top level
    """
    finder = _TopLevelReturnFinder()
    for node in tree.body:
        finder.visit(node)
        if finder.found:
            return True
    return False


class ActorRuntime:
    """
    Actor runtime for serialized execution.

    Features:
    - One generation session at a time per agent (serialized)
    - Task introspection

    Usage:
        agent = MyAgent(llm=client)
        # Runtime is automatically created as agent.runtime
    """

    def __init__(self, agent: Any):
        """
        Initialize actor runtime for an agent.

        Args:
            agent: Agent instance to manage

        For callbacks on LLM output, use:
            agent.event_manager.on("Message", handler)
            agent.event_manager.on("LLMResponse", handler)
        """
        # Agent instance
        self.agent: Any = agent
        # Recoveries from a refused request that packages registered (e.g. media's image limit).
        self._request_recoveries: list[RequestRecovery] = request_recoveries_for(self)

        # Lock for generation serialization (only one LLM generation session at a time)
        self._generation_lock = asyncio.Lock()
        self._generation_lock_loop: asyncio.AbstractEventLoop | None = None

        # NOTE: Current generation context uses context variables (not instance attributes)
        # to support parallel nested calls via asyncio.gather.
        # See: _current_call_var, _current_method_var

        # NOTE: Agent call stack and generation ID stack are now tracked via context
        # variables (_get_agent_call_stack(), _get_generation_id_stack()) to prevent
        # context leakage during parallel async execution.

        # render_context for prompt generation (dead simple: takes pre-resolved blocks)

        # Most recent context window utilization stats (updated each _build_messages call).
        # NOTE: This is an instance attribute, not a ContextVar. Under concurrent
        # asyncio.gather on the same agent, the last write wins. For per-task
        # isolation, read stats from the on_messages_built hook's context_stats kwarg.
        self._last_context_stats: ContextWindowStats | None = None
        self._last_prompt_tokens_actual: int | None = None
        # Ids of the events the view placed in the last built request, for
        # recoveries that inspect it (generate() uses its own _BuiltRequest).
        self._last_context_event_ids: frozenset[str] = frozenset()
        self._event_format_cache: dict[tuple[tuple[str, Any], ...], Any] = {}
        self._event_format_cache_max_entries = 32
        # Chars→tokens ratio, calibrated from the last provider response
        # (prompt_tokens / total_chars). Every token estimate in the system is
        # chars × this ratio, anchored to the real provider count. Defaults to
        # the ~4-chars-per-token heuristic before the first response.
        self._tokens_per_char: float = _DEFAULT_TOKENS_PER_CHAR
        # Chars→tokens ratio on the pre-dispatch guard's basis: provider
        # input_tokens / ``_request_chars`` of the request that produced them.
        # Unlike ``_tokens_per_char`` its char count includes tool-call content and
        # tool schemas, so a tool-heavy history does not inflate it.
        self._request_tokens_per_char: float = _DEFAULT_TOKENS_PER_CHAR
        # The last built request, for sizing a context-error archive on the same basis.
        self._last_built_request: _BuiltRequest | None = None
        # Compact decision provenance keyed by generation_id, added to the
        # generation span when that generation ends.
        self._decision_trace_attributes: dict[str, dict[str, Any]] = {}

    def _select_context_view(
        self, method: Any, call_context_view: Any = _MISSING, *, strategy: Any = None
    ) -> Any:
        """Resolve call, method, and resolved-strategy default view precedence."""
        from nooa.strategies import get_default_strategy

        base_method = getattr(method, "__func__", method)
        method_context_view = getattr(base_method, "_strategy_context_view", None)
        if call_context_view is not _MISSING:
            if call_context_view is None:
                raise TypeError("context_view must implement ContextView, not None")
            return call_context_view
        if method_context_view is not None:
            return method_context_view
        strategy = (
            strategy or getattr(base_method, "_plan_strategy", None) or get_default_strategy()
        )
        return strategy.default_context_view

    def _event_format_for_event(self, event: Any) -> Any:
        """Return the FormatConfig to use when serializing an event.

        Events produced during a generation method carry a persisted
        ``metadata["truncation_event_format"]`` written by ``EventManager.add()``
        from the active ``_current_event_format_var``. Reading that metadata here
        keeps historical events stable across session resume. Events without
        persisted format metadata fall back to the agent-level event format.
        """
        metadata = getattr(event, "metadata", {})
        event_format = metadata.get("truncation_event_format")
        if event_format is None:
            return self.agent._truncation.event_format
        if not isinstance(event_format, dict):
            from nooa.config.truncation_config import FormatConfig

            return FormatConfig.model_validate(event_format)
        cache_key = tuple(sorted(event_format.items()))
        cached = self._event_format_cache.get(cache_key)
        if cached is not None:
            return cached
        from nooa.config.truncation_config import FormatConfig

        resolved = FormatConfig.model_validate(event_format)
        if len(self._event_format_cache) >= self._event_format_cache_max_entries:
            self._event_format_cache.pop(next(iter(self._event_format_cache)))
        self._event_format_cache[cache_key] = resolved
        return resolved

    def _ensure_generation_lock_on_current_loop(self) -> None:
        """Recreate _generation_lock if the event loop changed (gl-212).

        asyncio.Lock binds to the first loop that contends it. In an
        interactive host, the agent loop can be recreated after a crash or cancel, leaving
        the lock bound to the dead loop. Recreating it avoids RuntimeError.
        """
        loop = asyncio.get_running_loop()
        if self._generation_lock_loop is None:
            self._generation_lock_loop = loop
        elif self._generation_lock_loop is not loop:
            self._generation_lock = asyncio.Lock()
            self._generation_lock_loop = loop

    def _archive_on_context_error(
        self,
        ctx_window: int | None,
        exc: BaseException | None = None,
    ) -> None:
        """Archive oldest events after a ContextWindowExceededError from the API.

        Only called when the LLM actually rejects the request as too large.
        Uses the last context stats to estimate how many events to shed.
        """
        stats = self._last_context_stats
        if not stats or not ctx_window:
            return
        active_tags = list(self.event_manager.keys())
        n_active = len(active_tags)
        if n_active == 0:
            return
        # Shed against the REAL current prompt size vs a REAL 70% budget of the
        # USABLE window (model window minus the output-token reserve — the
        # provider rejected prompt + completion budget, so headroom must
        # account for the completion too).
        # After successful calls, stats.total_tokens is provider usage. On a
        # COLD-START context error (the first call IS the overflow, so no prior
        # response has reported usage), stats.total_tokens is None — prefer the
        # authoritative token count the error itself reports; if the error text
        # omits a parseable count, fall back to a chars × ratio estimate.
        reserve = stats.reserved_output_tokens or 0
        usable_window = max(1, ctx_window - reserve)
        cap = int(usable_window * 0.70)
        target_tok = int(cap * _ARCHIVE_TARGET_UTILIZATION)
        # Char-based estimates used only when no provider token count exists.
        # The request these stats came from (normally the one just rejected) gives
        # them on the guard's basis, which counts tool-call content; otherwise use
        # the rendered-block chars × ``_tokens_per_char``.
        built = self._last_built_request
        if built is not None and built.stats is stats and built.request_chars > 0:
            ratio = self._request_tokens_per_char
            events_tok = round(built.events_chars * ratio)
            estimated_total = round(built.request_chars * ratio)
        else:
            events_tok = stats.events_tokens
            if events_tok is None:
                events_tok = round(stats.events_chars * self._tokens_per_char)
            estimated_total = round(
                (stats.context_blocks_chars + stats.events_chars) * self._tokens_per_char
            )
        total_tok = stats.total_tokens
        if total_tok is None:
            total_tok = estimated_total
        if exc is not None:
            reported = _parse_prompt_tokens(exc)
            if reported and reported > total_tok:
                total_tok = reported
            elif reported is None and total_tok <= target_tok:
                # The provider rejected the request, so the prompt exceeded the
                # true window even if our estimate is still under target and the
                # error text omits a parseable token count. Shed at least one
                # average event instead of no-op'ing and retrying the same prompt.
                avg_event_guess = math.ceil(max(1, events_tok) / max(1, n_active))
                total_tok = target_tok + max(1, avg_event_guess)
        self._archive_oldest_to_target(
            ctx_window,
            total_tok,
            events_tok=events_tok,
            reserved_output_tokens=reserve,
            reason="context_error",
            summary_prefix=f"context-window API error: total_tokens={total_tok:,}",
            log_prefix="context-error-archival",
        )

    def _archive_oldest_to_target(
        self,
        ctx_window: int,
        total_tok: int,
        *,
        events_tok: int,
        reserved_output_tokens: int,
        reason: str,
        summary_prefix: str,
        log_prefix: str,
        fit_tok: int | None = None,
        keep_newest: int = 0,
    ) -> int:
        """Archive the oldest active events until ``total_tok`` would reach the archive target.

        The target is ``_ARCHIVE_TARGET_UTILIZATION`` of 70% of the usable window
        (``ctx_window`` minus ``reserved_output_tokens``). ``events_tok`` is the
        archivable (event) part of ``total_tok``; the rest is fixed (context
        blocks, tool schemas). Per-event size is ``events_tok`` over the active
        events.

        ``fit_tok`` (the largest input that fits the window) bounds the shed when
        the fixed part alone already reaches the target: the target is then out of
        reach, so only enough events to fit are archived instead of all of them.

        ``keep_newest`` active events are never archived (the pre-dispatch guard
        keeps the newest event, the input this call is meant to process).

        Records one ``Summary`` (``reason`` marks the fallback) and the
        ``context_limits_*`` metrics. Returns the number of events archived.
        """
        active_tags = list(self.event_manager.keys())
        n_active = len(active_tags)
        if n_active == 0:
            return 0
        usable_window = max(1, ctx_window - reserved_output_tokens)
        cap = int(usable_window * 0.70)
        target_tok = int(cap * _ARCHIVE_TARGET_UTILIZATION)
        goal_tok = target_tok
        goal_text = f"{_ARCHIVE_TARGET_UTILIZATION:.0%} utilization"
        if fit_tok is not None and total_tok - events_tok >= target_tok:
            goal_tok = max(target_tok, fit_tok)
            goal_text = f"an input of {goal_tok:,} tokens (fixed part exceeds the target)"
        tokens_to_shed = max(0, total_tok - goal_tok)
        if tokens_to_shed == 0:
            return 0
        # Only event tokens are archiveable. total_tok may include fixed
        # tool-schema tokens, and archiving events cannot remove those; using
        # total_tok - context_blocks here would overestimate per-event size and
        # under-archive for tool-heavy agents. If attribution says events are
        # zero-token but active events exist, fall back to a prompt-wide average
        # so one context error does not collapse the entire active history.
        if events_tok > 0:
            avg_event_tok = events_tok / max(1, n_active)
        else:
            avg_event_tok = total_tok / max(1, n_active)
        n_to_archive = min(
            int(math.ceil(tokens_to_shed / max(1, avg_event_tok))),
            n_active - max(0, keep_newest),
        )
        if n_to_archive <= 0:
            return 0
        summary_text = (
            f"{summary_prefix}, cap={cap:,}, archiving {n_to_archive} events to reach {goal_text}"
        )
        archived = _collapse_oldest(
            self.event_manager,
            active_tags,
            n_to_archive,
            summary_text,
            log_prefix=log_prefix,
            reason=reason,
            limit=n_active - max(0, keep_newest),
        )
        if archived:
            hm = get_harness_metrics()
            if isinstance(hm, HarnessMetrics):
                hm.context_limits_events_collapsed += archived
                hm.context_limits_tokens_archived += int(archived * avg_event_tok)
        return archived

    async def _guard_context_window(
        self,
        request: _BuiltRequest,
        build: Callable[[], Awaitable[_BuiltRequest]],
    ) -> _BuiltRequest:
        """Archive oldest events before sending a request that would not fit; return the request.

        A request fits when its estimated input plus the reply reserve plus a
        safety margin (2%, at least 256 tokens) stays within the context window.
        The input estimate is ``request.request_chars`` (message text including
        tool-call arguments and results, plus tool schemas) × the ratio
        calibrated on that same count from the last provider response
        (``_request_tokens_per_char``; 4 chars per token before any response).
        A reserve that is a planning fallback (no reply cap known) is left out:
        the provider then sizes the reply to what remains. The same reserve sizes
        the archive target, so trigger and target agree.

        When the fixed part (everything but events) plus reserve and margin
        alone exceeds the window, archiving cannot help: a WARNING is logged and
        the request is sent as is. Otherwise ``_archive_oldest_to_target``
        archives toward the shared target, or only as much as needed to fit when
        the fixed part alone reaches that target.

        Each archive is recorded as a ``Summary`` with ``reason="context_guard"``
        (trace span event ``nooa.compaction.applied``) and a WARNING log, then the
        request is rebuilt and checked again, up to ``_CONTEXT_GUARD_MAX_PASSES``.
        An unknown window does nothing. A request that still does not fit is sent
        as is: the error-driven recovery handles a rejection.
        """
        # The reserve comes from the caller's params: llm_call middleware runs
        # after the guard and its param edits are unknown here. A middleware that
        # lowers max_tokens can make the guard archive a request that would have
        # fit (conservative); one that raises it is left to error-driven recovery.
        # Callers set the effective reply cap in the generate() call.
        for _ in range(_CONTEXT_GUARD_MAX_PASSES):
            stats = request.stats
            ctx_window = stats.model_context_window
            if not ctx_window:
                return request
            reserve = 0 if stats.output_reserve_is_fallback else stats.reserved_output_tokens or 0
            ratio = self._request_tokens_per_char
            estimated = round(request.request_chars * ratio)
            events_tok = min(estimated, round(request.events_chars * ratio))
            margin = _context_window_margin(ctx_window)
            fit_tok = ctx_window - reserve - margin
            if estimated <= fit_tok:
                return request
            sizing = (
                f"estimated input {estimated:,} + reply reserve {reserve:,} + margin {margin:,} "
                f"> window {ctx_window:,}"
            )
            fixed_tok = estimated - events_tok
            if fixed_tok > fit_tok:
                logger.warning(
                    "context-window guard: %s, but the non-event part alone (%d) does not fit; "
                    "archiving cannot help, sending anyway",
                    sizing,
                    fixed_tok,
                )
                return request
            archived = self._archive_oldest_to_target(
                ctx_window,
                estimated,
                events_tok=events_tok,
                reserved_output_tokens=reserve,
                fit_tok=fit_tok,
                keep_newest=1,
                reason="context_guard",
                summary_prefix=f"context-window guard before sending: {sizing}",
                log_prefix="context-guard-archival",
            )
            if not archived:
                logger.warning(
                    "context-window guard: %s, but no events could be archived; sending anyway",
                    sizing,
                )
                return request
            logger.warning(
                "context-window guard: %s; archived %d oldest events before sending",
                sizing,
                archived,
            )
            request = await build()
        return request

    def _included_event_ids(self) -> frozenset[str] | None:
        """IDs of the events the selected view put in the last request.

        The view decides which events a request carries, so only that
        selection is known. None before the first request of this runtime.
        """
        return self._last_context_event_ids or None

    async def _call_with_recovery(
        self,
        call: Callable[[], Awaitable[Any]],
        rebuild: Callable[[], Awaitable[None]],
        recover_context_window: Callable[[BaseException], bool],
    ) -> Any:
        """``await call()``, recovering once each with the registered recoveries, then the window.

        The registered recoveries (:mod:`nooa.runtime.request_recovery`, e.g.
        media's image limit) are asked in order, then the context window:
        ``recover_context_window(exc)`` archives events and lowers the reply
        budget (False: re-raise). After a recovery the messages are rebuilt and
        the call made again, so each retry is covered by the other recoveries.
        A ``SummarizationError`` (a failed history summary the caller asked to
        see) is raised without recovery.
        """

        def context_window(exc: BaseException) -> bool | None:
            return recover_context_window(exc) if _is_context_window_error(exc) else None

        handlers = [recovery.recover for recovery in self._request_recoveries]
        handlers.append(context_window)
        used = [False] * len(handlers)
        while True:
            try:
                return await call()
            except _errors.SummarizationError:
                raise
            except Exception as exc:
                for index, handler in enumerate(handlers):
                    if used[index]:
                        continue
                    outcome = handler(exc)
                    if outcome is None:
                        continue  # not this handler's error
                    used[index] = True
                    if not outcome:
                        raise
                    break
                else:
                    raise
                await rebuild()

    @property
    def _agent_call_stack(self) -> tuple[str | None, ...]:
        """Agent call stack for method call tracking (per async context).

        Returns an immutable tuple. Use _push_agent_call_id() and
        _pop_agent_call_id() for stack operations.
        """
        return _get_agent_call_stack()

    @property
    def _generation_id_stack(self) -> tuple[str, ...]:
        """Generation ID stack for nested generation tracking (per async context).

        Returns an immutable tuple. Use _push_generation_id() and
        _pop_generation_id() for stack operations.
        """
        return _get_generation_id_stack()

    @property
    def _agent_call_id(self) -> str | None:
        """
        Current agent call ID (method invocation ID).

        Returns top of agent_call_stack if method is active, otherwise None.
        This ID is unique per method invocation.
        """
        stack = _get_agent_call_stack()
        return stack[-1] if stack else None

    @property
    def _current_call(self) -> Any:
        """Current call context (from context variable for concurrent task support)."""
        return _current_call_var.get()

    @property
    def current_call(self) -> Any:
        """Current call context.

        Provides access to the current method invocation's call object (a
        ``CurrentCall``), which exposes ``id``, arguments, and other execution
        metadata. Useful for filtering events, tracking execution, or accessing
        call-specific information.

        Example:
            # Inside a context view's assemble(agent, call):
            for event in agent.event_manager.values():
                if call.id in event.related_call_ids:
                    yield event

            # Or directly in code
            current_id = self.runtime.current_call.id
        """
        return _current_call_var.get()

    @property
    def last_prompt_tokens_actual(self) -> int | None:
        """Provider-reported prompt token count from the most recent generation.

        Read-only public accessor for the actual (API-reported) prompt token
        count recorded after the last LLM call, or ``None`` if no provider count
        is available yet (e.g. before the first response). Used by budget-based
        summarizers (e.g. ``TokenBudgetSummarizer``).

        NOTE: This is a plain instance attribute, not a ContextVar. Under
        concurrent ``asyncio.gather`` on the same agent the last write wins; it is
        intended for coarse budget checks, not per-task accounting.
        """
        return self._last_prompt_tokens_actual

    @property
    def _current_method(self) -> Any:
        """Current method being generated (from context variable for concurrent task support)."""
        return _current_method_var.get()

    # --- RuntimeServices Protocol Implementation ---

    @property
    def event_manager(self) -> Any:
        """Event manager for conversation management (RuntimeServices protocol)."""
        return self.agent.event_manager

    @property
    def truncation_config(self) -> "TruncationConfig":
        """Truncation configuration for the current generation call (RuntimeServices protocol).

        ``nooa.config.effective(TruncationConfig, self.agent)``: the method-level
        override (set by @strategy(truncation=...)) if active, otherwise the
        agent-level config.
        """
        from nooa.config.effective import effective
        from nooa.config.truncation_config import TruncationConfig

        return effective(TruncationConfig, self.agent)

    async def decision_state_inputs(
        self,
    ) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
        """Assemble the selected view and encode its supporting decision state."""
        from nooa.decisions.state import decision_context_from_items

        items = await self._prepare_context(self._current_method)
        return decision_context_from_items(items)

    async def decide(
        self, request: "DecisionRequest", *, include_raw_response: bool = False
    ) -> "DecisionResponse":
        """Run a decision request through middleware and persist its outcome.

        ``include_raw_response`` stores the response's raw body in the
        ``DecisionRecord``. It is never added to trace attributes.
        """
        if self._current_method is None:
            raise RuntimeError("decide() called with no current method context")
        client = cast("UnifiedDecisionModel | None", _current_decision_model_var.get())
        if client is None:
            raise RuntimeError("decide() called with no decision model in context")

        from nooa.decisions.provenance import question_digest
        from nooa.runtime.middleware import DecisionCallContext

        generation_id = self._generation_id_stack[-1] if self._generation_id_stack else ""
        requested_model = getattr(client, "model", "") or ""
        # DecisionModel subclasses declare their source; other clients are native.
        decision_source: Literal["native", "llm"] = (
            "llm" if getattr(client, "decision_source", "native") == "llm" else "native"
        )
        decision_call_id = str(uuid4())
        event_meta = {
            "method_name": self._current_method.__name__,
            "generation_id": generation_id,
            "question_count": len(request.questions),
            "model": requested_model,
        }
        self.event_manager.add(DecisionCallStart(**event_meta), record=False)
        ctx = DecisionCallContext(
            request=request,
            agent=self.agent,
            runtime=self,
            client=client,
        )
        success = False
        exception_type: str | None = None
        try:

            async def _core_decision(core_ctx: DecisionCallContext) -> DecisionCallContext:
                core_ctx.response = await client.adecide(core_ctx.request)
                return core_ctx

            ctx = cast(
                "DecisionCallContext",
                await self.event_manager.run_middleware("decision_call", ctx, _core_decision),
            )
            response = ctx.response
            if response is None:
                raise RuntimeError(
                    "decision_call middleware returned without setting ctx.response. "
                    "Short-circuiting middleware must set ctx.response before returning."
                )
            success = True
            return response
        except BaseException as exc:
            exception_type = type(exc).__name__
            raise
        finally:
            self.event_manager.add(
                DecisionCallEnd(
                    **event_meta,
                    success=success,
                    exception_type=exception_type,
                ),
                record=False,
            )
            response = ctx.response
            # Digest the effective request so middleware rewrites are reflected.
            digest = question_digest(ctx.request.questions)
            resolved_model = response.model if response is not None else None
            self._set_decision_trace_attributes(
                generation_id,
                source=decision_source,
                digest=digest,
                requested_model=requested_model,
                resolved_model=resolved_model,
            )
            self.event_manager.add(
                DecisionRecord(
                    decision_call_id=decision_call_id,
                    method_name=event_meta["method_name"],
                    generation_id=generation_id,
                    state=copy.deepcopy(ctx.request.state),
                    questions={
                        name: asdict(question) for name, question in ctx.request.questions.items()
                    },
                    answers={name: asdict(answer) for name, answer in response.answers.items()}
                    if response is not None
                    else None,
                    decision_source=decision_source,
                    question_digest=digest,
                    requested_model=requested_model,
                    resolved_model=resolved_model,
                    response_id=response.id if response is not None else None,
                    usage=LLMUsage.from_provider(response.usage) if response is not None else None,
                    raw_response=response.raw
                    if include_raw_response and response is not None
                    else None,
                    success=success,
                    exception_type=exception_type,
                )
            )

    @property
    def decision_model(self) -> "UnifiedDecisionModel":
        """Return the decision model resolved for the current call."""
        client = _current_decision_model_var.get()
        if client is None:
            raise RuntimeError("decision_model accessed with no decision model in context")
        return cast("UnifiedDecisionModel", client)

    def _set_decision_trace_attributes(
        self,
        generation_id: str,
        *,
        source: str,
        digest: str,
        requested_model: str,
        resolved_model: str | None = None,
    ) -> None:
        """Stage compact decision provenance for the generation span."""
        if not generation_id:
            return
        attributes: dict[str, Any] = {
            "decision.source": source,
            "decision.question_digest": digest,
            "decision.requested_model": requested_model,
        }
        if resolved_model is not None:
            attributes["decision.resolved_model"] = resolved_model
        self._decision_trace_attributes[generation_id] = attributes

    async def generate(
        self,
        *,
        tools: list[dict[str, Any]] | None = None,
        output_model: type | None = None,
        **kwargs: Any,
    ) -> tuple[Any, str]:
        """Build messages from context + events, call LLM (RuntimeServices protocol).

        Builds messages using prompt builder from:
        - System message: context blocks + strategy.strategy_prompt
        - Events: conversation events

        Creates an LLMResponse event and adds it to event manager.

        Args:
            tools: Optional list of tool definitions.
            output_model: Optional Pydantic model for structured output.
            **kwargs: Additional LLM options.

        Returns:
            Tuple of (LLMResponse, event_id) where:
            - LLMResponse from unifiedllm with content, reasoning, usage
            - event_id identifies the canonical provider turn for inspection or linking
        """
        if self._current_method is None:
            raise RuntimeError("generate() called with no current method context")

        from nooa.unifiedllm.limits import context_limits_for, reduced_reply_params

        # Build messages from context + events (timers inside _build_messages).
        # Before sending, _guard_context_window archives oldest events when the
        # estimated input plus reply reserve would not fit the window. If the
        # API still rejects with ContextWindowExceededError, the recovery in
        # _call_with_recovery archives events, rebuilds messages, and retries.
        # Each build replaces the whole request: messages, event ids, trailing
        # context and stats always come from the same render.
        async def build(
            params: dict[str, Any] = kwargs,
            *,
            call_tools: list[Any] | None = tools,
            client: Any = None,
        ) -> _BuiltRequest:
            return await self._build_request(
                self._current_method,
                call_args=self._current_call.args if self._current_call else (),
                call_kwargs=self._current_call.kwargs if self._current_call else {},
                tools=call_tools,
                request_params=params,
                llm_client=client,
            )

        request = await build()
        # A limit a recovery learned earlier in this session (e.g. images): keep
        # this request under it. Recoveries see the events the view selected.
        if [recovery for recovery in self._request_recoveries if recovery.before_send()]:
            request = await build()
        # Both the middleware and the fast path send this request (middleware may
        # still edit it; its own params, e.g. a lower max_tokens, are not visible
        # before it runs, so the guard sizes the reply reserve from kwargs).
        request = await self._guard_context_window(request, build)
        _gen_hm = get_harness_metrics()

        # Get LLM client from context var (set by _execute_with_generation)
        llm_client = _current_llm_var.get()
        if llm_client is None:
            raise RuntimeError("generate() called with no LLM client in context")

        current_generation_id = self._generation_id_stack[-1] if self._generation_id_stack else None

        # Record the system prompt and keep the trailing context captured at
        # render time (both consumed by the ATIF exporter).
        _record_system_prompt(self.event_manager, request.messages, current_generation_id or "")

        # --- Middleware: llm_call -------------------------------------------
        # record_turn() first so turn_count reflects THIS turn (1-indexed) —
        # both the lifecycle events below and the metric read the same value.
        _gen_hm.record_turn()
        em = self.event_manager

        # --- Observable LLM-call lifecycle events --------------------------
        # RUNTIME_EVENTs (never recorded) emitted around the acall() round-trip
        # so observers can subscribe via on("LLMCallStart"/"LLMCallEnd") to
        # surface "waiting on model" without inferring it from cell boundaries.
        _llm_strategy = _current_strategy_var.get()
        _llm_event_meta = {
            "method_name": self._current_method.__name__,
            "strategy": type(_llm_strategy).__name__ if _llm_strategy is not None else "default",
            "generation_id": current_generation_id or "",
            "turn_number": _gen_hm.turn_count if isinstance(_gen_hm.turn_count, int) else 0,
        }

        # One observation per logical call (tracing turns it into an llm_call span).
        _llm_observation = LLMCallObservation(
            agent=self.agent,
            method_name=_llm_event_meta["method_name"],
            generation_id=_llm_event_meta["generation_id"],
            turn_number=_llm_event_meta["turn_number"],
            strategy=_llm_event_meta["strategy"],
            llm_client=llm_client,
        )

        def _notify_llm_call(response: Any = None, exception_type: str | None = None) -> None:
            _llm_observation.finish(response=response, exception_type=exception_type)

        def _emit_llm_start() -> None:
            _llm_observation.start()
            em.add(LLMCallStart(**_llm_event_meta), record=False)

        def _emit_llm_end(*, success: bool, exception_type: str | None = None) -> None:
            em.add(
                LLMCallEnd(**_llm_event_meta, success=success, exception_type=exception_type),
                record=False,
            )
            if not success:
                _notify_llm_call(exception_type=exception_type)

        has_mw = bool(em._middleware.get("llm_call"))
        # _request_chars of the request that was actually sent, to calibrate the guard's ratio.
        sent_request_chars = 0
        with _gen_hm.timer("time_llm_call"):
            if has_mw:
                from nooa.runtime.middleware import LLMCallContext

                params: dict[str, Any] = {
                    **kwargs,
                    "tools": tools,
                }
                if output_model is not None:
                    params["output_model"] = output_model
                ctx = LLMCallContext(
                    messages=request.messages,
                    params=params,
                    agent=self.agent,
                    runtime=self,
                    client=llm_client,
                    context_view=_current_context_view_var.get(),
                    event_ids=request.event_ids,
                )

                async def _core_llm(ctx: LLMCallContext) -> LLMCallContext:
                    nonlocal sent_request_chars
                    self._update_context_limits(ctx.client, ctx.params)
                    # Tracing hook fires AFTER middleware pre-processing,
                    # so it sees the final (possibly modified) messages.
                    call_before_hook(
                        "on_messages_built",
                        agent=self.agent,
                        method_name=self._current_method.__name__,
                        messages=ctx.messages,
                        generation_id=current_generation_id or "",
                        context_stats=request.stats,
                    )
                    om = ctx.params.get("output_model", None)
                    call_params = {k: v for k, v in ctx.params.items() if k != "output_model"}
                    _mw_strategy = _current_strategy_var.get()
                    _mw_strategy_tag = (
                        type(_mw_strategy).__name__ if _mw_strategy is not None else "default"
                    )
                    ctx.params.setdefault(
                        "prompt_cache_key",
                        _derive_prompt_cache_key(self.agent._agent_id, _mw_strategy_tag),
                    )
                    call_params["prompt_cache_key"] = ctx.params["prompt_cache_key"]
                    # Count exactly what this attempt sends (middleware may edit the
                    # request after the call returns); a short-circuit leaves it at 0.
                    sent_request_chars = _request_chars(ctx.messages, call_params.get("tools"))
                    ctx.response = await llm_client.acall(
                        ctx.messages,
                        output_model=om,
                        **call_params,
                    )
                    return ctx

                _emit_llm_start()

                async def _rebuild_middleware_messages() -> None:
                    nonlocal request
                    request = await build(
                        ctx.params, call_tools=ctx.params.get("tools"), client=ctx.client
                    )
                    ctx.messages = request.messages
                    ctx.event_ids = request.event_ids
                    _record_system_prompt(
                        self.event_manager, ctx.messages, current_generation_id or ""
                    )

                async def _run_middleware() -> LLMCallContext:
                    return await em.run_middleware("llm_call", ctx, _core_llm)

                def _recover_middleware_window(_cw_exc: BaseException) -> bool:
                    # Always archive first — even if we can't reduce max_tokens,
                    # shedding events lets the retry (or caller's next attempt) succeed.
                    _ctx_window = _context_window_for_error(ctx.client, _cw_exc, ctx.params)
                    self._archive_on_context_error(_ctx_window, exc=_cw_exc)
                    _reduced = _compute_reduced_max_tokens(
                        _cw_exc,
                        _ctx_window,
                        context_limits_for(ctx.client, ctx.params).reserved_output_tokens,
                    )
                    if _reduced is None:
                        return False
                    logger.warning(
                        "context-window recovery (middleware): reducing max_tokens %s -> %d",
                        ctx.params.get("max_tokens"),
                        _reduced,
                    )
                    ctx.params = reduced_reply_params(ctx.client, ctx.params, _reduced)
                    return True

                try:
                    ctx = await self._call_with_recovery(
                        _run_middleware, _rebuild_middleware_messages, _recover_middleware_window
                    )
                except Exception as _exc:
                    _emit_llm_end(success=False, exception_type=type(_exc).__name__)
                    raise
                _emit_llm_end(success=True)
                response = ctx.response
                if response is None:
                    raise RuntimeError(
                        "llm_call middleware returned without setting ctx.response. "
                        "Short-circuiting middleware must set ctx.response before returning."
                    )
            else:
                # Fast path — no middleware registered
                call_before_hook(
                    "on_messages_built",
                    agent=self.agent,
                    method_name=self._current_method.__name__,
                    messages=request.messages,
                    generation_id=current_generation_id or "",
                    context_stats=request.stats,
                )
                # Default prompt_cache_key to per-(agent, strategy) so:
                #   - Parallel agents (same prefix) get distinct shards by
                #     agent_id, avoiding the cybergym multi-trial collision
                #     above the ~15 req/min per-key routing guidance for
                #     OpenAI models before GPT-5.6.
                #   - Within one agent, calls that use different strategies
                #     (e.g. CodeAct vs Predict) get separate shards because
                #     their cacheable prefixes diverge anyway — preventing
                #     them from compounding load on a shared shard.
                #   - Same-strategy methods on one agent stay on one shard,
                #     keeping shared-prefix caching (system prompt + strategy
                #     prompt + execution_context + agent doc all match).
                _kwargs = dict(kwargs)
                _current_strategy = _current_strategy_var.get()
                _strategy_tag = (
                    type(_current_strategy).__name__ if _current_strategy is not None else "default"
                )
                _kwargs.setdefault(
                    "prompt_cache_key",
                    _derive_prompt_cache_key(self.agent._agent_id, _strategy_tag),
                )
                _emit_llm_start()

                async def _rebuild_messages() -> None:
                    nonlocal request
                    request = await build(_kwargs)
                    _record_system_prompt(
                        self.event_manager, request.messages, current_generation_id or ""
                    )

                async def _call_llm() -> Any:
                    return await llm_client.acall(
                        request.messages, tools=tools, output_model=output_model, **_kwargs
                    )

                def _recover_window(_cw_exc: BaseException) -> bool:
                    nonlocal _kwargs
                    # Always archive first — even if we can't reduce max_tokens,
                    # shedding events lets the retry (or caller's next attempt) succeed.
                    _ctx_window = _context_window_for_error(llm_client, _cw_exc, _kwargs)
                    self._archive_on_context_error(_ctx_window, exc=_cw_exc)
                    _reduced = _compute_reduced_max_tokens(
                        _cw_exc,
                        _ctx_window,
                        context_limits_for(llm_client, _kwargs).reserved_output_tokens,
                    )
                    if _reduced is None:
                        # Archival already ran: the caller (e.g. CodeAct) retries
                        # with fresh messages.
                        return False
                    logger.warning(
                        "context-window recovery: reducing max_tokens %s -> %d "
                        "(prompt=%s, ctx_window=%s)",
                        kwargs.get("max_tokens"),
                        _reduced,
                        _parse_prompt_tokens(_cw_exc),
                        _ctx_window,
                    )
                    # _kwargs keeps the per-(agent, strategy) cache key, so the
                    # retry lands on the same shard as the original attempt.
                    _kwargs = reduced_reply_params(llm_client, _kwargs, _reduced)
                    return True

                try:
                    response = await self._call_with_recovery(
                        _call_llm, _rebuild_messages, _recover_window
                    )
                except Exception as _exc:
                    _emit_llm_end(success=False, exception_type=type(_exc).__name__)
                    raise
                _emit_llm_end(success=True)
                sent_request_chars = request.request_chars

        # UnifiedLLM creates the canonical response. Enrich that same object
        # with runtime correlation data and persist it once as the assistant
        # turn; there is no second output or completion event to synchronize.
        if response.tag is not None:
            raise RuntimeError(
                "LLM middleware returned an already-recorded LLMResponse; "
                "each call must return a fresh response object"
            )
        response.model_name = getattr(llm_client, "model", "") or response.model_name
        response.generation_id = current_generation_id or ""
        response.dynamic_context = request.dynamic_context
        _notify_llm_call(response=response)
        usage = response.usage
        if usage is not None and usage.input_tokens > 0:
            self._last_prompt_tokens_actual = usage.input_tokens
            if self._last_context_stats is not None:
                # The provider's exact prompt-token count is the single source of
                # truth for ctx% display, summarization triggers, and archive
                # sizing. render_context leaves prompt_tokens=None (no local
                # estimate); we write the authoritative value back here.
                stats = self._last_context_stats
                self._last_context_stats = stats.model_copy(
                    update={"prompt_tokens": usage.input_tokens}
                )
                # Recalibrate the chars→tokens ratio from this real response:
                # tokens_per_char = prompt_tokens / total_chars. The next
                # render's eviction sizing uses it instead of a fixed heuristic
                # or the litellm tokenizer.
                total_chars = stats.context_blocks_chars + stats.events_chars
                if total_chars > 0:
                    self._tokens_per_char = usage.input_tokens / total_chars
            # The guard's ratio, on its own basis (tool-call content and schemas counted).
            if sent_request_chars > 0:
                self._request_tokens_per_char = usage.input_tokens / sent_request_chars
        event_id = self.event_manager.add(response)

        return response, event_id

    async def execute_code(
        self,
        code: str,
        *,
        builtins: dict[str, Any] | None = None,
        validate: bool = True,
        wrap_in_function: bool = False,
        timeout: float | None = 90.0,
        tool_call_id: str | None = None,
        execution_count: int = 1,
        restrictions: "RestrictionsConfig | None" = None,
        execution_namespace: ExecutionNamespace | None = None,
        framework_bindings: dict[str, Any] | None = None,
    ) -> "ExecutionResult":
        """Execute Python code with namespace + strategy builtins (RuntimeServices protocol).

        Args:
            code: Python code to execute.
            builtins: Strategy-provided functions (return_result, message, method args, etc.)
            validate: Run planning language validation first.
            wrap_in_function: If True, return the value of a final expression (REPL
                style). A cell always runs as an async body: top-level ``await``
                and ``return`` work either way.
            timeout: Cooperative timeout in seconds (default 90s). None to disable.
                Cannot terminate synchronous blocking code.
            tool_call_id: LLM's tool call ID for trace correlation (OpenAI format).
            execution_count: Execution number for Jupyter-style "Cell In[N]" filename.
            restrictions: Code execution restrictions (blocked modules/calls).
                None uses defaults from RestrictionsConfig().
            execution_namespace: The namespace the cell runs in (its globals
                persist across the call's cells). None: a fresh
                namespace for this one cell.

        Returns:
            ExecutionResult with stdout, error, defined_methods, and optionally returned_value.
        """
        if execution_namespace is None:
            # One in-process engine: a direct call without a namespace runs in
            # a fresh one (pass a namespace to keep the names a cell binds).
            execution_namespace = ExecutionNamespace(reserved=RUNTIME_NAMES)
            with execution_namespace.enter({}):
                return await self.execute_code(
                    code,
                    builtins=builtins,
                    validate=validate,
                    wrap_in_function=wrap_in_function,
                    timeout=timeout,
                    tool_call_id=tool_call_id,
                    execution_count=execution_count,
                    restrictions=restrictions,
                    execution_namespace=execution_namespace,
                    framework_bindings=framework_bindings,
                )
        # --- Middleware: execute_python --------------------------------------
        em = self.event_manager
        mid = em._middleware_id
        in_reentry = mid in _in_exec_middleware.get()

        if em._middleware.get("execute_python") and not in_reentry:
            from nooa.runtime.middleware import ExecutePythonContext

            ep_params: dict[str, Any] = {
                "builtins": builtins,
                "validate": validate,
                "wrap_in_function": wrap_in_function,
                "timeout": timeout,
                "tool_call_id": tool_call_id,
                "execution_count": execution_count,
                "restrictions": restrictions,
                "execution_namespace": execution_namespace,
                "framework_bindings": framework_bindings,
            }
            ep_ctx = ExecutePythonContext(
                code=code,
                params=ep_params,
                agent=self.agent,
                runtime=self,
            )

            async def _core_exec(ctx: ExecutePythonContext) -> ExecutePythonContext:
                # Add our id to the re-entry guard so recursive calls skip middleware.
                token = _in_exec_middleware.set(_in_exec_middleware.get() | {mid})
                try:
                    ctx.result = await self.execute_code(
                        ctx.code,
                        **ctx.params,
                    )
                finally:
                    _in_exec_middleware.reset(token)
                return ctx

            ep_ctx = await em.run_middleware("execute_python", ep_ctx, _core_exec)
            if ep_ctx.result is None:
                raise RuntimeError(
                    "execute_python middleware returned without setting ctx.result. "
                    "Short-circuiting middleware must set ctx.result before returning."
                )
            return cast(ExecutionResult, ep_ctx.result)

        # If we are in re-entry (recursive call from _core_exec above), clear
        # our id from the guard so that nested generation methods called during
        # code execution (e.g. code does `await self.other_method()`) can
        # re-enter the middleware pipeline for their own execute_code() calls.
        # The _core_exec finally-block will restore the authoritative state
        # via its own token.
        if in_reentry:
            _in_exec_middleware.set(_in_exec_middleware.get() - {mid})

        from nooa.events import _NO_RETURN

        # Generate execution ID and call hooks
        execution_id = str(uuid4())
        # Get current generation_id for correlation (if in a generation session)
        current_generation_id = self._generation_id_stack[-1] if self._generation_id_stack else None
        hook_context = call_before_hook(
            "before_code_execution",
            agent=self.agent,
            code=code,
            execution_id=execution_id,
            generation_id=current_generation_id,
            tool_call_id=tool_call_id,  # LLM's tool call ID for trace correlation
        )

        result: ExecutionResult | None = None
        execution_exception: BaseException | None = None
        # Initialize buffer vars so the finally block can safely
        # isinstance-check them even if an early validation return
        # exited before they were assigned (caught by NameError previously).
        stdout_buffer: Any = None
        stderr_buffer: Any = None
        media_buffer: Any = None
        capture_scope: Any = None

        def _frozen_output() -> dict[str, Any]:
            """Freeze the capture scope, then read this cell's captured output.

            The single place a result's output is taken: ``finish()`` runs
            first so no late (descendant) write can land after the read.
            The scope's ``__exit__`` in the ``finally`` below closes it.
            """
            if capture_scope is not None:
                capture_scope.finish()
            return {
                "stdout": _render_capture(stdout_buffer, truncation_config.capture),
                "stderr": _render_capture(stderr_buffer, truncation_config.capture),
                "images": media_buffer.blocks if media_buffer is not None else [],
            }

        # Set parent agent context for LLM inheritance by subagents
        parent_token = _parent_agent_var.set(self.agent)
        try:
            # Build execution globals first (needed for validation error messages).
            # Walk the MRO so an agent inheriting from a parent defined in another
            # module also gets that module's module-level symbols (functions,
            # constants, types). Leaf module wins on name collisions.
            from nooa.agentdoc.visibility import filter_mro_module_globals

            exec_globals = filter_mro_module_globals(type(self.agent))

            # The names every cell sees (core, media, strategies...): one registry.
            # CaptureScope installs stdout/stderr capture below.
            from nooa.runtime.namespace_providers import cell_namespace_names

            core_globals = {"self": self.agent, "asyncio": asyncio, **cell_namespace_names()}
            exec_globals.update(core_globals)

            # Add strategy builtins (includes reasoning, message, method args)
            if builtins:
                exec_globals.update(builtins)

            # ── Pre-execution cleanup ────────────────────────────────────
            # Intercept point: all code cleanup transforms are bundled here.
            # Consider making this an extensible middleware point in the future.
            from nooa.runtime.response_cleanup import strip_code_fences
            from nooa.runtime.restrictions import RestrictionsConfig

            hm = get_harness_metrics()

            # 1. Strip markdown code fences (safety net — CodeAct already strips
            #    at the tool-call boundary before helper extraction; this covers
            #    PurePython and any direct execute_code callers).
            code, fence_token = strip_code_fences(code)
            if fence_token:
                hm.fence_removal(fence_token)

            # 2. Strip blocked modules and their members from exec_globals
            effective_restrictions = restrictions or RestrictionsConfig()
            exec_globals = _strip_blocked_modules(
                exec_globals, effective_restrictions.blocked_modules
            )

            if execution_namespace is not None:
                if framework_bindings is not None:
                    execution_namespace.update_framework(
                        _strip_blocked_modules(
                            framework_bindings, effective_restrictions.blocked_modules
                        )
                    )
                execution_namespace.initialize(exec_globals, static_names=core_globals)
                import builtins as python_builtins

                exec_globals["print"] = python_builtins.print
                execution_namespace.bind_call(exec_globals)
                exec_globals = execution_namespace.globals

            # 3. Strip redundant imports (from typing import Literal, etc.)
            from nooa.runtime.code_validator import strip_redundant_imports

            # Imports are real writes in the owned engine; removing one based on
            # a prior binding would silently change rebinding/del semantics, so
            # only imports that could not run (no such module) are stripped.
            code, stripped_imports = strip_redundant_imports(
                code,
                set(exec_globals.keys())
                | (
                    set(execution_namespace.reserved) | set(execution_namespace.framework)
                    if execution_namespace is not None
                    else set()
                ),
                only_unresolvable=execution_namespace is not None,
            )
            for stmt in stripped_imports:
                hm.import_stripped(stmt)

            # Validate code if requested (unified validator handles all checks)
            with get_harness_metrics().timer("time_code_validation"):
                if validate:
                    try:
                        from nooa.runtime.code_validator import (
                            UnifiedCodeValidator,
                            ValidationContext,
                        )

                        # Prevent recursive calls to the method currently being generated
                        forbidden_self_calls: set[str] = set()
                        current_call = self._current_call
                        if current_call and hasattr(current_call, "method_name"):
                            forbidden_self_calls = {current_call.method_name}
                        return_type = getattr(current_call, "return_type", None)

                        # Build importable_modules from actual module names (not aliases)
                        # e.g., 'import pandas as pd' means 'pandas' is importable, not 'os'
                        importable_modules: set[str] = set()
                        for obj in exec_globals.values():
                            if isinstance(obj, types.ModuleType):
                                actual_name = getattr(obj, "__name__", None)
                                if actual_name:
                                    importable_modules.add(actual_name)

                        # Create validation context
                        context = ValidationContext(
                            code=code,
                            agent_class=type(self.agent),
                            available_names=set(exec_globals.keys())
                            | (
                                set(execution_namespace.reserved)
                                | set(execution_namespace.framework)
                                if execution_namespace is not None
                                else set()
                            ),
                            importable_modules=importable_modules,
                            restricted_imports=effective_restrictions.restricted_imports,
                            blocked_modules=effective_restrictions.blocked_modules,
                            forbidden_self_calls=forbidden_self_calls,
                            execution_count=execution_count,
                            agent=self.agent,
                            exec_globals=exec_globals,
                            return_type=return_type,
                        )

                        # Run unified validation (security, blocking calls, REPL policy)
                        validator = UnifiedCodeValidator(
                            restrictions=effective_restrictions,
                        )
                        validator.validate(code, context)
                    except Exception as e:
                        result = ExecutionResult(stdout="", error=e, defined_methods={})
                        return result

            # Set up stdout/stderr capture BEFORE ast.parse/compile so that
            # SyntaxWarnings (e.g. invalid escape sequences in LLM-generated code)
            # and RuntimeWarnings are captured into the execution result instead of
            # leaking to the terminal as "<unknown>:N: SyntaxWarning: ..."
            #
            # Each async task gets its own buffers via contextvars, so parallel
            # executions are isolated. The bounded capture streams keep LLMs
            # from filling the context window.
            truncation_config = self.truncation_config
            from nooa.runtime.capture_scope import CaptureScope

            capture_scope = CaptureScope(truncation_config)
            capture_scope.__enter__()
            stdout_buffer, stderr_buffer = capture_scope.stdout, capture_scope.stderr
            media_buffer = capture_scope.media

            # Use the execution-cell filename for parser diagnostics as well as
            # compiled runtime tracebacks.
            # A retained helper must keep its original source even when a later
            # handle restarts the visible execution counter at one.
            cell_filename = (
                f"Cell In[{execution_count}]"
                f" [ns:{execution_namespace.identity}:{execution_namespace.epoch + 1}]"
            )

            # Parse AST to find method definitions
            try:
                tree = ast.parse(code, filename=cell_filename)
            except SyntaxError as e:
                result = ExecutionResult(stdout="", error=e, defined_methods={})
                return result

            # Extract method sources (functions with self as first param)
            method_sources: dict[str, str] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                    if node.args.args and node.args.args[0].arg == "self":
                        method_code = ast.get_source_segment(code, node)
                        if method_code:
                            method_sources[node.name] = method_code

            # Check for explicit return BEFORE any transformation
            # Use a NodeVisitor that doesn't recurse into nested functions/classes
            # to avoid false positives from returns in nested definitions
            has_explicit_return = _has_top_level_return(tree)

            # Transform last expression to implicit return (REPL/Jupyter style)
            # This allows `doc(self)` or `result` at the end to return their values
            # IMPORTANT: We modify the code TEXT directly instead of using ast.unparse()
            # because ast.unparse() removes comments and changes line numbers, which
            # breaks error line number reporting for users.
            implicit_return_added = False
            if wrap_in_function and tree.body and not has_explicit_return:
                last_stmt = tree.body[-1]
                if isinstance(last_stmt, ast.Expr):
                    # Get the line number of the last expression
                    last_line_no = last_stmt.lineno
                    code_lines = code.split("\n")
                    if 1 <= last_line_no <= len(code_lines):
                        # Insert 'return ' at the statement's COLUMN (not the line
                        # start): a ';'-compound final line must keep its earlier
                        # statements live — line-prefixing made them dead code.
                        # This preserves comments and line structure.
                        # ast columns count UTF-8 bytes, str slices count
                        # characters: convert, or non-ASCII text earlier on the
                        # line shifts the insertion point into the expression.
                        from nooa.runtime.code_validator import byte_col_to_char_index

                        original_line = code_lines[last_line_no - 1]
                        col = byte_col_to_char_index(original_line, last_stmt.col_offset)
                        code_lines[last_line_no - 1] = (
                            f"{original_line[:col]}return {original_line[col:]}"
                        )
                        code = "\n".join(code_lines)
                        implicit_return_added = True
                        get_harness_metrics().implicit_return()

            returned_value = _NO_RETURN

            try:
                from nooa.runtime.async_safety import agent_async_safety_context

                async def run_owned_cell():
                    # Authorize the task actually executing the cell. wait_for
                    # may use this same task (e.g. positive timeouts on 3.13),
                    # so completion also checks the actual generation identity.
                    with execution_namespace.executing_cell(), agent_async_safety_context():
                        return await execution_namespace.cell(code, cell_filename)

                if timeout is None:
                    result_value = await run_owned_cell()
                else:
                    result_value = await run_with_deadline(run_owned_cell(), timeout)
                # Explicit return: always capture (even None); implicit: non-None only.
                if has_explicit_return or (implicit_return_added and result_value is not None):
                    returned_value = result_value

                # The owned compiler attaches ``_generated_source`` by lexical
                # definition (nested/class methods included). The names list
                # is kept in ExecutionResult.defined_methods for feedback only.
                defined_methods: dict[str, Any] = {
                    method_name: exec_globals[method_name]
                    for method_name in method_sources
                    if method_name in exec_globals and callable(exec_globals[method_name])
                }

                result = ExecutionResult(
                    **_frozen_output(),
                    error=None,
                    defined_methods=defined_methods,
                    returned_value=returned_value,
                    explicit_return=has_explicit_return,
                )
                return result

            except ExecutionSignal as sig:
                result = ExecutionResult(
                    **_frozen_output(),
                    error=None,  # NOT an error
                    signal=sig,  # Store signal separately
                    defined_methods={},
                    returned_value=_NO_RETURN,
                    explicit_return=False,
                )
                return result

            except (SystemExit, KeyboardInterrupt) as e:
                # A generated cell used raise SystemExit / sys.exit() / exit() / quit()
                # (or Ctrl-C surfaced as KeyboardInterrupt). These are BaseException,
                # not Exception, so without this handler they would escape execute_code,
                # propagate through the strategy into the parent async flow, and cancel
                # sibling tasks (e.g. a surrounding asyncio.TaskGroup). Convert to an
                # ordinary execution error so one cell cannot terminate the parent run.
                # NOTE: asyncio.CancelledError (also BaseException) is deliberately NOT
                # caught here — real cancellation must still propagate.
                # ExecutionResult.error is typed Exception | None, so wrap the
                # BaseException in a RuntimeError (original kept as __cause__).
                wrapped = RuntimeError(
                    f"{type(e).__name__} raised inside generated code. "
                    "Do not use raise SystemExit / sys.exit() / exit() / quit() to stop "
                    "a cell — use break, a flag, a helper return, or return_result()."
                )
                wrapped.__cause__ = e

                result = ExecutionResult(
                    **_frozen_output(),
                    error=wrapped,
                    defined_methods={},
                    returned_value=_NO_RETURN,
                    explicit_return=False,
                )
                return result

            except Exception as e:
                result = ExecutionResult(
                    **_frozen_output(),
                    error=e,
                    defined_methods={},
                    returned_value=_NO_RETURN,
                    explicit_return=False,
                )
                return result

        except asyncio.CancelledError as error:
            execution_exception = error
            # A cancelled cell still produced output up to the cancel point. Build
            # a partial result from the buffers captured so far and append it to
            # the exception's ``execution_results`` list, so the strategy can show
            # the model what ran. The buffers are still open here (they close in
            # the finally below). The cancellation itself is re-raised unchanged.
            # Nested execute_code calls see the same exception and each appends
            # its own result, innermost first, so the frame that just unwound is
            # always the last entry.
            if stdout_buffer is not None and stderr_buffer is not None:
                results = getattr(error, "execution_results", None)
                if results is None:
                    results = []
                    error.execution_results = results  # type: ignore[attr-defined]
                # No await runs between setting the buffers and defining
                # _frozen_output, so a cancellation cannot arrive before it exists.
                frozen = _frozen_output()  # pyright: ignore[reportPossiblyUnboundVariable]
                results.append(ExecutionResult(**frozen, cancelled=True))
            raise
        finally:
            # NOTE: We do NOT restore sys.stdout/sys.stderr here.
            # The ContextVarStream wrappers are transparent (fall through to original
            # when no buffer is set) and must persist for parallel async executions.

            # A capture scope leases the buffer: check the buffer it wraps.
            if capture_scope is not None:
                captured = capture_scope.stdout.buffer
                if isinstance(captured, SharedTextStream) and not captured.snapshot().complete:
                    from nooa.agentdoc._format_observation import record_truncation

                    record_truncation("capture.max_stdout")
                capture_scope.__exit__(None, None, None)
            # Reset parent agent context
            _parent_agent_var.reset(parent_token)
            # The one place a cell's stderr is finalized for every outcome, including the partial
            # result this frame appended for a cancelled cell.
            partial_results = getattr(execution_exception, "execution_results", None) or []
            for finished in (result, *partial_results[-1:]):
                if finished is not None and finished.stderr:
                    finished.stderr = _error_formatting.rewrite_never_awaited_warnings(
                        finished.stderr, self.agent
                    )
            # Call after_code_execution hook
            call_after_hook(
                "after_code_execution",
                hook_context,
                agent=self.agent,
                code=code,
                result=result,
                exception=result.error if result else execution_exception,
                execution_id=execution_id,
                tool_call_id=tool_call_id,  # LLM's tool call ID for trace correlation
            )

    async def execute_nested(
        self,
        strategy: Any,
        call: Any,
    ) -> Any:
        """Execute nested strategy within current generation session (RuntimeServices protocol).

        Use for composite strategies (Reflexion, PlanExecute) that wrap
        other strategies. Runs within the current session:
        - Inherits lock (won't deadlock)
        - Proper hook instrumentation
        - Events are shared

        Args:
            strategy: The nested GenerationStrategy to execute.
            call: The CurrentCall context.

        Returns:
            Result from the nested strategy.
        """
        from uuid import uuid4

        # Generate generation_id for nested strategy
        generation_id = str(uuid4())
        parent_generation_id = self._generation_id_stack[-1] if self._generation_id_stack else None
        # Push using copy-on-write semantics for parallel task safety
        _push_generation_id(generation_id)

        # Get strategy name for hooks
        strategy_name = getattr(strategy, "name", type(strategy).__name__)

        # Extract strategy config for tracing
        # Works for CodeActStrategy, PurePythonStrategy, PredictStrategy, ReflexionStrategy
        strategy_kwargs = {}
        if hasattr(strategy, "max_iterations"):
            strategy_kwargs["max_iterations"] = getattr(strategy, "max_iterations")  # noqa: B009
        if hasattr(strategy, "max_retries"):
            strategy_kwargs["max_retries"] = getattr(strategy, "max_retries")  # noqa: B009
        if hasattr(strategy, "max_reflections"):
            strategy_kwargs["max_reflections"] = getattr(strategy, "max_reflections")  # noqa: B009
        if hasattr(strategy, "prefill") and getattr(strategy, "prefill") is not None:  # noqa: B009
            strategy_kwargs["has_prefill"] = True

        llm_model_name = _current_llm_model_name_var.get()
        llm_selection_source = _current_llm_selection_source_var.get()
        llm_kwargs = {}
        if llm_model_name is not None:
            llm_kwargs["llm.model_name"] = llm_model_name
        if llm_selection_source is not None:
            llm_kwargs["llm.selection_source"] = llm_selection_source

        # Call generation hooks (skip for non-traceable strategies like TemplateStrategy)
        should_trace = strategy.traceable
        hook_context = None
        if should_trace:
            hook_context = call_before_hook(
                "before_generation",
                agent=self.agent,
                method_name=call.method_name,
                strategy=strategy_name,
                generation_id=generation_id,
                parent_generation_id=parent_generation_id,
                agent_call_id=self._agent_call_id,
                **llm_kwargs,
                **strategy_kwargs,  # Add strategy config parameters
            )

        result = None
        exception_caught = None

        # Start harness metrics + unifiedllm bridge (cleaned up in finally below)
        _hm_ctx = _harness_metrics_lifecycle(should_trace)
        _hm_ctx.__enter__()

        try:
            # Execute nested strategy directly (we're already in a generation session)
            result = await strategy.execute(self, call)
            return result
        except BaseException as e:
            exception_caught = e
            raise
        finally:
            # Pop generation_id from stack using copy-on-write semantics
            _pop_generation_id()

            # Flush harness metrics BEFORE after_generation ends the span —
            # otherwise get_current_span() no longer returns the generation
            # span and harness.* attributes are dropped.
            if exception_caught is not None:
                _hm_ctx.__exit__(
                    type(exception_caught),
                    exception_caught,
                    exception_caught.__traceback__,
                )
            else:
                _hm_ctx.__exit__(None, None, None)

            # Call after generation hook
            if should_trace:
                call_after_hook(
                    "after_generation",
                    hook_context,
                    agent=self.agent,
                    method_name=call.method_name,
                    result=result,
                    exception=exception_caught,
                    generation_id=generation_id,
                )

    def get_generation_id(self) -> str | None:
        """Get the current generation session ID (RuntimeServices protocol).

        Returns the innermost generation_id from the stack, or None if
        not in a generation session. Used for correlating events with
        their generation context.

        Returns:
            Current generation ID or None if not in a generation session.

        Note:
            Never raises exceptions - returns None for empty stack.
        """
        stack = self._generation_id_stack
        return stack[-1] if stack else None

    def get_parent_generation_id(self) -> str | None:
        """Get the parent generation session ID (RuntimeServices protocol).

        Returns the second-to-last generation_id from the stack, or None
        if this is the root generation or not in a generation session.

        Returns:
            Parent generation ID or None if root or not in a session.

        Note:
            Never raises exceptions - returns None for stack with <2 entries.
        """
        stack = self._generation_id_stack
        return stack[-2] if len(stack) > 1 else None

    # --- End RuntimeServices Protocol ---
    # Note: Nested ellipsis method calls work implicitly via _call_plan() + _in_generation_session.
    # execute_nested() is for composite strategies (Reflexion, PlanExecute) to run sub-strategies.

    def get_code(self, method_name: str) -> str | None:
        """
        Get code for a method.

        Returns the original method definition with ... body.

        Args:
            method_name: Name of the method to inspect

        Returns:
            Code as string, or None if method doesn't exist

        Example:
            agent = MyAgent()
            code = agent.runtime.get_code("my_method")
            print(code)  # Shows: async def my_method(self): ... with docstring
        """
        import inspect

        # Return original definition with ... body
        original = getattr(type(self.agent), method_name, None)
        if original is None:
            return None

        # Build original definition
        sig = inspect.signature(original)
        doc = inspect.getdoc(original) or ""
        is_async = inspect.iscoroutinefunction(original)

        lines = []
        async_str = "async " if is_async else ""
        lines.append(f"{async_str}def {method_name}{sig}:")

        if doc:
            lines.append('    """')
            for line in doc.split("\n"):
                lines.append(f"    {line}")
            lines.append('    """')

        lines.append("    ...")

        return "\n".join(lines)

    async def evaluate_expression(
        self,
        expr: str,
        extra_context: dict[str, Any] | None = None,
        error_mode: str = "show",
    ) -> Any:
        """
        Evaluate a Python expression with full runtime context.

        Can handle both sync and async expressions (automatically awaits coroutines).

        The runtime has access to all state needed for evaluation:
        - Agent instance (self)
        - REPL state (if available)
        - Execution results
        - Standard Python builtins
        - Extra context (e.g., method arguments)

        Args:
            expr: Python expression to evaluate
            extra_context: Additional variables to include in namespace
            error_mode: How to handle errors:
                - "show": Return error as string (default)
                - "silent": Return None on error
                - "raise": Raise the exception

        Returns:
            Evaluation result, or error representation based on error_mode

        Example:
            >>> await runtime.evaluate_expression("len(self.tools)")
            3
            >>> await runtime.evaluate_expression("strategy.method(runtime)")
            "Result..."
        """

        # Build evaluation namespace with all runtime context
        from nooa.agentdoc import doc, pformat

        namespace = {
            "self": self.agent,
            # agentdoc introspection (doc respects hidden fields)
            "doc": doc,
            "pformat": pformat,
            "methods": methods,
            "variables": variables,
            **(extra_context or {}),
        }

        # Include REPL locals if available
        try:
            repl = getattr(self.agent, "repl", None)
            if repl:
                repl_locals = getattr(repl, "_data", None)
                if isinstance(repl_locals, dict):
                    namespace.update(repl_locals)
        except Exception:
            pass

        # Include execution result if available
        if hasattr(self.agent, "_last_execution_result"):
            namespace["result"] = self.agent._last_execution_result

        # Evaluate the expression
        try:
            # Compile as async expression
            code = compile(f"async def __eval_expr(): return {expr}", "<string>", "exec")
            # exec needs namespace as globals so the function can access variables
            exec(code, namespace)
            result = await namespace["__eval_expr"]()

            # If result is still a coroutine, await it
            if inspect.iscoroutine(result):
                result = await result

            # Handle subprocess.CompletedProcess - extract useful output
            import subprocess

            if isinstance(result, subprocess.CompletedProcess):
                if isinstance(result.stdout, str) and result.stdout:
                    return result.stdout
                if isinstance(result.stderr, str) and result.stderr:
                    return result.stderr
                # returncode is int per typeshed, but mocks/edge cases may pass None
                returncode: int | None = cast(int | None, result.returncode)
                if returncode is not None:
                    return f"[exit code: {returncode}]"
                return "[command completed]"

            return result

        except Exception as e:
            if error_mode == "raise":
                raise
            elif error_mode == "show":
                from nooa.placeholders import bound_placeholder_text

                limit = self.truncation_config.placeholder_chars
                return f"{{ERROR: {bound_placeholder_text(str(e), limit)}}}"
            else:  # silent
                return None

    async def expand_variables(
        self,
        text: str,
        extra_context: dict[str, Any] | None = None,
        error_mode: str = "show",
        *,
        placeholder_chars: int | None | Literal["config"] = "config",
    ) -> str:
        """
        Expand {expression} placeholders in text using runtime context.

        Args:
            text: Text with {expression} placeholders
            extra_context: Additional variables for evaluation
            error_mode: How to handle errors ("show", "silent", "raise")
            placeholder_chars: Most characters one placeholder inserts
                (``None``: whole); ``"config"``: the agent's effective
                ``TruncationConfig.placeholder_chars``. The ``{ERROR: ...}``
                text of a failed expression always uses the config.

        Returns:
            Text with expressions evaluated and substituted

        Example:
            >>> await runtime.expand_variables("Found {len(self.tools)} tools")
            "Found 3 tools"
            >>> await runtime.expand_variables("Result: {result.stdout}")
            "Result: output text"
        """
        import string

        from nooa.placeholders import render_placeholder

        if not text or "{" not in text:
            return text
        prefill = self.truncation_config.prefill_format  # the agent's limits for values
        if placeholder_chars == "config":
            placeholder_chars = self.truncation_config.placeholder_chars

        # Use Python's built-in formatter to parse the template
        # This handles format specs, conversions (!r, !s, !a), and escaped braces
        formatter = string.Formatter()
        result_parts = []

        for literal_text, field_name, format_spec, conversion in formatter.parse(text):
            # Add literal text (includes escaped {{ as {)
            result_parts.append(literal_text)

            # If there's a field to replace
            if field_name is not None:
                # Evaluate the expression
                value = await self.evaluate_expression(field_name, extra_context, error_mode)

                # Handle silent mode errors
                if error_mode == "silent" and value is None:
                    # Keep original placeholder
                    placeholder = f"{{{field_name}"
                    if conversion:
                        placeholder += f"!{conversion}"
                    if format_spec:
                        placeholder += f":{format_spec}"
                    placeholder += "}"
                    result_parts.append(placeholder)
                    continue

                # The value as bounded text (nooa.placeholders): a
                # str whole up to the cut, any other value through the
                # snapshot; a conversion or format spec as written, then cut.
                if format_spec:
                    if conversion in ("r", "s", "a"):
                        # Converted before the format try: a failing repr/str/ascii
                        # raises in every mode, like {v!s} without a spec.
                        # The whole converted text: the spec applies to it, and
                        # render_placeholder cuts only its result, once.
                        value = formatter.convert_field(value, conversion)
                    try:
                        result_parts.append(
                            render_placeholder(
                                value,
                                None,
                                format_spec,
                                max_chars=placeholder_chars,
                                prefill=prefill,
                            )
                        )
                    except Exception:
                        if error_mode == "silent":
                            # Keep original placeholder on format error
                            placeholder = f"{{{field_name}"
                            if conversion:
                                placeholder += f"!{conversion}"
                            placeholder += f":{format_spec}}}"
                            result_parts.append(placeholder)
                        else:
                            result_parts.append(f"{{{field_name}:{format_spec} | FORMAT ERROR}}")
                else:
                    result_parts.append(
                        render_placeholder(
                            value, conversion, max_chars=placeholder_chars, prefill=prefill
                        )
                    )

        return "".join(result_parts)

    def list_methods(self) -> dict[str, dict[str, Any]]:
        """
        Get a complete listing of all methods on the agent.

        Returns a dict mapping method names to their metadata:
        - 'type': 'generator' | 'implemented' | 'generated'
        - 'ellipsis': True if ellipsis method | False otherwise
        - 'signature': Full signature string
        - 'docstring': First line of docstring
        - 'is_async': True if async method
        - 'strategy': GenerationStrategy if applicable
        - 'has_code': True if generated code is available

        Example:
            agent = MyAgent()
            methods = agent.runtime.list_methods()

            for name, info in methods.items():
                print(f"{name}: {info['type']} ({info['decorator']})")
        """
        import inspect

        methods_info = {}

        from nooa.agentdoc.visibility import is_hidden_method

        # Get all methods from the class
        for name in dir(type(self.agent)):
            if name.startswith("__"):
                continue

            attr = getattr(type(self.agent), name, None)
            if not callable(attr):
                continue

            # Skip properties and other descriptors
            # Note: property objects fail the callable() check above, so this
            # guard only fires for exotic descriptors that are callable.
            if isinstance(attr, property):
                continue

            # Skip hidden methods
            if is_hidden_method(attr):
                continue

            # Determine method type
            method_type = "implemented"
            decorator_type = None
            has_generated_code = False

            # Check if it's a generator method (has ... body)
            if hasattr(attr, "_needs_generation") and getattr(attr, "_needs_generation"):  # noqa: B009
                method_type = "generator"

            # Get decorator info
            if hasattr(attr, "_agent_decorator"):
                decorator_type = f"@{getattr(attr, '_agent_decorator')}"  # noqa: B009

            # Get signature
            try:
                sig = inspect.signature(attr)
                signature_str = f"{name}{sig}"
            except (ValueError, TypeError):
                signature_str = f"{name}(...)"

            # Get docstring (first line)
            doc = inspect.getdoc(attr) or ""
            doc_first_line = doc.split("\n")[0] if doc else ""

            # Get strategy
            strategy = getattr(attr, "_plan_strategy", None) or getattr(
                attr, "_signal_strategy", None
            )

            # Is async?
            is_async = inspect.iscoroutinefunction(attr)

            methods_info[name] = {
                "type": method_type,
                "decorator": decorator_type,
                "signature": signature_str,
                "docstring": doc_first_line,
                "is_async": is_async,
                "strategy": strategy,
                "has_code": has_generated_code,
            }

        return methods_info

    def print_methods(self) -> None:
        """
        Print a formatted listing of all agent methods.

        Groups methods by type and shows key information.
        Uses trace-view style formatting with │ for indentation.

        Example:
            agent = MyAgent()
            agent.runtime.print_methods()
        """
        methods = self.list_methods()

        # Group by type
        generators = {k: v for k, v in methods.items() if v["type"] == "generator"}
        implemented = {k: v for k, v in methods.items() if v["type"] == "implemented"}

        print(f"\n🎭 Agent Methods: {type(self.agent).__name__}")

        if generators:
            print("│ 🔮 Generator Methods")
            for _name, info in sorted(generators.items()):
                decorator = info["decorator"] or ""
                strategy = f"strategy={info['strategy'].name}" if info["strategy"] else ""
                if strategy:
                    decorator = f"{decorator}({strategy})"

                async_marker = "async " if info["is_async"] else ""
                signature = f"{async_marker}{info['signature']}"

                # Print with prefix (each line if multiline)
                for line in decorator.rstrip().split("\n"):
                    print(f"│ {line}")
                for line in signature.rstrip().split("\n"):
                    print(f"│ {line}")

                if info["docstring"]:
                    # Wrap long docstrings
                    doc = info["docstring"]
                    if len(doc) > 70:
                        doc = doc[:67] + "..."
                    print(f"│   → {doc}")

        if implemented:
            if generators:
                print("│")
            print("│ 📝 Implemented Methods")
            for _name, info in sorted(implemented.items()):
                decorator = info["decorator"] or ""
                if decorator:
                    for line in decorator.rstrip().split("\n"):
                        print(f"│ {line}")

                async_marker = "async " if info["is_async"] else ""
                signature = f"{async_marker}{info['signature']}"

                # Print with prefix (each line if multiline)
                for line in signature.rstrip().split("\n"):
                    print(f"│ {line}")

                if info["docstring"]:
                    # Wrap long docstrings
                    doc = info["docstring"]
                    if len(doc) > 70:
                        doc = doc[:67] + "..."
                    print(f"│   → {doc}")

        print(f"\nTotal: {len(generators)} generator, {len(implemented)} implemented\n")

    def _call_plan(
        self,
        method: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> "asyncio.Task[Any]":
        """
        Internal: Call an ellipsis method (returns immediately with asyncio.Task).

        Args:
            method: Method to call
            args: Positional arguments
            kwargs: Keyword arguments

        Returns:
            asyncio.Task that will resolve to the method result
        """
        method_name = method.__name__
        task_name = f"{self.agent.__class__.__name__}.{method_name}"

        # NOTE: agent_call_id is pushed/popped by the decorator (decorators.py/metaclass.py)
        # before/after calling _call_plan. The ContextVar is inherited by the task.
        async def _execute_with_event() -> Any:
            return await self._execute_task(method, args, kwargs)

        # Return asyncio.Task directly (caller decides when to await)
        return asyncio.create_task(_execute_with_event(), name=task_name)

    async def _execute_task(
        self,
        method: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """
        Execute a method call.

        Args:
            method: Method to call
            args: Positional arguments
            kwargs: Keyword arguments

        Returns:
            Method result
        """
        method_name = method.__name__

        # Check if method needs LLM generation
        base_method = getattr(method, "__func__", method)
        needs_generation = getattr(base_method, "_needs_generation", False)

        if needs_generation:
            # Check if we're already in a generation session (nested call)
            in_session = _in_generation_session.get()

            if in_session:
                # We're inside a generation session - execute inline without acquiring lock
                # This prevents deadlock when generated code calls other @strategy methods
                return await self._execute_with_generation(method, args, kwargs, method_name)
            else:
                # Get strategy to check requires_lock
                from nooa.strategies import GenerationStrategy as GenerationStrategyABC
                from nooa.strategies import get_default_strategy

                call_strategy = kwargs.get("_strategy")
                decorator_strategy = getattr(base_method, "_plan_strategy", None)
                strategy = call_strategy or decorator_strategy or get_default_strategy()

                # Only acquire lock if strategy requires it
                if isinstance(strategy, GenerationStrategyABC) and strategy.requires_lock:
                    self._ensure_generation_lock_on_current_loop()
                    async with self._generation_lock:
                        return await self._execute_with_generation(
                            method, args, kwargs, method_name
                        )
                else:
                    # Lock-free execution (Methodic-style concurrent strategies)
                    return await self._execute_with_generation(method, args, kwargs, method_name)
        else:
            # Method has implementation - call directly with context vars set.
            # These context vars (_current_agent_var / _current_runtime_var)
            # are consumed by nooa.util._context._current_agent() and
            # by child-agent runtime inheritance; they are set only on this
            # implemented-method path, not for LLM-generated code.
            from nooa.util._context import _current_agent_var, _current_runtime_var

            agent_token = _current_agent_var.set(self.agent)
            runtime_token = _current_runtime_var.set(self)

            try:
                # method is the unwrapped function f (decorator always passes f, not wrapper)
                return await method(self.agent, *args, **kwargs)
            finally:
                _current_agent_var.reset(agent_token)
                _current_runtime_var.reset(runtime_token)

    async def _execute_with_generation(
        self,
        method: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        method_name: str,
    ) -> Any:
        """Execute a method that needs LLM generation."""
        base_method = getattr(method, "__func__", method)
        try:
            user_params = inspect.signature(method).parameters
        except (TypeError, ValueError):
            user_params = {}
        has_user_llm_param = "llm" in user_params
        has_user_decision_model_param = "decision_model" in user_params

        # Extract framework parameters (don't pass to generated method)
        call_strategy = kwargs.pop("_strategy", None)
        call_llm = kwargs.pop("llm", _MISSING) if not has_user_llm_param else _MISSING
        call_decision_model = (
            kwargs.pop("decision_model", _MISSING)
            if not has_user_decision_model_param
            else _MISSING
        )
        call_session_locals = kwargs.pop("_session_locals", None)
        call_context_view = (
            kwargs.pop("context_view", _MISSING) if "context_view" not in user_params else _MISSING
        )

        # Get strategy with priority: call-level > decorator > default
        decorator_strategy = getattr(base_method, "_plan_strategy", None)

        # DEBUG: Log strategy retrieval for nested method debugging
        if logger.isEnabledFor(logging.DEBUG):
            has_plan_strategy = hasattr(base_method, "_plan_strategy")
            strategy_type = type(decorator_strategy).__name__ if decorator_strategy else "None"
            logger.debug(
                "[ACTOR] Strategy retrieval for %s: has_attr=%s, strategy=%s",
                method_name,
                has_plan_strategy,
                strategy_type,
            )

        # Two-level priority: call override > decorator > default fallback
        # Strategy can be: GenerationStrategy instance (new), enum (old), or None
        from nooa.strategies import GenerationStrategy as GenerationStrategyABC
        from nooa.strategies import get_default_strategy

        strategy = call_strategy or decorator_strategy or get_default_strategy()
        uses_decision_model = bool(
            isinstance(strategy, GenerationStrategyABC) and strategy.uses_decision_model
        )

        selected_context_view = self._select_context_view(
            method, call_context_view, strategy=strategy
        )

        # Resolve LLM client with priority: call-level > @strategy decorator > agent's default.
        # A call-level or @strategy(llm=...) value may be a callable resolved against
        # the agent instance; only invoke it when it would actually be used, so a
        # call-level override doesn't trigger someone else's resolver side effects.
        plan_llm = getattr(base_method, "_plan_llm", None)
        plan_decision_model = getattr(base_method, "_plan_decision_model", None)
        decision_model = None
        decision_model_selection_source: str | None = None
        if call_decision_model is not _MISSING and call_decision_model is not None:
            if not uses_decision_model:
                raise TypeError(
                    f"decision_model= applies only to DecideStrategy methods; "
                    f"'{method_name}' uses {type(strategy).__name__}."
                )
        if uses_decision_model:
            # Same precedence as llm=: call site, then decorator, then agent.
            if call_decision_model is not _MISSING and call_decision_model is not None:
                from nooa.decisions.resolution import resolve_method_decision_model

                decision_model = resolve_method_decision_model(
                    call_decision_model,
                    self.agent,
                    method_name,
                    origin="call argument decision_model=",
                )
                decision_model_selection_source = "call_site"
            elif plan_decision_model is not None:
                from nooa.decisions.resolution import resolve_method_decision_model

                decision_model = resolve_method_decision_model(
                    plan_decision_model,
                    self.agent,
                    method_name,
                )
                decision_model_selection_source = "method_decision_model"
            else:
                decision_model = getattr(self.agent, "_decision_model", None)
                if decision_model is not None:
                    decision_model_selection_source = "agent_decision_model"
            if decision_model is None:
                from nooa.decisions.types import DecisionModelRequiredError

                raise DecisionModelRequiredError(
                    f"'{method_name}' uses DecideStrategy but no decision model is "
                    "configured. Pass decision_model= on the agent, the @strategy "
                    "decorator, or the call."
                )
        if decision_model is not None:
            if not callable(getattr(decision_model, "adecide", None)):
                raise TypeError(
                    f"The decision_model for '{method_name}' must implement adecide(), got "
                    f"{type(decision_model).__name__}."
                )
            llm_client = getattr(self.agent, "_llm", None)
            llm_selection_source = "agent_default"
            decision_mode = "native"
            active_model_name = getattr(decision_model, "model", "") or ""
        elif call_llm is not _MISSING and call_llm is not None:
            from nooa.method_llm import resolve_method_llm

            # Call-site overrides accept the same spellings as the decorator
            # (client, alias string cached per instance, or callable resolved
            # against the agent), resolved by the same shared path. The origin
            # names the call site so a typo'd alias or a raising resolver
            # points at the caller's line, not the decorator's.
            llm_client = resolve_method_llm(
                call_llm,
                self.agent,
                method_name,
                origin="call argument llm=",
            )
            llm_selection_source = "call_site"
            decision_mode = None
            active_model_name = getattr(llm_client, "model", "") or ""
        elif plan_llm is not None:
            from nooa.method_llm import resolve_method_llm

            llm_client = resolve_method_llm(plan_llm, self.agent, method_name)
            llm_selection_source = "decorator"
            decision_mode = None
            active_model_name = getattr(llm_client, "model", "") or ""
        else:
            llm_client = getattr(self.agent, "_llm", None)
            llm_selection_source = "agent_default"
            decision_mode = None
            active_model_name = getattr(llm_client, "model", "") or ""
        if llm_client is None and decision_model is None:
            raise RuntimeError(
                f"No LLM client available for {method_name}. A decision-only agent "
                "can run only DecideStrategy methods; pass llm=... for other strategies."
                if getattr(self.agent, "_decision_model", None) is not None
                else f"No LLM client available for {method_name}"
            )
        if llm_client is not None and not callable(getattr(llm_client, "acall", None)):
            raise TypeError(
                f"The effective LLM for '{method_name}' is incompatible with "
                f"{type(strategy).__name__}: expected acall(), got "
                f"{type(llm_client).__name__}."
            )
        llm_model_name = getattr(llm_client, "model", "") or ""

        # Resolve truncation config: method-level @strategy(truncation=...) > agent-level
        method_truncation = getattr(base_method, "_strategy_truncation", None)
        resolved_truncation = self.agent._truncation.merge_with(method_truncation)
        # The same for other config models: @strategy(configs=...) > the agent's configs=.
        resolved_configs = layer_configs(
            getattr(self.agent, "_configs", None) or {},
            getattr(base_method, "_strategy_configs", None) or {},
        )

        # Mark that we're in a generation session
        # This allows nested ellipsis method calls to execute inline without deadlocking
        prev_in_session = _in_generation_session.get()
        _in_generation_session.set(True)

        # Generate generation_id for this session
        generation_id = str(uuid4())
        parent_generation_id = self._generation_id_stack[-1] if self._generation_id_stack else None
        # Push using copy-on-write semantics for parallel task safety
        _push_generation_id(generation_id)

        # Get strategy name for hooks
        strategy_name = getattr(strategy, "name", type(strategy).__name__)

        # Extract strategy config for tracing
        # Works for CodeActStrategy, PurePythonStrategy, PredictStrategy, ReflexionStrategy
        strategy_kwargs = {}
        if hasattr(strategy, "max_iterations"):
            strategy_kwargs["max_iterations"] = getattr(strategy, "max_iterations")  # noqa: B009
        if hasattr(strategy, "max_retries"):
            strategy_kwargs["max_retries"] = getattr(strategy, "max_retries")  # noqa: B009
        if hasattr(strategy, "max_reflections"):
            strategy_kwargs["max_reflections"] = getattr(strategy, "max_reflections")  # noqa: B009
        if hasattr(strategy, "prefill") and getattr(strategy, "prefill") is not None:  # noqa: B009
            strategy_kwargs["has_prefill"] = True

        # Call generation hooks (skip for non-traceable strategies like TemplateStrategy)
        should_trace = strategy.traceable if isinstance(strategy, GenerationStrategyABC) else True
        hook_context = None
        if uses_decision_model:
            model_attributes: dict[str, Any] = {"decision.mode": decision_mode}
            if decision_model is not None:
                model_attributes.update(
                    {
                        "decision.model_name": active_model_name,
                        "decision.selection_source": decision_model_selection_source,
                    }
                )
            else:
                model_attributes.update(
                    {
                        "llm.model_name": active_model_name,
                        "llm.selection_source": llm_selection_source,
                    }
                )
        else:
            model_attributes = {
                "llm.model_name": active_model_name,
                "llm.selection_source": llm_selection_source,
            }
        if should_trace:
            hook_context = call_before_hook(
                "before_generation",
                agent=self.agent,
                method_name=method_name,
                strategy=strategy_name,
                generation_id=generation_id,
                parent_generation_id=parent_generation_id,
                agent_call_id=self._agent_call_id,
                **model_attributes,
                **strategy_kwargs,  # Add strategy config parameters
            )

        result = None
        exception_caught = None

        # Start harness metrics + unifiedllm bridge (cleaned up in finally below)
        _hm_ctx = _harness_metrics_lifecycle(should_trace)
        _hm_ctx.__enter__()

        # Dispatch to appropriate executor based on strategy
        try:
            # NOTE: agent_call_id is pushed by the decorator (decorators.py/metaclass.py)
            # before calling _call_plan or _execute_task. We don't push here anymore.

            # Strategy must be a GenerationStrategy instance
            if isinstance(strategy, GenerationStrategyABC):
                # Use strategy's execute() method directly
                from nooa.strategies.current_call import CurrentCall, merge_call_arguments

                sig = inspect.signature(method)
                merged_kwargs = merge_call_arguments(sig, args, kwargs)

                # Expand {placeholders} in method docstring using call arguments
                raw_docstring = getattr(method, "__doc__", None)
                expanded_docstring = None
                if raw_docstring:
                    # Under this method's limits (its @strategy(truncation=...)),
                    # as everything else the call renders.
                    docstring_token = _current_truncation_config_var.set(resolved_truncation)
                    docstring_configs_token = _current_configs_var.set(resolved_configs)
                    docstring_owner_token = _current_config_owner_var.set(self.agent)
                    try:
                        expanded_docstring = await self.expand_variables(
                            raw_docstring, extra_context=merged_kwargs, error_mode="silent"
                        )
                    finally:
                        _current_config_owner_var.reset(docstring_owner_token)
                        _current_configs_var.reset(docstring_configs_token)
                        _current_truncation_config_var.reset(docstring_token)

                # The method wrapper assigns the call id, also under @no_trace.
                # Paths that bypass it on this agent (standalone functions) get
                # a fresh id. CodeAct stores its display-only Task event tag
                # separately on call.task_tag.
                dispatched = _generation_call_var.get()
                if dispatched is not None and dispatched[0] is self.agent.event_manager:
                    call_id = dispatched[1]
                else:
                    call_id = str(uuid4())
                enclosing_call = _current_call_var.get()

                # Snapshot inherited + local context before CurrentCall is built.
                parent_ctx = _decorator_context_var.get()
                own_ctx = getattr(getattr(method, "__func__", method), "_strategy_context", None)
                merged_ctx: dict[str, Any] | None = None
                if parent_ctx or own_ctx:
                    merged_ctx = {**(parent_ctx or {}), **(own_ctx or {})}

                # Use the shared builder so Annotated parameter specs reach
                # prefill rendering on agent calls as well as nested strategy calls.
                # Pass the call identity, expanded instructions and caller state at
                # construction; the invocation facts views read are added before
                # the call is published. Per-request facts (model, window, budget,
                # formatting, scoped context) are filled in by _prepare_context().
                call = dataclasses.replace(
                    CurrentCall.from_method(
                        method,
                        args=args,
                        kwargs=kwargs,
                        parent_id=enclosing_call.id if enclosing_call is not None else None,
                        call_id=call_id,
                        method_name=method_name,
                        docstring=expanded_docstring,
                        session_locals=call_session_locals,
                    ),
                    strategy=strategy,
                    _method=method,
                    _decorator_context=merged_ctx,
                )

                # Store current call context in context vars for RuntimeServices.generate()
                # Using context vars (not instance attrs) allows parallel nested calls
                call_token = _current_call_var.set(call)
                generation_call_token = _generation_call_var.set(
                    (self.agent.event_manager, call_id)
                )
                method_token = _current_method_var.set(method)
                llm_token = _current_llm_var.set(llm_client)
                decision_model_token = _current_decision_model_var.set(decision_model)
                llm_model_name_token = _current_llm_model_name_var.set(llm_model_name)
                llm_selection_source_token = _current_llm_selection_source_var.set(
                    llm_selection_source
                )
                truncation_token = _current_truncation_config_var.set(resolved_truncation)
                configs_token = _current_configs_var.set(resolved_configs)
                config_owner_token = _current_config_owner_var.set(self.agent)
                event_format_token = _current_event_format_var.set(
                    resolved_truncation.event_format.model_dump()
                )
                context_view_token = _current_context_view_var.set(selected_context_view)

                decorator_ctx_token = _decorator_context_var.set(merged_ctx)

                try:
                    # Set current strategy context var (_prepare_context reads it)
                    strategy_token = _current_strategy_var.set(strategy)

                    try:
                        result = await strategy.execute(self, call)
                        return result
                    finally:
                        _current_strategy_var.reset(strategy_token)
                finally:
                    # Restore previous context var values
                    _current_call_var.reset(call_token)
                    _generation_call_var.reset(generation_call_token)
                    _current_method_var.reset(method_token)
                    _current_llm_var.reset(llm_token)
                    _current_decision_model_var.reset(decision_model_token)
                    _current_llm_model_name_var.reset(llm_model_name_token)
                    _current_llm_selection_source_var.reset(llm_selection_source_token)
                    _current_truncation_config_var.reset(truncation_token)
                    _current_configs_var.reset(configs_token)
                    _current_config_owner_var.reset(config_owner_token)
                    _current_event_format_var.reset(event_format_token)
                    _current_context_view_var.reset(context_view_token)
                    _decorator_context_var.reset(decorator_ctx_token)
            else:
                raise TypeError(f"Expected GenerationStrategy instance, got {type(strategy)}")
        except BaseException as e:
            exception_caught = e
            raise
        finally:
            # NOTE: agent_call_id is popped by the decorator (decorators.py/metaclass.py)
            # after _call_plan or _execute_task returns. We don't pop here anymore.

            # Pop generation_id from stack using copy-on-write semantics
            _pop_generation_id()

            # Flush harness metrics BEFORE after_generation ends the span —
            # otherwise get_current_span() no longer returns the generation
            # span and harness.* attributes are dropped. Pass real exception
            # info so the context manager can chain correctly if its
            # teardown raises.
            if exception_caught is not None:
                _hm_ctx.__exit__(
                    type(exception_caught),
                    exception_caught,
                    exception_caught.__traceback__,
                )
            else:
                _hm_ctx.__exit__(None, None, None)

            # Call after generation hook
            decision_trace_attributes = self._decision_trace_attributes.pop(generation_id, {})
            if should_trace:
                call_after_hook(
                    "after_generation",
                    hook_context,
                    agent=self.agent,
                    method_name=method_name,
                    result=result,
                    exception=exception_caught,
                    generation_id=generation_id,
                    **decision_trace_attributes,
                )

            # Restore previous context variable value
            # (handles nested generation sessions correctly)
            _in_generation_session.set(prev_in_session)

    async def _prepare_context(
        self,
        method: Any,
        call_args: tuple[Any, ...] = (),
        call_kwargs: dict[str, Any] | None = None,
        *,
        llm_client: Any = None,
        limits: "ContextLimits | None" = None,
        context_budget: int | None = None,
        count_tokens: Callable[[str], int] | None = None,
    ) -> Any:
        """Snapshot call facts, resolve the view, and collect its ordered items.

        This is the one place per-request facts are resolved: the model and
        window come from the client and ``limits`` the request is sent with.
        Content selection and ordering belong entirely to the selected view.
        """
        from dataclasses import replace

        from nooa.context_view import collect_context_items
        from nooa.strategies.current_call import CurrentCall
        from nooa.unifiedllm.limits import context_limits_for

        call = _current_call_var.get()
        if call is None:
            try:
                base_call = CurrentCall.from_method(method, call_args, call_kwargs or {})
            except (OSError, TypeError):
                base_call = CurrentCall(
                    id=str(uuid4()),
                    method_name=getattr(method, "__name__", "generate"),
                    decorator="plan",
                    args=call_args,
                    kwargs=call_kwargs or {},
                )
        else:
            base_call = call

        base_method = getattr(method, "__func__", method)
        parent_context = _decorator_context_var.get()
        own_context = getattr(base_method, "_strategy_context", None)
        decorator_context = base_call.decorator_context
        if decorator_context is None and (parent_context or own_context):
            decorator_context = {**(parent_context or {}), **(own_context or {})}

        strategy = base_call.strategy or getattr(base_method, "_plan_strategy", None)
        strategy = strategy or _current_strategy_var.get()
        if strategy is None:
            from nooa.strategies import get_default_strategy

            strategy = get_default_strategy()
        if llm_client is None:
            llm_client = _current_llm_var.get() or getattr(self.agent, "_llm", None)
            if getattr(strategy, "uses_decision_model", False):
                llm_client = _current_decision_model_var.get()
        if limits is None:
            limits = context_limits_for(llm_client)
        strategy = strategy.context_strategy

        call = replace(
            base_call,
            agent=self.agent,
            strategy=strategy,
            model=getattr(llm_client, "model", None) or None,
            context_window=limits.context_window,
            context_budget=context_budget,
            _context_format=self.truncation_config.context_block_format,
            _context_token_counter=count_tokens,
            _method=method,
            _decorator_context=decorator_context,
            _scoped_context=_scoped_blocks_var.get(),
        )

        view = _current_context_view_var.get()
        if view is None:
            view = self._select_context_view(method, strategy=strategy)
        try:
            return await collect_context_items(view, self.agent, call)
        except ContextAssemblyError:
            raise
        except Exception as exc:
            raise ContextAssemblyError(
                f"{type(view).__name__}.assemble() failed: {type(exc).__name__}: {exc}"
            ) from exc

    def _update_context_limits(self, llm_client: Any, params: dict[str, Any]):
        """Refresh budgets before dynamic context is rendered or a call is sent."""
        from nooa.unifiedllm.limits import context_limits_for

        fallback = self.truncation_config.response_reserve_tokens
        limits = context_limits_for(llm_client, params, fallback_reserve=fallback)
        if self._last_context_stats is not None:
            self._last_context_stats = self._last_context_stats.model_copy(
                update={
                    "model_context_window": limits.context_window,
                    "reserved_output_tokens": limits.reserved_output_tokens,
                    "output_reserve_is_fallback": limits.reserve_is_fallback,
                }
            )
        return limits

    async def _build_messages(
        self,
        method: Any,
        call_args: tuple[Any, ...] = (),
        call_kwargs: dict[str, Any] | None = None,
        *,
        tools: list[Any] | None = None,
        max_output_tokens: int | None = None,
        request_params: dict[str, Any] | None = None,
        llm_client: Any = None,
    ) -> list[dict[str, Any] | LLMResponse | CacheBoundary]:
        """Build the messages for one LLM request (see ``_build_request``)."""
        request = await self._build_request(
            method,
            call_args,
            call_kwargs,
            tools=tools,
            max_output_tokens=max_output_tokens,
            request_params=request_params,
            llm_client=llm_client,
        )
        return request.messages

    async def _build_request(
        self,
        method: Any,
        call_args: tuple[Any, ...] = (),
        call_kwargs: dict[str, Any] | None = None,
        *,
        tools: list[Any] | None = None,
        max_output_tokens: int | None = None,
        request_params: dict[str, Any] | None = None,
        llm_client: Any = None,
    ) -> _BuiltRequest:
        """Build one LLM request: its messages and what they were built from.

        Calls _prepare_context() to gather and resolve all blocks,
        then render_context() to format them using the agent's configured
        block and provider formatters.

        ``tools`` is accepted for call-site compatibility. This method no
        longer performs full-payload pre-call token estimation; context stats
        stay as render_context fallback until provider usage is written after a
        successful call.

        UnifiedLLM resolves the effective output allowance from client settings,
        the selected reasoning level and ``request_params``. The usable window
        is ``context_window - reserve``. Only an unknown cap falls back to the
        truncation configuration's explicitly labelled planning reserve.
        ``max_output_tokens`` is retained for direct callers of this helper.
        """
        llm_client = llm_client if llm_client is not None else _current_llm_var.get()
        params = dict(request_params or {})
        if max_output_tokens is not None:
            params["max_tokens"] = max_output_tokens
        limits = self._update_context_limits(llm_client, params)
        hm = get_harness_metrics()
        tc = self.agent._truncation

        effective_context_limit = tc.max_context_tokens
        ctx_window = limits.context_window

        # Output-token reserve (see docstring). Per-call max_tokens is the
        # binding constraint when set; otherwise the configured planning
        # reserve.
        reserved_output = limits.reserved_output_tokens

        # Default (unconfigured) context budget: up to half the USABLE window
        # (model window minus the output reserve).
        if (
            effective_context_limit is None
            and ctx_window is not None
            and tc.response_reserve_tokens > 0
        ):
            usable_window = max(0, ctx_window - (reserved_output or 0))
            effective_context_limit = usable_window // 2

        # Token sizing for eviction uses the provider-calibrated chars→tokens
        # ratio (prompt_tokens / total_chars from the last response), not the
        # LLM's tokenizer. Every token number in the system is therefore
        # chars × the same ratio, anchored to real provider usage. No LLM
        # ``count_tokens`` method is required.
        ratio = self._tokens_per_char

        def count_tokens(text: str) -> int:
            # chars × ratio. No per-block floor: the budget is compared against
            # the SUM, so flooring each tiny block to ≥1 token would over-count
            # (and spuriously evict) agents with many small context blocks.
            return round(len(text) * ratio)

        with hm.timer("time_prepare_context"):
            blocks = await self._prepare_context(
                method,
                call_args,
                call_kwargs,
                llm_client=llm_client,
                limits=limits,
                context_budget=effective_context_limit,
                count_tokens=count_tokens,
            )
        try:
            with hm.timer("time_render_context"):
                result = render_context(
                    blocks,
                    block_formatter=self.agent.render_config.block_formatter,
                    provider_formatter=self.agent.render_config.provider_formatter,
                    context_format=tc.context_block_format,
                    event_format=tc.event_format,
                    event_format_resolver=self._event_format_for_event,
                    model_context_window=ctx_window,
                    reserved_output_tokens=reserved_output,
                )
        except ContextAssemblyError:
            raise
        except Exception as exc:
            from nooa.unifiedllm.errors import ReasoningReplayError

            if isinstance(exc, ReasoningReplayError):
                raise
            raise ContextAssemblyError(
                f"Rendering assembled context failed: {type(exc).__name__}: {exc}"
            ) from exc

        # ``render_context`` is a framework-agnostic leaf and does not touch the
        # runtime's metrics. The runtime owns ``HarnessMetrics``, so it
        # increments the eviction counter here from the count the renderer
        # reported via its stats (see issue #330).
        if result.stats.context_blocks_dropped and isinstance(hm, HarnessMetrics):
            hm.context_limits_blocks_evicted += result.stats.context_blocks_dropped

        # Publish the rendered message list to the tracing sideband so
        # the litellm journal callback can compress block bodies into a
        # content-addressed sideband and ship a hash-only skeleton on
        # the wire.  Pure tracing concern -- the runtime hands over its
        # ``RenderedMessage``s and is otherwise oblivious to
        # ``JournalPayload`` / ``block_hash`` / SHA-256.
        from nooa.tracing._journal_builder import (
            set_journal_payload_from_messages,
        )

        set_journal_payload_from_messages(result.messages)

        # Do not pre-call estimate the full request size here. The only exact
        # prompt token count is provider usage from a successful API response;
        # generate() writes that actual value back into _last_context_stats after
        # the call. Until then, keep render_context's local estimate as a fallback
        # for diagnostics and context-window error recovery.
        from nooa.context_blocks.events import ToolCallEvent

        request = _BuiltRequest(
            messages=result.output,
            event_ids=frozenset(item.id for item in blocks if isinstance(item, EventBase)),
            dynamic_context=_dynamic_context_trace_snapshot(tuple(blocks), result.messages),
            stats=result.stats.model_copy(
                update={
                    "max_context_tokens": effective_context_limit,
                    "output_reserve_is_fallback": limits.reserve_is_fallback,
                }
            ),
            request_chars=_request_chars(result.output, tools),
            events_chars=result.stats.events_chars
            + sum(_tool_call_chars(item) for item in blocks if isinstance(item, ToolCallEvent)),
        )
        # Mirrors of the latest request for agent.context_stats and recoveries.
        self._last_context_event_ids = request.event_ids
        self._last_context_stats = request.stats
        self._last_built_request = request
        self._last_prompt_tokens_actual = None
        return request
