# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenInference instrumentation for NVIDIA OO Agents.

Composable exporter architecture with exporter-agnostic session routing.

Usage::

    from openinference_instrumentation_nooa import enable_tracing, exporters

    # Zero-config: OTLP to local viewer, falls back to JSONL files
    enable_tracing()

    # Multiple exporters
    enable_tracing(exporters=[exporters.jsonl("./traces"), exporters.langfuse()])

    # JSONL only (no viewer required)
    enable_tracing(exporters=[exporters.jsonl()])

    # Compact portable file (OTLP spans + content-addressed message journal)
    enable_tracing(exporters=[exporters.journal_file("./traces")])
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator

from nooa._version import __version__
from nooa.tracing import exporters as exporters_mod

# NOTE: The old OTel-based ``AtifTrajectoryExporter`` was removed when ATIF
# export became event-subscriber-based; see
# ``nooa.atif.install_atif`` / ``atif_scope``.
from nooa.tracing._hooks_impl import (
    OpenInferenceHooks,
    agent_trace_name,
    end_active_spans,
    set_agent_trace_name,
)
from nooa.tracing._journal_api import journal_llm_call
from nooa.tracing._metadata import get_all_metadata
from nooa.tracing._otlp_file_exporter import OtlpJsonFileExporter
from nooa.tracing._otlp_http_exporter import OtlpJsonHttpExporter
from nooa.tracing._session import (
    get_session,
    get_span_attributes,
    session_scope,
    set_session,
    with_span_attributes,
)
from nooa.tracing._session_processor import SessionSpanProcessor
from nooa.tracing.context_diagnostics import context_diagnostics

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------

_enabled: bool = False
_provider: TracerProvider | None = None
_hooks: OpenInferenceHooks | None = None  # retained so we can re-register per-Task
_reconfigure_lock = threading.RLock()
_RECONFIGURE_TIMEOUT_MILLIS = 30_000
# Per execution context (thread / asyncio task), see quiet_trace_target().
_announce_target: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "nooa_tracing_announce_target", default=True
)


class _IsolatedIdGenerator(RandomIdGenerator):
    """Span/trace id generator backed by its own ``random.Random`` instance.

    OpenTelemetry's default ``RandomIdGenerator`` draws ids from the
    process-global ``random`` module. User code run via ``execute_python``
    routinely calls ``random.seed(...)`` (simulations, reproducible demos),
    which makes the global RNG deterministic — so two executions that reseed
    to the same state get handed *identical* span ids. The trace explorer then
    warns "Found N duplicate span_id(s) in trace" and may mis-attribute spans.

    Using a private RNG instance fully decouples id generation from whatever
    user code does to the global module.
    """

    def __init__(self) -> None:
        super().__init__()
        import secrets

        # SystemRandom (os.urandom-backed) is both cryptographically strong
        # and immune to global ``random.seed()`` — satisfies Ruff S311 for
        # security-sensitive trace ids while keeping the isolation guarantee.
        self._rng = secrets.SystemRandom()

    def generate_span_id(self) -> int:
        span_id = self._rng.getrandbits(64)
        while span_id == trace.INVALID_SPAN_ID:
            span_id = self._rng.getrandbits(64)
        return span_id

    def generate_trace_id(self) -> int:
        trace_id = self._rng.getrandbits(128)
        while trace_id == trace.INVALID_TRACE_ID:
            trace_id = self._rng.getrandbits(128)
        return trace_id


# True after a probe found the viewer unreachable (prevents repeated warnings)
_probe_failed: bool = False


# `exporters` is importable directly:
#   from openinference_instrumentation_nooa import exporters
exporters = exporters_mod


# ---------------------------------------------------------------------------
# Instrumentor
# ---------------------------------------------------------------------------


class NOOAInstrumentor:
    """OpenTelemetry instrumentor for NVIDIA OO Agents.

    Instruments nooa framework to emit OpenTelemetry spans with
    OpenInference semantic conventions.
    """

    def __init__(self):
        self._hooks: OpenInferenceHooks | None = None
        self._is_instrumented = False

    def instrument(self, **kwargs: Any) -> None:
        """Enable nooa instrumentation."""
        if self._is_instrumented:
            return

        tracer_provider = kwargs.get("tracer_provider") or trace.get_tracer_provider()
        tracer = tracer_provider.get_tracer(__name__, __version__)

        self._hooks = OpenInferenceHooks(tracer=tracer)

        from nooa.runtime.hooks import compose_hooks, get_hooks, set_hooks

        set_hooks(compose_hooks(get_hooks(), self._hooks))
        self._is_instrumented = True

    def uninstrument(self, **kwargs: Any) -> None:
        """Disable nooa instrumentation."""
        if not self._is_instrumented:
            return

        from nooa.runtime.hooks import (
            CompositeInstrumentationHooks,
            compose_hooks,
            get_hooks,
            set_hooks,
        )

        current = get_hooks()
        if current is self._hooks:
            set_hooks(None)
        elif isinstance(current, CompositeInstrumentationHooks):
            set_hooks(compose_hooks(*(hook for hook in current.hooks if hook is not self._hooks)))
        self._hooks = None
        self._is_instrumented = False


# Backwards-compatible public spelling retained for existing integrations.
NemoOOAgentsInstrumentor = NOOAInstrumentor


# ---------------------------------------------------------------------------
# Core entry point
# ---------------------------------------------------------------------------

# OtlpJsonFileExporter and ConsoleSpanExporter are truly local (in-process I/O),
# so SimpleSpanProcessor is appropriate.  OtlpJsonHttpExporter makes a network
# call (even to localhost) and must use BatchSpanProcessor so that:
#   1. Span exports are batched — far fewer HTTP POSTs under parallel load.
#   2. Exports happen on a background thread — the agent is never blocked.
#   3. BatchSpanProcessor has a built-in queue with drop detection.
_LOCAL_EXPORTER_TYPES: tuple[type, ...] = (
    OtlpJsonFileExporter,
    ConsoleSpanExporter,
)


def probe_otlp_endpoint(endpoint: str, timeout: float | None = None) -> bool:
    """Check whether the OTLP endpoint is reachable.

    Returns ``True`` if the server responds (any HTTP status), ``False`` on
    connection refused or timeout.

    *timeout* defaults to the ``OTLP_PROBE_TIMEOUT`` env var (seconds) if set,
    otherwise **2.0 s**.

    Uses GET /api/eval/health instead of POSTing to the traces endpoint so we
    don't accidentally create ``unknown_*`` sessions in the viewer's store.

    Useful for external callers (e.g. the Harbor runner) that need to decide
    whether to send traces live vs. fall back to file export.
    """
    return _probe(endpoint, timeout) == "up"


_HTTPS_ONLY_REPLIES = (
    "client sent an http request to an https server",  # Go net/http
    "the plain http request was sent to https port",  # nginx
)
"""What servers answer (with 400) to plain HTTP on an HTTPS-only port."""


def _probe(endpoint: str, timeout: float | None) -> Literal["up", "https_only", "down"]:
    """Probe the viewer's health URL once: up, down, or answering "use HTTPS"."""
    if timeout is None:
        raw = os.getenv("OTLP_PROBE_TIMEOUT", "2.0")
        try:
            timeout = float(raw)
        except (ValueError, TypeError):
            timeout = 2.0
    base = endpoint.rstrip("/").removesuffix("/v1/traces").removesuffix("/v1")
    health_url = f"{base}/api/eval/health"
    try:
        from nooa.tracing._viewer_auth import apply_viewer_auth

        req = urllib.request.Request(health_url, headers=apply_viewer_auth({}), method="GET")
        with urllib.request.urlopen(req, timeout=timeout):
            pass
        return "up"
    except urllib.error.HTTPError as exc:
        # A plain-HTTP request to an HTTPS-only server gets a 400 saying so;
        # every export would fail the same way. Any other error means the
        # server is up.
        return "https_only" if _is_https_only_reply(exc) else "up"
    except Exception:
        return "down"


def _is_https_only_reply(exc: urllib.error.HTTPError) -> bool:
    if exc.code != 400:
        return False
    try:
        body = exc.read(512).decode("utf-8", "replace").lower()
    except Exception:
        return False
    return any(reply in body for reply in _HTTPS_ONLY_REPLIES)


def resolve_otlp_endpoint(endpoint: str, timeout: float | None = None) -> str | None:
    """The endpoint to export to: ``endpoint`` if reachable, else its https
    twin when the server only speaks HTTPS, else ``None``.

    A configured ``http://host:port`` for a viewer that serves HTTPS on that
    port is a common misconfiguration; the health probe tells the two apart.
    The https twin is probed only when the server answered that it speaks
    HTTPS only, so an endpoint with nothing listening costs one probe. The
    upgrade is logged as one warning naming the configured ``http://``
    endpoint and the ``https://`` endpoint used instead.
    """
    state = _probe(endpoint, timeout)
    if state == "up":
        return endpoint
    if state == "https_only" and endpoint.startswith("http://"):
        upgraded = "https://" + endpoint[len("http://") :]
        if _probe(upgraded, timeout) == "up":
            logger.warning(
                "OTLP endpoint %s answers only over HTTPS; exporting to %s instead.",
                endpoint,
                upgraded,
            )
            return upgraded
    return None


def enable_tracing(
    exporters: list[SpanExporter] | None = None,
    *,
    experiment: str | None = None,
    extra_resource_attrs: dict[str, Any] | None = None,
) -> None:
    """Configure tracing with one or more exporters.

    **Reconfigure behaviour:** When called with explicit *exporters* on an
    already-enabled provider, the old exporter processors are shut down and
    **replaced** by the new ones. Pass fresh exporter instances; reusing one
    that is currently active is rejected before the old configuration is
    retired. Preparation or preflight failure preserves the old destination.
    If retirement fails after the atomic switch, the new exporters remain
    active and the exception includes a note explaining that state.
    The ``SessionSpanProcessor`` and
    instrumentation hooks are preserved.  This lets the auto-probe set up a
    default exporter at import time which is then cleanly replaced when the
    eval pipeline (or user code) specifies the real target.

    When called with ``exporters=None`` after tracing is already enabled the
    call is a no-op — the auto-probe runs at most once.

    When called with no *exporters* argument the default behaviour is:

    1. Probe the local OTLP endpoint (``localhost:5001``).
    2. If reachable → send spans via OTLP HTTP to the viewer.
    3. If unreachable → print a warning and disable tracing entirely.

    A log message is printed in both cases so you always know where traces go.

    Args:
        exporters: List of :class:`SpanExporter` instances.  When ``None`` the
            fallback logic described above is used.
        experiment: Optional experiment name for grouping traces.  Added as a
            resource attribute.  Defaults to ``TRACE_EXPERIMENT`` env var.
        extra_resource_attrs: Optional dict of additional resource attributes
            stored with traces (e.g. ``{"eval.model": "gpt-4o"}``).
    """
    global _enabled, _provider, _probe_failed, _hooks

    # --- Fast paths for no-arg (auto-probe) calls --------------------------
    if exporters is None:
        if _enabled and _provider is not None:
            register_hooks_in_current_context()
            return
        if _probe_failed:
            return
        exporters = _default_exporters()
        if exporters is None:
            return

    # --- Already enabled: replace exporters on existing provider -----------
    if _enabled and _provider is not None:
        _replace_exporters(_provider, exporters)
        _print_trace_target(exporters, experiment or os.getenv("TRACE_EXPERIMENT"))
        # Re-register hooks in the current async context.
        # Hooks are stored in a ContextVar; loop.run_until_complete() creates a fresh
        # Task context from the calling thread each time, so hooks set in a previous
        # Task are invisible here.  Without this, task 2+ in a persistent subprocess
        # worker have no hooks → no AGENT/GENERATION spans.
        register_hooks_in_current_context()
        return

    # --- First-time setup --------------------------------------------------
    # Metadata
    metadata = get_all_metadata()

    # Experiment name (optional)
    experiment = experiment or os.getenv("TRACE_EXPERIMENT")
    if experiment:
        metadata["experiment"] = experiment

    # Merge extra resource attributes
    if extra_resource_attrs:
        for k, v in extra_resource_attrs.items():
            if v is not None:
                metadata[k] = v

    resource = Resource(attributes=metadata)

    # Create or reuse TracerProvider
    existing_provider = trace.get_tracer_provider()

    if isinstance(existing_provider, TracerProvider):
        tracer_provider = existing_provider
    else:
        tracer_provider = TracerProvider(
            resource=resource,
            # User code run via execute_python may call random.seed(); OTel's
            # default id generator draws from the global random module, so a
            # private-RNG generator keeps span ids unique regardless.
            id_generator=_IsolatedIdGenerator(),
            # No attribute cap. LiteLLM's instrumentor emits one attribute
            # per message in the conversation history
            # (``llm.input_messages.N.message.role`` / ``.content`` /
            # ``.tool_call_id`` / …). A long conversation overflows any
            # finite cap and OTel SDK's ``BoundedAttributes`` evicts the
            # OLDEST entries FIFO — which is exactly where ``session.id``
            # lives (stamped by :class:`SessionSpanProcessor.on_start`
            # *before* LiteLLM adds anything else). Evicted ``session.id``
            # → span exports with no session → viewer buckets it as
            # ``unknown_*``. The OTLP exporter already handles multi-MB
            # spans, so drop the cap.
            span_limits=SpanLimits(max_span_attributes=SpanLimits.UNSET),
        )
        trace.set_tracer_provider(tracer_provider)

    # Session processor first -- stamps session.id on span attrs before export
    tracer_provider.add_span_processor(SessionSpanProcessor())

    # Add one processor per exporter
    _add_exporters(tracer_provider, exporters)

    # Default session ID so spans always have one
    default_session = datetime.now(UTC).strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
    set_session(default_session)

    # Store provider for flush/shutdown
    _provider = tracer_provider

    # Instrument nooa hooks; capture the instance for re-registration
    # in future asyncio task contexts (see register_hooks_in_current_context).
    with contextlib.suppress(ImportError):
        instrumentor = NOOAInstrumentor()
        instrumentor.instrument(tracer_provider=tracer_provider)
        _hooks = instrumentor._hooks
        assert _hooks is not None, "NOOAInstrumentor.instrument() should have called set_hooks()"

    # Instrument litellm if available
    _instrument_litellm(tracer_provider)

    # Print trace target
    _print_trace_target(exporters, experiment)

    _enabled = True


def register_hooks_in_current_context() -> None:
    """Install the tracing hooks in the current context, if tracing is enabled.

    Hooks live in a ContextVar, so a context created without copying the
    one that ran :func:`enable_tracing` (a fresh ``contextvars.Context()``,
    a thread started without ``copy_context()``, or an asyncio Task copied
    from a context that never had them) runs agents with no hooks and emits
    no AGENT/GENERATION spans. A host that runs agents that way calls this
    at the start of each such context. It composes with any hooks already
    set there, is a no-op when tracing is off, and is safe to call twice.

    Details of the case it was written for:

    Hooks are stored in a ContextVar (``_instrumentation_hooks_var``).  When
    the eval pipeline uses a persistent subprocess worker, each task is run via
    ``loop.run_until_complete(run_task(...))``, which creates a **new** asyncio
    Task whose context is copied from the calling (main) thread.  The main
    thread never has hooks registered, so every task-2+ Task inherits
    ``hooks = None``.  Without this call, no AGENT/GENERATION spans are emitted
    for any task after the first.
    """
    if _hooks is None:
        return
    with contextlib.suppress(ImportError):
        from nooa.runtime.hooks import compose_hooks, get_hooks, set_hooks

        set_hooks(compose_hooks(get_hooks(), _hooks))


def capture_trace_context() -> Any:
    """The current OTel context, to hand to work that runs in a fresh context.

    It carries the trace session (``session.id``), any context span
    attributes and the current span, which is the span of the call that
    asks for it, so work started there nests under that call, as a
    sub-agent method call does:

    - in an agent method called from generated code (e.g. ``delegate()``
      run from a cell), that method's span;
    - in generated code itself (a ``code_execution`` span is active in this
      task and its agent's method is the current call), that cell's span.

    Method spans live in the hooks' active-span registry rather than the
    OTel context, so they are looked up there by the current call id. Pass
    the result to :func:`attach_trace_context` in the other context.
    """
    from opentelemetry import context as otel_context

    from nooa.runtime.context_vars import _get_agent_call_stack
    from nooa.tracing._hooks_impl import _current_code_execution, _get_active_spans

    captured = otel_context.get_current()
    stack = _get_agent_call_stack()
    call_id = stack[-1] if stack else None
    active = _current_code_execution.get()
    span = None
    if active is not None and (call_id is None or active[1] == call_id):
        span = active[0]  # the cell is the innermost call
    elif call_id is not None:
        span = _get_active_spans().get(call_id)
        # No registry entry (e.g. a method resumed in another task): its span
        # may still be the current OTel span (``activate_agent_call``), so keep
        # that; only without a valid current span fall back to the cell.
        if (
            span is None
            and active is not None
            and not trace.get_current_span(captured).get_span_context().is_valid
        ):
            span = active[0]
    if span is not None:
        captured = trace.set_span_in_context(span, captured)
    return captured


def attach_trace_context(captured: Any, attributes: dict[str, Any] | None = None) -> None:
    """Continue a captured trace in the current context (e.g. a fresh ``contextvars.Context``).

    Attaches ``captured`` (from :func:`capture_trace_context`), plus extra
    span ``attributes`` stamped on every span started here, and registers
    the tracing hooks (:func:`register_hooks_in_current_context`). Like
    :func:`set_session`, the attach token is not kept: the value holds for
    the rest of this context. Copies only OTel state; nothing else of the
    capturing context. Harmless when tracing is off.
    """
    from opentelemetry import context as otel_context

    if attributes:
        captured = with_span_attributes(attributes, captured)
    otel_context.attach(captured)
    register_hooks_in_current_context()


def _prepare_exporters(exporters: list[SpanExporter], prepared: list[Any]) -> None:
    """Construct every processor off-provider before publishing any of them."""
    from nooa.tracing._secret_scrubber import SecretScrubSpanProcessor

    for exp in exporters:
        if isinstance(exp, _LOCAL_EXPORTER_TYPES) or getattr(exp, "synchronous", False):
            inner = SimpleSpanProcessor(exp)
        else:
            inner = BatchSpanProcessor(
                exp,
                schedule_delay_millis=1000,
                max_queue_size=8192,
            )
        prepared.append(SecretScrubSpanProcessor(inner))


def _release_candidates(
    exporters: list[SpanExporter], prepared: list[Any], active: set[int]
) -> None:
    """Stop staged worker threads and revoke only uncommitted destinations."""
    staged = {id(_span_exporter(proc)): proc for proc in prepared}
    for key, exp in {id(exp): exp for exp in exporters}.items():
        if key not in active:
            with contextlib.suppress(Exception):
                staged.get(key, exp).shutdown()


def _add_exporters(provider: TracerProvider, exporters: list[SpanExporter]) -> None:
    """Attach a complete set of secret-scrubbed processors atomically.

    Local and explicitly synchronous exporters use SimpleSpanProcessor;
    others use BatchSpanProcessor. Construction failure leaves the provider
    unchanged and releases all candidate destinations and worker threads.
    """
    from nooa.tracing._dispatch_gate import dispatch_gate

    with _reconfigure_lock:
        multi = provider._active_span_processor
        dispatch_gate(multi, _reconfigure_lock)
        prepared: list[Any] = []
        active = {id(_span_exporter(proc)) for proc in multi._span_processors}
        try:
            _prepare_exporters(exporters, prepared)
        except BaseException:
            _release_candidates(exporters, prepared, active)
            raise
        with multi._lock:
            multi._span_processors += tuple(prepared)


def _replace_exporters(provider: TracerProvider, exporters: list[SpanExporter]) -> None:
    """Drain before commit; never roll back to a processor being shut down.

    Preparation and preflight failures keep the old destinations active.
    After atomic publication, a retirement failure is reported but the new
    destinations remain active; failed exporter cleanup is retried separately.
    """
    from nooa.tracing._dispatch_gate import dispatch_gate

    with _reconfigure_lock:
        multi = provider._active_span_processor
        gate = dispatch_gate(multi, _reconfigure_lock)
        old = tuple(multi._span_processors)
        active = {id(_span_exporter(proc)) for proc in (*old, *gate.retired)}
        prepared: list[Any] = []
        committed = False
        try:
            if any(id(exp) in active for exp in exporters):
                raise ValueError(
                    "Cannot reuse an active span exporter during tracing reconfiguration; "
                    "pass a fresh exporter instance"
                )
            if len({id(exp) for exp in exporters}) != len(exporters):
                raise ValueError("Pass a distinct fresh exporter instance for each destination")
            if any(getattr(exp, "is_shutdown", False) is True for exp in exporters):
                raise ValueError(
                    "Cannot install a shut down exporter; pass a fresh exporter instance"
                )
            _prepare_exporters(exporters, prepared)
            gate.retry_retired()
            retiring = [proc for proc in old if not isinstance(proc, SessionSpanProcessor)]
            keep = tuple(proc for proc in old if isinstance(proc, SessionSpanProcessor))

            with gate.quiesce(_RECONFIGURE_TIMEOUT_MILLIS / 1000):
                # The dispatcher no longer admits spans into either simple
                # exporters or adopted batch queues while preflight drains.
                for proc in retiring:
                    inner = getattr(proc, "inner", proc)
                    if isinstance(inner, BatchSpanProcessor):
                        _flush_before_file_handoff(proc)

                with contextlib.ExitStack() as handoff:
                    reserved = set()
                    for proc in retiring:
                        exporter = _span_exporter(proc)
                        inner = getattr(proc, "inner", proc)
                        if (
                            isinstance(exporter, OtlpJsonFileExporter)
                            and not isinstance(inner, BatchSpanProcessor)
                            and id(exporter) not in reserved
                        ):
                            handoff.enter_context(exporter.pause())
                            reserved.add(id(exporter))

                    # Commit before the first terminal SDK shutdown flag is
                    # set. Waiting spans see this entire tuple when released,
                    # even if an old exporter's shutdown subsequently fails.
                    with multi._lock:
                        if multi._span_processors is not old:
                            raise RuntimeError(
                                "Span processors changed during tracing reconfiguration; "
                                "retry with fresh exporters"
                            )
                        multi._span_processors = keep + tuple(prepared)
                    committed = True
                    failures = []
                    for proc in retiring:
                        try:
                            proc.shutdown()
                        except BaseException as exc:
                            gate.retired.append(proc)
                            failures.append(exc)
                    if failures:
                        failures[0].add_note(
                            "The replacement exporters are active. Retired exporter cleanup "
                            "failed and will be retried on reconfiguration or shutdown."
                        )
                        raise failures[0]
        except BaseException:
            if not committed:
                _release_candidates(exporters, prepared, active)
            raise


def _flush_before_file_handoff(processor: Any) -> None:
    """Bound SDK flush implementations that ignore their timeout argument."""
    done = threading.Event()
    failures: list[BaseException] = []

    def flush() -> None:
        try:
            if not processor.force_flush(_RECONFIGURE_TIMEOUT_MILLIS):
                raise TimeoutError("File span processor could not flush before reconfiguration")
        except BaseException as exc:
            failures.append(exc)
        finally:
            done.set()

    # An unsuccessful flush continues on the original, still-active exporter.
    # A daemon avoids making a stuck filesystem block interpreter shutdown.
    threading.Thread(target=flush, name="trace-file-handoff", daemon=True).start()
    if not done.wait(_RECONFIGURE_TIMEOUT_MILLIS / 1000):
        raise TimeoutError(
            "Timed out flushing file spans; tracing reconfiguration was not completed"
        )
    if failures:
        raise failures[0]


def _span_exporter(processor: Any) -> SpanExporter | None:
    """Return the exporter wrapped by our scrubber and SDK processor, if any."""
    inner = getattr(processor, "inner", processor)
    return getattr(inner, "span_exporter", None)


def _default_exporters() -> list[SpanExporter] | None:
    """Select default exporters: OTLP if viewer is running, else silently disable.

    When ``OTLP_ENDPOINT`` is explicitly set the user opted in — warn on failure.
    When using the default endpoint, stay silent so tracing is invisible until
    ``nooa start-dev`` is running.
    """
    global _probe_failed

    explicit_endpoint = os.getenv("OTLP_ENDPOINT")
    endpoint = explicit_endpoint or "http://localhost:5001/v1/traces"

    resolved = resolve_otlp_endpoint(endpoint)
    if resolved is not None:
        return [exporters_mod.journal(endpoint=resolved)]

    _probe_failed = True

    if explicit_endpoint is not None:
        print(
            f"OTLP_ENDPOINT ({endpoint}) is not reachable — tracing disabled.",
            file=sys.stderr,
        )

    return None


def _instrument_litellm(tracer_provider: TracerProvider) -> None:
    """Instrument LiteLLM with the OpenInference auto-instrumentor.

    Required dep: ``openinference-instrumentation-litellm`` is what stamps
    ``llm.input_messages.*`` / ``llm.output_messages.*`` onto LLM spans
    at the source.  Without it, file exports silently lack message
    content (the wire-strip-and-reconstruct path on the viewer side
    can't recover what was never produced).  Listed in
    ``pyproject.toml::project.dependencies`` so install failures surface
    here rather than as missing message attrs at runtime.
    """
    from openinference.instrumentation.litellm import LiteLLMInstrumentor

    from nooa.tracing._litellm_patch import apply_litellm_patch

    LiteLLMInstrumentor().instrument(tracer_provider=tracer_provider)
    apply_litellm_patch()


def _describe_exporter(exp: SpanExporter) -> str:
    """Return a human-readable description of an exporter."""
    describe = getattr(exp, "describe", None)
    if describe is not None:
        return describe()
    return type(exp).__name__


@contextlib.contextmanager
def quiet_trace_target() -> Iterator[None]:
    """Do not print the "OTel tracing enabled" line while inside this block.

    Tracing itself is unchanged: it is still enabled and exported as usual. For
    full-screen or step-by-step terminal output (e.g. ``nooa connect``) where
    that line would land in the middle of the display.
    """
    token = _announce_target.set(False)
    try:
        yield
    finally:
        _announce_target.reset(token)


def _print_trace_target(exporters: list[SpanExporter], experiment: str | None) -> None:
    """Print where traces are being sent (unless inside ``quiet_trace_target``)."""
    if not _announce_target.get():
        return
    session_id = get_session()
    descriptions: list[str] = []
    has_file_exporter = False
    for exp in exporters:
        if isinstance(exp, OtlpJsonFileExporter):
            has_file_exporter = True
            descriptions.append(exp.describe(session_id))
        else:
            descriptions.append(_describe_exporter(exp))

    suffix = f" (experiment={experiment})" if experiment else ""
    print(f"OTel tracing enabled: {', '.join(descriptions)}{suffix}")

    if has_file_exporter and len(exporters) == 1:
        print("  Tip: Run `nooa start-dev` to launch the trace viewer for interactive exploration.")


# ---------------------------------------------------------------------------
# Lifecycle helpers
# ---------------------------------------------------------------------------


def emit_status(message: str, attributes: dict[str, Any] | None = None) -> None:
    """Emit a status event to the current active trace span.

    This is useful for exposing framework state (e.g., 'Thinking...', 'Parsing')
    to trace viewers and external consumers.
    """
    span = trace.get_current_span()
    if span.is_recording():
        span.add_event("status_update", attributes={**(attributes or {}), "message": message})


def flush_traces(timeout_millis: int = 30000) -> None:
    """Force-flush all pending spans across all exporters."""
    if _provider:
        _provider.force_flush(timeout_millis)


def shutdown_traces() -> None:
    """Graceful shutdown: flush pending spans + release resources."""
    if _provider:
        _provider.force_flush()
        _provider.shutdown()


# ---------------------------------------------------------------------------
# Public exports
# ---------------------------------------------------------------------------

__all__ = [
    "NOOAInstrumentor",
    "NemoOOAgentsInstrumentor",
    "OtlpJsonFileExporter",
    "OtlpJsonHttpExporter",
    "enable_tracing",
    "context_diagnostics",
    "end_active_spans",
    "exporters",
    "journal_llm_call",
    "probe_otlp_endpoint",
    "quiet_trace_target",
    "register_hooks_in_current_context",
    "capture_trace_context",
    "agent_trace_name",
    "set_agent_trace_name",
    "attach_trace_context",
    "get_span_attributes",
    "with_span_attributes",
    "resolve_otlp_endpoint",
    "set_session",
    "session_scope",
    "get_session",
    "emit_status",
    "flush_traces",
    "shutdown_traces",
]
