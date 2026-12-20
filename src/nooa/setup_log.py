# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What happened while an agent was set up, reported through one named logger.

Setting up an agent takes many small decisions that are invisible afterwards: a skill that
was skipped because its name was taken, a tool that got another name, a server that was
connected. Code that takes such a decision reports it with :func:`setup_event`, which logs
to the logger ``nooa.setup``. A host that wants the report for one run (a benchmark worker
writes it into the run's result) wraps the set-up in :func:`collect_setup`.

Every event has the same few fields, so runs can be searched by them:

``step``
    What kind of step it was, as a short fixed word: ``skill``, ``tool``, ``mcp_server``,
    ``constructor`` and so on.
``item``
    The thing the step was about: a skill's name, a server's name, an argument's name.
``outcome``
    What was done, as a short fixed word. By convention: ``loaded``, ``bound``, ``connected``
    and ``given`` for the normal case; ``skipped``, ``renamed``, ``replaced`` and ``fallback``
    for a decision a reader must know about.
``detail``
    One short sentence for a human: the reason, or the new name.

The normal case is logged at ``INFO``, a decision a reader must know about at ``WARNING``.
The logger propagates subject to host logging policy. Event fields are published verbatim
(up to preview limits), not redacted: supply artifact-safe identifiers and reasons only.

The collector belongs to the context it was started in (a context variable). asyncio tasks
started inside it inherit it. Use :func:`with_setup_collector` to carry only the collector
into a synchronous factory called in a fresh context. Two set-ups in one process therefore
keep their events apart.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Lock

from nooa.config import TruncationConfig, effective
from nooa.snapshot import cut, render_output

__all__ = ["SETUP_LOGGER_NAME", "collect_setup", "setup_event", "with_setup_collector"]

SETUP_LOGGER_NAME = "nooa.setup"

_logger = logging.getLogger(SETUP_LOGGER_NAME)


class _Collector:
    def __init__(self) -> None:
        self.events: list[dict[str, str]] = []
        self.lock = Lock()  # copied contexts may append from other threads
        self.closed = False

    def append(self, event: dict[str, str], limit: int) -> None:
        with self.lock:
            if self.closed:
                return
            if len(self.events) < limit:
                self.events.append(event)
            else:
                self.events.append(
                    {
                        "step": "setup_log",
                        "item": "events",
                        "outcome": "cut",
                        "level": "warning",
                        "detail": "remaining events not collected",
                    }
                )
                self.closed = True


_collector: ContextVar[_Collector | None] = ContextVar("nooa_setup_collector", default=None)


def _short(value: str, chars: int) -> str:
    text = " ".join(value.split())
    return render_output(cut(text, head=chars, tail=0)).replace("\n", " ")


def setup_event(
    step: str,
    item: str,
    outcome: str,
    *,
    detail: str | None = None,
    level: int = logging.INFO,
) -> None:
    """Report one decision taken while an agent was set up.

    ``step`` and ``outcome`` are short fixed words and ``item`` names the thing (see the
    module text). ``detail`` is one short sentence. ``level`` is ``logging.INFO`` for the
    normal case and ``logging.WARNING`` for a skip, a rename, a replacement or a fallback.

    The line goes to the logger ``nooa.setup`` and, inside :func:`collect_setup`, into the
    collected report. Values are put on one line and cut to a few hundred characters: a
    report names things, it does not carry their content.
    """
    collector = _collector.get()
    if collector is None and not _logger.isEnabledFor(level):
        return
    config = effective(TruncationConfig)
    event = {
        "step": _short(step, config.setup_field_chars),
        "item": _short(item, config.setup_field_chars),
        "outcome": _short(outcome, config.setup_field_chars),
        "level": logging.getLevelName(level).lower(),
    }
    if detail:
        event["detail"] = _short(detail, config.setup_field_chars)
    if collector is not None:
        collector.append(event, config.setup_report_events)
    message = "%s %s: %s" + (" (%s)" if detail else "")
    arguments = (event["step"], event["item"], event["outcome"]) + (
        (event["detail"],) if detail else ()
    )
    try:
        _logger.log(level, message, *arguments, extra={"setup_event": event.copy()})
    except Exception:
        # A host filter or handler can raise. Optional logging must not turn an
        # installed skill/tool into a failed binding; the report already has it.
        pass


def with_setup_collector[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Wrap a synchronous factory to collect into the current report when called elsewhere.

    Carry only the collector, not other context variables from the host. Its normal
    lifetime still applies: calls after the collection block exits cannot append.
    """
    collector = _collector.get()

    @wraps(func)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        token = _collector.set(collector)
        try:
            return func(*args, **kwargs)
        finally:
            _collector.reset(token)

    return wrapped


@contextmanager
def collect_setup() -> Iterator[list[dict[str, str]]]:
    """Collect the set-up events of the code that runs inside the block, in order.

    Yields the list the events are appended to; read it after the set-up, or at any time
    while it runs. Each event is a mapping with ``step``, ``item``, ``outcome``, ``level``
    and, when one was given, ``detail``. A nested block collects for itself, and the outer
    block does not receive those events.

    Collection does not change the host's logging policy. Tasks inheriting this
    context can contribute only until the block exits. Source characters per
    field and event count use the effective TruncationConfig at emission time;
    omission notices are additional, and the first event overflow closes the report.
    """
    collector = _Collector()
    token = _collector.set(collector)
    try:
        yield collector.events
    finally:
        with collector.lock:
            collector.closed = True
        _collector.reset(token)
