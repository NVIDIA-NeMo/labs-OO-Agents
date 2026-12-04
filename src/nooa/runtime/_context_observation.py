# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional context-operation observation, without a tracing dependency."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from typing import Any

from nooa.events import EventBase, Summary

_observer: ContextVar[Callable[..., None] | None] = ContextVar(
    "nooa_context_observer", default=None
)
_log = logging.getLogger(__name__)


def metadata_digest(attributes: dict[str, Any]) -> str:
    """Hash identity metadata only, so SDK attribute cuts can be detected."""
    import hashlib
    import json

    return hashlib.sha256(
        json.dumps(attributes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def observe_context(
    manager: Any,
    operation: str,
    *,
    events: Sequence[EventBase] = (),
    summary: Summary | None = None,
    action: str | None = None,
    status: str = "ok",
    requested_count: int | None = None,
    generation_id: str | None = None,
    turn_number: int | None = None,
) -> None:
    """Notify an explicit observer; never change the operation or expose its text.

    ``events`` are values actually returned by one public read, not internal
    lookups. A failed all-or-nothing read passes no events. ``summary`` identifies
    a successful compaction. Requests identify a logical turn, not a provider
    attempt. With no observer this is a single task-local lookup and return.
    """
    observer = _observer.get()
    if observer is None:
        return
    try:
        observer(
            manager=manager,
            operation=operation,
            events=events,
            summary=summary,
            action=action,
            status=status,
            requested_count=requested_count,
            generation_id=generation_id,
            turn_number=turn_number,
        )
    except (Exception, asyncio.CancelledError) as exc:
        # Do not log an exception message that could contain source/query text.
        _log.warning("Context observer failed (%s)", type(exc).__name__)
