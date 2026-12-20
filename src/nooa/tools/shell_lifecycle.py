# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Invocation-scoped ownership for shells whose services are graded after completion."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from nooa.tools._bash_session import BashSession

logger = logging.getLogger(__name__)
shell_service_scope: ContextVar[BackgroundServiceScope | None] = ContextVar(
    "shell_service_scope", default=None
)
"""The scope that owns the shells created here (``preserve_background_services``); None: none."""


class BackgroundServiceScope:
    """Own sessions until invocation completion; leave their services to the outer owner.

    The caller must arrange final process/sandbox cleanup after verification.
    This policy overrides per-session cleanup preferences inside this scope.
    """

    def __init__(self) -> None:
        self._sessions: dict[int, BashSession] = {}
        self._closed = False

    def enter_context(self) -> None:
        """Carry this invocation's ownership into a fresh agent construction or turn context."""
        shell_service_scope.set(self)

    def adopt(self, session: BashSession) -> None:
        """Include a shell constructed before entering the invocation scope."""
        if self._closed:
            raise RuntimeError("Background service scope has already closed")
        session.keep_background_on_close = True
        self._sessions[id(session)] = session

    async def aclose(self) -> None:
        """Stop accepting sessions; close each remaining handle, retrying a failure once."""
        self._closed = True
        results = await asyncio.gather(
            *(self._close_session(session) for session in self._sessions.values()),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _close_session(self, session: BashSession) -> None:
        try:
            await session.close()
        except Exception:
            # Checked close retains its state. Retry it once while the episode
            # still owns the handle; a second failure needs external attention.
            await session.close()
        self._sessions.pop(id(session), None)


@asynccontextmanager
async def preserve_background_services() -> AsyncIterator[BackgroundServiceScope]:
    """Preserve background jobs from all shells created in this async invocation.

    Child asyncio tasks inherit the policy; concurrent unrelated invocations do
    not. Strong ownership prevents finalizers from running on discarded shells.
    At exit, close every owned shell through its preservation path. The external
    harness remains responsible for killing services after grading.
    """
    scope = BackgroundServiceScope()
    token = shell_service_scope.set(scope)
    invocation_error: BaseException | None = None
    try:
        yield scope
    except BaseException as exc:
        invocation_error = exc
        raise
    finally:
        shell_service_scope.reset(token)
        cleanup = asyncio.create_task(scope.aclose())
        cancelled: asyncio.CancelledError | None = None
        try:
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError as exc:
                    if not cleanup.cancelled():
                        cancelled = cancelled or exc
            cleanup.result()
        except BaseException as exc:
            primary = invocation_error if invocation_error is not None else cancelled
            if primary is None:
                raise
            primary.add_note(f"Shell scope cleanup also failed: {exc!r}")
            logger.warning("Shell scope cleanup failed during invocation failure", exc_info=True)
        if invocation_error is None and cancelled is not None:
            raise cancelled
