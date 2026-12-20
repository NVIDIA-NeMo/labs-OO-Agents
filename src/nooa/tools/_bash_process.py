# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The owner of a BashSession's bash process: the only code that ends it."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import subprocess
import sys
import weakref
from collections.abc import Iterable
from typing import BinaryIO

from nooa.tools import process_tree

logger = logging.getLogger(__name__)

_CLOSE_GRACE = 3.0  # Seconds close() waits for bash to exit before SIGKILL

# Reads the inherited pipe fds (argv) until every writer has exited, so
# background jobs never write into a pipe without a reader after close().
# The fds stay non-blocking (shared with asyncio), hence select().
_DRAIN_SCRIPT = (
    "import os, select, sys\n"
    "fds = [int(a) for a in sys.argv[1:]]\n"
    "while fds:\n"
    "    for fd in select.select(fds, [], [])[0]:\n"
    "        try:\n"
    "            if not os.read(fd, 65536):\n"
    "                fds.remove(fd)\n"
    "        except BlockingIOError:\n"
    "            pass\n"
)


def _program(pid: object) -> str | None:
    """The executable ``pid`` runs now; None where that cannot be read (no ``/proc``)."""
    try:
        return os.readlink(f"/proc/{int(pid)}/exe")  # type: ignore[call-overload]
    except (OSError, TypeError, ValueError):
        return None


class _BashProcess:
    """Owns the bash of one session, across its restarts, and how it ends.

    ``keep_background`` is the one policy: True ends bash only and leaves its
    background jobs running; False ends the whole process group. It is read when
    bash is ended, so it can change while bash runs.

    On normal close under ``keep_background``, a process that replaced bash is left running too. A command
    such as ``exec python3 server.py`` replaces bash with the server under the same process
    id; ending "bash" would then end the very process that was to be kept.

    Holds no reference to the session: the finalizer holds this object, so with one
    the session could never be collected.
    """

    def __init__(self, *, keep_background: bool) -> None:
        self.keep_background = keep_background
        self.process: asyncio.subprocess.Process | None = None
        self.identity: process_tree.ProcessIdentity | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._finalizer: weakref.finalize[..., object] | None = None
        self._program: str | None = None  # fallback if the original address space is not readable
        self._maps: BinaryIO | None = None

    def attach(self, session: object, process: asyncio.subprocess.Process) -> None:
        """Own a bash just started on the running loop; it ends if ``session`` is dropped."""
        if self._finalizer is not None:
            # A bash started without close() first: only the newest one is owned.
            self._finalizer.detach()
        self.process = process
        self.identity = process_tree.process_identity(process.pid)
        self._program = _program(process.pid)
        self._close_maps()
        # An open Linux maps file belongs to the address space at open(), not
        # to whatever this PID runs later. It reaches EOF after even a bash-to-bash exec.
        with contextlib.suppress(OSError, TypeError, ValueError):
            self._maps = open(f"/proc/{int(process.pid)}/maps", "rb", buffering=0)
        self._loop = asyncio.get_running_loop()
        self._finalizer = weakref.finalize(session, self._on_drop, process)

    def _close_maps(self) -> None:
        if self._maps is not None:
            self._maps.close()
            self._maps = None

    def _on_drop(self, process: asyncio.subprocess.Process) -> None:
        try:
            self.kill_now(process)
        finally:
            self._close_maps()

    def kill_now(self, process: asyncio.subprocess.Process, *, interrupt: bool = False) -> None:
        """End ``process`` without waiting: for the finalizer, and from another loop."""
        if process.returncode is not None:
            return
        if self.keep_background:
            _spawn_output_drainer(process)
            if not interrupt and self._replaced(process):
                return
            self._kill_shell(process)
        else:
            self._signal_group(process, signal.SIGKILL)

    def _matches(self, process: asyncio.subprocess.Process) -> bool:
        return (
            process.returncode is None
            and self.identity is not None
            and process_tree.process_identity(process.pid) == self.identity
        )

    def _kill_shell(self, process: asyncio.subprocess.Process) -> None:
        if self._matches(process):
            with contextlib.suppress(OSError):
                process.kill()

    def _signal_group(self, process: asyncio.subprocess.Process, sig: int) -> None:
        # Bash was started as a session/group leader. Never resolve a new group
        # from a stale PID, including on delayed escalation or cross-loop cleanup.
        if self._matches(process):
            try:
                os.killpg(process.pid, sig)
            except OSError:
                self._kill_shell(process)

    def _replaced(self, process: asyncio.subprocess.Process) -> bool:
        """Whether ``process`` is no longer the bash that was started (it ran ``exec``)."""
        if self._maps is not None:
            with contextlib.suppress(OSError):
                return not os.pread(self._maps.fileno(), 1, 0)
        now = _program(process.pid)
        return self._program is not None and now is not None and now != self._program

    async def close(self, *, interrupt: bool = False, leave_foreground: bool = False) -> bool:
        """End ownership; return True only for an explicit handoff with its pipes adopted."""
        process, finalizer = self.process, self._finalizer
        if process is None:
            return False
        handed_off = False
        if process.returncode is None:
            if self.keep_background and leave_foreground and not interrupt:
                # The service can be bash itself (a loop of builtins), not just a child
                # or an exec replacement. EOF lets bash exit once the command ends.
                handed_off = self._matches(process) and _spawn_output_drainer(process)
                if process.stdin is not None:
                    process.stdin.close()
            elif self._loop is not asyncio.get_running_loop():
                # Cross-loop (gl-212): transport is dead, just kill immediately.
                self.kill_now(process, interrupt=interrupt)
            elif self.keep_background:
                await self._close_keeping_background(process, interrupt=interrupt)
            elif interrupt:
                # A reset must not let a TERM handler (or a waiting bash) run the tail.
                self.kill_now(process, interrupt=True)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(process.wait(), timeout=_CLOSE_GRACE)
            else:
                await self._close_group(process)
        # Only now: if this close() is cancelled above, a drop still ends bash.
        if finalizer is not None:
            finalizer.detach()
        if self.process is process:  # not restarted meanwhile
            self._close_maps()
            self.process = self._loop = self._finalizer = None
        return handed_off

    async def _close_group(self, process: asyncio.subprocess.Process) -> None:
        """SIGTERM the process group, wait, then SIGKILL it on timeout."""
        self._signal_group(process, signal.SIGTERM)
        try:
            await asyncio.wait_for(process.wait(), timeout=_CLOSE_GRACE)
        except TimeoutError:
            self._signal_group(process, signal.SIGKILL)

    async def _close_keeping_background(
        self, process: asyncio.subprocess.Process, *, interrupt: bool
    ) -> None:
        """End bash only; its background jobs keep running with drained output."""
        _spawn_output_drainer(process)
        if not interrupt and process.stdin is not None:
            # A non-interactive bash exits at EOF without signalling its jobs.
            try:
                process.stdin.close()
                await asyncio.wait_for(process.wait(), timeout=_CLOSE_GRACE)
                return
            except (TimeoutError, OSError):
                pass
        if not interrupt and self._replaced(process):
            # Not bash any more: a command replaced it with `exec`, and that program is what the
            # caller asked to keep. It is left running; nothing here waits for it.
            return
        self._kill_shell(process)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(process.wait(), timeout=_CLOSE_GRACE)


def _spawn_output_drainer(proc: asyncio.subprocess.Process) -> bool:
    """Keep reading bash's stdout/stderr pipes in a detached process.

    Background jobs inherit these pipes; once this process exits they would get
    EPIPE/SIGPIPE on their next write. Best-effort: failures are only logged.
    """
    try:
        transport = proc._transport  # type: ignore[attr-defined]
        # An exec with redirected output may already have closed one or both
        # original bash pipes. No future writer can use a pipe at EOF.
        pipes = [
            transport.get_pipe_transport(fd)
            for fd, stream in ((1, proc.stdout), (2, proc.stderr))
            if stream is None or not stream.at_eof()
        ]
        return not pipes or drain_output_pipes(pipes)
    except Exception:
        logger.warning("Could not get bash's output pipes", exc_info=True)
        return False


def drain_output_pipes(transports: Iterable[asyncio.BaseTransport]) -> bool:
    """Return whether a detached reader was successfully spawned with all the pipe FDs."""
    try:
        fds = [transport.get_extra_info("pipe").fileno() for transport in transports]
        subprocess.Popen(
            [sys.executable, "-c", _DRAIN_SCRIPT, *map(str, fds)],
            pass_fds=fds,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except Exception:
        logger.warning("Could not start the background-output drainer", exc_info=True)
        return False
    return True
