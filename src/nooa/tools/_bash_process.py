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
# Register every fd before acknowledging adoption; stdout is only the startup receipt.
_DRAIN_SCRIPT = """\
import os, selectors, sys
with selectors.DefaultSelector() as selector:
    for arg in sys.argv[1:]:
        selector.register(int(arg), selectors.EVENT_READ)
    os.write(1, b'R')
    os.close(1)
    while selector.get_map():
        for key, _ in selector.select():
            try:
                if not os.read(key.fd, 65536):
                    selector.unregister(key.fd)
                    os.close(key.fd)
            except BlockingIOError:
                pass
"""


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
        self._members: dict[int, process_tree.ProcessIdentity] = {}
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
        if not self.keep_background:
            process_tree.signal_processes(self._members, signal.SIGKILL)
        if process.returncode is not None:
            return
        if self.keep_background:
            _spawn_output_drainer(process)
            if not interrupt and self.replaced(process):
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

    def replaced(self, process: asyncio.subprocess.Process) -> bool:
        """Whether ``process`` is no longer the bash that was started (it ran ``exec``)."""
        if self._maps is not None:
            with contextlib.suppress(OSError):
                return not os.pread(self._maps.fileno(), 1, 0)
        now = _program(process.pid)
        return self._program is not None and now is not None and now != self._program

    async def stop_foreground(self, process: asyncio.subprocess.Process) -> None:
        """End Bash (including an exec replacement), retaining its pipes for handoff."""
        if not self._ended(process):
            if not self._matches(process):
                raise RuntimeError(f"could not confirm ownership of bash {process.pid}")
            self._kill_shell(process)
            await self._confirm_exit(process)

    async def close(self, *, interrupt: bool = False, leave_foreground: bool = False) -> bool:
        """Release ownership only after checked termination or an explicit pipe handoff."""
        process, finalizer = self.process, self._finalizer
        if process is None:
            return False
        handed_off = False
        if self.keep_background:
            if not self._ended(process) and not self._matches(process):
                raise RuntimeError(f"could not confirm ownership of bash {process.pid}")
            # Inherited pipes can still have service writers after Bash exits.
            if not _spawn_output_drainer(process):
                raise RuntimeError("could not transfer bash output pipes")
            if not self._ended(process):
                if leave_foreground and not interrupt:
                    if not self._matches(process):
                        raise RuntimeError("could not confirm foreground ownership for transfer")
                    if process.stdin is not None:
                        process.stdin.close()
                    handed_off = True
                elif not interrupt and self.replaced(process):
                    pass  # legacy preservation of an abandoned exec service
                else:
                    self._kill_shell(process)
                    await self._confirm_exit(process)
        else:
            await self._close_group(process, interrupt=interrupt)
        if finalizer is not None:
            finalizer.detach()
        if self.process is process:
            self._close_maps()
            self.process = self._finalizer = None
        return handed_off

    def _ended(self, process: asyncio.subprocess.Process) -> bool:
        return process.returncode is not None or process_tree.exited(process.pid)

    async def _confirm_exit(self, process: asyncio.subprocess.Process) -> None:
        # process.wait() can block on inherited pipes even after bash exits. The
        # transport may also be on a closed loop, with a stale returncode.
        try:
            async with asyncio.timeout(_CLOSE_GRACE):
                while not self._ended(process):
                    await asyncio.sleep(0.02)
        except TimeoutError as exc:
            raise RuntimeError(f"could not confirm exit of owned bash {process.pid}") from exc

    async def _close_group(
        self, process: asyncio.subprocess.Process, *, interrupt: bool = False
    ) -> None:
        """Signal the group while its leader is owned; escalate checked survivors individually."""
        if not self._ended(process) and not self._matches(process):
            raise RuntimeError(f"could not confirm ownership of bash {process.pid}")
        members = process_tree.group_members(process.pid)
        if self._matches(process):
            self._members.update(members)
            self._signal_group(process, signal.SIGKILL if interrupt else signal.SIGTERM)
        if not interrupt and not self._ended(process):
            try:
                await self._confirm_exit(process)
            except RuntimeError:
                pass  # the shell itself ignored TERM
        # Only escalate identities captured while the leader vouched for its group.
        # An unknown survivor (or a recycled PGID) is reported, never signalled.
        process_tree.signal_processes(self._members, signal.SIGKILL)
        await self._confirm_exit(process)
        try:
            async with asyncio.timeout(_CLOSE_GRACE):
                while process_tree.group_members(process.pid):
                    await asyncio.sleep(0.02)
        except TimeoutError as exc:
            raise RuntimeError(f"could not confirm exit of bash group {process.pid}") from exc
        self._members.clear()


def _spawn_output_drainer(proc: asyncio.subprocess.Process) -> bool:
    """Keep reading bash's stdout/stderr pipes in a detached process.

    Background jobs inherit these pipes; once this process exits they would get
    EPIPE/SIGPIPE on their next write. Return whether the readers were adopted.
    """
    try:
        transport = proc._transport  # type: ignore[attr-defined]
        pipes = [
            pipe
            for fd, stream in ((1, proc.stdout), (2, proc.stderr))
            if stream is not None
            and not stream.at_eof()
            # EOF may have closed the fd with unread data still in the StreamReader.
            and not (pipe := transport.get_pipe_transport(fd)).is_closing()
        ]
        return not pipes or drain_output_pipes(pipes)
    except Exception:
        logger.warning("Could not get bash's output pipes", exc_info=True)
        return False


def drain_output_pipes(transports: Iterable[asyncio.BaseTransport]) -> bool:
    """Confirm that a detached reader registered every inherited FD (not service readiness)."""
    try:
        fds = [transport.get_extra_info("pipe").fileno() for transport in transports]
    except Exception:
        logger.warning("Could not get output pipe descriptors", exc_info=True)
        return False
    return _drain_output_fds(fds)


def _drain_output_fds(fds: list[int]) -> bool:
    import selectors

    try:
        child = subprocess.Popen(
            [sys.executable, "-c", _DRAIN_SCRIPT, *map(str, fds)],
            pass_fds=fds,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        assert child.stdout is not None
        try:
            with child.stdout, selectors.DefaultSelector() as selector:
                selector.register(child.stdout, selectors.EVENT_READ)
                if selector.select(timeout=_CLOSE_GRACE) and child.stdout.read(1) == b"R":
                    return True
                raise RuntimeError("detached reader did not acknowledge its pipes")
        except BaseException:
            child.kill()
            child.wait(timeout=_CLOSE_GRACE)
            raise
    except Exception:
        logger.warning("Could not start the background-output drainer", exc_info=True)
        return False
