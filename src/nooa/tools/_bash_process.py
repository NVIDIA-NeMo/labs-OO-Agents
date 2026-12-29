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
from dataclasses import dataclass
from typing import BinaryIO

from nooa._platform import require_posix
from nooa.tools import process_tree

logger = logging.getLogger(__name__)

_CLOSE_GRACE = 3.0  # Seconds close() waits for bash to exit before SIGKILL

# Reads the inherited pipe fds (argv) until every writer has exited, so
# background jobs never write into a pipe without a reader after close().
# Register every fd before acknowledging adoption; stdout is only the startup receipt.
_DRAIN_SCRIPT_EVENTS = """\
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
# On macOS, kqueue and poll report neither a write of more than 8,192 bytes to a FIFO nor its end,
# which would block the job and keep this reader alive for good. select reports both, with two gaps:
# an end that the session has read already, and descriptors above 1023. So select only cuts the
# wait short, and each pass tries to read every pipe.
_DRAIN_SCRIPT_SELECT = """\
import os, select, sys
fds = []
for arg in sys.argv[1:]:
    fds.append(os.dup(int(arg)))  # the lowest free number
    os.close(int(arg))
    os.set_blocking(fds[-1], False)
os.write(1, b'R')
os.close(1)
wait = 0
while fds:
    select.select([fd for fd in fds if fd < 1024], [], [], wait)
    for fd in fds[:]:
        try:
            if not os.read(fd, 65536):
                fds.remove(fd)
                os.close(fd)
        except BlockingIOError:
            pass
    wait = 0.05 if any(fd >= 1024 for fd in fds) else 1
"""
_DRAIN_SCRIPT = _DRAIN_SCRIPT_SELECT if sys.platform == "darwin" else _DRAIN_SCRIPT_EVENTS


def _program(pid: object) -> str | None:
    """The executable ``pid`` runs now; None where that cannot be read (no ``/proc``)."""
    try:
        return os.readlink(f"/proc/{int(pid)}/exe")  # type: ignore[call-overload]
    except (OSError, TypeError, ValueError):
        return None


@dataclass
class _InterruptedClose:
    """Ownership retained by the finalizer until checked close finishes."""

    # None means there is no outstanding command/EXIT hook to discover.
    services: dict[int, process_tree.ProcessIdentity | None] | None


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
        self.interrupted: _InterruptedClose | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.identity: process_tree.ProcessIdentity | None = None
        # Recovery, checked close and the finalizer share this ledger. A retained
        # command process need not still belong to the original group.
        self.retained: dict[int, process_tree.ProcessIdentity] = {}
        self._members: dict[int, process_tree.ProcessIdentity] = {}
        self._finalizer: weakref.finalize[..., object] | None = None
        self._program: str | None = None  # fallback if the original address space is not readable
        # False until bash itself has answered (confirm_started). What ran before that may be
        # a launcher that execs bash, so it is no evidence that a command replaced bash.
        self._confirmed = False
        # True once this owner has signalled bash or closed its stdin. Until then a bash
        # that is gone ended without us: its command made it exit, or it was killed.
        self._ending = False
        # True from a signal this owner sent to a running bash (signal_shell) until that
        # bash takes its next command: a bash that is gone meanwhile did not end by itself.
        self._signalled = False
        self._maps: BinaryIO | None = None

    def attach(self, session: object, process: asyncio.subprocess.Process) -> None:
        """Own a bash just started on the running loop; it ends if ``session`` is dropped."""
        if self._finalizer is not None:
            # A bash started without close() first: only the newest one is owned.
            self._finalizer.detach()
        self.process = process
        self.interrupted = None
        self._confirmed = False
        self._ending = self._signalled = False
        self._members.clear()
        self.identity = process_tree.process_identity(process.pid)
        self._program = _program(process.pid)
        self._close_handles()
        # An open Linux maps file belongs to the address space at open(), not
        # to whatever this PID runs later. It reaches EOF after even a bash-to-bash exec.
        with contextlib.suppress(OSError, TypeError, ValueError):
            self._maps = open(f"/proc/{int(process.pid)}/maps", "rb", buffering=0)
        self._finalizer = weakref.finalize(session, self._on_drop, process)

    def confirm_started(self, process: asyncio.subprocess.Process) -> None:
        """Record what bash is, once bash itself has answered on its control channel.

        A staged shell is started through a launcher that enters the directory and then
        execs bash. What ``attach`` recorded is the launcher: against that record ordinary
        bash looks like a command that replaced bash (``exec server``), and a close that
        keeps services would leave it running, together with a foreground command that was
        cut off. The record is therefore taken again here, before any user command runs.
        """
        if self.process is not process:
            return
        self._program = _program(process.pid)
        if self._maps is not None:
            self._maps.close()
            self._maps = None
        with contextlib.suppress(OSError, TypeError, ValueError):
            self._maps = open(f"/proc/{int(process.pid)}/maps", "rb", buffering=0)
        self._confirmed = True

    def _close_handles(self) -> None:
        if self._maps is not None:
            self._maps.close()
            self._maps = None

    def _on_drop(self, process: asyncio.subprocess.Process) -> None:
        try:
            self.kill_now(process)
        finally:
            self._close_handles()

    def kill_now(self, process: asyncio.subprocess.Process) -> None:
        """End ``process`` without waiting, retaining the interrupted close's ownership."""
        pending = self.interrupted
        if self.keep_background and (pending is not None or self.retained):
            # The host may already have exited, leaving previously identified
            # targets orphaned. While it still matches, also discover foreground
            # children born during EOF grace, pruning the pre-close services.
            targets = self.retained.copy()
            if pending is not None and pending.services is not None:
                roots = targets.copy()
                if self.identity is not None and self._matches(process):
                    roots[process.pid] = self.identity
                targets.update(process_tree.descendants_of(roots, exclude=pending.services))
            self._kill_shell(process)  # stop the command tail before signalling children
            process_tree.signal_processes(targets, signal.SIGKILL)
            _spawn_output_drainer(process)
            return
        if not self.keep_background:
            if self.ended_by_itself(process):  # as in close(): what it left stays
                process_tree.signal_processes(self.retained, signal.SIGKILL)
                return
            self._signal_group(process, signal.SIGKILL)
            process_tree.signal_processes(self._members, signal.SIGKILL)
            process_tree.signal_processes(self.retained, signal.SIGKILL)
            return
        if process.returncode is not None:
            return
        _spawn_output_drainer(process)
        if not self.replaced(process):
            self._kill_shell(process)

    def _matches(self, process: asyncio.subprocess.Process) -> bool:
        return (
            process.returncode is None
            and self.identity is not None
            and process_tree.process_identity(process.pid) == self.identity
        )

    def _kill_shell(self, process: asyncio.subprocess.Process) -> None:
        if self._matches(process):
            self._ending = True
            with contextlib.suppress(OSError):
                process.kill()

    def _signal_group(self, process: asyncio.subprocess.Process, sig: int) -> None:
        # Bash was started as a session/group leader. Never resolve a new group
        # from a stale PID, including on delayed escalation or cross-loop cleanup.
        if self._matches(process):
            self._ending = True
            try:
                os.killpg(process.pid, sig)
            except OSError:
                self._kill_shell(process)

    def signal_shell(self, process: asyncio.subprocess.Process, sig: int) -> bool:
        """Send ``sig`` to bash itself (or what replaced it) to stop its command; whether sent.

        The signal can end bash: a builtin interrupted by SIGINT, a program that replaced
        bash, a trap the command removed. Such an exit is this owner's doing, so it is
        recorded before the signal, together with the group's members: they identify the
        group to a later close once bash is gone.
        """
        if not self._matches(process):
            return False
        with contextlib.suppress(OSError):
            self._inspect_group(process)
        self._signalled = True
        return process_tree.signal_processes({process.pid: self.identity}, sig)

    def command_started(self, process: asyncio.subprocess.Process) -> None:
        """Bash is given another command: it survived what ``signal_shell`` sent before."""
        if self._signalled and self.process is process and not self._ended(process):
            self._signalled = False

    def replaced(self, process: asyncio.subprocess.Process) -> bool:
        """Whether ``process`` is no longer the bash that was started (it ran ``exec``)."""
        if not self._confirmed:
            # Bash never answered: a start-up that failed is cleaned up, not handed on.
            return False
        if self._maps is not None:
            with contextlib.suppress(OSError):
                return not os.pread(self._maps.fileno(), 1, 0)
        now = _program(process.pid)
        return self._program is not None and now is not None and now != self._program

    async def exit_on_eof(self, process: asyncio.subprocess.Process) -> bool:
        """Give an idle Bash on this loop a bounded chance to run its EXIT trap."""
        if process.stdin is not None and self._matches(process):
            self._ending = True
            process.stdin.close()
            try:
                await self._confirm_exit(process)
                return True
            except RuntimeError:
                pass  # Grace expired; the session still owns the trap's foreground.
        return False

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
        left = self.ended_by_itself(process)
        if self.keep_background:
            if not self._ended(process) and not self._matches(process):
                raise RuntimeError(f"could not confirm ownership of bash {process.pid}")
            # Stop an ordinary idle shell before inspecting its pipes. When an
            # independent service redirected output, Bash was their last writer.
            # A selected foreground must instead keep its readers across transfer.
            keep_host = (
                not interrupt
                and not self._ended(process)
                and (leave_foreground or self.replaced(process))
            )
            if not keep_host:
                await self.stop_foreground(process)
                await asyncio.sleep(0)  # let pipe transports observe EOF
            if not _spawn_output_drainer(process):
                raise RuntimeError("could not transfer bash output pipes")
            if leave_foreground and not interrupt and not self._ended(process):
                if not self._matches(process):
                    raise RuntimeError("could not confirm foreground ownership for transfer")
                if process.stdin is not None:
                    self._ending = True
                    process.stdin.close()
                handed_off = True
        else:
            if not left:
                try:
                    await self._close_group(process, interrupt=interrupt)
                except (OSError, RuntimeError):
                    # Group verification failure does not invalidate prior identities.
                    if self.retained:
                        process_tree.signal_processes(self.retained, signal.SIGKILL)
                    raise
            if self.retained:
                await self.end_retained_targets()
        if left:
            self._report_left_running(process)
        if finalizer is not None:
            finalizer.detach()
        if self.process is process:
            self._close_handles()
            self.process = self._finalizer = None
        return handed_off

    def _ended(self, process: asyncio.subprocess.Process) -> bool:
        if process.returncode is not None or process_tree.exited(process.pid):
            return True
        # An old loop may never update returncode. A reused PID proves the
        # original host exited; an unreadable start time does not.
        now = process_tree.process_identity(process.pid)
        return self.identity is not None and now is not None and now != self.identity

    async def _confirm_exit(self, process: asyncio.subprocess.Process) -> None:
        # process.wait() can block on inherited pipes even after bash exits. The
        # transport may also be on a closed loop, with a stale returncode.
        try:
            async with asyncio.timeout(_CLOSE_GRACE):
                while not self._ended(process):
                    await asyncio.sleep(0.02)
        except TimeoutError as exc:
            raise RuntimeError(f"could not confirm exit of owned bash {process.pid}") from exc

    async def end_retained_targets(self, grace: float = _CLOSE_GRACE) -> None:
        """Signal checked survivors and release each only when the old process is gone."""
        process_tree.signal_processes(self.retained, signal.SIGKILL)
        try:
            async with asyncio.timeout(grace):
                while self.retained:
                    for pid, started in list(self.retained.items()):
                        now = process_tree.process_identity(pid)
                        if (now is not None and now != started) or process_tree.exited(pid):
                            del self.retained[pid]
                    if self.retained:
                        await asyncio.sleep(0.02)
        except TimeoutError as exc:
            raise RuntimeError(
                f"could not confirm exit of command processes {list(self.retained)}; cleanup incomplete"
            ) from exc

    def ended_by_itself(self, process: asyncio.subprocess.Process) -> bool:
        """Whether bash ended before this owner began to end it (it exited, or was killed).

        Bash exits by itself only after its foreground command returned, so what such a
        bash left running is background work: close leaves it running and reports it.
        A bash that is gone after this owner signalled it, or closed its stdin, did not
        end by itself: close applies its policy to what that bash left.
        """
        return not (self._ending or self._signalled) and self._ended(process)

    def left_running(self, process: asyncio.subprocess.Process) -> dict[int, str]:
        """By pid, the commands still running in the group of a bash that ended by itself."""
        if not self.ended_by_itself(process):
            return {}
        try:
            members = process_tree.group_members(process.pid)
        except OSError:
            return {}
        return {pid: process_tree.command_name(pid) for pid in members}

    def _report_left_running(self, process: asyncio.subprocess.Process) -> None:
        if left := self.left_running(process):
            logger.warning(
                "bash %s had ended before its session closed; left running, not stopped: %s",
                process.pid,
                ", ".join(f"{pid} ({name})" for pid, name in left.items()),
            )

    def group_snapshot(
        self, process: asyncio.subprocess.Process
    ) -> tuple[dict[int, process_tree.ProcessIdentity], bool]:
        """Which members are live, and does a prior witness still pin this session?"""
        members, owned, complete = self._inspect_group(process)
        if not complete:
            raise RuntimeError(f"could not identify every member of bash group {process.pid}")
        return members, owned

    def _inspect_group(
        self, process: asyncio.subprocess.Process
    ) -> tuple[dict[int, process_tree.ProcessIdentity], bool, bool]:
        observed = process_tree.group_members(process.pid)
        members = {pid: start for pid, start in observed.items() if start is not None}
        # Bash led a private session with PGID == SID. While a previously
        # verified member is still in it, neither number could have been reused
        # during this enumeration. A matching number *alone* proves nothing.
        owned = self._matches(process)
        if not owned:
            for pid, started in members.items():
                if started != self._members.get(pid):
                    continue
                try:
                    if (
                        os.getsid(pid) == process.pid
                        and process_tree.process_identity(pid) == started
                    ):
                        owned = True
                        break
                except ProcessLookupError:
                    continue
        if owned:
            self._members.update(members)
        return members, owned, len(observed) == len(members)

    async def _close_group(
        self, process: asyncio.subprocess.Process, *, interrupt: bool = False
    ) -> None:
        """Signal the group while its leader is owned; escalate checked survivors individually."""
        if not self._ended(process) and not self._matches(process):
            if self._members:
                process_tree.signal_processes(self._members, signal.SIGKILL)
            raise RuntimeError(
                f"could not confirm ownership of bash {process.pid}; cleanup incomplete"
            )
        # Witnesses can outlast the leader. If enumeration is restricted, the
        # leader can still authorize the normal initial group signal.
        try:
            self._inspect_group(process)
        except OSError:
            pass  # Retry discovery after signalling.
        if self._matches(process):
            self._signal_group(process, signal.SIGKILL if interrupt else signal.SIGTERM)
        if not interrupt and not self._ended(process):
            try:
                await self._confirm_exit(process)
            except RuntimeError:
                pass  # the shell itself ignored TERM
        # Refresh *before* killing the leader or the last witness: children may
        # have joined during TERM grace. Continue checking for late survivors.
        try:
            async with asyncio.timeout(_CLOSE_GRACE):
                while True:
                    try:
                        members, owned, complete = self._inspect_group(process)
                    except OSError:
                        members, owned, complete = {}, False, False
                    if complete and not members:
                        break
                    if not complete:
                        # Never interpret a partial scan as exit. Escalate using
                        # only the leader or saved identities.
                        self._signal_group(process, signal.SIGKILL)
                        process_tree.signal_processes(self._members, signal.SIGKILL)
                    elif owned:
                        if not interrupt:
                            # Cover children born since the scan while the original
                            # leader still authorizes a numeric group signal.
                            self._signal_group(process, signal.SIGKILL)
                        process_tree.signal_processes(members, signal.SIGKILL)
                    else:
                        raise RuntimeError(
                            f"unverified survivors of bash group {process.pid}; cleanup incomplete"
                        )
                    await asyncio.sleep(0.02)
        except TimeoutError as exc:
            raise RuntimeError(
                f"could not confirm exit of bash group {process.pid}; cleanup incomplete"
            ) from exc
        await self._confirm_exit(process)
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
    require_posix("The bash output pipe drainer")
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
