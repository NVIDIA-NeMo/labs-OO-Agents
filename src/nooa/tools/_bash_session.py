# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persistent bash session for SWE tools.

Maintains a long-running bash subprocess with sentinel-based output capture.
Uses a dedicated control file descriptor (fd 3) for sentinels so that
stdout/stderr are 100% user-owned.

Architecture:
  stdin  -> bash (commands only)
  stdout <- pure command output (no sentinel parsing)
  stderr <- pure command stderr (no sentinel parsing)
  fd 3   <- exit code + cwd + background job PIDs + sentinel (control channel)

Background jobs (``server &``) started by earlier commands are spared when a
later command times out. A call cancelled while its command runs (e.g. by a
python_cell timeout) leaves that command to the next call, which stops it in
the same way, unless it has finished, and drops its output; the shell keeps its
state. With ``keep_background_on_close=True``, close() ends only bash itself
and hands the output pipes to a detached drainer, so such jobs outlive the
session (e.g. servers a benchmark verifier checks after the agent exits).
"""

import asyncio
import base64
import codecs
import logging
import os
import secrets
import signal
import sys
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import BinaryIO

from nooa._bounded_text import cut_halves
from nooa._pinned_directory import PinnedDirectory
from nooa._platform import require_posix
from nooa.snapshot import Text, render_output
from nooa.tools import process_tree
from nooa.tools._bash_process import _BashProcess, _drain_output_fds, _InterruptedClose

logger = logging.getLogger(__name__)

_DRAIN_TIMEOUT = 0.05  # Seconds to wait for remaining output after sentinel
_DRAIN_BUDGET = 0.5  # Seconds in all to read one stream's remaining output after sentinel
_EXIT_POLL = 0.1  # Seconds between checks, while a command runs, that bash itself still runs
# Seconds to wait, at end of file on the control pipe, until bash is seen to have exited
_EXIT_SETTLE = 1.0
_SIGTERM_GRACE = 5.0  # Seconds to wait for sentinel after SIGTERM
_SIGKILL_GRACE = 2.0  # Seconds to wait for sentinel after SIGKILL


async def _drain_remaining(
    streams: list[asyncio.StreamReader], chunk_size: int
) -> AsyncIterator[tuple[int, bytes]]:
    """Yield ``(index, chunk)`` for what is left in each stream after a command's sentinel.

    A stream is read until EOF, a pause of ``_DRAIN_TIMEOUT``, or ``_DRAIN_BUDGET`` in all: a
    background job that writes without pause would otherwise keep the drain going forever.
    The caller must be the stream's only reader.
    """
    loop = asyncio.get_running_loop()
    for index, stream in enumerate(streams):
        deadline = loop.time() + _DRAIN_BUDGET
        while (remaining := deadline - loop.time()) > 0:
            try:
                chunk = await asyncio.wait_for(
                    stream.read(chunk_size), timeout=min(_DRAIN_TIMEOUT, remaining)
                )
            except (TimeoutError, Exception):
                break
            if not chunk:
                break
            yield index, chunk


def _discard_output(proc: asyncio.subprocess.Process) -> list[asyncio.Task[None]]:
    """Start tasks that read and drop bash's stdout and stderr; the caller cancels them."""

    async def discard(stream: asyncio.StreamReader) -> None:
        try:
            while await stream.read(65536):
                pass
        except Exception:
            pass

    return [
        asyncio.create_task(discard(stream))
        for stream in (proc.stdout, proc.stderr)
        if stream is not None
    ]


def _cut(text: str) -> Text:
    """``text`` as a ``Text`` cut to ``capture.max_shell_output``: its head and tail.

    ``HEAD``, ``[... N chars omitted; full output not kept]``, ``TAIL`` (half
    of the limit each). The limit is ``TruncationConfig.capture.max_shell_output``
    of the config in force (``nooa.config.effective(TruncationConfig)``; 30,000 by
    default). The tail matters as much as the head: a failing command usually
    ends with its error. The ``Text`` keeps the original ``length``.
    """
    from nooa.config.effective import effective
    from nooa.config.truncation_config import TruncationConfig

    return cut_halves(text, effective(TruncationConfig).capture.max_shell_output)


def _bounded(text: str) -> str:
    """``text`` cut to ``capture.max_shell_output``, in ``render_output``'s notation.

    ``HEAD``, ``[... N chars omitted; full output not kept]``, ``TAIL``: what
    the model sees (``_cut``'s ``Text``, rendered).
    """
    return render_output(_cut(text))


class BashSession:
    """A persistent bash shell session with dedicated control channel.

    Commands are serialized via an internal asyncio.Lock — concurrent
    ``run()`` / ``run_stream()`` calls from the same event loop will queue
    and execute one at a time.  This is safe but sequential; for true
    parallelism, create multiple BashSession instances.

    A session can be reused after its previous event loop has stopped and
    all commands on that loop have finished. Sharing a session concurrently
    across threads or event loops is not supported.

    Usage::

        session = BashSession(cwd="/my/project")
        await session.start()
        stdout, stderr, code = await session.run("ls -la")
        stdout, stderr, code = await session.run("cd src && pwd")  # cd persists!
        await session.close()
    """

    def __init__(
        self,
        cwd: str | Path = ".",
        init_command: str | None = None,
        *,
        keep_background_on_close: bool = False,
        _directory: PinnedDirectory | None = None,
    ) -> None:
        """Configure the working directory and optional command to run on each start."""
        self._directory = _directory
        self._cwd = _directory.source if _directory else Path(cwd).resolve()
        # Ends bash, however the session goes away; survives restarts.
        self._process_owner = _BashProcess(keep_background=keep_background_on_close)
        # The last jobs -p record, plus pre-command descendants when preserving services.
        self._background_pids: dict[int, process_tree.ProcessIdentity | None] = {}
        # Optional shell snippet run once every time the session (re)starts —
        # before any user command — to set up the environment (e.g. activating a
        # conda env). Re-run on reset() because a fresh bash loses prior env.
        self._init_command = init_command
        self._control_reader: asyncio.StreamReader | None = None
        self._control_transport: asyncio.BaseTransport | None = None
        self._started = False
        self._started_on_loop: asyncio.AbstractEventLoop | None = None
        self._lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        # True once start() has fully finished (bash spawned, startup drained,
        # init command run). ``_started`` turns True earlier, mid-start.
        self._ready = False
        self._command_pipes: set[BinaryIO] = set()
        self._close_pending = False  # a failed close must be retried, not replaced by start()
        # The task currently inside _start_unlocked() (it holds _start_lock).
        self._start_task: asyncio.Task[object] | None = None
        self._last_successful_command: float | None = None
        self._last_command: str = ""
        self._start_count: int = 0
        # The sentinel of the last command sent, until a read of the control channel consumes
        # it. Still set when the next call starts: the call that sent it was cancelled (e.g. by
        # a python_cell timeout), and its command may still hold bash's foreground.
        self._outstanding_sentinel: str | None = None
        # The control lines read so far for the outstanding sentinel, by any call: a cancelled
        # call may have read the exit code and cwd before recovery reads the rest.
        self._outstanding_record: list[str] = []
        # Set while a recovery runs. Still set when the next call starts: that recovery was
        # cancelled, maybe after the command answered but before its leftover processes were
        # killed and its output dropped. Neither can be redone, so the next call resets.
        self._recovering = False
        self._check_interrupted_group = False
        self._started_without_services = False
        from nooa.tools.shell_lifecycle import shell_service_scope

        if scope := shell_service_scope.get():
            scope.adopt(self)

    @property
    def cwd(self) -> Path:
        """Current working directory of the session; set it to choose where bash starts next."""
        return self._cwd

    @cwd.setter
    def cwd(self, value: str | Path) -> None:
        path = Path(value)
        self._cwd = self._directory.resolve(path) if self._directory else path.resolve()

    @property
    def keep_background_on_close(self) -> bool:
        """Whether close() ends bash only, leaving its background jobs running."""
        return self._process_owner.keep_background

    @keep_background_on_close.setter
    def keep_background_on_close(self, value: bool) -> None:
        self._process_owner.keep_background = value

    @property
    def _process(self) -> asyncio.subprocess.Process | None:
        """The running bash, if any (held by ``_process_owner``)."""
        return self._process_owner.process

    @property
    def running_process(self) -> tuple[int, process_tree.ProcessIdentity] | None:
        """The shell PID and start time, if they still identify this session's process."""
        proc = self._process
        identity = self._process_owner.identity
        if proc is None or proc.returncode is not None or identity is None:
            return None
        return (proc.pid, identity) if process_tree.process_identity(proc.pid) == identity else None

    def left_running(self) -> dict[int, str]:
        """By pid, the commands a bash that has ended left running in its process group.

        Empty while bash runs. Bash ended because its command made it exit (``exit N``,
        errexit) or because it was killed; ``close()`` and the restart before the next
        command leave these processes running and log them.
        """
        proc = self._process
        return self._process_owner.left_running(proc) if proc is not None else {}

    def bash_ended(self) -> bool:
        """Whether this session's bash ended by itself: its command made it exit, or it was
        killed. The next command starts a fresh bash."""
        proc = self._process
        return proc is not None and self._process_owner.ended_by_itself(proc)

    def signal_shell(self, sig: int) -> bool:
        """Send ``sig`` to this session's bash itself, to stop its command; whether it was sent.

        Use this rather than signalling the pid: if the signal ends bash, the session then
        knows that bash did not end by itself, and close stops or keeps its background
        jobs as for a bash that close ended (``bash_ended()`` stays False).
        """
        proc = self._process
        return proc is not None and self._process_owner.signal_shell(proc, sig)

    def _bash_gone(self, proc: asyncio.subprocess.Process) -> bool:
        """Whether bash has exited, also before this loop's child watcher has seen it."""
        return proc.returncode is not None or self._process_owner._ended(proc)

    def _begin_command(self, sentinel: str) -> None:
        # Capture ownership before Bash sees the command. jobs -p alone misses
        # disowned services; their future children belong to them too.
        proc = self._process
        if proc is not None:
            self._process_owner.command_started(proc)
        if self.keep_background_on_close and proc is not None:
            self._snapshot_services(proc, checked=False)
        else:
            self._started_without_services = False
        self._outstanding_sentinel, self._outstanding_record = sentinel, []

    def _snapshot_services(self, proc: asyncio.subprocess.Process, *, checked: bool = True) -> None:
        """Protect the services that preceded a command or an EXIT hook.

        Unless ``checked``, an unidentifiable group member does not stop the command.
        It is recorded without an identity, so an interrupt of that command never
        signals it or its subtree, even once it can be identified again; cleanup of
        that interrupt re-checks the group and fails closed.
        """
        self._started_without_services = False
        if root := self.running_process:
            # Earlier jobs can already be orphans in the original group.
            try:
                members, owned = self._process_owner.group_snapshot(proc)
            except RuntimeError:
                if checked:
                    raise
                members, owned = {}, False
                for pid, started in process_tree.group_members(proc.pid).items():
                    if started is None:
                        self._background_pids.setdefault(pid, None)
            if owned:
                members.pop(root[0], None)
                self._background_pids.update(members)
            self._background_pids.update(process_tree.descendants(root))
            self._started_without_services = owned and not self._background_pids

    def _command_descendants(
        self, proc: asyncio.subprocess.Process
    ) -> dict[int, process_tree.ProcessIdentity]:
        if self._process is not proc or (root := self.running_process) is None:
            return {}
        return process_tree.descendants(root, exclude=self._background_pids)

    async def __aenter__(self) -> "BashSession":
        """Support ``async with BashSession() as session:`` usage."""
        await self.start()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()

    def _diagnose_death(self, context: str) -> str:
        """Capture diagnostic info about why bash died. Logs at ERROR level."""
        proc = self._process
        parts = [f"[BASH_DEATH] context={context}"]
        if self._last_successful_command is not None:
            parts.append(
                f"  last_successful_cmd_ago={time.time() - self._last_successful_command:.1f}s"
            )
        else:
            parts.append("  last_successful_cmd_ago=never")
        # Its length only: the command may carry credentials, and this goes to logs and telemetry.
        parts.append(f"  last_command_chars={len(self._last_command)}")
        parts.append(f"  start_count={self._start_count}")
        parts.append(f"  cwd={self._cwd}")
        if proc is None:
            parts.append("  proc=None")
        else:
            parts.append(f"  proc.pid={proc.pid}")
            parts.append(f"  proc.returncode={proc.returncode}")
            if proc.returncode is not None and proc.returncode < 0:
                sig_num = -proc.returncode
                try:
                    sig_name = signal.Signals(sig_num).name
                except (ValueError, AttributeError):
                    sig_name = f"signal {sig_num}"
                parts.append(f"  killed_by={sig_name}")
            # Try to read /proc/<pid>/status before it disappears
            try:
                with open(f"/proc/{proc.pid}/status", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if any(k in line for k in ("State:", "SigPnd:", "SigCgt:")):
                            parts.append(f"  /proc/status: {line.strip()}")
            except (FileNotFoundError, PermissionError, OSError):
                parts.append("  /proc/status: unavailable (process reaped)")
        # Check cwd accessibility (detects virtiofs / mount failures)
        try:
            os.stat(str(self._cwd))
            parts.append("  cwd_stat=OK")
        except OSError as e:
            parts.append(f"  cwd_stat=FAILED: {e}")
        # FD count of parent — detects FD leaks that can trigger OOM-killer
        try:
            fd_count = len(os.listdir("/proc/self/fd"))
            parts.append(f"  parent_fd_count={fd_count}")
        except OSError:
            pass
        diag = "\n".join(parts)
        logger.error(diag)
        try:
            from nooa.runtime.harness_metrics import get_harness_metrics

            get_harness_metrics().shell_death(context, diag)
        except Exception:
            pass  # telemetry must not break recovery
        return diag

    async def start(self) -> None:
        """Start the bash subprocess with a dedicated control fd.

        Concurrent callers (e.g. several ``run()`` calls gathered on a fresh
        session) share one start: they used to each spawn a bash and race on
        the control reader ("readuntil() called while another coroutine is
        already waiting").
        """
        # A reset holds _start_lock across both close and restart. A caller that
        # arrives during that close must wait, not report failed cleanup.
        if self._ready:
            return
        require_posix("The bash session (ShellTools, RepoTools, skills that run shell commands)")
        self._ensure_lock_on_current_loop()
        async with self._start_lock:
            # Callers that arrive while another start() runs the init command
            # wait here until it has finished, then return without a second bash.
            if self._ready:
                return
            if self._close_pending:
                raise RuntimeError("bash cleanup is incomplete; retry close() before starting")
            await self._start_unlocked()

    def _in_own_start(self) -> bool:
        """True inside the task that is starting bash (it holds ``_start_lock``)."""
        return self._start_task is not None and self._start_task is asyncio.current_task()

    async def _start_unlocked(self) -> None:
        """Start bash; the caller holds ``_start_lock``."""
        self._start_task = asyncio.current_task()
        try:
            await self._start_bash()
        except BaseException:
            # A failed or cancelled start must not leave a half-started bash
            # behind: the next start() would replace self._process and orphan it.
            await asyncio.shield(self.stop_for_restart())
            raise
        finally:
            self._start_task = None

    async def _start_bash(self) -> None:
        self._start_count += 1
        env = os.environ.copy()
        argv = ["/bin/bash", "--norc", "--noprofile"]
        cwd = str(self._cwd)
        directory_fds = ()
        if self._directory is not None and self._cwd.is_relative_to(self._directory.source):
            env["PWD"] = cwd
            # Enter through the inherited descriptor, never by looking up the staged
            # name. Do this after exec, not in a preexec_fn in a threaded worker.
            fd = self._directory.fd
            directory_fds = (fd,)
            argv = [
                sys.executable,
                "-I",
                "-S",
                "-c",
                "import os, sys; fd = int(sys.argv[1]); os.fchdir(fd); os.close(fd); "
                "os.chdir(sys.argv[2]); "
                "sys.exit('staged cwd no longer matches PWD') "
                "if not os.path.samefile('.', os.environ['PWD']) "
                "else os.execv(sys.argv[3], sys.argv[3:])",
                str(fd),
                str(self._cwd.relative_to(self._directory.source)),
                *argv,
            ]
            cwd = None
        env["PS1"] = ""
        env["TERM"] = "dumb"

        # Create pipe for control channel (fd 3 inside bash).
        ctrl_r, ctrl_w = os.pipe()
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=env,
                start_new_session=True,
                pass_fds=(ctrl_w, *directory_fds),
            )
        except Exception:
            os.close(ctrl_r)
            os.close(ctrl_w)
            raise

        # Before the first await: a drop from here on must end this bash.
        self._process_owner.attach(self, process)

        # Dup the write end to fd 3 inside bash, then close the original.
        assert process.stdin is not None
        process.stdin.write(f"exec 3>&{ctrl_w} {ctrl_w}>&-\n".encode())
        await process.stdin.drain()
        os.close(ctrl_w)

        # Wrap the read end in an asyncio StreamReader.
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader(limit=2**20)
        transport, _ = await loop.connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader),
            os.fdopen(ctrl_r, "rb", 0),
        )
        self._control_reader = reader
        self._control_transport = transport
        self._started = True
        self._started_on_loop = asyncio.get_running_loop()

        # Drain startup — send a no-op through the control channel.
        sentinel = f"__CTRL_{secrets.token_hex(8)}__"
        process.stdin.write(f"echo {sentinel} >&3\n".encode())
        await process.stdin.drain()
        _, timed_out = await self._read_control_until(sentinel, timeout=5.0)
        if reader.at_eof() or (not timed_out and self._process_owner._ended(process)):
            # The control channel closed, or bash exited, before bash answered: the launcher
            # of a staged shell refused the directory, or bash died. That is a failed start.
            raise RuntimeError("bash ended before it answered on its control channel")
        if not timed_out:
            # Bash has answered: record it as the shell this session owns (not its launcher).
            self._process_owner.confirm_started(process)

        # Run the one-time init command (env setup) before any user command.
        # If bash is lost while starting (startup drain or init), reset() raises
        # (see there) so the session is never marked ready without its init.
        # _send_and_wait drains stdout/stderr so init output never bleeds into
        # the first user command.
        if self._init_command:
            init_sentinel = f"__CTRL_{secrets.token_hex(8)}__"
            # Same framing as user commands: base64 keeps bash's parser away
            # from the protocol lines, </dev/null keeps a stdin-reading init
            # from consuming them.
            init_script = self._build_script(self._init_command, init_sentinel)
            ctrl_lines, _out, _err, _timed = await self._send_and_wait(
                init_script, init_sentinel, timeout=60.0
            )
            if ctrl_lines:
                ec = ctrl_lines[0].strip()
                if ec.isdigit() and ec != "0":
                    # The command itself may carry credentials: log only its status.
                    logger.warning("init_command exited %s", ec)
            if len(ctrl_lines) >= 2 and ctrl_lines[1].strip().startswith("/"):
                self._cwd = Path(ctrl_lines[1].strip())
        # Only now may run() use the session: the startup drain and the init
        # command own the control reader until here.
        self._ready = self._started

    def _build_script(self, command: str, sentinel: str) -> str:
        """Compose the wire script: the command, then the control-channel protocol.

        The command is base64'd and decoded inside bash, so bash's parser never
        reads it as shell text. Parsing it directly is unsafe; the
        protocol lines travel on the same stdin. An unbalanced quote, paren or
        heredoc in the command will consume them as string content. A command
        that reads a bare stdin (``cat``) swallows the same lines as input;
        the redirect from /dev/null prevents this.

        The payload travels in a here-string so command length is bounded by memory
        rather than ARG_MAX.
        """
        protocol = f"_nemo_ec=$?\necho $_nemo_ec >&3\npwd >&3\njobs -p >&3\necho {sentinel} >&3\n"
        # b64encode, not encodebytes: the latter wraps at 76 characters, and a
        # newline inside the here-string would split the payload across lines.
        blob = base64.b64encode(command.encode()).decode()
        return f'eval "$(base64 -d <<<{blob})" </dev/null\n{protocol}'

    def _ensure_lock_on_current_loop(self) -> None:
        """Recreate the locks if the event loop changed since they were created.

        Keyed on the loop the locks belong to (not the loop bash was started
        on), so concurrent callers on a new loop share one fresh lock instead of
        each creating their own while a reset is in progress. Tracked separately
        from the shell lifecycle so reset() cannot replace a lock a caller still
        holds. The first call adopts the current loop without replacing them.

        The previous loop's commands must have finished before switching loops.
        """
        loop = asyncio.get_running_loop()
        if self._lock_loop is None:
            self._lock_loop = loop
        elif self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._start_lock = asyncio.Lock()
            self._close_lock = asyncio.Lock()
            self._lock_loop = loop

    async def run(self, command: str, timeout: float = 30.0) -> tuple[str, str, int]:
        """Run a command and return (stdout, stderr, exit_code).

        The session persists state: cd, export, etc. carry over.
        Concurrent calls on the same event loop are serialized via an internal lock.

        On timeout, exit_code is 124 — same as the ``timeout(1)`` command.
        Use ``run_with_timeout_flag()`` if you need to distinguish a real
        timeout from a command that exits 124 naturally.

        If this call is cancelled while the command runs (e.g. by a cell
        timeout), the next call first stops that command, as on a timeout.
        """
        self._ensure_lock_on_current_loop()
        async with self._lock:
            stdout, stderr, code, _ = await self._run_unlocked(command, timeout)
            return stdout, stderr, code

    async def run_with_timeout_flag(
        self, command: str, timeout: float = 30.0
    ) -> tuple[str, str, int, bool]:
        """Like run(), but returns a 4th element: whether the command timed out."""
        self._ensure_lock_on_current_loop()
        async with self._lock:
            return await self._run_unlocked(command, timeout)

    async def run_texts_with_timeout_flag(
        self, command: str, timeout: float = 30.0
    ) -> tuple[Text, Text, int, bool]:
        """Like ``run_with_timeout_flag``, but stdout and stderr stay ``Text``.

        ``render_output(text).strip()`` gives ``run_with_timeout_flag``'s
        strings; the ``Text`` also keeps the original length, for anything
        that shortens the output again.
        """
        self._ensure_lock_on_current_loop()
        async with self._lock:
            return await self._run_texts_unlocked(command, timeout)

    def is_busy(self) -> bool:
        """True while a command runs in the session or bash is starting.

        A ``run()`` started now would wait for that to finish.
        """
        return self._lock.locked() or self._start_lock.locked()

    async def snapshot_cwd_env(self, timeout: float = 5.0) -> tuple[str, dict[str, str]] | None:
        """The session's current directory and exported environment.

        Waits up to ``timeout`` for a running command (``is_busy()``) to finish,
        then first ends what a cancelled call left behind, as the next ``run()``
        would, so the result is what the session's next command will see. The
        capture itself runs as one command in the session, also bounded by
        ``timeout``, and changes nothing in it.

        Returns ``None`` without starting bash when the session is not started
        yet, and ``None`` when it stays busy for ``timeout``, or the capture
        fails or takes longer than ``timeout``. It also returns ``None``, and
        leaves the reset to the next ``run()``, when ending a cancelled call
        needs a restart of bash (a recovery that was itself cancelled): a
        restart loses session-only state and background work.

        ``timeout`` bounds the wait for a running command and, separately, the
        capture. Ending a cancelled call's command can add up to about 7 s
        (SIGTERM, then SIGKILL grace), and resets the session if even that fails.
        """
        self._ensure_lock_on_current_loop()
        if not self._ready:
            return None
        try:
            async with asyncio.timeout(timeout):
                await self._lock.acquire()
        except TimeoutError:
            return None
        try:
            if not self._ready:  # closed meanwhile: do not start it
                return None
            if self._recovering and self._outstanding_sentinel is None:
                return None  # the next run() resets bash (_finish_abandoned_command)
            # Uncapped: a large environment (HPC modules) is far over
            # capture.max_shell_output, and a cut base64 blob decodes to garbage.
            out, _err, code, timed_out = await self._run_unlocked(
                'printf "%s\\n" "$PWD"; env -0 | base64 | tr -d "\\n"',
                timeout,
                bounded=False,
            )
        except Exception:
            return None
        finally:
            self._lock.release()
        if code != 0 or timed_out:
            return None
        first, _, encoded = out.partition("\n")
        try:
            # validate=True: anything but a clean base64 blob means the capture
            # is incomplete or corrupt; the caller falls back rather than use it.
            raw = base64.b64decode(encoded.strip(), validate=True)
        except ValueError:  # binascii.Error
            return None
        env: dict[str, str] = {}
        for entry in raw.split(b"\0"):
            key, sep, value = entry.partition(b"=")
            if sep and key:
                env[key.decode(errors="replace")] = value.decode(errors="replace")
        cwd = first.strip()
        if not cwd.startswith("/") or not os.path.isdir(cwd) or not env:
            return None
        return cwd, env

    async def _run_unlocked(
        self, command: str, timeout: float, *, bounded: bool = True
    ) -> tuple[str, str, int, bool]:
        """Actual run implementation (caller must hold self._lock).

        Returns (stdout, stderr, exit_code, timed_out). With ``bounded=False``
        the output is returned whole instead of cut to ``capture.max_shell_output``
        (for internal reads such as ``snapshot_cwd_env`` that must be complete).
        """
        out, err, exit_code, timed_out = await self._run_texts_unlocked(
            command, timeout, bounded=bounded
        )
        return render_output(out).strip(), render_output(err).strip(), exit_code, timed_out

    async def _run_texts_unlocked(
        self, command: str, timeout: float, *, bounded: bool = True
    ) -> tuple[Text, Text, int, bool]:
        """``_run_unlocked``, keeping each stream as the ``Text`` it was cut to.

        The ``Text`` holds the original ``length``, so a reader that shortens
        it again (a terminal card) still reports what the command really
        printed. ``render_output(text).strip()`` is ``_run_unlocked``'s string.
        """
        if not self._ready:
            await self.start()
        elif self._started_on_loop is not asyncio.get_running_loop():
            await self._reset_for_loop_change()

        await self._finish_abandoned_command()

        self._last_command = command
        sentinel = f"__CTRL_{secrets.token_hex(8)}__"

        # Command runs normally; exit code + cwd + sentinel go to fd 3.
        script = self._build_script(command, sentinel)

        ctrl_lines, stdout, stderr, timed_out = await self._send_and_wait(script, sentinel, timeout)

        # Parse control channel: [exit_code, cwd]
        # Empty ctrl_lines means bash died (EOF on control fd) → non-zero exit.
        exit_code = -1 if not ctrl_lines else 0
        if ctrl_lines:
            try:
                exit_code = int(ctrl_lines[0].strip())
            except (ValueError, IndexError):
                pass

        if bounded:
            out, err = _cut(stdout), _cut(stderr)
        else:
            out = Text(head=stdout, length=len(stdout), unit="chars")
            err = Text(head=stderr, length=len(stderr), unit="chars")

        if timed_out:
            exit_code = 124
        elif ctrl_lines:
            self._last_successful_command = time.time()

        return out, err, exit_code, timed_out

    async def run_stream(
        self, command: str, timeout: float = 30.0
    ) -> AsyncIterator[tuple[str, str]]:
        """Run a command and yield (stream_name, chunk) pairs as output arrives.

        stream_name is 'stdout' or 'stderr'. After the command finishes,
        yields ('__done__', 'exit_code,timed_out_flag') where timed_out_flag
        is '1' if the command timed out, '0' otherwise.

        Concurrent calls on the same event loop are serialized via an internal lock.
        """
        self._ensure_lock_on_current_loop()
        async with self._lock:
            async for item in self._run_stream_unlocked(command, timeout):
                yield item

    async def _run_stream_unlocked(
        self, command: str, timeout: float
    ) -> AsyncIterator[tuple[str, str]]:
        """Actual run_stream implementation (caller must hold self._lock)."""
        if not self._ready:
            await self.start()
        elif self._started_on_loop is not asyncio.get_running_loop():
            await self._reset_for_loop_change()

        await self._finish_abandoned_command()

        self._last_command = command
        sentinel = f"__CTRL_{secrets.token_hex(8)}__"
        script = self._build_script(command, sentinel)

        proc = self._process
        ctrl = self._control_reader
        if proc is None or proc.stdin is None or ctrl is None or self._bash_gone(proc):
            self._diagnose_death("run_stream_pre_check")
            await self.reset()
            proc = self._process
            ctrl = self._control_reader
            if proc is None or proc.stdin is None or ctrl is None:
                raise RuntimeError("Bash session failed to restart")

        try:
            # Before the write: a cancel in drain() still leaves this command to the next call.
            self._begin_command(sentinel)
            proc.stdin.write(script.encode())
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            self._diagnose_death(f"run_stream_write: {e}")
            await self.reset()
            proc = self._process
            ctrl = self._control_reader
            if proc is None or proc.stdin is None or ctrl is None:
                raise RuntimeError("Bash session failed to restart") from None
            try:
                # reset() cleared it
                self._begin_command(sentinel)
                proc.stdin.write(script.encode())
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError) as e2:
                self._diagnose_death(f"run_stream_retry: {e2}")
                raise RuntimeError("Bash session recovery failed") from e2

        assert proc.stdout is not None and proc.stderr is not None

        # Read stdout/stderr concurrently, yielding chunks as they arrive,
        # while watching the control fd for the sentinel.
        stdout_queue: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()
        stderr_queue: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()
        # One decoder per stream, so a character split across two reads is held
        # back until the rest arrives instead of becoming two U+FFFD (#719).
        decoders = {
            name: codecs.getincrementaldecoder("utf-8")(errors="replace")
            for name in ("stdout", "stderr")
        }

        async def _read_stream(stream, name, queue):
            try:
                while True:
                    chunk = await stream.read(4096)
                    if not chunk:
                        break
                    if text := decoders[name].decode(chunk):
                        queue.put_nowait((name, text))
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
            finally:
                queue.put_nowait(None)

        stdout_task = asyncio.create_task(_read_stream(proc.stdout, "stdout", stdout_queue))
        stderr_task = asyncio.create_task(_read_stream(proc.stderr, "stderr", stderr_queue))

        try:
            ctrl_lines, timed_out = await self._read_control_until(sentinel, timeout)
        except BaseException:
            # Cancelled mid-command: these readers would otherwise keep consuming the pipes,
            # and every later command would see empty output. The next call ends the command.
            stdout_task.cancel()
            stderr_task.cancel()
            raise

        # Sentinel received — cancel readers and drain remaining.
        stdout_task.cancel()
        stderr_task.cancel()
        for task in (stdout_task, stderr_task):
            try:
                await task
            except asyncio.CancelledError:
                pass

        # Drain queues
        for q in (stdout_queue, stderr_queue):
            while not q.empty():
                item = q.get_nowait()
                if item is not None:
                    yield item

        # Greedy-drain remaining pipe data
        names = ("stdout", "stderr")
        async for index, chunk in _drain_remaining([proc.stdout, proc.stderr], 4096):
            if text := decoders[names[index]].decode(chunk):
                yield (names[index], text)
        # Whatever is still held back was never completed: show it as U+FFFD.
        for name in names:
            if text := decoders[name].decode(b"", final=True):
                yield (name, text)

        # Parse exit code
        exit_code = -1 if not ctrl_lines else 0
        if ctrl_lines:
            try:
                exit_code = int(ctrl_lines[0].strip())
            except (ValueError, IndexError):
                pass

        if timed_out:
            exit_code = 124
        elif ctrl_lines:
            self._last_successful_command = time.time()

        yield ("__done__", f"{exit_code},{1 if timed_out else 0}")

    async def _send_and_wait(
        self, script: str, sentinel: str, timeout: float
    ) -> tuple[list[str], str, str, bool]:
        """Write script to stdin; drain stdout/stderr while waiting for sentinel.

        Drains stdout and stderr concurrently with reading the control fd to
        prevent pipe deadlock on commands producing large output (>64KB).

        Returns (control_lines, stdout, stderr, timed_out).
        Auto-resets on dead process or broken pipe.
        """
        proc = self._process
        ctrl = self._control_reader
        if proc is None or proc.stdin is None or ctrl is None or self._bash_gone(proc):
            self._diagnose_death("send_and_wait_pre_check")
            logger.warning("Bash process dead or missing — resetting session")
            await self.reset()
            proc = self._process
            ctrl = self._control_reader
            if proc is None or proc.stdin is None or ctrl is None:
                raise RuntimeError("Bash session failed to restart")

        try:
            # Before the write: a cancel in drain() still leaves this command to the next call.
            self._begin_command(sentinel)
            proc.stdin.write(script.encode())
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            self._diagnose_death(f"send_and_wait_write: {e}")
            logger.warning("Pipe error writing to bash (%s) — resetting session", e)
            await self.reset()
            proc = self._process
            ctrl = self._control_reader
            if proc is None or proc.stdin is None or ctrl is None:
                raise RuntimeError("Bash session failed to restart") from e
            try:
                # reset() cleared it
                self._begin_command(sentinel)
                proc.stdin.write(script.encode())
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError) as e2:
                self._diagnose_death(f"send_and_wait_retry: {e2}")
                raise RuntimeError("Bash session recovery failed") from e2

        # Drain stdout/stderr concurrently with control fd to prevent deadlock.
        assert proc.stdout is not None and proc.stderr is not None
        stdout_buf: list[bytes] = []
        stderr_buf: list[bytes] = []

        async def accumulate(stream: asyncio.StreamReader, buf: list[bytes]) -> None:
            """Read from stream until EOF or external cancellation."""
            try:
                while True:
                    chunk = await stream.read(65536)
                    if not chunk:
                        return
                    buf.append(chunk)
            except asyncio.CancelledError:
                return
            except Exception:
                return

        stdout_task = asyncio.create_task(accumulate(proc.stdout, stdout_buf))
        stderr_task = asyncio.create_task(accumulate(proc.stderr, stderr_buf))

        try:
            ctrl_lines, timed_out = await self._read_control_until(sentinel, timeout)
        except BaseException:
            # Cancelled mid-command (e.g. a python_cell timeout): these readers would otherwise
            # keep consuming the pipes, and every later command would see empty output. The
            # next call ends the command.
            stdout_task.cancel()
            stderr_task.cancel()
            raise

        # Cancel accumulators FIRST to avoid concurrent StreamReader access.
        # StreamReader does not support multiple concurrent readers.
        stdout_task.cancel()
        stderr_task.cancel()
        for task in (stdout_task, stderr_task):
            try:
                await task
            except asyncio.CancelledError:
                pass

        # Now greedy-drain remaining output (sole reader per stream, safe).
        bufs = (stdout_buf, stderr_buf)
        async for index, chunk in _drain_remaining([proc.stdout, proc.stderr], 65536):
            bufs[index].append(chunk)

        stdout = b"".join(stdout_buf).decode("utf-8", errors="replace")
        stderr = b"".join(stderr_buf).decode("utf-8", errors="replace")
        return ctrl_lines, stdout, stderr, timed_out

    async def _read_control_until(self, sentinel: str, timeout: float) -> tuple[list[str], bool]:
        """Read lines from control fd until sentinel. Returns (lines, timed_out)."""
        ctrl = self._control_reader
        assert ctrl is not None
        lines: list[str] = []
        timed_out = False
        while True:
            try:
                async with asyncio.timeout(timeout):
                    raw = await self._control_line(ctrl)
            except TimeoutError:
                timed_out = True
                break
            if not raw:
                # No matching record: bash is gone (the pipe may still be open in a
                # process it started). Its group can outlive it; leave ownership
                # outstanding for close/reset.
                await self._settle_exit()
                self._diagnose_death("control_fd_eof")
                break  # EOF — bash died
            line = raw.decode("utf-8", errors="replace").rstrip("\n")
            if sentinel == line:
                # The whole record, also the lines a cancelled call read before recovery.
                record = (
                    lines if sentinel != self._outstanding_sentinel else self._outstanding_record
                )
                self._sentinel_done(sentinel)
                # Now, before any await: a cancel in the output drain after this must not lose
                # the background jobs, or a later timeout kills them.
                self._apply_control_record(record)
                break
            lines.append(line)
            if sentinel == self._outstanding_sentinel:
                self._outstanding_record.append(line)

        if timed_out:
            # A timeout can cut the record after its cwd: keep that, as for a finished command,
            # but not the job list, which may be incomplete.
            record = lines if sentinel != self._outstanding_sentinel else self._outstanding_record
            self._apply_control_record(record, jobs=False)
            proc = self._process
            if proc is not None:
                recovered = await self._interrupt_and_recover(proc, sentinel, timeout)
                if not recovered:
                    self._diagnose_death("timeout_recovery_failed")
                    logger.warning("Timeout recovery failed — resetting session")
                    await self.reset()

        return lines, timed_out

    async def _settle_exit(self) -> None:
        """At end of file on the control pipe: wait, bounded, until bash is seen to have exited.

        An exiting bash closes its descriptors before the process table shows it as
        exited. A caller that asks right after the command returned (``bash_ended()``,
        ``left_running()``, the check before the next command) must not find it running.
        A bash that only closed fd 3 keeps running: that costs the wait, once per command.
        """
        proc = self._process
        if proc is None:
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _EXIT_SETTLE
        while not self._process_owner._ended(proc) and loop.time() < deadline:
            await asyncio.sleep(0.01)

    async def _control_line(self, ctrl: asyncio.StreamReader) -> bytes:
        """The next control line; ``b""`` at end of file, or once bash itself has exited.

        Every process a command starts inherits fd 3. One that outlives bash (a daemon,
        ``server &``) keeps the pipe open, so it does not reach end of file when the
        command ends bash (``exit N``, errexit) or bash is killed: without this check
        the call would wait for its whole timeout.

        The check polls the process owner rather than awaiting ``Process.wait()``:
        on Python 3.12 that also waits for bash's output pipes, which the same daemon
        holds, and it cannot be awaited from another event loop. A command that
        replaced bash (``exec server``) keeps bash's process and is not an exit.

        Cancelling this call never loses a line: one that is not returned stays in ``ctrl``.
        """
        proc = self._process
        while True:
            # Read in this task, never in one of its own: a cancel or a caller's timeout
            # then ends readline() where it waits for data, before it takes the line from
            # the reader's buffer. A line read by a separate task that finished as this
            # one was cancelled would be lost, and with it a finished command's record.
            try:
                async with asyncio.timeout(_EXIT_POLL):
                    return await ctrl.readline()
            except TimeoutError:
                pass
            if proc is not None and self._process_owner._ended(proc):
                # What bash wrote before it exited is already in the pipe.
                try:
                    async with asyncio.timeout(_DRAIN_TIMEOUT):
                        return await ctrl.readline()
                except TimeoutError:
                    return b""

    async def _interrupt_and_recover(
        self,
        proc: asyncio.subprocess.Process,
        sentinel: str,
        original_timeout: float,
    ) -> bool:
        """Kill the current command tree and wait for its control sentinel.

        Capture descendants before TERM can orphan them. Earlier background
        jobs and their entire subtrees are excluded from timeout cleanup.
        """
        ctrl = self._control_reader
        assert ctrl is not None

        async def try_drain(grace: float) -> bool:
            while True:
                try:
                    # Also ends when the signalled command takes bash with it (errexit).
                    raw = await asyncio.wait_for(self._control_line(ctrl), timeout=grace)
                except TimeoutError:
                    return False
                if not raw:
                    return False
                if raw.rstrip(b"\n") == sentinel.encode():
                    # Now, not on return: a cancel in the escalation below must not leave it.
                    self._sentinel_done(sentinel)
                    return True

        targets = self._command_descendants(proc)
        # Keep checked targets even if TERM orphans them before the next snapshot.
        self._process_owner.retained.update(targets)
        if not process_tree.signal_processes(targets, signal.SIGTERM):
            # A shell builtin may be waiting without any command children. SIGINT ends a
            # bash that runs one (a loop, `wait`): the owner records that it sent it.
            self._process_owner.signal_shell(proc, signal.SIGINT)
        recovered = await try_drain(_SIGTERM_GRACE)
        # Only retain orphaned targets whose identities can be checked after the grace.
        fresh = self._command_descendants(proc)
        self._process_owner.retained.update(fresh)
        await self._process_owner.end_retained_targets(_SIGKILL_GRACE)
        if recovered:
            return True
        if await try_drain(_SIGKILL_GRACE):
            return True
        return False

    async def _finish_abandoned_command(self) -> None:
        """Before a command: end what a cancelled call, or a cancelled recovery, left behind."""
        if self._process_owner.retained:
            await self._process_owner.end_retained_targets(_SIGKILL_GRACE)
        if self._outstanding_sentinel is not None:
            await self._recover_abandoned_command()
        elif self._recovering:
            logger.warning(
                "BashSession: a recovery was cancelled after its command ended; resetting"
            )
            await self.reset()

    async def _recover_abandoned_command(self) -> None:
        """End the command of a call that was cancelled while it ran, in this same bash.

        Unless it has finished (its sentinel is already there), the command is stopped as on
        a timeout: earlier background jobs are spared, also with keep_background_on_close,
        and the session restarts only if that fails. So cwd, variables, functions and
        background jobs are kept. Its output is dropped rather than given to the next command.
        """
        sentinel = self._outstanding_sentinel
        proc = self._process
        if (
            sentinel is None
            or proc is None
            or self._bash_gone(proc)
            or self._control_reader is None
            or proc.stdout is None
            or proc.stderr is None
        ):
            # The next pre-check resets this owner. Keep its incomplete
            # command visible to cleanup even if the leader is already gone.
            self._recovering = False
            return
        self._recovering = True
        # Not the command itself: it may carry credentials.
        logger.warning(
            "BashSession: a call was cancelled while its command ran; "
            "stopping that command if it still runs"
        )

        # Keep the pipes read meanwhile: the command may be blocked writing to a full one.
        readers = _discard_output(proc)
        try:
            # Returns at once if the command has finished; else it times out and stops the
            # command as a timeout does, and resets the session if that fails.
            # If it finished, its cwd and background jobs are recorded as for any command.
            await self._read_control_until(sentinel, _DRAIN_TIMEOUT)
        finally:
            for task in readers:
                task.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
        if self._process is proc:
            # What is left of its output (now the sole reader of each stream).
            async for _ in _drain_remaining([proc.stdout, proc.stderr], 65536):
                pass
        self._recovering = False

    def _apply_control_record(self, record: list[str], *, jobs: bool = True) -> None:
        """Take the cwd and (with ``jobs``) background jobs from a command's control record.

        The record holds the exit code, the cwd, then ``jobs -p``; a timeout of a later command
        spares the jobs named here. Pass ``jobs=False`` for a record that may be cut short.
        """
        if (
            len(record) >= 2
            and record[0].strip().lstrip("-").isdigit()
            and record[1].strip().startswith("/")
        ):
            self._cwd = Path(record[1].strip())
            if jobs:
                self._background_pids = {
                    pid: process_tree.process_identity(pid)
                    for pid in (int(line) for line in record[2:] if line.strip().isdigit())
                }

    def _sentinel_done(self, sentinel: str) -> None:
        """``sentinel`` is no longer outstanding: it was read, or bash is gone."""
        if self._outstanding_sentinel == sentinel:
            self._outstanding_sentinel = None

    async def _reset_for_loop_change(self) -> None:
        """Reset after detecting that the event loop changed (gl-212)."""
        logger.warning("BashSession: event loop changed — resetting (env/aliases lost)")
        try:
            from nooa.runtime.harness_metrics import get_harness_metrics

            get_harness_metrics().shell_death(
                "loop_change_reset",
                f"BashSession reset due to event loop change (gl-212). "
                f"cwd={self._cwd}, start_count={self._start_count}",
            )
        except Exception:
            pass
        await self.reset()

    async def reset(self) -> None:
        """Stop the outgoing foreground and start a fresh session in the same cwd."""
        cwd = self._cwd
        if self._in_own_start():
            # Bash was lost while starting (startup drain or the init command).
            # This task already holds _start_lock, and a restart here would skip
            # the init, so fail this start(); the next call starts afresh.
            # _start_unlocked() cleans up the failed start.
            raise RuntimeError(
                "bash stopped while starting (startup or the shell init command); "
                "the session was not started"
            )
        # Serialized with start(): a reset while another task runs the init
        # command waits for it instead of spawning a second bash beside it.
        self._ensure_lock_on_current_loop()
        async with self._start_lock:
            await self.stop_for_restart()
            self._cwd = cwd
            await self._start_unlocked()

    async def stop_for_restart(self) -> None:
        """Interrupt the old bash, keeping command output with its capture pumps until close."""
        await self._close(interrupt=True, leave_foreground=False, restarting=True)

    def retain_output_pipe(self, transport: asyncio.BaseTransport) -> Callable[[], None]:
        """Keep a command reader for handoff at close; call the release callback at EOF.

        The duplicate stays usable even if the command pump and its loop have ended.
        """
        reader = os.fdopen(os.dup(transport.get_extra_info("pipe").fileno()), "rb", buffering=0)
        self._command_pipes.add(reader)

        def release() -> None:
            self._command_pipes.discard(reader)
            reader.close()

        return release

    async def _reconcile_completion(self, sentinel: str) -> None:
        """Apply a queued completion before closing an abandoned call's control pipe."""
        ctrl = self._control_reader
        if ctrl is None:
            return
        # The runner has released the lock. Do not invoke timeout recovery or
        # consume the pipe of a live runner. Bound the wait for a partial record.
        try:
            async with asyncio.timeout(_DRAIN_TIMEOUT):
                while raw := await ctrl.readline():
                    line = raw.decode("utf-8", errors="replace").rstrip("\n")
                    if line == sentinel:
                        self._apply_control_record(self._outstanding_record)
                        self._sentinel_done(sentinel)
                        break
                    self._outstanding_record.append(line)
        except TimeoutError:
            pass

    async def close(
        self, *, interrupt: bool = False, leave_foreground: bool = False
    ) -> bool | None:
        """Stop an active foreground; an explicit transfer reports adoption, not readiness."""
        return await self._close(interrupt=interrupt, leave_foreground=leave_foreground)

    async def _close(
        self, *, interrupt: bool, leave_foreground: bool, restarting: bool = False
    ) -> bool | None:
        self._ensure_lock_on_current_loop()
        generation = self._start_count
        async with self._close_lock:
            # Another close may have finished and a new start may be in flight.
            # An old closer must not touch its state or hand off its pipes.
            if self._start_count != generation:
                return False if leave_foreground else None
            return await self._close_unlocked(
                interrupt=interrupt, leave_foreground=leave_foreground, restarting=restarting
            )

    async def _close_unlocked(
        self, *, interrupt: bool, leave_foreground: bool, restarting: bool
    ) -> bool | None:
        # Only an abandoned foreground can be transferred. A live runner (or
        # reset) still owns its control pipe and may restart Bash on timeout.
        if leave_foreground and self.is_busy():
            raise RuntimeError("cannot transfer the foreground of a busy bash session")
        proc = self._process
        was_ready = self._ready
        self._ready = False
        self._close_pending = True
        if proc is not None and self._process_owner.ended_by_itself(proc):
            # Its command made bash exit, or bash was killed: no foreground is left to
            # stop. The owner's close leaves what bash started running and reports it.
            self._outstanding_sentinel = None
        if (
            self.keep_background_on_close
            and self._started_on_loop is asyncio.get_running_loop()
            and not (
                interrupt or leave_foreground or self._process_owner.interrupted or self.is_busy()
            )
            and self._outstanding_sentinel is not None
        ):
            await self._reconcile_completion(self._outstanding_sentinel)
        interrupt = (
            interrupt
            # A default close on another loop has no graceful shutdown phase.
            or (
                not self.keep_background_on_close
                and self._started_on_loop is not asyncio.get_running_loop()
            )
            or self._process_owner.interrupted is not None
            or bool(self._process_owner.retained)
            or (
                not leave_foreground
                and self._outstanding_sentinel is not None
                and (
                    self._lock.locked()
                    # Cancellation releases the run lock, not the foreground. Only an
                    # abandoned exec replacement has legacy service semantics on close.
                    or (
                        self.keep_background_on_close
                        and proc is not None
                        and not self._process_owner.replaced(proc)
                    )
                )
            )
        )
        if (
            self.keep_background_on_close
            and not (interrupt or leave_foreground or self.is_busy() or self._recovering)
            and self._outstanding_sentinel is None
            and was_ready
            and self._started_on_loop is asyncio.get_running_loop()
            and proc is not None
            and self.running_process is not None
            and not self._process_owner.replaced(proc)
        ):
            # EOF can start new foreground work in an EXIT trap. Protect prior
            # services before sending it and retain forced cleanup across cancellation.
            self._snapshot_services(proc)
            self._check_interrupted_group = True
            self._process_owner.interrupted = _InterruptedClose(self._background_pids)
            # The completed run() stopped reading: drain while the hook may write.
            readers = _discard_output(proc)
            try:
                interrupt = not await self._process_owner.exit_on_eof(proc)
            finally:
                for task in readers:
                    task.cancel()
                await asyncio.gather(*readers, return_exceptions=True)
            self._check_interrupted_group = interrupt
        if interrupt:
            services = (
                self._background_pids
                if self._outstanding_sentinel or self._check_interrupted_group
                else None
            )
            self._process_owner.interrupted = _InterruptedClose(services)
        else:
            self._process_owner.interrupted = None
        if (
            self.keep_background_on_close
            and interrupt
            and proc is not None
            and (self._outstanding_sentinel or self._check_interrupted_group)
        ):
            self._check_interrupted_group = True
            await self._interrupted_group_snapshot(proc)
            self._background_pids.update(process_tree.descendants_of(self._background_pids))
            self._process_owner.retained.update(self._command_descendants(proc))
        self._recovering = False
        if self._control_transport is not None:
            try:
                self._control_transport.close()
            except Exception:
                pass  # Transport may be bound to a dead loop (gl-212)
            self._control_transport = None
        self._control_reader = None
        if interrupt and self.keep_background_on_close and proc is not None:
            # Stop Bash before its children so their exit cannot release its
            # command tail. Neither termination depends on output handoff.
            await self._process_owner.stop_foreground(proc)
            if self._check_interrupted_group:
                # After Bash exits, ancestry may no longer distinguish services
                # from children born during teardown. Only positively identified
                # service roots and their observed subtrees can remain on success.
                await self._finish_interrupted_group(proc)
            elif self._process_owner.retained:
                await self._process_owner.end_retained_targets(_SIGKILL_GRACE)
        if self._command_pipes and not restarting:
            if not _drain_output_fds([reader.fileno() for reader in self._command_pipes]):
                raise RuntimeError("could not transfer command output pipes")
            while self._command_pipes:
                self._command_pipes.pop().close()
        handed_off = await self._process_owner.close(
            interrupt=interrupt, leave_foreground=leave_foreground
        )
        self._outstanding_sentinel = None
        self._background_pids.clear()
        self._started = False
        self._started_on_loop = None
        self._check_interrupted_group = False
        self._process_owner.interrupted = None
        self._close_pending = False
        return handed_off if leave_foreground else None

    async def _interrupted_group_snapshot(
        self, proc: asyncio.subprocess.Process
    ) -> tuple[dict[int, process_tree.ProcessIdentity], bool]:
        try:
            return self._process_owner.group_snapshot(proc)
        except (OSError, RuntimeError):
            # Discovery failed, not the earlier identification of command targets.
            # Stop Bash first so ending its foreground cannot release its command tail.
            await self._process_owner.stop_foreground(proc)
            if self._process_owner.retained:
                process_tree.signal_processes(self._process_owner.retained, signal.SIGKILL)
            raise

    async def _finish_interrupted_group(self, proc: asyncio.subprocess.Process) -> None:
        """Finish identifiable foreground children, without guessing who started an orphan."""
        try:
            async with asyncio.timeout(_SIGKILL_GRACE):
                while True:
                    members, owned = await self._interrupted_group_snapshot(proc)
                    self._background_pids.update(process_tree.descendants_of(self._background_pids))
                    if owned and self._started_without_services:
                        # No pre-command services to account for. A surviving
                        # witness proves the remaining group is the original one.
                        self._process_owner.retained.update(members)
                    else:
                        self._process_owner.retained.update(
                            process_tree.descendants_of(
                                self._process_owner.retained, exclude=self._background_pids
                            )
                        )
                    if not self._process_owner.retained:
                        if all(
                            self._background_pids.get(pid) == start
                            for pid, start in members.items()
                        ):
                            return
                        raise RuntimeError(
                            f"unclassified survivors of interrupted bash group {proc.pid}; cleanup incomplete"
                        )
                    await self._process_owner.end_retained_targets(_SIGKILL_GRACE)
        except TimeoutError as exc:
            raise RuntimeError(
                f"could not confirm exit of interrupted bash group {proc.pid}"
            ) from exc
