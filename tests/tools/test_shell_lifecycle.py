# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scoped shell ownership leaves services alive until the harness cleans them up."""

import asyncio
import contextlib
import gc
import os
import shlex
import signal
import sys
import urllib.request
import weakref
from pathlib import Path

import pytest

from nooa.tools._bash_session import BashSession
from nooa.tools.shell_lifecycle import preserve_background_services
from nooa.tools.shell_tools import ShellTools


@pytest.mark.asyncio
async def test_fresh_shell_server_survives_discard_and_scope_close(tmp_path):
    pid = None
    shell_ref = None

    async def start():
        nonlocal pid, shell_ref
        shell = ShellTools(cwd=str(tmp_path))
        shell_ref = weakref.ref(shell.session)
        assert shell.session.keep_background_on_close
        code = (
            "import http.server,os; "
            "s=http.server.HTTPServer(('127.0.0.1',0),http.server.SimpleHTTPRequestHandler); "
            "open('server.info','w').write(str(os.getpid())+' '+str(s.server_port)); "
            "s.serve_forever()"
        )
        _, _, status = await shell.session.run(
            f"{shlex.quote(sys.executable)} -u -c {shlex.quote(code)} >server.log 2>&1 &"
        )
        assert status == 0
        for _ in range(100):
            if (tmp_path / "server.info").exists():
                pid, port = map(int, (tmp_path / "server.info").read_text().split())
                return port
            await asyncio.sleep(0.02)
        raise AssertionError("Server did not start")

    try:
        async with preserve_background_services():
            port = await start()
            gc.collect()
            assert shell_ref() is not None  # Scope owns a discarded shell session.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as response:
            assert response.status == 200  # Grading happens after agent completion.
    finally:
        if pid is not None:
            os.kill(pid, signal.SIGKILL)  # Harness teardown after grading.
            for _ in range(100):
                try:
                    state = open(f"/proc/{pid}/stat", encoding="utf-8").read().split()[2]
                    if state == "Z":
                        break
                except FileNotFoundError:
                    break
                await asyncio.sleep(0.02)
            else:
                raise AssertionError("Server survived harness teardown")


@pytest.mark.asyncio
async def test_scope_isolation_adoption_and_failure_cleanup(tmp_path):
    outside = BashSession(cwd=tmp_path)
    adopted = ShellTools(cwd=str(tmp_path))
    entered, release = asyncio.Event(), asyncio.Event()
    scoped = None

    async def invocation():
        nonlocal scoped
        with pytest.raises(ValueError, match="task failed"):
            async with preserve_background_services() as scope:
                scope.adopt(adopted.session)
                scoped = ShellTools(cwd=str(tmp_path), keep_background_on_close=False)
                await scoped.session.run("true")
                entered.set()
                await release.wait()
                raise ValueError("task failed")
        assert scoped.session._process is None

    running = asyncio.create_task(invocation())
    await entered.wait()
    assert not outside.keep_background_on_close
    assert not BashSession(cwd=tmp_path).keep_background_on_close
    assert adopted.session.keep_background_on_close
    release.set()
    await running
    assert not BashSession(cwd=tmp_path).keep_background_on_close


async def test_scope_retries_only_failed_sessions_and_retains_terminal_failures(monkeypatch):
    from unittest.mock import AsyncMock

    success = AsyncMock()
    transient = AsyncMock(side_effect=[RuntimeError("retry me"), None])
    terminal = AsyncMock(side_effect=[RuntimeError("first"), RuntimeError("second"), None])
    with pytest.raises(RuntimeError, match="second"):
        async with preserve_background_services() as scope:
            for close in (success, transient, terminal):
                monkeypatch.setattr(BashSession(), "close", close)

    assert [close.await_count for close in (success, transient, terminal)] == [1, 2, 2]
    await scope.aclose()
    assert [close.await_count for close in (success, transient, terminal)] == [1, 2, 3]
    with pytest.raises(RuntimeError, match="already closed"):
        scope.adopt(BashSession())


async def test_scope_exit_succeeds_after_transient_cleanup_failure(monkeypatch):
    from unittest.mock import AsyncMock

    close = AsyncMock(side_effect=[RuntimeError("first"), None])
    async with preserve_background_services():
        monkeypatch.setattr(BashSession(), "close", close)
    assert close.await_count == 2


@pytest.mark.parametrize("error", [ValueError("invocation failed"), asyncio.CancelledError()])
async def test_scope_reports_terminal_failure_without_replacing_invocation_error(
    monkeypatch, caplog, error
):
    from unittest.mock import AsyncMock

    close = AsyncMock(side_effect=RuntimeError("pipe transfer failed"))
    with pytest.raises(type(error)) as caught:
        async with preserve_background_services():
            monkeypatch.setattr(BashSession(), "close", close)
            raise error
    assert caught.value is error
    assert any("pipe transfer failed" in note for note in error.__notes__)
    assert "pipe transfer failed" in caplog.text
    assert close.await_count == 2


@pytest.mark.parametrize(
    "original", [None, ValueError("invocation failed"), asyncio.CancelledError()]
)
@pytest.mark.parametrize("cleanup_failed", [False, True])
async def test_scope_exit_joins_cleanup_despite_repeated_cancel(
    monkeypatch, original, cleanup_failed
):
    closing, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def close():
        closing.set()
        await asyncio.wait_for(release.wait(), timeout=5)
        finished.set()
        if cleanup_failed:
            raise RuntimeError("cleanup failed")

    async def invoke():
        async with preserve_background_services():
            monkeypatch.setattr(BashSession(), "close", close)
            if original is not None:
                raise original

    task = asyncio.create_task(invoke())
    try:
        await asyncio.wait_for(closing.wait(), timeout=5)
        for message in ("first cancellation", "second cancellation"):
            task.cancel(message)
            await asyncio.sleep(0)  # deliver each cancellation while close is blocked
            assert not task.done()
        release.set()
        expected = type(original) if original is not None else asyncio.CancelledError
        with pytest.raises(expected) as caught:
            await asyncio.wait_for(task, timeout=5)
        assert finished.is_set()
        if original is not None:
            assert caught.value is original
        else:
            assert caught.value.args == ("first cancellation",)
        if cleanup_failed:
            assert any("cleanup failed" in note for note in caught.value.__notes__)
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)


def _children(pid: int) -> list[int]:
    try:
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text(encoding="utf-8")
        return [int(child) for child in children.split()]
    except OSError:
        return []


def _command_line(pid: int) -> bytes:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return b""


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(") ", 1)[1]
        return not state.startswith("Z")  # a zombie has exited
    except OSError:
        return False


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs /proc to see what a pid runs")
@pytest.mark.asyncio
@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("replaces_bash", [True, False])
async def test_scope_close_after_cancel_preserves_only_an_exec_replacement(
    tmp_path, replaces_bash, staged
):
    """`exec server` replaces bash with the server under bash's own process id. Ending the shell
    while keeping its processes used to kill that id, and with it the process to be kept.

    A staged shell (a task skill's) starts bash through a launcher that execs it. That start
    must not make ordinary bash look like such a replacement: a command that was cut off in a
    staged shell ends with the shell, like in any other."""
    if staged:
        from nooa._pinned_directory import PinnedDirectory

        fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            session = BashSession(_directory=PinnedDirectory(tmp_path, fd))
        finally:
            os.close(fd)
    else:
        session = BashSession(cwd=tmp_path)
    cleanup = set()
    try:
        async with preserve_background_services() as scope:
            scope.adopt(session)
            earlier = int((await session.run("sleep 307 & echo $!"))[0])
            pid = session._process.pid
            cleanup.update((pid, earlier))
            command = ("exec " if replaces_bash else "") + "sleep 308"
            call = asyncio.create_task(session.run(command, timeout=600))
            try:
                async with asyncio.timeout(10):
                    while True:
                        targets = [
                            p
                            for p in (pid, *_children(pid))
                            if _command_line(p).split(b"\0")[:2] == [b"sleep", b"308"]
                        ]
                        if targets:
                            break
                        await asyncio.sleep(0.02)
                cleanup.update(targets)
            finally:
                call.cancel()
                await asyncio.gather(call, return_exceptions=True)
        assert _alive(earlier)
        if replaces_bash:
            assert targets == [pid] and _alive(pid)
        else:
            assert pid not in targets and not any(_alive(p) for p in [pid, *targets])
    finally:
        for process in cleanup:
            with contextlib.suppress(OSError):
                os.kill(process, signal.SIGKILL)


def test_preservation_kill_does_not_kill_process_group(monkeypatch):
    from unittest.mock import Mock

    import nooa.tools._bash_process as module

    session = BashSession(keep_background_on_close=True)
    process = Mock(pid=101, returncode=None)
    session._process_owner.identity = 120
    monkeypatch.setattr(module.process_tree, "process_identity", lambda pid: 120)
    killpg = Mock()
    drain = Mock()
    monkeypatch.setattr(module.os, "killpg", killpg)
    monkeypatch.setattr(module, "_spawn_output_drainer", drain)
    session._process_owner.kill_now(process)
    drain.assert_called_once_with(process)
    process.kill.assert_called_once()
    killpg.assert_not_called()


@pytest.mark.parametrize("current", [None, 121])
async def test_close_never_signals_missing_or_reused_root(monkeypatch, current):
    from unittest.mock import Mock

    import nooa.tools._bash_process as module

    owner = BashSession()._process_owner
    process = owner.process = Mock(pid=101, returncode=None)
    owner.identity = 120
    monkeypatch.setattr(module.process_tree, "process_identity", lambda pid: current)
    monkeypatch.setattr(module.process_tree, "exited", lambda pid: False)
    killpg = Mock()
    monkeypatch.setattr(os, "killpg", killpg)
    monkeypatch.setattr(module.process_tree, "group_members", lambda pid: {})
    if current is None:
        with pytest.raises(RuntimeError, match="ownership"):
            await owner.close()
        assert owner.process is process
    else:
        # A different start time proves the original host exited; no group remains.
        await owner.close()
        assert owner.process is None
    killpg.assert_not_called()
    process.kill.assert_not_called()
