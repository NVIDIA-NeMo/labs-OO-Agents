# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A call cancelled mid-command (e.g. by a python_cell timeout) must not break the session.

Before the fix the cancelled call's output readers kept consuming bash's pipes, so every later
command returned empty stdout/stderr, and the next command first waited behind the abandoned one.
Now the next call stops the abandoned command as a timeout would, in the same bash.
"""

import asyncio
import os
import shlex
import signal
import sys
import time
from pathlib import Path

import pytest

import nooa.tools._bash_session as bash_session
from nooa.tools import BashSession, process_tree
from tests.process_liveness import alive as _alive
from tests.process_liveness import wait_pid


async def _wait_dead(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        await asyncio.sleep(0.05)
    return False


async def _abandon(session: BashSession, command: str, ready: Path | None = None) -> None:
    """Cancel a call while ``command`` runs (after it writes ``ready``), as a cell timeout does."""
    call = asyncio.create_task(session.run(command, timeout=60))
    if ready is not None:
        await wait_pid(ready)
    await asyncio.sleep(0.2)
    assert not call.done(), "the command finished before the cancel"
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call


@pytest.fixture
def reap():
    pids: list[int] = []
    yield pids
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


async def test_commands_after_a_cancelled_call_return_their_output(tmp_path):
    s = BashSession(cwd=tmp_path)
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(s.run("sleep 30", timeout=60), timeout=0.5)
        t0 = time.monotonic()
        out, err, code = await s.run("echo hello; echo oops >&2", timeout=10)
        assert (out, err, code) == ("hello", "oops", 0)
        assert time.monotonic() - t0 < 2  # did not wait behind `sleep 30` or restart bash
        out, _, code = await s.run("pwd")
        assert (out, code) == (str(tmp_path.resolve()), 0)
    finally:
        await s.close()


@pytest.mark.parametrize("keep_background", [False, True])
async def test_recovery_keeps_the_shell_and_stops_only_the_abandoned_command(
    tmp_path, reap, keep_background
):
    """Variables, functions and earlier background jobs survive; the abandoned command does not.

    With keep_background_on_close too: restarting bash there took 3 s or more and left the
    abandoned command running.
    """
    s = BashSession(cwd=tmp_path, keep_background_on_close=keep_background)
    pid_file = tmp_path / "abandoned.pid"
    try:
        out, _, _ = await s.run("export FOO=bar; f() { echo fn-ok; }; sleep 60 & echo $!")
        job = int(out.split()[-1])
        reap.append(job)
        bash = s._process.pid
        await _abandon(s, f"sh -c 'echo $$ > {pid_file}; exec sleep 30'", ready=pid_file)
        abandoned = int(pid_file.read_text())
        reap.append(abandoned)

        t0 = time.monotonic()
        out, err, code = await s.run('echo "$FOO"; f; echo $$', timeout=10)

        assert (out.splitlines(), err, code) == (["bar", "fn-ok", str(bash)], "", 0)
        assert time.monotonic() - t0 < 2
        assert await _wait_dead(abandoned, 2)
        assert _alive(job)
        # Then end the job: a kept one would make close() wait for its pipes.
        os.kill(job, signal.SIGKILL)
        assert await _wait_dead(job)
    finally:
        await s.close()


async def test_cancel_while_the_script_is_written(tmp_path):
    """A cancel in drain() (e.g. a large script bash has not read yet) is not missed."""
    s = BashSession(cwd=tmp_path)
    try:
        await s.run("true")
        writer = s._process.stdin
        drain = writer.drain

        async def blocked_drain() -> None:
            await asyncio.Event().wait()

        writer.drain = blocked_drain
        try:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(s.run("sleep 3; echo old", timeout=60), timeout=0.3)
        finally:
            writer.drain = drain
        # Before: the old command's output and exit code (0) came back for this one.
        out, err, code = await s.run("echo new; (exit 7)", timeout=10)
        assert (out, err, code) == ("new", "", 7)
    finally:
        await s.close()


async def test_a_command_that_finished_meanwhile_keeps_its_effects_and_loses_its_output(tmp_path):
    s = BashSession(cwd=tmp_path)
    try:
        await _abandon(s, "sleep 0.5 && echo late && echo late-err >&2 && export DONE=1")
        await asyncio.sleep(1.0)  # it ends on its own: there is nothing to stop
        out, err, code = await s.run('echo "next $DONE"', timeout=10)
        assert (out, err, code) == ("next 1", "", 0)
    finally:
        await s.close()


async def test_a_job_started_by_a_command_that_finished_meanwhile_survives_a_timeout(
    tmp_path, reap
):
    """Recovery records the finished command's background jobs, as a finished command does."""
    s = BashSession(cwd=tmp_path)
    pid_file = tmp_path / "job.pid"
    try:
        await _abandon(s, f"sleep 300 & echo $! > {pid_file}; sleep 1", ready=pid_file)
        job = int(pid_file.read_text())
        reap.append(job)
        await asyncio.sleep(1.5)  # the command ends on its own, leaving its job running
        _, _, code = await s.run("sleep 30", timeout=0.5)
        assert code == 124
        assert _alive(job)  # before: not yet a known job, so the timeout killed it
    finally:
        await s.close()


async def test_a_record_the_cancelled_call_began_reading_still_names_the_jobs(tmp_path, reap):
    """The cancel lands after the call read the exit code: recovery still gets the whole record."""
    s = BashSession(cwd=tmp_path)
    pid_file = tmp_path / "job.pid"
    try:
        await s.run("pwd() { builtin pwd; sleep 1; }")  # holds the record after its exit code
        await _abandon(s, f"sleep 300 & echo $! > {pid_file}", ready=pid_file)
        job = int(pid_file.read_text())
        reap.append(job)
        await asyncio.sleep(1.5)
        _, _, code = await s.run("sleep 30", timeout=0.5)
        assert code == 124
        assert _alive(job)  # before: the partial record was dropped, so the timeout killed it
    finally:
        await s.close()


@pytest.mark.parametrize("streamed", [False, True])
async def test_a_job_started_by_a_call_cancelled_in_its_output_drain_survives_a_timeout(
    tmp_path, reap, streamed
):
    """The command has answered, but the call is cancelled reading the job's output after it."""
    s = BashSession(cwd=tmp_path)
    pid_file = tmp_path / "server.pid"
    # A job that logs nonstop keeps the drain after the sentinel busy for its whole budget.
    command = f"(while :; do echo 'GET / 200'; sleep 0.01; done) & echo $! > {pid_file}"

    async def call() -> None:
        if streamed:
            async for _ in s.run_stream(command, timeout=60):
                pass
        else:
            await s.run(command, timeout=60)

    try:
        await s.run("true")
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(call(), timeout=0.2)
        job = int(pid_file.read_text())
        reap.append(job)
        _, _, code = await s.run("sleep 30", timeout=0.5)
        assert code == 124
        assert _alive(job)  # before: not yet a known job, so the timeout killed it
    finally:
        await s.close()


async def test_a_cancelled_recovery_is_taken_up_by_the_next_call(tmp_path, reap, monkeypatch):
    """The call that stops the abandoned command can be cancelled too, and leaks nothing."""
    monkeypatch.setattr(bash_session, "_SIGTERM_GRACE", 1.0)
    s = BashSession(cwd=tmp_path)
    pid_file = tmp_path / "abandoned.pid"
    ignores_term = (
        "import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    )
    try:
        await s.run("export KEEP=yes")
        command = f"{shlex.quote(sys.executable)} -c {shlex.quote(ignores_term)}"
        await _abandon(s, command, ready=pid_file)
        abandoned = int(pid_file.read_text())
        reap.append(abandoned)
        with pytest.raises(TimeoutError):  # cancelled within the SIGTERM grace
            await asyncio.wait_for(s.run("echo second", timeout=10), timeout=0.5)

        out, err, code = await s.run('echo "third $KEEP"', timeout=10)

        assert (out, err, code) == ("third yes", "", 0)
        assert await _wait_dead(abandoned, 2)
    finally:
        await s.close()


async def test_a_child_orphaned_by_a_cancelled_recovery_is_killed_by_the_next_call(
    tmp_path, reap, monkeypatch
):
    """Its parent dies on SIGTERM, so bash answers, but the child it captured still gets SIGKILL."""
    monkeypatch.setattr(bash_session, "_SIGTERM_GRACE", 1.0)
    s = BashSession(cwd=tmp_path)
    pid_file = tmp_path / "child.pid"
    ignores_term = (
        "import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    )
    try:
        child = f"{shlex.quote(sys.executable)} -c {shlex.quote(ignores_term)}"
        # The parent outlives SIGTERM by 1 s, so the cancel below lands before bash answers.
        parent = f"trap 'sleep 1; exit 0' TERM; {child} & wait; wait"
        await _abandon(s, f"sh -c {shlex.quote(parent)}", ready=pid_file)
        orphan = int(pid_file.read_text())
        reap.append(orphan)
        with pytest.raises(TimeoutError):  # cancelled within the SIGTERM grace
            await asyncio.wait_for(s.run("echo second", timeout=10), timeout=0.5)
        await asyncio.sleep(1.5)  # the parent has exited: bash's answer waits, the child lives

        out, err, code = await s.run("echo third", timeout=10)

        assert (out, err, code) == ("third", "", 0)
        assert await _wait_dead(orphan, 2)
    finally:
        await s.close()


async def test_close_kills_a_cancelled_escalations_targets_but_keeps_background_jobs(
    tmp_path, reap, monkeypatch
):
    """keep_background_on_close spares earlier jobs, not the abandoned command's own child."""
    monkeypatch.setattr(bash_session, "_SIGTERM_GRACE", 1.0)
    s = BashSession(cwd=tmp_path, keep_background_on_close=True)
    pid_file = tmp_path / "child.pid"
    ignores_term = (
        "import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    )
    try:
        out, _, _ = await s.run("sleep 60 & echo $!", timeout=10)
        job = int(out)
        reap.append(job)
        child = f"{shlex.quote(sys.executable)} -c {shlex.quote(ignores_term)}"
        parent = f"trap 'sleep 1; exit 0' TERM; {child} & wait; wait"
        await _abandon(s, f"sh -c {shlex.quote(parent)}", ready=pid_file)
        orphan = int(pid_file.read_text())
        reap.append(orphan)
        with pytest.raises(TimeoutError):  # cancelled within the SIGTERM grace
            await asyncio.wait_for(s.run("echo second", timeout=10), timeout=0.5)
        await asyncio.sleep(1.5)  # the parent has exited, the child lives
    finally:
        await s.close()

    assert await _wait_dead(orphan, 2)  # before: it kept running after close()
    assert _alive(job)


async def test_a_target_close_could_not_check_is_retried_by_the_next_call(
    tmp_path, reap, monkeypatch
):
    """close() keeps a target it skipped, so the next call can still kill it."""
    proc = await asyncio.create_subprocess_exec("sleep", "60")
    reap.append(proc.pid)
    identity = process_tree.process_identity(proc.pid)
    s = BashSession(cwd=tmp_path)
    try:
        await s.run("true")
        s._process_owner.retained = {proc.pid: identity}
        real_start_time = process_tree.process_identity
        monkeypatch.setattr(process_tree, "process_identity", lambda pid: None)
        old = s._process
        with pytest.raises(RuntimeError, match="ownership"):
            await s.close()
        with pytest.raises(RuntimeError, match="cleanup is incomplete"):
            await s.run("true")
        assert s._process is old and _alive(old.pid) and _alive(proc.pid)
        monkeypatch.setattr(process_tree, "process_identity", real_start_time)
        await s.close()
        await s.run("true")
        await asyncio.wait_for(proc.wait(), 2)
    finally:
        await s.close()


async def test_a_recovery_cancelled_after_the_command_answered_resets_the_session(
    tmp_path, monkeypatch
):
    """Its output and leftover processes may remain: the next call must not inherit them."""
    s = BashSession(cwd=tmp_path)
    try:
        await _abandon(s, "sleep 0.5; echo late")
        await asyncio.sleep(1.0)  # it ends on its own, its output still unread
        bash = s._process.pid
        drain = bash_session._drain_remaining

        async def stuck_drain(streams, chunk_size):
            await asyncio.Event().wait()
            yield 0, b""

        monkeypatch.setattr(bash_session, "_drain_remaining", stuck_drain)
        with pytest.raises(TimeoutError):  # cancelled in the drain, after the sentinel
            await asyncio.wait_for(s.run("echo second", timeout=10), timeout=0.5)
        monkeypatch.setattr(bash_session, "_drain_remaining", drain)

        out, err, code = await s.run("echo new", timeout=10)

        assert (out, err, code) == ("new", "", 0)  # before: "late\nnew"
        assert s._process.pid != bash
    finally:
        await s.close()


async def test_snapshot_cwd_env_leaves_a_needed_reset_to_the_next_call(tmp_path, monkeypatch):
    """A recovery cancelled after the command answered needs a reset; a snapshot must not do it."""
    s = BashSession(cwd=tmp_path)
    try:
        await s.run("export KEPT=yes")
        await _abandon(s, "sleep 0.5; echo late")
        await asyncio.sleep(1.0)
        bash = s._process.pid
        drain = bash_session._drain_remaining

        async def stuck_drain(streams, chunk_size):
            await asyncio.Event().wait()
            yield 0, b""

        monkeypatch.setattr(bash_session, "_drain_remaining", stuck_drain)
        with pytest.raises(TimeoutError):  # cancelled in the drain, after the sentinel
            await asyncio.wait_for(s.run("echo second", timeout=10), timeout=0.5)
        monkeypatch.setattr(bash_session, "_drain_remaining", drain)

        assert await s.snapshot_cwd_env() is None
        assert s._process.pid == bash  # not reset

        out, _, code = await s.run('echo "${KEPT:-unset}"', timeout=10)
        assert (out, code) == ("unset", 0)  # the next call resets, as before
        assert s._process.pid != bash
    finally:
        await s.close()


async def test_snapshot_cwd_env_ends_the_abandoned_command_and_reads_its_context(tmp_path, reap):
    s = BashSession(cwd=tmp_path)
    (tmp_path / "sub").mkdir()
    pid_file = tmp_path / "abandoned.pid"
    try:
        await s.run("export FOO=bar")
        # The cancelled command changed directory and exported a variable before it hung.
        await _abandon(
            s,
            f"cd sub; export LATE=set; sh -c 'echo $$ > {pid_file}; exec sleep 30'",
            ready=pid_file,
        )
        abandoned = int(pid_file.read_text())
        reap.append(abandoned)
        assert s.cwd == tmp_path  # the tracked directory is stale until recovery

        snapshot = await s.snapshot_cwd_env()

        assert await _wait_dead(abandoned, 2)
        assert snapshot is not None
        cwd, env = snapshot
        assert cwd == str(tmp_path / "sub")
        assert env["FOO"] == "bar" and env["LATE"] == "set"
        out, _, code = await s.run("echo ok", timeout=10)
        assert (out, code) == ("ok", 0)
    finally:
        await s.close()


async def test_run_stream_after_a_cancelled_call(tmp_path):
    s = BashSession(cwd=tmp_path)

    async def consume(command):
        return [item async for item in s.run_stream(command, timeout=60)]

    try:
        await s.run("export FOO=bar")
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(consume("sleep 30"), timeout=0.5)
        items = await asyncio.wait_for(consume('echo "streamed $FOO"'), timeout=10)
        assert ("stdout", "streamed bar\n") in items and items[-1] == ("__done__", "0,0")
    finally:
        await s.close()


async def test_call_cancelled_as_its_sentinel_arrives_leaves_the_sentinel_to_recovery():
    # The sentinel reaches the reader in the loop iteration in which the call is
    # cancelled. A read that had taken the line would lose it, and recovery would stop,
    # as timed out, a command that had finished. No bash is needed: only the reader.
    session = BashSession()
    reader = session._control_reader = asyncio.StreamReader()
    session._outstanding_sentinel = "sentinel"
    call = asyncio.create_task(session._read_control_until("sentinel", 30))
    while reader._waiter is None:  # until the call waits for its control line
        await asyncio.sleep(0)
    await asyncio.sleep(0)
    reader.feed_data(b"sentinel\n")
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert session._outstanding_sentinel == "sentinel"

    assert await session._read_control_until("sentinel", 1.0) == ([], False)
    assert session._outstanding_sentinel is None
