# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Background-job lifecycle: timeouts spare earlier jobs; close() may keep them."""

import asyncio
import contextlib
import gc
import os
import shlex
import signal
import subprocess
import sys
import time

import pytest

from nooa.tools import BashSession, process_tree
from nooa.tools.shell_lifecycle import preserve_background_services
from tests.process_liveness import alive as _alive
from tests.process_liveness import wait_pid


async def _wait_dead(pid: int, timeout: float = 5.0) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if not _alive(pid):
            return True
        await asyncio.sleep(0.05)
    return False


async def _wait_group_gone(pgid: int, timeout: float = 5.0) -> bool:
    """Wait until no process (zombies aside) is left in the process group."""

    def members() -> list[int]:
        output = subprocess.check_output(["ps", "-A", "-o", "pid=,pgid=,stat="], timeout=3)
        return [
            int(pid)
            for pid, group, state in (line.split() for line in output.splitlines())
            if int(group) == pgid and not state.startswith(b"Z")
        ]

    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if not members():
            return True
        await asyncio.sleep(0.05)
    return False


async def _wait_command(pid: int, name: str = "sleep", timeout: float = 5.0) -> None:
    """Wait until ``pid`` runs ``name``: a new job is a copy of bash until it has exec'd."""
    async with asyncio.timeout(timeout):
        while process_tree.command_name(pid) != name:
            await asyncio.sleep(0.01)


async def _start_job(session: BashSession, command: str) -> int:
    stdout, _, code = await session.run(f"{command} & echo $!")
    assert code == 0
    return int(stdout.split()[-1])


@pytest.fixture
def reap():
    pids: list[int] = []
    yield pids
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.fixture
def collected():
    """Collect what earlier tests left, before this test has a session to drop.

    An asyncio transport of a closed loop raises in its ``__del__``, and pytest
    keeps that exception: raised while a session runs, its frames would hold it.
    """
    gc.collect()


async def test_tracks_background_job_pids(tmp_path, reap):
    session = BashSession(cwd=tmp_path)
    try:
        pid = await _start_job(session, "sleep 60")
        reap.append(pid)
        assert pid in session._background_pids
        await session.run("true")
        assert pid in session._background_pids
    finally:
        await session.close()


async def test_timeout_spares_earlier_background_jobs(tmp_path, reap):
    session = BashSession(cwd=tmp_path)
    try:
        pid = await _start_job(session, "sleep 60")
        reap.append(pid)

        _, _, code = await session.run("sleep 30", timeout=0.5)

        assert code == 124
        assert _alive(pid)
        stdout, _, code = await session.run("echo still-usable")
        assert (stdout, code) == ("still-usable", 0)
    finally:
        await session.close()


@pytest.mark.parametrize("pipeline", [False, True])
async def test_timeout_kills_nested_command_but_spares_earlier_job(
    tmp_path, reap, pipeline, monkeypatch, process_tree_backend
):
    """A TERM-resistant grandchild must not survive its parent's early exit."""
    spawn = asyncio.create_subprocess_exec

    async def without_ps(command, *args, **kwargs):
        if command == "ps":
            raise FileNotFoundError("ps is absent in the task image")
        return await spawn(command, *args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", without_ps)
    session = BashSession(cwd=tmp_path, keep_background_on_close=True)
    pid_file = tmp_path / "child.pid"
    child = (
        "import os, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    )
    parent = f"import subprocess, time; subprocess.Popen([{sys.executable!r}, '-c', {child!r}]); time.sleep(60)"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(parent)}"
    if pipeline:
        command += " | cat"
    try:
        earlier = await _start_job(session, "(sleep 60 & echo $! > service-child; wait)")
        service_child = await wait_pid(tmp_path / "service-child")
        reap.extend((earlier, service_child))
        running = asyncio.create_task(session.run(command, timeout=1.0))
        try:
            nested = await wait_pid(pid_file)
            reap.append(nested)
        finally:
            _, _, code = await running
        assert code == 124
        assert await _wait_dead(nested)
        assert _alive(earlier) and _alive(service_child)
        stdout, _, code = await session.run("echo recovered")
        assert (stdout, code) == ("recovered", 0)
    finally:
        await session.close()


async def test_failed_timeout_recovery_stops_exec_but_keeps_earlier_job(
    tmp_path, reap, monkeypatch
):
    from nooa.tools import _bash_session

    monkeypatch.setattr(_bash_session, "_SIGTERM_GRACE", 0.1)
    monkeypatch.setattr(_bash_session, "_SIGKILL_GRACE", 0.1)
    async with asyncio.timeout(20), preserve_background_services(), BashSession(cwd=tmp_path) as s:
        earlier = await _start_job(s, "sleep 60 >/dev/null 2>&1")
        reap.append(earlier)
        foreground = int((await s.run("echo $$"))[0])
        reap.append(foreground)
        _, _, code = await s.run("trap '' INT; exec sleep 60", timeout=0.3)
        assert code == 124 and await _wait_dead(foreground, timeout=2)
        assert (await s.run("echo restarted"))[0] == "restarted"
    assert _alive(earlier)


@pytest.mark.parametrize("keep_background, interrupt", [(False, False), (True, True)])
async def test_foreground_handoff_never_overrides_default_cleanup_or_interrupt(
    tmp_path, reap, keep_background, interrupt
):
    async with (
        asyncio.timeout(15),
        BashSession(cwd=tmp_path, keep_background_on_close=keep_background) as session,
    ):
        pid = int((await session.run("echo $$"))[0])
        reap.append(pid)
        call = asyncio.create_task(session.run("echo ready > started; exec sleep 30"))
        try:
            while not (tmp_path / "started").exists():
                await asyncio.sleep(0.01)
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)
            await session.close(leave_foreground=True, interrupt=interrupt)
            assert await _wait_dead(pid, timeout=2)
        finally:
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)


async def test_cancelled_init_stops_exec_service_and_child(tmp_path, reap):
    # The shell is not ready yet: cancelling start() is not a service handoff.
    (tmp_path / "init.sh").write_text("sleep 60 & echo $$ $! > init.pids; wait\n")
    s = BashSession(cwd=tmp_path, init_command="exec bash init.sh", keep_background_on_close=True)
    start = asyncio.create_task(s.start())
    try:
        pidfile = tmp_path / "init.pids"
        async with asyncio.timeout(5):
            while not pidfile.exists() or not pidfile.read_text().strip():
                await asyncio.sleep(0.02)
        host, child = map(int, pidfile.read_text().split())
        reap.extend([host, child])
        start.cancel()
        with pytest.raises(asyncio.CancelledError):
            await start
        assert await _wait_dead(host, 1)
        assert await _wait_dead(child, 1)
    finally:
        start.cancel()
        await asyncio.gather(start, return_exceptions=True)
        await s.close()


@pytest.mark.parametrize("preserve", [True, False])
async def test_reset_does_not_release_command_tail(tmp_path, reap, preserve, process_tree_backend):
    session = BashSession(cwd=tmp_path, keep_background_on_close=preserve)
    async with session:
        await session.run("trap ':' TERM")  # a normal TERM group-close can resume the command
        call = asyncio.create_task(
            session.run("sh -c 'echo $$ > ready; exec sleep 60'; echo bad > tail")
        )
        try:
            async with asyncio.timeout(5):
                while not (tmp_path / "ready").exists() or not (tmp_path / "ready").read_text():
                    await asyncio.sleep(0.01)
            child = int((tmp_path / "ready").read_text())
            reap.append(child)
        finally:
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)
        await session.reset()
        assert await _wait_dead(child)
        assert not (tmp_path / "tail").exists()
        assert (await session.run("echo ready"))[0] == "ready"


async def test_escalation_skips_changed_identity(monkeypatch):
    from unittest.mock import AsyncMock, Mock, call

    s = BashSession()
    monkeypatch.setattr(s, "_command_descendants", Mock(side_effect=[{102: 120}, {103: 130}]))
    s._control_reader = AsyncMock()
    s._control_reader.readline.return_value = b"done\n"
    identities = {102: 120, 103: 130}
    monkeypatch.setattr(process_tree, "process_identity", identities.get)
    kill = Mock(side_effect=lambda pid, sig: identities.update({pid: identities[pid] + 1}))
    monkeypatch.setattr(os, "kill", kill)
    assert await s._interrupt_and_recover(Mock(pid=101), "done", 1.0)
    assert kill.call_args_list == [call(102, signal.SIGTERM), call(103, signal.SIGKILL)]


async def _abandon_service(session, tmp_path, reap):
    """Leave a bash service running at the host PID after cancelling run()."""
    earlier = await _start_job(session, "sleep 60 >/dev/null 2>&1")
    reap.append(earlier)
    host = session._process.pid
    reap.append(host)
    (tmp_path / "service.sh").write_text("sleep 60 & echo $! > child.pid; wait\n")
    call = asyncio.create_task(session.run("exec /bin/bash ./service.sh"))
    try:
        pidfile = tmp_path / "child.pid"
        async with asyncio.timeout(5):
            while not pidfile.exists() or not pidfile.read_text().strip():
                await asyncio.sleep(0.02)
        child = int(pidfile.read_text())
        reap.append(child)
        return earlier, host, child
    finally:
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)


@pytest.mark.skipif(sys.platform != "linux", reason="uses /proc for process identity")
@pytest.mark.timeout(20)
@pytest.mark.parametrize("action", ["close", "drop", "reset", "loop-change"])
def test_bash_service_handoff_vs_restart(tmp_path, reap, action):
    session = BashSession(cwd=tmp_path, keep_background_on_close=True)
    with asyncio.Runner() as original, asyncio.Runner() as replacement:
        earlier, host, child = original.run(_abandon_service(session, tmp_path, reap))
        runner = replacement if action == "loop-change" else original
        try:
            if action == "drop":
                finalizer = session._process_owner._finalizer
                del session
                gc.collect()
                assert not finalizer.alive
            elif action == "close":
                runner.run(session.close())
            else:
                if action == "reset":
                    runner.run(session.reset())
                new_pid, _, status = runner.run(session.run("echo $$"))
                assert status == 0 and int(new_pid) != host
                assert runner.run(_wait_dead(host, timeout=2))
                assert runner.run(_wait_dead(child, timeout=2))
            assert _alive(earlier)
            if action in ("close", "drop"):
                assert _alive(host) and _alive(child)
        finally:
            for pid in reap:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
            reap.clear()
            if action != "drop":
                runner.run(session.close())
            # Let the transports observe the exits on the loop that owns them.
            original.run(asyncio.sleep(0.05))


async def test_close_kills_background_jobs_by_default(tmp_path, reap):
    session = BashSession(cwd=tmp_path)
    pid = await _start_job(session, "nohup sleep 60 >/dev/null 2>&1")
    reap.append(pid)

    await session.close()

    assert await _wait_dead(pid)


async def test_close_can_keep_background_jobs(tmp_path, reap):
    session = BashSession(cwd=tmp_path, keep_background_on_close=True)
    pid = await _start_job(session, "sleep 60")
    reap.append(pid)
    bash_pid = session._process.pid

    await session.close()

    assert await _wait_dead(bash_pid)
    assert _alive(pid)


async def test_drop_ends_the_process_group_by_default(tmp_path, reap, collected):
    session = BashSession(cwd=tmp_path)
    pid = await _start_job(session, "sleep 60")
    reap.append(pid)
    bash_pid = session._process.pid
    assert _alive(bash_pid) and _alive(pid)
    # bash leads its own group, which the job shares.
    assert os.getpgid(bash_pid) == os.getpgid(pid) == bash_pid

    del session
    gc.collect()

    assert await _wait_group_gone(bash_pid)


async def test_drop_can_keep_background_jobs(tmp_path, reap, collected):
    session = BashSession(cwd=tmp_path, keep_background_on_close=True)
    pid = await _start_job(session, "sleep 60")
    reap.append(pid)
    bash_pid = session._process.pid
    assert _alive(bash_pid) and _alive(pid)

    del session
    gc.collect()

    assert await _wait_dead(bash_pid)
    assert not await _wait_dead(pid, timeout=0.5)


async def test_drop_after_reset_ends_the_new_process_group(tmp_path, reap, collected):
    """reset() replaces bash: the drop must end the bash that is running now."""
    session = BashSession(cwd=tmp_path)
    await session.run("true")
    first = session._process.pid
    await session.reset()
    pid = await _start_job(session, "sleep 60")
    reap.append(pid)
    second = session._process.pid
    assert second != first
    assert await _wait_group_gone(first)
    assert _alive(second) and _alive(pid)

    del session
    gc.collect()

    assert await _wait_group_gone(second)


async def test_drop_under_preserve_scope_keeps_services(tmp_path, reap):
    """The scope holds a dropped session: its exit ends bash, and the service survives."""
    async with preserve_background_services():
        session = BashSession(cwd=tmp_path)  # the scope, not the session, sets the policy
        pid = await _start_job(session, "sleep 60")
        reap.append(pid)
        bash_pid = session._process.pid

        del session
        gc.collect()

        assert not await _wait_dead(bash_pid, timeout=0.5)
        assert _alive(pid)

    assert await _wait_dead(bash_pid)
    assert not await _wait_dead(pid, timeout=0.5)


async def test_close_detaches_the_finalizer(tmp_path):
    session = BashSession(cwd=tmp_path)
    await session.run("true")
    finalizer = session._process_owner._finalizer
    assert finalizer.alive

    await session.close()

    assert not finalizer.alive
    assert session._process_owner.process is None


async def test_attach_detaches_an_earlier_finalizer():
    from unittest.mock import Mock

    from nooa.tools._bash_process import _BashProcess

    class Session:
        pass

    owner, session = _BashProcess(keep_background=False), Session()
    owner.attach(session, Mock(pid=os.getpid(), returncode=None))
    first = owner._finalizer
    owner.attach(session, Mock(pid=os.getpid(), returncode=None))

    assert not first.alive
    assert owner._finalizer.alive
    owner._finalizer.detach()
    owner._close_handles()


async def test_drop_after_cancelled_close_ends_bash(tmp_path, reap, collected):
    """A cancelled close() has not ended bash yet, so the finalizer must still do so."""
    session = BashSession(cwd=tmp_path)
    # Both ignore SIGTERM, so close() is still waiting when it is cancelled.
    await session.run("trap '' TERM")
    pid = await _start_job(session, "sleep 60")
    reap.append(pid)
    bash_pid = session._process.pid
    closing = asyncio.create_task(session.close())
    await asyncio.sleep(0.2)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    assert _alive(bash_pid) and _alive(pid)

    del session, closing
    gc.collect()

    assert await _wait_group_gone(bash_pid)


@pytest.mark.parametrize("keep", [False, True])
def test_unclosed_session_ends_bash_at_interpreter_exit(tmp_path, keep):
    """Also with a live reference at exit; a kept job survives and can still write."""
    pids = tmp_path / "pids"
    owner = f"""
import asyncio
from nooa.tools import BashSession, process_tree
from tests.process_liveness import alive as _alive

session = BashSession(cwd={str(tmp_path)!r}, keep_background_on_close={keep})
asyncio.run(session.run("(while echo tick; do sleep 0.05; done) & echo $$ $! > {pids}"))
"""
    subprocess.run([sys.executable, "-c", owner], timeout=30, check=True)
    bash_pid, job = map(int, pids.read_text().split())
    try:
        time.sleep(0.5)
        assert not _alive(bash_pid)
        assert _alive(job) is keep
    finally:
        try:
            os.kill(job, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_kept_job_can_write_after_owner_exits(tmp_path):
    """Output pipes stay drained, so a kept job does not die on EPIPE/SIGPIPE."""
    marker = tmp_path / "ticks"
    pid_file = tmp_path / "job.pid"
    owner = f"""
import asyncio
from nooa.tools import BashSession, process_tree
from tests.process_liveness import alive as _alive

async def main():
    s = BashSession(cwd={str(tmp_path)!r}, keep_background_on_close=True)
    await s.run(
        "(for i in $(seq 40); do echo tick; echo $i > {marker}; sleep 0.05; done) & "
        "echo $! > {pid_file}"
    )
    await s.close()

asyncio.run(main())
"""
    subprocess.run([sys.executable, "-c", owner], timeout=30, check=True)
    job_pid = int(pid_file.read_text())
    try:
        for _ in range(100):
            if not _alive(job_pid):
                break
            time.sleep(0.05)
        assert marker.read_text().strip() == "40"
    finally:
        try:
            os.kill(job_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_pipe_drainer_requires_registration_and_drains_high_fd(monkeypatch):
    import fcntl
    import resource
    from unittest.mock import Mock

    from nooa.tools import _bash_process, drain_output_pipes

    if resource.getrlimit(resource.RLIMIT_NOFILE)[0] < 1050:
        pytest.skip("needs an fd above FD_SETSIZE")
    read, write = os.pipe()
    high = fcntl.fcntl(read, fcntl.F_DUPFD, 1025)
    os.close(read)
    with os.fdopen(high, "rb") as reader, os.fdopen(write, "wb") as writer:
        pipe = Mock()
        pipe.get_extra_info.return_value = reader
        with monkeypatch.context() as patch:
            patch.setattr(_bash_process, "_DRAIN_SCRIPT", "raise SystemExit(1)")
            assert not drain_output_pipes([pipe])
        assert drain_output_pipes([pipe])
        reader.close()  # only the adopted high fd remains; write more than pipe capacity
        subprocess.run(
            [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'x' * 2097152)"],
            stdout=writer,
            timeout=3,
            check=True,
        )


@pytest.mark.parametrize("redirect", ["", ">/dev/null 2>&1 3>&-"])
async def test_group_close_stops_term_resistant_child_after_bash_exits(
    tmp_path, reap, redirect, process_tree_backend
):
    session = BashSession(cwd=tmp_path)
    unrelated = await asyncio.create_subprocess_exec("sleep", "60", start_new_session=True)
    try:
        child = await _start_job(
            session, f"(trap '' TERM; echo $BASHPID > ready; exec sleep 60) {redirect}"
        )
        reap.append(child)
        assert await wait_pid(tmp_path / "ready") == child
        await session.close()
        assert not _alive(child) and _alive(unrelated.pid)
    finally:
        unrelated.kill()
        await unrelated.wait()
        await session.close()


async def test_explicit_foreground_transfer_is_not_a_readiness_check(tmp_path, reap):
    s = BashSession(cwd=tmp_path, keep_background_on_close=True)
    call = asyncio.create_task(
        s.run("echo $$ > ready; while [ ! -f go ]; do sleep 0.02; done; touch done")
    )
    try:
        reap.append(await wait_pid(tmp_path / "ready"))
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
        assert await s.close(leave_foreground=True) is True
        assert not (tmp_path / "done").exists()
        (tmp_path / "go").touch()
        async with asyncio.timeout(3):
            while not (tmp_path / "done").exists():
                await asyncio.sleep(0.02)
    finally:
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
        await s.close()


@pytest.mark.parametrize("stream", [False, True])
async def test_interrupt_spares_disowned_service_and_later_child(tmp_path, reap, stream):
    async with BashSession(cwd=tmp_path, keep_background_on_close=True) as session:
        # The service leaves the job table before the next command, and creates
        # its child only after that command has started.
        await session.run(
            "mkfifo begin; (read -r _ < begin; sleep 60 & echo $! > child; wait) & "
            "echo $! > service; disown"
        )
        service = await wait_pid(tmp_path / "service")
        reap.append(service)
        assert service not in session._background_pids
        command = "echo go > begin; sh -c 'echo $$ > target; exec sleep 60'; touch tail"

        async def run():
            if stream:
                async for _ in session.run_stream(command):
                    pass
            else:
                await session.run(command)

        call = asyncio.create_task(run())
        try:
            target = await wait_pid(tmp_path / "target")
            child = await wait_pid(tmp_path / "child")
            reap.extend((target, child))
        finally:
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)
        await session.close(interrupt=True)
        assert not _alive(target) and not (tmp_path / "tail").exists()
        assert _alive(service) and _alive(child)


async def test_cannot_adopt_while_a_builtin_is_recovering(tmp_path, reap, monkeypatch):
    session = BashSession(cwd=tmp_path, keep_background_on_close=True)
    await session.start()
    pid = session._process.pid
    reap.append(pid)
    recovery = asyncio.Event()
    send = process_tree.signal_processes

    def signal_processes(targets, sig):
        sent = send(targets, sig)
        if sent and sig == signal.SIGINT:
            recovery.set()  # recovery will next wait for its sentinel
        return sent

    monkeypatch.setattr(process_tree, "signal_processes", signal_processes)
    call = asyncio.create_task(
        session.run("trap '' INT; while [[ ! -f finish ]]; do :; done", timeout=0.3)
    )
    try:
        await asyncio.wait_for(recovery.wait(), timeout=5)
        reader = session._control_reader
        assert not session._process_owner.retained
        with pytest.raises(RuntimeError, match="transfer.*busy"):
            await session.close(leave_foreground=True)
        assert session._control_reader is reader and session._ready and not session._close_pending
        (tmp_path / "finish").touch()
        assert (await asyncio.wait_for(call, timeout=5))[2] == 124
        assert (await session.run("echo $$"))[0] == str(pid)
    finally:
        (tmp_path / "finish").touch()
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
        await session.close(interrupt=True)


def test_descendants_reject_a_recycled_root(monkeypatch):
    monkeypatch.setattr(process_tree, "_process_rows", lambda: iter([(102, 101, 150)]))
    monkeypatch.setattr(process_tree, "process_identity", lambda pid: 130)
    assert process_tree.descendants((101, 120)) == {}


async def test_close_applies_unread_completion_and_keeps_its_service(tmp_path, reap, monkeypatch):
    session = BashSession(cwd=tmp_path, keep_background_on_close=True)
    async with session:
        reader = session._control_reader
        readline = reader.readline
        queued = asyncio.Event()

        async def hold_record():
            # Read the exit code into the session's partial record, then hold
            # the runner until the rest of the completion has reached its pipe.
            if session._outstanding_record:
                queued.set()
                await asyncio.Event().wait()
            return await readline()

        with monkeypatch.context() as patch:
            patch.setattr(reader, "readline", hold_record)
            call = asyncio.create_task(session.run("sleep 60 >/dev/null 2>&1 & echo $! > pid"))
            try:
                await asyncio.wait_for(queued.wait(), 3)
                pid = await wait_pid(tmp_path / "pid")
                reap.append(pid)
            finally:
                call.cancel()
                await asyncio.gather(call, return_exceptions=True)
        assert session._outstanding_record == ["0"]
        host = session._process.pid
        await session.close()
        assert not _alive(host) and _alive(pid)


async def test_preserved_close_never_reads_from_another_loop(monkeypatch):
    from unittest.mock import AsyncMock, Mock

    session = BashSession(keep_background_on_close=True)
    prior = asyncio.new_event_loop()
    try:
        session._started_on_loop = prior
        session._control_reader = asyncio.StreamReader(loop=prior)
        session._outstanding_sentinel = "pending"
        owner = session._process_owner
        owner.process = Mock(returncode=None, pid=os.getpid())  # a process that runs
        monkeypatch.setattr(owner, "replaced", lambda proc: True)
        close = AsyncMock()
        monkeypatch.setattr(owner, "close", close)
        await session.close()
        # Ordinary close still permits handoff of an abandoned exec host.
        close.assert_awaited_once_with(interrupt=False, leave_foreground=False)
    finally:
        prior.close()


async def test_reset_after_bash_exit_leaves_its_background_job_running(tmp_path, reap):
    # Bash exits by itself only after its foreground returned: what is left is background work.
    async with BashSession(cwd=tmp_path) as session:
        child = await _start_job(session, "sleep 60 >/dev/null 2>&1 3>&-")
        reap.append(child)
        old = session._process.pid
        await session.run("exit")
        await session.reset()
        assert _alive(child)
        assert int((await session.run("echo $$"))[0]) != old
    assert _alive(child)


@pytest.mark.parametrize("keep", [False, True], ids=["default", "preserved"])
async def test_next_command_leaves_a_job_started_as_bash_exits(tmp_path, reap, keep, caplog):
    # The job starts in the command that ends bash, so no job record names it; it has
    # closed the control pipe. No kernel support for process-group pidfds is needed.
    async with BashSession(cwd=tmp_path, keep_background_on_close=keep) as session:
        await session.run("sleep 30 >/dev/null 2>&1 3>&- & echo $! > pid; exit")
        child = await wait_pid(tmp_path / "pid")
        reap.append(child)
        await _wait_command(child)
        assert session.left_running() == {child: "sleep"}
        with caplog.at_level("WARNING", logger="nooa.tools._bash_process"):
            stdout, _, code = await session.run("echo recovered")
        assert (stdout, code) == ("recovered", 0)
        assert f"left running, not stopped: {child} (sleep)" in caplog.text
        assert _alive(child) and session.left_running() == {}
    assert _alive(child)


@pytest.mark.parametrize("keep", [False, True], ids=["default", "preserved"])
async def test_bash_is_seen_as_ended_as_soon_as_the_command_that_ended_it_returns(
    tmp_path, reap, keep, monkeypatch
):
    # An exiting bash closes the control pipe before the process table shows it as
    # exited. Here that takes three more looks; the caller must not see the gap.
    async with BashSession(cwd=tmp_path, keep_background_on_close=keep) as session:
        owner = session._process_owner
        ended, lag = owner._ended, 3

        def ended_late(proc):
            nonlocal lag
            if ended(proc) and lag:
                lag -= 1
                return False
            return ended(proc)

        monkeypatch.setattr(owner, "_ended", ended_late)
        # The job closed the control pipe, so the pipe reaches end of file when bash exits.
        _, _, code, timed_out = await session.run_with_timeout_flag(
            "sleep 30 >/dev/null 2>&1 3>&- & echo $! > pid; exit", timeout=20
        )
        ended_now, left = session.bash_ended(), set(session.left_running())
        child = await wait_pid(tmp_path / "pid")
        reap.append(child)
        assert (code, timed_out) == (-1, False)
        assert ended_now and left == {child}
    assert _alive(child)


async def test_forced_close_retries_discovery_before_preserving_an_exec_host(
    tmp_path, reap, monkeypatch
):
    async with BashSession(cwd=tmp_path, keep_background_on_close=True) as session:
        host = session._process.pid
        reap.append(host)
        # The marker comes from the replacement shell, not the shell about to exec.
        call = asyncio.create_task(session.run("exec sh -c 'echo $$ > ready; exec sleep 60'"))
        try:
            assert await wait_pid(tmp_path / "ready") == host
        finally:
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)

        def unavailable(proc):
            raise OSError("group discovery unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(session._process_owner, "group_snapshot", unavailable)
            with pytest.raises(OSError, match="group discovery unavailable"):
                await session.close(interrupt=True)
        # An ordinary retry would transfer this exec host unless the force survived.
        await session.close()
        assert not _alive(host)


async def test_group_escalation_refreshes_members_after_grace(monkeypatch):
    from unittest.mock import AsyncMock, Mock, call

    owner = BashSession()._process_owner
    host = owner.process = Mock(pid=101, returncode=None)
    owner.identity = 100
    monkeypatch.setattr(process_tree, "process_identity", {101: 100, 102: 110}.get)
    monkeypatch.setattr(owner, "_confirm_exit", AsyncMock(side_effect=[RuntimeError(), None]))
    monkeypatch.setattr(owner, "_ended", lambda proc: False)
    group_signal = Mock()
    monkeypatch.setattr(os, "killpg", group_signal)
    snapshots = [{101: 100}, {101: 100, 102: 110}, {}]
    monkeypatch.setattr(process_tree, "group_members", lambda pid: snapshots.pop(0))
    send = Mock()
    monkeypatch.setattr(process_tree, "signal_processes", send)
    await owner._close_group(host)
    assert group_signal.call_args_list == [call(101, signal.SIGTERM), call(101, signal.SIGKILL)]
    assert send.call_args_list == [call({101: 100, 102: 110}, signal.SIGKILL)]


async def test_group_number_without_matching_witness_never_authorizes_cleanup(monkeypatch):
    from unittest.mock import Mock

    owner = BashSession()._process_owner
    owner.process = Mock(pid=101, returncode=0)
    owner._members = {102: 110}
    monkeypatch.setattr(process_tree, "group_members", lambda pid: {102: 112})
    send = Mock()
    monkeypatch.setattr(process_tree, "signal_processes", send)
    # Bash had ended before close: what is in a group of that number is left alone.
    await owner.close()
    assert owner.process is None
    send.assert_not_called()


async def test_follow_up_command_runs_when_an_earlier_service_is_unidentifiable(
    tmp_path, reap, monkeypatch
):
    session = BashSession(cwd=tmp_path, keep_background_on_close=True)
    async with session:
        earlier = await _start_job(session, "sleep 60 >/dev/null 2>&1")
        reap.append(earlier)
        # Bash is still identifiable; the service's start time is not readable.
        snapshot = process_tree.group_members
        with monkeypatch.context() as patch:
            patch.setattr(
                process_tree, "group_members", lambda gid: {**snapshot(gid), earlier: None}
            )
            assert await session.run(f"kill -0 {earlier} && echo up") == ("up", "", 0)
        assert _alive(earlier)


async def test_interrupted_preservation_reports_unclassified_survivor(tmp_path, reap, monkeypatch):
    session = BashSession(cwd=tmp_path, keep_background_on_close=True)
    async with session:
        earlier = await _start_job(session, "sleep 60 >/dev/null 2>&1")
        reap.append(earlier)
        call = asyncio.create_task(session.run("sh -c 'echo $$ > target; exec sleep 60'"))
        try:
            target = await wait_pid(tmp_path / "target")
            reap.append(target)
        finally:
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)
        # Model a process joining after the last tree snapshot. A numeric PGID
        # cannot distinguish its origin from a previously established service.
        snapshot = process_tree.group_members
        with monkeypatch.context() as patch:
            patch.setattr(
                process_tree, "group_members", lambda gid: {**snapshot(gid), 123456789: 1}
            )
            with pytest.raises(RuntimeError, match="unclassified survivors"):
                await session.close()
        assert not _alive(target) and _alive(earlier)
        await session.close()


async def test_idle_preserved_close_runs_exit_hook(tmp_path):
    async with BashSession(cwd=tmp_path, keep_background_on_close=True) as session:
        assert (await session.run("trap 'echo exited > marker' EXIT"))[2] == 0
    assert (tmp_path / "marker").read_text().strip() == "exited"


async def test_idle_preserved_close_reads_a_noisy_exit_hook(tmp_path):
    # The completed run() no longer reads bash's pipes; the hook's output exceeds both.
    async with asyncio.timeout(30):
        async with BashSession(cwd=tmp_path, keep_background_on_close=True) as session:
            hook = "head -c 2097152 /dev/zero; head -c 2097152 /dev/zero >&2; touch exited"
            assert (await session.run(f"trap '{hook}' EXIT"))[2] == 0
    assert (tmp_path / "exited").exists()


async def test_overlapping_closes_leave_the_replacement_usable(tmp_path):
    async with asyncio.timeout(10), BashSession(cwd=tmp_path, keep_background_on_close=True) as s:
        # Hold the first close in EOF grace until the second close has entered.
        await s.run("trap 'echo $$ > closing; while [[ ! -f release ]]; do :; done; > done' EXIT")
        entered = asyncio.Event()

        async def close_and_reopen():
            await s.close()
            return await s.run("generation=replacement; echo $$")

        async def second_close():
            entered.set()  # no yield before entering close()
            await s.close()

        async with asyncio.TaskGroup() as tasks:
            reopened = tasks.create_task(close_and_reopen())
            old = await wait_pid(tmp_path / "closing")
            tasks.create_task(second_close())
            await entered.wait()
            (tmp_path / "release").touch()

        pid, stderr, code = reopened.result()
        assert code == 0 and not stderr and int(pid) != old
        assert await s.run('echo "$$ $generation"') == (f"{pid} replacement", "", 0)
        assert (tmp_path / "done").exists()  # neither ordinary close interrupted the EXIT trap


async def test_idle_preserved_close_escalates_stalled_exit_hook(tmp_path, monkeypatch, reap):
    from nooa.tools import _bash_process

    monkeypatch.setattr(_bash_process, "_CLOSE_GRACE", 0.5)
    async with asyncio.timeout(8), BashSession(cwd=tmp_path, keep_background_on_close=True) as s:
        service = await _start_job(s, "sleep 60 >/dev/null 2>&1")
        reap.append(service)
        host = s._process.pid
        await s.run("trap 'sleep 60 & echo $! > child; wait $!; touch tail' EXIT")
        try:
            await s.close()
        finally:
            if (tmp_path / "child").exists():
                reap.append(int((tmp_path / "child").read_text()))
        child = int((tmp_path / "child").read_text())
        assert not _alive(host) and not _alive(child) and _alive(service)
        assert not (tmp_path / "tail").exists()


async def test_cancel_during_exit_hook_retries_as_forced_close(tmp_path, reap):
    async with BashSession(cwd=tmp_path, keep_background_on_close=True) as session:
        await session.run("trap 'sleep 60 & echo $! > child; wait $!; touch tail' EXIT")
        closing = asyncio.create_task(session.close())
        try:
            child = await wait_pid(tmp_path / "child")
            reap.append(child)
        finally:
            closing.cancel()
            await asyncio.gather(closing, return_exceptions=True)
        assert closing.cancelled()
        await asyncio.wait_for(session.close(), timeout=8)
        assert not _alive(child) and not (tmp_path / "tail").exists()


@pytest.mark.parametrize("stage", ["eof", "interrupt"])
async def test_finalizer_keeps_cancelled_close_ownership(monkeypatch, stage):
    from unittest.mock import Mock, call

    from nooa.tools import _bash_process

    # Synthetic process table: one established service, one new foreground
    # child, and a previously retained child whose PID was subsequently reused.
    session = BashSession(keep_background_on_close=True)
    owner = session._process_owner
    host = Mock(pid=101, returncode=None)
    entered = asyncio.Event()
    forced = stage == "interrupt"
    identities = {101: 1, 102: 2, 103: 3, 104: 4, 105: 5}
    monkeypatch.setattr(process_tree, "process_identity", identities.get)
    monkeypatch.setattr(
        process_tree,
        "_process_rows",
        lambda: (
            [(102, 101, 2), (105, 102, 5)] + ([(103, 101, 3)] if forced or entered.is_set() else [])
        ),
    )
    monkeypatch.setattr(owner, "group_snapshot", lambda proc: ({101: 1, 102: 2}, True))
    # The synthetic host is running. Without this the check reads the real process table,
    # where pid 101 exists on some machines and not on others.
    monkeypatch.setattr(process_tree, "exited", lambda pid: False)
    monkeypatch.setattr(_bash_process, "_spawn_output_drainer", Mock(return_value=True))
    # Do not allocate any OS process handles for mock PIDs.
    monkeypatch.setattr(_bash_process, "open", Mock(side_effect=OSError), raising=False)
    owner.attach(session, host)
    session._started_on_loop = asyncio.get_running_loop()
    session._ready = True
    session._background_pids = {102: 2}

    async def hold(proc):
        entered.set()
        await asyncio.Future()

    if forced:
        session._outstanding_sentinel = "pending"
        session._process_owner.retained = {104: 1}
        monkeypatch.setattr(owner, "stop_foreground", hold)
    else:
        monkeypatch.setattr(owner, "exit_on_eof", hold)
    monkeypatch.setattr(owner, "replaced", lambda proc: forced or entered.is_set())
    kill = Mock()
    monkeypatch.setattr(os, "kill", kill)
    closing = asyncio.create_task(session.close(interrupt=forced))
    await asyncio.wait_for(entered.wait(), 2)
    closing.cancel()
    await asyncio.gather(closing, return_exceptions=True)
    assert closing.cancelled()
    if forced:
        host.returncode = 0  # a retained foreground child can outlive Bash
    owner._finalizer()  # invoke the registered callback deterministically
    assert host.kill.call_count == (0 if forced else 1)
    assert kill.call_args_list == [call(103, signal.SIGKILL)]


async def test_idle_close_independent_service_needs_no_reader(tmp_path, reap, monkeypatch):
    from nooa.tools import _bash_process

    async with BashSession(cwd=tmp_path, keep_background_on_close=True) as session:
        service = await _start_job(session, "sleep 60 >/dev/null 2>&1")
        reap.append(service)
        host = session._process.pid
        monkeypatch.setattr(_bash_process, "_drain_output_fds", lambda fds: False)
        await session.close()
        assert _alive(service) and not _alive(host)


async def test_selected_foreground_requires_reader_receipt(tmp_path, monkeypatch):
    from nooa.tools import _bash_process

    async with BashSession(cwd=tmp_path, keep_background_on_close=True) as session:
        call = asyncio.create_task(session.run("echo $$ > ready; while :; do sleep 1; done"))
        try:
            host = await wait_pid(tmp_path / "ready")
        finally:
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)
        with monkeypatch.context() as patch:
            patch.setattr(_bash_process, "_drain_output_fds", lambda fds: False)
            with pytest.raises(RuntimeError, match="transfer bash output pipes"):
                await session.close(leave_foreground=True)
        assert session.running_process[0] == host and _alive(host)
        await session.close(interrupt=True)


async def test_preserved_close_classifies_late_member_with_no_prior_services(monkeypatch):
    from unittest.mock import Mock

    session = BashSession(keep_background_on_close=True)
    session._started_without_services = True
    session._process_owner.retained = {102: 110}
    host = Mock(pid=101, returncode=0)
    groups = [({102: 110, 103: 120}, True), ({}, False)]
    monkeypatch.setattr(session._process_owner, "group_snapshot", lambda proc: groups.pop(0))
    send = Mock()
    monkeypatch.setattr(
        process_tree, "signal_processes", lambda targets, sig: send(targets.copy(), sig)
    )
    monkeypatch.setattr(process_tree, "process_identity", lambda pid: None)
    monkeypatch.setattr(process_tree, "exited", lambda pid: True)
    await session._finish_interrupted_group(host)
    send.assert_called_once_with({102: 110, 103: 120}, signal.SIGKILL)


@pytest.mark.parametrize("after_stop, has_retained", [(False, False), (False, True), (True, True)])
async def test_preserved_close_signals_retained_on_inventory_failure(
    monkeypatch, after_stop, has_retained
):
    from unittest.mock import Mock, call

    session = BashSession(keep_background_on_close=True)
    owner = session._process_owner
    host = owner.process = Mock(pid=101, returncode=None)
    owner.identity = 1
    session._outstanding_sentinel = "pending"
    session._background_pids = {102: 2}
    retained = {103: 3, 104: 4} if has_retained else {}
    owner.retained.update(retained)
    identities = {101: 1, 102: 2, 103: 3, 104: 44}  # service, command, reused PID
    monkeypatch.setattr(process_tree, "process_identity", identities.get)
    monkeypatch.setattr(process_tree, "exited", lambda pid: pid not in identities)
    monkeypatch.setattr(process_tree, "_process_rows", lambda: [])
    events = Mock()

    def stop_host():
        events.stop()
        host.returncode = -signal.SIGKILL

    host.kill.side_effect = stop_host
    monkeypatch.setattr(os, "getsid", lambda _: host.pid)
    monkeypatch.setattr(os, "kill", events.kill)
    snapshots = Mock(side_effect=[{101: 1, 102: 2}, PermissionError("no inventory")])
    if not after_stop:
        snapshots.side_effect = [{101: 1, 102: 2, 105: None}]
    monkeypatch.setattr(process_tree, "group_members", snapshots)
    error, message = (
        (PermissionError, "no inventory") if after_stop else (RuntimeError, "identify every member")
    )
    with pytest.raises(error, match=message):
        await session.close(interrupt=not has_retained)
    expected = [call.stop()] + ([call.kill(103, signal.SIGKILL)] if has_retained else [])
    assert events.mock_calls == expected
    assert owner.retained == retained and owner.process is host
    assert session._close_pending and owner.interrupted.services == {102: 2}

    # A later complete inventory can confirm exit without signalling the service.
    del identities[103]
    monkeypatch.setattr(process_tree, "group_members", lambda _: {102: 2})
    host.stdout = host.stderr = None
    await session.close()
    assert not owner.retained and owner.process is None and not session._close_pending
    assert events.mock_calls == expected


@pytest.mark.parametrize("foreign", [False, True])
async def test_default_close_initial_group_signal_depends_on_loop(monkeypatch, foreign):
    from unittest.mock import Mock, call

    session = BashSession()
    owner = session._process_owner
    host = owner.process = Mock(pid=101, returncode=None)
    owner.identity = 1
    session._started_on_loop = Mock() if foreign else asyncio.get_running_loop()
    events = Mock()
    monkeypatch.setattr(process_tree, "exited", lambda pid: False)
    monkeypatch.setattr(process_tree, "process_identity", {101: 1}.get)
    monkeypatch.setattr(process_tree, "group_members", events.scan)
    events.scan.side_effect = [{101: 1}, {}]

    def terminate(pgid, sig):
        events.signal(pgid, sig)
        host.returncode = -sig

    monkeypatch.setattr(os, "killpg", terminate)
    await session.close()
    expected = signal.SIGKILL if foreign else signal.SIGTERM
    assert events.mock_calls == [call.scan(101), call.signal(101, expected), call.scan(101)]
    assert owner.process is None


@pytest.mark.parametrize("current_identity", [2, None])
async def test_foreign_loop_close_checks_identity_to_confirm_exit(monkeypatch, current_identity):
    from unittest.mock import Mock

    from nooa.tools import _bash_process

    session = BashSession()
    owner = session._process_owner
    host = owner.process = Mock(pid=101, returncode=None)
    owner.identity = 1
    session._started_on_loop = Mock()
    table = {101: 1}
    monkeypatch.setattr(process_tree, "process_identity", table.get)
    monkeypatch.setattr(process_tree, "exited", lambda pid: False)
    monkeypatch.setattr(
        process_tree, "group_members", lambda _: {101: 1} if table[101] == 1 else {}
    )
    monkeypatch.setattr(_bash_process, "_CLOSE_GRACE", 0.05)

    def terminate(pgid, sig):
        table[101] = current_identity  # the old loop never updates host.returncode

    group = Mock(side_effect=terminate)
    monkeypatch.setattr(os, "killpg", group)
    individual = Mock()
    monkeypatch.setattr(os, "kill", individual)
    if current_identity is None:
        with pytest.raises(RuntimeError, match="could not confirm exit"):
            await session.close()
        assert session._close_pending and owner.process is host
        table[101] = 2  # retry gets positive evidence that the host is gone
    await session.close()
    group.assert_called_once_with(101, signal.SIGKILL)
    individual.assert_not_called()
    host.kill.assert_not_called()
    assert owner.process is None and not session._close_pending


@pytest.mark.parametrize("still_restricted", [False, True])
async def test_default_close_with_partial_group_metadata(monkeypatch, still_restricted):
    from unittest.mock import Mock, call

    from nooa.tools import _bash_process

    owner = BashSession()._process_owner
    host = owner.process = Mock(pid=101, returncode=None)
    owner.identity = 1
    owner.retained[104] = 4
    table = {101: 1, 102: None, 103: 3, 104: 4}
    monkeypatch.setattr(_bash_process, "_CLOSE_GRACE", 0.1)
    monkeypatch.setattr(process_tree, "process_identity", table.get)
    monkeypatch.setattr(process_tree, "exited", lambda pid: pid not in table)
    # Model a stable, readable membership list with one unreadable start time.
    monkeypatch.setattr(process_tree, "_USE_PROCFS", True)
    monkeypatch.setattr(
        process_tree.Path, "iterdir", lambda _: [process_tree.Path(str(p)) for p in table]
    )
    monkeypatch.setattr(os, "getpgid", lambda pid: 101 if pid != 104 else 104)
    monkeypatch.setattr(os, "getsid", lambda pid: 101)

    def terminate_group(pgid, sig):
        assert (pgid, sig) == (101, signal.SIGTERM)
        host.returncode = 0
        del table[101]
        if not still_restricted:
            del table[102]

    groups = Mock(side_effect=terminate_group)
    individuals = Mock(side_effect=lambda pid, sig: table.pop(pid))
    monkeypatch.setattr(os, "killpg", groups)
    monkeypatch.setattr(os, "kill", individuals)
    if still_restricted:
        with pytest.raises(RuntimeError, match="cleanup incomplete"):
            await owner.close()
        assert owner.process is host and table == {102: None}
    else:
        await owner.close()
        assert owner.process is None and not table
    groups.assert_called_once_with(101, signal.SIGTERM)
    assert individuals.call_args_list == [call(103, signal.SIGKILL), call(104, signal.SIGKILL)]


@pytest.mark.parametrize("cancel_close", [False, True])
async def test_default_finalizer_keeps_recovery_targets(monkeypatch, cancel_close):
    from unittest.mock import Mock, call

    from nooa.tools import _bash_process

    session = BashSession()
    owner = session._process_owner
    host = Mock(pid=101, returncode=None)
    table = {101: 1, 102: 2, 103: 3, 104: 4}
    monkeypatch.setattr(process_tree, "process_identity", table.get)
    monkeypatch.setattr(process_tree, "exited", lambda pid: False)
    monkeypatch.setattr(_bash_process, "open", Mock(side_effect=OSError), raising=False)
    owner.attach(session, host)
    seen = asyncio.Event()

    async def block(*args, **kwargs):
        seen.set()
        await asyncio.Future()

    session._control_reader = Mock(readline=block)
    monkeypatch.setattr(session, "_command_descendants", lambda _: {102: 2, 103: 3, 104: 4})
    individual = Mock()
    group = Mock()
    monkeypatch.setattr(os, "kill", individual)
    monkeypatch.setattr(os, "killpg", group)
    recovery = asyncio.create_task(session._interrupt_and_recover(host, "sentinel", 1))
    await asyncio.wait_for(seen.wait(), 2)
    recovery.cancel()
    with pytest.raises(asyncio.CancelledError):
        await recovery
    assert individual.call_count == 3
    individual.reset_mock()
    table[103] = 33
    del table[104]  # unreadable; neither this PID nor the reused one is signalled
    if cancel_close:
        seen.clear()
        monkeypatch.setattr(owner, "_close_group", block)
        closing = asyncio.create_task(session.close())
        await asyncio.wait_for(seen.wait(), 2)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
    owner._finalizer()
    group.assert_called_once_with(101, signal.SIGKILL)
    assert individual.call_args_list == [call(102, signal.SIGKILL)]


async def test_default_close_keeps_finalizer_until_retained_exit_is_confirmed(monkeypatch):
    from unittest.mock import AsyncMock, Mock, call

    session = BashSession()
    owner = session._process_owner
    host = owner.process = Mock(pid=101, returncode=0)
    finalizer = owner._finalizer = Mock()
    owner.retained[102] = 2
    checking = asyncio.Event()
    exited = False

    def check_exit(pid):
        assert pid == 102
        checking.set()
        return exited

    monkeypatch.setattr(owner, "_close_group", AsyncMock())
    monkeypatch.setattr(process_tree, "process_identity", {102: 2}.get)
    monkeypatch.setattr(process_tree, "exited", check_exit)
    send = Mock()
    monkeypatch.setattr(os, "kill", send)
    closing = asyncio.create_task(session.close())
    await asyncio.wait_for(checking.wait(), 2)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    finalizer.detach.assert_not_called()
    assert owner.process is host and owner.retained == {102: 2}
    exited = True
    await session.close()
    assert send.call_args_list == [call(102, signal.SIGKILL)] * 2
    finalizer.detach.assert_called_once_with()
    assert owner.process is None and not owner.retained


# A daemon that left bash's group and session, but inherited its pipes (fd 3 included).
_DAEMON = "setsid sh -c 'echo $$ > daemon; exec sleep 60' &"


@pytest.mark.parametrize("keep", [False, True], ids=["default", "preserved"])
@pytest.mark.parametrize("ending", ["exit 3", "set -o errexit\nfalse"], ids=["exit", "errexit"])
async def test_command_that_ends_bash_returns_although_a_daemon_holds_the_control_pipe(
    tmp_path, reap, keep, ending
):
    # The control pipe does not reach end of file when bash exits: the daemon has it open.
    session = BashSession(cwd=tmp_path, keep_background_on_close=keep)
    try:
        started = time.monotonic()
        _, _, code, timed_out = await session.run_with_timeout_flag(
            f"{_DAEMON}\n{ending}", timeout=20
        )
        elapsed = time.monotonic() - started
        daemon = await wait_pid(tmp_path / "daemon")
        reap.append(daemon)
        assert (code, timed_out) == (-1, False)  # bash ended; not a timeout
        assert elapsed < 5, elapsed
        assert _alive(daemon)
        # The next command starts a fresh bash.
        assert await session.run("echo next") == ("next", "", 0)
    finally:
        await session.close()
    assert _alive(daemon)


async def test_timed_out_command_that_takes_bash_with_it_does_not_wait_out_the_grace(
    tmp_path, reap, monkeypatch
):
    from nooa.tools import _bash_session

    # Under errexit the stopped command ends bash; the daemon keeps the control pipe open.
    monkeypatch.setattr(_bash_session, "_SIGTERM_GRACE", 20.0)
    async with BashSession(cwd=tmp_path) as session:
        started = time.monotonic()
        _, _, code, timed_out = await session.run_with_timeout_flag(
            f"set -o errexit\n{_DAEMON}\nsleep 60", timeout=1
        )
        elapsed = time.monotonic() - started
        reap.append(await wait_pid(tmp_path / "daemon"))
        assert (code, timed_out) == (124, True)
        assert elapsed < 10, elapsed
        assert await session.run("echo next") == ("next", "", 0)


async def test_exec_replacement_is_not_taken_for_an_exited_bash(tmp_path, reap):
    async with BashSession(cwd=tmp_path) as session:
        host = session._process.pid
        reap.append(host)
        started = time.monotonic()
        # The replacement keeps bash's process: the call waits for it, not for 0.1 s.
        stdout, _, code, timed_out = await session.run_with_timeout_flag(
            "exec sh -c 'echo $$ > ready; sleep 1.5; echo late'", timeout=20
        )
        assert await wait_pid(tmp_path / "ready") == host
        assert time.monotonic() - started >= 1.4
        assert (stdout, code, timed_out) == ("late", -1, False)
        assert await session.run("echo next") == ("next", "", 0)


@pytest.mark.parametrize("keep", [False, True], ids=["default", "preserved"])
@pytest.mark.parametrize("job", ["sleep 60", "nohup sleep 60 >/dev/null 2>&1"])
async def test_close_after_bash_exit_leaves_and_reports_its_background_jobs(
    tmp_path, reap, keep, job, caplog
):
    session = BashSession(cwd=tmp_path, keep_background_on_close=keep)
    async with session:
        earlier = await _start_job(session, "sleep 60 >/dev/null 2>&1")  # a recorded job
        reap.append(earlier)
        _, _, code, timed_out = await session.run_with_timeout_flag(
            f"{job} & echo $! > later; exit 3", timeout=20
        )
        later = await wait_pid(tmp_path / "later")
        reap.append(later)
        assert (code, timed_out) == (-1, False)
        # The log names what each job runs: wait until it is no longer a copy of bash.
        await _wait_command(earlier)
        await _wait_command(later)
        caplog.set_level("WARNING", logger="nooa.tools._bash_process")
    # Close did not raise "unclassified survivors" / "unverified survivors".
    assert _alive(earlier) and _alive(later)
    assert f"{earlier} (sleep)" in caplog.text and f"{later} (sleep)" in caplog.text
    assert "left running, not stopped" in caplog.text


@pytest.mark.parametrize("keep", [False, True], ids=["default", "preserved"])
async def test_close_after_bash_was_killed_leaves_and_reports_what_it_ran(
    tmp_path, reap, keep, caplog
):
    session = BashSession(cwd=tmp_path, keep_background_on_close=keep)
    async with session:
        earlier = await _start_job(session, "sleep 60 >/dev/null 2>&1")
        reap.append(earlier)
        # The foreground says when it runs: bash must not be killed before it has started it.
        call = asyncio.create_task(
            session.run_with_timeout_flag(
                "echo $BASHPID > host; sh -c 'echo $$ > fg; exec sleep 60'", timeout=20
            )
        )
        foreground = await wait_pid(tmp_path / "fg")
        reap.append(foreground)
        await _wait_command(foreground)
        started = time.monotonic()
        os.kill(await wait_pid(tmp_path / "host"), signal.SIGKILL)  # from outside
        assert (await call)[2:] == (-1, False)
        assert time.monotonic() - started < 5
        assert set(session.left_running()) - {earlier} == {foreground}
        # The next command starts a fresh bash; nothing of the dead one is signalled.
        with caplog.at_level("WARNING", logger="nooa.tools._bash_process"):
            assert await session.run("echo next") == ("next", "", 0)
        assert f"{foreground} (sleep)" in caplog.text
    # The session cannot tell this foreground from a job once bash is gone: it stays.
    assert _alive(earlier) and _alive(foreground)


@pytest.mark.parametrize("keep", [False, True], ids=["default", "preserved"])
@pytest.mark.parametrize("builtin", ["while :; do :; done", "wait"])
async def test_bash_ended_by_the_timeout_interrupt_did_not_end_by_itself(
    tmp_path, reap, keep, builtin, caplog
):
    # A timed-out builtin has no child to stop: bash itself gets SIGINT and exits on it.
    # That exit is the session's doing, so close applies its policy to the earlier job.
    session = BashSession(cwd=tmp_path, keep_background_on_close=keep)
    with caplog.at_level("WARNING", logger="nooa.tools._bash_process"):
        async with session:
            earlier = await _start_job(session, "sleep 300 >/dev/null 2>&1")
            reap.append(earlier)
            host = session._process.pid
            _, _, code, timed_out = await session.run_with_timeout_flag(builtin, timeout=0.5)
            assert (code, timed_out) == (124, True)
            assert await _wait_dead(host)  # the interrupt ended bash; the session restarted it
            assert not session.bash_ended() and session.left_running() == {}
            assert await session.run("echo next") == ("next", "", 0)
    assert "left running, not stopped" not in caplog.text
    if keep:
        assert _alive(earlier)
    else:
        assert await _wait_dead(earlier)


@pytest.mark.parametrize("keep", [False, True], ids=["default", "preserved"])
async def test_bash_that_survived_an_interrupt_can_still_end_by_itself(
    tmp_path, reap, keep, monkeypatch
):
    interrupted = asyncio.Event()
    send = process_tree.signal_processes

    def signal_processes(targets, sig):
        sent = send(targets, sig)
        if sent and sig == signal.SIGINT:
            interrupted.set()
        return sent

    monkeypatch.setattr(process_tree, "signal_processes", signal_processes)
    session = BashSession(cwd=tmp_path, keep_background_on_close=keep)
    async with session:
        earlier = await _start_job(session, "sleep 300 >/dev/null 2>&1")
        reap.append(earlier)
        host = session._process.pid
        # Bash ignores the SIGINT of the timeout, then its loop ends: the same bash goes on.
        call = asyncio.create_task(
            session.run("trap '' INT; while [[ ! -f finish ]]; do :; done", timeout=0.3)
        )
        try:
            await asyncio.wait_for(interrupted.wait(), timeout=5)
            (tmp_path / "finish").touch()
            assert (await asyncio.wait_for(call, timeout=10))[2] == 124
        finally:
            (tmp_path / "finish").touch()
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)
        assert (await session.run("trap - INT; echo $$"))[0] == str(host)
        # Only now does a command end that bash: what it left is background work again.
        _, _, code, timed_out = await session.run_with_timeout_flag("exit 3", timeout=20)
        assert (code, timed_out) == (-1, False)
        await _wait_command(earlier)
        assert session.bash_ended() and session.left_running() == {earlier: "sleep"}
    assert _alive(earlier)


@pytest.mark.skipif(not process_tree._USE_PROCFS, reason="hides a process from procfs")
async def test_interrupted_follow_up_spares_a_service_unidentifiable_at_its_start(
    tmp_path, reap, monkeypatch
):
    session = BashSession(cwd=tmp_path, keep_background_on_close=True)
    async with session:
        stdout, _, code = await session.run("sleep 60 >/dev/null 2>&1 & echo $!; disown")
        assert code == 0
        earlier = int(stdout.split()[-1])
        reap.append(earlier)
        assert earlier not in session._background_pids  # disowned: not in jobs -p
        # The service is unreadable only while the follow-up command is snapshotted;
        # its identity is readable again when that command is interrupted.
        hidden = False
        fields = process_tree._linux_fields

        def unreadable(pid):
            if hidden and pid == earlier:
                raise PermissionError(pid)
            return fields(pid)

        begin = session._begin_command

        def begin_hidden(sentinel):
            nonlocal hidden
            hidden = True
            try:
                begin(sentinel)
            finally:
                hidden = False

        monkeypatch.setattr(process_tree, "_linux_fields", unreadable)
        monkeypatch.setattr(session, "_begin_command", begin_hidden)
        _, _, code = await session.run("sleep 30", timeout=0.5)
        assert code == 124
        assert _alive(earlier)
        assert await session.run(f"kill -0 {earlier} && echo up") == ("up", "", 0)
