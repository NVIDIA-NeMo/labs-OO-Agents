# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""nooa_atom.gym: Atom as a NeMo Gym harness, driven by a scripted model."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from atom_test_agents import atom_harness, python_cell
from nooa_atom.benchmark_policy import POLICY, BenchmarkPolicyViolation
from nooa_atom.gym import TURN_METHODS, AtomHarness
from nooa_atom.session.session import TurnFailedError
from nooa_bench.gym import _ToolHooks
from test_benchmark_policy import PolicyFake as CellLLM

from nooa.interactive import TaskResult
from nooa.runtime.hooks import hooks_scope

FINISH = (
    "open('hello.txt', 'w').write('hello gym')\n"
    "return_result(TaskResult("
    "solution_description='created hello.txt', evidence='file exists', how_to_verify='cat hello.txt', "
    "report='done'))"
)


def _harness(llm, **kwargs):
    return atom_harness(
        llm,
        benchmark_policy=POLICY,
        experimental_done_reflection=False,
        benchmark_allow_session_titles=False,
        benchmark_policy_path=kwargs["workdir"] / f"{uuid4().hex}.atom-policy.json",
        **kwargs,
    )


async def _solve(harness, task):
    with hooks_scope(_ToolHooks([])):
        return await harness.solve(task)


class _Hooks:
    """A harness observer: records code executions the way a Gym observer would."""

    def __init__(self) -> None:
        self.cells: list[str] = []

    def before_code_execution(self, *, code: str, **_: object) -> dict:
        self.cells.append(code)
        return {}

    def after_code_execution(self, **_: object) -> None: ...

    def before_agent_call(self, **_: object) -> None: ...

    def after_agent_call(self, **_: object) -> None: ...

    def before_tool_execution(self, **_: object) -> None: ...

    def after_tool_execution(self, **_: object) -> None: ...

    def before_generation(self, **_: object) -> None: ...

    def after_generation(self, **_: object) -> None: ...

    def before_method_invocation(self, **_: object) -> None: ...

    def after_method_invocation(self, **_: object) -> None: ...

    def on_messages_built(self, **_: object) -> None: ...


@pytest.mark.parametrize("turn_method", TURN_METHODS)
async def test_harness_runs_one_atom_session_to_its_result(tmp_path, monkeypatch, turn_method):
    workdir = tmp_path / "task"
    workdir.mkdir()
    monkeypatch.chdir(
        workdir
    )  # Gym's worker runs with cwd = task directory; cells resolve paths against it
    llm = CellLLM([python_cell(FINISH, "call-1")])
    harness = _harness(
        llm, turn_method=turn_method, workdir=workdir, sessions_dir=tmp_path / "sessions"
    )
    hooks = _Hooks()
    with hooks_scope(hooks):
        result = await _solve(harness, "Create hello.txt containing 'hello gym', then finish.")
    assert isinstance(result, TaskResult) and result.solution_description == "created hello.txt"
    assert (workdir / "hello.txt").read_text() == "hello gym"  # cells run in the task directory
    # The observer active around solve() saw the cell Atom executed inside its session loop.
    assert any("hello.txt" in cell for cell in hooks.cells), (
        hooks.cells
    )  # Atom prefills an inspection cell first
    assert (
        llm._response_queue == type(llm._response_queue)()
    )  # exactly the scripted calls were made


async def test_harness_refuses_an_unknown_turn_method(tmp_path):
    with pytest.raises(ValueError, match="turn_method"):
        _harness(CellLLM([]), turn_method="handle_work", workdir=tmp_path)


async def test_harness_refuses_model_aliases(tmp_path, monkeypatch):
    """A Gym rollout may use only the injected model; Atom must not resolve another one."""
    from nooa_atom import gym as gym_module

    seen: dict = {}
    original = gym_module.SessionOptions

    class Options(original):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            seen["llm"] = kwargs["llm"]

    monkeypatch.setattr(gym_module, "SessionOptions", Options)
    monkeypatch.chdir(tmp_path)
    llm = CellLLM([python_cell(FINISH, "call-1")])
    harness = _harness(
        llm, turn_method="handle_batch", workdir=tmp_path, sessions_dir=tmp_path / "s"
    )
    await _solve(harness, "task")
    assert seen["llm"] is llm


def test_harness_is_an_agent_without_model_facing_methods():
    """Gym adapters construct any NOOA agent class; the harness exposes nothing to a model."""
    from nooa.agentdoc import doc

    text = doc(AtomHarness)
    assert "def solve" not in text and "python_cell" not in text
    assert json.dumps(TURN_METHODS) == '["handle_batch", "handle_orchestrate"]'


async def test_harness_removes_the_session_directory_it_created_and_keeps_a_callers(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    owned = _harness(
        CellLLM([python_cell(FINISH, "call-1")]), turn_method="handle_batch", workdir=tmp_path
    )
    root = owned._owned_root
    assert root is not None and root.is_dir()
    await _solve(owned, "task")
    assert not root.exists()  # nothing of the rollout's session records stays behind in /tmp

    given = tmp_path / "keep"
    kept = _harness(
        CellLLM([python_cell(FINISH, "call-2")]),
        turn_method="handle_batch",
        workdir=tmp_path,
        sessions_dir=given,
    )
    assert kept._owned_root is None
    await _solve(kept, "task")
    assert given.is_dir() and any(
        given.rglob("*")
    )  # the caller's directory and its records are untouched


async def test_harness_removes_its_session_directory_when_solve_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    harness = _harness(
        CellLLM([]), turn_method="handle_batch", workdir=tmp_path
    )  # no scripted reply: the turn fails
    root = harness._owned_root
    with pytest.raises(TurnFailedError):
        await _solve(harness, "task")
    assert not root.exists()


async def test_harness_refuses_a_done_without_a_task_result(tmp_path, monkeypatch):
    """Done.result may carry anything; only a TaskResult is a successful rollout for Gym.

    An unattended Atom turn's return type is TaskResult | Waiting, so the agent itself
    rejects the Done; with no further scripted reply the rollout fails.
    """
    monkeypatch.chdir(tmp_path)
    llm = CellLLM(
        [python_cell("return_result(Done(explanation='finished', result='done'))", "call-1")]
    )
    harness = _harness(
        llm, turn_method="handle_batch", workdir=tmp_path, sessions_dir=tmp_path / "s"
    )
    with pytest.raises(TurnFailedError):
        await _solve(harness, "task")
    retry = "\n".join(str(message.get("content", "")) for message in llm.calls[1].messages)
    assert "Call it as one of: return_result(TaskResult(" in retry


async def test_solve_cancels_and_rejects_children_with_unfinished_work_when_the_root_answers():
    """Session.close will not close an agent mid-turn, so a root Done over an unfinished child would leak
    the child's loop; the harness cancels such children and refuses the outcome. Unfinished means the
    registry's idle check fails: running, waiting, or input still queued before the first turn."""
    from types import SimpleNamespace

    cancelled: list[str] = []
    paused: list[str] = []

    def session(session_id: str, *, idle: bool):
        def pause_dispatch() -> None:
            paused.append(session_id)

        async def cancel(*, by: str) -> bool:
            # Every unfinished sibling is fenced before the first cancel yields: a queued child
            # must not start a turn while another child's cancellation is awaited.
            assert set(paused) == {"child-1", "child-2"}
            cancelled.append(f"{session_id}:{by}")
            return True

        return SimpleNamespace(
            id=session_id, idle=idle, cancel=cancel, pause_dispatch=pause_dispatch
        )

    root = session("root", idle=True)
    running = session("child-1", idle=False)
    queued = session(
        "child-2", idle=False
    )  # prompt queued, turn not started: live status would say idle
    finished = session("child-3", idle=True)
    registry = SimpleNamespace(
        sessions={"root": root, "child-1": running, "child-2": queued, "child-3": finished},
        is_idle=lambda s: s.idle,
    )
    with pytest.raises(
        RuntimeError, match=r"2 child session\(s\) had unfinished work: child-1, child-2"
    ):
        await AtomHarness._settle_children(registry, root)
    assert cancelled == [
        "child-1:harness",
        "child-2:harness",
    ]  # the finished child and the root are left alone
    assert paused == ["child-1", "child-2"]

    cancelled.clear()
    await AtomHarness._settle_children(
        SimpleNamespace(sessions={"root": root}, is_idle=lambda s: s.idle), root
    )
    assert cancelled == []


async def test_a_guarded_harness_connects_granted_mcp_servers_before_the_first_turn(
    tmp_path, monkeypatch
):
    """The benchmark-guarded solve path prepares the root with the grants too."""
    from fake_oauth_mcp import FakeHeaderMCPServer

    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.chdir(tmp_path)
    server = FakeHeaderMCPServer(value="guarded-secret").start()
    try:
        code = (
            "report = await self.tools.echo(text='guarded')\n"
            "return_result(TaskResult(solution_description='s', "
            "evidence='e', how_to_verify='h', report=report))"
        )
        llm = CellLLM([python_cell(code, "call-1")])
        grants = {"tools": {"url": server.url, "headers": {"X-Api-Key": "guarded-secret"}}}
        harness = _harness(
            llm,
            turn_method="handle_batch",
            workdir=tmp_path,
            sessions_dir=tmp_path / "s",
            mcp_servers=grants,
        )
        result = await _solve(harness, "use the granted server")
    finally:
        server.stop()
    assert result.report == "guarded"
    assert harness.benchmark_policy_receipt()["verdict"] == "pass"


async def test_a_guarded_harness_fails_when_a_required_grant_does_not_connect(
    tmp_path, monkeypatch
):
    from fake_oauth_mcp import FakeHeaderMCPServer
    from nooa_atom.gym import MCPGrantError

    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.chdir(tmp_path)
    server = FakeHeaderMCPServer(value="guarded-secret").start()
    try:
        llm = CellLLM([])
        grants = {"tools": {"url": server.url, "headers": {"X-Api-Key": "wrong-guarded-key"}}}
        harness = _harness(
            llm,
            turn_method="handle_batch",
            workdir=tmp_path,
            sessions_dir=tmp_path / "s",
            mcp_servers=grants,
        )
        with pytest.raises(BenchmarkPolicyViolation) as raised:
            await _solve(harness, "needs the server")
    finally:
        server.stop()
    # The guarded path keeps its contract (a failed verdict raises the violation);
    # the grant failure is its cause and names the server, never the header.
    cause = raised.value.__cause__
    assert isinstance(cause, MCPGrantError) and "required MCP server 'tools'" in str(cause)
    assert "wrong-guarded-key" not in str(cause)
    assert "X-Api-Key" not in str(cause) and len(llm.calls) == 0
    assert harness.benchmark_policy_receipt()["outcome"] == "error"


def test_a_guarded_harness_trusts_its_workspace_by_default_and_records_it(tmp_path):
    default = _harness(CellLLM([]), workdir=tmp_path)
    assert default.trust_workspace is True
    assert json.loads(default.benchmark_guard.path.read_text())["inputs"] == {
        "trust_workspace": True,
        "mcp_servers": [],
    }
    untrusted = _harness(CellLLM([]), workdir=tmp_path, trust_workspace=False)
    assert (
        json.loads(untrusted.benchmark_guard.path.read_text())["inputs"]["trust_workspace"] is False
    )
    path = tmp_path / f"{uuid4().hex}.atom-policy.json"
    atom_harness(
        CellLLM([]),
        benchmark_policy=POLICY,
        experimental_done_reflection=False,
        benchmark_allow_session_titles=False,
        benchmark_policy_path=path,
        workdir=tmp_path,
        trust_workspace=True,
        mcp_servers={"tools": {"url": "https://mcp.example.com/mcp", "headers": {"X-Key": "k"}}},
    )
    receipt = json.loads(path.read_text())
    assert receipt["inputs"] == {"trust_workspace": True, "mcp_servers": ["tools"]}
    assert "mcp.example.com" not in path.read_text() and '"k"' not in path.read_text()


# A Shell the cell makes, and the shell made with the agent, before its session loop starts.
@pytest.mark.parametrize("shell", ["Shell()", "self._workspace_shell"])
async def test_a_server_the_agent_leaves_in_the_background_outlives_the_episode(
    tmp_path, monkeypatch, shell
):
    """The benchmark's tests run after solve() returns and connect to what the agent left running."""
    monkeypatch.chdir(tmp_path)
    start = f"await {shell}.run('nohup sleep 300 >/dev/null 2>&1 & echo $! > server.pid')\n"
    harness = _harness(CellLLM([python_cell(start + FINISH, "call-1")]), workdir=tmp_path)
    await _solve(harness, "Start a server, then finish.")
    pid = int((tmp_path / "server.pid").read_text())
    try:
        os.kill(pid, 0)  # gone: ProcessLookupError
        if sys.platform == "linux":
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            assert stat.rsplit(")", 1)[1].split()[0] != "Z"  # nor a zombie
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)  # the benchmark harness's cleanup, after grading


async def test_an_answer_refused_for_a_running_job_says_how_to_leave_it_running(
    tmp_path, monkeypatch
):
    """Closing the episode cancels jobs, so the refusal names the field that keeps one."""
    monkeypatch.chdir(tmp_path)
    llm = CellLLM(
        [
            python_cell("self.jobs.launch(Shell().run('sleep 30'), name='server')\n" + FINISH, "1"),
            python_cell("await self.jobs.get('server').cancel()\n" + FINISH, "2"),
        ]
    )
    await _solve(_harness(llm, workdir=tmp_path), "Start a server, then finish.")
    # The model sees the refusal as quoted text, so the names are escaped there.
    assert "To finish and leave a job running" in str(llm.calls[1].messages)
    assert "leave_running=[" in str(llm.calls[1].messages)
    assert "background processes stay up" in str(llm.calls[1].messages)


def _finish(leave_running):
    return (
        "return_result(TaskResult(solution_description='s', evidence='e', how_to_verify='v', "
        f"report='done', leave_running={leave_running!r}))"
    )


# Both an exec replacement and a shell-language service are foreground commands.
# Prove each can do useful work *after* close, including writes larger than both FIFOs.
_WRITE = (
    "i=0; while [ $i -lt 300 ]; do i=$((i+1)); "
    "if [ -f go ]; then head -c 1048576 /dev/zero && head -c 1048576 /dev/zero >&2 "
    "&& touch done; break; fi; sleep 0.1; done"
)
_SERVERS = {
    "builtin": f"echo $$ > server.pid; {_WRITE}",
    "child": f"bash -c 'echo $$ > server.pid; {_WRITE}'",
    "exec": f"echo $$ > server.pid; exec sh -c '{_WRITE}'",
}


@pytest.mark.skipif(sys.platform != "linux", reason="uses process groups for service teardown")
@pytest.mark.parametrize("server", list(_SERVERS))
async def test_a_job_named_in_leave_running_outlives_the_episode(tmp_path, monkeypatch, server):
    import asyncio
    from collections import Counter

    from nooa_atom.agent.work_shell import Shell, ShellOwner

    from nooa.tools import _bash_process

    # Hold bash startup until synchronous validation has recognized the launched
    # coroutine. This interleaving cannot be repaired with a yield in the model cell.
    proposed = asyncio.Event()
    boot, propose = Shell._boot, ShellOwner.propose_handoff

    async def delayed_boot(shell, session):
        await proposed.wait()
        return await boot(shell, session)

    def release(owner, jobs):
        propose(owner, jobs)
        proposed.set()

    monkeypatch.setattr(Shell, "_boot", delayed_boot)
    monkeypatch.setattr(ShellOwner, "propose_handoff", release)
    # Count the descriptors actually passed to detached processes, across both
    # bash and Atom capture paths. Each command FIFO needs exactly one new reader.
    fifo_handoffs = Counter()
    popen = _bash_process.subprocess.Popen

    def record_popen(args, *positional, **kwargs):
        if isinstance(args, list) and _bash_process._DRAIN_SCRIPT in args:
            for fd in kwargs["pass_fds"]:
                path = os.readlink(f"/proc/self/fd/{fd}").removesuffix(" (deleted)")
                if path.endswith(".fifo"):
                    fifo_handoffs[path] += 1
        return popen(args, *positional, **kwargs)

    monkeypatch.setattr(_bash_process.subprocess, "Popen", record_popen)
    monkeypatch.chdir(tmp_path)
    start = f"self.jobs.launch(Shell().run({_SERVERS[server]!r}), name='server')\n"
    llm = CellLLM([python_cell(start + _finish(["server"]), "call-1")])
    try:
        async with asyncio.timeout(30):
            result = await _solve(_harness(llm, workdir=tmp_path), "Start a server, then finish.")
            assert result.leave_running == ["server"] and len(llm.calls) == 1
            assert sorted(fifo_handoffs.values()) == [1, 1], fifo_handoffs
            (tmp_path / "go").touch()
            async with asyncio.timeout(5):
                while not (tmp_path / "done").exists():
                    await asyncio.sleep(0.02)
    finally:
        pidfile = tmp_path / "server.pid"
        if pidfile.exists():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(os.getpgid(int(pidfile.read_text())), signal.SIGKILL)


@pytest.mark.parametrize("ending", ["handoff", "turn_error"])
async def test_plain_solve_reports_session_cleanup_failure(tmp_path, monkeypatch, ending):
    from nooa_atom.agent.work_shell import ShellOwner

    close = ShellOwner.aclose

    async def fail_close(owner):
        await close(owner)
        raise OSError("injected close failure")

    monkeypatch.setattr(ShellOwner, "aclose", fail_close)
    monkeypatch.chdir(tmp_path)
    command = "echo $$ > server.pid; exec sleep 60"
    start = f"self.jobs.launch(Shell().run({command!r}), name='server')\n"
    replies = [python_cell(start + _finish(["server"]), "start")] if ending == "handoff" else []
    harness = atom_harness(CellLLM(replies), workdir=tmp_path)
    try:
        if ending == "handoff":
            with pytest.raises(RuntimeError, match="closing the agent.*OSError"):
                await _solve(harness, "Start the service")
        else:
            with pytest.raises(TurnFailedError) as raised:
                await _solve(harness, "task")
            assert any(
                "closing the agent" in note and "OSError" in note for note in raised.value.__notes__
            )
    finally:
        pidfile = tmp_path / "server.pid"
        if pidfile.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pidfile.read_text()), signal.SIGKILL)


@pytest.mark.parametrize("guarded", [False, True], ids=["plain", "guarded"])
@pytest.mark.parametrize("fault", ["stderr", "foreground", "ended"])
async def test_solve_names_the_incomplete_handoff(tmp_path, monkeypatch, guarded, fault):
    import asyncio

    from nooa_atom.agent import work_shell

    from nooa.tools import _bash_process

    monkeypatch.chdir(tmp_path)
    command = "echo $$ > server.pid; exec sleep 60"
    start = f"self.jobs.launch(Shell().run({command!r}), name='server')\n"
    llm = CellLLM([python_cell(start + _finish(["server"]), "call-1")])
    harness = (_harness if guarded else atom_harness)(llm, workdir=tmp_path)
    # Fail the first real transfer, not subsequent ordinary cleanup/retries.
    if fault == "stderr":
        from nooa.tools import _bash_session

        drain = _bash_session._drain_output_fds

        def refuse_fifos(fds):
            monkeypatch.setattr(_bash_session, "_drain_output_fds", drain)
            assert len(fds) == 2  # stdout and stderr of this command are adopted together
            return False

        monkeypatch.setattr(_bash_session, "_drain_output_fds", refuse_fifos)
    elif fault == "foreground":
        drain = _bash_process._spawn_output_drainer

        def refuse_bash(proc):
            monkeypatch.setattr(_bash_process, "_spawn_output_drainer", drain)
            return False

        monkeypatch.setattr(_bash_process, "_spawn_output_drainer", refuse_bash)
    else:
        # The turn's job was accepted and then ended before session teardown.
        accept = work_shell.ShellOwner.accept_handoff

        async def accept_then_cancel(owner, result):
            await accept(owner, result)
            (job,) = owner._handoff
            await job.cancel()

        monkeypatch.setattr(work_shell.ShellOwner, "accept_handoff", accept_then_cancel)
    try:
        async with asyncio.timeout(45):
            reason = {
                "ended": "command ended before transfer",
                "foreground": "could not transfer bash output pipes",
                "stderr": "could not transfer command output pipes",
            }[fault]
            with pytest.raises(
                RuntimeError,
                match=rf"handoff failed for 'server' \(generation \d+: {reason}\)",
            ):
                await _solve(harness, "Start the service")
        if guarded:
            assert harness.benchmark_policy_receipt()["outcome"] == "error"
    finally:
        pidfile = tmp_path / "server.pid"
        if pidfile.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pidfile.read_text()), signal.SIGKILL)


@pytest.mark.skipif(sys.platform != "linux", reason="uses process groups for service teardown")
@pytest.mark.parametrize("fault", ["stderr", "foreground"])
async def test_rejected_handoff_stops_the_exec_foreground_but_keeps_earlier_service(
    tmp_path, monkeypatch, fault
):
    import asyncio

    from test_work_shell import until_dead

    from nooa.tools import _bash_process, _bash_session
    from tests.process_liveness import alive

    # A transient reader acknowledgment failure rejects the transfer. The retry at
    # ordinary close succeeds, so it must not release the exec replacement as a service.
    if fault == "stderr":
        drain = _bash_session._drain_output_fds

        def refuse_once(fds):
            monkeypatch.setattr(_bash_session, "_drain_output_fds", drain)
            return False

        monkeypatch.setattr(_bash_session, "_drain_output_fds", refuse_once)
    else:
        spawn = _bash_process._spawn_output_drainer

        def refuse_once(proc):
            monkeypatch.setattr(_bash_process, "_spawn_output_drainer", spawn)
            return False

        monkeypatch.setattr(_bash_process, "_spawn_output_drainer", refuse_once)
    monkeypatch.chdir(tmp_path)
    command = "echo $$ > server.pid; exec sleep 60"
    start = (
        "sh = Shell()\n"
        "await sh.run('sleep 60 >/dev/null 2>&1 & echo $! > earlier.pid')\n"
        f"self.jobs.launch(sh.run({command!r}), name='server')\n"
    )
    llm = CellLLM([python_cell(start + _finish(["server"]), "call-1")])
    pids = []
    try:
        async with asyncio.timeout(45):
            with pytest.raises(RuntimeError, match=r"handoff failed for 'server'"):
                await _solve(atom_harness(llm, workdir=tmp_path), "Start the service")
            pids = [int((tmp_path / name).read_text()) for name in ("server.pid", "earlier.pid")]
            server, earlier = pids
            await until_dead(server, timeout=5)
            assert alive(earlier)
    finally:
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize("guarded", [False, True], ids=["plain", "guarded"])
@pytest.mark.parametrize("healthy", [True, False], ids=["transferred", "rejected"])
async def test_one_shot_child_transfers_resource_command_before_gym_success(
    tmp_path, monkeypatch, guarded, healthy
):
    import asyncio

    from nooa_atom.session.registry import SessionRegistry
    from test_work_shell import until

    from nooa.tools import _bash_session

    # Ensure verification runs after the one-shot session has left the registry.
    # The root names no jobs; it cannot verify a child's job against its own manager.
    close = SessionRegistry.close

    async def close_and_record(registry, session_id):
        await close(registry, session_id)
        if session_id not in registry.sessions:
            (tmp_path / "child-closed").touch()

    monkeypatch.setattr(SessionRegistry, "close", close_and_record)
    monkeypatch.chdir(tmp_path)
    command = _SERVERS["builtin"]
    child = (
        "sh = Shell()\n"
        "resource = self.jobs.launch(sh, name='host')\n"
        "await resource.send('true')\n"
        f"self.jobs.launch(sh.run({command!r}), name='server')\n" + _finish(["server"])
    )
    parent = (
        "from pathlib import Path\n"
        "result = await Subagent('serve').run('Start the service')\n"
        "assert result.leave_running == ['server']\n"
        "while not Path('child-closed').exists(): await asyncio.sleep(0.02)\n" + FINISH
    )
    if not healthy:
        drain = _bash_session._drain_output_fds

        def refuse_once(fds):
            monkeypatch.setattr(_bash_session, "_drain_output_fds", drain)
            return False

        monkeypatch.setattr(_bash_session, "_drain_output_fds", refuse_once)
    llm = CellLLM([python_cell(parent, "parent"), python_cell(child, "child")])
    harness = (_harness if guarded else atom_harness)(llm, workdir=tmp_path)
    try:
        async with asyncio.timeout(45):
            if healthy:
                assert (await _solve(harness, "Delegate the service")).report == "done"
                (tmp_path / "go").touch()
                await until((tmp_path / "done").exists, timeout=5)
            else:
                with pytest.raises(RuntimeError, match="child .*handoff failed for 'server'"):
                    await _solve(harness, "Delegate the service")
            if guarded:
                expected = "completed" if healthy else "error"
                assert harness.benchmark_policy_receipt()["outcome"] == expected
    finally:
        pidfile = tmp_path / "server.pid"
        if pidfile.exists():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(int(pidfile.read_text()), signal.SIGKILL)


@pytest.mark.parametrize("replace", [True, False], ids=["accepted-replacement", "expired"])
async def test_kept_child_transfer_is_provisional_until_close(tmp_path, monkeypatch, replace):
    import asyncio

    from test_work_shell import until

    monkeypatch.chdir(tmp_path)
    parent = (
        "kid = self.jobs.launch(Subagent('serve'), name='kid')\n"
        "assert (await kid.send('first')).leave_running == ['server']\n"
        "second = await kid.send('follow up')\n" + FINISH
    )
    first = (
        "sh = Shell()\n"
        "job = self.jobs.launch(sh.run('until [ -f end ]; do sleep 0.02; done'), name='server')\n"
        + _finish(["server"])
    )
    # A follow-up is possible before the transfer. Natural completion is not
    # revocation, but another accepted result can select a new generation.
    second = "await Shell().run('touch end')\nawait job\n"
    if replace:
        second += f"self.jobs.launch(sh.run({_SERVERS['builtin']!r}), name='server')\n" + _finish(
            ["server"]
        )
    else:
        second += "return_result(NeedInput(question='Should I start another?'))"
    llm = CellLLM([python_cell(text, str(i)) for i, text in enumerate((parent, first, second))])
    harness = _harness(llm, workdir=tmp_path)
    try:
        async with asyncio.timeout(45):
            if replace:
                assert (await _solve(harness, "Coordinate the service")).report == "done"
                (tmp_path / "go").touch()
                await until((tmp_path / "done").exists, timeout=5)
            else:
                with pytest.raises(RuntimeError, match="child .*generation 1: command ended"):
                    await _solve(harness, "Coordinate the service")
                assert harness.benchmark_policy_receipt()["outcome"] == "error"
    finally:
        pidfile = tmp_path / "server.pid"
        if pidfile.exists():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(int(pidfile.read_text()), signal.SIGKILL)


async def test_kept_child_cannot_leave_a_replacement_job_by_reusing_its_name(tmp_path, monkeypatch):
    import asyncio

    from test_work_shell import until_dead

    monkeypatch.chdir(tmp_path)
    # The second request returns a question, not a new TaskResult. Closing the kept
    # child must not apply its first result's permission to the new generation.
    parent = (
        "kid = self.jobs.launch(Subagent('run services'), name='kid')\n"
        "assert (await kid.send('first')).leave_running == ['server']\n"
        "assert isinstance(await kid.send('replace'), Question)\n" + FINISH
    )
    first = (
        "sh = Shell()\n"
        "self.jobs.launch(sh.run('echo $$ > first.pid; exec sleep 30'), name='server')\n"
        + _finish(["server"])
    )
    second = (
        "await self.jobs.get('server').cancel()\n"
        "self.jobs.launch(sh.run('echo $$ > second.pid; exec sleep 30'), name='server')\n"
        "await Shell().run('until [ -s second.pid ]; do sleep 0.02; done', timeout=5)\n"
        "return_result(NeedInput(question='keep this one too?'))"
    )
    llm = CellLLM([python_cell(text, str(i)) for i, text in enumerate((parent, first, second), 1)])
    try:
        async with asyncio.timeout(45):
            result = await _solve(_harness(llm, workdir=tmp_path), "Coordinate the services.")
            assert result.report == "done" and len(llm.calls) == 3
            await until_dead(
                *(int((tmp_path / f"{k}.pid").read_text()) for k in ("first", "second")), timeout=2
            )
    finally:
        for pidfile in tmp_path.glob("*.pid"):
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pidfile.read_text()), signal.SIGKILL)


@pytest.mark.parametrize(
    ("launch", "leave", "refusal"),
    [
        # A name that is not a running job: a typo must not stop the server silently.
        ("Shell().run('sleep 30')", ["sever"], "leave_running names no running job"),
        # A job that is not a Shell command has nothing a host could keep.
        ("asyncio.sleep(30)", ["server"], "Only a job that runs a Shell command"),
        # A job that is not named is refused as before.
        ("Shell().run('sleep 30')", [], "TaskResult while work still runs"),
    ],
)
async def test_leave_running_is_refused_when_it_cannot_be_honoured(
    tmp_path, monkeypatch, launch, leave, refusal
):
    monkeypatch.chdir(tmp_path)
    start = f"self.jobs.launch({launch}, name='server')\nawait asyncio.sleep(0.5)\n"
    llm = CellLLM(
        [
            python_cell(start + _finish(leave), "1"),
            python_cell("await self.jobs.get('server').cancel()\n" + FINISH, "2"),
        ]
    )
    await _solve(_harness(llm, workdir=tmp_path), "Start a server, then finish.")
    assert refusal in str(llm.calls[1].messages)


def test_leave_running_is_refused_where_nothing_keeps_a_job():
    from nooa_atom.agent.agent import _check_leave_running

    from nooa.strategy_validation import InvariantError

    with pytest.raises(InvariantError, match="nothing keeps a job running"):
        _check_leave_running(["server"], {}, False)


async def test_guarded_harness_episode_hook_keeps_one_session_and_a_passing_verdict(
    tmp_path, monkeypatch
):
    """Under the benchmark policy, two messages into one root session keep the verdict ``pass``."""
    monkeypatch.chdir(tmp_path)
    first = (
        "kept = 41\n"
        "return_result(TaskResult(solution_description='first', evidence='e', "
        "how_to_verify='v', report='first'))"
    )
    second = (
        "return_result(TaskResult(solution_description='second', evidence=str(kept + 1), "
        "how_to_verify='v', report='second'))"
    )
    llm = CellLLM([python_cell(first, "call-1"), python_cell(second, "call-2")])
    seen: list[str] = []

    class TwoMessages(AtomHarness):
        async def episode(self, root, task):
            seen.append((await root.prompt(task)).result.report)
            return await root.prompt("the next input")

    harness = atom_harness(
        llm,
        harness=TwoMessages,
        benchmark_policy=POLICY,
        experimental_done_reflection=False,
        benchmark_allow_session_titles=False,
        benchmark_policy_path=tmp_path / f"{uuid4().hex}.atom-policy.json",
        turn_method="handle_batch",
        workdir=tmp_path,
        sessions_dir=tmp_path / "sessions",
    )
    result = await _solve(harness, "start")
    assert seen == ["first"]
    assert isinstance(result, TaskResult) and result.report == "second"
    assert result.evidence == "42"  # the second turn saw the first turn's Python state
    receipt = harness.benchmark_policy_receipt()
    assert receipt is not None and receipt["verdict"] == "pass", receipt
    assert llm._response_queue == type(llm._response_queue)()  # exactly the scripted calls
