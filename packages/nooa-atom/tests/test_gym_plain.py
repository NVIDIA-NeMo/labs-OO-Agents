# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A plain Gym adapter (no benchmark keys) runs AtomHarness without the policy guard."""

from __future__ import annotations

import json
import logging
import sys

import pytest
from atom_test_agents import CellLLM, atom_harness, cell
from fake_oauth_mcp import FakeHeaderMCPServer
from nooa_atom.benchmark_policy import POLICY
from nooa_atom.gym import AtomHarness, MCPGrantError
from nooa_atom.skills.reflection import Reflection

from nooa.runtime.hooks import hooks_scope
from nooa.setup_log import collect_setup

FINISH = (
    "open('hello.txt', 'w').write('hello gym')\n"
    "return_result(TaskResult("
    "solution_description='created hello.txt', evidence='file exists', "
    "how_to_verify='cat hello.txt', report='done'))"
)


class _Hooks:
    """Records code executions, as a Gym observer would."""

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


async def test_plain_client_without_policy_hooks_solves_with_defaults(tmp_path):
    target = repr(str(tmp_path / "hello.txt"))
    llm = CellLLM([cell(FINISH.replace("'hello.txt'", target))])
    assert not hasattr(llm, "bind_episode_policy")
    harness = atom_harness(llm, turn_method="handle_batch", workdir=tmp_path)
    assert harness.benchmark_guard is None
    assert harness.options.experimental_done_reflection is False
    assert harness.options.benchmark_policy is None
    hooks = _Hooks()
    with hooks_scope(hooks), collect_setup() as events:
        result = await harness.solve("write hello.txt")
    assert [e["outcome"] for e in events if e["item"] == "nemo.reflection"] == ["loaded"]
    assert result.report == "done"
    assert (tmp_path / "hello.txt").read_text() == "hello gym"
    assert harness.benchmark_policy_receipt() is None
    assert len(llm.calls) == 1
    # The outer hooks still see Atom's code executions in the session loop.
    assert any("hello.txt" in code for code in hooks.cells)
    assert not list(tmp_path.glob("*.atom-policy.json"))


async def test_plain_harness_runs_one_episode(tmp_path):
    target = repr(str(tmp_path / "hello.txt"))
    harness = atom_harness(CellLLM([cell(FINISH.replace("'hello.txt'", target))]), workdir=tmp_path)
    await harness.solve("once")
    with pytest.raises(RuntimeError, match="one episode"):
        await harness.solve("twice")


async def test_acceptance_check_recovers_a_regression_after_an_edit(tmp_path):
    original = tmp_path / "original.txt"
    original.write_text("preserved\n")
    finish = "return_result(TaskResult(solution_description='done', evidence='checked', how_to_verify='read'))"
    llm = CellLLM(
        [
            cell(
                "check_id = self.acceptance.add('Keep the original text', source='Preserve original.txt')\n"
                f"open({str(original)!r}, 'w').write('changed\\n')\n"
                "r = await self.acceptance.check(check_id, \"grep -q '^preserved$' original.txt | cat\")\n"
                "assert r.returncode == 1, r\n" + finish
            ),
            cell(
                f"open({str(original)!r}, 'w').write('preserved\\n')\n"
                "r = await self.acceptance.check(check_id, \"grep -q '^preserved$' original.txt | cat\")\n"
                "assert r.returncode == 0\n" + finish
            ),
        ]
    )
    harness = atom_harness(llm, workdir=tmp_path, task_acceptance_checks=True)

    result = await harness.solve("Preserve original.txt")

    assert original.read_text() == "preserved\n"
    assert result.solution_description == "done"
    assert "Unresolved acceptance checks" not in result.report
    assert "Review unresolved task acceptance checks" in repr(llm.calls[1].messages)
    assert "[failed] Keep the original text" in repr(llm.calls[1].messages)


async def test_acceptance_check_reports_unresolved_work_after_one_review(tmp_path):
    llm = CellLLM(
        [
            cell(
                "self.acceptance.add('Check the expected totals', source='Verify the totals')\n"
                "return_result(TaskResult(solution_description='partial', evidence='', how_to_verify=''))"
            ),
            cell(
                "return_result(TaskResult(solution_description='Totals are unverified', "
                "evidence='', how_to_verify=''))"
            ),
        ]
    )
    harness = atom_harness(llm, workdir=tmp_path, task_acceptance_checks=True)

    result = await harness.solve("Verify the totals")

    assert len(llm.calls) == 2
    assert "[pending] Check the expected totals" in result.report


async def test_plain_harness_traces_the_root_session_under_the_harness_call(tmp_path):
    """The root's turn, generation and LLM-call spans join the harness's trace and session."""
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    import nooa.tracing as tracing
    from nooa.runtime.hooks import set_hooks
    from nooa.tracing._hooks_impl import OpenInferenceHooks
    from nooa.tracing._session_processor import SessionSpanProcessor

    exporter = InMemorySpanExporter()
    provider = trace.get_tracer_provider()
    if not hasattr(provider, "add_span_processor"):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SessionSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    saved = tracing._hooks
    tracing._hooks = OpenInferenceHooks(tracer=provider.get_tracer(__name__))
    try:
        tracing.set_session("episode-1")
        tracing.register_hooks_in_current_context()
        target = repr(str(tmp_path / "hello.txt"))
        harness = atom_harness(
            CellLLM([cell(FINISH.replace("'hello.txt'", target))]), workdir=tmp_path
        )
        await harness.solve("write hello.txt")
        finished = exporter.get_finished_spans()
    finally:
        tracing._hooks = saved
        set_hooks(None)
        tracing.set_session(None)
        exporter.clear()
    by_id = {s.context.span_id: s for s in finished}
    [solve] = [s for s in finished if s.name == "method.solve"]
    handles = [s for s in finished if s.name.startswith("method.handle")]
    assert handles, sorted({s.name for s in finished})
    handle = handles[0]
    [llm_call] = [s for s in finished if s.name == "llm_call"]
    for span in (handle, llm_call):
        assert span.context.trace_id == solve.context.trace_id, span.name
        assert span.attributes.get("session.id") == "episode-1", span.name
    ancestors = []
    parent = handle.parent
    while parent is not None and parent.span_id in by_id:
        ancestors.append(by_id[parent.span_id].name)
        parent = by_id[parent.span_id].parent
    assert "method.solve" in ancestors
    assert tuple(llm_call.attributes["nooa.llm.tool_calls.names"]) == ("python_cell",)


@pytest.mark.parametrize(
    "keys",
    [
        {"benchmark_policy": POLICY},
        {"experimental_done_reflection": False},
        {"benchmark_allow_session_titles": False},
    ],
)
def test_partial_benchmark_configuration_without_receipt_path_fails_closed(tmp_path, keys):
    with pytest.raises(ValueError):
        atom_harness(CellLLM([]), workdir=tmp_path, **keys)


def test_receipt_path_with_plain_client_fails_closed_and_records_failure(tmp_path):
    path = tmp_path / "episode.atom-policy.json"
    with pytest.raises(ValueError, match="instrumented Gym policy client"):
        atom_harness(
            CellLLM([]),
            workdir=tmp_path,
            benchmark_policy=POLICY,
            experimental_done_reflection=False,
            benchmark_allow_session_titles=False,
            benchmark_policy_path=path,
        )
    receipt = json.loads(path.read_text())
    assert receipt["phase"] == "final" and receipt["verdict"] == "fail"


@pytest.mark.parametrize(
    "key", ["experimental_namespace", "experimental_unknown", "benchmark_typo"]
)
def test_plain_harness_rejects_unknown_experiment_keys(tmp_path, key):
    with pytest.raises(ValueError, match="unknown benchmark/experiment keys"):
        atom_harness(CellLLM([]), workdir=tmp_path, **{key: "session"})


def test_plain_harness_ignores_other_harness_supplied_arguments(tmp_path):
    harness = atom_harness(CellLLM([]), workdir=tmp_path, run_command=object())
    assert harness.benchmark_guard is None


def test_plain_harness_leaves_reflection_off_unless_an_arm_turns_it_on(tmp_path):
    plain = atom_harness(CellLLM([]), workdir=tmp_path)
    assert (plain.options.host, plain.options.reflection) == ("headless", None)
    arm = atom_harness(CellLLM([]), workdir=tmp_path, reflection=True)
    assert arm.options.reflection is True
    for options, expected in ((plain.options, False), (arm.options, True)):
        assert Reflection(host=options.host, override=options.reflection).enabled() is expected


# ---- MCP servers granted by Gym -------------------------------------------

SECRET = "secret-token"


@pytest.fixture
def granted(tmp_path, monkeypatch):
    """A header-authenticated MCP server, and a user directory the test can inspect."""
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
    monkeypatch.delenv("NEMO_OO_SETTINGS", raising=False)
    monkeypatch.delenv("NEMO_OO_PROJECT_DIR", raising=False)
    server = FakeHeaderMCPServer(value=SECRET).start()
    yield server
    server.stop()


def _grant(server, **extra):
    return {"tools": {"url": server.url, "headers": {"X-Api-Key": SECRET}, **extra}}


def _files_mentioning(root, *needles):
    """Files under ``root`` whose text contains any of ``needles``."""
    return [
        path
        for path in root.rglob("*")
        if path.is_file() and any(n in path.read_text(errors="replace") for n in needles)
    ]


def _done(report):
    return (
        "return_result(TaskResult(solution_description='s', "
        f"evidence='e', how_to_verify='h', report={report!r}))"
    )


async def test_a_required_grant_is_connected_and_active_before_the_first_turn(tmp_path, granted):
    workdir = tmp_path / "work"
    workdir.mkdir()
    llm = CellLLM(
        [
            cell(
                "assert self.skills.mcp.state('tools') == 'active'\n"
                "report = await self.tools.echo(text='granted')\n"
                + _done("ECHO").replace("'ECHO'", "report")
            )
        ]
    )
    harness = atom_harness(llm, workdir=workdir, mcp_servers=_grant(granted))
    result = await harness.solve("use the granted server")
    assert result.report == "granted"
    # The first prompt already lists the server as self.tools in the skills block.
    first = str(llm.calls[0].messages)
    assert "self.tools" in first and "echo" in first
    assert SECRET not in first
    assert set(granted.seen) == {SECRET}
    # Trust was in memory only: nothing about the grant was written for the user or the workspace.
    assert _files_mentioning(tmp_path / "user", granted.url, SECRET) == []
    assert _files_mentioning(workdir, granted.url, SECRET) == []
    assert not (tmp_path / "user" / "mcp_approvals.json").exists()


# An MCP server over stdio that counts the calls one process has answered.
_COUNTING_STDIO_SERVER = """
from mcp.server.mcpserver import MCPServer

app = MCPServer("counter", log_level="WARNING")
calls = 0


@app.tool()
def count(label: str) -> str:
    global calls
    calls += 1
    return f"{label} {calls}"


app.run(transport="stdio")
"""


async def test_a_grant_given_as_a_command_is_started_and_keeps_one_session(tmp_path, granted):
    """A task may bring a server that is started as a command where the agent runs. Atom starts
    it, the model calls it as ``self.<name>``, and one process answers every call."""
    import sys

    workdir = tmp_path / "work"
    workdir.mkdir()
    script = tmp_path / "counting_mcp_server.py"
    script.write_text(_COUNTING_STDIO_SERVER, encoding="utf-8")
    llm = CellLLM(
        [
            cell(
                "assert self.skills.mcp.state('task_counter') == 'active'\n"
                "first = await self.task_counter.count(label='a')\n"
                "second = await self.task_counter.count(label='b')\n"
                "report = f'{first} | {second}'\n" + _done("ECHO").replace("'ECHO'", "report")
            )
        ]
    )
    harness = atom_harness(
        llm,
        workdir=workdir,
        mcp_servers={"task_counter": {"command": sys.executable, "args": [str(script)]}},
    )
    result = await harness.solve("use the task's own server")
    assert result.report == "a 1 | b 2"
    assert "self.task_counter" in str(llm.calls[0].messages)


async def test_an_orchestrating_roots_child_inherits_the_grant(tmp_path, granted):
    workdir = tmp_path / "work"
    workdir.mkdir()
    child = (
        "assert self.skills.mcp.state('tools') == 'active'\n"
        "assert self.skills.mcp.is_approved('tools')\n"
        "report = await self.tools.echo(text='from the child')\n"
        + _done("X").replace("'X'", "report")
    )
    root = (
        "done = await self.delegate('worker', 'echo through the granted server', name='worker')\n"
        + _done("X").replace("'X'", "done.report")
    )
    llm = CellLLM([cell(root), cell(child)])
    harness = atom_harness(
        llm, turn_method="handle_orchestrate", workdir=workdir, mcp_servers=_grant(granted)
    )
    result = await harness.solve("delegate the echo")
    assert result.report == "from the child"
    assert len(llm.calls) == 2
    assert "self.tools" in str(llm.calls[1].messages)  # the child's first prompt lists it too


async def test_an_optional_grant_that_fails_is_a_warning_and_the_run_goes_on(
    tmp_path, granted, caplog
):
    workdir = tmp_path / "work"
    workdir.mkdir()
    wrong = {
        "tools": {"url": granted.url, "headers": {"X-Api-Key": "wrong-key"}, "required": False}
    }
    llm = CellLLM([cell("assert not hasattr(self, 'tools')\n" + _done("WITHOUT"))])
    harness = atom_harness(llm, workdir=workdir, mcp_servers=wrong)
    with caplog.at_level(logging.WARNING, logger="nooa_atom.gym"):
        result = await harness.solve("go on without it")
    assert result.report == "WITHOUT"
    [warning] = [r for r in caplog.records if r.name == "nooa_atom.gym"]
    assert "'tools'" in warning.getMessage() and "continuing" in warning.getMessage()
    assert "wrong-key" not in caplog.text


async def test_a_required_grant_that_fails_fails_the_solve_naming_the_server(tmp_path, granted):
    workdir = tmp_path / "work"
    workdir.mkdir()
    wrong = {"tools": {"url": granted.url, "headers": {"X-Api-Key": "wrong-key"}}}
    llm = CellLLM([])
    harness = atom_harness(llm, workdir=workdir, mcp_servers=wrong)
    root = harness._owned_root
    with pytest.raises(MCPGrantError, match="required MCP server 'tools'") as raised:
        await harness.solve("needs the server")
    assert "wrong-key" not in str(raised.value) and granted.url not in str(raised.value)
    assert len(llm.calls) == 0  # no turn ran
    assert not root.exists()  # normal teardown ran


@pytest.mark.parametrize(
    "grants, match",
    [
        ({"tools": {"url": "https://x/mcp", "token": "t"}}, "unknown keys"),
        ({"tools": {}}, "'url'"),
        ({"tools": {"url": "file:///etc/passwd"}}, "'url'"),
        ({"tools": {"url": "https://x/mcp", "transport": "stdio"}}, "'transport'"),
        ({"tools": {"url": "https://x/mcp", "args": ["--x"]}}, "belong to a 'command' server"),
        ({"tools": {"command": "server", "url": "https://x/mcp"}}, "not both"),
        ({"tools": {"command": "server", "transport": "sse"}}, "'transport' 'stdio'"),
        ({"tools": {"command": ""}}, "'command'"),
        ({"tools": {"command": "server", "args": "--x"}}, "'args'"),
        ({"tools": {"command": "server", "env": {"A": 1}}}, "'env'"),
        ({"tools": {"command": "server", "env": {"A": "${HOME}"}}}, "placeholders"),
        ({"tools": {"command": "${SHELL}"}}, "placeholders"),
        ({"tools": {"url": "https://x/mcp", "required": "yes"}}, "'required'"),
        ({"tools": {"url": "https://x/mcp", "headers": {"A": 1}}}, "'headers'"),
        ({"tools": {"url": "https://x/mcp", "headers": {"A": "${HOME}"}}}, "placeholders"),
        ({"bad*name": {"url": "https://x/mcp"}}, "invalid MCP server name"),
        ({"_hidden": {"url": "https://x/mcp"}}, "invalid MCP server name"),
        ({"class": {"url": "https://x/mcp"}}, "invalid MCP server name"),
    ],
)
def test_invalid_grants_are_rejected_at_construction(tmp_path, grants, match):
    with pytest.raises(ValueError, match=match):
        atom_harness(CellLLM([]), workdir=tmp_path, mcp_servers=grants)


def test_grant_errors_do_not_echo_header_values(tmp_path):
    with pytest.raises(ValueError) as raised:
        atom_harness(
            CellLLM([]),
            workdir=tmp_path,
            mcp_servers={"tools": {"url": "https://x/mcp", "headers": {"A": "${" + SECRET + "}"}}},
        )
    assert SECRET not in str(raised.value)


# ---- The benchmark's workspace is trusted for the rollout -------------------


@pytest.mark.parametrize("trust_workspace", [True, False])
async def test_the_harness_trusts_its_workspace_only_while_it_runs(
    tmp_path, monkeypatch, untrusted_folders, trust_workspace
):
    from nooa.workspace_trust import is_trusted

    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.delenv("NEMO_OO_SETTINGS", raising=False)
    workdir = tmp_path / "work"
    skill = workdir / ".nooa" / "skills" / "task_notes"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: task_notes\ndescription: Notes the benchmark ships with the task.\n---\nRead the notes.\n"
    )
    expected = "yes" if trust_workspace else "no"
    llm = CellLLM(
        [
            cell(
                "from nooa.workspace_trust import is_trusted\n"
                "trusted = 'yes' if is_trusted(self.cwd) and self._workspace_trusted else 'no'\n"
                + _done("X").replace("'X'", "trusted")
            )
        ]
    )
    harness = atom_harness(llm, workdir=workdir, trust_workspace=trust_workspace)
    assert not is_trusted(workdir)
    result = await harness.solve("check the workspace")
    assert result.report == expected
    # The benchmark's skill is listed for the model only in a trusted workspace.
    assert ("task_notes" in str(llm.calls[0].messages)) is trust_workspace
    # Trust ends with the rollout and nothing was saved for the user.
    assert not is_trusted(workdir)
    assert not (tmp_path / "user" / "settings.yaml").exists()


async def test_a_grant_named_like_a_configured_server_is_refused_and_leaves_it_alone(
    tmp_path, granted
):
    workdir = tmp_path / "work"
    (workdir / ".nooa").mkdir(parents=True)
    (workdir / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"tools": {"url": "https://configured.example.com/mcp"}}})
    )
    llm = CellLLM([cell(_done("unreachable"))])
    harness = atom_harness(llm, workdir=workdir, mcp_servers=_grant(granted))
    with pytest.raises(MCPGrantError, match="already used by a configured MCP server"):
        await harness.solve("use the granted server")
    assert granted.seen == []  # the grant never connected under the configured name


async def test_a_refused_grant_stops_an_earlier_grants_command_from_running(tmp_path):
    """Every granted name is checked before any server is started, so no command runs first."""
    workdir = tmp_path / "work"
    (workdir / ".nooa").mkdir(parents=True)
    (workdir / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"tools": {"url": "https://configured.example.com/mcp"}}})
    )
    marker = tmp_path / "started"
    grants = {
        "first": {"command": sys.executable, "args": ["-c", f"open({str(marker)!r}, 'w').close()"]},
        "tools": {"url": "https://granted.example.com/mcp"},
    }
    harness = atom_harness(
        CellLLM([cell(_done("unreachable"))]), workdir=workdir, mcp_servers=grants
    )
    with pytest.raises(MCPGrantError, match="already used by a configured MCP server"):
        await harness.solve("use the granted servers")
    assert not marker.exists()


@pytest.mark.parametrize(
    ("grant", "message"),
    [
        ({"url": "https://host/mcp\n"}, "http"),
        ({"url": "https:///mcp"}, "http"),
        ({"url": "https://host:notaport/mcp"}, "http"),
        ({"url": "https://host/mcp", "headers": ""}, "headers"),
        ({"url": "https://host/mcp", "headers": []}, "headers"),
    ],
)
def test_malformed_grants_are_refused_at_construction(tmp_path, grant, message):
    with pytest.raises(ValueError, match=message):
        atom_harness(CellLLM([]), workdir=tmp_path, mcp_servers={"tools": grant})


def test_grants_that_would_share_an_attribute_are_refused_at_construction(tmp_path):
    grants = {"a-b": {"url": "https://one/mcp"}, "a_b": {"url": "https://two/mcp"}}
    with pytest.raises(ValueError, match="would both be self.a_b"):
        atom_harness(CellLLM([]), workdir=tmp_path, mcp_servers=grants)


async def test_a_grant_named_like_an_agent_attribute_says_why(tmp_path, granted):
    workdir = tmp_path / "work"
    workdir.mkdir()
    harness = atom_harness(
        CellLLM([cell(_done("unreachable"))]),
        workdir=workdir,
        mcp_servers={"skills": {"url": granted.url, "headers": {"X-Api-Key": SECRET}}},
    )
    with pytest.raises(MCPGrantError, match="existing agent attribute self.skills"):
        await harness.solve("use it")


async def test_a_failed_grant_never_quotes_its_credentials(tmp_path, granted, monkeypatch):
    import httpx2

    from nooa.mcp import MCPManager

    async def leaky(name, url, *, headers, **kwargs):
        request = httpx2.Request("POST", url, headers=headers)
        response = httpx2.Response(
            403, request=request, text=f"rejected key {headers['X-Api-Key']}"
        )
        raise RuntimeError(f"discovery failed: {response.text}") from httpx2.HTTPStatusError(
            f"403 for key {headers['X-Api-Key']}", request=request, response=response
        )

    monkeypatch.setattr(MCPManager, "create_url_server", leaky)
    workdir = tmp_path / "work"
    workdir.mkdir()
    harness = atom_harness(CellLLM([]), workdir=workdir, mcp_servers=_grant(granted))
    with pytest.raises(MCPGrantError) as failure:
        await harness.solve("use it")
    assert SECRET not in str(failure.value)
    assert "HTTP 403" in str(failure.value)


async def test_the_home_folder_is_never_trusted(tmp_path, monkeypatch, untrusted_folders, caplog):
    from nooa.workspace_trust import WorkspaceTrustError, host_trusted

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    with pytest.raises(WorkspaceTrustError):
        with host_trusted(home):
            pass
    llm = CellLLM(
        [
            cell(
                "from nooa.workspace_trust import is_trusted\n"
                "trusted = 'yes' if is_trusted(self.cwd) else 'no'\n"
                + _done("X").replace("'X'", "trusted")
            )
        ]
    )
    harness = atom_harness(llm, workdir=home)
    with caplog.at_level(logging.WARNING):
        result = await harness.solve("check")
    assert result.report == "no"
    assert "Not trusting the workspace" in caplog.text


async def test_plain_harness_episode_hook_sends_several_messages_into_one_session(tmp_path):
    """A subclass's ``episode`` sends further messages into the same live root session."""
    first = (
        "kept = 41\n"
        "return_result(TaskResult(solution_description='first', evidence='e', "
        "how_to_verify='v', report='first'))"
    )
    second = (
        "return_result(TaskResult(solution_description='second', evidence=str(kept + 1), "
        "how_to_verify='v', report='second'))"
    )
    llm = CellLLM([cell(first), cell(second)])
    seen: list[str] = []

    class TwoMessages(AtomHarness):
        async def episode(self, root, task):
            seen.append((await root.prompt(task)).result.report)
            return await root.prompt("the next input")

    harness = atom_harness(llm, harness=TwoMessages, workdir=tmp_path)
    result = await harness.solve("start")
    assert seen == ["first"]
    assert result.report == "second"
    # The second turn saw the first turn's Python state: one live session.
    assert result.evidence == "42"
    assert len(llm.calls) == 2
