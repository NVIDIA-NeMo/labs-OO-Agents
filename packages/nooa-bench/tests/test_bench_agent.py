# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the generic BenchAgent with structured TaskResult output."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import textwrap

import pytest
from nooa_bench import bench_agent as bench_agent_module
from nooa_bench import runner
from nooa_bench.bench_agent import BenchAgent, TaskResult
from nooa_bench.rlm_bench_agent import RLMBenchAgent

from nooa.agentdoc import doc
from nooa.atif import Trajectory, atif_scope, enable_atif
from nooa.runtime.event_manager import EventManager
from nooa.unifiedllm import AssistantReasoning, AssistantText, FakeLLMClient, LLMResponse, ToolCall


class _FakeShell:
    def __init__(
        self, cwd: str, init_command: str | None = None, *, keep_background_on_close=False
    ) -> None:
        self.cwd = cwd
        self.init_command = init_command
        self.keep_background_on_close = keep_background_on_close
        self.commands: list[str] = []
        self._session = object()

    @property
    def session(self) -> object:
        return self._session

    async def run(self, command: str):
        self.commands.append(command)
        return None

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type", [BenchAgent, RLMBenchAgent])
async def test_working_directory_context_is_untraced(agent_type, monkeypatch, tmp_path):
    monkeypatch.setattr(bench_agent_module, "ShellTools", _FakeShell)
    agent = agent_type(llm=FakeLLMClient(), working_dir=str(tmp_path))
    try:
        assert getattr(agent_type._working_directory_context, "_no_trace", False)
        before = list(agent.event_manager.all_events())
        assert agent._working_directory_context() == f"Working directory for self.shell: {tmp_path}"
        assert list(agent.event_manager.all_events()) == before
    finally:
        await agent.aclose()


def test_trajectory_excludes_opaque_provider_state(monkeypatch, tmp_path):
    response = LLMResponse(
        parts=(
            AssistantText(text="public answer"),
            AssistantReasoning(
                text="portable reasoning", native={"encrypted_content": "provider-secret"}
            ),
        ),
    )
    manager = EventManager()
    manager.add(response)
    agent = type("Agent", (), {"event_manager": manager})()
    monkeypatch.setattr(runner, "LOGS_DIR", tmp_path)

    runner._write_trajectory(agent)

    payload = (tmp_path / "trajectory.json").read_text()
    assert "public answer" in payload
    assert "portable reasoning" in payload
    assert "provider-secret" not in payload
    assert "llm_state" not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type", [BenchAgent, RLMBenchAgent])
async def test_delegate_uses_framework_value_formatting(agent_type, monkeypatch, tmp_path):
    monkeypatch.setattr(bench_agent_module, "ShellTools", _FakeShell)
    code = (
        "return_result(TaskResult(solution_description=description, "
        "evidence=supplied_context['password'], how_to_verify='check'))"
    )
    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(id="cell", name="python_cell", arguments=json.dumps({"code": code}))
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    agent = agent_type(llm=llm, working_dir=str(tmp_path))
    try:
        value = {"password": "synthetic-example", "numbers": list(range(100))}
        result = await agent.delegate("inspect", value)
        assert result.solution_description == "inspect"
        assert result.evidence == "synthetic-example"
        rendered = str(llm.last_messages)
        assert "supplied_context" in rendered
        assert "synthetic-example" in rendered
        assert "[REDACTED]" not in rendered
    finally:
        await agent.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type", [BenchAgent, RLMBenchAgent])
async def test_delegate_exports_worker_to_active_atif_scope(agent_type, monkeypatch, tmp_path):
    """Delegation embeds worker steps in the parent trace without writing a child file."""
    monkeypatch.setattr(bench_agent_module, "ShellTools", _FakeShell)
    monkeypatch.setattr(bench_agent_module, "RepoTools", _FakeRepo)
    monkeypatch.setenv("ATIF_OUTPUT_DIR", str(tmp_path / "unexpected"))
    code = (
        "return_result(TaskResult(solution_description='worker-result', "
        "evidence='checked', how_to_verify='check'))"
    )
    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(id="cell", name="python_cell", arguments=json.dumps({"code": code}))
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    agent = agent_type(llm=llm, working_dir=str(tmp_path))
    path = tmp_path / "trajectory.json"
    try:
        async with atif_scope(agent, path=path):
            result = await agent.delegate("inspect")
        assert result.solution_description == "worker-result"
        trajectory = Trajectory.model_validate_json(path.read_text())
        children = trajectory.subagent_trajectories or []
        assert len(children) == 1
        assert children[0].agent.name == agent_type.__name__
        assert any(step.source == "agent" for step in children[0].steps)
        assert not (tmp_path / "unexpected").exists()
    finally:
        await agent.aclose()


@pytest.mark.asyncio
async def test_delegate_reuses_globally_enabled_atif_exporter(monkeypatch, tmp_path):
    """Global tracing and inherited scopes share one exporter per delegated worker."""
    import nooa.atif.install as atif_install
    from nooa import Agent
    from nooa.standalone import _atif_exporter_var

    monkeypatch.setattr(Agent, "__init__", Agent.__init__)
    monkeypatch.setattr(atif_install, "_AGENT_INIT_PATCHED", False)
    monkeypatch.setattr(atif_install, "_ENABLE_ATIF_CONFIG", {})
    monkeypatch.setattr(bench_agent_module, "ShellTools", _FakeShell)
    monkeypatch.setattr(bench_agent_module, "RepoTools", _FakeRepo)
    enable_atif(output_dir=tmp_path / "atif")
    code = (
        "return_result(TaskResult(solution_description='worker-result', "
        "evidence='checked', how_to_verify='check'))"
    )
    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(id="cell", name="python_cell", arguments=json.dumps({"code": code}))
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    agent = BenchAgent(llm=llm, working_dir=str(tmp_path))
    try:
        assert (await agent.delegate("inspect")).solution_description == "worker-result"
        assert _atif_exporter_var.get() is None
        paths = list((tmp_path / "atif").rglob("*.json"))
        assert len(paths) == 1
        trajectory = Trajectory.model_validate_json(paths[0].read_text())
        children = trajectory.subagent_trajectories or []
        assert len(children) == 1
        assert not children[0].subagent_trajectories
        assert any(step.source == "agent" for step in children[0].steps)
    finally:
        await agent.aclose()


@pytest.mark.parametrize(
    "how_to_verify", ["pytest tests/ -x", "Compare the totals in the report with the source table."]
)
def test_task_result_model(how_to_verify):
    """TaskResult validates required fields with solution_description."""
    r = TaskResult(
        solution_description="Fixed missing URL-encoding in auth.py with quote_plus().",
        evidence="pytest tests/ passed: 5 passed in 1.2s",
        how_to_verify=how_to_verify,
    )
    assert "URL-encoding" in r.solution_description
    assert r.how_to_verify == how_to_verify
    assert r.report == ""
    assert r.value == ""
    with_report = TaskResult(**r.model_dump(exclude={"report"}), report="Fixed URL-encoding.")
    assert with_report.report == "Fixed URL-encoding."
    properties = TaskResult.model_json_schema()["properties"]
    assert properties["how_to_verify"]["title"] == "How to Verify"
    assert "command_to_verify" not in properties


def test_trajectory_preserves_nested_json_without_private_state(monkeypatch, tmp_path):
    from pydantic import BaseModel, Field

    from nooa.context_blocks.events import ToolCallEvent, ToolResult
    from nooa.events import PythonOutput

    class Payload(BaseModel):
        answer: str = "visible"
        hidden: str = Field(default="hidden-secret", repr=False)
        excluded: str = Field(default="excluded-secret", exclude=True)

    response = LLMResponse(
        parts=(
            AssistantText(text="public answer"),
            AssistantReasoning(
                text="readable thought", native={"encrypted_content": "provider-secret"}
            ),
        )
    )
    call = ToolCallEvent(
        tool_call_id="c1",
        name="lookup",
        arguments={},
        result=ToolResult(tool_call_id="c1", content="actual result"),
    )
    nested = PythonOutput(
        tool_call_id="c1",
        execution_status="complete",
        execution_count=1,
        value={"responses": [response], "payload": Payload()},
    )
    manager = EventManager()
    manager.add(call)
    manager.add(nested)
    agent = type("Agent", (), {"event_manager": manager})()
    monkeypatch.setattr(runner, "LOGS_DIR", tmp_path)
    runner._write_trajectory(agent)
    encoded = (tmp_path / "trajectory.json").read_text()
    exported = json.loads(encoded)
    assert exported[0]["result"]["content"] == "actual result"
    assert exported[0]["result"]["tool_call_id"] == "c1"
    assert exported[1]["value"]["responses"][0]["content"] == "public answer"
    assert exported[1]["value"]["responses"][0]["reasoning"] == "readable thought"
    assert exported[1]["value"]["payload"] == {"answer": "visible"}
    assert "secret" not in encoded


def test_bench_agent_has_no_verify():
    """BenchAgent does not expose a verify() method."""
    assert not hasattr(BenchAgent, "verify")


def test_bench_agent_has_private_solve_task():
    """BenchAgent uses _solve_task (private) directly; no public solve_task wrapper."""
    assert hasattr(BenchAgent, "_solve_task")


def test_bench_agent_class_exists():
    """BenchAgent can be imported and has expected methods."""
    assert BenchAgent.__name__ == "BenchAgent"
    assert hasattr(BenchAgent, "_run_evaluation")


def test_bench_agent_close_is_hidden_from_model_docs():
    agent = BenchAgent(llm=FakeLLMClient())

    assert "def close(" not in doc(agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_class", [BenchAgent, RLMBenchAgent])
async def test_bench_agent_exposes_no_todo_interface(agent_class):
    """The todo tool is absent from attributes, prompts, live context and cell context."""
    from nooa.strategies import CodeActV2

    agent = agent_class(llm=FakeLLMClient())
    runtime = type("Runtime", (), {"agent": agent})()
    try:
        assert not hasattr(agent, "todo")
        assert "todo_status" not in agent.context_manager.keys()
        assert "TodoManager" not in agent.context_manager["python_cell_tools"]
        rendered = await CodeActV2().python_cell_context(runtime)
        assert "TaskResult" in rendered
        for text in (rendered, doc(agent_class), agent_class._solve_task.__doc__ or ""):
            assert "todo" not in text.lower()
    finally:
        await agent.aclose()


@pytest.mark.parametrize("agent_type", [BenchAgent, RLMBenchAgent])
def test_bench_agent_context_is_minimal_and_automatic(agent_type):
    """Only actionable live context is exposed; compaction is automatic."""
    agent = agent_type(llm=FakeLLMClient())

    keys = list(agent.context_manager.keys())

    assert "python_cell_tools" in keys
    assert "task" not in keys
    assert "context_usage" in keys
    assert getattr(agent, "_summarizers", [])


def test_task_text_is_not_retained_in_agent_state():
    """The method argument is the sole task copy; state must not duplicate it."""
    agent = BenchAgent(llm=FakeLLMClient())

    assert not hasattr(agent, "problem_statement")


def test_bench_agent_hides_manual_context_maintenance_apis():
    """The model should solve the task, not manually rewrite its prompt history."""
    agent = BenchAgent(llm=FakeLLMClient())

    agent_doc = doc(agent)

    assert "    context:" not in agent_doc
    assert "events:" not in agent_doc


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["plain answer", None, 42])
async def test_run_evaluation_handles_non_task_result(monkeypatch, tmp_path, value):
    monkeypatch.setattr(bench_agent_module, "ShellTools", _FakeShell)
    agent = BenchAgent(llm=FakeLLMClient(), working_dir=str(tmp_path))

    async def solve(_description):
        return value

    monkeypatch.setattr(agent, "_solve_task", solve)
    try:
        result = await agent._run_evaluation(
            {"problem_statement": "task", "working_dir": str(tmp_path)}
        )
        assert result == {
            "response": str(value) if value is not None else "",
            "success": True,
            "result": value,
        }
    finally:
        await agent.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "how_to_verify", ["pytest -q", "Compare the report totals with the source table."]
)
async def test_run_evaluation_returns_structured_task_result(monkeypatch, tmp_path, how_to_verify):
    shells: list[_FakeShell] = []

    def fake_make_shell(cwd: str, init_command=None, **kwargs):
        shell = _FakeShell(cwd)
        shells.append(shell)
        return shell

    async def fake_solve_task(description: str):
        assert description == "fix the bug"
        return TaskResult(
            solution_description="Fixed the bug.",
            evidence="pytest passed",
            how_to_verify=how_to_verify,
        )

    monkeypatch.setattr(bench_agent_module, "ShellTools", fake_make_shell)
    agent = BenchAgent(llm=FakeLLMClient())
    monkeypatch.setattr(agent, "_solve_task", fake_solve_task)

    result = await agent._run_evaluation(
        {"problem_statement": "fix the bug", "working_dir": str(tmp_path)}
    )

    assert result == {
        "response": how_to_verify,
        "success": True,
        "result": {
            "solution_description": "Fixed the bug.",
            "evidence": "pytest passed",
            "how_to_verify": how_to_verify,
            "report": "",
            "value": "",
        },
    }
    assert shells[-1].cwd == str(tmp_path)
    assert shells[0].closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["EXISTS", "  two\nlines \n", "0"])
async def test_run_evaluation_returns_exact_value_as_answer(monkeypatch, tmp_path, value):
    async def fake_solve_task(description: str):
        return TaskResult(
            solution_description="Kept the existing destination.",
            evidence="destination unchanged",
            how_to_verify="cat dest",
            report="EXISTS — the destination was already present.",
            value=value,
        )

    monkeypatch.setattr(bench_agent_module, "ShellTools", lambda cwd, **kwargs: _FakeShell(cwd))
    agent = BenchAgent(llm=FakeLLMClient())
    monkeypatch.setattr(agent, "_solve_task", fake_solve_task)

    result = await agent._run_evaluation(
        {"problem_statement": "move", "working_dir": str(tmp_path)}
    )

    assert result["answer"] == value
    assert result["response"] == "cat dest"
    assert result["result"]["value"] == value


def test_solve_task_prompts_for_exact_value():
    from nooa_bench.rlm_bench_agent import RLMBenchAgent

    for agent_class in (BenchAgent, RLMBenchAgent):
        assert "exactly that output in ``value``" in " ".join(
            agent_class._solve_task.__doc__.split()
        )
    description = TaskResult.model_json_schema()["properties"]["value"]["description"]
    assert "exact output the task asks for" in description
    assert "Leave empty when the task only asks for actions" in description


@pytest.mark.asyncio
async def test_run_evaluation_returns_failure_on_exception(monkeypatch, tmp_path):
    def fake_make_shell(cwd: str, init_command=None, **kwargs):
        return _FakeShell(cwd)

    async def fake_solve_task(description: str):
        raise RuntimeError("boom")

    monkeypatch.setattr(bench_agent_module, "ShellTools", fake_make_shell)
    agent = BenchAgent(llm=FakeLLMClient())
    monkeypatch.setattr(agent, "_solve_task", fake_solve_task)

    result = await agent._run_evaluation(
        {"user_message": "fix the bug", "working_dir": str(tmp_path)}
    )

    assert result == {"response": "", "success": False, "error": "boom"}


@pytest.mark.asyncio
async def test_run_evaluation_clears_optional_context_between_tasks(monkeypatch, tmp_path):
    """Absent per-task metadata must not leak from an earlier evaluation."""

    def fake_make_shell(cwd: str, init_command=None, **kwargs):
        return _FakeShell(cwd)

    async def fake_solve_task(description: str):
        return TaskResult(
            solution_description="Fixed.", evidence="check passed", how_to_verify="true"
        )

    monkeypatch.setattr(bench_agent_module, "ShellTools", fake_make_shell)
    agent = BenchAgent(llm=FakeLLMClient())
    monkeypatch.setattr(agent, "_solve_task", fake_solve_task)

    await agent._run_evaluation(
        {
            "problem_statement": "first",
            "working_dir": str(tmp_path),
            "instructions": "first-only constraint",
            "initial_observation": "first-only state",
        }
    )
    await agent._run_evaluation({"problem_statement": "second", "working_dir": str(tmp_path)})

    assert "instructions" not in agent.context_manager
    assert "initial_observation" not in agent.context_manager


@pytest.mark.asyncio
async def test_run_evaluation_requires_problem_statement(monkeypatch, tmp_path):
    """BenchAgent rejects tasks without a usable task description."""

    def fake_make_shell(cwd: str, init_command=None, **kwargs):
        return _FakeShell(cwd)

    monkeypatch.setattr(bench_agent_module, "ShellTools", fake_make_shell)
    agent = BenchAgent(llm=FakeLLMClient())

    with pytest.raises(ValueError, match="user_message, problem_statement, or task_description"):
        await agent._run_evaluation({"working_dir": str(tmp_path)})


def test_bench_agent_python_tools_follow_agent_attribute_order():
    """Python tool docs follow the model-facing shell, method-writing order."""
    agent = BenchAgent(llm=FakeLLMClient())

    keys = list(agent.context_manager.keys())
    assert "python_cell_tools" in keys

    python_tools_doc = agent.context_manager["python_cell_tools"]
    assert "class ShellTools" in python_tools_doc
    assert "def run(" in python_tools_doc
    assert "class RepoTools" not in python_tools_doc
    assert "class MethodWriting" in python_tools_doc
    assert "@strategy(PredictStrategy())" in python_tools_doc
    assert "asyncio.gather" in python_tools_doc
    assert agent.methodwriting._agent is agent
    assert python_tools_doc.index("class ShellTools") < python_tools_doc.index(
        "class MethodWriting"
    )


def test_bench_agent_has_no_repo_tools():
    """BenchAgent searches with the shell; it has no ``self.repo``."""

    agent = BenchAgent(llm=FakeLLMClient())

    assert not hasattr(agent, "repo")


def test_bench_agent_shell_keeps_background_jobs_on_close():
    """Servers the agent backgrounds must outlive it for the task verifier."""

    agent = BenchAgent(llm=FakeLLMClient())

    assert agent.shell.session.keep_background_on_close is True


def test_tool_repr_shows_state():
    """pprint()/repr expose held tool state instead of object addresses."""

    agent = BenchAgent(llm=FakeLLMClient())

    assert repr(agent.shell) == (
        f"ShellTools(cwd={agent.shell.cwd!s}, default_timeout={agent.shell.default_timeout!r})"
    )


def test_solve_task_prompt_is_compact_and_non_ritualized():
    """Prompt keeps core engineering invariants without mandatory planning theater."""
    prompt = BenchAgent._solve_task.__doc__ or ""

    assert "Inspect before editing" in prompt
    assert "minimum sufficient change" in prompt
    assert "1. Explore" not in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type", [BenchAgent, RLMBenchAgent])
async def test_bench_workers_start_with_task_local_state(agent_type, tmp_path):
    worker = agent_type(llm=FakeLLMClient(), working_dir=str(tmp_path), delegation_depth=1)
    try:
        assert not hasattr(worker, "v")
        assert worker._delegation_depth == 1
    finally:
        await worker.close()


def test_variants_share_identity_and_document_delegation_hierarchy():
    from nooa_bench import AGENT_CLASSES

    assert AGENT_CLASSES["rlm"] == "nooa_bench.rlm_bench_agent:RLMBenchAgent"
    for agent_type in (BenchAgent, RLMBenchAgent):
        prompt = doc(agent_type)
        assert "You are an autonomous software engineering agent." in prompt
        assert "Recursive same-kind delegation is bounded" in prompt
        assert "Inspect and integrate each result" in prompt


def test_rlm_identity_is_normalized_independently_of_python_docstring_dedent():
    import inspect

    prompt = RLMBenchAgent.__doc__
    assert prompt == inspect.cleandoc(prompt)
    assert "\nUse context-isolated subagents" in prompt
    assert prompt.startswith(inspect.cleandoc(BenchAgent.__doc__))


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type", [BenchAgent, RLMBenchAgent])
async def test_delegate_input_failure_closes_worker(agent_type, monkeypatch, tmp_path):
    shells = []

    class CountingShell(_FakeShell):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            shells.append(self)

    async def fail_solve(self, description, supplied_context=None):
        raise ValueError("invalid supplied context")

    monkeypatch.setattr(bench_agent_module, "ShellTools", CountingShell)
    monkeypatch.setattr(agent_type, "_solve_task", fail_solve)
    agent = agent_type(llm=FakeLLMClient(), working_dir=str(tmp_path))
    try:
        with pytest.raises(ValueError, match="invalid supplied context"):
            await agent.delegate("inspect", {"reference": "data"})
        assert len(shells) == 2
        assert shells[1].closed
        assert not getattr(agent.shell, "closed", False)
    finally:
        await agent.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type", [BenchAgent, RLMBenchAgent])
async def test_delegate_launches_isolated_subagent_of_same_type(agent_type, monkeypatch, tmp_path):
    observed = {}
    expected = TaskResult(
        solution_description="Inspected parser.",
        evidence="Focused check passed.",
        how_to_verify="pytest -q tests/test_parser.py",
    )

    async def fake_solve(self, description: str, supplied_context=None):
        observed.update(
            child_type=type(self),
            child=self,
            description=description,
            supplied_context=supplied_context,
            cwd=str(self.shell.cwd),
            depth=self._delegation_depth,
            max_depth=self._max_delegation_depth,
        )
        return expected

    async def fake_close(self):
        observed["closed"] = True

    monkeypatch.setattr(bench_agent_module, "ShellTools", _FakeShell)
    monkeypatch.setattr(agent_type, "_solve_task", fake_solve)
    monkeypatch.setattr(_FakeShell, "close", fake_close, raising=False)
    llm = FakeLLMClient()
    from nooa.interactive import SummarizationConfig

    config = SummarizationConfig(policy="none")
    agent = agent_type(llm=llm, working_dir=str(tmp_path), summarization=config)

    supplied = {"focus": "empty parser input"}
    result = await agent.delegate("inspect parser", supplied)

    assert result == expected
    assert observed["child_type"] is agent_type
    assert observed["child"] is not agent
    assert observed["child"].llm is llm
    assert observed["child"]._summarization is config
    assert observed["description"] == "inspect parser"
    assert observed["supplied_context"] is supplied
    assert observed["cwd"] == str(tmp_path)
    assert observed["depth"] == 1
    assert observed["max_depth"] == 4
    assert observed["child"].shell.init_command == bench_agent_module._OPTIONAL_TESTBED_ACTIVATE
    assert observed["closed"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type", [BenchAgent, RLMBenchAgent])
@pytest.mark.parametrize("depth,limit", [(2, 2), (5, None)])
async def test_delegate_rejects_unbounded_recursion(
    agent_type, monkeypatch, tmp_path, depth, limit
):
    monkeypatch.setattr(bench_agent_module, "ShellTools", _FakeShell)
    agent = agent_type(
        llm=FakeLLMClient(),
        working_dir=str(tmp_path),
        delegation_depth=depth,
        **({"max_delegation_depth": limit} if limit is not None else {}),
    )

    with pytest.raises(RuntimeError, match="maximum delegation depth"):
        await agent.delegate("delegate again")


def test_problem_statement_skips_blank_primary_field():
    """Blank higher-priority fields do not block fallback task text."""

    assert (
        bench_agent_module._problem_statement(
            {"user_message": "   ", "problem_statement": " use this "}
        )
        == "use this"
    )


def test_capability_and_delegation_examples_are_host_independent():
    from nooa.tools.method_writing_lib import MethodWriting

    assert "doc(self.methodwriting)" not in MethodWriting.__doc__
    assert "await self.delegate(objective, supplied_context)" in RLMBenchAgent._solve_task.__doc__


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type", [BenchAgent, RLMBenchAgent])
async def test_solve_task_uses_v2_single_tool_contract(agent_type, tmp_path):
    """Bench agents share CodeActV2's context contract.

    The single python_cell tool stays; duplicated framework blocks (state,
    execution_context, strategy prompt) are suppressed; the
    class docs render once, concisely, as the self block. The namespace context
    remains available without the automatic cell-state inventory.
    """
    code = (
        "return_result(TaskResult(solution_description='done', evidence='ran true', "
        "how_to_verify='true'))"
    )
    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[
                    ToolCall(id="call_1", name="python_cell", arguments=json.dumps({"code": code}))
                ],
                finish_reason="tool_calls",
                assistant_message={"role": "assistant", "content": ""},
            )
        ]
    )
    agent = agent_type(llm=llm, working_dir=str(tmp_path))
    from nooa.context_blocks.models import ContextWindowStats

    llm.config["max_tokens"] = 8000
    agent.runtime._last_context_stats = ContextWindowStats(
        context_blocks_count=5,
        events_count=12,
        prompt_tokens=24000,
        context_blocks_chars=10000,
        events_chars=30000,
        model_context_window=128000,
        reserved_output_tokens=8000,
    )
    try:
        result = await agent._solve_task("solve the supplied task")
        assert result.solution_description == "done"

        assert [tool.name for tool in llm.last_tools or []] == ["python_cell"]
        assert "doc(self.delegate)" in llm.last_tools[0].description
        assert "asyncio.gather" in llm.last_tools[0].description
        assert "PredictStrategy" in llm.last_tools[0].description
        system_prompt = "\n".join(
            str(message.get("content", ""))
            for message in llm.last_messages
            if message.get("role") == "system"
        )
        rendered = "\n".join(str(m.get("content", "")) for m in llm.last_messages)

        assert "<state" not in system_prompt
        assert "<execution_context" not in rendered
        assert "<context_usage" in rendered
        assert "Context: 24,000 / 120,000 usable tokens (20.0%)" in rendered
        assert "Compact history: self.events.collapse" in rendered
        assert "doc(self.events)" in rendered
        assert "doc(self.context)" in rendered
        assert "<strategy_prompt" not in rendered
        assert "<python_cell_tools" in system_prompt
        assert "<python_cell_context" in system_prompt
        assert "<python_cell_state" not in rendered
        assert "<self" in system_prompt
        assert "You are an autonomous software engineering agent." in system_prompt
        assert "Solve the supplied task completely." in rendered
        assert "MethodWriting" in rendered
        assert "doc(self.writing)" not in rendered
        assert "supplied_context" in rendered
        # The prefix uses concise docs; doc(self.delegate) expands the guidance.
        assert "ordinary method argument" in doc(agent.delegate)
        # Size guard against prompt bloat. Import lines in the cell context use
        # each symbol's declared module (stable across reloads), which is ~80
        # characters longer than the shortest public paths were.
        assert len(system_prompt) < 20_500
    finally:
        await agent.close()


def test_bench_import_does_not_import_nooa_atom():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from nooa_bench import bench_agent
assert bench_agent.BenchAgent
for name in ('agent', 'activity', 'slash_commands', 'settings'):
    assert 'nooa_cli.coding.' + name not in sys.modules, name
# When nooa-atom is installed, nooa-cli loads its light `nooa atom` command
# plugin; nothing else of nooa-atom (its session layer, agent, bench agent).
plugin = {'nooa_atom', 'nooa_atom.acp', 'nooa_atom.acp.cli'}
assert not [m for m in sys.modules if m.startswith('nooa_atom') and m not in plugin]
""",
        ],
        check=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type", [BenchAgent, RLMBenchAgent])
async def test_original_task_remains_after_prefill_compaction(agent_type, tmp_path):
    class CompactingLLM(FakeLLMClient):
        async def acall(self, messages, **kwargs):
            if not self.compacted:
                tags = list(agent.event_manager.keys())
                agent.event_manager.collapse(tags[0], tags[-1], summary_text="no task text here")
                self.compacted = True
            return await super().acall(messages, **kwargs)

    def response(code, call_id):
        return LLMResponse(
            parts=(ToolCall(id=call_id, name="python_cell", arguments=json.dumps({"code": code})),),
            finish_reason="tool_calls",
        )

    llm = CompactingLLM(
        scripted_responses=[
            response("pass", "one"),
            response(
                "assert ShellTools is not None and MethodWriting is not None\n"
                "return_result(TaskResult(solution_description='done', evidence='ok', how_to_verify='true'))",
                "two",
            ),
        ]
    )
    llm.compacted = False
    agent = agent_type(llm=llm, working_dir=str(tmp_path))
    try:
        description = (
            "task start " + "a" * 3000 + " MIDDLE-TASK-INSTRUCTIONS " + "b" * 3000 + " task end"
        )
        supplied_context = "context start " + "c" * 3000 + " MIDDLE-SUPPLIED-CONTEXT " + "d" * 3000
        assert (
            await agent._solve_task(description, supplied_context=supplied_context)
        ).solution_description == "done"
        assert llm.compacted
        rendered = str(llm.last_messages)
        assert len(llm.calls) == 2
        # The first model request includes the input prefill; the second must
        # retain the full task after that prefill has been summarized away.
        for call in llm.calls:
            messages = str(call.messages)
            assert "MIDDLE-TASK-INSTRUCTIONS" in messages
            assert "MIDDLE-SUPPLIED-CONTEXT" not in messages
        initial_prefill = str([m for m in llm.calls[0].messages if m["role"] != "system"])
        assert "MIDDLE-TASK-INSTRUCTIONS" in initial_prefill
        persistent_context = str([m for m in llm.calls[1].messages if m["role"] == "system"])
        assert "MIDDLE-TASK-INSTRUCTIONS" in persistent_context
        assert "MIDDLE-SUPPLIED-CONTEXT" not in persistent_context
        assert "MIDDLE-TASK-INSTRUCTIONS" in rendered
        assert "TaskResult" in rendered
    finally:
        await agent.close()


def test_task_result_is_the_core_class():
    """Bench and the Atom agent's children return one TaskResult class: the core one."""
    from nooa.interactive import TaskResult as CoreTaskResult

    assert TaskResult is CoreTaskResult
    fields = TaskResult.model_fields
    assert "cite the actual results" in (fields["evidence"].description or "")
    assert fields["how_to_verify"].title == "How to Verify"


def test_bench_agents_enable_the_default_loop_guard():
    """BenchAgent and RLMBenchAgent share this strategy for _solve_task."""
    from nooa.config import LoopGuardConfig

    config = bench_agent_module._SOLVE_STRATEGY.config
    assert config.loop_guard == LoopGuardConfig()
    assert config.max_retries == 10


@pytest.mark.asyncio
async def test_delegate_preserves_legacy_constructor(tmp_path):
    class LegacyAgent(BenchAgent):
        def __init__(
            self, llm, *, working_dir, delegation_depth, max_delegation_depth, summarization
        ):
            super().__init__(
                llm=llm,
                working_dir=working_dir,
                delegation_depth=delegation_depth,
                max_delegation_depth=max_delegation_depth,
                summarization=summarization,
            )

        async def _solve_task(self, description, supplied_context=None):
            return self._delegation_depth

    agent = LegacyAgent(
        FakeLLMClient(),
        working_dir=str(tmp_path),
        delegation_depth=0,
        max_delegation_depth=1,
        summarization=None,
    )
    try:
        assert await agent.delegate("check child") == 1
    finally:
        await agent.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("from_child_task", [False, True])
async def test_reentrant_close_leaves_storage_open_for_cleanup(
    tmp_path, monkeypatch, from_child_task
):
    from unittest.mock import Mock

    from nooa.storage import SQLiteStorageManager

    agent = BenchAgent(llm=FakeLLMClient(), sessions_dir=tmp_path)
    storage = agent._session_storage
    close = Mock(wraps=storage.close)
    monkeypatch.setattr(storage, "close", close)

    async def write():
        storage.save_snapshot_json("{}", snapshot_id="from-cleanup")

    reentered = False

    async def reenter():
        nonlocal reentered
        if from_child_task:
            await asyncio.create_task(agent.aclose())
        else:
            await agent.aclose()
        reentered = True

    agent.event_manager.on_close(write)
    agent.event_manager.on_close(reenter)  # Callbacks run in reverse registration order.
    await asyncio.wait_for(agent.aclose(), timeout=5)
    assert reentered  # Callback exceptions are otherwise logged and swallowed.
    close.assert_called_once_with()
    with SQLiteStorageManager(storage.path, must_exist=True) as reopened:
        assert reopened.get_latest_snapshot_id() == "from-cleanup"


@pytest.mark.asyncio
async def test_sessions_dir_keeps_the_event_history_in_a_database_file(tmp_path, monkeypatch):
    """Without sessions_dir the history lives in memory and ends with the process. With it the
    agent writes its events to a database file of its own in that folder, so a run can be
    inspected afterwards; an agent it delegates to gets its own file there."""
    import sqlite3

    code = (
        "return_result(TaskResult(solution_description='done', evidence='ran true', "
        "how_to_verify='true'))"
    )
    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[
                    ToolCall(id="call_1", name="python_cell", arguments=json.dumps({"code": code}))
                ],
                finish_reason="tool_calls",
                assistant_message={"role": "assistant", "content": ""},
            )
        ]
    )
    sessions = tmp_path / "sessions"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(tmp_path)
    agent = BenchAgent(llm=llm, working_dir=str(tmp_path), sessions_dir="sessions")
    try:
        monkeypatch.chdir(elsewhere)
        result = await agent.delegate("solve the supplied task")
        assert result.solution_description == "done"
    finally:
        await agent.close()
    assert not (elsewhere / "sessions").exists()
    files = sorted(sessions.glob("*.db"))
    assert len(files) == 2  # one per agent
    rows = []
    for file in files:
        with sqlite3.connect(file) as connection:
            tables = [name for (name,) in connection.execute("select name from sqlite_master")]
            events = next(name for name in tables if "event" in name)
            rows.append(connection.execute(f"select count(*) from {events}").fetchone()[0])
    assert sorted(rows)[0] == 0 and sorted(rows)[1] > 0  # the agent that ran wrote its history
    # A closed database is one file, with the manager's lock file beside it: no journal or
    # write-ahead files that a copy of the folder would have to carry.
    assert {path.suffix for path in sessions.iterdir()} == {".db", ".lock"}


@pytest.mark.asyncio
async def test_relative_sessions_dir_reconnects_to_original_database(tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(tmp_path)
    agent = BenchAgent(working_dir=str(tmp_path), sessions_dir="sessions")
    try:
        storage = agent._session_storage
        snapshot = storage.save_snapshot_json("{}")
        monkeypatch.chdir(elsewhere)
        storage._reconnect()
        assert storage.get_latest_snapshot_id() == snapshot
    finally:
        await agent.aclose()


@pytest.mark.parametrize("existing", [False, True])
def test_new_recording_permissions_with_permissive_umask(tmp_path, existing):
    sessions = tmp_path / "recordings" / "sessions"
    if existing:
        sessions.parent.mkdir()
        sessions.parent.chmod(0o755)
        sessions.mkdir()
        sessions.chmod(0o755)
    # Give only the child a permissive umask. Hold a transaction open so the test
    # observes SQLite's rollback journal before it is unlinked on commit.
    script = textwrap.dedent("""\
        import asyncio
        import stat
        import sys
        from pathlib import Path
        from unittest.mock import patch
        from nooa_bench.bench_agent import BenchAgent

        folder = Path(sys.argv[1])
        with patch("nooa.agent._try_auto_enable_tracing"):
            agent = BenchAgent(working_dir=str(folder.parent), sessions_dir=folder)
        try:
            db = agent._session_storage.path
            agent._session_storage._conn.execute("CREATE TABLE scratch (n INTEGER)")
            agent._session_storage._conn.execute("INSERT INTO scratch VALUES (1)")
            for path in (db, db.with_suffix(".lock"), Path(str(db) + "-journal")):
                assert stat.S_IMODE(path.stat().st_mode) == 0o600, path
        finally:
            asyncio.run(agent.aclose())
    """)
    subprocess.run([sys.executable, "-c", script, str(sessions)], check=True, umask=0)
    for folder in (sessions, sessions.parent):
        assert folder.stat().st_mode & 0o777 == (0o755 if existing else 0o700)


def test_sessions_dir_and_storage_together_are_refused(tmp_path):
    from nooa.storage import InMemoryStorageManager

    with pytest.raises(ValueError, match="sessions_dir or storage"):
        BenchAgent(
            llm=FakeLLMClient(),
            working_dir=str(tmp_path),
            sessions_dir=tmp_path / "sessions",
            storage=InMemoryStorageManager(),
        )
    assert not (tmp_path / "sessions").exists()


@pytest.mark.parametrize("failure", ["base", "summarizer"])
def test_constructor_failure_releases_session_storage(tmp_path, monkeypatch, failure):
    from nooa.storage import SQLiteStorageManager

    def fail(*args):
        raise RuntimeError("cannot install summarizer")

    if failure == "base":
        kwargs = {"unknown_argument": True}
        error = pytest.raises(TypeError, match="unknown_argument")
    else:
        kwargs = {}
        monkeypatch.setattr(bench_agent_module, "install_summarizer", fail)
        error = pytest.raises(RuntimeError, match="cannot install summarizer")
    with error:
        BenchAgent(sessions_dir=tmp_path, **kwargs)

    (database,) = tmp_path.glob("*.db")
    with SQLiteStorageManager(database, must_exist=True):
        pass  # An open manager would still hold the session lock.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent,turn_method",
    [
        ("nooa_bench.gym:BenchAgentHarness", None),
        ("nooa_bench.bench_agent:BenchAgent", "_solve_task"),  # run directly, as a plain agent
    ],
)
async def test_worker_closes_bench_storage_when_the_turn_fails(
    tmp_path, monkeypatch, agent, turn_method
):
    """A turn that fails before any model call still ends with the host closing the harness,
    which releases the session database."""
    from nooa_bench.gym_worker import run_payload

    from nooa.storage import SQLiteStorageManager

    async def refuse(self, task, **kwargs):
        raise RuntimeError("the turn cannot start")

    monkeypatch.setattr(BenchAgent, "_solve_task", refuse)
    sessions = tmp_path / "sessions"
    episode = await run_payload(
        {
            "agent": agent,
            **({"turn_method": turn_method} if turn_method else {}),
            "agent_kwargs": {"sessions_dir": str(sessions)},
            "task": "task",
            "model_url": "http://127.0.0.1:1/v1",
            "workdir": str(tmp_path),
        },
        tmp_path / "result.json",
        handle_sigterm=False,
    )
    assert episode.stop_reason == "error" and "the turn cannot start" in (episode.error or "")
    assert not episode.model_calls
    (database,) = sessions.glob("*.db")
    with SQLiteStorageManager(database, must_exist=True):
        pass  # An open manager would still hold the session lock.


@pytest.mark.asyncio
async def test_a_failed_turn_and_a_failed_close_are_both_reported(tmp_path, monkeypatch, caplog):
    """When the turn fails and closing the recording fails too, the episode keeps the turn's
    error and the close failure is logged; neither hides the other."""
    from nooa_bench.gym_worker import run_payload

    from nooa.storage import SQLiteStorageManager

    close = SQLiteStorageManager.close
    attempts = 0

    def failing_close(storage):
        nonlocal attempts
        attempts += 1
        close(storage)
        raise OSError("injected recording close failure")

    async def refuse(self, task, **kwargs):
        raise RuntimeError("the turn cannot start")

    monkeypatch.setattr(SQLiteStorageManager, "close", failing_close)
    monkeypatch.setattr(BenchAgent, "_solve_task", refuse)
    with caplog.at_level("WARNING"):
        episode = await run_payload(
            {
                "agent": "nooa_bench.gym:BenchAgentHarness",
                "agent_kwargs": {"sessions_dir": str(tmp_path / "sessions")},
                "task": "task",
                "model_url": "http://127.0.0.1:1/v1",
                "workdir": str(tmp_path),
            },
            tmp_path / "result.json",
            handle_sigterm=False,
        )
    assert episode.stop_reason == "error" and "the turn cannot start" in (episode.error or "")
    assert attempts == 1
    assert "injected recording close failure" in caplog.text


@pytest.mark.asyncio
async def test_caller_storage_survives_failure_and_close(tmp_path):
    from nooa_bench.gym import BenchAgentHarness
    from nooa_bench.harness import TaskSetup

    from nooa.storage import SQLiteStorageManager

    with SQLiteStorageManager(tmp_path / "caller.db") as storage:
        with pytest.raises(TypeError, match="unknown_argument"):
            BenchAgent(storage=storage, unknown_argument=True)
        harness = BenchAgentHarness(
            FakeLLMClient(), TaskSetup(workdir=str(tmp_path)), storage=storage
        )
        await harness.close()
        await harness.close()
        assert storage.get_latest_snapshot_id() is None


@pytest.mark.asyncio
async def test_close_after_solve_does_not_close_storage_twice(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from nooa_bench.gym import BenchAgentHarness
    from nooa_bench.harness import TaskSetup

    harness = BenchAgentHarness(
        FakeLLMClient(), TaskSetup(workdir=str(tmp_path), sessions_dir=str(tmp_path / "s"))
    )
    storage = harness.agent._session_storage
    close = Mock(wraps=storage.close)
    monkeypatch.setattr(storage, "close", close)

    async def solve(task):
        return task

    monkeypatch.setattr(harness.agent, "_solve_task", solve)
    assert await harness.solve("ok") == "ok"
    close.assert_called_once_with()
    await harness.close()
    close.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type", [BenchAgent, RLMBenchAgent])
async def test_the_first_context_snapshot_is_not_blank(agent_type, tmp_path):
    """The first snapshot is taken before any model response, so no usage is measured. It
    used to be an empty block, and under the append policy it stays in the history. It now
    says that the first response is awaited and carries the pointers to the history and
    context APIs; once a response has been counted, the block reports the usage."""
    code = (
        "return_result(TaskResult(solution_description='done', evidence='ran true', "
        "how_to_verify='true'))"
    )
    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[
                    ToolCall(id="call_1", name="python_cell", arguments=json.dumps({"code": code}))
                ],
                finish_reason="tool_calls",
                assistant_message={"role": "assistant", "content": ""},
            )
        ]
    )
    agent = agent_type(llm=llm, working_dir=str(tmp_path))
    try:
        assert agent.context_stats is None
        first = agent._context_usage()
        assert first.startswith("Context: awaiting first model response")
        assert "self.events.collapse" in first and "doc(self.context)" in first
        await agent._solve_task("solve the supplied task")
        rendered = "\n".join(str(m.get("content", "")) for m in llm.last_messages)
        assert "Context: awaiting first model response" in rendered  # the first request
        from nooa.context_blocks.models import ContextWindowStats

        agent.runtime._last_context_stats = ContextWindowStats(
            context_blocks_count=5,
            events_count=12,
            prompt_tokens=24000,
            context_blocks_chars=10000,
            events_chars=30000,
            model_context_window=128000,
            reserved_output_tokens=8000,
        )
        later = agent._context_usage()
        assert "24,000 / 120,000 usable tokens" in later
        assert "awaiting first model response" not in later
    finally:
        await agent.close()
