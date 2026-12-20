# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Conformance of the shipped harnesses to the harness protocol (``nooa_bench.harness``).

Every class a Gym run can name is put through the same checks, against a scripted model:
``nooa_bench.gym:ShellAgent`` (a plain agent, run through the default harness),
``nooa_bench.gym:BenchAgentHarness`` and ``nooa_atom.gym:AtomHarness``. Most checks go through
the worker (``run_payload``), the way Gym runs a harness: a payload names the class, and the
result is what Gym reads. A harness written elsewhere can be held against the same checks by
adding a case.

These are tests of the three shipped agents: each case scripts the model the way that agent
works. The check that knows nothing of the agent, with a real model, is the command
``python -m nooa_bench.harness_check module:Class``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from nooa_bench import gym_worker
from nooa_bench.gym import BenchAgentHarness, ShellAgent, _RecordingClient
from nooa_bench.harness import DefaultHarness, TaskSetup, check_harness, is_harness

from nooa.unifiedllm import FakeLLMClient, LLMResponse, Tool, ToolCall

_RESULT = (
    "return_result(TaskResult(solution_description='s', evidence='e', how_to_verify='v', "
    "{field}='finished'))"
)


@dataclass(frozen=True)
class Case:
    """One class a run can name, and how a scripted model drives its agent."""

    agent: str  # the payload's ``agent``
    code_cells: bool  # the model writes Python cells (else it calls function tools)
    binds_skills: bool  # a task's skills folder is bound (else the task is refused)
    keeps_sessions: bool  # session records are written into ``sessions_dir``
    result_field: str = "value"  # the TaskResult field the final cell fills in
    read_skill: str = ""  # a Python expression for the text of the skill bound as {attr}
    settings: dict[str, Any] = field(default_factory=dict)  # the run's ``agent_kwargs``

    def finish(self) -> list[Any]:
        """The model's script for a task that needs nothing: one final answer."""
        return [_RESULT.format(field=self.result_field)] if self.code_cells else [{"text": "done"}]

    def use_tool(self, *, skill: str | None = None) -> list[Any]:
        """The model's script that calls the task's ``lookup`` tool, then answers.

        With ``skill``, the model first reads the task skill bound under that name.
        """
        if not self.code_cells:
            return [{"call": "lookup", "arguments": {"key": "a"}}, {"text": "done"}]
        lines = []
        if skill is not None:
            lines.append(f"assert 'Use the guide.' in {self.read_skill.format(attr=skill)}")
        lines.append("print(await self.task_tools.lookup(key='a'))")
        return ["\n".join(lines), *self.finish()]


def _atom_settings() -> dict[str, Any]:
    from nooa_atom.benchmark_policy import POLICY

    return {
        "benchmark_policy": POLICY,
        "experimental_done_reflection": False,
        "benchmark_allow_session_titles": False,
        "session_name": "conformance",
    }


CASES = {
    "shell": Case(
        "nooa_bench.gym:ShellAgent", code_cells=False, binds_skills=False, keeps_sessions=False
    ),
    "bench": Case(
        "nooa_bench.gym:BenchAgentHarness",
        code_cells=True,
        binds_skills=True,
        keeps_sessions=False,
        read_skill="doc(self.{attr})",
    ),
    "atom": Case(
        "nooa_atom.gym:AtomHarness",
        code_cells=True,
        binds_skills=True,
        keeps_sessions=True,
        result_field="report",
        read_skill="self.skills.doc('{attr}')",
    ),
}


@pytest.fixture(params=sorted(CASES))
def case(request) -> Case:
    chosen = CASES[request.param]
    if request.param == "atom":
        pytest.importorskip("nooa_atom.gym")
        return Case(**{**chosen.__dict__, "settings": _atom_settings()})
    return chosen


@pytest.fixture(autouse=True)
def _isolated_host(tmp_path, monkeypatch):
    """Keep the developer's machine out of the tests: no trace viewer, no user settings."""
    monkeypatch.setattr("nooa.agent._auto_tracing_attempted", True)
    monkeypatch.setattr("nooa.tracing._litellm_journal._post_json", lambda *args, **kwargs: None)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path / ".nooa"))
    monkeypatch.delenv("NOOA_SESSIONS_DIR", raising=False)


@pytest.fixture
def model(monkeypatch):
    """A scripted model behind the worker's own client: each request takes the next script.

    A script is Python source (the model runs it in the agent's Python tool), ``{"call": name,
    "arguments": {...}}`` (the model calls that function tool) or ``{"text": ...}`` (the model
    answers in text). Yields the list to fill; a request with no script left fails the test.
    """
    scripts: list[Any] = []
    served = 0

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal served
        served += 1
        body = json.loads(request.content)
        assert scripts, "the model was asked for more than the test scripted"
        script = scripts.pop(0)
        offered = {tool["name"] for tool in body.get("tools", [])}
        if isinstance(script, dict) and "text" in script:
            output = [
                {
                    "type": "message",
                    "id": f"msg_{served}",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": script["text"], "annotations": []}],
                }
            ]
        else:
            if isinstance(script, dict):
                name, arguments = script["call"], script["arguments"]
                assert name in offered, f"the model was not offered {name!r}: {sorted(offered)}"
            else:
                name = "python_cell" if "python_cell" in offered else "execute_python"
                arguments = {"code": script}
            output = [
                {
                    "type": "function_call",
                    "id": f"fc_{served}",
                    "call_id": f"call_{served}",
                    "name": name,
                    "arguments": json.dumps(arguments),
                    "status": "completed",
                }
            ]
        return httpx.Response(
            200,
            json={
                "id": f"resp_{served}",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "gym-policy",
                "output": output,
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
        )

    original = _RecordingClient.__init__

    def init(client, *args, **kwargs):
        original(client, *args, **kwargs)
        http = client._http.httpx_async
        mock = httpx.MockTransport(respond)
        http._transport = mock
        http._mounts = dict.fromkeys(http._mounts, mock)

    monkeypatch.setattr(_RecordingClient, "__init__", init)
    return scripts


@pytest.fixture
def task_tools(monkeypatch):
    """The task's tools, in place of Gym's Resources server: one ``lookup`` tool.

    Returns the keys it was called with. The payload still names the tool and its grant.
    """
    from pydantic import BaseModel, Field

    class LookupArguments(BaseModel):
        key: str = Field(description="The key to look up")

    calls: list[str] = []

    async def lookup(key: str) -> str:
        calls.append(key)
        return f"found {key}"

    def resource_tools(schemas, **access):
        assert [schema["name"] for schema in schemas] == ["lookup"]
        return [
            Tool(
                name="lookup",
                description="Look a key up.",
                callable=lookup,
                parameters_model=LookupArguments,
            )
        ]

    monkeypatch.setattr(gym_worker, "resource_tools", resource_tools)
    return calls


_TOOLS_PAYLOAD = {
    "tools": [
        {
            "type": "function",
            "name": "lookup",
            "description": "Look a key up.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string", "description": "The key to look up"}},
                "required": ["key"],
            },
        }
    ],
    "tool_access": {"base_url": "http://resources.invalid", "headers": {}, "cookies": {}},
}


def _skills_folder(root: Path, *names: str) -> Path:
    for name in names:
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: The {name} guide.\n---\nUse the guide.\n",
            encoding="utf-8",
        )
    return root


async def _run(tmp_path: Path, case_or_agent: Case | str, **payload: Any):
    """Run one payload through the worker, as Gym does, and return the episode it wrote."""
    workdir = tmp_path / "work"
    workdir.mkdir(exist_ok=True)
    agent, settings = (
        (case_or_agent.agent, case_or_agent.settings)
        if isinstance(case_or_agent, Case)
        else (case_or_agent, {})
    )
    settings = {**settings, **payload.pop("agent_kwargs", {})}
    return await gym_worker.run_payload(
        {
            "task": "do the task",
            "agent": agent,
            "model_url": "http://policy.invalid/v1",
            "workdir": str(workdir),
            "payload_version": 1,
            **({"agent_kwargs": settings} if settings else {}),
            **payload,
        },
        tmp_path / "result.json",
        handle_sigterm=False,
    )


def _events(episode) -> list[tuple[str, str, str]]:
    report = json.loads(episode.runtime.get("setup", "[]"))
    return [(event["step"], event["item"], event["outcome"]) for event in report]


# --- the three calls ------------------------------------------------------------------------------


def _direct(name: str, workdir: Path, **setup: Any):
    """The harness built by hand, as a host builds it, with a fake model that answers once."""
    task_setup = TaskSetup(workdir=str(workdir), **setup)
    if name == "shell":
        llm: Any = FakeLLMClient([LLMResponse(content="done")], strict_exhaustion=True)
        return DefaultHarness.for_agent(ShellAgent)(llm, task_setup), "done"
    cell = ToolCall(
        id="call_1",
        name="python_cell",
        arguments=json.dumps({"code": _RESULT.format(field=CASES[name].result_field)}),
    )
    llm = FakeLLMClient(
        [LLMResponse(content="", tool_calls=[cell], finish_reason="tool_calls")],
        strict_exhaustion=True,
    )
    if name == "bench":
        return BenchAgentHarness(llm, task_setup), "finished"
    from nooa_atom.gym import AtomHarness

    return AtomHarness(llm, task_setup), "finished"


@pytest.mark.parametrize("name", sorted(CASES))
async def test_it_is_built_from_a_task_setup_solves_and_closes_twice(tmp_path, name):
    if name == "atom":
        pytest.importorskip("nooa_atom.gym")
    harness, expected = _direct(name, tmp_path)
    assert is_harness(type(harness)) and check_harness(type(harness)) == []
    result = await harness.solve("do the task")
    answer = result if isinstance(result, str) else getattr(result, CASES[name].result_field)
    assert answer == expected
    await harness.close()
    await harness.close()  # the host calls it once; a second call must be safe


@pytest.mark.parametrize("name", sorted(CASES))
async def test_it_can_be_closed_when_its_turn_never_ran(tmp_path, name):
    if name == "atom":
        pytest.importorskip("nooa_atom.gym")
    harness, _ = _direct(name, tmp_path)
    await harness.close()
    await harness.close()
    # Nothing is left behind in the workspace by a harness that was only built.
    assert not [path for path in tmp_path.iterdir() if path.name != "home"]


async def test_a_trivial_task_through_the_worker(tmp_path, case, model):
    model.extend(case.finish())
    episode = await _run(tmp_path, case)
    assert episode.stop_reason == "completed", episode.error
    assert model == [] and len(episode.model_calls) == 1
    assert episode.runtime["payload_version"] == "1"
    assert "task_information" not in episode.runtime
    assert "task_skill_bindings" not in episode.runtime
    assert _events(episode), "a harness says what it did with its set-up"


# --- the task's tools -----------------------------------------------------------------------------


async def test_the_tasks_tools_are_usable_by_the_agent_and_reported(
    tmp_path, case, model, task_tools
):
    model.extend(case.use_tool())
    episode = await _run(tmp_path, case, **_TOOLS_PAYLOAD)
    assert episode.stop_reason == "completed", episode.error
    assert task_tools == ["a"] and model == []
    used = [event for event in _events(episode) if event[0] == "tool"]
    assert used and {event[2] for event in used} <= {"bound", "given"}


# --- the task's skills ----------------------------------------------------------------------------


async def test_a_tasks_skills_are_bound_and_recorded_and_a_name_clash_keeps_tool_and_skill(
    tmp_path, case, model, task_tools
):
    """A skill called like the task's tools moves aside; the tools keep their name."""
    skills = _skills_folder(tmp_path / "skills", "guide", "task-tools")
    payload = {"task_context": {"skills_dir": str(skills)}, **_TOOLS_PAYLOAD}
    if not case.binds_skills:
        # A plain agent has no way to bind skills: the task is refused, never run without them.
        with pytest.raises(ValueError, match="the task brings skills"):
            await _run(tmp_path, case, **payload)
        assert not (tmp_path / "result.json").exists()
        return
    model.extend(case.use_tool(skill="skill_task_tools"))
    episode = await _run(tmp_path, case, **payload)
    assert episode.stop_reason == "completed", episode.error
    assert task_tools == ["a"] and model == []
    assert "skills_dir" in episode.runtime["task_information"].split(",")
    assert json.loads(episode.runtime["task_skill_bindings"]) == [
        {"source_folder": str(skills / "guide"), "declared_name": "guide", "binding": "guide"},
        {
            "source_folder": str(skills / "task-tools"),
            "declared_name": "task-tools",
            "binding": "skill_task_tools",
        },
    ]
    bound = [event[1] for event in _events(episode) if event[0] == "skill" and event[2] == "bound"]
    assert bound == ["guide", "skill_task_tools"]


# --- nothing is dropped in silence ----------------------------------------------------------------


class Dropping:
    """A deliberately bad harness: it takes the set-up and uses none of it."""

    harness_protocol = 1

    def __init__(self, llm: Any, setup: TaskSetup) -> None:
        self.setup = setup

    async def solve(self, task: str, attachments: list[Any] | None = None) -> str:
        return "finished without what the task brought"

    async def close(self) -> None:
        pass


class Accounting(Dropping):
    """The same harness, doing its duty: it reports what it did with each part."""

    def __init__(self, llm: Any, setup: TaskSetup) -> None:
        super().__init__(llm, setup)
        if setup.tools:
            setup.report_used("tool", "task_tools", detail="for the test")
        for name in setup.mcp_servers:
            setup.report_used("mcp_server", name, "given", detail="for the test")
        if setup.skills_dir is not None:
            setup.report_skill_bindings(
                [
                    {
                        "source_folder": f"{setup.skills_dir}/guide",
                        "declared_name": "guide",
                        "binding": "guide",
                    }
                ]
            )


@pytest.mark.parametrize(
    ("part", "named"),
    [
        ("tools", "the task's tools (1 tool(s): lookup) were not bound"),
        ("mcp_servers", "the required MCP server 'docs' was not connected"),
        ("skills", "were not bound"),
    ],
)
async def test_a_harness_that_does_not_use_what_the_task_brought_fails_the_rollout(
    tmp_path, monkeypatch, task_tools, part, named
):
    skills = _skills_folder(tmp_path / "skills", "guide")
    payload = {
        "tools": _TOOLS_PAYLOAD,
        "mcp_servers": {"mcp_servers": {"docs": {"url": "http://docs.invalid/mcp"}}},
        "skills": {"task_context": {"skills_dir": str(skills)}},
    }[part]
    monkeypatch.setattr(gym_worker, "_import", lambda name: Dropping)
    episode = await _run(tmp_path, "probe:Dropping", **payload)
    assert episode.stop_reason == "error" and episode.return_value is None
    assert "did not use what the task brought" in episode.error and named in episode.error
    # The result on disk says the same: Gym never grades this rollout.
    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["stop_reason"] == "error"
    # The same task with a harness that accounts for each part is a finished rollout.
    monkeypatch.setattr(gym_worker, "_import", lambda name: Accounting)
    episode = await _run(tmp_path, "probe:Accounting", **payload)
    assert episode.stop_reason == "completed", episode.error


# --- session records ------------------------------------------------------------------------------


async def test_session_records_are_written_when_a_sessions_dir_is_set(tmp_path, case, model):
    sessions = tmp_path / "sessions"
    model.extend(case.finish())
    episode = await _run(tmp_path, case, agent_kwargs={"sessions_dir": str(sessions)})
    assert episode.stop_reason == "completed", episode.error
    events = _events(episode)
    if case.keeps_sessions:
        assert ("task", "sessions_dir", "given") in events
        assert [path for path in sessions.rglob("*") if path.is_file()], "no session record"
    else:
        # The agent keeps no session records, and the set-up report says so.
        assert ("task", "sessions_dir", "skipped") in events
        assert not sessions.exists()
