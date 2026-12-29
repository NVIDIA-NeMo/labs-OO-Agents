# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""nooa_bench.gym: the thin NeMo Gym harness pieces, without Gym."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import signal
import socket
import sys
from uuid import uuid4

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from nooa_bench.gym import (
    GymEpisode,
    ModelCallRecord,
    OutputTokenLimitExceeded,
    PolicyCallBudgetExceeded,
    ShellAgent,
    TaskTool,
    ToolCallRecord,
    ToolLoopStrategy,
    _classify,
    _RecordingClient,
    _terminal,
    bind_gym_tools,
    bind_mcp_servers,
    connect_mcp_servers,
    gym_tools_skill,
    resource_tools,
    run_gym_episode,
)
from nooa_bench.harness import TaskSetup

from nooa import Agent, strategy
from nooa.errors import (
    IterationLimitExceeded,
    LoopDetectedError,
    OutputTokensExhausted,
    ResultValidationLimitExceeded,
    RetryLimitExceeded,
    TextOnlyLimitExceeded,
)
from nooa.llm import (
    CacheBoundary,
    Capabilities,
    Input,
    Instructions,
    LLMRequest,
    MediaSupport,
    ToolCall,
)
from nooa.llm.testing import fake_llm
from nooa.llm_types import LLMResponse
from nooa.media import Image
from nooa.runtime.request_view import request_messages

TRAIN = {"prompt_token_ids": [1, 2], "generation_token_ids": [3], "generation_log_probs": [-0.5]}


class FakeShell(ShellAgent):
    """A ShellAgent whose shell tool is a test double.

    For tests that are about the episode, the records or the tool loop and not about the
    shell: ``run_command`` answers for the shell, and no process is started.
    """

    def __init__(self, llm, run_command, **kwargs):
        super().__init__(llm, **kwargs)
        self._run_command = run_command

    async def shell(self, command: str) -> str:
        """Run a shell command in the task workspace and return its combined output."""
        return await self._run_command(command)


# --- ToolLoopStrategy -------------------------------------------------------------------------


class Counter(Agent):
    def __init__(self, llm=None, **kwargs):
        super().__init__(llm=llm, **kwargs)
        self.calls: list[str] = []

    async def shell(self, command: str) -> str:
        """Run a command."""
        self.calls.append(command)
        if command == "boom":
            raise RuntimeError("exit 7")
        return f"ran {command}"

    @strategy(ToolLoopStrategy(("shell",), max_iterations=3))
    async def solve(self, task: str) -> str:
        """Do the task."""
        ...


def _tool_turn(name: str, **arguments) -> LLMResponse:
    return LLMResponse(
        content="",
        tool_calls=[ToolCall(id=f"call_{uuid4().hex}", name=name, arguments=json.dumps(arguments))],
        finish_reason="tool_calls",
    )


async def test_tool_loop_executes_tools_then_returns_text():
    llm = fake_llm(
        _tool_turn("shell", command="ls"),
        _tool_turn("shell", command="boom"),
        LLMResponse(content="done"),
    )
    agent = Counter(llm=llm)
    assert await agent.solve("task") == "done"
    assert agent.calls == ["ls", "boom"]
    tool_events = list(agent.events.query(type="ToolCallEvent"))
    assert [e.result.content for e in tool_events] == ["ran ls", "exit 7"]
    assert [str(e.result.result_status) for e in tool_events] == ["complete", "error"]


async def test_tool_loop_tells_the_model_its_task():
    # Without this the model is asked nothing: it sees the tools and no instruction.
    long_task = "Create /workspace/hello.txt. " + "Keep every line of this instruction. " * 400
    agent = Counter(llm=fake_llm("done"))
    assert await agent.solve(long_task) == "done"
    [task] = list(agent.events.query(type="Task"))
    assert "Do the task." in task.prompt  # the method's own instructions
    assert long_task in task.prompt  # the argument, whole


async def test_tool_loop_stops_at_iteration_limit():
    llm = fake_llm(*[_tool_turn("shell", command="ls")] * 4)
    with pytest.raises(IterationLimitExceeded):
        await Counter(llm=llm).solve("task")


async def test_unknown_tool_is_reported_to_the_model_not_raised():
    llm = fake_llm(_tool_turn("rm_rf"), LLMResponse(content="ok"))
    agent = Counter(llm=llm)
    assert await agent.solve("task") == "ok"
    event = agent.events.query(type="ToolCallEvent")[0]
    assert "unknown tool" in event.result.content


# --- stop reasons -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (PolicyCallBudgetExceeded("x"), "policy_budget_exceeded"),
        (OutputTokenLimitExceeded("x"), "max_output_tokens_exceeded"),
        (IterationLimitExceeded("x"), "max_iterations_exceeded"),
        (LoopDetectedError("x"), "loop_detected"),
        (RetryLimitExceeded("x"), "retry_limit_exceeded"),
        (OutputTokensExhausted("x"), "max_output_tokens_exceeded"),
        (TextOnlyLimitExceeded("x"), "text_only_limit_exceeded"),
        (ResultValidationLimitExceeded("x"), "result_validation_limit_exceeded"),
        (ValueError("x"), "error"),
    ],
)
def test_classify_direct(error, reason):
    assert _classify(error)[0] == reason


def test_classify_walks_cause_chain():
    try:
        try:
            raise IterationLimitExceeded("inner")
        except IterationLimitExceeded as inner:
            raise RuntimeError("turn failed") from inner
    except RuntimeError as outer:
        assert _classify(outer) == ("max_iterations_exceeded", "inner")


# --- episode projection -----------------------------------------------------------------------


def _record(request_input, output, status=200, *, invocation="inv", response_id="resp"):
    return ModelCallRecord(
        invocation_id=invocation,
        request={"input": request_input},
        response={"id": response_id, "output": output} if status == 200 else {"error": {}},
        status_code=status,
    )


def test_terminal_is_the_root_agents_last_completed_call_not_a_childs():
    root_final = [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "root"}],
        }
    ]
    child_final = [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "kid"}],
        }
    ]
    records = [
        _record(
            [{"role": "user", "content": "task"}], [], invocation="root-call", response_id="r1"
        ),
        _record(
            [{"role": "user", "content": "sub"}], [], invocation="child-call", response_id="c1"
        ),
        _record(
            [{"role": "user", "content": "task"}],
            root_final,
            invocation="root-call",
            response_id="r2",
        ),
        _record(
            [{"role": "user", "content": "sub"}],
            child_final,
            invocation="child-call",
            response_id="c2",
        ),
    ]
    output, conversation, terminal = _terminal(records)
    assert terminal == "r2"
    assert output == root_final and conversation[-1] == root_final[0]


def test_terminal_falls_back_to_the_last_completed_call_when_the_root_never_finished():
    records = [
        _record([{"role": "user", "content": "task"}], [], 500, invocation="root-call"),
        _record(
            [{"role": "user", "content": "sub"}],
            [{"type": "message"}],
            invocation="child-call",
            response_id="c1",
        ),
    ]
    assert _terminal(records)[2] == "c1"


def test_terminal_follows_a_root_that_takes_more_than_one_turn():
    """Each agent call has its own invocation id, so a root that is called again runs under a new
    one. With only the first id, the first turn's last call would be read as the rollout's answer."""
    final = [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}]
    waiting = [{"type": "message", "content": [{"type": "output_text", "text": "waiting"}]}]
    records = [
        _record(
            [{"role": "user", "content": "task"}], waiting, invocation="turn-1", response_id="r1"
        ),
        _record(
            [{"role": "user", "content": "sub"}], waiting, invocation="child", response_id="c1"
        ),
        _record(
            [{"role": "user", "content": "go on"}], final, invocation="turn-2", response_id="r2"
        ),
    ]
    assert _terminal(records)[2] == "r1"  # what the first id alone gives
    output, conversation, terminal = _terminal(records, frozenset({"turn-1", "turn-2"}))
    assert terminal == "r2" and output == final
    # The conversation is the root's own, across its turns, and never the child's.
    texts = [item.get("content") for item in conversation if item.get("role") == "user"]
    assert "go on" in texts and "sub" not in texts


async def test_an_agent_called_twice_ends_at_its_second_turn():
    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))

    async def two_turns(agent):
        await agent.solve("say hi")
        return await agent.solve("say hi again")

    try:
        episode = await run_gym_episode(
            lambda llm, tools: FakeShell(
                llm=llm, run_command=lambda c: asyncio.sleep(0, result="ok")
            ),
            two_turns,
            model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
        )
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason == "completed", episode.error
    assert len({call.invocation_id for call in episode.model_calls}) == 2  # one id per turn
    assert episode.terminal_response_id == episode.model_calls[-1].response["id"]


def test_episode_items_keep_typed_items_and_full_conversation():
    history = [
        {"role": "user", "content": "task"},
        {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{}", **TRAIN},
        {"type": "function_call_output", "call_id": "c1", "output": "ran"},
        {"role": "user", "content": "<context/>"},
    ]
    final = [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "done"}],
            **TRAIN,
        }
    ]
    output, conversation, terminal = _terminal(
        [_record([{"role": "user", "content": "task"}], [], 500), _record(history, final)]
    )
    assert [i.get("type") for i in output] == ["function_call", "function_call_output", "message"]
    assert conversation == [*history, *final]
    assert output[0]["generation_token_ids"] == [3]
    assert terminal == "resp"


def test_episode_items_without_a_finished_response():
    assert _terminal([_record([{"role": "user", "content": "t"}], [], 400)]) == ([], [], None)


def test_episode_json_round_trip():
    episode = GymEpisode(
        output_items=[{"type": "message"}],
        conversation=[],
        model_calls=[_record([], [])],
        tool_calls=[
            ToolCallRecord("inv", "c1", "shell", {"command": "ls"}, "ran", 1.0, 2.0, "completed")
        ],
        return_value={"value": 1},
        stop_reason="completed",
        resource_cookies={"sid": "1"},
    )
    restored = GymEpisode.from_json(episode.to_json())
    assert restored == episode


# --- resource tools ---------------------------------------------------------------------------


def test_resource_tools_build_schema_and_validate(monkeypatch):
    seen = {}

    async def fake_post(self, url, json=None, headers=None):
        seen["url"], seen["json"], seen["headers"] = url, json, headers
        request = httpx.Request("POST", url)
        return httpx.Response(
            200, json={"ok": True}, request=request, headers={"set-cookie": "rs=abc"}
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    cookies: dict[str, str] = {}
    [tool] = resource_tools(
        [
            {
                "type": "function",
                "name": "increment",
                "description": "Add to the counter.",
                "parameters": {
                    "type": "object",
                    "properties": {"by": {"type": "integer"}},
                    "required": ["by"],
                },
            }
        ],
        base_url="http://resources/ng-rollout/r/",
        headers={"x-grant": "1"},
        cookies=cookies,
    )
    schema = tool.llm_tool().parameters_model.model_json_schema()
    assert schema["properties"]["by"]["type"] == "integer"
    assert asyncio.run(tool.callable(by="three")) == {
        "error": "Invalid arguments for increment: 'three' is not of type 'integer'"
    }
    assert asyncio.run(tool.callable(by=3)) == {"ok": True}
    assert seen["url"] == "http://resources/ng-rollout/r/increment" and seen["json"] == {"by": 3}
    assert seen["headers"] == {"x-grant": "1"}


def _two_tools(calls: list[tuple[str, dict]]):
    from pydantic import BaseModel, Field

    class ReadArgs(BaseModel):
        path: str = Field(description="File to read")
        limit: int = Field(default=10, description="Max lines")

    async def read_file(**arguments):
        calls.append(("read_file", arguments))
        return "contents"

    def ping(**arguments):
        calls.append(("ping", arguments))
        return "pong"

    return [
        TaskTool(
            name="read_file",
            description="Read a file from the task.",
            callable=read_file,
            parameters_model=ReadArgs,
        ),
        TaskTool(name="ping", description="Check the environment.", callable=ping),
    ]


async def test_gym_tools_skill_documents_and_calls_each_tool():
    from nooa.agentdoc import doc

    calls: list[tuple[str, dict]] = []
    skill = gym_tools_skill(_two_tools(calls))
    text = doc(skill)
    assert "async def read_file(self, *, path: str, limit: int = 10)" in text
    assert "Read a file from the task." in text and "path: File to read" in text
    assert "def ping(self)" in text
    assert await skill.read_file(path="a.txt") == "contents" and await skill.ping() == "pong"
    assert calls == [("read_file", {"path": "a.txt"}), ("ping", {})]


async def test_bind_gym_tools_attaches_a_skill_and_extends_function_tools():
    from nooa.agentdoc import doc

    agent = FakeShell(llm=fake_llm(), run_command=lambda c: asyncio.sleep(0, result="x"))
    tools = _two_tools([])
    bind_gym_tools(agent, tools)
    assert "task_tools: TaskTools" in doc(agent)  # a CodeAct cell discovers it through doc(self)
    assert agent.task_tools._agent is agent
    assert [t.name for t in agent.extra_tools] == [
        "read_file",
        "ping",
    ]  # the tool-call loop sees them too


def test_bind_gym_tools_refuses_to_shadow_an_agent_attribute():
    agent = FakeShell(llm=fake_llm(), run_command=lambda c: asyncio.sleep(0, result="x"))
    agent.task_tools = "mine"
    with pytest.raises(ValueError, match="already defines"):
        bind_gym_tools(agent, _two_tools([]))


def test_bind_gym_tools_with_no_tools_changes_nothing():
    agent = FakeShell(llm=fake_llm(), run_command=lambda c: asyncio.sleep(0, result="x"))
    bind_gym_tools(agent, [])
    assert not hasattr(agent, "task_tools") and agent.extra_tools == []


async def test_run_gym_episode_hands_the_tools_to_the_harness_factory():
    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))
    bound: list = []

    def factory(llm, tools):
        agent = FakeShell(llm=llm, run_command=lambda c: asyncio.sleep(0, result="hi\n[exit 0]"))
        bound.append((agent, [t.name for t in tools]))
        return agent

    try:
        episode = await run_gym_episode(
            factory,
            lambda agent: agent.solve("say hi"),
            model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            tools=_two_tools([]),
        )
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason == "completed"
    assert bound and bound[0][1] == ["read_file", "ping"] and isinstance(bound[0][0], ShellAgent)
    assert episode.terminal_response_id == "resp_2"


def test_resource_tools_reject_non_function_tools():
    with pytest.raises(ValueError):
        resource_tools([{"type": "web_search"}], base_url="http://r")


# --- run_gym_episode against a Gym-shaped Responses server ------------------------------------


def _responses_app(log: list[dict]) -> FastAPI:
    app = FastAPI()
    state = {"n": 0}

    @app.post("/ng-rollout/{rollout_id}/v1/responses")
    async def responses(rollout_id: str, request: Request):
        body = await request.json()
        log.append({"headers": dict(request.headers), "body": body})
        state["n"] += 1
        if state["n"] == 1:
            output = [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "shell",
                    "status": "completed",
                    "arguments": json.dumps({"command": "echo hi"}),
                    **TRAIN,
                }
            ]
        else:
            output = [
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "DONE", "annotations": []}],
                    **TRAIN,
                }
            ]
        payload = {
            "id": f"resp_{state['n']}",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "error": None,
            "incomplete_details": None,
            "model": "gym-policy",
            "output": output,
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
        response = JSONResponse(payload)
        response.set_cookie("gym_model_session", "s1")
        return response

    return app


async def _serve(app: FastAPI):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.01)
    return server, task, sock.getsockname()[1]


async def test_run_gym_episode_records_wire_and_tools():
    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))
    commands: list[str] = []

    async def run_command(command: str) -> str:
        commands.append(command)
        return "hi\n[exit 0]"

    try:
        episode = await run_gym_episode(
            lambda llm, tools: FakeShell(llm=llm, run_command=run_command),
            lambda agent: agent.solve("say hi"),
            model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            max_policy_calls=5,
        )
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason == "completed" and episode.return_value == "DONE"
    assert commands == ["echo hi"]
    assert [r.status_code for r in episode.model_calls] == [200, 200]
    assert [i["type"] for i in episode.output_items] == [
        "function_call",
        "function_call_output",
        "message",
    ]
    assert episode.output_items[0]["generation_token_ids"] == [
        3
    ]  # replayed verbatim with training fields
    assert [t.name for t in episode.tool_calls] == ["shell"]
    assert "x-session-id" in log[0]["headers"]
    assert "gym_model_session=s1" in log[1]["headers"].get("cookie", "")
    # Gym's request model forbids extra keys; the OpenAI explicit cache option must never go out.
    assert all("prompt_cache_options" not in entry["body"] for entry in log)
    # ... and chat-backed Gym model servers cannot downconvert `truncation`.
    assert all(entry["body"].get("truncation") is None for entry in log)


async def test_declared_sampling_settings_are_sent_on_every_policy_call():
    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))
    sampling = {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_output_tokens": 2048,
        "reasoning": {"effort": "high"},
    }
    try:
        episode = await run_gym_episode(
            lambda llm, tools: FakeShell(
                llm=llm, run_command=lambda c: asyncio.sleep(0, result="ok")
            ),
            lambda agent: agent.solve("task"),
            model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            sampling=sampling,
        )
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason == "completed", episode.error
    assert len(log) >= 2
    for request in log:
        assert {key: request["body"].get(key) for key in sampling} == sampling


async def test_no_sampling_field_is_sent_unless_declared_and_unknown_ones_are_refused():
    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))

    def run(sampling):
        return run_gym_episode(
            lambda llm, tools: FakeShell(
                llm=llm, run_command=lambda c: asyncio.sleep(0, result="ok")
            ),
            lambda agent: agent.solve("task"),
            model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            sampling=sampling,
        )

    try:
        await run(None)
        with pytest.raises(ValueError, match="unknown sampling fields"):
            await run({"temperature": 1.0, "seed": 7})
    finally:
        server.should_exit = True
        await task
    assert log and not {"temperature", "top_p", "max_output_tokens", "reasoning"} & set(
        log[0]["body"]
    )


def test_recording_client_keeps_openai_explicit_cache_off():
    def body(**options):
        client = _RecordingClient(
            "gym-policy",
            base_url="http://127.0.0.1:1/v1",
            max_policy_calls=None,
            records=[],
            **options,
        )
        request = LLMRequest(
            turns=[Instructions(text="stable"), CacheBoundary(), Input(parts=["task"])]
        )
        return json.dumps(client._adapter._body(request))

    # No breakpoint is marked and the option is not sent: the request has the old shape
    # (its only prompt-cache field is the key).
    default = body()
    assert "prompt_cache_options" not in default and "prompt_cache_breakpoint" not in default
    assert '"prompt_cache_key": "nooa-' in default
    # Still an opt-in for providers that support it.
    explicit = body(prompt_cache_options={"mode": "explicit"})
    assert '"prompt_cache_breakpoint": {"mode": "explicit"}' in explicit
    assert '"prompt_cache_options": {"mode": "explicit"}' in explicit


@pytest.mark.parametrize("status", [302, 307])
async def test_recording_client_does_not_follow_a_redirect(status):
    """Gym's payload headers never follow a redirect, for example to plain http (#853)."""
    seen: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("x-api-key")))
        return httpx.Response(status, headers={"location": "http://other.test/v1/responses"})

    client = _RecordingClient(
        "gym-policy",
        base_url="https://model.test/v1",
        max_policy_calls=None,
        records=[],
        headers={"X-API-Key": "secret"},
        max_retries=0,
    )
    client._http._transport = httpx.MockTransport(handler)
    client._http._mounts = {}  # no proxy from the environment
    with pytest.raises(Exception, match=f"HTTP {status}"):
        await client.acall(LLMRequest(turns=[Input(parts=["hi"])]))
    assert seen == [("https://model.test/v1/responses", "secret")]


async def test_run_gym_episode_policy_budget_is_a_gradable_stop():
    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))
    try:
        episode = await run_gym_episode(
            lambda llm, tools: FakeShell(
                llm=llm, run_command=lambda c: asyncio.sleep(0, result="ok")
            ),
            lambda agent: agent.solve("say hi"),
            model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            max_policy_calls=1,
        )
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason == "policy_budget_exceeded"
    assert len(log) == 1


def _ask(text: str) -> LLMRequest:
    return LLMRequest(turns=[Input(parts=[text])])


async def test_compaction_calls_do_not_spend_the_policy_call_budget(monkeypatch):
    """A summary call is recorded with purpose "compaction" and is not a policy turn: it is sent
    even at the limit, and a policy call after it still has its budget."""
    from nooa_bench import gym as gym_module

    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))
    try:
        records: list = []
        client = _RecordingClient(
            "gym-policy",
            base_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            max_policy_calls=1,
            records=records,
        )
        monkeypatch.setattr(gym_module, "summary_fork_active", lambda: True)
        await client.acall(_ask("summarise"))
        await client.acall(_ask("summarise again"))
        monkeypatch.setattr(gym_module, "summary_fork_active", lambda: False)
        await client.acall(_ask("the one policy call"))
        with pytest.raises(PolicyCallBudgetExceeded):
            await client.acall(_ask("over the limit"))
    finally:
        server.should_exit = True
        await task
    assert [record.purpose for record in records] == ["compaction", "compaction", "policy"]
    assert len(log) == 3


async def test_recording_client_budget_counts_calls_in_flight():
    """Concurrent root and child calls at the limit: one goes out, the other is refused."""
    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))
    try:
        records: list = []
        client = _RecordingClient(
            "gym-policy",
            base_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            max_policy_calls=1,
            records=records,
        )
        outcomes = await asyncio.gather(
            client.acall(_ask("root")),
            client.acall(_ask("child")),
            return_exceptions=True,
        )
        refused = [o for o in outcomes if isinstance(o, PolicyCallBudgetExceeded)]
        assert len(refused) == 1 and not any(
            isinstance(o, BaseException) and o not in refused for o in outcomes
        )
        assert len(log) == 1 and len(records) == 1 and records[0].status_code == 200
        assert not client._slots and not client._slot_of
        with pytest.raises(PolicyCallBudgetExceeded):
            await client.acall(_ask("again"))
    finally:
        server.should_exit = True
        await task


def _scripted_app(log: list[dict], replies: list[tuple[int, dict]]) -> FastAPI:
    """Answer each request with the next (status, body) of ``replies``."""
    app = FastAPI()

    @app.post("/ng-rollout/{rollout_id}/v1/responses")
    async def responses(rollout_id: str, request: Request):
        log.append({"headers": dict(request.headers), "body": await request.json()})
        status, body = replies.pop(0)
        return JSONResponse(body, status_code=status)

    return app


def _shell_call_response(**fields) -> dict:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "model": "gym-policy",
        "output": [
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "shell",
                "status": "completed",
                "arguments": json.dumps({"command": "echo hi"}),
            }
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        **fields,
    }


async def test_a_tool_call_cut_off_at_the_output_limit_is_not_executed():
    log: list[dict] = []
    cut_off = _shell_call_response(
        status="incomplete", incomplete_details={"reason": "max_output_tokens"}
    )
    server, task, port = await _serve(_scripted_app(log, [(200, cut_off)]))
    commands: list[str] = []

    async def run_command(command: str) -> str:
        commands.append(command)
        return "hi"

    try:
        episode = await run_gym_episode(
            lambda llm, tools: FakeShell(llm=llm, run_command=run_command),
            lambda agent: agent.solve("say hi"),
            model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            max_policy_calls=5,
        )
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason == "max_output_tokens_exceeded", episode.error
    assert commands == [] and episode.tool_calls == [] and len(log) == 1


async def test_a_failed_attempt_is_retried_recorded_and_not_counted():
    """The LLM class retries a server error; each attempt is recorded, only the answer counts."""
    log: list[dict] = []
    error = {"error": {"message": "overloaded", "type": "server_error"}}
    replies = [(500, error), (200, _shell_call_response())]
    server, task, port = await _serve(_scripted_app(log, replies))
    records: list = []
    client = _RecordingClient(
        "gym-policy",
        base_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
        max_policy_calls=1,
        records=records,
    )
    try:
        response = await client.acall(_ask("go"))
        with pytest.raises(PolicyCallBudgetExceeded):
            await client.acall(_ask("again"))
    finally:
        await client.aclose()
        server.should_exit = True
        await task
    assert any(isinstance(part, ToolCall) for part in response.output.parts)
    assert [r.status_code for r in records] == [500, 200] and len(log) == 2
    assert all(entry["headers"]["x-session-id"] == "root" for entry in log)


_CACHE_KEY = re.compile(r"nooa-[0-9a-f]{32}")


async def test_every_request_of_a_rollout_carries_the_clients_one_cache_key():
    """Body key and x-session-affinity header: one value for every request of the rollout."""
    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))
    try:
        episode = await run_gym_episode(
            lambda llm, tools: FakeShell(
                llm=llm, run_command=lambda c: asyncio.sleep(0, result="ok")
            ),
            lambda agent: agent.solve("task"),
            model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
        )
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason == "completed", episode.error
    assert len(log) == 2
    [key] = {entry["body"]["prompt_cache_key"] for entry in log}
    assert _CACHE_KEY.fullmatch(key)
    assert all(entry["headers"]["x-session-affinity"] == key for entry in log)


async def test_root_and_child_calls_share_the_key_each_client_has_its_own_and_gyms_header_wins():
    from nooa_bench import gym as gym_module

    log: list[dict] = []
    replies = [(200, _shell_call_response()) for _ in range(4)]
    server, task, port = await _serve(_scripted_app(log, replies))
    shared, other, routed = (
        _RecordingClient(
            "gym-policy",
            base_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            max_policy_calls=None,
            records=[],
            headers=headers,
        )
        for headers in ({}, {}, {"X-Session-Affinity": "gym-route"})
    )
    try:
        await shared.acall(_ask("root"))
        # A child session's call: same client, its own invocation.
        context = gym_module._current_invocation.set("child-call")
        try:
            await shared.acall(_ask("child"))
        finally:
            gym_module._current_invocation.reset(context)
        await other.acall(_ask("another rollout"))
        await routed.acall(_ask("routed by Gym"))
    finally:
        for client in (shared, other, routed):
            await client.aclose()
        server.should_exit = True
        await task
    root, child, second, gym_routed = log
    assert [root["headers"]["x-session-id"], child["headers"]["x-session-id"]] == [
        "root",
        "child-call",
    ]
    key = root["body"]["prompt_cache_key"]
    assert _CACHE_KEY.fullmatch(key)
    for entry in (root, child):
        assert entry["body"]["prompt_cache_key"] == entry["headers"]["x-session-affinity"] == key
    other_key = second["body"]["prompt_cache_key"]
    assert _CACHE_KEY.fullmatch(other_key) and other_key != key
    assert second["headers"]["x-session-affinity"] == other_key
    assert _CACHE_KEY.fullmatch(gym_routed["body"]["prompt_cache_key"])
    assert gym_routed["headers"]["x-session-affinity"] == "gym-route"


def test_the_policy_model_declares_its_window_and_media():
    def client(**options):
        return _RecordingClient(
            "gym-policy",
            base_url="http://127.0.0.1:1/v1",
            max_policy_calls=None,
            records=[],
            **options,
        )

    capabilities = client(context_window=32_000, media_inputs=("image",)).capabilities
    assert capabilities.context_window == 32_000 and capabilities.tools
    assert set(capabilities.media_input) == {"image/*"}
    text_only = client().capabilities
    assert text_only.context_window is None and not text_only.media_input
    # The Responses API takes no audio or video: refused, not silently dropped.
    with pytest.raises(ValueError, match="media_inputs"):
        client(media_inputs=("audio",))
    with pytest.raises(ValueError, match="unknown reasoning fields"):
        client(sampling={"reasoning": {"effort": "high", "budget": 3}})


def _reasoning_app(log: list[dict]) -> FastAPI:
    """First turn: a reasoning item plus a shell call; second turn: the final message."""
    app = FastAPI()
    state = {"n": 0}

    @app.post("/ng-rollout/{rollout_id}/v1/responses")
    async def responses(rollout_id: str, request: Request):
        log.append({"body": await request.json()})
        state["n"] += 1
        if state["n"] == 1:
            output = [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "status": "completed",
                    "summary": [
                        {"type": "summary_text", "text": "Let me start by running the command."}
                    ],
                },
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "shell",
                    "status": "completed",
                    "arguments": json.dumps({"command": "echo hi"}),
                },
            ]
        else:
            output = [
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "DONE", "annotations": []}],
                }
            ]
        return JSONResponse(
            {
                "id": f"resp_{state['n']}",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "error": None,
                "incomplete_details": None,
                "model": "gym-policy",
                "output": output,
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            }
        )

    return app


async def _second_request_types(replay_reasoning: bool) -> tuple[list[str], GymEpisode]:
    log: list[dict] = []
    server, task, port = await _serve(_reasoning_app(log))

    async def run_command(command: str) -> str:
        return "hi\n[exit 0]"

    try:
        episode = await run_gym_episode(
            lambda llm, tools: FakeShell(llm=llm, run_command=run_command),
            lambda agent: agent.solve("say hi"),
            model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            max_policy_calls=5,
            replay_reasoning=replay_reasoning,
        )
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason == "completed", episode.error
    return [item.get("type") or item.get("role") for item in log[1]["body"]["input"]], episode


async def test_prior_reasoning_is_not_replayed_by_default():
    # The Gym route looks like OpenAI, so the openai-responses adapter would otherwise replay the reasoning
    # summary every turn; the thick nooa_agent never does, and chat-backed Gym servers would
    # render it back to the policy as <think> text.
    types, episode = await _second_request_types(replay_reasoning=False)
    assert "reasoning" not in types, types
    assert "function_call" in types and "function_call_output" in types
    # The capture still has the reasoning the policy produced.
    assert any(item["type"] == "reasoning" for item in episode.model_calls[0].response["output"])


async def test_prior_reasoning_is_replayed_when_asked():
    types, _ = await _second_request_types(replay_reasoning=True)
    assert "reasoning" in types, types


def _final_message_app(log: list[dict]) -> FastAPI:
    """Every turn: record the request and answer with a final text message."""
    app = FastAPI()

    @app.post("/ng-rollout/{rollout_id}/v1/responses")
    async def responses(rollout_id: str, request: Request):
        log.append({"body": await request.json()})
        return JSONResponse(
            {
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "error": None,
                "incomplete_details": None,
                "model": "gym-policy",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Red", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            }
        )

    return app


class _ImageAgent:
    """Sends one user turn carrying a captured image, the shape Atom's show() produces."""

    def __init__(self, llm):
        self.llm = llm

    async def solve(self, task: str):
        image = Image(data_url="data:image/png;base64,iVBORw0KGgo=", media_type="image/png")
        return await self.llm.acall(LLMRequest(turns=[Input(parts=[task, image])]))


async def _image_request_content(media_inputs: tuple[str, ...]) -> list[dict]:
    log: list[dict] = []
    server, task, port = await _serve(_final_message_app(log))
    try:
        episode = await run_gym_episode(
            lambda llm, tools: _ImageAgent(llm),
            lambda agent: agent.solve("What colour is this?"),
            model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            max_policy_calls=2,
            media_inputs=media_inputs,
        )
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason == "completed", episode.error
    (user_turn,) = [item for item in log[0]["body"]["input"] if item.get("role") == "user"]
    return user_turn["content"]


async def test_images_reach_the_policy_with_detail_when_enabled():
    # Gym's Responses schema requires `detail` on input_image; NOOA sets it only when the image
    # carried one, so the harness fills in the Responses default.
    content = await _image_request_content(media_inputs=("image",))
    images = [block for block in content if block["type"] == "input_image"]
    assert images == [
        {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo=", "detail": "auto"}
    ]


async def test_images_are_replaced_by_a_note_when_media_is_off():
    content = await _image_request_content(media_inputs=())
    assert all(block["type"] == "input_text" for block in content), content
    assert len(content) == 2 and "image" in content[1]["text"].lower(), content


# --- stopping at the time budget --------------------------------------------------------------


def _stalling_app(log: list[dict], release: asyncio.Event) -> FastAPI:
    """First turn: a shell call; the second request stalls until ``release`` is set."""
    app = FastAPI()

    @app.post("/ng-rollout/{rollout_id}/v1/responses")
    async def responses(rollout_id: str, request: Request):
        log.append({"body": await request.json()})
        if len(log) > 1:
            await asyncio.wait_for(release.wait(), 30)
        return JSONResponse(
            {
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "error": None,
                "incomplete_details": None,
                "model": "gym-policy",
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "shell",
                        "status": "completed",
                        "arguments": json.dumps({"command": "echo hi"}),
                    }
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            }
        )

    return app


async def _wait_for(predicate, timeout: float = 10) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.02)


async def test_an_interrupted_episode_keeps_its_records_when_asked():
    log: list[dict] = []
    render: list = []
    release = asyncio.Event()
    server, task, port = await _serve(_stalling_app(log, release))
    try:
        run = asyncio.create_task(
            run_gym_episode(
                lambda llm, tools: FakeShell(
                    llm=llm, run_command=lambda c: asyncio.sleep(0, result="hi\n[exit 0]")
                ),
                lambda agent: agent.solve("say hi"),
                model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
                interrupt=lambda: "timeout_exceeded",
                snapshot=render.append,
            )
        )
        await _wait_for(lambda: len(log) == 2)
        # What a deadline checkpoint would write right now, before anything is cancelled.
        checkpoint = render[0]("timeout_exceeded")
        run.cancel()
        episode = await run
    finally:
        release.set()
        server.should_exit = True
        await task
    assert episode.stop_reason == "timeout_exceeded" and episode.return_value is None
    # The snapshot taken before the cancellation equals the finished episode.
    assert checkpoint.stop_reason == "timeout_exceeded"
    assert checkpoint.to_json() == episode.to_json()
    assert [r.status_code for r in episode.model_calls] == [
        200,
        None,
    ]  # the stalled call stays pending
    assert [t.name for t in episode.tool_calls] == ["shell"]
    # The summary comes from the last finished call; the stalled call's input is not replayed.
    assert [i["type"] for i in episode.output_items] == ["function_call"]
    GymEpisode.from_json(episode.to_json())  # the checkpoint is a complete, serialisable episode


async def test_an_interrupted_episode_propagates_the_cancellation_by_default():
    log: list[dict] = []
    release = asyncio.Event()
    server, task, port = await _serve(_stalling_app(log, release))
    try:
        run = asyncio.create_task(
            run_gym_episode(
                lambda llm, tools: FakeShell(
                    llm=llm, run_command=lambda c: asyncio.sleep(0, result="hi\n[exit 0]")
                ),
                lambda agent: agent.solve("say hi"),
                model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            )
        )
        await _wait_for(lambda: len(log) == 2)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
    finally:
        release.set()
        server.should_exit = True
        await task


async def test_the_episode_is_checkpointed_after_every_task_tool_call():
    """A tool can change the Resources server's cookies. The checkpoint taken when the call ends
    holds them, so a worker killed during the next model request still leaves them behind."""
    cookies = {"sid": "start"}

    async def login() -> str:
        cookies["sid"] = "after-login"
        return "ok"

    async def broken() -> str:
        cookies["sid"] = "after-broken"
        raise RuntimeError("tool failed")

    bound: list[TaskTool] = []
    seen: list[dict[str, str]] = []

    async def turn(agent):
        assert await bound[0].callable() == "ok"
        with pytest.raises(RuntimeError, match="tool failed"):
            await bound[1].callable()
        return "done"

    def failing_checkpoint(item) -> None:
        seen.append(dict(item.resource_cookies))
        raise OSError("disk full")  # a failed save never fails the tool call

    episode = await run_gym_episode(
        # The factory receives the tools wrapped: a call to one is followed by a checkpoint.
        lambda llm, tools: (
            bound.extend(tools)
            or FakeShell(llm=llm, run_command=lambda c: asyncio.sleep(0, result="ok"))
        ),
        turn,
        model_url="http://127.0.0.1:1/v1",
        resource_cookies=cookies,
        tools=[
            TaskTool(name="login", description="Log in.", callable=login),
            TaskTool(name="broken", description="Fail.", callable=broken),
        ],
        checkpoint=failing_checkpoint,
    )
    assert episode.stop_reason == "completed", episode.error
    assert seen == [{"sid": "after-login"}, {"sid": "after-broken"}]
    assert [tool.name for tool in bound] == ["login", "broken"]


async def test_the_episode_is_checkpointed_after_every_model_call():
    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))
    # Read at the time of the call: the episode's records are the live lists of the run.
    seen: list[tuple[str, int, object]] = []
    try:
        episode = await run_gym_episode(
            lambda llm, tools: FakeShell(
                llm=llm, run_command=lambda c: asyncio.sleep(0, result="ok")
            ),
            lambda agent: agent.solve("say hi"),
            model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            checkpoint=lambda item: seen.append(
                (item.stop_reason, len(item.model_calls), item.return_value)
            ),
        )
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason == "completed"
    # One checkpoint for each model call, holding the calls made so far, and never a finished episode.
    assert seen == [("checkpoint", n, None) for n in range(1, len(episode.model_calls) + 1)]


async def test_a_worker_killed_without_warning_leaves_the_work_so_far(tmp_path):
    """SIGKILL cannot be handled. The result file then holds the last checkpoint, which says so."""
    import os
    import signal
    import sys

    log: list[dict] = []
    release = asyncio.Event()
    server, task, port = await _serve(_stalling_app(log, release))
    inputs, result = tmp_path / "input.json", tmp_path / "result.json"
    inputs.write_text(
        json.dumps(
            {
                "task": "say hi",
                "agent": "nooa_bench.gym:ShellAgent",
                "model_url": f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
                "workdir": str(tmp_path),
                "payload_version": 1,
            }
        )
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "nooa_bench.gym_worker",
        str(inputs),
        str(result),
        env=dict(os.environ),
    )
    try:
        await _wait_for(lambda: len(log) == 2 and result.exists(), timeout=60)
        process.send_signal(signal.SIGKILL)
        async with asyncio.timeout(10):
            assert await process.wait() == -signal.SIGKILL
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        release.set()
        server.should_exit = True
        await task
    episode = GymEpisode.from_json(result.read_text())
    assert (
        episode.stop_reason == "checkpoint"
        and "ended before it wrote a final result" in episode.error
    )
    assert len(episode.model_calls) == 1 and episode.model_calls[0].request == {}  # lean: no bodies
    assert episode.runtime["payload_version"] == "1"
    assert not list(tmp_path.glob(".*.tmp"))


async def test_a_payload_of_another_version_is_refused(tmp_path):
    from nooa_bench import gym_worker

    # 2 is another version; True and 1.0 compare equal to 1 in Python and still do not name it.
    for version in (2, True, 1.0, "1", None):
        with pytest.raises(ValueError, match="payload version 1, but the payload says"):
            await gym_worker.run_payload(
                {
                    "task": "x",
                    "agent": "nooa_bench.gym:ShellAgent",
                    "model_url": "http://127.0.0.1:1/v1",
                    "workdir": str(tmp_path),
                    "payload_version": version,
                },
                tmp_path / "result.json",
                handle_sigterm=False,
            )
    assert not (tmp_path / "result.json").exists()


async def test_worker_checkpoints_its_episode_on_sigterm(tmp_path):
    """The sandbox supervisor sends SIGTERM at the agent's time budget and waits a short grace
    period; the worker must leave result.json behind so Gym grades the sandbox state."""
    import os
    import signal
    import sys

    log: list[dict] = []
    release = asyncio.Event()
    server, task, port = await _serve(_stalling_app(log, release))
    inputs, result = tmp_path / "input.json", tmp_path / "result.json"
    inputs.write_text(
        json.dumps(
            {
                "task": "say hi",
                "agent": "nooa_bench.gym:ShellAgent",
                "model_url": f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
                "workdir": str(tmp_path),
            }
        )
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "nooa_bench.gym_worker",
        str(inputs),
        str(result),
        env=dict(os.environ),
    )
    try:
        await _wait_for(lambda: len(log) == 2, timeout=60)
        process.send_signal(signal.SIGTERM)
        async with asyncio.timeout(10):  # well inside the supervisor's TERM grace
            assert await process.wait() == 0
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        release.set()
        server.should_exit = True
        await task
    episode = GymEpisode.from_json(result.read_text())
    assert episode.stop_reason == "timeout_exceeded"
    assert episode.runtime["stop_signal"] == "SIGTERM"
    assert [r.status_code for r in episode.model_calls] == [200, None]
    assert episode.runtime["python"] == sys.executable


@pytest.mark.parametrize(
    "state",
    [
        "busy_before_render",
        "busy_at_publish",
        "invalidated",
        "invalidated_during_render",
        "save_error",
    ],
)
async def test_sigterm_skips_unavailable_checkpoint_and_still_cancels(tmp_path, monkeypatch, state):
    """The deadline callback must return without the current publisher releasing its lock."""
    import threading
    from types import SimpleNamespace

    from nooa_bench import gym_worker

    callbacks = {}
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda sig, fn: callbacks.update({sig: fn}))
    monkeypatch.setattr(loop, "remove_signal_handler", callbacks.pop)
    saving = threading.Lock()
    monkeypatch.setattr(
        gym_worker, "threading", SimpleNamespace(Lock=lambda: saving, Event=threading.Event)
    )
    held, release, expired = threading.Event(), threading.Event(), threading.Event()

    def hold_lock():
        with saving:
            held.set()
            if not release.wait(5):  # let even a regressed blocking acquire finish
                expired.set()

    publisher = threading.Thread(target=hold_lock)

    def start_publisher():
        publisher.start()
        assert held.wait(5)

    output = tmp_path / "result.json"
    renders = []

    ready = asyncio.Event()

    async def episode(*args, checkpoint, discard_checkpoint, snapshot, **kwargs):
        def render(reason):
            renders.append(reason)
            if state == "busy_at_publish":
                start_publisher()
            if state == "invalidated_during_render":
                discard_checkpoint()
            if state == "save_error":
                raise OSError("receipt unavailable")
            return GymEpisode([], [], [], [], None, reason)

        checkpoint(GymEpisode([], [], [], [], None, "checkpoint"))
        snapshot(render)
        if state == "invalidated":
            discard_checkpoint()
        ready.set()
        await asyncio.Future()  # propagate cancellation without a final save

    monkeypatch.setattr(gym_worker, "run_gym_episode", episode)
    run = asyncio.create_task(
        gym_worker.run_payload(
            {"agent": "nooa_bench.gym:ShellAgent", "model_url": "unused"}, output
        )
    )
    try:
        await asyncio.wait_for(ready.wait(), 5)
        if state == "busy_before_render":
            start_publisher()
        callbacks[signal.SIGTERM]()
        assert run.cancelling() and not expired.is_set()
        if state in ("invalidated", "invalidated_during_render"):
            assert not output.exists()
        else:
            assert GymEpisode.from_json(output.read_text()).stop_reason == "checkpoint"
        with pytest.raises(asyncio.CancelledError):
            await run
        # A skipped/failed deadline was not marked saved; cleanup removes the old checkpoint.
        assert not output.exists() and not list(tmp_path.glob("*.tmp"))
        assert renders == (
            [] if state in ("invalidated", "busy_before_render") else ["timeout_exceeded"]
        )
    finally:
        release.set()
        if publisher.ident is not None:
            publisher.join(5)
            assert not publisher.is_alive()
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)


async def test_a_call_that_ends_after_the_stop_does_not_replace_the_deadline_result(
    tmp_path, monkeypatch
):
    """SIGTERM writes the deadline result first and then cancels the run. A task tool call that
    the cancellation ends must not save over that result on its way out."""
    import os
    import signal

    from nooa_bench import gym_worker

    started = asyncio.Event()

    async def stalled_post(self, url, json=None, headers=None):
        started.set()
        await asyncio.Event().wait()  # until the run is cancelled

    monkeypatch.setattr(httpx.AsyncClient, "post", stalled_post)
    bound: list = []

    class ToolUser(ShellAgent):
        async def use_tool(self, task: str) -> str:
            return await bound[0].callable()

    imports = {"tests:ToolUser": ToolUser, "tests:bind": lambda agent, tools: bound.extend(tools)}
    original_import = gym_worker._import
    monkeypatch.setattr(
        gym_worker, "_import", lambda name: imports.get(name) or original_import(name)
    )
    written: list[tuple[str, str | None]] = []
    original_to_json = GymEpisode.to_json

    def recording_to_json(self, **kwargs):
        written.append((self.stop_reason, self.runtime.get("teardown")))
        return original_to_json(self, **kwargs)

    monkeypatch.setattr(GymEpisode, "to_json", recording_to_json)
    result = tmp_path / "result.json"
    run = asyncio.create_task(
        gym_worker.run_payload(
            {
                "task": "use the tool",
                "agent": "tests:ToolUser",
                "turn_method": "use_tool",
                "tool_binding": "tests:bind",
                "model_url": "http://127.0.0.1:1/v1",
                "workdir": str(tmp_path),
                "tools": [{"type": "function", "name": "wait", "description": "Wait."}],
                "tool_access": {"base_url": "http://127.0.0.1:1", "headers": {}, "cookies": {}},
            },
            result,
            handle_sigterm=True,
        )
    )
    async with asyncio.timeout(30):
        await started.wait()
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.gather(run, return_exceptions=True)
    # The deadline save, then the final write as the run wound down: no save from the tool call
    # that the cancellation ended (it would show as a `checkpoint` that the stop relabelled).
    assert written and all(stop == "timeout_exceeded" for stop, _ in written)
    assert not any((teardown or "").startswith("checkpoint") for _, teardown in written)
    assert GymEpisode.from_json(result.read_text()).stop_reason == "timeout_exceeded"


@pytest.mark.parametrize(
    ("reply", "recorded"),
    [
        (503, ["wait: HTTP 503"]),
        (httpx.ConnectError("refused"), ["wait: ConnectError"]),
        (404, []),  # the model's mistake: returned to it as tool output, not a server failure
    ],
)
async def test_resource_tools_record_failures_on_the_servers_side(monkeypatch, reply, recorded):
    async def post(self, url, json=None, headers=None):
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(reply, json={"detail": "x"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    failures: list[str] = []
    [tool] = resource_tools(
        [{"type": "function", "name": "wait", "description": "Wait."}],
        base_url="http://resources",
        failures=failures,
    )
    if recorded:
        with pytest.raises(httpx.HTTPError):
            await tool.callable()
    else:
        assert await tool.callable() == {"detail": "x"}
    assert failures == recorded


@pytest.mark.parametrize("status", [503, 200])
async def test_a_run_that_carried_on_after_a_failed_task_tool_is_an_error(
    tmp_path, monkeypatch, status
):
    """A tool-calling agent ends on a failed tool call. An agent that calls the tool from its own
    code can catch the failure and finish; the worker must not hand Gym that run as completed."""
    from nooa_bench import gym_worker

    async def post(self, url, json=None, headers=None):
        return httpx.Response(status, json={"ok": True}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    bound: list = []

    class ToolUser(ShellAgent):
        async def use_tool(self, task: str) -> str:
            try:
                await bound[0].callable()
            except httpx.HTTPError:
                pass  # what a model's own code can do with the exception
            return "finished anyway"

    imports = {"tests:ToolUser": ToolUser, "tests:bind": lambda agent, tools: bound.extend(tools)}
    original_import = gym_worker._import
    monkeypatch.setattr(
        gym_worker, "_import", lambda name: imports.get(name) or original_import(name)
    )
    result = tmp_path / "result.json"
    await gym_worker.run_payload(
        {
            "task": "use the tool",
            "agent": "tests:ToolUser",
            "turn_method": "use_tool",
            "tool_binding": "tests:bind",
            "model_url": "http://127.0.0.1:1/v1",
            "workdir": str(tmp_path),
            "tools": [{"type": "function", "name": "wait", "description": "Wait."}],
            "tool_access": {"base_url": "http://127.0.0.1:1", "headers": {}, "cookies": {}},
            "model_call": {"read_timeout_seconds": 900, "retries": 0},
        },
        result,
    )
    episode = GymEpisode.from_json(result.read_text())
    # The result names the model call settings the worker applied; an earlier worker names none.
    assert episode.runtime["model_call"] == "read_timeout_seconds=900,retries=0"
    if status == 200:
        assert episode.stop_reason == "completed" and episode.return_value == "finished anyway"
        assert "tool_failures" not in episode.runtime
    else:
        assert episode.stop_reason == "error" and episode.return_value is None
        assert episode.runtime["tool_failures"] == "wait: HTTP 503"
        assert "failed on the server's side" in episode.error


async def test_a_failed_task_tool_is_saved_at_once(tmp_path, monkeypatch):
    """The failure is in the result file when the tool call ends, not only at the next model call
    or at the end: a worker killed right after it must not leave an earlier, clean checkpoint."""
    from nooa_bench import gym_worker

    async def post(self, url, json=None, headers=None):
        return httpx.Response(503, json={}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    bound: list = []
    failed = asyncio.Event()

    class ToolUser(ShellAgent):
        async def use_tool(self, task: str) -> str:
            try:
                await bound[0].callable()
            except httpx.HTTPError:
                failed.set()
            await asyncio.Event().wait()  # the run goes on until it is cancelled

    imports = {"tests:ToolUser": ToolUser, "tests:bind": lambda agent, tools: bound.extend(tools)}
    original_import = gym_worker._import
    monkeypatch.setattr(
        gym_worker, "_import", lambda name: imports.get(name) or original_import(name)
    )
    result = tmp_path / "result.json"
    run = asyncio.create_task(
        gym_worker.run_payload(
            {
                "task": "use the tool",
                "agent": "tests:ToolUser",
                "turn_method": "use_tool",
                "tool_binding": "tests:bind",
                "model_url": "http://127.0.0.1:1/v1",
                "workdir": str(tmp_path),
                "tools": [{"type": "function", "name": "wait", "description": "Wait."}],
                "tool_access": {"base_url": "http://127.0.0.1:1", "headers": {}, "cookies": {}},
            },
            result,
        )
    )
    try:
        async with asyncio.timeout(30):
            await failed.wait()
        saved = GymEpisode.from_json(result.read_text())  # as after a SIGKILL at this moment
    finally:
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
    assert saved.stop_reason == "error" and saved.runtime["tool_failures"] == "wait: HTTP 503"


async def test_an_old_checkpoint_is_not_kept_when_the_stop_could_not_save(tmp_path, monkeypatch):
    """A stop keeps the result it wrote itself. When neither the deadline save nor the final write
    succeeds, the worker ends with no result: an earlier checkpoint is not the stop's result."""
    import os
    import signal
    from pathlib import Path

    from nooa_bench import gym_worker

    stalled = asyncio.Event()
    posts: list[str] = []

    async def post(self, url, json=None, headers=None):
        posts.append(url)
        if len(posts) == 1:
            return httpx.Response(200, json={"ok": True}, request=httpx.Request("POST", url))
        stalled.set()
        await asyncio.Event().wait()  # until the run is cancelled

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    bound: list = []

    class ToolUser(ShellAgent):
        async def use_tool(self, task: str) -> str:
            await bound[0].callable()  # ends, and leaves a checkpoint
            return await bound[0].callable()  # stalls until the stop

    imports = {"tests:ToolUser": ToolUser, "tests:bind": lambda agent, tools: bound.extend(tools)}
    original_import = gym_worker._import
    monkeypatch.setattr(
        gym_worker, "_import", lambda name: imports.get(name) or original_import(name)
    )
    result = tmp_path / "result.json"
    original_replace = Path.replace
    saves: list[str] = []

    def replace_once(self, target):
        if saves:
            raise OSError("disk full")
        saves.append("checkpoint")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace_once)
    run = asyncio.create_task(
        gym_worker.run_payload(
            {
                "task": "use the tool",
                "agent": "tests:ToolUser",
                "turn_method": "use_tool",
                "tool_binding": "tests:bind",
                "model_url": "http://127.0.0.1:1/v1",
                "workdir": str(tmp_path),
                "tools": [{"type": "function", "name": "wait", "description": "Wait."}],
                "tool_access": {"base_url": "http://127.0.0.1:1", "headers": {}, "cookies": {}},
            },
            result,
            handle_sigterm=True,
        )
    )
    async with asyncio.timeout(30):
        await stalled.wait()
        assert GymEpisode.from_json(result.read_text()).stop_reason == "checkpoint"
        os.kill(os.getpid(), signal.SIGTERM)
        [outcome] = await asyncio.gather(run, return_exceptions=True)
    assert isinstance(outcome, OSError)
    assert not result.exists()
    assert not list(tmp_path.glob(".*.tmp"))


async def test_an_interrupt_that_declines_lets_the_cancellation_propagate():
    """`interrupt` returning None is the worker's answer to any cancellation it did not ask for."""
    log: list[dict] = []
    release = asyncio.Event()
    server, task, port = await _serve(_stalling_app(log, release))
    try:
        run = asyncio.create_task(
            run_gym_episode(
                lambda llm, tools: FakeShell(
                    llm=llm, run_command=lambda c: asyncio.sleep(0, result="hi\n[exit 0]")
                ),
                lambda agent: agent.solve("say hi"),
                model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
                interrupt=lambda: None,
            )
        )
        await _wait_for(lambda: len(log) == 2)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
    finally:
        release.set()
        server.should_exit = True
        await task


class SelfCancellingAgent(ShellAgent):
    """Probe: an internal cancellation of the worker's task, raised from inside a tool call
    (so the probe has made one model call before it misbehaves)."""

    async def shell(self, command: str) -> str:
        asyncio.current_task().cancel()
        await asyncio.sleep(0)
        return "unreachable"


async def _worker(
    tmp_path,
    port: int,
    agent: str,
    *,
    env_extra: dict | None = None,
    payload_extra: dict | None = None,
):
    import os
    import sys

    inputs, result = tmp_path / "input.json", tmp_path / "result.json"
    inputs.write_text(
        json.dumps(
            {
                "task": "say hi",
                "agent": agent,
                "model_url": f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
                "workdir": str(tmp_path),
                **(payload_extra or {}),
            }
        )
    )
    env = dict(os.environ)
    # The probe agents live in this test module; make it importable by the worker process.
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(__import__("pathlib").Path(__file__).parent), env.get("PYTHONPATH")])
    )
    env.update(env_extra or {})
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "nooa_bench.gym_worker", str(inputs), str(result), env=env
    )
    return process, result


async def test_worker_leaves_no_result_on_sigint(tmp_path):
    import signal

    log: list[dict] = []
    release = asyncio.Event()
    server, task, port = await _serve(_stalling_app(log, release))
    process, result = await _worker(tmp_path, port, "nooa_bench.gym:ShellAgent")
    try:
        await _wait_for(lambda: len(log) == 2, timeout=60)
        process.send_signal(signal.SIGINT)
        async with asyncio.timeout(10):
            code = await process.wait()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        release.set()
        server.should_exit = True
        await task
    assert code != 0 and not result.exists()


async def test_worker_leaves_no_result_on_an_internal_cancellation(tmp_path):
    log: list[dict] = []
    release = asyncio.Event()
    server, task, port = await _serve(_stalling_app(log, release))
    process, result = await _worker(tmp_path, port, "test_gym:SelfCancellingAgent")
    try:
        async with asyncio.timeout(60):
            code = await process.wait()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        release.set()
        server.should_exit = True
        await task
    assert len(log) == 1  # the probe ran: one model call, then it cancelled itself
    assert code != 0 and not result.exists()


class SwallowingAgent(ShellAgent):
    """Probe: the agent catches the cancellation and reports success anyway."""

    @strategy(ToolLoopStrategy(("shell",)))
    async def act(self, task: str) -> str:
        """Complete the task with the shell tool, then reply with the final answer as plain text."""
        ...

    async def solve(self, task: str) -> str:
        try:
            return await self.act(task)
        except asyncio.CancelledError:
            return "done anyway"


class RaisingCleanupAgent(ShellAgent):
    """Probe: the agent's teardown raises while the cancellation unwinds."""

    @strategy(ToolLoopStrategy(("shell",)))
    async def act(self, task: str) -> str:
        """Complete the task with the shell tool, then reply with the final answer as plain text."""
        ...

    async def solve(self, task: str) -> str:
        try:
            return await self.act(task)
        finally:
            raise RuntimeError("teardown failed")


async def _sigterm_result(tmp_path, agent: str) -> GymEpisode:
    import signal

    log: list[dict] = []
    release = asyncio.Event()
    server, task, port = await _serve(_stalling_app(log, release))
    process, result = await _worker(tmp_path, port, agent)
    try:
        await _wait_for(lambda: len(log) == 2, timeout=60)
        process.send_signal(signal.SIGTERM)
        async with asyncio.timeout(10):
            await process.wait()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        release.set()
        server.should_exit = True
        await task
    return GymEpisode.from_json(result.read_text())


async def test_a_swallowed_cancellation_keeps_the_timeout_classification(tmp_path):
    episode = await _sigterm_result(tmp_path, "test_gym:SwallowingAgent")
    assert episode.stop_reason == "timeout_exceeded" and episode.runtime["stop_signal"] == "SIGTERM"
    assert (
        episode.runtime["teardown"] == "completed: None"
    )  # what the agent claimed, kept as a diagnostic
    assert [r.status_code for r in episode.model_calls] == [200, None]


async def test_an_exception_during_cleanup_keeps_the_timeout_classification(tmp_path):
    episode = await _sigterm_result(tmp_path, "test_gym:RaisingCleanupAgent")
    assert episode.stop_reason == "timeout_exceeded" and episode.runtime["stop_signal"] == "SIGTERM"
    assert episode.runtime["teardown"].startswith("error: RuntimeError: teardown failed")


def _cell_report(text, call_id="c1"):
    return {"role": "user", "content": f"PythonOutput(tool_call_id='{call_id}', stdout='{text}')"}


def _cell_ack(call_id="c1"):
    return {"type": "function_call_output", "call_id": call_id, "output": "accepted"}


def _outputs(items):
    return [item["output"] for item in items if item.get("type") == "function_call_output"]


def test_a_reused_call_id_keeps_each_executions_own_output():
    """A call id is the model's, and a later turn can use one again. Each execution's output item
    carries the report that follows it, and never another execution's."""
    from nooa_bench.gym import _with_cell_outputs

    first, second = _cell_report("first"), _cell_report("second")
    seen = [first, first, second]  # every later request repeats the earlier messages
    history = [_cell_ack(), first, _cell_ack(), second]
    assert _outputs(_with_cell_outputs(history, seen)) == [first["content"], second["content"]]


def test_executions_that_report_the_same_text_are_still_told_apart():
    from nooa_bench.gym import _with_cell_outputs

    a, b = _cell_report("A"), _cell_report("B")
    history = [_cell_ack(), a, _cell_ack(), dict(a), _cell_ack(), b]
    shown = _outputs(_with_cell_outputs(history, [a, a, a, b]))
    assert shown == [a["content"], a["content"], b["content"]]


def test_an_execution_without_a_report_is_never_given_anothers():
    from nooa_bench.gym import _with_cell_outputs

    first = _cell_report("first")
    # The second execution's report was never shown: the run ended first.
    assert _outputs(_with_cell_outputs([_cell_ack(), first, _cell_ack()], [first])) == [
        first["content"],
        "accepted",
    ]
    # A collapse dropped the report messages. One execution and one report: they belong together.
    assert _outputs(_with_cell_outputs([_cell_ack()], [first])) == [first["content"]]
    # Two executions and one report left: which one it belongs to is not known.
    assert _outputs(_with_cell_outputs([_cell_ack(), _cell_ack()], [first])) == [
        "accepted",
        "accepted",
    ]


def test_a_report_left_by_a_collapse_is_not_given_to_a_later_call_with_the_same_id():
    """Through `_terminal`: the first call was collapsed out of the last request, the second call
    used its id again and the run ended before its report was shown. The only report in the
    records is the first call's; the second call's output must not carry it."""

    def call(code):
        return {
            "type": "function_call",
            "call_id": "c1",
            "name": "python_cell",
            "arguments": json.dumps({"code": code}),
        }

    task = {"role": "user", "content": "task"}
    first_report = _cell_report("first")
    final = [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}]
    records = [
        _record([task], [call("a")], response_id="r1"),
        _record([task, call("a"), _cell_ack(), first_report], [call("b")], response_id="r2"),
        # After the collapse: the summary, then the second call and its acknowledgement only.
        _record(
            [{"role": "user", "content": "summary"}, call("b"), _cell_ack()],
            final,
            response_id="r3",
        ),
    ]
    output_items, _, terminal = _terminal(records)
    assert terminal == "r3"
    assert first_report["content"] not in _outputs(output_items)


def test_reasoning_of_calls_that_share_an_id_stays_with_its_own_call():
    from nooa_bench.gym import _with_reasoning

    def call(text):
        return [
            {"type": "reasoning", "id": f"rs_{text}", "summary": [{"text": text}]},
            {"type": "function_call", "call_id": "c1", "name": "python_cell", "arguments": "{}"},
        ]

    earlier = [
        _record([{"role": "user", "content": "t"}], call("one"), response_id="r1"),
        _record([{"role": "user", "content": "t"}], call("two"), response_id="r2"),
    ]
    history = [call("one")[1], _cell_ack(), call("two")[1], _cell_ack()]
    merged = _with_reasoning(history, earlier)
    assert [item.get("id") or item["type"] for item in merged] == [
        "rs_one",
        "function_call",
        "function_call_output",
        "rs_two",
        "function_call",
        "function_call_output",
    ]


def test_model_call_settings_come_from_the_payload():
    from nooa_bench.gym_worker import _model_call_settings

    assert _model_call_settings({}) == (None, None)
    assert _model_call_settings({"model_call": {"read_timeout_seconds": 7200, "retries": 0}}) == (
        7200.0,
        0,
    )
    assert _model_call_settings({"model_call": {"retries": 2}}) == (None, 2)


@pytest.mark.parametrize(
    "settings",
    [
        {"read_timeout_seconds": 0},
        {"read_timeout_seconds": "600"},
        {"read_timeout_seconds": True},
        {"retries": -1},
        {"retries": 1.5},
        {"timeout": 5},
        [600],
    ],
)
def test_model_call_settings_that_cannot_be_applied_are_refused(settings):
    from nooa_bench.gym_worker import _model_call_settings

    with pytest.raises(ValueError, match="model_call"):
        _model_call_settings({"model_call": settings})


async def test_the_episode_client_gets_the_callers_retry_and_timeout_settings():
    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))
    clients = []
    try:
        episode = await run_gym_episode(
            lambda llm, tools: (
                clients.append(llm)
                or FakeShell(llm=llm, run_command=lambda c: asyncio.sleep(0, result="ok"))
            ),
            lambda agent: agent.solve("say hi"),
            model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            timeout=7200,
            max_retries=0,
        )
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason == "completed", episode.error
    # The request is not streamed, so the read timeout is the whole generation's limit.
    assert clients[0]._http.timeout.read == 7200
    # 0 stops re-sends after timeouts and server errors; a rate limit is still waited out.
    retry = clients[0]._llm._retry
    assert retry.max_retries == 0 and retry.rate_limit_extra_retries > 0


def test_checkpoint_then_cancel_cancels_even_when_the_write_fails(capsys):
    from nooa_bench.gym_worker import _checkpoint_then_cancel

    cancelled: list[bool] = []

    def failing_checkpoint() -> None:
        raise OSError("disk full")

    _checkpoint_then_cancel(failing_checkpoint, lambda: cancelled.append(True))
    assert cancelled == [True]
    assert "checkpoint failed: OSError: disk full" in capsys.readouterr().err


# --- worker: configuration-driven entry -------------------------------------------------------


class RenamedTurnAgent(ShellAgent):
    """Probe: the turn method is named by the payload, not by convention."""

    async def go(self, task: str) -> str:
        return await self.solve(task)


def record_binding(agent, tools) -> None:
    """Probe binder: proves the payload's tool_binding replaces the default translation."""
    agent.bound_names = [t.name for t in tools]
    agent.extra_tools.extend(tools)


class BindingReporter(ShellAgent):
    """Probe: answers with the names the binder recorded, without calling the model twice."""

    async def report(self, task: str) -> str:
        await self.solve(task)
        return ",".join(getattr(self, "bound_names", []))


async def _completed_worker(tmp_path, agent: str, **payload_extra):
    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))
    process, result = await _worker(tmp_path, port, agent, payload_extra=payload_extra)
    try:
        async with asyncio.timeout(60):
            code = await process.wait()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        server.should_exit = True
        await task
    assert code == 0, "worker failed"
    return GymEpisode.from_json(result.read_text()), log


async def test_worker_awaits_the_configured_turn_method(tmp_path):
    episode, _ = await _completed_worker(tmp_path, "test_gym:RenamedTurnAgent", turn_method="go")
    assert episode.stop_reason == "completed" and episode.return_value == "DONE"
    # The result was staged under a name of its own and renamed: nothing else is left behind.
    assert not list(tmp_path.glob("*.tmp")) and not list(tmp_path.glob(".*.tmp"))
    assert episode.terminal_response_id == "resp_2"


async def test_worker_uses_the_payloads_tool_binding(tmp_path):
    tools = [
        {
            "type": "function",
            "name": "lookup",
            "description": "Look up",
            "parameters": {"type": "object", "properties": {}},
        }
    ]
    episode, log = await _completed_worker(
        tmp_path,
        "test_gym:BindingReporter",
        turn_method="report",
        tools=tools,
        tool_access={"base_url": "http://127.0.0.1:1", "headers": {}, "cookies": {}},
        tool_binding="test_gym:record_binding",
    )
    assert episode.return_value == "lookup"
    # The bound function tool was offered to the policy alongside the agent's own shell tool.
    assert {t["name"] for t in log[0]["body"]["tools"]} == {"shell", "lookup"}


async def test_worker_writes_nooa_artifacts_when_asked(tmp_path):
    artifacts = tmp_path / "artifacts"
    episode, _ = await _completed_worker(
        tmp_path,
        "nooa_bench.gym:ShellAgent",
        artifacts_dir=str(artifacts),
        atif=True,
        trace_jsonl=True,
    )
    assert episode.runtime["artifacts_dir"] == str(artifacts)
    assert episode.runtime["atif"] == str(artifacts / "atif") and episode.runtime[
        "trace_jsonl"
    ] == str(artifacts / "traces")
    assert list((artifacts / "atif").rglob("*.json")), "ATIF trajectory not written"
    assert list((artifacts / "traces").rglob("*.jsonl")), "trace spans not written"


def test_trace_exporters_select_live_otlp_and_jsonl_spool(tmp_path):
    from nooa_bench.gym_worker import _trace_exporters

    both, enabled = _trace_exporters(
        {"otlp_endpoint": "http://collector:4318/v1/traces", "trace_jsonl": True}, tmp_path
    )
    assert [type(e).__name__ for e in both] == ["OTLPSpanExporter", "OtlpJsonFileExporter"]
    assert enabled == {
        "otlp_endpoint": "http://collector:4318/v1/traces",
        "trace_jsonl": str(tmp_path / "traces"),
    }
    live_only, enabled = _trace_exporters(
        {"otlp_endpoint": "http://collector:4318/v1/traces"}, None
    )
    assert len(live_only) == 1 and set(enabled) == {"otlp_endpoint"}
    assert _trace_exporters({"trace_jsonl": True}, None) == ([], {})  # a spool needs a directory


# --- worker: the local shell stops everything a command started -----------------------------

# The grandchild outlives a plain kill of /bin/sh: it is a separate process the shell is waiting
# on. It writes its PID (exec keeps it) before the command is stopped.
_OUTLIVES_THE_SHELL = (
    "sh -c 'echo $$ > {pidfile}.tmp && mv {pidfile}.tmp {pidfile}; exec sleep 30' & wait"
)


async def _pid_from(pidfile, *, deadline: float = 10.0) -> int:
    """The PID the command's descendant wrote, once it is running."""
    loop = asyncio.get_running_loop()
    end = loop.time() + deadline
    while not pidfile.exists():
        assert loop.time() < end, "the descendant never started"
        await asyncio.sleep(0.02)
    return int(pidfile.read_text())


async def _assert_exits(pid: int, *, deadline: float = 10.0) -> None:
    """``pid`` is gone (killed, then reaped by its new parent) before ``deadline`` seconds."""
    loop = asyncio.get_running_loop()
    end = loop.time() + deadline
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        if loop.time() >= end:
            os.kill(pid, signal.SIGKILL)  # do not leave it behind
            raise AssertionError(f"process {pid} the stopped command started kept running")
        await asyncio.sleep(0.05)


async def test_a_cancelled_local_shell_command_kills_its_whole_process_group(tmp_path):
    from nooa_bench.gym import _local_shell

    pidfile = tmp_path / "descendant.pid"
    call = asyncio.ensure_future(
        _local_shell(_OUTLIVES_THE_SHELL.format(pidfile=pidfile), cwd=str(tmp_path), timeout=30)
    )
    pid = await _pid_from(pidfile)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    await _assert_exits(pid)


async def test_a_timed_out_local_shell_command_kills_its_whole_process_group(tmp_path):
    from nooa_bench.gym import _local_shell

    pidfile = tmp_path / "descendant.pid"
    with pytest.raises(RuntimeError, match="timed out"):
        await _local_shell(
            _OUTLIVES_THE_SHELL.format(pidfile=pidfile), cwd=str(tmp_path), timeout=1
        )
    await _assert_exits(await _pid_from(pidfile, deadline=0))


@pytest.mark.parametrize("stop", ["timeout", "cancel"])
async def test_stopping_a_command_does_not_wait_for_its_unread_output(tmp_path, stop):
    """Output nobody reads any more (the reader pauses when full) must not block the reaping."""
    from nooa_bench.gym import _local_shell

    call = asyncio.ensure_future(
        _local_shell("yes", cwd=str(tmp_path), timeout=0.5 if stop == "timeout" else 30)
    )
    if stop == "cancel":
        await asyncio.sleep(0.5)
        call.cancel()
    done, _ = await asyncio.wait([call], timeout=10)
    assert done, "stopping the command hung on its output pipe"
    if stop == "timeout":
        with pytest.raises(RuntimeError, match="timed out"):
            call.result()
    else:
        assert call.cancelled()


async def test_stopping_a_command_does_not_wait_for_a_process_outside_its_group(tmp_path):
    """A process that left the session (so the group kill misses it) may keep the output open."""
    from nooa_bench.gym import _local_shell

    pidfile = tmp_path / "escaped.pid"
    escape = (
        f"{shlex.quote(sys.executable)} -c "
        f"'import os, pathlib, time; os.setsid(); "
        f'pathlib.Path("{pidfile}").write_text(str(os.getpid())); time.sleep(30)\' & wait'
    )
    call = asyncio.ensure_future(_local_shell(escape, cwd=str(tmp_path), timeout=30))
    pid = await _pid_from(pidfile)
    try:
        call.cancel()
        done, _ = await asyncio.wait([call], timeout=10)
        assert done, "reaping the shell waited for a process outside its group"
    finally:
        os.kill(pid, signal.SIGKILL)


async def test_a_command_cancelled_while_it_starts_is_stopped_too(tmp_path, monkeypatch):
    """Cancelled after the fork but before the start returns: the group is still killed."""
    from nooa_bench import gym

    pidfile = tmp_path / "descendant.pid"
    real = asyncio.create_subprocess_shell
    started = asyncio.Event()

    async def slow_start(*args, **kwargs):
        process = await real(*args, **kwargs)
        started.set()
        await asyncio.sleep(1)  # the window: process running, start not returned yet
        return process

    monkeypatch.setattr(gym.asyncio, "create_subprocess_shell", slow_start)
    call = asyncio.ensure_future(
        gym._local_shell(_OUTLIVES_THE_SHELL.format(pidfile=pidfile), cwd=str(tmp_path), timeout=30)
    )
    await started.wait()
    pid = await _pid_from(pidfile)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    await _assert_exits(pid)


async def test_shell_agent_runs_commands_in_a_shell_of_its_own_in_the_workdir(tmp_path):
    """No shell is handed in: the agent opens its own where the task lives."""
    llm = fake_llm(
        _tool_turn("shell", command="pwd; echo made > note.txt"),
        _tool_turn("shell", command="sleep 30"),
        LLMResponse(content="done"),
    )
    agent = ShellAgent(llm, workdir=str(tmp_path), command_timeout_seconds=0.5)
    assert await agent.solve("task") == "done"
    assert (tmp_path / "note.txt").read_text() == "made\n"
    ran, timed_out = (str(e.result.content) for e in agent.events.query(type="ToolCallEvent"))
    assert str(tmp_path) in ran and "[exit 0]" in ran
    assert "command timed out after 0.5s" in timed_out  # the model is told, and the loop goes on


async def test_a_local_shell_command_that_finishes_returns_its_output(tmp_path):
    from nooa_bench.gym import _local_shell

    assert await _local_shell("echo hi", cwd=str(tmp_path), timeout=10) == "hi\n[exit 0]"
    with pytest.raises(RuntimeError, match=r"\[exit 3\]"):
        await _local_shell("exit 3", cwd=str(tmp_path), timeout=10)


# --- context compaction -----------------------------------------------------------------------


def _summary_reply(text: str, *, response_id: str, invocation: str = "root") -> ModelCallRecord:
    record = _record(
        [],
        [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
        invocation=invocation,
        response_id=response_id,
    )
    record.purpose = "compaction"
    return record


def _watched_agent(model_calls: list[ModelCallRecord] | None = None):
    """A Counter with three events, watched for collapses the way run_gym_episode watches it."""
    from nooa_bench.gym import _ToolHooks

    from nooa.events import Task

    agent = Counter(llm=fake_llm())
    for index in range(3):
        agent.event_manager.add(Task(prompt=f"step {index}"))
    hooks = _ToolHooks([], model_calls=model_calls)
    hooks._watch(agent)
    return agent, hooks


def test_a_collapse_from_model_authored_code_is_an_agent_compaction():
    from nooa_bench.gym import _in_execution

    agent, hooks = _watched_agent()
    tags = agent.event_manager.keys()
    token = _in_execution.set(True)  # what the tool and code-cell hooks set while they run
    try:
        agent.events.collapse(tags[0], tags[1], "the agent's own notes")
    finally:
        _in_execution.reset(token)
    [record] = hooks.compactions
    assert (record.trigger, record.summary, record.helper_response_id) == (
        "agent",
        "the agent's own notes",
        None,
    )
    assert record.collapsed_tags == tags[:2]


def test_a_runtime_collapse_is_automatic_and_has_no_helper_call():
    agent, hooks = _watched_agent()
    tags = agent.event_manager.keys()
    agent.event_manager.collapse(tags[0], tags[1])  # truncation: no summary text
    [record] = hooks.compactions
    assert (record.trigger, record.summary, record.helper_response_id) == ("automatic", None, None)


def test_a_summarizers_collapse_names_its_helper_call_once():
    calls = [
        _summary_reply("first summary", response_id="resp_a"),
        _summary_reply("second summary", response_id="resp_b"),
    ]
    agent, hooks = _watched_agent(calls)
    tags = agent.event_manager.keys()
    agent.event_manager.collapse(tags[0], tags[0], "first summary")
    agent.event_manager.collapse(tags[1], tags[1], "second summary")
    assert [(c.trigger, c.helper_response_id) for c in hooks.compactions] == [
        ("automatic", "resp_a"),
        ("automatic", "resp_b"),
    ]


def _cell_reply(code: str, *, response_id: str, tool: str = "python_cell", key: str = "code"):
    """A summary request the model answered through a tool call, as the capture records it."""
    call = {
        "type": "function_call",
        "call_id": "call_1",
        "name": tool,
        "arguments": json.dumps({key: code}),
    }
    return ModelCallRecord(
        invocation_id="root",
        request={"input": []},
        response={"id": response_id, "output": [{"type": "reasoning", "summary": []}, call]},
        status_code=200,
        purpose="compaction",
    )


# What a model wrote in a summary turn: the text assigned to a name, then returned in a record.
_CELL_SUMMARY = """1. Task and user words, verbatim, newest first

User, event 7: "Implement the PR requirements in /app. Don't edit tests."
2. Done so far: edited `src/user/email.js`; `npx eslint` passed."""
_SUMMARY_CELL = (
    f'checkpoint = """{_CELL_SUMMARY}"""\n'
    "return_result(Done(message=checkpoint, explanation='Checkpoint recorded', "
    "result=TaskResult(solution_description='Memory summary only', report='')))"
)


def test_a_summary_read_from_a_code_cell_names_its_helper_call():
    """A summarizer may take the text from a cell that returns a string literal. The applied
    summary still names the call it came from, so that call is not left over as a failed one."""
    calls = [
        # A look-up in a summary turn: refused by the summarizer, and never a summary's source.
        _cell_reply("print(self.events['7'])", response_id="resp_lookup"),
        _cell_reply(_SUMMARY_CELL, response_id="resp_cell"),
        _cell_reply(
            "the text of a direct answer",
            response_id="resp_direct",
            tool="return_result",
            key="result",
        ),
    ]
    agent, hooks = _watched_agent(calls)
    tags = agent.event_manager.keys()
    agent.event_manager.collapse(tags[0], tags[0], _CELL_SUMMARY)
    agent.event_manager.collapse(tags[1], tags[1], "the text of a direct answer")
    assert [(c.trigger, c.helper_response_id) for c in hooks.compactions] == [
        ("automatic", "resp_cell"),
        ("automatic", "resp_direct"),
    ]


def test_arguments_that_are_not_json_or_not_python_never_break_the_link():
    broken = _cell_reply("x", response_id="resp_broken")
    broken.response["output"][1]["arguments"] = "{not json"
    unparsable = _cell_reply('summary = """never closed', response_id="resp_unparsable")
    agent, hooks = _watched_agent(
        [broken, unparsable, _summary_reply("a summary", response_id="resp_text")]
    )
    tags = agent.event_manager.keys()
    agent.event_manager.collapse(tags[0], tags[0], "a summary")
    assert [c.helper_response_id for c in hooks.compactions] == ["resp_text"]


def test_applied_and_failed_compactions_carry_the_helper_calls_id_and_usage():
    from nooa.events import SummaryFailed

    applied = _summary_reply("the summary", response_id="resp_ok")
    applied.response["usage"] = {"input_tokens": 900, "output_tokens": 120}
    first = _summary_reply("cut", response_id="resp_cut")
    retry = _summary_reply("also cut", response_id="resp_retry")
    retry.response["usage"] = {"input_tokens": 950, "output_tokens": 4096}
    calls = [applied]
    agent, hooks = _watched_agent(calls)
    tags = agent.event_manager.keys()
    agent.event_manager.collapse(tags[0], tags[0], "the summary")
    calls.extend([first, retry])  # a later attempt, then its retry, both unusable
    agent.event_manager.add(SummaryFailed(reason="length", retried=True, output_tokens=4096))
    ok, failed = hooks.compactions
    assert (ok.outcome, ok.helper_response_id) == ("applied", "resp_ok")
    assert ok.helper_usage == {"input_tokens": 900, "output_tokens": 120}
    # The failed record names the attempt's last answered call, not one already linked.
    assert (failed.outcome, failed.helper_response_id) == ("failed", "resp_retry")
    assert failed.helper_usage == {"input_tokens": 950, "output_tokens": 4096}
    assert failed.failure["output_tokens"] == 4096
    hooks.close()


def test_a_failed_compaction_without_an_answered_call_has_no_helper():
    from nooa.events import SummaryFailed

    agent, hooks = _watched_agent([])
    agent.event_manager.add(SummaryFailed(reason="exception"))
    [failed] = hooks.compactions
    assert (failed.helper_response_id, failed.helper_usage) == (None, None)
    hooks.close()


def test_a_failed_retry_followed_by_an_attempt_with_no_response_does_not_leak_earlier_calls():
    from nooa.events import SummaryFailed

    old_first = _summary_reply("first unusable", response_id="old_first")
    old_first.response["usage"] = {"input_tokens": 500, "output_tokens": 50}
    old_retry = _summary_reply("retry unusable", response_id="old_retry")
    old_retry.response["usage"] = {"input_tokens": 510, "output_tokens": 60}
    calls = [old_first, old_retry]
    agent, hooks = _watched_agent(calls)
    # Attempt A fails after retrying: links old_retry and retires old_first too.
    agent.event_manager.add(SummaryFailed(reason="length", retried=True, output_tokens=60))
    # Attempt B raises before sending a call: must not inherit old_first.
    agent.event_manager.add(SummaryFailed(reason="exception"))
    # Attempt C sends a call that never receives a response: also has no helper.
    calls.append(
        ModelCallRecord(
            invocation_id="root",
            request={"input": []},
            response=None,
            status_code=None,
            purpose="compaction",
        )
    )
    agent.event_manager.add(SummaryFailed(reason="exception"))
    first_fail, second_fail, third_fail = hooks.compactions
    assert (first_fail.helper_response_id, first_fail.helper_usage) == (
        "old_retry",
        {"input_tokens": 510, "output_tokens": 60},
    )
    assert (second_fail.helper_response_id, second_fail.helper_usage) == (None, None)
    assert (third_fail.helper_response_id, third_fail.helper_usage) == (None, None)
    hooks.close()


def test_a_failed_attempt_after_an_applied_retry_does_not_link_the_refused_first_call():
    from nooa.events import SummaryFailed

    refused = _summary_reply("refused", response_id="old_refused")
    refused.response["usage"] = {"input_tokens": 300, "output_tokens": 20}
    applied = _summary_reply("good summary", response_id="old_applied")
    applied.response["usage"] = {"input_tokens": 310, "output_tokens": 40}
    agent, hooks = _watched_agent([refused, applied])
    tags = agent.event_manager.keys()
    agent.event_manager.collapse(tags[0], tags[0], "good summary")
    agent.event_manager.add(SummaryFailed(reason="exception"))
    ok, failed = hooks.compactions
    assert ok.helper_response_id == "old_applied"
    assert (failed.helper_response_id, failed.helper_usage) == (None, None)
    hooks.close()


def test_a_summary_served_by_a_reply_without_an_id_retires_the_earlier_calls():
    from nooa.events import SummaryFailed

    refused = _summary_reply("refused first try", response_id="old_refused")
    refused.response["usage"] = {"input_tokens": 300, "output_tokens": 20}
    agent, hooks = _watched_agent([refused])
    tags = agent.event_manager.keys()
    # The retry that served this summary had no response id, so no call matches it.
    agent.event_manager.collapse(tags[0], tags[0], "summary from a reply without an id")
    # A later attempt fails before sending a call: it must not inherit the refused try.
    agent.event_manager.add(SummaryFailed(reason="exception"))
    ok, failed = hooks.compactions
    assert ok.helper_response_id is None
    assert (failed.helper_response_id, failed.helper_usage) == (None, None)
    hooks.close()


def test_a_failed_state_summary_links_the_call_made_under_the_summarizers_own_call():
    """A state summary's model call runs under the nested ``summarize`` call, while the
    SummaryFailed event is recorded under the caller's invocation."""
    from nooa_bench.gym import _current_invocation

    from nooa.events import SummaryFailed

    reply = _summary_reply("", response_id="resp_state")
    reply.invocation_id = "summarize-call"
    reply.response["usage"] = {"input_tokens": 700, "output_tokens": 0}
    agent, hooks = _watched_agent([reply])
    caller = hooks.before_agent_call(call_id="caller")
    nested = hooks.before_agent_call(call_id="summarize-call", parent_call_id="caller")
    _current_invocation.reset(nested)  # summarize() returned; the caller records the failure
    try:
        agent.event_manager.add(SummaryFailed(reason="empty"))
    finally:
        _current_invocation.reset(caller)
    [failed] = hooks.compactions
    assert (failed.helper_response_id, failed.helper_usage) == (
        "resp_state",
        {"input_tokens": 700, "output_tokens": 0},
    )
    hooks.close()


def test_an_agent_is_watched_once_and_released_on_close():
    agent, hooks = _watched_agent()
    hooks._watch(agent)  # a second call from before_agent_call must not double-subscribe
    tags = agent.event_manager.keys()
    agent.event_manager.collapse(tags[0], tags[0], "one")
    assert len(hooks.compactions) == 1
    hooks.close()
    agent.event_manager.collapse(tags[1], tags[1], "two")
    assert len(hooks.compactions) == 1


def test_a_compaction_helper_call_never_defines_the_terminal_response():
    final = [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}]
    records = [
        _record([{"role": "user", "content": "task"}], final, invocation="root", response_id="r1"),
        _summary_reply("summary", response_id="helper"),
    ]
    _, _, terminal = _terminal(records)
    assert terminal == "r1"


def test_the_conversation_keeps_tool_calls_a_summary_collapsed():
    call = {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{}"}
    result = {"type": "function_call_output", "call_id": "c1", "output": "ran"}
    final = [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}]
    records = [
        _record([{"role": "user", "content": "task"}, call, result], [], invocation="root"),
        # After the collapse the request carries the summary in place of the tool call.
        _record([{"role": "user", "content": "summary of earlier work"}], final, invocation="root"),
    ]
    output_items, conversation, _ = _terminal(records)
    assert [call, result] == conversation[:2] == output_items[:2]
    assert conversation[-1] == final[0]


def _thought(id, text="thinking"):
    return {"type": "reasoning", "id": id, "summary": [{"type": "summary_text", "text": text}]}


def _call(call_id):
    return {"type": "function_call", "call_id": call_id, "name": "shell", "arguments": "{}"}


def _result(call_id):
    return {"type": "function_call_output", "call_id": call_id, "output": "ok"}


_FINAL = [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}]
_TASK = {"role": "user", "content": "task"}


def test_reasoning_before_a_tool_call_is_kept_in_the_stored_record():
    r1 = _thought("rs1")
    records = [
        _record([_TASK], [r1, _call("c1")], invocation="root"),
        _record([_TASK, _call("c1"), _result("c1")], _FINAL, invocation="root"),
    ]
    output_items, conversation, _ = _terminal(records)
    assert output_items[:3] == [r1, _call("c1"), _result("c1")]
    assert conversation[1:4] == [r1, _call("c1"), _result("c1")]


def test_two_tool_calls_after_one_piece_of_reasoning_share_it():
    r1 = _thought("rs1")
    history = [_TASK, _call("c1"), _call("c2"), _result("c1"), _result("c2")]
    records = [
        _record([_TASK], [r1, _call("c1"), _call("c2")], invocation="root"),
        _record(history, _FINAL, invocation="root"),
    ]
    output_items, _, _ = _terminal(records)
    assert output_items[:3] == [r1, _call("c1"), _call("c2")]
    assert output_items.count(r1) == 1


def test_a_tool_call_without_reasoning_gets_none():
    r2 = _thought("rs2")
    records = [
        _record([_TASK], [_call("c1")], invocation="root"),
        _record([_TASK, _call("c1"), _result("c1")], [r2, _call("c2")], invocation="root"),
        _record(
            [_TASK, _call("c1"), _result("c1"), _call("c2"), _result("c2")],
            _FINAL,
            invocation="root",
        ),
    ]
    output_items, _, _ = _terminal(records)
    assert output_items[:5] == [_call("c1"), _result("c1"), r2, _call("c2"), _result("c2")]


def test_reasoning_the_last_request_already_holds_is_not_doubled():
    r1 = _thought("rs1")
    records = [
        _record([_TASK], [r1, _call("c1")], invocation="root"),
        _record([_TASK, r1, _call("c1"), _result("c1")], _FINAL, invocation="root"),
    ]
    output_items, conversation, _ = _terminal(records)
    assert sum(item == r1 for item in output_items) == 1
    assert sum(item == r1 for item in conversation) == 1


def test_replayed_reasoning_carried_only_by_an_earlier_request_is_not_doubled():
    r1 = _thought("rs1")
    records = [
        _record([_TASK], [r1, _call("c1")], invocation="root"),
        _record([_TASK, r1, _call("c1"), _result("c1")], [_call("c2")], invocation="root"),
        # A summary replaced the first exchange in the last request.
        _record([{"role": "user", "content": "summary"}, _call("c2")], _FINAL, invocation="root"),
    ]
    output_items, _, _ = _terminal(records)
    assert sum(item == r1 for item in output_items) == 1
    assert output_items.index(r1) < output_items.index(_call("c1"))


def test_reasoning_survives_a_summary_that_shortened_the_history():
    r1, r2 = _thought("rs1"), _thought("rs2")
    records = [
        _record([_TASK], [r1, _call("c1")], invocation="root"),
        _record([_TASK, _call("c1"), _result("c1")], [r2, _call("c2")], invocation="root"),
        _record(
            [_TASK, _call("c1"), _result("c1"), _call("c2"), _result("c2")],
            [_call("c3")],
            invocation="root",
        ),
        # The summary replaced both exchanges: the last request holds neither call.
        _record([{"role": "user", "content": "summary"}, _call("c3")], _FINAL, invocation="root"),
    ]
    output_items, _, _ = _terminal(records)
    assert output_items[:5] == [r1, _call("c1"), _result("c1"), r2, _call("c2")]


def test_identical_reasoning_without_an_id_is_kept_for_each_call():
    t = {"type": "reasoning", "summary": []}
    records = [
        _record([_TASK], [t, _call("c1")], invocation="root"),
        _record([_TASK, _call("c1"), _result("c1")], [t, _call("c2")], invocation="root"),
        _record(
            [_TASK, _call("c1"), _result("c1"), _call("c2"), _result("c2")],
            _FINAL,
            invocation="root",
        ),
    ]
    output_items, _, _ = _terminal(records)
    assert output_items[:6] == [t, _call("c1"), _result("c1"), t, _call("c2"), _result("c2")]


def test_a_malformed_earlier_response_never_stops_the_record_being_built():
    bad_call = {"type": "function_call", "call_id": ["not", "hashable"], "name": "shell"}
    records = [
        _record([_TASK], [_thought("rs1"), bad_call], invocation="root"),
        ModelCallRecord(
            invocation_id="root",
            request={"input": [_TASK]},
            response={"id": "r2", "output": "not a list"},
            status_code=200,
        ),
        _record([_TASK], _FINAL, invocation="root"),
    ]
    records.insert(
        1,
        ModelCallRecord(
            invocation_id="root", request={"input": [_TASK]}, response=[{"x": 1}], status_code=200
        ),
    )
    output_items, _, terminal = _terminal(records)
    assert output_items == _FINAL
    assert terminal == "resp"


def test_reasoning_with_no_tool_call_after_it_is_not_invented_into_the_history():
    records = [
        _record([_TASK], [_thought("rs1")], invocation="root"),
        _record([_TASK], _FINAL, invocation="root"),
    ]
    output_items, _, _ = _terminal(records)
    assert output_items == _FINAL


def test_a_childs_reasoning_never_enters_the_roots_record():
    kid = _thought("kid")
    records = [
        _record([_TASK], [_call("c1")], invocation="root"),
        _record([{"role": "user", "content": "sub"}], [kid, _call("k1")], invocation="child"),
        _record([_TASK, _call("c1"), _result("c1")], _FINAL, invocation="root"),
    ]
    output_items, _, _ = _terminal(records)
    assert kid not in output_items


def test_episode_json_round_trip_keeps_compactions():
    from nooa_bench.gym import CompactionRecord

    episode = GymEpisode(
        output_items=[],
        conversation=[],
        model_calls=[_summary_reply("summary", response_id="helper")],
        tool_calls=[],
        return_value=None,
        stop_reason="completed",
        compactions=[CompactionRecord("root", "automatic", "summary", ["1", "2"], 1.0, "helper")],
    )
    restored = GymEpisode.from_json(episode.to_json())
    assert restored == episode
    assert restored.model_calls[0].purpose == "compaction"
    # A result written by a worker that predates compaction records still loads.
    legacy = json.loads(episode.to_json())
    del legacy["compactions"]
    assert GymEpisode.from_json(json.dumps(legacy)).compactions == []


async def test_tool_loop_announces_each_turn():
    llm = fake_llm(_tool_turn("shell", command="ls"), "done")
    agent = Counter(llm=llm)
    turns: list[int] = []
    agent.event_manager.on("BeforeTurn", lambda event: turns.append(event.turn_number))
    assert await agent.solve("task") == "done"
    assert turns == [1, 2]


def test_a_cells_tool_output_is_what_the_model_was_shown():
    from nooa_bench.gym import _with_cell_outputs

    call = {"type": "function_call", "call_id": "c1", "name": "python_cell", "arguments": "{}"}
    accepted = {"type": "function_call_output", "call_id": "c1", "output": "status: accepted"}
    shown = {
        "role": "user",
        "content": [{"type": "input_text", "text": "PythonOutput(tool_call_id='c1', stdout='4')"}],
    }
    other = {"type": "function_call_output", "call_id": "c2", "output": "plain tool result"}
    history = _with_cell_outputs([call, accepted, other], [call, accepted, shown, other])
    assert history[1]["output"] == "PythonOutput(tool_call_id='c1', stdout='4')"
    assert history[2] == other  # a tool that reports its result directly is untouched


def test_return_result_is_not_recorded_as_a_tool_call():
    from nooa_bench.gym import _ToolHooks

    records: list[ToolCallRecord] = []
    hooks = _ToolHooks(records)
    assert (
        hooks.before_tool_execution(tool_name="return_result", arguments={}, execution_id="x")
        is None
    )
    hooks.after_tool_execution(context=None, result="value", exception=None)
    assert records == []


def test_a_result_without_requests_keeps_everything_else():
    history = [{"role": "user", "content": "x" * 10_000}]
    episode = GymEpisode(
        output_items=[],
        conversation=[],
        model_calls=[_record(history, [], response_id=f"r{index}") for index in range(20)],
        tool_calls=[],
        return_value=None,
        stop_reason="completed",
    )
    full, slim = episode.to_json(), episode.to_json(requests=False)
    assert len(slim) < len(full) / 50
    restored = GymEpisode.from_json(slim)
    assert [call.request for call in restored.model_calls] == [{}] * 20
    assert [call.response for call in restored.model_calls] == [
        c.response for c in episode.model_calls
    ]
    assert episode.model_calls[0].request == {
        "input": history
    }  # the episode in memory is untouched


# --- MCP servers granted to a rollout -----------------------------------------------------------

_NAMED_MCP_SERVER = """
import sys

from mcp.server.mcpserver import MCPServer

app = MCPServer(sys.argv[2], log_level="WARNING")


@app.tool()
def lookup(key: str) -> str:
    # The same tool name on every server: the server's name tells them apart.
    return f"{sys.argv[2]} has {key}"


app.run(transport="streamable-http", host="127.0.0.1", port=int(sys.argv[1]))
"""


# An MCP server over stdio that counts the calls one process has answered.
_COUNTING_STDIO_SERVER = """
import os

from mcp.server.mcpserver import MCPServer

app = MCPServer("counter", log_level="WARNING")
calls = 0


@app.tool()
def count(label: str) -> str:
    global calls
    calls += 1
    return f"{label} {calls} {os.environ.get('COUNTER_GREETING', '')}".strip()


app.run(transport="stdio")
"""


@pytest.fixture
def stdio_grant(tmp_path):
    """A grant for an MCP server the worker starts itself and talks to over its standard streams."""
    script = tmp_path / "counting_mcp_server.py"
    script.write_text(_COUNTING_STDIO_SERVER, encoding="utf-8")
    return {"command": sys.executable, "args": [str(script)], "env": {"COUNTER_GREETING": "hello"}}


async def test_a_granted_stdio_mcp_server_is_started_and_keeps_one_session(stdio_grant):
    from nooa.mcp import close_tool

    servers = await connect_mcp_servers({"task-counter": stdio_grant})
    try:
        counter = servers["task_counter"]
        # One process answers both calls: the session is held, not opened for each call.
        assert _text(await counter.count(label="a")) == "a 1 hello"
        assert _text(await counter.count(label="b")) == "b 2 hello"
    finally:
        await close_tool(servers["task_counter"])


@pytest.mark.parametrize(
    ("grant", "message"),
    [
        ({"command": "x", "url": "http://127.0.0.1:1/mcp"}, "not both"),
        ({"command": "x", "transport": "sse"}, "transport 'stdio'"),
        ({"command": ""}, "'command' must be a non-empty string"),
        ({"command": "x", "args": "--flag"}, "'args' must be a list of strings"),
        ({"command": "x", "env": {"TOKEN": 1}}, "'env' must map strings to strings"),
    ],
)
async def test_a_malformed_stdio_grant_is_refused_without_quoting_its_values(grant, message):
    with pytest.raises(ValueError, match=message) as raised:
        await connect_mcp_servers({"task-counter": grant})
    assert "http://127.0.0.1" not in str(raised.value) and "--flag" not in str(raised.value)


async def test_a_malformed_grant_is_refused_before_any_server_is_connected(
    monkeypatch, stdio_grant
):
    """A refused grant after a good one must not leave the good one's server running."""
    from nooa.mcp import MCPManager

    started = []

    async def create_stdio_server(name, command, **kwargs):
        started.append(name)
        raise AssertionError("no server may be started when a later grant is refused")

    monkeypatch.setattr(MCPManager, "create_stdio_server", create_stdio_server)
    with pytest.raises(ValueError, match="'command' must be a non-empty string"):
        await connect_mcp_servers({"good": stdio_grant, "bad": {"command": ""}})
    assert started == []


async def test_a_stdio_mcp_server_that_does_not_start_fails_only_when_required(tmp_path):
    missing = str(tmp_path / "no-such-command")
    assert await connect_mcp_servers({"gone": {"command": missing, "required": False}}) == {}
    with pytest.raises(RuntimeError, match="required MCP server 'gone'") as raised:
        await connect_mcp_servers({"gone": {"command": missing}})
    assert missing not in str(raised.value)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def mcp_urls(tmp_path, monkeypatch):
    """Two real MCP servers, ``docs`` and ``issue-tracker``, each offering ``lookup``."""
    import subprocess
    import time

    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    script = tmp_path / "named_mcp_server.py"
    script.write_text(_NAMED_MCP_SERVER, encoding="utf-8")
    processes, urls = [], {}
    for name in ("docs", "issue-tracker"):
        port = _free_port()
        processes.append(subprocess.Popen([sys.executable, str(script), str(port), name]))
        urls[name] = f"http://127.0.0.1:{port}/mcp"
        deadline = time.monotonic() + 20
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                assert time.monotonic() < deadline, "the MCP test server did not start"
                time.sleep(0.05)
    yield urls
    for process in processes:
        process.kill()
        process.wait()


def _shell_agent(llm=None) -> ShellAgent:
    return FakeShell(llm=llm or fake_llm(), run_command=lambda c: asyncio.sleep(0, result="x"))


def _text(reply) -> str:
    return reply.get("result", reply) if isinstance(reply, dict) else reply


async def test_granted_mcp_servers_are_known_by_their_own_names(mcp_urls):
    servers = await connect_mcp_servers({name: {"url": url} for name, url in mcp_urls.items()})
    assert sorted(servers) == ["docs", "issue_tracker"]  # '-' cannot be in an attribute name
    agent = _shell_agent()
    bind_mcp_servers(agent, servers)
    assert _text(await agent.docs.lookup(key="k")) == "docs has k"
    assert _text(await agent.issue_tracker.lookup(key="k")) == "issue-tracker has k"
    # A tool-calling loop gets the same tools as functions; the server's name keeps them apart.
    assert [tool.name for tool in agent.extra_tools] == [
        "mcp__docs__lookup",
        "mcp__issue_tracker__lookup",
    ]


async def test_a_granted_mcp_server_never_falls_back_to_this_process_s_oauth_cache(
    mcp_urls, monkeypatch
):
    """A 401 on a grant is reported. It is not retried with a token of another principal."""
    from nooa.mcp import AuthorizedHTTPClient, FileTokenStorage

    def never(*args, **kwargs):
        raise AssertionError("the OAuth cache was consulted for a Gym grant")

    monkeypatch.setattr(FileTokenStorage, "__init__", never)
    servers = await connect_mcp_servers({"docs": {"url": mcp_urls["docs"]}})
    # Built with `use_oauth_cache=False`: no OAuth provider, and no refresh hook either.
    tool = servers["docs"]
    assert not isinstance(tool._client, AuthorizedHTTPClient)
    assert getattr(tool._client, "_auth", None) is None
    assert tool._session_owner._refresh is None


async def test_a_tool_loop_calls_a_granted_mcp_tool(mcp_urls):
    llm = fake_llm(_tool_turn("mcp__docs__lookup", key="spec"), "done")
    agent = _shell_agent(llm)
    bind_mcp_servers(agent, await connect_mcp_servers({"docs": {"url": mcp_urls["docs"]}}))
    assert await agent.solve("task") == "done"
    [event] = list(agent.events.query(type="ToolCallEvent"))
    assert "docs has spec" in str(event.result.content)


async def test_bench_agent_gets_granted_mcp_servers_on_the_agent_that_runs_the_code(
    mcp_urls, tmp_path
):
    from nooa_bench.gym import BenchAgentHarness

    from nooa.mcp import release_tool

    setup = TaskSetup(
        workdir=str(tmp_path),
        mcp_servers={"docs": {"url": mcp_urls["docs"]}},
        _connect=connect_mcp_servers,
    )
    harness = BenchAgentHarness(fake_llm(), setup)
    try:
        assert setup.connected_mcp_servers == {}  # connected when the turn starts
        with pytest.raises(Exception, match="no scripted reply"):
            await harness.solve("anything")
        servers = setup.connected_mcp_servers
        # The model's code runs on the inner agent, so the server has to be there.
        assert harness.agent.docs is servers["docs"]
        assert not hasattr(harness, "docs")
    finally:
        await harness.close()
        for server in setup.connected_mcp_servers.values():
            release_tool(server)


async def test_an_in_process_episode_does_not_turn_on_process_wide_exports(tmp_path, monkeypatch):
    """A server that runs episodes in its own process must not have one episode's ATIF or trace
    settings stay on for the next: those are process-wide in NOOA."""
    from nooa_bench import gym_worker

    turned_on: list[dict] = []
    monkeypatch.setattr(
        gym_worker, "_enable_artifacts", lambda payload: turned_on.append(payload) or {}
    )
    log: list[dict] = []
    server, task, port = await _serve(_final_message_app(log))

    def payload(name: str) -> dict:
        return {
            "task": "say hi",
            "agent": "nooa_bench.gym:ShellAgent",
            "model_url": f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            "workdir": str(tmp_path),
            "artifacts_dir": str(tmp_path / name),
            "atif": True,
            "trace_jsonl": True,
        }

    try:
        # A caller of run_payload has not said that the process is one episode, so the
        # exports stay off. Two in a row.
        first = await gym_worker.run_payload(
            payload("a"), tmp_path / "a.json", handle_sigterm=False
        )
        reused = payload("b") | {"cookies": {"session": "caller"}}
        second = await gym_worker.run_payload(reused, tmp_path / "b.json", handle_sigterm=False)
    finally:
        server.should_exit = True
        await task
    for episode in (first, second):
        assert episode.stop_reason == "completed", episode.error
        assert "process-wide" in episode.runtime["artifacts_skipped"]
    assert turned_on == [] and not (tmp_path / "a").exists() and not (tmp_path / "b").exists()
    # The caller's payload is not written to: its cookie mapping is as it was handed over.
    assert reused["cookies"] == {"session": "caller"}


async def test_a_name_shared_by_an_mcp_tool_and_a_task_tool_is_refused(mcp_urls):
    from nooa_bench.gym import bind_gym_tools

    servers = await connect_mcp_servers({"docs": {"url": mcp_urls["docs"]}})

    def clash() -> TaskTool:
        return TaskTool(name="mcp__docs__lookup", description="same name", callable=lambda: "x")

    # The worker's order: the task's tools first, then the MCP grants.
    agent = _shell_agent()
    bind_gym_tools(agent, [clash()])
    with pytest.raises(ValueError, match="a tool of that name exists"):
        bind_mcp_servers(agent, servers)
    # And the other order.
    agent = _shell_agent()
    bind_mcp_servers(agent, servers)
    with pytest.raises(ValueError, match="a tool of that name exists"):
        bind_gym_tools(agent, [clash()])


async def test_a_policy_harness_refuses_mcp_grants_before_anything_is_connected(
    tmp_path, monkeypatch
):
    from nooa_bench import gym_worker

    async def never(grants):
        raise AssertionError("an MCP grant was connected before the refusal")

    monkeypatch.setattr(gym_worker, "connect_mcp_servers", never)
    monkeypatch.setattr(gym_worker, "_import", lambda path: PolicyOnlyAgent)
    with pytest.raises(ValueError, match="does not take MCP servers"):
        await gym_worker.run_payload(
            {
                "task": "x",
                "agent": "test_gym:PolicyOnlyAgent",
                "model_url": "http://127.0.0.1:1/v1",
                "workdir": str(tmp_path),
                "mcp_servers": {"docs": {"url": "http://127.0.0.1:1/mcp"}},
            },
            tmp_path / "result.json",
            handle_sigterm=False,
        )


class PolicyOnlyAgent(ShellAgent):
    """Probe: a harness that runs under a benchmark policy and takes no MCP servers."""

    benchmark_policy_required = True


class PolicyHarnessWithoutToolAdmission:
    """Probe: a harness under a policy that does not say its policy accounts for task tools."""

    harness_protocol = 1
    benchmark_policy_required = True
    built: list = []

    def __init__(self, llm, setup, **settings):
        type(self).built.append(setup.tools)
        self.benchmark_guard = None

    def benchmark_policy_receipt(self):
        return {}

    async def solve(self, task, attachments=None):
        return "unused"

    async def close(self):
        pass


async def test_a_policy_harness_must_opt_in_before_it_is_handed_the_tasks_tools(
    tmp_path, monkeypatch
):
    """The tools are callable grants. A policy harness that has not declared that its policy
    accounts for them is refused before it is built, so it never holds a callable."""
    from nooa_bench import gym_worker

    PolicyHarnessWithoutToolAdmission.built.clear()
    monkeypatch.setattr(gym_worker, "_import", lambda path: PolicyHarnessWithoutToolAdmission)
    output = tmp_path / "result.json"
    with pytest.raises(ValueError, match="does not take Gym tools"):
        await gym_worker.run_payload(
            {
                "task": "x",
                "agent": "test_gym:PolicyHarnessWithoutToolAdmission",
                "model_url": "http://127.0.0.1:1/v1",
                "workdir": str(tmp_path),
                "tools": [{"type": "function", "name": "wait", "description": "Wait."}],
                "tool_access": {"base_url": "http://127.0.0.1:1", "headers": {}, "cookies": {}},
            },
            output,
            handle_sigterm=False,
        )
    assert PolicyHarnessWithoutToolAdmission.built == [] and not output.exists()


class PolicyAgentTakingGrants(PolicyOnlyAgent):
    """Probe: a plain agent class under a policy that takes the grants and connects them itself."""

    received: list[dict] = []

    def __init__(self, llm, mcp_servers=None, **kwargs):
        super().__init__(llm, **kwargs)
        type(self).received.append(dict(mcp_servers or {}))


async def test_a_policy_agent_that_takes_the_grants_itself_is_not_refused_for_them(
    tmp_path, monkeypatch
):
    """The worker connects nothing under a policy, and it does not stand in the way of an agent
    that names ``mcp_servers`` and connects the grants where its policy sees them."""
    from nooa_bench import gym_worker

    connector_calls: list = []

    async def connector(grants):
        connector_calls.append(grants)
        return {}

    grants = {"docs": {"url": "http://127.0.0.1:1/mcp"}}
    PolicyAgentTakingGrants.received.clear()
    monkeypatch.setattr(gym_worker, "connect_mcp_servers", connector)
    monkeypatch.setattr(gym_worker, "_import", lambda path: PolicyAgentTakingGrants)
    try:
        await gym_worker.run_payload(
            {
                "task": "x",
                "agent": "test_gym:PolicyAgentTakingGrants",
                "model_url": "http://127.0.0.1:1/v1",
                "workdir": str(tmp_path),
                "mcp_servers": grants,
            },
            tmp_path / "result.json",
            handle_sigterm=False,
        )
    except Exception:
        pass  # the probe has no policy guard, so the run ends for that reason once it is built
    # The constructor was reached and received the grants as supplied; the worker connected none.
    assert PolicyAgentTakingGrants.received == [grants]
    assert connector_calls == []


async def test_mcp_server_names_that_collide_are_refused(mcp_urls):
    url = mcp_urls["docs"]
    with pytest.raises(ValueError, match="would both be self.a_b"):
        await connect_mcp_servers({"a-b": {"url": url}, "a_b": {"url": url}})
    with pytest.raises(ValueError, match="invalid MCP server name"):
        await connect_mcp_servers({"1docs": {"url": url}})
    with pytest.raises(ValueError, match="Python keyword"):
        await connect_mcp_servers({"class": {"url": url}})
    with pytest.raises(ValueError, match="must not contain '__'"):
        await connect_mcp_servers({"a__b": {"url": url}})
    long = await connect_mcp_servers({"s" * 60: {"url": url}})
    with pytest.raises(ValueError, match="longer than 64 characters"):
        bind_mcp_servers(_shell_agent(), long)
    # The agent's own members are not shadowed either.
    servers = await connect_mcp_servers({"shell": {"url": url}})
    with pytest.raises(ValueError, match="the agent already defines it"):
        bind_mcp_servers(_shell_agent(), servers)


async def test_an_mcp_server_that_does_not_connect_fails_only_when_required():
    dead = f"http://127.0.0.1:{_free_port()}/mcp?token=secret"
    assert await connect_mcp_servers({"gone": {"url": dead, "required": False}}) == {}
    with pytest.raises(RuntimeError, match="required MCP server 'gone'") as raised:
        await connect_mcp_servers({"gone": {"url": dead}})
    assert "secret" not in str(raised.value)  # the URL may carry a credential


class GrantReporter:
    """Probe harness: its agent has its own way to take MCP servers, so it takes the grants
    from its set-up, unconnected, and says that it handed them on."""

    harness_protocol = 1

    def __init__(self, llm, setup):
        self.agent = ShellAgent(llm, workdir=setup.workdir)
        self.granted = {name: dict(grant) for name, grant in setup.mcp_servers.items()}
        for name in self.granted:
            setup.report_used("mcp_server", name, "given", detail="to the agent, which connects it")

    async def solve(self, task, attachments=None):
        await self.agent.solve(task)
        return json.dumps(self.granted)

    async def close(self):
        await self.agent.aclose()


class IgnoringHarness:
    """A bad harness: it takes the set-up and uses nothing of it."""

    harness_protocol = 1

    def __init__(self, llm, setup):
        self.agent = ShellAgent(llm, workdir=setup.workdir)

    async def solve(self, task, attachments=None):
        return await self.agent.solve(task)

    async def close(self):
        await self.agent.aclose()


class ServerReporter(ShellAgent):
    """Probe: answers with what the worker bound for an agent that takes no ``mcp_servers``."""

    async def report(self, task: str) -> str:
        await self.solve(task)
        return _text(await self.docs.lookup(key="worker"))


async def test_worker_hands_mcp_grants_to_an_agent_that_takes_them(tmp_path):
    grants = {"docs": {"url": "http://127.0.0.1:1/mcp", "required": True}}
    episode, _ = await _completed_worker(tmp_path, "test_gym:GrantReporter", mcp_servers=grants)
    assert episode.stop_reason == "completed", episode.error
    assert json.loads(episode.return_value) == grants
    assert [
        e["outcome"]
        for e in json.loads(episode.runtime["setup"])
        if (e["step"], e["item"]) == ("mcp_server", "docs")
    ] == ["given"]


async def test_a_harness_that_ignores_a_required_grant_fails_the_rollout(tmp_path):
    """A grant that nobody connected is a different task: the result is an error that names it,
    not a completed run with one line missing from the set-up report."""
    grants = {
        "docs": {"url": "http://127.0.0.1:1/mcp"},
        "extra": {"url": "http://127.0.0.1:1/mcp", "required": False},
    }
    episode, _ = await _completed_worker(tmp_path, "test_gym:IgnoringHarness", mcp_servers=grants)
    assert episode.stop_reason == "error" and episode.return_value is None
    assert "the required MCP server 'docs' was not connected" in episode.error
    assert "extra" not in episode.error  # an optional grant may go unused


async def test_worker_connects_mcp_grants_for_an_agent_that_does_not(tmp_path, mcp_urls):
    episode, log = await _completed_worker(
        tmp_path,
        "test_gym:ServerReporter",
        turn_method="report",
        mcp_servers={"docs": {"url": mcp_urls["docs"]}},
    )
    assert episode.return_value == "docs has worker"
    assert {t["name"] for t in log[0]["body"]["tools"]} == {"shell", "mcp__docs__lookup"}


async def test_the_worker_closes_the_mcp_servers_it_connected(tmp_path, mcp_urls, monkeypatch):
    """A granted tool keeps a session open for its calls. A caller that runs several episodes in
    one process must not collect them: the worker closes them when the episode ends."""
    from nooa_bench import gym_worker

    import nooa.mcp

    released: list[str] = []
    release = nooa.mcp.release_tool

    def recording_release(tool):
        released.append(tool._server_name)
        release(tool)

    monkeypatch.setattr(nooa.mcp, "release_tool", recording_release)
    monkeypatch.setattr(gym_worker, "_import", lambda name: ServerReporter)
    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))
    try:
        episode = await gym_worker.run_payload(
            {
                "task": "say hi",
                "agent": "test_gym:ServerReporter",
                "turn_method": "report",
                "model_url": f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
                "workdir": str(tmp_path),
                "mcp_servers": {"docs": {"url": mcp_urls["docs"]}},
            },
            tmp_path / "result.json",
            handle_sigterm=False,
        )
    finally:
        server.should_exit = True
        await task
    assert episode.return_value == "docs has worker"
    assert released == ["docs"]


async def test_a_failed_required_grant_releases_the_servers_already_connected(
    mcp_urls, monkeypatch
):
    import nooa.mcp

    released: list[str] = []
    release = nooa.mcp.release_tool

    def recording_release(tool):
        released.append(tool._server_name)
        release(tool)

    monkeypatch.setattr(nooa.mcp, "release_tool", recording_release)
    dead = f"http://127.0.0.1:{_free_port()}/mcp"
    with pytest.raises(RuntimeError, match="required MCP server 'gone'"):
        await connect_mcp_servers({"docs": {"url": mcp_urls["docs"]}, "gone": {"url": dead}})
    assert released == ["docs"]


async def test_a_stop_while_a_grant_connects_releases_the_servers_already_connected(
    mcp_urls, monkeypatch
):
    """The caller of a cancelled connection receives no servers, so nobody else can close them."""
    import nooa.mcp

    released: list[str] = []
    release = nooa.mcp.release_tool

    def recording_release(tool):
        released.append(tool._server_name)
        release(tool)

    create = nooa.mcp.MCPManager.create_url_server

    async def stopped_at_the_second(name, *args, **kwargs):
        if name == "slow":
            raise asyncio.CancelledError
        return await create(name, *args, **kwargs)

    monkeypatch.setattr(nooa.mcp, "release_tool", recording_release)
    monkeypatch.setattr(nooa.mcp.MCPManager, "create_url_server", stopped_at_the_second)
    with pytest.raises(asyncio.CancelledError):
        await connect_mcp_servers(
            {"docs": {"url": mcp_urls["docs"]}, "slow": {"url": mcp_urls["docs"]}}
        )
    assert released == ["docs"]


async def test_tools_offered_without_the_access_to_call_them_are_refused(tmp_path):
    """Without ``tool_access`` the tools cannot be called. Running the task without them would
    be a different task, so the worker refuses it for every agent, before any model call."""
    from nooa_bench import gym_worker

    output = tmp_path / "result.json"
    with pytest.raises(ValueError, match="without tool_access"):
        await gym_worker.run_payload(
            {
                "task": "use the tool",
                "agent": "nooa_bench.gym:ShellAgent",
                "model_url": "http://127.0.0.1:1/v1",
                "workdir": str(tmp_path),
                "tools": [{"type": "function", "name": "wait", "description": "Wait."}],
            },
            output,
            handle_sigterm=False,
        )
    assert not output.exists()


# --- media the task itself carries ---------------------------------------------------------------

_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360f8cfc0f01f00050001ff8d4d9d0000000049454e44ae426082"
)


def _task_image(tmp_path, name="issue.png"):
    path = tmp_path / name
    path.write_bytes(_PNG)
    return {"path": str(path), "media_type": "image/png"}


def _image_parts(body: dict) -> list[dict]:
    return [
        part
        for item in body["input"]
        if isinstance(item.get("content"), list)
        for part in item["content"]
        if part.get("type") == "input_image"
    ]


@pytest.mark.parametrize("media_inputs", [("image",), ()], ids=["model-takes-images", "text-only"])
async def test_a_tasks_images_are_in_the_first_request_with_the_task(tmp_path, media_inputs):
    from nooa_bench.gym import load_task_media

    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))
    images = load_task_media([_task_image(tmp_path), _task_image(tmp_path, "second.png")])
    try:
        episode = await run_gym_episode(
            lambda llm, tools: FakeShell(
                llm=llm, run_command=lambda c: asyncio.sleep(0, result="ok")
            ),
            lambda agent: agent.solve("What does the screenshot show?", attachments=images),
            model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
            media_inputs=media_inputs,
        )
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason == "completed", episode.error
    first = log[0]["body"]
    text = json.dumps(first["input"])
    assert "What does the screenshot show?" in text and "2 attached to this message" in text
    if media_inputs:
        assert len(_image_parts(first)) == 2
        assert all(
            part["image_url"].startswith("data:image/png;base64,") for part in _image_parts(first)
        )
    else:
        # A model that takes no images is told that two were left out; it is never sent them.
        assert _image_parts(first) == [] and text.lower().count("image") >= 2


async def test_a_task_without_images_reads_as_it_did_before(tmp_path):
    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))
    try:
        await run_gym_episode(
            lambda llm, tools: FakeShell(
                llm=llm, run_command=lambda c: asyncio.sleep(0, result="ok")
            ),
            lambda agent: agent.solve("say hi"),
            model_url=f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
        )
    finally:
        server.should_exit = True
        await task
    # Only the task's own items: the system prompt is also in ``input`` and names
    # the ``attachments`` parameter of ``solve``.
    user_items = [item for item in log[0]["body"]["input"] if item.get("role") == "user"]
    assert user_items and "attachments" not in json.dumps(user_items)


def test_task_media_over_the_size_bound_is_refused_before_it_is_read(tmp_path, monkeypatch):
    from nooa_bench import gym as gym_module
    from nooa_bench.gym import load_task_media

    from nooa.media import Image

    monkeypatch.setattr(gym_module, "MAX_TASK_MEDIA_BYTES", 10)
    monkeypatch.setattr(Image, "from_file", lambda path: pytest.fail("the file was read"))
    with pytest.raises(ValueError, match="at most 10 are accepted"):
        load_task_media([_task_image(tmp_path)])


def test_task_media_that_is_not_an_image_is_refused(tmp_path):
    from nooa_bench.gym import load_task_media

    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\\x00")
    with pytest.raises(ValueError, match="only images are supported"):
        load_task_media([{"path": str(clip), "media_type": "video/mp4"}])


class NoAttachmentsAgent(ShellAgent):
    """Probe: an entry point from before tasks could carry media."""

    async def old(self, task: str) -> str:
        return await self.solve(task)


async def test_worker_gives_the_tasks_images_to_the_agent(tmp_path):
    episode, log = await _completed_worker(
        tmp_path,
        "nooa_bench.gym:ShellAgent",
        media_inputs=["image"],
        task_media=[_task_image(tmp_path)],
    )
    assert episode.stop_reason == "completed", episode.error
    assert len(_image_parts(log[0]["body"])) == 1


async def test_worker_refuses_a_task_with_images_for_a_run_that_declares_no_image_input(tmp_path):
    from nooa_bench import gym_worker

    for media_inputs in ([], None, ["pdf"]):
        with pytest.raises(ValueError, match="media_inputs does not list 'image'"):
            await gym_worker.run_payload(
                {
                    "task": "What does the screenshot show?",
                    "agent": "nooa_bench.gym:ShellAgent",
                    "model_url": "http://127.0.0.1:1/v1",
                    "workdir": str(tmp_path),
                    "task_media": [_task_image(tmp_path)],
                    "media_inputs": media_inputs,
                },
                tmp_path / "result.json",
                handle_sigterm=False,
            )
    assert not (tmp_path / "result.json").exists()


class DiscardProbe(ShellAgent):
    """Probe: records that the worker closed it, so it could take down what it set up."""

    discarded: list[str] = []

    async def aclose(self) -> None:
        type(self).discarded.append("discarded")
        await super().aclose()

    async def close(self) -> None:  # for an episode that is given this agent as its harness
        await self.aclose()

    async def old(self, task: str) -> str:
        return "unused"

    async def fail(self, task: str) -> str:
        raise RuntimeError("turn started and failed")


async def test_worker_closes_an_agent_once_after_a_turn_that_failed(tmp_path, monkeypatch):
    from nooa_bench import gym_worker

    DiscardProbe.discarded.clear()
    monkeypatch.setattr(gym_worker, "_import", lambda path: DiscardProbe)
    episode = await gym_worker.run_payload(
        {
            "task": "task",
            "agent": "probe:DiscardProbe",
            "turn_method": "fail",
            "model_url": "http://127.0.0.1:1/v1",
        },
        tmp_path / "result.json",
        handle_sigterm=False,
    )
    assert episode.stop_reason == "error" and "turn started and failed" in (episode.error or "")
    # The host closes a harness once, whether its turn ran, failed or never started.
    assert DiscardProbe.discarded == ["discarded"]


async def test_an_agent_whose_turn_cannot_start_is_closed_so_it_takes_down_what_it_set_up(
    tmp_path, monkeypatch
):
    from nooa_bench import gym_worker

    DiscardProbe.discarded.clear()
    monkeypatch.setattr(gym_worker, "_import", lambda path: DiscardProbe)
    log: list[dict] = []
    server, task, port = await _serve(_final_message_app(log))
    try:
        episode = await gym_worker.run_payload(
            {
                "task": "What does the screenshot show?",
                "agent": "probe:DiscardProbe",
                "turn_method": "old",  # takes no attachments: refused before the turn
                "model_url": f"http://127.0.0.1:{port}/ng-rollout/r1/v1",
                "workdir": str(tmp_path),
                "task_media": [_task_image(tmp_path)],
                "media_inputs": ["image"],
            },
            tmp_path / "result.json",
            handle_sigterm=False,
        )
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason != "completed" and "takes no `attachments`" in (episode.error or "")
    assert DiscardProbe.discarded == ["discarded"] and log == []


async def test_a_harness_whose_turn_fails_before_it_starts_is_closed_once():
    DiscardProbe.discarded.clear()

    async def refused(agent):
        raise ValueError("the turn could not start")

    episode = await run_gym_episode(
        lambda llm, tools: DiscardProbe(llm=llm),
        refused,
        model_url="http://127.0.0.1:1/v1",
    )
    assert episode.stop_reason != "completed" and "could not start" in (episode.error or "")
    assert DiscardProbe.discarded == ["discarded"]


async def test_worker_refuses_a_task_with_images_for_an_agent_that_cannot_take_them(tmp_path):
    log: list[dict] = []
    server, task, port = await _serve(_responses_app(log))
    process, result = await _worker(
        tmp_path,
        port,
        "test_gym:NoAttachmentsAgent",
        payload_extra={
            "turn_method": "old",
            "task_media": [_task_image(tmp_path)],
            "media_inputs": ["image"],
        },
    )
    try:
        async with asyncio.timeout(60):
            await process.wait()
    finally:
        server.should_exit = True
        await task
    episode = GymEpisode.from_json(result.read_text())
    assert episode.stop_reason != "completed" and "takes no `attachments`" in (episode.error or "")
    assert log == []  # refused before any model call


# --- BenchAgent through the worker ----------------------------------------------------------------


async def test_bench_agent_harness_returns_the_structured_result_with_its_exact_output(tmp_path):
    from nooa_bench.gym import BenchAgentHarness

    code = (
        "return_result(TaskResult(solution_description='added the two figures', "
        "evidence='both tables agree', how_to_verify='recompute from table 3', "
        "value='<FINAL_ANSWER>42</FINAL_ANSWER>'))"
    )
    llm = fake_llm(_tool_turn("python_cell", code=code))
    harness = BenchAgentHarness(llm, TaskSetup(workdir=str(tmp_path)))
    result = await harness.solve("What is 12 + 30? Finish with <FINAL_ANSWER>value</FINAL_ANSWER>.")
    assert result.value == "<FINAL_ANSWER>42</FINAL_ANSWER>"
    assert result.solution_description == "added the two figures"
    # The task reached the model, whole.
    assert "What is 12 + 30?" in str(request_messages(llm.requests[0].turns))


def _content_parts(message: dict) -> list[dict]:
    """A message's content as parts: a text-only message has one string."""
    content = message.get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return list(content or ())


@pytest.mark.parametrize("media_inputs", [("image",), ()], ids=["model-takes-images", "text-only"])
async def test_bench_agent_harness_shows_the_tasks_images_with_the_task(tmp_path, media_inputs):
    from nooa_bench.gym import BenchAgentHarness, load_task_media

    code = (
        "return_result(TaskResult(solution_description='read it', evidence='the picture', "
        "how_to_verify='look again', value='KIWI'))"
    )
    media = {"image/*": MediaSupport(url=True)} if "image" in media_inputs else {}
    llm = fake_llm(
        _tool_turn("python_cell", code=code),
        capabilities=Capabilities(tools=True, media_input=media),
    )
    harness = BenchAgentHarness(llm, TaskSetup(workdir=str(tmp_path)))
    images = load_task_media([_task_image(tmp_path)])
    result = await harness.solve("What does the picture say?", attachments=images)
    assert result.value == "KIWI"
    # The first cell prints the inputs and shows the image: one message holds its output.
    shown = [
        _content_parts(message)
        for message in request_messages(llm.requests[0].turns)
        if any("supplied_context" in part.get("text", "") for part in _content_parts(message))
    ]
    kinds = [part.get("type") for parts in shown for part in parts]
    text = " ".join(part.get("text", "") for parts in shown for part in parts)
    assert "What does the picture say?" in str(request_messages(llm.requests[0].turns))
    if media_inputs:
        assert kinds.count("image_url") == 1
    else:
        assert "image_url" not in kinds and "image/png not shown" in text


def test_bench_agent_without_images_gets_the_same_first_cell_as_before():
    from nooa_bench import bench_agent

    from nooa.strategies.prefill import InspectInputsPrefill

    prefill = bench_agent._SOLVE_STRATEGY.config.prefill
    call = type("Call", (), {})()
    call.method_name, call.param_specs, call.return_type = "_solve_task", {}, None
    call.kwargs = {"description": "fix the bug", "supplied_context": None}
    assert prefill.get_code(call) == InspectInputsPrefill().get_code(call)
    call.kwargs = {"description": "fix the bug", "supplied_context": ["notes", {"a": 1}]}
    assert prefill.get_code(call) == InspectInputsPrefill().get_code(call)


async def test_bench_agent_harness_lets_a_model_failure_through(tmp_path):
    from nooa_bench.gym import BenchAgentHarness

    harness = BenchAgentHarness(fake_llm(), TaskSetup(workdir=str(tmp_path)))
    with pytest.raises(Exception, match="no scripted reply"):
        await harness.solve("anything")


class TaskInformationReporter:
    """Probe harness: answers with what its set-up says about the task, and with its settings."""

    harness_protocol = 1

    def __init__(self, llm, setup, **settings):
        self.agent = ShellAgent(llm, workdir=setup.workdir)
        self.given = {
            "skills_dir": setup.skills_dir,
            "task_metadata": dict(setup.metadata),
            "task_context": dict(setup.context),
            "settings": settings,
        }
        if setup.skills_dir is not None:
            # Stands for binding the task's skills: the host is told which ones.
            setup.report_skill_bindings(
                [
                    {
                        "source_folder": f"{setup.skills_dir}/guide",
                        "declared_name": "guide",
                        "binding": "guide",
                    }
                ]
            )

    async def solve(self, task, attachments=None):
        await self.agent.solve(task)
        return json.dumps(self.given)

    async def close(self):
        await self.agent.aclose()


async def test_worker_hands_the_tasks_information_to_an_agent_that_names_it(tmp_path):
    """What a task says about itself reaches the harness whole, in its set-up, so a new use
    of it is a change in a harness and never in the worker or in Gym."""
    skills = tmp_path / "skills"
    _skill_folder(skills, "guide", "A guide.")
    context = {"skills_dir": str(skills), "something_new": [1, 2]}
    metadata = {"category": "hard", "source": "row 7"}
    episode, _ = await _completed_worker(
        tmp_path,
        "test_gym:TaskInformationReporter",
        task_context=context,
        task_metadata=metadata,
    )
    assert episode.stop_reason == "completed", episode.error
    assert json.loads(episode.return_value) == {
        "skills_dir": str(skills),
        "task_metadata": metadata,
        "task_context": context,
        "settings": {},
    }
    # The result says what the task brought, so a reader sees which rollouts had it.
    assert episode.runtime["task_information"] == "skills_dir,task_context,task_metadata"
    assert json.loads(episode.runtime["task_skill_bindings"]) == [
        {"source_folder": f"{skills}/guide", "declared_name": "guide", "binding": "guide"}
    ]


@pytest.mark.parametrize("fail", [False, True], ids=["completed", "constructor-error"])
async def test_task_information_is_recorded_once_construction_starts(tmp_path, monkeypatch, fail):
    from nooa_bench import gym_worker

    skills = tmp_path / "skills"
    folder = _skill_folder(skills, "guide", "A guide.")
    given = []

    class Harness:
        harness_protocol = 1

        def __init__(self, llm, setup):
            given.append((setup.skills_dir, dict(setup.context)))
            if fail:
                raise ValueError("constructor refused")
            setup.report_skill_bindings(
                [{"source_folder": str(folder), "declared_name": "guide", "binding": "guide"}]
            )

        async def solve(self, task, attachments=None):
            return "ok"

        async def close(self):
            pass

    monkeypatch.setattr(gym_worker, "_import", lambda name: Harness)
    context = {"skills_dir": str(skills)}
    output = tmp_path / "result.json"
    episode = await gym_worker.run_payload(
        {
            "task": "read",
            "agent": "probe:Harness",
            "model_url": "http://127.0.0.1:1/v1",
            "task_context": context,
        },
        output,
        handle_sigterm=False,
    )
    assert given == [(str(skills), context)]
    assert episode.stop_reason == ("error" if fail else "completed"), episode.error
    if fail:
        assert "constructor refused" in episode.error
    assert (
        GymEpisode.from_json(output.read_text()).runtime["task_information"]
        == "skills_dir,task_context"
    )


async def test_a_task_without_information_gives_empty_mappings_and_no_skills_dir(tmp_path):
    episode, _ = await _completed_worker(tmp_path, "test_gym:TaskInformationReporter")
    assert json.loads(episode.return_value) == {
        "skills_dir": None,
        "task_metadata": {},
        "task_context": {},
        "settings": {},
    }
    assert "task_information" not in episode.runtime


async def test_a_plain_agent_runs_a_task_that_says_things_it_does_not_use(tmp_path):
    episode, _ = await _completed_worker(
        tmp_path,
        "test_gym:RenamedTurnAgent",
        turn_method="go",
        task_metadata={"category": "hard"},
        task_context={"mcp_servers": []},
    )
    assert episode.stop_reason == "completed"
    # The result names what the task brought; the set-up report says the metadata was not used.
    assert episode.runtime["task_information"] == "task_context,task_metadata"
    skipped = [e for e in json.loads(episode.runtime["setup"]) if e["outcome"] == "skipped"]
    assert [(e["step"], e["item"]) for e in skipped] == [("task", "metadata")]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            {"task_context": {"skills_dir": "/task/skills"}},
            "the task brings skills .* is a plain agent class",
        ),
        ({"task_context": {"skills_dir": "relative"}}, "skills_dir must be an absolute path"),
        ({"task_context": ["not", "an", "object"]}, "task_context must be an object"),
        ({"task_metadata": "text"}, "task_metadata must be an object"),
        ({"task_context": []}, "task_context must be an object"),
        ({"task_metadata": 0}, "task_metadata must be an object"),
        ({"task_context": ""}, "task_context must be an object"),
        (
            {"agent_kwargs": {"task_metadata": {}}, "task_metadata": {"category": "hard"}},
            "task_metadata is given by the task",
        ),
        (
            {"agent_kwargs": {"skills_dir": "/x"}, "task_context": {"skills_dir": "/task/skills"}},
            "skills_dir is given by the task",
        ),
        ({"agent_kwargs": {"setup": 1}}, "setup is given by the worker"),
        ({"agent_kwargs": {"llm": 1}}, "llm is given by the worker"),
        (
            {"agent_kwargs": {"benchmark_policy_path": "/x"}},
            "benchmark_policy_path is worker-owned",
        ),
        (
            {"agent_kwargs": {"mcp_servers": {}}, "mcp_servers": {"docs": {"url": "http://x/mcp"}}},
            "mcp_servers is given by Gym's grants",
        ),
    ],
)
async def test_task_information_the_worker_cannot_honour_is_refused_before_anything_runs(
    tmp_path, extra, message
):
    """A task that brings skills needs a harness that binds them, as with a task's images:
    without them it would be a different task. And the information comes from the task only."""
    from nooa_bench import gym_worker

    with pytest.raises(ValueError, match=message):
        await gym_worker.run_payload(
            {
                "task": "say hi",
                "agent": "nooa_bench.gym:ShellAgent",
                "model_url": "http://127.0.0.1:1/v1",
                "workdir": str(tmp_path),
                **extra,
            },
            tmp_path / "result.json",
            handle_sigterm=False,
        )
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"turn_method": "go"}, "turn_method must be absent or 'solve'"),
        ({"tool_binding": "test_gym:record_binding"}, "tool_binding must be null"),
    ],
)
async def test_a_harness_is_refused_a_turn_method_or_a_tool_binding(tmp_path, extra, message):
    """Both are options of the default harness, for a plain agent class. A harness has one
    turn, ``solve``, and binds the task's tools itself."""
    from nooa_bench import gym_worker

    payload = {
        "task": "say hi",
        "agent": "nooa_bench.gym:BenchAgentHarness",
        "model_url": "http://127.0.0.1:1/v1",
        "workdir": str(tmp_path),
    }
    with pytest.raises(ValueError, match=message):
        await gym_worker.run_payload(
            payload | extra, tmp_path / "result.json", handle_sigterm=False
        )
    assert not (tmp_path / "result.json").exists()


async def test_a_class_that_claims_the_protocol_and_does_not_fulfil_it_is_refused(
    tmp_path, monkeypatch
):
    from nooa_bench import gym_worker

    class Half:
        harness_protocol = 1

        def __init__(self, llm, setup):
            pass

        async def solve(self, task):
            return task

    monkeypatch.setattr(gym_worker, "_import", lambda name: Half)
    with pytest.raises(ValueError, match="no `close` method") as refusal:
        await gym_worker.run_payload(
            {"task": "x", "agent": "probe:Half", "model_url": "http://127.0.0.1:1/v1"},
            tmp_path / "result.json",
            handle_sigterm=False,
        )
    assert "takes no `attachments`" in str(refusal.value)


def _skill_folder(root, name: str, description: str, body: str = "Do the thing."):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n{body}\n", encoding="utf-8"
    )
    return folder


async def test_bench_agent_harness_puts_the_tasks_skills_on_the_agent(tmp_path):
    """BenchAgent has no skill manager. Its harness loads the task's skills, puts each on the
    agent and names it in the context, so the model finds it without a line in the task text."""
    from nooa_bench.gym import BenchAgentHarness

    from nooa.agentdoc import doc

    skills = tmp_path / "skills"
    _skill_folder(skills, "pdf-forms", "Fill in PDF forms.", body="Use the fill tool.")
    _skill_folder(skills, "charts", "Draw charts.")
    (skills / "notes").mkdir()  # no SKILL.md: not a skill
    llm = fake_llm()
    setup = TaskSetup(workdir=str(tmp_path), skills_dir=str(skills))
    harness = BenchAgentHarness(llm, setup)
    agent = harness.agent
    harness._prepare()  # the turn's first step: what the task brings is bound
    assert sorted(harness._task_skills) == ["charts", "pdf_forms"]
    # The host is told which skills are bound, and under which names.
    assert [(r["declared_name"], r["binding"]) for r in setup.skill_bindings] == [
        ("charts", "charts"),
        ("pdf-forms", "pdf_forms"),
    ]
    assert agent.pdf_forms.description == "Fill in PDF forms."
    assert "Use the fill tool." in doc(agent.pdf_forms)
    block = agent.context_manager["task_skills"]
    text = block.value if hasattr(block, "value") else str(block)
    assert "- self.pdf_forms: Fill in PDF forms." in text
    assert "- self.charts: Draw charts." in text
    with pytest.raises(Exception, match="no scripted reply"):
        await harness.solve("anything")  # the skills' shells are closed when the task ends
    # The model is shown the skills in its first request.
    assert "- self.pdf_forms: Fill in PDF forms." in str(request_messages(llm.requests[0].turns))


@pytest.mark.parametrize("make", ["missing", "empty"])
def test_bench_agent_harness_refuses_a_skills_dir_it_cannot_load(tmp_path, make):
    from nooa_bench.gym import BenchAgentHarness

    skills = tmp_path / "skills"
    if make == "empty":
        skills.mkdir()
    with pytest.raises(ValueError, match="skills_dir"):
        BenchAgentHarness(
            fake_llm(),
            TaskSetup(workdir=str(tmp_path), skills_dir=str(skills)),
        )


async def test_every_task_skill_is_closed_when_closing_one_fails(tmp_path):
    from nooa_bench.gym import BenchAgentHarness

    skills = tmp_path / "skills"
    _skill_folder(skills, "alpha", "First.")
    _skill_folder(skills, "beta", "Second.")
    harness = BenchAgentHarness(
        fake_llm(),
        TaskSetup(workdir=str(tmp_path), skills_dir=str(skills)),
    )
    closed: list[str] = []

    def failing_detach():
        closed.append("alpha")
        raise RuntimeError("alpha did not close")

    async def recording_detach():
        closed.append("beta")

    harness._prepare()  # the turn's first step: what the task brings is bound
    harness._task_skills["alpha"].detach = failing_detach
    harness._task_skills["beta"].detach = recording_detach
    # The turn fails too (the model has no response): its error is the one raised, and the
    # failed close is logged beside it. Both skills are closed all the same.
    with pytest.raises(Exception, match="no scripted reply"):
        await harness.solve("anything")
    assert closed == ["alpha", "beta"]
    await harness.close()  # the turn closed them: nothing is closed twice
    assert closed == ["alpha", "beta"]


async def test_a_failed_bench_turn_keeps_its_error_when_closing_fails_too(
    tmp_path, monkeypatch, caplog
):
    """The turn's failure is what the host sees; a close that fails as well is logged."""
    from nooa_bench.bench_agent import BenchAgent
    from nooa_bench.gym import BenchAgentHarness

    async def failing_turn(self, task, **kwargs):
        raise RuntimeError("the turn failed")

    async def failing_close(self):
        raise OSError("the shell did not close")

    monkeypatch.setattr(BenchAgent, "_solve_task", failing_turn)
    monkeypatch.setattr(BenchAgentHarness, "_release", failing_close)
    with caplog.at_level("WARNING"):
        episode = await run_gym_episode(
            lambda llm, tools: BenchAgentHarness(llm, TaskSetup(workdir=str(tmp_path))),
            lambda harness: harness.solve("anything"),
            model_url="http://example.invalid/v1",
        )
    assert episode.stop_reason == "error" and "the turn failed" in episode.error
    assert "the shell did not close" in caplog.text
    # The episode says that the clean-up is unconfirmed, so a host can tell this stop from a
    # clean one before it grades.
    assert episode.runtime["cleanup_unconfirmed"] == "OSError: the shell did not close"


async def test_the_local_shell_keeps_its_output_within_the_configured_limit(tmp_path):
    """A command that prints far more than the limit costs no more memory than the limit: the
    result keeps the start and the end and says how much was left out."""
    from nooa_bench.gym import _local_shell

    from nooa.config import TruncationConfig, effective

    limit = effective(TruncationConfig).capture.max_shell_output
    text = await _local_shell(
        f"head -c {limit * 20} /dev/zero | tr '\\0' 'x'; echo END", cwd=str(tmp_path), timeout=60
    )
    assert len(text) < limit * 2 and "omitted" in text
    assert text.startswith("xxx") and text.endswith("END\n[exit 0]")


async def test_a_cancellation_during_the_close_lets_the_close_finish_first():
    """The host closes a harness once. A cancellation that arrives while it closes waits for
    the release to finish, and then goes on."""
    from nooa_bench.gym import _close

    steps: list[str] = []
    started = asyncio.Event()

    class Slow:
        async def close(self):
            steps.append("started")
            started.set()
            await asyncio.sleep(0.2)
            steps.append("released")

    closing = asyncio.ensure_future(_close(Slow()))
    await started.wait()
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    assert steps == ["started", "released"]


async def test_a_cancellation_that_arrives_as_the_close_finishes_still_goes_on():
    """The release can finish in the same moment the caller is cancelled. The cancellation is
    not lost for that: the close returns nothing, the caller is still cancelled."""
    from nooa_bench.gym import _close

    released: list[str] = []
    caller: list[asyncio.Task] = []

    class CancelsItsCaller:
        async def close(self):
            await asyncio.sleep(0)
            caller[0].cancel()  # arrives while the release is on its last step
            released.append("released")

    caller.append(asyncio.ensure_future(_close(CancelsItsCaller())))
    with pytest.raises(asyncio.CancelledError):
        await caller[0]
    assert released == ["released"]


async def test_a_bench_agent_harness_whose_turn_never_ran_is_closed_by_close(tmp_path):
    from nooa_bench.gym import BenchAgentHarness

    skills = tmp_path / "skills"
    _skill_folder(skills, "alpha", "First.")
    harness = BenchAgentHarness(
        fake_llm(),
        TaskSetup(workdir=str(tmp_path), skills_dir=str(skills)),
    )
    closed: list[str] = []

    async def recording_detach():
        closed.append("alpha")

    harness._prepare()  # the turn's first step: what the task brings is bound
    harness._task_skills["alpha"].detach = recording_detach
    await harness.close()
    await harness.close()  # safe to call again
    assert closed == ["alpha"]


async def test_a_runs_own_setting_of_such_a_name_is_kept_when_the_task_says_nothing(tmp_path):
    """A run configured before the worker knew these names may use one for a setting of its
    own. It stays a setting as long as no task says anything under that name."""
    episode, _ = await _completed_worker(
        tmp_path,
        "test_gym:TaskInformationReporter",
        agent_kwargs={"skills_dir": "/opt/run-skills", "task_metadata": {"mine": 1}},
    )
    given = json.loads(episode.return_value)
    assert given["settings"] == {"skills_dir": "/opt/run-skills", "task_metadata": {"mine": 1}}
    assert given["skills_dir"] is None and given["task_metadata"] == {}
    assert "task_information" not in episode.runtime


def _granting(servers):
    """A host's way to connect MCP grants that hands out ``servers``, for a TaskSetup."""

    async def connect(grants):
        return {name.replace("-", "_"): servers[name] for name in grants}

    return connect


async def test_a_task_skill_gives_its_name_to_a_tool_gym_grants_under_the_same_name(tmp_path):
    """A granted tool or MCP server keeps its name, and a task skill of the same name moves
    aside, so both stay usable."""
    from nooa_bench.gym import BenchAgentHarness

    from nooa.skill import TextSkill

    skills = tmp_path / "skills"
    _skill_folder(skills, "task-tools", "A skill that happens to be called task-tools.")
    _skill_folder(skills, "docs", "A skill called docs.")
    server = object()
    setup = TaskSetup(
        workdir=str(tmp_path),
        skills_dir=str(skills),
        tools=_two_tools([]),
        mcp_servers={"docs": {"url": "http://docs.invalid/mcp"}},
        _connect=_granting({"docs": server}),
    )
    harness = BenchAgentHarness(fake_llm(), setup)
    with pytest.raises(Exception, match="no scripted reply"):
        await harness.solve("anything")  # the servers are connected when the turn starts
    assert await harness.agent.task_tools.ping() == "pong"
    assert isinstance(harness.agent.skill_task_tools, TextSkill)
    assert harness.agent.docs is server and isinstance(harness.agent.skill_docs, TextSkill)
    assert [(r["declared_name"], r["binding"]) for r in setup.skill_bindings] == [
        ("docs", "skill_docs"),
        ("task-tools", "skill_task_tools"),
    ]
    block = harness.agent.context_manager["task_skills"]
    text = block.value if hasattr(block, "value") else str(block)
    assert "- self.skill_task_tools:" in text and "- self.skill_docs:" in text
    assert "- self.task_tools:" not in text and "- self.docs:" not in text


@pytest.mark.parametrize("order", [("skill_docs", "docs"), ("docs", "skill_docs")])
async def test_a_task_skill_moves_to_a_name_no_grant_holds_whatever_the_order(tmp_path, order):
    """A grant may be called like the name a skill would move to. The skill takes a name that
    none of the grants holds, so every server is bound in either order."""
    from nooa_bench.gym import BenchAgentHarness

    from nooa.skill import TextSkill

    skills = tmp_path / "skills"
    _skill_folder(skills, "docs", "A skill called docs.")
    servers = {name: object() for name in order}
    setup = TaskSetup(
        workdir=str(tmp_path),
        skills_dir=str(skills),
        mcp_servers={name: {"url": f"http://{name}.invalid/mcp"} for name in order},
        _connect=_granting(servers),
    )
    harness = BenchAgentHarness(fake_llm(), setup)
    harness._prepare()  # the turn's first step: what the task brings is bound
    assert isinstance(harness.agent.skill_docs_2, TextSkill)
    assert list(harness._task_skills) == ["skill_docs_2"]
    with pytest.raises(Exception, match="no scripted reply"):
        await harness.solve("anything")
    assert harness.agent.docs is servers["docs"]
    assert harness.agent.skill_docs is servers["skill_docs"]


@pytest.mark.parametrize("agent_kind", ["atom", "bench"])
async def test_task_skill_binding_parity_and_runtime(tmp_path, monkeypatch, agent_kind):
    from nooa_bench.gym import BenchAgentHarness

    from nooa.agentdoc import doc
    from nooa.skill import Skill

    monkeypatch.setattr("nooa.agent._auto_tracing_attempted", True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    skills = tmp_path / "task-skills"
    declared = ["llm", "task-tools", "docs", "two-words", "two_words", "skill-docs"]
    expected = [
        "skill_llm",
        "skill_task_tools",
        "skill_docs_2",
        "two_words",
        "skill_two_words",
        "skill_docs",
    ]
    folders = []
    for index, name in enumerate(declared):
        folder = skills / str(index)
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Guide {index}\n---\nRead guide {index}."
        )
        folders.append(folder)
    server = object()

    def check(agent):
        # The task's tools and the granted server keep their names; the skills moved aside.
        assert (
            isinstance(agent.task_tools, Skill) and type(agent.task_tools).__name__ == "TaskTools"
        )
        assert agent.docs is server
        for i, attr in enumerate(expected):
            assert f"Read guide {i}." in doc(getattr(agent, attr))
            assert attr in str(agent.context_manager["task_skills"])
            if agent_kind == "atom":
                assert attr in agent.skills.search(f"Guide {i}")
                assert f"Read guide {i}." in agent.skills.doc(attr)

    if agent_kind == "atom":
        AtomHarness = pytest.importorskip("nooa_atom.gym").AtomHarness

        from nooa.interactive import Done, TaskResult

        class Harness(AtomHarness):
            benchmark_policy_required = False

            async def episode(self, root, task):
                check(root._agent)
                return Done(
                    explanation="checked bindings",
                    result=TaskResult(solution_description="ok", evidence="ok", how_to_verify="ok"),
                )

        async def connect(session, grants):
            session._agent.docs = server

        monkeypatch.setattr("nooa_atom.gym._connect_mcp_grants", connect)
    else:
        from nooa_bench.bench_agent import BenchAgent

        Harness = BenchAgentHarness

        async def checked_turn(self, task):
            # The servers are connected and bound when the turn starts.
            check(self)

        monkeypatch.setattr(BenchAgent, "_solve_task", checked_turn)

    async def invoke(harness):
        await harness.solve("Use the guides.")
        return "ok"

    bindings: list = []

    def factory(llm, tools):
        setup = TaskSetup(
            workdir=str(tmp_path),
            skills_dir=str(skills),
            tools=_two_tools([]),
            mcp_servers={"docs": {"url": "https://example.invalid"}},
            _connect=_granting({"docs": server}),
            _skill_bindings=bindings,
        )
        return Harness(llm, setup)

    episode = await run_gym_episode(
        factory,
        invoke,
        model_url="http://example.invalid/v1",
        skill_bindings=bindings,
    )
    assert episode.stop_reason == "completed", episode.error
    assert json.loads(episode.runtime["task_skill_bindings"]) == [
        {"source_folder": str(folder), "declared_name": name, "binding": attr}
        for folder, name, attr in zip(folders, declared, expected, strict=True)
    ]


@pytest.mark.parametrize("problem", ["invalid", "unreadable", "unbound"])
async def test_bench_task_skill_error_names_the_folder_before_the_turn(
    tmp_path, monkeypatch, problem
):
    from nooa_bench.bench_agent import BenchAgent
    from nooa_bench.gym import BenchAgentHarness

    folder = _skill_folder(tmp_path, "guide", "A guide.")
    if problem == "invalid":
        (folder / "SKILL.md").write_text("---\nname: [not, a, string]\ndescription: A guide\n---\n")
    elif problem == "unreadable":
        (folder / "SKILL.md").write_bytes(b"\xff")
    else:
        original = BenchAgent.__setattr__

        def skip_task_skill(self, name, value):
            if name != "guide":
                original(self, name, value)

        monkeypatch.setattr(BenchAgent, "__setattr__", skip_task_skill)
    episode = await run_gym_episode(
        lambda llm, tools: BenchAgentHarness(
            llm, TaskSetup(workdir=str(tmp_path), skills_dir=str(tmp_path))
        ),
        # A skill that cannot be bound is refused by the turn's first step, before any model call.
        lambda agent: agent.solve("anything"),
        model_url="http://example.invalid/v1",
    )
    assert episode.stop_reason == "error" and not episode.model_calls
    assert str(folder) in episode.error


@pytest.mark.parametrize("linked", ["folder", "declaration"])
def test_task_staging_requires_physical_folders_and_declarations(tmp_path, linked):
    from nooa.task_skills import TaskSkillError, stage_task_skills

    root = tmp_path / "skills"
    guide = _skill_folder(root, "guide", "A guide.")
    if linked == "folder":
        (root / "second").symlink_to(guide, target_is_directory=True)
    else:
        (guide / "SKILL.md").rename(guide / "notes.md")
        (guide / "SKILL.md").symlink_to("notes.md")
    with pytest.raises(TaskSkillError, match="second|guide"):
        stage_task_skills(root)


@pytest.mark.parametrize(
    "limit",
    ["_MAX_ENTRIES", "_MAX_SKILLS", "_MAX_DEPTH", "_MAX_DECLARATION_BYTES", "_MAX_TOTAL_BYTES"],
)
def test_task_staging_work_limits_fail_visibly(tmp_path, monkeypatch, limit):
    from nooa import task_skills

    folder = _skill_folder(tmp_path, "guide", "A guide.")
    (folder / "examples").mkdir()
    _skill_folder(tmp_path, "second", "Another guide.")
    cap = (folder / "SKILL.md").stat().st_size if limit == "_MAX_TOTAL_BYTES" else 1
    monkeypatch.setattr(task_skills, limit, cap)
    with pytest.raises(task_skills.TaskSkillError, match=str(tmp_path)):
        task_skills.stage_task_skills(tmp_path)


async def test_worker_can_checkpoint_while_task_skills_are_staging(tmp_path, monkeypatch):
    import os
    import signal
    import threading

    from nooa_bench import gym_worker

    from nooa import task_skills

    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    stage = task_skills.stage_task_skills
    skills = tmp_path / "skills"
    _skill_folder(skills, "guide", "A guide.")

    def slow_stage(path):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=10)
        return stage(path)

    monkeypatch.setattr(task_skills, "stage_task_skills", slow_stage)
    output = tmp_path / "result.json"
    deadline_results = []
    checkpoint_then_cancel = gym_worker._checkpoint_then_cancel

    def capture_deadline(checkpoint, cancel):
        def capture():
            checkpoint()
            deadline_results.append(GymEpisode.from_json(output.read_text()))

        checkpoint_then_cancel(capture, cancel)

    monkeypatch.setattr(gym_worker, "_checkpoint_then_cancel", capture_deadline)
    run = asyncio.create_task(
        gym_worker.run_payload(
            {
                "task": "read the guide",
                "agent": "nooa_bench.gym:BenchAgentHarness",
                "task_context": {"skills_dir": str(skills)},
                "model_url": "http://example.invalid/v1",
            },
            output,
        )
    )
    try:
        async with asyncio.timeout(5):
            await entered.wait()
            os.kill(os.getpid(), signal.SIGTERM)
            episode = await run
            assert episode.stop_reason == "timeout_exceeded"
            assert len(deadline_results) == 1
            for saved in [*deadline_results, GymEpisode.from_json(output.read_text())]:
                assert saved.stop_reason == "timeout_exceeded" and not saved.model_calls
                assert "task_skill_bindings" not in saved.runtime
                assert "task_information" not in saved.runtime
    finally:
        release.set()
        if not run.done():
            run.cancel()
        await asyncio.gather(run, return_exceptions=True)


async def test_the_result_carries_the_setup_report(tmp_path):
    """What set-up decided is written into the result, so a rollout can be checked against it:
    the constructor arguments the worker supplied and those of the run's own settings."""
    episode, _ = await _completed_worker(
        tmp_path,
        "test_gym:RenamedTurnAgent",
        turn_method="go",
        agent_kwargs={"summarize_above": 100000},
    )
    report = json.loads(episode.runtime["setup"])
    assert all(set(event) >= {"step", "item", "outcome", "level"} for event in report)
    given = {event["item"]: event["detail"] for event in report if event["step"] == "constructor"}
    assert given == {
        "workdir": "from the task's set-up",
        "summarize_above": "from agent_kwargs",
    }
