# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Working-state recall uses execution text through the real event/store/context path."""

import json

import pytest
from nooa_memory.config import (
    MemoryConfig,
    ReflectionPolicy,
    RetrievalConfig,
    SpontaneousConfig,
    WritePolicy,
)
from nooa_memory.manager import MemoryManager
from nooa_memory.monitoring import MemoryInjected
from nooa_memory.retrieval import derive_queries

from nooa import Agent, strategy
from nooa.events import BeforeTurn, PythonOutput, ResultStatus, Task
from nooa.strategies.codeact import CodeActStrategy
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

CUE = "Parquet timestamp schema requires UTC conversion"
LESSON = "Parquet timestamp schema: convert timestamps to UTC before the join."


def _output(**fields):
    return PythonOutput(
        tool_call_id="execution",
        execution_count=1,
        execution_status=ResultStatus.ERROR if fields.get("error") else ResultStatus.COMPLETE,
        **fields,
    )


def _assistant(text):
    return LLMResponse(content=text, raw_response=None, finish_reason="stop")


def _install(agent, **config):
    return MemoryManager.install(
        agent,
        config=MemoryConfig(
            enabled=True,
            path=":memory:",
            instruct=False,
            spontaneous=SpontaneousConfig(query_strategies=("working_state",)),
            reflection=ReflectionPolicy(enabled=False),
            write=WritePolicy(on_events=(), write_episodic=False),
            **config,
        ),
    )


@pytest.fixture
async def memory_agent():
    llm = FakeLLMClient(strict_exhaustion=True)
    agent = Agent(llm=llm)
    manager = _install(agent)
    try:
        yield agent, manager
    finally:
        manager.uninstall()
        await agent.aclose()
        await llm.aclose()


def _before_turn(agent):
    agent.event_manager.add(
        BeforeTurn(method_name="work", strategy="CodeAct", generation_id="recall", turn_number=2)
    )


@pytest.mark.parametrize("field", ["stdout", "stderr", "error"])
async def test_execution_event_queries_and_injects_stored_lesson(memory_agent, field):
    agent, manager = memory_agent
    mid = manager.remember(LESSON)
    agent.event_manager.add(_output(**{field: CUE}))
    assert derive_queries(agent, manager.config.spontaneous) == [CUE]

    injected: list[MemoryInjected] = []
    unsubscribe = agent.event_manager.on("MemoryInjected", injected.append)
    try:
        _before_turn(agent)
    finally:
        unsubscribe()

    assert manager.stats.injections == 1
    assert LESSON in agent.context_manager[manager.config.spontaneous.context_block_key]
    assert injected[-1].memory_ids == [mid]
    assert manager.store.get(mid).access_count == 0  # Passive recall does not reinforce it.


async def test_assistant_text_still_queries_and_injects(memory_agent):
    agent, manager = memory_agent
    manager.remember(LESSON)
    agent.event_manager.add(_assistant(CUE))
    assert derive_queries(agent, manager.config.spontaneous) == [CUE]
    _before_turn(agent)
    assert LESSON in agent.context_manager[manager.config.spontaneous.context_block_key]


async def test_queries_order_events_newest_first_and_execution_fields_by_priority(memory_agent):
    agent, manager = memory_agent
    agent.event_manager.add(_assistant("older assistant text"))
    agent.event_manager.add(_output(stdout=" stdout ", stderr=" stderr ", error=" error "))
    assert derive_queries(agent, manager.config.spontaneous) == [
        "error\nstderr\nstdout\nolder assistant text"
    ]


@pytest.mark.parametrize(
    "event",
    [
        _output(),
        _output(stdout="  \n", stderr="\t", error=" "),
        _output(value={"private": "SECRET_VALUE"}, images=[{"data": "SECRET_IMAGE"}]),
        LLMResponse(content="", raw_response={"private": "SECRET_PROVIDER"}, finish_reason="stop"),
    ],
)
async def test_empty_and_opaque_outputs_do_not_trigger_recall(memory_agent, event):
    agent, manager = memory_agent
    manager.remember(LESSON)
    agent.event_manager.add(event)
    assert derive_queries(agent, manager.config.spontaneous) == []
    _before_turn(agent)
    assert manager.stats.injections == 0
    assert manager.config.spontaneous.context_block_key not in agent.context_manager


@pytest.mark.parametrize("budget", [1, 2, 3, 10, 120, 4000])
async def test_large_execution_and_assistant_queries_obey_total_budget(memory_agent, budget):
    agent, manager = memory_agent
    cfg = SpontaneousConfig(
        query_strategies=("working_state",), working_state_query_char_budget=budget
    )
    agent.event_manager.add(_assistant("assistant " * 10000))
    agent.event_manager.add(
        _output(
            error="ERROR " * 10000,
            stderr="STDERR " * 10000,
            stdout="STDOUT " * 10000,
            value={"private": "SECRET_VALUE"},
            images=[{"data": "SECRET_IMAGE"}],
        )
    )
    (query,) = derive_queries(agent, cfg)
    assert 0 < len(query) <= budget
    assert "SECRET" not in query


async def test_large_fields_share_space_and_retain_head_and_tail(memory_agent):
    agent, _ = memory_agent
    cfg = SpontaneousConfig(
        query_strategies=("working_state",), working_state_query_char_budget=300
    )
    agent.event_manager.add(_assistant("OLD_HEAD " + "x" * 1000 + " OLD_TAIL"))
    agent.event_manager.add(
        _output(
            error="ERROR_HEAD " + "a" * 1000 + " ERROR_TAIL",
            stderr="STDERR_HEAD " + "b" * 1000 + " STDERR_TAIL",
            stdout="STDOUT_HEAD " + "c" * 1000 + " STDOUT_TAIL",
        )
    )
    (query,) = derive_queries(agent, cfg)
    assert len(query) <= 300
    for name in ("OLD", "ERROR", "STDERR", "STDOUT"):
        assert f"{name}_HEAD" in query and f"{name}_TAIL" in query


@pytest.mark.parametrize("case", ["assistant_events", "python_fields"])
async def test_fitting_text_retains_cue_and_injects_matching_lesson(case):
    llm = FakeLLMClient(strict_exhaustion=True)
    agent = Agent(llm=llm)
    # Sparse-only recall makes losing the sole matching cue observable.
    manager = _install(agent, retrieval=RetrievalConfig(n_dense=0, n_sparse=50, hops=0))
    cue = "XYZZYSCHEMAFIX"
    text = "zzzz " * 350 + cue + " zzzz" * 350
    full = text + "\nok"
    lesson = cue + " repair by normalizing timestamps to UTC"
    try:
        mid = manager.remember(lesson)
        if case == "assistant_events":
            agent.event_manager.add(_assistant("ok"))
            agent.event_manager.add(_assistant(text))
        else:
            agent.event_manager.add(_output(error=text, stdout="ok"))
        cfg = manager.config.spontaneous
        assert len(full) == 3517 < cfg.working_state_query_char_budget
        assert mid in {m.id for m in manager.retrieval.recall(full, touch=False)}
        assert derive_queries(agent, cfg) == [full]
        _before_turn(agent)
        assert manager.stats.injections == 1
        assert lesson in agent.context_manager[cfg.context_block_key]
    finally:
        manager.uninstall()
        await agent.aclose()
        await llm.aclose()


async def test_tiny_budget_keeps_newer_events_before_older_ones(memory_agent):
    agent, _ = memory_agent
    cfg = SpontaneousConfig(query_strategies=("working_state",), working_state_query_char_budget=3)
    for text in ("old", "middle", "new"):
        agent.event_manager.add(_assistant(text))
    assert derive_queries(agent, cfg) == ["n\nm"]


async def test_tiny_budget_keeps_error_before_stderr_and_stdout(memory_agent):
    agent, _ = memory_agent
    cfg = SpontaneousConfig(query_strategies=("working_state",), working_state_query_char_budget=3)
    agent.event_manager.add(_output(error="error", stderr="stderr", stdout="output"))
    assert derive_queries(agent, cfg) == ["e\ns"]


@pytest.mark.parametrize("field", ["stdout", "stderr", "error"])
async def test_large_execution_output_queries_and_injects_within_budget(memory_agent, field):
    agent, manager = memory_agent
    manager.config = manager.config.merge_with(
        spontaneous={
            "query_strategies": ("working_state",),
            "working_state_query_char_budget": 256,
        }
    )
    manager.remember(LESSON)
    agent.event_manager.add(_output(**{field: "progress 🛰 測試 " * 10000 + CUE}))
    (query,) = derive_queries(agent, manager.config.spontaneous)
    assert CUE in query and len(query) <= 256
    _before_turn(agent)
    assert manager.stats.injections == 1
    assert LESSON in agent.context_manager[manager.config.spontaneous.context_block_key]


@pytest.mark.parametrize("window", [0, -1])
async def test_nonpositive_window_is_empty(memory_agent, window):
    agent, _ = memory_agent
    agent.event_manager.add(_output(stdout=CUE))
    cfg = SpontaneousConfig(query_strategies=("working_state",), recent_events_n=window)
    assert derive_queries(agent, cfg) == []


async def test_event_window_and_strategy_composition(memory_agent):
    agent, _ = memory_agent
    agent.event_manager.add(_assistant("older"))
    agent.event_manager.add(Task(prompt="task cue"))
    agent.event_manager.add(_output(stdout=CUE))
    working = SpontaneousConfig(query_strategies=("working_state",), recent_events_n=1)
    assert derive_queries(agent, working) == [CUE]
    assert derive_queries(agent, SpontaneousConfig()) == ["task cue"]
    composed = SpontaneousConfig(query_strategies=("working_state", "last_message"))
    assert derive_queries(agent, composed) == [CUE + "\nolder", "task cue"]


def _response(name, **arguments):
    return LLMResponse(
        raw_response=None,
        content="",
        finish_reason="tool_calls",
        tool_calls=[ToolCall(id=name, name=name, arguments=json.dumps(arguments))],
    )


class ExecutionRecallAgent(Agent):
    @strategy(CodeActStrategy())
    async def work(self) -> str:
        """Execute the task and report the result."""
        ...


@pytest.mark.parametrize(
    "code",
    [
        f"print({CUE!r})",
        f"import sys; print({CUE!r}, file=sys.stderr)",
        f"raise ValueError({CUE!r})",
    ],
)
@pytest.mark.parametrize("policy", ["dynamic", "default"])
async def test_codeact_execution_recall_and_model_visibility(code, policy):
    llm = FakeLLMClient(
        [_response("execute_python", code=code), _response("return_result", result="done")],
        strict_exhaustion=True,
    )
    render_config = {"live_context": "dynamic"} if policy == "dynamic" else None
    agent = ExecutionRecallAgent(llm=llm, render_config=render_config)
    manager = _install(agent)
    manager.remember(LESSON)
    try:
        assert await agent.work() == "done"
        outputs = [e for e in agent.event_manager.values() if isinstance(e, PythonOutput)]
        assert any(CUE in e.stdout + e.stderr + e.error for e in outputs)
        assert manager.stats.injections == 1
        assert LESSON in agent.context_manager[manager.config.spontaneous.context_block_key]
        # Injection updates live context. Its delivery to the model follows the
        # configured rendering policy; the default snapshots refresh periodically.
        assert len(llm.calls) == 2
        visible = any(
            LESSON in str(message.get("content", "")) for message in llm.calls[1].messages
        )
        assert visible == (policy == "dynamic")
    finally:
        manager.uninstall()
        await agent.aclose()
        await llm.aclose()
