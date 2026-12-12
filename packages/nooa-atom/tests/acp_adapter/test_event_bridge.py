# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for translating NOOA events into ACP updates."""

import asyncio
from types import SimpleNamespace
from typing import Any, cast

import pytest
from acp.interfaces import Client
from acp.schema import (
    AgentMessageChunk,
    AgentPlanUpdate,
    AgentThoughtChunk,
    ContentToolCallContent,
    CurrentModeUpdate,
    FileEditToolCallContent,
    SessionInfoUpdate,
    TerminalToolCallContent,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    UsageUpdate,
    UserMessageChunk,
)
from nooa_atom.acp.event_bridge import ACPEventBridge
from nooa_atom.agent import (
    AtomAgent,
    FileEdit,
    TerminalCommandFinished,
    TerminalCommandOutput,
    TerminalCommandStarted,
)
from nooa_atom.limits import AtomLimits
from nooa_atom.session.items import (
    AgentEventUpdate,
    CancelledUpdate,
    ChildCreatedUpdate,
    ClosedUpdate,
    ItemAdmittedUpdate,
    ItemConsumedUpdate,
    ModeChangedUpdate,
    SessionInfo,
    TitleChangedUpdate,
    TurnEndedUpdate,
    TurnStartedUpdate,
    Usage,
)
from nooa_atom.session.session import Session

from nooa.context_blocks.events import ResultStatus, ToolCallEvent
from nooa.events import LLMResponse, PythonOutput, Summary
from nooa.interactive import AgentMessage, Done, NeedInput, Waiting
from nooa.llm_types import AssistantReasoning, LLMUsage
from nooa.unifiedllm import FakeLLMClient


class _FakeSession:
    """The part of a Session the bridge uses: its id, info, updates, model info and status.

    Like a Session, it forwards each agent event as an ``AgentEventUpdate``,
    then counts a model call's usage (with the Session's own
    ``_count_usage``) and emits a ``UsageChangedUpdate``.
    """

    def __init__(self, agent: Any, session_id: str = "session-1") -> None:
        self.id = session_id
        self._agent = agent
        self.info = SessionInfo(id=session_id)
        self._turn_usage = Usage.zero()
        self.listeners: list[Any] = []
        self.handle = SimpleNamespace(update_usage=lambda usage: None)
        self._emit = self.emit
        self._pending_model = None
        self._llm_factory = None
        agent.event_manager.on("*", self._on_agent_event)

    def _on_agent_event(self, event: Any) -> None:
        self.emit(AgentEventUpdate(session_id=self.id, event=event))
        if isinstance(event, LLMResponse):
            Session._count_usage(self, event)  # type: ignore[arg-type]

    def subscribe(self, listener: Any) -> Any:
        self.listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self.listeners:
                self.listeners.remove(listener)

        return unsubscribe

    def emit(self, update: Any) -> None:
        for listener in list(self.listeners):
            listener(update)

    def model_info(self) -> Any:
        return Session.model_info(self)  # type: ignore[arg-type]

    def _can_reload(self) -> bool:
        return Session._can_reload(self)  # type: ignore[arg-type]

    def limits(self) -> Any:
        return Session.limits(self)  # type: ignore[arg-type]

    def _next_llm(self) -> Any:
        return Session._next_llm(self)  # type: ignore[arg-type]

    def plan(self) -> list[Any]:
        return Session.plan(self)  # type: ignore[arg-type]


class _RecordingClient:
    def __init__(self) -> None:
        self.updates: list[tuple[str, object]] = []

    async def session_update(self, session_id: str, update: object, **kwargs) -> None:
        self.updates.append((session_id, update))


def _content_text(content: ContentToolCallContent) -> str:
    block = cast(TextContentBlock, content.content)
    return block.text


def _card_content(
    card: ToolCallStart | ToolCallProgress,
) -> list[ContentToolCallContent | FileEditToolCallContent | TerminalToolCallContent]:
    assert card.content is not None
    return card.content


def _card_text(card: ToolCallStart | ToolCallProgress, index: int) -> str:
    content = _card_content(card)[index]
    assert isinstance(content, ContentToolCallContent)
    return _content_text(content)


def _ack_meta(update: object) -> dict[str, Any]:
    assert isinstance(update, SessionInfoUpdate) and update.field_meta is not None
    return update.field_meta


@pytest.mark.parametrize("tool_name", ["execute_python", "python_cell"])
async def test_bridge_preserves_message_tool_and_usage_order(tmp_path, tool_name):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    agent.event_manager.add(AgentMessage(content="Final answer\n"))
    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="prefill-1",
            name="execute_python",
            arguments={"code": "print('internal setup')"},
            metadata={"prefill": True},
        )
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="prefill-1",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="internal setup\n",
        )
    )
    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="call-1",
            name=tool_name,
            arguments={"code": "print('hello')"},
        )
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="call-1",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="hello\n",
        )
    )
    agent.event_manager.add(
        LLMResponse(usage=LLMUsage(input_tokens=40, output_tokens=10, cost_usd=0.25))
    )
    await bridge.flush()

    updates = [update for _, update in client.updates]
    assert {session_id for session_id, _ in client.updates} == {"session-1"}
    assert [type(update) for update in updates] == [
        AgentMessageChunk,
        ToolCallStart,
        ToolCallProgress,
        UsageUpdate,
    ]
    assert cast(AgentMessageChunk, updates[0]).content.text == "Final answer\n\n"
    started = cast(ToolCallStart, updates[1])
    assert started.kind == "other"
    assert started.status == "in_progress"
    assert started.raw_input == {"code": "print('hello')"}
    assert started.content is not None
    assert len(_card_content(started)) == 1
    source = _content_text(cast(ContentToolCallContent, started.content[0]))
    assert source == "```python\nprint('hello')\n```"
    assert started.model_dump(mode="json", by_alias=True, exclude_none=True)["content"][0] == {
        "type": "content",
        "content": {
            "type": "text",
            "text": "```python\nprint('hello')\n```",
        },
    }

    completed = cast(ToolCallProgress, updates[2])
    assert completed.title == "python: print('hello')"
    assert completed.status == "completed"
    assert completed.content is not None
    assert len(_card_content(completed)) == 2
    completed_source = _content_text(cast(ContentToolCallContent, completed.content[0]))
    output = _content_text(cast(ContentToolCallContent, completed.content[1]))
    assert completed_source == "```python\nprint('hello')\n```"
    assert output == "```text\nhello\n```"
    usage = cast(UsageUpdate, updates[3])
    assert usage.cost is not None
    assert usage.cost.amount == 0.25
    await bridge.close()
    await agent.aclose()


async def test_the_usage_update_carries_the_token_totals(tmp_path):
    from nooa_atom.session.items import Usage

    llm = FakeLLMClient()
    agent = AtomAgent(llm=llm, cwd=tmp_path)
    client = _RecordingClient()
    session = _FakeSession(agent, "session-1")
    session.info.usage = Usage(attributed_cached_input_tokens=5)
    bridge = ACPEventBridge(session, client)  # type: ignore[arg-type]
    agent.event_manager.add(LLMResponse(usage=LLMUsage(input_tokens=40, cached_input_tokens=30)))
    await bridge.flush()

    [update] = [u for _, u in client.updates if isinstance(u, UsageUpdate)]
    assert update.field_meta is not None
    totals = update.field_meta["dev.nooa/usage"]
    assert (totals["input_tokens"], totals["cached_input_tokens"]) == (40, 35)
    await bridge.close()
    await agent.aclose()


async def test_the_python_card_names_its_code_like_the_shell_card(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]
    long_line = "total = " + " + ".join(str(n) for n in range(40))
    code = f"\n\n  {long_line}\nprint(total)\n"

    agent.event_manager.add(
        ToolCallEvent(tool_call_id="call-1", name="execute_python", arguments={"code": code})
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="call-1",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="780\n",
        )
    )
    await bridge.flush()

    started = next(u for _, u in client.updates if isinstance(u, ToolCallStart))
    assert started.raw_input == {"code": code}
    assert started.title == "python: " + long_line[:79] + "…"
    completed = next(u for _, u in client.updates if isinstance(u, ToolCallProgress))
    assert completed.raw_input == {"code": code}
    assert completed.title == started.title
    assert completed.content is not None and len(_card_content(completed)) == 2
    assert _content_text(cast(ContentToolCallContent, completed.content[1])) == (
        "```text\n780\n```"
    )
    await bridge.close()
    await agent.aclose()


async def test_bridge_marks_failed_python_output(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="call-1",
            name="execute_python",
            arguments={"code": "raise RuntimeError('boom')"},
        )
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="call-1",
            execution_status=ResultStatus.ERROR,
            execution_count=1,
            stderr="Execution error: RuntimeError: boom",
        )
    )
    await bridge.flush()

    progress = next(
        cast(ToolCallProgress, update)
        for _, update in client.updates
        if isinstance(update, ToolCallProgress)
    )
    assert progress.title == "python: raise RuntimeError('boom') (failed)"
    assert progress.status == "failed"
    assert progress.content is not None
    assert len(_card_content(progress)) == 2
    source = _content_text(cast(ContentToolCallContent, progress.content[0]))
    output = _content_text(cast(ContentToolCallContent, progress.content[1]))
    assert source == "```python\nraise RuntimeError('boom')\n```"
    assert output == "```text\nExecution error: RuntimeError: boom\n```"
    await bridge.close()
    await agent.aclose()


async def test_bridge_retains_python_source_when_interrupted(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="call-1",
            name="execute_python",
            arguments={"code": "await asyncio.sleep(30)"},
        )
    )
    bridge.fail_open_tools("User canceled")
    await bridge.flush()

    progress = next(
        cast(ToolCallProgress, update)
        for _, update in client.updates
        if isinstance(update, ToolCallProgress)
    )
    assert progress.title == "python: await asyncio.sleep(30) (interrupted)"
    assert progress.status == "failed"
    assert progress.content is not None
    assert len(_card_content(progress)) == 2
    source = _content_text(cast(ContentToolCallContent, progress.content[0]))
    output = _content_text(cast(ContentToolCallContent, progress.content[1]))
    assert source == "```python\nawait asyncio.sleep(30)\n```"
    assert output == "```text\nUser canceled\n```"
    await bridge.close()
    await agent.aclose()


async def test_bridge_omits_usage_when_context_window_is_unknown(tmp_path):
    llm = FakeLLMClient()
    cast(Any, llm)._context_window = None
    agent = AtomAgent(llm=llm, cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    agent.event_manager.add(AgentMessage(content="alive"))
    agent.event_manager.add(
        LLMResponse(usage=LLMUsage(input_tokens=40, output_tokens=10, cost_usd=0.25))
    )
    await bridge.flush()

    # Positive control: prove the bridge is actually forwarding before asserting
    # an absence. Without it this passes even with every handler unsubscribed.
    assert any(
        isinstance(update, AgentMessageChunk) and update.content.text == "alive\n\n"
        for _, update in client.updates
    )
    assert not any(isinstance(update, UsageUpdate) for _, update in client.updates)
    await bridge.close()
    await agent.aclose()

    # Paired positive: the same event with a known context window must emit a
    # UsageUpdate. Without this, `return` at the top of _on_llm_response passes
    # both halves — an AgentMessageChunk control comes from a different handler
    # and cannot tell "the guard works" from "usage never fires".
    sized = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    sized_client = _RecordingClient()
    sized_bridge = ACPEventBridge(_FakeSession(sized, "session-2"), sized_client)  # type: ignore[arg-type]
    sized.event_manager.add(
        LLMResponse(usage=LLMUsage(input_tokens=40, output_tokens=10, cost_usd=0.25))
    )
    await sized_bridge.flush()
    assert any(isinstance(update, UsageUpdate) for _, update in sized_client.updates)
    await sized_bridge.close()
    await sized.aclose()


async def test_bridge_emits_structured_file_edit(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]
    path = str(tmp_path / "example.py")

    agent.event_manager.add(
        FileEdit(
            path=path,
            operation="update",
            old_text="old\n",
            new_text="new\n",
            start_line=3,
            end_line=3,
            diff="unused when complete",
        )
    )
    await bridge.flush()

    update = next(
        cast(ToolCallStart, update)
        for _, update in client.updates
        if isinstance(update, ToolCallStart)
    )
    assert update.kind == "edit"
    assert update.status == "completed"
    assert update.locations is not None
    assert update.locations[0].path == path
    assert update.locations[0].line == 2
    assert update.content is not None
    content = cast(FileEditToolCallContent, update.content[0])
    assert content.path == path
    assert content.old_text == "old\n"
    assert content.new_text == "new\n"
    await bridge.close()
    await agent.aclose()


async def test_bridge_emits_terminal_lifecycle(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    agent.event_manager.add(
        TerminalCommandStarted(
            command_id="command-1",
            command="pytest -q",
            working_directory=str(tmp_path),
        )
    )
    agent.event_manager.add(TerminalCommandOutput(command_id="command-1", stdout="2 passed\n"))
    agent.event_manager.add(TerminalCommandFinished(command_id="command-1", exit_code=0))
    await bridge.flush()

    updates = [update for _, update in client.updates]
    assert [type(update) for update in updates] == [
        ToolCallStart,
        ToolCallProgress,
        ToolCallProgress,
    ]
    started = cast(ToolCallStart, updates[0])
    assert started.kind == "execute"
    assert started.title == "$ pytest -q"
    assert started.raw_input == {
        "command": "pytest -q",
        "working_directory": str(tmp_path),
        "command_truncated": False,
        "stdin_truncated": False,
    }
    assert not started.content
    progress = cast(ToolCallProgress, updates[1])
    assert progress.content is not None
    content = cast(ContentToolCallContent, progress.content[0])
    assert content.content.text == "2 passed\n"
    finished = cast(ToolCallProgress, updates[2])
    assert finished.status == "completed"
    assert finished.raw_output == {
        "exit_code": 0,
        "timed_out": False,
        "output_truncated": False,
    }
    await bridge.close()
    await agent.aclose()


def _texts(update: Any) -> list[str]:
    return [_content_text(content) for content in update.content or []]


async def test_a_truncated_diff_is_flagged_and_says_so(bridged, tmp_path):
    agent, _session, client, bridge = bridged
    agent.event_manager.add(
        FileEdit(
            path=str(tmp_path / "big.py"),
            operation="update",
            diff="@@ -1,400 +1,400 @@\n-old\n+new\n",
            content_complete=False,
            diff_complete=False,
        )
    )
    await bridge.flush()
    [start] = [u for _, u in client.updates if isinstance(u, ToolCallStart)]
    assert start.raw_output == {"content_complete": False, "diff_complete": False}
    texts = _texts(start)
    assert texts[0].startswith("@@ -1,400")
    assert texts[-1] == "The diff was truncated: the edit is larger than shown."


async def test_a_truncated_command_is_flagged_and_says_so_until_it_finishes(bridged):
    agent, _session, client, bridge = bridged
    agent.event_manager.add(
        TerminalCommandStarted(
            command_id="cmd-1",
            command="python - <<'EOF' ...",
            working_directory="/",
            stdin="print(1)...",
            command_truncated=True,
            stdin_truncated=True,
        )
    )
    note = "The command and its standard input were truncated for display."
    agent.event_manager.add(TerminalCommandOutput(command_id="cmd-1", stdout="1\n"))
    agent.event_manager.add(TerminalCommandFinished(command_id="cmd-1", exit_code=0))
    await bridge.flush()
    start, output, finished = [u for _, u in client.updates]
    assert start.raw_input == {
        "command": "python - <<'EOF' ...",
        "working_directory": "/",
        "command_truncated": True,
        "stdin_truncated": True,
    }
    assert _texts(start) == [note]
    assert _texts(output) == [note, "1\n"]
    assert _texts(finished) == [note, "1\n"]


class _BlockingClient(_RecordingClient):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def session_update(self, session_id: str, update: object, **kwargs) -> None:
        self.started.set()
        await self.release.wait()
        await super().session_update(session_id, update, **kwargs)


async def test_cancelled_flush_does_not_stop_update_pump(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _BlockingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]
    agent.event_manager.add(AgentMessage(content="First"))
    flush_task = asyncio.create_task(bridge.flush())
    await asyncio.wait_for(client.started.wait(), timeout=1)

    flush_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await flush_task
    client.release.set()
    agent.event_manager.add(AgentMessage(content="Second"))
    await asyncio.wait_for(bridge.flush(), timeout=1)

    messages = [
        update.content.text for _, update in client.updates if isinstance(update, AgentMessageChunk)
    ]
    assert messages == ["First\n\n", "Second\n\n"]
    await bridge.close()
    await agent.aclose()


async def test_a_failed_update_does_not_silence_the_session_for_good(tmp_path):
    """A transport failure must end its own turn, not every later one.

    The error was latched and never cleared, so after one failed write the
    bridge dropped every subsequent update and re-raised the stale exception
    on every future flush — the agent kept running turns, at full cost, that
    the client never saw.
    """
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)

    class _FlakyClient:
        def __init__(self) -> None:
            self.updates: list[object] = []
            self.fail_next = True

        async def session_update(self, session_id: str, update: object, **kwargs) -> None:
            if self.fail_next:
                self.fail_next = False
                raise ConnectionResetError("transport went away")
            self.updates.append(update)

    client = _FlakyClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    # Turn 1: the write fails, and the turn is told about it.
    agent.event_manager.add(AgentMessage(content="first turn"))
    with pytest.raises(ConnectionResetError):
        await bridge.flush()

    # Turn 2: the transport is healthy again, so updates must flow.
    agent.event_manager.add(AgentMessage(content="second turn"))
    await bridge.flush()

    assert any(
        isinstance(update, AgentMessageChunk) and update.content.text == "second turn\n\n"
        for update in client.updates
    )
    await bridge.close()


async def test_a_cancelled_command_reads_as_cancellation_not_a_crash(tmp_path):
    """The client must see the user's action, not a Python exception name."""
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    agent.event_manager.add(
        TerminalCommandStarted(
            command_id="cmd-1",
            command="sleep 30",
            working_directory=str(tmp_path),
        )
    )
    agent.event_manager.add(TerminalCommandFinished(command_id="cmd-1", cancelled=True))
    await bridge.flush()

    progress = [update for _, update in client.updates if isinstance(update, ToolCallProgress)]
    finished = progress[-1]
    rendered = str(finished)
    assert "Cancelled by user." in rendered
    assert "CancelledError" not in rendered
    # Status too: dropping `or event.cancelled` renders a cancelled command as a
    # green completed card while the reason text still reads correctly.
    assert finished.status == "failed"
    await bridge.close()


async def test_bare_expression_result_is_shown_not_reported_as_no_output(tmp_path):
    """A cell whose value is its result must not render as "Completed.".

    codeact puts the value in the model's own context as Out[n], so dropping it
    means the client is told there was no output while the agent reasons from
    one.
    """
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    agent.event_manager.add(
        ToolCallEvent(tool_call_id="t1", name="execute_python", arguments={"code": "1 + 1"})
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="t1",
            execution_status=ResultStatus.COMPLETE,
            execution_count=3,
            value=42,
        )
    )
    await bridge.flush()

    rendered = "".join(str(update) for _, update in client.updates)
    assert "Out[3]: 42" in rendered, rendered
    assert "Completed." not in rendered
    await bridge.close()


# A client's WebSocket default (1 MiB) closed the session on multi-megabyte
# Out[n] cards (#685); one value card stays far below it.
_VALUE_CARD_BUDGET = 64 * 1024


def _wrapped(value: Any, depth: int) -> Any:
    """``value`` inside ``depth`` one-item lists: small as data, wide once indented."""
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize(
    "value",
    [
        list(range(1_000_000)),
        {f"k{i}": i for i in range(200_000)},
        [[i] for i in range(100_000)],
        dict.fromkeys(range(500), "y" * 9_000),
        ["\u20ac\U0001f600" * 5_000] * 200,
        _wrapped(list(range(950)), 15),
    ],
    ids=[
        "long_list",
        "wide_dict",
        "nested_lists",
        "medium_strings",
        "multibyte_strings",
        "deep_layout",
    ],
)
async def test_a_large_value_card_is_bounded_as_a_whole(tmp_path, value):
    """Every string being capped is not enough: a container is bounded in total."""
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    agent.event_manager.add(
        ToolCallEvent(tool_call_id="t1", name="execute_python", arguments={"code": "x"})
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="t1",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            value=value,
        )
    )
    await bridge.flush()

    card = next(u for _, u in client.updates if isinstance(u, ToolCallProgress))
    wire = card.model_dump_json(by_alias=True, exclude_none=True).encode()
    assert len(wire) <= _VALUE_CARD_BUDGET, len(wire)
    text = "".join(str(update) for _, update in client.updates)
    assert "Out[1]: " in text and ("len=" in text or "omitted" in text), text[-500:]
    await bridge.close()


async def test_the_value_card_bound_is_the_agents_atom_limits(tmp_path):
    """``AtomLimits.acp_value_chars`` set on the agent is the bound in force."""
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path, configs=[AtomLimits(acp_value_chars=100)])
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="t1", name="execute_python", arguments={"code": "x"})
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="t1",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            value=list(range(1_000)),
        )
    )
    await bridge.flush()

    card = next(u for _, u in client.updates if isinstance(u, ToolCallProgress))
    value = card.content[-1].content.text.split("Out[1]: ", 1)[1]
    assert "len=1000" in value and len(value) < 1_000, value  # the default shows all 1,000
    await bridge.close()


async def test_a_mirrored_value_card_uses_the_childs_atom_limits(tmp_path):
    """A child's card is bounded by the child's limits, not the parent's."""
    parent_agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    child_agent = AtomAgent(
        llm=FakeLLMClient(), cwd=tmp_path, configs=[AtomLimits(acp_value_chars=100)]
    )
    parent = _FakeSession(parent_agent, "parent")
    child = _FakeSession(child_agent, "child-1")
    client = _RecordingClient()
    bridge = ACPEventBridge(
        parent,  # type: ignore[arg-type]
        client,  # type: ignore[arg-type]
        resolve_child=lambda child_id: child if child_id == "child-1" else None,
    )
    parent.emit(
        ChildCreatedUpdate(
            session_id="parent", child_id="child-1", name="helper", depth=1, retained=False
        )
    )
    for agent in (parent_agent, child_agent):
        agent.event_manager.add(
            ToolCallEvent(tool_call_id="c1", name="execute_python", arguments={"code": "x"})
        )
        agent.event_manager.add(
            PythonOutput(
                tool_call_id="c1",
                execution_status=ResultStatus.COMPLETE,
                execution_count=1,
                value=list(range(1_000)),
            )
        )
    await bridge.flush()

    values = {
        u.tool_call_id: u.content[-1].content.text.split("Out[1]: ", 1)[1]
        for _, u in client.updates
        if isinstance(u, ToolCallProgress)
    }
    assert "len=" not in values["c1"], values["c1"][-200:]  # the parent's 10,000: whole
    assert "len=1000" in values["child-1:c1"] and len(values["child-1:c1"]) < 1_000
    await bridge.close()
    await parent_agent.aclose()
    await child_agent.aclose()


def test_an_acp_value_bound_below_the_snapshot_minimum_is_rejected():
    """Below 4 a non-string value cannot be captured, so the card would never finish."""
    with pytest.raises(ValueError, match="acp_value_chars must be >= 4"):
        AtomLimits(acp_value_chars=3)
    assert AtomLimits(acp_value_chars=4).acp_value_chars == 4


async def test_a_small_value_card_shows_the_whole_value(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    agent.event_manager.add(
        ToolCallEvent(tool_call_id="t1", name="execute_python", arguments={"code": "x"})
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="t1",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            value={"a": 1, "b": [1, 2, 3], "c": "text"},
        )
    )
    await bridge.flush()

    text = "".join(str(update) for _, update in client.updates)
    assert "Out[1]: {'a': 1, 'b': [1, 2, 3], 'c': 'text'}" in text, text
    await bridge.close()


@pytest.mark.parametrize(
    "value",
    [
        NeedInput(question="Which branch?"),
        Done(explanation="finished"),
        Waiting(explanation="job running", on=["jobs"]),
        Done(explanation="answered", message="The answer is 42."),
    ],
    ids=["need_input", "done", "waiting", "done_with_message"],
)
async def test_a_turn_result_is_not_shown_as_out(tmp_path, value):
    """``return_result(...)`` ends the turn; its value is not output for the card."""
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="t1", name="execute_python", arguments={"code": "return_result(x)"}
        )
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="t1",
            execution_status=ResultStatus.COMPLETE,
            execution_count=2,
            value=value,
        )
    )
    await bridge.flush()

    rendered = "".join(str(update) for _, update in client.updates)
    assert "Out[" not in rendered, rendered
    await bridge.close()


async def test_synthetic_text_replies_are_not_rendered_as_python_runs(tmp_path):
    """codeact turns a prose-only reply into a synthetic execute_python call.

    Nothing was executed, so surfacing it as a Python tool call shows the user
    a run that never happened, with their model's prose commented out inside.
    """
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="t2",
            name="execute_python",
            arguments={"code": "# I think the answer is 42"},
            metadata={"synthetic": True, "synthetic_type": "text_response"},
        )
    )
    await bridge.flush()

    assert not [u for _, u in client.updates if isinstance(u, ToolCallStart)]
    await bridge.close()


async def test_an_unfinished_tool_call_does_not_leak_for_the_session(tmp_path):
    """Closing the bridge must not leave a card spinning or state retained."""
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    agent.event_manager.add(
        ToolCallEvent(tool_call_id="t3", name="execute_python", arguments={"code": "boom"})
    )
    await bridge.flush()
    assert set(bridge._open) == {("session-1", "t3")}

    await bridge.close()
    assert bridge._open == {}
    # And the card was actually closed out for the client: clearing the private
    # state alone leaves it spinning, which is what the docstring forbids.
    closing = [
        update
        for _, update in client.updates
        if isinstance(update, ToolCallProgress) and update.tool_call_id == "t3"
    ]
    assert closing and closing[-1].status == "failed", client.updates
    title = closing[-1].title
    assert title is not None and title.endswith(" (unfinished)")


async def test_a_cancelled_tool_card_is_titled_cancelled(tmp_path):
    """The collapsed card must say what happened.

    "Python interrupted" was used for every reason, so a user who cancelled saw
    a technical-sounding failure and had to expand the card to learn it was
    their own action.
    """
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    agent.event_manager.add(
        ToolCallEvent(tool_call_id="t9", name="execute_python", arguments={"code": "sleep(60)"})
    )
    await bridge.flush()
    bridge.fail_open_tools("Cancelled by user.", title="Cancelled")
    await bridge.flush()

    progress = [u for _, u in client.updates if isinstance(u, ToolCallProgress)]
    assert progress[-1].title == "python: sleep(60) (cancelled)"
    await bridge.close()


async def test_a_force_closed_terminal_card_keeps_what_it_streamed(tmp_path):
    """Cancelling a running command closes its card with its output so far, then the reason."""
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]

    agent.event_manager.add(
        TerminalCommandStarted(command_id="cmd-1", command="make", working_directory="/")
    )
    agent.event_manager.add(TerminalCommandOutput(command_id="cmd-1", stdout="Building...\n50%\n"))
    await bridge.flush()
    bridge.fail_open_tools("Cancelled by user.", title="Cancelled")
    await bridge.flush()

    last = [u for _, u in client.updates if isinstance(u, ToolCallProgress)][-1]
    text = "\n".join(_texts(last))
    assert text == "Building...\n50%\n\nCancelled by user."
    await bridge.close()


async def test_a_dead_pump_fails_flush_instead_of_hanging(tmp_path):
    """A BaseException from the transport must not strand every later flush.

    _pump caught only Exception, so a CancelledError raised by
    client.session_update — a disconnect during transport teardown — killed the
    pump task without resolving the queued flush marker. flush() waits on that
    marker and never observed the task, so it blocked forever, and close()
    flushes before awaiting the pump, hanging session teardown too.
    """
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)

    class _DyingClient:
        async def session_update(self, session_id: str, update: object, **kwargs) -> None:
            raise asyncio.CancelledError()

    bridge = ACPEventBridge(_FakeSession(agent), _DyingClient())  # type: ignore[arg-type]
    agent.event_manager.add(AgentMessage(content="first"))

    # Must be the specific error flush() raises. pytest.raises(BaseException)
    # also accepts the TimeoutError from wait_for, so it passed against the
    # hanging bridge too — the exact regression it claims to cover.
    with pytest.raises(RuntimeError, match="ACP event bridge stopped"):
        await asyncio.wait_for(bridge.flush(), timeout=5)

    # And teardown must not hang either.
    await asyncio.wait_for(bridge.close(), timeout=5)
    await agent.aclose()


def _content_text_or_none(update: AgentMessageChunk) -> str | None:
    block = update.content
    return getattr(block, "text", None)


# ---- the bridge on the Session's updates -------------------------------------


def _types(client: _RecordingClient) -> list[type]:
    return [type(update) for _, update in client.updates]


def _messages(client: _RecordingClient) -> list[str]:
    return [
        cast(TextContentBlock, update.content).text
        for _, update in client.updates
        if isinstance(update, AgentMessageChunk)
    ]


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (
            "return_result(Done(explanation='Fixed parse(); tests pass.'))",
            ["Fixed parse(); tests pass."],
        ),
        (
            "return_result(Done(explanation='x', message='The answer is 42.'))",
            ["The answer is 42."],
        ),
        ("self.message('Here it is.')\nreturn_result(Done(explanation='x'))", ["Here it is."]),
    ],
    ids=["explanation_only", "message", "noted"],
)
async def test_a_root_turn_always_ends_with_reply_text(make_session, code, expected):
    """A Done with no reply text sends its explanation once, as agent text."""
    from atom_test_agents import cell

    session, _ = make_session(cell(code))
    client = _RecordingClient()
    bridge = ACPEventBridge(session, client)  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(session.prompt("go"), 30)
        await bridge.flush()
        assert [text.strip() for text in _messages(client)] == expected
    finally:
        await bridge.close()


@pytest.fixture
async def bridged(tmp_path):
    """An Atom agent behind a fake session, bridged to a recording client."""
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    session = _FakeSession(agent)
    client = _RecordingClient()
    bridge = ACPEventBridge(session, client)  # type: ignore[arg-type]
    yield agent, session, client, bridge
    await bridge.close()
    await agent.aclose()


async def test_title_changes_become_session_info_updates(bridged):
    _agent, session, client, bridge = bridged
    session.emit(TitleChangedUpdate(session_id="session-1", title="Fix the parser", user_set=False))
    await bridge.flush()
    [info] = [update for _, update in client.updates if isinstance(update, SessionInfoUpdate)]
    assert info.title == "Fix the parser"
    assert info.updated_at is not None and info.updated_at.endswith("+00:00")


async def test_mode_changes_become_current_mode_updates(bridged):
    _agent, session, client, bridge = bridged
    session.emit(ModeChangedUpdate(session_id="session-1", mode="auto"))
    await bridge.flush()
    [update] = [u for _, u in client.updates if isinstance(u, CurrentModeUpdate)]
    assert update.current_mode_id == "auto"


async def test_a_cancelled_cell_is_a_failed_card_titled_cancelled_with_its_output(bridged):
    agent, _session, client, bridge = bridged
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="t1", name="execute_python", arguments={"code": "work()"})
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="t1",
            execution_status=ResultStatus.CANCELLED,
            execution_count=1,
            stdout="step 1 done\n",
        )
    )
    await bridge.flush()
    [progress] = [u for _, u in client.updates if isinstance(u, ToolCallProgress)]
    assert progress.status == "failed"
    assert progress.title == "python: work() (cancelled)"
    assert "step 1 done" in str(progress.content)


async def test_the_cancelled_update_closes_open_cards_before_saying_so(bridged, tmp_path):
    agent, session, client, bridge = bridged
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="t1", name="execute_python", arguments={"code": "sleep()"})
    )
    agent.event_manager.add(
        TerminalCommandStarted(command_id="cmd-1", command="sleep 30", working_directory="/")
    )
    session.emit(CancelledUpdate(session_id="session-1", by="user"))
    await bridge.flush()
    closed = [u for _, u in client.updates if isinstance(u, ToolCallProgress)]
    assert {(u.tool_call_id, u.status, u.title) for u in closed} == {
        ("t1", "failed", "python: sleep() (cancelled)"),
        ("cmd-1", "failed", "Cancelled"),
    }
    assert _types(client)[-1] is AgentMessageChunk
    assert _messages(client) == ["Stopped at your request.\n\n"]
    assert bridge._open == {}


async def test_a_question_is_rendered_once_when_the_turn_ends(bridged):
    _agent, session, client, bridge = bridged
    session.emit(
        TurnEndedUpdate(
            session_id="session-1",
            outcome_kind="need_input",
            outcome={"question": "Which branch: main or dev?", "reason": "Both have it."},
        )
    )
    await bridge.flush()
    assert _messages(client) == ["Which branch: main or dev?\n\nBoth have it.\n\n"]


def _status_cards(client: _RecordingClient) -> list[ToolCallStart]:
    """The finished status cards the bridge sends for a turn's return or a summary."""
    return [
        update
        for _, update in client.updates
        if isinstance(update, ToolCallStart) and update.tool_call_id.startswith("status-")
    ]


def _assert_status_card(card: ToolCallStart, title: str, body: str | None) -> None:
    assert card.title == title
    assert (card.kind, card.status) == ("other", "completed")
    if body is None:
        assert not card.content
    else:
        [content] = card.content or []
        assert _content_text(cast(ContentToolCallContent, content)) == body


@pytest.mark.parametrize(
    ("kind", "outcome", "title", "body"),
    [
        ("done", {"explanation": "fixed parse()"}, "Done: fixed parse()", None),
        ("done", {"explanation": ""}, "Done", None),
        ("done", {}, "Done", None),
        (
            "done",
            {"explanation": "fixed parse()\nand its tests"},
            "Done: fixed parse()",
            "fixed parse()\nand its tests",
        ),
        (
            "waiting",
            {"explanation": "tests running", "on": ["jobs", "delegates"]},
            "Waiting: tests running",
            None,
        ),
        ("waiting", {"explanation": "tests running", "on": []}, "Waiting: tests running", None),
        ("waiting", {"explanation": "", "on": ["jobs"]}, "Waiting", None),
    ],
)
async def test_a_done_or_waiting_turn_ends_with_a_status_card(bridged, kind, outcome, title, body):
    _agent, session, client, bridge = bridged
    session.emit(TurnEndedUpdate(session_id="session-1", outcome_kind=kind, outcome=outcome))
    await bridge.flush()
    assert _messages(client) == []  # the return is a card, not chat text
    assert _types(client) == [ToolCallStart]
    [card] = _status_cards(client)
    _assert_status_card(card, title, body)


@pytest.mark.parametrize("kind", ["done", "waiting"])
async def test_a_status_card_follows_the_turns_messages(bridged, kind):
    agent, session, client, bridge = bridged
    session.emit(SimpleNamespace(kind="turn_started", session_id="session-1"))
    agent.event_manager.add(AgentMessage(content="Here is the answer."))
    session.emit(
        TurnEndedUpdate(
            session_id="session-1", outcome_kind=kind, outcome={"explanation": "answered"}
        )
    )
    await bridge.flush()
    assert _messages(client) == ["Here is the answer.\n\n"]  # the reply stays the last message
    assert _types(client)[-2:] == [AgentMessageChunk, ToolCallStart]
    [card] = _status_cards(client)
    _assert_status_card(card, f"{kind.capitalize()}: answered", None)


async def test_each_turn_ends_with_its_own_status_card(bridged):
    agent, session, client, bridge = bridged
    agent.event_manager.add(AgentMessage(content="Started the job."))
    session.emit(
        TurnEndedUpdate(
            session_id="session-1",
            outcome_kind="waiting",
            outcome={"explanation": "job running", "on": ["jobs"]},
        )
    )
    session.emit(
        TurnEndedUpdate(session_id="session-1", outcome_kind="done", outcome={"explanation": "ok"})
    )
    await bridge.flush()
    assert _messages(client) == ["Started the job.\n\n"]
    cards = _status_cards(client)
    assert [card.title for card in cards] == ["Waiting: job running", "Done: ok"]
    assert len({card.tool_call_id for card in cards}) == 2
    assert _types(client) == [AgentMessageChunk, ToolCallStart, ToolCallStart]


@pytest.mark.parametrize("kind", ["done", "waiting"])
async def test_no_status_card_when_silent(bridged, kind):
    agent, session, client, bridge = bridged
    bridge.set_verbosity("silent")
    agent.event_manager.add(AgentMessage(content="Here is the answer."))
    session.emit(
        TurnEndedUpdate(
            session_id="session-1", outcome_kind=kind, outcome={"explanation": "answered"}
        )
    )
    await bridge.flush()
    assert _messages(client) == ["Here is the answer.\n\n"]
    assert _status_cards(client) == []
    assert _types(client) == [AgentMessageChunk]


@pytest.mark.parametrize("level", ["silent", "concise", "verbose"])
async def test_a_summary_is_a_status_card(bridged, level):
    agent, _session, client, bridge = bridged
    agent.event_manager.add(AgentMessage(content="First."))
    agent.event_manager.add(AgentMessage(content="Second."))
    await bridge.flush()
    client.updates.clear()
    bridge.set_verbosity(level)
    # Real collapse emission, not merely a manually added Summary event.
    agent.event_manager.collapse("1", "2", summary_text="Full recap\nMore recap")
    await bridge.flush()
    assert _messages(client) == []
    assert [u for _, u in client.updates if isinstance(u, AgentThoughtChunk)] == []
    cards = _status_cards(client)
    if level == "silent":
        assert client.updates == []
    else:
        [card] = cards
        body = "Full recap\nMore recap" if level == "verbose" else None
        _assert_status_card(card, "Summarized context (1..2)", body)
        assert _types(client) == [ToolCallStart]


async def test_a_failed_turn_closes_its_open_cards_as_unfinished(bridged):
    agent, session, client, bridge = bridged
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="t1", name="execute_python", arguments={"code": "x"})
    )
    session.emit(
        TurnEndedUpdate(session_id="session-1", outcome_kind="error", outcome={"error": "boom"})
    )
    await bridge.flush()
    [progress] = [u for _, u in client.updates if isinstance(u, ToolCallProgress)]
    assert (progress.status, progress.title) == ("failed", "python: x (unfinished)")


async def test_reasoning_becomes_thought_chunks(bridged):
    agent, _session, client, bridge = bridged
    agent.event_manager.add(
        LLMResponse(
            parts=(AssistantReasoning(text="Check the tests first."),),
            usage=LLMUsage(input_tokens=5, output_tokens=5),
        )
    )
    await bridge.flush()
    [thought] = [u for _, u in client.updates if isinstance(u, AgentThoughtChunk)]
    assert cast(TextContentBlock, thought.content).text == "Check the tests first."


async def test_todo_changes_become_plan_updates_after_a_cell(bridged):
    agent, _session, client, bridge = bridged

    def cell(tool_call_id: str) -> None:
        agent.event_manager.add(
            ToolCallEvent(tool_call_id=tool_call_id, name="execute_python", arguments={"code": ""})
        )
        agent.event_manager.add(
            PythonOutput(
                tool_call_id=tool_call_id,
                execution_status=ResultStatus.COMPLETE,
                execution_count=1,
            )
        )

    cell("t0")  # no todos yet: no plan
    first = agent.todo.add("Read the parser")
    second = agent.todo.add("Fix the bug")
    agent.todo.activate(second)
    agent.todo.done(first)
    cell("t1")
    cell("t2")  # unchanged: no second plan
    await bridge.flush()
    plans = [u for _, u in client.updates if isinstance(u, AgentPlanUpdate)]
    assert len(plans) == 1
    assert [(entry.content, entry.status) for entry in plans[0].entries] == [
        ("Read the parser", "completed"),
        ("Fix the bug", "in_progress"),
    ]


async def test_messages_from_other_senders_are_echoed_as_user_chunks(bridged):
    _agent, session, client, bridge = bridged
    for channel, source in (
        ("user_messages", "acp"),  # this adapter's own prompt: the client shows it already
        ("user_messages", "user:declined"),
        ("delegates", "child:helper"),
        ("user_messages", "acp:form-answer"),
        ("user_messages", "parent:root"),
        ("steer", "cli"),
    ):
        session.emit(
            ItemAdmittedUpdate(
                session_id="session-1",
                channel=channel,
                item_id=f"{channel}-{source}",
                source=source,
                preview=f"from {source}",
            )
        )
    await bridge.flush()
    echoed = [
        cast(TextContentBlock, u.content).text
        for _, u in client.updates
        if isinstance(u, UserMessageChunk)
    ]
    assert echoed == ["from acp:form-answer", "from parent:root", "from cli"]


async def test_tool_cards_of_a_child_are_mirrored_under_the_childs_id(tmp_path):
    parent_agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    child_agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    parent = _FakeSession(parent_agent, "parent")
    child = _FakeSession(child_agent, "child-1")
    client = _RecordingClient()
    bridge = ACPEventBridge(
        parent,  # type: ignore[arg-type]
        client,  # type: ignore[arg-type]
        resolve_child=lambda child_id: child if child_id == "child-1" else None,
    )
    parent.emit(
        ChildCreatedUpdate(
            session_id="parent", child_id="child-1", name="helper", depth=1, retained=False
        )
    )
    # The same tool call id in parent and child are different cards.
    for agent in (parent_agent, child_agent):
        agent.event_manager.add(
            ToolCallEvent(tool_call_id="c1", name="execute_python", arguments={"code": "x"})
        )
    child_agent.event_manager.add(
        PythonOutput(tool_call_id="c1", execution_status=ResultStatus.COMPLETE, execution_count=1)
    )
    # A child's own messages are not the parent's conversation.
    child_agent.event_manager.add(AgentMessage(content="child chatter"))
    await bridge.flush()

    [info] = [u for _, u in client.updates if isinstance(u, SessionInfoUpdate)]
    assert info.field_meta == {
        "dev.nooa/children": [
            {"sessionId": "child-1", "name": "helper", "depth": 1, "retained": False}
        ]
    }
    starts = [u.tool_call_id for _, u in client.updates if isinstance(u, ToolCallStart)]
    assert starts == ["c1", "child-1:c1"]
    finished = [u.tool_call_id for _, u in client.updates if isinstance(u, ToolCallProgress)]
    assert finished == ["child-1:c1"]
    assert set(bridge._open) == {("parent", "c1")}
    assert _messages(client) == []

    # When the child closes, the parent stops mirroring it.
    child.emit(ClosedUpdate(session_id="child-1"))
    assert child.listeners == []
    await bridge.close()
    await parent_agent.aclose()
    await child_agent.aclose()


@pytest.mark.parametrize(
    "update",
    [
        CancelledUpdate(session_id="parent", by="user"),
        TurnEndedUpdate(session_id="parent", outcome_kind="error", outcome={"error": "boom"}),
    ],
    ids=["cancelled", "failed-turn"],
)
async def test_ending_the_parents_turn_leaves_a_mirrored_childs_cards_open(tmp_path, update):
    parent_agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    child_agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    parent = _FakeSession(parent_agent, "parent")
    child = _FakeSession(child_agent, "child-1")
    client = _RecordingClient()
    bridge = ACPEventBridge(
        parent,  # type: ignore[arg-type]
        client,  # type: ignore[arg-type]
        resolve_child=lambda child_id: child if child_id == "child-1" else None,
    )
    parent.emit(
        ChildCreatedUpdate(
            session_id="parent", child_id="child-1", name="helper", depth=1, retained=False
        )
    )
    for agent in (parent_agent, child_agent):
        agent.event_manager.add(
            ToolCallEvent(tool_call_id="c1", name="execute_python", arguments={"code": "x"})
        )
    child_agent.event_manager.add(
        TerminalCommandStarted(command_id="cmd-1", command="make", working_directory="/")
    )
    parent.emit(update)
    await bridge.flush()
    closed = [u.tool_call_id for _, u in client.updates if isinstance(u, ToolCallProgress)]
    assert closed == ["c1"]  # the parent's own card only

    # The child goes on running; its real results close its cards, once each.
    child_agent.event_manager.add(
        PythonOutput(tool_call_id="c1", execution_status=ResultStatus.COMPLETE, execution_count=1)
    )
    child_agent.event_manager.add(TerminalCommandFinished(command_id="cmd-1", exit_code=0))
    await bridge.flush()
    child_updates = [
        (u.tool_call_id, u.status)
        for _, u in client.updates
        if isinstance(u, ToolCallProgress) and u.tool_call_id.startswith("child-1:")
    ]
    assert child_updates == [("child-1:c1", "completed"), ("child-1:cmd-1", "completed")]
    await bridge.close()
    await parent_agent.aclose()
    await child_agent.aclose()


async def test_the_bridge_unsubscribes_when_its_session_closes(bridged):
    agent, session, client, bridge = bridged
    session.emit(ClosedUpdate(session_id="session-1"))
    await asyncio.wait_for(bridge.wait_closed(), 5)
    assert session.listeners == []
    agent.event_manager.add(AgentMessage(content="after close"))
    await asyncio.sleep(0)
    assert "after close" not in _messages(client)


async def test_usage_includes_cost_attributed_from_children(bridged):
    agent, session, client, bridge = bridged
    session.info.usage.attributed_cost_usd = 1.0
    agent.event_manager.add(
        LLMResponse(usage=LLMUsage(input_tokens=40, output_tokens=10, cost_usd=0.25))
    )
    await bridge.flush()
    [usage] = [u for _, u in client.updates if isinstance(u, UsageUpdate)]
    assert usage.cost is not None and usage.cost.amount == 1.25
    assert (
        usage.field_meta is not None and "dev.nooa/context" not in usage.field_meta
    )  # no private diagnostics on the wire


async def test_a_resumed_sessions_cost_continues_from_what_it_already_spent(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    session = _FakeSession(agent)
    session.info.usage.cost_usd = 2.0  # spent before this bridge was attached
    client = _RecordingClient()
    bridge = ACPEventBridge(session, client)  # type: ignore[arg-type]
    agent.event_manager.add(
        LLMResponse(usage=LLMUsage(input_tokens=40, output_tokens=10, cost_usd=0.25))
    )
    await bridge.flush()
    [usage] = [u for _, u in client.updates if isinstance(u, UsageUpdate)]
    assert usage.cost is not None and usage.cost.amount == 2.25
    await bridge.close()
    await agent.aclose()


async def test_a_grandchild_is_announced_before_its_mirrored_cards(tmp_path):
    agents = {name: AtomAgent(llm=FakeLLMClient(), cwd=tmp_path) for name in ("p", "c", "g")}
    parent = _FakeSession(agents["p"], "parent")
    sessions = {
        "child-1": _FakeSession(agents["c"], "child-1"),
        "grandchild-1": _FakeSession(agents["g"], "grandchild-1"),
    }
    client = _RecordingClient()
    bridge = ACPEventBridge(
        parent,  # type: ignore[arg-type]
        client,  # type: ignore[arg-type]
        resolve_child=sessions.get,
    )
    parent.emit(
        ChildCreatedUpdate(
            session_id="parent", child_id="child-1", name="helper", depth=1, retained=False
        )
    )
    sessions["child-1"].emit(
        ChildCreatedUpdate(
            session_id="child-1", child_id="grandchild-1", name="scout", depth=2, retained=True
        )
    )
    agents["g"].event_manager.add(
        ToolCallEvent(tool_call_id="c1", name="execute_python", arguments={"code": "x"})
    )
    await bridge.flush()

    infos = [u for _, u in client.updates if isinstance(u, SessionInfoUpdate)]
    assert infos[-1].field_meta == {
        "dev.nooa/children": [
            {"sessionId": "child-1", "name": "helper", "depth": 1, "retained": False},
            {"sessionId": "grandchild-1", "name": "scout", "depth": 2, "retained": True},
        ]
    }
    kinds = [type(u) for _, u in client.updates]
    assert kinds == [SessionInfoUpdate, SessionInfoUpdate, ToolCallStart]
    [start] = [u for _, u in client.updates if isinstance(u, ToolCallStart)]
    assert start.tool_call_id == "grandchild-1:c1"
    await bridge.close()
    for agent in agents.values():
        await agent.aclose()


async def test_detaching_leaves_open_cards_alone_even_if_the_session_closed_first(bridged):
    """close(finish_open=False) wins over a close already started by the session."""
    agent, session, client, bridge = bridged
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="t1", name="execute_python", arguments={"code": "x"})
    )
    session.emit(ClosedUpdate(session_id="session-1"))  # starts a close that finishes cards
    await bridge.close(finish_open=False)
    assert [u for _, u in client.updates if isinstance(u, ToolCallProgress)] == []


async def test_a_long_message_goes_out_as_chunks_under_the_websocket_limit(tmp_path):
    """Clients join chunks; no single message may pass 1 MiB, the WebSocket client default."""
    import json

    from acp import text_block, update_user_message
    from nooa_atom.acp.event_bridge import MAX_CHUNK_CHARS

    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent, "session-1"), client)  # type: ignore[arg-type]
    # Worst case for the wire size: every character needs a six-byte escape.
    long_text = "\x01" * (2 * MAX_CHUNK_CHARS + 5)
    agent.event_manager.add(AgentMessage(content=long_text))
    bridge.publish(update_user_message(text_block("short")))
    await asyncio.wait_for(bridge.flush(), timeout=5)

    agent_chunks = [u for _, u in client.updates if isinstance(u, AgentMessageChunk)]
    assert len(agent_chunks) == 3
    assert "".join(chunk.content.text for chunk in agent_chunks) == long_text + "\n\n"
    for chunk in agent_chunks:
        wire = json.dumps(chunk.model_dump(by_alias=True, exclude_none=True))
        assert len(wire.encode()) < 1024 * 1024
    assert [u.content.text for _, u in client.updates if isinstance(u, UserMessageChunk)] == [
        "short"
    ]
    await bridge.close()
    await agent.aclose()


def test_every_agent_message_ends_its_line():
    """Clients join adjacent agent chunks, and one line break is a soft break in Markdown.

    In Pool 1.0.16 a /usage table after "...billing." rendered as one paragraph
    with its opening fence glued to the text, and "Not posted.\n" followed by
    "Trace viewer:" rendered as "Not posted. Trace viewer:". Every agent
    message therefore ends with a blank line.
    """
    from acp import text_block, update_agent_message, update_agent_thought_text
    from nooa_atom.acp.event_bridge import end_line

    ended = end_line(update_agent_message(text_block("ending in billing.")))
    assert ended.content.text == "ending in billing.\n\n"
    one_break = end_line(update_agent_message(text_block("Not posted.\n")))
    assert one_break.content.text == "Not posted.\n\n"
    already = update_agent_message(text_block("```text\nx\n```\n\n"))
    assert end_line(already) is already
    thought = update_agent_thought_text("thinking")
    assert end_line(thought) is thought


@pytest.mark.parametrize("prior_failure", [False, True], ids=["ack-failed", "ack-skipped"])
async def test_input_ack_failure_is_not_shown_and_explicit_retry_preserves_ids(
    tmp_path, prior_failure
):
    from acp import text_block, update_agent_message
    from nooa_atom.acp.event_bridge import pool_input_event

    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)

    class FlakyClient(_RecordingClient):
        fail = True

        async def session_update(self, session_id, update, **kwargs):
            if self.fail:
                self.fail = False
                raise ConnectionResetError("synthetic send failure")
            await super().session_update(session_id, update, **kwargs)

    client = FlakyClient()
    session = _FakeSession(agent)
    bridge = ACPEventBridge(session, client)  # type: ignore[arg-type]
    try:
        if prior_failure:
            bridge.publish(update_agent_message(text_block("before ack")))
        shown = bridge.client_input_taken("stable-item", "stable-client")
        assert bridge.client_input_taken("stable-item", "stable-client") is shown
        with pytest.raises(ValueError, match="Conflicting"):
            bridge.client_input_taken("stable-item", "different-client")
        session.emit(
            ItemConsumedUpdate(
                session_id=session.id, channel="user_messages", item_id="stable-item"
            )
        )
        with pytest.raises(ConnectionResetError, match="synthetic"):
            await asyncio.wait_for(asyncio.shield(shown), 5)
        assert client.updates == []
        with pytest.raises(RuntimeError, match="Flush"):
            bridge.retry_client_input("stable-item")
        # The associated ack error does not steal flush's stream error.
        with pytest.raises(ConnectionResetError, match="synthetic"):
            await bridge.flush()
        client.fail = True
        retry = bridge.retry_client_input("stable-item")
        with pytest.raises(ValueError, match="not a failed"):
            bridge.retry_client_input("stable-item")
        with pytest.raises(ConnectionResetError, match="synthetic"):
            await asyncio.wait_for(retry, 5)
        with pytest.raises(ConnectionResetError, match="synthetic"):
            await bridge.flush()
        await asyncio.wait_for(bridge.retry_client_input("stable-item"), 5)
        await bridge.flush()
        assert client.updates == [(session.id, pool_input_event("stable-item", "stable-client"))]
        with pytest.raises(ValueError, match="not a failed"):
            bridge.retry_client_input("stable-item")
        bridge.forget_client_input("stable-item")
        with pytest.raises(KeyError):
            bridge.retry_client_input("stable-item")
    finally:
        await bridge.close()
        await agent.aclose()


@pytest.mark.parametrize("ack_in_flight", [False, True], ids=["queued", "in-flight"])
async def test_pump_death_fails_input_ack_and_late_registration(tmp_path, ack_in_flight):
    from acp import text_block, update_agent_message

    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)

    class DyingClient:
        async def session_update(self, session_id, update, **kwargs):
            raise asyncio.CancelledError()

    session = _FakeSession(agent)
    bridge = ACPEventBridge(session, DyingClient())  # type: ignore[arg-type]
    try:
        if not ack_in_flight:
            bridge.publish(update_agent_message(text_block("before ack")))
        shown = bridge.client_input_taken("item", "client")
        session.emit(
            ItemConsumedUpdate(session_id=session.id, channel="user_messages", item_id="item")
        )
        with pytest.raises(RuntimeError, match="bridge stopped"):
            await asyncio.wait_for(shown, 5)
        with pytest.raises(RuntimeError, match="bridge stopped"):
            await asyncio.wait_for(bridge.flush(), 5)
        with pytest.raises(RuntimeError, match="bridge stopped"):
            await bridge.client_input_taken("late", "client-late")
        await asyncio.wait_for(bridge.close(), 5)
        with pytest.raises(RuntimeError, match="bridge stopped"):
            await bridge.client_input_taken("closed", "client-closed")
    finally:
        await bridge.close()
        await agent.aclose()


async def test_abandoned_input_and_flush_failures_do_not_leak_future_exceptions(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)

    class FailingClient(_BlockingClient):
        async def session_update(self, session_id, update, **kwargs):
            self.started.set()
            await self.release.wait()
            raise ConnectionResetError("synthetic abandoned send")

    client = FailingClient()
    session = _FakeSession(agent)
    bridge = ACPEventBridge(session, client)  # type: ignore[arg-type]
    loop = asyncio.get_running_loop()
    errors = []
    old_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: errors.append(context))
    try:
        # Abandon the ack future, as a request can when its outcome wins/cancels.
        bridge.client_input_taken("abandoned", "client")
        session.emit(
            ItemConsumedUpdate(session_id=session.id, channel="user_messages", item_id="abandoned")
        )
        flush = asyncio.create_task(bridge.flush())
        await client.started.wait()
        flush.cancel()
        with pytest.raises(asyncio.CancelledError):
            await flush
        client.release.set()
        await bridge.flush()
        bridge.forget_client_input("abandoned")
        await bridge.close()
        await asyncio.sleep(0)  # completion callbacks, not a transport wait
        assert errors == []
    finally:
        loop.set_exception_handler(old_handler)
        await bridge.close()
        await agent.aclose()


async def test_late_registration_and_registered_consumption_survive_recent_id_eviction(bridged):
    _agent, session, client, bridge = bridged
    session.emit(ItemConsumedUpdate(session_id=session.id, channel="user_messages", item_id="late"))
    late = bridge.client_input_taken("late", "client-late")
    tracked = bridge.client_input_taken("tracked", "client-tracked")
    session.emit(ItemConsumedUpdate(session_id=session.id, channel="steer", item_id="tracked"))
    for i in range(300):
        session.emit(
            ItemConsumedUpdate(session_id=session.id, channel="user_messages", item_id=str(i))
        )
    assert "tracked" not in bridge._taken
    assert bridge.client_input_was_taken("tracked")
    await asyncio.wait_for(asyncio.gather(late, tracked), 5)
    session.emit(
        ItemConsumedUpdate(session_id=session.id, channel="user_messages", item_id="tracked")
    )
    await bridge.flush()
    acks = [_ack_meta(u) for _, u in client.updates if isinstance(u, SessionInfoUpdate)]
    assert len(acks) == 2
    assert [meta["poolside/clientInputId"] for meta in acks] == ["client-late", "client-tracked"]


@pytest.mark.parametrize("consume", ["get", "drain"])
async def test_real_channel_consumption_sends_one_ack(make_session, consume):
    session, _llm = make_session(start=False)
    client = _RecordingClient()
    bridge = ACPEventBridge(session, client)  # type: ignore[arg-type]
    try:
        receipt = await session.submit("multiline\ninput", source="acp")
        shown = bridge.client_input_taken(receipt.item_id, "client")
        channel = session._agent.queue_manager.get_channel("user_messages")
        if consume == "get":
            assert await session._agent.user_messages.get() == "multiline\ninput"
        else:
            assert channel.drain() == ["multiline\ninput"]
        await asyncio.wait_for(shown, 5)
        await bridge.flush()
        assert [_ack_meta(u) for _, u in client.updates] == [
            {"poolside/clientInputId": "client", "poolside/inputEventId": receipt.item_id}
        ]
        from nooa_atom.session.store import SessionStore

        assert (
            len(
                SessionStore._read_rows(
                    session.handle.path, event_types=frozenset({"ItemConsumed"})
                )
            )
            == 1
        )
    finally:
        await bridge.close()


async def test_live_echo_dedup_is_source_aware_and_not_bounded_by_recent_consumption(bridged):
    _agent, session, client, bridge = bridged

    def admit(item_id, source, channel="user_messages"):
        session.emit(
            ItemAdmittedUpdate(
                session_id=session.id,
                item_id=item_id,
                source=source,
                channel=channel,
                preview="same text",
                text="full\ntext",
            )
        )

    admit("injected", "acp:inject", "steer")
    for i in range(300):
        admit(str(i), "acp")  # no prompt echo and no dedup poisoning
    admit("injected", "acp:inject")
    admit("other", "acp:inject")  # distinct ID, identical text
    admit("form", "acp")
    admit("form", "acp:form-answer")
    admit("channel", "acp:inject", "delegates")
    admit("channel", "acp:inject")
    await bridge.flush()
    assert [u.content.text for _, u in client.updates if isinstance(u, UserMessageChunk)] == [
        "full\ntext",
        "full\ntext",
        "full\ntext",
        "full\ntext",
    ]


@pytest.mark.parametrize("phase", ["never-taken", "queued", "in-flight"])
@pytest.mark.parametrize("send_failure", [False, True])
async def test_cancelled_pool_request_does_not_retract_consumed_ack(tmp_path, phase, send_failure):
    from acp import text_block, update_agent_message
    from nooa_atom.acp.event_bridge import pool_input_event
    from nooa_atom.acp.server import AtomACPAgent
    from nooa_atom.session.items import Receipt

    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    submitted = asyncio.Event()
    outcome = asyncio.get_running_loop().create_future()

    class SessionWithInput(_FakeSession):
        async def submit(self, text, source):
            submitted.set()
            return Receipt(
                session_id=self.id, channel="user_messages", item_id="owed", delivered="queued"
            )

        async def outcome(self, item_id):
            return await asyncio.shield(outcome)

    class GatedClient(_RecordingClient):
        def __init__(self):
            super().__init__()
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def session_update(self, session_id, update, **kwargs):
            is_ack = isinstance(update, SessionInfoUpdate)
            if (phase == "queued" and not is_ack) or (phase == "in-flight" and is_ack):
                self.started.set()
                await self.release.wait()
            if is_ack and send_failure:
                raise ConnectionResetError("synthetic cancelled waiter ack")
            await super().session_update(session_id, update, **kwargs)

    session = SessionWithInput(agent)
    client = GatedClient()
    bridge = ACPEventBridge(session, client)  # type: ignore[arg-type]
    adapter = SimpleNamespace(
        _followed=lambda _id: (session, bridge),
        _open={},
        _followers={},
        _prompt_text=AtomACPAgent._prompt_text,
    )
    try:
        if phase == "queued":
            bridge.publish(update_agent_message(text_block("gated preceding update")))
            await asyncio.wait_for(client.started.wait(), 5)
        request = asyncio.create_task(
            AtomACPAgent._pool_steer(
                cast(AtomACPAgent, adapter),
                {
                    "sessionId": session.id,
                    "inputId": "client-owed",
                    "prompt": [{"type": "text", "text": "message"}],
                },
            )
        )
        await asyncio.wait_for(submitted.wait(), 5)
        if phase != "never-taken":
            session.emit(
                ItemConsumedUpdate(session_id=session.id, channel="user_messages", item_id="owed")
            )
        if phase == "in-flight":
            await asyncio.wait_for(client.started.wait(), 5)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert not outcome.cancelled()
        outcome.set_result(None)
        client.release.set()
        if phase != "never-taken" and send_failure:
            with pytest.raises(ConnectionResetError, match="synthetic cancelled waiter"):
                await asyncio.wait_for(bridge.flush(), 5)
            assert bridge.client_input_was_taken("owed")
            client.session_update = _RecordingClient.session_update.__get__(client)
            await bridge.retry_client_input("owed")
            bridge.forget_client_input("owed")
        else:
            await asyncio.wait_for(bridge.flush(), 5)
        acks = [u for _, u in client.updates if isinstance(u, SessionInfoUpdate)]
        assert acks == ([] if phase == "never-taken" else [pool_input_event("owed", "client-owed")])
        if phase == "never-taken":
            # Request cancellation did not withdraw the admission: later
            # consumption must still acknowledge its original client ID.
            client.session_update = _RecordingClient.session_update.__get__(client)
            session.emit(
                ItemConsumedUpdate(
                    session_id=session.id,
                    channel="user_messages",
                    item_id="owed",
                )
            )
            await bridge.flush()
            acks = [u for _, u in client.updates if isinstance(u, SessionInfoUpdate)]
            assert acks == [pool_input_event("owed", "client-owed")]
        assert bridge._client_inputs == {}
    finally:
        await bridge.close()
        await agent.aclose()


async def test_evicted_unregistered_input_is_not_claimed_shown(bridged):
    _agent, session, client, bridge = bridged
    for i in range(257):
        session.emit(
            ItemConsumedUpdate(session_id=session.id, channel="user_messages", item_id=str(i))
        )
    # No authoritative history lookup: outside the documented recent-ID window
    # the bridge cannot infer consumption. It must not resolve shown successfully.
    shown = bridge.client_input_taken("0", "too-late")
    await bridge.flush()
    assert not shown.done()
    assert not bridge.client_input_was_taken("0")
    assert client.updates == []
    bridge.forget_client_input("0")
    assert shown.cancelled()


@pytest.mark.parametrize("level", ["silent", "concise", "verbose"])
@pytest.mark.parametrize("tool_name", ["execute_python", "python_cell"])
async def test_activity_verbosity(tmp_path, level, tool_name):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    session = _FakeSession(agent)
    bridge = ACPEventBridge(session, cast(Client, client))
    assert bridge.verbosity == "verbose"
    bridge.set_verbosity(level)
    code = "# Inspect the repository\nprint('private output')"
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="cell", name=tool_name, arguments={"code": code})
    )
    agent.event_manager.add(
        TerminalCommandStarted(command_id="bash", command="ls", working_directory="/")
    )
    agent.event_manager.add(TerminalCommandOutput(command_id="bash", stdout="files"))
    agent.event_manager.add(TerminalCommandFinished(command_id="bash", exit_code=0))
    agent.event_manager.add(
        FileEdit(path="/file.py", operation="update", old_text="old", new_text="new")
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="cell",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="private output",
            value={"detail": "hidden"},
        )
    )
    agent.event_manager.add(LLMResponse(parts=(AssistantReasoning(text="Long reasoning"),)))
    # Real collapse emission, not merely a manually added Summary event.
    agent.event_manager.collapse("1", "2", summary_text="Full recap\nMore recap")
    agent.event_manager.add(AgentMessage(content="User-facing answer\nStill visible"))
    session.emit(
        TurnEndedUpdate(
            session_id=session.id,
            outcome_kind="done",
            outcome={
                "explanation": "Task completed\nMore details",
                "result": {"evidence": "all details"},
            },
        )
    )
    await bridge.flush()
    updates = [u for _, u in client.updates]
    thoughts = [u.content.text for u in updates if isinstance(u, AgentThoughtChunk)]
    status = _status_cards(client)
    cards = [
        u for u in updates if isinstance(u, (ToolCallStart, ToolCallProgress)) and u not in status
    ]
    assert [u.content.text for u in updates if isinstance(u, AgentMessageChunk)] == [
        "User-facing answer\nStill visible\n\n"
    ]
    if level == "silent":
        assert thoughts == []
        assert cards == []
        assert status == []
    else:
        # The summary and the turn's return are status cards, around the reply.
        assert [card.title for card in status] == [
            "Summarized context (1..2)",
            "Done: Task completed",
        ]
        summary_body = "Full recap\nMore recap" if level == "verbose" else None
        _assert_status_card(status[0], "Summarized context (1..2)", summary_body)
        _assert_status_card(status[1], "Done: Task completed", "Task completed\nMore details")
        assert updates.index(status[0]) < len(updates) - 2
        assert isinstance(updates[-2], AgentMessageChunk) and updates[-1] is status[1]
    if level == "concise":
        assert thoughts == []
        assert [type(card) for card in cards] == [ToolCallStart, ToolCallProgress]
        assert [card.status for card in cards] == ["in_progress", "completed"]
        for card in cards:
            assert card.title == "python: # Inspect the repository"
            assert card.raw_input == {"code": code}
            assert card.content is not None
        assert len(_card_content(cards[0])) == 1
        assert len(_card_content(cards[1])) == 2
        assert "private output" in _card_text(cards[1], 1)
    elif level == "verbose":
        assert len(cards) == 6  # Python start/end, Bash start/output/end, diff
        assert thoughts == ["Long reasoning"]  # neither summary nor return is a thought
    await bridge.close()
    await agent.aclose()


@pytest.mark.parametrize("level", ["silent", "concise"])
async def test_reduced_detail_ignores_setup_synthetic_and_truncation(tmp_path, level):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent), cast(Client, client))
    bridge.set_verbosity(level)
    for metadata in ({"prefill": True}, {"synthetic": True}):
        agent.event_manager.add(
            ToolCallEvent(
                tool_call_id="internal",
                name="execute_python",
                arguments={"code": "# not executed"},
                metadata=metadata,
            )
        )
    agent.event_manager.add(Summary(summary_tag="1..2", replaced_range=(1, 2), source_call_ids=[]))
    await bridge.flush()
    assert client.updates == []
    await bridge.close()
    await agent.aclose()


async def test_changing_detail_closes_open_cards_and_suppresses_late_output(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent), cast(Client, client))
    agent.event_manager.add(
        TerminalCommandStarted(command_id="bash", command="make", working_directory="/")
    )
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="cell", name="python_cell", arguments={"code": "await build()"})
    )
    bridge.set_verbosity("silent")
    await bridge.flush()
    assert len(client.updates) == 4
    assert all(
        isinstance(u, ToolCallProgress) and u.status == "failed" for _, u in client.updates[2:]
    )
    client.updates.clear()
    bridge.set_verbosity("verbose")
    agent.event_manager.add(TerminalCommandFinished(command_id="bash", exit_code=0))
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="cell",
            stdout="late output",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
        )
    )
    await bridge.flush()
    assert client.updates == []
    with pytest.raises(ValueError):
        bridge.set_verbosity("wrong")
    assert bridge.verbosity == "verbose"
    await bridge.close()
    await agent.aclose()


@pytest.mark.parametrize("level", ["silent", "concise", "verbose"])
@pytest.mark.parametrize("kind", ["waiting", "need_input"])
async def test_return_activity_does_not_hide_questions(tmp_path, level, kind):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    session = _FakeSession(agent)
    bridge = ACPEventBridge(session, cast(Client, client))
    bridge.set_verbosity(level)
    outcome = (
        {"explanation": "Waiting for review\nMore detail", "on": ["delegates"]}
        if kind == "waiting"
        else {"question": "Which target?\nFull question", "reason": "Both build."}
    )
    session.emit(TurnEndedUpdate(session_id=session.id, outcome_kind=kind, outcome=outcome))
    await bridge.flush()
    thoughts = [u.content.text for _, u in client.updates if isinstance(u, AgentThoughtChunk)]
    assert thoughts == []  # the return is never a thought
    answers = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)]
    status = _status_cards(client)
    if kind == "need_input":
        # A question is always the agent's text, at every level, and gets no card.
        assert answers == ["Which target?\nFull question\n\nBoth build.\n\n"]
        assert status == []
        assert _types(client) == [AgentMessageChunk]
    else:
        assert answers == []
        if level == "silent":
            assert client.updates == []
        else:
            [card] = status
            _assert_status_card(
                card, "Waiting: Waiting for review", "Waiting for review\nMore detail"
            )
    await bridge.close()
    await agent.aclose()


@pytest.mark.parametrize("level", ["silent", "concise"])
async def test_reduced_child_activity_preserves_attribution(tmp_path, level):
    agents = {name: AtomAgent(llm=FakeLLMClient(), cwd=tmp_path) for name in ("p", "c", "g")}
    parent = _FakeSession(agents["p"], "parent")
    sessions = {
        "child": _FakeSession(agents["c"], "child"),
        "grandchild": _FakeSession(agents["g"], "grandchild"),
    }
    client = _RecordingClient()
    bridge = ACPEventBridge(parent, cast(Client, client), resolve_child=sessions.get)
    bridge.set_verbosity(level)
    parent.emit(
        ChildCreatedUpdate(
            session_id="parent", child_id="child", name="helper", depth=1, retained=False
        )
    )
    sessions["child"].emit(
        ChildCreatedUpdate(
            session_id="child", child_id="grandchild", name="scout", depth=2, retained=False
        )
    )
    for name in ("p", "c", "g"):
        agents[name].event_manager.add(
            ToolCallEvent(
                tool_call_id="cell",
                name="python_cell",
                arguments={"code": "# inspect\nprint('detail')"},
            )
        )
    agents["g"].event_manager.add(
        Summary(
            summary_tag="1..2",
            replaced_range=(1, 2),
            summary_text="Child summary",
            source_call_ids=[],
        )
    )
    agents["c"].event_manager.add(AgentMessage(content="Child answer"))
    sessions["child"].emit(
        TurnEndedUpdate(
            session_id="child", outcome_kind="done", outcome={"explanation": "Child result"}
        )
    )
    await bridge.flush()
    thoughts = [u.content.text for _, u in client.updates if isinstance(u, AgentThoughtChunk)]
    assert thoughts == []
    assert not any(isinstance(u, AgentMessageChunk) for _, u in client.updates)
    cards = [u for _, u in client.updates if isinstance(u, (ToolCallStart, ToolCallProgress))]
    if level == "concise":
        assert [type(c) for c in cards] == [
            ToolCallStart,
            ToolCallStart,
            ToolCallStart,
            ToolCallProgress,
        ]
        assert len({c.tool_call_id for c in cards}) == 3
        assert cards[0].tool_call_id.startswith("concise-python-")
        assert [c.title for c in cards[:3]] == [
            "python: # inspect",
            "python [helper · child]: # inspect",
            "python [scout · grandchi]: # inspect",
        ]
        assert cards[3].tool_call_id == cards[1].tool_call_id
        assert cards[3].status == "failed"
        assert all(c.raw_input == {"code": "# inspect\nprint('detail')"} for c in cards[:3])
    else:
        assert cards == []
    await bridge.close()
    for agent in agents.values():
        await agent.aclose()


@pytest.mark.parametrize(
    "status", [ResultStatus.COMPLETE, ResultStatus.ERROR, ResultStatus.CANCELLED]
)
async def test_rolling_python_output_keeps_full_detail_and_status(tmp_path, status):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent), cast(Client, client))
    bridge.set_verbosity("concise")
    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="cell",
            name="python_cell",
            arguments={"code": "\n# Check status\nprint('private source')"},
        )
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="cell",
            execution_status=status,
            execution_count=1,
            stdout="private stdout",
            stderr="private stderr",
            error="private error",
            value={"private": "value"},
        )
    )
    await bridge.flush()
    [start, end] = [u for _, u in client.updates]
    assert isinstance(start, ToolCallStart) and isinstance(end, ToolCallProgress)
    assert start.tool_call_id == end.tool_call_id
    assert start.tool_call_id.startswith("concise-python-")
    assert start.kind == "other" and start.status == "in_progress"
    assert end.status == ("completed" if status == ResultStatus.COMPLETE else "failed")
    suffix = (
        " (cancelled)"
        if status == ResultStatus.CANCELLED
        else " (failed)"
        if status == ResultStatus.ERROR
        else ""
    )
    assert end.title == "python: # Check status" + suffix
    for update in (start, end):
        assert update.raw_input == {"code": "\n# Check status\nprint('private source')"}
        assert update.content is not None
    assert len(_card_content(start)) == 1
    assert len(_card_content(end)) == 2
    output = _card_text(end, 1)
    assert all(
        text in output for text in ("private stdout", "private stderr", "private error", "value")
    )
    await bridge.close()
    await agent.aclose()


@pytest.mark.parametrize("finish", ["cancel", "close", "silent", "verbose"])
async def test_rolling_python_cleanup_finishes_display_and_ignores_late_output(tmp_path, finish):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent), cast(Client, client))
    bridge.set_verbosity("concise")
    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="cell", name="python_cell", arguments={"code": "# Check status\nprivate()"}
        )
    )
    if finish == "cancel":
        bridge.fail_open_tools("private failure reason", title="Cancelled")
    elif finish == "close":
        await bridge.close()
    else:
        bridge.set_verbosity(finish)
    await bridge.flush()
    [start, end] = [u for _, u in client.updates]
    assert isinstance(start, ToolCallStart) and isinstance(end, ToolCallProgress)
    assert end.status == "failed"
    assert end.content is not None and len(_card_content(end)) == 2
    assert "private()" in _card_text(end, 0)
    assert start.raw_input == {"code": "# Check status\nprivate()"}
    client.updates.clear()
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="cell",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="private late output",
        )
    )
    await bridge.flush()
    assert client.updates == []
    await bridge.close()
    await agent.aclose()


async def test_rolling_full_card_keeps_bounded_title_and_full_body(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent), cast(Client, client))
    bridge.set_verbosity("concise")
    first = 'res = await self.shell.run("' + "command; " * 100 + '")'
    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="cell", name="python_cell", arguments={"code": first + "\nprivate()"}
        )
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="cell",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="private output",
        )
    )
    await bridge.flush()
    [start, end] = [u for _, u in client.updates]
    assert isinstance(start, ToolCallStart) and isinstance(end, ToolCallProgress)
    assert start.title == end.title == "python: " + first[:79] + "…"
    for update in (start, end):
        wire = update.model_dump(mode="json", by_alias=True, exclude_none=True)
        assert "content" in wire
        assert wire["rawInput"]["code"] == first + "\nprivate()"
    assert "private output" in _card_text(end, 1)
    await bridge.close()
    await agent.aclose()


async def test_concise_replaces_one_full_card_and_clears_previous_output(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    session = _FakeSession(agent)
    bridge = ACPEventBridge(session, cast(Client, client))
    bridge.set_verbosity("concise")
    for number in (1, 2, 3):
        code = f"# Step {number}\nprint({number})"
        agent.event_manager.add(
            ToolCallEvent(
                tool_call_id=f"cell-{number}", name="python_cell", arguments={"code": code}
            )
        )
        agent.event_manager.add(
            PythonOutput(
                tool_call_id=f"cell-{number}",
                execution_status=ResultStatus.COMPLETE,
                execution_count=number,
                stdout=f"output-{number}",
                value=number,
            )
        )
    await bridge.flush()
    cards = [u for _, u in client.updates if isinstance(u, (ToolCallStart, ToolCallProgress))]
    assert len(cards) == 6
    assert sum(isinstance(u, ToolCallStart) for u in cards) == 1
    assert len({u.tool_call_id for u in cards}) == 1
    assert [u.status for u in cards] == ["in_progress", "completed"] * 3
    for index, card in enumerate(cards):
        number = index // 2 + 1
        assert card.title == f"python: # Step {number}"
        assert card.raw_input == {"code": f"# Step {number}\nprint({number})"}
        if index % 2 == 0:
            assert len(_card_content(card)) == 1  # replacement drops old output
        else:
            assert len(_card_content(card)) == 2
            output = _card_text(card, 1)
            assert f"output-{number}" in output and f"Out[{number}]: {number}" in output
    await bridge.close()
    await agent.aclose()


async def test_independent_child_results_do_not_replace_parent_card(tmp_path):
    agents = {name: AtomAgent(llm=FakeLLMClient(), cwd=tmp_path) for name in ("p", "c")}
    parent = _FakeSession(agents["p"], "parent")
    child = _FakeSession(agents["c"], "child")
    client = _RecordingClient()
    bridge = ACPEventBridge(parent, cast(Client, client), resolve_child=lambda _: child)
    bridge.set_verbosity("concise")
    parent.emit(
        ChildCreatedUpdate(
            session_id="parent", child_id="child", name="helper", depth=1, retained=False
        )
    )
    for name in ("c", "p"):
        agents[name].event_manager.add(
            ToolCallEvent(
                tool_call_id="same-cell-id",
                name="python_cell",
                arguments={"code": f"# owner {name}\nprint('{name}')"},
            )
        )
    agents["c"].event_manager.add(
        PythonOutput(
            tool_call_id="same-cell-id",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="stale child output",
        )
    )
    child.emit(ClosedUpdate(session_id="child"))
    agents["p"].event_manager.add(
        PythonOutput(
            tool_call_id="same-cell-id",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="current parent output",
        )
    )
    await bridge.flush()
    cards = [u for _, u in client.updates if isinstance(u, (ToolCallStart, ToolCallProgress))]
    assert len(cards) == 4
    assert [type(u) for u in cards] == [
        ToolCallStart,
        ToolCallStart,
        ToolCallProgress,
        ToolCallProgress,
    ]
    assert cards[0].tool_call_id == cards[2].tool_call_id
    assert cards[1].tool_call_id == cards[3].tool_call_id != cards[0].tool_call_id
    assert cards[0].title == cards[2].title == "python [helper · child]: # owner c"
    assert cards[1].title == cards[3].title == "python: # owner p"
    assert "current parent output" in _card_text(cards[3], 1)
    assert "stale child output" in _card_text(cards[2], 1)
    assert "stale child output" not in str(cards[3])
    await bridge.close()
    for agent in agents.values():
        await agent.aclose()


@pytest.mark.parametrize(
    "boundary", ["done", "waiting", "need_input", "error", "cancelled", "turn_started", "verbosity"]
)
async def test_rolling_slot_resets_with_fresh_ids_and_ignores_late_results(tmp_path, boundary):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    session = _FakeSession(agent)
    bridge = ACPEventBridge(session, cast(Client, client))
    bridge.set_verbosity("concise")
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="same-id", name="python_cell", arguments={"code": "# first"})
    )
    if boundary == "turn_started":
        session.emit(TurnStartedUpdate(session_id=session.id))
    elif boundary == "verbosity":
        bridge.set_verbosity("verbose")
        bridge.set_verbosity("concise")
    else:
        session.emit(
            TurnEndedUpdate(
                session_id=session.id,
                outcome_kind=boundary,
                outcome={"explanation": "Finished", "question": "Choose?"},
            )
        )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="same-id",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="late output",
        )
    )
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="new-id", name="python_cell", arguments={"code": "# second"})
    )
    await bridge.flush()
    # The turn's own status card is not part of the rolling slot.
    status = _status_cards(client)
    expected = {"done": ["Done: Finished"], "waiting": ["Waiting: Finished"]}
    assert [card.title for card in status] == expected.get(boundary, [])
    cards = [
        u
        for _, u in client.updates
        if isinstance(u, (ToolCallStart, ToolCallProgress)) and u not in status
    ]
    assert [type(u) for u in cards] == [ToolCallStart, ToolCallProgress, ToolCallStart]
    assert cards[0].tool_call_id == cards[1].tool_call_id != cards[2].tool_call_id
    assert cards[1].status == "failed"
    assert "late output" not in str(cards)
    await bridge.close()
    await agent.aclose()


async def test_child_turn_end_closes_only_its_rolling_card(tmp_path):
    agents = {name: AtomAgent(llm=FakeLLMClient(), cwd=tmp_path) for name in ("p", "c")}
    parent = _FakeSession(agents["p"], "parent")
    child = _FakeSession(agents["c"], "child")
    client = _RecordingClient()
    bridge = ACPEventBridge(parent, cast(Client, client), resolve_child=lambda _: child)
    bridge.set_verbosity("concise")
    parent.emit(
        ChildCreatedUpdate(
            session_id="parent", child_id="child", name="helper", depth=1, retained=False
        )
    )
    agents["c"].event_manager.add(
        ToolCallEvent(
            tool_call_id="cell", name="python_cell", arguments={"code": "# child running"}
        )
    )
    # Child turn completion finalizes its own card, independently of the parent.
    child.emit(TurnEndedUpdate(session_id="child", outcome_kind="done"))
    parent.emit(
        TurnEndedUpdate(
            session_id="parent",
            outcome_kind="waiting",
            outcome={"explanation": "Waiting for child", "on": ["delegates"]},
        )
    )
    agents["c"].event_manager.add(
        PythonOutput(
            tool_call_id="cell",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="late child result",
        )
    )
    await bridge.flush()
    # Only the parent's return gets a status card; it is not the child's rolling card.
    status = _status_cards(client)
    assert [card.title for card in status] == ["Waiting: Waiting for child"]
    cards = [
        u
        for _, u in client.updates
        if isinstance(u, (ToolCallStart, ToolCallProgress)) and u not in status
    ]
    assert len(cards) == 2
    assert cards[0].tool_call_id == cards[1].tool_call_id
    assert cards[1].status == "failed"
    child_title = cards[1].title
    assert child_title is not None and "child" in child_title
    assert "late child result" not in str(cards)
    await bridge.close()
    for agent in agents.values():
        await agent.aclose()


async def test_reused_execution_id_cannot_pair_old_output_with_new_source(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    session = _FakeSession(agent)
    bridge = ACPEventBridge(session, cast(Client, client))
    bridge.set_verbosity("concise")
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="same-id", name="python_cell", arguments={"code": "# old"})
    )
    session.emit(TurnStartedUpdate(session_id=session.id))
    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="same-id", name="python_cell", arguments={"code": "# ambiguous new"}
        )
    )
    for output in ("stale old result", "ambiguous new result"):
        agent.event_manager.add(
            PythonOutput(
                tool_call_id="same-id",
                execution_status=ResultStatus.COMPLETE,
                execution_count=1,
                stdout=output,
            )
        )
    await bridge.flush()
    cards = [u for _, u in client.updates if isinstance(u, (ToolCallStart, ToolCallProgress))]
    assert len(cards) == 2  # reused ids are ignored rather than misattributed
    assert "ambiguous new" not in str(cards)
    assert "stale old result" not in str(cards)
    await bridge.close()
    await agent.aclose()


async def test_failed_rolling_start_recovery_opens_fresh_card(tmp_path):
    class FailOnceClient(_RecordingClient):
        def __init__(self):
            super().__init__()
            self.fail = True

        async def session_update(self, session_id, update, **kwargs):
            if self.fail:
                self.fail = False
                raise ConnectionResetError("test send failure")
            await super().session_update(session_id, update, **kwargs)

    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = FailOnceClient()
    bridge = ACPEventBridge(_FakeSession(agent), cast(Client, client))
    bridge.set_verbosity("concise")
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="old", name="python_cell", arguments={"code": "# failed send"})
    )
    with pytest.raises(ConnectionResetError):
        await bridge.flush()
    # The old execution's output must not update an unconfirmed display card.
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="old",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="old output",
        )
    )
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="new", name="python_cell", arguments={"code": "# recovered"})
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="new",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="new output",
        )
    )
    await bridge.flush()
    [start, end] = [
        u for _, u in client.updates if isinstance(u, (ToolCallStart, ToolCallProgress))
    ]
    assert isinstance(start, ToolCallStart)
    assert isinstance(end, ToolCallProgress)
    assert start.tool_call_id == end.tool_call_id
    assert start.title == end.title == "python: # recovered"
    assert "new output" in _card_text(end, 1)
    await bridge.close()
    await agent.aclose()


async def test_failed_epoch_updates_queued_after_flush_are_not_delivered(tmp_path):
    class GatedFailureClient(_RecordingClient):
        def __init__(self):
            super().__init__()
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.fail = True

        async def session_update(self, session_id, update, **kwargs):
            if self.fail:
                self.fail = False
                self.started.set()
                await self.release.wait()
                raise ConnectionResetError("failed initial start")
            await super().session_update(session_id, update, **kwargs)

    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = GatedFailureClient()
    bridge = ACPEventBridge(_FakeSession(agent), cast(Client, client))
    bridge.set_verbosity("concise")
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="a", name="python_cell", arguments={"code": "# A"})
    )
    await asyncio.wait_for(client.started.wait(), 5)
    flush = asyncio.create_task(bridge.flush())
    # Establish the marker before admitting the concurrent replacement.
    await asyncio.sleep(0)
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="b", name="python_cell", arguments={"code": "# B"})
    )
    client.release.set()
    with pytest.raises(ConnectionResetError):
        await asyncio.wait_for(flush, 5)
    await bridge.flush()
    assert client.updates == []  # no stale progress after the recovery marker
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="c", name="python_cell", arguments={"code": "# C"})
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="c",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="C output",
        )
    )
    await bridge.flush()
    [start, end] = [u for _, u in client.updates]
    assert isinstance(start, ToolCallStart) and isinstance(end, ToolCallProgress)
    assert start.tool_call_id == end.tool_call_id
    assert start.title == end.title == "python: # C"
    await bridge.close()
    await agent.aclose()


async def test_verbose_execution_id_is_not_readmitted_as_rolling_cell(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent), cast(Client, client))
    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="same", name="python_cell", arguments={"code": "# old verbose source"}
        )
    )
    bridge.set_verbosity("concise")
    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="same", name="python_cell", arguments={"code": "# new concise source"}
        )
    )
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="same",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="STALE OLD RESULT",
        )
    )
    await bridge.flush()
    cards = [u for _, u in client.updates if isinstance(u, (ToolCallStart, ToolCallProgress))]
    assert len(cards) == 2
    assert "new concise source" not in str(cards)
    assert "STALE OLD RESULT" not in str(cards)
    await bridge.close()
    await agent.aclose()


@pytest.mark.parametrize(
    "name, label",
    [
        (None, "helper"),
        ("  ", "helper"),
        ("  test\n runner  ", "test runner"),
        ("x" * 80, "x" * 40),
    ],
)
async def test_helper_card_titles_use_name_and_short_id(tmp_path, name, label):
    agents = [AtomAgent(llm=FakeLLMClient(), cwd=tmp_path) for _ in range(2)]
    parent = _FakeSession(agents[0], "parent")
    child = _FakeSession(agents[1], "abcdef12-long-child-session-id")
    client = _RecordingClient()
    bridge = ACPEventBridge(parent, cast(Client, client), resolve_child=lambda _: child)
    bridge.set_verbosity("concise")
    parent.emit(
        ChildCreatedUpdate(
            session_id="parent", child_id=child.id, name=name, depth=1, retained=False
        )
    )
    agents[1].event_manager.add(
        ToolCallEvent(tool_call_id="cell", name="python_cell", arguments={"code": "# work"})
    )
    agents[1].event_manager.add(
        PythonOutput(
            tool_call_id="cell",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="result",
        )
    )
    await bridge.flush()
    cards = [u for _, u in client.updates if isinstance(u, (ToolCallStart, ToolCallProgress))]
    assert [u.title for u in cards] == [f"python [{label} · abcdef12]: # work"] * 2
    assert cards[0].tool_call_id == cards[1].tool_call_id
    await bridge.close()
    for agent in agents:
        await agent.aclose()


async def test_multiple_helpers_replace_only_their_own_full_card(tmp_path):
    ids = ("parent", "abcdef12-child-one", "fedcba98-child-two", "12345678-grandchild")
    agents = {sid: AtomAgent(llm=FakeLLMClient(), cwd=tmp_path) for sid in ids}
    sessions = {sid: _FakeSession(agent, sid) for sid, agent in agents.items()}
    client = _RecordingClient()
    bridge = ACPEventBridge(sessions["parent"], cast(Client, client), resolve_child=sessions.get)
    bridge.set_verbosity("concise")
    for sid in ids[1:3]:
        sessions["parent"].emit(
            ChildCreatedUpdate(
                session_id="parent", child_id=sid, name="reviewer", depth=1, retained=False
            )
        )
    sessions[ids[1]].emit(
        ChildCreatedUpdate(
            session_id=ids[1], child_id=ids[3], name="scout", depth=2, retained=False
        )
    )
    for sid in ids:
        agents[sid].event_manager.add(
            ToolCallEvent(
                tool_call_id="same-id", name="python_cell", arguments={"code": f"# {sid} first"}
            )
        )
    # Supersede the first helper's cell, not other helpers or the parent.
    agents[ids[1]].event_manager.add(
        ToolCallEvent(
            tool_call_id="new-id", name="python_cell", arguments={"code": "# helper next"}
        )
    )
    for sid in reversed(ids):
        agents[sid].event_manager.add(
            PythonOutput(
                tool_call_id="same-id",
                execution_status=ResultStatus.COMPLETE,
                execution_count=1,
                stdout=f"result for {sid}",
            )
        )
    agents[ids[1]].event_manager.add(
        PythonOutput(
            tool_call_id="new-id",
            execution_status=ResultStatus.COMPLETE,
            execution_count=2,
            stdout="latest helper result",
        )
    )
    await bridge.flush()
    cards = [u for _, u in client.updates if isinstance(u, (ToolCallStart, ToolCallProgress))]
    starts = [u for u in cards if isinstance(u, ToolCallStart)]
    assert len(starts) == 4
    assert len({u.tool_call_id for u in starts}) == 4
    assert starts[1].title.startswith("python [reviewer · abcdef12]")
    assert starts[2].title.startswith("python [reviewer · fedcba98]")
    by_id = {u.tool_call_id: u for u in cards}
    assert "latest helper result" in _card_text(by_id[starts[1].tool_call_id], 1)
    for index in (0, 2, 3):
        assert f"result for {ids[index]}" in _card_text(by_id[starts[index].tool_call_id], 1)
    assert f"result for {ids[1]}" not in str(cards)
    replacement = [u for u in cards if (u.title or "").endswith("# helper next")]
    assert {u.tool_call_id for u in replacement} == {starts[1].tool_call_id}
    assert len(_card_content(replacement[0])) == 1
    await bridge.close()
    for agent in agents.values():
        await agent.aclose()


@pytest.mark.parametrize(
    "boundary", ["parent_end", "parent_cancel", "child_end", "child_cancel", "child_close"]
)
async def test_helper_boundaries_leave_unrelated_progress_running(tmp_path, boundary):
    agents = {sid: AtomAgent(llm=FakeLLMClient(), cwd=tmp_path) for sid in ("parent", "child")}
    sessions = {sid: _FakeSession(agent, sid) for sid, agent in agents.items()}
    client = _RecordingClient()
    bridge = ACPEventBridge(sessions["parent"], cast(Client, client), resolve_child=sessions.get)
    bridge.set_verbosity("concise")
    sessions["parent"].emit(
        ChildCreatedUpdate(
            session_id="parent", child_id="child", name="helper", depth=1, retained=False
        )
    )
    for sid in sessions:
        agents[sid].event_manager.add(
            ToolCallEvent(
                tool_call_id="cell", name="python_cell", arguments={"code": f"# {sid} running"}
            )
        )
    await bridge.flush()
    starts = [u for _, u in client.updates if isinstance(u, ToolCallStart)]
    client.updates.clear()
    owner = "parent" if boundary.startswith("parent") else "child"
    other = "child" if owner == "parent" else "parent"
    if boundary.endswith("end"):
        sessions[owner].emit(
            TurnEndedUpdate(
                session_id=owner,
                outcome_kind="waiting",
                outcome={"explanation": "Waiting", "on": ["delegates"]},
            )
        )
    elif boundary.endswith("cancel"):
        sessions[owner].emit(CancelledUpdate(session_id=owner, by="user"))
    else:
        sessions[owner].emit(ClosedUpdate(session_id=owner))
    agents[other].event_manager.add(
        PythonOutput(
            tool_call_id="cell",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout=f"{other} finished",
        )
    )
    await bridge.flush()
    ends = [u for _, u in client.updates if isinstance(u, ToolCallProgress)]
    own_start = starts[0] if owner == "parent" else starts[1]
    other_start = starts[1] if owner == "parent" else starts[0]
    assert len(ends) == 2
    assert ends[0].tool_call_id == own_start.tool_call_id and ends[0].status == "failed"
    assert ends[1].tool_call_id == other_start.tool_call_id and ends[1].status == "completed"
    assert f"{other} finished" in _card_text(ends[1], 1)
    await bridge.close()
    for agent in agents.values():
        await agent.aclose()


async def test_failed_transport_invalidates_queued_ended_helper_epoch(tmp_path):
    class GatedFailureClient(_RecordingClient):
        def __init__(self):
            super().__init__()
            self.fail = False
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def session_update(self, session_id, update, **kwargs):
            if self.fail:
                self.fail = False
                self.entered.set()
                await self.release.wait()
                raise ConnectionResetError("failed parent card send")
            await super().session_update(session_id, update, **kwargs)

    agents = {sid: AtomAgent(llm=FakeLLMClient(), cwd=tmp_path) for sid in ("parent", "child")}
    sessions = {sid: _FakeSession(agent, sid) for sid, agent in agents.items()}
    client = GatedFailureClient()
    bridge = ACPEventBridge(sessions["parent"], cast(Client, client), resolve_child=sessions.get)
    bridge.set_verbosity("concise")
    sessions["parent"].emit(
        ChildCreatedUpdate(
            session_id="parent", child_id="child", name="reviewer", depth=1, retained=False
        )
    )
    await bridge.flush()
    client.updates.clear()
    client.fail = True
    agents["parent"].event_manager.add(
        ToolCallEvent(
            tool_call_id="parent-cell", name="python_cell", arguments={"code": "# parent"}
        )
    )
    await asyncio.wait_for(client.entered.wait(), 5)
    flush = asyncio.create_task(bridge.flush())
    await asyncio.sleep(0)  # place marker before helper's queued epoch
    agents["child"].event_manager.add(
        ToolCallEvent(
            tool_call_id="old-child", name="python_cell", arguments={"code": "# obsolete helper"}
        )
    )
    sessions["child"].emit(TurnEndedUpdate(session_id="child", outcome_kind="done"))
    client.release.set()
    with pytest.raises(ConnectionResetError):
        await asyncio.wait_for(flush, 5)
    await bridge.flush()
    assert client.updates == []
    agents["child"].event_manager.add(
        ToolCallEvent(
            tool_call_id="new-child", name="python_cell", arguments={"code": "# recovered helper"}
        )
    )
    agents["child"].event_manager.add(
        PythonOutput(
            tool_call_id="new-child",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="fresh result",
        )
    )
    await bridge.flush()
    [start, end] = [u for _, u in client.updates]
    assert isinstance(start, ToolCallStart) and isinstance(end, ToolCallProgress)
    assert start.tool_call_id == end.tool_call_id
    assert start.title == end.title == "python [reviewer · child]: # recovered helper"
    assert "fresh result" in _card_text(end, 1)
    await bridge.close()
    for agent in agents.values():
        await agent.aclose()


def _cards_and_messages(client):
    """(kind, tool_call_id or text, status) for each card update and message, in order."""
    found = []
    for _, update in client.updates:
        if isinstance(update, AgentMessageChunk):
            found.append(("message", update.content.text.strip(), None))
        elif isinstance(update, ToolCallStart):
            found.append(("start", update.tool_call_id, update.status))
        elif isinstance(update, ToolCallProgress):
            found.append(("update", update.tool_call_id, update.status))
    return found


async def test_concise_message_then_a_new_cell_starts_a_new_card_below_it(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent), cast(Client, client))
    bridge.set_verbosity("concise")

    def cell(number):
        agent.event_manager.add(
            ToolCallEvent(
                tool_call_id=f"cell-{number}",
                name="python_cell",
                arguments={"code": f"x = {number}"},
            )
        )
        agent.event_manager.add(
            PythonOutput(
                tool_call_id=f"cell-{number}",
                execution_status=ResultStatus.COMPLETE,
                execution_count=number,
                stdout=f"out-{number}",
            )
        )

    cell(1)
    agent.event_manager.add(AgentMessage(content="Halfway there."))
    cell(2)
    await bridge.flush()
    seen = _cards_and_messages(client)
    first, second = seen[0][1], seen[3][1]
    assert seen == [
        ("start", first, "in_progress"),
        ("update", first, "completed"),
        ("message", "Halfway there.", None),
        ("start", second, "in_progress"),  # a new card, below the message
        ("update", second, "completed"),
    ]
    assert first != second
    await bridge.close()
    await agent.aclose()


async def test_concise_message_during_a_running_cell_moves_its_card_below(tmp_path):
    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    client = _RecordingClient()
    bridge = ACPEventBridge(_FakeSession(agent), cast(Client, client))
    bridge.set_verbosity("concise")
    code = "self.message('Running the tests.')\nrun_tests()"
    agent.event_manager.add(
        ToolCallEvent(tool_call_id="cell-1", name="python_cell", arguments={"code": code})
    )
    agent.event_manager.add(AgentMessage(content="Running the tests."))
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="cell-1",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="12 passed",
        )
    )
    await bridge.flush()
    seen = _cards_and_messages(client)
    old, new = seen[0][1], seen[3][1]
    assert seen == [
        ("start", old, "in_progress"),
        ("message", "Running the tests.", None),
        ("update", old, "completed"),  # closed with a note pointing below
        ("start", new, "in_progress"),  # the running cell, now below the message
        ("update", new, "completed"),  # its output lands on the new card
    ]
    progress = [u for _, u in client.updates if isinstance(u, ToolCallProgress)]
    assert "Continued below." in _card_text(progress[0], 1)
    assert "12 passed" in _card_text(progress[1], 1)
    start = [u for _, u in client.updates if isinstance(u, ToolCallStart)][1]
    assert start.raw_input == {"code": code}
    await bridge.close()
    await agent.aclose()
