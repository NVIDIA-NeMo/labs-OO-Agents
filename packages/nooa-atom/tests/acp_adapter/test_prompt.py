# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""session/prompt and session/cancel over the Session: stop reasons, queueing, commands."""

import asyncio
from typing import Any

import pytest
from acp import RequestError, resource_link_block, text_block
from acp.schema import (
    AgentMessageChunk,
    AudioContentBlock,
    ImageContentBlock,
    Implementation,
    ToolCallProgress,
    ToolCallStart,
    UserMessageChunk,
)
from atom_test_agents import (
    BLOCKING_CELL,
    CommandAgent,
    ScriptedModels,
    cell,
    fresh_events,
    reply,
    wait_on,
)

from nooa.context_blocks import DynamicLiveContext, RenderConfig
from nooa.runtime.request_view import request_messages

TIMEOUT = 30


async def _new(adapter, workspace):
    return (await adapter.new_session(str(workspace))).session_id


async def _prompt(adapter, session_id, text):
    return await asyncio.wait_for(adapter.prompt(session_id, [text_block(text)]), TIMEOUT)


async def test_a_done_turn_ends_the_prompt_after_its_messages(make_adapter, workspace, client):
    adapter = await make_adapter(ScriptedModels({None: [reply("Hello there.\n")]}))
    session_id = await _new(adapter, workspace)
    response = await _prompt(adapter, session_id, "hi")
    client.log.append(("response", "prompt", response))
    assert response.stop_reason == "end_turn"
    kinds = [
        entry[0]
        for entry in client.log
        if entry[0] != "update" or isinstance(entry[2], AgentMessageChunk)
    ]
    assert kinds[-2:] == ["update", "response"]
    assert client.texts(AgentMessageChunk, session_id)[-1] == "Hello there.\n\n"


async def test_prompt_text_includes_resource_links(make_adapter, workspace):
    models = ScriptedModels({None: [reply("ok")]})
    adapter = await make_adapter(models)
    session_id = await _new(adapter, workspace)
    await asyncio.wait_for(
        adapter.prompt(
            session_id,
            [text_block("read"), resource_link_block("notes", "file:///tmp/notes.md")],
        ),
        TIMEOUT,
    )
    assert "Resource notes: file:///tmp/notes.md" in str(models.llms[None].calls[0].messages)


async def test_prompt_rejects_empty_text_and_unsupported_blocks(make_adapter, workspace):
    adapter = await make_adapter(ScriptedModels())
    session_id = await _new(adapter, workspace)
    for blocks in (
        [text_block("   ")],
        [AudioContentBlock(type="audio", data="AAAA", mime_type="audio/wav")],
        # An image block is taken (test_image_prompt.py), but not one without data.
        [ImageContentBlock(type="image", data="", mime_type="image/png")],
    ):
        with pytest.raises(RequestError) as caught:
            await adapter.prompt(session_id, blocks)
        assert caught.value.code == -32602


async def test_prompt_on_an_unknown_session_is_resource_not_found(make_adapter):
    adapter = await make_adapter(ScriptedModels())
    with pytest.raises(RequestError) as caught:
        await adapter.prompt("no-such-session", [text_block("hi")])
    assert caught.value.code == -32002


async def test_keep_prompt_open_on_waiting_holds_the_prompt_until_a_later_turn_ends(
    make_adapter, workspace
):
    models = ScriptedModels({None: [wait_on("jobs"), reply("All done.")]})
    adapter = await make_adapter(models, end_turn_on_waiting=False)
    session_id = await _new(adapter, workspace)
    first = asyncio.create_task(adapter.prompt(session_id, [text_block("start the job")]))
    session = adapter.session(session_id)
    await asyncio.wait_for(
        _until(lambda: len(models.llms[None].calls) == 1 and session.info.status == "idle"),
        TIMEOUT,
    )
    await asyncio.sleep(0.05)
    assert not first.done()
    second = await _prompt(adapter, session_id, "is it finished?")
    assert second.stop_reason == "end_turn"
    assert (await asyncio.wait_for(first, TIMEOUT)).stop_reason == "end_turn"


async def _until(predicate) -> None:
    while not predicate():
        await asyncio.sleep(0.01)


async def test_end_turn_on_waiting_answers_a_waiting_turn_and_streams_the_later_one(
    make_adapter, workspace, client
):
    models = ScriptedModels(
        {None: [wait_on("jobs"), reply("The job finished.\n"), reply("Next prompt.\n")]}
    )
    adapter = await make_adapter(models, end_turn_on_waiting=True)
    session_id = await _new(adapter, workspace)
    session = adapter.session(session_id)
    jobs = session._agent.queue_manager.queue("jobs")  # a host-declared channel
    first = await _prompt(adapter, session_id, "start the job")
    assert first.stop_reason == "end_turn"
    assert session._waiting == [] and session._futures == {}

    # The job delivers with no prompt open: its turn still reaches the client.
    await session.submit({"job": "finished"}, channel=jobs.name, source="host")
    await client.wait_for(
        lambda: "The job finished.\n\n" in client.texts(AgentMessageChunk, session_id)
    )
    await asyncio.wait_for(_until(lambda: session.info.status == "idle"), TIMEOUT)

    second = await _prompt(adapter, session_id, "and now?")
    assert second.stop_reason == "end_turn"
    assert client.texts(AgentMessageChunk, session_id)[-1] == "Next prompt.\n\n"
    assert len(models.llms[None].calls) == 3


async def test_end_turn_on_waiting_keeps_stop_working(make_adapter, workspace, client):
    started, _block = fresh_events()
    models = ScriptedModels({None: [wait_on("jobs"), cell(BLOCKING_CELL), reply("Back.\n")]})
    adapter = await make_adapter(models, end_turn_on_waiting=True)
    session_id = await _new(adapter, workspace)
    assert (await _prompt(adapter, session_id, "start")).stop_reason == "end_turn"
    await adapter.cancel(session_id)  # nothing runs and no prompt is open: harmless
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("wait")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await adapter.cancel(session_id)
    assert (await asyncio.wait_for(prompt, TIMEOUT)).stop_reason == "cancelled"
    assert (await _prompt(adapter, session_id, "again")).stop_reason == "end_turn"
    assert client.texts(AgentMessageChunk, session_id)[-1] == "Back.\n\n"


async def test_a_second_prompt_during_a_turn_is_queued_for_its_own_turn(make_adapter, workspace):
    """A queue is a queue: the running turn sees the message pending, not injected."""
    started, block = fresh_events()
    # The check reads the status block of the very next model call, which only the
    # ``dynamic`` live-context policy regenerates on every request (the default
    # appends a snapshot every few turns).
    models = ScriptedModels(
        {None: [cell(BLOCKING_CELL), reply("Did the first."), reply("Did the second.")]},
        render_config=RenderConfig(live_context=DynamicLiveContext()),
    )
    adapter = await make_adapter(models)
    session_id = await _new(adapter, workspace)
    finished: list[str] = []

    async def run(text: str, label: str) -> Any:
        response = await adapter.prompt(session_id, [text_block(text)])
        finished.append(label)
        return response

    first = asyncio.create_task(run("do the first thing", "first"))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    second = asyncio.create_task(run("also do the second", "second"))
    await asyncio.sleep(0.05)
    block.set()
    responses = await asyncio.wait_for(asyncio.gather(first, second), TIMEOUT)
    assert [response.stop_reason for response in responses] == ["end_turn", "end_turn"]
    assert finished == ["first", "second"]
    calls = models.llms[None].calls
    assert len(calls) == 3
    # The running turn's next model call counts it in the queues block, without its text.
    during = str(calls[1].messages)
    assert "Unread:\\n  • user_messages: 1\\nRead now: await self.user_messages.get()" in during
    assert "also do the second" not in during
    assert "also do the second" in str(calls[2].messages)


async def test_cancel_closes_the_cards_before_the_prompt_answers_cancelled(
    make_adapter, workspace, client
):
    started, _block = fresh_events()
    adapter = await make_adapter(ScriptedModels({None: [cell(BLOCKING_CELL)]}))
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("wait forever")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await client.wait_for(lambda: client.updates(session_id, ToolCallStart))
    await adapter.cancel(session_id)
    response = await asyncio.wait_for(prompt, TIMEOUT)
    client.log.append(("response", "prompt", response))

    assert response.stop_reason == "cancelled"
    [started_card] = client.updates(session_id, ToolCallStart)
    failed = [u for u in client.updates(session_id, ToolCallProgress) if u.status == "failed"]
    assert [u.tool_call_id for u in failed] == [started_card.tool_call_id]
    assert failed[0].title == started_card.title + " (cancelled)"
    assert "cell started" in str(failed[0].content)  # partial output kept
    assert client.texts(AgentMessageChunk, session_id)[-1] == "Stopped at your request.\n\n"
    order = [
        entry[0] if entry[0] == "response" else type(entry[2]).__name__ for entry in client.log
    ]
    assert order.index("ToolCallProgress") < order.index("response")
    assert order.index("AgentMessageChunk") < order.index("response")


async def test_stop_answers_a_queued_prompt_cancelled_and_withdraws_it(
    make_adapter, workspace, client
):
    """A prompt request must be answered: Stop cancels it and its item never runs."""
    started, _block = fresh_events()
    models = ScriptedModels({None: [cell(BLOCKING_CELL), reply("Should not run.")]})
    adapter = await make_adapter(models)
    session_id = await _new(adapter, workspace)
    first = asyncio.create_task(adapter.prompt(session_id, [text_block("do the first thing")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    second = asyncio.create_task(adapter.prompt(session_id, [text_block("also do this")]))
    await asyncio.sleep(0.05)
    await adapter.cancel(session_id)
    responses = await asyncio.wait_for(asyncio.gather(first, second), TIMEOUT)
    assert [response.stop_reason for response in responses] == ["cancelled", "cancelled"]
    await asyncio.sleep(0.2)  # a queued item left behind would start a turn now
    session = adapter.session(session_id)
    assert session.info.status == "idle"
    assert len(models.llms[None].calls) == 1
    entries = session.transcript()
    assert [entry.role for entry in entries][-1] == "cancelled"
    assert "Should not run.\n" not in client.texts(AgentMessageChunk, session_id)


async def test_cancel_without_a_turn_is_harmless_and_the_session_goes_on(make_adapter, workspace):
    adapter = await make_adapter(ScriptedModels({None: [reply("Still here.")]}))
    session_id = await _new(adapter, workspace)
    await adapter.cancel(session_id)
    await adapter.cancel("no-such-session")
    assert (await _prompt(adapter, session_id, "hello")).stop_reason == "end_turn"


async def test_the_session_is_usable_after_a_cancel(make_adapter, workspace, client):
    started, _block = fresh_events()
    adapter = await make_adapter(
        ScriptedModels({None: [cell(BLOCKING_CELL), reply("Back again.\n")]})
    )
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("wait")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await adapter.cancel(session_id)
    assert (await asyncio.wait_for(prompt, TIMEOUT)).stop_reason == "cancelled"
    assert (await _prompt(adapter, session_id, "again")).stop_reason == "end_turn"
    assert client.texts(AgentMessageChunk, session_id)[-1] == "Back again.\n\n"


# ---- errors from the turn ----------------------------------------------------


async def test_a_failed_turn_is_an_internal_error_with_its_message(
    make_adapter, workspace, file_spec
):
    adapter = await make_adapter(ScriptedModels(), agent_spec=file_spec("BrokenAgent"))
    session_id = await _new(adapter, workspace)
    with pytest.raises(RequestError) as caught:
        await _prompt(adapter, session_id, "go")
    assert caught.value.code == -32603
    assert "the turn broke" in str(caught.value)


@pytest.mark.parametrize(
    ("text", "stop_reason"), [("tokens", "max_tokens"), ("iterations", "max_turn_requests")]
)
async def test_generation_limits_map_to_stop_reasons(
    make_adapter, workspace, file_spec, text, stop_reason
):
    adapter = await make_adapter(ScriptedModels(), agent_spec=file_spec("LimitAgent"))
    session_id = await _new(adapter, workspace)
    assert (await _prompt(adapter, session_id, text)).stop_reason == stop_reason


@pytest.mark.parametrize(
    ("text", "expected"), [("other", "provider rejected"), ("retries", "max_retries")]
)
async def test_another_generation_error_is_an_internal_error(
    make_adapter, workspace, file_spec, text, expected
):
    """Repeated errors (max_retries) are a failure to report, not a turn-request limit."""
    adapter = await make_adapter(ScriptedModels(), agent_spec=file_spec("LimitAgent"))
    session_id = await _new(adapter, workspace)
    with pytest.raises(RequestError) as caught:
        await _prompt(adapter, session_id, text)
    assert caught.value.code == -32603
    assert expected in str(caught.value)


# ---- slash commands ----------------------------------------------------------


async def test_a_command_with_text_output_answers_without_a_turn(make_adapter, workspace, client):
    adapter = await make_adapter(ScriptedModels(), agent_spec="atom_test_agents:CommandAgent")
    session_id = await _new(adapter, workspace)
    response = await _prompt(adapter, session_id, "/model fast")
    assert response.stop_reason == "end_turn"
    assert client.texts(AgentMessageChunk, session_id)[-1] == "model is fast\n\n"
    agent = adapter.session(session_id)._agent
    assert isinstance(agent, CommandAgent)
    assert agent.slash_commands.invoked == [("model", "fast")]


async def test_a_command_meant_for_the_agent_runs_a_turn(atom_adapter, workspace, client):
    skills = workspace / "skills" / "review"
    skills.mkdir(parents=True)
    (skills / "SKILL.md").write_text(
        "---\nname: review-this\ndescription: Review\nargument-hint: [target]\n---\n"
        "Review $ARGUMENTS"
    )
    (workspace / ".nooa").mkdir()
    (workspace / ".nooa" / "settings.yaml").write_text(
        f"atom:\n  additional_skills_dirs:\n    - {workspace / 'skills'}\n"
    )
    adapter = await atom_adapter([reply("Reviewed.\n")])
    session_id = await _new(adapter, workspace)
    response = await _prompt(adapter, session_id, '/review-this "two words"')
    assert response.stop_reason == "end_turn"
    [llm] = adapter.test_models.made
    assert "Review two words" in str(request_messages(llm.requests[0].turns))
    assert client.texts(AgentMessageChunk, session_id)[-1] == "Reviewed.\n\n"


async def test_host_controls_answer_as_text(atom_adapter, workspace, client):
    adapter = await atom_adapter([])
    session_id = await _new(adapter, workspace)
    assert (await _prompt(adapter, session_id, "/skills list")).stop_reason == "end_turn"
    assert "Skills" in client.texts(AgentMessageChunk, session_id)[-1]


_TRACE_CELL = (
    "from nooa.tracing import get_session\n"
    "self.message(str(get_session()))\n"
    "return_result(Done(explanation='traced'))"
)


async def test_each_session_is_its_own_trace_session(atom_adapter, workspace, client, monkeypatch):
    """The adapter names the trace session after the ACP session: turns and /trace-url."""
    import nooa.tracing

    monkeypatch.setenv("OTLP_ENDPOINT", "http://viewer:5001/v1/traces")
    adapter = await atom_adapter([cell(_TRACE_CELL)], [cell(_TRACE_CELL)])
    first = await _new(adapter, workspace)
    assert nooa.tracing.get_session() == first
    second = await _new(adapter, workspace)
    for session_id in (first, second):
        await _prompt(adapter, session_id, "which trace?")
        assert client.texts(AgentMessageChunk, session_id)[-1] == session_id + "\n\n"
        await _prompt(adapter, session_id, "/trace-url")
        assert client.texts(AgentMessageChunk, session_id)[-1] == (
            f"Trace viewer:\n```text\nhttp://viewer:5001/traces/view?session_id={session_id}\n```\n\n"
        )


_HOOKS_CELL = (
    "from nooa.runtime.hooks import get_hooks\n"
    "self.message(type(get_hooks()).__name__)\n"
    "return_result(Done(explanation='hooked'))"
)


async def test_turns_run_with_the_tracing_hooks_registered(
    atom_adapter, workspace, client, monkeypatch
):
    """The loop runs in a fresh context; the hooks tracing registered must reach it."""
    import nooa.tracing
    from nooa.runtime.hooks import set_hooks

    class Hooks:
        pass

    monkeypatch.setattr(nooa.tracing, "_hooks", Hooks())
    set_hooks(None)
    adapter = await atom_adapter([cell(_HOOKS_CELL)])
    session_id = await _new(adapter, workspace)
    await _prompt(adapter, session_id, "hooked?")
    assert client.texts(AgentMessageChunk, session_id)[-1] == "Hooks\n\n"


async def test_usage_answers_with_the_token_totals(atom_adapter, workspace, client):
    from nooa.llm_types import LLMUsage

    adapter = await atom_adapter(
        [reply("Hi.", usage=LLMUsage(input_tokens=11, output_tokens=2, cached_input_tokens=7))]
    )
    session_id = await _new(adapter, workspace)
    await _prompt(adapter, session_id, "hello")
    assert (await _prompt(adapter, session_id, "/usage")).stop_reason == "end_turn"
    text = client.texts(AgentMessageChunk, session_id)[-1]
    assert "This session" in text
    assert "Cached input tokens (cache reads)" in text and "Turns: 1" in text


async def test_trace_url_answers_with_the_viewer_url(atom_adapter, workspace, client, monkeypatch):
    import nooa.tracing

    monkeypatch.setattr(nooa.tracing, "get_session", lambda: "trace-1")
    monkeypatch.setenv("OTLP_ENDPOINT", "http://viewer:5001/v1/traces")
    adapter = await atom_adapter([])
    session_id = await _new(adapter, workspace)
    assert (await _prompt(adapter, session_id, "/trace-url")).stop_reason == "end_turn"
    assert client.texts(AgentMessageChunk, session_id)[-1] == (
        "Trace viewer:\n```text\nhttp://viewer:5001/traces/view?session_id=trace-1\n```\n\n"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("/context", "/context is not available through ACP"),
        ("/connect", "nooa connect"),
    ],
)
async def test_reserved_commands_without_an_acp_form_explain_themselves(
    atom_adapter, workspace, client, text, expected
):
    adapter = await atom_adapter([])
    session_id = await _new(adapter, workspace)
    assert (await _prompt(adapter, session_id, text)).stop_reason == "end_turn"
    assert expected in client.texts(AgentMessageChunk, session_id)[-1]


async def test_an_unknown_slash_command_is_an_ordinary_prompt(make_adapter, workspace):
    models = ScriptedModels({None: [reply("That is a path.")]})
    adapter = await make_adapter(models)
    session_id = await _new(adapter, workspace)
    assert (await _prompt(adapter, session_id, "/usr/bin is a directory")).stop_reason == (
        "end_turn"
    )
    assert "/usr/bin is a directory" in str(models.llms[None].calls[0].messages)


async def test_a_failing_command_reports_the_failure(make_adapter, workspace, client):
    adapter = await make_adapter(ScriptedModels(), agent_spec="atom_test_agents:CommandAgent")
    session_id = await _new(adapter, workspace)
    agent = adapter.session(session_id)._agent

    async def broken(name, raw_args):
        raise RuntimeError("command exploded")

    agent.slash_commands.invoke = broken
    assert (await _prompt(adapter, session_id, "/model x")).stop_reason == "end_turn"
    assert client.texts(AgentMessageChunk, session_id)[-1] == "/model failed: command exploded\n\n"


async def test_a_command_for_the_agent_with_no_output_says_so(make_adapter, workspace, client):
    """Nothing to send the agent: the client is told, not left with a silent end_turn."""
    from atom_test_agents import _CommandOutput

    adapter = await make_adapter(ScriptedModels(), agent_spec="atom_test_agents:CommandAgent")
    session_id = await _new(adapter, workspace)
    agent = adapter.session(session_id)._agent

    async def empty(name, raw_args):
        return _CommandOutput("", None, True)

    agent.slash_commands.invoke = empty
    assert (await _prompt(adapter, session_id, "/model")).stop_reason == "end_turn"
    assert client.texts(AgentMessageChunk, session_id)[-1] == (
        "/model produced no output, so nothing was sent to the agent.\n\n"
    )


# ---- titles ------------------------------------------------------------------


async def test_the_first_prompt_asks_the_agent_for_a_title(atom_adapter, workspace, client):
    from acp.schema import SessionInfoUpdate

    adapter = await atom_adapter(
        [
            cell(
                "await self.rename_session('Parser fix')\n"
                "self.message('On it.')\n"
                "return_result(Done(explanation='titled'))"
            ),
            reply("Second."),
        ]
    )
    session_id = await _new(adapter, workspace)
    await _prompt(adapter, session_id, "fix the parser")
    await _prompt(adapter, session_id, "and the lexer")
    [llm] = adapter.test_models.made
    assert "[session-title]" in str(request_messages(llm.requests[0].turns))
    assert "[session-title]" not in str(request_messages(llm.requests[1].turns)[-3:])
    titles = [u.title for u in client.updates(session_id, SessionInfoUpdate) if u.title]
    assert titles == ["Parser fix"]
    # The request is housekeeping: not part of the conversation.
    entries = adapter.session(session_id).transcript()
    assert [e.content for e in entries if e.role == "user"] == ["fix the parser", "and the lexer"]


async def test_a_session_that_has_a_title_is_not_asked_again(make_adapter, workspace):
    models = ScriptedModels({None: [reply("Hi.")]})
    adapter = await make_adapter(models, agent_spec="atom_test_agents:EchoAgent")
    session_id = await _new(adapter, workspace)
    await adapter.session(session_id).set_title("Chosen", user_set=True)
    await _prompt(adapter, session_id, "hello")
    assert "[session-title]" not in str(models.llms[None].calls[0].messages)


# ---- _nooa/session/inject ------------------------------------------------------


async def _inject(adapter, session_id, mode, text):
    return await adapter.ext_method(
        "nooa/session/inject",
        {"sessionId": session_id, "mode": mode, "prompt": [{"type": "text", "text": text}]},
    )


async def test_inject_is_advertised_for_the_router_too():
    from acp import PROTOCOL_VERSION
    from nooa_atom.acp.server import initialize_response

    meta = initialize_response(PROTOCOL_VERSION).agent_capabilities.field_meta
    assert meta == {
        "dev.nooa/inject": {"queue": {}, "steer": {}, "revoke": {}},
        "poolside/session_steer": True,
    }


async def test_inject_queue_starts_a_turn_when_idle(make_adapter, workspace, client):
    adapter = await make_adapter(ScriptedModels({None: [reply("Got it.")]}))
    session_id = await _new(adapter, workspace)
    answer = await _inject(adapter, session_id, "queue", "note this")
    assert answer["delivered"] == "queued" and answer["messageId"]
    await client.wait_for(lambda: "Got it.\n\n" in client.texts(AgentMessageChunk, session_id))
    assert client.texts(UserMessageChunk, session_id) == ["note this"]


async def test_inject_steer_reaches_the_running_turns_next_model_call(
    make_adapter, workspace, client
):
    started, block = fresh_events()
    models = ScriptedModels({None: [cell(BLOCKING_CELL), reply("Adjusted.")]})
    adapter = await make_adapter(models)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("start")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    answer = await adapter.ext_method(
        "nooa/session/inject", {"sessionId": session_id, "mode": "steer", "text": "use tabs"}
    )
    assert answer["delivered"] == "steered"
    block.set()
    assert (await asyncio.wait_for(prompt, TIMEOUT)).stop_reason == "end_turn"
    assert "use tabs" in str(models.llms[None].calls[1].messages)
    assert len(models.llms[None].calls) == 2
    assert client.texts(UserMessageChunk, session_id) == ["use tabs"]


async def test_a_revoke_that_could_not_be_recorded_can_be_repeated(
    make_adapter, workspace, monkeypatch
):
    started, block = fresh_events()
    models = ScriptedModels({None: [cell(BLOCKING_CELL), reply("Only the first.")]})
    adapter = await make_adapter(models)
    session_id = await _new(adapter, workspace)
    session = adapter.session(session_id)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("start")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    answer = await _inject(adapter, session_id, "queue", "never mind this")
    revoke = {"sessionId": session_id, "messageId": answer["messageId"]}
    original = session.handle.events.add

    def failing(event, *args, **kwargs):
        if type(event).__name__ == "ItemWithdrawn":
            raise OSError("disk full")
        return original(event, *args, **kwargs)

    monkeypatch.setattr(session.handle.events, "add", failing)
    with pytest.raises(OSError):
        await adapter.ext_method("nooa/session/revoke_inject", revoke)
    monkeypatch.setattr(session.handle.events, "add", original)
    assert await adapter.ext_method("nooa/session/revoke_inject", revoke) == {"revoked": True}
    block.set()
    assert (await asyncio.wait_for(prompt, TIMEOUT)).stop_reason == "end_turn"
    assert len(models.llms[None].calls) == 2  # the revoked message started no turn


async def test_revoke_takes_back_a_queued_inject(make_adapter, workspace):
    started, block = fresh_events()
    models = ScriptedModels({None: [cell(BLOCKING_CELL), reply("Only the first.")]})
    adapter = await make_adapter(models)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("start")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    answer = await _inject(adapter, session_id, "queue", "never mind this")
    revoke = {"sessionId": session_id, "messageId": answer["messageId"]}
    assert await adapter.ext_method("nooa/session/revoke_inject", revoke) == {"revoked": True}
    assert await adapter.ext_method("nooa/session/revoke_inject", revoke) == {"revoked": False}
    block.set()
    assert (await asyncio.wait_for(prompt, TIMEOUT)).stop_reason == "end_turn"
    await asyncio.sleep(0.2)  # a queued item would start a turn now
    assert len(models.llms[None].calls) == 2


async def test_a_queued_inject_survives_cancel(make_adapter, workspace, client):
    started, _block = fresh_events()
    models = ScriptedModels({None: [cell(BLOCKING_CELL), reply("Handled the note.")]})
    adapter = await make_adapter(models)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("start")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await _inject(adapter, session_id, "queue", "a note for later")
    await adapter.cancel(session_id)
    assert (await asyncio.wait_for(prompt, TIMEOUT)).stop_reason == "cancelled"
    await client.wait_for(
        lambda: "Handled the note.\n\n" in client.texts(AgentMessageChunk, session_id)
    )


async def test_inject_checks_its_params(make_adapter, workspace):
    adapter = await make_adapter(ScriptedModels())
    session_id = await _new(adapter, workspace)
    for params in (
        {"sessionId": session_id, "mode": "shout", "text": "x"},
        {"sessionId": session_id, "mode": "queue"},
    ):
        with pytest.raises(RequestError):
            await adapter.ext_method("nooa/session/inject", params)
    with pytest.raises(RequestError):
        await _inject(adapter, "no-such-session", "queue", "x")


# ---- _poolside/session_steer ---------------------------------------------------


def _steer_params(session_id, text, input_id="steer-1"):
    return {
        "sessionId": session_id,
        "inputId": input_id,
        "prompt": [{"type": "text", "text": text}],
    }


async def test_a_pool_steer_is_queued_for_the_next_turn(make_adapter, workspace, client):
    started, block = fresh_events()
    models = ScriptedModels({None: [cell(BLOCKING_CELL), reply("Adjusted."), reply("Tabs.")]})
    adapter = await make_adapter(models)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("start")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    steer = await _pool_steer(adapter, session_id, "use tabs", "steer-2")
    await asyncio.sleep(0.05)
    assert not steer.done()  # answered when a turn takes the message
    block.set()
    assert await asyncio.wait_for(steer, TIMEOUT) == {"inputId": "steer-2"}
    assert (await asyncio.wait_for(prompt, TIMEOUT)).stop_reason == "end_turn"
    await client.wait_for(lambda: "Tabs.\n\n" in client.texts(AgentMessageChunk, session_id))

    calls = models.llms[None].calls
    assert len(calls) == 3
    running, following = (
        "".join(str(message.get("content")) for message in call.messages) for call in calls[1:]
    )
    # The running turn got no steer, only the pending message in its queues block.
    assert "Notification(" not in running
    assert "{'user_messages': ['use tabs']}" not in running
    assert "{'user_messages': ['use tabs']}" in following  # the next turn's input
    session = adapter.session(session_id)
    assert [entry.content for entry in session.transcript() if entry.role == "user"] == [
        "start",
        "use tabs",
    ]


async def test_a_pool_steer_without_a_turn_is_queued(make_adapter, workspace, client):
    adapter = await make_adapter(ScriptedModels({None: [reply("Got it.")]}))
    session_id = await _new(adapter, workspace)
    answer = await adapter.ext_method("poolside/session_steer", _steer_params(session_id, "hi"))
    assert answer == {"inputId": "steer-1"}
    await client.wait_for(lambda: "Got it.\n\n" in client.texts(AgentMessageChunk, session_id))


async def test_a_pool_steer_checks_its_params(make_adapter, workspace):
    adapter = await make_adapter(ScriptedModels())
    session_id = await _new(adapter, workspace)
    with pytest.raises(RequestError) as unknown:
        await adapter.ext_method("poolside/session_steer", _steer_params("no-such-session", "x"))
    assert unknown.value.code == RequestError.resource_not_found("x").code
    for params in (
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "x"}]},  # no inputId
        {"sessionId": session_id, "inputId": "steer-1"},  # no prompt
        _steer_params(session_id, "/usage"),  # a command is not steered
    ):
        with pytest.raises(RequestError) as invalid:
            await adapter.ext_method("poolside/session_steer", params)
        assert invalid.value.code == RequestError.invalid_params().code


# ---- a Pool steer during a prompt: the prompt stays open until it is handled ----

POOL = Implementation(name="pool", version="1.0.16")


async def _pool_steer(adapter, session_id, text, input_id="steer-1"):
    """Send a Pool steer; return its request as a task once the message is admitted.

    The request is answered when a turn takes the message (or it is
    withdrawn), so a test awaits the task where that should have happened.
    """
    admitted = asyncio.Event()

    def on_update(update):
        if getattr(update, "kind", "") == "item_admitted" and getattr(update, "text", "") == text:
            admitted.set()

    unsubscribe = adapter.session(session_id).subscribe(on_update)
    try:
        request = asyncio.create_task(
            adapter.ext_method("poolside/session_steer", _steer_params(session_id, text, input_id))
        )
        await asyncio.wait_for(admitted.wait(), TIMEOUT)
    finally:
        unsubscribe()
    return request


def _order(client, session_id):
    """The log as labels: agent message texts, ``ext`` requests and responses."""
    labels = []
    for entry in client.log:
        if entry[0] == "update" and entry[1] == session_id:
            if isinstance(entry[2], AgentMessageChunk):
                labels.append(entry[2].content.text)
        elif entry[0] in ("ext", "response"):
            labels.append(entry[0])
    return labels


async def test_a_pool_steer_keeps_the_prompt_open_until_its_turn_ends(
    make_adapter, workspace, client
):
    """Pool closes the turn at end_turn: the steered message's reply must come before it."""
    started, first_block = fresh_events()
    models = ScriptedModels(
        {None: [cell(BLOCKING_CELL), reply("First."), cell(BLOCKING_CELL), reply("Second.")]}
    )
    adapter = await make_adapter(models, client_info=POOL)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("first")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    steer = await _pool_steer(adapter, session_id, "queued second")
    started, second_block = fresh_events()
    first_block.set()
    await asyncio.wait_for(started.wait(), TIMEOUT)  # the steered message's turn runs
    # Answered once the turn took the message, before that turn ends.
    assert await asyncio.wait_for(steer, TIMEOUT) == {"inputId": "steer-1"}
    await asyncio.sleep(0.05)
    assert not prompt.done()
    second_block.set()
    response = await asyncio.wait_for(prompt, TIMEOUT)
    client.log.append(("response", "prompt", response))

    assert response.stop_reason == "end_turn"
    assert _order(client, session_id)[-3:] == ["First.\n\n", "Second.\n\n", "response"]
    assert len(models.llms[None].calls) == 4


async def test_pool_steers_are_handled_in_order_within_the_prompt(make_adapter, workspace, client):
    """A steer that arrives while an earlier steer's turn runs is picked up too."""
    started, first_block = fresh_events()
    models = ScriptedModels(
        {
            None: [
                cell(BLOCKING_CELL),
                reply("First."),
                cell(BLOCKING_CELL),
                reply("A."),
                reply("B."),
            ]
        }
    )
    adapter = await make_adapter(models, client_info=POOL)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("first")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await _pool_steer(adapter, session_id, "message a", "steer-a")
    started, second_block = fresh_events()  # the steer's turn blocks on these
    first_block.set()
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await _pool_steer(adapter, session_id, "message b", "steer-b")
    second_block.set()
    response = await asyncio.wait_for(prompt, TIMEOUT)
    client.log.append(("response", "prompt", response))

    assert response.stop_reason == "end_turn"
    assert _order(client, session_id)[-4:] == ["First.\n\n", "A.\n\n", "B.\n\n", "response"]
    calls = models.llms[None].calls
    assert len(calls) == 5
    assert "message a" in str(calls[2].messages) and "message b" not in str(calls[2].messages)
    assert "message b" in str(calls[4].messages)


async def test_pool_steers_taken_by_one_turn_end_the_prompt_with_it(
    make_adapter, workspace, client
):
    """Two steers queued during a turn are one turn's input; each resolves with it."""
    started, block = fresh_events()
    models = ScriptedModels({None: [cell(BLOCKING_CELL), reply("First."), reply("Both.")]})
    adapter = await make_adapter(models, client_info=POOL)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("first")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await _pool_steer(adapter, session_id, "message a", "steer-a")
    await _pool_steer(adapter, session_id, "message b", "steer-b")
    block.set()
    response = await asyncio.wait_for(prompt, TIMEOUT)
    client.log.append(("response", "prompt", response))

    assert response.stop_reason == "end_turn"
    assert _order(client, session_id)[-3:] == ["First.\n\n", "Both.\n\n", "response"]
    assert len(models.llms[None].calls) == 3
    acks = [
        meta for _, meta in _input_events(client, session_id) if "poolside/clientInputId" in meta
    ]
    assert [meta["poolside/clientInputId"] for meta in acks] == ["steer-a", "steer-b"]
    ids = _user_item_ids(adapter, session_id)
    assert [meta["poolside/inputEventId"] for meta in acks] == [ids["message a"], ids["message b"]]


async def test_a_pool_steer_the_running_turn_takes_is_done_with_it(make_adapter, workspace, client):
    """The model can take a pending message itself; its question is shown once, as text."""
    started, block = fresh_events()
    models = ScriptedModels(
        {
            None: [
                cell(BLOCKING_CELL),
                cell(
                    "await self.queue_manager.get_channel('user_messages').get()\n"
                    "return_result(NeedInput(question='Which branch?'))"
                ),
            ]
        }
    )
    adapter = await make_adapter(models, client_info=POOL)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("first")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await _pool_steer(adapter, session_id, "push it too")
    block.set()
    response = await asyncio.wait_for(prompt, TIMEOUT)
    client.log.append(("response", "prompt", response))

    assert response.stop_reason == "end_turn"
    assert not [entry for entry in client.log if entry[0] == "ext"]
    assert _order(client, session_id)[-2:] == ["Which branch?\n\n", "response"]
    await asyncio.sleep(0.1)  # nothing is left to start another turn
    assert len(models.llms[None].calls) == 2


async def test_a_pool_steers_question_ends_the_prompt_as_text(make_adapter, workspace, client):
    started, block = fresh_events()
    models = ScriptedModels(
        {
            None: [
                cell(BLOCKING_CELL),
                reply("First."),
                cell("return_result(NeedInput(question='Name the release?'))"),
            ]
        }
    )
    adapter = await make_adapter(models, client_info=POOL)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("first")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await _pool_steer(adapter, session_id, "tag a release")
    block.set()
    response = await asyncio.wait_for(prompt, TIMEOUT)
    client.log.append(("response", "prompt", response))

    assert response.stop_reason == "end_turn"
    assert not [entry for entry in client.log if entry[0] == "ext"]
    assert _order(client, session_id)[-2:] == ["Name the release?\n\n", "response"]


async def test_cancel_withdraws_pool_steers_no_turn_took_and_says_so(
    make_adapter, workspace, client
):
    started, _block = fresh_events()
    models = ScriptedModels({None: [cell(BLOCKING_CELL), reply("Should not run.")]})
    adapter = await make_adapter(models, client_info=POOL)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("first")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await _pool_steer(adapter, session_id, "message a", "steer-a")
    await _pool_steer(adapter, session_id, "message b", "steer-b")
    await adapter.cancel(session_id)
    response = await asyncio.wait_for(prompt, TIMEOUT)
    client.log.append(("response", "prompt", response))

    assert response.stop_reason == "cancelled"
    [stopped] = [
        text
        for text in _order(client, session_id)
        if text.startswith("Stopped before these messages were handled")
    ]
    assert "message a" in stopped and "message b" in stopped
    order = _order(client, session_id)
    assert order.index(stopped) < order.index("response")
    await asyncio.sleep(0.2)  # a queued message would start a turn now
    assert len(models.llms[None].calls) == 1
    session = adapter.session(session_id)
    assert session.info.status == "idle"


async def test_cancel_keeps_a_pool_steer_whose_withdrawal_could_not_be_recorded(
    make_adapter, workspace, monkeypatch
):
    started, _block = fresh_events()
    models = ScriptedModels({None: [cell(BLOCKING_CELL), reply("Should not run.")]})
    adapter = await make_adapter(models, client_info=POOL)
    session_id = await _new(adapter, workspace)
    session = adapter.session(session_id)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("first")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await _pool_steer(adapter, session_id, "message a", "steer-a")
    session.pause_dispatch()  # the message stays queued while the write is failing
    original = session.handle.events.add

    def failing(event, *args, **kwargs):
        if type(event).__name__ == "ItemWithdrawn":
            raise OSError("disk full")
        return original(event, *args, **kwargs)

    monkeypatch.setattr(session.handle.events, "add", failing)
    await adapter.cancel(session_id)  # does not raise, and still stops the running turn
    response = await asyncio.wait_for(prompt, TIMEOUT)
    assert response.stop_reason == "cancelled"
    queue = session._agent.queue_manager.get_channel("user_messages")
    assert queue.qsize() == 1 and len(adapter._unwithdrawn[session_id]) == 1
    monkeypatch.setattr(session.handle.events, "add", original)
    await adapter.cancel(session_id)  # the second Stop takes the message back
    assert queue.qsize() == 0 and not adapter._unwithdrawn.get(session_id)


async def test_cancel_during_a_pool_steers_turn_ends_the_prompt_cancelled(
    make_adapter, workspace, client
):
    started, first_block = fresh_events()
    models = ScriptedModels({None: [cell(BLOCKING_CELL), reply("First."), cell(BLOCKING_CELL)]})
    adapter = await make_adapter(models, client_info=POOL)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("first")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await _pool_steer(adapter, session_id, "message a")
    started, _second_block = fresh_events()
    first_block.set()
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await adapter.cancel(session_id)
    response = await asyncio.wait_for(prompt, TIMEOUT)

    assert response.stop_reason == "cancelled"
    assert not any(
        text.startswith("Stopped before these messages were handled")
        for text in client.texts(AgentMessageChunk, session_id)
    )


async def test_a_nooa_inject_does_not_hold_the_prompt_open(make_adapter, workspace, client):
    """``_nooa/session/inject`` keeps its meaning: a queued message is not the prompt's."""
    started, first_block = fresh_events()
    models = ScriptedModels({None: [cell(BLOCKING_CELL), reply("First."), cell(BLOCKING_CELL)]})
    adapter = await make_adapter(models, client_info=POOL)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("first")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await _inject(adapter, session_id, "queue", "a note")
    started, second_block = fresh_events()
    first_block.set()
    # The prompt ends while the injected message's turn is still running.
    assert (await asyncio.wait_for(prompt, TIMEOUT)).stop_reason == "end_turn"
    await asyncio.wait_for(started.wait(), TIMEOUT)
    second_block.set()


async def test_a_pool_steer_from_another_client_is_still_followed(make_adapter, workspace, client):
    """Following is by method, not by client name: any client using the Pool method gets it."""
    started, block = fresh_events()
    models = ScriptedModels({None: [cell(BLOCKING_CELL), reply("First."), reply("Second.")]})
    adapter = await make_adapter(models)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("first")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await _pool_steer(adapter, session_id, "queued second")
    block.set()
    response = await asyncio.wait_for(prompt, TIMEOUT)
    client.log.append(("response", "prompt", response))
    assert _order(client, session_id)[-2:] == ["Second.\n\n", "response"]


async def test_a_question_waits_while_a_pool_steer_is_queued(make_adapter, workspace, client):
    """The person's queued message comes first: its turn may answer the question."""
    started, block = fresh_events()
    models = ScriptedModels(
        {
            None: [
                cell(BLOCKING_CELL),
                cell("return_result(NeedInput(question='Which branch?'))"),
                reply("Using main."),
            ]
        }
    )
    adapter = await make_adapter(models, client_info=POOL)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("first")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await _pool_steer(adapter, session_id, "wait, use main")
    block.set()
    response = await asyncio.wait_for(prompt, TIMEOUT)
    client.log.append(("response", "prompt", response))

    assert response.stop_reason == "end_turn"
    assert [entry for entry in client.log if entry[0] in ("ext", "permission")] == []
    assert _order(client, session_id)[-3:] == ["Which branch?\n\n", "Using main.\n\n", "response"]
    calls = models.llms[None].calls
    assert len(calls) == 3
    assert "wait, use main" in str(calls[2].messages)


# ---- Pool's input events: how Pool places a person's input in the conversation ----


def _input_events(client, session_id):
    """``(index in client.log, _meta)`` of each Pool input event sent for the session."""
    from acp.schema import SessionInfoUpdate

    return [
        (index, entry[2].field_meta)
        for index, entry in enumerate(client.log)
        if entry[0] == "update"
        and entry[1] == session_id
        and isinstance(entry[2], SessionInfoUpdate)
        and (entry[2].field_meta or {}).get("poolside/inputEventId")
    ]


def _user_item_ids(adapter, session_id):
    return {
        entry.content: entry.item_id
        for entry in adapter.session(session_id).transcript()
        if entry.role == "user"
    }


async def test_pool_is_told_when_a_turn_takes_its_steered_message(make_adapter, workspace, client):
    """Pool shows a steered message when it sees its inputId; the steer's answer comes after."""
    started, first_block = fresh_events()
    models = ScriptedModels({None: [cell(BLOCKING_CELL), reply("First."), reply("Second.")]})
    adapter = await make_adapter(models, client_info=POOL)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("first")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    steer = await _pool_steer(adapter, session_id, "queued second", "steer-7")
    assert [meta for _, meta in _input_events(client, session_id)] == [
        {"poolside/inputEventId": _user_item_ids(adapter, session_id)["first"]}
    ]
    first_block.set()
    assert await asyncio.wait_for(steer, TIMEOUT) == {"inputId": "steer-7"}
    answered_at = len(client.log)
    assert (await asyncio.wait_for(prompt, TIMEOUT)).stop_reason == "end_turn"

    ids = _user_item_ids(adapter, session_id)
    events = _input_events(client, session_id)
    assert [meta for _, meta in events] == [
        {"poolside/inputEventId": ids["first"]},
        {"poolside/clientInputId": "steer-7", "poolside/inputEventId": ids["queued second"]},
    ]
    assert events[1][0] < answered_at  # the event went out before the answer
    assert "Second.\n\n" in client.texts(AgentMessageChunk, session_id)


async def test_stop_answers_a_steer_no_turn_took(make_adapter, workspace, client):
    started, _block = fresh_events()
    models = ScriptedModels({None: [cell(BLOCKING_CELL)]})
    adapter = await make_adapter(models, client_info=POOL)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("first")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    steer = await _pool_steer(adapter, session_id, "never mind")
    await adapter.cancel(session_id)
    assert await asyncio.wait_for(steer, TIMEOUT) == {"inputId": "steer-1"}
    assert (await asyncio.wait_for(prompt, TIMEOUT)).stop_reason == "cancelled"
    assert not any(
        "poolside/clientInputId" in meta for _, meta in _input_events(client, session_id)
    )


async def test_a_replay_to_pool_follows_each_user_message_with_its_input_event(
    make_adapter, workspace, client
):
    adapter = await make_adapter(ScriptedModels({None: [reply("Hi.")]}), client_info=POOL)
    session_id = await _new(adapter, workspace)
    await asyncio.wait_for(adapter.prompt(session_id, [text_block("hello")]), TIMEOUT)
    client.log.clear()
    await adapter.load_session(str(workspace), session_id)

    updates = [entry[2] for entry in client.log if entry[0] == "update" and entry[1] == session_id]
    kinds = [update.session_update for update in updates]
    user = kinds.index("user_message_chunk")
    assert kinds[user + 1] == "session_info_update"
    assert updates[user + 1].field_meta == {
        "poolside/inputEventId": _user_item_ids(adapter, session_id)["hello"]
    }


async def test_other_clients_get_no_pool_input_events(make_adapter, workspace, client):
    adapter = await make_adapter(ScriptedModels({None: [reply("Hi.")]}))
    session_id = await _new(adapter, workspace)
    await asyncio.wait_for(adapter.prompt(session_id, [text_block("hello")]), TIMEOUT)
    await adapter.load_session(str(workspace), session_id)
    assert _input_events(client, session_id) == []


@pytest.mark.parametrize("mode", ["queue", "steer"])
async def test_injected_long_multiline_input_echoes_once_and_replays_in_full(
    make_adapter, workspace, client, mode
):
    from nooa_atom.acp.event_bridge import MAX_CHUNK_CHARS

    text = "paste line\n" * (MAX_CHUNK_CHARS // 5)
    adapter = await make_adapter(ScriptedModels({None: [reply("Read it.")]}))
    session_id = await _new(adapter, workspace)
    answer = await _inject(adapter, session_id, mode, text)
    await asyncio.wait_for(adapter.session(session_id).outcome(answer["messageId"]), TIMEOUT)
    await adapter._bridges[session_id].flush()
    chunks = client.texts(UserMessageChunk, session_id)
    assert len(chunks) > 1
    assert "".join(chunks) == text
    assert all(len(chunk) <= MAX_CHUNK_CHARS for chunk in chunks)
    assert _user_item_ids(adapter, session_id) == {text: answer["messageId"]}
    assert _input_events(client, session_id) == []
    client.log.clear()
    await adapter.load_session(str(workspace), session_id)
    assert "".join(client.texts(UserMessageChunk, session_id)) == text


async def test_injected_buffered_steer_fallback_echoes_once_with_same_id(
    make_adapter, workspace, client
):
    started, block = fresh_events()
    models = ScriptedModels(
        {
            None: [
                cell(BLOCKING_CELL + "\nreturn_result(Done(explanation='first finished'))"),
                reply("Handled fallback."),
            ]
        }
    )
    adapter = await make_adapter(models)
    session_id = await _new(adapter, workspace)
    updates = []
    adapter.session(session_id).subscribe(updates.append)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("ordinary prompt")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    answer = await _inject(adapter, session_id, "steer", "fallback\nmessage")
    assert answer["delivered"] == "steered"
    block.set()
    await asyncio.wait_for(prompt, TIMEOUT)
    await asyncio.wait_for(adapter.session(session_id).outcome(answer["messageId"]), TIMEOUT)
    await adapter._bridges[session_id].flush()
    admissions = [
        u for u in updates if u.kind == "item_admitted" and u.item_id == answer["messageId"]
    ]
    assert [u.channel for u in admissions] == ["steer", "user_messages"]
    assert [u.source for u in admissions] == ["acp:inject", "acp:inject"]
    assert client.texts(UserMessageChunk, session_id) == ["fallback\nmessage"]
    assert (
        len([u for u in updates if u.kind == "item_consumed" and u.item_id == answer["messageId"]])
        == 1
    )
    assert _user_item_ids(adapter, session_id)["fallback\nmessage"] == answer["messageId"]


@pytest.mark.parametrize("send_failure", [False, True])
async def test_pool_steer_consumed_outcome_cannot_overtake_ack(
    make_adapter, workspace, client, send_failure
):
    from acp.schema import SessionInfoUpdate

    started, block = fresh_events()
    models = ScriptedModels(
        {
            None: [
                cell(
                    BLOCKING_CELL
                    + "\nextra = await self.user_messages.get()\nreturn_result(Done(explanation='read'))"
                ),
            ]
        }
    )
    gate, ack_started = asyncio.Event(), asyncio.Event()
    original = client.session_update

    async def send(session_id, update, **kwargs):
        if isinstance(update, SessionInfoUpdate) and (update.field_meta or {}).get(
            "poolside/clientInputId"
        ):
            ack_started.set()
            await gate.wait()
            if send_failure:
                raise ConnectionResetError("synthetic ack failure")
        await original(session_id, update, **kwargs)

    client.session_update = send
    adapter = await make_adapter(models, client_info=POOL)
    session_id = await _new(adapter, workspace)
    prompt = asyncio.create_task(adapter.prompt(session_id, [text_block("first")]))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    steer = await _pool_steer(adapter, session_id, "read during cell", "gated")
    block.set()
    await asyncio.wait_for(ack_started.wait(), TIMEOUT)
    item_id = _user_item_ids(adapter, session_id)["read during cell"]
    await asyncio.wait_for(adapter.session(session_id).outcome(item_id), TIMEOUT)
    await asyncio.sleep(0)
    assert not steer.done()
    assert not _input_events(client, session_id)[-1][1].get("poolside/clientInputId")
    gate.set()
    if send_failure:
        with pytest.raises(ConnectionResetError, match="synthetic ack failure"):
            await asyncio.wait_for(steer, TIMEOUT)
        with pytest.raises(ConnectionResetError, match="synthetic ack failure"):
            await asyncio.wait_for(prompt, TIMEOUT)
    else:
        assert await asyncio.wait_for(steer, TIMEOUT) == {"inputId": "gated"}
        assert (await asyncio.wait_for(prompt, TIMEOUT)).stop_reason == "end_turn"
    bridge = adapter._bridges[session_id]
    if send_failure:
        assert bridge.client_input_was_taken(item_id)
        # The prompt flush reported/reset the send error. Retry only the ack,
        # using the original IDs; no new admission, execution or transcript.
        before = adapter.session(session_id).transcript()
        calls = len(models.llms[None].calls)
        client.session_update = original
        await asyncio.wait_for(bridge.retry_client_input(item_id), TIMEOUT)
        await bridge.flush()
        assert _input_events(client, session_id)[-1][1] == {
            "poolside/clientInputId": "gated",
            "poolside/inputEventId": item_id,
        }
        assert adapter.session(session_id).transcript() == before
        assert len(models.llms[None].calls) == calls
        bridge.forget_client_input(item_id)
    assert bridge._client_inputs == {}


@pytest.mark.parametrize("taken", [False, True])
async def test_taken_or_settled_propagates_both_ready_ack_error(taken):
    from nooa_atom.acp.server import _taken_or_settled

    class SettledSession:
        async def outcome(self, item_id):
            return None

    shown = asyncio.get_running_loop().create_future()
    shown.set_exception(ConnectionResetError("synthetic both ready"))
    with pytest.raises(ConnectionResetError, match="synthetic both ready"):
        await _taken_or_settled(SettledSession(), "item", shown, was_taken=lambda: taken)


async def test_consumed_cancelled_outcome_still_waits_for_ack():
    from nooa_atom.acp.server import _taken_or_settled
    from nooa_atom.session.items import TurnCancelledOutcome

    class CancelledSession:
        async def outcome(self, item_id):
            return TurnCancelledOutcome(by="user")

    shown = asyncio.get_running_loop().create_future()
    waiter = asyncio.create_task(
        _taken_or_settled(
            CancelledSession(),
            "item",
            shown,
            was_taken=lambda: True,
        )
    )
    for _ in range(4):
        await asyncio.sleep(0)
    assert not waiter.done()
    shown.set_exception(ConnectionResetError("synthetic consumed cancellation"))
    with pytest.raises(ConnectionResetError, match="synthetic consumed cancellation"):
        await waiter
