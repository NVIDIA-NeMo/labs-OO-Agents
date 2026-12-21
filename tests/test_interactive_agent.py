# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for nooa.interactive — the dispatcher-driven agent base.

These tests pin the core contract the ARC-AGI-3 example and other hosts rely on.
"""

import json

import pytest
from pydantic import BaseModel, ValidationError

from nooa import hidden, strategy
from nooa.context_blocks import ToolCallEvent
from nooa.events import PythonOutput, ResultStatus
from nooa.interactive import (
    AgentMessage,
    Done,
    InteractiveAgent,
    NeedInput,
    SummarizationConfig,
    Waiting,
    install_summarizer,
)
from nooa.strategies import CodeActStrategy
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall


class _Host(InteractiveAgent, llm=FakeLLMClient()):
    """Minimal InteractiveAgent subclass standing in for a host-driven agent."""


@pytest.fixture
def agent():
    return _Host(llm=FakeLLMClient())


def test_declares_only_the_user_channel(agent):
    """Being dispatcher-driven implies a human feeding it.

    Hosts declare whatever else they need. slash_commands and system_messages
    are coding-host concepts and live on CodingAgent — see
    packages/nooa-cli/tests/test_coding_agent.py.
    """
    assert agent.queue_manager.channels().keys() == {"user_messages"}
    # Reader facade exposed under the public name; producer side hidden.
    assert agent.user_messages is agent._user_messages_in.reader


async def test_queue_roundtrip(agent):
    agent._user_messages_in.put("hello")
    assert await agent.user_messages.get() == "hello"


def test_persistent_vars_proxy(agent):
    agent.v.cursor = 3
    assert agent.v.cursor == 3
    assert "cursor" in agent.v
    assert agent.vars["cursor"] == 3
    del agent.v.cursor
    with pytest.raises(AttributeError):
        _ = agent.v.cursor
    assert agent.v is agent.vars


def test_vars_property_documents_supported_attribute_usage(agent):
    from nooa.agentdoc import doc

    text = doc(type(agent), concise=True)
    assert "write ``self.v.key = value``" in text
    assert "read ``self.v.key``" in text
    assert "delete ``del self.v.key``" in text
    assert "Store serializable values" in text


def test_vars_proxy_item_access_is_the_attribute_store(agent):
    agent.v["cursor"] = 3
    assert agent.v.cursor == 3 and agent.v["cursor"] == 3 and agent.vars["cursor"] == 3
    del agent.v["cursor"]
    assert "cursor" not in agent.vars
    with pytest.raises(KeyError):
        _ = agent.v["cursor"]
    agent.v[1] = 3  # a non-str key is not stored (SnapshotVars logs a warning)
    assert 1 not in agent.vars


def test_message_records_an_agent_message_event(agent):
    agent.message("**hi**")
    events = [e for e in agent.event_manager.values() if isinstance(e, AgentMessage)]
    assert len(events) == 1
    assert events[0].content == "**hi**"


def test_turn_results_require_their_text():
    assert Done(explanation=" finished ").explanation == "finished"
    assert Waiting(explanation="job ci-42", on=["ci"]).on == ["ci"]
    assert NeedInput(question=" Which branch? ").question == "Which branch?"
    with pytest.raises(ValidationError):
        Done(explanation="  ")
    with pytest.raises(ValidationError):
        Waiting(explanation="", on=["jobs"])
    with pytest.raises(ValidationError):
        Waiting(explanation="waiting", on=[])
    with pytest.raises(ValidationError):
        Waiting(explanation="waiting", on=[" "])
    with pytest.raises(ValidationError):
        NeedInput(question=" ")


def test_done_carries_an_optional_reply_and_evidence():
    done = Done(explanation="answered", message="  Here is the answer.  ")
    assert done.message == "Here is the answer."
    assert Done(explanation="answered", message="   ").message is None
    assert Done(explanation="answered").message is None
    first, second = Done(explanation="a"), Done(explanation="b")
    first.evidence.append("pytest tests/x.py: 24 passed")
    assert second.evidence == []
    assert Done(explanation="a", evidence=["ruff: clean"]).evidence == ["ruff: clean"]


def test_waiting_carries_an_optional_user_line():
    waiting = Waiting(message="  Tests are running.  ", explanation="ci", on=["ci"])
    assert waiting.message == "Tests are running."
    assert Waiting(message=" ", explanation="ci", on=["ci"]).message is None
    assert Waiting(explanation="ci", on=["ci"]).message is None


def test_need_input_reason_is_optional():
    assert NeedInput(question="Which branch?").reason is None
    asked = NeedInput(question="Which branch?", reason="Pushing to the wrong one is hard to undo.")
    assert asked.reason == "Pushing to the wrong one is hard to undo."


def test_need_input_accepts_an_explanation_like_done_and_waiting():
    asked = NeedInput(question="Which branch?", explanation="blocked on the branch")
    assert asked.explanation == "blocked on the branch"
    assert NeedInput(question="Which branch?", explanation=" ").explanation is None
    assert NeedInput(question="Which branch?").explanation is None


@pytest.mark.parametrize(
    "build",
    [
        lambda: Done(explanation=" "),
        lambda: Waiting(explanation="waiting", on=["jobs", " "]),
    ],
)
def test_blank_text_is_rejected_with_one_message(build):
    with pytest.raises(ValidationError, match="Value error, must not be blank"):
        build()


class _Opaque:
    """An object pydantic cannot turn into JSON."""


def test_done_result_serialises_when_it_holds_an_arbitrary_object():
    """return_result(result="<name>") puts the live object into the tool-call event."""
    event = ToolCallEvent(
        tool_call_id="c1",
        name="return_result",
        arguments={"result": Done(explanation="finished", result=_Opaque())},
    )
    assert "_Opaque" in event.model_dump_json()
    assert json.loads(Done(explanation="x", result={"a": 1}).model_dump_json())["result"] == {
        "a": 1
    }


def test_need_input_has_no_options():
    with pytest.raises(ValidationError):
        NeedInput(question="Which branch?", options=["main", "dev"])


def _cell(code: str, call_id: str) -> LLMResponse:
    return LLMResponse(
        raw_response=None,
        content="",
        tool_calls=[
            ToolCall(id=call_id, name="execute_python", arguments=json.dumps({"code": code}))
        ],
        finish_reason="tool_calls",
    )


def _cell_errors(agent: InteractiveAgent) -> list[str]:
    return [
        e.stderr + e.error
        for e in agent.event_manager.values()
        if isinstance(e, PythonOutput) and e.execution_status is ResultStatus.ERROR
    ]


_NOTIFICATION = {"user_messages": ["hi"]}


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ('return_result(Done(explanation="finished"))', Done),
        ('return_result(NeedInput(question="Which branch?"))', NeedInput),
        ('return_result(Waiting(explanation="waiting for job ci-42", on=["ci"]))', Waiting),
    ],
)
async def test_handle_accepts_each_turn_result(code, expected):
    agent = _Host(llm=FakeLLMClient([_cell(code, "c1")]))
    result = await agent.handle(_NOTIFICATION)
    assert type(result) is expected


async def test_handle_returns_the_reply_in_done():
    code = 'return_result(Done(message="Here it is.", explanation="answered", evidence=["ran it"]))'
    agent = _Host(llm=FakeLLMClient([_cell(code, "c1")]))
    result = await agent.handle(_NOTIFICATION)
    assert result == Done(message="Here it is.", explanation="answered", evidence=["ran it"])
    assert result.message == "Here it is."


async def test_handle_returns_the_user_line_in_waiting():
    code = 'return_result(Waiting(message="Tests are running.", explanation="ci", on=["ci"]))'
    agent = _Host(llm=FakeLLMClient([_cell(code, "c1")]))
    result = await agent.handle(_NOTIFICATION)
    assert result == Waiting(message="Tests are running.", explanation="ci", on=["ci"])
    assert result.message == "Tests are running."


async def test_handle_rejects_other_results():
    llm = FakeLLMClient(
        [
            _cell('return_result("just text")', "c1"),
            _cell('return_result(Done(explanation="finished"))', "c2"),
        ]
    )
    agent = _Host(llm=llm)
    assert isinstance(await agent.handle(_NOTIFICATION), Done)
    [error] = _cell_errors(agent)
    assert "return_result validation error" in error


async def test_handle_batch_rejects_need_input_and_names_allowed_types():
    llm = FakeLLMClient(
        [
            _cell('return_result(NeedInput(question="Which branch?"))', "c1"),
            _cell('return_result(Done(explanation="blocked: branch not given"))', "c2"),
        ]
    )
    agent = _Host(llm=llm)
    result = await agent.handle_batch(_NOTIFICATION)
    assert result == Done(explanation="blocked: branch not given")
    [error] = _cell_errors(agent)
    assert "return_result validation error" in error
    assert "Done | " in error and "Waiting" in error
    assert "NeedInput" in error  # names what was returned


class _NarrowHost(InteractiveAgent, llm=FakeLLMClient()):
    """Host whose turns always finish."""

    @hidden
    @strategy(CodeActStrategy())
    async def handle(self, notification: dict[str, list]) -> Done:
        """Answer the question in one turn; SUBCLASS_HANDLE_DOC."""
        ...


async def test_model_sees_the_subclass_handle_docstring_and_annotation():
    llm = FakeLLMClient([_cell('return_result(Done(explanation="answered"))', "c1")])
    agent = _NarrowHost(llm=llm)
    assert isinstance(await agent.handle(_NOTIFICATION), Done)

    prompt = "\n".join(str(m.get("content", "")) for m in llm.calls[0].messages)
    assert "SUBCLASS_HANDLE_DOC" in prompt
    assert "Handle one interactive turn." not in prompt
    [return_tool] = [t for t in llm.calls[0].tools or [] if t.name == "return_result"]
    assert "Expected return type: Done." in return_tool.description


async def test_handle_docs_put_the_reply_in_done_message():
    llm = FakeLLMClient([_cell('return_result(Done(explanation="finished"))', "c1")])
    await _Host(llm=llm).handle(_NOTIFICATION)

    prompt = "\n".join(str(m.get("content", "")) for m in llm.calls[0].messages)
    assert "return_result(Done(message=" in prompt
    assert "exactly one terminal result" in prompt
    assert "return_result(Waiting(message=" in prompt


async def test_model_sees_the_base_handle_batch_annotation():
    llm = FakeLLMClient([_cell('return_result(Done(explanation="finished"))', "c1")])
    agent = _Host(llm=llm)
    await agent.handle_batch(_NOTIFICATION)

    prompt = "\n".join(str(m.get("content", "")) for m in llm.calls[0].messages)
    assert "Handle one unattended turn." in prompt
    assert "Waiting(message=..., explanation=..., on=[...])" in prompt
    [return_tool] = [t for t in llm.calls[0].tools or [] if t.name == "return_result"]
    assert "Expected return type: Done | Waiting." in return_tool.description


def test_install_summarizer_none_policy_is_noop(agent):
    install_summarizer(SummarizationConfig(policy="none"), agent=agent)
    assert not getattr(agent, "_summarizers", [])


def test_install_summarizer_attaches(agent):
    install_summarizer(SummarizationConfig(max_tokens=50_000), agent=agent)
    summarizers = getattr(agent, "_summarizers", [])
    assert len(summarizers) == 1
    assert summarizers[0].config.max_tokens == 50_000
    assert summarizers[0].config.on_failure == "warn"


def test_install_summarizer_passes_on_failure(agent):
    install_summarizer(SummarizationConfig(max_tokens=50_000, on_failure="raise"), agent=agent)
    assert agent._summarizers[0].config.on_failure == "raise"


@pytest.mark.parametrize("fraction", [0, -0.1, 1, 1.1])
def test_summarization_threshold_fraction_must_be_between_zero_and_one(fraction):
    with pytest.raises(ValidationError):
        SummarizationConfig(threshold_fraction=fraction)


def test_need_input_roundtrip_and_extra_rejection():
    need = NeedInput(question="Which?", reason="Safety.")
    assert NeedInput.model_validate_json(need.model_dump_json()) == need
    with pytest.raises(ValidationError):
        NeedInput.model_validate({**need.model_dump(), "presentation": "auto"})


def test_need_input_rejects_a_typed_answer():
    with pytest.raises(ValidationError):
        NeedInput(question="How many?", answer_type=BaseModel)


def test_require_task_result_reads_the_typed_ask_policy():
    from types import SimpleNamespace

    from nooa.interactive import AskPolicy, require_task_result
    from nooa.strategy_validation import InvariantError

    question = NeedInput(question="Which branch?")
    host = _Host(llm=FakeLLMClient())
    assert host.ask_policy is None
    require_task_result(host, question, None)  # no host policy: may ask
    host.ask_policy = SimpleNamespace(may_ask=True)
    require_task_result(host, question, None)
    host.ask_policy = SimpleNamespace(may_ask=False)
    assert isinstance(host.ask_policy, AskPolicy)
    with pytest.raises(InvariantError, match="can't answer a one-shot worker"):
        require_task_result(host, question, None)


def test_ask_policy_is_not_snapshotted():
    from types import SimpleNamespace

    from nooa.storage.json_snapshot import snapshot_to_json

    host = _Host(llm=FakeLLMClient())
    host.ask_policy = SimpleNamespace(may_ask=False)
    assert "ask_policy" not in snapshot_to_json(host)["attributes"]


def test_require_task_result_no_longer_duck_types_a_session_attribute():
    """Only the InteractiveAgent contract counts, not an arbitrary ``session.may_ask``."""
    from types import SimpleNamespace

    from nooa.interactive import require_task_result

    stranger = SimpleNamespace(session=SimpleNamespace(may_ask=False))
    require_task_result(stranger, NeedInput(question="Which branch?"), None)


@pytest.mark.parametrize("strategy_type", ["CodeActStrategy", "CodeActV2"])
async def test_handle_instructions_do_not_name_the_default_python_tool(strategy_type):
    """With a renamed Python tool, the inherited turn instructions name no other tool."""
    import re

    from nooa.config import CodeActConfig
    from nooa.strategies.codeact_v2 import CodeActV2

    strategy_cls = CodeActV2 if strategy_type == "CodeActV2" else CodeActStrategy
    code = 'return_result(Done(explanation="finished"))'
    llm = FakeLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c1", name="run_code", arguments=json.dumps({"code": code}))
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    agent = _Host(llm=llm)
    result = await agent.handle(
        _NOTIFICATION,
        _strategy=strategy_cls(config=CodeActConfig(python_tool_name="run_code")),
    )

    assert type(result) is Done
    assert [tool.name for tool in llm.calls[0].tools][0] == "run_code"
    contents = "\n".join(str(message.get("content", "")) for message in llm.calls[0].messages)
    assert "Use as many code cells as" in contents
    assert not re.search(r"(?<![A-Za-z0-9_])(execute_python|python_cell)(?![A-Za-z0-9_])", contents)
