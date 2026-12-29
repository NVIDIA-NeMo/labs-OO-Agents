# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A semantic return type is checked the same way however a CodeAct cell finishes, and in Predict.

Matrix: forms {``return x``, ``return_result(x)``} x variants {V1, V2} x
postconditions {default, user} x outcomes {pass, repaired, rejected then
retried, exhausted}. Checked: the returned value, the recorded value
(``PythonOutput.value``: the replacement, or nothing when rejected), the
cell receipt text, that no rejected value or reason reaches anything the
model sees, and that the exhaustion error has no exception chain.
"""

import asyncio
import json
import re

import pytest

from nooa import Agent, InvariantError, SemanticType, strategy
from nooa.config import CodeActConfig, PredictConfig
from nooa.context_blocks import Metadata, ToolCallEvent
from nooa.errors import ResultValidationLimitExceeded
from nooa.events import PythonOutput, ResultStatus, SemanticCheckRecord
from nooa.llm import ToolCall
from nooa.llm.testing import fake_llm
from nooa.llm_types import LLMResponse
from nooa.strategies import PredictStrategy, codeact, codeact_v2

# Neither appears in any code the scripted model writes: the cells build the
# rejected value's canary at run time, and only the check knows the reason's.
VALUE_CANARY = "CANARY-rejected-value-5e1d"
REASON_CANARY = "CANARY-rejection-reason-77b0"
BUILD_VALUE = f"{VALUE_CANARY[::-1]!r}[::-1]"

SEEN: list[object] = []


class Screened(SemanticType):
    text: str

    @classmethod
    def validate_semantic(cls, value, ctx):
        SEEN.append(value)
        if VALUE_CANARY in value.text:
            raise InvariantError(f"the text quotes {REASON_CANARY}")
        if value.text == "fix me":
            return cls(text="fixed")
        return None


VARIANTS = [codeact.CodeActStrategy, codeact_v2.CodeActV2]
FORMS = {"return": "return Screened(text={})", "return_result": "return_result(Screened(text={}))"}


def _user_postcondition(calls):
    def postcondition(agent, result, call):
        # Runs before the semantic check, on the value the cell gave.
        calls.append(len(SEEN))

    return postcondition


def _cell(variant, code, call_id):
    name = variant()._python_tool_name()
    return LLMResponse(
        content="",
        tool_calls=[ToolCall(id=call_id, name=name, arguments=json.dumps({"code": code}))],
        finish_reason="tool_calls",
    )


def _agent(variant, cells, *, postconditions, retries=1, returns=Screened):
    llm = fake_llm(*[_cell(variant, code, f"c{i}") for i, code in enumerate(cells)])
    config = CodeActConfig(prefill=None, max_result_retries=retries, postconditions=postconditions)

    class Writer(Agent, llm=llm):
        @strategy(variant(config=config))
        async def write(self, notes: str = "notes") -> returns:
            """Write a text."""
            ...

    return Writer(), llm


def _outputs(agent):
    events = list(agent.event_manager.values())
    receipts = [e for e in events if isinstance(e, ToolCallEvent) and e.name != "return_result"]
    outputs = {e.tool_call_id: e for e in events if isinstance(e, PythonOutput)}
    return [(r, outputs[r.tool_call_id]) for r in receipts]


def _model_visible(agent, llm, error=None):
    """Everything the model can see: its requests, the recorded events and the error."""
    parts = [str(request) for request in llm.requests]
    parts += [repr(e) for e in agent.event_manager.values() if not isinstance(e, Metadata)]
    while error is not None:
        parts.append(f"{type(error).__name__}: {error}")
        error = error.__cause__ or error.__context__
    return "\n".join(parts)


def _assert_clean(agent, llm, error=None):
    visible = _model_visible(agent, llm, error)
    assert VALUE_CANARY not in visible
    assert REASON_CANARY not in visible
    for receipt, _ in _outputs(agent):
        assert receipt.result.content == codeact._EXECUTE_PYTHON_RECEIPT


@pytest.fixture(autouse=True)
def _clear_seen():
    SEEN.clear()


@pytest.fixture(params=["default", "user"])
def postconditions(request):
    calls: list[int] = []
    return calls, (() if request.param == "default" else (_user_postcondition(calls),))


def _assert_user_ran_first(postconditions, checks):
    calls, configured = postconditions
    # The semantic check runs even with user postconditions, and after them.
    assert calls == (list(range(checks)) if configured else [])


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("form", FORMS)
async def test_pass(variant, form, postconditions):
    agent, llm = _agent(variant, [FORMS[form].format("'ok'")], postconditions=postconditions[1])
    assert await agent.write() == Screened(text="ok")
    [(receipt, output)] = _outputs(agent)
    assert output.value == Screened(text="ok")
    assert receipt.result.result_status == ResultStatus.COMPLETE
    assert len(SEEN) == 1
    _assert_user_ran_first(postconditions, 1)
    _assert_clean(agent, llm)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("form", FORMS)
async def test_repaired_records_only_the_replacement(variant, form, postconditions):
    agent, llm = _agent(variant, [FORMS[form].format("'fix me'")], postconditions=postconditions[1])
    assert await agent.write() == Screened(text="fixed")
    [(receipt, output)] = _outputs(agent)
    assert output.value == Screened(text="fixed")
    assert receipt.result.result_status == ResultStatus.COMPLETE
    _assert_user_ran_first(postconditions, 1)
    _assert_clean(agent, llm)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("form", FORMS)
async def test_rejected_then_retried(variant, form, postconditions):
    cells = [FORMS[form].format(BUILD_VALUE), FORMS[form].format("'ok'")]
    agent, llm = _agent(variant, cells, postconditions=postconditions[1])
    assert await agent.write() == Screened(text="ok")
    (r1, o1), (r2, o2) = _outputs(agent)
    assert o1.value is None
    assert r1.result.result_status == ResultStatus.ERROR
    assert "write: result rejected by Screened" in o1.stderr
    assert "retry 1 of 1" in o1.stderr
    assert o2.value == Screened(text="ok")
    # The model got the generic reason as feedback before its retry.
    assert "write: result rejected by Screened" in str(llm.requests[1])
    _assert_user_ran_first(postconditions, 2)
    _assert_clean(agent, llm)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("form", FORMS)
async def test_exhausted(variant, form, postconditions):
    agent, llm = _agent(
        variant, [FORMS[form].format(BUILD_VALUE)], postconditions=postconditions[1], retries=0
    )
    with pytest.raises(ResultValidationLimitExceeded) as caught:
        await agent.write()
    error = caught.value
    assert error.__cause__ is None and error.__context__ is None
    assert "write: result rejected by Screened" in str(error)
    [(receipt, output)] = _outputs(agent)
    assert output.value is None
    assert receipt.result.result_status == ResultStatus.ERROR
    _assert_user_ran_first(postconditions, 1)
    _assert_clean(agent, llm, error)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize(
    "finish",
    [
        "inline",
        pytest.param("tool", id="tool"),
    ],
)
async def test_variable_name_resolves_before_the_semantic_check(variant, finish):
    """A string naming a session variable is the variable's value; the check sees that value."""
    define = _cell(variant, "draft = Screened(text='fix me')", "c0")
    if finish == "inline":
        done = _cell(variant, 'return_result("draft")', "c1")
    else:
        if not variant()._supports_return_result():
            pytest.skip("no return_result provider tool")
        done = LLMResponse(
            content="",
            tool_calls=[
                ToolCall(id="c1", name="return_result", arguments=json.dumps({"result": "draft"}))
            ],
            finish_reason="tool_calls",
        )
    llm = fake_llm(define, done)

    class Writer(Agent, llm=llm):
        @strategy(variant(config=CodeActConfig(prefill=None)))
        async def write(self, notes: str = "notes") -> Screened:
            """Write a text."""
            ...

    assert await Writer().write() == Screened(text="fixed")
    assert SEEN == [Screened(text="fix me")]


def _predict_agent(replies, *, postconditions, retries=1, returns=Screened):
    llm = fake_llm(*[json.dumps({"text": text}) for text in replies])
    config = PredictConfig(max_result_retries=retries, postconditions=postconditions)

    class Writer(Agent, llm=llm):
        @strategy(PredictStrategy(config=config))
        async def write(self) -> returns:
            """Write a text."""
            ...

    return Writer(), llm


@pytest.mark.parametrize(
    ("replies", "expected", "checks"),
    [
        (["ok"], Screened(text="ok"), 1),
        (["fix me"], Screened(text="fixed"), 1),
        ([VALUE_CANARY, "ok"], Screened(text="ok"), 2),
    ],
    ids=["pass", "repaired", "rejected-then-retried"],
)
async def test_predict(replies, expected, checks, postconditions):
    agent, llm = _predict_agent(replies, postconditions=postconditions[1])
    assert await agent.write() == expected
    _assert_user_ran_first(postconditions, checks)
    assert REASON_CANARY not in _model_visible(agent, llm)
    if checks == 2:
        assert "write: result rejected by Screened" in str(llm.requests[1])


async def test_predict_exhausted(postconditions):
    agent, llm = _predict_agent([VALUE_CANARY], postconditions=postconditions[1], retries=0)
    with pytest.raises(ResultValidationLimitExceeded) as caught:
        await agent.write()
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert REASON_CANARY not in _model_visible(agent, llm, caught.value)
    _assert_user_ran_first(postconditions, 1)


HINT = "The text quotes a forbidden value."
INSTANCE_CANARY = "CANARY-instance-hint-3c9a"


class Hinted(Screened):
    rejection_hint = HINT

    @classmethod
    def validate_semantic(cls, value, ctx):
        # An instance's own hint must never be read; only the class's is.
        object.__setattr__(value, "rejection_hint", INSTANCE_CANARY)
        return super().validate_semantic(value, ctx)


# The plain text is exact: no hint, no trailing period.
PLAIN = re.compile(r"write: result rejected by Screened(?![.\w])")
HINTED = f"write: result rejected by Hinted. {HINT}"
HINTED_FORMS = {form: code.replace("Screened", "Hinted") for form, code in FORMS.items()}


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("form", FORMS)
async def test_no_hint_keeps_the_plain_text(variant, form):
    cells = [FORMS[form].format(BUILD_VALUE), FORMS[form].format("'ok'")]
    agent, llm = _agent(variant, cells, postconditions=())
    assert await agent.write() == Screened(text="ok")
    assert PLAIN.search(str(llm.requests[1]))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("form", FORMS)
async def test_hint_in_retry_feedback(variant, form):
    cells = [HINTED_FORMS[form].format(BUILD_VALUE), HINTED_FORMS[form].format("'ok'")]
    agent, llm = _agent(variant, cells, postconditions=(), returns=Hinted)
    assert await agent.write() == Hinted(text="ok")
    [(_, o1), _] = _outputs(agent)
    assert HINTED in o1.stderr
    assert HINTED in str(llm.requests[1])
    _assert_clean(agent, llm)
    assert INSTANCE_CANARY not in _model_visible(agent, llm)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("form", FORMS)
async def test_hint_in_exhaustion_error(variant, form):
    cells = [HINTED_FORMS[form].format(BUILD_VALUE)]
    agent, llm = _agent(variant, cells, postconditions=(), retries=0, returns=Hinted)
    with pytest.raises(ResultValidationLimitExceeded) as caught:
        await agent.write()
    assert HINTED in str(caught.value)
    _assert_clean(agent, llm, caught.value)
    assert INSTANCE_CANARY not in _model_visible(agent, llm, caught.value)


async def test_predict_hint_in_retry_feedback_and_exhaustion():
    agent, llm = _predict_agent([VALUE_CANARY, "ok"], postconditions=(), returns=Hinted)
    assert await agent.write() == Hinted(text="ok")
    assert HINTED in str(llm.requests[1])
    assert REASON_CANARY not in _model_visible(agent, llm)

    agent, llm = _predict_agent([VALUE_CANARY], postconditions=(), retries=0, returns=Hinted)
    with pytest.raises(ResultValidationLimitExceeded) as caught:
        await agent.write()
    assert HINTED in str(caught.value)
    assert REASON_CANARY not in _model_visible(agent, llm, caught.value)


async def test_predict_without_hint_keeps_the_plain_text():
    agent, llm = _predict_agent([VALUE_CANARY], postconditions=(), retries=0)
    with pytest.raises(ResultValidationLimitExceeded) as caught:
        await agent.write()
    assert PLAIN.search(str(caught.value))


class Stalled(SemanticType):
    text: str

    @classmethod
    async def validate_semantic(cls, value, ctx):
        STALLED[0].set()
        await asyncio.Event().wait()  # cancelled while the check is awaited


STALLED: list[asyncio.Event] = []  # set by the running test's loop


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("form", FORMS)
async def test_cancelled_while_the_semantic_check_is_awaited(variant, form):
    """A cancel during an async semantic check records one CANCELLED output and re-raises."""
    STALLED[:] = [asyncio.Event()]
    code = "print('cell ran')\n" + FORMS[form].replace("Screened", "Stalled").format("'ok'")
    llm = fake_llm(_cell(variant, code, "c0"))

    class Writer(Agent, llm=llm):
        @strategy(variant(config=CodeActConfig(prefill=None)))
        async def write(self, notes: str = "notes") -> Stalled:
            """Write a text."""
            ...

    agent = Writer()
    task = asyncio.ensure_future(agent.write())
    await asyncio.wait_for(STALLED[0].wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    outputs = [e for e in agent.event_manager.values() if isinstance(e, PythonOutput)]
    assert len(outputs) == 1
    [output] = outputs
    assert output.tool_call_id == "c0"
    assert output.execution_status == ResultStatus.CANCELLED
    assert output.stdout == "cell ran\n"
    assert output.value is None
    # A check that never decided leaves no outcome record.
    assert not [e for e in agent.event_manager.values() if isinstance(e, SemanticCheckRecord)]
