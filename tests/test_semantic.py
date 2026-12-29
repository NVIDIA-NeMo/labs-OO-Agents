# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Semantic contracts on generated results and deterministic async tools."""

import json
import sys
from collections import deque
from types import SimpleNamespace
from typing import Annotated

import pytest

from nooa import (
    Agent,
    GroundedText,
    InvariantError,
    SemanticCheckConfigError,
    SemanticCheckError,
    SemanticCheckRecord,
    SemanticContext,
    SemanticRejection,
    SemanticType,
    Source,
    checked,
    strategy,
)
from nooa.config import CodeActConfig, PredictConfig
from nooa.context_blocks import ToolCallEvent
from nooa.decisions.requests import BooleanAnswer, DecisionResponse
from nooa.errors import ResultValidationLimitExceeded
from nooa.events import PythonOutput
from nooa.llm import ToolCall
from nooa.llm.testing import fake_llm
from nooa.llm_types import LLMResponse
from nooa.semantic import check_return_type, rejection_text
from nooa.strategies import CodeActStrategy, CodeActV2, PredictStrategy
from nooa.strategies.current_call import CurrentCall


class Grounded(SemanticType):
    text: str

    @classmethod
    def validate_semantic(cls, value, ctx):
        sources = ctx.inputs_marked_with(Source)
        assert sources == {"source": "good"}
        if value.text.strip() not in sources.values():
            raise InvariantError("Use the source: good")
        if value.text != value.text.strip():
            return cls(text=value.text.strip())


class AsyncGrounded(Grounded):
    @classmethod
    async def validate_semantic(cls, value, ctx):
        return super().validate_semantic(value, ctx)


class HintedGrounded(Grounded):
    rejection_hint = "The text is not the source."

    @classmethod
    def validate_semantic(cls, value, ctx):
        # An instance's own hint must never be read; only the class's is.
        object.__setattr__(value, "rejection_hint", "CANARY-instance-hint-9e41")
        return super().validate_semantic(value, ctx)


class Tools(Agent, llm=fake_llm()):
    @checked
    async def hinted(self, text: str, source: Annotated[str, Source] = "good") -> HintedGrounded:
        print("printed by the call")
        return HintedGrounded(text=text)

    @checked
    async def tool(self, text: str, source: Annotated[str, Source] = "good") -> Grounded:
        return Grounded(text=text)

    @checked
    async def optional(self, source: Annotated[str, Source] = "good") -> AsyncGrounded | None:
        return AsyncGrounded(text="good")

    @checked
    async def empty(self) -> Grounded | None:
        return None

    @checked
    async def nested(self) -> list[Grounded]:
        return [Grounded(text="good")]


async def test_checked_rejection_carries_the_type_hint(capsys):
    with pytest.raises(SemanticRejection) as rejected:
        await Tools().hinted("bad")
    assert (
        str(rejected.value)
        == "hinted: result rejected by HintedGrounded. The text is not the source."
    )
    assert rejected.value.__cause__ is None and rejected.value.__context__ is None
    captured = capsys.readouterr()
    assert "printed by the call" not in captured.out + captured.err
    assert "CANARY" not in str(rejected.value)


def test_rejection_hint_is_inherited_and_overridable():
    class Plain(SemanticType):
        pass

    class Inherits(GroundedText):
        pass

    class Overrides(GroundedText):
        rejection_hint = "Some sentence is not in the sources."

    class Clears(GroundedText):
        rejection_hint = None

    assert SemanticType.rejection_hint is None
    assert rejection_text("m", Plain) == "m: result rejected by Plain"
    assert rejection_text("m", GroundedText) == (
        "m: result rejected by GroundedText. Not every sentence is grounded in the Source inputs."
    )
    assert rejection_text("m", Inherits) == (
        "m: result rejected by Inherits. Not every sentence is grounded in the Source inputs."
    )
    assert rejection_text("m", Overrides) == (
        "m: result rejected by Overrides. Some sentence is not in the sources."
    )
    assert rejection_text("m", Clears) == "m: result rejected by Clears"


async def test_checked_accept_replace_reject_and_plain_method():
    tool = Tools()
    assert (await tool.tool("good")).text == "good"
    assert (await tool.tool(" good ")).text == "good"
    with pytest.raises(SemanticRejection, match="^tool: result rejected by Grounded$") as rejected:
        await tool.tool("bad")
    assert isinstance(rejected.value, InvariantError)
    assert "Use the source" not in str(rejected.value)
    assert not getattr(Tools.tool, "_needs_generation", False)
    assert (await tool.optional()).text == "good"
    assert await tool.empty() is None
    with pytest.raises(TypeError, match="T or Optional"):
        await tool.nested()


def test_checked_sync_and_standalone_rejected():
    with pytest.raises(TypeError, match="async"):

        @checked
        def sync(self):
            return 1

    with pytest.raises(TypeError, match="standalone"):

        @checked
        async def standalone(value):
            return value


async def test_noop_never_binds_or_resolves_inputs():
    class Call:
        method_name = "absent"
        return_type = str

        def bound_parameters(self):
            raise AssertionError("no-op path must not bind")

    assert await check_return_type(object(), "plain", Call()) is None
    Call.return_type = Grounded
    assert await check_return_type(object(), None, Call()) is None


@pytest.mark.parametrize(
    "annotation", [list[Grounded], dict[str, Grounded], Grounded | str, list[Grounded] | None]
)
async def test_nested_annotation_raises(annotation):
    call = CurrentCall(id="test", method_name="test", decorator="plan", return_type=annotation)
    with pytest.raises(TypeError, match="T or Optional"):
        await check_return_type(object(), [], call)


async def test_context_markers():
    ctx = SemanticContext(
        object(), "task", {"a": 1, "b": 2}, {"a": Annotated[int, Source], "b": int}
    )
    assert ctx.inputs_marked_with(Source) == {"a": 1}
    assert ctx.inputs_marked_with("other") == {}


@pytest.mark.parametrize("strategy_cls", [CodeActStrategy, PredictStrategy])
async def test_generated_semantic_retry_feedback_and_replacement(strategy_cls):
    def response(text):
        if strategy_cls is PredictStrategy:
            return '{"text": "' + text + '"}'
        return LLMResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id=text, name="return_result", arguments=json.dumps({"result": {"text": text}})
                )
            ],
            finish_reason="tool_calls",
        )

    fake = fake_llm(response("bad"), response(" good "))

    class Writer(Agent, llm=fake):
        @strategy(strategy_cls())
        async def answer(self, source: Annotated[str, Source]) -> Grounded:
            """Answer using the source."""
            ...

    assert (await Writer().answer("good")).text == "good"
    assert len(fake.requests) == 2
    # The retry feedback is generic: the reason may quote untrusted content.
    assert "answer: result rejected by Grounded" in str(fake.requests[1])
    assert "Use the source: good" not in str(fake.requests[1])


@pytest.mark.parametrize("config_cls", [CodeActConfig, PredictConfig])
def test_default_postconditions_are_empty(config_cls):
    # The semantic return check is not a configurable postcondition: it always runs.
    assert config_cls().postconditions == ()
    assert config_cls(postconditions=[check_return_type]).postconditions == (check_return_type,)


async def test_unhashable_annotation_is_noop():
    class Call:
        method_name = "absent"
        return_type = Annotated[str, {"description": "unhashable metadata"}]

    assert await check_return_type(object(), "plain", Call()) is None


async def test_checked_super_call_uses_own_signature_and_type():
    class Derived(Tools):
        @checked
        async def tool(self, text: str, source: Annotated[str, Source] = "good") -> str:
            return (await super().tool(text, source)).text

    assert await Derived().tool(" good ") == "good"


async def test_semantic_lookup_cached_per_method(monkeypatch):
    import nooa.semantic as semantic

    seen = []
    original = semantic._return_semantic_type

    def lookup(annotation):
        seen.append(annotation)
        return original(annotation)

    class Fresh(Tools):
        @checked
        async def fresh(self, source: Annotated[str, Source] = "good") -> Grounded:
            return Grounded(text=source)

    monkeypatch.setattr(semantic, "_return_semantic_type", lookup)
    assert (await Fresh().fresh()).text == "good"
    assert (await Fresh().fresh()).text == "good"
    assert seen == [Grounded]


class ScriptedDecisions:
    model = "scripted-support-check"

    def __init__(self, probabilities):
        self.probabilities = deque(probabilities)
        self.requests = []

    async def adecide(self, request):
        self.requests.append(request)
        probability = self.probabilities.popleft()
        if isinstance(probability, Exception):
            raise probability
        return DecisionResponse(model=self.model, answers={"result": BooleanAnswer(probability)})


def grounded_context(agent):
    return SemanticContext(
        agent,
        "summarize",
        {"evidence": "Honest Bowl has a rating of 4.5."},
        {"evidence": Annotated[str, Source]},
    )


async def test_grounded_text_accepts_all_supported_sentences_with_decision_only_agent(caplog):
    decisions = ScriptedDecisions([0.99, 0.99])
    agent = Agent(decision_model=decisions)
    value = GroundedText(text="Honest Bowl exists. Its rating is 4.5.")
    with caplog.at_level("DEBUG", logger="nooa.semantic"):
        assert await GroundedText.validate_semantic(value, grounded_context(agent)) is None
    assert [r.state["inputs"]["sentence"] for r in decisions.requests] == [
        "Honest Bowl exists.",
        "Its rating is 4.5.",
    ]
    assert all(
        r.state["inputs"]["sources"] == {"evidence": "Honest Bowl has a rating of 4.5."}
        for r in decisions.requests
    )
    assert "decision model scripted-support-check" in caplog.text


async def test_grounded_text_drops_invented_sentence_without_mutating_original():
    decisions = ScriptedDecisions([0.99, 0.01])
    original = GroundedText(text="Honest Bowl has a rating of 4.5. Moon Cafe has a rating of 4.9.")
    result = await GroundedText.validate_semantic(
        original, grounded_context(Agent(decision_model=decisions))
    )
    assert result.text == "Honest Bowl has a rating of 4.5."
    assert "Moon Cafe" in original.text
    assert len(decisions.requests) == 2


async def test_grounded_text_rejects_when_nothing_is_supported():
    decisions = ScriptedDecisions([0.01])
    with pytest.raises(InvariantError, match="no supported sentences"):
        await GroundedText.validate_semantic(
            GroundedText(text="Moon Cafe exists."),
            grounded_context(Agent(decision_model=decisions)),
        )


async def test_grounded_text_requires_source_input():
    ctx = SemanticContext(SimpleNamespace(), "summarize", {}, {})
    with pytest.raises(SemanticCheckConfigError, match="at least one Source input"):
        await GroundedText.validate_semantic(GroundedText(text="Anything."), ctx)
    assert not issubclass(SemanticCheckConfigError, InvariantError)


async def test_grounded_text_falls_back_to_chat_only_without_decision_model(caplog):
    chat = fake_llm('{"value": true}', '{"value": false}')
    with caplog.at_level("DEBUG", logger="nooa.semantic"):
        result = await GroundedText.validate_semantic(
            GroundedText(text="Honest Bowl exists. Moon Cafe exists."),
            grounded_context(Agent(llm=chat)),
        )
    assert result.text == "Honest Bowl exists."
    assert len(chat.requests) == 2
    assert "Honest Bowl has a rating of 4.5." in str(chat.requests[0])
    assert "chat LLM fake-model" in caplog.text


async def test_grounded_text_never_falls_back_on_decision_service_error():
    decisions = ScriptedDecisions([RuntimeError("decision service is down")])
    chat = fake_llm()
    with pytest.raises(RuntimeError, match="decision service is down"):
        await GroundedText.validate_semantic(
            GroundedText(text="Honest Bowl exists."),
            grounded_context(Agent(llm=chat, decision_model=decisions)),
        )
    assert len(chat.requests) == 0


async def test_grounded_text_missing_models_is_configuration_error():
    class NoModels:
        decision_model = None

        @property
        def llm(self):
            raise RuntimeError("No chat model")

    with pytest.raises(
        SemanticCheckConfigError, match="needs a decision_model or llm on the agent"
    ):
        await GroundedText.validate_semantic(
            GroundedText(text="Anything."), grounded_context(NoModels())
        )


@pytest.mark.parametrize("strategy_cls", [CodeActStrategy, PredictStrategy])
async def test_grounded_text_generated_rejection_retries(strategy_cls):
    def response(text):
        if strategy_cls is PredictStrategy:
            return json.dumps({"text": text})
        return LLMResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id=text,
                    name="return_result",
                    arguments=json.dumps({"result": {"text": text}}),
                )
            ],
            finish_reason="tool_calls",
        )

    chat = fake_llm(response("Moon Cafe exists."), response("Honest Bowl exists."))
    decisions = ScriptedDecisions([0.01, 0.99])

    class Writer(Agent, llm=chat, decision_model=decisions):
        @strategy(strategy_cls())
        async def summarize(self, evidence: Annotated[str, Source]) -> GroundedText:
            """Summarize the evidence."""
            ...

    result = await Writer().summarize("Honest Bowl exists.")
    assert result.text == "Honest Bowl exists."
    assert len(chat.requests) == 2
    assert len(decisions.requests) == 2
    assert (
        "summarize: result rejected by GroundedText. "
        "Not every sentence is grounded in the Source inputs."
    ) in str(chat.requests[1])


@pytest.mark.parametrize("strategy_cls", [CodeActStrategy, PredictStrategy])
async def test_grounded_text_missing_source_is_not_retried(strategy_cls):
    if strategy_cls is PredictStrategy:
        response = '{"text": "Anything."}'
    else:
        response = LLMResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id="result",
                    name="return_result",
                    arguments='{"result": {"text": "Anything."}}',
                )
            ],
            finish_reason="tool_calls",
        )
    chat = fake_llm(response)

    class Writer(Agent, llm=chat):
        @strategy(strategy_cls())
        async def summarize(self) -> GroundedText:
            """Summarize."""
            ...

    # Non-InvariantError postcondition bugs keep the existing RuntimeError wrapper.
    with pytest.raises(RuntimeError, match="postcondition") as raised:
        await Writer().summarize()
    assert isinstance(raised.value.__cause__, SemanticCheckConfigError)
    assert len(chat.requests) == 1


PLANTED = "PLANTED-untrusted-7f3a"


class Leaky(SemanticType):
    text: str

    @classmethod
    def validate_semantic(cls, value, ctx):
        raise InvariantError(f"tool output quoted: {PLANTED}-rejected")


class Broken(SemanticType):
    text: str

    @classmethod
    def validate_semantic(cls, value, ctx):
        raise ValueError(f"check crashed on: {PLANTED}-error")


class Misconfigured(SemanticType):
    text: str

    @classmethod
    def validate_semantic(cls, value, ctx):
        raise SemanticCheckConfigError("Misconfigured needs a Source input")


class Plain(SemanticType):
    text: str

    @classmethod
    def validate_semantic(cls, value, ctx):
        return None


def records(agent):
    return [e for e in agent.event_manager.values() if isinstance(e, SemanticCheckRecord)]


def cell(code, call_id):
    return LLMResponse(
        content="",
        tool_calls=[ToolCall(id=call_id, name="python_cell", arguments=json.dumps({"code": code}))],
        finish_reason="tool_calls",
    )


async def test_checked_tool_rejection_reason_stays_out_of_cell_output_and_context():
    fake = fake_llm(
        cell("await self.leaky()", "leaky-cell"),
        cell("await self.broken()", "broken-cell"),
        cell('return_result("done")', "done-cell"),
    )

    class Worker(Agent, llm=fake):
        @checked
        async def leaky(self) -> Leaky:
            return Leaky(text="x")

        @checked
        async def broken(self) -> Broken:
            return Broken(text="x")

        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def run(self) -> str:
            """Call the tools, then return done."""
            ...

    agent = Worker()
    try:
        assert await agent.run() == "done"
        outputs = {
            e.tool_call_id: e for e in agent.event_manager.values() if isinstance(e, PythonOutput)
        }
        for call_id, message in (
            ("leaky-cell", "SemanticRejection: leaky: result rejected by Leaky"),
            ("broken-cell", "SemanticCheckError: broken: semantic check failed in Broken"),
        ):
            output = outputs[call_id]
            assert message in output.error
            for text in (output.error, output.stdout, output.stderr, repr(output.value)):
                assert PLANTED not in text
        assert len(fake.requests) == 3
        assert PLANTED not in str(fake.requests)
        assert "result rejected by Leaky" in str(fake.requests[1])

        tags = {
            e.tool_call_id: tag
            for tag, e in agent.event_manager.items()
            if isinstance(e, ToolCallEvent)
        }
        assert [
            (r.method_name, r.semantic_type, r.outcome, r.reason, r.cell_tag)
            for r in records(agent)
        ] == [
            (
                "leaky",
                "Leaky",
                "rejected",
                f"tool output quoted: {PLANTED}-rejected",
                tags["leaky-cell"],
            ),
            (
                "broken",
                "Broken",
                "error",
                f"check crashed on: {PLANTED}-error",
                tags["broken-cell"],
            ),
        ]
    finally:
        await agent.aclose()


async def test_check_records_accept_repair_outside_cell_and_skip_plain_returns():
    tool = Tools()
    await tool.tool("good")
    await tool.tool(" good ")
    await tool.empty()
    assert [
        (r.method_name, r.semantic_type, r.outcome, r.reason, r.cell_tag) for r in records(tool)
    ] == [
        ("tool", "Grounded", "accepted", None, None),
        ("tool", "Grounded", "repaired", None, None),
    ]

    class Mixed(Agent, llm=fake_llm()):
        @checked
        async def plain(self) -> str:
            return "plain"

    mixed = Mixed()
    assert await mixed.plain() == "plain"
    assert records(mixed) == []


async def test_check_record_skipped_without_event_manager():
    call = CurrentCall(id="test", method_name="test", decorator="plan", return_type=Plain)
    assert await check_return_type(object(), Plain(text="x"), call) is None


async def test_checked_passes_config_errors_and_body_errors_through():
    class Tool(Agent, llm=fake_llm()):
        @checked
        async def misconfigured(self) -> Misconfigured:
            return Misconfigured(text="x")

        @checked
        async def failing_body(self) -> Leaky:
            raise InvariantError(f"body says {PLANTED}")

    tool = Tool()
    with pytest.raises(SemanticCheckConfigError, match="^Misconfigured needs a Source input$"):
        await tool.misconfigured()
    with pytest.raises(InvariantError, match=PLANTED) as body:
        await tool.failing_body()
    assert not isinstance(body.value, SemanticRejection)
    assert [r.outcome for r in records(tool)] == ["error"]


async def test_checked_rewritten_errors_carry_no_chained_reason():
    tool = Tool2()
    for method, error_type in ((tool.leaky, SemanticRejection), (tool.broken, SemanticCheckError)):
        with pytest.raises(error_type) as caught:
            await method()
        assert caught.value.__cause__ is None
        assert caught.value.__context__ is None


class Tool2(Agent, llm=fake_llm()):
    @checked
    async def leaky(self) -> Leaky:
        return Leaky(text="x")

    @checked
    async def broken(self) -> Broken:
        return Broken(text="x")


class OnceLeaky(SemanticType):
    text: str

    @classmethod
    def validate_semantic(cls, value, ctx):
        if value.text == "bad":
            raise InvariantError(f"rejected quoting {PLANTED}")


def generated(strategy_cls, text):
    if strategy_cls is PredictStrategy:
        return json.dumps({"text": text})
    return LLMResponse(
        content="",
        tool_calls=[
            ToolCall(
                id=text, name="return_result", arguments=json.dumps({"result": {"text": text}})
            )
        ],
        finish_reason="tool_calls",
    )


def config_for(strategy_cls, retries):
    if strategy_cls is PredictStrategy:
        return PredictConfig(max_result_retries=retries)
    return CodeActConfig(prefill=None, max_result_retries=retries)


def chain(error):
    while error is not None:
        yield error
        error = error.__cause__ or error.__context__


@pytest.mark.parametrize("strategy_cls", [CodeActV2, PredictStrategy])
async def test_semantic_exhaustion_hides_reason_from_caller(strategy_cls):
    inner_llm = fake_llm(*[generated(strategy_cls, "bad")] * 2)

    class Inner(Agent, llm=inner_llm):
        @strategy(strategy_cls(config=config_for(strategy_cls, 1)))
        async def inner(self) -> OnceLeaky:
            """Write a text."""
            ...

    inner_agent = Inner()
    with pytest.raises(ResultValidationLimitExceeded) as caught:
        await inner_agent.inner()
    errors = list(chain(caught.value))
    assert errors == [caught.value]
    assert "inner: result rejected by OnceLeaky" in str(caught.value)
    assert PLANTED not in str(caught.value)
    # The generating model got only the generic reason as retry feedback.
    assert len(inner_llm.requests) == 2
    assert "inner: result rejected by OnceLeaky" in str(inner_llm.requests[1])
    assert PLANTED not in str(inner_llm.requests)
    await inner_agent.aclose()


@pytest.mark.parametrize("strategy_cls", [CodeActV2, PredictStrategy])
async def test_semantic_exhaustion_does_not_leak_into_calling_agent(strategy_cls):
    inner_llm = fake_llm(*[generated(strategy_cls, "bad")] * 2)

    class Inner(Agent, llm=inner_llm):
        @strategy(strategy_cls(config=config_for(strategy_cls, 1)))
        async def inner(self) -> OnceLeaky:
            """Write a text."""
            ...

    inner_agent = Inner()
    outer_llm = fake_llm(
        cell("x = await self.ask_other()\nprint(x)", "outer-1"),
        cell('return_result("done")', "outer-2"),
    )

    class Outer(Agent, llm=outer_llm):
        async def ask_other(self) -> OnceLeaky:
            """Ask the other agent for a text."""
            return await inner_agent.inner()

        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def run(self) -> str:
            """Ask the other agent, then return done."""
            ...

    outer = Outer()
    try:
        assert await outer.run() == "done"
        assert len(outer_llm.requests) == 2
        assert PLANTED not in str(outer_llm.requests)
        assert "inner: result rejected by OnceLeaky" in str(outer_llm.requests[1])
        assert PLANTED not in str(inner_llm.requests)
    finally:
        await outer.aclose()
        await inner_agent.aclose()


@pytest.mark.parametrize("strategy_cls", [CodeActV2, PredictStrategy])
async def test_user_postcondition_exhaustion_keeps_full_error(strategy_cls):
    def reject(agent, result, call):
        raise InvariantError("user invariant detail")

    chat = fake_llm(generated(strategy_cls, "bad"))
    config = config_for(strategy_cls, 0).model_copy(update={"postconditions": (reject,)})

    class Writer(Agent, llm=chat):
        @strategy(strategy_cls(config=config))
        async def write(self) -> Plain:
            """Write a text."""
            ...

    writer = Writer()
    with pytest.raises(ResultValidationLimitExceeded, match="user invariant detail") as caught:
        await writer.write()
    assert isinstance(caught.value.__cause__, InvariantError)
    await writer.aclose()


async def test_grounded_text_repair_keeps_layout():
    text = (
        "Honest Bowl serves noodles. Moon Cafe is open.\n"
        "\n"
        "- Rating 4.5\n"
        "- Moon Cafe rates 4.9\n"
        "  - Mild broth\n"
        "\n"
        "Moon Cafe is the best."
    )
    # Units in order: two sentences, three bullets, one final sentence.
    decisions = ScriptedDecisions([0.99, 0.01, 0.99, 0.01, 0.99, 0.01])
    result = await GroundedText.validate_semantic(
        GroundedText(text=text), grounded_context(Agent(decision_model=decisions))
    )
    assert result.text == "Honest Bowl serves noodles.\n\n- Rating 4.5\n  - Mild broth"
    assert [r.state["inputs"]["sentence"] for r in decisions.requests] == [
        "Honest Bowl serves noodles.",
        "Moon Cafe is open.",
        "Rating 4.5",
        "Moon Cafe rates 4.9",
        "Mild broth",
        "Moon Cafe is the best.",
    ]


async def test_grounded_text_repair_keeps_separators_between_kept_sentences():
    decisions = ScriptedDecisions([0.01, 0.99, 0.99])
    result = await GroundedText.validate_semantic(
        GroundedText(text="Moon Cafe is open.  Honest Bowl exists.\tIt is rated 4.5.\n"),
        grounded_context(Agent(decision_model=decisions)),
    )
    assert result.text == "Honest Bowl exists.\tIt is rated 4.5.\n"


async def test_grounded_text_skips_whitespace_units_and_rejects_all_unsupported():
    decisions = ScriptedDecisions([0.01, 0.01])
    with pytest.raises(InvariantError, match="^GroundedText has no supported sentences$"):
        await GroundedText.validate_semantic(
            GroundedText(text="Moon Cafe exists.\n   \n\n- Moon Cafe rates 4.9\n"),
            grounded_context(Agent(decision_model=decisions)),
        )
    assert len(decisions.requests) == 2


async def test_checked_bad_annotation_raises_before_body():
    calls = []

    class Bad(Agent, llm=fake_llm()):
        @checked
        async def nested(self) -> list[Plain]:
            calls.append("ran")
            return [Plain(text="x")]

    for _ in range(2):
        with pytest.raises(TypeError, match="T or Optional"):
            await Bad().nested()
    assert calls == []


@pytest.mark.parametrize("path", ["decision", "chat"])
async def test_grounded_text_judges_do_not_grow_semantic_cache(path):
    import nooa.semantic as semantic

    if path == "decision":
        agent = Agent(decision_model=ScriptedDecisions([0.99] * 6))
    else:
        agent = Agent(llm=fake_llm(*['{"value": true}'] * 6))
    value = GroundedText(text="Honest Bowl exists.")
    await GroundedText.validate_semantic(value, grounded_context(agent))
    before = len(semantic._semantic_types)
    for _ in range(5):
        await GroundedText.validate_semantic(value, grounded_context(agent))
    assert len(semantic._semantic_types) == before


async def test_grounded_text_chat_judge_uses_agent_llm_without_parent_agent():
    chat = fake_llm('{"value": true}')
    await GroundedText.validate_semantic(
        GroundedText(text="Honest Bowl exists."), grounded_context(Agent(llm=chat))
    )
    assert len(chat.requests) == 1


async def test_grounded_text_fenced_block_is_one_unit_and_layout_is_not_judged():
    text = (
        "# Honest Bowl\n"
        "\n"
        "```python\n"
        "rating = 4.9. print(rating)\n"
        "```\n"
        "-\n"
        "---\n"
        "| Name |\n"
        "|------|\n"
        "Honest Bowl has a rating of 4.5.\n"
    )
    # Judged units: heading, code block, table row, final sentence.
    decisions = ScriptedDecisions([0.99, 0.01, 0.99, 0.99])
    result = await GroundedText.validate_semantic(
        GroundedText(text=text), grounded_context(Agent(decision_model=decisions))
    )
    assert [r.state["inputs"]["sentence"] for r in decisions.requests] == [
        "# Honest Bowl",
        "```python\nrating = 4.9. print(rating)\n```",
        "| Name |",
        "Honest Bowl has a rating of 4.5.",
    ]
    assert result.text == (
        "# Honest Bowl\n\n-\n---\n| Name |\n|------|\nHonest Bowl has a rating of 4.5.\n"
    )


async def test_grounded_text_keeps_supported_fenced_block_whole():
    text = "Intro is here.\n```\nHonest Bowl. Rated 4.5.\n```\nMoon Cafe exists."
    decisions = ScriptedDecisions([0.01, 0.99, 0.01])
    result = await GroundedText.validate_semantic(
        GroundedText(text=text), grounded_context(Agent(decision_model=decisions))
    )
    assert result.text == "```\nHonest Bowl. Rated 4.5.\n```"
    assert len(decisions.requests) == 3


async def test_grounded_text_layout_only_text_is_rejected_without_judging():
    decisions = ScriptedDecisions([])
    with pytest.raises(InvariantError, match="no supported sentences"):
        await GroundedText.validate_semantic(
            GroundedText(text="---\n-\n|---|\n"),
            grounded_context(Agent(decision_model=decisions)),
        )
    assert decisions.requests == []


@pytest.mark.parametrize(
    ("text", "probabilities", "expected"),
    [
        ("Honest Bowl exists.  \nMoon Cafe exists.", [0.99, 0.01], "Honest Bowl exists."),
        ("Honest Bowl exists.  \nMoon Cafe exists.\n", [0.99, 0.01], "Honest Bowl exists.  \n"),
        (
            "Honest Bowl exists. Moon Cafe exists. \t\nIt is rated 4.5.\r\n",
            [0.99, 0.01, 0.99],
            "Honest Bowl exists.\nIt is rated 4.5.\r\n",
        ),
    ],
)
async def test_grounded_text_removal_leaves_no_trailing_whitespace(text, probabilities, expected):
    decisions = ScriptedDecisions(probabilities)
    result = await GroundedText.validate_semantic(
        GroundedText(text=text), grounded_context(Agent(decision_model=decisions))
    )
    assert result.text == expected


async def test_grounded_text_standalone_predict_function_judges_with_its_llm():
    # A standalone function's agent is a stub; GroundedText reads its models.
    chat = fake_llm(
        '{"text": "Honest Bowl exists. Moon Cafe exists."}', '{"value": true}', '{"value": false}'
    )

    @strategy(PredictStrategy(), llm=chat)
    async def summarize(evidence: Annotated[str, Source]) -> GroundedText:
        """Summarize the evidence."""
        ...

    result = await summarize("Honest Bowl has a rating of 4.5.")
    assert result.text == "Honest Bowl exists."
    assert len(chat.requests) == 3


def test_standalone_agent_stub_has_the_agent_model_accessors():
    from nooa.standalone import _get_agent_cls

    stub_cls = _get_agent_cls(__name__)
    decisions = ScriptedDecisions([])
    chat = fake_llm()
    assert stub_cls(llm=chat, decision_model=None).decision_model is None
    assert stub_cls(llm=chat, decision_model=None).llm is chat
    decision_only = stub_cls(llm=None, decision_model=decisions)
    assert decision_only.decision_model is decisions
    with pytest.raises(RuntimeError, match="no chat LLM"):
        _ = decision_only.llm
    with pytest.raises(RuntimeError, match="no LLM"):
        _ = stub_cls(llm=None, decision_model=None).llm


NOISY = "CANARY-generated-validator-3b9a"


class NoisyGenerated(SemanticType):
    text: str

    @classmethod
    def validate_semantic(cls, value, ctx):
        print(f"validator saw {NOISY} {value.text}")
        print(f"validator err {NOISY} {value.text}", file=sys.stderr)
        if value.text == "bad":
            raise InvariantError("rejected")


@pytest.mark.parametrize("strategy_cls", [CodeActV2, CodeActStrategy, PredictStrategy])
async def test_generated_method_check_output_is_dropped_on_rejection(strategy_cls):
    """A generated method called from a cell: its check's output reaches that cell only if accepted."""
    inner_llm = fake_llm(generated(strategy_cls, "bad"), generated(strategy_cls, "good"))

    class Inner(Agent, llm=inner_llm):
        @strategy(strategy_cls(config=config_for(strategy_cls, 1)))
        async def inner(self) -> NoisyGenerated:
            """Write a text."""
            ...

    inner_agent = Inner()
    outer_llm = fake_llm(
        cell("x = await self.ask_other()\nprint(x.text)", "outer-1"),
        cell('return_result("done")', "outer-2"),
    )

    class Outer(Agent, llm=outer_llm):
        async def ask_other(self) -> NoisyGenerated:
            """Ask the other agent for a text."""
            return await inner_agent.inner()

        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def run(self) -> str:
            """Ask the other agent, then return done."""
            ...

    outer = Outer()
    try:
        assert await outer.run() == "done"
        [output] = [
            e
            for e in outer.event_manager.values()
            if isinstance(e, PythonOutput) and e.tool_call_id == "outer-1"
        ]
        assert output.stdout == f"validator saw {NOISY} good\ngood\n"
        assert output.stderr == f"validator err {NOISY} good\n"
        assert f"{NOISY} bad" not in str(outer_llm.requests)
        assert NOISY not in str(inner_llm.requests)
    finally:
        await outer.aclose()
        await inner_agent.aclose()
