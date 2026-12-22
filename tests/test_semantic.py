# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Semantic contracts on generated results and deterministic async tools."""

import json
from collections import deque
from types import SimpleNamespace
from typing import Annotated

import pytest

from nooa import (
    Agent,
    GroundedText,
    InvariantError,
    SemanticCheckConfigError,
    SemanticContext,
    SemanticType,
    Source,
    checked,
    strategy,
)
from nooa.config import CodeActConfig, PredictConfig
from nooa.decisions.client import BooleanAnswer, DecisionResponse
from nooa.semantic import check_return_type
from nooa.strategies import CodeActStrategy, PredictStrategy
from nooa.strategies.current_call import CurrentCall
from nooa.unifiedllm import AssistantText, FakeLLMClient, LLMResponse, ToolCall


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


class Tools(Agent, llm=FakeLLMClient()):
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


async def test_checked_accept_replace_reject_and_plain_method():
    tool = Tools()
    assert (await tool.tool("good")).text == "good"
    assert (await tool.tool(" good ")).text == "good"
    with pytest.raises(InvariantError, match="Use the source"):
        await tool.tool("bad")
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
            return LLMResponse(
                parts=(AssistantText(text='{"text": "' + text + '"}'),), finish_reason="stop"
            )
        return LLMResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id=text, name="return_result", arguments=json.dumps({"result": {"text": text}})
                )
            ],
            finish_reason="tool_calls",
        )

    fake = FakeLLMClient([response("bad"), response(" good ")], strict_exhaustion=True)

    class Writer(Agent, llm=fake):
        @strategy(strategy_cls())
        async def answer(self, source: Annotated[str, Source]) -> Grounded:
            """Answer using the source."""
            ...

    assert (await Writer().answer("good")).text == "good"
    assert fake.call_count == 2
    assert "Use the source: good" in str(fake.calls[1].messages)


@pytest.mark.parametrize("config_cls", [CodeActConfig, PredictConfig])
def test_default_and_override(config_cls):
    assert config_cls().postconditions == (check_return_type,)
    assert config_cls(postconditions=[]).postconditions == ()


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
    chat = FakeLLMClient(
        [
            LLMResponse(parts=(AssistantText(text='{"value": true}'),), finish_reason="stop"),
            LLMResponse(parts=(AssistantText(text='{"value": false}'),), finish_reason="stop"),
        ],
        strict_exhaustion=True,
    )
    with caplog.at_level("DEBUG", logger="nooa.semantic"):
        result = await GroundedText.validate_semantic(
            GroundedText(text="Honest Bowl exists. Moon Cafe exists."),
            grounded_context(Agent(llm=chat)),
        )
    assert result.text == "Honest Bowl exists."
    assert chat.call_count == 2
    assert "Honest Bowl has a rating of 4.5." in str(chat.calls[0].messages)
    assert "chat LLM fake-model" in caplog.text


async def test_grounded_text_never_falls_back_on_decision_service_error():
    decisions = ScriptedDecisions([RuntimeError("decision service is down")])
    chat = FakeLLMClient(strict_exhaustion=True)
    with pytest.raises(RuntimeError, match="decision service is down"):
        await GroundedText.validate_semantic(
            GroundedText(text="Honest Bowl exists."),
            grounded_context(Agent(llm=chat, decision_model=decisions)),
        )
    assert chat.call_count == 0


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
            return LLMResponse(
                parts=(AssistantText(text=json.dumps({"text": text})),), finish_reason="stop"
            )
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

    chat = FakeLLMClient(
        [response("Moon Cafe exists."), response("Honest Bowl exists.")], strict_exhaustion=True
    )
    decisions = ScriptedDecisions([0.01, 0.99])

    class Writer(Agent, llm=chat, decision_model=decisions):
        @strategy(strategy_cls())
        async def summarize(self, evidence: Annotated[str, Source]) -> GroundedText:
            """Summarize the evidence."""
            ...

    result = await Writer().summarize("Honest Bowl exists.")
    assert result.text == "Honest Bowl exists."
    assert chat.call_count == 2
    assert len(decisions.requests) == 2
    assert "no supported sentences" in str(chat.calls[1].messages)


@pytest.mark.parametrize("strategy_cls", [CodeActStrategy, PredictStrategy])
async def test_grounded_text_missing_source_is_not_retried(strategy_cls):
    if strategy_cls is PredictStrategy:
        response = LLMResponse(
            parts=(AssistantText(text='{"text": "Anything."}'),), finish_reason="stop"
        )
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
    chat = FakeLLMClient([response], strict_exhaustion=True)

    class Writer(Agent, llm=chat):
        @strategy(strategy_cls())
        async def summarize(self) -> GroundedText:
            """Summarize."""
            ...

    # Non-InvariantError postcondition bugs keep the existing RuntimeError wrapper.
    with pytest.raises(RuntimeError, match="postcondition") as raised:
        await Writer().summarize()
    assert isinstance(raised.value.__cause__, SemanticCheckConfigError)
    assert chat.call_count == 1
