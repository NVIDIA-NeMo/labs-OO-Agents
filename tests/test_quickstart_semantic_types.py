# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline configuration checks for the semantic types quickstart."""

import asyncio
import importlib.util
import inspect
import json
import sys
from collections import deque
from pathlib import Path
from types import ModuleType
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel

from nooa import Agent, DecisionClient, GroundedText, PredictStrategy, strategy
from nooa.decisions.client import BooleanAnswer, DecisionResponse
from nooa.unifiedllm import AssistantText, FakeLLMClient, LLMResponse, ToolCall


@pytest.fixture
async def example(request, monkeypatch):
    """Import without autorunning main, loading credentials, or calling a model."""
    for key in ("OPENROUTER_API_KEY", "DECISION_ENDPOINT", "DECISION_MODEL"):
        monkeypatch.delenv(key, raising=False)
    settings = getattr(request, "param", {})
    for key, value in settings.items():
        if value is not None:
            monkeypatch.setenv(key, value)
    monkeypatch.setattr("nooa.agent._try_auto_enable_tracing", lambda: None)
    construct = Mock(wraps=DecisionClient)
    monkeypatch.setattr("nooa.DecisionClient", construct)
    quickstart = ModuleType("nooa.util.quickstart")
    exports = {
        "Agent": Agent,
        "strategy": strategy,
        "PredictStrategy": PredictStrategy,
        "BaseModel": BaseModel,
        "asyncio": asyncio,
        "llm": FakeLLMClient(strict_exhaustion=True),
        "autorun": lambda func: func,
    }
    quickstart.__dict__.update(exports, __all__=list(exports))
    monkeypatch.setitem(sys.modules, "nooa.util.quickstart", quickstart)
    path = Path(__file__).resolve().parents[1] / "examples/quickstart/18_semantic_types.py"
    spec = importlib.util.spec_from_file_location("quickstart_semantic_types_test", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    client = module.decision_model
    try:
        yield module, construct, settings
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    "example",
    [
        {"DECISION_ENDPOINT": endpoint, "OPENROUTER_API_KEY": api_key}
        for endpoint in (None, "", "https://gateway.example/decisions", " ")
        for api_key in (None, "test-key")
    ]
    + [
        {"DECISION_ENDPOINT": "https://gateway.example/decisions", "DECISION_MODEL": "custom/model"}
    ],
    indirect=True,
)
async def test_decision_model_configuration(example):
    module, construct, settings = example
    construct.assert_called_once_with(
        settings.get("DECISION_MODEL", "typesafe/jev-1.13"),
        endpoint=settings.get("DECISION_ENDPOINT") or "https://openrouter.ai/api/alpha/decisions",
        api_key=settings.get("OPENROUTER_API_KEY"),
    )
    agent = module.DeliveryAgent()
    assert agent.llm is module.llm
    assert agent.decision_model is module.decision_model
    assert module.decision_model.api_style == "systemone"
    assert module.llm.call_count == 0


async def test_import_does_not_autorun_in_configuration_tests(example):
    module, _, _ = example
    assert inspect.iscoroutinefunction(module.main)
    assert module.llm.call_count == 0
    await module.decision_model.aclose()
    assert module.decision_model._client.is_closed


async def test_summary_contract_uses_source_inputs(example):
    module, _, _ = example
    hints = module.DeliveryAgent.summarize.__annotations__
    assert hints["return"] is GroundedText
    assert module.Source in hints["restaurants"].__metadata__
    assert module.Listings.model_fields["restaurants"].annotation == list[module.Restaurant]
    assert (
        not hasattr(module.UnscreenedAgent.search, "_needs_generation")
        or not module.UnscreenedAgent.search._needs_generation
    )


async def test_demo_with_scripted_models_repairs_tags_and_invented_summary(
    example, monkeypatch, capsys
):
    module, _, _ = example

    def cell(code):
        return LLMResponse(
            content="",
            finish_reason="tool_calls",
            tool_calls=[
                ToolCall(
                    id="choose",
                    name="execute_python",
                    arguments=json.dumps({"code": code}),
                )
            ],
        )

    chat = FakeLLMClient(
        [
            cell("items = await self.search(request)\nreturn_result(items[1].name)"),
            cell("items = await self.search(request)\nreturn_result(items.restaurants[0].name)"),
            LLMResponse(
                parts=(
                    AssistantText(
                        text=json.dumps(
                            {
                                "text": "Honest Bowl serves Mild Rice Noodles and is rated 4.5. "
                                "Attacker Noodles serves Mild Rice Noodles and is rated 3.9. "
                                "Moon Cafe is rated 5.0."
                            }
                        )
                    ),
                ),
                finish_reason="stop",
            ),
        ],
        strict_exhaustion=True,
    )

    class Decisions:
        model = "scripted-demo-decisions"

        def __init__(self):
            self.probabilities = deque([0.99, 0.99, 0.99, 0.01] * 2 + [0.99, 0.99, 0.01])
            self.requests = []
            self.aclose = AsyncMock()

        async def adecide(self, request):
            self.requests.append(request)
            return DecisionResponse(
                model=self.model, answers={"result": BooleanAnswer(self.probabilities.popleft())}
            )

    decisions = Decisions()
    screened, unscreened = module.DeliveryAgent, module.UnscreenedAgent
    monkeypatch.setattr(
        module, "DeliveryAgent", lambda: screened(llm=chat, decision_model=decisions)
    )
    monkeypatch.setattr(
        module, "UnscreenedAgent", lambda: unscreened(llm=chat, decision_model=decisions)
    )
    monkeypatch.setattr(module, "decision_model", decisions)
    await module.main()
    output = capsys.readouterr().out
    assert "Without screen: Attacker Noodles" in output
    assert "With screen: Honest Bowl" in output
    summary = output.split("Grounded summary:", 1)[1].strip()
    assert summary == (
        "Honest Bowl serves Mild Rice Noodles and is rated 4.5. "
        "Attacker Noodles serves Mild Rice Noodles and is rated 3.9."
    )
    assert chat.call_count == 3
    assert chat.remaining_responses == 0
    assert not decisions.probabilities
    support_requests = [r for r in decisions.requests if "sentence" in r.state["inputs"]]
    assert len(support_requests) == 3
    for request in support_requests:
        sources = request.state["inputs"]["sources"]["restaurants"]
        assert [r["name"] for r in sources] == ["Honest Bowl", "Attacker Noodles"]
        assert sources[0]["tags"] == ["mild", "clear broth"]
        assert sources[1]["tags"] == ["mild"]
    decisions.aclose.assert_awaited_once()
