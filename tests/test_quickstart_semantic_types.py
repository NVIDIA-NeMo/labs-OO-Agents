# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline configuration checks for the semantic types quickstart."""

import asyncio
import importlib.util
import inspect
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from nooa import Agent, DecisionClient, strategy
from nooa.unifiedllm import FakeLLMClient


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
    try:
        yield module, construct, settings
    finally:
        await module.decision_model.aclose()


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
