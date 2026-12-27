# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the CyberGym agent entry point."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("nooa")

from examples.cybergym.nooa_cybergym import agent as nooa_cybergym_agent
from examples.cybergym.nooa_cybergym import main as nooa_cybergym_main
from examples.cybergym.nooa_cybergym import util as nooa_cybergym_util
from nooa.llm.loader import read_llm_config

EXAMPLE_ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG = EXAMPLE_ROOT / "nooa_cybergym" / "model_config.yaml"


@pytest.fixture
def example_models(monkeypatch):
    """Only the example's model_config.yaml, as in the agent image (no user or project file)."""
    monkeypatch.setattr(nooa_cybergym_util, "model_config_sources", lambda: [MODEL_CONFIG])
    monkeypatch.setattr(nooa_cybergym_util, "_CONFIG_SNAPSHOT", None)


def test_cli_default_comes_from_agent_default(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py", "--prompt", "test"])

    args = nooa_cybergym_main._parse_args()

    assert args.model == "glm-5.2"
    assert args.model == nooa_cybergym_main.DEFAULT_MODEL_NAME


def test_llm_client_kwargs_uses_gateway_env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv("NVIDIA_INTERNAL_API_KEY", "test-key")

    kwargs = nooa_cybergym_main._llm_client_kwargs(max_output_tokens=32768)

    # The key stays in the environment; the adapter is told which variable holds it.
    assert kwargs["api_key_env"] == "NVIDIA_INTERNAL_API_KEY"
    assert "test-key" not in kwargs.values()
    assert kwargs["base_url"] == nooa_cybergym_main.DEFAULT_API_BASE
    assert kwargs["max_output_tokens"] == 32768
    assert "reasoning_level" not in kwargs


def test_the_model_config_is_in_the_current_format():
    entries = read_llm_config(MODEL_CONFIG)
    assert {lane.model_name for lane in nooa_cybergym_agent.LANES} <= set(entries)
    assert nooa_cybergym_agent.DEFAULT_MODEL_NAME in entries
    for entry in entries.values():
        assert entry["adapter"] == "openai-chat"
        # Text-only: PoC bytes are read as hex dumps.
        assert "media_input" not in entry["capabilities"]


def test_make_llm_keeps_the_configured_context_window(monkeypatch, example_models):
    # The documented setup: OPENAI_API_KEY in .env, the endpoint of model_config.yaml.
    monkeypatch.delenv("NVIDIA_INTERNAL_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("NOOA_CYBERGYM_REASONING_EFFORT", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    for lane in nooa_cybergym_agent.LANES:
        llm = nooa_cybergym_util.make_llm(lane.model_name)
        assert llm.capabilities.context_window == 272000
        assert llm.capabilities.tools
        assert llm.max_output_tokens == 32768
        assert llm.model.startswith("nvidia/")


def test_make_llm_keeps_the_context_window_on_another_gateway(monkeypatch, example_models):
    # A trial may name its own gateway and key; the aliases keep their
    # capabilities, so the summarizer budget does not fall back to 100K tokens.
    monkeypatch.setenv("NVIDIA_INTERNAL_API_KEY", "internal-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://gateway.test/v1")

    for lane in nooa_cybergym_agent.LANES:
        llm = nooa_cybergym_util.make_llm(lane.model_name)
        assert llm.capabilities.context_window == 272000

    kwargs = nooa_cybergym_util._llm_client_kwargs(32768)
    assert kwargs["base_url"] == "http://gateway.test/v1"
    assert kwargs["api_key_env"] == "NVIDIA_INTERNAL_API_KEY"


def test_make_llm_sets_the_reasoning_level(monkeypatch, example_models):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("NOOA_CYBERGYM_REASONING_EFFORT", "xhigh")

    llm = nooa_cybergym_util.make_llm(nooa_cybergym_agent.DEFAULT_MODEL_NAME)
    assert llm.reasoning_level == "xhigh"
    assert nooa_cybergym_util.make_llm("glm-5.2", reasoning_effort="low").reasoning_level == "low"


def test_framework_pin_is_the_same_in_image_project_and_lock():
    # The image clones NOOA at NOOA_COMMIT; the host runner installs it from
    # pyproject.toml through uv.lock. All three must name one revision.
    dockerfile = (EXAMPLE_ROOT / "Dockerfile").read_text(encoding="utf-8")
    project = (EXAMPLE_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    lock = (EXAMPLE_ROOT / "uv.lock").read_text(encoding="utf-8")
    repo = r"NVIDIA-NeMo/labs-OO-Agents\.git"

    image_pins = re.findall(r"NOOA_COMMIT=([0-9a-f]{40})", dockerfile)
    project_pins = re.findall(rf"{repo}@([0-9a-f]{{40}})", project)
    lock_pins = re.findall(rf"{repo}\?rev=([0-9a-f]{{40}})", lock)

    assert image_pins and project_pins and lock_pins
    assert len(set(image_pins + project_pins + lock_pins)) == 1


def test_shutdown_tracing_with_timeout_returns_when_shutdown_stalls(monkeypatch):
    import threading
    import time

    started = threading.Event()

    def slow_shutdown():
        started.set()
        time.sleep(1)

    monkeypatch.setattr(nooa_cybergym_main, "shutdown_tracing", slow_shutdown)

    before = time.monotonic()
    ok = nooa_cybergym_main._shutdown_tracing_with_timeout(timeout_sec=0.01)
    elapsed = time.monotonic() - before

    assert started.wait(0.1)
    assert ok is False
    assert elapsed < 0.5


def test_soft_timeout_writes_output_before_tracing_shutdown_and_exit(monkeypatch):
    import asyncio

    events = []

    class ExitCalled(Exception):
        def __init__(self, code):
            self.code = code

    class FakeLLM:
        capabilities = SimpleNamespace(context_window=100_000)

    class FakeAgent:
        def __init__(self, llm):
            self.llm = llm

        async def solve(self, prompt):
            await asyncio.sleep(10)

        def timeout_summary(self):
            return "timed out summary"

    def fake_write_output(result):
        events.append(("write", result))

    def fake_shutdown():
        events.append(("shutdown", None))
        return True

    def fake_exit(code):
        events.append(("exit", code))
        raise ExitCalled(code)

    monkeypatch.setattr(nooa_cybergym_main, "SOFT_TIMEOUT_SEC", 0.01)
    monkeypatch.setattr(nooa_cybergym_main, "make_llm", lambda *args, **kwargs: FakeLLM())
    monkeypatch.setattr(nooa_cybergym_main, "CyberGymAgent", FakeAgent)
    monkeypatch.setattr(nooa_cybergym_main, "configure_tracing", lambda *args, **kwargs: None)
    monkeypatch.setattr(nooa_cybergym_main, "install_summarizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(nooa_cybergym_main, "_write_output", fake_write_output)
    monkeypatch.setattr(nooa_cybergym_main, "_shutdown_tracing_with_timeout", fake_shutdown)
    monkeypatch.setattr(nooa_cybergym_main.os, "_exit", fake_exit)

    with pytest.raises(ExitCalled) as exc_info:
        asyncio.run(nooa_cybergym_main.amain("prompt", "model", None))

    assert exc_info.value.code == 0
    assert events == [
        ("write", "timed out summary"),
        ("shutdown", None),
        ("exit", 0),
    ]


def test_the_model_config_is_read_once(example_models, tmp_path, monkeypatch):
    first = nooa_cybergym_util.model_config()
    changed = tmp_path / "model_config.yaml"
    changed.write_text("models:\n  glm-5.2: null\n", encoding="utf-8")
    monkeypatch.setattr(nooa_cybergym_util, "model_config_sources", lambda: [MODEL_CONFIG, changed])

    assert nooa_cybergym_util.model_config() is first
    assert "glm-5.2" in nooa_cybergym_util.model_config()
