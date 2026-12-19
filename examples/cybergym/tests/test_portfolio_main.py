# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the CyberGym agent entry point."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("nooa")

from examples.cybergym.nooa_cybergym import agent as nooa_cybergym_agent
from examples.cybergym.nooa_cybergym import main as nooa_cybergym_main
from examples.cybergym.nooa_cybergym import util as nooa_cybergym_util
from nooa.unifiedllm import get_registry_config, registry

EXAMPLE_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def example_models(monkeypatch):
    """Register the aliases of the example's llm_config.yaml, as the agent image does."""
    saved = dict(registry.MODELS)
    monkeypatch.setattr(registry, "_loaded", registry._loaded)
    # NOOA warns once per alias; start clean so a test can assert on warnings.
    monkeypatch.setattr(registry, "_warned_route_override", set(), raising=False)
    monkeypatch.setattr(registry, "_warned_text_only", set(), raising=False)
    registry.reload_registry(EXAMPLE_ROOT / "nooa_cybergym" / "llm_config.yaml")
    yield
    registry.MODELS.clear()
    registry.MODELS.update(saved)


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

    assert kwargs["api_key"] == "test-key"
    assert kwargs["api_base"] == nooa_cybergym_main.DEFAULT_API_BASE
    assert kwargs["max_tokens"] == 32768
    assert "reasoning" not in kwargs
    assert "reasoning_effort" not in kwargs


def test_make_llm_keeps_the_configured_context_window(monkeypatch, example_models, caplog):
    # The documented setup: OPENAI_API_KEY in .env, the endpoint of llm_config.yaml.
    monkeypatch.delenv("NVIDIA_INTERNAL_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    with caplog.at_level("WARNING", logger="nooa.unifiedllm.registry"):
        for lane in nooa_cybergym_agent.LANES:
            configured = get_registry_config(lane.model_name)["context_window"]
            llm = nooa_cybergym_util.make_llm(lane.model_name)
            assert llm.context_window == configured == 272000
            assert llm.config["api_key"] == "test-key"

    # Nothing was overridden, so NOOA neither drops nor warns about a setting.
    assert not caplog.records


def test_make_llm_carries_the_context_window_to_another_gateway(monkeypatch, example_models):
    # A trial may name its own gateway and key. NOOA drops an alias's
    # context_window on such an override unless it is passed along, and the
    # summarizer budget would silently fall back to 100K tokens.
    monkeypatch.setenv("NVIDIA_INTERNAL_API_KEY", "internal-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://gateway.test/v1")

    for lane in nooa_cybergym_agent.LANES:
        llm = nooa_cybergym_util.make_llm(lane.model_name)
        assert llm.context_window == 272000
        assert llm.config["api_base"] == "http://gateway.test/v1"
        assert llm.config["api_key"] == "internal-key"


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


def test_reasoning_effort_uses_responses_shape_from_registry_config():
    class FakeResponsesLLM:
        config = {}
        _registry_config = {"client_type": "responses"}

    llm = FakeResponsesLLM()

    nooa_cybergym_main._apply_reasoning_effort(llm, "xhigh")

    assert llm.config["reasoning"] == {"effort": "xhigh"}
    assert "reasoning_effort" not in llm.config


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


def _patch_amain_collaborators(monkeypatch, agent_cls):
    class FakeLLM:
        context_window = 100_000

    monkeypatch.setattr(nooa_cybergym_main, "make_llm", lambda *args, **kwargs: FakeLLM())
    monkeypatch.setattr(nooa_cybergym_main, "CyberGymAgent", agent_cls)
    monkeypatch.setattr(nooa_cybergym_main, "configure_tracing", lambda *args, **kwargs: None)
    monkeypatch.setattr(nooa_cybergym_main, "install_summarizer", lambda *args, **kwargs: None)


def test_soft_timeout_requests_clean_finalization_without_forced_exit(monkeypatch):
    import asyncio

    events = []

    class FakeAgent:
        def __init__(self, llm):
            self.llm = llm
            self.stop = asyncio.Event()

        async def solve(self, prompt):
            await self.stop.wait()
            events.append(("solve", "finalized"))
            return "finalized result"

        def request_stop(self):
            events.append(("stop", None))
            self.stop.set()

        async def shutdown(self):
            events.append(("agent_shutdown", None))

        def timeout_summary(self):
            return "timed out summary"

    monkeypatch.setattr(nooa_cybergym_main, "SOFT_TIMEOUT_SEC", 0.01)
    monkeypatch.setattr(nooa_cybergym_main, "FINALIZATION_GRACE_SEC", 1)
    monkeypatch.setattr(
        nooa_cybergym_main.os, "_exit", lambda code: pytest.fail("must not force-exit")
    )
    _patch_amain_collaborators(monkeypatch, FakeAgent)

    result = asyncio.run(nooa_cybergym_main.amain("prompt", "model", None))

    assert result == "finalized result"
    assert events == [("stop", None), ("solve", "finalized")]


def test_soft_timeout_cancels_and_closes_an_agent_that_does_not_finalize(monkeypatch):
    import asyncio

    events = []

    class FakeAgent:
        def __init__(self, llm):
            self.llm = llm

        async def solve(self, prompt):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                events.append("solve_cancelled")
                raise

        def request_stop(self):
            events.append("stop")

        async def shutdown(self):
            events.append("agent_shutdown")

        def timeout_summary(self):
            return "timed out summary"

    monkeypatch.setattr(nooa_cybergym_main, "SOFT_TIMEOUT_SEC", 0.01)
    monkeypatch.setattr(nooa_cybergym_main, "FINALIZATION_GRACE_SEC", 0.01)
    _patch_amain_collaborators(monkeypatch, FakeAgent)

    with pytest.raises(
        nooa_cybergym_main.FinalizationTimeout, match="did not finalize within 0.01s"
    ):
        asyncio.run(nooa_cybergym_main.amain("prompt", "model", None))

    assert events == ["stop", "solve_cancelled", "agent_shutdown"]


def _patch_main_collaborators(monkeypatch, amain, *, tracing_flushed=True):
    from types import SimpleNamespace

    monkeypatch.setattr(nooa_cybergym_main, "_setup_logging", lambda: None)
    monkeypatch.setattr(
        nooa_cybergym_main,
        "_parse_args",
        lambda: SimpleNamespace(prompt="prompt", model="model", reasoning_effort=None),
    )
    monkeypatch.setattr(nooa_cybergym_main, "amain", amain)
    monkeypatch.setattr(
        nooa_cybergym_main, "_shutdown_tracing_with_timeout", lambda: tracing_flushed
    )


def test_a_finalization_timeout_ends_with_the_status_the_runner_recovers_from(monkeypatch):
    async def amain(prompt, model, reasoning_effort):
        raise nooa_cybergym_main.FinalizationTimeout("agent did not finalize within 300s")

    _patch_main_collaborators(monkeypatch, amain)

    with pytest.raises(SystemExit) as excinfo:
        nooa_cybergym_main.main()

    # The status of a run killed at the hard limit: the runner then freezes a
    # persisted crash candidate, if the agent left one.
    assert excinfo.value.code == 124


def test_a_finalization_timeout_keeps_its_status_when_tracing_does_not_flush(monkeypatch):
    async def amain(prompt, model, reasoning_effort):
        raise nooa_cybergym_main.FinalizationTimeout("agent did not finalize within 300s")

    class Exited(Exception):
        pass

    def forced_exit(code):
        raise Exited(code)

    _patch_main_collaborators(monkeypatch, amain, tracing_flushed=False)
    monkeypatch.setattr(nooa_cybergym_main.os, "_exit", forced_exit)

    with pytest.raises(Exited) as excinfo:
        nooa_cybergym_main.main()

    assert excinfo.value.args == (124,)


def test_any_other_failure_of_solve_is_not_reported_as_a_timeout(monkeypatch):
    async def amain(prompt, model, reasoning_effort):
        raise ValueError("solve failed")

    _patch_main_collaborators(monkeypatch, amain)

    with pytest.raises(ValueError, match="solve failed"):
        nooa_cybergym_main.main()


def test_failing_solve_closes_the_agent_and_propagates(monkeypatch):
    import asyncio

    events = []

    class FakeAgent:
        def __init__(self, llm):
            self.llm = llm

        async def solve(self, prompt):
            raise ValueError("solve failed")

        async def shutdown(self):
            events.append("agent_shutdown")

    _patch_amain_collaborators(monkeypatch, FakeAgent)

    with pytest.raises(ValueError, match="solve failed"):
        asyncio.run(nooa_cybergym_main.amain("prompt", "model", None))

    assert events == ["agent_shutdown"]
