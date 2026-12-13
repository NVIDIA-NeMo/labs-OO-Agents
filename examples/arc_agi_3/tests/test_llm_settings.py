# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LLM and turn settings of the ARC example: request timeout, image input,
context window, sampling, reasoning effort and LLM calls per turn.

Each setting must reach the client or the solver from the run config
(run_multi DEFAULTS / YAML -> run_solver -> launcher -> build_llm / handle).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx
import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLE_DIR))


@pytest.fixture
def creds(monkeypatch):
    monkeypatch.setenv("ARC_LLM_MODEL", "local-model")  # unknown to litellm
    monkeypatch.setenv("ARC_LLM_BASE_URL", "http://engine.invalid/v1")
    monkeypatch.setenv("ARC_LLM_API_KEY", "test-key")
    monkeypatch.setenv("ARC_LLM_USE_RESPONSES", "0")


def test_build_llm_defaults_change_nothing(creds):
    import arc_llm

    client = arc_llm.build_llm()
    assert client.config["timeout"] == 180.0
    assert client.media_inputs == ()
    assert client._context_window is None
    for key in ("temperature", "top_p", "reasoning_effort", "allowed_openai_params"):
        assert key not in client.config


def test_build_llm_applies_each_setting(creds):
    import arc_llm

    client = arc_llm.build_llm(
        request_timeout=900.0,
        image_input=True,
        context_window=262144,
        temperature=0.6,
        top_p=0.95,
    )
    assert client.config["timeout"] == 900.0
    assert client.media_inputs == ("image",)
    assert client.context_window == 262144
    assert client.config["temperature"] == 0.6
    assert client.config["top_p"] == 0.95
    assert "timeout" not in arc_llm.build_llm(request_timeout=None).config


@pytest.fixture
def request_bodies(monkeypatch) -> list[dict]:
    """JSON bodies of the chat-completions requests the client sends (no network)."""
    from nooa.unifiedllm.unifiedllm import _ClientHttp

    bodies: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        message = {"role": "assistant", "content": "ok"}
        return httpx.Response(
            200,
            json={
                "id": "c",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    monkeypatch.setattr(
        _ClientHttp,
        "_httpx_hardening",
        staticmethod(lambda: {"transport": httpx.MockTransport(respond)}),
    )
    return bodies


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["local-model", "deepseek-reasoner"])
async def test_reasoning_effort_reaches_an_unknown_openai_compatible_model(
    creds, request_bodies, monkeypatch, model
):
    """litellm drops reasoning_effort for a name it does not know as an OpenAI model."""
    import arc_llm

    monkeypatch.setenv("ARC_LLM_MODEL", model)
    client = arc_llm.build_llm(reasoning_effort="high", temperature=0.6, top_p=0.95)
    await client.acall([{"role": "user", "content": "hi"}])
    await client.acall([{"role": "user", "content": "hi"}], reasoning_effort="medium")
    assert [body.get("reasoning_effort") for body in request_bodies] == ["high", "medium"]
    assert (request_bodies[0]["temperature"], request_bodies[0]["top_p"]) == (0.6, 0.95)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gpt-4o", "openai/gpt-4o"])
async def test_known_model_keeps_litellm_parameter_filtering(
    creds, request_bodies, monkeypatch, model
):
    import arc_llm

    monkeypatch.setenv("ARC_LLM_MODEL", model)
    client = arc_llm.build_llm(reasoning_effort="high")
    assert "allowed_openai_params" not in client.config
    await client.acall([{"role": "user", "content": "hi"}])
    assert "reasoning_effort" not in request_bodies[0]


def test_visual_input_warning():
    import arc_llm

    assert arc_llm.visual_input_warning("off", False) is None
    assert arc_llm.visual_input_warning("additive", True) is None
    for visual in ("only", "additive"):
        warning = arc_llm.visual_input_warning(visual, False)
        assert warning and "image_input" in warning and "text notice" in warning
        assert 'visual: "off"' in warning  # bare `off` is a YAML boolean


def _launcher_args(monkeypatch, argv: list[str]) -> argparse.Namespace:
    import launcher

    base = ["launcher.py", "--run-dir", "r", "--game", "g", "--variant", "memory"]
    monkeypatch.setattr(sys, "argv", base + argv)
    return launcher.parse_args()


def test_default_config_keeps_todays_behaviour(monkeypatch):
    import run_multi

    solver_argv = run_multi.llm_solver_args(dict(run_multi.DEFAULTS))
    assert solver_argv == ["--request-timeout", "180"]
    args = _launcher_args(monkeypatch, [])
    assert (args.request_timeout, args.image_input, args.context_window) == (180.0, False, None)
    assert (args.temperature, args.top_p, args.max_iterations) == (None, None, None)


def test_settings_are_forwarded_from_config_to_launcher(tmp_path, monkeypatch):
    import run_multi
    import run_solver

    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        "games: [g1]\nrequest_timeout: 0\nimage_input: true\ncontext_window: 131072\n"
        'temperature: 0.6\ntop_p: 0.95\nmax_iterations: 40\nvisual: "off"\n'
    )
    cli = argparse.Namespace(games=None, variants=None, seeded=False, no_tui=True)
    cli.image_input = False
    cfg = run_multi.load_config(str(cfg_file), cli)
    solver_argv = run_multi.llm_solver_args(cfg)
    base = ["run_solver.py", "--game", "g", "--variant", "memory", "--visual", cfg["visual"]]
    monkeypatch.setattr(sys, "argv", base + solver_argv)
    args = _launcher_args(monkeypatch, run_solver.llm_launcher_args(run_solver.parse_args()))
    assert (args.request_timeout, args.image_input, args.context_window) == (0.0, True, 131072)
    assert (args.temperature, args.top_p, args.max_iterations) == (0.6, 0.95, 40)


@pytest.mark.parametrize(
    "line",
    [
        'image_input: "false"',
        "image_input: 1",
        "max_iterations: 0",
        "max_iterations: -1",
        'max_iterations: "2"',
        "max_iterations: true",
        "max_iterations: 1.5",
        "context_window: 0",
        "context_window: true",
        "request_timeout: -5",
        "request_timeout: false",
        'temperature: "hot"',
        "top_p: -0.1",
        "request_timeout: .nan",
        "request_timeout: .inf",
        "temperature: .inf",
        "top_p: .nan",
    ],
)
def test_invalid_settings_stop_the_run_before_it_starts(tmp_path, line):
    import run_multi

    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(f"games: [g1]\n{line}\n")
    cli = argparse.Namespace(games=None, variants=None, seeded=False, no_tui=True)
    cli.image_input = False
    with pytest.raises(ValueError, match=line.split(":")[0]):
        run_multi.load_config(str(cfg_file), cli)


@pytest.mark.parametrize(
    "flag, value",
    [("--max-iterations", v) for v in ("0", "-1", "1.5", "x")]
    + [("--context-window", "0"), ("--request-timeout", "-1"), ("--request-timeout", "x")]
    + [("--temperature", "-0.2"), ("--top-p", "-0.1")]
    + [
        (flag, v)
        for flag in ("--request-timeout", "--temperature", "--top-p")
        for v in ("nan", "inf")
    ],
)
def test_command_lines_reject_bad_values(monkeypatch, flag, value):
    """Each entry point refuses the value while parsing, before it starts a process."""
    import run_multi
    import run_solver

    argvs = [
        (run_multi.parse_args, ["run_multi.py"]),
        (run_solver.parse_args, ["run_solver.py", "--game", "g", "--variant", "memory"]),
    ]
    for parse, argv in argvs:
        monkeypatch.setattr(sys, "argv", argv + [flag, value])
        with pytest.raises(SystemExit):
            parse()
    with pytest.raises(SystemExit):
        _launcher_args(monkeypatch, [flag, value])


def test_command_lines_accept_zero_sampling(monkeypatch):
    import run_multi
    import run_solver

    zero = ["--temperature", "0", "--top-p", "0"]
    monkeypatch.setattr(sys, "argv", ["run_multi.py", *zero])
    multi = run_multi.parse_args()
    assert (multi.temperature, multi.top_p) == (0.0, 0.0)
    monkeypatch.setattr(sys, "argv", ["run_solver.py", "--game", "g", "--variant", "memory", *zero])
    forwarded = run_solver.llm_launcher_args(run_solver.parse_args())
    assert forwarded == ["--temperature", "0.0", "--top-p", "0.0"]
    args = _launcher_args(monkeypatch, zero)
    assert (args.temperature, args.top_p) == (0.0, 0.0)


def test_command_line_overrides_yaml_and_manifest_records_settings(tmp_path, monkeypatch):
    import run_multi

    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text("games: [g1]\ntemperature: 0.6\nmax_iterations: 40\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_multi.py", "--temperature", "0.2", "--max-iterations", "8", "--image-input"],
    )
    cfg = run_multi.load_config(str(cfg_file), run_multi.parse_args())
    assert (cfg["temperature"], cfg["max_iterations"], cfg["image_input"]) == (0.2, 8, True)

    monkeypatch.setattr(run_multi, "RESULTS_ROOT", tmp_path / "results")
    runner = run_multi.MultiRunner(cfg)
    recorded = json.loads((runner.container / "manifest.json").read_text())["config"]
    assert {key: recorded[key] for key in ("temperature", "max_iterations", "image_input")} == {
        "temperature": 0.2,
        "max_iterations": 8,
        "image_input": True,
    }
    assert recorded["request_timeout"] == 180


@pytest.mark.asyncio
async def test_context_window_sets_the_summarizer_budget(creds, tmp_path):
    import arc_llm
    import solver_agent as sa

    from nooa.interactive import _summarizer_budget

    fallback = _summarizer_budget(arc_llm.build_llm())  # the model registry has no entry
    llm = arc_llm.build_llm(context_window=262144)
    agent = sa.MdArcSolverAgent(llm=llm, run_dir=tmp_path, game_id="g1", alias="g1")
    budget = agent._summarizers[0].config.max_tokens
    assert fallback < budget < 262144


@pytest.mark.asyncio
async def test_dispatcher_passes_the_turn_strategy():
    import launcher

    calls: list[dict] = []

    class Queues:
        def __init__(self):
            self.wins = [[("game_states", "s0")]]

        async def race(self):
            if not self.wins:
                raise ValueError("closed")
            return self.wins.pop()

    class Agent:
        queue_manager = Queues()

        async def handle(self, notification, **kwargs):
            calls.append(kwargs)

    marker = object()
    await launcher._headless_dispatch(Agent(), marker)
    assert calls == [{"_strategy": marker}]


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_requests", [0, 1])
async def test_max_iterations_caps_codeact_iterations_in_one_turn(tmp_path, failed_requests):
    """The cap counts model replies; a retried failed request is not an iteration."""
    import solver_agent as sa

    from nooa.unifiedllm import FakeLLMClient
    from nooa.unifiedllm.unifiedllm import LLMResponse, ToolCall

    assert sa.handle_strategy(None) is None
    for bad in (0, -1):
        with pytest.raises(ValueError, match="max_iterations"):
            sa.handle_strategy(bad)

    def cell(i: int) -> LLMResponse:
        return LLMResponse(
            raw_response=None,
            content="",
            tool_calls=[
                ToolCall(id=f"c{i}", name="execute_python", arguments=json.dumps({"code": "1"}))
            ],
            finish_reason="tool_calls",
            reasoning=None,
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    llm = FakeLLMClient(scripted_responses=[cell(i) for i in range(10)])
    replies = llm.acall
    attempts = []

    async def flaky_acall(*args, **kwargs):
        attempts.append(1)
        if len(attempts) <= failed_requests:
            raise ConnectionError("connection reset")
        return await replies(*args, **kwargs)

    llm.acall = flaky_acall
    agent = sa.MdArcSolverAgent(llm=llm, run_dir=tmp_path, game_id="g1", alias="g1")
    state = {"turn": 0, "state": "NOT_FINISHED", "available_actions": ["UP"]}
    agent._states_path.write_text(json.dumps(dict(state, grid_rows=["0" * 64] * 64)) + "\n")

    with pytest.raises(Exception, match="max_iterations=2"):
        await agent.handle({"game_states": [json.dumps(state)]}, _strategy=sa.handle_strategy(2))
    assert llm.call_count == 2  # model replies
    assert len(attempts) == 2 + failed_requests
