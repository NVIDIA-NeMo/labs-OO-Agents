# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LLM calls and tokens per turn and per game action in run_multi's ``summary.json``.

``llm_usage.count_llm_usage`` wraps the launcher's LLM client and rewrites
``agent_logs/llm_usage.json`` after each response; ``run_multi`` reads it with
the harness ``result.json`` (``turns``, ``total_steps``) into per-game rows and
run totals. Token fields that the provider does not report stay ``null``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import httpx
import litellm
import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLE_DIR))

import llm_usage as lu  # noqa: E402
import run_multi as rm  # noqa: E402
import solver_agent as sa  # noqa: E402

from nooa.llm_types import LLMUsage  # noqa: E402
from nooa.unifiedllm import CompletionClient, FakeLLMClient, RetryConfig  # noqa: E402
from nooa.unifiedllm.unifiedllm import (  # noqa: E402
    LLMResponse,
    ResponsesClient,
    ToolCall,
    _ClientHttp,
)


def _response(usage: dict | None, raw: bool = True, **kwargs) -> LLMResponse:
    """A scripted reply; with ``raw`` its usage comes from a provider-shaped response."""
    raw_response = litellm.ModelResponse(usage=usage) if raw and usage is not None else None
    return LLMResponse(
        raw_response=raw_response,
        content=kwargs.pop("content", "ok"),
        finish_reason=kwargs.pop("finish_reason", "stop"),
        usage=raw_response.usage if raw_response is not None else usage,
        **kwargs,
    )


FULL = {
    "prompt_tokens": 100,
    "completion_tokens": 20,
    "total_tokens": 120,
    "prompt_tokens_details": {"cached_tokens": 60},
    "completion_tokens_details": {"reasoning_tokens": 5},
}
PLAIN = {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# llm_usage.json: the per-game counter
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_counter_sums_async_calls_and_keeps_unreported_fields_null(tmp_path):
    path = tmp_path / lu.USAGE_FILE
    llm = FakeLLMClient(scripted_responses=[_response(PLAIN), _response(PLAIN)])
    lu.count_llm_usage(llm, path)

    assert _read(path) == {
        "llm_calls": 0,
        "llm_calls_without_usage": 0,
        "prompt_tokens": None,
        "cached_prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
    }
    await llm.acall([{"role": "user", "content": "a"}])
    await llm.acall([{"role": "user", "content": "b"}])

    # The provider reported no cached and no reasoning tokens: null, not 0.
    assert _read(path) == {
        "llm_calls": 2,
        "llm_calls_without_usage": 0,
        "prompt_tokens": 100,
        "cached_prompt_tokens": None,
        "completion_tokens": 20,
        "reasoning_tokens": None,
    }
    assert sorted(p.name for p in path.parent.iterdir()) == ["llm_usage.json"]


def test_counter_sums_sync_calls_and_calls_without_usage(tmp_path):
    """The memory skill uses the sync ``call``; a reply without usage is still a call."""
    path = tmp_path / "usage.json"
    llm = FakeLLMClient(
        scripted_responses=[_response(FULL), _response(None), _response(PLAIN)],
    )
    lu.count_llm_usage(llm, path)
    for _ in range(3):
        llm.call([{"role": "user", "content": "x"}])

    assert _read(path) == {
        "llm_calls": 3,
        "llm_calls_without_usage": 1,
        "prompt_tokens": 150,
        "cached_prompt_tokens": 60,
        "completion_tokens": 30,
        "reasoning_tokens": 5,
    }


def test_counter_reads_normalized_usage_without_raw_response(tmp_path):
    """Fakes carry an LLMUsage and no raw response: the fields set on it count."""
    path = tmp_path / "usage.json"
    counter = lu.LLMUsageCounter(path)
    counter.record(_response(LLMUsage(input_tokens=7, output_tokens=3), raw=False))
    counter.record(
        _response(LLMUsage(input_tokens=5, output_tokens=2, reasoning_tokens=0), raw=False)
    )

    usage = _read(path)
    assert usage["prompt_tokens"] == 12
    assert usage["completion_tokens"] == 5
    assert usage["cached_prompt_tokens"] is None
    assert usage["reasoning_tokens"] == 0  # reported as 0 by the second reply


def test_counter_is_thread_safe(tmp_path):
    counter = lu.LLMUsageCounter(tmp_path / "usage.json")
    reply = _response(PLAIN)
    threads = [
        threading.Thread(target=lambda: [counter.record(reply) for _ in range(50)])
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert _read(tmp_path / "usage.json")["llm_calls"] == 200
    assert _read(tmp_path / "usage.json")["prompt_tokens"] == 200 * 50


def test_read_llm_usage_is_none_without_file(tmp_path):
    assert lu.read_llm_usage(tmp_path) is None


def _chat_client(monkeypatch, replies: list[dict], **retry) -> tuple[CompletionClient, list]:
    """A real CompletionClient whose HTTP replies come from ``replies`` (no network)."""
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=replies[len(requests) - 1])

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(
        _ClientHttp, "_httpx_hardening", staticmethod(lambda: {"transport": transport})
    )
    retry_config = RetryConfig(max_retries=1, base_delay=0.0, rate_limit_extra_retries=0, **retry)
    client = CompletionClient(
        "openai/test-model",
        api_base="https://gateway.example/v1",
        api_key="test-key",
        retry_config=retry_config,
    )
    return client, requests


def _chat_reply(
    usage: dict | None,
    content: str = "ok",
    reasoning: str | None = None,
    finish_reason: str = "stop",
) -> dict:
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    reply = {
        "id": "r",
        "object": "chat.completion",
        "created": 1,
        "model": "test-model",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }
    if usage is not None:
        reply["usage"] = usage
    return reply


@pytest.mark.asyncio
async def test_provider_reply_without_usage_is_a_call_without_tokens(tmp_path, monkeypatch):
    """LiteLLM fills 0 tokens when the provider sends no usage: that is not a measurement."""
    llm, _ = _chat_client(monkeypatch, [_chat_reply(None)])
    path = tmp_path / "usage.json"
    lu.count_llm_usage(llm, path)

    await llm.acall([{"role": "user", "content": "hi"}])

    usage = _read(path)
    assert usage["llm_calls"] == 1
    assert usage["llm_calls_without_usage"] == 1
    assert all(usage[f] is None for f in lu.TOKEN_FIELDS)
    metrics = lu.game_metrics(turns=1, steps=4, usage=usage)
    assert metrics["completion_tokens_per_step"] is None
    assert metrics["llm_calls_per_step"] == 0.25


@pytest.mark.asyncio
async def test_provider_reply_with_usage_counts_through_the_real_client(tmp_path, monkeypatch):
    llm, _ = _chat_client(monkeypatch, [_chat_reply(FULL)])
    path = tmp_path / "usage.json"
    lu.count_llm_usage(llm, path)

    await llm.acall([{"role": "user", "content": "hi"}])

    assert _read(path) == {
        "llm_calls": 1,
        "llm_calls_without_usage": 0,
        "prompt_tokens": 100,
        "cached_prompt_tokens": 60,
        "completion_tokens": 20,
        "reasoning_tokens": 5,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        # LiteLLM writes 0 for a count the provider did not send; on the chat
        # route a 0 prompt or completion count is taken as not reported.
        (
            {"completion_tokens": 2},
            {"without": 0, "prompt": None, "completion": 2, "per_step": 0.5},
        ),
        ({"prompt_tokens": 7}, {"without": 0, "prompt": 7, "completion": None, "per_step": None}),
        (
            {"total_tokens": 10},
            {"without": 1, "prompt": None, "completion": None, "per_step": None},
        ),
        (
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            {"without": 1, "prompt": None, "completion": None, "per_step": None},
        ),
        (
            {"prompt_tokens": 6, "completion_tokens": 8, "total_tokens": 14},
            {"without": 0, "prompt": 6, "completion": 8, "per_step": 2.0},
        ),
    ],
)
async def test_chat_partial_usage(tmp_path, monkeypatch, usage, expected):
    llm, _ = _chat_client(monkeypatch, [_chat_reply(usage)])
    path = tmp_path / "usage.json"
    lu.count_llm_usage(llm, path)

    await llm.acall([{"role": "user", "content": "hi"}])

    counts = _read(path)
    assert counts["llm_calls_without_usage"] == expected["without"]
    assert counts["prompt_tokens"] == expected["prompt"]
    assert counts["completion_tokens"] == expected["completion"]
    metrics = lu.game_metrics(turns=1, steps=4, usage=counts)
    assert metrics["completion_tokens_per_step"] == expected["per_step"]


@pytest.mark.asyncio
async def test_a_real_zero_completion_on_the_chat_route_is_dropped_too(tmp_path, monkeypatch):
    """The trade-off: a filtered reply that generated nothing looks like a missing count."""
    filtered = _chat_reply(
        {"prompt_tokens": 7, "completion_tokens": 0, "total_tokens": 7},
        content="",
        finish_reason="content_filter",
    )
    llm, requests = _chat_client(monkeypatch, [filtered], retry_on_empty_content=True)
    path = tmp_path / "usage.json"
    lu.count_llm_usage(llm, path)

    await llm.acall([{"role": "user", "content": "hi"}])

    assert len(requests) == 1
    counts = _read(path)
    assert counts["prompt_tokens"] == 7
    assert counts["completion_tokens"] is None  # the real 0 is not kept
    assert lu.game_metrics(turns=1, steps=4, usage=counts)["completion_tokens_per_step"] is None


@pytest.mark.asyncio
async def test_pooled_ratio_skips_a_game_whose_completion_count_is_unknown(tmp_path, monkeypatch):
    """Two games of 4 steps: prompt count only, then 6 prompt + 8 completion -> 8 / 4 = 2.0."""
    runner = _runner(tmp_path)
    for name, usage in (
        ("a", {"prompt_tokens": 7}),
        ("b", {"prompt_tokens": 6, "completion_tokens": 8, "total_tokens": 14}),
    ):
        llm, _ = _chat_client(monkeypatch, [_chat_reply(usage)])
        rd = _run_dir(tmp_path, name, _result(steps=4, turns=1), None)
        lu.count_llm_usage(llm, rd / lu.USAGE_FILE)
        await llm.acall([{"role": "user", "content": "hi"}])
        runner.status[f"{name}_memory"] = {"status": "running", "game": name, "_run_dir": str(rd)}

    runner._sync_once()
    runner._write_summary()
    summary = _read(tmp_path / "summary.json")
    rows = {r["game_id"]: r for r in summary["results"]}

    assert rows["a"]["completion_tokens"] is None
    assert rows["a"]["completion_tokens_per_step"] is None
    assert rows["b"]["completion_tokens_per_step"] == 2.0
    assert summary["aggregate"]["total_completion_tokens"] == 8
    assert summary["aggregate"]["completion_tokens_per_step"] == 2.0
    assert summary["aggregate"]["total_prompt_tokens"] == 13


def test_explicit_zeros_of_a_normalized_usage_are_kept(tmp_path):
    counter = lu.LLMUsageCounter(tmp_path / "usage.json")
    counter.record(_response(LLMUsage(output_tokens=0), raw=False))
    usage = _read(tmp_path / "usage.json")
    assert usage["llm_calls_without_usage"] == 0
    assert usage["completion_tokens"] == 0
    assert usage["prompt_tokens"] is None


@pytest.mark.asyncio
async def test_reply_retried_inside_the_client_is_not_counted(tmp_path, monkeypatch):
    """The boundary: an empty reply that the client retries is invisible to the counter."""
    llm, requests = _chat_client(
        monkeypatch,
        [_chat_reply(PLAIN, content="", reasoning="thinking"), _chat_reply(PLAIN)],
        retry_on_empty_content=True,
    )
    path = tmp_path / "usage.json"
    lu.count_llm_usage(llm, path)

    await llm.acall([{"role": "user", "content": "hi"}])

    assert len(requests) == 2
    usage = _read(path)
    assert usage["llm_calls"] == 1
    assert usage["prompt_tokens"] == PLAIN["prompt_tokens"]


@pytest.mark.asyncio
async def test_write_failure_never_fails_the_llm_call(tmp_path, monkeypatch, capsys):
    path = tmp_path / "usage.json"
    real_replace = lu.os.replace

    def full_disk(*_args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(lu.os, "replace", full_disk)
    llm = FakeLLMClient(scripted_responses=[_response(PLAIN)] * 3)
    lu.count_llm_usage(llm, path)  # the first write fails too
    assert (await llm.acall([{"role": "user", "content": "a"}])).content == "ok"
    assert llm.call([{"role": "user", "content": "b"}]).content == "ok"
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []  # no temporary file left behind
    assert capsys.readouterr().err.count("could not write") == 1

    monkeypatch.setattr(lu.os, "replace", real_replace)
    await llm.acall([{"role": "user", "content": "c"}])
    usage = _read(path)
    assert usage["llm_calls"] == 3  # the totals kept in memory are written
    assert usage["prompt_tokens"] == 150


def _responses_client(monkeypatch, usage: dict | None) -> ResponsesClient:
    """A real ResponsesClient (the route the example uses for some models), no network."""
    reply = {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "test-model",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
    }
    if usage is not None:
        reply["usage"] = usage
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=reply))
    monkeypatch.setattr(
        _ClientHttp, "_httpx_hardening", staticmethod(lambda: {"transport": transport})
    )
    return ResponsesClient(
        "openai/test-model",
        api_base="https://gateway.example/v1",
        api_key="test-key",
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            {
                "input_tokens": 7,
                "output_tokens": 2,
                "total_tokens": 9,
                "input_tokens_details": {"cached_tokens": 3},
                "output_tokens_details": {"reasoning_tokens": 1},
            },
            {"without": 0, "prompt": 7, "cached": 3, "completion": 2, "reasoning": 1},
        ),
        (
            {"input_tokens": 7, "output_tokens": 2, "total_tokens": 9},
            {"without": 0, "prompt": 7, "cached": None, "completion": 2, "reasoning": None},
        ),
        (
            None,
            {"without": 1, "prompt": None, "cached": None, "completion": None, "reasoning": None},
        ),
        (
            {"output_tokens": 2},
            {"without": 0, "prompt": None, "cached": None, "completion": 2, "reasoning": None},
        ),
        (
            {"input_tokens": 0, "output_tokens": 2, "total_tokens": 2},
            {"without": 0, "prompt": 0, "cached": None, "completion": 2, "reasoning": None},
        ),
        # The Responses route keeps a missing count missing, so its zeros are real.
        (
            {"output_tokens": 0},
            {"without": 0, "prompt": None, "cached": None, "completion": 0, "reasoning": None},
        ),
        (
            {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            {"without": 0, "prompt": 0, "cached": None, "completion": 0, "reasoning": None},
        ),
        (
            {"output_tokens_details": {"reasoning_tokens": 3}},
            {"without": 0, "prompt": None, "cached": None, "completion": None, "reasoning": 3},
        ),
        (
            {"input_tokens_details": {"cached_tokens": 5}},
            {"without": 0, "prompt": None, "cached": 5, "completion": None, "reasoning": None},
        ),
    ],
)
async def test_responses_api_usage(tmp_path, monkeypatch, usage, expected):
    llm = _responses_client(monkeypatch, usage)
    path = tmp_path / "usage.json"
    lu.count_llm_usage(llm, path)

    await llm.acall([{"role": "user", "content": "hi"}])

    assert _read(path) == {
        "llm_calls": 1,
        "llm_calls_without_usage": expected["without"],
        "prompt_tokens": expected["prompt"],
        "cached_prompt_tokens": expected["cached"],
        "completion_tokens": expected["completion"],
        "reasoning_tokens": expected["reasoning"],
    }


def test_ratios_are_null_for_zero_turns_or_steps():
    metrics = lu.game_metrics(turns=0, steps=0, usage=_usage(3, 300, None, 30, None))
    assert metrics["llm_calls_per_turn"] is None
    assert metrics["llm_calls_per_step"] is None
    assert metrics["completion_tokens_per_step"] is None


def test_game_summary_line_for_run_solver(tmp_path):
    """run_solver prints this line after ``[run] finished``."""
    result = {"turns": 4, "total_steps": 20}
    assert lu.game_summary_line(tmp_path, result).startswith("turns=4 llm_calls=n/a ")
    (tmp_path / lu.USAGE_FILE).parent.mkdir(parents=True)
    (tmp_path / lu.USAGE_FILE).write_text(json.dumps(_usage(8, 4000, 0, 200, 0)))
    line = lu.game_summary_line(tmp_path, result)
    assert "llm_calls=8 llm_calls_without_usage=0 " in line
    assert "llm_calls/turn=2.0 " in line
    assert line.endswith("completion_tokens/step=10.0")
    (tmp_path / lu.USAGE_FILE).write_text("[1]")
    assert lu.game_summary_line(tmp_path, result).startswith("llm usage unreadable: ")


@pytest.mark.asyncio
async def test_cleanup_or_warning_failures_never_fail_the_llm_call(tmp_path, monkeypatch):
    # The parent of the usage file is a regular file: every write fails.
    (tmp_path / "agent_logs").write_text("not a directory")
    llm = FakeLLMClient(scripted_responses=[_response(PLAIN)] * 4)
    counter = lu.count_llm_usage(llm, tmp_path / lu.USAGE_FILE)
    assert (await llm.acall([{"role": "user", "content": "a"}])).content == "ok"

    # A directory sits at the temporary path, and stderr is on a full disk too.
    path = tmp_path / "ok" / "usage.json"
    counter.path = path
    path.parent.mkdir()
    (path.parent / ".usage.json.tmp").mkdir()

    class FullStderr:
        def write(self, _text):
            raise OSError(28, "No space left on device")

        def flush(self):
            pass

    monkeypatch.setattr(lu.sys, "stderr", FullStderr())
    counter._warned = False
    assert (await llm.acall([{"role": "user", "content": "b"}])).content == "ok"
    assert llm.call([{"role": "user", "content": "c"}]).content == "ok"
    assert counter.totals["llm_calls"] == 3  # kept in memory

    (path.parent / ".usage.json.tmp").rmdir()
    await llm.acall([{"role": "user", "content": "d"}])
    assert _read(path)["llm_calls"] == 4


@pytest.mark.parametrize(
    "content",
    [
        b"[1]",
        b'{"llm_calls": "12"}',
        b'{"llm_calls": -1}',
        b'{"llm_calls": true}',
        b"\xff\xfe",
        b"[" * 100_000 + b"]" * 100_000,  # deeper than the JSON decoder allows
        b'{"llm_calls": 9223372036854775808}',  # 2**63
    ],
    ids=["list", "string", "negative", "bool", "not-utf8", "nested-too-deep", "too-large"],
)
def test_read_llm_usage_rejects_a_malformed_file(tmp_path, content):
    (tmp_path / lu.USAGE_FILE).parent.mkdir(parents=True)
    (tmp_path / lu.USAGE_FILE).write_bytes(content)
    with pytest.raises(ValueError):
        lu.read_llm_usage(tmp_path)


def test_format_game_metrics_prints_unknown_values_as_na():
    line = lu.format_game_metrics(lu.game_metrics(turns=5, steps=40, usage=None))
    assert line.startswith("turns=5 llm_calls=n/a llm_calls_without_usage=n/a ")
    assert "completion_tokens/step=n/a" in line
    full = lu.game_metrics(turns=5, steps=40, usage=_usage(10, 9000, None, 2000, None))
    assert "llm_calls/turn=2.0 " in lu.format_game_metrics(full)
    assert "completion_tokens=2,000 " in lu.format_game_metrics(full)


@pytest.mark.asyncio
async def test_agent_calls_are_counted_through_the_effort_ladder(tmp_path):
    """The launcher order: count first, then the agent wraps ``acall`` for its ladder."""
    cell = "self.submit_actions(['UP'], 'one action')"
    reply = _response(
        PLAIN,
        content="",
        finish_reason="tool_calls",
        tool_calls=[
            ToolCall(id="call_1", name="execute_python", arguments=json.dumps({"code": cell}))
        ],
    )
    llm = FakeLLMClient(scripted_responses=[reply])
    lu.count_llm_usage(llm, tmp_path / lu.USAGE_FILE)
    agent = sa.MdArcSolverAgent(
        llm=llm,
        run_dir=tmp_path,
        game_id="g1",
        alias="g1",
        skill_path=None,
        effort_ladder=[(0.0, "high"), (600.0, "medium")],
    )
    state = {
        "turn": 0,
        "state": "NOT_FINISHED",
        "available_actions": ["UP", "DOWN"],
        "grid_rows": ["0" * 64] * 64,
    }
    agent._states_path.write_text(json.dumps(state) + "\n")

    await agent.handle({"game_states": [json.dumps(state)]})

    assert llm.call_count == 1
    usage = lu.read_llm_usage(tmp_path)
    assert usage["llm_calls"] == 1
    assert usage["prompt_tokens"] == 50


# --------------------------------------------------------------------------- #
# summary.json
# --------------------------------------------------------------------------- #
def _runner(container: Path) -> rm.MultiRunner:
    """A MultiRunner without its constructor (no results dir, no manifest)."""
    runner = object.__new__(rm.MultiRunner)
    runner.container = container
    runner.items = []
    runner.status = {}
    runner._lock = threading.Lock()
    return runner


def _run_dir(root: Path, name: str, result: dict | None, usage: dict | None) -> Path:
    rd = root / name
    (rd / "ipc").mkdir(parents=True)
    if result is not None:
        (rd / "result.json").write_text(json.dumps(result), encoding="utf-8")
    if usage is not None:
        (rd / lu.USAGE_FILE).parent.mkdir(parents=True)
        (rd / lu.USAGE_FILE).write_text(json.dumps(usage), encoding="utf-8")
    return rd


def _result(steps: int, turns: int | None) -> dict:
    r = {
        "levels_completed": 1,
        "total_steps": steps,
        "wall_time_seconds": 10.0,
        "termination_reason": "max_env_steps",
        "rhae_game_score": 0.5,
    }
    if turns is not None:
        r["turns"] = turns
    return r


def _usage(calls, prompt, cached, completion, reasoning) -> dict:
    return {
        "llm_calls": calls,
        "llm_calls_without_usage": 0,
        "prompt_tokens": prompt,
        "cached_prompt_tokens": cached,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
    }


def test_summary_reports_turns_calls_tokens_and_ratios(tmp_path):
    runner = _runner(tmp_path)
    runs = {
        # game a: full usage; game b: provider without cached/reasoning counts.
        "a_memory": _run_dir(
            tmp_path, "a", _result(steps=200, turns=20), _usage(40, 8000, 6000, 1000, 400)
        ),
        "b_memory": _run_dir(
            tmp_path, "b", _result(steps=100, turns=10), _usage(10, 2000, None, 500, None)
        ),
    }
    for key, rd in runs.items():
        runner.status[key] = {
            "status": "running",
            "game": key[0],
            "variant": "memory",
            "_run_dir": str(rd),
        }

    runner._sync_once()
    runner._write_summary()
    summary = _read(tmp_path / "summary.json")
    rows = {r["game_id"]: r for r in summary["results"]}

    assert rows["a"] == {
        "game_id": "a",
        "variant": "memory",
        "levels": 1,
        "steps": 200,
        "outcome": "max_env_steps",
        "wall_time": 10.0,
        "rhae_game_pct": 50.0,
        "turns": 20,
        "llm_calls": 40,
        "llm_calls_without_usage": 0,
        "prompt_tokens": 8000,
        "cached_prompt_tokens": 6000,
        "completion_tokens": 1000,
        "reasoning_tokens": 400,
        "llm_calls_per_turn": 2.0,
        "llm_calls_per_step": 0.2,
        "completion_tokens_per_step": 5.0,
    }
    assert rows["b"]["cached_prompt_tokens"] is None
    assert rows["b"]["reasoning_tokens"] is None
    assert rows["b"]["llm_calls_per_turn"] == 1.0

    agg = summary["aggregate"]
    # Existing fields keep their meaning.
    assert agg["total_games"] == 2
    assert agg["completed"] == 2
    assert agg["avg_steps_per_game"] == 150.0
    assert agg["avg_rhae_pct"] == 50.0
    # New totals and pooled ratios.
    assert agg["total_turns"] == 30
    assert agg["total_steps"] == 300
    assert agg["total_llm_calls"] == 50
    assert agg["total_prompt_tokens"] == 10000
    assert agg["total_cached_prompt_tokens"] == 6000  # game b does not report it
    assert agg["total_completion_tokens"] == 1500
    assert agg["total_reasoning_tokens"] == 400
    assert agg["avg_turns_per_game"] == 15.0
    assert agg["llm_calls_per_turn"] == round(50 / 30, 3)
    assert agg["llm_calls_per_step"] == round(50 / 300, 3)
    assert agg["completion_tokens_per_step"] == 5.0


def test_summary_without_usage_file_or_turns_gives_null(tmp_path):
    """A run from before this change: no llm_usage.json, no turns in result.json."""
    runner = _runner(tmp_path)
    rd = _run_dir(tmp_path, "old", _result(steps=50, turns=None), None)
    runner.status["old_mdfiles"] = {
        "status": "running",
        "game": "old",
        "variant": "mdfiles",
        "_run_dir": str(rd),
    }

    runner._sync_once()
    runner._write_summary()
    summary = _read(tmp_path / "summary.json")

    (row,) = summary["results"]
    for field in (
        "turns",
        "llm_calls",
        "prompt_tokens",
        "completion_tokens",
        "llm_calls_per_turn",
        "llm_calls_per_step",
        "completion_tokens_per_step",
    ):
        assert row[field] is None, field
    agg = summary["aggregate"]
    assert agg["total_steps"] == 50
    assert agg["total_turns"] is None
    assert agg["total_llm_calls"] is None
    assert agg["avg_turns_per_game"] is None
    assert agg["llm_calls_per_step"] is None


def test_summary_counts_calls_of_a_game_stopped_before_its_result(tmp_path):
    """A game the fleet stops early has no result.json, but its calls still count."""
    runner = _runner(tmp_path)
    rd = _run_dir(tmp_path, "cut", None, _usage(12, 900, 0, 300, 0))
    (rd / "ipc" / "states.jsonl").write_text(
        json.dumps({"turn": 6, "step": 30, "levels_completed": 0}) + "\n", encoding="utf-8"
    )
    runner.status["cut_memory"] = {
        "status": "running",
        "game": "cut",
        "variant": "memory",
        "_run_dir": str(rd),
    }

    runner._sync_once()
    runner._write_summary()
    summary = _read(tmp_path / "summary.json")
    (row,) = summary["results"]

    assert row["steps"] == 30
    assert row["turns"] == 6  # from the last game state the harness wrote
    assert row["llm_calls"] == 12
    assert row["llm_calls_per_turn"] == 2.0
    assert row["llm_calls_per_step"] == 0.4
    assert row["completion_tokens_per_step"] == 10.0
    assert summary["aggregate"]["total_turns"] == 6
    assert summary["aggregate"]["avg_turns_per_game"] == 6.0
    assert summary["aggregate"]["llm_calls_per_turn"] == 2.0


def test_summary_keeps_other_games_when_one_usage_file_is_malformed(tmp_path):
    runner = _runner(tmp_path)
    good = _run_dir(tmp_path, "good", _result(steps=100, turns=10), _usage(10, 2000, 0, 500, 0))
    bad = _run_dir(tmp_path, "bad", _result(steps=50, turns=5), None)
    (bad / lu.USAGE_FILE).parent.mkdir(parents=True)
    (bad / lu.USAGE_FILE).write_text("[1]", encoding="utf-8")
    for key, rd in (("good_memory", good), ("bad_memory", bad)):
        runner.status[key] = {
            "status": "running",
            "game": key.split("_")[0],
            "variant": "memory",
            "_run_dir": str(rd),
        }

    runner._sync_once()
    runner._write_summary()
    summary = _read(tmp_path / "summary.json")
    rows = {r["game_id"]: r for r in summary["results"]}

    assert rows["good"]["llm_calls"] == 10
    assert rows["bad"]["steps"] == 50
    assert rows["bad"]["turns"] == 5
    assert rows["bad"]["llm_calls"] is None
    assert "expected a JSON object" in runner.status["bad_memory"]["llm_usage_error"]
    assert summary["aggregate"]["total_steps"] == 150
    assert summary["aggregate"]["total_llm_calls"] == 10


RUN_AS_PACKAGE = """
import json, sys, threading
from pathlib import Path
import examples.arc_agi_3.run_multi as rm
container = Path(sys.argv[1])
runner = object.__new__(rm.MultiRunner)
runner.container, runner.items, runner.status = container, [], {}
runner._lock = threading.Lock()
runner._sync_once()
runner._write_summary()
print(json.loads((container / "summary.json").read_text())["aggregate"]["total_games"])
"""


def test_run_multi_works_when_imported_as_a_package_module(tmp_path):
    """``python -m examples.arc_agi_3.run_multi`` finds its sibling modules too."""
    repo_root = EXAMPLE_DIR.parents[1]
    for cmd in (
        [sys.executable, "-m", "examples.arc_agi_3.run_multi", "--help"],
        [sys.executable, "-c", RUN_AS_PACKAGE, str(tmp_path)],
    ):
        proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "0"


def test_aggregate_counts_calls_of_a_game_without_a_step_count(tmp_path):
    runner = _runner(tmp_path)
    played = _run_dir(tmp_path, "p", _result(steps=10, turns=2), _usage(4, 100, 0, 40, 0))
    unplayed = _run_dir(tmp_path, "u", None, _usage(5, 200, 0, 50, 0))
    runner.status["p_memory"] = {"status": "running", "game": "p", "_run_dir": str(played)}
    runner.status["u_memory"] = {"status": "running", "game": "u", "_run_dir": str(unplayed)}

    runner._sync_once()
    runner._write_summary()
    agg = _read(tmp_path / "summary.json")["aggregate"]

    assert agg["completed"] == 1  # existing field: games with a step count
    assert agg["total_llm_calls"] == 9
    assert agg["total_prompt_tokens"] == 300
    assert agg["llm_calls_per_step"] == 0.4  # pooled over games with both numbers


def test_malformed_usage_file_drops_earlier_totals(tmp_path):
    runner = _runner(tmp_path)
    rd = _run_dir(tmp_path, "g", _result(steps=10, turns=2), _usage(3, 90, 0, 30, 0))
    runner.status["g_memory"] = {"status": "running", "game": "g", "_run_dir": str(rd)}
    runner._sync_once()
    assert runner.status["g_memory"]["llm_usage"]["llm_calls"] == 3

    (rd / lu.USAGE_FILE).write_text("[1]", encoding="utf-8")
    runner._sync_once()

    assert runner.status["g_memory"]["llm_usage"] is None
    assert "expected a JSON object" in runner.status["g_memory"]["llm_usage_error"]


def test_aggregate_ratios_are_null_for_zero_turns_and_steps(tmp_path):
    runner = _runner(tmp_path)
    rd = _run_dir(tmp_path, "z", _result(steps=0, turns=0), _usage(3, 300, None, 30, None))
    runner.status["z_memory"] = {"status": "running", "game": "z", "_run_dir": str(rd)}
    runner._sync_once()
    runner._write_summary()
    agg = _read(tmp_path / "summary.json")["aggregate"]
    assert agg["avg_turns_per_game"] == 0.0
    assert agg["llm_calls_per_turn"] is None
    assert agg["llm_calls_per_step"] is None
    assert agg["completion_tokens_per_step"] is None


def test_summary_survives_a_huge_count_in_one_usage_file(tmp_path):
    """A count too large for a float ratio makes that game's figures null, not the run fail."""
    runner = _runner(tmp_path)
    good = _run_dir(tmp_path, "good", _result(steps=10, turns=2), _usage(4, 100, 0, 40, 0))
    huge = _run_dir(tmp_path, "huge", _result(steps=10, turns=2), None)
    (huge / lu.USAGE_FILE).parent.mkdir(parents=True)
    (huge / lu.USAGE_FILE).write_text('{"llm_calls": ' + "9" * 400 + "}", encoding="utf-8")
    runner.status["good_memory"] = {"status": "running", "game": "good", "_run_dir": str(good)}
    runner.status["huge_memory"] = {"status": "running", "game": "huge", "_run_dir": str(huge)}

    runner._sync_once()
    runner._write_summary()
    summary = _read(tmp_path / "summary.json")
    rows = {r["game_id"]: r for r in summary["results"]}

    assert rows["huge"]["llm_calls"] is None
    assert rows["huge"]["steps"] == 10
    assert summary["aggregate"]["total_llm_calls"] == 4
    assert summary["aggregate"]["llm_calls_per_step"] == 0.4


def test_usage_file_gone_during_copy_back_keeps_earlier_totals(tmp_path):
    """run_solver removes the live agent_logs link before it copies the folder back."""
    runner = _runner(tmp_path)
    rd = _run_dir(tmp_path, "g", _result(steps=10, turns=2), _usage(3, 90, 0, 30, 0))
    runner.status["g_memory"] = {"status": "running", "game": "g", "_run_dir": str(rd)}
    runner._sync_once()

    (rd / lu.USAGE_FILE).unlink()
    runner._sync_once()
    runner._write_summary()

    assert _read(tmp_path / "summary.json")["results"][0]["llm_calls"] == 3


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs POSIX named pipes")
def test_a_fifo_at_the_usage_path_does_not_block_the_fleet(tmp_path):
    """The agent can write agent_logs/; a FIFO with no writer there must not hang run_multi."""
    runner = _runner(tmp_path)
    rd = _run_dir(tmp_path, "f", _result(steps=10, turns=2), None)
    (rd / lu.USAGE_FILE).parent.mkdir(parents=True)
    os.mkfifo(rd / lu.USAGE_FILE)
    runner.status["f_memory"] = {"status": "running", "game": "f", "_run_dir": str(rd)}

    sync = threading.Thread(target=runner._sync_once, daemon=True)
    sync.start()
    sync.join(timeout=10)

    assert not sync.is_alive(), "the read of the usage file blocked"
    assert runner.status["f_memory"]["llm_usage"] is None
    assert "not a regular file" in runner.status["f_memory"]["llm_usage_error"]


def test_read_llm_usage_rejects_an_oversized_file(tmp_path):
    (tmp_path / lu.USAGE_FILE).parent.mkdir(parents=True)
    (tmp_path / lu.USAGE_FILE).write_text(
        '{"llm_calls": 1' + " " * lu.MAX_USAGE_FILE_BYTES + "}", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="larger than"):
        lu.read_llm_usage(tmp_path)


def test_a_turn_that_is_not_a_count_is_unknown(tmp_path):
    """The live state file can carry any JSON; a bad turn must not stop the summary."""
    runner = _runner(tmp_path)
    rd = _run_dir(tmp_path, "t", None, _usage(12, 900, 0, 300, 0))
    (rd / "ipc" / "states.jsonl").write_text(
        json.dumps({"turn": "six", "step": 30, "levels_completed": 0}) + "\n", encoding="utf-8"
    )
    runner.status["t_memory"] = {"status": "running", "game": "t", "_run_dir": str(rd)}

    runner._sync_once()
    runner._write_summary()
    summary = _read(tmp_path / "summary.json")
    (row,) = summary["results"]

    assert row["turns"] is None
    assert row["llm_calls_per_turn"] is None
    assert row["llm_calls_per_step"] == 0.4
    assert summary["aggregate"]["total_turns"] is None
    assert summary["aggregate"]["avg_turns_per_game"] is None


@pytest.mark.skipif(sys.platform == "win32", reason="a directory cannot be opened as a file")
def test_a_directory_at_the_usage_path_leaks_no_file_descriptor(tmp_path, monkeypatch):
    (tmp_path / lu.USAGE_FILE).mkdir(parents=True)
    opened, closed = [], []
    real_open, real_close = os.open, os.close

    def tracked_open(*args, **kwargs):
        opened.append(real_open(*args, **kwargs))
        return opened[-1]

    def tracked_close(fd):
        closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(lu.os, "open", tracked_open)
    monkeypatch.setattr(lu.os, "close", tracked_close)

    for _ in range(3):
        with pytest.raises(ValueError, match="not a regular file"):
            lu.read_llm_usage(tmp_path)

    assert len(opened) == 3
    assert closed == opened


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="needs O_NOFOLLOW")
def test_a_symlink_at_the_usage_path_is_not_followed(tmp_path):
    """The agent could point its usage path at another game's file."""
    other = _run_dir(tmp_path, "other", _result(steps=10, turns=2), _usage(7, 70, 0, 7, 0))
    rd = _run_dir(tmp_path, "s", _result(steps=10, turns=2), None)
    (rd / lu.USAGE_FILE).parent.mkdir(parents=True)
    (rd / lu.USAGE_FILE).symlink_to(other / lu.USAGE_FILE)

    with pytest.raises(ValueError, match="symbolic link"):
        lu.read_llm_usage(rd)
