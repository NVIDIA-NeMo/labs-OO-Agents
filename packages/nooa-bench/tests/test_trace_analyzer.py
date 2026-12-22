# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for nooa-bench trace usage extraction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from nooa_bench.trace_analyzer import TraceAnalyzer


def _attr(key: str, value: object) -> dict:
    if isinstance(value, bool):
        otlp_value = {"boolValue": value}
    elif isinstance(value, int):
        otlp_value = {"intValue": str(value)}
    elif isinstance(value, float):
        otlp_value = {"doubleValue": value}
    else:
        otlp_value = {"stringValue": str(value)}
    return {"key": key, "value": otlp_value}


def _write_jsonl(path: Path, *records: dict) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def test_current_otlp_jsonl_extracts_usage(tmp_path: Path) -> None:
    trace_path = tmp_path / "current_otlp.jsonl"
    _write_jsonl(
        trace_path,
        {
            "resourceSpans": [
                {
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "name": "completion",
                                    "startTimeUnixNano": "1000000000",
                                    "endTimeUnixNano": "1500000000",
                                    "attributes": [
                                        _attr("llm.model_name", "model-a"),
                                        _attr("llm.token_count.prompt", 10),
                                        _attr("llm.token_count.completion", 5),
                                    ],
                                }
                            ]
                        }
                    ]
                }
            ]
        },
    )

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.total_runtime_seconds == 0.5
    assert stats.total_llm_calls == 1
    assert len(stats.models_used) == 1
    model_stats = stats.models_used[0]
    assert model_stats.model_name == "model-a"
    assert model_stats.prompt_tokens == 10
    assert model_stats.completion_tokens == 5
    assert model_stats.total_tokens == 15
    assert model_stats.call_count == 1
    assert model_stats.latencies_ms == [500.0]


def test_current_otlp_jsonl_aggregates_multiple_batches_and_models(tmp_path: Path) -> None:
    trace_path = tmp_path / "multi_batch.jsonl"
    _write_jsonl(
        trace_path,
        {
            "resourceSpans": [
                {
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "name": "acompletion",
                                    "startTimeUnixNano": "1000000000",
                                    "endTimeUnixNano": "1200000000",
                                    "attributes": [
                                        _attr("llm.model_name", "model-a"),
                                        _attr("llm.token_count.prompt", 3),
                                        _attr("llm.token_count.completion", 2),
                                    ],
                                },
                                {
                                    "name": "tool",
                                    "startTimeUnixNano": "1250000000",
                                    "endTimeUnixNano": "1300000000",
                                    "attributes": [_attr("tool.name", "shell")],
                                },
                            ]
                        }
                    ]
                }
            ]
        },
        {
            "resourceSpans": [
                {
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "name": "responses",
                                    "startTimeUnixNano": "2000000000",
                                    "endTimeUnixNano": "2400000000",
                                    "attributes": [
                                        _attr("llm.model", "model-a"),
                                        _attr("gen_ai.usage.input_tokens", 7),
                                        _attr("gen_ai.usage.output_tokens", 4),
                                    ],
                                },
                                {
                                    "name": "inference",
                                    "startTimeUnixNano": "3000000000",
                                    "endTimeUnixNano": "3100000000",
                                    "attributes": [
                                        _attr("gen_ai.response.model", "model-b"),
                                        _attr("llm.token_count.total", 9),
                                    ],
                                },
                            ]
                        }
                    ]
                }
            ]
        },
    )

    stats = TraceAnalyzer().analyze_trace(str(trace_path))
    by_model = {model.model_name: model for model in stats.models_used}

    assert stats.total_runtime_seconds == 2.1
    assert stats.total_llm_calls == 3
    assert by_model["model-a"].prompt_tokens == 10
    assert by_model["model-a"].completion_tokens == 6
    assert by_model["model-a"].total_tokens == 16
    assert by_model["model-a"].call_count == 2
    assert by_model["model-a"].latencies_ms == [200.0, 400.0]
    assert by_model["model-b"].prompt_tokens == 0
    assert by_model["model-b"].completion_tokens == 0
    assert by_model["model-b"].total_tokens == 9
    assert by_model["model-b"].call_count == 1


def test_legacy_flat_jsonl_still_extracts_usage(tmp_path: Path) -> None:
    trace_path = tmp_path / "legacy_flat.jsonl"
    _write_jsonl(
        trace_path,
        {
            "name": "completion",
            "start_time_unix_nano": 1000000000,
            "end_time_unix_nano": 1500000000,
            "attributes": {
                "llm.model": "legacy-model",
                "llm.token_count.prompt": 10,
                "llm.token_count.completion": 5,
            },
        },
    )

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.total_runtime_seconds == 0.5
    assert stats.total_llm_calls == 1
    assert stats.models_used[0].model_name == "legacy-model"
    assert stats.models_used[0].total_tokens == 15


def test_missing_trace_returns_empty_stats(tmp_path: Path) -> None:
    trace_path = tmp_path / "missing.jsonl"

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.task_id == "missing"
    assert stats.total_runtime_seconds == 0.0
    assert stats.total_llm_calls == 0
    assert stats.models_used == []


def _span(name: str, start_s: float, end_s: float, trace_id: str = "t1", **attrs: object) -> dict:
    return {
        "traceId": trace_id,
        "name": name,
        "startTimeUnixNano": str(int(start_s * 1e9)),
        "endTimeUnixNano": str(int(end_s * 1e9)),
        "attributes": [_attr(key, value) for key, value in attrs.items()],
    }


def _otlp(*spans: dict) -> dict:
    return {"resourceSpans": [{"scopeSpans": [{"spans": list(spans)}]}]}


def _llm_call(start_s: float, end_s: float, prompt: int, completion: int, **kw: object) -> dict:
    """NOOA's own ``llm_call`` span (CHAIN kind) with reported usage."""
    return _span(
        "llm_call",
        start_s,
        end_s,
        **{
            "openinference.span.kind": "CHAIN",
            "llm.model_name": "model-a",
            "gen_ai.request.model": "model-a",
            "llm.token_count.prompt": prompt,
            "llm.token_count.completion": completion,
            **kw,
        },
    )


def _acompletion(start_s: float, end_s: float, prompt: int, completion: int) -> dict:
    """LiteLLM's OpenInference LLM-kind span for the same call."""
    return _span(
        "acompletion",
        start_s,
        end_s,
        **{
            "openinference.span.kind": "LLM",
            "llm.model_name": "model-a",
            "llm.token_count.prompt": prompt,
            "llm.token_count.completion": completion,
        },
    )


def _generation(start_s: float, end_s: float) -> dict:
    """NOOA's ``generation`` span (CHAIN kind), the parent of the calls."""
    return _span("generation", start_s, end_s, **{"openinference.span.kind": "CHAIN"})


def test_litellm_call_is_counted_once(tmp_path: Path) -> None:
    trace_path = tmp_path / "litellm.jsonl"
    _write_jsonl(
        trace_path,
        _otlp(_generation(0.5, 3.0), _llm_call(1.0, 2.0, 10, 5), _acompletion(1.1, 1.9, 10, 5)),
    )

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.total_llm_calls == 1
    [model] = stats.models_used
    assert (model.prompt_tokens, model.completion_tokens, model.total_tokens) == (10, 5, 15)
    assert model.call_count == 1
    assert model.latencies_ms == [800.0]


def test_native_llm_call_is_counted_once(tmp_path: Path) -> None:
    trace_path = tmp_path / "native.jsonl"
    _write_jsonl(trace_path, _otlp(_generation(0.5, 3.0), _llm_call(1.0, 2.0, 10, 5)))

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.total_llm_calls == 1
    [model] = stats.models_used
    assert (model.prompt_tokens, model.completion_tokens, model.total_tokens) == (10, 5, 15)
    assert model.latencies_ms == [1000.0]


def test_sequential_litellm_calls_are_each_counted_once(tmp_path: Path) -> None:
    trace_path = tmp_path / "litellm_two.jsonl"
    # The provider spans arrive in a later batch than their llm_call spans.
    _write_jsonl(
        trace_path,
        _otlp(_generation(0.5, 6.0), _llm_call(1.0, 2.0, 10, 5), _llm_call(3.0, 4.0, 20, 7)),
        _otlp(_acompletion(1.1, 1.9, 10, 5), _acompletion(3.1, 3.9, 20, 7)),
    )

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.total_llm_calls == 2
    [model] = stats.models_used
    assert (model.prompt_tokens, model.completion_tokens, model.total_tokens) == (30, 12, 42)
    assert model.call_count == 2


def test_sequential_native_llm_calls_are_each_counted_once(tmp_path: Path) -> None:
    trace_path = tmp_path / "native_two.jsonl"
    _write_jsonl(
        trace_path,
        _otlp(_generation(0.5, 6.0), _llm_call(1.0, 2.0, 10, 5), _llm_call(3.0, 4.0, 20, 7)),
    )

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.total_llm_calls == 2
    [model] = stats.models_used
    assert (model.prompt_tokens, model.completion_tokens, model.total_tokens) == (30, 12, 42)
    assert model.latencies_ms == [1000.0, 1000.0]


def test_provider_span_in_another_trace_does_not_hide_llm_call(tmp_path: Path) -> None:
    trace_path = tmp_path / "two_traces.jsonl"
    other = _acompletion(1.1, 1.9, 3, 2)
    other["traceId"] = "t2"
    _write_jsonl(trace_path, _otlp(_llm_call(1.0, 2.0, 10, 5), other))

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.total_llm_calls == 2
    assert stats.models_used[0].total_tokens == 20


def _with_parent(span: dict, parent: str) -> dict:
    span["parentSpanId"] = parent
    return span


@pytest.mark.parametrize("provider_first", [False, True])
def test_concurrent_native_and_litellm_calls_are_both_counted(
    tmp_path: Path, provider_first: bool
) -> None:
    # Native call A [10, 100] and LiteLLM call B [20, 60] run at the same time
    # in one trace; B's provider span starts at 30. Only B's llm_call is a copy.
    trace_path = tmp_path / "concurrent.jsonl"
    native = _llm_call(10.0, 100.0, 100, 50)
    wrapper = _llm_call(20.0, 60.0, 10, 5)
    provider = _acompletion(30.0, 59.0, 10, 5)
    spans = [provider, native, wrapper] if provider_first else [native, wrapper, provider]
    _write_jsonl(trace_path, _otlp(*spans))

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.total_llm_calls == 2
    [model] = stats.models_used
    assert (model.prompt_tokens, model.completion_tokens) == (110, 55)


def test_a_provider_span_prefers_the_llm_call_with_its_parent(tmp_path: Path) -> None:
    # The longer call shares the provider span's parent (same generation), so
    # it is the copy, not the shorter one from another generation.
    trace_path = tmp_path / "parents.jsonl"
    _write_jsonl(
        trace_path,
        _otlp(
            _with_parent(_llm_call(10.0, 100.0, 10, 5), "gen-b"),
            _with_parent(_llm_call(20.0, 60.0, 100, 50), "gen-a"),
            _with_parent(_acompletion(30.0, 90.0, 10, 5), "gen-b"),
        ),
    )

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.total_llm_calls == 2
    [model] = stats.models_used
    assert (model.prompt_tokens, model.completion_tokens) == (110, 55)


def test_one_provider_span_hides_at_most_one_llm_call(tmp_path: Path) -> None:
    trace_path = tmp_path / "nested.jsonl"
    _write_jsonl(
        trace_path,
        _otlp(
            _llm_call(1.0, 9.0, 100, 50), _llm_call(2.0, 8.0, 10, 5), _acompletion(3.0, 7.0, 10, 5)
        ),
    )

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.total_llm_calls == 2
    assert stats.models_used[0].prompt_tokens == 110


@pytest.mark.parametrize("provider_first", [False, True])
def test_a_shorter_native_call_is_not_taken_for_a_longer_litellm_call(
    tmp_path: Path, provider_first: bool
) -> None:
    # Native call [20, 60] and LiteLLM call [10, 100] with its provider span
    # [30, 90]: the native call can't hold the provider span, so it stays.
    trace_path = tmp_path / "reversed.jsonl"
    native = _llm_call(20.0, 60.0, 100, 50)
    wrapper = _llm_call(10.0, 100.0, 20, 10)
    provider = _acompletion(30.0, 90.0, 20, 10)
    spans = [provider, native, wrapper] if provider_first else [native, wrapper, provider]
    _write_jsonl(trace_path, _otlp(*spans))

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.total_llm_calls == 2
    [model] = stats.models_used
    assert model.total_tokens == 180


@pytest.mark.parametrize("provider_first", [False, True])
def test_the_llm_call_with_the_providers_usage_is_the_copy(
    tmp_path: Path, provider_first: bool
) -> None:
    # Both calls hold the provider span and there are no parent ids: the
    # one reporting the provider's token counts is the copy.
    trace_path = tmp_path / "usage.jsonl"
    native = _llm_call(10.0, 100.0, 100, 50)
    wrapper = _llm_call(20.0, 95.0, 20, 10)
    provider = _acompletion(30.0, 90.0, 20, 10)
    spans = [provider, native, wrapper] if provider_first else [native, wrapper, provider]
    _write_jsonl(trace_path, _otlp(*spans))

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.total_llm_calls == 2
    assert stats.models_used[0].total_tokens == 180


def test_an_ambiguous_match_hides_no_llm_call(tmp_path: Path) -> None:
    # Neither parent nor usage tells which call the provider span belongs to:
    # nothing is dropped, so no call loses its tokens.
    trace_path = tmp_path / "ambiguous.jsonl"
    _write_jsonl(
        trace_path,
        _otlp(
            _llm_call(10.0, 100.0, 100, 50),
            _llm_call(20.0, 95.0, 7, 3),
            _acompletion(30.0, 90.0, 20, 10),
        ),
    )

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.total_llm_calls == 3


def test_two_llm_calls_with_the_providers_usage_stay_ambiguous(tmp_path: Path) -> None:
    # A native model-b call and a model-a wrapper both hold the provider span
    # and report its usage: which one is the copy is unknown, so both stay.
    trace_path = tmp_path / "same_usage.jsonl"
    native = _llm_call(10.0, 100.0, 20, 10, **{"llm.model_name": "model-b"})
    _write_jsonl(
        trace_path,
        _otlp(native, _llm_call(20.0, 95.0, 20, 10), _acompletion(30.0, 90.0, 20, 10)),
    )

    stats = TraceAnalyzer().analyze_trace(str(trace_path))

    assert stats.total_llm_calls == 3
    assert {m.model_name: m.call_count for m in stats.models_used} == {"model-a": 2, "model-b": 1}
