# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for loading portable .nooa.jsonl journal traces directly in TraceExplorer."""

from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from nooa.trace_explorer import TraceExplorer
from nooa.trace_explorer import main as explorer_main
from nooa.trace_explorer.explorer import _load_spans, set_quiet_mode
from nooa.tracing._journal_codec import (
    JOURNAL_ENVELOPE_KEY,
    JOURNAL_FORMAT,
    JOURNAL_VERSION,
    UnsupportedJournalVersionError,
    build_blocks_envelope,
    build_call_envelope,
    build_manifest_envelope,
)


def _hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _otlp_envelope(spans: list[dict[str, Any]], session_id: str = "sess-1") -> dict[str, Any]:
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [{"key": "session.id", "value": {"stringValue": session_id}}]
                },
                "scopeSpans": [{"spans": spans}],
            }
        ]
    }


def _agent_span(
    span_id: str = "agent00000000001",
    *,
    session_id: str = "sess-1",
    agent_name: str = "DemoAgent",
    method_name: str = "solve",
    call_id: str = "call-root",
) -> dict[str, Any]:
    return {
        "traceId": "trace000000000000000000000000001",
        "spanId": span_id,
        "name": f"{agent_name}.{method_name}",
        "kind": 1,
        "startTimeUnixNano": "1000000000",
        "endTimeUnixNano": "5000000000",
        "attributes": [
            {"key": "openinference.span.kind", "value": {"stringValue": "AGENT"}},
            {"key": "agent.name", "value": {"stringValue": agent_name}},
            {"key": "agent.method", "value": {"stringValue": method_name}},
            {"key": "agent.call_id", "value": {"stringValue": call_id}},
            {"key": "session.id", "value": {"stringValue": session_id}},
        ],
        "status": {"code": 1},
        "events": [],
    }


def _generation_span(
    span_id: str = "gen0000000000001",
    parent_span_id: str = "agent00000000001",
    *,
    session_id: str = "sess-1",
    gen_id: str = "gen-001",
) -> dict[str, Any]:
    return {
        "traceId": "trace000000000000000000000000001",
        "spanId": span_id,
        "parentSpanId": parent_span_id,
        "name": "generation",
        "kind": 1,
        "startTimeUnixNano": "1100000000",
        "endTimeUnixNano": "4900000000",
        "attributes": [
            {"key": "openinference.span.kind", "value": {"stringValue": "CHAIN"}},
            {"key": "generation.id", "value": {"stringValue": gen_id}},
            {"key": "agent.name", "value": {"stringValue": "DemoAgent"}},
            {"key": "agent.method", "value": {"stringValue": "solve"}},
            {"key": "session.id", "value": {"stringValue": session_id}},
        ],
        "status": {"code": 1},
        "events": [],
    }


def _stripped_llm_span(
    span_id: str = "llm0000000000001",
    parent_span_id: str = "gen0000000000001",
    *,
    session_id: str = "sess-1",
    model: str = "gpt-4o",
    start_ns: str = "1200000000",
    end_ns: str = "2000000000",
    extra_attrs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    attrs: list[dict[str, Any]] = [
        {"key": "openinference.span.kind", "value": {"stringValue": "LLM"}},
        {"key": "llm.model_name", "value": {"stringValue": model}},
        {"key": "llm.token_count.prompt", "value": {"intValue": "42"}},
        {"key": "llm.token_count.completion", "value": {"intValue": "10"}},
        {"key": "llm.token_count.total", "value": {"intValue": "52"}},
        {"key": "session.id", "value": {"stringValue": session_id}},
    ]
    if extra_attrs:
        attrs.extend(extra_attrs)
    return {
        "traceId": "trace000000000000000000000000001",
        "spanId": span_id,
        "parentSpanId": parent_span_id,
        "name": "acompletion",
        "kind": 1,
        "startTimeUnixNano": start_ns,
        "endTimeUnixNano": end_ns,
        "attributes": attrs,
        "status": {"code": 1},
        "events": [],
    }


def _write_jsonl(path: Path, lines: list[dict[str, Any] | str]) -> Path:
    rendered = [
        item if isinstance(item, str) else json.dumps(item, separators=(",", ":")) for item in lines
    ]
    path.write_text("\n".join(rendered) + "\n", encoding="utf-8")
    return path


class TestDirectJournalFileLoading:
    @pytest.mark.asyncio
    async def test_minimal_manifest_plus_agent_span_loads(self, tmp_path: Path):
        """Exact regression for issue #205 reproduction: manifest followed by AGENT span."""
        trace_file = _write_jsonl(
            tmp_path / "minimal.nooa.jsonl",
            [
                build_manifest_envelope("minimal-sess"),
                _otlp_envelope([_agent_span(session_id="minimal-sess")], session_id="minimal-sess"),
            ],
        )

        trace = await TraceExplorer.from_file(trace_file)
        assert len(trace.sessions) == 1
        assert trace.sessions[0].full_name == "DemoAgent.solve"

    @pytest.mark.asyncio
    async def test_interleaved_spans_calls_and_blocks_reconstruct_all_fields(self, tmp_path: Path):
        """Spans before calls before blocks still reconstruct content, tool_calls, tool_call_id, and media."""
        sys_text = "You are a precise assistant."
        user_text = "Compute 6 * 7."
        tool_args = json.dumps({"code": "print(6 * 7)"})
        tool_result = "42"
        final_reply = "The answer is 42."
        img_block = json.dumps(
            {"type": "image_url", "image_url": {"url": "https://example.invalid/chart.png"}},
            sort_keys=True,
            separators=(",", ":"),
        )

        h_sys = _hash(sys_text)
        h_user = _hash(user_text)
        h_args = _hash(tool_args)
        h_tool = _hash(tool_result)
        h_reply = _hash(final_reply)
        h_img = _hash(img_block)

        sid = "interleaved-sess"
        # Intentionally place spans BEFORE calls and calls BEFORE blocks.
        trace_file = _write_jsonl(
            tmp_path / f"{sid}.nooa.jsonl",
            [
                build_manifest_envelope(sid),
                _otlp_envelope(
                    [
                        _agent_span(session_id=sid),
                        _generation_span(session_id=sid),
                        _stripped_llm_span("llm0000000000001", session_id=sid),
                    ],
                    session_id=sid,
                ),
                build_call_envelope(
                    sid,
                    {
                        "call_id": "call-1",
                        "session_id": sid,
                        "span_id": "llm0000000000001",
                        "model": "gpt-4o",
                        "input_skeleton": [
                            {"role": "system", "parts": [{"block_hash": h_sys, "key": "sys"}]},
                            {
                                "role": "user",
                                "parts": [{"block_hash": h_user}],
                                "image_hashes": [h_img],
                            },
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc_1",
                                        "type": "function",
                                        "function": {
                                            "name": "execute_python",
                                            "arguments_hash": h_args,
                                        },
                                    }
                                ],
                            },
                            {
                                "role": "tool",
                                "tool_call_id": "tc_1",
                                "parts": [{"block_hash": h_tool}],
                            },
                        ],
                        "output_messages": [
                            {
                                "role": "assistant",
                                "parts": [{"block_hash": h_reply}],
                                "tool_calls": [
                                    {
                                        "id": "tc_out",
                                        "type": "function",
                                        "function": {
                                            "name": "execute_python",
                                            "arguments_hash": h_args,
                                        },
                                    }
                                ],
                            }
                        ],
                    },
                ),
                build_blocks_envelope(
                    sid,
                    [
                        {"hash": h_sys, "content": sys_text},
                        {"hash": h_user, "content": user_text},
                        {"hash": h_args, "content": tool_args},
                        {"hash": h_tool, "content": tool_result},
                        {"hash": h_reply, "content": final_reply},
                        {"hash": h_img, "content": img_block},
                    ],
                ),
            ],
        )

        trace = await TraceExplorer.from_file(trace_file)
        assert len(trace.sessions) == 1
        llm_turns = trace.sessions[0].get_llm_turns()
        assert len(llm_turns) == 1
        turn = llm_turns[0]

        assert [m.role for m in turn.messages] == ["system", "user", "assistant", "tool"]
        assert turn.messages[0].content == sys_text
        assert turn.messages[1].content == user_text
        assert len(turn.messages[2].tool_calls) == 1
        assert turn.messages[2].tool_calls[0].function_name == "execute_python"
        assert turn.messages[2].tool_calls[0].arguments == tool_args
        assert turn.messages[2].tool_calls[0].tool_call_id == "tc_1"
        assert turn.messages[3].tool_call_id == "tc_1"
        assert turn.messages[3].content == tool_result

        assert turn.response == final_reply
        assert len(turn.tool_calls) == 1
        assert turn.tool_calls[0].function_name == "execute_python"
        assert turn.tool_calls[0].arguments == tool_args
        assert turn.tool_calls[0].tool_call_id == "tc_out"

        # Verify media attributes were preserved on the normalized raw span too.
        llm_raw = next(s for s in trace._raw_spans if s["span_id"] == "llm0000000000001")
        assert (
            llm_raw["attributes"][
                "llm.input_messages.1.message.contents.0.message_content.image.image.url"
            ]
            == "https://example.invalid/chart.png"
        )

    @pytest.mark.asyncio
    async def test_unsupported_journal_version_raises_clear_error(self, tmp_path: Path):
        trace_file = _write_jsonl(
            tmp_path / "future.nooa.jsonl",
            [
                {
                    JOURNAL_ENVELOPE_KEY: {
                        "format": JOURNAL_FORMAT,
                        "version": JOURNAL_VERSION + 1,
                        "type": "manifest",
                        "session_id": "s1",
                    }
                },
                _otlp_envelope([_agent_span(session_id="s1")], session_id="s1"),
            ],
        )

        with pytest.raises(UnsupportedJournalVersionError, match=r"future\.nooa\.jsonl:1.*version"):
            await TraceExplorer.from_file(trace_file)

    @pytest.mark.asyncio
    async def test_truncated_final_line_and_missing_diagnostics(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        sid = "crash-sess"
        h_ok = _hash("good input")
        trace_file = _write_jsonl(
            tmp_path / f"{sid}.nooa.jsonl",
            [
                build_manifest_envelope(sid),
                build_blocks_envelope(sid, [{"hash": h_ok, "content": "good input"}]),
                build_call_envelope(
                    sid,
                    {
                        "call_id": "call-partial",
                        "session_id": sid,
                        "span_id": "llm0000000000001",
                        "input_skeleton": [
                            {"role": "user", "parts": [{"block_hash": h_ok}]},
                            {"role": "user", "parts": [{"block_hash": "sha256:lost-in-crash"}]},
                        ],
                        "output_messages": [{"role": "assistant", "content": "ok"}],
                    },
                ),
                build_call_envelope(
                    sid,
                    {
                        "call_id": "call-orphan",
                        "session_id": sid,
                        "span_id": "llm9999999999999",
                        "input_skeleton": [],
                        "output_messages": [],
                    },
                ),
                {
                    JOURNAL_ENVELOPE_KEY: {
                        "format": JOURNAL_FORMAT,
                        "version": JOURNAL_VERSION,
                        "type": "bogus_type",
                    }
                },
                _otlp_envelope(
                    [
                        _agent_span(session_id=sid),
                        _generation_span(session_id=sid),
                        _stripped_llm_span("llm0000000000001", session_id=sid),
                        _stripped_llm_span(
                            "llm0000000000002",
                            session_id=sid,
                            start_ns="2100000000",
                            end_ns="2500000000",
                        ),
                    ],
                    session_id=sid,
                ),
                '{"nooaJournal":{"format":"nooa.message_journal","version":1,"type":"call",',  # truncated crash line
            ],
        )

        set_quiet_mode(False)
        trace = await TraceExplorer.from_file(trace_file)
        err = capsys.readouterr().err

        assert len(trace.sessions) == 1
        turns = trace.sessions[0].get_llm_turns()
        assert len(turns) == 2
        assert turns[0].messages[0].content == "good input"
        assert turns[0].messages[1].content == "<missing block: sha256:lost-in-crash>"
        assert turns[0].response == "ok"

        assert "Parse error at line 7" in err
        assert "Malformed journal record" in err
        assert "missing journal block" in err
        assert "no matching journal call" in err
        assert "orphan journal call" in err

    @pytest.mark.asyncio
    async def test_quiet_mode_suppresses_journal_diagnostics(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        sid = "quiet-sess"
        trace_file = _write_jsonl(
            tmp_path / f"{sid}.nooa.jsonl",
            [
                build_manifest_envelope(sid),
                _otlp_envelope(
                    [
                        _agent_span(session_id=sid),
                        _generation_span(session_id=sid),
                        _stripped_llm_span("llm0000000000001", session_id=sid),
                    ],
                    session_id=sid,
                ),
            ],
        )

        set_quiet_mode(True)
        try:
            await TraceExplorer.from_file(trace_file)
        finally:
            set_quiet_mode(False)

        assert capsys.readouterr().err == ""

    def test_cli_loads_journal_file_and_rejects_unsupported_version(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ):
        sid = "cli-sess"
        h_in = _hash("CLI_PROMPT_TEXT")
        h_out = _hash("CLI_REPLY_TEXT")
        trace_file = _write_jsonl(
            tmp_path / f"{sid}.nooa.jsonl",
            [
                build_manifest_envelope(sid),
                build_blocks_envelope(
                    sid,
                    [
                        {"hash": h_in, "content": "CLI_PROMPT_TEXT"},
                        {"hash": h_out, "content": "CLI_REPLY_TEXT"},
                    ],
                ),
                build_call_envelope(
                    sid,
                    {
                        "call_id": "cli-call",
                        "session_id": sid,
                        "span_id": "llm0000000000001",
                        "input_skeleton": [{"role": "user", "parts": [{"block_hash": h_in}]}],
                        "output_messages": [
                            {"role": "assistant", "parts": [{"block_hash": h_out}]}
                        ],
                    },
                ),
                _otlp_envelope(
                    [
                        _agent_span(session_id=sid),
                        _generation_span(session_id=sid),
                        _stripped_llm_span("llm0000000000001", session_id=sid),
                    ],
                    session_id=sid,
                ),
            ],
        )

        monkeypatch.setattr(
            sys, "argv", ["trace-explorer", str(trace_file), "--session", "agent0", "--turn", "0"]
        )
        explorer_main()
        out = capsys.readouterr().out
        assert "CLI_PROMPT_TEXT" in out
        assert "CLI_REPLY_TEXT" in out

        bad_file = _write_jsonl(
            tmp_path / "bad-version.nooa.jsonl",
            [
                {
                    JOURNAL_ENVELOPE_KEY: {
                        "format": JOURNAL_FORMAT,
                        "version": 99,
                        "type": "manifest",
                    }
                }
            ],
        )
        monkeypatch.setattr(sys, "argv", ["trace-explorer", str(bad_file)])
        with pytest.raises(SystemExit) as exc_info:
            explorer_main()
        assert exc_info.value.code == 1
        assert "Unsupported journal version 99" in capsys.readouterr().err

    @pytest.mark.asyncio
    async def test_partial_utf8_trailing_line_preserves_earlier_spans(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        trace_file = tmp_path / "truncated-utf8.nooa.jsonl"
        valid = (
            json.dumps(build_manifest_envelope("utf8-sess"), separators=(",", ":"))
            + "\n"
            + json.dumps(
                _otlp_envelope([_agent_span(session_id="utf8-sess")], session_id="utf8-sess"),
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        # Append an incomplete 4-byte UTF-8 sequence (e.g. truncated emoji)
        trace_file.write_bytes(valid + b'{"nooaJournal":{"text":"\xf0\x9f')

        set_quiet_mode(False)
        trace = await TraceExplorer.from_file(trace_file)
        err = capsys.readouterr().err
        assert len(trace.sessions) == 1
        assert "UTF-8 decode error at line 3" in err

    @pytest.mark.asyncio
    async def test_legacy_flat_span_and_eval_file_guard_remain_compatible(self, tmp_path: Path):
        # Legacy flat OTLP span (no resourceSpans wrapper)
        flat_file = _write_jsonl(tmp_path / "flat.jsonl", [_agent_span(session_id="flat-sess")])
        trace = await TraceExplorer.from_file(flat_file)
        assert len(trace.sessions) == 1
        assert trace.sessions[0].full_name == "DemoAgent.solve"

        # Renamed eval-results file still rejected by structural guard
        eval_file = _write_jsonl(
            tmp_path / "renamed_eval.jsonl",
            [{"_type": "metadata", "experiment": "exp-1"}],
        )
        with pytest.raises(ValueError, match="does not appear to be a valid trace file"):
            await TraceExplorer.from_file(eval_file)


class TestJournalParity:
    @pytest.mark.asyncio
    async def test_jsonl_exporter_and_journal_file_exporter_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """A normal JSONL trace and a reconstructed .nooa.jsonl trace yield equivalent
        normalized spans and equivalent TraceExplorer sessions/turns."""
        pytest.importorskip("openinference.instrumentation.litellm")
        import litellm
        from opentelemetry import trace as otel_trace

        from nooa.tracing import (
            enable_tracing,
            exporters,
            flush_traces,
            set_session,
            shutdown_traces,
        )
        from nooa.tracing._context_sideband import JournalPayload, set_journal_payload
        from nooa.tracing._litellm_journal import FileMessageJournalCallback

        jsonl_dir = tmp_path / "jsonl"
        journal_dir = tmp_path / "journal"
        session_id = "parity-session"

        with contextlib.ExitStack() as cleanup:
            enable_tracing(
                exporters=[
                    exporters.jsonl(jsonl_dir),
                    exporters.journal_file(journal_dir),
                ]
            )
            cleanup.callback(shutdown_traces)
            set_session(session_id)

            callback = next(
                cb for cb in litellm.callbacks if type(cb) is FileMessageJournalCallback
            )
            tracer = otel_trace.get_tracer(__name__)

            sys_msg = "You are a helpful coding agent."
            user_msg = "Calculate 21 * 2."
            assistant_args = json.dumps({"code": "result = 21 * 2\nprint(result)"})
            tool_out = "42"
            final_reply = "42"

            h_sys = _hash(sys_msg)
            h_user = _hash(user_msg)
            h_args = _hash(assistant_args)
            h_tool = _hash(tool_out)

            with tracer.start_as_current_span("ParityAgent.run") as agent_span:
                agent_span.set_attribute("openinference.span.kind", "AGENT")
                agent_span.set_attribute("agent.name", "ParityAgent")
                agent_span.set_attribute("agent.method", "run")
                agent_span.set_attribute("agent.call_id", "call-parity-1")

                with tracer.start_as_current_span("generation") as gen_span:
                    gen_span.set_attribute("openinference.span.kind", "CHAIN")
                    gen_span.set_attribute("generation.id", "gen-parity-1")
                    gen_span.set_attribute("agent.name", "ParityAgent")
                    gen_span.set_attribute("agent.method", "run")

                    # Turn 1: system + user -> assistant tool_call
                    with tracer.start_as_current_span("acompletion") as llm1:
                        llm1.set_attribute("openinference.span.kind", "LLM")
                        llm1.set_attribute("llm.model_name", "gpt-3.5-turbo")
                        llm1_id = format(llm1.get_span_context().span_id, "016x")
                        monkeypatch.setattr(
                            FileMessageJournalCallback,
                            "_current_span_id",
                            staticmethod(lambda: llm1_id),
                        )

                        turn1_skeleton = [
                            {"role": "system", "parts": [{"block_hash": h_sys, "key": "sys"}]},
                            {"role": "user", "parts": [{"block_hash": h_user}]},
                        ]
                        set_journal_payload(
                            JournalPayload(
                                skeleton=turn1_skeleton,
                                blocks={h_sys: sys_msg, h_user: user_msg},
                            )
                        )
                        kw1 = {"litellm_call_id": "parity-call-1", "model": "gpt-3.5-turbo"}
                        msgs1 = [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": user_msg},
                        ]
                        callback.log_pre_api_call("gpt-3.5-turbo", msgs1, kw1)

                        # Stamp OpenInference attributes on span (what instrumentor emits
                        # for exporters.jsonl, and what JournalFileExporter strips).
                        llm1.set_attribute("llm.input_messages.0.message.role", "system")
                        llm1.set_attribute("llm.input_messages.0.message.content", sys_msg)
                        llm1.set_attribute("llm.input_messages.1.message.role", "user")
                        llm1.set_attribute("llm.input_messages.1.message.content", user_msg)
                        llm1.set_attribute("llm.output_messages.0.message.role", "assistant")
                        llm1.set_attribute(
                            "llm.output_messages.0.message.tool_calls.0.tool_call.id", "tc_1"
                        )
                        llm1.set_attribute(
                            "llm.output_messages.0.message.tool_calls.0.tool_call.function.name",
                            "execute_python",
                        )
                        llm1.set_attribute(
                            "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments",
                            assistant_args,
                        )
                        llm1.set_attribute("llm.reasoning_content", "Multiply 21 by 2 in Python.")

                        from types import SimpleNamespace

                        resp1 = SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message={
                                        "role": "assistant",
                                        "content": None,
                                        "tool_calls": [
                                            {
                                                "id": "tc_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "execute_python",
                                                    "arguments": assistant_args,
                                                },
                                            }
                                        ],
                                    }
                                )
                            ],
                            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=8),
                        )
                        now = datetime.now(UTC)
                        callback.log_success_event(kw1, resp1, now, now)

                    # Turn 2: includes prior assistant tool_call + tool result -> final text
                    with tracer.start_as_current_span("acompletion") as llm2:
                        llm2.set_attribute("openinference.span.kind", "LLM")
                        llm2.set_attribute("llm.model_name", "gpt-3.5-turbo")
                        llm2_id = format(llm2.get_span_context().span_id, "016x")
                        monkeypatch.setattr(
                            FileMessageJournalCallback,
                            "_current_span_id",
                            staticmethod(lambda: llm2_id),
                        )

                        turn2_skeleton = [
                            {"role": "system", "parts": [{"block_hash": h_sys, "key": "sys"}]},
                            {"role": "user", "parts": [{"block_hash": h_user}]},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc_1",
                                        "type": "function",
                                        "function": {
                                            "name": "execute_python",
                                            "arguments_hash": h_args,
                                        },
                                    }
                                ],
                            },
                            {
                                "role": "tool",
                                "tool_call_id": "tc_1",
                                "parts": [{"block_hash": h_tool}],
                            },
                        ]
                        set_journal_payload(
                            JournalPayload(
                                skeleton=turn2_skeleton,
                                blocks={
                                    h_sys: sys_msg,
                                    h_user: user_msg,
                                    h_args: assistant_args,
                                    h_tool: tool_out,
                                },
                            )
                        )
                        kw2 = {"litellm_call_id": "parity-call-2", "model": "gpt-3.5-turbo"}
                        callback.log_pre_api_call("gpt-3.5-turbo", [], kw2)

                        llm2.set_attribute("llm.input_messages.0.message.role", "system")
                        llm2.set_attribute("llm.input_messages.0.message.content", sys_msg)
                        llm2.set_attribute("llm.input_messages.1.message.role", "user")
                        llm2.set_attribute("llm.input_messages.1.message.content", user_msg)
                        llm2.set_attribute("llm.input_messages.2.message.role", "assistant")
                        llm2.set_attribute(
                            "llm.input_messages.2.message.tool_calls.0.tool_call.id", "tc_1"
                        )
                        llm2.set_attribute(
                            "llm.input_messages.2.message.tool_calls.0.tool_call.function.name",
                            "execute_python",
                        )
                        llm2.set_attribute(
                            "llm.input_messages.2.message.tool_calls.0.tool_call.function.arguments",
                            assistant_args,
                        )
                        llm2.set_attribute("llm.input_messages.3.message.role", "tool")
                        llm2.set_attribute("llm.input_messages.3.message.tool_call_id", "tc_1")
                        llm2.set_attribute("llm.input_messages.3.message.content", tool_out)
                        llm2.set_attribute("llm.output_messages.0.message.role", "assistant")
                        llm2.set_attribute("llm.output_messages.0.message.content", final_reply)

                        resp2 = await litellm.acompletion(
                            model="gpt-3.5-turbo",
                            messages=[{"role": "user", "content": user_msg}],
                            mock_response=final_reply,
                        )
                        now2 = datetime.now(UTC)
                        callback.log_success_event(kw2, resp2, now2, now2)

            flush_traces()

        jsonl_file = jsonl_dir / f"{session_id}.jsonl"
        journal_file = journal_dir / f"{session_id}.nooa.jsonl"
        assert jsonl_file.exists()
        assert journal_file.exists()

        # 1. Normalized span parity (for our two explicit LLM spans)
        normal_spans = {s["span_id"]: s for s in _load_spans(jsonl_file)}
        journal_spans = {s["span_id"]: s for s in _load_spans(journal_file)}
        for sid_hex in (llm1_id, llm2_id):
            normal_msg_attrs = {
                k: v
                for k, v in normal_spans[sid_hex]["attributes"].items()
                if k.startswith(
                    ("llm.input_messages.", "llm.output_messages.", "llm.reasoning_content")
                )
            }
            journal_msg_attrs = {
                k: v
                for k, v in journal_spans[sid_hex]["attributes"].items()
                if k.startswith(
                    ("llm.input_messages.", "llm.output_messages.", "llm.reasoning_content")
                )
            }
            assert journal_msg_attrs == normal_msg_attrs

        # 2. TraceExplorer session & turn parity (direct .jsonl vs direct .nooa.jsonl)
        normal_trace = await TraceExplorer.from_file(jsonl_file)
        journal_trace = await TraceExplorer.from_file(journal_file)

        assert len(normal_trace.sessions) == len(journal_trace.sessions) == 1
        normal_turns = [
            t for t in normal_trace.sessions[0].get_llm_turns() if t.span_id in (llm1_id, llm2_id)
        ]
        journal_turns = [
            t for t in journal_trace.sessions[0].get_llm_turns() if t.span_id in (llm1_id, llm2_id)
        ]
        assert journal_turns == normal_turns

        # 3. Direct .nooa.jsonl loading matches viewer-imported .nooa.jsonl
        from click.testing import CliRunner
        from nooa_cli.commands.import_traces import command as import_cmd

        from eval_pipeline.headless_backend import HeadlessOtlpBackend

        backend = HeadlessOtlpBackend()
        endpoint = backend.start()
        try:
            res = CliRunner().invoke(import_cmd, [str(journal_file), "--endpoint", endpoint])
            assert res.exit_code == 0, res.output
            urllib.request.urlopen(
                urllib.request.Request(f"{endpoint}/v1/sync", method="POST"), timeout=10
            )
            viewer_trace = await TraceExplorer.from_viewer(endpoint, session_id)
        finally:
            backend.stop()

        viewer_turns = [
            t for t in viewer_trace.sessions[0].get_llm_turns() if t.span_id in (llm1_id, llm2_id)
        ]
        assert journal_turns == viewer_turns
