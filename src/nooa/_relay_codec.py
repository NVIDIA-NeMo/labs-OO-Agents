# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lossless Relay conversation data and operation-local Python values."""

from __future__ import annotations

from math import isfinite
from typing import Any
from uuid import uuid4

from nooa._relay_telemetry import _bridge_json, inspection_snapshot
from nooa.config import TruncationConfig, effective
from nooa.events import _NO_RETURN, ExecutionResult
from nooa.llm.types import (
    CacheBoundary,
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    Reasoning,
    Tool,
    ToolCall,
    ToolResult,
)
from nooa.llm.types import Text as OutputText
from nooa.snapshot import Limits, Text, capture, render_output, render_python, render_trace
from nooa.strategies.codeact import _ReturnResultSignal


class LocalValues:
    """Keep whole Python values alive during one intercepted operation.

    A reference is a transport mechanism, not durable serialization. Middleware
    can retain a reference or replace it with JSON. Preview edits have no effect.
    """

    def __init__(self):
        self._objects: dict[str, Any] = {}
        self._closed = False

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Relay value table has closed")
        return self

    def __exit__(self, *exc):
        self._closed = True
        self._objects.clear()

    @staticmethod
    def json(value):
        """Explicit JSON replacement; data inside is never treated as a reference."""
        return {"kind": "json", "value": value}

    def encode(self, value):
        if self._closed:
            raise RuntimeError("Relay value table has closed")
        scalar = value is None or type(value) in (str, bool, int, float)
        if (
            type(value) is int and not -(2**63) <= value < 2**64
        ):  # snapshot: allow Relay's native integer domain; otherwise use a reference
            scalar = False
        if type(value) is float and not isfinite(value):
            scalar = False
        if type(value) is str:
            try:
                value.encode("utf-8")
            except UnicodeEncodeError:
                scalar = False
        if scalar:
            return self.json(value)
        reference = self.reference(value)
        preview, metadata = inspection_snapshot(value)
        if metadata.get("nooa.output.preview.incomplete"):
            metadata["nooa.output.preview.paths"] = [""]
        return {**reference, "preview": preview, "preview_metadata": metadata}

    def reference(self, value):
        """Retain local adapter state without inspecting or exporting its contents."""
        if self._closed:
            raise RuntimeError("Relay value table has closed")
        token = uuid4().hex
        self._objects[token] = value
        return {"kind": "python_ref", "id": token}

    def decode(self, value):
        if value["kind"] == "python_ref":
            return self._objects[value["id"]]
        if value["kind"] == "json":
            return value["value"]
        raise ValueError(f"Unknown Relay value kind: {value['kind']!r}")


def _encode_content(part, values):
    if isinstance(part, str):
        return part
    if isinstance(part, ToolResult):
        return {
            "kind": "tool_result",
            "tool_call_id": part.tool_call_id,
            "content": part.content
            if isinstance(part.content, str)
            else [_encode_content(piece, values) for piece in part.content],
        }
    return values.reference(part)


def _decode_content(part, values) -> Any:
    if isinstance(part, str):
        return part
    if part.get("kind") == "python_ref":
        return values.decode(part)
    content = part["content"]
    return ToolResult(
        tool_call_id=part["tool_call_id"],
        content=content
        if isinstance(content, str)
        else tuple(_decode_content(piece, values) for piece in content),
    )


def encode_turn(turn, values):
    if isinstance(turn, Input):
        return {"kind": "input", "parts": [_encode_content(part, values) for part in turn.parts]}
    if isinstance(turn, Output):
        return {
            "kind": "output",
            "replay_scope": turn.replay_scope,
            "parts": [
                part.model_dump(mode="json")
                if isinstance(part, (OutputText, Reasoning, ToolCall))
                else values.reference(part)
                for part in turn.parts
            ],
        }
    return turn.model_dump(mode="json")


def decode_turn(data, values):
    kind = data["kind"]
    if kind == "input":
        return Input(parts=tuple(_decode_content(part, values) for part in data["parts"]))
    if kind == "output":
        return Output(
            parts=tuple(
                values.decode(part) if part.get("kind") == "python_ref" else part
                for part in data["parts"]
            ),
            replay_scope=data.get("replay_scope"),
        )
    if kind == "instructions":
        return Instructions.model_validate(data)
    if kind == "cache_boundary":
        return CacheBoundary.model_validate(data)
    raise ValueError(f"Unknown turn kind: {kind!r}")


def encode_request(request, values):
    return {
        "turns": [encode_turn(turn, values) for turn in request.turns],
        "tools": [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters_model": values.reference(tool.parameters_model),
                "schema": tool.parameters_model.model_json_schema(),
            }
            for tool in request.tools
        ],
        "output_type": None
        if request.output_type is None
        else {
            "reference": values.reference(request.output_type),
            "schema": request.output_type.model_json_schema(),
        },
        "tool_use": request.tool_use,
        "cache_key": request.cache_key,
    }


def decode_request(data, values):
    output_type = data.get("output_type")
    return LLMRequest(
        turns=tuple(decode_turn(turn, values) for turn in data["turns"]),
        tools=tuple(
            Tool(
                name=tool["name"],
                description=tool["description"],
                parameters_model=values.decode(tool["parameters_model"]),
            )
            for tool in data.get("tools", [])
        ),
        output_type=None if output_type is None else values.decode(output_type["reference"]),
        tool_use=data.get("tool_use", "may"),
        cache_key=data.get("cache_key"),
    )


def encode_response(response, values):
    return {
        "output": encode_turn(response.output, values),
        "usage": None if response.usage is None else response.usage.model_dump(mode="json"),
        "model_name": response.model_name,
        "parsed": values.reference(response.parsed),
        "raw_response": values.reference(response.raw_response),
    }


def decode_response(data, values):
    return LLMResponse(
        output=Output.model_validate(decode_turn(data["output"], values)),
        usage=None if data.get("usage") is None else LLMUsage.model_validate(data["usage"]),
        model_name=data["model_name"],
        parsed=values.decode(data.get("parsed", LocalValues.json(None))),
        raw_response=values.decode(data.get("raw_response", LocalValues.json(None))),
    )


class NooaCodec:
    """Derive native Relay observations from the typed response's public parts."""

    def decode_response(self, response):
        data = response
        parts = data["output"]["parts"]
        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(part["text"] for part in parts if part.get("kind") == "text"),
        }
        reasoning = "".join(part["text"] for part in parts if part.get("kind") == "reasoning")
        if reasoning:
            message["reasoning_content"] = reasoning
        calls = [
            {
                "id": part["id"],
                "type": "function",
                "function": {"name": part["name"], "arguments": part["arguments"]},
            }
            for part in parts
            if part.get("kind") == "tool_call"
        ]
        if calls:
            message["tool_calls"] = calls
        completion = {
            "model": data["model_name"],
            "choices": [
                {"index": 0, "finish_reason": "tool_calls" if calls else "stop", "message": message}
            ],
        }
        usage = data.get("usage")
        if usage is not None:
            counts = {
                "prompt_tokens": usage.get("input_tokens"),
                "completion_tokens": usage.get("output_tokens"),
                "cache_creation_input_tokens": usage.get("cache_write_input_tokens"),
            }
            if usage.get("input_tokens") is not None and usage.get("output_tokens") is not None:
                counts["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
            if usage.get("cached_input_tokens") is not None:
                counts["prompt_tokens_details"] = {"cached_tokens": usage["cached_input_tokens"]}
            if usage.get("reasoning_tokens") is not None:
                counts["completion_tokens_details"] = {
                    "reasoning_tokens": usage["reasoning_tokens"]
                }
            if usage.get("cost_usd") is not None:
                counts["cost_usd"] = usage["cost_usd"]
            completion["usage"] = {key: value for key, value in counts.items() if value is not None}
        import nemo_relay as relay  # type: ignore[import]

        return relay.codecs.OpenAIChatCodec().decode_response(completion)


def encode_execution(result, values):
    data = {
        key: getattr(result, key)
        for key in (
            "stdout",
            "stderr",
            "explicit_return",
            "images",
            "wrapper_line_offset",
            "cancelled",
        )
    }
    data["has_return"] = result.has_return
    for field in ("stdout", "stderr"):
        data[field] = values.encode(getattr(result, field))
    data["returned_value"] = values.encode(result.returned_value) if result.has_return else None
    data["error"] = values.encode(result.error)
    if isinstance(result.signal, _ReturnResultSignal):
        data["signal"] = {"kind": "return_result", "result": values.encode(result.signal.result)}
    else:
        data["signal"] = values.encode(result.signal)
    data["defined_methods"] = (
        values.encode(result.defined_methods) if result.defined_methods else LocalValues.json({})
    )
    return data


def decode_execution(data, values):
    data = dict(data)
    for field in ("stdout", "stderr"):
        data[field] = values.decode(data[field])
    data["returned_value"] = (
        values.decode(data["returned_value"]) if data.pop("has_return") else _NO_RETURN
    )
    data["error"] = values.decode(data["error"])
    signal = data["signal"]
    data["signal"] = (
        _ReturnResultSignal(values.decode(signal["result"]))
        if isinstance(signal, dict) and signal.get("kind") == "return_result"
        else values.decode(signal)
    )
    data["defined_methods"] = values.decode(data.get("defined_methods", LocalValues.json({})))
    return ExecutionResult.model_validate(data)


def tool_payload(result, values):
    """Relay's native readable-result envelope, separate from executable data."""
    visible = result.stdout
    if result.error is not None:
        visible = result.error
    elif result.signal is not None:
        visible = getattr(result.signal, "result", result.signal)
    elif result.has_return:
        visible = result.returned_value
    limits = Limits(max_chars=effective(TruncationConfig).relay_tool_preview_chars)
    snapshot = capture(visible, limits)
    _, attributes = render_trace(snapshot, direction="output", max_chars=limits.max_chars)
    # A later sanitizer may replace the value without seeing the annotation.
    # Paths must not retain private mapping keys from the original value.
    if attributes.get("nooa.output.preview.incomplete"):
        attributes["nooa.output.preview.paths"] = [""]
    return {
        **_bridge_json(attributes),
        "schema": "nemo.relay.tool_result@1",
        "content": _bridge_json(
            render_output(snapshot) if isinstance(snapshot, Text) else render_python(snapshot)
        ),
        "result": encode_execution(result, values),
        "is_error": not result.success,
    }
