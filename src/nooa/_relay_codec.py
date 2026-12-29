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
from nooa.llm_types import CacheBoundary, LLMResponse, LLMUsage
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
        preview, _ = inspection_snapshot(value)
        return {**reference, "preview": preview}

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


def encode_message(message):
    if isinstance(message, LLMResponse):
        return {
            "role": "assistant",
            "parts": message.model_dump(mode="json", include={"parts"})["parts"],
            "replay_scope": message.replay_scope,
            "finish_reason": message.finish_reason,
            "provider_finish_reason": message.provider_finish_reason,
        }
    if isinstance(message, CacheBoundary):
        return {"kind": "nooa.cache_boundary", "value": message.model_dump(mode="json")}
    return message


def decode_message(message):
    if message.get("role") == "assistant" and "parts" in message:
        return LLMResponse.model_validate(message)
    if message.get("kind") == "nooa.cache_boundary":
        return CacheBoundary.model_validate(message["value"])
    return message


def encode_response(response, values):
    data = response.model_dump(
        mode="json",
        include={
            "parts",
            "replay_scope",
            "usage",
            "finish_reason",
            "provider_finish_reason",
            "model_name",
            "generation_id",
            "dynamic_context",
        },
    )
    data["parsed"] = values.encode(response.parsed)
    data["raw_response"] = values.encode(response.raw_response)
    return data


def decode_response(data, values):
    response = _response(data)
    response.parsed = values.decode(data.get("parsed", LocalValues.json(None)))
    response.raw_response = values.decode(data.get("raw_response", LocalValues.json(None)))
    return response


def _response(data):
    # The wire usage is already normalized; don't normalize zero-valued fields
    # a second time through LLMResponse's provider-input adapter.
    data = dict(data)
    if data.get("usage") is not None:
        data["usage"] = LLMUsage.model_validate(data["usage"])
    return LLMResponse.model_validate(data)


class NooaCodec:
    """Standard response annotation derived from canonical parts for Relay/ATIF.

    Request edits use the canonical parts directly. No duplicate public content
    is stored. The response's public view is derived only for observability.
    """

    def decode_response(self, data):
        response = _response(data)
        usage = response.usage
        completion = {
            "model": response.model_name,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": response.finish_reason,
                    "message": response.public_message(),
                }
            ],
        }
        if usage is not None:
            completion["usage"] = {
                "prompt_tokens": usage.input_tokens,
                "completion_tokens": usage.output_tokens,
                "total_tokens": usage.total_tokens,
                "prompt_tokens_details": {"cached_tokens": usage.cached_input_tokens},
                "completion_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
                "cache_creation_input_tokens": usage.cache_write_input_tokens,
            }
            if usage.cost_usd:
                completion["usage"]["cost_usd"] = usage.cost_usd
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
