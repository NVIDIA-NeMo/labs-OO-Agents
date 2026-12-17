"""Experimental Relay adapter. Not imported by NOOA's production integration."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from math import isfinite
from typing import Any
from uuid import uuid4

import nemo_relay as relay

from nooa._relay_telemetry import inspection_snapshot
from nooa.events import _NO_RETURN, ExecutionResult
from nooa.llm_types import CacheBoundary, LLMResponse
from nooa.nemo_relay_middleware import nemo_relay_agent_call_middleware
from nooa.snapshot import capture, render_python
from nooa.strategies.codeact import _ReturnResultSignal

from .callbacks import execute_with_cleanup


class Values:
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
        token = uuid4().hex
        self._objects[token] = value
        preview, _ = inspection_snapshot(value)
        return {"kind": "python_ref", "id": token, "preview": preview}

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
        }
    if isinstance(message, CacheBoundary):
        return message.model_dump(mode="json")
    return message


def decode_message(message):
    if message.get("role") == "assistant" and "parts" in message:
        return LLMResponse.model_validate(message)
    if message.get("nooa_cache_boundary") is True:
        return CacheBoundary.model_validate(message)
    return message


def encode_response(response, values):
    data = response.model_dump(
        mode="json",
        include={
            "parts",
            "replay_scope",
            "usage",
            "finish_reason",
            "model_name",
            "generation_id",
            "dynamic_context",
        },
    )
    data["parsed"] = values.encode(response.parsed)
    data["raw_response"] = values.encode(response.raw_response)
    return data


def decode_response(data, values):
    response = LLMResponse.model_validate(data)
    response.parsed = values.decode(data.get("parsed", Values.json(None)))
    response.raw_response = values.decode(data.get("raw_response", Values.json(None)))
    return response


class NooaCodec:
    """Standard response annotation derived from canonical parts for Relay/ATIF.

    Request edits use the canonical parts directly. No duplicate public content
    is stored. The response's public view is derived only for observability.
    """

    def decode_response(self, data):
        response = LLMResponse.model_validate(data)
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
        return relay.codecs.OpenAIChatCodec().decode_response(completion)


async def llm_middleware(ctx, nxt):
    with Values() as values:
        return await _llm_operation(ctx, nxt, values)


async def _llm_operation(ctx, nxt, values):
    # Credentials and the executable output contract stay local. Other live
    # parameters have references; serializable parameters travel in full.
    local = {
        key: value
        for key, value in ctx.params.items()
        if key in {"api_key", "api_base", "base_url", "output_model", "tools"}
    }
    params = {key: values.encode(value) for key, value in ctx.params.items() if key not in local}
    tools = [
        {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.get_parameter_schema(),
        }
        for tool in (local.get("tools") or [])
    ]
    request = relay.LLMRequest(
        {},
        {
            "model": ctx.client.model if ctx.client else "prototype",
            "messages": [encode_message(message) for message in ctx.messages],
            "params": params,
            "tool_schemas": tools,
            "output_schema": local["output_model"].model_json_schema()
            if local.get("output_model")
            else None,
        },
    )

    async def execute(request):
        ctx.messages = [decode_message(message) for message in request.content["messages"]]
        ctx.params = {
            **local,
            **{key: values.decode(value) for key, value in request.content["params"].items()},
        }
        completed = await nxt(ctx)
        return encode_response(completed.response, values)

    codec = NooaCodec()
    result = await execute_with_cleanup(
        lambda callback: relay.llm.execute(
            "nooa", request, callback, codec=relay.codecs.OpenAIChatCodec(), response_codec=codec
        ),
        execute,
    )
    ctx.response = decode_response(result, values)
    return ctx


def encode_execution(result, values):
    data = {
        key: getattr(result, key)
        for key in (
            "stdout",
            "stderr",
            "truncation_reasons",
            "explicit_return",
            "images",
            "wrapper_line_offset",
            "cancelled",
        )
    }
    data["has_return"] = result.has_return
    data["returned_value"] = values.encode(result.returned_value) if result.has_return else None
    data["error"] = values.encode(result.error)
    if isinstance(result.signal, _ReturnResultSignal):
        data["signal"] = {"kind": "return_result", "result": values.encode(result.signal.result)}
    else:
        data["signal"] = values.encode(result.signal)
    data["defined_methods"] = (
        values.encode(result.defined_methods) if result.defined_methods else Values.json({})
    )
    return data


def decode_execution(data, values):
    data = dict(data)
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
    data["defined_methods"] = values.decode(data.get("defined_methods", Values.json({})))
    return ExecutionResult.model_validate(data)


def tool_payload(result, values):
    """Relay's native readable-result envelope, separate from executable data."""
    visible = result.stdout
    if result.signal is not None:
        visible = getattr(result.signal, "result", result.signal)
    elif result.has_return:
        visible = result.returned_value
    return {
        "schema": "nemo.relay.tool_result@1",
        "content": render_python(capture(visible)),
        "result": encode_execution(result, values),
        "is_error": not result.success,
    }


async def tool_middleware(ctx, nxt):
    with Values() as values:
        return await _tool_operation(ctx, nxt, values)


async def _tool_operation(ctx, nxt, values):

    async def execute(request):
        ctx.code = request["code"]
        ctx.params = {key: values.decode(value) for key, value in request["params"].items()}
        completed = await nxt(ctx)
        return relay.ToolExecutionResult(tool_payload(completed.result, values))

    result = await execute_with_cleanup(
        lambda callback: relay.tools.execute(
            "execute_python",
            {
                "code": ctx.code,
                "params": {key: values.encode(value) for key, value in ctx.params.items()},
            },
            callback,
            tool_call_id=ctx.params.get("tool_call_id") or None,
        ),
        execute,
    )
    ctx.result = decode_execution(result.result["result"], values)
    return ctx


@contextmanager
def installed(agent):
    """Reuse production method scopes; replace only the two data adapters."""
    with ExitStack() as cleanup:
        for kind, fn in (
            ("agent_call", nemo_relay_agent_call_middleware),
            ("llm_call", llm_middleware),
            ("execute_python", tool_middleware),
        ):
            cleanup.callback(agent.event_manager.intercept(kind, fn))
        with (
            relay.use_scope_stack(relay.create_scope_stack()),
            relay.scope.scope("codec-prototype", relay.ScopeType.Agent),
        ):
            yield
