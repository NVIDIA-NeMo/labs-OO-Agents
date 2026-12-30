# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Native 1.x annotation, redaction and ATIF contracts."""

# ruff: noqa: E402
import json
from uuid import uuid4

import pytest

relay = pytest.importorskip("nemo_relay")
from nooa._relay_codec import LocalValues, NooaCodec, encode_response
from nooa.llm import LLMResponse, Output, Text, ToolCall


@pytest.mark.parametrize("arguments", ['{"x":1}', "{malformed", "[1]", "null", '{"x":NaN}'])
async def test_native_atif_tool_arguments_are_objects_without_changing_typed_wire(arguments):
    name = uuid4().hex
    exporter = relay.AtifExporter(session_id=name, agent_name="codec", agent_version="test")
    exporter.register(name)
    try:
        with relay.use_scope_stack(relay.create_scope_stack()), LocalValues() as values:
            response = LLMResponse(
                model_name="synthetic",
                output=Output(parts=(ToolCall(id="call-1", name="work", arguments=arguments),)),
            )
            data = encode_response(response, values)

            async def callback(request):
                return data

            result = await relay.llm.execute(
                "codec", relay.LLMRequest({}, {}), callback, response_codec=NooaCodec()
            )
            assert result["output"]["parts"][0]["arguments"] == arguments
        await relay.subscribers.flush_async()
        trajectory = json.loads(exporter.export_json())
        call = next(step for step in trajectory["steps"] if step.get("tool_calls"))["tool_calls"][0]
        assert call["tool_call_id"] == "call-1"
        assert isinstance(call["arguments"], dict)
        if arguments == '{"x":1}':
            assert call["arguments"] == {"x": 1}
        json.dumps(trajectory, allow_nan=False)
    finally:
        await relay.subscribers.flush_async()
        exporter.deregister(name)


async def test_native_normalized_pii_policy_never_publishes_unsanitized_custom_response():
    from nemo_relay import plugin
    from nemo_relay.pii_redaction import (
        BuiltinConfig,
        ComponentSpec,
        DocumentTarget,
        PiiRedactionConfig,
    )

    private_text = "TEST_PRIVATE_123"
    events = []
    name = uuid4().hex
    relay.subscribers.register(name, lambda event: events.append(event.to_dict()))
    policy = PiiRedactionConfig(
        input=False,
        tool_input=False,
        tool_output=False,
        mode="targeted",
        targets=[DocumentTarget("llm.response.normalized", globs=["/message"])],
        builtin=BuiltinConfig(action="regex_replace", pattern=private_text, replacement="REDACTED"),
    )
    try:
        with relay.use_scope_stack(relay.create_scope_stack()), LocalValues() as values:
            data = encode_response(
                LLMResponse(
                    model_name="synthetic", output=Output(parts=(Text(text=private_text),))
                ),
                values,
            )

            async def callback(request):
                return data

            async with plugin.activate(plugin.PluginConfig(components=[ComponentSpec(policy)])):
                result = await relay.llm.execute(
                    "pii", relay.LLMRequest({}, {}), callback, response_codec=NooaCodec()
                )
            assert result["output"]["parts"][0]["text"] == private_text
        await relay.subscribers.flush_async()
        ends = [
            event
            for event in events
            if event.get("category") == "llm" and event.get("scope_category") == "end"
        ]
        assert ends
        assert private_text not in json.dumps(ends)
    finally:
        await relay.subscribers.flush_async()
        relay.subscribers.deregister(name)
