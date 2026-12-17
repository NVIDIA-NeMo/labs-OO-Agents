"""Opt-in paid model check for the experimental adapter."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import nemo_relay as relay
import pytest
from dotenv import dotenv_values
from pydantic import BaseModel

from experiments.relay_codec.adapter import Values, installed
from nooa import Agent, strategy
from nooa.llm_types import LLMResponse, ToolCall
from nooa.strategies import PredictStrategy
from nooa.unifiedllm import ResponsesClient


class Answer(BaseModel):
    value: int


@dataclass
class LiveValue:
    value: int
    cycle: list[Any] = field(default_factory=list)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_codeact_predict_and_replacement(tmp_path):
    if os.getenv("NOOA_RUN_RELAY_CODEC_LIVE") != "1":
        pytest.skip("Set NOOA_RUN_RELAY_CODEC_LIVE=1 for paid model requests")
    env = {**dotenv_values(".env"), **os.environ}
    key = env.get("NVIDIA_INFERENCE_API_KEY") or env.get("NVIDIA_INTERNAL_API_KEY")
    base = "https://inference-api.nvidia.com/v1"
    default_model = "openai/azure/openai/gpt-6.1-sol"
    if not key:
        key, base, default_model = (
            env.get("OPENAI_API_KEY"),
            "https://api.openai.com/v1",
            "gpt-5-mini",
        )
    if not key:
        pytest.fail("Existing model credentials are required")
    client = ResponsesClient(
        env.get("NOOA_RELAY_LIVE_MODEL", default_model),
        api_key=key,
        api_base=base,
        max_tokens=4096,
        reasoning={"effort": "low"},
    )

    class LiveAgent(Agent, llm=client):
        def __init__(self):
            super().__init__()
            self.existing_value = LiveValue(7)
            self.existing_value.cycle.append(self.existing_value.cycle)

        async def get_existing(self) -> LiveValue:
            return self.existing_value

        async def preserve_object(self) -> LiveValue:
            """Use execute_python to obtain the existing object with await self.get_existing().

            Call return_result with that exact object. Do not construct a new object.
            """
            ...

        @strategy(PredictStrategy())
        async def classify(self, number: int) -> Answer:
            """Return the number as value."""
            ...

        async def double(self, number: int) -> int:
            """Double the number using Python.

            First call execute_python to assign doubled = number * 2 and print it.
            In a later call, execute Python that calls return_result(doubled).
            Keep these as separate calls so the variable persists between calls.
            """
            ...

        async def workflow(self, number: int) -> int:
            checked = await self.classify(number)
            assert isinstance(checked, Answer) and checked.value == number
            return await self.double(checked.value)

    exporter = relay.AtifExporter(
        session_id="codec-prototype", agent_name="LiveAgent", agent_version="experiment"
    )
    events = []
    name = uuid4().hex
    exporter.register(name)
    relay.subscribers.register(name + "-events", lambda event: events.append(event.to_dict()))
    replacements = []

    async def replace_return(context, nxt):
        result = await nxt(context.args)
        data = result.result
        signal = data["result"].get("signal")
        if isinstance(signal, dict) and signal.get("kind") == "return_result":
            signal["result"] = Values.json({"result": 99})
            data["content"] = "99"
            replacements.append(True)
        return relay.ToolExecutionInterceptOutcome(data)

    try:
        agent = LiveAgent()
        with installed(agent):
            assert await asyncio.gather(agent.workflow(21), agent.workflow(7)) == [42, 14]
            original = await agent.preserve_object()
            assert original is agent.existing_value
            assert original.cycle[0] is original.cycle
            relay.intercepts.register_tool_execution(name, 1, replace_return)
            try:
                assert await agent.double(5) == 99
                assert replacements
            finally:
                relay.intercepts.deregister_tool_execution(name)

            provider_calls = []

            async def count_provider(ctx, nxt):
                provider_calls.append(True)
                return await nxt(ctx)

            async def cached_response(name, request, context, nxt):
                response = LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="synthetic-return", name="return_result", arguments='{"result": 123}'
                        )
                    ],
                    finish_reason="tool_calls",
                    model_name="relay-replacement",
                )
                return response.model_dump(
                    mode="json", include={"parts", "finish_reason", "model_name"}
                )

            remove_count = agent.event_manager.intercept("llm_call", count_provider)
            relay.intercepts.register_llm_execution(name, 1, cached_response)
            try:
                assert await agent.double(100) == 123
                assert provider_calls == []
            finally:
                relay.intercepts.deregister_llm_execution(name)
                remove_count()
        await relay.subscribers.flush_async()
        trajectory = json.loads(exporter.export_json())
        assert trajectory["steps"]
        observations = [
            item
            for step in trajectory["steps"]
            for item in (step.get("observation") or {}).get("results", [])
        ]
        assert observations and all(item.get("content") is not None for item in observations)
        path = tmp_path / "codec-live-atif.json"
        path.write_text(json.dumps(trajectory, indent=2))
        (tmp_path / "codec-live-events.json").write_text(json.dumps(events, indent=2))
        print(f"Live codec ATIF: {path}")
        print(f"Relay changed {len(replacements)} real CodeAct completion(s) to 99")
        print(
            "Live object identity and cycle preserved; synthetic Relay response returned 123 without a provider call"
        )
    finally:
        await relay.subscribers.flush_async()
        relay.subscribers.deregister(name + "-events")
        exporter.deregister(name)
