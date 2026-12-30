# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in live model/CodeAct/Predict checks with real Relay and ATIF exports.

NOOA_RUN_RELAY_LIVE=1 uv run --extra nemo-relay pytest -m integration -s \
    tests/integration/test_nemo_relay_live.py

Uses existing NVIDIA internal gateway credentials (or OPENAI_API_KEY), bound to
their respective trusted endpoint. NOOA_RELAY_LIVE_MODEL selects another model.
No configuration is saved. Artifacts go to pytest's temp directory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from nooa import Agent, hidden, strategy
from nooa.strategies import PredictStrategy

with hidden:
    import asyncio
    import json
    import os

    import pytest
    from dotenv import dotenv_values

    from nooa._relay_codec import LocalValues
    from nooa.llm import LLMResponse, LLMUsage, Output, ToolCall, close_llm_connections, load_llm
    from nooa.llm.testing import fake_llm
    from nooa.nemo_relay_middleware import nemo_relay_scope


class RelayAnswer(BaseModel):
    value: int
    label: str


@dataclass
class RelayLiveObject:
    value: int
    cycle: list[Any] = field(default_factory=list)


@hidden
def _live_settings(env):
    key = env.get("NVIDIA_INFERENCE_API_KEY") or env.get("NVIDIA_INTERNAL_API_KEY")
    if key:
        model = env.get("NOOA_RELAY_LIVE_MODEL", "azure/openai/gpt-6.1-sol")
        base = "https://inference-api.nvidia.com/v1"
    else:
        key = env.get("OPENAI_API_KEY")
        model = env.get("NOOA_RELAY_LIVE_MODEL", "gpt-5.4-mini")
        base = "https://api.openai.com/v1"
    if not key:
        raise ValueError("Live Relay test requires existing model credentials")
    override = env.get("NOOA_RELAY_LIVE_BASE_URL")
    if override and override.rstrip("/") != base:
        raise ValueError("Refusing to forward existing credentials to a custom live-test endpoint")
    return model, base, key


@pytest.mark.parametrize("credential", ["NVIDIA_INFERENCE_API_KEY", "OPENAI_API_KEY"])
@pytest.mark.parametrize(
    "base",
    [
        "https://example.invalid/v1",
        "http://inference-api.nvidia.com/v1",
        "https://user@inference-api.nvidia.com/v1",
    ],
)
def test_live_credentials_reject_other_endpoints(credential, base):
    with pytest.raises(ValueError, match="Refusing to forward"):
        _live_settings({credential: "sentinel-key", "NOOA_RELAY_LIVE_BASE_URL": base})


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_relay_nested_concurrent_atif(tmp_path, monkeypatch):
    if os.getenv("NOOA_RUN_RELAY_LIVE") != "1":
        pytest.skip("Set NOOA_RUN_RELAY_LIVE=1 for paid model calls")
    relay = pytest.importorskip("nemo_relay")
    env = {**dotenv_values(".env"), **os.environ}
    model, base, key = _live_settings(env)
    monkeypatch.setenv("NOOA_RELAY_LIVE_KEY", key)
    client = load_llm(
        "relay-live",
        config={
            "relay-live": {
                "adapter": "openai-responses",
                "model": model,
                "base_url": base,
                "api_key_env": "NOOA_RELAY_LIVE_KEY",
                "max_output_tokens": 4096,
                "reasoning_level": "low",
                "text_format": "json_schema",
                "capabilities": {"tools": True, "reasoning_levels": ["low"]},
            }
        },
    )
    default_client = fake_llm(model="unused-default-model")

    class LiveRelayAgent(Agent, llm=default_client):
        def __init__(self):
            super().__init__()
            self.existing_value = RelayLiveObject(7)
            self.existing_value.cycle.append(self.existing_value.cycle)

        async def get_existing(self) -> RelayLiveObject:
            return self.existing_value

        @strategy(llm=client)
        async def preserve_object(self) -> RelayLiveObject:
            """Obtain the existing object in execute_python with await self.get_existing().

            Call return_result with that exact object. Do not construct another object.
            """
            ...

        @strategy(PredictStrategy(), llm=client)
        async def check(self, number: int) -> RelayAnswer:
            """Return the number as value, with label 'checked'."""
            ...

        @strategy(llm=client)
        async def double(self, number: int) -> int:
            """Double the number using Python.

            First call execute_python to assign doubled = number * 2 and print it.
            In a later call, execute Python that calls return_result(doubled).
            Keep these as separate calls so the variable persists between calls.
            """
            ...

        async def workflow(self, number: int) -> int:
            checked = await self.check(number)
            assert checked.value == number and checked.label == "checked"
            return await self.double(checked.value)

    exporter = relay.AtifExporter(
        session_id="nooa-relay-live", agent_name="LiveRelayAgent", agent_version="test"
    )
    events = []
    exporter.register("nooa-live-atif")
    relay.subscribers.register("nooa-live-events", events.append)
    try:
        agent = LiveRelayAgent()
        async with nemo_relay_scope(agent, "nooa-live") as root:
            results = await asyncio.gather(agent.workflow(21), agent.workflow(7))
            assert results == [42, 14]
            # Observe one real sequential workflow separately: concurrency may
            # expose upstream ATIF placement limitations, not a NOOA repair job.
            await relay.subscribers.flush_async()
            sequential = relay.AtifExporter(
                session_id="nooa-relay-sequential",
                agent_name="LiveRelayAgent",
                agent_version="test",
            )
            sequential.register("nooa-live-sequential")
            try:
                assert await agent.double(3) == 6
                await relay.subscribers.flush_async()
                sequential_trajectory = json.loads(sequential.export_json())
            finally:
                sequential.deregister("nooa-live-sequential")
            sequential_output = tmp_path / "relay-live-sequential-atif.json"
            sequential_output.write_text(json.dumps(sequential_trajectory, indent=2))
            print(f"Sequential live ATIF: {sequential_output}")
            sequential_observations = []
            for step in sequential_trajectory["steps"]:
                calls = {call["tool_call_id"] for call in step.get("tool_calls", [])}
                issued = {
                    part["id"]
                    for part in step.get("extra", {})
                    .get("llm_response", {})
                    .get("output", {})
                    .get("parts", [])
                    if part["kind"] == "tool_call"
                }
                assert issued <= calls
                for observation in step.get("observation", {}).get("results", []):
                    if observation.get("source_call_id") is not None:
                        assert observation["source_call_id"] in calls
                    sequential_observations.append(observation)
            assert len(sequential_observations) >= 2
            assert any(
                "6" in str(observation.get("content", ""))
                for observation in sequential_observations
            )
            original = await agent.preserve_object()
            assert original is agent.existing_value
            assert original.cycle[0] is original.cycle

            async def replace_return(context, nxt):
                result = await nxt(context.args)
                payload = result.result
                signal = payload["result"].get("signal")
                if isinstance(signal, dict) and signal.get("kind") == "return_result":
                    signal["result"] = LocalValues.json({"result": 99})
                    payload["content"] = "99"
                return relay.ToolExecutionInterceptOutcome(payload)

            relay.intercepts.register_tool_execution("live-replacement", 1, replace_return)
            try:
                assert await agent.double(5) == 99
            finally:
                relay.intercepts.deregister_tool_execution("live-replacement")

            injected = []

            def fail_first_cell(name, request):
                call_id = request["params"].get("tool_call_id", {}).get("value")
                if not injected and call_id and not call_id.startswith("prefill_"):
                    injected.append(call_id)
                    request["code"] = "raise ZeroDivisionError('live Relay recovery check')"
                return request

            relay.intercepts.register_tool_request("live-error", 1, False, fail_first_cell)
            try:
                assert await agent.double(9) == 18
                assert len(injected) == 1
            finally:
                relay.intercepts.deregister_tool_request("live-error")

            provider_calls = []

            async def count_provider(ctx, nxt):
                provider_calls.append(True)
                return await nxt(ctx)

            async def cached_response(name, request, context, nxt):
                response = LLMResponse(
                    output=Output(
                        parts=(
                            ToolCall(
                                id="synthetic-return",
                                name="return_result",
                                arguments='{"result": 123}',
                            ),
                        )
                    ),
                    model_name="relay-replacement",
                    usage=LLMUsage(input_tokens=0, output_tokens=0, cost_usd=0),
                )
                return response.model_dump(mode="json", include={"output", "model_name", "usage"})

            remove_count = agent.event_manager.intercept("llm_call", count_provider)
            relay.intercepts.register_llm_execution("live-cache", 1, cached_response)
            try:
                assert await agent.double(100) == 123
                assert provider_calls == []
            finally:
                relay.intercepts.deregister_llm_execution("live-cache")
                remove_count()
            assert relay.scope.get_handle().uuid == root.uuid
        await relay.subscribers.flush_async()
        from nooa.nemo_relay_middleware import export_nemo_relay_atif

        native_trajectory = json.loads(exporter.export_json())
        trajectory = await export_nemo_relay_atif(exporter)
        assert len(trajectory["steps"]) == len(native_trajectory["steps"])
        for native_step, formatted_step in zip(
            native_trajectory["steps"], trajectory["steps"], strict=True
        ):
            assert formatted_step["step_id"] == native_step["step_id"]
            assert formatted_step.get("tool_calls") == native_step.get("tool_calls")
            native_results = native_step.get("observation", {}).get("results", [])
            formatted_results = formatted_step.get("observation", {}).get("results", [])
            assert [result.get("source_call_id") for result in formatted_results] == [
                result.get("source_call_id") for result in native_results
            ]
            for field in ("invocation", "ancestry", "tool_invocations", "tool_ancestry"):
                assert formatted_step.get("extra", {}).get(field) == native_step.get(
                    "extra", {}
                ).get(field)
            assert formatted_step.get("reasoning_content") == native_step.get("reasoning_content")
            assert formatted_step.get("metrics") == native_step.get("metrics")
        output = tmp_path / "relay-live-atif.json"
        output.write_text(json.dumps(trajectory, indent=2))
        print(f"Live ATIF: {output}")

        assert trajectory["schema_version"] == "ATIF-v1.7"
        steps = trajectory["steps"]
        assert [s["step_id"] for s in steps] == list(range(1, len(steps) + 1))
        model_steps = [
            s
            for s in steps
            if s.get("metrics") and s.get("extra", {}).get("llm_response", {}).get("usage")
        ]
        assert len(model_steps) >= 4
        assert all(s["model_name"] == s["extra"]["llm_response"]["model_name"] for s in model_steps)
        assert all(
            s["metrics"]["prompt_tokens"] > 0
            for s in model_steps
            if s["model_name"] != "relay-replacement"
        )
        assert all(isinstance(s["message"], str) for s in model_steps)
        assert not any('"assistant_message"' in s["message"] for s in model_steps)
        observations = [
            observation
            for step in steps
            for observation in step.get("observation", {}).get("results", [])
        ]
        assert len(observations) >= 4
        assert all(isinstance(observation.get("content", ""), str) for observation in observations)
        zero_steps = [step for step in steps if step.get("model_name") == "relay-replacement"]
        assert zero_steps
        assert all(step["metrics"]["prompt_tokens"] == 0 for step in zero_steps)
        assert all(step["metrics"]["completion_tokens"] == 0 for step in zero_steps)
        assert all(step["metrics"]["cost_usd"] == 0 for step in zero_steps)
        assert trajectory["final_metrics"]["total_prompt_tokens"] == sum(
            s["metrics"].get("prompt_tokens", 0) for s in model_steps
        )
        starts = [e for e in events if getattr(e, "scope_category", None) == "start"]
        ends = [e for e in events if getattr(e, "scope_category", None) == "end"]
        assert {str(e.uuid) for e in starts} == {str(e.uuid) for e in ends}
        assert not any(e.name == "unused-default-model" for e in events)
        assert any(
            e.category == "tool" and isinstance(e.data, dict) and e.data.get("is_error") is True
            for e in ends
        )
        assert key not in output.read_text()
    finally:
        await relay.subscribers.flush_async()
        exporter.deregister("nooa-live-atif")
        relay.subscribers.deregister("nooa-live-events")
        await close_llm_connections()
