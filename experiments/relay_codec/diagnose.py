"""Report native Relay limitations separately from the working adapter tests."""

import asyncio
import json

import nemo_relay as relay

from experiments.relay_codec.adapter import llm_middleware, tool_middleware
from nooa.events import ExecutionResult
from nooa.llm_types import LLMResponse, ToolCall
from nooa.runtime.middleware import ExecutePythonContext, LLMCallContext


async def main():
    exporter = relay.AtifExporter(
        session_id="interleaved", agent_name="probe", agent_version="experiment"
    )
    exporter.register("codec-diagnostic")
    try:
        with (
            relay.use_scope_stack(relay.create_scope_stack()),
            relay.scope.scope("probe", relay.ScopeType.Agent),
        ):
            for call_id in ("a", "b"):

                async def call(ctx, call_id=call_id):
                    ctx.response = LLMResponse(
                        content=call_id,
                        tool_calls=[ToolCall(id=call_id, name="execute_python", arguments="{}")],
                    )
                    return ctx

                await llm_middleware(LLMCallContext(messages=[]), call)
            for call_id in ("a", "b"):

                async def work(ctx):
                    ctx.result = ExecutionResult(stdout="output")
                    return ctx

                await tool_middleware(
                    ExecutePythonContext(code="pass", params={"tool_call_id": call_id}), work
                )
        await relay.subscribers.flush_async()
        trajectory = json.loads(exporter.export_json())
        issuers = {
            part["id"]: step["step_id"]
            for step in trajectory["steps"]
            for part in step.get("extra", {}).get("llm_response", {}).get("parts", [])
            if part.get("kind") == "tool_call"
        }
        observations = [
            (step["step_id"], item)
            for step in trajectory["steps"]
            for item in (step.get("observation") or {}).get("results", [])
        ]
        print(
            "Interleaved ATIF:",
            {
                "observations": len(observations),
                "missing_display": sum(item.get("content") is None for _, item in observations),
                "wrong_step": sum(
                    index != issuers[item["source_call_id"]]
                    for index, item in observations
                    if item.get("source_call_id") in issuers
                ),
            },
        )
    finally:
        await relay.subscribers.flush_async()
        exporter.deregister("codec-diagnostic")

    entered, finished = asyncio.Event(), asyncio.Event()

    async def slow(ctx):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0.05)
            finished.set()

    with (
        relay.use_scope_stack(relay.create_scope_stack()),
        relay.scope.scope("cancel", relay.ScopeType.Agent),
    ):
        task = asyncio.create_task(llm_middleware(LLMCallContext(messages=[]), slow))
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        print("Callback cleanup complete when cancelling caller returns:", finished.is_set())
        await asyncio.wait_for(finished.wait(), 2)


if __name__ == "__main__":
    asyncio.run(main())
