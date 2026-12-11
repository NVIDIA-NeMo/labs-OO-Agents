# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression checks for the native Relay review findings."""

import asyncio
import json
from uuid import uuid4

import pytest

from nooa import Agent
from nooa._relay_atif import _provider_calls
from nooa._relay_telemetry import inspection_snapshot
from nooa.events import ExecutionResult
from nooa.runtime.middleware import AgentCallContext, ExecutePythonContext
from nooa.unifiedllm import FakeLLMClient

relay = pytest.importorskip("nemo_relay")
from nooa import nemo_relay_middleware as middleware  # noqa: E402


class ReviewAgent(Agent, llm=FakeLLMClient()):
    pass


def test_unicode_key_collision_is_reported_as_incomplete():
    value, attributes = inspection_snapshot({"\ud800": 1, "\\ud800": 2})
    assert attributes["nooa.output.preview.incomplete"] is True
    assert value != {"\\ud800": 2}
    assert inspection_snapshot({"first": 1, "second": 2})[0] == {"first": 1, "second": 2}


def test_finite_argument_numbers_keep_their_values():
    calls = _provider_calls(
        {"tool_calls": [{"id": "finite", "function": {"name": "tool", "arguments": '{"x":1e300}'}}]}
    )
    assert calls[0]["arguments"] == {"x": 1e300}
    json.dumps(calls, allow_nan=False)


@pytest.mark.parametrize("installed", ["0.11.2.0", "0.11.2.post1", "0.11.2+vendor", "0.11.3"])
def test_equivalent_stable_versions_are_accepted(monkeypatch, installed):
    monkeypatch.setattr(middleware, "version", lambda name: installed)
    middleware._check_relay_version.__wrapped__()


async def test_tool_redaction_cannot_leave_private_keys_in_annotations():
    events = []
    name = f"private-keys-{uuid4().hex}"
    relay.subscribers.register(name, events.append)
    relay.guardrails.register_tool_sanitize_response(name, 1, lambda tool, value: "REDACTED")

    async def execute(ctx):
        ctx.result = ExecutionResult(returned_value={"PRIVATE_MAPPING_KEY": "x" * 100000})
        return ctx

    try:
        async with middleware.nemo_relay_scope(ReviewAgent(), "private-keys"):
            await middleware.nemo_relay_tool_middleware(ExecutePythonContext(code="pass"), execute)
        await relay.subscribers.flush_async()
        ends = [e for e in events if e.category == "tool" and e.scope_category == "end"]
        assert len(ends) == 1 and ends[0].data == "REDACTED"
        assert "PRIVATE_MAPPING_KEY" not in json.dumps(ends[0].to_dict())
        annotation = ends[0].category_profile["tool_result_annotation"]
        assert annotation["nooa.output.preview.incomplete"] is True
        assert annotation["nooa.output.preview.reasons"]
    finally:
        await relay.subscribers.flush_async()
        relay.guardrails.deregister_tool_sanitize_response(name)
        relay.subscribers.deregister(name)


async def test_scheduled_child_keeps_the_parent_context_when_native_stack_changes(monkeypatch):
    agent = ReviewAgent()
    captured = []
    create = relay.create_scope_stack_from_propagation

    def observe(context):
        captured.append(context)
        return create(context)

    async with middleware.nemo_relay_scope(agent, "scheduled-parent") as parent:
        expected = relay.capture_propagation_context()
        monkeypatch.setattr(relay, "create_scope_stack_from_propagation", observe)

        async def body(ctx):
            assert relay.scope.get_handle().parent_uuid == parent.uuid
            return ctx

        task = asyncio.create_task(
            middleware.nemo_relay_agent_call_middleware(
                AgentCallContext(agent=agent, method_name="child"), body
            )
        )
        try:
            with relay.scope.scope("later-native-scope", relay.ScopeType.Function) as later:
                await task
                assert relay.scope.get_handle().uuid == later.uuid
        finally:
            await asyncio.gather(task, return_exceptions=True)
        assert len(captured) == 1
        assert captured[0].parent_uuid == str(parent.uuid)
        assert captured[0].root_uuid == expected.root_uuid
        assert captured[0].traceparent == expected.traceparent


@pytest.mark.parametrize("succeeds", [False, True])
async def test_native_continuation_retry_preserves_the_final_outcome(succeeds):
    name = f"retry-{uuid4().hex}"
    attempts = 0
    errors = [ValueError("PRIVATE first"), ValueError("PRIVATE terminal")]

    async def retry(context, next_call):
        try:
            await next_call(context.args)
        except Exception:
            pass
        result = await next_call(context.args)
        return relay.ToolExecutionInterceptOutcome(result.result, annotation=result.annotation)

    async def execute(ctx):
        nonlocal attempts
        index = attempts
        attempts += 1
        if index == 0 or not succeeds:
            raise errors[index]
        ctx.result = ExecutionResult(returned_value="success")
        return ctx

    relay.intercepts.register_tool_execution(name, 1, retry)
    try:
        async with middleware.nemo_relay_scope(ReviewAgent(), name):
            if succeeds:
                result = await middleware.nemo_relay_tool_middleware(
                    ExecutePythonContext(code="pass"), execute
                )
                assert result.result.returned_value == "success"
            else:
                with pytest.raises(ValueError) as caught:
                    await middleware.nemo_relay_tool_middleware(
                        ExecutePythonContext(code="pass"), execute
                    )
                assert caught.value is errors[1]
        assert attempts == 2
    finally:
        relay.intercepts.deregister_tool_execution(name)
        await relay.subscribers.flush_async()


@pytest.mark.parametrize("active_count", [1, 2])
async def test_native_cancellation_waits_for_all_later_invocations(active_count):
    from nooa._relay_callback import execute_callback

    name = f"repeat-cancel-{uuid4().hex}"
    entered = [asyncio.Event() for _ in range(active_count)]
    cleaning = [asyncio.Event() for _ in range(active_count)]
    release = [asyncio.Event() for _ in range(active_count)]
    finished = [asyncio.Event() for _ in range(active_count)]
    attempts = 0

    async def repeat(context, next_call):
        await next_call(context.args)
        results = await asyncio.gather(*(next_call(context.args) for _ in range(active_count)))
        return relay.ToolExecutionInterceptOutcome(results[-1].result)

    async def work(args):
        nonlocal attempts
        index = attempts - 1
        attempts += 1
        if index < 0:
            return relay.ToolExecutionResult("first")
        entered[index].set()
        try:
            await asyncio.Future()
        finally:
            cleaning[index].set()
            while not release[index].is_set():
                try:
                    await release[index].wait()
                except asyncio.CancelledError:
                    continue
            finished[index].set()

    relay.intercepts.register_tool_execution(name, 1, repeat)
    task = asyncio.create_task(execute_callback(lambda cb: relay.tools.execute(name, {}, cb), work))
    try:
        await asyncio.wait_for(asyncio.gather(*(e.wait() for e in entered)), 2)
        task.cancel("original cancellation")
        await asyncio.wait_for(asyncio.gather(*(e.wait() for e in cleaning)), 2)
        assert not task.done()
        for index in range(active_count):
            release[index].set()
            await asyncio.wait_for(finished[index].wait(), 2)
            if index + 1 < active_count:
                assert not task.done()
        with pytest.raises(asyncio.CancelledError, match="original cancellation"):
            await asyncio.wait_for(task, 2)
    finally:
        for event in release:
            event.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        relay.intercepts.deregister_tool_execution(name)
        await relay.subscribers.flush_async()


@pytest.mark.parametrize("failure_first", [False, True])
@pytest.mark.parametrize("select_failure", [False, True])
async def test_native_fanout_preserves_the_selected_outcome(failure_first, select_failure):
    from nooa._relay_callback import execute_callback

    name = f"fanout-outcome-{uuid4().hex}"
    original = ValueError("PRIVATE fanout failure")
    first_finished = asyncio.Event()

    async def fanout(context, next_call):
        outcomes = await asyncio.gather(
            next_call({"bad": True}), next_call({"bad": False}), return_exceptions=True
        )
        if select_failure:
            raise outcomes[0]
        result = outcomes[1]
        return relay.ToolExecutionInterceptOutcome(result.result)

    async def work(args):
        bad = args["bad"]
        if bad != failure_first:
            await first_finished.wait()
        try:
            if bad:
                raise original
            return relay.ToolExecutionResult("success")
        finally:
            if bad == failure_first:
                first_finished.set()

    relay.intercepts.register_tool_execution(name, 1, fanout)
    try:
        with relay.use_scope_stack(relay.create_scope_stack()):
            if select_failure:
                with pytest.raises(ValueError) as caught:
                    await execute_callback(lambda cb: relay.tools.execute(name, {}, cb), work)
                assert caught.value is original
            else:
                result = await execute_callback(lambda cb: relay.tools.execute(name, {}, cb), work)
                assert result.result == "success"
    finally:
        relay.intercepts.deregister_tool_execution(name)
        await relay.subscribers.flush_async()


async def test_hook_error_after_successful_retry_is_not_replaced_by_the_old_failure():
    from nooa._relay_callback import execute_callback

    attempts = 0
    hook_error = RuntimeError("hook itself failed")

    async def work():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ValueError("PRIVATE first attempt")
        return "success"

    async def execute(wrapped):
        try:
            await wrapped()
        except RuntimeError:
            pass
        assert await wrapped() == "success"
        raise hook_error

    with pytest.raises(RuntimeError) as caught:
        await execute_callback(execute, work)
    assert caught.value is hook_error


@pytest.mark.parametrize("cancel_during_cleanup", [False, True])
async def test_native_fail_fast_waits_for_sibling_cleanup(cancel_during_cleanup):
    from nooa._relay_callback import execute_callback

    name = f"fail-fast-{uuid4().hex}"
    entered, cleaning, release, finished = (asyncio.Event() for _ in range(4))
    original = ValueError("PRIVATE failed branch")

    async def fanout(context, next_call):
        results = await asyncio.gather(next_call({"bad": True}), next_call({"bad": False}))
        return relay.ToolExecutionInterceptOutcome(results[-1].result)

    async def work(args):
        if args["bad"]:
            await entered.wait()
            raise original
        entered.set()
        try:
            await asyncio.Future()
        finally:
            cleaning.set()
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    continue
            finished.set()

    relay.intercepts.register_tool_execution(name, 1, fanout)
    task = asyncio.create_task(execute_callback(lambda cb: relay.tools.execute(name, {}, cb), work))
    try:
        await asyncio.wait_for(cleaning.wait(), 2)
        assert not task.done()
        if cancel_during_cleanup:
            task.cancel("caller cancelled during error cleanup")
            await asyncio.sleep(0)
            assert not task.done()
        release.set()
        if cancel_during_cleanup:
            with pytest.raises(
                asyncio.CancelledError, match="caller cancelled during error cleanup"
            ):
                await asyncio.wait_for(task, 2)
        else:
            with pytest.raises(ValueError) as caught:
                await asyncio.wait_for(task, 2)
            assert caught.value is original
        assert finished.is_set()
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        relay.intercepts.deregister_tool_execution(name)
        await relay.subscribers.flush_async()
