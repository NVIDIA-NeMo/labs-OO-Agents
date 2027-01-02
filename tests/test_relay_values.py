# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402
"""Native transport tests for operation-local identity and lifetime."""

import asyncio
import gc
import weakref
from dataclasses import dataclass
from uuid import uuid4

import pytest
from pydantic import BaseModel

relay = pytest.importorskip("nemo_relay")

from nooa import nemo_relay_middleware as adapter
from nooa._relay_codec import LocalValues as Values
from nooa.events import ExecutionResult
from nooa.llm import LLMRequest, LLMResponse, Output, Text
from nooa.nemo_relay_middleware import nemo_relay_llm_middleware as llm_middleware
from nooa.nemo_relay_middleware import nemo_relay_tool_middleware as tool_middleware
from nooa.runtime.middleware import ExecutePythonContext, LLMCallContext


class RetainedOutput(BaseModel):
    value: int


@dataclass
class Box:
    value: int


@pytest.fixture(autouse=True)
def isolated_scope():
    with (
        relay.use_scope_stack(relay.create_scope_stack()),
        relay.scope.scope("references", relay.ScopeType.Agent),
    ):
        yield


@pytest.fixture
def tables(monkeypatch):
    observed = []

    class ObservedValues(Values):
        def __init__(self):
            super().__init__()
            observed.append(self)

    # Instrument lifetime only; Relay and its callbacks are real.
    monkeypatch.setattr(adapter, "LocalValues", ObservedValues)
    return observed


@pytest.mark.parametrize(
    "make", [lambda: Box(1), lambda: [1, 2], lambda: {"key": [1]}, lambda: {1, 2}, lambda: (1, 2)]
)
def test_whole_objects_preserve_identity(make):
    original = make()
    with Values() as values:
        wire = relay.ToolExecutionResult(values.encode(original)).result
        wire["preview"] = "An edit to inspection text"
        assert values.decode(wire) is original


@pytest.mark.parametrize("kind", ["list", "mapping", "shared"])
def test_cyclic_and_shared_graphs_remain_intact(kind):
    if kind == "list":
        original = []
        original.append(original)
    elif kind == "mapping":
        original = {}
        original["self"] = original
    else:
        child = Box(1)
        original = [child, child]
    with Values() as values:
        result = values.decode(relay.ToolExecutionResult(values.encode(original)).result)
        assert result is original
        if kind == "list":
            assert result[0] is result
        elif kind == "mapping":
            assert result["self"] is result
        else:
            assert result[0] is result[1]


def test_tokens_are_operation_local_and_expire():
    with Values() as first, Values() as second:
        one, two = first.encode(Box(1)), second.encode(Box(2))
        assert one["id"] != two["id"]
        with pytest.raises(KeyError):
            second.decode(one)
        with pytest.raises(KeyError):
            first.decode({"kind": "python_ref", "id": "missing"})
    with pytest.raises(KeyError):
        first.decode(one)
    with pytest.raises(RuntimeError, match="closed"):
        first.encode(Box(3))


def test_json_replacements_do_not_interpret_application_tags():
    replacement = {"kind": "python_ref", "id": "application data"}
    with Values() as values:
        wire = relay.ToolExecutionResult(Values.json(replacement)).result
        assert values.decode(wire) == replacement


def test_reference_is_strong_until_table_closes():
    with Values() as values:
        item = Box(1)
        reference = weakref.ref(item)
        wire = values.encode(item)
        del item
        gc.collect()
        assert reference() is not None
        assert values.decode(wire) is reference()
    gc.collect()
    assert reference() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent", [False, True])
async def test_native_relay_selects_earlier_live_object(concurrent, tables):
    originals, effects, selected = {}, [], []

    async def downstream(ctx):
        label = ctx.code
        item = Box(len(originals))
        originals[label] = item
        effects.append(label)
        await asyncio.sleep(0)
        return ctx.model_copy(update={"result": ExecutionResult(returned_value=item)})

    async def choose(context, nxt):
        first = {**context.args, "code": "first"}
        second = {**context.args, "code": "second"}
        if concurrent:
            results = await asyncio.gather(nxt(first), nxt(second))
        else:
            results = [await nxt(first), await nxt(second)]
        selected.append(results[0].result["result"]["returned_value"])
        return relay.ToolExecutionInterceptOutcome(results[0].result)

    name = uuid4().hex
    relay.intercepts.register_tool_execution(name, 1, choose)
    try:
        result = await tool_middleware(ExecutePythonContext(code="pass"), downstream)
        assert result.result.returned_value is originals["first"]
        assert set(effects) == {"first", "second"}
        assert all(table._closed and not table._objects for table in tables)
        with pytest.raises(KeyError):
            tables[0].decode(selected[0])
    finally:
        relay.intercepts.deregister_tool_execution(name)


@pytest.mark.asyncio
async def test_concurrent_operations_cannot_resolve_each_others_tokens(tables):
    tokens = []
    both_entered = asyncio.Event()

    async def downstream(ctx):
        return ctx.model_copy(update={"result": ExecutionResult(returned_value=Box(1))})

    async def swap(context, nxt):
        result = await nxt(context.args)
        index = len(tokens)
        tokens.append(result.result["result"]["returned_value"])
        if len(tokens) == 2:
            both_entered.set()
        await both_entered.wait()
        # .result returns detached JSON, so pass the edited object explicitly.
        edited = result.result
        edited["result"]["returned_value"] = tokens[1 - index]
        return relay.ToolExecutionInterceptOutcome(edited)

    async def operation():
        with relay.use_scope_stack(relay.create_scope_stack()):
            return await tool_middleware(ExecutePythonContext(code="pass"), downstream)

    name = uuid4().hex
    relay.intercepts.register_tool_execution(name, 1, swap)
    try:
        results = await asyncio.wait_for(
            asyncio.gather(operation(), operation(), return_exceptions=True), 5
        )
        assert all(isinstance(result, KeyError) for result in results)
        assert tokens[0]["id"] != tokens[1]["id"]
        assert all(table._closed and not table._objects for table in tables)
    finally:
        relay.intercepts.deregister_tool_execution(name)


@pytest.mark.asyncio
async def test_json_replacement_releases_discarded_python_result(tables):
    references = []

    async def downstream(ctx):
        item = Box(1)
        references.append(weakref.ref(item))
        ctx.response = LLMResponse(
            parsed=item, output=Output(parts=(Text(text="original"),)), model_name="test-model"
        )
        return ctx

    async def replace(name, request, context, nxt):
        result = await nxt(request)
        result["parsed"] = Values.json({"replacement": 42})
        return result

    name = uuid4().hex
    relay.intercepts.register_llm_execution(name, 1, replace)
    try:
        result = await llm_middleware(LLMCallContext(request=LLMRequest(turns=())), downstream)
        assert result.response.parsed == {"replacement": 42}
        gc.collect()
        assert references[0]() is None
        assert tables[0]._closed and not tables[0]._objects
    finally:
        relay.intercepts.deregister_llm_execution(name)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["callback", "relay", "decode"])
async def test_tables_close_on_errors(phase, tables):
    callback_error = FileNotFoundError("callback")
    interceptor_error = ValueError("relay")
    phases = []

    async def downstream(ctx):
        phases.append("callback")
        if phase == "callback":
            raise callback_error
        ctx.response = LLMResponse(
            parsed=Box(1), output=Output(parts=(Text(text="original"),)), model_name="test-model"
        )
        return ctx

    async def fail(name, request, context, nxt):
        await nxt(request)
        phases.append("relay")
        if phase == "relay":
            raise interceptor_error
        phases.append("decode")
        return {
            "output": {"kind": "output", "parts": [{"kind": "not-a-part"}]},
            "model_name": "invalid",
        }

    name = uuid4().hex
    relay.intercepts.register_llm_execution(name, 1, fail)
    try:
        with pytest.raises((FileNotFoundError, ValueError)) as caught:
            await llm_middleware(
                LLMCallContext(request=LLMRequest(turns=(), output_type=RetainedOutput)), downstream
            )
        if phase == "callback":
            assert caught.value is callback_error
            assert phases == ["callback"]
        elif phase == "relay":
            assert caught.value is interceptor_error
            assert phases == ["callback", "relay"]
        else:
            from pydantic import ValidationError

            assert isinstance(caught.value, ValidationError)
            assert phases == ["callback", "relay", "decode"]
        assert tables[0]._closed and not tables[0]._objects
    finally:
        relay.intercepts.deregister_llm_execution(name)


@pytest.mark.asyncio
@pytest.mark.parametrize("repeat_cancel", [False, True])
async def test_values_stay_alive_through_awaited_cancellation_cleanup(repeat_cancel, tables):
    entered, cleaning, release, finished = (asyncio.Event() for _ in range(4))

    async def downstream(ctx):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            cleaning.set()
            await release.wait()
            assert not tables[0]._closed
            assert tables[0]._objects
            finished.set()

    task = asyncio.create_task(
        llm_middleware(
            LLMCallContext(request=LLMRequest(turns=(), output_type=RetainedOutput)), downstream
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel("first")
        await asyncio.wait_for(cleaning.wait(), 5)
        if repeat_cancel:
            task.cancel("second")
            await asyncio.sleep(0)
            task.cancel("third")
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await asyncio.wait_for(task, 5)
        assert cancelled.value.args == ("first",)
        assert finished.is_set()
        assert tables[0]._closed and not tables[0]._objects
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_native_cancellation_does_not_cancel_finally_twice(tables):
    entered, finished = asyncio.Event(), asyncio.Event()

    async def downstream(ctx):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0.05)
            finished.set()

    task = asyncio.create_task(
        llm_middleware(LLMCallContext(request=LLMRequest(turns=())), downstream)
    )
    await asyncio.wait_for(entered.wait(), 5)
    task.cancel("once")
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    assert finished.is_set()
    assert tables[0]._closed


@pytest.mark.asyncio
async def test_wait_for_timeout_finishes_cleanup_and_releases_values(tables):
    entered, finished = asyncio.Event(), asyncio.Event()

    async def downstream(ctx):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0.01)
            assert not tables[0]._closed
            finished.set()

    task = asyncio.create_task(
        llm_middleware(
            LLMCallContext(request=LLMRequest(turns=(), output_type=RetainedOutput)), downstream
        )
    )
    await asyncio.wait_for(entered.wait(), 5)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(task, timeout=0.01)
    assert finished.is_set()
    assert tables[0]._closed and not tables[0]._objects


@pytest.mark.asyncio
async def test_uncooperative_cleanup_is_bounded_and_table_expires(tables, caplog):
    entered, release, finished = (asyncio.Event() for _ in range(3))
    callback_tasks = []

    async def downstream(ctx):
        callback_tasks.append(asyncio.current_task())
        entered.set()
        try:
            await asyncio.Future()
        finally:
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    pass
            finished.set()

    task = asyncio.create_task(
        llm_middleware(
            LLMCallContext(request=LLMRequest(turns=(), output_type=RetainedOutput)), downstream
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        assert not finished.is_set()
        assert tables[0]._closed and not tables[0]._objects
        assert "cleanup exceeded" in caplog.text
        with pytest.raises(RuntimeError, match="closed"):
            tables[0].encode(Box(1))
    finally:
        release.set()
        await asyncio.gather(task, *callback_tasks, return_exceptions=True)
    assert finished.is_set()
