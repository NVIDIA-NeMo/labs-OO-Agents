# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The LLM class: request checks, retries, exception wrapping, sync/async parity, observation."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel

from nooa.llm import (
    LLM,
    Adapter,
    CallRecord,
    Capabilities,
    Input,
    LLMFailure,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    RetrySettings,
    Text,
    Tool,
)

TOOLS = Capabilities(tools=True)
SCOPE = "scripted:m"
NO_JITTER = RetrySettings(jitter=0.0)


def answer() -> LLMResponse:
    return LLMResponse(
        output=Output(parts=(Text(text="ok"),), replay_scope=SCOPE),
        finish_reason="stop",
        usage=LLMUsage(input_tokens=5, output_tokens=1),
        model_name="m",
    )


def request(**kwargs) -> LLMRequest:
    return LLMRequest(turns=[Input(parts=["hi"])], **kwargs)


def lookup() -> Tool:
    class Args(BaseModel):
        q: str

    return Tool(name="lookup", description="Look up", parameters_model=Args)


class Scripted:
    """Adapter that plays a script: each item is a response to return or an exception to raise."""

    def __init__(self, *script, capabilities: Capabilities = TOOLS) -> None:
        self.capabilities = capabilities
        self.replay_scope = SCOPE
        self.script = list(script)
        self.calls = 0

    def _next(self) -> LLMResponse:
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def send(self, request: LLMRequest) -> LLMResponse:
        return self._next()

    def send_sync(self, request: LLMRequest) -> LLMResponse:
        return self._next()


class Clock:
    """Fake sleeps that record the waits."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)

    def sleep_sync(self, seconds: float) -> None:
        self.waits.append(seconds)


def make(adapter: Adapter, retry: RetrySettings = NO_JITTER, observe=None) -> tuple[LLM, Clock]:
    clock = Clock()
    llm = LLM(adapter, retry=retry, observe=observe, sleep=clock.sleep, sleep_sync=clock.sleep_sync)
    return llm, clock


@pytest.fixture(params=["async", "sync"])
def run(request):
    """Call the LLM through ``acall`` or ``call``; both must behave the same."""

    async def go(llm: LLM, req: LLMRequest) -> LLMResponse:
        if request.param == "sync":
            return llm.call(req)
        return await llm.acall(req)

    return go


def test_public_surface():
    public = {name for name in vars(LLM) if not name.startswith("_")}
    assert public == {"capabilities", "acall", "call"}
    adapter = Scripted()
    assert LLM(adapter).capabilities is adapter.capabilities


async def test_returns_the_adapter_response(run):
    response = answer()
    llm, clock = make(Scripted(response))
    assert await run(llm, request()) is response
    assert clock.waits == []


# ---- request checks ----


@pytest.mark.parametrize("tool_choice", ["auto", "required", "none", "lookup"])
async def test_tools_on_a_model_without_tools_fail_before_sending(run, tool_choice):
    adapter = Scripted(answer(), capabilities=Capabilities())
    llm, _ = make(adapter)
    with pytest.raises(LLMFailure) as caught:
        await run(llm, request(tools=[lookup()], tool_choice=tool_choice))
    assert caught.value.kind == "bad_request"
    assert "lookup" in caught.value.message
    assert adapter.calls == 0


async def test_tools_are_sent_to_a_model_with_tools(run):
    adapter = Scripted(answer())
    llm, _ = make(adapter)
    await run(llm, request(tools=[lookup()], tool_choice="required"))
    assert adapter.calls == 1


async def test_output_type_needs_no_capability(run):
    class Answer(BaseModel):
        x: int

    adapter = Scripted(answer(), capabilities=Capabilities())
    llm, _ = make(adapter)
    await run(llm, request(output_type=Answer))
    assert adapter.calls == 1


# ---- retries ----


@pytest.mark.parametrize("kind", ["transient", "timeout"])
async def test_retryable_kinds_back_off_exponentially(run, kind):
    adapter = Scripted(*[LLMFailure(kind, "x")] * 3, answer())
    llm, clock = make(adapter)
    assert (await run(llm, request())).output.parts[0].text == "ok"
    assert adapter.calls == 4
    assert clock.waits == [1.0, 2.0, 4.0]


async def test_retries_are_bounded(run):
    adapter = Scripted(*[LLMFailure("transient", f"try {n}") for n in range(10)])
    llm, clock = make(adapter, RetrySettings(jitter=0.0, max_retries=2))
    with pytest.raises(LLMFailure) as caught:
        await run(llm, request())
    assert caught.value.message == "try 2"
    assert adapter.calls == 3
    assert len(clock.waits) == 2


async def test_rate_limits_get_more_and_slower_retries(run):
    settings = RetrySettings(jitter=0.0, max_retries=1, rate_limit_extra_retries=1)
    adapter = Scripted(*[LLMFailure("rate_limit", "slow down")] * 5)
    llm, clock = make(adapter, settings)
    with pytest.raises(LLMFailure):
        await run(llm, request())
    assert adapter.calls == 3
    assert clock.waits == [3.0, 9.0]


async def test_rate_limits_and_other_failures_are_counted_apart(run):
    settings = RetrySettings(jitter=0.0, max_retries=2, rate_limit_extra_retries=1)
    script = [
        LLMFailure("rate_limit", "r1"),
        LLMFailure("transient", "t1"),
        LLMFailure("rate_limit", "r2"),
        LLMFailure("timeout", "t2"),
        LLMFailure("rate_limit", "r3"),
        answer(),
    ]
    records: list[CallRecord] = []
    adapter = Scripted(*script)
    llm, clock = make(adapter, settings, observe=records.append)
    await run(llm, request())
    assert adapter.calls == 6
    # each group backs off on its own counter
    assert clock.waits == [3.0, 1.0, 9.0, 2.0, 27.0]
    assert [f.message for f in records[0].retried] == ["r1", "t1", "r2", "t2", "r3"]


async def test_transient_and_timeout_share_max_retries(run):
    settings = RetrySettings(jitter=0.0, max_retries=2, rate_limit_extra_retries=5)
    script = [
        LLMFailure("transient", "t1"),
        LLMFailure("rate_limit", "r1"),
        LLMFailure("timeout", "t2"),
        LLMFailure("transient", "t3"),
        answer(),
    ]
    adapter = Scripted(*script)
    llm, clock = make(adapter, settings)
    with pytest.raises(LLMFailure) as caught:
        await run(llm, request())
    assert caught.value.message == "t3"
    assert adapter.calls == 4
    assert clock.waits == [1.0, 3.0, 2.0]


async def test_rate_limit_cap_is_max_retries_plus_extra(run):
    settings = RetrySettings(jitter=0.0, max_retries=1, rate_limit_extra_retries=2)
    script = [
        LLMFailure("transient", "t1"),
        *[LLMFailure("rate_limit", f"r{n}") for n in range(1, 5)],
    ]
    adapter = Scripted(*script)
    llm, clock = make(adapter, settings)
    with pytest.raises(LLMFailure) as caught:
        await run(llm, request())
    assert caught.value.message == "r4"
    assert adapter.calls == 5
    assert clock.waits == [1.0, 3.0, 9.0, 27.0]


async def test_delay_is_capped(run):
    settings = RetrySettings(jitter=0.0, max_retries=3, base_delay=10, max_delay=15)
    adapter = Scripted(*[LLMFailure("transient", "x")] * 3, answer())
    llm, clock = make(adapter, settings)
    await run(llm, request())
    assert clock.waits == [10.0, 15.0, 15.0]


async def test_jitter_stays_within_bounds(run):
    settings = RetrySettings(jitter=0.5, max_retries=20, base_delay=4, exponential_base=1)
    adapter = Scripted(*[LLMFailure("transient", "x")] * 20, answer())
    llm, clock = make(adapter, settings)
    await run(llm, request())
    assert all(2.0 <= wait <= 6.0 for wait in clock.waits)
    assert len(set(clock.waits)) > 1


async def test_retry_after_is_honoured(run):
    adapter = Scripted(LLMFailure("rate_limit", "x", retry_after=7.5), answer())
    llm, clock = make(adapter)
    await run(llm, request())
    assert clock.waits == [7.5]


async def test_retry_after_above_max_delay_is_raised(run):
    failure = LLMFailure("rate_limit", "x", retry_after=3600)
    adapter = Scripted(failure, answer())
    llm, clock = make(adapter)
    with pytest.raises(LLMFailure) as caught:
        await run(llm, request())
    assert caught.value is failure
    assert clock.waits == []


@pytest.mark.parametrize(
    "kind",
    [
        "context_window",
        "media_limit",
        "media_rejected",
        "output_limit",
        "bad_request",
        "auth",
        "config",
    ],
)
async def test_other_kinds_are_never_retried(run, kind):
    failure = LLMFailure(kind, "no")
    adapter = Scripted(failure, answer())
    llm, clock = make(adapter)
    with pytest.raises(LLMFailure) as caught:
        await run(llm, request())
    assert caught.value is failure
    assert adapter.calls == 1
    assert clock.waits == []


async def test_cancellation_propagates_at_once():
    adapter = Scripted(asyncio.CancelledError(), answer())
    records: list[CallRecord] = []
    llm, clock = make(adapter, observe=records.append)
    with pytest.raises(asyncio.CancelledError):
        await llm.acall(request())
    assert adapter.calls == 1
    assert clock.waits == []
    assert records == []


async def test_cancellation_during_a_retry_wait_propagates():
    class Hang:
        def __init__(self):
            self.started = asyncio.Event()

        async def sleep(self, seconds):
            self.started.set()
            await asyncio.Event().wait()

    hang = Hang()
    adapter = Scripted(LLMFailure("transient", "x"), answer())
    llm = LLM(adapter, sleep=hang.sleep)
    task = asyncio.create_task(llm.acall(request()))
    await hang.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert adapter.calls == 1


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), SystemExit(1)])
async def test_process_exits_are_never_wrapped(run, exc):
    llm, _ = make(Scripted(exc, answer()))
    with pytest.raises(type(exc)):
        await run(llm, request())


# ---- exception wrapping ----


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (TimeoutError("read timed out"), "timeout"),
        (ConnectionResetError("connection reset by peer"), "transient"),
        (OSError("network is unreachable"), "transient"),
    ],
)
async def test_timeouts_and_connection_errors_are_retried(run, error, kind):
    records: list[CallRecord] = []
    adapter = Scripted(error, answer())
    llm, clock = make(adapter, observe=records.append)
    await run(llm, request())
    assert adapter.calls == 2
    assert clock.waits == [1.0]
    [retried] = records[0].retried
    assert retried.kind == kind
    assert retried.__cause__ is error


@pytest.mark.parametrize(
    ("error", "kind"),
    [(TimeoutError("read timed out"), "timeout"), (ConnectionError("reset"), "transient")],
)
async def test_wrapped_errors_keep_their_cause(run, error, kind):
    llm, _ = make(Scripted(error), RetrySettings(max_retries=0))
    with pytest.raises(LLMFailure) as caught:
        await run(llm, request())
    assert caught.value.kind == kind
    assert caught.value.__cause__ is error


@pytest.mark.parametrize("error", [ValueError("unexpected SDK payload"), KeyError("choices")])
async def test_other_exceptions_become_bad_request_and_are_not_retried(run, caplog, error):
    adapter = Scripted(error, answer())
    llm, clock = make(adapter)
    with pytest.raises(LLMFailure) as caught:
        await run(llm, request())
    assert caught.value.kind == "bad_request"
    assert caught.value.__cause__ is error
    assert type(error).__name__ in caught.value.message
    assert adapter.calls == 1
    assert clock.waits == []
    assert "unexpected exception during a model call" in caplog.text
    assert type(error).__name__ in caplog.text  # logged with its traceback


async def test_a_non_response_from_the_adapter_is_a_failure(run):
    records: list[CallRecord] = []
    adapter = Scripted({"text": "ok"}, answer())
    llm, clock = make(adapter, observe=records.append)
    with pytest.raises(LLMFailure) as caught:
        await run(llm, request())
    assert caught.value.kind == "bad_request"
    assert "dict" in caught.value.message
    assert adapter.calls == 1
    assert clock.waits == []
    assert records[0].failure is caught.value


async def test_errors_while_preparing_the_request_are_wrapped_and_observed(run, monkeypatch):
    error = RuntimeError("history rule bug")

    def broken(*args):
        raise error

    monkeypatch.setattr("nooa.llm.llm.apply_history_rule", broken)
    records: list[CallRecord] = []
    adapter = Scripted(answer())
    llm, _ = make(adapter, observe=records.append)
    req = request()
    with pytest.raises(LLMFailure) as caught:
        await run(llm, req)
    assert caught.value.kind == "bad_request"
    assert caught.value.__cause__ is error
    assert adapter.calls == 0
    [record] = records
    assert record.failure is caught.value
    assert record.request is req
    assert record.attempts == 0


async def test_errors_while_checking_the_response_are_wrapped_and_not_retried(run):
    class BrokenScope(Scripted):
        """Tagging the output reads ``replay_scope``; make that fail after the first send."""

        @property
        def replay_scope(self):
            if self.calls:
                raise RuntimeError("scope lookup failed")
            return SCOPE

        @replay_scope.setter
        def replay_scope(self, value):
            pass

    untagged = LLMResponse(
        output=Output(parts=(Text(text="ok"),)), finish_reason="stop", model_name="m"
    )
    records: list[CallRecord] = []
    adapter = BrokenScope(untagged, answer())
    llm, clock = make(adapter, observe=records.append)
    with pytest.raises(LLMFailure) as caught:
        await run(llm, request())
    assert caught.value.kind == "bad_request"
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert adapter.calls == 1
    assert clock.waits == []
    assert records[0].failure is caught.value


# ---- observation ----


async def test_observe_gets_one_record_per_successful_call(run):
    records: list[CallRecord] = []
    response = answer()
    llm, _ = make(Scripted(LLMFailure("transient", "x"), response), observe=records.append)
    req = request()
    await run(llm, req)
    [record] = records
    assert record.response is response
    assert record.response.usage == LLMUsage(input_tokens=5, output_tokens=1)
    assert record.failure is None
    assert record.attempts == 2
    assert [f.kind for f in record.retried] == ["transient"]
    assert record.duration_s >= 0
    assert record.request == req
    assert record.request is not req


async def test_observe_gets_failures_too(run):
    records: list[CallRecord] = []
    failure = LLMFailure("auth", "bad key")
    llm, _ = make(Scripted(failure), observe=records.append)
    with pytest.raises(LLMFailure):
        await run(llm, request())
    [record] = records
    assert record.failure is failure
    assert record.response is None
    assert record.attempts == 1
    assert record.retried == ()


async def test_observe_sees_request_check_failures(run):
    records: list[CallRecord] = []
    llm, _ = make(Scripted(capabilities=Capabilities()), observe=records.append)
    with pytest.raises(LLMFailure):
        await run(llm, request(tools=[lookup()]))
    [record] = records
    assert record.failure.kind == "bad_request"
    assert record.attempts == 0


async def test_observe_errors_do_not_change_the_result(run, caplog):
    def broken(record):
        raise RuntimeError("metrics backend down")

    response = answer()
    llm, _ = make(Scripted(response), observe=broken)
    assert await run(llm, request()) is response
    assert "observe hook failed" in caplog.text


# ---- replay scope ----


async def test_a_tagged_output_is_returned_as_the_adapter_built_it(run):
    response = answer()
    llm, _ = make(Scripted(response))
    assert await run(llm, request()) is response


async def test_an_untagged_output_gets_the_adapter_replay_scope(run):
    untagged = LLMResponse(
        output=Output(parts=(Text(text="ok"),)),
        raw_response={"id": "r1"},
        finish_reason="stop",
        model_name="m",
    )
    records: list[CallRecord] = []
    llm, _ = make(Scripted(untagged), observe=records.append)
    response = await run(llm, request())
    assert response.output.replay_scope == SCOPE
    assert response.output.parts == untagged.output.parts
    assert response.raw_response == {"id": "r1"}
    assert untagged.output.replay_scope is None
    assert records[0].response is response


# ---- sync and async share the rules ----


async def test_sync_and_async_send_the_same_request():
    class Both(Scripted):
        def __init__(self):
            super().__init__(answer(), answer(), capabilities=Capabilities())
            self.requests = []

        async def send(self, request):
            self.requests.append(request)
            return self._next()

        def send_sync(self, request):
            self.requests.append(request)
            return self._next()

    from nooa.media import Image

    img = Image.from_bytes(b"\x89PNG\r\n\x1a\n", media_type="image/png")
    req = LLMRequest(turns=[Input(parts=["see", img])])
    adapter = Both()
    llm = LLM(adapter)
    await llm.acall(req)
    llm.call(req)
    first, second = adapter.requests
    assert first == second
    assert first.turns[0].parts[1] == "[image not shown: this model can't see images]"
