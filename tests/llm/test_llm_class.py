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
    ConcurrencyLimiter,
    Input,
    LLMAuthError,
    LLMBadRequest,
    LLMConfigError,
    LLMContextExceeded,
    LLMFailure,
    LLMMediaLimit,
    LLMMediaRejected,
    LLMOutputLimit,
    LLMRateLimited,
    LLMRequest,
    LLMResponse,
    LLMTimeout,
    LLMTransient,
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
    llm = LLM(
        adapter,
        model="m",
        retry=retry,
        observe=observe,
        sleep=clock.sleep,
        sleep_sync=clock.sleep_sync,
    )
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
    assert public == {"model", "max_output_tokens", "capabilities", "acall", "call"}
    adapter = Scripted()
    assert LLM(adapter, model="m").capabilities is adapter.capabilities


def test_model_is_the_read_only_provider_model_id():
    llm = LLM(Scripted(), model="gpt-5-2025-08")
    assert llm.model == "gpt-5-2025-08"
    with pytest.raises(AttributeError):
        llm.model = "other"  # type: ignore[misc]


def test_max_output_tokens_is_the_read_only_reply_ceiling():
    assert LLM(Scripted(), model="m").max_output_tokens is None
    llm = LLM(Scripted(), model="m", max_output_tokens=4096)
    assert llm.max_output_tokens == 4096
    with pytest.raises(AttributeError):
        llm.max_output_tokens = 1  # type: ignore[misc]


@pytest.mark.parametrize("bad", [0, -1])
def test_max_output_tokens_must_be_positive(bad):
    with pytest.raises(ValueError, match="max_output_tokens"):
        LLM(Scripted(), model="m", max_output_tokens=bad)


def test_a_limiter_needs_a_key():
    with pytest.raises(ValueError, match="limiter_key"):
        LLM(Scripted(), model="m", limiter=ConcurrencyLimiter(1))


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
    assert type(caught.value) is LLMBadRequest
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


@pytest.mark.parametrize("cls", [LLMTransient, LLMTimeout])
async def test_retryable_failures_back_off_exponentially(run, cls):
    adapter = Scripted(*[cls("x")] * 3, answer())
    llm, clock = make(adapter)
    assert (await run(llm, request())).output.parts[0].text == "ok"
    assert adapter.calls == 4
    assert clock.waits == [1.0, 2.0, 4.0]


async def test_retries_are_bounded(run):
    adapter = Scripted(*[LLMTransient(f"try {n}") for n in range(10)])
    llm, clock = make(adapter, RetrySettings(jitter=0.0, max_retries=2))
    with pytest.raises(LLMFailure) as caught:
        await run(llm, request())
    assert caught.value.message == "try 2"
    assert adapter.calls == 3
    assert len(clock.waits) == 2


async def test_rate_limits_get_more_and_slower_retries(run):
    settings = RetrySettings(jitter=0.0, max_retries=1, rate_limit_extra_retries=1)
    adapter = Scripted(*[LLMRateLimited("slow down")] * 5)
    llm, clock = make(adapter, settings)
    with pytest.raises(LLMFailure):
        await run(llm, request())
    assert adapter.calls == 3
    assert clock.waits == [3.0, 9.0]


async def test_rate_limits_and_other_failures_are_counted_apart(run):
    settings = RetrySettings(jitter=0.0, max_retries=2, rate_limit_extra_retries=1)
    script = [
        LLMRateLimited("r1"),
        LLMTransient("t1"),
        LLMRateLimited("r2"),
        LLMTimeout("t2"),
        LLMRateLimited("r3"),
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
        LLMTransient("t1"),
        LLMRateLimited("r1"),
        LLMTimeout("t2"),
        LLMTransient("t3"),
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
        LLMTransient("t1"),
        *[LLMRateLimited(f"r{n}") for n in range(1, 5)],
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
    adapter = Scripted(*[LLMTransient("x")] * 3, answer())
    llm, clock = make(adapter, settings)
    await run(llm, request())
    assert clock.waits == [10.0, 15.0, 15.0]


async def test_jitter_stays_within_bounds(run):
    settings = RetrySettings(jitter=0.5, max_retries=20, base_delay=4, exponential_base=1)
    adapter = Scripted(*[LLMTransient("x")] * 20, answer())
    llm, clock = make(adapter, settings)
    await run(llm, request())
    assert all(2.0 <= wait <= 6.0 for wait in clock.waits)
    assert len(set(clock.waits)) > 1


async def test_retry_after_is_honoured(run):
    adapter = Scripted(LLMRateLimited("x", retry_after=7.5), answer())
    llm, clock = make(adapter)
    await run(llm, request())
    assert clock.waits == [7.5]


async def test_retry_after_above_max_delay_is_raised(run):
    failure = LLMRateLimited("x", retry_after=3600)
    adapter = Scripted(failure, answer())
    llm, clock = make(adapter)
    with pytest.raises(LLMFailure) as caught:
        await run(llm, request())
    assert caught.value is failure
    assert clock.waits == []


@pytest.mark.parametrize(
    "cls",
    [
        LLMContextExceeded,
        LLMMediaLimit,
        LLMMediaRejected,
        LLMOutputLimit,
        LLMBadRequest,
        LLMAuthError,
        LLMConfigError,
    ],
)
async def test_other_failures_are_never_retried(run, cls):
    failure = cls("no")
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
    adapter = Scripted(LLMTransient("x"), answer())
    llm = LLM(adapter, model="m", sleep=hang.sleep)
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
    ("error", "cls"),
    [
        (TimeoutError("read timed out"), LLMTimeout),
        (ConnectionResetError("connection reset by peer"), LLMTransient),
        (OSError("network is unreachable"), LLMTransient),
    ],
)
async def test_timeouts_and_connection_errors_are_retried(run, error, cls):
    records: list[CallRecord] = []
    adapter = Scripted(error, answer())
    llm, clock = make(adapter, observe=records.append)
    await run(llm, request())
    assert adapter.calls == 2
    assert clock.waits == [1.0]
    [retried] = records[0].retried
    assert type(retried) is cls
    assert retried.__cause__ is error


@pytest.mark.parametrize(
    ("error", "cls"),
    [(TimeoutError("read timed out"), LLMTimeout), (ConnectionError("reset"), LLMTransient)],
)
async def test_wrapped_errors_keep_their_cause(run, error, cls):
    llm, _ = make(Scripted(error), RetrySettings(max_retries=0))
    with pytest.raises(LLMFailure) as caught:
        await run(llm, request())
    assert type(caught.value) is cls
    assert caught.value.__cause__ is error


@pytest.mark.parametrize("error", [ValueError("unexpected SDK payload"), KeyError("choices")])
async def test_other_exceptions_become_bad_request_and_are_not_retried(run, caplog, error):
    adapter = Scripted(error, answer())
    llm, clock = make(adapter)
    with pytest.raises(LLMFailure) as caught:
        await run(llm, request())
    assert type(caught.value) is LLMBadRequest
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
    assert type(caught.value) is LLMBadRequest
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
    assert type(caught.value) is LLMBadRequest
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
    assert type(caught.value) is LLMBadRequest
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert adapter.calls == 1
    assert clock.waits == []
    assert records[0].failure is caught.value


# ---- observation ----


async def test_observe_gets_one_record_per_successful_call(run):
    records: list[CallRecord] = []
    response = answer()
    llm, _ = make(Scripted(LLMTransient("x"), response), observe=records.append)
    req = request()
    await run(llm, req)
    [record] = records
    assert record.model == "m"
    assert record.response is response
    assert record.response.usage == LLMUsage(input_tokens=5, output_tokens=1)
    assert record.failure is None
    assert record.attempts == 2
    assert [type(f) for f in record.retried] == [LLMTransient]
    assert record.duration_s >= 0
    assert record.request == req
    assert record.request is not req


async def test_observe_gets_failures_too(run):
    records: list[CallRecord] = []
    failure = LLMAuthError("bad key")
    llm, _ = make(Scripted(failure), observe=records.append)
    with pytest.raises(LLMFailure):
        await run(llm, request())
    [record] = records
    assert record.model == "m"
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
    assert type(record.failure) is LLMBadRequest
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
    llm = LLM(adapter, model="m")
    await llm.acall(req)
    llm.call(req)
    first, second = adapter.requests
    assert first == second
    assert first.turns[0].parts[1] == "[image not shown: this model can't see images]"
