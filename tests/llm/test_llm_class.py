# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The LLM class: request checks, retries, exception wrapping, sync/async parity."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel

from nooa.llm import (
    LLM,
    AuthError,
    BadRequest,
    CallTimeout,
    Capabilities,
    ConcurrencyLimiter,
    ConfigError,
    ContextExceeded,
    Input,
    InvalidOutput,
    LLMAdapter,
    LLMAdapterBase,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    MediaLimit,
    MediaRejected,
    ModelError,
    Output,
    OutputLimit,
    RateLimited,
    Refused,
    RetrySettings,
    Text,
    Tool,
    ToolCall,
    Transient,
)
from nooa.llm.llm import public_endpoint

TOOLS = Capabilities(tools=True)
NO_JITTER = RetrySettings(jitter=0.0)


def answer() -> LLMResponse:
    return LLMResponse(
        output=Output(parts=(Text(text="ok"),)),
        usage=LLMUsage(input_tokens=5, output_tokens=1),
        model_name="m",
    )


def request(**kwargs) -> LLMRequest:
    return LLMRequest(turns=[Input(parts=["hi"])], **kwargs)


def lookup() -> Tool:
    class Args(BaseModel):
        q: str

    return Tool(name="lookup", description="Look up", parameters_model=Args)


class Scripted(LLMAdapterBase):
    """Adapter that plays a script: each item is a response to return or an exception to raise."""

    def __init__(
        self, *script, capabilities: Capabilities = TOOLS, max_output_tokens: int | None = None
    ) -> None:
        self.capabilities = capabilities
        self.max_output_tokens = max_output_tokens
        self.script = list(script)
        self.calls = 0

    def _next(self) -> LLMResponse:
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def asend(self, request: LLMRequest) -> LLMResponse:
        return self._next()

    def send(self, request: LLMRequest) -> LLMResponse:
        return self._next()


class Clock:
    """Fake sleeps that record the waits."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)

    def sleep_sync(self, seconds: float) -> None:
        self.waits.append(seconds)


def make(adapter: LLMAdapter, retry: RetrySettings = NO_JITTER) -> tuple[LLM, Clock]:
    clock = Clock()
    llm = LLM(
        adapter,
        model="m",
        retry=retry,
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
    assert public == {
        "model",
        "max_output_tokens",
        "reasoning_level",
        "capabilities",
        "acall",
        "call",
        "estimate_tokens",
    }
    adapter = Scripted()
    assert LLM(adapter, model="m").capabilities is adapter.capabilities


def test_model_is_the_read_only_provider_model_id():
    llm = LLM(Scripted(), model="gpt-5-2025-08")
    assert llm.model == "gpt-5-2025-08"
    with pytest.raises(AttributeError):
        llm.model = "other"  # type: ignore[misc]


def test_max_output_tokens_is_the_read_only_ceiling_the_adapter_sends():
    assert LLM(Scripted(), model="m").max_output_tokens is None
    llm = LLM(Scripted(max_output_tokens=4096), model="m")
    assert llm.max_output_tokens == 4096
    with pytest.raises(AttributeError):
        llm.max_output_tokens = 1  # type: ignore[misc]


def test_reasoning_level_is_the_read_only_loaded_level():
    assert LLM(Scripted(), model="m").reasoning_level is None
    llm = LLM(Scripted(), model="m", reasoning_level="high")
    assert llm.reasoning_level == "high"
    with pytest.raises(AttributeError):
        llm.reasoning_level = "low"  # type: ignore[misc]


def test_a_limiter_needs_a_key():
    with pytest.raises(ValueError, match="limiter_key"):
        LLM(Scripted(), model="m", limiter=ConcurrencyLimiter(1))


async def test_returns_the_adapter_response(run):
    response = answer()
    llm, clock = make(Scripted(response))
    returned = await run(llm, request())
    assert returned.output.parts == response.output.parts
    assert (returned.usage, returned.model_name) == (response.usage, response.model_name)
    assert clock.waits == []


# ---- request checks ----


async def test_tools_on_a_model_without_tools_fail_before_sending(run):
    adapter = Scripted(answer(), capabilities=Capabilities())
    llm, _ = make(adapter)
    with pytest.raises(ModelError) as caught:
        await run(llm, request(tools=[lookup()]))
    assert type(caught.value) is BadRequest
    assert "lookup" in caught.value.message
    assert adapter.calls == 0


async def test_tools_are_sent_to_a_model_with_tools(run):
    adapter = Scripted(answer())
    llm, _ = make(adapter)
    await run(llm, request(tools=[lookup()]))
    assert adapter.calls == 1


async def test_output_type_needs_no_capability(run):
    class Answer(BaseModel):
        x: int

    adapter = Scripted(answer(), capabilities=Capabilities())
    llm, _ = make(adapter)
    await run(llm, request(output_type=Answer))
    assert adapter.calls == 1


# ---- tool_use="must_not" ----


def _reply(*parts, parsed=None) -> LLMResponse:
    return LLMResponse(output=Output(parts=parts), parsed=parsed, model_name="m")


def _call(name: str = "lookup") -> ToolCall:
    return ToolCall(id="call_1", name=name, arguments='{"q": "x"}')


async def test_must_not_removes_tool_calls_the_model_made_anyway(run):
    llm, _ = make(Scripted(_reply(Text(text="ok"), _call())))
    returned = await run(llm, request(tools=[lookup()], tool_use="must_not"))
    assert returned.output.parts == (Text(text="ok"),)


async def test_must_not_parses_the_text_left_for_the_output_type(run):
    class Answer(BaseModel):
        x: int

    llm, _ = make(Scripted(_reply(Text(text='{"x": 1}'), _call())))
    returned = await run(llm, request(tools=[lookup()], tool_use="must_not", output_type=Answer))
    assert returned.parsed == Answer(x=1)


async def test_must_not_text_that_does_not_fit_is_invalid_output_with_the_reply(run):
    class Answer(BaseModel):
        x: int

    adapter = Scripted(_reply(Text(text='{"y": 1}'), _call()), answer())
    llm, clock = make(adapter)
    with pytest.raises(InvalidOutput) as caught:
        await run(llm, request(tools=[lookup()], tool_use="must_not", output_type=Answer))
    partial = caught.value.partial
    assert partial is not None and partial.output.parts == (Text(text='{"y": 1}'),)
    assert partial.output.replay_scope and caught.value.validation_error
    assert (adapter.calls, clock.waits) == (1, [])


async def test_must_not_with_only_tool_calls_is_a_bad_request_not_retried(run):
    adapter = Scripted(_reply(_call("lookup")), answer())
    llm, clock = make(adapter)
    with pytest.raises(ModelError) as caught:
        await run(llm, request(tools=[lookup()], tool_use="must_not"))
    assert type(caught.value) is BadRequest
    assert "must_not" in caught.value.message and "lookup" in caught.value.message
    assert (adapter.calls, clock.waits) == (1, [])


async def test_must_not_keeps_a_media_answer(run):
    from nooa.media import Image

    image = Image.from_bytes(b"\x89PNG\r\n\x1a\n", media_type="image/png")
    llm, _ = make(Scripted(_reply(image, _call())))
    returned = await run(llm, request(tools=[lookup()], tool_use="must_not"))
    assert returned.output.parts == (image,)


async def test_must_not_with_only_reasoning_left_is_a_bad_request(run):
    from nooa.llm import Reasoning

    llm, _ = make(Scripted(_reply(Reasoning(text="think"), _call())))
    with pytest.raises(ModelError) as caught:
        await run(llm, request(tools=[lookup()], tool_use="must_not"))
    assert type(caught.value) is BadRequest


@pytest.mark.parametrize("failure", [OutputLimit, Refused])
async def test_must_not_removes_tool_calls_from_a_partial_response(run, failure):
    partial = _reply(Text(text="part"), _call())
    llm, _ = make(Scripted(failure("cut", partial=partial)))
    with pytest.raises(failure) as caught:
        await run(llm, request(tools=[lookup()], tool_use="must_not"))
    assert caught.value.partial.output.parts == (Text(text="part"),)
    only_calls = _reply(_call())
    llm, _ = make(Scripted(failure("cut", partial=only_calls)))
    with pytest.raises(failure) as caught:  # no part left: still the same failure
        await run(llm, request(tools=[lookup()], tool_use="must_not"))
    assert caught.value.partial.output.parts == ()
    llm, _ = make(Scripted(failure("cut", partial=partial)))
    with pytest.raises(failure) as caught:  # tools allowed: the partial keeps its calls
        await run(llm, request(tools=[lookup()]))
    assert caught.value.partial.output.parts == partial.output.parts


async def test_may_keeps_tool_calls(run):
    reply = _reply(_call())
    llm, _ = make(Scripted(reply))
    returned = await run(llm, request(tools=[lookup()]))
    assert returned.output.parts == reply.output.parts


async def test_must_not_without_tools_is_allowed(run):
    adapter = Scripted(answer())
    llm, _ = make(adapter)
    returned = await run(llm, request(tool_use="must_not"))
    assert returned.output.parts == answer().output.parts and adapter.calls == 1


# ---- retries ----


@pytest.mark.parametrize("cls", [Transient, CallTimeout])
async def test_retryable_failures_back_off_exponentially(run, cls):
    adapter = Scripted(*[cls("x")] * 3, answer())
    llm, clock = make(adapter)
    assert (await run(llm, request())).output.parts[0].text == "ok"
    assert adapter.calls == 4
    assert clock.waits == [1.0, 2.0, 4.0]


async def test_retries_are_bounded(run):
    adapter = Scripted(*[Transient(f"try {n}") for n in range(10)])
    llm, clock = make(adapter, RetrySettings(jitter=0.0, max_retries=2))
    with pytest.raises(ModelError) as caught:
        await run(llm, request())
    assert caught.value.message == "try 2"
    assert adapter.calls == 3
    assert len(clock.waits) == 2


async def test_rate_limits_get_more_and_slower_retries(run):
    settings = RetrySettings(jitter=0.0, max_retries=1, rate_limit_extra_retries=1)
    adapter = Scripted(*[RateLimited("slow down")] * 5)
    llm, clock = make(adapter, settings)
    with pytest.raises(ModelError):
        await run(llm, request())
    assert adapter.calls == 3
    assert clock.waits == [3.0, 9.0]


async def test_rate_limits_and_other_failures_are_counted_apart(run):
    settings = RetrySettings(jitter=0.0, max_retries=2, rate_limit_extra_retries=1)
    script = [
        RateLimited("r1"),
        Transient("t1"),
        RateLimited("r2"),
        CallTimeout("t2"),
        RateLimited("r3"),
        answer(),
    ]
    adapter = Scripted(*script)
    llm, clock = make(adapter, settings)
    await run(llm, request())
    assert adapter.calls == 6
    # each group backs off on its own counter
    assert clock.waits == [3.0, 1.0, 9.0, 2.0, 27.0]


async def test_transient_and_timeout_share_max_retries(run):
    settings = RetrySettings(jitter=0.0, max_retries=2, rate_limit_extra_retries=5)
    script = [
        Transient("t1"),
        RateLimited("r1"),
        CallTimeout("t2"),
        Transient("t3"),
        answer(),
    ]
    adapter = Scripted(*script)
    llm, clock = make(adapter, settings)
    with pytest.raises(ModelError) as caught:
        await run(llm, request())
    assert caught.value.message == "t3"
    assert adapter.calls == 4
    assert clock.waits == [1.0, 3.0, 2.0]


async def test_rate_limit_cap_is_max_retries_plus_extra(run):
    settings = RetrySettings(jitter=0.0, max_retries=1, rate_limit_extra_retries=2)
    script = [
        Transient("t1"),
        *[RateLimited(f"r{n}") for n in range(1, 5)],
    ]
    adapter = Scripted(*script)
    llm, clock = make(adapter, settings)
    with pytest.raises(ModelError) as caught:
        await run(llm, request())
    assert caught.value.message == "r4"
    assert adapter.calls == 5
    assert clock.waits == [1.0, 3.0, 9.0, 27.0]


async def test_delay_is_capped(run):
    settings = RetrySettings(jitter=0.0, max_retries=3, base_delay=10, max_delay=15)
    adapter = Scripted(*[Transient("x")] * 3, answer())
    llm, clock = make(adapter, settings)
    await run(llm, request())
    assert clock.waits == [10.0, 15.0, 15.0]


async def test_jitter_stays_within_bounds(run):
    settings = RetrySettings(jitter=0.5, max_retries=20, base_delay=4, exponential_base=1)
    adapter = Scripted(*[Transient("x")] * 20, answer())
    llm, clock = make(adapter, settings)
    await run(llm, request())
    assert all(2.0 <= wait <= 6.0 for wait in clock.waits)
    assert len(set(clock.waits)) > 1


async def test_retry_after_is_honoured(run):
    adapter = Scripted(RateLimited("x", retry_after=7.5), answer())
    llm, clock = make(adapter)
    await run(llm, request())
    assert clock.waits == [7.5]


async def test_retry_after_above_max_delay_is_raised(run):
    failure = RateLimited("x", retry_after=3600)
    adapter = Scripted(failure, answer())
    llm, clock = make(adapter)
    with pytest.raises(ModelError) as caught:
        await run(llm, request())
    assert caught.value is failure
    assert clock.waits == []


@pytest.mark.parametrize(
    "cls",
    [
        ContextExceeded,
        MediaLimit,
        MediaRejected,
        OutputLimit,
        Refused,
        InvalidOutput,
        BadRequest,
        AuthError,
        ConfigError,
    ],
)
async def test_other_failures_are_never_retried(run, cls):
    failure = cls("no")
    adapter = Scripted(failure, answer())
    llm, clock = make(adapter)
    with pytest.raises(ModelError) as caught:
        await run(llm, request())
    assert caught.value is failure
    assert adapter.calls == 1
    assert clock.waits == []


async def test_cancellation_propagates_at_once():
    adapter = Scripted(asyncio.CancelledError(), answer())
    llm, clock = make(adapter)
    with pytest.raises(asyncio.CancelledError):
        await llm.acall(request())
    assert adapter.calls == 1
    assert clock.waits == []


async def test_cancellation_during_a_retry_wait_propagates():
    class Hang:
        def __init__(self):
            self.started = asyncio.Event()

        async def sleep(self, seconds):
            self.started.set()
            await asyncio.Event().wait()

    hang = Hang()
    adapter = Scripted(Transient("x"), answer())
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
        (TimeoutError("read timed out"), CallTimeout),
        (ConnectionResetError("connection reset by peer"), Transient),
        (OSError("network is unreachable"), Transient),
    ],
)
async def test_timeouts_and_connection_errors_are_retried(run, error, cls):
    adapter = Scripted(error, answer())
    llm, clock = make(adapter)
    await run(llm, request())
    assert adapter.calls == 2
    assert clock.waits == [1.0]


@pytest.mark.parametrize(
    ("error", "cls"),
    [(TimeoutError("read timed out"), CallTimeout), (ConnectionError("reset"), Transient)],
)
async def test_wrapped_errors_keep_their_cause(run, error, cls):
    llm, _ = make(Scripted(error), RetrySettings(max_retries=0))
    with pytest.raises(ModelError) as caught:
        await run(llm, request())
    assert type(caught.value) is cls
    assert caught.value.__cause__ is error


@pytest.mark.parametrize("error", [ValueError("unexpected SDK payload"), KeyError("choices")])
async def test_other_exceptions_become_bad_request_and_are_not_retried(run, caplog, error):
    adapter = Scripted(error, answer())
    llm, clock = make(adapter)
    with pytest.raises(ModelError) as caught:
        await run(llm, request())
    assert type(caught.value) is BadRequest
    assert caught.value.__cause__ is error
    assert type(error).__name__ in caught.value.message
    assert adapter.calls == 1
    assert clock.waits == []
    assert "unexpected exception during a model call" in caplog.text
    assert type(error).__name__ in caplog.text  # logged with its traceback


async def test_a_non_response_from_the_adapter_is_a_failure(run):
    adapter = Scripted({"text": "ok"}, answer())
    llm, clock = make(adapter)
    with pytest.raises(ModelError) as caught:
        await run(llm, request())
    assert type(caught.value) is BadRequest
    assert "dict" in caught.value.message
    assert adapter.calls == 1
    assert clock.waits == []


async def test_errors_while_preparing_the_request_are_wrapped(run, monkeypatch):
    error = RuntimeError("history rule bug")

    def broken(*args):
        raise error

    monkeypatch.setattr("nooa.llm.llm.apply_history_rule", broken)
    adapter = Scripted(answer())
    llm, _ = make(adapter)
    with pytest.raises(ModelError) as caught:
        await run(llm, request())
    assert type(caught.value) is BadRequest
    assert caught.value.__cause__ is error
    assert adapter.calls == 0


# ---- replay scope ----


async def test_outputs_are_tagged_with_the_scope_of_adapter_endpoint_and_model(run):
    def scope(adapter: LLMAdapter, **kwargs) -> str | None:
        return LLM(adapter, **kwargs).call(request()).output.replay_scope

    class Other(Scripted):
        pass

    response = answer()
    tagged = await run(LLM(Scripted(response), model="m", endpoint="https://a"), request())
    assert tagged.output.parts == response.output.parts
    assert tagged.usage == response.usage
    same = scope(Scripted(answer()), model="m", endpoint="https://a")
    assert tagged.output.replay_scope == same
    others = {
        scope(Scripted(answer()), model="n", endpoint="https://a"),
        scope(Scripted(answer()), model="m", endpoint="https://b"),
        scope(Scripted(answer()), model="m"),
        scope(Other(answer()), model="m", endpoint="https://a"),
    }
    assert same not in others and len(others) == 4


def test_the_scope_holds_no_secret_of_the_endpoint():
    secret = "https://user:pass@gw.example:8443/v1/?key=sk-123&api-version=1#frag"
    scope = LLM(Scripted(answer()), model="m", endpoint=secret).call(request()).output.replay_scope
    assert scope is not None
    for leaked in ("user", "pass", "sk-123", "key=", "frag", "?", "@"):
        assert leaked not in scope
    assert "|https://gw.example:8443/v1/|m" in scope
    plain = LLM(Scripted(answer()), model="m", endpoint="https://gw.example:8443/v1/")
    assert plain.call(request()).output.replay_scope == scope


@pytest.mark.parametrize(
    ("endpoint", "public"),
    [
        (None, None),
        ("", ""),
        ("https://api.example/v1", "https://api.example/v1"),
        ("https://u:p@api.example/v1?key=s#f", "https://api.example/v1"),
        ("http://[::1]:8000/v1?token=t", "http://[::1]:8000/v1"),
        ("https://token@api.example", "https://api.example"),
    ],
)
def test_public_endpoint(endpoint, public):
    assert public_endpoint(endpoint) == public


async def test_the_scope_the_adapter_set_is_replaced(run):
    own = LLMResponse(output=Output(parts=(Text(text="ok"),), replay_scope="x"), model_name="m")
    llm, _ = make(Scripted(own))
    reference, _ = make(Scripted(answer()))
    assert (
        (await run(llm, request())).output.replay_scope
        == (await run(reference, request())).output.replay_scope
        != "x"
    )


async def test_the_partial_response_of_a_cut_off_reply_is_tagged(run):
    partial = answer()
    llm, _ = make(Scripted(OutputLimit("cut off", partial=partial)))
    reference, _ = make(Scripted(answer()))
    with pytest.raises(OutputLimit) as caught:
        await run(llm, request())
    scope = (await run(reference, request())).output.replay_scope
    assert caught.value.partial.output.replay_scope == scope


# ---- usage counting rule ----


def counted(**usage) -> LLMResponse:
    return LLMResponse(
        output=Output(parts=(Text(text="ok"),)), usage=LLMUsage(**usage), model_name="m"
    )


USAGE_WARNING = "breaks the LLMUsage counting rule"


async def test_usage_that_breaks_the_counting_rule_is_kept_and_warned_once(run, caplog):
    bad_cache = counted(input_tokens=10, cached_input_tokens=8, cache_write_input_tokens=5)
    bad_reasoning = counted(input_tokens=10, output_tokens=3, reasoning_tokens=7)
    llm, _ = make(Scripted(bad_cache, bad_reasoning))
    with caplog.at_level("WARNING", logger="nooa.llm.llm"):
        first = await run(llm, request())
        second = await run(llm, request())
    assert first.usage == bad_cache.usage  # counts unchanged
    assert second.usage == bad_reasoning.usage
    warnings = [r for r in caplog.records if USAGE_WARNING in r.getMessage()]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "model m" in message
    assert "cached_input_tokens + cache_write_input_tokens <= input_tokens" in message
    assert "8 + 5 > 10" in message


async def test_reasoning_above_output_is_warned(run, caplog):
    llm, _ = make(Scripted(counted(output_tokens=3, reasoning_tokens=7)))
    with caplog.at_level("WARNING", logger="nooa.llm.llm"):
        await run(llm, request())
    assert "reasoning_tokens <= output_tokens does not hold (7 > 3)" in caplog.text


async def test_a_known_cache_count_alone_above_input_is_warned(run, caplog):
    llm, _ = make(Scripted(counted(input_tokens=4, cached_input_tokens=6)))
    with caplog.at_level("WARNING", logger="nooa.llm.llm"):
        await run(llm, request())
    assert "6 + None > 4" in caplog.text


@pytest.mark.parametrize(
    "usage",
    [
        {"input_tokens": 10, "cached_input_tokens": 5, "cache_write_input_tokens": 5},
        {"output_tokens": 7, "reasoning_tokens": 7},
        {"cached_input_tokens": 8, "cache_write_input_tokens": 5},  # input unknown
        {"reasoning_tokens": 7},  # output unknown
        {"input_tokens": 1},
    ],
)
async def test_consistent_or_unknown_usage_is_not_warned(run, caplog, usage):
    llm, _ = make(Scripted(counted(**usage)))
    with caplog.at_level("WARNING", logger="nooa.llm.llm"):
        await run(llm, request())
    assert USAGE_WARNING not in caplog.text


async def test_a_reply_without_usage_is_not_warned(run, caplog):
    response = LLMResponse(output=Output(parts=(Text(text="ok"),)), model_name="m")
    llm, _ = make(Scripted(response))
    with caplog.at_level("WARNING", logger="nooa.llm.llm"):
        await run(llm, request())
    assert USAGE_WARNING not in caplog.text


# ---- sync and async share the rules ----


async def test_sync_and_async_send_the_same_request():
    class Both(Scripted):
        def __init__(self):
            super().__init__(answer(), answer(), capabilities=Capabilities())
            self.requests = []

        async def asend(self, request):
            self.requests.append(request)
            return self._next()

        def send(self, request):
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
    assert first.turns[0].parts[1] == (
        "[image/png not shown: this model doesn't take this media type]"
    )
