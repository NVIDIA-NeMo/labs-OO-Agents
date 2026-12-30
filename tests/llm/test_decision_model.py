# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DecisionModel class: request checks, retries, limiter, exception wrapping, sync/async."""

from __future__ import annotations

import asyncio
import base64
import logging
from dataclasses import replace

import httpx
import pytest

from nooa.decisions import media
from nooa.decisions.requests import (
    BooleanAnswer,
    BooleanQuestion,
    DecisionRequest,
    DecisionResponse,
)
from nooa.llm import (
    AuthError,
    BadRequest,
    CallTimeout,
    Capabilities,
    ConcurrencyLimiter,
    DecisionModel,
    MediaLimit,
    MediaRejected,
    MediaSupport,
    ModelError,
    RateLimited,
    Refused,
    RetrySettings,
    Transient,
)
from nooa.llm.adapters.systemone_decisions import (
    SystemOneDecisionsAdapter,
    SystemOneDecisionsSettings,
)
from nooa.media import Image
from tests.llm.contract.decision_suite import PNG, image_request

NOTHING = Capabilities()
NO_JITTER = RetrySettings(jitter=0.0)
IMAGES = Capabilities(media_input={"image/png": MediaSupport()})
ANSWER = DecisionResponse(answers={"result": BooleanAnswer(0.9)}, model="m")


def request() -> DecisionRequest:
    return DecisionRequest(state="state", questions={"result": BooleanQuestion("?")})


class Scripted:
    """A decision adapter that plays a script of answers and failures."""

    def __init__(self, *script, capabilities: Capabilities = NOTHING) -> None:
        self.script = list(script)
        self.capabilities = capabilities
        self.sent: list[DecisionRequest] = []

    def _next(self, request):
        self.sent.append(request)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def asend(self, request):
        return self._next(request)

    def send(self, request):
        return self._next(request)


class Clock:
    def __init__(self) -> None:
        self.waits: list[float] = []

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)

    def sleep_sync(self, seconds: float) -> None:
        self.waits.append(seconds)


def model(adapter, clock=None, **kwargs) -> DecisionModel:
    clock = clock or Clock()
    return DecisionModel(
        adapter,
        model="m",
        sleep=clock.sleep,
        sleep_sync=clock.sleep_sync,
        retry=kwargs.pop("retry", NO_JITTER),
        **kwargs,
    )


@pytest.fixture(params=["async", "sync"])
def run(request):
    def decide(decision_model: DecisionModel, decision_request: DecisionRequest):
        if request.param == "async":
            return asyncio.run(decision_model.adecide(decision_request))
        return decision_model.decide(decision_request)

    return decide


def test_model_and_capabilities():
    one = model(Scripted(capabilities=IMAGES))
    assert one.model == "m"
    assert one.capabilities is IMAGES


def test_a_decision_model_provides_probabilities():
    assert DecisionModel.provides_probabilities is True
    assert model(Scripted()).provides_probabilities is True

    class FromChat(DecisionModel):
        provides_probabilities = False

    assert FromChat.provides_probabilities is False
    assert DecisionModel.provides_probabilities is True


def test_a_limiter_needs_a_key():
    with pytest.raises(ValueError, match="limiter_key"):
        DecisionModel(Scripted(), model="m", limiter=ConcurrencyLimiter(1))


def test_answer_passes_through(run):
    adapter = Scripted(ANSWER)
    assert run(model(adapter), request()) is ANSWER
    assert adapter.sent == [request()]


@pytest.mark.parametrize(
    "failure",
    [RateLimited("slow down"), Transient("503"), CallTimeout("slow"), ConnectionError("reset")],
)
def test_retryable_failures_are_retried(run, failure):
    clock = Clock()
    adapter = Scripted(failure, ANSWER)
    assert run(model(adapter, clock), request()) is ANSWER
    assert len(adapter.sent) == 2 and len(clock.waits) == 1


def test_retry_after_is_waited_exactly(run):
    clock = Clock()
    run(model(Scripted(RateLimited("x", retry_after=4.5), ANSWER), clock), request())
    assert clock.waits == [4.5]


def test_changes_to_the_request_during_a_wait_are_not_sent(run):
    state = {"a": 1, "inputs": {}}
    questions = {"result": BooleanQuestion("?")}
    caller = DecisionRequest(state=state, questions=questions)

    class Changing(Clock):
        def change(self) -> None:
            state["a"] = 2
            state["inputs"]["late"] = "x"
            questions["late"] = BooleanQuestion("late?")

        async def sleep(self, seconds: float) -> None:
            self.change()

        def sleep_sync(self, seconds: float) -> None:
            self.change()

    adapter = Scripted(Transient("503"), ANSWER)
    assert run(model(adapter, Changing()), caller) is ANSWER
    first, second = adapter.sent
    assert first == second
    assert first.state == {"a": 1, "inputs": {}}
    assert list(first.questions) == ["result"]
    assert first.state is not state and first.questions is not questions


def test_backoff_follows_the_retry_settings(run):
    clock = Clock()
    settings = RetrySettings(jitter=0.0, max_retries=2, base_delay=1, exponential_base=3)
    adapter = Scripted(Transient("a"), Transient("b"), Transient("c"))
    with pytest.raises(Transient, match="c"):
        run(model(adapter, clock, retry=settings), request())
    assert clock.waits == [1, 3]
    assert len(adapter.sent) == 3


def test_rate_limits_get_extra_retries(run):
    clock = Clock()
    settings = RetrySettings(
        jitter=0.0, max_retries=0, rate_limit_extra_retries=2, rate_limit_base_delay=2
    )
    adapter = Scripted(RateLimited("1"), RateLimited("2"), ANSWER)
    assert run(model(adapter, clock, retry=settings), request()) is ANSWER
    assert clock.waits == [2, 6]


@pytest.mark.parametrize(
    "failure",
    [AuthError("no"), BadRequest("bad"), Refused("refused")],
)
def test_other_failures_are_not_retried(run, failure):
    adapter = Scripted(failure, ANSWER)
    with pytest.raises(type(failure)) as info:
        run(model(adapter), request())
    assert info.value is failure
    assert len(adapter.sent) == 1


def test_timeouts_and_os_errors_become_model_errors(run):
    settings = RetrySettings(max_retries=0)
    with pytest.raises(CallTimeout) as info:
        run(model(Scripted(TimeoutError("t")), retry=settings), request())
    assert isinstance(info.value.__cause__, TimeoutError)
    with pytest.raises(Transient):
        run(model(Scripted(OSError("o")), retry=settings), request())


def test_unexpected_exceptions_become_bad_request(run, caplog):
    adapter = Scripted(KeyError("oops"), ANSWER)
    with pytest.raises(BadRequest, match="unexpected KeyError") as info:
        run(model(adapter), request())
    assert isinstance(info.value.__cause__, KeyError)
    assert len(adapter.sent) == 1
    assert "unexpected exception during a model call" in caplog.text


def test_a_response_of_the_wrong_type_is_a_bad_request(run):
    with pytest.raises(BadRequest, match="not a DecisionResponse"):
        run(model(Scripted({"answers": {}})), request())


def test_a_request_of_the_wrong_type_is_a_bad_request(run):
    adapter = Scripted(ANSWER)
    with pytest.raises(BadRequest, match="expected a DecisionRequest"):
        run(model(adapter), {"state": "s"})
    assert adapter.sent == []


def test_limiter_holds_a_slot_per_attempt_and_cools_down_after_a_rate_limit():
    events: list[tuple] = []

    class Recording(ConcurrencyLimiter):
        def cool_down(self, key, seconds):
            events.append(("cool_down", key, seconds))
            super().cool_down(key, seconds)

        def slot(self, key):
            events.append(("slot", key))
            return super().slot(key)

    limiter = Recording(1, sleep=Clock().sleep)
    adapter = Scripted(RateLimited("x", retry_after=1.5), ANSWER)
    one = model(adapter, limiter=limiter, limiter_key="ep")
    assert asyncio.run(one.adecide(request())) is ANSWER
    assert events == [("slot", "ep"), ("cool_down", "ep", 1.5), ("slot", "ep")]


def test_blocking_decide_bypasses_the_limiter():
    class Refusing(ConcurrencyLimiter):
        def slot(self, key):
            raise AssertionError("blocking decide must not take a slot")

        def cool_down(self, key, seconds):
            raise AssertionError("blocking decide must not cool down")

    adapter = Scripted(RateLimited("x", retry_after=1), ANSWER)
    one = model(adapter, limiter=Refusing(1), limiter_key="ep")
    assert one.decide(request()) is ANSWER


def test_cancellation_is_not_wrapped():
    class Hanging(Scripted):
        async def asend(self, request):
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(model(Hanging()).adecide(request()))


# ---- request checks: no call is made ----


def test_images_need_image_capabilities(run):
    adapter = Scripted(ANSWER)
    with pytest.raises(BadRequest, match="can't take images"):
        run(model(adapter), image_request())
    assert adapter.sent == []


def test_images_of_listed_type_pass(run):
    adapter = Scripted(ANSWER, capabilities=IMAGES)
    assert run(model(adapter), image_request()) is ANSWER


def test_image_types_compare_like_the_history_rule(run):
    # image/jpg in the capabilities means image/jpeg, as in the LLM history rule.
    jpg = Capabilities(media_input={"IMAGE/JPG": MediaSupport()})
    image = Image.from_bytes(b"\xff\xd8\xffx", media_type="image/jpeg")
    adapter = Scripted(ANSWER, capabilities=jpg)
    assert run(model(adapter), image_request(image)) is ANSWER


@pytest.mark.parametrize(
    ("capabilities", "image", "match"),
    [
        (IMAGES, Image.from_bytes(b"\xff\xd8\xffx", media_type="image/jpeg"), "image/png"),
        (IMAGES, Image.from_url("https://host/a.png", media_type="image/png"), "inline only"),
        (
            Capabilities(media_input={"image/png": MediaSupport(inline=False, url=True)}),
            None,
            "URLs only",
        ),
    ],
)
def test_images_the_model_cant_take_are_rejected(run, capabilities, image, match):
    adapter = Scripted(ANSWER, capabilities=capabilities)
    with pytest.raises(MediaRejected, match=match):
        run(model(adapter), image_request(image))
    assert adapter.sent == []


def test_malformed_image_data_is_media_rejected(run):
    built = image_request()
    attachment = replace(built.attachments[0], image_url="data:image/png;base64,!")
    adapter = Scripted(ANSWER, capabilities=IMAGES)
    with pytest.raises(MediaRejected, match="base64"):
        run(model(adapter), replace(built, attachments=(attachment,)))
    assert adapter.sent == []


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"alias": "photo"}, "alias"),
        ({"detail": "ultra"}, "detail"),
        ({"input_names": ()}, "named input"),
    ],
)
def test_malformed_attachments_are_bad_requests(run, change, match):
    built = image_request()
    attachment = replace(built.attachments[0], **change)
    state = built.state
    if "alias" in change:
        state = {**state, "inputs": {"photo": "photo"}}
    adapter = Scripted(ANSWER, capabilities=IMAGES)
    with pytest.raises(ModelError, match=match) as info:
        run(model(adapter), replace(built, state=state, attachments=(attachment,)))
    assert type(info.value) is BadRequest
    assert adapter.sent == []


def test_duplicate_aliases_are_bad_requests(run):
    built = image_request()
    attachment = built.attachments[0]
    adapter = Scripted(ANSWER, capabilities=IMAGES)
    with pytest.raises(ModelError, match="unique") as info:
        run(model(adapter), replace(built, attachments=(attachment, attachment)))
    assert type(info.value) is BadRequest
    assert adapter.sent == []


def test_an_attachment_of_the_wrong_type_is_a_clear_bad_request(run, caplog):
    built = image_request()
    adapter = Scripted(ANSWER, capabilities=IMAGES)
    with caplog.at_level(logging.ERROR, logger="nooa.llm"):
        with pytest.raises(ModelError, match="DecisionAttachment images, got object") as info:
            run(model(adapter), replace(built, attachments=(object(),)))
    assert type(info.value) is BadRequest
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert adapter.sent == []


def test_remote_image_without_a_type_is_left_to_the_provider(run):
    urls = Capabilities(media_input={"image/png": MediaSupport(url=True)})
    adapter = Scripted(ANSWER, capabilities=urls)
    assert run(model(adapter), image_request(Image.from_url("https://host/photo"))) is ANSWER


def test_too_many_images_is_a_media_limit(run, monkeypatch):
    built = image_request()
    monkeypatch.setattr(media, "MAX_DECISION_IMAGES", 0)
    adapter = Scripted(ANSWER, capabilities=IMAGES)
    with pytest.raises(MediaLimit, match="at most 0"):
        run(model(adapter), built)
    assert adapter.sent == []


def test_an_image_too_large_is_a_media_limit(run, monkeypatch):
    built = image_request()
    monkeypatch.setattr(media, "MAX_DECISION_IMAGE_BYTES", len(PNG) - 1)
    with pytest.raises(MediaLimit, match="larger than"):
        run(model(Scripted(ANSWER, capabilities=IMAGES)), built)
    monkeypatch.setattr(media, "MAX_DECISION_IMAGE_BYTES", len(PNG))
    assert run(model(Scripted(ANSWER, capabilities=IMAGES)), built) is ANSWER


def test_images_too_large_in_total_are_a_media_limit(run, monkeypatch):
    built = image_request()
    monkeypatch.setattr(media, "MAX_DECISION_TOTAL_IMAGE_BYTES", len(PNG) - 1)
    with pytest.raises(MediaLimit, match="in total"):
        run(model(Scripted(ANSWER, capabilities=IMAGES)), built)


def test_size_check_counts_decoded_bytes(monkeypatch):
    from nooa.llm.decision_model import check_decision_images

    data = b"x" * 10  # base64 with padding
    url = "data:image/png;base64," + base64.b64encode(data).decode()
    assert url.endswith("=")
    built = image_request()
    one = replace(built, attachments=(replace(built.attachments[0], image_url=url),))
    support = Capabilities(media_input={"image/png": MediaSupport()})
    monkeypatch.setattr(media, "MAX_DECISION_IMAGE_BYTES", 9)
    with pytest.raises(MediaLimit):
        check_decision_images(one, support)
    monkeypatch.setattr(media, "MAX_DECISION_IMAGE_BYTES", 10)
    monkeypatch.setattr(media, "MAX_DECISION_TOTAL_IMAGE_BYTES", 10)
    check_decision_images(one, support)


@pytest.mark.parametrize(
    "state",
    [
        {"inputs": {"not_photo": "<decision-image-0>"}},
        {"inputs": {"photo": "<decision-image-0> trailing"}},
        {"inputs": {"photo": "<decision-image-0>", "extra": "<decision-image-0>"}},
        ["<decision-image-0>"],
        "missing",
    ],
)
def test_images_must_be_named_by_their_alias_in_state_inputs(run, state):
    adapter = Scripted(ANSWER, capabilities=IMAGES)
    with pytest.raises(BadRequest, match="state"):
        run(model(adapter), replace(image_request(), state=state))
    assert adapter.sent == []


def test_a_state_that_is_not_json_is_a_bad_request(run):
    adapter = Scripted(ANSWER)
    bad = replace(request(), state={"nested": Image.from_bytes(PNG, media_type="image/png")})
    with pytest.raises(BadRequest, match="not JSON"):
        run(model(adapter), bad)
    assert adapter.sent == []


# ---- with a real adapter over HTTP ----


def test_multipart_retry_sends_the_image_again(run):
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"answers": {"result": {"noul": 0.9}}})

    transport = httpx.MockTransport(handler)
    adapter = SystemOneDecisionsAdapter(
        SystemOneDecisionsSettings(
            model="m",
            endpoint="https://decision.example/decisions",
            image_transport="typesafe_multipart",
            typesafe_danger_zone_images=True,
        ),
        Capabilities(media_input={"image/png": MediaSupport(), "image/jpeg": MediaSupport()}),
        http_client=httpx.AsyncClient(transport=transport),
        sync_http_client=httpx.Client(transport=transport),
    )
    response = run(model(adapter), image_request())
    assert response.answers["result"] == BooleanAnswer(0.9)
    assert len(seen) == 2
    for sent in seen:
        assert PNG in sent.content and b'name="request"' in sent.content
        assert sent.headers["content-length"] == str(len(sent.content))


def test_errors_from_a_real_adapter_are_model_errors(run):
    transport = httpx.MockTransport(lambda request: httpx.Response(401))
    adapter = SystemOneDecisionsAdapter(
        SystemOneDecisionsSettings(model="m", endpoint="https://decision.example/decisions"),
        Capabilities(),
        http_client=httpx.AsyncClient(transport=transport),
        sync_http_client=httpx.Client(transport=transport),
    )
    with pytest.raises(ModelError) as info:
        run(model(adapter), request())
    assert type(info.value) is AuthError
    assert "HTTP 401" in info.value.message


def test_a_decision_model_is_a_decision_client_for_the_runtime():
    from nooa.decisions.resolution import is_decision_model

    assert is_decision_model(model(Scripted(ANSWER)))


def test_a_native_decision_reply_is_counted_in_the_active_counters(run):
    from nooa.llm import counting_usage

    answer = replace(ANSWER, usage={"input_tokens": 120, "output_tokens": 0, "total_tokens": 120})
    with counting_usage() as outer:
        run(model(Scripted(answer)), request())
        with counting_usage() as inner:
            run(model(Scripted(answer)), request())
    assert inner.as_dict() == {"input_tokens": 120, "output_tokens": 0}
    assert outer.as_dict() == {"input_tokens": 240, "output_tokens": 0}


def test_a_native_decision_reply_without_token_counts_makes_the_totals_unknown(run):
    from nooa.llm import counting_usage

    with counting_usage() as usage:
        run(model(Scripted(replace(ANSWER, usage={"cost": 0}))), request())
    assert usage.as_dict() == {"input_tokens": None, "output_tokens": None}
