# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""#600 review: edge cases of the media rejection classifier and the recovery search."""

import asyncio
from unittest.mock import AsyncMock, patch

import litellm
import pytest

from nooa.unifiedllm import CompletionClient, RetryConfig
from nooa.unifiedllm.media_inputs import (
    attachment_kind,
    rejected_media_kinds,
    unsendable_occurrences,
)
from nooa.unifiedllm.unifiedllm import _media_fallback_eligible, _media_probe, _media_trial

BEDROCK = 'BedrockException - {"message":"The model returned the following errors: Could not process image"}'
UNNAMED = "OpenAIException - Error code: 400 - Provided request is malformed."
PDF = {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBERi0="}}


def numbered_images(count):
    return [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,aW1n{i:04d}"}}
        for i in range(count)
    ]


def bad_request(text):
    return litellm.BadRequestError(message=text, model="test", llm_provider="openai")


def server_error(text):
    return litellm.InternalServerError(message=text, model="test", llm_provider="openai")


def sent_images(kwargs):
    return [
        b
        for m in kwargs["messages"]
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if attachment_kind(b) == "image"
    ]


def sent_kinds(kwargs):
    return {
        attachment_kind(b)
        for m in kwargs["messages"]
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if attachment_kind(b)
    }


def reply(text, finish_reason="stop"):
    return litellm.ModelResponse(
        choices=[{"message": {"content": text}, "finish_reason": finish_reason}]
    )


def client(max_retries=3, media=("image",), **retry):
    return CompletionClient(
        "openai/test",
        media_inputs=list(media),
        cache_breakpoint=None,
        retry_config=RetryConfig(max_retries=max_retries, **retry),
    )


def messages_with(blocks):
    return [{"role": "user", "content": [block]} for block in blocks]


def kept(c, messages):
    view = c._prepare_media_messages(messages, c._prepare_call_config({}))
    return str(view).count("could not read it")


@pytest.fixture(autouse=True)
def no_sleep():
    with (
        patch("nooa.unifiedllm.retry.asyncio.sleep", new_callable=AsyncMock) as sleep,
        patch("nooa.unifiedllm.retry.time.sleep"),
    ):
        yield sleep


# -- classifier ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kinds"),
    [
        # "pdf" after the supported-formats list is prose, not a supported format.
        (
            "Unsupported file format: weights. Supported formats: ['safetensors']. "
            "PDF support is enabled.",
            frozenset(),
        ),
        ("Unsupported document format: docx. Supported formats: ['pdf']", {"pdf"}),
        # The generic noun "media" on a 500 names no kind.
        ("Failed to load media cache", frozenset()),
        ("Media could not be processed", frozenset()),
        ("Could not read the PDF", {"pdf"}),
        ("Could not process image", {"image"}),
        # A server-side page limit is not a PDF page limit.
        ("Too many pages requested from KV cache", frozenset()),
        ("Too many PDF pages", {"pdf"}),
    ],
)
def test_http_500_wording(text, kinds):
    assert rejected_media_kinds(server_error(text)) == kinds


def test_4xx_keeps_the_generic_wording():
    assert "image" in rejected_media_kinds(bad_request("Media could not be processed"))
    assert "pdf" in rejected_media_kinds(bad_request("Too many pages in the request"))


def test_a_transient_400_is_not_eligible_for_the_fallback():
    assert not _media_fallback_eligible(bad_request("Image download timed out; try again."))
    assert _media_fallback_eligible(bad_request(UNNAMED))


def test_the_unsendable_key_ignores_cache_control():
    svg = {"type": "image_url", "image_url": {"url": "data:image/svg+xml;base64,PHN2Zy8+"}}
    cached = {**svg, "cache_control": {"type": "ephemeral"}}
    keys = [
        unsendable_occurrences(messages_with([block]), ("image",))[0][1] for block in (svg, cached)
    ]
    assert keys[0] == keys[1]


# -- counters -----------------------------------------------------------------


def test_unsendable_media_is_not_marked_without_a_metric_callback():
    from nooa.runtime.actor import _make_llm_metrics_bridge
    from nooa.runtime.harness_metrics import HarnessMetrics
    from nooa.unifiedllm.unifiedllm import _llm_metrics_callback

    svg = {"type": "image_url", "image_url": {"url": "data:image/svg+xml;base64,PHN2Zy8+"}}
    with client() as c:
        config = c._prepare_call_config({})
        c._prepare_media_messages(messages_with([svg]), config)  # untraced: not counted
        metrics = HarnessMetrics()
        token = _llm_metrics_callback.set(_make_llm_metrics_bridge(metrics))
        try:
            c._prepare_media_messages(messages_with([svg]), config)
        finally:
            _llm_metrics_callback.reset(token)
    assert metrics.to_span_attributes()["harness.media.unsendable_replaced.count"] == 1


def test_media_counters_are_totals_beyond_the_sample_size():
    from nooa.runtime.media_recovery import MediaHarnessMetrics

    m = MediaHarnessMetrics()
    for _ in range(25):
        m.unsendable("image:image/svg+xml")
        m.recovery_probe("rejected")
        m.rejected_retry("image")
    assert len(m.unsendable_replaced) == 20
    values = {entry.key: entry.value_fn(m) for entry in m.span_schema}
    assert values["unsendable_replaced.count"] == 25
    assert values["recovery_probes.count"] == 25
    assert values["rejected_retry.count"] == 25


# -- recovery search ----------------------------------------------------------


async def test_a_failed_reply_is_no_successful_probe():
    images = numbered_images(1)

    def wire_reply(**kwargs):
        if sent_images(kwargs):
            raise bad_request(UNNAMED)
        return reply("failed", finish_reason="content_filter")  # finish_reason "error"

    with client() as c, patch("litellm.acompletion", new_callable=AsyncMock) as wire:
        wire.side_effect = wire_reply
        with pytest.raises(litellm.BadRequestError, match="malformed"):
            await c.acall(messages_with(images))
        assert wire.call_count == 2
        assert kept(c, messages_with(images)) == 0


async def test_a_failed_confirmation_reply_keeps_no_exclusion():
    images = numbered_images(1)
    calls = []

    def wire_reply(**kwargs):
        calls.append(len(sent_images(kwargs)))
        if not sent_images(kwargs):
            return reply("ok")
        if len(calls) == 1:
            raise bad_request(UNNAMED)
        return reply("failed", finish_reason="content_filter")

    with client() as c, patch("litellm.acompletion", new_callable=AsyncMock) as wire:
        wire.side_effect = wire_reply
        assert (await c.acall(messages_with(images))).content == "ok"
        assert calls == [1, 0, 1]
        assert kept(c, messages_with(images)) == 0


async def test_a_spent_budget_returns_a_successful_reply_and_keeps_nothing():
    # max_retries=1: a budget of 4 cannot isolate the oldest of six images.
    images = numbered_images(6)

    def wire_reply(**kwargs):
        if images[0] in sent_images(kwargs):
            raise bad_request(BEDROCK)
        return reply(f"saw {len(sent_images(kwargs))} images")

    with client(max_retries=1) as c, patch("litellm.acompletion", new_callable=AsyncMock) as wire:
        wire.side_effect = wire_reply
        assert (await c.acall(messages_with(images))).content == "saw 0 images"
        assert wire.call_count == 5
        assert kept(c, messages_with(images)) == 0


async def test_a_confirmation_that_names_another_kind_keeps_no_exclusion():
    image = numbered_images(1)[0]
    messages = messages_with([image, PDF])
    calls = []

    def wire_reply(**kwargs):
        calls.append(sorted(sent_kinds(kwargs)))
        if len(calls) == 1:
            raise server_error("Could not process image")
        if len(calls) == 2:
            return reply("without the image")
        raise server_error("Could not read the PDF")  # the confirmation

    with (
        client(media=("image", "pdf")) as c,
        patch("litellm.acompletion", new_callable=AsyncMock) as wire,
    ):
        wire.side_effect = wire_reply
        assert (await c.acall(messages)).content == "without the image"
        assert calls == [["image", "pdf"], ["pdf"], ["image", "pdf"]]
        assert kept(c, messages) == 0


async def test_a_fallback_trial_may_fail_on_a_named_rejection():
    # Unnamed 400; excluding the newest image gives a 415 naming the older one.
    old, new = numbered_images(2)

    def wire_reply(**kwargs):
        sent = sent_images(kwargs)
        if not sent or sent == [new]:
            return reply(f"saw {len(sent)} images")
        if sent == [old]:
            err = bad_request("Unsupported image")
            err.status_code = 415
            raise err
        raise bad_request(UNNAMED)

    with client() as c, patch("litellm.acompletion", new_callable=AsyncMock) as wire:
        wire.side_effect = wire_reply
        assert (await c.acall(messages_with([old, new]))).content == "saw 1 images"
        assert kept(c, messages_with([old, new])) == 1
        assert sent_images(wire.call_args_list[-1].kwargs) == [old, new]  # confirmation


async def test_a_one_off_500_in_a_trial_is_resent_before_it_counts():
    # The CodeRabbit scenario: bad older A, good newer B, a named 400; the
    # trial that excludes only A gets a one-off 500 while B is still sent.
    a, b = numbered_images(2)
    one_off = []

    def wire_reply(**kwargs):
        sent = sent_images(kwargs)
        if a in sent:
            raise bad_request(BEDROCK)
        if sent == [b] and not one_off:
            one_off.append(1)
            raise server_error("Could not process image")
        return reply(f"saw {len(sent)} images")

    messages = messages_with([a, b])
    with client() as c, patch("litellm.acompletion", new_callable=AsyncMock) as wire:
        wire.side_effect = wire_reply
        assert (await c.acall(messages)).content == "saw 1 images"
        assert kept(c, messages) == 1  # only A


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_a_retried_recovery_request_waits_the_backoff(asynchronous, no_sleep):
    images = numbered_images(1)
    calls, delays = [], []

    def wire_reply(**kwargs):
        calls.append(len(sent_images(kwargs)))
        if sent_images(kwargs):
            raise bad_request(BEDROCK)
        if calls.count(0) == 1:
            raise litellm.RateLimitError(message="slow down", model="m", llm_provider="openai")
        return reply("ok")

    def on_retry(attempt, error, delay):
        delays.append((attempt, type(error).__name__, delay))

    method = "acompletion" if asynchronous else "completion"
    with (
        client(
            base_delay=0.5, rate_limit_base_delay=2.0, jitter_factor=0.0, on_retry=on_retry
        ) as c,
        patch(f"litellm.{method}", new_callable=AsyncMock if asynchronous else None) as wire,
        patch("nooa.unifiedllm.unifiedllm.time.sleep") as sync_sleep,
    ):
        wire.side_effect = wire_reply
        if asynchronous:
            assert (await c.acall(messages_with(images))).content == "ok"
        else:
            assert c.call(messages_with(images)).content == "ok"
    assert calls == [1, 0, 0]
    assert delays == [(1, "RateLimitError", 2.0)]
    slept = no_sleep if asynchronous else sync_sleep
    assert any(call.args == (2.0,) for call in slept.call_args_list)


async def test_a_nested_call_starts_outside_the_recovery_request():
    seen = []
    images = numbered_images(1)

    def wire_reply(**kwargs):
        seen.append((_media_trial.get(), _media_probe.get()))
        if sent_images(kwargs):
            raise bad_request(BEDROCK)
        return reply("ok")

    with client() as outer, client() as inner:
        original = outer._call_once

        def call_once(*args, **kwargs):
            if _media_probe.get():
                inner.call([{"role": "user", "content": "nested"}])
            return original(*args, **kwargs)

        with (
            patch("litellm.completion", side_effect=wire_reply),
            patch.object(outer, "_call_once", side_effect=call_once),
        ):
            assert outer.call(messages_with(images)).content == "ok"
    # The original, the nested call (outside recovery), then the recovery request.
    assert seen[1] == (None, False)
    assert seen[2][1] is True


async def test_recovery_starts_from_the_exclusions_the_failed_request_sent():
    # Call A sends bad X and good Y; while A's original request waits, B
    # commits X. A's search must still treat X as a candidate.
    x, y = numbered_images(2)
    paused, release = asyncio.Event(), asyncio.Event()

    def say(text):
        return [{"role": "user", "content": [{"type": "text", "text": text}, x, y]}]

    async def wire_reply(**kwargs):
        sent = sent_images(kwargs)
        caller = kwargs["messages"][0]["content"][0]["text"]
        if caller == "A" and len(sent) == 2 and not paused.is_set():
            paused.set()
            await release.wait()
        if x in sent:
            raise bad_request(BEDROCK)
        return reply(f"{caller} saw {[[x, y].index(b) for b in sent]}")

    with client() as c, patch("litellm.acompletion", new=wire_reply):
        task_a = asyncio.create_task(c.acall(say("A")))
        await asyncio.wait_for(paused.wait(), 5)
        assert (await c.acall(say("B"))).content == "B saw [1]"
        release.set()
        assert (await task_a).content == "A saw [1]"
        # Y was never excluded.
        assert (await c.acall(say("C"))).content == "C saw [1]"
