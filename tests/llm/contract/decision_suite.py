# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decision adapter contract suite: behavior every decision adapter must have.

A decision adapter is done when its test module passes this suite. The suite
talks to the adapter directly (not through ``DecisionModel``): answers,
error mapping and one HTTP call per ``send`` are the adapter's job.

How an adapter's test module uses it::

    class TestMyDecisionsContract(DecisionAdapterContract):
        def make_adapter(self, handler, capabilities):
            # the adapter, with httpx clients on httpx.MockTransport(handler)
            ...

        def answer_body(self, request):
            # the recorded wire body that answers ``standard_request()`` with
            # the answers in ``EXPECTED``
            ...

        def image_capabilities(self):
            # capabilities with ``image/...`` media keys that the adapter accepts
            ...

        def image_adapter(self, handler):
            # an adapter that can send ``image_request()``
            ...

Every case runs once through ``send`` and once through ``asend``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any, ClassVar

import httpx
import pytest

from nooa.decisions.client import (
    BooleanAnswer,
    BooleanQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionRequest,
    DecisionResponse,
    ScoreAnswer,
    ScoreQuestion,
)
from nooa.decisions.schema import compile_decision_schema
from nooa.llm import (
    AuthError,
    BadRequest,
    CallTimeout,
    Capabilities,
    ConfigError,
    DecisionAdapter,
    MediaLimit,
    MediaSupport,
    ModelError,
    RateLimited,
    Transient,
)
from nooa.media import Image

__all__ = [
    "EXPECTED",
    "PNG",
    "DecisionAdapterContract",
    "Handler",
    "body_of",
    "image_request",
    "standard_request",
]

Handler = Callable[[httpx.Request], httpx.Response]

PNG = b"\x89PNG\r\n\x1a\nfixture"

EXPECTED = {
    "urgent": BooleanAnswer(0.9),
    "team": ChoiceAnswer(
        selected="billing", probabilities={"billing": 0.75, "technical": 0.25}, confidence=0.5
    ),
    "frustration": ScoreAnswer(
        score=1.25,
        probabilities={0: 0.0, 1: 0.75, 2: 0.25},
        legend={0: "calm", 1: "frustrated", 2: "angry"},
        confidence=0.5,
    ),
}


def standard_request() -> DecisionRequest:
    """One question of each type about a JSON state."""
    return DecisionRequest(
        state={"message": "Payouts have failed.", "history": ["first", "second"]},
        questions={
            "urgent": BooleanQuestion("Urgent?"),
            "team": ChoiceQuestion("Which team?", {"billing": "payments", "technical": "bugs"}),
            "frustration": ScoreQuestion("How frustrated?", ["calm", "frustrated", "angry"]),
        },
    )


def image_request(image: Image | None = None) -> DecisionRequest:
    """A boolean question about one PNG image, built by the decision schema."""
    return compile_decision_schema(bool, "Visible damage?").request(
        {"photo": image or Image.from_bytes(PNG, media_type="image/png")},
        media_inputs=["image"],
    )


class _Recorder:
    """Answers each request with the next response (or raises it) and keeps the requests."""

    def __init__(self, responses: list[httpx.Response | Exception]) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        return item


class DecisionAdapterContract:
    """Subclass it in an adapter's test module; see the module docstring."""

    #: the HTTP statuses (with headers) and the class each must map to
    status_cases: ClassVar[list[tuple[int, dict[str, str], type[ModelError]]]] = [
        (400, {}, BadRequest),
        (401, {}, AuthError),
        (403, {}, AuthError),
        (404, {}, BadRequest),
        (408, {}, Transient),
        (422, {}, BadRequest),
        (429, {"retry-after": "7"}, RateLimited),
        (500, {}, Transient),
        (502, {}, Transient),
        (503, {"retry-after": "2"}, Transient),
        (503, {"x-should-retry": "false"}, BadRequest),
    ]

    def make_adapter(self, handler: Handler, capabilities: Capabilities) -> DecisionAdapter:
        raise NotImplementedError

    def answer_body(self, request: DecisionRequest) -> dict[str, Any]:
        raise NotImplementedError

    def image_adapter(self, handler: Handler) -> DecisionAdapter:
        raise NotImplementedError

    def malformed_bodies(self) -> list[Any]:
        """Bodies that do not answer ``standard_request()``; defaults that fit any API."""
        return [{}, [], {"answers": None}, "text"]

    # ---- helpers ----

    @staticmethod
    def _send(adapter: DecisionAdapter, request: DecisionRequest, mode: str) -> DecisionResponse:
        if mode == "async":
            return asyncio.run(adapter.asend(request))
        return adapter.send(request)

    def _adapter(self, responses: list[httpx.Response | Exception]):
        recorder = _Recorder(responses)
        return self.make_adapter(recorder, Capabilities()), recorder

    # ---- cases ----

    def test_is_a_decision_adapter(self):
        adapter, _ = self._adapter([httpx.Response(200, json={})])
        assert isinstance(adapter, DecisionAdapter)
        assert adapter.capabilities == Capabilities()

    @pytest.mark.parametrize("mode", ["async", "sync"])
    def test_answers_every_question_type(self, mode):
        request = standard_request()
        adapter, recorder = self._adapter([httpx.Response(200, json=self.answer_body(request))])
        response = self._send(adapter, request, mode)
        assert isinstance(response, DecisionResponse)
        assert response.answers == EXPECTED
        assert response.raw is not None
        assert len(recorder.requests) == 1
        assert recorder.requests[0].method == "POST"
        assert recorder.requests[0].headers["content-type"] == "application/json"

    @pytest.mark.parametrize("mode", ["async", "sync"])
    @pytest.mark.parametrize(("status", "headers", "error"), status_cases)
    def test_http_status_maps_to_one_class(self, mode, status, headers, error):
        adapter, recorder = self._adapter(
            [httpx.Response(status, headers=headers, json={"error": {"message": "nope"}})]
        )
        with pytest.raises(ModelError) as info:
            self._send(adapter, standard_request(), mode)
        assert type(info.value) is error
        assert f"HTTP {status}" in info.value.message
        assert "nope" in info.value.message
        assert len(recorder.requests) == 1  # no retries inside the adapter
        if "retry-after" in headers:
            assert info.value.retry_after == float(headers["retry-after"])

    @pytest.mark.parametrize("mode", ["async", "sync"])
    @pytest.mark.parametrize(
        ("failure", "error"),
        [
            (httpx.ConnectError("reset"), Transient),
            (httpx.ReadTimeout("slow"), CallTimeout),
            (httpx.UnsupportedProtocol("ftp"), ConfigError),
        ],
    )
    def test_transport_failures_map_to_one_class(self, mode, failure, error):
        adapter, recorder = self._adapter([failure])
        with pytest.raises(ModelError) as info:
            self._send(adapter, standard_request(), mode)
        assert type(info.value) is error
        assert isinstance(info.value.__cause__, httpx.HTTPError)
        assert len(recorder.requests) == 1

    @pytest.mark.parametrize("mode", ["async", "sync"])
    def test_malformed_bodies_are_bad_requests(self, mode):
        for body in self.malformed_bodies():
            adapter, _ = self._adapter([httpx.Response(200, json=body)])
            with pytest.raises(BadRequest):
                self._send(adapter, standard_request(), mode)

    @pytest.mark.parametrize("mode", ["async", "sync"])
    def test_a_body_that_is_not_json_is_a_bad_request(self, mode):
        adapter, _ = self._adapter([httpx.Response(200, content=b"<html>")])
        with pytest.raises(BadRequest, match="not JSON"):
            self._send(adapter, standard_request(), mode)

    @pytest.mark.parametrize("mode", ["async", "sync"])
    def test_413_with_images_is_a_media_limit(self, mode):
        recorder = _Recorder([httpx.Response(413)])
        adapter = self.image_adapter(recorder)
        with pytest.raises(MediaLimit):
            self._send(adapter, image_request(), mode)
        assert len(recorder.requests) == 1

    @pytest.mark.parametrize("mode", ["async", "sync"])
    def test_413_without_images_is_a_bad_request(self, mode):
        adapter, _ = self._adapter([httpx.Response(413)])
        with pytest.raises(ModelError) as info:
            self._send(adapter, standard_request(), mode)
        assert type(info.value) is BadRequest

    @pytest.mark.parametrize("mode", ["async", "sync"])
    def test_sends_an_image_request_once(self, mode):
        request = image_request()
        body = self.image_answer_body()
        recorder = _Recorder([httpx.Response(200, json=body)])
        response = self._send(self.image_adapter(recorder), request, mode)
        assert response.answers["result"] == BooleanAnswer(0.9)
        assert len(recorder.requests) == 1

    def image_answer_body(self) -> dict[str, Any]:
        raise NotImplementedError

    @pytest.mark.parametrize(
        "capabilities",
        [
            Capabilities(tools=True),
            Capabilities(media_output=("image/png",)),
            Capabilities(reasoning_levels=("low",)),
            Capabilities(max_output_tokens=10),
            Capabilities(context_window=1000),
            Capabilities(media_input={"application/pdf": MediaSupport()}),
            Capabilities(media_input={"audio/wav": MediaSupport()}),
            Capabilities(media_input={"video/*": MediaSupport()}),
            Capabilities(media_input={"image/bmp": MediaSupport()}),
            Capabilities(media_input={"image/*": MediaSupport()}),
        ],
        ids=[
            "tools",
            "media_output",
            "reasoning",
            "ceiling",
            "context",
            "pdf",
            "audio",
            "video",
            "bmp",
            "any",
        ],
    )
    def test_rejects_capabilities_it_cant_send(self, capabilities):
        with pytest.raises(ConfigError):
            self.make_adapter(_Recorder([httpx.Response(200)]), capabilities)


def body_of(request: httpx.Request) -> Any:
    """The JSON body of a recorded request."""
    return json.loads(request.content)
