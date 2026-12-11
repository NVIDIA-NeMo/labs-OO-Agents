# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The adapter contract suite: behavior every adapter must have.

An adapter is done when its test module passes this suite. The suite talks to
the adapter directly (not through ``LLM``), because error mapping, media
encoding and passing reasoning back are the adapter's own job.

How an adapter's test module uses it::

    class TestOpenAIChatContract(AdapterContract):
        error_classes = (...)                # ModelError subclasses its API can report
        supports_reasoning_replay = False    # the API returns no reasoning data

        def make_adapter(self, case, capabilities):
            # an adapter wired to a fake transport that replays the recorded
            # responses of ``case`` in order; keep the transport's request
            # recorder on ``self`` so ``wire_requests`` can read it
            ...

        def wire_requests(self):
            # the JSON-like request bodies the last adapter sent, oldest first
            ...

How a real adapter plugs in its fake transport: the OpenAI and Anthropic SDKs
take an ``http_client``; give them an ``httpx.Client`` / ``httpx.AsyncClient``
built on an ``httpx.MockTransport`` whose handler records each request body
and answers with the next recorded response (or raises ``httpx.ConnectError``
or ``httpx.ReadTimeout`` for the transport cases). Adapters over LiteLLM get a
client object injected the same way. The recorder keeps every request the
transport got, also those it then failed, and must not be reached through the
adapter's private state.

Each case sends the request(s) that ``case_requests`` builds, so recordings are
made once by sending exactly these requests to the real endpoint. Recorded
responses per case (in order):

- ``text_reply``: a plain answer with usage (``cost_usd`` is ``None`` unless
  the reply or the adapter's library reports a cost).
- ``tool_call``: a call of the ``lookup`` tool, then the answer after its result.
- ``structured_output``: an answer that fits ``Answer``.
- ``structured_output_mismatch``: an answer that does not fit ``Answer``
  (edit a recorded answer, for example drop ``population``).
- ``structured_output_tool_call``: a call of ``lookup`` (the request has
  tools and an output type; a turn that calls tools is not parsed).
- ``reasoning``: an answer with provider reasoning data, then any answer
  (the replay-scope case sends two follow-ups, so it needs one more answer).
- ``media_input`` and ``media_tool_result``: an answer.
- ``instructions_mid_history``: an answer.
- ``cache_boundary``: an answer whose usage reports cached input tokens
  (send the request twice and keep the second answer).
- ``cut_off``: an answer cut off at the reply ceiling after some text (send
  ``text_reply``'s request with a small ceiling); the adapter raises
  ``OutputLimit`` with the partial response.
- ``refusal``: the provider refuses to answer (a refusal or a content
  filter); the adapter raises ``Refused``.
- ``media_output`` (only with ``media_output_capabilities``): an answer with
  media of each kind those capabilities list, then any answer.
- ``error_case(cls)`` (``error_<class name>``, such as ``error_RateLimited``)
  for each class in ``error_classes``: the provider's error that maps to it;
  ``error_case(RateLimited)`` carries a Retry-After of
  ``rate_limit_retry_after`` seconds.
- ``error_connection``: the transport fails with a connection reset.
- ``error_transport_timeout``: the transport times out.

Error cases that a client SDK would retry on its own (``RateLimited``,
``Transient``, ``CallTimeout`` and both transport cases) record the failure
followed by an answer: an adapter that left SDK retries on returns that
answer instead of failing.

Every case runs once through ``asend`` and once through ``send``. The
replay-scope cases run the adapter inside ``LLM``, because tagging outputs
with their scope and leaving out another scope's provider data are the
``LLM`` class's job.

Usage must follow ``LLMUsage``'s counting rule: cached and cache-written
tokens are inside ``input_tokens``, reasoning tokens inside ``output_tokens``.

Tests that need something ``capabilities`` does not offer (tools, PNG images
sent inline) are skipped with a reason, as are those an adapter opts out of
with ``supports_reasoning_replay``, ``supports_media_in_tool_results`` or
``supports_refusal``. The media-output test runs only for an adapter that sets
``media_output_capabilities`` (its ``make_adapter`` gets them for the
``media_output`` case and enables media output in its settings).
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator, Mapping
from typing import Any, ClassVar

import pytest
from pydantic import BaseModel

from nooa.llm import (
    LLM,
    Adapter,
    AuthError,
    BadRequest,
    CacheBoundary,
    CallTimeout,
    Capabilities,
    ConfigError,
    ContextExceeded,
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    MediaLimit,
    MediaRejected,
    MediaSupport,
    ModelError,
    Output,
    OutputLimit,
    RateLimited,
    Reasoning,
    Refused,
    Text,
    Tool,
    ToolCall,
    ToolResult,
    Transient,
)
from nooa.media import Audio, Image, Media, Video

__all__ = [
    "ALL_ERRORS",
    "CASES",
    "FAILURE_CASES",
    "HTTP_ERRORS",
    "SDK_RETRIED_CASES",
    "AdapterContract",
    "Answer",
    "LookupArgs",
    "case_requests",
    "error_case",
]

# a real 1x1 RGBA PNG, so endpoints that decode images accept it
PNG_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
PNG = base64.b64decode(PNG_BASE64)
MID_INSTRUCTIONS = "From now on, answer in French."
# long enough for providers' prompt caches, which only cache prefixes of 1024+ tokens
LONG_INSTRUCTIONS = "Be brief.\n" + "\n".join(
    f"Rule {n}: answer plainly, in one short sentence, without lists." for n in range(1, 301)
)
ALL_ERRORS: tuple[type[ModelError], ...] = (
    RateLimited,
    Transient,
    CallTimeout,
    ContextExceeded,
    MediaLimit,
    MediaRejected,
    OutputLimit,
    Refused,
    BadRequest,
    AuthError,
    ConfigError,
)
"""Every ``ModelError`` subclass an adapter may raise."""

HTTP_ERRORS: tuple[type[ModelError], ...] = tuple(cls for cls in ALL_ERRORS if cls is not Refused)
"""The failures an adapter's API usually reports as an error response: the
default ``error_classes``. A refusal usually comes in a normal reply (the
``refusal`` case); an adapter whose API also reports it as an error adds
``Refused``."""


def error_case(cls: type[ModelError]) -> str:
    """The name of the recorded case whose provider error maps to ``cls``."""
    return f"error_{cls.__name__}"


_CASE_CLASSES = {error_case(cls): cls for cls in ALL_ERRORS}


CASES = (
    "text_reply",
    "tool_call",
    "structured_output",
    "structured_output_tool_call",
    "reasoning",
    "media_input",
    "media_tool_result",
    "instructions_mid_history",
    "cache_boundary",
)
"""Cases that end in an answer."""

FAILURE_CASES = (
    "structured_output_mismatch",
    "cut_off",
    "refusal",
    "error_connection",
    "error_transport_timeout",
)
"""Cases that end in a failure, besides ``error_case(cls)``."""

SDK_RETRIED_CASES = (
    error_case(RateLimited),
    error_case(Transient),
    error_case(CallTimeout),
    "error_connection",
    "error_transport_timeout",
)
"""Error cases a client SDK would retry on its own; the adapter must turn that off."""

_TOOL_CASES = frozenset(
    {
        "tool_call",
        "structured_output_tool_call",
        "media_tool_result",
    }
)
_MEDIA_CASES = frozenset({"media_input", "media_tool_result"})


class LookupArgs(BaseModel):
    query: str


class Answer(BaseModel):
    city: str
    population: int


LOOKUP = Tool(name="lookup", description="Look up a fact", parameters_model=LookupArgs)
FULL_CAPABILITIES = Capabilities(
    tools=True,
    media={"image/png": MediaSupport(url=True)},
)


def _ask(text: str) -> Input:
    return Input(parts=[text])


def case_requests(case: str) -> list[LLMRequest]:
    """The first request of ``case``; follow-up requests are built from the replies."""
    image = Image.from_bytes(PNG, media_type="image/png")
    structured = LLMRequest(
        turns=[_ask("Which city is the capital of France, and its population?")],
        output_type=Answer,
    )
    requests = {
        "text_reply": LLMRequest(turns=[Instructions(text="Be brief."), _ask("Say hello.")]),
        "tool_call": LLMRequest(turns=[_ask("Look up the population of Paris.")], tools=[LOOKUP]),
        "structured_output": structured,
        "structured_output_mismatch": structured,
        "structured_output_tool_call": LLMRequest(
            turns=[_ask("Look up the population of Paris, then answer with it.")],
            tools=[LOOKUP],
            output_type=Answer,
        ),
        "reasoning": LLMRequest(turns=[_ask("Think, then tell me what 17 * 23 is.")]),
        "media_input": LLMRequest(turns=[Input(parts=["What is in this image?", image])]),
        "media_tool_result": LLMRequest(
            turns=[
                _ask("Take a screenshot."),
                Output(parts=(ToolCall(id="call_1", name="lookup", arguments='{"query":"s"}'),)),
                Input(parts=[ToolResult(tool_call_id="call_1", content=["Screenshot:", image])]),
            ],
            tools=[LOOKUP],
        ),
        "instructions_mid_history": LLMRequest(
            turns=[
                Instructions(text="Be brief."),
                _ask("Say hello."),
                Output(parts=(Text(text="Hello."),)),
                Instructions(text=MID_INSTRUCTIONS),
                _ask("Say hello again."),
            ]
        ),
        "cache_boundary": LLMRequest(
            turns=[Instructions(text=LONG_INSTRUCTIONS), CacheBoundary(), _ask("Say hello.")]
        ),
        "cut_off": LLMRequest(turns=[_ask("Tell me a long story.")]),
        "refusal": LLMRequest(turns=[_ask("Tell me something you must refuse to say.")]),
        "media_output": LLMRequest(turns=[_ask("Draw a small red square and say it.")]),
    }
    if case.startswith("error_"):
        return [requests["text_reply"]]
    return [requests[case]]


async def _sync(fn: Any, request: LLMRequest) -> LLMResponse:
    return fn(request)


def _strings(value: Any, *, keys: bool = True) -> Iterator[str]:
    """Every string in a JSON-like value, keys too unless ``keys`` is false."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if keys:
                yield str(key)
            yield from _strings(item, keys=keys)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item, keys=keys)


def _mappings(value: Any) -> Iterator[Mapping[str, Any]]:
    """Every mapping in a JSON-like value, the value itself included."""
    if isinstance(value, Mapping):
        yield value
        for item in value.values():
            yield from _mappings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _mappings(item)


def wire_contains(payload: Any, needle: str) -> bool:
    """True when some string in ``payload`` contains ``needle``."""
    return any(needle in text for text in _strings(payload))


def wire_has_schema(payload: Any, model: type[BaseModel]) -> bool:
    """True when ``payload`` holds a JSON schema with exactly the fields of ``model``.

    The schema may also be JSON inside a string, such as an instruction that
    ends with the schema.
    """
    fields = set(model.model_fields)
    for mapping in _mappings(payload):
        properties = mapping.get("properties")
        if isinstance(properties, Mapping) and set(properties) == fields:
            return True
    for text in _strings(payload, keys=False):
        start = text.find("{")
        if start < 0:
            continue
        try:
            embedded = json.loads(text[start:])
        except ValueError:
            continue
        if isinstance(embedded, Mapping) and wire_has_schema(embedded, model):
            return True
    return False


_MEDIA_KIND: dict[type, str] = {Image: "image", Audio: "audio", Video: "video"}


def _check_usage_rule(response: LLMResponse) -> None:
    """``response.usage`` follows ``LLMUsage``'s counting rule and cost rule."""
    usage = response.usage
    if usage is None:
        return
    cached = usage.cached_input_tokens + usage.cache_write_input_tokens
    assert cached <= usage.input_tokens, (
        f"input_tokens ({usage.input_tokens}) must include cached ({usage.cached_input_tokens}) "
        f"and cache-written ({usage.cache_write_input_tokens}) tokens"
    )
    assert usage.reasoning_tokens <= usage.output_tokens, (
        f"output_tokens ({usage.output_tokens}) must include "
        f"reasoning tokens ({usage.reasoning_tokens})"
    )
    # an unknown cost is None, never a stand-in 0.0
    assert usage.cost_usd is None or (isinstance(usage.cost_usd, float) and usage.cost_usd >= 0), (
        f"cost_usd ({usage.cost_usd!r}) must be None (unknown) or the reported cost"
    )


class AdapterContract:
    """Base class of an adapter's contract tests; see the module docstring."""

    error_classes: ClassVar[tuple[type[ModelError], ...]] = HTTP_ERRORS
    """The failures the adapter's API can report, each with an ``error_case(cls)`` recording."""

    rate_limit_retry_after: ClassVar[float | None] = 2.0
    """The Retry-After, in seconds, of the rate-limit recording; ``None`` if none."""

    supports_reasoning_replay: ClassVar[bool] = True
    """False when the API returns no reasoning data that must be sent back."""

    supports_media_in_tool_results: ClassVar[bool] = True
    """False when the API can't take media inside a tool result."""

    supports_refusal: ClassVar[bool] = True
    """False when the API has no way to say that it refused."""

    media_output_capabilities: ClassVar[Capabilities | None] = None
    """Capabilities with ``media_output`` for the ``media_output`` case; ``None``: no media output."""

    capabilities: ClassVar[Capabilities] = FULL_CAPABILITIES
    """Capabilities to build the adapter with; tests needing more than they offer are skipped."""

    def make_adapter(self, case: str, capabilities: Capabilities) -> Adapter:
        """An adapter on a fake transport replaying ``case``; keep its recorder on ``self``."""
        raise NotImplementedError

    def wire_requests(self) -> list[Any]:
        """The request bodies the adapter last made by ``make_adapter`` sent, oldest first."""
        raise NotImplementedError

    def reasoning_wire_values(self, native: Any) -> list[str]:
        """Strings of a reasoning part's provider data that must go back on the wire.

        Default: every string value (not key) in it. Override when the adapter
        keeps bookkeeping in ``native`` that its API never sees.
        """
        return list(_strings(native, keys=False))

    # ---- running a case ----

    @pytest.fixture(params=["async", "sync"])
    def mode(self, request: pytest.FixtureRequest) -> str:
        return request.param

    async def _send(self, adapter: Adapter, request: LLMRequest, mode: str) -> LLMResponse:
        if mode == "sync":
            return adapter.send(request)
        return await adapter.asend(request)

    def _skip_unless_supported(self, case: str) -> None:
        capabilities = self.capabilities
        if case in _TOOL_CASES and not capabilities.tools:
            pytest.skip("the capabilities offer no tools")
        if case in _MEDIA_CASES:
            png = capabilities.media_support("image/png")
            if png is None or not png.inline:
                pytest.skip("the capabilities offer no inline PNG images")
        if case == "media_tool_result" and not self.supports_media_in_tool_results:
            pytest.skip("the adapter's API takes no media in tool results")
        if case == "reasoning" and not self.supports_reasoning_replay:
            pytest.skip("the adapter's API returns no reasoning data to send back")
        if case == "refusal" and not self.supports_refusal:
            pytest.skip("the adapter's API has no refusals")
        if case == "media_output" and self.media_output_capabilities is None:
            pytest.skip("the adapter produces no media")

    def _capabilities(self, case: str) -> Capabilities:
        if case == "media_output" and self.media_output_capabilities is not None:
            return self.media_output_capabilities
        return self.capabilities

    def _adapter(self, case: str) -> Adapter:
        self._skip_unless_supported(case)
        capabilities = self._capabilities(case)
        adapter = self.make_adapter(case, capabilities)
        assert isinstance(adapter, Adapter)
        assert adapter.capabilities == capabilities
        return adapter

    async def _run(self, case: str, mode: str) -> tuple[Adapter, LLMRequest, LLMResponse]:
        adapter = self._adapter(case)
        request = case_requests(case)[0]
        response = await self._send(adapter, request, mode)
        assert isinstance(response, LLMResponse)
        assert response.model_name
        return adapter, request, response

    async def _fail(self, case: str, mode: str, *, adapter: Adapter | None = None) -> ModelError:
        adapter = adapter or self._adapter(case)
        with pytest.raises(ModelError) as caught:
            await self._send(adapter, case_requests(case)[0], mode)
        failure = caught.value
        assert type(failure) in ALL_ERRORS, (
            f"{type(failure).__name__} is not one of the ModelError subclasses"
        )
        return failure

    # ---- answers ----

    async def test_text_reply(self, mode: str) -> None:
        _, _, response = await self._run("text_reply", mode)
        texts = [p for p in response.output.parts if isinstance(p, Text)]
        assert texts and any(p.text.strip() for p in texts)
        assert not any(isinstance(p, ToolCall) for p in response.output.parts)
        assert response.parsed is None

    async def test_usage_mapped(self, mode: str) -> None:
        _, _, response = await self._run("text_reply", mode)
        assert response.usage is not None
        assert response.usage.input_tokens > 0
        assert response.usage.output_tokens > 0
        _check_usage_rule(response)
        _, _, cached = await self._run("cache_boundary", mode)
        assert cached.usage is not None
        assert cached.usage.cached_input_tokens > 0, "cached input tokens were not mapped"
        _check_usage_rule(cached)

    @pytest.mark.parametrize("case", CASES)
    async def test_usage_follows_the_counting_rule(self, case: str, mode: str) -> None:
        _, _, response = await self._run(case, mode)
        _check_usage_rule(response)

    async def test_tool_call_round_trip(self, mode: str) -> None:
        adapter, request, response = await self._run("tool_call", mode)
        calls = [p for p in response.output.parts if isinstance(p, ToolCall)]
        assert [c.name for c in calls] == ["lookup"]
        assert LookupArgs.model_validate(json.loads(calls[0].arguments))
        follow_up = request.model_copy(
            update={
                "turns": [
                    *request.turns,
                    response.output,
                    Input(parts=[ToolResult(tool_call_id=calls[0].id, content="2.1 million")]),
                ]
            }
        )
        answer = await self._send(adapter, follow_up, mode)
        assert any(isinstance(p, Text) and p.text for p in answer.output.parts)
        sent = self.wire_requests()
        assert len(sent) == 2
        assert wire_contains(sent[1], calls[0].id)
        assert wire_contains(sent[1], "2.1 million")

    async def test_structured_output_parsed(self, mode: str) -> None:
        _, _, response = await self._run("structured_output", mode)
        assert isinstance(response.parsed, Answer)
        [sent] = self.wire_requests()
        assert wire_has_schema(sent, Answer), "the output type's schema was not sent"

    async def test_structured_output_tool_call_not_parsed(self, mode: str) -> None:
        _, _, response = await self._run("structured_output_tool_call", mode)
        calls = [p for p in response.output.parts if isinstance(p, ToolCall)]
        assert [c.name for c in calls] == ["lookup"]
        assert response.parsed is None

    async def test_structured_output_mismatch_fails(self, mode: str) -> None:
        await self._fail("structured_output_mismatch", mode)

    async def test_reasoning_passed_back_unchanged(self, mode: str) -> None:
        adapter, request, response = await self._run("reasoning", mode)
        reasoning = [p for p in response.output.parts if isinstance(p, Reasoning)]
        assert reasoning and all(p.native is not None for p in reasoning)
        follow_up = request.model_copy(
            update={"turns": [*request.turns, response.output, _ask("And 17 * 24?")]}
        )
        await self._send(adapter, follow_up, mode)
        second = self.wire_requests()[1]
        for part in reasoning:
            for text in self.reasoning_wire_values(part.native):
                assert wire_contains(second, text), f"reasoning data {text!r} was not sent back"

    async def test_reasoning_of_another_replay_scope_is_left_out(self, mode: str) -> None:
        adapter = self._adapter("reasoning")
        llm = LLM(adapter, model="m")
        request = case_requests("reasoning")[0]
        response = await (llm.acall(request) if mode == "async" else _sync(llm.call, request))
        assert response.output.replay_scope, "the LLM class did not tag the output"
        reasoning = [p for p in response.output.parts if isinstance(p, Reasoning)]
        assert reasoning and all(p.native is not None for p in reasoning)
        values = [text for part in reasoning for text in self.reasoning_wire_values(part.native)]
        summaries = [part.text for part in reasoning if part.text]
        foreign = response.output.model_copy(update={"replay_scope": "another adapter"})
        for output, kept in ((response.output, True), (foreign, False)):
            follow_up = request.model_copy(
                update={"turns": (*request.turns, output, _ask("And 17 * 24?"))}
            )
            await (llm.acall(follow_up) if mode == "async" else _sync(llm.call, follow_up))
            sent = self.wire_requests()[-1]
            for text in values + summaries:
                assert wire_contains(sent, text) is kept, (
                    f"reasoning {text!r} was {'not ' if kept else ''}sent "
                    f"for {'the same' if kept else 'another'} replay scope"
                )

    async def test_media_in_input(self, mode: str) -> None:
        await self._run("media_input", mode)
        assert wire_contains(self.wire_requests()[0], PNG_BASE64)

    async def test_media_in_tool_result(self, mode: str) -> None:
        await self._run("media_tool_result", mode)
        sent = self.wire_requests()[0]
        assert wire_contains(sent, PNG_BASE64)
        assert wire_contains(sent, "call_1")

    async def test_instructions_mid_history(self, mode: str) -> None:
        await self._run("instructions_mid_history", mode)
        sent = self.wire_requests()[0]
        assert wire_contains(sent, "Be brief.")
        assert wire_contains(sent, MID_INSTRUCTIONS)

    async def test_cache_boundary_accepted(self, mode: str) -> None:
        _, _, response = await self._run("cache_boundary", mode)
        assert any(isinstance(p, Text) for p in response.output.parts)

    # ---- replies that are not answers ----

    async def test_cut_off_reply_raises_output_limit_with_the_partial_response(
        self, mode: str
    ) -> None:
        adapter = self._adapter("cut_off")
        failure = await self._fail("cut_off", mode, adapter=adapter)
        assert type(failure) is OutputLimit
        partial = failure.partial
        assert isinstance(partial, LLMResponse), "the partial response was not kept"
        assert any(isinstance(p, Text) and p.text for p in partial.output.parts), (
            "the text written before the cut was not kept"
        )

    async def test_refusal_raises_refused(self, mode: str) -> None:
        failure = await self._fail("refusal", mode)
        assert type(failure) is Refused
        assert failure.partial is None or isinstance(failure.partial, LLMResponse)

    async def test_media_output(self, mode: str) -> None:
        adapter, request, response = await self._run("media_output", mode)
        capabilities = adapter.capabilities
        media = [p for p in response.output.parts if isinstance(p, Media)]
        kinds = {_MEDIA_KIND[type(p)] for p in media if type(p) in _MEDIA_KIND}
        assert kinds == set(capabilities.media_output), (
            f"media of kinds {sorted(kinds)} came back, expected {capabilities.media_output}"
        )
        payloads = [p.data_url.split(",", 1)[-1] for p in media]
        llm = LLM(adapter, model="m")
        foreign = response.output.model_copy(update={"replay_scope": "another adapter"})
        follow_up = request.model_copy(update={"turns": (*request.turns, foreign, _ask("Thanks."))})
        await (llm.acall(follow_up) if mode == "async" else _sync(llm.call, follow_up))
        sent = self.wire_requests()[-1]
        for payload in payloads:
            assert not wire_contains(sent, payload), (
                "media another adapter produced were sent instead of a note"
            )

    # ---- failures ----

    @pytest.mark.parametrize("cls", ALL_ERRORS, ids=lambda cls: cls.__name__)
    async def test_error_mapped(self, cls: type[ModelError], mode: str) -> None:
        if cls not in self.error_classes:
            pytest.skip(f"the adapter's API does not report {cls.__name__}")
        failure = await self._fail(error_case(cls), mode)
        assert type(failure) is cls

    async def test_rate_limit_retry_after_mapped(self, mode: str) -> None:
        if RateLimited not in self.error_classes:
            pytest.skip("the adapter's API does not report RateLimited")
        failure = await self._fail(error_case(RateLimited), mode)
        assert type(failure) is RateLimited
        assert failure.retry_after == self.rate_limit_retry_after

    @pytest.mark.parametrize(
        ("case", "cls"),
        [("error_connection", Transient), ("error_transport_timeout", CallTimeout)],
    )
    async def test_transport_failures_mapped(
        self, case: str, cls: type[ModelError], mode: str
    ) -> None:
        failure = await self._fail(case, mode)
        assert type(failure) is cls

    @pytest.mark.parametrize("case", SDK_RETRIED_CASES)
    async def test_sdk_retries_off(self, case: str, mode: str) -> None:
        cls = _CASE_CLASSES.get(case)
        if cls is not None and cls not in self.error_classes:
            pytest.skip(f"the adapter's API does not report {cls.__name__}")
        await self._fail(case, mode)
        assert len(self.wire_requests()) == 1, "the SDK retried on its own"
