# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The LLM adapter contract suite: behavior every LLM adapter must have.

An adapter is done when its test module passes this suite. The suite talks to
the adapter directly (not through ``LLM``), because error mapping, media
encoding and passing reasoning back are the adapter's own job.

How an adapter's test module uses it::

    class TestOpenAIChatContract(LLMAdapterContract):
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
  (edit a recorded answer, for example drop ``population``); the adapter
  raises ``InvalidOutput`` with the whole response (its text and usage).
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
  media of each kind those capabilities' ``media_output`` lists, then any answer.
- ``error_case(cls)`` (``error_<class name>``, such as ``error_RateLimited``)
  for each class in ``error_classes``: the provider's error that maps to it;
  ``error_case(RateLimited)`` carries a Retry-After of
  ``rate_limit_retry_after`` seconds.
- ``media_rejected``: ``media_rejected_recordings(rejected, answer)``, made
  from the ``error_case(MediaRejected)`` failure and any answer; the requests
  are built in the test (``test_rejected_media_is_masked_and_retried_once``).
- ``error_connection``: the transport fails with a connection reset.
- ``error_transport_timeout``: the transport times out.

Replies that no recording holds come from ``make_raw_adapter``: an adapter
whose fake transport answers with HTTP 200 and a raw body of
``MALFORMED_REPLIES`` (not JSON, not UTF-8, ``null``, a list, ``{}``), or
raises ``UnexpectedTransportError``, an exception no transport is known to
raise. Either way ``send`` and ``asend`` raise a ``ModelError``, never the
decoding or transport exception itself.

Error cases that a client SDK would retry on its own (``RateLimited``,
``Transient``, ``CallTimeout`` and both transport cases) record the failure
followed by an answer: an adapter that left SDK retries on returns that
answer instead of failing.

The ``tool_use`` cases need no recordings of their own: the "must_not"
mapping replays ``text_reply`` with the ``lookup`` tool added, and the
check that the ``LLM`` class keeps a tool call out of a "must_not" reply
replays ``tool_call``. An adapter sets ``must_not_tool_choice`` to the
``tool_choice`` value its API takes for "the model must not call a tool"; an
API that puts that choice elsewhere also overrides ``wire_tool_choices``.

An adapter that reads an API key sets ``api_key_env`` to the variable its
``make_adapter`` settings name: the adapter must build with it unset, fail
the first request with ``ConfigError`` naming it (through ``LLM``, which
neither retries nor changes that failure), and send nothing; once the
variable is set, the next request goes out without loading again.

Every case runs once through ``asend`` and once through ``send``. The
replay-scope cases run the adapter inside ``LLM``, because tagging outputs
with their scope and leaving out another scope's provider data are the
``LLM`` class's job.

Usage must follow ``LLMUsage``'s counting rule: cached and cache-written
tokens are inside ``input_tokens``, reasoning tokens inside ``output_tokens``.
A count the provider did not report is ``None``, never a stand-in ``0``; the
rule is checked among the known counts.

Tests that need something ``capabilities`` does not offer (tools, PNG images
sent inline) are skipped with a reason, as are those an adapter opts out of
with ``supports_reasoning_replay``, ``supports_media_in_tool_results``,
``supports_refusal`` or ``supports_prompt_caching``. The media-output test runs only for an adapter that sets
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
    AuthError,
    BadRequest,
    CacheBoundary,
    CallTimeout,
    Capabilities,
    ConfigError,
    ContextExceeded,
    Input,
    Instructions,
    InvalidOutput,
    LLMAdapter,
    LLMAdapterBase,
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
from nooa.llm.estimate import calibrated
from nooa.media import Audio, Image, Media, Video

__all__ = [
    "ALL_ERRORS",
    "CASES",
    "FAILURE_CASES",
    "HTTP_ERRORS",
    "MALFORMED_REPLIES",
    "SDK_RETRIED_CASES",
    "LLMAdapterContract",
    "Answer",
    "LookupArgs",
    "UnexpectedTransportError",
    "case_requests",
    "error_case",
    "media_rejected_recordings",
]

# a real 1x1 RGBA PNG, so endpoints that decode images accept it
PNG_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
PNG = base64.b64decode(PNG_BASE64)
# another real 1x1 PNG (one red pixel): an attachment the rejection cases send next to PNG
RED_PNG_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg=="
RED_PNG = base64.b64decode(RED_PNG_BASE64)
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
    InvalidOutput,
    BadRequest,
    AuthError,
    ConfigError,
)
"""Every ``ModelError`` subclass an adapter may raise."""

HTTP_ERRORS: tuple[type[ModelError], ...] = tuple(
    cls for cls in ALL_ERRORS if cls not in (Refused, InvalidOutput)
)
"""The failures an adapter's API usually reports as an error response: the
default ``error_classes``. A refusal usually comes in a normal reply (the
``refusal`` case); an adapter whose API also reports it as an error adds
``Refused``. ``InvalidOutput`` is never an error response: it is a reply
whose answer does not fit (the ``structured_output_mismatch`` case)."""


def error_case(cls: type[ModelError]) -> str:
    """The name of the recorded case whose provider error maps to ``cls``."""
    return f"error_{cls.__name__}"


def media_rejected_recordings(rejected: Any, answer: Any) -> list[Any]:
    """The ``media_rejected`` recordings, from the provider's ``MediaRejected`` failure and an answer.

    In order: the image is rejected, the retry without it is answered; a
    later request (the old image masked, a new one sent) is answered; the new
    image is rejected, and so is the retry; a request without media is
    rejected.
    """
    return [rejected, answer, answer, rejected, rejected, rejected]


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

MALFORMED_REPLIES: dict[str, bytes] = {
    "invalid_json": b'{"id": "reply-1", "choices": [',
    "invalid_utf8": b'{"id": "reply-\xff\xfe"}',
    "null": b"null",
    "list": b"[]",
    "empty_object": b"{}",
}
"""Raw HTTP 200 bodies that are no reply: ``send`` and ``asend`` must raise a ``ModelError``."""


class UnexpectedTransportError(Exception):
    """An exception no transport is known to raise; the adapter must still raise a ``ModelError``."""


_TOOL_CASES = frozenset(
    {
        "tool_call",
        "structured_output_tool_call",
        "media_tool_result",
    }
)
_MEDIA_CASES = frozenset({"media_input", "media_tool_result", "media_rejected"})


class LookupArgs(BaseModel):
    query: str


class Answer(BaseModel):
    city: str
    population: int


LOOKUP = Tool(name="lookup", description="Look up a fact", parameters_model=LookupArgs)
FULL_CAPABILITIES = Capabilities(
    tools=True,
    media_input={"image/png": MediaSupport(url=True)},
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


def _numbers(value: Any) -> Iterator[int]:
    """Every integer value (not bool) in a JSON-like value."""
    if isinstance(value, int) and not isinstance(value, bool):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _numbers(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _numbers(item)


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


def wire_tool_choices(payload: Any) -> list[Any]:
    """Every ``tool_choice`` value anywhere in ``payload``."""
    return [m["tool_choice"] for m in _mappings(payload) if "tool_choice" in m]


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

_USAGE_COUNTS = (
    "input_tokens",
    "output_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "reasoning_tokens",
)


def _check_usage_rule(response: LLMResponse) -> None:
    """``response.usage`` follows ``LLMUsage``'s counting rule and cost rule."""
    usage = response.usage
    if usage is None:
        return
    for name in _USAGE_COUNTS:
        count = getattr(usage, name)
        # an unreported count is None, never a stand-in 0
        assert count is None or (type(count) is int and count >= 0), (
            f"{name} ({count!r}) must be None (not reported) or the reported count"
        )
    parts = [usage.cached_input_tokens, usage.cache_write_input_tokens]
    known = [part for part in parts if part is not None]
    if usage.input_tokens is not None and known:
        assert sum(known) <= usage.input_tokens, (
            f"input_tokens ({usage.input_tokens}) must include cached "
            f"({usage.cached_input_tokens}) and cache-written "
            f"({usage.cache_write_input_tokens}) tokens"
        )
    if usage.output_tokens is not None and usage.reasoning_tokens is not None:
        assert usage.reasoning_tokens <= usage.output_tokens, (
            f"output_tokens ({usage.output_tokens}) must include "
            f"reasoning tokens ({usage.reasoning_tokens})"
        )
    # an unknown cost is None, never a stand-in 0.0
    assert usage.cost_usd is None or (isinstance(usage.cost_usd, float) and usage.cost_usd >= 0), (
        f"cost_usd ({usage.cost_usd!r}) must be None (unknown) or the reported cost"
    )


class LLMAdapterContract:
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

    supports_prompt_caching: ClassVar[bool] = True
    """False when the API has no prompt cache, so no recording can show a cache hit."""

    media_output_capabilities: ClassVar[Capabilities | None] = None
    """Capabilities with ``media_output`` for the ``media_output`` case; ``None``: no media output."""

    must_not_tool_choice: ClassVar[Any] = "none"
    """The request's ``tool_choice`` value for ``tool_use="must_not"``; "may" sends none."""

    capabilities: ClassVar[Capabilities] = FULL_CAPABILITIES
    """Capabilities to build the adapter with; tests needing more than they offer are skipped."""

    api_key_env: ClassVar[str | None] = None
    """The API key variable the adapters of ``make_adapter`` read; ``None``: they read none."""

    def make_adapter(self, case: str, capabilities: Capabilities) -> LLMAdapter:
        """An adapter on a fake transport replaying ``case``; keep its recorder on ``self``."""
        raise NotImplementedError

    def wire_requests(self) -> list[Any]:
        """The request bodies the adapter last made by ``make_adapter`` sent, oldest first."""
        raise NotImplementedError

    def make_raw_adapter(self, reply: bytes | Exception, capabilities: Capabilities) -> LLMAdapter:
        """An adapter whose fake transport answers the first request with ``reply``.

        Bytes are sent as an HTTP 200 body with the content type
        ``application/json``; an exception is raised by the transport.
        """
        raise NotImplementedError

    def wire_tool_choices(self, body: Any) -> list[Any]:
        """Every tool-choice value in one request ``body``, compared with ``must_not_tool_choice``.

        Default: every ``tool_choice`` value anywhere in it. Override when the
        API puts the choice elsewhere (under another key or in another shape).
        """
        return wire_tool_choices(body)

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

    async def _send(self, adapter: LLMAdapter, request: LLMRequest, mode: str) -> LLMResponse:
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

    def _adapter(self, case: str) -> LLMAdapter:
        self._skip_unless_supported(case)
        capabilities = self._capabilities(case)
        adapter = self.make_adapter(case, capabilities)
        assert isinstance(adapter, LLMAdapter)
        assert adapter.capabilities == capabilities
        return adapter

    async def _run(self, case: str, mode: str) -> tuple[LLMAdapter, LLMRequest, LLMResponse]:
        adapter = self._adapter(case)
        request = case_requests(case)[0]
        response = await self._send(adapter, request, mode)
        assert isinstance(response, LLMResponse)
        assert response.model_name
        return adapter, request, response

    async def _fail(self, case: str, mode: str, *, adapter: LLMAdapter | None = None) -> ModelError:
        adapter = adapter or self._adapter(case)
        with pytest.raises(ModelError) as caught:
            await self._send(adapter, case_requests(case)[0], mode)
        failure = caught.value
        assert type(failure) in ALL_ERRORS, (
            f"{type(failure).__name__} is not one of the ModelError subclasses"
        )
        return failure

    # ---- the API key ----

    async def test_missing_api_key_fails_at_the_first_request(
        self, mode: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if self.api_key_env is None:
            pytest.skip("the adapter reads no API key variable")
        monkeypatch.delenv(self.api_key_env, raising=False)
        adapter = self._adapter("text_reply")  # builds without the key
        request = case_requests("text_reply")[0]
        llm = LLM(adapter, model="m")
        call = llm.acall(request) if mode == "async" else _sync(llm.call, request)
        with pytest.raises(ConfigError) as caught:
            await call
        assert type(caught.value) is ConfigError, "the LLM class changed the failure"
        assert self.api_key_env in caught.value.message
        assert self.wire_requests() == [], "a request went out without the key"
        monkeypatch.setenv(self.api_key_env, "sk-set-after-load")  # no reload
        call = llm.acall(request) if mode == "async" else _sync(llm.call, request)
        await call
        assert len(self.wire_requests()) == 1, "the key set after the load was not used"

    # ---- answers ----

    async def test_text_reply(self, mode: str) -> None:
        _, _, response = await self._run("text_reply", mode)
        texts = [p for p in response.output.parts if isinstance(p, Text)]
        assert texts and any(p.text.strip() for p in texts)
        assert not any(isinstance(p, ToolCall) for p in response.output.parts)
        assert response.parsed is None

    async def test_reports_the_reply_ceiling_it_sends(self, mode: str) -> None:
        adapter, _, _ = await self._run("text_reply", mode)
        ceiling = adapter.max_output_tokens
        assert ceiling is None or (isinstance(ceiling, int) and ceiling > 0)
        assert LLM(adapter, model="m").max_output_tokens == ceiling
        if ceiling is not None:
            [sent] = self.wire_requests()
            assert ceiling in _numbers(sent), f"the reply ceiling {ceiling} was not sent"

    async def test_usage_mapped(self, mode: str) -> None:
        _, _, response = await self._run("text_reply", mode)
        assert response.usage is not None
        assert response.usage.input_tokens is not None and response.usage.input_tokens > 0
        assert response.usage.output_tokens is not None and response.usage.output_tokens > 0
        _check_usage_rule(response)
        _, _, cached = await self._run("cache_boundary", mode)
        assert cached.usage is not None
        if self.supports_prompt_caching:
            count = cached.usage.cached_input_tokens
            assert count is not None and count > 0, "cached input tokens were not mapped"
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

    async def test_tool_use_must_not_keeps_the_tools_and_forbids_a_call(self, mode: str) -> None:
        self._skip_unless_supported("tool_call")
        adapter = self._adapter("text_reply")
        plain = case_requests("text_reply")[0]
        held = plain.model_copy(update={"tools": (LOOKUP,), "tool_use": "must_not"})
        await self._send(adapter, held, mode)
        [sent] = self.wire_requests()
        assert wire_has_schema(sent, LookupArgs), "the tools were left out of the request"
        assert self.wire_tool_choices(sent) == [self.must_not_tool_choice]

    async def test_tool_use_sends_no_tool_choice_otherwise(self, mode: str) -> None:
        await self._run("tool_call", mode)
        assert self.wire_tool_choices(self.wire_requests()[0]) == [], "'may' sent a tool_choice"
        adapter = self._adapter("text_reply")
        plain = case_requests("text_reply")[0]
        await self._send(adapter, plain.model_copy(update={"tool_use": "must_not"}), mode)
        assert self.wire_tool_choices(self.wire_requests()[0]) == [], (
            "'must_not' without tools sent a tool_choice"
        )

    async def test_tool_use_must_not_keeps_tool_calls_out_of_the_reply(self, mode: str) -> None:
        _, _, plain = await self._run("tool_call", mode)
        texts = [p for p in plain.output.parts if isinstance(p, Text) and p.text]
        llm = LLM(self._adapter("tool_call"), model="m")
        request = case_requests("tool_call")[0].model_copy(update={"tool_use": "must_not"})
        call = llm.acall(request) if mode == "async" else _sync(llm.call, request)
        if not texts:  # the recorded reply is only a tool call: no answer is left
            with pytest.raises(BadRequest, match="must_not"):
                await call
        else:
            response = await call
            assert not any(isinstance(p, ToolCall) for p in response.output.parts)
            assert [p for p in response.output.parts if isinstance(p, Text) and p.text] == texts
        assert len(self.wire_requests()) == 1, "the LLM class retried"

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

    async def test_structured_output_mismatch_raises_invalid_output_with_the_reply(
        self, mode: str
    ) -> None:
        failure = await self._fail("structured_output_mismatch", mode)
        assert type(failure) is InvalidOutput, "an answer that does not fit is not a bad request"
        partial = failure.partial
        assert isinstance(partial, LLMResponse), "the reply was not kept"
        assert any(isinstance(p, Text) and p.text for p in partial.output.parts), (
            "the answer's text was not kept"
        )
        assert partial.usage is not None, "the reply's usage was not kept"
        assert partial.parsed is None
        assert failure.validation_error, "the validation message was not kept"
        assert len(self.wire_requests()) == 1, "the adapter asked again"

    async def test_structured_output_mismatch_is_not_retried_by_the_llm(self, mode: str) -> None:
        llm = LLM(self._adapter("structured_output_mismatch"), model="m")
        request = case_requests("structured_output_mismatch")[0]
        call = llm.acall(request) if mode == "async" else _sync(llm.call, request)
        with pytest.raises(InvalidOutput) as caught:
            await call
        assert caught.value.partial is not None
        assert caught.value.partial.output.replay_scope, "the LLM class did not tag the reply"
        assert len(self.wire_requests()) == 1, "the LLM class retried"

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
        # visible text stays in the request, so a summary that repeats it is
        # checked only where the reasoning is kept
        visible = [part.text for part in response.output.parts if isinstance(part, Text)]
        hidden = [text for text in summaries if not any(text in shown for shown in visible)]
        foreign = response.output.model_copy(update={"replay_scope": "another adapter"})
        for output, kept in ((response.output, True), (foreign, False)):
            follow_up = request.model_copy(
                update={"turns": (*request.turns, output, _ask("And 17 * 24?"))}
            )
            await (llm.acall(follow_up) if mode == "async" else _sync(llm.call, follow_up))
            sent = self.wire_requests()[-1]
            for text in values + (summaries if kept else hidden):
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
        listed = {key.split("/")[0] for key in capabilities.media_output}
        assert kinds == listed, (
            f"media of kinds {sorted(kinds)} came back, expected {capabilities.media_output}"
        )
        for part in media:
            media_type = part.media_type or _MEDIA_KIND[type(part)]
            assert capabilities.produces(media_type), (
                f"{media_type} came back, but media_output lists {capabilities.media_output}"
            )
        payloads = [p.data_url.split(",", 1)[-1] for p in media]
        llm = LLM(adapter, model="m")
        foreign = response.output.model_copy(update={"replay_scope": "another adapter"})
        follow_up = request.model_copy(update={"turns": (*request.turns, foreign, _ask("Thanks."))})
        await (llm.acall(follow_up) if mode == "async" else _sync(llm.call, follow_up))
        sent = self.wire_requests()[-1]
        for part, payload in zip(media, payloads, strict=True):
            # by value or by the reference this adapter replays its own media with
            assert not wire_contains(sent, payload) and not wire_contains(
                sent, part.content_hash
            ), "media another adapter produced were sent instead of a note"
        assert wire_contains(sent, "produced earlier not shown"), "the media's note was not sent"

    async def test_rejected_media_is_masked_and_retried_once(self, mode: str) -> None:
        adapter = self._adapter("media_rejected")
        image = Image.from_bytes(PNG, media_type="image/png")
        red = Image.from_bytes(RED_PNG, media_type="image/png")
        note = "not shown: the provider could not read it earlier"
        first = LLMRequest(turns=[Input(parts=["What is in this image?", image])])
        # rejected, then sent once more without the image, with a note
        assert isinstance(await self._send(adapter, first, mode), LLMResponse)
        sent = self.wire_requests()
        assert len(sent) == 2
        assert wire_contains(sent[0], PNG_BASE64)
        assert not wire_contains(sent[1], PNG_BASE64) and wire_contains(sent[1], note)
        # a later request: the rejected image is masked, a new one goes out
        later = LLMRequest(
            turns=[
                *first.turns,
                Output(parts=(Text(text="A pixel."),)),
                Input(parts=["And this one?", red]),
            ]
        )
        assert isinstance(await self._send(adapter, later, mode), LLMResponse)
        sent = self.wire_requests()
        assert len(sent) == 3
        assert not wire_contains(sent[2], PNG_BASE64) and wire_contains(sent[2], note)
        assert wire_contains(sent[2], RED_PNG_BASE64)
        # a rejected retry propagates
        with pytest.raises(MediaRejected):
            await self._send(adapter, LLMRequest(turns=[Input(parts=["Again.", red])]), mode)
        sent = self.wire_requests()
        assert len(sent) == 5 and not wire_contains(sent[4], RED_PNG_BASE64)
        # without media there is nothing to leave out: no retry
        with pytest.raises(MediaRejected):
            await self._send(adapter, case_requests("text_reply")[0], mode)
        assert len(self.wire_requests()) == 6

    # ---- the token estimate's calibration ----

    async def test_a_reply_calibrates_the_token_estimate(self, mode: str) -> None:
        adapter, request, response = await self._run("text_reply", mode)
        assert isinstance(adapter, LLMAdapterBase), "an LLM adapter inherits LLMAdapterBase"
        assert response.usage is not None and response.usage.input_tokens
        assert adapter._calibration == calibrated(None, request, response.usage)
        assert adapter._calibration is not None

    async def test_a_cut_off_reply_calibrates_from_its_partial_usage(self, mode: str) -> None:
        adapter = self._adapter("cut_off")
        failure = await self._fail("cut_off", mode, adapter=adapter)
        assert isinstance(adapter, LLMAdapterBase)
        usage = failure.partial.usage if failure.partial is not None else None
        if usage is None or not usage.input_tokens:
            pytest.skip("the cut-off reply reports no input tokens")
        assert adapter._calibration == calibrated(None, case_requests("cut_off")[0], usage)

    async def test_a_rejected_media_retry_calibrates_from_what_was_sent(self, mode: str) -> None:
        adapter = self._adapter("media_rejected")
        assert isinstance(adapter, LLMAdapterBase)
        image = Image.from_bytes(PNG, media_type="image/png")
        response = await self._send(
            adapter, LLMRequest(turns=[Input(parts=["What is in this image?", image])]), mode
        )
        # the rejected attempt has no usage; the retry went out with a note, not the image
        masked = LLMRequest(
            turns=[
                Input(
                    parts=[
                        "What is in this image?",
                        "[image/png not shown: the provider could not read it earlier]",
                    ]
                )
            ]
        )
        assert adapter._calibration == calibrated(None, masked, response.usage)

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

    @pytest.mark.parametrize("body", MALFORMED_REPLIES)
    async def test_malformed_reply_fails(self, body: str, mode: str) -> None:
        adapter = self.make_raw_adapter(MALFORMED_REPLIES[body], self.capabilities)
        await self._fail("text_reply", mode, adapter=adapter)

    async def test_unexpected_transport_exception_fails(self, mode: str) -> None:
        error = UnexpectedTransportError("the transport broke")
        adapter = self.make_raw_adapter(error, self.capabilities)
        await self._fail("text_reply", mode, adapter=adapter)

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
