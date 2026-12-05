# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The adapter contract suite: behavior every adapter must have.

An adapter is done when its test module passes this suite. The suite talks to
the adapter directly (not through ``LLM``), because error mapping, media
encoding and passing reasoning back are the adapter's own job.

How an adapter's test module uses it::

    class TestOpenAIChatContract(AdapterContract):
        error_classes = (...)                # LLMFailure subclasses its API can report
        supports_reasoning_replay = False    # the API returns no reasoning data

        def make_adapter(self, case, capabilities):
            # an adapter wired to a fake transport that replays the recorded
            # responses of ``case`` in order; keep the transport's request
            # recorder on ``self`` so ``wire_requests`` can read it
            ...

        def wire_requests(self):
            # the JSON-like request bodies the last adapter sent, oldest first
            ...

        def tool_choice_on_wire(self, body):
            # the tool choice a request body asks for: "auto", "required",
            # "none" or the name of the one tool the model must call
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

- ``text_reply``: a plain answer with usage.
- ``tool_call``: a call of the ``lookup`` tool, then the answer after its result.
- ``tool_choice_required`` and ``tool_choice_named``: a call of ``lookup``.
- ``tool_choice_none``: a plain answer.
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
- ``error_case(cls)`` (``error_<class name>``, such as ``error_LLMRateLimited``)
  for each class in ``error_classes``: the provider's error that maps to it;
  ``error_case(LLMRateLimited)`` carries a Retry-After of
  ``rate_limit_retry_after`` seconds.
- ``error_connection``: the transport fails with a connection reset.
- ``error_transport_timeout``: the transport times out.

Error cases that a client SDK would retry on its own (``LLMRateLimited``,
``LLMTransient``, ``LLMTimeout`` and both transport cases) record the failure
followed by an answer: an adapter that left SDK retries on returns that
answer instead of failing.

Every case runs once through ``send`` and once through ``send_sync``. The
replay-scope case runs the adapter inside ``LLM``, because leaving out another
scope's provider data is the history rule's job.

Tests that need something ``capabilities`` does not offer (tools, PNG images
sent inline) are skipped with a reason, as are those an adapter opts out of
with ``supports_reasoning_replay`` or ``supports_media_in_tool_results``.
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
    CacheBoundary,
    Capabilities,
    Input,
    Instructions,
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
    MediaCapabilities,
    MediaSupport,
    Output,
    Reasoning,
    Text,
    Tool,
    ToolCall,
    ToolResult,
)
from nooa.media import Image

__all__ = [
    "ALL_ERRORS",
    "CASES",
    "FAILURE_CASES",
    "SDK_RETRIED_CASES",
    "AdapterContract",
    "Answer",
    "ClockArgs",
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
ALL_ERRORS: tuple[type[LLMFailure], ...] = (
    LLMRateLimited,
    LLMTransient,
    LLMTimeout,
    LLMContextExceeded,
    LLMMediaLimit,
    LLMMediaRejected,
    LLMOutputLimit,
    LLMBadRequest,
    LLMAuthError,
    LLMConfigError,
)
"""Every ``LLMFailure`` subclass an adapter may raise."""


def error_case(cls: type[LLMFailure]) -> str:
    """The name of the recorded case whose provider error maps to ``cls``."""
    return f"error_{cls.__name__}"


_CASE_CLASSES = {error_case(cls): cls for cls in ALL_ERRORS}


CASES = (
    "text_reply",
    "tool_call",
    "tool_choice_required",
    "tool_choice_none",
    "tool_choice_named",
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
    "error_connection",
    "error_transport_timeout",
)
"""Cases that end in a failure, besides ``error_case(cls)``."""

SDK_RETRIED_CASES = (
    error_case(LLMRateLimited),
    error_case(LLMTransient),
    error_case(LLMTimeout),
    "error_connection",
    "error_transport_timeout",
)
"""Error cases a client SDK would retry on its own; the adapter must turn that off."""

_TOOL_CASES = frozenset(
    {
        "tool_call",
        "tool_choice_required",
        "tool_choice_none",
        "tool_choice_named",
        "structured_output_tool_call",
        "media_tool_result",
    }
)
_MEDIA_CASES = frozenset({"media_input", "media_tool_result"})


class LookupArgs(BaseModel):
    query: str


class ClockArgs(BaseModel):
    city: str


class Answer(BaseModel):
    city: str
    population: int


LOOKUP = Tool(name="lookup", description="Look up a fact", parameters_model=LookupArgs)
CLOCK = Tool(name="clock", description="The local time in a city", parameters_model=ClockArgs)
FULL_CAPABILITIES = Capabilities(
    tools=True,
    structured_output=("json_schema",),
    media=MediaCapabilities(image=MediaSupport(mime_types=("image/png",), url=True)),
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
        "tool_choice_required": LLMRequest(
            turns=[_ask("What is the population of Paris?")],
            tools=[LOOKUP],
            tool_choice="required",
        ),
        "tool_choice_none": LLMRequest(
            turns=[_ask("Look up the population of Paris.")],
            tools=[LOOKUP],
            tool_choice="none",
        ),
        "tool_choice_named": LLMRequest(
            turns=[_ask("What time is it in Paris?")],
            tools=[CLOCK, LOOKUP],
            tool_choice="lookup",
        ),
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
    """True when ``payload`` holds a JSON schema with exactly the fields of ``model``."""
    fields = set(model.model_fields)
    for mapping in _mappings(payload):
        properties = mapping.get("properties")
        if isinstance(properties, Mapping) and set(properties) == fields:
            return True
    return False


class AdapterContract:
    """Base class of an adapter's contract tests; see the module docstring."""

    error_classes: ClassVar[tuple[type[LLMFailure], ...]] = ALL_ERRORS
    """The failures the adapter's API can report, each with an ``error_case(cls)`` recording."""

    error_status_codes: ClassVar[Mapping[type[LLMFailure], int | None] | None] = None
    """The HTTP status each ``error_case(cls)`` recording carries (``None``: not an HTTP error).

    Left ``None``, every error class must report some HTTP error status.
    """

    rate_limit_retry_after: ClassVar[float | None] = 2.0
    """The Retry-After, in seconds, of the rate-limit recording; ``None`` if none."""

    supports_reasoning_replay: ClassVar[bool] = True
    """False when the API returns no reasoning data that must be sent back."""

    supports_media_in_tool_results: ClassVar[bool] = True
    """False when the API can't take media inside a tool result."""

    capabilities: ClassVar[Capabilities] = FULL_CAPABILITIES
    """Capabilities to build the adapter with; tests needing more than they offer are skipped."""

    def make_adapter(self, case: str, capabilities: Capabilities) -> Adapter:
        """An adapter on a fake transport replaying ``case``; keep its recorder on ``self``."""
        raise NotImplementedError

    def wire_requests(self) -> list[Any]:
        """The request bodies the adapter last made by ``make_adapter`` sent, oldest first."""
        raise NotImplementedError

    def tool_choice_on_wire(self, body: Any) -> str:
        """The tool choice ``body`` asks for: ``auto``, ``required``, ``none`` or a tool name."""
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
            return adapter.send_sync(request)
        return await adapter.send(request)

    def _skip_unless_supported(self, case: str) -> None:
        capabilities = self.capabilities
        if case in _TOOL_CASES and not capabilities.tools:
            pytest.skip("the capabilities offer no tools")
        if case in _MEDIA_CASES:
            image = capabilities.media.image
            if image is None or not image.inline:
                pytest.skip("the capabilities offer no inline images")
            if image.mime_types and "image/png" not in {m.lower() for m in image.mime_types}:
                pytest.skip("the capabilities offer no PNG images")
        if case == "media_tool_result" and not self.supports_media_in_tool_results:
            pytest.skip("the adapter's API takes no media in tool results")
        if case == "reasoning" and not self.supports_reasoning_replay:
            pytest.skip("the adapter's API returns no reasoning data to send back")

    def _adapter(self, case: str) -> Adapter:
        self._skip_unless_supported(case)
        adapter = self.make_adapter(case, self.capabilities)
        assert isinstance(adapter, Adapter)
        assert adapter.capabilities == self.capabilities
        assert isinstance(adapter.replay_scope, str) and adapter.replay_scope
        return adapter

    async def _run(self, case: str, mode: str) -> tuple[Adapter, LLMRequest, LLMResponse]:
        adapter = self._adapter(case)
        request = case_requests(case)[0]
        response = await self._send(adapter, request, mode)
        assert isinstance(response, LLMResponse)
        assert response.model_name
        return adapter, request, response

    async def _fail(self, case: str, mode: str) -> LLMFailure:
        adapter = self._adapter(case)
        with pytest.raises(LLMFailure) as caught:
            await self._send(adapter, case_requests(case)[0], mode)
        failure = caught.value
        assert type(failure) in ALL_ERRORS, (
            f"{type(failure).__name__} is not one of the LLMFailure subclasses"
        )
        return failure

    # ---- answers ----

    async def test_text_reply(self, mode: str) -> None:
        _, _, response = await self._run("text_reply", mode)
        texts = [p for p in response.output.parts if isinstance(p, Text)]
        assert texts and any(p.text.strip() for p in texts)
        assert response.finish_reason == "stop"
        assert response.parsed is None

    async def test_usage_mapped(self, mode: str) -> None:
        _, _, response = await self._run("text_reply", mode)
        assert response.usage is not None
        assert response.usage.input_tokens > 0
        assert response.usage.output_tokens > 0
        _, _, cached = await self._run("cache_boundary", mode)
        assert cached.usage is not None
        assert cached.usage.cached_input_tokens > 0, "cached input tokens were not mapped"

    async def test_tool_call_round_trip(self, mode: str) -> None:
        adapter, request, response = await self._run("tool_call", mode)
        calls = [p for p in response.output.parts if isinstance(p, ToolCall)]
        assert response.finish_reason == "tool_calls"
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
        assert self.tool_choice_on_wire(sent[0]) == "auto"
        assert wire_contains(sent[1], calls[0].id)
        assert wire_contains(sent[1], "2.1 million")

    @pytest.mark.parametrize(
        ("case", "choice"),
        [
            ("tool_choice_required", "required"),
            ("tool_choice_none", "none"),
            ("tool_choice_named", "lookup"),
        ],
    )
    async def test_tool_choice_honoured(self, case: str, choice: str, mode: str) -> None:
        _, _, response = await self._run(case, mode)
        [sent] = self.wire_requests()
        assert self.tool_choice_on_wire(sent) == choice
        calls = [p.name for p in response.output.parts if isinstance(p, ToolCall)]
        if choice == "none":
            assert calls == []
            assert any(isinstance(p, Text) and p.text for p in response.output.parts)
        else:
            assert calls == ["lookup"]

    async def test_structured_output_parsed(self, mode: str) -> None:
        _, _, response = await self._run("structured_output", mode)
        assert isinstance(response.parsed, Answer)
        if self.capabilities.structured_output:
            [sent] = self.wire_requests()
            assert wire_has_schema(sent, Answer), "the output type's schema was not sent"

    async def test_structured_output_tool_call_not_parsed(self, mode: str) -> None:
        _, _, response = await self._run("structured_output_tool_call", mode)
        calls = [p for p in response.output.parts if isinstance(p, ToolCall)]
        assert [c.name for c in calls] == ["lookup"]
        assert response.finish_reason == "tool_calls"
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

    @pytest.mark.parametrize("case", CASES)
    async def test_outputs_carry_the_replay_scope(self, case: str, mode: str) -> None:
        adapter, _, response = await self._run(case, mode)
        assert response.output.replay_scope == adapter.replay_scope

    async def test_reasoning_of_another_replay_scope_is_left_out(self, mode: str) -> None:
        adapter = self._adapter("reasoning")
        llm = LLM(adapter, model="m")
        request = case_requests("reasoning")[0]
        response = await (llm.acall(request) if mode == "async" else _sync(llm.call, request))
        assert response.output.replay_scope == adapter.replay_scope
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

    # ---- failures ----

    @pytest.mark.parametrize("cls", ALL_ERRORS, ids=lambda cls: cls.__name__)
    async def test_error_mapped(self, cls: type[LLMFailure], mode: str) -> None:
        if cls not in self.error_classes:
            pytest.skip(f"the adapter's API does not report {cls.__name__}")
        failure = await self._fail(error_case(cls), mode)
        assert type(failure) is cls
        if self.error_status_codes is None:
            assert isinstance(failure.status_code, int) and 400 <= failure.status_code < 600, (
                f"the HTTP status was not kept: {failure.status_code!r}"
            )
        else:
            assert failure.status_code == self.error_status_codes.get(cls)

    async def test_rate_limit_retry_after_mapped(self, mode: str) -> None:
        if LLMRateLimited not in self.error_classes:
            pytest.skip("the adapter's API does not report LLMRateLimited")
        failure = await self._fail(error_case(LLMRateLimited), mode)
        assert type(failure) is LLMRateLimited
        assert failure.retry_after == self.rate_limit_retry_after

    @pytest.mark.parametrize(
        ("case", "cls"),
        [("error_connection", LLMTransient), ("error_transport_timeout", LLMTimeout)],
    )
    async def test_transport_failures_mapped(
        self, case: str, cls: type[LLMFailure], mode: str
    ) -> None:
        failure = await self._fail(case, mode)
        assert type(failure) is cls
        assert failure.status_code is None

    @pytest.mark.parametrize("case", SDK_RETRIED_CASES)
    async def test_sdk_retries_off(self, case: str, mode: str) -> None:
        cls = _CASE_CLASSES.get(case)
        if cls is not None and cls not in self.error_classes:
            pytest.skip(f"the adapter's API does not report {cls.__name__}")
        await self._fail(case, mode)
        assert len(self.wire_requests()) == 1, "the SDK retried on its own"
