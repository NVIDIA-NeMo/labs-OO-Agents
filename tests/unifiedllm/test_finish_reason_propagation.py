# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests that the provider finish_reason is propagated into LLMResponse.finish_reason.

Regression coverage for #327: LLMResponse.finish_reason used to be hardcoded to
"stop"/"tool_calls" at every client return site, so the provider's real
finish_reason (notably "length" for output-token exhaustion) never reached
callers and CodeAct's max-tokens abort branch was dead in production.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import litellm
import pytest
from litellm.types.utils import ChatCompletionMessageToolCall, Function
from pydantic import BaseModel

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.errors import GenerationError, ProviderRefusalError
from nooa.strategies.codeact import CodeActStrategy
from nooa.strategies.predict import PredictStrategy
from nooa.unifiedllm import (
    CompletionClient,
    FakeLLMClient,
    LLMResponse,
    ResponsesClient,
    RetryConfig,
    create_tool_from_callable,
)
from nooa.unifiedllm.unifiedllm import (
    _map_completion_finish_reason,
    _map_responses_finish_reason,
    _raw_completion_finish_reason,
    _raw_responses_finish_reason,
)


def make_mock_response(
    content: str | None = None,
    reasoning: str | None = None,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
    finish_reason: str | None = None,
) -> litellm.ModelResponse:
    """Create a litellm.ModelResponse for testing with an explicit finish_reason."""
    msg = litellm.Message(
        content=content,
        role="assistant",
        tool_calls=tool_calls,
        reasoning_content=reasoning,
    )
    if finish_reason is None:
        finish_reason = "tool_calls" if tool_calls else "stop"
    choice = litellm.Choices(message=msg, index=0, finish_reason=finish_reason)
    return litellm.ModelResponse(choices=[choice], model="test-model")


def make_tool_call(id: str, name: str, arguments: str) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=id, function=Function(name=name, arguments=arguments), type="function"
    )


def do_thing() -> None:
    """A test tool."""


class _Answer(BaseModel):
    answer: str


class TestMapCompletionFinishReason:
    """Unit tests for the Chat-Completions finish_reason mapper."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("stop", "stop"),
            ("length", "length"),
            ("tool_calls", "tool_calls"),
            ("content_filter", "error"),
            ("refusal", "error"),
            ("error", "error"),
            (None, "stop"),
            ("something_new", "stop"),
        ],
    )
    def test_mapping(self, raw, expected):
        resp = SimpleNamespace(choices=[SimpleNamespace(finish_reason=raw)])
        assert _map_completion_finish_reason(resp) == expected

    def test_malformed_response_defaults_to_stop(self):
        assert _map_completion_finish_reason(SimpleNamespace()) == "stop"
        assert _map_completion_finish_reason(None) == "stop"

    @pytest.mark.parametrize("raw", ["stop", "content_filter", "refusal", "something_new", None])
    def test_raw_reason_is_kept(self, raw):
        resp = SimpleNamespace(choices=[SimpleNamespace(finish_reason=raw)])
        assert _raw_completion_finish_reason(resp) == raw

    def test_raw_reason_of_malformed_response_is_none(self):
        assert _raw_completion_finish_reason(SimpleNamespace()) is None
        assert _raw_completion_finish_reason(None) is None

    @pytest.mark.parametrize(
        "message",
        [
            SimpleNamespace(refusal="I can't help with that."),
            SimpleNamespace(provider_specific_fields={"refusal": "I can't help with that."}),
            {"role": "assistant", "content": None, "refusal": "I can't help with that."},
        ],
    )
    def test_message_refusal_with_stop_is_a_refusal(self, message):
        # OpenAI reports a refusal as finish_reason="stop" plus message.refusal.
        resp = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)])
        assert _raw_completion_finish_reason(resp) == "refusal"
        assert _map_completion_finish_reason(resp) == "error"

    @pytest.mark.parametrize("refusal", [None, ""])
    def test_empty_message_refusal_is_not_a_refusal(self, refusal):
        message = SimpleNamespace(refusal=refusal, provider_specific_fields={"refusal": None})
        resp = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)])
        assert _raw_completion_finish_reason(resp) == "stop"
        assert _map_completion_finish_reason(resp) == "stop"


class TestMapResponsesFinishReason:
    """Unit tests for the Responses-API finish_reason mapper."""

    def test_completed_maps_to_stop(self):
        resp = SimpleNamespace(status="completed", incomplete_details=None)
        assert _map_responses_finish_reason(resp) == "stop"

    def test_incomplete_max_output_tokens_maps_to_length(self):
        resp = SimpleNamespace(
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        )
        assert _map_responses_finish_reason(resp) == "length"

    def test_incomplete_dict_details_maps_to_length(self):
        resp = SimpleNamespace(
            status="incomplete", incomplete_details={"reason": "max_output_tokens"}
        )
        assert _map_responses_finish_reason(resp) == "length"

    def test_incomplete_other_reason_maps_to_error(self):
        resp = SimpleNamespace(
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="content_filter"),
        )
        assert _map_responses_finish_reason(resp) == "error"

    def test_failed_maps_to_error(self):
        resp = SimpleNamespace(status="failed", incomplete_details=None)
        assert _map_responses_finish_reason(resp) == "error"

    def test_missing_status_defaults_to_stop(self):
        assert _map_responses_finish_reason(SimpleNamespace()) == "stop"

    @pytest.mark.parametrize(
        ("status", "details", "expected"),
        [
            ("completed", None, None),
            ("incomplete", SimpleNamespace(reason="content_filter"), "content_filter"),
            ("incomplete", {"reason": "max_output_tokens"}, "max_output_tokens"),
            ("incomplete", None, "incomplete"),
            ("failed", None, "failed"),
            (None, None, None),
        ],
    )
    def test_raw_reason(self, status, details, expected):
        resp = SimpleNamespace(status=status, incomplete_details=details)
        assert _raw_responses_finish_reason(resp) == expected

    @pytest.mark.parametrize(
        "message",
        [
            {"type": "message", "content": [{"type": "refusal", "refusal": "No."}]},
            SimpleNamespace(
                type="message", content=[SimpleNamespace(type="refusal", refusal="No.")]
            ),
        ],
    )
    def test_completed_refusal_block_is_a_refusal(self, message):
        resp = SimpleNamespace(status="completed", incomplete_details=None, output=[message])
        assert _raw_responses_finish_reason(resp) == "refusal"
        assert _map_responses_finish_reason(resp) == "error"

    def test_completed_text_message_is_not_a_refusal(self):
        message = {"type": "message", "content": [{"type": "output_text", "text": "Hi"}]}
        resp = SimpleNamespace(status="completed", incomplete_details=None, output=[message])
        assert _raw_responses_finish_reason(resp) is None
        assert _map_responses_finish_reason(resp) == "stop"


class TestCompletionClientPropagation:
    """The real CompletionClient return path surfaces the provider finish_reason."""

    @pytest.fixture
    def client(self):
        return CompletionClient(model="test-model")

    def test_sync_length_propagates(self, client):
        resp = make_mock_response(content="partial", finish_reason="length")
        with patch("litellm.completion", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "length"

    @pytest.mark.asyncio
    async def test_async_length_propagates(self, client):
        resp = make_mock_response(content="partial", finish_reason="length")
        with patch("litellm.acompletion", new_callable=AsyncMock, return_value=resp):
            out = await client.acall([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "length"

    def test_sync_stop_stays_stop(self, client):
        resp = make_mock_response(content="done", finish_reason="stop")
        with patch("litellm.completion", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "stop"

    def test_content_filter_maps_to_error(self, client):
        resp = make_mock_response(content="", finish_reason="content_filter")
        with patch("litellm.completion", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "error"
        assert out.provider_finish_reason == "content_filter"
        assert out.refused

    def test_openai_message_refusal_is_a_refusal(self, client):
        # LiteLLM keeps OpenAI's message.refusal in provider_specific_fields.
        resp = make_mock_response(content=None, finish_reason="stop")
        resp.choices[0].message.provider_specific_fields = {"refusal": "I can't help with that."}
        with patch("litellm.completion", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "error"
        assert out.provider_finish_reason == "refusal"
        assert out.refused
        assert out.content == "I can't help with that."  # refusal text stays visible

    def test_message_refusal_is_not_an_unknown_provider_field(self, client, caplog):
        resp = make_mock_response(content=None, finish_reason="stop")
        resp.choices[0].message.provider_specific_fields = {"refusal": "I can't help with that."}
        with patch("litellm.completion", return_value=resp):
            client.call([{"role": "user", "content": "Hi"}])
        assert "unrecognized provider field" not in caplog.text

    def test_message_refusal_does_not_replace_real_content(self, client):
        resp = make_mock_response(content="Partial answer.", finish_reason="stop")
        resp.choices[0].message.provider_specific_fields = {"refusal": "I can't help with that."}
        with patch("litellm.completion", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.refused
        assert out.content == "Partial answer."

    @pytest.mark.parametrize("content", [None, "Sorry, I can't help with that."])
    def test_refusal_with_output_model_is_returned_unparsed(self, client, content):
        resp = make_mock_response(content=content, finish_reason="stop")
        resp.choices[0].message.provider_specific_fields = {"refusal": "I can't help with that."}
        with patch("litellm.completion", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}], output_model=_Answer)
        assert out.refused
        assert out.parsed is None

    @pytest.fixture
    def empty_retry_client(self):
        return CompletionClient(
            model="test-model",
            retry_config=RetryConfig(max_retries=2, base_delay=0, retry_on_empty_content=True),
        )

    def test_reasoning_only_refusal_is_not_retried_as_empty_content(self, empty_retry_client):
        resp = make_mock_response(content="", reasoning="thinking", finish_reason="content_filter")
        with patch("litellm.completion", return_value=resp) as mock_completion:
            out = empty_retry_client.call([{"role": "user", "content": "Hi"}])
        assert out.refused
        assert mock_completion.call_count == 1

    @pytest.mark.asyncio
    async def test_async_reasoning_only_refusal_is_not_retried_as_empty_content(
        self, empty_retry_client
    ):
        resp = make_mock_response(content="", reasoning="thinking", finish_reason="content_filter")
        with patch(
            "litellm.acompletion", new_callable=AsyncMock, return_value=resp
        ) as mock_acompletion:
            out = await empty_retry_client.acall([{"role": "user", "content": "Hi"}])
        assert out.refused
        assert mock_acompletion.call_count == 1

    def test_reasoning_only_stop_is_still_retried_as_empty_content(self, empty_retry_client):
        empty = make_mock_response(content="", reasoning="thinking", finish_reason="stop")
        done = make_mock_response(content="done", finish_reason="stop")
        with patch("litellm.completion", side_effect=[empty, done]) as mock_completion:
            out = empty_retry_client.call([{"role": "user", "content": "Hi"}])
        assert out.content == "done"
        assert mock_completion.call_count == 2

    def test_content_filter_with_output_model_is_returned_unparsed(self, client):
        resp = make_mock_response(content="", finish_reason="content_filter")
        with patch("litellm.completion", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}], output_model=_Answer)
        assert out.provider_finish_reason == "content_filter"
        assert out.parsed is None

    def test_stop_is_not_a_refusal(self, client):
        resp = make_mock_response(content="done", finish_reason="stop")
        with patch("litellm.completion", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.provider_finish_reason == "stop"
        assert not out.refused

    def test_sync_length_takes_precedence_over_parsed_tool_calls(self, client):
        tc = make_tool_call("call_1", "do_thing", "{}")
        resp = make_mock_response(content=None, tool_calls=[tc], finish_reason="length")
        with patch("litellm.completion", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "length"
        assert len(out.tool_calls) == 1

    @pytest.mark.asyncio
    async def test_async_length_takes_precedence_over_parsed_tool_calls(self, client):
        tc = make_tool_call("call_1", "do_thing", "{}")
        resp = make_mock_response(content=None, tool_calls=[tc], finish_reason="length")
        with patch("litellm.acompletion", new_callable=AsyncMock, return_value=resp):
            out = await client.acall([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "length"
        assert len(out.tool_calls) == 1

    def test_sync_length_takes_precedence_over_xml_tool_fallback(self, client):
        resp = make_mock_response(
            content='<tool_call>{"name":"do_thing","arguments":{}}</tool_call>',
            finish_reason="length",
        )
        with patch("litellm.completion", return_value=resp):
            out = client.call(
                [{"role": "user", "content": "Hi"}],
                tools=[create_tool_from_callable(do_thing)],
            )
        assert out.finish_reason == "length"
        assert len(out.tool_calls) == 1

    @pytest.mark.asyncio
    async def test_async_length_takes_precedence_over_xml_tool_fallback(self, client):
        resp = make_mock_response(
            content='<tool_call>{"name":"do_thing","arguments":{}}</tool_call>',
            finish_reason="length",
        )
        with patch("litellm.acompletion", new_callable=AsyncMock, return_value=resp):
            out = await client.acall(
                [{"role": "user", "content": "Hi"}],
                tools=[create_tool_from_callable(do_thing)],
            )
        assert out.finish_reason == "length"
        assert len(out.tool_calls) == 1

    def test_sync_tool_call_preserves_accompanying_text(self, client):
        tc = make_tool_call("call_1", "do_thing", "{}")
        resp = make_mock_response(content="I will use the tool.", tool_calls=[tc])
        with patch("litellm.completion", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.content == "I will use the tool."

    def test_sync_tool_call_normalizes_missing_arguments(self, client):
        tc = make_tool_call("call_1", "do_thing", "{}")
        tc.function.arguments = None  # type: ignore[assignment]
        response = make_mock_response(content=None, tool_calls=[tc])

        with patch("litellm.completion", return_value=response):
            out = client.call([{"role": "user", "content": "Hi"}])

        assert out.tool_calls[0].arguments == ""

    @pytest.mark.asyncio
    async def test_async_tool_call_preserves_accompanying_text(self, client):
        tc = make_tool_call("call_1", "do_thing", "{}")
        resp = make_mock_response(content="I will use the tool.", tool_calls=[tc])
        with patch("litellm.acompletion", new_callable=AsyncMock, return_value=resp):
            out = await client.acall([{"role": "user", "content": "Hi"}])
        assert out.content == "I will use the tool."


def _make_responses_api_response(status: str, reason: str | None = None):
    """Fake a litellm Responses-API response with a given status/reason."""
    details = SimpleNamespace(reason=reason) if reason is not None else None
    return SimpleNamespace(
        output=[],  # no message/tool items -> empty text, no tool calls
        usage=None,
        status=status,
        incomplete_details=details,
    )


def _make_incomplete_responses_tool_response():
    return SimpleNamespace(
        output=[
            {"type": "function_call", "call_id": "call_1", "name": "do_thing", "arguments": "{}"}
        ],
        usage=None,
        status="incomplete",
        incomplete_details=SimpleNamespace(reason="max_output_tokens"),
    )


def _make_responses_tool_response(text: str):
    return SimpleNamespace(
        output=[
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            },
            {"type": "function_call", "call_id": "call_1", "name": "do_thing", "arguments": "{}"},
        ],
        usage=None,
        status="completed",
        incomplete_details=None,
    )


def _make_responses_refusal_response():
    return SimpleNamespace(
        output=[
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "refusal", "refusal": "I can't help with that."}],
            }
        ],
        usage=None,
        status="completed",
        incomplete_details=None,
    )


class TestResponsesClientPropagation:
    """The real ResponsesClient return path surfaces the derived finish_reason."""

    @pytest.fixture
    def client(self):
        return ResponsesClient(model="test-model")

    def test_sync_incomplete_max_output_tokens_maps_to_length(self, client):
        resp = _make_responses_api_response("incomplete", "max_output_tokens")
        with patch("litellm.responses", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "length"

    @pytest.mark.asyncio
    async def test_async_incomplete_max_output_tokens_maps_to_length(self, client):
        resp = _make_responses_api_response("incomplete", "max_output_tokens")
        with patch("litellm.aresponses", new_callable=AsyncMock, return_value=resp):
            out = await client.acall([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "length"

    def test_sync_completed_maps_to_stop(self, client):
        resp = _make_responses_api_response("completed")
        with patch("litellm.responses", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "stop"

    def test_sync_failed_maps_to_error(self, client):
        resp = _make_responses_api_response("failed")
        with patch("litellm.responses", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "error"
        assert out.provider_finish_reason == "failed"
        assert not out.refused

    def test_sync_completed_refusal_block_is_a_refusal(self, client):
        resp = _make_responses_refusal_response()
        with patch("litellm.responses", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "error"
        assert out.provider_finish_reason == "refusal"
        assert out.refused
        assert out.content == "I can't help with that."  # refusal text stays visible

    def test_refusal_block_with_output_model_is_returned_unparsed(self, client):
        resp = _make_responses_refusal_response()
        with patch("litellm.responses", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}], output_model=_Answer)
        assert out.refused
        assert out.parsed is None

    def test_sync_content_filter_is_a_refusal(self, client):
        resp = _make_responses_api_response("incomplete", "content_filter")
        with patch("litellm.responses", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "error"
        assert out.provider_finish_reason == "content_filter"
        assert out.refused

    def test_sync_length_takes_precedence_over_parsed_tool_calls(self, client):
        resp = _make_incomplete_responses_tool_response()
        with patch("litellm.responses", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "length"
        assert len(out.tool_calls) == 1

    @pytest.mark.asyncio
    async def test_async_length_takes_precedence_over_parsed_tool_calls(self, client):
        resp = _make_incomplete_responses_tool_response()
        with patch("litellm.aresponses", new_callable=AsyncMock, return_value=resp):
            out = await client.acall([{"role": "user", "content": "Hi"}])
        assert out.finish_reason == "length"
        assert len(out.tool_calls) == 1

    def test_sync_tool_call_preserves_accompanying_text(self, client):
        resp = _make_responses_tool_response("I will use the tool.")
        with patch("litellm.responses", return_value=resp):
            out = client.call([{"role": "user", "content": "Hi"}])
        assert out.content == "I will use the tool."

    @pytest.mark.asyncio
    async def test_async_tool_call_preserves_accompanying_text(self, client):
        resp = _make_responses_tool_response("I will use the tool.")
        with patch("litellm.aresponses", new_callable=AsyncMock, return_value=resp):
            out = await client.acall([{"role": "user", "content": "Hi"}])
        assert out.content == "I will use the tool."


class TestCodeActAbortOnRealLengthPath:
    """End-to-end: a real CompletionClient truncation triggers CodeAct's abort."""

    @pytest.mark.asyncio
    async def test_length_from_real_client_triggers_generation_error(self):
        # Empty content + provider finish_reason="length": the reasoning model
        # burned all output tokens. The mapped finish_reason must reach CodeAct's
        # abort branch instead of the generic empty-response retry loop.
        length_response = make_mock_response(content="", finish_reason="length")

        real_llm = CompletionClient(model="test-model")

        class TestAgent(Agent, llm=real_llm):
            @strategy(CodeActStrategy(config=CodeActConfig(max_retries=3, max_iterations=10)))
            async def my_task(self) -> str:
                """A task."""
                ...

        agent_instance = TestAgent(llm=real_llm)

        with patch(
            "litellm.acompletion", new_callable=AsyncMock, return_value=length_response
        ) as mock_acompletion:
            with pytest.raises(GenerationError, match="max_tokens"):
                await agent_instance.my_task()

        # Not the empty-response retry loop: the first call plus at most two
        # "your reply was cut off" nudges, then the GenerationError (#447).
        assert mock_acompletion.call_count == 3

    @pytest.mark.asyncio
    async def test_truncated_tool_call_is_never_executed(self):
        length_response = make_mock_response(
            content="",
            tool_calls=[make_tool_call("call_1", "execute_python", '{"code":"x = 42"}')],
            finish_reason="length",
        )
        real_llm = CompletionClient(model="test-model")

        class TestAgent(Agent, llm=real_llm):
            @strategy(CodeActStrategy(config=CodeActConfig(max_retries=3, max_iterations=10)))
            async def my_task(self) -> str:
                """A task."""
                ...

        agent_instance = TestAgent(llm=real_llm)
        with patch(
            "litellm.acompletion", new_callable=AsyncMock, return_value=length_response
        ) as mock_acompletion:
            with pytest.raises(GenerationError, match="max_tokens"):
                await agent_instance.my_task()

        assert mock_acompletion.call_count == 3  # first call + two nudges (#447)
        assert all(
            event.event_type != "ToolCallEvent" for event in agent_instance.event_manager.values()
        )

    @pytest.mark.asyncio
    async def test_real_client_preserves_tool_turn_without_mutating_execution(self):
        first_response = make_mock_response(
            content="I will calculate this.",
            tool_calls=[make_tool_call("call_1", "execute_python", '{"code":"x = 42"}')],
        )
        final_response = make_mock_response(
            tool_calls=[make_tool_call("call_2", "return_result", '{"result":"done"}')]
        )
        real_llm = CompletionClient(model="test-model")

        class TestAgent(Agent, llm=real_llm):
            @strategy(CodeActStrategy(config=CodeActConfig(max_retries=3, max_iterations=10)))
            async def my_task(self) -> str:
                """A task."""
                ...

        agent_instance = TestAgent(llm=real_llm)
        with patch(
            "litellm.acompletion",
            new_callable=AsyncMock,
            side_effect=[first_response, final_response],
        ):
            assert await agent_instance.my_task() == "done"

        events = agent_instance.event_manager.values()
        from nooa.context_blocks.events import ToolCallEvent

        first_output = next(event for event in events if isinstance(event, LLMResponse))
        execution = next(
            event
            for event in events
            if isinstance(event, ToolCallEvent) and event.name == "execute_python"
        )
        assert first_output.content == "I will calculate this."
        assert execution.arguments == {"code": "x = 42"}


class TestCodeActProviderRefusal:
    """End-to-end: a provider refusal raises a clear ProviderRefusalError (#672)."""

    @pytest.mark.asyncio
    async def test_content_filter_from_real_client_raises_refusal_error(self):
        refused = make_mock_response(content="", finish_reason="content_filter")
        real_llm = CompletionClient(model="test-model")

        class TestAgent(Agent, llm=real_llm):
            @strategy(CodeActStrategy(config=CodeActConfig(max_retries=3, max_iterations=10)))
            async def my_task(self) -> str:
                """A task."""
                ...

        agent_instance = TestAgent(llm=real_llm)
        with patch(
            "litellm.acompletion", new_callable=AsyncMock, return_value=refused
        ) as mock_acompletion:
            with pytest.raises(ProviderRefusalError, match="refused this request") as info:
                await agent_instance.my_task()

        assert info.value.provider_finish_reason == "content_filter"
        assert "change the history" in str(info.value)
        assert isinstance(info.value, GenerationError)  # existing handlers still catch it
        assert mock_acompletion.call_count == 1  # resending the same history is pointless

    @pytest.mark.asyncio
    async def test_completed_responses_refusal_raises_refusal_error(self):
        real_llm = ResponsesClient(model="test-model")

        class TestAgent(Agent, llm=real_llm):
            @strategy(CodeActStrategy(config=CodeActConfig(max_retries=3, max_iterations=10)))
            async def my_task(self) -> str:
                """A task."""
                ...

        agent_instance = TestAgent(llm=real_llm)
        with patch(
            "litellm.aresponses",
            new_callable=AsyncMock,
            return_value=_make_responses_refusal_response(),
        ) as mock_aresponses:
            with pytest.raises(ProviderRefusalError) as info:
                await agent_instance.my_task()

        assert info.value.provider_finish_reason == "refusal"
        assert mock_aresponses.call_count == 1

    @pytest.mark.asyncio
    async def test_other_provider_error_keeps_incomplete_message(self):
        failed = LLMResponse(
            raw_response=None, content="", finish_reason="error", provider_finish_reason="failed"
        )
        fake_llm = FakeLLMClient(scripted_responses=[failed])

        class TestAgent(Agent, llm=fake_llm):
            @strategy(CodeActStrategy(config=CodeActConfig(max_retries=3, max_iterations=10)))
            async def my_task(self) -> str:
                """A task."""
                ...

        agent_instance = TestAgent(llm=fake_llm)
        with pytest.raises(GenerationError, match="incomplete response") as info:
            await agent_instance.my_task()

        assert not isinstance(info.value, ProviderRefusalError)


class TestPredictProviderRefusal:
    """Predict fails fast on a refusal instead of retrying it as a parse error."""

    @pytest.mark.asyncio
    async def test_refusal_raises_refusal_error_without_retry(self):
        resp = make_mock_response(content=None, finish_reason="stop")
        resp.choices[0].message.provider_specific_fields = {"refusal": "I can't help with that."}
        real_llm = CompletionClient(model="test-model")

        class TestAgent(Agent, llm=real_llm):
            @strategy(PredictStrategy())
            async def answer(self, question: str) -> _Answer:
                """Answer the question."""
                ...

        agent_instance = TestAgent(llm=real_llm)
        with patch(
            "litellm.acompletion", new_callable=AsyncMock, return_value=resp
        ) as mock_acompletion:
            with pytest.raises(ProviderRefusalError, match="refused this request") as info:
                await agent_instance.answer("Hi")

        assert info.value.provider_finish_reason == "refusal"
        assert mock_acompletion.call_count == 1
