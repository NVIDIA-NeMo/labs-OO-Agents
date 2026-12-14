# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stable-prefix boundaries from dynamic context to provider wire payload."""

import copy
import json
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock, patch

import httpx
import litellm
import pytest

from nooa.context_blocks import DynamicLiveContext, RenderConfig
from nooa.context_blocks.events import UserEvent
from nooa.context_blocks.exceptions import UnsupportedContextLayout
from nooa.context_blocks.formatter import OpenAIProviderFormatter, XMLBlockFormatter
from nooa.context_blocks.models import (
    BlockMetadata,
    RenderedMessage,
    Role,
)
from nooa.context_blocks.renderer import RenderResult, render_context
from nooa.context_view import Block
from nooa.llm_types import AssistantReasoning, LLMResponse
from nooa.unifiedllm import CacheBoundary, CompletionClient, ResponsesClient
from nooa.unifiedllm.chat_parts import capture_chat_parts
from nooa.unifiedllm.replay_state import (
    prepare_chat_messages,
    replay_scope,
)
from nooa.unifiedllm.response_parts import capture_parts


def _render_result(dynamic: str) -> RenderResult:
    event = UserEvent(content="solve this", tag="1")
    blocks = [
        Block(
            key="instructions",
            content="stable instructions",
            role=Role.SYSTEM,
            metadata=BlockMetadata(static=True),
        ),
        event.model_copy(update={"tag": "1"}),
        CacheBoundary(),
        Block(
            key="live_state",
            content=dynamic,
            role=Role.USER,
            metadata=BlockMetadata(static=False, user_block=True),
        ),
    ]
    return render_context(
        blocks,
        block_formatter=XMLBlockFormatter(),
        provider_formatter=OpenAIProviderFormatter(),
    )


def _render(dynamic: str) -> list[dict]:
    return _render_result(dynamic).output


def _responses_output() -> SimpleNamespace:
    return SimpleNamespace(
        output=[
            {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok"}],
            }
        ],
        output_text="ok",
        status="completed",
        usage=None,
    )


def test_cached_renderer_passes_a_typed_boundary_with_a_public_json_view() -> None:
    messages = _render("state-a")

    assert messages[-2] == CacheBoundary()
    assert "nooa_cache_boundary" not in messages[-1]
    assert "state-a" in messages[-1]["content"]
    assert json.loads(json.dumps([dict(m) for m in messages]))[-2] == dict(messages[-2])


def test_boundary_is_readonly_and_public_projection_is_detached():
    boundary = CacheBoundary()
    assert boundary["role"] == "metadata"
    assert boundary.get("content") is None
    assert len(boundary) == 2
    with pytest.raises(TypeError):
        boundary["role"] = "user"
    public = boundary.public_message()
    public["role"] = "user"
    assert boundary["role"] == "metadata"


def test_boundary_has_the_same_sdk_and_mapping_surface_as_its_public_dict():
    from collections.abc import Mapping

    import litellm
    from pydantic import ValidationError

    boundary = CacheBoundary()
    public = {"role": "metadata", "nooa_cache_boundary": True}
    assert isinstance(boundary, Mapping)
    assert dict(boundary) == boundary.model_dump() == public
    assert json.loads(boundary.model_dump_json()) == public
    assert list(boundary.items()) == list(public.items())
    assert list(boundary.values()) == list(public.values())
    assert "content" not in boundary
    with pytest.raises(KeyError):
        boundary["content"]
    with pytest.raises(ValidationError, match="frozen"):
        boundary.role = "user"

    suffix = {"role": "user", "content": "hello"}
    model = "anthropic/claude-3-5-sonnet-20240620"
    assert litellm.token_counter(model=model, messages=[boundary, suffix]) == litellm.token_counter(
        model=model, messages=[public, suffix]
    )


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_fake_client_consumes_boundaries_like_provider_clients(asynchronous):
    from nooa.unifiedllm import FakeLLMClient

    client = FakeLLMClient()
    message = {"role": "user", "content": "live"}
    history = [CacheBoundary(), message]
    if asynchronous:
        await client.acall(history)
    else:
        client.call(history)
    assert client.last_messages == [message]
    assert json.loads(json.dumps(client.last_messages)) == [message]
    assert isinstance(history[0], CacheBoundary)


def test_edited_relay_boundary_is_not_reinterpreted_as_cache_policy():
    from nooa.nemo_relay_middleware import _reconcile_messages

    boundary = CacheBoundary()
    public = boundary.public_message()
    public["nooa_cache_boundary"] = False
    messages = _reconcile_messages([boundary], [public])
    assert messages[0] is public
    with ResponsesClient("openai/gpt-5.6") as client:
        with pytest.raises(ValueError, match="Pass CacheBoundary"):
            client._transform_messages(messages)


def test_renderer_emits_a_standalone_boundary_before_provider_formatting():
    result = _render_result("state-a")
    assert [message.role for message in result.messages] == [
        Role.SYSTEM,
        Role.USER,
        Role.METADATA,
        Role.USER,
    ]
    boundary = result.messages[-2]
    assert isinstance(boundary.replay_message, CacheBoundary)
    assert result.output[-2] is boundary.replay_message
    assert boundary.content is None
    assert type(result.messages[-1]) is RenderedMessage
    assert "state-a" in result.messages[-1].content
    assert "cache_boundary_before" not in RenderedMessage.model_fields
    # Changing live state changes neither the boundary nor the history before it.
    assert result.messages[:-1] == _render_result("state-b").messages[:-1]


def test_boundary_formats_without_a_following_message():
    boundary = CacheBoundary()
    block = RenderedMessage(role=Role.METADATA, replay_message=boundary)
    assert OpenAIProviderFormatter().format([block])[0] is boundary


def test_boundary_beside_readonly_response_preserves_identity_and_native_parts():
    scope = "responses:openai:test"
    items = [{"type": "reasoning", "encrypted_content": "opaque"}]
    turn = LLMResponse(parts=capture_parts(items, scope), replay_scope=scope)
    messages = OpenAIProviderFormatter().format(
        [
            RenderedMessage(role=Role.METADATA, replay_message=CacheBoundary()),
            RenderedMessage(
                role=Role.ASSISTANT,
                content=turn.content,
                reasoning=turn.reasoning,
                replay_message=turn,
            ),
        ]
    )
    assert messages[0] == CacheBoundary()
    assert messages[1] is turn
    with ResponsesClient("openai/gpt-5.6", cache_breakpoint="openai") as client:
        projected, instructions = client._transform_messages(messages, scope)
        wire, _, _ = client._prepare_cache_boundary(
            projected, responses=True, instructions=instructions
        )
    assert wire == items


def test_rendered_message_serialization_excludes_private_transport_fields() -> None:
    message = RenderedMessage(
        role=Role.ASSISTANT,
        content="public",
        replay_message=LLMResponse(parts=()),
        reasoning="private reasoning",
    )

    dumped = message.model_dump()
    assert "llm_state" not in dumped
    assert "reasoning" not in dumped
    assert "cache_boundary_before" not in dumped
    assert "opaque" not in message.model_dump_json()


def test_cache_mapping_must_match_the_client_api_style() -> None:
    with pytest.raises(ValueError, match="CompletionClient.*'anthropic'"):
        CompletionClient(model="openai/gpt-5.6", cache_breakpoint="openai")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ResponsesClient.*'openai'"):
        ResponsesClient(
            model="anthropic/claude-sonnet-4",
            cache_breakpoint="anthropic",  # type: ignore[arg-type]
        )


def test_dropped_opaque_assistant_preserves_its_cache_boundary() -> None:
    messages = [
        {"role": "user", "content": "stable"},
        CacheBoundary(),
        LLMResponse(
            parts=(
                AssistantReasoning(
                    native={"thinking_blocks": {"type": "redacted_thinking", "data": "opaque"}}
                ),
            ),
            replay_scope="chat:anthropic:test",
        ),
        {"role": "user", "content": "live state"},
    ]
    prepared = prepare_chat_messages(messages, None)
    with CompletionClient(
        model="anthropic/claude-sonnet-4-5", cache_breakpoint="anthropic"
    ) as client:
        wire, _, _ = client._prepare_cache_boundary(prepared, responses=False)

    assert wire == [
        {
            "role": "user",
            "content": [{"type": "text", "text": "stable", "cache_control": {"type": "ephemeral"}}],
        },
        {"role": "user", "content": "live state"},
    ]


@pytest.mark.parametrize("static_prefix", [False, True])
def test_dynamic_system_messages_remain_after_the_cache_boundary(static_prefix: bool) -> None:
    prefix = [{"role": "system", "content": "stable instructions"}] if static_prefix else []
    with ResponsesClient(model="openai/gpt-5.6", cache_breakpoint="openai") as client:
        transformed, instructions = client._transform_messages(
            [
                *prefix,
                CacheBoundary(),
                {"role": "system", "content": "live state"},
                {"role": "system", "content": "more live state"},
            ]
        )
        assert instructions == ("stable instructions" if static_prefix else None)
        wire, instructions, enabled = client._prepare_cache_boundary(
            transformed, responses=True, instructions=instructions
        )

    assert enabled is True
    assert instructions is None
    assert wire[-2:] == [
        {"role": "system", "content": [{"type": "input_text", "text": "live state"}]},
        {"role": "system", "content": [{"type": "input_text", "text": "more live state"}]},
    ]
    if static_prefix:
        assert wire[0]["content"][0] == {
            "type": "input_text",
            "text": "stable instructions",
            "prompt_cache_breakpoint": {"mode": "explicit"},
        }
    else:
        assert "prompt_cache_breakpoint" not in repr(wire)


def test_boundary_consumption_preserves_ordinary_empty_messages_and_private_state() -> None:
    boundary = CacheBoundary()
    with ResponsesClient(model="openai/gpt-5.6", cache_breakpoint="openai") as client:
        messages, _, enabled = client._prepare_cache_boundary(
            [{}, boundary, {"role": "user", "content": "live state"}], responses=True
        )

    assert enabled is True
    assert messages[0] == {}
    assert type(messages[1]) is dict
    assert "nooa_cache_boundary" not in messages[1]


def test_multiple_cache_boundaries_fail_loudly() -> None:
    messages: list[dict] = [
        CacheBoundary(),
        CacheBoundary(),
    ]
    with ResponsesClient(model="openai/gpt-5.6", cache_breakpoint="openai") as client:
        with pytest.raises(UnsupportedContextLayout, match="more than one cache boundary"):
            client._prepare_cache_boundary(messages, responses=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("api_style", ["chat", "responses"])
async def test_cache_mapping_rejects_per_call_model_overrides(api_style: str) -> None:
    if api_style == "chat":
        client = CompletionClient(model="anthropic/claude-sonnet-4-5", cache_breakpoint="anthropic")
        target = "litellm.acompletion"
    else:
        client = ResponsesClient(model="openai/gpt-5.6", cache_breakpoint="openai")
        target = "litellm.aresponses"

    try:
        with patch(target, new_callable=AsyncMock) as request:
            with pytest.raises(ValueError, match="per-call model override"):
                await client.acall(_render("state-a"), model="openai/a-different-model")
        request.assert_not_awaited()
    finally:
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra_body", "message"),
    [
        ([], "extra_body must be a mapping"),
        (
            {"prompt_cache_options": "explicit"},
            "extra_body.prompt_cache_options must be a mapping",
        ),
    ],
)
async def test_openai_cache_config_rejects_malformed_mappings(
    extra_body: object, message: str
) -> None:
    client = ResponsesClient(model="openai/gpt-5.6", cache_breakpoint="openai")
    try:
        with patch("litellm.aresponses", new_callable=AsyncMock) as request:
            with pytest.raises(ValueError, match=message):
                await client.acall(_render("state-a"), extra_body=extra_body)
        request.assert_not_awaited()
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_marks_the_stable_prefix_before_dynamic_context() -> None:
    client = ResponsesClient(model="openai/gpt-5.6", api_key="test", cache_breakpoint="openai")
    try:
        with patch("litellm.aresponses", new_callable=AsyncMock) as request:
            request.return_value = _responses_output()
            await client.acall(_render("state-a"))
            await client.acall(_render("state-b"))

        first, second = (call.kwargs for call in request.await_args_list)
        assert first["extra_body"]["prompt_cache_options"] == {"mode": "explicit"}
        assert first["input"][:-1] == second["input"][:-1]
        assert first["input"][-1] != second["input"][-1]
        assert first["input"][-2]["content"][-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
        assert "prompt_cache_breakpoint" not in repr(first["input"][-1]["content"])
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_boundary_is_inert_with_explicit_marker_opt_out() -> None:
    client = ResponsesClient(model="openai/gpt-5.6", api_key="test", cache_breakpoint=None)
    try:
        with patch("litellm.aresponses", new_callable=AsyncMock) as request:
            request.return_value = _responses_output()
            await client.acall(_render("state-a"))
        assert request.await_args is not None
        sent = request.await_args.kwargs
        assert "extra_body" not in sent
        assert "prompt_cache_breakpoint" not in repr(sent["input"])
        assert not any("nooa_cache_boundary" in item for item in sent["input"])
    finally:
        await client.aclose()


def test_openai_can_mark_a_system_only_stable_prefix() -> None:
    rendered = _render("state-a")
    rendered.pop(1)  # no history yet: stable instructions + volatile suffix
    with ResponsesClient(model="openai/gpt-5.6", cache_breakpoint="openai") as client:
        transformed, instructions = client._transform_messages(rendered)
        messages, instructions, enabled = client._prepare_cache_boundary(
            transformed, responses=True, instructions=instructions
        )

    assert enabled is True
    assert instructions is None
    assert messages[0]["role"] == "system"
    assert messages[0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert "state-a" in messages[-1]["content"][0]["text"]


def test_openai_falls_back_to_instructions_behind_ineligible_output() -> None:
    with ResponsesClient(model="openai/gpt-5.6", cache_breakpoint="openai") as client:
        messages, instructions, enabled = client._prepare_cache_boundary(
            [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "stable output"}],
                },
                CacheBoundary(),
                {"role": "user", "content": "live state"},
            ],
            responses=True,
            instructions="stable instructions",
        )

    assert enabled is True
    assert instructions is None
    assert messages[0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert messages[1]["content"][0] == {"type": "output_text", "text": "stable output"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stable_prefix", [False, True])
async def test_openai_fields_reach_the_serialized_http_body(stable_prefix: bool) -> None:
    bodies: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "model": "gpt-5.6",
                "output": [
                    {
                        "id": "msg_test",
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                    }
                ],
                "parallel_tool_calls": False,
                "store": False,
                "tools": [],
                "usage": {
                    "input_tokens": 1000,
                    "input_tokens_details": {
                        "cached_tokens": 500,
                        "cache_write_tokens": 250,
                    },
                    "output_tokens": 100,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 1100,
                },
            },
        )

    client = ResponsesClient(
        model="openai/gpt-5.6",
        api_key="test",
        base_url="https://example.test/v1",
        cache_breakpoint="openai",
    )
    assert client._http is not None
    await client._http.httpx_async.aclose()
    transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    client._http.httpx_async = transport
    client._http.async_client.client = transport
    try:
        messages = (
            _render("state-a")
            if stable_prefix
            else [
                CacheBoundary(),
                {"role": "user", "content": "changing state"},
            ]
        )
        response = await client.acall(messages)
    finally:
        await client.aclose()

    assert bodies[0]["prompt_cache_options"] == {"mode": "explicit"}
    if stable_prefix:
        assert bodies[0]["input"][-2]["content"][-1]["prompt_cache_breakpoint"] == {
            "mode": "explicit"
        }
    else:
        assert bodies[0]["input"] == [
            {"role": "user", "content": [{"type": "input_text", "text": "changing state"}]}
        ]
    assert "cache_boundary" not in repr(bodies[0])
    assert response.usage is not None
    assert response.usage.cached_input_tokens == 500
    assert response.usage.cache_write_input_tokens == 250
    hidden_cost = response.raw_response._hidden_params["response_cost"]
    assert isinstance(hidden_cost, (int, float)) and hidden_cost > 0
    assert response.usage.cost_usd == hidden_cost


@pytest.mark.asyncio
async def test_anthropic_breakpoint_survives_user_message_coalescing() -> None:
    bodies: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 2, "output_tokens": 1},
            },
        )

    client = CompletionClient(
        model="anthropic/claude-sonnet-4-5",
        api_key="test",
        api_base="https://example.test",
        cache_breakpoint="anthropic",
    )
    assert client._http is not None
    await client._http.httpx_async.aclose()
    transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    client._http.httpx_async = transport
    client._http.async_client.client = transport
    try:
        await client.acall(_render("state-a"))
        system_only = _render("state-b")
        system_only.pop(1)
        await client.acall(system_only)
    finally:
        await client.aclose()

    content = bodies[0]["messages"][0]["content"]
    assert "solve this" in content[0]["text"]
    assert content[0]["cache_control"] == {"type": "ephemeral"}
    assert "state-a" in content[1]["text"]
    assert "cache_control" not in content[1]
    assert bodies[1]["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "state-b" in bodies[1]["messages"][0]["content"][0]["text"]
    assert "cache_control" not in bodies[1]["messages"][0]["content"][0]


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_breakpoint", [None, "anthropic"])
async def test_anthropic_rejects_late_system_context_before_transport(
    cache_breakpoint: Literal["anthropic"] | None,
) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise AssertionError("invalid Anthropic context reached the HTTP transport")

    client = CompletionClient(
        model="anthropic/claude-sonnet-4-5",
        api_key="test",
        api_base="https://example.test",
        cache_breakpoint=cache_breakpoint,
    )
    assert client._http is not None
    await client._http.httpx_async.aclose()
    transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    client._http.httpx_async = transport
    client._http.async_client.client = transport
    messages = [
        {"role": "user", "content": "stable user context"},
        CacheBoundary(),
        {"role": "system", "content": "volatile system context"},
    ]
    try:
        with pytest.raises(
            UnsupportedContextLayout,
            match="all system context before conversation messages",
        ):
            await client.acall(messages)
    finally:
        await client.aclose()

    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("with_text", [False, True])
@pytest.mark.parametrize("media", ["image", "file"])
async def test_multimodal_breakpoint_reaches_provider_http(provider, with_text, media):
    bodies = []

    def respond(request):
        bodies.append(json.loads(request.content))
        if provider == "anthropic":
            return httpx.Response(
                200,
                json={
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 2, "output_tokens": 1},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "model": "gpt-5.6",
                "output": [
                    {
                        "id": "msg_test",
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                    }
                ],
                "parallel_tool_calls": False,
                "tools": [],
            },
        )

    png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/a9sAAAAASUVORK5CYII="
    if provider == "openai":
        client = ResponsesClient(
            "openai/gpt-5.6",
            api_key="test",
            api_base="https://example.test/v1",
            cache_breakpoint="openai",
            media_inputs=["image", "pdf"],
        )
        block = (
            {"type": "input_image", "image_url": png}
            if media == "image"
            else {
                "type": "input_file",
                "file_data": "data:application/pdf;base64,JVBERi0xLjQKJSVFT0YK",
                "filename": "test.pdf",
            }
        )
        marker = "prompt_cache_breakpoint"
    else:
        client = CompletionClient(
            "anthropic/claude-sonnet-4-5",
            api_key="test",
            api_base="https://example.test",
            cache_breakpoint="anthropic",
            media_inputs=["image", "pdf"],
        )
        block = (
            {"type": "image_url", "image_url": {"url": png}}
            if media == "image"
            else {
                "type": "file",
                "file": {
                    "filename": "test.pdf",
                    "file_data": "data:application/pdf;base64,JVBERi0xLjQKJSVFT0YK",
                },
            }
        )
        marker = "cache_control"
    content = ([{"type": "text", "text": "stable description"}] if with_text else []) + [block]
    original = [
        {"role": "user", "content": content},
        CacheBoundary(),
        {"role": "user", "content": "live state"},
    ]
    before = json.dumps([dict(message) for message in original])
    await client._http.httpx_async.aclose()
    transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    client._http.httpx_async = transport
    client._http.async_client.client = transport
    try:
        await client.acall(original)
    finally:
        await client.aclose()

    messages = bodies[0]["input" if provider == "openai" else "messages"]
    blocks = [part for message in messages for part in message["content"] if isinstance(part, dict)]
    marked = [part for part in blocks if marker in part]
    assert len(marked) == 1
    assert marked[0]["type"] == (
        f"input_{media}" if provider == "openai" else "image" if media == "image" else "document"
    )
    assert marked[0][marker] == (
        {"mode": "explicit"} if provider == "openai" else {"type": "ephemeral"}
    )
    assert json.dumps([dict(message) for message in original]) == before


def test_openai_skips_assistant_output_and_marks_latest_input() -> None:
    boundary = CacheBoundary()
    with ResponsesClient(model="openai/gpt-5.6", cache_breakpoint="openai") as client:
        messages, _, enabled = client._prepare_cache_boundary(
            [
                {"role": "user", "content": "stable input"},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "prior answer"}],
                },
                boundary,
                {"role": "user", "content": "live state"},
            ],
            responses=True,
        )

    assert enabled is True
    assert messages[0]["content"][-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert "prompt_cache_breakpoint" not in messages[1]["content"][0]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_tool_call", [False, True])
async def test_anthropic_boundary_skips_assistants_without_public_content(with_tool_call) -> None:
    bodies = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 2, "output_tokens": 1},
            },
        )

    client = CompletionClient(
        model="anthropic/claude-sonnet-4-5",
        api_key="test",
        api_base="https://example.test",
        cache_breakpoint="anthropic",
    )
    assistant = {"role": "assistant", "content": None if with_tool_call else ""}
    suffix = {"role": "user", "content": "live state"}
    if with_tool_call:
        assistant["tool_calls"] = [
            {"id": "c1", "type": "function", "function": {"name": "run", "arguments": "{}"}}
        ]
        suffix = {"role": "tool", "tool_call_id": "c1", "content": "live result"}
    thinking = [{"type": "thinking", "thinking": "Check the inputs.", "signature": "sig"}]
    scope = replay_scope(client.model, "chat", {})
    turn = LLMResponse(
        parts=capture_chat_parts({**assistant, "thinking_blocks": thinking}, scope),
        replay_scope=scope,
    )
    assert client._http is not None
    await client._http.httpx_async.aclose()
    transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    client._http.httpx_async = transport
    client._http.async_client.client = transport
    try:
        await client.acall(
            [
                {"role": "user", "content": "stable input"},
                turn,
                CacheBoundary(),
                suffix,
            ]
        )
    finally:
        await client.aclose()

    messages = bodies[0]["messages"]
    assert messages[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in repr(messages[1:])
    assert messages[1]["content"][0] == thinking[0]


def test_openai_can_mark_a_stable_function_result() -> None:
    boundary = CacheBoundary()
    with ResponsesClient(model="openai/gpt-5.6", cache_breakpoint="openai") as client:
        messages, _, enabled = client._prepare_cache_boundary(
            [
                {"type": "function_call_output", "call_id": "c1", "output": "done"},
                boundary,
                {"role": "user", "content": "live state"},
            ],
            responses=True,
        )

    assert enabled is True
    assert messages[0]["output"][-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}


def test_replay_expansion_stays_inside_the_stable_prefix() -> None:
    scope = "responses:openai:sha256:test"
    call = {"type": "function_call", "call_id": "c1", "name": "run", "arguments": "{}"}
    turn = LLMResponse(
        parts=capture_parts([{"type": "reasoning", "encrypted_content": "opaque"}, call], scope),
        replay_scope=scope,
    )
    with ResponsesClient(model="openai/gpt-5.6", cache_breakpoint="openai") as client:
        transformed, instructions = client._transform_messages(
            [
                {"role": "user", "content": "run it"},
                turn,
                {"type": "function_call_output", "call_id": "c1", "output": "done"},
                CacheBoundary(),
                {"role": "user", "content": "live state"},
            ],
            scope,
        )
        messages, _, enabled = client._prepare_cache_boundary(
            transformed, responses=True, instructions=instructions
        )

    assert enabled is True
    assert [item.get("type", item.get("role")) for item in messages] == [
        "user",
        "reasoning",
        "function_call",
        "function_call_output",
        "user",
    ]
    assert messages[-2]["output"][-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert messages[-1] == {
        "role": "user",
        "content": [{"type": "input_text", "text": "live state"}],
    }


def test_gemini_gets_no_invented_inline_cache_field() -> None:
    with CompletionClient(model="gemini/gemini-2.5-pro", cache_breakpoint=None) as client:
        messages, _, enabled = client._prepare_cache_boundary(_render("state-a"), responses=False)

    assert enabled is False
    assert "cache_control" not in repr(messages)
    assert "prompt_cache_breakpoint" not in repr(messages)
    assert not any("nooa_cache_boundary" in item for item in messages)


@pytest.mark.asyncio
async def test_gemini_boundary_is_inert_on_the_actual_call_path() -> None:
    """The neutral boundary must not become a native Gemini wire field.

    Default provider mapping leaves Gemini caching implicit.
    """
    client = CompletionClient(model="gemini/gemini-2.5-pro", cache_breakpoint=None)
    response = litellm.ModelResponse(
        model="gemini-2.5-pro",
        choices=[
            litellm.Choices(
                index=0,
                finish_reason="stop",
                message=litellm.Message(role="assistant", content="ok"),
            )
        ],
    )
    try:
        with patch("litellm.acompletion", new_callable=AsyncMock) as request:
            request.return_value = response
            await client.acall(_render("state-a"))
        assert request.await_args is not None
        sent = request.await_args.kwargs["messages"]
        assert "cache_control" not in repr(sent)
        assert "prompt_cache_breakpoint" not in repr(sent)
        assert not any("nooa_cache_boundary" in item for item in sent)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_serialized_growing_requests_retain_recent_checkpoints():
    bodies = []

    def respond(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "model": "gpt-5.6",
                "output": [
                    {
                        "id": "msg_test",
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "ok",
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "parallel_tool_calls": False,
                "tools": [],
            },
        )

    client = ResponsesClient(
        "openai/gpt-5.6",
        api_key="test",
        api_base="https://example.test/v1",
        cache_breakpoint="openai",
    )
    await client._http.httpx_async.aclose()
    transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    client._http.httpx_async = transport
    client._http.async_client.client = transport
    history = [{"role": "user", "content": f"stable {i}"} for i in range(85)]
    before = json.dumps(history)
    try:
        for size in (6, 7, 84, 85):
            await client.acall(
                [
                    *history[:size],
                    CacheBoundary(),
                    {"role": "user", "content": f"live {size}"},
                ]
            )
    finally:
        await client.aclose()

    assert json.dumps(history) == before
    for body, size in zip(bodies, (6, 7, 84, 85), strict=True):
        assert body["prompt_cache_options"] == {"mode": "explicit"}
        marked = [
            i
            for i, item in enumerate(body["input"])
            if "prompt_cache_breakpoint" in item["content"][-1]
        ]
        assert marked == list(range(max(0, size - 80), size))
        assert "prompt_cache_breakpoint" not in repr(body["input"][-1])
        assert "nooa_cache_boundary" not in repr(body)
    # Below the cap, the entire old marked prefix is retained on growth.
    assert bodies[0]["input"][:-1] == bodies[1]["input"][:6]
    # Above the cap, only the oldest marker drops; recent warmed endpoints remain.
    assert bodies[2]["input"][5:84] == bodies[3]["input"][5:84]
    assert bodies[2]["input"][83]["content"][-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix_repetitions", [32, 1_000_000], ids=["small", "synthetic-1M"])
async def test_codeact_v2_runtime_growing_http_prefix_retains_checkpoints(
    prefix_repetitions, tmp_path
):
    from nooa import Agent, Context, strategy
    from nooa.config import CodeActConfig, TruncationConfig
    from nooa.storage import SQLiteStorageManager
    from nooa.strategies.codeact_v2 import CodeActV2

    bodies = []
    # Synthetic tokenizer assumption: one token per " alpha" repetition, not
    # measured provider usage. Six MB exercises real rendering/SDK serialization
    # without a tokenizer dependency, 1M live inference, or timing/RSS assertions.
    prefix = " alpha" * prefix_repetitions
    codes = [
        "self._live_state = 'live step one'; print('step one')",
        "self._live_state = 'live step two'; print('step two')",
        "return_result('done')",
    ]
    middleware_calls = []
    database = tmp_path / "runtime-turns.db"

    def respond(request):
        bodies.append(json.loads(request.content))
        index = len(bodies) - 1
        return httpx.Response(
            200,
            json={
                "id": f"resp_{index}",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "model": "gpt-5.6",
                "output": [
                    {
                        "type": "function_call",
                        "id": f"fc_{index}",
                        "call_id": f"call_{index}",
                        "name": "python_cell",
                        "arguments": json.dumps({"code": codes[index]}),
                        "status": "completed",
                    }
                ],
                "parallel_tool_calls": False,
                "tools": [],
            },
        )

    client = ResponsesClient(
        "openai/gpt-5.6",
        api_key="test",
        api_base="https://example.test/v1",
        cache_breakpoint="openai",
    )
    await client._http.httpx_async.aclose()
    transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    client._http.httpx_async = transport
    client._http.async_client.client = transport

    # A synthetic large-context deployment: don't let the real route's default
    # context-block eviction erase the live suffix in this offline wire test.
    class TestAgent(Agent, llm=client, truncation=TruncationConfig(max_context_tokens=4_000_000)):
        def __init__(self):
            # Every request's live block is checked: the ``dynamic`` live-context policy.
            super().__init__(render_config=RenderConfig(live_context=DynamicLiveContext()))
            self._live_state = "live initial"
            self.context["fixed_reference"] = Context(prefix, prefix=True)
            self.context["live_reference"] = Context(expr="self._live_state")

        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self) -> str:
            """Run two Python steps and then return done."""
            ...

    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for child in value.values():
                yield from strings(child)
        elif isinstance(value, list):
            for child in value:
                yield from strings(child)

    async def round_trip_middleware(ctx, nxt):
        # Actual llm_call interception, not a manually constructed context.
        assert sum(isinstance(message, CacheBoundary) for message in ctx.messages) == 1
        public = [dict(message) for message in ctx.messages]
        assert any(prefix in text for text in strings(public))
        # Deepcopy duplicates containers, not the six-MB immutable string. Keep
        # only one snapshot at a time instead of serializing multiple huge copies.
        before = copy.deepcopy(public)
        turns = [
            (i, message)
            for i, message in enumerate(ctx.messages)
            if isinstance(message, LLMResponse)
        ]
        native_before = [message.model_dump(mode="json") for _, message in turns]
        with SQLiteStorageManager(database) as storage:
            for i, message in turns:
                if storage.event_backend.get(str(i)) is None:
                    storage.event_backend.store(str(i), message)
        with SQLiteStorageManager(database) as storage:
            for i, message in turns:
                loaded = storage.event_backend.get(str(i))
                assert loaded is not message and loaded.raw_response is None
                assert loaded.parts == message.parts
                assert loaded.replay_scope == message.replay_scope
                ctx.messages[i] = loaded
        result = await nxt(ctx)
        assert [dict(message) for message in ctx.messages] == before
        assert [message.model_dump(mode="json") for _, message in turns] == native_before
        middleware_calls.append(len(turns))
        return result

    agent = TestAgent()
    agent.event_manager.intercept("llm_call", round_trip_middleware)
    try:
        assert await agent.answer() == "done"
    finally:
        await agent.aclose()
        await client.aclose()

    assert len(bodies) == len(middleware_calls) == 3
    assert middleware_calls == [0, 1, 2]
    assert agent.context["fixed_reference"] == prefix
    endpoints = []
    for body, live in zip(bodies, ("live initial", "live step one", "live step two"), strict=True):
        assert body["prompt_cache_options"] == {"mode": "explicit"}
        marked = [
            i
            for i, item in enumerate(body["input"])
            if any(
                "prompt_cache_breakpoint" in block
                for block in item.get("output", item.get("content", []))
                if isinstance(block, dict)
            )
        ]
        assert 1 <= len(marked) <= 80
        # Leading fixed context can be in Responses instructions (implicitly
        # included by every later input checkpoint), or in marked input text.
        assert prefix in body.get("instructions", "") or any(
            prefix in text for text in strings(body["input"][: marked[-1] + 1])
        )
        assert "nooa_cache_boundary" not in body
        endpoints.append(marked)
        suffix = body["input"][marked[-1] + 1 :]
        live_block = f'<live_reference expr="self._live_state">\n{live}\n</live_reference>'
        assert any(live_block in text for text in strings(suffix)), list(strings(suffix))
        assert not any(
            "<live_reference " in text for text in strings(body["input"][: marked[-1] + 1])
        )
        assert "<live_reference " not in body.get("instructions", "")
        assert "prompt_cache_breakpoint" not in repr(suffix)
    for earlier, later, marked in zip(bodies, bodies[1:], endpoints, strict=False):
        end = marked[-1] + 1
        assert earlier["input"][:end] == later["input"][:end]
        assert earlier.get("instructions") == later.get("instructions")
    assert len(endpoints[0]) < len(endpoints[1]) < len(endpoints[2])
    assert any(item.get("type") == "function_call_output" for item in bodies[2]["input"])
