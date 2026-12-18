# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The temporary bridge that sends an old client's calls through ``LLM.acall``.

TODO(remove-unifiedllm): remove together with ``nooa.runtime._legacy_llm``.
"""

import pytest

from nooa.llm import (
    CacheBoundary,
    ContextExceeded,
    Input,
    Instructions,
    LLMRequest,
    Output,
    Text,
    ToolResult,
)
from nooa.llm.testing import fake_llm
from nooa.llm_types import CacheBoundary as OldBoundary
from nooa.llm_types import LLMResponse as StoredTurn
from nooa.runtime._legacy_llm import (
    legacy_llm,
    old_messages,
    prebuilt_messages,
    stored_turn,
)
from nooa.unifiedllm import FakeLLMClient
from nooa.unifiedllm import LLMResponse as OldResponse


def test_an_llm_is_used_as_it_is_and_an_old_client_is_wrapped_once():
    llm = fake_llm("hi")
    assert legacy_llm(llm) is llm
    old = FakeLLMClient()
    assert legacy_llm(old) is legacy_llm(old)
    assert legacy_llm(old).legacy_client is old
    assert legacy_llm(old).model == old.model


def test_turns_become_the_old_message_list():
    stored = Output(parts=(Text(text="answer"),), replay_scope="scope")
    messages = old_messages(
        (
            Instructions(text="system"),
            CacheBoundary(),
            Input(parts=("question",)),
            stored,
            Input(parts=(ToolResult(tool_call_id="c1", content="out"), "next")),
        )
    )
    assert messages[0] == {"role": "system", "content": "system"}
    assert isinstance(messages[1], OldBoundary)
    assert messages[2] == {"role": "user", "content": "question"}
    assert isinstance(messages[3], StoredTurn) and messages[3].replay_scope == "scope"
    assert messages[4] == {"role": "tool", "tool_call_id": "c1", "content": "out"}
    assert messages[5] == {"role": "user", "content": "next"}


@pytest.mark.asyncio
async def test_the_old_event_is_kept_and_prebuilt_messages_are_sent_as_they_are():
    event = OldResponse(content="done")
    old = FakeLLMClient(scripted_responses=[event, OldResponse(content="again")])
    llm = legacy_llm(old)
    request = LLMRequest(turns=(Input(parts=("question",)),))
    prebuilt = [{"role": "user", "content": "prebuilt"}]
    with prebuilt_messages(request, prebuilt):
        response = await llm.acall(request)
        assert stored_turn(response) is event
        assert old.last_messages == prebuilt
        # Another request (for example one middleware replaced) is converted.
        other = request.model_copy(update={"turns": (Input(parts=("changed",)),)})
        await llm.acall(other)
        assert old.last_messages == [{"role": "user", "content": "changed"}]


@pytest.mark.asyncio
async def test_a_request_extending_a_built_one_keeps_its_prebuilt_prefix():
    old = FakeLLMClient(scripted_responses=[OldResponse(content="summary")])
    request = LLMRequest(turns=(Input(parts=("question",)),))
    prebuilt = [{"role": "user", "content": "prebuilt"}]
    fork = request.model_copy(update={"turns": (*request.turns, Input(parts=("summarize",)))})
    with prebuilt_messages(request, prebuilt):
        await legacy_llm(old).acall(fork)
    assert old.last_messages == [*prebuilt, {"role": "user", "content": "summarize"}]


@pytest.mark.asyncio
async def test_prebuilt_messages_belong_to_the_current_call_only():
    old = FakeLLMClient(scripted_responses=[OldResponse(content="a"), OldResponse(content="b")])
    request = LLMRequest(turns=(Input(parts=("question",)),))
    fork = request.model_copy(update={"turns": (*request.turns, Input(parts=("more",)))})
    with prebuilt_messages(request, [{"role": "user", "content": "prebuilt"}]):
        pass
    # Outside the call that built it, nothing is reused: the turns are converted.
    await legacy_llm(old).acall(fork)
    assert old.last_messages == [
        {"role": "user", "content": "question"},
        {"role": "user", "content": "more"},
    ]
    # Another call's request (equal turns, other objects) is not a prefix either.
    other = LLMRequest(turns=(Input(parts=("question",)),))
    with prebuilt_messages(other, [{"role": "user", "content": "other"}]):
        await legacy_llm(old).acall(fork)
    assert old.last_messages[0] == {"role": "user", "content": "question"}


def test_a_client_that_cannot_be_weakly_referenced_keeps_one_bridge():
    class Slotted:
        __slots__ = ("model",)

        def __init__(self) -> None:
            self.model = "slotted"

        async def acall(self, messages, **kwargs):  # pragma: no cover - not called
            raise AssertionError

    client = Slotted()
    assert legacy_llm(client) is legacy_llm(client)
    assert legacy_llm(client).legacy_client is client


@pytest.mark.asyncio
async def test_a_copy_of_the_bridged_response_is_not_the_old_event():
    event = OldResponse(content="secret")
    old = FakeLLMClient(scripted_responses=[event])
    response = await legacy_llm(old).acall(LLMRequest(turns=(Input(parts=("q",)),)))
    assert stored_turn(response) is event
    edited = response.model_copy(
        update={"output": response.output.model_copy(update={"parts": (Text(text="x"),)})}
    )
    assert edited.raw_response is response.raw_response
    assert stored_turn(edited) is None


def test_tool_result_media_follow_the_tool_messages():
    from nooa.media import Image

    image = Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64, media_type="image/png")
    messages = old_messages(
        (
            Input(
                parts=(
                    ToolResult(tool_call_id="c1", content=["see", image]),
                    ToolResult(tool_call_id="c2", content="plain"),
                )
            ),
        )
    )
    assert messages[0] == {"role": "tool", "tool_call_id": "c1", "content": "see"}
    assert messages[1] == {"role": "tool", "tool_call_id": "c2", "content": "plain"}
    assert messages[2]["role"] == "user"
    assert [block["type"] for block in messages[2]["content"]] == ["image_url"]


def test_the_bridge_counts_no_usage_itself():
    # The old client reports its usage itself; the runtime must not count it again.
    assert legacy_llm(FakeLLMClient()).counts_own_usage is True
    assert getattr(fake_llm("hi"), "counts_own_usage", False) is False


def _litellm_context_error() -> Exception:
    from litellm.exceptions import ContextWindowExceededError

    return ContextWindowExceededError(
        message="provider-specific wording not listed in our substring fallback",
        model="test-model",
        llm_provider="test-provider",
    )


def _wrapped(inner: Exception, *, depth: int, implicit: bool = False) -> Exception:
    """``inner`` behind ``depth`` wrappers, chained by ``__cause__`` (or ``__context__``)."""
    exc = inner
    for level in range(depth):
        outer = RuntimeError(f"wrapper {level}")
        if implicit:
            outer.__context__ = exc
        else:
            outer.__cause__ = exc
        exc = outer
    return exc


@pytest.mark.parametrize(
    "make_error",
    [
        pytest.param(
            lambda: Exception(
                "litellm.BadRequestError: AzureException BadRequestError - "
                '{"error": {"message": "Your input exceeds the context window of this model.", '
                '"code": "context_length_exceeded"}}'
            ),
            id="azure-message-and-code",
        ),
        pytest.param(
            lambda: Exception('{"code": "context_length_exceeded", "message": "Bad request"}'),
            id="azure-code-only",
        ),
        pytest.param(_litellm_context_error, id="litellm-typed"),
        pytest.param(
            lambda: _wrapped(_litellm_context_error(), depth=1), id="litellm-typed-as-cause"
        ),
        pytest.param(
            lambda: _wrapped(_litellm_context_error(), depth=3), id="litellm-typed-deep-cause"
        ),
        pytest.param(
            lambda: _wrapped(_litellm_context_error(), depth=2, implicit=True),
            id="litellm-typed-deep-context",
        ),
        pytest.param(
            lambda: Exception(
                'litellm.BadRequestError: AnthropicException - {"type":"error","error":'
                '{"type":"invalid_request_error",'
                '"message":"prompt is too long: 1017198 tokens > 1000000 maximum"}}'
            ),
            id="anthropic-prompt-is-too-long",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_context_window_error_becomes_llm_context_exceeded(make_error):
    error = make_error()

    class Old(FakeLLMClient):
        async def acall(self, messages, **kwargs):
            raise error

    with pytest.raises(ContextExceeded) as caught:
        await legacy_llm(Old()).acall(LLMRequest(turns=(Input(parts=("q",)),)))
    assert caught.value.__cause__ is error


@pytest.mark.asyncio
async def test_other_errors_pass_through_unchanged():
    class Old(FakeLLMClient):
        async def acall(self, messages, **kwargs):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom") as caught:
        await legacy_llm(Old()).acall(LLMRequest(turns=(Input(parts=("q",)),)))
    assert not isinstance(caught.value, ContextExceeded)
