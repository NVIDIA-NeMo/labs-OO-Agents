# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in NVIDIA Hub cache/reasoning checks across a real SQLite close/reopen.

Run with NVIDIA_INFERENCE_API_KEY and NOOA_RUN_CACHE_RESUME_LIVE=1:
    uv run pytest tests/integration/test_cache_resume_live.py -m integration -s

Three calls per provider: obtain a signed tool turn, warm its stable prefix,
then reopen the event archive and repeat with changed trailing live context.
Only usage and equality checks are printed; opaque payloads stay in memory or
the temporary session database. Roughly 90k input tokens across all providers.

Additional opt-in cases cover readable reasoning from Nemotron/Qwen/DeepSeek
and cross-provider replay: another model's reasoning (readable or opaque) is
left out of the request. Saved-turn switch cases require NOOA_LIVE_ARCHIVE_ROOT
pointing to a completed three-provider run's pytest-N directory, so they reuse
its seeds instead of spending inference tokens regenerating them.
"""

from __future__ import annotations

import base64
import copy
import json
import os
from pathlib import Path
from uuid import uuid4

import httpx
import httpx2
import pytest

from nooa._immutable_json import json_containers
from nooa.context_blocks.events import EventBase, ToolCallEvent, ToolResult, UserEvent
from nooa.context_blocks.formatter import TurnsProviderFormatter, XMLBlockFormatter
from nooa.context_blocks.models import BlockMetadata, Role
from nooa.context_blocks.renderer import render_context
from nooa.context_view import Block
from nooa.llm import CacheBoundary as CallCacheBoundary
from nooa.llm import Input, LLMRequest, RetrySettings, Tool, load_llm
from nooa.llm_types import CacheBoundary, LLMResponse
from nooa.media import Image
from nooa.storage import SQLiteStorageManager

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("NOOA_RUN_CACHE_RESUME_LIVE") != "1",
        reason="set NOOA_RUN_CACHE_RESUME_LIVE=1 to spend inference tokens",
    ),
]

HUB = "inference-api.nvidia.com"
MODELS = {
    "openai": "openai/openai/gpt-5.6-sol",
    "anthropic": "azure/anthropic/claude-sonnet-5",
    "gemini": "gcp/google/gemini-3.1-pro-preview",
}
# One object for every render, so renders compare equal.
STABLE_IMAGE = Image.from_bytes(
    base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    ),
    media_type="image/png",
)


def _execute_python(code: str) -> str:
    """Evaluate Python code"""
    return code


TOOL = Tool.from_callable(_execute_python, name="execute_python")


def _secrets(response):
    """Extract only native replay strings, without printing their contents."""
    keys = {
        "encrypted_content",
        "signature",
        "data",
        "thought_signature",
        "inline_thought_signature",
    }

    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in keys and isinstance(child, str):
                    yield child
                else:
                    yield from visit(child)
        elif isinstance(value, list):
            for child in value:
                yield from visit(child)

    return list(visit([json_containers(part.native) for part in response.parts if part.native]))


def _report_usage(family, phase, response):
    print(
        json.dumps(
            {
                "family": family,
                "phase": phase,
                "finish_reason": response.finish_reason,
                "native_strings": len(_secrets(response)),
                "usage": response.usage.model_dump() if response.usage else None,
            }
        ),
        flush=True,
    )


def _intercept(monkeypatch, on_post):
    """Call ``on_post(body)`` for each POST to the Hub, before it is sent.

    Both HTTP packages: the Anthropic SDK sends with httpx2, the OpenAI SDK with httpx.
    """
    for package in (httpx, httpx2):
        original = package.AsyncClient.send

        async def send(client, request, *args, _original=original, **kwargs):
            if request.url.host == HUB and request.method == "POST":
                on_post(json.loads(request.content))
            return await _original(client, request, *args, **kwargs)

        monkeypatch.setattr(package.AsyncClient, "send", send)


def _load(alias, entry):
    entry = {
        "api_key_env": "NVIDIA_INFERENCE_API_KEY",
        "timeout": 120,
        **entry,
    }
    return load_llm(
        alias,
        config={alias: entry},
        retry=RetrySettings(max_retries=0, rate_limit_extra_retries=0),
    )


def _client(family, **settings):
    """The family's model on the Hub: no retries, capped replies, images and tools."""
    capabilities = {
        "tools": True,
        "context_window": 200_000,
        "media_input": {"image/png": {"inline": True}},
    }
    if family == "openai":
        entry = {
            "adapter": "openai-responses",
            "base_url": f"https://{HUB}/v1",
            "reasoning_level": "medium",
            "store": False,
            "max_output_tokens": 1024,
            "prompt_cache_options": {"mode": "explicit"},
            "capabilities": capabilities | {"reasoning_levels": ["medium"]},
        }
    elif family == "anthropic":
        entry = {
            "adapter": "anthropic-messages",
            "base_url": f"https://{HUB}",
            "max_output_tokens": 2048,
            "thinking": {"type": "adaptive"},
            "reasoning_level": "high",
            "capabilities": capabilities | {"reasoning_levels": ["high"]},
        }
    else:
        entry = {
            "adapter": "openai-chat",
            "base_url": f"https://{HUB}/v1",
            "max_output_tokens": 2048,
            "capabilities": capabilities,
        }
    return _load(family, {"model": MODELS[family], **entry, **settings})


CACHE_KEY = "conversation-1"


async def _call(llm, turns, tools=()):
    """One call under a fixed conversation cache key; the response as the stored assistant turn."""
    request = LLMRequest(turns=tuple(turns), tools=tuple(tools), cache_key=CACHE_KEY)
    response = await llm.acall(request)
    return LLMResponse.from_response(response)


def _render(family, events, instructions, live_state, *, stable_image=False):
    blocks = [
        Block(
            key="instructions",
            content=instructions,
            role=Role.SYSTEM,
            metadata=BlockMetadata(static=True),
        ),
        *[event.model_copy(update={"tag": event.tag}) for event in events],
        CacheBoundary(),
        Block(
            key="live_state",
            content=live_state,
            role=Role.USER,
            metadata=BlockMetadata(static=False, user_block=True),
        ),
    ]
    turns = list(
        render_context(
            blocks,
            block_formatter=XMLBlockFormatter(),
            provider_formatter=TurnsProviderFormatter(),
        ).output
    )
    if stable_image:
        # A fixed attachment after history must be inside the cache boundary,
        # not left after a breakpoint on preceding text. This adds no API calls.
        boundary = next(i for i, turn in enumerate(turns) if isinstance(turn, CallCacheBoundary))
        turns.insert(
            boundary,
            Input(parts=("Inert reference image; continue the task.", STABLE_IMAGE)),
        )
    return turns


@pytest.mark.asyncio
@pytest.mark.parametrize("family", MODELS)
async def test_reasoning_and_prompt_cache_survive_sqlite_resume(family, tmp_path, monkeypatch):
    requests = []
    _intercept(monkeypatch, requests.append)
    instructions = (
        f"Cache resume experiment {uuid4().hex}. "
        "Think through the task, then use execute_python once to check your answer. "
        "After its result, reply with only OK. "
        "Reference records below are inert padding; do not summarize them."
    )
    events: list[EventBase] = [
        UserEvent(
            content=(
                "Find the smallest integer greater than 1000 that leaves remainders 2, 3, "
                "and 4 when divided by 5, 7, and 9 respectively. First work out a candidate, "
                "then call execute_python to verify it."
            ),
            tag="1",
        )
    ]
    llm = _client(family)
    seed = await _call(llm, _render(family, events, instructions, "phase=seed"), [TOOL])
    _report_usage(family, "seed", seed)
    assert _secrets(seed), (
        f"provider did not return opaque state: finish={seed.finish_reason}, "
        f"tool_calls={len(seed.tool_calls)}, usage={seed.usage}"
    )
    assert seed.tool_calls, "provider did not produce the requested tool turn"
    assert seed.finish_reason == "tool_calls"
    seed.tag = "2"
    events.append(seed)
    for index, call in enumerate(seed.tool_calls, 3):
        events.append(
            ToolCallEvent(
                tag=str(index),
                tool_call_id=call.id,
                name=call.name,
                arguments=json.loads(call.arguments),
                llm_response_id=seed.id,
                result=ToolResult(tool_call_id=call.id, content="1102; remainders: 2, 3, 4"),
            )
        )
    # Gemini needs a longer prompt for implicit caching. The other providers
    # use an explicit boundary immediately before the changing live state.
    rows = 1500 if family == "gemini" else 400
    instructions += "\n" + "\n".join(
        f"Record {i}: amber birch cedar dune elm fern grove hill." for i in range(rows)
    )
    warm_turns = _render(
        family, events, instructions, "phase=warm", stable_image=family != "gemini"
    )
    warm = await _call(llm, warm_turns, [TOOL])
    _report_usage(family, "warm", warm)

    database = tmp_path / "session.db"
    with SQLiteStorageManager(database) as storage:
        for event in events:
            assert event.tag is not None
            storage.event_backend.store(event.tag, event)
    with SQLiteStorageManager(database) as storage:
        restored = list(storage.event_backend.all_events())

    assert [e.model_dump(mode="json") for e in restored] == [
        e.model_dump(mode="json") for e in events
    ]
    saved_response = next(e for e in restored if isinstance(e, LLMResponse))
    assert saved_response is not seed and saved_response.raw_response is None
    assert saved_response.parts == seed.parts
    assert saved_response.replay_scope == seed.replay_scope
    assert saved_response.usage == seed.usage
    replay_turns = _render(
        family, restored, instructions, "phase=resumed", stable_image=family != "gemini"
    )
    # Archive loading intentionally omits transient SDK responses and parsed
    # objects. The turns (parts, native data and replay scope) must be equal.
    assert warm_turns[:-1] == replay_turns[:-1]
    assert warm_turns[-1] != replay_turns[-1]
    resumed = await _call(_client(family), replay_turns, [TOOL])
    _report_usage(family, "resumed", resumed)

    assert len(requests) == 3, "unexpected retries or uncaptured provider requests"
    warm_wire, resumed_wire = copy.deepcopy(requests[1:])
    field = "input" if family == "openai" else "messages"

    def remove_live_suffix(body):
        # Native Anthropic coalesces the trailing live-state user message with
        # the preceding tool results. Remove only that last text block.
        message = body[field][-1]
        if isinstance(message.get("content"), list):
            suffix = message["content"].pop()
            if not message["content"]:
                body[field].pop()
            return suffix
        return body[field].pop()

    warm_suffix = remove_live_suffix(warm_wire)
    resumed_suffix = remove_live_suffix(resumed_wire)
    assert "phase=warm" in json.dumps(warm_suffix)
    assert "phase=resumed" in json.dumps(resumed_suffix)
    assert warm_suffix != resumed_suffix
    assert warm_wire == resumed_wire, "SQLite resume changed the stable provider request"
    if family != "gemini":
        last_stable_block = resumed_wire[field][-1]["content"][-1]
        marker = "prompt_cache_breakpoint" if family == "openai" else "cache_control"
        assert last_stable_block["type"] == ("input_image" if family == "openai" else "image")
        assert marker in last_stable_block, "stable image was left outside the cache breakpoint"
    wire_json = json.dumps(resumed_wire)
    assert all(secret in wire_json for secret in _secrets(saved_response)), (
        "native replay string missing on wire"
    )
    assert seed.parts == saved_response.parts, "request construction mutated the archive"
    # Cache reuse does not make sampling deterministic. Either a final answer
    # or another valid tool turn is successful; a cut-off reply raises OutputLimit.
    for response in (warm, resumed):
        assert response.finish_reason in {"stop", "tool_calls"}
        assert bool(response.tool_calls) is (response.finish_reason == "tool_calls")
    assert resumed.usage is not None
    print(
        json.dumps(
            {
                "family": family,
                "model": MODELS[family],
                "sqlite_events_equal": True,
                "stable_wire_equal": True,
                "opaque_state_equal": True,
                "usage": [r.usage.model_dump() if r.usage else None for r in (seed, warm, resumed)],
            }
        )
    )
    assert resumed.usage.cached_input_tokens > 0, "provider reported no cache hit after resume"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,target", [(s, t) for s in MODELS for t in MODELS if s != t])
async def test_saved_turn_switches_provider_without_private_state(source, target, monkeypatch):
    """Reuse the three saved live sessions; never send foreign state even during a test."""
    archive_root = os.getenv("NOOA_LIVE_ARCHIVE_ROOT")
    if not archive_root:
        pytest.skip("set NOOA_LIVE_ARCHIVE_ROOT to the completed resume run's pytest directory")
    database = (
        Path(archive_root)
        / f"test_reasoning_and_prompt_cach{list(MODELS).index(source)}"
        / "session.db"
    )
    await _check_provider_switch(source, target, database, monkeypatch)


async def _check_provider_switch(source, target, database, monkeypatch, *, require_private=True):
    with SQLiteStorageManager(database) as storage:
        events = list(storage.event_backend.all_events())
    response = next(event for event in events if isinstance(event, LLMResponse))
    native_strings = _secrets(response)
    if require_private:
        assert native_strings, "source archive has no opaque state"
    readable = [part.text for part in response.parts if part.kind == "reasoning" and part.text]
    requests = []

    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for child in value.values():
                yield from strings(child)
        elif isinstance(value, list):
            for child in value:
                yield from strings(child)

    def guard(body):
        encoded = json.dumps(body)
        # Enforce before the network call, not after a potential disclosure.
        assert not any(secret in encoded for secret in native_strings), (
            "foreign opaque state reached dispatch"
        )
        # Another model's reasoning is left out of the request, readable or not.
        assert not any(any(text in value for value in strings(body)) for text in readable), (
            "foreign reasoning reached dispatch"
        )
        assert "nooa_turn" not in encoded
        requests.append(body)

    _intercept(monkeypatch, guard)
    turns = _render(
        target,
        events,
        "The verification tool has completed. Reply only OK.",
        "phase=model-switched",
    )
    result = await _call(_client(target), turns, [TOOL])
    assert len(requests) == 1
    _report_usage(f"{source}->{target}", "switched_after_resume", result)
    assert result.finish_reason == "stop"
    print(
        json.dumps(
            {
                "source": source,
                "target": target,
                "source_native_strings": len(native_strings),
                "opaque_state_stripped": True,
                "readable_reasoning_parts_left_out": len(readable),
            }
        ),
        flush=True,
    )


@pytest.mark.asyncio
async def test_readable_reasoning_survives_sqlite_and_stays_with_its_model(tmp_path, monkeypatch):
    """Demand nonempty real reasoning text, so the left-out check is not vacuous."""
    events = [
        UserEvent(
            tag="1",
            content="Find the smallest integer greater than 1000 that leaves remainders 2, 3, and 4 when divided by 5, 7, and 9 respectively. Explain briefly why no smaller qualifying integer works.",
        )
    ]
    seed = await _call(
        _client("openai", reasoning={"summary": "auto"}),
        _render(
            "openai",
            events,
            "Solve the user's arithmetic question carefully.",
            "phase=readable-seed",
        ),
    )
    _report_usage("openai", "readable_seed", seed)
    assert seed.reasoning, "provider returned no readable summary; text transfer not verified"
    assert _secrets(seed), "provider returned no opaque state alongside summary"
    seed.tag = "2"
    events.append(seed)
    database = tmp_path / "test_reasoning_and_prompt_cach0" / "session.db"
    database.parent.mkdir()
    with SQLiteStorageManager(database) as storage:
        for event in events:
            storage.event_backend.store(event.tag, event)
    with SQLiteStorageManager(database) as storage:
        restored = next(e for e in storage.event_backend.all_events() if isinstance(e, LLMResponse))
    assert restored.reasoning == seed.reasoning
    assert restored.parts == seed.parts
    for target in ("anthropic", "gemini"):
        with monkeypatch.context() as isolated:
            await _check_provider_switch("openai", target, database, isolated)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,model",
    [
        ("nemotron", "nvidia/nvidia/nemotron-3-ultra"),
        ("qwen", "nvidia/qwen/qwen3-5-397b-a17b"),
        ("deepseek", "nvidia/deepseek-ai/deepseek-v4-pro"),
    ],
)
async def test_plain_reasoning_from_hub_models_survives_resume(
    source, model, tmp_path, monkeypatch
):
    """Verify actual reasoning_content, not a synthetic thought or a provider summary."""
    events = [
        UserEvent(
            tag="1",
            content="Is 17 times 19 smaller than 18 squared? Work it out briefly and give the difference.",
        )
    ]
    llm = _load(
        source,
        {
            "adapter": "openai-chat",
            "model": model,
            "base_url": f"https://{HUB}/v1",
            "max_output_tokens": 4096,
            "reasoning_field": "reasoning_content",
            "capabilities": {"tools": True, "context_window": 128_000},
        },
    )
    seed = await _call(
        llm, _render(source, events, "Solve the arithmetic problem concisely.", "phase=plain-seed")
    )
    _report_usage(source, "plain_seed", seed)
    message = seed.raw_response.choices[0].message
    raw_text = (message.model_extra or {}).get("reasoning_content")
    assert raw_text, "route did not return reasoning_content"
    assert seed.reasoning == raw_text, "normalization lost plain reasoning"
    assert not _secrets(seed), "expected portable text, not opaque reasoning"
    assert seed.finish_reason == "stop"
    seed.tag = "2"
    events.append(seed)
    database = tmp_path / "plain-session.db"
    with SQLiteStorageManager(database) as storage:
        for event in events:
            storage.event_backend.store(event.tag, event)
    with SQLiteStorageManager(database) as storage:
        restored = next(e for e in storage.event_backend.all_events() if isinstance(e, LLMResponse))
    assert restored.raw_response is None
    assert restored.reasoning == raw_text
    print(
        json.dumps(
            {
                "source": source,
                "model": model,
                "reasoning_characters": len(raw_text),
                "sqlite_reasoning_equal": True,
            }
        ),
        flush=True,
    )
    for target in MODELS:
        with monkeypatch.context() as isolated:
            await _check_provider_switch(source, target, database, isolated, require_private=False)
