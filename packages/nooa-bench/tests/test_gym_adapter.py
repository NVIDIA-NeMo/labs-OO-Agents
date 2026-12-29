# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gym-responses adapter sends the body Gym's model servers have always been sent.

The reference is the openai-responses body reshaped the way the Gym client reshaped it
before it had its own adapter (``_reshaped`` below).
"""

from __future__ import annotations

import json
from typing import Any

import pytest

# The OpenAI SDK is an optional extra (nooa[openai]); without it these tests do not apply.
pytest.importorskip("openai")
from nooa_bench.gym_adapter import (
    GymResponsesAdapter,
    GymResponsesSettings,
    register_http_clients,
)
from openai import omit
from pydantic import BaseModel

from nooa.llm import (
    BadRequest,
    CacheBoundary,
    Capabilities,
    ConfigError,
    Input,
    Instructions,
    LLMRequest,
    MediaSupport,
    Output,
    Reasoning,
    Text,
    Tool,
    ToolCall,
    ToolResult,
    load_llm,
)
from nooa.llm.adapters.openai_responses import OpenAIResponsesAdapter, OpenAIResponsesSettings
from nooa.media import Audio, Image

_KEY = "nooa-" + "0" * 32
_PNG = b"\x89PNG\r\n\x1a\n"


def _reshaped(
    settings: OpenAIResponsesSettings, caps: Capabilities, request: LLMRequest, replay: bool
) -> dict:
    """The openai-responses body as the Gym client used to reshape it."""
    body, _ = OpenAIResponsesAdapter(settings, caps)._body(request)
    body.pop("store", None)
    body.pop("include", None)
    # Headers omitted from the request (openai.omit) are not part of the body.
    headers = {k: v for k, v in (body.pop("extra_headers", None) or {}).items() if v is not omit}
    if set(headers) - {"Authorization"}:
        body["extra_headers"] = headers
    items: list[dict[str, Any]] = body["input"]
    if not replay:
        items = [item for item in items if item.get("type") != "reasoning"]
    plain = lambda item: item.get("type") == "message" and "id" not in item  # noqa: E731
    instructions: list[str] = []
    while (
        items
        and plain(items[0])
        and items[0].get("role") == "system"
        and isinstance(items[0].get("content"), str)
    ):
        instructions.append(items.pop(0)["content"])
    # Main's ResponsesClient sends the leading system text as one leading developer message.
    leading = [
        {
            "role": "developer",
            "content": [{"type": "input_text", "text": "\n\n".join(instructions)}],
        }
    ]
    body["input"] = leading[: bool(instructions)] + [
        {k: v for k, v in item.items() if k != "type"} if plain(item) else item for item in items
    ]
    return body


class Answer(BaseModel):
    value: int


def _tool() -> Tool:
    def shell(command: str) -> str:
        """Run a shell command."""
        return command

    return Tool.from_callable(shell)


def _earlier() -> Output:
    return Output(
        parts=[
            Reasoning(
                text="thinking",
                native={"type": "reasoning", "id": "rs_1", "summary": []},
            ),
            Text(
                text="looking",
                native={
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "looking", "annotations": []}],
                },
            ),
            ToolCall(id="call_1", name="shell", arguments='{"command": "ls"}'),
        ]
    )


_REQUESTS = {
    "plain": LLMRequest(turns=[Instructions(text="be brief"), Input(parts=["hi"])]),
    "two instructions and an image": LLMRequest(
        turns=[
            Instructions(text="one"),
            Instructions(text="two"),
            Input(parts=["look", Image.from_bytes(_PNG, media_type="image/png")]),
        ]
    ),
    "tools, history and a late instruction": LLMRequest(
        turns=[
            Instructions(text="system"),
            Input(parts=["task"]),
            _earlier(),
            Input(parts=[ToolResult(tool_call_id="call_1", content="a.txt")]),
            Instructions(text="later"),
            Output(parts=[Text(text="plain answer")]),
            Input(parts=["more"]),
        ],
        tools=[_tool()],
    ),
    "tools withheld": LLMRequest(
        turns=[Input(parts=["no tools now"])], tools=[_tool()], tool_use="must_not"
    ),
    "output type": LLMRequest(
        turns=[Instructions(text="answer"), Input(parts=["2+2"])], output_type=Answer
    ),
    "cache boundaries": LLMRequest(
        turns=[
            Instructions(text="stable"),
            CacheBoundary(),
            Input(parts=["task"]),
            CacheBoundary(),
        ]
    ),
}

_SETTINGS = {
    "defaults": {},
    "sampling": {
        "temperature": 0.6,
        "top_p": 0.9,
        "max_output_tokens": 512,
        "reasoning_level": "high",
        "reasoning": {"summary": "auto"},
    },
    "explicit cache": {"prompt_cache_options": {"mode": "explicit"}},
}


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("settings", sorted(_SETTINGS))
@pytest.mark.parametrize("name", sorted(_REQUESTS))
def test_the_body_is_the_one_gym_servers_were_sent(name, settings, replay):
    request = _REQUESTS[name]
    fields = _SETTINGS[settings]
    old = OpenAIResponsesSettings(
        model="gym-policy",
        base_url="http://127.0.0.1:1/v1",
        api_key_env=None,
        default_headers={"Authorization": "Bearer nemo-gym", "x-session-affinity": _KEY},
        instruction_role="system",
        store=True,
        parallel_tool_calls=False,
        text_format="json_schema",
        prompt_cache_key=_KEY,
        **fields,
    )
    new = GymResponsesSettings(
        model="gym-policy",
        base_url="http://127.0.0.1:1/v1",
        prompt_cache_key=_KEY,
        replay_reasoning=replay,
        **fields,
    )
    caps = Capabilities(
        tools=True,
        media_input={"image/*": MediaSupport(inline=True, url=True)},
        reasoning_levels=("high",),
    )
    sent = GymResponsesAdapter(new, caps)._body(request)
    assert json.dumps(sent) == json.dumps(_reshaped(old, caps, request, replay))


def test_leading_instructions_are_one_leading_developer_message():
    """The system prompt goes first in ``input``, never in the top-level ``instructions``."""
    settings = GymResponsesSettings(
        model="m", base_url="http://127.0.0.1:1/v1", prompt_cache_key=_KEY
    )
    adapter = GymResponsesAdapter(settings, Capabilities())
    body = adapter._body(
        LLMRequest(
            turns=[
                Instructions(text="First"),
                Instructions(text="Second"),
                Input(parts=["Hi"]),
                Instructions(text="later"),
            ]
        )
    )
    assert "instructions" not in body
    assert body["input"][0] == {
        "role": "developer",
        "content": [{"type": "input_text", "text": "First\n\nSecond"}],
    }
    assert [item["role"] for item in body["input"]] == ["developer", "user", "system"]
    plain = adapter._body(LLMRequest(turns=[Input(parts=["Hi"])]))
    assert "instructions" not in plain
    assert [item["role"] for item in plain["input"]] == ["user"]


def test_the_cache_key_goes_in_the_affinity_header_unless_gym_sets_it():
    def headers(**fields):
        settings = GymResponsesSettings(
            model="m", base_url="http://127.0.0.1:1/v1", prompt_cache_key=_KEY, **fields
        )
        adapter = GymResponsesAdapter(settings, Capabilities())
        return {k.lower(): v for k, v in adapter._client.default_headers.items()}

    default = headers()
    assert default["x-session-affinity"] == _KEY
    assert default["authorization"] == "Bearer nemo-gym"
    gym = headers(default_headers={"X-Session-Affinity": "route", "Authorization": "Bearer g"})
    assert gym["x-session-affinity"] == "route" and gym["authorization"] == "Bearer g"
    assert "x-session-affinity" not in headers(cache_key_header=None)
    assert headers(cache_key_header="x-route")["x-route"] == _KEY


def test_each_adapter_makes_its_own_cache_key():
    def key():
        settings = GymResponsesSettings(model="m", base_url="http://127.0.0.1:1/v1")
        body = GymResponsesAdapter(settings, Capabilities())._body(
            LLMRequest(turns=[Input(parts=["hi"])])
        )
        return body["prompt_cache_key"]

    first, second = key(), key()
    assert first != second and first.startswith("nooa-") and len(first) == 37


def test_the_adapter_loads_from_a_config_entry_with_registered_clients():
    import httpx

    class Clients:
        def __init__(self):
            self.http_client = httpx.AsyncClient()
            self.sync_http_client = httpx.Client()

    clients = Clients()
    entry = {
        "adapter": "gym-responses",
        "model": "gym-policy",
        "base_url": "http://127.0.0.1:1/v1",
        "http_clients": register_http_clients(clients),
        "capabilities": {"tools": True, "reasoning_levels": ["high"]},
        "reasoning_level": "high",
    }
    llm = load_llm("policy", config={"policy": entry})
    assert llm.model == "gym-policy" and llm.reasoning_level == "high"
    assert llm.capabilities.tools
    with pytest.raises(ConfigError, match="no HTTP clients"):
        load_llm("policy", config={"policy": {**entry, "http_clients": "unknown"}})
    clients.sync_http_client.close()


def test_the_headers_separate_limiter_keys_and_are_a_setting():
    # the headers may carry the Authorization a server checks: entries with
    # other headers must not share a limiter key
    assert GymResponsesAdapter.connection_settings == ("default_headers",)
    assert set(GymResponsesAdapter.connection_settings) <= set(GymResponsesSettings.model_fields)


def test_media_the_api_does_not_take_is_refused():
    settings = GymResponsesSettings(model="m", base_url="http://127.0.0.1:1/v1")
    with pytest.raises(ConfigError, match="images and PDFs only"):
        GymResponsesAdapter(
            settings, Capabilities(media_input={"audio/*": MediaSupport(inline=True, url=True)})
        )


def _replying(
    status: int, body: dict | None = None, *, content: bytes | None = None
) -> tuple[GymResponsesAdapter, Any]:
    """An adapter whose server answers every request with ``status`` and ``body``, and its clients.

    ``content`` sends those raw bytes instead of a JSON ``body``. The clients
    are registered weakly: the caller keeps them.
    """
    import httpx

    def reply(request: httpx.Request) -> httpx.Response:
        if content is not None:
            return httpx.Response(status, content=content)
        return httpx.Response(status, json=body)

    class Clients:
        def __init__(self):
            self.http_client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
            self.sync_http_client = httpx.Client(transport=httpx.MockTransport(reply))

    clients = Clients()
    settings = GymResponsesSettings(
        model="m", base_url="http://127.0.0.1:1/v1", http_clients=register_http_clients(clients)
    )
    return GymResponsesAdapter(settings, Capabilities(tools=True)), clients


_RESPONSE = {"id": "resp_1", "object": "response", "created_at": 0, "model": "m"}


@pytest.mark.parametrize(
    ("status", "body"),
    [
        pytest.param(
            200,
            {**_RESPONSE, "status": "failed", "error": {"code": "x", "message": "it broke"}},
            id="failed response",
        ),
        pytest.param(
            200,
            {
                **_RESPONSE,
                "status": "incomplete",
                "incomplete_details": {"reason": "other"},
                "output": [],
            },
            id="incomplete reply",
        ),
        pytest.param(400, {"error": {"message": "bad input", "type": "x"}}, id="HTTP error"),
    ],
)
async def test_errors_name_the_gym_adapter(status, body):
    adapter, _clients = _replying(status, body)
    request = LLMRequest(turns=[Input(parts=["hi"])])
    with pytest.raises(BadRequest, match="^gym-responses") as sync_error:
        adapter.send(request)
    with pytest.raises(BadRequest, match="^gym-responses"):
        await adapter.asend(request)
    assert "openai-responses" not in str(sync_error.value)


def test_request_errors_name_the_gym_adapter():
    adapter, _clients = _replying(200, _RESPONSE)
    tool = _tool().model_copy(update={"name": "no spaces allowed"})  # skips the Tool check
    audio = Audio.from_bytes(b"RIFF", media_type="audio/wav")
    for request in (
        LLMRequest(turns=[Input(parts=["hi"])], tools=[tool]),
        LLMRequest(turns=[Input(parts=[audio])]),
    ):
        with pytest.raises(BadRequest, match="^gym-responses"):
            adapter.send(request)


@pytest.mark.parametrize(
    "content",
    [b"<html>Bad gateway</html>", b'{"id": "\xff\xfe"}', b"null", b"[]"],
    ids=["not_json", "not_utf8", "null", "list"],
)
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_an_unreadable_200_reply_is_a_bad_request(content: bytes, mode: str) -> None:
    from nooa.llm import BadRequest, ModelError

    adapter, _clients = _replying(200, content=content)
    request = LLMRequest(turns=(Input(parts=("Q",)),))
    with pytest.raises(ModelError) as caught:
        if mode == "sync":
            adapter.send(request)
        else:
            await adapter.asend(request)
    assert type(caught.value) is BadRequest
    assert "invalid reply" in caught.value.message


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_an_answer_that_does_not_fit_is_invalid_output_with_the_reply(mode: str) -> None:
    from nooa.llm import InvalidOutput, ModelError

    body = {
        **_RESPONSE,
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": '{"value": "four"}', "annotations": []}
                ],
            }
        ],
        "usage": {
            "input_tokens": 5,
            "output_tokens": 3,
            "total_tokens": 8,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }
    adapter, _clients = _replying(200, body)
    request = LLMRequest(turns=[Input(parts=["2+2"])], output_type=Answer)
    with pytest.raises(ModelError) as caught:
        if mode == "sync":
            adapter.send(request)
        else:
            await adapter.asend(request)
    failure = caught.value
    assert type(failure) is InvalidOutput and failure.message.startswith("gym-responses")
    assert failure.partial is not None and failure.partial.parsed is None
    assert [p.text for p in failure.partial.output.parts if isinstance(p, Text)] == [
        '{"value": "four"}'
    ]
    assert failure.partial.usage is not None and failure.partial.usage.output_tokens == 3
    assert "value" in failure.validation_error


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_a_refused_image_is_left_out_and_sent_once_more(mode: str) -> None:
    import httpx

    answer = {
        **_RESPONSE,
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "A note.", "annotations": []}],
            }
        ],
    }
    rejected = {"error": {"message": "invalid image", "type": "x", "code": "invalid_image"}}
    bodies: list[str] = []

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content.decode())
        if len(bodies) == 1:
            return httpx.Response(400, json=rejected)
        return httpx.Response(200, json=answer)

    class Clients:
        def __init__(self):
            self.http_client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
            self.sync_http_client = httpx.Client(transport=httpx.MockTransport(reply))

    clients = Clients()
    settings = GymResponsesSettings(
        model="m", base_url="http://127.0.0.1:1/v1", http_clients=register_http_clients(clients)
    )
    capabilities = Capabilities(media_input={"image/png": MediaSupport(inline=True)})
    adapter = GymResponsesAdapter(settings, capabilities)
    image = Image.from_bytes(b"\x89PNG\r\n\x1a\nimage", media_type="image/png")
    request = LLMRequest(turns=[Input(parts=["What is this?", image])])
    response = adapter.send(request) if mode == "sync" else await adapter.asend(request)
    assert response.output.parts
    payload = image.data_url.split(",", 1)[1]
    assert len(bodies) == 2 and payload in bodies[0] and payload not in bodies[1]
    assert "could not read it earlier" in bodies[1]
