# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in live tests of ``nooa.llm`` against OpenRouter.

They send real requests and cost money, so they never run by default: they
are marked ``live`` (deselected by the default ``addopts``) and skipped
unless ``NOOA_LIVE_TESTS=1`` and ``OPEN_ROUTER_API_KEY`` are set. Run them
with::

    NOOA_LIVE_TESTS=1 OPEN_ROUTER_API_KEY=... \
        .venv/bin/python -m pytest -m live tests/llm/live -q --capture=tee-sys

Each entry pins OpenRouter's upstream provider through the adapter's
``extra_body`` setting (``provider: {only: [...], allow_fallbacks: false}``),
so a result says how that model behaves at that provider. To try other
models, edit ``MODELS``.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
import zlib
from collections import Counter
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
from pydantic import BaseModel

from nooa import PredictStrategy, strategy
from nooa.interactive import Done, InteractiveAgent
from nooa.llm import (
    LLM,
    AuthError,
    BadRequest,
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    ModelError,
    Output,
    OutputLimit,
    Reasoning,
    Text,
    Tool,
    ToolCall,
    ToolResult,
    close_llm_connections,
    load_llm,
)
from nooa.llm.connect.plugins._common import UPSTREAM_COST
from nooa.llm.connect.plugins._common import cost_field as connect_cost_field
from nooa.media import Image

KEY_ENV = "OPEN_ROUTER_API_KEY"
BASE_URL = "https://openrouter.ai/api/v1"
ANTHROPIC_BASE_URL = "https://openrouter.ai/api"  # the SDK adds /v1/messages

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("NOOA_LIVE_TESTS") != "1" or not os.environ.get(KEY_ENV),
        reason=f"live test: set NOOA_LIVE_TESTS=1 and {KEY_ENV}",
    ),
]


@dataclass(frozen=True)
class Model:
    """One OpenRouter model, the upstream provider it is pinned to and what it takes."""

    id: str
    provider: str  # OpenRouter's provider slug for provider.only
    provider_name: str  # the name /generation reports for that provider
    images: bool


MODELS = {
    "claude": Model("anthropic/claude-opus-5.5", "amazon-bedrock", "Amazon Bedrock", True),
    "gpt": Model("openai/gpt-6.2-sol", "openai", "OpenAI", True),
    "deepseek": Model("deepseek/deepseek-v4.1-flash-1017", "baseten", "BaseTen", True),
    "kimi": Model("moonshotai/kimi-k3.1-pro", "switchpoint", "Switchpoint", True),
    "nemotron": Model("nvidia/nemotron-3.5-lightning", "switchpoint", "Switchpoint", False),
    "glm": Model("z-ai/glm-5.3-flash", "baseten", "BaseTen", True),
}

ADAPTERS = (
    "openai-chat",
    "openai-responses",
    "anthropic-messages",
    "litellm-chat",
    "litellm-responses",
)

# The reply ceiling of ordinary cases: room for a reasoning model's thinking.
MAX_OUTPUT = 2048


def _pin(model: Model) -> dict[str, Any]:
    return {"provider": {"only": [model.provider], "allow_fallbacks": False}}


def entry(adapter: str, model: Model, **settings: Any) -> dict[str, Any]:
    """A model_config entry for ``model`` at OpenRouter through ``adapter``."""
    capabilities: dict[str, Any] = {"tools": True}
    if model.images:
        capabilities["media_input"] = {"image/png": {"inline": True, "url": False}}
    base: dict[str, Any] = {
        "adapter": adapter,
        "api_key_env": KEY_ENV,
        "extra_body": _pin(model),
        "capabilities": capabilities,
    }
    if adapter in ("openai-chat", "openai-responses"):
        # OpenRouter reports the cost in usage.cost; with the account's own
        # provider key that is 0 (test_plain_text then reads the upstream cost).
        base |= {"model": model.id, "base_url": BASE_URL, "cost_field": "cost"}
        if adapter == "openai-chat":
            base["reasoning_field"] = "reasoning"  # OpenRouter's message field for it
    elif adapter == "anthropic-messages":
        base |= {"model": model.id, "base_url": ANTHROPIC_BASE_URL}
    else:  # LiteLLM routes OpenRouter by the openrouter/ prefix
        base |= {"model": f"openrouter/{model.id}", "api_base": BASE_URL}
    base.update(settings)
    return base


def load(adapter: str, name: str, *, max_output_tokens: int = MAX_OUTPUT, **kw: Any) -> LLM:
    model = MODELS[name]
    settings = {k: kw.pop(k) for k in list(kw) if k not in ("reasoning_level", "require")}
    config = {"live": entry(adapter, model, **settings)}
    return load_llm("live", config=config, max_output_tokens=max_output_tokens, **kw)


# ---- which combinations run ----

# (adapter, model) pairs that don't work at OpenRouter, with the reason.
BROKEN: dict[tuple[str, str], str] = {}


def combos() -> Iterator[Any]:
    for adapter in ADAPTERS:
        for name in MODELS:
            marks = []
            if (adapter, name) in BROKEN:
                marks.append(pytest.mark.skip(reason=BROKEN[(adapter, name)]))
            yield pytest.param(adapter, name, id=f"{adapter}-{name}", marks=marks)


COMBOS = list(combos())


# ---- helpers ----


def text_of(response: LLMResponse) -> str:
    """The reply's visible text, lower case, with typographic dashes read as ``-``."""
    text = "\n".join(p.text for p in response.output.parts if isinstance(p, Text))
    for dash in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"):
        text = text.replace(dash, "-")
    return text.lower()


def tool_calls(response: LLMResponse) -> list[ToolCall]:
    return [p for p in response.output.parts if isinstance(p, ToolCall)]


def reasoning_parts(output: Output) -> list[Reasoning]:
    return [p for p in output.parts if isinstance(p, Reasoning)]


def check_usage(response: LLMResponse) -> None:
    usage = response.usage
    assert usage is not None
    assert usage.input_tokens > 0
    assert usage.output_tokens > 0
    assert usage.cost_usd is None or isinstance(usage.cost_usd, float)


def upstream_cost(response: LLMResponse) -> float | None:
    """The upstream cost OpenRouter reports for a call billed to the account's own provider key."""
    details = _raw_usage(response).get("cost_details") or {}
    value = details.get("upstream_inference_cost")
    return float(value) if value else None


def _raw_usage(response: LLMResponse) -> dict[str, Any]:
    raw = response.raw_response
    usage = getattr(raw, "usage", None)
    if usage is None and isinstance(raw, dict):
        usage = raw.get("usage")
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    return dict(usage) if isinstance(usage, dict) else {}


def raw_id(response: LLMResponse) -> str | None:
    raw = response.raw_response
    value = getattr(raw, "id", None)
    if value is None and isinstance(raw, dict):
        value = raw.get("id")
    return value


def generation(gen_id: str) -> dict[str, Any] | None:
    """OpenRouter's record of one call (``GET /generation``), or ``None`` if not there yet."""
    headers = {"Authorization": f"Bearer {os.environ[KEY_ENV]}"}
    for _ in range(20):
        reply = httpx.get(
            f"{BASE_URL}/generation", params={"id": gen_id}, headers=headers, timeout=30
        )
        if reply.status_code == 200:
            return reply.json().get("data")
        time.sleep(2)
    return None


# Failed attempts the LLM class saw, by error class; a retried attempt that
# later succeeds shows here too (OpenRouter returns an occasional HTTP 502).
ATTEMPT_FAILURES: Counter[str] = Counter()
_observed: set[int] = set()


def _observe(llm: LLM) -> None:
    adapter = llm._adapter  # test-only: count failed attempts, retries included
    if id(adapter) in _observed:
        return
    _observed.add(id(adapter))
    send = adapter.asend

    async def asend(request: LLMRequest) -> LLMResponse:
        try:
            return await send(request)
        except Exception as exc:
            ATTEMPT_FAILURES[type(exc).__name__] += 1
            raise

    adapter.asend = asend


async def call(llm: LLM, request: LLMRequest) -> LLMResponse:
    _observe(llm)
    return await llm.acall(request)


def png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """A solid-colour PNG, written without any imaging library."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    row = b"\x00" + bytes(rgb) * width
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


class Capture:
    """Records the requests an ``LLM`` hands its adapter (after the history rule)."""

    def __init__(self, llm: LLM) -> None:
        self.requests: list[LLMRequest] = []
        adapter = llm._adapter  # test-only peek at what is sent
        send = adapter.asend

        async def asend(request: LLMRequest) -> LLMResponse:
            self.requests.append(request)
            return await send(request)

        adapter.asend = asend


# ---- spend ----


def _key_usage() -> float | None:
    headers = {"Authorization": f"Bearer {os.environ[KEY_ENV]}"}
    try:
        data = httpx.get(f"{BASE_URL}/key", headers=headers, timeout=30).json()["data"]
    except Exception:
        return None
    return float(data.get("usage") or 0) + float(data.get("byok_usage") or 0)


@pytest.fixture(scope="module", autouse=True)
def report_spend() -> Iterator[None]:
    """Print the key's spend (OpenRouter credits plus own-key usage) over this module."""
    before = _key_usage()
    yield
    time.sleep(3)
    after = _key_usage()
    if before is not None and after is not None:
        print(f"\nOpenRouter key spend in this run: {after - before:.4f} USD (may lag a little)")
    print(f"Failed attempts by error class (retries included): {dict(ATTEMPT_FAILURES)}")


@pytest.fixture(autouse=True)
async def close_connections() -> AsyncIterator[None]:
    """Close the shared HTTP clients in the loop of the test that opened them.

    The loader's cached clients belong to the event loop that first used
    them, and each test runs on its own loop.
    """
    yield
    await close_llm_connections()


# ---- a. plain text ----


@pytest.mark.parametrize(("adapter", "name"), COMBOS)
async def test_plain_text(adapter: str, name: str) -> None:
    llm = load(adapter, name)
    request = LLMRequest(turns=[Input(parts=["Reply with the single word PONG."])])
    response = await call(llm, request)
    assert "pong" in text_of(response)
    check_usage(response)
    assert response.usage is not None
    if adapter not in ("openai-chat", "openai-responses"):
        return  # these adapters take no cost_field
    # The cost_field nooa connect would write for this reply (see the plugins).
    field = connect_cost_field(response)
    if field is None:
        return  # OpenRouter reported no cost: unknown is right
    if field == "cost":
        assert response.usage.cost_usd == float(_raw_usage(response)["cost"])
        return
    # The account's own provider key: usage.cost is 0, the upstream cost is the real one.
    assert field == UPSTREAM_COST
    response = await call(load(adapter, name, cost_field=field), request)
    assert response.usage is not None
    if upstream_cost(response):
        assert response.usage.cost_usd == upstream_cost(response)


@pytest.mark.parametrize("name", list(MODELS))
async def test_pinned_provider_served_the_call(name: str) -> None:
    llm = load("openai-chat", name)
    response = await call(llm, LLMRequest(turns=[Input(parts=["Reply with OK."])]))
    # OpenRouter names the provider in the reply and in its record of the call.
    assert getattr(response.raw_response, "provider", None) == MODELS[name].provider_name
    gen_id = raw_id(response)
    assert gen_id
    record = generation(gen_id)
    if record is None:
        pytest.skip("OpenRouter has no record of the call after 40 s")
    assert record["provider_name"] == MODELS[name].provider_name


# ---- b. tool loop and replay ----

SECRET = "4711-ZEBRA"


class SecretArgs(BaseModel):
    name: str


SECRET_TOOL = Tool(
    name="get_secret",
    description="Return the secret code stored under a name.",
    parameters_model=SecretArgs,
)


@pytest.mark.parametrize(("adapter", "name"), COMBOS)
async def test_tool_loop_and_replay(adapter: str, name: str) -> None:
    llm = load(adapter, name)
    turns: list[Any] = [
        Instructions(text="Use the tools you are given. Be brief."),
        Input(parts=["Call get_secret with name 'alpha', then tell me the code it returns."]),
    ]
    called = False
    for _ in range(4):
        response = await call(llm, LLMRequest(turns=turns, tools=[SECRET_TOOL]))
        turns.append(response.output)
        calls = tool_calls(response)
        if not calls:
            break
        called = True
        for tool_call in calls:
            assert tool_call.name == SECRET_TOOL.name
            assert SecretArgs.model_validate_json(tool_call.arguments).name == "alpha"
        turns.append(
            Input(
                parts=[
                    ToolResult(tool_call_id=c.id, content=f"The code is {SECRET}.") for c in calls
                ]
            )
        )
    assert called, "the model never called the tool"
    assert SECRET.lower() in text_of(response)

    turns.append(Input(parts=["Repeat only the code, in lowercase."]))
    replay = await call(llm, LLMRequest(turns=turns, tools=[SECRET_TOOL]))
    assert SECRET.lower() in text_of(replay)


# ---- c. structured output ----


class Capital(BaseModel):
    city: str
    country: str


STRUCTURED = {
    "openai-chat": {"response_format": "json_schema"},
    "litellm-chat": {"response_format": "json_schema"},
    "openai-responses": {"text_format": "json_schema"},
    "litellm-responses": {"text_format": "json_schema"},
    "anthropic-messages": {"structured_outputs": True},
}


@pytest.mark.parametrize(("adapter", "name"), COMBOS)
async def test_structured_output(adapter: str, name: str) -> None:
    llm = load(adapter, name, **STRUCTURED[adapter])
    request = LLMRequest(
        turns=[Input(parts=["What is the capital of France?"])], output_type=Capital
    )
    response = await call(llm, request)
    assert isinstance(response.parsed, Capital)
    assert response.parsed.city.lower() == "paris"


@pytest.mark.parametrize(("adapter", "name"), COMBOS)
async def test_structured_output_by_instruction(adapter: str, name: str) -> None:
    llm = load(adapter, name)  # no response format setting: the schema goes in an instruction
    request = LLMRequest(
        turns=[Input(parts=["What is the capital of Italy?"])], output_type=Capital
    )
    response = await call(llm, request)
    assert isinstance(response.parsed, Capital)
    assert response.parsed.city.lower() in ("rome", "roma")


# ---- d. image input ----


@pytest.mark.parametrize(("adapter", "name"), COMBOS)
async def test_image_input(adapter: str, name: str) -> None:
    if not MODELS[name].images:
        pytest.skip("the model takes no images")
    llm = load(adapter, name)
    image = Image.from_bytes(png(32, 32, (220, 20, 20)), media_type="image/png")
    request = LLMRequest(
        turns=[Input(parts=["What colour is this image? Answer with one word.", image])]
    )
    response = await call(llm, request)
    assert "red" in text_of(response)


async def test_image_on_text_only_model_becomes_a_note() -> None:
    llm = load("openai-chat", "nemotron")
    capture = Capture(llm)
    image = Image.from_bytes(png(8, 8, (0, 0, 255)), media_type="image/png")
    request = LLMRequest(
        turns=[Input(parts=["Is there an image in this message? Answer yes or no.", image])]
    )
    await call(llm, request)
    sent = capture.requests[0].turns[0]
    assert isinstance(sent, Input)
    assert not any(isinstance(p, Image) for p in sent.parts)
    assert any(isinstance(p, str) and "image/png not shown" in p for p in sent.parts)


# ---- e. cut-off ----


@pytest.mark.parametrize(("adapter", "name"), COMBOS)
async def test_output_limit_has_partial(adapter: str, name: str) -> None:
    llm = load(adapter, name, max_output_tokens=16)
    request = LLMRequest(turns=[Input(parts=["Count from 1 to 300, separated by spaces."])])
    with pytest.raises(OutputLimit) as info:
        await call(llm, request)
    assert isinstance(info.value.partial, LLMResponse)


# ---- f. model switch ----

SWITCHES = [
    ("openai-chat", "deepseek", "openai-chat", "glm"),
    ("openai-chat", "kimi", "anthropic-messages", "claude"),
    ("anthropic-messages", "claude", "openai-responses", "gpt"),
    ("openai-responses", "gpt", "openai-chat", "nemotron"),
    ("litellm-chat", "glm", "openai-chat", "deepseek"),
]


@pytest.mark.parametrize(
    ("adapter_a", "name_a", "adapter_b", "name_b"),
    [pytest.param(*s, id=f"{s[0]}-{s[1]}--{s[2]}-{s[3]}") for s in SWITCHES],
)
async def test_model_switch_keeps_history(
    adapter_a: str, name_a: str, adapter_b: str, name_b: str
) -> None:
    first = load(adapter_a, name_a, reasoning_level=None)
    turns: list[Any] = [
        Input(parts=["Call get_secret with name 'beta'. Then say the code."]),
    ]
    for _ in range(3):
        response = await call(first, LLMRequest(turns=turns, tools=[SECRET_TOOL]))
        turns.append(response.output)
        calls = tool_calls(response)
        if not calls:
            break
        for tool_call in calls:
            assert tool_call.name == SECRET_TOOL.name
            assert SecretArgs.model_validate_json(tool_call.arguments).name == "beta"
        turns.append(
            Input(
                parts=[
                    ToolResult(tool_call_id=c.id, content=f"The code is {SECRET}.") for c in calls
                ]
            )
        )
    assert any(isinstance(t, Output) and tool_calls_in(t) for t in turns), "model A called no tool"

    second = load(adapter_b, name_b)
    capture = Capture(second)
    turns.append(Input(parts=["Which code did the tool return? Answer with the code only."]))
    reply = await call(second, LLMRequest(turns=turns, tools=[SECRET_TOOL]))
    assert SECRET.lower() in text_of(reply)

    sent = capture.requests[0]
    for turn in sent.turns:
        if isinstance(turn, Output):
            assert not reasoning_parts(turn), "model A's reasoning reached model B"
            assert all(getattr(p, "native", None) is None for p in turn.parts)

    # Switching back sends model A its own provider data again.
    back = Capture(first)
    turns.append(reply.output)
    turns.append(Input(parts=["Say DONE."]))
    await call(first, LLMRequest(turns=turns, tools=[SECRET_TOOL]))
    had_reasoning = [reasoning_parts(t) for t in turns if isinstance(t, Output)][0]
    resent = [t for t in back.requests[0].turns if isinstance(t, Output)][0]
    assert reasoning_parts(resent) == had_reasoning


def tool_calls_in(output: Output) -> bool:
    return any(isinstance(p, ToolCall) for p in output.parts)


# ---- g. errors ----


@pytest.mark.parametrize("adapter", ADAPTERS)
async def test_wrong_key_is_auth_error(adapter: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_WRONG_KEY", "sk-or-v1-" + "0" * 64)
    llm = load(adapter, "nemotron", api_key_env="LIVE_WRONG_KEY")
    with pytest.raises(AuthError):
        await call(llm, LLMRequest(turns=[Input(parts=["Hi"])]))


UNKNOWN_MODEL = Model("nooa-live/no-such-model", "baseten", "BaseTen", False)


@pytest.mark.parametrize("adapter", ADAPTERS)
async def test_unknown_model_is_bad_request(adapter: str) -> None:
    llm = load_llm("live", config={"live": entry(adapter, UNKNOWN_MODEL)}, max_output_tokens=64)
    with pytest.raises(ModelError) as info:
        await call(llm, LLMRequest(turns=[Input(parts=["Hi"])]))
    assert type(info.value) is BadRequest, repr(info.value)


# ---- h. reasoning levels ----

LEVELS = [
    # adapter, model, lower level, higher level, extra settings
    ("openai-chat", "gpt", "low", "high", {}),
    ("openai-responses", "gpt", "low", "high", {}),
    # LiteLLM doesn't know these OpenRouter models take reasoning_effort.
    (
        "litellm-chat",
        "gpt",
        "low",
        "high",
        {"litellm_params": {"allowed_openai_params": ["reasoning_effort"]}},
    ),
    ("openai-chat", "deepseek", "none", "high", {}),
    ("anthropic-messages", "claude", "low", "high", {}),
]

PUZZLE = (
    "Which is the 10th prime number greater than 1000? Check each candidate. "
    "Answer with the number only."
)


def _reasoning_sender(llm: LLM, adapter: str) -> tuple[Any, str, tuple[str, ...]]:
    """Find the SDK call and reasoning field at the adapter's send boundary."""
    if adapter == "litellm-chat":
        import litellm

        return litellm, "acompletion", ("reasoning_effort",)

    # the SDK client is built at the first request: the SDK classes are patched
    if adapter == "openai-chat":
        from openai.resources.chat.completions import AsyncCompletions

        return AsyncCompletions, "create", ("reasoning_effort",)
    if adapter == "openai-responses":
        from openai.resources.responses import AsyncResponses

        return AsyncResponses, "create", ("reasoning", "effort")
    assert adapter == "anthropic-messages"
    from anthropic.resources.messages import AsyncMessages

    return AsyncMessages, "create", ("output_config", "effort")


@pytest.mark.parametrize(
    ("adapter", "name", "low", "high", "settings"),
    [pytest.param(*lv, id=f"{lv[0]}-{lv[1]}") for lv in LEVELS],
)
async def test_reasoning_level_changes_the_request(
    adapter: str, name: str, low: str, high: str, settings: dict[str, Any]
) -> None:
    for level in (low, high):
        capabilities = {"tools": True, "reasoning_levels": [low, high]}
        config = {"live": entry(adapter, MODELS[name], capabilities=capabilities, **settings)}
        llm = load_llm("live", config=config, reasoning_level=level, max_output_tokens=8192)
        target, method, field = _reasoning_sender(llm, adapter)
        original = getattr(target, method)
        with patch.object(target, method, autospec=True, side_effect=original) as send:
            response = await call(llm, LLMRequest(turns=[Input(parts=[PUZZLE])]))
        assert send.await_args_list
        for attempt in send.await_args_list:
            value = attempt.kwargs
            for key in field:
                value = value[key]
            assert value == level
        assert response.usage is not None
        print(f"\n{adapter}/{name} ({level}): {response.usage.reasoning_tokens} reasoning tokens")


# ---- end to end: Connect, then Atom ----


def _nooa_cli() -> str:
    path = Path(sys.executable).with_name("nooa")
    if not path.exists():
        pytest.skip("the nooa command is not installed in this environment")
    return str(path)


def _connect(*args: str, cwd: Path) -> dict[str, Any]:
    done = subprocess.run(
        [_nooa_cli(), "connect", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads(done.stdout)
    assert report["ok"], report.get("error")
    return report["data"]


@pytest.mark.timeout(900)
async def test_connect_stages_then_load_the_saved_entry(tmp_path: Path) -> None:
    model = MODELS["deepseek"]
    common = [model.id, "--provider", "openrouter", "--api-key-env", KEY_ENV]
    found = _connect(*common, "--stage", "find", cwd=tmp_path)
    assert "openai-chat" in found["adapters"]

    pin = f"extra_body={{provider: {{only: [{model.provider}], allow_fallbacks: false}}}}"
    checked = _connect(
        *common,
        "--as",
        "live-connect",
        "--adapter",
        "openai-chat",
        "--set",
        pin,
        "--stage",
        "check",
        cwd=tmp_path,
    )
    assert checked["entry"]["capabilities"]["tools"] is True
    report = tmp_path / "check.json"
    report.write_text(json.dumps({"version": 2, "stage": "check", "ok": True, "data": checked}))
    target = tmp_path / "model_config.yaml"
    saved = _connect(
        "--stage", "save", "--input", str(report), "--output", str(target), cwd=tmp_path
    )
    assert saved["alias"] == "live-connect"

    llm = load_llm("live-connect", config=target, max_output_tokens=MAX_OUTPUT)
    response = await call(
        llm, LLMRequest(turns=[Input(parts=["Reply with the single word PONG."])])
    )
    assert "pong" in text_of(response)


ATOM_MODELS = {
    "live-a": entry("openai-chat", MODELS["deepseek"], max_output_tokens=8192),
    "live-b": entry("anthropic-messages", MODELS["claude"], max_output_tokens=8192),
}


class LiveSessionAgent(InteractiveAgent):
    """Answer in text so a live model cannot execute commands on the test runner."""

    @strategy(PredictStrategy())
    async def handle(self, notification: dict[str, list]) -> Done:
        """Answer the latest user message. Use prior turns when asked to recall something."""
        ...


def _atom_llm(alias: str, _workspace: Path, **settings: Any) -> LLM:
    return load_llm(alias, config=ATOM_MODELS, **settings)


@pytest.mark.timeout(1800)
async def test_atom_session_switches_model_and_restores(tmp_path: Path) -> None:
    from nooa_atom import SessionOptions, SessionStore, open_tree
    from nooa_atom.agent.factory import create_session_agent
    from nooa_atom.session.registry import SessionRegistry

    workspace = tmp_path / "ws"
    workspace.mkdir()
    sessions_dir = tmp_path / "sessions"
    options = SessionOptions(
        workspace=workspace,
        agent_spec=f"{LiveSessionAgent.__module__}:LiveSessionAgent",
        model="live-a",
        sessions_dir=sessions_dir,
    )
    first_code = uuid4().hex[:8]
    second_code = uuid4().hex[:8]
    async with open_tree(options, llm_factory=_atom_llm) as tree:
        root = tree.root
        first = await root.prompt(f"The first code is {first_code}. Reply with that code.")
        assert isinstance(first, Done), first
        assert first_code in (first.message or "").lower()

        await root.set_model("live-b")  # what /model does
        second = await root.prompt(f"The second code is {second_code}. Reply with that code.")
        assert isinstance(second, Done), second
        assert second_code in (second.message or "").lower()
        assert root.info.model == "live-b"
        assert root.info.usage.input_tokens > 0
        print(f"\nAtom usage after the switch: {root.info.usage}")
        session_id = root.id

    store = SessionStore(sessions_dir)
    registry = SessionRegistry(store, agent_factory=create_session_agent, llm_factory=_atom_llm)
    try:
        restored = await registry.load(session_id)
        assert restored.info.model == "live-b"
        third = await restored.prompt("What was the first code? Reply with that code.")
        assert isinstance(third, Done), third
        assert first_code in (third.message or "").lower()
    finally:
        await registry.close_all()
