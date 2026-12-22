# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Connect runner: checks through load_llm / load_decision_model and the real adapters."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
from collections import deque
from typing import Any, ClassVar

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field

from nooa.decisions.media import DecisionAttachment
from nooa.decisions.requests import BooleanAnswer, BooleanQuestion, DecisionRequest
from nooa.llm import (
    AuthError,
    BadRequest,
    CallTimeout,
    Capabilities,
    ConfigError,
    ContextExceeded,
    Input,
    InvalidOutput,
    LLMAdapterBase,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    MediaLimit,
    MediaRejected,
    MediaSupport,
    Output,
    OutputLimit,
    RateLimited,
    Refused,
    Text,
    Tool,
    ToolCall,
    Transient,
)
from nooa.llm.adapters._shared import check_standard_settings, read_api_key
from nooa.llm.connect import (
    Check,
    CheckResult,
    Finding,
    _runner,
    check_record,
    default_failure,
    run_checks,
    save_checks,
)
from nooa.llm.loader import _connections
from nooa.llm.registry import register_adapter
from nooa.media import Image
from tests.llm.adapters.openai_chat_test_helpers import completion
from tests.llm.connect.plugin_fakes import FakePlugin, passed
from tests.llm.loader_fakes import unregister

SCRIPTED = "connect-script"
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


class ScriptSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    base_url: str = "https://script.example/v1"
    api_key_env: str | None = None
    timeout: float = Field(default=600.0, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    reasoning_level: str | None = None
    reasoning_settings: dict[str, dict[str, Any]] = Field(default_factory=dict)
    extra_body: dict[str, Any] = Field(default_factory=dict)


class NoKeySettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)


class ScriptAdapter(LLMAdapterBase):
    """Answers each send with the next script item; records what each build got."""

    connection_settings: ClassVar[tuple[str, ...]] = ()  # it makes no connections
    script: deque[Any] = deque()
    built: list[dict[str, Any]] = []
    sent: list[LLMRequest] = []

    def __init__(self, settings: Any, capabilities: Capabilities, **options: Any) -> None:
        key = read_api_key(SCRIPTED, getattr(settings, "api_key_env", None))
        if isinstance(settings, ScriptSettings):
            check_standard_settings(SCRIPTED, settings, capabilities)
        self.settings = settings
        self.capabilities = capabilities
        self.replay_scope = "script"
        ScriptAdapter.built.append({"settings": settings, "capabilities": capabilities, "key": key})

    async def asend(self, request: LLMRequest) -> LLMResponse:
        ScriptAdapter.sent.append(request)
        item = ScriptAdapter.script.popleft()
        if callable(item):
            item = await item(request)
        if isinstance(item, BaseException):
            raise item
        return item

    def send(self, request: LLMRequest) -> LLMResponse:
        raise AssertionError("checks run async")


def reply(text: str = "OK", *, tokens: tuple[int, int] = (10, 2), **fields: Any) -> LLMResponse:
    values: dict[str, Any] = {
        "output": Output(parts=(Text(text=text),)),
        "usage": LLMUsage(input_tokens=tokens[0], output_tokens=tokens[1]),
        "model_name": "script-model-1",
    }
    values.update(fields)
    return LLMResponse(**values)


class ScriptPlugin(FakePlugin):
    adapter = SCRIPTED


def text_check(name: str = "text", **fields: Any) -> Check:
    fields.setdefault("judge", passed)
    return Check(name, LLMRequest(turns=[Input(parts=["Say OK."])]), **fields)


def judge_ok(response: LLMResponse) -> Finding:
    ok = response.output.parts[0].text == "OK"
    return Finding("passed" if ok else "failed", detail=f"said {response.output.parts[0].text}")


@pytest.fixture(autouse=True)
def scripted():
    register_adapter(
        SCRIPTED,
        adapter=ScriptAdapter,
        settings=ScriptSettings,
        endpoint="base_url",
        connect=ScriptPlugin,
    )
    ScriptAdapter.script.clear()
    ScriptAdapter.built.clear()
    ScriptAdapter.sent.clear()
    yield
    unregister(SCRIPTED)


def run(plugin, settings, checks, **kwargs) -> list:
    async def collect():
        return [
            result async for result in run_checks(plugin, "candidate", settings, checks, **kwargs)
        ]

    return asyncio.run(collect())


SETTINGS = {"model": "script-model"}


def test_a_check_loads_the_candidate_and_judges_the_reply():
    ScriptAdapter.script.append(reply())
    trial = Capabilities(tools=True, reasoning_levels=("low", "high"))
    check = text_check(
        judge=judge_ok,
        trial=trial,
        settings={"extra_body": {"x": 1}},
        reasoning_level="high",
        reply_cap=256,
        timeout_seconds=12,
    )
    [result] = run(ScriptPlugin(), SETTINGS, [check])
    assert result.status == "passed" and result.detail == "said OK"
    assert result.finding == Finding("passed", detail="said OK")
    assert result.usage["input_tokens"] == 10 and result.tokens == 12
    assert result.model_name == "script-model-1"
    built = ScriptAdapter.built[0]
    assert built["capabilities"] == trial
    settings = built["settings"]
    assert (
        settings.model,
        settings.timeout,
        settings.reasoning_level,
        settings.max_output_tokens,
    ) == (
        "script-model",
        12,
        "high",
        256,
    )
    assert settings.extra_body == {"x": 1}


def test_reasoning_settings_of_a_check_are_loaded_with_its_level():
    ScriptAdapter.script.append(reply())
    check = text_check(
        trial=Capabilities(reasoning_levels=("off", "on")),
        reasoning_settings={
            "off": {"extra_body": {"enable_thinking": False}},
            "on": {"extra_body": {"enable_thinking": True}},
        },
        reasoning_level="on",
    )
    [result] = run(ScriptPlugin(), SETTINGS, [check])
    assert result.status == "passed"
    settings = ScriptAdapter.built[0]["settings"]
    assert settings.reasoning_level == "on" and settings.extra_body == {}
    assert settings.reasoning_settings == {
        "off": {"extra_body": {"enable_thinking": False}},
        "on": {"extra_body": {"enable_thinking": True}},
    }


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (BadRequest("no such parameter"), "failed"),
        (InvalidOutput("the answer does not fit"), "failed"),
        (MediaRejected("png not accepted"), "failed"),
        (MediaLimit("too large"), "failed"),
        (ContextExceeded("too long"), "failed"),
        (RateLimited("slow down", retry_after=1), "unclear"),
        (Transient("503"), "unclear"),
        (CallTimeout("took too long"), "unclear"),
        (OutputLimit("cut off"), "unclear"),
    ],
)
def test_failures_are_read_by_their_class(error, status):
    plugin = ScriptPlugin()
    ScriptAdapter.script.extend([error, reply()])
    results = run(plugin, SETTINGS, [text_check("first"), text_check("second")])
    assert [r.status for r in results] == [status, "passed"]
    assert results[0].error == type(error).__name__
    assert results[0].tokens == 1_000  # a failed call is charged its estimate
    assert error.message in results[0].detail
    assert plugin.failures == [("first", type(error))]
    assert len(ScriptAdapter.sent) == 2  # sent once each: no retries


def test_default_failure_hints():
    check = text_check()
    assert "context_window" in default_failure(check, ContextExceeded("x")).detail
    assert "run the check again" in default_failure(check, Transient("x")).detail
    assert "reply cap" in default_failure(check, OutputLimit("x")).detail
    # Any other ModelError, here ConfigError (not a subclass defined in the
    # test: it would stay in ModelError.__subclasses__() for later tests).
    other = default_failure(check, ConfigError("x"))
    assert other.status == "unclear" and "ConfigError" in other.detail


def test_a_plugin_may_refine_a_failure():
    plugin = ScriptPlugin()
    plugin.refine = lambda check, exc: Finding("unclear", detail="json_object not offered here")
    ScriptAdapter.script.append(BadRequest("unknown response_format"))
    [result] = run(plugin, SETTINGS, [text_check()])
    assert (result.status, result.detail, result.error) == (
        "unclear",
        "json_object not offered here",
        "BadRequest",
    )


def test_a_config_error_at_send_is_invalid_unless_the_plugin_reads_it():
    ScriptAdapter.script.extend([ConfigError("setting x is not sent"), ConfigError("x again")])
    plugin = ScriptPlugin()
    [result] = run(plugin, SETTINGS, [text_check()])
    assert result.status == "invalid" and "setting x is not sent" in result.detail
    plugin.refine = lambda check, exc: Finding("failed", detail="x is not offered")
    [result] = run(plugin, SETTINGS, [text_check()])
    assert (result.status, result.detail, result.error) == (
        "failed",
        "x is not offered",
        "ConfigError",
    )


def test_an_auth_failure_stops_the_run():
    ScriptAdapter.script.extend([AuthError("invalid key"), reply()])
    results = run(ScriptPlugin(), SETTINGS, [text_check("a"), text_check("b"), text_check("c")])
    assert [r.status for r in results] == ["failed", "skipped", "skipped"]
    assert results[0].stopped and "refused the key" in results[0].detail
    assert "refused the key" in results[1].detail
    assert len(ScriptAdapter.sent) == 1


def test_a_reply_cut_at_the_cap_is_unclear():
    ScriptAdapter.script.append(OutputLimit("cut off", partial=reply("O")))
    [result] = run(ScriptPlugin(), SETTINGS, [text_check(judge=judge_ok)])
    assert (result.status, result.error) == ("unclear", "OutputLimit")
    assert "raise the reply cap" in result.detail


def test_a_refused_check_is_unclear():
    ScriptAdapter.script.append(Refused("content filter", reason="policy"))
    [result] = run(ScriptPlugin(), SETTINGS, [text_check(judge=judge_ok)])
    assert (result.status, result.error) == ("unclear", "Refused")
    assert "declined" in result.detail


def test_checks_run_only_when_what_they_need_passed():
    ScriptAdapter.script.extend([BadRequest("no tools"), reply()])
    checks = [
        text_check("tools"),
        text_check("parallel_tools", needs=("tools",)),
        text_check("pdf"),
    ]
    results = run(ScriptPlugin(), SETTINGS, checks)
    assert [r.status for r in results] == ["failed", "skipped", "passed"]
    assert results[1].detail == "needs tools to pass first"


def test_a_check_is_skipped_when_what_it_replaces_passed():
    ScriptAdapter.script.extend([reply(), reply(), reply()])
    checks = [
        text_check("a"),
        text_check("b", judge=lambda response: Finding("failed")),
        text_check("only-without-a", unless=("a",)),
        text_check("only-without-a-and-b", unless=("a", "b")),
    ]
    results = run(ScriptPlugin(), SETTINGS, checks)
    assert [r.status for r in results] == ["passed", "failed", "skipped", "passed"]
    assert results[2].detail == "not needed: a passed"
    assert len(ScriptAdapter.sent) == 3


def test_a_check_is_skipped_when_any_check_it_replaces_passed():
    ScriptAdapter.script.extend([reply(), reply(), reply()])
    checks = [
        text_check("a", judge=lambda response: Finding("failed")),
        text_check("b"),
        text_check("only-without-a-or-b", unless_any=("a", "b")),
        text_check("only-without-a", unless_any=("a",)),
    ]
    results = run(ScriptPlugin(), SETTINGS, checks)
    assert [r.status for r in results] == ["failed", "passed", "skipped", "passed"]
    assert results[2].detail == "not needed: b passed"


def test_found_settings_apply_to_the_checks_after_them():
    ScriptAdapter.script.extend([reply(), reply(), reply(), reply()])
    found = {"extra_body": {"thinking": True}}
    checks = [
        text_check("before"),
        text_check("finds", judge=lambda response: Finding("passed", settings=found)),
        text_check("after"),
        text_check("own", settings={"extra_body": {"own": 1}}),
    ]
    run(ScriptPlugin(), SETTINGS, checks)
    sent = [built["settings"].extra_body for built in ScriptAdapter.built]
    assert sent == [{}, {}, {"thinking": True}, {"own": 1}]


def test_the_budget_stops_the_run_before_a_check_that_would_exceed_it():
    ScriptAdapter.script.extend([reply(tokens=(500, 100)), reply()])
    checks = [text_check("a"), text_check("b"), text_check("c", token_estimate=10)]
    assert _runner.estimate_tokens(checks) == 2_010
    results = run(ScriptPlugin(), SETTINGS, checks, budget_tokens=1_500)
    assert [r.status for r in results] == ["passed", "skipped", "skipped"]
    assert "token budget (1500)" in results[1].detail and "600 spent" in results[1].detail
    assert len(ScriptAdapter.sent) == 1


def test_a_reply_without_usage_is_charged_its_estimate():
    ScriptAdapter.script.extend([reply(usage=None), reply()])
    checks = [text_check("a", token_estimate=900), text_check("b", token_estimate=200)]
    results = run(ScriptPlugin(), SETTINGS, checks, budget_tokens=1_000)
    assert [(r.status, r.tokens) for r in results] == [("passed", 900), ("skipped", 0)]


def test_a_candidate_that_does_not_load_is_invalid_and_never_sent():
    checks = [
        text_check("unknown key", settings={"max_tokens": 5}),
        text_check("level not listed", reasoning_level="high"),
        Check("wrong request", DecisionRequest(state="s", questions={}), passed),
    ]
    results = run(ScriptPlugin(), SETTINGS, checks)
    assert [r.status for r in results] == ["invalid"] * 3
    assert "unknown key 'max_tokens'" in results[0].detail
    assert "reasoning" in results[1].detail
    assert "needs an LLMRequest" in results[2].detail
    assert [r.tokens for r in results] == [0, 0, 0]
    assert not ScriptAdapter.sent


def test_a_request_the_trial_capabilities_dont_allow_is_invalid():
    def noop() -> None:
        """Does nothing."""

    request = LLMRequest(turns=[Input(parts=["hi"])], tools=[Tool.from_callable(noop)])
    image = Image.from_bytes(base64.b64decode(PNG), media_type="image/png")
    with_image = LLMRequest(turns=[Input(parts=["What is this?", image])])
    results = run(
        ScriptPlugin(),
        SETTINGS,
        [Check("tools", request, passed), Check("media:image/png", with_image, passed)],
    )
    assert [r.status for r in results] == ["invalid", "invalid"]
    assert "uses tools" in results[0].detail and "uses image/png media inline" in results[1].detail
    assert not ScriptAdapter.sent and not ScriptAdapter.built


def test_a_link_under_an_inline_only_trial_is_invalid():
    # The history rule would replace the link with a note, so the check
    # could pass on a text reply without the endpoint ever seeing the image.
    link = LLMRequest(turns=[Input(parts=["What is this?", Image.from_url("https://x/cat.png")])])
    trial = Capabilities(media_input={"image/*": MediaSupport(inline=True)})
    results = run(ScriptPlugin(), SETTINGS, [Check("media:image/png", link, passed, trial=trial)])
    assert [r.status for r in results] == ["invalid"]
    assert "uses image/png media as a link" in results[0].detail
    assert not ScriptAdapter.sent


def test_a_judge_that_fails_is_invalid():
    def broken(response):
        raise KeyError("parsed")

    ScriptAdapter.script.extend([reply(), reply()])
    results = run(
        ScriptPlugin(),
        SETTINGS,
        [text_check("a", judge=broken), text_check("b", judge=lambda response: "yes")],
    )
    assert [r.status for r in results] == ["invalid", "invalid"]
    assert "judge failed" in results[0].detail and "not a Finding" in results[1].detail
    assert results[0].tokens == 12


def test_a_call_past_its_timeout_is_unclear(monkeypatch):
    monkeypatch.setattr(_runner, "_GRACE_SECONDS", 0.0)

    async def hang(request):
        await asyncio.sleep(5)

    ScriptAdapter.script.append(hang)
    [result] = run(ScriptPlugin(), SETTINGS, [text_check(timeout_seconds=0.05)])
    assert (result.status, result.error) == ("unclear", "CallTimeout")


def test_a_typed_key_lives_in_a_temporary_variable_and_never_leaks(monkeypatch, tmp_path):
    monkeypatch.delenv("MY_PROVIDER_KEY", raising=False)
    key = "sk-test-0123456789"

    async def echo_key(request):
        variable = ScriptAdapter.built[-1]["settings"].api_key_env
        return BadRequest(f"key {key} from {variable} is not allowed for this model")

    ScriptAdapter.script.extend([reply(), echo_key])
    before = dict(os.environ)
    results = run(
        ScriptPlugin(),
        {**SETTINGS, "api_key_env": "MY_PROVIDER_KEY"},
        [text_check("a"), text_check("b")],
        api_key=key,
    )
    assert dict(os.environ) == before
    variables = {built["settings"].api_key_env for built in ScriptAdapter.built}
    assert len(variables) == 1
    [variable] = variables
    assert variable.startswith("NOOA_CONNECT_KEY_") and variable not in os.environ
    assert [built["key"] for built in ScriptAdapter.built] == [key, key]
    assert results[1].status == "failed"
    assert key not in results[1].detail and variable not in results[1].detail
    assert "***" in results[1].detail and "MY_PROVIDER_KEY" in results[1].detail
    path = save_checks(tmp_path / "checks.json", results)
    text = path.read_text()
    assert key not in text and variable not in text
    assert oct(path.stat().st_mode & 0o777) == "0o600"


def test_a_key_the_endpoint_echoes_from_the_variable_never_leaks(monkeypatch, tmp_path):
    key = "sk-env-0123456789"
    monkeypatch.setenv("MY_PROVIDER_KEY", key)

    async def refuse(request):
        return AuthError(f"401: invalid api key {key}")

    ScriptAdapter.script.append(refuse)
    [result] = run(ScriptPlugin(), {**SETTINGS, "api_key_env": "MY_PROVIDER_KEY"}, [text_check()])
    assert (result.status, result.error, result.stopped) == ("failed", "AuthError", True)
    assert key not in result.detail and "***" in result.detail
    text = save_checks(tmp_path / "checks.json", [result]).read_text()
    assert key not in text


class TokenSettings(BaseModel):
    """Settings of an adapter that reads a bearer token from another variable."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    api_key_env: str | None = None
    access_token_env: str | None = None
    default_headers: dict[str, str] = Field(default_factory=dict)


class TokenPlugin(FakePlugin):
    adapter = "connect-token"


def test_every_variable_setting_and_credential_header_is_hidden(monkeypatch, tmp_path):
    token = "ya29.token-0123456789"
    header = "hdr-secret-0123456789"
    monkeypatch.setenv("MY_ACCESS_TOKEN", token)

    async def echo(request):
        return AuthError(f"401: token {token} and header {header} refused (version 2024-01)")

    register_adapter("connect-token", adapter=ScriptAdapter, settings=TokenSettings)
    try:
        ScriptAdapter.script.append(echo)
        settings = {
            **SETTINGS,
            "access_token_env": "MY_ACCESS_TOKEN",
            "default_headers": {"X-Api-Token": header, "X-Version": "2024-01"},
        }
        [result] = run(TokenPlugin(), settings, [text_check()])
    finally:
        unregister("connect-token")
    assert (result.status, result.error) == ("failed", "AuthError")
    assert token not in result.detail and header not in result.detail
    assert "token *** and header ***" in result.detail and "2024-01" in result.detail
    text = save_checks(tmp_path / "checks.json", [result]).read_text()
    assert token not in text and header not in text


def test_secret_values_follow_the_settings_names():
    from nooa.llm.connect import secret_values

    env = {"A_TOKEN": "tok-123456", "A_KEY": "key-123456", "SHORT": "abc"}
    settings = {
        "access_token_env": "A_TOKEN",
        "nested": [{"api_key_env": "A_KEY"}, {"other_env": "SHORT"}, {"unset_env": "NOPE"}],
        "base_url": "A_KEY",  # not a variable setting: its value is no secret
        "default_headers": {
            "Authorization": "Bearer bearer-123456",
            "x-goog-api-key": "goog-123456",
            "Cookie": "session=cookie-123456",
            "Anthropic-Version": "2023-06-01",
        },
    }
    assert set(secret_values(settings, environ=env)) == {
        "tok-123456",
        "key-123456",
        "Bearer bearer-123456",
        "bearer-123456",
        "goog-123456",
        "session=cookie-123456",
    }


def test_without_a_typed_key_the_variable_must_be_set(monkeypatch):
    monkeypatch.delenv("MY_PROVIDER_KEY", raising=False)
    with pytest.raises(ConfigError, match="MY_PROVIDER_KEY is not set"):
        run(ScriptPlugin(), {**SETTINGS, "api_key_env": "MY_PROVIDER_KEY"}, [text_check()])
    assert not ScriptAdapter.built
    monkeypatch.setenv("MY_PROVIDER_KEY", "sk-set")
    ScriptAdapter.script.append(reply())
    [result] = run(ScriptPlugin(), {**SETTINGS, "api_key_env": "MY_PROVIDER_KEY"}, [text_check()])
    assert result.status == "passed" and ScriptAdapter.built[0]["key"] == "sk-set"


def test_an_adapter_without_a_key_variable_takes_no_typed_key():
    class NoKeyPlugin(FakePlugin):
        adapter = "connect-nokey"

    register_adapter("connect-nokey", adapter=ScriptAdapter, settings=NoKeySettings)
    try:
        with pytest.raises(ConfigError, match="takes no API key variable"):
            run(NoKeyPlugin(), SETTINGS, [text_check()], api_key="sk-x")
    finally:
        unregister("connect-nokey")


def test_connections_are_closed_when_the_run_ends(monkeypatch):
    calls = []

    @contextlib.asynccontextmanager
    async def scoped():
        try:
            yield
        finally:
            calls.append(1)

    monkeypatch.setattr(_runner, "scoped_connections", scoped)
    ScriptAdapter.script.extend([reply(), reply()])
    run(ScriptPlugin(), SETTINGS, [text_check()])
    assert calls == [1]

    async def first_only():
        async with contextlib.aclosing(
            run_checks(ScriptPlugin(), "c", SETTINGS, [text_check("a"), text_check("b")])
        ) as results:
            async for _ in results:
                break

    asyncio.run(first_only())
    assert calls == [1, 1]
    assert len(ScriptAdapter.sent) == 2


def test_the_record_has_no_request_and_no_media_bytes(tmp_path):
    image = Image.from_bytes(base64.b64decode(PNG), media_type="image/png")
    request = LLMRequest(turns=[Input(parts=["What is this?", image])])

    def leaky(response):
        return Finding(
            "passed",
            capabilities={"media_input": {"image/png": {"inline": True}}},
            detail=f"echoed data:image/png;base64,{PNG}",
        )

    ScriptAdapter.script.append(reply())
    trial = Capabilities.model_validate({"media_input": {"image/png": {"inline": True}}})
    results = run(ScriptPlugin(), SETTINGS, [Check("media:image/png", request, leaky, trial=trial)])
    assert results[0].status == "passed"
    assert PNG not in results[0].detail
    record = check_record(results)
    text = json.dumps(record)
    assert PNG not in text and "base64,<omitted>" in text
    assert set(record["checks"][0]) == {
        "name",
        "status",
        "detail",
        "error",
        "usage",
        "model_name",
        "tokens",
        "seconds",
        "stopped",
        "capabilities",
        "settings",
        "reasoning_settings",
    }
    assert record["checks"][0]["capabilities"] == {"media_input": {"image/png": {"inline": True}}}
    saved = json.loads(save_checks(tmp_path / "sub" / "checks.json", results).read_text())
    assert saved == record


@pytest.mark.parametrize(
    "existing",
    [
        "models:\n  work:\n    model_name: openai/old\n",  # an old llm_config.yaml
        '{"models": {}}\n',  # JSON, but not a check record
        "not json at all\n",
    ],
)
def test_the_check_record_never_replaces_a_file_that_is_not_one(tmp_path, existing):
    path = tmp_path / "llm_config.yaml"
    path.write_text(existing)
    result = CheckResult(name="text", status="passed")
    with pytest.raises(FileExistsError, match="not a check record"):
        save_checks(path, [result])
    assert path.read_text() == existing


def test_the_check_record_replaces_an_earlier_record_or_an_empty_file(tmp_path):
    path = tmp_path / "checks.json"
    save_checks(path, [CheckResult(name="text", status="failed")])
    save_checks(path, [CheckResult(name="text", status="passed")])
    assert json.loads(path.read_text())["checks"][0]["status"] == "passed"
    empty = tmp_path / "empty.json"
    empty.write_text("")
    save_checks(empty, [CheckResult(name="text", status="passed")])
    assert json.loads(empty.read_text())["checks"][0]["name"] == "text"


# ---- the real openai-chat adapter over MockTransport ----

REAL_CHAT = "connect-openai-chat"


class ChatPlugin(FakePlugin):
    adapter = REAL_CHAT


@pytest.fixture
def real_chat():
    """openai-chat's classes in a row whose HTTP clients answer from ``answers``."""
    answers: deque[httpx.Response] = deque()
    seen: list[httpx.Request] = []
    clients: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return answers.popleft()

    def connections():
        transport = httpx.MockTransport(handler)
        pair = {
            "http_client": httpx.AsyncClient(transport=transport),
            "sync_http_client": httpx.Client(transport=transport),
        }
        clients.extend(pair.values())
        return pair

    register_adapter(
        REAL_CHAT,
        adapter="nooa.llm.adapters.openai_chat:OpenAIChatAdapter",
        settings="nooa.llm.adapters.openai_chat:OpenAIChatSettings",
        endpoint="base_url",
        connections=connections,
    )
    yield answers, seen, clients
    unregister(REAL_CHAT)


CHAT_SETTINGS = {"model": "nemotron", "base_url": "https://chat.example/v1", "api_key_env": None}


def test_real_openai_chat_checks(real_chat):
    answers, seen, clients = real_chat
    tool_call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "noop", "arguments": "{}"},
    }
    answers.extend(
        [
            httpx.Response(200, json=completion("OK")["json"]),
            httpx.Response(200, json=completion(None, tool_calls=[tool_call])["json"]),
            httpx.Response(400, json={"error": {"message": "response_format not supported"}}),
        ]
    )

    def noop() -> None:
        """Does nothing."""

    def called_tool(response):
        calls = [part for part in response.output.parts if isinstance(part, ToolCall)]
        return Finding("passed" if calls else "failed", capabilities={"tools": True})

    class Answer(BaseModel):
        answer: str

    checks = [
        text_check(judge=judge_ok),
        Check(
            "tools",
            LLMRequest(
                turns=[Input(parts=["Call noop."])],
                tools=[Tool.from_callable(noop)],
            ),
            called_tool,
            trial=Capabilities(tools=True),
            needs=("text",),
        ),
        Check(
            "structured_output:json_schema",
            LLMRequest(turns=[Input(parts=["Answer."])], output_type=Answer),
            passed,
            settings={"response_format": "json_schema"},
            needs=("text",),
        ),
    ]
    results = run(ChatPlugin(), CHAT_SETTINGS, checks)
    assert [r.status for r in results] == ["passed", "passed", "failed"]
    assert results[1].finding.capabilities == {"tools": True}
    assert results[2].error == "BadRequest" and "response_format" in results[2].detail
    assert [request.url.path for request in seen] == ["/v1/chat/completions"] * 3
    assert [json.loads(request.content)["model"] for request in seen] == ["nemotron"] * 3
    assert clients and all(client.is_closed for client in clients)
    assert not [key for key in _connections if key[0] == "openai-chat"]


def test_real_openai_chat_auth_failure_stops_the_run(real_chat):
    answers, seen, _ = real_chat
    answers.append(httpx.Response(401, json={"error": {"message": "bad key"}}))
    results = run(ChatPlugin(), CHAT_SETTINGS, [text_check("a"), text_check("b")])
    assert [(r.status, r.error) for r in results] == [("failed", "AuthError"), ("skipped", None)]
    assert len(seen) == 1


# ---- decision models through load_decision_model ----

REAL_DECISIONS = "connect-systemone"
ENDPOINT = "https://decision.example/v1/decisions"


class DecisionPlugin(FakePlugin):
    adapter = REAL_DECISIONS


@pytest.fixture
def real_decisions():
    answers: deque[httpx.Response] = deque()
    seen: list[httpx.Request] = []

    def connections():
        transport = httpx.MockTransport(lambda request: seen.append(request) or answers.popleft())
        return {
            "http_client": httpx.AsyncClient(transport=transport),
            "sync_http_client": httpx.Client(transport=transport),
        }

    register_adapter(
        REAL_DECISIONS,
        adapter="nooa.llm.adapters.systemone_decisions:SystemOneDecisionsAdapter",
        settings="nooa.llm.adapters.systemone_decisions:SystemOneDecisionsSettings",
        endpoint="endpoint",
        connections=connections,
        kind="decision",
        connect=DecisionPlugin,
    )
    yield answers, seen
    unregister(REAL_DECISIONS)


DECISION_SETTINGS = {"model": "typesafe/jev-1.13", "endpoint": ENDPOINT}


def decision_check(name: str = "decide", **fields: Any) -> Check:
    def judge(response):
        answer = response.answers.get("result")
        ok = isinstance(answer, BooleanAnswer)
        return Finding("passed" if ok else "failed", detail=f"answered {answer}")

    request = DecisionRequest(state="the sky is blue", questions={"result": BooleanQuestion("?")})
    return Check(name, request, judge, **fields)


def test_decision_checks_run_through_load_decision_model(real_decisions):
    answers, seen = real_decisions
    answers.extend(
        [
            httpx.Response(200, json={"answers": {"result": {"noul": 0.9}}}),
            httpx.Response(429, json={"error": "slow down"}),
        ]
    )
    results = run(DecisionPlugin(), DECISION_SETTINGS, [decision_check("a"), decision_check("b")])
    assert [r.status for r in results] == ["passed", "unclear"]
    assert results[0].model_name is None  # System One replies name no model
    assert results[1].error == "RateLimited"
    assert [str(request.url) for request in seen] == [ENDPOINT, ENDPOINT]
    assert json.loads(seen[0].content)["model"] == "typesafe/jev-1.13"


def test_decision_auth_failure_stops_the_run(real_decisions):
    answers, seen = real_decisions
    answers.append(httpx.Response(401, json={"error": "no"}))
    results = run(DecisionPlugin(), DECISION_SETTINGS, [decision_check("a"), decision_check("b")])
    assert [(r.status, r.error) for r in results] == [("failed", "AuthError"), ("skipped", None)]
    assert len(seen) == 1


def test_decision_checks_that_dont_fit_are_invalid(real_decisions):
    _, seen = real_decisions
    checks = [
        text_check("llm request"),
        decision_check("level", reasoning_level="high"),
        decision_check("tools", trial=Capabilities(tools=True)),
        decision_check("two calls", follow_up=lambda response: Finding("passed")),
        Check(
            "images",
            DecisionRequest(
                state={"inputs": {"photo": "<decision-image-1>"}},
                questions={"result": BooleanQuestion("?")},
                attachments=(
                    DecisionAttachment(
                        alias="<decision-image-1>",
                        input_names=("photo",),
                        image_url=f"data:image/png;base64,{PNG}",
                        media_type="image/png",
                    ),
                ),
            ),
            passed,
        ),
    ]
    results = run(DecisionPlugin(), DECISION_SETTINGS, checks)
    assert [r.status for r in results] == ["invalid"] * 5
    assert "needs a DecisionRequest" in results[0].detail
    assert "no follow-up" in results[3].detail
    assert "has images" in results[4].detail
    assert "no reasoning level" in results[1].detail
    assert "does not load" in results[2].detail
    assert not seen


# ---- Two-call checks (follow_up) ----


def again(response):
    return LLMRequest(turns=[Input(parts=["Say OK."]), response.output, Input(parts=["Again."])])


def test_follow_up_sends_a_second_call_and_judges_it(real_chat):
    answers, seen, _ = real_chat
    answers.extend(
        [
            httpx.Response(200, json=completion("first")["json"]),
            httpx.Response(200, json=completion("OK")["json"]),
        ]
    )
    [result] = run(ChatPlugin(), CHAT_SETTINGS, [text_check(judge=judge_ok, follow_up=again)])
    assert result.status == "passed"
    assert len(seen) == 2
    second = json.loads(seen[1].content)
    assert [m["role"] for m in second["messages"]] == ["user", "assistant", "user"]
    assert result.tokens == 2 * (19 + 3)


def test_follow_up_may_end_the_check(real_chat):
    answers, seen, _ = real_chat
    answers.append(httpx.Response(200, json=completion("first")["json"]))
    stop = lambda response: Finding("failed", detail="nothing to send back")  # noqa: E731
    [result] = run(ChatPlugin(), CHAT_SETTINGS, [text_check(follow_up=stop)])
    assert (result.status, result.detail) == ("failed", "nothing to send back")
    assert len(seen) == 1


def test_a_failing_second_call_is_read_by_its_class(real_chat):
    answers, seen, _ = real_chat
    answers.extend(
        [
            httpx.Response(200, json=completion("first")["json"]),
            httpx.Response(400, json={"error": {"message": "no"}}),
        ]
    )
    [result] = run(ChatPlugin(), CHAT_SETTINGS, [text_check(follow_up=again)])
    assert (result.status, result.error) == ("failed", "BadRequest")
    assert result.tokens > 19 + 3


@pytest.mark.parametrize(
    ("follow_up", "detail"),
    [
        (lambda response: 1 / 0, "follow-up failed"),
        (lambda response: "text", "not an LLMRequest"),
    ],
)
def test_a_broken_follow_up_is_invalid(real_chat, follow_up, detail):
    answers, seen, _ = real_chat
    answers.append(httpx.Response(200, json=completion("first")["json"]))
    [result] = run(ChatPlugin(), CHAT_SETTINGS, [text_check(follow_up=follow_up)])
    assert result.status == "invalid"
    assert detail in result.detail
    assert len(seen) == 1


def test_a_reply_cut_at_the_cap_has_no_follow_up(real_chat):
    answers, seen, _ = real_chat
    answers.append(httpx.Response(200, json=completion("fir", finish_reason="length")["json"]))
    [result] = run(ChatPlugin(), CHAT_SETTINGS, [text_check(follow_up=again)])
    assert result.status == "unclear"
    assert len(seen) == 1


def test_a_partial_usage_is_charged_its_estimate():
    ScriptAdapter.script.extend([reply(usage=LLMUsage(input_tokens=100)), reply()])
    checks = [text_check("a", token_estimate=900), text_check("b", token_estimate=200)]
    results = run(ScriptPlugin(), SETTINGS, checks, budget_tokens=1_000)
    assert [(r.status, r.tokens) for r in results] == [("passed", 900), ("skipped", 0)]


def test_a_follow_up_without_usage_is_charged_its_estimate_once():
    ScriptAdapter.script.extend([reply(usage=None), reply(usage=None)])
    check = text_check(token_estimate=6_000, follow_up=again)
    [result] = run(ScriptPlugin(), SETTINGS, [check])
    assert (result.status, result.tokens) == ("passed", 6_000)
    ScriptAdapter.script.extend([reply(tokens=(100, 20)), reply(usage=None)])
    [result] = run(ScriptPlugin(), SETTINGS, [check])
    assert result.tokens == 120 + 3_000
    ScriptAdapter.script.extend([reply(usage=None), BadRequest("no")])
    [result] = run(ScriptPlugin(), SETTINGS, [check])
    assert (result.error, result.tokens) == ("BadRequest", 6_000)


def test_the_run_s_connection_scope_stays_out_of_the_consumer():
    from nooa.llm import loader

    seen = []

    async def consume():
        async with contextlib.aclosing(
            run_checks(ScriptPlugin(), "c", SETTINGS, [text_check("a"), text_check("b")])
        ) as results:
            async for _ in results:
                seen.append(loader._scope_connections.get())

    ScriptAdapter.script.extend([reply(), reply()])
    asyncio.run(consume())
    assert seen == [None, None]
    assert len(ScriptAdapter.sent) == 2
