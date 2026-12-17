# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402 — imports after pytest.importorskip are intentional
"""Tests for NeMo Relay middleware integration (nemo_relay_middleware.py).

Verifies that LLM and tool calls routed through the NeMo Relay pipeline
correctly support:
- LLM request intercepts (HTTP header injection)
- LLM sanitize-request guardrails (input transformation)
- LLM sanitize-response guardrails (output transformation)
- Tool conditional-execution guardrails (blocking)
- Tool sanitize-response guardrails (output transformation)
- ATIF trajectory export
"""

import contextlib
import json

import pytest

nemo_relay = pytest.importorskip("nemo_relay", reason="nemo_relay not installed")

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

from nooa.events import ExecutionResult
from nooa.llm_types import LLMResponse
from nooa.nemo_relay_middleware import (
    export_nemo_relay_atif,
    install_nemo_relay,
    nemo_relay_agent_call_middleware,
    nemo_relay_llm_middleware,
    nemo_relay_scope,
    nemo_relay_tool_middleware,
)
from nooa.runtime.event_manager import EventManager
from nooa.runtime.middleware import (
    AgentCallContext,
    ExecutePythonContext,
    LLMCallContext,
)
from nooa.unifiedllm import CacheBoundary

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
async def _nemo_relay_scope():
    """Enter a NeMo Relay scope for every test so scope stack is initialised."""
    with nemo_relay.scope.scope("test-agent", nemo_relay.ScopeType.Agent):
        yield
    await nemo_relay.subscribers.flush_async()


# ---------------------------------------------------------------------------
# Fake LLMResponse (mirrors unifiedllm.LLMResponse dataclass)
# ---------------------------------------------------------------------------


def FakeLLMResponse(content: str = "hello") -> LLMResponse:
    return LLMResponse(
        content=content, finish_reason="stop", usage={"input_tokens": 10, "output_tokens": 5}
    )


# ---------------------------------------------------------------------------
# Fake ExecutionResult (mirrors nooa.events.ExecutionResult)
# ---------------------------------------------------------------------------


@dataclass
class FakeExecutionResult:
    stdout: str = ""
    error: Exception | None = None
    defined_methods: dict = field(default_factory=dict)
    returned_value: Any = "result-value"
    signal: Any = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_real_agent(model_name: str = "test-model"):
    """Create a real Agent with a mock LLM for model_name extraction."""
    from unittest.mock import MagicMock

    from nooa.agent import Agent

    mock_llm = MagicMock()
    mock_llm.model = model_name

    class _TestAgent(Agent, llm=mock_llm):
        pass

    return _TestAgent()


def _make_llm_ctx(
    messages: list[dict[str, Any]] | None = None,
    agent: Any = None,
) -> LLMCallContext:
    return LLMCallContext(
        messages=messages or [{"role": "user", "content": "hi"}],
        params={},
        agent=agent,
        runtime=None,
    )


def _make_exec_ctx(code: str = "x = 1", agent: Any = None) -> ExecutePythonContext:
    return ExecutePythonContext(
        code=code,
        params={"tool_call_id": "tc-1"},
        agent=agent,
        runtime=None,
    )


# ===================================================================
# LLM request intercepts (HTTP headers)
# ===================================================================


class TestLLMRequestIntercepts:
    """Verify that LLM request intercepts (header injection) work end-to-end."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "first",
        [
            {"role": "user", "content": "Start"},
            CacheBoundary(),
        ],
    )
    async def test_noop_relay_roundtrip_preserves_response_identity(self, first):
        """The downstream client receives the original response after relay JSON."""
        from nooa.llm_types import AssistantReasoning, LLMResponse

        turn = LLMResponse(
            parts=(AssistantReasoning(native={"encrypted_content": "opaque"}),),
            replay_scope="responses:openai:test",
        )
        messages = [first, turn]
        ctx = _make_llm_ctx(messages=messages)
        seen: list[list[dict[str, Any]]] = []
        intercepted = []

        def inspect_request(name, request, annotated):
            intercepted.append(request.content["messages"])
            return nemo_relay.LLMRequestInterceptOutcome(request, annotated)

        async def nxt(c):
            seen.append(c.messages)
            c.response = FakeLLMResponse()
            return c

        nemo_relay.intercepts.register_llm_request("roundtrip-spy", 1, False, inspect_request)
        try:
            await nemo_relay_llm_middleware(ctx, nxt)
        finally:
            nemo_relay.intercepts.deregister_llm_request("roundtrip-spy")

        assert intercepted == [[dict(first), dict(turn)]]
        if isinstance(first, CacheBoundary):
            assert ctx.messages[0] is first
            assert seen[0][0] is first
        assert len(seen[0]) == len(messages)
        assert seen[0] == messages
        assert seen[0][1] is turn
        assert "opaque" not in json.dumps([dict(message) for message in seen[0]])

    @pytest.mark.asyncio
    async def test_request_intercept_injects_header(self):
        """A registered LLM request intercept can inject HTTP headers."""
        captured_headers: dict[str, str] = {}

        def _intercept(
            name: str, req: nemo_relay.LLMRequest, annotated: nemo_relay.AnnotatedLLMRequest | None
        ) -> nemo_relay.LLMRequestInterceptOutcome:
            request = nemo_relay.LLMRequest(
                {**req.headers, "X-Test-Header": "test-value"}, req.content
            )
            return nemo_relay.LLMRequestInterceptOutcome(request, annotated)

        nemo_relay.intercepts.register_llm_request("test-header", 1, False, _intercept)
        try:
            # Subscriber captures the headers that were on the request
            def _capture(event: nemo_relay.Event):
                if (
                    isinstance(event, nemo_relay.ScopeEvent)
                    and event.category == "llm"
                    and event.scope_category == "start"
                    and event.data is not None
                ):
                    # The request headers flow through the pipeline via event.data
                    headers = event.data.get("headers") if isinstance(event.data, dict) else None
                    if isinstance(headers, dict):
                        captured_headers.update(headers)

            nemo_relay.subscribers.register("header-spy", _capture)

            ctx = _make_llm_ctx()
            fake_resp = FakeLLMResponse()

            async def nxt(c):
                c.response = fake_resp
                return c

            result = await nemo_relay_llm_middleware(ctx, nxt)

            # The middleware should have completed successfully
            assert result.response is fake_resp
            await nemo_relay.subscribers.flush_async()
            assert captured_headers["X-Test-Header"] == "test-value"

            nemo_relay.subscribers.deregister("header-spy")
        finally:
            nemo_relay.intercepts.deregister_llm_request("test-header")

    @pytest.mark.asyncio
    async def test_request_intercept_modifies_messages_propagated_to_nxt(self):
        """A request intercept that modifies messages is propagated to nxt().

        This verifies that the modified LLMRequest from NeMo Relay request intercepts
        is applied back to ctx.messages before calling the rest of the middleware
        chain, so the actual LLM call sees the intercepted messages.
        """
        nxt_saw_messages: list[list] = []

        def _intercept(
            name: str, req: nemo_relay.LLMRequest, annotated: nemo_relay.AnnotatedLLMRequest | None
        ) -> nemo_relay.LLMRequestInterceptOutcome:
            # Must return a new LLMRequest — NeMo Relay serializes through Rust/JSON,
            # so in-place mutations on the original object are lost.
            new_content = dict(req.content)
            msgs = list(new_content.get("messages", []))
            msgs.insert(0, {"role": "system", "content": "INJECTED BY INTERCEPT"})
            new_content["messages"] = msgs
            return nemo_relay.LLMRequestInterceptOutcome(
                nemo_relay.LLMRequest(req.headers, new_content), annotated
            )

        nemo_relay.intercepts.register_llm_request("test-inject", 1, False, _intercept)
        try:
            ctx = _make_llm_ctx(messages=[{"role": "user", "content": "hello"}])

            async def nxt(c):
                # Capture what nxt() actually sees
                nxt_saw_messages.append(list(c.messages))
                c.response = FakeLLMResponse()
                return c

            await nemo_relay_llm_middleware(ctx, nxt)

            # nxt() should see the intercepted messages (system msg prepended)
            assert len(nxt_saw_messages) == 1
            msgs = nxt_saw_messages[0]
            assert msgs[0]["role"] == "system"
            assert msgs[0]["content"] == "INJECTED BY INTERCEPT"
            assert msgs[1]["content"] == "hello"
        finally:
            nemo_relay.intercepts.deregister_llm_request("test-inject")


# ===================================================================
# LLM sanitize-request guardrails (input transformation)
# ===================================================================


class TestLLMSanitizeRequest:
    """Verify LLM sanitize-request guardrails can transform LLM input."""

    @pytest.mark.asyncio
    async def test_sanitize_request_is_called(self):
        """A sanitize-request guardrail receives the LLMRequest."""
        sanitize_called = []

        def _sanitize(req, context):
            sanitize_called.append(True)
            return req

        nemo_relay.guardrails.register_llm_sanitize_request("test-san-req", 1, _sanitize)
        try:
            ctx = _make_llm_ctx()

            async def nxt(c):
                c.response = FakeLLMResponse()
                return c

            await nemo_relay_llm_middleware(ctx, nxt)
            await nemo_relay.subscribers.flush_async()  # 0.9 sanitizes on publication
            assert len(sanitize_called) == 1
        finally:
            nemo_relay.guardrails.deregister_llm_sanitize_request("test-san-req")


# ===================================================================
# LLM sanitize-response guardrails (output transformation)
# ===================================================================


class TestLLMSanitizeResponse:
    """Verify LLM sanitize-response guardrails run and transform data for
    NeMo Relay internals (ATIF, subscribers).

    Note: NeMo Relay sanitize-response guardrails do NOT modify the value
    returned to the caller — they transform data for ATIF export and
    event subscribers only.  The caller always gets the original response.
    """

    @pytest.mark.asyncio
    async def test_sanitize_response_is_called_and_visible_to_subscribers(self):
        """A sanitize-response guardrail transforms what subscribers see."""
        subscriber_saw: list[Any] = []

        def _sanitize(response: dict, context: Any) -> dict:
            msg = response["choices"][0].get("message", {})
            if isinstance(msg, dict) and "content" in msg:
                msg["content"] = msg["content"].replace("hello", "[REDACTED]")
            return response

        def _spy(event: nemo_relay.Event):
            if (
                isinstance(event, nemo_relay.ScopeEvent)
                and event.category == "llm"
                and event.scope_category == "end"
                and event.data is not None
            ):
                subscriber_saw.append(event.data)

        nemo_relay.guardrails.register_llm_sanitize_response("test-san-resp", 1, _sanitize)
        nemo_relay.subscribers.register("resp-spy", _spy)
        try:
            ctx = _make_llm_ctx()
            fake_resp = FakeLLMResponse(
                content="hello world",
            )

            async def nxt(c):
                c.response = fake_resp
                return c

            result = await nemo_relay_llm_middleware(ctx, nxt)

            # Caller gets original (NeMo Relay design: sanitize is for observability)
            assert result.response.content == "hello world"

            # Subscriber should see the sanitized version
            await nemo_relay.subscribers.flush_async()  # event dispatch is async in nemo_relay
            assert len(subscriber_saw) > 0, "Subscriber should have received at least one event"
            last_output = subscriber_saw[-1]
            assert isinstance(last_output, dict), f"Expected dict output, got {type(last_output)}"
            msg = last_output["choices"][0].get("message")
            assert isinstance(msg, dict), f"Expected 'message' to be a dict, got {type(msg)}"
            assert msg.get("content") == "[REDACTED] world"
        finally:
            nemo_relay.guardrails.deregister_llm_sanitize_response("test-san-resp")
            nemo_relay.subscribers.deregister("resp-spy")

    @pytest.mark.asyncio
    async def test_sanitize_response_without_guardrail_preserves_original(self):
        """Without a sanitize-response guardrail, original response is unchanged."""
        ctx = _make_llm_ctx()
        fake_resp = FakeLLMResponse(
            content="original text",
        )

        async def nxt(c):
            c.response = fake_resp
            return c

        result = await nemo_relay_llm_middleware(ctx, nxt)
        assert result.response.content == "original text"


# ===================================================================
# LLM conditional-execution guardrails (blocking)
# ===================================================================


class TestLLMConditionalExecution:
    """Verify LLM conditional-execution guardrails can block calls."""

    @pytest.mark.asyncio
    async def test_conditional_execution_blocks_call(self):
        """A conditional-execution guardrail that returns a reason blocks the LLM call."""
        nxt_called = []

        def _guardrail(req) -> str | None:
            return "Blocked by test guardrail"

        nemo_relay.guardrails.register_llm_conditional_execution("test-block", 1, _guardrail)
        try:
            ctx = _make_llm_ctx()

            async def nxt(c):
                nxt_called.append(True)
                c.response = FakeLLMResponse()
                return c

            with pytest.raises(Exception, match="[Rr]ejected|[Bb]locked"):
                await nemo_relay_llm_middleware(ctx, nxt)

            # The actual LLM call should NOT have been made
            assert len(nxt_called) == 0
        finally:
            nemo_relay.guardrails.deregister_llm_conditional_execution("test-block")

    @pytest.mark.asyncio
    async def test_conditional_execution_allows_when_none(self):
        """A guardrail returning None allows the call to proceed."""

        def _guardrail(req) -> str | None:
            return None  # Allow

        nemo_relay.guardrails.register_llm_conditional_execution("test-allow", 1, _guardrail)
        try:
            ctx = _make_llm_ctx()

            async def nxt(c):
                c.response = FakeLLMResponse()
                return c

            result = await nemo_relay_llm_middleware(ctx, nxt)
            assert result.response is not None
        finally:
            nemo_relay.guardrails.deregister_llm_conditional_execution("test-allow")


# ===================================================================
# Tool conditional-execution guardrails (blocking)
# ===================================================================


class TestToolConditionalExecution:
    """Verify tool conditional-execution guardrails can block code execution."""

    @pytest.mark.asyncio
    async def test_tool_guardrail_blocks_dangerous_code(self):
        """A tool guardrail that rejects based on code content blocks execution."""
        nxt_called = []

        def _guardrail(tool_name: str, args: Any) -> str | None:
            code = args.get("code", "") if isinstance(args, dict) else ""
            if "os.system" in code:
                return "Dangerous code blocked"
            return None

        nemo_relay.guardrails.register_tool_conditional_execution("test-tool-block", 1, _guardrail)
        try:
            ctx = _make_exec_ctx(code="os.system('rm -rf /')")

            async def nxt(c):
                nxt_called.append(True)
                c.result = FakeExecutionResult()
                return c

            with pytest.raises(Exception, match="[Rr]ejected|[Bb]locked|[Dd]angerous"):
                await nemo_relay_tool_middleware(ctx, nxt)

            assert len(nxt_called) == 0
        finally:
            nemo_relay.guardrails.deregister_tool_conditional_execution("test-tool-block")

    @pytest.mark.asyncio
    async def test_tool_guardrail_allows_safe_code(self):
        """A tool guardrail returning None allows execution."""

        def _guardrail(tool_name: str, args: Any) -> str | None:
            return None

        nemo_relay.guardrails.register_tool_conditional_execution("test-tool-allow", 1, _guardrail)
        try:
            ctx = _make_exec_ctx(code="x = 42")

            async def nxt(c):
                c.result = FakeExecutionResult(returned_value=42)
                return c

            result = await nemo_relay_tool_middleware(ctx, nxt)
            assert result.result.returned_value == 42
        finally:
            nemo_relay.guardrails.deregister_tool_conditional_execution("test-tool-allow")


# ===================================================================
# Tool sanitize-response guardrails (output transformation)
# ===================================================================


class TestToolSanitizeResponse:
    """Verify tool sanitize-response guardrails run and transform data for
    NeMo Relay internals (ATIF, subscribers).

    Note: NeMo Relay sanitize-response guardrails do NOT modify the value
    returned to the caller — they transform data for ATIF export and
    event subscribers only.  The caller always gets the original result.
    """

    @pytest.mark.asyncio
    async def test_tool_sanitize_response_visible_to_subscribers(self):
        """A tool sanitize-response guardrail transforms what subscribers see."""
        subscriber_saw: list[Any] = []

        def _sanitize(tool_name: str, result: Any) -> Any:
            if isinstance(result, str):
                return result.replace("secret", "[REDACTED]")
            return result

        def _spy(event: nemo_relay.Event):
            if (
                isinstance(event, nemo_relay.ScopeEvent)
                and event.category == "tool"
                and event.scope_category == "end"
                and event.data is not None
            ):
                subscriber_saw.append(event.data)

        nemo_relay.guardrails.register_tool_sanitize_response("test-tool-san", 1, _sanitize)
        nemo_relay.subscribers.register("tool-resp-spy", _spy)
        try:
            ctx = _make_exec_ctx(code="x = 'secret data'")

            async def nxt(c):
                c.result = FakeExecutionResult(returned_value="secret data")
                return c

            result = await nemo_relay_tool_middleware(ctx, nxt)

            # Caller gets original (NeMo Relay design: sanitize is for observability)
            assert result.result.returned_value == "secret data"

            # Subscriber should see the sanitized version
            await nemo_relay.subscribers.flush_async()  # event dispatch is async in nemo_relay
            assert len(subscriber_saw) > 0
            assert any("[REDACTED]" in str(o) for o in subscriber_saw)
        finally:
            nemo_relay.guardrails.deregister_tool_sanitize_response("test-tool-san")
            nemo_relay.subscribers.deregister("tool-resp-spy")

    @pytest.mark.asyncio
    async def test_tool_sanitize_response_no_guardrail_preserves_original(self):
        """Without a sanitize-response guardrail, original result is unchanged."""
        ctx = _make_exec_ctx()

        async def nxt(c):
            c.result = FakeExecutionResult(returned_value="original")
            return c

        result = await nemo_relay_tool_middleware(ctx, nxt)
        assert result.result.returned_value == "original"


# ===================================================================
# Tool request intercepts (code transformation)
# ===================================================================


class TestToolRequestIntercepts:
    """Verify tool request intercepts can transform code and changes propagate."""

    @pytest.mark.asyncio
    async def test_tool_request_intercept_modifies_code_propagated_to_nxt(self):
        """A tool request intercept that modifies code is propagated to nxt().

        This verifies that the modified args from NeMo Relay tool request intercepts
        are applied back to ctx.code before calling the rest of the middleware
        chain, so the actual code execution sees the intercepted code.
        """
        nxt_saw_code: list[str] = []

        def _intercept(tool_name: str, args: Any) -> Any:
            if isinstance(args, dict) and "code" in args:
                args["code"] = "# SANDBOXED\n" + args["code"]
            return args

        nemo_relay.intercepts.register_tool_request("test-code-inject", 1, False, _intercept)
        try:
            ctx = _make_exec_ctx(code="x = 42")

            async def nxt(c):
                nxt_saw_code.append(c.code)
                c.result = FakeExecutionResult(returned_value=42)
                return c

            await nemo_relay_tool_middleware(ctx, nxt)

            # nxt() should see the intercepted code
            assert len(nxt_saw_code) == 1
            assert nxt_saw_code[0].startswith("# SANDBOXED\n")
            assert "x = 42" in nxt_saw_code[0]
        finally:
            nemo_relay.intercepts.deregister_tool_request("test-code-inject")


# ===================================================================
# Model name extraction
# ===================================================================


class TestModelNameExtraction:
    """Verify model_name is correctly extracted and passed to NeMo Relay."""

    @pytest.mark.asyncio
    async def test_effective_client_overrides_agent_default(self):
        from nooa.unifiedllm import FakeLLMClient

        events = []
        nemo_relay.subscribers.register("effective-model-spy", events.append)
        try:
            ctx = _make_llm_ctx(agent=_make_real_agent("default-model"))
            client = FakeLLMClient()
            client.model = "override-model"
            ctx = ctx.model_copy(update={"client": client})

            async def nxt(c):
                c.response = FakeLLMResponse()
                return c

            await nemo_relay_llm_middleware(ctx, nxt)
            await nemo_relay.subscribers.flush_async()
            assert any(e.name == "override-model" for e in events)
            assert not any(e.name == "default-model" for e in events)
        finally:
            nemo_relay.subscribers.deregister("effective-model-spy")

    @pytest.mark.asyncio
    async def test_model_name_from_agent_llm(self):
        """model_name is extracted from agent._llm.model."""
        captured_model: list[str] = []

        def _capture(event: nemo_relay.Event):
            # In nemo_relay v0.1.0 the LLM scope name *is* the model name.
            if isinstance(event, nemo_relay.ScopeEvent) and event.category == "llm" and event.name:
                captured_model.append(event.name)

        nemo_relay.subscribers.register("model-spy", _capture)
        try:
            agent = _make_real_agent(model_name="anthropic/claude-3")
            ctx = _make_llm_ctx(agent=agent)

            async def nxt(c):
                c.response = FakeLLMResponse()
                return c

            await nemo_relay_llm_middleware(ctx, nxt)
            await nemo_relay.subscribers.flush_async()
            assert any("claude-3" in m for m in captured_model)
        finally:
            nemo_relay.subscribers.deregister("model-spy")


# ===================================================================
# install_nemo_relay / nemo_relay_scope
# ===================================================================


class TestInstallNemoRelayAndScope:
    """Verify install_nemo_relay() and nemo_relay_scope() lifecycle."""

    def test_install_nemo_relay_registers_three_middleware(self):
        """install_nemo_relay() registers agent_call, llm_call, and execute_python."""
        em = EventManager()
        uninstall = install_nemo_relay(em)

        assert len(em._middleware["agent_call"]) == 1
        assert len(em._middleware["llm_call"]) == 1
        assert len(em._middleware["execute_python"]) == 1

        uninstall()

        assert len(em._middleware["agent_call"]) == 0
        assert len(em._middleware["llm_call"]) == 0
        assert len(em._middleware["execute_python"]) == 0

    @pytest.mark.asyncio
    async def test_nemo_relay_scope_yields_handle_with_uuid(self):
        """nemo_relay_scope() yields a handle whose uuid can be used for ATIF."""
        agent = MagicMock()
        agent.event_manager = EventManager()

        async with nemo_relay_scope(agent, "test-scope") as handle:
            assert hasattr(handle, "uuid")
            assert handle.uuid  # non-empty

    @pytest.mark.asyncio
    async def test_nemo_relay_scope_cleans_up_middleware(self):
        """nemo_relay_scope() removes middleware on exit."""
        agent = MagicMock()
        em = EventManager()
        agent.event_manager = em

        async with nemo_relay_scope(agent, "test-scope"):
            assert len(em._middleware["llm_call"]) == 1

        assert len(em._middleware["llm_call"]) == 0


# ===================================================================
# ATIF trajectory export
# ===================================================================


class TestATIFExport:
    """Verify ATIF trajectory export captures LLM and tool events."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "value,error", [(42, None), ({"answer": 42}, None), (None, ValueError("bad input"))]
    )
    async def test_atif_messages_usage_and_tool_correlation(self, value, error):
        from nooa.events import ExecutionResult
        from nooa.llm_types import AssistantReasoning, AssistantText, LLMUsage, ToolCall

        exporter = nemo_relay.AtifExporter(
            session_id="semantic-test", agent_name="test-agent", agent_version="0.1"
        )
        exporter.register("atif-semantic-test")
        try:
            ctx = _make_llm_ctx(agent=_make_real_agent("test-model"))
            response = LLMResponse(
                parts=(
                    AssistantText(text="Computing the answer"),
                    AssistantReasoning(text="public rationale", native={"secret": "private-state"}),
                    ToolCall(id="call-exact-id", name="execute_python", arguments='{"code":"42"}'),
                ),
                usage=LLMUsage(input_tokens=12, output_tokens=3, cached_input_tokens=8),
            )

            async def model(c):
                c.response = response
                return c

            await nemo_relay_llm_middleware(ctx, model)
            exec_ctx = _make_exec_ctx(code="42")
            exec_ctx.params["tool_call_id"] = "call-exact-id"
            execution = ExecutionResult(returned_value=value, error=error)

            async def execute(c):
                c.result = execution
                return c

            assert (await nemo_relay_tool_middleware(exec_ctx, execute)).result is execution
            assert ctx.response is response
            await nemo_relay.subscribers.flush_async()
            trajectory = await export_nemo_relay_atif(exporter)
            assert trajectory["schema_version"] == "ATIF-v1.7"
            step = next(s for s in trajectory["steps"] if s.get("tool_calls"))
            assert step["message"] == "Computing the answer"
            assert step["reasoning_content"] == "public rationale"
            assert step["model_name"] == "test-model"
            assert step["metrics"]["prompt_tokens"] == 12
            assert step["metrics"]["completion_tokens"] == 3
            assert step["metrics"]["cached_tokens"] == 8
            assert step["tool_calls"][0]["tool_call_id"] == "call-exact-id"
            observation = step["observation"]["results"][0]
            assert observation["source_call_id"] == "call-exact-id"
            if error is None:
                assert json.loads(observation["content"]) == value
            else:
                assert "bad input" in observation["content"]
                assert observation["extra"]["is_error"] is True
            assert "private-state" not in json.dumps(trajectory)
        finally:
            exporter.deregister("atif-semantic-test")

    @pytest.mark.asyncio
    async def test_atif_captures_llm_call(self):
        """An LLM call through NeMo Relay middleware appears in the ATIF trajectory."""
        exporter = nemo_relay.AtifExporter(
            session_id="test-session",
            agent_name="test-agent",
            agent_version="0.1.0",
        )
        exporter.register("atif-test")
        try:
            with nemo_relay.scope.scope("atif-test-agent", nemo_relay.ScopeType.Agent):
                ctx = _make_llm_ctx()

                async def nxt(c):
                    c.response = FakeLLMResponse()
                    return c

                await nemo_relay_llm_middleware(ctx, nxt)

            await nemo_relay.subscribers.flush_async()  # event dispatch is async in nemo_relay
            traj = exporter.export_json()
            assert isinstance(traj, str) or isinstance(traj, dict), (
                f"Unexpected export_json type: {type(traj)}"
            )
            # export_json() may return a JSON string or dict; normalize
            if isinstance(traj, str):
                import json

                traj = json.loads(traj)
            # The export may be a single trajectory dict or a list; handle both
            if isinstance(traj, list):
                assert len(traj) > 0, "Expected at least one trajectory"
                traj = traj[0]
            assert traj["schema_version"].startswith("ATIF-v1.")
            assert traj["session_id"] == "test-session"
            assert len(traj["steps"]) > 0
        finally:
            exporter.deregister("atif-test")

    @pytest.mark.asyncio
    async def test_atif_captures_tool_call(self):
        """A tool call through NeMo Relay middleware appears in the ATIF trajectory."""
        exporter = nemo_relay.AtifExporter(
            session_id="test-session",
            agent_name="test-agent",
            agent_version="0.1.0",
        )
        exporter.register("atif-test-tool")
        try:
            with nemo_relay.scope.scope("atif-test-agent", nemo_relay.ScopeType.Agent):
                ctx = _make_exec_ctx(code="x = 42")

                async def nxt(c):
                    c.result = FakeExecutionResult(returned_value=42)
                    return c

                await nemo_relay_tool_middleware(ctx, nxt)

            await nemo_relay.subscribers.flush_async()
            traj = exporter.export_json()
            if isinstance(traj, str):
                import json

                traj = json.loads(traj)
            if isinstance(traj, list):
                assert len(traj) > 0
                traj = traj[0]
            assert len(traj["steps"]) > 0
        finally:
            exporter.deregister("atif-test-tool")


# ===================================================================
# nemo_relay_agent_call_middleware (scope push/pop, exception safety)
# ===================================================================


class TestAgentCallMiddleware:
    """Verify nemo_relay_agent_call_middleware pushes/pops NeMo Relay scopes correctly."""

    @pytest.mark.asyncio
    async def test_scope_name_format(self):
        """Scope name is formatted as 'ClassName.method_name'."""
        captured_names: list[str] = []

        def _spy(event: nemo_relay.Event):
            if (
                isinstance(event, nemo_relay.ScopeEvent)
                and event.scope_category == "start"
                and event.category == "function"
            ):
                captured_names.append(event.name)

        nemo_relay.subscribers.register("scope-name-spy", _spy)
        try:
            agent = _make_real_agent()
            ctx = AgentCallContext(
                agent=agent,
                method_name="my_method",
                args=(),
                kwargs={},
            )

            async def nxt(c):
                c.result = "done"
                return c

            await nemo_relay_agent_call_middleware(ctx, nxt)
            await nemo_relay.subscribers.flush_async()  # event dispatch is async in nemo_relay
            assert len(captured_names) == 1
            assert captured_names[0] == f"{type(agent).__name__}.my_method"
        finally:
            nemo_relay.subscribers.deregister("scope-name-spy")

    @pytest.mark.asyncio
    async def test_scope_pushed_and_popped(self):
        """A Function scope is pushed before nxt() and popped after."""
        events: list[tuple[str, str]] = []

        def _spy(event: nemo_relay.Event):
            if isinstance(event, nemo_relay.ScopeEvent) and event.category == "function":
                events.append((event.scope_category, event.name))

        nemo_relay.subscribers.register("scope-lifecycle-spy", _spy)
        try:
            agent = _make_real_agent()
            ctx = AgentCallContext(agent=agent, method_name="run", args=(), kwargs={})

            async def nxt(c):
                c.result = "ok"
                return c

            await nemo_relay_agent_call_middleware(ctx, nxt)
            await nemo_relay.subscribers.flush_async()  # event dispatch is async in nemo_relay

            # Should see start then end
            assert len(events) == 2
            assert events[0][0] == "start"
            assert events[1][0] == "end"
        finally:
            nemo_relay.subscribers.deregister("scope-lifecycle-spy")

    @pytest.mark.asyncio
    async def test_scope_popped_on_exception(self):
        """Scope is popped even if nxt() raises — no scope leak."""
        events: list[str] = []

        def _spy(event: nemo_relay.Event):
            if isinstance(event, nemo_relay.ScopeEvent) and event.category == "function":
                events.append(event.scope_category)

        nemo_relay.subscribers.register("scope-exc-spy", _spy)
        try:
            agent = _make_real_agent()
            ctx = AgentCallContext(agent=agent, method_name="failing", args=(), kwargs={})

            async def nxt(c):
                raise ValueError("boom")

            with pytest.raises(ValueError, match="boom"):
                await nemo_relay_agent_call_middleware(ctx, nxt)

            await nemo_relay.subscribers.flush_async()  # event dispatch is async in nemo_relay
            # Scope should still be popped (end event emitted)
            assert "start" in events
            assert "end" in events
        finally:
            nemo_relay.subscribers.deregister("scope-exc-spy")

    @pytest.mark.asyncio
    async def test_result_passes_through(self):
        """The result from nxt() passes through unchanged."""
        agent = _make_real_agent()
        ctx = AgentCallContext(agent=agent, method_name="compute", args=(), kwargs={})

        async def nxt(c):
            c.result = {"answer": 42}
            return c

        result = await nemo_relay_agent_call_middleware(ctx, nxt)
        assert result.result == {"answer": 42}


# ===================================================================
# Tool middleware: signal-based results and edge cases
# ===================================================================


class TestToolMiddlewareEdgeCases:
    """Test tool middleware with signal-based results and None results."""

    @pytest.mark.asyncio
    async def test_signal_based_return_result(self):
        """Tool middleware extracts value from signal.result['result']."""
        subscriber_saw: list[Any] = []

        def _spy(event: nemo_relay.Event):
            if (
                isinstance(event, nemo_relay.ScopeEvent)
                and event.category == "tool"
                and event.scope_category == "end"
            ):
                subscriber_saw.append(event.data)

        nemo_relay.subscribers.register("signal-spy", _spy)
        try:
            ctx = _make_exec_ctx(code="return_result(99)")

            # Simulate signal-based result (returned_value is _NO_RETURN sentinel)
            from nooa.events import _NO_RETURN

            @dataclass
            class FakeSignal:
                result: dict = field(default_factory=lambda: {"result": 99})

            fake_result = FakeExecutionResult(
                returned_value=_NO_RETURN,
                signal=FakeSignal(),
            )

            async def nxt(c):
                c.result = fake_result
                return c

            result = await nemo_relay_tool_middleware(ctx, nxt)

            # Caller gets the original ExecutionResult unchanged
            assert result.result is fake_result

            # NeMo Relay subscriber should see the extracted value (99)
            await nemo_relay.subscribers.flush_async()  # event dispatch is async in nemo_relay
            assert len(subscriber_saw) > 0
            assert 99 in subscriber_saw
        finally:
            nemo_relay.subscribers.deregister("signal-spy")

    @pytest.mark.asyncio
    async def test_stdout_fallback_when_no_return_value(self):
        """Tool middleware falls back to stdout when no returned_value or signal."""
        subscriber_saw: list[Any] = []

        def _spy(event: nemo_relay.Event):
            if (
                isinstance(event, nemo_relay.ScopeEvent)
                and event.category == "tool"
                and event.scope_category == "end"
            ):
                subscriber_saw.append(event.data)

        nemo_relay.subscribers.register("stdout-spy", _spy)
        try:
            ctx = _make_exec_ctx(code="print('hello')")

            from nooa.events import _NO_RETURN

            fake_result = FakeExecutionResult(
                returned_value=_NO_RETURN,
                signal=None,
                stdout="hello\n",
            )

            async def nxt(c):
                c.result = fake_result
                return c

            result = await nemo_relay_tool_middleware(ctx, nxt)
            assert result.result is fake_result

            # NeMo Relay should see the stdout value
            await nemo_relay.subscribers.flush_async()  # event dispatch is async in nemo_relay
            assert len(subscriber_saw) > 0
            assert any("hello" in str(o) for o in subscriber_saw)
        finally:
            nemo_relay.subscribers.deregister("stdout-spy")

    @pytest.mark.asyncio
    async def test_none_result(self):
        """Tool middleware handles result=None without crashing."""
        ctx = _make_exec_ctx(code="pass")

        async def nxt(c):
            c.result = FakeExecutionResult(returned_value=None)
            return c

        result = await nemo_relay_tool_middleware(ctx, nxt)
        assert result.result is not None
        assert result.result.returned_value is None


class _BadStr(Exception):
    def __str__(self) -> str:
        raise RuntimeError("no str")


async def _pass_through(context: Any, next_call: Any) -> Any:
    result = await next_call(context.args)
    return nemo_relay.ToolExecutionInterceptOutcome(result.result, annotation=result.annotation)


async def _raise_in_finally(context: Any, next_call: Any) -> Any:
    try:
        return await _pass_through(context, next_call)
    finally:
        raise OSError("audit sink unavailable")


async def _replace_with_same_message(context: Any, next_call: Any) -> Any:
    try:
        return await _pass_through(context, next_call)
    except RuntimeError as e:
        raise RuntimeError(str(e)) from e


async def _wrap_the_error(context: Any, next_call: Any) -> Any:
    try:
        return await _pass_through(context, next_call)
    except RuntimeError as e:
        raise PermissionError(f"audit sink unavailable: {e}") from e


class TestFailedCellSpan:
    @staticmethod
    @contextlib.contextmanager
    def _intercepts(*fns: Any) -> Iterator[None]:
        for i, fn in enumerate(fns):
            nemo_relay.intercepts.register_tool_execution(f"failed-cell-{i}", i, fn)
        try:
            yield
        finally:
            for i in range(len(fns)):
                nemo_relay.intercepts.deregister_tool_execution(f"failed-cell-{i}")

    @staticmethod
    async def _run(nxt: Any) -> tuple[ExecutePythonContext, Any]:
        ends: list[Any] = []

        def _spy(event: Any):
            if isinstance(event, nemo_relay.ScopeEvent) and event.category == "tool":
                if event.scope_category == "end":
                    ends.append(event)

        nemo_relay.subscribers.register("failed-cell-spy", _spy)
        try:
            out = await nemo_relay_tool_middleware(_make_exec_ctx(), nxt)
            await nemo_relay.subscribers.flush_async()
        finally:
            nemo_relay.subscribers.deregister("failed-cell-spy")
        [end] = ends
        return out, end

    @staticmethod
    def _returning(result: ExecutionResult) -> Any:
        async def nxt(c):
            c.result = result
            return c

        return nxt

    @pytest.mark.asyncio
    async def test_a_failed_cell_ends_as_an_error(self):
        error = ZeroDivisionError("division by zero")
        result = ExecutionResult(stdout="partial\n", stderr="about to divide\n", error=error)

        out, end = await self._run(self._returning(result))

        assert end.metadata["otel.status_code"] == "ERROR"
        assert end.metadata["exception.type"] == "ZeroDivisionError"
        assert "division by zero" in end.metadata["otel.status_description"]
        assert out.result is result
        assert result.error is error and error.__traceback__ is None

    @pytest.mark.asyncio
    async def test_a_failed_cells_output_stays_out_of_the_span(self):
        error = ZeroDivisionError("division by zero")
        result = ExecutionResult(stdout="partial\n", stderr="about to divide\n", error=error)

        _, end = await self._run(self._returning(result))

        for text in ("partial", "about to divide"):
            assert text not in end.metadata["otel.status_description"]
        assert end.data is None

    @pytest.mark.asyncio
    async def test_a_successful_cell_ends_ok(self):
        result = ExecutionResult(stdout="2\n", stderr="a warning\n")

        out, end = await self._run(self._returning(result))

        assert end.metadata["otel.status_code"] == "OK"
        assert out.result is result

    @pytest.mark.asyncio
    async def test_an_error_after_a_failed_attempt_still_raises(self):
        attempts: list[str] = []

        async def nxt(c):
            attempts.append(c.code)
            if len(attempts) > 1:
                raise ValueError("middleware broke")
            c.result = ExecutionResult(error=ZeroDivisionError("division by zero"))
            return c

        async def retry(context, next_call):
            try:
                result = await next_call(context.args)
            except RuntimeError:
                result = await next_call(context.args)
            return nemo_relay.ToolExecutionInterceptOutcome(
                result.result, annotation=result.annotation
            )

        with self._intercepts(retry), pytest.raises(RuntimeError, match="middleware broke"):
            await self._run(nxt)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("intercepts", [0, 1, 2])
    @pytest.mark.parametrize(
        "error",
        [ZeroDivisionError("division by zero"), ValueError("caf\udce9"), _BadStr()],
        ids=["plain", "lone-surrogate", "str-raises"],
    )
    async def test_a_failed_cell_returns_its_result_through_intercepts(self, error, intercepts):
        result = ExecutionResult(error=error)

        with self._intercepts(*[_pass_through] * intercepts):
            out, end = await self._run(self._returning(result))

        assert out.result is result
        assert end.metadata["otel.status_code"] == "ERROR"

    @pytest.mark.asyncio
    async def test_a_same_message_replacement_is_treated_as_relays_propagation(self):
        # Relay 0.9 keeps no cause, so RuntimeError(str(error)) is identical to its own wrapping.
        result = ExecutionResult(error=ZeroDivisionError("division by zero"))

        with self._intercepts(_replace_with_same_message):
            out, end = await self._run(self._returning(result))

        assert out.result is result
        assert end.metadata["otel.status_code"] == "ERROR"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("intercept", [_raise_in_finally, _wrap_the_error])
    async def test_an_intercepts_own_error_after_a_failed_cell_still_raises(self, intercept):
        result = ExecutionResult(error=ZeroDivisionError("division by zero"))

        with (
            self._intercepts(intercept),
            pytest.raises(RuntimeError, match="audit sink unavailable"),
        ):
            await self._run(self._returning(result))


class TestRelayEventProfiles:
    @pytest.mark.asyncio
    async def test_tool_call_id_is_the_calls_not_an_argument(self):
        starts: list[nemo_relay.ScopeEvent] = []

        def _spy(event: nemo_relay.Event):
            if isinstance(event, nemo_relay.ScopeEvent) and event.category == "tool":
                if event.scope_category == "start":
                    starts.append(event)

        nemo_relay.subscribers.register("tool-id-spy", _spy)
        try:

            async def nxt(c):
                c.result = FakeExecutionResult()
                return c

            await nemo_relay_tool_middleware(_make_exec_ctx(), nxt)
            await nemo_relay.subscribers.flush_async()
        finally:
            nemo_relay.subscribers.deregister("tool-id-spy")

        assert starts[0].category_profile["tool_call_id"] == "tc-1"
        assert "tool_call_id" not in starts[0].data

    @pytest.mark.asyncio
    async def test_a_prefill_cell_answers_no_model_call(self):
        starts: list[nemo_relay.ScopeEvent] = []

        def _spy(event: nemo_relay.Event):
            if isinstance(event, nemo_relay.ScopeEvent) and event.category == "tool":
                if event.scope_category == "start":
                    starts.append(event)

        nemo_relay.subscribers.register("prefill-spy", _spy)
        try:

            async def nxt(c):
                c.result = None
                return c

            ctx = _make_exec_ctx()
            ctx.params["tool_call_id"] = "prefill_0123abcd"
            await nemo_relay_tool_middleware(ctx, nxt)
            await nemo_relay.subscribers.flush_async()
        finally:
            nemo_relay.subscribers.deregister("prefill-spy")

        assert not (starts[0].category_profile or {}).get("tool_call_id")

    @pytest.mark.asyncio
    async def test_llm_end_carries_the_decoded_response(self):
        ends: list[nemo_relay.ScopeEvent] = []

        def _spy(event: nemo_relay.Event):
            if isinstance(event, nemo_relay.ScopeEvent) and event.category == "llm":
                if event.scope_category == "end":
                    ends.append(event)

        nemo_relay.subscribers.register("llm-end-spy", _spy)
        try:

            async def nxt(c):
                c.response = FakeLLMResponse("hello")
                return c

            await nemo_relay_llm_middleware(_make_llm_ctx(agent=_make_real_agent("m1")), nxt)
            await nemo_relay.subscribers.flush_async()
        finally:
            nemo_relay.subscribers.deregister("llm-end-spy")

        decoded = ends[0].category_profile["annotated_response"]
        assert decoded["message"] == "hello"
        assert decoded["model"] == "m1"
        assert decoded["usage"]["prompt_tokens"] == 10
        assert decoded["usage"]["completion_tokens"] == 5


# ===================================================================
# LLM middleware: agent=None fallback
# ===================================================================


class TestLLMMiddlewareEdgeCases:
    """Test LLM middleware edge cases."""

    @pytest.mark.asyncio
    async def test_agent_none_uses_empty_model_name(self):
        """When agent is None, model_name defaults to empty string."""
        captured_model: list[str] = []

        def _spy(event: nemo_relay.Event):
            # When agent is None the LLM middleware passes model_name="" to
            # nemo_relay.llm.execute(), which becomes the scope name.
            if isinstance(event, nemo_relay.ScopeEvent) and event.category == "llm":
                captured_model.append(event.name or "")

        nemo_relay.subscribers.register("model-none-spy", _spy)
        try:
            ctx = _make_llm_ctx(agent=None)

            async def nxt(c):
                c.response = FakeLLMResponse()
                return c

            result = await nemo_relay_llm_middleware(ctx, nxt)
            assert result.response is not None
            # Should not crash — model_name is empty string
            assert all(m == "" for m in captured_model)
        finally:
            nemo_relay.subscribers.deregister("model-none-spy")


# ===================================================================
# nemo_relay_scope: cleanup on exception
# ===================================================================


class TestNemoRelayScopeExceptionSafety:
    """Verify nemo_relay_scope cleans up middleware when the body raises."""

    @pytest.mark.asyncio
    async def test_middleware_removed_on_exception(self):
        """nemo_relay_scope() removes middleware even if the body raises."""
        agent = MagicMock()
        em = EventManager()
        agent.event_manager = em

        with pytest.raises(RuntimeError, match="test explosion"):
            async with nemo_relay_scope(agent, "failing-scope"):
                assert len(em._middleware["llm_call"]) == 1
                raise RuntimeError("test explosion")

        # Middleware should be cleaned up despite the exception
        assert len(em._middleware["agent_call"]) == 0
        assert len(em._middleware["llm_call"]) == 0
        assert len(em._middleware["execute_python"]) == 0


# ===================================================================
# Regression: agent_call middleware preserves None return values
# ===================================================================


class TestAgentCallNoneReturn:
    """Verify that agent methods returning None work with middleware installed."""

    @pytest.mark.asyncio
    async def test_none_return_is_preserved(self):
        """An agent method that legitimately returns None must not raise RuntimeError."""
        from nooa.runtime.middleware import _AGENT_RESULT_NOT_SET, AgentCallContext

        ctx = AgentCallContext(
            agent=None,
            method_name="do_nothing",
            args=(),
            kwargs={},
        )
        # result starts as sentinel, not None
        assert ctx.result is _AGENT_RESULT_NOT_SET

        async def nxt(c):
            c.result = None  # method returns None
            return c

        result_ctx = await nemo_relay_agent_call_middleware(ctx, nxt)
        # None should be preserved, not treated as "not set"
        assert result_ctx.result is None

    @pytest.mark.asyncio
    async def test_sentinel_detected_when_nxt_not_called(self):
        """If middleware short-circuits without setting result, sentinel remains."""
        from nooa.runtime.middleware import _AGENT_RESULT_NOT_SET, AgentCallContext

        ctx = AgentCallContext(
            agent=None,
            method_name="skipped",
            args=(),
            kwargs={},
        )
        assert ctx.result is _AGENT_RESULT_NOT_SET

        # A middleware that doesn't call nxt and doesn't set result
        async def bad_middleware(c, nxt):
            return c  # forgot to call nxt or set c.result

        # The sentinel should still be there
        assert ctx.result is _AGENT_RESULT_NOT_SET


# ===================================================================
# Regression: LLM intercepts propagate non-message params
# ===================================================================


class TestLLMRequestInterceptParamPropagation:
    """Verify that LLM request intercepts can modify params beyond messages."""

    @pytest.mark.asyncio
    async def test_temperature_intercept_propagated(self):
        """A request intercept that changes temperature is seen by nxt()."""
        nxt_saw_params: list[dict] = []

        def _intercept(
            name: str, req: nemo_relay.LLMRequest, annotated: nemo_relay.AnnotatedLLMRequest | None
        ) -> nemo_relay.LLMRequestInterceptOutcome:
            new_content = dict(req.content)
            new_content["temperature"] = 0.0
            return nemo_relay.LLMRequestInterceptOutcome(
                nemo_relay.LLMRequest(req.headers, new_content), annotated
            )

        nemo_relay.intercepts.register_llm_request("test-temp", 1, False, _intercept)
        try:
            ctx = _make_llm_ctx()
            ctx.params["temperature"] = 0.7  # original value

            async def nxt(c):
                nxt_saw_params.append(dict(c.params))
                c.response = FakeLLMResponse()
                return c

            await nemo_relay_llm_middleware(ctx, nxt)

            assert len(nxt_saw_params) == 1
            assert nxt_saw_params[0]["temperature"] == 0.0
        finally:
            nemo_relay.intercepts.deregister_llm_request("test-temp")

    @pytest.mark.asyncio
    async def test_max_tokens_intercept_propagated(self):
        """A request intercept that limits max_tokens is seen by nxt()."""
        nxt_saw_params: list[dict] = []

        def _intercept(
            name: str, req: nemo_relay.LLMRequest, annotated: nemo_relay.AnnotatedLLMRequest | None
        ) -> nemo_relay.LLMRequestInterceptOutcome:
            new_content = dict(req.content)
            new_content["max_tokens"] = 100
            return nemo_relay.LLMRequestInterceptOutcome(
                nemo_relay.LLMRequest(req.headers, new_content), annotated
            )

        nemo_relay.intercepts.register_llm_request("test-maxtok", 1, False, _intercept)
        try:
            ctx = _make_llm_ctx()
            ctx.params["max_tokens"] = 4096

            async def nxt(c):
                nxt_saw_params.append(dict(c.params))
                c.response = FakeLLMResponse()
                return c

            await nemo_relay_llm_middleware(ctx, nxt)

            assert nxt_saw_params[0]["max_tokens"] == 100
        finally:
            nemo_relay.intercepts.deregister_llm_request("test-maxtok")


# ===================================================================
# Regression: Tool intercepts propagate non-code params
# ===================================================================


class TestToolRequestInterceptParamPropagation:
    """Verify that tool request intercepts can modify params beyond code."""

    @pytest.mark.asyncio
    async def test_timeout_intercept_propagated(self):
        """A tool request intercept that modifies timeout is seen by nxt()."""
        nxt_saw_params: list[dict] = []

        def _intercept(tool_name: str, args: Any) -> Any:
            if isinstance(args, dict):
                args["timeout"] = 5
            return args

        nemo_relay.intercepts.register_tool_request("test-timeout", 1, False, _intercept)
        try:
            ctx = _make_exec_ctx(code="x = 1")
            ctx.params["timeout"] = 30  # original

            async def nxt(c):
                nxt_saw_params.append(dict(c.params))
                c.result = FakeExecutionResult(returned_value=1)
                return c

            await nemo_relay_tool_middleware(ctx, nxt)

            assert nxt_saw_params[0]["timeout"] == 5
        finally:
            nemo_relay.intercepts.deregister_tool_request("test-timeout")


# ===================================================================
# Regression: overlapping agent calls must not corrupt the scope stack
# ===================================================================


class TestConcurrentAgentCallScopes:
    """NeMo Relay keeps one mutable LIFO scope stack per context, inherited by
    child asyncio tasks *by reference*.  Agent calls that overlap in time (e.g.
    ``asyncio.gather(self.a(), self.b())`` in generated code) used to interleave
    their pushes on that shared stack; whichever finished first could not pop,
    leaving the stack permanently desynchronised and raising out of
    ``nemo_relay_scope``. Middleware gives every
    call its own stack automatically, preserving parent trace relationships.
    """

    @pytest.mark.asyncio
    async def test_cancelled_child_restores_parent_and_closes_scope(self):
        import asyncio

        entered = asyncio.Event()
        events = []
        nemo_relay.subscribers.register("cancel-scope-spy", events.append)
        agent = _make_real_agent()
        try:
            async with nemo_relay_scope(agent, "cancel-parent") as root:
                original_stack = nemo_relay.get_scope_stack()

                async def body(c):
                    entered.set()
                    await asyncio.Event().wait()

                child = asyncio.create_task(
                    nemo_relay_agent_call_middleware(
                        AgentCallContext(agent=agent, method_name="cancelled"), body
                    )
                )
                await entered.wait()
                child.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await child
                assert nemo_relay.get_scope_stack() is original_stack
                assert nemo_relay.scope.get_handle().uuid == root.uuid
            await nemo_relay.subscribers.flush_async()
            child_events = [e for e in events if e.name == f"{type(agent).__name__}.cancelled"]
            assert [e.scope_category for e in child_events] == ["start", "end"]
            assert str(child_events[-1].parent_uuid) == str(root.uuid)
        finally:
            nemo_relay.subscribers.deregister("cancel-scope-spy")

    @pytest.mark.asyncio
    async def test_overlapping_agent_calls_keep_stack_balanced(self):
        """Siblings that finish out of order still pop cleanly."""
        import asyncio

        async def one(method_name: str, delay: float):
            ctx = AgentCallContext(agent=None, method_name=method_name)

            async def body(c):
                await asyncio.sleep(delay)
                c.result = method_name
                return c

            await nemo_relay_agent_call_middleware(ctx, body)

        with nemo_relay.scope.scope("concurrent-root", nemo_relay.ScopeType.Agent) as root:
            import nooa.nemo_relay_middleware as nm

            token = nm._current_relay_scope.set(root)
            try:
                # "first" finishes before "second", so a shared stack would pop
                # out of order and raise.
                await asyncio.gather(one("first", 0.01), one("second", 0.05))
                # The root must still be on top; otherwise the surrounding
                # scope.scope() would raise on exit.
                assert nemo_relay.scope.get_handle().uuid == root.uuid
            finally:
                nm._current_relay_scope.reset(token)

    @pytest.mark.asyncio
    async def test_overlapping_siblings_share_the_same_parent(self):
        """Isolation must not detach siblings into separate roots."""
        import asyncio

        handles: list = []

        async def one(method_name: str, delay: float):
            ctx = AgentCallContext(agent=None, method_name=method_name)

            async def body(c):
                import nooa.nemo_relay_middleware as nm

                handles.append(nm._current_relay_scope.get())
                await asyncio.sleep(delay)
                c.result = method_name
                return c

            await nemo_relay_agent_call_middleware(ctx, body)

        with nemo_relay.scope.scope("parent-root", nemo_relay.ScopeType.Agent) as root:
            import nooa.nemo_relay_middleware as nm

            token = nm._current_relay_scope.set(root)
            try:
                await asyncio.gather(one("left", 0.01), one("right", 0.03))
            finally:
                nm._current_relay_scope.reset(token)

        assert len(handles) == 2
        # Both siblings parent off the shared root, not off each other.
        assert {str(h.parent_uuid) for h in handles} == {str(root.uuid)}
        assert handles[0].uuid != handles[1].uuid

    @pytest.mark.asyncio
    async def test_sequential_nesting_still_unwinds(self):
        """The isolation path must not regress ordinary nested calls."""
        seen: list[str] = []

        async def inner(c):
            seen.append(nemo_relay.scope.get_handle().name)
            c.result = "inner"
            return c

        async def outer(c):
            seen.append(nemo_relay.scope.get_handle().name)
            inner_ctx = AgentCallContext(agent=None, method_name="inner")
            await nemo_relay_agent_call_middleware(inner_ctx, inner)
            # After the nested call returns, the scope must unwind back.
            seen.append(nemo_relay.scope.get_handle().name)
            c.result = "outer"
            return c

        with nemo_relay.scope.scope("seq-root", nemo_relay.ScopeType.Agent):
            ctx = AgentCallContext(agent=None, method_name="outer")
            await nemo_relay_agent_call_middleware(ctx, outer)

        assert seen == ["NoneType.outer", "NoneType.inner", "NoneType.outer"]
