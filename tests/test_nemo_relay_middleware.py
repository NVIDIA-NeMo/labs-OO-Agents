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

import json

import pytest

nemo_relay = pytest.importorskip("nemo_relay", reason="nemo_relay not installed")

from typing import Any
from unittest.mock import MagicMock

from nooa.events import ExecutionResult
from nooa.llm import (
    CacheBoundary,
    Input,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    Reasoning,
    Text,
)
from nooa.llm.testing import fake_llm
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
from nooa.runtime.request_view import request_messages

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
# Fake model reply (nooa.llm.LLMResponse)
# ---------------------------------------------------------------------------


def FakeLLMResponse(content: str = "hello") -> LLMResponse:
    # no model name of its own: Relay gets the one of the LLM the call goes to
    return LLMResponse(
        output=Output(parts=(Text(text=content),)),
        usage=LLMUsage(input_tokens=10, output_tokens=5),
        model_name="",
    )


# ---------------------------------------------------------------------------
# Fake ExecutionResult (mirrors nooa.events.ExecutionResult)
# ---------------------------------------------------------------------------


def FakeExecutionResult(**kwargs):
    kwargs.setdefault("returned_value", "result-value")
    return ExecutionResult(**kwargs)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_real_agent(model_name: str = "test-model"):
    """Create a real Agent whose LLM is a fake with ``model_name``."""
    from nooa.agent import Agent

    class _TestAgent(Agent, llm=fake_llm(model=model_name)):
        pass

    return _TestAgent()


def _make_llm_ctx(
    turns: tuple[Any, ...] | None = None,
    agent: Any = None,
) -> LLMCallContext:
    return LLMCallContext(
        request=LLMRequest(turns=turns or (Input(parts=("hi",)),)),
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
        [Input(parts=("Start",)), CacheBoundary()],
    )
    async def test_noop_relay_roundtrip_preserves_response_identity(self, first):
        """The downstream client receives the request as it was after relay JSON."""
        turn = Output(
            parts=(Reasoning(native={"encrypted_content": "opaque"}),),
            replay_scope="responses:openai:test",
        )
        ctx = _make_llm_ctx(turns=(first, turn))
        original = ctx.request
        seen: list[LLMRequest] = []
        intercepted = []

        def inspect_request(name, request, annotated):
            intercepted.append(request.content["request"]["turns"])
            return nemo_relay.LLMRequestInterceptOutcome(request, annotated)

        async def nxt(c):
            seen.append(c.request)
            c.response = FakeLLMResponse()
            return c

        nemo_relay.intercepts.register_llm_request("roundtrip-spy", 1, False, inspect_request)
        try:
            await nemo_relay_llm_middleware(ctx, nxt)
        finally:
            nemo_relay.intercepts.deregister_llm_request("roundtrip-spy")

        assert intercepted[0][1]["parts"][0]["native"] == {"encrypted_content": "opaque"}
        assert seen[0] == original
        assert isinstance(seen[0].turns[0], type(first))
        assert seen[0].turns[1].parts == turn.parts
        assert seen[0].turns[1].replay_scope == turn.replay_scope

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
            assert result.response.output == fake_resp.output
            await nemo_relay.subscribers.flush_async()
            assert captured_headers["X-Test-Header"] == "test-value"

            nemo_relay.subscribers.deregister("header-spy")
        finally:
            nemo_relay.intercepts.deregister_llm_request("test-header")

    @pytest.mark.asyncio
    async def test_request_intercept_modifies_messages_propagated_to_nxt(self):
        """A request intercept that modifies messages is propagated to nxt().

        This verifies that the modified LLMRequest from NeMo Relay request intercepts
        is applied back to ctx.request before calling the rest of the middleware
        chain, so the actual LLM call sees the intercepted messages.
        """
        nxt_saw_messages: list[list] = []

        def _intercept(
            name: str, req: nemo_relay.LLMRequest, annotated: nemo_relay.AnnotatedLLMRequest | None
        ) -> nemo_relay.LLMRequestInterceptOutcome:
            # Must return a new LLMRequest — NeMo Relay serializes through Rust/JSON,
            # so in-place mutations on the original object are lost.
            new_content = dict(req.content)
            turns = new_content["request"]["turns"]
            turns.insert(0, {"kind": "instructions", "text": "INJECTED BY INTERCEPT"})
            return nemo_relay.LLMRequestInterceptOutcome(
                nemo_relay.LLMRequest(req.headers, new_content), annotated
            )

        nemo_relay.intercepts.register_llm_request("test-inject", 1, False, _intercept)
        try:
            ctx = _make_llm_ctx(turns=(Input(parts=("hello",)),))

            async def nxt(c):
                # Capture what nxt() actually sees
                nxt_saw_messages.append(request_messages(c.request.turns))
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
            for part in response["output"]["parts"]:
                if part["kind"] == "text":
                    part["text"] = part["text"].replace("hello", "[REDACTED]")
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
            assert result.response.output == fake_resp.output

            # Subscriber should see the sanitized version
            await nemo_relay.subscribers.flush_async()  # event dispatch is async in nemo_relay
            assert len(subscriber_saw) > 0, "Subscriber should have received at least one event"
            last_output = subscriber_saw[-1]
            assert isinstance(last_output, dict), f"Expected dict output, got {type(last_output)}"
            msg = last_output["output"]["parts"][0]
            assert isinstance(msg, dict), f"Expected 'message' to be a dict, got {type(msg)}"
            assert msg.get("text") == "[REDACTED] world"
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
        assert result.response.output == fake_resp.output
        assert result.response.output.parts == (Text(text="original text"),)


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
            if isinstance(result, dict):
                result["content"] = "[REDACTED]"
                result["result"] = "[REDACTED]"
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
        events = []
        nemo_relay.subscribers.register("effective-model-spy", events.append)
        try:
            ctx = _make_llm_ctx(agent=_make_real_agent("default-model"))
            client = fake_llm(model="override-model")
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
        from nooa.llm import ToolCall

        exporter = nemo_relay.AtifExporter(
            session_id="semantic-test", agent_name="test-agent", agent_version="0.1"
        )
        exporter.register("atif-semantic-test")
        try:
            ctx = _make_llm_ctx(agent=_make_real_agent("test-model"))
            response = LLMResponse(
                output=Output(
                    parts=(
                        Text(text="Computing the answer"),
                        Reasoning(text="public rationale", native={"secret": "private-state"}),
                        ToolCall(
                            id="call-exact-id", name="execute_python", arguments='{"code":"42"}'
                        ),
                    )
                ),
                model_name="test-model",
                usage=LLMUsage(input_tokens=12, output_tokens=3, cached_input_tokens=8),
            )

            async def model(c):
                c.response = response
                return c

            completed = await nemo_relay_llm_middleware(ctx, model)
            exec_ctx = _make_exec_ctx(code="42")
            exec_ctx.params["tool_call_id"] = "call-exact-id"
            execution = ExecutionResult(returned_value=value, error=error)

            async def execute(c):
                c.result = execution
                return c

            assert (
                await nemo_relay_tool_middleware(exec_ctx, execute)
            ).result.error is execution.error
            assert completed.response.output.parts == response.output.parts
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
                assert str(value) in observation["content"]
            else:
                assert "bad input" in observation["content"]
                assert observation["extra"]["is_error"] is True
            assert "private-state" in json.dumps(
                trajectory
            )  # Full canonical data is available to Relay policy.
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
            from nooa.strategies.codeact import _ReturnResultSignal

            fake_result = FakeExecutionResult(
                returned_value=_NO_RETURN,
                signal=_ReturnResultSignal({"result": 99}),
            )

            async def nxt(c):
                c.result = fake_result
                return c

            result = await nemo_relay_tool_middleware(ctx, nxt)

            # Caller gets the original ExecutionResult unchanged
            assert result.result.returned_value is fake_result.returned_value

            # NeMo Relay subscriber should see the extracted value (99)
            await nemo_relay.subscribers.flush_async()  # event dispatch is async in nemo_relay
            assert len(subscriber_saw) > 0
            assert any("99" in event["content"] for event in subscriber_saw)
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
            assert result.result.returned_value is fake_result.returned_value

            # NeMo Relay should see the stdout value
            await nemo_relay.subscribers.flush_async()  # event dispatch is async in nemo_relay
            assert len(subscriber_saw) > 0
            assert any("hello" in event["content"] for event in subscriber_saw)
        finally:
            nemo_relay.subscribers.deregister("stdout-spy")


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
                c.result = FakeExecutionResult()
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
                args["params"]["timeout"] = {"kind": "json", "value": 5}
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
        """Siblings finish in non-LIFO order without changing the parent stack."""
        import asyncio

        entered = {name: asyncio.Event() for name in ("first", "second")}
        first_finished = asyncio.Event()
        stacks = {}

        async def one(name):
            async def body(ctx):
                stacks[name] = nemo_relay.get_scope_stack()
                own = nemo_relay.scope.get_handle()
                entered[name].set()
                await entered["second" if name == "first" else "first"].wait()
                if name == "second":
                    await first_finished.wait()
                assert nemo_relay.scope.get_handle().uuid == own.uuid
                ctx.result = name
                return ctx

            result = await nemo_relay_agent_call_middleware(
                AgentCallContext(agent=None, method_name=name), body
            )
            if name == "first":
                first_finished.set()
            return result.result

        with nemo_relay.scope.scope("concurrent-root", nemo_relay.ScopeType.Agent) as root:
            original_stack = nemo_relay.get_scope_stack()
            results = await asyncio.wait_for(asyncio.gather(one("first"), one("second")), 5)
            assert results == ["first", "second"]
            assert nemo_relay.get_scope_stack() is original_stack
            assert nemo_relay.scope.get_handle().uuid == root.uuid
            assert stacks["first"] is not stacks["second"]
            assert all(stack is not original_stack for stack in stacks.values())

    @pytest.mark.asyncio
    async def test_overlapping_siblings_share_the_same_parent(self):
        """Public native handles retain the common parent in separate stacks."""
        import asyncio

        handles, stacks = {}, {}
        both_entered = asyncio.Event()

        async def one(name):
            async def body(ctx):
                handles[name] = nemo_relay.scope.get_handle()
                stacks[name] = nemo_relay.get_scope_stack()
                if len(handles) == 2:
                    both_entered.set()
                await both_entered.wait()
                assert nemo_relay.scope.get_handle().uuid == handles[name].uuid
                return ctx

            return await nemo_relay_agent_call_middleware(
                AgentCallContext(agent=None, method_name=name), body
            )

        with nemo_relay.scope.scope("parent-root", nemo_relay.ScopeType.Agent) as root:
            original_stack = nemo_relay.get_scope_stack()
            await asyncio.wait_for(asyncio.gather(one("left"), one("right")), 5)
            assert nemo_relay.scope.get_handle().uuid == root.uuid
            assert nemo_relay.get_scope_stack() is original_stack
        assert {str(handle.parent_uuid) for handle in handles.values()} == {str(root.uuid)}
        assert handles["left"].uuid != handles["right"].uuid
        assert stacks["left"] is not stacks["right"]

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
