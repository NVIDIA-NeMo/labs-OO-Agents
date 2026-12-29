# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The contract suite run against the ``litellm-responses`` adapter, on two paths.

LiteLLM runs for real; only the HTTP layer under it is replaced
(``install_replay`` of the test helpers). An ``openai/`` model goes natively to
the Responses API; an ``anthropic/`` model goes through LiteLLM's chat
bridge to the Messages API, so these tests also cover the bridge's
transformation both ways.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

# The LiteLLM SDK is an optional extra (nooa[litellm]); without it these tests do not apply.
pytest.importorskip("litellm")

from nooa.llm import Capabilities, OutputLimit
from nooa.llm.adapters.litellm_responses import (
    LiteLLMResponsesAdapter,
    LiteLLMResponsesSettings,
)
from tests.llm.adapters.litellm_responses_test_helpers import (
    ANTHROPIC_MODEL,
    ANTHROPIC_RECORDINGS,
    OPENAI_MODEL,
    OPENAI_RECORDINGS,
    REASONING_MODEL,
    Replay,
    install_replay,
    replay_check,  # noqa: F401 - autouse fixture
)
from tests.llm.contract.llm_suite import HTTP_ERRORS, SDK_RETRIED_CASES, LLMAdapterContract

KEY_ENV = "NOOA_TEST_LITELLM_KEY"


class _LiteLLMResponsesContract(LLMAdapterContract):
    api_key_env = KEY_ENV
    # a too-large reply ceiling is a ConfigError here; OutputLimit comes only
    # from a reply cut off at the ceiling (the cut_off case)
    error_classes = tuple(cls for cls in HTTP_ERRORS if cls is not OutputLimit)
    model: str
    host: str
    recordings: dict[str, list[dict[str, Any]]]
    bridged: bool

    @pytest.fixture(autouse=True)
    def _transport(self, monkeypatch: pytest.MonkeyPatch) -> Any:
        monkeypatch.setenv(KEY_ENV, "sk-test")
        self.monkeypatch = monkeypatch
        yield
        replay = getattr(self, "replay", None)
        if replay is not None:
            assert replay.stray == [], "a request went to another host"

    def model_for(self, case: str) -> str:
        return self.model

    def make_adapter(self, case: str, capabilities: Capabilities) -> LiteLLMResponsesAdapter:
        settings: dict[str, Any] = {"text_format": "json_schema"}
        if case == "cut_off":
            # through the bridge a cut-off reply has no reason: the adapter
            # reads it as cut off when it used all of a set ceiling
            settings["max_output_tokens"] = 8
        return self._adapter_on(self.recordings[case], capabilities, self.model_for(case), settings)

    def make_raw_adapter(
        self, reply: bytes | Exception, capabilities: Capabilities
    ) -> LiteLLMResponsesAdapter:
        recording = (
            {"raise": reply} if isinstance(reply, Exception) else {"status": 200, "content": reply}
        )
        return self._adapter_on([recording], capabilities, self.model, {})

    def _adapter_on(
        self,
        recordings: list[dict[str, Any]],
        capabilities: Capabilities,
        model: str,
        settings: dict[str, Any],
    ) -> LiteLLMResponsesAdapter:
        self.replay = Replay(recordings, self.host)
        install_replay(self.monkeypatch, self.replay)
        adapter = LiteLLMResponsesAdapter(
            LiteLLMResponsesSettings(model=model, api_key_env=KEY_ENV, **settings),
            capabilities,
        )
        assert adapter._bridged is self.bridged
        return adapter

    def wire_requests(self) -> list[Any]:
        return self.replay.bodies

    @pytest.mark.parametrize("case", SDK_RETRIED_CASES)
    async def test_sdk_retries_off(self, case: str, mode: str) -> None:
        if not (case == "error_connection" and mode == "async"):
            await super().test_sdk_retries_off(case, mode)
            return
        # LiteLLM's own async HTTP client reconnects once after a refused or
        # dropped connection, whatever num_retries says; no more than that
        await self._fail(case, mode)
        assert len(self.wire_requests()) == 2


class TestLiteLLMResponsesOpenAIContract(_LiteLLMResponsesContract):
    model = f"openai/{OPENAI_MODEL}"
    host = "api.openai.com"
    recordings = OPENAI_RECORDINGS
    bridged = False

    def model_for(self, case: str) -> str:
        # the reasoning case asks for encrypted reasoning: a reasoning model's
        # name, so the request is the one a real reasoning model gets
        return f"openai/{REASONING_MODEL}" if case == "reasoning" else self.model


class TestLiteLLMResponsesAnthropicContract(_LiteLLMResponsesContract):
    """Anthropic through LiteLLM's chat bridge: the wire is the Messages API."""

    model = f"anthropic/{ANTHROPIC_MODEL}"
    host = "api.anthropic.com"
    recordings = ANTHROPIC_RECORDINGS
    bridged = True
    must_not_tool_choice = {"type": "none"}  # LiteLLM's translation of "none"
    # the bridge turns a refusal into an incomplete reply without a reason,
    # which can't be told apart from other stops (BadRequest, see the unit tests)
    supports_refusal = False

    def reasoning_wire_values(self, native: Any) -> list[str]:
        # LiteLLM writes Anthropic's signed thinking blocks into the reasoning
        # item's encrypted_content (as JSON) and turns them back into blocks;
        # the readable copy in its content has no field of its own there
        blocks = json.loads(native["encrypted_content"])
        return [block[key] for block in blocks for key in ("thinking", "signature")]


def test_recordings_are_json() -> None:
    """Every recorded body is plain JSON, as a real server sends it."""
    for case, answers in OPENAI_RECORDINGS.items():
        for answer in answers:
            assert json.loads(json.dumps(answer)) == answer, case
