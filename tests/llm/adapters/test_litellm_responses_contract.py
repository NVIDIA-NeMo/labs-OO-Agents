# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The contract suite run against the ``litellm-responses`` adapter, on two paths.

LiteLLM runs for real; only the HTTP layer under it is replaced
(``litellm_replay.install_replay``). An ``openai/`` model goes natively to
the Responses API; an ``anthropic/`` model goes through LiteLLM's chat
bridge to the Messages API, so these tests also cover the bridge's
transformation both ways.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from nooa.llm import Capabilities
from nooa.llm.adapters.litellm_responses import (
    LiteLLMResponsesAdapter,
    LiteLLMResponsesSettings,
)
from tests.llm.adapters.litellm_chat_recordings import (
    ANTHROPIC_ERROR_STATUS,
    ANTHROPIC_MODEL,
    ANTHROPIC_RECORDINGS,
)
from tests.llm.adapters.litellm_replay import Replay, install_replay
from tests.llm.adapters.litellm_responses_recordings import (
    OPENAI_ERROR_STATUS,
    OPENAI_MODEL,
    OPENAI_RECORDINGS,
    REASONING_MODEL,
)
from tests.llm.contract.suite import ALL_KINDS, AdapterContract

KEY_ENV = "NOOA_TEST_LITELLM_KEY"


class _LiteLLMResponsesContract(AdapterContract):
    # a too-large reply ceiling is a config failure here; output_limit comes only
    # from an answer cut off before it fits the output type (see the unit tests)
    error_kinds = tuple(kind for kind in ALL_KINDS if kind != "output_limit")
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
        self.replay = Replay(self.recordings[case], self.host)
        install_replay(self.monkeypatch, self.replay)
        adapter = LiteLLMResponsesAdapter(
            LiteLLMResponsesSettings(model=self.model_for(case), api_key_env=KEY_ENV),
            capabilities,
        )
        assert adapter.bridged is self.bridged
        return adapter

    def wire_requests(self) -> list[Any]:
        return self.replay.bodies

    @pytest.mark.parametrize(
        "case",
        [
            "error_rate_limit",
            "error_transient",
            "error_timeout",
            "error_connection",
            "error_transport_timeout",
        ],
    )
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
    error_status_codes = OPENAI_ERROR_STATUS
    bridged = False

    def model_for(self, case: str) -> str:
        # the reasoning case asks for encrypted reasoning: a reasoning model's
        # name, so the request is the one a real reasoning model gets
        return f"openai/{REASONING_MODEL}" if case == "reasoning" else self.model

    def tool_choice_on_wire(self, body: Any) -> str:
        choice = body.get("tool_choice", "auto")
        return choice["name"] if isinstance(choice, dict) else choice


class TestLiteLLMResponsesAnthropicContract(_LiteLLMResponsesContract):
    """Anthropic through LiteLLM's chat bridge: the wire is the Messages API."""

    model = f"anthropic/{ANTHROPIC_MODEL}"
    host = "api.anthropic.com"
    recordings = ANTHROPIC_RECORDINGS
    error_status_codes = ANTHROPIC_ERROR_STATUS
    bridged = True

    def tool_choice_on_wire(self, body: Any) -> str:
        choice = body.get("tool_choice", {"type": "auto"})
        kind = choice["type"]
        return {"any": "required", "tool": choice.get("name")}.get(kind, kind)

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
