# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The contract suite run against the ``litellm-chat`` adapter, on two providers.

LiteLLM runs for real; only the HTTP layer under it is replaced
(``litellm_chat_recordings.install_replay``), so these tests cover LiteLLM's
own request and response transformation for an ``openai/`` model (through the
openai SDK) and an ``anthropic/`` model (through LiteLLM's own HTTP client).
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from nooa.llm import Capabilities
from nooa.llm.adapters.litellm_chat import LiteLLMChatAdapter, LiteLLMChatSettings
from tests.llm.adapters.litellm_chat_recordings import (
    ANTHROPIC_ERROR_STATUS,
    ANTHROPIC_MODEL,
    ANTHROPIC_RECORDINGS,
    OPENAI_ERROR_STATUS,
    OPENAI_MODEL,
    OPENAI_RECORDINGS,
)
from tests.llm.adapters.litellm_replay import Replay, install_replay
from tests.llm.contract.suite import ALL_KINDS, AdapterContract

KEY_ENV = "NOOA_TEST_LITELLM_KEY"


class _LiteLLMContract(AdapterContract):
    # a too-large reply ceiling is a config failure here; output_limit comes only
    # from an answer cut off before it fits the output type (see the unit tests)
    error_kinds = tuple(kind for kind in ALL_KINDS if kind != "output_limit")
    model: str
    host: str
    recordings: dict[str, list[dict[str, Any]]]

    @pytest.fixture(autouse=True)
    def _transport(self, monkeypatch: pytest.MonkeyPatch) -> Any:
        monkeypatch.setenv(KEY_ENV, "sk-test")
        self.monkeypatch = monkeypatch
        yield
        replay = getattr(self, "replay", None)
        if replay is not None:
            assert replay.stray == [], "a request went to another host"

    def make_adapter(self, case: str, capabilities: Capabilities) -> LiteLLMChatAdapter:
        self.replay = Replay(self.recordings[case], self.host)
        install_replay(self.monkeypatch, self.replay)
        return LiteLLMChatAdapter(
            LiteLLMChatSettings(model=self.model, api_key_env=KEY_ENV), capabilities
        )

    def wire_requests(self) -> list[Any]:
        return self.replay.bodies


class TestLiteLLMChatOpenAIContract(_LiteLLMContract):
    model = f"openai/{OPENAI_MODEL}"
    host = "api.openai.com"
    recordings = OPENAI_RECORDINGS
    error_status_codes = OPENAI_ERROR_STATUS

    def tool_choice_on_wire(self, body: Any) -> str:
        choice = body.get("tool_choice", "auto")
        return choice["function"]["name"] if isinstance(choice, dict) else choice


class TestLiteLLMChatAnthropicContract(_LiteLLMContract):
    model = f"anthropic/{ANTHROPIC_MODEL}"
    host = "api.anthropic.com"
    recordings = ANTHROPIC_RECORDINGS
    error_status_codes = ANTHROPIC_ERROR_STATUS

    def tool_choice_on_wire(self, body: Any) -> str:
        choice = body.get("tool_choice", {"type": "auto"})
        kind = choice["type"]
        return {"any": "required", "tool": choice.get("name")}.get(kind, kind)

    def reasoning_wire_values(self, native: Any) -> list[str]:
        # Anthropic takes the thinking blocks back; LiteLLM's readable copy of
        # the same text (reasoning_content) has no field of its own there
        blocks = native["thinking_blocks"]
        return [block[key] for block in blocks for key in ("thinking", "signature")]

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


@pytest.mark.parametrize("recordings", [OPENAI_RECORDINGS, ANTHROPIC_RECORDINGS])
def test_recordings_are_json(recordings: dict[str, list[dict[str, Any]]]) -> None:
    """Every recorded body is plain JSON, as a real server sends it."""
    for case, answers in recordings.items():
        for answer in answers:
            assert json.loads(json.dumps(answer)) == answer, case
