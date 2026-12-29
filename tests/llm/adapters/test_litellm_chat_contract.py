# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The contract suite run against the ``litellm-chat`` adapter, on two providers.

LiteLLM runs for real; only the HTTP layer under it is replaced
(``litellm_chat_test_helpers.install_replay``), so these tests cover LiteLLM's
own request and response transformation for an ``openai/`` model (through the
openai SDK) and an ``anthropic/`` model (through LiteLLM's own HTTP client).
"""

from __future__ import annotations

import json
from typing import Any

import pytest

# The LiteLLM SDK is an optional extra (nooa[litellm]); without it these tests do not apply.
pytest.importorskip("litellm")

from nooa.llm import Capabilities, OutputLimit
from nooa.llm.adapters.litellm_chat import LiteLLMChatAdapter, LiteLLMChatSettings
from tests.llm.adapters.litellm_chat_test_helpers import (
    ANTHROPIC_MODEL,
    ANTHROPIC_RECORDINGS,
    OPENAI_MODEL,
    OPENAI_RECORDINGS,
    Replay,
    install_replay,
    replay_check,  # noqa: F401 - autouse fixture
)
from tests.llm.contract.llm_suite import HTTP_ERRORS, SDK_RETRIED_CASES, LLMAdapterContract

KEY_ENV = "NOOA_TEST_LITELLM_KEY"


class _LiteLLMContract(LLMAdapterContract):
    api_key_env = KEY_ENV
    # a too-large reply ceiling is a ConfigError here; OutputLimit comes only
    # from a reply cut off at the ceiling (the cut_off case)
    error_classes = tuple(cls for cls in HTTP_ERRORS if cls is not OutputLimit)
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
        settings: dict[str, Any] = {"response_format": "json_schema"}
        if case == "media_output":
            settings = {"modalities": ("text", "audio"), "audio": {"voice": "alloy"}}
        return self._adapter_on(self.recordings[case], capabilities, settings)

    def make_raw_adapter(
        self, reply: bytes | Exception, capabilities: Capabilities
    ) -> LiteLLMChatAdapter:
        recording = (
            {"raise": reply} if isinstance(reply, Exception) else {"status": 200, "content": reply}
        )
        return self._adapter_on([recording], capabilities, {})

    def _adapter_on(
        self, recordings: list[dict[str, Any]], capabilities: Capabilities, settings: dict[str, Any]
    ) -> LiteLLMChatAdapter:
        self.replay = Replay(recordings, self.host)
        install_replay(self.monkeypatch, self.replay)
        return LiteLLMChatAdapter(
            LiteLLMChatSettings(model=self.model, api_key_env=KEY_ENV, **settings), capabilities
        )

    def wire_requests(self) -> list[Any]:
        return self.replay.bodies


class TestLiteLLMChatOpenAIContract(_LiteLLMContract):
    model = f"openai/{OPENAI_MODEL}"
    host = "api.openai.com"
    recordings = OPENAI_RECORDINGS
    media_output_capabilities = Capabilities(media_output=("audio/*",))


class TestLiteLLMChatAnthropicContract(_LiteLLMContract):
    model = f"anthropic/{ANTHROPIC_MODEL}"
    host = "api.anthropic.com"
    recordings = ANTHROPIC_RECORDINGS
    must_not_tool_choice = {"type": "none"}  # LiteLLM's translation of "none"

    def reasoning_wire_values(self, native: Any) -> list[str]:
        # Anthropic takes the thinking blocks back; LiteLLM's readable copy of
        # the same text (reasoning_content) has no field of its own there
        blocks = native["thinking_blocks"]
        return [block[key] for block in blocks for key in ("thinking", "signature")]

    @pytest.mark.parametrize("case", SDK_RETRIED_CASES)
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
