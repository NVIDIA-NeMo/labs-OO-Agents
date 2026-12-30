# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The contract suite run against the ``openai-chat`` adapter.

The adapter's SDK clients get an ``httpx.MockTransport`` that replays
Chat Completions responses hand-written in the shape the API returns
(``openai_chat_test_helpers.py``) and keeps every request body.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

# The OpenAI SDK is an optional extra (nooa[openai]); without it these tests do not apply.
pytest.importorskip("openai")

from nooa.llm import Capabilities, OutputLimit
from nooa.llm.adapters.openai_chat import OpenAIChatAdapter, OpenAIChatSettings
from tests.llm.adapters.openai_chat_test_helpers import (
    MODEL,
    RECORDINGS,
    Replay,
)
from tests.llm.contract.llm_suite import HTTP_ERRORS, LLMAdapterContract

KEY_ENV = "NOOA_TEST_OPENAI_CHAT_KEY"


class TestOpenAIChatContract(LLMAdapterContract):
    api_key_env = KEY_ENV
    # OpenAI returns no reasoning to send back, but compatible servers do (here
    # OpenRouter's reasoning_details), and the adapter sends their fields back
    supports_reasoning_replay = True
    # a too-large reply ceiling is a ConfigError here; OutputLimit comes only
    # from a reply cut off at the ceiling (the cut_off case)
    error_classes = tuple(cls for cls in HTTP_ERRORS if cls is not OutputLimit)
    media_output_capabilities = Capabilities(media_output=("audio/*",))

    @pytest.fixture(autouse=True)
    def _api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(KEY_ENV, "sk-test")

    def make_adapter(self, case: str, capabilities: Capabilities) -> OpenAIChatAdapter:
        settings: dict[str, Any] = {"response_format": "json_schema"}
        if case == "media_output":
            settings = {"modalities": ("text", "audio"), "audio": {"voice": "alloy"}}
        return self._adapter_on(RECORDINGS[case], capabilities, settings)

    def make_raw_adapter(
        self, reply: bytes | Exception, capabilities: Capabilities
    ) -> OpenAIChatAdapter:
        recording = (
            {"raise": reply} if isinstance(reply, Exception) else {"status": 200, "content": reply}
        )
        return self._adapter_on([recording], capabilities, {})

    def _adapter_on(
        self, recordings: list[dict[str, Any]], capabilities: Capabilities, settings: dict[str, Any]
    ) -> OpenAIChatAdapter:
        self.replay = Replay(recordings)
        return OpenAIChatAdapter(
            OpenAIChatSettings(model=MODEL, api_key_env=KEY_ENV, **settings),
            capabilities,
            http_client=self.replay.async_client(),
            sync_http_client=self.replay.sync_client(),
        )

    def wire_requests(self) -> list[Any]:
        return self.replay.bodies


def test_recordings_are_json() -> None:
    """Every recorded body is plain JSON, as a real server sends it."""
    for case, recordings in RECORDINGS.items():
        for recording in recordings:
            assert json.loads(json.dumps(recording)) == recording, case
