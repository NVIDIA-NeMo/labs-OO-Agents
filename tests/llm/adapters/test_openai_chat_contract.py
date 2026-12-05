# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The contract suite run against the ``openai-chat`` adapter.

The adapter's SDK clients get an ``httpx.MockTransport`` that replays
Chat Completions responses hand-written in the shape the API returns
(``openai_chat_recordings.py``) and keeps every request body.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from nooa.llm import Capabilities
from nooa.llm.adapters.openai_chat import OpenAIChatAdapter, OpenAIChatSettings
from tests.llm.adapters.openai_chat_recordings import (
    ERROR_STATUS,
    MODEL,
    RECORDINGS,
    Replay,
)
from tests.llm.contract.suite import ALL_KINDS, AdapterContract

KEY_ENV = "NOOA_TEST_OPENAI_CHAT_KEY"


class TestOpenAIChatContract(AdapterContract):
    # OpenAI returns no reasoning to send back, but compatible servers do (here
    # OpenRouter's reasoning_details), and the adapter sends their fields back
    supports_reasoning_replay = True
    # a too-large reply ceiling is a config failure here; output_limit comes only
    # from an answer cut off before it fits the output type (see the unit tests)
    error_kinds = tuple(kind for kind in ALL_KINDS if kind != "output_limit")
    error_status_codes = ERROR_STATUS

    @pytest.fixture(autouse=True)
    def _api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(KEY_ENV, "sk-test")

    def make_adapter(self, case: str, capabilities: Capabilities) -> OpenAIChatAdapter:
        self.replay = Replay(RECORDINGS[case])
        return OpenAIChatAdapter(
            OpenAIChatSettings(model=MODEL, api_key_env=KEY_ENV),
            capabilities,
            http_client=self.replay.async_client(),
            sync_http_client=self.replay.sync_client(),
        )

    def wire_requests(self) -> list[Any]:
        return self.replay.bodies

    def tool_choice_on_wire(self, body: Any) -> str:
        choice = body.get("tool_choice", "auto")
        return choice["function"]["name"] if isinstance(choice, dict) else choice


def test_recordings_are_json() -> None:
    """Every recorded body is plain JSON, as a real server sends it."""
    for case, recordings in RECORDINGS.items():
        for recording in recordings:
            assert json.loads(json.dumps(recording)) == recording, case
