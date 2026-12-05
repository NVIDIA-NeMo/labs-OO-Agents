# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The contract suite run against the ``anthropic-messages`` adapter.

The adapter's SDK clients get an ``httpx2.MockTransport`` that replays
Messages responses hand-written in the shape the API returns
(``anthropic_messages_recordings.py``) and keeps every request body.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest

from nooa.llm import Capabilities
from nooa.llm.adapters.anthropic_messages import (
    AnthropicMessagesAdapter,
    AnthropicMessagesSettings,
)
from tests.llm.adapters.anthropic_messages_recordings import (
    ERROR_STATUS,
    MODEL,
    RECORDINGS,
    Replay,
)
from tests.llm.contract.suite import ALL_KINDS, AdapterContract

KEY_ENV = "NOOA_TEST_ANTHROPIC_KEY"


class TestAnthropicMessagesContract(AdapterContract):
    supports_reasoning_replay = True
    # a too-large reply ceiling is a config failure here; output_limit comes only
    # from an answer cut off before it fits the output type (see the unit tests)
    error_kinds = tuple(kind for kind in ALL_KINDS if kind != "output_limit")
    error_status_codes = ERROR_STATUS

    @pytest.fixture(autouse=True)
    def _api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(KEY_ENV, "sk-ant-test")

    def make_adapter(self, case: str, capabilities: Capabilities) -> AnthropicMessagesAdapter:
        self.replay = Replay(RECORDINGS[case])
        return AnthropicMessagesAdapter(
            AnthropicMessagesSettings(model=MODEL, api_key_env=KEY_ENV),
            capabilities,
            http_client=self.replay.async_client(),
            sync_http_client=self.replay.sync_client(),
        )

    def wire_requests(self) -> list[Any]:
        return self.replay.bodies

    def tool_choice_on_wire(self, body: Any) -> str:
        choice = body.get("tool_choice", {"type": "auto"})
        return {"auto": "auto", "any": "required", "none": "none"}.get(
            choice["type"], choice.get("name", "")
        )

    def reasoning_wire_values(self, native: Any) -> list[str]:
        # the block's type tag is a word that also names request fields
        assert isinstance(native, Mapping)
        return [str(value) for key, value in native.items() if key != "type"]


def test_recordings_are_json() -> None:
    """Every recorded body is plain JSON, as a real server sends it."""
    for case, recordings in RECORDINGS.items():
        for recording in recordings:
            assert json.loads(json.dumps(recording)) == recording, case
