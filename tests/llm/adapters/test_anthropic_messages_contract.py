# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The contract suite run against the ``anthropic-messages`` adapter.

The adapter's SDK clients get an ``httpx2.MockTransport`` that replays
Messages responses hand-written in the shape the API returns
(``anthropic_messages_test_helpers.py``) and keeps every request body.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest

# The Anthropic SDK is an optional extra (nooa[anthropic]); without it these tests do not apply.
pytest.importorskip("anthropic")

from nooa.llm import Capabilities, OutputLimit
from nooa.llm.adapters.anthropic_messages import (
    AnthropicMessagesAdapter,
    AnthropicMessagesSettings,
)
from tests.llm.adapters.anthropic_messages_test_helpers import (
    MODEL,
    RECORDINGS,
    Replay,
)
from tests.llm.contract.llm_suite import HTTP_ERRORS, LLMAdapterContract

KEY_ENV = "NOOA_TEST_ANTHROPIC_KEY"


class TestAnthropicMessagesContract(LLMAdapterContract):
    api_key_env = KEY_ENV
    supports_reasoning_replay = True
    must_not_tool_choice = {"type": "none"}
    # a too-large reply ceiling is a ConfigError here; OutputLimit comes only
    # from a reply cut off at the ceiling (the cut_off case)
    error_classes = tuple(cls for cls in HTTP_ERRORS if cls is not OutputLimit)

    @pytest.fixture(autouse=True)
    def _api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(KEY_ENV, "sk-ant-test")

    def make_adapter(self, case: str, capabilities: Capabilities) -> AnthropicMessagesAdapter:
        return self._adapter_on(RECORDINGS[case], capabilities)

    def make_raw_adapter(
        self, reply: bytes | Exception, capabilities: Capabilities
    ) -> AnthropicMessagesAdapter:
        recording = (
            {"raise": reply} if isinstance(reply, Exception) else {"status": 200, "content": reply}
        )
        return self._adapter_on([recording], capabilities)

    def _adapter_on(
        self, recordings: list[dict[str, Any]], capabilities: Capabilities
    ) -> AnthropicMessagesAdapter:
        self.replay = Replay(recordings)
        return AnthropicMessagesAdapter(
            AnthropicMessagesSettings(
                model=MODEL, api_key_env=KEY_ENV, structured_outputs=True, max_output_tokens=8192
            ),
            capabilities,
            http_client=self.replay.async_client(),
            sync_http_client=self.replay.sync_client(),
        )

    def wire_requests(self) -> list[Any]:
        return self.replay.bodies

    def reasoning_wire_values(self, native: Any) -> list[str]:
        # the block's type tag is a word that also names request fields
        assert isinstance(native, Mapping)
        return [str(value) for key, value in native.items() if key != "type"]


def test_recordings_are_json() -> None:
    """Every recorded body is plain JSON, as a real server sends it."""
    for case, recordings in RECORDINGS.items():
        for recording in recordings:
            assert json.loads(json.dumps(recording)) == recording, case
