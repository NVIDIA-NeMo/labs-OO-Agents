# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The contract suite run against the ``google-genai`` adapter.

The SDK client gets ``httpx2`` clients on a ``MockTransport`` that replays
``generateContent`` responses hand-written in the shape the API returns
(``google_genai_test_helpers.py``) and keeps every request body.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest

from nooa.llm import Capabilities, MediaSupport, OutputLimit
from nooa.llm.adapters.google_genai import GoogleGenAIAdapter, GoogleGenAISettings
from tests.llm.adapters.google_genai_test_helpers import MODEL, RECORDINGS, Replay
from tests.llm.contract.suite import (
    HTTP_ERRORS,
    LOOKUP,
    AdapterContract,
    LookupArgs,
    case_requests,
    wire_has_schema,
)

KEY_ENV = "NOOA_TEST_GEMINI_KEY"


def _tool_configs(payload: Any) -> list[Any]:
    found = []
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if key == "toolConfig":
                found.append(value)
            found.extend(_tool_configs(value))
    elif isinstance(payload, list):
        for item in payload:
            found.extend(_tool_configs(item))
    return found


class TestGoogleGenAIContract(AdapterContract):
    supports_reasoning_replay = True
    # a too-large reply ceiling is a ConfigError; OutputLimit comes from a cut-off reply
    error_classes = tuple(cls for cls in HTTP_ERRORS if cls is not OutputLimit)
    capabilities = Capabilities(tools=True, media_input={"image/png": MediaSupport(url=True)})

    @pytest.fixture(autouse=True)
    def _api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(KEY_ENV, "test-gemini-key")

    def make_adapter(self, case: str, capabilities: Capabilities) -> GoogleGenAIAdapter:
        self.replay = Replay(RECORDINGS[case])
        return GoogleGenAIAdapter(
            GoogleGenAISettings(
                model=MODEL, api_key_env=KEY_ENV, structured_outputs=True, max_output_tokens=8192
            ),
            capabilities,
            http_client=self.replay.async_client(),
            sync_http_client=self.replay.sync_client(),
        )

    def wire_requests(self) -> list[Any]:
        return self.replay.bodies

    def reasoning_wire_values(self, native: Any) -> list[str]:
        assert isinstance(native, Mapping)
        return [value for value in native.values() if isinstance(value, str) and value]

    # Gemini has no tool_choice: "must_not" is toolConfig.functionCallingConfig.mode NONE.

    async def test_tool_use_must_not_keeps_the_tools_and_forbids_a_call(self, mode: str) -> None:
        adapter = self._adapter("text_reply")
        plain = case_requests("text_reply")[0]
        held = plain.model_copy(update={"tools": (LOOKUP,), "tool_use": "must_not"})
        await self._send(adapter, held, mode)
        [sent] = self.wire_requests()
        assert wire_has_schema(sent, LookupArgs), "the tools were left out of the request"
        assert _tool_configs(sent) == [{"functionCallingConfig": {"mode": "NONE"}}]

    async def test_tool_use_sends_no_tool_choice_otherwise(self, mode: str) -> None:
        await self._run("tool_call", mode)
        assert _tool_configs(self.wire_requests()[0]) == [], "'may' sent a toolConfig"
        adapter = self._adapter("text_reply")
        plain = case_requests("text_reply")[0]
        await self._send(adapter, plain.model_copy(update={"tool_use": "must_not"}), mode)
        assert _tool_configs(self.wire_requests()[0]) == [], "'must_not' without tools sent one"


def test_recordings_are_json() -> None:
    """Every recorded body is plain JSON, as a real server sends it."""
    for case, recordings in RECORDINGS.items():
        for recording in recordings:
            assert json.loads(json.dumps(recording)) == recording, case
