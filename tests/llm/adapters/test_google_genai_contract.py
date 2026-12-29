# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The contract suite run against the ``google-genai`` adapter.

The SDK client gets ``httpx2`` clients on a ``MockTransport`` that replays
``generateContent`` responses hand-written in the shape the API returns
(``google_genai_test_helpers.py``) and keeps every request body.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from typing import Any

import httpx2
import pytest

pytest.importorskip("google.genai", reason="needs the gemini extra")

from nooa.llm import Capabilities, MediaSupport, OutputLimit
from nooa.llm.adapters.google_genai import GoogleGenAIAdapter, GoogleGenAISettings
from tests.llm.adapters.google_genai_test_helpers import MODEL, RECORDINGS, Replay
from tests.llm.contract.llm_suite import (
    HTTP_ERRORS,
    LLMAdapterContract,
)

KEY_ENV = "NOOA_TEST_GEMINI_KEY"


def _standard_base64(payload: Any) -> Any:
    """``payload`` with each ``inlineData.data`` re-encoded from URL-safe to standard base64."""
    if isinstance(payload, Mapping):
        out = {key: _standard_base64(value) for key, value in payload.items()}
        inline = out.get("inlineData")
        if isinstance(inline, dict) and isinstance(inline.get("data"), str):
            raw = base64.urlsafe_b64decode(inline["data"])
            out["inlineData"] = {**inline, "data": base64.b64encode(raw).decode("ascii")}
        return out
    if isinstance(payload, list):
        return [_standard_base64(item) for item in payload]
    return payload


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


class TestGoogleGenAIContract(LLMAdapterContract):
    api_key_env = KEY_ENV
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
        # the SDK sends inline bytes as URL-safe base64; the suite looks for the standard form
        return [_standard_base64(body) for body in self.replay.bodies]

    def reasoning_wire_values(self, native: Any) -> list[str]:
        assert isinstance(native, Mapping)
        return [value for value in native.values() if isinstance(value, str) and value]

    # Gemini has no tool_choice: "must_not" is toolConfig.functionCallingConfig.mode NONE.
    must_not_tool_choice = {"functionCallingConfig": {"mode": "NONE"}}

    def wire_tool_choices(self, body: Any) -> list[Any]:
        return _tool_configs(body)

    def make_raw_adapter(
        self, reply: bytes | Exception, capabilities: Capabilities
    ) -> GoogleGenAIAdapter:
        def handle(request: httpx2.Request) -> httpx2.Response:
            if isinstance(reply, Exception):
                raise reply
            return httpx2.Response(200, content=reply, headers={"content-type": "application/json"})

        transport = httpx2.MockTransport(handle)
        return GoogleGenAIAdapter(
            GoogleGenAISettings(model=MODEL, api_key_env=KEY_ENV, max_output_tokens=8192),
            capabilities,
            http_client=httpx2.AsyncClient(transport=transport),
            sync_http_client=httpx2.Client(transport=transport),
        )


def test_recordings_are_json() -> None:
    """Every recorded body is plain JSON, as a real server sends it."""
    for case, recordings in RECORDINGS.items():
        for recording in recordings:
            assert json.loads(json.dumps(recording)) == recording, case
