# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The contract suite run against the ``openai-responses`` adapter.

The adapter's SDK clients get an ``httpx.MockTransport`` that replays
Responses API responses hand-written in the shape the API returns
(``openai_responses_test_helpers.py``) and keeps every request body.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from nooa.llm import Capabilities, OutputLimit
from nooa.llm.adapters.openai_responses import OpenAIResponsesAdapter, OpenAIResponsesSettings
from tests.llm.adapters.openai_responses_test_helpers import (
    MODEL,
    RECORDINGS,
    Replay,
)
from tests.llm.contract.suite import HTTP_ERRORS, AdapterContract

KEY_ENV = "NOOA_TEST_OPENAI_RESPONSES_KEY"


class TestOpenAIResponsesContract(AdapterContract):
    supports_reasoning_replay = True  # reasoning items go back with their encrypted content
    # a too-large reply ceiling is a ConfigError here; OutputLimit comes only
    # from a reply cut off at the ceiling (the cut_off case)
    error_classes = tuple(cls for cls in HTTP_ERRORS if cls is not OutputLimit)
    media_output_capabilities = Capabilities(media_output=("image/*",))

    @pytest.fixture(autouse=True)
    def _api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(KEY_ENV, "sk-test")

    def make_adapter(self, case: str, capabilities: Capabilities) -> OpenAIResponsesAdapter:
        self.replay = Replay(RECORDINGS[case])
        settings: dict[str, Any] = {"text_format": "json_schema"}
        if case == "media_output":
            settings["image_generation"] = {"output_format": "png", "size": "1024x1024"}
        return OpenAIResponsesAdapter(
            OpenAIResponsesSettings(model=MODEL, api_key_env=KEY_ENV, **settings),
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
