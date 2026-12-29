# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Old flat LLMResponse archives load with portable content only; live code cannot pass native state."""

import json

import pytest
from pydantic import ValidationError

from nooa.llm_types import LLMResponse
from nooa.storage.sqlite import SQLiteStorageManager


def test_legacy_flat_archive_migrates_portable_only(tmp_path):
    archive = {
        "event_type": "LLMResponse",
        "content": "answer",
        "reasoning": "why",
        "llm_state": {"version": 2, "scope": "chat:openai:test", "payload": {"secret": "opaque"}},
    }
    storage = SQLiteStorageManager(tmp_path / "old.db")
    try:
        loaded = storage.event_backend._deserialize(json.dumps(archive))
    finally:
        storage.close()
    assert loaded.content == "answer"
    assert loaded.reasoning == "why"
    assert loaded.replay_scope is None
    assert all(part.native is None for part in loaded.parts)


def test_live_flat_constructor_rejects_removed_native_state():
    with pytest.raises(ValidationError, match="llm_state is removed"):
        LLMResponse(content="text", llm_state={"opaque": "must not disappear"})
