# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the adapter tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from tests.llm.adapters.litellm_chat_test_helpers import INSTALLED


@pytest.fixture(autouse=True)
def _replay_check() -> Iterator[None]:
    """Fail a test whose adapter made a request no recording was left for, or to another host."""
    INSTALLED.clear()
    yield
    replays = list(INSTALLED)
    INSTALLED.clear()
    for replay in replays:
        assert replay.extra == [], f"requests after the last recording: {replay.extra}"
        assert replay.stray == [], f"requests to another host: {replay.stray}"
