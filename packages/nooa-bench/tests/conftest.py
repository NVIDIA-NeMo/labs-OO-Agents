# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures for the nooa-bench tests."""

import pytest


@pytest.fixture(autouse=True)
def _no_auto_tracing(monkeypatch):
    """Keep a developer's trace viewer out of the tests.

    The first agent a process builds turns tracing on for the whole process
    when a trace viewer answers. Its export thread then outlives the test and
    sends spans during later tests, which may forbid network access. Tests that
    check tracing turn it on themselves.
    """
    monkeypatch.setattr("nooa.agent._auto_tracing_attempted", True)
