# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A failed tool call records the cause of its error, not only the wrapper."""

from __future__ import annotations

from nooa.context_blocks import ToolCallEvent
from nooa.strategies.codeact import TOOL_FAILURE_TEXT_LIMIT, CodeActStrategy, exception_chain


class _Manager:
    def __init__(self, event):
        self.events = {"e1": event}
        self.added = []

    def get(self, event_id):
        return self.events.get(event_id)

    def update(self, event_id, **changes):
        self.events[event_id] = self.events[event_id].model_copy(update=changes)

    def add(self, event):
        self.added.append(event)


class _Runtime:
    def __init__(self, manager):
        self.event_manager = manager


def _wrapped_error() -> Exception:
    try:
        try:
            raise KeyError("missing field")
        except KeyError as inner:
            raise ValueError("postcondition failed") from inner
    except ValueError as outer:
        return outer


def test_exception_chain_shows_the_cause_and_is_capped():
    assert exception_chain(_wrapped_error()) == (
        "ValueError: postcondition failed <- KeyError: 'missing field'"
    )
    long = exception_chain(RuntimeError("x" * 5000), limit=100)
    assert len(long) == 100 and long.endswith("…")


def test_a_recorded_tool_call_failure_names_its_cause():
    event = ToolCallEvent(tool_call_id="c0", name="python", arguments={}, result=None)
    manager = _Manager(event)
    CodeActStrategy._record_tool_call_failure(_Runtime(manager), "e1", _wrapped_error())
    content = manager.events["e1"].result.content
    assert "postcondition failed" in content
    assert "KeyError: 'missing field'" in content
    assert len(content) <= len("Tool call failed: ") + TOOL_FAILURE_TEXT_LIMIT
