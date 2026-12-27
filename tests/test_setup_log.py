# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The set-up report: events through the ``nooa.setup`` logger, collected per run."""

import asyncio
import logging
from contextvars import copy_context

import pytest

from nooa.config import TruncationConfig
from nooa.config.effective import _current_truncation_config_var
from nooa.setup_log import SETUP_LOGGER_NAME, collect_setup, setup_event
from nooa.snapshot import cut, render_output


def test_events_inside_the_block_are_collected_in_order_with_the_same_fields():
    with collect_setup() as events:
        setup_event("skill", "pdf-forms", "loaded", detail="self.pdf_forms")
        setup_event("skill", "charts", "skipped", detail="name taken", level=logging.WARNING)
        setup_event("tool", "task_tools", "bound")
    assert events == [
        {
            "step": "skill",
            "item": "pdf-forms",
            "outcome": "loaded",
            "level": "info",
            "detail": "self.pdf_forms",
        },
        {
            "step": "skill",
            "item": "charts",
            "outcome": "skipped",
            "level": "warning",
            "detail": "name taken",
        },
        {"step": "tool", "item": "task_tools", "outcome": "bound", "level": "info"},
    ]


def test_an_event_outside_a_block_is_only_a_log_line(caplog):
    with caplog.at_level(logging.INFO, logger=SETUP_LOGGER_NAME):
        setup_event("skill", "charts", "skipped", detail="name taken", level=logging.WARNING)
    assert [(record.levelname, record.getMessage()) for record in caplog.records] == [
        ("WARNING", "skill charts: skipped (name taken)")
    ]
    with collect_setup() as events:
        pass
    assert events == []  # nothing is carried over from before the block


def test_the_normal_case_is_collected_whatever_the_loggers_level():
    logger = logging.getLogger(SETUP_LOGGER_NAME)
    before = logger.level
    logger.setLevel(logging.ERROR)
    try:
        with collect_setup() as events:
            setup_event("skill", "pdf-forms", "loaded")
        assert [event["outcome"] for event in events] == ["loaded"]
        assert logger.level == logging.ERROR  # put back
    finally:
        logger.setLevel(before)


def test_a_nested_block_collects_for_itself():
    with collect_setup() as outer:
        setup_event("agent", "outer", "built")
        with collect_setup() as inner:
            setup_event("agent", "inner", "built")
        setup_event("agent", "outer", "bound")
    assert [event["item"] for event in inner] == ["inner"]
    assert [(event["item"], event["outcome"]) for event in outer] == [
        ("outer", "built"),
        ("outer", "bound"),
    ]


async def test_two_set_ups_at_once_keep_their_events_apart():
    """A host may set up several agents in one process. Each collector belongs to its own task."""

    async def one(name: str) -> list[dict[str, str]]:
        with collect_setup() as events:
            for step in range(3):
                setup_event("skill", f"{name}-{step}", "loaded")
                await asyncio.sleep(0)
        return events

    first, second = await asyncio.gather(one("a"), one("b"))
    assert [event["item"] for event in first] == ["a-0", "a-1", "a-2"]
    assert [event["item"] for event in second] == ["b-0", "b-1", "b-2"]


def test_a_report_names_things_and_does_not_carry_their_content():
    with collect_setup() as events:
        setup_event("skill", "big", "skipped", detail="line one\nline two " + "x" * 2000)
        for number in range(600):
            setup_event("skill", f"s{number}", "loaded")
    assert events[0]["detail"] == render_output(
        cut("line one line two " + "x" * 2000, head=300, tail=0)
    ).replace("\n", " ")
    # A set-up that loops does not grow the report without end; the report says it was cut.
    assert len(events) == 501 and events[-1]["outcome"] == "cut"


@pytest.mark.parametrize("first_out", [0, 1])
def test_overlapping_contexts_and_late_children(first_out):
    logger = logging.getLogger(SETUP_LOGGER_NAME)
    before = logger.level
    logger.setLevel(logging.ERROR)
    try:
        contexts = [copy_context(), copy_context()]
        blocks = [collect_setup(), collect_setup()]
        events = [ctx.run(block.__enter__) for ctx, block in zip(contexts, blocks, strict=True)]
        late = contexts[first_out].copy()
        other = 1 - first_out
        contexts[first_out].run(blocks[first_out].__exit__, None, None, None)
        late.run(setup_event, "tool", "late", "requested")
        contexts[other].run(setup_event, "tool", "live", "requested")
        contexts[other].run(blocks[other].__exit__, None, None, None)
        assert events[first_out] == []
        assert [e["item"] for e in events[other]] == ["live"]
        assert logger.level == logging.ERROR
    finally:
        logger.setLevel(before)


def test_limits_are_read_at_emission_and_cut_only_once():
    with collect_setup() as events:
        token = _current_truncation_config_var.set(
            TruncationConfig(setup_report_events=1, setup_field_chars=2)
        )
        try:
            setup_event("s", "abc", "ok")
            setup_event("s", "abc", "ok")
        finally:
            _current_truncation_config_var.reset(token)
        setup_event("s", "abc", "ok")
    assert events[0]["item"] == render_output(cut("abc", head=2, tail=0)).replace("\n", " ")
    assert [e["outcome"] for e in events] == ["ok", "cut"]
