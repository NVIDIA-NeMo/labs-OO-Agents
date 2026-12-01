# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``Channel.put(item, index=n)`` puts a queue item at a position, as ``list.insert`` does."""

import pytest

from nooa.runtime.channels import Channel


async def test_index_puts_the_item_at_that_position():
    channel: Channel[str] = Channel("inbox", mode="queue")
    channel.put("queued-1")
    channel.put("queued-2")
    channel.put("first-ahead", index=0)
    channel.put("second-ahead", index=1)  # behind the earlier one, ahead of the rest

    assert channel.snapshot() == ["first-ahead", "second-ahead", "queued-1", "queued-2"]
    assert await channel.get() == "first-ahead"


async def test_index_past_the_end_appends():
    channel: Channel[str] = Channel("inbox", mode="queue")
    channel.put("a")
    channel.put("b", index=10)
    assert channel.snapshot() == ["a", "b"]


def test_index_needs_a_queue_mode_channel():
    channel: Channel[str] = Channel("events", mode="event")
    with pytest.raises(ValueError, match="queue-mode"):
        channel.put("x", index=0)
