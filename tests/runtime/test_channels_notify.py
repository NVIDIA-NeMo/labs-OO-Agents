# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``notify`` items on queue channels: placement, listing, and leaving the queue."""

import pytest

from nooa.runtime.channels import QueueManager


def _names(qm):
    return [(item.channel, item.name) for item in qm.notify_pending()]


async def test_a_notify_item_goes_behind_notify_items_and_ahead_of_queued_ones():
    qm = QueueManager()
    ch = qm.queue("user_messages")
    ch.put("queued-1")
    ch.put("steer-1", notify="user_message_1")
    ch.put("queued-2")
    ch.put("steer-2", notify="user_message_2")
    assert ch.snapshot() == ["steer-1", "steer-2", "queued-1", "queued-2"]
    assert ch.qsize() == 4
    assert _names(qm) == [("user_messages", "user_message_1"), ("user_messages", "user_message_2")]
    assert await ch.get() == "steer-1"
    assert _names(qm) == [("user_messages", "user_message_2")]


async def test_notify_items_are_listed_in_arrival_order_across_channels():
    qm = QueueManager()
    users, orders = qm.queue("user_messages"), qm.queue("orders")
    orders.put({"id": 1}, notify="order_1")
    users.put("hi", notify="user_message_2")
    orders.put({"id": 3}, notify="order_3")
    assert _names(qm) == [
        ("orders", "order_1"),
        ("user_messages", "user_message_2"),
        ("orders", "order_3"),
    ]


async def test_an_item_leaving_the_queue_is_no_longer_listed():
    qm = QueueManager()
    ch = qm.queue("user_messages")
    a, b, c = "a-steer", "b-steer", "c-steer"
    ch.put(a, notify="user_message_1")
    ch.put(b, notify="user_message_2")
    ch.put(c, notify="user_message_3")
    assert ch.remove(b) is True
    assert _names(qm) == [("user_messages", "user_message_1"), ("user_messages", "user_message_3")]
    assert ch.drain() == [a, c]
    assert qm.notify_pending() == []
    ch.put(a, notify="user_message_4")
    assert ch.flush() == 1
    assert qm.notify_pending() == []


async def test_a_turn_batch_claim_takes_notify_items_too():
    qm = QueueManager()
    ch = qm.queue("user_messages")
    ch.put("queued")
    ch.put("steer", notify="user_message_1")
    assert qm.claim_batch() == {"user_messages": ["steer", "queued"]}
    assert qm.notify_pending() == []


async def test_race_restores_a_notify_item_with_its_mark():
    qm = QueueManager()
    qm.queue("first")
    second = qm.queue("second")
    second.put("steer", notify="second_1")
    assert await qm.race() == [("second", "steer")]
    assert qm.notify_pending() == []


def test_notify_needs_a_queue_channel_and_a_variable_name():
    class Events:
        def add(self, event):
            pass

    qm = QueueManager(event_manager=Events())
    with pytest.raises(ValueError, match="variable name"):
        qm.queue("user_messages").put("x", notify="not a name")
    with pytest.raises(ValueError, match="queue-mode"):
        qm.event("ci").put("x", notify="ci_1")
