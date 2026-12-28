# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An agent's model requests name its conversation (``LLMRequest.cache_key``), also after a resume."""

from __future__ import annotations

from nooa import Agent
from nooa.decorators import strategy
from nooa.llm.testing import fake_llm
from nooa.storage import SQLiteStorageManager
from nooa.strategies.predict import PredictStrategy


class _Asker(Agent):
    @strategy(PredictStrategy())
    async def ask(self) -> str:
        """Say hello."""
        ...


async def test_a_resumed_agent_sends_the_cache_key_it_sent_before(tmp_path):
    path = tmp_path / "session.db"
    storage = SQLiteStorageManager(str(path))
    first_llm = fake_llm('"hello"', strict=False)
    try:
        agent = _Asker(llm=first_llm, storage=storage)
        await agent.ask()
        storage.save_snapshot(agent)
    finally:
        storage.close()
    keys = {request.cache_key for request in first_llm.requests}
    assert len(keys) == 1 and None not in keys  # every request of the conversation

    storage = SQLiteStorageManager(str(path))
    second_llm = fake_llm('"hello again"', strict=False)
    try:
        resumed = _Asker(llm=second_llm, storage=storage)
        assert storage.restore_latest_snapshot(resumed) is True
        await resumed.ask()
    finally:
        storage.close()
    assert {request.cache_key for request in second_llm.requests} == keys


def test_each_agent_names_its_own_conversation():
    assert _Asker(llm=fake_llm())._conversation_key != _Asker(llm=fake_llm())._conversation_key
