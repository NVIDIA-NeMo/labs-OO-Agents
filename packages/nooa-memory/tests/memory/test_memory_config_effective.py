# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MemoryConfig resolves through ``nooa.config.effective`` (#698)."""

from typing import Any

import pytest
from nooa_memory import MemoryConfig, MemoryManager
from nooa_memory.config import RetrievalConfig

from nooa import Agent, CodeActStrategy, strategy
from nooa.config import effective, merge_config
from nooa.unifiedllm import FakeLLMClient


def _agent(*, cls=None, inst=None, method=None):
    llm = FakeLLMClient.with_tool_call(
        "execute_python", {"code": "return_result(probe())"}, strict_exhaustion=True
    )
    cls_kwargs: dict[str, Any] = {} if cls is None else {"configs": [cls]}
    method_kwargs: dict[str, Any] = {} if method is None else {"configs": [method]}
    inst_kwargs: dict[str, Any] = {} if inst is None else {"configs": [inst]}

    class Probe(Agent, llm=llm, **cls_kwargs):
        @strategy(CodeActStrategy(), **method_kwargs)
        async def generated(self, probe: object) -> Any:
            """Call probe() and return its result."""
            ...

    return Probe(**inst_kwargs)


def _sizes(config: MemoryConfig) -> tuple[int, int]:
    return config.chunk_size, config.chunk_overlap


async def test_install_config_over_instance_over_class_over_defaults():
    agent = _agent(cls=MemoryConfig(chunk_size=100), inst=MemoryConfig(chunk_overlap=7))
    try:
        assert _sizes(effective(MemoryConfig, agent)) == (100, 7)
        manager = MemoryManager.install(agent, config=MemoryConfig(chunk_size=300))
        assert _sizes(manager.config) == (300, 7)
        assert manager.config.enabled is False  # still inert: nothing enabled it
        assert _sizes(MemoryManager.install(agent).config) == (100, 7)
    finally:
        await agent.aclose()


async def test_install_inside_a_method_reads_that_method_level_for_its_own_agent_only():
    parent = _agent(inst=MemoryConfig(chunk_overlap=7), method=MemoryConfig(chunk_size=333))
    child = _agent(inst=MemoryConfig(chunk_size=444))
    seen: list[tuple[int, int]] = []

    def probe() -> tuple[int, int]:
        seen.append(_sizes(MemoryManager.install(child).config))
        return _sizes(MemoryManager.install(parent).config)

    try:
        assert await parent.generated(probe) == (333, 7)
        assert seen == [(444, MemoryConfig().chunk_overlap)]
    finally:
        await parent.aclose()
        await child.aclose()


def test_merge_config_merges_a_sub_config_field_by_field():
    base = MemoryConfig(retrieval=RetrievalConfig(top_k=9, hops=2))
    merged = merge_config(base, MemoryConfig(retrieval=RetrievalConfig(top_k=3)))
    assert (merged.retrieval.top_k, merged.retrieval.hops) == (3, 2)


def test_merge_with_is_deprecated_and_keeps_its_replacement_rule():
    base = MemoryConfig(retrieval=RetrievalConfig(top_k=9, hops=2))
    with pytest.warns(DeprecationWarning, match="merge_config"):
        merged = base.merge_with(retrieval={"top_k": 3})
    assert (merged.retrieval.top_k, merged.retrieval.hops) == (3, RetrievalConfig().hops)
