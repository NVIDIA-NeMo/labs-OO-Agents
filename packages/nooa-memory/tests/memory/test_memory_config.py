# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration merging obeys the same validation rules as construction."""

import pytest
from nooa_memory.config import EmbeddingConfig, MemoryConfig, SpontaneousConfig
from pydantic import ValidationError


def test_merge_coerces_boolean_without_mutating_original():
    """Overrides use Pydantic coercion without changing the original configuration."""
    original = MemoryConfig(enabled=True, path=":memory:")
    merged = original.merge_with(enabled="false")
    assert merged.enabled is False
    assert merged.path == original.path
    assert original.enabled is True


def test_merge_validates_nested_config_as_top_level_replacement():
    """Nested dictionaries become validated models using top-level replacement semantics."""
    original = MemoryConfig(embedding=EmbeddingConfig(dim=64, batch_size=3))
    merged = original.merge_with(embedding={"backend": "hashing", "dim": 16})
    assert isinstance(merged.embedding, EmbeddingConfig)
    assert merged.embedding.dim == 16
    assert merged.embedding.batch_size == EmbeddingConfig().batch_size
    assert original.embedding.dim == 64
    assert original.embedding.batch_size == 3


@pytest.mark.parametrize(
    "overrides", [{"owner": "invalid_owner"}, {"embedding": {"backend": "unknown"}}]
)
def test_merge_rejects_invalid_configuration(overrides):
    """Invalid owner and embedding settings fail during the merge, not at later use."""
    with pytest.raises(ValidationError):
        MemoryConfig().merge_with(**overrides)


@pytest.mark.parametrize("budget", [0, -1])
def test_working_state_query_budget_must_be_positive(budget):
    with pytest.raises(ValidationError):
        SpontaneousConfig(working_state_query_char_budget=budget)
    with pytest.raises(ValidationError):
        MemoryConfig().merge_with(spontaneous={"working_state_query_char_budget": budget})


def test_working_state_query_budget_round_trips_in_nested_config():
    original = MemoryConfig()
    merged = original.merge_with(spontaneous={"working_state_query_char_budget": 120})
    assert merged.spontaneous.working_state_query_char_budget == 120
    assert original.spontaneous.working_state_query_char_budget == 4000
    assert MemoryConfig.model_validate_json(merged.model_dump_json()) == merged
