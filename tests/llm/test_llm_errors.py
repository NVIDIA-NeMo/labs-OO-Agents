# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LLMFailure: the one error a model call raises."""

import pickle
from typing import get_args

import pytest

from nooa.llm import FailureKind, LLMFailure

KINDS = [
    "rate_limit",
    "transient",
    "timeout",
    "context_window",
    "media_limit",
    "media_rejected",
    "output_limit",
    "bad_request",
    "auth",
    "config",
]


def test_kinds_are_the_design_list():
    assert list(get_args(FailureKind)) == KINDS


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_is_accepted(kind):
    failure = LLMFailure(kind, "boom")
    assert failure.kind == kind
    assert str(failure) == "boom"
    assert failure.retry_after is None and failure.status_code is None


def test_optional_fields():
    failure = LLMFailure("rate_limit", "slow down", retry_after=2.5, status_code=429)
    assert (failure.retry_after, failure.status_code) == (2.5, 429)
    assert "429" in repr(failure) and "2.5" in repr(failure)


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError, match="unknown LLMFailure kind"):
        LLMFailure("network", "x")


def test_negative_retry_after_is_rejected():
    with pytest.raises(ValueError):
        LLMFailure("rate_limit", "x", retry_after=-1)


def test_pickle_keeps_fields():
    failure = LLMFailure("timeout", "took too long", retry_after=1.0, status_code=504)
    restored = pickle.loads(pickle.dumps(failure))
    assert isinstance(restored, LLMFailure)
    assert (restored.kind, restored.message, restored.retry_after, restored.status_code) == (
        "timeout",
        "took too long",
        1.0,
        504,
    )


def test_can_chain_the_original_error():
    try:
        try:
            raise ConnectionError("reset")
        except ConnectionError as exc:
            raise LLMFailure("transient", "connection reset") from exc
    except LLMFailure as failure:
        assert isinstance(failure.__cause__, ConnectionError)
