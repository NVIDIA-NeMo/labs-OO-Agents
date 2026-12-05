# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LLMFailure and its subclasses: the errors a model call raises."""

import pickle

import pytest

from nooa.llm import (
    LLMAuthError,
    LLMBadRequest,
    LLMConfigError,
    LLMContextExceeded,
    LLMFailure,
    LLMMediaLimit,
    LLMMediaRejected,
    LLMOutputLimit,
    LLMRateLimited,
    LLMTimeout,
    LLMTransient,
)

CLASSES = (
    LLMRateLimited,
    LLMTransient,
    LLMTimeout,
    LLMContextExceeded,
    LLMMediaLimit,
    LLMMediaRejected,
    LLMOutputLimit,
    LLMBadRequest,
    LLMAuthError,
    LLMConfigError,
)


def test_the_subclasses_are_the_design_list():
    assert set(CLASSES) == set(LLMFailure.__subclasses__())


@pytest.mark.parametrize("cls", CLASSES)
def test_every_subclass_is_an_llm_failure(cls):
    failure = cls("boom")
    assert isinstance(failure, LLMFailure) and isinstance(failure, Exception)
    assert type(failure) is cls
    assert str(failure) == "boom" and failure.message == "boom"
    assert failure.retry_after is None and failure.status_code is None


def test_the_class_is_the_only_category():
    assert not hasattr(LLMBadRequest("x"), "kind")


def test_a_subclass_of_a_subclass_can_be_raised():
    class ProxyRateLimited(LLMRateLimited):
        pass

    failure = ProxyRateLimited("x")
    assert isinstance(failure, LLMRateLimited)


def test_the_base_class_is_not_raised_directly():
    with pytest.raises(TypeError, match="subclass"):
        LLMFailure("x")


def test_optional_fields():
    failure = LLMRateLimited("slow down", retry_after=2.5, status_code=429)
    assert (failure.retry_after, failure.status_code) == (2.5, 429)
    assert repr(failure) == "LLMRateLimited('slow down', status_code=429, retry_after=2.5)"


def test_negative_retry_after_is_rejected():
    with pytest.raises(ValueError):
        LLMRateLimited("x", retry_after=-1)


def test_pickle_keeps_class_and_fields():
    failure = LLMTimeout("took too long", retry_after=1.0, status_code=504)
    restored = pickle.loads(pickle.dumps(failure))
    assert type(restored) is LLMTimeout
    assert (restored.message, restored.retry_after, restored.status_code) == (
        "took too long",
        1.0,
        504,
    )


def test_can_chain_the_original_error():
    try:
        try:
            raise ConnectionError("reset")
        except ConnectionError as exc:
            raise LLMTransient("connection reset") from exc
    except LLMFailure as failure:
        assert isinstance(failure.__cause__, ConnectionError)
