# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelError and its subclasses: the errors a model call raises."""

import pickle

import pytest
from pydantic import BaseModel

from nooa.llm import (
    AuthError,
    BadRequest,
    CallTimeout,
    ConfigError,
    ContextExceeded,
    InvalidOutput,
    MediaLimit,
    MediaRejected,
    ModelError,
    OutputLimit,
    RateLimited,
    Refused,
    Transient,
)
from nooa.llm.types import LLMResponse, Output, Text

CLASSES = (
    RateLimited,
    Transient,
    CallTimeout,
    ContextExceeded,
    MediaLimit,
    MediaRejected,
    OutputLimit,
    Refused,
    InvalidOutput,
    BadRequest,
    AuthError,
    ConfigError,
)


def test_the_subclasses_are_the_design_list():
    assert set(CLASSES) == set(ModelError.__subclasses__())


@pytest.mark.parametrize("cls", CLASSES)
def test_every_subclass_is_a_model_error(cls):
    failure = cls("boom")
    assert isinstance(failure, ModelError) and isinstance(failure, Exception)
    assert type(failure) is cls
    assert str(failure) == "boom" and failure.message == "boom"
    assert failure.retry_after is None
    assert not hasattr(failure, "status_code")


def test_the_class_is_the_only_category():
    assert not hasattr(BadRequest("x"), "kind")


def test_a_subclass_of_a_subclass_can_be_raised():
    class ProxyRateLimited(RateLimited):
        pass

    failure = ProxyRateLimited("x")
    assert isinstance(failure, RateLimited)


def test_the_base_class_is_not_raised_directly():
    with pytest.raises(TypeError, match="subclass"):
        ModelError("x")


def test_optional_fields():
    failure = RateLimited("slow down (HTTP 429)", retry_after=2.5)
    assert failure.retry_after == 2.5
    assert repr(failure) == "RateLimited('slow down (HTTP 429)', retry_after=2.5)"


def test_negative_retry_after_is_rejected():
    with pytest.raises(ValueError):
        RateLimited("x", retry_after=-1)


def test_pickle_keeps_class_and_fields():
    failure = CallTimeout("took too long", retry_after=1.0)
    restored = pickle.loads(pickle.dumps(failure))
    assert type(restored) is CallTimeout
    assert (restored.message, restored.retry_after) == ("took too long", 1.0)


@pytest.mark.parametrize("cls", CLASSES)
def test_every_error_class_survives_pickling(cls):
    failure = cls("it failed", retry_after=2.5)
    restored = pickle.loads(pickle.dumps(failure))
    assert type(restored) is cls
    assert (restored.message, restored.retry_after) == ("it failed", 2.5)
    assert repr(restored) == repr(failure)


def test_media_limit_carries_the_stated_count():
    failure = MediaLimit("too many images", limit=5)
    assert failure.limit == 5
    assert MediaLimit("image too large").limit is None
    assert repr(failure) == "MediaLimit('too many images', limit=5)"
    restored = pickle.loads(pickle.dumps(MediaLimit("too many", limit=3, retry_after=1.0)))
    assert (type(restored), restored.limit, restored.retry_after) == (MediaLimit, 3, 1.0)
    with pytest.raises(ValueError):
        MediaLimit("x", limit=-1)


def test_context_exceeded_carries_the_stated_sizes():
    failure = ContextExceeded("too long", prompt_tokens=270_000, context_window=262_144)
    assert (failure.prompt_tokens, failure.context_window) == (270_000, 262_144)
    plain = ContextExceeded("too long")
    assert (plain.prompt_tokens, plain.context_window) == (None, None)
    assert repr(plain) == "ContextExceeded('too long')"
    assert repr(failure) == (
        "ContextExceeded('too long', prompt_tokens=270000, context_window=262144)"
    )
    restored = pickle.loads(pickle.dumps(ContextExceeded("x", prompt_tokens=5, retry_after=1.0)))
    assert (type(restored), restored.prompt_tokens, restored.context_window) == (
        ContextExceeded,
        5,
        None,
    )
    assert restored.retry_after == 1.0
    with pytest.raises(ValueError):
        ContextExceeded("x", prompt_tokens=-1)
    with pytest.raises(ValueError):
        ContextExceeded("x", context_window=-1)


def test_can_chain_the_original_error():
    try:
        try:
            raise ConnectionError("reset")
        except ConnectionError as exc:
            raise Transient("connection reset") from exc
    except ModelError as failure:
        assert isinstance(failure.__cause__, ConnectionError)


def _partial(raw: object = None) -> LLMResponse:
    return LLMResponse(
        output=Output(parts=[Text(text="Once upon")]), raw_response=raw, model_name="m"
    )


def test_output_limit_carries_the_partial_response():
    partial = _partial()
    failure = OutputLimit("cut off", partial=partial)
    assert failure.partial is partial
    assert OutputLimit("cut off").partial is None


def test_refused_carries_reason_and_partial_response():
    partial = _partial()
    failure = Refused("refused", reason="content_filter", partial=partial)
    assert (failure.reason, failure.partial) == ("content_filter", partial)
    bare = Refused("refused")
    assert bare.reason is None and bare.partial is None


def test_invalid_output_carries_the_reply_and_the_validation_message():
    partial = _partial()
    failure = InvalidOutput("does not fit", partial=partial, validation_error="city: missing")
    assert (failure.partial, failure.validation_error) == (partial, "city: missing")
    bare = InvalidOutput("does not fit")
    assert bare.partial is None and bare.validation_error == ""
    restored = pickle.loads(pickle.dumps(failure))
    assert restored.validation_error == "city: missing"


@pytest.mark.parametrize("cls", [OutputLimit, Refused, InvalidOutput])
def test_pickle_keeps_the_partial_response_without_the_raw_one(cls):
    failure = cls("stopped", partial=_partial(raw=lambda: None), retry_after=3.0)
    restored = pickle.loads(pickle.dumps(failure))
    assert type(restored) is cls and restored.retry_after == 3.0
    assert restored.partial.output == failure.partial.output
    assert restored.partial.raw_response is None
    if cls is Refused:
        assert pickle.loads(pickle.dumps(Refused("r", reason="policy"))).reason == "policy"


@pytest.mark.parametrize("cls", [OutputLimit, Refused])
def test_pickle_keeps_native_data_and_drops_the_parsed_model(cls):
    class Answer(BaseModel):  # local class: can't be pickled
        x: int

    partial = LLMResponse(
        output=Output(parts=[Text(text="Once", native={"id": "msg_1", "tags": [{"a": 1}]})]),
        parsed=Answer(x=1),
        model_name="m",
    )
    restored = pickle.loads(pickle.dumps(cls("stopped", partial=partial)))
    native = restored.partial.output.parts[0].native
    assert native == partial.output.parts[0].native
    assert native["tags"][0]["a"] == 1
    with pytest.raises(TypeError):
        native["id"] = "other"  # still read-only
    assert restored.partial.parsed is None
    assert partial.parsed == Answer(x=1)  # the original response is unchanged
