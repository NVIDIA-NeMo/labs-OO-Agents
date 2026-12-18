# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The errors a model call raises: ``ModelError`` and its subclasses.

Like the ``OSError`` family: catch ``ModelError`` for any failure, or a
subclass such as ``RateLimited`` for one cause. The subclass is the only
category: it says what happened.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    from nooa.llm.types import LLMResponse

    _Reduced = tuple[Callable[..., "ModelError"], tuple[type["ModelError"], str, dict[str, object]]]

__all__ = [
    "AuthError",
    "BadRequest",
    "CallTimeout",
    "ConfigError",
    "ContextExceeded",
    "DecisionRefused",
    "MediaLimit",
    "MediaRejected",
    "ModelError",
    "OutputLimit",
    "RateLimited",
    "Refused",
    "Transient",
]


class ModelError(Exception):
    """A model call failed; the subclass says how.

    Raise a subclass, never ``ModelError`` itself. ``retry_after`` is the
    wait in seconds the provider asked for, when it said one (usually on
    ``RateLimited``, sometimes on ``Transient``). The message says what the
    provider reported; the provider's own error, when there is one, is the
    ``__cause__``.
    """

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
    ) -> None:
        if type(self) is ModelError:
            raise TypeError(
                "raise a subclass of ModelError (such as RateLimited or BadRequest), "
                "not ModelError itself"
            )
        if retry_after is not None and retry_after < 0:
            raise ValueError("retry_after must not be negative")
        super().__init__(message)
        self.message = message
        self.retry_after = retry_after

    def __reduce__(self) -> _Reduced:
        return (_rebuild_with, (type(self), self.message, {"retry_after": self.retry_after}))

    def __repr__(self) -> str:
        extra = ""
        if self.retry_after is not None:
            extra += f", retry_after={self.retry_after}"
        return f"{type(self).__name__}({self.message!r}{extra})"


class RateLimited(ModelError):
    """The provider rate-limited the call; retried, honoring ``retry_after``."""


class Transient(ModelError):
    """A temporary failure: the provider is overloaded or failing for now, or the connection dropped; retried."""


class CallTimeout(ModelError):
    """The call took too long; retried."""


class ContextExceeded(ModelError):
    """The request is longer than the model's context window."""


class MediaLimit(ModelError):
    """The request has too much media, or media too large.

    ``limit`` is the most media items one request may hold, when the provider
    stated it (``None`` when it did not, or when the limit was about size).
    """

    def __init__(
        self,
        message: str,
        *,
        limit: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, retry_after=retry_after)
        if limit is not None and limit < 0:
            raise ValueError("limit must not be negative")
        self.limit = limit

    def __reduce__(self) -> _Reduced:
        return (
            _rebuild_with,
            (type(self), self.message, {"limit": self.limit, "retry_after": self.retry_after}),
        )

    def __repr__(self) -> str:
        text = super().__repr__()
        if self.limit is None:
            return text
        return f"{text[:-1]}, limit={self.limit})"


class MediaRejected(ModelError):
    """The provider refused a media item: format or content."""


class OutputLimit(ModelError):
    """The reply reached its ceiling (the reply token limit) before it was complete.

    ``partial`` is the response with what the model wrote until then (its
    ``output`` may be empty), or ``None`` when the provider returned nothing
    usable. Not retried: the same request would be cut off again.
    """

    def __init__(
        self,
        message: str,
        *,
        partial: LLMResponse | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, retry_after=retry_after)
        self.partial = partial

    def __reduce__(self) -> _Reduced:
        return (_rebuild_with, (type(self), self.message, _state(self)))


class Refused(ModelError):
    """The provider declined to answer this content.

    A content filter stopped the reply, or the model refused. Sending the same
    history again is refused again, so it is not retried. ``reason`` is the
    provider's explanation when it gave one; ``partial`` is the response with
    what the model wrote before it was stopped, when there is one.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: str | None = None,
        partial: LLMResponse | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, retry_after=retry_after)
        self.reason = reason
        self.partial = partial

    def __reduce__(self) -> _Reduced:
        return (_rebuild_with, (type(self), self.message, {**_state(self), "reason": self.reason}))


class BadRequest(ModelError):
    """The provider rejected the request, or the call failed in an unexpected way."""


class DecisionRefused(Refused):
    """A decision model refused to answer one or more questions; not retried.

    ``questions`` names the refused questions, in request order. ``raw`` is
    the response body as the service sent it (read-only), with the answers
    to the other questions: opaque like ``LLMResponse.raw_response``, for
    logs and debugging; its shape is the service's and may change.
    A ``Refused`` because sending the same request again gets the same
    refusal; ``reason`` and ``partial`` are always ``None``.
    """

    def __init__(
        self,
        message: str,
        *,
        questions: tuple[str, ...] = (),
        raw: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.questions = tuple(questions)
        self.raw = raw

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _rebuild_refused,
            (type(self), self.message, self.questions, self.raw),
        )


class AuthError(ModelError):
    """Missing, wrong or unauthorized credentials."""


class ConfigError(ModelError):
    """The model is configured wrongly or can't be used as configured."""


def _state(error: OutputLimit | Refused) -> dict[str, object]:
    partial = error.partial
    if partial is not None:  # live objects: the provider reply, and a parsed model of any class
        partial = partial.model_copy(update={"raw_response": None, "parsed": None})
    return {"partial": partial, "retry_after": error.retry_after}


def _rebuild_with(cls, message, state) -> ModelError:
    return cls(message, **state)


def _rebuild_refused(cls, message, questions, raw) -> ModelError:
    return cls(message, questions=questions, raw=raw)
