# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The errors a model call raises: ``LLMFailure`` and its subclasses.

Like the ``OSError`` family: catch ``LLMFailure`` for any failure, or a
subclass such as ``LLMRateLimited`` for one cause. The subclass is the only
category: it says what happened.
"""

from __future__ import annotations

__all__ = [
    "LLMAuthError",
    "LLMBadRequest",
    "LLMConfigError",
    "LLMContextExceeded",
    "LLMFailure",
    "LLMMediaLimit",
    "LLMMediaRejected",
    "LLMOutputLimit",
    "LLMRateLimited",
    "LLMTimeout",
    "LLMTransient",
]


class LLMFailure(Exception):
    """A model call failed; the subclass says how.

    Raise a subclass, never ``LLMFailure`` itself. ``retry_after`` is the
    wait in seconds the provider asked for, when it said one (usually on
    ``LLMRateLimited``, sometimes on ``LLMTransient``); ``status_code`` is the
    HTTP status, when there was one.
    """

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        status_code: int | None = None,
    ) -> None:
        if type(self) is LLMFailure:
            raise TypeError(
                "raise a subclass of LLMFailure (such as LLMRateLimited or LLMBadRequest), "
                "not LLMFailure itself"
            )
        if retry_after is not None and retry_after < 0:
            raise ValueError("retry_after must not be negative")
        super().__init__(message)
        self.message = message
        self.retry_after = retry_after
        self.status_code = status_code

    def __reduce__(self):
        return (
            _rebuild,
            (type(self), self.message, self.retry_after, self.status_code),
        )

    def __repr__(self) -> str:
        extra = ""
        if self.status_code is not None:
            extra += f", status_code={self.status_code}"
        if self.retry_after is not None:
            extra += f", retry_after={self.retry_after}"
        return f"{type(self).__name__}({self.message!r}{extra})"


class LLMRateLimited(LLMFailure):
    """The provider rate-limited the call; retried, honoring ``retry_after``."""


class LLMTransient(LLMFailure):
    """A temporary failure: overload, a 5xx, a dropped connection; retried."""


class LLMTimeout(LLMFailure):
    """The call took too long; retried."""


class LLMContextExceeded(LLMFailure):
    """The request is longer than the model's context window."""


class LLMMediaLimit(LLMFailure):
    """The request has too much media, or media too large."""


class LLMMediaRejected(LLMFailure):
    """The provider refused a media item: format or content."""


class LLMOutputLimit(LLMFailure):
    """The answer hit the output token limit before it was complete."""


class LLMBadRequest(LLMFailure):
    """The provider rejected the request, or the call failed in an unexpected way."""


class LLMAuthError(LLMFailure):
    """Missing, wrong or unauthorized credentials."""


class LLMConfigError(LLMFailure):
    """The model is configured wrongly or can't be used as configured."""


def _rebuild(cls, message, retry_after, status_code) -> LLMFailure:
    return cls(message, retry_after=retry_after, status_code=status_code)
