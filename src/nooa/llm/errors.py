# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one error a model call raises: ``LLMFailure`` with a ``kind``."""

from __future__ import annotations

from typing import Literal, get_args

__all__ = ["FailureKind", "LLMFailure"]

FailureKind = Literal[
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
_KINDS = frozenset(get_args(FailureKind))


class LLMFailure(Exception):
    """A model call failed; callers read ``kind`` to decide what to do.

    ``retry_after`` is the wait in seconds the provider asked for, when it
    said one; ``status_code`` is the HTTP status, when there was one.
    """

    def __init__(
        self,
        kind: FailureKind,
        message: str,
        *,
        retry_after: float | None = None,
        status_code: int | None = None,
    ) -> None:
        if kind not in _KINDS:
            raise ValueError(
                f"unknown LLMFailure kind {kind!r}; expected one of {', '.join(sorted(_KINDS))}"
            )
        if retry_after is not None and retry_after < 0:
            raise ValueError("retry_after must not be negative")
        super().__init__(message)
        self.kind: FailureKind = kind
        self.message = message
        self.retry_after = retry_after
        self.status_code = status_code

    def __reduce__(self):
        return (
            _rebuild,
            (self.kind, self.message, self.retry_after, self.status_code),
        )

    def __repr__(self) -> str:
        extra = ""
        if self.status_code is not None:
            extra += f", status_code={self.status_code}"
        if self.retry_after is not None:
            extra += f", retry_after={self.retry_after}"
        return f"LLMFailure({self.kind!r}, {self.message!r}{extra})"


def _rebuild(kind, message, retry_after, status_code) -> LLMFailure:
    return LLMFailure(kind, message, retry_after=retry_after, status_code=status_code)
