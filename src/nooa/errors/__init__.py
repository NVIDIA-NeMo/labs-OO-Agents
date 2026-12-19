# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Error taxonomy for nooa.

Provides clear error categories for:
- Generation failures
- Validation failures
- Runtime errors

Also provides error formatting utilities for LLM feedback.
"""

from nooa.errors.formatting import ErrorFormatter as ErrorFormatter
from nooa.errors.formatting import (
    IPythonErrorFormatter as IPythonErrorFormatter,
)
from nooa.errors.formatting import (
    format_error_for_llm as format_error_for_llm,
)


class NemoOOAgentsError(Exception):
    """Base exception for all nooa errors."""

    pass


# =============================================================================
# Generation Errors
# =============================================================================


class GenerationError(NemoOOAgentsError):
    """Error during LLM code generation."""

    pass


class ProviderRefusalError(GenerationError):
    """The model provider refused or filtered the request (e.g. ``content_filter``).

    Resending the same history is refused again; the conversation history has
    to change before the session can continue.
    """

    def __init__(self, message: str, provider_finish_reason: str | None = None) -> None:
        super().__init__(message)
        self.provider_finish_reason = provider_finish_reason


class GenerationAborted(GenerationError):
    """Generation was explicitly aborted by the agent (via task.abort() in generated code)."""

    pass


class LoopDetectedError(GenerationError):
    """Generation stopped because the model repeated a tool call after a loop-guard warning."""

    pass


class IterationLimitExceeded(GenerationError):
    """Generation stopped at the strategy's max_iterations without a result."""

    pass


class RetryLimitExceeded(GenerationError):
    """Generation stopped after max_retries consecutive errors."""

    pass


class TextOnlyLimitExceeded(GenerationError):
    """Generation stopped because the model kept replying in plain text without a tool call."""

    pass


class ResultValidationLimitExceeded(GenerationError):
    """Generation stopped because the returned result failed validation more often than its retries allow."""

    pass


class OutputTokensExhausted(GenerationError):
    """Generation stopped because replies kept ending at the output-token limit before a tool call was complete."""

    pass


# =============================================================================
# Validation Errors
# =============================================================================


class ValidationError(NemoOOAgentsError):
    """Error validating generated code."""

    pass


class XMLFormatError(ValidationError):
    """LLM output contains XML/HTML tags instead of plain Python code.

    This error provides a clear message to the LLM that XML tags are not
    supported, helping it correct its output format.
    """

    pass


class RestrictedCodeError(ValidationError):
    """Generated code uses restricted/forbidden features.

    Raised when LLM-generated code violates safety rules such as:
    - Using import statements (modules are pre-imported)
    - Using exec(), eval(), or compile()
    - Using lambda expressions
    - Accessing dunder attributes (__class__, __dict__, etc.)
    - Using reflection (getattr with computed names, etc.)

    The error message explains what's forbidden and suggests alternatives.
    """

    def __init__(
        self,
        message: str,
        line_number: int | None = None,
        original_exception: Exception | None = None,
    ):
        super().__init__(message)
        self.line_number = line_number
        self.original_exception = original_exception


class CodeSyntaxError(RestrictedCodeError):
    """Generated code could not be parsed (a ``SyntaxError``), not a policy rejection.

    Subclasses ``RestrictedCodeError`` so existing ``except`` clauses keep
    working, but carries the parser's ``SyntaxError`` in ``original_exception``
    so the formatter can show the cell, line, caret and the usual syntax hints
    instead of a one-line "restriction" message. Raised before the cell runs,
    so none of its code has executed.
    """

    def __init__(self, error: SyntaxError):
        super().__init__(
            f"Syntax error: {error}",
            line_number=error.lineno,
            original_exception=error,
        )

    def __reduce__(self):
        # Exceptions pickle as ``type(self)(*self.args)``. Here ``self.args`` (set by
        # ``Exception.__init__``) is the message string, but ``__init__`` takes the
        # SyntaxError, so rebuild from that for pickle and copy.deepcopy.
        return (type(self), (self.original_exception,), self.__dict__)


# =============================================================================
# Runtime Errors
# =============================================================================


class NemoOOAgentsRuntimeError(NemoOOAgentsError):
    """Error in agent runtime system.

    Named to avoid shadowing Python's built-in RuntimeError.
    """

    pass


class SummarizationError(NemoOOAgentsRuntimeError):
    """A history summary failed and the summarizer is configured to raise.

    Raised by ``TokenBudgetSummarizer`` with ``on_failure="raise"``; the failed
    summary request is the ``__cause__``. History is unchanged. Strategies do not
    retry it: the method call ends and the caller decides what to do.
    """

    pass


class DynamicMethodAdditionError(AttributeError):
    """Attempt to attach a method-like callable to an agent instance or class.

    Raised by Agent.__setattr__ / AgentMeta.__setattr__ when generated code
    tries `self.foo = lambda ...`, `setattr(self, 'foo', fn)`,
    `type(self).foo = fn`, or similar.
    """

    pass


# Serialization / Storage Errors
from nooa.errors.storage import (  # noqa: E402, I001
    DeserializationError as DeserializationError,
    SerializationError as SerializationError,
    SnapshotNotFoundError as SnapshotNotFoundError,
    StorageNotConfiguredError as StorageNotConfiguredError,
)
