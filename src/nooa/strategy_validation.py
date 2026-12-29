# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strategy-level method conditions.

Preconditions and postconditions are small invariant hooks that run around
generated strategy methods. They are intended for checks that Pydantic
return-type validation cannot express, such as live agent state or per-call
process invariants.
"""

from collections.abc import Callable, Iterable
from inspect import isawaitable
from typing import Any

MethodPrecondition = Callable[..., Any]
MethodPostcondition = Callable[..., Any]


class InvariantError(ValueError):
    """A model-correctable method invariant failure.

    Strategy runtimes catch this exception from postconditions and route it
    through their existing validation-retry feedback. Preconditions run before
    generation and fail fast. Other condition exceptions propagate as normal
    infrastructure/programming errors.
    """


_SEMANTIC_REJECTION = "_nooa_semantic_rejection"


def mark_semantic_rejection(error: BaseException, generic: str) -> None:
    """Mark ``error`` as a semantic-check rejection with its generic caller-facing text."""
    setattr(error, _SEMANTIC_REJECTION, generic)


def semantic_rejection_message(error: BaseException | None) -> str | None:
    """Return the generic text of a marked semantic rejection, else None.

    The generating model gets the full reason as retry feedback; once the
    retries are used up, the caller (possibly another agent) gets only this.
    """
    return getattr(error, _SEMANTIC_REJECTION, None)


def normalize_conditions(
    name: str, conditions: Iterable[Any] | None
) -> tuple[Callable[..., Any], ...]:
    """Normalize config conditions into a tuple of callables."""

    if conditions is None:
        return ()
    if isinstance(conditions, str | bytes) or not isinstance(conditions, Iterable):
        raise ValueError(f"{name} must be an iterable of callables")

    normalized: list[Callable[..., Any]] = []
    for condition in conditions:
        if not callable(condition):
            raise ValueError(f"{name} must be callables, got {type(condition).__name__}")
        normalized.append(condition)
    return tuple(normalized)


def _run_condition(kind: str, func: Callable[..., Any], *args: Any) -> None:
    try:
        func(*args)
    except InvariantError:
        raise
    except Exception as e:
        raise RuntimeError(f"method {kind} {func.__name__!r} failed") from e


def run_preconditions(agent: Any, call: Any, preconditions: Iterable[Any]) -> None:
    """Run pre-call conditions for ``call``."""

    for precondition in normalize_conditions("preconditions", preconditions):
        _run_condition("precondition", precondition, agent, call)


async def run_postconditions(
    agent: Any, result: Any, call: Any, postconditions: Iterable[Any]
) -> Any:
    """Run ordered sync/async checks, returning the last non-None replacement.

    ``None`` accepts the current value; ``InvariantError`` requests a retry.
    Other exceptions are programming errors and are wrapped in ``RuntimeError``.
    """
    for postcondition in normalize_conditions("postconditions", postconditions):
        try:
            replacement = postcondition(agent, result, call)
            if isawaitable(replacement):
                replacement = await replacement
            if replacement is not None:
                result = replacement
        except InvariantError:
            raise
        except Exception as e:
            raise RuntimeError(f"method postcondition {postcondition.__name__!r} failed") from e
    return result


async def finish_result(agent: Any, result: Any, call: Any, postconditions: Iterable[Any]) -> Any:
    """Run the method's postconditions, then the semantic return check; return the final value.

    The semantic return check (``nooa.semantic.check_return_type``) always runs,
    last, on the value the postconditions leave: configuring postconditions adds
    checks and never removes it. Listing it among the postconditions as well
    runs it once, last. Every strategy that runs postconditions finishes a
    result through here.
    """
    # Lazy: nooa.semantic imports this module.
    from nooa.semantic import check_return_type

    conditions = tuple(
        c
        for c in normalize_conditions("postconditions", postconditions)
        if c is not check_return_type
    )
    return await run_postconditions(agent, result, call, (*conditions, check_return_type))
