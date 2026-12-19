# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Semantic types: return types that check what a result means.

A ``SemanticType`` is a Pydantic model with one async check,
``validate_semantic(value, ctx) -> Verdict``. A method returning ``T`` or
``Optional[T]`` has every result checked by :func:`accept_result`: repairing
strategies (CodeAct, Predict, PurePython) feed a rejection back to the model
from a separate semantic retry budget; elsewhere (real code, other strategies)
a rejection raises :class:`SemanticRejection`. This module is the only code
that knows about semantic types.
"""

from __future__ import annotations

import inspect
import time
import types
import weakref
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Annotated, Any, ClassVar, Literal, Union, get_args, get_origin, get_type_hints

from pydantic import BaseModel, Field

from nooa.context_blocks import EventBase
from nooa.context_blocks.models import Role
from nooa.errors import GenerationError
from nooa.strategy_validation import InvariantError, run_postconditions

DEFAULT_SEMANTIC_RETRIES = 2


class Source:
    """Marks a parameter as evidence for semantic checks: ``Annotated[str, Source]``."""


# === Errors ===


class SemanticFeedback(InvariantError):
    """A rejection the model can repair; strategies feed ``str(e)`` back and retry."""

    def __init__(self, type_name: str, reason: str, retry: int, retries: int) -> None:
        self.type_name = type_name
        self.reason = reason
        super().__init__(
            f"The result failed the semantic check of {type_name}: {reason}\n"
            f"Revise the result and return it again (semantic retry {retry} of {retries})."
        )


class SemanticRejection(Exception):
    """A rejection nobody can repair, e.g. a method with real code returned the value."""


class SemanticGenerationError(GenerationError):
    """The model did not produce an accepted value within the semantic retry budget."""


class SemanticCheckError(RuntimeError):
    """A semantic check raised or returned something other than a :class:`Verdict` (a bug)."""


# === Verdict, context, budget ===


@dataclass(frozen=True)
class Verdict:
    """What a check decided: :meth:`accept`, :meth:`reject` or :meth:`recover`."""

    kind: Literal["accept", "reject", "recover"]
    reason: str = ""
    value: Any = None

    @classmethod
    def accept(cls) -> Verdict:
        """The value passes."""
        return cls("accept")

    @classmethod
    def reject(cls, reason: str) -> Verdict:
        """The value fails; ``reason`` is shown to the model that can repair it."""
        return cls("reject", reason)

    @classmethod
    def recover(cls, value: Any, reason: str) -> Verdict:
        """Replace the result with ``value`` (validated again as the type)."""
        return cls("recover", reason, value)


@dataclass
class SemanticContext:
    """What a check sees besides the value: the agent and the method's bound inputs."""

    agent: Any
    method_name: str
    inputs: dict[str, Any]
    input_annotations: dict[str, Any] = field(default_factory=dict)

    def inputs_marked_with(self, marker: Any) -> dict[str, Any]:
        """Inputs whose ``Annotated`` metadata holds ``marker`` (or an instance of it)."""
        marked = {}
        for name, value in self.inputs.items():
            metadata = getattr(self.input_annotations.get(name), "__metadata__", ())
            if any(_is_marker(m, marker) for m in metadata):
                marked[name] = value
        return marked


def _is_marker(meta: Any, marker: Any) -> bool:
    return meta is marker or (isinstance(marker, type) and isinstance(meta, marker))


@dataclass
class SemanticBudget:
    """Semantic retries left for one call, separate from structural retries."""

    retries: int
    used: int = 0

    def exhausted(self) -> bool:
        return self.used >= self.retries


class SemanticCheck(EventBase):  # type: ignore[misc]
    """One semantic check of a result: kept in traces, never shown to the model."""

    _role: ClassVar[Role] = Role.METADATA

    type_name: str = Field(description="The semantic type that was checked")
    method_name: str = Field(description="The method whose result was checked")
    verdict: Literal["accept", "reject", "recover"] = Field(description="The check's verdict")
    reason: str = Field(default="", description="Why the check rejected or recovered")
    latency_ms: float = Field(default=0.0, description="Time the check took")


# === The type ===


class SemanticType(BaseModel):
    """A Pydantic model whose values are also checked for meaning.

    Subclasses define ``@classmethod async def validate_semantic(cls, value, ctx)``
    returning a :class:`Verdict`; a subclass without it is a ``TypeError``.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        check = inspect.getattr_static(cls, "validate_semantic", None)
        if check is None or check is _BASE_CHECK:
            raise TypeError(
                f"{cls.__name__} subclasses SemanticType but does not define "
                f"`@classmethod async def validate_semantic(cls, value, ctx) -> Verdict`."
            )
        if not isinstance(check, classmethod) or not inspect.iscoroutinefunction(check.__func__):
            raise TypeError(f"{cls.__name__}.validate_semantic must be an async classmethod.")

    @classmethod
    async def validate_semantic(cls, value: Any, ctx: SemanticContext) -> Verdict:
        """Decide whether ``value`` means what this type promises."""
        raise NotImplementedError


_BASE_CHECK = inspect.getattr_static(SemanticType, "validate_semantic")


# === Finding the semantic type of a method ===

_TYPE_CACHE: dict[Any, type[SemanticType] | None] = {}
_UNRESOLVED = object()
_FUNC_CACHE: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()


def _is_semantic(tp: Any) -> bool:
    return isinstance(tp, type) and issubclass(tp, SemanticType)


def _strip_annotated(tp: Any) -> Any:
    while get_origin(tp) is Annotated:
        tp = get_args(tp)[0]
    return tp


def _nested_semantic(tp: Any, seen: set[int]) -> bool:
    """Whether ``tp`` contains a SemanticType anywhere (its own fields excluded)."""
    tp = _strip_annotated(tp)
    if id(tp) in seen:
        return False
    seen.add(id(tp))
    if _is_semantic(tp):
        return True
    if isinstance(tp, type) and issubclass(tp, BaseModel):
        return any(_nested_semantic(f.annotation, seen) for f in tp.model_fields.values())
    return any(_nested_semantic(arg, seen) for arg in get_args(tp))


def _resolve(tp: Any) -> type[SemanticType] | None:
    tp = _strip_annotated(tp)
    if _is_semantic(tp):
        return tp
    if get_origin(tp) in (Union, types.UnionType):
        args = [_strip_annotated(a) for a in get_args(tp)]
        rest = [a for a in args if a is not type(None)]
        if len(rest) == 1 and len(args) == 2 and _is_semantic(rest[0]):
            return rest[0]
    if _nested_semantic(tp, set()):
        raise TypeError(
            f"Return type {tp!r} nests a SemanticType. A semantic type must be the "
            f"return type itself (T or Optional[T]); wrap other shapes in a SemanticType "
            f"with a field, e.g. a list field, so one check sees the whole value."
        )
    return None


def semantic_type_of(return_type: Any) -> type[SemanticType] | None:
    """``T`` for a return type ``T`` or ``Optional[T]`` (``T`` a SemanticType), else None.

    Raises ``TypeError`` when a SemanticType is nested anywhere else.
    """
    try:
        return _TYPE_CACHE[return_type]
    except KeyError:
        pass
    except TypeError:  # unhashable annotation
        return _resolve(return_type)
    resolved = _resolve(return_type)
    _TYPE_CACHE[return_type] = resolved
    return resolved


def _hints(func: Callable[..., Any]) -> Any:
    func = getattr(func, "__func__", func)
    try:
        return _FUNC_CACHE[func]
    except (KeyError, TypeError):
        pass
    try:
        hints: Any = get_type_hints(func, include_extras=True)
    except (NameError, TypeError, AttributeError):
        return _UNRESOLVED  # forward reference not defined yet: try again later
    try:
        _FUNC_CACHE[func] = hints
    except TypeError:
        pass
    return hints


def check_method(func: Callable[..., Any], *, is_async: bool = True) -> None:
    """Fail at decoration for a misplaced semantic type or a sync semantic method.

    Annotations that cannot be resolved yet (forward references) are checked
    on the first call instead.
    """
    hints = _hints(func)
    if hints is _UNRESOLVED or "return" not in hints:
        return
    if semantic_type_of(hints["return"]) is not None and not is_async:
        raise TypeError(
            f"{func.__qualname__} returns the semantic type {hints['return']!r} but is "
            f"sync; semantic checks are async, so define it with `async def`."
        )


def _method_semantic_type(func: Callable[..., Any]) -> type[SemanticType] | None:
    hints = _hints(func)
    if hints is _UNRESOLVED:
        return None
    return semantic_type_of(hints.get("return"))


# === The one integration point ===


def _context(agent: Any, call: Any) -> SemanticContext:
    method = call.method
    hints = _hints(method) if method is not None else {}
    annotations = {} if hints is _UNRESOLVED else {k: v for k, v in hints.items() if k != "return"}
    return SemanticContext(agent, call.method_name, call.bound_parameters(), annotations)


async def _check(agent: Any, T: type[SemanticType], value: Any, call: Any) -> Verdict:
    start = time.perf_counter()
    try:
        verdict = await T.validate_semantic(value, _context(agent, call))
    except Exception as e:
        raise SemanticCheckError(f"{T.__name__}.validate_semantic raised {e!r}") from e
    if not isinstance(verdict, Verdict):
        raise SemanticCheckError(
            f"{T.__name__}.validate_semantic returned {type(verdict).__name__}, not a Verdict"
        )
    event_manager = getattr(agent, "event_manager", None)
    if event_manager is not None:
        event_manager.add(
            SemanticCheck(
                type_name=T.__name__,
                method_name=call.method_name,
                verdict=verdict.kind,
                reason=verdict.reason,
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        )
    return verdict


async def accept_result(
    agent: Any,
    value: Any,
    call: Any,
    postconditions: Iterable[Any] = (),
    budget: SemanticBudget | None = None,
) -> Any:
    """Check ``value`` against the call's semantic return type, then run postconditions.

    Returns the accepted (possibly recovered) value. A rejection raises
    :class:`SemanticFeedback` while ``budget`` has retries left,
    :class:`SemanticGenerationError` once it is spent, and
    :class:`SemanticRejection` without a budget. ``call.semantic_checked`` is set
    once the value passed, so a later backstop does not check it again.
    """
    T = semantic_type_of(call.return_type)
    if T is not None and value is not None and not call.semantic_checked:
        verdict = await _check(agent, T, value, call)
        if verdict.kind == "recover":
            replacement = verdict.value
            if isinstance(replacement, BaseModel):
                replacement = replacement.model_dump()
            try:
                value = T.model_validate(replacement)
            except Exception as e:
                raise SemanticCheckError(
                    f"{T.__name__}.validate_semantic recovered an invalid value: {e}"
                ) from e
        elif verdict.kind == "reject":
            if budget is None:
                raise SemanticRejection(f"{T.__name__} rejected the result: {verdict.reason}")
            if budget.exhausted():
                raise SemanticGenerationError(
                    f"{T.__name__} rejected the result after {budget.retries} semantic "
                    f"retries: {verdict.reason}"
                )
            budget.used += 1
            raise SemanticFeedback(T.__name__, verdict.reason, budget.used, budget.retries)
    run_postconditions(agent, value, call, postconditions)
    call.semantic_checked = T is not None
    return value


def budget_for(call: Any, retries: int) -> SemanticBudget:
    """The call's semantic budget, created on first use."""
    if call.semantic_budget is None:
        call.semantic_budget = SemanticBudget(retries)
    return call.semantic_budget


async def accept_method_result(
    agent: Any, func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], value: Any
) -> Any:
    """Check the result of a method with real code; a rejection raises SemanticRejection."""
    if _method_semantic_type(func) is None:
        return value
    from nooa.strategies.current_call import CurrentCall

    call = CurrentCall.from_method(func, args, kwargs)
    call._method = func
    return await accept_result(agent, value, call)
