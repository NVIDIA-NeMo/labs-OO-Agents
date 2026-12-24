# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Semantic return contracts for generated methods and opt-in async tools.

Structure validation belongs to the generation strategy. These checks validate
meaning afterwards. Plain tools are checked only when decorated with ``checked``.
``GroundedText`` repairs text against Source inputs using the agent's models.

Every check that runs is stored as a ``SemanticCheckRecord`` event, which is
never rendered into model context. A generated method gets the rejection reason
back as retry feedback; a ``checked`` tool's caller sees only a generic message,
because the reason may quote untrusted tool content. The full reason is in the
record.
"""

from __future__ import annotations

import inspect
import logging
import re
import types
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from functools import cache, wraps
from typing import Annotated, Any, Union, get_args, get_origin, get_type_hints

from pydantic import BaseModel

from nooa.strategy_validation import InvariantError

logger = logging.getLogger(__name__)


class Source:
    """Mark evidence inputs with ``Annotated[T, Source]``."""


@dataclass(frozen=True)
class SemanticContext:
    """The checked method's owner, name, bound inputs and resolved annotations.

    Conversation history and other state remain available through ``agent``.
    ``inputs`` includes defaults and groups variadic arguments as Python does.
    """

    agent: Any
    method_name: str
    inputs: dict[str, Any]
    annotations: dict[str, Any]

    def inputs_marked_with(self, marker: Any) -> dict[str, Any]:
        """Return the named inputs whose Annotated metadata contains ``marker``."""
        return {
            name: value
            for name, value in self.inputs.items()
            if marker in getattr(self.annotations.get(name), "__metadata__", ())
        }


class SemanticType(BaseModel):
    """A structured value with a developer-defined semantic guarantee.

    Override ``validate_semantic`` with a sync or async classmethod. Return None
    to accept, a value to repair, or raise ``InvariantError`` to reject. There
    is no implicit assessor on this base class; ``GroundedText`` supplies one.
    The reason is retry feedback for generated methods; ``checked`` tools hide
    it from their caller and keep it in the ``SemanticCheckRecord``.
    """

    @classmethod
    def validate_semantic(cls, value: Any, ctx: SemanticContext) -> Any:
        """Validate meaning after structure validation; subclasses implement this."""
        raise NotImplementedError(f"{cls.__name__} must implement validate_semantic")


class SemanticCheckConfigError(RuntimeError):
    """A semantic check is misconfigured; changing the generated value cannot fix it."""


class SemanticRejection(InvariantError):
    """A ``checked`` tool's result was rejected; the reason is in the check record."""


class SemanticCheckError(RuntimeError):
    """A ``checked`` tool's semantic check failed; the error is in the check record."""


class GroundedText(SemanticType):
    """Text whose every sentence is supported by the method's Source inputs.

    Uses the agent's decision model, or its chat LLM when none is configured.
    Unsupported sentences are removed; an entirely unsupported text is rejected.
    """

    text: str

    @classmethod
    async def validate_semantic(cls, value: Any, ctx: SemanticContext) -> Any:
        from nooa import DecideStrategy, PredictStrategy, strategy

        sources = ctx.inputs_marked_with(Source)
        if not sources:
            raise SemanticCheckConfigError("GroundedText needs at least one Source input")
        sentences = [
            sentence for sentence in re.split(r"(?<=[.!?])\s+", value.text.strip()) if sentence
        ]
        model = ctx.agent.decision_model
        if model is not None:
            logger.debug(
                "GroundedText checking with decision model %s",
                getattr(model, "model", type(model).__name__),
            )

            @strategy(DecideStrategy(), decision_model=model)
            async def supported(sentence: str, sources: dict) -> bool:
                """Is every factual claim in the sentence supported by the sources?
                Statements about the request or the task are not supported."""
                ...

        else:
            try:
                llm = ctx.agent.llm
            except RuntimeError as exc:
                raise SemanticCheckConfigError(
                    "GroundedText needs a decision_model or llm on the agent"
                ) from exc
            logger.debug(
                "GroundedText checking with chat LLM %s", getattr(llm, "model", type(llm).__name__)
            )

            @strategy(PredictStrategy(), llm=llm)
            async def supported(sentence: str, sources: dict) -> bool:
                """Is every factual claim in the sentence supported by the sources?
                Statements about the request or the task are not supported."""
                ...

        kept = [sentence for sentence in sentences if await supported(sentence, sources)]
        if not kept:
            raise InvariantError("GroundedText has no supported sentences")
        if len(kept) != len(sentences):
            return value.model_copy(update={"text": " ".join(kept)})


def _contains_semantic(annotation: Any) -> bool:
    if isinstance(annotation, type) and issubclass(annotation, SemanticType):
        return True
    return any(_contains_semantic(arg) for arg in get_args(annotation))


def _return_semantic_type(annotation: Any) -> type[SemanticType] | None:
    if get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    if get_origin(annotation) in (Union, types.UnionType):
        args = get_args(annotation)
        if len(args) == 2 and type(None) in args:
            annotation = next(arg for arg in args if arg is not type(None))
    if isinstance(annotation, type) and issubclass(annotation, SemanticType):
        return annotation
    if _contains_semantic(annotation):
        raise TypeError(
            "SemanticType return annotations must be T or Optional[T], not containers "
            "or other unions. Use a SemanticType with container fields instead."
        )
    return None


@cache
def _annotations(method: Any) -> dict[str, Any]:
    return get_type_hints(inspect.unwrap(method), include_extras=True)


# Key by method, not annotation: Annotated metadata may contain unhashable
# dictionaries (including on ordinary non-semantic return annotations).
class _Unchecked:
    pass


_UNCHECKED = _Unchecked()
_semantic_types: dict[Any, type[SemanticType] | None] = {}


async def check_return_type(agent: Any, result: Any, call: Any) -> Any:
    """Check a T or Optional[T] semantic return type; propagate its replacement.

    A missing semantic type or None result accepts immediately. Nested semantic
    annotations are configuration errors and raise TypeError on the first call.
    A check that runs is stored as one ``SemanticCheckRecord``; its exception
    is re-raised unchanged.
    """
    prepared = _prepare(agent, result, call)
    if prepared is None:
        return None
    return await _run_check(agent, result, call, *prepared)


def _prepare(
    agent: Any, result: Any, call: Any
) -> tuple[type[SemanticType], SemanticContext] | None:
    """Return the semantic type and its context, or None when nothing is checked."""
    if result is None:
        return None
    method = getattr(call, "method", None)
    if method is None:
        method = getattr(type(agent), call.method_name, None)
    method = getattr(method, "__func__", method)
    semantic_type = _semantic_types.get(method, _UNCHECKED) if method is not None else _UNCHECKED
    if isinstance(semantic_type, _Unchecked):
        semantic_type = _return_semantic_type(call.return_type)
        if method is not None:
            _semantic_types[method] = semantic_type
    if semantic_type is None:
        return None
    inputs = call.bound_parameters()
    annotations = _annotations(method) if method is not None else {}
    ctx = SemanticContext(
        agent=agent,
        method_name=call.method_name,
        inputs=inputs,
        annotations={name: annotations[name] for name in inputs if name in annotations},
    )
    return semantic_type, ctx


async def _run_check(
    agent: Any, result: Any, call: Any, semantic_type: type[SemanticType], ctx: SemanticContext
) -> Any:
    """Run ``validate_semantic``, record its outcome and re-raise its exception unchanged."""
    try:
        replacement = semantic_type.validate_semantic(result, ctx)
        if inspect.isawaitable(replacement):
            replacement = await replacement
    except Exception as exc:
        outcome = "rejected" if isinstance(exc, InvariantError) else "error"
        _record(agent, call.method_name, semantic_type, outcome, str(exc))
        raise
    _record(
        agent, call.method_name, semantic_type, "accepted" if replacement is None else "repaired"
    )
    return replacement


def _record(
    agent: Any,
    method_name: str,
    semantic_type: type[SemanticType],
    outcome: str,
    reason: str | None = None,
) -> None:
    """Add a SemanticCheckRecord to the agent's events; skip agents without events."""
    event_manager = getattr(agent, "event_manager", None)
    if event_manager is None:
        return
    # Lazy: the strategies import the agent runtime, which imports this module.
    from nooa.events import SemanticCheckRecord
    from nooa.strategies.codeact import current_cell_tag

    event_manager.add(
        SemanticCheckRecord(
            method_name=method_name,
            semantic_type=semantic_type.__name__,
            outcome=outcome,
            reason=reason,
            cell_tag=current_cell_tag(agent),
        )
    )


@dataclass
class _CheckedCall:
    method: Any
    method_name: str
    return_type: Any
    inputs: dict[str, Any]

    def bound_parameters(self) -> dict[str, Any]:
        return self.inputs


def checked[F: Callable[..., Coroutine[Any, Any, Any]]](func: F) -> F:
    """Check an async agent tool after its body; return the possibly repaired value.

    A rejection raises ``SemanticRejection`` and any other check failure raises
    ``SemanticCheckError``; both carry only the method and type names, because
    the reason may quote untrusted content. The full reason is stored in the
    ``SemanticCheckRecord`` event. ``SemanticCheckConfigError`` passes through
    unchanged. Errors from the tool body are not touched. Sync methods and
    standalone functions are unsupported. This decorator does not turn tools into generation
    methods, and does not add Pydantic structure validation to ordinary Python.
    """
    if not inspect.iscoroutinefunction(func):
        raise TypeError("@checked requires an async agent method")
    signature = inspect.signature(func)
    if not signature.parameters or next(iter(signature.parameters)) != "self":
        raise TypeError("@checked requires an agent method with self, not a standalone function")

    @wraps(func)
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        # Keep importing semantic types independent of the agent runtime.
        from nooa.agent import Agent

        if not isinstance(self, Agent):
            raise TypeError("@checked requires an agent method")
        result = await func(self, *args, **kwargs)
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        call = _CheckedCall(
            method=func,
            method_name=func.__name__,
            return_type=_annotations(func).get("return"),
            inputs={name: value for name, value in bound.arguments.items() if name != "self"},
        )
        prepared = _prepare(self, result, call)
        if prepared is None:
            return result
        semantic_type, ctx = prepared
        # Raise outside the except block so neither __cause__ nor __context__
        # carries the reason: some error renderers follow __context__ anyway.
        failure: Exception | None = None
        try:
            replacement = await _run_check(self, result, call, semantic_type, ctx)
        except SemanticCheckConfigError:
            raise
        except InvariantError:
            failure = SemanticRejection(
                f"{call.method_name}: result rejected by {semantic_type.__name__}"
            )
        except Exception:
            failure = SemanticCheckError(
                f"{call.method_name}: semantic check failed in {semantic_type.__name__}"
            )
        if failure is not None:
            raise failure
        return result if replacement is None else replacement

    return wrapper  # type: ignore[return-value]
