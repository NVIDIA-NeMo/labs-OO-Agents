# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Semantic return contracts for generated methods and opt-in async tools.

Structure validation belongs to the generation strategy. These checks validate
meaning afterwards. Plain tools are checked only when decorated with ``checked``.
``GroundedText`` rejects text with any sentence its Source inputs do not
state; ``PrunedGroundedText`` removes those sentences instead. Both judge
with the agent's models.

When the agent has an event manager, every check that runs is stored as a
``SemanticCheckRecord`` event, which is never rendered into model context.

Where the reason goes depends on who wrote the checked value. A generated
method's value was written by its model, so the full reason is its retry
feedback and, once the retries are used up, its exhaustion error. A
``checked`` tool's value came from the tool and may quote untrusted content,
so it raises only "<tool>: result rejected by <Type>." and drops what the call
printed; its reason is only in the record. The check runs in strategies that
run postconditions (CodeAct, both variants, and Predict), always after them;
other strategies raise ``SemanticCheckConfigError`` for a semantic return
type.

Scope: a check guards what the generating model returns against its inputs;
it does not vet the inputs. A generated method's arguments, ``Source`` ones
included, must be trusted or built from ``checked`` tool results. Nested
generated methods on one agent share its history, so the inner method's
model sees what the outer one saw: to treat a model as untrusted, run it on a
separate agent and pass only its checked result back.
"""

from __future__ import annotations

import inspect
import logging
import re
import types
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from functools import cache, partial, wraps
from typing import (
    Annotated,
    Any,
    ClassVar,
    Literal,
    TypeAliasType,
    TypeVar,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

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

    A generated method's model gets the rejection reason as retry feedback,
    so write it for that model. A ``checked`` tool shows only the method and
    type names. The full reason is kept in the ``SemanticCheckRecord``.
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
    """Text whose every sentence is stated by the method's Source inputs.

    Each sentence is asked: does the sources' content state everything it says?
    Sentences about the request, the task or the writer are not supported. The
    judge is the agent's decision model, else its chat LLM; the same model may
    then judge its own output, which is a weaker check. The judged sentence is
    untrusted input to the judge.

    The text is split per line, then into sentences within each line; splitting
    is approximate (abbreviations may split a sentence). A fenced code block is
    one unit, judged whole. Headings are judged like other text. Units without
    word characters (fences, bare bullets, table rules, ``---``) are layout and
    never judged. A text with an unsupported unit, or with none to judge, is
    rejected; the reason quotes each unsupported unit from the text, each cut
    at ``TruncationConfig.semantic_unit_chars``. ``PrunedGroundedText``
    removes them instead.
    """

    text: str

    @classmethod
    async def validate_semantic(cls, value: Any, ctx: SemanticContext) -> Any:
        lines, verdicts = await _judge_units(cls.__name__, value.text, ctx)
        if not all(verdicts.values()):
            raise InvariantError(_ungrounded_reason(ctx.agent, lines, verdicts))


class PrunedGroundedText(GroundedText):
    """``GroundedText`` that removes unsupported sentences instead of rejecting the text.

    Units are split and judged as for ``GroundedText``. Unsupported units are
    removed and the original separators (newlines, bullets, paragraph breaks)
    are kept; a fenced code block is kept or removed whole, and layout units
    are kept unless their line is removed. Numbered list items keep their
    original numbers, so a repaired list may skip numbers. A text with no
    supported unit is rejected, with the same reason as ``GroundedText``.
    """

    @classmethod
    async def validate_semantic(cls, value: Any, ctx: SemanticContext) -> Any:
        lines, verdicts = await _judge_units(cls.__name__, value.text, ctx)
        if not any(verdicts.values()):
            raise InvariantError(_ungrounded_reason(ctx.agent, lines, verdicts))
        if not all(verdicts.values()):
            return value.model_copy(update={"text": _rebuild_layout(value.text, lines, verdicts)})


async def _judge_units(
    type_name: str, text: str, ctx: SemanticContext
) -> tuple[list[_Line], dict[tuple[int, int], bool]]:
    """Split ``text`` and judge each text unit against the Source inputs.

    Returns the lines and a verdict per ``(line, unit)`` index of a text unit.
    Raises ``InvariantError`` when there is no unit to judge, and
    ``SemanticCheckConfigError`` without Source inputs or a model.
    """
    sources = ctx.inputs_marked_with(Source)
    if not sources:
        raise SemanticCheckConfigError(f"{type_name} needs at least one Source input")
    lines = _split_layout(text)
    decision_judge, chat_judge = _judges()
    model = ctx.agent.decision_model
    if model is not None:
        logger.debug(
            "%s checking with decision model %s",
            type_name,
            getattr(model, "model", type(model).__name__),
        )
        judge = partial(decision_judge, decision_model=model)
    else:
        try:
            llm = ctx.agent.llm
        except RuntimeError as exc:
            raise SemanticCheckConfigError(
                f"{type_name} needs a decision_model or llm on the agent"
            ) from exc
        logger.debug(
            "%s checking with chat LLM %s", type_name, getattr(llm, "model", type(llm).__name__)
        )
        judge = partial(chat_judge, llm=llm)

    verdicts: dict[tuple[int, int], bool] = {}
    for line_index, line in enumerate(lines):
        for unit_index, unit in enumerate(line.units):
            if _is_text(unit):
                verdicts[line_index, unit_index] = bool(await judge(unit, sources))
    if not verdicts:
        raise InvariantError("The text has no sentences to check against the provided sources.")
    return lines, verdicts


def _ungrounded_reason(
    agent: Any, lines: list[_Line], verdicts: dict[tuple[int, int], bool]
) -> str:
    """Name the unsupported units, quoted from the text and each cut to the configured size."""
    # Lazy: the config imports the strategies, which import this module.
    from nooa.config import TruncationConfig, effective
    from nooa.snapshot import cut, render_output

    chars = effective(TruncationConfig, agent).semantic_unit_chars
    quoted = [
        '"' + render_output(cut(lines[i].units[j], head=chars, tail=0)).replace("\n", " ") + '"'
        for (i, j), ok in verdicts.items()
        if not ok
    ]
    if len(quoted) == 1:
        return f"Sentence {quoted[0]} is not grounded in the provided sources."
    return f"Sentences {', '.join(quoted)} are not grounded in the provided sources."


@cache
def _judges() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Return the decision-model and chat-LLM sentence judges, defined once per process.

    The model is passed per call (``decision_model=`` / ``llm=``): defining a
    judge per check would grow the per-function caches without bound.
    """
    # Lazy: the strategies import the agent runtime, which imports this module.
    from nooa import DecideStrategy, PredictStrategy, strategy

    @strategy(DecideStrategy())
    async def supported(sentence: str, sources: dict[str, Any]) -> bool:
        """Does the sources' content state everything this sentence says? Sentences
        about the request, the task or the writer are not supported."""
        ...

    @strategy(PredictStrategy())
    async def supported_by_chat(sentence: str, sources: dict[str, Any]) -> bool:
        """Does the sources' content state everything this sentence says? Sentences
        about the request, the task or the writer are not supported."""
        ...

    return supported, supported_by_chat


_SENTENCE_BREAK = re.compile(r"(?<=[.!?])(\s+)")
_LINE_PREFIX = re.compile(r"\s*(?:(?:[-*+\u2022]|\d+[.)])\s+)?")
_FENCE = re.compile(r"\s*(`{3,}|~{3,})")
_WORD = re.compile(r"\w")


def _is_text(unit: str) -> bool:
    """Return whether a unit has word characters; others (fences, rules, bullets) are layout."""
    return _WORD.search(unit) is not None


@dataclass
class _Line:
    """One line of text: layout prefix, sentence units, their separators, line ending.

    A fenced code block is one ``_Line`` with the whole block as its only unit.
    """

    prefix: str
    units: list[str]
    separators: list[str]  # separators[i] precedes units[i + 1]
    suffix: str


def _split_layout(text: str) -> list[_Line]:
    """Split text per line, then into sentences; layout is kept outside the units.

    A fenced code block, fences included, is a single unit and is never split.
    """
    lines: list[_Line] = []
    raws = text.splitlines(keepends=True)
    index = 0
    while index < len(raws):
        start = index
        index += 1
        opening = _FENCE.match(raws[start])
        if opening:
            # The block runs to its closing fence, or to the end of the text. As in
            # CommonMark, the closing fence repeats the opening character at least as
            # often and carries nothing else, so a shorter fence inside stays code.
            fence = opening.group(1)
            closing = re.compile(rf"\s*{re.escape(fence[0])}{{{len(fence)},}}\s*$")
            while index < len(raws) and not closing.match(raws[index]):
                index += 1
            index = min(index + 1, len(raws))
            block = "".join(raws[start:index])
            stripped = block.rstrip()
            indent = stripped[: len(stripped) - len(stripped.lstrip())]
            lines.append(_Line(indent, [stripped[len(indent) :]], [], block[len(stripped) :]))
            continue
        raw = raws[start]
        body = raw.rstrip("\r\n")
        ending = raw[len(body) :]
        stripped = body.rstrip()
        trailing = body[len(stripped) :] + ending
        prefix = _LINE_PREFIX.match(stripped).group(0)  # type: ignore[union-attr]
        rest = stripped[len(prefix) :]
        parts = _SENTENCE_BREAK.split(rest) if rest else []
        lines.append(_Line(prefix, parts[0::2], parts[1::2], trailing))
    return lines


def _rebuild_layout(text: str, lines: list[_Line], verdicts: dict[tuple[int, int], bool]) -> str:
    """Rebuild text without unsupported units, keeping the original separators.

    Layout units (no word characters) are kept. A line whose judged units are
    all removed is dropped with its prefix, layout units and ending; a blank
    line left at the start, at the end or next to another blank line by a
    removal is dropped as well. Spaces left before a line ending by removing
    the line's last unit are stripped.
    """
    out: list[str] = []
    removed = False  # a line was dropped since the last emitted line
    for line_index, line in enumerate(lines):
        if not line.units:
            if removed and (not out or out[-1].strip() == ""):
                continue
            out.append(line.prefix + line.suffix)
            removed = False
            continue
        judged = [i for i, unit in enumerate(line.units) if (line_index, i) in verdicts]
        if judged and not any(verdicts[line_index, i] for i in judged):
            removed = True
            continue
        kept = [i for i in range(len(line.units)) if verdicts.get((line_index, i), True)]
        body = line.units[kept[0]]
        for current in kept[1:]:
            body += line.separators[current - 1] + line.units[current]
        suffix = line.suffix
        if kept[-1] != len(line.units) - 1:
            suffix = suffix.lstrip(" \t")
        out.append(line.prefix + body + suffix)
        removed = False
    while removed and out and out[-1].strip() == "":
        out.pop()
    result = "".join(out)
    if not text.endswith(("\n", "\r")):
        result = result.rstrip("\r\n")
        if removed:
            result = result.rstrip(" \t")
    return result


_NESTED_SEMANTIC = (
    "SemanticType return annotations must be T or Optional[T], not containers "
    "or other unions. Use a SemanticType with container fields instead."
)


def _return_semantic_type(annotation: Any) -> type[SemanticType] | None:
    """Return the SemanticType a return annotation is, or None if it contains none.

    Unwraps ``type`` aliases (generic ones too), ``Annotated`` and ``Optional``
    in any order and nesting. A semantic type anywhere else (in a container or
    another union, also through an alias) raises ``TypeError``.
    """
    return _find_semantic(annotation, {}, frozenset(), top=True)


def _find_semantic(
    annotation: Any, env: dict[Any, tuple[Any, Any]], seen: frozenset[Any], *, top: bool
) -> type[SemanticType] | None:
    """Walk ``annotation``; ``env`` binds the type parameters of the aliases entered.

    ``top`` says whether the annotation is still in return position (only
    aliases, ``Annotated`` and ``Optional`` above it); ``seen`` stops
    recursive aliases.
    """
    if isinstance(annotation, TypeVar) and annotation in env:
        bound, outer = env[annotation]
        return _find_semantic(bound, outer, seen, top=top)
    if isinstance(annotation, (list, tuple)):  # Callable's parameter list
        for item in annotation:
            _find_semantic(item, env, seen, top=False)
        return None
    if isinstance(annotation, TypeAliasType):
        if annotation in seen:
            return None
        return _find_semantic(annotation.__value__, {}, seen | {annotation}, top=top)
    origin, args = get_origin(annotation), get_args(annotation)
    if isinstance(origin, TypeAliasType):
        if origin in seen:
            return None
        params = origin.__type_params__
        if len(params) == len(args) and all(isinstance(p, TypeVar) for p in params):
            bound = {param: (arg, env) for param, arg in zip(params, args, strict=True)}
            return _find_semantic(origin.__value__, bound, seen | {origin}, top=top)
        # Variadic parameters: bind nothing, but still reject a semantic argument.
        _find_semantic(list(args), env, seen, top=False)
        return _find_semantic(origin.__value__, {}, seen | {origin}, top=top)
    if origin is Annotated:
        return _find_semantic(args[0], env, seen, top=top)
    if top and origin in (Union, types.UnionType):
        rest = [arg for arg in args if arg is not type(None)]
        if len(args) == 2 and len(rest) == 1:
            return _find_semantic(rest[0], env, seen, top=True)
    if isinstance(annotation, type) and issubclass(annotation, SemanticType):
        if top:
            return annotation
        raise TypeError(_NESTED_SEMANTIC)
    for arg in args:
        if _find_semantic(arg, env, seen, top=False) is not None:
            raise TypeError(_NESTED_SEMANTIC)
    return None


def _return_annotation(func: Any) -> Any:
    """Resolve only ``func``'s return annotation; NameError etc. if it cannot be resolved.

    Other annotations are not evaluated, so an unresolvable parameter type
    cannot hide the return type.
    """
    annotations = getattr(func, "__annotations__", None) or {}
    if "return" not in annotations:
        return None

    def stub() -> None: ...

    stub.__annotations__ = {"return": annotations["return"]}
    stub.__type_params__ = getattr(func, "__type_params__", ())
    return get_type_hints(stub, globalns=getattr(func, "__globals__", {}), include_extras=True).get(
        "return"
    )


def require_semantic_support(strategy: Any, method: Any, *, at_call: bool = False) -> None:
    """Raise ``SemanticCheckConfigError`` if ``strategy`` would skip ``method``'s semantic check.

    The semantic check runs only in strategies that finish results through the
    postconditions (``GenerationStrategy.runs_postconditions``: CodeAct, both
    variants, and Predict). Called where a method meets its strategy: when it
    is decorated, and again when a call resolves its strategy (a default or a
    call-site strategy; ``at_call=True``). Only the return annotation is
    resolved. One that cannot be resolved yet (a forward reference) is left to
    the call-time check, which fails closed: it raises
    ``SemanticCheckConfigError``, since the type might be semantic. A malformed
    semantic annotation such as ``list[T]`` raises ``TypeError``.
    """
    if strategy is None or getattr(strategy, "runs_postconditions", False):
        return
    func = inspect.unwrap(getattr(method, "__func__", method))
    try:
        return_type = _return_annotation(func)
    except Exception as exc:
        if not at_call:
            return
        raise SemanticCheckConfigError(
            f"'{getattr(func, '__qualname__', func)}': the return annotation cannot be "
            f"resolved, so {type(strategy).__name__}, which never runs postconditions, "
            "cannot tell whether it skips a semantic check."
        ) from exc
    # A malformed semantic annotation (``list[T]``) raises TypeError here,
    # before any call could skip its check.
    semantic_type = _return_semantic_type(return_type)
    if semantic_type is None:
        return
    raise SemanticCheckConfigError(
        f"'{getattr(func, '__qualname__', func)}' returns the semantic type "
        f"{semantic_type.__name__}, but {type(strategy).__name__} never runs postconditions, "
        "so its semantic check would never run. Use CodeActStrategy, CodeActV2 or "
        "PredictStrategy, or a return type that is not a SemanticType."
    )


@cache
def _annotations(method: Any) -> dict[str, Any]:
    return get_type_hints(inspect.unwrap(method), include_extras=True)


# Key by method, not annotation: Annotated metadata may contain unhashable
# dictionaries (including on ordinary non-semantic return annotations).
class _Unchecked:
    pass


_UNCHECKED = _Unchecked()
_semantic_types: dict[Any, type[SemanticType] | None] = {}


def _semantic_type_of(method: Any, return_type: Any) -> type[SemanticType] | None:
    """Return the method's semantic return type, cached per method; TypeError if malformed."""
    semantic_type = _semantic_types.get(method, _UNCHECKED) if method is not None else _UNCHECKED
    if isinstance(semantic_type, _Unchecked):
        semantic_type = _return_semantic_type(return_type)
        if method is not None:
            _semantic_types[method] = semantic_type
    return semantic_type


async def check_return_type(agent: Any, result: Any, call: Any) -> Any:
    """Check a T or Optional[T] semantic return type; propagate its replacement.

    A missing semantic type or None result accepts immediately. Nested semantic
    annotations are configuration errors and raise TypeError on the first call.
    A check that runs is stored as one ``SemanticCheckRecord``; its exception
    is re-raised unchanged. What the check prints is held until it decides:
    forwarded on accept, repair or a ``SemanticCheckConfigError``, else dropped.
    """
    prepared = _prepare(agent, result, call)
    if prepared is None:
        return None
    # What the check prints may show the rejected content: hold it, release
    # it on accept or repair (and for a config error), drop it otherwise.
    held = _HeldOutput()
    try:
        held.__enter__()
        try:
            replacement = await _run_check(agent, result, call, *prepared)
        finally:
            held.__exit__(None, None, None)
    except SemanticCheckConfigError:
        held.release()
        raise
    except BaseException:
        held.drop()
        raise
    held.release()
    return replacement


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
    semantic_type = _semantic_type_of(method, call.return_type)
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
        rejected = isinstance(exc, InvariantError)
        _record(
            agent, call.method_name, semantic_type, "rejected" if rejected else "error", str(exc)
        )
        raise
    _record(
        agent, call.method_name, semantic_type, "accepted" if replacement is None else "repaired"
    )
    return replacement


def _record(
    agent: Any,
    method_name: str,
    semantic_type: type[SemanticType],
    outcome: Literal["accepted", "repaired", "rejected", "error"],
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


class _HeldStream:
    """A stdout or stderr stand-in that appends to its ``_HeldOutput``."""

    def __init__(self, held: _HeldOutput, name: str):
        self._held, self._name = held, name

    def write(self, data: str) -> int:
        self._held.hold(self._name, data)
        return len(data)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        pass


class _HeldOutput:
    """The stdout/stderr one ``checked`` call writes, held until its check decides.

    While entered, writes through ``sys.stdout``/``sys.stderr`` in this context
    (and tasks or threads that copy it) are held in order. ``release`` forwards
    them to where they would have gone (a CodeAct cell's capture, or the
    terminal); ``drop`` discards them. Uses the runtime's context-variable
    streams, so concurrent calls and cells stay separate.

    The hold is bounded like a cell's capture (``TruncationConfig.capture``
    ``max_stdout``/``max_stderr`` and ``tail``, in force when entered): per
    stream it keeps the head in order with the other stream's writes, and a
    rolling tail of the rest. Under a capture that is file-backed (as
    ``nooa.runtime.actor._make_capture_stream`` decides: ``overflow_files``
    and ``capture.file_backed``), the rest also goes to an overflow file in
    the capture's folder, and ``release`` forwards all of it from there, so
    the capture (and its own overflow file) gets the whole output. Without
    that file (no capture, not file-backed, no room in the folder, or the
    rest is longer than one file) ``release`` emits the rest behind
    ``render_output``'s cut line, which says nothing keeps the cut part.
    The hold's own file is deleted on release and on drop.
    """

    # The cut line's note when no file keeps a held stream's cut part.
    CUT_NOTE: ClassVar[str] = "Cut before capture; no file has it."

    def __init__(self) -> None:
        self.chunks: list[tuple[str, str]] = []
        self._tokens: list[tuple[Any, Any]] = []
        self._limits: dict[str, int] = {}  # set on the first enter; re-entering keeps them
        self._room: dict[str, int] = {}  # head chars each stream may still hold in order
        self._rest: dict[str, Any] = {}  # a stream's writes past its head: a TextStream
        self._folders: dict[str, Any] = {}  # the OverflowDir a stream's rest spills to

    def __enter__(self) -> _HeldOutput:
        # Lazy: the runtime imports this module.
        import sys

        from nooa.config import TruncationConfig, effective
        from nooa.runtime.actor import _stderr_buffer_var, _stdout_buffer_var
        from nooa.runtime.stream_wrappers import ContextVarStream

        variables = ((_stdout_buffer_var, "stdout"), (_stderr_buffer_var, "stderr"))
        if not self._limits:
            config = effective(TruncationConfig)
            capture = config.capture
            self._limits = {"stdout": capture.max_stdout, "stderr": capture.max_stderr}
            self._tail = capture.tail
            self._room = {
                name: limit - self._tail_of(limit) for name, limit in self._limits.items()
            }
            if config.overflow_files and capture.file_backed:
                self._folders = {
                    name: folder
                    for variable, name in variables
                    # Only a capture (a cell's, or an outer hold) bounds what the
                    # release forwards; the terminal gets the cut line.
                    if variable.get() is not None and (folder := _capture_folder()) is not None
                }
        if not isinstance(sys.stdout, ContextVarStream):
            sys.stdout = ContextVarStream(sys.stdout, _stdout_buffer_var, "stdout")
        if not isinstance(sys.stderr, ContextVarStream):
            sys.stderr = ContextVarStream(sys.stderr, _stderr_buffer_var, "stderr")
        for variable, name in variables:
            self._tokens.append((variable, variable.set(_HeldStream(self, name))))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for variable, token in reversed(self._tokens):
            variable.reset(token)
        self._tokens.clear()
        if exc_type is not None:
            # The body raised: its exception passes through unchanged, and so
            # does its output.
            self.release()

    def _tail_of(self, limit: int) -> int:
        """The tail chars of a stream with ``limit`` chars, split as the cell capture does."""
        return min(limit, self._tail if self._tail is not None else limit // 2)

    def hold(self, name: str, data: str) -> None:
        """Hold one write: in order while its stream's head has room, else in its rest."""
        room = self._room.get(name, 0)
        if room and name not in self._rest:
            self.chunks.append((name, data[:room]))
            self._room[name] = room - len(data[:room])
            data = data[room:]
        if not data:
            return
        rest = self._rest.get(name)
        if rest is None:
            from nooa.snapshot import TextStream

            rest = self._rest[name] = TextStream(
                unit="chars",
                head=0,
                tail=self._tail_of(self._limits.get(name, 0)),
                overflow=self._folders.get(name),
            )
        rest.write(data)

    def release(self) -> None:
        """Forward the held output, in order, to the streams in force now; cut streams last."""
        import sys

        from nooa.snapshot import Text, render_output

        chunks, self.chunks = self.chunks, []
        rests, self._rest = self._rest, {}
        try:
            ends: dict[str, str] = {}
            for name, data in chunks:
                (sys.stdout if name == "stdout" else sys.stderr).write(data)
                ends[name] = data
            for name, rest in rests.items():
                stream = sys.stdout if name == "stdout" else sys.stderr
                kept = rest.snapshot()
                if kept.complete:
                    # Past the head room but within the tail: nothing was cut.
                    stream.write(kept.head)
                    continue
                end = ends.get(name, "\n")
                forwarded = None if kept.full is None else _forward_file(kept.full.path, stream)
                if forwarded is not None:
                    count, end = forwarded
                    behind = kept.length - len(kept.tail)  # chars before the kept tail
                    if count >= behind:
                        # The file reached the tail (always, when the file is not cut).
                        stream.write(kept.tail[count - behind :])
                        continue
                    # The file is cut: what came after it up to the tail is gone.
                    kept = Text(
                        head="",
                        tail=kept.tail,
                        length=kept.length - count,
                        unit="chars",
                        reason="max_length",
                    )
                else:
                    kept = rest.close(delete=True)
                separator = "" if end.endswith("\n") else "\n"
                stream.write(separator + render_output(kept, note=self.CUT_NOTE))
        finally:
            for rest in rests.values():
                rest.close(delete=True)

    def drop(self) -> None:
        """Discard the held output, and delete its overflow files."""
        rests, self._rest = self._rest, {}
        self.chunks = []
        for rest in rests.values():
            rest.close(delete=True)


def _capture_folder() -> Any:
    """The overflow folder a file-backed cell capture uses: the session's, else the default."""
    from nooa.overflow import OverflowDir
    from nooa.runtime.context_vars import capture_overflow

    folder = capture_overflow.get()
    return folder if folder is not None else OverflowDir.default()


def _forward_file(path: str, stream: Any) -> tuple[int, str] | None:
    """Write the UTF-8 overflow file at ``path`` to ``stream`` in chunks.

    Returns the chars written and the last of them (``"\\n"`` when none), or
    None when the file cannot be read.
    """
    import codecs

    decoder = codecs.getincrementaldecoder("utf-8")(errors="surrogateescape")
    count, last = 0, "\n"
    try:
        file = open(path, "rb")  # noqa: SIM115 -- closed below; nothing written before it opens
    except OSError:
        return None
    with file:
        final = False
        while not final:
            chunk = file.read(1 << 16)
            final = not chunk
            if text := decoder.decode(chunk, final=final):
                stream.write(text)
                count, last = count + len(text), text[-1]
    return count, last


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

    The semantic return type is resolved before the body runs, so a bad
    annotation such as ``list[T]`` raises ``TypeError`` without side effects.
    A rejection raises ``SemanticRejection`` and any other check failure raises
    ``SemanticCheckError``; both carry only the method and type names, because
    the reason may quote untrusted content. The full reason is stored in the
    ``SemanticCheckRecord`` event. What the call and its check print to
    stdout/stderr is held until the check decides: forwarded unchanged when the result is accepted or
    repaired (or the body raises), dropped when the result is rejected or the
    check fails, since it may show the rejected content. ``SemanticCheckConfigError`` messages and
    exceptions from the tool body pass through unchanged and reach the model,
    so never interpolate tool content into them. A ``Source`` tool parameter is
    trusted only if the model does not write it; in CodeAct the model writes
    the call arguments. Sync methods and standalone functions are unsupported.
    An ``@checked`` override that calls an ``@checked`` ``super()`` method runs
    the check twice: once for the parent's result and once for its own. This
    decorator does not turn tools into generation methods, and does not add
    Pydantic structure validation to ordinary Python.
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
        # Resolve the semantic type before the body: a bad annotation fails
        # without side effects. Cached per function.
        return_type = _annotations(func).get("return")
        _semantic_type_of(func, return_type)
        # Hold what the call prints until its result is checked: a rejected
        # result's call may have printed the rejected content.
        held = _HeldOutput()
        with held:
            result = await func(self, *args, **kwargs)
        try:
            bound = signature.bind(self, *args, **kwargs)
            bound.apply_defaults()
            call = _CheckedCall(
                method=func,
                method_name=func.__name__,
                return_type=return_type,
                inputs={name: value for name, value in bound.arguments.items() if name != "self"},
            )
            prepared = _prepare(self, result, call)
        except BaseException:
            # The result is unchecked: drop its output (and the overflow file).
            held.drop()
            raise
        if prepared is None:
            held.release()
            return result
        semantic_type, ctx = prepared
        # Raise outside the except block so neither __cause__ nor __context__
        # carries the reason: some error renderers follow __context__ anyway.
        failure: Exception
        try:
            # The check's own output is held too (it may print the rejected
            # content), without the release on error of ``with held``.
            held.__enter__()
            try:
                replacement = await _run_check(self, result, call, semantic_type, ctx)
            finally:
                held.__exit__(None, None, None)
        except SemanticCheckConfigError:
            held.release()
            raise
        except InvariantError:
            failure = SemanticRejection(
                f"{call.method_name}: result rejected by {semantic_type.__name__}."
            )
        except Exception:
            failure = SemanticCheckError(
                f"{call.method_name}: semantic check failed in {semantic_type.__name__}"
            )
        except BaseException:
            # Cancelled (or interrupted) mid-check: nothing decided, so drop.
            held.drop()
            raise
        else:
            held.release()
            return result if replacement is None else replacement
        # Rejected (or the check failed): the call's output is dropped unread.
        held.drop()
        raise failure

    return wrapper  # type: ignore[return-value]
