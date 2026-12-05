# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Request and response types of the provider-independent LLM interface.

A request is the conversation as a list of turns in order: ``Instructions``
(what the agent tells the model), ``Input`` (what comes into the model) and
``Output`` (what the model produced), plus an optional ``CacheBoundary`` hint.
An ``Output`` from an ``LLMResponse`` goes back into the history unchanged.

All models are immutable: sequence fields are tuples (lists are accepted and
converted). ``native`` fields hold provider data that only the adapter which
produced it reads; NOOA code never reads or writes them.

``Output`` round-trips through JSON, and so do turns that hold only text. Turns
that contain ``nooa.media`` objects (``Image``, ``Audio``, ``Video``, ``File``)
are not JSON-serializable: dumping them raises an error.
"""

from __future__ import annotations

import inspect
import typing
from collections.abc import Callable
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from nooa._immutable_json import NativeJSON
from nooa.media import Audio, File, Image, Video

__all__ = [
    "CacheBoundary",
    "Content",
    "FinishReason",
    "Input",
    "Instructions",
    "LLMRequest",
    "LLMResponse",
    "LLMUsage",
    "Output",
    "OutputPart",
    "Reasoning",
    "Text",
    "Tool",
    "ToolCall",
    "ToolChoice",
    "ToolResult",
    "Turn",
]

_FROZEN = ConfigDict(frozen=True, extra="forbid")
_FROZEN_MEDIA = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

Content = str | Image | Audio | Video | File
"""One piece of input content; ``File`` covers PDFs and other documents."""


# ---- Request ----


class Instructions(BaseModel):
    """What the agent tells the model to do; may appear anywhere in the turns."""

    model_config = _FROZEN

    kind: Literal["instructions"] = "instructions"
    text: str


class ToolResult(BaseModel):
    """The result of one tool call, matched to it by ``tool_call_id``.

    ``content`` is a string or a tuple of content pieces (a list is accepted).
    A result that contains ``nooa.media`` objects is not JSON-serializable.
    """

    model_config = _FROZEN_MEDIA

    kind: Literal["tool_result"] = "tool_result"
    tool_call_id: str = Field(min_length=1)
    content: str | tuple[Content, ...]


class Input(BaseModel):
    """What comes into the model: from the user, the environment or tools.

    ``parts`` is a tuple (a list is accepted). An ``Input`` that contains
    ``nooa.media`` objects is not JSON-serializable; one with only text is.
    """

    model_config = _FROZEN_MEDIA

    kind: Literal["input"] = "input"
    parts: tuple[Content | ToolResult, ...]


class CacheBoundary(BaseModel):
    """Marks the end of the stable prefix of the turns (a hint only)."""

    model_config = _FROZEN

    kind: Literal["cache_boundary"] = "cache_boundary"


class Tool(BaseModel):
    """A tool the model may call: its name, description and argument types.

    ``parameters_model`` describes the arguments; each adapter turns it into
    its own schema format. Use ``Tool.from_callable(fn)`` to build it from a
    function's signature.

    ``LLMRequest`` rejects the names ``auto``, ``required`` and ``none``
    (they are ``tool_choice`` values); each adapter checks that a name fits
    its provider's format. A ``Tool`` is not JSON-serializable:
    ``parameters_model`` is a class.
    """

    model_config = _FROZEN

    name: str = Field(min_length=1)
    description: str
    parameters_model: type[BaseModel]

    @classmethod
    def from_callable(
        cls,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        parameters_model: type[BaseModel] | None = None,
    ) -> Tool:
        """Build a tool from ``fn``.

        The name defaults to ``fn.__name__`` and the description to its
        docstring. Without ``parameters_model``, the argument model is built
        from the signature: each parameter becomes a field with its annotation
        (``str`` when unannotated) and its default (required when it has none).
        ``self`` and ``cls`` are skipped; ``*args`` and ``**kwargs`` are rejected.
        An annotation that can't be resolved raises ``TypeError`` naming the
        tool and the parameter.
        """
        tool_name = name or getattr(fn, "__name__", "")
        if description is None:
            doc = inspect.getdoc(fn)
            description = doc if doc else f"Call the {tool_name} function"
        if parameters_model is None:
            parameters_model = _parameters_model(fn, tool_name)
        return cls(name=tool_name, description=description, parameters_model=parameters_model)


def _parameters_model(fn: Callable[..., Any], tool_name: str) -> type[BaseModel]:
    """Build a Pydantic model of ``fn``'s parameters."""
    signature = inspect.signature(fn)
    try:
        hints = typing.get_type_hints(fn, include_extras=True)
    except Exception:  # some annotation doesn't resolve: find which one below
        hints = None
    fields: dict[str, Any] = {}
    for param_name, param in signature.parameters.items():
        if param_name in ("self", "cls"):
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError(
                f"Tool {tool_name!r}: parameter {param_name!r} is *args or **kwargs; "
                "pass parameters_model to describe its arguments"
            )
        if hints is not None:
            annotation = hints.get(param_name, param.annotation)
        else:
            annotation = _resolve_annotation(fn, tool_name, param_name, param.annotation)
        if annotation is inspect.Parameter.empty:
            annotation = str
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[param_name] = (annotation, default)
    model = create_model(f"{tool_name}_params", **fields)
    if not model.__pydantic_complete__:
        unresolved = [name for name, field in model.model_fields.items() if _is_unresolved(field)]
        where = f"parameter {unresolved[0]!r}" if unresolved else "a parameter"
        raise TypeError(f"Tool {tool_name!r}: the annotation of {where} can't be resolved")
    return model


def _resolve_annotation(
    fn: Callable[..., Any], tool_name: str, param_name: str, annotation: Any
) -> Any:
    """Resolve one parameter annotation in ``fn``'s module, or raise ``TypeError``."""
    if not isinstance(annotation, str):
        return annotation
    holder = _AnnotationHolder({param_name: annotation})
    globalns = getattr(inspect.unwrap(fn), "__globals__", {})
    try:
        return typing.get_type_hints(holder, globalns=globalns, include_extras=True)[param_name]
    except Exception as exc:
        raise TypeError(
            f"Tool {tool_name!r}: the annotation {annotation!r} of parameter "
            f"{param_name!r} can't be resolved ({exc})"
        ) from exc


class _AnnotationHolder:
    """Carries one annotation so ``typing.get_type_hints`` can resolve it alone."""

    def __init__(self, annotations: dict[str, Any]) -> None:
        self.__annotations__ = annotations


def _is_unresolved(field: Any) -> bool:
    return isinstance(field.annotation, (str, typing.ForwardRef))


# ---- Output (what the model produced) ----


class Text(BaseModel):
    """Visible text the model wrote."""

    model_config = _FROZEN

    kind: Literal["text"] = "text"
    text: str
    native: NativeJSON | None = Field(default=None, repr=False)


class ToolCall(BaseModel):
    """A tool call exactly as the model wrote it."""

    model_config = _FROZEN

    kind: Literal["tool_call"] = "tool_call"
    id: str = Field(min_length=1, description="Identifier that the matching ToolResult uses")
    name: str = Field(min_length=1, description="Name of the tool the model called")
    arguments: str = Field(description="Arguments as JSON, exactly as the model wrote them")
    native: NativeJSON | None = Field(default=None, repr=False)


class Reasoning(BaseModel):
    """The model's reasoning: a readable summary (may be empty) and provider data."""

    model_config = _FROZEN

    kind: Literal["reasoning"] = "reasoning"
    text: str = ""
    native: NativeJSON | None = Field(default=None, repr=False)


OutputPart = Annotated[Text | ToolCall | Reasoning, Field(discriminator="kind")]


class Output(BaseModel):
    """One model turn; goes back into the history unchanged.

    ``replay_scope`` is an opaque tag the adapter sets to say which adapter
    and model produced the ``native`` data in ``parts``. NOOA code compares it
    for equality only (to leave out ``native`` data when another adapter or
    model reads the history) and never interprets it.
    """

    model_config = _FROZEN

    kind: Literal["output"] = "output"
    parts: tuple[OutputPart, ...]
    replay_scope: str | None = None


Turn = Annotated[Instructions | Input | Output | CacheBoundary, Field(discriminator="kind")]
ToolChoice = Literal["auto", "required", "none"] | str
"""``auto``: the model may call a tool; ``required``: it must; ``none``: it must
not; any other string: it must call the tool with that name."""
_TOOL_CHOICE_VALUES = ("auto", "required", "none")


class LLMRequest(BaseModel):
    """The conversation so far and the tools the model may use.

    Model, address, key and model settings (sampling, reasoning level, reply
    ceiling) are never part of a request; they belong to the loaded LLM.
    """

    model_config = _FROZEN_MEDIA

    turns: tuple[Turn, ...]
    tools: tuple[Tool, ...] = ()
    tool_choice: ToolChoice = "auto"
    output_type: type[BaseModel] | None = None

    @model_validator(mode="after")
    def _check_tools(self) -> LLMRequest:
        names = [tool.name for tool in self.tools]
        reserved = sorted({name for name in names if name in _TOOL_CHOICE_VALUES})
        if reserved:
            raise ValueError(
                f"tool names {', '.join(reserved)} are reserved: "
                "'auto', 'required' and 'none' are tool_choice values"
            )
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"tool names must be unique, repeated: {', '.join(duplicates)}")
        if self.tool_choice == "required" and not self.tools:
            raise ValueError("tool_choice='required' needs at least one tool")
        if self.tool_choice not in _TOOL_CHOICE_VALUES and self.tool_choice not in names:
            raise ValueError(
                f"tool_choice {self.tool_choice!r} is not 'auto', 'required', 'none' "
                "or the name of a tool in tools"
            )
        return self


# ---- Response ----

FinishReason = Literal["stop", "tool_calls", "length", "error"]


class LLMUsage(BaseModel):
    """Token counts and cost of one response; ``cost_usd`` is 0 when unknown."""

    model_config = _FROZEN

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    cache_write_input_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)


class LLMResponse(BaseModel):
    """What one model call returned.

    Append ``output`` to the history for the next request. ``parsed`` is set
    when the request gave an ``output_type`` and the reply is the answer
    (``None`` when the reply calls tools instead); ``raw_response`` is the
    provider's own response, for tracing and the adapters. Both are live
    objects: they are left out of dumps and ``repr``.
    """

    model_config = _FROZEN_MEDIA

    output: Output
    parsed: Any = Field(default=None, exclude=True, repr=False)
    raw_response: Any = Field(default=None, exclude=True, repr=False)
    finish_reason: FinishReason
    usage: LLMUsage | None = None
    model_name: str
