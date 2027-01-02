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
are not JSON-serializable: dumping them raises an error. That includes an
``Output`` with media the model produced.
"""

from __future__ import annotations

import functools
import inspect
import sys
import typing
from collections.abc import Callable
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    create_model,
    model_validator,
)

from nooa._immutable_json import NativeJSON
from nooa.media import Audio, File, Image, Video

__all__ = [
    "CacheBoundary",
    "Content",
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

    A name is 1 to 64 letters, digits, ``_`` or ``-`` and starts with a letter
    or ``_``: the rule every adapter accepts, so the same tools keep working after a switch to another model.
    ``Tool`` checks it. Tool names in one request must be unique.
    ``parameters_model`` must describe an object of named arguments (a
    ``RootModel`` of a list, for example, is rejected). A ``Tool`` is not
    JSON-serializable: ``parameters_model`` is a class.
    """

    model_config = _FROZEN

    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")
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
        ``self`` and ``cls`` are skipped; ``*args``, ``**kwargs`` and a parameter
        named ``model_config`` (reserved by Pydantic) are rejected. A class's
        parameters are those of its constructor.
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

    @model_validator(mode="after")
    def _check_parameters_object(self) -> Tool:
        if not _describes_object(self.parameters_model.model_json_schema()):
            raise ValueError(
                f"tool {self.name!r}: parameters_model must describe an object of named arguments"
            )
        return self


def _describes_object(schema: dict[str, Any]) -> bool:
    """Whether a JSON schema's top level is an object (following a top-level ``$ref``)."""
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        target = schema.get("$defs", {}).get(ref.removeprefix("#/$defs/"))
        return isinstance(target, dict) and target.get("type") == "object"
    return schema.get("type") == "object"


def _parameters_model(fn: Callable[..., Any], tool_name: str) -> type[BaseModel]:
    """Build a Pydantic model of ``fn``'s parameters."""
    signature = inspect.signature(fn)
    hints: dict[str, Any] | None = None
    if not isinstance(fn, type):
        # A class's own hints are its attributes, not the parameters of the
        # constructor that supplies its signature: resolve those one by one.
        try:
            hints = typing.get_type_hints(fn, include_extras=True)
        except Exception:  # some annotation doesn't resolve: find which one below
            hints = None
    fields: dict[str, Any] = {}
    for param_name, param in signature.parameters.items():
        if param_name in ("self", "cls"):
            continue
        if param_name.startswith("_"):
            raise TypeError(
                f"Tool {tool_name!r}: parameter {param_name!r} starts with an underscore, "
                "which a Pydantic model can't hold as a field; rename it or pass parameters_model"
            )
        if param_name == "model_config":
            raise TypeError(
                f"Tool {tool_name!r}: parameter 'model_config' is reserved by Pydantic and "
                "can't be a field; rename it or pass parameters_model"
            )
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
    globalns = _globals_of(fn)
    try:
        return typing.get_type_hints(holder, globalns=globalns, include_extras=True)[param_name]
    except Exception as exc:
        raise TypeError(
            f"Tool {tool_name!r}: the annotation {annotation!r} of parameter "
            f"{param_name!r} can't be resolved ({exc})"
        ) from exc


def _globals_of(fn: Callable[..., Any]) -> dict[str, Any]:
    """Return the module namespace of the function behind ``fn``.

    Follows decorators (``__wrapped__``), ``functools.partial`` and callable
    instances (their class's ``__call__``).
    """
    for _ in range(8):  # a bounded walk: wrappers can nest but not loop forever
        fn = inspect.unwrap(fn)
        if isinstance(fn, functools.partial):
            fn = fn.func
        elif isinstance(fn, type):
            return getattr(sys.modules.get(fn.__module__), "__dict__", {})
        elif hasattr(fn, "__globals__"):
            break
        else:
            fn = type(fn).__call__
    return getattr(fn, "__globals__", {})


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


_MEDIA_OUTPUT_TAGS: tuple[tuple[type, str], ...] = (
    (Image, "image"),
    (Audio, "audio"),
    (Video, "video"),
)


def _output_part_tag(value: Any) -> str | None:
    """The discriminator of an output part: its ``kind``, or the media class."""
    if isinstance(value, dict):
        return value.get("kind")
    for media_type, tag in _MEDIA_OUTPUT_TAGS:
        if isinstance(value, media_type):
            return tag
    return getattr(value, "kind", None)


OutputPart = Annotated[
    Annotated[Text, Tag("text")]
    | Annotated[ToolCall, Tag("tool_call")]
    | Annotated[Reasoning, Tag("reasoning")]
    | Annotated[Image, Tag("image")]
    | Annotated[Audio, Tag("audio")]
    | Annotated[Video, Tag("video")],
    Discriminator(_output_part_tag),
]
"""One part of an ``Output``: text, a tool call, reasoning, or media the model
produced (``Image``, ``Audio``, ``Video``)."""


class Output(BaseModel):
    """One model turn; goes back into the history unchanged.

    ``parts`` are in order. Media parts (``Image``, ``Audio``, ``Video``) are
    media the model produced; they carry no provider data, and an ``Output``
    that holds them is not JSON-serializable.

    ``replay_scope`` is an opaque tag the ``LLM`` class sets to say which
    adapter, endpoint and model produced the ``native`` data and the media
    in ``parts``. NOOA code compares it for equality only (to leave out
    ``native`` data and media when another adapter or model reads the
    history) and never interprets it.
    """

    model_config = _FROZEN_MEDIA

    kind: Literal["output"] = "output"
    parts: tuple[OutputPart, ...]
    replay_scope: str | None = None


Turn = Annotated[Instructions | Input | Output | CacheBoundary, Field(discriminator="kind")]


class LLMRequest(BaseModel):
    """The conversation so far and the tools the model may use.

    With tools and ``tool_use="may"`` (the default), the model may call one of
    them or answer directly. With ``tool_use="must_not"`` the model uses no
    tool at all, including built-in tools an adapter setting turns on: the
    tools stay in the request, so the prompt prefix and its cache stay the
    same, but the model must answer without calling one; ``must_not`` without
    tools is allowed. Model,
    address, key and model settings (sampling, reasoning level, reply ceiling)
    are never part of a request; they belong to the loaded LLM.

    ``cache_key`` names the conversation the request belongs to, so that its
    requests share the provider's prompt cache: an adapter whose API takes a
    cache key sends it, else it ignores it. The same conversation sends the
    same key, also after it is reloaded; ``None`` leaves the key to the
    adapter's setting or its own random key.
    """

    model_config = _FROZEN_MEDIA

    turns: tuple[Turn, ...]
    tools: tuple[Tool, ...] = ()
    tool_use: Literal["may", "must_not"] = "may"
    output_type: type[BaseModel] | None = None
    cache_key: str | None = Field(default=None, min_length=1)
    # Exact visible prefix expected in history. Never infer continuation from role alone.
    assistant_prefill: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _check_tools(self) -> LLMRequest:
        names = [tool.name for tool in self.tools]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"tool names must be unique, repeated: {', '.join(duplicates)}")
        return self


# ---- Response ----


class LLMUsage(BaseModel):
    """Token counts and cost of one response.

    Counting rule, the same for every adapter: ``input_tokens`` counts all
    input, cached and cache-written tokens included, so
    ``cached_input_tokens + cache_write_input_tokens <= input_tokens``.
    ``output_tokens`` counts all output, reasoning included, so
    ``reasoning_tokens <= output_tokens``.

    A count is ``None`` when the provider did not report it; ``0`` means it
    really was zero, never "not reported". The counting rule holds among the
    known counts. It is not enforced; ``LLM`` logs a warning (once per
    ``LLM``) when a reply breaks it and keeps the counts as reported. A total over several responses is unknown (``None``) as
    soon as one part is, the same as for ``cost_usd``.

    ``cost_usd`` is the cost in USD the provider (or the adapter's library)
    reported for the call, and ``None`` when it is unknown; ``0.0`` means the
    call really cost nothing, never "unknown". A total over several
    responses is unknown (``None``) as soon as one part is: a sum of only the
    known costs would look complete.
    """

    model_config = _FROZEN

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    cache_write_input_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)


class LLMResponse(BaseModel):
    """What one model call returned.

    Append ``output`` to the history for the next request; the tool calls
    the model made are its ``ToolCall`` parts. A response is always a complete
    reply: a reply cut off at its ceiling raises ``OutputLimit`` and a refused
    one ``Refused``, each with the partial response. ``parsed`` is set
    when the request gave an ``output_type`` and the reply is the answer
    (``None`` when the reply calls tools instead); ``raw_response`` is the
    provider's own response, for tracing and the adapters. Both are live
    objects: they are left out of dumps and ``repr``.
    """

    model_config = _FROZEN_MEDIA

    output: Output
    parsed: Any = Field(default=None, exclude=True, repr=False)
    raw_response: Any = Field(default=None, exclude=True, repr=False)
    usage: LLMUsage | None = None
    model_name: str
