# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider-independent values returned by :mod:`nooa.unifiedllm` and the stored assistant turn.

The stored assistant turn (``LLMResponse``, an event) holds the parts of
``nooa.llm``: ``Text``, ``ToolCall`` and ``Reasoning``. ``AssistantText`` and
``AssistantReasoning`` are their older names.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from functools import cached_property
from typing import Annotated, Any, ClassVar, Literal, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from nooa._immutable_json import freeze, json_containers
from nooa.agentdoc import spec
from nooa.context_blocks.events import EventBase
from nooa.context_blocks.roles import Role
from nooa.llm import types as llm
from nooa.llm.types import Output, Reasoning, Text, ToolCall
from nooa.snapshot import capture, object_like

_logger = logging.getLogger(__name__)

# Provider stop reasons meaning the provider refused or filtered the request.
# LiteLLM reports Anthropic's ``refusal`` stop reason as ``content_filter``.
REFUSAL_FINISH_REASONS = frozenset({"content_filter", "refusal"})


class CacheBoundary(BaseModel):
    """End the stable prefix in a UnifiedLLM message list.

    Renderers and middleware pass this object through unchanged. UnifiedLLM
    consumes it after projecting assistant turns, so provider-specific expansion
    cannot move the boundary. It is never sent to a model. The read-only mapping
    is its public JSON view for integrations such as NeMo Relay, not a second
    input format: direct callers should pass CacheBoundary(). Like LLMResponse,
    it is a Pydantic model so SDK utilities can read it without special handling.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["metadata"] = "metadata"
    nooa_cache_boundary: Literal[True] = True

    def __getitem__(self, key: str) -> Any:
        if key not in type(self).model_fields:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self):
        return iter(type(self).model_fields)

    def __len__(self) -> int:
        return len(type(self).model_fields)

    get = Mapping.get
    keys = Mapping.keys
    items = Mapping.items
    values = Mapping.values
    __contains__ = Mapping.__contains__

    def public_message(self) -> dict[str, Any]:
        return self.model_dump()

    def render_message(self, content, tool_calls, *, reasoning):
        return self


class _PublicToolCall(Protocol):
    id: str
    name: str

    @property
    def arguments(self) -> str | dict[str, Any]: ...


def assistant_message(
    content: str | None,
    *,
    tool_calls: Iterable[_PublicToolCall] = (),
    reasoning: str | None = None,
) -> dict[str, Any]:
    """Build the public assistant shape used for rendering and JSON integrations.

    Only public values enter this projection; native state is never inspected.
    Captured JSON arguments stay byte-for-byte intact, while synthetic calls
    may supply dictionaries. Absent text consistently projects as an empty string.
    """
    message: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if reasoning:
        message["reasoning_content"] = reasoning
    calls = [
        {
            "id": call.id,
            "type": "function",
            "function": {
                "name": call.name,
                "arguments": json.dumps(call.arguments)
                if isinstance(call.arguments, dict)
                else call.arguments,
            },
        }
        for call in tool_calls
    ]
    if calls:
        message["tool_calls"] = calls
    return message


# TODO(remove-unifiedllm): only the old stack and its tests use these two names.
AssistantText = Text
"""The stored name of ``nooa.llm.Text`` (kept until the old client is removed)."""

AssistantReasoning = Reasoning
"""The stored name of ``nooa.llm.Reasoning`` (kept until the old client is removed)."""

AssistantPart = Annotated[Text | ToolCall | Reasoning, Field(discriminator="kind")]
"""One part of a stored assistant turn: ``Text``, ``ToolCall`` or ``Reasoning`` of ``nooa.llm``.

Media the model produced (``Image``, ``Audio``, ``Video`` output parts) is not
stored in the turn; see ``LLMResponse.from_response``."""


def lenient_tool_call(value: Any) -> ToolCall:
    """A ``ToolCall`` from ``value`` (a mapping or a ``ToolCall``), also with an empty id or name.

    ``nooa.llm.ToolCall`` needs a non-empty id and name, but some providers
    reply with calls without an id, and stored sessions may hold such calls.
    They are kept as they are (built without validation, so the event still
    loads); ``LLMResponse.output`` gives them an id and a name before they go
    back to a model.
    """
    if isinstance(value, ToolCall):
        return value
    if isinstance(value, BaseModel):
        value = value.model_dump()
    try:
        return ToolCall.model_validate(value)
    except ValidationError:
        if not isinstance(value, Mapping):
            raise
        fields = {key: value.get(key) for key in ("id", "name", "arguments")}
        extra = set(value) - {"kind", "id", "name", "arguments", "native"}
        if extra or not all(isinstance(field, str) for field in fields.values()):
            raise
        if value.get("kind", "tool_call") != "tool_call":
            raise
        if fields["id"] and fields["name"]:
            raise  # the id and name are fine, so something else is wrong
        # Validate the rest with placeholders, then keep the stored id and name.
        checked = ToolCall.model_validate({**value, "id": "x", "name": "x"})
        return ToolCall.model_construct(
            kind="tool_call",
            id=fields["id"],
            name=fields["name"],
            arguments=checked.arguments,
            native=checked.native,
        )


def _stored_part(part: Any) -> Any:
    """A stored part as a ``nooa.llm`` part; tool calls may have an empty id or name."""
    if isinstance(part, Mapping) and part.get("kind") == "tool_call":
        return lenient_tool_call(part)
    return part


class LLMUsage(BaseModel):
    """Normalized usage reported for one successful LLM response.

    A token count is ``None`` when the provider did not report it (``0`` means
    it really was zero), as in ``nooa.llm.LLMUsage``; a total with an unknown
    part is unknown too.
    """

    input_tokens: int | None = Field(
        default=0, description="Total input tokens reported by the provider; None: not reported"
    )
    output_tokens: int | None = Field(
        default=0, description="Total output tokens reported by the provider; None: not reported"
    )
    cached_input_tokens: int | None = Field(
        default=0,
        description="Input tokens read from the provider's prompt cache; None: not reported",
    )
    cache_write_input_tokens: int | None = Field(
        default=0,
        description="Input tokens written to the provider's prompt cache; None: not reported",
    )
    reasoning_tokens: int | None = Field(
        default=0,
        description="Output tokens attributed to reasoning by the provider; None: not reported",
    )
    total_tokens: int | None = Field(
        default=0,
        description=(
            "Total input and output tokens reported by the provider; None when either is unknown"
        ),
    )
    cost_usd: float | None = Field(
        default=None,
        description=(
            "Call cost in US dollars as reported; None when unknown (0.0 means it cost nothing)"
        ),
    )

    @classmethod
    def from_provider(cls, value: Any) -> LLMUsage | None:
        """Normalize common provider and LiteLLM usage shapes once.

        A ``nooa.llm.LLMUsage`` keeps its unknown (``None``) counts, and so
        does a stored usage whose count is ``null``; a provider shape that
        leaves a count out reads it as ``0``, as before.
        """
        if value is None:
            return None
        if isinstance(value, cls):
            return value
        known = isinstance(value, llm.LLMUsage)
        if hasattr(value, "_asdict"):
            value = value._asdict()
        elif hasattr(value, "model_dump"):
            value = value.model_dump()

        def get(source: Any, key: str, default: Any = None) -> Any:
            if isinstance(source, dict):
                return source.get(key, default)
            return getattr(source, key, default)

        def first(source: Any, *keys: str) -> Any:
            for key in keys:
                result = get(source, key)
                if result is not None:
                    return result
            return None

        def stated_unknown(name: str) -> bool:
            return known or (isinstance(value, dict) and name in value and value[name] is None)

        def count(name: str, *found: Any) -> int | None:
            for result in found:
                if result:
                    return int(result)
            if any(result is not None for result in found):
                return 0
            return None if stated_unknown(name) else 0

        prompt_details = first(value, "prompt_tokens_details", "input_tokens_details")
        completion_details = first(value, "completion_tokens_details", "output_tokens_details")
        input_tokens = count("input_tokens", first(value, "input_tokens", "prompt_tokens"))
        output_tokens = count("output_tokens", first(value, "output_tokens", "completion_tokens"))
        total = first(value, "total_tokens")
        if total is not None:
            total_tokens: int | None = int(total)
        elif input_tokens is None or output_tokens is None:
            total_tokens = None
        else:
            total_tokens = input_tokens + output_tokens
        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=count(
                "cached_input_tokens",
                first(value, "cached_input_tokens", "cached_tokens", "cache_read_input_tokens"),
                first(prompt_details, "cached_tokens", "cache_read_input_tokens"),
            ),
            cache_write_input_tokens=count(
                "cache_write_input_tokens",
                first(value, "cache_write_input_tokens", "cache_creation_input_tokens"),
                first(
                    prompt_details,
                    "cache_write_tokens",
                    "cache_write_input_tokens",
                    "cache_creation_input_tokens",
                ),
            ),
            reasoning_tokens=count(
                "reasoning_tokens",
                first(value, "reasoning_tokens"),
                first(completion_details, "reasoning_tokens"),
            ),
            total_tokens=total_tokens,
            cost_usd=None if (cost := first(value, "cost_usd", "cost")) is None else float(cost),
        )


class LLMResponse(EventBase):
    """Response produced by UnifiedLLM and stored by NOOA: the stored assistant turn.

    ``parts`` are the ``nooa.llm`` output parts (``Text``, ``ToolCall``,
    ``Reasoning``); ``output`` gives the turn as a ``nooa.llm.Output`` and
    ``from_response`` builds the turn from a ``nooa.llm.LLMResponse``. Stored
    tool calls without an id or a name still load (see ``lenient_tool_call``).

    UnifiedLLM creates a fresh object for every call. The runtime records that
    same object; renderers project its conversational fields while telemetry
    consumers read its model and usage metadata.

    Parts are immutable; model_copy also strips native state on part edits
    because Pydantic's frozen fields alone do not protect copy(update=...).

    Pass this object directly back in a client's message list. Mapping access
    exposes public values only; replace the list element with dict(response)
    to edit it without native state. Nested projected containers are detached:
    editing them alone does not modify this response.
    """

    _role: ClassVar[Role] = Role.ASSISTANT

    raw_response: Any = Field(
        default=None,
        exclude=True,
        repr=False,
        description=(
            "Live provider SDK response; excluded from persistence because it is "
            "provider-specific, may not be serializable, and duplicates normalized fields"
        ),
    )
    parts: tuple[AssistantPart, ...] = Field(default=(), frozen=True, repr=False)
    replay_scope: str | None = Field(default=None, frozen=True, repr=False)
    parsed: Any = Field(
        default=None,
        exclude=True,
        repr=False,
        description=(
            "Live typed return value; excluded from persistence because arbitrary Python "
            "objects are not a durable wire format (the source JSON remains in content "
            "or provider-exposed reasoning)"
        ),
    )
    finish_reason: Literal["stop", "tool_calls", "length", "error"] = Field(
        default="stop",
        repr=False,
        description=(
            "NOOA-normalized outcome: stop, tool_calls, length, or error; provider-specific "
            "finish reasons are deliberately collapsed into these four portable values"
        ),
    )
    provider_finish_reason: str | None = Field(
        default=None,
        repr=False,
        description=(
            "The provider's own stop reason before normalization (e.g. 'content_filter', "
            "'refusal', 'max_output_tokens'); None when the provider reported none"
        ),
    )
    usage: LLMUsage | None = Field(
        default=None,
        repr=False,
        description="Normalized token, cache, reasoning, and cost usage",
    )
    model_name: str = Field(
        default="", repr=False, description="Model identifier used for this response"
    )
    generation_id: str = Field(
        default="",
        repr=False,
        description="Generation turn that produced this response",
    )
    dynamic_context: str = Field(
        default="",
        repr=False,
        description=(
            "Snapshot of the trailing dynamic context block included in the request that "
            "produced this response, retained for session export and debugging"
        ),
    )

    @field_validator("usage", mode="before")
    @classmethod
    def _normalize_usage(cls, value: Any) -> LLMUsage | None:
        return LLMUsage.from_provider(value)

    @model_validator(mode="before")
    @classmethod
    def _separate_parsed_content(cls, value: Any, info: ValidationInfo) -> Any:
        if not isinstance(value, dict):
            return value
        if value.get("llm_state") is not None and not (info.context or {}).get("archive"):
            raise ValueError(
                "llm_state is removed: use ordered parts and replay_scope. "
                "Legacy opaque state is discarded only by explicit archive loading."
            )
        value = dict(value)
        content = value.get("content", "")
        if content is None:
            value = dict(value)
            value["content"] = ""
            content = ""
        if isinstance(content, BaseModel):
            value = dict(value)
            value.setdefault("parsed", content)
            value["content"] = content.model_dump_json()
        elif not isinstance(content, str):
            value = dict(value)
            value["content"] = str(content)
        if not value.get("model_name"):
            raw_response = value.get("raw_response")
            raw_model = (
                raw_response.get("model")
                if isinstance(raw_response, dict)
                else getattr(raw_response, "model", None)
            )
            if isinstance(raw_model, str):
                value = dict(value)
                value["model_name"] = raw_model
        if "parts" not in value:
            # Flat archives have no trustworthy ordering. Migrate portable data
            # only; opaque state from the old representation is intentionally lost.
            parts: list[AssistantPart] = []
            if value.get("reasoning"):
                parts.append(AssistantReasoning(text=value["reasoning"]))
            parts.append(AssistantText(text=value.get("content", "")))
            parts.extend(
                lenient_tool_call(call).model_copy(update={"native": None})
                for call in value.get("tool_calls", [])
            )
            value["parts"] = tuple(parts)
            value["replay_scope"] = None
        elif isinstance(value["parts"], (list, tuple)):
            value["parts"] = tuple(_stored_part(part) for part in value["parts"])
        for field in ("content", "tool_calls", "reasoning", "llm_state"):
            value.pop(field, None)
        return value

    @classmethod
    def from_response(cls, response: llm.LLMResponse, **fields: Any) -> LLMResponse:
        """The stored turn for a ``nooa.llm.LLMResponse``; ``fields`` sets event fields.

        Keeps the output's parts and ``replay_scope``, the parsed answer, the
        usage (``total_tokens`` is input plus output; an unknown count or cost
        stays ``None``) and the model name; ``fields`` adds others such as
        ``generation_id`` or ``dynamic_context``. A ``nooa.llm`` response is
        always a complete reply, so ``finish_reason`` is ``tool_calls`` when
        the output calls a tool and ``stop`` otherwise. Media output parts are
        left out of the stored turn (it holds text, tool calls and reasoning
        only) and logged; the live response still has them.
        """
        usage = None
        if response.usage is not None:
            usage = LLMUsage.from_provider(response.usage)
        parts = tuple(
            part for part in response.output.parts if isinstance(part, Text | ToolCall | Reasoning)
        )
        if len(parts) != len(response.output.parts):
            _logger.warning(
                "the stored turn leaves out %d media part(s) the model produced",
                len(response.output.parts) - len(parts),
            )
        return cls(
            parts=parts,
            replay_scope=response.output.replay_scope,
            parsed=response.parsed,
            raw_response=response.raw_response,
            finish_reason=(
                "tool_calls"
                if any(isinstance(part, llm.ToolCall) for part in response.output.parts)
                else "stop"
            ),
            usage=usage,
            model_name=response.model_name,
            **fields,
        )

    @property
    def output(self) -> Output:
        """This turn as a ``nooa.llm.Output``, to send back to a model.

        Parts and ``replay_scope`` are kept as stored. A tool call stored
        without an id gets ``call_<event id>_<n>`` (``n`` counts the parts),
        one without a name ``unknown_tool``, so the output is a valid one.
        """
        parts: list[AssistantPart] = []
        for index, part in enumerate(self.parts):
            if isinstance(part, ToolCall) and not (part.id and part.name):
                part = ToolCall(
                    id=part.id or self.fallback_call_id(index),
                    name=part.name or "unknown_tool",
                    arguments=part.arguments,
                    native=part.native,
                )
            parts.append(part)
        return Output(parts=tuple(parts), replay_scope=self.replay_scope)

    def fallback_call_id(self, index: int) -> str:
        """The id ``output`` gives the tool call at ``parts[index]`` when it has none."""
        return f"call_{self.id.replace('-', '')[:16]}_{index}"

    @property
    def content(self) -> Annotated[str, spec(max_string=None)]:
        return "".join(part.text for part in self.parts if isinstance(part, AssistantText))

    def __instance_values__(self) -> dict[str, Any]:
        """Display readable response values, not the archived provider parts."""
        values = super().__instance_values__()
        values.update(
            (name, value)
            for name in ("content", "reasoning", "tool_calls")
            if (value := getattr(self, name))
        )
        return values

    @property
    def reasoning(self) -> str | None:
        return (
            "\n".join(
                part.text
                for part in self.parts
                if isinstance(part, AssistantReasoning) and part.text
            )
            or None
        )

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [part for part in self.parts if isinstance(part, ToolCall)]

    @property
    def refused(self) -> bool:
        """True when the provider refused or filtered this request (finish_reason is "error")."""
        return self.provider_finish_reason in REFUSAL_FINISH_REASONS

    @property
    def replay_tool_calls(self) -> tuple[ToolCall, ...]:
        """Incomplete or malformed calls remain observable, not executable history."""
        calls = tuple(self.tool_calls)
        if self.finish_reason != "tool_calls":
            return ()
        for call in calls:
            try:
                if not isinstance(json.loads(call.arguments), dict):
                    return ()
            except json.JSONDecodeError:
                return ()
        return calls

    @property
    def is_empty(self) -> bool:
        return not (
            self.replay_content.strip()
            or self.replay_tool_calls
            or self.reasoning
            or any(part.native for part in self.parts)
        )

    def searchable_fields(self) -> dict[str, Any]:
        public = self.model_dump(exclude={"parts"})
        public.update(self.public_message())
        return public

    def render_message(self, content, tool_calls, *, reasoning):
        """Preserve the turn unless rendering changed its public parts."""
        if (
            reasoning == self.reasoning
            and content == self.content
            and tuple((call.id, call.name, call.arguments) for call in tool_calls)
            == tuple((call.id, call.name, call.arguments) for call in self.tool_calls)
        ):
            return self
        return assistant_message(content, tool_calls=tool_calls, reasoning=reasoning)

    @cached_property
    def _public_projection(self):
        """Cache immutable public values, never mutable caller-owned containers."""
        return freeze(
            assistant_message(self.content, tool_calls=self.tool_calls, reasoning=self.reasoning)
        )

    def __getitem__(self, key: str) -> Any:
        return json_containers(self._public_projection[key])

    def __iter__(self):
        return iter(self._public_projection)

    def __len__(self) -> int:
        return len(self._public_projection)

    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if key in self._public_projection else default

    def keys(self):
        return self._public_projection.keys()

    def items(self):
        return Mapping.items(self)

    def values(self):
        return Mapping.values(self)

    def __contains__(self, key: object) -> bool:
        return key in self._public_projection

    def __setitem__(self, key, value):
        raise TypeError(
            "LLMResponse is read-only. Replace the history element with "
            "a public message dict to edit it and discard native replay state."
        )

    def __delitem__(self, key):
        self.__setitem__(key, None)

    def __snapshot_data__(self) -> dict[str, Any]:
        """Durable JSON, excluding live SDK objects and honoring native serializers."""
        return self.model_dump(mode="json")

    @classmethod
    def __restore_snapshot__(cls, data: dict[str, Any]) -> LLMResponse:
        """Migrate flat archives before a generic loader filters unknown fields."""
        return cls.model_validate(data, context={"archive": True})

    def replace_parts(self, parts: tuple[AssistantPart, ...]) -> LLMResponse:
        """Edit public content without inheriting private provider state.

        Metadata stays associated with the originating event. The stored event
        is untouched; only this request's replacement loses opaque extensions.
        """
        return self.model_copy(update={"parts": parts})

    def model_copy(self, *, update=None, deep=False):
        # Pydantic's normal model_copy bypasses frozen fields and validation.
        # Metadata-only copies can share the turn; public edits cannot share
        # its native state, even when a caller uses model_copy directly.
        if (
            update
            and {"parts", "replay_scope", "content", "reasoning", "tool_calls"} & update.keys()
        ):
            if {"content", "reasoning", "tool_calls"} & update.keys():
                raise TypeError("Edit an assistant turn with replace_parts() or replace_text().")
            update = {
                **update,
                "parts": tuple(
                    part.model_copy(update={"native": None})
                    for part in update.get("parts", self.parts)
                ),
                "replay_scope": None,
                "raw_response": None,
                "parsed": None,
                "metadata": dict(update.get("metadata", self.metadata)),
            }
        result = super().model_copy(update=update, deep=deep)
        if update and "parts" in update:
            result.__dict__.pop("_public_projection", None)
        return result

    def replace_text(self, text: str) -> LLMResponse:
        """Replace visible text, retaining readable reasoning and public tool calls."""
        parts: list[AssistantPart] = [
            part for part in self.parts if not isinstance(part, AssistantText)
        ]
        parts.insert(0, AssistantText(text=text))
        return self.replace_parts(tuple(parts))

    def public_message(self) -> dict[str, Any]:
        """On-demand, non-replay projection for relay, tracing, and token counting."""
        return json_containers(self._public_projection)

    @property
    def replay_content(self) -> str:
        """Alias of content for the formatter's event-to-message interface."""
        return self.content


# Register the public read-only protocol without replacing Pydantic's durable
# model serializer. dict(response) is portable; model_dump() is an archive.
Mapping.register(LLMResponse)
Mapping.register(CacheBoundary)

# Snapshots (trace previews) show the readable response, as ``pformat`` does
# through ``__instance_values__``: ``parts`` and the metadata are ``repr=False``,
# which ``capture`` reads as hidden.
# ``content`` is shown whole, as its ``spec(max_string=None)`` property says.
spec(LLMResponse, "content", max_string=None)
capture.register(
    LLMResponse,
    object_like(
        {
            "content": lambda response: response.content,
            "reasoning": lambda response: response.reasoning,
            "tool_calls": lambda response: response.tool_calls,
        },
        # A tool-call-only reply shows its tool calls, not content=''.
        omit_empty=True,
    ),
)
