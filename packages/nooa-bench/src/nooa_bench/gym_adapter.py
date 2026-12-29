# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``gym-responses`` adapter: the Responses API as NeMo Gym's model servers take it.

Gym's model servers validate requests strictly and front chat-backed engines
(such as vLLM), so this adapter sends the request body they have always been
sent, which differs from what ``openai-responses`` sends:

- Leading instructions go first in ``input`` as one ``developer`` message
  (joined by a blank line), never in the top-level ``instructions`` field,
  which some models bill outside the prompt cache. Instructions later in the
  conversation stay system messages in ``input``. An instruction that carries
  an explicit cache breakpoint stays a system message too.
- The conversation's own messages are sent without an item ``type``; a
  message item the server returned (it has an ``id``) is sent back as it was.
- No ``store`` or ``include`` field: a Gym server keeps no responses and has
  no encrypted reasoning. Earlier reasoning items the server returned are
  sent back only with ``replay_reasoning`` (Gym's chat-backed servers render
  them into the prompt as text).
- An ``output_type`` is a strict ``json_schema`` text format where the schema
  allows strict mode.
- ``prompt_cache_key`` is sent with every request, and the key is also sent in
  the ``cache_key_header`` HTTP header (``x-session-affinity`` by default, a
  routing hint that keeps the rollout on the worker that holds its prefix),
  unless ``default_headers`` already set that header.
- The server does not check the API key: without an ``Authorization`` header
  in ``default_headers`` a placeholder is sent.

The request fields an entry may set (``GymRequestFields``) are named as the
API names them (``reasoning.summary``...); ``reasoning_level`` is sent as
``reasoning.effort`` unless ``reasoning_settings`` has request fields for that
level, and ``max_output_tokens`` as ``max_output_tokens``. Everything else
(input items, tools, explicit cache breakpoints, the reply mapping and the
errors) is as the ``openai-responses`` adapter does it; this module keeps
its own copy of those rules, so its errors name ``gym-responses``.
The API takes images and PDFs only, and this adapter produces no media.

``http_clients`` names a pair of HTTP clients registered with
``register_http_clients`` (a Gym harness registers clients that record each
request and response); unset, the SDK's own are used. Registered clients are
borrowed: the adapter never closes them.
"""

from __future__ import annotations

import json
import re
import uuid
import weakref
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, ClassVar, Literal, Protocol

import httpx
import openai
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from nooa._immutable_json import json_containers
from nooa.llm.adapter import LLMAdapterBase
from nooa.llm.adapters._shared import (
    RejectedMedia,
    StandardSettings,
    check_standard_settings,
    check_tool_name,
    effective_settings,
    has_media,
    invalid_output,
    keep_last_breakpoints,
    merge_fields,
    request_fields,
    retry_after,
    should_not_retry,
    stated_media_limit,
    strip_fence,
    tool_schema,
)
from nooa.llm.capabilities import Capabilities, normalized_mime
from nooa.llm.errors import (
    AuthError,
    BadRequest,
    CallTimeout,
    ConfigError,
    ContextExceeded,
    MediaLimit,
    MediaRejected,
    ModelError,
    OutputLimit,
    RateLimited,
    Refused,
    Transient,
)
from nooa.llm.registry import register_adapter
from nooa.llm.types import (
    CacheBoundary,
    Content,
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    OutputPart,
    Reasoning,
    Text,
    Tool,
    ToolCall,
    ToolResult,
)
from nooa.media import Audio, File, Image, Media, Video

__all__ = [
    "ADAPTER_NAME",
    "GymRequestFields",
    "GymResponsesAdapter",
    "GymResponsesSettings",
    "HTTPClients",
    "register_http_clients",
]

ADAPTER_NAME = "gym-responses"
_PLACEHOLDER_AUTHORIZATION = "Bearer nemo-gym"


class HTTPClients(Protocol):
    """A pair of HTTP clients an adapter borrows."""

    http_client: httpx.AsyncClient
    sync_http_client: httpx.Client


_HTTP_CLIENTS: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()


def register_http_clients(clients: HTTPClients) -> str:
    """Register ``clients`` and return the name an entry's ``http_clients`` setting takes.

    The registration lasts as long as ``clients`` does (it is held weakly).
    """
    name = f"http-{uuid.uuid4().hex}"
    _HTTP_CLIENTS[name] = clients
    return name


class ResponsesReasoning(BaseModel):
    """The request's ``reasoning`` object; ``effort`` comes from ``reasoning_level``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: Literal["auto", "concise", "detailed"] | None = Field(
        default=None, description="Ask for a readable summary of the reasoning"
    )
    context: Literal["auto", "current_turn", "all_turns"] | None = Field(
        default=None, description="Which earlier reasoning items the model sees on later turns"
    )
    mode: str | None = Field(
        default=None, min_length=1, description="Reasoning execution mode, such as standard or pro"
    )


class PromptCacheOptions(BaseModel):
    """The request's ``prompt_cache_options``.

    ``mode`` ``explicit`` turns OpenAI's own (implicit) breakpoint off; the
    adapter then marks the input content part before each ``CacheBoundary``.
    Fields left ``None`` are not sent.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["implicit", "explicit"] | None = None
    ttl: Literal["30m"] | None = None


class GymRequestFields(BaseModel):
    """The request fields a ``gym-responses`` entry may set, named as the API names them.

    A field left ``None`` is not sent, so the server's default applies.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    reasoning: ResponsesReasoning | None = None
    prompt_cache_options: PromptCacheOptions | None = Field(
        default=None,
        description="Prompt caching options; mode explicit marks each CacheBoundary",
    )


class GymResponsesSettings(StandardSettings, GymRequestFields):
    """The ``gym-responses`` config schema: the settings of one entry.

    The request fields, the reasoning level and the reply ceiling are fixed
    when the LLM is loaded. ``reasoning_settings`` maps a reasoning level to
    the request fields it sends instead of ``reasoning.effort``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1, description="Model name the server knows")
    base_url: str = Field(min_length=1, description="The rollout's Responses URL, up to /v1")
    timeout: float = Field(default=600.0, gt=0, description="Seconds per request")
    default_headers: dict[str, str] = Field(default_factory=dict)
    cache_key_header: str | None = Field(
        default="x-session-affinity",
        min_length=1,
        description="HTTP header that also carries the prompt cache key; None: not sent",
    )
    prompt_cache_key: str | None = Field(
        default=None,
        min_length=1,
        description="Groups requests for prompt caching; unset, each adapter makes its own",
    )
    reasoning_settings: dict[str, GymRequestFields] = Field(
        default_factory=dict,
        description="Request fields to send per reasoning level, instead of reasoning.effort",
    )
    parallel_tool_calls: bool | None = Field(
        default=False, description="Sent with tools; None: not sent"
    )
    replay_reasoning: bool = Field(
        default=False, description="Send earlier reasoning items back to the server"
    )
    http_clients: str | None = Field(
        default=None,
        description="Name of HTTP clients from register_http_clients; unset: the SDK's own",
    )

    @field_validator("base_url")
    @classmethod
    def _strip_slash(cls, value: str) -> str:
        return value.rstrip("/")


class GymResponsesAdapter(LLMAdapterBase):
    """Adapter for a NeMo Gym model server's Responses API; see the module docstring."""

    connection_settings: ClassVar[tuple[str, ...]] = ("default_headers",)
    """Settings whose values give a load its own limiter key (the headers may carry a key)."""

    def __init__(self, settings: GymResponsesSettings, capabilities: Capabilities) -> None:
        _check_capabilities(capabilities)
        check_standard_settings(ADAPTER_NAME, settings, capabilities)
        # the adapter reads only the effective settings: the chosen level's
        # request fields in place of the entry's
        settings = effective_settings(ADAPTER_NAME, settings)
        clients: Any = None
        if settings.http_clients is not None:
            clients = _HTTP_CLIENTS.get(settings.http_clients)
            if clients is None:
                raise ConfigError(
                    f"{ADAPTER_NAME}: no HTTP clients are registered as {settings.http_clients!r}"
                )
        self.settings = settings
        self.capabilities = capabilities
        self._rejected = RejectedMedia()  # the attachments this model refused
        self.max_output_tokens = settings.max_output_tokens  # the ceiling sent, as it is
        self._prompt_cache_key = settings.prompt_cache_key or f"nooa-{uuid.uuid4().hex}"
        headers = dict(settings.default_headers)
        names = {name.lower() for name in headers}
        if "authorization" not in names:
            headers["Authorization"] = _PLACEHOLDER_AUTHORIZATION
        header = settings.cache_key_header
        if header is not None and header.lower() not in names:
            headers[header] = self._prompt_cache_key
        options: dict[str, Any] = {
            "api_key": "no-key",  # the Authorization header above replaces it
            "base_url": settings.base_url,
            "timeout": settings.timeout,
            "max_retries": 0,  # the LLM class retries
            "default_headers": headers,
        }
        self._client = openai.AsyncOpenAI(
            **options, http_client=clients.http_client if clients is not None else None
        )
        self._sync_client = openai.OpenAI(
            **options, http_client=clients.sync_http_client if clients is not None else None
        )

    def send(self, request: LLMRequest) -> LLMResponse:
        """Send ``request``; a refused attachment is left out and the call made once more."""
        return self._rejected.send(request, self._calibrating(self._send_once))

    async def asend(self, request: LLMRequest) -> LLMResponse:
        """Async twin of ``send``."""
        return await self._rejected.asend(request, self._acalibrating(self._asend_once))

    def _send_once(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` as one Responses API call."""
        body = self._body(request)
        with _sdk_errors(request):
            response = self._sync_client.responses.create(**body)
        return self._response(request, response)

    async def _asend_once(self, request: LLMRequest) -> LLMResponse:
        """Async twin of ``_send_once``."""
        body = self._body(request)
        with _sdk_errors(request):
            response = await self._client.responses.create(**body)
        return self._response(request, response)

    def _body(self, request: LLMRequest) -> dict[str, Any]:
        """The keyword arguments of ``responses.create`` for ``request``."""
        settings = self.settings
        options = settings.prompt_cache_options
        explicit_cache = options is not None and options.mode == "explicit"
        items: list[dict[str, Any]] = []
        marks: list[dict[str, Any]] = []
        for turn in request.turns:
            if isinstance(turn, Instructions):
                items.append(_message("system", turn.text))
            elif isinstance(turn, Input):
                items.extend(_input_items(turn))
            elif isinstance(turn, Output):
                # Reasoning items without encrypted content are kept: the server sent them.
                items.extend(_output_items(turn, True))
            elif isinstance(turn, CacheBoundary) and explicit_cache:
                _add_mark(marks, _mark_cache_breakpoint(items))
        keep_last_breakpoints(marks, "prompt_cache_breakpoint", _MAX_CACHE_BREAKPOINTS)
        if not settings.replay_reasoning:
            items = [item for item in items if item.get("type") != "reasoning"]
        instructions: list[str] = []
        while (
            items
            and _plain_message(items[0])
            and items[0].get("role") == "system"
            and isinstance(items[0].get("content"), str)  # a marked cache breakpoint stays
        ):
            instructions.append(items.pop(0)["content"])
        leading: list[dict[str, Any]] = []
        if instructions:
            text = "\n\n".join(instructions)
            leading.append({"role": "developer", "content": [{"type": "input_text", "text": text}]})
        body: dict[str, Any] = {
            "model": settings.model,
            "input": leading
            + [
                {key: value for key, value in item.items() if key != "type"}
                if _plain_message(item)
                else item
                for item in items
            ],
            **request_fields(settings, GymRequestFields),
        }
        tools = [_tool(tool) for tool in request.tools]
        if tools:
            body["tools"] = tools
            merge_fields(body, {"parallel_tool_calls": settings.parallel_tool_calls})
            if request.tool_use == "must_not":
                body["tool_choice"] = "none"
        level = settings.reasoning_level
        effort = None if level is None or level in settings.reasoning_settings else level
        text_format = None
        if (output_type := request.output_type) is not None:
            schema = _json_schema_format(output_type, output_type.model_json_schema())
            text_format = {"format": {"type": "json_schema", **schema}}
        merge_fields(
            body,
            {
                "text": text_format,
                "reasoning": {"effort": effort} if effort is not None else None,
                "max_output_tokens": settings.max_output_tokens,
                "prompt_cache_key": self._prompt_cache_key,
            },
        )
        return body

    def _response(self, request: LLMRequest, response: Any) -> LLMResponse:
        """The response for ``response``: parsed, or the failure it stands for."""
        from openai.types.responses import Response

        if not isinstance(response, Response):  # the SDK returns a non-object body as is
            raise BadRequest(
                f"{ADAPTER_NAME}: invalid reply: expected a Response object, "
                f"got {type(response).__name__}"
            )
        status = response.status
        if status == "failed":
            raise _response_failure(response.error)
        parts: list[OutputPart] = []
        answer: list[tuple[str | None, str]] = []
        refusal = ""
        calls = 0
        for item in response.output:
            kind = item.type
            if kind == "message":
                text, item_refusal = _message_text(item)
                answer.append((item.phase, text))
                refusal = refusal or item_refusal
                parts.append(Text(text=text or item_refusal, native=_native(item)))
            elif kind == "function_call":
                parts.append(
                    ToolCall(
                        id=item.call_id,
                        name=item.name,
                        arguments=item.arguments,
                        native=_native(item),
                    )
                )
                calls += 1
            elif kind == "reasoning":
                parts.append(Reasoning(text=_reasoning_text(item), native=_native(item)))
            # other items are built-in tools this adapter never asks for
        result = LLMResponse(
            output=Output(parts=tuple(parts)),
            raw_response=response,
            usage=_usage(response.usage),
            model_name=response.model or self.settings.model,
        )
        reason = _incomplete_reason(response)
        if status == "incomplete" and reason not in ("max_output_tokens", "content_filter"):
            raise BadRequest(f"{ADAPTER_NAME}: the reply is incomplete (reason: {reason})")
        return _finish(
            request,
            result,
            reason=reason,
            refusal=refusal,
            has_calls=calls > 0,
            answer=_answer_text(answer),
        )


def _plain_message(item: dict[str, Any]) -> bool:
    """A message this adapter wrote (instructions, user input, an assistant text without its item).

    A message item the server returned keeps its ``id`` and is sent back unchanged.
    """
    return item.get("type") == "message" and "id" not in item


def _check_capabilities(capabilities: Capabilities) -> None:
    """Raise ``ConfigError`` when ``capabilities`` list something this adapter can't serve."""
    problems = [
        f"{key} (the API takes images and PDFs only)"
        for key in capabilities.media_input
        if not (key.startswith("image/") or key == _PDF)
    ]
    if capabilities.media_output:
        problems.append("media output (this adapter produces none)")
    if problems:
        raise ConfigError(
            f"{ADAPTER_NAME} can't send what the capabilities list: {'; '.join(problems)}"
        )


# ---- the openai-responses rules this adapter shares ----


_PDF = "application/pdf"


_MAX_CACHE_BREAKPOINTS = 4
"""The most explicit ``prompt_cache_breakpoint`` marks the API takes per request."""


_IMAGE_DETAILS = frozenset({"auto", "low", "high", "original"})


def _message(role: str, text: str) -> dict[str, Any]:
    return {"type": "message", "role": role, "content": text}


def _input_items(turn: Input) -> list[dict[str, Any]]:
    """Items for an input, in order: tool outputs, and user messages for the rest."""
    items: list[dict[str, Any]] = []
    user: list[dict[str, Any]] = []
    for part in turn.parts:
        if not isinstance(part, ToolResult):
            user.append(_content_part(part))
            continue
        if user:
            items.append({"type": "message", "role": "user", "content": user})
            user = []
        output: Any = part.content
        if not isinstance(output, str):
            if all(isinstance(item, str) for item in output):
                output = "\n".join(output)
            else:
                output = [_content_part(item) for item in output]
        items.append(
            {"type": "function_call_output", "call_id": part.tool_call_id, "output": output}
        )
    if user:
        items.append({"type": "message", "role": "user", "content": user})
    return items


def _content_part(item: Content) -> dict[str, Any]:
    """One input content part for a text or media item."""
    if isinstance(item, str):
        return {"type": "input_text", "text": item}
    inline = item.data_url[:5].lower() == "data:"
    if isinstance(item, Image):
        detail = item.vendor_metadata.get("detail")
        return {
            "type": "input_image",
            "image_url": item.data_url,
            "detail": detail if detail in _IMAGE_DETAILS else "auto",
        }
    if isinstance(item, File) and normalized_mime(item.media_type) == _PDF:
        if not inline:
            return {"type": "input_file", "file_url": item.data_url}
        filename = str(item.vendor_metadata.get("filename") or "document.pdf")
        return {"type": "input_file", "filename": filename, "file_data": item.data_url}
    if isinstance(item, (Audio, Video)):
        raise _unsendable(item, "the API takes no audio or video input")
    raise _unsendable(item, "the API takes no such content")


def _output_items(turn: Output, store: bool) -> list[dict[str, Any]]:
    """The items of an earlier output: each part's own item when it has one.

    With ``store`` off, a reasoning item without its encrypted content is left
    out: the API could only look it up among stored responses, and fails.
    """
    items: list[dict[str, Any]] = []
    image: Image | None = None
    for part in turn.parts:
        if isinstance(part, (Image, Audio, Video)):
            image = part if isinstance(part, Image) else None
            continue  # an image goes back inside the image_generation_call item after it
        if part.native is not None:
            item = json_containers(part.native)
            if not store and item.get("type") == "reasoning" and not item.get("encrypted_content"):
                continue
            if item.get("type") == "image_generation_call":
                if image is None:
                    continue  # the item can't go back without its image
                item["result"] = image.data_url.partition(",")[2]
            items.append(item)
        elif isinstance(part, Text):
            if part.text:
                items.append(_message("assistant", part.text))
        elif isinstance(part, ToolCall):
            items.append(
                {
                    "type": "function_call",
                    "call_id": part.id,
                    "name": part.name,
                    "arguments": part.arguments,
                }
            )
        # reasoning without its item can't be sent back
        image = None
    return items


def _unsendable(item: Media, reason: str) -> ModelError:
    """``BadRequest`` for a media item the API can't take."""
    # type and media type only: the item's repr reads its data, which may be malformed
    return BadRequest(
        f"{ADAPTER_NAME} can't send {type(item).__name__} {item.media_type}: {reason}"
    )


def _add_mark(marks: list[dict[str, Any]], part: dict[str, Any] | None) -> None:
    """Add a part that got a cache breakpoint to ``marks``, once."""
    if part is not None and all(part is not mark for mark in marks):
        marks.append(part)


_BREAKPOINT_PARTS = frozenset({"input_text", "input_image", "input_file"})


def _mark_cache_breakpoint(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Put an explicit ``prompt_cache_breakpoint`` on the last input content part of ``items``.

    Only input content takes the mark (not assistant output). Text content
    becomes one ``input_text`` part, so it can carry the mark. Returns the
    marked part, or ``None``.
    """
    for item in reversed(items):
        if item.get("type") == "function_call_output":
            key = "output"
        elif item.get("type") == "message" and item.get("role") != "assistant":
            key = "content"
        else:
            continue
        content = item.get(key)
        if isinstance(content, str) and content:
            content = item[key] = [{"type": "input_text", "text": content}]
        if not isinstance(content, list):
            continue
        for part in reversed(content):
            if isinstance(part, dict) and part.get("type") in _BREAKPOINT_PARTS:
                part["prompt_cache_breakpoint"] = {"mode": "explicit"}
                return part
    return None


def _tool(tool: Tool) -> dict[str, Any]:
    check_tool_name(ADAPTER_NAME, tool.name)
    schema = tool_schema(tool)
    strict = _strict_schema(schema)
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": strict if strict is not None else schema,
        "strict": strict is not None,
    }


def _json_schema_format(output_type: type[BaseModel], schema: dict[str, Any]) -> dict[str, Any]:
    """The name, schema and strict flag of a ``json_schema`` format: strict when it can be."""
    strict = _strict_schema(schema)
    return {
        "name": _schema_name(output_type),
        "schema": strict if strict is not None else schema,
        "strict": strict is not None,
    }


def _schema_name(output_type: type[BaseModel]) -> str:
    """The output type's name, cut to what OpenAI takes as a schema name (``[A-Za-z0-9_-]{1,64}``)."""
    name = re.sub(r"[^A-Za-z0-9_-]", "_", output_type.__name__)[:64]
    return name or "answer"


class _NotStrict(Exception):
    """The schema can't be sent in strict mode."""


_UNWALKED_KEYWORDS = frozenset(
    {
        "oneOf",
        "not",
        "if",
        "then",
        "else",
        "discriminator",
        "prefixItems",
        "additionalItems",
        "contains",
        "patternProperties",
        "propertyNames",
        "dependentSchemas",
        "dependencies",
        "unevaluatedProperties",
        "unevaluatedItems",
    }
)
"""Keywords that hold schemas the walk does not visit; a schema with one is not strict."""


def _strict_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
    """``schema`` made fit for strict mode, or ``None`` when it can't be.

    Strict mode is OpenAI's (structured outputs and strict function tools).
    It needs every object to list all its properties as required and to
    forbid others. Like the openai SDK's own conversion, this walks only
    the schema's keywords (``$defs``, ``properties``, ``items``, ``anyOf``,
    ``allOf``), sets ``additionalProperties: false`` on nodes of type
    ``object``, drops ``null`` defaults and replaces a ``$ref`` that has other
    keys beside it (a nested model with a description, or the root of a
    recursive model) with the schema it points to. Unlike the SDK it does not
    make optional fields required, which would change the type: a schema with
    optional fields or open objects (such as ``dict`` fields), or a ``$ref``
    with other keys inside the schema it points to, is sent as it is,
    without strict mode. So is a schema with a keyword the walk does not
    visit (``oneOf`` and ``discriminator`` of a discriminated union,
    ``prefixItems`` of a tuple, ``not``, ``if``/``then``/``else``,
    ``patternProperties`` and the like), since its subschemas would stay
    unchecked. So is a schema whose root is not an object (a list or a
    union), an ``allOf`` with more than one schema, and a one-schema ``allOf``
    whose keys differ from the same keys beside it (merging them would drop a
    constraint). Plain ``$ref`` nodes are kept, so recursive models stay strict.
    """
    root = json.loads(json.dumps(schema))  # a deep copy; the walk changes it in place
    try:
        strict = _strict_node(root, root, ())
    except _NotStrict:
        return None
    if strict.get("type") != "object" or "anyOf" in strict:
        return None  # strict mode needs an object at the root, not a list or a union
    return strict


def _strict_node(node: Any, root: dict[str, Any], expanding: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(node, dict):
        raise _NotStrict("a schema that is not an object")
    unwalked = _UNWALKED_KEYWORDS.intersection(node)
    if unwalked:
        raise _NotStrict(f"keywords the walk does not visit: {sorted(unwalked)}")
    for keyword in ("$defs", "definitions"):
        defs = node.get(keyword)
        if isinstance(defs, dict):
            for name, sub in defs.items():
                defs[name] = _strict_node(sub, root, expanding)
    ref = node.get("$ref")
    if isinstance(ref, str) and len(node) > 1:
        if ref in expanding:
            raise _NotStrict(f"{ref} expands into itself")
        target = json.loads(json.dumps(_resolve_ref(root, ref)))  # copied before node changes
        rest = {key: value for key, value in node.items() if key != "$ref"}
        node.clear()
        node.update({**target, **rest})  # the node's own keys win
        return _strict_node(node, root, (*expanding, ref))
    if node.get("type") == "object":
        properties = node.get("properties", {})
        if not isinstance(properties, dict):
            raise _NotStrict("properties that are not an object")
        if set(node.get("required", ())) != set(properties):
            raise _NotStrict("an optional property")
        if node.get("additionalProperties", False) is not False:
            raise _NotStrict("an open object")
        node["additionalProperties"] = False
    properties = node.get("properties")
    if isinstance(properties, dict):
        for name, sub in properties.items():
            properties[name] = _strict_node(sub, root, expanding)
    items = node.get("items")
    if isinstance(items, dict):
        node["items"] = _strict_node(items, root, expanding)
    elif items is not None and not isinstance(items, bool):
        raise _NotStrict("items that are not one schema")
    for keyword in ("anyOf", "allOf"):
        variants = node.get(keyword)
        if isinstance(variants, list):
            node[keyword] = [_strict_node(sub, root, expanding) for sub in variants]
    all_of = node.pop("allOf", None)
    if all_of is not None:
        if not isinstance(all_of, list) or len(all_of) != 1:
            raise _NotStrict("an allOf with several schemas")  # strict mode has no allOf
        branch = all_of[0]
        if any(key in node and node[key] != value for key, value in branch.items()):
            raise _NotStrict("an allOf that adds to a constraint beside it")
        node.update(branch)
    if "default" in node and node["default"] is None:
        node.pop("default")
    return node


def _resolve_ref(root: dict[str, Any], ref: str) -> dict[str, Any]:
    if not ref.startswith("#/"):
        raise _NotStrict(f"a $ref outside the schema: {ref}")
    target: Any = root
    for key in ref[2:].split("/"):
        if not isinstance(target, dict) or key not in target:
            raise _NotStrict(f"a $ref that points nowhere: {ref}")
        target = target[key]
    if not isinstance(target, dict):
        raise _NotStrict(f"a $ref to something that is not a schema: {ref}")
    return target


def _finish(
    request: LLMRequest,
    response: LLMResponse,
    *,
    reason: object,
    refusal: str,
    has_calls: bool,
    answer: str,
) -> LLMResponse:
    """``response``, parsed when the request has an output type, or the failure it is.

    ``reason`` is why the reply stopped. A reply cut off at
    ``max_output_tokens`` raises ``OutputLimit``, a ``content_filter`` stop
    or a refusal ``Refused``, both with the partial response. A reply that
    calls tools is not the answer yet, unless the request said
    ``tool_use="must_not"`` (the ``LLM`` class removes the calls).
    """
    if reason == "max_output_tokens":
        raise OutputLimit(
            f"{ADAPTER_NAME}: the reply was cut off at the reply ceiling", partial=response
        )
    if reason == "content_filter":
        raise Refused(
            f"{ADAPTER_NAME}: the content filter stopped the reply",
            reason="content_filter",
            partial=response,
        )
    if refusal:
        raise Refused(
            f"{ADAPTER_NAME}: the model refused: {refusal}", reason=refusal, partial=response
        )
    if request.output_type is None:
        return response
    if has_calls and (request.tool_use != "must_not" or not answer):
        return response
    parsed = _parse_answer(request.output_type, answer, response)
    return response.model_copy(update={"parsed": parsed})


def _parse_answer(output_type: type[BaseModel], text: str, response: LLMResponse) -> BaseModel:
    """The answer validated into ``output_type``; ``InvalidOutput`` (with ``response``) if it does not fit."""
    answer = strip_fence(text)
    try:
        return output_type.model_validate_json(answer)
    except ValidationError as exc:
        raise invalid_output(ADAPTER_NAME, output_type, exc, response) from exc


def _native(item: Any) -> dict[str, Any]:
    """An output item as the API takes it back in ``input``."""
    dumped: dict[str, Any] = item.model_dump(mode="json", exclude_none=True)
    return dumped


def _message_text(item: Any) -> tuple[str, str]:
    """The text and the refusal of an assistant message item."""
    texts = [c.text for c in item.content if c.type == "output_text"]
    refusals = [c.refusal for c in item.content if c.type == "refusal"]
    return "".join(texts), "".join(refusals)


def _answer_text(messages: list[tuple[str | None, str]]) -> str:
    """The answer among the reply's messages (``phase`` and text, in order).

    The ``final_answer`` messages when there are any, else every message that
    is not ``commentary``, joined by a newline.
    """
    final = [text for phase, text in messages if phase == "final_answer"]
    if not final:
        final = [text for phase, text in messages if phase != "commentary"]
    return "\n".join(text for text in final if text)


def _reasoning_text(item: Any) -> str:
    """The readable summary of a reasoning item, else its reasoning text."""
    summary = [s.text for s in item.summary or [] if s.text]
    if summary:
        return "\n\n".join(summary)
    return "\n\n".join(c.text for c in item.content or [] if c.text)


def _incomplete_reason(response: Any) -> object:
    if response.status != "incomplete" or response.incomplete_details is None:
        return None
    return response.incomplete_details.reason


def _usage(usage: Any) -> LLMUsage | None:
    """The usage of a reply; a count the reply leaves out is ``None``."""
    if usage is None:
        return None
    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    return LLMUsage(
        input_tokens=getattr(usage, "input_tokens", None),
        output_tokens=getattr(usage, "output_tokens", None),
        cached_input_tokens=getattr(input_details, "cached_tokens", None),
        cache_write_input_tokens=getattr(input_details, "cache_write_tokens", None),
        reasoning_tokens=getattr(output_details, "reasoning_tokens", None),
    )


_CODE_FAILURES: dict[str, type[ModelError]] = {
    "context_length_exceeded": ContextExceeded,
    "string_above_max_length": ContextExceeded,
    "model_not_found": ConfigError,
    "unsupported_parameter": ConfigError,
    "unsupported_value": ConfigError,
    "insufficient_quota": ConfigError,
    "billing_hard_limit_reached": ConfigError,
    "billing_not_active": ConfigError,
    "invalid_image": MediaRejected,
    "invalid_image_format": MediaRejected,
    "invalid_base64_image": MediaRejected,
    "invalid_image_url": MediaRejected,
    "invalid_image_mode": MediaRejected,
    "image_parse_error": MediaRejected,
    "image_too_small": MediaRejected,
    "empty_image_file": MediaRejected,
    "failed_to_download_image": MediaRejected,
    "image_file_not_found": MediaRejected,
    "unsupported_image_media_type": MediaRejected,
    "image_content_policy_violation": MediaRejected,
    "image_too_large": MediaLimit,
    "image_file_too_large": MediaLimit,
    "too_many_images": MediaLimit,
}
"""Error codes of HTTP errors (image codes included), and their failure classes."""


_RESPONSE_CODE_FAILURES: dict[str, type[ModelError]] = {
    **_CODE_FAILURES,
    "server_error": Transient,
    "rate_limit_exceeded": RateLimited,
    "vector_store_timeout": CallTimeout,
}
"""Error codes of a ``failed`` response, and their failure classes."""


_CEILING_FIELD = "max_output_tokens"
"""The request field of the reply ceiling, as error messages name it."""


_CONTEXT_PHRASES = (
    "maximum context length",
    "context length",
    "context_length",
    "context window",
    "prompt is too long",
    "too many tokens",
)


_CEILING_VALUE = re.compile(r"too large:\s*(\d+)")


_CONTEXT_WINDOW = re.compile(r"maximum context length is (\d+)")


def _response_failure(error: Any) -> ModelError:
    """The failure for a response the API returned with status ``failed``."""
    code = str(error.code or "") if error is not None else ""
    message = str(error.message or "") if error is not None else ""
    cls = _RESPONSE_CODE_FAILURES.get(code, BadRequest)
    detail = f": {message}" if message else ""
    text = f"{ADAPTER_NAME}: the response failed{f' ({code})' if code else ''}{detail}"
    if cls is MediaLimit:
        return _media_failure(text, message)
    return cls(text)


@contextmanager
def _sdk_errors(request: LLMRequest) -> Iterator[None]:
    """Raise the ``ModelError`` for an SDK or HTTP error, or a reply body the SDK could not decode."""
    try:
        yield
    except (openai.OpenAIError, httpx.HTTPError) as exc:
        raise _failure(exc, request) from exc
    except ValueError as exc:  # a reply body the SDK could not decode
        raise BadRequest(f"{ADAPTER_NAME}: invalid reply: {type(exc).__name__}: {exc}") from exc


def _failure(exc: openai.OpenAIError | httpx.HTTPError, request: LLMRequest) -> ModelError:
    """The ``ModelError`` that stands for an SDK or HTTP exception.

    The message names the HTTP status and error code; ``retry-after-ms`` and
    ``Retry-After`` are honoured, and ``x-should-retry: false`` makes a
    transient status ``BadRequest``.
    """
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        # the SDK unwrapped the body's "error" object and read its code and type
        code = str(exc.code or exc.type or "")
        body = exc.body
        message = str((body.get("message") if isinstance(body, Mapping) else body) or "")
        cls = _status_failure(status, code, message, request)
        if cls in (Transient, CallTimeout) and should_not_retry(exc.response.headers):
            cls = BadRequest
        detail = f": {message}" if message else ""
        text = f"{ADAPTER_NAME}: HTTP {status}{f' {code}' if code else ''}{detail}"
        wait = retry_after(exc.response.headers)
        if cls is MediaLimit:
            return _media_failure(text, message, retry_after=wait)
        return cls(text, retry_after=wait)
    if isinstance(exc, (openai.APITimeoutError, httpx.TimeoutException)):
        return CallTimeout(f"{ADAPTER_NAME}: the request timed out")
    if isinstance(exc, (openai.APIConnectionError, httpx.TransportError)):
        cause = exc.__cause__ or exc
        return Transient(f"{ADAPTER_NAME}: connection failed: {cause}")
    return BadRequest(f"{ADAPTER_NAME}: the call failed: {type(exc).__name__}: {exc}")


def _media_failure(text: str, message: str, *, retry_after: float | None = None) -> MediaLimit:
    """``MediaLimit`` with the image count the provider's error ``message`` states, if any."""
    return MediaLimit(text, limit=stated_media_limit(message), retry_after=retry_after)


def _status_failure(status: int, code: str, message: str, request: LLMRequest) -> type[ModelError]:
    """The failure class of an HTTP error, from its error code, status and message."""
    if code in _CODE_FAILURES:
        return _CODE_FAILURES[code]
    if status == 429:
        return RateLimited
    if status == 408:
        return CallTimeout
    if status == 409 or status >= 500:
        return Transient
    if status in (401, 403):
        return AuthError
    if status == 404:
        return ConfigError
    if status == 413:
        return MediaLimit if has_media(request) else ContextExceeded
    text = message.lower()
    # The reply ceiling first: vLLM says "max_output_tokens is too large ...
    # maximum context length", which is about the ceiling set at load, not the
    # prompt, unless the ceiling it states fits the window: then the prompt
    # and the ceiling only exceed it together, and a shorter prompt fits.
    if _CEILING_FIELD in text and ("too large" in text or "at most" in text or "exceed" in text):
        if _ceiling_alone_fits(text):
            return ContextExceeded
        return ConfigError  # the reply ceiling set at load is above what the model allows
    if any(phrase in text for phrase in _CONTEXT_PHRASES):
        return ContextExceeded
    if "image" in text:
        if "too large" in text or "too many" in text or "exceed" in text:
            return MediaLimit
        if "invalid" in text or "unsupported" in text or "could not" in text:
            return MediaRejected
    return BadRequest


def _ceiling_alone_fits(text: str) -> bool:
    """Whether an error about a too-large reply ceiling states a ceiling that fits the window.

    vLLM says ``'max_output_tokens' is too large: 4096. This model's maximum
    context length is 32768 tokens and your request has 30000 input tokens``
    both when the ceiling alone exceeds the window and when only the prompt
    and the ceiling together do. Only when the message states both numbers
    and the ceiling is at most the window is it the prompt that is too long;
    otherwise (no numbers) this is ``False``. ``text`` is lower case.
    """
    ceiling = _CEILING_VALUE.search(text)
    window = _CONTEXT_WINDOW.search(text)
    if ceiling is None or window is None:
        return False
    return int(ceiling.group(1)) <= int(window.group(1))


register_adapter(
    ADAPTER_NAME,
    adapter=GymResponsesAdapter,
    settings=GymResponsesSettings,
    endpoint="base_url",
    replace=True,
)
