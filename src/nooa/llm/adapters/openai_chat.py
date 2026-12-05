# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``openai-chat`` adapter: the OpenAI Chat Completions API, through the ``openai`` SDK.

It serves OpenAI and every server that speaks the same API (Azure OpenAI's
v1 endpoint, OpenRouter, vLLM, SGLang, NVIDIA Inference Hub, Gemini's
OpenAI-compatible endpoint). ``OpenAIChatSettings`` is its config schema.

How the request maps onto Chat Completions:

- ``Instructions`` become a ``system`` (or ``developer``, see
  ``instruction_role``) message at their place in the turns.
- An ``Input`` becomes ``tool`` messages for its tool results, then one
  ``user`` message with the rest of its parts. Tool messages take only text,
  so media in a tool result go into that ``user`` message, each group after
  a line naming the tool call it belongs to.
- Images become ``image_url`` parts (data URL or link), audio
  ``input_audio`` parts (inline WAV or MP3), PDFs ``file`` parts (inline) and
  video ``video_url`` parts (a part some compatible servers such as vLLM take;
  OpenAI itself takes no video). Anything else fails with ``bad_request``
  before sending; the ``LLM`` class's history rule already replaced media the
  model can't take with a note. Two ``vendor_metadata`` keys are read: an
  image's ``detail`` (``auto``, ``low`` or ``high``; other values are not
  sent) and a PDF's ``filename`` (default ``document.pdf``).
- An ``Output`` becomes an ``assistant`` message with its text parts joined
  by a newline and its tool calls (arguments sent exactly as the model wrote
  them). OpenAI itself returns no reasoning to send back; a ``Reasoning``
  part without ``native`` data is left out.
- Compatible servers add fields the API does not define, to the assistant
  message (such as ``reasoning_content`` or ``reasoning_details``) or to a
  tool call (such as ``extra_content``, where Gemini keeps its thought
  signature). The adapter keeps every such field it does not know, with its
  value as received: message fields in the ``native`` data of a
  ``Reasoning`` part, tool-call fields in the ``ToolCall``'s ``native`` data.
  It sends them back unchanged in the assistant message of a later request;
  the ``LLM`` class's history rule drops them when another adapter or model
  wrote the output.
- ``CacheBoundary`` sends nothing by default: OpenAI caches long prompt
  prefixes on its own. With ``prompt_cache_options`` in ``explicit`` mode,
  the last content part before each boundary gets an explicit
  ``prompt_cache_breakpoint``; the API takes at most four per request, so
  only the last four boundaries are marked.
- An ``output_type`` becomes a strict ``json_schema`` response format when
  the capabilities list ``json_schema``, else ``json_object`` with the schema
  in a last instruction message when they list ``json_object``, else only
  that instruction. The answer is validated into the type; a reply that calls
  tools is not the answer yet, so its ``parsed`` is ``None``.

A tool call without an id (some compatible servers send none) gets
``call_<n>``, ``n`` being its position in the reply, so its tool result can
name it. The finish reason is ``tool_calls`` when the reply calls tools,
``length`` when it was cut off at the reply ceiling, ``stop`` for ``stop``
and ``error`` for anything else (the content filter, no reason or one the
API does not define). A reply that does not have the shape of the API's
response fails with ``bad_request``.

Retries are the ``LLM`` class's job: the SDK clients are built with
``max_retries=0``.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Literal

import httpx
import openai
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from nooa.llm.capabilities import Capabilities
from nooa.llm.errors import FailureKind, LLMFailure
from nooa.llm.types import (
    CacheBoundary,
    Content,
    FinishReason,
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    Reasoning,
    Text,
    ToolCall,
    ToolResult,
)
from nooa.media import Audio, File, Image, Media, Video

__all__ = ["ADAPTER_NAME", "OpenAIChatAdapter", "OpenAIChatSettings", "PromptCacheOptions"]

ADAPTER_NAME = "openai-chat"
_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_AUDIO_FORMATS = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
}
_STRUCTURED_FORMATS = frozenset({"json_schema", "json_object"})
_MAX_BREAKPOINTS = 4  # explicit prompt_cache_breakpoint marks the API takes per request


class PromptCacheOptions(BaseModel):
    """The request's ``prompt_cache_options``.

    ``mode`` ``explicit`` turns OpenAI's own (implicit) breakpoint off; the
    adapter then marks the end of the prompt before each ``CacheBoundary``.
    Fields left ``None`` are not sent.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["implicit", "explicit"] | None = None
    ttl: Literal["30m"] | None = None


class OpenAIChatSettings(BaseModel):
    """The ``openai-chat`` config schema: the settings of one entry, in OpenAI's terms.

    Sampling, reasoning and the reply ceiling are fixed here, when the LLM is
    loaded; a request never changes them. Settings left ``None`` are not sent,
    so the server's default applies.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1, description="Model name the server knows")
    base_url: str = Field(default=_DEFAULT_BASE_URL, min_length=1)
    api_key_env: str | None = Field(
        default="OPENAI_API_KEY",
        description="Environment variable holding the API key; None for servers without keys",
    )
    organization: str | None = None
    project: str | None = None
    timeout: float = Field(default=600.0, gt=0, description="Seconds per request")
    default_headers: dict[str, str] = Field(default_factory=dict)

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    stop: tuple[str, ...] = ()
    seed: int | None = None
    max_completion_tokens: int | None = Field(default=None, gt=0, description="Reply ceiling")
    max_tokens_field: Literal["max_completion_tokens", "max_tokens"] = Field(
        default="max_completion_tokens",
        description="Request field the reply ceiling goes in; older servers take max_tokens",
    )
    reasoning_effort: str | None = Field(default=None, min_length=1)
    verbosity: Literal["low", "medium", "high"] | None = None
    instruction_role: Literal["system", "developer"] = "system"
    parallel_tool_calls: bool | None = None
    service_tier: str | None = None
    prompt_cache_options: PromptCacheOptions | None = Field(
        default=None,
        description="Prompt caching options; mode explicit marks each CacheBoundary",
    )
    prompt_cache_retention: Literal["in_memory", "24h"] | None = None
    store: bool | None = None
    safety_identifier: str | None = Field(default=None, min_length=1)
    metadata: dict[str, str] | None = None
    extra_body: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra request fields for compatible servers, sent as given",
    )

    @field_validator("base_url")
    @classmethod
    def _strip_slash(cls, value: str) -> str:
        return value.rstrip("/")


class OpenAIChatAdapter:
    """Adapter for the OpenAI Chat Completions API; see the module docstring.

    The API key is read from ``settings.api_key_env`` here, once; a missing
    key raises ``LLMFailure`` of kind ``config``. So do capabilities this
    adapter can't send (audio or PDFs as links, unknown structured-output
    formats). ``http_client`` and ``sync_http_client`` replace the SDK's own
    HTTP clients, for shared connection pools and for tests.
    """

    def __init__(
        self,
        settings: OpenAIChatSettings,
        capabilities: Capabilities,
        *,
        http_client: httpx.AsyncClient | None = None,
        sync_http_client: httpx.Client | None = None,
    ) -> None:
        _check_capabilities(capabilities)
        api_key = "no-key"  # the SDK needs some key; each request then drops the header
        if settings.api_key_env is not None:
            api_key = os.environ.get(settings.api_key_env, "")
            if not api_key:
                raise LLMFailure(
                    "config",
                    f"{ADAPTER_NAME}: the API key variable {settings.api_key_env} is not set",
                )
        options: dict[str, Any] = {
            "api_key": api_key,
            "organization": settings.organization,
            "project": settings.project,
            "base_url": settings.base_url,
            "timeout": settings.timeout,
            "max_retries": 0,  # the LLM class is the only retry owner
            "default_headers": settings.default_headers or None,
        }
        self.settings = settings
        self.capabilities = capabilities
        self.replay_scope = f"{ADAPTER_NAME}:{settings.base_url}:{settings.model}"
        self._client = openai.AsyncOpenAI(**options, http_client=http_client)
        self._sync_client = openai.OpenAI(**options, http_client=sync_http_client)

    async def send(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` as one Chat Completions call."""
        body = self._body(request)
        try:
            completion = await self._client.chat.completions.create(**body)
        except (openai.OpenAIError, httpx.HTTPError) as exc:
            raise _failure(exc, request) from exc
        return self._response(request, completion)

    def send_sync(self, request: LLMRequest) -> LLMResponse:
        """Blocking twin of ``send``."""
        body = self._body(request)
        try:
            completion = self._sync_client.chat.completions.create(**body)
        except (openai.OpenAIError, httpx.HTTPError) as exc:
            raise _failure(exc, request) from exc
        return self._response(request, completion)

    # ---- request ----

    def _body(self, request: LLMRequest) -> dict[str, Any]:
        """The keyword arguments of ``chat.completions.create`` for ``request``."""
        settings = self.settings
        messages: list[dict[str, Any]] = []
        options = settings.prompt_cache_options
        explicit_cache = options is not None and options.mode == "explicit"
        marks: list[dict[str, Any]] = []
        for turn in request.turns:
            if isinstance(turn, Instructions):
                messages.append({"role": settings.instruction_role, "content": turn.text})
            elif isinstance(turn, Input):
                messages.extend(_input_messages(turn))
            elif isinstance(turn, Output):
                message = _assistant_message(turn)
                if message is not None:
                    messages.append(message)
            elif isinstance(turn, CacheBoundary) and explicit_cache:
                part = _mark_cache_breakpoint(messages)
                if part is not None and all(part is not mark for mark in marks):
                    marks.append(part)
            # otherwise OpenAI caches prompt prefixes on its own
        _keep_last_breakpoints(marks)
        body: dict[str, Any] = {"model": settings.model, "messages": messages}
        if request.tools:
            body["tools"] = [_tool(tool) for tool in request.tools]
            body["tool_choice"] = _tool_choice(request.tool_choice)
            if settings.parallel_tool_calls is not None:
                body["parallel_tool_calls"] = settings.parallel_tool_calls
        if request.output_type is not None:
            self._structured_output(request.output_type, body)
        for key in (
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "reasoning_effort",
            "verbosity",
            "service_tier",
            "prompt_cache_retention",
            "store",
            "safety_identifier",
            "metadata",
        ):
            value = getattr(settings, key)
            if value is not None:
                body[key] = value
        if options is not None and (cache := options.model_dump(exclude_none=True)):
            body["prompt_cache_options"] = cache
        if settings.stop:
            body["stop"] = list(settings.stop)
        if settings.max_completion_tokens is not None:
            body[settings.max_tokens_field] = settings.max_completion_tokens
        if settings.extra_body:
            body["extra_body"] = settings.extra_body
        if settings.api_key_env is None:
            body["extra_headers"] = {"Authorization": openai.omit}
        return body

    def _structured_output(self, output_type: type[BaseModel], body: dict[str, Any]) -> None:
        schema = output_type.model_json_schema()
        formats = self.capabilities.structured_output
        if "json_schema" in formats:
            strict = _strict_schema(schema)
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": _schema_name(output_type),
                    "schema": strict if strict is not None else schema,
                    "strict": strict is not None,
                },
            }
            return
        if "json_object" in formats:
            body["response_format"] = {"type": "json_object"}
        body["messages"].append(
            {
                "role": self.settings.instruction_role,
                "content": "Answer with only one JSON object that fits this JSON schema, "
                "with no other text:\n" + json.dumps(schema),
            }
        )

    # ---- response ----

    def _response(self, request: LLMRequest, completion: Any) -> LLMResponse:
        """The response for ``completion``; a reply without the API's shape is ``bad_request``.

        The SDK does not validate replies, so the mapping checks the shape it
        reads, and the reply's values are validated as they go into the
        response's types. Any other exception is a bug and propagates.
        """
        try:
            return self._map_response(request, completion)
        except ValidationError as exc:
            raise _bad_shape(f"{exc.error_count()} invalid value(s): {exc}") from exc

    def _map_response(self, request: LLMRequest, completion: Any) -> LLMResponse:
        choices = getattr(completion, "choices", None)
        if not isinstance(choices, list):
            raise _bad_shape("no list of choices")
        if not choices:
            raise LLMFailure("bad_request", f"{ADAPTER_NAME}: the server returned no choices")
        choice = choices[0]
        message = getattr(choice, "message", None)
        if not isinstance(message, BaseModel):  # the SDK keeps a value it can't read as is
            raise _bad_shape("a choice without a message")
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls is not None and not isinstance(tool_calls, list):
            raise _bad_shape("tool_calls that are not a list")
        content = getattr(message, "content", None)
        refusal = getattr(message, "refusal", None)
        parts: list[Text | ToolCall | Reasoning] = []
        extras = _extras(message)
        reasoning = _reasoning_text(extras)
        if reasoning or extras:
            parts.append(Reasoning(text=reasoning, native=extras or None))
        if content:
            parts.append(Text(text=content))
        elif refusal:
            parts.append(Text(text=refusal))
        for index, call in enumerate(tool_calls or []):
            function = getattr(call, "function", None)
            if function is None:  # a custom (non-function) tool call; NOOA tools are functions
                continue
            parts.append(
                ToolCall(
                    id=getattr(call, "id", None) or f"call_{index}",
                    name=getattr(function, "name", None),
                    arguments=getattr(function, "arguments", None),
                    native=_extras(call) or None,
                )
            )
        has_calls = any(isinstance(p, ToolCall) for p in parts)
        reason = getattr(choice, "finish_reason", None)
        finish = _finish_reason(reason, has_calls)
        parsed = None
        if request.output_type is not None and not has_calls:
            parsed = _parse(
                request.output_type, content, refusal, finish, reason == "content_filter"
            )
        return LLMResponse(
            output=Output(parts=tuple(parts), replay_scope=self.replay_scope),
            parsed=parsed,
            raw_response=completion,
            finish_reason=finish,
            usage=_usage(getattr(completion, "usage", None)),
            model_name=getattr(completion, "model", None) or self.settings.model,
        )


def _bad_shape(detail: str) -> LLMFailure:
    return LLMFailure(
        "bad_request", f"{ADAPTER_NAME}: the server's reply does not have the API's shape: {detail}"
    )


# ---- capabilities ----


def _check_capabilities(capabilities: Capabilities) -> None:
    """Raise ``config`` when ``capabilities`` list something this adapter can't send."""
    media = capabilities.media
    problems = []
    if media.audio is not None and media.audio.url:
        problems.append("audio as links (the API takes audio inline only)")
    if media.pdf is not None and media.pdf.url:
        problems.append("PDFs as links (the API takes PDFs inline only)")
    unknown = sorted(set(capabilities.structured_output) - _STRUCTURED_FORMATS)
    if unknown:
        problems.append(f"structured-output formats {', '.join(unknown)}")
    if problems:
        raise LLMFailure(
            "config", f"{ADAPTER_NAME} can't send what the capabilities list: {'; '.join(problems)}"
        )


# ---- request helpers ----


def _input_messages(turn: Input) -> list[dict[str, Any]]:
    """Tool messages for the tool results, then one user message with the rest."""
    messages: list[dict[str, Any]] = []
    user: list[dict[str, Any]] = []
    for part in turn.parts:
        if not isinstance(part, ToolResult):
            user.append(_content_part(part))
            continue
        if isinstance(part.content, str):
            messages.append(_tool_message(part.tool_call_id, part.content))
            continue
        texts = [item for item in part.content if isinstance(item, str)]
        media = [item for item in part.content if not isinstance(item, str)]
        text = "\n".join(texts)
        if media:
            note = "[the media of this result follow in the next user message]"
            text = f"{text}\n{note}" if text else note
            user.append({"type": "text", "text": f"[media of tool result {part.tool_call_id}]"})
            user.extend(_content_part(item) for item in media)
        messages.append(_tool_message(part.tool_call_id, text))
    if user:
        messages.append({"role": "user", "content": user})
    return messages


def _tool_message(tool_call_id: str, text: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": tool_call_id, "content": text}


def _content_part(item: Content) -> dict[str, Any]:
    """One user-message content part for a text or media item."""
    if isinstance(item, str):
        return {"type": "text", "text": item}
    inline = item.data_url[:5].lower() == "data:"
    if isinstance(item, Image):
        image: dict[str, Any] = {"url": item.data_url}
        detail = item.vendor_metadata.get("detail")
        if detail in ("auto", "low", "high"):
            image["detail"] = detail
        return {"type": "image_url", "image_url": image}
    if isinstance(item, Audio):
        audio_format = _AUDIO_FORMATS.get(item.media_type.lower())
        if not inline or audio_format is None:
            raise _unsendable(item, "audio must be inline WAV or MP3")
        return {
            "type": "input_audio",
            "input_audio": {"data": _base64(item), "format": audio_format},
        }
    if isinstance(item, Video):
        return {"type": "video_url", "video_url": {"url": item.data_url}}
    if isinstance(item, File) and item.media_type.lower() == "application/pdf":
        if not inline:
            raise _unsendable(item, "PDFs must be inline")
        filename = str(item.vendor_metadata.get("filename") or "document.pdf")
        return {"type": "file", "file": {"filename": filename, "file_data": item.data_url}}
    raise _unsendable(item, "the API takes no such content")


def _unsendable(item: Media, reason: str) -> LLMFailure:
    return LLMFailure("bad_request", f"{ADAPTER_NAME} can't send {item!r}: {reason}")


def _base64(item: Media) -> str:
    return item.data_url.split(",", 1)[1]


def _assistant_message(turn: Output) -> dict[str, Any] | None:
    """The assistant message for an earlier output, with the server's own fields put back.

    Text parts are joined by a newline. Reasoning without ``native`` data is
    left out.
    """
    text = "\n".join(part.text for part in turn.parts if isinstance(part, Text))
    calls = []
    for part in turn.parts:
        if isinstance(part, ToolCall):
            call = {
                "id": part.id,
                "type": "function",
                "function": {"name": part.name, "arguments": part.arguments},
            }
            if isinstance(part.native, Mapping):
                call = {**_plain(part.native), **call}
            calls.append(call)
    if not text and not calls:
        return None  # it held only reasoning, which needs a message to go with
    message: dict[str, Any] = {}
    for part in turn.parts:
        if isinstance(part, Reasoning) and isinstance(part.native, Mapping):
            message.update(_plain(part.native))
    message.update({"role": "assistant", "content": text or None})
    if calls:
        message["tool_calls"] = calls
    return message


def _plain(value: Any) -> Any:
    """A JSON value of ``native`` data (kept frozen) as plain dicts and lists."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


_BREAKPOINT_PARTS = frozenset({"text", "image_url", "input_audio", "file"})


def _mark_cache_breakpoint(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Put an explicit ``prompt_cache_breakpoint`` on the last content part of ``messages``.

    Text content becomes one text part, so it can carry the mark. Parts that
    can't carry one (``video_url``) and messages without content are passed
    over; with nothing to mark, nothing changes. Returns the marked part.
    """
    for message in reversed(messages):
        content = message.get("content")
        if isinstance(content, str) and content:
            content = message["content"] = [{"type": "text", "text": content}]
        if not isinstance(content, list):
            continue
        for part in reversed(content):
            if part.get("type") in _BREAKPOINT_PARTS:
                part["prompt_cache_breakpoint"] = {"mode": "explicit"}
                return part
    return None


def _keep_last_breakpoints(marks: list[dict[str, Any]]) -> None:
    """Take the mark off all but the last ``_MAX_BREAKPOINTS`` of ``marks`` (in prompt order).

    The API takes at most four breakpoints per request; the last ones cover
    the longest prefixes, so they are the ones kept.
    """
    for part in marks[: max(0, len(marks) - _MAX_BREAKPOINTS)]:
        part.pop("prompt_cache_breakpoint", None)


def _tool(tool: Any) -> dict[str, Any]:
    if not _TOOL_NAME.fullmatch(tool.name):
        raise LLMFailure(
            "bad_request",
            f"{ADAPTER_NAME}: tool name {tool.name!r} must be 1-64 letters, digits, '_' or '-'",
        )
    schema = tool.parameters_model.model_json_schema()
    strict = _strict_schema(schema)
    function: dict[str, Any] = {
        "name": tool.name,
        "description": tool.description,
        "parameters": strict if strict is not None else schema,
    }
    if strict is not None:
        function["strict"] = True
    return {"type": "function", "function": function}


def _tool_choice(choice: str) -> Any:
    if choice in ("auto", "required", "none"):
        return choice
    return {"type": "function", "function": {"name": choice}}


class _NotStrict(Exception):
    """The schema can't be sent in strict mode."""


def _strict_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
    """``schema`` made fit for strict mode, or ``None`` when it can't be.

    Strict mode needs every object to list all its properties as required and
    to forbid others. Like the openai SDK's own conversion, this walks only
    the schema's keywords (``$defs``, ``properties``, ``items``, ``anyOf``,
    ``allOf``), sets ``additionalProperties: false`` on nodes of type
    ``object``, drops ``null`` defaults and replaces a ``$ref`` that has other
    keys beside it (a nested model with a description, or the root of a
    recursive model) with the schema it points to. Unlike the SDK it does not
    make optional fields required, which would change the type: a schema with
    optional fields or open objects (such as ``dict`` fields), or a ``$ref``
    with other keys inside the schema it points to, is sent as it is,
    without strict mode. Plain ``$ref`` nodes are kept, so recursive models
    stay strict.
    """
    root = json.loads(json.dumps(schema))  # a deep copy; the walk changes it in place
    try:
        return _strict_node(root, root, ())
    except _NotStrict:
        return None


def _strict_node(node: Any, root: dict[str, Any], expanding: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(node, dict):
        raise _NotStrict("a schema that is not an object")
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
    for keyword in ("anyOf", "allOf"):
        variants = node.get(keyword)
        if isinstance(variants, list):
            node[keyword] = [_strict_node(sub, root, expanding) for sub in variants]
    all_of = node.get("allOf")
    if isinstance(all_of, list) and len(all_of) == 1:
        node.pop("allOf")
        node.update(all_of[0])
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


def _schema_name(output_type: type[BaseModel]) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]", "_", output_type.__name__)[:64]
    return name or "answer"


# ---- response helpers ----


def _extras(item: Any) -> dict[str, Any]:
    """The fields of a reply object that the API does not define, as received.

    Fields whose value is ``null`` carry nothing and are left out.
    """
    extra = getattr(item, "model_extra", None) or {}
    return {key: value for key, value in extra.items() if value is not None}


def _reasoning_text(extras: Mapping[str, Any]) -> str:
    """Readable reasoning that compatible servers add to the message, if any.

    vLLM and SGLang call it ``reasoning_content``, OpenRouter ``reasoning``.
    """
    for key in ("reasoning_content", "reasoning"):
        value = extras.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _finish_reason(reason: object, has_tool_calls: bool) -> FinishReason:
    """The finish reason; ``error`` for the content filter or an unknown reason.

    A missing reason counts as a normal stop: some compatible servers leave it out.
    """
    if reason == "length":
        return "length"
    if reason == "content_filter":
        return "error"
    if has_tool_calls:
        return "tool_calls"  # some compatible servers say "stop" (or nothing) with tool calls
    if reason in (None, "stop", "tool_calls", "function_call"):
        return "stop"
    return "error"


def _parse(
    output_type: type[BaseModel],
    content: str | None,
    refusal: str | None,
    finish: FinishReason,
    filtered: bool,
) -> BaseModel:
    """The answer validated into ``output_type``, or the failure that explains why not."""
    if refusal and not content:
        raise LLMFailure("bad_request", f"{ADAPTER_NAME}: the model refused: {refusal}")
    text = _strip_fence(content or "")
    try:
        return output_type.model_validate_json(text)
    except ValidationError as exc:
        if finish == "length":
            raise LLMFailure(
                "output_limit",
                f"{ADAPTER_NAME}: the answer was cut off at the reply ceiling "
                f"before it fit {output_type.__name__}",
            ) from exc
        if filtered:
            raise LLMFailure(
                "bad_request",
                f"{ADAPTER_NAME}: the content filter stopped the answer "
                f"before it fit {output_type.__name__}",
            ) from exc
        raise LLMFailure(
            "bad_request",
            f"{ADAPTER_NAME}: the answer does not fit {output_type.__name__}: "
            f"{exc.error_count()} validation error(s)",
        ) from exc


def _strip_fence(text: str) -> str:
    """The JSON inside a Markdown code fence, for answers without a response format."""
    match = re.fullmatch(r"\s*```(?:json)?\s*\n(.*)\n\s*```\s*", text, re.DOTALL)
    return match.group(1) if match else text


def _usage(usage: Any) -> LLMUsage | None:
    if usage is None:
        return None
    prompt = getattr(usage, "prompt_tokens_details", None)
    completion = getattr(usage, "completion_tokens_details", None)
    cost = (getattr(usage, "model_extra", None) or {}).get("cost")  # OpenRouter, in USD
    return LLMUsage(
        input_tokens=getattr(usage, "prompt_tokens", None) or 0,
        output_tokens=getattr(usage, "completion_tokens", None) or 0,
        cached_input_tokens=(getattr(prompt, "cached_tokens", None) or 0),
        cache_write_input_tokens=(getattr(prompt, "cache_write_tokens", None) or 0),
        reasoning_tokens=(getattr(completion, "reasoning_tokens", None) or 0),
        cost_usd=float(cost) if isinstance(cost, int | float) and cost >= 0 else 0.0,
    )


# ---- errors ----

_CODE_KINDS: dict[str, FailureKind] = {
    "context_length_exceeded": "context_window",
    "string_above_max_length": "context_window",
    "model_not_found": "config",
    "unsupported_parameter": "config",
    "unsupported_value": "config",
    "insufficient_quota": "config",
    "billing_hard_limit_reached": "config",
    "billing_not_active": "config",
    "invalid_image": "media_rejected",
    "invalid_image_format": "media_rejected",
    "invalid_image_url": "media_rejected",
    "image_parse_error": "media_rejected",
    "unsupported_image_media_type": "media_rejected",
    "image_content_policy_violation": "media_rejected",
    "image_too_large": "media_limit",
    "too_many_images": "media_limit",
}
_CONTEXT_PHRASES = (
    "maximum context length",
    "context length",
    "context_length",
    "context window",
    "prompt is too long",
    "too many tokens",
)


def _failure(exc: openai.OpenAIError | httpx.HTTPError, request: LLMRequest) -> LLMFailure:
    """The ``LLMFailure`` that stands for an SDK or HTTP exception.

    Only those are mapped; any other exception is a bug and propagates (the
    ``LLM`` class reports it).
    """
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        code, message = _error_details(exc.body)
        kind = _status_kind(status, code, message, request)
        if kind in ("transient", "timeout") and _should_not_retry(exc.response.headers):
            kind = "bad_request"
        detail = f": {message}" if message else ""
        return LLMFailure(
            kind,
            f"{ADAPTER_NAME}: HTTP {status}{f' {code}' if code else ''}{detail}",
            retry_after=_retry_after(exc.response.headers),
            status_code=status,
        )
    if isinstance(exc, (openai.APITimeoutError, httpx.TimeoutException)):
        return LLMFailure("timeout", f"{ADAPTER_NAME}: the request timed out")
    if isinstance(exc, (openai.APIConnectionError, httpx.TransportError)):
        cause = exc.__cause__ or exc
        return LLMFailure("transient", f"{ADAPTER_NAME}: connection failed: {cause}")
    return LLMFailure(
        "bad_request", f"{ADAPTER_NAME}: the call failed: {type(exc).__name__}: {exc}"
    )


def _should_not_retry(headers: Mapping[str, str]) -> bool:
    """True when the server says, with ``x-should-retry: false``, that a retry can't help.

    The SDK honours that header in its own retry loop. A status that is
    otherwise transient (408, 409, 5xx) then maps to ``bad_request``, which
    the ``LLM`` class does not retry; 429 stays ``rate_limit``.
    """
    return headers.get("x-should-retry", "").strip().lower() == "false"


def _error_details(body: object) -> tuple[str, str]:
    """The error code (or type) and message of an error body."""
    if isinstance(body, Mapping) and isinstance(body.get("error"), Mapping):
        body = body["error"]
    if not isinstance(body, Mapping):
        return "", str(body or "")
    code = body.get("code") or body.get("type") or ""
    message = body.get("message") or ""
    return str(code), str(message)


def _status_kind(status: int, code: str, message: str, request: LLMRequest) -> FailureKind:
    if code in _CODE_KINDS:
        return _CODE_KINDS[code]
    if status == 429:
        return "rate_limit"
    if status == 408:
        return "timeout"
    if status == 409 or status >= 500:
        return "transient"
    if status in (401, 403):
        return "auth"
    if status == 404:
        return "config"
    if status == 413:
        return "media_limit" if _has_media(request) else "context_window"
    text = message.lower()
    if any(phrase in text for phrase in _CONTEXT_PHRASES):
        return "context_window"
    if ("max_tokens" in text or "max_completion_tokens" in text) and (
        "too large" in text or "at most" in text or "exceed" in text
    ):
        return "config"  # the reply ceiling set at load is above what the model allows
    if "image" in text:
        if "too large" in text or "too many" in text or "exceed" in text:
            return "media_limit"
        if "invalid" in text or "unsupported" in text or "could not" in text:
            return "media_rejected"
    return "bad_request"


def _has_media(request: LLMRequest) -> bool:
    for turn in request.turns:
        if not isinstance(turn, Input):
            continue
        for part in turn.parts:
            content = part.content if isinstance(part, ToolResult) else (part,)
            if isinstance(content, tuple) and any(isinstance(c, Media) for c in content):
                return True
    return False


def _retry_after(headers: Mapping[str, str]) -> float | None:
    """Seconds to wait from ``retry-after-ms`` or ``retry-after`` (seconds or a date)."""
    raw_ms = headers.get("retry-after-ms")
    if raw_ms is not None:
        try:
            value = float(raw_ms) / 1000
        except ValueError:
            value = math.nan
        if math.isfinite(value) and value >= 0:
            return value
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        try:
            date = parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            return None
        if date.tzinfo is None:
            return None
        value = max(0.0, (date - datetime.now(UTC)).total_seconds())
    return value if math.isfinite(value) and value >= 0 else None
