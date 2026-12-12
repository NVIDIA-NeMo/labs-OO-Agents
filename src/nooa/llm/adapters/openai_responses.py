# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``openai-responses`` adapter: the OpenAI Responses API, through the ``openai`` SDK.

It serves OpenAI, Azure OpenAI's v1 endpoint and compatible servers that
speak the Responses API (such as vLLM). ``OpenAIResponsesSettings`` is its
config schema.

How the request maps onto the Responses API (every turn becomes items of
``input``; the top-level ``instructions`` field is not used, because it holds
one text and can't keep instructions at their place in the conversation):

- ``Instructions`` become a ``developer`` (or ``system``, see
  ``instruction_role``) message at their place in the turns.
- An ``Input`` becomes items in the order of its parts: each tool result a
  ``function_call_output`` item, and each run of other parts one ``user``
  message. A tool result's output is its text, or a list of ``input_text``,
  ``input_image`` and ``input_file`` parts when it holds media.
- Images become ``input_image`` parts (data URL or link) and PDFs
  ``input_file`` parts (inline data or a link). The API takes no audio or
  video in messages, so those fail with ``BadRequest`` before sending, as
  does anything else it can't take; the ``LLM`` class's history rule already
  replaced media the model can't take with a note.
- An ``Output`` this adapter produced is sent back as the items the API
  returned, exactly: assistant messages, ``function_call`` items and
  ``reasoning`` items (with their encrypted content). Each part's ``native``
  holds its item. Parts without ``native`` (another adapter or model wrote
  them) become an assistant message or a ``function_call`` item; reasoning
  without ``native`` can't be sent and is left out.
- With ``store`` off (the default) the API keeps nothing between calls, so
  the request asks for ``reasoning.encrypted_content`` when the model
  reasons (its capabilities list reasoning levels, or ``reasoning_effort``
  is set) or the request sends reasoning back; that is what lets earlier
  reasoning be sent back. A reasoning item without encrypted content (one
  received while ``store`` was on) can't be found by the API then, so it is
  left out. The condition assumes that a model without reasoning levels
  and without earlier reasoning does not reason: OpenAI rejects the request
  for encrypted reasoning on such models, so the adapter does not ask for
  it there.
- ``CacheBoundary`` sends nothing by default: OpenAI caches long prompt
  prefixes on its own. With ``prompt_cache_options`` in ``explicit`` mode,
  the last input content part before each boundary gets an explicit
  ``prompt_cache_breakpoint`` (assistant output can't carry one, so the mark
  goes on the last instruction, user message or tool output before it). The
  API takes at most four per request, so only the last four boundaries are
  marked.
- An ``output_type`` becomes a strict ``json_schema`` text format when the
  ``text_format`` setting is ``json_schema`` (and the schema allows strict
  mode), else ``json_object`` with the schema in a last instruction message
  when it is ``json_object``, else (unset) only that instruction. The answer is
  validated into the type; a reply that calls tools is not the answer yet,
  so its ``parsed`` is ``None``. The answer is the text of the reply's
  ``final_answer`` messages; without those, of its messages that are not
  ``commentary`` (newer models send commentary before the final answer),
  joined by a newline.

- Tools are sent as function tools; the model may call any of them (no
  ``tool_choice`` is sent, so the API's default ``auto`` applies).
- With the ``image_generation`` setting, the API's built-in
  ``image_generation`` tool is sent with every request (its options as
  given), and each ``image_generation_call`` in the reply becomes an
  ``Image`` part followed by an empty ``Text`` part whose ``native`` holds
  the call item without its image. An ``Output`` of this adapter sends that
  item back with the image of the ``Image`` before it, so the model can
  refer to images it made; other ``Image`` parts of an ``Output`` are not
  sent (the ``LLM`` class's history rule turns another model's media into a
  note).

A function call without a ``call_id`` (some compatible servers send none)
gets ``call_<n>``, ``n`` being its position among the reply's calls, so its
tool result can name it. A reply cut off at ``max_output_tokens`` raises
``OutputLimit`` and one the content filter stopped, or a refusal, raises
``Refused``, both with the reply so far as ``partial``; any other incomplete
reply (no reason, or one the API does not define) fails with ``BadRequest``.
A reply that does not have the shape of the API's response fails with
``BadRequest``: a body
that is not a response object, ``output`` that is not a list, a status other
than ``completed``, ``incomplete`` or ``failed`` (such as a background
response still ``queued`` or ``in_progress``, or ``cancelled``), or a
``failed`` status without an error. Any other exception in the mapping is a
bug and propagates.

``prompt_cache_key`` is sent with every request: OpenAI routes requests with
the same key and prompt prefix to the same cache. When the setting is unset,
each adapter instance makes its own random key, so each loaded ``LLM`` gets
its own cache routing; an entry that sets the key shares it.

Retries are the ``LLM`` class's job: the SDK clients are built with
``max_retries=0``. HTTP clients passed in are borrowed: the adapter never
closes them, so several adapters can share one connection pool
(``connection_options`` builds such a pair).
"""

from __future__ import annotations

import math
import uuid
from typing import Any, Literal

import httpx
import openai
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from nooa._immutable_json import json_containers
from nooa.llm.adapters._openai_common import (
    CODE_FAILURES,
    DEFAULT_BASE_URL,
    PromptCacheOptions,
    client_options,
    connection_options,
    failure,
    parse_answer,
)
from nooa.llm.adapters._openai_schema import schema_name, strict_schema
from nooa.llm.adapters._shared import (
    check_tool_name,
    json_instruction,
    keep_last_breakpoints,
)
from nooa.llm.capabilities import Capabilities, normalized_mime
from nooa.llm.errors import (
    BadRequest,
    CallTimeout,
    ConfigError,
    ModelError,
    OutputLimit,
    RateLimited,
    Refused,
    Transient,
)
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
    ToolCall,
    ToolResult,
)
from nooa.media import Audio, File, Image, Media, Video

__all__ = ["OpenAIResponsesAdapter", "OpenAIResponsesSettings", "connection_options"]

ADAPTER_NAME = "openai-responses"
_PDF = "application/pdf"
_MAX_CACHE_BREAKPOINTS = 4
"""The most explicit ``prompt_cache_breakpoint`` marks the API takes per request."""
_IMAGE_DETAILS = frozenset({"auto", "low", "high", "original"})
_IMAGE_TYPES = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}
_ENCRYPTED_REASONING = "reasoning.encrypted_content"
_DONE_STATUSES = frozenset({"completed", "incomplete"})


class OpenAIResponsesSettings(BaseModel):
    """The ``openai-responses`` config schema: the settings of one entry, in OpenAI's terms.

    Sampling, reasoning and the reply ceiling are fixed here, when the LLM is
    loaded; a request never changes them. Settings left ``None`` are not sent,
    so the server's default applies.

    ``prompt_cache_retention`` is deprecated by the API in favour of
    ``prompt_cache_options.ttl``; it is kept because it is the only way to ask
    for 24-hour retention. Not offered: ``max_tool_calls`` (it limits the
    API's built-in tools, which this adapter never sends) and
    ``top_logprobs`` (the response carries no log probabilities). Other
    request fields can go in ``extra_body``.

    ``text_format`` is how an ``output_type`` is asked for: ``json_schema``
    (a strict schema where the schema allows it), ``json_object``, or unset
    (only an instruction with the schema). ``image_generation`` holds the
    options of the API's ``image_generation`` tool (``{}`` for its defaults);
    set, the model may generate images.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1, description="Model name the server knows")
    base_url: str = Field(default=DEFAULT_BASE_URL, min_length=1)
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
    max_output_tokens: int | None = Field(default=None, gt=0, description="Reply ceiling")
    reasoning_effort: str | None = Field(default=None, min_length=1)
    reasoning_summary: Literal["auto", "concise", "detailed"] | None = Field(
        default=None, description="Ask for a readable summary of the reasoning"
    )
    reasoning_context: Literal["auto", "current_turn", "all_turns"] | None = Field(
        default=None, description="Which earlier reasoning items the model sees on later turns"
    )
    reasoning_mode: str | None = Field(
        default=None, min_length=1, description="Reasoning execution mode, such as standard or pro"
    )
    verbosity: Literal["low", "medium", "high"] | None = None
    instruction_role: Literal["developer", "system"] = "developer"
    store: bool = Field(
        default=False,
        description="Let the server keep responses; off, earlier reasoning is sent back encrypted",
    )
    truncation: Literal["auto", "disabled"] | None = None
    parallel_tool_calls: bool | None = None
    service_tier: Literal["auto", "default", "flex", "scale", "priority", "fast"] | None = None
    prompt_cache_options: PromptCacheOptions | None = Field(
        default=None,
        description="Prompt caching options; mode explicit marks each CacheBoundary",
    )
    prompt_cache_retention: Literal["in_memory", "24h"] | None = None
    prompt_cache_key: str | None = Field(
        default=None,
        min_length=1,
        description="Groups requests for prompt caching; unset, each adapter makes its own",
    )
    text_format: Literal["json_schema", "json_object"] | None = Field(
        default=None, description="How an output type is asked for; unset, by instruction only"
    )
    image_generation: dict[str, Any] | None = Field(
        default=None,
        description="Options of the image_generation tool; set, the model may generate images",
    )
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


class OpenAIResponsesAdapter:
    """Adapter for the OpenAI Responses API; see the module docstring.

    The API key is read from ``settings.api_key_env`` here, once; a missing
    key raises ``ConfigError``. So do capabilities this
    adapter can't serve (audio or video input, media output other than
    images, or image output without the ``image_generation`` setting).
    ``http_client`` and ``sync_http_client`` replace the SDK's own HTTP
    clients, for shared connection pools and for tests; the adapter never
    closes them.
    """

    def __init__(
        self,
        settings: OpenAIResponsesSettings,
        capabilities: Capabilities,
        *,
        http_client: httpx.AsyncClient | None = None,
        sync_http_client: httpx.Client | None = None,
    ) -> None:
        _check_capabilities(capabilities, settings)
        options = client_options(ADAPTER_NAME, settings)  # SDK retries off
        self.settings = settings
        self.capabilities = capabilities
        self._prompt_cache_key = settings.prompt_cache_key or uuid.uuid4().hex
        self._client = openai.AsyncOpenAI(**options, http_client=http_client)
        self._sync_client = openai.OpenAI(**options, http_client=sync_http_client)

    def send(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` as one Responses API call."""
        body = self._body(request)
        try:
            response = self._sync_client.responses.create(**body)
        except (openai.OpenAIError, httpx.HTTPError) as exc:
            raise _failure(exc, request) from exc
        return self._response(request, response)

    async def asend(self, request: LLMRequest) -> LLMResponse:
        """Async twin of ``send``."""
        body = self._body(request)
        try:
            response = await self._client.responses.create(**body)
        except (openai.OpenAIError, httpx.HTTPError) as exc:
            raise _failure(exc, request) from exc
        return self._response(request, response)

    # ---- request ----

    def _body(self, request: LLMRequest) -> dict[str, Any]:
        """The keyword arguments of ``responses.create`` for ``request``."""
        settings = self.settings
        items: list[dict[str, Any]] = []
        options = settings.prompt_cache_options
        explicit_cache = options is not None and options.mode == "explicit"
        marks: list[dict[str, Any]] = []
        for turn in request.turns:
            if isinstance(turn, Instructions):
                items.append(_message(settings.instruction_role, turn.text))
            elif isinstance(turn, Input):
                items.extend(_input_items(turn))
            elif isinstance(turn, Output):
                items.extend(_output_items(turn, settings.store))
            elif isinstance(turn, CacheBoundary) and explicit_cache:
                part = _mark_cache_breakpoint(items)
                if part is not None and all(part is not mark for mark in marks):
                    marks.append(part)
            # otherwise OpenAI caches prompt prefixes on its own
        keep_last_breakpoints(marks, "prompt_cache_breakpoint", _MAX_CACHE_BREAKPOINTS)
        body: dict[str, Any] = {"model": settings.model, "input": items, "store": settings.store}
        tools = [_tool(tool) for tool in request.tools]
        if settings.image_generation is not None:
            tools.append({**settings.image_generation, "type": "image_generation"})
        if tools:
            body["tools"] = tools
            if settings.parallel_tool_calls is not None:
                body["parallel_tool_calls"] = settings.parallel_tool_calls
        text: dict[str, Any] = {}
        if request.output_type is not None:
            self._structured_output(request.output_type, body, text)
        if settings.verbosity is not None:
            text["verbosity"] = settings.verbosity
        if text:
            body["text"] = text
        reasoning: dict[str, Any] = {}
        if settings.reasoning_effort is not None:
            reasoning["effort"] = settings.reasoning_effort
        if settings.reasoning_summary is not None:
            reasoning["summary"] = settings.reasoning_summary
        if settings.reasoning_context is not None:
            reasoning["context"] = settings.reasoning_context
        if settings.reasoning_mode is not None:
            reasoning["mode"] = settings.reasoning_mode
        if reasoning:
            body["reasoning"] = reasoning
        replays_reasoning = any(item.get("type") == "reasoning" for item in items)
        if not settings.store and (self._reasons() or replays_reasoning):
            body["include"] = [_ENCRYPTED_REASONING]
        for key in (
            "temperature",
            "top_p",
            "max_output_tokens",
            "truncation",
            "service_tier",
            "prompt_cache_retention",
            "safety_identifier",
            "metadata",
        ):
            value = getattr(settings, key)
            if value is not None:
                body[key] = value
        body["prompt_cache_key"] = self._prompt_cache_key
        if options is not None and (cache := options.model_dump(exclude_none=True)):
            body["prompt_cache_options"] = cache
        if settings.extra_body:
            body["extra_body"] = settings.extra_body
        if settings.api_key_env is None:
            body["extra_headers"] = {"Authorization": openai.omit}
        return body

    def _reasons(self) -> bool:
        """Whether the model reasons: it lists reasoning levels, or one is set.

        Only then is encrypted reasoning asked for; OpenAI rejects the request
        for it on models that don't reason. This assumes the capabilities of a
        reasoning model list its reasoning levels.
        """
        return (
            bool(self.capabilities.reasoning_levels) or self.settings.reasoning_effort is not None
        )

    def _structured_output(
        self, output_type: type[BaseModel], body: dict[str, Any], text: dict[str, Any]
    ) -> None:
        schema = output_type.model_json_schema()
        output_format = self.settings.text_format
        if output_format == "json_schema":
            strict = strict_schema(schema)
            text["format"] = {
                "type": "json_schema",
                "name": schema_name(output_type),
                "schema": strict if strict is not None else schema,
                "strict": strict is not None,
            }
            return
        if output_format == "json_object":
            text["format"] = {"type": "json_object"}
        body["input"].append(_message(self.settings.instruction_role, json_instruction(schema)))

    # ---- response ----

    def _response(self, request: LLMRequest, response: Any) -> LLMResponse:
        """The response for ``response``; a reply without the API's shape is ``BadRequest``.

        The SDK does not validate replies, so the mapping checks the shape it
        reads, and the reply's values are validated as they go into the
        response's types. Any other exception is a bug and propagates.
        """
        try:
            return self._map_response(request, response)
        except ValidationError as exc:
            raise _bad_shape(f"{exc.error_count()} invalid value(s): {exc}") from exc

    def _map_response(self, request: LLMRequest, response: Any) -> LLMResponse:
        if not isinstance(response, BaseModel):  # the SDK keeps a body it can't read as is
            raise _bad_shape("the body is not a response object")
        status = getattr(response, "status", None)
        if status == "failed":
            error = getattr(response, "error", None)
            if error is None:
                raise _bad_shape("a failed response without an error")
            raise _response_failure(error)
        if status is not None and status not in _DONE_STATUSES:
            raise _bad_shape(f"the response is {status}, not completed")
        output = getattr(response, "output", None)
        if not isinstance(output, list):
            raise _bad_shape("no list of output items")
        parts: list[OutputPart] = []
        answer: list[tuple[str | None, str]] = []
        refusal = ""
        calls = 0
        for item in output:
            kind = getattr(item, "type", None)
            if kind == "message":
                text, item_refusal = _message_text(item)
                answer.append((getattr(item, "phase", None), text))
                refusal = refusal or item_refusal
                parts.append(Text(text=text or item_refusal, native=_native(item)))
            elif kind == "function_call":
                native = _native(item)
                call_id = getattr(item, "call_id", None) or f"call_{calls}"
                native["call_id"] = call_id  # sent back with the id its tool result names
                parts.append(
                    ToolCall(
                        id=call_id,
                        name=getattr(item, "name", None),
                        arguments=getattr(item, "arguments", None),
                        native=native,
                    )
                )
                calls += 1
            elif kind == "reasoning":
                parts.append(Reasoning(text=_reasoning_text(item), native=_native(item)))
            elif kind == "image_generation_call":
                parts.extend(self._image_parts(item))
            # other items are built-in tools this adapter never asks for
        result = LLMResponse(
            output=Output(parts=tuple(parts)),
            raw_response=response,
            usage=_usage(getattr(response, "usage", None)),
            model_name=getattr(response, "model", None) or self.settings.model,
        )
        if status == "incomplete":
            reason = _incomplete_reason(response)
            if reason == "max_output_tokens":
                raise OutputLimit(
                    f"{ADAPTER_NAME}: the reply was cut off at the reply ceiling", partial=result
                )
            if reason == "content_filter":
                raise Refused(
                    f"{ADAPTER_NAME}: the content filter stopped the reply",
                    reason="content_filter",
                    partial=result,
                )
            raise BadRequest(f"{ADAPTER_NAME}: the reply is incomplete (reason: {reason})")
        if refusal:
            raise Refused(
                f"{ADAPTER_NAME}: the model refused: {refusal}", reason=refusal, partial=result
            )
        if request.output_type is None or calls:
            return result
        parsed = parse_answer(ADAPTER_NAME, request.output_type, _answer_text(answer))
        return result.model_copy(update={"parsed": parsed})

    def _image_parts(self, item: Any) -> list[OutputPart]:
        """The ``Image`` of an ``image_generation_call`` item and the item without its image."""
        data = getattr(item, "result", None)
        if not isinstance(data, str) or not data:
            raise _bad_shape("an image_generation_call without an image")
        output_format = getattr(item, "output_format", None)
        if output_format not in _IMAGE_TYPES:
            output_format = (self.settings.image_generation or {}).get("output_format", "png")
        media_type = _IMAGE_TYPES.get(str(output_format), "image/png")
        native = _native(item)
        native.pop("result", None)
        return [
            Image(data_url=f"data:{media_type};base64,{data}", media_type=media_type),
            Text(text="", native=native),
        ]


def _bad_shape(detail: str) -> ModelError:
    return BadRequest(f"{ADAPTER_NAME}: the server's reply does not have the API's shape: {detail}")


# ---- capabilities ----


def _check_capabilities(capabilities: Capabilities, settings: OpenAIResponsesSettings) -> None:
    """Raise ``ConfigError`` when ``capabilities`` list something this adapter can't serve."""
    problems = []
    for key in capabilities.media:
        if key.startswith("image/") or key == _PDF:
            continue
        problems.append(f"{key} (the API takes images and PDFs only)")
    other = sorted(set(capabilities.media_output) - {"image"})
    if other:
        problems.append(f"{', '.join(other)} output (the API produces images only)")
    if "image" in capabilities.media_output and settings.image_generation is None:
        problems.append("image output without the image_generation setting")
    if problems:
        raise ConfigError(
            f"{ADAPTER_NAME} can't send what the capabilities list: {'; '.join(problems)}"
        )


# ---- request helpers ----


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


def _unsendable(item: Media, reason: str) -> ModelError:
    return BadRequest(f"{ADAPTER_NAME} can't send {item!r}: {reason}")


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


_BREAKPOINT_PARTS = frozenset({"input_text", "input_image", "input_file"})


def _mark_cache_breakpoint(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Put an explicit ``prompt_cache_breakpoint`` on the last input content part of ``items``.

    Only input content parts take the mark, so assistant messages, function
    calls and reasoning items are passed over. Text content of an
    instruction or user message, and the text output of a tool, becomes one
    ``input_text`` part, so it can carry the mark. With nothing to mark,
    nothing changes. Returns the marked part.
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


def _tool(tool: Any) -> dict[str, Any]:
    check_tool_name(ADAPTER_NAME, tool.name)
    schema = tool.parameters_model.model_json_schema()
    strict = strict_schema(schema)
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": strict if strict is not None else schema,
        "strict": strict is not None,
    }


# ---- response helpers ----


def _native(item: Any) -> dict[str, Any]:
    """An output item as the API takes it back in ``input``."""
    dumped: dict[str, Any] = item.model_dump(mode="json", exclude_none=True)
    return dumped


def _message_text(item: Any) -> tuple[str, str]:
    """The text and the refusal of an assistant message item."""
    texts: list[str] = []
    refusals: list[str] = []
    for content in _items(item, "content"):
        kind = getattr(content, "type", None)
        if kind == "output_text":
            texts.append(_text(content, "text"))
        elif kind == "refusal":
            refusals.append(_text(content, "refusal"))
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
    summary = [text for s in _items(item, "summary") if (text := _text(s, "text"))]
    if summary:
        return "\n\n".join(summary)
    return "\n\n".join(text for c in _items(item, "content") if (text := _text(c, "text")))


def _items(item: Any, field: str) -> list[Any]:
    """The list in ``field`` of a reply object; anything else fails as a wrong shape."""
    value = getattr(item, field, None)
    if value is None:
        return []
    if not isinstance(value, list):
        raise _bad_shape(f"{field} that is not a list")
    return value


def _text(item: Any, field: str) -> str:
    """The text in ``field`` of a reply object; anything but text fails as a wrong shape."""
    value = getattr(item, field, None)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise _bad_shape(f"{field} that is not text")
    return value


def _incomplete_reason(response: Any) -> object:
    if getattr(response, "status", None) != "incomplete":
        return None
    return getattr(getattr(response, "incomplete_details", None), "reason", None)


def _usage(usage: Any) -> LLMUsage | None:
    if usage is None:
        return None
    details = getattr(usage, "input_tokens_details", None)
    output = getattr(usage, "output_tokens_details", None)
    return LLMUsage(
        input_tokens=getattr(usage, "input_tokens", None) or 0,
        output_tokens=getattr(usage, "output_tokens", None) or 0,
        cached_input_tokens=(getattr(details, "cached_tokens", None) or 0),
        cache_write_input_tokens=(getattr(details, "cache_write_tokens", None) or 0),
        reasoning_tokens=(getattr(output, "reasoning_tokens", None) or 0),
        cost_usd=_cost((getattr(usage, "model_extra", None) or {}).get("cost")),
    )


def _cost(value: object) -> float | None:
    """The cost in USD a server sent (OpenRouter's ``usage.cost``), else ``None``.

    OpenAI sends none: the cost is then unknown, not 0.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


# ---- errors ----

_RESPONSE_CODE_FAILURES: dict[str, type[ModelError]] = {
    **CODE_FAILURES,
    "server_error": Transient,
    "rate_limit_exceeded": RateLimited,
    "vector_store_timeout": CallTimeout,
}
_CEILING_FIELDS = ("max_output_tokens",)


def _response_failure(error: Any) -> ModelError:
    """The failure for a response the API returned with status ``failed``."""
    code = str(getattr(error, "code", None) or "")
    message = str(getattr(error, "message", None) or "")
    cls = _RESPONSE_CODE_FAILURES.get(code, BadRequest)
    detail = f": {message}" if message else ""
    return cls(f"{ADAPTER_NAME}: the response failed{f' ({code})' if code else ''}{detail}")


def _failure(exc: openai.OpenAIError | httpx.HTTPError, request: LLMRequest) -> ModelError:
    """The ``ModelError`` for an SDK or HTTP exception; other exceptions propagate."""
    return failure(
        exc,
        request,
        adapter=ADAPTER_NAME,
        code_failures=CODE_FAILURES,
        ceiling_fields=_CEILING_FIELDS,
    )
