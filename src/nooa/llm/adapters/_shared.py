# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small helpers that several adapters share, as plain functions.

Adapters may call them; no adapter has to. They know no provider: some
carry a rule that comes from one provider's API and that the other
adapters' APIs follow too; each such docstring names the API the rule comes
from. What they cover: the standard settings every adapter has
(``StandardSettings``), their check against the capabilities
(``check_standard_settings``) and the settings with the chosen reasoning
level applied (``effective_settings``); the request fields an entry sets
(``request_fields``, ``merge_fields``); the API key read from its variable
(``read_api_key``); tool names (``check_tool_name``, OpenAI's function-name
rule); tool parameter schemas without Pydantic's titles (``tool_schema``);
the instruction that asks for a JSON answer (``json_instruction``) and
user text put at the end of Chat Completions messages (``add_user_text``) and
of Responses input items (``add_input_text``); usage
counts read from a reply (``usage_count``); the failure for an answer
that does not fit the output type (``invalid_output``); extra
request fields that would replace one the adapter sets
(``check_extra_fields``); answers in a Markdown fence (``strip_fence``);
cache marks (``keep_last_breakpoints``, with the limit of the adapter's
API) and what an HTTP error says (``retry_after`` with OpenAI's
``retry-after-ms``, ``should_not_retry`` with the OpenAI and Anthropic
SDKs' ``x-should-retry``, ``has_media``, ``stated_media_limit``, the
image count an error message states, ``context_exceeded`` with the prompt
size and window an overflow message states (``stated_prompt_tokens``,
``stated_context_window``), and ``image_error``, the failure an
error message about an image stands for); the attachments a provider refused,
masked in later requests and retried once without them (``RejectedMedia``,
``healed_media_rejections`` to see such a retry). For adapters that call an HTTP API
with ``httpx`` directly: the error for a failed status
(``raise_for_http_status``) or a failure without a response
(``http_transport_failure``), the JSON body of a reply (``json_body``) and a
number in a reply (``real_number``). For the SDKs' HTTP clients: a client
that refuses a redirect from https to plain http (``refuse_https_downgrade``).
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import logging
import math
import os
import re
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from nooa.llm.capabilities import Capabilities, normalized_mime
from nooa.llm.errors import (
    AuthError,
    BadRequest,
    CallTimeout,
    ConfigError,
    ContextExceeded,
    InvalidOutput,
    MediaLimit,
    MediaRejected,
    ModelError,
    RateLimited,
    Transient,
)
from nooa.llm.types import (
    Content,
    Input,
    LLMRequest,
    LLMResponse,
    Output,
    Tool,
    ToolCall,
    ToolResult,
    Turn,
)
from nooa.media import Media
from nooa.snapshot import cut, render_output

__all__ = [
    "RejectedMedia",
    "StandardSettings",
    "add_input_text",
    "add_user_text",
    "check_extra_fields",
    "check_standard_settings",
    "context_exceeded",
    "check_tool_name",
    "effective_settings",
    "has_media",
    "healed_media_rejections",
    "image_error",
    "http_transport_failure",
    "invalid_output",
    "json_body",
    "json_instruction",
    "keep_last_breakpoints",
    "merge_fields",
    "raise_for_http_status",
    "read_api_key",
    "real_number",
    "refuse_https_downgrade",
    "request_fields",
    "retry_after",
    "should_not_retry",
    "stated_context_window",
    "stated_media_limit",
    "stated_prompt_tokens",
    "strip_fence",
    "tool_schema",
    "usage_count",
]

logger = logging.getLogger(__name__)

_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


# ---- settings ----


class StandardSettings(BaseModel):
    """The settings every adapter's config schema has, in the same terms.

    ``reasoning_level`` is one of ``capabilities.reasoning_levels``; the
    adapter sends it as its API's reasoning field, or, when
    ``reasoning_settings`` has the level, sends that level's request fields
    instead (``effective_settings``). ``max_output_tokens`` is the reply
    ceiling; the adapter sends it as its API's ceiling field. Unset, nothing
    is sent.

    ``reasoning_settings`` maps a level to the request fields it sends; each
    adapter narrows the values to its own request-fields model.
    """

    reasoning_level: str | None = Field(default=None, min_length=1)
    max_output_tokens: int | None = Field(default=None, gt=0, description="Reply ceiling")
    reasoning_settings: dict[str, BaseModel] = Field(
        default_factory=dict,
        description="Request fields to send per reasoning level, instead of the reasoning field",
    )


def check_standard_settings(
    adapter: str, settings: StandardSettings, capabilities: Capabilities
) -> None:
    """Raise ``ConfigError`` for a level, level table or ceiling the capabilities don't allow.

    The level must be one of ``capabilities.reasoning_levels``, every key of
    ``reasoning_settings`` too (so a misspelled level fails at load), and
    the ceiling must not be above ``capabilities.max_output_tokens``.
    """
    levels = capabilities.reasoning_levels
    listed = ", ".join(levels) or "none"
    level = settings.reasoning_level
    if level is not None and level not in levels:
        raise ConfigError(f"{adapter}: reasoning_level {level!r} is not one of {listed}")
    for name in settings.reasoning_settings:
        if name not in levels:
            raise ConfigError(
                f"{adapter}: reasoning_settings has {name!r}, which is not one of {listed}"
            )
    ceiling, limit = settings.max_output_tokens, capabilities.max_output_tokens
    if ceiling is not None and limit is not None and ceiling > limit:
        raise ConfigError(f"{adapter}: max_output_tokens {ceiling} is above the model's {limit}")


def effective_settings[S: StandardSettings](adapter: str, settings: S) -> S:
    """``settings`` with the chosen level's request fields in place of the entry's.

    When ``reasoning_settings`` has the ``reasoning_level``, each field that
    level sets replaces the whole top-level field of the entry (a level's
    ``thinking: {type: disabled}`` replaces the entry's ``thinking`` object;
    nothing is merged key by key). The result is validated again as the
    adapter's settings model, so its checks see what is sent, and the
    adapter reads only these settings. Without such a level, ``settings`` is
    returned as it is. A combination the model refuses is ``ConfigError``.
    """
    level = settings.reasoning_level
    chosen = settings.reasoning_settings.get(level) if level is not None else None
    if chosen is None:
        return settings
    fields = {**settings.model_dump(exclude_unset=True), **chosen.model_dump(exclude_unset=True)}
    try:
        return type(settings).model_validate(fields)
    except ValidationError as exc:
        # the messages only: the input may hold header values
        problems = "; ".join(error["msg"] for error in exc.errors())
        raise ConfigError(
            f"{adapter}: reasoning_settings[{level!r}] with the entry's settings: {problems}"
        ) from exc


def request_fields(settings: BaseModel, fields: type[BaseModel]) -> dict[str, Any]:
    """The request fields ``settings`` set, named and nested as the API takes them.

    ``fields`` is the adapter's model of the request fields an entry may set
    (mixed into its config schema); a field left ``None`` is not sent. Pass
    the ``effective_settings``, so a reasoning level's fields are the ones
    sent.
    """
    return settings.model_dump(mode="json", include=set(fields.model_fields), exclude_none=True)


def merge_fields(body: dict[str, Any], fields: Mapping[str, Any]) -> dict[str, Any]:
    """``body`` with ``fields`` merged in, one level deep; ``None`` values are left out.

    For what the adapter derives itself (an effort, a format, an include
    list) on top of the request fields. A field whose value is a mapping on
    both sides is merged key by key (so ``text.format`` joins
    ``text.verbosity``); any other value replaces. Leaving ``None`` out
    keeps the server's (or SDK's) default for a setting that is unset.
    """
    for key, value in fields.items():
        if value is None:
            continue
        current = body.get(key)
        if isinstance(value, Mapping) and isinstance(current, Mapping):
            body[key] = {**current, **value}
        else:
            body[key] = value
    return body


def read_api_key(adapter: str, api_key_env: str | None) -> str | None:
    """The key in the variable ``api_key_env``, or ``None`` without a variable.

    A variable that is not set (or empty) is ``ConfigError``.
    """
    if api_key_env is None:
        return None
    key = os.environ.get(api_key_env, "")
    if not key:
        raise ConfigError(f"{adapter}: the API key variable {api_key_env} is not set")
    return key


def check_extra_fields(
    adapter: str, setting: str, fields: Iterable[str], owned: Iterable[str]
) -> None:
    """Raise ``ConfigError`` when an extras setting names a field the adapter sets itself.

    ``fields`` are the names an entry's ``setting`` (such as ``extra_body``)
    adds to each request; ``owned`` are those the adapter sets from the
    request and its other settings. An extra of the same name would replace
    the adapter's value on the wire (the model, the messages, the tool
    policy, the storage instruction...), so it is refused when the adapter is
    built. Other names (such as ``top_k``) pass.
    """
    taken = sorted(set(fields) & set(owned))
    if taken:
        raise ConfigError(
            f"{adapter}: {setting} can't set {', '.join(taken)}: the adapter sets "
            "that request field itself; use the adapter's own setting for it"
        )


# ---- request helpers ----


def call_ids(request: LLMRequest) -> set[str]:
    """The ids of the tool calls and tool results already in the request's history."""
    ids: set[str] = set()
    for turn in request.turns:
        if isinstance(turn, (Input, Output)):
            for part in turn.parts:
                if isinstance(part, ToolCall):
                    ids.add(part.id)
                elif isinstance(part, ToolResult):
                    ids.add(part.tool_call_id)
    return ids


def new_call_id(position: int, taken: set[str]) -> str:
    """A stand-in id for a reply's tool call that came without one.

    ``call_<position>``, or ``call_<position>_<k>`` if that is taken; added to ``taken``.
    """
    new_id = f"call_{position}"
    k = 1
    while new_id in taken:
        new_id = f"call_{position}_{k}"
        k += 1
    taken.add(new_id)
    return new_id


def check_tool_name(adapter: str, name: str) -> None:
    """Raise ``BadRequest`` unless ``name`` is 1-64 letters, digits, ``_`` or ``-``.

    The rule is OpenAI's for function names; the other adapters check the
    same rule, so one set of tools works with every adapter.
    """
    if not _TOOL_NAME.fullmatch(name):
        raise BadRequest(
            f"{adapter}: tool name {name!r} must be 1-64 letters, digits, '_' or '-'",
        )


def tool_schema(tool: Tool) -> dict[str, Any]:
    """The JSON schema of ``tool``'s parameters, as every adapter sends it.

    It is the parameters model's ``model_json_schema()`` without the
    ``title`` keywords Pydantic generates from class and field names: they
    tell the model nothing the names don't and cost prompt space on every
    call. Only the keyword goes; a property named ``title`` stays, and so
    does data such as a ``default`` or ``enum`` value holding a ``title`` key.
    Output type schemas are not changed.
    """
    return _without_titles(tool.parameters_model.model_json_schema())


_SUBSCHEMA_MAPS = frozenset(
    {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"}
)
"""Keywords whose value maps names to schemas."""

_SUBSCHEMA_LISTS = frozenset({"anyOf", "oneOf", "allOf", "prefixItems", "items"})
"""Keywords whose value is a list of schemas (``items`` in its old tuple form)."""

_SUBSCHEMAS = frozenset(
    {
        "items",
        "additionalProperties",
        "additionalItems",
        "contains",
        "propertyNames",
        "not",
        "if",
        "then",
        "else",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
"""Keywords whose value is one schema."""


def _without_titles(node: Any) -> Any:
    if not isinstance(node, dict):
        return node
    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key == "title" and isinstance(value, str):
            continue
        if key in _SUBSCHEMA_MAPS and isinstance(value, dict):
            value = {name: _without_titles(sub) for name, sub in value.items()}
        elif key in _SUBSCHEMA_LISTS and isinstance(value, list):
            value = [_without_titles(sub) for sub in value]
        elif key in _SUBSCHEMAS:
            value = _without_titles(value)
        cleaned[key] = value
    return cleaned


def keep_last_breakpoints(marks: list[dict[str, Any]], key: str, limit: int) -> None:
    """Take ``key`` off all but the last ``limit`` of ``marks``.

    ``marks`` are the marked content parts in prompt order; ``limit`` is the
    most cache breakpoints the adapter's API takes per request. The last
    marks cover the longest prefixes, so they are the ones kept.
    """
    for part in marks[: max(0, len(marks) - limit)]:
        part.pop(key, None)


def json_instruction(schema: Mapping[str, Any]) -> str:
    """The last instruction that asks for an answer fitting ``schema``."""
    return (
        "Answer with only one JSON value that fits this JSON schema, "
        "with no other text:\n" + json.dumps(schema)
    )


def add_user_text(messages: list[dict[str, Any]], text: str) -> None:
    """Put ``text`` at the end of Chat Completions ``messages``, as user content.

    It joins the last message when that is a user message, else it is a new
    user message. A trailing system message is not an option: many servers
    and chat templates take system messages only at the start.
    """
    last = messages[-1] if messages else None
    if last is None or last.get("role") != "user":
        messages.append({"role": "user", "content": text})
        return
    content = last.get("content")
    if isinstance(content, list):
        content.append({"type": "text", "text": text})
    elif content:
        last["content"] = f"{content}\n\n{text}"
    else:
        last["content"] = text


def add_input_text(items: list[dict[str, Any]], text: str) -> None:
    """Put ``text`` at the end of Responses ``input`` items, as user content.

    Like ``add_user_text``: it joins the last item when that is a user
    message (as an ``input_text`` part when its content is a list), else it
    is a new user message, for example after a ``function_call_output``. A
    trailing developer or system message is not an option: some servers
    take those only at the start.
    """
    last = items[-1] if items else None
    if last is None or last.get("type", "message") != "message" or last.get("role") != "user":
        items.append({"type": "message", "role": "user", "content": text})
        return
    content = last.get("content")
    if isinstance(content, list):
        content.append({"type": "input_text", "text": text})
    elif content:
        last["content"] = f"{content}\n\n{text}"
    else:
        last["content"] = text


# ---- response helpers ----


def strip_fence(text: str) -> str:
    """The JSON inside a Markdown code fence, for answers without a response format."""
    match = re.fullmatch(r"\s*```(?:json)?\s*\n(.*)\n\s*```\s*", text, re.DOTALL)
    return match.group(1) if match else text


def invalid_output(
    adapter: str, output_type: type[BaseModel], exc: ValidationError, response: LLMResponse
) -> InvalidOutput:
    """``InvalidOutput`` for a reply whose answer does not fit ``output_type``.

    It carries ``response`` (the reply and its usage) and the validation
    message; raise it ``from exc``.
    """
    return InvalidOutput(
        f"{adapter}: the answer does not fit {output_type.__name__}: "
        f"{exc.error_count()} validation error(s)",
        partial=response,
        validation_error=str(exc),
    )


def usage_count(value: object) -> int | None:
    """A token count of a reply's usage; one that is not a count (not an int, or < 0) is ``None``.

    Usage is read from the reply as the server sent it, so a broken count
    becomes unknown instead of failing the whole reply.
    """
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


# ---- HTTP clients ----


def refuse_https_downgrade[C](client: C) -> C:
    """Make ``client`` (an ``httpx`` or ``httpx2`` client) refuse a redirect from https to http.

    The SDKs' default clients follow redirects with every request header except
    ``Authorization``, and a 307 or 308 sends the body again, so a credential
    header such as ``X-API-Key``, or the prompt, would go out in clear text. The
    redirect response then raises ``UnsupportedProtocol`` of the client's own
    package, before the redirect is followed. Other redirects are still
    followed. Returns ``client``.
    """

    def check(response: Any) -> None:
        if not response.has_redirect_location or response.request.url.scheme != "https":
            return
        http = importlib.import_module(type(response).__module__.partition(".")[0])
        try:
            target = response.request.url.join(response.headers["location"])
        except http.InvalidURL:
            return  # the client refuses a malformed location itself
        if target.scheme != "https":
            # The SDKs report this as a bare connection error, so say what happened here.
            netloc = target.netloc.decode("ascii")
            message = f"Refusing redirect from https to {target.scheme}://{netloc}"
            logger.warning(message)
            raise http.UnsupportedProtocol(message, request=response.request)

    async def acheck(response: Any) -> None:
        check(response)

    hooks = client.event_hooks  # type: ignore[attr-defined]
    hook = acheck if inspect.iscoroutinefunction(getattr(client, "send", None)) else check
    client.event_hooks = {  # type: ignore[attr-defined]
        "request": list(hooks["request"]),
        "response": [*hooks["response"], hook],
    }
    return client


# ---- errors ----


def should_not_retry(headers: Mapping[str, str]) -> bool:
    """True when the server says, with ``x-should-retry: false``, that a retry can't help.

    The header is the one the OpenAI and Anthropic SDKs honour in their own
    retry loops (their servers send it). A status that is
    otherwise transient (408, 409, 5xx) then maps to ``BadRequest``, which
    the ``LLM`` class does not retry; 429 stays ``RateLimited``.
    """
    return headers.get("x-should-retry", "").strip().lower() == "false"


def has_media(request: LLMRequest) -> bool:
    """Whether any input of ``request`` holds media, in its parts or tool results.

    A 413 is then a media limit rather than a context overflow.
    """
    for turn in request.turns:
        if not isinstance(turn, Input):
            continue
        for part in turn.parts:
            content = part.content if isinstance(part, ToolResult) else (part,)
            if isinstance(content, tuple) and any(isinstance(c, Media) for c in content):
                return True
    return False


class RejectedMedia:
    """The attachments a provider refused, left out of every later request.

    One per adapter instance, so one per loaded LLM: a model switch starts
    with none and a restart forgets them. An attachment is known by the
    SHA-256 of its ``data_url`` (inline bytes or a link). Only the request
    changes; the stored history keeps the attachment.

    ``send``/``asend`` are what an adapter's ``send``/``asend`` call with
    their one-call function: the request goes out masked; on
    ``MediaRejected`` the attachments it still held are remembered and it is
    sent once more without them; a second failure propagates. A request
    without attachments re-raises at once.
    """

    def __init__(self) -> None:
        self._keys: set[str] = set()

    @staticmethod
    def key(media: Media) -> str:
        """The SHA-256 of ``media.data_url``: the same bytes or link, the same key."""
        return hashlib.sha256(media.data_url.encode()).hexdigest()

    def mask(self, request: LLMRequest) -> LLMRequest:
        """``request`` with each remembered attachment replaced by a note."""
        if not self._keys:
            return request
        turns = tuple(self._mask_turn(turn) for turn in request.turns)
        if all(new is old for new, old in zip(turns, request.turns, strict=True)):
            return request
        return request.model_copy(update={"turns": turns})

    def remember(self, request: LLMRequest) -> bool:
        """Remember every attachment of ``request``; False if it has none."""
        found = [self.key(item) for item in _attachments(request)]
        self._keys.update(found)
        return bool(found)

    def send[T](self, request: LLMRequest, send_once: Callable[[LLMRequest], T]) -> T:
        """``send_once(request)`` masked, retried once without the attachments it refused."""
        request = self.mask(request)
        try:
            return send_once(request)
        except MediaRejected as exc:
            if not self.remember(request):
                raise
            _healed(exc)
        return send_once(self.mask(request))

    async def asend[T](
        self, request: LLMRequest, send_once: Callable[[LLMRequest], Awaitable[T]]
    ) -> T:
        """Async twin of ``send``."""
        request = self.mask(request)
        try:
            return await send_once(request)
        except MediaRejected as exc:
            if not self.remember(request):
                raise
            _healed(exc)
        return await send_once(self.mask(request))

    def _note(self, item: Content) -> Content:
        if isinstance(item, Media) and self.key(item) in self._keys:
            label = normalized_mime(item.media_type) or item.modality
            return f"[{label} not shown: the provider could not read it earlier]"
        return item

    def _mask_turn(self, turn: Turn) -> Turn:
        if not isinstance(turn, Input):
            return turn
        parts: list[Content | ToolResult] = []
        for part in turn.parts:
            if isinstance(part, ToolResult) and not isinstance(part.content, str):
                content = tuple(self._note(item) for item in part.content)
                if not all(new is old for new, old in zip(content, part.content, strict=True)):
                    part = part.model_copy(update={"content": content})
                parts.append(part)
            elif isinstance(part, ToolResult):
                parts.append(part)
            else:
                parts.append(self._note(part))
        if all(new is old for new, old in zip(parts, turn.parts, strict=True)):
            return turn
        return turn.model_copy(update={"parts": tuple(parts)})


_HEALED: ContextVar[list[MediaRejected] | None] = ContextVar("nooa_healed_media", default=None)


@contextmanager
def healed_media_rejections() -> Iterator[list[MediaRejected]]:
    """The ``MediaRejected`` failures ``RejectedMedia`` answered with a retry in this block.

    The list fills while the block runs, in this context and the tasks
    started from it. Connect uses it: a check whose media were refused must
    not pass on the retry's answer, which never saw them.
    """
    found: list[MediaRejected] = []
    token = _HEALED.set(found)
    try:
        yield found
    finally:
        _HEALED.reset(token)


def _healed(exc: MediaRejected) -> None:
    found = _HEALED.get()
    if found is not None:
        found.append(exc)


def _attachments(request: LLMRequest) -> Iterator[Media]:
    """Every media item in the inputs of ``request``, in its parts and tool results."""
    for turn in request.turns:
        if not isinstance(turn, Input):
            continue
        for part in turn.parts:
            content = part.content if isinstance(part, ToolResult) else (part,)
            if isinstance(content, tuple):
                yield from (item for item in content if isinstance(item, Media))


_IMAGE_LIMIT_WORDS = ("too large", "too many", "exceed")
_IMAGE_REJECTED_WORDS = (
    "invalid",
    "unsupported",
    "could not",
    "failed to load",  # vLLM: "Failed to load image: ..."
    "cannot identify",  # PIL through vLLM: "cannot identify image file ..."
)


def image_error(text: str) -> type[MediaLimit] | type[MediaRejected] | None:
    """The failure an error message about an image stands for, else ``None``.

    ``text`` is the lowercased message of a 400 reply. A message naming an
    image is ``MediaLimit`` when it says the image is too large or there
    are too many, ``MediaRejected`` when it says the image was invalid or
    could not be loaded (OpenAI, vLLM).
    """
    if "image" not in text:
        return None
    if any(word in text for word in _IMAGE_LIMIT_WORDS):
        return MediaLimit
    if any(word in text for word in _IMAGE_REJECTED_WORDS):
        return MediaRejected
    return None


# Phrasings of a per-request image count limit, such as "Too many images: 7
# (max 5)", "too many images: 101 > 100", "at most 5 images", "image limit is 5", "exceeds the maximum of 5
# images" and "Exceeded maximum number of images (50) allowed". The number
# captured is the limit, unless a size unit follows it (_SIZE_UNIT: "image
# limit is 5 MB" is not a count).
_MEDIA_LIMIT_PHRASES = (
    re.compile(r"too many images\b.{0,40}?\b(?:max(?:imum)?|limit)\D{0,12}(\d+)"),
    re.compile(r"too many images\b\D{0,12}\d+\s*>\s*(\d+)"),  # "too many images: 101 > 100"
    re.compile(
        r"\b(?:at most|maximum of|max(?:imum)?(?: number of)?|up to|no more than|limit of)"
        r"\s*:?\s*(\d+)\s*(?:images?|image inputs?|image_url)\b"
    ),
    re.compile(
        r"\b(?:images?|image inputs?) (?:per request |count |number )?"
        r"(?:limit|maximum|max)\s*(?:is|of|=|:)?\s*(\d+)\b"
    ),
    re.compile(r"\bexceeds? the (?:maximum|max|limit) of (\d+) images?\b"),
    re.compile(r"\bmax(?:imum)?(?:\s+number\s+of)?\s+images?\s*\(\s*(\d+)\s*\)"),
)
_SIZE_UNIT = re.compile(r"\s*(?:[kmgt]i?b|bytes?|px|pixels?|tokens?)\b")


def stated_media_limit(*texts: str | None) -> int | None:
    """The per-request image count an error message states, else ``None``.

    For ``MediaLimit.limit``. No API reports the limit in a structured
    field, so this is generic phrase matching over the provider's error
    texts (the message, the body's error message): ``"Too many images: 7
    (max 5)"`` gives 5, ``"image limit is 5 MB"`` (a size) gives ``None``.
    The first text that states a count wins.
    """
    for text in texts:
        lowered = (text or "").lower()
        if "image" not in lowered:
            continue
        for pattern in _MEDIA_LIMIT_PHRASES:
            for match in pattern.finditer(lowered):
                if not _SIZE_UNIT.match(lowered, match.end(1)):
                    return int(match.group(1))
    return None


# Phrasings of the prompt size in a context overflow message; the first
# pattern that matches wins, so the more precise ones come first:
#   OpenAI / vLLM: "you requested 33000 tokens (32000 in the messages, 1000
#     in the completion)" gives 32000 (the requested total counts the reply);
#   OpenAI: "your messages resulted in 130000 tokens";
#   vLLM: "your request has 270000 input tokens", "your prompt (270000
#     tokens)", "the decoder prompt (length 270000)";
#   Anthropic: "prompt is too long: 210000 tokens > 200000 maximum";
#   others: "prompt contains at least 5000 tokens", "input token count
#     (1200000) exceeds", "you requested 140000 tokens".
_NUMBER = r"(\d[\d,]*)"
_PROMPT_TOKENS_PHRASES = (
    re.compile(_NUMBER + r"\s+(?:tokens?\s+)?in\s+the\s+(?:messages|prompt|input)"),
    re.compile(r"resulted\s+in\s+" + _NUMBER + r"\s+tokens"),
    re.compile(
        r"(?:prompt|request|input|messages)\b[^0-9.]{0,40}?"
        r"(?:contains?|has|have|is\s+too\s+long\s*:?)\s+(?:at\s+least\s+)?"
        + _NUMBER
        + r"\s*(?:input\s+)?tokens"
    ),
    re.compile(r"prompt\s*\(\s*(?:length\s+)?" + _NUMBER + r"(?:\s*tokens?)?\s*\)"),
    re.compile(r"input\s+token\s+count\s*(?:\(|of|is|:)?\s*" + _NUMBER),
    re.compile(_NUMBER + r"\s+tokens\s*>\s*\d[\d,]*\s+maximum"),
    re.compile(r"requested\s+" + _NUMBER + r"\s+tokens"),
)
# Phrasings of the model's window in a context overflow message:
# "maximum context length is 128000 tokens", "context window of 128000
# tokens", "210000 tokens > 200000 maximum", "maximum model length of 262144".
_CONTEXT_WINDOW_PHRASES = (
    re.compile(r"maximum\s+context\s+length\s+(?:is|of)\s+" + _NUMBER),
    re.compile(r"context\s+window\s+(?:of|is)\s+(?:this\s+model\s+is\s+)?" + _NUMBER),
    re.compile(r"\d[\d,]*\s+tokens\s*>\s*" + _NUMBER + r"\s+maximum"),
    re.compile(r"maximum\s+model\s+length\s+(?:is|of)\s+" + _NUMBER),
)


def _first_number(
    patterns: tuple[re.Pattern[str], ...], texts: tuple[str | None, ...]
) -> int | None:
    for text in texts:
        lowered = (text or "").lower()
        for pattern in patterns:
            match = pattern.search(lowered)
            if match:
                return int(match.group(1).replace(",", ""))
    return None


def stated_prompt_tokens(*texts: str | None) -> int | None:
    """The prompt size in tokens a context overflow message states, else ``None``.

    For ``ContextExceeded.prompt_tokens``. No API reports it in a structured
    field, so this is phrase matching over the provider's error texts:
    ``"However, your messages resulted in 130000 tokens"`` gives 130000,
    ``"prompt is too long: 210000 tokens > 200000 maximum"`` 210000. The
    first text that states it wins.
    """
    return _first_number(_PROMPT_TOKENS_PHRASES, texts)


def stated_context_window(*texts: str | None) -> int | None:
    """The model's context window a context overflow message states, else ``None``.

    For ``ContextExceeded.context_window``: ``"maximum context length is
    128000 tokens"`` gives 128000, ``"210000 tokens > 200000 maximum"``
    200000.
    """
    return _first_number(_CONTEXT_WINDOW_PHRASES, texts)


def context_exceeded(
    text: str, *details: str | None, retry_after: float | None = None
) -> ContextExceeded:
    """``ContextExceeded`` with message ``text`` and the sizes the provider's ``details`` state."""
    return ContextExceeded(
        text,
        prompt_tokens=stated_prompt_tokens(*details),
        context_window=stated_context_window(*details),
        retry_after=retry_after,
    )


def retry_after(headers: Mapping[str, str]) -> float | None:
    """Seconds to wait from ``retry-after-ms`` or ``retry-after`` (seconds or a date).

    ``retry-after-ms`` is OpenAI's header (its SDK reads it first);
    ``retry-after`` is the HTTP standard one.
    """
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


# ---- HTTP replies (adapters that use httpx directly) ----

_DETAIL_CHARS = 300


def http_error_detail(response: httpx.Response) -> str:
    """A short text of what an error body says, as ``": text"``, or ``""``."""
    try:
        data = response.json()
    except ValueError:
        text = response.text.strip()
    else:
        error = data.get("error") if isinstance(data, Mapping) else None
        if isinstance(error, Mapping) and isinstance(error.get("message"), str):
            text = error["message"]
        elif isinstance(error, str):
            text = error
        elif isinstance(data, Mapping) and isinstance(data.get("message"), str):
            text = data["message"]
        else:
            text = json.dumps(data, ensure_ascii=False)
    text = " ".join(text.split())
    # one line: the kept start, then the note on what was left out
    text = render_output(cut(text, head=_DETAIL_CHARS, tail=0)).replace("\n", " ")
    return f": {text}" if text else ""


def raise_for_http_status(adapter: str, response: httpx.Response, *, has_media: bool) -> None:
    """Raise the ``ModelError`` for a failed HTTP status; return on 2xx.

    401 and 403 are ``AuthError``; 429 ``RateLimited`` and 408, 409 and 5xx
    ``Transient`` (both with the Retry-After the server sent), unless the
    server says ``x-should-retry: false``, which makes 408, 409 and 5xx
    ``BadRequest``; 413 is ``MediaLimit`` when the request has media,
    else ``BadRequest``; 415 is ``MediaRejected`` when the request has
    media; any other status is ``BadRequest``. The message starts with
    ``adapter``.
    """
    status = response.status_code
    if 200 <= status < 300:
        return
    headers = response.headers
    message = f"{adapter}: HTTP {status}{http_error_detail(response)}"
    wait = retry_after(headers)
    failure: ModelError
    if status in (401, 403):
        failure = AuthError(message)
    elif status == 429:
        failure = RateLimited(message, retry_after=wait)
    elif (status in (408, 409) or status >= 500) and not should_not_retry(headers):
        failure = Transient(message, retry_after=wait)
    elif status == 413 and has_media:
        failure = MediaLimit(message)
    elif status == 415 and has_media:
        failure = MediaRejected(message)
    else:
        failure = BadRequest(message)
    raise failure


def http_transport_failure(adapter: str, exc: httpx.HTTPError | httpx.InvalidURL) -> ModelError:
    """The ``ModelError`` for an ``httpx`` failure without a response.

    Timeouts are ``CallTimeout``; an address httpx can't use is
    ``ConfigError``; other transport failures (a dropped or refused
    connection) are ``Transient``; anything else is ``BadRequest``.
    """
    text = f"{adapter}: {type(exc).__name__}: {exc}"
    if isinstance(exc, httpx.TimeoutException):
        return CallTimeout(text)
    if isinstance(exc, (httpx.UnsupportedProtocol, httpx.InvalidURL)):
        return ConfigError(text)
    if isinstance(exc, httpx.TransportError):
        return Transient(text)
    return BadRequest(text)


def json_body(adapter: str, response: httpx.Response, *, what: str = "response") -> Any:
    """The response's JSON body; a body that is not JSON is ``BadRequest``.

    ``what`` names the reply in the message (``"the {what} (HTTP 200) is not JSON"``).
    """
    try:
        return response.json()
    except ValueError as exc:
        raise BadRequest(
            f"{adapter}: the {what} (HTTP {response.status_code}) is not JSON: {exc}",
        ) from exc


def real_number(adapter: str, value: Any, field: str) -> float:
    """``value`` as a float when it is a finite JSON number; else ``BadRequest``.

    Booleans, strings (even ones that spell a number), ``None`` and
    non-finite values are rejected; ``field`` names the value in the message.
    """
    number: float | None = None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:  # an int too large for a float
            number = None
    if number is None or not math.isfinite(number):
        raise BadRequest(f"{adapter}: invalid reply: {field} must be a real number, got {value!r}")
    return number


THOUGHT_SEPARATOR = "__thought__"


def plain_call_id(call_id: str | None) -> str | None:
    """``call_id`` without a Gemini thought signature that a proxy appended to it.

    LiteLLM-based proxies return Gemini tool calls with ids like
    ``call_1__thought__<signature>``. The signature is the model's private
    state: kept in the id, it would go to any other model the turn is sent
    to. The signature itself also comes in the call's own fields, which are
    kept as ``native`` data, so the id is not needed to send it back.
    """
    if call_id is None:
        return None
    plain, separator, _ = call_id.partition(THOUGHT_SEPARATOR)
    return plain if separator and plain else call_id
