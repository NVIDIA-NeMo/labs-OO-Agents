# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``google-genai`` adapter: Gemini ``generateContent``, through Google's ``google-genai`` SDK.

It serves the Gemini API (``generativelanguage.googleapis.com``), Vertex AI
(``vertexai: true`` with ``project`` and ``location``) and gateways that
speak the Vertex AI or Gemini API routes. ``GoogleGenAISettings`` is its
config schema.

How the request maps onto ``generateContent``:

- Where the leading ``Instructions`` go is the ``instructions_placement``
  setting. ``user_message`` (the default) leaves ``systemInstruction``
  empty and sends them as ``user`` text, the first user content, in order.
  The reason is prompt caching: on some Vertex AI setups a long
  ``systemInstruction`` gets no implicit cache hits
  (https://github.com/googleapis/python-genai/issues/1880; 0 of 9 repeated
  calls hit in one measurement), while the same text as the first user
  content is cached. ``system_instruction`` sends them as
  ``systemInstruction``, one text part each, for endpoints that cache it;
  Connect picks the placement by testing the endpoint. With either placement, later instructions become
  ``<instructions>...</instructions>`` user text at their place, so the
  prefix before them stays the same.
- Turns keep their order: an ``Input`` and instructions become ``user``
  content, an ``Output`` ``model`` content; consecutive turns of one role
  are merged into one content, parts in order (a turn with nothing to send
  adds nothing). One exception keeps the order valid: a text or media part
  after a ``function_response`` part opens the next ``user`` content, since
  Vertex AI rejects a content with text after a function response ("Requests
  ending with a model turn are not supported", measured on a Vertex AI gateway). So the
  trailing live-context ``Input`` after tool results is its own, last, user
  content.
- Text is a ``text`` part (empty text is left out). Media become
  ``inline_data`` (base64) or, for links, ``file_data`` parts; the API takes
  images, audio, video, PDFs and plain text. A tool result becomes a
  ``function_response`` part ``{name, id, response: {"output": text}}``
  named after its call; media in a tool result go in its ``parts`` (a
  multimodal function response, Gemini 3 and later).
- An ``Output`` goes back part by part, as the model wrote it: text,
  ``thought`` parts (``Reasoning`` with Gemini's data) and
  ``function_call`` parts, each with its ``thought_signature`` when it had
  one. Gemini 3 and later need those signatures back unchanged, or function
  calling fails or degrades. Reasoning without Gemini's data is left out.
  ``function_call.args`` is the arguments parsed as JSON (arguments that are
  not a JSON object are sent as ``{"invalid_json_arguments": "<the text>"}``).
  A call whose id the adapter made up (Gemini sent none) goes back without an
  id, as it came.
- ``CacheBoundary`` is ignored: Gemini caches prefixes implicitly (explicit
  ``cachedContents`` are not used).
- Tools become ``function_declarations`` with ``parameters_json_schema``;
  automatic function calling of the SDK is off. A request with
  ``tool_use="must_not"`` keeps its tools and sends
  ``tool_config.function_calling_config.mode: NONE``; "may" sends no
  ``tool_config`` (the API's ``AUTO``).
- An ``output_type`` becomes ``response_json_schema`` with
  ``response_mime_type: application/json`` when ``structured_outputs`` is
  on; otherwise the schema goes in a last instruction. The answer is
  validated into the type; a reply that calls tools is not the answer yet
  (``parsed`` is ``None``), unless the request said ``tool_use="must_not"``.
- The request fields an entry sets (``GoogleGenAIRequestFields``) are sent
  as named. ``reasoning_level`` is sent as ``thinking_config.thinking_level``
  (Gemini 3 and later: ``minimal``, ``low``, ``medium``, ``high``; list
  the model's levels in ``capabilities.reasoning_levels``), merged into the
  entry's ``thinking_config``, unless ``reasoning_settings`` has request
  fields for that level; then those are sent instead.
  ``thinking_config`` is part of Gemini's cache key
  (https://github.com/googleapis/python-genai/issues/3412): keep the level
  fixed for a session to keep cache hits. ``max_output_tokens`` is sent as
  ``max_output_tokens``; unset, nothing is sent.

How replies map back:

- The first candidate's parts become ``Text`` (``text``), ``Reasoning``
  (``thought: true`` parts, the text being Gemini's thought summary, sent
  with ``thinking_config.include_thoughts``) and ``ToolCall``
  (``function_call``; its id is Gemini's, or ``call_`` and a hash of the
  reply's response id, the call's position, name and arguments when Gemini
  sent none). A part's ``thought_signature`` is kept in its ``native`` data
  (base64), also on a signature-only part, which becomes ``Reasoning``
  with empty text. Other parts (code execution, server tools) are dropped.
- ``finish_reason`` ``MAX_TOKENS`` raises ``OutputLimit`` with the partial
  response; ``SAFETY``, ``RECITATION``, ``BLOCKLIST``,
  ``PROHIBITED_CONTENT``, ``SPII``, ``LANGUAGE`` and the image safety
  reasons raise ``Refused``, as does a prompt the API blocked
  (``prompt_feedback.block_reason``, no candidate).
  ``MALFORMED_FUNCTION_CALL`` and ``MALFORMED_RESPONSE`` are ``Transient``
  (the model wrote a broken call; a retry usually works). Other reasons are
  a complete reply.

``LLMUsage.input_tokens`` is ``prompt_token_count``, which already counts
the cached tokens; ``cached_input_tokens`` is
``cached_content_token_count`` (the implicit cache hit). ``output_tokens``
is ``candidates_token_count`` plus ``thoughts_token_count`` (Gemini counts
thoughts apart), and ``reasoning_tokens`` is ``thoughts_token_count``.
Gemini reports no cache writes and no cost: both are ``None``.

Authentication: an API key from ``api_key_env`` (sent as
``x-goog-api-key``; on Vertex AI this is express mode), or with
``api_key_env: null`` and ``access_token_env`` a static OAuth access token
sent as ``Authorization: Bearer`` (a gateway's key, for example), or with
neither on Vertex AI, Google's application default credentials. Retries are
the ``LLM`` class's job: the SDK is built with one attempt. HTTP clients
passed in (``httpx2``) are borrowed: the adapter never closes them. Calls
are not streamed; ``timeout`` (seconds) defaults to the SDK's (none).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import uuid
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nooa.llm.adapter import LLMAdapterBase
from nooa.llm.adapters._shared import (
    RejectedMedia,
    StandardSettings,
    check_extra_fields,
    check_standard_settings,
    check_tool_name,
    effective_settings,
    has_media,
    json_instruction,
    read_api_key,
    request_fields,
    retry_after,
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
    InvalidOutput,
    MediaLimit,
    MediaRejected,
    ModelError,
    OutputLimit,
    RateLimited,
    Refused,
    Transient,
)
from nooa.llm.types import (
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
from nooa.media import Audio, Image, Media, Video

try:  # without supplied clients the SDK's async calls use aiohttp when it is installed
    import aiohttp

    _AIOHTTP_CONNECTION: tuple[type[BaseException], ...] = (aiohttp.ClientConnectionError,)
    _AIOHTTP_TIMEOUT: tuple[type[BaseException], ...] = (aiohttp.ServerTimeoutError,)
except ImportError:  # pragma: no cover - aiohttp is optional
    _AIOHTTP_CONNECTION = ()
    _AIOHTTP_TIMEOUT = ()

__all__ = [
    "GoogleGenAIAdapter",
    "GoogleGenAIRequestFields",
    "GoogleGenAISettings",
    "ThinkingConfig",
    "connection_options",
]

ADAPTER_NAME = "google-genai"
_KINDS = ("image/", "audio/", "video/")
_DOCUMENT_TYPES = frozenset({"application/pdf", "text/plain"})
_REFUSALS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "LANGUAGE",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
    }
)
_MALFORMED = frozenset(
    {"MALFORMED_FUNCTION_CALL", "MALFORMED_RESPONSE", "UNEXPECTED_TOOL_CALL", "TOO_MANY_TOOL_CALLS"}
)


class ThinkingConfig(BaseModel):
    """The request's ``thinking_config``, in the API's terms.

    ``thinking_level`` (Gemini 3 and later) is usually set through
    ``reasoning_level``; ``thinking_budget`` is the older models' token
    budget (0 turns thinking off on models that allow it, -1 is dynamic);
    ``include_thoughts`` returns thought summaries as reasoning parts.
    Fields left ``None`` are not sent.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    include_thoughts: bool | None = None
    thinking_budget: int | None = Field(default=None, ge=-1)
    thinking_level: str | None = Field(default=None, min_length=1)


class GoogleGenAIRequestFields(BaseModel):
    """The ``GenerateContentConfig`` fields an entry may set, named as the SDK names them.

    A field left ``None`` is not sent, so the API's default applies.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, ge=0, le=1)
    top_k: float | None = Field(default=None, gt=0)
    seed: int | None = None
    stop_sequences: tuple[str, ...] | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    safety_settings: tuple[dict[str, Any], ...] | None = Field(
        default=None, description="Safety settings as the API takes them ({category, threshold})"
    )
    thinking_config: ThinkingConfig | None = None
    media_resolution: str | None = Field(
        default=None, description="MEDIA_RESOLUTION_LOW, _MEDIUM or _HIGH"
    )
    service_tier: str | None = None
    labels: dict[str, str] | None = Field(default=None, description="Vertex AI billing labels")
    extra_body: dict[str, Any] | None = Field(
        default=None,
        description="Extra request body fields, sent as given (the SDK's http_options.extra_body)",
    )


class GoogleGenAISettings(StandardSettings, GoogleGenAIRequestFields):
    """The ``google-genai`` config schema: the settings of one entry, in the SDK's terms.

    The client fields (``vertexai``, ``project``, ``location``,
    ``base_url``, ``api_version``, ``headers``) are the SDK's ``Client`` and
    ``HttpOptions`` fields. ``reasoning_settings`` maps a reasoning level to
    the request fields it sends instead of ``thinking_config.thinking_level``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(
        min_length=1,
        description="Model name the API knows; on Vertex AI a name with a slash is read as "
        "publisher/model, so a gateway's own id goes as publishers/google/models/<id>",
    )
    vertexai: bool = Field(default=False, description="Use the Vertex AI API (project, location)")
    project: str | None = Field(default=None, min_length=1, description="Vertex AI project")
    location: str | None = Field(default=None, min_length=1, description="Vertex AI location")
    base_url: str | None = Field(
        default=None,
        min_length=1,
        description="API root; None is the SDK's default (https://generativelanguage."
        "googleapis.com/, or the Vertex AI endpoint of the location)",
    )
    api_version: str | None = Field(
        default=None, min_length=1, description="None: the SDK's (v1; v1beta1 on Vertex AI)"
    )
    api_key_env: str | None = Field(
        default="GEMINI_API_KEY",
        description="Environment variable holding the API key; None for access tokens or "
        "application default credentials",
    )
    access_token_env: str | None = Field(
        default=None,
        description="Environment variable holding an OAuth access token, sent as "
        "Authorization: Bearer (Vertex AI); used with api_key_env: null",
    )
    headers: dict[str, str] = Field(
        default_factory=dict, description="Headers sent with each request"
    )
    timeout: float | None = Field(
        default=None, gt=0, description="Seconds per request; None: the SDK's"
    )
    reasoning_settings: dict[str, GoogleGenAIRequestFields] = Field(
        default_factory=dict,
        description="Request fields to send per reasoning level, instead of thinking_level",
    )
    structured_outputs: bool = Field(
        default=False,
        description="Send output types as response_json_schema; off asks in an instruction",
    )
    instructions_placement: Literal["user_message", "system_instruction"] = Field(
        default="user_message",
        description="Where the leading instructions go: the first user content (caches on "
        "Vertex AI), or systemInstruction",
    )


_OWNED_FIELDS = frozenset(
    {
        "contents",
        "systemInstruction",
        "system_instruction",
        "tools",
        "toolConfig",
        "tool_config",
        "generationConfig",
        "generation_config",
        "model",
    }
)
"""The request body fields the adapter sets itself; ``extra_body`` may not name them."""


def connection_options() -> dict[str, Any]:
    """A new pair of ``httpx2`` clients, as adapter options; whoever builds them closes them."""
    return {"http_client": httpx2.AsyncClient(), "sync_http_client": httpx2.Client()}


class GoogleGenAIAdapter(LLMAdapterBase):
    """Adapter for Gemini ``generateContent`` through ``google-genai``; see the module docstring.

    The key (or access token) is read at each request, and the SDK client is
    built at the first one; a missing one fails the request with
    ``ConfigError``, not the build. Building raises it for capabilities it
    can't send or produce (any ``media_output``) and a reasoning level or ceiling the capabilities
    don't allow. ``http_client`` and ``sync_http_client`` replace the SDK's
    own ``httpx2`` clients (shared pools, tests); the adapter never closes them.
    """

    connection_settings: ClassVar[tuple[str, ...]] = (
        "api_key_env",
        "access_token_env",
        "vertexai",
        "project",
        "location",
        "base_url",
        "api_version",
        "headers",
    )
    """Settings whose values give a load its own connections and limiter key."""

    def __init__(
        self,
        settings: GoogleGenAISettings,
        capabilities: Capabilities,
        *,
        http_client: httpx2.AsyncClient | None = None,
        sync_http_client: httpx2.Client | None = None,
    ) -> None:
        _check_capabilities(capabilities)
        check_standard_settings(ADAPTER_NAME, settings, capabilities)
        settings = effective_settings(ADAPTER_NAME, settings)
        for fields in (settings, *settings.reasoning_settings.values()):
            check_extra_fields(ADAPTER_NAME, "extra_body", fields.extra_body or {}, _OWNED_FIELDS)
        if settings.api_key_env is not None and settings.access_token_env is not None:
            raise ConfigError(
                f"{ADAPTER_NAME}: set api_key_env or access_token_env, not both "
                "(api_key_env: null to use an access token)"
            )
        if (
            settings.vertexai
            and settings.api_key_env is None
            and not (settings.project and settings.location)
        ):
            raise ConfigError(
                f"{ADAPTER_NAME}: vertexai without an API key needs project and location"
            )
        if not settings.vertexai and settings.api_key_env is None:
            raise ConfigError(f"{ADAPTER_NAME}: the Gemini API needs an API key (api_key_env)")
        http_options = genai_types.HttpOptions(
            base_url=settings.base_url,
            api_version=settings.api_version,
            headers=settings.headers or None,
            timeout=None if settings.timeout is None else int(settings.timeout * 1000),
            # one attempt, which also turns off the SDK's implicit connection retries:
            # the LLM class is the only retry owner
            retry_options=genai_types.HttpRetryOptions(attempts=1),
            httpx_client=sync_http_client,
            httpx_async_client=http_client,
            extra_body=settings.extra_body,
        )
        # vertexai is always passed: an explicit False keeps the SDK from reading
        # GOOGLE_GENAI_USE_VERTEXAI for a Gemini API entry
        # the client options but the key or token, which are read at each request
        self._options: dict[str, Any] = {
            "http_options": http_options,
            "vertexai": settings.vertexai,
        }
        if settings.vertexai and settings.api_key_env is None:
            self._options["project"] = settings.project
            self._options["location"] = settings.location
        self.settings = settings
        self.capabilities = capabilities
        self.max_output_tokens: int | None = settings.max_output_tokens
        self._rejected = RejectedMedia()  # the attachments this model refused
        self._client: genai.Client | None = None  # built at the first request

    def send(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` as one ``generateContent`` call."""
        self._build_client()
        return self._rejected.send(request, self._calibrating(self._send_once))

    async def asend(self, request: LLMRequest) -> LLMResponse:
        """Async twin of ``send``."""
        self._build_client()
        return await self._rejected.asend(request, self._acalibrating(self._asend_once))

    def _build_client(self) -> None:
        """Read the key or token, and build the SDK client at the first request.

        An unset variable raises ``ConfigError``: it fails the request, not the load.
        """
        api_key = read_api_key(ADAPTER_NAME, self.settings.api_key_env)
        token = read_api_key(ADAPTER_NAME, self.settings.access_token_env)
        if self._client is not None:
            return
        options = dict(self._options)
        if api_key is not None:
            options["api_key"] = api_key
        if token is not None:
            from google.oauth2.credentials import Credentials

            options["credentials"] = Credentials(token=token)
        self._client = genai.Client(**options)

    def _send_once(self, request: LLMRequest) -> LLMResponse:
        """One ``generateContent`` call for ``request``."""
        assert self._client is not None  # built by send
        contents, config = self._call(request)
        try:
            reply = self._client.models.generate_content(
                model=self.settings.model, contents=contents, config=config
            )
        except (genai_errors.APIError, httpx2.HTTPError) as exc:
            raise _failure(exc, request) from exc
        except ValueError as exc:  # a reply body the SDK could not decode
            raise _invalid_reply(exc) from exc
        except Exception as exc:  # anything else the SDK or its transport raised
            raise _transport_failure(exc) or _unexpected(exc) from exc
        return self._response(request, reply)

    async def _asend_once(self, request: LLMRequest) -> LLMResponse:
        """Async twin of ``_send_once``."""
        assert self._client is not None  # built by asend
        contents, config = self._call(request)
        try:
            reply = await self._client.aio.models.generate_content(
                model=self.settings.model, contents=contents, config=config
            )
        except (genai_errors.APIError, httpx2.HTTPError) as exc:
            raise _failure(exc, request) from exc
        except ValueError as exc:  # a reply body the SDK could not decode
            raise _invalid_reply(exc) from exc
        except Exception as exc:  # anything else the SDK or its transport raised
            raise _transport_failure(exc) or _unexpected(exc) from exc
        return self._response(request, reply)

    # ---- request ----

    def _call(
        self, request: LLMRequest
    ) -> tuple[list[genai_types.Content], genai_types.GenerateContentConfig]:
        """The ``contents`` and ``config`` of ``generate_content`` for ``request``."""
        settings = self.settings
        wire = _Wire(system=settings.instructions_placement == "system_instruction")
        for turn in request.turns:
            if isinstance(turn, Instructions):
                wire.instructions(turn.text)
            elif isinstance(turn, Input):
                wire.input(turn)
            elif isinstance(turn, Output):
                wire.output(turn)
        fields = request_fields(settings, GoogleGenAIRequestFields)
        fields.pop("extra_body", None)  # sent through http_options
        level = settings.reasoning_level
        if level is not None and level not in settings.reasoning_settings:
            fields["thinking_config"] = {
                **fields.get("thinking_config", {}),
                "thinking_level": level,
            }
        config: dict[str, Any] = {
            **fields,
            "automatic_function_calling": {"disable": True},
        }
        if self.max_output_tokens is not None:
            config["max_output_tokens"] = self.max_output_tokens
        if request.output_type is not None:
            schema = request.output_type.model_json_schema()
            if settings.structured_outputs:
                config["response_mime_type"] = "application/json"
                config["response_json_schema"] = schema
            else:
                wire.instructions(json_instruction(schema), late=True)
        if request.tools:
            config["tools"] = [
                {"function_declarations": [_declaration(tool) for tool in request.tools]}
            ]
            if request.tool_use == "must_not":
                config["tool_config"] = {"function_calling_config": {"mode": "NONE"}}
        if wire.system:
            config["system_instruction"] = {"parts": [{"text": text} for text in wire.system]}
        contents = wire.finish()
        if not contents:
            raise BadRequest(f"{ADAPTER_NAME}: the request has no content to send")
        return contents, genai_types.GenerateContentConfig.model_validate(config)

    # ---- response ----

    def _response(
        self, request: LLMRequest, reply: genai_types.GenerateContentResponse
    ) -> LLMResponse:
        candidates = reply.candidates or []
        candidate = candidates[0] if candidates else None
        parts = _parts(reply, candidate)
        response = LLMResponse(
            output=Output(parts=tuple(parts)),
            raw_response=reply,
            usage=_usage(reply.usage_metadata),
            model_name=reply.model_version or self.settings.model,
        )
        _check_finish(reply, candidate, parts, response)
        if request.output_type is None:
            return response
        has_calls = any(isinstance(p, ToolCall) for p in parts)
        has_text = any(isinstance(p, Text) for p in parts)
        if has_calls and (request.tool_use != "must_not" or not has_text):
            return response  # a turn that calls tools is not the answer yet
        return response.model_copy(update={"parsed": _parse(request.output_type, parts, response)})


# ---- capabilities ----


def _check_capabilities(capabilities: Capabilities) -> None:
    """Raise ``ConfigError`` when ``capabilities`` list something this adapter can't send."""
    problems = [
        f"{key} (the API takes images, audio, video, PDFs and plain text)"
        for key in capabilities.media_input
        if not key.startswith(_KINDS) and key not in _DOCUMENT_TYPES
    ]
    if capabilities.media_output:
        problems.append("media output (this adapter reads text, thoughts and tool calls only)")
    if problems:
        raise ConfigError(f"{ADAPTER_NAME} can't send what is configured: {'; '.join(problems)}")


# ---- request helpers ----


class _Wire:
    """Builds ``contents`` from the turns in order, merging consecutive contents of one role.

    With ``system``, the leading instructions are kept in ``self.system``
    (for ``systemInstruction``) instead of the contents.
    """

    def __init__(self, *, system: bool = False) -> None:
        self.system: list[str] | None = [] if system else None
        self.contents: list[tuple[str, list[dict[str, Any]]]] = []
        self.started = False  # an Input or Output was sent: later instructions are wrapped
        self.names: dict[str, str] = {}  # tool name per call id, from the calls seen so far
        self.sent_ids: dict[str, bool] = {}  # whether a call's id went on the wire

    def _add(self, role: str, parts: list[dict[str, Any]]) -> None:
        """Append ``parts`` to the last content of ``role``, else to a new one.

        A text or media part never follows a ``function_response`` part in one
        content: it opens the next ``user`` content instead (Vertex AI rejects
        such a content with "Requests ending with a model turn are not
        supported"), so the order stays as sent.
        """
        for part in parts:
            last = self.contents[-1] if self.contents else None
            if last is None or last[0] != role:
                self.contents.append((role, [part]))
            elif "function_response" in last[1][-1] and "function_response" not in part:
                self.contents.append((role, [part]))
            else:
                last[1].append(part)

    def instructions(self, text: str, *, late: bool = False) -> None:
        if not text:
            return
        if late or self.started:
            text = f"<instructions>\n{text}\n</instructions>"
        elif self.system is not None:
            self.system.append(text)
            return
        self._add("user", [{"text": text}])

    def input(self, turn: Input) -> None:
        parts: list[dict[str, Any]] = []
        for part in turn.parts:
            if isinstance(part, ToolResult):
                parts.extend(self._tool_result(part))
            elif (wire := _content_part(part)) is not None:
                parts.append(wire)
        if parts:
            self.started = True
        self._add("user", parts)

    def output(self, turn: Output) -> None:
        parts: list[dict[str, Any]] = []
        for part in turn.parts:
            if isinstance(part, ToolCall):
                self.names[part.id] = part.name
                native = part.native if isinstance(part.native, Mapping) else {}
                generated = bool(native.get("generated_id"))
                self.sent_ids[part.id] = not generated
                call: dict[str, Any] = {"name": part.name, "args": _tool_args(part.arguments)}
                if not generated:
                    call["id"] = part.id
                parts.append(_signed({"function_call": call}, native))
            elif (wire := _output_part(part)) is not None:
                parts.append(wire)
        if parts:
            self.started = True
        self._add("model", parts)

    def _tool_result(self, result: ToolResult) -> list[dict[str, Any]]:
        call_id = result.tool_call_id
        response: dict[str, Any] = {"name": self.names.get(call_id, call_id)}
        if self.sent_ids.get(call_id, True):
            response["id"] = call_id
        media: list[dict[str, Any]] = []
        if isinstance(result.content, str):
            text = result.content
        else:
            texts = []
            for item in result.content:
                if isinstance(item, str):
                    texts.append(item)
                elif (wire := _content_part(item)) is not None:
                    media.append(wire)
            text = "\n".join(texts)
        response["response"] = {"output": text}
        if media:
            # multimodal function response (Gemini 3 and later): the media stay in the result
            response["parts"] = media
        return [{"function_response": response}]

    def finish(self) -> list[genai_types.Content]:
        return [
            genai_types.Content.model_validate({"role": role, "parts": parts})
            for role, parts in self.contents
        ]


def _signed(part: dict[str, Any], native: Mapping[str, Any]) -> dict[str, Any]:
    """``part`` with the ``thought_signature`` kept in ``native``, decoded to bytes."""
    signature = native.get("thought_signature")
    if isinstance(signature, str) and signature:
        part["thought_signature"] = _decode_signature(signature)
    return part


def _decode_signature(signature: str) -> bytes:
    """The bytes of a base64 signature, URL-safe (as the SDK writes it) or standard."""
    text = signature.replace("+", "-").replace("/", "_")
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _output_part(part: OutputPart) -> dict[str, Any] | None:
    """The ``model`` part for an earlier output part; ``None`` when nothing goes back."""
    if isinstance(part, (Image, Audio, Video)):
        return None  # the adapter produces no media; another model's are notes by now
    native = part.native if isinstance(part.native, Mapping) else {}
    if isinstance(part, Text):
        if not part.text and not native.get("thought_signature"):
            return None
        return _signed({"text": part.text}, native)
    if isinstance(part, Reasoning):
        if not native:
            return None  # reasoning without Gemini's data has nothing to send back
        wire: dict[str, Any] = {"text": native.get("text", part.text)}
        if native.get("thought"):
            wire["thought"] = True
        return _signed(wire, native)
    return None


def _content_part(item: Content) -> dict[str, Any] | None:
    """The part for a text or media item; ``None`` for empty text."""
    if isinstance(item, str):
        return {"text": item} if item else None
    mime = normalized_mime(item.media_type)
    if not mime and item.data_url[:5].lower() != "data:":
        # a link with no media type: Gemini needs one, so leave it out (the
        # rejected-media retry sends the request again without it)
        raise MediaRejected(
            f"{ADAPTER_NAME} can't send a {type(item).__name__} link without a media type"
        )
    if not (mime.startswith(_KINDS) or mime in _DOCUMENT_TYPES):
        raise _unsendable(item, "the API takes images, audio, video, PDFs and plain text")
    if item.data_url[:5].lower() != "data:":
        return {"file_data": {"file_uri": item.data_url, "mime_type": mime}}
    try:
        data = base64.b64decode(item.base64_data(), validate=True)
    except (ValueError, binascii.Error):
        raise _unsendable(item, "inline content must be base64") from None
    return {"inline_data": {"mime_type": mime, "data": data}}


def _unsendable(item: Media, reason: str) -> ModelError:
    kind = f"{type(item).__name__} ({item.media_type})"  # not the repr: it reads the data
    return BadRequest(f"{ADAPTER_NAME} can't send {kind}: {reason}")


def _tool_args(arguments: str) -> dict[str, Any]:
    try:
        value = json.loads(arguments) if arguments.strip() else {}
    except ValueError:
        value = None
    if isinstance(value, dict):
        return value
    return {"invalid_json_arguments": arguments}


def _declaration(tool: Tool) -> dict[str, Any]:
    check_tool_name(ADAPTER_NAME, tool.name)
    return {
        "name": tool.name,
        "description": tool.description,
        "parameters_json_schema": tool_schema(tool),
    }


# ---- response helpers ----


def _signature(part: genai_types.Part) -> dict[str, Any]:
    signature = part.thought_signature
    if not signature:
        return {}
    # URL-safe base64, as the SDK writes the bytes on the wire
    return {"thought_signature": base64.urlsafe_b64encode(signature).decode("ascii")}


def _parts(
    reply: genai_types.GenerateContentResponse, candidate: genai_types.Candidate | None
) -> list[Text | ToolCall | Reasoning]:
    content = candidate.content if candidate is not None else None
    parts: list[Text | ToolCall | Reasoning] = []
    for index, part in enumerate((content.parts if content is not None else None) or []):
        signature = _signature(part)
        call = part.function_call
        if call is not None:
            arguments = json.dumps(call.args or {}, separators=(",", ":"), ensure_ascii=False)
            native: dict[str, Any] = dict(signature)
            call_id = call.id
            if not call_id:
                if reply.response_id:
                    seed = f"{reply.response_id}|{index}|{call.name}|{arguments}"
                    call_id = "call_" + hashlib.sha256(seed.encode()).hexdigest()[:24]
                else:  # no reply id to tell two replies apart
                    call_id = "call_" + uuid.uuid4().hex[:24]
                native["generated_id"] = True
            parts.append(
                ToolCall(
                    id=call_id, name=call.name or "", arguments=arguments, native=native or None
                )
            )
        elif part.thought:
            text = part.text or ""
            parts.append(Reasoning(text=text, native={"thought": True, "text": text, **signature}))
        elif part.text is not None:
            if part.text or signature:
                if not part.text:  # a signature-only part: kept to go back
                    parts.append(Reasoning(native={"text": "", **signature}))
                else:
                    parts.append(Text(text=part.text, native=signature or None))
        elif signature:
            parts.append(Reasoning(native={"text": "", **signature}))
        # other parts (code execution, server tool results, media) are not read
    return parts


def _check_finish(
    reply: genai_types.GenerateContentResponse,
    candidate: genai_types.Candidate | None,
    parts: list[Text | ToolCall | Reasoning],
    response: LLMResponse,
) -> None:
    """Raise the failure a finish (or block) reason stands for."""
    if candidate is None:
        feedback = reply.prompt_feedback
        reason = _name(feedback.block_reason) if feedback is not None else ""
        if reason:
            message = (feedback.block_reason_message if feedback is not None else None) or reason
            raise Refused(
                f"{ADAPTER_NAME}: the prompt was blocked ({message})", reason=message, partial=None
            )
        raise BadRequest(f"{ADAPTER_NAME}: the reply has no candidate")
    reason = _name(candidate.finish_reason)
    if reason == "MAX_TOKENS":
        raise OutputLimit(
            f"{ADAPTER_NAME}: the reply was cut off at the reply ceiling", partial=response
        )
    if reason in _REFUSALS:
        text = "".join(p.text for p in parts if isinstance(p, Text)).strip()
        detail = candidate.finish_message or text or reason
        raise Refused(
            f"{ADAPTER_NAME}: the model refused ({reason}): {detail}",
            reason=detail,
            partial=response,
        )
    if reason in _MALFORMED or (reason == "OTHER" and not parts):
        raise Transient(
            f"{ADAPTER_NAME}: the model wrote a malformed reply ({reason}): "
            f"{candidate.finish_message or ''}".rstrip(": ")
        )


def _name(value: Any) -> str:
    """An enum's name, or the string the SDK kept for an unknown value."""
    if value is None:
        return ""
    return str(getattr(value, "value", value) or "")


def _parse(
    output_type: type[BaseModel],
    parts: list[Text | ToolCall | Reasoning],
    response: LLMResponse,
) -> BaseModel:
    """The answer parsed as ``output_type``; ``InvalidOutput`` (with ``response``) when it does not fit."""
    text = "".join(part.text for part in parts if isinstance(part, Text))
    try:
        return output_type.model_validate_json(strip_fence(text))
    except ValidationError as exc:
        raise InvalidOutput(
            f"{ADAPTER_NAME}: the answer does not fit {output_type.__name__}: "
            f"{exc.error_count()} validation error(s)",
            partial=response,
            validation_error=str(exc),
        ) from exc


def _usage(usage: genai_types.GenerateContentResponseUsageMetadata | None) -> LLMUsage | None:
    """Usage with ``input_tokens`` counting all input and ``output_tokens`` thoughts included."""
    if usage is None:
        return None
    candidates = usage.candidates_token_count
    thoughts = usage.thoughts_token_count
    output = (
        None if candidates is None and thoughts is None else (candidates or 0) + (thoughts or 0)
    )
    return LLMUsage(
        input_tokens=usage.prompt_token_count,
        output_tokens=output,
        cached_input_tokens=usage.cached_content_token_count,
        reasoning_tokens=thoughts,
    )


# ---- errors ----

_CONTEXT_PHRASES = (
    "input token count",
    "exceeds the maximum number of tokens",
    "context window",
    "context length",
    "too many tokens",
    "prompt is too long",
)
_MEDIA_WORDS = ("image", "pdf", "document", "audio", "video", "inline_data", "file_data")
_LIMIT_WORDS = ("too large", "too many", "exceed", "maximum", "too big")
_REJECT_WORDS = ("invalid", "not valid", "could not", "unable to", "unsupported", "corrupt")


def _invalid_reply(exc: ValueError) -> BadRequest:
    """The failure for a reply body the SDK could not decode, such as one that is not JSON."""
    return BadRequest(f"{ADAPTER_NAME}: invalid reply: {type(exc).__name__}: {exc}")


def _transport_failure(exc: Exception) -> ModelError | None:
    """The retryable failure for an aiohttp connection error or timeout, else ``None``.

    The loader always supplies ``httpx2`` clients; an adapter built without them
    lets the SDK make its async calls through aiohttp, whose errors are not
    ``httpx2`` ones.
    """
    if isinstance(exc, _AIOHTTP_TIMEOUT) or isinstance(exc, TimeoutError):
        return CallTimeout(f"{ADAPTER_NAME}: the request timed out")
    if isinstance(exc, _AIOHTTP_CONNECTION):
        return Transient(f"{ADAPTER_NAME}: connection failed: {type(exc).__name__}: {exc}")
    return None


def _unexpected(exc: Exception) -> BadRequest:
    """The failure for an exception no known SDK or transport error covers; it is not retried."""
    return BadRequest(f"{ADAPTER_NAME}: unexpected {type(exc).__name__} during the call: {exc}")


def _failure(exc: genai_errors.APIError | httpx2.HTTPError, request: LLMRequest) -> ModelError:
    """The ``ModelError`` that stands for an SDK or HTTP exception."""
    if isinstance(exc, genai_errors.APIError):
        code = int(exc.code or 0)
        status = str(exc.status or "")
        message = str(exc.message or "")
        cls = _status_failure(code, status, message, request)
        detail = f": {message}" if message else ""
        text = f"{ADAPTER_NAME}: HTTP {code}{f' {status}' if status else ''}{detail}"
        headers = getattr(exc.response, "headers", None) or {}
        wait = retry_after(headers)
        if cls is MediaLimit:
            return MediaLimit(text, limit=stated_media_limit(message), retry_after=wait)
        return cls(text, retry_after=wait)
    if isinstance(exc, httpx2.TimeoutException):
        return CallTimeout(f"{ADAPTER_NAME}: the request timed out")
    if isinstance(exc, httpx2.TransportError):
        return Transient(f"{ADAPTER_NAME}: connection failed: {exc}")
    return BadRequest(f"{ADAPTER_NAME}: the call failed: {type(exc).__name__}: {exc}")


def _status_failure(code: int, status: str, message: str, request: LLMRequest) -> type[ModelError]:
    text = message.lower()
    if code == 429 or status == "RESOURCE_EXHAUSTED":
        return RateLimited
    if code in (408, 504) or status == "DEADLINE_EXCEEDED":
        return CallTimeout
    if code >= 500 or status in ("UNAVAILABLE", "INTERNAL") or code == 409:
        return Transient
    if code in (401, 403) or status in ("UNAUTHENTICATED", "PERMISSION_DENIED"):
        return AuthError
    if "api key not valid" in text or "api_key_invalid" in text:
        return AuthError  # the Gemini API reports a bad key as 400 INVALID_ARGUMENT
    if code == 404 or status == "NOT_FOUND":
        return ConfigError
    if code == 413:
        return MediaLimit if has_media(request) else ContextExceeded
    if any(phrase in text for phrase in _CONTEXT_PHRASES):
        return ContextExceeded
    if "max_output_tokens" in text and ("maximum" in text or "exceed" in text or "range" in text):
        return ConfigError  # the reply ceiling set at load is above what the model allows
    if any(word in text for word in _MEDIA_WORDS):
        if any(word in text for word in _LIMIT_WORDS):
            return MediaLimit
        if any(word in text for word in _REJECT_WORDS):
            return MediaRejected
    return BadRequest
