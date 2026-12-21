# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import contextlib
import copy
import inspect
import json
import logging
import math
import re
import threading
import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Coroutine, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal, cast

import litellm
from pydantic import BaseModel, RootModel

from nooa.llm_types import (
    REFUSAL_FINISH_REASONS,
    AssistantReasoning,
    AssistantText,
    CacheBoundary,
    LLMResponse,
    LLMUsage,
    ToolCall,
)
from nooa.snapshot import cut, render_output
from nooa.unifiedllm.cache_policy import (
    add_session_affinity_header,
    apply_cache_policy,
    drop_chat_prompt_cache_key,
    enable_openai_explicit_cache,
    reject_boundary_dict,
    reject_legacy_cache_config,
    wrap_responses_text,
)
from nooa.unifiedllm.media_inputs import (
    _CONTEXT_LENGTH_RE,
    _TRANSIENT_RE,
    INPUT_AUDIO_FORMATS,
    MediaInput,
    _error_param,
    _error_texts,
    _http_status,
    _param_kind,
    _param_names_other_field,
    attachment_kind,
    filter_media_messages,
    image_limit,
    media_occurrences,
    rejected_media_kinds,
    sent_media_kinds,
    unsendable_occurrences,
    validate_media_inputs,
)

from . import replay_state, response_parts
from .admission import _current_admission_controller, _run_admitted_attempt
from .errors import EmptyContentError
from .http_config import HttpConfig
from .limits import REPLY_CAP_KEYS, ContextLimits
from .reasoning import ReasoningConfig, apply_reasoning_level
from .retry import _calculate_delay, _is_retryable_error, sync_retry, with_retry
from .retry_config import RetryConfig
from .structured_output import (
    StructuredOutputMode,
    anthropic_output_format,
    validate_structured_output_mode,
)

logger = logging.getLogger(__name__)

# Most requests media recovery adds after a failed request (``_media_search``).
_MEDIA_RECOVERY_LIMIT = 12
# Set while a media recovery request runs (the probe and every search
# request): it gets no endpoint retries, so the recovery budget counts
# endpoint requests.
_media_probe: ContextVar[bool] = ContextVar("media_probe", default=False)
# The whole exclusion set a media recovery request sends (the search's frozen
# baseline plus its trial set), local to that request; None outside recovery,
# where the connection's committed set applies. A concurrent call on the same
# client keeps its attachments.
_media_trial: ContextVar[frozenset | None] = ContextVar("media_trial", default=None)
# Holds the committed exclusions the call's original request was built with
# (set by ``_prepare_media_messages``), so a recovery searches from what that
# request really sent, not from what a concurrent call committed meanwhile.
_media_request_baseline: ContextVar[list[frozenset] | None] = ContextVar(
    "media_request_baseline", default=None
)


class _MediaBudgetSpent(Exception):
    """Raised inside ``_media_search`` when the recovery budget is used up."""


def _error_preview(exc: BaseException) -> str:
    """``str(exc)`` shortened for a log line by ``nooa.snapshot``."""
    return render_output(cut(str(exc), head=300, tail=100))


# Errors the general media fallback never probes: the request as a whole is
# wrong, and a shorter request without media could succeed by chance.
_NOT_MEDIA_RE = re.compile(
    r"content[ _-]?(?:policy|filter|management)|\bsafety\b|\bflagged\b|\bmoderation\b"
    r"|responsible ai|\btools?\s*[\[.]|\btool[_ ]choice\b|\bfunctions?\s*[\[.]"
    r"|\btool[_ ](?:use|result|call)s?\b|\btool[_ ](?:use_|call_)?ids?\b|\btool_use_id\b"
    r"|\broles? must alternate\b|\bmax_(?:completion_|output_)?tokens\b|\bcompletion tokens\b"
    r"|\btemperature\b|\btop_[pk]\b|\bextra inputs\b|\bmodel[ _]id\b|\binvalid model\b"
    r"|\bfunction declarations?\b|\bschema\b|response_format"
    r"|\bapi[_ ]key\b|authenticat|unauthori[sz]ed"
    r"|permission|model (?:not found|does not exist)|\bno such model\b|unknown model"
)


def _media_fallback_eligible(exc: BaseException) -> bool:
    """True if a failed request may be probed once without its media (general fallback).

    Only a non-transient refusal of the request (HTTP 400, 415 or 422)
    counts. Never a 413 (it counts only with media wording, as a rejection:
    ``rejected_media_kinds``), a 429, a timeout, a network error or a 5xx
    (the retry layer handles those), and never an error about
    authentication, the model, the context length, the per-request image
    limit, a content policy, the tools (tool_use/tool_result ids, roles that
    must alternate), sampling or token parameters, a function declaration or
    a schema: removing media would only hide such an error. A structured
    ``param`` that names no media part (``tools[0].function.parameters``)
    rules the fallback out.
    """
    if _http_status(exc) not in {400, 415, 422}:
        return False
    names = {cls.__name__ for cls in type(exc).__mro__}
    if names & {"ContextWindowExceededError", "ContentPolicyViolationError", "AdmissionError"}:
        return False
    if image_limit(exc) is not None:
        return False
    text = _error_texts(exc)
    param = _error_param(exc)
    if param and (_param_names_other_field(param) or _param_kind(param) is None):
        return False  # the provider named another parameter (model, temperature, tools, ...)
    named = re.search(r"\binvalid (?:value|type) for ['\"`]?([\w.\[\]]+)", text)
    if named and _param_kind(named.group(1)) is None:
        return False  # "Invalid value for 'temperature'": not an attachment
    return not (
        _CONTEXT_LENGTH_RE.search(text) or _NOT_MEDIA_RE.search(text) or _TRANSIENT_RE.search(text)
    )


# Bedrock/Anthropic reject requests where messages contain tool_call blocks but
# no tools= param is passed (e.g. PredictStrategy after a CodeAct turn).
# This flag tells litellm to auto-insert a dummy tool instead of raising.
litellm.modify_params = True

# litellm defaults to aiohttp for async HTTP (faster than httpx at high RPS).
# But it never closes sessions on shutdown, producing noisy ResourceWarnings:
#   "Unclosed client session" / "Unclosed connector"
# For an interactive agent making sequential calls the perf difference is irrelevant,
# and we already patch httpx for connection management. Disable aiohttp.
litellm.disable_aiohttp_transport = True

# Optional integration with nooa debug handler for LLM call tracking
# This allows the debug signal handler to show pending LLM calls
try:
    from nooa.runtime.debug_handler import llm_call_context as _llm_call_context

    _HAS_DEBUG_HANDLER = True
except ImportError:
    _HAS_DEBUG_HANDLER = False
    _llm_call_context = None


# Optional harness metrics callback — set by the agent framework via ContextVar.
# No reverse import needed: the callback is injected by actor.py at session start.
_llm_metrics_callback: ContextVar[Callable[[str, Any], None] | None] = ContextVar(
    "llm_metrics_callback", default=None
)


def _record_llm_metric(event: str, detail: Any = None) -> None:
    """Fire-and-forget metric recording. No-op if no callback is set.

    Swallows any exception from the callback — instrumentation must never
    break the LLM call flow.
    """
    cb = _llm_metrics_callback.get()
    if cb is not None:
        try:
            cb(event, detail)
        except Exception as e:  # noqa: BLE001
            logger.debug("Metric callback failed for event %r: %s", event, e)


def _record_admission_observation(detail: dict[str, Any]) -> None:
    """Record one admission outcome on the generation span and harness metrics."""
    _record_llm_metric("llm_queue", detail)
    try:
        from opentelemetry import trace as otel_trace

        span = otel_trace.get_current_span()
        if span and span.is_recording():
            span.add_event("llm.queue", attributes=detail)
    except Exception as e:  # noqa: BLE001
        logger.debug("Could not record LLM admission event: %s", e)


@contextmanager
def _track_llm_call(model: str, endpoint: str | None = None, prompt_tokens: int | None = None):
    """Track LLM call for debug purposes (if nooa debug handler is available)."""
    if _HAS_DEBUG_HANDLER and _llm_call_context:
        with _llm_call_context(model=model, endpoint=endpoint, prompt_tokens=prompt_tokens):
            yield
    else:
        yield


# Suppress harmless warning about litellm's async callback not being awaited
# (occurs during shutdown when async logging callbacks aren't fully cleaned up)
warnings.filterwarnings(
    "ignore",
    message="coroutine 'Logging.async_success_handler' was never awaited",
    category=RuntimeWarning,
)


# ============================================================================
# Per-client HTTP transport
# ============================================================================
# Previously this module monkey-patched httpx.AsyncClient globally at import
# time to force max_keepalive_connections=0 (prevents CLOSE_WAIT hangs). That
# affected *every* httpx client in the host process — user code and unrelated
# libraries included — and its config lived in a module global, so the most
# recently constructed client silently won (see GitLab #329).
#
# Instead, each UnifiedLLM client now owns its own httpx client(s), built from
# its HttpConfig, and passes them to litellm per call via litellm's
# caller-provided-client support. No global state, no monkey-patch, and two
# clients with different HttpConfigs stay fully independent.


class _ClientHttp:
    """Per-client HTTP transport: owns httpx clients + litellm wrappers.

    Builds one ``httpx.AsyncClient`` and one ``httpx.Client`` from the given
    ``HttpConfig`` (so the configured connection-pool limits — notably
    ``max_keepalive_connections`` — and timeouts apply to exactly this client's
    requests) and wraps them in the object litellm expects for the target
    provider:

    * The Responses API always routes through litellm's ``base_llm_http_handler``,
      which accepts an ``AsyncHTTPHandler`` / ``HTTPHandler`` for any provider, so
      responses clients always use those wrappers.
    * Chat Completions is provider-specific: OpenAI and OpenAI-compatible
      providers go through the OpenAI SDK path (``client=`` must be an
      ``AsyncOpenAI`` / ``OpenAI``), while anthropic/bedrock/etc. accept the
      ``AsyncHTTPHandler`` / ``HTTPHandler`` wrappers.

    If the correct wrapper can't be built (e.g. provider detection fails or the
    OpenAI SDK client can't be constructed) the corresponding wrapper is left as
    ``None`` and litellm falls back to building its own default client — the call
    still succeeds, it just doesn't get this client's custom pool/timeout.
    """

    def __init__(self, model: str, config: dict[str, Any], http_config: HttpConfig):
        import httpx

        self.http_config = http_config
        self._sync_closed = False
        self._async_closed = False
        self._timeout = http_config.to_httpx_timeout()
        self.limits = http_config.to_httpx_limits()

        # Mirror the SSL / redirect / default-header hardening litellm applies to
        # its own httpx clients, so handing litellm our client only changes the
        # connection-pool limits + timeout — not TLS verification, client certs,
        # or redirect handling (see GitLab #329 review). Falls back to plain
        # limits+timeout if litellm's internals move.
        hardening = self._httpx_hardening()

        # The per-client httpx clients. These are what carry this client's
        # connection-pool limits (incl. max_keepalive_connections) + timeouts.
        # transport is left as httpx's default so ``limits`` actually applies.
        self.httpx_async: httpx.AsyncClient = httpx.AsyncClient(
            limits=self.limits, timeout=self._timeout, **hardening
        )
        self.httpx_sync: httpx.Client = httpx.Client(
            limits=self.limits, timeout=self._timeout, **hardening
        )

        # litellm wrappers, filled in by _build_* below.
        self.async_client: Any = None
        self.sync_client: Any = None
        self._openai_clients: list[Any] = []

    @staticmethod
    def _httpx_hardening() -> dict[str, Any]:
        """Transport kwargs mirroring litellm's own httpx client construction.

        litellm builds its clients with SSL verification (``litellm.ssl_verify`` /
        ``SSL_VERIFY``), an optional client cert (``SSL_CERTIFICATE`` /
        ``litellm.ssl_certificate``), ``follow_redirects=True``, and a default
        User-Agent. We replicate that here so a client that supplies its own
        HttpConfig doesn't silently lose TLS/redirect behaviour.
        """
        try:
            import os

            from litellm.llms.custom_httpx.http_handler import (
                get_default_headers,
                get_ssl_configuration,
            )

            return {
                "verify": get_ssl_configuration(),
                "cert": os.getenv("SSL_CERTIFICATE", getattr(litellm, "ssl_certificate", None)),
                "follow_redirects": True,
                "headers": get_default_headers(),
            }
        except Exception as e:  # noqa: BLE001
            logger.debug("Falling back to minimal httpx transport config: %s", e)
            return {"follow_redirects": True}

    def _build_handler_wrappers(self) -> None:
        """Wrap the httpx clients in litellm's AsyncHTTPHandler / HTTPHandler."""
        from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

        # AsyncHTTPHandler eagerly creates an httpx.AsyncClient in __init__.
        # Build the wrapper object directly so there is no throwaway async client
        # to leak before replacing it with this _ClientHttp's managed client.
        async_handler = AsyncHTTPHandler.__new__(AsyncHTTPHandler)
        async_handler.timeout = self._timeout
        async_handler.event_hooks = None
        async_handler.client = self.httpx_async
        async_handler.client_alias = None
        self.async_client = async_handler

        sync_handler = HTTPHandler(timeout=self._timeout)
        try:
            sync_handler.client.close()  # close the throwaway sync client
        except Exception:  # noqa: BLE001
            pass
        sync_handler.client = self.httpx_sync
        self.sync_client = sync_handler

    def _build_completion_wrappers(self, model: str, config: dict[str, Any]) -> None:
        """Pick the right litellm client type for a Chat Completions provider."""
        try:
            _, provider, dynamic_api_key, dynamic_api_base = litellm.get_llm_provider(
                model,
                api_key=config.get("api_key"),
                api_base=config.get("api_base") or config.get("base_url"),
                custom_llm_provider=config.get("custom_llm_provider"),
            )
        except Exception as e:  # noqa: BLE001
            # Unknown/ambiguous model — don't risk handing an incompatible client
            # to a handler we can't identify. Let litellm build its own.
            logger.debug(
                "Could not detect provider for %r (%s); using litellm's default HTTP client.",
                model,
                e,
            )
            return

        openai_family = provider == "openai" or provider in getattr(
            litellm, "openai_compatible_providers", []
        )
        if not openai_family:
            # anthropic / bedrock / vertex / ... accept AsyncHTTPHandler|HTTPHandler
            # (guarded by isinstance in their handlers).
            self._build_handler_wrappers()
            return

        # OpenAI SDK path: client= must be an AsyncOpenAI / OpenAI wrapping httpx.
        api_key = config.get("api_key") or dynamic_api_key
        api_base = config.get("api_base") or config.get("base_url") or dynamic_api_base
        # CompletionClient's RetryConfig owns retries; calls set their own value.
        common: dict[str, Any] = {"timeout": self._timeout, "max_retries": 0}
        if api_key:
            common["api_key"] = api_key
        if api_base:
            common["base_url"] = api_base
        try:
            from openai import AsyncOpenAI, OpenAI

            self.async_client = AsyncOpenAI(http_client=self.httpx_async, **common)
            self.sync_client = OpenAI(http_client=self.httpx_sync, **common)
            self._openai_clients = [self.async_client, self.sync_client]
        except Exception as e:  # noqa: BLE001
            # e.g. no API key resolvable — fall back to litellm's own client so
            # auth/behaviour is preserved (this client just loses its custom pool).
            logger.debug(
                "Could not build OpenAI client for %r (%s); using litellm's default HTTP client.",
                model,
                e,
            )
            self.async_client = None
            self.sync_client = None

    @classmethod
    def for_completion(cls, model: str, config: dict[str, Any], http_config: HttpConfig):
        inst = cls(model, config, http_config)
        inst._build_completion_wrappers(model, config)
        return inst

    @classmethod
    def for_responses(cls, model: str, config: dict[str, Any], http_config: HttpConfig):
        inst = cls(model, config, http_config)
        # The Responses API always accepts the handler wrappers, regardless of
        # provider.
        inst._build_handler_wrappers()
        return inst

    def close(self) -> None:
        """Close the sync HTTP resources owned by this client."""
        if self._sync_closed:
            return
        self._sync_closed = True
        for oc in self._openai_clients:
            close = getattr(oc, "close", None)
            if close is not None and not inspect.iscoroutinefunction(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
        try:
            self.httpx_sync.close()
        except Exception:  # noqa: BLE001
            pass

    async def aclose(self) -> None:
        """Close both the sync and async HTTP resources owned by this client."""
        if not self._async_closed:
            self._async_closed = True
            for oc in self._openai_clients:
                close = getattr(oc, "close", None)
                if close is None or not inspect.iscoroutinefunction(close):
                    continue
                try:
                    await close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                await self.httpx_async.aclose()
            except Exception:  # noqa: BLE001
                pass
        self.close()


def _recursively_parse_json_strings(obj: Any) -> Any:
    """Recursively parse any string values that are valid JSON objects/arrays.

    Some models double-encode nested JSON, e.g., {"value": '{"key": "val"}'}.
    This function detects and parses such strings.
    """
    if isinstance(obj, str):
        # Try to parse as JSON if it looks like an object or array
        stripped = obj.strip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
                _record_llm_metric("json_double_decoded")
                # Recursively process the parsed result
                return _recursively_parse_json_strings(parsed)
            except json.JSONDecodeError:
                pass
        return obj
    elif isinstance(obj, dict):
        return {k: _recursively_parse_json_strings(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_recursively_parse_json_strings(item) for item in obj]
    return obj


# ── Response cleanup: JSON parsing ────────────────────────────────────
# Intercept point: JSON extraction and cleanup for structured output.
# Handles fence removal, control char cleanup, escape fixing, nested
# extraction. Consider making this an extensible pipeline in the future.


def extract_and_parse_json(text: str) -> dict[str, Any]:
    """Extract and parse JSON from text, with multiple fallback strategies"""
    original_text = text
    text = text.strip()

    markdown_pattern = r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```"
    markdown_match = re.fullmatch(markdown_pattern, text, re.DOTALL)
    if markdown_match:
        _record_llm_metric("json_fence_removed")
        text = markdown_match.group(1).strip()

    # Strip leading/trailing markdown bold/italic markers (* or **)
    text_before = text
    text = re.sub(r"^\*{1,3}\s*", "", text)
    text = re.sub(r"\s*\*{1,3}$", "", text)
    if text != text_before:
        _record_llm_metric("json_markdown_bold_stripped")

    if not text:
        raise json.JSONDecodeError(
            f"Empty text after processing. Original: `{original_text[:200]}` ...", original_text, 0
        )

    try:
        result = json.loads(text)
        # Handle double-encoded JSON in nested values
        return _recursively_parse_json_strings(result)
    except json.JSONDecodeError as first_error:
        if "[...]" in text or '"..."' in text or ": ..." in text:
            raise json.JSONDecodeError(
                "JSON contains abbreviations/ellipsis ([...] or \"...\" or ': ...'). "
                "You MUST provide the complete, unabbreviated JSON. Do not truncate or use placeholders. "
                "Write out ALL values in full.",
                text,
                first_error.pos,
            ) from first_error

    json_match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group(0))
            _record_llm_metric("json_nested_extraction")
            return _recursively_parse_json_strings(result)
        except json.JSONDecodeError:
            pass

    text_before = text
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text)
    if text != text_before:
        _record_llm_metric("json_control_chars_removed")
    text_before = text
    text = re.sub(r'\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})', r"\\\\", text)
    if text != text_before:
        _record_llm_metric("json_escape_fixed")

    try:
        result = json.loads(text)
        return _recursively_parse_json_strings(result)
    except json.JSONDecodeError as e:
        preview = text[:500] if len(text) > 500 else text
        raise json.JSONDecodeError(
            f"Failed to parse JSON after multiple cleanup attempts. Text preview: {preview}",
            text,
            e.pos,
        ) from e


def _resolve_schema_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve $ref references by inlining $defs definitions.

    Pydantic generates $ref/$defs for nested models. LLM APIs need
    flat schemas with type on every property. This inlines all
    references and removes $defs.
    """
    defs = schema.get("$defs", {})
    if not defs:
        return schema

    def _inline(node, _resolving=frozenset()):
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref_path = node["$ref"]
            if ref_path.startswith("#/$defs/"):
                def_name = ref_path[len("#/$defs/") :]
                if def_name in _resolving:
                    return {"type": "object"}  # break cycle for recursive models
                if def_name in defs:
                    return _inline(dict(defs[def_name]), _resolving | {def_name})
            # Unresolvable $ref (not in $defs or non-local) — replace with generic object
            # since LLM providers don't support $ref in tool schemas
            return {"type": "object"}
        result = {}
        for k, v in node.items():
            if k == "$defs":
                continue
            elif k == "properties" and isinstance(v, dict):
                result[k] = {pk: _inline(pv, _resolving) for pk, pv in v.items()}
            elif k in ("items", "additionalProperties") and isinstance(v, dict):
                result[k] = _inline(v, _resolving)
            elif k in ("anyOf", "oneOf", "allOf") and isinstance(v, list):
                result[k] = [_inline(i, _resolving) if isinstance(i, dict) else i for i in v]
            else:
                result[k] = v
        # Unwrap single-item allOf (Pydantic wraps $ref in allOf when Field has description)
        if "allOf" in result and len(result["allOf"]) == 1:
            merged = dict(result["allOf"][0])
            del result["allOf"]
            # Preserve sibling keys (e.g., description) alongside the unwrapped schema
            for k, v in result.items():
                if k not in merged:
                    merged[k] = v
            result = merged
        return result

    return _inline(schema)


def _strip_schema_noise(schema: dict[str, Any], *, strict: bool = False) -> dict[str, Any]:
    """Strip Pydantic noise (title, default) from a JSON schema recursively.

    These fields are auto-generated by Pydantic but add no value for LLM APIs
    and cause strict-mode rejections on some providers.

    When ``strict=True`` (OpenAI Responses API / Chat Completions strict mode):
    - Forces ``additionalProperties: false`` on every object type
    - Ensures every object has ``properties`` and ``required`` keys
    - Strips extra keys not in the strict-mode allowlist
    """
    STRIP_KEYS = frozenset({"title", "default"})
    # Strict mode only allows these keys (OpenAI spec)
    STRICT_ALLOWED = frozenset(
        {
            "type",
            "description",
            "enum",
            "const",
            "properties",
            "required",
            "items",
            "additionalProperties",
            "anyOf",
            "oneOf",
            "allOf",
        }
    )

    def _strip(node):
        if not isinstance(node, dict):
            return node
        if strict:
            cleaned = {k: v for k, v in node.items() if k in STRICT_ALLOWED}
        else:
            cleaned = {k: v for k, v in node.items() if k not in STRIP_KEYS}
        if "properties" in cleaned:
            cleaned["properties"] = {k: _strip(v) for k, v in cleaned["properties"].items()}
        if "items" in cleaned and isinstance(cleaned["items"], dict):
            cleaned["items"] = _strip(cleaned["items"])
        if "additionalProperties" in cleaned and isinstance(cleaned["additionalProperties"], dict):
            cleaned["additionalProperties"] = _strip(cleaned["additionalProperties"])
        for key in ("anyOf", "oneOf", "allOf"):
            if key in cleaned and isinstance(cleaned[key], list):
                cleaned[key] = [_strip(i) if isinstance(i, dict) else i for i in cleaned[key]]
        if strict and cleaned.get("type") == "object":
            cleaned["additionalProperties"] = False
            cleaned.setdefault("properties", {})
            cleaned["required"] = list(cleaned["properties"].keys())
        return cleaned

    return _strip(schema)


def _clean_schema(schema: dict[str, Any], *, strict: bool = False) -> dict[str, Any]:
    """Clean a Pydantic-generated JSON schema for LLM tool use.

    1. Resolves $ref/$defs inline (providers need flat schemas)
    2. Strips title/default noise (Pydantic artifacts, no LLM value)
    3. Ensures top-level structure has type/properties/required
    4. When ``strict=True``: enforces OpenAI strict-mode constraints
       (additionalProperties: false everywhere, properties+required on all objects)
    """
    resolved = _resolve_schema_refs(schema)
    cleaned = _strip_schema_noise(resolved, strict=strict)
    # Ensure standard top-level structure
    result = {
        "type": cleaned.get("type", "object"),
        "properties": cleaned.get("properties", {}),
        "required": cleaned.get("required", []),
    }
    if strict:
        result["additionalProperties"] = False
    return result


def _strict_schema_valid(schema: dict[str, Any]) -> bool:
    """Check whether a schema satisfies OpenAI strict-mode requirements.

    Every property node must have a ``type`` key (or ``anyOf``/``oneOf``),
    and every object must have ``required`` listing ALL property keys.
    Returns False if any node violates these constraints.
    """

    def _check(node: dict[str, Any]) -> bool:
        if not isinstance(node, dict):
            return True
        # A property node needs type or a union discriminator
        if (
            "type" not in node
            and "anyOf" not in node
            and "oneOf" not in node
            and "allOf" not in node
        ):
            return False
        # Object nodes: required must list every property key
        if (
            node.get("type") == "object"
            and "properties" in node
            and set(node.get("required", [])) != set(node["properties"].keys())
        ):
            return False
        # Array nodes: strict mode requires typed `items`. Strict cleaning drops
        # prefixItems (tuples) and other non-allowlisted array keywords, which can
        # leave an array with no usable `items` — the Responses API then rejects
        # "array schema missing items". Treat such arrays as strict-invalid so the
        # caller falls back to a Responses-safe non-strict schema. See issue 232.
        if node.get("type") == "array":
            items = node.get("items")
            if not isinstance(items, dict) or not any(
                k in items for k in ("type", "anyOf", "oneOf", "allOf", "enum", "const")
            ):
                return False
        for v in node.get("properties", {}).values():
            if isinstance(v, dict) and not _check(v):
                return False
        if isinstance(node.get("items"), dict) and not _check(node["items"]):
            return False
        for key in ("anyOf", "oneOf", "allOf"):
            for item in node.get(key, []):
                if isinstance(item, dict) and not _check(item):
                    return False
        return True

    return _check(schema)


@dataclass
class Tool:
    """Standardized tool representation across all LLM APIs

    Clean design: Either provide parameters_model (Pydantic) or it's auto-generated from callable.

    - parameters_model: Pydantic model defining parameter schema (recommended)
    - If None, auto-generates from callable's signature
    - Preserves all type information (Union, nested models, TypedDict, etc.)
    """

    name: str
    description: str
    callable: Callable
    parameters_model: type["BaseModel"] | None = None  # Pydantic model for parameters

    def get_parameter_schema(self, *, strict: bool = False) -> dict[str, Any]:
        """Get the JSON schema for parameters.

        If parameters_model is provided, use its schema.
        Otherwise, auto-generate from callable signature.

        The returned schema has $ref resolved inline and Pydantic noise
        (title, default) stripped — clean for any LLM provider.

        Args:
            strict: When True, enforce OpenAI strict-mode constraints
                (additionalProperties: false everywhere, all objects need
                properties+required).
        """
        if self.parameters_model is not None:
            schema = self.parameters_model.model_json_schema()
        else:
            schema = self._auto_generate_raw_schema()

        return _clean_schema(schema, strict=strict)

    def _auto_generate_raw_schema(self) -> dict[str, Any]:
        """Auto-generate parameter schema from callable signature."""
        from pydantic import create_model

        sig = inspect.signature(self.callable)
        field_definitions = {}

        for param_name, param in sig.parameters.items():
            if param_name == "self":
                continue

            param_type = param.annotation if param.annotation != inspect.Parameter.empty else str
            default = ... if param.default == inspect.Parameter.empty else param.default

            field_definitions[param_name] = (param_type, default)

        if not field_definitions:
            # No parameters
            return {"type": "object", "properties": {}, "required": []}

        # Create temporary Pydantic model
        TempModel = create_model(f"{self.name}_params", **field_definitions)
        return TempModel.model_json_schema()


def create_tool_from_callable(tool_callable: Callable) -> Tool:
    """Extract Tool metadata from a Python function

    Creates a Tool with auto-generated parameter schema from the callable's signature.
    """
    docstring = tool_callable.__doc__ or f"Call the {tool_callable.__name__} function"

    # Let Tool auto-generate the schema from the callable
    return Tool(
        name=tool_callable.__name__,
        description=docstring,
        callable=tool_callable,
        parameters_model=None,  # Will auto-generate from signature
    )


# --- Bedrock JSON schema sanitization (gl-134) ---
# Bedrock Claude rejects schemas with certain JSON schema keywords.
# We strip/fix these for Bedrock models and rely on Pydantic's client-side
# validation instead.
#
# Source of truth: AWS ML Blog "Structured outputs on Amazon Bedrock"
# https://aws.amazon.com/blogs/machine-learning/structured-outputs-on-amazon-bedrock-schema-compliant-ai-responses/
# The blog lists numerical constraints, string constraints, and
# additionalProperties != false as "Not supported". As of 2025-04-21,
# numerical + maxItems actively 400; string constraints are silently
# accepted today but could be tightened at any time (like the numerical
# constraints were on Apr 20), so we strip them defensively.

_BEDROCK_STRIP_KEYWORDS = frozenset(
    {
        # Numerical — actively rejected (HTTP 400)
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        # Array — actively rejected (HTTP 400). maxItems, plus prefixItems
        # (heterogeneous tuples) and uniqueItems (sets): Bedrock's
        # output_config.format.schema reports these "not supported". Stripping
        # them degrades the schema to a plain array; PredictStrategy still
        # validates the exact tuple/set type client-side. See issue 232.
        "maxItems",
        "prefixItems",
        "uniqueItems",
        # String — blog says unsupported; currently accepted but stripped
        # defensively to avoid the next silent enforcement tightening.
        "minLength",
        "maxLength",
        "pattern",
    }
)


def _is_bedrock_model(model: str) -> bool:
    """Return True if the model string routes to AWS Bedrock."""
    m = model.lower()
    return "bedrock" in m or "/aws/" in m or m.startswith("aws/")


def _is_anthropic_model(model: str) -> bool:
    """Return True if the model is served by Anthropic (direct or via Bedrock).

    Used to gate features that are only meaningful for Anthropic's API,
    such as the explicit ``cache_control`` markers that don't affect
    OpenAI's automatic byte-prefix cache.

    Bedrock routes are only counted as Anthropic when the model id
    actually mentions Anthropic or Claude — otherwise we'd over-match
    Bedrock-hosted Titan/Cohere/Llama, which don't use the marker.
    """
    m = model.lower()
    if "anthropic" in m or m.startswith(("claude/", "claude-")):
        return True
    return _is_bedrock_model(model) and "claude" in m


def _validate_anthropic_message_order(
    messages: Sequence[dict[str, Any] | CacheBoundary],
) -> None:
    """Reject chat layouts Anthropic would silently reorder."""
    from nooa.context_blocks.exceptions import UnsupportedContextLayout

    saw_non_system = False
    for message in messages:
        if isinstance(message, CacheBoundary):
            continue
        if message.get("role") == "system":
            if saw_non_system:
                raise UnsupportedContextLayout(
                    "Anthropic requires all system context before conversation messages"
                )
        else:
            saw_non_system = True


def _sanitize_schema_for_bedrock(schema: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy *schema* and strip/fix keywords unsupported by Bedrock.

    Bedrock Claude rejects:
    - Numerical: minimum, maximum, exclusiveMinimum, exclusiveMaximum, multipleOf
    - String: minLength, maxLength, pattern (docs say unsupported; stripped defensively)
    - Array: maxItems (rejected), minItems > 1 (only 0 and 1 allowed)
    - Object: additionalProperties set to anything other than false

    Assumes Pydantic v2 schema output shapes. Does not recurse into
    prefixItems, patternProperties, or dependentSchemas (Pydantic v2
    does not emit these for typical models).
    """
    schema = copy.deepcopy(schema)
    _strip_unsupported_keys(schema)
    return schema


def _strip_unsupported_keys(node: Any) -> None:
    """Recursively fix unsupported Bedrock keywords in a schema node in-place."""
    if not isinstance(node, dict):
        return

    # Strip keywords that Bedrock rejects outright
    for key in list(node.keys()):
        if key in _BEDROCK_STRIP_KEYWORDS:
            del node[key]

    # minItems: Bedrock only accepts 0 or 1; clamp higher values to 1
    if "minItems" in node and isinstance(node["minItems"], int) and node["minItems"] > 1:
        node["minItems"] = 1

    # additionalProperties: Bedrock only accepts false
    if "additionalProperties" in node and node["additionalProperties"] is not False:
        node["additionalProperties"] = False

    # Recurse into sub-schemas
    for key in ("properties", "$defs", "definitions"):
        if key in node and isinstance(node[key], dict):
            for v in node[key].values():
                _strip_unsupported_keys(v)
    if "items" in node and isinstance(node["items"], dict):
        _strip_unsupported_keys(node["items"])
    for key in ("allOf", "anyOf", "oneOf"):
        if key in node and isinstance(node[key], list):
            for item in node[key]:
                _strip_unsupported_keys(item)
    if "not" in node and isinstance(node["not"], dict):
        _strip_unsupported_keys(node["not"])


# OpenAI structured-output (json_schema) supports only this keyword subset. Anything
# else (uniqueItems, prefixItems, minItems/maxItems, pattern, format, numeric bounds, …)
# is rejected outright — even in non-strict mode. We strip to this set when sending a
# non-strict schema for return types that cannot satisfy strict mode.
_RESPONSE_SCHEMA_ALLOWED_KEYS = frozenset(
    {
        "type",
        "description",
        "enum",
        "const",
        "properties",
        "required",
        "items",
        "additionalProperties",
        "anyOf",
        "oneOf",
        "allOf",
    }
)


def _schema_strict_compatible(schema: dict[str, Any]) -> bool:
    """Return True if *schema* can be expressed under OpenAI strict structured outputs.

    Strict mode cannot represent several JSON Schema shapes that Pydantic emits for
    perfectly valid Python return types:

    - **free-form objects** (``dict[str, T]`` / bare ``dict``) — strict requires
      ``additionalProperties: false`` and every key declared in ``properties``;
    - **untyped arrays** (bare ``list``) — strict requires ``items`` with a type;
    - **heterogeneous tuples** (``tuple[int, str]``) — emitted as ``prefixItems``;
    - **unique arrays** (``set[T]``) — emitted with ``uniqueItems``.

    When this returns False the caller falls back to a non-strict json_schema so the
    request is accepted; PredictStrategy still validates the parsed output against the
    real Pydantic model (with retries) client-side.

    Note: callers pass the ``_resolve_schema_refs`` output, whose cycle-breaking turns
    recursive models into a property-less ``{"type": "object"}``. Such models therefore
    classify as incompatible and take the (safe) non-strict path — the request still
    succeeds and the value is validated client-side; only the schema hint is loosened.
    """

    def _has_type(node: Any) -> bool:
        # A schema node is "typed" (expressible in strict mode) if it declares a type
        # or a union/enum discriminator. Pydantic emits an empty ``{}`` for untyped
        # members (bare ``list`` items, ``Any``), which strict mode rejects.
        return isinstance(node, dict) and any(
            k in node for k in ("type", "anyOf", "oneOf", "allOf", "enum", "const")
        )

    def _check(node: Any) -> bool:
        if not isinstance(node, dict):
            return True
        # Untyped node (Pydantic emits ``{}`` for ``Any`` / untyped members). Strict
        # mode requires a type on every node, so route these to the non-strict path.
        if not _has_type(node):
            return False
        node_type = node.get("type")
        if node_type == "object":
            extra = node.get("additionalProperties")
            if isinstance(extra, dict) or extra is True:
                return False  # free-form dict
            if "properties" not in node:
                return False  # free-form object with no declared keys
        if node_type == "array":
            if "prefixItems" in node:
                return False  # heterogeneous tuple
            if node.get("uniqueItems"):
                return False  # set
            if not _has_type(node.get("items")):
                return False  # untyped / bare list
        for value in node.get("properties", {}).values():
            if not _check(value):
                return False
        if isinstance(node.get("items"), dict) and not _check(node["items"]):
            return False
        if isinstance(node.get("additionalProperties"), dict) and not _check(
            node["additionalProperties"]
        ):
            return False
        for key in ("anyOf", "oneOf", "allOf"):
            for item in node.get(key, []):
                if isinstance(item, dict) and not _check(item):
                    return False
        return True

    return _check(schema)


def _loose_response_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Reduce *schema* to the OpenAI-supported keyword subset for a non-strict request.

    Resolves ``$ref``/``$defs`` and recursively drops keywords OpenAI rejects
    (``uniqueItems``, ``prefixItems``, ``minItems``/``maxItems``, ``pattern``, numeric
    bounds, Pydantic ``title``/``default`` noise, …). The result is intentionally loose:
    it guides the model, while PredictStrategy enforces the exact type client-side.
    """
    resolved = _resolve_schema_refs(schema)

    def _strip(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        out = {k: v for k, v in node.items() if k in _RESPONSE_SCHEMA_ALLOWED_KEYS}
        if "properties" in out and isinstance(out["properties"], dict):
            out["properties"] = {k: _strip(v) for k, v in out["properties"].items()}
        if isinstance(out.get("items"), dict):
            out["items"] = _strip(out["items"])
        if isinstance(out.get("additionalProperties"), dict):
            out["additionalProperties"] = _strip(out["additionalProperties"])
        for key in ("anyOf", "oneOf", "allOf"):
            if isinstance(out.get(key), list):
                out[key] = [_strip(i) if isinstance(i, dict) else i for i in out[key]]
        # The Azure Responses endpoint rejects "object schema missing properties" and
        # "array schema missing items" even in non-strict mode. Supply empty defaults so
        # free-form dicts and tuples (which legitimately omit these) are accepted; an
        # empty schema means "any", matching the loose intent.
        if out.get("type") == "object" and "properties" not in out:
            out["properties"] = {}
        if out.get("type") == "array" and "items" not in out:
            out["items"] = {}
        return out

    return _strip(resolved)


def _maybe_sanitize_response_format(
    model: str, output_model: type[BaseModel]
) -> type[BaseModel] | dict[str, Any]:
    """Choose the response_format payload for *output_model* per provider.

    - **Bedrock**: always a sanitized strict json_schema dict (unchanged).
    - **Other providers** (OpenAI/Azure/NIM chat completions): return the Pydantic model
      as-is so litellm builds a strict json_schema — UNLESS the schema cannot satisfy
      strict mode (free-form dict, bare/untyped list, tuple, set), in which case we send
      a non-strict json_schema so the request is accepted. See issue 232.
    """
    if _is_bedrock_model(model):
        schema = _sanitize_schema_for_bedrock(output_model.model_json_schema())
        return {
            "type": "json_schema",
            "json_schema": {
                "name": output_model.__name__,
                "strict": True,
                "schema": schema,
            },
        }

    raw_schema = output_model.model_json_schema()
    if _schema_strict_compatible(_resolve_schema_refs(raw_schema)):
        return output_model

    return {
        "type": "json_schema",
        "json_schema": {
            "name": output_model.__name__,
            "strict": False,
            "schema": _loose_response_schema(raw_schema),
        },
    }


def _responses_output_params(output_model: type[BaseModel]) -> dict[str, Any]:
    """Structured-output params for the Responses API (``litellm.responses``).

    The Responses API is the strict-mode counterpart of chat completions'
    ``_maybe_sanitize_response_format``. litellm's ``text_format`` convenience builds a
    *strict* ``text.format`` json_schema from the Pydantic model, which the API rejects
    for free-form dicts, bare/untyped lists, tuples, and sets (see issue 232).

    - strict-compatible schema → ``{"text_format": output_model}`` (litellm builds strict);
    - otherwise → an explicit non-strict ``text.format`` so the request is accepted.
      litellm passes a provided ``text`` through verbatim (``text_format`` is then ignored).
      PredictStrategy still validates the parsed output against the real model client-side.
    """
    raw_schema = output_model.model_json_schema()
    if _schema_strict_compatible(_resolve_schema_refs(raw_schema)):
        return {"text_format": output_model}
    return {
        "text": {
            "format": {
                "type": "json_schema",
                "name": output_model.__name__,
                "strict": False,
                "schema": _loose_response_schema(raw_schema),
            }
        }
    }


# Bedrock/Anthropic reject messages containing tool_call blocks when no tools= param
# is set. litellm.modify_params=True should add a dummy tool, but doesn't work in all
# code paths (e.g. litellm router). We detect and handle this ourselves.
_DUMMY_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "_placeholder",
        "description": "Placeholder tool (not callable).",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


def _needs_dummy_tool(model: str) -> bool:
    """Return True if the model's provider requires tools= when tool_calls are present."""
    model_lower = model.lower()
    # Bedrock models come in many prefix forms: "bedrock/", "aws/anthropic/bedrock-...", etc.
    if _is_bedrock_model(model):
        return True
    # Direct Anthropic API calls
    return model_lower.startswith(("anthropic/", "anthropic."))


def _messages_have_tool_calls(
    messages: Sequence[dict[str, Any] | LLMResponse | CacheBoundary],
) -> bool:
    """Return True if any message contains tool_call blocks."""
    for msg in messages:
        if msg.get("role") == "assistant":
            if msg.get("tool_calls"):
                return True
            # Anthropic-style: content list with tool_use blocks
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        return True
    return False


def _instantiate_output_model(output_model: type[BaseModel], json_data: Any) -> BaseModel:
    """Instantiate a Pydantic model from parsed JSON data.

    Handles both regular BaseModel (kwargs) and RootModel (positional arg).
    RootModel is used for dict/list return types where the value is returned directly.
    """
    if issubclass(output_model, RootModel):
        # RootModel takes the value directly as a positional argument
        return output_model(json_data)
    else:
        # Regular BaseModel takes kwargs
        return output_model(**json_data)


class TokenCalibration:
    """Per-model EMA calibration of token estimates against API-reported usage.

    litellm's token_counter uses OpenAI's cl100k_base tokenizer for all models
    and ignores chat-template overhead, under-counting by 1.4–2.4× depending on
    the model family.  After each LLM call we observe the *actual* prompt token
    count from ``response.usage`` and maintain a running ratio so that future
    estimates are corrected.

    The ratio is an exponential moving average (EMA) that adapts quickly —
    after ~10 observations the initial value's influence drops below 3%.
    Before any observation arrives, ``default_ratio`` (1.0) is used — callers
    who want a conservative first estimate can raise this.
    """

    __slots__ = ("_ratios", "_alpha", "_default_ratio")

    def __init__(self, *, alpha: float = 0.3, default_ratio: float = 1.0):
        self._ratios: dict[str, float] = {}
        self._alpha = alpha
        self._default_ratio = default_ratio

    def update(self, model: str, estimated: int, actual: int) -> None:
        """Record one observation after an LLM call."""
        if estimated <= 0 or actual <= 0:
            return
        observed = actual / estimated
        prev = self._ratios.get(model)
        if prev is None:
            self._ratios[model] = observed
        else:
            self._ratios[model] = self._alpha * observed + (1 - self._alpha) * prev

    def ratio(self, model: str) -> float:
        """Current calibration ratio for *model* (default if unseen)."""
        return self._ratios.get(model, self._default_ratio)

    def calibrate(self, model: str, estimated: int) -> int:
        """Apply the calibration ratio to a raw estimate."""
        return int(estimated * self.ratio(model))

    def __repr__(self) -> str:
        entries = ", ".join(f"{m}: {r:.3f}" for m, r in self._ratios.items())
        return f"TokenCalibration({{{entries}}})"


# Module-level singleton so all UnifiedLLM instances share calibration data.
_token_calibration = TokenCalibration()


def _wrapped_block_text(value: Any) -> str | None:
    """Join text from a list of input_text/output_text/text blocks, if any."""
    if not isinstance(value, list):
        return None
    texts = [
        block["text"]
        for block in value
        if isinstance(block, dict) and isinstance(block.get("text"), str)
    ]
    return "\n".join(texts) if texts else None


def _token_counter_block(block: Any) -> Any:
    """Retag one Responses content block into a shape litellm's token_counter
    recognizes (text/image_url/tool_use/tool_result/thinking/tool_reference).
    Anything else (e.g. an already-portable block) passes through unchanged."""
    if not isinstance(block, dict):
        return block
    if block.get("type") in {"input_text", "output_text"}:
        return {**block, "type": "text"}
    if block.get("type") == "input_image":
        return {"type": "image_url", "image_url": block.get("image_url")}
    return block


def _token_counter_messages(
    messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
) -> list[Any]:
    """Build a calibration-only view litellm.token_counter can actually count.

    litellm's token_counter only recognizes text/image_url/tool_use/
    tool_result/thinking/tool_reference block types and raises on
    ResponsesClient's input_text/output_text/input_image blocks (see
    _transform_messages), which would otherwise always fall through to the
    per-message fallback below and silently drop that content from the
    estimate -- collapsing it toward zero and inflating the calibration
    ratio by whatever multiple was missed. The fallback itself only sums
    "text" blocks, so an image billed real tokens by the API still counted
    as zero even after falling back.

    A native function_call_output item's wrapped `output` (see
    _transform_messages) is invisible to token_counter entirely -- confirmed
    against the real counter, a short and a very long tool result count
    identically -- so it never raises and never falls back to the
    per-message loop either; the text is just silently worth zero tokens.
    Representing it as an ordinary role/content message gives it the same
    real chat-template accounting every other message gets.
    """
    view = []
    for msg in messages:
        if not isinstance(msg, dict):
            view.append(msg)
            continue
        content = msg.get("content")
        if isinstance(content, list):
            msg = {
                **msg,
                "content": [_token_counter_block(block) for block in content],
            }
        elif msg.get("type") == "function_call_output":
            text = _wrapped_block_text(msg.get("output"))
            if text is None and isinstance(msg.get("output"), str):
                text = msg["output"]
            if text:
                msg = {"role": "tool", "content": text}
        view.append(msg)
    return view


def _instructions_as_developer_item(api_params: dict[str, Any], instructions: str | None) -> None:
    """Put the system prompt first in ``input`` as a developer message (in place).

    The top-level ``instructions`` field is not used: from GPT-6.2 on, OpenAI
    appends it after ``input``, outside the prompt cache, and bills it at the
    uncached rate on every request. A leading developer message is cached on
    every model. https://developers.openai.com/api/docs/guides/prompt-caching
    """
    if instructions:
        developer = {"role": "developer", "content": [wrap_responses_text(instructions)]}
        api_params["input"] = [developer, *api_params["input"]]


def _calibration_instructions(api_params: dict[str, Any], instructions: str | None) -> str | None:
    """Return all instruction text the request bills: the developer item and any passthrough.

    A caller may still set ``instructions`` through client config or call
    kwargs; that field is sent as-is and must count toward calibration too.
    The developer text is already in ``input`` only once, so it is not doubled.
    """
    passthrough = api_params.get("instructions")
    parts = [text for text in (instructions, passthrough) if isinstance(text, str) and text]
    return "\n\n".join(parts) or None


def _update_token_calibration(
    model: str,
    messages: Sequence[dict[str, Any] | LLMResponse | CacheBoundary],
    usage: LLMUsage,
    tools: list[dict[str, Any]] | None = None,
    *,
    instructions: str | None = None,
) -> None:
    """Update token calibration from an API response's usage data.

    The recorded ratio is ``actual / estimated`` where ``actual`` is the API's
    reported ``prompt_tokens``. For the ratio to reflect the model tokenizer's
    real skew (and not a *coverage* gap), ``estimated`` must count the SAME
    request the API billed:

    * **messages-mode** ``token_counter`` (not a per-message text sum) so the
      chat-template / role framing the API charges is included, and
    * the **tool/function schemas** that were sent (``tools``) — for an agent
      with a large tool surface these are a big, fixed per-call cost that the
      API bills in ``prompt_tokens``. Omitting them (the old behavior, which
      summed only message text) made ``estimated`` far smaller than ``actual``
      and inflated the ratio (observed ~2.7x), which then scaled every
      displayed/triggering token count up by that bogus factor.
    """
    actual = usage.input_tokens
    if actual <= 0:
        return
    # Responses lifts the leading system prompt out of input. It is still
    # billed input, so include it in the estimate without copying history.
    message_list = list(messages)
    if instructions:
        message_list = [{"role": "system", "content": instructions}, *message_list]
    # Calibration is best-effort: it must NEVER raise out of the (already paid)
    # response path. The whole estimate — primary AND fallback — is guarded.
    try:
        counted = _token_counter_messages(message_list)
        try:
            estimated = litellm.token_counter(model=model, messages=counted)
            if tools:
                # Count the full messages+tools payload the way the API bills it,
                # then take the larger of the bare and with-tools counts
                # (with_tools is normally >= bare; max only guards a tokenizer
                # that returns less with tools attached).
                with_tools = litellm.token_counter(
                    model=model, messages=counted, tools=cast(Any, tools)
                )
                estimated = max(estimated, with_tools)
        except Exception:
            # token_counter can reject some message/tool shapes; fall back to the
            # per-message text sum rather than skip calibration entirely.
            estimated = 0
            for msg in counted:
                content = msg.get("content")
                if isinstance(content, str):
                    estimated += litellm.token_counter(model=model, text=content)
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            estimated += litellm.token_counter(
                                model=model, text=part.get("text", "")
                            )
        _token_calibration.update(model, estimated, actual)
    except Exception:
        logger.debug("token calibration skipped (estimate failed)", exc_info=True)


_quiet_litellm_lock = threading.Lock()
_quiet_litellm_depth = 0
_quiet_litellm_previous = False


@contextmanager
def _quiet_litellm_lookup():
    """Stop LiteLLM's "Provider List" banner while a lookup runs.

    LiteLLM prints the banner before it raises for a model it cannot map to a
    provider, even when the caller handles the exception. The setting is
    global, so overlapping lookups (threads) share one saved value, and the
    last one to finish restores it.
    """
    global _quiet_litellm_depth, _quiet_litellm_previous
    with _quiet_litellm_lock:
        if _quiet_litellm_depth == 0:
            _quiet_litellm_previous = litellm.suppress_debug_info
            litellm.suppress_debug_info = True
        _quiet_litellm_depth += 1
    try:
        yield
    finally:
        with _quiet_litellm_lock:
            _quiet_litellm_depth -= 1
            if _quiet_litellm_depth == 0:
                litellm.suppress_debug_info = _quiet_litellm_previous


class UnifiedLLM(ABC):
    _registry_config: dict[str, Any] | None
    cache_breakpoint: Literal["auto", "openai", "anthropic"] | None
    retry_config: RetryConfig | None = None  # endpoint retries; also bounds media recovery

    def __init__(
        self,
        model: str,
        *,
        structured_output_mode: StructuredOutputMode = None,
        reasoning_levels: dict[str, dict[str, Any]] | None = None,
        reasoning_default: str | None = None,
        reasoning_level: str | None = None,
        media_inputs: list[MediaInput] | tuple[MediaInput, ...] | None = None,
        context_window: int | None = None,
        token_calibration: bool = True,
        **config,
    ):
        if not isinstance(token_calibration, bool):
            raise TypeError(
                f"token_calibration must be True or False, got {type(token_calibration).__name__}"
            )
        self.structured_output_mode = validate_structured_output_mode(structured_output_mode)
        if self.structured_output_mode == "anthropic" and not isinstance(self, CompletionClient):
            raise ValueError(
                "structured_output_mode='anthropic' requires CompletionClient, not Responses"
            )
        reject_legacy_cache_config(config)
        # Freeze prevents field assignment, not mutations inside nested Any
        # settings. Detach this small configuration once, never the history.
        self._reasoning_config = ReasoningConfig(
            levels=reasoning_levels, default=reasoning_default
        ).model_copy(deep=True)
        if reasoning_level is not None:
            self._reasoning_config.settings(reasoning_level)
        self.reasoning_level = reasoning_level
        self.media_inputs = validate_media_inputs(media_inputs)
        # Attachment occurrences the current connection rejected; reset when
        # a request goes to another model or endpoint.
        self._media_exclusions: tuple[tuple[Any, ...] | None, set[Any]] = (None, set())
        # Attachment occurrences already counted as media_unsendable.
        self._unsendable_reported: set[Any] = set()
        self.model = model
        self.config = config
        self._context_window = context_window
        # False: no local tokenizer count after each response, and count_tokens
        # returns the uncalibrated count.
        self.token_calibration = token_calibration
        self._registry_config = None
        self.cache_breakpoint = None
        # Per-client HTTP transport (httpx clients + litellm wrappers). Set by
        # concrete subclasses; guarded here so base helpers stay safe.
        self._http: _ClientHttp | None = None

    @property
    def reasoning_levels(self) -> tuple[str, ...] | None:
        """Selectable levels; None means unknown, () means unsupported."""
        levels = self._reasoning_config.levels
        return None if levels is None else tuple(levels)

    @property
    def reasoning_default(self) -> str | None:
        """Documented route default; not a request override."""
        return self._reasoning_config.default

    def _prepare_call_config(self, overrides: dict[str, Any]) -> dict[str, Any]:
        """Merge the client configuration with per-call ``overrides`` for one request.

        ``api_base`` and ``base_url`` are two spellings of the same endpoint:

        - An endpoint override of ``None``, ``""`` or only whitespace counts as no
          override. Clearing the
          configured endpoint would send the request, with its credentials, to
          the provider's default endpoint instead of the configured gateway.
        - A non-None override of one spelling also replaces the other spelling if
          the client configuration sets it. Leaving the old value would give
          LiteLLM two different endpoints, and Responses requests copy
          ``base_url`` over ``api_base``. Both spellings are kept (rather than
          dropping one) because LiteLLM's async provider detection reads
          ``base_url``, and because an override equal to the configured URL must
          leave the route, and therefore the media permissions, unchanged.
        """
        from nooa.unifiedllm.route_identity import no_endpoint_override

        overrides = {
            key: value
            for key, value in overrides.items()
            if not (key in ("api_base", "base_url") and no_endpoint_override(value))
        }
        params = apply_reasoning_level(
            self._reasoning_config, self.model, self.config, overrides, self.reasoning_level
        )
        for alias, other in (("api_base", "base_url"), ("base_url", "api_base")):
            if alias in overrides and other not in overrides and other in params:
                params[other] = overrides[alias]
        return params

    def _request_media_inputs(self, call_config: dict[str, Any]) -> tuple[MediaInput, ...]:
        """A replacement route never inherits permissions from this connection.

        ``api_base`` and ``base_url`` are compared as one endpoint, so the
        configured URL under the other spelling keeps the permissions. URLs are
        normalized by route_identity.endpoint_changed, like context windows.
        """
        from nooa.unifiedllm.route_identity import endpoint_changed

        if (
            self._effective_model(call_config) != self.model
            or endpoint_changed(self.config, call_config)
            # A request with no endpoint goes to the provider default.
            or (
                any(self.config.get(key) for key in ("api_base", "base_url"))
                and not any(call_config.get(key) for key in ("api_base", "base_url"))
            )
            or any(
                call_config.get(key) != self.config.get(key)
                for key in ("custom_llm_provider", "client")
            )
        ):
            return ()
        return validate_media_inputs(self.media_inputs)

    def _input_audio_formats(self, call_config) -> frozenset[str] | None:
        """The audio formats this request's route accepts inline, or None for no limit.

        Routes that send audio as OpenAI ``input_audio`` (OpenAI, Azure and
        hosted OpenAI-compatible chat endpoints) take only WAV and MP3. Other
        routes (Gemini, Vertex AI, ...) get their audio blocks unchanged; the
        adapter decides. URL audio is never sent on any route.
        """
        try:
            _, provider, _, _ = litellm.get_llm_provider(
                model=self._effective_model(call_config),
                custom_llm_provider=call_config.get("custom_llm_provider"),
                api_base=call_config.get("api_base") or call_config.get("base_url"),
            )
        except Exception:
            return None  # LiteLLM cannot route it: not an OpenAI input_audio route either
        if provider in {"openai", "azure", "text-completion-openai"} or provider in getattr(
            litellm, "openai_compatible_providers", []
        ):
            return INPUT_AUDIO_FORMATS
        return None

    def _prepare_media_messages(self, messages, call_config):
        enabled = self._request_media_inputs(call_config)
        audio_formats = self._input_audio_formats(call_config) if "audio" in enabled else None
        self._record_unsendable_media(messages, enabled, audio_formats)
        # Media the interface cannot send is rejected after projection, by
        # _validate_implemented_media: only the projected request also shows the
        # native content of replayed assistant turns.
        # The connection's committed exclusions, or for a media recovery
        # attempt the exclusions it tries: the search's frozen baseline plus its
        # trial set (see _media_attempt), never what another call commits meanwhile.
        trial = _media_trial.get()
        excluded = self._rejected_media(call_config) if trial is None else trial
        holder = _media_request_baseline.get()
        if trial is None and holder is not None:
            holder[:] = [frozenset(excluded)]  # what the call's original request sends
        # The retry layer reads which kinds this request really sends.
        sent = media_occurrences(messages, enabled, audio_formats)
        sent_media_kinds.set(frozenset(kind for kind, key in sent if key not in excluded))
        return filter_media_messages(messages, enabled, excluded, audio_formats)

    def _record_unsendable_media(
        self, messages, enabled, audio_formats=INPUT_AUDIO_FORMATS
    ) -> None:
        """Count ``media_unsendable`` once per attachment the filter replaces before sending.

        The filter runs on every request and history repeats, so each
        occurrence (``unsendable_occurrences`` key) is counted once per client.
        """
        if not enabled or _llm_metrics_callback.get() is None:
            return  # nothing would be counted: do not mark the occurrence as reported
        reported = self._unsendable_reported
        for reason, key in unsendable_occurrences(messages, enabled, audio_formats):
            if key not in reported:
                if len(reported) >= 10_000:
                    reported.clear()  # bounded; a recount after this many is harmless
                reported.add(key)
                _record_llm_metric("media_unsendable", reason)

    def _rejected_media(self, call_config: dict[str, Any]) -> set[Any]:
        """Rejected attachment occurrences of this request's connection only."""
        client = call_config.get("client")
        connection = (
            self._effective_model(call_config),
            *(call_config.get(key) for key in ("api_base", "base_url", "custom_llm_provider")),
            None if client is None else id(client),
        )
        exclusions = self._media_exclusions
        if exclusions[0] != connection:
            # Another model or endpoint may read what this one could not.
            exclusions = (connection, set())
            self._media_exclusions = exclusions
        return exclusions[1]

    def _media_recovery(self, messages, kwargs: dict[str, Any], exc: Exception):
        """Plan the recovery of a request that failed because of an attachment, or None.

        Returns a ``_media_search`` generator (driven by ``call``/``acall``),
        or None when there is nothing to recover: media recovery is disabled
        (``max_retries=0``), the request sends no attachment that is not
        already excluded, or ``exc`` is neither a media rejection
        (``rejected_media_kinds``) nor eligible for the general fallback
        (``_media_fallback_eligible``).
        """
        budget = self._media_recovery_attempts()
        if budget <= 0:
            return None
        try:
            call_config = self._prepare_call_config(kwargs)
        except Exception:
            return None  # The request itself is invalid; re-raise the original error.
        rejected = self._rejected_media(call_config)
        # The exclusions the failed request was built with: a concurrent call
        # may have committed more since then.
        holder = _media_request_baseline.get()
        baseline = holder[0] if holder else frozenset(rejected)
        enabled = self._request_media_inputs(call_config)
        audio_formats = self._input_audio_formats(call_config) if "audio" in enabled else None
        sent = media_occurrences(messages, enabled, audio_formats)
        newest_first = [(kind, key) for kind, key in reversed(sent) if key not in baseline]
        kinds = rejected_media_kinds(exc)
        if kinds:
            candidates = [(kind, key) for kind, key in newest_first if kind in kinds]
            mode = "rejected"
        elif newest_first and _media_fallback_eligible(exc):
            candidates = newest_first
            mode = "fallback"
        else:
            return None
        if not candidates:
            return None
        return self._media_search(
            candidates, exc, mode, rejected, budget, newest_first, baseline=baseline
        )

    def _media_search(
        self,
        candidates,
        original: Exception,
        mode: str,
        rejected: set,
        budget: int,
        available=(),
        *,
        baseline: frozenset = frozenset(),
    ):
        """Find the fewest attachments to exclude for the request to succeed.

        A generator: it yields ``(excluded_keys, delay)`` for each request to
        try (sent by ``_media_attempt`` after ``delay`` seconds, without
        endpoint retries) and is sent back ``(response, error)``; a reply with
        ``finish_reason="error"`` counts as a failure. It returns the response of
        the final request, or raises (the original error when the search
        fails), so a failed search changes nothing.

        ``candidates`` are the suspected attachment occurrences, newest first.
        Excluding a set S is assumed to succeed exactly when S holds every bad
        attachment. Each round first tries the newest candidate alone (it is
        usually the one just added), then halves the remaining candidates
        (bisect) to find the newest one that must go; the older ones are
        cleared. The next round tries the attachments found so far; if that
        still fails it searches the remaining newer candidates the same way.
        One bad attachment among N costs about log2(N) + 2 requests.

        ``available`` holds every attachment the request sends (newest
        first). If a search request fails with a rejection of a kind not yet
        searched (a bad image and a bad PDF), the attachments of that kind
        join the pool and the round starts again, within the same budget.

        ``mode="fallback"`` (no narrow rule matched) first sends one probe
        with every candidate excluded; its reply is stored and returned only if
        the search ends on that same set. If that probe fails too, the media is
        not the problem: the original error is raised and nothing changes (a
        persistent ordinary 400 costs one extra request). No exclusion set is
        sent twice: each outcome is stored and reused.

        Only a 4xx that names a media kind (or a local adapter error) is
        definitive. Otherwise (a fallback, a media-worded 5xx) the first
        failure may have been a one-off, so a found set is confirmed before
        it is kept: the original request is re-sent unchanged once. If that
        succeeds, its reply is returned and nothing is excluded; if it fails
        again as a media error, the exclusions are kept and the stored reply
        of the found set is returned. The search leaves one request of the
        budget for this confirmation.

        At most ``budget`` requests are made after the original one, counted
        as endpoint requests (``media_recovery_probes``): a recovery request
        gets no endpoint or SDK retries, and a retryable error (a plain 5xx, a
        429) re-sends the same request from this budget, after the
        ``RetryConfig`` backoff delay (``on_retry`` is called first). If the
        budget runs out after a request succeeded, the reply of the
        successful request that replaced the fewest attachments is returned
        and nothing is excluded. Only the
        exclusions of a final request that succeeded are kept (added to
        ``rejected``, the connection's set) and counted as
        ``media_rejected_retry``; the reply of that final request is returned.

        ``baseline`` is the connection's committed exclusions when the search
        started. Every request of the search sends ``baseline`` plus its trial
        set, even if a concurrent call commits more exclusions meanwhile, so
        all stored outcomes describe the same baseline. At the end only the
        attachments this search found are added to the live ``rejected`` set.

        A media-worded error of a search request counts as a rejection only
        if that request still sent media of the refused kind (the rule of
        the endpoint retry layer, ``retry.py``): a 500 "Could not process
        image" on a request whose images are all replaced by notes is the
        server's problem and is retried like any retryable error.
        """
        keys = [key for _, key in candidates]
        available = available or candidates
        kinds = {key: kind for kind, key in available}
        searched_kinds = {kind for kind, _ in candidates}
        widened: list[Any] = []  # set by attempt() when the pool grew
        config = self.retry_config or RetryConfig()

        def _retryable(err: BaseException, excluded: frozenset) -> bool:
            return not still_media(err, excluded) and _is_retryable_error(err, config)[0]

        def _failed(response) -> bool:
            # A reply with status "failed" (finish_reason "error") is no success.
            return getattr(response, "finish_reason", None) == "error"

        used = 0
        # The outcome of every request sent, by its exclusion set.
        replies: dict[frozenset, Any] = {}
        failures: dict[frozenset, BaseException] = {frozenset(): original}

        def still_media(err: BaseException, excluded: frozenset, *, trial: bool = True) -> bool:
            # ``excluded``: the trial set of the request that failed with ``err``;
            # ``trial=False``: the confirmation (the unchanged original request).
            refused = rejected_media_kinds(err)
            status = _http_status(err)
            # Like retry.py: a 5xx counts only if this request sent that kind.
            sent = {kind for key, kind in kinds.items() if key not in excluded}
            if mode == "rejected":
                if refused and status is not None and status >= 500:
                    return bool(refused & sent)
                return bool(refused)
            if _media_fallback_eligible(err) and status == _http_status(original):
                return True
            # A search trial may fail on a named rejection of media it still sends.
            return trial and bool(refused & sent)

        def confirmed(err: BaseException) -> bool:
            # The confirmation reproduced the failure the found attachments explain.
            if not still_media(err, frozenset(), trial=False):
                return False
            return mode != "rejected" or bool(
                rejected_media_kinds(err) & {kinds[key] for key in found}
            )

        status = _http_status(original)
        # Only a 4xx naming a media kind (or a local adapter error) is
        # definitive; anything else may be a one-off and is confirmed by
        # re-sending the original once before exclusions are kept.
        confirm = mode == "fallback" or (status is not None and status >= 500)
        limit = budget - 1 if confirm else budget  # keep one request for the confirmation

        def send(excluded: frozenset, what: str):
            # One request and its retries, each from the budget: (response, error).
            # A retryable error (a plain 5xx, a 429) waits like an endpoint retry.
            nonlocal used
            if used >= limit:
                raise _MediaBudgetSpent
            used += 1
            _record_llm_metric("media_recovery_probe", what)
            response, error = yield baseline | excluded, 0.0
            retry = 0
            while error is not None and _retryable(error, excluded) and used < limit:
                delay = _calculate_delay(retry, config, _is_retryable_error(error, config)[1])
                if config.on_retry:
                    config.on_retry(retry + 1, error, delay)
                retry += 1
                used += 1  # an endpoint retry of the same request, from the budget
                _record_llm_metric("media_recovery_probe", what)
                response, error = yield baseline | excluded, delay
            return response, error

        if mode == "fallback":
            # The error names no attachment: probe once with every candidate
            # excluded (no endpoint retries). If that fails too, the media is
            # not the problem: raise the original, one extra request in all.
            if limit < 1:
                raise original
            logger.warning(
                "Request failed (%s); probing once with every attachment replaced by a note: %s",
                type(original).__name__,
                _error_preview(original),
            )
            response, error = yield from send(frozenset(keys), "fallback")
            if error is None and not _failed(response):
                replies[frozenset(keys)] = response  # a valid reply to exactly this request
            else:
                logger.warning(
                    "The probe without attachments failed too; giving up: %s",
                    _error_preview(error) if error is not None else "failed reply",
                )
                raise original
            logger.warning(
                "The probe without attachments succeeded; searching for the bad attachment(s)"
            )

        def attempt(excluded):
            # A helper generator for one request of the search: (ok, error).
            excluded = frozenset(excluded)
            # Never send the same request twice: reuse its stored outcome.
            if excluded in replies:
                return True, None
            if excluded in failures:
                return False, failures[excluded]
            response, error = yield from send(excluded, mode)
            if (
                error is not None
                and not confirm
                and (err_status := _http_status(error)) is not None
                and err_status >= 500
                and still_media(error, excluded)
            ):
                # The original was a definitive 4xx, but this media-worded 5xx
                # may be a one-off, and no confirmation follows: re-send it once
                # before it counts (out of budget: nothing is excluded).
                response, error = yield from send(excluded, mode)
            if error is None and _failed(response):
                logger.warning("A media recovery request returned a failed reply; giving up")
                raise original
            if error is None:
                replies[excluded] = response
                return True, None
            if not still_media(error, excluded):
                raise error
            failures[excluded] = error
            if mode == "rejected" and (new := rejected_media_kinds(error) - searched_kinds):
                # The request now fails on another kind (a bad image and a bad
                # PDF): add those attachments to the pool, within the budget.
                searched_kinds.update(new)
                pool.extend(key for kind, key in available if kind in new and key not in pool)
                widened.append(new)
            return False, error

        found: list[Any] = []
        pool = list(keys)
        top_ok = mode == "fallback"  # excluding every candidate is known to succeed
        spent = False
        try:
            while True:
                widened.clear()
                if found:
                    ok, _ = yield from attempt(found)
                    if ok:
                        break
                    if widened:
                        top_ok = False
                        continue
                if not pool:
                    raise original
                low, high = 0, len(pool)  # excluding pool[:low] fails
                ok, _ = yield from attempt([*found, pool[0]])
                if widened:
                    top_ok = False
                    continue  # another kind is refused too: search the larger pool
                if ok:
                    high = 1
                elif high > 1 and not top_ok:
                    ok, _ = yield from attempt([*found, *pool])
                    if widened:
                        continue
                    if not ok:
                        raise original  # even without all of them it fails: not these attachments
                if high > 1:
                    low = 1
                while high - low > 1:
                    mid = (low + high) // 2
                    ok, _ = yield from attempt([*found, *pool[:mid]])
                    if widened:
                        break
                    if ok:
                        high = mid
                    else:
                        low = mid
                if widened:
                    top_ok = False
                    continue
                found.append(pool[high - 1])
                pool = pool[: high - 1]  # older candidates are fine
                top_ok = True
        except _MediaBudgetSpent:
            spent = True
        if spent:
            logger.warning(
                "Media recovery stopped after %d requests without finding the attachment(s)",
                used,
            )
            if not replies:
                raise original
            # A request of the search succeeded: return its reply (the one that
            # replaced the fewest attachments), but keep no exclusion.
            return replies[min(replies, key=len)]
        final = frozenset(found)
        if confirm:
            # The first failure may have been a one-off: re-send the original
            # unchanged once (no endpoint retries) before keeping anything.
            used += 1
            _record_llm_metric("media_recovery_probe", "confirm")
            response, error = yield baseline, 0.0
            if error is None and not _failed(response):
                logger.warning(
                    "Request failed once (%s) and succeeded when re-sent; nothing excluded",
                    type(original).__name__,
                )
                return response
            if error is None or not confirmed(error):
                # Not the same failure again: the found set's reply is valid,
                # but nothing proves the attachments are bad, so keep none.
                logger.warning(
                    "Confirmation request failed differently (%s); nothing excluded",
                    "failed reply" if error is None else type(error).__name__,
                )
                return replies[final]
        for key in found:
            rejected.add(key)
            _record_llm_metric("media_rejected_retry", kinds[key])
        logger.warning(
            "Provider %s; kept %d attachment(s) replaced by a note (%s) after %d request(s): %s",
            "rejected an attachment" if mode == "rejected" else "request failed with attachments",
            len(found),
            ", ".join(kinds[key] for key in found),
            used,
            _error_preview(original),
        )
        return replies[final]

    def _media_recovery_attempts(self) -> int:
        """The most requests media recovery may add after a failed request.

        Scales with the endpoint retry budget, capped by
        ``_MEDIA_RECOVERY_LIMIT``: ``max_retries=0`` (e.g. a connect probe,
        which must see the provider's own answer) disables it.
        """
        retries = max(0, self.retry_config.max_retries) if self.retry_config else 0
        return min(_MEDIA_RECOVERY_LIMIT, 4 * retries)

    def _endpoint_retry_config(self) -> RetryConfig | None:
        """The endpoint retry config of this request: no retries for a media recovery request."""
        if self.retry_config is not None and _media_probe.get():
            return self.retry_config.model_copy(
                update={"max_retries": 0, "rate_limit_extra_retries": 0}
            )
        return self.retry_config

    @staticmethod
    @contextlib.contextmanager
    def _media_attempt(excluded: frozenset):
        """Send one recovery request with ``excluded`` replaced by notes, without endpoint retries.

        The trial exclusions live in a ContextVar for this request only; the
        connection's ``rejected`` set changes only when ``_media_search``
        commits a successful recovery. No endpoint retries: each recovery
        request is one endpoint request, which the recovery budget counts.
        """
        trial = _media_trial.set(frozenset(excluded))
        token = _media_probe.set(True)
        try:
            yield
        finally:
            _media_probe.reset(token)
            _media_trial.reset(trial)

    def _validate_implemented_media(self, messages, call_config):
        from nooa.media_policy import reject_unsupported_media
        from nooa.request_interface import resolved_input_interface

        interface = resolved_input_interface(
            self._effective_model(call_config),
            call_config,
            client_type="responses" if isinstance(self, ResponsesClient) else "completion",
        )
        reject_unsupported_media(messages, interface)

    def get_context_limits(
        self, overrides: dict[str, Any] | None = None, *, fallback_reserve: int = 0
    ) -> ContextLimits:
        """Resolve context limits using the same settings as the next request.

        Includes selected reasoning levels, per-call caps and extra_body. Does
        not infer a reply cap from model metadata. ``fallback_reserve`` is only
        a planning allowance when no cap is configured. For a per-call route
        switch, never reuse the original endpoint's window; pass an explicit
        context_window or use a separately configured client for that model.
        """
        params = self._prepare_call_config(overrides or {})
        body = {**params, **(params.get("extra_body") or {})}
        caps = [body[k] for k in REPLY_CAP_KEYS if body.get(k) is not None]
        if len(caps) > 1:
            raise ValueError("Use only one reply token limit field")
        cap = caps[0] if caps else None
        if cap is not None and (type(cap) is not int or cap <= 0):
            raise ValueError("Reply token limit must be a positive integer")
        from nooa.unifiedllm.route_identity import same_context_route

        client_type = "responses" if isinstance(self, ResponsesClient) else "completion"
        same_route = same_context_route(
            self.model,
            self.config,
            client_type,
            self._effective_model(params),
            params,
            client_type,
        )
        window = (overrides or {}).get("context_window")
        if window is None and same_route:
            window = self.context_window
        if not isinstance(window, int) or window <= 0:
            window = None
        return ContextLimits(window, cap if cap is not None else fallback_reserve, cap is None)

    def _with_reduced_reply_limit(self, overrides: dict[str, Any], limit: int) -> dict[str, Any]:
        """Recovery keeps resolved effort settings, but lowers its reply cap."""
        params = self._prepare_call_config(overrides)
        extra = params.get("extra_body") or {}
        key = next((k for k in REPLY_CAP_KEYS if k in extra or k in params), "max_tokens")
        for alias in REPLY_CAP_KEYS:
            params.pop(alias, None)
        if extra:
            params["extra_body"] = {k: v for k, v in extra.items() if k not in REPLY_CAP_KEYS}
        params[key] = limit
        # Do not re-apply a selected level's original cap on the retry.
        params["reasoning_level"] = None
        return params

    def _effective_model(self, call_config: dict[str, Any]) -> str:
        """Return the model this individual request will actually dispatch."""
        model = call_config.get("model", self.model)
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a non-empty string")
        return model

    def _validate_cache_breakpoint_model(self, effective_model: str) -> None:
        """Reject applying a model-declared cache mapping to a call override."""
        if self.cache_breakpoint not in {None, "auto"} and effective_model != self.model:
            raise ValueError(
                "cache_breakpoint is declared for the client model and cannot be used "
                "with a per-call model override"
            )

    @staticmethod
    def _validate_request_config(name: str, call_config: dict[str, Any]) -> None:
        """Keep provider payloads and routing on their validated top-level paths."""
        reject_legacy_cache_config(call_config)
        if "structured_output_mode" in call_config or (
            isinstance(call_config.get("extra_body"), Mapping)
            and "structured_output_mode" in call_config["extra_body"]
        ):
            raise ValueError("structured_output_mode is a framework-only profile setting")
        if "media_inputs" in call_config or (
            isinstance(call_config.get("extra_body"), Mapping)
            and "media_inputs" in call_config["extra_body"]
        ):
            raise ValueError("media_inputs is a client setting, not a provider request parameter")
        if name in call_config:
            raise ValueError(
                f"{name!r} is managed by UnifiedLLM; pass conversation data through "
                "the messages argument"
            )
        extra_body = call_config.get("extra_body")
        if extra_body is not None and not isinstance(extra_body, Mapping):
            raise ValueError("extra_body must be a mapping")
        if "cache_breakpoint" in call_config or (
            isinstance(extra_body, Mapping) and "cache_breakpoint" in extra_body
        ):
            raise ValueError(
                "cache_breakpoint is a client setting; pass it to the client constructor, "
                "not call/acall or extra_body"
            )
        if "token_calibration" in call_config or (
            isinstance(extra_body, Mapping) and "token_calibration" in extra_body
        ):
            raise ValueError(
                "token_calibration is a client setting; pass it to the client constructor "
                "or the model's llm_config.yaml entry, not call/acall or extra_body"
            )
        if isinstance(extra_body, Mapping) and (reserved := {name, "model"} & set(extra_body)):
            fields = ", ".join(repr(field) for field in sorted(reserved))
            raise ValueError(
                f"extra_body may not override reserved field(s) {fields}; pass model at "
                "the top level and conversation data through the messages argument"
            )

    def close(self) -> None:
        """Release this client's sync HTTP resources (its own httpx clients)."""
        if self._http is not None:
            self._http.close()

    async def aclose(self) -> None:
        """Release this client's sync + async HTTP resources."""
        if self._http is not None:
            await self._http.aclose()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        await self.aclose()

    def _resolve_cache_mapping(
        self, model: str | None = None, *, responses: bool
    ) -> Literal["auto", "openai", "anthropic"] | None:
        """The single source of truth for which cache_control mapping applies.

        Both the marking decision here and the rendering decision in
        call()/acall() (whether content is pre-wrapped so marking doesn't
        change a message's wire shape) must agree, or the exact class of bug
        this stability fix exists to prevent reappears -- silently desynced
        between two copies of the same logic.
        """
        mapping = self.cache_breakpoint
        if mapping == "auto" and not responses:
            mapping = "anthropic" if _is_anthropic_model(model or self.model) else None
        return mapping

    def _prepare_cache_boundary(self, messages, *, responses, model=None, instructions=None):
        mapping = self._resolve_cache_mapping(model, responses=responses)
        return apply_cache_policy(messages, mapping, responses=responses, instructions=instructions)

    def count_tokens(self, text: str) -> int:
        """Count tokens using model-appropriate tokenizer.

        Uses litellm's token_counter with a calibration correction derived
        from API-reported usage.  Before the first LLM call completes the
        raw litellm estimate is returned unchanged (ratio = 1.0). With
        ``token_calibration=False`` the raw estimate is always returned.

        Args:
            text: The text to count tokens for.

        Returns:
            Estimated number of tokens in the text, calibrated unless
            ``token_calibration=False``.
        """
        raw = litellm.token_counter(model=self.model, text=text)
        if not self.token_calibration:
            return raw
        return _token_calibration.calibrate(self.model, raw)

    def get_model_info(self) -> "Any":
        """Get model metadata from litellm registry.

        Returns:
            Dict with model info (max_input_tokens, max_output_tokens, etc.)
            or None if model is not in litellm's registry.
        """
        # Context limits are resolved on every turn, so an unknown model (for
        # example an alias served behind an OpenAI-compatible gateway) would
        # print LiteLLM's banner each time. Not finding the model is an
        # expected answer here.
        try:
            with _quiet_litellm_lookup():
                return litellm.get_model_info(self.model)
        except Exception:
            return None

    @property
    def context_window(self) -> int | None:
        """Get context window size (max input tokens).

        Resolution order:
        1. Explicit ``context_window`` passed to the client constructor
        2. Registry config (if created via get_llm_client())
        3. Unambiguous registry lookup by compatible route (direct clients only)
        4. litellm model info (for known models)
        5. None (unknown model)

        Returns:
            Maximum input tokens for this model, or None if unknown.
        """
        # Keep local context-budget metadata out of provider API requests.
        if self._context_window is not None:
            return self._context_window

        from nooa.unifiedllm.route_identity import same_context_route

        client_type = "responses" if isinstance(self, ResponsesClient) else "completion"
        # Clients built by the registry carry their entry's settings. Use only
        # that entry; if it declares no context_window, do not borrow one from
        # another alias that happens to use the same model.
        if self._registry_config is not None:
            route = getattr(self, "_registry_context_route", None)
            if route is None or same_context_route(
                self.model, self.config, client_type, route[0], route[1], route[2]
            ):
                cw = self._registry_config.get("context_window")
                if cw is not None:
                    return cw
            info = self.get_model_info()
            return info.get("max_input_tokens") if info else None

        # Try registry lookup by model string. The property is reachable
        # from any UnifiedLLM instance — including ones constructed
        # directly via CompletionClient(...) — so trigger the lazy
        # auto-load to match what users got from the pre-refactor
        # import-time side effect.
        from nooa.unifiedllm.registry import (
            MODELS,
            _lookup_api_key_env,
            _registry_lock,
            ensure_loaded,
        )

        ensure_loaded()

        model_str = self.model

        # Snapshot under the lock so a concurrent reload_registry()
        # can't make us observe a half-cleared MODELS dict mid-lookup.
        with _registry_lock:
            models_snapshot = dict(MODELS)

        # A directly built client has no entry of its own. Use a registry
        # context_window only if every alias with the same route declares the
        # same positive value. If they disagree, or one of them declares none,
        # the result would depend on YAML order, so fall back instead.
        #
        # A direct client never has ``api_key_env``, so credentials are compared
        # here rather than in same_context_route: a client without an api_key
        # matches regardless of credentials; a client with one matches only an
        # entry whose resolved key (api_key, else the value of api_key_env) is
        # equal. Keys are compared in memory only and never logged.
        client_key = self.config.get("api_key")
        own_route = {
            name: value
            for name, value in self.config.items()
            if name not in ("api_key", "api_key_env")
        }
        windows = set()
        undeclared = False
        for key, cfg in models_snapshot.items():
            entry_client_type = cfg.get("client_type", "completion")
            if client_key is not None:
                # Resolve the entry key as the registry does (validated name,
                # NVIDIA synonyms, empty means unset), but without its warnings:
                # this loop visits every entry. A malformed api_key_env gives None.
                entry_key = cfg.get("api_key")
                if entry_key is None:
                    entry_key, _ = _lookup_api_key_env(cfg)
                if entry_key != client_key:
                    continue
            # Completion and Responses clients are never sent the registry-only
            # ``endpoint`` key (the decision-route spelling), so leave it out of
            # the comparison, as client_from_config does. Decision entries keep it.
            skipped = ("api_key", "api_key_env") + (
                () if entry_client_type == "decision" else ("endpoint",)
            )
            route = {name: value for name, value in cfg.items() if name not in skipped}
            if same_context_route(
                model_str,
                own_route,
                client_type,
                cfg.get("model_name", key),
                route,
                entry_client_type,
            ):
                cw = cfg.get("context_window")
                if type(cw) is int and cw > 0:
                    windows.add(cw)
                else:
                    undeclared = True
        if len(windows) == 1 and not undeclared:
            return windows.pop()

        # Fallback to litellm
        info = self.get_model_info()
        return info.get("max_input_tokens") if info else None

    def call(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Single method that:
        1. Transforms messages to API-specific format (if needed)
        2. Calls the LLM API
        3. Extracts tool calls (if any) and returns early
        4. If no tool calls, parses structured output (if requested)
        5. Returns everything in standardized LLMResponse

        Pass prior LLMResponse objects directly in messages to retain compatible state.
        An attachment the provider explicitly rejects is retried as a note, and
        a request that fails for an unnamed reason while carrying media gets one
        probe without it (``_media_recovery``, ``_media_search``); each request
        is one ``_call_once``.

        Raises:
        - ValidationError: if output_model validation fails
        - json.JSONDecodeError: if JSON parsing fails
        - Other exceptions for API errors
        """
        token = sent_media_kinds.set(frozenset())  # this call's own; see retry.py
        # A public call starts outside any recovery: a call made from inside a
        # recovery request (a metric callback, say) keeps its own exclusions and
        # endpoint retries.
        tokens = (
            _media_trial.set(None),
            _media_probe.set(False),
            _media_request_baseline.set([]),
        )
        try:
            try:
                return self._call_once(messages, tools, output_model, **kwargs)
            except Exception as exc:
                search = self._media_recovery(messages, kwargs, exc)
                if search is None:
                    raise
            outcome = None
            while True:
                try:
                    excluded, delay = search.send(outcome)
                except StopIteration as done:
                    return done.value
                if delay:
                    time.sleep(delay)
                try:
                    with self._media_attempt(excluded):
                        outcome = (self._call_once(messages, tools, output_model, **kwargs), None)
                except Exception as error:
                    outcome = (None, error)
        finally:
            _media_request_baseline.reset(tokens[2])
            _media_probe.reset(tokens[1])
            _media_trial.reset(tokens[0])
            sent_media_kinds.reset(token)

    async def acall(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """Async version of call"""
        token = sent_media_kinds.set(frozenset())  # this call's own; see retry.py
        tokens = (
            _media_trial.set(None),
            _media_probe.set(False),
            _media_request_baseline.set([]),
        )
        try:
            try:
                return await self._acall_once(messages, tools, output_model, **kwargs)
            except Exception as exc:
                search = self._media_recovery(messages, kwargs, exc)
                if search is None:
                    raise
            outcome = None
            while True:
                try:
                    excluded, delay = search.send(outcome)
                except StopIteration as done:
                    return done.value
                if delay:
                    await asyncio.sleep(delay)
                try:
                    with self._media_attempt(excluded):
                        outcome = (
                            await self._acall_once(messages, tools, output_model, **kwargs),
                            None,
                        )
                except Exception as error:
                    outcome = (None, error)
        finally:
            _media_request_baseline.reset(tokens[2])
            _media_probe.reset(tokens[1])
            _media_trial.reset(tokens[0])
            sent_media_kinds.reset(token)

    @abstractmethod
    def _call_once(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """One request; ``call`` adds media recovery around it. Subclasses implement it."""

    @abstractmethod
    async def _acall_once(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """Async ``_call_once``; ``acall`` adds media recovery around it. Subclasses implement it."""


def _collect_sync(raw: Any) -> "litellm.ModelResponse":
    """Consume a sync streaming or non-streaming litellm response, returning ModelResponse."""
    if isinstance(raw, litellm.CustomStreamWrapper):
        chunks = list(raw)
        result = litellm.stream_chunk_builder(chunks)
        if result is None:
            raise ValueError("stream_chunk_builder returned None for empty stream")
        if not isinstance(result, litellm.ModelResponse):
            raise TypeError(f"Expected ModelResponse, got {type(result)}")
        return result
    if not isinstance(raw, litellm.ModelResponse):
        raise TypeError(f"Expected ModelResponse, got {type(raw)}")
    return raw


def _with_sdk_retries(client: Any, max_retries: int) -> Any:
    """Return a per-call copy of an OpenAI SDK client with its own retry setting.

    LiteLLM writes ``max_retries`` onto the SDK client it is given, so a shared
    client would let concurrent calls change each other's retry budget. The
    copy keeps the same HTTP pool. Other client types are returned unchanged.
    """
    with_options = getattr(client, "with_options", None)
    return with_options(max_retries=max_retries) if callable(with_options) else client


async def _collect_async(raw: Any) -> "litellm.ModelResponse":
    """Consume an async streaming or non-streaming litellm response, returning ModelResponse."""
    if isinstance(raw, litellm.CustomStreamWrapper):
        chunks = [chunk async for chunk in raw]  # type: ignore[attr-defined]
        result = litellm.stream_chunk_builder(chunks)
        if result is None:
            raise ValueError("stream_chunk_builder returned None for empty stream")
        if not isinstance(result, litellm.ModelResponse):
            raise TypeError(f"Expected ModelResponse, got {type(result)}")
        return result
    if not isinstance(raw, litellm.ModelResponse):
        raise TypeError(f"Expected ModelResponse, got {type(raw)}")
    return raw


async def _run_async_provider_call[T](
    call: Callable[[], Coroutine[Any, Any, T]],
    *,
    request_timeout: float | None,
) -> T:
    """Run one provider attempt, holding admission through its actual exit.

    Acquisition happens before the provider task is created, so cancelling a
    queued caller cannot dispatch abandoned work.  Once dispatched, the
    provider task owns the permit and releases it in ``finally``.  Shielding
    keeps that accounting correct when the caller is cancelled while remote
    work or a stream is still active.

    ``request_timeout`` bounds the whole attempt, stream included. On expiry it
    cancels the task and raises TimeoutError. None disables it.
    """
    admission_controller = _current_admission_controller()
    if admission_controller is None:
        return await _await_provider_task(asyncio.create_task(call()), request_timeout)

    permit = await admission_controller.acquire(_record_admission_observation)
    if permit is None:
        return await _await_provider_task(asyncio.create_task(call()), request_timeout)

    try:
        task = asyncio.create_task(_run_admitted_attempt(call, permit))
    except BaseException:
        permit.release()
        raise

    return await _await_provider_task(task, request_timeout)


async def _await_provider_task[T](task: asyncio.Task[T], request_timeout: float | None) -> T:
    """Await a shielded provider task, bounded by ``request_timeout`` if set.

    The deadline is armed on the task, not on this await, so it still fires
    after the caller cancels. A caller cancel raises CancelledError, even when
    it lands with the deadline.
    """
    task.add_done_callback(_consume_async_provider_result)
    if request_timeout is None:
        return await asyncio.shield(task)

    timed_out = False

    def _on_deadline() -> None:
        nonlocal timed_out
        if not task.done():
            timed_out = True
            task.cancel()

    handle = asyncio.get_running_loop().call_later(request_timeout, _on_deadline)
    task.add_done_callback(lambda _done: handle.cancel())
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if timed_out and (current is None or not current.cancelling()):
            raise TimeoutError from None
        raise


def _consume_async_provider_result(task: asyncio.Task[Any]) -> None:
    try:
        task.result()
    except BaseException:
        pass


def _map_completion_finish_reason(
    raw_response: Any,
) -> Literal["stop", "tool_calls", "length", "error"]:
    """Map a Chat-Completions provider finish_reason onto LLMResponse.finish_reason.

    litellm/OpenAI report the provider's stop condition on
    ``raw_response.choices[0].finish_reason``. We surface ``"length"`` (output
    tokens exhausted) and ``"error"`` (e.g. ``content_filter``, ``refusal``) so
    downstream logic (e.g. CodeAct's max-tokens abort) can react.
    """
    raw = _raw_completion_finish_reason(raw_response)
    if raw == "length":
        return "length"
    if raw == "tool_calls":
        return "tool_calls"
    if raw == "error" or raw in REFUSAL_FINISH_REASONS:
        return "error"
    return "stop"


def _raw_completion_finish_reason(raw_response: Any) -> str | None:
    """The provider's own Chat-Completions finish_reason, or None if absent.

    OpenAI reports a refusal as ``finish_reason="stop"`` with the refusal text in
    ``message.refusal`` (LiteLLM keeps it in ``provider_specific_fields``); that
    is reported as ``"refusal"``.
    """
    from .chat_parts import chat_message_refusal

    try:
        choice = raw_response.choices[0]
    except (AttributeError, IndexError, TypeError):
        return None
    if chat_message_refusal(getattr(choice, "message", None)):
        return "refusal"
    raw = getattr(choice, "finish_reason", None)
    return raw if isinstance(raw, str) else None


def _raw_responses_finish_reason(raw_response: Any) -> str | None:
    """The provider's own Responses-API stop reason, or None for a normal completion.

    An incomplete response reports why in ``incomplete_details.reason``
    (e.g. ``max_output_tokens``, ``content_filter``); otherwise a status other
    than ``completed`` (e.g. ``failed``) is the most specific reason available.
    A ``completed`` response whose message holds a ``refusal`` content block is
    reported as ``"refusal"``.
    """
    status = getattr(raw_response, "status", None)
    if _responses_output_has_refusal(raw_response):
        return "refusal"
    if status == "incomplete":
        details = getattr(raw_response, "incomplete_details", None)
        reason = getattr(details, "reason", None)
        if reason is None and isinstance(details, dict):
            reason = details.get("reason")
        if isinstance(reason, str):
            return reason
    if isinstance(status, str) and status != "completed":
        return status
    return None


def _map_responses_finish_reason(
    raw_response: Any,
) -> Literal["stop", "tool_calls", "length", "error"]:
    """Map a Responses-API response onto LLMResponse.finish_reason.

    The Responses API reports truncation via ``status == "incomplete"`` with
    ``incomplete_details.reason == "max_output_tokens"`` (rather than a
    per-choice finish_reason). A ``status == "failed"`` response, or a message
    holding a ``refusal`` content block, is surfaced as ``"error"``.
    """
    status = getattr(raw_response, "status", None)

    if _responses_output_has_refusal(raw_response):
        return "error"
    if status == "incomplete":
        details = getattr(raw_response, "incomplete_details", None)
        reason = getattr(details, "reason", None)
        if reason is None and isinstance(details, dict):
            reason = details.get("reason")
        if reason == "max_output_tokens":
            return "length"
        return "error"
    if status == "failed":
        return "error"
    return "stop"


def _responses_output_has_refusal(raw_response: Any) -> bool:
    """True when a Responses-API output message contains a ``refusal`` content block."""
    output = getattr(raw_response, "output", None)
    if not isinstance(output, (list, tuple)):
        return False
    for item in output:
        if replay_state.response_item_type(item) != "message":
            continue
        content = item.get("content") if isinstance(item, dict) else getattr(item, "content", None)
        if isinstance(content, (list, tuple)) and any(
            replay_state.response_item_type(block) == "refusal" for block in content
        ):
            return True
    return False


def _finish_reason_for_tool_calls(
    provider_finish_reason: Literal["stop", "tool_calls", "length", "error"],
) -> Literal["tool_calls", "length", "error"]:
    """Keep provider failure/truncation authoritative over parsed tool calls."""
    if provider_finish_reason in ("length", "error"):
        return provider_finish_reason
    return "tool_calls"


def _extract_usage(raw_response: Any) -> LLMUsage | None:
    """Normalize provider usage plus LiteLLM's per-response cost metadata."""
    usage = LLMUsage.from_provider(getattr(raw_response, "usage", None))
    if usage is None:
        return None

    hidden = getattr(raw_response, "_hidden_params", None)
    response_cost = hidden.get("response_cost") if isinstance(hidden, Mapping) else None
    if response_cost is None:
        return usage
    if (
        isinstance(response_cost, bool)
        or not isinstance(response_cost, (int, float))
        or not math.isfinite(response_cost)
        or response_cost < 0
    ):
        logger.warning("Ignoring malformed LiteLLM response_cost metadata: %r", response_cost)
        return usage
    return usage.model_copy(update={"cost_usd": float(response_cost)})


def _extract_reasoning_and_usage(raw_response: Any) -> tuple[str | None, LLMUsage | None]:
    """Extract reasoning and normalized usage from a raw LLM response."""
    reasoning = None

    # Extract reasoning (o1-style or DeepSeek/QwQ)
    if hasattr(raw_response, "choices") and raw_response.choices:
        msg = raw_response.choices[0].message
        reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)

    return reasoning, _extract_usage(raw_response)


def _item_field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _extract_xml_tool_calls(content: str) -> list["ToolCall"]:
    """Extract tool calls from XML format used by Nemotron/NIM models.

    vLLM's hermes parser expects JSON inside <tool_call> but these models output:
        <tool_call><function=name><parameter=p>v</parameter>...</function></tool_call>

    This is called as a fallback when raw_tool_calls is empty but content has <tool_call>.
    """
    import uuid as _uuid

    tool_calls = []
    tool_call_pattern = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)

    for match in tool_call_pattern.finditer(content):
        block = match.group(1).strip()

        # Try JSON format first (standard hermes: {"name": ..., "arguments": ...})
        try:
            import json as _json

            data = _json.loads(block)
            name = data.get("name", "")
            args = _json.dumps(data.get("arguments", data.get("parameters", {})))
            if name:
                tool_calls.append(
                    ToolCall(id=f"call_{_uuid.uuid4().hex[:8]}", name=name, arguments=args)
                )
            continue
        except (ValueError, TypeError):
            pass

        # XML format: <function=name><parameter=p1>v1</parameter>...</function>
        func_match = re.match(r"<function=([^>]+)>(.*?)</function>", block, re.DOTALL)
        if not func_match:
            continue

        func_name = func_match.group(1).strip()
        params_block = func_match.group(2)
        params: dict[str, str] = {}
        for param_match in re.finditer(
            r"<parameter=([^>]+)>(.*?)</parameter>", params_block, re.DOTALL
        ):
            params[param_match.group(1).strip()] = param_match.group(2).strip()

        import json as _json

        tool_calls.append(
            ToolCall(
                id=f"call_{_uuid.uuid4().hex[:8]}", name=func_name, arguments=_json.dumps(params)
            )
        )

    return tool_calls


def _extract_think_tags(content: str) -> tuple[str, str | None]:
    """Response cleanup: extract <think>...</think> tags from content.

    Returns (cleaned_content, reasoning) where:
    - cleaned_content is the content with think tags removed
    - reasoning is the extracted thinking content (or None if no tags found)

    Handles both complete tags and malformed tags (missing opening tag due to litellm bug).
    """
    # Pattern for complete <think>...</think> tags
    think_pattern = r"<think>(.*?)</think>"
    match = re.search(think_pattern, content, re.DOTALL)

    if match:
        reasoning = match.group(1).strip()
        cleaned = re.sub(think_pattern, "", content, flags=re.DOTALL).strip()
        _record_llm_metric("think_tag_extracted")
        return cleaned, reasoning

    # Handle malformed case: content starts with thinking and ends with </think>
    # (litellm bug strips opening <think> but leaves closing </think>)
    if "</think>" in content:
        parts = content.split("</think>", 1)
        if len(parts) == 2:
            reasoning = parts[0].strip()
            cleaned = parts[1].strip()
            _record_llm_metric("malformed_think_tag_fixed")
            return cleaned, reasoning

    return content, None


# ============================================================================
# PATCH: Prevent litellm from stripping cache_control for Anthropic models
# ============================================================================
# litellm's OpenAIGPTConfig.remove_cache_control_flag_from_messages_and_tools()
# unconditionally strips cache_control from all messages and tools before sending.
# For Anthropic models behind an OpenAI-compatible endpoint (e.g., NVIDIA gateway),
# we need cache_control to survive so the API can enable prompt caching.
_cache_control_patch_applied = False


def _apply_cache_control_preserve_patch():
    """Patch litellm to preserve cache_control for Anthropic models."""
    global _cache_control_patch_applied
    if _cache_control_patch_applied:
        return

    try:
        from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig

        _original_remove = OpenAIGPTConfig.remove_cache_control_flag_from_messages_and_tools

        def _patched_remove(self, model, messages, tools=None):
            if _is_anthropic_model(model):
                return messages, tools
            return _original_remove(self, model, messages, tools)

        OpenAIGPTConfig.remove_cache_control_flag_from_messages_and_tools = _patched_remove
        _cache_control_patch_applied = True
        logger.debug("Applied cache_control preserve patch for Anthropic models")
    except (ImportError, AttributeError) as e:
        logger.warning(f"Could not apply cache_control preserve patch: {e}")


_apply_cache_control_preserve_patch()


# The output schema of the native-output call running in this context, read by
# the request hooks below. A ContextVar keeps concurrent calls separate.
_NATIVE_OUTPUT_CONTRACT: ContextVar[dict[str, Any] | None] = ContextVar(
    "nooa_native_output_contract", default=None
)


def _check_native_output_request(request):
    """httpx request hook: verify the outgoing body still has the expected schema.

    Raises ``ValueError`` (which stops the request) if
    ``output_config.format`` is missing or differs from the schema built for
    this call, or if another output format or tools were added. Requests
    outside a native-output call are not checked. This is one module-level
    function, so a shared httpx client gets a single hook that keeps no NOOA
    client alive; the expected schema comes from the ContextVar set by the
    active call's ``_native_output_request_scope``.
    """
    expected = _NATIVE_OUTPUT_CONTRACT.get()
    if expected is None:
        return
    wire = json.loads(request.content)
    output = wire.get("output_config")
    if (
        not isinstance(output, dict)
        or output.get("format") != expected
        or any(
            key in wire
            for key in (
                "response_format",
                "output_format",
                "text_format",
                "text.format",
                "tools",
                "tool_choice",
            )
        )
        or isinstance(wire.get("text"), dict)
        and "format" in wire["text"]
    ):
        raise ValueError(
            "Native output_config.format schema was changed or dropped before send; "
            "generic structured-output carriers are not permitted"
        )


async def _acheck_native_output_request(request):
    """Async version of ``_check_native_output_request`` for ``httpx.AsyncClient``."""
    _check_native_output_request(request)


class CompletionClient(UnifiedLLM):
    def _prepare_call_config(self, overrides: dict[str, Any]) -> dict[str, Any]:
        """Validate and remove a per-call ``structured_output_mode`` before the base logic.

        The mode is NOOA's own setting, so it must not reach the provider
        parameters; ``_native_output_for_call`` reads it from the overrides.
        """
        overrides = dict(overrides)
        if "structured_output_mode" in overrides:
            validate_structured_output_mode(overrides.pop("structured_output_mode"))
        return super()._prepare_call_config(overrides)

    def _with_reduced_reply_limit(self, overrides: dict[str, Any], limit: int) -> dict[str, Any]:
        params = super()._with_reduced_reply_limit(overrides, limit)
        # _prepare_call_config removed structured_output_mode because it is a
        # NOOA setting, not a provider parameter. Put an explicit per-call value
        # (including None) back so the retry with a smaller reply limit uses it.
        if "structured_output_mode" in overrides:
            params["structured_output_mode"] = validate_structured_output_mode(
                overrides["structured_output_mode"]
            )
        return params

    def _call_endpoint_changed(self, call_config) -> bool:
        """Whether this call sends to a different endpoint than the constructor's.

        ``api_base`` and ``base_url`` are two spellings of one endpoint (the
        same comparison as ``_request_media_inputs``); a call with no endpoint
        while one is configured goes to the provider default, a change.
        """
        from nooa.unifiedllm.route_identity import endpoint_changed

        return endpoint_changed(self.config, call_config) or (
            any(self.config.get(key) for key in ("api_base", "base_url"))
            and not any(call_config.get(key) for key in ("api_base", "base_url"))
        )

    def _native_output_for_call(self, overrides, call_config) -> bool:
        """Return whether this call sends its output schema as ``output_config.format``.

        The per-call ``structured_output_mode`` wins over the client's. The
        client's ``"anthropic"`` mode is not applied when the call overrides the
        model, base URL, provider or client: the endpoint is then different,
        and the call must set ``structured_output_mode`` itself (else
        ``ValueError``).
        """
        mode = validate_structured_output_mode(
            overrides.get("structured_output_mode", self.structured_output_mode)
        )
        route_changed = (
            self._effective_model(call_config) != self.model
            or self._call_endpoint_changed(call_config)
            or any(
                call_config.get(key) != self.config.get(key)
                for key in ("custom_llm_provider", "client")
            )
        )
        if mode == "anthropic" and route_changed and "structured_output_mode" not in overrides:
            raise ValueError(
                "Route override cannot inherit structured_output_mode='anthropic'; "
                "declare the replacement route's profile explicitly"
            )
        return mode == "anthropic"

    @staticmethod
    def _normalize_chat_extensions(api_params, effective_model):
        """Move ``thinking`` and ``output_config`` into ``extra_body`` for OpenAI-SDK requests.

        LiteLLM sends OpenAI and OpenAI-compatible providers through the OpenAI
        Python SDK, which does not accept these fields as keyword arguments but
        copies ``extra_body`` into the request JSON. Providers that LiteLLM
        handles with its own HTTP code (such as Anthropic's Messages API) read
        these fields as top-level parameters, so they are left unchanged.

        This applies to any model and does not depend on ``output_model``. The
        provider is resolved the same way LiteLLM resolves it, because a call
        that overrides the endpoint may not use the SDK client NOOA created.

        Raises:
            ValueError: If a field is set both top-level and in ``extra_body``
                with different values.
        """
        fields = ("thinking", "output_config")
        if not any(key in api_params for key in fields):
            return
        _, provider, _, _ = litellm.get_llm_provider(
            model=effective_model,
            custom_llm_provider=api_params.get("custom_llm_provider"),
            api_base=api_params.get("api_base") or api_params.get("base_url"),
        )
        if provider != "openai" and provider not in getattr(
            litellm, "openai_compatible_providers", []
        ):
            return
        # These OpenAI-compatible providers have their own LiteLLM HTTP
        # handlers and do not go through the OpenAI SDK, so leave them alone.
        if (
            provider
            in {
                "deepseek",
                "azure_ai",
                "fireworks_ai",
                "ragflow",
                "xai",
                "groq",
                "cometapi",
                "hosted_vllm",
            }
            or api_params.get("text_completion") is True
        ):
            return
        from litellm.secret_managers.main import get_secret_bool

        # With this LiteLLM setting, OpenAI requests use LiteLLM's own HTTP
        # handler instead of the SDK; check it the same way LiteLLM does.
        if get_secret_bool("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER"):
            return
        extra = copy.deepcopy(dict(api_params.get("extra_body") or {}))
        # Check every field for conflicts before moving any of them. Each
        # field is moved as a whole; a conflicting extra_body value is an
        # error rather than being merged or overwritten.
        for key in fields:
            if key in api_params and key in extra and api_params[key] != extra[key]:
                raise ValueError(f"Conflicting {key} settings in extra_body")
        for key in fields:
            if key in api_params:
                extra[key] = copy.deepcopy(api_params.pop(key))
        api_params["extra_body"] = extra

    @staticmethod
    def _set_output_format(api_params, output_model, effective_model, native_output):
        """Add the output schema of ``output_model`` to the request parameters.

        Without native output this sets ``response_format``. With native
        output (``structured_output_mode="anthropic"``) it sets
        ``output_config.format``, merged with any other ``output_config``
        settings, either as a top-level parameter (Anthropic provider) or in
        ``extra_body`` (OpenAI-compatible gateways).

        Raises:
            ValueError: If native output is combined with another output
                format, tools or a conflicting ``output_config``, or the
                provider is neither Anthropic nor OpenAI-compatible.
        """
        if output_model is None:
            return
        if not native_output:
            api_params["response_format"] = _maybe_sanitize_response_format(
                effective_model, output_model
            )
            return
        extra = dict(api_params.get("extra_body") or {})
        for settings in (api_params, extra):
            if any(
                key in settings
                for key in (
                    "response_format",
                    "text_format",
                    "text",
                    "output_format",
                    "tools",
                    "tool_choice",
                )
            ):
                raise ValueError(
                    "Native output_model conflicts with explicit structured format settings"
                )
            output_config = settings.get("output_config")
            if output_config is not None and not isinstance(output_config, Mapping):
                raise ValueError("output_config must be a mapping")
            if isinstance(output_config, Mapping) and "format" in output_config:
                raise ValueError("output_model conflicts with explicit output_config.format")
        output_config = dict(api_params.pop("output_config", {}) or {})
        for key, value in (extra.get("output_config") or {}).items():
            if key in output_config and output_config[key] != value:
                raise ValueError("Conflicting output_config settings")
            output_config[key] = value
        output_config["format"] = anthropic_output_format(output_model)
        # The mode decides that output_config.format is sent; the provider
        # only decides where it goes. The OpenAI SDK copies extra_body into
        # the request JSON, while LiteLLM's Anthropic Messages handler expects
        # a top-level parameter (it would nest an extra_body value).
        _, provider, _, _ = litellm.get_llm_provider(
            model=effective_model,
            custom_llm_provider=api_params.get("custom_llm_provider"),
            api_base=api_params.get("api_base") or api_params.get("base_url"),
        )
        if provider == "anthropic":
            extra.pop("output_config", None)
            api_params["output_config"] = output_config
            if extra:
                api_params["extra_body"] = extra
            else:
                api_params.pop("extra_body", None)
        elif provider in {"openai", "azure"} or provider in getattr(
            litellm, "openai_compatible_providers", []
        ):
            extra["output_config"] = output_config
            api_params["extra_body"] = extra
        else:
            raise ValueError(
                "Native Anthropic carrier requires Anthropic Messages or a Chat-compatible gateway"
            )

    @contextmanager
    def _native_output_request_scope(self, api_params, output_model, native_output, *, is_async):
        """Check the HTTP request LiteLLM sends during a native-output call.

        Installs the request hook on the httpx client of this call's SDK client
        and records the expected schema for the duration of the ``with``
        block. Does nothing when the call does not use native output.

        Raises:
            ValueError: If the call has no per-client httpx client to hook.
        """
        if not native_output or output_model is None:
            yield
            return
        import httpx

        # Check the request body that is actually sent, not only the
        # parameters given to LiteLLM, which could still drop or rewrite the
        # schema. The hook is added to this call's httpx client, never to a
        # global one. It is a module-level function, added once per httpx
        # client, so a caller-owned client shared by several CompletionClients
        # holds no reference to them; concurrent calls each see their own
        # expected schema through the ContextVar.
        client = api_params.get("client")
        http = getattr(client, "_client", None)
        if http is None:
            http = getattr(client, "client", None)
        expected_type = httpx.AsyncClient if is_async else httpx.Client
        if not isinstance(http, expected_type):
            raise ValueError(
                "Native structured output requires a verifiable per-client HTTP transport; "
                "construct a separate CompletionClient for a replacement route"
            )
        hook = _acheck_native_output_request if is_async else _check_native_output_request
        hooks = http.event_hooks.setdefault("request", [])
        if hook not in hooks:
            hooks.append(hook)
        # Build the expected schema again from output_model instead of reusing
        # the dict in api_params, which LiteLLM could modify in place.
        token = _NATIVE_OUTPUT_CONTRACT.set(anthropic_output_format(output_model))
        try:
            yield
        finally:
            _NATIVE_OUTPUT_CONTRACT.reset(token)

    @staticmethod
    def _response_from_chat(raw_response, scope, tools, output_model, *, native_output=False):
        from .chat_parts import capture_chat_parts

        reasoning, usage = _extract_reasoning_and_usage(raw_response)
        turn = LLMResponse(
            raw_response=raw_response,
            parts=capture_chat_parts(raw_response.choices[0].message, scope),
            replay_scope=scope,
            finish_reason=_map_completion_finish_reason(raw_response),
            provider_finish_reason=_raw_completion_finish_reason(raw_response),
            usage=usage,
        )
        if turn.refused:
            # A refusal is not JSON: return it so callers see the refusal
            # instead of a structured-output parse error.
            return turn
        if native_output and output_model is not None:
            if turn.finish_reason != "stop" or turn.tool_calls or not turn.content.strip():
                raise ValueError(
                    "Native structured output requires a complete final stop with JSON text, not tools or reasoning alone"
                )
            # Parse the whole reply as JSON for output_model; unlike the default
            # path, there is no fallback that extracts JSON from fenced or
            # surrounding text.
            turn.parsed = output_model.model_validate_json(turn.content)
            return turn
        if turn.tool_calls:
            turn.finish_reason = _finish_reason_for_tool_calls(turn.finish_reason)
            return turn

        # A parsed XML fallback is an edit of the model turn, so native state
        # is deliberately discarded through the same replacement API.
        if tools and "<tool_call>" in turn.content:
            if calls := _extract_xml_tool_calls(turn.content):
                from nooa.llm_types import AssistantReasoning

                turn = turn.replace_parts(
                    (
                        *(part for part in turn.parts if isinstance(part, AssistantReasoning)),
                        *calls,
                    )
                )
                turn.finish_reason = _finish_reason_for_tool_calls(turn.finish_reason)
                return turn
        if output_model:
            parseable_content = turn.content or reasoning or ""
            if not turn.content and reasoning:
                _record_llm_metric("reasoning_as_structured_output")
            turn.parsed = _instantiate_output_model(
                output_model, extract_and_parse_json(parseable_content)
            )
        return turn

    def __init__(
        self,
        model: str,
        retry_config: RetryConfig | None = None,
        http_config: HttpConfig | None = None,
        cache_breakpoint: Literal["auto", "anthropic"] | None = "auto",
        *,
        structured_output_mode: StructuredOutputMode = None,
        media_inputs: list[MediaInput] | tuple[MediaInput, ...] | None = None,
        context_window: int | None = None,
        token_calibration: bool = True,
        **config,
    ):
        """
        Initialize CompletionClient.

        Args:
            model: The model identifier (e.g., "gpt-4o-mini", "nvidia_nim/...").
            retry_config: Optional retry configuration for API-level retries.
                         Defaults to RetryConfig(), which retries transient endpoint
                         failures such as rate limits, server errors, timeouts,
                         disconnects, and unreachable endpoints. Pass
                         RetryConfig(max_retries=0, rate_limit_extra_retries=0) to disable endpoint retries. Set
                         retry_on_empty_content=True to also retry when reasoning
                         models return empty content. The OpenAI SDK's own
                         retries are disabled unless ``max_retries`` is passed
                         in ``**config``.
            http_config: Optional per-client HTTP connection-pool and timeout
                         settings. Applied only to THIS client's requests: the
                         client builds its own httpx client from these values and
                         passes it to litellm per call. No global state and no
                         monkey-patching of httpx — two clients with different
                         http_configs are fully independent.
            cache_breakpoint: Set to ``"anthropic"`` to map a view-emitted
                stable-prefix boundary to native ``cache_control``.
                Default ``"auto"`` enables this for recognized Anthropic routes;
                other routes use provider-default caching. ``None`` disables
                NOOA markers. Without a boundary, NOOA adds no cache metadata.
            structured_output_mode: Request field that carries the output
                schema of ``output_model`` calls. ``'anthropic'`` sends
                ``output_config.format``; ``None`` and ``'auto'`` send the
                default ``response_format``. Applies only to this client's own
                model and endpoint and is never chosen from the model name.
            media_inputs: Explicit allowed inputs: image, audio, video, pdf.
                Absent/empty is text-only. PDF means application/pdf only.
            context_window: Optional model context-window metadata used for local
                context budgeting. It is never sent to the inference API.
            token_calibration: Default ``True``: after each response that reports
                usage, count the request again with the local tokenizer and keep the
                ratio to the reported prompt tokens, which ``count_tokens`` applies.
                ``False`` skips that count (CPU time in the calling thread for large
                requests) and ``count_tokens`` returns the uncalibrated count, as
                before the first response. ``SummarizationAgent`` sizes its input
                with ``count_tokens`` of this client, so with ``False`` that cap
                uses the uncalibrated count.
            **config: Additional configuration passed to litellm (api_key, api_base, etc.)
        """
        if cache_breakpoint not in {None, "auto", "anthropic"}:
            raise ValueError(
                "CompletionClient cache_breakpoint must be 'auto', 'anthropic', or None"
            )
        super().__init__(
            model,
            structured_output_mode=structured_output_mode,
            media_inputs=media_inputs,
            context_window=context_window,
            token_calibration=token_calibration,
            **config,
        )
        self.retry_config = retry_config or RetryConfig()
        self.cache_breakpoint = cache_breakpoint
        self._http_config = http_config or HttpConfig()
        self._http = _ClientHttp.for_completion(self.model, self.config, self._http_config)

    def _convert_tool_to_schema(self, tool: Tool) -> dict[str, Any]:
        """Convert Tool object to Completion API schema format"""
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.get_parameter_schema(),
            },
        }

    def _validate_provider_layout(
        self,
        messages: Sequence[dict[str, Any] | CacheBoundary],
        effective_model: str,
    ) -> None:
        """Reject message orders the selected provider cannot preserve."""
        if self.cache_breakpoint == "anthropic" or _is_anthropic_model(effective_model):
            _validate_anthropic_message_order(messages)

    def _completion_http_client(
        self, call_config: dict[str, Any], *, is_async: bool, max_retries: int
    ) -> Any:
        """Reuse the owned transport only while its constructor routing still applies.

        The endpoint is compared with route_identity.endpoint_changed, like media
        permissions, reasoning levels and context windows: the configured URL
        under the other spelling, with a trailing slash or a different host case
        is the same route and keeps the owned transport.
        """
        from nooa.unifiedllm.route_identity import endpoint_changed

        if (
            self._effective_model(call_config) != self.model
            or endpoint_changed(self.config, call_config)
            or any(
                call_config.get(key) != self.config.get(key)
                for key in ("api_key", "custom_llm_provider")
            )
        ):
            # LiteLLM uses a supplied OpenAI SDK client's bound URL/key, ignoring
            # the corresponding call parameters. Let it build the correct client
            # for overrides; these calls use LiteLLM's default HTTP pool settings.
            return None
        assert self._http is not None
        client = self._http.async_client if is_async else self._http.sync_client
        return _with_sdk_retries(client, max_retries)

    def _call_once(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Sync version: Completion API uses standard message format, so no transformation needed.
        Messages are passed directly to the API.

        If retry_config.retry_on_empty_content is True, will retry when the model
        returns empty content but has reasoning_content (common with some reasoning models).
        """
        call_config = self._prepare_call_config(kwargs)
        self._validate_request_config("messages", call_config)
        native_output = self._native_output_for_call(kwargs, call_config)
        effective_model = self._effective_model(call_config)
        self._validate_cache_breakpoint_model(effective_model)
        state_scope = replay_state.replay_scope(effective_model, "chat", call_config)
        # Scope's resolved provider (from litellm) and _resolve_cache_mapping
        # can disagree for gateway-routed models; the latter -- not scope --
        # decides whether Anthropic-style cache_control marking is applied.
        cache_mapping = self._resolve_cache_mapping(effective_model, responses=False)
        projected_messages = replay_state.prepare_chat_messages(
            self._prepare_media_messages(messages, call_config),
            state_scope,
            anthropic_cache_marking=cache_mapping == "anthropic",
            media_inputs=self._request_media_inputs(call_config),
        )
        self._validate_provider_layout(projected_messages, effective_model)

        self._validate_implemented_media(projected_messages, call_config)

        # Choose the stable-prefix breakpoint on projected provider messages.
        prepared_messages, _, _ = self._prepare_cache_boundary(
            projected_messages, responses=False, model=effective_model
        )

        api_params = {
            "model": self.model,
            **call_config,
            "messages": prepared_messages,
        }

        if tools:
            api_params["tools"] = [self._convert_tool_to_schema(tool) for tool in tools]
            api_params["parallel_tool_calls"] = False

        self._normalize_chat_extensions(api_params, effective_model)
        self._set_output_format(api_params, output_model, effective_model, native_output)

        # Bedrock/Anthropic reject messages with tool_call blocks when tools= is absent.
        if (
            "tools" not in api_params
            and not (native_output and output_model is not None)
            and _needs_dummy_tool(effective_model)
            and _messages_have_tool_calls(prepared_messages)
        ):
            api_params["tools"] = [_DUMMY_TOOL_SCHEMA]

        # tool_choice/parallel_tool_calls are meaningless without tools — strip to avoid
        # provider rejections (e.g. Bedrock) when kwargs leak from CodeAct to PredictStrategy.
        if "tools" not in api_params:
            api_params.pop("tool_choice", None)
            api_params.pop("parallel_tool_calls", None)
        elif api_params.get("tool_choice") == "auto":
            # Auto is the default with tools; sending it alongside parallel=False
            # can create conflicting tool-choice settings in compatible servers.
            api_params.pop("tool_choice")

        add_session_affinity_header(api_params)
        drop_chat_prompt_cache_key(api_params)
        # RetryConfig owns endpoint retries. LiteLLM otherwise has the OpenAI SDK
        # retry each attempt twice more, tripling the configured budget. An
        # explicit max_retries passthrough still opts into SDK retries, except
        # for a media recovery request: the recovery budget counts real requests.
        api_params.setdefault("max_retries", 0)
        if _media_probe.get():
            api_params["max_retries"] = 0
            # LiteLLM's ``num_retries`` alias wins over ``max_retries``.
            api_params.pop("num_retries", None)

        retry_on_empty = self.retry_config.retry_on_empty_content if self.retry_config else False

        if "client" in api_params:
            api_params["client"] = _with_sdk_retries(
                api_params["client"], api_params["max_retries"]
            )
        else:
            http_client = self._completion_http_client(
                call_config, is_async=False, max_retries=api_params["max_retries"]
            )
            if http_client is not None:
                api_params["client"] = http_client

        def _make_call():
            with self._native_output_request_scope(
                api_params, output_model, native_output, is_async=False
            ):
                raw_response = _collect_sync(litellm.completion(**api_params))
            reasoning, _ = _extract_reasoning_and_usage(raw_response)
            text_content = raw_response.choices[0].message.content or ""  # type: ignore[union-attr]

            # Raise EmptyContentError to trigger retry if configured. A refusal
            # is not retried: resending it is refused again.
            if (
                not text_content
                and reasoning
                and retry_on_empty
                and _raw_completion_finish_reason(raw_response) not in REFUSAL_FINISH_REASONS
            ):
                raise EmptyContentError(reasoning)

            return raw_response

        # Track LLM call for debugging (visible via SIGUSR2 if nooa debug handler installed)
        with _track_llm_call(model=effective_model, endpoint=self.config.get("api_base")):
            raw_response = (
                sync_retry(_make_call, config=self._endpoint_retry_config())
                if self.retry_config
                else _make_call()
            )

        reasoning, usage = _extract_reasoning_and_usage(raw_response)
        if usage:
            _record_llm_metric("token_usage", usage)
            if self.token_calibration:
                _update_token_calibration(
                    effective_model, prepared_messages, usage, tools=api_params.get("tools")
                )
        return self._response_from_chat(
            raw_response, state_scope, tools, output_model, native_output=native_output
        )

    async def _acall_once(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Async version: Completion API uses standard message format, so no transformation needed.
        Messages are passed directly to the API.

        If retry_config.retry_on_empty_content is True, will retry when the model
        returns empty content but has reasoning_content (common with some reasoning models).
        """
        call_config = self._prepare_call_config(kwargs)
        self._validate_request_config("messages", call_config)
        native_output = self._native_output_for_call(kwargs, call_config)
        effective_model = self._effective_model(call_config)
        self._validate_cache_breakpoint_model(effective_model)
        state_scope = replay_state.replay_scope(effective_model, "chat", call_config)
        # Scope's resolved provider (from litellm) and _resolve_cache_mapping
        # can disagree for gateway-routed models; the latter -- not scope --
        # decides whether Anthropic-style cache_control marking is applied.
        cache_mapping = self._resolve_cache_mapping(effective_model, responses=False)
        projected_messages = replay_state.prepare_chat_messages(
            self._prepare_media_messages(messages, call_config),
            state_scope,
            anthropic_cache_marking=cache_mapping == "anthropic",
            media_inputs=self._request_media_inputs(call_config),
        )
        self._validate_provider_layout(projected_messages, effective_model)

        self._validate_implemented_media(projected_messages, call_config)

        # Choose the stable-prefix breakpoint on projected provider messages.
        prepared_messages, _, _ = self._prepare_cache_boundary(
            projected_messages, responses=False, model=effective_model
        )

        api_params = {
            "model": self.model,
            **call_config,
            "messages": prepared_messages,
        }

        if tools:
            api_params["tools"] = [self._convert_tool_to_schema(tool) for tool in tools]
            api_params["parallel_tool_calls"] = False

        self._normalize_chat_extensions(api_params, effective_model)
        self._set_output_format(api_params, output_model, effective_model, native_output)

        # Bedrock/Anthropic reject messages with tool_call blocks when tools= is absent.
        if (
            "tools" not in api_params
            and not (native_output and output_model is not None)
            and _needs_dummy_tool(effective_model)
            and _messages_have_tool_calls(prepared_messages)
        ):
            api_params["tools"] = [_DUMMY_TOOL_SCHEMA]

        # tool_choice/parallel_tool_calls are meaningless without tools — strip to avoid
        # provider rejections (e.g. Bedrock) when kwargs leak from CodeAct to PredictStrategy.
        if "tools" not in api_params:
            api_params.pop("tool_choice", None)
            api_params.pop("parallel_tool_calls", None)
        elif api_params.get("tool_choice") == "auto":
            # Auto is the default with tools; sending it alongside parallel=False
            # can create conflicting tool-choice settings in compatible servers.
            api_params.pop("tool_choice")

        add_session_affinity_header(api_params)
        drop_chat_prompt_cache_key(api_params)
        # RetryConfig owns endpoint retries. LiteLLM otherwise has the OpenAI SDK
        # retry each attempt twice more, tripling the configured budget. An
        # explicit max_retries passthrough still opts into SDK retries, except
        # for a media recovery request: the recovery budget counts real requests.
        api_params.setdefault("max_retries", 0)
        if _media_probe.get():
            api_params["max_retries"] = 0
            # LiteLLM's ``num_retries`` alias wins over ``max_retries``.
            api_params.pop("num_retries", None)

        retry_on_empty = self.retry_config.retry_on_empty_content if self.retry_config else False

        if "client" in api_params:
            api_params["client"] = _with_sdk_retries(
                api_params["client"], api_params["max_retries"]
            )
        else:
            http_client = self._completion_http_client(
                call_config, is_async=True, max_retries=api_params["max_retries"]
            )
            if http_client is not None:
                api_params["client"] = http_client

        async def _make_call():
            async def provider_call():
                with self._native_output_request_scope(
                    api_params, output_model, native_output, is_async=True
                ):
                    return await _collect_async(await litellm.acompletion(**api_params))

            raw_response = await _run_async_provider_call(
                provider_call,
                request_timeout=self._http_config.request_timeout,
            )
            reasoning, _ = _extract_reasoning_and_usage(raw_response)
            text_content = raw_response.choices[0].message.content or ""  # type: ignore[union-attr]

            # Raise EmptyContentError to trigger retry if configured. A refusal
            # is not retried: resending it is refused again.
            if (
                not text_content
                and reasoning
                and retry_on_empty
                and _raw_completion_finish_reason(raw_response) not in REFUSAL_FINISH_REASONS
            ):
                raise EmptyContentError(reasoning)

            return raw_response

        # Track LLM call for debugging (visible via SIGUSR2 if nooa debug handler installed)
        with _track_llm_call(model=effective_model, endpoint=self.config.get("api_base")):
            raw_response = (
                await with_retry(_make_call, config=self._endpoint_retry_config())
                if self.retry_config
                else await _make_call()
            )

        reasoning, usage = _extract_reasoning_and_usage(raw_response)
        if usage:
            _record_llm_metric("token_usage", usage)
            if self.token_calibration:
                _update_token_calibration(
                    effective_model, prepared_messages, usage, tools=api_params.get("tools")
                )
        return self._response_from_chat(
            raw_response, state_scope, tools, output_model, native_output=native_output
        )


class ReasoningCompletionClient(CompletionClient):
    """
    CompletionClient for reasoning models that output <think>...</think> tags.

    This client:
    1. Extracts reasoning from <think>...</think> tags in the content
    2. Handles litellm's bug where opening <think> tag is stripped
    3. Returns clean content with reasoning in the `reasoning` field

    Use this for models like:
    - nvidia/Nemotron-3-Nano-30B-A3B
    - nvidia/llama-3.3-nemotron-super-49b-v1.5
    - Any other model that outputs <think> tags

    Example:
        client = ReasoningCompletionClient(
            model="nvidia_nim/nvidia/llama-3.3-nemotron-super-49b-v1.5",
            api_base="https://integrate.api.nvidia.com/v1",
            api_key=os.getenv("NVIDIA_API_KEY"),
            temperature=0.6,
            top_p=0.95,
        )
        response = await client.acall(messages)
        print(response.content)    # Clean content without think tags
        print(response.reasoning)  # Extracted reasoning
    """

    def call(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """Call with <think> tag extraction."""
        response = super().call(messages, tools, output_model, **kwargs)

        # Extract think tags from content
        if isinstance(response.content, str) and response.content:
            cleaned_content, think_reasoning = _extract_think_tags(response.content)

            # Combine extracted reasoning with any existing reasoning
            if think_reasoning:
                existing_reasoning = response.reasoning or ""
                combined_reasoning = (
                    f"{existing_reasoning}\n\n{think_reasoning}".strip()
                    if existing_reasoning
                    else think_reasoning
                )

                parsed = response.parsed
                response = response.replace_parts(
                    (
                        AssistantReasoning(text=combined_reasoning),
                        AssistantText(text=cleaned_content),
                        *response.tool_calls,
                    )
                )
                # Separating think tags does not change the validated answer.
                response.parsed = parsed

        return response

    async def acall(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """Async call with <think> tag extraction."""
        response = await super().acall(messages, tools, output_model, **kwargs)

        # Extract think tags from content
        if isinstance(response.content, str) and response.content:
            cleaned_content, think_reasoning = _extract_think_tags(response.content)

            # Combine extracted reasoning with any existing reasoning
            if think_reasoning:
                existing_reasoning = response.reasoning or ""
                combined_reasoning = (
                    f"{existing_reasoning}\n\n{think_reasoning}".strip()
                    if existing_reasoning
                    else think_reasoning
                )

                parsed = response.parsed
                response = response.replace_parts(
                    (
                        AssistantReasoning(text=combined_reasoning),
                        AssistantText(text=cleaned_content),
                        *response.tool_calls,
                    )
                )
                # Separating think tags does not change the validated answer.
                response.parsed = parsed

        return response


class ResponsesClient(UnifiedLLM):
    def __init__(
        self,
        model: str,
        retry_config: RetryConfig | None = None,
        http_config: HttpConfig | None = None,
        cache_breakpoint: Literal["auto", "openai"] | None = "auto",
        *,
        media_inputs: list[MediaInput] | tuple[MediaInput, ...] | None = None,
        context_window: int | None = None,
        token_calibration: bool = True,
        **config,
    ):
        """
        Initialize ResponsesClient.

        Mirrors CompletionClient so the Responses API path gets the same retry,
        HTTP, and cache-control behaviour. Accepting these as named parameters
        also keeps them out of ``self.config`` — otherwise they would leak into
        ``litellm.responses()`` as bogus API params.

        Args:
            model: The model identifier (e.g., "openai/gpt-5.3-codex").
            retry_config: Optional retry configuration for API-level retries.
                          Defaults to RetryConfig(), which retries transient endpoint
                          failures such as rate limits, server errors, timeouts,
                          disconnects, and unreachable endpoints. Pass
                          RetryConfig(max_retries=0, rate_limit_extra_retries=0) to
                          disable endpoint retries.
            http_config: Optional per-client HTTP connection-pool and timeout
                         settings. Applied only to THIS client's requests (its
                         own httpx client is passed to litellm per call). No
                         global state and no monkey-patching of httpx.
            cache_breakpoint: Default ``"auto"`` maps a rendered boundary with
                eligible stable input to a Responses explicit breakpoint.
                Without a usable boundary, leaves provider-default caching unchanged.
                ``None`` disables NOOA markers, not the provider's implicit cache.
                Anthropic cache mapping is supported by CompletionClient only.
                With ``"openai"`` and no eligible stable block, warns and keeps
                explicit mode without a breakpoint, avoiding all cache writes.
            media_inputs: Explicit allowed inputs: image, audio, video, pdf.
                Absent/empty is text-only. PDF means application/pdf only.
            context_window: Optional model context-window metadata used for local
                context budgeting. It is never sent to the inference API.
            token_calibration: Default ``True``: after each response that reports
                usage, count the request again with the local tokenizer and keep the
                ratio to the reported prompt tokens, which ``count_tokens`` applies.
                ``False`` skips that count (CPU time in the calling thread for large
                requests) and ``count_tokens`` returns the uncalibrated count, as
                before the first response. ``SummarizationAgent`` sizes its input
                with ``count_tokens`` of this client, so with ``False`` that cap
                uses the uncalibrated count.
            **config: Additional configuration passed to litellm (api_key, api_base, etc.)
        """
        if cache_breakpoint not in {None, "auto", "openai"}:
            raise ValueError("ResponsesClient cache_breakpoint must be 'auto', 'openai', or None")
        super().__init__(
            model,
            media_inputs=media_inputs,
            context_window=context_window,
            token_calibration=token_calibration,
            **config,
        )
        self.retry_config = retry_config or RetryConfig()
        self.cache_breakpoint = cache_breakpoint
        self._http_config = http_config or HttpConfig()
        self._http = _ClientHttp.for_responses(self.model, self.config, self._http_config)

    def _prepare_call_config(self, overrides: dict[str, Any]) -> dict[str, Any]:
        params = super()._prepare_call_config(overrides)
        caps = REPLY_CAP_KEYS & params.keys()
        if caps:
            params["max_output_tokens"] = params.pop(next(iter(caps)))
        return params

    def _convert_tool_to_schema(self, tool: Tool) -> dict[str, Any]:
        """Convert Tool object to Responses API schema format."""
        schema_loose = tool.get_parameter_schema()
        required = schema_loose.get("required", [])
        properties = schema_loose.get("properties", {})
        use_strict = len(required) >= len(properties)

        if use_strict:
            schema = tool.get_parameter_schema(strict=True)
            if not _strict_schema_valid(schema):
                logger.warning(
                    "[ResponsesClient] Tool '%s' has parameters that cannot satisfy "
                    "strict-mode schema requirements (e.g. Any type, untyped properties). "
                    "Falling back to non-strict mode.",
                    tool.name,
                )
                schema = _loose_response_schema(schema_loose)
                use_strict = False
        else:
            schema = _loose_response_schema(schema_loose)

        return {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": schema,
            "strict": use_strict,
        }

    def _call_once(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Sync version: Call LLM and parse response.

        Accepts public message dictionaries and LLMResponse objects. Stored turns
        are projected here; only leading system messages become the leading
        developer message.
        """
        call_config = self._prepare_call_config(kwargs)
        self._validate_request_config("input", call_config)
        effective_model = self._effective_model(call_config)
        self._validate_cache_breakpoint_model(effective_model)
        state_scope = replay_state.replay_scope(effective_model, "responses", call_config)
        native_encrypted_reasoning = replay_state.native_encrypted_reasoning_expected(
            call_config, state_scope
        )
        input_messages, instructions, openai_explicit = self._prepare_input(
            self._prepare_media_messages(messages, call_config),
            state_scope,
            effective_model,
            native_encrypted_reasoning,
            media_inputs=self._request_media_inputs(call_config),
        )

        self._validate_implemented_media(input_messages, call_config)

        api_params = {
            "model": self.model,
            "truncation": "disabled",
            **call_config,
            "input": input_messages,
        }
        if openai_explicit:
            enable_openai_explicit_cache(api_params)

        _instructions_as_developer_item(api_params, instructions)

        if "base_url" in api_params:
            api_params["api_base"] = api_params.pop("base_url")

        if tools:
            api_params["tools"] = [self._convert_tool_to_schema(tool) for tool in tools]
            api_params.setdefault("tool_choice", "auto")
            api_params["parallel_tool_calls"] = False

        if output_model is not None:
            api_params.update(_responses_output_params(output_model))

        replay_state.add_encrypted_reasoning_include(
            api_params, state_scope, native_encrypted_reasoning=native_encrypted_reasoning
        )
        add_session_affinity_header(api_params)

        http_client = self._http
        assert http_client is not None
        if http_client.sync_client is not None:
            api_params.setdefault("client", http_client.sync_client)
        if _media_probe.get():
            # A media recovery request: no SDK retries, also when the caller set
            # none (the Chat Completions bridge would use its default of 2) and
            # not through LiteLLM's ``num_retries`` alias.
            api_params["max_retries"] = 0
            api_params.pop("num_retries", None)
        if _media_probe.get() and "client" in api_params:
            api_params["client"] = _with_sdk_retries(api_params["client"], 0)

        def _make_call():
            return cast("litellm.ResponsesAPIResponse", litellm.responses(**api_params))

        # Track LLM call for debugging (visible via SIGUSR2 if nooa debug handler installed)
        with _track_llm_call(model=effective_model, endpoint=self.config.get("api_base")):
            raw_response = (
                sync_retry(_make_call, config=self._endpoint_retry_config())
                if self.retry_config
                else _make_call()
            )

        usage = _extract_usage(raw_response)
        if usage and self.token_calibration:
            _update_token_calibration(
                effective_model,
                input_messages,
                usage,
                tools=api_params.get("tools"),
                instructions=_calibration_instructions(api_params, instructions),
            )

        return self._response_from_output(
            raw_response, state_scope, usage, output_model, native_encrypted_reasoning
        )

    async def _acall_once(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Async version: Call LLM and parse response.

        Accepts public message dictionaries and LLMResponse objects. Stored turns
        are projected here; only leading system messages become the leading
        developer message.
        """
        call_config = self._prepare_call_config(kwargs)
        self._validate_request_config("input", call_config)
        effective_model = self._effective_model(call_config)
        self._validate_cache_breakpoint_model(effective_model)
        state_scope = replay_state.replay_scope(effective_model, "responses", call_config)
        native_encrypted_reasoning = replay_state.native_encrypted_reasoning_expected(
            call_config, state_scope
        )
        input_messages, instructions, openai_explicit = self._prepare_input(
            self._prepare_media_messages(messages, call_config),
            state_scope,
            effective_model,
            native_encrypted_reasoning,
            media_inputs=self._request_media_inputs(call_config),
        )

        self._validate_implemented_media(input_messages, call_config)

        api_params = {
            "model": self.model,
            "truncation": "disabled",
            **call_config,
            "input": input_messages,
        }
        if openai_explicit:
            enable_openai_explicit_cache(api_params)

        _instructions_as_developer_item(api_params, instructions)

        if "base_url" in api_params:
            api_params["api_base"] = api_params.pop("base_url")

        if tools:
            api_params["tools"] = [self._convert_tool_to_schema(tool) for tool in tools]
            api_params.setdefault("tool_choice", "auto")
            api_params["parallel_tool_calls"] = False

        if output_model is not None:
            api_params.update(_responses_output_params(output_model))

        replay_state.add_encrypted_reasoning_include(
            api_params, state_scope, native_encrypted_reasoning=native_encrypted_reasoning
        )
        add_session_affinity_header(api_params)

        http_client = self._http
        assert http_client is not None
        if http_client.async_client is not None:
            api_params.setdefault("client", http_client.async_client)
        if _media_probe.get():
            # A media recovery request: no SDK retries, also when the caller set
            # none (the Chat Completions bridge would use its default of 2) and
            # not through LiteLLM's ``num_retries`` alias.
            api_params["max_retries"] = 0
            api_params.pop("num_retries", None)
        if _media_probe.get() and "client" in api_params:
            api_params["client"] = _with_sdk_retries(api_params["client"], 0)

        async def _make_call():
            async def call_provider():
                return cast("litellm.ResponsesAPIResponse", await litellm.aresponses(**api_params))

            return await _run_async_provider_call(
                call_provider,
                request_timeout=self._http_config.request_timeout,
            )

        # Track LLM call for debugging (visible via SIGUSR2 if nooa debug handler installed)
        with _track_llm_call(model=effective_model, endpoint=self.config.get("api_base")):
            raw_response = (
                await with_retry(_make_call, config=self._endpoint_retry_config())
                if self.retry_config
                else await _make_call()
            )

        usage = _extract_usage(raw_response)
        if usage and self.token_calibration:
            _update_token_calibration(
                effective_model,
                input_messages,
                usage,
                tools=api_params.get("tools"),
                instructions=_calibration_instructions(api_params, instructions),
            )

        return self._response_from_output(
            raw_response, state_scope, usage, output_model, native_encrypted_reasoning
        )

    def _prepare_input(
        self, messages, state_scope, model, native_encrypted_reasoning=False, *, media_inputs=None
    ):
        """Choose cache markers only after canonical turn projection."""
        input_messages, instructions = self._transform_messages(
            messages, state_scope, native_encrypted_reasoning, media_inputs=media_inputs
        )
        return self._prepare_cache_boundary(
            input_messages, responses=True, model=model, instructions=instructions
        )

    def _response_from_output(
        self, raw_response, scope, usage, output_model, native_encrypted_reasoning=False
    ):
        parts = response_parts.capture_parts(
            raw_response.output, scope, native_encrypted_reasoning=native_encrypted_reasoning
        )
        response = LLMResponse(
            raw_response=raw_response,
            parts=parts,
            replay_scope=scope if any(part.native for part in parts) else None,
            usage=usage,
            finish_reason=_map_responses_finish_reason(raw_response),
            provider_finish_reason=_raw_responses_finish_reason(raw_response),
        )
        if response.refused:
            # A refusal is not JSON: return it so callers see the refusal
            # instead of a structured-output parse error.
            return response
        if response.tool_calls:
            response.finish_reason = _finish_reason_for_tool_calls(response.finish_reason)
        elif output_model:
            response.parsed = _instantiate_output_model(
                output_model, extract_and_parse_json(response.content)
            )
        return response

    @staticmethod
    def _transform_content_blocks(blocks, text_kind="input_text"):
        """Project documented public slots, preserving request-owned metadata."""
        result = copy.deepcopy(blocks)
        for block in result:
            if block.get("type") == "text":
                block["type"] = text_kind
            elif block.get("type") == "image_url":
                image = block["image_url"]
                if isinstance(image, dict):
                    if not image.get("url"):
                        raise ValueError("image_url dict has no 'url'")
                    block["image_url"] = image["url"]
                    if image.get("detail"):
                        block["detail"] = image["detail"]
                block["type"] = "input_image"
            elif block.get("type") == "file":
                file = block.get("file")
                if not isinstance(file, Mapping):
                    raise ValueError(
                        "Responses file content requires a nested 'file' mapping; "
                        "use {'type': 'file', 'file': {...}} or a native "
                        "{'type': 'input_file', ...} block."
                    )
                if not any(file.get(key) for key in ("file_data", "file_id", "file_url")):
                    raise ValueError(
                        "Responses file mapping requires file_data, file_id or file_url."
                    )
                block.pop("file")
                block.update(
                    {
                        key: value
                        for key, value in file.items()
                        if key in {"detail", "file_data", "file_id", "file_url", "filename"}
                    }
                )
                block["type"] = "input_file"
            elif block.get("type") == "input_file":
                # A MIME hint only tells the media check that a file_id is a PDF;
                # input_file has no such field, so strict endpoints reject it.
                for key in ("mime_type", "media_type", "format"):
                    block.pop(key, None)
        return result

    def _transform_messages(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        state_scope: str | None = None,
        native_encrypted_reasoning: bool = False,
        *,
        media_inputs=None,
    ) -> tuple[list[dict[str, Any] | CacheBoundary], str | None]:
        """Expand turns at dispatch; only leading system messages become instructions."""
        instructions: list[str] = []
        transformed: list[dict[str, Any] | CacheBoundary] = []
        leading_system = True
        for original in messages:
            if not isinstance(original, Mapping):
                raise TypeError("Each message must be a mapping or LLMResponse.")
            # Moving a later system message to instructions would reorder history.
            leading_system = leading_system and original.get("role") == "system"
            if isinstance(original, LLMResponse):
                transformed.extend(
                    response_parts.project_turn(
                        original,
                        state_scope,
                        native_encrypted_reasoning=native_encrypted_reasoning,
                        media_inputs=media_inputs,
                    )
                )
                continue
            if isinstance(original, CacheBoundary):
                transformed.append(original)
                continue
            msg = dict(original)
            reject_boundary_dict(msg)
            replay_state.reject_native_message(msg, state_scope)
            if isinstance(msg.get("content"), list) and any(
                not isinstance(block, dict) for block in msg["content"]
            ):
                raise TypeError("Message content blocks must be dictionaries.")
            if leading_system:
                content = msg.get("content")
                if isinstance(content, list):
                    if any(
                        block.get("type") not in {"text", "input_text"}
                        or not isinstance(block.get("text"), str)
                        for block in content
                    ):
                        raise ValueError(
                            "Leading system content requires text blocks with string text."
                        )
                    content = "".join(block["text"] for block in content)
                if content:
                    instructions.append(content)
            elif msg.get("role") == "tool":
                if not isinstance(msg.get("tool_call_id"), str):
                    raise ValueError("Tool result requires a string 'tool_call_id'.")
                content = msg.get("content", "")
                cache_control = msg.get("cache_control")
                if isinstance(content, list):
                    cache_control = next(
                        (block["cache_control"] for block in content if "cache_control" in block),
                        cache_control,
                    )
                    if any(attachment_kind(block) for block in content):
                        output = self._transform_content_blocks(content)
                    else:
                        output = [
                            wrap_responses_text("".join(block.get("text", "") for block in content))
                        ]
                else:
                    output = [wrap_responses_text(content)]
                # Same stability rationale as the input_text wrapping below --
                # a plain string here (including "") would render differently
                # than its cache-marked list form once this tool result
                # becomes history; apply_cache_policy's marker wraps a string
                # unconditionally, so this must too.
                item = {
                    "type": "function_call_output",
                    "call_id": msg["tool_call_id"],
                    "output": output,
                }
                if cache_control:
                    # This is caller-owned mutable metadata, not retained native
                    # state. Keep request mutations isolated from future sends.
                    item["cache_control"] = copy.deepcopy(cache_control)
                transformed.append(item)
            elif msg.get("role") == "assistant" and (
                msg.get("tool_calls") or msg.get("reasoning_content")
            ):
                # Public input accepts content blocks, unlike normalized Chat
                # output. Preserve those blocks directly rather than passing
                # them through the provider-response capture contract.
                reasoning = msg.get("reasoning_content")
                if reasoning is not None and not isinstance(reasoning, str):
                    raise ValueError("Assistant reasoning_content must be a string.")
                if reasoning:
                    transformed.append({"role": "assistant", "content": reasoning})
                content = msg.get("content")
                if content is not None and not isinstance(content, (str, list)):
                    raise ValueError("Assistant content must be a string or list of blocks.")
                if content:
                    content = copy.deepcopy(content)
                    if isinstance(content, list):
                        for block in content:
                            if block.get("type") == "text":
                                block["type"] = "output_text"
                    transformed.append({"role": "assistant", "content": content})
                for call in msg.get("tool_calls") or []:
                    function = call["function"]  # Shape checked by reject_native_message.
                    if not all(
                        isinstance(value, str)
                        for value in (
                            call.get("id"),
                            function.get("name"),
                            function.get("arguments"),
                        )
                    ):
                        raise ValueError("Tool call id, name and arguments must be strings.")
                    transformed.append(
                        {
                            "type": "function_call",
                            "call_id": call["id"],
                            "name": function["name"],
                            "arguments": function["arguments"],
                        }
                    )
            else:
                # Raw dictionaries are mutable caller input. We rewrite nested
                # block types here and the SDK may mutate them again; detach the
                # containers once. deepcopy shares immutable strings (including
                # encoded images). LLMResponse took the projection path above,
                # so this does not copy its retained reasoning blobs.
                item = copy.deepcopy(msg)
                if isinstance(item.get("content"), str):
                    # Always emit input_text/output_text blocks in list form so a
                    # message's wire shape is stable whether or not it happens to
                    # be the one apply_cache_policy marks with a cache breakpoint
                    # this turn. A plain string (including "") would flip to a
                    # marked block on the turn it's cached and back to a bare
                    # string the next turn, breaking the provider's
                    # stable-prefix cache match -- apply_cache_policy's marker
                    # wraps a string unconditionally, so this must too.
                    kind = "output_text" if item.get("role") == "assistant" else "input_text"
                    item["content"] = [wrap_responses_text(item["content"], kind)]
                for slot in ("content", "output"):
                    if isinstance(item.get(slot), list):
                        item[slot] = self._transform_content_blocks(
                            item[slot],
                            "output_text" if item.get("role") == "assistant" else "input_text",
                        )
                if item.get("type") == "function_call_output" and isinstance(
                    item.get("output"), str
                ):
                    # Same stability rationale as the tool-message conversion
                    # branch above -- an already-native function_call_output
                    # (not converted from a role="tool" message) took this
                    # generic path unwrapped, so it still flipped shape
                    # (including "", per apply_cache_policy's unconditional
                    # string wrap) whenever apply_cache_policy marked it.
                    item["output"] = [wrap_responses_text(item["output"])]
                transformed.append(item)
        return transformed, "\n\n".join(instructions) or None

    def _extract_text_from_output(self, response: Any) -> str:
        if hasattr(response, "output_text") and response.output_text:
            return response.output_text
        if hasattr(response, "output"):
            return replay_state.responses_output_text(response.output)
        return ""
