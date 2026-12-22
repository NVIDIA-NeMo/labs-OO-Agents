# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trace viewer API routes.

Uses otlp_store for trace storage/retrieval (OTLP JSON in SQLite).
"""

import asyncio
import json
import logging
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nooa.llm import LLMResponse, Tool

import yaml
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from . import otlp_store, sources
from .trace_models import TraceGroup

log = logging.getLogger(__name__)

router = APIRouter()

# Models config: look in cwd or env-provided path
_MODELS_CONFIG_ENV = os.environ.get("NEMO_OO_MODELS_CONFIG")
if _MODELS_CONFIG_ENV is None:
    # Deprecated: AGENT006_MODELS_CONFIG carried the internal codename into the
    # public config surface. Honored for one release; prefer NEMO_OO_MODELS_CONFIG.
    _legacy_models_config_env = os.environ.get("AGENT006_MODELS_CONFIG")
    if _legacy_models_config_env is not None:
        log.warning(
            "AGENT006_MODELS_CONFIG is deprecated and will be removed; "
            "use NEMO_OO_MODELS_CONFIG instead."
        )
        _MODELS_CONFIG_ENV = _legacy_models_config_env
MODELS_CONFIG_FILE = Path(_MODELS_CONFIG_ENV) if _MODELS_CONFIG_ENV else Path.cwd() / "models.yaml"

CUSTOM_MODELS_FILE = Path.cwd() / "custom_models.json"

# Log requests that take longer than this threshold (ms).
_SLOW_REQUEST_MS = 200


def _log_timing(operation: str, elapsed_ms: float, details: str = ""):
    if elapsed_ms >= _SLOW_REQUEST_MS:
        log.warning("[slow] %s  %.0fms  %s", operation, elapsed_ms, details)
    else:
        log.info("%s  %.0fms  %s", operation, elapsed_ms, details)


# ============================================================================
# Playground Models and Configuration
# ============================================================================


class InferenceRequest(BaseModel):
    """Request model for LLM inference."""

    messages: list[dict[str, Any]]
    model: str
    temperature: float = 0.7
    max_tokens: int = 4096


class CustomModel(BaseModel):
    """Custom model configuration."""

    name: str
    model_id: str
    endpoint: str | None = None
    api_key_env: str | None = None


def load_models_config() -> dict:
    """Load models configuration from YAML file."""
    if MODELS_CONFIG_FILE.exists():
        with open(MODELS_CONFIG_FILE, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def get_builtin_models() -> list[dict]:
    """Get built-in models from config."""
    config = load_models_config()
    models = []

    for model_id, model_info in config.get("models", {}).items():
        models.append(
            {
                "id": model_id,
                "name": model_info.get("name", model_id),
                "provider": model_info.get("provider", "unknown"),
                "endpoint": model_info.get("endpoint"),
                "api_key_env": model_info.get("api_key_env"),
            }
        )

    return models


def get_known_api_key_patterns() -> list[str]:
    """Get known API key patterns from config."""
    config = load_models_config()
    api_keys = set()

    for model_info in config.get("models", {}).values():
        if model_info.get("api_key_env"):
            api_keys.add(model_info["api_key_env"])

    api_keys.update(
        [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "NVIDIA_API_KEY",
            "GOOGLE_API_KEY",
            "AZURE_OPENAI_API_KEY",
            "TOGETHER_API_KEY",
            "GROQ_API_KEY",
            "MISTRAL_API_KEY",
            "COHERE_API_KEY",
        ]
    )

    return sorted(api_keys)


# ============================================================================
# Playground Helper Functions
# ============================================================================


def load_custom_models() -> list[dict]:
    """Load custom models from file."""
    if CUSTOM_MODELS_FILE.exists():
        with open(CUSTOM_MODELS_FILE, encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return [model for model in data if isinstance(model, dict)]
    return []


def save_custom_models(models: list[dict]):
    """Save custom models to file."""
    with open(CUSTOM_MODELS_FILE, "w", encoding="utf-8") as f:
        json.dump(models, f, indent=2)


def _normalize_model_pair(model: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """Return a normalized ``(endpoint, api_key_env)`` pair from model config."""
    endpoint = model.get("endpoint")
    api_key_env = model.get("api_key_env")
    return (
        endpoint.strip() if isinstance(endpoint, str) and endpoint.strip() else None,
        api_key_env.strip() if isinstance(api_key_env, str) and api_key_env.strip() else None,
    )


def _trusted_playground_pairs() -> set[tuple[str | None, str | None]]:
    """Pairs declared by the server-side models file are trusted for playground use.

    Custom models are browser-controlled state. They may alias a pair already
    approved by the local operator in ``models.yaml`` or use provider defaults,
    but they must not invent a destination or env-var name.
    """
    pairs: set[tuple[str | None, str | None]] = {(None, None)}
    config = load_models_config()
    for model_info in config.get("models", {}).values():
        if isinstance(model_info, Mapping):
            pairs.add(_normalize_model_pair(model_info))
    return pairs


def _sanitize_custom_model(model: Mapping[str, Any]) -> dict[str, Any]:
    """Drop untrusted endpoint/key pairs from persisted browser-controlled models."""
    sanitized = dict(model)
    pair = _normalize_model_pair(model)
    if pair not in _trusted_playground_pairs():
        log.warning(
            "Ignoring untrusted playground model endpoint/api_key_env pair for model %r.",
            model.get("model_id"),
        )
        sanitized["endpoint"] = None
        sanitized["api_key_env"] = None
    else:
        sanitized["endpoint"], sanitized["api_key_env"] = pair
    return sanitized


def _validate_custom_model_pair(model: Mapping[str, Any]) -> None:
    pair = _normalize_model_pair(model)
    if pair not in _trusted_playground_pairs():
        raise HTTPException(
            status_code=400,
            detail=(
                "Custom models may only use endpoint/api_key_env pairs already declared "
                "in the server-side models config."
            ),
        )


# ============================================================================
# Trace API Endpoints (backed by otlp_store)
# ============================================================================


@router.get("/api/version")
async def get_version():
    """Get API version information."""
    return {
        "version": "3.0.0",
        "api_format": "otlp",
        "description": "OTLP JSON trace storage",
    }


class PaginatedTraceResponse(BaseModel):
    """Paginated response for trace groups."""

    traces: list[TraceGroup]
    total: int
    page: int
    limit: int
    has_more: bool


_TRACE_SORT_KEYS: dict[str, str] = {
    "name": "name",
    "event_count": "event_count",
    "size": "size",
    "modified": "modified",
}


@router.get("/api/traces")
def list_traces(
    page: int = 1,
    limit: int = 100,
    search: str | None = None,
    experiment: str | None = None,
    batch_id: str | None = None,
    sort_by: str | None = None,
    sort_dir: str = "desc",
) -> PaginatedTraceResponse:
    """List trace sessions with pagination."""
    overall_start = time.time()
    try:
        limit = max(1, min(limit, 500))
        page = max(1, page)

        sessions = sources.list_sessions(experiment=experiment, batch_id=batch_id)
        sizes = otlp_store.get_session_sizes()

        groups = [
            TraceGroup(
                id=s["id"],
                name=s["name"],
                modified=s["modified"],
                size=sizes.get(s["id"], 0),
                event_count=s["span_count"] or 0,
                batch_id=s.get("batch_id"),
            )
            for s in sessions
        ]

        sort_field = _TRACE_SORT_KEYS.get(sort_by or "", "modified")
        reverse = sort_dir != "asc"

        def _sort_key(g: TraceGroup):
            val = getattr(g, sort_field)
            if sort_field == "modified":
                try:
                    return float(val)
                except (TypeError, ValueError):
                    return 0.0
            if isinstance(val, (int, float)):
                return val
            return str(val).lower()

        groups.sort(key=_sort_key, reverse=reverse)

        if search:
            search_lower = search.lower()
            groups = [g for g in groups if search_lower in g.name.lower()]

        total = len(groups)
        start_idx = (page - 1) * limit
        end_idx = start_idx + limit
        paginated = groups[start_idx:end_idx]

        _log_timing(
            "/api/traces TOTAL",
            (time.time() - overall_start) * 1000,
            f"{len(paginated)}/{total} groups (page {page})",
        )
        return PaginatedTraceResponse(
            traces=paginated,
            total=total,
            page=page,
            limit=limit,
            has_more=end_idx < total,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error listing traces: {str(e)}") from e


@router.delete("/api/traces/{session_id:path}", status_code=204)
def delete_trace(session_id: str):
    """Delete a single trace (session) and its spans and annotations."""
    deleted = otlp_store.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Trace not found: {session_id}")


@router.delete("/api/traces", status_code=200)
def delete_all_traces(confirm: bool = False, batch_id: str | None = None):
    """Delete traces. Use ?batch_id=X to delete a batch, or ?confirm=true to delete all."""
    if batch_id:
        count = otlp_store.delete_sessions_by_batch(batch_id)
        return {"deleted": count, "batch_id": batch_id}
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="Must pass confirm=true to delete all traces (e.g. DELETE /api/traces?confirm=true)",
        )
    stats = otlp_store.delete_all_sessions()
    return {"deleted": stats}


@router.get("/api/experiments")
def list_experiments_api() -> list[str]:
    """List known experiment names."""
    return sources.list_experiments()


@router.get("/api/trace-count")
def get_trace_count(session_id: str) -> dict:
    """Get span count for a specific session."""
    try:
        sources.ensure_session(session_id)
        summary = otlp_store.get_session_summary(session_id)
        if summary is not None:
            return {"path": session_id, "event_count": summary["span_count"]}
        raise FileNotFoundError(session_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}") from e


@router.get("/api/trace")
def get_trace(session_id: str, limit: int | None = None, offset: int = 0) -> dict:
    """Load a specific session's OTLP spans."""
    overall_start = time.time()
    try:
        sources.ensure_session(session_id)
        spans = otlp_store.get_session_spans(session_id)
        total_count = len(spans)

        if limit is not None:
            spans = spans[offset : offset + limit]
            has_more = offset + limit < total_count
        else:
            has_more = False

        result = {
            "format": "otlp",
            "path": session_id,
            "events": spans,
            "total_count": total_count,
            "has_more": has_more,
        }

        _log_timing(
            "/api/trace TOTAL",
            (time.time() - overall_start) * 1000,
            f"session={session_id}, returned={len(spans)}/{total_count}",
        )
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}") from e
    except (sources.SourceConflictError, sources.SourceUnavailableError):
        raise  # Mapped to client-safe 409/502 responses by the application handlers.
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error loading session: {str(e)}") from e


# MIME types the media endpoint serves inline. Everything else (SVG, HTML,
# unknown) is served as an octet-stream download so an agent-produced blob can
# never run script in the viewer's origin.
_INLINE_MEDIA_TYPES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/webp",
        "application/pdf",
        "audio/wav",
        "audio/x-wav",
        "audio/mpeg",
        "audio/mp4",
        "audio/ogg",
        "audio/webm",
        "audio/flac",
        "video/mp4",
        "video/webm",
        "video/ogg",
    }
)


@router.get("/api/trace/media")
def get_trace_media(session_id: str, hash: str, request: Request) -> Response:
    """Serve one ``show()`` media block of a session as raw bytes.

    LLM spans reference media by block hash (``media_ref_url``) rather than
    inlining data URLs, so ``/api/trace`` stays small. Responses are sent
    Media may sit behind viewer auth, so the browser must ask again each time
    (``private, no-cache``): the auth check runs on every load. A block is
    addressed by its hash, so the hash is its ETag and an unchanged block costs
    a ``304 Not Modified`` with no body.
    """
    from nooa.tracing._media_parts import describe_media_block, media_bytes

    try:
        sources.ensure_session(session_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}") from e
    etag = f'"{hash}"'
    raw = otlp_store.get_media_block(session_id, hash)
    if raw is None:
        raise HTTPException(status_code=404, detail="Media block not found in this session")
    desc = describe_media_block(otlp_store._resolve_image(raw))
    data = media_bytes(desc) if desc is not None else None
    if desc is None or data is None:
        raise HTTPException(status_code=404, detail="Block is not inline media")
    mime = desc.get("mime_type") or ""
    headers = {
        "X-Content-Type-Options": "nosniff",
        # Revalidate every load so viewer auth always runs; the hash is the ETag.
        "Cache-Control": "private, no-cache",
        "ETag": etag,
    }
    if etag in [tag.strip() for tag in request.headers.get("if-none-match", "").split(",")]:
        return Response(status_code=304, headers=headers)
    if mime not in _INLINE_MEDIA_TYPES:
        mime = "application/octet-stream"
        headers["Content-Disposition"] = "attachment"
    if mime != "application/pdf":
        # The browser's PDF viewer does not run under a sandbox CSP.
        headers["Content-Security-Policy"] = "default-src 'none'; sandbox"
    return Response(content=data, media_type=mime, headers=headers)


@router.get("/api/trace/export")
async def export_trace(session_id: str):
    """Export a trace as a downloadable .jsonl file (OTLP format + annotations)."""
    try:
        await asyncio.to_thread(sources.ensure_session, session_id)
        bodies = otlp_store.export_session_otlp(session_id)
        annotations = otlp_store.list_annotations(session_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e

    def generate():
        for body in bodies:
            yield json.dumps(body, separators=(",", ":")) + "\n"
        if annotations:
            yield json.dumps({"annotations": annotations}, separators=(",", ":")) + "\n"

    safe_name = (
        session_id.replace("/", "_")
        .replace("\\", "_")
        .replace('"', "_")
        .replace("\r", "")
        .replace("\n", "")
    )
    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.jsonl"'},
    )


@router.get("/api/trace/resource")
def get_trace_resource(session_id: str) -> dict:
    """Get OTLP resource attributes for a session."""
    try:
        sources.ensure_session(session_id)
        resource = otlp_store.get_session_resource(session_id)
        return resource
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}") from e


@router.get("/api/experiment/{experiment_id}/traces")
def get_experiment_traces(experiment_id: str) -> dict:
    """Return all spans for all sessions in an experiment, grouped by session."""
    sessions = otlp_store.list_sessions(experiment=experiment_id)
    if not sessions:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")

    result_sessions = []
    for s in sessions:
        spans = otlp_store.get_session_spans(s["id"])
        result_sessions.append(
            {
                "session_id": s["id"],
                "span_count": s["span_count"],
                "spans": spans,
            }
        )

    return {
        "experiment": experiment_id,
        "sessions": result_sessions,
    }


@router.get("/api/config")
def get_config() -> dict:
    """Get current configuration."""
    stats = otlp_store.get_stats()
    return {
        "provider": "otlp_sqlite",
        "db_path": str(otlp_store.DB_PATH),
        "experiments": otlp_store.list_experiments(),
        "stats": stats,
    }


@router.get("/api/provider/status")
def get_provider_status() -> dict[str, Any]:
    """Get current provider status."""
    stats = otlp_store.get_stats()
    return {
        "provider_type": "otlp_sqlite",
        "sources": ["otlp", *sources.configured_sources()],
        "db_path": str(otlp_store.DB_PATH),
        "stats": stats,
    }


@router.get("/api/config/discovered")
def get_discovered_directories():
    """Get store info (legacy compat endpoint)."""
    return {
        "db_path": str(otlp_store.DB_PATH),
        "experiments": otlp_store.list_experiments(),
    }


# ============================================================================
# Playground API Endpoints
# ============================================================================


@router.get("/api/playground/models")
def get_playground_models():
    """Get available models for playground."""
    known_keys = get_known_api_key_patterns()
    available_keys = [key for key in known_keys if os.environ.get(key)]

    custom_models = [_sanitize_custom_model(model) for model in load_custom_models()]
    builtin_models = get_builtin_models()

    return {
        "builtin": builtin_models,
        "custom": custom_models,
        "available_api_keys": available_keys,
    }


@router.post("/api/playground/models")
def add_custom_model(model: CustomModel):
    """Add a custom model configuration."""
    models = load_custom_models()

    _validate_custom_model_pair(model.model_dump())

    if any(m["model_id"] == model.model_id for m in models):
        raise HTTPException(status_code=400, detail="Model with this ID already exists")

    models.append(_sanitize_custom_model(model.model_dump()))
    save_custom_models(models)

    return {"status": "success", "message": f"Model '{model.name}' added"}


@router.delete("/api/playground/models/{model_id:path}")
def delete_custom_model(model_id: str):
    """Delete a custom model configuration."""
    models = load_custom_models()

    original_count = len(models)
    models = [m for m in models if m["model_id"] != model_id]

    if len(models) == original_count:
        raise HTTPException(status_code=404, detail="Model not found")

    save_custom_models(models)

    return {"status": "success", "message": "Model deleted"}


def get_model_config(model_id: str) -> dict | None:
    """Look up model configuration by ID."""
    config = load_models_config()
    if model_id in config.get("models", {}):
        model_info = config["models"][model_id]
        return {
            "endpoint": model_info.get("endpoint"),
            "api_key_env": model_info.get("api_key_env"),
        }

    custom_models = load_custom_models()
    for model in custom_models:
        if model.get("model_id") == model_id:
            model = _sanitize_custom_model(model)
            return {
                "endpoint": model.get("endpoint"),
                "api_key_env": model.get("api_key_env"),
            }

    return None


DEFAULT_SANDBOX_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "execute_python",
            "description": "Execute Python code and return the result",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Python code to execute",
                    }
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "return_result",
            "description": "Return the final result to the user",
            "parameters": {
                "type": "object",
                "properties": {
                    "result": {
                        "type": "string",
                        "description": "The result to return",
                    }
                },
                "required": ["result"],
            },
        },
    },
]


def normalize_messages_for_api(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transform messages to the format expected by OpenAI/litellm API."""
    normalized = []
    for msg in messages:
        new_msg = {"role": msg.get("role", "user")}

        content = msg.get("content")
        if content is not None:
            new_msg["content"] = content
        elif msg.get("role") == "assistant" and msg.get("tool_calls"):
            new_msg["content"] = None

        if msg.get("tool_calls") and msg.get("role") == "assistant":
            api_tool_calls = []
            for tc in msg["tool_calls"]:
                if "function" in tc and "type" in tc:
                    api_tool_calls.append(tc)
                else:
                    args = tc.get("arguments", {})
                    if isinstance(args, dict):
                        args_str = json.dumps(args)
                    else:
                        args_str = str(args)

                    api_tool_calls.append(
                        {
                            "id": tc.get("id", f"call_{len(api_tool_calls)}"),
                            "type": "function",
                            "function": {
                                "name": tc.get("name", "unknown"),
                                "arguments": args_str,
                            },
                        }
                    )
            new_msg["tool_calls"] = api_tool_calls

        if msg.get("tool_call_id"):
            new_msg["tool_call_id"] = msg["tool_call_id"]

        normalized.append(new_msg)

    return normalized


def _sandbox_tool(spec: Mapping[str, Any]) -> "Tool":
    """A ``nooa.llm.Tool`` for one of the string-argument tools above."""
    from pydantic import Field, create_model

    from nooa.llm import Tool

    function = spec["function"]
    properties = function["parameters"]["properties"]
    fields: dict[str, Any] = {
        name: (str, Field(description=prop.get("description", "")))
        for name, prop in properties.items()
    }
    return Tool(
        name=function["name"],
        description=function["description"],
        parameters_model=create_model(f"{function['name']}_args", **fields),
    )


#: Each media block type the playground replays, and the key of the node holding its URL.
_MEDIA_URL_KEYS = {
    "image_url": "url",
    "input_audio": "data",
    "video_url": "url",
    "file": "file_data",
}


def _check_media_url(url: Any, kind: str, *, raw_base64: bool = False) -> None:
    """Refuse a media URL the playground won't fetch: only base64 ``data:`` URLs and http(s) links.

    ``raw_base64``: a bare base64 payload is also allowed (``input_audio`` data).
    """
    import base64
    import binascii

    if not isinstance(url, str) or not url:
        raise HTTPException(status_code=400, detail=f"A {kind} block needs a URL")
    if url[:5].lower() == "data:":
        header, comma, payload = url.partition(",")
        if not (comma and header.lower().endswith(";base64")):
            raise HTTPException(status_code=400, detail=f"A {kind} data URL must be base64")
    elif url.split(":", 1)[0].lower() in {"http", "https"}:
        return
    elif raw_base64:
        payload = url
    else:
        raise HTTPException(status_code=400, detail=f"A {kind} URL must be a data: or http(s) URL")
    try:
        base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"A {kind} data URL has bad base64") from e


def _media_of(block: Mapping[str, Any]) -> Any:
    """The ``nooa.media`` object of a media block, as stored history turns it back.

    The URL is checked first; the block's other keys (an image's ``detail``,
    the ``format`` type hint) are kept as for a stored block.
    """
    from nooa.runtime.media_capture import content_block_to_media

    kind = str(block.get("type"))
    node = block.get(kind)
    url = node.get(_MEDIA_URL_KEYS[kind]) if isinstance(node, Mapping) else node
    _check_media_url(url, kind, raw_base64=kind == "input_audio")
    media = content_block_to_media(dict(block))
    if isinstance(media, str):
        raise HTTPException(
            status_code=400, detail=f"The playground can't replay this {kind} block"
        )
    return media


def _content_of(content: Any) -> str | tuple[Any, ...]:
    """A chat message's content as input: its text, or text and media in order.

    ``content`` is a string or a list of ``text`` and media blocks
    (``image_url``, ``input_audio``, ``video_url``, ``file``); content with
    only text comes back as one string.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[Any] = []
    for block in content:
        kind = block.get("type") if isinstance(block, Mapping) else type(block).__name__
        if kind == "text":
            parts.append(str(block.get("text", "")))
        elif kind in _MEDIA_URL_KEYS:
            parts.append(_media_of(block))
        else:
            raise HTTPException(
                status_code=400,
                detail=f"The playground replays text and media blocks, not {kind!r}",
            )
    if all(isinstance(part, str) for part in parts):
        return "".join(parts)
    return tuple(parts)


def _text_of(content: Any, role: str) -> str:
    """The text of a system or assistant message, which can't carry media."""
    text = _content_of(content)
    if not isinstance(text, str):
        raise HTTPException(
            status_code=400,
            detail=f"The playground replays media in user and tool messages only, not in a {role} message",
        )
    return text


def messages_to_turns(messages: list[dict[str, Any]]) -> tuple[Any, ...]:
    """Turn chat messages (as ``normalize_messages_for_api`` returns them) into request turns."""
    from nooa.llm import Instructions, Output, Reasoning, Text, ToolCall, ToolResult

    turns: list[Any] = []
    for message in messages:
        role = message.get("role")
        if role in {"system", "developer"}:
            turns.append(Instructions(text=_text_of(message.get("content"), role)))
        elif role == "assistant":
            parts: list[Any] = []
            if message.get("reasoning_content"):
                parts.append(Reasoning(text=str(message["reasoning_content"])))
            if text := _text_of(message.get("content"), role):
                parts.append(Text(text=text))
            for call in message.get("tool_calls") or []:
                function = call["function"]
                parts.append(
                    ToolCall(id=call["id"], name=function["name"], arguments=function["arguments"])
                )
            turns.append(Output(parts=tuple(parts) or (Text(text=""),)))
        elif role == "tool":
            result = ToolResult(
                tool_call_id=message["tool_call_id"], content=_content_of(message.get("content"))
            )
            _add_input(turns, result)
        else:
            content = _content_of(message.get("content"))
            for part in (content,) if isinstance(content, str) else content:
                _add_input(turns, part)
    return tuple(turns)


def _add_input(turns: list[Any], part: Any) -> None:
    """Append ``part`` as input: consecutive tool and user messages form one ``Input``.

    That is what they are in a chat request: the results of an assistant
    turn's calls and the user message after them all go back together.
    """
    from nooa.llm import Input

    if turns and isinstance(turns[-1], Input):
        turns[-1] = Input(parts=(*turns[-1].parts, part))
    else:
        turns.append(Input(parts=(part,)))


def _playground_entry(request: InferenceRequest) -> dict[str, Any]:
    """The ``litellm-chat`` model entry the playground calls ``request.model`` with.

    The playground therefore needs LiteLLM installed: ``uv add 'nooa[litellm]'``.

    A model configured for the viewer (or added as a custom model) brings
    its endpoint, sent as an OpenAI-compatible one, and its key variable.
    Custom models are partly untrusted: only a key variable the viewer's own
    config names may be read.
    """
    entry: dict[str, Any] = {
        "adapter": "litellm-chat",
        "model": request.model,
        "temperature": request.temperature,
        # Everything litellm-chat can send; the endpoint decides whether it
        # takes the media: a refusal comes back as the provider's error,
        # shown in the playground.
        "capabilities": {
            "tools": True,
            "media_input": {
                "image/*": {"inline": True, "url": True},
                "video/*": {"inline": True, "url": True},
                "audio/wav": {"inline": True, "url": False},
                "audio/mpeg": {"inline": True, "url": False},
                "application/pdf": {"inline": True, "url": False},
            },
        },
    }
    model_config = get_model_config(request.model)
    if not model_config:
        return entry
    if endpoint := model_config.get("endpoint"):
        entry["api_base"] = endpoint
        if not request.model.startswith("openai/"):
            entry["model"] = f"openai/{request.model}"
    api_key_env = model_config.get("api_key_env")
    if api_key_env:
        if api_key_env in get_known_api_key_patterns():
            entry["api_key_env"] = api_key_env
        else:
            log.warning(
                "Model %r requested api_key_env %r, which is not a key the viewer config names.",
                request.model,
                api_key_env,
            )
    return entry


def response_to_message(response: "LLMResponse") -> dict[str, Any]:
    """The assistant chat message the playground shows for ``response``.

    The shared projection of a model turn; a key it leaves out (no text, no
    calls, no reasoning) comes back as None, as the playground page expects.
    """
    from nooa.runtime.request_view import output_message

    message = output_message(response.output)
    return {
        "role": "assistant",
        "content": message.get("content") or None,
        "tool_calls": message.get("tool_calls"),
        "reasoning_content": message.get("reasoning_content"),
    }


@router.post("/api/playground/inference")
async def run_inference(request: InferenceRequest):
    """Run LLM inference with the specified model and messages."""
    from nooa.llm import LLMRequest, load_llm

    try:
        normalized_messages = normalize_messages_for_api(request.messages)

        tools: list[Any] = []
        has_tool_calls = any(
            msg.get("tool_calls") for msg in normalized_messages if isinstance(msg, dict)
        )
        if has_tool_calls:
            specs = list(DEFAULT_SANDBOX_TOOLS)
            if any(
                call["function"]["name"] == "python_cell"
                for message in normalized_messages
                for call in message.get("tool_calls", [])
            ):
                specs.append(
                    {
                        "type": "function",
                        "function": {**DEFAULT_SANDBOX_TOOLS[0]["function"], "name": "python_cell"},
                    }
                )
            tools = [_sandbox_tool(spec) for spec in specs]

        llm = load_llm(
            request.model,
            config={request.model: _playground_entry(request)},
            max_output_tokens=request.max_tokens,
        )
        response = await llm.acall(
            LLMRequest(turns=messages_to_turns(normalized_messages), tools=tuple(tools))
        )
        usage = response.usage
        return {
            "status": "success",
            "response": response_to_message(response),
            "usage": {
                "prompt_tokens": usage.input_tokens if usage is not None else None,
                "completion_tokens": usage.output_tokens if usage is not None else None,
                # Unknown (None) unless the provider reported both counts.
                "total_tokens": (
                    usage.input_tokens + usage.output_tokens
                    if usage is not None
                    and usage.input_tokens is not None
                    and usage.output_tokens is not None
                    else None
                ),
            },
            "model": response.model_name,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}") from e
