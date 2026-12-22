# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model listings and published model facts, read without any model call.

``discover`` reads an endpoint's model listing (``GET /models``),
``catalogue`` the public OpenRouter catalogue, and ``server_details`` the
facts published about one selected model (its listing record, the
OpenRouter catalogue for the OpenRouter API, and on request a LiteLLM
proxy's model-group details). ``model_facts`` turns those records into the
``ModelFacts`` a plugin reads. ``match_models`` and ``fuzzy_match_models``
suggest listed ids for a typed one; the user confirms the choice.

Every download is GET-only, limited in time, size and entries, with
redirects off, and no API key appears in a returned value. Nothing here
goes through a provider SDK; listing
facts are descriptions, never proof that a feature works (the plugin's
checks find that out).
"""

from __future__ import annotations

import asyncio
import difflib
import json
import math
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx

from nooa.llm.connect._types import ModelFacts

__all__ = [
    "CATALOGUE_URL",
    "MEDIA_KINDS",
    "PROVIDERS",
    "Discovery",
    "DiscoveryError",
    "bound_context_window",
    "catalogue",
    "discover",
    "fuzzy_match_models",
    "match_models",
    "media_kinds",
    "model_facts",
    "normalize_endpoint",
    "server_details",
    "validate_models_url",
]

CATALOGUE_URL = "https://openrouter.ai/api/v1/models"
"""The public OpenRouter catalogue; read without an API key."""
OPENROUTER_API = "https://openrouter.ai/api/v1"
_CATALOGUE_OUTPUTS = "text,decisions"
MEDIA_KINDS = ("image", "pdf", "audio", "video")
"""The media input kinds a listing can advertise, in display order."""
ListingStyle = Literal["openai", "anthropic"]
"""How a listing is authenticated and paged: bearer key, or Anthropic's headers and pages."""

_MAX_BYTES = 5 * 1024 * 1024
_MAX_ENTRIES = 5000
_MAX_PAGES = 50
_EFFORTS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class ProviderPreset:
    """Default connection settings for a well-known provider.

    ``adapter`` is the adapter Connect tries first for this provider; its
    row in the adapter table says how the model listing is read. Frontends
    offer presets as starting points; the list of models is always read
    from the provider.
    """

    label: str
    base_url: str
    adapter: str
    api_key_env: str


PROVIDERS: dict[str, ProviderPreset] = {
    "nvidia": ProviderPreset(
        "NVIDIA (build.nvidia.com)",
        "https://integrate.api.nvidia.com/v1",
        "openai-chat",
        "NVIDIA_API_KEY",
    ),
    "hub": ProviderPreset(
        "NVIDIA Inference Hub (inference-api.nvidia.com)",
        "https://inference-api.nvidia.com/v1",
        "openai-chat",
        "NVIDIA_INFERENCE_API_KEY",
    ),
    "openai": ProviderPreset(
        "OpenAI", "https://api.openai.com/v1", "openai-responses", "OPENAI_API_KEY"
    ),
    "anthropic": ProviderPreset(
        "Anthropic",
        "https://api.anthropic.com",
        "anthropic-messages",
        "ANTHROPIC_API_KEY",
    ),
    "google": ProviderPreset(
        "Google (Gemini)",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "openai-chat",
        "GEMINI_API_KEY",
    ),
    "openrouter": ProviderPreset("OpenRouter", OPENROUTER_API, "openai-chat", "OPENROUTER_API_KEY"),
}


@dataclass(frozen=True)
class Discovery:
    """What ``discover`` found: the models an endpoint lists.

    Being listed does not mean a model works with a given adapter.
    ``base_url`` is the address requests go to; when the user gave a server
    root and only ``/v1/models`` answered, it ends in ``/v1``. ``models_url``
    is the URL the listing was read from and ``request_count`` the GETs made.
    """

    base_url: str
    models: tuple[dict[str, Any], ...]
    models_url: str | None = None
    request_count: int = 0


class DiscoveryError(ValueError):
    """The listing failed; the message holds no provider text and no secret.

    ``status_code`` is the HTTP status if there was one (a frontend can offer
    a new key on 401 or 403); ``request_count`` counts the GETs made.
    """

    def __init__(
        self, message: str, *, status_code: int | None = None, request_count: int = 0
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.request_count = request_count


@dataclass(frozen=True)
class ModelDetails:
    """Published facts about one model, from ``server_details``.

    ``model`` holds the accepted facts (always with ``id``); they are
    descriptions, not settings. ``records`` says where each fact came from
    (source URL, schema, field paths), ``notices`` holds messages for the
    user and ``requests`` counts the GETs this call made. ``catalogue_model``
    is the OpenRouter record picked for extra facts, if any. No metadata is
    a normal result, not a failure.
    """

    model_id: str
    model: dict[str, Any]
    records: tuple[dict[str, Any], ...] = ()
    notices: tuple[str, ...] = ()
    requests: int = 0
    catalogue_model: dict[str, Any] | None = None


# ---- validation ----


def token_limit(value: Any) -> int | None:
    """``value`` as a positive int token limit, or ``None``.

    Whole-number floats (``8192.0``) count; booleans, fractions, infinity,
    zero and negatives don't.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        return None
    return int(value) if value > 0 else None


def _safe_string(value: Any, maximum: int = 500) -> bool:
    return (
        isinstance(value, str)
        and bool(value.strip())
        and len(value) <= maximum
        and not any(ord(c) < 32 for c in value)
    )


def _text(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) <= 4096
        and not any(ord(c) < 32 and c not in "\n\t" for c in value)
    )


def _string_list(value: Any) -> bool:
    return (
        isinstance(value, list) and len(value) <= 100 and all(_safe_string(v, 200) for v in value)
    )


def scrub(value: Any, *secrets: str | None) -> Any:
    """``value`` with every secret replaced by ``[redacted]`` (dict keys too).

    Longer secrets go first, so a secret that starts another can't leave
    the longer one's tail behind.
    """
    found = sorted({s for s in secrets if isinstance(s, str) and s}, key=len, reverse=True)
    if not found:
        return value

    def walk(item: Any) -> Any:
        if isinstance(item, str):
            for secret in found:
                item = item.replace(secret, "[redacted]")
            return item
        if isinstance(item, dict):
            return {walk(k): walk(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [walk(v) for v in item]
        return item

    return walk(value)


# ---- media and reasoning fields of one record ----


def media_fields(record: Any) -> dict[str, Any]:
    """The known media fields of one listing record, validated.

    At most ``architecture.input_modalities``, ``input_modalities`` and the
    ``capabilities.image_input``/``pdf_input`` support flags (Anthropic's
    Models API); nested values are not searched.
    """
    if not isinstance(record, dict):
        return {}
    result: dict[str, Any] = {}
    architecture = record.get("architecture")
    if isinstance(architecture, dict) and _string_list(architecture.get("input_modalities")):
        result["architecture"] = {"input_modalities": list(architecture["input_modalities"])}
    if _string_list(record.get("input_modalities")):
        result["input_modalities"] = list(record["input_modalities"])
    capabilities = record.get("capabilities")
    if isinstance(capabilities, dict):
        flags = {}
        for key in ("image_input", "pdf_input"):
            flag = capabilities.get(key)
            if isinstance(flag, dict) and isinstance(flag.get("supported"), bool):
                flags[key] = {"supported": flag["supported"]}
        if flags:
            result["capabilities"] = flags
    return result


def media_kinds(record: Any) -> tuple[str, ...] | None:
    """The media input kinds a record advertises, or ``None`` when it says nothing.

    Kinds come from the modality lists and the image/PDF support flags (a
    ``False`` flag removes its kind). A generic ``file`` modality does not
    count as PDF.
    """
    facts = media_fields(record)
    lists = [
        values
        for values in (
            facts.get("architecture", {}).get("input_modalities"),
            facts.get("input_modalities"),
        )
        if values is not None
    ]
    flags = facts.get("capabilities", {})
    if not lists and not flags:
        return None
    kinds = {kind for kind in MEDIA_KINDS if any(kind in values for values in lists)}
    for kind, key in (("image", "image_input"), ("pdf", "pdf_input")):
        if key in flags:
            if flags[key]["supported"]:
                kinds.add(kind)
            else:
                kinds.discard(kind)
    return tuple(kind for kind in MEDIA_KINDS if kind in kinds)


def reasoning_fields(record: Any) -> dict[str, Any]:
    """The reasoning fields of one Anthropic Models API record, as ``supported`` flags.

    Only ``capabilities.thinking`` (with ``types`` and ``between_tools``),
    ``capabilities.effort`` and ``capabilities.structured_outputs`` are kept.
    A missing field, an empty one and ``supported: false`` stay apart.
    """
    capabilities = record.get("capabilities") if isinstance(record, dict) else None
    if not isinstance(capabilities, dict):
        return {}
    result: dict[str, Any] = {}
    for key, children in (
        ("thinking", ("enabled", "adaptive", "disabled")),
        ("effort", _EFFORTS),
    ):
        raw = capabilities.get(key)
        if not isinstance(raw, dict):
            continue
        clean: dict[str, Any] = {}
        if isinstance(raw.get("supported"), bool):
            clean["supported"] = raw["supported"]
        container = raw.get("types") if key == "thinking" else raw
        modes = {}
        if isinstance(container, dict):
            for name in children:
                support = container.get(name)
                if isinstance(support, dict) and isinstance(support.get("supported"), bool):
                    modes[name] = {"supported": support["supported"]}
        if key == "thinking":
            if isinstance(raw.get("types"), dict):
                clean["types"] = modes
            between = raw.get("between_tools")
            if isinstance(between, dict) and isinstance(between.get("supported"), bool):
                clean["between_tools"] = {"supported": between["supported"]}
        else:
            clean.update(modes)
        result[key] = clean
    structured = capabilities.get("structured_outputs")
    if isinstance(structured, dict) and isinstance(structured.get("supported"), bool):
        result["structured_outputs"] = {"supported": structured["supported"]}
    return result


def listing_facts(item: Mapping[str, Any]) -> dict[str, Any]:
    """The known, validated fields of one listing record; everything else is dropped."""
    result: dict[str, Any] = {"id": item["id"]}
    for name in ("context_window", "context_length", "max_input_tokens", "max_output_tokens"):
        if token_limit(item.get(name)) is not None:
            result[name] = token_limit(item[name])
    for name in ("name", "display_name", "description", "client_type", "model_type"):
        if _text(item.get(name)):
            result[name] = item[name]
    for name in (
        "input_modalities",
        "output_modalities",
        "supported_interfaces",
        "supported_parameters",
        "supported_reasoning_efforts",
    ):
        if _string_list(item.get(name)):
            result[name] = list(item[name])
    architecture = item.get("architecture")
    if isinstance(architecture, dict):
        hints = {
            key: list(architecture[key])
            for key in ("input_modalities", "output_modalities")
            if _string_list(architecture.get(key))
        }
        if hints:
            result["architecture"] = hints
    media = media_fields(item)
    media_architecture = media.pop("architecture", {})
    result.update(media)
    if media_architecture:
        result.setdefault("architecture", {}).update(media_architecture)
    reasoning = reasoning_fields(item)
    if reasoning:
        result.setdefault("capabilities", {}).update(reasoning)
    return result


def openrouter_facts(item: Any) -> dict[str, Any]:
    """The known, validated fields of one OpenRouter catalogue record.

    Keeps the id, name, description, context length, the top provider's
    limits, supported parameters, media inputs, output modalities,
    reasoning efforts, the default ``max_tokens`` and prompt/completion
    prices. Raises ValueError for a record without a valid string ``id``.
    """
    if not isinstance(item, dict) or not _safe_string(item.get("id")):
        raise ValueError("Catalogue models must have a valid non-empty string id")
    result: dict[str, Any] = {"id": item["id"]}
    for key in ("name", "description"):
        if _text(item.get(key)):
            result[key] = item[key]
    if token_limit(item.get("context_length")) is not None:
        result["context_length"] = token_limit(item["context_length"])
    top = item.get("top_provider")
    result["top_provider"] = (
        {
            key: token_limit(top[key])
            for key in ("context_length", "max_completion_tokens")
            if token_limit(top.get(key)) is not None
        }
        if isinstance(top, dict)
        else {}
    )
    if _string_list(item.get("supported_parameters")):
        result["supported_parameters"] = list(item["supported_parameters"])
    result.update(media_fields(item))
    architecture = item.get("architecture")
    if isinstance(architecture, dict) and _string_list(architecture.get("output_modalities")):
        result.setdefault("architecture", {})["output_modalities"] = list(
            architecture["output_modalities"]
        )
    result["reasoning"] = {"supported_efforts": []}
    reasoning = item.get("reasoning")
    if isinstance(reasoning, dict):
        if _string_list(reasoning.get("supported_efforts")):
            result["reasoning"]["supported_efforts"] = list(reasoning["supported_efforts"])
        if _safe_string(reasoning.get("default_effort"), 200):
            result["reasoning"]["default_effort"] = reasoning["default_effort"]
        if isinstance(reasoning.get("default_enabled"), bool):
            result["reasoning"]["default_enabled"] = reasoning["default_enabled"]
    result["default_parameters"] = {}
    defaults = item.get("default_parameters")
    if isinstance(defaults, dict) and token_limit(defaults.get("max_tokens")) is not None:
        result["default_parameters"]["max_tokens"] = token_limit(defaults["max_tokens"])
    pricing = item.get("pricing")
    if isinstance(pricing, dict):
        prices = {}
        for key in ("prompt", "completion"):
            value = pricing.get(key)
            if isinstance(value, (str, int, float)) and not isinstance(value, bool):
                try:
                    number = float(value)
                except (ValueError, OverflowError):
                    continue
                if (
                    math.isfinite(number)
                    and number >= 0
                    and (not isinstance(value, str) or len(value) <= 100)
                ):
                    prices[key] = value
        if prices:
            result["pricing"] = prices
    return result


# ---- addresses ----


def normalize_endpoint(endpoint: str) -> str:
    """The base URL for ``endpoint`` (a base URL or its ``/models`` URL).

    Trailing slashes and a trailing ``/models`` go. Raises ValueError unless
    it is an HTTP(S) URL without user info, query or fragment; plain HTTP is
    allowed only for localhost.
    """
    address = urlsplit(endpoint.strip().rstrip("/"))
    if (
        address.scheme not in {"http", "https"}
        or not address.netloc
        or address.username
        or address.password
        or address.query
        or address.fragment
    ):
        raise ValueError("Endpoint must be an HTTP(S) URL without credentials, query or fragment")
    if address.scheme == "http" and address.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Use HTTPS for a remote endpoint")
    path = address.path.removesuffix("/models")
    return urlunsplit((address.scheme, address.netloc, path, "", ""))


def validate_models_url(models_url: str) -> str:
    """Check a listing URL the user gave (rules of ``normalize_endpoint``); path unchanged."""
    normalize_endpoint(models_url)
    return models_url.strip()


def _origin(url: str) -> tuple[str, str | None, int]:
    parts = urlsplit(url)
    return parts.scheme, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)


def _headers(style: ListingStyle, key: str | None) -> dict[str, str]:
    if style == "anthropic":
        return {"anthropic-version": "2023-06-01", **({"x-api-key": key} if key else {})}
    return {"Authorization": f"Bearer {key}"} if key else {}


# ---- listings ----

_LIMIT_FIELDS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    # (fact, OpenAI-style listing fields, Anthropic listing fields)
    (
        "context_window",
        ("context_window", "context_length", "max_model_len"),
        ("context_window", "context_length", "max_model_len"),
    ),
    (
        "max_output_tokens",
        ("max_output_tokens", "max_completion_tokens"),
        ("max_output_tokens", "max_completion_tokens", "max_tokens"),
    ),
    ("max_input_tokens", ("max_input_tokens",), ("max_input_tokens",)),
)
_KNOWN_FIELD_PATHS = frozenset(
    {
        "data[].context_window",
        "data[].context_length",
        "data[].max_model_len",
        "data[].max_input_tokens",
        "data[].max_output_tokens",
        "data[].max_completion_tokens",
        "data[].max_tokens",
        "data[].top_provider.context_length",
        "data[].top_provider.max_completion_tokens",
    }
)


def _listed_model(item: dict[str, Any], style: ListingStyle, url: str) -> dict[str, Any]:
    """The known fields of one raw listing record (its id was checked)."""
    model: dict[str, Any] = {"id": item["id"]}
    for fact, openai_fields, anthropic_fields in _LIMIT_FIELDS:
        for candidate in anthropic_fields if style == "anthropic" else openai_fields:
            value = token_limit(item.get(candidate))
            if value is not None:
                model[fact] = value
                if fact != candidate:
                    model.setdefault("metadata_fields", {})[fact] = "data[]." + candidate
                break
    for name in ("name", "display_name", "description", "client_type", "model_type"):
        if _text(item.get(name)):
            model[name] = item[name]
    for name in (
        "supported_interfaces",
        "input_modalities",
        "output_modalities",
        "supported_parameters",
    ):
        if _string_list(item.get(name)):
            model[name] = list(item[name])
    architecture = item.get("architecture")
    if isinstance(architecture, dict):
        hints = {
            key: list(value)
            for key, value in architecture.items()
            if key in {"input_modalities", "output_modalities"} and _string_list(value)
        }
        if hints:
            model["architecture"] = hints
    # OpenRouter's top_provider limits only ever lower the listed ones.
    top = item.get("top_provider")
    if isinstance(top, dict):
        for raw, fact in (
            ("context_length", "context_window"),
            ("max_completion_tokens", "max_output_tokens"),
        ):
            value = token_limit(top.get(raw))
            if value is not None:
                old = model.get(fact)
                model[fact] = min(old, value) if isinstance(old, int) else value
                if old is None or value < old:
                    model.setdefault("metadata_fields", {})[fact] = "data[].top_provider." + raw
    media = media_fields(item)
    if "architecture" in media:
        media["architecture"] = {**model.get("architecture", {}), **media["architecture"]}
    model.update(media)
    reasoning = reasoning_fields(item)
    if reasoning:
        model.setdefault("capabilities", {}).update(reasoning)
    if media:
        model["media_source"] = url
    if url == CATALOGUE_URL:
        model["public_model"] = openrouter_facts(item)
    return model


async def discover(
    endpoint: str,
    *,
    listing: ListingStyle = "openai",
    api_key: str | None = None,
    models_url: str | None = None,
) -> Discovery:
    """Read the model listing of ``endpoint`` and return the models it lists.

    Sends only GETs (no model call) and keeps no credential. ``models_url``
    is a full listing URL to read instead of ``<endpoint>/models``; it does
    not change where requests go and is not retried under ``/v1``.
    ``listing`` says how the listing is authenticated and paged (``openai``:
    a bearer key; ``anthropic``: Anthropic's headers, read page by page, at
    most 50 pages). ``api_key`` is used for the listing only.

    For a server root, ``/models`` is tried first and ``/v1/models`` only
    after a 404. Limits for the whole call: 30 seconds, 5 MiB and 5,000
    entries; redirects and retries are off. Each model keeps only known,
    validated fields; models are sorted by id.

    Raises ValueError for invalid arguments and ``DiscoveryError`` for any
    listing failure, duplicate ids or an empty listing.
    """
    if listing not in ("openai", "anthropic"):
        raise ValueError("listing must be openai or anthropic")
    base = normalize_endpoint(endpoint)
    url = validate_models_url(models_url) if models_url is not None else base + "/models"
    root = models_url is None and not urlsplit(base).path
    models: dict[str, dict[str, Any]] = {}
    cursors: set[str] = set()
    params = {"limit": "100"} if listing == "anthropic" else {}
    if url == CATALOGUE_URL:
        params["output_modalities"] = _CATALOGUE_OUTPUTS
    size = count = request_count = 0
    try:
        async with (
            asyncio.timeout(30),
            httpx.AsyncClient(timeout=15, follow_redirects=False) as client,
        ):
            while True:
                request_count += 1
                async with client.stream(
                    "GET", url, headers=_headers(listing, api_key), params=params
                ) as response:
                    if response.status_code == 404 and root:
                        base += "/v1"
                        url = base + "/models"
                        root = False
                        continue
                    if not response.is_success:
                        raise DiscoveryError(
                            f"Model discovery returned HTTP {response.status_code}",
                            status_code=response.status_code,
                            request_count=request_count,
                        )
                    chunks = []
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > _MAX_BYTES:
                            raise DiscoveryError(
                                "Model discovery exceeds 5 MiB", request_count=request_count
                            )
                        chunks.append(chunk)
                payload = json.loads(b"".join(chunks))
                data = payload.get("data") if isinstance(payload, dict) else None
                if not isinstance(data, list):
                    raise DiscoveryError(
                        "Model discovery must contain a data list", request_count=request_count
                    )
                count += len(data)
                if count > _MAX_ENTRIES:
                    raise DiscoveryError(
                        "Model discovery exceeds 5,000 entries", request_count=request_count
                    )
                for item in data:
                    name = item.get("id") if isinstance(item, dict) else None
                    if not isinstance(name, str) or not _safe_string(name):
                        continue
                    if name in models:
                        raise DiscoveryError(
                            "Model listing contains duplicate model IDs",
                            request_count=request_count,
                        )
                    models[name] = _listed_model(item, listing, url)
                if listing != "anthropic" or not payload.get("has_more"):
                    break
                cursor = payload.get("last_id")
                if (
                    not isinstance(cursor, str)
                    or not cursor
                    or cursor in cursors
                    or len(cursors) >= _MAX_PAGES
                ):
                    raise DiscoveryError(
                        "Invalid or excessive model discovery pagination",
                        request_count=request_count,
                    )
                cursors.add(cursor)
                params["after_id"] = cursor
    except (httpx.HTTPError, TimeoutError):
        raise DiscoveryError(
            "Model discovery connection failed or timed out", request_count=request_count
        ) from None
    except DiscoveryError:
        raise
    except (ValueError, UnicodeDecodeError):
        raise DiscoveryError(
            "Model discovery did not return valid JSON", request_count=request_count
        ) from None
    if not models:
        raise DiscoveryError(
            "Endpoint advertised no usable model IDs; supply a model explicitly",
            request_count=request_count,
        )
    return Discovery(base, tuple(models[name] for name in sorted(models)), url, request_count)


async def _bounded_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    params: Mapping[str, str] | None = None,
    byte_budget: list[int] | None = None,
) -> dict[str, Any]:
    """One GET returning a JSON object, at most 5 MiB (and ``byte_budget[0]`` bytes left).

    Raises ValueError with a fixed message; the provider's body is never included.
    """
    async with client.stream(
        "GET", url, headers=dict(headers or {}), params=dict(params or {})
    ) as response:
        if not response.is_success:
            raise ValueError(f"Model details unavailable (HTTP {response.status_code}).")
        chunks, size = [], 0
        async for chunk in response.aiter_bytes():
            size += len(chunk)
            if byte_budget is not None:
                byte_budget[0] -= len(chunk)
            if size > _MAX_BYTES or (byte_budget is not None and byte_budget[0] < 0):
                raise ValueError("Model details exceed 5 MiB.")
            chunks.append(chunk)
    try:
        data = json.loads(b"".join(chunks))
    except (ValueError, UnicodeDecodeError):
        raise ValueError("Model details did not return valid JSON.") from None
    if not isinstance(data, dict):
        raise ValueError("Model details have an unexpected shape.")
    return data


async def catalogue() -> list[dict[str, Any]]:
    """The public OpenRouter catalogue, validated (no API key is sent).

    Raises ValueError or an httpx error when it can't be read.
    """
    async with asyncio.timeout(30), httpx.AsyncClient(timeout=15, follow_redirects=False) as client:
        payload = await _bounded_json(
            client, CATALOGUE_URL, params={"output_modalities": _CATALOGUE_OUTPUTS}
        )
    data = payload.get("data")
    if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
        raise ValueError("Catalogue response must contain a list of model objects")
    if len(data) > _MAX_ENTRIES:
        raise ValueError("Catalogue exceeds 5,000 entries")
    records = [openrouter_facts(item) for item in data]
    if len({item["id"] for item in records}) != len(records):
        raise ValueError("Catalogue contains duplicate model IDs")
    for item in records:
        if media_fields(item):
            item["media_source"] = CATALOGUE_URL
    return records


# ---- matching ----


def _normalized_model_id(value: str) -> str:
    return re.sub(r"[-_.]", "", value.lower())


def match_models(model: str, models: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Up to three listed models whose ids match ``model``, best first.

    A match is an equal id once lower-cased without ``-``, ``_`` and ``.``,
    an id ``model`` ends with after a ``/``, or an equal last path segment.
    These are suggestions: the user confirms one.
    """
    target = _normalized_model_id(model)
    matches = []
    for item in models:
        name = item.get("id")
        if not isinstance(name, str):
            continue
        candidate = _normalized_model_id(name)
        if target == candidate or target.endswith("/" + candidate):
            matches.append((0, name, item))
        elif target.rsplit("/", 1)[-1] == candidate.rsplit("/", 1)[-1]:
            matches.append((1, name, item))
    return [item for _, _, item in sorted(matches, key=lambda match: match[:2])[:3]]


_FUZZY_MATCH_CUTOFF = 0.6


def fuzzy_match_models(model: str, models: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Up to three similar ids ("did you mean"), most similar first.

    For when ``match_models`` finds nothing, such as a gateway id
    (``aws/anthropic/bedrock-claude-opus-5``) for a model the catalogue lists
    under its own name. Similarity of the whole id and of its last segment,
    cutoff 0.6; never selected without the user.
    """
    target = _normalized_model_id(model)
    target_tail = target.rsplit("/", 1)[-1]
    scored = []
    for item in models:
        name = item.get("id")
        if not isinstance(name, str):
            continue
        candidate = _normalized_model_id(name)
        ratio = max(
            difflib.SequenceMatcher(None, target, candidate).ratio(),
            difflib.SequenceMatcher(None, target_tail, candidate.rsplit("/", 1)[-1]).ratio(),
        )
        if ratio >= _FUZZY_MATCH_CUTOFF:
            scored.append((ratio, name, item))
    scored.sort(key=lambda match: match[0], reverse=True)
    return [item for _, _, item in scored[:3]]


# ---- LiteLLM model groups ----


def merge_group(model: dict[str, Any], group: Mapping[str, Any], source: str) -> dict[str, Any]:
    """Merge one LiteLLM model-group record into ``model``; return its record.

    A group combines several deployments, so its token limits only ever
    lower the limits in ``model``. Its ``supports_*`` flags and parameter
    lists are kept in the record as information; its reasoning efforts are
    also copied into ``model`` (``supported_reasoning_efforts``) as
    candidates to check. ``mode: evaluation`` marks a decision model.
    """
    facts: dict[str, Any] = {}
    fields: dict[str, str] = {}
    for name in ("max_input_tokens", "max_output_tokens"):
        value = token_limit(group.get(name))
        if value is not None:
            old = token_limit(model.get(name))
            model[name] = min(old, value) if old is not None else value
            facts[name] = group[name]
            fields[name] = "data[]." + name
    contexts = [
        token_limit(model[key])
        for key in ("context_window", "context_length")
        if token_limit(model.get(key)) is not None
    ]
    input_limit = token_limit(model.get("max_input_tokens"))
    if contexts and input_limit is not None:
        model["max_input_tokens"] = min(input_limit, *[c for c in contexts if c is not None])
    for name in (
        "supports_vision",
        "supports_function_calling",
        "supports_reasoning",
        "supports_parallel_function_calling",
        "supports_system_messages",
        "supports_response_schema",
        "supports_prompt_caching",
        "supports_audio_input",
        "supports_audio_output",
        "supports_web_search",
    ):
        if isinstance(group.get(name), bool):
            facts[name] = group[name]
            fields[name] = "data[]." + name
    for name in ("supported_openai_params", "supported_reasoning_efforts"):
        if _string_list(group.get(name)):
            facts[name] = list(group[name])
            fields[name] = "data[]." + name
    if "supported_reasoning_efforts" in facts:
        model["supported_reasoning_efforts"] = list(facts["supported_reasoning_efforts"])
    if _safe_string(group.get("mode"), 100):
        facts["mode"] = group["mode"]
        fields["mode"] = "data[].mode"
        if group["mode"] == "evaluation":
            model.setdefault("model_type", "decision")
    return {
        "source": source,
        "schema": "litellm.model_group.info",
        "id": model["id"],
        "facts": facts,
        "fields": fields,
    }


def _reasoning_paths(record: Mapping[str, Any]) -> dict[str, str]:
    fields: dict[str, str] = {}

    def walk(value: Mapping[str, Any], path: str) -> None:
        for key, child in value.items():
            name = f"{path}.{key}" if path else key
            if isinstance(child, dict):
                walk(child, name)
            else:
                fields[name] = "data[]." + name

    reasoning = reasoning_fields(record)
    if reasoning:
        walk({"capabilities": reasoning}, "")
    return fields


async def _litellm_group(
    base: str, model_id: str, api_key: str | None, selected: dict[str, Any]
) -> tuple[dict[str, Any], int]:
    """Read one LiteLLM model group after the public schema confirms the server.

    Returns the group's record and the GETs made; raises ValueError with a
    fixed message, or an httpx error.
    """
    root = base.removesuffix("/v1")
    schema_url, group_url = root + "/openapi.json", root + "/model_group/info"
    requests = 0
    async with (
        asyncio.timeout(30),
        httpx.AsyncClient(timeout=15, follow_redirects=False) as client,
    ):
        byte_budget = [_MAX_BYTES]
        requests += 1
        # The public schema identifies the server: no key is sent.
        schema = await _bounded_json(client, schema_url, byte_budget=byte_budget)
        info, paths = schema.get("info"), schema.get("paths")
        route = paths.get("/model_group/info") if isinstance(paths, dict) else None
        operation = route.get("get") if isinstance(route, dict) else None
        parameters = operation.get("parameters") if isinstance(operation, dict) else None
        if not (
            isinstance(schema.get("openapi"), str)
            and schema["openapi"].startswith("3.")
            and isinstance(info, dict)
            and info.get("title") == "LiteLLM API"
            and isinstance(parameters, list)
            and len(parameters) <= 100
            and any(
                isinstance(p, dict) and p.get("name") == "model_group" and p.get("in") == "query"
                for p in parameters
            )
        ):
            raise ValueError(
                "Server does not advertise LiteLLM model-group details; "
                "continuing with known facts."
            )
        requests += 1
        try:
            payload = await _bounded_json(
                client,
                group_url,
                headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
                params={"model_group": model_id},
                byte_budget=byte_budget,
            )
        except ValueError as exc:
            raise _Counted(str(exc), requests) from None
    data = payload.get("data")
    if not isinstance(data, list) or len(data) > _MAX_ENTRIES:
        raise _Counted("Model-group details have an unexpected shape.", requests)
    groups = [g for g in data if isinstance(g, dict) and g.get("model_group") == model_id]
    if len(groups) != 1:
        raise _Counted("Server details did not contain one exact selected model group.", requests)
    record = merge_group(selected, groups[0], group_url)
    record["product"] = {"title": "LiteLLM API"}
    if _safe_string(info.get("version"), 100):
        record["product"]["version"] = info["version"]
    return record, requests


class _Counted(ValueError):
    def __init__(self, message: str, requests: int) -> None:
        super().__init__(message)
        self.requests = requests


_INHERIT: Any = object()


async def server_details(
    endpoint: str,
    model_id: str,
    *,
    listing_style: ListingStyle = "openai",
    api_key: str | None = None,
    listing: Discovery | None = None,
    models_url: str | None = None,
    listing_api_key: str | None = _INHERIT,
    metadata: bool = True,
    litellm: bool = False,
    catalogue_id: str | None = None,
) -> ModelDetails:
    """The published facts about model ``model_id`` on ``endpoint``.

    - OpenRouter API: the public catalogue is read without a key.
      ``catalogue_id`` may name another catalogue record, returned as
      ``catalogue_model``; it changes neither the selected model's facts nor
      the model id sent.
    - Otherwise the model listing: ``listing`` (from ``discover``) is reused
      when it came from this address and listing URL, else the listing is
      read (``models_url``, ``listing_style``). A listing that only names
      models leaves the limits unknown.
    - ``litellm=True``: the public ``/openapi.json`` must say the server is
      LiteLLM with ``GET /model_group/info``; only then is that called once
      with the key. The address must be the server root or end in ``/v1``.

    ``listing_api_key`` is the listing's key; by default ``api_key``, which
    is refused for a ``models_url`` on another origin. ``metadata=False``
    makes no request. Keys are removed from everything returned. Failed or
    missing metadata is a notice, not an error; ValueError is raised for an
    invalid id or a listing from another connection.
    """

    def details(*args: Any, **kwargs: Any) -> ModelDetails:
        data = scrub(asdict(ModelDetails(*args, **kwargs)), api_key, listing_api_key)
        data["records"] = tuple(data["records"])
        data["notices"] = tuple(data["notices"])
        return ModelDetails(**data)

    base = normalize_endpoint(endpoint)
    if not _safe_string(model_id):
        raise ValueError("Supply one exact model ID (at most 500 characters).")
    if not metadata:
        return details(model_id, {"id": model_id})
    if catalogue_id is not None and not _safe_string(catalogue_id):
        raise ValueError("Supply one exact catalogue ID (at most 500 characters).")
    selected: dict[str, Any] = {"id": model_id}
    records: list[dict[str, Any]] = []
    notices: list[str] = []
    requests = 0
    wanted_url = validate_models_url(models_url) if models_url else None
    if listing_api_key is _INHERIT:
        if wanted_url and _origin(wanted_url) != _origin(base):
            raise ValueError(
                "A different catalogue origin requires an explicit listing key or None."
            )
        listing_api_key = api_key
    if base + "/models" == CATALOGUE_URL and wanted_url in {None, CATALOGUE_URL}:
        return await _openrouter_details(base, model_id, catalogue_id, listing, details)
    if listing is not None:
        listed_base = normalize_endpoint(listing.base_url)
        compatible = listed_base == base or (
            not urlsplit(base).path and listed_base == base + "/v1"
        )
        expected_source = wanted_url or listed_base + "/models"
        source = (
            validate_models_url(listing.models_url)
            if listing.models_url
            else listed_base + "/models"
        )
        if not compatible or source != expected_source:
            raise ValueError("Model listing belongs to a different connection or listing URL.")
    else:
        try:
            listing = await discover(
                base, listing=listing_style, api_key=listing_api_key, models_url=models_url
            )
        except DiscoveryError as exc:
            # A failed listing (a refused key, say) is not retried with the same key.
            return details(model_id, selected, (), (str(exc),), exc.request_count)
        requests += listing.request_count
    raw = next((m for m in listing.models if m.get("id") == model_id), selected)
    selected = scrub(listing_facts(raw), api_key, listing_api_key)
    source = (
        validate_models_url(listing.models_url)
        if listing.models_url
        else normalize_endpoint(listing.base_url) + "/models"
    )
    if media_fields(selected):
        selected["media_source"] = source
    fields = {k: "data[]." + k for k in selected if k not in {"id", "media_source"}}
    # The listing may say which field a limit came from: only known paths count.
    known_paths = raw.get("metadata_fields")
    for key, value in known_paths.items() if isinstance(known_paths, dict) else ():
        if key in selected and value in _KNOWN_FIELD_PATHS:
            fields[key] = value
    for kind in ("image_input", "pdf_input"):
        if kind in selected.get("capabilities", {}):
            fields[f"capabilities.{kind}.supported"] = f"data[].capabilities.{kind}.supported"
    fields.update(_reasoning_paths(selected))
    records.append(
        {
            "source": source,
            "schema": "models",
            "id": model_id,
            "facts": deepcopy(selected),
            "fields": fields,
        }
    )
    if not litellm:
        return details(model_id, selected, tuple(records), tuple(notices), requests)
    path = urlsplit(base).path
    if path and not path.endswith("/v1"):
        notices.append("Use the configured LiteLLM root or /v1 API base for server details.")
        return details(model_id, selected, tuple(records), tuple(notices), requests)
    try:
        record, made = await _litellm_group(base, model_id, api_key, selected)
        requests += made
        records.append(record)
    except (httpx.HTTPError, TimeoutError):
        requests += 1
        notices.append(
            "Model details connection failed or timed out; continue with known facts or test."
        )
    except _Counted as exc:
        requests += exc.requests
        notices.append(str(exc))
    except ValueError as exc:
        requests += 1
        notices.append(str(exc))
    return details(model_id, selected, tuple(records), tuple(notices), requests)


async def _openrouter_details(
    base: str,
    model_id: str,
    catalogue_id: str | None,
    listing: Discovery | None,
    details: Any,
) -> ModelDetails:
    """``server_details`` for the OpenRouter API: its public catalogue, no key."""
    requests = 0
    if listing is None:
        try:
            models = await catalogue()
        except (ValueError, httpx.HTTPError, TimeoutError):
            unavailable = {
                "source": CATALOGUE_URL,
                "schema": "openrouter.models",
                "id": model_id,
                "facts": {},
                "fields": {},
                "outcome": "unavailable",
            }
            return details(
                model_id,
                {"id": model_id},
                (unavailable,),
                ("Public model details unavailable; continue with known facts or test.",),
                1,
            )
        public = next((m for m in models if m["id"] == model_id), None)
        mapped = (
            next((m for m in models if m["id"] == catalogue_id), None) if catalogue_id else public
        )
        requests = 1
    else:
        if normalize_endpoint(listing.base_url) != base or listing.models_url != CATALOGUE_URL:
            raise ValueError("Model listing belongs to a different connection.")
        raw = next((m for m in listing.models if m.get("id") == model_id), None)
        public = openrouter_facts(raw.get("public_model", raw)) if raw else None
        mapping = (
            next((m for m in listing.models if m.get("id") == catalogue_id), None)
            if catalogue_id
            else raw
        )
        mapped = openrouter_facts(mapping.get("public_model", mapping)) if mapping else None
    selected: dict[str, Any] = {"id": model_id}
    if public:
        selected = listing_facts(public)
        contexts = [
            token_limit(value)
            for value in (
                public.get("context_length"),
                public.get("top_provider", {}).get("context_length"),
            )
            if token_limit(value) is not None
        ]
        if contexts:
            selected["context_window"] = min(c for c in contexts if c is not None)
        maximum = token_limit(public.get("top_provider", {}).get("max_completion_tokens"))
        if maximum:
            selected["max_output_tokens"] = maximum
        efforts = public.get("reasoning", {}).get("supported_efforts")
        if efforts:
            selected["supported_reasoning_efforts"] = list(efforts)
    record = {
        "source": CATALOGUE_URL,
        "schema": "openrouter.models",
        "id": model_id,
        "facts": deepcopy(public or {}),
        "fields": {k: "data[]." + k for k in (public or {}) if k != "id"},
    }
    return details(model_id, selected, (record,), (), requests, mapped)


# ---- facts for one model ----


def bound_context_window(
    declared: int, *, model: str, endpoint_model: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The declared context window, lowered (never raised) to the endpoint's limit.

    Only an ``endpoint_model`` with the same ``id`` counts, and only its
    positive ``context_window``, ``context_length`` and ``max_input_tokens``
    (an input-only limit is a cautious bound too). Returns ``declared``,
    ``effective`` and ``effective_source`` (``user``, ``endpoint`` or
    ``endpoint_input_limit``). Raises ValueError unless ``declared`` is a
    positive int.
    """
    if type(declared) is not int or declared <= 0:
        raise ValueError("context_window must be a positive integer")
    server = endpoint_model or {}
    limits = []
    if server.get("id") == model:
        limits = [
            (server[key], "endpoint_input_limit" if key == "max_input_tokens" else "endpoint")
            for key in ("context_window", "context_length", "max_input_tokens")
            if type(server.get(key)) is int and server[key] > 0
        ]
    ceiling, source = min(limits, key=lambda item: item[0]) if limits else (None, "user")
    effective = min(declared, ceiling) if ceiling is not None else declared
    return {
        "declared": declared,
        "effective": effective,
        "effective_source": source if ceiling is not None and ceiling < declared else "user",
    }


def _anthropic_levels(reasoning: Mapping[str, Any]) -> tuple[str, ...]:
    """The effort names an Anthropic record lists for adaptive thinking."""
    thinking = reasoning.get("thinking", {})
    effort = reasoning.get("effort", {})
    if not (
        thinking.get("supported") is True
        and thinking.get("types", {}).get("adaptive", {}).get("supported") is True
        and effort.get("supported") is True
    ):
        return ()
    return tuple(name for name in _EFFORTS if effort.get(name, {}).get("supported") is True)


def model_facts(
    model: str,
    *,
    base_url: str | None = None,
    endpoint_model: Mapping[str, Any] | None = None,
    catalogue: Mapping[str, Any] | None = None,
    source: str = "",
) -> ModelFacts:
    """Combine an endpoint record and a catalogue record for ``model`` into ``ModelFacts``.

    ``endpoint_model`` is the model's record from the endpoint's listing
    (``discover`` or ``ModelDetails.model``); it counts only when its ``id``
    is ``model``, and then its facts win. ``catalogue`` is the OpenRouter
    record the user confirmed (``match_models``). ``base_url`` is where
    requests go: the catalogue's deployment limits (``top_provider``) and
    reasoning efforts describe OpenRouter's own route, so they count only
    for the OpenRouter API and the same id; on another route only the
    model's general context length is used.

    The context window is never the sum of input and output limits; an
    input-only limit is a cautious bound. ``sources`` says where each fact
    came from (``endpoint``, ``endpoint_input_limit`` or ``catalogue``).
    """
    openrouter = base_url is not None and normalize_endpoint(base_url) == OPENROUTER_API
    sources: dict[str, str] = {}
    context: int | None = None
    output: int | None = None
    input_limit: int | None = None
    levels: tuple[str, ...] = ()
    kinds: tuple[str, ...] | None = None
    modalities: tuple[str, ...] = ()
    parameters: tuple[str, ...] = ()
    reasoning: dict[str, Any] = {}
    record_id: str | None = None
    if catalogue:
        same_route = openrouter and catalogue.get("id") == model
        provider = catalogue.get("top_provider")
        top: Mapping[str, Any] = provider if isinstance(provider, dict) else {}
        limits = [token_limit(catalogue.get("context_length"))]
        if same_route:
            limits.append(token_limit(top.get("context_length")))
            output = token_limit(top.get("max_completion_tokens"))
            efforts = (catalogue.get("reasoning") or {}).get("supported_efforts")
            if isinstance(efforts, list) and _string_list(efforts):
                levels = tuple(efforts)
                sources["reasoning_levels"] = "catalogue"
        counted = [limit for limit in limits if limit is not None]
        context = min(counted) if counted else None
        if context is not None:
            sources["context_window"] = "catalogue"
        if output is not None:
            sources["max_output_tokens"] = "catalogue"
        kinds = media_kinds(catalogue)
        if kinds is not None:
            sources["media"] = "catalogue"
        modalities = _modalities(catalogue)
        if _string_list(catalogue.get("supported_parameters")):
            parameters = tuple(catalogue["supported_parameters"])
        record_id = catalogue.get("id") if isinstance(catalogue.get("id"), str) else None
    endpoint = endpoint_model if endpoint_model and endpoint_model.get("id") == model else None
    if endpoint is not None:
        record_id = model
        window = token_limit(endpoint.get("context_window")) or token_limit(
            endpoint.get("context_length")
        )
        input_limit = token_limit(endpoint.get("max_input_tokens"))
        if window or input_limit:
            context = min(limit for limit in (window, input_limit) if limit)
            sources["context_window"] = (
                "endpoint_input_limit"
                if input_limit and (window is None or input_limit < window)
                else "endpoint"
            )
        endpoint_output = token_limit(endpoint.get("max_output_tokens"))
        if endpoint_output is not None:
            output = endpoint_output
            sources["max_output_tokens"] = "endpoint"
        endpoint_kinds = media_kinds(endpoint)
        if endpoint_kinds is not None:
            kinds = endpoint_kinds
            modalities = _modalities(endpoint)
            sources["media"] = "endpoint"
        if _string_list(endpoint.get("supported_parameters")):
            parameters = tuple(endpoint["supported_parameters"])
        reasoning = reasoning_fields(endpoint)
        endpoint_levels = _anthropic_levels(reasoning)
        if not endpoint_levels and _string_list(endpoint.get("supported_reasoning_efforts")):
            endpoint_levels = tuple(endpoint["supported_reasoning_efforts"])
        if endpoint_levels:
            levels = endpoint_levels
            sources["reasoning_levels"] = "endpoint"
    return ModelFacts(
        context_window=context,
        max_output_tokens=output,
        input_modalities=modalities,
        reasoning_levels=levels,
        source=source,
        model_id=record_id,
        max_input_tokens=input_limit,
        media=kinds,
        supported_parameters=parameters,
        reasoning=reasoning,
        sources=sources,
    )


def _modalities(record: Mapping[str, Any]) -> tuple[str, ...]:
    facts = media_fields(dict(record))
    values = facts.get("input_modalities") or facts.get("architecture", {}).get(
        "input_modalities", []
    )
    return tuple(values)
