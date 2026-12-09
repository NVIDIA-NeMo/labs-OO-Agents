# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small helpers the decision adapters share, as plain functions.

Nothing here knows a decision API: the HTTP clients the loader caches
(``connection_options``), the static check of a ``capabilities:`` block
(``check_decision_capabilities``), the auth header (``auth_headers``),
mapping HTTP failures to the ``ModelError`` classes (``raise_for_status``,
``transport_failure``) and reading the JSON body (``json_body``).
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from typing import Any

import httpx

from nooa.llm.adapters._shared import retry_after, should_not_retry
from nooa.llm.capabilities import Capabilities
from nooa.llm.errors import (
    AuthError,
    BadRequest,
    CallTimeout,
    ConfigError,
    MediaLimit,
    MediaRejected,
    ModelError,
    RateLimited,
    Transient,
)

__all__ = [
    "HTTP_FAILURES",
    "auth_headers",
    "check_decision_capabilities",
    "connection_options",
    "json_body",
    "raise_for_status",
    "transport_failure",
]

_DETAIL_CHARS = 300

HTTP_FAILURES = (httpx.HTTPError, httpx.InvalidURL)
"""The ``httpx`` exceptions a request can raise without a response; see ``transport_failure``."""


def connection_options() -> dict[str, Any]:
    """New HTTP clients for one endpoint: ``http_client`` and ``sync_http_client``.

    The loader caches them per adapter, endpoint and API key variable and
    closes them in ``close_llm_connections``. They carry no key and no
    timeout: each request sends its own.
    """
    return {"http_client": httpx.AsyncClient(), "sync_http_client": httpx.Client()}


def check_decision_capabilities(
    adapter: str,
    capabilities: Capabilities,
    *,
    image_types: Collection[str],
    image_urls: bool,
    images: str | None = None,
) -> None:
    """Raise ``ConfigError`` when ``capabilities`` lists what the adapter can't send.

    Decisions have no tools, reasoning levels, reply ceiling, context
    window (nothing would read one) or media output, and decision adapters
    send images only: every ``media`` key must be one of ``image_types``
    (``image/*`` is not enough: the adapter can't send every image type),
    and ``url: true`` needs ``image_urls``. ``images`` is why the adapter
    can't send images as configured, or ``None`` if it can.
    """
    problems: list[str] = []
    if capabilities.tools:
        problems.append("tools")
    if capabilities.media_output:
        problems.append("media_output")
    if capabilities.reasoning_levels:
        problems.append("reasoning_levels")
    if capabilities.max_output_tokens is not None:
        problems.append("max_output_tokens")
    if capabilities.context_window is not None:
        problems.append("context_window")
    media = capabilities.media
    problems.extend(f"media {key}" for key in media if not key.startswith("image/"))
    if problems:
        raise ConfigError(
            f"{adapter} can't send what the capabilities list: {', '.join(problems)}; "
            "decision models answer questions about a state, with images at most",
        )
    if not media:
        return
    if images is not None:
        raise ConfigError(f"{adapter}: the capabilities list images, but {images}")
    # Keys are normalized like the history rule: lower case, image/jpg read as image/jpeg.
    unknown = sorted(key for key in media if key not in set(image_types))
    if unknown:
        raise ConfigError(
            f"{adapter} can't send {', '.join(unknown)} images; list the types it can "
            f"send: {', '.join(sorted(image_types))}",
        )
    if any(support.url for support in media.values()) and not image_urls:
        raise ConfigError(f"{adapter} can't send images as URLs; set url: false")


def auth_headers(api_key: str | None) -> dict[str, str]:
    """The bearer header for ``api_key``; ``{}`` without a key."""
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def _detail(response: httpx.Response) -> str:
    """A short text of what the error body says, or ``""``."""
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
    if len(text) > _DETAIL_CHARS:
        text = text[:_DETAIL_CHARS] + "..."
    return f": {text}" if text else ""


def raise_for_status(adapter: str, response: httpx.Response, *, has_media: bool) -> None:
    """Raise the ``ModelError`` for a failed HTTP status; return on 2xx.

    401 and 403 are ``AuthError``; 429 ``RateLimited`` and 408, 409 and 5xx
    ``Transient`` (both with the Retry-After the server sent), unless the
    server says ``x-should-retry: false``, which makes 408, 409 and 5xx
    ``BadRequest``; 413 is ``MediaLimit`` when the request has images,
    else ``BadRequest``; 415 is ``MediaRejected`` when the request has
    images; any other status is ``BadRequest``.
    """
    status = response.status_code
    if 200 <= status < 300:
        return
    headers = response.headers
    message = f"{adapter}: HTTP {status}{_detail(response)}"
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


def transport_failure(adapter: str, exc: httpx.HTTPError | httpx.InvalidURL) -> ModelError:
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


def json_body(adapter: str, response: httpx.Response) -> Any:
    """The response's JSON body; a body that is not JSON is ``BadRequest``."""
    try:
        return response.json()
    except ValueError as exc:
        raise BadRequest(
            f"{adapter}: the decision response (HTTP {response.status_code}) is not JSON: {exc}",
        ) from exc
