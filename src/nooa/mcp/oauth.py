# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small OAuth helpers for MCP sign-in.

The OAuth flow itself is the MCP SDK's ``OAuthClientProvider`` (``nooa.mcp.auth``). This module
keeps what it builds on: whether a system browser can complete a loopback sign-in
(``remote_session``, ``_system_browser_available``), the pasted-address parser, the callback
page, and the URL checks of an authorization server (HTTPS or loopback http, RFC 8414 issuer,
token endpoint on its own origin, RFC 9728 resource coverage).
"""

import logging
import os
import re
import shutil
import webbrowser
from typing import Any
from urllib.parse import urlparse, urlsplit

logger = logging.getLogger(__name__)


def remote_session() -> bool:
    """True in an SSH session or a sandbox with no browser route in.

    There a browser cannot reach a ``localhost`` callback of this process: the
    SSH and sandbox checks of ``_system_browser_available`` (see there).
    """
    no_display = os.environ.get("SBX_NO_DISPLAY", "").strip().lower()
    if os.environ.get("SANDBOX_VM_ID") and no_display in {"1", "true", "yes", "on"}:
        return True
    return any(os.environ.get(variable) for variable in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"))


def _system_browser_available() -> bool:
    """True if a real system browser can be launched for the OAuth redirect.

    Headless/remote sessions (docker sandbox, SSH without X) have no browser, so
    the loopback-callback flow can never complete — the user never sees the
    consent page and the local callback is unreachable. Detect that here so the
    caller can fall back to the manual out-of-band flow instead of hanging until
    timeout.

    Best-effort heuristic, tuned for minimal Docker images: ``webbrowser.get()``
    raises only when *no* browser-like executable is found. On a non-minimal host
    that has a text browser (``elinks``/``links``/``lynx``) or ``xdg-open`` on
    PATH it returns True even without a graphical display, so the auto-fallback
    won't trigger there. Such environments should set ``oauth_manual: true`` in
    the server config to force the out-of-band flow.
    """
    # Explicit sandbox/container signals must win over DISPLAY/WAYLAND_DISPLAY.
    # Container runtimes may export host display metadata for forwarding, but
    # SBX_NO_DISPLAY=1 means there is no browser/callback route into the sandbox.
    # Treating the forwarded WAYLAND_DISPLAY as usable makes OAuth launch on the
    # host and then strand the browser at a sandbox-local localhost callback.
    #
    # A browser launched from SSH may be rendered locally through X forwarding or
    # opened by a desktop/IDE bridge, but its ``localhost`` is then ambiguous. In
    # particular, host browser bridges send the callback to the user's laptop while
    # this process is listening on the remote host. Prefer the paste-back flow for
    # every SSH session; it works with or without display forwarding and needs no
    # tunnel. An explicit browser_open hook can still opt into loopback forwarding.
    # Windows OpenSSH sets these variables too, so the check is OS-independent.
    if remote_session():
        return False

    try:
        webbrowser.get()
        return True
    except webbrowser.Error:
        pass

    # webbrowser.get() misses common launchers that DO open a host browser
    # (e.g. a sandbox's xdg-open that forwards to the host). If one is on PATH,
    # the loopback-callback flow can still complete — prefer it over OOB paste.
    for launcher in ("xdg-open", "sensible-browser", "open", "wslview"):
        if shutil.which(launcher):
            # Register once — repeated calls must not keep prepending to the
            # process-global browser registry.
            try:
                webbrowser.get(launcher)
            except webbrowser.Error:
                webbrowser.register(
                    launcher, None, webbrowser.GenericBrowser(launcher), preferred=True
                )
            return True
    return False


def _normalize_pasted_callback(pasted: str) -> str:
    """Return the URL from a pasted value, unwrapping ``curl '<url>'`` quoting."""
    value = pasted.strip()
    # The MaaS helper page also offers ``curl '<callback-url>'``; accept that too.
    curl_match = re.search(r"curl\s+['\"]([^'\"]+)['\"]", value)
    if curl_match:
        return curl_match.group(1)
    return value


def _html_page(title: str, body: str) -> str:
    """Return a minimal styled HTML page for the OAuth callback browser tab."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      display: flex; align-items: center; justify-content: center;
      height: 100vh; margin: 0; background: #f5f5f5;
    }}
    .card {{
      background: #fff; border-radius: 12px; padding: 40px 48px;
      box-shadow: 0 4px 24px rgba(0,0,0,0.10); text-align: center; max-width: 420px;
    }}
    h1 {{ margin-top: 0; font-size: 1.5em; }}
    p {{ margin: 1em 0; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>{title}</h1>
    {body}
  </div>
</body>
</html>"""


def _is_secure_url(url: object) -> bool:
    """True for an https URL, or an http URL on a loopback host (local development)."""
    if not isinstance(url, str):
        return False
    parsed = urlparse(url)
    if "@" in parsed.netloc:
        return False  # user info hides the real host from a reader
    if parsed.scheme == "https":
        return bool(parsed.netloc)
    return parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1")


def _origin(url: str) -> str:
    """The ``scheme://host:port`` origin of ``url`` (default port filled in), or "" if it has none.

    A URL with user info (``https://a@b``) has no origin here, so it never matches.
    """
    parsed = urlparse(url)
    try:
        port = parsed.port or {"http": 80, "https": 443}.get(parsed.scheme)
    except ValueError:
        return ""
    if not parsed.hostname or "@" in parsed.netloc or port is None:
        return ""
    host = parsed.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    return f"{parsed.scheme}://{host}:{port}"


def _full_path(url: str) -> str:
    """The URL's path including ``;`` parameters (``urlparse`` splits those off)."""
    return urlsplit(url).path


def _same_server(a: str, b: str) -> bool:
    """True if ``a`` and ``b`` are the same issuer: same origin (case and default port
    normalized) and the exact same path, parameters included; only a root's "/" is optional."""
    if _origin(a) == "" or _origin(a) != _origin(b):
        return False
    pa, pb = _full_path(a), _full_path(b)
    return pa == pb or (pa in ("", "/") and pb in ("", "/"))


def _resource_covers(resource: str, server_url: str) -> bool:
    """True if ``resource`` is ``server_url`` or a path parent of it on the same origin."""
    if _origin(resource) == "" or _origin(resource) != _origin(server_url):
        return False
    query = urlparse(resource).query
    if query and query != urlparse(server_url).query:
        return False  # the query names the resource (e.g. a tenant)
    # Path parameters (";tenant=...") are part of the path here, so a resource
    # differing only in them is neither the server nor a parent of it.
    parent = _full_path(resource).rstrip("/")
    path = _full_path(server_url).rstrip("/")
    return path == parent or path.startswith(parent + "/")


def _issuers_match(a: str, b: str) -> bool:
    """RFC 8414 §3.3 exact issuer comparison; a root issuer with and without its "/" match."""
    if a == b:
        return True
    root = a.rstrip("/") == b.rstrip("/") and urlparse(a).path in ("", "/")
    return root and urlparse(b).path in ("", "/")


def _check_authorization_server(issuer_id: str, metadata: dict[str, Any]) -> None:
    """Reject an authorization server whose metadata is not its own, or not served securely.

    RFC 8414 §3.3: the metadata's ``issuer`` must be the authorization server it
    was fetched for (metadata without one is tolerated: it was fetched from that
    server). Every endpoint must be HTTPS (or loopback http), and the token
    endpoint, which receives codes, secrets and refresh tokens, must be on the
    authorization server's own origin.
    """
    auth_server = issuer_id.rstrip("/")
    if not _is_secure_url(auth_server):
        raise RuntimeError(
            f"OAuth authorization server {auth_server!r} is not HTTPS; refusing to use it."
        )
    issuer = metadata.get("issuer")
    if issuer is not None and (
        not isinstance(issuer, str) or not _issuers_match(issuer, issuer_id)
    ):
        raise RuntimeError(
            f"OAuth authorization server metadata names issuer {issuer!r}, "
            f"not {issuer_id!r} (RFC 8414 §3.3); refusing to use it."
        )
    for key in ("authorization_endpoint", "token_endpoint", "registration_endpoint"):
        value = metadata.get(key)
        if value is not None and not _is_secure_url(value):
            raise RuntimeError(
                f"OAuth authorization server {auth_server!r} advertises a non-HTTPS "
                f"{key} {value!r}; refusing to use it."
            )
    # Only the token endpoint is bound: it receives codes, secrets and refresh
    # tokens. The authorize page is a browser redirect, and registration only
    # hands out a client of the same authorization server.
    token_endpoint = metadata.get("token_endpoint")
    if token_endpoint is not None and (
        not _origin(token_endpoint) or _origin(token_endpoint) != _origin(auth_server)
    ):
        raise RuntimeError(
            f"OAuth authorization server {auth_server!r} advertises a token endpoint "
            f"{token_endpoint!r} on another origin; refusing to use it."
        )
