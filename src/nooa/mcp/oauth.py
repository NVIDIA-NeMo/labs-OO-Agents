# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# OAuth 2.0 implementation following RFC 8252 "OAuth 2.0 for Native Apps":
#   https://datatracker.ietf.org/doc/html/rfc8252
#
# Key RFC 8252 practices applied here:
#   §4   — Use the system browser (webbrowser.open), not an embedded webview
#   §7.3 — Use loopback redirect URIs (localhost; some gateways reject 127.0.0.1)
#           with a dynamic OS-assigned
#           port (bind to port 0) so no fixed port needs to be pre-registered
#           and port conflicts are impossible
#   §8   — PKCE (RFC 7636, S256 method) is required for all native clients
import asyncio
import base64
import contextlib
import hashlib
import html
import json
import logging
import os
import re
import secrets
import shutil
import stat
import time
import webbrowser
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse, urlsplit

import httpx2

logger = logging.getLogger(__name__)


@dataclass
class OAuthConfig:
    """Configuration for OAuth 2.0 flow.

    Attributes:
        authorization_endpoint: OAuth authorization URL
        token_endpoint: OAuth token exchange URL
        client_id: OAuth client ID, or None until dynamic registration completes
        redirect_uri: Redirect URI for OAuth callback
        scope: Optional OAuth scopes
        client_secret: Optional client secret (for dynamic registration)
        registration_endpoint: Optional OAuth dynamic client registration endpoint
        timeout: Time limit for registration, browser opening, and callback receipt
        resource: Optional RFC 8707 protected-resource identifier
    """

    authorization_endpoint: str
    token_endpoint: str
    client_id: str | None
    redirect_uri: str
    scope: str | None = None
    client_secret: str | None = None
    registration_endpoint: str | None = None
    timeout: float = 300.0  # 5 minutes
    resource: str | None = None  # Appended to preserve the existing positional signature.


@dataclass
class OAuthToken:
    """OAuth access token with metadata.

    Attributes:
        access_token: The access token
        token_type: Token type (typically "Bearer")
        expires_in: Token expiration time in seconds (if provided)
        refresh_token: Refresh token (if provided)
    """

    access_token: str
    token_type: str = "Bearer"
    expires_in: int | None = None
    refresh_token: str | None = None
    obtained_at: float = 0.0
    client_id: str | None = None
    client_secret: str | None = None
    # Authorization server that issued the token; its refresh token and client
    # secret are sent to this issuer only. None for tokens cached before it existed.
    issuer: str | None = None

    def is_expired(self, leeway: float = 60.0) -> bool:
        """True if the access token is at/near expiry (with a safety leeway)."""
        if not self.expires_in:
            return False
        return time.time() >= (self.obtained_at + self.expires_in - leeway)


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


def _extract_authorization_code(pasted: str) -> str:
    """Extract an OAuth code from either a raw code or a pasted callback URL.

    Docker Sandbox/MaaS shows an OOB callback URI such as
    ``urn:ietf:wg:oauth:2.0:oob?code=...&state=...``. Users naturally paste
    that whole URI, so accept it instead of sending the full URI as the code.
    """
    value = _normalize_pasted_callback(pasted)
    if not value:
        return ""

    parsed = urlparse(value)
    if parsed.query:
        params = parse_qs(parsed.query)
        code_values = params.get("code")
        if code_values and code_values[0]:
            return code_values[0]
        raise RuntimeError("OAuth callback URL did not include an authorization code")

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


class OAuthHandler:
    """Handles OAuth 2.0 PKCE flow for MCP authentication."""

    def __init__(
        self,
        config: OAuthConfig,
        manual: bool = False,
        code_prompt: "Callable[[str], Awaitable[str]] | None" = None,
        browser_open: "Callable[[str], Awaitable[bool]] | None" = None,
    ):
        """Initialize OAuth handler.

        Args:
            config: OAuth configuration
            manual: Use the out-of-band flow (show link, paste code) instead of
                binding a local callback server. Required for headless/remote
                sessions (e.g. a docker sandbox with no browser/localhost loop).
            code_prompt: Async callback that takes the authorization URL and
                returns the pasted code. Used in manual mode so an interactive
                host controls input instead of blocking ``input()``.
            browser_open: Async hook that opens a URL in a *reachable* browser and
                returns True on success. Lets a headless/sandboxed host open the
                consent page elsewhere (e.g. on the host machine) while the
                loopback ``localhost`` callback is forwarded back — preferred over
                the OOB fallback when the in-process browser is unavailable.
        """
        self.config = config
        self.manual = manual
        self._code_prompt = code_prompt
        self._browser_open = browser_open
        self._code_verifier: str | None = None
        self._code_challenge: str | None = None
        self._authorization_state: str | None = None
        # Set by _capture_code_via_local_server after dynamic port assignment;
        # used by exchange_code_for_token to send the exact redirect_uri the
        # authorization server received (RFC 8252 §4.1 requirement).
        self._actual_redirect_uri: str | None = None

    def _generate_pkce_pair(self) -> tuple[str, str]:
        """Generate PKCE code verifier and challenge.

        Returns:
            Tuple of (code_verifier, code_challenge)
        """
        # Generate code verifier (43-128 characters, URL-safe)
        code_verifier = (
            base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("utf-8").rstrip("=")
        )

        # Generate code challenge (SHA256 hash of verifier)
        code_challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode("utf-8")).digest())
            .decode("utf-8")
            .rstrip("=")
        )

        return code_verifier, code_challenge

    def _build_authorization_url(self, redirect_uri: str | None = None) -> str:
        """Build OAuth authorization URL with PKCE parameters.

        Args:
            redirect_uri: Override redirect URI (e.g. after dynamic port selection).
                          Defaults to self.config.redirect_uri.

        Returns:
            Authorization URL
        """
        self._code_verifier, self._code_challenge = self._generate_pkce_pair()
        self._authorization_state = secrets.token_urlsafe(32)
        if not self.config.client_id:
            raise RuntimeError(
                "OAuth client_id is missing and dynamic client registration did not complete"
            )

        params = {
            "response_type": "code",
            "client_id": self.config.client_id,
            "redirect_uri": redirect_uri or self.config.redirect_uri,
            "code_challenge": self._code_challenge,
            "code_challenge_method": "S256",
            "state": self._authorization_state,
        }

        if self.config.scope:
            params["scope"] = self.config.scope
        if self.config.resource:
            params["resource"] = self.config.resource

        query_string = urlencode(params)
        return f"{self.config.authorization_endpoint}?{query_string}"

    def _validate_callback_state(self, callback: str) -> None:
        """Reject callback URLs that do not match this authorization request."""
        value = _normalize_pasted_callback(callback)
        parsed = urlparse(value)
        if not parsed.query:
            return  # Raw authorization codes cannot carry state.
        params = parse_qs(parsed.query)
        if "code" not in params and "error" not in params:
            return
        received = (params.get("state") or [None])[0]
        expected = self._authorization_state
        # compare_digest rejects non-ASCII str (a callback URL can percent-
        # decode to anything), so compare bytes: mismatch stays a clean
        # RuntimeError instead of an unhandled TypeError.
        if (
            expected is None
            or received is None
            or not secrets.compare_digest(received.encode("utf-8"), expected.encode("utf-8"))
        ):
            raise RuntimeError("OAuth callback state did not match the authorization request")

    async def _authorize_manual(self, open_browser: bool = True) -> str:
        """Out-of-band authorization: show the URL, collect a pasted code.

        No local callback server is bound, so this works in headless/remote
        environments (e.g. a docker sandbox). Dynamic clients register an OOB
        redirect; pre-registered clients retain their configured redirect URI.
        The host-provided ``code_prompt`` reads the resulting code/callback URL
        without ever blocking on ``input()``.
        """
        # A pre-registered client can only use redirect URIs provisioned for
        # that client. In a remote sandbox, keep its configured loopback URI:
        # the browser may fail to load localhost, but the user can paste that
        # callback URL into the secure prompt. Dynamic clients can register OOB.
        dynamic_client = self.config.client_id is None and bool(self.config.registration_endpoint)
        manual_redirect = (
            "urn:ietf:wg:oauth:2.0:oob" if dynamic_client else self.config.redirect_uri
        )
        self._actual_redirect_uri = manual_redirect

        # Some distributed OAuth gateways acknowledge dynamic registration on
        # one backend before the client is visible to the authorization backend.
        # Never hand the user a URL that already reports its redirect URI as
        # unregistered: discard that client and register a fresh one first.
        auth_url = ""
        attempts = range(3) if dynamic_client else range(1)
        for attempt in attempts:
            await self._register_dynamic_client(manual_redirect)
            auth_url = self._build_authorization_url(redirect_uri=manual_redirect)
            if not dynamic_client:
                break
            try:
                async with httpx2.AsyncClient(follow_redirects=False) as client:
                    response = await client.get(auth_url, timeout=10.0)
            except httpx2.RequestError as exc:
                logger.warning(
                    "Could not probe the OAuth authorization endpoint; continuing: %s", exc
                )
                break
            invalid_registration = (
                response.status_code == 400 and "not registered for client" in response.text.lower()
            )
            if not invalid_registration:
                break
            logger.warning(
                "OAuth authorization endpoint rejected newly registered client; retrying "
                "dynamic registration (%s/3)",
                attempt + 1,
            )
            self.config.client_id = None
            self.config.client_secret = None
        else:
            raise RuntimeError(
                "OAuth dynamic registration did not propagate to the authorization endpoint; "
                "retry the connection later"
            )

        if open_browser:
            with contextlib.suppress(Exception):
                webbrowser.open(auth_url)
        logger.info(f"Please authorize at: {auth_url}")

        if self._code_prompt is None:
            raise RuntimeError("Manual OAuth requires a code prompt callback but none was provided")
        try:
            pasted = await asyncio.wait_for(
                self._code_prompt(auth_url), timeout=self.config.timeout
            )
        except TimeoutError:
            raise RuntimeError(
                "OAuth authorization timed out while waiting for the code or callback URL "
                f"({self.config.timeout:g} seconds). Retry the connection to start a fresh flow."
            ) from None
        self._validate_callback_state(pasted)
        code = _extract_authorization_code(pasted)
        if not code:
            raise RuntimeError("Authorization code not provided")
        return code

    async def _register_dynamic_client(self, redirect_uri: str) -> None:
        """Register an OAuth client for the already-bound callback URI."""
        if self.config.client_id or not self.config.registration_endpoint:
            return

        async with httpx2.AsyncClient() as client:
            response = await client.post(
                self.config.registration_endpoint,
                json={"redirect_uris": [redirect_uri]},
                timeout=10.0,
            )
            if response.status_code not in (200, 201):
                raise RuntimeError(
                    f"Client registration failed: {response.status_code} {response.text}"
                )
            data = response.json()
            self.config.client_id = data.get("client_id")
            self.config.client_secret = data.get("client_secret")
            if not self.config.client_id:
                raise RuntimeError("Client registration response did not include client_id")
            logger.info(f"Successfully registered OAuth client: {self.config.client_id}")

    async def authorize(self, open_browser: bool = True) -> str:
        """Perform OAuth authorization flow.

        Implements RFC 8252 §7.3: binds a temporary local HTTP server on an
        OS-assigned port (port 0) so the callback is captured automatically
        without any copy-paste.  Fails fast if the local callback server
        cannot be started; blocking stdin prompts are unsafe inside an interactive host.

        Args:
            open_browser: Whether to automatically open browser

        Returns:
            Authorization code

        Raises:
            RuntimeError: If authorization fails
        """
        if self.manual:
            return await self._authorize_manual(open_browser)

        # The loopback-callback flow needs a browser to reach the consent page and
        # call back to localhost. In headless/remote sessions there is no in-process
        # browser. If a browser_open hook is available (e.g. a sandbox that opens the
        # URL on the host and forwards localhost back), use the loopback flow via that
        # hook. Otherwise fall back to manual OOB, or fail with config guidance.
        if open_browser and not _system_browser_available():
            if self._browser_open is not None:
                logger.info("No in-process browser; using browser_open hook for the loopback flow.")
                # open_browser stays True: _capture_code_via_local_server will route
                # the URL through the hook instead of webbrowser.open.
            elif self._code_prompt is not None:
                logger.info("No system browser detected; using manual OAuth (paste the code/URL).")
                return await self._authorize_manual(open_browser=False)
            else:
                raise RuntimeError(
                    "OAuth requires a browser to complete the loopback-callback flow, but no "
                    "system browser is available in this session (headless/remote). Configure "
                    "the MCP server for manual OAuth by adding to its server definition:\n"
                    "    oauth_manual: true\n"
                    "    oauth_open_browser: false\n"
                    "then reconnect and paste the authorization code or callback URL when prompted. "
                    "The paste prompt needs a host that supplies an oauth_code_prompt callback "
                    "(MCPManager.create_from_server(..., oauth_code_prompt=...)); without one, "
                    "manual OAuth cannot ask for the code."
                )

        try:
            code = await self._capture_code_via_local_server(open_browser)
        except Exception as e:
            raise RuntimeError(
                "OAuth browser callback failed before an authorization code was received. "
                "Retry the connection; if this persists, check that the browser can open "
                "localhost callback URLs from this session."
            ) from e

        if not code:
            raise RuntimeError("Authorization code not provided")

        return code

    async def _capture_code_via_local_server(self, open_browser: bool) -> str:
        """Start a temporary HTTP server on a dynamic OS-assigned port (RFC 8252 §7.3).

        Args:
            open_browser: Whether to automatically open the browser

        Returns:
            Authorization code extracted from the callback request

        Raises:
            RuntimeError: If the server times out or receives an error callback
        """
        parsed = urlparse(self.config.redirect_uri)
        host = parsed.hostname or "localhost"
        callback_path = parsed.path or "/callback"
        scheme = parsed.scheme or "http"
        # Use port from redirect_uri if specified, otherwise bind to port 0 for dynamic assignment
        requested_port = parsed.port if parsed.port is not None and parsed.port != 0 else 0

        received_code: list[str] = []
        error_info: list[str] = []
        done = asyncio.Event()
        loop = asyncio.get_running_loop()
        authorization_state: str | None = None

        class CallbackHandler(BaseHTTPRequestHandler):
            # Bound the ACCEPTED connection, not just the listening socket: a
            # client that never sends a request line must not block
            # ``rfile.readline()`` forever — ``server_close()`` does not close
            # accepted sockets, so an unbounded handler could outlive the
            # join timeout and leak the callback worker thread.
            timeout = 1.0

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass  # Silence request logs

            def do_GET(self) -> None:
                req_parsed = urlparse(self.path)
                if req_parsed.path != callback_path:
                    self.send_response(404)
                    self.end_headers()
                    return

                params = parse_qs(req_parsed.query)
                callback_state = (params.get("state") or [None])[0]
                expected_state = authorization_state
                valid_state = not (
                    expected_state is None
                    or callback_state is None
                    # Byte-compare: non-ASCII states (possible after percent
                    # decoding) must report invalid state, not raise TypeError
                    # out of do_GET and leave the flow hanging.
                    or not secrets.compare_digest(
                        callback_state.encode("utf-8"), expected_state.encode("utf-8")
                    )
                )
                if not valid_state:
                    # A stray callback must not terminate the pending login.
                    body = _html_page(
                        "Authorization Failed",
                        "<p style='color:red'>Invalid authorization state.</p>"
                        "<p>You can close this tab and retry.</p>",
                    )
                elif "error" in params:
                    error_info.append(params["error"][0])
                    body = _html_page(
                        "Authorization Failed",
                        f"<p style='color:red'>Error: {html.escape(params['error'][0])}</p>"
                        "<p>You can close this tab.</p>",
                    )
                elif "code" in params:
                    received_code.append(params["code"][0])
                    body = _html_page(
                        "Authorization Successful",
                        "<p style='color:green'>Success</p>"
                        "<p>You can close this tab and return to the application.</p>",
                    )
                else:
                    error_info.append("callback did not include an authorization code")
                    body = _html_page(
                        "Unexpected Response", "<p>No code received. You can close this tab.</p>"
                    )

                encoded = body.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                # The event loop may have been cancelled and closed while the
                # callback thread was handling a late browser request.
                if valid_state and not loop.is_closed():
                    loop.call_soon_threadsafe(done.set)

        # Bind to requested port (0 means OS picks a free port, RFC 8252 §7.3)
        server = HTTPServer((host, requested_port), CallbackHandler)
        thread: Thread | None = None

        def serve() -> None:
            try:
                while not done.is_set():
                    server.handle_request()
            except Exception as exc:
                # Cleanup can close the socket between the done check and
                # handle_request's selector registration. Suppress only shutdown.
                if not (done.is_set() and isinstance(exc, (OSError, ValueError))):
                    error_info.append(f"callback server failed ({type(exc).__name__}): {exc}")
                    # Wake the OAuth caller instead of leaving it to report a
                    # misleading timeout after the worker has already exited.
                    # A closed loop means its caller has already gone away.
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(done.set)
            finally:
                server.server_close()

        try:
            with contextlib.suppress(TimeoutError):
                # One deadline covers the entire asynchronous flow after binding,
                # including registration and application-provided browser hooks.
                async with asyncio.timeout(self.config.timeout):
                    actual_port = server.server_address[1]
                    server.timeout = 1.0  # Wake up every second to check for cancellation

                    # Build the redirect URI now that HTTPServer has bound the actual port.
                    # Dynamic registration happens while this server still owns the port, so
                    # no other process can claim it between port selection and callback bind.
                    actual_redirect_uri = f"{scheme}://{host}:{actual_port}{callback_path}"
                    self._actual_redirect_uri = actual_redirect_uri
                    await self._register_dynamic_client(actual_redirect_uri)
                    auth_url = self._build_authorization_url(redirect_uri=actual_redirect_uri)
                    authorization_state = self._authorization_state

                    logger.info(f"OAuth callback server listening on {actual_redirect_uri}")

                    # Run the blocking server loop in a thread (asyncio.to_thread is for one-shot
                    # functions, but this is a long-running loop that needs to run until done)
                    thread = Thread(target=serve, daemon=True, name="nooa-oauth-callback")
                    thread.start()

                    if open_browser:
                        opened = False
                        if self._browser_open is not None:
                            try:
                                opened = await self._browser_open(auth_url)
                            except Exception as e:
                                logger.warning(f"browser_open hook failed: {e}")
                            if opened:
                                logger.info("Opened authorization URL via browser_open hook")
                        if not opened:
                            try:
                                opened = webbrowser.open(auth_url)
                                if opened:
                                    logger.info("Opened browser for authorization")
                            except Exception as e:
                                logger.warning(f"Failed to open browser: {e}")
                            if not opened:
                                logger.info(f"Please visit: {auth_url}")
                    else:
                        logger.info(f"Please visit: {auth_url}")

                    await done.wait()
        finally:
            # Cover every exit after binding, including cancellation before the
            # worker starts and cancellation while the browser hook is pending.
            done.set()
            server.server_close()
            if thread is not None and thread.ident is not None:
                await asyncio.to_thread(thread.join, 2)

        if error_info:
            raise RuntimeError(f"OAuth authorization error: {error_info[0]}")
        if not received_code:
            raise RuntimeError(
                f"OAuth callback timed out — no authorization code received within {self.config.timeout} seconds"
            )

        logger.info("Authorization code captured automatically from callback")
        return received_code[0]

    async def exchange_code_for_token(self, code: str) -> OAuthToken:
        """Exchange authorization code for access token.

        Args:
            code: Authorization code from OAuth callback

        Returns:
            OAuth token

        Raises:
            RuntimeError: If token exchange fails
        """
        if not self._code_verifier:
            raise RuntimeError("Code verifier not set. Call authorize() first.")

        async with httpx2.AsyncClient() as client:
            # Use the redirect_uri that was actually sent to the authorization
            # server (may differ from config due to dynamic port selection).
            redirect_uri_used = self._actual_redirect_uri or self.config.redirect_uri
            normalized_redirect_uri = redirect_uri_used.rstrip("/")

            data = {
                "grant_type": "authorization_code",
                "code": code.strip(),
                "redirect_uri": normalized_redirect_uri,
                "client_id": self.config.client_id,
                "code_verifier": self._code_verifier,
            }

            if self.config.client_secret:
                data["client_secret"] = self.config.client_secret
            if self.config.resource:
                data["resource"] = self.config.resource

            try:
                response = await client.post(self.config.token_endpoint, data=data)
                response.raise_for_status()
                token_data = response.json()

                logger.info("Token exchange successful!")

                return OAuthToken(
                    access_token=token_data["access_token"],
                    token_type=token_data.get("token_type", "Bearer"),
                    expires_in=token_data.get("expires_in"),
                    refresh_token=token_data.get("refresh_token"),
                    obtained_at=time.time(),
                    client_id=self.config.client_id,
                    client_secret=self.config.client_secret,
                )
            except httpx2.HTTPStatusError as e:
                error_json = None
                try:
                    if e.response:
                        error_json = e.response.json()
                except Exception:
                    pass

                logger.error("Token exchange failed (HTTP %s)", e.response.status_code)

                # Provide helpful error message for common issues
                error_msg = f"Failed to exchange authorization code for token (HTTP {e.response.status_code})"
                if error_json and error_json.get("error") == "invalid_grant":
                    error_msg += (
                        "\nThe authorization code may have expired or already been used. "
                        "Authorization codes are typically valid for only a few minutes. "
                        "Please try the OAuth flow again to get a fresh code."
                    )
                raise RuntimeError(error_msg) from e

    async def client_credentials_token(self) -> OAuthToken:
        """Fetch a token via the non-interactive client_credentials grant.

        Machine-to-machine flow (RFC 6749 §4.4): no browser, no redirect, no
        user consent — just client_id/client_secret exchanged for a token. Used
        for headless/agent connects against servers that advertise it. Requires
        a client_secret (from config or dynamic registration).
        """
        if not self.config.client_id or not self.config.client_secret:
            raise RuntimeError(
                "client_credentials grant requires a client_id and client_secret. "
                "Provide oauth_client_id/oauth_client_secret in config, or use a server "
                "that supports dynamic client registration."
            )
        data = {
            "grant_type": "client_credentials",
            "client_id": self.config.client_id,
            "client_secret": self.config.client_secret,
        }
        if self.config.scope:
            data["scope"] = self.config.scope
        if self.config.resource:
            data["resource"] = self.config.resource

        async with httpx2.AsyncClient() as client:
            response = await client.post(self.config.token_endpoint, data=data, timeout=30.0)
            try:
                response.raise_for_status()
            except httpx2.HTTPStatusError as e:
                detail = e.response.text if e.response is not None else str(e)
                raise RuntimeError(
                    f"client_credentials token request failed "
                    f"(HTTP {e.response.status_code}): {detail}"
                ) from e
            td = response.json()
        if "access_token" not in td:
            raise RuntimeError(f"client_credentials token response missing 'access_token': {td}")
        return OAuthToken(
            access_token=td["access_token"],
            token_type=td.get("token_type", "Bearer"),
            expires_in=td.get("expires_in"),
            refresh_token=td.get("refresh_token"),
            obtained_at=time.time(),
            client_id=self.config.client_id,
            client_secret=self.config.client_secret,
        )

    async def complete_flow(self, open_browser: bool = True) -> OAuthToken:
        """Complete full OAuth flow: authorize and exchange code for token.

        Args:
            open_browser: Whether to automatically open browser

        Returns:
            OAuth token

        Raises:
            RuntimeError: If OAuth flow fails
        """
        try:
            logger.info("Starting OAuth authorization...")
            code = await self.authorize(open_browser=open_browser)
            logger.info(f"Authorization code received (length: {len(code)})")
            logger.info("Exchanging authorization code for token...")
            token = await self.exchange_code_for_token(code)
            logger.info("OAuth flow completed successfully")
            return token
        except Exception as e:
            logger.error("OAuth flow failed (%s)", type(e).__name__)
            raise


async def _discover_authorization_servers(client: httpx2.AsyncClient, server_url: str) -> list[str]:
    """Discover OAuth authorization servers for an MCP resource.

    Follows the RFC 9728 protected-resource-metadata flow:
      1. Make an unauthenticated request and read the ``resource_metadata``
         pointer from the ``WWW-Authenticate`` header (the canonical source —
         the metadata path is *not* a fixed suffix of the server URL).
      2. Fall back to probing well-known paths relative to the server URL for
         servers that don't emit the header.

    Returns the ``authorization_servers`` list, or ``[]`` if none were found.
    """
    metadata_urls: list[str] = []

    pointer = await _resource_metadata_pointer(client, server_url)
    if pointer:
        metadata_urls.append(pointer)

    # RFC 9728 §2.2: the well-known segment is inserted *before* the resource
    # path, not appended after it — e.g. https://host/.well-known/
    # oauth-protected-resource/mcp for a resource at https://host/mcp.
    parsed = urlparse(server_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    resource_path = parsed.path.rstrip("/")
    metadata_urls.extend(
        [
            f"{origin}/.well-known/oauth-protected-resource{resource_path}",
            f"{origin}/.well-known/oauth-authorization-server{resource_path}",
        ]
    )

    for url in metadata_urls:
        try:
            response = await client.get(url, timeout=5.0)
        except Exception:
            continue
        if response.status_code != 200:
            continue
        try:
            data = response.json()
        except Exception:
            continue
        servers = data.get("authorization_servers") or []
        if servers:
            return servers
        # Some servers return authorization-server metadata directly here.
        if data.get("authorization_endpoint") and data.get("token_endpoint"):
            issuer = data.get("issuer")
            if issuer:
                return [issuer]

    return []


async def _fetch_protected_resource_metadata(
    client: httpx2.AsyncClient, server_url: str
) -> dict[str, Any]:
    """Fetch RFC 9728 protected-resource metadata for ``server_url`` if available."""
    metadata_urls: list[str] = []
    pointer = await _resource_metadata_pointer(client, server_url)
    if pointer:
        metadata_urls.append(pointer)

    parsed = urlparse(server_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    resource_path = parsed.path.rstrip("/")
    metadata_urls.append(f"{origin}/.well-known/oauth-protected-resource{resource_path}")

    seen: set[str] = set()
    for url in metadata_urls:
        if url in seen:
            continue
        seen.add(url)
        try:
            response = await client.get(url, timeout=5.0)
        except Exception:
            continue
        if response.status_code != 200:
            continue
        try:
            data = response.json()
        except Exception:
            continue
        if isinstance(data, dict):
            return data
    return {}


async def _resource_metadata_pointer(client: httpx2.AsyncClient, server_url: str) -> str | None:
    """Read the RFC 9728 ``resource_metadata`` URL from a 401 challenge.

    MCP servers behind an OAuth gateway answer an unauthenticated request with
    ``401`` and a ``WWW-Authenticate: Bearer ... resource_metadata="<url>"``
    header. That URL is the only reliable way to locate the metadata document.
    """
    try:
        response = await client.post(
            server_url,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "nemo-oo-agents", "version": "0"},
                },
            },
            headers={"Accept": "application/json, text/event-stream"},
            timeout=5.0,
        )
    except Exception:
        return None

    # Only trust the pointer from a genuine auth challenge; a 200 with a stray
    # WWW-Authenticate header (e.g. from a validating proxy) must not redirect
    # discovery to the wrong metadata document.
    if response.status_code != 401:
        return None
    header = response.headers.get("www-authenticate", "")
    match = re.search(r'resource_metadata="([^"]+)"', header)
    return match.group(1) if match else None


async def _fetch_authorization_server_metadata(
    client: httpx2.AsyncClient, auth_server: str
) -> dict[str, Any]:
    """Fetch RFC 8414 authorization-server metadata for ``auth_server``.

    Probes the RFC 8414 §3.1 location (well-known segment before the issuer's
    path) first, then OpenID Connect discovery, then the legacy appended forms
    (OAuth before OpenID Connect, as before).
    Redirects are not followed, so no probe leaves ``auth_server``.
    """
    parsed = urlparse(auth_server)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    path = _full_path(auth_server).rstrip("/")  # keeps ``;`` parameters (``/t;trusted``)
    urls = [f"{origin}/.well-known/oauth-authorization-server{path}"]
    if path:
        urls.append(f"{origin}/.well-known/openid-configuration{path}")
    urls += [
        f"{auth_server}/.well-known/oauth-authorization-server",  # as before: OAuth first
        f"{auth_server}/.well-known/openid-configuration",
    ]
    for url in dict.fromkeys(urls):
        try:
            response = await client.get(url, timeout=5.0, follow_redirects=False)
        except Exception:
            continue
        if response.status_code == 200:
            try:
                metadata = response.json()
            except Exception:
                continue
            if isinstance(metadata, dict):  # RFC 8414 §3.2: a JSON object
                return metadata
    return {}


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


def _token_cache_path() -> Path:
    """Return the per-project token cache path (.nooa/mcp_tokens.json)."""
    base = os.environ.get("NEMO_OO_PROJECT_DIR") or os.getcwd()
    return Path(base) / ".nooa" / "mcp_tokens.json"


def _load_cached_token(server_url: str) -> OAuthToken | None:
    """Load a cached OAuth token for ``server_url`` if present and well-formed."""
    path = _token_cache_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    entry = data.get(server_url)
    if not isinstance(entry, dict) or "access_token" not in entry:
        return None
    return OAuthToken(
        access_token=entry["access_token"],
        token_type=entry.get("token_type", "Bearer"),
        expires_in=entry.get("expires_in"),
        refresh_token=entry.get("refresh_token"),
        obtained_at=entry.get("obtained_at", 0.0),
        client_id=entry.get("client_id"),
        client_secret=entry.get("client_secret"),
        issuer=entry.get("issuer"),
    )


def _save_cached_token(server_url: str, token: OAuthToken) -> None:
    """Persist ``token`` for ``server_url`` to the project token cache (chmod 600)."""
    path = _token_cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        data[server_url] = {
            "access_token": token.access_token,
            "token_type": token.token_type,
            "expires_in": token.expires_in,
            "refresh_token": token.refresh_token,
            "obtained_at": token.obtained_at,
            "client_id": token.client_id,
            "client_secret": token.client_secret,
            "issuer": token.issuer,
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        with contextlib.suppress(OSError):
            path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    except OSError as e:
        logger.warning(f"Could not persist MCP OAuth token cache: {e}")


async def _refresh_access_token(
    token_endpoint: str,
    client_id: str,
    refresh_token: str,
    client_secret: str | None = None,
    resource: str | None = None,
) -> OAuthToken | None:
    """Exchange a refresh token for a fresh access token, or None on failure."""
    data = {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
        "client_id": client_id,
    }
    if client_secret:
        data["client_secret"] = client_secret
    if resource:
        data["resource"] = resource
    try:
        async with httpx2.AsyncClient() as client:
            response = await client.post(token_endpoint, data=data, timeout=10.0)
            response.raise_for_status()
            td = response.json()
        return OAuthToken(
            access_token=td["access_token"],
            token_type=td.get("token_type", "Bearer"),
            expires_in=td.get("expires_in"),
            # Some servers omit a rotated refresh token; keep the existing one.
            refresh_token=td.get("refresh_token", refresh_token),
            obtained_at=time.time(),
            client_id=client_id,
            client_secret=client_secret,
        )
    except Exception as e:
        logger.info(f"Refresh token exchange failed ({e}); falling back to full auth")
        return None


async def handle_mcp_oauth(
    server_url: str,
    redirect_uri: str = "http://localhost:0/callback",
    client_id: str | None = None,
    client_secret: str | None = None,
    scope: str | None = None,
    open_browser: bool = True,
    manual: bool = False,
    code_prompt: "Callable[[str], Awaitable[str]] | None" = None,
    browser_open: "Callable[[str], Awaitable[bool]] | None" = None,
    use_cache: bool = True,
    timeout: float | None = None,
    authorization_server: str | None = None,
    interactive: bool = True,
) -> OAuthToken:
    """Handle OAuth flow for MCP server, reusing a cached token when possible.

    Resolution order:
      1. A non-expired cached access token for ``server_url`` is returned as-is.
      2. A cached refresh token is exchanged for a fresh access token.
      3. A full authorization flow runs — either the local-callback browser flow
         or, when ``manual=True``, the out-of-band (link + pasted code) flow for
         headless/remote sessions.

    Args:
        server_url: MCP server URL
        redirect_uri: OAuth redirect URI for the local-callback flow
        client_id: OAuth client ID (if not provided, may be discovered/registered)
        client_secret: OAuth client secret (enables the client_credentials grant)
        scope: OAuth scopes
        open_browser: Whether to automatically open the browser
        manual: Use the out-of-band (link + paste code) flow
        code_prompt: Async callback returning the pasted code (manual mode)
        browser_open: Async hook to open the auth URL in a reachable browser (host handoff)
        use_cache: Read/write the per-project token cache
        timeout: Maximum seconds for the OAuth flow itself
        authorization_server: The issuer ``client_secret`` belongs to. A configured
            secret is sent only to this authorization server (default: one on the MCP
            server's own origin); discovery naming another one is refused.
        interactive: False for unattended refresh: raise instead of starting a sign-in
            when no cached token, refresh or client_credentials grant gives a token.

    Credentials stay with the authorization server they belong to: a cached
    refresh token and client secret go only to the issuer that issued them, and
    the authorization server's metadata must name itself as issuer (RFC 8414).

    Returns:
        OAuthToken object containing the access token and metadata

    Raises:
        RuntimeError: If OAuth flow fails or endpoints cannot be discovered
    """

    auth_endpoint = None
    token_endpoint = None
    registration_endpoint = None
    grant_types: list[str] = []
    resource: str | None = None
    auth_server: str | None = None
    issuer: str | None = None

    async with httpx2.AsyncClient(follow_redirects=True) as client:
        resource_metadata = await _fetch_protected_resource_metadata(client, server_url)
        advertised_resource = resource_metadata.get("resource")
        if isinstance(advertised_resource, str) and advertised_resource:
            # RFC 9728 §3.3: the metadata describes this server, so a token for
            # another resource would be handed to it. Like the MCP SDK, accept the
            # server URL or a parent of it on the same origin (a gateway root).
            if not _resource_covers(advertised_resource, server_url):
                raise RuntimeError(
                    f"MCP server {server_url!r} claims to be resource {advertised_resource!r} "
                    "(RFC 9728 §3.3); refusing to authorize for it."
                )
            resource = advertised_resource
        if scope is None:
            scopes = resource_metadata.get("scopes_supported") or []
            if all(isinstance(s, str) for s in scopes):
                scope = " ".join(scopes) or None

        authorization_servers = resource_metadata.get("authorization_servers") or []
        if not authorization_servers:
            authorization_servers = await _discover_authorization_servers(client, server_url)
        if not authorization_servers and authorization_server:
            authorization_servers = [authorization_server]

        if authorization_servers:
            if not isinstance(authorization_servers, list) or not all(
                isinstance(s, str) for s in authorization_servers
            ):
                raise RuntimeError("OAuth discovery returned malformed authorization_servers.")
            pinned = authorization_server
            matching = (
                [s for s in authorization_servers if _same_server(pinned, s)]
                if pinned
                else authorization_servers
            )
            if not matching:
                raise RuntimeError(
                    f"MCP server {server_url!r} names OAuth authorization server(s) "
                    f"{authorization_servers!r}, not the configured {pinned!r}; "
                    "refusing to use them."
                )
            # The advertised spelling is the issuer identifier: metadata must name
            # it exactly (RFC 8414 §3.3) and cached tokens are bound to it. The
            # stripped form only builds request URLs.
            issuer = matching[0]
            auth_server = issuer.rstrip("/")
            if not _is_secure_url(auth_server):
                raise RuntimeError(
                    f"OAuth authorization server {auth_server!r} is not HTTPS; refusing to use it."
                )
            if (
                client_secret
                and not pinned
                and (not _origin(auth_server) or _origin(auth_server) != _origin(server_url))
            ):
                raise RuntimeError(
                    f"MCP server {server_url!r} names OAuth authorization server "
                    f"{auth_server!r} on another origin. A client secret passed to "
                    "handle_mcp_oauth is sent only to its own authorization server: "
                    "pass authorization_server= to name it."
                )
            metadata = await _fetch_authorization_server_metadata(client, auth_server)
            _check_authorization_server(issuer, metadata)
            auth_endpoint = metadata.get("authorization_endpoint") or auth_server + "/authorize"
            token_endpoint = metadata.get("token_endpoint") or auth_server + "/token"
            registration_endpoint = (
                metadata.get("registration_endpoint") or auth_server + "/register"
            )
            grant_types = metadata.get("grant_types_supported") or []

    # 1/2. Reuse a cached token (or refresh it) before prompting for auth again.
    if use_cache:
        cached = _load_cached_token(server_url)
        if cached and not cached.is_expired():
            logger.info("Using cached MCP OAuth token")
            return cached
        refresh_client_id = client_id or (cached.client_id if cached else None)
        # A refresh token and client secret go only to the issuer that issued them:
        # a server now naming another authorization server, or a token cached
        # without its issuer (before this was recorded, or by an older nooa),
        # gets a fresh sign-in.
        same_issuer = bool(cached and issuer and cached.issuer == issuer)
        if cached and same_issuer and cached.refresh_token and token_endpoint and refresh_client_id:
            refreshed = await _refresh_access_token(
                token_endpoint,
                refresh_client_id,
                cached.refresh_token,
                cached.client_secret,
                resource,
            )
            if refreshed:
                refreshed.issuer = issuer
                logger.info("Refreshed MCP OAuth token from cache")
                _save_cached_token(server_url, refreshed)
                return refreshed

    final_client_id = client_id
    final_client_secret = client_secret

    if not final_client_id and not registration_endpoint:
        raise RuntimeError(
            "client_id is required but could not be discovered, and the OAuth server "
            "did not advertise a dynamic client registration endpoint. Please provide "
            "oauth_client_id in .mcp.json or contact the MCP server administrator."
        )

    if auth_endpoint is None or token_endpoint is None:
        raise ValueError(
            "OAuth discovery failed: missing authorization/token endpoint. "
            "The OAuth server did not provide the required endpoints."
        )

    config = OAuthConfig(
        authorization_endpoint=auth_endpoint,
        token_endpoint=token_endpoint,
        client_id=final_client_id,
        client_secret=final_client_secret,
        redirect_uri=redirect_uri,
        scope=scope,
        resource=resource,
        registration_endpoint=registration_endpoint,
        # Caller-supplied timeout overrides the OAuthConfig default (300s); this
        # is the single authoritative OAuth wait — the local callback server's
        # serve loop polls every 1s and exits on it, so there is no orphaned
        # thread to leak.
        **({"timeout": timeout} if timeout is not None else {}),
    )

    handler = OAuthHandler(
        config, manual=manual, code_prompt=code_prompt, browser_open=browser_open
    )

    # Prefer the non-interactive client_credentials grant when the server
    # advertises it. It needs no browser/redirect/user consent, so it's the
    # right path for headless/agent connects (and for servers like maas-nvbugs
    # that reject the OOB redirect used by the manual authorization_code flow).
    # Dynamic registration (run inside the auth flows) supplies the client_secret.
    if "client_credentials" in grant_types:
        if config.client_secret is None and config.registration_endpoint:
            await handler._register_dynamic_client(redirect_uri)
        if config.client_id and config.client_secret:
            logger.info("Using client_credentials grant (non-interactive)")
            token = await handler.client_credentials_token()
            token.issuer = issuer
            if use_cache:
                _save_cached_token(server_url, token)
            return token

    if not interactive:
        raise RuntimeError(
            f"MCP server {server_url!r} needs a new OAuth sign-in: no cached token "
            "could be used or refreshed."
        )
    token = await handler.complete_flow(open_browser=open_browser)
    token.issuer = issuer
    if use_cache:
        _save_cached_token(server_url, token)
    return token
