# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCP sign-in through the MCP SDK's ``OAuthClientProvider``.

The SDK does the OAuth work: discovery of the authorisation server, dynamic
client registration, PKCE, token refresh, and a new sign-in when the server
answers 401. ``DiscoveringOAuthClientProvider`` adds what the SDK leaves out:
discovery before a refresh (a refresh token and client secret go only to the
issuer that issued them, also after a restart), HTTPS (or loopback http) for
every OAuth request and endpoint, the token endpoint on the authorisation
server's origin, a strict protected-resource check, an optional pinned
authorisation server, and ``interactive=False`` (``SignInRequired`` instead of
a sign-in nobody can answer). This module supplies the pieces the SDK asks for:

- ``FileTokenStorage`` keeps tokens and client registrations in
  ``~/.config/nooa/mcp_oauth.json`` (readable by the user only), one entry
  per server URL; a ``client_credentials`` (machine) entry is kept under its
  own key (``machine_token_key``), which readers of sign-ins never look up.
- ``PastedSignIn`` is the redirect and callback handler pair. It never opens
  a browser. It keeps the sign-in link for the host to show; the person
  opens it, signs in, and pastes the address the browser was sent to (it
  fails to load; only its ``code`` and ``state`` matter).
- ``LoopbackCallback`` catches that address instead when the host's client
  opens the link on this machine (ACP URL elicitation): a one-off listener
  on ``127.0.0.1:<ephemeral port>/callback`` that hands it to
  ``PastedSignIn.complete``.
- ``BrowserSignIn`` is the pair for a direct caller
  (``MCPManager.create_from_server``): it opens the system browser (or the
  caller's ``browser_open`` hook) on a loopback listener, or asks the caller's
  ``code_prompt`` for the pasted address.
- ``AuthorizedHTTPClient`` is a core ``MCPBaseClient`` whose HTTP requests
  go through the provider.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import hmac
import html
import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
import webbrowser
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlencode, urlsplit

import anyio
import httpx2
from mcp import ClientSession
from mcp.client.auth import OAuthClientProvider
from mcp.client.auth import utils as oauth_utils
from mcp.client.auth.exceptions import OAuthFlowError
from mcp.client.auth.extensions.client_credentials import ClientCredentialsOAuthProvider
from mcp.client.auth.utils import (
    build_oauth_authorization_server_metadata_discovery_urls,
    build_protected_resource_metadata_discovery_urls,
    create_oauth_metadata_request,
    extract_resource_metadata_from_www_auth,
    handle_auth_metadata_response,
    handle_protected_resource_response,
)
from mcp.client.sse import sse_client
from mcp.shared.auth import (
    AuthorizationCodeResult,
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthToken,
)
from mcp.shared.exceptions import MCPError
from mcp.types import REQUEST_TIMEOUT
from pydantic import AnyUrl

from nooa._platform import require_posix
from nooa.paths import get_user_dir

from .client import MCPBaseClient, SessionWatch, open_watched_session
from .oauth import (
    _check_authorization_server,
    _full_path,
    _is_secure_url,
    _normalize_pasted_callback,
    _origin,
    _resource_covers,
    _same_server,
    _system_browser_available,
)

logger = logging.getLogger(__name__)

# Where the browser is sent after sign-in. Nothing listens there: the person
# copies the address from the browser. Some gateways reject 127.0.0.1.
DEFAULT_REDIRECT_URI = "http://localhost/callback"
# How long a sign-in waits for the pasted redirect address.
SIGN_IN_TIMEOUT_SECONDS = 600.0


def token_file() -> Path:
    """The user's MCP token file: ``~/.config/nooa/mcp_oauth.json``."""
    return get_user_dir("mcp_oauth.json")


# The OAuth grants a cache entry can belong to. ``client_credentials`` is a machine identity
# (configured client ID and secret, no person); an entry never switches from one to the other.
OAuthGrant = Literal["authorization_code", "client_credentials"]
GRANTS: tuple[str, ...] = ("authorization_code", "client_credentials")


def machine_token_key(server_url: str) -> str:
    """The cache key of ``server_url``'s ``client_credentials`` (machine) entry.

    A person's sign-in is keyed by the bare URL. A machine token lives elsewhere so that
    no reader keyed by the URL (an older Atom, which knows no grants) takes it for a
    person's sign-in. A URL contains no space, so this key never equals one.
    """
    return f"client_credentials {server_url}"


def _bound_issuer(value: Any) -> str | None:
    """An issuer binding as read from the cache: ``None`` unless a non-blank string.

    An empty or whitespace-only ``issuer`` proves nothing about who issued a credential, so
    it counts as no binding at all (never as a binding that every check then skips).
    """
    return value if isinstance(value, str) and value.strip() else None


def _entry_generation(entry: dict[str, Any]) -> str | None:
    """The credential generation of a cache entry: ``None`` for no entry at all.

    An entry written before generations existed has ``""``: it still differs from a
    forgotten (deleted) entry and from any later registration's generation.
    """
    if not entry:
        return None
    generation = entry.get("generation")
    return generation if isinstance(generation, str) and generation else ""


def _entry_grant(entry: dict[str, Any]) -> str | None:
    """The grant whose credentials an entry holds; ``None`` if it holds none yet.

    Entries from before grants were recorded hold authorization-code credentials.
    """
    grant = entry.get("grant")
    if grant in GRANTS:
        return grant
    if entry.get("tokens") or entry.get("client_info"):
        return "authorization_code"
    return None


def as_metadata_discovery_urls(auth_server_url: str | None, server_url: str) -> list[str]:
    """Where to look for authorisation-server metadata, in order, for sign-in and refresh.

    ``auth_server_url`` is the issuer (``None`` without protected-resource metadata: the MCP
    server's origin, the 2025-03-26 legacy path). The RFC 8414 §3.1 URL first (well-known
    segment inserted before the issuer's path, ``;`` path parameters kept), then OpenID
    Connect discovery inserted the same way, then the legacy appended forms (OAuth before
    OpenID Connect). The SDK's own list drops ``;`` parameters and the appended OAuth form.
    """
    issuer = auth_server_url or _origin_issuer(server_url)
    parsed = urlsplit(issuer)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    path = _full_path(issuer).rstrip("/")
    urls = [f"{origin}/.well-known/oauth-authorization-server{path}"]
    if path:
        urls.append(f"{origin}/.well-known/openid-configuration{path}")
    urls += [
        f"{origin}{path}/.well-known/oauth-authorization-server",
        f"{origin}{path}/.well-known/openid-configuration",
    ]
    return list(dict.fromkeys(urls))


_UNCHECKED: Any = object()  # bind_token_writes: no generation check (a direct caller)


@dataclass
class _TokenWrite:
    """What a provider binds a token save to (``FileTokenStorage.bind_token_writes``)."""

    issuer: str | None
    client_id: str | None
    generation: Any
    saved: dict[str, Any]


def _new_generation() -> str:
    return uuid.uuid4().hex


class FileTokenStorage:
    """The SDK's ``TokenStorage`` for one server, kept in a JSON file.

    Each server URL has an entry with its tokens, the time the access token
    expires and the client registration. An access token that has expired is
    handed to the SDK without its value when a refresh token exists, so the
    SDK refreshes it instead of sending it and signing in again.

    ``client_id`` is a client registered in advance (``oauth_client_id`` in
    the server's settings); it is used when no registration is stored. Its
    ``client_secret``, if any, is bound to ``authorization_server`` (default:
    the MCP server's own origin): the provider never sends it to another one.

    Cooperating POSIX writers serialize whole-file read/derive/replace with
    an advisory flock on a stable 0600 sidecar (which must not be removed
    while writers are active). Readers see atomically published snapshots.
    """

    def __init__(
        self,
        server_url: str,
        path: Path | None = None,
        *,
        client_id: str | None = None,
        redirect_uri: str = DEFAULT_REDIRECT_URI,
        client_secret: str | None = None,
        authorization_server: str | None = None,
        grant: OAuthGrant = "authorization_code",
    ) -> None:
        if grant not in GRANTS:
            raise ValueError(f"Unsupported OAuth grant {grant!r}; use one of {GRANTS}")
        if grant == "client_credentials" and (not client_id or not client_secret):
            raise ValueError(
                "The client_credentials OAuth grant needs a configured client ID and secret"
            )
        self.server_url = server_url
        self.path = path or token_file()
        self.grant = grant
        # The entry's key in the file: the URL for a sign-in, a separate key for a machine.
        self._key = machine_token_key(server_url) if grant == "client_credentials" else server_url
        self._client_id = client_id
        self._client_secret = client_secret if client_id is not None else None
        # The issuer a configured secret belongs to: the pinned authorisation server, else
        # one on the MCP server's own origin.
        self._client_issuer = authorization_server or _origin_issuer(server_url)
        self.redirect_uri = redirect_uri
        self._token_write: ContextVar[_TokenWrite | None] = ContextVar(
            "mcp_token_write", default=None
        )
        # Where a provider's flow learns the generation its own registration created.
        self._registration_write: ContextVar[dict[str, Any] | None] = ContextVar(
            "mcp_registration_write", default=None
        )

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _entry(self) -> dict[str, Any]:
        entry = self._read().get(self._key)
        return entry if isinstance(entry, dict) else {}

    def _open_lock(self) -> int:
        # Lock a stable sidecar, not the replaced JSON inode. Separate opens
        # also serialize threads/providers in one process (Linux flock).
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            os.fchmod(fd, 0o600)
        except BaseException:
            os.close(fd)
            raise
        return fd

    @contextmanager
    def _transaction(self):
        # The platform guard first: ``fcntl`` does not exist on native Windows.
        require_posix("The MCP sign-in token cache")
        import fcntl

        fd = self._open_lock()
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    @asynccontextmanager
    async def _async_transaction(self):
        # No blocking executor waiter survives cancellation. Locks cover only
        # local read/derive/replace, never network I/O or the human callback.
        require_posix("The MCP sign-in token cache")
        import fcntl

        fd = self._open_lock()
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.01)
            yield
        finally:
            os.close(fd)

    def _update_locked(self, **fields: Any) -> dict[str, Any]:
        data = self._read()
        entry = data.get(self._key)
        data[self._key] = {**(entry if isinstance(entry, dict) else {}), **fields}
        self._write(data)
        return data[self._key]

    def _update(self, **fields: Any) -> None:
        with self._transaction():
            self._update_locked(**fields)

    async def update(self, **fields: Any) -> dict[str, Any]:
        async with self._async_transaction():
            return self._update_locked(**fields)

    @contextmanager
    def bind_token_writes(
        self, issuer: str | None, client_id: str | None = None, *, generation: Any = _UNCHECKED
    ):
        """Bind an SDK token save and capture its exact published snapshot.

        ``client_id``: the client the tokens were issued to. The save is refused
        (``TokenRegistrationChanged``) when the stored registration is another
        client's by then (a concurrent sign-in registered again).

        ``generation``: the credential generation the provider loaded (or its own
        registration created). The save is refused when the entry's generation is no
        longer that one: it was forgotten (deleted) or replaced by a new registration
        meanwhile, so a late renewal can neither republish deleted credentials nor merge
        into a successor's entry.

        This context holds no file lock. ContextVar isolates providers sharing
        storage, and set_tokens takes the short transaction only when saving.
        """
        saved: dict[str, Any] = {}
        token = self._token_write.set(
            _TokenWrite(_bound_issuer(issuer), client_id, generation, saved)
        )
        try:
            yield saved
        finally:
            self._token_write.reset(token)

    @contextmanager
    def capture_registration(self):
        """Capture the generation a registration saved in this context creates (``generation``)."""
        captured: dict[str, Any] = {}
        token = self._registration_write.set(captured)
        try:
            yield captured
        finally:
            self._registration_write.reset(token)

    def _write(self, data: dict[str, Any]) -> None:
        """Replace a transaction's snapshot; callers must hold the sidecar lock."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=".mcp_oauth.")
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(data, stream, indent=2)
            os.chmod(temporary, 0o600)
            os.replace(temporary, self.path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def clear_tokens(self) -> None:
        """Forget only tokens/expiry; retain client registration and both issuer bindings."""
        with self._transaction():
            self._clear_tokens_locked()

    def _clear_tokens_locked(self) -> None:
        data = self._read()
        entry = data.get(self._key)
        if isinstance(entry, dict):
            data[self._key] = {
                key: value for key, value in entry.items() if key not in {"tokens", "expires_at"}
            }
            self._write(data)

    async def invalidate(self, expected: dict[str, Any]) -> dict[str, Any] | None:
        """Clear only the credential snapshot used by this provider.

        Return a concurrent winner without changing it. Comparing the entire
        entry includes token value, absolute expiry and registration/bindings;
        unrelated URL writes do not cause a spurious conflict.
        """
        async with self._async_transaction():
            current = self._entry()
            if current != expected:
                return current
            self._clear_tokens_locked()
            return None

    def forget_auth(self) -> None:
        """Forget this URL's local credentials and binding, not remotely revoke tokens.

        Callers must first drain all providers using this URL. Configuration,
        including a configured client ID, is deliberately not changed. Both grants'
        entries go: the person's sign-in and the machine token.
        """
        # An active same-URL provider in another process can still subsequently
        # publish *its own* credentials. The registry only drains local owners;
        # this transaction prevents unrelated URL writes resurrecting this one.
        with self._transaction():
            data = self._read()
            keys = [
                key for key in (self.server_url, machine_token_key(self.server_url)) if key in data
            ]
            for key in keys:
                del data[key]
            if keys:
                self._write(data)

    async def get_tokens(self) -> OAuthToken | None:
        return self._tokens_from_entry(self._entry())

    @staticmethod
    def _tokens_from_entry(entry: dict[str, Any]) -> OAuthToken | None:
        try:
            tokens = OAuthToken.model_validate(entry["tokens"])
        except (KeyError, ValueError):
            return None
        expires_at = entry.get("expires_at")
        if isinstance(expires_at, int | float) and time.time() >= expires_at:
            if not tokens.refresh_token:
                return None
            return tokens.model_copy(update={"access_token": ""})
        return tokens

    def get_token_expiry(self) -> float | None:
        """The persisted absolute deadline, not a restarted ``expires_in`` clock."""
        expires_at = self._entry().get("expires_at")
        return expires_at if isinstance(expires_at, int | float) else None

    def get_issuer(self) -> str | None:
        """Issuer binding for credentials saved by Atom; older caches have none."""
        return _bound_issuer(self._entry().get("issuer"))

    def get_client_issuer(self) -> str | None:
        """Preserve SDK-native binding even when loading through an older model."""
        client_info = self._entry().get("client_info")
        return _bound_issuer(client_info.get("issuer") if isinstance(client_info, dict) else None)

    def get_generation(self) -> str | None:
        """This URL's credential generation (``None``: no entry; ``""``: an older entry)."""
        return _entry_generation(self._entry())

    def check_grant(self, entry: dict[str, Any]) -> None:
        """Refuse an entry holding another grant's credentials: grants are never switched."""
        held = _entry_grant(entry)
        if held is not None and held != self.grant:
            raise OAuthFlowError(
                f"The cached OAuth sign-in for {self.server_url!r} was made with the {held} "
                f"grant, not the configured {self.grant}; forget it before switching grants."
            )

    async def set_tokens(self, tokens: OAuthToken) -> None:
        # ``expires_in=0`` is an immediate deadline; only an omitted one means none.
        expires_at = time.time() + tokens.expires_in if tokens.expires_in is not None else None
        fields = {
            "tokens": tokens.model_dump(mode="json"),
            "expires_at": expires_at,
            "grant": self.grant,
        }
        if self.grant == "client_credentials":
            # A machine token belongs to the configured client that obtained it; a provider
            # configured with another client ID must not reuse it (``_initialize``).
            fields["client_id"] = self._client_id
        binding = self._token_write.get()
        if binding and binding.issuer is not None:
            fields["issuer"] = binding.issuer
        async with self._async_transaction():
            current_entry = self._entry()
            if binding and binding.generation is not _UNCHECKED:
                if _entry_generation(current_entry) != binding.generation:
                    # Forgotten, or replaced by a new registration, since it was loaded.
                    raise TokenRegistrationChanged(
                        "These sign-in credentials were forgotten or replaced meanwhile; "
                        "the tokens were not saved"
                    )
            if binding and binding.client_id is not None:
                current = self._client_from_entry(current_entry)
                if current is None or current.client_id != binding.client_id:
                    # Tokens are stored only with the registration that obtained them.
                    raise TokenRegistrationChanged(
                        "Another sign-in replaced the client registration meanwhile; "
                        "these tokens were not saved"
                    )
            self.check_grant(current_entry)
            if not _entry_generation(current_entry):
                fields["generation"] = _new_generation()
            entry = self._update_locked(**fields)
        if binding:
            binding.saved["entry"] = entry

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        return self._client_from_entry(self._entry())

    def _client_from_entry(self, entry: dict[str, Any]) -> OAuthClientInformationFull | None:
        stored = entry.get("client_info")
        if self.grant != "client_credentials" and isinstance(stored, dict):
            # A blank issuer is no binding: the SDK must see ``None``, not an issuer "".
            if "issuer" in stored and _bound_issuer(stored.get("issuer")) is None:
                stored = {**stored, "issuer": None}
            try:
                return OAuthClientInformationFull.model_validate(stored)
            except ValueError:
                pass
        if self._client_id is None:
            return None
        if self._client_secret is None:
            return OAuthClientInformationFull(
                client_id=self._client_id,
                redirect_uris=[self.redirect_uri],  # type: ignore[list-item]
                token_endpoint_auth_method="none",
            )
        # SEP-2352 binding: the SDK and the provider refuse it for any other issuer.
        return OAuthClientInformationFull(
            client_id=self._client_id,
            client_secret=self._client_secret,
            redirect_uris=[self.redirect_uri],  # type: ignore[list-item]
            token_endpoint_auth_method="client_secret_post",
            issuer=self._client_issuer,
        )

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        async with self._async_transaction():
            entry = self._entry()
            self.check_grant(entry)
            fields: dict[str, Any] = {
                "client_info": client_info.model_dump(mode="json"),
                "grant": self.grant,
            }
            tokens = entry.get("tokens")
            previous = entry.get("client_info")
            previous_issuer = _bound_issuer(
                previous.get("issuer") if isinstance(previous, dict) else None
            )
            if (
                previous_issuer
                and previous.get("client_id") == client_info.client_id
                and not _bound_issuer(fields["client_info"].get("issuer"))
            ):
                # An older SDK model must not erase the native issuer when
                # round-tripping the very same registration.
                fields["client_info"]["issuer"] = previous_issuer
            new_registration = not isinstance(previous, dict) or (
                previous.get("client_id") != client_info.client_id
            )
            if isinstance(previous, dict) and previous.get("client_id") != client_info.client_id:
                # A new registration (use_redirect_uri dropped the old one):
                # the old client's tokens must not be refreshed with its id.
                fields.update(tokens=None, expires_at=None)
            if (
                isinstance(tokens, dict)
                and tokens.get("refresh_token")
                and not _bound_issuer(entry.get("issuer"))
            ):
                # SDK step-up may persist a registration before new tokens.
                # Derive this binding from the same locked snapshot we update.
                if previous_issuer:
                    fields["issuer"] = previous_issuer
            if new_registration or not _entry_generation(entry):
                # A new registration starts a new credential generation: a provider holding
                # the previous one can no longer save tokens here.
                fields["generation"] = _new_generation()
            saved = self._update_locked(**fields)
        captured = self._registration_write.get()
        if captured is not None:
            captured["generation"] = _entry_generation(saved)


def _origin_issuer(server_url: str) -> str:
    """The MCP server's origin as an issuer identifier (``scheme://host[:port]``)."""
    parsed = urlsplit(server_url)
    return f"{parsed.scheme}://{parsed.netloc}"


def same_state(expected: str | None, state: str | None) -> bool:
    """Whether a callback's ``state`` is the waiting sign-in's (constant time, any text)."""
    if not expected or not state:
        return False
    return hmac.compare_digest(expected.encode(), state.encode())


class TokenRegistrationChanged(OAuthFlowError):
    """A token response belongs to a client registration that is no longer the stored one."""


class SignInTimeoutError(TimeoutError):
    """The human callback deadline expired (distinct from a network timeout)."""


class _ThreadSafeEvent:
    """An event that any thread may set and any event loop may wait for.

    A sign-in's redirect runs where the OAuth flow runs: on the host's loop while a server
    connects, on a tool's session owner (another thread) when a kept session signs in again.
    The host waits for it on its own loop.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._set = False
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []

    def is_set(self) -> bool:
        return self._set

    def set(self) -> None:
        with self._lock:
            self._set = True
            waiters, self._waiters = self._waiters, []
        for loop, waiter in waiters:
            try:
                loop.call_soon_threadsafe(_wake, waiter)
            except RuntimeError:  # its loop closed meanwhile
                pass

    def clear(self) -> None:
        self._set = False

    async def wait(self) -> bool:
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._set:
                return True
            waiter: asyncio.Future[None] = loop.create_future()
            self._waiters.append((loop, waiter))
        try:
            await waiter
        finally:
            with self._lock:
                if (loop, waiter) in self._waiters:
                    self._waiters.remove((loop, waiter))
        return True


def _wake(waiter: asyncio.Future[None]) -> None:
    if not waiter.done():
        waiter.set_result(None)


class PastedSignIn:
    """Redirect and callback handlers for a sign-in the person completes by pasting.

    ``redirect`` starts a flow: it keeps the sign-in link in ``url`` and
    sets ``url_ready`` (cleared when that flow's ``callback`` ends); the host
    shows the link. ``complete`` takes the address the browser
    ended on and hands its ``code`` and ``state`` to ``callback``, which the
    SDK awaits. ``callback`` gives up after ``timeout`` seconds.
    """

    def __init__(self, *, timeout: float = SIGN_IN_TIMEOUT_SECONDS) -> None:
        self.url: str | None = None
        # Thread-safe, both: the flow may run on a session owner's thread, the host elsewhere.
        self.url_ready = _ThreadSafeEvent()
        self._timeout = timeout
        self._waiting = False
        # The loopback listener catching this sign-in's redirect, if any.
        self.listener: LoopbackCallback | None = None
        # When the current flow's link was handed out: ``timeout`` counts from there.
        self._started: float | None = None
        # A URL-mode sign-in was tried for this handler pair (only its first one).
        self.url_mode_tried = False
        self._budgets: dict[asyncio.Timeout, float] = {}
        self._pasted: concurrent.futures.Future[tuple[str, str | None, str | None]] = (
            concurrent.futures.Future()
        )

    @property
    def state(self) -> str | None:
        """The ``state`` of the last sign-in's link (its redirect carries it back), or ``None``.

        Kept once the address came back (``answered``) and after the sign-in
        succeeded, so a later paste of that address is still recognised;
        ``None`` once it was cancelled or timed out.
        """
        if self.url is None:
            return None
        return parse_qs(urlsplit(self.url).query).get("state", [None])[0]

    @property
    def answered(self) -> bool:
        """Whether the current flow got its address (or ended): ``complete`` would refuse it."""
        return self._pasted.done()

    async def redirect(self, url: str) -> None:
        # One handler pair serves every sign-in of the client's lifetime (a
        # 401 after the first one starts another flow): each flow waits for
        # its own pasted address, never the previous flow's code and state.
        if self._pasted.done():
            self._pasted = concurrent.futures.Future()
        self._started = time.monotonic()
        self.url = url
        self.url_ready.set()

    def _remaining(self) -> float:
        """Seconds left of this flow's ``timeout`` (one deadline from ``redirect`` on)."""
        if self._started is None:
            return self._timeout
        return max(0.0, self._timeout - (time.monotonic() - self._started))

    def _timed_out(self) -> SignInTimeoutError:
        self.cancel()
        minutes = self._timeout / 60
        waited = f"{minutes:g} minutes" if minutes >= 1 else f"{self._timeout:g} seconds"
        return SignInTimeoutError(
            f"the sign-in was not finished within {waited}; approve or connect the "
            "server again for a new sign-in link"
        )

    async def callback(self) -> AuthorizationCodeResult:
        self._waiting = True
        loop = asyncio.get_running_loop()
        for budget in self._budgets:
            if budget.expired():
                continue
            deadline = budget.when()
            if deadline is not None:
                self._budgets[budget] = max(0.0, deadline - loop.time())
                budget.reschedule(None)
        try:
            code, state, issuer = await asyncio.wait_for(
                asyncio.shield(asyncio.wrap_future(self._pasted)), self._remaining()
            )
            return AuthorizationCodeResult(code=code, state=state, iss=issuer)
        except TimeoutError:
            raise self._timed_out() from None
        except asyncio.CancelledError:
            self.cancel()
            raise
        finally:
            self._waiting = False
            self.url_ready.clear()
            self.close_listener()
            for budget, remaining in self._budgets.items():
                if not budget.expired():
                    budget.reschedule(loop.time() + remaining)

    @asynccontextmanager
    async def response_budget(self, seconds: float) -> AsyncGenerator[asyncio.Timeout, None]:
        """An MCP response deadline, paused only while awaiting human input.

        HTTPX enforces only the connect deadline. The SDK's own response
        deadline cannot be paused, so the authorized session uses this one.
        """
        async with asyncio.timeout(None if self._waiting else seconds) as budget:
            self._budgets[budget] = seconds
            try:
                yield budget
            finally:
                self._budgets.pop(budget, None)

    def cancel(self) -> None:
        """Invalidate a callback belonging to a stopped or expired connection."""
        self._pasted.cancel()
        self.url = None
        self.close_listener()

    def close_listener(self) -> None:
        """Stop this sign-in's loopback listener, if any (repeatable)."""
        if self.listener is not None:
            self.listener.close()

    def fail(self, error: BaseException) -> None:
        """End a waiting callback with ``error`` (the browser came back without a code)."""
        if not self._pasted.done():
            self._pasted.set_exception(error)

    def complete(self, pasted: str) -> None:
        """Take the pasted redirect address; ``ValueError`` if it holds no code."""
        # The future of the flow that passes this check: a new flow may replace ``_pasted`` while
        # the address is parsed, and must not get this one's code.
        waiting = self._pasted
        if waiting.done():
            raise ValueError("This sign-in is no longer waiting; connect again to start a new one.")
        value = pasted.strip()
        quoted = re.search(r"curl\s+['\"]([^'\"]+)['\"]", value)
        if quoted:
            value = quoted.group(1)
        query = parse_qs(urlsplit(value).query)
        if "error" in query:
            detail = query.get("error_description", [""])[0]
            raise ValueError(
                "The sign-in was refused: " + query["error"][0] + (f": {detail}" if detail else "")
            )
        code = query.get("code", [""])[0]
        if not code:
            raise ValueError(
                "The pasted address has no authorisation code; paste the full address "
                "the browser was sent to after signing in."
            )
        try:
            # RFC 9207: the issuer the authorisation server names in its redirect, if any; the
            # SDK checks it against the issuer it expects.
            waiting.set_result((code, query.get("state", [None])[0], query.get("iss", [None])[0]))
        except concurrent.futures.InvalidStateError:
            # Stopped (timed out, closed) on its flow's thread since the check above.
            raise ValueError(
                "This sign-in is no longer waiting; connect again to start a new one."
            ) from None


_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title></head>
<body style="font-family: sans-serif; margin: 3em"><p>{text}</p></body></html>
"""
# How long the listener waits for one request's head (a stalled connection).
_REQUEST_HEAD_SECONDS = 10.0


class LoopbackCallback:
    """A one-off listener on ``127.0.0.1:<ephemeral port>/callback`` for one sign-in.

    ``start`` binds it and sets ``redirect_uri``. The first ``GET /callback``
    whose ``state`` is the waiting sign-in's goes to ``signin.complete`` (the
    SDK checks it again and exchanges the code); the browser gets a short page,
    and the listener closes. Any other request gets "not found" and the
    listener keeps waiting. A matching address without a code, or with an
    ``error``, fails the sign-in. ``PastedSignIn`` also closes it when its sign-in ends
    (completed, cancelled or timed out). Neither the address nor its code is
    logged.
    """

    def __init__(self, signin: PastedSignIn, server_name: str) -> None:
        self._signin = signin
        self._server_name = server_name
        self._server: asyncio.Server | None = None
        self._closed = False
        self._path = "/callback"
        self.redirect_uri: str | None = None

    @property
    def closed(self) -> bool:
        return self._closed

    async def start(self, host: str = "127.0.0.1", port: int = 0, path: str = "/callback") -> str:
        """Bind the listener; return its redirect address. ``OSError`` if it cannot bind.

        ``host`` names the address in the redirect (``localhost`` binds ``127.0.0.1``);
        ``port`` 0 lets the system pick one.
        """
        self._server = await asyncio.start_server(
            self._handle, "127.0.0.1" if host == "localhost" else host, port
        )
        bound = self._server.sockets[0].getsockname()[1]
        self._path = path or "/callback"
        self.redirect_uri = f"http://{host}:{bound}{self._path}"
        self._signin.listener = self
        return self.redirect_uri

    def close(self) -> None:
        """Stop listening (repeatable); a request being answered still gets its page."""
        self._closed = True
        if self._server is not None:
            self._server.close()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            try:
                async with asyncio.timeout(_REQUEST_HEAD_SECONDS):
                    line = await reader.readline()
                    for _ in range(100):  # the headers; nothing in them matters
                        header = await reader.readline()
                        if header in (b"\r\n", b"\n", b""):
                            break
            except (TimeoutError, ValueError, ConnectionError):
                return
            parts = line.decode("latin-1").split()
            if self._closed or len(parts) < 2 or parts[0] != "GET":
                await self._reply(writer, 404, "Not found", "Nothing is waiting here.")
                return
            target = urlsplit(parts[1])
            state = parse_qs(target.query).get("state", [None])[0]
            # Only the waiting sign-in's own redirect may end it: another
            # local process reaching the port must not.
            if target.path != self._path or not same_state(self._signin.state, state):
                await self._reply(writer, 404, "Not found", "Nothing is waiting here.")
                return
            self.close()
            name = html.escape(self._server_name)
            try:
                self._signin.complete(f"{self.redirect_uri}?{target.query}")
            except ValueError as exc:
                self._signin.fail(exc)
                await self._reply(
                    writer,
                    400,
                    "Sign-in failed",
                    f"Signing in to {name} did not work: {html.escape(str(exc))}",
                )
                return
            # The SDK still checks the response and exchanges the code.
            await self._reply(
                writer,
                200,
                "Sign-in response received",
                f"Sign-in response for {name} received. Return to the client for the result.",
            )
        except Exception:  # a broken browser connection must not end the sign-in task
            logger.debug("The sign-in callback listener could not answer a request")
        finally:
            writer.close()

    @staticmethod
    async def _reply(writer: asyncio.StreamWriter, status: int, title: str, text: str) -> None:
        body = _PAGE.format(title=title, text=text).encode()
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found"}[status]
        writer.write(
            (
                f"HTTP/1.1 {status} {reason}\r\n"
                "Content-Type: text/html; charset=utf-8\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Cache-Control: no-store\r\n"
                "Connection: close\r\n\r\n"
            ).encode()
            + body
        )
        with suppress(ConnectionError):
            await writer.drain()


class BrowserSignIn(PastedSignIn):
    """Sign-in handlers for a direct caller such as ``MCPManager.create_from_server``.

    ``prepare`` (the provider's ``before_sign_in``) picks how the browser comes back:

    - a ``LoopbackCallback`` on ``redirect_uri`` (port 0: any free port) when a browser can
      reach it: ``redirect`` opens the link with ``browser_open`` (the caller's hook), else the
      system browser (``open_browser``), else logs it;
    - otherwise (``manual``, or no browser and no hook) the person pastes the address the
      browser ended on (or the bare code) into ``code_prompt``, which ``callback`` awaits.
      Without a ``code_prompt`` that sign-in fails with what to configure.
    """

    def __init__(
        self,
        *,
        redirect_uri: str = "http://127.0.0.1:0/callback",
        open_browser: bool = True,
        manual: bool = False,
        code_prompt: Callable[[str], Awaitable[str]] | None = None,
        browser_open: Callable[[str], Awaitable[bool]] | None = None,
        server_name: str = "the MCP server",
        timeout: float = SIGN_IN_TIMEOUT_SECONDS,
    ) -> None:
        super().__init__(timeout=timeout)
        self._redirect_uri = redirect_uri
        self._open_browser = open_browser
        self._manual = manual
        self._code_prompt = code_prompt
        self._browser_open = browser_open
        self._server_name = server_name
        self._pasting = False

    def _loopback(self) -> tuple[str, int, str] | None:
        """Host, port and path of a loopback ``redirect_uri`` a browser can come back to."""
        if self._manual:
            return None
        parsed = urlsplit(self._redirect_uri)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
            return None
        if self._open_browser and self._browser_open is None and not _system_browser_available():
            return None
        return parsed.hostname, parsed.port or 0, parsed.path or "/callback"

    def _paste_redirect(self) -> str:
        """Where the browser goes when the person pastes: the configured fixed address.

        Only port 0 (any free port, for the loopback listener) is a placeholder; a
        configured address without a port (``http://localhost/oauth-return``) is sent
        unchanged, as a pre-registered client's redirect URI must match exactly.
        """
        parsed = urlsplit(self._redirect_uri)
        return self._redirect_uri if parsed.port != 0 else DEFAULT_REDIRECT_URI

    async def prepare(self, provider: DiscoveringOAuthClientProvider) -> None:
        """Choose this sign-in's redirect address and tell ``provider``."""
        loopback = self._loopback()
        if loopback is not None:
            try:
                provider.use_redirect_uri(
                    await LoopbackCallback(self, self._server_name).start(*loopback)
                )
                self._pasting = False
                return
            except OSError as exc:
                if self._code_prompt is None:
                    raise OAuthFlowError(
                        f"The OAuth sign-in callback listener could not start: {exc}"
                    ) from exc
                logger.warning("No loopback listener for the sign-in; paste the address")
        if self._code_prompt is None:
            raise OAuthFlowError(
                "OAuth requires a browser to complete the loopback-callback flow, but no "
                "system browser is available in this session (headless/remote), or the server "
                "is configured with oauth_manual: true. Manual OAuth needs a host that supplies "
                "an oauth_code_prompt callback (MCPManager.create_from_server(..., "
                "oauth_code_prompt=...)) to read the pasted address."
            )
        provider.use_redirect_uri(self._paste_redirect())
        self._pasting = True

    async def redirect(self, url: str) -> None:
        await super().redirect(url)
        if self._pasting or self.listener is None or self.listener.closed:
            return
        opened = False
        if self._browser_open is not None:
            try:
                # The hook's time counts against the sign-in's one deadline.
                async with asyncio.timeout(self._remaining()):
                    opened = await self._browser_open(url)
            except TimeoutError:
                raise self._timed_out() from None
            except Exception as exc:
                logger.warning("browser_open hook failed: %s", type(exc).__name__)
        if not opened and self._open_browser:
            with suppress(Exception):
                opened = webbrowser.open(url)
        if not opened:
            logger.info("Please visit: %s", url)

    async def callback(self) -> AuthorizationCodeResult:
        url = self.url
        if not self._pasting or self._code_prompt is None or url is None:
            return await super().callback()
        asking = asyncio.create_task(self._ask(url))
        try:
            return await super().callback()
        finally:
            asking.cancel()

    async def _ask(self, url: str) -> None:
        """Hand the pasted address (or bare code) to ``complete``; a failure ends the sign-in."""
        try:
            assert self._code_prompt is not None
            value = _normalize_pasted_callback(await self._code_prompt(url))
            if value and not urlsplit(value).query:
                # A bare code carries no ``state``: it answers this very link (PKCE binds it).
                value = f"{self._paste_redirect()}?" + urlencode(
                    {"code": value, "state": self.state or ""}
                )
            self.complete(value)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.fail(exc)


class SignInRequired(OAuthFlowError):
    """The server needs a new sign-in, and the provider may not start one (``interactive=False``).

    Raised before any sign-in step: no browser link, no dynamic client registration.
    """


async def strict_resource_check(server_url: str, resource: str | None) -> None:
    """``validate_resource_url`` for the SDK: the PRM ``resource`` must be ``server_url`` or a
    path parent of it on the same origin, query and ``;`` path parameters included (RFC 9728
    §3.3). The SDK's own check ignores both."""
    if resource and not _resource_covers(resource, server_url):
        raise OAuthFlowError(
            f"MCP server {server_url!r} claims to be resource {resource!r} (RFC 9728 §3.3); "
            "refusing to authorize for it."
        )


class RefreshMetadataAbsent(OAuthFlowError):
    """PRM candidates are genuinely absent; validated same-origin manual auth is safe.

    This is not a parser failure or a transient discovery error, and must not
    be used to authorize migration to another issuer.
    """


class DiscoveringOAuthClientProvider(OAuthClientProvider):
    """SDK OAuth with discovery before refresh.

    Drive the SDK generator rather than copying its OAuth flow: its lock,
    PKCE, scope handling, client authentication and token parsing stay intact.
    Only refresh requests and the first resource 401 are intercepted. Discovery
    uses SDK parsers/resource validation and never sends credentials. A refresh
    requires discovered metadata, never the SDK's resource-origin /token guess.
    """

    # Awaited right before the SDK starts a sign-in (a 401, or a 403 asking
    # for more scope): the host may pick that sign-in's redirect address with
    # ``use_redirect_uri``. ``None``: the redirect address stays as it is.
    before_sign_in: Callable[[], Awaitable[None]] | None = None
    # Called when a flow that awaited ``before_sign_in`` ends, however it ends (the callback
    # came back, discovery failed, the connection was cancelled): the host releases what
    # ``before_sign_in`` set up, such as a loopback listener. ``None``: nothing to release.
    after_sign_in: Callable[[], None] | None = None

    def __init__(
        self,
        *args: Any,
        authorization_server: str | None = None,
        interactive: bool = True,
        **kwargs: Any,
    ) -> None:
        """``authorization_server``: the only one this provider uses (a discovery naming
        others fails). ``interactive=False``: a 401 that a refresh cannot answer raises
        ``SignInRequired`` instead of starting a sign-in. ``validate_resource_url``
        defaults to ``strict_resource_check``."""
        kwargs.setdefault("validate_resource_url", strict_resource_check)
        super().__init__(*args, **kwargs)
        self.authorization_server = authorization_server
        self.interactive = interactive
        storage = self.context.storage
        # The grant comes with the storage: an entry holds one grant's credentials only.
        self.grant: OAuthGrant = (
            storage.grant if isinstance(storage, FileTokenStorage) else "authorization_code"
        )
        # client_credentials: token requests only from metadata for the configured secret's
        # issuer (the pinned AS, else the MCP server's origin), as the SDK's provider does.
        self._issuer = storage._client_issuer if isinstance(storage, FileTokenStorage) else None
        # The credential generation this provider loaded or its registration created.
        self._generation: str | None = None
        self._checked_metadata: Any = None
        # HTTP status of the last refresh that failed without refusing the credentials.
        self._refresh_failed_status: int | None = None
        # An explicit ``scope`` (``oauth_scope``): the SDK's scope selection on a 401 replaces
        # ``client_metadata.scope`` with the discovered one (or ``None``); a sign-in asks for
        # the configured scope instead (a 403 step-up keeps the SDK's union, which holds it).
        self._configured_scope: str | None = self.context.client_metadata.scope
        self._step_up = False

    def _select_authorization_server(self, advertised: list[str]) -> str:
        """The pinned authorisation server if one is set (it must be advertised), else the
        first; either must be HTTPS (or loopback http)."""
        pinned = self.authorization_server
        if pinned:
            matching = [server for server in advertised if _same_server(pinned, server)]
            if not matching:
                raise OAuthFlowError(
                    f"MCP server {self.context.server_url!r} names OAuth authorization "
                    f"server(s) {advertised!r}, not the configured {pinned!r}; refusing to use them."
                )
            chosen = matching[0]
        else:
            chosen = advertised[0]
        if not _is_secure_url(chosen.rstrip("/")):
            raise OAuthFlowError(
                f"OAuth authorization server {chosen!r} is not HTTPS; refusing to use it."
            )
        return chosen

    def _check_metadata(self) -> None:
        """Every endpoint of the discovered AS metadata HTTPS (or loopback http), and its token
        endpoint on the AS origin (``oauth._check_authorization_server``); once per document."""
        metadata = self.context.oauth_metadata
        if metadata is None or metadata is self._checked_metadata:
            return
        issuer = self.context.auth_server_url or str(metadata.issuer)
        try:
            _check_authorization_server(issuer, metadata.model_dump(mode="json", exclude_none=True))
        except RuntimeError as exc:
            raise OAuthFlowError(str(exc)) from None
        self._checked_metadata = metadata

    def _check_outgoing(self, outgoing: httpx2.Request) -> None:
        """Refuse an OAuth request (discovery, registration, token) that would leave HTTPS."""
        server_url = self.context.server_url
        if not _is_secure_url(server_url):
            raise OAuthFlowError(f"MCP server {server_url!r} is not HTTPS; refusing OAuth for it.")
        url = str(outgoing.url)
        if not _is_secure_url(url):
            raise OAuthFlowError(f"OAuth request to {_origin(url) or url!r} is not HTTPS; refused.")
        self._check_metadata()

    def use_redirect_uri(self, redirect_uri: str) -> None:
        """Send the next sign-in's browser to ``redirect_uri``.

        The authorization link and the token exchange both read the client
        metadata, so they use the same address. A stored registration that
        does not list it is dropped, so the SDK registers the client again
        (not done for a client ID configured in advance).
        """
        self.context.client_metadata.redirect_uris = [AnyUrl(redirect_uri)]
        storage = self.context.storage
        if isinstance(storage, FileTokenStorage):
            storage.redirect_uri = redirect_uri
        client = self.context.client_info
        if client is None or (
            isinstance(storage, FileTokenStorage)
            and storage._client_id is not None
            and client.client_id == storage._client_id
        ):
            return
        registered = {str(uri) for uri in client.redirect_uris or ()}
        if str(AnyUrl(redirect_uri)) not in registered:
            self.context.client_info = None

    async def _initialize(self) -> None:
        storage = self.context.storage
        if not isinstance(storage, FileTokenStorage):
            await super()._initialize()
            return
        # All credential components must come from one atomically published
        # snapshot, not tokens from A and registration/expiry from B.
        entry = storage._entry()
        storage.check_grant(entry)  # never use (or replace) another grant's credentials
        self._credentials_entry = entry
        self._generation = _entry_generation(entry)
        tokens = storage._tokens_from_entry(entry)
        if storage.grant == "client_credentials" and entry.get("client_id") != storage._client_id:
            # A machine token is reused only by the configured client it was issued to; one
            # with no recorded client (or another's) gets a new token for this client.
            tokens = None
        client = entry.get("client_info")
        # A blank issuer is no binding (``_bound_issuer``), on the token and the registration.
        bound = _bound_issuer(entry.get("issuer")) is not None or (
            isinstance(client, dict) and _bound_issuer(client.get("issuer")) is not None
        )
        if tokens is not None and tokens.refresh_token and not bound:
            # A refresh token with no recorded issuer (an older cache: neither the
            # token nor its registration is bound) is never refreshed: nothing
            # proves which AS issued it. It signs in again.
            tokens = tokens.model_copy(update={"refresh_token": None})
            if not tokens.access_token:
                tokens = None
        self.context.current_tokens = tokens
        self.context.client_info = storage._client_from_entry(entry)
        expiry = entry.get("expires_at")
        self.context.token_expiry_time = expiry if isinstance(expiry, int | float) else None
        self._initialized = True

    def _is_cimd_client(self) -> bool:
        # URL-shaped registered IDs are not CIMD: only exact configured identity.
        return bool(
            self.context.client_info
            and self.context.client_metadata_url is not None
            and self.context.client_info.client_id == self.context.client_metadata_url
        )

    def _cached_issuer_bindings(self) -> tuple[str | None, str | None]:
        """Bindings of the loaded credentials, never a concurrent disk winner."""
        storage = self.context.storage
        if not isinstance(storage, FileTokenStorage):
            return None, None
        entry = getattr(self, "_credentials_entry", None)
        if entry is None:
            entry = storage._entry()
        client = entry.get("client_info")
        native = client.get("issuer") if isinstance(client, dict) else None
        return _bound_issuer(entry.get("issuer")), _bound_issuer(native)

    def _validate_cached_issuer(self, expected: str, *, refresh: bool) -> None:
        token_issuer, cached_native_issuer = self._cached_issuer_bindings()
        native_issuer = _bound_issuer(getattr(self.context.client_info, "issuer", None))
        if self.context.client_info is not None and not oauth_utils.credentials_match_issuer(
            self.context.client_info, expected, self.context.client_metadata_url
        ):
            raise OAuthFlowError("Cached client credentials belong to another issuer")
        # CIMD client identity is portable, but a known refresh-token issuer is not.
        for binding in (native_issuer, cached_native_issuer):
            if binding and (refresh or not self._is_cimd_client()):
                if not oauth_utils.issuers_match(binding, expected):
                    raise OAuthFlowError("Cached credentials belong to another issuer")
        if token_issuer and (refresh or not self._is_cimd_client()):
            if not oauth_utils.issuers_match(token_issuer, expected):
                raise OAuthFlowError(
                    "Authorization server changed; cached credentials cannot be reused"
                )

    async def _validate_resource_match(self, metadata: Any) -> None:
        """Guard full SDK rediscovery before the SDK can drop a bound registration."""
        await super()._validate_resource_match(metadata)
        self._validate_cached_issuer(self._advertised_issuer(metadata), refresh=False)

    def _advertised_issuer(self, metadata: Any) -> str:
        """The authorisation server this provider uses from PRM ``metadata``."""
        return self._select_authorization_server(
            [str(server) for server in metadata.authorization_servers]
        )

    def _check_pin(self, issuer: str) -> None:
        """Refuse ``issuer`` when another authorisation server is pinned (the no-PRM path)."""
        pinned = self.authorization_server
        if pinned and not _same_server(pinned, issuer):
            raise OAuthFlowError(
                f"MCP server {self.context.server_url!r} publishes no protected-resource "
                f"metadata, so its own origin {issuer!r} would be the OAuth authorization "
                f"server, not the configured {pinned!r}; refusing to use it."
            )

    def _expected_issuer(self) -> str:
        """Validate before the SDK's automatic issuer-clearing/registration step."""
        expected = super()._expected_issuer()
        if self.context.auth_server_url is None:
            self._check_pin(expected)
        self._validate_cached_issuer(expected, refresh=False)
        return expected

    async def _clear_tokens(self, *, reuse_winner: bool = False) -> bool:
        """Invalidate only this provider's snapshot, never a concurrent winner."""
        storage = self.context.storage
        winner = None
        if isinstance(storage, FileTokenStorage):
            winner = await storage.invalidate(self._credentials_entry)
        self.context.clear_tokens()
        if reuse_winner and winner and self._accept_winner(winner):
            return True
        return False

    def _accept_winner(self, entry: dict[str, Any]) -> bool:
        """Reuse only unexpired, scope-sufficient tokens with the same client/AS.

        Resource and AS metadata were validated by refresh discovery. Unknown
        bindings, changed registrations and portable CIMD IDs do not justify
        trusting another issuer's token. A rejected winner is left on disk.
        """
        storage = self.context.storage
        if not isinstance(storage, FileTokenStorage) or self.context.oauth_metadata is None:
            return False
        if entry.get("client_info") != self._credentials_entry.get("client_info"):
            return False
        if _entry_generation(entry) != self._generation:
            return False  # forgotten and signed in again, or registered again, meanwhile
        expected = str(self.context.oauth_metadata.issuer)
        client = entry.get("client_info")
        # Raw None == None (or equal malformed entries) cannot prove who the
        # winner's token was issued to. Do not use configured-client fallback.
        try:
            persisted_client = OAuthClientInformationFull.model_validate(client)
        except ValueError:
            return False
        if (
            not persisted_client.client_id
            or self.context.client_info is None
            or persisted_client.client_id != self.context.client_info.client_id
        ):
            return False
        native = client.get("issuer") if isinstance(client, dict) else None
        bindings = [
            value for value in (entry.get("issuer"), native) if _bound_issuer(value) is not None
        ]
        if not bindings or any(
            not oauth_utils.issuers_match(value, expected) for value in bindings
        ):
            return False
        tokens = storage._tokens_from_entry(entry)
        expiry = entry.get("expires_at")
        if (
            tokens is None
            or not tokens.access_token
            or not isinstance(expiry, int | float)
            or not time.time() < expiry
        ):
            return False
        required = set((self.context.client_metadata.scope or "").split())
        previous_tokens = self._credentials_entry.get("tokens")
        previous_scope = previous_tokens.get("scope") if isinstance(previous_tokens, dict) else None
        if isinstance(previous_scope, str):
            required.update(previous_scope.split())
        if not required.issubset(set((tokens.scope or "").split())):
            return False
        self.context.current_tokens = tokens
        self.context.token_expiry_time = expiry
        self._credentials_entry = entry
        self._generation = _entry_generation(entry)
        return True

    @staticmethod
    async def _parse_prm(response: httpx2.Response) -> Any:
        """SDK-parse PRM, distinguishing genuine 404/410 absence from all failures."""
        if response.status_code in (404, 410):
            return None
        if response.status_code != 200:
            raise OAuthFlowError(
                f"Protected-resource discovery failed: HTTP {response.status_code}"
            )
        metadata = await handle_protected_resource_response(response)
        if metadata is None:
            raise OAuthFlowError("Invalid protected-resource metadata")
        return metadata

    @staticmethod
    async def _parse_asm(response: httpx2.Response) -> Any:
        """SDK-parse AS metadata without treating malformed JSON or outages as absence."""
        if response.status_code in (404, 410):
            return None
        if response.status_code != 200:
            raise OAuthFlowError(
                f"Authorization-server discovery failed: HTTP {response.status_code}"
            )
        _, metadata = await handle_auth_metadata_response(response)
        if metadata is None:
            raise OAuthFlowError("Invalid authorization-server metadata")
        return metadata

    def _validate_issuer(self) -> None:
        metadata = self.context.oauth_metadata
        expected = self.context.auth_server_url or self.context.get_authorization_base_url(
            self.context.server_url
        )
        if metadata is None or not oauth_utils.issuers_match(str(metadata.issuer), expected):
            raise OAuthFlowError("Authorization metadata issuer does not match discovery")
        self._validate_cached_issuer(expected, refresh=False)

    async def _perform_authorization(self) -> httpx2.Request:
        # The SDK's resource check is retained; also bind AS metadata to PRM.
        if self.context.oauth_metadata is not None or any(self._cached_issuer_bindings()):
            self._validate_issuer()
        # Before the link goes to a browser: its endpoint must be served securely too.
        if not _is_secure_url(self.context.server_url):
            raise OAuthFlowError(
                f"MCP server {self.context.server_url!r} is not HTTPS; refusing OAuth for it."
            )
        self._check_metadata()
        if self._configured_scope and not self._step_up:
            self.context.client_metadata.scope = self._configured_scope
        if self.grant == "client_credentials":
            # The SDK's client_credentials token request: no browser, no registration. It is
            # built only from metadata for the configured secret's issuer.
            return await ClientCredentialsOAuthProvider._exchange_token_client_credentials(self)  # type: ignore[arg-type]
        return await super()._perform_authorization()

    async def _refresh_token(self) -> httpx2.Request:
        request = await super()._refresh_token()
        self._refresh_pending = True
        return request

    @staticmethod
    async def _refresh_rejects_credentials(response: httpx2.Response) -> bool:
        """Recognize an auth rejection, not an outage or a broken token response.

        Retain HTTPX's buffered response for the SDK driver to read again.
        Only inspect a small OAuth error document; never include its body or
        credentials in diagnostics.
        """
        if response.status_code not in (400, 401, 403):
            return False
        body = await response.aread()
        if len(body) > 8192:
            return False
        try:
            payload = json.loads(body)
        except ValueError:
            return False
        error = payload.get("error") if isinstance(payload, dict) else None
        return error in ("invalid_grant", "invalid_client", "unauthorized_client", "access_denied")

    async def _handle_refresh_response(self, response: httpx2.Response) -> bool:
        storage = self.context.storage
        if isinstance(storage, FileTokenStorage):
            issuer = (
                str(self.context.oauth_metadata.issuer) if self.context.oauth_metadata else None
            )
            client_id = self.context.client_info.client_id if self.context.client_info else None
            try:
                with storage.bind_token_writes(
                    issuer, client_id, generation=self._generation
                ) as saved:
                    refreshed = await super()._handle_refresh_response(response)
            except TokenRegistrationChanged:
                # Forgotten or replaced meanwhile: this renewal is not saved; reload next time.
                self.context.clear_tokens()
                self._initialized = False
                raise
            if refreshed:
                self._credentials_entry = saved["entry"]
                self._generation = _entry_generation(saved["entry"])
            elif await self._refresh_rejects_credentials(response):
                refreshed = await self._clear_tokens(reuse_winner=True)
            else:
                # The SDK clears its in-memory token on a failed response.
                # Retain the exact persisted deadline/scope/refresh token for
                # a later connection, without an automatic refresh retry here.
                self.context.clear_tokens()
                self._initialized = False  # A later connection reloads the saved tokens.
                self._refresh_failed_status = response.status_code
        else:
            refreshed = await super()._handle_refresh_response(response)
        # Reading/parsing/saving the response is part of the owning refresh.
        # On failure/cancellation, leave the flag for that flow's cleanup.
        self._refresh_pending = False
        return refreshed

    async def _handle_token_response(self, response: httpx2.Response) -> None:
        storage = self.context.storage
        if isinstance(storage, FileTokenStorage):
            issuer = (
                str(self.context.oauth_metadata.issuer) if self.context.oauth_metadata else None
            )
            client_id = self.context.client_info.client_id if self.context.client_info else None
            try:
                with storage.bind_token_writes(
                    issuer, client_id, generation=self._generation
                ) as saved:
                    await super()._handle_token_response(response)
            except BaseException:
                # Another sign-in won (``TokenRegistrationChanged``), or the save failed after
                # the SDK installed the token: drop the unsaved token, reload storage next time.
                self.context.clear_tokens()
                self._initialized = False
                raise
            self._credentials_entry = saved["entry"]
            self._generation = _entry_generation(saved["entry"])
        else:
            await super()._handle_token_response(response)

    async def _discover_for_refresh(
        self, challenge: httpx2.Response | None
    ) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        hint = extract_resource_metadata_from_www_auth(challenge) if challenge else None
        # Rediscover rather than trusting an endpoint from a previous 401.
        self.context.protected_resource_metadata = None
        self.context.oauth_metadata = None
        self.context.auth_server_url = None
        for attempt in range(2 if challenge is None else 1):
            for url in build_protected_resource_metadata_discovery_urls(
                hint, self.context.server_url
            ):
                response = yield create_oauth_metadata_request(url)
                prm = await self._parse_prm(response)
                if prm:
                    await self._validate_resource_match(prm)
                    self.context.protected_resource_metadata = prm
                    self.context.auth_server_url = self._advertised_issuer(prm)
                    break
            if self.context.protected_resource_metadata is not None:
                break
            if attempt == 0 and challenge is None:
                # Some servers publish PRM only at the challenge's custom URL.
                # Probe without bearer tokens, client secrets or request payload.
                challenge = yield httpx2.Request("GET", self.context.server_url)
                hint = extract_resource_metadata_from_www_auth(challenge)
        absent_prm = self.context.protected_resource_metadata is None
        expected = self.context.auth_server_url or self.context.get_authorization_base_url(
            self.context.server_url
        )
        if absent_prm:
            self._check_pin(expected)
        # No PRM is not evidence that an alternate cached issuer moved to the
        # resource origin. Both bindings must match even for portable CIMD IDs.
        self._validate_cached_issuer(expected, refresh=True)

        for url in as_metadata_discovery_urls(
            self.context.auth_server_url, self.context.server_url
        ):
            response = yield create_oauth_metadata_request(url)
            metadata = await self._parse_asm(response)
            if metadata:
                self.context.oauth_metadata = metadata
                self._validate_issuer()
                break
        if self.context.oauth_metadata is None:
            raise OAuthFlowError("Cannot refresh without authorization-server metadata")
        if absent_prm:
            # A legacy server without PRM: its same-origin AS metadata was validated above
            # (issuer, endpoints, pin). The refresh token goes there only when it is bound to
            # exactly that issuer; an unbound one (nothing proves who issued it) signs in again.
            token_issuer, _ = self._cached_issuer_bindings()
            if token_issuer is None or not oauth_utils.issuers_match(
                token_issuer, str(self.context.oauth_metadata.issuer)
            ):
                raise RefreshMetadataAbsent("Protected-resource metadata is absent")
            pinned = self.authorization_server
            if pinned and not _same_server(pinned, str(self.context.oauth_metadata.issuer)):
                raise RefreshMetadataAbsent("Protected-resource metadata is absent")

    # The SDK's ``async_auth_flow`` wraps ``_auth_flow`` with its redirect-origin guard: keep it.
    def _auth_flow(
        self, request: httpx2.Request
    ) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        return self._guard_requests(
            request, self._drive_sdk_flow(request, super()._auth_flow(request))
        )

    async def _guard_requests(
        self, request: httpx2.Request, flow: AsyncGenerator[httpx2.Request, httpx2.Response]
    ) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        """Check each OAuth request (``_check_outgoing``) before it is sent, and that the
        resource request carries the provider's bearer token only over HTTPS (or loopback)."""
        try:
            outgoing = await anext(flow)
            while True:
                if outgoing is not request:
                    self._check_outgoing(outgoing)
                elif self._carries_our_token(outgoing) and not _is_secure_url(str(outgoing.url)):
                    raise OAuthFlowError(
                        f"MCP server {_origin(str(outgoing.url)) or str(outgoing.url)!r} is not "
                        "HTTPS; refusing to send it an OAuth access token."
                    )
                response = yield outgoing
                outgoing = await flow.asend(response)
        except StopAsyncIteration:
            return
        finally:
            await flow.aclose()

    def _carries_our_token(self, request: httpx2.Request) -> bool:
        tokens = self.context.current_tokens
        return bool(
            tokens
            and tokens.access_token
            and request.headers.get("Authorization") == f"Bearer {tokens.access_token}"
        )

    async def _guard_full_discovery(
        self,
        pending: httpx2.Request,
        response: httpx2.Response,
        prm_urls: list[str],
        asm_urls: list[str],
    ) -> None:
        """Validate SDK rediscovery responses before resuming its generator.

        In particular the final absent PRM response must be guarded *before*
        the SDK clears an issuer-mismatched client in its origin fallback.
        SDK parsers and resource validation remain authoritative.
        """
        if prm_urls and str(pending.url) == prm_urls[0]:
            prm_urls.pop(0)
            metadata = await self._parse_prm(response)
            if metadata is not None:
                await self._validate_resource_match(metadata)
                prm_urls.clear()
                issuer = self._advertised_issuer(metadata)
            elif prm_urls:
                return
            else:
                issuer = None
                origin = self.context.get_authorization_base_url(self.context.server_url)
                self._validate_cached_issuer(origin, refresh=True)
            asm_urls[:] = [
                str(httpx2.URL(url))
                for url in build_oauth_authorization_server_metadata_discovery_urls(
                    issuer, self.context.server_url
                )
            ]
        elif asm_urls and str(pending.url) == asm_urls[0]:
            asm_urls.pop(0)
            metadata = await self._parse_asm(response)
            if metadata is not None:
                expected = self.context.auth_server_url or self.context.get_authorization_base_url(
                    self.context.server_url
                )
                if not oauth_utils.issuers_match(str(metadata.issuer), expected):
                    raise OAuthFlowError("Authorization metadata issuer does not match discovery")
                self._validate_cached_issuer(expected, refresh=False)
                asm_urls.clear()
            elif not asm_urls:
                # A configured client secret is bound too (``FileTokenStorage``): never let the
                # SDK fall back to the resource origin's /authorize and /token with it.
                configured = _bound_issuer(getattr(self.context.client_info, "issuer", None))
                if any(self._cached_issuer_bindings()) or configured:
                    raise OAuthFlowError("Cannot authorize bound credentials without AS metadata")

    async def _resume(
        self, flow: AsyncGenerator[httpx2.Request, httpx2.Response], response: httpx2.Response
    ) -> httpx2.Request:
        """Resume the SDK flow; adopt the generation a registration it saves creates."""
        storage = self.context.storage
        if not isinstance(storage, FileTokenStorage):
            return await flow.asend(response)
        with storage.capture_registration() as captured:
            try:
                return await flow.asend(response)
            finally:
                if "generation" in captured:
                    self._generation = captured["generation"]

    async def _drive_sdk_flow(
        self, request: httpx2.Request, flow: AsyncGenerator[httpx2.Request, httpx2.Response]
    ) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        """Drive each SDK yield in its original slot; never transport guessed refreshes."""
        refresh_attempted = False
        started = False
        prm_urls: list[str] = []
        asm_urls: list[str] = []
        asm_probed = False  # this discovery's AS metadata candidates were probed
        prepared = False  # ``before_sign_in`` ran in this flow: ``after_sign_in`` releases it
        try:
            pending = await anext(flow)  # SDK initialization and lock acquisition.
            started = True  # Only this flow may clean up state while owning the SDK lock.
            # The SDK's first non-resource request is a proactive refresh. Its
            # generator is suspended at the refresh-response yield, not resource.
            if pending is not request:
                self._refresh_failed_status = None
                discovery = self._discover_for_refresh(None)
                absent = False
                try:
                    discovery_request = await anext(discovery)
                    while True:
                        discovery_response = yield discovery_request
                        discovery_request = await discovery.asend(discovery_response)
                except StopAsyncIteration:
                    pass
                except RefreshMetadataAbsent:
                    absent = True
                finally:
                    await discovery.aclose()
                refresh_attempted = True
                if absent:
                    await self._clear_tokens()
                    request.headers.pop("Authorization", None)
                    # This refresh request was NEVER sent. Resume the SDK with
                    # a failed refresh, then send its actual unauthenticated
                    # resource yield and feed back that resource's real response.
                    pending = await self._resume(flow, httpx2.Response(400, request=pending))
                    # That synthetic answer is no token-endpoint outage: sign-in recovery stays.
                    self._refresh_failed_status = None
                else:
                    pending = await self._refresh_token()

            while True:
                if pending is not request and asm_urls and str(pending.url) == asm_urls[0]:
                    # The SDK's AS metadata request (its URL list drops ``;`` path parameters
                    # and the appended OAuth form): probe the shared candidate list instead,
                    # and hand the SDK the first answer that is not "not found" (its parser
                    # and issuer check, and ``_guard_full_discovery``, judge it). Its other
                    # candidates get "not found" without a request.
                    response = httpx2.Response(404, request=pending)
                    if not asm_probed:
                        asm_probed = True
                        for url in as_metadata_discovery_urls(
                            self.context.auth_server_url, self.context.server_url
                        ):
                            probe = yield create_oauth_metadata_request(url)
                            if probe.status_code not in (404, 410):
                                response = probe
                                break
                else:
                    response = yield pending
                if (
                    pending is request
                    and response.status_code == 401
                    and refresh_attempted
                    and self._refresh_failed_status is not None
                ):
                    # The proactive refresh hit a token endpoint outage (the saved tokens stay
                    # on disk for the next connection), so the resource saw no bearer: report
                    # the outage rather than start a sign-in, as the on-demand refresh does.
                    raise OAuthFlowError(
                        f"The OAuth token refresh failed: HTTP {self._refresh_failed_status}; "
                        "try again later."
                    )
                if (
                    pending is request
                    and response.status_code == 401
                    and not refresh_attempted
                    and self.context.can_refresh_token()
                ):
                    refresh_attempted = True
                    discovery = self._discover_for_refresh(response)
                    absent = False
                    try:
                        discovery_request = await anext(discovery)
                        while True:
                            discovery_response = yield discovery_request
                            discovery_request = await discovery.asend(discovery_response)
                    except StopAsyncIteration:
                        pass
                    except RefreshMetadataAbsent:
                        absent = True
                    finally:
                        await discovery.aclose()
                    if absent:
                        await self._clear_tokens()
                        request.headers.pop("Authorization", None)
                    else:
                        self._refresh_failed_status = None
                        refresh_response = yield await self._refresh_token()
                        if await self._handle_refresh_response(refresh_response):
                            self._add_auth_header(request)
                            response = yield request
                        elif self._refresh_failed_status is not None:
                            # A token endpoint outage, not a refused credential: report
                            # it (the saved tokens reload on the next connection)
                            # rather than start a sign-in.
                            raise OAuthFlowError(
                                "The OAuth token refresh failed: HTTP "
                                f"{self._refresh_failed_status}; try again later."
                            )
                        else:
                            request.headers.pop("Authorization", None)
                    # Here the SDK is still suspended at its RESOURCE yield:
                    # pass the original (or retried) 401, not a refresh response.
                step_up_discovery = (
                    response.status_code == 403
                    and oauth_utils.extract_field_from_www_auth(response, "error")
                    == "insufficient_scope"
                    and self.context.oauth_metadata is None
                )
                if pending is request and (response.status_code == 401 or step_up_discovery):
                    # Full discovery must not reuse stale endpoint metadata.
                    self.context.protected_resource_metadata = None
                    self.context.oauth_metadata = None
                    self.context.auth_server_url = None
                    prm_urls[:] = [
                        str(httpx2.URL(url))
                        for url in build_protected_resource_metadata_discovery_urls(
                            extract_resource_metadata_from_www_auth(response),
                            self.context.server_url,
                        )
                    ]
                    asm_urls.clear()
                    asm_probed = False
                else:
                    await self._guard_full_discovery(pending, response, prm_urls, asm_urls)
                if (
                    pending is request
                    and not self.interactive
                    # A machine grant needs nobody: it renews unattended (no browser, no
                    # registration: a configured client ID and secret).
                    and self.grant != "client_credentials"
                    and (
                        response.status_code == 401
                        or (
                            response.status_code == 403
                            and oauth_utils.extract_field_from_www_auth(response, "error")
                            == "insufficient_scope"
                        )
                    )
                ):
                    # The SDK would discover, register a client and hand out a link next.
                    raise SignInRequired(
                        f"MCP server {self.context.server_url!r} needs a new OAuth sign-in: no "
                        "cached token could be used or refreshed. Connect it again to sign in."
                    )
                if (
                    pending is request
                    and self.before_sign_in is not None
                    and self.grant != "client_credentials"
                    and (
                        response.status_code == 401
                        or (
                            response.status_code == 403
                            and oauth_utils.extract_field_from_www_auth(response, "error")
                            == "insufficient_scope"
                        )
                    )
                ):
                    # The SDK registers (if needed) and builds the link next.
                    prepared = True
                    await self.before_sign_in()
                if pending is request:
                    # What the SDK's next sign-in (if any) answers: a step-up or a 401.
                    self._step_up = response.status_code == 403
                # Failed refresh or a repeated 401 goes to the SDK's manual flow.
                pending = await self._resume(flow, response)
                if pending is request and not self.context.current_tokens:
                    request.headers.pop("Authorization", None)
        except StopAsyncIteration:
            return
        finally:
            if started and getattr(self, "_refresh_pending", False):
                # A canceled SDK-lock waiter never owned this refresh state.
                # Transport failure/cancellation can close the generator before
                # any refresh response arrives. Never invalidate disk on that.
                self._refresh_pending = False
                self.context.clear_tokens()
                self._initialized = False  # Reload the unchanged cache on a later call.
                request.headers.pop("Authorization", None)
            await flow.aclose()  # Release SDK lock on cancellation/error as well.
            if prepared and self.after_sign_in is not None:
                self.after_sign_in()


def oauth_provider(
    signin: PastedSignIn,
    storage: FileTokenStorage,
    *,
    scope: str | None = None,
    authorization_server: str | None = None,
    interactive: bool = True,
    grant: OAuthGrant | None = None,
) -> DiscoveringOAuthClientProvider:
    """The SDK provider for ``storage.server_url``, signing in through ``signin``.

    ``authorization_server`` pins the only authorisation server it uses; pass the one
    ``storage``'s configured client secret belongs to. ``interactive=False``: never sign in.

    ``grant``: ``storage.grant`` by default, and must equal it. ``"client_credentials"``
    (the storage's configured client ID and secret) gets machine tokens without a person,
    also with ``interactive=False``; its secret goes only to the pinned authorisation
    server, else one on the MCP server's own origin.
    """
    if grant is not None and grant != storage.grant:
        raise ValueError(
            f"oauth_provider grant {grant!r} differs from its storage's grant {storage.grant!r}"
        )
    if storage.grant == "client_credentials":
        metadata = OAuthClientMetadata(
            client_name="NOOA",
            redirect_uris=None,
            grant_types=["client_credentials"],
            token_endpoint_auth_method="client_secret_post",
            scope=scope,
        )
    else:
        metadata = OAuthClientMetadata(
            client_name="NOOA",
            redirect_uris=[storage.redirect_uri],  # type: ignore[list-item]
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
            token_endpoint_auth_method="none",
            scope=scope,
        )
    return DiscoveringOAuthClientProvider(
        server_url=storage.server_url,
        client_metadata=metadata,
        storage=storage,
        redirect_handler=signin.redirect,
        callback_handler=signin.callback,
        authorization_server=authorization_server,
        interactive=interactive,
    )


class _AuthorizedSession(ClientSession):
    """SDK session whose response timeout excludes the provider's human wait."""

    def __init__(self, read: Any, write: Any, signin: PastedSignIn, seconds: float) -> None:
        super().__init__(read, write)
        self._signin = signin
        self._response_seconds = seconds

    async def send_request(
        self,
        request: Any,
        result_type: Any,
        request_read_timeout_seconds: float | None = None,
        metadata: Any = None,
        progress_callback: Any = None,
    ) -> Any:
        timeout = request_read_timeout_seconds
        seconds = self._response_seconds if timeout is None else float(timeout)
        try:
            async with self._signin.response_budget(seconds) as budget:
                return await super().send_request(
                    request, result_type, metadata=metadata, progress_callback=progress_callback
                )
        except TimeoutError:
            if not budget.expired():
                raise
            # Preserve the SDK's response-timeout error contract.
            raise MCPError(
                code=REQUEST_TIMEOUT,
                message=f"Timed out waiting for an MCP response after {seconds:g} seconds "
                "(excluding the human sign-in wait).",
            ) from None


class _OpenSession:
    """A session opened through ``AuthorizedHTTPClient.connect_to_server``, for ``aclose``.

    The task that opened it holds it: the session owner of an ``MCPTool`` (on the owner's
    thread), or a direct caller such as discovery. ``aclose`` cancels ``scope`` and waits for
    ``left``: done once the session has left its contexts.
    """

    def __init__(self) -> None:
        self.task = asyncio.current_task()
        self.loop = asyncio.get_running_loop()
        self.scope = anyio.CancelScope()
        self.left: concurrent.futures.Future[None] = concurrent.futures.Future()


class AuthorizedHTTPClient(MCPBaseClient):
    """A streamable-HTTP or SSE MCP client whose requests carry the provider's tokens."""

    def __init__(
        self,
        url: str,
        *,
        provider: OAuthClientProvider,
        signin: PastedSignIn,
        headers: dict[str, str] | None = None,
        transport: Literal["sse", "streamable-http"] = "streamable-http",
        tool_call_timeout: timedelta = timedelta(seconds=60),
    ) -> None:
        super().__init__(tool_call_timeout=tool_call_timeout)
        self._url = url
        self._headers = dict(headers or {})
        self._transport = transport
        self._provider = provider
        self._signin = signin
        self._closed = False
        self._sessions: set[_OpenSession] = set()

    async def aclose(self) -> None:
        """Forget the sign-in: stop the sessions opened through this client on this event loop.

        A call in flight on one fails with a connection error, and a later ``connect_to_server``
        raises without reaching the server. A session the calling task holds itself is not
        stopped under it: it ends when that task leaves it. A tool's kept session belongs to
        its session owner, which another thread runs: ``nooa.mcp.forget_tool`` stops it, and
        ``MCPServers.forget_auth`` does so before it closes the client.
        """
        self._closed = True
        self._signin.cancel()
        here = asyncio.get_running_loop()
        current = asyncio.current_task()
        waiting = []
        for opened in list(self._sessions):
            if opened.task is not current and opened.loop is here:
                opened.scope.cancel()
                waiting.append(asyncio.wrap_future(opened.left))
        # ``asyncio.wait``, not ``gather``: a cancelled ``aclose`` must not cancel ``left``.
        if waiting:
            await asyncio.wait(waiting)

    def __deepcopy__(self, memo: dict[int, Any]) -> AuthorizedHTTPClient:
        """A copy for another tool owner: the same server, headers and stored sign-in, but its
        own provider and handlers. The SDK's lock and a sign-in's wait must not be shared by two
        owners' event loops; the copy refreshes tokens but never starts a sign-in."""
        signin = PastedSignIn()
        provider: Any = self._provider
        if isinstance(provider, DiscoveringOAuthClientProvider):
            context = provider.context
            provider = type(provider)(
                server_url=context.server_url,
                client_metadata=context.client_metadata.model_copy(deep=True),
                storage=context.storage,  # file-backed: safe to share across loops
                redirect_handler=signin.redirect,
                callback_handler=signin.callback,
                client_metadata_url=context.client_metadata_url,
                validate_resource_url=provider._validate_resource_url_callback,
                authorization_server=provider.authorization_server,
                interactive=False,
            )
        clone = AuthorizedHTTPClient(
            self._url,
            provider=provider,
            signin=signin,
            headers=copy.deepcopy(self._headers, memo),
            transport=self._transport,
            tool_call_timeout=self.tool_call_timeout,
        )
        memo[id(self)] = clone
        return clone

    @property
    def transport(self) -> Literal["sse", "stdio", "streamable-http"]:
        return self._transport

    @property
    def server_config(self) -> dict[str, Any]:
        return {"url": self._url, "headers": self._headers, "transport": self._transport}

    @asynccontextmanager
    async def connect_to_server(self) -> AsyncGenerator[ClientSession, None]:
        """Open a session in the calling task and yield the SDK's session.

        ``aclose`` stops it under its holder, which then gets a ``ConnectionError``, not a
        cancellation of its task.
        """
        if self._closed:
            raise RuntimeError(
                "MCP authentication was forgotten; connect again for a fresh sign-in"
            )
        opened = _OpenSession()
        self._sessions.add(opened)
        entered = False
        try:
            with opened.scope:
                async with self._connect_transport() as session:
                    entered = True
                    yield session
        finally:
            self._sessions.discard(opened)
            opened.left.set_result(None)
        if opened.scope.cancelled_caught:
            raise ConnectionError(
                "MCP session was closed: MCP authentication was forgotten"
                if entered
                else "MCP session closed while opening: MCP authentication was forgotten"
            )

    @asynccontextmanager
    async def _connect_transport(self) -> AsyncGenerator[ClientSession, None]:
        seconds = self.tool_call_timeout.total_seconds()
        if self._transport == "sse":
            async with (
                sse_client(
                    self._url,
                    headers=self._headers or None,
                    sse_read_timeout=seconds,
                    auth=self._provider,
                ) as (read, write),
                _AuthorizedSession(read, write, self._signin, seconds) as session,
            ):
                await session.initialize()
                yield session
            return
        # Marks the session dead on a 404 for a session the server forgot (``SessionWatch``).
        async with open_watched_session(
            self._url,
            SessionWatch(),
            lambda read, write: _AuthorizedSession(read, write, self._signin, seconds),
            headers=self._headers,
            call_timeout=seconds,
            auth=self._provider,
        ) as session:
            yield session
