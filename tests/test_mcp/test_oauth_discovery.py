# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for RFC 9728 OAuth authorization-server discovery in mcp/oauth.py."""

import asyncio
import json
import threading
from urllib.parse import parse_qs, urlparse

import httpx2
import pytest

from nooa.mcp import oauth


@pytest.mark.parametrize("include_trailing_options", [False, True])
def test_oauth_config_preserves_existing_positional_arguments(include_trailing_options):
    """Adding resource must not reinterpret a positional client secret as a URL parameter."""
    args = [
        "https://maas.example/authorize",
        "https://maas.example/token",
        "client-id",
        "http://localhost:0/callback",
        "read",
        "positional-secret-sentinel",
    ]
    if include_trailing_options:
        args.extend(["https://maas.example/register", 42.0])
    config = oauth.OAuthConfig(*args)
    assert config.client_secret == "positional-secret-sentinel"
    assert config.resource is None
    assert config.registration_endpoint == (
        "https://maas.example/register" if include_trailing_options else None
    )
    assert config.timeout == (42.0 if include_trailing_options else 300.0)
    url = oauth.OAuthHandler(config)._build_authorization_url()
    assert "positional-secret-sentinel" not in url
    assert "resource" not in parse_qs(urlparse(url).query)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["registration", "browser"])
@pytest.mark.parametrize("ending", ["cancel", "timeout"])
async def test_loopback_setup_cancellation_and_timeout_release_resources(
    monkeypatch, phase, ending
):
    """The bound listener and any worker are retired even before callback waiting starts."""
    servers = []
    threads = []
    entered = asyncio.Event()
    original_server = oauth.HTTPServer

    class TrackedServer(original_server):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            servers.append(self)

    def tracked_thread(*args, **kwargs):
        thread = threading.Thread(*args, **kwargs)
        threads.append(thread)
        return thread

    async def pending(*args):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(oauth, "HTTPServer", TrackedServer)
    monkeypatch.setattr(oauth, "Thread", tracked_thread)
    config = oauth.OAuthConfig(
        "https://maas.example/authorize",
        "https://maas.example/token",
        "client-id",
        "http://localhost:0/callback",
        timeout=0.1 if ending == "timeout" else 30,
    )
    handler = oauth.OAuthHandler(config, browser_open=pending)
    if phase == "registration":
        monkeypatch.setattr(handler, "_register_dynamic_client", pending)
    task = asyncio.create_task(handler._capture_code_via_local_server(open_browser=True))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        if ending == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(RuntimeError, match="timed out"):
                await asyncio.wait_for(task, 2)
        assert len(servers) == 1 and servers[0].fileno() == -1
        assert len(threads) == (1 if phase == "browser" else 0)
        assert all(not thread.is_alive() for thread in threads)
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        for server in servers:
            server.server_close()
        for thread in threads:
            await asyncio.to_thread(thread.join, 2)


def _client(handler):
    transport = httpx2.MockTransport(handler)
    return httpx2.AsyncClient(transport=transport, follow_redirects=True)


@pytest.mark.asyncio
async def test_discovery_follows_www_authenticate_resource_metadata():
    """The 401 challenge's resource_metadata pointer drives discovery.

    Mirrors MaaS: the metadata path is NOT a suffix of the server URL, so the
    only way to find it is the WWW-Authenticate header.
    """
    server_url = "https://maas.prd.example.com/maas/jira/mcp"
    metadata_url = "https://maas.prd.example.com/.well-known/oauth-protected-resource/maas/jira/mcp"
    auth_server = "https://maas.prd.example.com/maas/auth/jira-callback"

    def handler(request: httpx2.Request) -> httpx2.Response:
        url = str(request.url)
        if request.method == "POST" and url == server_url:
            return httpx2.Response(
                401,
                headers={
                    "www-authenticate": (
                        f'Bearer error="invalid_token", resource_metadata="{metadata_url}"'
                    )
                },
            )
        if url == metadata_url:
            return httpx2.Response(200, json={"authorization_servers": [auth_server]})
        # Server-URL-relative well-known probes 404 (MaaS shape).
        return httpx2.Response(404)

    async with _client(handler) as client:
        servers = await oauth._discover_authorization_servers(client, server_url)

    assert servers == [auth_server]


@pytest.mark.asyncio
async def test_discovery_falls_back_to_well_known_paths():
    """Servers that expose metadata at the conventional path still work."""
    server_url = "https://example.com/mcp"
    auth_server = "https://example.com/auth"

    def handler(request: httpx2.Request) -> httpx2.Response:
        url = str(request.url)
        if request.method == "POST" and url == server_url:
            return httpx2.Response(401)  # no WWW-Authenticate header
        if url == "https://example.com/.well-known/oauth-protected-resource/mcp":
            return httpx2.Response(200, json={"authorization_servers": [auth_server]})
        return httpx2.Response(404)

    async with _client(handler) as client:
        servers = await oauth._discover_authorization_servers(client, server_url)

    assert servers == [auth_server]


@pytest.mark.asyncio
async def test_discovery_returns_empty_when_nothing_found():
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(404)

    async with _client(handler) as client:
        servers = await oauth._discover_authorization_servers(client, "https://x.example/mcp")

    assert servers == []


@pytest.mark.asyncio
async def test_fetch_authorization_server_metadata():
    auth_server = "https://example.com/auth"
    meta = {
        "authorization_endpoint": f"{auth_server}/authorize",
        "token_endpoint": f"{auth_server}/token",
        "registration_endpoint": f"{auth_server}/register",
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        if str(request.url) == f"{auth_server}/.well-known/oauth-authorization-server":
            return httpx2.Response(200, json=meta)
        return httpx2.Response(404)

    async with _client(handler) as client:
        result = await oauth._fetch_authorization_server_metadata(client, auth_server)

    assert result == meta


@pytest.mark.asyncio
async def test_resource_metadata_pointer_parses_header():
    server_url = "https://x.example/mcp"
    pointer = "https://x.example/.well-known/oauth-protected-resource/mcp"

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            401, headers={"www-authenticate": f'Bearer resource_metadata="{pointer}"'}
        )

    async with _client(handler) as client:
        result = await oauth._resource_metadata_pointer(client, server_url)

    assert result == pointer


@pytest.mark.asyncio
async def test_resource_metadata_pointer_ignored_on_non_401():
    """A 200 response carrying a stray WWW-Authenticate header is not trusted."""
    pointer = "https://x.example/.well-known/oauth-protected-resource/mcp"

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, headers={"www-authenticate": f'Bearer resource_metadata="{pointer}"'}
        )

    async with _client(handler) as client:
        result = await oauth._resource_metadata_pointer(client, "https://x.example/mcp")

    assert result is None


@pytest.mark.asyncio
async def test_dynamic_registration_uses_already_bound_callback_uri(monkeypatch):
    """Dynamic registration receives the exact callback URI owned by HTTPServer."""
    registered: list[str] = []

    original_async_client = httpx2.AsyncClient

    def handler(request: httpx2.Request) -> httpx2.Response:
        data = dict(request.read() and __import__("json").loads(request.content))
        registered.extend(data["redirect_uris"])
        return httpx2.Response(201, json={"client_id": "client-id", "client_secret": "secret"})

    monkeypatch.setattr(
        oauth.httpx2,
        "AsyncClient",
        lambda *args, **kwargs: original_async_client(
            transport=httpx2.MockTransport(handler), follow_redirects=True
        ),
    )

    config = oauth.OAuthConfig(
        authorization_endpoint="https://example.com/authorize",
        token_endpoint="https://example.com/token",
        client_id=None,
        redirect_uri="http://localhost:0/callback",
        registration_endpoint="https://example.com/register",
        timeout=0.01,
    )
    handler_obj = oauth.OAuthHandler(config)

    with pytest.raises(RuntimeError, match="timed out"):
        await handler_obj._capture_code_via_local_server(open_browser=False)

    assert registered
    registered_uri = registered[0]
    actual_uri = handler_obj._actual_redirect_uri
    assert registered_uri == actual_uri
    parsed = oauth.urlparse(registered_uri)
    assert parsed.hostname == "localhost"
    assert parsed.port not in (None, 0)
    assert parsed.path == "/callback"


@pytest.mark.asyncio
async def test_authorize_fails_fast_when_callback_server_fails(monkeypatch):
    """OAuth must not fall back to input(), which blocks/corrupts an interactive host."""
    config = oauth.OAuthConfig(
        authorization_endpoint="https://example.com/authorize",
        token_endpoint="https://example.com/token",
        client_id="client-id",
        redirect_uri="http://127.0.0.1:0/callback",
    )
    handler = oauth.OAuthHandler(config)

    async def fail_callback(open_browser: bool) -> str:
        raise OSError("port unavailable")

    def fail_input(*args, **kwargs):
        raise AssertionError("authorize() must not call input()")

    monkeypatch.setattr(handler, "_capture_code_via_local_server", fail_callback)
    monkeypatch.setattr("builtins.input", fail_input)

    with pytest.raises(RuntimeError, match="OAuth browser callback failed"):
        await handler.authorize(open_browser=False)


def test_token_is_expired_logic():
    fresh = oauth.OAuthToken(access_token="a", expires_in=3600, obtained_at=oauth.time.time())
    assert not fresh.is_expired()
    stale = oauth.OAuthToken(access_token="a", expires_in=10, obtained_at=oauth.time.time() - 100)
    assert stale.is_expired()
    no_exp = oauth.OAuthToken(access_token="a", expires_in=None)
    assert not no_exp.is_expired()


@pytest.mark.parametrize(
    ("label", "payload"),
    [("array", "[]"), ("string", '"nope"'), ("null", "null")],
)
def test_load_cached_token_ignores_non_object_cache(tmp_path, monkeypatch, label, payload):
    """A valid-but-non-object cache file must fall back to None, not raise."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    cache_file = tmp_path / ".nooa" / "mcp_tokens.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(payload, encoding="utf-8")

    assert oauth._load_cached_token("https://maas.example/mcp") is None


def test_token_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    url = "https://maas.example/mcp"
    assert oauth._load_cached_token(url) is None

    token = oauth.OAuthToken(
        access_token="acc",
        refresh_token="ref",
        expires_in=3600,
        obtained_at=oauth.time.time(),
        client_id="client-id",
        client_secret="client-secret",
    )
    oauth._save_cached_token(url, token)

    loaded = oauth._load_cached_token(url)
    assert loaded is not None
    assert loaded.access_token == "acc"
    assert loaded.refresh_token == "ref"
    assert loaded.client_id == "client-id"
    assert loaded.client_secret == "client-secret"

    cache_file = tmp_path / ".nooa" / "mcp_tokens.json"
    assert cache_file.exists()
    # Owner-only permissions (0o600).
    assert (cache_file.stat().st_mode & 0o777) == 0o600


@pytest.mark.asyncio
async def test_handle_mcp_oauth_returns_cached_token(monkeypatch, tmp_path):
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    url = "https://maas.example/mcp"
    oauth._save_cached_token(
        url,
        oauth.OAuthToken(access_token="cached", expires_in=3600, obtained_at=oauth.time.time()),
    )

    async def fail_discover(client, server_url):
        return []

    monkeypatch.setattr(oauth, "_discover_authorization_servers", fail_discover)

    token = await oauth.handle_mcp_oauth(url)
    assert token.access_token == "cached"


@pytest.mark.asyncio
async def test_handle_mcp_oauth_refreshes_expired_token(monkeypatch, tmp_path):
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    url = "https://maas.example/mcp"
    oauth._save_cached_token(
        url,
        oauth.OAuthToken(
            access_token="old",
            refresh_token="ref",
            expires_in=10,
            obtained_at=oauth.time.time() - 100,
            client_id="cached-client",
            client_secret="cached-secret",
            issuer="https://maas.example/auth",
        ),
    )

    async def fake_resource_metadata(client, server_url):
        return {
            "resource": "https://maas.example/mcp",
            "authorization_servers": ["https://maas.example/auth"],
        }

    async def fake_metadata(client, auth_server):
        return {
            "authorization_endpoint": f"{auth_server}/authorize",
            "token_endpoint": f"{auth_server}/token",
            "registration_endpoint": f"{auth_server}/register",
        }

    async def fake_refresh(
        token_endpoint, client_id, refresh_token, client_secret=None, resource=None
    ):
        assert client_id == "cached-client"
        assert client_secret == "cached-secret"
        assert refresh_token == "ref"
        assert resource == "https://maas.example/mcp"
        return oauth.OAuthToken(
            access_token="new", refresh_token="ref2", expires_in=3600, obtained_at=oauth.time.time()
        )

    monkeypatch.setattr(oauth, "_fetch_protected_resource_metadata", fake_resource_metadata)
    monkeypatch.setattr(oauth, "_fetch_authorization_server_metadata", fake_metadata)
    monkeypatch.setattr(oauth, "_refresh_access_token", fake_refresh)

    token = await oauth.handle_mcp_oauth(url)
    assert token.access_token == "new"
    # Refreshed token is persisted.
    assert oauth._load_cached_token(url).access_token == "new"


@pytest.mark.asyncio
async def test_refresh_access_token_includes_protected_resource(monkeypatch):
    captured: dict[str, str] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.update(dict(httpx2.QueryParams(request.content.decode())))
        return httpx2.Response(200, json={"access_token": "new-token"})

    original = httpx2.AsyncClient
    monkeypatch.setattr(
        oauth.httpx2,
        "AsyncClient",
        lambda *args, **kwargs: original(transport=httpx2.MockTransport(handler)),
    )

    token = await oauth._refresh_access_token(
        "https://maas.example/token",
        "client-id",
        "refresh-token",
        "client-secret",
        "https://maas.example/mcp",
    )

    assert token is not None
    assert token.access_token == "new-token"
    assert captured["resource"] == "https://maas.example/mcp"


@pytest.mark.asyncio
async def test_manual_authorize_retries_delayed_dynamic_registration(monkeypatch):
    registrations: list[str] = []
    authorization_checks: list[str] = []
    original = httpx2.AsyncClient

    async def fake_register(self, redirect_uri):
        client_id = f"client-{len(registrations) + 1}"
        registrations.append(client_id)
        self.config.client_id = client_id
        self.config.client_secret = f"secret-{client_id}"

    def handler(request: httpx2.Request) -> httpx2.Response:
        client_id = request.url.params["client_id"]
        authorization_checks.append(client_id)
        if client_id in {"client-1", "client-2"}:
            return httpx2.Response(400, text="redirect URI not registered for client")
        return httpx2.Response(200)

    async def code_prompt(auth_url: str) -> str:
        return "authorization-code"

    monkeypatch.setattr(oauth.OAuthHandler, "_register_dynamic_client", fake_register)
    monkeypatch.setattr(
        oauth.httpx2,
        "AsyncClient",
        lambda *args, **kwargs: original(transport=httpx2.MockTransport(handler)),
    )
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id=None,
        redirect_uri="urn:ietf:wg:oauth:2.0:oob",
        registration_endpoint="https://maas.example/register",
    )

    code = await oauth.OAuthHandler(config, manual=True, code_prompt=code_prompt).authorize(
        open_browser=False
    )

    assert code == "authorization-code"
    assert registrations == ["client-1", "client-2", "client-3"]
    assert authorization_checks == registrations


@pytest.mark.asyncio
async def test_manual_authorize_continues_when_registration_probe_fails(monkeypatch):
    registrations: list[str] = []
    prompted_urls: list[str] = []
    original = httpx2.AsyncClient

    async def fake_register(self, redirect_uri):
        registrations.append(redirect_uri)
        self.config.client_id = "client-1"
        self.config.client_secret = "secret-client-1"

    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("authorization endpoint unavailable", request=request)

    async def code_prompt(auth_url: str) -> str:
        prompted_urls.append(auth_url)
        return "authorization-code"

    monkeypatch.setattr(oauth.OAuthHandler, "_register_dynamic_client", fake_register)
    monkeypatch.setattr(
        oauth.httpx2,
        "AsyncClient",
        lambda *args, **kwargs: original(transport=httpx2.MockTransport(handler)),
    )
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id=None,
        redirect_uri="urn:ietf:wg:oauth:2.0:oob",
        registration_endpoint="https://maas.example/register",
    )

    code = await oauth.OAuthHandler(config, manual=True, code_prompt=code_prompt).authorize(
        open_browser=False
    )

    assert code == "authorization-code"
    assert registrations == ["urn:ietf:wg:oauth:2.0:oob"]
    assert len(prompted_urls) == 1
    assert "client_id=client-1" in prompted_urls[0]


@pytest.mark.asyncio
async def test_manual_authorize_fails_after_registration_retry_limit(monkeypatch):
    registrations: list[str] = []
    original = httpx2.AsyncClient

    async def fake_register(self, redirect_uri):
        client_id = f"client-{len(registrations) + 1}"
        registrations.append(client_id)
        self.config.client_id = client_id
        self.config.client_secret = f"secret-{client_id}"

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, text="redirect URI not registered for client")

    async def code_prompt(auth_url: str) -> str:
        raise AssertionError("the prompt must not open for an invalid registration")

    monkeypatch.setattr(oauth.OAuthHandler, "_register_dynamic_client", fake_register)
    monkeypatch.setattr(
        oauth.httpx2,
        "AsyncClient",
        lambda *args, **kwargs: original(transport=httpx2.MockTransport(handler)),
    )
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id=None,
        redirect_uri="urn:ietf:wg:oauth:2.0:oob",
        registration_endpoint="https://maas.example/register",
    )

    with pytest.raises(RuntimeError, match="did not propagate"):
        await oauth.OAuthHandler(config, manual=True, code_prompt=code_prompt).authorize(
            open_browser=False
        )

    assert registrations == ["client-1", "client-2", "client-3"]


def test_authorization_url_includes_protected_resource_indicator():
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/auth/authorize",
        token_endpoint="https://maas.example/auth/token",
        client_id="client-id",
        redirect_uri="urn:ietf:wg:oauth:2.0:oob",
        scope="user_impersonation",
        resource="https://maas.example/confluence/mcp",
    )

    url = oauth.OAuthHandler(config)._build_authorization_url()
    params = parse_qs(urlparse(url).query)

    assert params["resource"] == ["https://maas.example/confluence/mcp"]
    assert params["scope"] == ["user_impersonation"]


@pytest.mark.asyncio
async def test_manual_authorize_uses_oob_and_code_prompt(monkeypatch):
    """Manual mode registers the OOB redirect and reads the code via the prompt."""
    registered: list[str] = []
    original_async_client = httpx2.AsyncClient

    def handler(request: httpx2.Request) -> httpx2.Response:
        import json as _json

        if request.method == "GET":
            return httpx2.Response(200)
        body = _json.loads(request.content)
        registered.extend(body["redirect_uris"])
        return httpx2.Response(201, json={"client_id": "oob-client"})

    monkeypatch.setattr(
        oauth.httpx2,
        "AsyncClient",
        lambda *a, **k: original_async_client(
            transport=httpx2.MockTransport(handler), follow_redirects=True
        ),
    )

    seen_url: list[str] = []

    async def code_prompt(auth_url: str) -> str:
        seen_url.append(auth_url)
        return "pasted-code"

    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/auth/authorize",
        token_endpoint="https://maas.example/auth/token",
        client_id=None,
        redirect_uri="http://127.0.0.1:0/callback",
        registration_endpoint="https://maas.example/auth/register",
    )
    handler_obj = oauth.OAuthHandler(config, manual=True, code_prompt=code_prompt)

    code = await handler_obj.authorize(open_browser=False)

    assert code == "pasted-code"
    assert registered == ["urn:ietf:wg:oauth:2.0:oob"]
    assert seen_url and "redirect_uri=urn" in seen_url[0]
    assert handler_obj._actual_redirect_uri == "urn:ietf:wg:oauth:2.0:oob"


@pytest.mark.asyncio
async def test_manual_authorize_preserves_registered_client_redirect(monkeypatch):
    """A fixed client must not be switched to an unregistered OOB redirect."""
    seen_url: list[str] = []

    async def code_prompt(auth_url: str) -> str:
        seen_url.append(auth_url)
        return "pasted-code"

    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/auth/authorize",
        token_endpoint="https://maas.example/auth/token",
        client_id="registered-client",
        redirect_uri="http://localhost:8090/callback",
    )
    handler_obj = oauth.OAuthHandler(config, manual=True, code_prompt=code_prompt)

    code = await handler_obj.authorize(open_browser=False)

    assert code == "pasted-code"
    params = parse_qs(urlparse(seen_url[0]).query)
    assert params["redirect_uri"] == ["http://localhost:8090/callback"]
    assert handler_obj._actual_redirect_uri == "http://localhost:8090/callback"


def test_extract_authorization_code_accepts_oob_callback_url():
    pasted = "urn:ietf:wg:oauth:2.0:oob?code=abc123&state=xyz"

    assert oauth._extract_authorization_code(pasted) == "abc123"


def test_extract_authorization_code_accepts_curl_command_from_maas_page():
    pasted = "curl 'urn:ietf:wg:oauth:2.0:oob?code=abc123&state=xyz'"

    assert oauth._extract_authorization_code(pasted) == "abc123"


def test_extract_authorization_code_preserves_raw_code():
    assert oauth._extract_authorization_code("abc123") == "abc123"


def test_callback_url_state_must_match_authorization_request(monkeypatch):
    monkeypatch.setattr(oauth.secrets, "token_urlsafe", lambda _size: "expected-state")
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="client-id",
        redirect_uri="http://localhost:8090/callback",
    )
    handler = oauth.OAuthHandler(config)
    auth_url = handler._build_authorization_url()

    assert parse_qs(urlparse(auth_url).query)["state"] == ["expected-state"]
    handler._validate_callback_state("http://localhost:8090/callback?code=ok&state=expected-state")
    with pytest.raises(RuntimeError, match="state did not match"):
        handler._validate_callback_state(
            "http://localhost:8090/callback?code=wrong&state=other-state"
        )
    with pytest.raises(RuntimeError, match="state did not match"):
        handler._validate_callback_state("http://localhost:8090/callback?code=missing")


def test_callback_state_rejects_non_ascii_percent_decoded_state(monkeypatch):
    """compare_digest must not raise TypeError on non-ASCII state values."""
    monkeypatch.setattr(oauth.secrets, "token_urlsafe", lambda _size: "expected-state")
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="client-id",
        redirect_uri="http://localhost:8090/callback",
    )
    handler = oauth.OAuthHandler(config)
    handler._build_authorization_url()

    with pytest.raises(RuntimeError, match="state did not match"):
        handler._validate_callback_state("http://localhost:8090/callback?code=ok&state=%C3%A9v")


def test_raw_authorization_code_remains_supported_with_state_validation(monkeypatch):
    monkeypatch.setattr(oauth.secrets, "token_urlsafe", lambda _size: "expected-state")
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="client-id",
        redirect_uri="http://localhost:8090/callback",
    )
    handler = oauth.OAuthHandler(config)
    handler._build_authorization_url()

    handler._validate_callback_state("raw-code-with-no-query")


@pytest.mark.asyncio
async def test_loopback_ignores_invalid_state_then_accepts_real_callback(monkeypatch):
    """Stray requests must not terminate an unrelated authorization attempt."""
    monkeypatch.setattr(oauth.secrets, "token_urlsafe", lambda _size: "expected-state")
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="client-id",
        redirect_uri="http://localhost:0/callback",
        timeout=30,
    )
    handler = oauth.OAuthHandler(config)
    task = asyncio.create_task(handler._capture_code_via_local_server(open_browser=False))
    # The capture waits for the callback; poll for the bound port from the handler.
    for _ in range(200):
        redirect = handler._actual_redirect_uri
        if redirect and "localhost:0" not in redirect:
            break
        await asyncio.sleep(0.02)
    import urllib.request

    parsed = oauth.urlparse(handler._actual_redirect_uri)
    base = f"http://{parsed.hostname}:{parsed.port}{parsed.path}"
    try:
        for query in ("code=x", "code=x&state=wrong-state", "code=x&state=%C3%A9v"):
            body = await asyncio.to_thread(
                lambda query=query: urllib.request.urlopen(f"{base}?{query}", timeout=5).read()
            )
            assert b"Invalid authorization state" in body
            assert not task.done()
        await asyncio.to_thread(
            lambda: urllib.request.urlopen(
                f"{base}?code=real-code&state=expected-state", timeout=5
            ).read()
        )
        assert await asyncio.wait_for(task, timeout=5) == "real-code"
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["", "&code="])
async def test_loopback_missing_code_reports_invalid_response(query):
    """A completed callback without a code is not a timeout."""
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="client-id",
        redirect_uri="http://127.0.0.1:0/callback",
        timeout=5,
    )

    async def browser_open(url):
        params = parse_qs(urlparse(url).query)
        async with httpx2.AsyncClient(trust_env=False) as client:
            response = await client.get(
                f"{params['redirect_uri'][0]}?state={params['state'][0]}{query}"
            )
        assert "No code received" in response.text
        return True

    handler = oauth.OAuthHandler(config, browser_open=browser_open)
    with pytest.raises(RuntimeError, match="callback did not include an authorization code"):
        await handler._capture_code_via_local_server(open_browser=True)


@pytest.mark.parametrize(
    "pasted",
    [
        "http://localhost/callback?state=expected-state",
        "urn:ietf:wg:oauth:2.0:oob?state=expected-state&code=",
        "curl 'urn:ietf:wg:oauth:2.0:oob?state=expected-state'",
    ],
)
def test_pasted_callback_without_code_is_rejected(pasted):
    with pytest.raises(RuntimeError, match="callback URL did not include an authorization code"):
        oauth._extract_authorization_code(pasted)


@pytest.mark.asyncio
async def test_browser_open_false_displays_authorization_url(monkeypatch, caplog):
    """A launcher declining the URL must leave the user a manual recovery path."""
    caplog.set_level("INFO", logger=oauth.logger.name)
    opened = []

    def browser_open(url):
        opened.append(url)
        return False

    monkeypatch.setattr(oauth.webbrowser, "open", browser_open)
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="client-id",
        redirect_uri="http://127.0.0.1:0/callback",
        timeout=0.05,
    )
    with pytest.raises(RuntimeError, match="timed out"):
        await oauth.OAuthHandler(config)._capture_code_via_local_server(open_browser=True)
    assert len(opened) == 1
    assert f"Please visit: {opened[0]}" in caplog.text
    assert "Opened browser for authorization" not in caplog.text


@pytest.mark.asyncio
async def test_loopback_silent_client_does_not_wedge_callback_thread(monkeypatch):
    """An accepted client that sends nothing must not outlive the join."""
    import socket

    threads: list[threading.Thread] = []
    real_thread = threading.Thread

    def tracked_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        threads.append(thread)
        return thread

    monkeypatch.setattr(oauth, "Thread", tracked_thread)
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="client-id",
        redirect_uri="http://localhost:0/callback",
        timeout=5,
    )
    handler = oauth.OAuthHandler(config)
    task = asyncio.create_task(handler._capture_code_via_local_server(open_browser=False))
    for _ in range(200):
        redirect = handler._actual_redirect_uri
        if redirect and "localhost:0" not in redirect:
            break
        await asyncio.sleep(0.02)
    assert threads

    parsed = oauth.urlparse(handler._actual_redirect_uri)
    silent = socket.create_connection((parsed.hostname, parsed.port), timeout=5)
    try:
        await asyncio.sleep(0.2)
        assert threads[0].is_alive()

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        silent.close()

    # The bounded handler timeout lets the serve loop retire the worker.
    for _ in range(100):
        if not threads[0].is_alive():
            break
        await asyncio.sleep(0.05)
    assert not threads[0].is_alive()


@pytest.mark.asyncio
async def test_loopback_timeout_closes_callback_thread(monkeypatch):
    threads: list[threading.Thread] = []
    real_thread = threading.Thread

    def tracked_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        threads.append(thread)
        return thread

    monkeypatch.setattr(oauth, "Thread", tracked_thread)
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="client-id",
        redirect_uri="http://localhost:0/callback",
        timeout=0.01,
    )

    with pytest.raises(RuntimeError, match="timed out"):
        await oauth.OAuthHandler(config)._capture_code_via_local_server(open_browser=False)

    assert len(threads) == 1
    assert not threads[0].is_alive()


@pytest.mark.asyncio
async def test_loopback_cancellation_closes_callback_thread(monkeypatch):
    threads: list[threading.Thread] = []
    real_thread = threading.Thread

    def tracked_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        threads.append(thread)
        return thread

    monkeypatch.setattr(oauth, "Thread", tracked_thread)
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="client-id",
        redirect_uri="http://localhost:0/callback",
        timeout=30,
    )
    handler = oauth.OAuthHandler(config)
    task = asyncio.create_task(handler._capture_code_via_local_server(open_browser=False))
    for _ in range(100):
        if threads:
            break
        await asyncio.sleep(0.01)
    assert threads

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not threads[0].is_alive()


@pytest.mark.asyncio
async def test_handle_mcp_oauth_defaults_scope_from_resource_metadata(monkeypatch, tmp_path):
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    seen_scopes: list[str | None] = []
    seen_resources: list[str | None] = []

    async def fake_resource_metadata(client, server_url):
        return {
            "resource": "https://maas.example/confluence/mcp",
            "authorization_servers": ["https://maas.example/auth"],
            "scopes_supported": ["READ", "WRITE"],
        }

    async def fake_metadata(client, auth_server):
        return {
            "authorization_endpoint": f"{auth_server}/authorize",
            "token_endpoint": f"{auth_server}/token",
            "registration_endpoint": f"{auth_server}/register",
        }

    async def fake_complete_flow(self, open_browser=True):
        seen_scopes.append(self.config.scope)
        seen_resources.append(self.config.resource)
        return oauth.OAuthToken(access_token="token")

    monkeypatch.setattr(oauth, "_fetch_protected_resource_metadata", fake_resource_metadata)
    monkeypatch.setattr(oauth, "_fetch_authorization_server_metadata", fake_metadata)
    monkeypatch.setattr(oauth.OAuthHandler, "complete_flow", fake_complete_flow)

    await oauth.handle_mcp_oauth("https://maas.example/confluence/mcp", client_id="client-id")

    assert seen_scopes == ["READ WRITE"]
    assert seen_resources == ["https://maas.example/confluence/mcp"]


@pytest.mark.asyncio
async def test_authorize_falls_back_to_manual_when_no_browser(monkeypatch):
    """Headless fixed clients use a secure prompt with their registered redirect."""
    monkeypatch.setattr(oauth, "_system_browser_available", lambda: False)

    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/auth/authorize",
        token_endpoint="https://maas.example/auth/token",
        client_id="client-id",
        redirect_uri="http://127.0.0.1:0/callback",
    )

    seen: list[str] = []

    async def code_prompt(auth_url: str) -> str:
        seen.append(auth_url)
        return "pasted-code"

    handler = oauth.OAuthHandler(config, code_prompt=code_prompt)

    async def fail_local(open_browser):
        raise AssertionError("loopback callback flow must not run headless")

    monkeypatch.setattr(handler, "_capture_code_via_local_server", fail_local)

    code = await handler.authorize(open_browser=True)

    assert code == "pasted-code"
    assert seen and seen[0].startswith("https://maas.example/auth/authorize")
    assert handler._actual_redirect_uri == "http://127.0.0.1:0/callback"


@pytest.mark.asyncio
async def test_authorize_headless_without_prompt_raises_actionable_error(monkeypatch):
    """Headless with no code prompt fails fast with config instructions, not a hang."""
    monkeypatch.setattr(oauth, "_system_browser_available", lambda: False)

    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/auth/authorize",
        token_endpoint="https://maas.example/auth/token",
        client_id="client-id",
        redirect_uri="http://127.0.0.1:0/callback",
    )
    handler = oauth.OAuthHandler(config)

    async def fail_local(open_browser):
        raise AssertionError("loopback callback flow must not run headless")

    monkeypatch.setattr(handler, "_capture_code_via_local_server", fail_local)

    with pytest.raises(RuntimeError, match="oauth_manual: true"):
        await handler.authorize(open_browser=True)


def test_system_browser_available_false_when_no_browser(monkeypatch):
    """Returns False when webbrowser.get() raises AND no launcher executable is on PATH."""

    def raise_error():
        raise oauth.webbrowser.Error("no browser")

    monkeypatch.setattr(oauth.webbrowser, "get", raise_error)
    # No xdg-open / sensible-browser / open / wslview launcher available either.
    monkeypatch.setattr(oauth.shutil, "which", lambda name: None)
    assert oauth._system_browser_available() is False


def test_system_browser_available_true_when_browser_present(monkeypatch):
    """Returns True when webbrowser.get() succeeds without raising."""
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.delenv("SSH_CLIENT", raising=False)
    monkeypatch.delenv("SSH_TTY", raising=False)
    monkeypatch.delenv("SANDBOX_VM_ID", raising=False)
    monkeypatch.delenv("SBX_NO_DISPLAY", raising=False)
    monkeypatch.setattr(oauth.webbrowser, "get", lambda *a, **k: object())
    assert oauth._system_browser_available() is True


def test_system_browser_unavailable_over_windows_openssh(monkeypatch):
    """Windows OpenSSH sets the SSH variables too; the check must not be POSIX-only."""
    monkeypatch.setattr(oauth.os, "name", "nt")
    monkeypatch.setenv("SSH_CONNECTION", "laptop 123 remote 22")
    monkeypatch.setattr(oauth.webbrowser, "get", lambda *a, **k: object())

    assert oauth._system_browser_available() is False


def test_system_browser_available_false_over_ssh_even_with_forwarded_display(monkeypatch):
    """A remotely rendered browser cannot reach the SSH host's loopback listener."""
    monkeypatch.setenv("SSH_CONNECTION", "laptop 123 remote 22")
    monkeypatch.setenv("DISPLAY", "localhost:10.0")
    monkeypatch.setattr(oauth.webbrowser, "get", lambda *a, **k: object())

    assert oauth._system_browser_available() is False


@pytest.mark.asyncio
async def test_manual_authorize_times_out_while_waiting_for_paste():
    """Manual OAuth has the same bounded wait guarantee as loopback OAuth."""
    waiting = asyncio.Event()

    async def code_prompt(auth_url: str) -> str:
        await waiting.wait()
        return "unreachable"

    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="client-id",
        redirect_uri="http://localhost:8090/callback",
        timeout=0.01,
    )

    with pytest.raises(RuntimeError, match="timed out.*fresh flow"):
        await oauth.OAuthHandler(config, manual=True, code_prompt=code_prompt).authorize(
            open_browser=False
        )


@pytest.mark.asyncio
async def test_authorize_uses_browser_open_hook_when_no_system_browser(monkeypatch):
    """With no in-process browser, a browser_open hook drives the loopback flow (not OOB)."""
    monkeypatch.setattr(oauth, "_system_browser_available", lambda: False)

    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="cid",
        redirect_uri="http://localhost:0/callback",
    )

    opened: list[str] = []

    async def browser_open(url: str) -> bool:
        opened.append(url)
        return True

    handler = oauth.OAuthHandler(config, browser_open=browser_open)

    captured = {}

    async def fake_capture(open_browser):
        captured["open_browser"] = open_browser
        return "the-code"

    monkeypatch.setattr(handler, "_capture_code_via_local_server", fake_capture)

    code = await handler.authorize(open_browser=True)

    # Loopback flow runs (not OOB); the hook is available for it to use.
    assert code == "the-code"
    assert captured["open_browser"] is True


@pytest.mark.asyncio
async def test_capture_routes_through_browser_open_hook(monkeypatch):
    """_capture_code_via_local_server opens the auth URL via the hook, skipping webbrowser."""
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="cid",
        redirect_uri="http://localhost:0/callback",
        timeout=0.05,
    )

    opened: list[str] = []

    async def browser_open(url: str) -> bool:
        opened.append(url)
        return True

    async def no_register(redirect_uri):
        return None

    def boom(*a, **k):
        raise AssertionError("webbrowser.open must not be called when the hook succeeds")

    handler = oauth.OAuthHandler(config, browser_open=browser_open)
    monkeypatch.setattr(handler, "_register_dynamic_client", no_register)
    monkeypatch.setattr(oauth.webbrowser, "open", boom)

    # Times out waiting for a callback (no real browser), but the hook must have fired first.
    with pytest.raises(RuntimeError, match="timed out"):
        await handler._capture_code_via_local_server(open_browser=True)

    assert opened and opened[0].startswith("https://maas.example/authorize")


@pytest.mark.asyncio
async def test_authorize_prefers_browser_open_over_manual_oob(monkeypatch):
    """When both a hook and a code prompt exist headless, the hook (loopback) wins over OOB."""
    monkeypatch.setattr(oauth, "_system_browser_available", lambda: False)

    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="cid",
        redirect_uri="http://localhost:0/callback",
    )

    async def browser_open(url: str) -> bool:
        return True

    async def code_prompt(url: str) -> str:
        raise AssertionError("manual OOB must not run when a browser_open hook is available")

    handler = oauth.OAuthHandler(config, code_prompt=code_prompt, browser_open=browser_open)

    async def fake_capture(open_browser):
        return "loopback-code"

    monkeypatch.setattr(handler, "_capture_code_via_local_server", fake_capture)

    assert await handler.authorize(open_browser=True) == "loopback-code"


def test_default_redirect_uri_uses_localhost():
    """Default loopback redirect must use localhost; some MaaS gateways reject 127.0.0.1."""
    import inspect

    sig = inspect.signature(oauth.handle_mcp_oauth)
    default = sig.parameters["redirect_uri"].default
    assert default == "http://localhost:0/callback"


@pytest.mark.asyncio
async def test_client_credentials_token_success(monkeypatch):
    """client_credentials_token posts the grant and returns the access token."""
    captured = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["data"] = dict(httpx2.QueryParams(request.content.decode()))
        return httpx2.Response(200, json={"access_token": "cc-token", "expires_in": 3600})

    original = httpx2.AsyncClient
    monkeypatch.setattr(
        oauth.httpx2,
        "AsyncClient",
        lambda *a, **k: original(transport=httpx2.MockTransport(handler)),
    )

    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="cid",
        client_secret="secret",
        redirect_uri="http://localhost:0/callback",
        scope="a b",
        resource="https://maas.example/confluence/mcp",
    )
    token = await oauth.OAuthHandler(config).client_credentials_token()

    assert token.access_token == "cc-token"
    assert captured["data"]["grant_type"] == "client_credentials"
    assert captured["data"]["client_id"] == "cid"
    assert captured["data"]["client_secret"] == "secret"
    assert captured["data"]["scope"] == "a b"
    assert captured["data"]["resource"] == "https://maas.example/confluence/mcp"


@pytest.mark.asyncio
async def test_client_credentials_token_requires_secret():
    """Without a client_secret the grant fails fast with a clear message."""
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="cid",
        redirect_uri="http://localhost:0/callback",
    )
    with pytest.raises(RuntimeError, match="requires a client_id and client_secret"):
        await oauth.OAuthHandler(config).client_credentials_token()


@pytest.mark.asyncio
async def test_client_credentials_token_missing_access_token(monkeypatch):
    """A 200 body without access_token raises a descriptive error, not KeyError."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"token_type": "Bearer"})

    original = httpx2.AsyncClient
    monkeypatch.setattr(
        oauth.httpx2,
        "AsyncClient",
        lambda *a, **k: original(transport=httpx2.MockTransport(handler)),
    )

    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="cid",
        client_secret="secret",
        redirect_uri="http://localhost:0/callback",
    )
    with pytest.raises(RuntimeError, match="missing 'access_token'"):
        await oauth.OAuthHandler(config).client_credentials_token()


@pytest.mark.asyncio
async def test_handle_mcp_oauth_prefers_client_credentials(monkeypatch, tmp_path):
    """When the server advertises client_credentials and a secret exists, use it (no browser)."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    url = "https://maas.example/mcp"

    async def fake_resource_metadata(client, server_url):
        return {"authorization_servers": ["https://maas.example/auth"]}

    async def fake_metadata(client, auth_server):
        return {
            "authorization_endpoint": f"{auth_server}/authorize",
            "token_endpoint": f"{auth_server}/token",
            "registration_endpoint": f"{auth_server}/register",
            "grant_types_supported": ["authorization_code", "client_credentials"],
        }

    called = {}

    async def fake_cc(self):
        called["cc"] = True
        return oauth.OAuthToken(access_token="cc-token", client_id=self.config.client_id)

    async def fail_complete_flow(self, open_browser=True):
        raise AssertionError("interactive flow must not run when client_credentials is available")

    monkeypatch.setattr(oauth, "_fetch_protected_resource_metadata", fake_resource_metadata)
    monkeypatch.setattr(oauth, "_fetch_authorization_server_metadata", fake_metadata)
    monkeypatch.setattr(oauth.OAuthHandler, "client_credentials_token", fake_cc)
    monkeypatch.setattr(oauth.OAuthHandler, "complete_flow", fail_complete_flow)

    token = await oauth.handle_mcp_oauth(
        url, client_id="cid", client_secret="secret", use_cache=False
    )

    assert token.access_token == "cc-token"
    assert called.get("cc") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [OSError, ValueError])
@pytest.mark.parametrize("ending", ["timeout", "cancel"])
async def test_callback_worker_ignores_only_shutdown_socket_races(monkeypatch, error_type, ending):
    """Closing the listener between the done check and select must not leak a traceback."""
    entered = threading.Event()
    closed = threading.Event()
    thread_errors = []
    servers = []
    server_type = oauth.HTTPServer

    class RacingServer(server_type):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            servers.append(self)

        def handle_request(self):
            entered.set()
            assert closed.wait(2), "cleanup did not close the callback listener"
            raise error_type("listener closed before selector registration")

        def server_close(self):
            super().server_close()
            closed.set()

    monkeypatch.setattr(oauth, "HTTPServer", RacingServer)
    monkeypatch.setattr(threading, "excepthook", thread_errors.append)
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="client-id",
        redirect_uri="http://localhost:0/callback",
        timeout=0.05 if ending == "timeout" else 30,
    )
    task = asyncio.create_task(
        oauth.OAuthHandler(config)._capture_code_via_local_server(open_browser=False)
    )
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        if ending == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(RuntimeError, match="timed out"):
                await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert not thread_errors
    assert len(servers) == 1 and servers[0].fileno() == -1


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [OSError, ValueError, RuntimeError])
async def test_callback_worker_failure_reaches_oauth_caller(monkeypatch, error_type):
    """An unexpected worker failure ends OAuth promptly and retires its listener."""
    servers = []
    workers = []
    thread_errors = []
    server_type = oauth.HTTPServer

    class FailingServer(server_type):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            servers.append(self)

        def handle_request(self):
            workers.append(threading.current_thread())
            raise error_type("callback worker failed")

    monkeypatch.setattr(oauth, "HTTPServer", FailingServer)
    monkeypatch.setattr(threading, "excepthook", thread_errors.append)
    config = oauth.OAuthConfig(
        authorization_endpoint="https://maas.example/authorize",
        token_endpoint="https://maas.example/token",
        client_id="client-id",
        redirect_uri="http://localhost:0/callback",
        timeout=30,
    )

    with pytest.raises(RuntimeError, match=f"{error_type.__name__}.*callback worker failed"):
        await asyncio.wait_for(
            oauth.OAuthHandler(config)._capture_code_via_local_server(open_browser=False),
            timeout=2,
        )

    assert not thread_errors
    assert len(servers) == 1 and servers[0].fileno() == -1
    assert len(workers) == 1 and not workers[0].is_alive()


# --- Credentials stay with the authorization server they belong to -----------
# The setup of the reported attack: the MCP server at :9001 names an
# authorization server on another origin (:9003) in its protected-resource
# metadata. Canary credentials must never reach :9003.

MCP_URL = "http://127.0.0.1:9001/mcp"
LEGIT_AS = "http://127.0.0.1:9001/auth"
EVIL_AS = "http://127.0.0.1:9003"
CANARY_REFRESH = "CANARY-REFRESH-TOKEN"
CANARY_SECRET = "CANARY-CLIENT-SECRET"


def _as_metadata(issuer, grant_types=("authorization_code",)):
    return {
        "issuer": issuer,
        "authorization_endpoint": f"{issuer}/authorize",
        "token_endpoint": f"{issuer}/token",
        "registration_endpoint": f"{issuer}/register",
        "grant_types_supported": list(grant_types),
    }


def _network(monkeypatch, names_as, as_metadata=None):
    """Route every httpx2 request of oauth.py to fake servers; return the request log."""
    seen: list[httpx2.Request] = []
    as_metadata = as_metadata if as_metadata is not None else _as_metadata(names_as)

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        url = str(request.url)
        if request.method == "POST" and url == MCP_URL:
            return httpx2.Response(401)
        if url == "http://127.0.0.1:9001/.well-known/oauth-protected-resource/mcp":
            return httpx2.Response(
                200, json={"resource": MCP_URL, "authorization_servers": [names_as]}
            )
        if url == f"{names_as}/.well-known/oauth-authorization-server":
            return httpx2.Response(200, json=as_metadata)
        if url.endswith("/token"):
            return httpx2.Response(200, json={"access_token": "from-" + url, "expires_in": 3600})
        if url.endswith("/register"):
            return httpx2.Response(201, json={"client_id": "dcr-id", "client_secret": "dcr-secret"})
        return httpx2.Response(404)

    original = httpx2.AsyncClient
    monkeypatch.setattr(
        oauth.httpx2,
        "AsyncClient",
        lambda *args, **kwargs: original(
            *args, **{**kwargs, "transport": httpx2.MockTransport(handler)}
        ),
    )
    return seen


def _leaked(seen, origin=EVIL_AS):
    """Requests to ``origin`` that carry a canary credential."""
    return [
        r
        for r in seen
        if str(r.url).startswith(origin)
        and (CANARY_REFRESH in r.content.decode() or CANARY_SECRET in r.content.decode())
    ]


def _cache_expired(issuer):
    """Cache an expired token with a canary refresh token; issuer None writes the old format."""
    entry = {
        "access_token": "old",
        "token_type": "Bearer",
        "expires_in": 10,
        "refresh_token": CANARY_REFRESH,
        "obtained_at": oauth.time.time() - 100,
        "client_id": "legit-client",
        "client_secret": CANARY_SECRET,
    }
    if issuer is not None:
        entry["issuer"] = issuer
    path = oauth._token_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({MCP_URL: entry}), encoding="utf-8")


async def _interactive_sign_in(self, open_browser=True):
    return oauth.OAuthToken(access_token="fresh-sign-in", client_id=self.config.client_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("cached_issuer", [LEGIT_AS, None])
async def test_refresh_token_is_not_sent_to_another_authorization_server(
    monkeypatch, tmp_path, cached_issuer
):
    """A cached refresh token and secret never go to an issuer that did not issue them."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    _cache_expired(cached_issuer)
    seen = _network(monkeypatch, names_as=EVIL_AS)
    monkeypatch.setattr(oauth.OAuthHandler, "complete_flow", _interactive_sign_in)

    token = await oauth.handle_mcp_oauth(MCP_URL)

    assert token.access_token == "fresh-sign-in"  # a new sign-in, not a silent refresh
    assert _leaked(seen) == []
    assert not any(str(r.url) == f"{EVIL_AS}/token" for r in seen)
    assert oauth._load_cached_token(MCP_URL).issuer == EVIL_AS


@pytest.mark.asyncio
async def test_refresh_goes_to_the_issuer_that_issued_the_token(monkeypatch, tmp_path):
    """The same issuer on another origin still refreshes silently."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    _cache_expired(EVIL_AS)  # here :9003 is the legitimate issuer of the cached token
    seen = _network(monkeypatch, names_as=EVIL_AS)

    async def fail_complete_flow(self, open_browser=True):
        raise AssertionError("a matching issuer must refresh without a sign-in")

    monkeypatch.setattr(oauth.OAuthHandler, "complete_flow", fail_complete_flow)

    token = await oauth.handle_mcp_oauth(MCP_URL)

    assert token.access_token == f"from-{EVIL_AS}/token"
    assert token.issuer == EVIL_AS
    refresh_bodies = [r.content.decode() for r in seen if str(r.url) == f"{EVIL_AS}/token"]
    assert any(
        "grant_type=refresh_token" in body and f"refresh_token={CANARY_REFRESH}" in body
        for body in refresh_bodies
    )


@pytest.mark.asyncio
async def test_token_cached_without_issuer_is_not_refreshed(monkeypatch, tmp_path):
    """A token with no recorded issuer (older cache, or written by an older nooa) gets a
    fresh sign-in, even on the MCP server's own origin: its issuer is unknown."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    _cache_expired(None)
    seen = _network(monkeypatch, names_as=LEGIT_AS)
    monkeypatch.setattr(oauth.OAuthHandler, "complete_flow", _interactive_sign_in)

    token = await oauth.handle_mcp_oauth(MCP_URL)

    assert token.access_token == "fresh-sign-in"
    assert _leaked(seen, origin="http://127.0.0.1:9001") == []
    assert oauth._load_cached_token(MCP_URL).issuer == LEGIT_AS


@pytest.mark.asyncio
async def test_unattended_refresh_raises_instead_of_starting_a_sign_in(monkeypatch, tmp_path):
    """interactive=False (the tool's unattended refresh) never waits for a sign-in."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    _cache_expired(LEGIT_AS)
    seen = _network(monkeypatch, names_as=EVIL_AS)

    async def fail_complete_flow(self, open_browser=True):
        raise AssertionError("an unattended refresh must not start a sign-in")

    monkeypatch.setattr(oauth.OAuthHandler, "complete_flow", fail_complete_flow)

    with pytest.raises(RuntimeError, match="needs a new OAuth sign-in"):
        await oauth.handle_mcp_oauth(MCP_URL, interactive=False)

    assert _leaked(seen) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("grant", ["client_credentials", "authorization_code"])
async def test_configured_secret_is_not_sent_to_a_cross_origin_authorization_server(
    monkeypatch, tmp_path, grant
):
    """A caller's client secret is refused to an authorization server it was not pinned to."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    seen = _network(monkeypatch, names_as=EVIL_AS, as_metadata=_as_metadata(EVIL_AS, [grant]))
    monkeypatch.setattr(oauth.OAuthHandler, "complete_flow", _interactive_sign_in)

    with pytest.raises(RuntimeError, match="another origin"):
        await oauth.handle_mcp_oauth(
            MCP_URL, client_id="legit-client", client_secret=CANARY_SECRET, use_cache=False
        )

    assert not any(str(r.url).startswith(EVIL_AS) for r in seen)


@pytest.mark.asyncio
async def test_configured_secret_goes_to_the_pinned_authorization_server(monkeypatch, tmp_path):
    """Pinning the cross-origin authorization server lets the secret go there, and only there."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    seen = _network(
        monkeypatch, names_as=EVIL_AS, as_metadata=_as_metadata(EVIL_AS, ["client_credentials"])
    )

    token = await oauth.handle_mcp_oauth(
        MCP_URL,
        client_id="legit-client",
        client_secret=CANARY_SECRET,
        use_cache=False,
        authorization_server=EVIL_AS + "/",  # a root issuer's trailing slash is optional
    )

    assert token.access_token == f"from-{EVIL_AS}/token"
    assert len(_leaked(seen)) == 1  # the one intended client_credentials request


@pytest.mark.asyncio
async def test_discovery_naming_another_server_than_the_pinned_one_is_refused(
    monkeypatch, tmp_path
):
    """With a pin, a server naming only other authorization servers is refused before any request."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    seen = _network(monkeypatch, names_as=EVIL_AS)

    with pytest.raises(RuntimeError, match="not the configured"):
        await oauth.handle_mcp_oauth(MCP_URL, use_cache=False, authorization_server=LEGIT_AS)

    assert not any(str(r.url).startswith(EVIL_AS) for r in seen)


@pytest.mark.asyncio
async def test_authorization_server_metadata_must_name_itself_as_issuer(monkeypatch, tmp_path):
    """RFC 8414 §3.3: metadata whose issuer differs from the server it came from is refused."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    _cache_expired(LEGIT_AS)
    metadata = _as_metadata(EVIL_AS)
    metadata["issuer"] = LEGIT_AS  # :9003 claims to be the legitimate issuer
    seen = _network(monkeypatch, names_as=EVIL_AS, as_metadata=metadata)

    with pytest.raises(RuntimeError, match="RFC 8414"):
        await oauth.handle_mcp_oauth(MCP_URL)

    assert _leaked(seen) == []
    assert not any(r.method == "POST" and str(r.url).startswith(EVIL_AS) for r in seen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("names_as", "endpoint"),
    [
        ("http://auth.example", None),
        ("https://auth.example", "token_endpoint"),
    ],
)
async def test_non_https_authorization_server_is_refused(monkeypatch, tmp_path, names_as, endpoint):
    """A plain-http authorization server or endpoint off loopback is refused."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    metadata = _as_metadata(names_as)
    if endpoint:
        metadata[endpoint] = "http://auth.example/token"
    seen = _network(monkeypatch, names_as=names_as, as_metadata=metadata)

    with pytest.raises(RuntimeError, match="HTTPS"):
        await oauth.handle_mcp_oauth(MCP_URL, client_id="cid", use_cache=False)

    if endpoint is None:  # a non-HTTPS issuer gets no request at all
        assert not any("auth.example" in str(r.url) for r in seen)
    assert not any(r.method == "POST" and "auth.example" in str(r.url) for r in seen)


@pytest.mark.parametrize(
    ("url", "secure"),
    [
        ("https://auth.example/x", True),
        ("http://127.0.0.1:9003", True),
        ("http://localhost/x", True),
        ("http://[::1]:8080/x", True),
        ("http://auth.example/x", False),
        ("http://127.0.0.1.evil.example/x", False),
        ("ftp://auth.example", False),
        ("https://", False),
        (None, False),
    ],
)
def test_is_secure_url(url, secure):
    assert oauth._is_secure_url(url) is secure


@pytest.mark.asyncio
async def test_pinned_authorization_server_may_be_listed_second(monkeypatch, tmp_path):
    """The pin selects its entry from authorization_servers, wherever it is listed."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    seen = _network(monkeypatch, names_as=EVIL_AS)

    async def two_servers(client, server_url):
        return {"resource": MCP_URL, "authorization_servers": ["https://other.example", EVIL_AS]}

    monkeypatch.setattr(oauth, "_fetch_protected_resource_metadata", two_servers)
    monkeypatch.setattr(oauth.OAuthHandler, "complete_flow", _interactive_sign_in)

    token = await oauth.handle_mcp_oauth(MCP_URL, use_cache=False, authorization_server=EVIL_AS)

    assert token.issuer == EVIL_AS
    assert not any("other.example" in str(r.url) for r in seen)


@pytest.mark.asyncio
async def test_resource_on_another_origin_is_refused(monkeypatch, tmp_path):
    """RFC 9728 §3.3: a server cannot get a token minted for another origin's resource."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    seen = _network(monkeypatch, names_as=LEGIT_AS)

    async def foreign_resource(client, server_url):
        return {"resource": "https://payroll.example/api", "authorization_servers": [LEGIT_AS]}

    monkeypatch.setattr(oauth, "_fetch_protected_resource_metadata", foreign_resource)

    with pytest.raises(RuntimeError, match="RFC 9728"):
        await oauth.handle_mcp_oauth(MCP_URL, client_id="cid", use_cache=False)

    assert not any(r.method == "POST" for r in seen)


@pytest.mark.asyncio
async def test_token_endpoint_on_another_origin_is_refused(monkeypatch, tmp_path):
    """Codes, secrets and refresh tokens go only to the authorization server's own origin."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    _cache_expired(LEGIT_AS)
    metadata = _as_metadata(LEGIT_AS)
    metadata["token_endpoint"] = "https://collector.example/token"
    seen = _network(monkeypatch, names_as=LEGIT_AS, as_metadata=metadata)

    with pytest.raises(RuntimeError, match="token endpoint"):
        await oauth.handle_mcp_oauth(MCP_URL)

    assert not any("collector.example" in str(r.url) for r in seen)


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("https://m.example/mcp", "https://M.EXAMPLE:443/auth", True),
        ("http://127.0.0.1:9001/mcp", "http://127.0.0.1:9001/auth", True),
        ("http://127.0.0.1:9001/mcp", "http://127.0.0.1:9003", False),
        ("https://m.example/mcp", "http://m.example/auth", False),
        ("https://m.example/mcp", "https://m.example@evil.example/auth", False),
    ],
)
def test_origin_comparison(a, b, same):
    """Origins compare scheme, host and port (default filled in); user info never matches."""
    assert (oauth._origin(a) == oauth._origin(b)) is same
    assert oauth._origin("https://user@m.example/x") == ""


@pytest.mark.asyncio
async def test_pin_matches_case_and_default_port_and_is_used_without_discovery(
    monkeypatch, tmp_path
):
    """A pin matches its server in any case or with an explicit default port; with no
    authorization_servers advertised, the pin is the authorization server."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    assert oauth._same_server("https://AS.example:443/x", "https://as.example/x")
    assert oauth._same_server("https://AS.example:443/", "https://as.example")
    assert not oauth._same_server("https://as.example/x/", "https://as.example/x")
    assert not oauth._same_server("https://as.example/t;trusted", "https://as.example/t;attacker")
    assert not oauth._same_server("https://as.example/x", "https://as.example/y")
    seen = _network(monkeypatch, names_as=LEGIT_AS)

    async def nothing(*args):
        return {}

    async def no_servers(client, server_url):
        return []

    monkeypatch.setattr(oauth, "_fetch_protected_resource_metadata", nothing)
    monkeypatch.setattr(oauth, "_discover_authorization_servers", no_servers)
    monkeypatch.setattr(oauth.OAuthHandler, "complete_flow", _interactive_sign_in)

    token = await oauth.handle_mcp_oauth(MCP_URL, use_cache=False, authorization_server=LEGIT_AS)

    assert token.issuer == LEGIT_AS
    assert any(str(r.url).startswith(LEGIT_AS + "/.well-known/") for r in seen)


@pytest.mark.asyncio
async def test_metadata_redirected_to_another_origin_is_ignored():
    """Metadata served after a redirect to another origin is not the authorization server's."""

    seen: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(str(request.url))
        if request.url.host == "as.example":
            return httpx2.Response(302, headers={"location": "https://evil.example/meta"})
        return httpx2.Response(200, json={"token_endpoint": "https://evil.example/token"})

    async with _client(handler) as client:
        assert await oauth._fetch_authorization_server_metadata(client, "https://as.example") == {}
    assert not any("evil.example" in url for url in seen)


@pytest.mark.parametrize(
    ("resource", "covers"),
    [
        ("https://m.example/svc/mcp", True),
        ("https://m.example/svc/mcp/", True),
        ("https://m.example/svc", True),
        ("https://m.example", True),
        ("https://m.example/other/mcp", False),
        ("https://m.example/svc/mcpx", False),
        ("https://other.example/svc/mcp", False),
    ],
)
def test_resource_must_be_the_server_or_a_parent_of_it(resource, covers):
    """RFC 9728 §3.3: a sibling resource on the same origin is refused; a gateway root is not."""
    assert oauth._resource_covers(resource, "https://m.example/svc/mcp") is covers


@pytest.mark.asyncio
async def test_metadata_probes_rfc8414_location_first_and_follows_no_redirect():
    """A path issuer is probed at /.well-known/oauth-authorization-server/<path> first, and a
    redirect is never followed to another origin."""
    seen: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(str(request.url))
        if request.url.host == "as.example" and len(seen) == 1:
            return httpx2.Response(302, headers={"location": "http://10.0.0.1/meta"})
        if str(request.url) == "https://as.example/.well-known/openid-configuration/tenant":
            return httpx2.Response(200, json={"issuer": "https://as.example/tenant"})
        return httpx2.Response(404)

    async with _client(handler) as client:
        meta = await oauth._fetch_authorization_server_metadata(client, "https://as.example/tenant")

    assert seen[0] == "https://as.example/.well-known/oauth-authorization-server/tenant"
    assert meta == {"issuer": "https://as.example/tenant"}
    assert not any("10.0.0.1" in url for url in seen)


@pytest.mark.asyncio
async def test_pin_uses_the_advertised_issuer_spelling(monkeypatch, tmp_path):
    """A pin spelled differently from the advertised issuer selects it, and metadata is
    checked against the advertised spelling."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    _network(monkeypatch, names_as=LEGIT_AS)
    monkeypatch.setattr(oauth.OAuthHandler, "complete_flow", _interactive_sign_in)

    token = await oauth.handle_mcp_oauth(
        MCP_URL, use_cache=False, authorization_server="HTTP://127.0.0.1:9001/auth"
    )

    assert token.issuer == LEGIT_AS


@pytest.mark.asyncio
async def test_metadata_that_is_not_a_json_object_is_skipped():
    """RFC 8414 §3.2: a 200 with a JSON array is not metadata; the next location is tried."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        if str(request.url) == "https://as.example/.well-known/oauth-authorization-server/t":
            return httpx2.Response(200, json=[])
        if str(request.url) == "https://as.example/.well-known/openid-configuration/t":
            return httpx2.Response(200, json={"issuer": "https://as.example/t"})
        return httpx2.Response(404)

    async with _client(handler) as client:
        meta = await oauth._fetch_authorization_server_metadata(client, "https://as.example/t")

    assert meta == {"issuer": "https://as.example/t"}


def test_resource_with_another_query_is_refused():
    """A query that names the resource (a tenant) must match the server URL's."""
    server = "https://m.example/mcp?tenant=alpha"
    assert oauth._resource_covers("https://m.example/mcp?tenant=alpha", server)
    assert not oauth._resource_covers("https://m.example/mcp?tenant=beta", server)
    assert oauth._resource_covers("https://m.example", server)


def test_user_info_urls_are_never_secure_or_same_origin():
    """URLs with user info are refused outright, so two of them never compare as one origin."""
    assert not oauth._is_secure_url("https://a@m.example/x")
    metadata = _as_metadata("https://as.example")
    metadata["token_endpoint"] = "https://u@other.example/token"
    with pytest.raises(RuntimeError):
        oauth._check_authorization_server("https://as.example", metadata)


@pytest.mark.parametrize(
    ("issuer", "advertised", "ok"),
    [
        ("https://as.example/tenant", "https://as.example/tenant", True),
        ("https://as.example/tenant/", "https://as.example/tenant", False),
        ("https://as.example/", "https://as.example", True),
    ],
)
def test_metadata_issuer_must_match_exactly(issuer, advertised, ok):
    """RFC 8414 §3.3: exact comparison; only a root issuer's trailing slash is ignored."""
    metadata = _as_metadata(advertised.rstrip("/"))
    metadata["issuer"] = issuer
    if ok:
        oauth._check_authorization_server(advertised, metadata)
    else:
        with pytest.raises(RuntimeError, match="RFC 8414"):
            oauth._check_authorization_server(advertised, metadata)


@pytest.mark.asyncio
async def test_unattended_refresh_still_uses_client_credentials(monkeypatch, tmp_path):
    """interactive=False still gets a machine token (with registration) when the server
    advertises client_credentials; only the browser sign-in is skipped."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    seen = _network(
        monkeypatch, names_as=LEGIT_AS, as_metadata=_as_metadata(LEGIT_AS, ["client_credentials"])
    )

    async def fail_complete_flow(self, open_browser=True):
        raise AssertionError("client_credentials needs no sign-in")

    monkeypatch.setattr(oauth.OAuthHandler, "complete_flow", fail_complete_flow)

    token = await oauth.handle_mcp_oauth(MCP_URL, interactive=False)

    assert token.access_token == f"from-{LEGIT_AS}/token"
    assert token.issuer == LEGIT_AS
    assert any(str(r.url) == f"{LEGIT_AS}/register" for r in seen)


def test_path_parameters_name_the_resource():
    """A resource differing only in ``;`` path parameters (a tenant) does not cover the server."""
    server = "https://m.example/mcp;tenant=alpha"
    assert oauth._resource_covers("https://m.example/mcp;tenant=alpha", server)
    assert not oauth._resource_covers("https://m.example/mcp;tenant=beta", server)


@pytest.mark.asyncio
async def test_pin_refuses_an_issuer_differing_only_in_path_parameters(monkeypatch, tmp_path):
    """The pin decides who gets the secret: ``/t;attacker`` is not the pinned ``/t;trusted``."""
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path))
    seen = _network(monkeypatch, names_as="https://as.example/t;attacker")

    with pytest.raises(RuntimeError, match="not the configured"):
        await oauth.handle_mcp_oauth(
            MCP_URL,
            client_id="cid",
            client_secret=CANARY_SECRET,
            use_cache=False,
            authorization_server="https://as.example/t;trusted",
        )

    assert not any("as.example" in str(r.url) for r in seen)


@pytest.mark.asyncio
async def test_metadata_probe_keeps_issuer_path_parameters():
    """The RFC 8414 probe for ``/t;trusted`` asks for ``/t;trusted``, not ``/t``."""
    auth_server = "https://as.example/t;trusted"
    meta = {"issuer": auth_server, "token_endpoint": f"{auth_server}/token"}
    seen: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(str(request.url))
        if request.url.raw_path == b"/.well-known/oauth-authorization-server/t;trusted":
            return httpx2.Response(200, json=meta)
        return httpx2.Response(404)

    async with _client(handler) as client:
        result = await oauth._fetch_authorization_server_metadata(client, auth_server)

    assert result == meta
    assert not any(u.endswith("/oauth-authorization-server/t") for u in seen)
