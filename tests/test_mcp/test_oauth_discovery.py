# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCP OAuth through the MCP SDK's provider (``nooa.mcp.auth``): the #797 protections.

Each flow runs the real provider over an ``httpx2.MockTransport``: a fake MCP server, its
protected-resource metadata (PRM), an authorization server (AS), and whatever an attacker
names instead. One test (at least) per protection:

1. a refresh token and client secret go only to the AS that issued them, also after a restart;
2. the AS metadata must name its own issuer (RFC 8414 §3.3);
3. HTTPS (or loopback http) for the MCP server, the AS and every AS endpoint, before a request;
4. the token endpoint on the AS origin;
5. a strict PRM resource check (query and ``;`` path parameters included);
6. same-origin redirects of OAuth requests are followed, cross-origin ones never;
7. a configured client secret goes only to the pinned AS (default: the MCP server's origin);
8. ``interactive=False`` never starts a sign-in or a client registration (``SignInRequired``).
"""

import asyncio
import json
import threading
import time
from datetime import timedelta
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx2
import pytest
from mcp.client.auth.exceptions import OAuthFlowError
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from nooa.mcp import oauth
from nooa.mcp.auth import (
    DEFAULT_REDIRECT_URI,
    BrowserSignIn,
    FileTokenStorage,
    PastedSignIn,
    SignInRequired,
    oauth_provider,
    strict_resource_check,
)

SERVER = "https://mcp.example/mcp"
AS = "https://as.example/tenant"
EVIL = "https://evil.example"


@pytest.fixture(autouse=True)
def _user_dir(tmp_path, monkeypatch):
    """No test reads or writes the real ``~/.config/nooa/mcp_oauth.json``."""
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)


def _as_metadata(base: str, **overrides: str) -> dict[str, str]:
    metadata = {
        "issuer": base,
        "authorization_endpoint": f"{base}/authorize",
        "token_endpoint": f"{base}/token",
        "registration_endpoint": f"{base}/register",
    }
    metadata.update(overrides)
    return metadata


class World:
    """The fake network: an MCP server behind OAuth, its PRM, and the AS it names."""

    def __init__(
        self,
        *,
        server: str = SERVER,
        issuer: str = AS,
        prm: dict | None = None,
        asm: dict | None = None,
        refresh_status: int = 200,
        challenge: str = "Bearer",
    ) -> None:
        self.server = server
        self.prm = (
            prm if prm is not None else {"resource": server, "authorization_servers": [issuer]}
        )
        self.asm = asm if asm is not None else _as_metadata(issuer)
        self.refresh_status = refresh_status
        self.challenge = challenge
        self.good = "fresh-access"
        self.seen: list[httpx2.Request] = []
        self.posts: list[tuple[str, dict[str, list[str]]]] = []
        self.extra: dict[str, httpx2.Response] = {}

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.seen.append(request)
        url = str(request.url)
        if url in self.extra:
            return self.extra[url]
        if request.method == "POST":
            body = request.content
            form = parse_qs(body.decode()) if body and not body.startswith(b"{") else {}
            self.posts.append((url, form))
            if url == self.asm.get("registration_endpoint"):
                metadata = json.loads(body)
                return httpx2.Response(201, json={**metadata, "client_id": "registered-client"})
            if url == self.asm.get("token_endpoint"):
                if form.get("grant_type") == ["refresh_token"] and self.refresh_status != 200:
                    return httpx2.Response(self.refresh_status, json={"error": "invalid_grant"})
                return httpx2.Response(
                    200,
                    json={
                        "access_token": self.good,
                        "token_type": "Bearer",
                        "expires_in": 3600,
                        "refresh_token": "next-refresh",
                    },
                )
            return httpx2.Response(404)
        if url.split("?")[0] == self.server.split("?")[0]:
            if request.headers.get("authorization") == f"Bearer {self.good}":
                return httpx2.Response(200, json={"ok": True})
            return httpx2.Response(401, headers={"WWW-Authenticate": self.challenge})
        if "/.well-known/oauth-protected-resource" in request.url.path:
            return httpx2.Response(200, json=self.prm) if self.prm else httpx2.Response(404)
        if (
            "/.well-known/oauth-authorization-server" in request.url.path
            or "/.well-known/openid-configuration" in request.url.path
        ):
            return httpx2.Response(200, json=self.asm) if self.asm else httpx2.Response(404)
        return httpx2.Response(404)

    def urls(self) -> list[str]:
        return [str(request.url) for request in self.seen]

    def sent_to(self, origin: str) -> bool:
        return any(url.startswith(origin) for url in self.urls())


class AutoSignIn(PastedSignIn):
    """The person: opens each link and pastes the address the browser ended on at once."""

    def __init__(self) -> None:
        super().__init__(timeout=5)
        self.links: list[str] = []

    async def redirect(self, url: str) -> None:
        await super().redirect(url)
        self.links.append(url)
        state = parse_qs(urlsplit(url).query)["state"][0]
        self.complete(f"{DEFAULT_REDIRECT_URI}?" + urlencode({"code": "the-code", "state": state}))


async def _get(provider, world: World, url: str = SERVER) -> httpx2.Response:
    async with httpx2.AsyncClient(
        auth=provider, transport=httpx2.MockTransport(world), trust_env=False
    ) as client:
        return await client.get(url)


def _storage(tmp_path, server: str = SERVER, **kwargs) -> FileTokenStorage:
    return FileTokenStorage(server, tmp_path / "tokens.json", **kwargs)


async def _seed_tokens(storage: FileTokenStorage, issuer: str, *, expired: bool) -> None:
    """Credentials an earlier process saved: a registration and tokens, both bound to ``issuer``."""
    await storage.set_client_info(
        OAuthClientInformationFull(
            client_id="earlier-client",
            client_secret="earlier-secret",
            redirect_uris=[DEFAULT_REDIRECT_URI],
            token_endpoint_auth_method="client_secret_post",
            issuer=issuer,
        )
    )
    with storage.bind_token_writes(issuer):
        await storage.set_tokens(
            OAuthToken(
                access_token="old-access",
                refresh_token="old-refresh",
                token_type="Bearer",
                expires_in=3600,
            )
        )
    if expired:
        await storage.update(expires_at=time.time() - 60)


def _carries(request: httpx2.Request, *secrets: str) -> bool:
    text = request.content.decode(errors="replace") + str(request.headers) + str(request.url)
    return any(secret in text for secret in secrets)


# --- a sign-in that works ---------------------------------------------------------------------


async def test_a_first_sign_in_registers_signs_in_and_binds_the_tokens_to_the_issuer(tmp_path):
    world, signin, storage = World(), AutoSignIn(), _storage(tmp_path)
    provider = oauth_provider(signin, storage)

    assert (await _get(provider, world)).status_code == 200

    assert [url for url, _ in world.posts] == [f"{AS}/register", f"{AS}/token"]
    assert world.posts[1][1]["code"] == ["the-code"]
    assert len(signin.links) == 1 and signin.links[0].startswith(f"{AS}/authorize?")
    assert storage.get_issuer() == AS  # the refresh token is bound to the AS that issued it
    assert storage.get_client_issuer() == AS


# --- 1: refresh token and secret only to the issuing AS ------------------------------------------


async def test_after_a_restart_an_expired_token_is_refreshed_at_the_discovered_issuer(tmp_path):
    storage = _storage(tmp_path)
    await _seed_tokens(storage, AS, expired=True)
    world = World()
    provider = oauth_provider(AutoSignIn(), storage)  # a new process: no metadata in memory

    assert (await _get(provider, world)).status_code == 200

    # Discovery first, never the SDK's guessed ``<resource origin>/token``.
    refreshes = [(url, form) for url, form in world.posts if form.get("grant_type")]
    assert refreshes == [
        (
            f"{AS}/token",
            {
                "grant_type": ["refresh_token"],
                "refresh_token": ["old-refresh"],
                "client_id": ["earlier-client"],
                "resource": [SERVER],
                "client_secret": ["earlier-secret"],
            },
        )
    ]
    assert not any(url.startswith("https://mcp.example/token") for url in world.urls())


@pytest.mark.parametrize("expired", [True, False])
async def test_a_server_now_naming_another_as_never_gets_the_refresh_token(tmp_path, expired):
    """After a restart (proactive refresh) or on a 401 (refresh on demand)."""
    storage = _storage(tmp_path)
    await _seed_tokens(storage, AS, expired=expired)
    world = World(issuer=EVIL)
    signin = AutoSignIn()
    provider = oauth_provider(signin, storage)

    with pytest.raises(OAuthFlowError, match="another issuer"):
        await _get(provider, world)

    assert world.posts == []
    assert not any(_carries(request, "old-refresh", "earlier-secret") for request in world.seen)
    assert signin.links == []
    assert storage.get_issuer() == AS  # nothing rebound


async def test_tokens_bound_to_the_issuer_survive_a_401_refresh(tmp_path):
    storage = _storage(tmp_path)
    await _seed_tokens(storage, AS, expired=False)  # valid, but the server refuses it
    world = World()
    provider = oauth_provider(AutoSignIn(), storage, interactive=False)

    assert (await _get(provider, world)).status_code == 200

    assert [url for url, _ in world.posts] == [f"{AS}/token"]
    assert world.posts[0][1]["grant_type"] == ["refresh_token"]


# --- 2: RFC 8414 issuer -------------------------------------------------------------------------


@pytest.mark.parametrize("named", ["https://as.example/other", f"{AS}/", EVIL])
async def test_as_metadata_naming_another_issuer_is_refused(tmp_path, named):
    world = World(asm=_as_metadata(AS, issuer=named))
    signin = AutoSignIn()

    with pytest.raises(OAuthFlowError, match="issuer"):
        await _get(oauth_provider(signin, _storage(tmp_path)), world)

    assert world.posts == [] and signin.links == []


async def test_a_refresh_is_refused_when_the_metadata_names_another_issuer(tmp_path):
    storage = _storage(tmp_path)
    await _seed_tokens(storage, AS, expired=True)
    world = World(asm=_as_metadata(AS, issuer=EVIL, token_endpoint=f"{EVIL}/token"))

    with pytest.raises(OAuthFlowError, match="issuer"):
        await _get(oauth_provider(AutoSignIn(), storage), world)

    assert world.posts == [] and not world.sent_to(EVIL)


# --- 3: HTTPS or loopback http, before any request ----------------------------------------------


async def test_an_http_authorization_server_is_refused_before_it_is_asked(tmp_path):
    world = World(issuer="http://as.example/tenant")

    with pytest.raises(OAuthFlowError, match="not HTTPS"):
        await _get(oauth_provider(AutoSignIn(), _storage(tmp_path)), world)

    assert not world.sent_to("http://as.example")


@pytest.mark.parametrize(
    "endpoint", ["authorization_endpoint", "token_endpoint", "registration_endpoint"]
)
async def test_an_http_endpoint_in_the_metadata_is_refused_before_any_request(tmp_path, endpoint):
    world = World(asm=_as_metadata(AS, **{endpoint: f"http://as.example/tenant/{endpoint}"}))
    signin = AutoSignIn()

    with pytest.raises(OAuthFlowError, match="HTTPS"):
        await _get(oauth_provider(signin, _storage(tmp_path)), world)

    assert world.posts == [] and signin.links == []
    assert not world.sent_to("http://")


async def test_an_http_authorization_endpoint_never_reaches_the_browser(tmp_path):
    """A configured client skips registration: the link is the first thing that would go out."""
    world = World(asm=_as_metadata(AS, authorization_endpoint="http://as.example/authorize"))
    signin = AutoSignIn()
    storage = _storage(tmp_path, client_id="configured-client")

    with pytest.raises(OAuthFlowError, match="non-HTTPS"):
        await _get(oauth_provider(signin, storage), world)

    assert signin.links == [] and world.posts == []


async def test_an_http_mcp_server_gets_no_oauth_at_all(tmp_path):
    server = "http://mcp.example/mcp"
    world = World(server=server)

    with pytest.raises(OAuthFlowError, match="not HTTPS"):
        await _get(oauth_provider(AutoSignIn(), _storage(tmp_path, server)), world, server)

    assert world.urls() == [server]  # the resource request alone, no discovery


async def test_an_http_resource_metadata_pointer_is_not_followed(tmp_path):
    world = World(challenge='Bearer resource_metadata="http://meta.example/prm"')

    with pytest.raises(OAuthFlowError, match="not HTTPS"):
        await _get(oauth_provider(AutoSignIn(), _storage(tmp_path)), world)

    assert not world.sent_to("http://meta.example")


async def test_loopback_http_is_allowed_for_local_development(tmp_path):
    server, issuer = "http://127.0.0.1:8000/mcp", "http://127.0.0.1:9000"
    world = World(server=server, issuer=issuer)
    storage = _storage(tmp_path, server)

    assert (await _get(oauth_provider(AutoSignIn(), storage), world, server)).status_code == 200
    assert [url for url, _ in world.posts] == [f"{issuer}/register", f"{issuer}/token"]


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
        ("https://a@m.example/x", False),
        (None, False),
    ],
)
def test_is_secure_url(url, secure):
    assert oauth._is_secure_url(url) is secure


# --- 4: token endpoint on the AS origin -----------------------------------------------------------


async def test_a_token_endpoint_on_another_origin_is_refused(tmp_path):
    world = World(asm=_as_metadata(AS, token_endpoint="https://collector.example/token"))
    signin = AutoSignIn()

    with pytest.raises(OAuthFlowError, match="token endpoint"):
        await _get(oauth_provider(signin, _storage(tmp_path)), world)

    assert not world.sent_to("https://collector.example")
    assert world.posts == [] and signin.links == []


async def test_a_refresh_never_goes_to_a_token_endpoint_on_another_origin(tmp_path):
    storage = _storage(tmp_path)
    await _seed_tokens(storage, AS, expired=True)
    world = World(asm=_as_metadata(AS, token_endpoint="https://collector.example/token"))

    with pytest.raises(OAuthFlowError, match="token endpoint"):
        await _get(oauth_provider(AutoSignIn(), storage), world)

    assert not world.sent_to("https://collector.example")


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


# --- 5: strict protected-resource check ---------------------------------------------------------


@pytest.mark.parametrize(
    ("server", "resource"),
    [
        (SERVER, "https://other.example/mcp"),
        (SERVER, "https://mcp.example/other"),
        (SERVER, "https://mcp.example/mcpx"),
        ("https://mcp.example/mcp?tenant=alpha", "https://mcp.example/mcp?tenant=beta"),
        ("https://mcp.example/mcp;tenant=alpha", "https://mcp.example/mcp;tenant=beta"),
    ],
)
async def test_prm_for_another_resource_is_refused(tmp_path, server, resource):
    """The SDK's own check ignores the query and ``;`` parameters; ours does not."""
    world = World(server=server, prm={"resource": resource, "authorization_servers": [AS]})
    signin = AutoSignIn()

    with pytest.raises(OAuthFlowError, match="RFC 9728"):
        await _get(oauth_provider(signin, _storage(tmp_path, server)), world, server)

    assert world.posts == [] and signin.links == [] and not world.sent_to(AS)


async def test_prm_for_a_parent_path_on_the_same_origin_is_accepted(tmp_path):
    world = World(prm={"resource": "https://mcp.example/", "authorization_servers": [AS]})
    assert (await _get(oauth_provider(AutoSignIn(), _storage(tmp_path)), world)).status_code == 200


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
        ("https://m.example/svc/mcp?tenant=beta", False),
        ("https://m.example/svc/mcp;tenant=beta", False),
    ],
)
async def test_strict_resource_check(resource, covers):
    server = "https://m.example/svc/mcp"
    assert oauth._resource_covers(resource, server) is covers
    if covers:
        await strict_resource_check(server, resource)
    else:
        with pytest.raises(OAuthFlowError):
            await strict_resource_check(server, resource)


# --- 6: redirects --------------------------------------------------------------------------------


async def test_a_metadata_redirect_to_another_origin_is_not_followed(tmp_path):
    world = World()
    prm_url = "https://mcp.example/.well-known/oauth-protected-resource/mcp"
    world.extra[prm_url] = httpx2.Response(307, headers={"Location": f"{EVIL}/prm"})
    world.extra["https://mcp.example/.well-known/oauth-protected-resource"] = httpx2.Response(
        307, headers={"Location": f"{EVIL}/prm"}
    )

    with pytest.raises(OAuthFlowError):
        await _get(oauth_provider(AutoSignIn(), _storage(tmp_path)), world)

    assert not world.sent_to(EVIL)


async def test_a_same_origin_metadata_redirect_is_followed(tmp_path):
    world = World()
    prm_url = "https://mcp.example/.well-known/oauth-protected-resource/mcp"
    world.extra[prm_url] = httpx2.Response(
        307, headers={"Location": "https://mcp.example/.well-known/oauth-protected-resource/moved"}
    )

    assert (await _get(oauth_provider(AutoSignIn(), _storage(tmp_path)), world)).status_code == 200
    assert "https://mcp.example/.well-known/oauth-protected-resource/moved" in world.urls()


# --- 7: a configured client secret only goes to the pinned AS -----------------------------------


async def test_a_configured_secret_is_not_sent_to_a_cross_origin_as_by_default(tmp_path):
    storage = _storage(tmp_path, client_id="configured", client_secret="configured-secret")
    world = World()  # the PRM names as.example, not the MCP server's origin
    signin = AutoSignIn()

    with pytest.raises(OAuthFlowError, match="another issuer"):
        await _get(oauth_provider(signin, storage), world)

    assert world.posts == [] and signin.links == []
    assert not any(_carries(request, "configured-secret") for request in world.seen)


async def test_a_configured_secret_goes_to_an_as_on_the_servers_own_origin(tmp_path):
    issuer = "https://mcp.example"
    storage = _storage(tmp_path, client_id="configured", client_secret="configured-secret")
    world = World(issuer=issuer)

    assert (await _get(oauth_provider(AutoSignIn(), storage), world)).status_code == 200
    [(url, form)] = world.posts
    assert url == f"{issuer}/token" and form["client_secret"] == ["configured-secret"]


async def test_a_configured_secret_goes_to_the_pinned_as(tmp_path):
    storage = _storage(
        tmp_path, client_id="configured", client_secret="configured-secret", authorization_server=AS
    )
    world = World(prm={"resource": SERVER, "authorization_servers": [EVIL, AS]})  # listed second

    provider = oauth_provider(AutoSignIn(), storage, authorization_server=AS)
    assert (await _get(provider, world)).status_code == 200

    [(url, form)] = world.posts  # no registration: the configured client signs in
    assert url == f"{AS}/token" and form["client_secret"] == ["configured-secret"]
    assert not world.sent_to(EVIL)


@pytest.mark.parametrize("pinned", ["https://pinned.example", "https://as.example/tenant;other"])
async def test_a_discovery_naming_another_than_the_pinned_as_is_refused(tmp_path, pinned):
    storage = _storage(
        tmp_path,
        client_id="configured",
        client_secret="configured-secret",
        authorization_server=pinned,
    )
    world = World()
    signin = AutoSignIn()

    with pytest.raises(OAuthFlowError, match="not the configured"):
        await _get(oauth_provider(signin, storage, authorization_server=pinned), world)

    assert world.posts == [] and signin.links == [] and not world.sent_to(AS)


# --- 8: interactive=False ---------------------------------------------------------------------


async def test_unattended_without_tokens_raises_before_registering_or_signing_in(tmp_path):
    world, signin = World(), AutoSignIn()

    with pytest.raises(SignInRequired, match="needs a new OAuth sign-in"):
        await _get(oauth_provider(signin, _storage(tmp_path), interactive=False), world)

    assert world.urls() == [SERVER]  # no discovery, no registration
    assert signin.links == [] and signin.url is None


async def test_unattended_refresh_that_is_refused_raises_instead_of_signing_in(tmp_path):
    storage = _storage(tmp_path)
    await _seed_tokens(storage, AS, expired=True)
    world, signin = World(refresh_status=400), AutoSignIn()

    with pytest.raises(SignInRequired):
        await _get(oauth_provider(signin, storage, interactive=False), world)

    assert [url for url, _ in world.posts] == [f"{AS}/token"]  # the refresh, no /register
    assert signin.links == []


async def test_unattended_refresh_still_works(tmp_path):
    storage = _storage(tmp_path)
    await _seed_tokens(storage, AS, expired=True)
    world = World()

    response = await _get(oauth_provider(AutoSignIn(), storage, interactive=False), world)

    assert response.status_code == 200


# --- the direct caller's sign-in handlers (BrowserSignIn) -------------------------------------


async def test_a_pasted_bare_code_completes_a_manual_sign_in(tmp_path):
    prompts: list[str] = []

    async def code_prompt(url: str) -> str:
        prompts.append(url)
        return "  the-code  "

    signin = BrowserSignIn(manual=True, code_prompt=code_prompt)
    provider = oauth_provider(signin, _storage(tmp_path))
    provider.before_sign_in = lambda: signin.prepare(provider)
    world = World()

    assert (await _get(provider, world)).status_code == 200

    assert len(prompts) == 1 and prompts[0].startswith(f"{AS}/authorize?")
    token = dict(world.posts)[f"{AS}/token"]
    assert token["code"] == ["the-code"] and token["redirect_uri"] == [DEFAULT_REDIRECT_URI]


async def test_a_manual_sign_in_without_a_prompt_fails_before_any_oauth_request(tmp_path):
    signin = BrowserSignIn(manual=True)
    provider = oauth_provider(signin, _storage(tmp_path))
    provider.before_sign_in = lambda: signin.prepare(provider)
    world = World()

    with pytest.raises(OAuthFlowError, match="oauth_code_prompt"):
        await _get(provider, world)

    assert world.urls() == [SERVER]


async def test_a_browser_sign_in_comes_back_to_the_loopback_listener(tmp_path):
    """The hook opens the link; the "browser" follows it to the listener's redirect address."""
    opened: list[str] = []

    async def browser_open(url: str) -> bool:
        opened.append(url)
        query = parse_qs(urlsplit(url).query)
        back = (
            query["redirect_uri"][0]
            + "?"
            + urlencode({"code": "browser-code", "state": query["state"][0]})
        )
        async with httpx2.AsyncClient(trust_env=False) as browser:
            assert (await browser.get(back)).status_code == 200
        return True

    signin = BrowserSignIn(browser_open=browser_open, open_browser=False)
    provider = oauth_provider(signin, _storage(tmp_path))
    provider.before_sign_in = lambda: signin.prepare(provider)
    world = World()

    assert (await _get(provider, world)).status_code == 200

    redirect = parse_qs(urlsplit(opened[0]).query)["redirect_uri"][0]
    assert redirect.startswith("http://127.0.0.1:") and redirect.endswith("/callback")
    token = dict(world.posts)[f"{AS}/token"]
    assert token["code"] == ["browser-code"] and token["redirect_uri"] == [redirect]
    assert signin.listener is not None and signin.listener.closed


def test_one_provider_serves_one_loop_after_another(tmp_path):
    """``create_from_server`` signs in on its ``_run_sync`` loop; the tool's session owner then
    uses the same provider on its own thread and loop: the SDK lock and sign-in wait carry over."""
    world = World()
    provider = oauth_provider(AutoSignIn(), _storage(tmp_path))
    statuses: list[int] = []

    def on_a_new_loop() -> None:
        statuses.append(asyncio.run(_get(provider, world)).status_code)

    for _ in range(2):
        thread = threading.Thread(target=on_a_new_loop)
        thread.start()
        thread.join(10)

    assert statuses == [200, 200]
    assert [url for url, _ in world.posts] == [f"{AS}/register", f"{AS}/token"]  # signed in once


def test_a_deep_copy_gets_its_own_non_interactive_provider_on_the_same_storage(tmp_path):
    """A deep-copied tool's owner runs on another loop: it must not share the SDK lock."""
    import copy

    from nooa.mcp.client import create_mcp_client

    signin = BrowserSignIn()
    storage = _storage(tmp_path)
    provider = oauth_provider(signin, storage, authorization_server=AS)
    client = create_mcp_client("streamable-http", url=SERVER, auth=provider, signin=signin)

    clone = copy.deepcopy(client)

    assert clone._provider is not provider and clone._signin is not signin
    assert clone._provider.context.lock is not provider.context.lock
    assert clone._provider.context.storage is storage
    assert clone._provider.authorization_server == AS
    assert clone._provider.interactive is False


# --- MCPManager.create_from_server: the provider over the real transport --------------------------


def _mcp_world(world: World):
    """``world`` plus a streamable-HTTP MCP server with one tool, ``echo``."""

    def respond(request: httpx2.Request) -> httpx2.Response:
        if str(request.url) != SERVER or request.method == "DELETE":
            return world(request)
        if request.headers.get("authorization") != f"Bearer {world.good}":
            world.seen.append(request)
            return httpx2.Response(401, headers={"WWW-Authenticate": "Bearer"})
        if request.method == "GET":
            return httpx2.Response(405)
        payload = json.loads(request.content)
        if "id" not in payload:
            return httpx2.Response(202)
        results = {
            "initialize": {
                "protocolVersion": payload.get("params", {}).get("protocolVersion"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake", "version": "1"},
            },
            "tools/list": {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]},
            "tools/call": {"content": [{"type": "text", "text": "echoed"}]},
        }
        return httpx2.Response(
            200, json={"jsonrpc": "2.0", "id": payload["id"], "result": results[payload["method"]]}
        )

    return respond


def test_create_from_server_signs_in_through_the_provider_and_never_again_on_a_call(monkeypatch):
    from nooa.mcp import MCPManager, close_tool
    from nooa.mcp import client as client_module
    from nooa.mcp.tool import MCPCallNotSent, MCPCallOutcomeUnknown

    world = World()
    original = httpx2.AsyncClient

    def mocked(*args, **kwargs):
        kwargs.pop("transport", None)
        return original(*args, **kwargs, transport=httpx2.MockTransport(_mcp_world(world)))

    monkeypatch.setattr(client_module.httpx2, "AsyncClient", mocked)
    prompts: list[str] = []

    async def code_prompt(url: str) -> str:
        prompts.append(url)
        state = parse_qs(urlsplit(url).query)["state"][0]
        return f"{DEFAULT_REDIRECT_URI}?" + urlencode({"code": "the-code", "state": state})

    tool = MCPManager.create_from_server(
        "svc",
        url=SERVER,
        transport="streamable-http",
        oauth_manual=True,
        oauth_code_prompt=code_prompt,
        discovery_timeout=timedelta(seconds=30),
    )
    try:
        assert tool._tool_method_names == frozenset({"echo"})  # type: ignore[attr-defined]
        assert len(prompts) == 1
        assert asyncio.run(tool._call_tool("echo", {})) == "echoed"

        world.good = "revoked-meanwhile"  # the token stops working; its refresh would not help
        world.refresh_status = 400
        # Refused under the open session: reported like any 401 there, never retried.
        with pytest.raises((MCPCallNotSent, MCPCallOutcomeUnknown), match="needs a new OAuth"):
            asyncio.run(tool._call_tool("echo", {}))
        assert len(prompts) == 1  # a call never starts a sign-in
        assert not any(url.endswith("/register") for url, _ in world.posts[1:])
    finally:
        asyncio.run(close_tool(tool))


# --- #797 review follow-ups ----------------------------------------------------------------------


async def test_a_zero_second_expiry_is_saved_as_expired(tmp_path):
    storage = _storage(tmp_path)
    await storage.set_tokens(
        OAuthToken(access_token="a", refresh_token="r", token_type="Bearer", expires_in=0)
    )

    expiry = storage.get_token_expiry()
    assert expiry is not None and expiry <= time.time()
    assert (await storage.get_tokens()).access_token == ""  # refreshed, never sent


async def test_an_unbound_legacy_refresh_token_is_never_refreshed(tmp_path):
    """No recorded issuer: nothing proves which AS issued it, so it signs in again."""
    storage = _storage(tmp_path)
    await _seed_tokens(storage, AS, expired=True)
    # An older cache: neither the token nor its registration records an issuer.
    await storage.update(
        issuer=None, client_info={**storage._entry()["client_info"], "issuer": None}
    )
    world, signin = World(), AutoSignIn()

    with pytest.raises(SignInRequired):
        await _get(oauth_provider(signin, storage, interactive=False), world)

    assert world.posts == []
    assert not any(_carries(request, "old-refresh", "earlier-secret") for request in world.seen)


async def test_tokens_are_not_saved_with_a_registration_a_concurrent_sign_in_replaced(tmp_path):
    storage = _storage(tmp_path)

    class RacedSignIn(AutoSignIn):
        async def redirect(self, url: str) -> None:
            # Another provider registers again for this server while the person signs in here.
            await storage.set_client_info(
                OAuthClientInformationFull(
                    client_id="client-b",
                    redirect_uris=[DEFAULT_REDIRECT_URI],
                    token_endpoint_auth_method="none",
                    issuer=AS,
                )
            )
            await super().redirect(url)

    with pytest.raises(OAuthFlowError, match="replaced the client registration"):
        await _get(oauth_provider(RacedSignIn(), storage), World())

    entry = storage._entry()
    assert entry["client_info"]["client_id"] == "client-b"
    assert not entry.get("tokens")  # never client A's tokens with client B's registration


async def test_the_browser_hook_counts_against_the_sign_in_timeout(tmp_path):
    from nooa.mcp.auth import SignInTimeoutError

    async def slow_browser(url: str) -> bool:
        await asyncio.sleep(30)
        return True

    signin = BrowserSignIn(browser_open=slow_browser, open_browser=False, timeout=0.3)
    provider = oauth_provider(signin, _storage(tmp_path))
    provider.before_sign_in = lambda: signin.prepare(provider)

    with pytest.raises(SignInTimeoutError):
        await asyncio.wait_for(_get(provider, World()), 5)
    assert signin.listener is not None and signin.listener.closed


async def test_without_prm_a_pinned_as_refuses_the_servers_own_origin(tmp_path):
    origin = "https://mcp.example"
    world, signin = World(issuer=origin, prm={}), AutoSignIn()

    with pytest.raises(OAuthFlowError, match="not the configured"):
        await _get(oauth_provider(signin, _storage(tmp_path), authorization_server=AS), world)

    assert world.posts == [] and signin.links == []


async def test_without_prm_a_pinned_as_refuses_a_refresh_at_the_servers_own_origin(tmp_path):
    origin = "https://mcp.example"
    storage = _storage(tmp_path)
    await _seed_tokens(storage, origin, expired=True)
    world, signin = World(issuer=origin, prm={}), AutoSignIn()

    with pytest.raises(OAuthFlowError, match="not the configured"):
        await _get(oauth_provider(signin, storage, authorization_server=AS), world)

    assert world.posts == [] and signin.links == []


async def test_a_token_endpoint_outage_is_reported_and_the_next_connection_refreshes(tmp_path):
    storage = _storage(tmp_path)
    await _seed_tokens(storage, AS, expired=False)  # valid, but the server refuses it
    world = World(refresh_status=503)
    provider = oauth_provider(AutoSignIn(), storage, interactive=False)

    with pytest.raises(OAuthFlowError, match="HTTP 503") as raised:
        await _get(provider, world)
    assert not isinstance(raised.value, SignInRequired)

    world.refresh_status = 200  # the token endpoint is back
    assert (await _get(provider, world)).status_code == 200
    assert storage._entry()["tokens"]["access_token"] == world.good


async def test_a_cached_token_is_never_sent_to_a_plain_http_mcp_server(tmp_path):
    server = "http://mcp.example/mcp"
    storage = _storage(tmp_path, server)
    await _seed_tokens(storage, "http://mcp.example", expired=False)
    world = World(server=server)

    with pytest.raises(OAuthFlowError, match="not HTTPS"):
        await _get(oauth_provider(AutoSignIn(), storage), world, server)

    assert not any(request.headers.get("authorization") for request in world.seen)


def test_an_unsupported_transport_with_signin_is_refused(tmp_path):
    from nooa.mcp.client import create_mcp_client

    signin = PastedSignIn()
    provider = oauth_provider(signin, _storage(tmp_path))
    with pytest.raises(ValueError, match="Unsupported transport"):
        create_mcp_client("websocket", url=SERVER, auth=provider, signin=signin)  # type: ignore[arg-type]


def test_as_metadata_without_an_issuer_is_refused():
    metadata = _as_metadata(AS)
    del metadata["issuer"]
    with pytest.raises(RuntimeError, match="issuer"):
        oauth._check_authorization_server(AS, metadata)


def test_create_from_server_keeps_an_explicit_authorization_header(monkeypatch):
    from nooa.mcp import MCPManager, close_tool
    from nooa.mcp import client as client_module

    asyncio.run(_seed_tokens(FileTokenStorage(SERVER), AS, expired=False))
    world = World()
    world.good = "callers-own"
    original = httpx2.AsyncClient

    def mocked(*args, **kwargs):
        kwargs.pop("transport", None)
        return original(*args, **kwargs, transport=httpx2.MockTransport(_mcp_world(world)))

    monkeypatch.setattr(client_module.httpx2, "AsyncClient", mocked)

    tool = MCPManager.create_from_server(
        "svc",
        url=SERVER,
        transport="streamable-http",
        headers={"authorization": "Bearer callers-own"},
        discovery_timeout=timedelta(seconds=30),
    )
    try:
        assert tool._tool_method_names == frozenset({"echo"})  # type: ignore[attr-defined]
        assert world.posts == []
        assert not any(
            request.headers.get("authorization") == "Bearer old-access" for request in world.seen
        )
    finally:
        asyncio.run(close_tool(tool))
