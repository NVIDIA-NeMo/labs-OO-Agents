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
    machine_token_key,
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


# --- #797 second review round ---------------------------------------------------------------------


async def _blank_bindings(
    storage: FileTokenStorage, *, token: str | None, registration: str | None
):
    """Overwrite the token's and the registration's issuer binding as an older writer left them."""
    entry = storage._entry()
    fields: dict = {}
    if token is not None:
        fields["issuer"] = token
    if registration is not None:
        fields["client_info"] = {**entry["client_info"], "issuer": registration}
    await storage.update(**fields)


@pytest.mark.parametrize("blank", ["", "   "])
async def test_a_blank_issuer_on_token_and_registration_is_no_binding(tmp_path, blank):
    """A: ``issuer: ""`` (or whitespace) proves nothing: the refresh token is never sent."""
    storage = _storage(tmp_path)
    await _seed_tokens(storage, AS, expired=True)
    await _blank_bindings(storage, token=blank, registration=blank)
    world, signin = World(), AutoSignIn()

    with pytest.raises(SignInRequired):
        await _get(oauth_provider(signin, storage, interactive=False), world)

    assert world.posts == [] and signin.links == []
    assert not any(_carries(request, "old-refresh", "earlier-secret") for request in world.seen)
    assert storage.get_issuer() is None and storage.get_client_issuer() is None


@pytest.mark.parametrize("blank", ["", "   "])
async def test_a_blank_registration_issuer_does_not_block_a_bound_tokens_refresh(tmp_path, blank):
    """A: a blank registration issuer is unbound (as the SDK's ``None``), not "another issuer"."""
    storage = _storage(tmp_path)
    await _seed_tokens(storage, AS, expired=True)
    await _blank_bindings(storage, token=None, registration=blank)
    world = World()

    assert (
        await _get(oauth_provider(AutoSignIn(), storage, interactive=False), world)
    ).status_code == 200

    assert [(url, form["grant_type"]) for url, form in world.posts] == [
        (f"{AS}/token", ["refresh_token"])
    ]


class ExactAsWorld(World):
    """``World`` whose AS metadata answers at exactly one URL; every other probe is a 404."""

    def __init__(self, asm_url: str | None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.asm_url = asm_url
        self.asm_probes: list[str] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        url = str(request.url)
        if request.method == "GET" and (
            "/.well-known/oauth-authorization-server" in url
            or "/.well-known/openid-configuration" in url
        ):
            self.seen.append(request)
            self.asm_probes.append(url)
            return (
                httpx2.Response(200, json=self.asm) if url == self.asm_url else httpx2.Response(404)
            )
        return super().__call__(request)


PARAMETER_AS = "https://as.example/tenant;region=us"


@pytest.mark.parametrize(
    ("issuer", "asm_url"),
    [
        # RFC 8414 §3.1, the issuer's ``;`` path parameter kept.
        (
            PARAMETER_AS,
            "https://as.example/.well-known/oauth-authorization-server/tenant;region=us",
        ),
        # The legacy appended OAuth form.
        (AS, f"{AS}/.well-known/oauth-authorization-server"),
    ],
)
async def test_as_metadata_is_found_at_the_full_path_and_appended_urls_for_sign_in_and_refresh(
    tmp_path, issuer, asm_url
):
    """B (#797 [7]): sign-in and refresh probe the same candidates."""
    storage = _storage(tmp_path)
    world, signin = ExactAsWorld(asm_url, issuer=issuer), AutoSignIn()

    assert (await _get(oauth_provider(signin, storage), world)).status_code == 200
    assert [url for url, _ in world.posts] == [f"{issuer}/register", f"{issuer}/token"]
    assert storage.get_issuer() == issuer

    await storage.update(expires_at=time.time() - 60)  # a restart after the token expired
    world.posts.clear()
    provider = oauth_provider(AutoSignIn(), storage, interactive=False)
    assert (await _get(provider, world)).status_code == 200
    assert [(url, form["grant_type"]) for url, form in world.posts] == [
        (f"{issuer}/token", ["refresh_token"])
    ]


@pytest.mark.parametrize("flow", ["sign-in", "refresh"])
async def test_as_metadata_candidates_are_probed_in_order(tmp_path, flow):
    """B: inserted RFC 8414, inserted OIDC, then appended OAuth before appended OIDC."""
    storage = _storage(tmp_path)
    if flow == "refresh":
        await _seed_tokens(storage, PARAMETER_AS, expired=True)
    world = ExactAsWorld(None, issuer=PARAMETER_AS)

    with pytest.raises(Exception):  # noqa: B017 - no metadata anywhere: either flow stops
        await _get(oauth_provider(AutoSignIn(), storage, interactive=flow == "sign-in"), world)

    assert world.asm_probes == [
        "https://as.example/.well-known/oauth-authorization-server/tenant;region=us",
        "https://as.example/.well-known/openid-configuration/tenant;region=us",
        f"{PARAMETER_AS}/.well-known/oauth-authorization-server",
        f"{PARAMETER_AS}/.well-known/openid-configuration",
    ]
    assert not any(_carries(request, "old-refresh", "earlier-secret") for request in world.seen)


LEGACY = "https://mcp.example"  # a legacy server: no PRM, its AS on its own origin


@pytest.mark.parametrize("pinned", [None, LEGACY])
@pytest.mark.parametrize("expired", [True, False])
async def test_without_prm_a_token_bound_to_the_validated_same_origin_as_is_refreshed(
    tmp_path, pinned, expired
):
    """C (#797 [8]): unattended renewal at a legacy server, only at its validated own AS."""
    storage = _storage(tmp_path)
    await _seed_tokens(storage, LEGACY, expired=expired)
    world, signin = World(issuer=LEGACY, prm={}), AutoSignIn()
    provider = oauth_provider(signin, storage, authorization_server=pinned, interactive=False)

    assert (await _get(provider, world)).status_code == 200

    assert [(url, form["grant_type"]) for url, form in world.posts] == [
        (f"{LEGACY}/token", ["refresh_token"])
    ]
    assert signin.links == []


async def test_without_prm_a_token_with_an_unknown_issuer_is_not_refreshed(tmp_path):
    """C: the registration's binding alone does not say who issued the refresh token."""
    storage = _storage(tmp_path)
    await _seed_tokens(storage, LEGACY, expired=True)
    await storage.update(issuer=None)
    world = World(issuer=LEGACY, prm={})

    with pytest.raises(SignInRequired):
        await _get(oauth_provider(AutoSignIn(), storage, interactive=False), world)

    assert world.posts == []


def _machine_storage(tmp_path, **kwargs) -> FileTokenStorage:
    return _storage(
        tmp_path,
        client_id="machine",
        client_secret="machine-secret",
        grant="client_credentials",
        **kwargs,
    )


async def test_a_machine_client_renews_its_token_unattended(tmp_path):
    """D (#797 [10]): ``client_credentials``, configured explicitly, needs nobody."""
    storage = _machine_storage(tmp_path, authorization_server=AS)
    world, signin = World(), AutoSignIn()

    provider = oauth_provider(signin, storage, authorization_server=AS, interactive=False)
    assert (await _get(provider, world)).status_code == 200

    assert [url for url, _ in world.posts] == [f"{AS}/token"]
    form = world.posts[0][1]
    assert form["grant_type"] == ["client_credentials"]
    assert form["client_id"] == ["machine"] and form["client_secret"] == ["machine-secret"]
    assert signin.links == [] and storage._entry()["grant"] == "client_credentials"

    # Expired, without a refresh token: a new process gets a new machine token by itself.
    tokens = {**storage._entry()["tokens"], "refresh_token": None}
    await storage.update(tokens=tokens, expires_at=time.time() - 60)
    world.posts.clear()
    provider = oauth_provider(AutoSignIn(), storage, authorization_server=AS, interactive=False)
    assert (await _get(provider, world)).status_code == 200
    assert [(url, form["grant_type"]) for url, form in world.posts] == [
        (f"{AS}/token", ["client_credentials"])
    ]


async def test_a_machine_secret_never_goes_to_an_as_that_is_not_its_own(tmp_path):
    """D, protection 7: unpinned, the secret belongs to the MCP server's origin only."""
    world, signin = World(), AutoSignIn()  # PRM names the cross-origin AS

    with pytest.raises(OAuthFlowError, match="another issuer"):
        await _get(oauth_provider(signin, _machine_storage(tmp_path), interactive=False), world)

    assert world.posts == [] and signin.links == []
    assert not any(_carries(request, "machine-secret") for request in world.seen)


async def test_a_grant_never_takes_over_another_grants_cached_sign_in(tmp_path):
    """D: a machine identity never replaces a person's sign-in, nor the other way round."""
    person = _storage(tmp_path)
    await _seed_tokens(person, AS, expired=True)
    before = person._entry()
    world = World()

    # The machine token has its own entry (``machine_token_key``): the sign-in is untouched.
    machine = _machine_storage(tmp_path, authorization_server=AS)
    assert (
        await _get(oauth_provider(AutoSignIn(), machine, authorization_server=AS), world)
    ).status_code == 200
    assert person._entry() == before
    assert machine._entry()["tokens"] != before["tokens"]

    # An entry under the URL that holds another grant's credentials (written before the
    # separate key) is still refused, never used as a sign-in.
    world.posts.clear()
    await person.update(grant="client_credentials")
    with pytest.raises(OAuthFlowError, match="grant"):
        await _get(oauth_provider(AutoSignIn(), _storage(tmp_path), interactive=False), world)
    assert world.posts == []


def test_the_machine_grant_needs_a_configured_client_id_and_secret(tmp_path):
    from nooa.mcp import MCPManager

    with pytest.raises(ValueError, match="client ID and secret"):
        _storage(tmp_path, client_id="machine", grant="client_credentials")
    with pytest.raises(ValueError, match="oauth_client_secret"):
        MCPManager.create_from_server(
            "svc",
            servers={
                "svc": {
                    "url": SERVER,
                    "transport": "streamable-http",
                    "oauth_grant": "client_credentials",
                    "oauth_client_id": "machine",
                }
            },
        )


def test_create_from_server_reads_oauth_grant_and_renews_without_a_person(monkeypatch):
    from nooa.mcp import MCPManager, close_tool
    from nooa.mcp import client as client_module

    world = World()
    original = httpx2.AsyncClient

    def mocked(*args, **kwargs):
        kwargs.pop("transport", None)
        return original(*args, **kwargs, transport=httpx2.MockTransport(_mcp_world(world)))

    monkeypatch.setattr(client_module.httpx2, "AsyncClient", mocked)

    async def no_person(url: str) -> str:
        raise AssertionError("a machine client never asks a person")

    tool = MCPManager.create_from_server(
        "svc",
        oauth_code_prompt=no_person,
        oauth_manual=True,
        servers={
            "svc": {
                "url": SERVER,
                "transport": "streamable-http",
                "oauth_grant": "client_credentials",
                "oauth_client_id": "machine",
                "oauth_client_secret": "machine-secret",
                "oauth_authorization_server": AS,
            }
        },
        discovery_timeout=timedelta(seconds=30),
    )
    try:
        assert tool._tool_method_names == frozenset({"echo"})  # type: ignore[attr-defined]
        assert [(url, form.get("grant_type")) for url, form in world.posts] == [
            (f"{AS}/token", ["client_credentials"])
        ]
    finally:
        asyncio.run(close_tool(tool))


async def _seed_configured(storage: FileTokenStorage) -> None:
    """Tokens of a client configured in advance (no stored registration), bound to ``AS``."""
    with storage.bind_token_writes(AS):
        await storage.set_tokens(
            OAuthToken(
                access_token="old-access",
                refresh_token="old-refresh",
                token_type="Bearer",
                expires_in=3600,
            )
        )
    await storage.update(expires_at=time.time() - 60)


def _configured_storage(tmp_path) -> FileTokenStorage:
    return _storage(
        tmp_path, client_id="configured", client_secret="configured-secret", authorization_server=AS
    )


class RenewalRace(World):
    """``World`` that runs ``during_refresh`` while the token endpoint answers a refresh."""

    def __init__(self, during_refresh, **kwargs) -> None:
        super().__init__(**kwargs)
        self.during_refresh = during_refresh

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST" and b"grant_type=refresh_token" in request.content:
            self.during_refresh()
        return super().__call__(request)


async def test_a_late_renewal_does_not_republish_forgotten_credentials(tmp_path):
    """E: Forget (another owner) while a renewal is on the wire: the renewal is not saved."""
    storage = _configured_storage(tmp_path)
    await _seed_configured(storage)
    world = RenewalRace(storage.forget_auth)

    with pytest.raises(OAuthFlowError, match="forgotten or replaced"):
        await _get(oauth_provider(AutoSignIn(), storage, authorization_server=AS), world)

    assert [form["grant_type"] for _, form in world.posts] == [["refresh_token"]]
    assert storage._entry() == {}  # still forgotten


async def test_a_late_renewal_does_not_merge_into_a_successors_sign_in(tmp_path):
    """E: forgotten and signed in again meanwhile: the successor's tokens stay."""
    storage = _configured_storage(tmp_path)
    await _seed_configured(storage)

    def forget_and_sign_in_again() -> None:
        storage.forget_auth()
        # The successor's sign-in, published with its own generation.
        storage._update(
            tokens={"access_token": "successor", "token_type": "Bearer"},
            issuer=AS,
            grant="authorization_code",
            generation="successor-generation",
        )

    world = RenewalRace(forget_and_sign_in_again)
    with pytest.raises(OAuthFlowError, match="forgotten or replaced"):
        await _get(oauth_provider(AutoSignIn(), storage, authorization_server=AS), world)

    assert storage._entry()["tokens"]["access_token"] == "successor"


async def test_the_generation_changes_on_forget_and_on_a_new_registration(tmp_path):
    storage = _storage(tmp_path)
    assert storage.get_generation() is None
    client = OAuthClientInformationFull(
        client_id="a", redirect_uris=[DEFAULT_REDIRECT_URI], token_endpoint_auth_method="none"
    )
    await storage.set_client_info(client)
    first = storage.get_generation()
    await storage.set_client_info(client)  # the same registration, saved again
    assert first and storage.get_generation() == first
    await storage.set_client_info(client.model_copy(update={"client_id": "b"}))
    assert storage.get_generation() not in (None, first)
    storage.forget_auth()
    assert storage.get_generation() is None


# --- #797 review round 4 (CodeRabbit on 79de4f0d7) -----------------------------------------------


class BearerWorld(World):
    """``World`` that records the bearer each MCP server request carried when it was sent
    (the SDK adds the header to the same request object when it retries)."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.bearers: list[str | None] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if str(request.url).split("?")[0] == self.server.split("?")[0]:
            self.bearers.append(request.headers.get("authorization"))
        return super().__call__(request)


def test_the_token_cache_lock_reports_the_platform_before_importing_fcntl(tmp_path, monkeypatch):
    """Native Windows gets the feature's unsupported-platform error, not ``ModuleNotFoundError``."""
    import sys

    from nooa import _platform
    from nooa.mcp import auth as auth_module

    def windows(feature: str) -> None:
        raise _platform.PosixOnlyFeatureError(feature)

    monkeypatch.setattr(auth_module, "require_posix", windows)
    monkeypatch.setitem(sys.modules, "fcntl", None)  # ``import fcntl`` fails, as on Windows
    storage = _storage(tmp_path)

    with pytest.raises(_platform.PosixOnlyFeatureError, match="token cache"):
        storage.forget_auth()
    with pytest.raises(_platform.PosixOnlyFeatureError, match="token cache"):
        asyncio.run(storage.update(issuer=AS))


async def test_a_manual_sign_in_keeps_a_configured_redirect_uri_without_a_port(tmp_path):
    """Only port 0 is a placeholder: a pre-registered port-less redirect URI is sent unchanged."""
    fixed = "http://localhost/oauth-return"

    async def code_prompt(url: str) -> str:
        return "the-code"

    signin = BrowserSignIn(manual=True, code_prompt=code_prompt, redirect_uri=fixed)
    provider = oauth_provider(signin, _storage(tmp_path, client_id="pre", redirect_uri=fixed))
    provider.before_sign_in = lambda: signin.prepare(provider)
    world = World()

    assert (await _get(provider, world)).status_code == 200

    assert parse_qs(urlsplit(signin.url or "").query).get("redirect_uri") in (None, [fixed])
    token = dict(world.posts)[f"{AS}/token"]
    assert token["redirect_uri"] == [fixed]
    assert BrowserSignIn(redirect_uri="http://127.0.0.1:0/callback")._paste_redirect() == (
        DEFAULT_REDIRECT_URI
    )


async def test_a_machine_token_is_never_under_the_key_a_sign_in_reader_uses(tmp_path):
    """#797 review: an older Atom reads ``data[url]`` as a person's sign-in; a machine
    token must not be there. A forget of the URL still drops both entries."""
    machine = _machine_storage(tmp_path, authorization_server=AS)
    provider = oauth_provider(AutoSignIn(), machine, authorization_server=AS, interactive=False)
    assert (await _get(provider, World())).status_code == 200

    data = json.loads((tmp_path / "tokens.json").read_text())
    assert SERVER not in data  # what an older reader (or a sign-in) looks up
    assert data[machine_token_key(SERVER)]["grant"] == "client_credentials"
    person = _storage(tmp_path)
    assert await person.get_tokens() is None and person.get_generation() is None
    assert (await machine.get_tokens()).access_token

    await person.set_tokens(OAuthToken(access_token="person", token_type="Bearer"))
    assert (await machine.get_tokens()).access_token != "person"  # the two never mix
    person.forget_auth()
    assert json.loads((tmp_path / "tokens.json").read_text()) == {}


async def test_a_machine_token_is_not_reused_by_another_configured_client(tmp_path):
    """A cached ``client_credentials`` token belongs to the client ID that obtained it."""
    world = BearerWorld()
    first = _machine_storage(tmp_path, authorization_server=AS)
    provider = oauth_provider(AutoSignIn(), first, authorization_server=AS, interactive=False)
    assert (await _get(provider, world)).status_code == 200
    assert first._entry()["client_id"] == "machine"

    world.bearers.clear()
    world.posts.clear()
    world.good = "second-access"
    second = _storage(
        tmp_path,
        client_id="other-machine",
        client_secret="other-secret",
        grant="client_credentials",
        authorization_server=AS,
    )
    provider = oauth_provider(AutoSignIn(), second, authorization_server=AS, interactive=False)
    assert (await _get(provider, world)).status_code == 200

    assert world.bearers == [None, "Bearer second-access"]  # never the first client's token
    assert [(url, form["client_id"]) for url, form in world.posts] == [
        (f"{AS}/token", ["other-machine"])
    ]
    assert second._entry()["client_id"] == "other-machine"


async def test_a_token_that_could_not_be_saved_is_not_kept_in_memory(tmp_path):
    """The SDK installs the exchanged token before saving it: a failed save drops it."""
    storage = _storage(tmp_path, client_id="pre")
    provider = oauth_provider(AutoSignIn(), storage)
    original = storage.set_tokens

    async def full_disk(tokens):
        raise OSError("No space left on device")

    storage.set_tokens = full_disk  # type: ignore[method-assign]
    world = BearerWorld()
    with pytest.raises(OSError, match="No space"):
        await _get(provider, world)
    assert provider.context.current_tokens is None and not provider._initialized

    storage.set_tokens = original  # type: ignore[method-assign]
    world.bearers.clear()
    assert (await _get(provider, world)).status_code == 200
    assert world.bearers == [None, f"Bearer {world.good}"]  # the unsaved token was not sent


async def test_a_configured_secret_never_falls_back_to_the_resource_origin(tmp_path):
    """The pinned AS publishes no metadata: stop before the browser or a token request."""
    storage = _configured_storage(tmp_path)  # empty cache, secret bound to the pinned AS
    world, signin = World(asm={}), AutoSignIn()

    with pytest.raises(OAuthFlowError, match="without AS metadata"):
        await _get(oauth_provider(signin, storage, authorization_server=AS), world)

    assert world.posts == [] and signin.links == []
    assert not any(_carries(request, "configured-secret") for request in world.seen)


@pytest.mark.parametrize("interactive", [True, False])
async def test_a_proactive_refresh_outage_is_reported_without_a_sign_in(tmp_path, interactive):
    """An expired token, a token endpoint answering 503: report it, keep the cache, no sign-in."""
    storage = _storage(tmp_path)
    await _seed_tokens(storage, AS, expired=True)
    world, signin = World(refresh_status=503), AutoSignIn()
    provider = oauth_provider(signin, storage, interactive=interactive)

    with pytest.raises(OAuthFlowError, match="HTTP 503") as raised:
        await _get(provider, world)
    assert not isinstance(raised.value, SignInRequired)
    assert signin.links == [] and storage._entry()["tokens"]["refresh_token"] == "old-refresh"

    world.refresh_status = 200  # the token endpoint is back
    assert (await _get(provider, world)).status_code == 200
    assert signin.links == []


async def test_the_loopback_listener_closes_when_the_sign_in_ends_before_its_callback(tmp_path):
    """Discovery fails after ``prepare`` bound the listener: ``after_sign_in`` closes it."""

    async def browser_open(url: str) -> bool:  # pragma: no cover - never reached
        raise AssertionError("no link before discovery succeeded")

    signin = BrowserSignIn(browser_open=browser_open, open_browser=False)
    provider = oauth_provider(signin, _storage(tmp_path))
    provider.before_sign_in = lambda: signin.prepare(provider)
    provider.after_sign_in = signin.close_listener
    world = World()
    world.extra["https://mcp.example/.well-known/oauth-protected-resource/mcp"] = httpx2.Response(
        500
    )

    with pytest.raises(OAuthFlowError, match="HTTP 500"):
        await _get(provider, world)

    assert signin.listener is not None and signin.listener.closed


def test_create_from_server_releases_the_sign_in_listener(monkeypatch):
    from unittest.mock import patch

    from nooa.mcp import MCPManager

    with (
        patch("nooa.mcp.tool.create_mcp_client", side_effect=RuntimeError("stop")) as create,
        pytest.raises(RuntimeError, match="stop"),
    ):
        MCPManager.create_from_server("svc", url=SERVER, transport="streamable-http")

    kwargs = create.call_args.kwargs
    assert kwargs["auth"].after_sign_in == kwargs["signin"].close_listener


@pytest.mark.parametrize("prm_scopes", [None, ["discovered"]])
async def test_an_explicit_scope_is_requested_on_the_first_sign_in(tmp_path, prm_scopes):
    """``oauth_scope`` survives the SDK's scope selection (which would drop or replace it)."""
    prm = {"resource": SERVER, "authorization_servers": [AS]}
    if prm_scopes is not None:
        prm["scopes_supported"] = prm_scopes
    world, signin = World(prm=prm), AutoSignIn()
    provider = oauth_provider(signin, _storage(tmp_path), scope="read write")

    assert (await _get(provider, world)).status_code == 200

    assert parse_qs(urlsplit(signin.links[0]).query)["scope"] == ["read write"]
    assert provider.context.client_metadata.scope == "read write"
