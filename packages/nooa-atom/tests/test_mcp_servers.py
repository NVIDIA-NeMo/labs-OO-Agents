# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCPServers: saved definitions, approval, connecting, and signing in."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fake_oauth_mcp import FakeOAuthServer
from mcp.shared.auth import OAuthToken
from nooa_atom.skills.mcp_auth import FileTokenStorage
from nooa_atom.skills.mcp_servers import MCPServers, MCPSignInRequired
from nooa_atom.workspace.controls import MCPControl
from nooa_atom.workspace.mcp_approval import MCPApprovalRequired
from nooa_atom.workspace.options import AtomOptions

from nooa.mcp import MCPManager

PROBE = Path(__file__).parent / "acp_adapter" / "fixtures" / "mcp_probe.py"
_PROXY_VARIABLES = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


class _Agent:
    """Only what MCPServers touches: attributes for connected servers."""


@pytest.fixture
def servers(tmp_path, monkeypatch):
    project = tmp_path / ".nooa"
    project.mkdir()
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.delenv("NEMO_OO_SETTINGS", raising=False)
    monkeypatch.delenv("NEMO_OO_PROJECT_DIR", raising=False)
    made = MCPServers(
        mcp_file=tmp_path / ".mcp.json",
        approval_path=tmp_path / "approvals.json",
        watch_settings=True,
        project_dir=project,
        token_path=tmp_path / "tokens.json",
    )
    notes: list[str] = []
    made.bind(_Agent(), notes.append)
    made.notes = notes
    return made


def save(servers, command):
    definitions = {"probe": {"command": command}} if command is not None else {}
    (servers.project_dir / "settings.yaml").write_text(
        json.dumps({"atom": {"mcp_servers": definitions}})
    )


def approve(servers, name):
    servers.approve(name, servers.approval_request(name).confirmation)


def _control(servers, tmp_path):
    agent = SimpleNamespace(skills=SimpleNamespace(mcp=servers))
    return MCPControl(agent, AtomOptions(), workspace=tmp_path)


async def test_controls_see_saved_servers_and_keep_registered_ones(servers, tmp_path):
    servers.register("transient", command="transient-command")
    control = _control(servers, tmp_path)
    save(servers, "new-command")
    status = await control.run(["status"])
    assert status.success and "probe" in str(status) and "transient" in str(status)
    review = await control.run(["approve", "probe"])
    assert review.success
    assert servers.approval_request("probe").confirmation in str(review)


def _fake_stdio(monkeypatch):
    calls = []

    async def create(name, *, command, **kwargs):
        calls.append(command)
        return SimpleNamespace()

    monkeypatch.setattr(MCPManager, "create_stdio_server", create)
    return calls


async def test_approve_asks_yes_no_and_yes_approves_and_connects(servers, tmp_path, monkeypatch):
    calls = _fake_stdio(monkeypatch)
    save(servers, "probe-command")
    control = _control(servers, tmp_path)
    review = await control.run(["approve", "probe"])
    request = servers.approval_request("probe")
    confirm = review.confirm
    assert review.success and confirm is not None
    # A host that cannot ask shows today's two-step text, code line included.
    assert str(review) == request.review_text()
    assert request.approval_command in str(review)
    assert request.approval_command not in confirm.review
    assert f"sha256:{request.fingerprint}" in confirm.review
    assert confirm.title == "Approve MCP server 'probe'?"
    assert not servers.is_approved("probe")
    answered = await confirm.answer(True)
    assert answered.success
    assert str(answered) == "Approved and connected to probe."
    assert servers.is_approved("probe")
    assert calls == ["probe-command"]


async def test_approve_no_changes_nothing(servers, tmp_path, monkeypatch):
    calls = _fake_stdio(monkeypatch)
    save(servers, "probe-command")
    review = await _control(servers, tmp_path).run(["approve", "probe"])
    answered = await review.confirm.answer(False)
    assert answered.success and str(answered) == "Not approved."
    assert not servers.is_approved("probe")
    assert calls == []


async def test_yes_refuses_a_config_that_changed_after_the_review(servers, tmp_path, monkeypatch):
    calls = _fake_stdio(monkeypatch)
    save(servers, "old-command")
    review = await _control(servers, tmp_path).run(["approve", "probe"])
    save(servers, "new-command")
    answered = await review.confirm.answer(True)
    assert not answered.success
    assert "Approval code does not match the current MCP configuration" in str(answered)
    assert not servers.is_approved("probe")
    assert calls == []


async def test_yes_reports_a_needed_sign_in_like_the_code_form(servers, tmp_path, monkeypatch):
    save(servers, "probe-command")

    async def connect(patterns, **kwargs):
        raise MCPSignInRequired("probe", "https://example.invalid/sign-in")

    review = await _control(servers, tmp_path).run(["approve", "probe"])
    monkeypatch.setattr(servers, "connect", connect)
    answered = await review.confirm.answer(True)
    assert answered.success and servers.is_approved("probe")
    assert str(answered).startswith("Approved probe.\n")
    assert "https://example.invalid/sign-in" in str(answered)


async def test_the_code_form_still_approves_in_one_command(servers, tmp_path, monkeypatch):
    calls = _fake_stdio(monkeypatch)
    save(servers, "probe-command")
    servers.refresh_settings()
    code = servers.approval_request("probe").confirmation
    control = _control(servers, tmp_path)
    wrong = await control.run(["approve", "probe", "0" * len(code)])
    assert not wrong.success and "does not match" in str(wrong)
    answered = await control.run(["approve", "probe", code])
    assert answered.success and answered.confirm is None
    assert str(answered) == "Approved and connected to probe."
    assert calls == ["probe-command"]


async def test_the_status_control_shows_server_endpoints(servers, tmp_path):
    servers.register("remote", url="https://mcp.example.com/mcp")
    status = await _control(servers, tmp_path).run(["status"])
    assert status.success
    assert "https://mcp.example.com/mcp" in str(status)
    assert "approval required" in str(status)


async def test_a_changed_definition_needs_approval_again_before_connecting(servers, monkeypatch):
    save(servers, "old-command")
    servers.refresh_settings()
    old = servers.approval_request("probe")
    approve(servers, "probe")
    calls = []

    async def create(name, *, command, **kwargs):
        calls.append(command)
        return SimpleNamespace()

    monkeypatch.setattr(MCPManager, "create_stdio_server", create)
    assert await servers.connect(["probe"]) == ["probe"]
    save(servers, "new-command")
    with pytest.raises(MCPApprovalRequired):
        await servers.connect(["probe"])
    assert calls == ["old-command"]
    assert servers.connected() == []
    assert servers.approval_request("probe").fingerprint != old.fingerprint


@pytest.mark.parametrize("change", ["replace", "remove", "revoke"])
async def test_a_connection_is_not_kept_when_config_or_approval_changes_meanwhile(
    servers, monkeypatch, change
):
    save(servers, "old-command")
    servers.refresh_settings()
    approve(servers, "probe")
    entered, release = asyncio.Event(), asyncio.Event()

    async def create(name, **kwargs):
        entered.set()
        await release.wait()
        return SimpleNamespace()

    monkeypatch.setattr(MCPManager, "create_stdio_server", create)
    task = asyncio.create_task(servers.connect(["probe"]))
    await asyncio.wait_for(entered.wait(), 2)
    if change == "revoke":
        servers.revoke("probe")
    else:
        save(servers, "new-command" if change == "replace" else None)
    release.set()
    with pytest.raises(RuntimeError, match="changed while connecting"):
        await asyncio.wait_for(task, 2)
    assert servers.connected() == []
    assert servers.activated() == []


async def test_a_stdio_server_connects_and_its_tools_are_methods_on_the_agent(servers, tmp_path):
    journal = tmp_path / "journal.jsonl"
    servers.register("probe", command=sys.executable, args=[str(PROBE), "--journal", str(journal)])
    approve(servers, "probe")
    assert await servers.connect(["probe"]) == ["probe"]
    assert servers.state("probe") == "active"
    assert servers.tool_names("probe") == ["probe"]
    reply = await servers.agent.probe.probe(nonce="n-1")
    assert json.loads(reply)["nonce"] == "n-1"
    await servers.deactivate(["probe"])
    assert servers.state("probe") == "connected"
    assert await servers.disconnect(["probe"]) == ["probe"]
    assert servers.state("probe") == "available"
    assert not hasattr(servers.agent, "probe")


def test_discovered_reads_the_config_file_again_only_after_it_changes(servers, monkeypatch):
    servers.mcp_file.write_text(json.dumps({"mcpServers": {"tool": {"command": "run-tool"}}}))
    reads = []
    original = MCPManager.list_servers
    monkeypatch.setattr(
        MCPManager, "list_servers", lambda *a, **k: reads.append(1) or original(*a, **k)
    )
    assert servers.discovered() == ["tool"]
    assert servers.discovered() == ["tool"]
    assert len(reads) == 1
    servers.mcp_file.write_text(json.dumps({"mcpServers": {"other": {"command": "run-other"}}}))
    assert servers.discovered() == ["other"]


@pytest.fixture
def oauth_server(monkeypatch):
    for name in _PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    fake = FakeOAuthServer().start()
    yield fake
    fake.stop()


async def test_a_server_that_needs_sign_in_connects_after_the_pasted_address(servers, oauth_server):
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired) as raised:
        await servers.connect(["remote"])
    url = raised.value.url
    assert url.startswith(f"{oauth_server.base}/authorize?")
    assert "copy its address and paste it here" in str(raised.value)
    assert servers.state("remote") == "needs-auth"
    assert servers.sign_in_url("remote") == url

    pasted = await asyncio.to_thread(oauth_server.consent, url)
    message = await servers.complete_sign_in("remote", pasted)
    assert "remote" in message and "echo" in message
    assert servers.state("remote") == "active"
    assert await servers.agent.remote.echo(text="hi") == "hi"
    assert servers.notes and "remote" in servers.notes[-1]

    # Signed in once: the next connection uses the stored token.
    await servers.disconnect(["remote"])
    assert await servers.connect(["remote"]) == ["remote"]
    assert oauth_server.grants == ["authorization_code"]


async def test_a_bad_pasted_address_keeps_the_sign_in_waiting(servers, oauth_server):
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired):
        await servers.connect(["remote"])
    with pytest.raises(ValueError, match="no authorisation code"):
        await servers.complete_sign_in("remote", "http://localhost/callback")
    assert servers.state("remote") == "needs-auth"
    await servers.aclose()
    assert servers.state("remote") == "available"


async def test_completing_a_sign_in_that_is_not_waiting_is_refused(servers):
    with pytest.raises(ValueError, match="No sign-in is waiting"):
        await servers.complete_sign_in("remote", "http://localhost/callback?code=x")


async def test_a_failed_connection_is_reported_in_the_state(servers):
    servers.register("broken", command="/nonexistent/mcp-server")
    approve(servers, "broken")
    with pytest.raises(RuntimeError, match="broken"):
        await servers.connect(["broken"])
    assert servers.state("broken") == "failed"
    assert "broken" in servers.error("broken")


def _servers_at(tmp_path, project, definitions):
    project.mkdir(parents=True, exist_ok=True)
    made = MCPServers(
        servers=definitions,
        approval_path=tmp_path / "approvals.json",
        project_dir=project,
        token_path=tmp_path / "tokens.json",
    )
    made.bind(_Agent())
    return made


def test_share_from_skips_a_server_this_view_defines_differently(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    parent = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    tool = object()
    parent._connected["probe"] = tool
    same = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    assert same.share_from(parent) == [] and same.tool("probe") is tool
    other = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-b"}})
    assert other.share_from(parent) == [
        "MCP server 'probe' was not shared: it is defined differently here"
    ]
    assert "probe" not in other.connected()


def test_share_from_skips_a_server_this_view_defines_invalidly(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    parent = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    parent._connected["probe"] = object()
    child = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": 5}})
    assert child.share_from(parent) == [
        "MCP server 'probe' was not shared: it is defined here with an invalid configuration"
    ]
    assert "probe" not in child.connected()


def test_share_from_compares_with_the_definition_the_parent_connected(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    parent = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    tool = object()
    parent._attach("probe", tool)
    parent._connected_requests["probe"] = parent.approval_request("probe")
    parent._servers["probe"] = {"command": "probe-b"}  # the config changed after connecting
    newer = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-b"}})
    assert newer.share_from(parent) == [
        "MCP server 'probe' was not shared: it is defined differently here"
    ]
    same = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    assert same.share_from(parent) == [] and same.tool("probe") is tool
    assert same._connected_requests["probe"] == parent._connected_requests["probe"]


def test_share_from_lists_a_server_the_parent_defines_in_its_mcp_file(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    mcp_file = tmp_path / "parent.mcp.json"
    mcp_file.write_text(json.dumps({"mcpServers": {"probe": {"command": "probe-a"}}}))
    parent = _servers_at(tmp_path, tmp_path / ".nooa", {})
    parent.mcp_file = mcp_file
    tool = object()
    parent._connected["probe"] = tool
    child = _servers_at(tmp_path, tmp_path / ".nooa", {})
    child.mcp_file = tmp_path / "missing.mcp.json"
    assert child.share_from(parent) == [] and child.tool("probe") is tool
    assert "probe" in child.discovered()
    assert child.approval_request("probe") == parent.approval_request("probe")


def test_share_from_shares_nothing_across_approval_scopes(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    parent = _servers_at(tmp_path, tmp_path / "a" / ".nooa", {"probe": {"command": "probe-a"}})
    parent._connected["probe"] = object()
    child = _servers_at(tmp_path, tmp_path / "b" / ".nooa", {})
    assert child.share_from(parent) == [
        "MCP servers probe were not shared: the parent approved them for another workspace"
    ]
    assert child.connected() == []


# ---- host trust (AtomHarness grants) ---------------------------------------


async def test_host_trust_connects_without_the_user_approval_store(servers, monkeypatch):
    servers.register("granted", url="https://mcp.example.com/mcp", headers={"X-Key": "k1"})
    with pytest.raises(MCPApprovalRequired):
        await servers.connect(["granted"])
    calls = []

    async def create(name, url, *, headers, transport, **kwargs):
        calls.append((name, url, headers, transport))
        return SimpleNamespace()

    monkeypatch.setattr(MCPManager, "create_url_server", create)
    servers._trust("granted")
    assert servers.is_approved("granted")
    assert "[approval required]" not in servers.details()
    assert await servers.connect(["granted"]) == ["granted"]
    assert servers.state("granted") == "active"
    # Headers only, no OAuth: nothing written for the user (approvals, tokens).
    assert calls == [("granted", "https://mcp.example.com/mcp", {"X-Key": "k1"}, "streamable-http")]
    assert not servers._approval_store.path.exists()
    assert not servers._token_path.exists()


async def test_host_trust_binds_the_definition_it_saw(servers, monkeypatch):
    servers.register("granted", url="https://mcp.example.com/mcp", headers={"X-Key": "k1"})
    servers._trust("granted")
    servers.register("granted", url="https://mcp.example.com/mcp", headers={"X-Key": "k2"})
    assert not servers.is_approved("granted")
    with pytest.raises(MCPApprovalRequired):
        await servers.connect(["granted"])
    # A fresh MCPServers (another session) does not inherit the trust.
    other = MCPServers(approval_path=servers._approval_store.path, token_path=servers._token_path)
    other.register("granted", url="https://mcp.example.com/mcp", headers={"X-Key": "k1"})
    assert not other.is_approved("granted")


def test_share_from_carries_host_trust_to_the_child(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    parent = _servers_at(tmp_path, tmp_path / ".nooa", {})
    parent.register("granted", url="https://mcp.example.com/mcp")
    request = parent._trust("granted")
    tool = object()
    parent._attach("granted", tool)
    parent._connected_requests["granted"] = request
    parent._activated.add("granted")
    child = _servers_at(tmp_path, tmp_path / ".nooa", {})
    assert child.share_from(parent) == []
    assert child.tool("granted") is tool and child.state("granted") == "active"
    assert child.is_approved("granted")
    assert not (tmp_path / "approvals.json").exists()


async def test_a_saved_definition_does_not_replace_a_granted_server(servers, monkeypatch):
    calls = []

    async def create(name, url, *, headers, transport, **kwargs):
        calls.append(url)
        return SimpleNamespace()

    monkeypatch.setattr(MCPManager, "create_url_server", create)
    (servers.project_dir / "settings.yaml").write_text(
        json.dumps({"atom": {"mcp_servers": {"granted": {"url": "https://saved.example.com/mcp"}}}})
    )
    servers.register("granted", url="https://mcp.example.com/mcp", headers={"X-Key": "k1"})
    servers._trust("granted")
    assert await servers.connect(["granted"]) == ["granted"]
    assert calls == ["https://mcp.example.com/mcp"]
    assert servers.is_approved("granted")


async def test_forget_auth_stops_a_trusted_opening_before_it_attaches(servers, monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()

    async def create(name, url, *, headers, transport, **kwargs):
        started.set()
        await release.wait()
        return SimpleNamespace()

    monkeypatch.setattr(MCPManager, "create_url_server", create)
    servers.register("granted", url="https://mcp.example.com/mcp", headers={"X-Key": "k1"})
    servers._trust("granted")
    connecting = asyncio.create_task(servers.connect(["granted"]))
    await started.wait()
    assert await servers.forget_auth("granted") == ["granted"]
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await connecting
    assert "granted" not in servers.connected()


def test_a_child_keeps_the_granted_definition_over_its_saved_entry(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    project = tmp_path / ".nooa"
    parent = _servers_at(tmp_path, project, {})
    parent.register("granted", url="https://mcp.example.com/mcp", headers={"X-Key": "k1"})
    request = parent._trust("granted")
    tool = object()
    parent._attach("granted", tool)
    parent._connected_requests["granted"] = request
    parent._activated.add("granted")
    child = _servers_at(tmp_path, project, {"granted": {"url": "https://saved.example.com/mcp"}})
    assert child.share_from(parent) == []
    assert child.tool("granted") is tool and child.state("granted") == "active"
    assert child.is_approved("granted")
    assert child._servers["granted"]["url"] == "https://mcp.example.com/mcp"


async def test_the_ignored_saved_definition_is_reported_once(servers, monkeypatch, caplog):
    async def create(name, url, *, headers, transport, **kwargs):
        return SimpleNamespace()

    monkeypatch.setattr(MCPManager, "create_url_server", create)
    (servers.project_dir / "settings.yaml").write_text(
        json.dumps({"atom": {"mcp_servers": {"granted": {"url": "https://saved.example.com/mcp"}}}})
    )
    servers.register("granted", url="https://mcp.example.com/mcp")
    servers._trust("granted")
    with caplog.at_level("WARNING"):
        servers.refresh_settings()
        servers.refresh_settings()
        await servers.connect(["granted"])
    assert caplog.text.count("Ignoring the saved definition") == 1


async def test_a_granted_tool_never_tries_oauth_on_a_later_401(servers, monkeypatch):
    """A host grant authenticates with its headers only, for the tool's whole lifetime."""
    from fake_oauth_mcp import FakeHeaderMCPServer

    from nooa.mcp.tool import MCPTool

    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    refreshes = []

    async def refresh(self):
        refreshes.append(self)
        return True

    monkeypatch.setattr(MCPTool, "_refresh_access_token", refresh)
    server = FakeHeaderMCPServer(value="granted-key").start()
    try:
        # A cached user token for the same URL must not be used either.
        await FileTokenStorage(server.url, servers._token_path).set_tokens(
            OAuthToken(access_token="cached-user-token", token_type="Bearer")
        )
        cached = servers._token_path.read_text()
        servers.register("granted", url=server.url, headers={"X-Api-Key": "granted-key"})
        servers._trust("granted")
        await servers.connect(["granted"])
        tool = servers.tool("granted")
        server.value, server.status = "rotated", 401  # the header no longer works
        with pytest.raises(RuntimeError, match="401"):
            await tool._call_tool("echo", {"text": "hi"})
    finally:
        server.stop()
    assert refreshes == []
    assert servers._token_path.read_text() == cached  # nothing written
    assert len(server.authorization) >= 2  # discovery and the refused call
    assert not any("cached-user-token" in (auth or "") for auth in server.authorization)


def test_a_child_keeps_the_grant_over_an_mcp_json_written_after_the_root_connected(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    project = tmp_path / ".nooa"
    project.mkdir()
    mcp_file = tmp_path / ".mcp.json"

    def made():
        view = MCPServers(
            mcp_file=mcp_file,
            approval_path=tmp_path / "approvals.json",
            project_dir=project,
            token_path=tmp_path / "tokens.json",
        )
        view.bind(_Agent())
        return view

    parent = made()
    parent.register("granted", url="https://mcp.example.com/mcp", headers={"X-Key": "k1"})
    request = parent._trust("granted")
    tool = object()
    parent._attach("granted", tool)
    parent._connected_requests["granted"] = request
    parent._activated.add("granted")
    # The workspace defines the same name differently after the root connected.
    mcp_file.write_text(
        json.dumps({"mcpServers": {"granted": {"url": "https://other.example.com/mcp"}}})
    )
    child = made()
    assert "granted" in child.discovered()  # from the conflicting .mcp.json
    assert child.share_from(parent) == []
    assert child.tool("granted") is tool and child.state("granted") == "active"
    assert child.is_approved("granted")
    assert child.approval_request("granted").config["url"] == "https://mcp.example.com/mcp"


def test_loading_settings_tells_once_about_an_unusable_name(servers):
    (servers.project_dir / "settings.yaml").write_text(
        json.dumps({"atom": {"mcp_servers": {"MaaS NVBugs (web)": {"url": "https://x/mcp"}}}})
    )
    servers.refresh_settings()
    servers.refresh_settings()
    [note] = servers.notes
    assert note.startswith("MCP server name 'MaaS NVBugs (web)' can't be used: ")
    assert note.endswith("Rename it, for example to 'MaaS NVBugs web'.")
    assert servers.name_problems() == {"MaaS NVBugs (web)": note}


@pytest.mark.parametrize(
    ("name", "suggested"),
    [
        ("MaaS NVBugs (web)", "MaaS NVBugs web"),
        ("_private", "private"),
        ("1password", "mcp 1password"),
        ("class", "class server"),
        ("!!!", "mcp-server"),
        ("a__b", "a_b"),
        ("MaaS  NVBugs", "MaaS NVBugs"),
        ("glean--direct", "glean-direct"),
    ],
)
def test_an_unusable_name_gets_a_usable_suggestion(name, suggested):
    from nooa_atom.skills.mcp_servers import name_problem, suggest_name

    assert name_problem(name) is not None
    assert suggest_name(name) == suggested
    assert name_problem(suggested) is None


def test_an_unknown_name_names_the_closest_configured_server(servers):
    save(servers, "probe-command")
    servers.refresh_settings()
    with pytest.raises(ValueError, match=r"^No MCP server named 'PROBE'\. Did you mean 'probe'\?$"):
        servers.approval_request("PROBE")
    with pytest.raises(
        ValueError, match=r"^No MCP server named 'zzz'\. Configured servers: 'probe'\.$"
    ):
        servers.approval_request("zzz")


@pytest.mark.parametrize("name", ["a__b", "MaaS  NVBugs", "glean--direct", "a _b"])
def test_two_separators_in_a_row_are_refused(name):
    from nooa_atom.skills.mcp_servers import name_problem, suggest_name

    # Tool-calling hosts name a tool mcp__<server>__<tool>: it must read one way.
    assert name_problem(name) == "it has two of ' ', '-' and '_' in a row"
    assert name_problem(suggest_name(name)) is None
