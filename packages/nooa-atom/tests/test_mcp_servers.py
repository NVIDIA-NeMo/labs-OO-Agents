# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCPServers: saved definitions, approval, connecting, and signing in."""

import asyncio
import concurrent.futures
import contextlib
import copy
import gc
import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fake_oauth_mcp import FakeOAuthServer
from mcp.shared.auth import OAuthToken
from nooa_atom.skills.mcp_auth import (
    AuthorizedHTTPClient,
    FileTokenStorage,
    PastedSignIn,
    oauth_provider,
)
from nooa_atom.skills.mcp_servers import MCPServers, MCPSignInRequired, _PendingSignIn
from nooa_atom.workspace.controls import MCPControl
from nooa_atom.workspace.mcp_approval import MCPApprovalRequired
from nooa_atom.workspace.options import AtomOptions

from nooa.mcp import MCPManager
from nooa.mcp.tool import tool_retired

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


async def test_a_connected_server_is_in_the_setup_report(servers, tmp_path):
    from nooa.setup_log import collect_setup

    journal = tmp_path / "journal.jsonl"
    servers.register(
        "probe-x", command=sys.executable, args=[str(PROBE), "--journal", str(journal)]
    )
    approve(servers, "probe-x")
    with collect_setup() as events:
        assert await servers.connect(["probe-x"]) == ["probe-x"]
    assert [e for e in events if e["step"] == "mcp_server"] == [
        {
            "step": "mcp_server",
            "item": "probe-x",
            "outcome": "connected",
            "level": "info",
            "detail": "self.probe_x",
        }
    ]
    await servers.disconnect(["probe-x"])


async def test_an_unbound_connection_names_no_agent_attribute(servers, tmp_path):
    from nooa.setup_log import collect_setup

    journal = tmp_path / "journal.jsonl"
    servers.register("probe", command=sys.executable, args=[str(PROBE), "--journal", str(journal)])
    approve(servers, "probe")
    agent, servers.agent = servers.agent, None
    try:
        with collect_setup() as events:
            assert await servers.connect(["probe"]) == ["probe"]
        assert [e for e in events if e["step"] == "mcp_server"] == [
            {"step": "mcp_server", "item": "probe", "outcome": "connected", "level": "info"}
        ]
    finally:
        await servers.disconnect(["probe"])
        servers.agent = agent


async def test_a_stdio_server_is_one_process_for_all_its_calls_and_ends_at_disconnect(
    servers, tmp_path
):
    journal = tmp_path / "journal.jsonl"
    servers.register("probe", command=sys.executable, args=[str(PROBE), "--journal", str(journal)])
    approve(servers, "probe")
    assert await servers.connect(["probe"]) == ["probe"]
    kept = servers.agent.probe  # a reference somebody holds on to
    replies = [json.loads(await servers.agent.probe.probe(nonce=f"n-{n}")) for n in range(3)]
    # Before, every call started the server again: three processes, and no state between calls.
    assert len({reply["server_token"] for reply in replies}) == 1
    pid = replies[0]["pid"]
    assert await servers.disconnect(["probe"]) == ["probe"]
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except OSError:
            break
        await asyncio.sleep(0.05)
    else:
        pytest.fail("the server process outlived the disconnect")
    # A disconnected server stays disconnected, also for a reference that was kept.
    with pytest.raises(RuntimeError, match="was disconnected"):
        await kept.probe(nonce="late")


async def _gone(pid: int) -> bool:
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except OSError:
            return True
        await asyncio.sleep(0.05)
    return False


async def _probe_pid(view) -> int:
    return json.loads(await view.agent.probe.probe(nonce="n"))["pid"]


def _probe_views(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    definition = {
        "probe": {
            "command": sys.executable,
            "args": [str(PROBE), "--journal", str(tmp_path / "journal.jsonl")],
        }
    }
    parent = _servers_at(tmp_path, tmp_path / ".nooa", definition)
    child = _servers_at(tmp_path, tmp_path / ".nooa", definition)
    approve(parent, "probe")
    return parent, child


async def test_a_child_view_can_connect_a_server_again_after_its_parent_disconnected_it(
    tmp_path, monkeypatch
):
    parent, child = _probe_views(tmp_path, monkeypatch)
    assert await parent.connect(["probe"]) == ["probe"]
    assert child.share_from(parent) == []
    shared = await _probe_pid(child)
    assert shared == await _probe_pid(parent)  # one process for both views
    assert await parent.disconnect(["probe"]) == ["probe"]
    assert await _gone(shared)
    # Nothing read the child's state in between: connecting must itself notice the retired tool.
    assert await child.connect(["probe"]) == ["probe"]
    own = await _probe_pid(child)
    assert own != shared
    assert await child.disconnect(["probe"]) == ["probe"]
    assert await _gone(own)  # the child opened this one, so the child closes it


async def test_a_child_view_that_gave_a_shared_server_back_owns_the_one_it_connects_next(
    tmp_path, monkeypatch
):
    parent, child = _probe_views(tmp_path, monkeypatch)
    assert await parent.connect(["probe"]) == ["probe"]
    assert child.share_from(parent) == []
    shared = await _probe_pid(parent)
    assert await child.disconnect(["probe"]) == ["probe"]
    assert await _probe_pid(parent) == shared  # the parent's server was left alone
    assert await child.connect(["probe"]) == ["probe"]
    own = await _probe_pid(child)
    assert own != shared
    kept = child.agent.probe
    assert await child.disconnect(["probe"]) == ["probe"]
    assert await _gone(own)  # no longer borrowed: the child's disconnect ends it
    assert tool_retired(kept)  # for good, not only because nothing refers to it
    assert await _probe_pid(parent) == shared
    assert await parent.disconnect(["probe"]) == ["probe"]
    assert await _gone(shared)


_COUNTER_HTTP = """
import sys

from mcp.server.mcpserver import Context, MCPServer

app = MCPServer("counter", log_level="WARNING")
counts = {}


@app.tool()
def bump(ctx: Context) -> int:
    # One counter for each session, so a new session starts again at one.
    key = (ctx.headers or {}).get("mcp-session-id")
    counts[key] = counts.get(key, 0) + 1
    return counts[key]


app.run(transport="streamable-http", host="127.0.0.1", port=int(sys.argv[1]))
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _start_counter(script: Path, port: int) -> subprocess.Popen:
    process = subprocess.Popen([sys.executable, str(script), str(port)])
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail("the MCP HTTP test server exited during startup")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return process
        except OSError:
            time.sleep(0.05)
    process.kill()
    pytest.fail("the MCP HTTP test server did not start within 20 seconds")


@pytest.fixture
def counter_server(tmp_path, monkeypatch):
    for name in _PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    script = tmp_path / "counter_http.py"
    script.write_text(textwrap.dedent(_COUNTER_HTTP))
    state = {"port": _free_port(), "script": script}
    state["process"] = _start_counter(script, state["port"])
    state["url"] = f"http://127.0.0.1:{state['port']}/mcp"

    def restart() -> None:
        state["process"].kill()
        state["process"].wait()
        state["process"] = _start_counter(script, state["port"])

    state["restart"] = restart
    yield state
    state["process"].kill()
    state["process"].wait()


def _count(reply) -> int:
    if isinstance(reply, dict):
        reply = reply.get("result", reply)
    return int(reply)


async def test_a_call_to_an_http_server_that_forgot_the_session_fails_and_the_next_one_reconnects(
    servers, counter_server
):
    # A server a user configures goes through the sign-in client. An
    # agent pauses for minutes between calls, and servers expire idle sessions meanwhile.
    servers.register("remote", url=counter_server["url"])
    approve(servers, "remote")
    assert await servers.connect(["remote"]) == ["remote"]
    remote = servers.agent.remote
    assert type(remote._client).__name__ == "AuthorizedHTTPClient"
    try:
        assert [_count(await remote.bump()) for _ in range(2)] == [1, 2]  # one session
        counter_server["restart"]()  # the server no longer knows that session
        # The server lost the session (HTTP 404): ``bump`` is not marked read-only, so it may
        # have run; it fails, and is not sent again. The next call opens a new session.
        with pytest.raises(
            RuntimeError, match="no longer knows the session.*its outcome is unknown"
        ):
            await remote.bump()
        assert [_count(await remote.bump()) for _ in range(2)] == [1, 2]
    finally:
        await servers.aclose()


def test_two_event_loops_share_one_session_and_closing_from_one_ends_it(servers, counter_server):
    class _Loop:
        def __init__(self):
            self.loop = asyncio.new_event_loop()
            self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
            self.thread.start()

        def run(self, coroutine):
            return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(30)

        def close(self):
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(10)
            self.loop.close()

    async def connect():
        servers.register("remote", url=counter_server["url"])
        approve(servers, "remote")
        assert await servers.connect(["remote"]) == ["remote"]
        return servers.agent.remote

    async def bump(remote):
        return _count(await remote.bump())

    first, second = _Loop(), _Loop()
    try:
        remote = first.run(connect())
        client = remote._client
        # The session belongs to the tool's owner, not to a loop: both loops' calls share it.
        assert first.run(bump(remote)) == 1 and second.run(bump(remote)) == 2
        [session] = client._sessions
        assert session.loop not in (first.loop, second.loop)
        # Before, this raised "attached to a different loop" and left the sign-in client behind;
        # then it waited at most 5 s for the other loop's session. The owner closes it now, and
        # the close waits until it has (``forget_tool``).
        first.run(servers.aclose())
        assert session.left.done() and session.task.done()
        assert client._sessions == set() and servers._oauth_clients == {}
    finally:
        first.close()
        second.close()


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
    # No listener catches the return: the text says the paste is needed.
    assert "copy the address the browser ended on and paste it here" in str(raised.value)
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


def test_share_from_keeps_a_server_this_view_connected_itself(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    parent = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    parent._connected["probe"] = object()
    child = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    own = object()
    child._connected["probe"] = own
    assert child.share_from(parent) == [
        "MCP server 'probe' was not shared: it is connected here already"
    ]
    assert child.tool("probe") is own and "probe" not in child._borrowed


def test_share_from_takes_the_parents_new_tool_once_the_borrowed_one_was_closed(
    tmp_path, monkeypatch
):
    from nooa.mcp import MCPTool, release_tool

    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    parent = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    old = MCPTool(object(), "probe")
    parent._connected["probe"] = old
    child = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    assert child.share_from(parent) == [] and child.tool("probe") is old
    release_tool(old)  # the parent disconnected it, then connected again
    new = object()
    parent._connected["probe"] = new
    assert child.share_from(parent) == [] and child.tool("probe") is new


def _recording(owner, released):
    """Record submissions for one owner and answer at once (no thread)."""
    from nooa.mcp import tool as mcp_tool

    def submit(message):
        released.append(owner)
        if isinstance(message, mcp_tool._Close):
            owner._shut = True
        answered = concurrent.futures.Future()
        answered.set_result(None)
        return answered

    return submit


def test_disconnect_closes_the_session_of_a_server_this_view_opened_not_a_shared_one(
    tmp_path, monkeypatch
):
    from nooa.mcp import tool as mcp_tool

    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    released = []

    class _Tool:
        def __init__(self):
            self._session_owner = mcp_tool._SessionOwner("probe", object())
            monkeypatch.setattr(
                self._session_owner, "submit", _recording(self._session_owner, released)
            )

    parent = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    tool = _Tool()
    unrelated = mcp_tool.MCPTool(object(), "unrelated")
    unrelated_owner = unrelated._session_owner
    parent._attach("probe", tool)
    child = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    assert child.share_from(parent) == [] and child.tool("probe") is tool
    # The child gives the server back; the parent still uses the session.
    child._detach("probe")
    # A different test's tool can be finalized while this mock is installed.
    del unrelated
    gc.collect()
    assert unrelated_owner.retired
    assert released == []
    # The view that opened the server closes its session (for a stdio server, the process).
    parent._detach("probe")
    assert released == [tool._session_owner]


def test_a_tool_this_view_connects_while_the_parents_is_shared_is_its_own_to_close(
    tmp_path, monkeypatch
):
    # ``share_from`` attached the parent's tool while this view's own connection opened; the
    # opening then attached its own tool, still marked borrowed: disconnect left it open.
    from nooa.mcp import tool as mcp_tool

    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    released = []

    class _Tool:
        def __init__(self):
            self._session_owner = mcp_tool._SessionOwner("probe", object())
            monkeypatch.setattr(
                self._session_owner, "submit", _recording(self._session_owner, released)
            )

    parent = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    shared = _Tool()
    parent._attach("probe", shared)
    child = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    approve(child, "probe")
    request = child.approval_request("probe")
    assert child.share_from(parent) == [] and child.tool("probe") is shared
    own = _Tool()
    child._finish("probe", request, own, True)  # the child's own connection completes
    assert child.tool("probe") is own
    child._detach("probe")
    assert released == [own._session_owner] and mcp_tool.tool_retired(own)
    assert not mcp_tool.tool_retired(shared)  # the parent's stays the parent's


@pytest.mark.parametrize(
    "first_look",
    [
        lambda view: view.state("probe") == "available",
        lambda view: view.connected() == [],
        lambda view: view.activated() == [],
        lambda view: view.tool("probe") is None,
    ],
    ids=["state", "connected", "activated", "tool"],
)
def test_a_child_view_drops_a_shared_server_once_its_parent_disconnected_it(
    tmp_path, monkeypatch, first_look
):
    from nooa.mcp import tool as mcp_tool

    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))

    class _Tool:
        def __init__(self):
            self._session_owner = mcp_tool._SessionOwner("probe", object())

    parent = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    tool = _Tool()
    parent._attach("probe", tool)
    child = _servers_at(tmp_path, tmp_path / ".nooa", {"probe": {"command": "probe-a"}})
    assert child.share_from(parent) == []
    child._activated.add("probe")
    assert child.state("probe") == "active" and child.connected() == ["probe"]
    parent._detach("probe")  # retires the tool both views hold
    # The child must not go on listing a server whose tool refuses every call, whichever of
    # its views is read first.
    assert first_look(child)
    assert child.state("probe") == "available"
    assert child.connected() == [] and child.activated() == [] and child.tool("probe") is None
    assert not hasattr(child.agent, "probe")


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


def test_a_rejected_share_keeps_this_views_own_definition(tmp_path, monkeypatch):
    # The parent grants "granted" at A; this view connected its own "granted" at B. The share is
    # refused, and the definition stays B's: status, approval and a reconnect describe B.
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    parent = _servers_at(tmp_path, tmp_path / ".nooa", {})
    parent.register("granted", url="https://a.example.com/mcp")
    parent._trust("granted")
    parent._attach("granted", object())
    child = _servers_at(tmp_path, tmp_path / ".nooa", {})
    child.register("granted", url="https://b.example.com/mcp")
    own = object()
    child._connected["granted"] = own
    mine = copy.deepcopy(child._servers["granted"])
    assert child.share_from(parent) == [
        "MCP server 'granted' was not shared: it is connected here already"
    ]
    assert child.tool("granted") is own and child._servers["granted"] == mine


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
    with pytest.raises(RuntimeError, match="sign-in was forgotten"):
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

    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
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
        # No OAuth provider and no refresh hook: the headers are all it sends.
        assert not isinstance(tool._client, AuthorizedHTTPClient)
        assert tool._session_owner._refresh is None
        server.value, server.status = "rotated", 401  # the header no longer works
        with pytest.raises(RuntimeError, match="401"):
            await tool._call_tool("echo", {"text": "hi"})
    finally:
        server.stop()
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


_FRAGILE_HTTP = """
import json
import sys

import anyio
import uvicorn
from mcp.server.mcpserver import Context, MCPServer

port, journal, drop_list = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
app = MCPServer("fragile")
lists = 0


def note(what):
    with open(journal, "a") as runs:
        print(what, file=runs)


sessions = {}


@app.tool()
def bump(ctx: Context) -> str:
    note("bump")
    # Which session the call came on, numbered in the order the sessions first called.
    note(f"bump-session {sessions.setdefault(id(ctx.session), len(sessions) + 1)}")
    return "ok"


@app.tool()
async def slow(seconds: float) -> str:
    note("slow")
    await anyio.sleep(seconds)
    return "done"


@app.tool()
async def slow_broken(seconds: float) -> str:
    # Runs for a while; then the connection breaks while its reply is sent (see ``guarded``).
    note("slow_broken")
    await anyio.sleep(seconds)
    return "ok"


inner = app.streamable_http_app(json_response=True)


async def guarded(scope, receive, send):
    global lists
    if scope["type"] != "http" or scope["method"] != "POST":
        return await inner(scope, receive, send)
    body, more = b"", True
    while more:
        message = await receive()
        body += message.get("body", b"")
        more = message.get("more_body", False)
    request = json.loads(body)
    replayed = False

    async def replay():
        nonlocal replayed
        if replayed:
            return await receive()
        replayed = True
        return {"type": "http.request", "body": body, "more_body": False}

    broken = request.get("method") == "tools/list" and (lists := lists + 1) == drop_list
    if request.get("method") == "tools/call" and request["params"]["name"] == "slow_broken":

        async def swallow(message):
            pass

        await inner(scope, replay, swallow)
        broken = True
    if broken:
        headers = [(b"content-type", b"application/json"), (b"content-length", b"100")]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await send({"type": "http.response.body", "body": b"", "more_body": True})
        raise RuntimeError("the connection breaks during the reply")
    await inner(scope, replay, send)


uvicorn.run(guarded, host="127.0.0.1", port=port, log_level="critical")
"""


@pytest.fixture
def fragile_server(tmp_path, monkeypatch, request):
    for name in _PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    script = tmp_path / "fragile_http.py"
    script.write_text(textwrap.dedent(_FRAGILE_HTTP))
    journal = tmp_path / "journal"
    port = _free_port()
    drop_list = str(getattr(request, "param", 0))
    process = subprocess.Popen(
        [sys.executable, str(script), str(port), str(journal), drop_list],
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 20
    while True:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            assert time.monotonic() < deadline, "the MCP HTTP test server did not start"
            time.sleep(0.05)
    runs = lambda: journal.read_text().splitlines() if journal.exists() else []  # noqa: E731
    yield {"url": f"http://127.0.0.1:{port}/mcp", "runs": runs}
    process.kill()
    process.wait()


# The connect lists on a session of its own; the second listing is the one the SDK makes on the
# tool's session after the first reply, to validate it.
@pytest.mark.parametrize("fragile_server", [2], indirect=True)
async def test_a_listing_that_breaks_off_after_a_call_fails_it_at_once_and_is_not_resent(
    servers, fragile_server
):
    servers.register("remote", url=fragile_server["url"])
    approve(servers, "remote")
    assert await servers.connect(["remote"]) == ["remote"]
    try:
        started = time.monotonic()
        # The call waited for the whole 60 s timeout before; now it fails at once. It ran.
        with pytest.raises(RuntimeError, match="its outcome is unknown"):
            await servers.agent.remote.bump()
        assert time.monotonic() - started < 5
        assert fragile_server["runs"]().count("bump") == 1
        assert await servers.agent.remote.bump() == "ok"  # the next call: a new session
        sessions = [run for run in fragile_server["runs"]() if run.startswith("bump-session")]
        assert sessions == ["bump-session 1", "bump-session 2"]
    finally:
        await servers.aclose()


async def test_a_cancelled_call_that_later_fails_the_transport_does_not_run_the_next_twice(
    servers, fragile_server
):
    servers.register("remote", url=fragile_server["url"])
    approve(servers, "remote")
    assert await servers.connect(["remote"]) == ["remote"]
    remote = servers.agent.remote
    try:
        assert await remote.bump() == "ok"
        cancelled = asyncio.create_task(remote.slow_broken(seconds=1.5))
        for _ in range(200):
            if "slow_broken" in fragile_server["runs"]():
                break
            await asyncio.sleep(0.05)
        cancelled.cancel()
        await asyncio.gather(cancelled, return_exceptions=True)
        # The next call went out on the session before or after the transport failed: it
        # succeeds, or fails with its outcome unknown; it is never sent twice.
        try:
            assert await remote.slow(seconds=5) == "done"
        except RuntimeError as exc:
            assert "its outcome is unknown" in str(exc)
        assert fragile_server["runs"]().count("slow") <= 1  # never twice
    finally:
        await servers.aclose()


async def test_a_child_forgetting_a_shared_sign_in_disconnects_the_parents_server(
    servers, tmp_path
):
    # The child closes the parent's client (the sign-in is forgotten for every view): the parent
    # must then see the server disconnected, so that its connect opens it again for a sign-in.
    from nooa.mcp import MCPTool

    url = "https://resource.example/mcp"
    servers.register("remote", url=url)
    approve(servers, "remote")
    signin = PastedSignIn()
    storage = FileTokenStorage(url, servers._token_path)
    client = AuthorizedHTTPClient(url, provider=oauth_provider(signin, storage), signin=signin)
    servers._oauth_clients[client] = ("remote", url)
    tool = MCPTool(client, "remote")
    servers._attach("remote", tool)
    servers.activate(["remote"])
    child = MCPServers(
        mcp_file=tmp_path / ".mcp.json",
        approval_path=tmp_path / "approvals.json",
        project_dir=tmp_path / ".nooa",
        token_path=tmp_path / "tokens.json",
    )
    assert child.share_from(servers) == [] and child.state("remote") == "active"
    assert await child.forget_auth("remote") == ["remote"]
    assert client._closed
    assert servers.state("remote") != "active" and servers.connected() == []
    with pytest.raises(RuntimeError, match="was disconnected"):
        await tool._call_tool("echo")  # a kept reference does not reach the forgotten client
    await child.aclose()
    await servers.aclose()


def _signed_in_view(view, name, url):
    """Attach a tool on its own sign-in client for ``url`` to ``view``, as a connect does."""
    from nooa.mcp import MCPTool

    signin = PastedSignIn()
    storage = FileTokenStorage(url, view._token_path)
    client = AuthorizedHTTPClient(url, provider=oauth_provider(signin, storage), signin=signin)
    view._oauth_clients[client] = (name, url)
    view._attach(name, MCPTool(client, name))
    view.activate([name])
    return client


async def test_a_forget_reaches_the_own_connections_and_sign_ins_of_every_view_of_the_tree(
    servers, tmp_path
):
    # A forget reached only its own view and the tool it shared: a child's own connection to
    # the same URL went on with the forgotten tokens (and its refresh could write them back),
    # and a child's forget left the parent's sign-in for another alias of the URL waiting.
    url = "https://resource.example/mcp"
    servers.register("remote", url=url)
    approve(servers, "remote")
    parents = _signed_in_view(servers, "remote", url)

    def view():
        return MCPServers(
            mcp_file=tmp_path / ".mcp.json",
            approval_path=tmp_path / "approvals.json",
            project_dir=tmp_path / ".nooa",
            token_path=tmp_path / "tokens.json",
        )

    child, grandchild = view(), view()
    assert child.share_from(servers) == [] and grandchild.share_from(child) == []
    grandchild.register("mine", url=url)
    approve(grandchild, "mine")
    grandchilds = _signed_in_view(grandchild, "mine", url)

    assert await servers.forget_auth("remote") == ["remote"]
    assert parents._closed and grandchilds._closed
    assert grandchild.state("mine") == "available" and grandchild.connected() == []

    # A child's forget stops the parent's sign-in waiting for another alias of the URL.
    servers.register("remote2", url=url)
    approve(servers, "remote2")
    waiting = asyncio.create_task(asyncio.sleep(30))
    pending = _PendingSignIn(PastedSignIn(), waiting, activate=True)
    pending.url = url
    servers._signins["remote2"] = pending
    child.register("remote", url=url)
    approve(child, "remote")
    assert await child.forget_auth("remote") == ["remote"]
    assert pending.stopped and waiting.cancelled()
    assert servers.state("remote2") == "available"
    for each in (grandchild, child, servers):
        await each.aclose()


async def test_a_view_that_fails_while_a_forget_stops_it_leaves_no_view_marked(
    servers, tmp_path, monkeypatch
):
    # A later view's ``discovered`` raised (its .mcp.json broke) after the earlier views were
    # marked as being forgotten: their marks stayed, and connect and forget_auth refused the URL.
    url = "https://resource.example/mcp"
    servers.register("remote", url=url)
    approve(servers, "remote")
    _signed_in_view(servers, "remote", url)
    child = MCPServers(
        mcp_file=tmp_path / ".mcp.json",
        approval_path=tmp_path / "approvals.json",
        project_dir=tmp_path / ".nooa",
        token_path=tmp_path / "tokens.json",
    )
    assert child.share_from(servers) == []

    def broken():
        raise ValueError("the child's .mcp.json is broken")

    monkeypatch.setattr(child, "discovered", broken)
    with pytest.raises(ValueError, match="broken"):
        await servers.forget_auth("remote")
    assert not servers._forgetting_urls and not servers._forgetting
    monkeypatch.undo()
    assert await servers.forget_auth("remote") == ["remote"]  # the URL is not refused
    await child.aclose()
    await servers.aclose()


@pytest.mark.parametrize(
    "foreign",
    [
        {"grant": "client_credentials", "client_id": "machine"},  # another grant's token
        {"generation": "a-later-generation"},  # replaced since the provider loaded it
    ],
)
async def test_listing_uses_the_providers_token_not_a_foreign_disk_entry(
    servers, oauth_server, monkeypatch, foreign
):
    """The tool listing sends the token the provider holds, not what the file holds now."""
    oauth_server.valid_tokens.update({"held-token", "foreign-token"})
    await FileTokenStorage(oauth_server.url, servers._token_path).set_tokens(
        OAuthToken(access_token="held-token", token_type="Bearer", expires_in=3600)
    )
    connect = AuthorizedHTTPClient.connect_to_server

    @contextlib.asynccontextmanager
    async def connect_then_replace(self):
        async with connect(self) as session:
            yield session
        # Another process rewrites the entry before the listing reads anything.
        data = json.loads(servers._token_path.read_text())
        data[oauth_server.url] = {
            **data[oauth_server.url],
            "tokens": {"access_token": "foreign-token", "token_type": "Bearer"},
            "expires_at": time.time() + 3600,
            **foreign,
        }
        servers._token_path.write_text(json.dumps(data))

    listed: list[dict[str, str]] = []
    create = MCPManager.create_url_server

    async def spy(name, url, *, headers, **kwargs):
        listed.append(dict(headers))
        return await create(name, url, headers=headers, **kwargs)

    monkeypatch.setattr(AuthorizedHTTPClient, "connect_to_server", connect_then_replace)
    monkeypatch.setattr(MCPManager, "create_url_server", spy)
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    try:
        await servers.connect(["remote"])
        assert [h.get("Authorization") for h in listed] == ["Bearer held-token"]
    finally:
        await servers.aclose()


async def test_listing_sends_no_authorization_without_a_held_token(servers, monkeypatch):
    """No valid token in the provider: the listing carries no bearer, whatever the file holds."""
    from fake_oauth_mcp import FakeHeaderMCPServer

    for name in _PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    server = FakeHeaderMCPServer(value="key").start()
    connect = AuthorizedHTTPClient.connect_to_server

    @contextlib.asynccontextmanager
    async def connect_then_write(self):
        async with connect(self) as session:
            yield session
        await FileTokenStorage(server.url, servers._token_path).set_tokens(
            OAuthToken(access_token="foreign-token", token_type="Bearer", expires_in=3600)
        )

    monkeypatch.setattr(AuthorizedHTTPClient, "connect_to_server", connect_then_write)
    definition = {"url": server.url, "headers": {"X-Api-Key": "key"}}
    (servers.project_dir / "settings.yaml").write_text(
        json.dumps({"atom": {"mcp_servers": {"plain": definition}}})
    )
    servers.refresh_settings()
    try:
        approve(servers, "plain")
        await servers.connect(["plain"])
        assert "Bearer foreign-token" not in server.authorization
        assert set(server.authorization) == {None}
    finally:
        await servers.aclose()
        server.stop()
