# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``/mcp approve NAME`` over ACP: one step, answered with session/request_permission."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from acp import text_block
from acp.schema import (
    AgentMessageChunk,
    AllowedOutcome,
    DeniedOutcome,
    RequestPermissionResponse,
    ToolCallProgress,
)

from nooa.mcp import MCPManager

TIMEOUT = 30


@pytest.fixture
def probe(workspace, monkeypatch):
    """A saved stdio server ``probe``; returns the commands it was started with."""
    settings = workspace / ".nooa" / "settings.yaml"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(
        json.dumps({"atom": {"mcp_servers": {"probe": {"command": "probe-command"}}}})
    )
    calls = []

    async def create(name, *, command, **kwargs):
        calls.append(command)
        return SimpleNamespace()

    monkeypatch.setattr(MCPManager, "create_stdio_server", create)
    return calls


def _allow(option_id="approve"):
    return RequestPermissionResponse(
        outcome=AllowedOutcome(option_id=option_id, outcome="selected")
    )


async def _approve(adapter, workspace):
    session_id = (await adapter.new_session(str(workspace))).session_id
    response = await asyncio.wait_for(
        adapter.prompt(session_id, [text_block("/mcp approve probe")]), TIMEOUT
    )
    session = adapter.session(session_id)
    return session_id, session, response


def _servers(session):
    return session._agent.skills.mcp


async def test_approve_asks_for_permission_and_allow_approves_and_connects(
    atom_adapter, workspace, client, probe
):
    client.permission_answers = [_allow()]
    adapter = await atom_adapter([])
    session_id, session, response = await _approve(adapter, workspace)
    assert response.stop_reason == "end_turn"
    [(_, asked_in, tool_call, options)] = [e for e in client.log if e[0] == "permission"]
    assert asked_in == session_id
    assert tool_call.title == "Approve MCP server 'probe'?"
    review = tool_call.content[0].content.text
    request = _servers(session).approval_request("probe")
    assert f"sha256:{request.fingerprint}" in review
    assert request.approval_command not in review
    # What Approve does, and where the whole definition is.
    assert review.endswith(
        "Review the source config before you approve.\n\nApprove and connect to MCP server 'probe'?"
    )
    assert [(o.option_id, o.name, o.kind) for o in options] == [
        ("approve", "Approve", "allow_once"),
        ("cancel", "Cancel", "reject_once"),
    ]
    assert _servers(session).is_approved("probe")
    assert probe == ["probe-command"]
    assert (
        client.texts(AgentMessageChunk, session_id)[-1].strip()
        == "Approved and connected to probe."
    )
    [closed] = client.updates(session_id, ToolCallProgress)
    assert closed.tool_call_id == tool_call.tool_call_id and closed.status == "completed"
    # Neither the question nor the answer entered the agent.
    assert not session.handle.events.filter(type="ItemAdmitted")


@pytest.mark.parametrize(
    "answer",
    [
        RequestPermissionResponse(outcome=AllowedOutcome(option_id="cancel", outcome="selected")),
        RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled")),
    ],
)
async def test_cancel_or_dismiss_does_not_approve(atom_adapter, workspace, client, probe, answer):
    client.permission_answers = [answer]
    adapter = await atom_adapter([])
    session_id, session, response = await _approve(adapter, workspace)
    assert response.stop_reason == "end_turn"
    assert not _servers(session).is_approved("probe")
    assert probe == []
    assert client.texts(AgentMessageChunk, session_id)[-1].strip() == "Not approved."
    [closed] = client.updates(session_id, ToolCallProgress)
    assert closed.status == "failed"


async def test_a_client_that_fails_the_request_gets_the_code_line(
    atom_adapter, workspace, client, probe
):
    client.permission_answers = [RuntimeError("no permission UI")]

    async def failing(session_id, tool_call, options, **kwargs):
        client.log.append(("permission", session_id, tool_call, options))
        raise client.permission_answers.pop(0)

    client.request_permission = failing
    adapter = await atom_adapter([])
    session_id, session, response = await _approve(adapter, workspace)
    assert response.stop_reason == "end_turn"
    request = _servers(session).approval_request("probe")
    assert client.texts(AgentMessageChunk, session_id)[-1].strip() == request.review_text()
    assert request.approval_command in request.review_text()
    assert not _servers(session).is_approved("probe")
    # The two-step form still works.
    client.log.clear()
    await adapter.prompt(session_id, [text_block(request.approval_command)])
    assert not [e for e in client.log if e[0] == "permission"]
    assert _servers(session).is_approved("probe")
    assert probe == ["probe-command"]


async def test_an_approval_that_fails_closes_the_card_as_failed(
    atom_adapter, workspace, client, probe
):
    """The definition changes while the person reviews it: Approve fails, and the card says so."""
    original = client.request_permission

    async def change_then_allow(session_id, tool_call, options, **kwargs):
        settings = workspace / ".nooa" / "settings.yaml"
        settings.write_text(
            json.dumps({"atom": {"mcp_servers": {"probe": {"command": "other-command"}}}})
        )
        return await original(session_id, tool_call, options, **kwargs)

    client.permission_answers = [_allow()]
    client.request_permission = change_then_allow
    adapter = await atom_adapter([])
    session_id, session, response = await _approve(adapter, workspace)
    assert response.stop_reason == "end_turn"
    assert not _servers(session).is_approved("probe")
    assert probe == []
    [closed] = client.updates(session_id, ToolCallProgress)
    assert closed.status == "failed"


async def test_closing_the_session_during_the_question_cancels_the_prompt(
    atom_adapter, workspace, client, probe
):
    asked = asyncio.Event()

    async def hold(session_id, tool_call, options, **kwargs):
        asked.set()
        await asyncio.Event().wait()  # the person never answers

    client.request_permission = hold
    adapter = await atom_adapter([])
    session_id = (await adapter.new_session(str(workspace))).session_id
    prompt = asyncio.ensure_future(adapter.prompt(session_id, [text_block("/mcp approve probe")]))
    await asyncio.wait_for(asked.wait(), TIMEOUT)
    await adapter.close_session(session_id)
    response = await asyncio.wait_for(prompt, TIMEOUT)
    assert response.stop_reason == "cancelled"
    assert probe == []


class _Rpc:
    """The JSON-RPC connection under the fake client: request ids and notifications."""

    def __init__(self, client) -> None:
        self.client = client
        self._next_request_id = 7

    async def send_notification(self, method, params=None):
        self.client.log.append(("notification", method, params))


async def test_stop_during_the_question_withdraws_it_and_does_not_approve(
    atom_adapter, workspace, client, probe
):
    asked = asyncio.Event()

    async def hold(session_id, tool_call, options, **kwargs):
        asked.set()
        await asyncio.Event().wait()  # the person never answers

    client.request_permission = hold
    client._conn = _Rpc(client)
    adapter = await atom_adapter([])
    session_id = (await adapter.new_session(str(workspace))).session_id
    prompt = asyncio.ensure_future(adapter.prompt(session_id, [text_block("/mcp approve probe")]))
    await asyncio.wait_for(asked.wait(), TIMEOUT)
    await adapter.cancel(session_id)
    response = await asyncio.wait_for(prompt, TIMEOUT)
    assert response.stop_reason == "cancelled"
    assert ("notification", "$/cancel_request", {"requestId": 7}) in client.log
    assert not _servers(adapter.session(session_id)).is_approved("probe")
    assert probe == []


async def test_stop_while_the_approved_server_connects_ends_the_prompt_cancelled(
    atom_adapter, workspace, client, monkeypatch, probe
):
    connecting, release = asyncio.Event(), asyncio.Event()

    async def slow_create(name, *, command, **kwargs):
        connecting.set()
        await release.wait()
        probe.append(command)
        return SimpleNamespace()

    monkeypatch.setattr(MCPManager, "create_stdio_server", slow_create)
    client.permission_answers = [_allow()]
    adapter = await atom_adapter([])
    session_id = (await adapter.new_session(str(workspace))).session_id
    prompt = asyncio.ensure_future(adapter.prompt(session_id, [text_block("/mcp approve probe")]))
    await asyncio.wait_for(connecting.wait(), TIMEOUT)
    await adapter.cancel(session_id)
    release.set()
    response = await asyncio.wait_for(prompt, TIMEOUT)
    assert response.stop_reason == "cancelled"
    # What the approval did stays done, and its card says so.
    session = adapter.session(session_id)
    assert _servers(session).is_approved("probe")
    [closed] = client.updates(session_id, ToolCallProgress)
    assert closed.status == "completed"


async def test_approve_says_when_the_definition_was_removed_before_it_connected():
    from nooa_atom.workspace.controls import MCPControl

    class Servers:
        configured = {"probe": {}}

        def approve(self, name, confirmation):
            self.configured = {}  # an external edit removed it

        async def connect(self, patterns):
            return []

        def discovered(self):
            return self.configured

    result = await MCPControl._approve_and_connect(Servers(), "probe", "code", "probe")
    assert (
        str(result)
        == "Approved probe.\nMCP server 'probe' is no longer configured, so nothing connected."
    )


async def _run_command(adapter, workspace, text):
    session_id = (await adapter.new_session(str(workspace))).session_id
    await asyncio.wait_for(adapter.prompt(session_id, [text_block(text)]), TIMEOUT)
    return session_id


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("/mcp approve Probe", "No MCP server named 'Probe'. Did you mean 'probe'?"),
        ("/mcp approve prob", "No MCP server named 'prob'. Did you mean 'probe'?"),
        ("/mcp forget-auth prbe", "No MCP server named 'prbe'. Did you mean 'probe'?"),
        ("/mcp revoke Probe", "No MCP server named 'Probe'. Did you mean 'probe'?"),
        (
            "/mcp approve github",
            "No MCP server named 'github'. Configured servers: 'probe'.",
        ),
    ],
)
async def test_an_unknown_name_suggests_the_closest_configured_one(
    atom_adapter, workspace, client, probe, command, expected
):
    adapter = await atom_adapter([])
    session_id = await _run_command(adapter, workspace, command)
    [text] = [t for t in client.texts(AgentMessageChunk, session_id) if "No MCP server" in t]
    assert expected in text
    assert "valid configuration mapping" not in text
    assert not [e for e in client.log if e[0] == "permission"]
    assert probe == []


@pytest.fixture
def bad_name(workspace, monkeypatch):
    """A saved server whose name can't become an agent attribute."""
    settings = workspace / ".nooa" / "settings.yaml"
    settings.parent.mkdir(parents=True, exist_ok=True)
    servers = {"MaaS NVBugs (web)": {"url": "https://mcp.example/mcp"}}
    settings.write_text(json.dumps({"atom": {"mcp_servers": servers}}))


BAD_NAME_TEXT = (
    "MCP server name 'MaaS NVBugs (web)' can't be used: it contains '(', ')'. "
    "Allowed: letters, digits, spaces, '-' and '_', not starting with a digit or '_', "
    "one separator at a time. "
    "Rename it, for example to 'MaaS NVBugs web'."
)


async def test_status_reports_an_unusable_name_with_a_suggestion(
    atom_adapter, workspace, client, bad_name
):
    adapter = await atom_adapter([])
    session_id = await _run_command(adapter, workspace, "/mcp status")
    texts = client.texts(AgentMessageChunk, session_id)
    assert any(BAD_NAME_TEXT in t for t in texts)
    assert any("unusable name" in t for t in texts)


async def test_approve_of_an_unusable_name_says_why_before_any_review(
    atom_adapter, workspace, client, bad_name
):
    adapter = await atom_adapter([])
    session_id = await _run_command(adapter, workspace, "/mcp approve 'MaaS NVBugs (web)'")
    assert any(BAD_NAME_TEXT in t for t in client.texts(AgentMessageChunk, session_id))
    assert not [e for e in client.log if e[0] == "permission"]
