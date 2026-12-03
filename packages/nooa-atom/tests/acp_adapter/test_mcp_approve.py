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
