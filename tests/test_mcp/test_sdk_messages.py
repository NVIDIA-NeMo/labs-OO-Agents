# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MCP SDK's own error messages that ``MCPTool`` recognizes are still the installed SDK's.

``nooa.mcp.tool`` tells the SDK's errors from a server's answers by their whole message. A new
SDK that words one differently would make a lost reply read as the server's answer (and keep a
broken session), so each pattern must match a message the installed SDK's source makes.
"""

from __future__ import annotations

import ast
from importlib.metadata import version
from pathlib import Path

import mcp
import mcp_types
import pytest

from nooa.mcp.tool import _SDK_REPLY_LOST, _SDK_SESSION_UNKNOWN, _TIMEOUT_MESSAGES


def _render(node: ast.expr) -> str | None:
    """A string literal as the SDK makes it, with each f-string field as a sample value."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append(str(value.value))
            else:
                assert isinstance(value, ast.FormattedValue)
                parts.append("'x'" if value.conversion == ord("r") else "x")
        return "".join(parts)
    return None


def _sdk_messages() -> set[str]:
    messages: set[str] = set()
    for package in (mcp, mcp_types):
        for path in Path(package.__file__).parent.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.expr) and (text := _render(node)) is not None:
                    messages.add(text)
    return messages


_MESSAGES = _sdk_messages()


def test_the_sdk_is_the_minor_version_the_patterns_were_taken_from():
    # pyproject pins mcp to 2.3.x; a bump must come with a look at these patterns.
    assert version("mcp").startswith("2.3.")


@pytest.mark.parametrize(
    "pattern", [pattern for _code, pattern in _SDK_REPLY_LOST], ids=lambda p: p.pattern
)
def test_each_reply_lost_pattern_matches_a_message_the_sdk_makes(pattern):
    assert any(pattern.fullmatch(text) for text in _MESSAGES), pattern.pattern


def test_the_session_unknown_message_is_the_sdks():
    assert _SDK_SESSION_UNKNOWN[1] in _MESSAGES


def test_the_timeout_pattern_matches_the_sdks_timeout_message():
    found = [text for text in _MESSAGES if _TIMEOUT_MESSAGES.fullmatch(text)]
    assert "Request 'x' timed out" in found, found


async def test_the_sdks_session_still_has_the_private_state_the_unsent_check_reads():
    # ``_patch_send`` reads ``session._dispatcher._closed``: renamed, the check would turn off
    # silently, and calls to a session whose connection is gone would say "may have run".
    import anyio
    from mcp import ClientSession

    write, read = anyio.create_memory_object_stream(1)
    other_write, other_read = anyio.create_memory_object_stream(1)
    async with read, write, other_read, other_write:
        session = ClientSession(read, other_write)
        assert session._dispatcher._closed is False


def test_the_sdk_says_connection_closed_with_the_write_error_as_its_context():
    # ``_patch_send`` takes "Connection closed" for an unsent request only with a closed or
    # broken stream as its context, which the SDK sets only where the request's write fails.
    import inspect

    from mcp.shared.jsonrpc_dispatcher import JSONRPCDispatcher

    source = inspect.getsource(JSONRPCDispatcher.send_raw_request)
    write = source.index("await self._write(msg")
    handler = source.index("except (anyio.BrokenResourceError, anyio.ClosedResourceError):", write)
    assert 'raise MCPError(code=CONNECTION_CLOSED, message="Connection closed")' in source[handler:]
