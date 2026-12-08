# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MCP skills raise the SDK's error type, with the SDK's request-timeout code."""

import pytest
from mcp.shared.exceptions import MCPError
from mcp.types import REQUEST_TIMEOUT
from nooa_atom.skills import mcp_auth, mcp_servers

from nooa.mcp.tool import _classify, _Failure


def test_both_mcp_skill_modules_agree_on_the_error_class():
    assert mcp_servers.MCPError is mcp_auth.MCPError is MCPError


async def test_the_sign_in_response_timeout_is_the_sdks_request_timeout():
    """The timeout nooa-atom enforces itself reads like the SDK's own: the tool retires the session."""

    class _Budget:
        def expired(self) -> bool:
            return True

    class _SignIn:
        def response_budget(self, seconds):
            class _Scope:
                async def __aenter__(self):
                    return _Budget()

                async def __aexit__(self, *exc):
                    raise TimeoutError

            return _Scope()

    session = mcp_auth._AuthorizedSession.__new__(mcp_auth._AuthorizedSession)
    session._signin = _SignIn()
    session._response_seconds = 7.0
    with pytest.raises(MCPError) as raised:
        await session.send_request(object(), object())
    assert raised.value.error.code == REQUEST_TIMEOUT
    assert "Timed out waiting for an MCP response after 7 seconds" in str(raised.value)
    assert _classify(raised.value) is _Failure.MAY_HAVE_RUN
