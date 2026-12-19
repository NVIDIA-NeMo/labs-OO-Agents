# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCP (Model Context Protocol) tool integration for NVIDIA OO Agents.

This package provides tools for connecting to MCP servers and using their tools
as agent capabilities.
"""

from .auth import (
    AuthorizedHTTPClient,
    BrowserSignIn,
    DiscoveringOAuthClientProvider,
    FileTokenStorage,
    PastedSignIn,
    SignInRequired,
    oauth_provider,
)
from .client import (
    MCPBaseClient,
    MCPSSEClient,
    MCPStdioClient,
    MCPStreamableHTTPClient,
    create_mcp_client,
)
from .tool import (
    MCPManager,
    MCPTool,
    MCPToolError,
    MCPToolSpec,
    close_tool,
    forget_tool,
    release_tool,
)

__all__ = [
    # Client
    "MCPBaseClient",
    "MCPSSEClient",
    "MCPStdioClient",
    "MCPStreamableHTTPClient",
    "create_mcp_client",
    # OAuth (the MCP SDK's OAuthClientProvider)
    "AuthorizedHTTPClient",
    "BrowserSignIn",
    "DiscoveringOAuthClientProvider",
    "FileTokenStorage",
    "PastedSignIn",
    "SignInRequired",
    "oauth_provider",
    # Tool
    "MCPTool",
    "MCPToolError",
    "MCPManager",
    "MCPToolSpec",
    "close_tool",
    "forget_tool",
    "release_tool",
]
