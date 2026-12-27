# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCP sign-in through the MCP SDK's ``OAuthClientProvider``: now ``nooa.mcp.auth``.

Atom's imports keep working through these re-exports; the code lives in core.
"""

from __future__ import annotations

import httpx2
from mcp.shared.exceptions import MCPError

from nooa.mcp.auth import (
    _PAGE,
    _REQUEST_HEAD_SECONDS,
    DEFAULT_REDIRECT_URI,
    SIGN_IN_TIMEOUT_SECONDS,
    AuthorizedHTTPClient,
    BrowserSignIn,
    DiscoveringOAuthClientProvider,
    FileTokenStorage,
    LoopbackCallback,
    PastedSignIn,
    RefreshMetadataAbsent,
    SignInRequired,
    SignInTimeoutError,
    _AuthorizedSession,
    _OpenSession,
    _ThreadSafeEvent,
    oauth_provider,
    same_state,
    strict_resource_check,
    token_file,
)

__all__ = [
    "DEFAULT_REDIRECT_URI",
    "SIGN_IN_TIMEOUT_SECONDS",
    "_PAGE",
    "_REQUEST_HEAD_SECONDS",
    "AuthorizedHTTPClient",
    "BrowserSignIn",
    "DiscoveringOAuthClientProvider",
    "FileTokenStorage",
    "LoopbackCallback",
    "MCPError",
    "PastedSignIn",
    "RefreshMetadataAbsent",
    "SignInRequired",
    "SignInTimeoutError",
    "_AuthorizedSession",
    "_OpenSession",
    "_ThreadSafeEvent",
    "httpx2",
    "oauth_provider",
    "same_state",
    "strict_resource_check",
    "token_file",
]
