# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCPServers: the MCP servers an Atom agent can connect to.

Held by the ``SkillManager``; the model reaches MCP servers through
``self.skills``. A server is *configured* (``.mcp.json``, the shared
``atom.mcp_servers`` block in settings.yaml, or registered in memory),
*connected* (its tools are known and ``self.<server>`` is set on the agent)
and *active* (listed as active in the ``<skills>`` block).

Configuration is discovery, not trust. Before any transport is created the
person must approve the fingerprint of the complete effective definition
with ``/mcp approve <name> <code>``; the agent cannot. Any change to the
URL, command, arguments, headers, environment or OAuth settings needs a new
approval. ``${VAR}`` placeholders are resolved from the host environment
only after the fingerprint matches.

HTTP servers that need OAuth sign in through the MCP SDK's provider
(``mcp_auth``). When a sign-in is needed, ``connect`` raises
``MCPSignInRequired`` with the link; the connection waits in the background
until the person pastes the address the browser ended on
(``/mcp auth <name> <address>``, which calls ``complete_sign_in``). Tokens
are stored per user, so later connections need no sign-in.

A host whose client opens links on this machine (ACP URL elicitation)
installs ``set_url_sign_in(handler)``. Every sign-in is then told to
``handler(name, url, paste)`` (the client shows the link; ``paste``: as
``MCPSignInRequired.paste``) and
``MCPSignInRequired.via_url`` is set so callers show a short line instead of
the paste instructions. A server without a configured ``oauth_client_id`` or
``oauth_redirect_uri`` signs in through a one-off loopback listener
(``mcp_auth.LoopbackCallback``, redirect ``http://127.0.0.1:<port>/callback``)
that catches the browser's return; for the others, or if the listener cannot
bind, ``MCPSignInRequired.paste`` is set and the pasted address finishes it.
``wait_sign_in`` waits for a sign-in and ``cancel_sign_in`` stops it.
"""

from __future__ import annotations

import asyncio
import copy
import fnmatch
import inspect
import json
import keyword
import logging
import os
import re
import textwrap
import weakref
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlsplit

import httpx2
from mcp.client.auth.exceptions import OAuthFlowError
from mcp.shared.exceptions import MCPError

from nooa.agentdoc import spec
from nooa.mcp import MCPManager, forget_tool, release_tool
from nooa.mcp.tool import tool_retired
from nooa.setup_log import setup_event
from nooa_atom.skills.mcp_auth import (
    DEFAULT_REDIRECT_URI,
    AuthorizedHTTPClient,
    FileTokenStorage,
    LoopbackCallback,
    PastedSignIn,
    SignInTimeoutError,
    oauth_provider,
    same_state,
)
from nooa_atom.workspace.mcp_approval import (
    MCPApprovalRequest,
    MCPApprovalRequired,
    MCPApprovalStore,
    _safe_display,
    build_approval_request,
    redact_approved_environment,
    resolve_approved_environment,
)

logger = logging.getLogger(__name__)

_ALLOWED_CONNECT_KWARGS = {"tool_call_timeout"}

State = Literal["available", "active", "connected", "needs-auth", "failed"]


def _file_state(path: Path) -> tuple[int, int, int] | None:
    """What tells a changed file from an unchanged one: inode, mtime, size."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_ino, stat.st_mtime_ns, stat.st_size)


def attr_name(name: str) -> str:
    """The agent attribute of a server: hyphens and spaces become underscores."""
    return name.replace("-", "_").replace(" ", "_")


ALLOWED_NAME_TEXT = (
    "letters, digits, spaces, '-' and '_', not starting with a digit or '_', "
    "one separator at a time"
)


def name_problem(name: str) -> str | None:
    """Why ``name`` cannot become ``self.<attr>``, in plain words (``None``: it can)."""
    attr = attr_name(name)
    if (
        attr.isidentifier()
        and not keyword.iskeyword(attr)
        and not attr.startswith("_")
        and "__" not in attr
    ):
        return None
    bad = sorted({ch for ch in name if not (ch.isalnum() or ch in " -_")})
    if bad:
        return "it contains " + ", ".join(repr(ch) for ch in bad)
    if not name or name[0].isdigit() or attr.startswith("_"):
        return "it starts with a digit or '_'"
    if "__" in attr:
        # Tool-calling hosts name a tool mcp__<server>__<tool>: it must read one way.
        return "it has two of ' ', '-' and '_' in a row"
    return "it is a reserved word"


def suggest_name(name: str) -> str:
    """A usable server name close to ``name``: other characters become spaces."""
    safe = re.sub(r"[^0-9A-Za-z _-]+", " ", name)
    # One separator at a time: "a  b", "a--b" and "a _b" all mean self.a__b.
    safe = re.sub(r"[ _-]{2,}", lambda run: " " if " " in run.group() else run.group()[0], safe)
    safe = safe.strip(" -_")
    if not safe:
        return "mcp-server"
    if safe[0].isdigit():
        safe = "mcp " + safe
    if keyword.iskeyword(attr_name(safe)):
        safe += " server"
    return safe


def name_problem_text(name: str) -> str | None:
    """The person-facing note for an unusable server name, with a suggested one."""
    problem = name_problem(name)
    if problem is None:
        return None
    return (
        f"MCP server name {_safe_display(name)!r} can't be used: {problem}. "
        f"Allowed: {ALLOWED_NAME_TEXT}. Rename it, for example to {suggest_name(name)!r}."
    )


def tool_names(tool: Any) -> list[str]:
    """The tool methods of a connected server's tool object."""
    return sorted(getattr(type(tool), "_tool_method_names", ()) or ())


class MCPSignInRequired(RuntimeError):
    """A server needs the person to sign in; ``url`` is the sign-in link.

    ``via_url``: the host's client was handed the link (URL elicitation).
    ``paste``: no loopback listener catches the redirect (a server with a
    fixed client id or redirect address), so the person pastes the address.
    """

    def __init__(self, name: str, url: str, *, via_url: bool = False, paste: bool = False) -> None:
        self.name = name
        self.url = url
        self.via_url = via_url
        self.paste = paste
        if via_url:
            # The client shows the link (and, for a form, the address box) itself.
            text = f"MCP server {name!r} needs a sign-in."
        else:
            text = paste_sign_in_text(name, url, paste)
        super().__init__(text)


# The line every sign-in prompt ends with: a pasted address finishes the sign-in.
PASTE_HINT = "If the page doesn't load after you sign in, copy its address and paste it here."
# The same without a listener (``MCPSignInRequired.paste``): only the paste finishes it.
PASTE_REQUIRED_HINT = "After you sign in, copy the address the browser ended on and paste it here."


def paste_hint(paste: bool) -> str:
    """The paste line of a sign-in prompt; ``paste``: nothing catches the browser's return."""
    return PASTE_REQUIRED_HINT if paste else PASTE_HINT


def paste_sign_in_text(name: str, url: str, paste: bool = False) -> str:
    """The instructions for a sign-in the person finishes by pasting the address.

    The pasted address alone finishes it (``MCPServers.pasted_sign_in``);
    ``/mcp auth NAME ADDRESS`` still works too.
    """
    return (
        f"MCP server {name!r} needs a sign-in. Open this link and sign in. {paste_hint(paste)}"
        f"\n\nSign-in link:\n{url}"
    )


def _redacted_failure(exc: BaseException) -> str:
    """``exc`` as exception types and HTTP status codes only, never its text."""
    parts: list[str] = []
    pending: list[BaseException] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
            continue
        if isinstance(current, httpx2.HTTPStatusError):
            parts.append(f"HTTP {current.response.status_code}")
        else:
            parts.append(type(current).__name__)
        for linked in (current.__cause__, current.__context__):
            if linked is not None:
                pending.append(linked)
    return ", ".join(dict.fromkeys(parts)) or type(exc).__name__


def pasted_callback(text: str) -> tuple[str, str] | None:
    """``(code, state)`` when ``text`` is only a redirect address carrying both, else ``None``."""
    value = text.strip()
    if not value or any(ch.isspace() for ch in value):
        return None
    try:
        parts = urlsplit(value)
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return None
    query = parse_qs(parts.query)
    code = query.get("code", [""])[0]
    state = query.get("state", [""])[0]
    if not code or not state:
        return None
    return code, state


_OAUTH_STATUS = re.compile(r"\((\d{3})\)|Registration failed: (\d{3})\b|\bHTTP (\d{3})\b")
_OAUTH_ERROR_CODE = re.compile(r"[\x20-\x21\x23-\x5b\x5d-\x7e]{1,64}")  # RFC 6749 §5.2
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_OAUTH_DESCRIPTION_LIMIT = 300


def _oauth_error_body(message: str) -> dict[str, Any] | None:
    """The JSON object that ends ``message`` (an SDK error's quoted response body), else ``None``."""
    decoder = json.JSONDecoder()
    text = message.rstrip()
    start = text.find("{")
    while start != -1:
        try:
            body, end = decoder.raw_decode(text, start)
        except ValueError:
            pass
        else:
            if end == len(text) and isinstance(body, dict):
                return body
        start = text.find("{", start + 1)
    return None


def _oauth_failure(exc: OAuthFlowError) -> str:
    """``exc``'s type, HTTP status and RFC 6749 §5.2 ``error``/``error_description`` only.

    The SDK quotes the whole response body in the message; a body can carry
    tokens, so nothing else from it is shown, and a non-JSON body adds nothing.
    """
    message = str(exc)
    text = type(exc).__name__
    status = _OAUTH_STATUS.search(message)
    if status is not None:
        text += f" (HTTP status {next(group for group in status.groups() if group)})"
    body = _oauth_error_body(message)
    if body is None:
        return text
    details: list[str] = []
    code = body.get("error")
    if isinstance(code, str) and _OAUTH_ERROR_CODE.fullmatch(code):
        details.append(code)
    description = body.get("error_description")
    if isinstance(description, str):
        description = _CONTROL_CHARS.sub(" ", description).strip()
        if len(description) > _OAUTH_DESCRIPTION_LIMIT:
            description = description[: _OAUTH_DESCRIPTION_LIMIT - 3].rstrip() + "..."
        if description:
            details.append(description)
    return ": ".join([text, *details])


def _connection_error(
    request: MCPApprovalRequest, error: BaseException, environment: dict[str, str]
) -> str:
    """Show transport/auth leaf types/codes, never their potentially secret messages.

    OAuth errors add their HTTP status and the server's RFC 6749 §5.2 ``error``
    and ``error_description`` (``_oauth_failure``): why the sign-in failed.
    """
    if not isinstance(
        error,
        BaseExceptionGroup | httpx2.HTTPError | MCPError | SignInTimeoutError | OAuthFlowError,
    ):
        return redact_approved_environment(request, error, environment)
    leaves: list[str] = []

    def visit(exc: BaseException) -> None:
        if isinstance(exc, BaseExceptionGroup):
            for child in exc.exceptions:
                visit(child)
            return
        if isinstance(exc, OAuthFlowError):
            leaves.append(_oauth_failure(exc))
            return
        name = type(exc).__name__
        code = getattr(getattr(exc, "error", None), "code", None)
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if isinstance(code, int):
            name += f" (MCP code {code})"
        if isinstance(status, int):
            name += f" (HTTP status {status})"
        leaves.append(name)

    visit(error)
    return "Connection failed: " + ", ".join(dict.fromkeys(leaves))


def _forgotten_while_connecting(name: str) -> RuntimeError:
    """What ``connect`` raises when ``forget_auth`` stopped its connection meanwhile."""
    return RuntimeError(
        f"MCP server {name!r} did not connect: its sign-in was forgotten (forget_auth) while it "
        "connected; connect again for a fresh sign-in"
    )


class _PendingSignIn:
    def __init__(self, signin: PastedSignIn, task: asyncio.Task[Any], activate: bool) -> None:
        self.signin = signin
        self.task = task
        self.activate = activate
        self.stopped = False
        self.url: str | None = None


class MCPServers:
    """Configured MCP servers: approval, connection, sign-in and activation."""

    def __init__(
        self,
        mcp_file: Path | None = None,
        servers: dict[str, dict[str, Any]] | None = None,
        approval_path: Path | None = None,
        watch_settings: bool = False,
        project_dir: Path | None = None,
        token_path: Path | None = None,
    ) -> None:
        """Initialize with the configuration sources.

        Args:
            mcp_file: Path to a VS Code / Claude-style ``.mcp.json``.
            servers: Inline definitions (``atom.mcp_servers`` in settings.yaml).
            approval_path: The user approval store (tests override it).
            watch_settings: Reload the layered settings before lifecycle
                commands, so servers added to settings.yaml while the host
                runs are seen.
            project_dir: The workspace's ``.nooa`` directory.
            token_path: The OAuth token file (tests override it).
        """
        self.mcp_file = mcp_file
        self.project_dir = project_dir
        self.agent: Any = None
        self._notify: Callable[[str], None] | None = None
        self._servers: dict[str, dict[str, Any]] = copy.deepcopy(servers or {})
        self._watch_settings = watch_settings
        self._settings_server_names = set(self._servers)
        self._registered_server_names: set[str] = set()
        self._approval_store = MCPApprovalStore(approval_path)
        self._token_path = token_path
        self._discovered_cache: tuple[tuple[Any, ...], list[str]] | None = None
        self._connected: dict[str, Any] = {}
        # Connected servers this view was given by its parent and must not close.
        self._borrowed: set[str] = set()
        # The approved definition each connected tool was opened with.
        self._connected_requests: dict[str, MCPApprovalRequest] = {}
        self._activated: set[str] = set()
        self._connecting: set[str] = set()
        self._signins: dict[str, _PendingSignIn] = {}
        self._opening: dict[str, _PendingSignIn] = {}
        self._forgetting: set[str] = set()
        self._forgetting_urls: set[str] = set()
        # Ownership outlives attachment/settings changes: stale alias tools may
        # still have active requests and must be drained by actual cache URL.
        self._oauth_clients: dict[AuthorizedHTTPClient, tuple[str, str]] = {}
        # The views of this one's tree (``share_from``), itself included, shared by all of them.
        self._views: weakref.WeakSet[MCPServers] = weakref.WeakSet([self])
        self._errors: dict[str, str] = {}
        # Host trust for this object only: server name -> the fingerprint of the
        # one definition the host approved (``_trust``). Never saved anywhere.
        self._trusted: dict[str, str] = {}
        # Granted names whose saved same-named entry was already reported as ignored.
        self._grant_overrides_warned: set[str] = set()
        # Told (name, link, paste) of a sign-in its client opens (set_url_sign_in).
        self._url_sign_in: Callable[[str, str, bool], None] | None = None
        # Servers whose sign-in a pasted address finished (pasted_sign_in).
        self._pasted_names: set[str] = set()
        # Unusable server names already told about (refresh_settings).
        self._told_name_problems: set[str] = set()

    def bind(self, agent: Any, notify: Callable[[str], None] | None = None) -> None:
        """Set the agent that gets ``self.<server>``, and where notices for it go."""
        self.agent = agent
        self._notify = notify

    def set_url_sign_in(self, handler: Callable[[str, str, bool], None] | None) -> None:
        """Hand sign-ins to the host's client: ``handler(name, url, paste)`` (``None``: paste).

        ``paste``: no live loopback listener catches the browser's return, so
        the person pastes the address it ended on.

        Every sign-in uses it; ``handler`` is called before ``connect`` raises
        ``MCPSignInRequired(via_url=True)``. Only servers without
        ``oauth_client_id`` and ``oauth_redirect_uri`` get the loopback
        listener; for the others the pasted address finishes the sign-in.
        The host follows the sign-in with ``wait_sign_in`` and stops it with
        ``cancel_sign_in``.
        """
        self._url_sign_in = handler

    def config_path(self) -> Path:
        """The workspace settings.yaml where servers are saved."""
        from nooa.paths import get_project_dir
        from nooa_atom.workspace.settings import SETTINGS_FILENAME

        if self.project_dir:
            return self.project_dir / SETTINGS_FILENAME
        return get_project_dir(SETTINGS_FILENAME)

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def refresh_settings(self) -> list[str]:
        """Reload inline definitions from the layered settings; return their names.

        Servers whose saved definition was removed or changed are
        disconnected. In-memory registrations stay until the settings hold
        the same name. Does nothing unless ``watch_settings`` was set.
        """
        if not self._watch_settings:
            return []

        from nooa_atom.workspace.settings import (
            SETTINGS_SECTION,
            copy_coding_settings,
            load_settings_layers,
        )

        copy_coding_settings(self.project_dir)
        data = load_settings_layers(self.project_dir)
        atom = data.get(SETTINGS_SECTION, {})
        raw_servers = atom.get("mcp_servers", {}) if isinstance(atom, dict) else {}
        if raw_servers is None:
            raw_servers = {}
        if not isinstance(raw_servers, dict):
            raise ValueError("atom.mcp_servers must be a mapping")

        fresh: dict[str, dict[str, Any]] = {}
        for name, definition in raw_servers.items():
            if not isinstance(name, str) or not isinstance(definition, dict):
                raise ValueError("each atom.mcp_servers entry must map a name to a mapping")
            fresh[name] = copy.deepcopy(definition)
        # A server the host registered and trusts (a Gym grant) keeps its
        # definition: a same-named saved entry must not replace it.
        for name in sorted(self._registered_server_names & set(self._trusted) & set(fresh)):
            if name not in self._grant_overrides_warned:
                self._grant_overrides_warned.add(name)
                logger.warning(
                    "Ignoring the saved definition of MCP server %r: the host granted that name",
                    name,
                )
            del fresh[name]

        removed = self._settings_server_names - set(fresh)
        changed = {
            name
            for name, definition in fresh.items()
            if name in self._servers and self._servers[name] != definition
        }
        for name in sorted((removed | changed) & set(self._connected)):
            self._detach(name)
        for name in removed:
            if name not in self._registered_server_names:
                self._servers.pop(name, None)
        self._servers.update(fresh)
        # A definition first registered in memory becomes settings-owned as
        # soon as the saved settings contain it.
        self._registered_server_names.difference_update(fresh)
        self._settings_server_names = set(fresh)
        for name in sorted(fresh):
            text = name_problem_text(name)
            told = self._told_name_problems
            if text is not None and name not in told and self._notify is not None:
                told.add(name)
                self._tell(text)
        return sorted(fresh)

    def name_problems(self) -> dict[str, str]:
        """Each configured server whose name can't be used, with the note why."""
        problems: dict[str, str] = {}
        for name in self.discovered():
            text = name_problem_text(name)
            if text is not None:
                problems[name] = text
        return problems

    def adopt(self, name: str, definition: dict[str, Any]) -> None:
        """Use ``definition`` for ``name`` as saved, without treating it as a change."""
        self._servers[name] = copy.deepcopy(definition)

    def discovered(self) -> list[str]:
        """All configured server names (``.mcp.json``, settings, registered).

        The ``<skills>`` block reads this every turn, so the answer is kept
        until the config file or the inline definitions change.
        """
        key = (
            _file_state(self.mcp_file or Path(".mcp.json")),
            json.dumps(self._servers, sort_keys=True, default=str),
        )
        if self._discovered_cache is None or self._discovered_cache[0] != key:
            names = sorted(MCPManager.list_servers(self.mcp_file, servers=self._servers))
            self._discovered_cache = (key, names)
        return list(self._discovered_cache[1])

    def register(
        self,
        name: str,
        *,
        url: str | None = None,
        command: str | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        transport: Literal["stdio", "sse", "streamable-http"] | None = None,
        headers: dict[str, str] | None = None,
        oauth_client_id: str | None = None,
        oauth_redirect_uri: str | None = None,
        oauth_scope: str | None = None,
    ) -> None:
        """Add an in-memory server definition (not saved; still needs approval)."""
        if name in self._connected or name in self._connecting or name in self._signins:
            raise RuntimeError(f"Disconnect MCP server {name!r} before changing its configuration")
        entry = {
            key: value
            for key, value in (
                ("url", url),
                ("command", command),
                ("args", args),
                ("env", env),
                ("transport", transport),
                ("headers", headers),
                ("oauth_client_id", oauth_client_id),
                ("oauth_redirect_uri", oauth_redirect_uri),
                ("oauth_scope", oauth_scope),
            )
            if value is not None
        }
        self._servers[name] = copy.deepcopy(entry)
        self._registered_server_names.add(name)

    # ------------------------------------------------------------------
    # Approval
    # ------------------------------------------------------------------

    def _approval_scope(self) -> str:
        return str((self.project_dir or Path.cwd()).resolve())

    def approval_request(self, name: str) -> MCPApprovalRequest:
        """The review material for the current definition of ``name``."""
        return build_approval_request(
            name, mcp_file=self.mcp_file, servers=self._servers, scope=self._approval_scope()
        )

    def is_approved(self, name: str) -> bool:
        return self._is_approved(self.approval_request(name))

    def _is_approved(self, request: MCPApprovalRequest) -> bool:
        """The person approved this exact definition, or the host trusts it for this session."""
        if self._trusted.get(request.server_name) == request.fingerprint:
            return True
        return self._approval_store.is_approved(request)

    def _trust(self, name: str) -> MCPApprovalRequest:
        """Host only: approve the current definition of ``name`` for this object's lifetime.

        For hosts that grant servers themselves (the Gym harness). Nothing is
        written to the user's approval store; the trust ends with this object
        and binds the current fingerprint, so a changed definition is not
        trusted. A trusted HTTP server connects with its headers only, without
        OAuth, so no sign-in starts and no token file is written for it.
        """
        request = self.approval_request(name)
        self._trusted[name] = request.fingerprint
        return request

    def _is_trusted(self, name: str, request: MCPApprovalRequest) -> bool:
        return self._trusted.get(name) == request.fingerprint

    def approve(self, name: str, confirmation: str) -> MCPApprovalRequest:
        """Approve the current definition; the code comes from its review text."""
        request = self.approval_request(name)
        if not request.accepts_confirmation(confirmation):
            raise ValueError(
                "Approval code does not match the current MCP configuration. "
                "Run `/mcp approve " + name + "` to review it again."
            )
        self._approval_store.approve(request)
        return request

    def revoke(self, name: str) -> bool:
        """Revoke ``name`` in this workspace only; other workspaces keep theirs."""
        try:
            fingerprint: str | None = self.approval_request(name).fingerprint
        except ValueError:
            fingerprint = None  # an invalid config; its scope still matches
        trusted = self._trusted.pop(name, None) is not None
        return (
            self._approval_store.revoke_server(
                name, scope=self._approval_scope(), fingerprint=fingerprint
            )
            or trusted
        )

    def _approved_config(
        self, name: str
    ) -> tuple[MCPApprovalRequest, dict[str, Any], dict[str, str]]:
        """The approved definition with its placeholders resolved, and the values used."""
        request = self.approval_request(name)
        if not self._is_approved(request):
            raise MCPApprovalRequired(request)
        environment = {
            variable: value
            for variable in request.variables
            if (value := os.environ.get(variable)) is not None
        }
        config = resolve_approved_environment(request, environment)
        config["transport"] = request.transport
        return request, config, environment

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def _forget_retired(self) -> None:
        """Detach servers whose tool another view sharing it has finished.

        A shared server is one tool object in the parent and in its child views. When the
        parent disconnects it, or a child forgets its sign-in (``forget_auth``), the tool
        refuses every call, so no view may list it as connected, and ``connect`` must be able
        to open it again (with a fresh sign-in after a forget).
        """
        for name in [n for n, tool in self._connected.items() if tool_retired(tool)]:
            self._detach(name)

    def connected(self) -> list[str]:
        """Connected server names (active or not). Takes no arguments: connected()."""
        self._forget_retired()
        return sorted(self._connected)

    def activated(self) -> list[str]:
        """Active server names."""
        self._forget_retired()
        return sorted(self._activated)

    def state(self, name: str) -> State:
        """State of the server ``name``, e.g. state("github") -> "active"."""
        self._forget_retired()
        if name in self._activated:
            return "active"
        if name in self._connected:
            return "connected"
        if name in self._signins:
            return "needs-auth"
        if name in self._errors:
            return "failed"
        return "available"

    def error(self, name: str) -> str | None:
        """Why the last connection of ``name`` failed, if it did."""
        return self._errors.get(name)

    def sign_in_url(self, name: str) -> str | None:
        """The link of a sign-in waiting for the person, if any."""
        pending = self._signins.get(name)
        return pending.signin.url if pending is not None else None

    def tool(self, name: str) -> Any:
        """The connected tool object of the server ``name``, or ``None``.

        The same object is ``self.<server>`` on the agent; call its tools with
        ``await self.<server>.<tool>(...)``.
        """
        self._forget_retired()
        return self._connected.get(name)

    def tool_names(self, name: str) -> list[str]:
        """Tool names of the connected server ``name``, e.g. tool_names("github")."""
        tool = self._connected.get(name)
        return tool_names(tool) if tool is not None else []

    def description(self, name: str) -> str:
        """One line: transport and target, and the tools once connected."""
        try:
            request = self.approval_request(name)
            text = f"{request.transport} MCP server {request.target}"
        except ValueError:
            text = "MCP server with an invalid configuration"
        names = self.tool_names(name)
        if names:
            text += "; tools: " + ", ".join(names)
        return _safe_display(text)

    # ------------------------------------------------------------------
    # Connecting
    # ------------------------------------------------------------------

    async def connect(
        self, patterns: list[str], *, activate: bool = True, **kwargs: Any
    ) -> list[str]:
        """Connect configured servers matching ``patterns``; return the names connected.

        Each connected server is set on the agent as ``self.<name>`` (hyphens
        and spaces become underscores) and, unless ``activate`` is false,
        made active. ``tool_call_timeout`` is the only extra keyword allowed;
        everything else must be in the approved definition.

        Raises ``MCPApprovalRequired`` for a definition that is not approved
        and ``MCPSignInRequired`` when the person must sign in; that
        connection then waits for ``complete_sign_in``.
        """
        self._forget_retired()
        unexpected = sorted(set(kwargs) - _ALLOWED_CONNECT_KWARGS)
        if unexpected:
            raise TypeError(
                "MCP connection settings must be part of the approved server definition: "
                + ", ".join(unexpected)
            )
        self.refresh_settings()
        newly: list[str] = []
        for name in sorted(self._match(patterns, set(self.discovered()))):
            if name in self._forgetting:
                raise RuntimeError(f"MCP server {name!r} authentication is being forgotten")
            if name in self._connected:
                continue
            if name in self._connecting or name in self._signins:
                raise RuntimeError(
                    f"MCP server {name!r} is already connecting"
                    + (" and waits for the sign-in (/mcp auth)" if name in self._signins else "")
                )
            self._validate_attach_name(name)
            request, config, environment = self._approved_config(name)
            if config.get("url") in self._forgetting_urls:
                raise RuntimeError(f"MCP server {name!r} authentication is being forgotten")
            self._errors.pop(name, None)
            self._connecting.add(name)
            try:
                if self._is_trusted(name, request) and request.transport != "stdio":
                    tool = await self._open_trusted(name, request, config, environment, **kwargs)
                else:
                    tool = await self._open(name, request, config, environment, activate, **kwargs)
            finally:
                self._connecting.discard(name)
            self._finish(name, request, tool, activate)
            newly.append(name)
        return newly

    async def _open(
        self,
        name: str,
        request: MCPApprovalRequest,
        config: dict[str, Any],
        environment: dict[str, str],
        activate: bool,
        tool_call_timeout: timedelta = timedelta(seconds=60),
    ) -> Any:
        """Start the connection; return its tool, or raise ``MCPSignInRequired``."""
        signin = PastedSignIn()
        opening = asyncio.create_task(self._discover(name, config, signin, tool_call_timeout))
        pending = _PendingSignIn(signin, opening, activate)
        pending.url = config.get("url")
        self._opening[name] = pending
        waiting = asyncio.create_task(signin.url_ready.wait())
        try:
            await asyncio.wait({opening, waiting}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            signin.cancel()
            opening.cancel()
            await asyncio.gather(opening, return_exceptions=True)
            raise
        finally:
            waiting.cancel()
            self._opening.pop(name, None)
        if pending.stopped:
            # A completed discovery may still be waiting for _open to resume.
            # Forgetting must prevent that already-finished tool from attaching.
            raise _forgotten_while_connecting(name)
        if not opening.done():
            self._signins[name] = pending
            # A paste marker belongs to one sign-in: a new one starts unmarked.
            self._pasted_names.discard(name)
            opening.add_done_callback(
                lambda task: self._signed_in(name, request, environment, task)
            )
            url = signin.url or ""
            handler = self._url_sign_in
            # The client shows the link either way; without a listener (a fixed
            # client id or redirect address) the pasted address finishes it.
            paste = signin.listener is None or signin.listener.closed
            via_url = handler is not None
            if via_url:
                try:
                    handler(name, url, paste)
                except Exception:
                    logger.warning("The host could not take the sign-in of %r", name, exc_info=True)
                    via_url = False
            raise MCPSignInRequired(name, url, via_url=via_url, paste=paste)
        try:
            return opening.result()
        except Exception as exc:
            message = _connection_error(request, exc, environment)
            self._errors[name] = message
            raise RuntimeError(f"MCP server {name!r} connection failed: {message}") from None

    async def _open_trusted(
        self,
        name: str,
        request: MCPApprovalRequest,
        config: dict[str, Any],
        environment: dict[str, str],
        tool_call_timeout: timedelta = timedelta(seconds=60),
    ) -> Any:
        """Connect a host-trusted HTTP server with its own headers; no OAuth, no token file.

        The opening is tracked in ``_opening`` like an OAuth one, so
        ``forget_auth`` can stop it, and a stopped opening never attaches.
        """
        opening = asyncio.create_task(
            MCPManager.create_url_server(
                name,
                config["url"],
                headers=dict(config.get("headers") or {}),
                transport=config["transport"],
                tool_call_timeout=tool_call_timeout,
                # Headers only: a 401 on a tool call must not fall back to an OAuth token
                # cached for the same URL, nor refresh and write one.
                use_oauth_cache=False,
            )
        )
        pending = _PendingSignIn(PastedSignIn(), opening, activate=True)
        pending.url = config.get("url")
        self._opening[name] = pending
        try:
            tool = await asyncio.shield(opening)
        except asyncio.CancelledError:
            opening.cancel()
            await asyncio.gather(opening, return_exceptions=True)
            current = asyncio.current_task()
            if pending.stopped and current is not None and not current.cancelling():
                # forget_auth stopped the opening, not a cancellation of this task.
                raise _forgotten_while_connecting(name) from None
            raise
        except Exception as exc:
            if pending.stopped:
                raise _forgotten_while_connecting(name) from None
            # A granted server's headers are literal credentials, and a failure's text
            # can quote them (an HTTP error body): keep only types and status codes.
            message = _redacted_failure(exc)
            self._errors[name] = message
            raise RuntimeError(f"MCP server {name!r} connection failed: {message}") from None
        finally:
            self._opening.pop(name, None)
        if pending.stopped:
            # forget_auth ran while it opened: the server stays disconnected.
            raise _forgotten_while_connecting(name)
        return tool

    async def _discover(
        self,
        name: str,
        config: dict[str, Any],
        signin: PastedSignIn,
        tool_call_timeout: timedelta,
    ) -> Any:
        """Connect once to sign in if needed and list the tools; return the tool object."""
        transport = config["transport"]
        if transport == "stdio":
            return await MCPManager.create_stdio_server(
                name,
                command=config["command"],
                args=config.get("args"),
                env=config.get("env"),
                tool_call_timeout=tool_call_timeout,
            )
        url = config["url"]
        headers = dict(config.get("headers") or {})
        storage = FileTokenStorage(
            url,
            self._token_path,
            client_id=config.get("oauth_client_id"),
            redirect_uri=config.get("oauth_redirect_uri") or DEFAULT_REDIRECT_URI,
        )
        provider = oauth_provider(signin, storage, scope=config.get("oauth_scope"))
        if not config.get("oauth_client_id") and not config.get("oauth_redirect_uri"):
            provider.before_sign_in = lambda: self._choose_redirect(name, signin, provider)
            provider.after_sign_in = signin.close_listener  # also when it ends before the callback
        client = AuthorizedHTTPClient(
            url,
            provider=provider,
            signin=signin,
            headers=headers,
            transport=transport,
            tool_call_timeout=tool_call_timeout,
        )
        self._oauth_clients[client] = (name, url)
        try:
            # The first connection signs in when the server asks for it.
            async with client.connect_to_server():
                pass
            # The token the provider holds and just sent, never a fresh read of the
            # file: the entry may meanwhile hold another grant's or generation's token.
            if provider.context.is_token_valid():
                headers["Authorization"] = f"Bearer {provider.context.current_tokens.access_token}"
            listed = await MCPManager.create_url_server(
                name,
                url,
                headers=headers,
                transport=transport,
                tool_call_timeout=tool_call_timeout,
                use_oauth_cache=False,  # this listing uses the token just obtained, nothing else
            )
            # Same generated class, but its calls go through the OAuth provider,
            # which refreshes tokens and signs in again when the server asks.
            return type(listed)(client, name)
        except BaseException:
            await client.aclose()
            self._oauth_clients.pop(client, None)
            raise

    async def _choose_redirect(self, name: str, signin: PastedSignIn, provider: Any) -> None:
        """Pick a starting sign-in's redirect address: the loopback listener or the default.

        URL mode needs the host's handler, the connection still opening
        (a later sign-in of a connected client has nobody to show it to) and
        a listener that binds; only a handler pair's first sign-in tries it.
        Not in a remote session (SSH, a sandbox): the browser could not reach
        the listener, so the person pastes the address (``paste``), the form.
        """
        from nooa.mcp.oauth import remote_session

        redirect = DEFAULT_REDIRECT_URI
        opening = self._opening.get(name)
        if (
            self._url_sign_in is not None
            and not remote_session()
            and not signin.url_mode_tried
            and opening is not None
            and opening.signin is signin
        ):
            signin.url_mode_tried = True
            try:
                redirect = await LoopbackCallback(signin, name).start()
            except OSError:
                logger.warning("No loopback listener for the sign-in of %r; paste it", name)
        provider.use_redirect_uri(redirect)

    def _signed_in(
        self,
        name: str,
        request: MCPApprovalRequest,
        environment: dict[str, str],
        task: asyncio.Task[Any],
    ) -> None:
        """A connection that waited for a sign-in ended: attach it or record why not."""
        pending = self._signins.get(name)
        # A disconnect/reconnect may already own a new sign-in for this name.
        if pending is None or pending.task is not task:
            if not task.cancelled():
                task.exception()
            return
        self._signins.pop(name)
        if task.cancelled():
            pending.signin.cancel()
            self._errors[name] = "Connection cancelled before the sign-in completed."
            return
        error = task.exception()
        if error is None:
            try:
                self._finish(name, request, task.result(), pending.activate if pending else True)
            except Exception as exc:
                error = exc
            else:
                tools = ", ".join(self.tool_names(name)) or "none"
                self._tell(
                    f"MCP server {name!r} is connected after the sign-in. Its tools are "
                    f"methods of self.{attr_name(name)}: {tools}."
                )
                return
        message = _connection_error(request, error, environment)
        self._errors[name] = message
        self._tell(f"MCP server {name!r} did not connect after the sign-in: {message}")

    def _finish(self, name: str, request: MCPApprovalRequest, tool: Any, activate: bool) -> None:
        """Attach a connected tool if its definition and approval did not change meanwhile."""
        self.refresh_settings()
        try:
            current = self.approval_request(name)
        except ValueError:
            current = None
        if (
            current is None
            or current.fingerprint != request.fingerprint
            or not self._is_approved(current)
        ):
            raise RuntimeError(
                f"MCP server {name!r} configuration or approval changed while connecting. "
                "Review and approve the current configuration before connecting again."
            )
        self._attach(name, tool)
        # This view's own tool, also when ``share_from`` attached the parent's meanwhile (while
        # this connection opened): this view closes it at disconnect.
        self._borrowed.discard(name)
        self._connected_requests[name] = request
        if activate:
            self._activated.add(name)
        # Unbound (before bind()), the tool is recorded but no ``self.<name>`` exists yet.
        detail = f"self.{attr_name(name)}" if self.agent is not None else None
        setup_event("mcp_server", name, "connected", detail=detail)

    async def complete_sign_in(self, name: str, pasted: str) -> str:
        """Finish a waiting sign-in with the address the browser ended on.

        Raises ``ValueError`` when no sign-in waits or the address has no
        code; the sign-in keeps waiting in the latter case.
        """
        pending = self._signins.get(name)
        if pending is None:
            raise ValueError(
                f"No sign-in is waiting for MCP server {name!r}; connect it first "
                f"(/mcp approve {name})."
            )
        if not pending.signin.answered:  # else the listener took it: wait for its outcome
            pending.signin.complete(pasted)
        # Only an accepted (or already taken) address: a refused one raised above and
        # must not hide a later outcome.
        self._pasted_names.add(name)
        # Until it ends (its steps have their own deadlines); wait, not shield: a
        # cancelled caller leaves the connection running.
        await asyncio.wait({pending.task})
        await asyncio.sleep(0)  # let the task's completion callback run first
        return self._sign_in_outcome(name)

    def _sign_in_outcome(self, name: str) -> str:
        if name in self._connected:
            tools = ", ".join(self.tool_names(name)) or "none"
            return f"Signed in; MCP server {name!r} is connected (tools: {tools})."
        raise RuntimeError(self._errors.get(name) or f"MCP server {name!r} did not connect")

    def pasted_sign_in_name(self, text: str) -> str | None:
        """The server whose sign-in ``text`` (a bare redirect address) belongs to.

        ``text`` must be only a URL with a ``code`` and a ``state`` equal to
        the link ``state`` of a waiting sign-in, one whose address the
        listener already took, or one that connected; anything else gives ``None``.
        """
        callback = pasted_callback(text)
        if callback is None:
            return None
        _code, state = callback
        for name, pending in self._signins.items():
            if same_state(pending.signin.state, state):
                return name
        # A finished sign-in's address (its code already used) is still a credential.
        for client, (name, _url) in self._oauth_clients.items():
            if same_state(client._signin.state, state):
                return name
        return None

    async def pasted_sign_in(self, text: str) -> str | None:
        """Finish a waiting sign-in with a pasted redirect address; return the outcome text.

        ``None`` (nothing done) unless ``pasted_sign_in_name`` matches ``text``.
        The outcome is the connected line or why the sign-in failed; the
        address itself is never logged or returned.
        """
        name = self.pasted_sign_in_name(text)
        if name is None:
            return None
        try:
            if name not in self._signins:  # it finished already
                return self._sign_in_outcome(name)
            return await self.complete_sign_in(name, text.strip())
        except (ValueError, RuntimeError) as exc:
            return f"MCP server {name!r} did not connect after the sign-in: {exc}"

    def finished_by_paste(self, name: str) -> bool:
        """Whether the last sign-in of ``name`` was finished by a pasted address (read once)."""
        if name in self._pasted_names:
            self._pasted_names.discard(name)
            return True
        return False

    async def wait_sign_in(self, name: str) -> str:
        """Wait until the sign-in of ``name`` ends; return the connected line.

        Raises ``RuntimeError`` with the reason when it did not connect
        (failed, timed out or cancelled). Returns at once when no sign-in waits.
        """
        pending = self._signins.get(name)
        if pending is not None:
            # wait, not shield: a cancelled sign-in must not cancel this waiter.
            await asyncio.wait({pending.task})
            await asyncio.sleep(0)  # let the task's completion callback run first
        return self._sign_in_outcome(name)

    async def cancel_sign_in(self, name: str) -> bool:
        """Stop the waiting sign-in of ``name``; False when none waits."""
        pending = self._signins.pop(name, None)
        if pending is None:
            return False
        self._errors[name] = "Sign-in cancelled."  # before a wait_sign_in waiter wakes
        pending.signin.cancel()
        pending.task.cancel()
        await asyncio.gather(pending.task, return_exceptions=True)
        return True

    def _auth_cache_url(self, name: str) -> str:
        """Exact configured HTTP URL; resolve placeholders only under existing approval."""
        request = self.approval_request(name)
        if request.transport == "stdio":
            raise ValueError(f"MCP server {name!r} is not an HTTP OAuth server")
        url = request.config["url"]
        if "${" in url:
            _, config, _ = self._approved_config(name)
            url = config["url"]
        return url

    async def forget_auth(self, name: str) -> list[str]:
        """Forget one exact server URL's local OAuth cache and drain all its aliases.

        This is NOT remote token revocation. Tokens, registration and issuer
        bindings are forgotten, but settings, approvals and a configured
        ``oauth_client_id`` are retained. Reconnect explicitly and complete a
        fresh manual sign-in (reconfigure the client ID intentionally if needed).
        Unknown names and stdio servers raise ``ValueError``; HTTP servers with
        no OAuth cache simply disconnect and retain their configured headers.

        The tokens are the user's, not this view's: every view of the tree this one belongs to
        (``share_from``: parent, children, grandchildren) that keeps the same token file stops
        its sign-ins of the URL and closes its clients of it, before the cache is deleted, so
        none of them uses or writes the forgotten tokens afterwards. Returns this view's aliases.
        """
        self.refresh_settings()
        url = self._auth_cache_url(name)
        views = [self] + [
            view
            for view in list(self._views)
            if view is not self and view._token_path == self._token_path
        ]
        if any(url in view._forgetting_urls for view in views):
            raise RuntimeError("MCP authentication is already being forgotten")
        here = asyncio.get_running_loop()
        for view in views:
            for alias, pending in {**view._opening, **view._signins}.items():
                if pending.url == url and pending.task.get_loop() is not here:
                    # Its task cannot be stopped from this loop: refuse before stopping anything.
                    raise RuntimeError(
                        f"MCP authentication cannot be forgotten from here: server {alias!r} "
                        "signs in or connects on another event loop; disconnect it there first"
                    )
        stopping: list[
            tuple[MCPServers, tuple[set[str], list[asyncio.Task[Any]], list[Any], list[Any]]]
        ] = []
        try:
            for view in views:  # each one stopped is cleared in ``finally``, also if a later fails
                stopping.append((view, view._stop_url(url, {name} if view is self else set())))
            tasks = [task for _, (_, view_tasks, _, _) in stopping for task in view_tasks]
            # All potentially writing auth flows finish before cache deletion.
            completed = await asyncio.gather(*tasks, return_exceptions=True)
            clients = [client for _, (_, _, view_clients, _) in stopping for client in view_clients]
            tools = [tool for _, (_, _, _, view_tools) in stopping for tool in view_tools]
            for tool in completed:
                client = getattr(tool, "_client", None)
                if client is not None and hasattr(client, "aclose"):
                    tools.append(tool)
                    if client not in clients:
                        clients.append(client)
            # Each tool's session owner stops first: once it answered, none of its sessions,
            # calls or token refreshes runs any more, so nothing uses or writes the tokens.
            await asyncio.gather(
                *(forget_tool(tool) for tool in {id(t): t for t in tools}.values())
            )
            for client in clients:
                await client.aclose()
                for view in views:
                    view._oauth_clients.pop(client, None)
            FileTokenStorage(url, self._token_path).forget_auth()
        finally:
            for view, (affected, _, _, _) in stopping:
                view._forgetting.difference_update(affected)
                view._forgetting_urls.discard(url)
        return sorted(stopping[0][1][0])

    def _stop_url(
        self, url: str, aliases: set[str]
    ) -> tuple[set[str], list[asyncio.Task[Any]], list[AuthorizedHTTPClient], list[Any]]:
        """For ``forget_auth``: stop this view's sign-ins of ``url`` and detach its servers.

        Marks them being forgotten; returns the names it affected, the sign-in tasks to wait
        for, the clients to close and the tools to forget (``forget_tool``).
        """
        aliases = set(aliases)
        for alias in self.discovered():
            try:
                if self._auth_cache_url(alias) == url:
                    aliases.add(alias)
            except (ValueError, MCPApprovalRequired):
                continue
        clients = [
            client for client, (_, owned_url) in self._oauth_clients.items() if owned_url == url
        ]
        affected = aliases | {self._oauth_clients[client][0] for client in clients}
        for alias, pending in {**self._opening, **self._signins}.items():
            if pending.url == url:
                affected.add(alias)
        self._forgetting.update(affected)
        self._forgetting_urls.add(url)
        tasks = []
        tools = []
        for alias in sorted(affected):
            pending = self._signins.get(alias) or self._opening.get(alias)
            if pending is not None and (
                pending.url == url or (pending.url is None and alias in aliases)
            ):
                self._signins.pop(alias, None)
                pending.stopped = True
                pending.signin.cancel()
                pending.task.cancel()
                tasks.append(pending.task)
            tool = self._connected.get(alias)
            client = getattr(tool, "_client", None)
            owned = self._oauth_clients.get(client)
            # An old alias may now be attached to a different URL. Preserve
            # that new connection while draining its historical provider.
            if owned is None or owned[1] == url:
                closing = client is not None and hasattr(client, "aclose")
                if closing and client not in clients:
                    clients.append(client)
                if closing:
                    # The sign-in is forgotten for every view: finish the tool, also a borrowed
                    # one, so that the parent sees the server disconnected and can connect again.
                    tools.append(tool)
                self._detach(alias)
                self._errors.pop(alias, None)
        return affected, tasks, clients, tools

    def share_from(self, parent: MCPServers) -> list[str]:
        """Attach the servers ``parent`` connected (a parent session's); return warnings.

        Each gets ``parent``'s tool object, active where it is active there,
        and the definition it was connected with when this workspace view
        lacks one (inline or from the parent's ``.mcp.json``). No connection is opened and none is closed:
        ``disconnect`` and ``aclose`` only detach them from this agent.
        Nothing is shared when the approval scopes (workspaces) differ, and a
        server is not shared when this view defines it differently.
        """
        warnings = []
        # One tree of views: a forget in any of them reaches them all (``forget_auth``).
        if self._views is not parent._views:
            parent._views.update(self._views)
            for view in list(self._views):
                view._views = parent._views
        if parent._connected and self._approval_scope() != parent._approval_scope():
            return [
                f"MCP servers {', '.join(sorted(parent._connected))} were not shared: "
                "the parent approved them for another workspace"
            ]
        self._forget_retired()  # a borrowed tool the parent closed since is no connection here
        for name, tool in parent._connected.items():
            if self._connected.get(name, tool) is not tool:
                # Checked first: a rejected share keeps this view's tool and its definition.
                warnings.append(f"MCP server {name!r} was not shared: it is connected here already")
                continue
            granted = name in parent._trusted and name in parent._registered_server_names
            if granted:
                # A host grant takes precedence over a same-named saved entry here too,
                # as in the parent (refresh_settings): carry its definition over.
                self._servers[name] = copy.deepcopy(parent._servers[name])
                self._registered_server_names.add(name)
                self._settings_server_names.discard(name)
            mismatch = None if granted else self._definition_mismatch(parent, name)
            if mismatch:
                warnings.append(f"MCP server {name!r} was not shared: {mismatch}")
                continue
            try:
                self._attach(name, tool)
            except ValueError as exc:
                warnings.append(f"MCP server {name!r} was not shared: {exc}")
                continue
            self._borrowed.add(name)
            if name in parent._connected_requests:
                self._connected_requests[name] = parent._connected_requests[name]
            if name in parent._trusted:
                # The host's trust in the definition the parent connected goes
                # with it, so this view reports it approved; nothing is saved.
                self._trusted[name] = parent._trusted[name]
            if name not in self.discovered():
                # Copy the definition the parent connected with (inline or
                # from its .mcp.json) so the server is listed here too.
                request = parent._connected_requests.get(name)
                if request is None:
                    try:
                        request = parent.approval_request(name)
                    except (KeyError, ValueError):
                        request = None
                if request is not None:
                    self._servers[name] = copy.deepcopy(request.config)
                    self._registered_server_names.add(name)
            if name in parent._activated:
                self._activated.add(name)
        return warnings

    async def disconnect(self, patterns: list[str]) -> list[str]:
        """Detach connected servers matching ``patterns``; stop waiting sign-ins."""
        names = set(self._connected) | set(self._signins)
        matched = sorted(self._match(patterns, names))
        tasks = []
        owned = []
        for name in matched:
            pending = self._signins.pop(name, None)
            if pending is not None:
                pending.signin.cancel()
                pending.task.cancel()
                tasks.append(pending.task)
            if name in self._connected and name not in self._borrowed:
                owned.append(self._connected[name])
            self._detach(name)
        await asyncio.gather(*tasks, return_exceptions=True)
        # The sessions this view opened are closed (for a stdio server, the process has ended)
        # once this returns.
        await asyncio.gather(*(forget_tool(tool) for tool in owned))
        return matched

    def _definition_mismatch(self, parent: MCPServers, name: str) -> str | None:
        """Why this view's definition of ``name`` differs from ``parent``'s, else None.

        ``parent``'s side is the definition its tool was connected with (its
        current configuration may have changed since), when that is known.
        """
        if name not in self.discovered():
            return None  # not defined here: the parent's definition is copied
        try:
            own = self.approval_request(name)
        except ValueError:
            return "it is defined here with an invalid configuration"
        theirs = parent._connected_requests.get(name)
        if theirs is None:
            try:
                theirs = parent.approval_request(name)
            except (KeyError, ValueError):
                return "it is defined here but not in the parent"
        if own != theirs:  # fingerprint, transport, target and bindings
            return "it is defined differently here"
        return None

    def activate(self, patterns: list[str]) -> list[str]:
        """Make connected servers matching ``patterns`` active; return them."""
        matched = self._match(patterns, set(self._connected))
        self._activated.update(matched)
        return sorted(matched)

    async def deactivate(self, patterns: list[str]) -> list[str]:
        """Make active servers inactive; they stay connected. Return them."""
        matched = self._match(patterns, self._activated)
        self._activated.difference_update(matched)
        return sorted(matched)

    async def aclose(self) -> None:
        """Stop sign-ins and drain owned providers, including previously detached aliases."""
        await self.disconnect(["*"])
        for client in list(self._oauth_clients):
            await client.aclose()
            self._oauth_clients.pop(client, None)

    # ------------------------------------------------------------------
    # Host display
    # ------------------------------------------------------------------

    def details(self) -> str:
        """Every configured server with its state and endpoint, for ``/mcp status``."""
        configured = self.discovered()
        if not configured:
            return "No MCP servers configured."
        rows = []
        for name in configured:
            try:
                request = self.approval_request(name)
                target = f"{request.target} ({request.transport})"
                if not self._is_approved(request):
                    target += " [approval required]"
            except ValueError:
                target = "(invalid MCP configuration)"
            state = self.state(name)
            names = self.tool_names(name)
            tools = f"; tools: {', '.join(names)}" if names else ""
            rows.append(f"  {_safe_display(name):24s} {state:10s} {target}{tools}")
        return "\n".join(
            ["MCP servers (name, state, endpoint):"]
            + [textwrap.shorten(row, 400, placeholder=" ...") for row in rows]
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _tell(self, text: str) -> None:
        if self._notify is not None:
            self._notify(text)

    @staticmethod
    def _match(patterns: list[str], names: set[str]) -> set[str]:
        matched: set[str] = set()
        for pattern in patterns:
            matched.update(name for name in names if fnmatch.fnmatch(name, pattern))
        return matched

    def _attach(self, name: str, tool: Any) -> None:
        """Set a connected tool on the agent, hidden from ``doc(self)``."""
        self._validate_attach_name(name)
        self._connected[name] = tool
        if self.agent is None:
            return
        attr = attr_name(name)
        setattr(self.agent, attr, tool)
        try:
            spec(self.agent, attr, hidden=True)
        except Exception:
            logger.debug("Could not hide MCP attribute self.%s", attr, exc_info=True)

    def _validate_attach_name(self, name: str) -> None:
        """Refuse unusable names and collisions before any transport starts."""
        attr = attr_name(name)
        problem = name_problem_text(name)
        if problem is not None:
            raise ValueError(problem)
        for connected_name in self._connected:
            if connected_name != name and attr_name(connected_name) == attr:
                raise ValueError(
                    f"MCP server {name!r} conflicts with connected server {connected_name!r}"
                )
        if self.agent is not None and name not in self._connected:
            missing = object()
            if inspect.getattr_static(self.agent, attr, missing) is not missing:
                raise ValueError(
                    f"MCP server {name!r} would overwrite existing agent attribute self.{attr}"
                )

    def _detach(self, name: str) -> None:
        self._activated.discard(name)
        tool = self._connected.pop(name, None)
        if tool is not None and name not in self._borrowed:
            # This view opened the server: close the session the tool keeps (for a stdio server,
            # the process), for good, so a reference somebody kept cannot open another one.
            # A server shared from a parent stays the parent's to close.
            release_tool(tool)
        self._borrowed.discard(name)
        self._connected_requests.pop(name, None)
        attr = attr_name(name)
        if self.agent is not None and attr in vars(self.agent):
            delattr(self.agent, attr)
