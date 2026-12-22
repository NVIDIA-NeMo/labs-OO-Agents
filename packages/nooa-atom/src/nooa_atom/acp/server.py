# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ACP agent over the Session layer: protocol translation, no session policy.

``AtomACPAgent`` implements the ``acp`` library's ``Agent`` interface on a
``SessionRegistry``. Sessions, turns, steering, cancellation and
checkpoints are the Session's; this module maps requests onto it and keeps
one ``ACPEventBridge`` per session id that sends the session's activity
to the client.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import signal
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext, suppress
from pathlib import Path
from string import Formatter
from types import SimpleNamespace
from typing import Any, cast

from acp import (
    InitializeResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PromptResponse,
    RequestError,
    text_block,
    update_agent_message,
    update_user_message,
)
from acp.agent.connection import AgentSideConnection
from acp.helpers import tool_content, update_available_commands, update_tool_call
from acp.interfaces import Agent, Client
from acp.schema import (
    AuthenticateResponse,
    AvailableCommand,
    AvailableCommandInput,
    ClientCapabilities,
    CloseSessionResponse,
    ConfigOptionUpdate,
    ElicitationFormSessionMode,
    ElicitationSchema,
    ElicitationStringPropertySchema,
    ElicitationUrlSessionMode,
    HttpMcpServer,
    Implementation,
    ListSessionsResponse,
    McpServerStdio,
    PermissionOption,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionMode,
    SessionModeState,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
    SseMcpServer,
    ToolCallUpdate,
    UnstructuredCommandInput,
)

from nooa.errors import GenerationError
from nooa.mcp import MCPManager, MCPTool
from nooa.media import Image
from nooa.slash_dispatch import CoercionError
from nooa.storage.sqlite import SessionAlreadyActiveError
from nooa.strategies.codeact import MAX_ITERATIONS_MESSAGE, OUTPUT_TOKENS_EXHAUSTED_MESSAGE
from nooa_atom.acp import terminal_auth
from nooa_atom.acp.event_bridge import (
    VERBOSITY_LEVELS,
    ACPEventBridge,
    cancel_text,
    pool_input_event,
)
from nooa_atom.acp.listing import list_sessions, validate_workspace
from nooa_atom.acp.protocol import (
    INJECT_CAPABILITY,
    POOL_DIALECT,
    POOLSIDE_DIALECT,
    PoolDialect,
    initialize_response,
    open_stdio,
    pool_dialects,
)
from nooa_atom.acp.recover import COMMAND as RECOVER
from nooa_atom.acp.recover import recover
from nooa_atom.acp.terminal_auth import CONNECT_METHOD_ID, supports_terminal_auth
from nooa_atom.agent.slash_commands import RESERVED_COMMAND_NAMES
from nooa_atom.session.items import (
    CommandInfo,
    CommandResult,
    CommandsChangedUpdate,
    Receipt,
    TurnCancelledOutcome,
)
from nooa_atom.session.loader import ATOM_AGENT, canonical_agent_spec
from nooa_atom.session.options import SessionOptions
from nooa_atom.session.registry import ChildActiveElsewhereError, SessionRegistry
from nooa_atom.session.session import (
    PASTED_SIGN_IN_MEDIA_NOTE,
    ItemWithdrawnError,
    Session,
    SessionClosedError,
    TurnFailedError,
    item_to_json,
)
from nooa_atom.session.store import (
    InvalidSessionIdError,
    SessionNotFoundError,
    SessionStore,
    sessions_root,
)
from nooa_atom.session.tracing import trace_in_relay
from nooa_atom.workspace.settings import load_acp_verbosity, write_settings_updates

_VERBOSITY_HELP = (
    "silent: no activity; concise: one-line notices; verbose: full activity (default)."
)
_TRUST_QUESTION = (
    "Do you trust this folder? Trusting it turns on its skills (.nooa/skills, "
    ".claude/skills ...) and its model settings."
)
_TRUST_HELP = "Yes: trust it now and remember it (like /trust). No: ask again next session."


logger = logging.getLogger(__name__)

_DELETE_METHOD = "nooa/session/delete"
"""``_nooa/session/delete`` as ``ext_method`` receives it (without the underscore)."""
# The reasoning option's first choice: no level chosen, the model's own default applies.
DEFAULT_REASONING = "default"

_INJECT_METHOD = "nooa/session/inject"
_REVOKE_METHOD = "nooa/session/revoke_inject"
_POOL_STEER_METHODS = {
    dialect.steer_method: dialect for dialect in (POOLSIDE_DIALECT, POOL_DIALECT)
}
"""``_poolside/session_steer`` and ``_pool/session_steer`` as ``ext_method``
receives them (without the underscore), whatever the client's dialect."""

_POOL_SHELL_METHOD = "pool/execute_shell"
"""Pool 2's ``!`` shortcut as ``ext_method`` receives it. Atom does not run it."""

_POOL_SHELL_UNSUPPORTED = (
    "NOOA Atom does not support ! shell commands. Ask the agent to run the command instead."
)

SOURCE = "acp"
"""Already-visible client prompts/Pool inputs and permission answers; do not echo."""

INJECT_SOURCE = "acp:inject"
"""Injected inputs are not ordinary prompts: echo their admission once."""

_CANCELLED = object()  # a client request stopped by session/cancel
_DISMISSED = object()  # the person declined or dismissed a local form


# MCP sign-in forms (``_form_sign_in``): the one field, and how often a form
# is shown again after an empty or wrong address.
_SIGN_IN_FIELD = "address"
# Added to the outcome when the form was withdrawn (clients may keep it open).
_FORM_LEFT_OPEN = "If the sign-in dialog is still open, you can close it."
_SIGN_IN_FORMS = 3


def _sign_in_form(name: str, url: str, paste: bool) -> tuple[str, ElicitationSchema]:
    """The message and schema of an MCP sign-in form: the link and one address box.

    One optional ``type: "string"`` property: clients such as T3 Code show
    its title as the header and its description as the question. Both carry
    the bare URL on its own line, no Markdown: some clients (Roy) show them
    as plain text, where only a terminal that detects URLs makes it
    clickable. The clickable link goes to the thread (``_sign_in_link_text``).
    """
    # The spec keeps credentials out of form mode, and the address carries the
    # OAuth code. Acceptable here: the code is single-use and bound to this
    # sign-in's PKCE verifier (useless without it), and the alternative, pasting
    # it as a chat message, sends it through the same client anyway.
    if not paste:
        after = (
            "The sign-in finishes on its own once you're signed in. If the page "
            "doesn't load afterwards, copy its address from the browser and paste it below."
        )
    else:
        after = (
            "After you sign in, the page won't load: that's expected. Copy its address "
            "from the browser's address bar and paste it below."
        )
    message = f"Sign in to MCP server {name!r} in your browser:\n{url}\n\n{after}"
    field = ElicitationStringPropertySchema(
        type="string",
        title="Sign-in address",
        description="The whole address from the browser's address bar after you sign in.",
    )
    return message, ElicitationSchema(properties={_SIGN_IN_FIELD: field})


def _sign_in_link_text(name: str, url: str) -> str:
    """The agent message a form sign-in starts with: a Markdown link to the sign-in page."""
    # Keep the Markdown link target whole: a ")" or a space would end it.
    target = url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")
    return f"Sign in to MCP server {name!r}: [open the sign-in page]({target})."


def _form_elicitation(conn: Any, session_id: str, message: str, schema: Any) -> Any:
    """``elicitation/create`` in form mode, with ``requestedSchema.type`` on the wire.

    The acp library serializes with ``exclude_defaults``, which drops the
    schema's ``"type": "object"``; stock T3 then fails the request
    ("Internal error"). Sent as a raw request when the connection allows it.
    """
    rpc = getattr(conn, "_conn", None)
    send = getattr(rpc, "send_request", None)
    if not callable(send):
        return conn.create_elicitation(
            message=message,
            mode=ElicitationFormSessionMode(session_id=session_id, requested_schema=schema),
        )
    requested = schema.model_dump(mode="json", by_alias=True, exclude_none=True)
    requested["type"] = "object"
    return send(
        "elicitation/create",
        {"sessionId": session_id, "mode": "form", "message": message, "requestedSchema": requested},
    )


async def _withdrawable(conn: Any, request: Any) -> Any:
    """Await ``request`` (one request to the client); when cancelled, withdraw it.

    The acp library only forgets a cancelled outgoing request, so this sends
    the ACP ``$/cancel_request`` notification itself: the client then closes
    the dialog of that request. Its id is the connection's next request id,
    read with no suspension before ``request`` takes it (``send_request``
    allocates the id synchronously). Clients without a JSON-RPC connection
    (in-process ones) are only cancelled.
    """
    inner = getattr(conn, "_conn", None)
    request_id = getattr(inner, "_next_request_id", None)
    try:
        return await request
    except asyncio.CancelledError:
        if isinstance(request_id, int) and not isinstance(request_id, bool):
            with suppress(Exception):
                await asyncio.shield(
                    inner.send_notification("$/cancel_request", {"requestId": request_id})
                )
        raise


_CONNECT_TEXT = (
    "Connecting a model provider needs the terminal for now: run `nooa connect` in a "
    "shell, then pick the new model alias here."
)


def _template_pattern(template: str) -> re.Pattern[str]:
    """A pattern matching ``template`` (a ``str.format`` string) with any field values."""
    return re.compile(
        "".join(
            re.escape(literal) + (".*?" if field is not None else "")
            for literal, field, _spec, _conversion in Formatter().parse(template)
        )
    )


_MAX_ITERATIONS = _template_pattern(MAX_ITERATIONS_MESSAGE)

_MODES = [
    SessionMode(
        id="auto",
        name="Auto",
        description="The agent runs its tools without asking first.",
    )
]


_detached_closes: set[asyncio.Future[Any]] = set()
"""Closes started by a cancelled ``_close_in_order``; kept so they are not collected."""


def _detached_close_done(task: asyncio.Future[Any]) -> None:
    _detached_closes.discard(task)
    if not task.cancelled() and task.exception() is not None:
        logger.warning("A close failed after cancellation", exc_info=task.exception())


async def _close_in_order(*closers: Callable[[], Any] | None) -> None:
    """Run each closer in order, tolerating failures, then re-raise.

    Equivalent to nesting one ``try/finally`` per closer: every closer runs
    even if an earlier one fails, and the last failure propagates with the
    earlier ones chained as its ``__context__``.

    A cancellation propagates at once: the closers not yet run are started
    in the background, not waited for, so cleanup does not hold it up.
    """
    remaining = [close for close in closers if close is not None]
    pending: BaseException | None = None
    try:
        while remaining:
            close = remaining.pop(0)
            try:
                result = close()
                if inspect.isawaitable(result):
                    await result
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                if pending is not None:
                    exc.__context__ = pending
                pending = exc
    finally:
        for close in remaining:  # left over only when cancelled
            try:
                result = close()
                if inspect.isawaitable(result):
                    started = asyncio.ensure_future(result)
                    _detached_closes.add(started)
                    started.add_done_callback(_detached_close_done)
            except Exception:
                logger.warning("A close failed after cancellation", exc_info=True)
    if pending is not None:
        raise pending


def _default_model(workspace: Path) -> str | None:
    """The first configured alias; the client can change it with ``session/set_config_option``."""
    from nooa_atom.workspace.models import default_model

    try:
        return default_model(workspace)
    except Exception:
        logger.warning("Could not load the model configuration of %s", workspace, exc_info=True)
        return None


def _entry_fingerprint(workspace: Path, alias: str) -> str | None:
    """The fingerprint of the entry ``workspace`` uses for ``alias`` (``terminal_auth``)."""
    from nooa_atom.workspace.models import workspace_models

    try:
        entry = workspace_models(workspace).get(alias)
    except Exception:
        logger.warning("Could not load the model configuration of %s", workspace, exc_info=True)
        return None
    return terminal_auth.entry_fingerprint(entry) if entry is not None else None


def _with_new_secrets(result: dict | None) -> dict | None:
    """Pass ``result`` through, first loading keys the wizard saved after this process started.

    The wizard runs in its own process and writes a new key to
    ``secrets.yaml``; this agent read that file only at startup. Variables
    already set are kept (see :func:`nooa.secrets.load_secrets_into_env`).
    """
    if result is not None:
        from nooa.secrets import load_secrets_into_env

        try:
            load_secrets_into_env()
        except Exception:
            logger.warning("Could not reload secrets for the Connect result", exc_info=True)
    return result


def model_aliases(workspace: Path) -> list[str]:
    """The model aliases configured for ``workspace``, sorted.

    Its own ``.nooa/llm_config.yaml`` included (``workspace_models``). The
    files are read again whenever one was added, removed or changed, so a
    model connected with ``nooa connect`` in a terminal shows up in the
    picker without restarting the server.
    """
    from nooa_atom.workspace.models import workspace_models

    try:
        return sorted(workspace_models(workspace))
    except Exception:
        logger.warning("Could not load the model configuration of %s", workspace, exc_info=True)
        return []


class AtomACPAgent:
    """One ACP connection's view of the sessions this process runs.

    Sessions are stored per workspace (``sessions_root``): a request's
    ``cwd`` picks the store, and each store has its own
    ``SessionRegistry``, built by ``new_registry(store)`` the first time
    the client names that workspace. ``sessions_dir`` is one directory
    for every workspace instead (``None``: ``NOOA_SESSIONS_DIR``, else each
    workspace's ``.nooa/sessions``).

    ``agent_spec`` names the agent class for new sessions (``None``: the
    workspace's ``atom.agent_spec`` setting, else the Atom agent).
    ``model`` is the model alias new sessions start with; the registry's
    ``llm_factory`` builds the client. ``end_turn_on_waiting`` (default ``True``)
    answers a prompt whose turn ends ``Waiting`` with ``end_turn``; ``False``
    keeps it open until a later turn ends (``--keep-prompt-open-on-waiting``).
    """

    def __init__(
        self,
        new_registry: Callable[[SessionStore], SessionRegistry],
        *,
        sessions_dir: Path | None = None,
        agent_spec: str | None = None,
        model: str | None = None,
        end_turn_on_waiting: bool = True,
    ) -> None:
        self._new_registry = new_registry
        # Default: a Waiting turn answers its prompt
        # end_turn. False (``--keep-prompt-open-on-waiting``) keeps it open.
        self._end_turn_on_waiting = end_turn_on_waiting
        self._sessions_dir = sessions_dir
        # By store directory: two workspaces sharing one directory share a registry.
        self._registries: dict[Path, SessionRegistry] = {}
        self._agent_spec = agent_spec
        self._model = model
        self._conn: Client | None = None
        self.client_capabilities: ClientCapabilities | None = None
        # The client is Pool (``clientInfo.name``): it gets Pool's input events.
        self._pool_client = False
        # The Pool dialects of this connection (``pool_dialects``): which
        # meta keys input events carry and which form request Pool gets.
        self._pool_dialects: tuple[PoolDialect, ...] = ()
        # The client is Pool and has not failed a Pool form request.
        self._pool_forms = False
        self._bridges: dict[str, ACPEventBridge] = {}
        self._background: set[asyncio.Task[None]] = set()
        self._title_checked: set[str] = set()
        # Sessions already asked whether to trust their workspace (_ask_trust).
        self._trust_asked: set[str] = set()
        # Receipts of prompts still waiting for their turn, by session: Stop
        # answers them "cancelled" and withdraws the ones not yet consumed.
        self._prompts: dict[str, list[Receipt]] = {}
        # Receipts of prompts, and of messages Pool handed over, that a Stop could not withdraw
        # (the record was not written). They outlive their prompt request, so a later Stop can
        # still take the message back.
        self._unwithdrawn: dict[str, list[Receipt]] = {}
        # How many session/prompt requests of each session are waiting in
        # ``_finish``, and the messages Pool handed over with
        # ``_poolside/session_steer`` meanwhile (receipt, text), in order:
        # the prompt stays open until they are handled (see ``_finish``).
        self._open: dict[str, int] = {}
        self._client_name: str = ""
        # Sign-in dialogs each session's open prompt waits for (_wait_sign_ins).
        self._sign_ins: dict[str, set[asyncio.Task[Any]]] = {}
        # How often Stop ended a session's sign-in dialogs: a waiter that sees
        # it change since it began was stopped (_wait_sign_ins).
        self._sign_in_stops: dict[str, int] = {}
        self._followers: dict[str, list[tuple[Receipt, str]]] = {}
        # Receipts of injected messages, by session and item id, for revoke.
        self._injects: dict[str, dict[str, Receipt]] = {}
        # Client requests (forms, permissions) a prompt is waiting on, by
        # session: session/cancel stops them.
        self._asks: dict[str, set[asyncio.Future[Any]]] = {}
        # Sessions that asked the client to run the terminal Connect. The
        # client restarts the agent and loads them again by id, so close()
        # keeps them even when they have no turns yet.
        self._connecting: set[str] = set()
        self._ask_epochs: dict[str, int] = {}
        # The question each session's prompt is asking, so two prompts that
        # returned with the same turn ask it once.
        # Workspaces whose model configuration files were logged.
        self._logged_config: set[Path] = set()

    def on_connect(self, conn: Client) -> None:
        self._conn = conn

    def _log_llm_config(self, workspace: Path) -> None:
        """Log the model configuration files of a workspace, the first time it is used."""
        if workspace not in self._logged_config:
            from nooa_atom.acp.cli import llm_config_summary

            self._logged_config.add(workspace)
            logger.info(llm_config_summary(workspace))

    # ---- registries ----------------------------------------------------

    def registry_for(self, workspace: Path) -> SessionRegistry:
        """The registry of the store that holds ``workspace``'s sessions."""
        root = sessions_root(workspace, self._sessions_dir).resolve()
        registry = self._registries.get(root)
        if registry is None:
            registry = self._registries[root] = self._new_registry(SessionStore(root))
        return registry

    def session(self, session_id: str) -> Session | None:
        """The live session with this id, in any of this connection's registries."""
        for registry in self._registries.values():
            session = registry.get(session_id)
            if session is not None:
                return session
        return None

    def _registry_holding(self, session_id: str) -> SessionRegistry | None:
        """The registry whose store has this session: live, else on disk."""
        registries = list(self._registries.values())
        for registry in registries:
            if registry.get(session_id) is not None:
                return registry
        for registry in registries:
            with suppress(InvalidSessionIdError):
                if registry.store.path_for(session_id).exists():
                    return registry
        return None

    # ---- initialize ----------------------------------------------------

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: ClientCapabilities | None = None,
        client_info: Implementation | None = None,
        **kwargs: Any,
    ) -> InitializeResponse:
        del kwargs
        self.client_capabilities = client_capabilities
        self._pool_dialects = pool_dialects(client_info)
        # T3 Code shows URL elicitations only in its settings: sign-ins go to it as forms.
        self._client_name = (getattr(client_info, "name", None) or "") if client_info else ""
        self._pool_client = bool(self._pool_dialects)
        self._pool_forms = self._pool_client
        return initialize_response(protocol_version, client_info, client_capabilities)

    def _use_pool_dialect(self, dialect: PoolDialect) -> None:
        """Speak only ``dialect`` from now on: the client just used its steer method.

        Only narrows a Pool connection that was speaking several dialects
        (its version did not say which); a known dialect stays as it is.
        """
        if len(self._pool_dialects) > 1 and dialect in self._pool_dialects:
            self._pool_dialects = (dialect,)
            for bridge in self._bridges.values():
                bridge.pool_dialects = self._pool_dialects

    # ---- authenticate --------------------------------------------------

    async def authenticate(self, method_id: str, **kwargs: Any) -> AuthenticateResponse:
        """The client ran ``nooa atom --connect`` (the terminal method) and says so.

        A followed session the wizard saved a model for switches to it and
        is sent its config options. Without one (the client restarted the
        agent) the result is left for the ``session/load``, prompt or
        ``session/new`` that follows.
        """
        del kwargs
        if method_id != CONNECT_METHOD_ID:
            raise RequestError.invalid_params(
                {"methodId": method_id, "reason": f"Use {CONNECT_METHOD_ID!r}"}
            )
        followed = [
            (session, self._bridges[session_id])
            for session_id in tuple(self._bridges)
            if (session := self.session(session_id)) is not None
        ]
        for session, bridge in followed:
            with suppress(RequestError):
                result = self._take_connect_result(session)
                notice = await self._use_connect_result(session, bridge, result)
                if notice:
                    bridge.publish(update_agent_message(text_block(notice)))
                await bridge.flush()
        return AuthenticateResponse()

    # ---- new -----------------------------------------------------------

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[Any] | None = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        del kwargs
        root = validate_workspace(cwd, additional_directories)
        self._log_llm_config(root)
        if self._terminal_auth():
            if not (self._model or _default_model(root)):
                # The client runs `nooa atom --connect` and retries.
                self._request_connect(None, root)
                raise RequestError.auth_required(
                    {"reason": "No model is configured; connect one with `nooa connect`."}
                )
        # A save for a new session here (the wizard ran after a session/new
        # failed) is the model the user just chose. It is taken only once
        # the session exists, so a failed attempt leaves it for the retry.
        result_key, result = self._new_session_result(root)
        connected, problem = self._connected_alias(root, result)
        options = SessionOptions(
            workspace=root,
            agent_spec=self._agent_spec_for(root),
            model=connected or self._model,
            host="acp",
        )
        warnings: list[str] = []
        if result is not None and connected is None and problem:
            warnings.append(terminal_auth.describe_result(result) + problem)
        attached: list[ACPEventBridge] = []

        async def prepare(session: Session) -> None:
            _trace_as(session)
            trace_in_relay(session)
            attached.append(self._attach(session))
            warnings.extend(await self._prepare_tools(session, mcp_servers))

        try:
            session = await self.registry_for(root).create(options, prepare=prepare)
        except BaseException:
            for bridge in attached:
                self._bridges.pop(bridge.session_id, None)
                await bridge.close(finish_open=False)
            raise
        if result_key is not None:
            self._discard_connect_result(result_key)
        self._defer_bootstrap_updates(session, warnings)
        return NewSessionResponse(
            session_id=session.id,
            modes=self._modes(session),
            config_options=self._config_options(session),
        )

    # ---- load ----------------------------------------------------------

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[Any] | None = None,
        additional_directories: list[str] | None = None,
        **kwargs: Any,
    ) -> LoadSessionResponse:
        del kwargs
        root = validate_workspace(cwd, additional_directories)
        self._log_llm_config(root)
        registry = self.registry_for(root)
        live = self.session(session_id)
        if live is not None:
            # Attach: the same Session; reuse this adapter's bridge if it has
            # one (a second bridge would send every update twice) and replay.
            bridge = self._bridges.get(session_id) or self._attach(live)
            self._replay(bridge, live, pool=self._pool_client)
            await bridge.flush()
            await self._apply_connect_result_on_load(live, bridge)
            self._defer_bootstrap_updates(live, [])
            return LoadSessionResponse(
                modes=self._modes(live), config_options=self._config_options(live)
            )

        warnings: list[str] = []
        attached: list[ACPEventBridge] = []
        # A model the wizard saved for this session (it asked, then the
        # client restarted the agent and loads it again): switched to before
        # the session starts, so re-queued work already runs on it.
        result = self._peek_connect_result(terminal_auth.session_key(session_id))
        switched: list[str] = []

        async def prepare(session: Session) -> None:
            _trace_as(session)
            trace_in_relay(session)
            bridge = self._attach(session)
            attached.append(bridge)
            self._replay(bridge, session, pool=self._pool_client)
            warnings.extend(await self._prepare_tools(session, mcp_servers))
            alias, _ = self._connected_alias(session.options.workspace, result)
            if alias is not None and not (result and result.get("applied")):
                try:
                    await session.set_model(alias)
                except Exception:
                    logger.warning(
                        "Could not switch session %s to %s", session.id, alias, exc_info=True
                    )
                else:
                    switched.append(alias)

        try:
            session = await registry.load(session_id, prepare=prepare, host="acp")
        except BaseException as exc:
            for bridge in attached:
                self._bridges.pop(bridge.session_id, None)
                await bridge.close(finish_open=False)
            raise _load_error(session_id, exc) from exc
        await self._bridges[session.id].flush()
        if result is not None and switched:
            # Kept for the retried /connect, which says what was saved.
            self._mark_connect_result_applied(session.id, result)
        self._defer_bootstrap_updates(session, warnings)
        return LoadSessionResponse(
            modes=self._modes(session), config_options=self._config_options(session)
        )

    # ---- list ----------------------------------------------------------

    async def list_sessions(
        self, cwd: str | None = None, cursor: str | None = None, **kwargs: Any
    ) -> ListSessionsResponse:
        """Root sessions with at least one message, most recent first (see ``list_sessions``).

        Without ``cwd``, the stores of the workspaces this connection has
        named; there is no index of every workspace.
        """
        del kwargs
        if cwd is not None:
            self.registry_for(validate_workspace(cwd, None))

        def live(session_id: str) -> tuple[str, str | None] | None:
            for registry in self._registries.values():
                session = registry.get(session_id)
                if session is not None:
                    return registry.live_info(session).status, session.info.title
            return None

        return await list_sessions(
            self._store_for,
            cwd=cwd,
            cursor=cursor,
            live=live,
            known=[registry.store for registry in self._registries.values()],
        )

    def _store_for(self, workspace: Path) -> SessionStore:
        return self.registry_for(workspace).store

    # ---- close and delete ----------------------------------------------

    async def close_session(self, session_id: str, **kwargs: Any) -> CloseSessionResponse:
        """Close a session; for a child whose parent is live, only stop following it."""
        del kwargs
        session = self.session(session_id)
        bridge = self._bridges.pop(session_id, None)
        self._cancel_client_calls(session_id)
        if session is None and bridge is None:
            raise RequestError.resource_not_found(session_id)
        if session is not None and self._parent_is_live(session):
            if bridge is not None:
                await bridge.close(finish_open=False)
            return CloseSessionResponse()
        if session is not None:
            await session.close()
        if bridge is not None:
            await bridge.close()
        return CloseSessionResponse()

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """``_nooa/session/inject``, ``revoke_inject`` (see ``_inject``), Pool's
        ``_poolside/session_steer`` or ``_pool/session_steer`` (see
        ``_pool_steer``) and ``delete``. Pool's ``_pool/execute_shell`` (its ``!``
        shortcut) is refused with a message saying so.

        ``_nooa/session/delete``: ``sessionId``, optional ``keepFiles`` and ``cwd``.

        ``cwd`` names the workspace whose store holds the session; without
        it the stores of the workspaces this connection has named are searched.
        """
        if method == _INJECT_METHOD:
            return await self._inject(params)
        if method == _REVOKE_METHOD:
            return self._revoke_inject(params)
        dialect = _POOL_STEER_METHODS.get(method)
        if dialect is not None:
            return await self._pool_steer(params, dialect)
        if method == _POOL_SHELL_METHOD:
            # Still "method not found", with a message Pool shows to the user.
            raise RequestError(-32601, _POOL_SHELL_UNSUPPORTED, {"method": f"_{method}"})
        if method != _DELETE_METHOD:
            raise RequestError.method_not_found(f"_{method}")
        session_id = params.get("sessionId")
        if not isinstance(session_id, str):
            raise RequestError.invalid_params({"reason": "sessionId must be a string"})
        cwd = params.get("cwd")
        if cwd is not None:
            # Only the store is needed: the workspace itself may be gone.
            if not isinstance(cwd, str) or not Path(cwd).is_absolute():
                raise RequestError.invalid_params({"cwd": cwd, "reason": "cwd must be absolute"})
            self.registry_for(Path(cwd))
        registry = self._registry_holding(session_id)
        if registry is None:
            raise RequestError.resource_not_found(session_id)
        bridge = self._bridges.pop(session_id, None)
        self._cancel_client_calls(session_id)
        try:
            await registry.delete(session_id, keep_files=bool(params.get("keepFiles")))
        except (SessionNotFoundError, InvalidSessionIdError):
            raise RequestError.resource_not_found(session_id) from None
        if bridge is not None:
            await bridge.close()
        return {}

    async def _inject(self, params: dict[str, Any]) -> dict[str, Any]:
        """``_nooa/session/inject``: ``{sessionId, mode: "queue"|"steer", prompt|text}``.

        ``queue`` submits the message; ``steer`` hands it to the running
        turn's next model call (queued when there is none). Answers
        ``{messageId, delivered: "queued"|"steered"}`` at once. An injected
        message is not a prompt request: Stop leaves it queued.
        """
        session_id = params.get("sessionId")
        if not isinstance(session_id, str):
            raise RequestError.invalid_params({"reason": "sessionId must be a string"})
        mode = params.get("mode")
        if mode not in ("queue", "steer"):
            raise RequestError.invalid_params({"mode": mode, "reason": "mode is queue or steer"})
        text = params.get("text")
        if not isinstance(text, str):
            blocks = params.get("prompt")
            if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
                raise RequestError.invalid_params({"reason": "prompt or text is required"})
            text = self._prompt_text([SimpleNamespace(**block) for block in blocks])
        elif not text.strip():
            raise RequestError.invalid_params({"reason": "Prompt text must not be empty"})
        session, _bridge = self._followed(session_id)
        slash = _slash_invocation(text)
        if slash is not None and slash[0] == "verbosity":
            raise RequestError.invalid_params(
                {"reason": "ACP /verbosity is a local command; send it as session/prompt"}
            )
        try:
            if mode == "steer":
                receipt = await session.steer(text, source=INJECT_SOURCE)
            else:
                receipt = await session.submit(text, source=INJECT_SOURCE)
        except SessionClosedError:
            raise RequestError.resource_not_found(session_id) from None
        self._injects.setdefault(session_id, {})[receipt.item_id] = receipt
        return {"messageId": receipt.item_id, "delivered": receipt.delivered}

    async def _pool_steer(
        self, params: dict[str, Any], dialect: PoolDialect | None = None
    ) -> dict[str, Any]:
        """``_poolside/session_steer``: ``{sessionId, inputId, prompt}`` -> ``{inputId}``.

        Pool 2's ``_pool/session_steer`` has the same params and answer.

        Pool sends what the person types during a running prompt. The text
        is queued for the next turn on ``user_messages``, as ``session/prompt``
        text sent during a turn is: the running turn sees it only as a pending
        message, and the next turn gets it in its notification. A slash
        command is refused, and Pool then sends it as a normal prompt after
        the turn.

        Pool keeps its turn open until the messages it handed over are
        handled, so the open prompt follows this one: it returns only after
        the turn that handles it (``_finish``), and Stop withdraws it if no
        turn took it yet (``cancel``).

        Pool shows the message in the conversation when it sees the steer's
        ``inputId`` in an input event (``pool_input_event``), which the bridge
        sends when a turn takes the message. The answer follows that event,
        as Pool's own agent answers; it also goes out when the message is
        withdrawn or its turn ends without it.
        """
        session_id, input_id = params.get("sessionId"), params.get("inputId")
        if not isinstance(session_id, str) or not isinstance(input_id, str):
            raise RequestError.invalid_params({"reason": "sessionId and inputId are strings"})
        blocks = params.get("prompt")
        if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
            raise RequestError.invalid_params({"reason": "prompt is required"})
        session, bridge = self._followed(session_id)
        text = self._prompt_text([SimpleNamespace(**block) for block in blocks])
        try:
            signed_in = await _take_pasted_sign_in(session, text)
        except SessionClosedError:
            raise RequestError.resource_not_found(session_id) from None
        if signed_in is not None:
            await AtomACPAgent._say(bridge, signed_in)
            return {"inputId": input_id}
        if _slash_invocation(text) is not None:
            raise RequestError.invalid_params(
                {"reason": "A slash command cannot steer a turn; send it after the turn ends"}
            )
        # Only a valid steer says which dialect the client speaks.
        if dialect is not None:
            self._use_pool_dialect(dialect)
        # Queued, not steered, on purpose until the Pool team says whether
        # this request means queue or steer. Handling it at all keeps the
        # message out of Pool's own queue, where Esc drops it.
        try:
            receipt = await session.submit(text, source=SOURCE)
        except SessionClosedError:
            raise RequestError.resource_not_found(session_id) from None
        shown = bridge.client_input_taken(receipt.item_id, input_id)
        if self._open.get(session_id):
            self._followers.setdefault(session_id, []).append((receipt, text))
        request_cancelled = False
        try:
            await _taken_or_settled(
                session,
                receipt.item_id,
                shown,
                was_taken=lambda: bridge.client_input_was_taken(receipt.item_id),
            )
        except asyncio.CancelledError:
            request_cancelled = True
            raise
        finally:
            # Request cancellation does not withdraw its admitted input; it may
            # be consumed later and still needs its original client-ID event.
            bridge.release_client_input_waiter(receipt.item_id, keep_pending=request_cancelled)
        return {"inputId": input_id}

    def _revoke_inject(self, params: dict[str, Any]) -> dict[str, Any]:
        """``_nooa/session/revoke_inject``: ``{sessionId, messageId}`` -> ``{revoked}``."""
        session_id, message_id = params.get("sessionId"), params.get("messageId")
        if not isinstance(session_id, str) or not isinstance(message_id, str):
            raise RequestError.invalid_params({"reason": "sessionId and messageId are strings"})
        session, _bridge = self._followed(session_id)
        # The receipt is dropped only once the withdrawal is done: if its record cannot be
        # written the call fails, and the same message id can be revoked again.
        injects = self._injects.get(session_id, {})
        receipt = injects.get(message_id)
        revoked = receipt is not None and session.withdraw(receipt)
        injects.pop(message_id, None)
        return {"revoked": revoked}

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        del method, params

    async def close(self) -> None:
        """Close every session this process runs and every bridge."""
        bridges = list(self._bridges.values())
        self._bridges.clear()
        for session_id in tuple(self._asks):
            self._cancel_client_calls(session_id)
        for task in list(self._background):
            task.cancel()
        await asyncio.gather(*self._background, return_exceptions=True)
        empty = [
            (registry, session.id)
            for registry in self._registries.values()
            for session in registry.sessions.values()
            if session.parent_id is None
            and session.info.turn_count == 0
            and session.id not in self._connecting
        ]
        await _close_in_order(
            *(registry.close_all for registry in self._registries.values()),
            *(bridge.close for bridge in bridges),
        )
        for registry, session_id in empty:
            await _discard_empty(registry, session_id)

    # ---- prompt and cancel ---------------------------------------------

    async def prompt(self, session_id: str, prompt: list[Any], **kwargs: Any) -> PromptResponse:
        """Run a prompt; it stays open while a sign-in dialog it started is open.

        Clients tie a dialog to the turn it was asked in and drop it when
        that turn ends (T3 does), so whichever way the prompt ended (a turn,
        or a command such as ``/mcp approve``), it answers only after them.
        """
        response = await self._prompt(session_id, prompt, **kwargs)
        if response.stop_reason == "end_turn" and self._sign_ins.get(session_id):
            if not await self._wait_sign_ins(session_id):
                response = PromptResponse(stop_reason="cancelled")
            bridge = self._bridges.get(session_id)
            if bridge is not None:
                await bridge.flush()
        return response

    async def _prompt(self, session_id: str, prompt: list[Any], **kwargs: Any) -> PromptResponse:
        """Run a prompt; a prompt sent while a turn runs is queued behind it.

        The text is submitted on ``user_messages`` and the request waits for
        the outcome of the turn that consumes it: the next turn, or the
        running one if the model takes the pending message from its queue
        (the queues context block lists it). A ``Waiting`` outcome answers
        ``end_turn`` by default (the turns the awaited work starts stream as
        plain updates); with ``end_turn_on_waiting=False`` it keeps the
        request open, and
        so do messages Pool hands over during the prompt (``_pool_steer``)
        until they are handled. Stop answers a waiting
        prompt ``cancelled`` and withdraws its message if no turn took it.
        ``/name`` prompts naming a
        session command run the command. To steer a running turn, clients
        use ``_nooa/session/inject`` with ``mode: "steer"``.
        """
        del kwargs
        session, bridge = self._followed(session_id)
        text, media = self._prompt_parts(prompt)
        try:
            # A pasted sign-in address finishes its sign-in; it never reaches the agent.
            signed_in = await _take_pasted_sign_in(session, text)
            if signed_in is not None:
                if media:
                    signed_in += f"\n\n{PASTED_SIGN_IN_MEDIA_NOTE}"
                return await self._say(bridge, signed_in)
            slash = _slash_invocation(text)
            if slash is None or slash[0] != "connect":
                # The client ran the wizard for this session but did not
                # retry /connect.
                notice = await self._use_connect_result(
                    session, bridge, self._take_connect_result(session)
                )
                if notice:
                    bridge.publish(update_agent_message(text_block(notice + "\n\n")))
            if slash is not None:
                handled = await self._run_command(session, bridge, *slash)
                if handled is not None:
                    return handled
            if self._terminal_auth() and not self._has_model(session):
                self._connecting.add(session.id)
                self._request_connect(session.id, session.options.workspace)
                raise RequestError.auth_required(
                    {"reason": "No model is configured; connect one with `nooa connect`."}
                )
            if not await self._ask_trust(session, bridge):
                await bridge.flush()
                return PromptResponse(stop_reason="cancelled")
            # Refused before anything is admitted, the title request included.
            try:
                for medium in media:
                    item_to_json(medium)
            except ValueError as exc:
                raise RequestError.invalid_params({"reason": str(exc)}) from None
            if text.strip():
                await self._request_title(session, text)
            # A prompt with pictures is one user_messages item: the tuple (text, *pictures).
            receipt = session.send_message(text, media=media, source=SOURCE)
            if self._pool_client:
                bridge.publish(pool_input_event(receipt.item_id, dialects=self._pool_dialects))
            self._prompts.setdefault(session_id, []).append(receipt)
            try:
                return await self._finish(session, bridge, receipt.item_id)
            finally:
                with suppress(ValueError):
                    self._prompts.get(session_id, []).remove(receipt)
        except ItemWithdrawnError:
            await bridge.flush()
            return PromptResponse(stop_reason="cancelled")
        except SessionClosedError:
            raise RequestError.resource_not_found(session_id) from None
        except TurnFailedError as exc:
            return await self._turn_failed(bridge, exc)

    async def _request_title(self, session: Session, text: str) -> None:
        """On a session's first prompt, ask the agent to title it (once per session).

        The request goes on ``system_messages`` (housekeeping, not part of
        the conversation) just before the prompt, so the same turn handles
        both. Agents without that channel, and sessions that already have a
        title or a message, are left alone.
        """
        if session.id in self._title_checked:
            return
        self._title_checked.add(session.id)
        if session.info.title or "system_messages" not in session.channels():
            return
        if any(entry.role == "user" for entry in session.transcript()):
            return
        from nooa_atom.agent.base import session_title_request

        await session.submit(session_title_request(text), channel="system_messages", source="host")

    async def _finish(
        self, session: Session, bridge: ACPEventBridge, item_id: str
    ) -> PromptResponse:
        """Wait for the turn that consumes ``item_id``, then for the prompt's followers.

        Followers are the messages Pool handed over with
        ``_poolside/session_steer`` while this prompt was open, in the order
        they were admitted, including ones admitted while this loop runs.
        Each is waited for as ``item_id`` is (``_finish_item``); the prompt
        returns ``end_turn`` when all are done, and stops at the first
        other answer.
        """
        self._open[session.id] = self._open.get(session.id, 0) + 1
        # Taken now: Stop pops the list but leaves in it the followers a
        # turn took, whose outcome is then the cancelled turn's.
        followers = self._followers.setdefault(session.id, [])
        try:
            response = await self._finish_item(session, bridge, item_id)
            while response.stop_reason == "end_turn" and followers:
                receipt, _text = followers[0]
                try:
                    response = await self._finish_item(session, bridge, receipt.item_id)
                finally:
                    if followers and followers[0][0] is receipt:
                        followers.pop(0)
            return response
        finally:
            self._open[session.id] -= 1
            if not self._open[session.id]:
                # Left over only when the prompt failed: they stay queued.
                del self._open[session.id]
                self._followers.pop(session.id, None)

    async def _finish_item(
        self, session: Session, bridge: ACPEventBridge, item_id: str
    ) -> PromptResponse:
        """Wait for the turn that consumes ``item_id``.

        A ``NeedInput`` is never a dialog: the bridge already sent its
        question as the turn's final message, so it ends the item with
        ``end_turn`` and the person's next prompt answers it as text.
        """
        outcome = await session.outcome(item_id)
        # The bridge closed the open cards when the Session reported a
        # cancel, which happens before this outcome resolves.
        await bridge.flush()
        if isinstance(outcome, TurnCancelledOutcome):
            return PromptResponse(stop_reason="cancelled")
        return PromptResponse(stop_reason="end_turn")

    async def _wait_sign_ins(self, session_id: str) -> bool:
        """Keep the prompt open while the session's sign-in dialogs are open.

        A client drops a dialog when the turn it was asked in ends, so the
        prompt that started a sign-in answers only after it (Submit,
        Dismiss, or the browser coming back). False: Stop ended them.
        """
        stops = self._sign_in_stops.get(session_id, 0)
        while pending := self._sign_ins.get(session_id):
            await asyncio.wait(set(pending))
            if self._sign_in_stops.get(session_id, 0) != stops:
                return False
        return True

    async def _ask_verbosity(self, session: Session, question: str) -> Any:
        """Ask the client to pick a verbosity level in a form of its own.

        Returns the chosen level, ``_DISMISSED``, ``_CANCELLED`` or ``None``
        (see ``_ask_choice``).
        """
        return await self._ask_choice(
            session, question, "verbosity", "Verbosity", _VERBOSITY_HELP, VERBOSITY_LEVELS
        )

    async def _ask_choice(
        self,
        session: Session,
        question: str,
        key: str,
        title: str,
        help_text: str,
        choices: tuple[str, ...],
    ) -> Any:
        """Ask the client to pick one of ``choices`` in a form of its own.

        Pool's ``_poolside/elicitation`` (Pool 2: ``_pool/elicitation``) when
        the client is Pool, else a standard ``elicitation/create`` form when
        the client advertised ``elicitation.form``. Returns the chosen value,
        ``_DISMISSED`` when the person declined or dismissed it, ``_CANCELLED``
        when Stop ended it, or ``None`` when no form could be shown or the
        answer is not one of ``choices``. A failed Pool request turns Pool forms off for this connection.
        """
        conn = self._require_conn()
        via_pool = self._pool_forms
        if via_pool:
            # Pool declines non-string inputs: one required string picker.
            picker = {
                "type": "string",
                "title": title,
                "description": help_text,
                "oneOf": [{"const": choice, "title": choice} for choice in choices],
            }
            params = {
                "sessionId": session.id,
                "mode": "form",
                "message": question,
                "requestedSchema": {
                    "type": "object",
                    "properties": {key: picker},
                    "required": [key],
                },
            }
            # A Pool whose version did not say gets Pool 1's request.
            dialect = self._pool_dialects[0]
            if dialect.form_has_id:
                # Pool 2 requires it: it ties the answer to the request.
                params["elicitationId"] = uuid.uuid4().hex
            request = conn.ext_method(dialect.form_method, params)
        elif self._client_shows_forms():
            field = ElicitationStringPropertySchema(
                type="string",
                title=title,
                description=help_text,
                enum=list(choices),
            )
            schema = ElicitationSchema(properties={key: field}, required=[key])
            request = conn.create_elicitation(
                message=question,
                mode=ElicitationFormSessionMode(session_id=session.id, requested_schema=schema),
            )
        else:
            return None
        response = await self._client_call(session.id, request)
        if response is _CANCELLED:
            return response
        if response is None:
            if via_pool:
                self._pool_forms = False
            return None
        if isinstance(response, dict):
            action, content = response.get("action"), response.get("content")
        else:
            action, content = getattr(response, "action", None), getattr(response, "content", None)
        if action != "accept":
            return _DISMISSED
        value = content.get(key) if isinstance(content, dict) else None
        return value if value in choices else None

    async def _ask_trust(self, session: Session, bridge: ACPEventBridge) -> bool:
        """At a session's first prompt in an untrusted workspace, ask whether to trust it.

        Asked once per root session, only when the workspace's skills or
        model settings are off, the folder can be trusted (not the home
        folder or a filesystem root) and the client can show a form. Yes runs
        ``/trust``; No (or dismissing the form) keeps the session untrusted.
        Returns False when Stop ended the form: the prompt is then cancelled.
        """
        from nooa.workspace_trust import can_trust

        if session.id in self._trust_asked or session.parent_id is not None:
            return True
        self._trust_asked.add(session.id)
        if (
            session.workspace_untrusted_notice() is None
            or not can_trust(session.options.workspace)
            or not (self._pool_forms or self._client_shows_forms())
        ):
            return True
        epoch = self._ask_epochs.get(session.id, 0)
        answer = await self._ask_choice(
            session,
            _TRUST_QUESTION,
            "trust",
            "Trust this folder",
            _TRUST_HELP,
            ("Yes", "No"),
        )
        if answer is _CANCELLED or not self._client_answer_is_current(session, bridge, epoch):
            return False
        if answer != "Yes":
            return True
        try:
            result = await session.invoke_command("trust", "")
        except Exception as exc:
            logger.warning("/trust failed in session %s", session.id, exc_info=True)
            bridge.publish(update_agent_message(text_block(f"/trust failed: {exc}")))
            return True
        bridge.publish(update_agent_message(text_block(result.text)))
        await bridge.flush()
        # Stop during /trust or the flush still cancels the prompt; the trust stays.
        return self._client_answer_is_current(session, bridge, epoch)

    def _terminal_auth(self) -> bool:
        """Whether the client runs ``terminal`` auth methods (it was offered ``nooa connect``)."""
        return supports_terminal_auth(self.client_capabilities)

    def _has_model(self, session: Session) -> bool:
        """Whether ``session`` has a model to talk to: its own, the server's, or a configured one."""
        return bool(session.info.model or self._model or _default_model(session.options.workspace))

    async def _connect_in_terminal(
        self, session: Session, bridge: ACPEventBridge
    ) -> PromptResponse:
        """``/connect`` for a client that runs terminal auth.

        The first ``/connect`` fails with "Authentication required", so the
        client runs ``nooa atom --connect`` (the CLI wizard) in a terminal
        and reconnects. The wizard leaves a result for this session on a
        save; the next ``/connect`` takes it and says what was saved. Without
        a fresh result (none, cancelled, already taken, or older than
        ``RESULT_MAX_AGE``) it asks for authentication again.
        """
        key = terminal_auth.session_key(session.id)
        try:
            result = terminal_auth.consume_result(key)
        except OSError as exc:
            return await self._say(bridge, f"Could not read the result of `nooa connect`: {exc}")
        if result is None:
            self._connecting.add(session.id)
            self._request_connect(session.id, session.options.workspace)
            raise RequestError.auth_required(
                {"reason": "/connect runs `nooa connect` in a terminal."}
            )
        _with_new_secrets(result)
        return await self._say(bridge, await self._use_connect_result(session, bridge, result))

    def _request_connect(self, session_id: str | None, workspace: Path) -> None:
        """Leave a request for the wizard the client is about to run (best effort)."""
        try:
            terminal_auth.record_request(session_id=session_id, workspace=workspace)
        except OSError:
            logger.warning("Could not record the Connect request", exc_info=True)

    def _peek_connect_result(self, key: str) -> dict | None:
        """The wizard's fresh result for ``key`` (left in place), else ``None``."""
        if not self._terminal_auth():
            return None
        try:
            result = terminal_auth.peek_result(key)
        except OSError:
            logger.warning("Could not read the Connect result", exc_info=True)
            return None
        return _with_new_secrets(result)

    def _take_connect_result(self, session: Session) -> dict | None:
        """The wizard's fresh result for ``session`` (taken), else ``None``."""
        if not self._terminal_auth():
            return None
        try:
            result = terminal_auth.consume_result(terminal_auth.session_key(session.id))
        except OSError:
            logger.warning("Could not read the Connect result", exc_info=True)
            return None
        return _with_new_secrets(result)

    def _new_session_result(self, workspace: Path) -> tuple[str | None, dict | None]:
        """A result for a new session in ``workspace``, or one saved with no request."""
        for key in (terminal_auth.workspace_key(workspace), terminal_auth.ANY):
            result = self._peek_connect_result(key)
            if result is not None:
                return key, result
        return None, None

    @staticmethod
    def _discard_connect_result(key: str) -> None:
        try:
            terminal_auth.discard_result(key)
        except OSError:
            logger.warning("Could not remove the Connect result", exc_info=True)

    @staticmethod
    def _mark_connect_result_applied(session_id: str, result: dict) -> None:
        try:
            terminal_auth.mark_applied(terminal_auth.session_key(session_id), result)
        except OSError:
            logger.warning("Could not update the Connect result", exc_info=True)

    async def _apply_connect_result_on_load(self, session: Session, bridge: ACPEventBridge) -> None:
        """Switch a live session the wizard saved a model for, keeping the result for /connect."""
        result = self._peek_connect_result(terminal_auth.session_key(session.id))
        if result is None or result["applied"]:
            return
        alias, _ = self._connected_alias(session.options.workspace, result)
        if alias is None:
            return
        try:
            await session.set_model(alias)
        except SessionClosedError:
            raise RequestError.resource_not_found(session.id) from None
        except Exception:
            logger.warning("Could not switch session %s to %s", session.id, alias, exc_info=True)
            return
        self._mark_connect_result_applied(session.id, result)
        bridge.publish(
            ConfigOptionUpdate(
                session_update="config_option_update",
                config_options=self._config_options(session) or [],
            )
        )

    @staticmethod
    def _connected_alias(workspace: Path, result: dict | None) -> tuple[str | None, str]:
        """The saved alias when ``workspace`` uses the saved entry, else ``None`` and why not.

        The wizard may have saved to a file this workspace does not read,
        or the workspace may configure the same alias itself (its entry
        wins); then the session must not claim to use the saved model.
        """
        if result is None:
            return None, ""
        alias = result["alias"]
        if alias not in model_aliases(workspace):
            return None, f" It is not in the model configuration of {workspace}."
        fingerprint = result.get("fingerprint")
        if fingerprint and fingerprint != _entry_fingerprint(workspace, alias):
            return None, (
                f" {workspace} configures {alias} differently, and its entry takes"
                " precedence, so this session does not switch to it."
            )
        return alias, ""

    async def _use_connect_result(
        self, session: Session, bridge: ACPEventBridge, result: dict | None
    ) -> str:
        """Switch ``session`` to the alias the wizard saved and resend the config options.

        The user just chose that model, so the session uses it from its next
        turn on (as if picked in the model menu). The client is rebuilt even
        when the alias is unchanged: the wizard may have changed its entry.
        A result already applied when the session was loaded only reports.
        Returns the text that says so (empty without a result).
        """
        if result is None:
            return ""
        text = terminal_auth.describe_result(result)
        alias, problem = self._connected_alias(session.options.workspace, result)
        if alias is None:
            text += problem
        elif result.get("applied"):
            # Switched when the session was loaded; a later menu choice stands.
            text += (
                " This session uses it."
                if alias == session.info.model
                else " This session switched to it when it was loaded."
            )
        else:
            try:
                await session.set_model(alias)
            except SessionClosedError:
                raise RequestError.resource_not_found(session.id) from None
            except Exception as exc:
                logger.warning(
                    "Could not switch session %s to %s", session.id, alias, exc_info=True
                )
                text += f" This session could not switch to it: {exc}"
            else:
                text += " This session uses it from now on."
        bridge.publish(
            ConfigOptionUpdate(
                session_update="config_option_update",
                config_options=self._config_options(session) or [],
            )
        )
        return text

    def _client_shows_forms(self) -> bool:
        """Whether the client advertised standard ACP form elicitation."""
        capabilities = self.client_capabilities
        return (
            capabilities is not None
            and capabilities.elicitation is not None
            and capabilities.elicitation.form is not None
        )

    def _client_opens_urls(self) -> bool:
        """Whether MCP sign-ins can go to the client as URL elicitations.

        The client advertised ``elicitation.url``. When its browser cannot
        reach NOOA's loopback listener, the person pastes the address the
        page ended on (``Session.take_pasted_sign_in``).
        """
        capabilities = self.client_capabilities
        return (
            capabilities is not None
            and capabilities.elicitation is not None
            and capabilities.elicitation.url is not None
        )

    def _signs_in_by_form(self) -> bool:
        """Whether MCP sign-ins go to the client as one form: link plus address box.

        The client advertised ``elicitation.form``. Pool keeps the URL flow
        (or the pasted text): its own form dialect is for choices.
        """
        return self._client_shows_forms() and not self._pool_forms

    def _sign_in_uses_form(self, paste: bool) -> bool:
        """Form (link plus address box) or URL elicitation for a sign-in.

        A form for T3 Code (``clientInfo.name`` ``t3-code…``: it shows URL
        elicitations only in its settings), for a sign-in whose browser
        return nothing catches (the address must be pasted), and for a client
        without URL elicitation. Otherwise the client's own link dialog.
        """
        if not self._signs_in_by_form():
            return False
        # TODO: drop the t3-code check once T3 shows URL elicitations in the thread.
        if not self._client_opens_urls() or self._client_name.startswith("t3-code"):
            return True
        return paste

    def _install_url_sign_in(self, session: Session) -> None:
        """Hand the session's MCP sign-ins to the client as a form or URL elicitation, if it can.

        Root sessions only: a child session's MCP servers keep the pasted
        sign-in (``/mcp auth``), since its sign-in prompt has no client
        session of its own to go to.
        """
        if session.parent_id is not None or not (
            self._signs_in_by_form() or self._client_opens_urls()
        ):
            return
        servers = session.mcp_servers()
        install = getattr(servers, "set_url_sign_in", None)
        if not callable(install):
            return

        def handler(name: str, url: str, paste: bool) -> None:
            if self._sign_in_uses_form(paste):
                sign_in = self._form_sign_in(session, servers, name, url, paste)
            else:
                sign_in = self._url_sign_in(session, servers, name, url, paste)
            task = self._spawn(sign_in, name="nooa-acp-mcp-sign-in")
            # The open prompt waits for it: clients tie a dialog to the turn
            # it was asked in and drop it when that turn ends (T3 does).
            pending = self._sign_ins.setdefault(session.id, set())
            pending.add(task)
            task.add_done_callback(pending.discard)

        install(handler)

    async def _url_sign_in(
        self, session: Session, servers: Any, name: str, url: str, paste: bool = False
    ) -> None:
        """Ask the client to open a sign-in link, then report how the sign-in ended.

        The link dialog stays open while the sign-in waits. The sign-in
        ending first (the loopback listener, a pasted prompt, its timeout, or
        a revoke) withdraws the dialog with ``$/cancel_request``, so a later
        dismissal of it cannot stop another sign-in. accept: wait for the
        sign-in. Then send ``elicitation/complete`` and publish the outcome
        (a paste's prompt already showed it). decline/cancel (or Stop):
        cancel the sign-in. A failed request: publish the paste instructions.
        ``paste``: no listener catches the browser's return, so the paste is
        not optional.
        """
        from nooa_atom.skills.mcp_servers import paste_hint, paste_sign_in_text

        conn = self._require_conn()
        elicitation_id = uuid.uuid4().hex
        request = conn.create_elicitation(
            message=f"Sign in to MCP server {name!r}. {paste_hint(paste)}",
            mode=ElicitationUrlSessionMode(
                session_id=session.id, elicitation_id=elicitation_id, url=url
            ),
        )
        waiter = asyncio.ensure_future(servers.wait_sign_in(name))
        try:
            ask = asyncio.ensure_future(self._client_call(session.id, _withdrawable(conn, request)))
            try:
                await asyncio.wait({ask, waiter}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                if not ask.done():
                    # The sign-in ended first (or this task was cancelled):
                    # withdraw the dialog; a late answer is dropped.
                    ask.cancel()
                    await asyncio.gather(ask, return_exceptions=True)
            if not waiter.done():
                response = ask.result()
                if response is None:
                    await self._publish_text(session, paste_sign_in_text(name, url, paste))
                    return
                action = (
                    response.get("action")
                    if isinstance(response, dict)
                    else getattr(response, "action", None)
                )
                if response is _CANCELLED or action != "accept":
                    # Not when a pasted address finished it while the prompt was open.
                    if await servers.cancel_sign_in(name):
                        await self._publish_text(
                            session, f"Sign-in to MCP server {name!r} cancelled."
                        )
                    return
                await asyncio.wait({waiter})
        except asyncio.CancelledError:
            # Stop ends the sign-in too, as decline does.
            await servers.cancel_sign_in(name)
            raise
        finally:
            if not waiter.done():
                waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
        try:
            await conn.complete_elicitation(elicitation_id=elicitation_id)
        except Exception:
            logger.warning("elicitation/complete failed in session %s", session.id, exc_info=True)
        await self._publish_sign_in_outcome(session, servers, name, waiter)

    async def _form_sign_in(
        self, session: Session, servers: Any, name: str, url: str, paste: bool
    ) -> None:
        """Show one sign-in form: the link and a box for the address the browser ended on.

        The form stays open while the sign-in waits. The loopback listener
        (or a pasted prompt) finishing it first withdraws the form with
        ``$/cancel_request``. accept with an address finishes the sign-in
        like a pasted prompt; an empty or wrong address says so and shows the
        form again (up to ``_SIGN_IN_FORMS`` times, then the sign-in waits
        with the paste instructions). decline/cancel (or Stop): cancel the
        sign-in. A failed request: publish the paste instructions.
        """
        from nooa_atom.skills.mcp_servers import paste_sign_in_text

        conn = self._require_conn()
        message, schema = _sign_in_form(name, url, paste)
        # Once per sign-in, not per form: the thread shows a clickable link
        # where the form (plain text in some clients) may not.
        waiter = asyncio.ensure_future(servers.wait_sign_in(name))
        try:
            # Inside the try: Stop while it flushes cancels the sign-in too.
            await self._publish_text(session, _sign_in_link_text(name, url))
            for _ in range(_SIGN_IN_FORMS):
                request = _withdrawable(conn, _form_elicitation(conn, session.id, message, schema))
                ask = asyncio.ensure_future(self._client_call(session.id, request))
                try:
                    await asyncio.wait({ask, waiter}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    if not ask.done():
                        # The sign-in ended first (or this task was cancelled):
                        # withdraw the form; a late answer is dropped.
                        ask.cancel()
                        await asyncio.gather(ask, return_exceptions=True)
                if not ask.done() or ask.cancelled() or waiter.done():
                    # Clients may ignore $/cancel_request (T3 does): say the
                    # form left open can go.
                    await self._publish_sign_in_outcome(
                        session, servers, name, waiter, extra=_FORM_LEFT_OPEN
                    )
                    return
                response = ask.result()
                if response is None:
                    await self._publish_text(session, paste_sign_in_text(name, url, paste))
                    return
                if isinstance(response, dict):
                    action, content = response.get("action"), response.get("content")
                else:
                    action = getattr(response, "action", None)
                    content = getattr(response, "content", None)
                if response is _CANCELLED or action != "accept":
                    # Not when a pasted address finished it while the form was open.
                    if await servers.cancel_sign_in(name):
                        await self._publish_text(
                            session, f"Sign-in to MCP server {name!r} cancelled."
                        )
                    return
                value = content.get(_SIGN_IN_FIELD) if isinstance(content, dict) else None
                address = value.strip() if isinstance(value, str) else ""
                if address and servers.pasted_sign_in_name(address) == name:
                    outcome = await servers.pasted_sign_in(address)
                    servers.finished_by_paste(name)  # read once: this form reports it
                    if outcome is not None:
                        await self._publish_text(session, outcome)
                        return
                await asyncio.sleep(0)  # the listener may have finished it meanwhile
                if waiter.done():
                    await self._publish_sign_in_outcome(session, servers, name, waiter)
                    return
                if address:
                    note = (
                        f"That isn't the address the sign-in of MCP server {name!r} "
                        "ended on. After you sign in, copy the whole address from the "
                        "browser's address bar and paste it again."
                    )
                else:
                    note = (
                        f"The sign-in of MCP server {name!r} hasn't finished yet. Sign in "
                        "in the browser first; paste the address only if the page doesn't load."
                    )
                await self._publish_text(session, note)
            await self._publish_text(session, paste_sign_in_text(name, url, paste))
            await self._publish_sign_in_outcome(session, servers, name, waiter)
        except asyncio.CancelledError:
            # Stop ends the sign-in too, as decline does.
            await servers.cancel_sign_in(name)
            raise
        finally:
            if not waiter.done():
                waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)

    async def _publish_sign_in_outcome(
        self,
        session: Session,
        servers: Any,
        name: str,
        waiter: asyncio.Future[Any],
        *,
        extra: str = "",
    ) -> None:
        """Publish how a sign-in ended (a pasted prompt already showed its own).

        ``extra``: a sentence added after the outcome.
        """
        try:
            text = await asyncio.shield(waiter)
        except Exception as exc:
            text = f"MCP server {name!r} did not connect after the sign-in: {exc}"
        if not servers.finished_by_paste(name):
            await self._publish_text(session, f"{text} {extra}" if extra else text)

    async def _publish_text(self, session: Session, text: str) -> None:
        bridge = self._bridges.get(session.id)
        if bridge is None:
            return
        bridge.publish(update_agent_message(text_block(text)))
        with suppress(Exception):
            await bridge.flush()

    def _client_answer_is_current(
        self, session: Session, bridge: ACPEventBridge, epoch: int
    ) -> bool:
        return (
            self._bridges.get(session.id) is bridge
            and self.session(session.id) is session
            and self._ask_epochs.get(session.id, 0) == epoch
        )

    def _cancel_client_calls(self, session_id: str) -> None:
        # Invalidate answers even if a client coroutine swallows cancellation.
        self._ask_epochs[session_id] = self._ask_epochs.get(session_id, 0) + 1
        for task in tuple(self._asks.get(session_id, ())):
            task.cancel()

    async def _client_call(self, session_id: str, request: Any) -> Any:
        """Await a request to the client that session/cancel can stop.

        Returns the response, ``_CANCELLED`` when cancelled, or ``None`` when
        the client failed it (the caller falls back to text).
        """
        epoch = self._ask_epochs.get(session_id, 0)
        task = asyncio.ensure_future(request)
        tasks = self._asks.setdefault(session_id, set())
        tasks.add(task)
        try:
            answer = await task
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise asyncio.CancelledError
            if self._ask_epochs.get(session_id, 0) != epoch:
                return _CANCELLED
            return answer
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if task.cancelled() and not (current is not None and current.cancelling()):
                return _CANCELLED
            raise
        except Exception:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise asyncio.CancelledError from None
            if self._ask_epochs.get(session_id, 0) != epoch:
                return _CANCELLED
            logger.warning("The client failed a request in session %s", session_id, exc_info=True)
            return None
        finally:
            tasks.discard(task)
            if not tasks and self._asks.get(session_id) is tasks:
                del self._asks[session_id]

    async def _turn_failed(self, bridge: ACPEventBridge, exc: TurnFailedError) -> PromptResponse:
        """Map a failed turn: generation limits are stop reasons, anything else an error."""
        await bridge.flush()  # includes the "Unfinished" cards for the failed turn
        error = getattr(exc, "error", None) or exc.__cause__ or exc
        message = str(error)
        if isinstance(error, GenerationError):
            # The messages CodeActStrategy raises, from its own constants.
            # max_retries ("failed after N errors") is repeated invalid output,
            # not a limit on turn requests, so it stays an error.
            if OUTPUT_TOKENS_EXHAUSTED_MESSAGE in message:
                return PromptResponse(stop_reason="max_tokens")
            if _MAX_ITERATIONS.search(message):
                return PromptResponse(stop_reason="max_turn_requests")
        raise RequestError(-32603, message, {"details": message}) from exc

    async def _run_command(
        self, session: Session, bridge: ACPEventBridge, name: str, raw_args: str
    ) -> PromptResponse | None:
        """Run ``/name args``; ``None`` when it is not a command, so the text is a prompt."""
        if name == "verbosity":
            level = raw_args.strip().lower()
            if not level:
                return await self._pick_verbosity(session, bridge)
            elif level not in VERBOSITY_LEVELS:
                message = "Usage: /verbosity silent|concise|verbose"
            else:
                try:
                    await self._set_verbosity(session, bridge, level)
                except RequestError as exc:
                    return await self._say(
                        bridge, f"/verbosity: could not save setting: {exc.data}"
                    )
                bridge.publish(
                    ConfigOptionUpdate(
                        session_update="config_option_update",
                        config_options=self._config_options(session) or [],
                    )
                )
                message = f"ACP verbosity: {bridge.verbosity}."
            return await self._say(bridge, message)
        if name == RECOVER.name:
            return await self._say(bridge, await self._recover(session, raw_args))
        if name == "connect" and self._terminal_auth():
            return await self._connect_in_terminal(session, bridge)
        if name not in {command.name for command in session.commands()}:
            if name == "connect":
                message = _CONNECT_TEXT
            elif name in RESERVED_COMMAND_NAMES:
                available = ", ".join(f"/{command.name}" for command in session.commands())
                message = (
                    f"NOOA /{name} is not available through ACP yet. "
                    f"Commands here: {available or 'none'}."
                )
            else:
                return None
            return await self._say(bridge, message)
        try:
            with _trace_scope(session):
                result = await session.invoke_command(name, raw_args)
        except CoercionError as exc:
            message = f"/{name}: {exc.message}"
            if exc.hint:
                message += f"\n\nUsage: `/{name} {exc.hint}`"
            return await self._say(bridge, message)
        except (GenerationError, SessionClosedError, TurnFailedError):
            raise
        except Exception as exc:
            # Command bodies are third-party code from workspace and installed
            # skills; a failure is the command's, not a protocol error.
            logger.warning(
                "Slash command /%s failed in session %s", name, session.id, exc_info=True
            )
            return await self._say(bridge, f"/{name} failed: {exc}")
        if result.confirm is not None:
            return await self._confirm_command(session, bridge, result)
        if result.output_to_agent:
            if not result.text.strip():
                # An empty message would spend a turn on nothing (and some
                # providers reject empty content); ending silently hides that
                # the command ran at all.
                return await self._say(
                    bridge, f"/{name} produced no output, so nothing was sent to the agent."
                )
            channels = session.channels()
            channel = "slash_commands" if "slash_commands" in channels else "user_messages"
            receipt = await session.submit(result.text, channel=channel, source=SOURCE)
            return await self._finish(session, bridge, receipt.item_id)
        return await self._say(bridge, result.text)

    async def _confirm_command(
        self, session: Session, bridge: ACPEventBridge, result: CommandResult
    ) -> PromptResponse:
        """Ask the person a command's yes/no question with ``session/request_permission``.

        The review is the tool call's content; Approve runs the command's
        action, Cancel (or dismissing it) does not. A client that fails the
        request gets the command's text, which says how to go on without the
        question (``/mcp approve NAME CODE``). Neither the question nor its
        answer enters the agent.
        """
        confirm = result.confirm
        assert confirm is not None
        epoch = self._ask_epochs.get(session.id, 0)
        tool_call_id = f"confirm-{confirm.id}"
        conn = self._require_conn()
        request = conn.request_permission(
            session_id=session.id,
            tool_call=ToolCallUpdate(
                tool_call_id=tool_call_id,
                title=confirm.title,
                kind="other",
                status="pending",
                # The question says what Approve does (e.g. connect, running a local process).
                content=[tool_content(text_block(f"{confirm.review}\n\n{confirm.question}"))],
            ),
            options=[
                PermissionOption(option_id="approve", name="Approve", kind="allow_once"),
                PermissionOption(option_id="cancel", name="Cancel", kind="reject_once"),
            ],
        )
        # Stop withdraws the question ($/cancel_request); the answer stays "no".
        response = await self._client_call(session.id, _withdrawable(conn, request))
        if response is _CANCELLED or not self._client_answer_is_current(session, bridge, epoch):
            # A closing session already dropped the question.
            with suppress(SessionClosedError):
                await session.answer_command(confirm.id, False)
            await bridge.flush()
            return PromptResponse(stop_reason="cancelled")
        if response is None:
            await session.answer_command(confirm.id, False)
            return await self._say(bridge, result.text)
        outcome = getattr(response, "outcome", None)
        yes = getattr(outcome, "outcome", None) == "selected" and (
            getattr(outcome, "option_id", None) == "approve"
        )
        try:
            answered = await session.answer_command(confirm.id, yes)
        except Exception as exc:
            logger.warning(
                "A command's confirmation failed in session %s", session.id, exc_info=True
            )
            answered = CommandResult(text=f"Confirmation failed: {exc}", failed=True)
        status = "completed" if yes and not answered.failed else "failed"
        bridge.publish(update_tool_call(tool_call_id, status=status))
        if not self._client_answer_is_current(session, bridge, epoch):
            # Stop came while the action ran: what it did stays done (the card says so).
            await bridge.flush()
            return PromptResponse(stop_reason="cancelled")
        if answered.confirm is not None:
            return await self._confirm_command(session, bridge, answered)
        return await self._say(bridge, answered.text)

    async def _pick_verbosity(self, session: Session, bridge: ACPEventBridge) -> PromptResponse:
        """Ask the client locally; neither the command nor its answer enters the agent."""
        question = f"ACP verbosity: {bridge.verbosity}. Choose activity detail."
        epoch = self._ask_epochs.get(session.id, 0)
        level = await self._ask_verbosity(session, question)
        if not self._client_answer_is_current(session, bridge, epoch):
            return PromptResponse(stop_reason="cancelled")
        if level is _CANCELLED:
            await bridge.flush()
            return PromptResponse(stop_reason="cancelled")
        if level is None:
            return await self._say(
                bridge,
                f"ACP verbosity: {bridge.verbosity}. Usage: /verbosity silent|concise|verbose",
            )
        if level is _DISMISSED:
            return await self._say(bridge, f"ACP verbosity unchanged: {bridge.verbosity}.")
        # Reuse local dispatch for validation, confirmation and config-picker sync.
        response = await self._run_command(session, bridge, "verbosity", level)
        assert response is not None
        return response

    async def _recover(self, session: Session, raw_args: str) -> str:
        """``/recover``: over the store that holds ``session``, for its workspace."""
        registry = self._registry_holding(session.id)
        if registry is None:
            return "/recover failed: this session's store is not known here."
        open_here = {
            session_id for known in self._registries.values() for session_id in known.sessions
        }
        try:
            return await asyncio.to_thread(
                recover,
                registry.store,
                session.info.workspace or None,
                raw_args,
                open_here=open_here,
            )
        except Exception as exc:
            logger.warning("/recover failed in session %s", session.id, exc_info=True)
            return f"/recover failed: {exc}"

    @staticmethod
    async def _say(bridge: ACPEventBridge, message: str) -> PromptResponse:
        if message:
            bridge.publish(update_agent_message(text_block(message)))
        await bridge.flush()
        return PromptResponse(stop_reason="end_turn")

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        """Stop the running turn. The bridge closes its cards when the Session reports it."""
        del kwargs
        session = self.session(session_id)
        if session is None or session_id not in self._bridges:
            return  # a notification: nothing to answer
        self._cancel_client_calls(session_id)
        # Stop also ends the sign-in dialogs the open prompt waits for.
        if pending := self._sign_ins.get(session_id):
            self._sign_in_stops[session_id] = self._sign_in_stops.get(session_id, 0) + 1
            for task in list(pending):
                task.cancel()
        # A prompt request must be answered: a prompt whose message no turn
        # took is withdrawn and returns "cancelled"; the one the running turn
        # took returns "cancelled" with it. Injected messages stay queued.
        # A withdrawal whose record could not be written leaves its prompt queued. Its receipt
        # is kept apart from the open prompts, because the prompt request may end (the session
        # cancels it) while its message is still queued. Another Stop tries again; the receipt
        # goes once the message is withdrawn or a turn has taken it.
        tracked = self._prompts.get(session_id, [])
        failed = self._unwithdrawn.pop(session_id, [])
        still_failed: list[Receipt] = []
        for receipt in [*failed, *(r for r in tracked if r not in failed)]:
            try:
                session.withdraw(receipt)
            except Exception:
                logger.warning(
                    "Stop could not withdraw a queued prompt; it stays queued", exc_info=True
                )
                still_failed.append(receipt)
                continue
            with suppress(ValueError):
                tracked.remove(receipt)
        if still_failed:
            self._unwithdrawn[session_id] = still_failed
        if not tracked:
            self._prompts.pop(session_id, None)
        # Messages Pool handed over during the prompt go with it: the ones
        # no turn took are withdrawn, so they do not run with no prompt
        # open, and listed, so none is lost silently.
        # A follower whose withdrawal could not be recorded stays queued. Its receipt joins the
        # ones another Stop tries again, and this Stop still cancels the running turn.
        stopped: list[str] = []
        for receipt, text in self._followers.pop(session_id, []):
            try:
                if session.withdraw(receipt):
                    stopped.append(text)
            except Exception:
                logger.warning(
                    "Stop could not withdraw a queued message; it stays queued", exc_info=True
                )
                self._unwithdrawn.setdefault(session_id, []).append(receipt)
        if stopped:
            listed = "\n".join(f"- {text}" for text in stopped)
            self._bridges[session_id].publish(
                update_agent_message(
                    text_block(f"Stopped before these messages were handled:\n\n{listed}")
                )
            )
        await session.cancel(by="user")

    # ---- modes and models ----------------------------------------------

    async def set_session_mode(
        self, session_id: str, mode_id: str, **kwargs: Any
    ) -> SetSessionModeResponse:
        """Set the permission mode. Only ``auto`` exists until tools can ask first."""
        del kwargs
        session, _bridge = self._followed(session_id)
        if mode_id not in {mode.id for mode in _MODES}:
            raise RequestError.invalid_params(
                {"modeId": mode_id, "reason": "Unknown mode; this agent offers 'auto' only"}
            )
        await session.set_mode(mode_id)
        return SetSessionModeResponse()

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kwargs: Any
    ) -> SetSessionConfigOptionResponse:
        """Set a model, reasoning level, or ACP-local activity verbosity."""
        del kwargs
        session, _bridge = self._followed(session_id)
        if config_id == "verbosity":
            if not isinstance(value, str) or value not in VERBOSITY_LEVELS:
                raise RequestError.invalid_params(
                    {
                        "configId": config_id,
                        "value": value,
                        "reason": "Use silent, concise, or verbose",
                    }
                )
            await self._set_verbosity(session, _bridge, value)
            return SetSessionConfigOptionResponse(
                config_options=self._config_options(session) or []
            )
        if config_id == "reasoning" and isinstance(value, str):
            await self._set_reasoning(session, value)
            return SetSessionConfigOptionResponse(
                config_options=self._config_options(session) or []
            )
        if config_id != "model" or not isinstance(value, str):
            raise RequestError.invalid_params(
                {"configId": config_id, "reason": "Unknown configuration option"}
            )
        try:
            await session.set_model(value)
        except SessionClosedError:
            raise RequestError.resource_not_found(session_id) from None
        except Exception as exc:
            raise RequestError.invalid_params(
                {"configId": config_id, "value": value, "reason": str(exc)}
            ) from exc
        return SetSessionConfigOptionResponse(config_options=self._config_options(session) or [])

    async def _set_verbosity(self, session: Session, bridge: ACPEventBridge, level: str) -> None:
        followed, current_bridge = self._followed(session.id)
        if followed is not session or current_bridge is not bridge:
            raise RequestError.resource_not_found(session.id)
        # Save only this key at project scope, retaining unrelated settings.
        # A failed write must not report a successful persistent change.
        try:
            # Match existing workspace controls: this small local write and
            # bridge update have no await between them, so concurrent ACP
            # requests in this process cannot reorder persistence/application.
            write_settings_updates(
                {("atom", "verbosity"): level}, workspace=session.options.workspace
            )
        except Exception as exc:
            raise RequestError.internal_error(
                {"reason": f"Could not save ACP verbosity: {exc}"}
            ) from exc
        bridge.set_verbosity(level)

    @staticmethod
    async def _set_reasoning(session: Session, level: str) -> None:
        """Select a reasoning level the session's model declares (``Session.set_reasoning``).

        The level applies from the next model call on; switching the model
        later starts from that alias's default again.
        """
        try:
            await session.set_reasoning(None if level == DEFAULT_REASONING else level)
        except SessionClosedError:
            raise RequestError.resource_not_found(session.id) from None
        except ValueError as exc:
            raise RequestError.invalid_params(
                {"configId": "reasoning", "value": level, "reason": str(exc)}
            ) from exc

    def _config_options(self, session: Session) -> list[Any] | None:
        """The model select option (the registry's aliases plus the current model),
        a reasoning option when the current client declares levels, and ACP verbosity."""
        options: list[Any] = []
        current = session.info.model or self._model or _default_model(session.options.workspace)
        aliases = model_aliases(session.options.workspace)
        if current and current not in aliases:
            aliases = [current, *aliases]
        if current and aliases:
            options.append(
                SessionConfigOptionSelect(
                    id="model",
                    name="Model",
                    category="model",
                    description="The model this session uses from its next turn on.",
                    type="select",
                    current_value=current,
                    options=[
                        SessionConfigSelectOption(value=alias, name=alias) for alias in aliases
                    ],
                )
            )
        reasoning = self._reasoning_option(session)
        if reasoning is not None:
            options.append(reasoning)
        bridge = self._bridges.get(session.id)
        options.append(
            SessionConfigOptionSelect(
                id="verbosity",
                name="Verbosity",
                description="ACP activity detail only; does not change the agent or its reasoning.",
                type="select",
                current_value=bridge.verbosity if bridge is not None else "verbose",
                options=[
                    SessionConfigSelectOption(value=level, name=level.title())
                    for level in VERBOSITY_LEVELS
                ],
            )
        )
        return options

    @staticmethod
    def _reasoning_option(session: Session) -> Any | None:
        """The reasoning select option: the client's declared levels, or nothing.

        Offered only when the client declares levels and either a level was
        chosen or the route has a default; otherwise there is no honest
        current value to show.
        """
        model = session.model_info()
        levels = model.reasoning_levels
        if not levels:
            return None
        default_name = (
            f"Model default ({model.reasoning_default})"
            if model.reasoning_default
            else "Model default"
        )
        return SessionConfigOptionSelect(
            id="reasoning",
            name="Reasoning",
            category="thought_level",
            description="How much the model reasons before answering, from its next call on.",
            type="select",
            current_value=model.reasoning_level or DEFAULT_REASONING,
            options=[
                SessionConfigSelectOption(value=DEFAULT_REASONING, name=default_name),
                *(SessionConfigSelectOption(value=level, name=level) for level in levels),
            ],
        )

    def _followed(self, session_id: str) -> tuple[Session, ACPEventBridge]:
        session = self.session(session_id)
        bridge = self._bridges.get(session_id)
        if session is None or bridge is None:
            raise RequestError.resource_not_found(session_id)
        return session, bridge

    # ---- helpers -------------------------------------------------------

    def bridge(self, session_id: str) -> ACPEventBridge:
        """The bridge of a session this adapter follows; resource-not-found otherwise."""
        bridge = self._bridges.get(session_id)
        if bridge is None:
            raise RequestError.resource_not_found(session_id)
        return bridge

    def _attach(self, session: Session) -> ACPEventBridge:
        conn = self._require_conn()
        bridge = ACPEventBridge(session, conn, resolve_child=self.session)
        if self._pool_dialects:
            bridge.pool_dialects = self._pool_dialects
        bridge.set_verbosity(load_acp_verbosity(session.options.workspace))
        self._bridges[session.id] = bridge
        session.waiting_ends_outcome = self._end_turn_on_waiting

        def on_update(update: Any) -> None:
            if isinstance(update, CommandsChangedUpdate):
                bridge.publish(
                    _available_commands_update(update.commands, terminal=self._terminal_auth())
                )
            elif getattr(update, "kind", None) == "closed":
                if self._bridges.get(session.id) is bridge:
                    del self._bridges[session.id]
                    self._cancel_client_calls(session.id)
                unsubscribe()

        unsubscribe = session.subscribe(on_update)
        return bridge

    def _parent_is_live(self, session: Session) -> bool:
        return session.parent_id is not None and self.session(session.parent_id) is not None

    def _require_conn(self) -> Client:
        if self._conn is None:
            raise RequestError.internal_error({"reason": "ACP client is not connected"})
        return self._conn

    def _agent_spec_for(self, root: Path) -> str:
        if self._agent_spec:
            return canonical_agent_spec(self._agent_spec)
        from nooa_atom.workspace.options import AtomOptions

        configured = AtomOptions.load(root).agent_spec
        return canonical_agent_spec(configured) if configured else ATOM_AGENT

    def _modes(self, session: Session) -> SessionModeState:
        return SessionModeState(current_mode_id=session.info.mode or "auto", available_modes=_MODES)

    async def _prepare_tools(self, session: Session, mcp_servers: list[Any] | None) -> list[str]:
        """Give a new or loaded session its tools; return warnings.

        Runs in the registry's ``prepare`` step, before any turn. The
        agent's own set-up runs first (an Atom agent connects the MCP
        servers its workspace remembers), then the MCP servers the client
        sent are registered as ``mcp.<name>``. A name that collides with
        one the agent provides (``shell``, ``repo``) is skipped with a
        warning, so the session stays usable instead of failing.
        """
        # Before the agent's set-up: it may connect servers that need a sign-in.
        self._install_url_sign_in(session)
        warnings = await session.prepare_tools()
        tools, mcp_warnings = await self._create_mcp_tools(mcp_servers)
        warnings.extend(mcp_warnings)
        failed = await session.register_tools({f"mcp.{name}": tool for name, tool in tools.items()})
        warnings.extend(
            f"MCP server {name!r} was not registered: {failed[f'mcp.{name}']}"
            for name in tools
            if f"mcp.{name}" in failed
        )
        return warnings

    async def _create_mcp_tools(
        self,
        mcp_servers: list[Any] | None,
    ) -> tuple[dict[str, MCPTool], tuple[str, ...]]:
        servers = list(mcp_servers or [])
        supported_types = (McpServerStdio, HttpMcpServer, SseMcpServer)
        tools: dict[str, MCPTool] = {}
        warnings: list[str] = []
        seen_names: set[str] = set()
        for server in servers:
            name = getattr(server, "name", "<unnamed>")
            if not isinstance(server, supported_types):
                warnings.append(
                    f"MCP server {name!r} was not loaded: unsupported ACP server type "
                    f"{type(server).__name__}."
                )
                continue
            if name in seen_names:
                warnings.append(
                    f"MCP server {name!r} was not loaded: another server has the same name."
                )
                continue
            seen_names.add(name)
            try:
                if isinstance(server, McpServerStdio):
                    env = {item.name: item.value for item in server.env}
                    tools[name] = await MCPManager.create_stdio_server(
                        name,
                        command=server.command,
                        args=server.args,
                        env=env,
                    )
                elif isinstance(server, (HttpMcpServer, SseMcpServer)):
                    headers = {item.name: item.value for item in server.headers}
                    tools[name] = await MCPManager.create_url_server(
                        name,
                        server.url,
                        headers=headers,
                        transport=(
                            "streamable-http" if isinstance(server, HttpMcpServer) else "sse"
                        ),
                    )
            except Exception as exc:
                warnings.append(f"MCP server {name!r} was not loaded: {exc}")
        return tools, tuple(warnings)

    def _defer_bootstrap_updates(self, session: Session, warnings: list[str]) -> None:
        """Send commands and startup warnings after the response can reach clients such as Zed."""
        bridge = self._bridges.get(session.id)
        if bridge is None:
            return

        async def publish() -> None:
            await asyncio.sleep(0)
            bridge.publish_best_effort(
                _available_commands_update(session.commands(), terminal=self._terminal_auth())
            )
            notice = session.workspace_untrusted_notice()
            if notice:
                bridge.publish_best_effort(update_agent_message(text_block(notice)))
            if warnings:
                details = "\n".join(f"- {warning}" for warning in warnings)
                bridge.publish_best_effort(
                    update_agent_message(
                        text_block(
                            "NOOA started with configuration warnings. The session is still "
                            f"usable.\n\n{details}"
                        )
                    )
                )
            await bridge.flush()

        self._spawn(publish(), name="nooa-acp-bootstrap")

    def _spawn(self, coroutine: Any, *, name: str) -> asyncio.Task[Any]:
        task = asyncio.ensure_future(coroutine)
        task.set_name(name)
        self._background.add(task)

        def finished(done: asyncio.Task[None]) -> None:
            self._background.discard(done)
            if not done.cancelled() and done.exception() is not None:
                logger.debug("%s failed", name, exc_info=done.exception())

        task.add_done_callback(finished)
        return task

    @staticmethod
    def _replay(bridge: ACPEventBridge, session: Session, *, pool: bool = False) -> None:
        """Queue the transcript as user and agent message chunks on the bridge.

        For Pool, each user message is followed by its input event, as Pool's
        own agent replays them.
        """
        for entry in session.transcript():
            if entry.role == "cancelled":
                by = entry.content.removeprefix("Stopped by ").strip() or "user"
                content = cancel_text(by)
            else:
                content = entry.content
            # Each update is a chunk and ACP has no end-of-message marker, so
            # two entries from one speaker in a row would join into one
            # bubble. End each entry with a newline to keep them apart.
            content = content if content.endswith("\n") else content + "\n"
            block = text_block(content)
            bridge.publish(
                update_user_message(block) if entry.role == "user" else update_agent_message(block)
            )
            if pool and entry.role == "user" and entry.item_id:
                bridge.publish(pool_input_event(entry.item_id, dialects=bridge.pool_dialects))

    @staticmethod
    def _prompt_parts(prompt: list[Any], *, images: bool = True) -> tuple[str, list[Image]]:
        """A prompt's text and its pictures, in order. A prompt needs at least one of the two."""
        parts: list[str] = []
        media: list[Image] = []
        for block in prompt:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                parts.append(block.text)
            elif block_type == "resource_link":
                parts.append(f"Resource {block.name}: {block.uri}")
            elif block_type == "image" and images:
                data = getattr(block, "data", None)
                media_type = getattr(block, "mime_type", None) or getattr(block, "mimeType", None)
                if not isinstance(data, str) or not data or not isinstance(media_type, str):
                    raise RequestError.invalid_params(
                        {"reason": "An image block needs base64 data and a mimeType"}
                    )
                media.append(
                    Image(data_url=f"data:{media_type};base64,{data}", media_type=media_type)
                )
            else:
                raise RequestError.invalid_params(
                    {"reason": f"Unsupported prompt content type: {block_type!r}"}
                )
        text = "\n\n".join(parts)
        if not text.strip() and not media:
            raise RequestError.invalid_params({"reason": "Prompt text must not be empty"})
        return text, media

    @classmethod
    def _prompt_text(cls, prompt: list[Any]) -> str:
        """The text of a prompt that may not carry pictures (a steer or an injected message)."""
        return cls._prompt_parts(prompt, images=False)[0]


def _trace_as(session: Session) -> None:
    """Make the ACP session id the trace session of the session's turns.

    Turns run in the session's own loop context, so the id is set there by
    a loop hook, and also in the calling request's context. The loop's
    context is a fresh one, so the tracing hooks (kept in a context variable
    where tracing was enabled) are registered there too; without that the
    turns produce no spans at all. A child session is not traced here: the
    registry continues its creator's trace (``session.tracing``).
    """
    try:
        import nooa.tracing as tracing
    except ImportError:
        return

    def enter() -> None:
        tracing.set_session(session.id)
        tracing.register_hooks_in_current_context()

    session.add_loop_context_hook(enter)
    tracing.set_session(session.id)


def _trace_scope(session: Session) -> AbstractContextManager[object]:
    """The session's trace session for a command run in a request's context."""
    try:
        from nooa.tracing import session_scope
    except ImportError:
        return nullcontext()
    return session_scope(session.id)


async def _take_pasted_sign_in(session: Any, text: str) -> str | None:
    """``Session.take_pasted_sign_in`` for session objects that offer it, else ``None``."""
    take = getattr(session, "take_pasted_sign_in", None)
    return await take(text) if callable(take) else None


def _slash_invocation(text: str) -> tuple[str, str] | None:
    """``(name, raw_args)`` for ``/name args`` text, else ``None``. Parsing only."""
    stripped = text.strip()
    if not stripped.startswith("/"):
        return None
    parts = stripped[1:].split(maxsplit=1)
    name = parts[0].lower() if parts else ""
    if not name:
        return None
    return name, parts[1] if len(parts) == 2 else ""


async def _discard_empty(registry: SessionRegistry, session_id: str) -> None:
    """At shutdown, a root session the client never wrote to leaves no file.

    Clients open sessions they then abandon (a picker, a restart); without
    this the store fills with files that list nothing. Only at shutdown: a
    client may close a fresh session and load it again by id meanwhile.
    """
    try:
        await registry.delete(session_id, keep_files=False)
    except Exception:
        logger.warning("Session %s: could not remove its empty file", session_id, exc_info=True)


def _load_error(session_id: str, exc: BaseException) -> BaseException:
    """The protocol error for a failed ``registry.load``; other errors pass through."""
    if isinstance(exc, (SessionNotFoundError, InvalidSessionIdError)):
        return RequestError.resource_not_found(session_id)
    if isinstance(exc, ChildActiveElsewhereError):
        # Clients may display only error.message, without error.data.
        return RequestError(
            -32600,
            f"Session {session_id[:8]!r} cannot be opened: {exc} "
            "Close that subagent's session in the other client, then try again.",
            {"sessionId": session_id, "reason": str(exc)},
        )
    if isinstance(exc, SessionAlreadyActiveError):
        owner = f" by process {exc.owner_pid}" if exc.owner_pid else ""
        return RequestError(
            -32600,
            f"Session {session_id[:8]!r} is already open{owner}. "
            "Close it in the other client or tab, then try resuming again.",
            {"sessionId": session_id, "ownerPid": exc.owner_pid, "reason": str(exc)},
        )
    return exc


def _available_commands_update(commands: list[CommandInfo], *, terminal: bool = False) -> Any:
    """The session's commands, and the ones this adapter runs itself (``/recover``, ``/connect``, ``/verbosity``)."""
    available: list[AvailableCommand] = []
    names = {command.name for command in commands}
    connect = CommandInfo(
        name="connect",
        description=(
            "Set up a model provider (runs nooa connect in a terminal)."
            if terminal
            else "Set up a model provider (shows how to run nooa connect)."
        ),
    )
    verbosity = CommandInfo(
        name="verbosity",
        description="Set how much agent activity is shown: silent, concise, or verbose.",
        input_hint="[silent|concise|verbose]",
    )
    # The ACP-local command wins over a skill command with the same name.
    for command in [
        *(c for c in commands if c.name != verbosity.name),
        *(c for c in (RECOVER, connect) if c.name not in names),
        verbosity,
    ]:
        input_spec = (
            AvailableCommandInput(UnstructuredCommandInput(hint=command.input_hint))
            if command.input_hint
            else None
        )
        available.append(
            AvailableCommand(
                name=command.name,
                description=command.description,
                input=input_spec,
            )
        )
    return update_available_commands(available)


async def _taken_or_settled(
    session: Session,
    item_id: str,
    shown: asyncio.Future[None],
    *,
    was_taken: Callable[[], bool],
) -> None:
    """Wait until Pool was told ``item_id`` was taken, or the item's outcome settles first.

    Only a never-taken item's withdrawal/discard/close ends the wait without
    a send. A consumed item's outcome cannot overtake its acknowledgement.
    """

    async def settled() -> None:
        with suppress(Exception):
            await session.outcome(item_id)

    outcome = asyncio.ensure_future(settled())
    try:
        await asyncio.wait({shown, outcome}, return_when=asyncio.FIRST_COMPLETED)
        # A consumed item may settle before the queued send completes. Its
        # outcome (even cancellation/error) is not evidence of client delivery.
        if shown.done():
            shown.result()
        elif was_taken():
            await asyncio.shield(shown)
    finally:
        outcome.cancel()
        await asyncio.gather(outcome, return_exceptions=True)


async def serve_connection(
    agent: Any,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    id_base: int | None = None,
    observers: list[Callable[[Any], None]] | None = None,
) -> None:
    """Serve ACP for ``agent`` on one stream pair until the peer closes it.

    Used on standard input and output (``serve``) and on a router's
    socket (the worker). ``id_base`` is the first id of the requests this
    side sends to the client (permission, elicitation, file and terminal
    requests); a router gives each worker its own range so replies can be
    routed by id alone.
    """
    # session/close is registered by the library as unstable. initialize()
    # advertises the close capability, so without this flag the agent
    # promises a method that answers "method not found".
    conn = AgentSideConnection(
        cast(Agent, agent),
        writer,
        reader,
        listening=False,
        use_unstable_protocol=True,
        observers=list(observers or []),
    )
    if id_base is not None:
        # acp 0.12 has no option for the first request id: every
        # agent-to-client request takes Connection._next_request_id and
        # increments it. Seed it before listen() so no request can go out
        # with the library's default of 0.
        # TODO(upstream): ask agent-client-protocol for a request-id option.
        conn._conn._next_request_id = id_base
    try:
        await conn.listen()
    finally:
        await asyncio.shield(conn.close())


async def serve(
    new_registry: Callable[[SessionStore], SessionRegistry],
    *,
    sessions_dir: Path | None = None,
    agent_spec: str | None = None,
    model: str | None = None,
    end_turn_on_waiting: bool = True,
    observers: list[Callable[[Any], None]] | None = None,
    input_fd: int | None = None,
    output_fd: int | None = None,
) -> None:
    """Serve ACP on this process's standard input and output until the client leaves.

    ``input_fd`` and ``output_fd`` are the descriptors frames are read from
    and written to when stdio was reserved for ACP
    (``cli.reserve_stdio_for_acp``); ``None`` uses the process's stdio.
    The other options are as for ``AtomACPAgent``.
    """
    adapter = AtomACPAgent(
        new_registry,
        sessions_dir=sessions_dir,
        agent_spec=agent_spec,
        model=model,
        end_turn_on_waiting=end_turn_on_waiting,
    )
    # ACP clients may terminate their subprocess instead of closing stdin.
    # Let normal teardown checkpoint sessions and release their file claims.
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    terminating = False

    def terminate() -> None:
        nonlocal terminating
        if not terminating and task is not None:
            terminating = True
            task.cancel()
            # A second SIGTERM must be able to kill the process outright even
            # if cleanup hangs; the inherited handler could be SIG_IGN, so
            # install the default action right away.
            loop.remove_signal_handler(signal.SIGTERM)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)

    signal_installed = False
    try:
        loop.add_signal_handler(signal.SIGTERM, terminate)
        signal_installed = True
    except (NotImplementedError, RuntimeError):
        pass  # Non-Unix event loops or an embedded server outside the main thread.
    try:
        reader, writer = await open_stdio(input_fd, output_fd)
        await serve_connection(adapter, reader, writer, observers=observers)
    except asyncio.CancelledError:
        if not terminating:
            raise
    finally:
        try:
            with suppress(Exception):
                await adapter.close()
        finally:
            if signal_installed:
                loop.remove_signal_handler(signal.SIGTERM)
                signal.signal(signal.SIGTERM, previous_sigterm)


__all__ = [
    "INJECT_CAPABILITY",
    "AtomACPAgent",
    "initialize_response",
    "list_sessions",
    "open_stdio",
    "serve",
    "serve_connection",
]
