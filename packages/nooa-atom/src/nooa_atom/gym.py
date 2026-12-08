# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run Atom as a NeMo Gym harness.

Gym constructs one ``AtomHarness`` per rollout with the rollout's model client as ``llm`` and
awaits :meth:`AtomHarness.solve` with the task text. The harness runs one Atom session the way
an interactive host does: a ``SessionRegistry`` creates the root session with the configured turn method
(``handle_batch`` by default: one agent works the task unattended; ``handle_orchestrate`` lets the
root delegate to child agents), the task is the first prompt, and the session's ``Done`` outcome
carries the :class:`TaskResult`.

Every model call, the root's and the children's, goes through the injected client, so Gym's
model server records all of them; alias lookups are refused so no other model can be reached.
The instrumentation hooks active when ``solve`` is called are carried into each session loop,
so a harness observer sees Atom's code executions and tool calls as it would any agent's.
"""

from __future__ import annotations

import asyncio
import keyword
import logging
import re
import shutil
import time
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from tempfile import mkdtemp
from typing import Any
from urllib.parse import urlsplit

from nooa import Agent, Context
from nooa.agentdoc import doc, hidden
from nooa.context_blocks import RenderConfig
from nooa.interactive import Done, TaskResult
from nooa.runtime.hooks import compose_hooks, get_hooks, set_hooks
from nooa.workspace_trust import adopt_host_trust, can_trust, host_trusted, host_trusted_folders
from nooa_atom.agent.factory import create_session_agent
from nooa_atom.benchmark_policy import BenchmarkPolicyGuard, BenchmarkPolicyViolation
from nooa_atom.session.loader import ATOM_AGENT
from nooa_atom.session.options import SessionOptions
from nooa_atom.session.registry import SessionRegistry
from nooa_atom.session.store import SessionStore, sessions_root
from nooa_atom.session.tracing import trace_under_caller

__all__ = ["TURN_METHODS", "AtomHarness", "MCPGrantError"]

TURN_METHODS = ("handle_batch", "handle_orchestrate")

logger = logging.getLogger(__name__)

_GRANT_KEYS = frozenset({"url", "headers", "transport", "required"})
_GRANT_TRANSPORTS = ("streamable-http",)
# Plain names only: connect() takes glob patterns, and the name becomes self.<name>.
_GRANT_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")


class MCPGrantError(RuntimeError):
    """A required MCP server granted to the rollout did not connect."""


def _http_url(url: str) -> bool:
    """Whether ``url`` is an http(s) URL with a host (and a valid port, if any)."""
    if not re.fullmatch(r"https?://\S+", url):
        return False
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises ValueError for a bad port
    except ValueError:
        return False
    return bool(parts.hostname)


def _parse_mcp_grants(
    grants: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, tuple[dict[str, Any], bool]]:
    """Validate Gym's MCP grants; return name -> (server definition, required).

    Error messages name the server and the offending key, never a value
    (headers may carry credentials).
    """
    if grants is None:
        return {}
    if not isinstance(grants, Mapping):
        raise ValueError("mcp_servers must map server names to definitions")
    parsed: dict[str, tuple[dict[str, Any], bool]] = {}
    attributes: dict[str, str] = {}
    for name, grant in grants.items():
        if (
            not isinstance(name, str)
            or not _GRANT_NAME.fullmatch(name)
            or keyword.iskeyword(name.replace("-", "_"))
        ):
            raise ValueError(f"invalid MCP server name {name!r}: use letters, digits, '_' or '-'")
        if not isinstance(grant, Mapping):
            raise ValueError(f"MCP server {name!r}: the definition must be a mapping")
        unknown = sorted(str(key) for key in set(grant) - _GRANT_KEYS)
        if unknown:
            raise ValueError(f"MCP server {name!r}: unknown keys {unknown}")
        url = grant.get("url")
        if not isinstance(url, str) or not _http_url(url):
            raise ValueError(f"MCP server {name!r}: 'url' must be an http(s) URL")
        headers = grant.get("headers")
        if headers is None:
            headers = {}
        if not isinstance(headers, Mapping) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in headers.items()
        ):
            raise ValueError(f"MCP server {name!r}: 'headers' must map strings to strings")
        # MCPServers resolves ${VAR} from the host environment after approval;
        # a grant must not pull host secrets into a request to the granted server.
        if "${" in url or any("${" in key or "${" in value for key, value in headers.items()):
            raise ValueError(f"MCP server {name!r}: '${{...}}' placeholders are not allowed")
        transport = grant.get("transport", "streamable-http")
        if transport not in _GRANT_TRANSPORTS:
            raise ValueError(f"MCP server {name!r}: 'transport' must be one of {_GRANT_TRANSPORTS}")
        required = grant.get("required", True)
        if not isinstance(required, bool):
            raise ValueError(f"MCP server {name!r}: 'required' must be a bool")
        definition: dict[str, Any] = {"url": url, "transport": transport}
        if headers:
            definition["headers"] = dict(headers)
        attribute = name.replace("-", "_")
        if attribute in attributes:
            raise ValueError(
                f"MCP servers {attributes[attribute]!r} and {name!r} would both be self.{attribute}"
            )
        attributes[attribute] = name
        parsed[name] = (definition, required)
    return parsed


async def _connect_mcp_grants(
    session: Any, grants: Mapping[str, tuple[dict[str, Any], bool]]
) -> None:
    """Register, trust and connect (active) each granted server on the root session's agent.

    Runs in the registry's ``prepare`` step, before the first prompt; children
    share the connected servers through ``inherit_tools``. The harness owner
    approves its grants: trust is in memory, for this session's MCPServers only.
    A required server that does not connect raises ``MCPGrantError``; an
    optional one logs a warning. Neither message carries a URL or header.
    """
    if not grants:
        return
    servers = getattr(getattr(session._agent, "skills", None), "mcp", None)
    if servers is None:
        raise MCPGrantError("the Atom session has no MCP servers to connect granted servers to")
    for name, (definition, required) in grants.items():
        registered = False
        try:
            # A name the workspace already configures (or a server already connected)
            # is not the grant: refuse it rather than shadow or disconnect that server.
            if name in servers.discovered() or name in servers.connected():
                raise MCPGrantError(f"the name {name!r} is already used by a configured MCP server")
            try:
                # Refuses a name the agent already uses (self.skills, self.llm, ...);
                # its message carries names only.
                servers._validate_attach_name(name)
            except ValueError as clash:
                raise MCPGrantError(str(clash)) from None
            servers.register(
                name,
                url=definition["url"],
                headers=definition.get("headers"),
                transport=definition["transport"],
            )
            registered = True
            servers._trust(name)
            connected = await servers.connect([name], activate=True)
            if name not in connected and name not in servers.connected():
                raise RuntimeError("it was not connected")
        except Exception as exc:
            # MCPServers' own messages for connection failures are redacted; anything
            # else is reduced to its type so a header value cannot leak.
            reason = (
                str(exc)
                if isinstance(exc, MCPGrantError)
                else servers.error(name) or type(exc).__name__
            )
            if registered:
                await servers.disconnect([name])
            if required:
                raise MCPGrantError(
                    f"required MCP server {name!r} granted to this rollout did not connect: {reason}"
                ) from None
            logger.warning(
                "Optional MCP server %r granted to this rollout did not connect: %s; continuing",
                name,
                reason,
            )


def _with_host_trust(factory: Any, folders: frozenset[Path]) -> Any:
    """``factory`` that first adopts the harness's workspace trust.

    The registry builds each agent in a fresh ``contextvars.Context``, so the
    trust ``solve`` holds would not reach the skills and settings the agent
    loads while it is built.
    """

    def build(*args: Any, **kwargs: Any) -> Any:
        adopt_host_trust(folders)
        return factory(*args, **kwargs)

    return build


async def _trace_root_under_harness(session: Any) -> None:
    """Trace the root session's turns under the harness call, in the harness's trace session.

    Each session loop starts in a fresh Context, so without this the root's
    turn, generation and LLM spans start a separate trace with no
    ``session.id``. Children already continue their caller's trace.
    """
    trace_under_caller(session)


# How Atom is told about the task's tools, from most to least in the prompt.
TASK_TOOLS_PRESENTATIONS = ("prefix", "index", "skill", "deferred")


class AtomHarness(Agent):
    """One Atom session per Gym rollout; the task agent is Atom's own session agent.

    This class is an ``Agent`` only so a Gym adapter can construct it like any other NOOA
    agent class; it makes no model calls itself and exposes no methods to a model.
    """

    benchmark_policy_required = True
    # The environment's tools reach Atom's session agent as a skill, and the receipt names them.
    benchmark_policy_gym_tools = True

    def __init__(
        self,
        llm: Any,
        *,
        turn_method: str = "handle_batch",
        workdir: str | Path | None = None,
        sessions_dir: str | Path | None = None,
        benchmark_policy: str | None = None,
        experimental_done_reflection: bool | None = None,
        benchmark_allow_session_titles: bool | None = None,
        benchmark_policy_path: str | Path | None = None,
        experimental_reflection_min_turns: int = 50,
        experimental_reflection_min_seconds: float = 3600.0,
        session_name: str | None = None,
        reflection: bool | None = None,
        render_config: RenderConfig | Mapping[str, Any] | None = None,
        mcp_servers: Mapping[str, Mapping[str, Any]] | None = None,
        trust_workspace: bool | None = None,
        task_tools_presentation: str = "prefix",
        **extra: Any,
    ) -> None:
        if turn_method not in TURN_METHODS:
            raise ValueError(f"turn_method must be one of {TURN_METHODS}, got {turn_method!r}")
        # Validated before any benchmark receipt work, so a bad grant fails construction.
        mcp_grants = _parse_mcp_grants(mcp_servers)
        super().__init__(llm=llm)
        unknown = [key for key in extra if key.startswith(("experimental_", "benchmark_"))]
        # The benchmark policy guard is opt-in: any benchmark key (or a receipt path)
        # selects it, and then every key must be explicit and valid (fail closed).
        # With none, a plain Gym adapter runs Atom on its defaults: reflection is
        # off and this harness never requests a session title. No receipt is written.
        guarded = any(
            value is not None
            for value in (
                benchmark_policy,
                experimental_done_reflection,
                benchmark_allow_session_titles,
                benchmark_policy_path,
            )
        )
        self.benchmark_guard: BenchmarkPolicyGuard | None = None
        config: dict[str, Any] = {}
        if not guarded:
            if unknown:
                raise ValueError(f"unknown benchmark/experiment keys: {sorted(unknown)}")
        else:
            self.benchmark_guard = BenchmarkPolicyGuard(benchmark_policy_path)
            config = {
                "benchmark_policy": benchmark_policy,
                "experimental_done_reflection": experimental_done_reflection,
                "benchmark_allow_session_titles": benchmark_allow_session_titles,
            }
            try:
                bind = getattr(llm, "bind_episode_policy", None)
                if not callable(bind):
                    raise ValueError("Atom benchmark requires the instrumented Gym policy client")
                bind(self.benchmark_guard)
                self.benchmark_guard.configure(config)
                if unknown:
                    raise ValueError(f"unknown benchmark/experiment keys: {sorted(unknown)}")
                # Both change what the rollout loads, so the receipt records both (server
                # names only, never URLs or headers). The workspace is trusted by default,
                # as in a plain run: the benchmark chose it.
                if trust_workspace is None:
                    trust_workspace = True
                if type(trust_workspace) is not bool:
                    raise ValueError("trust_workspace must be True or False")
                self.benchmark_guard.record_inputs(
                    trust_workspace=trust_workspace, mcp_servers=sorted(mcp_grants)
                )
            except BaseException:
                self.benchmark_guard.violate("construction_configuration_invalid")
                self.benchmark_guard.finish(None, "construction_error")
                raise
        self._used = False
        self._gym_skill: tuple[Any, str] | None = None
        # How the task's tools are shown to the model: "prefix" spells their API out in the
        # prompt; "skill" only names the skill, and the model looks the API up when it needs it.
        if task_tools_presentation not in TASK_TOOLS_PRESENTATIONS:
            raise ValueError(
                "task_tools_presentation must be one of: " + ", ".join(TASK_TOOLS_PRESENTATIONS)
            )
        self.task_tools_presentation = task_tools_presentation
        # The benchmark chose the workspace, so its own skills and settings are part of the
        # task: trust it for the rollout (in memory, this rollout's context; nothing is saved).
        self.trust_workspace = True if trust_workspace is None else trust_workspace
        # MCP servers Gym grants this rollout: name -> (definition, required).
        self._mcp_grants = mcp_grants
        # The media the task carries, set by solve().
        self._attachments: list[Any] = []
        self.turn_method = turn_method
        self.workspace = Path(workdir or Path.cwd()).resolve()
        # Session records (<id>.db) live under sessions_dir. A directory the harness created for
        # one rollout is removed after solve(); a caller-supplied one is left alone.
        self._owned_root: Path | None = None
        if sessions_dir:
            self.sessions_dir = Path(sessions_dir)
        else:
            self._owned_root = Path(mkdtemp(prefix="gym-atom-"))
            self.sessions_dir = self._owned_root / "sessions"
        self.options = SessionOptions(
            workspace=self.workspace,
            agent_spec=ATOM_AGENT,
            llm=self.llm,
            turn_method=self.turn_method,
            sessions_dir=self.sessions_dir,
            name=session_name,
            # Reflection is off headless; True turns it on for an A/B arm.
            reflection=reflection,
            # The agent's RenderConfig, e.g. {"live_context": {"kind": "off"}}.
            render_config=render_config,
            experimental_reflection_min_turns=experimental_reflection_min_turns,
            experimental_reflection_min_seconds=experimental_reflection_min_seconds,
            **config,
        )

    @hidden
    def bind_gym_skill(self, skill: Any, *, attr: str = "task_tools") -> None:
        """Take the environment's tools (one skill, a method per tool) for the root session's agent.

        Called by the Gym worker before ``solve``. Under a benchmark policy the receipt records
        the tool names, because they change what the rollout can do.
        """
        self._gym_skill = (skill, attr)
        if self.benchmark_guard is not None:
            names = sorted(name for name in vars(type(skill)) if not name.startswith("_"))
            self.benchmark_guard.record_inputs(gym_tools=names)

    @hidden
    async def _prepare_root(self, session: Any) -> None:
        """The root's ``prepare`` step: trace under the harness, attach tools, connect MCP grants."""
        await _trace_root_under_harness(session)
        if self._gym_skill is not None:
            skill, attr = self._gym_skill
            agent = session._agent
            if hasattr(agent, attr):
                raise ValueError(
                    f"cannot bind the task's tools as self.{attr}: Atom already defines it"
                )
            # Atom's own way to add a skill. Registered, it is self.<attr> and skill search
            # finds it; active, it is also named in the <skills> block.
            presentation = self.task_tools_presentation
            if presentation == "deferred":
                agent.skills.registry.register(attr, skill)
            else:
                agent.skills.registry.activate({attr: skill})
            note = {
                # The whole API in the cached prefix: usable without a lookup.
                "prefix": "Tools provided for this task. Call them from a cell, for "
                f"example `await self.{attr}.<name>(...)`.\n\n{doc(skill)}",
                # One line: what the skill is and how to read its API.
                "index": f"`{attr}`: {(type(skill).__doc__ or '').strip()} Before the first call, "
                f"read the API with `print(self.skills.doc({attr!r}))`.",
                # Only named among the active skills.
                "skill": None,
                # Not named at all: the agent has to search for what it needs.
                "deferred": "This task provides tools that are not listed here. Find them with "
                "`self.skills.search('<what you need to do>')`.",
            }[presentation]
            if note is not None:
                agent.context["task_tools"] = Context(note, prefix=True)
        await _connect_mcp_grants(session, self._mcp_grants)
        if self._attachments:
            from nooa.events import Task
            from nooa.runtime.media_capture import media_to_content_block

            # In the history before the task arrives, so the first request carries them.
            count = len(self._attachments)
            session._agent.event_manager.add(
                Task(
                    prompt=f"The task you are about to receive comes with {count} attached "
                    f"{'image' if count == 1 else 'images'}, shown here in the order the task refers to them.",
                    images=[media_to_content_block(item) for item in self._attachments],
                )
            )

    @hidden
    def benchmark_policy_receipt(self) -> dict[str, Any] | None:
        """The final policy receipt, or None for a plain (unguarded) harness."""
        if self.benchmark_guard is None:
            return None
        return self.benchmark_guard.final_receipt()

    @hidden
    async def solve(self, task: str, attachments: list[Any] | None = None) -> TaskResult:
        """Run the task in one Atom session and return its ``TaskResult``.

        ``attachments`` are the media the task itself carries (``nooa.media`` objects, such as
        the images of an issue). The model is shown them before it reads the task.

        With ``trust_workspace`` (the default, with or without a benchmark policy;
        the policy receipt records it) the workspace is trusted while the session runs
        (``nooa.workspace_trust.host_trusted``), so the skills and settings the
        benchmark put in it load as in a trusted folder. The home folder and
        filesystem roots are never trusted.
        """
        trusted: Any = nullcontext()
        if self.trust_workspace:
            if can_trust(self.workspace):
                trusted = host_trusted(self.workspace)
            else:
                # Trusting home or / would trust every repository under it.
                logger.warning(
                    "Not trusting the workspace %s: it is the home folder or a filesystem root",
                    self.workspace,
                )
        self._attachments = list(attachments or ())
        if self._attachments and self.benchmark_guard is not None:
            # They change what the rollout is given, so the receipt names how many.
            self.benchmark_guard.record_inputs(task_attachments=len(self._attachments))
        with trusted:
            return await self._solve(task)

    @hidden
    async def _solve(self, task: str) -> TaskResult:
        guard = self.benchmark_guard
        if guard is None:
            return await self._solve_plain(task)
        if self._used:
            guard.refuse("harness_episode_reused")
        self._used = True
        outer_hooks = get_hooks()
        # Each session loop starts in a fresh Context: carry the workspace trust into it.
        outer_trust = host_trusted_folders()

        class HookedRegistry(SessionRegistry):
            def _publish(self, session, reservation):
                # Closed sessions leave registry.sessions; preserve publication
                # identities for final coverage of the entire episode tree.
                guard.published_ids.add(session.id)
                if session.id not in guard.sessions:
                    guard.violate("published_session_uncovered", session_id=session.id)
                return super()._publish(session, reservation)

            async def _build(self, options, handle, *, restore=False):
                guard.expect(handle, options)
                session = await super()._build(options, handle, restore=restore)
                try:
                    guard.install(session)
                    guard.check_session(session, require_ready=False)

                    # Each loop starts in a fresh Context, after child preparation.
                    # Preserve the outer _ToolHooks invocation/header correlation.
                    def ready():
                        set_hooks(compose_hooks(get_hooks(), outer_hooks, guard))
                        adopt_host_trust(outer_trust)
                        guard.ready(session)

                    session.add_loop_context_hook(ready)
                    return session
                except BaseException:
                    # Base create() has not received this Session yet.
                    await self._close_half_built(session)
                    raise

        def refuse_alias(alias: str | None, workspace: Path) -> Any:
            raise ValueError("A Gym rollout permits only its registered policy model")

        registry = HookedRegistry(
            SessionStore(sessions_root(self.workspace, self.sessions_dir)),
            agent_factory=_with_host_trust(create_session_agent, outer_trust),
            llm_factory=refuse_alias,
        )
        outcome, error = None, None
        try:
            if (
                guard._client is not self.llm
                or getattr(self.llm, "_episode_policy_guard", None) is not guard
            ):
                guard.refuse("client_policy_guard_missing")
            root = await registry.create(self.options, prepare=self._prepare_root)
            outcome = await root.prompt(task)
            await self._settle_children(registry, root)
        except BaseException as exc:
            error = exc
        finally:
            # Own teardown to completion even if the caller cancels again.
            cleanup = asyncio.create_task(registry.close_all())
            try:
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError as exc:
                        error = error or exc
                cleanup.result()
            except BaseException as exc:
                guard.violate("close_failed")
                error = error or exc
            try:
                receipt = guard.finish(
                    registry,
                    "cancelled"
                    if isinstance(error, asyncio.CancelledError)
                    else "error"
                    if error
                    else "completed",
                )
            except BaseException as verdict_error:
                if isinstance(error, asyncio.CancelledError):
                    raise error from verdict_error
                raise
            finally:
                guard.detach()
        # Keep f497's owned-directory cleanup after verified session teardown.
        # Failed policy/cleanup evidence is retained rather than deleted. So are the records of
        # a rollout in which the guard refused a call for a closing session: the refusal is not
        # in the receipt, so the records are the only account of it, however the rollout ends.
        if (
            self._owned_root is not None
            and receipt["verdict"] == "pass"
            and guard.closing_refusals == 0
        ):
            shutil.rmtree(self._owned_root, ignore_errors=True)
        # Keep cancellation semantics; its final receipt still carries failures.
        if isinstance(error, asyncio.CancelledError):
            raise error
        if receipt["verdict"] != "pass":
            raise BenchmarkPolicyViolation("benchmark policy/coverage verdict failed") from error
        if error is not None:
            raise error
        guard.final_receipt()  # successful Done cannot replace a missing/unwritten verdict
        if not isinstance(outcome, Done) or not isinstance(outcome.result, TaskResult):
            ended_with = (
                f"{type(outcome).__name__} carrying {type(outcome.result).__name__}"
                if isinstance(outcome, Done)
                else type(outcome).__name__
            )
            raise RuntimeError(f"Atom ended without a TaskResult: {ended_with}")
        return outcome.result

    @hidden
    async def _solve_plain(self, task: str) -> TaskResult:
        """No benchmark policy: one Atom session, the harness hooks carried into its loops."""
        if self._used:
            raise RuntimeError("an AtomHarness runs one episode; construct another")
        self._used = True
        outer_hooks = get_hooks()
        # Each session loop starts in a fresh Context: carry the workspace trust into it.
        outer_trust = host_trusted_folders()

        class HookedRegistry(SessionRegistry):
            async def _build(self, options, handle, *, restore=False):
                session = await super()._build(options, handle, restore=restore)

                # Atom starts each session loop in a fresh Context; carry the
                # harness hooks (tool records, invocation ids) into it.
                def ready():
                    set_hooks(compose_hooks(get_hooks(), outer_hooks))
                    adopt_host_trust(outer_trust)

                session.add_loop_context_hook(ready)
                return session

        def refuse_alias(alias: str | None, workspace: Path) -> Any:
            raise ValueError("A Gym rollout permits only its registered policy model")

        registry = HookedRegistry(
            SessionStore(sessions_root(self.workspace, self.sessions_dir)),
            agent_factory=_with_host_trust(create_session_agent, outer_trust),
            llm_factory=refuse_alias,
        )
        try:
            root = await registry.create(self.options, prepare=self._prepare_root)
            outcome = await root.prompt(task)
            await self._settle_children(registry, root)
        finally:
            # Own teardown to completion even if the caller cancels again.
            cleanup = asyncio.create_task(registry.close_all())
            cancelled: asyncio.CancelledError | None = None
            try:
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError as exc:
                        cancelled = cancelled or exc
                cleanup.result()
            finally:
                if self._owned_root is not None:
                    shutil.rmtree(self._owned_root, ignore_errors=True)
            if cancelled is not None:
                raise cancelled
        if not isinstance(outcome, Done) or not isinstance(outcome.result, TaskResult):
            ended_with = (
                f"{type(outcome).__name__} carrying {type(outcome.result).__name__}"
                if isinstance(outcome, Done)
                else type(outcome).__name__
            )
            raise RuntimeError(f"Atom ended without a TaskResult: {ended_with}")
        return outcome.result

    @hidden
    @staticmethod
    async def _settle_children(registry: Any, root: Any) -> None:
        """Refuse a root outcome that leaves child sessions with unfinished work.

        ``Session.close`` will not close a session whose agent is mid-turn, so an orchestrator that
        answers while a child still works would leave that child's loop, agent and model client alive
        past ``solve()``. Such children are cancelled (their turn settles before ``cancel`` returns) and
        the outcome is rejected: Atom's protocol keeps the root waiting until its children finish.
        """
        # A child is unfinished while its turn runs, while its last turn ended Waiting, or while its
        # prompt is still queued (a freshly delegated child before its turn starts); the registry's
        # idle check covers all three.
        unfinished = [
            session
            for session in list(registry.sessions.values())
            if session is not root and not registry.is_idle(session)
        ]
        # Fence every unfinished child before the first await: cancelling one child yields, and a
        # sibling whose prompt is still queued would otherwise start a turn (and change the
        # workspace) in that gap. Pausing dispatch keeps queued input queued until close.
        for session in unfinished:
            session.pause_dispatch()
        for session in unfinished:
            await session.cancel(by="harness")
        if unfinished:
            ids = ", ".join(str(session.id) for session in unfinished)
            raise RuntimeError(
                f"Atom returned while {len(unfinished)} child session(s) had unfinished work: {ids}"
            )


class AtomPhases:
    """Several Atom sessions in one Gym rollout, one after another on one workspace.

    The task text is split at ``separator``; each part runs in a fresh Atom session, so a later
    session starts with an empty conversation and sees only what earlier ones left in the
    workspace. Use it for experiments on what carries over between sessions. The result is the
    last session's. It runs without a benchmark policy: a policy receipt covers one session.

    Select it with ``agent: nooa_atom.gym:AtomPhases``; other ``agent_kwargs`` go to each
    session's :class:`AtomHarness`.
    """

    def __init__(
        self,
        llm: Any,
        *,
        separator: str = "\n---PHASE---\n",
        between_phases_tool: str | None = None,
        workdir: str | Path | None = None,
        sessions_dir: str | Path | None = None,
        mcp_servers: Mapping[str, Mapping[str, Any]] | None = None,
        **atom_kwargs: Any,
    ) -> None:
        if mcp_servers:
            # Named here so the Gym worker hands the grants over; every session connects them.
            atom_kwargs["mcp_servers"] = mcp_servers
        guarded = [key for key in atom_kwargs if key.startswith("benchmark_")]
        if guarded:
            raise ValueError(
                f"AtomPhases runs without a benchmark policy; remove {sorted(guarded)}"
            )
        if not separator:
            raise ValueError("separator must not be empty")
        self.llm = llm
        self.separator = separator
        self.workspace = Path(workdir or Path.cwd()).resolve()
        self._owned_root = None if sessions_dir else Path(mkdtemp(prefix="gym-atom-phases-"))
        self.sessions_dir = Path(sessions_dir) if sessions_dir else self._owned_root / "sessions"
        self._atom_kwargs = atom_kwargs
        self._gym_skill: tuple[Any, str] | None = None
        self.between_phases_tool = between_phases_tool
        self._between_phases: Any = None
        # What this harness did that no model call shows. The Gym worker copies it into the
        # result, so a reader of Gym's records can check it without the environment's own log.
        self.gym_runtime: dict[str, str] = {"phases_run": "0", "between_phases_calls": "0"}
        # When the session now running started. The Gym worker reads it: the rollout's final
        # answer, and the response id Gym attributes it to, belong to the last session.
        self.root_since: float | None = None

    def bind_gym_skill(self, skill: Any, *, attr: str = "task_tools") -> None:
        """The environment's tools, given to every session's agent.

        ``between_phases_tool`` names one of them that this harness calls itself, after a phase's
        session has closed and before the next one starts. The model never sees that tool.
        """
        name = self.between_phases_tool
        if name is not None:
            from nooa_bench.gym import remove_task_tool

            try:
                # Bound to the skill, so it stays callable after the removal.
                self._between_phases = remove_task_tool(skill, name)
            except ValueError as exc:
                raise ValueError(f"between_phases_tool {exc}") from None
        self._gym_skill = (skill, attr)

    async def solve(self, task: str, attachments: list[Any] | None = None) -> TaskResult:
        """Run each phase in a fresh session; the task's ``attachments`` go to the first one."""
        phases = [part for part in task.split(self.separator) if part.strip()]
        if not phases:
            raise ValueError("the task has no phase to run")
        if self.between_phases_tool is not None and self._between_phases is None:
            raise ValueError(
                f"between_phases_tool {self.between_phases_tool!r} is set, but the environment offered no tools"
            )
        result: TaskResult | None = None
        try:
            for index, phase in enumerate(phases):
                harness = AtomHarness(
                    self.llm,
                    workdir=self.workspace,
                    # One folder per session: a later session must not read an earlier one's record.
                    sessions_dir=self.sessions_dir / f"phase-{index}",
                    **self._atom_kwargs,
                )
                if self._gym_skill is not None:
                    skill, attr = self._gym_skill
                    harness.bind_gym_skill(skill, attr=attr)
                if index and self._between_phases is not None:
                    # The earlier session is closed and the next has not started: the environment
                    # may change the workspace here, for example what the agent will find in it.
                    reply = await self._between_phases(completed_phase=index - 1)
                    if isinstance(reply, dict) and reply.get("error"):
                        raise RuntimeError(f"{self.between_phases_tool} failed: {reply['error']}")
                    self.gym_runtime["between_phases_calls"] = str(index)
                self.root_since = time.time()
                result = await harness.solve(phase, attachments=attachments if index == 0 else None)
                self.gym_runtime["phases_run"] = str(index + 1)
        finally:
            if self._owned_root is not None:
                shutil.rmtree(self._owned_root, ignore_errors=True)
        assert result is not None
        return result
