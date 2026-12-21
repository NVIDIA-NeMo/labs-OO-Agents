# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run Atom as a NeMo Gym harness.

``AtomHarness`` is a harness in the sense of :mod:`nooa_bench.harness`. The host constructs one
per rollout as ``AtomHarness(llm, setup, **settings)``, with the rollout's model client and the
:class:`~nooa_bench.harness.TaskSetup` that holds what the task brings, awaits
:meth:`AtomHarness.solve` with the task text and then :meth:`AtomHarness.close`. The harness
runs one Atom session the way
an interactive host does: a ``SessionRegistry`` creates the root session with the configured turn method
(``handle_batch`` by default: one agent works the task unattended; ``handle_orchestrate`` lets the
root delegate to child agents), the task is the first prompt, and the session's ``Done`` outcome
carries the :class:`TaskResult`.

Every model call, the root's and the children's, goes through the injected client, so Gym's
model server records all of them; alias lookups are refused so no other model can be reached.
The instrumentation hooks active when ``solve`` is called are carried into each session loop,
so a harness observer sees Atom's code executions and tool calls as it would any agent's.

The episode runs in a ``preserve_background_services()`` scope (``nooa.tools.shell_lifecycle``),
also carried into each session loop: closing a Shell ends its bash only, so a server the agent
left running in the background is still up when the benchmark's tests run after ``solve``.
"""

from __future__ import annotations

import asyncio
import keyword
import logging
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from tempfile import mkdtemp
from typing import TYPE_CHECKING, Annotated, Any
from urllib.parse import urlsplit

from nooa import Agent, Context
from nooa.agentdoc import doc, hidden
from nooa.context_blocks import RenderConfig
from nooa.interactive import Done, TaskResult
from nooa.runtime.hooks import compose_hooks, get_hooks, set_hooks
from nooa.setup_log import setup_event, with_setup_collector
from nooa.skill import TextSkill
from nooa.task_skills import (
    TaskSkillError,
    allocate_task_skills,
    task_declarations,
    task_skill_records,
)
from nooa.tools.shell_lifecycle import (
    BackgroundServiceScope,
    preserve_background_services,
    shell_service_scope,
)
from nooa.workspace_trust import adopt_host_trust, can_trust, host_trusted, host_trusted_folders
from nooa_atom.agent.acceptance import AcceptanceChecks
from nooa_atom.agent.factory import create_session_agent
from nooa_atom.agent.work_shell import ShellOwner
from nooa_atom.benchmark_policy import BenchmarkPolicyGuard, BenchmarkPolicyViolation
from nooa_atom.session.loader import ATOM_AGENT
from nooa_atom.session.options import SessionOptions
from nooa_atom.session.registry import SessionRegistry
from nooa_atom.session.session import _CleanupErrors
from nooa_atom.session.store import SessionStore, sessions_root
from nooa_atom.session.tracing import trace_under_caller

if TYPE_CHECKING:
    from nooa_bench.harness import TaskSetup

__all__ = ["TURN_METHODS", "AtomHarness", "MCPGrantError"]

TURN_METHODS = ("handle_batch", "handle_orchestrate")

logger = logging.getLogger(__name__)

_GRANT_KEYS = frozenset({"url", "headers", "transport", "required", "command", "args", "env"})
# What a grant given by address may speak; a grant given as a command is always stdio.
_GRANT_TRANSPORTS = ("streamable-http", "sse")
# Plain names only: connect() takes glob patterns, and the name becomes self.<name>.
_GRANT_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")


def _verify_handoff(root: Any, outcome: Any, children: list[tuple[str, ShellOwner]]) -> None:
    """Check even one-shot children already removed from this invocation's registry."""
    for child_id, owner in children:
        try:
            owner.verify_handoff()
        except RuntimeError as exc:
            raise RuntimeError(f"child {child_id}: {exc}") from exc
    if (
        isinstance(outcome, Done)
        and isinstance(outcome.result, TaskResult)
        and outcome.result.leave_running
    ):
        root._agent._shells.verify_handoff(outcome.result)


class MCPGrantError(RuntimeError):
    """A required MCP server granted to the rollout did not connect."""


def _parse_additional_skills_dirs(
    dirs: Sequence[str | Path] | None, workspace: Path
) -> tuple[Path, ...]:
    """Validate and resolve ``additional_skills_dirs`` against ``workspace``."""
    if dirs is None:
        return ()
    if isinstance(dirs, (str, bytes, bytearray, Path)) or not isinstance(dirs, Sequence):
        raise ValueError(
            f"additional_skills_dirs must be a sequence of str or Path, not {type(dirs).__name__}"
        )
    resolved: list[Path] = []
    for item in dirs:
        if not isinstance(item, (str, Path)):
            raise ValueError(
                f"additional_skills_dirs entries must be str or Path, not {type(item).__name__}"
            )
        candidate = Path(item).expanduser()
        resolved.append((candidate if candidate.is_absolute() else workspace / candidate).resolve())
    return tuple(dict.fromkeys(resolved))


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
        required = grant.get("required", True)
        if not isinstance(required, bool):
            raise ValueError(f"MCP server {name!r}: 'required' must be a bool")
        if grant.get("command") is not None:
            definition = _stdio_definition(name, grant)
        else:
            definition = _url_definition(name, grant)
        attribute = name.replace("-", "_")
        if attribute in attributes:
            raise ValueError(
                f"MCP servers {attributes[attribute]!r} and {name!r} would both be self.{attribute}"
            )
        attributes[attribute] = name
        parsed[name] = (definition, required)
    return parsed


def _url_definition(name: str, grant: Mapping[str, Any]) -> dict[str, Any]:
    """A grant given by address: its URL, transport and headers."""
    if grant.get("args") is not None or grant.get("env") is not None:
        raise ValueError(f"MCP server {name!r}: 'args' and 'env' belong to a 'command' server")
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
    definition: dict[str, Any] = {"url": url, "transport": transport}
    if headers:
        definition["headers"] = dict(headers)
    return definition


def _stdio_definition(name: str, grant: Mapping[str, Any]) -> dict[str, Any]:
    """A grant given as a command: a server this process starts and talks to over stdio.

    It runs with this process's files and environment. The Gym worker hands such a grant to
    the harness only where this process is the place the task may act in (the task sandbox).
    """
    if grant.get("url") is not None or grant.get("headers") is not None:
        raise ValueError(f"MCP server {name!r}: give 'url' or 'command', not both")
    if grant.get("transport", "stdio") != "stdio":
        raise ValueError(f"MCP server {name!r}: a 'command' server has 'transport' 'stdio'")
    command = grant["command"]
    if not isinstance(command, str) or not command.strip():
        raise ValueError(f"MCP server {name!r}: 'command' must be a non-empty string")
    arguments = grant.get("args")
    if arguments is None:
        arguments = []
    if not isinstance(arguments, list) or not all(isinstance(item, str) for item in arguments):
        raise ValueError(f"MCP server {name!r}: 'args' must be a list of strings")
    environment = grant.get("env")
    if environment is None:
        environment = {}
    if not isinstance(environment, Mapping) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in environment.items()
    ):
        raise ValueError(f"MCP server {name!r}: 'env' must map strings to strings")
    texts = [command, *arguments, *environment, *environment.values()]
    if any("${" in text for text in texts):
        raise ValueError(f"MCP server {name!r}: '${{...}}' placeholders are not allowed")
    definition: dict[str, Any] = {"command": command, "transport": "stdio"}
    if arguments:
        definition["args"] = list(arguments)
    if environment:
        definition["env"] = dict(environment)
    return definition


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
    # Check every name before connecting any server: a required grant refused for its name must
    # not come after an earlier grant's command has already run.
    refused: dict[str, str] = {}
    for name in grants:
        # A name the workspace already configures (or a server already connected) is not the
        # grant: refuse it rather than shadow or disconnect that server.
        if name in servers.discovered() or name in servers.connected():
            refused[name] = f"the name {name!r} is already used by a configured MCP server"
            continue
        try:
            # Refuses a name the agent already uses (self.skills, self.llm, ...); its message
            # carries names only.
            servers._validate_attach_name(name)
        except ValueError as clash:
            refused[name] = str(clash)
    for name, reason in refused.items():
        if grants[name][1]:
            raise MCPGrantError(
                f"required MCP server {name!r} granted to this rollout did not connect: {reason}"
            )
        logger.warning(
            "Optional MCP server %r granted to this rollout did not connect: %s; continuing",
            name,
            reason,
        )
        setup_event("mcp_server", name, "skipped", detail=reason, level=logging.WARNING)
    for name, (definition, required) in grants.items():
        if name in refused:
            continue
        registered = False
        try:
            servers.register(
                name,
                url=definition.get("url"),
                command=definition.get("command"),
                args=definition.get("args"),
                env=definition.get("env"),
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
            setup_event("mcp_server", name, "skipped", detail=reason, level=logging.WARNING)


def _with_harness_context(
    factory: Any, folders: frozenset[Path], services: Any, task_root: Path | None
) -> Any:
    """``factory`` that first adopts the harness's set-up collector, workspace trust and shell
    service scope.

    The registry builds each agent in a fresh ``contextvars.Context``, so the
    trust ``solve`` holds would not reach the skills and settings the agent
    loads while it is built, nor the scope the shells it builds (its workspace
    shell, its text skills' shells). Check the effective plugin roots in that same context.
    """

    @with_setup_collector
    def build(options: SessionOptions, storage: Any) -> Any:
        adopt_host_trust(folders)
        if task_root is not None:
            # A task path can also be a configured or conventional workspace
            # plugin root. Refuse ambiguous ownership before generic discovery.
            from nooa_atom.workspace.settings import load_skills_dirs

            workspace = options.workspace
            plugin_roots = load_skills_dirs(
                workspace, explicit=options.additional_skills_dirs or ()
            )
            plugin_roots.append((workspace / ".nooa" / "skills").resolve())
            for root in plugin_roots:
                if task_root.is_relative_to(root) or root.is_relative_to(task_root):
                    raise TaskSkillError(
                        f"task skills_dir {task_root} overlaps Atom plugin directory {root}; use separate directories"
                    )
        shell_service_scope.set(services)
        return factory(options, storage)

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

# What the task brings arrives in the TaskSetup; a run's settings may not name these.
_SETUP_ARGUMENTS = ("workdir", "sessions_dir", "skills_dir", "mcp_servers", "benchmark_policy_path")
# The attribute of the root session's agent that holds the task's tools.
_TASK_TOOLS = "task_tools"


class AtomHarness(Agent):
    """One Atom session per Gym rollout; the task agent is Atom's own session agent.

    This class is an ``Agent`` only so that it carries the model client like any other NOOA
    agent class; it makes no model calls itself and exposes no methods to a model.

    From the :class:`~nooa_bench.harness.TaskSetup` it takes the workspace (``workdir``), the
    folder for session records (``sessions_dir``; without one the harness makes a directory
    of its own and removes it), the task's tools (the root session's ``self.task_tools``),
    the MCP grants (connected by the root session, ``self.<server>``), the task's skills
    folder and, under a benchmark policy, the path of the policy receipt. Everything else is
    a setting of the run and a keyword argument.

    Under a benchmark policy the host reads four members, and no others: the class attributes
    ``benchmark_policy_required`` and ``benchmark_policy_gym_tools``, the instance's
    ``benchmark_guard`` and ``benchmark_policy_receipt()``.
    """

    harness_protocol: Annotated[int, hidden] = 1
    benchmark_policy_required = True
    # The policy accounts for the task's tools: the receipt records their names.
    benchmark_policy_gym_tools = True

    def __init__(
        self,
        llm: Any,
        setup: TaskSetup,
        *,
        turn_method: str = "handle_batch",
        benchmark_policy: str | None = None,
        experimental_done_reflection: bool | None = None,
        benchmark_allow_session_titles: bool | None = None,
        experimental_reflection_min_turns: int = 50,
        experimental_reflection_min_seconds: float = 3600.0,
        session_name: str | None = None,
        reflection: bool | None = None,
        render_config: RenderConfig | Mapping[str, Any] | None = None,
        preload: list[str] | dict[str, str] | None = None,
        additional_skills_dirs: Sequence[str | Path] | None = None,
        trust_workspace: bool | None = None,
        task_tools_presentation: str = "prefix",
        task_acceptance_checks: bool = False,
        **extra: Any,
    ) -> None:
        if turn_method not in TURN_METHODS:
            raise ValueError(f"turn_method must be one of {TURN_METHODS}, got {turn_method!r}")
        if type(task_acceptance_checks) is not bool:
            raise ValueError("task_acceptance_checks must be True or False")
        self._task_acceptance_checks = task_acceptance_checks
        misplaced = sorted(name for name in extra if name in _SETUP_ARGUMENTS)
        if misplaced:
            raise ValueError(
                f"{misplaced} belong to the task's set-up (the TaskSetup), not to the settings"
            )
        workdir, sessions_dir = setup.workdir, setup.sessions_dir
        skills_dir, mcp_servers = setup.skills_dir, setup.mcp_servers
        benchmark_policy_path = setup.policy_receipt_path
        # Validated before any benchmark receipt work, so bad inputs fail construction.
        mcp_grants = _parse_mcp_grants(mcp_servers)
        workspace = Path(workdir or Path.cwd()).resolve()
        parsed_skills_dirs = _parse_additional_skills_dirs(additional_skills_dirs, workspace)
        declarations = None
        task_skills_dir: Path | None = None
        if skills_dir is not None:
            if not isinstance(skills_dir, (str, Path)) or not Path(skills_dir).is_absolute():
                raise TaskSkillError("skills_dir must be an absolute path")
            declarations = task_declarations(skills_dir)
            task_skills_dir = declarations.root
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
                inputs: dict[str, Any] = {
                    "trust_workspace": trust_workspace,
                    "mcp_servers": sorted(mcp_grants),
                }
                if parsed_skills_dirs:
                    inputs["additional_skills_dirs"] = [str(p) for p in parsed_skills_dirs]
                if task_skills_dir is not None:
                    inputs["skills_dir"] = str(task_skills_dir)
                if task_acceptance_checks:
                    inputs["task_acceptance_checks"] = True
                self.benchmark_guard.record_inputs(**inputs)
            except BaseException:
                self.benchmark_guard.violate("construction_configuration_invalid")
                self.benchmark_guard.finish(None, "construction_error")
                raise
        self._used = False
        self._setup = setup
        # The task's tools as one skill, and the attribute the root session's agent gets it as.
        self._gym_skill: tuple[Any, str] | None = None
        task_tools = setup.tools_skill(_TASK_TOOLS)
        if task_tools is not None:
            self._gym_skill = (task_tools, _TASK_TOOLS)
            names = sorted(tool.name for tool in setup.tools)
            if self.benchmark_guard is not None:
                # They change what the rollout can do, so the receipt records their names.
                self.benchmark_guard.record_inputs(gym_tools=names)
            setup.report_used(
                "tool",
                _TASK_TOOLS,
                "given",
                detail=f"to the root session, {len(names)} tool(s): " + ", ".join(names),
            )
        for name in mcp_grants:
            setup.report_used(
                "mcp_server", name, "given", detail="to the root session, which connects it"
            )
        if setup.metadata:
            setup_event(
                "task", "metadata", "skipped", detail="Atom does not use it", level=logging.WARNING
            )
        if setup.command_timeout_seconds is not None:
            # Atom's shell takes a timeout for each command, which the model sets.
            setup_event(
                "task",
                "command_timeout_seconds",
                "skipped",
                detail="Atom does not use it",
                level=logging.WARNING,
            )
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
        self.workspace = workspace
        self.additional_skills_dirs: tuple[Path, ...] = parsed_skills_dirs
        # The folder of skills the task itself brings; each must be loaded (see _prepare_root).
        self.task_skills_dir: Path | None = task_skills_dir
        self._task_declarations = declarations
        # Session records (<id>.db) live under sessions_dir. A directory the harness created for
        # one rollout is removed after solve(); a caller-supplied one is left alone.
        self._owned_root: Path | None = None
        if sessions_dir:
            self.sessions_dir = Path(sessions_dir)
        else:
            self._owned_root = Path(mkdtemp(prefix="gym-atom-"))
            self.sessions_dir = self._owned_root / "sessions"
        setup_event("workspace", "workdir", "given", detail=str(self.workspace))
        if sessions_dir:
            setup_event("task", "sessions_dir", "given", detail=str(self.sessions_dir))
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
            # Libraries every cell sees, e.g. ["from pxr import Usd, UsdGeom"].
            preload=preload,
            additional_skills_dirs=list(self.additional_skills_dirs) or None,
            experimental_reflection_min_turns=experimental_reflection_min_turns,
            experimental_reflection_min_seconds=experimental_reflection_min_seconds,
            **config,
        )

    @hidden
    async def close(self) -> None:
        """Remove the session directory this harness created, if no turn was ever started.

        The host calls it when the task ends, however it ends. ``solve`` itself removes the
        directory when the rollout's records need not be kept, and keeps it when the policy's
        verdict failed or the guard refused a call for a closing session; so this does
        nothing once a turn was started, and nothing on a second call. A host that built the
        harness and then could not start the turn (a refused task image, a failed check)
        leaves nothing behind. A directory the host supplied is never touched.
        """
        self._discard()

    @hidden
    def _discard(self) -> None:
        if not self._used and self._owned_root is not None:
            shutil.rmtree(self._owned_root, ignore_errors=True)

    @hidden
    def _prepare_child_capabilities(self, session: Any) -> None:
        """Install task text for a delegated worker; the root alone owns the task tools.

        They are bound on the root only: a child session shares MCP servers with its parent
        and nothing else. Without this a worker that calls ``self.task_tools`` fails with an
        attribute error and no word on why.
        """
        if self._task_declarations is not None:
            self._bind_task_text(session._agent, self._task_declarations.instantiate())
        if self._gym_skill is None:
            return
        _, attr = self._gym_skill
        session._agent.context["task_tools_scope"] = Context(
            f"You do not have the task's tools (`self.{attr}`): only the agent that gave you "
            "this work has them. If the work needs one of them, say so in your result.",
            prefix=True,
        )

    @hidden
    async def _prepare_root(self, session: Any) -> None:
        """The root's ``prepare`` step: trace under the harness, attach tools, connect MCP grants."""
        await _trace_root_under_harness(session)
        if self._task_acceptance_checks:
            agent = session._agent
            agent.skills.registry.activate({"acceptance": AcceptanceChecks()})
            agent.context["task_acceptance"] = Context(
                "For a task with material acceptance constraints, record the few that are easiest to "
                "lose during edits or retries using self.acceptance.add(requirement, source=...). Quote "
                "or cite their source. For changes to existing work, include behavior the brief requires "
                "you to preserve. Before reporting success, use await self.acceptance.check(id, command) "
                "with an assertion derived from the brief, original behavior or input data. Run it "
                "against the work you will deliver. Use self.acceptance.blocked(id, reason) when a check "
                "cannot be completed and report the gap.",
                prefix=True,
            )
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
            setup_event("tool", attr, "bound", detail=f"self.{attr} ({presentation})")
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
            if self.turn_method == "handle_orchestrate":
                # The task's tools are bound on the root only. A worker the root delegates to
                # runs in a session of its own, which shares MCP servers and nothing else, so
                # the root is told to make these calls itself.
                agent.context["task_tools_scope"] = Context(
                    f"Only you have the task's tools (`self.{attr}`). A worker you delegate to "
                    "does not: call them yourself and hand the worker what it needs.",
                    prefix=True,
                )
        await _connect_mcp_grants(session, self._mcp_grants)
        if self._task_declarations is not None:
            # The host keeps the records: they are in every result it writes from here on.
            self._setup.report_skill_bindings(
                self._bind_task_text(session._agent, self._task_declarations.instantiate())
            )

    @hidden
    def _bind_task_text(self, agent: Any, skills: Iterable[TextSkill]) -> list[dict[str, str]]:
        reserved = {name.replace("-", "_") for name in self._mcp_grants}
        if self._gym_skill is not None:
            reserved.add(self._gym_skill[1])
        reserved.update(entry.name for entry in agent.skills.entries())
        bindings = allocate_task_skills(skills, {*dir(agent), *reserved})
        for attr, skill in bindings.items():
            try:
                agent.skills.registry.register(f"cmd.{attr}", skill)
                if (
                    getattr(agent, attr) is not skill
                    or agent.skills.entry(attr).key != f"cmd.{attr}"
                ):
                    raise ValueError("attribute or catalog entry does not hold the skill")
            except Exception as error:
                raise TaskSkillError(
                    f"cannot bind task skill {skill._source_folder} as self.{attr}: {error}"
                ) from error
        agent.context["task_skills"] = Context(
            "Skills this task brings; read instructions with print(self.skills.doc('<name>')).\n"
            + "\n".join(f"- {attr}: {skill.description}" for attr, skill in bindings.items()),
            prefix=True,
        )
        return task_skill_records(bindings)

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
            try:
                self.benchmark_guard.record_inputs(task_attachments=len(self._attachments))
            except BaseException:
                # No session was started: take down the directory this harness created. The
                # receipt and a caller-supplied directory are left as they are.
                self._discard()
                raise
        with trusted:
            if self.benchmark_guard is None:
                async with preserve_background_services():
                    return await self._solve_plain(task)
            return await self._solve_guarded(task)

    @hidden
    async def episode(self, root: Any, task: str) -> Any:
        """Run the rollout's turns in the root session and return the outcome of the last one.

        The default sends the task once, with its attachments, and returns that turn's
        outcome. A subclass can override this to send further messages into the same live
        session, for example inputs that a benchmark delivers one at a time: each
        ``await root.prompt(text)`` admits the text on ``user_messages`` and waits for the
        turn that takes it. The session, its Python state, the task's tools and the policy
        guard stay the same for every message.

        Return what the last ``root.prompt`` returned: a ``Done`` that carries a
        ``TaskResult``. ``solve`` refuses anything else, a bare ``TaskResult`` included, with
        "Atom ended without a TaskResult".
        """
        return await root.prompt(task, media=self._attachments or None)

    @hidden
    async def _solve_guarded(self, task: str) -> TaskResult:
        guard = self.benchmark_guard
        assert guard is not None
        if self._used:
            guard.refuse("harness_episode_reused")
        self._used = True
        outer_hooks = get_hooks()
        # Each session loop starts in a fresh Context: carry the workspace trust and the
        # shell service scope into it.
        outer_trust = host_trusted_folders()
        services = BackgroundServiceScope()

        harness = self
        children: list[tuple[str, ShellOwner]] = []

        class HookedRegistry(SessionRegistry):
            async def _inherit_tools(self, child, parent):
                await super()._inherit_tools(child, parent)
                harness._prepare_child_capabilities(child)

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
                if session.parent_id is not None:
                    children.append((session.id, session._agent._shells))
                try:
                    guard.install(session)
                    guard.check_session(session, require_ready=False)

                    # Each loop starts in a fresh Context, after child preparation.
                    # Preserve the outer _ToolHooks invocation/header correlation.
                    def ready():
                        set_hooks(compose_hooks(get_hooks(), outer_hooks, guard))
                        adopt_host_trust(outer_trust)
                        shell_service_scope.set(services)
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
            agent_factory=_with_harness_context(
                create_session_agent, outer_trust, services, self.task_skills_dir
            ),
            llm_factory=refuse_alias,
        )
        outcome, error = None, None

        async def join_close(close, failure_code):
            nonlocal error
            cleanup = asyncio.create_task(close)
            try:
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError as exc:
                        # Caller cancellation must not interrupt either owner. A cancelled
                        # cleanup task, on the other hand, failed: result() reports it below.
                        if not cleanup.cancelled():
                            error = error or exc
                cleanup.result()
            except BaseException as exc:
                guard.violate(failure_code)
                if error is None:
                    error = exc
                else:
                    error.add_note(f"{failure_code}: {exc!r}")

        token = shell_service_scope.set(services)
        try:
            if (
                guard._client is not self.llm
                or getattr(self.llm, "_episode_policy_guard", None) is not guard
            ):
                guard.refuse("client_policy_guard_missing")
            root = await registry.create(self.options, prepare=self._prepare_root)
            # The task's images go with its text, as one message (episode -> session.prompt).
            outcome = await self.episode(root, task)
            await self._settle_children(registry, root)
        except BaseException as exc:
            error = exc
        finally:
            # Registry teardown still runs in the episode scope. Once it settles, restore
            # the caller's scope and join the scope-only shells before sealing the receipt.
            try:
                await join_close(registry.close_all(), "close_failed")
                if error is None:
                    try:
                        _verify_handoff(root, outcome, children)
                    except BaseException as exc:
                        error = exc
            finally:
                shell_service_scope.reset(token)
                await join_close(services.aclose(), "shell_scope_close_failed")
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
            # Scope exit used to propagate its own failure, or the preceding episode error.
            # Keep that exception if scope cleanup was the only policy failure.
            if error is not None and {v["code"] for v in receipt["violations"]} == {
                "shell_scope_close_failed"
            }:
                raise error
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
        # Each session loop starts in a fresh Context: carry the workspace trust and the
        # shell service scope into it.
        outer_trust = host_trusted_folders()
        services = shell_service_scope.get()

        harness = self
        children: list[tuple[str, ShellOwner]] = []
        # Session.close logs failing steps and continues. Keep their bounded evidence
        # even for one-shot children removed from the registry before the root finishes.
        cleanup_reports: list[tuple[str, _CleanupErrors]] = []

        class HookedRegistry(SessionRegistry):
            async def _inherit_tools(self, child, parent):
                await super()._inherit_tools(child, parent)
                harness._prepare_child_capabilities(child)

            async def _build(self, options, handle, *, restore=False):
                session = await super()._build(options, handle, restore=restore)
                cleanup_reports.append((session.id, session._cleanup_errors))
                if session.parent_id is not None:
                    children.append((session.id, session._agent._shells))

                # Atom starts each session loop in a fresh Context; carry the
                # harness hooks (tool records, invocation ids) into it.
                def ready():
                    set_hooks(compose_hooks(get_hooks(), outer_hooks))
                    adopt_host_trust(outer_trust)
                    shell_service_scope.set(services)

                session.add_loop_context_hook(ready)
                return session

        def refuse_alias(alias: str | None, workspace: Path) -> Any:
            raise ValueError("A Gym rollout permits only its registered policy model")

        registry = HookedRegistry(
            SessionStore(sessions_root(self.workspace, self.sessions_dir)),
            agent_factory=_with_harness_context(
                create_session_agent, outer_trust, services, self.task_skills_dir
            ),
            llm_factory=refuse_alias,
        )
        primary: BaseException | None = None
        try:
            root = await registry.create(self.options, prepare=self._prepare_root)
            # The task's images go with its text, as one message (episode -> session.prompt).
            outcome = await self.episode(root, task)
            await self._settle_children(registry, root)
        except BaseException as exc:
            primary = exc
            raise
        finally:
            # Own teardown to completion even if the caller cancels again.
            cleanup = asyncio.create_task(registry.close_all())
            cancelled: asyncio.CancelledError | None = None
            try:
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError as exc:
                        if not cleanup.cancelled():
                            cancelled = cancelled or exc
                cleanup.result()
                for session_id, evidence in cleanup_reports:
                    report = evidence.report()
                    if report is None:
                        raise RuntimeError(f"Session {session_id} cleanup evidence is invalid")
                    if report["error_count"]:
                        first = report["errors"][0]
                        raise RuntimeError(
                            f"Session {session_id} cleanup failed: "
                            f"{first['operation']} ({first['exception_type']})"
                        )
            except BaseException as exc:
                preceding = primary if primary is not None else cancelled
                if preceding is None:
                    raise
                preceding.add_note(f"Session cleanup also failed: {exc!r}")
            finally:
                if self._owned_root is not None:
                    shutil.rmtree(self._owned_root, ignore_errors=True)
            if primary is None and cancelled is not None:
                raise cancelled
        _verify_handoff(root, outcome, children)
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
