# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The harness protocol: how one agent is given one task by a host.

A *host* runs benchmark tasks (NeMo Gym is one; its worker is :mod:`nooa_bench.gym_worker`).
An *agent* is any NOOA agent and knows nothing of hosts. A *harness* stands between them: it
is the class a run names, and it is the only place that knows how a task reaches one family
of agents. NOOA ships one for each of its agents (``nooa_bench.gym:BenchAgentHarness``,
``nooa_atom.gym:AtomHarness``; ``nooa_bench.gym:ShellAgent`` is a plain agent and runs through
:class:`DefaultHarness`). Anyone can write another in any repository and name it in a run,
with the commit it comes from.

The whole contract is three calls and one object:

* The host builds the harness as ``Harness(llm, setup, **settings)``: the model client, a
  :class:`TaskSetup` that holds everything the task brings (its workspace, its tools, the MCP
  servers granted to it, its folder of skills, its metadata, a folder for session records),
  and the run's own settings as keyword arguments.
* ``await harness.solve(task, attachments)`` runs the turn and returns the result.
* ``await harness.close()`` releases what the harness started. The host calls it once, also
  when ``solve`` raised or was never called; a second call must do nothing.

A constructor builds the agent and nothing that can be refused later: the host can close only
a harness it holds, so a harness binds the task's tools and skills when ``solve`` starts.

A harness class says that it is one with the class attribute ``harness_protocol = 1``. A
class without it is a plain agent, and a host runs it through :class:`DefaultHarness`.

The short way to write a harness is to subclass :class:`HarnessBase` and write two methods:
one that builds the agent and one that runs its turn. The base class binds what the task
brings when ``solve`` starts, in the right order, checks that each part was reported, and
closes once.

There is no separate step that binds tools, and no shell is handed in. The task's tools and
MCP grants are in the :class:`TaskSetup`, and an agent opens its own shell in
``setup.workdir``: the harness runs on the machine the task lives on.

A harness takes from the :class:`TaskSetup` what its agent can use, and tells the set-up what
it used: :meth:`TaskSetup.report_used` for the tools and each MCP server,
:meth:`TaskSetup.report_skill_bindings` for the skills. Each call is also a set-up event
(:func:`nooa.setup_log.setup_event`), so the run's set-up report shows it. The host then asks
:func:`unused_task_parts`, which names the tools, the required MCP servers and the skills
folder the harness did not say it used, and fails the run for them. A task whose tools were
dropped is a different task, so it is never run in silence. The check reads what the harness
told the set-up, not the report: the report is a diagnostic, and a missing line in it proves
nothing.

A harness that runs under a benchmark policy (Atom) has these further members and no others:
the class attribute ``benchmark_policy_required = True``, the instance attribute
``benchmark_guard`` and the method ``benchmark_policy_receipt()``. To be handed a task's
tools it also sets ``benchmark_policy_gym_tools = True``: its policy accounts for them. A
host refuses the task for a policy harness without it, before the harness is built.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from nooa import Context
from nooa.setup_log import setup_event
from nooa.skill import Skill, TextSkill
from nooa.task_skills import (
    TaskSkillError,
    allocate_task_skills,
    task_declarations,
    task_skill_records,
)
from nooa.unifiedllm import Tool

__all__ = [
    "HARNESS_PROTOCOL",
    "DefaultHarness",
    "Harness",
    "HarnessBase",
    "TaskSetup",
    "ToolBinder",
    "bind_mcp_servers",
    "bind_task_skills",
    "bind_tools",
    "check_harness",
    "is_harness",
    "tools_skill",
    "unused_task_parts",
]

logger = logging.getLogger(__name__)

# The version of this contract, and the value of a harness class's ``harness_protocol``.
HARNESS_PROTOCOL = 1

ToolBinder = Callable[[Any, list[Tool]], None]

# What the OpenAI and Anthropic APIs accept for a function name.
_FUNCTION_NAME_LIMIT = 64


# The outcomes that say a part of the task is in use.
_USED = frozenset({"bound", "connected", "given"})


def _skill_method(tool: Tool) -> Callable[..., Awaitable[Any]]:
    """An async method with the tool's name, signature and documentation, calling the tool."""

    async def call(self: Any, **arguments: Any) -> Any:
        result = tool.callable(**arguments)
        return await result if inspect.isawaitable(result) else result

    parameters = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    lines = [tool.description.strip() or tool.name]
    fields = getattr(tool.parameters_model, "model_fields", None) or {}
    if tool.parameters_model is None:
        # A tool without a parameter model takes its schema from its callable; so does the
        # method the agent's code sees.
        try:
            own = inspect.signature(tool.callable).parameters.values()
        except (TypeError, ValueError):
            own = ()
        named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        parameters += [
            p.replace(kind=inspect.Parameter.KEYWORD_ONLY)
            for p in own
            if p.kind in named and p.name != "self"
        ]
    if fields:
        lines += ["", "Args:"]
    for key, info in fields.items():
        parameters.append(
            inspect.Parameter(
                key,
                inspect.Parameter.KEYWORD_ONLY,
                default=inspect.Parameter.empty if info.is_required() else info.default,
                annotation=info.annotation if info.annotation is not None else Any,
            )
        )
        lines.append(f"    {key}: {info.description or ''}".rstrip())
    call.__name__ = call.__qualname__ = tool.name
    call.__doc__ = "\n".join(lines)
    call.__signature__ = inspect.Signature(parameters, return_annotation=Any)  # type: ignore[attr-defined]
    return call


def tools_skill(
    tools: Iterable[Tool], *, name: str = "TaskTools", attr: str = "task_tools"
) -> Skill:
    """The task's tools as one NOOA Skill: one async method per tool, documented.

    A CodeAct agent discovers it through ``doc(self)`` and calls the methods from its cells,
    the same way it uses any other skill on the agent. ``attr`` is the attribute the skill
    will be bound as; the skill's first line names it as the call path.
    """
    tools = list(tools)
    reserved = sorted(
        tool.name
        for tool in tools
        if tool.name.startswith("_") or not tool.name.isidentifier() or hasattr(Skill, tool.name)
    )
    if reserved:
        # A tool is offered as a method of one Skill. A name that Skill itself uses (or a
        # private or special name) would replace part of the Skill, so it is refused by name.
        raise ValueError(
            f"cannot offer the task's tools {reserved} as methods: the names are reserved"
        )
    methods = {tool.name: _skill_method(tool) for tool in tools}
    skill_cls = type(name, (Skill,), {"__doc__": _task_tools_doc(list(methods), attr), **methods})
    return skill_cls()


def _task_tools_doc(names: list[str], attr: str) -> str:
    # The first line is what a skill search matches and shows. It gives the call path first: an agent
    # that read only "call them from your code" wrote `task_tools.<name>(...)` half the time.
    return f"Tools provided for this task, called as `await self.{attr}.<name>(...)`: {', '.join(names)}."


def _describe(tools: Iterable[Tool]) -> str:
    names = [tool.name for tool in tools]
    return f"{len(names)} tool(s): " + ", ".join(names)


@dataclass(frozen=True)
class TaskSetup:
    """Everything one task brings, as the host hands it to a harness.

    ``workdir``
        The task's workspace, a directory on the machine the harness runs on. An agent that
        needs a shell opens its own there.
    ``tools``
        The task's function tools (``nooa.unifiedllm.Tool``), ready to call. An agent with a
        tool-calling loop takes them as they are; :meth:`tools_skill` offers them as one
        object with a method per tool, for an agent that writes code.
    ``mcp_servers``
        The MCP servers granted to the task, by name, as the host describes them (URL or
        command, transport, headers, ``required``). They are not connected:
        :meth:`connect_mcp_servers` does that, and a harness whose agent connects servers
        itself hands the grants on.
    ``skills_dir``
        The folder of skills the task brings (one folder per skill with a ``SKILL.md``), or
        ``None``. A harness that binds them reports each with
        :meth:`report_skill_bindings`.
    ``metadata``
        The task's own metadata, as the benchmark wrote it.
    ``context``
        Everything else the environment left about the task, unread.
    ``sessions_dir``
        A folder for the agent's session records, kept after the task, or ``None`` when the
        host does not keep them.
    ``policy_receipt_path``
        Where a harness under a benchmark policy writes its receipt, or ``None`` for a run
        without one. The host owns the path and reads the receipt from it.
    ``command_timeout_seconds``
        How long one shell command of the agent may run, or ``None`` for the agent's own
        default. A run's own setting of that name comes first. A harness whose agent has no
        such limit (its shell takes a timeout for each command) reports the value as
        ``skipped``; it never applies it in part.

    The two fields with a leading underscore belong to the host: how it connects a granted
    MCP server, and its list of the skill bindings the harness reported. A harness calls the
    methods, not these.
    """

    workdir: str
    tools: tuple[Tool, ...] = ()
    mcp_servers: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    skills_dir: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    context: Mapping[str, Any] = field(default_factory=dict)
    sessions_dir: str | None = None
    policy_receipt_path: str | None = None
    command_timeout_seconds: float | None = None
    _connect: Callable[[Mapping[str, Any]], Awaitable[Mapping[str, Any]]] | None = field(
        default=None, repr=False, compare=False
    )
    _skill_bindings: list[dict[str, str]] = field(default_factory=list, repr=False, compare=False)
    # The servers this set-up connected, once it has: connect_mcp_servers() answers from here.
    _connected: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)
    _state: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)
    # What a harness said it used, as (step, item). The host's check reads this, not the log.
    _used: set[tuple[str, str]] = field(default_factory=set, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tools", tuple(self.tools))

    def report_used(
        self, step: str, item: str, outcome: str = "bound", *, detail: str | None = None
    ) -> None:
        """Tell the host that a part of the task is in use, and report it as a set-up event.

        ``step`` is ``"tool"`` for the task's tools or ``"mcp_server"`` for a granted server
        (``item`` is then the server's name); ``outcome`` is ``"bound"``, ``"connected"`` or
        ``"given"`` (handed to the agent, which connects it its own way). The host's check for
        dropped parts (:func:`unused_task_parts`) reads what was told here. It does not read
        the set-up report, which is a diagnostic: bounded, and filtered by logging settings.
        """
        if outcome not in _USED:
            raise ValueError(f"outcome must be one of {sorted(_USED)}, got {outcome!r}")
        self._used.add((step, item))
        setup_event(step, item, outcome, detail=detail)

    def tools_skill(self, attr: str = "task_tools") -> Skill | None:
        """The task's tools as one Skill with a method per tool; ``None`` when there are none.

        ``attr`` is the attribute the harness binds it as (``agent.<attr>``).
        """
        return tools_skill(self.tools, attr=attr) if self.tools else None

    async def connect_mcp_servers(self) -> Mapping[str, Any]:
        """Connect the granted MCP servers and return them by attribute name, a method per tool.

        Call it from ``solve``, never from the constructor: the servers are connected while
        the task runs, so a stop during a slow connection still leaves a result. The servers
        are connected once; a second call returns the same ones. The host closes what it
        connected when the task ends, so a harness does not.
        """
        if not self.mcp_servers:
            return {}
        if self._connect is None:
            raise RuntimeError("this host connects no MCP servers; hand the grants to the agent")
        # One connection for all callers: a second call that arrives while the first is still
        # connecting waits for it, so no second set of servers is opened and left untracked.
        lock = self._state.setdefault("lock", asyncio.Lock())
        async with lock:
            if not self._state.get("connected"):
                servers = await self._connect(self.mcp_servers)
                self._connected.update(servers)
                self._state["connected"] = True
                for name in servers:
                    self.report_used("mcp_server", name, "connected", detail="by the host")
        return dict(self._connected)

    @property
    def connected_mcp_servers(self) -> Mapping[str, Any]:
        """The servers :meth:`connect_mcp_servers` connected so far; the host releases them."""
        return self._connected

    def report_skill_bindings(self, records: Iterable[Mapping[str, str]]) -> None:
        """Tell the host which of the task's skills are bound, and under which names.

        ``records`` holds one mapping for each bound skill: ``source_folder`` (the skill's
        folder in ``skills_dir``), ``declared_name`` (the name its ``SKILL.md`` declares) and
        ``binding`` (the attribute the agent reaches it by). Each record is added to the
        host's list, which the host can read at any moment of the run, and is reported as a
        set-up event. Report a skill once, when it is bound.
        """
        for record in records:
            entry = {str(key): str(value) for key, value in record.items()}
            self._skill_bindings.append(entry)
            setup_event(
                "skill",
                entry.get("binding") or entry.get("declared_name") or "?",
                "bound",
                detail=f"task skill {entry.get('declared_name')!r} from {entry.get('source_folder')}",
            )

    @property
    def skill_bindings(self) -> list[dict[str, str]]:
        """The records reported so far, in order (the host's list, not a copy)."""
        return self._skill_bindings


@runtime_checkable
class Harness(Protocol):
    """What a host calls. The constructor is ``Harness(llm, setup, **settings)``.

    A harness class also sets ``harness_protocol = 1`` (see :func:`is_harness`).
    """

    async def solve(self, task: str, attachments: list[Any] | None = None) -> Any:
        """Run the task and return the result (a ``TaskResult`` or the final text).

        ``attachments`` are the media the task carries. A harness whose agent cannot take
        them refuses them, before it connects anything.
        """
        ...

    async def close(self) -> None:
        """Release what the harness started; keep services the agent left running on purpose.

        Called once by the host, also when ``solve`` raised or never ran. Safe to call again.
        """
        ...


def is_harness(candidate: Any) -> bool:
    """Whether ``candidate`` is a harness class: it sets ``harness_protocol = 1``.

    The mark is explicit. A class without it is a plain agent, whatever its constructor's
    arguments are called, and a host runs it through :class:`DefaultHarness`.
    """
    return inspect.isclass(candidate) and getattr(candidate, "harness_protocol", None) == (
        HARNESS_PROTOCOL
    )


def _keywords(callable_: Callable[..., Any]) -> set[str]:
    """Parameters that explicitly accept a keyword of their own name."""
    try:
        parameters = inspect.signature(callable_).parameters.values()
    except (TypeError, ValueError):
        return set()
    return {
        p.name
        for p in parameters
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }


def check_harness(harness: Any) -> list[str]:
    """What stops ``harness`` from being run by a host; an empty list when nothing does.

    It reads the class and builds nothing, so it cannot see behaviour. Each entry is one
    sentence that names the member and what is expected of it.
    """
    name = getattr(harness, "__name__", repr(harness))
    if not inspect.isclass(harness):
        return [f"{name} is not a class"]
    problems: list[str] = []
    if not is_harness(harness):
        problems.append(
            f"{name}: no `harness_protocol = {HARNESS_PROTOCOL}`, so it is read as a plain agent"
        )
    try:
        constructor = inspect.signature(harness).parameters
    except (TypeError, ValueError):
        return [*problems, f"{name}: the constructor's arguments cannot be read"]
    forwards = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in constructor.values())
    if "llm" not in constructor and not forwards:
        problems.append(f"{name}: the constructor takes no `llm` (the model client)")
    if "setup" not in constructor:
        problems.append(f"{name}: the constructor takes no `setup` (the TaskSetup)")
    for method in ("solve", "close"):
        member = getattr(harness, method, None)
        if member is None:
            problems.append(f"{name}: no `{method}` method")
        elif not inspect.iscoroutinefunction(member):
            problems.append(f"{name}.{method} is not `async def`")
    solve = getattr(harness, "solve", None)
    if inspect.iscoroutinefunction(solve):
        parameters = [p for key, p in inspect.signature(solve).parameters.items() if key != "self"]
        if not parameters:
            problems.append(f"{name}.solve takes no task text")
        elif "attachments" not in {p.name for p in parameters}:
            problems.append(
                f"{name}.solve takes no `attachments`: a task that carries images would be a "
                "different task without them. Take them, and refuse them if the agent cannot"
            )
    if getattr(harness, "benchmark_policy_required", False) is True and not callable(
        getattr(harness, "benchmark_policy_receipt", None)
    ):
        problems.append(
            f"{name}: `benchmark_policy_required` is set, but there is no "
            "`benchmark_policy_receipt()` method (and the instance needs `benchmark_guard`)"
        )
    return problems


def unused_task_parts(setup: TaskSetup) -> list[str]:
    """What the task brought and the harness did not say it used; empty when all is used.

    A host calls this once the harness has been set up and fails the run for every entry:

    * the task's tools, when the harness reported no ``tool`` as used;
    * each required MCP server, when the harness reported no ``mcp_server`` of its name as
      connected, bound or given (``given``: the harness handed the grant to its agent);
    * the skills folder, when the harness reported no binding
      (:meth:`TaskSetup.report_skill_bindings`).

    It reads what the harness told the set-up (:meth:`TaskSetup.report_used`), never the
    set-up report: a log line that was filtered or cut must not fail a good run.
    """
    used = setup._used
    problems: list[str] = []
    if setup.tools and not any(step == "tool" for step, _ in used):
        problems.append(f"the task's tools ({_describe(setup.tools)}) were not bound")
    for name, grant in setup.mcp_servers.items():
        required = grant.get("required", True) if isinstance(grant, Mapping) else True
        names = {("mcp_server", name), ("mcp_server", str(name).replace("-", "_"))}
        if required and not names & used:
            problems.append(f"the required MCP server {name!r} was not connected")
    if setup.skills_dir is not None and not setup.skill_bindings:
        problems.append(f"the task's skills ({setup.skills_dir}) were not bound")
    return problems


def bind_tools(agent: Any, tools: list[Tool], *, attr: str = "task_tools") -> None:
    """Put the task's tools on a plain agent, the default way.

    Attaches :func:`tools_skill` as ``agent.<attr>`` so an agent that writes code can call
    them, and extends ``agent.extra_tools`` when the agent keeps a list of function tools for
    a tool-calling loop. A name the agent already uses is refused, not shadowed.
    """
    if not tools:
        return
    if hasattr(agent, attr):
        raise ValueError(
            f"cannot bind the task's tools as agent.{attr}: the agent already defines it"
        )
    skill = tools_skill(tools, attr=attr)
    setattr(agent, attr, skill)
    skill.attach(agent)
    extra = getattr(agent, "extra_tools", None)
    if isinstance(extra, list):
        # MCP grants may already be bound as function tools: a name can belong to one tool only.
        taken = {tool.name for tool in extra}
        clash = sorted(tool.name for tool in tools if tool.name in taken)
        if clash:
            raise ValueError(f"cannot bind the task's tools {clash}: a tool of that name exists")
        extra.extend(tools)


def bind_mcp_servers(agent: Any, servers: Mapping[str, Any]) -> None:
    """Put connected MCP servers on ``agent`` as ``agent.<server>``, one method per tool.

    An agent that keeps a list of function tools for a tool-calling loop (``extra_tools``) also
    gets every tool as ``mcp__<server>__<tool>``, the name Claude Code, Codex and other
    harnesses give an MCP tool, so two servers may offer tools of the same name. A name the
    agent already uses is refused, not shadowed, and so is one longer than the 64 characters
    model APIs accept for a function name.
    """
    extra = getattr(agent, "extra_tools", None)
    taken = {tool.name for tool in extra} if isinstance(extra, list) else set()
    for attr, server in servers.items():
        if hasattr(agent, attr):
            raise ValueError(
                f"cannot bind MCP server {attr!r} as agent.{attr}: the agent already defines it"
            )
        setattr(agent, attr, server)
        if not isinstance(extra, list):
            continue
        for method in sorted(getattr(type(server), "_tool_method_names", ())):
            call = getattr(server, method)
            name = f"mcp__{attr}__{method}"
            if name in taken:
                raise ValueError(f"cannot bind MCP tool {name!r}: a tool of that name exists")
            if len(name) > _FUNCTION_NAME_LIMIT:
                raise ValueError(
                    f"cannot bind MCP tool {name!r}: longer than {_FUNCTION_NAME_LIMIT} characters"
                )
            taken.add(name)
            description = (call.__doc__ or method).strip()
            extra.append(Tool(name=name, description=description, callable=call))


def bind_task_skills(agent: Any, skills: Mapping[str, TextSkill]) -> None:
    """Bind and advertise skills with the supplied names, without replacing agent attributes."""
    for attr, skill in skills.items():
        try:
            if hasattr(agent, attr):
                raise ValueError("the agent already defines it")
            setattr(agent, attr, skill)
            skill.attach(agent)
            if getattr(agent, attr) is not skill:
                raise ValueError("attribute does not hold the skill")
        except Exception as error:
            raise TaskSkillError(
                f"cannot bind task skill {skill._source_folder} as self.{attr}: {error}"
            ) from error
    agent.context_manager["task_skills"] = _task_skills_block(skills)


def _task_skills_block(skills: Mapping[str, TextSkill]) -> Context:
    lines = [f"- self.{attr}: {skill.description}" for attr, skill in skills.items()]
    return Context(
        "Skills this task brings. Before you use one, read its instructions with "
        "print(doc(self.<name>)); its files are in self.<name>.files.\n" + "\n".join(lines),
        prefix=True,
    )


class DefaultHarness:
    """The harness for a plain agent class: ``Agent(llm=...)`` with an ``async`` turn method.

    A host does not use this class as it is; :meth:`for_agent` makes the harness class for
    one agent class. It gives the agent what the task brings in the plainest way, and reports
    each part:

    * the workspace as ``workdir`` or ``working_dir``, the folder for session records as
      ``sessions_dir`` and the time one command may take as ``command_timeout_seconds``, each
      when the agent's constructor names it and the run's settings do not set it;
    * the task's tools as ``agent.task_tools`` and, for an agent that keeps ``extra_tools``
      for a tool-calling loop, as function tools (:func:`bind_tools`);
    * each granted MCP server, connected when the turn starts, as ``agent.<server>`` and its
      tools as ``mcp__<server>__<tool>`` in ``extra_tools`` (:func:`bind_mcp_servers`); an
      agent whose constructor names ``mcp_servers`` is handed the grants instead and connects
      them its own way;
    * the task's skills are refused: binding skills is an agent family's own business, so a
      task that brings them needs a harness written for that agent;
    * metadata is not used, nor a session folder the agent does not name; the report says so.
    """

    harness_protocol = HARNESS_PROTOCOL
    # Set by for_agent(): the agent class, the method awaited with the task, and the tool binder.
    agent_class: type | None = None
    turn_method: str = "solve"
    tool_binder: ToolBinder | None = None

    @classmethod
    def for_agent(
        cls, agent_class: type, *, method: str = "solve", bind_tools: ToolBinder | None = None
    ) -> type[DefaultHarness]:
        """The harness class for ``agent_class``.

        ``method`` is the agent's method that is awaited with the task text. ``bind_tools``
        replaces the default way of putting the task's tools on the agent
        (:func:`bind_tools`); it is called as ``bind_tools(agent, tools)``.
        """
        if not inspect.isclass(agent_class):
            raise TypeError(f"expected an agent class, got {agent_class!r}")
        return type(
            f"{cls.__name__}[{agent_class.__name__}]",
            (cls,),
            {
                "agent_class": agent_class,
                # A plain agent class under a benchmark policy keeps its policy members: the
                # host reads them from the harness (see benchmark_guard below).
                "benchmark_policy_required": getattr(
                    agent_class, "benchmark_policy_required", False
                ),
                "benchmark_policy_gym_tools": getattr(
                    agent_class, "benchmark_policy_gym_tools", False
                ),
                "turn_method": method,
                "tool_binder": staticmethod(bind_tools) if bind_tools is not None else None,
                "__doc__": f"The default harness for {agent_class.__name__}.",
            },
        )

    def __init__(self, llm: Any, setup: TaskSetup, **agent_kwargs: Any) -> None:
        agent_class = type(self).agent_class
        if agent_class is None:
            raise TypeError("DefaultHarness is built for one agent class: use for_agent(cls)")
        if setup.skills_dir is not None:
            raise ValueError(
                f"the task brings skills ({setup.skills_dir}), and {agent_class.__name__} is run "
                "by the default harness, which binds none; write a harness for this agent"
            )
        if not callable(getattr(agent_class, self.turn_method, None)):
            raise ValueError(f"{agent_class.__name__} has no method `{self.turn_method}`")
        named = _keywords(agent_class)
        offered = {
            "workdir": setup.workdir,
            "working_dir": setup.workdir,
            "sessions_dir": setup.sessions_dir,
            "command_timeout_seconds": setup.command_timeout_seconds,
            # Where a plain agent under a benchmark policy writes its receipt; the host owns
            # the path and reads the receipt from it.
            "benchmark_policy_path": setup.policy_receipt_path,
        }
        given = {
            name: value
            for name, value in offered.items()
            if name in named and value is not None and name not in agent_kwargs
        }
        # An agent whose constructor names ``mcp_servers`` connects the grants its own way: it
        # is handed them, and solve() connects nothing.
        self._agent_connects = "mcp_servers" in named and bool(setup.mcp_servers)
        if setup.mcp_servers and "mcp_servers" in agent_kwargs:
            raise ValueError("mcp_servers is given by the task's grants, not by the run's settings")
        if self._agent_connects:
            given["mcp_servers"] = dict(setup.mcp_servers)
            for name in setup.mcp_servers:
                setup.report_used("mcp_server", name, "given", detail="to the agent's constructor")
        for name in given:
            setup_event("constructor", name, "given", detail="from the task's set-up")
        for name in agent_kwargs:
            setup_event("constructor", name, "given", detail="from agent_kwargs")
        self.setup = setup
        self._closed = False
        self._prepared = False
        self.agent = agent_class(llm=llm, **given, **agent_kwargs)
        unused = {"metadata": bool(setup.metadata)}
        unused["sessions_dir"] = setup.sessions_dir is not None and "sessions_dir" not in given
        unused["command_timeout_seconds"] = (
            setup.command_timeout_seconds is not None
            and "command_timeout_seconds" not in given
            and "command_timeout_seconds" not in agent_kwargs
        )
        for name, skipped in unused.items():
            if skipped:
                setup_event(
                    "task",
                    name,
                    "skipped",
                    detail="the default harness does not use it",
                    level=logging.WARNING,
                )

    @property
    def benchmark_guard(self) -> Any:
        """The agent's benchmark policy guard, for a plain agent class under a policy."""
        return getattr(self.agent, "benchmark_guard", None)

    def benchmark_policy_receipt(self) -> Any:
        """The agent's policy receipt; ``None`` for an agent without a policy."""
        receipt = getattr(self.agent, "benchmark_policy_receipt", None)
        return receipt() if callable(receipt) else None

    async def solve(self, task: str, attachments: list[Any] | None = None) -> Any:
        method = getattr(self.agent, self.turn_method)
        # Refused before any server is connected: a grant's headers are never sent for a turn
        # that cannot start.
        if attachments and "attachments" not in _keywords(method):
            raise ValueError(
                f"the task carries {len(attachments)} attachment(s), but "
                f"{type(self.agent).__name__}.{self.turn_method} takes no `attachments`; running "
                "it without them would be a different task"
            )
        if not self._prepared:
            # Bound here and not in the constructor: a binding can be refused, and only a
            # harness that exists can be closed by the host.
            self._prepared = True
            if self.setup.tools:
                (type(self).tool_binder or bind_tools)(self.agent, list(self.setup.tools))
                self.setup.report_used("tool", "task_tools", detail=_describe(self.setup.tools))
        servers = {} if self._agent_connects else await self.setup.connect_mcp_servers()
        if servers:
            bind_mcp_servers(self.agent, servers)
            for name in servers:
                self.setup.report_used("mcp_server", name, detail=f"agent.{name}")
        if attachments:
            return await method(task, attachments=attachments)
        return await method(task)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # An agent releases what it started in ``aclose()``. One that has only ``discard()``
        # (the earlier name for taking down what the constructor set up) is asked that way.
        closing = getattr(self.agent, "aclose", None)
        if not callable(closing):
            closing = getattr(self.agent, "discard", None)
        if callable(closing):
            result = closing()
            if inspect.isawaitable(result):
                await result


class HarnessBase:
    """A harness with the protocol's duties done: subclass it and write two methods.

    ``build_agent(llm, setup, **settings)``
        Build and return the agent. Called once, by the constructor.
    ``run_turn(agent, task)`` or ``run_turn(agent, task, attachments)``
        Await the agent's turn and return its result.

    ::

        class MyHarness(HarnessBase):
            def build_agent(self, llm, setup, **settings):
                return MyAgent(llm=llm, workdir=setup.workdir, **settings)

            async def run_turn(self, agent, task):
                return await agent.solve(task)

    The base class is the rest of the protocol. ``solve`` does these steps, in this order,
    and each is a method a subclass can override on its own:

    1. :meth:`check_attachments`, when the task carries any: refuse them if the turn cannot
       take them. Nothing is bound or connected before this.
    2. :meth:`bind_tools`, when the task brings tools.
    3. :meth:`bind_mcp_servers`, when MCP servers are granted.
    4. :meth:`bind_skills`, when the task brings a skills folder. It comes last, so every
       name a tool or a server took is already on the agent and a skill never shadows one.
    5. A check that every part was reported as used (:func:`unused_task_parts`). A step that
       forgot to report fails here, before the first model call, and not in the host's
       check after the turn.
    6. :meth:`run_turn`.

    The steps 2 to 5 run once, also when ``solve`` is called again. ``close`` calls
    :meth:`close_agent` once and releases the skills the base class loaded; a second call
    does nothing. When the last turn failed or was cancelled and closing fails too, the
    closing failure is logged and kept as ``cleanup_failure`` and not raised, so the host sees
    the turn's own error and records that the clean-up is unconfirmed.

    The default of each step fits an agent that the default harness could run: the tools as
    ``agent.task_tools`` and as function tools in ``agent.extra_tools``, each server the host
    connected as ``agent.<server>``. A task's skills are refused unless the subclass says
    how its agent takes them (see :meth:`bind_skills`).

    The harness holds its agent (``self.agent``); it is not one. A subclass that is also a
    NOOA ``Agent`` is refused: the methods of this class would be capabilities of the agent
    and visible to its model.
    """

    harness_protocol = HARNESS_PROTOCOL

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        from nooa import Agent

        if issubclass(cls, Agent):
            raise TypeError(
                f"{cls.__name__} is a HarnessBase and an Agent: the harness's methods would be "
                "visible to the model. Keep the agent a class of its own and build it in "
                "build_agent()"
            )

    def __init__(self, llm: Any, setup: TaskSetup, **settings: Any) -> None:
        self.setup = setup
        self._closed = False
        self._bound = False
        self._bind_failure: BaseException | None = None
        # Whether the last turn failed or was cancelled: only then is a failed close logged
        # and not raised.
        self._turn_failed = False
        # Set when closing failed after such a turn; the host records it with the episode
        # (``runtime["cleanup_unconfirmed"]``), as it does for ``BenchAgentHarness``.
        self.cleanup_failure: str | None = None
        # The task's skills, loaded here and bound when the turn starts. Each has a shell of
        # its own, which close() releases.
        self._task_skills: list[TextSkill] = []
        if setup.skills_dir is not None:
            if type(self).bind_skills is HarnessBase.bind_skills:
                # Refused before anything is built: a task that cannot run starts nothing.
                raise ValueError(self._skills_refusal())
            # Read before the agent exists, and where the host staged the folder for the
            # constructor: a task whose skills cannot be loaded starts nothing either.
            self._task_skills = task_declarations(setup.skills_dir).instantiate()
        self.agent = self.build_agent(llm, setup, **settings)

    # --- the two methods a subclass writes --------------------------------------------------

    def build_agent(self, llm: Any, setup: TaskSetup, **settings: Any) -> Any:
        """Build and return the agent for this task. A subclass must write this.

        ``llm`` is the model client, ``settings`` are the run's own settings. Take from
        ``setup`` what the agent's constructor needs (``setup.workdir``, ``setup.sessions_dir``,
        ``setup.command_timeout_seconds``). Do not bind tools, servers or skills here: a
        binding can be refused, and the host can close only a harness that was built.

        It has nothing it must report. A part of the set-up the agent cannot use (the
        metadata, a session folder) is best reported as a set-up event with the outcome
        ``skipped`` (:func:`nooa.setup_log.setup_event`), so the run's report shows it.
        """
        raise NotImplementedError(f"{type(self).__name__} must define build_agent()")

    async def run_turn(self, agent: Any, task: str) -> Any:
        """Run the agent's turn on ``task`` and return its result. A subclass must write this.

        Everything the task brings is bound and reported when this is called. A turn that
        can take the task's media names a third parameter, ``attachments`` (a list, empty
        when the task carries none); for a turn without it, a task with attachments is
        refused (:meth:`check_attachments`). It has nothing it must report.
        """
        raise NotImplementedError(f"{type(self).__name__} must define run_turn()")

    # --- the steps, each overridable on its own ---------------------------------------------

    def check_attachments(self, agent: Any, attachments: list[Any]) -> None:
        """Raise when the turn cannot take ``attachments``; called only when there are some.

        The default refuses them unless :meth:`run_turn` names ``attachments``. It runs
        before anything is bound or connected, so a grant's headers are never sent for a
        turn that cannot start. Nothing to report.
        """
        if "attachments" not in _keywords(self.run_turn):
            raise ValueError(
                f"the task carries {len(attachments)} attachment(s), but "
                f"{type(self).__name__}.run_turn takes no `attachments`; running it without "
                "them would be a different task"
            )

    def bind_tools(self, agent: Any, tools: list[Tool]) -> None:
        """Put the task's tools on the agent; called only when the task brings tools.

        The default is :func:`bind_tools`: ``agent.task_tools``, and function tools in
        ``agent.extra_tools`` when the agent keeps that list.

        Must report: ``self.setup.report_used("tool", <attribute>)`` once the tools are on
        the agent, or with the outcome ``"given"`` when the agent was handed them and binds
        them itself.
        """
        bind_tools(agent, tools)
        self.setup.report_used("tool", "task_tools", detail=_describe(tools))

    async def bind_mcp_servers(self, agent: Any, grants: Mapping[str, Mapping[str, Any]]) -> None:
        """Give the agent the granted MCP servers; called only when there are grants.

        The default asks the host to connect them (:meth:`TaskSetup.connect_mcp_servers`,
        which reports each as ``connected``) and puts each on the agent
        (:func:`bind_mcp_servers`). The host closes what it connected.

        Must report, for every required server:
        ``self.setup.report_used("mcp_server", <name>)`` once it is on the agent. An agent
        that connects servers itself is handed ``grants`` instead, and the step reports each
        with the outcome ``"given"``.
        """
        servers = await self.setup.connect_mcp_servers()
        bind_mcp_servers(agent, servers)
        for name in servers:
            self.setup.report_used("mcp_server", name, detail=f"agent.{name}")

    def bind_skills(self, agent: Any, skills: list[TextSkill]) -> None:
        """Put the task's skills on the agent; called only when the task brings a skills folder.

        ``skills`` are the folder's skills, loaded by the constructor in source folder order.
        The base class releases each one's shell in ``close``.

        The default refuses the task, and it does so in the constructor, before the agent is
        built. There is no way to bind a skill that is right for every agent: a skill is
        usable only if the agent's model can reach it, and how it does is the agent family's
        own business. An attribute on an agent whose model only calls function tools would
        be reported as bound and never be read, which is the silent drop this protocol
        forbids. A subclass therefore says how its agent takes skills by overriding this.
        For a NOOA agent whose model writes Python against ``self``, the ready-made way is
        one line in the class body::

            bind_skills = HarnessBase.bind_skills_as_attributes

        Must report: ``self.setup.report_skill_bindings(records)`` with one record for each
        skill bound (:func:`nooa.task_skills.task_skill_records` makes them from the mapping
        of attribute name to skill that :func:`nooa.task_skills.allocate_task_skills` returns).
        """
        raise ValueError(self._skills_refusal())

    def bind_skills_as_attributes(self, agent: Any, skills: list[TextSkill]) -> None:
        """A :meth:`bind_skills` for a NOOA agent whose model writes Python against ``self``.

        Each skill becomes ``agent.<name>`` and is named in the agent's context with how to
        read it (:func:`bind_task_skills`). A skill gets its declared name when that is free
        on the agent, else ``skill_<name>``; the task's tools and servers are bound before
        the skills, so they keep their names. Reports each binding.
        """
        bound = allocate_task_skills(skills, dir(agent))
        bind_task_skills(agent, bound)
        self.setup.report_skill_bindings(task_skill_records(bound))

    async def close_agent(self, agent: Any) -> None:
        """Release what the agent started; called once, from ``close``.

        The default awaits ``agent.aclose()`` when the agent has one. Services the agent
        left running on purpose are kept. Nothing to report.
        """
        closing = getattr(agent, "aclose", None)
        if callable(closing):
            result = closing()
            if inspect.isawaitable(result):
                await result

    # --- the protocol: a subclass leaves these alone ----------------------------------------

    def _skills_refusal(self) -> str:
        return (
            f"the task brings skills ({self.setup.skills_dir}), and {type(self).__name__} does "
            "not say how its agent takes them (HarnessBase.bind_skills); running it without "
            "them would be a different task"
        )

    async def _bind(self) -> None:
        """Bind what the task brings, once, and check that each part was reported."""
        if self._bind_failure is not None:
            raise RuntimeError(
                "the task's parts could not be bound when the turn first started"
            ) from self._bind_failure
        if self._bound:
            return
        setup = self.setup
        try:
            if setup.tools:
                self.bind_tools(self.agent, list(setup.tools))
            if setup.mcp_servers:
                await self.bind_mcp_servers(self.agent, setup.mcp_servers)
            if setup.skills_dir is not None:
                self.bind_skills(self.agent, list(self._task_skills))
            unused = unused_task_parts(setup)
            if unused:
                raise RuntimeError(
                    f"{type(self).__name__} did not report what it bound: "
                    + "; ".join(unused)
                    + ". The step that binds a part reports it (TaskSetup.report_used, "
                    "TaskSetup.report_skill_bindings)"
                )
        except BaseException as error:
            # Kept: a second solve() must not bind half of the task again, nor run without it.
            self._bind_failure = error
            raise
        self._bound = True

    async def solve(self, task: str, attachments: list[Any] | None = None) -> Any:
        try:
            if attachments:
                self.check_attachments(self.agent, list(attachments))
            # Bound here and not in the constructor: a binding can be refused, and only a
            # harness that exists can be closed by the host.
            await self._bind()
            if "attachments" in _keywords(self.run_turn):
                result = await self.run_turn(self.agent, task, attachments=list(attachments or ()))
            else:
                result = await self.run_turn(self.agent, task)
        except BaseException:
            self._turn_failed = True
            raise
        # The last turn succeeded: an earlier failure (a refused attachment, say) must not
        # make close() hide a failed release.
        self._turn_failed = False
        return result

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self._release()
        except Exception as error:
            if not self._turn_failed:
                raise
            # The turn's own failure (or its cancellation) is what the host must see; the
            # failed release is kept for the episode and logged beside it.
            self.cleanup_failure = f"{type(error).__name__}: {error}"
            logger.warning(
                "closing %s after a failed turn failed", type(self).__name__, exc_info=True
            )

    async def _release(self) -> None:
        """Close the agent, then the shell of each of the task's skills, whatever fails."""
        failures: list[BaseException] = []
        try:
            await self.close_agent(self.agent)
        except Exception as error:
            failures.append(error)
        for skill in self._task_skills:
            try:
                closing = skill.detach()
                if inspect.isawaitable(closing):
                    await closing
            except Exception as error:
                failures.append(error)
        if failures:
            raise failures[0]
