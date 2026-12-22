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

from pydantic import BaseModel

from nooa.llm import Tool
from nooa.setup_log import setup_event
from nooa.skill import Skill

__all__ = [
    "HARNESS_PROTOCOL",
    "DefaultHarness",
    "Harness",
    "TaskSetup",
    "TaskTool",
    "ToolBinder",
    "bind_mcp_servers",
    "bind_tools",
    "check_harness",
    "is_harness",
    "tools_skill",
    "unused_task_parts",
]

# The version of this contract, and the value of a harness class's ``harness_protocol``.
HARNESS_PROTOCOL = 1


@dataclass(frozen=True, slots=True)
class TaskTool:
    """A tool the environment gives the agent: what the model is told, and the function to run.

    ``parameters_model`` describes the arguments; without one they are read from the
    function's signature. :meth:`llm_tool` is the description a model request carries.
    """

    name: str
    description: str
    callable: Callable[..., Any]
    parameters_model: type[BaseModel] | None = None

    def llm_tool(self) -> Tool:
        """The tool as a model request names it (no function: the strategy runs the tool)."""
        return Tool.from_callable(
            self.callable,
            name=self.name,
            description=self.description,
            parameters_model=self.parameters_model,
        )


ToolBinder = Callable[[Any, list[TaskTool]], None]

# What the OpenAI and Anthropic APIs accept for a function name.
_FUNCTION_NAME_LIMIT = 64


# The outcomes that say a part of the task is in use.
_USED = frozenset({"bound", "connected", "given"})


def _skill_method(tool: TaskTool) -> Callable[..., Awaitable[Any]]:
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
    tools: Iterable[TaskTool], *, name: str = "TaskTools", attr: str = "task_tools"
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


def _describe(tools: Iterable[TaskTool]) -> str:
    names = [tool.name for tool in tools]
    return f"{len(names)} tool(s): " + ", ".join(names)


@dataclass(frozen=True)
class TaskSetup:
    """Everything one task brings, as the host hands it to a harness.

    ``workdir``
        The task's workspace, a directory on the machine the harness runs on. An agent that
        needs a shell opens its own there.
    ``tools``
        The task's function tools (:class:`TaskTool`), ready to call. An agent with a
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
    tools: tuple[TaskTool, ...] = ()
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


def _parameter(callable_: Callable[..., Any], name: str) -> inspect.Parameter | None:
    """The parameter ``name`` of ``callable_`` when it can be passed by keyword, else ``None``."""
    try:
        parameter = inspect.signature(callable_).parameters.get(name)
    except (TypeError, ValueError):
        return None
    kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return parameter if parameter is not None and parameter.kind in kinds else None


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


def bind_tools(agent: Any, tools: list[TaskTool], *, attr: str = "task_tools") -> None:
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
            extra.append(TaskTool(name=name, description=description, callable=call))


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
        self._mcp_bound = False
        self._bind_failure: Exception | None = None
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
        if self._bind_failure is not None:
            # A binding that failed may have put part of the task on the agent. A later turn
            # must not run on that, and gets the first failure, not a consequence of it.
            raise self._bind_failure
        try:
            if not self._prepared:
                # Bound here and not in the constructor: a binding can be refused, and only a
                # harness that exists can be closed by the host.
                self._prepared = True
                if self.setup.tools:
                    (type(self).tool_binder or bind_tools)(self.agent, list(self.setup.tools))
                    self.setup.report_used("tool", "task_tools", detail=_describe(self.setup.tools))
            servers = {} if self._agent_connects else await self.setup.connect_mcp_servers()
            if servers and not self._mcp_bound:
                # Once: the connected servers are cached, and a second turn finds them bound.
                bind_mcp_servers(self.agent, servers)
                self._mcp_bound = True
                for name in servers:
                    self.setup.report_used("mcp_server", name, detail=f"agent.{name}")
        except Exception as error:
            self._bind_failure = error
            raise
        parameter = _parameter(method, "attachments")
        if attachments or (parameter is not None and parameter.default is inspect.Parameter.empty):
            # A method that requires ``attachments`` gets an empty list for a task without any.
            return await method(task, attachments=list(attachments or ()))
        return await method(task)

    async def close(self) -> None:
        if self._closed:
            return
        # An agent releases what it started in ``aclose()``. One that has only ``discard()``
        # (the earlier name for taking down what the constructor set up) is asked that way.
        closing = getattr(self.agent, "aclose", None)
        if not callable(closing):
            closing = getattr(self.agent, "discard", None)
        if callable(closing):
            result = closing()
            if inspect.isawaitable(result):
                await result
        # Marked closed only once the release has finished: a close that was cancelled half
        # way can be called again and then completes it.
        self._closed = True
