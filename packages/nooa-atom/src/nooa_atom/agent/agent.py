# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Atom agent: one work vocabulary, ``self.jobs`` runs shells and subagents.

``AtomAgent`` is the agent ``nooa atom`` runs (spec ``nooa_atom.agent:AtomAgent``,
also spelled ``nooa_atom.agent.agent:AtomAgent``). It builds on the private
``AtomAgentBase`` (``nooa_atom.agent.base``): the workspace tools (files,
repo, todos, skills, ``self.v``) and the session plumbing. On top of that it
has its own turn methods, and background jobs and child sessions are the
generic ``WorkManager`` with its ``Shell`` and ``Subagent`` work.

Its cells see this module's names (``AtomCodeAct``), not the base module's
names that inheritance would otherwise bring in. A subclass defined
elsewhere sees this module's names plus its own module's names.

A session saved by an earlier Atom (the ``delegate``/``spawn``/``JobsApi``
interface, or this agent's spike spelling
``nooa_atom.agent.unified:UnifiedAtomAgent``) loads as this class. See
``AtomAgent.after_restore`` for what carries over.
"""

from __future__ import annotations

from typing import Annotated, Any, ClassVar

# Cells see this module's names: the model builds Done/TaskResult/Todo, Shell and
# Subagent work, and Context/strategy/PredictStrategy for skill and method writing.
from nooa import Context, hidden, strategy
from nooa.agentdoc import doc, spec
from nooa.config import effective
from nooa.errors import hints as _hints
from nooa.interactive import Done, NeedInput, Waiting
from nooa.runtime.context_vars import capture_overflow
from nooa.runtime.execution_namespace import ExecutionNamespace
from nooa.snapshot import cut as _cut
from nooa.snapshot import render_output as _render_output
from nooa.strategies import CodeActV2, PredictStrategy  # noqa: F401
from nooa_atom.agent.prefill import NotificationPrefill as _NotificationPrefill
from nooa_atom.agent.work_manager import Job, JobEvent, Throttle, WorkManager
from nooa_atom.agent.work_shell import CommandResult, Shell
from nooa_atom.agent.work_subagent import Question, Subagent, note_running_job
from nooa_atom.limits import AtomLimits
from nooa_atom.session.items import TaskResult  # noqa: F401
from nooa_atom.skills.manager import SkillManager, call_form
from nooa_atom.tools.todo_list import Todo, TodoList  # noqa: F401

with hidden:
    import contextvars
    import inspect
    import logging
    import re
    import sys
    import time
    import types

    from nooa import no_trace
    from nooa.config import CodeActConfig, PredictConfig, TruncationConfig
    from nooa.config.truncation_config import CaptureConfig, FormatConfig
    from nooa.interactive import InteractiveAgent, require_task_result
    from nooa.runtime.capture_scope import CaptureScope
    from nooa.runtime.channels import ChannelReader
    from nooa.runtime.harness_metrics import HarnessMetrics, get_harness_metrics
    from nooa.runtime.pprint import pprint as runtime_pprint
    from nooa.semantic import check_return_type
    from nooa.storage.markers import nosnapshot
    from nooa.strategies.codeact import current_cell_tag
    from nooa.strategy_validation import InvariantError
    from nooa.tools import TodoManager
    from nooa.tools.shell_lifecycle import shell_service_scope
    from nooa.tools.shell_tools import FileWrite, Match
    from nooa_atom.agent import work_shell
    from nooa_atom.agent.base import _ATOM_VIEW, AtomAgentBase, session_title_request  # noqa: F401
    from nooa_atom.agent.conditions import PERSON_NAMES
    from nooa_atom.agent.done_reflection import (
        CurrentCallPredictView,
        DoneReflectionPlan,
        reflect_accepted_done,
    )
    from nooa_atom.agent.metrics import atom_metrics
    from nooa_atom.agent.preload import Preload, normalize_preload, resolve_preload
    from nooa_atom.agent.reflection_gate import _ReflectionGate
    from nooa_atom.agent.roles import CONTRACTS, TurnPolicy, contract_for

__all__ = ["AtomAgent", "Files"]

with hidden:
    _logger = logging.getLogger(__name__)

    _REFLECTION_MAX_OUTPUT_TOKENS = 2048
    """The reply ceiling the done reflection loads its model with (a bounded plan)."""


class Files:
    """Read and edit workspace files (paths relative to the workspace); run commands with ``Shell``."""

    __nosnapshot__ = True

    def __init__(self, shell: Any) -> None:
        self._shell = shell

    async def read(self, path: str, lines: tuple[int, int] | None = None) -> Match:
        """Read a file, or a 1-indexed inclusive line range, as a ``Match``."""
        return await self._shell.read(path, lines)

    async def replace(self, path: str, old: str, new: str) -> FileWrite:
        """Replace the one occurrence of ``old`` in the file with ``new``."""
        return await self._shell.replace(path, old, new)

    async def replace_match(self, match: Match, new: str) -> FileWrite:
        """Rewrite the lines a ``Match`` covers (from ``read``)."""
        return await self._shell.replace(match, new)

    async def write_file(self, path: str, content: str) -> FileWrite:
        """Create or overwrite a file."""
        return await self._shell.write_file(path, content)


@hidden
class _AgentJobs(WorkManager):
    """The agent's ``self.jobs``: also refuses names a ``Waiting`` already means."""

    def __init__(self, agent: Any, **kwargs: Any) -> None:
        super().__init__(agent._jobs_in, **kwargs)
        self._agent = agent

    def _launch(self, work: Any, *, name: str | None, **options: Any) -> Job:
        # launch(), after() and every() all start here, so one check covers them.
        if name is not None and (
            name in PERSON_NAMES or name in self._agent.queue_manager.channels()
        ):
            if inspect.iscoroutine(work):
                work.close()
            raise ValueError(f"{name!r} names a channel or the person; pick another job name")
        return super()._launch(work, name=name, **options)


# CodeActV2's python_cell description names the legacy delegation method.
_LEGACY_TOOL_HINT: Annotated[str, hidden] = (
    "If `self` exposes delegation, inspect its documentation with `print(doc(self.delegate))`."
)
_TOOL_HINT: Annotated[str, hidden] = (
    "Run commands with `sh = Shell()`: `r = await sh.run(cmd)` waits for the result; "
    '`self.jobs.launch(sh.run(cmd), name="build")` runs it in the background. Child agents '
    "also go on `self.jobs`, documented in the python_cell_tools block. python_cell runs in Atom's own Python (your thinking "
    "environment). The task's code, packages and tests live in the task environment: run them "
    'through a Shell (e.g. sh.run("python3 script.py")); don\'t install task packages into '
    "Atom's Python."
)

# What a cell error names, read from the exception or, on the sandbox path
# (which reports the error as text), from the formatted text.
_ERROR_TEXT = {
    NameError: re.compile(r"^NameError: name '(?P<name>\w+)' is not defined", re.MULTILINE),
    ModuleNotFoundError: re.compile(
        r"^ModuleNotFoundError: No module named '(?P<name>[\w.]+)'", re.MULTILINE
    ),
    AttributeError: re.compile(
        r"^AttributeError: '(?P<type>\w+)' object has no attribute '(?P<name>\w+)'",
        re.MULTILINE,
    ),
}


def _error_name(
    error: BaseException, formatted: str, kind: type[BaseException], owner: Any = None
) -> str | None:
    """The name a ``kind`` error is about, else None.

    For ``AttributeError`` only an attribute of ``owner`` counts (by identity,
    or by type name in the text).
    """
    if type(error) is kind:
        if kind is AttributeError and getattr(error, "obj", None) is not owner:
            return None
        name = getattr(error, "name", None)
        if isinstance(name, str) and name:
            return name
    match = _ERROR_TEXT[kind].search(formatted)
    if match is None:
        return None
    if kind is AttributeError and match.group("type") != type(owner).__name__:
        return None
    return match.group("name")


def _mcp_tool_hint(agent: Any, error: BaseException, formatted: str) -> str | None:
    """Name the MCP server of a tool called as a bare name or as ``self.<tool>``; counted."""
    skills = getattr(agent, "skills", None)
    if not isinstance(skills, SkillManager):
        return None
    name = _error_name(error, formatted, NameError) or _error_name(
        error, formatted, AttributeError, agent
    )
    if not name:
        return None
    server = skills.mcp_tool_server(name)
    if server is None:
        return None
    atom_metrics().mcp_tool_name_hint(f"{server}.{name}")
    return f"`{name}` is a tool of MCP server {server}: {call_form(server, name)}"


def _name_error_hint(agent: Any, error: BaseException, formatted: str) -> str | None:
    """Point a cell's ``name 'x' is not defined`` at the python_cell_state block; counted."""
    name = _error_name(error, formatted, NameError)
    if name is None:
        return None
    hint = (
        "Live names are listed in the python_cell_state block; python_cell_state() lists up to "
        "20 (both may omit some). Check both and your context before recreating a name."
    )
    if name == "sh":
        hint += " Create it first, e.g. `sh = Shell()`."
    atom_metrics().name_error_hint(name)
    return hint


def _module_not_found_hint(agent: Any, error: BaseException, formatted: str) -> str | None:
    """Point a cell's ``No module named 'x'`` at the task's python3; counted.

    A cell runs in Atom's Python, which usually lacks the task's packages.
    """
    name = _error_name(error, formatted, ModuleNotFoundError)
    if name is None:
        return None
    module = name.split(".", 1)[0]
    atom_metrics().module_not_found_hint(name)
    return (
        "python_cell runs in Atom's own Python, not the task's; the task's python3 may have "
        f'{module}: check with await sh.run("python3 -", stdin="import {module}")'
    )


# After the cut line of a cell print no file keeps (capture config; Atom keeps a file by default).
_CUT_PRINT_HINT = "Write large output to a file and read it with self.files.read(path)."


def _inactive_skill_classes(agent: Any) -> list[type]:
    """Classes of code skills that are loaded but not active (not listed in the stub)."""
    skills = getattr(agent, "skills", None)
    if not isinstance(skills, SkillManager):
        return []
    active = set(skills.activated())
    classes: list[type] = []
    for key in skills.loaded():
        if key in active:
            continue
        try:
            classes.append(type(skills.registry[key]))
        except Exception:  # a skill that cannot be looked up is simply not listed
            continue
    return classes


def _preloaded_names(agent: Any) -> dict[str, Any]:
    """The names ``agent``'s ``preload`` binds in its cells, imported on first use."""
    resolve = getattr(agent, "_preloaded_names", None)
    return resolve() if callable(resolve) else {}


# The hints a failed cell can get; the first that applies is the only one added.
_CELL_ERROR_HINTS = (_mcp_tool_hint, _name_error_hint, _module_not_found_hint)


@hidden
class AtomCodeAct(CodeActV2):
    """CodeActV2 whose cells see this module's names, not the base module's legacy names.

    An ``AtomAgent`` subclass defined in another module (a ``file.py:Class``
    agent) sees this module's names too, and its own module's names win.
    It also makes the agent's workspace the default ``cwd`` of ``Shell()``
    for the turn (and the jobs it launches), and the agent the owner that
    closes the Shells they start.
    """

    async def execute(self, runtime: Any, call: Any) -> Any:
        # The generation's cell context: the default cwd, the Shell owner and the
        # cell-output folder. Set for this generation only and reset after it, so
        # a nested generation (a child agent awaited inside a cell) cannot leave
        # its own context installed for the parent's later cells.
        tokens: list[tuple[contextvars.ContextVar[Any], contextvars.Token[Any]]] = []
        cwd = getattr(runtime.agent, "cwd", None)
        if cwd is not None:
            tokens.append((work_shell.default_cwd, work_shell.default_cwd.set(str(cwd))))
        owner = getattr(runtime.agent, "_shells", None)
        if owner is not None:  # the session closes the Shells its cells start
            tokens.append((work_shell.shell_owner, work_shell.shell_owner.set(owner)))
            # Cell output goes to the session's folder: kept until it closes.
            # Whether a cell writes a file at all is the agent's
            # ``TruncationConfig.overflow_files``, read by the capture itself.
            folder = owner.overflow_dir()
            if folder is not None:
                tokens.append((capture_overflow, capture_overflow.set(folder)))
        contract = _turn_contract(runtime.agent, call)
        if contract is not None:
            # A role's turns return what its contract says: a delegated role
            # finishes with a TaskResult, so return_result validates against
            # that union and the strategy's hints name it.
            call.return_type = contract.return_type
        try:
            result = await super().execute(runtime, call)
        finally:
            for var, token in reversed(tokens):
                var.reset(token)
        if isinstance(result, TaskResult):
            if contract is not None and contract.settle_work:
                await owner.accept_handoff(result)
            result = finished(result)
        if (
            call.method_name == "handle"
            and runtime.agent._done_reflection
            and isinstance(result, Done)
        ):
            runtime.agent._reflection_candidate = (result, call.id, call.task_tag)
        return result

    def _extract_module_context(
        self, agent_module: types.ModuleType, agent: Any | None = None
    ) -> dict[str, Any]:
        this_module = sys.modules[__name__]
        context = super()._extract_module_context(this_module, agent=None)
        if agent_module is not this_module:
            context.update(super()._extract_module_context(agent_module, agent=None))
        if agent is not None:
            # A host's preloaded libraries (``AtomAgent(preload=...)``); the
            # agent's own module names win.
            for name, value in _preloaded_names(agent).items():
                context.setdefault(name, value)
            self._import_dynamic_classes(agent, agent_module, context)
        return context

    async def python_cell_context(self, runtime: Any) -> str:
        agent_module = inspect.getmodule(type(runtime.agent))
        if agent_module is None:
            return ""
        context = self._extract_module_context(agent_module, agent=runtime.agent)
        call = getattr(runtime, "current_call", None)
        namespace = getattr(call, "execution_namespace", None)
        if namespace is None:
            namespace = getattr(runtime.agent, "_handle_namespace", None)
        if namespace is not None:
            context = namespace.advertised_framework(
                context, dynamic_names=self._framework_bindings(runtime)
            )
        # The stub lists only names worth using; private or hidden helper types
        # (``_AgentJobs`` behind ``self.jobs``) stay bound in cells, unlisted.
        # Inactive skills stay bound (activating one needs no new names) but
        # unlisted: the stub shows what is in use, self.skills the rest.
        inactive = _inactive_skill_classes(runtime.agent)
        context = {
            name: value
            for name, value in context.items()
            if not name.startswith("_")
            and getattr(value, "_agentdoc_hidden", False) is not True
            and not any(value is cls for cls in inactive)
        }
        return self._render_execution_context_stub(
            context, {agent_module.__name__, __name__}, self.config.restrictions.blocked_modules
        )

    async def python_cell_state_context(self, runtime: Any) -> str:
        """One line: ``Cell locals: name (type), ...``, then the cell's imports, if any.

        The same inventory as CodeActV2's block (``python_cell_state()`` has
        all of it), without its heading and explanations.
        """
        call = getattr(runtime, "current_call", None)
        if call is not None and getattr(call, "execution_namespace", None) is not None:
            inventory = call.execution_namespace.inventory()
            label = self._python_cell_state_label
            names = ", ".join(
                f"{label(name, max_chars=80)} ({label(kind, max_chars=80)})"
                for name, kind in inventory["names"].items()
            )
            return (
                "Retained Python names: " + (names or "none") + f"; omitted: {inventory['omitted']}"
            )[:2000]
        state = self._cell_state(call)
        label = self._python_cell_state_label

        def listing(items: list[str], more: str) -> str:
            shown = ", ".join(items[:20])
            return f"{shown} (+{len(items) - 20} more; `{more}`)" if len(items) > 20 else shown

        locals_ = [
            f"{label(name, max_chars=80)} ({label(kind, max_chars=80)})"
            for name, kind in sorted(state["cell_locals"].items())
        ]
        line = "Cell locals: " + (listing(locals_, "print(python_cell_state())") or "none")
        imports = [
            f"{label(name, max_chars=80)} → {label(module, max_chars=80)}"
            for name, module in sorted(state["cell_imports"].items())
        ]
        if imports:
            more = 'print(python_cell_state()["cell_imports"])'
            line += "; imports: " + listing(imports, more)
        return line

    def _format_execution_error(self, runtime: Any, result: Any, code: str, **kwargs: Any) -> str:
        """Add the first hint of ``_CELL_ERROR_HINTS`` that applies to a failed cell."""
        formatted = super()._format_execution_error(runtime, result, code, **kwargs)
        if result.error is None:
            return formatted
        agent = getattr(runtime, "agent", None)
        for hint_for in _CELL_ERROR_HINTS:
            hint = hint_for(agent, result.error, formatted)
            if hint:
                return f"{formatted}\n\n{hint}"
        return formatted

    def _build_execute_python_tool(self) -> Any:
        tool = super()._build_execute_python_tool()
        description = tool.description.replace(_LEGACY_TOOL_HINT, _TOOL_HINT)
        return tool.model_copy(update={"description": description})


# ---- turn conditions ---------------------------------------------------------


@hidden
def _active(job: Job) -> bool:
    """Running work that will deliver: not a resource with nothing in flight."""
    if job._kind != "resource":
        return True
    return any(request._status == "running" for request in job._requests)


@hidden
def _deliverable(agent: Any) -> set[str]:
    """Names a ``Waiting`` may name: what will deliver, or already has (unread)."""
    names: set[str] = set()
    jobs: WorkManager = agent.jobs
    for job in jobs.running():
        if _active(job):
            names.add(job.name)
            names.add("jobs")
    channels = agent.queue_manager.channels()
    unread = channels.get("jobs")
    if unread is not None and unread.qsize():
        names.add("jobs")
        for event in unread.snapshot():
            name = getattr(event, "name", None)
            if isinstance(name, str):
                names.update({name, name.split("#", 1)[0]})
    names |= {name for name, channel in channels.items() if channel.qsize() > 0}
    for handle in agent.queue_manager.running_handles():
        names.update(key for key in (handle.name, handle.label) if key)
    return names - PERSON_NAMES


@hidden
def _check_waiting(agent: Any, result: Any, *, fix: str) -> None:
    if not isinstance(result, Waiting):
        return
    ok = _deliverable(agent)
    unmet = [name for name in result.on if name not in ok]
    if not unmet:
        return
    reasons = []
    policy = getattr(agent, "_turn_policy", "interactive")
    if policy == "child" and any(name in PERSON_NAMES for name in unmet):
        fix = _CHILD_ASKS  # a child asks through NeedInput, never by waiting
    for name in unmet:
        job = agent.jobs.get(name) if isinstance(name, str) else None
        if name in PERSON_NAMES:
            atom_metrics().waiting_on_person_rejected(policy)
            if policy == "child":
                reasons.append(f"Waiting on {name!r}, but your parent is not a job.")
            else:
                reasons.append(f"Waiting on {name!r}, but the person is not a job.")
        elif job is not None and job.status == "running":
            reasons.append(
                f"{name!r} is an idle resource: nothing arrives until you send it work "
                f"(req = self.jobs.get({name!r}).send(...)); then wait on the request."
            )
        elif job is not None:
            reasons.append(
                f"{name!r} already {job.status}: read self.jobs.get({name!r}) (.result or .error)."
            )
        else:
            reasons.append(f"Waiting on {name!r}, but no running job has that name.")
    shown = ", ".join(repr(name) for name in sorted(ok)) or "nothing"
    raise InvariantError(
        " ".join(reasons) + f" Waiting is only for work that will deliver. {fix} "
        f"Can deliver now: {shown}."
    )


@hidden
def require_deliverable_wait(agent: Any, result: Any, call: Any) -> None:
    """Interactive turns: ``Waiting.on`` names only work that will deliver."""
    _check_waiting(agent, result, fix=CONTRACTS["interactive"].waiting_fix)


@hidden
def require_deliverable_wait_unattended(agent: Any, result: Any, call: Any) -> None:
    """Unattended turns: the same check, with the unattended fix."""
    _check_waiting(agent, result, fix=CONTRACTS["unattended"].waiting_fix)


@hidden
def require_settled_work(agent: Any, result: Any, call: Any) -> None:
    """Unattended turns: ``Done`` leaves no running command, task or request behind.

    Idle resources (an open shell or kept subagent with nothing in flight)
    may stay; the session closes them. Under a host's
    ``preserve_background_services()`` scope a ``TaskResult`` may name jobs in
    ``leave_running``: those are accepted and left running when the session
    closes, and the refusal of any other running job names that field and
    says that a Shell's background processes stay up.
    """
    if not isinstance(result, (Done, TaskResult)):
        return
    running = {job.name: job for job in agent.jobs.running() if _active(job)}
    keeps = shell_service_scope.get() is not None  # a host that keeps a Shell's processes
    leave = list(dict.fromkeys(getattr(result, "leave_running", None) or ()))
    handoff = _check_leave_running(leave, running, keeps) if leave else {}
    live = [name for name in running if name not in leave]
    if live:
        names = ", ".join(repr(name) for name in live)
        finished = type(result).__name__
        # Closing the session cancels a job, which stops its command. Under a service scope
        # the agent can name the jobs to keep (their commands are left to the host), and a
        # Shell's background processes stay up.
        services = (
            " To finish and leave a job running, for a server that must still answer after "
            f"you finish, name it: TaskResult(..., leave_running=[{names}]). A Shell's "
            "background processes stay up too: `await sh.run('cmd > cmd.log 2>&1 &')`."
            if keeps
            else ""
        )
        raise InvariantError(
            f"{finished} while work still runs: {names}. Await it, cancel it "
            "(await self.jobs.get(name).cancel()), or return Waiting(on=[...]) until it "
            "delivers. Idle shells and subagents may stay open." + services
        )
    agent._shells.propose_handoff(handoff)


@hidden
def _check_leave_running(
    leave: list[str], running: dict[str, Job], keeps: bool
) -> dict[Job, Shell]:
    """``TaskResult.leave_running`` names running jobs whose Shell command a host can keep."""
    shown = ", ".join(repr(name) for name in leave)
    if not keeps:
        raise InvariantError(
            f"leave_running names {shown}, but nothing keeps a job running after this task "
            "ends here: jobs stop when you finish. Cancel them or wait for them, and return "
            "the TaskResult without leave_running."
        )
    unknown = [name for name in leave if name not in running]
    if unknown:
        raise InvariantError(
            "leave_running names no running job: "
            + ", ".join(repr(name) for name in unknown)
            + ". Running jobs: "
            + (", ".join(repr(name) for name in running) or "none")
            + "."
        )
    handoff = {}
    for name in leave:
        job = running[name]
        shell = _launched_shell(job._work)
        if shell is None:
            raise InvariantError(
                "Only a job that runs a Shell command can be left running, as in "
                f"self.jobs.launch(sh.run('cmd'), name=...): {name!r} is not one. "
                "Cancel it or wait for it."
            )
        if shell in handoff.values():
            raise InvariantError("Only one foreground command per Shell can be left running.")
        handoff[job] = shell
    return handoff


@hidden
def _launched_shell(work: Any) -> Shell | None:
    """Recognize a direct Shell.run at launch, even before its task is scheduled."""
    if not inspect.iscoroutine(work) or work.cr_code is not Shell.run.__code__:
        return None
    frame = work.cr_frame
    return frame.f_locals["self"] if frame is not None else None


_CHILD_ASKS: Annotated[str, hidden] = (
    "If you need input, return NeedInput(question=...): your parent answers with send "
    "(a one-shot task cannot ask: decide and say so in the report). If you are done, "
    f"return {CONTRACTS['child'].finish}."
)
_NO_ONE_TO_ASK: Annotated[str, hidden] = (
    "Nobody can answer questions in an unattended task: decide, state your assumptions in the "
    f"TaskResult report, and return {CONTRACTS['unattended'].finish_name} (or Waiting while "
    "launched work runs)."
)
_ONE_TURN_METHOD: Annotated[str, hidden] = (
    "AtomAgent has one turn method, handle(); the session's turn_method selects its role "
    "(nooa_atom.agent.roles)"
)


@hidden
def _turn_contract(agent: Any, call: Any) -> Any:
    """The ``TurnContract`` of a ``handle`` turn of an ``AtomAgent``; None for other calls."""
    if call.method_name != "handle" or not isinstance(agent, AtomAgent):
        return None
    return contract_for(getattr(agent, "_turn_policy", "interactive"))


@hidden
def finished(result: TaskResult) -> Done:
    """The ``Done`` a delegated turn's caller receives for the ``TaskResult`` it returned.

    The model returns the ``TaskResult`` itself; its caller (a parent, the
    session, a gym harness) reads ``done.result`` as before. The status line is
    the report's first line, else the solution description's, cut to
    ``AtomLimits.status_line_chars`` (``nooa.config.effective``) with the
    omission notice on the same line.
    """
    lines = (result.report or result.solution_description).strip().splitlines()
    status = lines[0].strip() if lines else ""
    head = effective(AtomLimits).status_line_chars
    status = " ".join(_render_output(_cut(status, head=head, tail=0)).splitlines())
    return Done(explanation=status or "Task finished.", result=result)


@hidden
def require_role(agent: Any, result: Any, call: Any) -> None:
    """The postconditions of the agent's role (``agent._turn_policy``), set by the host.

    Each role's ``TurnContract`` (``nooa_atom.agent.roles.CONTRACTS``) says
    which checks apply:

    - interactive: ``Waiting.on`` names only work that will deliver.
    - unattended, orchestrator: no ``NeedInput``; the turn finishes with a
      ``TaskResult`` (its return type, set by ``AtomCodeAct``) and leaves no
      running work; ``Waiting`` only on work that will deliver.
    - child: the same, and a one-shot child may not ask (its session port
      says so).
    """
    contract = contract_for(getattr(agent, "_turn_policy", "interactive"))
    if isinstance(result, NeedInput) and not contract.can_ask:
        raise InvariantError(_NO_ONE_TO_ASK)
    if contract.report == "task_result":
        require_task_result(agent, result, call)  # a one-shot child may not ask
    _check_waiting(agent, result, fix=contract.waiting_fix)
    if contract.settle_work:
        require_settled_work(agent, result, call)


@hidden
def _age(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


@hidden
def _bounded(text: str, limit: int = 60) -> str:
    flat = "".join(c if c.isprintable() else "?" for c in str(text))
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


_LOST_LABELS: Annotated[dict[str, str], hidden] = {
    "await": "coroutine",
    "coroutine": "coroutine",
    "iter": "iterator",
    "resource": "resource",
    "request": "request",
}


@hidden
def _work_label(work: Any, kind: str) -> dict[str, str]:
    """What launched work is (``what``), and a Subagent run's Todo id (``todo``); never arguments."""
    if kind == "resource":
        if isinstance(work, Shell):
            return {"what": "shell resource"}
        return {"what": "subagent" if isinstance(work, Subagent) else "resource"}
    frame = getattr(work, "cr_frame", None)
    owner = frame.f_locals.get("self") if frame is not None else None
    code = getattr(work, "cr_code", None)
    if frame is not None and code is not None and code.co_name == "run":
        if isinstance(owner, Shell):
            return {"what": "shell command"}
        if isinstance(owner, Subagent):
            task = frame.f_locals.get("task")
            return {"what": "subagent", **({"todo": task.id} if isinstance(task, Todo) else {})}
    return {"what": _LOST_LABELS.get(kind, kind)}


@hidden
def _lost_notice(record: dict[str, Any]) -> str:
    """The lost-on-restart text for one saved job record: where it was launched, what it ran."""
    what = _bounded(record.get("what") or _LOST_LABELS.get(str(record.get("kind")), "job"), 40)
    tag = str(record.get("tag") or "")
    tag = tag if tag and len(tag) <= 20 and all(c.isdigit() or c == "." for c in tag) else ""
    parts = [f'{what} launched in cell {tag}: self.events["{tag}"]' if tag else what]
    if record.get("todo"):
        parts.append(f"todo {_bounded(record['todo'], 40)}")
    summary = str(record.get("summary") or "")
    if summary:  # a Shell's "$ command · cwd dir": bound each half, keep the cwd
        command, sep, cwd = summary.partition(" · cwd ")
        parts.append(_bounded(command, 100) + (f" in {_bounded(cwd, 100)}" if sep else ""))
    return (
        f"lost: the session restarted while it ran ({'; '.join(parts)}). Relaunch if still needed."
    )


@hidden
def _progress_parts(job: Job) -> list[str]:
    """A job's effective Throttle and, when nonzero, its buffered/omitted counts (never output)."""
    parts = [f"progress {job.progress!r}"] if job.progress is not None else []
    buffered = job._progress_buffered()
    if buffered:
        parts.append(f"{buffered} B buffered")
    if job.progress_dropped:
        parts.append(f"{job.progress_dropped} progress batches omitted")
    return parts


# The one place the work workflows are shown (the tools block, before the work types).
_WORK_EXAMPLES: Annotated[str, hidden] = """\
# Work: self.jobs is for background work.
sh = Shell()  # make one; bash starts on first use
r = await sh.run("cd src && make")  # wait for it
job = self.jobs.launch(sh.run("make"), name="build", progress=Throttle(seconds=5))  # background
job.set_progress(None)  # quiet again
self.jobs.after(600, lambda: "Check the training loss.")  # done value: the reminder
self.jobs.every(60, self.check_status, name="poll")  # items: each return value
self.jobs.launch(sh.run("pytest -q"), name="tests")
job = self.jobs.launch(Shell(), name="sh")
r = await job.send("make")
done = await Subagent("fix parser").run(todo)  # one-shot -> TaskResult
rev = self.jobs.launch(Subagent("review"), name="review")  # kept child
req = rev.send(todo)
await rev.message("also check the docs")  # note, even mid-turn
"""

_NOTIFICATION: Annotated[Any, hidden] = spec(max_string=50_000, max_length=100, max_depth=10)
# An invalid return_result value is a cell error the model retries on; the
# turn fails only when retries beyond this many are needed in one turn (other
# errors keep max_retries).
_MAX_RESULT_RETRIES: Annotated[int, hidden] = 10
_REMOVED: Annotated[str, hidden] = (
    "{} is not part of this agent: run a child with Subagent "
    '(await Subagent().run(todo), or self.jobs.launch(Subagent(), name="..."))'
)


# The ignores: @hidden on InteractiveAgent types the base as Any to pyright,
# which then rejects the Agent class keywords.
class AtomAgent(  # pyright: ignore[reportGeneralTypeIssues]
    AtomAgentBase,
    truncation=TruncationConfig(  # pyright: ignore[reportCallIssue]
        capture=CaptureConfig(file_backed=True, unrecoverable_hint=_CUT_PRINT_HINT)
    ),
):
    """You are a careful agent working in one local repository.

    Read the repository instructions and the code you touch before editing.
    Make small, focused edits and preserve unrelated changes in the worktree.
    Verify with real commands before you claim anything; say what you did not
    check. Follow the newest steering from your user or parent within
    higher-priority rules.

    ``self.files`` reads and edits files, ``self.todo`` is your plan for multi-step work (activate the
    item you work on, append findings and checks to its ``comments``, complete
    it), and ``self.v`` keeps
    durable facts across restarts (handle locals last this live session). Run a
    command with ``sh = Shell()``: ``r = await sh.run(cmd)`` waits for the
    result; ``self.jobs.launch(sh.run(cmd), name="build")`` runs it in the
    background while you do other things (builds, servers; subagents too, see
    the python_cell_tools block). Search inside the
    repository, never ``/``: a scan of the whole filesystem (``find /``,
    ``grep -r /``, ``du /``) can run until the timeout. Prefer ``rg`` to search
    for text and ``rg --files`` to list files: it's much faster than ``grep`` or
    ``find``. If ``rg`` isn't installed, use another tool.
    Write shell commands as triple-quoted strings (``sh.run('''...''')``) so
    quotes need no escaping, and pass file contents to ``self.files`` the same
    way, not as heredocs. Run Python in the task environment by passing the
    code on stdin: ``sh.run("python3 -", stdin=code)``, not inside
    ``python3 -c "..."``.

    A subagent sees only its brief: a Todo whose description carries the
    requirements, constraints and acceptance checks. Verify what it reports;
    run one editing subagent at a time (they share this checkout).

    ``notification`` maps a channel (``user_messages``, ``jobs``,
    ``system_messages``...) to new items; ``jobs`` holds the ``JobEvent``s of
    work nobody awaited. Never predict a pending job's result. End every
    turn with exactly one ``return_result(...)``:
    ``Done(message="your reply", explanation="short status")``,
    ``NeedInput(question=...)`` only when someone can answer, or
    ``Waiting(explanation=..., on=[names], message=...)`` for live work: jobs or
    registered queue producers. ``message`` and ``question`` are shown as your
    reply. ``explanation`` is a short status line,
    not the reply; use ``self.message()`` for notes while you work. Replies and notes go to the
    user, or to your parent if you are a subagent; unattended, only your result
    is read. The ``role`` block says who reads your result and how to end.
    """

    jobs: Annotated[WorkManager, nosnapshot]
    files: Annotated[Files, nosnapshot]
    todo: TodoList
    # Small records of the running jobs, saved with the snapshot so a resumed
    # session reports the ones that did not survive (``after_restore``).
    _work_records: Annotated[list, hidden]
    # The Shells this session's cells and jobs started: closed with the session.
    _shells: Annotated[work_shell.ShellOwner, hidden, nosnapshot]

    # The role the host gave this agent (``nooa_atom.agent.roles``): the policy its
    # handle() turns enforce and the instructions of the ``role`` block.
    _turn_policy: Annotated[str, hidden, nosnapshot]
    _role_instructions: Annotated[str | None, hidden, nosnapshot]
    _namespace_lifetime: Annotated[str, hidden, nosnapshot]
    _handle_namespace: Annotated[ExecutionNamespace | None, hidden, nosnapshot]
    _done_reflection: Annotated[bool, hidden, nosnapshot]
    _reflection_candidate: Annotated[Any, hidden, nosnapshot]
    _reflection_gate: Annotated[_ReflectionGate, hidden, nosnapshot]
    # The host's loader for this agent's model with other load settings, and
    # the reflection's model it loaded (see set_model_loader).
    _model_loader: Annotated[Any, hidden, nosnapshot]
    _reflection_llm: Annotated[Any, hidden, nosnapshot]
    _namespace_restart_notified: Annotated[bool, hidden, nosnapshot]
    _session_namespace_was_live: Annotated[bool, hidden]
    # What the host preloads into python_cell (``preload``), and its imports once resolved.
    _preload: Annotated[Any, hidden, nosnapshot]
    _preload_names: Annotated[dict[str, Any] | None, hidden, nosnapshot]
    # Preload entries that failed before a metrics session could count them.
    _preload_failures: Annotated[list[str], hidden, nosnapshot]
    # The session runs every turn with this method, whatever its turn_method.
    turn_entry: ClassVar[str] = "handle"

    def __init__(
        self,
        *args: Any,
        policy: TurnPolicy = "interactive",
        instructions: str | None = None,
        experimental_done_reflection: bool = False,
        experimental_reflection_min_turns: int = 50,
        experimental_reflection_min_seconds: float = 3600.0,
        preload: Preload | None = None,
        **kwargs: Any,
    ) -> None:
        """``policy`` and ``instructions`` are the role the host gives the agent.

        ``instructions`` become the static ``role`` block of the prompt prefix;
        ``None``, empty or whitespace-only text adds no block.

        ``preload`` names libraries this agent's ``python_cell`` (the ``handle``
        turn) sees and its "Already in scope" block lists, without a subclass.
        Other generated methods a subclass adds with its own strategy do not
        get them. Entries are import statements
        (``["import numpy as np", "from pxr import Usd"]``) or
        ``{cell name: dotted path}`` (``{"np": "numpy"}``). They are imported
        before the first cell; one that fails is skipped with a warning
        (``nooa_atom.agent.preload``). Blocked modules stay blocked.
        """
        if "experimental_namespace" in kwargs:
            raise TypeError(
                "experimental_namespace was removed; Atom always uses a session namespace"
            )
        reflection_gate = _ReflectionGate(
            min_turns=experimental_reflection_min_turns,
            min_seconds=experimental_reflection_min_seconds,
        )
        self._preload = normalize_preload(preload)
        self._preload_names = None
        self._preload_failures = []
        self._namespace_lifetime = "session"
        self._handle_namespace = None
        self._done_reflection = experimental_done_reflection
        self._reflection_candidate = None
        self._model_loader = None
        self._reflection_llm = None
        self._namespace_restart_notified = False
        self._session_namespace_was_live = False
        # Core's ``self.producers`` (QueueManager.spawn helpers) is not Atom's:
        # its timers are ``self.jobs.after/every``; tails are ``tail -F`` in a Shell.
        super().__init__(*args, producers=False, **kwargs)
        self._reflection_gate = reflection_gate
        contract_for(policy)  # an unknown policy raises ValueError
        self._turn_policy = policy
        if policy == "child":
            # A parent's answer to NeedInput comes as a new turn; only notes
            # (``Subagent.message()``) arrive mid-turn.
            self.user_messages.timeout_hint = (
                "An answer from your parent comes only after this turn ends (as a new turn); "
                "a note it sends with message() can still arrive now. " + _CHILD_ASKS
            )
        text = instructions.strip() if isinstance(instructions, str) else ""
        self._role_instructions = text or None
        # The legacy JobsApi never started anything; drop it and its cancel hint.
        self.queue_manager._cancel_hints.pop("jobs", None)
        self._work_records = []
        self.jobs = _AgentJobs(
            self,
            on_change=self._record_work,
            launch_info=self._launch_info,
            capture_factory=lambda: CaptureScope(self.runtime.truncation_config),
            on_wait_cancelled=note_running_job,
        )
        # ``TruncationConfig.overflow_files`` off: no Shell, job or cell writes a file.
        # The owner reads it at each capture (``effective(TruncationConfig, self)``),
        # so a method-level ``@strategy(truncation=...)`` override applies too.
        self._shells = work_shell.ShellOwner(agent=self)
        self.files = Files(self._workspace_shell)
        # Atom's own to-do list: membership on the list, content on each item.
        self._install_todo_list()
        self._install_context()

    @hidden
    @no_trace
    def _preloaded_names(self) -> dict[str, Any]:
        """``preload`` imported once, on first use.

        A failed entry is counted in the first metrics session (turn) that
        asks, even when the imports ran before any turn.
        """
        if self._preload_names is None:
            self._preload_names = resolve_preload(self._preload, self._preload_failures)
        if self._preload_failures and isinstance(get_harness_metrics(), HarnessMetrics):
            for entry in self._preload_failures:
                atom_metrics().preload_failed(entry)
            self._preload_failures.clear()
        return self._preload_names

    @hidden
    @no_trace
    def execution_namespace_for(self, call: Any) -> ExecutionNamespace:
        """Handle shares this live session's namespace; other agent methods start each call fresh."""
        from nooa.runtime.execution_namespace import default_execution_namespace

        if call.method_name == "handle":
            if self._handle_namespace is not None:
                return self._handle_namespace
        owner = default_execution_namespace(call)
        if call.method_name == "handle":
            self._handle_namespace = owner
            self._session_namespace_was_live = True
        return owner

    @hidden
    @no_trace
    def _install_todo_list(self) -> None:
        """Make ``self.todo`` a ``TodoList``, keeping the items of a restored earlier ``TodoManager``."""
        current = getattr(self, "todo", None)
        if isinstance(current, TodoList):
            return
        # An earlier session's TodoManager keeps its items, ids, notes and active item.
        todo = TodoList(manager=current) if isinstance(current, TodoManager) else TodoList()
        self.skills.register("nemo.todo", todo)

    @hidden
    @no_trace
    def _install_context(self) -> None:
        """Set this agent's own context blocks; ``after_restore`` sets them again.

        Restoring a snapshot brings back the context blocks it saved, an
        earlier Atom's among them: its ``python_cell_tools`` doc of
        ``self.shell``, ``JobsApi`` and ``delegate()``, and its ``queues`` block
        with the child and job hints. These replace them. The ``role`` block is
        the host's instructions for this build (none when they are empty), not
        the saved copy. The ``repository_instructions`` block is set again as
        the dynamic block over this run's startup folder (an earlier Atom saved
        a static copy). The other blocks (a user's own) are left as restored.
        """
        self.context["python_cell_tools"] = Context(
            (
                doc(doc, runtime_pprint, concise=True, inline_depth=0)
                + "\n"
                + doc(Files, TodoList, SkillManager, concise=True)
                + "\n"
                + _WORK_EXAMPLES
                + doc(
                    WorkManager,
                    Job,
                    JobEvent,
                    Shell,
                    Throttle,
                    CommandResult,
                    Subagent,
                    Question,
                    inline_depth=0,
                )
                + "\n"
                + doc(TaskResult, concise=True)
            ),
            prefix=True,
        )
        self.context.pop("experimental_namespace", None)  # replace an earlier snapshot's block
        self.context["python_cell_lifetime"] = Context(
            "\n".join(
                (
                    "- The python_cell_state block lists up to 20 of your live Python names and "
                    'says how many more exist ("omitted: N"); python_cell_state() returns all of '
                    "them with their types. Check both before recreating a name.",
                    "- Names you define in cells (values, functions, classes) survive Done, "
                    "Waiting and NeedInput in this live session: define a helper once and reuse "
                    "it in later turns.",
                    "- Agent methods other than handle start each call with fresh names.",
                    "- A restart loses these names. Store serializable state on self.v for "
                    "persistence across restarts.",
                    "- del removes a name, not a job or resource: close or cancel work explicitly.",
                    "- A job's stdout/stderr/media are in job.output / JobEvent.output, never in "
                    "a later cell.",
                )
            ),
            prefix=True,
        )
        self.context["todo_status"] = Context(expr="self.todo.status()")
        self.context["workspace_state"] = Context(self._workspace_state_context(), prefix=True)
        # Same fallback as AtomAgentBase: the first prompt has no stats yet but
        # still needs the events guidance that replaces the events_api block.
        self.context["context_usage"] = Context(expr="self._context_usage()")
        # Skills are documented in python_cell_tools (SkillManager). The skills
        # block is the manager's state, re-rendered every call like <status>:
        # active skills, connected MCP servers with the call form, and a count
        # of the rest (self.skills.search); never the catalog.
        self.context["skills"] = Context(expr="self.skills.status()")
        if self._role_instructions:
            self.context["role"] = Context(self._role_instructions, prefix=True)
        else:
            self.context.pop("role", None)
        self._status_block()
        # AGENTS.md from the startup folder, re-read when a file changes
        # (``AtomAgentBase._repository_instructions``); empty while there is none.
        self.context["repository_instructions"] = Context(
            expr="self._repository_instructions()", prefix=True
        )

    @hidden
    @no_trace
    def _status_block(self) -> None:
        """The ``status`` block replaces ``queues`` (its legacy child and job lines)."""
        self.context.pop("queues", None)
        self.context["status"] = Context(expr="self._status()")

    @hidden
    @no_trace
    def _workspace_state_context(self) -> str:
        """Where work happens, without exposing stored values."""
        from html import escape

        def shown(path: object) -> str:
            return escape(_bounded(str(path), 160), quote=False)

        return (
            f"Workspace: {shown(self.cwd)} — files/new Shells.\n"
            "Python paths use cell cwd, not Shell cwd."
        )

    @hidden
    @no_trace
    def _record_work(self) -> None:
        self._work_records = self.jobs.records()

    @hidden
    @no_trace
    def _launch_info(self, work: Any, kind: str) -> dict[str, str]:
        """The launching cell's event tag (when in one of this agent's cells) and what the work is."""
        tag = current_cell_tag(self)
        return {**({"tag": tag} if tag else {}), **_work_label(work, kind)}

    @hidden
    @no_trace
    def _status(self) -> str:
        """Unread counts and senders, read hints, running and idle work, cancel hint."""
        now = time.monotonic()
        running: list[str] = []
        idle: list[str] = []
        for job in self.jobs.running():
            name = _bounded(job.name)
            summary = job.summary
            if job._kind == "resource":
                if not _active(job):
                    default = job.progress
                    new = f" · new requests: progress {default!r}" if default else ""
                    idle.append(f"{name} · {summary or 'open'}{new}")
                continue  # its requests are listed instead, with its summary
            owner = job._owner
            parts = [name, _age(now - job._started), summary]
            if owner is not None and owner._status == "running":
                # The resource's own line (a shell: the command, busy, its last
                # confirmed cwd) says more than the request's.
                parts[2] = owner.summary or summary
            parts += _progress_parts(job)
            if owner is not None and owner._status == "running" and owner.progress != job.progress:
                parts.append(f"new {_bounded(owner.name)} requests: progress {owner.progress!r}")
            running.append(" · ".join(part for part in parts if part))
        hints = {
            "user_messages": "await self.user_messages.get()",
            "jobs": "next turn's notification, or await the job",
        }
        for name in self.queue_manager.channels():
            reader = getattr(self, name, None)
            if name not in hints and isinstance(reader, ChannelReader) and name != "delegates":
                hints[name] = f"await self.{name}.get()"
        status = self.queue_manager.status(more_work=running, idle=idle, read_hints=hints)
        if running or idle:
            status += "\nCancel: await self.jobs.get('<name>').cancel()"
        return status  # connected MCP servers are in the skills block

    # ---- legacy surface, hidden ------------------------------------------------

    @hidden
    async def delegate(self, *args: Any, **kwargs: Any) -> Any:
        raise AttributeError(_REMOVED.format("delegate()"))

    @hidden
    async def spawn(self, *args: Any, **kwargs: Any) -> Any:
        raise AttributeError(_REMOVED.format("spawn()"))

    @hidden
    def children(self) -> Any:
        return super().children()

    @hidden
    def child(self, name: str) -> Any:
        return super().child(name)

    @hidden
    @no_trace
    def get_summarization_status(self) -> dict[str, Any]:
        return super().get_summarization_status()

    def message(self, text: str, *, echo: bool = False) -> None:
        """Send a Markdown message to the user (a child's goes to its parent, cut at 1,000 chars).

        Each call renders as its own block, so make it a complete Markdown
        document. With ``echo=True`` it is also printed for you to see.
        """
        super().message(text, echo=echo)

    @hidden
    def after_restore(self) -> None:
        """Set up a restored snapshot: current context blocks, and lost work reported once.

        The snapshot may come from this agent or from an earlier Atom (the
        ``delegate``/``spawn``/``JobsApi`` interface). History, todos,
        ``self.v`` and other saved attributes (such as a skill's private vars)
        are kept as restored. This agent's own context blocks are set again
        (``_install_context``), which replaces an earlier Atom's
        ``python_cell_tools`` and ``queues`` blocks. Work does not survive a
        restart, so each job that was running (this agent's ``self.jobs``
        work, or an earlier Atom's ``self.jobs.run()``/``spawn()`` jobs) gets
        one ``failed`` ``JobEvent`` saying it was lost, naming the cell that
        launched it and its summary when saved (``_lost_notice``); nothing is
        relaunched.
        Child sessions from before the restart are not adopted as jobs and
        are not reported: only the saved running-job records are.
        """
        from nooa_atom.workspace.options import drop_stale_memory_context

        InteractiveAgent.after_restore(self)
        self._reflection_gate.start_session()
        self._handle_namespace = None
        if not self._namespace_restart_notified:
            self._system_messages_in.put(
                "Session restarted: Python cell variables and helpers were lost; "
                "self.v and saved history remain. Recreate needed live objects."
            )
            self._namespace_restart_notified = True
        self._session_namespace_was_live = False
        self._install_todo_list()
        self._install_context()
        drop_stale_memory_context(self)
        self.skills.after_restore()
        lost, self._work_records = list(self._work_records or []), []
        for record in lost:
            name = str(record.get("name", "?"))
            notice = _lost_notice(record if isinstance(record, dict) else {})
            self._jobs_in.put(JobEvent(name, 0, "failed", notice))
        # An earlier Atom's JobsApi records (name -> record of each running job).
        legacy, self._jobs_running = dict(self._jobs_running or {}), {}
        for name in legacy:
            self._jobs_in.put(
                JobEvent(
                    str(name),
                    0,
                    "failed",
                    "lost: a job of the earlier Atom (self.jobs.run/spawn) that stopped when "
                    "the session restarted; run it again as Shell or Subagent work if needed",
                )
            )

    @hidden
    async def aclose(self) -> None:
        """Cancel this session's jobs, close the Shells it started, then release the agent."""
        if self.turns.in_turn:
            raise RuntimeError("an executing turn cannot close its own agent")
        try:
            try:
                # A selected command may itself be running on a resource job's Shell.
                # Transfer it before ordinary resource-first cancellation closes that bash.
                await self._shells.handoff_on_close()
                await self.jobs.aclose()
            finally:
                await self._shells.aclose()
        finally:
            try:
                await super().aclose()
            finally:
                self._handle_namespace = None
                self._reflection_candidate = None

    @hidden
    @no_trace
    async def _reflect_accepted_done(self, outcome: Any) -> None:
        await reflect_accepted_done(self, outcome)

    @hidden
    @no_trace
    def set_model_loader(self, load: Any) -> None:
        """Set how this agent's model is loaded again with other load settings, or ``None``.

        The session calls it whenever its model changes: ``load(**settings)``
        returns the session's model (same alias and reasoning level) loaded
        with ``settings`` (``nooa.llm.load_llm`` load settings). The done
        reflection uses it for its own model with a lower reply ceiling.
        """
        self._model_loader = load
        self._reflection_llm = None

    @hidden
    @no_trace
    def _reflection_model(self) -> Any:
        """The done reflection's model: the agent's model with a 2048-token reply ceiling.

        Loaded once per model with the session's loader. Without a loader (a
        model the host gave), or when that load fails, the agent's own model.
        """
        if self._reflection_llm is None and self._model_loader is not None:
            try:
                self._reflection_llm = self._model_loader(
                    max_output_tokens=_REFLECTION_MAX_OUTPUT_TOKENS
                )
            except Exception:
                _logger.warning(
                    "The reflection's model could not be loaded with a %d-token reply "
                    "ceiling; it uses the agent's model",
                    _REFLECTION_MAX_OUTPUT_TOKENS,
                    exc_info=True,
                )
                self._model_loader = None
        return self._reflection_llm if self._reflection_llm is not None else self.llm

    @hidden
    @strategy(
        PredictStrategy(
            config=PredictConfig(
                max_retries=1,
                max_param_chars=28000,
            )
        ),
        truncation=TruncationConfig(
            max_context_tokens=32768,
            event_format=FormatConfig(max_string=40000, max_length=200, max_depth=8),
        ),
        context_view=CurrentCallPredictView(),
        llm=lambda self: self._reflection_model(),
    )
    async def _reflect_done_plan(self, request: dict[str, Any]) -> DoneReflectionPlan:
        """Internal bounded reflection after an already-delivered accepted Done.

        Reflect on the outcome, useful findings, user decisions and outstanding
        work. This is NOT another task response. Do not send messages or invoke
        handle. Preserve governing instructions, pending work, stable preferences,
        helper dependencies and evidence references (including original event tags).
        completed_evidence contains the actual bounded source events, not just
        tags; it is the complete prefix eligible for compaction. Other completed
        history may have been deliberately omitted for budget/serialization.
        Only completed_event_tags may be summarized. Summaries are archival:
        originals remain retrievable with self.events[tag]. Return an empty
        summary when uncertain; never summarize later arrivals or this reflection.

        The notes fields replace only this maintenance pass's notes block; retain
        useful previous_notes, especially user decisions and pending work. All
        other context blocks are untouched. drop_names must be a subset of
        eligible_drop_names and contain ONLY clearly request-specific obsolete
        variables. Preserve useful helpers and future dependencies; empty is safe.
        Separate-method del is not a cleanup mechanism for the handle namespace.
        """
        ...

    # ---- turns -------------------------------------------------------------------

    @hidden
    @strategy(
        AtomCodeAct(
            config=CodeActConfig(
                prefill=_NotificationPrefill(),
                cell_timeout=1800.0,
                max_result_retries=_MAX_RESULT_RETRIES,
                postconditions=[check_return_type, require_role],
            )
        ),
        context_view=_ATOM_VIEW,
    )
    async def handle(
        self, notification: Annotated[dict[str, list[Any]], _NOTIFICATION]
    ) -> Done | NeedInput | Waiting:
        """Handle what arrived in ``notification``, newest input first, as your role says."""
        ...

    # One turn method: the session's turn_method selects the role, not the method.

    @hidden
    async def handle_batch(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(_ONE_TURN_METHOD)

    @hidden
    async def handle_work(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(_ONE_TURN_METHOD)

    @hidden
    async def handle_orchestrate(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(_ONE_TURN_METHOD)


# "producers" is also core's nemo.producers entry-point skill, which doc() would list.
for _name in ("delegates", "producers", "system_messages", "cwd"):
    spec(AtomAgent, _name, hidden=True)
# The fix hint of a blocked subprocess/os.system/network import or call.
_hints.register_hint(
    _hints.RUN_COMMAND, "use a Shell: `sh = Shell()` then `r = await sh.run(cmd)`", owner=AtomAgent
)
spec(AtomAgent, "jobs", description="Run and track work: see WorkManager")
spec(
    AtomAgent,
    "skill_writing",
    description="Save skills (code or instructions) in .nooa/skills; later sessions get each one",
)
# Host-facing members of the work types stay out of the model's docs.
for _cls, _members in (
    (WorkManager, ("keep", "max_items", "max_requests")),
    (Job, ("id", "dropped", "progress_dropped")),
):
    for _member in _members:
        spec(_cls, _member, hidden=True)
# The adapters' own send()/message() are the protocol the manager calls; the model
# uses the launched job's (Job.send, Job.message), so only those are documented.
for _method in (
    WorkManager.running,
    WorkManager.records,
    WorkManager.aclose,
    JobEvent.status_source,
    Shell.send,
    Subagent.send,
    Subagent.message,
):
    spec(_method, hidden=True)
spec(Shell, "current_dir", hidden=True)  # the status block shows a session's directory
spec(Question, "id", hidden=True)
del _name, _cls, _members, _member, _method  # pyright: ignore[reportPossiblyUnboundVariable]
