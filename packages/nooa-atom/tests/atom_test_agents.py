# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agents and fake-model scripts for the nooa-atom tests.

The module has a unique name and sits on the pytest ``pythonpath`` so that
``"atom_test_agents:EchoAgent"`` loads as an agent spec. Generated cells
run with this module's globals, so the names imported here (``Done``,
``TaskResult``, the ``STARTED``/``BLOCK`` events...) are what a scripted
cell can use.
"""

import asyncio
import contextvars
import json
from typing import Any, ClassVar

from nooa_atom.agent.base import AtomAgentBase
from nooa_atom.session.items import (  # noqa: F401
    ChildFailed,
    ChildFailedError,
    ChildQuestion,
    ChildResult,
    TaskResult,
)
from nooa_atom.session.loader import load_agent_class

from nooa.context_blocks import Metadata
from nooa.context_blocks.roles import Role
from nooa.interactive import Done, InteractiveAgent, NeedInput, Waiting  # noqa: F401
from nooa.llm import Capabilities, LLMRequest, Need, ToolCall
from nooa.llm import LLMResponse as NewLLMResponse
from nooa.llm.testing import FAKE_CAPABILITIES, FakeAdapter, FakeLLM, fake_llm
from nooa.llm_types import LLMResponse, LLMUsage
from nooa.runtime.request_view import request_messages

# Cells can reach these; tests replace them with fresh events per test.
STARTED: asyncio.Event | None = None
BLOCK: asyncio.Event | None = None


class EchoAgent(InteractiveAgent, llm=fake_llm()):
    """An interactive agent whose turns are scripted through a fake model."""


class HostModelAgent(InteractiveAgent):
    """``EchoAgent`` without a model of its own: it runs on the model its host gives it."""


class VisionAgent(InteractiveAgent, require=Need.IMAGES):
    """An agent whose model must take images (``require=``); it has no model of its own."""


class ClassAliasAgent(InteractiveAgent, llm="class-alias-not-configured"):
    """An agent whose class names a model alias that no model configuration has."""


class ClassAliasVisionAgent(
    InteractiveAgent, llm="class-alias-not-configured", require=Need.IMAGES
):
    """``ClassAliasAgent`` whose model must also take images."""


class BatchAgent(InteractiveAgent, llm=fake_llm()):
    """An agent run unattended (``handle_batch``) that reports a TaskResult."""


class FailingAgent(InteractiveAgent, llm=fake_llm()):
    """An agent whose constructor fails, for the registry's two-phase create."""

    def __init__(self, **kwargs: Any) -> None:
        raise RuntimeError("agent construction failed")


class NotAnAgent:
    """Not an InteractiveAgent; loading it as an agent spec must fail."""


_counter = 0


class _CellAdapter(FakeAdapter):
    """A fake adapter that renames a scripted ``execute_python`` call to ``python_cell``.

    It does so only when the request offers ``python_cell`` and not ``execute_python``.
    """

    def _next(self, request: LLMRequest) -> NewLLMResponse:
        offered = {tool.name for tool in request.tools}
        script = self._script
        if script and "python_cell" in offered and "execute_python" not in offered:
            head = script[0]
            parts = getattr(head, "parts", None)
            if isinstance(head, LLMResponse) and any(
                isinstance(part, ToolCall) and part.name == "execute_python" for part in parts
            ):
                script[0] = LLMResponse(
                    raw_response=None,
                    content=head.content,
                    tool_calls=[
                        ToolCall(id=call.id, name="python_cell", arguments=call.arguments)
                        if call.name == "execute_python"
                        else call
                        for call in head.tool_calls
                    ],
                    finish_reason=head.finish_reason,
                    usage=head.usage,
                )
        return super()._next(request)


class _Call:
    """One request as the tests read it: its chat messages, tools and output type."""

    def __init__(self, request: LLMRequest) -> None:
        self.request = request
        self.messages = request_messages(request.turns)
        self.tools = list(request.tools)
        self.output_model = request.output_type


class CellLLM(FakeLLM):
    """A strict fake model whose scripted cells run in the Python tool the agent offers.

    ``cell()`` scripts an ``execute_python`` call. Agents on CodeActV2 (the
    Atom agents) offer ``python_cell`` instead, so a scripted call is renamed
    to it when that is the Python tool in the request. ``calls`` shows each
    request sent as its chat messages, tools and output type.
    """

    def __init__(
        self,
        responses: list[Any] | None = None,
        *,
        strict_exhaustion: bool = True,
        capabilities: Capabilities = FAKE_CAPABILITIES,
    ) -> None:
        super().__init__(
            _CellAdapter(*(responses or []), strict=strict_exhaustion, capabilities=capabilities)
        )

    @property
    def calls(self) -> list[_Call]:
        """Every request sent, in order."""
        return [_Call(request) for request in self.requests]


def cell(code: str, *, usage: LLMUsage | None = None) -> LLMResponse:
    """One model response that runs ``code`` in an ``execute_python`` cell."""
    global _counter
    _counter += 1
    return LLMResponse(
        raw_response=None,
        content="",
        tool_calls=[
            ToolCall(
                id=f"call_{_counter}", name="execute_python", arguments=json.dumps({"code": code})
            )
        ],
        finish_reason="tool_calls",
        usage=usage,
    )


def python_cell(code: str, call_id: str) -> LLMResponse:
    """A model response that runs ``code`` in one ``python_cell`` call with id ``call_id``."""
    return LLMResponse(
        raw_response=None,
        content="",
        tool_calls=[ToolCall(id=call_id, name="python_cell", arguments=json.dumps({"code": code}))],
        finish_reason="tool_calls",
        assistant_message={"role": "assistant", "content": ""},
    )


def reply(text: str, explanation: str = "answered", **kwargs: Any) -> LLMResponse:
    """A cell that sends ``text`` to the user and ends the turn with ``Done``."""
    return cell(
        f"self.message({text!r})\nreturn_result(Done(explanation={explanation!r}))", **kwargs
    )


def done(explanation: str = "done", **kwargs: Any) -> LLMResponse:
    """A cell that ends the turn with ``Done`` and nothing else."""
    return cell(f"return_result(Done(explanation={explanation!r}))", **kwargs)


def work_done(explanation: str = "done", report: str = "", **kwargs: Any) -> LLMResponse:
    """A cell that ends a child's worker turn (``handle_work``): ``Done`` with a ``TaskResult``."""
    return cell(work_result(explanation, report), **kwargs)


def work_result(explanation: str = "done", report: str = "") -> str:
    """The ``return_result(...)`` line of a worker turn: ``Done`` with a ``TaskResult``."""
    return (
        f"return_result(Done(explanation={explanation!r}, result=TaskResult("
        f"solution_description='s', evidence='e', how_to_verify='v', report={report!r})))"
    )


def task_done(report: str = "", **kwargs: Any) -> LLMResponse:
    """A cell that ends a delegated ``AtomAgent`` turn (child, batch, orchestrator) with a ``TaskResult``.

    ``work_done`` is the ``AtomAgentBase`` form (``Done`` carrying the ``TaskResult``).
    """
    return cell(task_result(report), **kwargs)


def task_result(report: str = "") -> str:
    """The ``return_result(...)`` line of a delegated ``AtomAgent`` turn: the ``TaskResult`` itself."""
    return (
        "return_result(TaskResult(solution_description='s', evidence='e', "
        f"how_to_verify='v', report={report!r}))"
    )


def ask(question: str, **kwargs: Any) -> LLMResponse:
    """A cell that ends the turn with a ``NeedInput`` question."""
    return cell(f"return_result(NeedInput(question={question!r}))", **kwargs)


def wait_on(*names: str) -> LLMResponse:
    """A cell that ends the turn with ``Waiting`` on the given names."""
    return cell(f"return_result(Waiting(explanation='waiting', on={list(names)!r}))")


def fresh_events() -> tuple[asyncio.Event, asyncio.Event]:
    """New ``STARTED``/``BLOCK`` events for cells that pause mid-turn."""
    global STARTED, BLOCK
    STARTED, BLOCK = asyncio.Event(), asyncio.Event()
    return STARTED, BLOCK


# Read through the module: fresh_events() rebinds the globals mid-test, and a
# cell's namespace is seeded once (it does not re-read module globals).
BLOCKING_CELL = """\
import atom_test_agents as _t
print("cell started")
_t.STARTED.set()
await _t.BLOCK.wait()
print("cell released")
"""


# A context variable a test sets outside the session; cells read it.
MARKER: contextvars.ContextVar[str] = contextvars.ContextVar("MARKER", default="unset")


class BlockingLLM(CellLLM):
    """A fake model whose call number ``block_on`` never returns until cancelled."""

    def __init__(self, responses: list[Any] | None = None, *, block_on: int = 1) -> None:
        super().__init__(responses)
        self.block_on = block_on
        self.entered = asyncio.Event()
        self._seen = 0

    async def acall(self, request: LLMRequest) -> NewLLMResponse:
        self._seen += 1
        if self._seen == self.block_on:
            self.entered.set()
            await asyncio.Event().wait()
        return await super().acall(request)


class ScriptedModels:
    """An agent factory that gives each session its own strict fake model.

    Scripts are keyed by session name (``None`` for an unnamed root); a
    session whose name has no script gets an empty strict model.
    """

    def __init__(
        self,
        scripts: dict[str | None, list[LLMResponse]] | None = None,
        *,
        render_config: Any = None,
    ) -> None:
        self.scripts = dict(scripts or {})
        self.llms: dict[str | None, FakeLLM] = {}
        self.built: list[Any] = []
        # Passed to every agent this factory builds, e.g. a ``dynamic`` live-context
        # policy for a test that reads the live blocks of every request.
        self.render_config = render_config

    def __call__(self, options: Any, storage: Any) -> InteractiveAgent:
        llm = CellLLM(list(self.scripts.get(options.name, [])))
        self.llms[options.name] = llm
        self.built.append(options)
        return plain_agent_factory(
            options.model_copy(update={"llm": llm}), storage, render_config=self.render_config
        )


def plain_agent_factory(
    options: Any, storage: Any, *, render_config: Any = None
) -> InteractiveAgent:
    """``options.agent_spec`` built with only the session's storage and ``options.llm``."""
    agent_class = load_agent_class(options.agent_spec, base=options.workspace)
    kwargs: dict[str, Any] = {"storage": storage}
    if options.llm is not None:
        kwargs["llm"] = options.llm
    if render_config is not None:
        kwargs["render_config"] = render_config
    return agent_class(**kwargs)


class SessionUserMessage(Metadata):
    """The user-message record older hosts wrote; the store still reads it."""

    _role: ClassVar[Role] = Role.METADATA

    content: str = ""


class _Command:
    def __init__(self, name: str, description: str, argument_hint: str | None) -> None:
        self.name = name
        self.description = description
        self.argument_hint = argument_hint


class _CommandOutput:
    def __init__(self, text: str, value: Any, output_to_agent: bool) -> None:
        self.text = text
        self.value = value
        self.output_to_agent = output_to_agent


class FakeSlashCommands:
    """A slash command registry shaped like the Atom agent's (duck-typed)."""

    def __init__(self) -> None:
        self.invoked: list[tuple[str, str]] = []
        self.added: list[_Command] = []
        self.on_change: Any = None

    def commands(self) -> tuple[_Command, ...]:
        return (
            _Command("model", "Show or switch the model", "[alias]"),
            _Command("clear", "Clear", None),
            *self.added,
        )

    def set_on_change(self, callback: Any) -> None:
        self.on_change = callback

    def add(self, name: str, description: str = "") -> None:
        """Add a command and report the change, as a skill reload does."""
        self.added.append(_Command(name, description, None))
        if self.on_change is not None:
            self.on_change(self.commands())

    async def invoke(self, name: str, raw_args: str) -> _CommandOutput:
        if name not in ("model", "clear"):
            raise KeyError(name)
        self.invoked.append((name, raw_args))
        return _CommandOutput(f"model is {raw_args or 'default'}", {"alias": raw_args}, False)


class CommandAgent(InteractiveAgent, llm=fake_llm()):
    """An agent with a slash command registry."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.slash_commands = FakeSlashCommands()


class TrackedLLM(CellLLM):
    """A strict fake model that remembers its alias and load settings, and whether it was closed."""

    def __init__(
        self, alias: str, responses: list[LLMResponse], settings: dict[str, Any] | None = None
    ) -> None:
        super().__init__(responses)
        self.alias = alias
        self.settings = dict(settings or {})
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


LEVELS = ("low", "high")


class LeveledModelFactory:
    """An ``llm_factory`` whose models declare the reasoning levels ``low`` and ``high``.

    ``loads`` records each load as ``(alias, settings)``.
    """

    def __init__(self) -> None:
        self.made: list[Any] = []
        self.loads: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, alias: str | None, workspace: Any, **settings: Any) -> Any:
        from nooa.llm.testing import FAKE_CAPABILITIES, fake_llm

        level = settings.get("reasoning_level")
        if level is not None and level not in LEVELS:
            raise ValueError(f"unknown reasoning level {level!r}")
        llm = fake_llm(
            capabilities=FAKE_CAPABILITIES.model_copy(update={"reasoning_levels": LEVELS}),
            model=alias or "default-model",
            strict=False,
        )
        self.loads.append((alias or "default-model", dict(settings)))
        self.made.append(llm)
        return llm


class ModelFactory:
    """An ``llm_factory``: builds a TrackedLLM per call, scripted by alias."""

    def __init__(self, scripts: dict[str, list[list[LLMResponse]]] | None = None) -> None:
        self.scripts = {alias: list(queue) for alias, queue in (scripts or {}).items()}
        self.made: list[TrackedLLM] = []
        self.calls: list[tuple[str | None, Any]] = []

    def resolve(self, alias: str | None, workspace: Any) -> str:
        """The alias a load uses: ``default-model`` without one."""
        return alias or "default-model"

    def __call__(self, alias: str | None, workspace: Any, **settings: Any) -> TrackedLLM:
        self.calls.append((alias, workspace))
        if alias == "bad-alias":
            raise ValueError("unknown model alias 'bad-alias'")
        resolved = alias or "default-model"  # None means the factory's default
        queue = self.scripts.get(resolved, [])
        llm = TrackedLLM(resolved, queue.pop(0) if queue else [], settings)
        self.made.append(llm)
        return llm


class SelfCancelAgent(InteractiveAgent, llm=fake_llm()):
    """Its first turn is cancelled from inside (not by Session.cancel()); later turns finish."""

    async def handle(self, notification: dict[str, list[Any]]) -> Done:
        if "cancelled_once" not in self.vars:
            self.vars["cancelled_once"] = True
            inner = asyncio.ensure_future(asyncio.sleep(10))
            await asyncio.sleep(0)
            inner.cancel()
            await inner
        return Done(explanation="finished")


class HiddenPortAgent(InteractiveAgent, llm=fake_llm()):
    """An agent that exposes delegation its own way, so the port is hidden from the model."""

    session_port_visible: ClassVar[bool] = False


async def until(predicate: Any, timeout: float = 5) -> None:
    """Wait until ``predicate()`` is true; fail with TimeoutError after ``timeout`` seconds."""

    async def poll() -> None:
        while not predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


ATOM_SPEC = "atom_test_agents:BaseAtom"
"""The private Atom base with its own turn methods, for tests of the shared machinery.

``AtomAgentBase`` keeps the session plumbing the public ``AtomAgent`` builds
on: ``delegate``/``spawn`` children through the session port, ``JobsApi``,
the slash commands and skills. Tests of that machinery run it through this
test-only subclass; the public agent (``nooa_atom.agent:AtomAgent``) is
tested in ``test_unified_agent.py`` and ``test_atom_resume.py``.
"""
PUBLIC_ATOM_SPEC = "nooa_atom.agent:AtomAgent"


class BaseAtom(AtomAgentBase):
    pass


# Test-only: the private base as a session agent, with the base's own prompt.
BaseAtom.__doc__ = AtomAgentBase.__doc__


class AtomModels(ScriptedModels):
    """An agent factory for Atom agent sessions, one strict fake model each.

    Like ``ScriptedModels``, scripts are keyed by session name. The agent is
    built by ``create_session_agent`` for the session's workspace (its
    libraries directory is inside that workspace, so tests never touch the
    process's project directory), with the fake model as ``options.llm``.
    """

    def __call__(self, options: Any, storage: Any) -> InteractiveAgent:
        from nooa_atom.agent.factory import create_session_agent

        llm = options.llm or CellLLM(list(self.scripts.get(options.name, [])))
        self.llms[options.name] = llm
        self.built.append(options)
        return create_session_agent(options.model_copy(update={"llm": llm}), storage)


class PlanAgent(InteractiveAgent, llm=fake_llm()):
    """An agent that offers a plan (``plan``), one entry as a dict."""

    def plan(self) -> list[Any]:
        from nooa_atom.session.items import PlanEntry

        return [PlanEntry(content="write the test", status="in_progress"), {"content": "run it"}]


class BrokenPlanAgent(InteractiveAgent, llm=fake_llm()):
    """An agent whose ``plan`` raises."""

    def plan(self) -> list[Any]:
        raise RuntimeError("plan unavailable")


class ToolPrepAgent(InteractiveAgent, llm=fake_llm()):
    """An agent with an async ``prepare_tools`` hook that reports one warning."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.prepared = 0

    async def prepare_tools(self) -> list[str]:
        self.prepared += 1
        return ["server 'x' was not connected"]


# What a task brings, by the keyword these tests give it and the TaskSetup field that holds it.
_SETUP_FIELDS = {
    "sessions_dir": "sessions_dir",
    "skills_dir": "skills_dir",
    "mcp_servers": "mcp_servers",
    "benchmark_policy_path": "policy_receipt_path",
    "tools": "tools",
    "task_metadata": "metadata",
}


def atom_harness(llm: Any, *, harness: Any = None, workdir: Any = None, **kwargs: Any) -> Any:
    """An ``AtomHarness`` built the way a host builds it: ``Harness(llm, setup, **settings)``.

    The keywords that name what a task brings (its workspace, session folder, skills folder,
    MCP grants, tools and the policy receipt path) go into the ``TaskSetup``; the rest are the
    run's settings. ``harness`` is a subclass to build in place of ``AtomHarness``. The built
    harness keeps the set-up as ``harness._setup``.
    """
    from pathlib import Path

    from nooa_atom.gym import AtomHarness
    from nooa_bench.harness import TaskSetup

    fields = {
        field: kwargs.pop(keyword)
        for keyword, field in _SETUP_FIELDS.items()
        if kwargs.get(keyword) is not None
    }
    for keyword in _SETUP_FIELDS:
        kwargs.pop(keyword, None)  # given as None: the set-up's default
    setup = TaskSetup(workdir=str(workdir if workdir is not None else Path.cwd()), **fields)
    return (harness or AtomHarness)(llm, setup, **kwargs)
