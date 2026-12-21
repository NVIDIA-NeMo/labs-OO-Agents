# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Interactive agent base: queue-driven turn loop, persistent vars, summarization.

``InteractiveAgent`` is the base class for agents driven by an outer
dispatcher — a terminal UI, a harness, or any host that feeds input
queues and re-enters ``handle()`` once per notification. It provides:

* ``self.user_messages`` via ``QueueManager``; hosts declare whatever further
  queues they need (``self.queue_manager.queue("name")``),
* ``self.v`` — snapshot-backed persistent variables that survive turns
  and sessions,
* ``message()`` — send a Markdown message to the user,
* the turn protocol: ``handle()`` returns ``Done``, ``NeedInput`` or
  ``Waiting``; ``handle_batch()`` runs unattended turns and returns ``Done`` or ``Waiting``;
  ``handle_work()`` is a child session's worker turn, whose ``Done`` carries a ``TaskResult``,
* token-budget history summarization (``install_summarizer`` /
  ``apply_model_limits``).

``nooa_cli.coding.CodingAgent`` adds the shared coding tools used by
interactive hosts such as ACP.
"""

from typing import Annotated, Any, ClassVar, Literal, Protocol, runtime_checkable

from pydantic import (
    BaseModel,
    Field,
    ValidationError,
    field_serializer,
    field_validator,
    model_validator,
)

from nooa import hidden, strategy
from nooa.agentdoc import (
    doc,  # noqa: F401  # visible in the REPL, as on base
)
from nooa.context_blocks import Metadata
from nooa.context_blocks.roles import Role
from nooa.runtime.turn_loop import ResultKind
from nooa.storage.markers import nosnapshot
from nooa.storage.snapshot_vars import SnapshotVars

with hidden:
    from nooa import Agent, no_trace
    from nooa.agents import TokenBudgetSummarizer
    from nooa.config import CodeActConfig, PredictConfig  # noqa: F401
    from nooa.events import _json_safe
    from nooa.runtime.channels import Channel, ChannelReader, QueueManager
    from nooa.runtime.producers_skill import ProducersSkill
    from nooa.runtime.turn_loop import TurnLoop
    from nooa.semantic import check_return_type
    from nooa.strategies import CodeActStrategy
    from nooa.strategy_validation import InvariantError

# Standard library — all visible in REPL
import asyncio  # noqa: F401
import datetime  # noqa: F401
import json  # noqa: F401
import re  # noqa: F401

from nooa.runtime import producers  # noqa: F401
from nooa.runtime.producers import after, cron, monitor, run_job, tail  # noqa: F401

# Optional third-party libraries — visible in REPL (use np, pd, px, go directly)
try:
    import numpy as np  # noqa: F401  # type: ignore[import-untyped]
except ImportError:
    pass

try:
    import pandas as pd  # noqa: F401  # type: ignore[import-untyped]
except ImportError:
    pass

try:
    import plotly.express as px  # noqa: F401  # type: ignore[import-untyped]
    import plotly.graph_objects as go  # noqa: F401  # type: ignore[import-untyped]
    from plotly.subplots import make_subplots  # noqa: F401  # type: ignore[import-untyped]
except ImportError:
    pass

try:
    import scipy  # noqa: F401  # type: ignore[import-untyped]
except ImportError:
    pass

try:
    import sklearn  # noqa: F401  # type: ignore[import-untyped]
except ImportError:
    pass

with hidden:
    from nooa.agent import INHERIT
    from nooa.llm import LLM


def _non_blank(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("must not be blank")
    return value


def _blank_to_none(value: str | None) -> str | None:
    return None if value is None else (value.strip() or None)


def _without_own_kind(cls: Any, data: Any) -> Any:
    """Accept the JSON form's ``"kind"`` tag when it names this result type.

    The result types forbid unknown fields, so ``{"kind": "done", ...}`` would
    otherwise fail; a mismatched kind still fails as an unknown field.
    """
    if isinstance(data, dict) and data.get("kind") == cls._turn_kind:
        return {key: value for key, value in data.items() if key != "kind"}
    return data


class Done(BaseModel):
    """Turn result: the work for this turn is finished.

    ``message`` is the preferred way to answer the user on a turn that
    handled a user message: put the reply here and the host shows it.
    ``self.message()`` remains for text you want to show before the turn
    ends. ``explanation`` stays a short status line. ``evidence`` is
    optional: short factual lines a reviewer can check, used when you
    verified something. ``result`` is set only when a delegated task
    completes; it is then a ``TaskResult`` (a worker turn, ``handle_work``,
    requires one; other turns may leave it unset).
    """

    model_config = {"extra": "forbid"}
    _turn_kind: ClassVar[ResultKind] = "done"
    _accept_own_kind = model_validator(mode="before")(classmethod(_without_own_kind))
    explanation: str = Field(description="Status line saying what was finished; not the reply")
    message: str | None = Field(default=None, description="The reply to show the user")
    evidence: list[str] = Field(
        default_factory=list,
        description='Short checkable facts, e.g. "pytest tests/x.py: 24 passed"',
    )
    result: Any | None = Field(
        default=None, description="TaskResult when a delegated task completes"
    )

    _check_explanation = field_validator("explanation")(_non_blank)
    _check_message = field_validator("message")(_blank_to_none)

    @field_serializer("result", when_used="json")
    def _serialize_result(self, value: Any) -> Any:
        """Keep JSON dumps (the event store) from raising on an arbitrary object."""
        return _json_safe(value)


class NeedInput(BaseModel):
    """Turn result: a conversational question, answered by the person's next message.

    The host shows ``question``, so do not also send it with
    ``self.message()``. The answer arrives as a plain ``str``; put any
    suggested answers in the question text. ``reason`` optionally says in
    one sentence why progress is not possible or not desirable without it.
    ``explanation`` is an optional short status line, as on ``Done`` and
    ``Waiting``; it is not shown as the question.
    """

    model_config = {"extra": "forbid"}
    _turn_kind: ClassVar[ResultKind] = "need_input"
    _accept_own_kind = model_validator(mode="before")(classmethod(_without_own_kind))

    question: str = Field(description="The question to show the person")
    reason: str | None = Field(
        default=None, description="Why progress is not possible or not desirable without it"
    )
    explanation: str | None = Field(default=None, description="Short status line; not the question")

    _check_question = field_validator("question")(_non_blank)
    _check_explanation = field_validator("explanation")(_blank_to_none)


class Waiting(BaseModel):
    """Turn result: waiting on a background job or queue, not on a person.

    ``on`` lists what is being waited on by name: queue channels or names
    the host defines. ``explanation`` says why, for the host. ``message`` is an optional line
    the host shows the user. The host keeps the request open and runs the
    next turn when one of them delivers.
    """

    model_config = {"extra": "forbid"}
    _turn_kind: ClassVar[ResultKind] = "waiting"
    _accept_own_kind = model_validator(mode="before")(classmethod(_without_own_kind))
    explanation: str = Field(description="Why the turn is waiting")
    message: str | None = Field(default=None, description="Line to show the user while waiting")
    on: list[str] = Field(
        min_length=1,
        description="Names of what is being waited on: queue channels or names the host defines",
    )

    _check_explanation = field_validator("explanation")(_non_blank)
    _check_message = field_validator("message")(_blank_to_none)

    @field_validator("on")
    @classmethod
    def _names_not_blank(cls, value: list[str]) -> list[str]:
        return [_non_blank(name) for name in value]


class TaskResult(BaseModel):
    """Structured result of a delegated task.

    A worker turn (``handle_work``) ends with a ``Done`` whose ``result`` is
    one. The field descriptions are what the model reads when it builds one.
    """

    solution_description: str = Field(
        description="What you did and why it solves the problem. Describe root cause and fix."
    )
    evidence: str = Field(
        description=(
            "Concrete evidence that the task is done: what tests passed, "
            "what output was produced, what behavior changed. Not a guess -- "
            "cite the actual results you observed."
        )
    )
    how_to_verify: str = Field(
        title="How to Verify",
        description=(
            "How a verifier can confirm correctness: concrete checks or steps and their "
            "expected results. Include commands when appropriate; a shell command is not required."
        ),
    )
    report: str = Field(
        default="",
        description="Concise human-readable report that a parent or runner shows inline.",
    )
    value: str = Field(
        default="",
        description=(
            "The exact output the task asks for, if any, with nothing added: no label, "
            "explanation or formatting. It is delivered verbatim, whitespace included. "
            "Leave empty when the task only asks for actions."
        ),
    )
    leave_running: list[str] = Field(
        default_factory=list,
        exclude_if=lambda names: not names,
        description=(
            "Names of your running jobs (self.jobs.launch) that must keep running after you "
            "finish, such as a server the task asks you to leave up. Every other job must have "
            "ended. Leave empty when nothing has to keep running."
        ),
    )

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)  # type: ignore[misc]  # pydantic's private attrs
        except AttributeError:
            if name.startswith("_"):
                raise
            fields = ", ".join(type(self).model_fields)
            raise AttributeError(
                f"TaskResult has no attribute {name!r}; its fields are {fields}. "
                "A finished task has no status: read solution_description and evidence."
            ) from None


ONE_SHOT_QUESTION: Annotated[str, hidden] = (
    "Your parent can't answer a one-shot worker: decide, state your assumptions in "
    "the TaskResult report, and return Done."
)


@runtime_checkable
class AskPolicy(Protocol):
    """Whether a turn may end with ``NeedInput``: someone is there to answer it.

    A host installs one as ``InteractiveAgent.ask_policy`` (e.g. ``may_ask``
    False for a one-shot worker); ``require_task_result`` reads it.
    """

    @property
    def may_ask(self) -> bool: ...


@hidden
def require_task_result(agent: Any, result: Any, call: Any) -> None:
    """Reject a worker ``Done`` whose ``result`` is not a ``TaskResult``, and a one-shot question.

    The postcondition of every worker turn (``handle_work``). A worker's
    parent reads its ``result``; ``self.message()`` text reaches it only as
    progress notes. A dict that validates as a ``TaskResult`` is accepted
    (the parent receives it as one). A worker that may not ask (a one-shot
    worker) says so through its host-installed ``InteractiveAgent.ask_policy``.
    """
    if isinstance(result, NeedInput):
        policy = agent.ask_policy if isinstance(agent, InteractiveAgent) else None
        if policy is not None and not policy.may_ask:
            raise InvariantError(ONE_SHOT_QUESTION)
        return
    if not isinstance(result, Done) or isinstance(result.result, TaskResult):
        return
    if isinstance(result.result, dict):
        try:
            TaskResult.model_validate(result.result)
            return
        except ValidationError:
            pass
    raise InvariantError(
        "A worker turn must end with Done(explanation=..., result=TaskResult(...)): "
        "set solution_description, evidence and how_to_verify, and put the full report "
        "in report. Your parent reads only the result; self.message() is no substitute."
    )


class AgentMessage(Metadata):
    """A Markdown message sent by the agent to the user via ``self.message()``.

    Interactive hosts share this event so durable sessions can be replayed
    without knowing which frontend produced the response.
    """

    _role: ClassVar[Role] = Role.METADATA

    content: str = ""
    is_result_text: bool = False
    """The text of the turn's ``Done``/``Waiting`` message, not a progress message.

    A session hands it to a parent with the turn's result, so a relay of
    progress messages skips it.
    """


class SummarizationConfig(BaseModel):
    """Configuration for history summarization.

    ``max_tokens=None`` uses ``threshold_fraction`` of the usable input window
    (model window minus the effective reply reserve), resolved for each completed
    request. Set an explicit integer to pin a threshold across model switches.

    ``summary_instructions`` passes through to ``TokenBudgetConfig``: text added
    after the built-in summary instruction. It is unset by default.
    """

    policy: Literal["token_budget", "none"] = "token_budget"
    max_tokens: int | None = None
    threshold_fraction: float = Field(default=0.75, gt=0, lt=1)
    preserve_recent: int = 10
    target_chars: int = 4000
    on_failure: Literal["warn", "raise"] = "warn"
    """See ``TokenBudgetConfig.on_failure``."""
    summary_instructions: str | None = None


# Summarizer trigger as a fraction of the LLM's context window. This is the
# ONLY budget managed here — event-pile truncation is enforced at the
# runtime level (see ActorRuntime._build_messages) and adapts to whichever
# LLM is actually resolved for each call (including per-call overrides).
_SUMMARIZER_BUDGET_PCT = 0.75


def _summarizer_budget(
    llm: "LLM",
    fallback_reserve: int = 0,
    *,
    threshold_fraction: float = _SUMMARIZER_BUDGET_PCT,
) -> int:
    """Resolve the summarizer trigger from the LLM's usable input window.

    Falls back to 100K when the LLM doesn't expose ``context_window`` so
    we still have a functional threshold.
    """
    from nooa.agents.summarization import context_budget

    return context_budget(llm, threshold_fraction, fallback_reserve=fallback_reserve)


def apply_model_limits(agent: Agent) -> None:
    """Sync automatic summarizers against the selected model's usable window.

    Call after a model switch so the summarizer threshold moves with the
    new context window. Runtime-level event truncation picks up the new
    window automatically on the next ``_build_messages`` call.
    """
    for summarizer in getattr(agent, "_summarizers", []):
        if not getattr(summarizer, "_automatic_context_budget", False):
            continue
        summarizer_max = _summarizer_budget(
            agent.llm,
            agent._truncation.response_reserve_tokens,
            threshold_fraction=summarizer._automatic_context_budget_percent,
        )
        current = summarizer.config
        summarizer.config = current.model_copy(update={"max_tokens": summarizer_max})


def install_summarizer(config: SummarizationConfig, agent: Agent) -> None:
    """Install a summarizer on the agent based on configuration.

    Args:
        config: Summarization configuration. ``config.max_tokens=None`` follows
            ``threshold_fraction`` (75% by default) of each request's usable input window.
        agent: Agent to install summarizer on (inherits LLM, attaches to history)
    """
    if config.policy == "none":
        return

    from nooa.config.summarizer_config import TokenBudgetConfig

    summarizer_max = (
        config.max_tokens
        if config.max_tokens is not None
        else _summarizer_budget(
            # An interactive agent may get its LLM later (set_llm, then
            # apply_model_limits); until then the budget uses the fallback.
            agent._llm,
            agent._truncation.response_reserve_tokens,
            threshold_fraction=config.threshold_fraction,
        )
    )

    summarizer = TokenBudgetSummarizer.install(
        agent,
        config=TokenBudgetConfig(
            max_tokens=summarizer_max,
            preserve_recent=config.preserve_recent,
            target_chars=config.target_chars,
            on_failure=config.on_failure,
            summary_instructions=config.summary_instructions,
        ),
    )
    summarizer._automatic_context_budget = config.max_tokens is None
    summarizer._automatic_context_budget_percent = config.threshold_fraction


# The ``queues`` context block. Its expression is shown to the model, so it
# goes through a hidden method rather than naming ``self.queue_manager``.
_QUEUES_EXPR: Annotated[str, hidden] = "self._queue_status()"


@hidden
class InteractiveAgent(Agent):
    """Base class for agents driven by an outer dispatcher (an interactive host, a harness...).

    Subclass this and implement ``handle()`` to build a custom interactive
    agent. ``message()`` is provided for free.

    **Input queues.** Every ``InteractiveAgent`` has a ``self.user_messages``
    queue that the host feeds when the human types. Subclasses may declare
    additional queues as instance attributes for other producers.

    Each queue is two objects: a ``Channel`` (full producer + dispatcher
    API, hidden from the LLM under ``_<name>_in``) and a ``ChannelReader``
    facade exposed under the public name. The LLM can
    ``await self.user_messages.get()`` to dequeue mid-turn; everything else
    (put, snapshot, etc.) is dispatcher-only.

    ``handle()`` runs *per turn* — the outer dispatcher calls it with
    the next notification (a ``dict[str, list]``). Use ``self.v`` for
    state that should survive across turns.

    **Model.** There is no default model: pass ``llm=`` (an ``LLM`` from
    ``nooa.llm.load_llm``, or a model alias), set one on the class, or let
    the host call ``set_llm()``. Unlike a plain ``Agent``, an
    ``InteractiveAgent`` may be built without one (a host restoring a
    session whose saved model no longer loads asks for another first);
    reading ``self.llm`` or running a generated method then raises an
    error saying no LLM is set. A model set on the class that does not
    load is still a ``ConfigError``, as for any agent.
    """

    _llm_optional = True

    # QueueManager owns the channel registry. Hidden from the LLM by
    # default — the LLM should access individual channels (e.g.
    # ``self.user_messages``) directly, not through a string-keyed
    # registry lookup.
    queue_manager: Annotated[QueueManager, hidden, nosnapshot]
    # Drives handle() from the channels once a host calls turns.start().
    # Hidden: the model must not cancel or await its own turns.
    turns: Annotated[TurnLoop, hidden, nosnapshot]
    # Producer-side Channel (full put / remove / snapshot / etc.)
    # — hidden, since the LLM has no business calling those.
    _user_messages_in: Annotated[Channel, hidden, nosnapshot]
    # Read-only facade (just .get() / .status() / .name) is what the
    # LLM sees as ``self.user_messages``.
    user_messages: Annotated[ChannelReader, nosnapshot]
    # Persistent variables for the LLM — survives across turns AND
    # across sessions (snapshot-backed). Accessed via the ``self.v``
    # proxy for dot-attribute reads/writes (``self.v.spec = "..."``).
    vars: SnapshotVars
    # Installed by the host: whether a turn may end with NeedInput (see
    # AskPolicy). None: no host policy, a turn may ask.
    ask_policy: Annotated[AskPolicy | None, hidden, nosnapshot]

    def __init__(self, llm=None, *, producers: bool = True, **kwargs):  # noqa: F811 (not the module)
        """``producers=False``: no ``self.producers`` (a subclass with its own timers)."""
        super().__init__(llm=llm if llm is not None else INHERIT, **kwargs)
        self.ask_policy = None
        self.vars = SnapshotVars()
        self.queue_manager = QueueManager(event_manager=self.event_manager)
        self._user_messages_in = self.queue_manager.queue("user_messages")
        self.user_messages = self._user_messages_in.reader
        self.event_manager.on_close(self.queue_manager.shutdown)
        self.turns = TurnLoop(self)
        if producers:
            self.producers = ProducersSkill()
        # Surface pending-queue counts (and a short preview of each item)
        # to the LLM every turn — the agent reads queue depth straight
        # from the ``queues`` context block. Composed via
        # ``QueueManager.status()`` so adding new channels Just Works.
        from nooa import Context

        self.context["queues"] = Context(expr=_QUEUES_EXPR)

    @hidden
    @no_trace
    async def aclose(self) -> None:
        """Stop owned turns/jobs before the caller releases shared resources.

        Self-close from an executing turn is rejected; its external owner must
        close after settlement. This avoids joining one's own task indirectly.
        """
        if self.turns.in_turn:
            raise RuntimeError("an executing turn cannot close its own agent")
        # Register for this close epoch; the manager shields and joins cleanup.
        # Last registered runs first, before other components release resources.
        self.event_manager.on_close(self._close_runtime)
        await super().aclose()

    @hidden
    @no_trace
    async def _close_runtime(self) -> None:
        try:
            await self.turns.stop()
        finally:
            await self.queue_manager.shutdown()

    @hidden
    def after_restore(self) -> None:
        """Called once at the end of ``AgentSnapshot.restore()`` (every snapshot restore).

        Subclasses extend it to repair state that did not survive the restart.
        Hosts do not call it themselves.
        """
        # A snapshot from before the queues block stopped naming the hidden
        # queue_manager restores the old expression; put the current one back.
        from nooa import Context

        self.context["queues"] = Context(expr=_QUEUES_EXPR)

    @hidden
    @no_trace
    def _queue_status(self) -> str:
        """The ``queues`` context block: unread counts per channel, how to read them, running jobs."""
        return self.queue_manager.status(
            read_hints={"user_messages": "await self.user_messages.get()"}
        )

    @hidden
    @no_trace
    def _channel_guide(self, notification: Any) -> str | None:
        """Guide lines for the skill-owned channels in ``notification``, or None.

        A turn's first cell can print this after the notification: by then the
        items have left their channels, so the ``queues`` block no longer
        describes them. Atom's ``NotificationPrefill`` does; see
        ``QueueManager.guide``.
        """
        if not isinstance(notification, dict):
            return None
        return self.queue_manager.guide(k for k in notification if isinstance(k, str))

    @property
    def v(self) -> SnapshotVars:
        """Durable facts: write ``self.v.key = value``, read ``self.v.key``, delete ``del self.v.key`` (or ``self.v["key"]``). Store serializable values.

        Use for state that should survive across turns and sessions
        but isn't tied to a specific todo. ``self.v`` is ``self.vars``
        (a :class:`SnapshotVars`), snapshot-backed.

        Usage::

            self.v.spec = "implement queue mode"
            self.v.cursor = 0
            print(self.v.spec)
            del self.v.cursor

        Compare:
        - REPL locals → cleared between turns.
        - ``self.v.k = v`` → snapshot-backed, survives turns + sessions.
        - ``self.todo.get(id).v.k = v`` → same as ``self.v`` but scoped to
          one todo.
        """
        return self.vars

    def message(self, text: str, *, echo: bool = False) -> None:
        """Send a Markdown message to the user.

        Each call renders as an independent block — so every call must be a
        complete, self-contained Markdown document.  In particular, never split
        a table across calls: the header row and all data rows must be in the
        same ``message()`` call, otherwise the table will not render correctly.

        Args:
            text: Markdown content to send.
            echo: If True, also ``print()`` the text so the LLM can see it
                in the execution output. By default the LLM does NOT see the
                content of ``message()`` calls — only the user does. Use
                ``echo=True`` when you need to reference the sent content in
                subsequent cells.
        """
        self._send_message(text)
        if echo:
            print(text)

    @hidden
    def _send_message(self, text: str, *, is_result_text: bool = False) -> None:
        """Record one message as an AgentMessage event; hosts render it from the event.

        ``is_result_text`` marks a turn result's message.
        """
        self.event_manager.add(AgentMessage(content=str(text), is_result_text=is_result_text))

    @hidden
    @strategy(CodeActStrategy())
    async def handle(
        self,
        notification: dict[str, list],
    ) -> Done | NeedInput | Waiting:
        """Handle one interactive turn.

        Called once per inbound notification (or batch). Unpack
        ``notification``, do the work, then end the turn with one typed
        result. Use ``self.v.<name> = value`` for state that must survive
        across turns (snapshot-backed via ``self.vars``).

        ## Turn anatomy

        Notification is always ``dict[str, list]`` — channel name →
        list of items that arrived since last turn::

            msgs = notification.get("user_messages", [])
            lines = notification.get("ci", [])

        ## Work ethic

        Do ALL the work before returning. Use as many ``execute_python``
        calls as needed — explore, implement, test, iterate. A turn that
        returns after one or two cells when the task clearly needs more
        is a bug. End the turn only when the request is complete, when you
        need an answer from the person, or when you are waiting on a
        background job.

        ## Returning

        A turn has exactly one terminal result: the value you return.
        Everything else is intermediate. End the turn with one
        ``return_result(...)`` of one of these:

        - ``Done(message=..., explanation=...)`` — the request is complete.
          ``message`` is the reply the host shows the user; ``explanation``
          is a short status line. Add ``evidence=[...]`` for checks you ran::

              return_result(Done(message="Added the flag and its test.", explanation="added flag"))

          Use ``self.message()`` only for text to show before the turn ends.

        - ``NeedInput(question=...)`` — you cannot continue without an
          answer. The host shows ``question``, so do not also send it with
          ``message()``. The next message answers it as plain text; put any
          suggested answers in the question. ``reason`` optionally says why::

              return_result(NeedInput(question="Which branch should I push to: main or dev?"))

        - ``Waiting(message=..., explanation=..., on=[...])`` — waiting on a
          background job or queue, not on a person. ``message`` is shown to
          the user; ``on`` names what you wait for, such as a queue
          channel::

              return_result(Waiting(message="CI is running; I will report when it finishes.", explanation="CI running", on=["ci"]))

        ## Available queues

        The dispatcher delivers the next item via ``notification``.
        You can also dequeue extra items mid-turn (without ending it)
        by awaiting the queue directly::

            extra = await self.user_messages.get()  # blocks until next message

        Recognized ``queue_name`` values:

        - ``"user_messages"`` — text from the human; ``item`` is a str.

        Hosts declare the rest. ``CodingAgent`` adds ``"slash_commands"``
        (``SlashCommandResult``) and ``"system_messages"`` (host-owned
        prompts such as keep-going continuations). The
        ``<queue_status>`` context block lists the pending count per
        queue each turn. After any result, the dispatcher races every
        declared queue/event and re-enters with the first arrival.
        """
        ...

    @hidden
    @strategy(CodeActStrategy())
    async def handle_batch(
        self,
        notification: dict[str, list],
    ) -> Done | Waiting:
        """Handle one unattended turn.

        No person is watching this turn and nobody can answer a question,
        so ``NeedInput`` is not allowed here and is rejected as a type
        error. Unpack ``notification`` (channel name → list of items) and
        do all the work.

        A turn has exactly one terminal result: the value you return.
        Everything else is intermediate. End with one ``return_result(...)``:

        - ``Done(explanation=...)`` — the work is finished, or cannot go
          further. If something blocks you, say what in ``explanation``.
          Set ``result`` when the task asks for a structured result.
        - ``Waiting(message=..., explanation=..., on=[...])`` — waiting on a
          background job or queue you started. ``on`` names it.
        """
        ...

    @hidden
    @strategy(
        CodeActStrategy(
            config=CodeActConfig(postconditions=[check_return_type, require_task_result])
        )
    )
    async def handle_work(
        self,
        notification: dict[str, list],
    ) -> Done | NeedInput | Waiting:
        """Work on a task for your parent agent and report back to it.

        You are a child session. Your parent is an agent, not a person, and it
        reads only your result. The task is in ``notification["user_messages"]``;
        its first line says whether you can ask your parent questions (later
        messages there are follow-ups). Your task is the brief; your
        ``TaskResult`` is your report. Do all the work, verify it, then end
        with exactly one
        ``return_result(...)``:

        - ``Done`` with a ``TaskResult``, when the task is finished or blocked
          (then say what blocked you and what you tried)::

              return_result(Done(
                  explanation="fixed the parser bug",
                  result=TaskResult(
                      solution_description="What was done, including modified paths",
                      evidence="Commands run and what they showed",
                      how_to_verify="How someone else can check it",
                      report="The full report for your parent",
                  ),
              ))

          ``TaskResult`` comes from ``nooa.interactive``, like ``Done``; a dict
          with the same fields is accepted.
        - ``NeedInput(question=...)`` only if you can ask (a kept child) and
          cannot go on without your parent's answer; it arrives as your next
          message. A one-shot worker's question is rejected.
        - ``Waiting(explanation=..., on=[...])`` only while a job you started
          is still running.

        Your parent reads your result: do not send routine progress notes.
        Use ``self.message()`` (it reaches your parent as a note)
        only for a short note your parent needs before you finish, never the
        report. The full report goes only in ``TaskResult.report``.
        """
        ...
