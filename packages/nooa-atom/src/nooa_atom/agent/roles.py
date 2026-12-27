# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Atom agent's role in a session: its turn policy and its role instructions.

``AtomAgent`` has one turn method, ``handle``. The host picks the role with
the session's ``turn_method`` (``SessionOptions.turn_method``), which is
recorded with the session: ``handle`` is interactive, ``handle_batch``
unattended, ``handle_orchestrate`` an unattended orchestrator, and
``handle_work`` a child (``SessionPort.delegate``/``Subagent`` children). The
agent factory turns that selection into the agent's ``policy`` (the
postconditions its ``handle`` turns enforce) and its ``instructions`` (one
static ``role`` context block in the prompt prefix). A saved session
records the same ``turn_method``, so it resumes with the same role.
"""

from dataclasses import dataclass
from functools import reduce
from operator import or_
from typing import Any, Literal

from nooa.interactive import Done, NeedInput, TaskResult, Waiting

TurnPolicy = Literal["interactive", "unattended", "orchestrator", "child"]

POLICY_BY_TURN_METHOD: dict[str, TurnPolicy] = {
    "handle": "interactive",
    "handle_batch": "unattended",
    "handle_orchestrate": "orchestrator",
    "handle_work": "child",
}
"""The policy each ``turn_method`` selection means for an Atom agent."""

Report = Literal["none", "task_result"]


@dataclass(frozen=True)
class TurnContract:
    """What a turn in one role may return, how it ends, and the rules a type cannot express.

    The one place a role's end-of-turn contract is written down: the role
    instructions, the end-of-turn hints and ``require_role``'s checks all
    read it, so they cannot drift apart.
    """

    returns: tuple[type, ...]
    """The result types the turn may return; ``NeedInput`` in it means the turn may ask.

    A delegated role finishes with a ``TaskResult`` (not ``Done``); the agent
    hands its caller ``Done(result=task_result)`` (``finished``)."""
    report: Report
    """What a finished turn carries: nothing, or a ``TaskResult``."""
    settle_work: bool
    """A finished turn leaves no running jobs (idle shells and subagents may stay)."""
    finish: str
    """The finished-turn form the hints name, e.g. ``Done(message=...)`` or ``TaskResult(...)``."""
    finish_name: str
    """The finished-turn type as the hints name it: ``Done`` or ``TaskResult``."""
    waiting_fix: str
    """The hint after a ``Waiting`` on something that will not deliver."""
    instructions: str
    """The default role instructions (the static ``role`` context block)."""

    @property
    def can_ask(self) -> bool:
        """Whether the turn may return ``NeedInput``."""
        return NeedInput in self.returns

    @property
    def return_type(self) -> Any:
        """``returns`` as one union: the type ``return_result`` validates a turn's value against."""
        return reduce(or_, self.returns)


_REPORT = "TaskResult(solution_description=..., evidence=..., how_to_verify=..., report=...)"
"""The full finished-turn form the delegated roles' instructions spell out."""
_REPORT_SHORT = "TaskResult(...)"
_SETTLE = (
    "First await or cancel your running jobs; idle shells and subagents may stay. "
    "Leave the tree clean."
)

_UNATTENDED = (
    "Nobody can answer questions, and self.message() reaches nobody: the result is what gets "
    'read. The task is notification["user_messages"]; its data is '
    f'notification.get("context", []). End with return_result({_REPORT}), also when blocked (say what '
    f"blocked you). {_SETTLE}"
)
_UNATTENDED_WAITING_FIX = "Launch or send the work first, or finish with TaskResult."

_INTERACTIVE = TurnContract(
    returns=(Done, NeedInput, Waiting),
    report="none",
    settle_work=False,
    finish="Done(message=...)",
    finish_name="Done",
    waiting_fix="If the work is done, return Done; to ask, NeedInput.",
    instructions=(
        "You are working with a person, the user.\n"
        "- After a user message, answer the user directly.\n"
        "- As you work, keep the user up to date with self.message(): what you found, what you "
        "decided and what comes next, in a sentence or two. Send one note for a group of "
        "related steps, not one per command.\n"
        "- Reply with Done(message=...): complete Markdown with outcome, evidence, risks (when "
        "asked for an exact value or format, exactly that, with nothing added). Background "
        "jobs may keep running.\n"
        "- Ask with NeedInput(question=...) only when the person must answer.\n"
        "- A running cell holds back new messages until it ends."
    ),
)

_UNATTENDED_CONTRACT = TurnContract(
    returns=(TaskResult, Waiting),
    report="task_result",
    settle_work=True,
    finish=_REPORT_SHORT,
    finish_name="TaskResult",
    waiting_fix=_UNATTENDED_WAITING_FIX,
    instructions="You work on one task unattended. " + _UNATTENDED,
)

CONTRACTS: dict[TurnPolicy, TurnContract] = {
    "interactive": _INTERACTIVE,
    "unattended": _UNATTENDED_CONTRACT,
    "orchestrator": TurnContract(
        returns=(TaskResult, Waiting),
        report="task_result",
        settle_work=True,
        finish=_REPORT_SHORT,
        finish_name="TaskResult",
        waiting_fix=_UNATTENDED_WAITING_FIX,
        instructions=(
            "You orchestrate one task unattended: you own the result and subagents do the "
            "work. Split the task into Todo briefs for subagents rather than implementing it; "
            "write runnable acceptance checks first, run them yourself (a report is not proof), "
            "send failures back with send, and loop until the task is met or another round is "
            "not worth it. " + _UNATTENDED
        ),
    ),
    "child": TurnContract(
        returns=(TaskResult, NeedInput, Waiting),
        report="task_result",
        settle_work=True,
        finish=_REPORT_SHORT,
        finish_name="TaskResult",
        waiting_fix=_UNATTENDED_WAITING_FIX,
        instructions=(
            "You are a child session working for a parent agent, not for the user: everything "
            "you send goes to your parent. Your parent's brief, a follow-up "
            'or an answer is in notification["user_messages"]; its first line says whether you '
            "may ask (NeedInput). Your parent reads only your result: end with "
            f"return_result({_REPORT}), also when blocked (say what blocked you). self.message() reaches your "
            "parent as a short note (cut at 1,000 chars): no routine progress notes. " + _SETTLE
        ),
    ),
}
"""Each policy's turn contract: what its turns may return and how they end."""

ROLE_INSTRUCTIONS: dict[TurnPolicy, str] = {
    policy: contract.instructions for policy, contract in CONTRACTS.items()
}
"""The default role instructions the agent factory gives each policy."""


def contract_for(policy: str) -> TurnContract:
    """The turn contract of ``policy``; an unknown policy raises ``ValueError``."""
    try:
        return CONTRACTS[policy]  # type: ignore[index]
    except KeyError:
        raise ValueError(f"unknown policy {policy!r}") from None


def role_for(turn_method: str) -> tuple[TurnPolicy, str]:
    """The policy and the default role instructions for a session's ``turn_method``."""
    policy = POLICY_BY_TURN_METHOD.get(turn_method, "interactive")
    return policy, ROLE_INSTRUCTIONS[policy]
