# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Each role's turn contract drives its role text, its hints and ``require_role``."""

import pytest
from nooa_atom.agent import agent as agent_module
from nooa_atom.agent.conditions import require_result
from nooa_atom.agent.roles import CONTRACTS, ROLE_INSTRUCTIONS, contract_for

from nooa.interactive import Done, NeedInput, TaskResult, Waiting
from nooa.strategy_validation import InvariantError


def _task_result() -> TaskResult:
    return TaskResult(solution_description="fixed", evidence="tests pass", how_to_verify="pytest")


class _Agent:
    """The bits of an agent ``require_role`` reads, with no running work."""

    def __init__(self, policy: str) -> None:
        self._turn_policy = policy


@pytest.fixture
def no_running_work(monkeypatch):
    monkeypatch.setattr(agent_module, "_check_waiting", lambda agent, result, *, fix: None)
    monkeypatch.setattr(agent_module, "require_settled_work", lambda agent, result, call: None)


def test_every_policy_has_a_contract_and_instructions():
    assert set(CONTRACTS) == {"interactive", "unattended", "orchestrator", "child"}
    for policy, contract in CONTRACTS.items():
        assert ROLE_INSTRUCTIONS[policy] == contract.instructions
        assert Done in contract.returns and Waiting in contract.returns


def test_unknown_policy_raises():
    with pytest.raises(ValueError, match="unknown policy"):
        contract_for("batch")


def test_only_interactive_and_child_may_ask():
    assert {p for p, c in CONTRACTS.items() if c.can_ask} == {"interactive", "child"}


def test_hints_name_the_contract_finish_form():
    assert CONTRACTS["child"].finish in agent_module._CHILD_ASKS
    with pytest.raises(InvariantError, match="must end with Done"):
        require_result(None, Done(explanation="x"), None)
    for policy in ("unattended", "orchestrator", "child"):
        assert "Done(explanation=..., result=TaskResult(" in CONTRACTS[policy].instructions


@pytest.mark.parametrize("policy", ["unattended", "orchestrator"])
def test_unattended_roles_reject_questions_and_bare_done(policy, no_running_work):
    agent = _Agent(policy)
    with pytest.raises(InvariantError, match="Nobody can answer"):
        agent_module.require_role(agent, NeedInput(question="?"), None)
    with pytest.raises(InvariantError, match="must end with Done"):
        agent_module.require_role(agent, Done(explanation="x"), None)
    agent_module.require_role(agent, Done(explanation="x", result=_task_result()), None)


def test_child_needs_a_task_result(no_running_work):
    agent = _Agent("child")
    with pytest.raises(InvariantError, match="worker turn must end"):
        agent_module.require_role(agent, Done(explanation="x", result="text"), None)
    agent_module.require_role(agent, Done(explanation="x", result=_task_result()), None)
    agent_module.require_role(agent, NeedInput(question="?"), None)


def test_interactive_accepts_plain_done_and_questions(no_running_work):
    agent = _Agent("interactive")
    agent_module.require_role(agent, Done(explanation="replied", message="hi"), None)
    agent_module.require_role(agent, NeedInput(question="?"), None)
