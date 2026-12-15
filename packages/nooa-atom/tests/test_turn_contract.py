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
        assert Waiting in contract.returns


def test_done_or_task_result_never_both():
    """An interactive turn finishes with Done; a delegated one with TaskResult only."""
    assert CONTRACTS["interactive"].return_type == Done | NeedInput | Waiting
    for policy in ("unattended", "orchestrator", "child"):
        contract = CONTRACTS[policy]
        assert TaskResult in contract.returns and Done not in contract.returns
        assert contract.finish_name == "TaskResult"


def test_finished_wraps_the_task_result_for_callers():
    result = TaskResult(
        solution_description="long\ntext",
        evidence="e",
        how_to_verify="v",
        report="Fixed it.\nMore.",
    )
    done = agent_module.finished(result)
    assert done == Done(explanation="Fixed it.", result=result)
    bare = TaskResult(solution_description=" ", evidence="e", how_to_verify="v")
    assert agent_module.finished(bare).explanation == "Task finished."


def test_finished_cuts_a_long_status_line_and_keeps_the_result_whole():
    report = "x" * 250 + "\nMore."
    result = TaskResult(solution_description="s", evidence="e", how_to_verify="v", report=report)
    done = agent_module.finished(result)
    # AtomLimits.status_line_chars (200) kept, then render_output's notice on the same line.
    assert done.explanation == "x" * 200 + " [... 50 chars omitted; full output not kept]"
    assert done.result is result and done.result.report == report


def test_unknown_policy_raises():
    with pytest.raises(ValueError, match="unknown policy"):
        contract_for("batch")


def test_only_interactive_and_child_may_ask():
    assert {p for p, c in CONTRACTS.items() if c.can_ask} == {"interactive", "child"}


def test_hints_name_the_contract_finish_form():
    assert CONTRACTS["child"].finish in agent_module._CHILD_ASKS
    assert "return TaskResult" in agent_module._NO_ONE_TO_ASK
    for policy in ("unattended", "orchestrator", "child"):
        assert "return_result(TaskResult(solution_description=" in CONTRACTS[policy].instructions
        assert "Done(" not in CONTRACTS[policy].instructions


def test_legacy_batch_methods_still_name_done():
    """AtomAgentBase.handle_batch returns Done, so its require_result says so."""
    with pytest.raises(InvariantError, match=r"must end with Done\(explanation=\.\.\., result="):
        require_result(None, Done(explanation="x"), None)


@pytest.mark.parametrize("policy", ["unattended", "orchestrator"])
def test_unattended_roles_reject_questions(policy, no_running_work):
    agent = _Agent(policy)
    with pytest.raises(InvariantError, match="Nobody can answer"):
        agent_module.require_role(agent, NeedInput(question="?"), None)
    agent_module.require_role(agent, _task_result(), None)


def test_child_may_ask_and_finishes_with_a_task_result(no_running_work):
    agent = _Agent("child")
    agent_module.require_role(agent, _task_result(), None)
    agent_module.require_role(agent, NeedInput(question="?"), None)


def test_interactive_accepts_plain_done_and_questions(no_running_work):
    agent = _Agent("interactive")
    agent_module.require_role(agent, Done(explanation="replied", message="hi"), None)
    agent_module.require_role(agent, NeedInput(question="?"), None)
