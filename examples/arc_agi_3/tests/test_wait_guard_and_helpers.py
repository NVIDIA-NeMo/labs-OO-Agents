# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mechanical-fix tests: WAIT-guard, helper dedent, background-reflect wiring, LLM timeout.

WAIT-guard defect: an agent can end its turn with ``return_result(Waiting(...))``
while nothing was submitted this turn (13 occurrences in the 20260716 fleet —
harness and agent then idled the full 900s nudge timer). A Waiting that is not
backed by an actions.jsonl entry for the current turn must be rejected through
the standard result-validation channel so the session continues and the agent
submits for real.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLE_DIR))

import solver_agent as sa  # noqa: E402

STATE = {"turn": 0, "state": "NOT_FINISHED", "available_actions": ["UP", "DOWN"]}


def _tool_response(name: str, args: dict):
    from nooa.llm.testing import tool_reply

    args_json = json.dumps(args)
    return tool_reply(name, args_json, call_id=f"call_{abs(hash(args_json)) & 0xFFFF}")


def _cell(code: str):
    return _tool_response("execute_python", {"code": code})


def _build_agent(tmp_path, scripted_responses):
    from nooa.llm.testing import fake_llm

    llm = fake_llm(*scripted_responses, strict=False)
    agent = sa.MdArcSolverAgent(
        llm=llm,
        run_dir=tmp_path,
        game_id="g1",
        alias="g1",
        skill_path=None,
    )
    state = dict(STATE, grid_rows=["0" * 64] * 64)
    agent._states_path.write_text(json.dumps(state) + "\n")
    return agent, llm, state


_SUBMIT_CELL = "self.submit_actions(['UP', 'DOWN', 'UP'], 'recover: submit for real')"


# --------------------------------------------------------------------------- #
# WAIT-guard
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_wait_via_direct_tool_call_without_submission_is_rejected(tmp_path):
    """A bare return_result(Waiting) tool call with no submission must bounce."""
    responses = [
        _tool_response(
            "return_result",
            {"result": {"explanation": "submitted actions; waiting", "on": ["game_states"]}},
        ),
        _cell(_SUBMIT_CELL),
    ]
    agent, llm, state = _build_agent(tmp_path, responses)

    await agent.handle({"game_states": [json.dumps(state)]})

    entries = [json.loads(x) for x in agent._actions_path.read_text().splitlines() if x]
    assert len(entries) == 1, "the WAIT lie was accepted — no submission ever reached the harness"
    assert entries[0]["actions"] == ["UP", "DOWN", "UP"]
    assert len(llm.requests) == 2  # bounce + real submit, all within the same turn


@pytest.mark.asyncio
async def test_wait_via_inline_return_result_without_submission_is_rejected(tmp_path):
    """return_result(Waiting(...)) inside a cell without a submission must bounce."""
    responses = [
        _cell(
            "return_result(Waiting(explanation='submitted actions; waiting', on=['game_states']))"
        ),
        _cell(_SUBMIT_CELL),
    ]
    agent, llm, state = _build_agent(tmp_path, responses)

    await agent.handle({"game_states": [json.dumps(state)]})

    entries = [json.loads(x) for x in agent._actions_path.read_text().splitlines() if x]
    assert len(entries) == 1, "the inline WAIT lie was accepted — nothing was submitted"
    assert len(llm.requests) == 2


@pytest.mark.asyncio
async def test_legitimate_wait_from_submit_actions_still_passes(tmp_path):
    """The guard must NOT reject the Waiting produced by a real submission."""
    agent, llm, state = _build_agent(tmp_path, [_cell(_SUBMIT_CELL)])

    result = await agent.handle({"game_states": [json.dumps(state)]})

    entries = [json.loads(x) for x in agent._actions_path.read_text().splitlines() if x]
    assert len(entries) == 1
    assert len(llm.requests) == 1  # no bounce for a backed WAIT
    assert isinstance(result, sa.Waiting)


# --------------------------------------------------------------------------- #
# effort ladder: a long turn's next call goes to the LLM loaded at the lower effort
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_effort_ladder_sends_late_calls_to_the_lower_effort_llm(tmp_path, monkeypatch):
    import time

    import nooa.runtime.actor as actor
    from nooa.llm.testing import fake_llm

    # The lower rung goes through the runtime's own send (system-prompt
    # record, tracing), not around it: the runtime reports the call.
    counted = []
    real_call_on_llm_call = actor.call_on_llm_call

    def spy(**kwargs):
        counted.append(kwargs["response"] is not None)
        return real_call_on_llm_call(**kwargs)

    monkeypatch.setattr(actor, "call_on_llm_call", spy)

    primary = fake_llm()  # strict: a call reaching it fails the test
    lower = fake_llm(_cell(_SUBMIT_CELL))
    built: list[str] = []

    def llm_for_effort(effort):
        built.append(effort)
        return lower

    agent = sa.MdArcSolverAgent(
        llm=primary,
        run_dir=tmp_path,
        game_id="g1",
        alias="g1",
        skill_path=None,
        effort_ladder=[(0.0, "high"), (600.0, "medium")],
        llm_for_effort=llm_for_effort,
    )
    state = dict(STATE, grid_rows=["0" * 64] * 64)
    agent._states_path.write_text(json.dumps(state) + "\n")
    agent._turn_started_at = time.monotonic() - 1000  # the turn has run past 600 s

    await agent.handle({"game_states": [json.dumps(state)]})

    assert built == ["medium"]
    assert len(lower.requests) == 1
    assert primary.requests == []
    assert agent._ladder_downshifts == 1
    assert counted == [True]


# --------------------------------------------------------------------------- #
# helper-source validation must dedent before parsing
# --------------------------------------------------------------------------- #


def test_check_helper_ast_accepts_indented_source():
    source = """
        def predict(z, action):
            return z
    """
    assert sa._check_helper_ast(source) is None, "valid-but-indented helper source was rejected"


def test_check_helper_ast_still_rejects_real_syntax_errors():
    err = sa._check_helper_ast("def broken(:\n    pass")
    assert err is not None and "syntax" in err.lower()


def test_check_helper_ast_still_rejects_banned_imports_after_dedent():
    source = textwrap.indent("import os\n", "    ")
    err = sa._check_helper_ast(source)
    assert err is not None and "not allowed" in err


# --------------------------------------------------------------------------- #
# launcher wiring: memory consolidation must run off the critical path
# --------------------------------------------------------------------------- #


def test_launcher_memory_config_uses_background_reflection():
    import launcher

    build = getattr(launcher, "build_memory_config", None)
    assert build is not None, "launcher must expose build_memory_config() for testable wiring"
    cfg = build(store_path="/tmp/x.sqlite")
    assert cfg.reflection.background is True, (
        "manual reflect() consolidation must not run serial LLM calls on the "
        "turn's critical path (600-1500s/game in the 20260716 fleet)"
    )
    assert cfg.reflection.trigger == "manual"


# --------------------------------------------------------------------------- #
# LLM client hard timeout (pin — silent >180s provider stalls burned ~12 min)
# --------------------------------------------------------------------------- #


def test_build_llm_sets_hard_request_timeout(monkeypatch):
    import arc_llm

    monkeypatch.setenv("ARC_LLM_MODEL", "test-model")
    monkeypatch.setenv("ARC_LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("ARC_LLM_API_KEY", "test-key")
    monkeypatch.setenv("ARC_LLM_USE_RESPONSES", "0")
    assert arc_llm.llm_entry()["timeout"] == 180.0
    arc_llm.build_llm()  # the entry loads; the gateway is not contacted
