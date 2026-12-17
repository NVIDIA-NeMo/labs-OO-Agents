# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A fresh process restores core nooa values without importing their modules first.

``import nooa`` loads its exports lazily, and restoring never imports a module a
snapshot names. Core values that ``import nooa`` used to load (PromptData,
Threshold, Instructions) must still restore after a restart.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

SAVE = textwrap.dedent(
    """
    import dataclasses, sys
    from nooa import Agent
    from nooa.decisions.types import Instructions, Threshold
    from nooa.prompts import PromptData
    from nooa.storage.snapshot import AgentSnapshot
    from nooa.unifiedllm import FakeLLMClient

    agent = Agent(llm=FakeLLMClient())
    agent.prompt = PromptData(
        **{f.name: ("x" if f.name in {"task_prompt", "strategy_name"} else None)
           for f in dataclasses.fields(PromptData)}
    )
    agent.threshold = Threshold(0.5)
    agent.instructions = Instructions("be brief")
    agent.keep = 1
    sys.stdout.write(AgentSnapshot.from_agent(agent).model_dump_json())
    """
)

LOAD = textwrap.dedent(
    """
    import json, sys
    from nooa import Agent
    from nooa.storage.snapshot import AgentSnapshot
    from nooa.unifiedllm import FakeLLMClient

    snapshot = AgentSnapshot.model_validate_json(sys.stdin.read())
    agent = Agent(llm=FakeLLMClient())
    skipped = snapshot.restore(agent)
    print(json.dumps({
        "skipped": sorted(skipped),
        "types": {name: type(getattr(agent, name, None)).__name__
                  for name in ("prompt", "threshold", "instructions", "keep")},
        "threshold": getattr(getattr(agent, "threshold", None), "value", None),
    }))
    """
)


def _run(code: str, stdin: str = "") -> str:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run(
        [sys.executable, "-c", code],
        input=stdin,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=True,
    )
    return done.stdout.strip().splitlines()[-1]


def test_core_values_restore_in_a_fresh_process():
    import json

    result = json.loads(_run(LOAD, stdin=_run(SAVE)))
    assert result["skipped"] == []
    assert result["types"] == {
        "prompt": "PromptData",
        "threshold": "Threshold",
        "instructions": "Instructions",
        "keep": "int",
    }
    assert result["threshold"] == 0.5
