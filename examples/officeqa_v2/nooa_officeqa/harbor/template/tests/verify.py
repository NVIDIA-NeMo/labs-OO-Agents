# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task's reward, in /logs/verifier/reward.json: 1.0 if Databricks' official scorer, in
official/, finds the agent's answer correct, else 0.0. The reference answer is in answer.json."""

import json
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS / "official"))

from reward import score_answer  # noqa: E402


def reward(answer_file: Path) -> float:
    reference = json.loads((TESTS / "answer.json").read_text(encoding="utf-8"))["answer"]
    answer = answer_file.read_text(encoding="utf-8").strip() if answer_file.is_file() else ""
    return float(score_answer(reference, answer)) if answer else 0.0


if __name__ == "__main__":
    result = {"reward": reward(Path("/workspace/answer.txt"))}
    Path("/logs/verifier/reward.json").write_text(json.dumps(result), encoding="utf-8")
