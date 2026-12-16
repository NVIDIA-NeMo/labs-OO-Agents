# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SummarizationError imports in any order, and the actor still raises it without recovery.

``nooa.errors`` loads ``nooa.runtime.actor`` (through its formatting module and
``nooa.config``) before it defines its classes, so each check runs in a fresh
interpreter where the first import sets the order.
"""

import subprocess
import sys

import pytest


def _run(code: str) -> str:
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.mark.parametrize(
    "statement",
    [
        "import nooa.errors",
        "import nooa.unifiedllm.errors",
        "from nooa.errors import SummarizationError",
        "import nooa.runtime.actor",
        "import nooa.config",
        "import nooa.agents.summarization",
    ],
)
def test_summarization_error_modules_import_first_in_a_fresh_interpreter(statement):
    code = (
        f"{statement}\n"
        "from nooa.errors import SummarizationError\n"
        "from nooa.unifiedllm.errors import TERMINAL_LLM_ERRORS\n"
        "print(SummarizationError in TERMINAL_LLM_ERRORS)\n"
    )
    assert _run(code) == "True"


def test_actor_raises_summarization_error_without_recovery_after_errors_import_first():
    code = """
import asyncio

import nooa.errors
from nooa.runtime.actor import ActorRuntime

asked = []


class TakesEveryError:
    def recover(self, exc):
        asked.append(type(exc).__name__)
        return True


class Runtime:
    _request_recoveries = [TakesEveryError()]


async def call():
    raise nooa.errors.SummarizationError("History summary failed; history is unchanged: x")


async def rebuild():
    asked.append("rebuild")


try:
    asyncio.run(ActorRuntime._call_with_recovery(Runtime(), call, rebuild, lambda exc: True))
except nooa.errors.SummarizationError:
    print("raised", asked)
"""
    assert _run(code) == "raised []"
