# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A direct tool for single commands and scripts in the task environment."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from nooa.unifiedllm import Tool


class TaskExecution(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    language: Literal["shell", "python"]
    script: str = Field(min_length=1)
    cwd: str | None = None
    timeout: float | None = Field(default=None, gt=0)

    def cell_code(self, workspace: Path) -> str:
        """Pass validated arguments as literals through Atom's normal Shell and cell lifecycle."""
        cwd = str(workspace / self.cwd) if self.cwd is not None else None
        # The script is a literal Shell argument or stdin, never part of the wrapper syntax.
        command = (
            repr(self.script) if self.language == "shell" else f"'python3 -', stdin={self.script!r}"
        )
        timeout = f", timeout={self.timeout!r}" if self.timeout is not None else ""
        return f"pprint(await Shell(cwd={cwd!r}).run({command}{timeout}))"


def task_execution_tool() -> Tool:
    return Tool(
        name="task_exec",
        description=(
            "Run a script in the task environment. Choose shell for raw Bash commands (including "
            "multiline scripts) or python for code using the task's Python 3 and installed packages. "
            "Pass the script directly. Each call starts in the task workspace or the supplied cwd "
            "and reports exit status, stdout, and stderr. Files persist. For persistent shell or "
            "cell state, Atom APIs, and return_result, use python_cell."
        ),
        callable=TaskExecution,
        parameters_model=TaskExecution,
    )
