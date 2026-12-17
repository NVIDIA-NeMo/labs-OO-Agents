# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Harbor's agent for OfficeQA: in each task's container, it runs the agent of an evaluation config
on the task's instruction, with run.py.

Harbor imports this module, so it imports nothing of the example's but runs it in the container:
the task's image holds the example's dependencies, and jobs/harbor.yaml mounts the package, the
configs, the corpus and the index, read-only, and passes the endpoints' settings and keys.
"""

import shlex
from pathlib import Path
from typing import Any

from harbor.agents.installed.base import BaseInstalledAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

EXAMPLE = "/opt/officeqa"  # the example's package and configs, in the container
PYTHON = "/opt/officeqa-venv/bin/python"  # with the example's dependencies


class OfficeQAHarborAgent(BaseInstalledAgent):
    """Runs the agent of agent_config, a config in the example's configs/, such as
    configs/officeqa_agent.yaml."""

    def __init__(
        self, logs_dir: Path, *args: Any, agent_config: str = "configs/officeqa_agent.yaml", **kwargs: Any
    ) -> None:
        super().__init__(logs_dir, *args, **kwargs)
        self.agent_config = agent_config

    @staticmethod
    def name() -> str:
        return "officeqa-nooa"

    async def install(self, environment: BaseEnvironment) -> None:
        """Nothing to install: the task's image holds the dependencies, and the package is mounted."""

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        command = shlex.join([PYTHON, "-m", "nooa_officeqa.harbor.run", f"{EXAMPLE}/{self.agent_config}", instruction])
        await self.exec_as_agent(environment, f"PYTHONPATH={EXAMPLE} {command}", cwd="/workspace")
