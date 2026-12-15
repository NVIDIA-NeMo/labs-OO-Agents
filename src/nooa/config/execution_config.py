# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pydantic import BaseModel, ConfigDict


class ExecutionConfig(BaseModel):
    """Framework-level execution guards. Set at Agent class level:

    class MyAgent(Agent, execution=ExecutionConfig(max_nesting_depth=5)):
        ...
    """

    model_config = ConfigDict(frozen=True)

    max_nesting_depth: int = 10  # max agent-in-agent recursion depth

    def merge_with(self, other: "ExecutionConfig") -> "ExecutionConfig":
        """Deprecated: ``nooa.config.merge_config(self, other)``, the rule of every config model."""
        from nooa.config.effective import deprecated_merge_with

        return deprecated_merge_with(self, other)
