# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test agent with hide comment on line before import."""

import json  # noqa: F401

# agentdoc: hide
import os  # noqa: F401

from nooa import Agent
from nooa.llm.testing import fake_llm


class AgentHideCommentBefore(Agent, llm=fake_llm()):
    """Agent with comment before import."""

    def run(self):
        return json.dumps({"test": "data"})
