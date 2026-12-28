# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent utilities for the evaluation pipeline.

This module provides:
- AgentWrapper: Adapts agents to the pipeline's run() interface
- agent_from_spec: Reconstructs an agent from an AgentSpec in a subprocess
"""

from typing import Any


class AgentWrapper:
    """Wraps any agent to conform to pipeline's run() interface."""

    def __init__(self, agent_instance, method_name: str):
        self.agent = agent_instance
        self.method_name = method_name
        self.method = getattr(agent_instance, method_name)

    async def run(self, input: tuple) -> Any:
        """Run agent method with args/kwargs unpacking."""
        args, kwargs = input
        return await self.method(*args, **kwargs)


def agent_from_spec(spec) -> AgentWrapper:
    """Reconstruct an agent from an AgentSpec in a subprocess.

    Imports the agent class by module path (or file path for --agent flag),
    loads a fresh LLM from the model spec in the config dict, and wraps the result.
    """
    import importlib.util

    if spec.agent_file:
        # File-based agent (--agent flag): load from file path
        import sys
        from pathlib import Path

        path = Path(spec.agent_file)
        module_name = f"_agent_subprocess_{path.stem}"
        file_spec = importlib.util.spec_from_file_location(module_name, path)
        if file_spec is None or file_spec.loader is None:
            raise ImportError(f"Cannot load agent from file: {spec.agent_file}")
        mod = importlib.util.module_from_spec(file_spec)
        sys.modules[module_name] = mod
        file_spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(spec.agent_module)
    cls = getattr(mod, spec.agent_class)

    # Load the LLM from the model spec (empty config → no LLM needed)
    llm = None
    if spec.client_config and spec.client_config.get("model_name"):
        from .eval_types import ModelSpec
        from .llm import llm_from_spec

        llm = llm_from_spec(ModelSpec(**spec.client_config))

    agent_instance = cls(llm=llm)
    return AgentWrapper(agent_instance, spec.method)
