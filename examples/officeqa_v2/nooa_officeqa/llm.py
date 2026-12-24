# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agent's model: one ``nooa.llm`` entry built from an evaluation config's settings.

The configs (configs/*.yaml) and the notebook name the model by its endpoint, so this module builds
the model config entry (docs/model-configuration.md) that ``nooa.llm.load_llm`` checks and loads,
instead of reading a ``model_config.yaml``.
"""

from typing import Any, Literal

from nooa.llm import LLM, load_llm

Adapter = Literal["openai-responses", "openai-chat"]  # the OpenAI Responses or Chat Completions API
ALIAS = "officeqa"


def model_entry(
    model: str,
    base_url: str,
    *,
    adapter: Adapter = "openai-responses",
    max_output_tokens: int | None = None,
    context_window: int | None = None,
    reasoning_level: str | None = None,
    api_key_env: str | None = "OPENAI_API_KEY",
) -> dict[str, Any]:
    """The model config entry of ``model`` at ``base_url``, the endpoint's own model id and API base URL.

    The key stays in the environment variable ``api_key_env``, not in settings, so model-generated code cannot
    read it from the model object. The entry claims tool calls (the agent's REPL) and, when one is chosen, the
    reasoning level as the model's only level. ``context_window`` is the endpoint's limit in tokens: without
    it, NOOA can't archive history when a request gets too long, and the question fails instead.
    """
    capabilities: dict[str, Any] = {"tools": True}
    if context_window:
        capabilities["context_window"] = context_window
    if reasoning_level:
        capabilities["reasoning_levels"] = [reasoning_level]
    entry: dict[str, Any] = {
        "adapter": adapter,
        "model": model,
        "base_url": base_url,
        "api_key_env": api_key_env,
        "capabilities": capabilities,
    }
    if max_output_tokens is not None:
        entry["max_output_tokens"] = max_output_tokens
    if reasoning_level:
        entry["reasoning_level"] = reasoning_level
    return entry


def load_model(model: str, base_url: str, **options: Any) -> LLM:
    """Load the agent's model; ``options`` are those of ``model_entry``. The endpoint is not contacted."""
    return load_llm(ALIAS, config={ALIAS: model_entry(model, base_url, **options)})
