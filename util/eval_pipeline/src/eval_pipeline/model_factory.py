# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model factory loading from models.yaml.

Usage:
    from eval_pipeline.model_factory import client

    # Load an LLM by model ID (an alias of the nooa model config, or a key of models.yaml)
    llm = client("nvidia/nemotron3-nano-30b")
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from dotenv import find_dotenv, load_dotenv

if TYPE_CHECKING:
    from nooa.llm import LLM

# Load .env with override=True to ensure .env values take precedence
# over any pre-existing shell environment variables
_env_file = find_dotenv(usecwd=True)
if _env_file:
    load_dotenv(_env_file, override=True)


@lru_cache(maxsize=1)
def _load_models_yaml() -> dict[str, Any]:
    """Load and cache models.yaml from this package."""
    yaml_path = Path(__file__).parent / "models.yaml"
    with open(yaml_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class ModelConfig:
    """Configuration for a model."""

    model_id: str
    name: str
    model_name: str | None = None  # Actual API model name (if different from model_id)
    endpoint: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    provider: str | None = None
    tags: list[str] | None = None
    reasoning_model: bool = False
    reasoning_effort: str | None = None  # low, medium, high
    max_thinking_tokens: int | None = None  # Cap on reasoning tokens (nvext)
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    # Retries of rate limits and transient failures (default: the LLM's, 3)
    max_retries: int | None = None

    def get_api_key(self) -> str | None:
        """Get API key from environment."""
        return os.getenv(self.api_key_env)


def get(model_id: str) -> ModelConfig:
    """Get model config by model ID.

    Args:
        model_id: Full model ID (e.g., 'nvidia_nim/qwen/qwen3-next-80b-a3b-instruct')

    Returns:
        ModelConfig for the model

    Raises:
        KeyError: If model not found in models.yaml
    """
    data = _load_models_yaml()
    models = data.get("models", {})

    if model_id not in models:
        raise KeyError(
            f"Model '{model_id}' not found in models.yaml. Available: {list(models.keys())}"
        )

    cfg = models[model_id]
    return ModelConfig(
        model_id=model_id,
        name=cfg.get("name", model_id),
        model_name=cfg.get("model_name"),  # Actual API model name
        endpoint=cfg.get("endpoint"),
        api_key_env=cfg.get("api_key_env", "OPENAI_API_KEY"),
        provider=cfg.get("provider"),
        tags=cfg.get("tags"),
        reasoning_model=cfg.get("reasoning_model", False),
        reasoning_effort=cfg.get("reasoning_effort"),
        max_thinking_tokens=cfg.get("max_thinking_tokens"),
        temperature=cfg.get("temperature"),
        max_tokens=cfg.get("max_tokens"),
        top_p=cfg.get("top_p"),
        max_retries=cfg.get("max_retries"),
    )


def list_models() -> list[str]:
    """List all available model IDs."""
    data = _load_models_yaml()
    return list(data.get("models", {}).keys())


def client(model_id: str, **kwargs: Any) -> LLM:
    """Load the LLM for a model ID.

    An alias of the nooa model config (model_config.yaml) comes first; else
    the model is read from models.yaml.

    Args:
        model_id: Alias of the model config or key of models.yaml
        **kwargs: Overrides (temperature, top_p, max_tokens, max_retries)

    Returns:
        The loaded ``nooa.llm.LLM``
    """
    from .eval_types import ModelSpec
    from .llm import configured_entries, llm_from_spec

    overrides = {
        key: kwargs[key]
        for key in ("temperature", "top_p", "max_tokens", "max_retries")
        if key in kwargs
    }
    if model_id in configured_entries():
        return llm_from_spec(
            ModelSpec(id=model_id, model_name=model_id, config_alias=model_id, **overrides)
        )

    cfg = get(model_id)
    spec = ModelSpec(
        id=model_id,
        # model_name is the LiteLLM model string, with its routing prefix (e.g. openai/)
        model_name=cfg.model_name or cfg.model_id,
        endpoint=cfg.endpoint,
        api_key_env=cfg.api_key_env,
        max_tokens=cfg.max_tokens or 4096,
        temperature=cfg.temperature if cfg.temperature is not None else 0.0,
        top_p=cfg.top_p,
        reasoning_effort=cfg.reasoning_effort,
        max_thinking_tokens=cfg.max_thinking_tokens,
        max_retries=cfg.max_retries,
    )
    return llm_from_spec(spec.model_copy(update=overrides))
