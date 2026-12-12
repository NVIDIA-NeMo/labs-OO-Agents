# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Provides some quickstart settings to get you started with some reasonable defaults and to make the quickstart examples in the README.md more concise.
"""

import asyncio
import os
from collections.abc import Callable, Coroutine
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from nooa import Agent, hidden, strategy
from nooa.llm import load_llm
from nooa.strategies import CodeActStrategy, PredictStrategy

# Load environment variables
load_dotenv(override=True)

# The examples run against an OpenAI-compatible endpoint. By default they pick
# whichever credential you have set (see the README's "API Keys"):
#   * NVIDIA_API_KEY           -> NVIDIA build.nvidia.com NIM (public), served at
#                                 integrate.api.nvidia.com
#   * OPENAI_API_KEY           -> OpenAI (public)
#   * NVIDIA_INFERENCE_API_KEY -> NVIDIA internal inference gateway
#                                 (inference-api.nvidia.com; NVIDIA employees)
# To use another model, add it to your model_config.yaml
# and load it with nooa.llm.load_llm("<alias>").
_internal_key_env = next(
    (name for name in ("NVIDIA_INFERENCE_API_KEY", "NVIDIA_INTERNAL_API_KEY") if os.getenv(name)),
    None,
)
# What each model can take (the entry's ``capabilities:``): a missing fact means
# "not supported", and the examples' CodeAct methods need tools.
_IMAGE = {"inline": True, "url": True}
_GPT_5_MINI_CAPABILITIES = {
    "tools": True,
    "media_input": dict.fromkeys(("image/png", "image/jpeg", "image/gif", "image/webp"), _IMAGE),
    "context_window": 400_000,
    "max_output_tokens": 128_000,
}
# GPT-5 mini answers in a JSON schema when asked (an adapter setting).
_GPT_5_MINI = {"response_format": "json_schema", "capabilities": _GPT_5_MINI_CAPABILITIES}
if os.getenv("NVIDIA_API_KEY"):
    MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    _entry = {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key_env": "NVIDIA_API_KEY",
        "capabilities": {"tools": True},
    }
elif os.getenv("OPENAI_API_KEY"):
    MODEL = "gpt-5-mini"
    _entry = dict(_GPT_5_MINI)
elif _internal_key_env:
    # NVIDIA-internal inference gateway (OpenAI-compatible).
    MODEL = "azure/openai/gpt-5-mini"
    _entry = {
        "base_url": "https://inference-api.nvidia.com/v1",
        "api_key_env": _internal_key_env,
        **_GPT_5_MINI,
    }
else:
    # No key set: default to OpenAI so the examples raise a clear
    # missing-OPENAI_API_KEY error rather than a confusing one.
    MODEL = "gpt-5-mini"
    _entry = dict(_GPT_5_MINI)

llm = load_llm(
    "quickstart",
    config={"quickstart": {"adapter": "openai-chat", "model": MODEL, **_entry}},
)


# Decorator for running example entry points
def autorun(func: Callable[[], Coroutine[Any, Any, Any]]) -> Callable[[], Coroutine[Any, Any, Any]]:
    # Mark the entry point hidden BEFORE running so it never leaks into any
    # agent's execution context as a callable tool (module-level functions are
    # visible-by-default; the example `main()` is harness glue, not a tool).
    hidden(func)
    print("\n\nEXAMPLE OUTPUT:")
    asyncio.run(func())
    return func


class Artwork:
    """A piece of art with an appraisal."""

    def __init__(self, title: str, artist: str, appraised_value: float):
        self.title = title
        self.artist = artist
        self._appraised_value = appraised_value

    def get_appraisal(self) -> dict[str, Any]:
        """Get the appraisal details including current market value."""
        return {
            "title": self.title,
            "artist": self.artist,
            "value": self._appraised_value,
            "currency": "USD",
        }


class StockHolding:
    """A stock position with shares and price."""

    def __init__(self, symbol: str, shares: int, price_per_share: float):
        self.symbol = symbol
        self._shares = shares
        self._price_per_share = price_per_share

    def get_total_value(self) -> float:
        """Calculate total value of the holding."""
        return self._shares * self._price_per_share


class Jewelry:
    """A piece of jewelry valued by carats."""

    def __init__(self, description: str, carats: float, rate_per_carat: float):
        self.description = description
        self._carats = carats
        self._rate_per_carat = rate_per_carat

    def compute_value(self) -> float:
        """Compute total value based on carats and rate."""
        return self._carats * self._rate_per_carat


class Collectible:
    """A collectible item whose value depends on condition."""

    def __init__(self, name: str, base_value: float, condition: str):
        self.name = name
        self._base_value = base_value
        self.condition = condition

    def estimate_value(self) -> float:
        """Estimate value based on condition. Returns adjusted value."""
        multipliers = {"mint": 1.0, "excellent": 0.85, "good": 0.7, "fair": 0.5}
        return self._base_value * multipliers.get(self.condition, 0.5)


# Export everything needed for examples
__all__ = [
    # LLM
    "llm",
    "MODEL",
    # Core
    "Agent",
    "strategy",
    # Strategies
    "CodeActStrategy",
    "PredictStrategy",
    # Pydantic
    "BaseModel",
    "Field",
    # Async
    "asyncio",
    # Example runner
    "autorun",
    # Types
    "Artwork",
    "StockHolding",
    "Jewelry",
    "Collectible",
]
