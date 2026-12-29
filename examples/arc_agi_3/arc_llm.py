# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LLM + embedding builders for the ARC-AGI-3 solver example.

Configured purely from the environment (see repo-root ``.env``)::

    ARC_LLM_MODEL=openai/openai/gpt-5.4
    ARC_LLM_BASE_URL=https://inference-api.nvidia.com/v1
    ARC_LLM_API_KEY=...
    MEM_EMBED_MODEL=openai/azure/openai/text-embedding-3-large
    MEM_EMBED_BASE_URL=https://inference-api.nvidia.com/v1
    MEM_EMBED_API_KEY=...
    MEM_EMBED_DIMS=1024

Follows ``examples/memory_bench/llm.py``; falls back to a fake LLM /
hashing embeddings when credentials are absent so smoke tests run offline.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from nooa_memory.config import EmbeddingConfig

from nooa.llm import LLM, load_llm
from nooa.llm.testing import fake_llm

# The effort names the gateway's models take; an entry lists them so a
# reasoning level can be chosen at load time.
REASONING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")


def _load_dotenv() -> None:
    """Minimal .env loader (no dependency): real environment wins via setdefault."""
    for d in [Path.cwd(), *Path(__file__).resolve().parents]:
        f = d / ".env"
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
            return


_load_dotenv()


def has_llm_creds() -> bool:
    return all(os.environ.get(k) for k in ("ARC_LLM_MODEL", "ARC_LLM_BASE_URL", "ARC_LLM_API_KEY"))


def has_embedding_creds() -> bool:
    return bool(os.environ.get("MEM_EMBED_API_KEY"))


def uses_responses_api(model: str) -> bool:
    """Whether ``model`` goes through the Responses API (``ARC_LLM_USE_RESPONSES`` overrides)."""
    # gpt-5.x on this gateway must use the Responses API: chat-completions with
    # tools + reasoning_effort gets rerouted gateway-side with a mangled model
    # id → 403 key_model_access_denied. (Observed live when this matched only
    # "gpt-5.5": a gpt-5.6-sol fleet 403'd on every call. gpt-5.4 / 5.5 /
    # 5.6-sol are all verified working via Responses.)
    default = "1" if "gpt-5" in model else "0"
    return os.environ.get("ARC_LLM_USE_RESPONSES", default) == "1"


def llm_entry(request_timeout: float | None = 180.0) -> dict[str, Any]:
    """The model entry for the gateway model ``ARC_LLM_MODEL`` (an OpenAI-compatible endpoint)."""
    model = os.environ["ARC_LLM_MODEL"]
    entry: dict[str, Any] = {
        "adapter": "openai-responses" if uses_responses_api(model) else "openai-chat",
        "model": model,
        "base_url": os.environ["ARC_LLM_BASE_URL"],
        "api_key_env": "ARC_LLM_API_KEY",
        "capabilities": {"tools": True, "reasoning_levels": list(REASONING_LEVELS)},
    }
    if request_timeout is not None:
        # Hard per-request HTTP timeout: a gateway request that hangs would
        # otherwise block the solving loop forever.
        entry["timeout"] = request_timeout
    if "anthropic" in model.lower():
        # Anthropic Opus 4.8+ uses the *adaptive* thinking API
        # (thinking.type=adaptive + output_config.effort); the plain
        # reasoning_effort maps to the old thinking.type=enabled, which Opus
        # 4.8 rejects. So each level sends the adaptive parameters raw.
        entry["reasoning_settings"] = {
            level: {
                "extra_body": {
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": level},
                }
            }
            for level in REASONING_LEVELS
        }
    return entry


def build_llm(
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    request_timeout: float | None = 180.0,
) -> LLM:
    """The gateway model when ARC_LLM_* is set, else a fake LLM (empty replies)."""
    if not has_llm_creds():
        return fake_llm(strict=False)
    return load_llm(
        "arc",
        config={"arc": llm_entry(request_timeout)},
        reasoning_level=reasoning_effort,
        max_output_tokens=max_tokens,
    )


def llm_uri() -> str:
    """Model identifier recorded in run outputs."""
    return os.environ.get("ARC_LLM_MODEL", "fake-llm")


def build_embedding_config(force: str = "auto") -> EmbeddingConfig:
    """Gateway embeddings when keys are set, else the deterministic hashing embedder.

    ``force`` ∈ {"auto", "litellm", "hashing"}.
    """
    want_real = force == "litellm" or (force == "auto" and has_embedding_creds())
    if want_real:
        dims = os.environ.get("MEM_EMBED_DIMS")
        return EmbeddingConfig(
            backend="litellm",
            model=os.environ.get("MEM_EMBED_MODEL", "openai/azure/openai/text-embedding-3-large"),
            endpoint=os.environ.get("MEM_EMBED_BASE_URL", "https://inference-api.nvidia.com/v1"),
            api_key=os.environ.get("MEM_EMBED_API_KEY"),
            dimensions=int(dims) if dims else 1024,
        )
    return EmbeddingConfig(backend="hashing", dim=256)
