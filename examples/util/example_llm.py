# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared LLM configuration for examples.

The entries are written inline so the examples run without a
``model_config.yaml``; each is an ``openai-chat`` entry for an
OpenAI-compatible NVIDIA endpoint, reading its key from the environment.
"""

from dotenv import load_dotenv

from nooa.llm import load_llm

load_dotenv(override=True)

_ENTRIES = {
    # qwen3-next-80b-a3b-instruct on NVIDIA's API catalog
    "qwen": {
        "adapter": "openai-chat",
        "model": "qwen/qwen3-next-80b-a3b-instruct",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key_env": "NVIDIA_API_KEY",
        "capabilities": {"tools": True},
    },
    "gpt-oss-120b": {
        "adapter": "openai-chat",
        "model": "nvidia/openai/gpt-oss-120b",
        "base_url": "https://inference-api.nvidia.com/v1",
        "api_key_env": "NVIDIA_INFERENCE_API_KEY",
        "capabilities": {"tools": True},
    },
    # Nemotron-3-Nano-30B, a reasoning model
    "nemotron3-nano-30b": {
        "adapter": "openai-chat",
        "model": "nvidia/nvidia/Nemotron-3-Nano-30B-A3B",
        "base_url": "https://inference-api.nvidia.com/v1",
        "api_key_env": "NVIDIA_INFERENCE_API_KEY",
        "max_output_tokens": 65384,
        "capabilities": {"tools": True},
    },
}

qwen = load_llm("qwen", config=_ENTRIES)
gpt_oss_120b = load_llm("gpt-oss-120b", config=_ENTRIES)
nemotron3_nano_30b = load_llm("nemotron3-nano-30b", config=_ENTRIES)
