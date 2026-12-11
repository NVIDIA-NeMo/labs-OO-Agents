# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider-independent LLM interface: the ``LLM`` class, adapters, types and errors.

It replaces ``nooa.unifiedllm`` and ``nooa.llm_types``.
"""

from nooa.llm.adapter import Adapter
from nooa.llm.capabilities import Capabilities, MediaOutputKind, MediaSupport
from nooa.llm.errors import (
    AuthError,
    BadRequest,
    CallTimeout,
    ConfigError,
    ContextExceeded,
    MediaLimit,
    MediaRejected,
    ModelError,
    OutputLimit,
    RateLimited,
    Refused,
    Transient,
)
from nooa.llm.limiter import ConcurrencyLimiter, Limiter
from nooa.llm.llm import LLM, RetrySettings
from nooa.llm.types import (
    CacheBoundary,
    Content,
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    OutputPart,
    Reasoning,
    Text,
    Tool,
    ToolCall,
    ToolResult,
    Turn,
)

__all__ = [
    "LLM",
    "Adapter",
    "AuthError",
    "BadRequest",
    "CacheBoundary",
    "CallTimeout",
    "Capabilities",
    "ConcurrencyLimiter",
    "ConfigError",
    "Content",
    "ContextExceeded",
    "Input",
    "Instructions",
    "LLMRequest",
    "LLMResponse",
    "LLMUsage",
    "Limiter",
    "MediaLimit",
    "MediaOutputKind",
    "MediaRejected",
    "MediaSupport",
    "ModelError",
    "Output",
    "OutputLimit",
    "OutputPart",
    "RateLimited",
    "Reasoning",
    "Refused",
    "RetrySettings",
    "Text",
    "Tool",
    "ToolCall",
    "ToolResult",
    "Transient",
    "Turn",
]
