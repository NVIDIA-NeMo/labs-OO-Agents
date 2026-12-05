# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider-independent LLM interface: request and response types and errors.

It replaces ``nooa.unifiedllm`` and ``nooa.llm_types``.
"""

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
    "AuthError",
    "BadRequest",
    "CacheBoundary",
    "CallTimeout",
    "ConfigError",
    "Content",
    "ContextExceeded",
    "Input",
    "Instructions",
    "LLMRequest",
    "LLMResponse",
    "LLMUsage",
    "MediaLimit",
    "MediaRejected",
    "ModelError",
    "Output",
    "OutputLimit",
    "OutputPart",
    "RateLimited",
    "Reasoning",
    "Refused",
    "Text",
    "Tool",
    "ToolCall",
    "ToolResult",
    "Transient",
    "Turn",
]
