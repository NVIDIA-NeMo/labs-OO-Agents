# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider-independent LLM interface: request and response types and errors.

Nothing else in NOOA uses this package yet; it replaces ``nooa.unifiedllm``
and ``nooa.llm_types`` step by step.
"""

from nooa.llm.errors import (
    LLMAuthError,
    LLMBadRequest,
    LLMConfigError,
    LLMContextExceeded,
    LLMFailure,
    LLMMediaLimit,
    LLMMediaRejected,
    LLMOutputLimit,
    LLMRateLimited,
    LLMTimeout,
    LLMTransient,
)
from nooa.llm.types import (
    CacheBoundary,
    Content,
    FinishReason,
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
    ToolChoice,
    ToolResult,
    Turn,
)

__all__ = [
    "CacheBoundary",
    "Content",
    "FinishReason",
    "Input",
    "Instructions",
    "LLMAuthError",
    "LLMBadRequest",
    "LLMConfigError",
    "LLMContextExceeded",
    "LLMFailure",
    "LLMMediaLimit",
    "LLMMediaRejected",
    "LLMOutputLimit",
    "LLMRateLimited",
    "LLMRequest",
    "LLMResponse",
    "LLMTimeout",
    "LLMTransient",
    "LLMUsage",
    "Output",
    "OutputPart",
    "Reasoning",
    "Text",
    "Tool",
    "ToolCall",
    "ToolChoice",
    "ToolResult",
    "Turn",
]
