# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider-independent LLM interface: the ``LLM`` class, adapters, types and errors.

Nothing else in NOOA uses this package yet; it replaces ``nooa.unifiedllm``
and ``nooa.llm_types`` step by step.
"""

from nooa.llm.adapter import Adapter
from nooa.llm.capabilities import Capabilities, MediaCapabilities, MediaKind, MediaSupport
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
from nooa.llm.limiter import ConcurrencyLimiter, Limiter
from nooa.llm.llm import LLM, CallRecord, RetrySettings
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
    "LLM",
    "Adapter",
    "CacheBoundary",
    "CallRecord",
    "Capabilities",
    "ConcurrencyLimiter",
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
    "Limiter",
    "MediaCapabilities",
    "MediaKind",
    "MediaSupport",
    "Output",
    "OutputPart",
    "Reasoning",
    "RetrySettings",
    "Text",
    "Tool",
    "ToolCall",
    "ToolChoice",
    "ToolResult",
    "Turn",
]
