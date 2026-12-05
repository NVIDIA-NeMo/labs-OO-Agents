# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider-independent LLM interface: the ``LLM`` class, adapters, types and errors.

``load_llm`` builds a checked ``LLM`` from a config entry; the loader's
helpers live in ``nooa.llm.loader`` and the adapter table in
``nooa.llm.registry``. Nothing else in NOOA uses this package yet; it
replaces ``nooa.unifiedllm`` and ``nooa.llm_types`` step by step.
"""

from nooa.llm.adapter import Adapter
from nooa.llm.capabilities import Capabilities, MediaCapabilities, MediaKind, MediaSupport
from nooa.llm.errors import FailureKind, LLMFailure
from nooa.llm.llm import LLM, CallRecord, RetrySettings
from nooa.llm.loader import load_llm
from nooa.llm.requirements import Need, Requirements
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
    "Content",
    "FailureKind",
    "FinishReason",
    "Input",
    "Instructions",
    "LLMFailure",
    "LLMRequest",
    "LLMResponse",
    "LLMUsage",
    "MediaCapabilities",
    "MediaKind",
    "MediaSupport",
    "Need",
    "Output",
    "OutputPart",
    "Reasoning",
    "Requirements",
    "RetrySettings",
    "Text",
    "Tool",
    "ToolCall",
    "ToolChoice",
    "ToolResult",
    "Turn",
    "load_llm",
]
