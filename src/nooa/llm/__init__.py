# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider-independent LLM interface: the ``LLM`` class, adapters, types and errors.

``load_llm`` builds a checked ``LLM`` from a config entry,
``load_decision_model`` a checked ``DecisionModel`` (typed decisions instead
of chat turns), and ``close_llm_connections`` closes the HTTP clients loads
share; the loader's
helpers live in ``nooa.llm.loader`` and the adapter table in
``nooa.llm.registry``. It replaces ``nooa.unifiedllm`` and
``nooa.llm_types``.
"""

from nooa.llm.adapter import Adapter, DecisionAdapter
from nooa.llm.capabilities import Capabilities, MediaOutputKind, MediaSupport
from nooa.llm.decision_model import DecisionModel
from nooa.llm.errors import (
    AuthError,
    BadRequest,
    CallTimeout,
    ConfigError,
    ContextExceeded,
    DecisionRefused,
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
from nooa.llm.loader import close_llm_connections, load_decision_model, load_llm
from nooa.llm.requirements import Need, Requirements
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
    "DecisionAdapter",
    "DecisionModel",
    "DecisionRefused",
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
    "Need",
    "Output",
    "OutputLimit",
    "OutputPart",
    "RateLimited",
    "Reasoning",
    "Refused",
    "Requirements",
    "RetrySettings",
    "Text",
    "Tool",
    "ToolCall",
    "ToolResult",
    "Transient",
    "Turn",
    "close_llm_connections",
    "load_decision_model",
    "load_llm",
]
