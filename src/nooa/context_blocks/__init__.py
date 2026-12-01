# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Context blocks: Pre-resolved context block rendering for LLM applications.

Features:
- Dynamic: Marker for blocks that are re-evaluated each LLM turn
- ResolvedBlock: Pre-resolved block ready for rendering (no eval needed)
- render_context: Expands and serializes assembled items in place
- Pluggable formatters: XML, Markdown for blocks; OpenAI, Anthropic for providers
- Typed event models for conversation history
"""

from nooa.context_blocks.events import (
    AssistantEvent,
    Event,
    EventBase,
    EventStatus,
    Metadata,
    ResultStatus,
    ToolCallEvent,
    ToolResult,
    UserEvent,
)
from nooa.context_blocks.exceptions import (
    BlockError,
    BlockSyntaxError,
    ContextAssemblyError,
    UnsupportedContextLayout,
)
from nooa.context_blocks.formatter import (
    FORMAT_MARKDOWN,
    FORMAT_XML,
    BlockFormatter,
    FormatType,
    MarkdownBlockFormatter,
    OpenAIProviderFormatter,
    ProviderFormatter,
    XMLBlockFormatter,
)
from nooa.context_blocks.live_context import (
    AppendedLiveContext,
    DynamicLiveContext,
    LiveContextPolicy,
    NoLiveContext,
    coerce_live_context,
    snapshot_preface,
)
from nooa.context_blocks.models import (
    BlockMetadata,
    Context,
    ContextWindowStats,
    DynamicContext,
    RenderedMessage,
    ResolvedBlock,
    Role,
    ToolCallInfo,
)
from nooa.context_blocks.render_config import RenderConfig
from nooa.context_blocks.renderer import (
    RenderResult,
    format_message_content,
    render_context,
)
from nooa.context_blocks.renderers.cached import CachedBlockFormatter
from nooa.context_blocks.scoped import ScopedContext

__all__ = [
    # Core types
    "Context",
    "DynamicContext",
    "ResolvedBlock",
    "Role",
    "BlockMetadata",
    "ContextWindowStats",
    "RenderedMessage",
    "ToolCallInfo",
    # Renderer
    "render_context",
    "RenderResult",
    "format_message_content",
    # Format type enum and constants
    "FormatType",
    "FORMAT_XML",
    "FORMAT_MARKDOWN",
    # BlockFormatter (system prompt blocks -> string)
    "BlockFormatter",
    "XMLBlockFormatter",
    "CachedBlockFormatter",
    "MarkdownBlockFormatter",
    # ProviderFormatter (system prompt + messages -> provider output)
    "ProviderFormatter",
    "OpenAIProviderFormatter",
    # Event base, metadata extension point, and union
    "EventBase",
    "Metadata",
    "Event",
    # Status enums
    "EventStatus",
    "ResultStatus",
    # Typed events
    "UserEvent",
    "AssistantEvent",
    "ToolCallEvent",
    "ToolResult",
    # Render config
    "RenderConfig",
    "AppendedLiveContext",
    "DynamicLiveContext",
    "LiveContextPolicy",
    "NoLiveContext",
    "coerce_live_context",
    "snapshot_preface",
    # Scoped overrides
    "ScopedContext",
    # Exceptions
    "BlockError",
    "BlockSyntaxError",
    "ContextAssemblyError",
    "UnsupportedContextLayout",
]
