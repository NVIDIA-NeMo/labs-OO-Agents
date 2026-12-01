# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pydantic import BaseModel, ConfigDict, Field

from nooa.context_blocks.formatter import (
    BlockFormatter,
    OpenAIProviderFormatter,
    ProviderFormatter,
    XMLBlockFormatter,
)
from nooa.context_blocks.live_context import AppendedLiveContext, LiveContextPolicy


class RenderConfig(BaseModel):
    """Select serialization independently of context-view policy.

    ``block_formatter`` wraps the already-selected blocks and serializes events
    (XML, Markdown, or an application formatter). ``provider_formatter`` adapts
    neutral messages into client input, retaining replay objects and boundaries.
    ``live_context`` controls how the default context views send live blocks;
    a view's own ``live_context=`` option takes precedence.

    Neither formatter chooses history membership, global order, eviction, or
    caching. Python-value serialization belongs to ``context_text()`` or
    application code; final provider encoding and native replay belong to the
    client.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    block_formatter: BlockFormatter = Field(default_factory=XMLBlockFormatter)
    provider_formatter: ProviderFormatter = Field(default_factory=OpenAIProviderFormatter)
    live_context: LiveContextPolicy = Field(default_factory=AppendedLiveContext)
