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
    """Controls how context blocks are formatted and how messages are assembled.

    block_formatter: How system prompt blocks are serialized (XML or Markdown).
    provider_formatter: How the message list is assembled for the LLM provider.
    live_context: How the default context views send the live blocks (a policy
        object, its dict form or a bare kind name). A view's own
        ``live_context=`` option takes precedence.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    block_formatter: BlockFormatter = Field(default_factory=XMLBlockFormatter)
    provider_formatter: ProviderFormatter = Field(default_factory=OpenAIProviderFormatter)
    live_context: LiveContextPolicy = Field(default_factory=AppendedLiveContext)
