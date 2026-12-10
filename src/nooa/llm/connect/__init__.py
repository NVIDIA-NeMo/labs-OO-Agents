# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Connect on the ``nooa.llm`` adapters: library code, no prompts and no printing.

Connect sets up one model entry in two steps: it finds the adapter whose
API the endpoint speaks, then runs that adapter's checks through the
adapter itself. Each adapter has one Connect plugin (``ConnectPlugin``),
which the adapter table names (``nooa.llm.registry.load_connect_plugin``);
LLM adapters and decision adapters have the same plugin interface. Adding a
provider means adding an adapter and its plugin.
"""

from nooa.llm.connect._types import (
    Check,
    ConnectPlugin,
    Endpoint,
    Finding,
    ModelFacts,
    Preference,
    Question,
)

__all__ = [
    "Check",
    "ConnectPlugin",
    "Endpoint",
    "Finding",
    "ModelFacts",
    "Preference",
    "Question",
]
