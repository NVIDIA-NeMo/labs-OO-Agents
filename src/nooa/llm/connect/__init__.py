# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Connect on the ``nooa.llm`` adapters: library code, no prompts and no printing.

Connect sets up one model entry in two steps: it finds the adapter whose
API the endpoint speaks, then runs that adapter's checks through the
adapter itself. Each adapter has one Connect plugin (``ConnectPlugin``),
which the adapter table names (``nooa.llm.registry.load_connect_plugin``);
LLM adapters and decision adapters have the same plugin interface. Adding a
provider means adding an adapter and its plugin.

``write_entry`` saves a checked entry into an LLM config file, with the
plugin's optional preferences as comments.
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
from nooa.llm.connect._write import (
    ALIAS_MISSING,
    WriteError,
    alias_target,
    check_entry,
    registry_write_lock,
    render_entry,
    write_entry,
)

__all__ = [
    "ALIAS_MISSING",
    "Check",
    "ConnectPlugin",
    "Endpoint",
    "Finding",
    "ModelFacts",
    "Preference",
    "Question",
    "WriteError",
    "alias_target",
    "check_entry",
    "registry_write_lock",
    "render_entry",
    "write_entry",
]
