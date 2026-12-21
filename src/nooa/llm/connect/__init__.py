# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Connect on the ``nooa.llm`` adapters: library code, no prompts and no printing.

Connect sets up one model entry in two steps: it finds the adapter whose
API the endpoint speaks (``find_adapters``: the native adapters first,
the LiteLLM adapters only as a fallback when none of them works), then
runs that adapter's checks through the adapter itself (``plan`` builds
them). Each adapter has one Connect plugin (``ConnectPlugin``),
which the adapter table names (``nooa.llm.registry.load_connect_plugin``);
LLM adapters and decision adapters have the same plugin interface. Adding a
provider means adding an adapter and its plugin.

``run_checks`` sends a plugin's checks through ``load_llm`` and the real
adapter (``load_decision_model`` for decision adapters) and yields a
``CheckResult`` per check; ``save_checks`` keeps the record.
``secret_values`` names what Connect hides from every text it shows or
keeps: the values of the variables the ``*_env`` settings name and the
credential headers of the ``*headers`` settings; ``scrub`` takes them out
of JSON data.
``write_entry`` saves a checked entry into an LLM config file, with the
plugin's optional preferences as comments.

Before any check, ``discover`` reads an endpoint's model listing,
``server_details`` the facts published about one model, and
``model_facts`` turns them into the ``ModelFacts`` a plugin reads; all of
them send GETs only. ``PROVIDERS`` holds the presets for well-known
providers, each naming the adapter to try first. ``media_fixture`` builds
the small attachments of the media checks. ``merge_findings`` builds the
entry from the checks that passed. The built-in adapters' plugins are in
``nooa.llm.connect.plugins``.
"""

from nooa.llm.connect._find import (
    AdapterSearch,
    Detection,
    Plan,
    adapter_order,
    find_adapters,
    plan,
)
from nooa.llm.connect._fixtures import media_fixture
from nooa.llm.connect._merge import merge_findings
from nooa.llm.connect._metadata import (
    PROVIDERS,
    Discovery,
    DiscoveryError,
    catalogue,
    discover,
    match_models,
    model_facts,
    normalize_endpoint,
    scrub,
    server_details,
)
from nooa.llm.connect._records import CheckResult, check_record, save_checks
from nooa.llm.connect._runner import default_failure, run_checks
from nooa.llm.connect._secrets import secret_values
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
    "PROVIDERS",
    "AdapterSearch",
    "Check",
    "CheckResult",
    "ConnectPlugin",
    "Detection",
    "Discovery",
    "DiscoveryError",
    "Endpoint",
    "Finding",
    "ModelFacts",
    "Plan",
    "Preference",
    "Question",
    "WriteError",
    "adapter_order",
    "alias_target",
    "catalogue",
    "check_entry",
    "check_record",
    "default_failure",
    "discover",
    "find_adapters",
    "match_models",
    "media_fixture",
    "merge_findings",
    "model_facts",
    "normalize_endpoint",
    "plan",
    "registry_write_lock",
    "render_entry",
    "run_checks",
    "save_checks",
    "scrub",
    "secret_values",
    "server_details",
    "write_entry",
]
