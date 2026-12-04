# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve the live release-gate models from the supplied gate config.

The gate logic lives in this public repository; the routes it exercises do not.
Each gate case names a family such as ``"openai"`` and resolves the registry
alias ``release-gate-<family>``. The alias, with its model route, endpoint and
credential variable, comes from the ``llm_config.yaml`` file that the release
job supplies through ``NEMO_OO_LLM_CONFIG`` (comma-separated paths; see
docs/model-configuration.md). When no supplied file defines the alias the case
is skipped, which the release runner treats as a failure, so a release can
never be drafted without the gate having actually run.

The registry also loads user and project ``llm_config.yaml`` files. For these
aliases an entry there would silently test a different route, so a gate alias
whose effective registry entry differs from the entry in the
``NEMO_OO_LLM_CONFIG`` file supplied for the gate fails.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import pytest

from nooa.unifiedllm.registry import (
    _load_models_from_yaml,
    get_llm_client,
    get_registry_config,
    resolve_api_key_from_config,
)

ALIAS_PREFIX = "release-gate-"
CONFIG_ENV_VAR = "NEMO_OO_LLM_CONFIG"

# Families run by the release gate. scripts/make_release.py lists the same
# families in PROVIDER_TESTS; tests/test_make_release.py checks they match.
CACHE_RESUME_FAMILIES = ("openai", "anthropic", "gemini")
OPEN_MODEL_FAMILIES = ("deepseek", "kimi", "glm", "qwen")
GATE_FAMILIES = CACHE_RESUME_FAMILIES + OPEN_MODEL_FAMILIES


class GateAliasError(Exception):
    """A gate alias differs from the NEMO_OO_LLM_CONFIG file supplied for the gate."""


def gate_alias(family: str) -> str:
    return f"{ALIAS_PREFIX}{family}"


def _supplied_paths() -> list[Path]:
    """Existing files listed in ``NEMO_OO_LLM_CONFIG``, in priority order."""
    paths = []
    for entry in os.environ.get(CONFIG_ENV_VAR, "").split(","):
        path = Path(entry.strip()).expanduser()
        if entry.strip() and path.is_file():
            paths.append(path)
    return paths


def _supplied_models() -> dict[str, dict]:
    """Merge only the NEMO_OO_LLM_CONFIG files, with the registry's last-wins rules."""
    merged: dict[str, dict] = {}
    for path in _supplied_paths():
        for name, config in _load_models_from_yaml(path).items():
            if isinstance(config, dict):
                merged[name] = config
            else:
                merged.pop(name, None)
    return merged


def gate_config(family: str) -> dict:
    """Effective registry entry for the family's alias; empty when absent."""
    alias = gate_alias(family)
    config = get_registry_config(alias)
    if config and config != _supplied_models().get(alias):
        raise GateAliasError(
            f"registry alias {alias!r} is defined or overridden outside the "
            f"{CONFIG_ENV_VAR} file supplied for the gate (in a user or project "
            "llm_config.yaml); remove that entry so the gate uses the supplied route"
        )
    return config


def _host(config: dict) -> str | None:
    return urlparse(config.get("api_base") or "").hostname


def _entry(family: str) -> dict:
    try:
        config = gate_config(family)
    except GateAliasError as exc:
        pytest.fail(str(exc))
    if not config:
        pytest.skip(
            f"registry alias {gate_alias(family)!r} is not defined; the "
            f"{CONFIG_ENV_VAR} file supplied for the gate provides the release-gate routes"
        )
    return config


def gate_host(family: str) -> str:
    """Hostname of the family's endpoint, for request-capture hooks."""
    host = _host(_entry(family))
    if not host:
        pytest.fail(
            f"registry alias {gate_alias(family)!r} has no api_base; the gate "
            "needs the endpoint host to capture its requests"
        )
    return host


def gate_client(family: str, **overrides):
    """Build the family's client from its registry alias plus test-owned settings.

    Route, endpoint and credential come from the alias. Request settings that
    define the test's behaviour (API style, limits, retries, cache policy,
    reasoning options) stay in the test so the private entry never changes what
    the public gate asserts.
    """
    _entry(family)
    return get_llm_client(gate_alias(family), **overrides)


def gate_problems(families: tuple[str, ...] = GATE_FAMILIES) -> list[str]:
    """Setup problems that would fail the gate, found without any provider call.

    The release runner calls this (via ``python -m``) before building, so a
    missing gate config, a shadowed alias or an unset credential variable
    fails in seconds rather than after the build and smoke steps.
    """
    problems = []
    for family in families:
        alias = gate_alias(family)
        try:
            config = gate_config(family)
        except GateAliasError as exc:
            problems.append(str(exc))
            continue
        if not config:
            problems.append(f"registry alias {alias!r} is not defined in {CONFIG_ENV_VAR}")
            continue
        if not _host(config):
            problems.append(f"registry alias {alias!r} has no api_base")
        key_env = config.get("api_key_env")
        if key_env and resolve_api_key_from_config(alias, config) is None:
            problems.append(f"registry alias {alias!r}: credential variable {key_env} is not set")
    return problems


if __name__ == "__main__":
    found = gate_problems()
    for problem in found:
        print(problem, file=sys.stderr)
    sys.exit(1 if found else 0)
