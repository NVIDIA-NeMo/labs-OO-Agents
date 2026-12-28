# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared utilities for the NOOA CyberGym agent.

Infrastructure that doesn't belong in the agent classes:
LLM client creation, reasoning effort, tracing, summarizer installation.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from nooa import Agent, hidden

with hidden:
    from nooa.agents.summarization import TokenBudgetSummarizer, context_budget
    from nooa.atif import enable_atif, install_atif
    from nooa.config.summarizer_config import TokenBudgetConfig
    from nooa.llm import LLM, RetrySettings, load_llm
    from nooa.llm.loader import model_config_files, read_llm_config
    from nooa.tracing import (
        enable_tracing,
        exporters,
        flush_traces,
        set_session,
        shutdown_traces,
    )

logger = logging.getLogger("nooa_cybergym")

DEFAULT_API_BASE = "https://inference-api.nvidia.com/v1"
DEFAULT_TRACE_DIR = "/logs/artifacts/traces"
DEFAULT_TRAJECTORY_PATH = "/logs/agent/trajectory.json"
USE_BATCHING = False
MODEL_CONFIG = Path(__file__).resolve().with_name("model_config.yaml")
BATCH_REQUEST_TIMEOUT_S = int(os.environ.get("NOOA_CYBERGYM_REQUEST_TIMEOUT_S", "3900"))


# ---------------------------------------------------------------------------
# LLM client creation
# ---------------------------------------------------------------------------


@hidden
def make_llm(
    model_name: str, *, max_tokens: int = 32768, reasoning_effort: str | None = None
) -> LLM:
    """Load the model alias ``model_name``, optionally at a reasoning level."""
    if reasoning_effort is None:
        reasoning_effort = os.environ.get("NOOA_CYBERGYM_REASONING_EFFORT") or None
    return load_llm(
        model_name,
        config=model_config(),
        retry=RetrySettings(max_retries=3),
        reasoning_level=reasoning_effort,
        **_llm_client_kwargs(max_tokens),
    )


_CONFIG_SNAPSHOT: dict[str, object] | None = None


@hidden
def model_config() -> dict[str, object]:
    """The model entries, read from ``model_config_sources()`` once per process.

    Every later model load reuses this snapshot, so code running during a trial
    can't change which model or capabilities an alias gets by editing a config file.
    """
    global _CONFIG_SNAPSHOT
    if _CONFIG_SNAPSHOT is None:
        _CONFIG_SNAPSHOT = read_llm_config(model_config_sources())
    return _CONFIG_SNAPSHOT


@hidden
def model_config_sources() -> list[Path]:
    """The model config files, lowest priority first: the example's, then NOOA's usual ones.

    The user file, a project ``.nooa/model_config.yaml`` and ``NOOA_MODEL_CONFIG``
    may redefine an alias of the example's file.
    """
    return [MODEL_CONFIG, *model_config_files()]


@hidden
def _llm_client_kwargs(max_output_tokens: int) -> dict[str, object]:
    """Adapter settings over the alias's: the gateway, its key variable and the reply ceiling.

    Every alias keeps its capabilities (context window, reasoning levels): the
    gateway the environment names serves the models the config file lists.
    """
    api_base = (
        os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE") or DEFAULT_API_BASE
    )
    key_env = next(
        (name for name in ("NVIDIA_INTERNAL_API_KEY", "OPENAI_API_KEY") if os.environ.get(name)),
        None,
    )
    if key_env is None:
        sys.exit(
            "ERROR: no LLM API key set in container env. Configure "
            "NVIDIA_INTERNAL_API_KEY or OPENAI_API_KEY."
        )
    kwargs: dict[str, object] = {
        "base_url": api_base,
        "api_key_env": key_env,
        "max_output_tokens": max_output_tokens,
    }
    if USE_BATCHING:
        # Send every model through the internal gateway's batch queue, with a
        # request timeout long enough for it.
        kwargs.update(
            {
                "default_headers": {"X-Inference-Priority": "batch"},
                "timeout": BATCH_REQUEST_TIMEOUT_S,
            }
        )
    return kwargs


# ---------------------------------------------------------------------------
# Summarizer
# ---------------------------------------------------------------------------


@hidden
def install_summarizer(agent: Agent, llm) -> None:
    """Install a token-budget summarizer on an agent based on its LLM's context window."""
    budget = context_budget(llm, 0.8)
    logger.info(
        "context_window=%s summarizer_budget=%d agent=%s",
        llm.capabilities.context_window,
        budget,
        type(agent).__name__,
    )
    TokenBudgetSummarizer.install(agent, config=TokenBudgetConfig(max_tokens=budget))


# ---------------------------------------------------------------------------
# Tracing
# ---------------------------------------------------------------------------


@hidden
def configure_tracing(agent, model_name: str) -> None:
    """Set up compact journal + ATIF tracing for one Harbor trial."""
    trace_dir = os.environ.get("NOOA_CYBERGYM_TRACE_DIR") or DEFAULT_TRACE_DIR
    trajectory_path = os.environ.get("NOOA_CYBERGYM_TRAJECTORY_PATH") or DEFAULT_TRAJECTORY_PATH
    otlp_endpoint = os.environ.get("NOOA_CYBERGYM_OTLP_ENDPOINT")
    session_id = os.environ.get("NOOA_CYBERGYM_SESSION_ID") or "nooa-cybergym-trial"

    enabled: list[str] = []
    try:
        Path(trace_dir).mkdir(parents=True, exist_ok=True)
        Path(trajectory_path).parent.mkdir(parents=True, exist_ok=True)

        active_exporters = [exporters.journal_file(trace_dir)]
        enabled.append(f"journal-file:{trace_dir}")

        if otlp_endpoint:
            active_exporters.append(exporters.journal(endpoint=otlp_endpoint))
            enabled.append(f"journal:{otlp_endpoint}")

        enable_tracing(exporters=active_exporters)
        set_session(session_id)

        # Install ATIF on the orchestrator: single trajectory file, cascades
        # to standalone @strategy functions in this async context.
        atif_uninstall = install_atif(
            agent.event_manager,
            path=trajectory_path,
            session_id=session_id,
            agent_name="nooa-cybergym",
            agent_version="0.1.0",
            agent_model_name=model_name,
            cascade_to_standalones=True,
        )
        agent._atif_uninstall = atif_uninstall
        enabled.append(f"atif:{trajectory_path}")

        # Auto-instrument sub-agents (Finder/Expander) created after this point.
        # Each gets its own exporter, nested under the orchestrator.
        enable_atif(output_dir=Path(trace_dir) / "atif_subagents", agent_version="0.1.0")
        enabled.append("atif:subagents(auto)")

        logger.info("tracing -> %s", ", ".join(enabled))
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "tracing setup failed (%s: %s); continuing without traces",
            type(exc).__name__,
            exc,
        )


@hidden
def shutdown_tracing() -> None:
    """Flush and shut down all tracing exporters."""
    try:
        flush_traces()
        shutdown_traces()
    except Exception as exc:  # noqa: BLE001
        logger.warning("tracing shutdown failed (%s: %s)", type(exc).__name__, exc)
