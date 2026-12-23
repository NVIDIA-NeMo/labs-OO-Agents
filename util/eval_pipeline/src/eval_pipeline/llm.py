# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build ``nooa.llm.LLM``s from the pipeline's model specs.

A ``ModelSpec`` either names a model of the nooa model config
(``config_alias``: an alias of ``model_config.yaml``) or describes one
inline: a LiteLLM model string with its endpoint and key variable, sent
with the ``litellm-chat`` adapter (``litellm-responses`` when
``client_type`` is ``"responses"``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nooa.llm import RetrySettings, load_llm
from nooa.llm.loader import read_llm_config

if TYPE_CHECKING:
    from nooa.llm import LLM

    from .eval_types import ModelSpec


def configured_entries() -> dict[str, Any]:
    """The entries of the nooa model config, keyed by alias."""
    return read_llm_config()


def _extra_body(spec: ModelSpec, no_cache: bool, base: dict[str, Any] | None = None) -> dict:
    extra_body: dict[str, Any] = dict(base or {})
    if spec.max_thinking_tokens:
        extra_body["nvext"] = {"max_thinking_tokens": spec.max_thinking_tokens}
    if no_cache:
        # NVIDIA's inference API caches replies by default, which defeats pass@k.
        extra_body["cache"] = {"no-cache": True}
    return extra_body


def spec_entry(spec: ModelSpec, *, no_cache: bool = False) -> dict[str, Any]:
    """The model config entry an inline ``spec`` describes."""
    responses = spec.client_type == "responses"
    entry: dict[str, Any] = {
        "adapter": "litellm-responses" if responses else "litellm-chat",
        "model": spec.model_name,
        # The old clients set litellm.drop_params process-wide; keep the
        # behavior per model (e.g. settings some routed models don't take).
        "drop_params": True,
        "capabilities": {"tools": True},
    }
    if spec.endpoint:
        entry["api_base"] = spec.endpoint
    if spec.api_key_env:
        entry["api_key_env"] = spec.api_key_env
    if spec.max_tokens:
        entry["max_output_tokens"] = spec.max_tokens
    if spec.temperature is not None:
        entry["temperature"] = spec.temperature
    if spec.top_p is not None:
        entry["top_p"] = spec.top_p
    if spec.reasoning_effort:
        entry["reasoning_level"] = spec.reasoning_effort
        entry["capabilities"]["reasoning_levels"] = [spec.reasoning_effort]
    if extra_body := _extra_body(spec, no_cache):
        entry["extra_body"] = extra_body
    return entry


def llm_from_spec(spec: ModelSpec, *, no_cache: bool | None = None) -> LLM:
    """Load the ``LLM`` for ``spec``; ``no_cache`` (default: ``spec.no_cache``) turns off caching.

    A configured model (``config_alias``) gets the spec's overrides as load
    settings: ``max_tokens`` as the reply ceiling, ``reasoning_effort`` as the
    reasoning level (it must be one of the entry's levels), ``temperature``
    and ``top_p`` as adapter settings, and the NVIDIA ``extra_body`` fields
    merged over the entry's.
    """
    use_no_cache = spec.no_cache if no_cache is None else no_cache
    retry = RetrySettings(max_retries=spec.max_retries) if spec.max_retries is not None else None
    if not spec.config_alias:
        return load_llm(
            spec.id, config={spec.id: spec_entry(spec, no_cache=use_no_cache)}, retry=retry
        )
    entry = configured_entries().get(spec.config_alias) or {}
    settings: dict[str, Any] = {}
    if spec.temperature is not None:
        settings["temperature"] = spec.temperature
    if spec.top_p is not None:
        settings["top_p"] = spec.top_p
    if spec.max_thinking_tokens or use_no_cache:
        settings["extra_body"] = _extra_body(spec, use_no_cache, entry.get("extra_body"))
    return load_llm(
        spec.config_alias,
        max_output_tokens=spec.max_tokens,
        reasoning_level=spec.reasoning_effort,
        retry=retry,
        **settings,
    )
