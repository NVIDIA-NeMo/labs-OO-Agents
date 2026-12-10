# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the plugins of the two LiteLLM adapters share: the model string and the settings.

LiteLLM routes on a provider prefix in the model string (``gemini/...``,
``anthropic/...``, ``openai/...``) and on the provider's own credentials,
not on an address. The plugins therefore ask for the model string, with a
guess as the default:

- a provider preset LiteLLM routes itself (``openai``, ``anthropic``,
  ``google``, ``openrouter``, ``nvidia``) gets its prefix in front of the
  model id, and no ``api_base`` (LiteLLM knows the provider's address;
  the preset's address may be another API of the provider, such as
  Gemini's OpenAI-compatible one);
- any other address (a gateway, a local server, the NVIDIA Inference Hub)
  is OpenAI-compatible: ``openai/`` and the model id, with the address as
  ``api_base``;
- with no address and no preset, a model id that already starts with a
  LiteLLM provider is kept as it is.

Facts LiteLLM's packaged model table has (``litellm.get_model_info``:
context window and reply limit) fill in what the endpoint's metadata
didn't say; reading it sends nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from nooa.llm.connect._types import Check, Endpoint, Finding, Question
from nooa.llm.connect.plugins import _common
from nooa.llm.errors import ConfigError, ModelError

__all__ = ["PREFIXES", "failure", "known_capabilities", "model_string", "questions", "settings"]

PREFIXES: Mapping[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "google": "gemini",
    "openrouter": "openrouter",
    "nvidia": "nvidia_nim",
}
"""The LiteLLM provider prefix of each provider preset LiteLLM routes on its own."""


def _routed(endpoint: Endpoint) -> bool:
    """Whether LiteLLM routes this endpoint by a preset's prefix (and no ``api_base``)."""
    return endpoint.provider in PREFIXES


def _providers() -> set[str]:
    import litellm

    return {str(getattr(name, "value", name)) for name in litellm.provider_list}


def model_string(endpoint: Endpoint) -> str:
    """The guess for the LiteLLM model string (see the module docstring)."""
    model = endpoint.model
    if _routed(endpoint):
        prefix = PREFIXES[endpoint.provider or ""]
        return model if model.startswith(f"{prefix}/") else f"{prefix}/{model}"
    if endpoint.base_url:
        return model if model.startswith("openai/") else f"openai/{model}"
    return model


def questions(endpoint: Endpoint, ceiling: str) -> list[Question]:
    """The model string, the reply ceiling (``ceiling`` names its setting) and ``litellm_params``."""
    return [
        Question(
            "model",
            "LiteLLM model string with its provider prefix (such as gemini/gemini-2.5-pro)",
            default=model_string(endpoint),
        ),
        Question(ceiling, "Reply ceiling in tokens (empty: the provider's default)", default=None),
        Question(
            "litellm_params",
            "Extra LiteLLM arguments (such as vertex_project, aws_region_name); empty: none",
            default=None,
        ),
    ]


def settings(endpoint: Endpoint, answers: Mapping[str, Any]) -> dict[str, Any]:
    """``model`` (the answer, else the guess), ``api_base``, ``api_key_env`` and the answers.

    ``api_key_env`` is always written: ``None`` leaves the key to LiteLLM's
    own lookup of the provider's variable. Empty ``litellm_params`` is left
    out.
    """
    given = {key: value for key, value in answers.items() if value not in (None, {})}
    result: dict[str, Any] = {"model": given.pop("model", None) or model_string(endpoint)}
    if endpoint.base_url and not _routed(endpoint):
        result["api_base"] = endpoint.base_url
    result["api_key_env"] = endpoint.api_key_env
    result.update(given)
    return result


def known_capabilities(endpoint: Endpoint, model: str | None = None) -> dict[str, Any]:
    """The metadata's limits, else those in LiteLLM's model table for ``model``.

    ``model`` is the entry's LiteLLM model string (the user's answer); the
    guess from the endpoint is used when it is not given.
    """
    known = _common.known_from_metadata(endpoint.metadata)
    if "context_window" in known and "max_output_tokens" in known:
        return known
    try:
        import litellm

        info = litellm.get_model_info(model or model_string(endpoint))
    except Exception:  # not in the table: LiteLLM raises a plain Exception
        return known
    for key, field in (
        ("context_window", "max_input_tokens"),
        ("max_output_tokens", "max_output_tokens"),
    ):
        value = info.get(field)
        if (
            key not in known
            and isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
        ):
            known[key] = value
    return known


def failure(check: Check, exc: ModelError) -> Finding | None:
    """A reasoning level LiteLLM won't send for the model is ``failed``, with how to force it.

    LiteLLM raises ``UnsupportedParamsError`` (a ``ConfigError``) before
    sending when its table says the model has no ``reasoning_effort``; for
    a gateway's own models the table may not know better.
    """
    if (
        isinstance(exc, ConfigError)
        and check.name.startswith("reasoning:")
        and "reasoning_effort" in exc.message
    ):
        return Finding(
            "failed",
            detail="LiteLLM does not send reasoning_effort for this model; if the endpoint "
            "takes it, add litellm_params: {allowed_openai_params: [reasoning_effort]} "
            "and run the checks again",
        )
    return None
