# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""YAML-based model registry for UnifiedLLM.

The registry is a *thin* layer on top of litellm. Most users do not need it:
litellm already knows how to route every common public model (OpenAI, Anthropic,
Google, Azure, etc.) via its built-in model database. Pass the model name
directly to ``get_llm_client()`` and litellm handles the rest.

The registry is useful for *custom* models — models behind a proxy/gateway,
models with non-standard API keys, or convenience aliases for a team.
Define them in YAML and point the framework at them.

Discovery is *not* done here. ``unifiedllm`` is intentionally ignorant of
project filesystem conventions; the framework helper
:func:`nooa.llm_config.llm_config_chain` returns the YAML files
to load (user, project and ``NEMO_OO_LLM_CONFIG`` files).
The registry exposes:

- :func:`reload_registry` — load the registry from explicit paths.
- :func:`ensure_loaded` — idempotently auto-load via the framework helper.
  Called automatically on the first :func:`get_llm_client` call.
- :func:`resolve_api_key_from_config` — public helper for resolving
  ``api_key_env`` → env var value, with a WARN when the named env var
  is unset. Used by callers outside the registry (NAT plugin, viewer).

YAML schema::

    models:
      my-alias:
        model_name: openai/my-org/my-model   # exact litellm routing string
        api_base: https://my-gateway.example.com/v1
        api_key_env: MY_API_KEY
        context_window: 128000               # optional
        temperature: 0.0                     # optional
        top_p: 1.0                           # optional
        max_tokens: 4096                     # optional
        drop_params: true                    # optional, defaults to true
        store: false                         # optional Responses API control
        include:                             # optional Responses API output fields
          - reasoning.encrypted_content
        cache_breakpoint: openai             # optional: openai or anthropic wire mapping

      decisions:
        model_name: typesafe/jev-1.13         # exact decision model ID
        client_type: decision
        api_style: systemone                 # or openai for OpenAI's /v1/decisions
        endpoint: https://openrouter.ai/api/alpha/decisions
        api_key_env: OPENROUTER_API_KEY

Set a model to ``null`` in a later layer to remove it.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import yaml

from .capability_settings import CAPABILITY_KEYS

if TYPE_CHECKING:
    from nooa.decisions import UnifiedDecisionModel
    from nooa.unifiedllm import UnifiedLLM

logger = logging.getLogger(__name__)
# Aliases already warned about a missing media_inputs setting (warn once each).
_warned_text_only: set[str] = set()
# Aliases already warned that an override dropped their route settings.
_warned_route_override: set[str] = set()

# Serializes the (_loaded, MODELS) check-and-mutate so concurrent
# ensure_loaded() / reload_registry() calls — possible when async agent
# tool calls fire in parallel before bootstrap finishes — cannot
# observe MODELS in a half-cleared state or both run the discovery.
# Reentrant because reload_registry() is called from inside
# ensure_loaded() while the lock is held.
_registry_lock = threading.RLock()

# NVIDIA_INTERNAL_API_KEY was renamed to NVIDIA_INFERENCE_API_KEY (the
# inference.nvidia.com endpoint is public, not internal). Config files may
# declare either name; whichever is declared, the other is accepted as a
# fallback so existing environments and older YAMLs keep working.
_NVIDIA_KEY_SYNONYMS = {
    "NVIDIA_INFERENCE_API_KEY": "NVIDIA_INTERNAL_API_KEY",
    "NVIDIA_INTERNAL_API_KEY": "NVIDIA_INFERENCE_API_KEY",
}
_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _lookup_api_key_env(
    config: Mapping[str, Any], *, allowed_env_vars: Collection[str] | None = None
) -> tuple[str | None, str | None]:
    """Return ``(key, problem)`` for the ``api_key_env`` of ``config``, without logging.

    ``key`` is the value of the named env var (or its NVIDIA synonym); an empty
    value counts as unset. ``problem`` is None on success or when ``api_key_env``
    is not set, else one of ``"type"``, ``"name"``, ``"not_allowed"`` and
    ``"unset"``; ``key`` is then None. Never raises for malformed values.
    """
    api_key_env = config.get("api_key_env")
    if not api_key_env:
        return None, None
    # Defend against malformed YAML where api_key_env was written as a
    # number, list, etc. — os.getenv would raise TypeError.
    if not isinstance(api_key_env, str):
        return None, "type"
    if not _ENV_VAR_NAME_RE.fullmatch(api_key_env):
        return None, "name"
    if allowed_env_vars is not None and api_key_env not in allowed_env_vars:
        return None, "not_allowed"
    api_key = os.getenv(api_key_env)
    if api_key:
        return api_key, None
    synonym = _NVIDIA_KEY_SYNONYMS.get(api_key_env)
    if synonym:
        api_key = os.getenv(synonym)
        if api_key:
            return api_key, None
    return None, "unset"


def resolve_api_key_from_config(
    model_name: str,
    config: Mapping[str, Any],
    *,
    allowed_env_vars: Collection[str] | None = None,
) -> str | None:
    """Read the api_key_env-named env var declared by a registry config.

    Returns the env var's value on success, or ``None`` if ``api_key_env``
    isn't set in ``config``. **Logs a WARN if ``api_key_env`` is set but
    the named env var is unset or empty** — callers should propagate the
    ``None`` so litellm can fall back to its own defaults, but the user
    sees a visible signal that their config promised an env var that
    doesn't exist.

    Shared helper for callers outside the registry (NAT plugin, viewer
    routes) that need the same resolution + diagnostic semantics.

    ``allowed_env_vars`` is a defense-in-depth boundary for callers handling
    partially untrusted config. When supplied, only those exact env-var names
    may be resolved.
    """
    api_key, problem = _lookup_api_key_env(config, allowed_env_vars=allowed_env_vars)
    if problem is None:
        return api_key
    api_key_env = config.get("api_key_env")
    if problem == "type":
        logger.warning(
            "Model %r has invalid api_key_env %r: expected a string env var name, got %s.",
            model_name,
            api_key_env,
            type(api_key_env).__name__,
        )
    elif problem == "name":
        logger.warning(
            "Model %r has invalid api_key_env %r: expected a shell-style env var name.",
            model_name,
            api_key_env,
        )
    elif problem == "not_allowed":
        logger.warning(
            "Model %r requested api_key_env %r, which is not in the caller's allowed env-var set.",
            model_name,
            api_key_env,
        )
    else:
        logger.warning(
            "Model %r is configured to read its API key from env var %r, but "
            "that variable is unset or empty. Falling back to litellm defaults "
            "(which may use OPENAI_API_KEY).",
            model_name,
            api_key_env,
        )
    return None


def _load_models_from_yaml(path: Path) -> dict[str, dict[str, Any] | None]:
    """Load the 'models' section from a YAML config file."""
    try:
        data = yaml.safe_load(path.read_text())
    except Exception:
        logger.exception("Failed to load config file: %s", path)
        return {}

    if not isinstance(data, dict):
        return {}

    models = data.get("models")
    if models is None:
        return {}
    if not isinstance(models, dict):
        logger.warning("'models' key is not a mapping in: %s", path)
        return {}

    return models


# MODELS is the merged view of all YAML config layers configured by the
# framework (see :func:`reload_registry` / :func:`ensure_loaded`).
# Consumers:
#   - get_llm_client() — looks up config when you pass a registered alias
#   - TUI /model and /models commands — list and autocomplete aliases
#   - External tools (eval_pipeline, nat plugin) — resolve alias → endpoint/key
#
# Starts empty. The first get_llm_client() call triggers ensure_loaded(),
# which auto-discovers via nooa.llm_config.llm_config_chain. The
# framework (TUI bootstrap) can call reload_registry() explicitly during
# startup. reload_registry() updates this dict in-place so existing
# references stay live.
# NOTE: entries are raw dicts so litellm can receive arbitrary passthrough
# kwargs and external readers (nat plugin, eval_pipeline, viewer) keep working.
# The typed boundary is ``nooa.config.ModelConfig`` /
# ``get_model_config()``. Long term this should become
# ``dict[str, ModelConfig]`` once those readers are migrated.
MODELS: dict[str, dict[str, Any]] = {}

# Set to True once reload_registry has run (with or without paths) so
# subsequent ensure_loaded() calls are no-ops.
_loaded = False


def load_model_entries(*paths: Path) -> dict[str, dict[str, Any]]:
    """Read whole-alias layers without mutating the global registry."""
    fresh: dict[str, dict[str, Any]] = {}
    for path in paths:
        logger.debug("Loading LLM registry config from: %s", path)
        for name, cfg in _load_models_from_yaml(path).items():
            if cfg is None:
                fresh.pop(name, None)
            elif isinstance(cfg, dict):
                fresh[name] = cfg
            else:
                logger.warning(
                    "Ignoring model %r in %s: expected mapping or null, got %s",
                    name,
                    path,
                    type(cfg).__name__,
                )
                fresh.pop(name, None)

    return fresh


def reload_registry(*paths: Path) -> dict[str, dict[str, Any]]:
    """Reload ``MODELS`` from YAML files, last-wins.

    With explicit ``paths``: load only those files. This is the
    framework-driven path (e.g. TUI bootstrap does
    ``reload_registry(*llm_config_chain())``).

    With no arguments: **re-discover via**
    :func:`nooa.llm_config.llm_config_chain` and load.
    Matches the pre-refactor behavior — callers can edit
    ``llm_config.yaml`` or change ``NEMO_OO_LLM_CONFIG`` and call
    ``reload_registry()`` to pick the changes up. To truly clear the
    registry, use ``MODELS.clear()`` directly or pass paths that
    don't exist.

    Marks the registry as explicitly loaded — subsequent
    :func:`get_llm_client` calls will *not* trigger auto-discovery.
    ``MODELS`` is updated in place so existing references stay live.

    Thread-safe: the ``MODELS.clear()`` / ``MODELS.update()`` mutation
    is serialized with :func:`ensure_loaded` so concurrent callers
    cannot observe an empty registry between the two steps.
    """
    global _loaded

    if not paths:
        # Imported lazily so the unifiedllm package doesn't pull in
        # nooa.llm_config / paths at module-load time.
        from nooa.llm_config import llm_config_chain

        paths = tuple(llm_config_chain())

    fresh = load_model_entries(*paths)

    with _registry_lock:
        MODELS.clear()
        MODELS.update(fresh)
        _loaded = True
    return MODELS


def ensure_loaded() -> None:
    """Idempotently populate ``MODELS`` via the framework's config chain.

    Called automatically from :func:`get_llm_client` so standalone
    scripts and benchmark runners (no TUI bootstrap) populate the
    registry without ceremony. Call explicitly from other entry points
    that read ``MODELS`` directly before any :func:`get_llm_client`
    call (e.g. the ``nat`` plugin).

    Once :func:`reload_registry` has been called (with or without
    paths), this is a no-op — explicit reloads win over
    auto-discovery. To force a refresh use ``reload_registry()``
    directly.

    Thread-safe: the check-and-load is serialized so two concurrent
    callers cannot both trigger discovery (and clobber each other's
    in-place mutation of ``MODELS``).
    """
    # The check + load must be atomic w.r.t. other callers; otherwise a
    # second thread can pass the ``if _loaded`` guard while the first is
    # still inside reload_registry(). RLock allows reload_registry() to
    # re-acquire the lock from within the same thread.
    with _registry_lock:
        if _loaded:
            return
        reload_registry()


def get_registry_config(name: str) -> dict[str, Any]:
    """Return a defensive snapshot of the raw registry config for *name*.

    Public accessor over the raw ``MODELS`` dict for external readers (the
    ``nat`` plugin, ``eval_pipeline``, viewer) that need the untyped
    passthrough dict without importing the module-private ``MODELS`` /
    ``_registry_lock``. Prefer :func:`nooa.config.get_model_config`
    when a typed :class:`~nooa.config.ModelConfig` is enough.

    Triggers :func:`ensure_loaded` first so standalone processes (no TUI
    bootstrap) still see registered aliases, then copies the entry under
    the registry lock so a concurrent :func:`reload_registry` — which does
    ``MODELS.clear()`` then ``update()`` — can never expose a half-cleared
    dict. Returns an empty dict when *name* is not registered.
    """
    ensure_loaded()
    with _registry_lock:
        return dict(MODELS.get(name, {}))


def get_llm_client(name: str, *, client_type: str | None = None, **overrides) -> UnifiedLLM:
    """Create an LLM client, optionally using registry config.

    If ``name`` is a registry key, its config (model_name, endpoint, API key,
    defaults) is applied. Otherwise ``name`` is passed directly to litellm,
    which handles routing for every common public provider.

    Triggers :func:`ensure_loaded` on the first call so the registry
    auto-populates from
    :func:`nooa.llm_config.llm_config_chain` if the framework
    hasn't already called :func:`reload_registry`.

    Client class selection (first wins):
    1. Explicit ``client_type`` parameter
    2. ``client_type`` field in registry YAML
    3. Default: ``"completion"``

    Args:
        name: Registry key or a litellm-supported model string.
        client_type: ``"completion"`` or ``"responses"``. Overrides YAML config.
        **overrides: Override any parameter (max_tokens, temperature, etc.)

    Returns:
        Configured UnifiedLLM instance (CompletionClient or ResponsesClient).

    Example::

        # Pass-through to litellm (no registry entry needed)
        llm = get_llm_client("gpt-4o-mini")
        llm = get_llm_client("claude-sonnet-4-5-20250514")

        # Custom alias from llm_config.yaml
        llm = get_llm_client("my-internal-model", max_tokens=1000)

        # Responses API model (client_type: responses in YAML)
        llm = get_llm_client("gpt-5.3-codex")

        # Responses API without YAML — pass client_type directly
        llm = get_llm_client("openai/gpt-5.3-codex", client_type="responses")
    """
    ensure_loaded()

    # Snapshot the alias's config under the lock so a concurrent
    # reload_registry() — which does MODELS.clear() then update() —
    # can't make us observe an empty dict mid-mutation. The lock is
    # held only for the lookup; CompletionClient construction
    # happens after release.
    with _registry_lock:
        config = dict(MODELS.get(name, {}))

    selected_client_type = client_type or config.get("client_type", "completion")
    if selected_client_type == "decision":
        raise TypeError(
            f"Model alias {name!r} has client_type='decision' and cannot be used as an LLM. "
            "Pass it through decision_model= or call get_decision_model()."
        )
    client = client_from_config(name, config, client_type=client_type, **overrides)
    if not callable(getattr(client, "acall", None)):
        raise TypeError(
            f"Model alias {name!r} has client_type='decision' and cannot be used as an LLM. "
            "Pass it through decision_model= or call get_decision_model()."
        )
    return cast("UnifiedLLM", client)


# Adapters supported by the public loader.
SUPPORTED_ADAPTERS = ("litellm", "openai-chat", "openai-responses", "anthropic-messages")


def load_llm(name, *, require=None, on_unsupported_media="note", **overrides):
    """Load a public LLM with immutable settings, without provider I/O.

    A new route requires an adapter in its entry or an explicit adapter keyword.
    Sampling, reasoning_level, max_output_tokens and timeout belong here, not
    on LLMRequest. Omitted settings inherit registry defaults; explicit None
    clears them. Explicit same-route loads share leased pools, facts and EMA.
    get_llm_client/client_from_config remain the legacy compatibility factories.
    A loader-owned built-in LLM can be passed instead of an alias to derive only
    settings with a new independent lease, preserving pinned route, facts, EMA,
    retry and media policy. Closed/direct/custom views and identity overrides are
    rejected; use a fresh alias/config load to select a route. Optional require
    is checked once here, not on send. This does not migrate any runtime factory.
    """
    from .adapters._loader import _derive_loaded
    from .adapters._snapshots import snapshot_options
    from .llm import LLM
    from .requirements import _normalize_require

    required = _normalize_require(require)
    if isinstance(name, LLM):
        if on_unsupported_media != "note":
            from .errors import FailureKind, LLMFailure

            raise LLMFailure(FailureKind.CONFIG, "Settings derivation preserves media policy")
        return _derive_loaded(name, required, overrides)
    _validate_load_name(name)
    ensure_loaded()
    with _registry_lock:
        config = snapshot_options(MODELS.get(name, {}))
    return _load_llm_entry(name, config, required, on_unsupported_media, overrides)


def _validate_load_name(name):
    from .errors import FailureKind, LLMFailure

    if type(name) is not str or not name:
        raise LLMFailure(FailureKind.CONFIG, "LLM load requires an alias or built-in loaded view")


def load_llm_from_config(name, config, *, require=None, on_unsupported_media="note", **overrides):
    """Load a defensive snapshot of a supplied entry, without registry mutation.

    Exactly the alias loader's precedence/selection core; legacy unsaved-client
    construction remains unchanged. No registry read or reload is performed.
    """
    from collections.abc import Mapping

    from .adapters._snapshots import snapshot_options
    from .errors import FailureKind, LLMFailure
    from .requirements import _normalize_require

    required = _normalize_require(require)
    _validate_load_name(name)
    if not isinstance(config, Mapping):
        raise LLMFailure(FailureKind.CONFIG, "Supplied model entry must be a mapping")
    return _load_llm_entry(
        name, snapshot_options(dict(config)), required, on_unsupported_media, overrides
    )


def _load_llm_entry(name, config, require, on_unsupported_media, overrides):
    from .adapters._binding import _UNSET
    from .adapters._loader import _load_public

    overrides = {key: value for key, value in overrides.items() if value is not _UNSET}
    client_type = overrides.pop("client_type", None)
    if (client_type or config.get("client_type", "completion")) == "decision":
        raise TypeError("Decision aliases cannot be used as an LLM; use get_decision_model")
    has_adapter_override = "adapter" in overrides
    adapter = overrides.pop("adapter", config.get("adapter"))
    if adapter is None or adapter == "":
        raise ValueError(
            f"Model alias {name!r} requires an explicit adapter. "
            "Set adapter: litellm in the model entry to keep using LiteLLM, "
            "or pass adapter= when loading the model."
        )
    if adapter not in SUPPORTED_ADAPTERS:
        raise ValueError(
            f"Model alias {name!r} has unsupported adapter {adapter!r}; "
            f"supported: {', '.join(SUPPORTED_ADAPTERS)}"
        )
    if adapter != "litellm":
        from .adapters._native_loader import _load_native

        if client_type is not None:
            overrides["client_type"] = client_type
        if has_adapter_override:
            # Preserve the declared family for route fact invalidation.
            overrides["adapter"] = adapter
        return _load_native(name, config, adapter, on_unsupported_media, overrides, require)
    params, config, selected = _resolve_client_config(
        name, config, client_type=client_type, **overrides
    )
    from .limits import REPLY_CAP_KEYS
    from .reasoning import _replace_reply_cap

    supplied = {key: value for key, value in overrides.items() if value is not _UNSET}
    _replace_reply_cap(params, supplied)
    for key in REPLY_CAP_KEYS & supplied.keys():
        params[key] = supplied[key]
    extra = supplied.get("extra_body")
    if isinstance(extra, dict) and REPLY_CAP_KEYS & extra.keys():
        params.setdefault("extra_body", {}).update(
            {key: extra[key] for key in REPLY_CAP_KEYS & extra.keys()}
        )
    return _load_public(name, params, config, selected, on_unsupported_media, supplied, require)


def get_decision_model(name: str, **overrides) -> UnifiedDecisionModel:
    """Create a decision model from a configured registry alias.

    Decision aliases must be declared explicitly with ``client_type: decision``;
    unlike chat model names they are not passed through to LiteLLM when absent.
    """
    ensure_loaded()
    with _registry_lock:
        config = dict(MODELS.get(name, {}))
    if not config:
        raise KeyError(f"No decision model alias {name!r} is configured")
    if config.get("client_type", "completion") != "decision":
        raise TypeError(
            f"Model alias {name!r} has client_type={config.get('client_type', 'completion')!r}, "
            "not 'decision'."
        )
    client = client_from_config(name, config, **overrides)
    if not callable(getattr(client, "adecide", None)):
        raise TypeError(
            f"Model alias {name!r} has client_type={config.get('client_type', 'completion')!r}, "
            "not 'decision'."
        )
    return cast("UnifiedDecisionModel", client)


def client_from_config(
    name: str, config: dict[str, Any], *, client_type: str | None = None, **overrides
) -> UnifiedLLM | UnifiedDecisionModel:
    """Build a legacy client from an unsaved entry (Connect/runtime compatibility)."""
    resolved = _resolve_client_config(name, config, client_type=client_type, **overrides)
    if not isinstance(resolved, tuple):
        return resolved  # Decision compatibility path.
    params, config, selected = resolved
    return _construct_llm_client(params, config, selected)


def _construct_llm_client(params, config, selected_client_type):
    from nooa.unifiedllm import CompletionClient, ResponsesClient

    client = (
        ResponsesClient(**params)
        if selected_client_type == "responses"
        else CompletionClient(**params)
    )
    client._registry_config = config
    client._registry_context_route = (client.model, dict(client.config), selected_client_type)
    return client


_LITELLM_ENTRY_SETTINGS = (
    "temperature",
    "top_p",
    "timeout",
    "chat_template_kwargs",
    "base_url",
    "custom_llm_provider",
    "max_tokens",
    "max_output_tokens",
    "max_completion_tokens",
    "reasoning",
    "thinking",
    "reasoning_effort",
    "reasoning_levels",
    "reasoning_default",
    "reasoning_level",
    "allowed_openai_params",
    "additional_drop_params",
    "extra_body",
    "store",
    "include",
    "cache_breakpoint",
    "structured_output_mode",
    "output_config",
    "media_inputs",
    "media_capabilities",
    *CAPABILITY_KEYS,
)
# Connect keeps diagnostics and interface metadata alongside model settings.
_CONNECT_ENTRY_METADATA = {"api_style", "transport", "checks", "provenance", "replay_vendor"}
_REGISTRY_ENTRY_KEYS = {"adapter", "api_key_env", "client_type", "model_name", "retry_config"}
_DECISION_ROUTE_SETTINGS = (
    "media_inputs",
    "media_capabilities",
    "decision_image_transport",
    "typesafe_danger_zone_images",
)
_DECISION_ENTRY_KEYS = (
    _REGISTRY_ENTRY_KEYS
    | _CONNECT_ENTRY_METADATA
    | set(_DECISION_ROUTE_SETTINGS)
    | {"endpoint", "structured_output_mode", "timeout"}
)
_LITELLM_ENTRY_KEYS = (
    _REGISTRY_ENTRY_KEYS
    | _CONNECT_ENTRY_METADATA
    | set(_LITELLM_ENTRY_SETTINGS)
    | {"api_base", "context_window", "drop_params"}
)


def _warn_ignored_entry_keys(name: str, config: dict[str, Any], recognized: set[str]) -> None:
    ignored = config.keys() - recognized
    if ignored:
        keys = sorted(repr(key) if isinstance(key, str) else "<non-string key>" for key in ignored)
        hint = (
            " Use adapter: openai-chat, openai-responses, or anthropic-messages "
            "with load_llm() to select a native SDK."
            if "direct" in ignored
            else ""
        )
        logger.warning("Model %r ignores unknown config keys: %s.%s", name, ", ".join(keys), hint)


def _resolve_client_config(
    name: str, config: dict[str, Any], *, client_type: str | None = None, **overrides
) -> UnifiedLLM | UnifiedDecisionModel:
    """Build a client from a registry entry without registering or saving it.

    Model lookup and onboarding share this construction path so a checked
    entry has the same defaults and routing when an agent loads it later.
    """
    from nooa.unifiedllm import RetryConfig

    config = dict(config)

    if config:
        model = config.get("model_name", name)
        logger.info(
            "LLM registry hit for %r → model=%r, api_base=%r", name, model, config.get("api_base")
        )
    else:
        model = name
        logger.debug("LLM registry miss for %r — passing through to litellm", name)

    selected_client_type = client_type or config.get("client_type", "completion")
    if selected_client_type == "decision":
        from nooa.decisions import DecisionClient

        _warn_ignored_entry_keys(name, config, _DECISION_ENTRY_KEYS)
        if (
            overrides.get("structured_output_mode", config.get("structured_output_mode"))
            is not None
        ):
            raise ValueError("Decision routes do not support structured_output_mode")
        overrides.pop("structured_output_mode", None)

        endpoint = overrides.pop("endpoint", config.get("endpoint"))
        if not endpoint:
            raise ValueError(f"Decision model alias {name!r} requires an endpoint")
        params: dict[str, Any] = {"model": model, "endpoint": endpoint}
        if "api_style" in config and "api_style" not in overrides:
            params["api_style"] = config["api_style"]
        # media_inputs, media_capabilities and the image transport settings describe this model
        # entry's endpoint. When the overrides send the call to a different
        # model, endpoint, API style, client or client type, they are dropped.
        route_changed = (
            overrides.get("model", model) != model
            or endpoint != config.get("endpoint")
            or (
                "api_style" in overrides
                and overrides["api_style"] != config.get("api_style", "systemone")
            )
            or overrides.get("client") is not None
            or (
                "decision_image_transport" in overrides
                and overrides["decision_image_transport"]
                != config.get("decision_image_transport", "json")
            )
            or (
                "typesafe_danger_zone_images" in overrides
                and overrides["typesafe_danger_zone_images"]
                != config.get("typesafe_danger_zone_images", False)
            )
            or (client_type is not None and client_type != config.get("client_type", "completion"))
        )
        for key in _DECISION_ROUTE_SETTINGS:
            if not route_changed and key in config and key not in overrides:
                params[key] = config[key]
        if "api_key" not in overrides:
            api_key = resolve_api_key_from_config(name, config)
            if api_key is not None:
                params["api_key"] = api_key
        if "timeout" in config and "timeout" not in overrides:
            params["timeout"] = config["timeout"]
        if "retry_config" in config and "retry_config" not in overrides:
            retry_config = config["retry_config"]
            if retry_config is False or retry_config is None:
                params["retry_config"] = RetryConfig(max_retries=0, rate_limit_extra_retries=0)
            elif isinstance(retry_config, dict):
                params["retry_config"] = RetryConfig(**retry_config)
            else:
                raise TypeError(
                    f"Decision model alias {name!r} retry_config must be a mapping, false, or null"
                )
        params.update(overrides)
        client = DecisionClient(**params)
        client._registry_config = config  # type: ignore[attr-defined]
        return client

    if selected_client_type not in {"completion", "responses"}:
        raise ValueError(
            f"Model alias {name!r} has unsupported client_type {selected_client_type!r}"
        )

    _warn_ignored_entry_keys(name, config, _LITELLM_ENTRY_KEYS)
    params = {
        "model": model,
        "drop_params": config.get("drop_params", True),
    }

    # api_base and base_url are two spellings of the same endpoint. An override
    # of None counts as no override: clearing the configured endpoint would send
    # requests and credentials to the provider's default endpoint. An empty or
    # whitespace-only string counts as None too. Any other override of either
    # spelling replaces every spelling the entry configures (set below), so the
    # owned SDK client never binds the old endpoint.
    from nooa.unifiedllm.route_identity import no_endpoint_override

    overrides = {
        key: value
        for key, value in overrides.items()
        if not (key in ("api_base", "base_url") and no_endpoint_override(value))
    }
    endpoint_override = next(
        (overrides[key] for key in ("api_base", "base_url") if key in overrides), None
    )
    if endpoint_override is None and (api_base := config.get("api_base")):
        params["api_base"] = api_base

    # Only resolve the registry's api_key_env when the caller hasn't
    # supplied an explicit api_key — otherwise resolve_api_key_from_config
    # would emit a misleading "env var unset" warning for credentials
    # the user is already passing in directly.
    if (
        "api_key" not in overrides
        and (api_key := resolve_api_key_from_config(name, config)) is not None
    ):
        params["api_key"] = api_key

    # Copy model-specific defaults from config (overrides win).  Keep LiteLLM
    # pass-through controls here too: OpenAI-compatible gateways drop unknown
    # params unless aliases explicitly whitelist them.
    for key in _LITELLM_ENTRY_SETTINGS:
        if key == "base_url" and endpoint_override is not None:
            continue
        if key in config and key not in overrides:
            params[key] = config[key]
    if endpoint_override is not None:
        for alias in ("api_base", "base_url"):
            if alias in config:
                params[alias] = endpoint_override

    # Registry aliases can centrally tune or disable the clients' default endpoint
    # retry behavior. ``retry_config: false`` means a single attempt for every
    # endpoint error; a mapping is passed to RetryConfig(...). Explicit call-site
    # overrides still win.
    if "retry_config" in config and "retry_config" not in overrides:
        retry_config = config["retry_config"]
        if retry_config is False or retry_config is None:
            params["retry_config"] = RetryConfig(max_retries=0, rate_limit_extra_retries=0)
        elif isinstance(retry_config, dict):
            params["retry_config"] = RetryConfig(**retry_config)
        else:
            logger.warning(
                "Ignoring model %r retry_config: expected mapping, false, or null; got %s.",
                name,
                type(retry_config).__name__,
            )

    # An alias's declared levels describe its route, not any replacement client.
    # Discard inherited selections/defaults as well; explicit declarations below
    # belong to the replacement route and are validated by its constructor.
    # The configured URL under the other spelling, or normalized differently
    # (trailing slash, host case), is the same route.
    from nooa.unifiedllm.route_identity import endpoint_or_provider_changed

    dropped: list[str] = []
    if config and (
        overrides.get("model", model) != model
        or endpoint_or_provider_changed(config, overrides)
        or (client_type is not None and client_type != config.get("client_type", "completion"))
        or overrides.get("client") is not None
    ):
        for key in (
            "reasoning_levels",
            "reasoning_default",
            "reasoning_level",
            "media_inputs",
            "media_capabilities",
            "structured_output_mode",
            *CAPABILITY_KEYS,
        ):
            if params.pop(key, None) and key in (
                "reasoning_levels",
                "media_inputs",
                "structured_output_mode",
            ):
                dropped.append(key)

    # A context_window belongs to one route. If an override changes the model,
    # endpoint, client type, provider, client object or credentials, drop the
    # entry's window: it may not hold for the new route. Passing api_key where
    # the entry used api_key_env counts as a credential change even if the
    # values match. A context_window passed in the overrides is always kept.
    from nooa.unifiedllm.route_identity import same_context_route

    # Compare only settings that reach the client. A completion or responses
    # entry may carry an ``endpoint`` key (the decision-route spelling) that
    # client_from_config does not forward; including it would make every such
    # entry look like a changed route and drop its context_window.
    original_route = {
        **{key: value for key, value in config.items() if key != "endpoint"},
        "api_key": params.get("api_key"),
    }
    effective_route = {
        **params,
        **overrides,
        "api_key_env": config.get("api_key_env") if "api_key" not in overrides else None,
    }
    same_route = same_context_route(
        model,
        original_route,
        config.get("client_type", "completion"),
        effective_route.get("model", model),
        effective_route,
        selected_client_type,
    )
    if not same_route and config.pop("context_window", None) is not None:
        dropped.insert(0, "context_window")
    # Say once per alias what the override cleared. Name only the alias and the
    # settings: never the override values, which may hold URLs or credentials.
    if dropped and name not in _warned_route_override:
        _warned_route_override.add(name)
        logger.warning(
            "Model %r: the overrides change its route, so its configured %s no longer "
            "apply and were not used. Pass them with the overrides to set them for the "
            "new route.",
            name,
            ", ".join(dropped),
        )

    params.update(overrides)
    if config and "media_inputs" not in params and name not in _warned_text_only:
        _warned_text_only.add(name)
        logger.warning(
            "Model %r has no media_inputs setting, so it is text-only: images, audio, "
            "video and PDFs are not sent to it. Add media_inputs: [...] to its "
            "llm_config.yaml entry (or media_inputs: [] to silence this warning).",
            name,
        )

    return params, config, selected_client_type
