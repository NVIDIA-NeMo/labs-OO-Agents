# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The loader: a config entry in, a checked ``LLM`` out.

::

    llm = load_llm("claude-opus", require=Need.IMAGES | Need.TOOLS)
    llm = load_llm("claude-opus", reasoning_level="high", max_output_tokens=8192)
    llm = load_llm("gpt-5", reasoning_level="high", temperature=0.2, top_p=0.9)

``reasoning_level`` and ``max_output_tokens`` are the standard load
settings; any other keyword is an adapter-specific setting, in the adapter's
own terms (the keys of its config entry).

An entry in ``model_config.yaml`` (under ``models:``) has three parts:

- ``adapter:`` (required) names the adapter (see ``nooa.llm.registry``);
- ``capabilities:`` states what the endpoint supports, in the standard keys
  of ``Capabilities``; a fact left out means "not supported";
- everything else is the adapter's settings, validated by its config schema;
  an unknown key is an error that names it.

Reasoning levels are the model's own names, listed in
``capabilities.reasoning_levels`` (for example ``[low, medium, high]`` or
``[off, on]``). By default a level is sent as the adapter's reasoning field
(``reasoning_level="high"`` becomes ``reasoning_effort: high``, or
``effort: high`` for ``anthropic-messages``). When the model's levels aren't
values of that field, the optional ``reasoning_settings:`` key says per level
what to send, in the adapter's own settings; loading with that level merges
them over the entry's settings instead of setting the reasoning field::

    qwen3:
      adapter: openai-chat
      model: Qwen/Qwen3-32B
      base_url: http://localhost:8000/v1
      reasoning_settings:
        off: {extra_body: {chat_template_kwargs: {enable_thinking: false}}}
        on: {extra_body: {chat_template_kwargs: {enable_thinking: true}}}
      capabilities:
        reasoning_levels: [off, on]

``reasoning_settings`` belongs to the loader and never reaches the adapter.
Every load checks every listed level, not only the one it loads with: each
level must have ``reasoning_settings`` or be a valid value of the adapter's
reasoning field, each level's settings must pass the adapter's schema, and
``reasoning_settings`` may only name listed levels. The files are read as
YAML in which only ``true`` and ``false`` are booleans, so ``off`` and ``on``
stay level names.

Loading never contacts the endpoint. It validates the entry, applies the
standard load settings (reply ceiling, reasoning level) to the adapter's
own settings fields, merges any other settings given at load over the
entry's, checks them against the capabilities, checks
the requirements and builds the adapter, whose constructor rejects
capabilities it can't send. Every problem is a ``ConfigError`` that
names the model.

One file, ``model_config.yaml``, holds the models of every kind. Files are
found as for the other NOOA config files (``model_config_files``): the user
file (``~/.config/nooa/model_config.yaml``), then the project's
``.nooa/model_config.yaml``, then the files in ``NOOA_MODEL_CONFIG``
(comma-separated); a later file replaces whole entries of an earlier one, and
a ``null`` entry removes the alias. The old stack's ``llm_config.yaml`` is not
read; when no model is configured and one sits where ``model_config.yaml``
would be, the error says to rename it. API keys are read by the adapter from the environment variable
its settings name (``api_key_env``); hosts load ``secrets.yaml`` into the
environment at startup, as before.

Workspace trust: the project file is read only when ``include_project`` is
true. ``load_llm`` and ``read_llm_config`` take it as an argument (default
``True``); a host that may run in an untrusted workspace passes ``False``
so a checked-out repository can't redirect requests or keys.

Each load builds a new ``LLM``, which is cheap: loading the same entry
again with other settings reuses the connections. SDK adapters get HTTP
clients from a process-wide cache, one set per adapter, endpoint address
and API key variable (built by the adapter table's ``connections``
function); LiteLLM adapters pool connections on their own. Hosts call
``close_llm_connections`` at shutdown; a load after that builds new
clients. Code that loads models for a short task inside a host (such as
Connect's checks) wraps it in ``scoped_connections``, which closes only the
clients added inside. The cached async clients belong to the event loop that first uses
them, so a host runs its models on one loop.

Decision models are entries of the same files with a decision adapter
(``systemone-decisions``, ``openai-decisions``)::

    model = load_decision_model("jev", require=Need.IMAGES)
    answers = await model.adecide(request)

``load_decision_model`` builds a ``DecisionModel`` the same way: the
adapter's config schema checks the settings, the ``capabilities:`` block
says which images a request may carry, requirements are checked at load,
connections are shared and ``retry=``/``limiter=`` work as for
``load_llm``. Each loader takes only entries whose adapter is of its kind
(see ``nooa.llm.registry``) and names the other loader otherwise.

Loading records nothing in traces; tracing is the runtime's job.
"""

from __future__ import annotations

import contextlib
import os
import re
import threading
from collections.abc import AsyncIterator, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import BaseModel, ValidationError

from nooa.llm.capabilities import Capabilities
from nooa.llm.decision_model import DecisionModel
from nooa.llm.errors import ConfigError, ModelError
from nooa.llm.limiter import Limiter
from nooa.llm.llm import LLM, RetrySettings, public_endpoint
from nooa.llm.registry import (
    AdapterKind,
    adapter_spec,
    load_adapter_classes,
    load_connection_factory,
)
from nooa.llm.requirements import Need, Requirements, check_requirements

__all__ = [
    "MODEL_CONFIG_ENV",
    "MODEL_CONFIG_FILE",
    "close_llm_connections",
    "load_decision_model",
    "load_llm",
    "model_config_files",
    "old_config_hint",
    "read_llm_config",
]

MODEL_CONFIG_FILE = "model_config.yaml"
"""The model config file's name, in the user and the project config directories."""
MODEL_CONFIG_ENV = "NOOA_MODEL_CONFIG"
"""The environment variable with more model config files (comma-separated, highest priority)."""
_OLD_CONFIG_FILE = "llm_config.yaml"

ConfigSource = str | os.PathLike[str] | Iterable[str | os.PathLike[str]] | Mapping[str, Any]
"""Where ``load_llm`` reads entries: a file, several files (lowest priority first) or a mapping."""

RESERVED_KEYS: tuple[str, ...] = ("adapter", "capabilities", "reasoning_settings")
"""The entry keys the loader reads itself; every other key is an adapter setting."""
_LOAD_SETTINGS = ("max_output_tokens", "reasoning_level")

# Shared adapter options (HTTP clients) by _connection_key; see _shared_options.
_connections: dict[tuple[str, str, str | None], dict[str, Any]] = {}
_connections_lock = threading.Lock()


@dataclass(frozen=True)
class _Entry:
    """One validated config entry: the adapter name, its settings and the capabilities."""

    alias: str
    adapter: str
    settings: BaseModel
    capabilities: Capabilities


def _fail(alias: str, message: str) -> ModelError:
    return ConfigError(f"model {alias!r}: {message}")


# ---- config files ----


class _ConfigLoader(yaml.SafeLoader):
    """YAML with only ``true`` and ``false`` as booleans (as in YAML 1.2), so ``off``/``on`` are names."""


_ConfigLoader.yaml_implicit_resolvers = {
    first: [(tag, regexp) for tag, regexp in resolvers if tag != "tag:yaml.org,2002:bool"]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_ConfigLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool",
    re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    list("tTfF"),
)


def parse_config_text(text: str) -> Any:
    """``text`` parsed as model config YAML, the way the loader reads its files.

    Only ``true`` and ``false`` are booleans (``off``/``on`` stay names);
    raises ``yaml.YAMLError`` for text that is not valid YAML.
    """
    return yaml.load(text, Loader=_ConfigLoader)


def compose_config_text(text: str) -> yaml.Node | None:
    """The YAML node tree of ``text``, read as ``parse_config_text`` reads it (anchors kept)."""
    return yaml.compose(text, Loader=_ConfigLoader)


def _read_file(path: Path) -> dict[str, Any]:
    try:
        data = parse_config_text(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"can't read model config {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"model config {path} is not valid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"model config {path} must be a mapping with a models: key")
    models = data.get("models")
    if models is None:
        return {}
    if not isinstance(models, dict):
        raise ConfigError(f"models: in model config {path} must be a mapping")
    return models


def model_config_files(
    *, include_project: bool = True, project_dir: Path | None = None
) -> list[Path]:
    """The model config files that exist, lowest priority first.

    The user file (``~/.config/nooa/model_config.yaml``), then the project's
    (``<project>/.nooa/model_config.yaml``, only if ``include_project`` is
    true; ``project_dir`` is that ``.nooa`` directory, found from the current
    directory when ``None``), then the files in ``NOOA_MODEL_CONFIG``. A file
    listed twice keeps its highest-priority place.
    """
    from nooa.layered_config import layered_paths

    return layered_paths(
        MODEL_CONFIG_FILE,
        MODEL_CONFIG_ENV,
        project_dir=project_dir,
        include_project=include_project,
    )


def old_config_hint(*, include_project: bool = True, project_dir: Path | None = None) -> str:
    """A sentence naming old ``llm_config.yaml`` files to rename, or ``""`` when there are none.

    Only the places a ``model_config.yaml`` would be read from are looked at
    (the user directory and, if ``include_project``, the project's).
    """
    from nooa.paths import get_project_dir, get_user_dir

    places = [get_user_dir(_OLD_CONFIG_FILE)]
    if include_project:
        places.append(
            project_dir / _OLD_CONFIG_FILE
            if project_dir is not None
            else get_project_dir(_OLD_CONFIG_FILE)
        )
    found = [str(path) for path in places if path.is_file()]
    if not found:
        return ""
    return (
        f"found {', '.join(found)}: models are now read from {MODEL_CONFIG_FILE}, "
        f"so rename the file to {MODEL_CONFIG_FILE} (and use {MODEL_CONFIG_ENV} "
        "instead of NEMO_OO_LLM_CONFIG)"
    )


def read_llm_config(
    config: str | os.PathLike[str] | Iterable[str | os.PathLike[str]] | None = None,
    *,
    include_project: bool = True,
) -> dict[str, Any]:
    """Read the ``models:`` entries of the config files, lowest priority first.

    Without ``config`` the standard files are read (see the module
    docstring); the project's file only if ``include_project`` is true.
    A later file replaces whole entries of an earlier one; a ``null`` entry
    removes the alias. Entries are returned as written, not validated. A file
    that can't be read or parsed is a ``ConfigError`` naming it.
    """
    if config is None:
        files = model_config_files(include_project=include_project)
    elif isinstance(config, (str, os.PathLike)):
        files = [Path(config)]
    else:
        files = [Path(p) for p in config]
    merged: dict[str, Any] = {}
    for path in files:
        for alias, entry in _read_file(path).items():
            if entry is None:
                merged.pop(alias, None)
            else:
                merged[alias] = entry
    return merged


def _find_entry(
    alias: str, config: ConfigSource | None, include_project: bool
) -> Mapping[str, Any]:
    entries: Mapping[str, Any]
    if isinstance(config, Mapping):
        entries = cast("Mapping[str, Any]", config)
    else:
        entries = read_llm_config(config, include_project=include_project)
    if alias not in entries or entries[alias] is None:
        known = ", ".join(sorted(str(name) for name in entries)) or "none"
        message = f"no model config entry named {alias!r}; configured models: {known}"
        hint = old_config_hint(include_project=include_project) if not entries else ""
        raise ConfigError(f"{message}; {hint}" if hint and config is None else message)
    return entries[alias]


# ---- entries ----

_LOADERS: dict[str, tuple[str, str]] = {
    "llm": ("an LLM adapter", "load_llm"),
    "decision": ("a decision adapter", "load_decision_model"),
}


def _check_kind(alias: str, entry: Mapping[str, Any], kind: AdapterKind) -> None:
    """Raise ``ConfigError`` when the entry's adapter is not of ``kind``.

    The message names the loader that takes the entry. An entry without a
    known adapter name is left to ``_parse_entry``, which says what is wrong.
    """
    name = entry.get("adapter")
    if not isinstance(name, str):
        return
    try:
        spec = adapter_spec(name)
    except ModelError:
        return
    if spec.kind == kind:
        return
    what, loader = _LOADERS[spec.kind]
    raise _fail(
        alias,
        f"adapter {name} is {what}, so {_LOADERS[kind][1]} can't load it; use {loader}({alias!r})",
    )


def _error_text(error: Mapping[str, Any]) -> str:
    loc = ".".join(str(part) for part in error.get("loc", ()))
    if error.get("type") == "extra_forbidden":
        return f"unknown key {loc!r}"
    return f"{loc}: {error.get('msg')}" if loc else str(error.get("msg"))


def _allowed_keys(model: type[BaseModel]) -> str:
    return ", ".join(sorted(field.alias or name for name, field in model.model_fields.items()))


def _validation_message(exc: ValidationError, model: type[BaseModel] | None = None) -> str:
    errors = exc.errors()
    message = "; ".join(_error_text(error) for error in errors)
    if model is not None and any(error.get("type") == "extra_forbidden" for error in errors):
        message += f" (allowed keys: {_allowed_keys(model)})"
    return message


def _parse_entry(
    entry: Mapping[str, Any],
    *,
    alias: str = "<entry>",
    overrides: Mapping[str, Any] | None = None,
) -> _Entry:
    """Validate one config entry; ``overrides`` replace settings before validation.

    A missing ``adapter:`` key, an unknown adapter, an adapter whose module
    can't be imported, an invalid ``capabilities:`` block and settings the
    adapter's config schema rejects (an unknown key is named) are
    ``ConfigError``s; the message for an unknown key lists the allowed ones.
    Nothing is built and the endpoint is not contacted.
    """
    if not isinstance(entry, Mapping):
        raise _fail(alias, f"the entry must be a mapping, got {type(entry).__name__}")
    name = entry.get("adapter")
    if name is None:
        raise _fail(
            alias,
            "the entry has no adapter: key, which names the adapter for its API "
            "(for example openai-chat or anthropic-messages); run Connect again "
            "for this model, or add the key",
        )
    if not isinstance(name, str):
        raise _fail(alias, f"adapter: must be a name, got {type(name).__name__}")
    try:
        _, settings_model = load_adapter_classes(name)
    except ModelError as exc:
        raise _fail(alias, exc.message) from exc

    block = entry.get("capabilities")
    try:
        capabilities = Capabilities.model_validate({} if block is None else block)
    except ValidationError as exc:
        raise _fail(alias, f"invalid capabilities: {_validation_message(exc)}") from exc

    raw = {key: value for key, value in entry.items() if key not in RESERVED_KEYS}
    raw.update(overrides or {})
    try:
        settings = settings_model.model_validate(raw)
    except ValidationError as exc:
        raise _fail(
            alias,
            f"invalid settings for adapter {name}: {_validation_message(exc, settings_model)}",
        ) from exc
    return _Entry(alias=alias, adapter=name, settings=settings, capabilities=capabilities)


def _load_overrides(
    alias: str,
    adapter: str,
    values: Mapping[str, Any] | None = None,
    *,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    """The settings to merge over the entry's: ``settings`` first, then the named load settings.

    ``values`` maps the names of ``_LOAD_SETTINGS`` to their load values
    (``None``: not set); decision models, which have none, leave it out.
    """
    values = values or {}
    if not settings and not any(values.get(name) is not None for name in _LOAD_SETTINGS):
        return {}
    try:
        spec = adapter_spec(adapter)
    except ModelError as exc:
        raise _fail(alias, exc.message) from exc
    for key in settings:
        if key in RESERVED_KEYS:
            raise _fail(alias, f"{key} can't be set at load; it belongs to the config entry")
        for name in _LOAD_SETTINGS:
            if key == spec.load_setting_field(name):
                raise _fail(
                    alias,
                    f"{key} is the adapter's field for {name}; pass {name}= instead",
                )
    overrides: dict[str, Any] = dict(settings)
    for name in _LOAD_SETTINGS:
        value = values.get(name)
        if value is None:
            continue
        field = spec.load_setting_field(name)
        if field is None:
            raise _fail(
                alias,
                f"adapter {adapter} has no {name} setting: its API has no such setting, "
                f"so drop {name} for this model",
            )
        overrides[field] = value
    return overrides


def _level_settings(alias: str, entry: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The entry's ``reasoning_settings:``, level name to adapter settings; ``{}`` if absent.

    Only the shape is checked here; ``_check_reasoning_levels`` checks the
    levels and their settings against the capabilities and the adapter.
    """
    block = entry.get("reasoning_settings")
    if block is None:
        return {}
    if not isinstance(block, Mapping):
        raise _fail(
            alias,
            "reasoning_settings: must map each reasoning level to the adapter settings it sends, "
            f"got {type(block).__name__}",
        )
    levels: dict[str, dict[str, Any]] = {}
    for level, values in block.items():
        if not isinstance(level, str):
            raise _fail(alias, f"reasoning_settings: level names must be strings, got {level!r}")
        if not isinstance(values, Mapping):
            raise _fail(
                alias,
                f"reasoning_settings for level {level!r} must be a mapping of adapter "
                f"settings, got {type(values).__name__}",
            )
        for key in values:
            if key in RESERVED_KEYS:
                raise _fail(
                    alias,
                    f"reasoning_settings for level {level!r} can't set {key}; "
                    "it belongs to the config entry",
                )
        levels[level] = dict(values)
    return levels


def _check_reasoning_levels(
    entry: _Entry, base: Mapping[str, Any], level_settings: Mapping[str, Mapping[str, Any]]
) -> None:
    """Check that every listed reasoning level can be sent, whichever level is loaded.

    ``base`` is the adapter settings of this load without the chosen level
    (the entry's settings with the load's merged over them). A level in
    ``reasoning_settings`` must be listed in ``capabilities.reasoning_levels``;
    a listed level needs ``reasoning_settings`` or must be a valid value of
    the adapter's reasoning field; and the settings each level sends must
    pass the adapter's schema.
    """
    alias = entry.alias
    spec = adapter_spec(entry.adapter)
    _, settings_model = load_adapter_classes(entry.adapter)
    levels = entry.capabilities.reasoning_levels
    listed = ", ".join(levels) or "none"
    for level in level_settings:
        if level not in levels:
            raise _fail(
                alias,
                f"reasoning_settings has level {level!r}, which is not one of the model's "
                f"reasoning levels ({listed})",
            )
    field = spec.reasoning_level
    for level in levels:
        if level in level_settings:
            candidate = {**base, **level_settings[level]}
            what = f"reasoning_settings for level {level!r}"
        elif field is None:
            raise _fail(
                alias,
                f"reasoning level {level!r} has no reasoning_settings, and adapter "
                f"{entry.adapter} has no reasoning field to send it in; add "
                f"reasoning_settings for {level!r}",
            )
        else:
            candidate = {**base, field: level}
            what = f"reasoning level {level!r} (sent as {field})"
        try:
            settings_model.model_validate(candidate)
        except ValidationError as exc:
            raise _fail(
                alias,
                f"{what} is invalid for adapter {entry.adapter}: "
                f"{_validation_message(exc, settings_model)}",
            ) from exc


def _fit_default_ceiling(entry: _Entry) -> _Entry:
    """Lower the adapter's default reply ceiling to the model's limit when the user set none."""
    spec = adapter_spec(entry.adapter)
    field = spec.max_output_tokens
    limit = entry.capabilities.max_output_tokens
    if field is None or limit is None or field in entry.settings.model_fields_set:
        return entry
    default = getattr(entry.settings, field, None)
    if default is None or default <= limit:
        return entry
    # Validated again, not copied, so the adapter's own checks see the lower
    # ceiling (such as a thinking budget that must stay below it).
    values = {**entry.settings.model_dump(exclude_unset=True), field: limit}
    try:
        settings = type(entry.settings).model_validate(values)
    except ValidationError as exc:
        raise _fail(
            entry.alias,
            f"the adapter's default {field}={default} is above the model's max_output_tokens "
            f"{limit}, and lowered to it the settings are invalid: "
            f"{_validation_message(exc)}; set {field} or max_output_tokens in the entry",
        ) from exc
    return _Entry(
        alias=entry.alias,
        adapter=entry.adapter,
        settings=settings,
        capabilities=entry.capabilities,
    )


def _check_load_settings(
    entry: _Entry, *, reasoning_level: str | None = None, level_settings: bool = False
) -> None:
    """Check the ceiling and level that will be sent against the capabilities.

    A level given at load (``reasoning_level``) is already in the adapter's
    field (see ``_load_overrides``), so one check covers it and the entry's
    own level; the message names ``reasoning_level`` when the level came from
    the load and the adapter's field when it came from the entry. When the
    level was applied through ``reasoning_settings`` (``level_settings``),
    the level name was checked instead and the reasoning field is not.
    """
    spec = adapter_spec(entry.adapter)
    caps = entry.capabilities
    alias = entry.alias
    if spec.max_output_tokens is not None and caps.max_output_tokens is not None:
        ceiling = getattr(entry.settings, spec.max_output_tokens, None)
        if ceiling is not None and ceiling > caps.max_output_tokens:
            raise _fail(
                alias,
                f"reply ceiling {spec.max_output_tokens}={ceiling} is above the model's "
                f"max_output_tokens {caps.max_output_tokens}",
            )
    if spec.reasoning_level is not None and not level_settings:
        level = getattr(entry.settings, spec.reasoning_level, None)
        if level is None:
            return
        if reasoning_level is not None:
            setting, source = f"reasoning_level {level!r}", "pass no reasoning_level"
        else:
            setting, source = f"{spec.reasoning_level}={level!r}", "drop the setting"
        if not caps.reasoning_levels:
            raise _fail(
                alias,
                f"{setting} is set but the capabilities list no reasoning levels; "
                f"add reasoning_levels to the capabilities block or {source}",
            )
        if level not in caps.reasoning_levels:
            raise _fail(
                alias,
                f"{setting} is not one of the model's reasoning levels "
                f"({', '.join(caps.reasoning_levels)})",
            )


# ---- loading ----


def _endpoint(entry: _Entry) -> str | None:
    """The entry's endpoint address (its adapter's endpoint setting), or ``None`` for the default."""
    spec = adapter_spec(entry.adapter)
    return getattr(entry.settings, spec.endpoint, None) if spec.endpoint else None


def _limiter_key(entry: _Entry) -> str:
    """The limiter key of an entry: adapter, endpoint address and provider model id.

    Entries that call the same model at the same address share it, whatever
    their alias or other settings. It never holds a secret: API keys are not
    part of it, and the address goes in without credentials, query or
    fragment (``public_endpoint``).
    """
    model = getattr(entry.settings, adapter_spec(entry.adapter).model, None)
    return f"{entry.adapter}|{public_endpoint(_endpoint(entry)) or 'default'}|{model}"


def _connection_key(entry: _Entry) -> tuple[str, str, str | None]:
    """The key of an entry's shared HTTP clients: adapter, endpoint address, API key variable.

    Loads with the same key share clients, whatever their model or other
    settings. It holds the name of the key variable, never the key. It stays
    in this process (it is never logged or stored), so it keeps the whole
    address: entries whose addresses differ only in credentials or query get
    their own clients.
    """
    api_key_env = getattr(entry.settings, "api_key_env", None)
    return (entry.adapter, _endpoint(entry) or "default", api_key_env)


def _shared_options(entry: _Entry) -> dict[str, Any]:
    """The cached adapter options for ``entry``'s endpoint, built on first use; ``{}`` if none."""
    factory = load_connection_factory(entry.adapter)
    if factory is None:
        return {}
    key = _connection_key(entry)
    with _connections_lock:
        options = _connections.get(key)
        if options is None:
            try:
                options = dict(factory())
            except Exception as exc:  # a factory that fails without ModelError
                raise _fail(
                    entry.alias, f"adapter {entry.adapter} could not build its HTTP clients: {exc}"
                ) from exc
            _connections[key] = options
    return options


async def close_llm_connections() -> None:
    """Close every cached HTTP client and empty the cache; hosts call it at shutdown.

    ``LLM``s loaded before can't send after this; a load after it builds
    new clients. Every client is closed even when one fails; the first
    failure is raised then.
    """
    with _connections_lock:
        cached = list(_connections.values())
        _connections.clear()
    await _close_options(cached)


@contextlib.asynccontextmanager
async def scoped_connections() -> AsyncIterator[None]:
    """Close, on exit, only the cached HTTP clients that loads inside the block added.

    Clients cached before the block (a host's own models) stay open and
    stay cached, also when a load inside the block reuses them. For a
    caller that loads models for a short task in a process that may host
    other models, such as Connect's checks.
    """
    with _connections_lock:
        before = set(_connections)
    try:
        yield
    finally:
        with _connections_lock:
            added = [key for key in _connections if key not in before]
            cached = [_connections.pop(key) for key in added]
        await _close_options(cached)


async def _close_options(cached: list[dict[str, Any]]) -> None:
    """Close the clients of each cached options mapping; the first failure is raised at the end."""
    first: BaseException | None = None
    for options in cached:
        for client in options.values():
            try:
                if callable(getattr(client, "aclose", None)):
                    await client.aclose()
                elif callable(getattr(client, "close", None)):
                    client.close()
            except Exception as exc:
                first = first or exc
    if first is not None:
        raise first


def _build_adapter(parsed: _Entry) -> tuple[Any, str]:
    """Build the adapter of a validated entry with its shared connections.

    Returns the adapter and the provider model id. A failure of the
    constructor keeps its ``ModelError`` subclass, with the model named.
    """
    alias = parsed.alias
    spec = adapter_spec(parsed.adapter)
    model = getattr(parsed.settings, spec.model, None)
    if not isinstance(model, str) or not model:
        raise _fail(alias, f"adapter {parsed.adapter} settings have no model name in {spec.model}")
    adapter_class, _ = load_adapter_classes(parsed.adapter)
    options = _shared_options(parsed)
    try:
        adapter = adapter_class(parsed.settings, parsed.capabilities, **options)
    except ModelError as exc:
        raise type(exc)(
            f"model {alias!r}: {exc.message}",
            retry_after=exc.retry_after,
        ) from exc
    except Exception as exc:  # a constructor that rejects its input without ModelError
        raise _fail(alias, f"adapter {parsed.adapter} could not be built: {exc}") from exc
    return adapter, model


def _load_entry(
    entry: Mapping[str, Any],
    *,
    alias: str = "<entry>",
    require: Requirements | Need | None = None,
    reasoning_level: str | None = None,
    max_output_tokens: int | None = None,
    retry: RetrySettings | None = None,
    limiter: Limiter | None = None,
    **settings: Any,
) -> LLM:
    """Build a checked ``LLM`` from one config entry; see ``load_llm``."""
    if not isinstance(entry, Mapping):
        raise _fail(alias, f"the entry must be a mapping, got {type(entry).__name__}")
    _check_kind(alias, entry, "llm")
    name = entry.get("adapter")
    levels = _level_settings(alias, entry)
    # A level with reasoning_settings sends those settings instead of the reasoning field.
    chosen = levels.get(reasoning_level) if reasoning_level is not None else None
    overrides: dict[str, Any] = {}
    if isinstance(name, str):
        overrides = _load_overrides(
            alias,
            name,
            {
                "reasoning_level": None if chosen is not None else reasoning_level,
                "max_output_tokens": max_output_tokens,
            },
            settings=settings,
        )
    if chosen is not None and isinstance(name, str):
        # The level's settings replace the entry's own reasoning field, so the
        # two are not both sent (the level's settings may set it themselves).
        field = adapter_spec(name).reasoning_level
        if field is not None:
            entry = {key: value for key, value in entry.items() if key != field}
    parsed = _fit_default_ceiling(
        _parse_entry(entry, alias=alias, overrides={**(chosen or {}), **overrides})
    )
    _check_load_settings(parsed, reasoning_level=reasoning_level, level_settings=chosen is not None)
    spec = adapter_spec(parsed.adapter)
    base = {key: value for key, value in entry.items() if key not in RESERVED_KEYS}
    base.update(overrides)
    if chosen is None and reasoning_level is not None and spec.reasoning_level is not None:
        base.pop(spec.reasoning_level, None)
    _check_reasoning_levels(parsed, base, levels)
    check_requirements(require, parsed.capabilities, alias=alias)

    adapter, model = _build_adapter(parsed)
    ceiling = None
    if spec.max_output_tokens is not None:
        ceiling = getattr(parsed.settings, spec.max_output_tokens, None)
    level = reasoning_level if chosen is not None else None
    if level is None and spec.reasoning_level is not None:
        level = getattr(parsed.settings, spec.reasoning_level, None)
    return LLM(
        adapter,
        model=model,
        endpoint=_endpoint(parsed),
        max_output_tokens=ceiling,
        reasoning_level=None if level is None else str(level),
        retry=retry,
        limiter=limiter,
        limiter_key=None if limiter is None else _limiter_key(parsed),
    )


def load_llm(
    alias: str,
    *,
    require: Requirements | Need | None = None,
    reasoning_level: str | None = None,
    max_output_tokens: int | None = None,
    config: ConfigSource | None = None,
    include_project: bool = True,
    retry: RetrySettings | None = None,
    limiter: Limiter | None = None,
    **settings: Any,
) -> LLM:
    """Load the model ``alias`` from the model config, checked against ``require``.

    ``config`` is where the entry is read: ``None`` for the standard files,
    a path or several paths (lowest priority first), or a mapping of alias to
    entry (``config={alias: entry}`` loads one entry directly).
    ``include_project`` says whether the standard files include the project's
    (pass ``False`` for an untrusted workspace). Every problem is a
    ``ConfigError`` naming the model; the endpoint is not contacted.

    ``reasoning_level`` and ``max_output_tokens`` are the two standard load
    settings: they replace the entry's own values, in the adapter's settings
    field for each (see ``nooa.llm.registry``). A ``reasoning_level`` that
    has ``reasoning_settings`` in the entry sends those settings instead:
    they are merged over the entry's settings (top-level keys; the level's
    win) and the reasoning field is not set; settings given here still win
    over them. ``LLM.reasoning_level`` is then the level name. Without
    ``reasoning_level`` no level's settings are applied. Every load checks
    all listed levels (see the module docstring). Every other setting, such as
    ``temperature`` or ``top_p``, is adapter-specific and goes in
    ``**settings``, in the adapter's own terms (the keys of the config
    entry); they are merged over the entry's settings and validated by the
    adapter's config schema, so a key the adapter doesn't have fails and the
    message lists the allowed keys. ``adapter``, ``capabilities``,
    ``reasoning_settings`` and the adapter's fields for the two standard
    settings can't be given there. A
    level (given here or in the entry) not in ``capabilities.reasoning_levels``,
    a ceiling above ``capabilities.max_output_tokens``, a standard load
    setting the adapter has no field for, and unmet ``require`` are
    ``ConfigError``s. When neither the
    entry nor the call sets a reply ceiling and the adapter's default is above
    ``capabilities.max_output_tokens``, the ceiling is lowered to that limit.

    An SDK adapter gets the HTTP clients cached for its adapter, endpoint
    address and API key variable (see ``close_llm_connections``), so loads
    for the same endpoint share connections.

    ``retry`` tunes the ``LLM``'s retries
    (``RetrySettings``). The ``LLM``'s ``model`` is the entry's
    provider model id, its ``endpoint`` the entry's endpoint address (both
    scope which earlier outputs' provider data is replayed) and its ``max_output_tokens`` the reply ceiling that
    is sent (after the lowering above; ``None`` when the adapter has no
    ceiling field or no value for it). ``limiter`` (default ``None``: no
    admission limit) is shared admission control; the ``LLM`` uses it under
    a key made of the adapter, endpoint address (without credentials, query
    or fragment) and provider model id, so every model loaded for the same endpoint and model shares
    its slots and cooldowns. The endpoint is not contacted.
    """
    entry = _find_entry(alias, config, include_project)
    return _load_entry(
        entry,
        alias=alias,
        require=require,
        reasoning_level=reasoning_level,
        max_output_tokens=max_output_tokens,
        retry=retry,
        limiter=limiter,
        **settings,
    )


def _load_decision_entry(
    entry: Mapping[str, Any],
    *,
    alias: str = "<entry>",
    require: Requirements | Need | None = None,
    retry: RetrySettings | None = None,
    limiter: Limiter | None = None,
    **settings: Any,
) -> DecisionModel:
    """Build a checked ``DecisionModel`` from one config entry; see ``load_decision_model``."""
    if not isinstance(entry, Mapping):
        raise _fail(alias, f"the entry must be a mapping, got {type(entry).__name__}")
    _check_kind(alias, entry, "decision")
    if "reasoning_settings" in entry:
        raise _fail(alias, "reasoning_settings: is for LLM entries; decision models don't reason")
    for key in ("reasoning_level", "max_output_tokens"):
        if key in settings:
            raise _fail(alias, f"decision models have no {key}; drop {key}= for this model")
    name = entry.get("adapter")
    overrides: dict[str, Any] = {}
    if isinstance(name, str):
        overrides = _load_overrides(alias, name, settings=settings)
    parsed = _parse_entry(entry, alias=alias, overrides=overrides)
    check_requirements(require, parsed.capabilities, alias=alias)
    adapter, model = _build_adapter(parsed)
    return DecisionModel(
        adapter,
        model=model,
        retry=retry,
        limiter=limiter,
        limiter_key=None if limiter is None else _limiter_key(parsed),
    )


def load_decision_model(
    alias: str,
    *,
    require: Requirements | Need | None = None,
    config: ConfigSource | None = None,
    include_project: bool = True,
    retry: RetrySettings | None = None,
    limiter: Limiter | None = None,
    **settings: Any,
) -> DecisionModel:
    """Load the decision model ``alias`` from the model config, checked against ``require``.

    The entry is found as for ``load_llm`` (``config``, ``include_project``)
    and must name a decision adapter (``systemone-decisions`` or
    ``openai-decisions``); an LLM entry is a ``ConfigError`` that says to
    use ``load_llm``. Its settings are validated by the adapter's config
    schema, ``**settings`` (such as ``timeout``) are merged over them in
    the adapter's own terms, and its ``capabilities:`` block says which
    images a request may carry (only ``image/...`` media keys apply;
    the adapter rejects the rest, ``context_window`` included). Decision
    models have no ``reasoning_level`` or ``max_output_tokens``; passing
    one is a ``ConfigError``. ``require``
    may ask for ``Need.IMAGES``; other needs fail, as the capabilities
    can't list them. Every problem is a ``ConfigError`` naming the model;
    the endpoint is not contacted.

    The adapter gets the HTTP clients cached for its adapter, endpoint
    address and API key variable (closed by ``close_llm_connections``).
    ``retry`` tunes the ``DecisionModel``'s retries (``RetrySettings``) and
    ``limiter`` is shared admission control under the key adapter,
    endpoint address and model id, as for ``load_llm``. The default
    ``RetrySettings()`` retries transient failures and timeouts up to 3
    times (rate limits up to 3 more), more than the ``nooa.decisions``
    client, which retried once; for that behaviour pass
    ``retry=RetrySettings(max_retries=1, rate_limit_extra_retries=0)``.
    """
    entry = _find_entry(alias, config, include_project)
    return _load_decision_entry(
        entry,
        alias=alias,
        require=require,
        retry=retry,
        limiter=limiter,
        **settings,
    )
