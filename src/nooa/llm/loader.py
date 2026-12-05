# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The loader: a config entry in, a checked ``LLM`` out.

::

    llm = load_llm("claude-opus", require=Need.IMAGES | Need.TOOLS)
    llm = load_llm("claude-opus", reasoning_level="high", max_output_tokens=8192)

An entry in ``llm_config.yaml`` (under ``models:``) has three parts:

- ``adapter:`` (required) names the adapter (see ``nooa.llm.registry``);
- ``capabilities:`` states what the endpoint supports, in the standard keys
  of ``Capabilities``; a fact left out means "not supported";
- everything else is the adapter's settings, validated by its config schema;
  an unknown key is an error that names it.

Loading never contacts the endpoint. It validates the entry, applies the
load settings (reply ceiling, reasoning level, temperature) to the
adapter's own settings fields, checks them against the capabilities, checks
the requirements and builds the adapter, whose constructor rejects
capabilities it can't send. Every problem is an ``LLMFailure`` of kind
``config`` that names the model.

Files are found as for the other NOOA config files
(``nooa.llm_config.llm_config_chain``): the user file, then the project's
``.nooa/llm_config.yaml``, then the files in ``NEMO_OO_LLM_CONFIG``; a later
file replaces whole entries of an earlier one, and a ``null`` entry removes
the alias. API keys are read by the adapter from the environment variable
its settings name (``api_key_env``); hosts load ``secrets.yaml`` into the
environment at startup, as before.

Workspace trust: the project file is read only when ``include_project`` is
true. ``load_llm`` and ``read_llm_config`` take it as an argument; left at
``None`` they use the process default, which a host sets once at startup
with ``set_default_include_project``. The default is ``True`` (the library's
behaviour so far); a host that may run in an untrusted workspace must set it
to ``False`` so a checked-out repository can't redirect requests or keys.

Not in this module yet, deferred to the runtime wiring:

- connection reuse: each load builds a new adapter, and with it a new HTTP
  client. ``adapter_options`` lets a host or a test hand one adapter its
  constructor options (such as a shared ``http_client``), but nothing
  shares clients between loads yet;
- traces and model identity: loading records nothing in traces, and calls
  are not yet tagged with the alias they were loaded from.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from nooa.llm.capabilities import Capabilities
from nooa.llm.errors import LLMFailure
from nooa.llm.llm import LLM, CallRecord, RetrySettings
from nooa.llm.registry import adapter_spec, load_adapter_classes
from nooa.llm.requirements import Need, Requirements, check_requirements

__all__ = [
    "LLMEntry",
    "default_include_project",
    "load_llm",
    "load_llm_from_entry",
    "parse_entry",
    "read_llm_config",
    "set_default_include_project",
]

ConfigSource = str | os.PathLike[str] | Iterable[str | os.PathLike[str]] | Mapping[str, Any]
"""Where ``load_llm`` reads entries: a file, several files (lowest priority first) or a mapping."""

_RESERVED = ("adapter", "capabilities")
_LOAD_SETTINGS = ("max_output_tokens", "reasoning_level", "temperature")

_include_project_default = True


def set_default_include_project(include: bool) -> None:
    """Set whether the project's ``llm_config.yaml`` is read when a call doesn't say.

    Hosts call this once at startup. The default is ``True``; a host that may
    run in an untrusted workspace must set ``False``.
    """
    global _include_project_default
    _include_project_default = bool(include)


def default_include_project() -> bool:
    """Whether the project's ``llm_config.yaml`` is read when a call doesn't say."""
    return _include_project_default


@dataclass(frozen=True)
class LLMEntry:
    """One validated config entry: the adapter name, its settings and the capabilities."""

    alias: str
    adapter: str
    settings: BaseModel
    capabilities: Capabilities


def _fail(alias: str, message: str) -> LLMFailure:
    return LLMFailure("config", f"model {alias!r}: {message}")


# ---- config files ----


def _read_file(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise LLMFailure("config", f"can't read LLM config {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise LLMFailure("config", f"LLM config {path} is not valid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise LLMFailure("config", f"LLM config {path} must be a mapping with a models: key")
    models = data.get("models")
    if models is None:
        return {}
    if not isinstance(models, dict):
        raise LLMFailure("config", f"models: in LLM config {path} must be a mapping")
    return models


def read_llm_config(
    config: str | os.PathLike[str] | Iterable[str | os.PathLike[str]] | None = None,
    *,
    include_project: bool | None = None,
) -> dict[str, Any]:
    """Read the ``models:`` entries of the config files, lowest priority first.

    Without ``config`` the standard files are read (see the module
    docstring); the project's file only if ``include_project`` is true
    (``None``: the process default, see ``set_default_include_project``).
    A later file replaces whole entries of an earlier one; a ``null`` entry
    removes the alias. Entries are returned as written, not validated. A file
    that can't be read or parsed is a ``config`` failure naming it.
    """
    if config is None:
        from nooa.llm_config import llm_config_chain

        if include_project is None:
            include_project = _include_project_default
        files = [Path(p) for p in llm_config_chain(include_project=include_project)]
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
    alias: str, config: ConfigSource | None, include_project: bool | None
) -> Mapping[str, Any]:
    entries: Mapping[str, Any]
    if isinstance(config, Mapping):
        entries = config
    else:
        entries = read_llm_config(config, include_project=include_project)
    if alias not in entries or entries[alias] is None:
        known = ", ".join(sorted(str(name) for name in entries)) or "none"
        raise LLMFailure(
            "config", f"no LLM config entry named {alias!r}; configured models: {known}"
        )
    return entries[alias]


# ---- entries ----


def _error_text(error: Mapping[str, Any]) -> str:
    loc = ".".join(str(part) for part in error.get("loc", ()))
    if error.get("type") == "extra_forbidden":
        return f"unknown key {loc!r}"
    return f"{loc}: {error.get('msg')}" if loc else str(error.get("msg"))


def _validation_message(exc: ValidationError) -> str:
    return "; ".join(_error_text(error) for error in exc.errors())


def parse_entry(
    entry: Mapping[str, Any],
    *,
    alias: str = "<entry>",
    overrides: Mapping[str, Any] | None = None,
) -> LLMEntry:
    """Validate one config entry; ``overrides`` replace settings before validation.

    A missing ``adapter:`` key, an unknown adapter, an adapter whose module
    can't be imported, an invalid ``capabilities:`` block and settings the
    adapter's config schema rejects (an unknown key is named) are ``config``
    failures. Nothing is built and the endpoint is not contacted.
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
    except LLMFailure as exc:
        raise _fail(alias, exc.message) from exc

    block = entry.get("capabilities")
    try:
        capabilities = Capabilities.model_validate({} if block is None else block)
    except ValidationError as exc:
        raise _fail(alias, f"invalid capabilities: {_validation_message(exc)}") from exc

    raw = {key: value for key, value in entry.items() if key not in _RESERVED}
    raw.update(overrides or {})
    try:
        settings = settings_model.model_validate(raw)
    except ValidationError as exc:
        raise _fail(
            alias, f"invalid settings for adapter {name}: {_validation_message(exc)}"
        ) from exc
    return LLMEntry(alias=alias, adapter=name, settings=settings, capabilities=capabilities)


def _load_overrides(alias: str, adapter: str, values: Mapping[str, Any]) -> dict[str, Any]:
    if not any(values[name] is not None for name in _LOAD_SETTINGS):
        return {}
    try:
        spec = adapter_spec(adapter)
    except LLMFailure as exc:
        raise _fail(alias, exc.message) from exc
    overrides: dict[str, Any] = {}
    for name in _LOAD_SETTINGS:
        value = values[name]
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


def _fit_default_ceiling(entry: LLMEntry) -> LLMEntry:
    """Lower the adapter's default reply ceiling to the model's limit when the user set none."""
    spec = adapter_spec(entry.adapter)
    field = spec.max_output_tokens
    limit = entry.capabilities.max_output_tokens
    if field is None or limit is None or field in entry.settings.model_fields_set:
        return entry
    default = getattr(entry.settings, field, None)
    if default is None or default <= limit:
        return entry
    settings = entry.settings.model_copy(update={field: limit})
    return LLMEntry(
        alias=entry.alias,
        adapter=entry.adapter,
        settings=settings,
        capabilities=entry.capabilities,
    )


def _check_load_settings(entry: LLMEntry, *, reasoning_level: str | None) -> None:
    """Check the ceiling and level that will be sent against the capabilities."""
    spec = adapter_spec(entry.adapter)
    caps = entry.capabilities
    alias = entry.alias
    if reasoning_level is not None and reasoning_level not in caps.reasoning_levels:
        offered = ", ".join(caps.reasoning_levels) or "none"
        raise _fail(
            alias, f"reasoning level {reasoning_level!r} is not offered (levels: {offered})"
        )
    if spec.max_output_tokens is not None and caps.max_output_tokens is not None:
        ceiling = getattr(entry.settings, spec.max_output_tokens, None)
        if ceiling is not None and ceiling > caps.max_output_tokens:
            raise _fail(
                alias,
                f"reply ceiling {spec.max_output_tokens}={ceiling} is above the model's "
                f"max_output_tokens {caps.max_output_tokens}",
            )
    if spec.reasoning_level is not None:
        level = getattr(entry.settings, spec.reasoning_level, None)
        if level is not None and not caps.reasoning_levels:
            raise _fail(
                alias,
                f"{spec.reasoning_level}={level!r} is set but the capabilities list no "
                "reasoning levels; add reasoning_levels to the capabilities block or "
                "drop the setting",
            )
        if level is not None and level not in caps.reasoning_levels:
            raise _fail(
                alias,
                f"{spec.reasoning_level}={level!r} is not one of the model's reasoning "
                f"levels ({', '.join(caps.reasoning_levels)})",
            )


# ---- loading ----


def load_llm_from_entry(
    entry: Mapping[str, Any],
    *,
    alias: str = "<entry>",
    require: Requirements | Need | None = None,
    temperature: float | None = None,
    reasoning_level: str | None = None,
    max_output_tokens: int | None = None,
    retry: RetrySettings | None = None,
    observe: Callable[[CallRecord], None] | None = None,
    adapter_options: Mapping[str, Any] | None = None,
) -> LLM:
    """Build a checked ``LLM`` from one config entry (for Connect and tests).

    ``temperature``, ``reasoning_level`` and ``max_output_tokens`` replace the
    entry's own values, in the adapter's settings field for each (see
    ``nooa.llm.registry``). A level (given here or in the entry) not in
    ``capabilities.reasoning_levels``, a ceiling above
    ``capabilities.max_output_tokens``, a load setting the adapter has no
    field for, and unmet ``require`` are ``config`` failures. When neither the
    entry nor the call sets a reply ceiling and the adapter's default is above
    ``capabilities.max_output_tokens``, the ceiling is lowered to that limit.

    ``adapter_options`` are per-adapter constructor options, passed as
    keyword arguments to the adapter's constructor; the keys depend on the
    adapter (the SDK adapters take ``http_client``, the LiteLLM adapters take
    none). They are for hosts and tests, not for strategies. ``retry`` and
    ``observe`` go to ``LLM``. The endpoint is not contacted.
    """
    if not isinstance(entry, Mapping):
        raise _fail(alias, f"the entry must be a mapping, got {type(entry).__name__}")
    name = entry.get("adapter")
    overrides: dict[str, Any] = {}
    if isinstance(name, str):
        overrides = _load_overrides(
            alias,
            name,
            {
                "temperature": temperature,
                "reasoning_level": reasoning_level,
                "max_output_tokens": max_output_tokens,
            },
        )
    parsed = _fit_default_ceiling(parse_entry(entry, alias=alias, overrides=overrides))
    _check_load_settings(parsed, reasoning_level=reasoning_level)
    check_requirements(require, parsed.capabilities, alias=alias)

    adapter_class, _ = load_adapter_classes(parsed.adapter)
    try:
        adapter = adapter_class(parsed.settings, parsed.capabilities, **dict(adapter_options or {}))
    except LLMFailure as exc:
        raise LLMFailure(exc.kind, f"model {alias!r}: {exc.message}") from exc
    except Exception as exc:  # a constructor that rejects its input without LLMFailure
        raise _fail(alias, f"adapter {parsed.adapter} could not be built: {exc}") from exc
    return LLM(adapter, retry=retry, observe=observe)


def load_llm(
    alias: str,
    *,
    require: Requirements | Need | None = None,
    temperature: float | None = None,
    reasoning_level: str | None = None,
    max_output_tokens: int | None = None,
    config: ConfigSource | None = None,
    include_project: bool | None = None,
    retry: RetrySettings | None = None,
    observe: Callable[[CallRecord], None] | None = None,
    adapter_options: Mapping[str, Any] | None = None,
) -> LLM:
    """Load the model ``alias`` from the LLM config, checked against ``require``.

    ``config`` is where the entry is read: ``None`` for the standard files,
    a path or several paths (lowest priority first), or a mapping of alias to
    entry. ``include_project`` says whether the standard files include the
    project's (``None``: the process default, see
    ``set_default_include_project``). See ``load_llm_from_entry`` for the other arguments. Every problem
    is an ``LLMFailure`` of kind ``config`` naming the model; the endpoint is
    not contacted.
    """
    entry = _find_entry(alias, config, include_project)
    return load_llm_from_entry(
        entry,
        alias=alias,
        require=require,
        temperature=temperature,
        reasoning_level=reasoning_level,
        max_output_tokens=max_output_tokens,
        retry=retry,
        observe=observe,
        adapter_options=adapter_options,
    )
