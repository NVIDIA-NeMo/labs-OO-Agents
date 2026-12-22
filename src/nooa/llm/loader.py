# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The loader: a config entry in, a checked ``LLM`` out.

::

    llm = load_llm("claude-opus", require=Need.IMAGES | Need.TOOLS)
    llm = load_llm("claude-opus", reasoning_level="high", max_output_tokens=8192)
    llm = load_llm("gpt-5", reasoning_level="high", temperature=0.2)

An entry in ``model_config.yaml`` (under ``models:``) has three parts:

- ``adapter:`` (required) names the adapter (see ``nooa.llm.registry``);
- ``capabilities:`` states what the endpoint supports, in the standard keys
  of ``Capabilities``; a fact left out means "not supported";
- everything else is the adapter's settings, validated by its config schema;
  an unknown key is an error that names it.

Keywords given at load are adapter settings too, merged over the entry's
(a keyword given as ``None`` is not given).
Every adapter has the standard settings ``reasoning_level`` (one of
``capabilities.reasoning_levels``) and ``max_output_tokens``, and the
optional ``reasoning_settings:`` with the request fields to send per level::

    qwen3:
      adapter: openai-chat
      model: Qwen/Qwen3-32B
      base_url: http://localhost:8000/v1
      reasoning_settings:
        off: {extra_body: {chat_template_kwargs: {enable_thinking: false}}}
        on: {extra_body: {chat_template_kwargs: {enable_thinking: true}}}
      capabilities:
        reasoning_levels: [off, on]

The files are read as YAML in which only ``true`` and ``false`` are
booleans, so ``off`` and ``on`` stay level names.

Loading never contacts the endpoint: it validates the settings, checks the
requirements and builds the adapter, which checks its settings against the
capabilities. Every problem is a ``ConfigError`` that names the model.

One file, ``model_config.yaml``, holds the models of every kind. Files are
found as for the other NOOA config files (``model_config_files``): the user
file (``~/.config/nooa/model_config.yaml``), then the project's
``.nooa/model_config.yaml``, then the files in ``NOOA_MODEL_CONFIG``
(comma-separated); a later file replaces whole entries of an earlier one, and
a ``null`` entry removes the alias. The old stack's ``llm_config.yaml`` is not
read; when no model is configured and one sits where ``model_config.yaml``
would be, the error says to set the models up again with ``nooa connect``
(the formats differ). The old ``NEMO_OO_LLM_CONFIG`` variable is not read
either; when it is set and ``NOOA_MODEL_CONFIG`` is not, reading the
standard files logs a warning once. API keys are read by the adapter from the environment variable
its settings name (``api_key_env``); hosts load ``secrets.yaml`` into the
environment at startup, as before.

Workspace trust: the project file is read only when ``trust_project_config``
is true. ``load_llm`` and ``read_llm_config`` take it as an argument (default
``True``); a host that may run in an untrusted workspace passes ``False``,
as a cloned project could otherwise redefine an alias and so decide where
requests and API keys go.

Each load builds a new ``LLM``, which is cheap: loading the same entry
again with other settings reuses the connections. SDK adapters get HTTP
clients from a process-wide cache, one set per adapter, endpoint address
and values of the settings the adapter class names in
``connection_settings`` (such as its API key variable and client headers),
built by the adapter table's ``connections`` function; LiteLLM adapters
pool connections on their own. Hosts call
``close_llm_connections`` at shutdown; a load after that builds new
clients. Code that loads models for a short task inside a host (such as
Connect's checks) wraps it in ``scoped_connections``, which closes only the
clients its own loads built. An async client belongs to the event loop
that first uses it, so the cache never gives a load in one loop the
clients of another: each running loop gets its own (an ``LLM`` itself
keeps the clients it was loaded with, so it is used in the loop it was
loaded in).

Decision models are entries of the same files with a decision adapter
(``systemone-decisions``, ``openai-decisions``)::

    model = load_decision_model("jev", require=Need.IMAGES)
    answers = await model.adecide(request)

``load_decision_model`` builds a ``DecisionModel`` the same way. Each
loader takes only entries whose adapter is of its kind (see
``nooa.llm.registry``) and names the other loader otherwise.

Loading records nothing in traces; tracing is the runtime's job.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
import json
import logging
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
from nooa.llm.usage import UsageCounter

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

logger = logging.getLogger(__name__)

ConfigSource = str | os.PathLike[str] | Iterable[str | os.PathLike[str]] | Mapping[str, Any]
"""Where ``load_llm`` reads entries: a file, several files (lowest priority first) or a mapping."""

RESERVED_KEYS: tuple[str, ...] = ("adapter", "capabilities")
"""The entry keys the loader reads itself; every other key is an adapter setting."""

# Shared adapter options (HTTP clients) by _connection_key and the event loop of the load
# (None outside one); see _shared_options.
_ConnectionKey = tuple[str, str, tuple[tuple[str, str], ...]]
_CacheKey = tuple[_ConnectionKey, asyncio.AbstractEventLoop | None]
_connections: dict[_CacheKey, dict[str, Any]] = {}
_connections_lock = threading.Lock()


class _Scope:
    """The clients one ``scoped_connections`` block built; ``closed`` once the block ended."""

    __slots__ = ("clients", "closed")

    def __init__(self) -> None:
        self.clients: dict[_CacheKey, dict[str, Any]] = {}
        self.closed = False


# Inside scoped_connections: that block's own clients (not shared).
_scope_connections: contextvars.ContextVar[_Scope | None] = contextvars.ContextVar(
    "scope_connections", default=None
)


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
    """YAML with only ``true`` and ``false`` as booleans (as in YAML 1.2), so ``off``/``on`` are names.

    A key repeated in one mapping is an error rather than the last one winning,
    also inside a ``<<`` merge source; a mapping's own key may still replace a
    merged one.
    """

    def __init__(self, stream: Any) -> None:
        super().__init__(stream)
        self._checked: set[int] = set()

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        self._check_duplicates(node)
        return super().construct_mapping(node, deep)

    def _check_duplicates(self, node: yaml.MappingNode) -> None:
        # each mapping once, before PyYAML flattens merged keys into it
        if id(node) in self._checked:
            return
        self._checked.add(id(node))
        seen: set[Any] = set()
        for key_node, value_node in node.value:
            if key_node.tag == _MERGE_TAG:
                merged = (
                    value_node.value if isinstance(value_node, yaml.SequenceNode) else [value_node]
                )
                for source in merged:
                    if isinstance(source, yaml.MappingNode):
                        self._check_duplicates(source)
                continue
            if not isinstance(key_node, yaml.ScalarNode):
                continue
            key = self.construct_object(key_node)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    "while reading a mapping",
                    node.start_mark,
                    f"found a duplicate key {key!r}",
                    key_node.start_mark,
                )
            seen.add(key)


_MERGE_TAG = "tag:yaml.org,2002:merge"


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
    except UnicodeError as exc:
        raise ConfigError(f"model config {path} is not valid UTF-8: {exc}") from exc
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
    *, trust_project_config: bool = True, project_dir: Path | None = None
) -> list[Path]:
    """The model config files that exist, lowest priority first.

    The user file (``~/.config/nooa/model_config.yaml``), then the project's
    (``<project>/.nooa/model_config.yaml``, only if ``trust_project_config`` is
    true; ``project_dir`` is that ``.nooa`` directory, found from the current
    directory when ``None``), then the files in ``NOOA_MODEL_CONFIG``. A file
    listed twice keeps its highest-priority place.
    """
    from nooa.layered_config import layered_paths

    return layered_paths(
        MODEL_CONFIG_FILE,
        MODEL_CONFIG_ENV,
        project_dir=project_dir,
        include_project=trust_project_config,
    )


def old_config_hint(*, trust_project_config: bool = True, project_dir: Path | None = None) -> str:
    """A sentence naming old ``llm_config.yaml`` files that are not read, or ``""`` when none.

    Only the places a ``model_config.yaml`` would be read from are looked at
    (the user directory and, if ``trust_project_config``, the project's).
    """
    from nooa.paths import get_project_dir, get_user_dir

    places = [get_user_dir(_OLD_CONFIG_FILE)]
    if trust_project_config:
        places.append(
            project_dir / _OLD_CONFIG_FILE
            if project_dir is not None
            else get_project_dir(_OLD_CONFIG_FILE)
        )
    found = [str(path) for path in places if path.is_file()]
    if not found:
        return ""
    return (
        f"found {', '.join(found)}, which is no longer read: models are now read from "
        f"{MODEL_CONFIG_FILE}, in another format, so set them up again with `nooa connect`"
    )


_OLD_CONFIG_ENV = "NEMO_OO_LLM_CONFIG"
_warned_old_env: set[str] = set()


def _warn_old_config_env() -> None:
    """Log once per value when only the old ``NEMO_OO_LLM_CONFIG`` variable is set."""
    value = os.environ.get(_OLD_CONFIG_ENV)
    if not value or os.environ.get(MODEL_CONFIG_ENV) or value in _warned_old_env:
        return
    _warned_old_env.add(value)
    logger.warning(
        "%s is set but no longer read; models are read from %s files: set %s to them "
        "(comma-separated), or set the models up again with `nooa connect`",
        _OLD_CONFIG_ENV,
        MODEL_CONFIG_FILE,
        MODEL_CONFIG_ENV,
    )


def read_llm_config(
    config: str | os.PathLike[str] | Iterable[str | os.PathLike[str]] | None = None,
    *,
    trust_project_config: bool = True,
) -> dict[str, Any]:
    """Read the ``models:`` entries of the config files, lowest priority first.

    Without ``config`` the standard files are read (see the module
    docstring); the project's file only if ``trust_project_config`` is true.
    A later file replaces whole entries of an earlier one; a ``null`` entry
    removes the alias. Entries are returned as written, not validated. A file
    that can't be read or parsed is a ``ConfigError`` naming it.
    """
    if config is None:
        _warn_old_config_env()
        files = model_config_files(trust_project_config=trust_project_config)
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
    alias: str, config: ConfigSource | None, trust_project_config: bool
) -> Mapping[str, Any]:
    entries: Mapping[str, Any]
    if isinstance(config, Mapping):
        entries = cast("Mapping[str, Any]", config)
    else:
        entries = read_llm_config(config, trust_project_config=trust_project_config)
    if alias not in entries or entries[alias] is None:
        known = ", ".join(sorted(str(name) for name in entries)) or "none"
        message = f"no model config entry named {alias!r}; configured models: {known}"
        hint = old_config_hint(trust_project_config=trust_project_config) if not entries else ""
        raise ConfigError(f"{message}; {hint}" if hint and config is None else message)
    return entries[alias]


# ---- entries ----

_LOADERS: dict[str, tuple[str, str]] = {
    "llm": ("an LLM adapter", "load_llm"),
    "decision": ("a decision adapter", "load_decision_model"),
}


def _check_kind(alias: str, entry: Mapping[str, Any], kind: AdapterKind) -> None:
    """Raise ``ConfigError`` when the entry's adapter is not of ``kind``, naming the right loader.

    An entry without a known adapter name is left to ``_parse_entry``.
    """
    name = entry.get("adapter") if isinstance(entry, Mapping) else None
    try:
        spec = adapter_spec(name) if isinstance(name, str) else None
    except ModelError:
        return
    if spec is None or spec.kind == kind:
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
    if model is not None and any(
        error.get("type") == "extra_forbidden" and len(error.get("loc", ())) == 1
        for error in errors
    ):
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
    adapter's config schema rejects are ``ConfigError``s; the message for an
    unknown key lists the allowed ones. Nothing is built.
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
        message = _validation_message(exc, Capabilities)
        raise _fail(alias, f"invalid capabilities: {message}") from exc

    raw = {key: value for key, value in entry.items() if key not in RESERVED_KEYS}
    try:
        settings = settings_model.model_validate({**raw, **(overrides or {})})
    except ValidationError as exc:
        raise _fail(
            alias,
            f"invalid settings for adapter {name}: {_validation_message(exc, settings_model)}",
        ) from exc
    return _Entry(alias=alias, adapter=name, settings=settings, capabilities=capabilities)


# ---- loading ----


def _endpoint(entry: _Entry) -> str | None:
    """The entry's endpoint address (its adapter's endpoint setting), or ``None`` for the default."""
    spec = adapter_spec(entry.adapter)
    return getattr(entry.settings, spec.endpoint, None) if spec.endpoint else None


def _connection_values(entry: _Entry) -> tuple[tuple[str, str], ...]:
    """The values of the settings the adapter declares in ``connection_settings``, as JSON.

    The loader knows no adapter's setting names: each adapter class names
    the settings whose values must not be shared between loads (such as
    its API key variable or client headers). A value is written as sorted
    JSON, so equal mappings in any order are equal.
    """
    adapter_class, settings_model = load_adapter_classes(entry.adapter)
    names = tuple(getattr(adapter_class, "connection_settings", ()))
    unknown = [name for name in names if name not in settings_model.model_fields]
    if unknown:
        raise _fail(
            entry.alias,
            f"adapter {entry.adapter} declares connection settings it does not have: "
            f"{', '.join(unknown)}",
        )
    values = entry.settings.model_dump(mode="json", include=set(names))
    return tuple((name, json.dumps(values[name], sort_keys=True)) for name in sorted(names))


def _limiter_key(entry: _Entry) -> str:
    """The limiter key of an entry: adapter, endpoint address, provider model id and connection settings.

    Entries that call the same model at the same address with the same
    values of the adapter's ``connection_settings`` share it, whatever
    their alias or other settings. It never holds a secret: those values
    go in only as a digest (and not at all when none is set), API keys are
    not part of it, and the address goes in without credentials, query or
    fragment (``public_endpoint``).
    """
    model = getattr(entry.settings, adapter_spec(entry.adapter).model, None)
    key = f"{entry.adapter}|{public_endpoint(_endpoint(entry)) or 'default'}|{model}"
    values = _connection_values(entry)
    if all(value in ("null", "{}", "[]", '""') for _, value in values):
        return key
    digest = hashlib.sha256(json.dumps(values).encode()).hexdigest()[:16]
    return f"{key}|{digest}"


def _connection_key(entry: _Entry) -> _ConnectionKey:
    """The key of an entry's shared HTTP clients: adapter, endpoint address, connection settings.

    Loads with the same key share clients (and so their cookies), whatever
    their model or other settings; entries whose values of the adapter's
    ``connection_settings`` differ get their own. It stays in this process
    (it is never logged or stored), so it keeps the whole address and the
    values: entries whose addresses differ only in credentials or query get
    their own clients.
    """
    return (entry.adapter, _endpoint(entry) or "default", _connection_values(entry))


def _shared_options(entry: _Entry) -> dict[str, Any]:
    """The cached adapter options for ``entry``'s endpoint, built on first use; ``{}`` if none.

    An async client belongs to the event loop that first uses it, so a load
    in a running loop gets the clients of that loop only: a load in another
    loop (a second ``asyncio.run``) builds its own. Clients of a loop that
    has closed are dropped. Inside ``scoped_connections`` a client the
    shared cache lacks is built into that scope's own cache, which the scope
    closes at its end. A load after the scope ended (in a task it started)
    uses the shared cache.
    """
    factory = load_connection_factory(entry.adapter)
    if factory is None:
        return {}
    key = (_connection_key(entry), _running_loop())
    with _connections_lock:
        _drop_closed_loops(_connections)
        scope = _scope_connections.get()
        cache = scope.clients if scope is not None and not scope.closed else None
        options = _connections.get(key)
        if options is None and cache is not None:
            options = cache.get(key)
        if options is None:
            try:
                options = dict(factory())
            except Exception as exc:  # a factory that fails without ModelError
                raise _fail(
                    entry.alias, f"adapter {entry.adapter} could not build its HTTP clients: {exc}"
                ) from exc
            (cache if cache is not None else _connections)[key] = options
    return options


def _running_loop() -> asyncio.AbstractEventLoop | None:
    """The running event loop, or ``None`` outside one."""
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _drop_closed_loops(cache: dict[_CacheKey, dict[str, Any]]) -> None:
    """Remove the clients of event loops that have closed from the cache; nothing is closed.

    An ``LLM`` loaded in that loop keeps its clients and may still send with
    its blocking one, so they stay open; an async client of a closed loop
    can't be closed any more anyway. The caller holds ``_connections_lock``.
    """
    for key in [key for key in cache if key[1] is not None and key[1].is_closed()]:
        del cache[key]


async def close_llm_connections() -> None:
    """Close every cached HTTP client and empty the cache; hosts call it at shutdown.

    ``LLM``s loaded before can't send after this; a load after it builds
    new clients. Every client is closed even when one fails or the close is
    cancelled; then the cancellation is raised, else the first failure.
    """
    with _connections_lock:
        _drop_closed_loops(_connections)
        cached = list(_connections.values())
        _connections.clear()
    await _close_options(cached)


@contextlib.asynccontextmanager
async def scoped_connections() -> AsyncIterator[None]:
    """Close, on exit, only the HTTP clients that loads inside the block built.

    Loads inside the block (and in tasks it starts) reuse the shared
    clients, which stay open and cached; a client the shared cache lacks
    is built for the block alone and closed at its end. Loads elsewhere
    (a host's other tasks) don't see the block and use the shared cache.
    A load that a task started in the block makes after the block ended
    uses the shared cache. For a caller that loads models for a short task
    in a process that may host other models, such as Connect's checks.
    """
    scope = _Scope()
    token = _scope_connections.set(scope)
    try:
        yield
    finally:
        _scope_connections.reset(token)
        with _connections_lock:
            scope.closed = True
            cached = list(scope.clients.values())
            scope.clients.clear()
        await _close_options(cached)


async def _close_options(cached: list[dict[str, Any]]) -> None:
    """Close the clients of each cached options mapping; then raise a cancellation, else the first failure."""
    first: BaseException | None = None
    cancelled: asyncio.CancelledError | None = None
    for options in cached:
        for client in options.values():
            try:
                if callable(getattr(client, "aclose", None)):
                    await client.aclose()
                elif callable(getattr(client, "close", None)):
                    client.close()
            except asyncio.CancelledError as exc:
                cancelled = cancelled or exc
            except Exception as exc:
                first = first or exc
    if cancelled is not None:
        raise cancelled
    if first is not None:
        raise first


def _build_adapter(parsed: _Entry) -> Any:
    """Build the adapter of a validated entry with its shared connections.

    A failure of the constructor keeps its ``ModelError`` subclass, with the model named.
    """
    alias = parsed.alias
    adapter_class, _ = load_adapter_classes(parsed.adapter)
    options = _shared_options(parsed)
    try:
        adapter = adapter_class(parsed.settings, parsed.capabilities, **options)
    except ModelError as exc:
        raise type(exc)(f"model {alias!r}: {exc.message}", retry_after=exc.retry_after) from exc
    except Exception as exc:  # a constructor that rejects its input without ModelError
        raise _fail(alias, f"adapter {parsed.adapter} could not be built: {exc}") from exc
    return adapter


def _load_entry(
    entry: Mapping[str, Any],
    /,
    *,
    alias: str = "<entry>",
    require: Requirements | Need | None = None,
    retry: RetrySettings | None = None,
    limiter: Limiter | None = None,
    usage: UsageCounter | None = None,
    **settings: Any,
) -> LLM:
    """Build a checked ``LLM`` from one config entry; see ``load_llm``."""
    _check_kind(alias, entry, "llm")
    parsed = _parse_entry(entry, alias=alias, overrides=settings)
    check_requirements(require, parsed.capabilities, alias=alias)
    adapter = _build_adapter(parsed)
    try:
        return LLM(
            adapter,
            model=getattr(parsed.settings, adapter_spec(parsed.adapter).model),
            endpoint=_endpoint(parsed),
            reasoning_level=getattr(parsed.settings, "reasoning_level", None),
            retry=retry,
            limiter=limiter,
            limiter_key=None if limiter is None else _limiter_key(parsed),
            usage=usage,
        )
    except ModelError as exc:
        raise type(exc)(f"model {alias!r}: {exc.message}", retry_after=exc.retry_after) from exc
    except Exception as exc:  # such as an endpoint address urlsplit can't read
        raise _fail(alias, f"the LLM could not be built: {exc}") from exc


def load_llm(
    alias: str,
    *,
    require: Requirements | Need | None = None,
    config: ConfigSource | None = None,
    trust_project_config: bool = True,
    retry: RetrySettings | None = None,
    limiter: Limiter | None = None,
    usage: UsageCounter | None = None,
    **settings: Any,
) -> LLM:
    """Load the model ``alias`` from the model config, checked against ``require``.

    ``config`` is where the entry is read: ``None`` for the standard files,
    a path or several paths (lowest priority first), or a mapping of alias to
    entry (``config={alias: entry}`` loads one entry directly).
    ``trust_project_config`` says whether the standard files include the
    project's; pass ``False`` for an untrusted workspace, as a cloned project
    could otherwise redefine an alias and so decide where requests and API
    keys go.

    ``**settings`` are adapter settings, such as ``reasoning_level``,
    ``max_output_tokens`` or ``temperature``, merged over the entry's
    (top-level keys) and validated by the adapter's config schema; an unknown
    key fails and the message lists the allowed keys. A keyword given as
    ``None`` is not given: the entry's value (or the adapter's default)
    applies, so hosts can pass an unset ``reasoning_level`` straight through.
    The adapter checks them
    against the capabilities when it is built. Unmet ``require`` and every
    other problem are ``ConfigError``s naming the model; the endpoint is not
    contacted.
    Overriding entry values (including the endpoint or model) is the
    caller's responsibility: the capabilities are not adjusted, and a mismatch
    shows up as the provider's error at call time.

    An SDK adapter gets the HTTP clients cached for its adapter, endpoint
    address and values of its ``connection_settings`` (see
    ``close_llm_connections``). ``retry`` tunes the ``LLM``'s retries. The
    ``LLM``'s ``model`` and ``endpoint`` are the entry's provider model id and
    endpoint address. ``limiter`` (default ``None``: no admission limit) is
    shared admission control under a key made of the adapter, endpoint
    address (without credentials, query or fragment), provider model id
    and a digest of the values of its ``connection_settings``. ``usage``
    (default ``None``: the current counter, if any) is the ``UsageCounter``
    the ``LLM`` adds the token usage of its replies to.
    """
    entry = _find_entry(alias, config, trust_project_config)
    given = {key: value for key, value in settings.items() if value is not None}
    return _load_entry(
        entry, alias=alias, require=require, retry=retry, limiter=limiter, usage=usage, **given
    )


def _load_decision_entry(
    entry: Mapping[str, Any],
    /,
    *,
    alias: str = "<entry>",
    require: Requirements | Need | None = None,
    retry: RetrySettings | None = None,
    limiter: Limiter | None = None,
    **settings: Any,
) -> DecisionModel:
    """Build a checked ``DecisionModel`` from one config entry; see ``load_decision_model``."""
    _check_kind(alias, entry, "decision")
    parsed = _parse_entry(entry, alias=alias, overrides=settings)
    check_requirements(require, parsed.capabilities, alias=alias)
    adapter = _build_adapter(parsed)
    try:
        return DecisionModel(
            adapter,
            model=getattr(parsed.settings, adapter_spec(parsed.adapter).model),
            retry=retry,
            limiter=limiter,
            limiter_key=None if limiter is None else _limiter_key(parsed),
        )
    except ModelError as exc:
        raise type(exc)(f"model {alias!r}: {exc.message}", retry_after=exc.retry_after) from exc
    except Exception as exc:  # such as an endpoint address urlsplit can't read
        raise _fail(alias, f"the decision model could not be built: {exc}") from exc


def load_decision_model(
    alias: str,
    *,
    require: Requirements | Need | None = None,
    config: ConfigSource | None = None,
    trust_project_config: bool = True,
    retry: RetrySettings | None = None,
    limiter: Limiter | None = None,
    **settings: Any,
) -> DecisionModel:
    """Load the decision model ``alias`` from the model config, checked against ``require``.

    The entry is found as for ``load_llm`` and must name a decision adapter
    (``systemone-decisions`` or ``openai-decisions``); an LLM entry is a
    ``ConfigError`` that says to use ``load_llm``. ``**settings`` (such as
    ``timeout``) are merged over the entry's settings and validated by the
    adapter's config schema; a keyword given as ``None`` is not given, as
    for ``load_llm``. The ``capabilities:`` block says which images a
    request may carry; ``require`` may ask for ``Need.IMAGES``. Every problem
    is a ``ConfigError`` naming the model; the endpoint is not contacted.
    Overriding entry values (including the endpoint or model) is the
    caller's responsibility: the capabilities are not adjusted, and a mismatch
    shows up as the provider's error at call time.

    Connections are shared, and ``retry`` and ``limiter`` work as for
    ``load_llm``. The default ``RetrySettings()`` retries transient failures
    and timeouts up to 3 times (rate limits up to 3 more); for the
    ``nooa.decisions`` client's single retry pass
    ``retry=RetrySettings(max_retries=1, rate_limit_extra_retries=0)``.
    """
    entry = _find_entry(alias, config, trust_project_config)
    given = {key: value for key, value in settings.items() if value is not None}
    return _load_decision_entry(
        entry, alias=alias, require=require, retry=retry, limiter=limiter, **given
    )
