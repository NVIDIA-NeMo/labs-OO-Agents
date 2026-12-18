# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write one model entry into an LLM config file, with its optional preferences as comments.

``write_entry`` saves ``alias`` in a ``model_config.yaml`` (under ``models:``)
the way the loader reads it. The entry is emitted in this order: ``adapter:``,
the settings, ``reasoning_settings:`` when the model has per-level settings,
``capabilities:``, then the optional preferences, each a commented line with
its default::

    models:
      qwen3:
        adapter: openai-chat
        model: Qwen/Qwen3-32B
        base_url: http://localhost:8000/v1
        api_key_env: null
        reasoning_settings:
          'off':
            extra_body:
              chat_template_kwargs:
                enable_thinking: false
          'on':
            extra_body:
              chat_template_kwargs:
                enable_thinking: true
        capabilities:
          reasoning_levels: ['off', 'on']
        # Optional preferences (defaults shown):
        # temperature: null  # 0 to 2

A preference of a nested setting (``reasoning.summary``) is written as
nested comments (``# reasoning:`` then ``#   summary: null``), so
uncommenting its lines gives valid YAML.

Before anything is written, the entry must load with ``load_llm`` (or
``load_decision_model`` for a decision adapter), and so must the entry with
any one preference line uncommented. Loading never contacts the endpoint;
when the entry's API key variable is not set, the check loads with a
placeholder key in a temporary variable of this process instead.

Only the text of this alias is replaced: other entries and comments stay as
they are, an existing entry of the alias is replaced whole (with the
preference comments written for it), and the file is replaced atomically
under its write lock. ``expected`` (from ``alias_target``) is what the user
saw when agreeing to the change: the save fails if the file's entry for the
alias differs by then.
"""

from __future__ import annotations

import asyncio
import os
import secrets
import stat
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from nooa.llm.connect._types import Preference
from nooa.llm.errors import ConfigError
from nooa.llm.loader import (
    RESERVED_KEYS,
    compose_config_text,
    load_decision_model,
    load_llm,
    parse_config_text,
    read_llm_config,
    scoped_connections,
)
from nooa.llm.registry import adapter_spec, load_adapter_classes

__all__ = [
    "ALIAS_MISSING",
    "PREFERENCES_HEADER",
    "WriteError",
    "alias_target",
    "check_entry",
    "registry_write_lock",
    "render_entry",
    "write_entry",
]

PREFERENCES_HEADER = "# Optional preferences (defaults shown):"
ALIAS_MISSING: Any = object()
"""``alias_target``'s value for an alias the file doesn't have: the save must add it."""

_KEY_PREFIX = "NOOA_CONNECT_CHECK_"
_LAST_KEYS = (*RESERVED_KEYS, "reasoning_settings")
"""The keys written after the settings (``adapter`` first, the others last)."""


class WriteError(ValueError):
    """The config file can't be updated: not a valid file, changed meanwhile, or anchors."""


def alias_target(models: Mapping[str, Any], alias: str) -> Any:
    """A copy of ``models[alias]``, the value the user agreed to replace; pass it as ``expected``.

    ``ALIAS_MISSING`` when the alias is not there (unlike an alias set to
    ``null``). Don't serialize or show the value: hand-written entries may
    hold secrets.
    """
    return deepcopy(models[alias]) if alias in models else ALIAS_MISSING


@contextmanager
def registry_write_lock(path: str | os.PathLike[str]) -> Iterator[Path]:
    """Hold the write lock of the config file ``path``; yield the resolved path.

    The lock is a ``.<name>.lock`` file next to it. ``write_entry`` takes it
    itself; don't call ``write_entry`` while holding it.
    """
    from nooa._filelock import file_write_lock

    with file_write_lock(Path(path)) as resolved:
        yield resolved


# ---- rendering ----


def _plain(value: Any) -> Any:
    """``value`` as plain YAML data: mappings become dicts, tuples lists."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


class _EntryDumper(yaml.SafeDumper):
    """Block YAML, with lists of plain values on one line (``[json_schema, json_object]``)."""


def _represent_list(dumper: yaml.SafeDumper, data: list[Any]) -> yaml.Node:
    flat = all(isinstance(item, (str, int, float, bool)) or item is None for item in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flat or None)


_EntryDumper.add_representer(list, _represent_list)


def _ordered(entry: Mapping[str, Any]) -> dict[str, Any]:
    """The entry in written order: adapter, settings, reasoning_settings, capabilities."""
    ordered = {"adapter": entry.get("adapter")}
    ordered.update({key: value for key, value in entry.items() if key not in _LAST_KEYS})
    for key in ("reasoning_settings", "capabilities"):
        if key in entry:
            ordered[key] = entry[key]
    return _plain(ordered)


def _flow(value: Any) -> str:
    """``value`` as one line of YAML."""
    try:
        text = yaml.safe_dump(
            _plain(value), default_flow_style=True, allow_unicode=True, width=1_000_000
        ).strip()
    except yaml.YAMLError as exc:
        raise ConfigError(f"preference value {value!r} is not plain YAML data") from exc
    if text.endswith("\n..."):
        text = text[: -len("\n...")]
    elif text == "...":
        text = ""
    if "\n" in text:
        raise ConfigError(f"preference value {value!r} does not fit on one line")
    return text


def _preference_path(preference: Preference) -> list[str]:
    """The setting names from the entry down to the preference (``reasoning.summary``: two)."""
    return preference.key.split(".")


def _preference_lines(preferences: Sequence[Preference]) -> tuple[list[str], list[list[int]]]:
    """The comment lines of ``preferences`` and, per preference, the lines that set it.

    A dotted key is written as nested YAML, one commented line per level
    (``# reasoning:`` then ``#   summary: null``); consecutive preferences
    under the same parent share its line. Uncommenting the lines of one
    preference (its parents' and its own) gives the entry with that setting.
    """
    lines: list[str] = []
    owned: list[list[int]] = []
    parents: list[tuple[str, int]] = []  # the open parent names and their line numbers
    for preference in preferences:
        path = _preference_path(preference)
        shared = 0
        while (
            shared < len(parents) and shared < len(path) - 1 and parents[shared][0] == path[shared]
        ):
            shared += 1
        parents = parents[:shared]
        for depth in range(shared, len(path) - 1):
            parents.append((path[depth], len(lines)))
            lines.append(f"# {'  ' * depth}{path[depth]}:")
        note = " ".join(preference.note.split())
        line = f"# {'  ' * (len(path) - 1)}{path[-1]}: {_flow(preference.default)}"
        owned.append([number for _, number in parents] + [len(lines)])
        lines.append(f"{line}  # {note}" if note else line)
    return lines, owned


def render_entry(
    alias: str, entry: Mapping[str, Any], preferences: Sequence[Preference] = ()
) -> str:
    """The YAML text of ``alias: entry`` at indent 0, preferences as comments; no checks."""
    try:
        dumped = yaml.dump(
            {alias: _ordered(entry)},
            Dumper=_EntryDumper,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        ).rstrip("\n")
    except yaml.YAMLError as exc:
        raise ConfigError(f"model {alias!r}: the entry is not plain YAML data: {exc}") from exc
    lines = dumped.splitlines()
    if preferences:
        lines.append("  " + PREFERENCES_HEADER)
        lines.extend("  " + line for line in _preference_lines(preferences)[0])
    return "\n".join(lines) + "\n"


def _uncommented(text: str, preferences: Sequence[Preference], index: int) -> str:
    """``text`` with the lines of preference ``index`` (0-based) uncommented."""
    lines = text.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.strip() == PREFERENCES_HEADER)
    for offset in _preference_lines(preferences)[1][index]:
        number = start + 1 + offset
        line = lines[number]
        indent = len(line) - len(line.lstrip(" "))
        lines[number] = line[:indent] + line[indent + 2 :]
    return "".join(lines)


# ---- checks ----


def _api_key_env(adapter: str, entry: Mapping[str, Any]) -> str | None:
    _, settings = load_adapter_classes(adapter)
    field = settings.model_fields.get("api_key_env")
    if field is None:
        return None
    value = entry.get("api_key_env", field.get_default(call_default_factory=True))
    return value if isinstance(value, str) else None


@contextmanager
def _placeholder_key(adapter: str, entry: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """Load settings that stand in for an unset API key variable; ``{}`` if it is set.

    The placeholder lives in a new variable of this process while the check
    loads, and is removed after; the user's variables are never changed.
    """
    name = _api_key_env(adapter, entry)
    if name is None or os.environ.get(name):
        yield {}
        return
    variable = _KEY_PREFIX + secrets.token_hex(8).upper()
    os.environ[variable] = "connect-write-check"
    try:
        yield {"api_key_env": variable}
    finally:
        os.environ.pop(variable, None)


def _load(alias: str, entry: Mapping[str, Any]) -> None:
    """Load ``entry`` as the runtime would (no network); ``ConfigError`` if it doesn't load."""
    name = entry.get("adapter")
    if not isinstance(name, str):
        load_llm(alias, config={alias: entry})  # raises the loader's message
        raise ConfigError(f"model {alias!r}: the entry has no adapter: name")
    kind = adapter_spec(name).kind
    with _placeholder_key(name, entry) as settings:
        if kind == "decision":
            load_decision_model(alias, config={alias: entry}, **settings)
        else:
            load_llm(alias, config={alias: entry}, **settings)


def _check_preferences(
    alias: str, entry: Mapping[str, Any], preferences: Sequence[Preference]
) -> None:
    name = entry["adapter"]
    _, settings_model = load_adapter_classes(name)
    seen: set[str] = set()
    for preference in preferences:
        key = preference.key
        if key in seen:
            raise ConfigError(f"model {alias!r}: preference {key} is listed twice")
        seen.add(key)
        top = _preference_path(preference)[0]
        if top in RESERVED_KEYS:
            raise ConfigError(f"model {alias!r}: {top} can't be an optional preference")
        if top not in settings_model.model_fields:
            raise ConfigError(
                f"model {alias!r}: preference {key} is not a setting of adapter {name}"
            )
        if top in entry:
            raise ConfigError(
                f"model {alias!r}: preference {key} is already set in the entry; "
                "write it as a setting or as a preference, not both"
            )


async def check_entry(
    alias: str, entry: Mapping[str, Any], preferences: Sequence[Preference] = ()
) -> str:
    """Check that ``entry`` and each preference uncommented load; return the rendered text.

    Raises ``ConfigError`` for an entry the loader refuses (no ``adapter:``,
    an unknown key, capabilities the adapter can't send...), for a preference that is not a setting of the adapter, is
    already set, or makes the entry fail to load when uncommented. Nothing
    is sent; HTTP clients the check builds are closed again.
    """
    if not isinstance(entry, Mapping):
        raise ConfigError(f"model {alias!r}: the entry must be a mapping")
    text = render_entry(alias, entry, preferences)
    async with scoped_connections():
        written = parse_config_text(text)[alias]
        if written != _ordered(entry):
            raise ConfigError(f"model {alias!r}: the entry does not read back as written")
        _load(alias, written)
        _check_preferences(alias, written, preferences)
        for index, preference in enumerate(preferences):
            variant = parse_config_text(_uncommented(text, preferences, index))[alias]
            try:
                _load(alias, variant)
            except ConfigError as exc:
                raise ConfigError(
                    f"model {alias!r}: preference {preference.key} does not load when "
                    f"uncommented: {exc.message}"
                ) from exc
    return text


# ---- the file ----


def _content_end(node: yaml.Node) -> yaml.Mark:
    """Where a node's content ends; a block mapping's own end includes the comments after it."""
    if isinstance(node, yaml.MappingNode) and node.value and not node.flow_style:
        return _content_end(node.value[-1][1])
    if isinstance(node, yaml.SequenceNode) and node.value and not node.flow_style:
        return _content_end(node.value[-1])
    return node.end_mark


def _skip_entry_comments(lines: list[str], start: int, alias_indent: int) -> int:
    """The first line after ``start`` that is not a comment indented deeper than the alias."""
    index = start
    while index < len(lines):
        line = lines[index]
        stripped = line.lstrip(" ")
        if not stripped.startswith("#") or len(line) - len(stripped) <= alias_indent:
            break
        index += 1
    return index


def _splice(source: str, alias: str, block: str) -> str:
    """``source`` with ``alias`` under ``models:`` replaced by (or added as) ``block``."""
    if any(isinstance(token, (yaml.AnchorToken, yaml.AliasToken)) for token in yaml.scan(source)):
        raise WriteError("the file uses YAML anchors or aliases; expand them before saving")
    document = compose_config_text(source)
    models = None
    if document is not None:
        models = next((value for key, value in document.value if key.value == "models"), None)
    indent = (
        models.start_mark.column if isinstance(models, yaml.MappingNode) and models.value else 2
    )
    indented = "".join(
        " " * indent + line if line.strip() else line for line in block.splitlines(True)
    )
    lines = source.splitlines(keepends=True)
    if models is None:
        separator = "" if not source or source.endswith("\n") else "\n"
        return source + separator + "models:\n" + indented
    if isinstance(models, yaml.ScalarNode):  # "models:" with no value
        return source[: models.start_mark.index] + "\n" + indented + source[models.end_mark.index :]
    if not isinstance(models, yaml.MappingNode) or models.flow_style:
        raise WriteError("models: is written inline; write it as a block mapping before saving")
    found = next(((key, value) for key, value in models.value if key.value == alias), None)
    if found is not None:
        key, value = found
        end = _content_end(value)
        end_line = _skip_entry_comments(lines, end.line + bool(end.column), indent)
        return "".join(lines[: key.start_mark.line]) + indented + "".join(lines[end_line:])
    end = _content_end(models)
    insertion_line = _skip_entry_comments(lines, end.line + bool(end.column), indent)
    head = "".join(lines[:insertion_line])
    prefix = "" if not head or head.endswith("\n") else "\n"
    return head + prefix + indented + "".join(lines[insertion_line:])


def _save(path: Path, alias: str, entry: dict[str, Any], block: str, expected: Any) -> None:
    with registry_write_lock(path) as path:
        original = path.read_bytes() if path.exists() else None
        mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o600
        newline = "\r\n" if original and b"\r\n" in original else "\n"
        source = (original or b"").decode("utf-8").replace("\r\n", "\n")
        try:
            data = parse_config_text(source)
        except yaml.YAMLError as exc:
            raise WriteError(f"{path} is not valid YAML: {exc}") from exc
        data = {} if data is None else data
        if not isinstance(data, dict) or not isinstance(data.get("models") or {}, dict):
            raise WriteError(f"{path} must be a mapping with a models: mapping")
        current = data.get("models") or {}
        if expected is ALIAS_MISSING:
            unchanged = alias not in current
        else:
            unchanged = alias in current and current[alias] == expected
        if not unchanged:
            raise WriteError(
                f"the entry {alias!r} changed since it was reviewed; reload and confirm again"
            )
        text = _splice(source, alias, block)
        wanted = {**data, "models": {**current, alias: entry}}
        if parse_config_text(text) != wanted:
            raise WriteError("could not update the entry without changing the rest of the file")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",  # line endings are converted here
                dir=path.parent,
                prefix=path.name + ".",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(text.replace("\n", newline))
                os.chmod(temporary.name, mode)
                temporary.flush()
                os.fsync(temporary.fileno())
            if read_llm_config(temporary_path).get(alias) != entry:
                raise WriteError("the saved entry does not read back as the checked one")
            if (path.read_bytes() if path.exists() else None) != original:
                raise WriteError(f"{path} changed during the save; reload and try again")
            os.replace(temporary_path, path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


async def write_entry(
    path: str | os.PathLike[str],
    alias: str,
    entry: Mapping[str, Any],
    *,
    expected: Any,
    preferences: Sequence[Preference] = (),
) -> None:
    """Save ``entry`` as ``alias`` in the LLM config file ``path``, with ``preferences`` as comments.

    ``expected`` is ``alias_target(models, alias)`` from when the user agreed
    to the change; the save fails with ``WriteError`` if the file's entry
    differs now (never retry on your own: ask the user again). The entry and
    each preference are checked first (``check_entry``; ``ConfigError``).
    Then only the alias's text is replaced, under the file's write lock;
    the result must read back through ``read_llm_config`` as the entry, and
    the file is replaced atomically, keeping its permissions and line
    endings. A file with YAML anchors, an inline ``models:`` mapping or
    invalid YAML is a ``WriteError``.
    """
    block = await check_entry(alias, entry, preferences)
    await asyncio.to_thread(_save, Path(path), alias, _ordered(entry), block, expected)
