# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The workspace's settings: behaviour settings, skill directories, and persistence.

One layered ``settings.yaml`` holds them for every interactive host:
the user file, the project ``.nooa/`` file and the files ``NEMO_OO_SETTINGS``
names, highest priority last (``load_settings_layers``). Atom reads and
writes its ``atom`` section. The TUI and ``nooa-acp`` keep using
``coding``, the section Atom used to share with them: the first time Atom
reads a settings file that has ``coding`` and no ``atom``, it copies one to
the other (``copy_coding_settings``), and from then on each section changes
on its own.
"""

from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import Iterable, Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from nooa.layered_config import load_layered_yaml
from nooa.workspace_trust import is_trusted, untrusted_notice

SETTINGS_FILENAME = "settings.yaml"
SETTINGS_ENV_VAR = "NEMO_OO_SETTINGS"
SETTINGS_SECTION = "atom"
"""The ``settings.yaml`` section that holds Atom's settings."""
CODING_SECTION = "coding"
"""The section the TUI and ``nooa-acp`` read, which Atom copies from once."""
logger = logging.getLogger(__name__)

_LEGACY_CONFIG_FILENAME = "config.toml"
_WORKSPACE_SKILL_DIRS = (
    Path(".agents/skills"),
    Path(".cursor/skills"),
    Path(".claude/skills"),
    Path(".claude/commands"),
)
_USER_SKILL_DIRS = (
    Path(".agents/skills"),
    Path(".claude/skills"),
    Path(".claude/commands"),
)
_LLM_CONFIG = Path(".nooa/llm_config.yaml")


def load_skills_dirs(
    workspace: str | Path,
    *,
    explicit: Iterable[str | Path] = (),
    trusted: bool | None = None,
) -> list[Path]:
    """Return existing skill roots for one Atom workspace.

    ``atom.additional_skills_dirs`` is preferred; the legacy
    ``tui.additional_skills_dirs`` is read when it is absent. Relative
    configured paths are resolved against the active workspace, not the ACP
    server process's checkout.

    ``trusted`` defaults to ``nooa.workspace_trust.is_trusted(workspace)``.
    An untrusted workspace contributes no directory: its own skill
    directories, its project settings layer, its legacy ``config.toml`` and
    relative configured paths are left out. The user's own roots (``~/.claude/skills``
    ...) and the absolute paths of the user and ``NEMO_OO_SETTINGS`` layers stay.
    """
    root = Path(workspace).expanduser().resolve()
    if trusted is None:
        trusted = is_trusted(root)
    copy_coding_settings(root / ".nooa")
    settings = load_settings_layers(root / ".nooa", include_project=trusted)

    configured: list[str | Path] = list(_configured_skills_dirs(settings))
    if not trusted:
        configured = [path for path in configured if Path(path).expanduser().is_absolute()]
    # A workspace's old config.toml is still a workspace layer. Do not let an
    # unrelated user-level settings.yaml silently suppress it. A modern
    # workspace settings file supersedes the legacy file, and an explicit
    # NEMO_OO_SETTINGS file remains a full override.
    project_settings = _read_project_settings(root / ".nooa" / SETTINGS_FILENAME)
    # Presence of the key, not truthiness of its value: `additional_skills_dirs: []`
    # is an explicit "none", and treating it as absent silently resurrected the
    # legacy paths the user had just emptied.
    modern_key_set = any(
        isinstance(project_settings.get(section), Mapping)
        and "additional_skills_dirs" in project_settings[section]
        for section in (SETTINGS_SECTION, "tui")
    )
    if trusted and not os.environ.get(SETTINGS_ENV_VAR) and not modern_key_set:
        configured.extend(_legacy_project_paths(root / ".nooa" / _LEGACY_CONFIG_FILENAME))

    candidates: list[Path] = []
    candidates.extend(_resolve_configured(path, root) for path in explicit)
    candidates.extend(_resolve_configured(path, root) for path in configured)
    if trusted:
        candidates.extend(root / path for path in _WORKSPACE_SKILL_DIRS)
    candidates.extend(Path.home() / path for path in _USER_SKILL_DIRS)

    result: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        result.append(resolved)
    return result


def untrusted_workspace_notice(workspace: str | Path) -> str | None:
    """The message for the user when ``workspace`` is untrusted and has skills or model settings that are off.

    None when it is trusted, or has none of its own: no skill directory that
    ``load_skills_dirs`` leaves out, nothing in ``.nooa/skills`` and no
    ``.nooa/llm_config.yaml``.
    """
    root = Path(workspace).expanduser().resolve()
    if is_trusted(root):
        return None
    off = set(load_skills_dirs(root, trusted=True)) - set(load_skills_dirs(root, trusted=False))
    saved = root / ".nooa" / "skills"
    try:
        has_saved = saved.is_dir() and any(saved.iterdir())
    except OSError:
        has_saved = True  # unreadable: say skills are off rather than fail the session
    parts = []
    if off or has_saved:
        parts.append("skills")
    if (root / _LLM_CONFIG).is_file():
        parts.append("model settings")
    return untrusted_notice(root, " and ".join(parts)) if parts else None


def _configured_skills_dirs(settings: Mapping[str, Any]) -> list[str | Path]:
    """``atom.additional_skills_dirs``, else the legacy ``tui`` one."""
    atom = settings.get(SETTINGS_SECTION)
    section = (
        SETTINGS_SECTION
        if isinstance(atom, Mapping) and "additional_skills_dirs" in atom
        else "tui"
    )
    if section == "tui" and isinstance(settings.get("tui"), Mapping):
        if "additional_skills_dirs" in settings["tui"]:
            logger.warning(
                "Reading legacy tui.additional_skills_dirs; use atom.additional_skills_dirs"
            )
    return _setting_paths(settings, section)


def load_settings_layers(
    project_dir: Path | None = None, *, include_project: bool = True
) -> dict[str, Any]:
    """Merge every ``settings.yaml`` layer for the project ``.nooa`` directory *project_dir*.

    The user file, the project file and ``NEMO_OO_SETTINGS``, highest
    priority last (``nooa.layered_config.load_layered_yaml``).
    ``include_project=False`` leaves the project file out.
    """
    return load_layered_yaml(
        SETTINGS_FILENAME,
        SETTINGS_ENV_VAR,
        project_dir=project_dir,
        include_project=include_project,
    )


def _setting_paths(settings: Mapping[str, Any], section: str) -> list[str | Path]:
    value = settings.get(section)
    if not isinstance(value, Mapping):
        return []
    paths = value.get("additional_skills_dirs")
    if isinstance(paths, (str, Path)):
        return [paths]
    if not isinstance(paths, list):
        return []
    return [path for path in paths if isinstance(path, (str, Path))]


def _resolve_configured(path: str | Path, workspace: Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else workspace / candidate


def _read_project_settings(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        return {}
    import yaml

    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        logger.warning("Failed to read Atom settings %s: %s", path, exc)
        return {}
    return value if isinstance(value, Mapping) else {}


def _legacy_project_paths(path: Path) -> list[str | Path]:
    """Read the pre-settings-YAML ``[tui].libs_dirs`` compatibility key."""
    if not path.is_file():
        return []
    import tomllib

    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        logger.warning("Failed to read legacy Atom settings %s: %s", path, exc)
        return []
    tui = data.get("tui")
    if not isinstance(tui, Mapping):
        return []
    value = tui.get("libs_dirs")
    if isinstance(value, (str, list)):
        logger.warning(
            "Reading legacy config.toml tui.libs_dirs; use settings.yaml atom.additional_skills_dirs"
        )
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


@lru_cache(maxsize=1)
def _warn_ignored_agent_spec() -> None:
    """Report the process-wide agent-selection policy once despite repeated loads."""
    logger.warning(
        "Ignoring atom.agent_spec and tui.agent_spec in all settings layers "
        "(including user and project settings); select custom agents explicitly "
        "through the host CLI or AtomOptions overrides"
    )


def behavior_fields() -> frozenset[str]:
    from .options import AtomOptions

    return frozenset(AtomOptions.model_fields) - {
        "working_dir",
        "skills_dirs",
        "agent_spec",
    }


def load_settings_data(
    workspace: str | Path | None = None, *, include_project: bool = True
) -> dict[str, Any]:
    project = Path(workspace).expanduser().resolve() / ".nooa" if workspace is not None else None
    copy_coding_settings(project)
    data = load_settings_layers(project, include_project=include_project)
    # An untrusted project's layer is skipped here as well.
    _replace_live_context_whole(data, project, include_project=include_project)
    return data


_LIVE_CONTEXT_PATH = (SETTINGS_SECTION, "render_config", "live_context")


def _replace_live_context_whole(
    data: dict[str, Any], project: Path | None, *, include_project: bool = True
) -> None:
    """The live-context policy is one value, not a mapping to merge field by field.

    The layered deep merge would combine a user-scope ``{kind: append,
    every_n_turns: 3}`` with a project-scope ``{kind: off}`` into a policy no
    kind accepts (``NoLiveContext`` forbids ``every_n_turns``). The highest
    layer that sets ``atom.render_config.live_context`` wins as a whole.
    """
    import yaml

    from nooa.layered_config import layered_paths

    chosen: Any = _MISSING
    for path in layered_paths(
        SETTINGS_FILENAME, SETTINGS_ENV_VAR, project_dir=project, include_project=include_project
    ):
        try:
            layer = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, UnicodeError, yaml.YAMLError):
            continue  # load_layered_yaml already skipped and reported it
        value: Any = layer
        for key in _LIVE_CONTEXT_PATH:
            value = value.get(key, _MISSING) if isinstance(value, Mapping) else _MISSING
            if value is _MISSING:
                break
        if value is not _MISSING:
            chosen = value
    if chosen is _MISSING:
        return
    render_config = data.get(SETTINGS_SECTION, {}).get("render_config")
    if isinstance(render_config, dict):
        if chosen is None:
            render_config.pop("live_context", None)
        else:
            render_config["live_context"] = deepcopy(chosen)


_MISSING = object()


def load_acp_verbosity(workspace: str | Path) -> Literal["silent", "concise", "verbose"]:
    """Read ACP-only presentation detail from layered Atom settings."""
    data = load_settings_data(workspace)
    section = data.get(SETTINGS_SECTION)
    level = section.get("verbosity", "verbose") if isinstance(section, dict) else "verbose"
    if isinstance(level, str) and level in ("silent", "concise", "verbose"):
        return level
    logger.warning("Invalid atom.verbosity %r; using verbose", level)
    return "verbose"


def load_behavior_settings(
    workspace: str | Path, *, include_project: bool = True
) -> dict[str, Any]:
    """The workspace's resolved behaviour settings; the defaults if they are invalid.

    ``include_project=False`` leaves the project layer out.

    A value of the wrong type (``active_skills: "one"``) must not stop a
    session from starting: a warning names the settings file and the error,
    and every setting falls back to its default.
    """
    from pydantic import ValidationError

    data = load_settings_data(workspace, include_project=include_project)
    try:
        return resolve_behavior_settings(data)
    except ValidationError as exc:
        errors = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        files = ", ".join(_invalid_settings_files(workspace)) or "the merged settings"
        if all(error["loc"] and error["loc"][0] == "render_config" for error in exc.errors()):
            # Only the render config is wrong: keep every other saved setting.
            logger.warning(
                "Invalid Atom render_config in %s (%s); ignoring it and keeping the other settings",
                files,
                errors,
            )
            for section in ("tui", SETTINGS_SECTION):
                if isinstance(data.get(section), dict):
                    data[section].pop("render_config", None)
            try:
                return resolve_behavior_settings(data)
            except ValidationError:
                pass
        logger.warning("Invalid Atom settings in %s (%s); using the defaults", files, errors)
        return {}


def _invalid_settings_files(workspace: str | Path) -> list[str]:
    """The settings files whose own values do not validate."""
    import yaml
    from pydantic import ValidationError

    from nooa.layered_config import layered_paths

    project = Path(workspace).expanduser().resolve() / ".nooa"
    invalid = []
    for path in layered_paths(
        SETTINGS_FILENAME,
        SETTINGS_ENV_VAR,
        project_dir=project,
    ):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError):
            continue  # load_layered_yaml already skipped and reported it
        if not isinstance(data, dict):
            continue
        try:
            resolve_behavior_settings(data)
        except ValidationError:
            invalid.append(str(path))
    return invalid


def resolve_behavior_settings(data: dict[str, Any]) -> dict[str, Any]:
    """Resolve legacy aliases and partial nested overrides identically for both hosts."""
    from .options import AtomOptions

    values: dict[str, Any] = {}
    agent = data.get("agent", {})
    if isinstance(agent, dict) and isinstance(agent.get("summarization"), dict):
        values["summarization"] = deepcopy(agent["summarization"])
    for name in ("tui", SETTINGS_SECTION):
        section = data.get(name)
        if not isinstance(section, dict):
            continue
        if name == "tui" and section:
            logger.warning("Reading legacy tui settings; move shared behavior settings to atom")
        for key, value in section.items():
            if name == SETTINGS_SECTION and key == "verbosity":
                # ACP presentation only; do not pass it to agent options.
                continue
            if key == "agent_spec":
                _warn_ignored_agent_spec()
            if key not in behavior_fields():
                if name == SETTINGS_SECTION and key != "agent_spec":
                    logger.warning("Ignoring unsupported Atom setting %r", key)
                continue
            current = values.get(key)
            if (
                key in ("summarization", "reflection", "render_config")
                and isinstance(value, dict)
                and isinstance(current, dict)
            ):
                current.update(value)
            else:
                # A nested override replaces a layer that set the key to null.
                values[key] = deepcopy(value)
    servers = values.get("mcp_servers")
    if isinstance(servers, dict):
        # forget_mcp() writes ``name: null`` to mask an inherited definition;
        # a masked server is simply absent from the resolved options.
        values["mcp_servers"] = {k: v for k, v in servers.items() if v is not None}
    return AtomOptions(**values).model_dump(exclude_unset=True)


def canonical_setting_path(path: tuple[str, ...]) -> tuple[str, ...]:
    if len(path) >= 2 and (
        (path[0] == "tui" and path[1] in behavior_fields())
        or (path[0] == "agent" and path[1] == "summarization")
    ):
        return (SETTINGS_SECTION, *path[1:])
    return path


def settings_path(
    scope: Literal["project", "user"] = "project", *, workspace: str | Path | None = None
) -> Path:
    """Return the writable ``settings.yaml`` path for *scope*."""
    from nooa.paths import get_project_dir, get_user_dir

    if scope == "project":
        return (
            Path(workspace).expanduser().resolve() / ".nooa" / SETTINGS_FILENAME
            if workspace is not None
            else get_project_dir(SETTINGS_FILENAME)
        )
    if scope == "user":
        return get_user_dir(SETTINGS_FILENAME)
    raise ValueError(f"Unknown settings scope: {scope!r}")


def write_settings_updates(
    updates: dict[tuple[str, ...], Any],
    *,
    scope: Literal["project", "user"] = "project",
    dry_run: bool = False,
    workspace: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Apply nested setting updates to one writable settings file.

    ``updates`` maps dotted-path tuples like ``("atom", "default_model")``
    to YAML-friendly values. Existing sibling keys are preserved. When
    ``dry_run`` is true, the returned data is what would be written.
    The write holds the file's lock and replaces it atomically.
    """
    import yaml

    path = settings_path(scope, workspace=workspace)
    if dry_run:
        return path, _apply_settings_updates(path, updates)
    from nooa._filelock import file_write_lock

    # The same lock nooa.workspace_trust.trust() holds on the user file, so
    # neither writer drops the other's change.
    with file_write_lock(path) as locked:
        # The coding-to-atom copy happens in the data, so the one
        # os.replace below is the only write readers can see.
        data = _apply_settings_updates(locked, updates)
        fd, temporary = tempfile.mkstemp(
            dir=locked.parent, prefix=f".{locked.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(yaml.safe_dump(data, sort_keys=False))
            if locked.exists():
                os.chmod(temporary, locked.stat().st_mode & 0o777)
            os.replace(temporary, locked)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return path, data


def _apply_settings_updates(path: Path, updates: dict[tuple[str, ...], Any]) -> dict[str, Any]:
    """``path``'s data with ``updates`` applied (see ``write_settings_updates``)."""
    import yaml

    data: dict[str, Any] = {}
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
    if SETTINGS_SECTION not in data and isinstance(data.get(CODING_SECTION), dict):
        data[SETTINGS_SECTION] = deepcopy(data[CODING_SECTION])  # as copy_coding_settings does

    for setting_path, value in updates.items():
        canonical = canonical_setting_path(setting_path)
        if len(canonical) > 2 and canonical[0] == SETTINGS_SECTION:
            # A first nested canonical write must retain siblings that only
            # exist under the legacy alias (e.g. another MCP server definition).
            atom = data.get(SETTINGS_SECTION)
            if not isinstance(atom, dict) or canonical[1] not in atom:
                inherited = resolve_behavior_settings(data).get(canonical[1])
                if isinstance(inherited, dict):
                    _set_mapping_path(data, list(canonical[:2]), deepcopy(inherited))
        _set_mapping_path(data, list(canonical), value)
    return data


def _set_mapping_path(data: dict[str, Any], path: list[str], value: Any) -> None:
    """Set ``data[path[0]]...[path[-1]]`` creating dictionaries as needed."""
    current = data
    for part in path[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            child = {}
            current[part] = child
        current = child
    current[path[-1]] = value


def copy_coding_settings(project_dir: Path | None = None) -> None:
    """Copy ``coding`` to ``atom`` in each settings layer that has no ``atom`` yet.

    Atom used to read the ``coding`` section, which the TUI and ``nooa-acp``
    still use. Each settings file Atom reads (user, project ``project_dir``
    or the files ``NEMO_OO_SETTINGS`` names) that has a ``coding`` mapping
    and no ``atom`` key gets an ``atom`` section with the same settings. The
    copy happens once per file: afterwards the ``atom`` key exists, and a
    later change to either section does not reach the other.
    """
    from nooa.layered_config import layered_paths

    for path in layered_paths(SETTINGS_FILENAME, SETTINGS_ENV_VAR, project_dir=project_dir):
        _copy_coding_section(path)


def _copy_coding_section(path: Path) -> None:
    """Add an ``atom`` copy of ``path``'s ``coding`` section, keeping the rest of the file.

    The copy is appended, so the file's comments and layout stay as they
    were. If appending would not give the intended data (a file in YAML
    flow style, for instance), the file is rewritten from its parsed data.
    A file that cannot be read is left to the settings loaders, which
    report it; one that cannot be written is reported here and left as is.
    """
    import yaml

    try:
        text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
    except (OSError, UnicodeError, yaml.YAMLError):
        return
    if (
        not isinstance(data, dict)
        or SETTINGS_SECTION in data
        or not isinstance(data.get(CODING_SECTION), dict)
    ):
        return
    expected = {**data, SETTINGS_SECTION: deepcopy(data[CODING_SECTION])}
    block = yaml.safe_dump({SETTINGS_SECTION: data[CODING_SECTION]}, sort_keys=False)
    separator = "\n" if text and not text.endswith("\n") else ""
    updated = f"{text}{separator}# Copied from the coding section by NOOA Atom.\n{block}"
    try:
        appended_ok = yaml.safe_load(updated) == expected
    except yaml.YAMLError:
        appended_ok = False
    if not appended_ok:
        updated = yaml.safe_dump(expected, sort_keys=False)
    try:
        path.write_text(updated, encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not copy the coding settings in %s to atom: %s", path, exc)
        return
    logger.info("Copied the coding settings in %s to a new atom section", path)
