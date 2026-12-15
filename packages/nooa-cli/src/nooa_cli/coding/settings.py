# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workspace-aware settings shared by interactive coding-agent hosts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from nooa.layered_config import load_layered_yaml
from nooa.workspace_trust import is_trusted, untrusted_notice

_SETTINGS_FILENAME = "settings.yaml"
_SETTINGS_ENV_VAR = "NEMO_OO_SETTINGS"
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


def load_coding_skills_dirs(
    workspace: str | Path,
    *,
    explicit: Iterable[str | Path] = (),
    trusted: bool | None = None,
) -> list[Path]:
    """Return existing skill roots for one coding-agent workspace.

    Reads ``coding.additional_skills_dirs``. Relative configured paths are
    resolved against the active workspace, not the ACP server process's
    checkout.

    ``trusted`` defaults to ``nooa.workspace_trust.is_trusted(workspace)``.
    An untrusted workspace contributes no directory: its own skill
    directories, its project settings layer, and
    relative configured paths are left out. The user's own roots (``~/.claude/skills``
    ...) and the absolute paths of the user and ``NEMO_OO_SETTINGS`` layers stay.
    """
    root = Path(workspace).expanduser().resolve()
    if trusted is None:
        trusted = is_trusted(root)
    settings = load_layered_yaml(
        _SETTINGS_FILENAME,
        _SETTINGS_ENV_VAR,
        project_dir=root / ".nooa",
        include_project=trusted,
    )

    configured = _setting_paths(settings, "coding")
    if not trusted:
        configured = [path for path in configured if Path(path).expanduser().is_absolute()]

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
    """The message for the user when ``workspace`` is untrusted and has skills that are off.

    None when it is trusted, or has no skills of its own (no skill directory
    that ``load_coding_skills_dirs`` leaves out, and nothing in ``.nooa/skills``).
    """
    root = Path(workspace).expanduser().resolve()
    if is_trusted(root):
        return None
    off = set(load_coding_skills_dirs(root, trusted=True)) - set(
        load_coding_skills_dirs(root, trusted=False)
    )
    saved = root / ".nooa" / "skills"
    if not off and not (saved.is_dir() and any(saved.iterdir())):
        return None
    return untrusted_notice(root)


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


__all__ = ["load_coding_skills_dirs", "untrusted_workspace_notice"]
