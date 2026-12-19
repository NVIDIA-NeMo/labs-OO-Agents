# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text-only Agent Skills supplied by a Gym task; never plugin search roots."""

from __future__ import annotations

import keyword
import unicodedata
from collections.abc import Iterable, Mapping
from pathlib import Path

from nooa.skill import TextSkill, _find_skill_md


class TaskSkillError(ValueError):
    """A task's text skills could not be loaded or bound before the turn."""


def _attribute(name: str) -> str:
    # Use Python's identifier rules, including compatibility normalization. A few
    # Unicode word characters (e.g. fractions) are not identifier continuations.
    attr = "".join(
        c if ("a" + c).isidentifier() else "_" for c in unicodedata.normalize("NFKC", name)
    )
    return (
        attr
        if attr.isidentifier() and not keyword.iskeyword(attr) and not attr.startswith("_")
        else f"skill_{attr}"
    )


def allocate_task_skills(
    skills: Iterable[TextSkill], reserved: Iterable[str]
) -> dict[str, TextSkill]:
    """Give free declared names priority, then allocate aliases in source folder order."""
    taken = set(reserved)
    bindings = {}
    ordered = list(skills)  # the loader enumerates folders in order, not resolved symlink order
    for skill in ordered:
        name = _attribute(skill.id)
        if name not in taken:
            bindings[skill] = name
            taken.add(name)
    for skill in ordered:
        if skill not in bindings:
            stem = f"skill_{_attribute(skill.id)}"
            name, number = stem, 2
            while name in taken:
                name = f"{stem}_{number}"
                number += 1
            bindings[skill] = name
            taken.add(name)
    return {bindings[skill]: skill for skill in ordered}


def load_task_skills(skills_dir: str | Path) -> dict[str, TextSkill]:
    """Read only immediate SKILL.md folders, failing if any declaration cannot load."""
    root = Path(skills_dir)
    skills = []
    try:
        for folder in sorted(root.iterdir()):
            try:
                if folder.is_dir() and _find_skill_md(folder) is not None:
                    skills.append(TextSkill(path=folder, strict=True))
            except (ValueError, OSError) as error:
                raise TaskSkillError(f"invalid task skill {folder}: {error}") from error
    except OSError as error:
        raise TaskSkillError(f"cannot read task skills_dir {root}: {error}") from error
    if not skills:
        raise TaskSkillError(f"the task's skills_dir {str(root)!r} holds no folder with a SKILL.md")
    return allocate_task_skills(skills, ())


def task_skill_records(bindings: Mapping[str, TextSkill]) -> list[dict[str, str]]:
    """Report source, declaration and verified binding without copying instruction text."""
    return [
        {"source_folder": str(skill.source_dir), "declared_name": skill.id, "binding": name}
        for name, skill in bindings.items()
    ]
