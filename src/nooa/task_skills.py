# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text-only Agent Skills supplied by a Gym task; never plugin search roots."""

from __future__ import annotations

import keyword
import os
import stat
import unicodedata
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from nooa._pinned_directory import PinnedDirectory
from nooa.skill import SkillFile, TextSkill, TextSkillDeclaration, _parse_frontmatter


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
    ordered = list(skills)  # staging preserves source folder order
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


# Staging work caps, shared by the whole rollout (not output truncation limits).
_MAX_ENTRIES = 4096
_MAX_SKILLS = 128
_MAX_DEPTH = 32
_MAX_DECLARATION_BYTES = 256 * 1024
_MAX_TOTAL_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class StagedTaskSkills:
    """One rollout's validated declarations; no agent or shell state."""

    root: Path
    declarations: tuple[TextSkillDeclaration, ...]

    def instantiate(self) -> list[TextSkill]:
        skills = []
        for declaration in self.declarations:
            try:
                if declaration.directory is not None:
                    declaration.directory.check_source()
                skills.append(TextSkill._from_declaration(declaration))
            except (ValueError, OSError, TypeError) as error:
                raise TaskSkillError(f"invalid task skill {declaration.path}: {error}") from error
        return skills


@contextmanager
def _directory(name, *, parent=None):
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _read_declaration(fd: int, limit: int) -> bytes | None:
    """Read the preferred spelling once, from a regular file in the open folder."""
    for name in ("SKILL.md", "skill.md"):
        try:
            raw = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        except FileNotFoundError:
            continue
        try:
            if not stat.S_ISREG(os.fstat(raw).st_mode):
                raise ValueError("expected a regular SKILL.md")
            with os.fdopen(raw, "rb", closefd=False) as stream:
                data = stream.read(limit + 1)  # snapshot: allow reject oversized declarations
            if len(data) > limit:
                raise ValueError("task skill declaration byte limit exceeded")
            return data
        finally:
            os.close(raw)
    return None


def stage_task_skills(skills_dir: str | Path) -> StagedTaskSkills:
    """Read declarations once, relative to the authorized root. Never follow package links."""
    from nooa._platform import require_posix

    require_posix("task skill staging")
    remaining_entries, remaining_bytes = _MAX_ENTRIES, _MAX_TOTAL_BYTES
    declarations = []

    def entries(fd):
        nonlocal remaining_entries
        with os.scandir(fd) as listing:
            for entry in listing:
                if remaining_entries == 0:
                    raise ValueError(f"task skill tree exceeds {_MAX_ENTRIES} entries")
                remaining_entries -= 1
                yield entry

    def manifest(fd, prefix, files, depth):
        if depth > _MAX_DEPTH:
            raise ValueError(f"task skill tree exceeds {_MAX_DEPTH} directory levels")
        for entry in entries(fd):
            path = prefix + entry.name
            if entry.is_dir(follow_symlinks=False):
                with _directory(entry.name, parent=fd) as child:
                    manifest(child, path + "/", files, depth + 1)
            elif entry.is_file(follow_symlinks=False):
                files.append(SkillFile(path))

    root = Path(skills_dir).absolute()
    try:
        root = root.parent.resolve(strict=True) / root.name
        with _directory(root) as root_fd:
            folders = []
            for entry in entries(root_fd):
                if entry.is_dir():
                    if entry.is_symlink():
                        raise ValueError(f"linked skill folder not supported: {entry.name}")
                    folders.append(entry.name)
            for folder in sorted(folders):
                try:
                    with _directory(folder, parent=root_fd) as fd:
                        data = _read_declaration(fd, min(remaining_bytes, _MAX_DECLARATION_BYTES))
                        if data is None:
                            continue
                        if len(declarations) >= _MAX_SKILLS:
                            raise ValueError(f"more than {_MAX_SKILLS} task skills")
                        remaining_bytes -= len(data)
                        meta, body = _parse_frontmatter(
                            data.decode("utf-8").replace("\r\n", "\n"), strict=True
                        )
                        files = []
                        manifest(fd, "", files, 1)
                        declarations.append(
                            TextSkillDeclaration(
                                root / folder,
                                meta["name"].strip(),
                                meta["description"].strip(),
                                body,
                                tuple(sorted(files, key=lambda file: file.path)),
                                PinnedDirectory(root / folder, fd),
                            )
                        )
                except (ValueError, OSError, RecursionError) as error:
                    raise TaskSkillError(f"invalid task skill {root / folder}: {error}") from error
    except TaskSkillError:
        raise
    except (OSError, ValueError, RuntimeError) as error:
        raise TaskSkillError(f"cannot read task skills_dir {root}: {error}") from error
    if not declarations:
        raise TaskSkillError(f"the task's skills_dir {str(root)!r} holds no folder with a SKILL.md")
    return StagedTaskSkills(root, tuple(declarations))


# A worker stages only the bounded, read-only filesystem work on its I/O thread.
# Constructors (including subclasses) still receive the original path on the event loop.
_worker_staging: ContextVar[tuple[Path, StagedTaskSkills] | None] = ContextVar(
    "worker_task_skills", default=None
)


@contextmanager
def use_staged_task_skills(path: Path, staged: StagedTaskSkills):
    token = _worker_staging.set((path, staged))
    try:
        yield
    finally:
        _worker_staging.reset(token)


def task_declarations(path: str | Path) -> StagedTaskSkills:
    staged = _worker_staging.get()
    return staged[1] if staged is not None and staged[0] == Path(path) else stage_task_skills(path)


def load_task_skills(skills_dir: str | Path) -> dict[str, TextSkill]:
    """Stage a tree and instantiate its text skills for one agent."""
    return allocate_task_skills(task_declarations(skills_dir).instantiate(), ())


def task_skill_records(bindings: Mapping[str, TextSkill]) -> list[dict[str, str]]:
    """Report source, declaration and verified binding without copying instruction text."""
    return [
        {"source_folder": str(skill._source_folder), "declared_name": skill.id, "binding": name}
        for name, skill in bindings.items()
    ]
