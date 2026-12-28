# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for nooa.Skill — path-based loading."""

import math
from abc import ABC, abstractmethod
from pathlib import Path

import pytest

from nooa import Skill, SkillFile, TextSkill
from nooa.agentdoc import doc
from nooa.tools import ShellTools


@pytest.fixture(params=[False, True], ids=["host", "without-procfs"])
def no_procfs(request, monkeypatch):
    if request.param:
        stat = Path.stat

        def without_procfs(path, *args, **kwargs):
            if path.is_relative_to("/proc"):
                raise FileNotFoundError(path)
            return stat(path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", without_procfs)

    return request.param


async def test_staged_companions_share_a_live_directory(skill_dir, no_procfs):
    import errno
    import gc
    import os

    from nooa.task_skills import stage_task_skills, task_skill_records

    companion = skill_dir / "guide.txt"
    companion.write_text("first")
    staged = stage_task_skills(skill_dir.parent)
    (root,) = staged.instantiate()
    (child,) = staged.instantiate()
    fd = staged.declarations[0].directory.fd
    handle = root.shell.cwd
    try:
        assert root.source_dir == child.source_dir
        if no_procfs:
            assert root.source_dir is None
        assert handle.samefile(skill_dir)
        assert task_skill_records({"guide": root})[0]["source_folder"] == str(skill_dir)
        assert (await root.shell.run("cat guide.txt")).stdout == "first"
        companion.write_text("second")
        match = await root.shell.read("guide.txt")
        assert Path(match.resolved_path).parent == handle
        assert (await child.shell.run("cat guide.txt")).stdout == match.text == "second"
        await child.shell.replace(match, "third")
        await root.shell.close()
        assert (await root.shell.run("cat guide.txt")).stdout == "third"
        assert root.shell.cwd == handle
        await root.shell.write_file("sub/note", "inside")
        await root.shell.run("cd sub")
        await root.shell.close()
        assert (await root.shell.run("cat note")).stdout == "inside"
        assert (await root.shell.read("note", (1, 1))).text == "inside"
    finally:
        await root.detach()
        await child.detach()
    del staged, root, child, match
    gc.collect()
    with pytest.raises(OSError) as closed:
        os.fstat(fd)
    assert closed.value.errno == errno.EBADF


async def test_staged_shell_navigates_from_skill_folder(skill_dir, no_procfs):
    from nooa.task_skills import stage_task_skills

    (skill,) = stage_task_skills(skill_dir.parent).instantiate()
    sub = skill_dir / "sub"
    sub.mkdir()
    try:
        parent = await skill.shell.run("cd .. && pwd")
        assert parent.success and parent.stdout.strip() == str(skill_dir.parent)
        await skill.shell.close()
        child = await skill.shell.run(f"cd {skill_dir.name}/sub && pwd")
        assert child.success and child.stdout.strip() == str(sub)
        await skill.shell.close()
        restarted = await skill.shell.run("pwd && cd .. && pwd")
        assert restarted.success and restarted.stdout.splitlines() == [str(sub), str(skill_dir)]
    finally:
        await skill.detach()


async def test_staged_matches_track_selected_edition(skill_dir, no_procfs):
    from shutil import which

    from nooa.task_skills import stage_task_skills
    from nooa.tools.shell_tools import StaleMatchError

    first = skill_dir / "first.txt"
    second = skill_dir / "second.txt"
    first.write_text("title\nfirst\n")
    second.write_text("title\nsecond\n")
    current = skill_dir / "current.txt"
    current.symlink_to(first.name)
    (skill,) = stage_task_skills(skill_dir.parent).instantiate()
    try:
        whole = await skill.shell.read("current.txt")
        window = await skill.shell.read("current.txt", (1, 1))
        anchors = [whole, window]
        if which("rg") and which("grep"):
            hits = await skill.shell.run("grep -n title current.txt")
            assert hits.matches
            anchors.extend(hits.matches)

        current.unlink()
        current.symlink_to(second.name)
        anchors.append(whole[1:1])  # slicing retains the selection; it is not a new read
        for match in anchors:
            with pytest.raises(StaleMatchError, match="file identity changed"):
                await skill.shell.replace(match, "new title")
        fresh = await skill.shell.read("current.txt")
        assert fresh.text == second.read_text() == "title\nsecond\n"
        await skill.shell.replace(fresh[1:1], "new title")
        assert second.read_text() == "new title\nsecond\n"
        assert first.read_text() == "title\nfirst\n"
    finally:
        await skill.detach()


def test_staged_checked_open_flags_and_truncation(skill_dir, monkeypatch):
    import os
    from unittest.mock import Mock

    from nooa._pinned_directory import FileIdentityChanged, select_file
    from nooa.task_skills import stage_task_skills

    directory = stage_task_skills(skill_dir.parent).declarations[0].directory
    path = skill_dir / "note.txt"
    path.write_text("original")
    with select_file(path, directory) as original:
        selected = original.retain()
    opener = Mock(wraps=directory.opener)
    monkeypatch.setattr(directory, "opener", opener)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = selected.checked_opener(str(path), flags)
    try:
        _, open_flags = opener.call_args.args
        assert open_flags & os.O_NONBLOCK
        assert not open_flags & (os.O_CREAT | os.O_TRUNC)
        assert os.get_blocking(fd)
        assert path.read_text() == ""
    finally:
        os.close(fd)

    other = skill_dir / "other.txt"
    other.write_text("keep")
    with pytest.raises(FileIdentityChanged):
        selected.checked_opener(str(other), flags)
    assert other.read_text() == "keep"


async def test_staged_substring_edit_checks_selected_regular_file(
    skill_dir, no_procfs, monkeypatch
):
    import os
    from unittest.mock import Mock

    from nooa.task_skills import stage_task_skills

    staged = stage_task_skills(skill_dir.parent)
    directory = staged.declarations[0].directory
    (skill,) = staged.instantiate()
    path = skill_dir / "note.txt"
    path.write_bytes("prefix café suffix\r\n".encode())
    (skill_dir / "link").symlink_to(path.name)
    opener = Mock(wraps=directory.opener)
    monkeypatch.setattr(directory, "opener", opener)
    try:
        result = await skill.shell.replace("link", "café", "tea")
        assert result.new_text == "tea"
        assert path.read_bytes() == b"prefix tea suffix\r\n"
        assert (skill_dir / "link").is_symlink()
        read, write = [call.args[1] for call in opener.call_args_list]
        assert read & os.O_NONBLOCK
        assert write & os.O_WRONLY and not write & (os.O_CREAT | os.O_TRUNC)
    finally:
        await skill.detach()


async def test_staged_matches_share_bounded_pins(skill_dir, monkeypatch):
    import errno
    import gc
    import os

    from nooa import _pinned_directory
    from nooa.task_skills import stage_task_skills

    # Exercise admission at a tiny mock budget, independent of the OS descriptor limit.
    monkeypatch.setattr(_pinned_directory, "_MAX_MATCH_PINS", 1)
    staged = stage_task_skills(skill_dir.parent)
    (skill,) = staged.instantiate()
    (other,) = stage_task_skills(skill_dir.parent).instantiate()
    path = skill_dir / "note.txt"
    path.write_text("first\nsecond\n")
    try:
        first = await skill.shell.read(path.name)
        line = await skill.shell.read(path.name, (2, 2))
        region = first[1:1]
        pin_fd = first._file._fd
        assert len(_pinned_directory._pins) == 1
        assert first._file is line._file is region._file
        assert first.text == path.read_text() and line.text == "second\n"
        with pytest.raises(ValueError, match="release older Matches"):
            await other.shell.read("SKILL.md")
        await skill.shell.replace(region, "updated")
        assert path.read_text() == "updated\nsecond\n"
        del first, line, region
        gc.collect()
        with pytest.raises(OSError) as closed:
            os.fstat(pin_fd)
        assert closed.value.errno == errno.EBADF
        assert len(_pinned_directory._pins) == 0
        assert (await other.shell.read("SKILL.md")).text
    finally:
        await skill.detach()
        await other.detach()


async def test_staged_search_reports_pin_limit_without_losing_hits(skill_dir, monkeypatch):
    from shutil import which

    from nooa import _pinned_directory
    from nooa.task_skills import stage_task_skills

    if not which("rg") or not which("grep"):
        pytest.skip("anchor harvesting requires grep and rg")
    monkeypatch.setattr(_pinned_directory, "_MAX_MATCH_PINS", 2)
    (skill,) = stage_task_skills(skill_dir.parent).instantiate()
    for name in ("a.txt", "b.txt"):
        (skill_dir / name).write_text("hit\n")
    command = "grep -n hit a.txt b.txt"
    try:
        held = await skill.shell.read("SKILL.md")
        result = await skill.shell.run(command)
        assert result.success and result.stdout.splitlines() == ["a.txt:1:hit", "b.txt:1:hit"]
        assert result.matches is None
        assert "release older Matches" in result.stderr
        del held
        retry = await skill.shell.run(command)
        assert retry.success and not retry.stderr
        assert sorted(m.path for m in retry.matches) == ["a.txt", "b.txt"]
    finally:
        await skill.detach()


async def test_staged_checked_open_reports_unavailable_selection(skill_dir, monkeypatch):
    import errno
    from unittest.mock import Mock

    from nooa.task_skills import stage_task_skills
    from nooa.tools.shell_tools import StaleMatchError

    staged = stage_task_skills(skill_dir.parent)
    (skill,) = staged.instantiate()
    try:
        match = await skill.shell.read("SKILL.md")
        unavailable = Mock(side_effect=OSError(errno.ENXIO, "unavailable selection"))
        monkeypatch.setattr(staged.declarations[0].directory, "opener", unavailable)
        with pytest.raises(StaleMatchError, match="file identity changed"):
            await skill.shell.replace(match, "updated")
    finally:
        await skill.detach()


def test_staged_binding_rejects_mismatched_identity(skill_dir, monkeypatch):
    from nooa.task_skills import TaskSkillError, stage_task_skills

    staged = stage_task_skills(skill_dir.parent)
    # Model a filesystem reporting a different identity without mutating the tree.
    monkeypatch.setattr(Path, "lstat", lambda path: path.parent.stat())
    with pytest.raises(TaskSkillError, match="staged directory identity changed"):
        staged.instantiate()


def test_skill_metaclass_composes_with_abc():
    class AbstractSkill(Skill, ABC):
        @abstractmethod
        def run(self): ...

    class ConcreteSkill(AbstractSkill):
        def run(self):
            return "ok"

    with pytest.raises(TypeError, match="abstract"):
        AbstractSkill(content="abstract")
    assert ConcreteSkill(content="concrete").run() == "ok"


@pytest.fixture
def skill_dir(tmp_path):
    d = tmp_path / "git-workflow"
    d.mkdir()
    (d / "SKILL.md").write_text(
        "---\nname: git-workflow\ndescription: Best practices for Git\n---\n"
        "# Git Workflow Guide\n\n1. Always create feature branches\n"
    )
    return d


# ── constructor paths ──────────────────────────────────────────────────────────


def test_skill_path_loads_id(skill_dir):
    assert TextSkill(path=skill_dir).id == "git-workflow"


def test_skill_path_accepts_explicit_id(skill_dir):
    assert TextSkill(path=skill_dir, id="custom-id").id == "custom-id"


def test_skill_path_creates_dynamic_subclass(skill_dir):
    """A path-loaded skill exposes its description through a generated TextSkill subclass."""
    skill = TextSkill(path=skill_dir)
    assert type(skill).__name__ == "GitWorkflow"
    assert isinstance(skill, TextSkill)
    assert "Best practices for Git" in (type(skill).__doc__ or "")


def test_text_skill_subclass_keeps_its_base(skill_dir):
    class ReviewedSkill(TextSkill):
        def reviewed(self) -> bool:
            return True

    skill = ReviewedSkill(path=skill_dir)
    assert isinstance(skill, ReviewedSkill)
    assert isinstance(skill, TextSkill)
    assert skill.reviewed()
    assert "Best practices for Git" in (type(skill).__doc__ or "")


def test_skill_body_preserves_utf8_with_legacy_default(skill_dir, monkeypatch):
    """UTF-8 instructions reach the skill docstring unchanged under a legacy locale."""
    body = "Budget: 50€ → café 中文 🚀"
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: git-workflow\ndescription: Unicode instructions\n---\n{body}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("io.text_encoding", lambda encoding, stacklevel=2: encoding or "cp1252")
    skill = TextSkill(path=skill_dir)
    assert skill.description == "Unicode instructions"
    assert (type(skill).__doc__ or "").split("\n---\n", 1)[1] == body


def test_skill_content_constructor():
    """Direct text construction exposes the provided instructions in the skill docstring."""
    skill = Skill(content="A helpful skill.")
    assert "A helpful skill." in (type(skill).__doc__ or "")


def test_skill_obj_constructor():
    skill = Skill(math)
    assert isinstance(skill, Skill)


def test_skill_no_args_raises():
    with pytest.raises(ValueError, match="requires one of"):
        Skill()


def test_skill_multiple_args_raises():
    with pytest.raises(ValueError, match="exactly one of"):
        Skill(math, content="extra")


def test_skill_path_raises_for_missing_skill_md(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    with pytest.raises(ValueError, match=r"SKILL\.md not found"):
        TextSkill(path=d)


# ── properties ────────────────────────────────────────────────────────────────


def test_skill_description_property(skill_dir):
    assert TextSkill(path=skill_dir).description == "Best practices for Git"


def test_skill_dir_forwards_to_wrapped_obj():
    skill = Skill(math)
    assert "sqrt" in dir(skill)


def test_skill_dir_on_path_skill(skill_dir):
    # Non-obj skill: __dir__ falls back to base (no _skill_obj)
    skill = TextSkill(path=skill_dir)
    assert "id" in dir(skill)


# ── ShellTools and packaged files ─────────────────────────────────────────────


@pytest.fixture
def skill_with_scripts(skill_dir):
    scripts_dir = skill_dir / "scripts"
    scripts_dir.mkdir()
    (scripts_dir / "greet.py").write_text("print('hello from script')")
    assets_dir = skill_dir / "assets"
    assets_dir.mkdir()
    (assets_dir / "prompt.txt").write_text("prompt")
    return skill_dir


def test_text_skill_injects_skill_root_shell(skill_dir):
    skill = TextSkill(path=skill_dir)
    assert isinstance(skill.shell, ShellTools)
    assert skill.shell.cwd == skill_dir.resolve()


@pytest.mark.asyncio
async def test_text_skill_reads_files_through_shell(skill_dir):
    skill = TextSkill(path=skill_dir)
    result = await skill.shell.read("SKILL.md")
    assert "Best practices for Git" in result.text


@pytest.mark.asyncio
async def test_text_skill_runs_scripts_through_shell(skill_with_scripts):
    skill = TextSkill(path=skill_with_scripts)
    try:
        output = await skill.shell.run("python3 scripts/greet.py")
        assert output.success
        assert "hello from script" in output.stdout
    finally:
        await skill.detach()


@pytest.mark.asyncio
async def test_text_skill_shell_keeps_directory_changes(skill_with_scripts):
    """Manifest paths are relative to the root the shell starts in, not to later cds."""
    skill = TextSkill(path=skill_with_scripts)
    try:
        assert (await skill.shell.run("cat assets/prompt.txt")).stdout == "prompt"
        await skill.shell.run("cd scripts")
        assert not (await skill.shell.run("cat assets/prompt.txt")).success
        stable = skill.source_dir / "assets/prompt.txt"
        assert (await skill.shell.run(f"cat {stable}")).stdout == "prompt"
    finally:
        await skill.detach()


def test_text_skill_files_are_relative_and_stably_sorted(skill_with_scripts):
    skill = TextSkill(path=skill_with_scripts)
    assert skill.files == [
        SkillFile(path="SKILL.md"),
        SkillFile(path="assets/prompt.txt"),
        SkillFile(path="scripts/greet.py"),
    ]


def test_text_skill_manifest_excludes_external_symlinks(skill_dir, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    (skill_dir / "outside-link.txt").symlink_to(outside)

    skill = TextSkill(path=skill_dir)

    assert SkillFile(path="outside-link.txt") not in skill.files


def test_text_skill_removes_legacy_helper_surface(skill_dir):
    skill = TextSkill(path=skill_dir)
    assert not hasattr(skill, "read_file")
    assert not hasattr(skill, "run_script")


def test_text_skill_documentation_exposes_shell_and_files(skill_dir):
    rendered = doc(TextSkill(path=skill_dir))
    assert "Best practices for Git" in rendered
    assert "shell: ShellTools" in rendered
    assert "files: list[SkillFile]" in rendered
    assert "read_file" not in rendered
    assert "run_script" not in rendered


# ── source_dir ────────────────────────────────────────────────────────────────


def test_text_skill_source_dir(skill_dir):
    skill = TextSkill(path=skill_dir)
    assert skill.source_dir == skill_dir


def test_skill_subclass_source_dir():
    class MySkill(Skill):
        """A custom skill."""

        pass

    skill = MySkill()
    # source_dir should point to this test file's directory
    assert skill.source_dir == Path(__file__).resolve().parent


def test_skill_source_dir_explicit_override(skill_dir):
    class MySkill(Skill):
        """A custom skill."""

        pass

    skill = MySkill()
    skill._source_dir = skill_dir
    assert skill.source_dir == skill_dir


def test_skill_obj_wrapper_source_dir():
    skill = Skill(math)
    # Skill(obj) creates a dynamic class — inspect.getfile may fail on it
    # source_dir should gracefully return None or a valid path
    result = skill.source_dir
    assert result is None or result.is_dir()
