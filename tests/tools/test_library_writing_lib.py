# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for SkillWriting, LibraryManager, and Skill(module) fallback."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nooa.library_manager import LibraryManager
from nooa.skill import Skill
from nooa.tools.library_writing_lib import LintReport, SkillWriting

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeShell:
    """Minimal ShellTools mock for SkillWriting tests."""

    async def edit(self, path, old_str, new_str):
        from pathlib import Path

        from nooa.tools._results import EditResult

        p = Path(path)
        content = p.read_text(encoding="utf-8")
        if content.count(old_str) != 1:
            return EditResult(path=path, diff="", success=False, error="not unique")
        p.write_text(content.replace(old_str, new_str, 1), encoding="utf-8")
        return EditResult(path=path, diff=f"-{old_str}\n+{new_str}", success=True)

    async def grep(self, pattern, path=".", **kwargs):
        import subprocess

        from nooa.tools._results import SearchResult

        r = subprocess.run(
            ["grep", "-rn", pattern, path],
            capture_output=True,
            text=True,
            timeout=10,
        )
        lines = [line for line in r.stdout.strip().split("\n") if line]
        return SearchResult(matches=lines, total_matches=len(lines))

    async def find(self, pattern, path=".", **kwargs):
        import subprocess

        from nooa.tools._results import SearchResult

        r = subprocess.run(
            ["find", path, "-name", pattern, "-not", "-path", "*/.*"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        lines = sorted(line for line in r.stdout.strip().split("\n") if line)
        return SearchResult(matches=lines, total_matches=len(lines))

    async def run(self, command, timeout=120.0):
        import subprocess

        from nooa.tools._results import RunResult

        r = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return RunResult(stdout=r.stdout.strip(), stderr=r.stderr.strip(), returncode=r.returncode)


class _FakeAgent:
    """Minimal agent whose module is this test module."""

    runtime = SimpleNamespace()
    shell = _FakeShell()

    def __setattr__(self, name: str, value: object) -> None:
        object.__setattr__(self, name, value)

    def __getattr__(self, name: str) -> object:
        raise AttributeError(name)


def _make_agent() -> _FakeAgent:
    return _FakeAgent()


SIMPLE_SOURCE = """\
def add(a: int, b: int) -> int:
    return a + b
"""

DESCRIPTION = "Simple arithmetic library."


def _make_lib_dir(
    tmp_path: Path, lib_name: str, source: str, description: str = DESCRIPTION
) -> Path:
    """Create a minimal library directory: pyproject.toml + __init__.py + a .py module."""
    lib_dir = tmp_path / lib_name
    lib_dir.mkdir()
    pyproject = f'[project]\nname = "{lib_name}"\nversion = "0.1.0"\ndependencies = []\n'
    (lib_dir / "pyproject.toml").write_text(pyproject)
    (lib_dir / "__init__.py").write_text(f'"""{description}"""\nfrom .{lib_name} import *\n')
    (lib_dir / f"{lib_name}.py").write_text(source)
    if str(tmp_path) not in sys.path:
        sys.path.insert(0, str(tmp_path))
    return lib_dir


# ---------------------------------------------------------------------------
# LintReport
# ---------------------------------------------------------------------------


def test_lint_report_ok():
    assert str(LintReport(written=True, loaded=True)) == "OK — written and loaded"


def test_lint_report_not_written():
    s = str(LintReport(written=False, errors=["E001: exec() is forbidden (line 1)"]))
    assert "ERROR" in s
    assert "E001" in s


def test_lint_report_written_not_loaded():
    s = str(LintReport(written=True, loaded=False, warnings=["E002: 'numpy' not in allowed set"]))
    assert "WARNING" in s
    assert "E002" in s


# ---------------------------------------------------------------------------
# LibraryManager._import_module
# ---------------------------------------------------------------------------


def test_import_module_registers_in_sys_modules(tmp_path: Path):
    """_import_module imports the package and registers it in sys.modules."""
    lib_dir = _make_lib_dir(tmp_path, "ts_load", SIMPLE_SOURCE)
    agent = _make_agent()
    mgr = LibraryManager(agent, tmp_path)
    mgr._import_module(lib_dir)
    assert "ts_load" in sys.modules
    assert sys.modules["ts_load"].add(1, 2) == 3


def test_import_module_cache_busts(tmp_path: Path):
    """A second _import_module picks up changes made to the package on disk."""
    lib_dir = _make_lib_dir(tmp_path, "ts_reload", SIMPLE_SOURCE)
    agent = _make_agent()
    mgr = LibraryManager(agent, tmp_path)
    mgr._import_module(lib_dir)

    (lib_dir / "ts_reload.py").write_text("def add(a, b): return a + b + 99\n")
    mgr._import_module(lib_dir)

    assert sys.modules["ts_reload"].add(0, 0) == 99


def test_skill_module_fallback_has_module_dir(tmp_path: Path):
    """Skill(module) fallback exposes module names via __dir__."""
    _make_lib_dir(tmp_path, "ts_dir", SIMPLE_SOURCE)
    agent = _make_agent()
    LibraryManager.install(agent, libs_dir=tmp_path)
    assert "add" in dir(agent.ts_dir)


def test_skill_module_fallback_description(tmp_path: Path):
    """Skill(module) fallback uses the module docstring."""
    _make_lib_dir(tmp_path, "ts_desc", SIMPLE_SOURCE, description="My description.")
    agent = _make_agent()
    LibraryManager.install(agent, libs_dir=tmp_path)
    assert "My description." in (type(agent.ts_desc).__doc__ or "")


# ---------------------------------------------------------------------------
# LibraryManager
# ---------------------------------------------------------------------------


def test_library_manager_discover_finds_pyproject_dirs(tmp_path: Path):
    """discover() returns names of directories that contain a pyproject.toml."""
    _make_lib_dir(tmp_path, "lm_a", SIMPLE_SOURCE)
    _make_lib_dir(tmp_path, "lm_b", SIMPLE_SOURCE)
    (tmp_path / "no_pyproject").mkdir()  # no pyproject.toml — must not appear

    assert LibraryManager.discover(tmp_path) == ["lm_a", "lm_b"]


def test_library_manager_discover_empty(tmp_path: Path):
    """discover() returns an empty list when no libraries exist."""
    assert LibraryManager.discover(tmp_path) == []


def test_library_manager_install_attaches_libraries(tmp_path: Path):
    """install() attaches each library as a Skill attribute on the agent."""
    _make_lib_dir(tmp_path, "lm_install", SIMPLE_SOURCE)
    agent = _make_agent()
    LibraryManager.install(agent, libs_dir=tmp_path)
    assert hasattr(agent, "lm_install")
    assert isinstance(agent.lm_install, Skill)


def test_library_manager_install_skips_missing_dir(tmp_path: Path):
    """install() does nothing when the libs directory does not exist."""
    agent = _make_agent()
    mgr = LibraryManager.install(agent, libs_dir=tmp_path / "nonexistent")
    assert mgr._installed == []


def test_library_manager_install_skips_existing_attrs(tmp_path: Path):
    """install() does not overwrite an attribute already present on the agent."""
    _make_lib_dir(tmp_path, "lm_skip", SIMPLE_SOURCE)
    agent = _make_agent()
    sentinel = object()
    agent.lm_skip = sentinel  # type: ignore[attr-defined]
    LibraryManager.install(agent, libs_dir=tmp_path)
    assert agent.lm_skip is sentinel


def test_library_manager_install_skips_bad_library(tmp_path: Path):
    """install() logs a warning and continues when a library fails to import."""
    bad = tmp_path / "lm_bad"
    bad.mkdir()
    (bad / "pyproject.toml").write_text('[project]\nname = "lm_bad"\n')
    (bad / "__init__.py").write_text("raise RuntimeError('broken')\n")
    _make_lib_dir(tmp_path, "lm_good", SIMPLE_SOURCE)

    agent = _make_agent()
    mgr = LibraryManager.install(agent, libs_dir=tmp_path)
    assert "lm_good" in mgr._installed
    assert "lm_bad" not in mgr._installed


def test_library_manager_reload(tmp_path: Path):
    """reload() re-imports the library and the agent sees updated code."""
    lib_dir = _make_lib_dir(tmp_path, "lm_reload", SIMPLE_SOURCE)
    agent = _make_agent()
    mgr = LibraryManager.install(agent, libs_dir=tmp_path)

    (lib_dir / "lm_reload.py").write_text("def add(a, b): return a + b + 100\n")
    mgr._reload("lm_reload")

    assert sys.modules["lm_reload"].add(1, 2) == 103


def test_library_manager_reload_all(tmp_path: Path):
    """reload_all() reloads every installed library."""
    dir_a = _make_lib_dir(tmp_path, "lm_all_a", SIMPLE_SOURCE)
    dir_b = _make_lib_dir(tmp_path, "lm_all_b", SIMPLE_SOURCE)
    agent = _make_agent()
    mgr = LibraryManager.install(agent, libs_dir=tmp_path)

    (dir_a / "lm_all_a.py").write_text("def add(a, b): return a + b + 10\n")
    (dir_b / "lm_all_b.py").write_text("def add(a, b): return a + b + 20\n")
    mgr.reload()

    assert sys.modules["lm_all_a"].add(0, 0) == 10
    assert sys.modules["lm_all_b"].add(0, 0) == 20


def _skill_source(
    version: int,
    *,
    fail: bool = False,
    async_detach: bool = False,
    returns_coroutine: bool = False,
    returns_task: bool = False,
) -> str:
    """A library whose Skill records attach/detach on the agent's ``events`` list.

    ``async_detach`` makes ``detach()`` an ``async def``; ``returns_coroutine``
    makes it a plain ``def`` that returns a coroutine doing the work;
    ``returns_task`` makes it return that work already scheduled as a task.
    """
    raise_line = "        raise RuntimeError('broken attach')\n" if fail else ""
    detach = "    async def detach(self):\n" if async_detach else "    def detach(self):\n"
    if returns_coroutine:
        detach += "        return self._finish_detach()\n\n    async def _finish_detach(self):\n"
    if returns_task:
        detach += (
            "        import asyncio\n"
            "        return asyncio.get_running_loop().create_task(self._finish_detach())\n\n"
            "    async def _finish_detach(self):\n"
        )
    return (
        # Vary the size too: a same-size rewrite within a second reuses the stale .pyc.
        f"# {'v' * version}\n"
        "from nooa.skill import Skill\n\n"
        "class Lib(Skill):\n"
        f'    """Library v{version}."""\n\n'
        "    def attach(self, agent):\n"
        "        super().attach(agent)\n"
        f"        agent.events.append(('attach', {version}))\n"
        f"{raise_line}\n"
        f"{detach}"
        f"        self._agent.events.append(('detach', {version}))\n"
        "        Skill.detach(self)\n"
    )


class _FakeQueueManager:
    """Records which skills had their channels removed."""

    def __init__(self) -> None:
        self.removed: list[object] = []

    def remove_owned(self, owner: object) -> None:
        self.removed.append(owner)


def _install_versioned(
    tmp_path: Path, lib_name: str, **detach: bool
) -> tuple[_FakeAgent, LibraryManager, Path]:
    lib_dir = _make_lib_dir(tmp_path, lib_name, _skill_source(1, **detach))
    agent = _make_agent()
    agent.events = []
    agent.queue_manager = _FakeQueueManager()
    mgr = LibraryManager.install(agent, libs_dir=tmp_path)
    return agent, mgr, lib_dir


def test_library_manager_reload_detaches_the_previous_instance(tmp_path: Path):
    """A reload retires the old instance: detach() runs and its channels are removed."""
    agent, mgr, lib_dir = _install_versioned(tmp_path, "lm_detach")
    old = agent.lm_detach

    (lib_dir / "lm_detach.py").write_text(_skill_source(2))
    mgr.reload()

    assert agent.lm_detach is not old
    assert agent.events == [("attach", 1), ("detach", 1), ("attach", 2)]
    assert agent.queue_manager.removed == [old]
    assert old._agent is None


def test_library_manager_failed_reload_restores_the_previous_instance(tmp_path: Path):
    """If the new attach() raises, its channels go and the old instance is attached again."""
    agent, mgr, lib_dir = _install_versioned(tmp_path, "lm_restore")
    old = agent.lm_restore

    (lib_dir / "lm_restore.py").write_text(_skill_source(2, fail=True))
    with pytest.raises(RuntimeError, match="broken attach"):
        mgr._reload("lm_restore")

    assert agent.lm_restore is old
    assert old._agent is agent
    assert agent.events == [("attach", 1), ("detach", 1), ("attach", 2), ("attach", 1)]
    failed = agent.queue_manager.removed[1]
    assert agent.queue_manager.removed == [old, failed]
    assert failed is not old


@pytest.mark.asyncio
async def test_library_manager_refuses_an_async_detach_in_a_running_loop(tmp_path: Path):
    """An async def detach() cannot finish before the swap here: refuse before it runs."""
    import asyncio

    agent, mgr, lib_dir = _install_versioned(tmp_path, "lm_refuse", async_detach=True)
    old = agent.lm_refuse

    (lib_dir / "lm_refuse.py").write_text(_skill_source(2, async_detach=True))
    with pytest.raises(RuntimeError, match="detach\\(\\) is async"):
        mgr.reload()
    await asyncio.sleep(0)

    assert agent.lm_refuse is old
    assert old._agent is agent
    assert agent.events == [("attach", 1)]
    assert agent.queue_manager.removed == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "detach", [{"returns_coroutine": True}, {"returns_task": True}], ids=["coroutine", "task"]
)
async def test_library_manager_started_detach_is_never_undone_by_a_restore(
    tmp_path: Path, detach: dict[str, bool]
):
    """A plain detach() returned started work: the swap goes on, and a failed attach
    does not put the previous instance back for that work to undo."""
    import asyncio

    lib_name = "lm_started_" + next(iter(detach))
    agent, mgr, lib_dir = _install_versioned(tmp_path, lib_name, **detach)
    old = getattr(agent, lib_name)

    (lib_dir / f"{lib_name}.py").write_text(_skill_source(2, fail=True, **detach))
    with pytest.raises(RuntimeError, match="broken attach"):
        mgr._reload(lib_name)
    await asyncio.sleep(0)
    await asyncio.sleep(0)  # the scheduled detach runs

    assert getattr(agent, lib_name) is not old
    assert old._agent is None
    assert agent.events == [("attach", 1), ("attach", 2), ("detach", 1)]
    assert agent.queue_manager.removed[0] is old


@pytest.mark.parametrize(
    "detach", [{"async_detach": True}, {"returns_coroutine": True}], ids=["async-def", "returns"]
)
def test_library_manager_runs_an_async_detach_without_a_loop(
    tmp_path: Path, detach: dict[str, bool]
):
    lib_name = "lm_arun_" + next(iter(detach))
    agent, mgr, lib_dir = _install_versioned(tmp_path, lib_name, **detach)
    old = getattr(agent, lib_name)

    (lib_dir / f"{lib_name}.py").write_text(_skill_source(2, **detach))
    mgr.reload()

    assert agent.events == [("attach", 1), ("detach", 1), ("attach", 2)]
    assert agent.queue_manager.removed == [old]
    assert old._agent is None


def test_library_manager_a_failing_async_detach_still_retires_without_a_loop(tmp_path: Path):
    """An async detach() that raises is logged, as a sync one is; the reload goes on."""
    failing = _skill_source(1, async_detach=True).replace(
        "    async def detach(self):\n",
        "    async def detach(self):\n        raise RuntimeError('broken detach')\n",
    )
    lib_dir = _make_lib_dir(tmp_path, "lm_afail", failing)
    agent = _make_agent()
    agent.events = []
    agent.queue_manager = _FakeQueueManager()
    mgr = LibraryManager.install(agent, libs_dir=tmp_path)
    old = agent.lm_afail

    (lib_dir / "lm_afail.py").write_text(_skill_source(2))
    mgr._reload("lm_afail")

    assert agent.lm_afail is not old
    assert agent.events == [("attach", 1), ("attach", 2)]
    assert agent.queue_manager.removed == [old]


@pytest.mark.asyncio
async def test_skill_writing_reports_a_refused_reload(tmp_path: Path):
    """Without a registry, SkillWriting.reload() reports the refusal instead of raising."""
    agent = _make_agent()
    agent.events = []
    libs = SkillWriting(agent, path=tmp_path)
    _make_lib_dir(tmp_path, "rl_async", _skill_source(1, async_detach=True))
    assert "OK" in await libs.reload("rl_async")
    old = agent.rl_async

    (tmp_path / "rl_async" / "rl_async.py").write_text(_skill_source(2, async_detach=True))
    result = await libs.reload("rl_async")

    assert "was not reloaded: its detach() is async" in result
    assert agent.rl_async is old


def test_library_manager_reload_removes_a_dropped_channel(tmp_path: Path):
    """A channel the new version no longer registers is removed with the old instance."""
    from nooa.runtime.channels import QueueManager

    def source(channel: str) -> str:
        return (
            f"# {channel}\n"
            "from nooa.skill import Skill\n\n"
            "class Lib(Skill):\n"
            "    def attach(self, agent):\n"
            "        super().attach(agent)\n"
            f"        self.register_channel({channel!r}, description='events')\n"
        )

    lib_dir = _make_lib_dir(tmp_path, "lm_channels", source("old_name"))
    agent = _make_agent()
    agent.queue_manager = QueueManager()
    mgr = LibraryManager.install(agent, libs_dir=tmp_path)
    assert set(agent.queue_manager.channels()) == {"old_name"}

    (lib_dir / "lm_channels.py").write_text(source("new_name_longer"))
    mgr.reload()

    channels = agent.queue_manager.channels()
    assert set(channels) == {"new_name_longer"}
    assert channels["new_name_longer"].owner is agent.lm_channels


# ---------------------------------------------------------------------------
# SkillWriting.create
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_writes_pyproject_and_init(tmp_path: Path):
    """create() writes pyproject.toml (with name/version) and __init__.py (with docstring)."""
    libs = SkillWriting(_make_agent(), path=tmp_path)
    await libs.create("mylib", DESCRIPTION)

    pyproject = (tmp_path / "mylib" / "pyproject.toml").read_text()
    assert 'name = "mylib"' in pyproject
    assert 'version = "0.1.0"' in pyproject

    init_py = (tmp_path / "mylib" / "__init__.py").read_text()
    assert DESCRIPTION in init_py
    assert "from nooa.skill import Skill" in init_py
    assert "class Mylib(Skill):" in init_py


@pytest.mark.asyncio
async def test_create_text_skill_without_a_registry_is_refused(tmp_path: Path):
    """Without a skill registry nothing loads a SKILL.md, so none is written."""
    libs = SkillWriting(_make_agent(), path=tmp_path)
    result = await libs.create("notes", DESCRIPTION, text="Steps.")
    assert result.startswith("Not created")
    assert not (tmp_path / "notes").exists()


@pytest.mark.asyncio
async def test_create_does_not_write_source_file(tmp_path: Path):
    """create() only scaffolds the package — no code files are written."""
    libs = SkillWriting(_make_agent(), path=tmp_path)
    await libs.create("mylib", DESCRIPTION)
    py_files = [p for p in (tmp_path / "mylib").iterdir() if p.suffix == ".py"]
    assert py_files == [tmp_path / "mylib" / "__init__.py"]


# ---------------------------------------------------------------------------
# SkillWriting.list
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_returns_lib_names(tmp_path: Path):
    """list() returns sorted names of libraries detected by pyproject.toml."""
    libs = SkillWriting(_make_agent(), path=tmp_path)
    await libs.create("alpha", "Alpha lib")
    await libs.create("beta", "Beta lib")
    (tmp_path / "empty_dir").mkdir()  # no pyproject.toml — must not appear
    assert await libs.list() == ["alpha", "beta"]


@pytest.mark.asyncio
async def test_list_empty_when_no_libs(tmp_path: Path):
    libs = SkillWriting(_make_agent(), path=tmp_path)
    assert (
        await libs.list() == []
    )  # ---------------------------------------------------------------------------


# SkillWriting.view_file
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# SkillWriting.run_tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_tests_passes(tmp_path: Path):
    """run_tests() on a library with a passing test returns output containing 'passed'."""
    libs = SkillWriting(_make_agent(), path=tmp_path)
    await libs.create("rt_math", DESCRIPTION)
    (tmp_path / "rt_math" / "rt_math.py").write_text(SIMPLE_SOURCE)
    tests_dir = tmp_path / "rt_math" / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    (tests_dir / "test_rt_math.py").write_text(
        "from rt_math.rt_math import add\ndef test_add(): assert add(1, 2) == 3\n"
    )
    output = await libs.run_tests("rt_math")
    assert "passed" in output.lower(), output


@pytest.mark.asyncio
async def test_run_tests_uses_a_given_shell_and_then_requires_no_shell_skill(tmp_path: Path):
    class _NoShellAgent:
        runtime = SimpleNamespace()

    class _RecordingShell:
        def __init__(self) -> None:
            self.commands: list[str] = []

        async def run(self, cmd: str, timeout: float = 30) -> str:
            self.commands.append(cmd)
            return "1 passed"

    shell = _RecordingShell()
    libs = SkillWriting(_NoShellAgent(), path=tmp_path, shell=shell)
    assert libs.requires == ()
    assert SkillWriting.requires == ("nemo.shell",)
    await libs.create("rt_given", DESCRIPTION)
    assert await libs.run_tests("rt_given") == "1 passed"
    assert len(shell.commands) == 1 and "pytest" in shell.commands[0]


@pytest.mark.asyncio
async def test_run_tests_passes_when_pythonpath_is_unset_and_shell_uses_nounset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """run_tests() must not expand an unset PYTHONPATH under ``set -u``."""

    class _NounsetShell(_FakeShell):
        async def run(self, command, timeout=120.0):
            import os
            import subprocess

            from nooa.tools._results import RunResult

            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            result = subprocess.run(
                ["bash", "-u", "-c", command],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
            return RunResult(
                stdout=result.stdout.strip(),
                stderr=result.stderr.strip(),
                returncode=result.returncode,
            )

    agent = _make_agent()
    agent.shell = _NounsetShell()
    libs = SkillWriting(agent, path=tmp_path)
    await libs.create("rt_nounset", DESCRIPTION)
    (tmp_path / "rt_nounset" / "rt_nounset.py").write_text(SIMPLE_SOURCE)
    tests_dir = tmp_path / "rt_nounset" / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    (tests_dir / "test_rt_nounset.py").write_text(
        "from rt_nounset.rt_nounset import add\ndef test_add(): assert add(1, 2) == 3\n"
    )

    monkeypatch.delenv("PYTHONPATH", raising=False)
    output = await libs.run_tests("rt_nounset")

    assert "passed" in output.lower(), output
    assert "unbound variable" not in output.lower(), output


# ---------------------------------------------------------------------------
# SkillWriting.reload — failure reporting
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reload_reports_registry_failure(tmp_path: Path):
    """A reload that the registry rejects must NOT be reported as loaded."""

    class _FailingSkills:
        def discover_libs(self, path):
            pass

        def activate(self, patterns):
            pass

        def loaded(self):
            return []

        async def reload(self, name: str) -> str:
            return f"Reload failed for {name}: boom"

    agent = _make_agent()
    agent.skills = _FailingSkills()
    libs = SkillWriting(agent, path=tmp_path)
    await libs.create("rl_fail", DESCRIPTION)
    (tmp_path / "rl_fail" / "rl_fail.py").write_text(SIMPLE_SOURCE)

    result = await libs.reload("rl_fail")

    assert "OK — written and loaded" not in result
    assert "not loaded" in result.lower()
    assert "boom" in result


@pytest.mark.asyncio
async def test_reload_reports_success(tmp_path: Path):
    """A reload the registry accepts is reported as loaded."""

    class _OkSkills:
        def discover_libs(self, path):
            pass

        def activate(self, patterns):
            pass

        def loaded(self):
            return []

        async def reload(self, name: str) -> str:
            return f"Reloaded {name} (self.rl_ok)"

    agent = _make_agent()
    agent.skills = _OkSkills()
    libs = SkillWriting(agent, path=tmp_path)
    await libs.create("rl_ok", DESCRIPTION)
    (tmp_path / "rl_ok" / "rl_ok.py").write_text(SIMPLE_SOURCE)

    result = await libs.reload("rl_ok")

    assert "OK — written and loaded" in result


# ---------------------------------------------------------------------------
# Skill names (m7) and attribute collisions (M3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad", ["../../escaped", "a/b", "..", "a\\b", "", "1abc", "with space", "class"]
)
@pytest.mark.asyncio
async def test_a_skill_name_that_is_not_identifier_like_is_refused_everywhere(
    tmp_path: Path, bad: str
):
    libs = SkillWriting(_make_agent(), path=tmp_path / "skills")
    for attempt in (
        libs.create(bad, DESCRIPTION),
        libs.create(bad, DESCRIPTION, text="Steps."),
        libs.reload(bad),
        libs.run_tests(bad),
    ):
        with pytest.raises(ValueError, match="choose another name"):
            await attempt
    with pytest.raises(ValueError, match="Invalid skill name"):
        libs.path(bad)
    # Nothing was written outside (or inside) the skills directory.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["skills"]
    assert list((tmp_path / "skills").iterdir()) == []


@pytest.mark.asyncio
async def test_a_text_skill_name_may_contain_a_hyphen_but_a_code_skill_name_may_not(
    tmp_path: Path,
):
    libs = SkillWriting(_make_agent(), path=tmp_path)
    assert libs.path("release-notes").endswith("release-notes")
    with pytest.raises(ValueError, match="Python identifier"):
        await libs.create("release-notes", DESCRIPTION)


@pytest.mark.asyncio
async def test_a_code_skill_named_like_an_agent_attribute_is_refused(tmp_path: Path):
    agent = _make_agent()
    shell = agent.shell
    libs = SkillWriting(agent, path=tmp_path)
    result = await libs.create("shell", DESCRIPTION)
    assert result.startswith("Not created")
    assert "self.shell is already an attribute" in result
    assert "choose another name" in result
    assert not (tmp_path / "shell").exists()
    assert agent.shell is shell


@pytest.mark.asyncio
async def test_reload_never_replaces_a_non_skill_attribute(tmp_path: Path):
    """A skill directory written by hand under an attribute's name is not attached."""
    agent = _make_agent()
    shell = agent.shell
    libs = SkillWriting(agent, path=tmp_path)
    _make_lib_dir(tmp_path, "shell", SIMPLE_SOURCE)
    result = await libs.reload("shell")
    assert "not loaded" in result.lower()
    assert "choose another name" in result
    assert agent.shell is shell


@pytest.mark.asyncio
async def test_reload_of_a_text_only_directory_does_not_import_it_as_a_module(tmp_path: Path):
    agent = _make_agent()
    libs = SkillWriting(agent, path=tmp_path)
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "SKILL.md").write_text("---\nname: notes\n---\nHi.\n")
    result = await libs.reload("notes")
    assert "not loaded" in result.lower()
    assert "notes" not in vars(agent)


# ---------------------------------------------------------------------------
# Reserved names and the manager fallback's ownership (CodeRabbit on #556)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reserved", ["_notes", "-notes", "_", "runtime", "event_manager"])
@pytest.mark.asyncio
async def test_a_reserved_registry_name_is_refused_for_text_and_code_skills(
    tmp_path: Path, reserved: str
):
    from nooa.skill_registry import SkillRegistry

    agent = _make_agent()
    agent.skills = SkillRegistry(agent)
    libs = SkillWriting(agent, path=tmp_path / "skills")
    attempts = [libs.create(reserved, DESCRIPTION, text="Steps.")]
    if not reserved.startswith("-"):
        attempts.append(libs.create(reserved, DESCRIPTION))
    for attempt in attempts:
        with pytest.raises(ValueError, match="reserved.*choose another name"):
            await attempt
    assert list((tmp_path / "skills").iterdir()) == []


@pytest.mark.parametrize("name", ["release-notes", "a-"])
@pytest.mark.asyncio
async def test_a_hyphenated_text_skill_name_is_created_and_loaded(tmp_path: Path, name: str):
    from nooa.skill_registry import SkillRegistry

    agent = _make_agent()
    agent.skills = SkillRegistry(agent)
    libs = SkillWriting(agent, path=tmp_path)
    result = await libs.create(name, DESCRIPTION, text="Steps.")
    assert result.startswith("Created text skill"), result
    assert f"local.{name}" in agent.skills.loaded()
    assert "Steps." in str(getattr(agent, name.replace("-", "_")).__doc__)


@pytest.mark.asyncio
async def test_the_manager_fallback_refuses_a_skill_named_like_another_skill(tmp_path: Path):
    """Without a registry, an unrelated skill (here SkillWriting itself) is not a reload."""
    agent = _make_agent()
    libs = SkillWriting(agent, path=tmp_path)
    agent.skill_writing = libs
    result = await libs.create("skill_writing", DESCRIPTION)
    assert result.startswith("Not created"), result
    assert "self.skill_writing is already an attribute" in result
    assert not (tmp_path / "skill_writing").exists()
    # A hand-written directory under that name is not attached either.
    _make_lib_dir(tmp_path, "skill_writing", SIMPLE_SOURCE)
    result = await libs.reload("skill_writing")
    assert "not loaded" in result.lower()
    assert agent.skill_writing is libs


@pytest.mark.asyncio
async def test_the_manager_fallback_still_reloads_the_same_local_skill(tmp_path: Path):
    agent = _make_agent()
    libs = SkillWriting(agent, path=tmp_path)
    await libs.create("rl_same", DESCRIPTION)
    (tmp_path / "rl_same" / "rl_same.py").write_text(SIMPLE_SOURCE)
    assert "OK — written and loaded" in await libs.reload("rl_same")
    first = agent.rl_same
    assert "OK — written and loaded" in await libs.reload("rl_same")
    assert agent.rl_same is not first
    assert Path(agent.rl_same.source_dir).resolve() == (tmp_path / "rl_same").resolve()


def test_a_saved_skill_whose_name_is_taken_is_skipped_with_a_visible_line(tmp_path: Path, caplog):
    """Loading saved skills skips a name the agent already has, but says so."""
    import logging

    from nooa.skill_registry import SkillRegistry

    agent = _make_agent()
    shell = agent.shell
    agent.skills = SkillRegistry(agent)
    _make_lib_dir(tmp_path, "shell", SIMPLE_SOURCE)  # a code skill under an attribute's name
    text_dir = tmp_path / "runtime"  # a text skill under another attribute's name
    text_dir.mkdir()
    (text_dir / "SKILL.md").write_text("---\nname: runtime\ndescription: d\n---\n\nbody\n")
    with caplog.at_level(logging.WARNING, logger="nooa.skill_registry"):
        SkillWriting(agent, path=tmp_path)
    assert agent.shell is shell
    expected = [
        "skill 'runtime' not loaded: the agent already has an attribute named runtime; "
        "rename the skill",
        "skill 'shell' not loaded: the agent already has an attribute named shell; "
        "rename the skill",
    ]
    assert agent.skills.name_conflicts() == expected
    status = agent.skills.status()
    assert all(line in status for line in expected)
    # The registry's own lines: the set-up report repeats each one on the logger nooa.setup.
    warned = [
        r.getMessage()
        for r in caplog.records
        if r.name == "nooa.skill_registry" and "not loaded" in r.getMessage()
    ]
    assert len(warned) == 2


@pytest.mark.asyncio
async def test_an_older_libs_dir_is_not_loaded_and_the_status_says_so(tmp_path: Path):
    from nooa.skill_registry import SkillRegistry
    from nooa.tools.library_writing_lib import LEGACY_LIBS_NOTICE

    (tmp_path / "libs").mkdir()
    _make_lib_dir(tmp_path / "libs", "old_lib", SIMPLE_SOURCE)
    agent = _make_agent()
    agent.skills = SkillRegistry(agent)
    libs = SkillWriting(agent, path=tmp_path / "skills")
    assert await libs.list() == []
    assert "local.old_lib" not in agent.skills.loaded()
    assert agent.skills.status().splitlines().count(LEGACY_LIBS_NOTICE) == 1
    assert LEGACY_LIBS_NOTICE == (
        "Skills in .nooa/libs are no longer loaded; move them to .nooa/skills."
    )


@pytest.mark.asyncio
async def test_no_libs_notice_without_an_older_libs_dir(tmp_path: Path):
    from nooa.skill_registry import SkillRegistry

    agent = _make_agent()
    agent.skills = SkillRegistry(agent)
    SkillWriting(agent, path=tmp_path / "skills")
    assert ".nooa/libs" not in agent.skills.status()
