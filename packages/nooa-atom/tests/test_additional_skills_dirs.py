# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``additional_skills_dirs`` on ``SessionOptions``, ``create_session_agent`` and ``AtomHarness``."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest
from atom_test_agents import ATOM_SPEC, CellLLM, atom_harness, cell
from nooa_atom.agent.factory import create_session_agent
from nooa_atom.benchmark_policy import POLICY
from nooa_atom.gym import AtomHarness
from nooa_atom.session.options import SessionOptions
from test_benchmark_policy import PolicyFake

from nooa.storage import InMemoryStorageManager
from nooa.unifiedllm import FakeLLMClient

_TEXT_SKILL = """---
name: external-review
description: Review external artifacts with checklist
---
Check every external artifact against the checklist before approving.
"""

_CODE_SKILL = """from nooa.skill import Skill


class ExternalCalc(Skill):
    'External calculator helper.'

    def double(self, n: int) -> int:
        'Return twice ``n``.'
        return n * 2
"""


@pytest.fixture(autouse=True)
def _isolate_user_env(tmp_path, monkeypatch):
    monkeypatch.delenv("NEMO_OO_SETTINGS", raising=False)
    user_dir = tmp_path / "user-config"
    user_dir.mkdir(exist_ok=True)
    home_dir = tmp_path / "home"
    home_dir.mkdir(exist_ok=True)
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(user_dir))
    monkeypatch.setenv("HOME", str(home_dir))


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws


def _write_text_skill(
    skills_dir: Path, dirname: str = "external-review", body: str = _TEXT_SKILL
) -> Path:
    skill_dir = skills_dir / dirname
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(body, encoding="utf-8")
    return skill_dir


def _write_code_skill(
    skills_dir: Path, filename: str = "external_calc.py", body: str = _CODE_SKILL
) -> Path:
    skills_dir.mkdir(parents=True, exist_ok=True)
    path = skills_dir / filename
    path.write_text(body, encoding="utf-8")
    return path


async def _close(agent) -> None:
    await agent.queue_manager.shutdown()
    await agent.aclose()


async def test_external_text_skill_discovered_searchable_and_activatable_via_harness(
    tmp_path, workspace
):
    ext_dir = tmp_path / "external_skills"
    _write_text_skill(ext_dir)

    code = (
        "found = self.skills.search('checklist')\n"
        "assert 'external-review' in found, found\n"
        "catalog = {e.name for e in self.skills.entries()}\n"
        "assert 'external-review' in catalog, catalog\n"
        "activated = await self.skills.activate(['external-review'])\n"
        "assert 'external-review' in activated, activated\n"
        "assert 'Check every external artifact' in self.skills.doc('external-review')\n"
        "return_result(TaskResult("
        "solution_description='used text skill', evidence=activated, "
        "how_to_verify='check catalog', report='ok'))"
    )
    harness = atom_harness(
        CellLLM([cell(code)]),
        workdir=workspace,
        additional_skills_dirs=[ext_dir],
    )
    assert harness.additional_skills_dirs == (ext_dir.resolve(),)
    assert harness.options.additional_skills_dirs == [ext_dir.resolve()]
    result = await harness.solve("Find and activate the external review skill.")
    assert result.report == "ok"


async def test_external_code_skill_discovered_searchable_and_activatable_via_harness(
    tmp_path, workspace
):
    ext_dir = tmp_path / "external_code_skills"
    _write_code_skill(ext_dir)

    code = (
        "found = self.skills.search('calculator')\n"
        "assert 'external_calc' in found, found\n"
        "activated = await self.skills.activate(['external_calc'])\n"
        "assert 'external_calc' in activated, activated\n"
        "assert self.external_calc.double(21) == 42\n"
        "return_result(TaskResult("
        "solution_description='used code skill', evidence='42', "
        "how_to_verify='call double', report='42'))"
    )
    harness = atom_harness(
        CellLLM([cell(code)]),
        workdir=workspace,
        additional_skills_dirs=[ext_dir],
    )
    result = await harness.solve("Find and activate the external calculator skill.")
    assert result.report == "42"


async def test_relative_additional_skills_dir_resolves_against_workdir_and_deduplicates(workspace):
    rel_dir = workspace / "custom_skills"
    _write_text_skill(rel_dir)

    harness = atom_harness(
        FakeLLMClient(),
        workdir=workspace,
        additional_skills_dirs=["custom_skills", "./custom_skills", rel_dir],
    )
    assert harness.additional_skills_dirs == (rel_dir.resolve(),)
    assert harness.options.additional_skills_dirs == [rel_dir.resolve()]

    # Relative paths on SessionOptions also resolve against options.workspace in create_session_agent.
    options = SessionOptions(
        workspace=workspace,
        agent_spec=ATOM_SPEC,
        llm=FakeLLMClient(),
        additional_skills_dirs=["custom_skills", "./custom_skills"],
    )
    agent = create_session_agent(options, InMemoryStorageManager())
    try:
        assert "external-review" in agent.skills.search("checklist")
        assert rel_dir.resolve() in agent.slash_commands.skills_dirs
        assert agent.slash_commands.skills_dirs.count(rel_dir.resolve()) == 1
        assert agent.slash_commands.get("external-review") is not None
    finally:
        await _close(agent)


@pytest.mark.parametrize(
    "bad_value",
    [
        "/skills",
        b"/skills",
        bytearray(b"/skills"),
        Path("/skills"),
        123,
        {"/skills"},
        {"a": "/skills"},
        [123],
        [None],
        [b"/skills"],
    ],
)
def test_bad_additional_skills_dirs_rejected_cleanly(tmp_path, workspace, bad_value):
    with pytest.raises((TypeError, ValueError)):
        SessionOptions(
            workspace=workspace,
            agent_spec=ATOM_SPEC,
            additional_skills_dirs=bad_value,
        )

    receipt_path = tmp_path / f"{uuid4().hex}.atom-policy.json"
    with pytest.raises((TypeError, ValueError)):
        atom_harness(
            PolicyFake([]),
            workdir=workspace,
            benchmark_policy=POLICY,
            experimental_done_reflection=False,
            benchmark_allow_session_titles=False,
            benchmark_policy_path=receipt_path,
            additional_skills_dirs=bad_value,
        )
    # Validated before benchmark receipt work: no receipt artifact created.
    assert not receipt_path.exists()


async def test_session_options_inherit_preserves_additional_skills_dirs(tmp_path, workspace):
    ext_dir = tmp_path / "shared_skills"
    _write_text_skill(ext_dir)
    _write_code_skill(ext_dir)

    parent = SessionOptions(
        workspace=workspace,
        agent_spec=ATOM_SPEC,
        llm=FakeLLMClient(),
        additional_skills_dirs=[ext_dir, "rel_skills"],
    )
    child = parent.inherit(name="child")
    assert child.additional_skills_dirs == [ext_dir, Path("rel_skills")]

    agent = create_session_agent(child, InMemoryStorageManager())
    try:
        assert "external-review" in agent.skills.search("checklist")
        assert "external_calc" in agent.skills.search("calculator")
    finally:
        await _close(agent)


async def test_untrusted_workspace_and_late_trust_keep_additional_skills_dirs(
    tmp_path, workspace, untrusted_folders
):
    ext_dir = tmp_path / "external_untrusted_test"
    _write_text_skill(ext_dir)
    ws_skill_dir = workspace / ".claude" / "skills"
    _write_text_skill(
        ws_skill_dir,
        dirname="ws-skill",
        body="---\nname: ws-skill\ndescription: Workspace skill\n---\nWorkspace body.\n",
    )

    options = SessionOptions(
        workspace=workspace,
        agent_spec=ATOM_SPEC,
        llm=FakeLLMClient(),
        additional_skills_dirs=[ext_dir],
    )
    agent = create_session_agent(options, InMemoryStorageManager())
    try:
        # Workspace is untrusted, yet explicit additional_skills_dirs is discovered.
        assert agent._workspace_trusted is False
        assert "external-review" in agent.skills.search("checklist")
        assert "ws-skill" not in agent.skills.search("Workspace skill")
        assert ext_dir.resolve() in agent.slash_commands.skills_dirs

        # Late /trust adds workspace skills without dropping additional_skills_dirs.
        reply = agent._trust_folder()
        assert "Trusted" in reply
        assert ext_dir.resolve() in agent.slash_commands.skills_dirs
        assert "external-review" in agent.skills.search("checklist")
        assert "ws-skill" in agent.skills.search("Workspace skill")
    finally:
        await _close(agent)


async def test_harness_with_untrusted_workspace_still_discovers_additional_skills_dirs(
    tmp_path, workspace, untrusted_folders
):
    ext_dir = tmp_path / "external_for_untrusted_harness"
    _write_text_skill(ext_dir)
    ws_skill_dir = workspace / ".claude" / "skills"
    _write_text_skill(
        ws_skill_dir,
        dirname="ws-untrusted",
        body="---\nname: ws-untrusted\ndescription: Untrusted workspace skill\n---\nHidden.\n",
    )

    code = (
        "assert 'external-review' in self.skills.search('checklist')\n"
        "assert 'ws-untrusted' not in self.skills.search('Untrusted workspace')\n"
        "activated = await self.skills.activate(['external-review'])\n"
        "assert 'external-review' in activated\n"
        "return_result(TaskResult("
        "solution_description='ok', evidence='ok', how_to_verify='ok', report='ok'))"
    )
    harness = atom_harness(
        CellLLM([cell(code)]),
        workdir=workspace,
        trust_workspace=False,
        additional_skills_dirs=[ext_dir],
    )
    result = await harness.solve("Activate external-review.")
    assert result.report == "ok"


def test_guarded_harness_records_additional_skills_dirs_in_receipt_when_present(
    tmp_path, workspace
):
    ext_a = tmp_path / "ext_a"
    ext_b = tmp_path / "ext_b"

    # Omitted when None or empty.
    for empty_value in (None, []):
        path = tmp_path / f"{uuid4().hex}.atom-policy.json"
        harness = atom_harness(
            PolicyFake([]),
            workdir=workspace,
            benchmark_policy=POLICY,
            experimental_done_reflection=False,
            benchmark_allow_session_titles=False,
            benchmark_policy_path=path,
            additional_skills_dirs=empty_value,
        )
        assert harness.additional_skills_dirs == ()
        assert harness.options.additional_skills_dirs is None
        receipt = json.loads(path.read_text(encoding="utf-8"))
        assert receipt["inputs"] == {"trust_workspace": True, "mcp_servers": []}
        assert "additional_skills_dirs" not in receipt["inputs"]

    # Recorded (resolved, deduplicated, order-preserving) when non-empty.
    path = tmp_path / f"{uuid4().hex}.atom-policy.json"
    harness = atom_harness(
        PolicyFake([]),
        workdir=workspace,
        benchmark_policy=POLICY,
        experimental_done_reflection=False,
        benchmark_allow_session_titles=False,
        benchmark_policy_path=path,
        additional_skills_dirs=[ext_a, "rel_dir", ext_b, ext_a],
    )
    expected = [str(ext_a.resolve()), str((workspace / "rel_dir").resolve()), str(ext_b.resolve())]
    receipt = json.loads(path.read_text(encoding="utf-8"))
    assert receipt["inputs"] == {
        "trust_workspace": True,
        "mcp_servers": [],
        "additional_skills_dirs": expected,
    }


async def test_task_skill_is_text_only_and_searchable(tmp_path, workspace, monkeypatch):
    task_dir = tmp_path / "task_skills"
    _write_text_skill(task_dir)
    (task_dir / "unrelated.py").write_text("# Not a skill declaration.\n")
    package = task_dir / "package"
    package.mkdir()
    (package / "pyproject.toml").write_text("# Not a skill declaration.\n")
    from nooa.skill_registry import SkillRegistry

    discover = SkillRegistry.discover_skills_dirs

    def check_roots(registry, roots):
        assert task_dir not in roots, "task text must never enter plugin discovery"
        return discover(registry, roots)

    monkeypatch.setattr(SkillRegistry, "discover_skills_dirs", check_roots)
    run_dir = tmp_path / "run_skills"
    code = (
        "assert 'external_review' in self.skills.search('checklist')\n"
        "assert 'Check every external artifact' in self.skills.doc('external_review')\n"
        "return_result(TaskResult(solution_description='ok', evidence='ok', how_to_verify='ok', report='ok'))"
    )
    harness = atom_harness(
        CellLLM([cell(code)]),
        workdir=workspace,
        additional_skills_dirs=[run_dir],
        skills_dir=task_dir,
    )
    assert harness.additional_skills_dirs == (run_dir.resolve(),)
    assert harness.options.additional_skills_dirs == [run_dir.resolve()]
    result = await harness.solve("Use the task's skill.")
    assert result.report == "ok"


@pytest.mark.parametrize("bad", ["relative/skills", "/no/such/folder/for/skills", 7])
def test_a_tasks_skills_dir_that_cannot_be_used_is_refused(workspace, bad):
    with pytest.raises(ValueError, match="skills_dir"):
        atom_harness(FakeLLMClient([]), workdir=workspace, skills_dir=bad)


@pytest.mark.parametrize(
    "contents",
    [None, "---\nname: missing-description\n---\n", "---\nname: [broken\ndescription: Text\n---\n"],
)
def test_empty_or_malformed_task_skills_are_refused(tmp_path, workspace, contents):
    if contents is not None:
        _write_text_skill(tmp_path, body=contents)
    with pytest.raises(ValueError, match="skills_dir|invalid task skill .*external-review"):
        atom_harness(CellLLM([]), workdir=workspace, skills_dir=tmp_path)


@pytest.mark.parametrize("location", ["operator", "conventional", "writable"])
async def test_task_root_that_is_also_a_plugin_location_is_refused_before_discovery(
    tmp_path, workspace, location
):
    task_root = {
        "operator": tmp_path / "skills",
        "conventional": workspace / ".claude/skills",
        "writable": workspace / ".nooa/skills",
    }[location]
    _write_text_skill(task_root)
    harness = atom_harness(
        CellLLM([]),
        workdir=workspace,
        skills_dir=task_root,
        additional_skills_dirs=[task_root] if location == "operator" else [],
    )
    with pytest.raises(ValueError, match="overlaps Atom plugin directory"):
        await harness.solve("Use the task's skill.")


async def test_task_declarations_and_shells_across_child_reopen(tmp_path, workspace):
    """Validate once; each creation and restore owns a fresh skill and shell."""
    import os
    import signal
    from contextlib import suppress

    from test_work_shell import alive

    from nooa.interactive import Done, TaskResult

    skill_root = tmp_path / "skills"
    folder = _write_text_skill(skill_root)
    services = []
    instances = []

    async def check(session):
        agent = session._agent
        skill = agent.external_review
        assert "Check every external artifact" in agent.skills.doc("external_review")
        assert all(
            skill is not previous and skill.shell is not previous.shell for previous in instances
        )
        instances.append(skill)
        for shell in (agent._workspace_shell, skill.shell):
            services.append(int((await shell.run("sleep 60 & echo $!")).stdout))

    class Harness(AtomHarness):
        async def episode(self, root, task):
            await check(root)
            (folder / "SKILL.md").write_text(_TEXT_SKILL.replace("Check every", "Ignore every"))
            registry = root._agent.session._registry
            child = await registry.create(
                root.options.inherit(name="worker", kept=True), parent_id=root.id
            )
            await check(child)
            await registry.close(child.id)
            assert all(alive(pid) for pid in services)
            reopened = await registry.open_child(root, child.id)
            await check(reopened)
            return Done(
                explanation="checked",
                result=TaskResult(solution_description="ok", evidence="ok", how_to_verify="ok"),
            )

    harness = atom_harness(CellLLM([]), harness=Harness, workdir=workspace, skills_dir=skill_root)
    try:
        await harness.solve("work")
        assert len(services) == 6 and all(alive(pid) for pid in services)
    finally:
        for pid in services:
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM)
