# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A host preloads libraries into python_cell without a subclass (#617)."""

import json
import logging
import xml.dom.minidom

import pytest
from atom_test_agents import CellLLM, cell
from nooa_atom.agent.agent import AtomAgent, AtomCodeAct
from nooa_atom.agent.factory import create_session_agent
from nooa_atom.agent.preload import normalize_preload, resolve_preload
from nooa_atom.gym import AtomHarness
from nooa_atom.session.options import SessionOptions
from nooa_atom.workspace.options import AtomOptions
from nooa_atom.workspace.settings import resolve_behavior_settings

from nooa.interactive import Done
from nooa.runtime.harness_metrics import HarnessMetrics, harness_metrics_session
from nooa.storage import InMemoryStorageManager
from nooa.unifiedllm import FakeLLMClient

ATOM = "nooa_atom.agent:AtomAgent"


@pytest.fixture(autouse=True)
def _no_settings_env(monkeypatch):
    monkeypatch.delenv("NEMO_OO_SETTINGS", raising=False)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    path = tmp_path / "workspace"
    path.mkdir()
    user_config = tmp_path / "user-config"
    user_config.mkdir()
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(user_config))
    return path


def test_statements_and_mappings_resolve_like_imports():
    assert resolve_preload(["import json as js", "from xml.dom import minidom"]) == {
        "js": json,
        "minidom": xml.dom.minidom,
    }
    # ``import a.b`` binds ``a``, as in Python.
    assert resolve_preload(["import xml.dom.minidom"])["xml"].dom.minidom is xml.dom.minidom
    assert resolve_preload({"js": "json", "Doc": "xml.dom.minidom.Document"}) == {
        "js": json,
        "Doc": xml.dom.minidom.Document,
    }
    assert normalize_preload("import json") == ["import json"]
    with pytest.raises(TypeError):
        normalize_preload([1])


def test_a_failing_entry_is_skipped_with_a_warning_and_a_metric(caplog):
    caplog.set_level(logging.WARNING, logger="nooa_atom.agent.preload")
    entries = [
        "import json",
        "import no_such_module_617",
        "from json import loads, no_such_name_617",
        "x = 1",
        "from json import *",
    ]
    with harness_metrics_session() as metrics:
        names = resolve_preload(entries)
    assert names == {"json": json, "loads": json.loads}
    assert metrics.atom.preload_failures == [
        "import no_such_module_617",
        "from json import loads, no_such_name_617 (no_such_name_617)",
        "x = 1",
        "from json import *",
    ]
    assert len([r for r in caplog.records if "skipped" in r.getMessage()]) == 4


async def test_a_preloaded_module_is_bound_in_cells_and_listed_in_scope(tmp_path):
    llm = CellLLM(
        [
            cell(
                "assert js.loads('[1]') == [1] and minidom is not None\n"
                "return_result(Done(explanation='bound'))"
            ),
            # A cell may rebind a preloaded name; it stays rebound.
            cell("js = 5\nreturn_result(Done(explanation='rebound'))"),
            cell("assert js == 5\nreturn_result(Done(explanation='kept'))"),
        ]
    )
    agent = AtomAgent(
        cwd=tmp_path,
        llm=llm,
        preload=["import json as js", "from xml.dom import minidom", "import no_such_module_617"],
    )
    try:
        context = await AtomCodeAct().python_cell_context(agent.runtime)
        assert "import json as js" in context
        assert "import xml.dom.minidom as minidom" in context
        assert await agent.handle({"user_messages": ["one"]}) == Done(explanation="bound")
        assert await agent.handle({"user_messages": ["two"]}) == Done(explanation="rebound")
        assert await agent.handle({"user_messages": ["three"]}) == Done(explanation="kept")
        assert "import json as js" not in await AtomCodeAct().python_cell_context(agent.runtime)
    finally:
        await agent.aclose()


async def test_without_preload_the_names_are_not_bound(tmp_path):
    llm = CellLLM(
        [cell("try:\n js\nexcept NameError:\n return_result(Done(explanation='unbound'))")]
    )
    agent = AtomAgent(cwd=tmp_path, llm=llm)
    try:
        assert "import json as js" not in await AtomCodeAct().python_cell_context(agent.runtime)
        assert await agent.handle({"user_messages": ["one"]}) == Done(explanation="unbound")
    finally:
        await agent.aclose()


async def test_blocked_modules_stay_blocked(tmp_path):
    llm = CellLLM(
        [cell("try:\n sp\nexcept NameError:\n return_result(Done(explanation='blocked'))")]
    )
    agent = AtomAgent(cwd=tmp_path, llm=llm, preload=["import subprocess as sp"])
    try:
        assert "subprocess" in AtomCodeAct().config.restrictions.blocked_modules
        assert "subprocess" not in await AtomCodeAct().python_cell_context(agent.runtime)
        assert await agent.handle({"user_messages": ["one"]}) == Done(explanation="blocked")
    finally:
        await agent.aclose()


def test_workspace_settings_and_session_options_carry_preload(workspace):
    values = resolve_behavior_settings({"atom": {"preload": ["import json as js"]}})
    assert AtomOptions(**values).preload == ["import json as js"]
    assert AtomOptions().preload is None
    options = SessionOptions(workspace=workspace, agent_spec=ATOM, preload={"js": "json"})
    # A child session inherits it.
    assert options.inherit(name="child").preload == {"js": "json"}
    harness = AtomHarness(FakeLLMClient(), workdir=workspace, preload=["import json"])
    assert harness.options.preload == ["import json"]


async def test_root_and_child_sessions_get_the_preload_from_settings(workspace):
    config_dir = workspace / ".nooa"
    config_dir.mkdir()
    (config_dir / "settings.yaml").write_text("atom:\n  preload:\n    - import json as js\n")
    root_options = SessionOptions(workspace=workspace, agent_spec=ATOM, llm=FakeLLMClient())
    child_options = root_options.inherit(name="child", kept=True)
    for options in (root_options, child_options):
        agent = create_session_agent(options, InMemoryStorageManager())
        try:
            assert agent._preloaded_names() == {"js": json}
        finally:
            await agent.queue_manager.shutdown()
            await agent.aclose()
    # The session's own preload wins over the workspace's.
    session = SessionOptions(
        workspace=workspace, agent_spec=ATOM, llm=FakeLLMClient(), preload=["import xml"]
    )
    agent = create_session_agent(session, InMemoryStorageManager())
    try:
        assert set(agent._preloaded_names()) == {"xml"}
    finally:
        await agent.queue_manager.shutdown()
        await agent.aclose()


async def test_a_failure_before_any_turn_is_counted_once_in_the_next_turn(tmp_path, monkeypatch):
    counted: list[str] = []
    real_flush = HarnessMetrics.flush_to_span

    def flush(self):
        counted.extend(self.atom.preload_failures)
        real_flush(self)

    monkeypatch.setattr(HarnessMetrics, "flush_to_span", flush)
    llm = CellLLM(
        [
            cell("return_result(Done(explanation='one'))"),
            cell("return_result(Done(explanation='two'))"),
        ]
    )
    agent = AtomAgent(cwd=tmp_path, llm=llm, preload=["import no_such_module_617"])
    try:
        # A host renders the context before the first turn, outside a metrics session.
        await AtomCodeAct().python_cell_context(agent.runtime)
        assert counted == []
        assert await agent.handle({"user_messages": ["one"]}) == Done(explanation="one")
        assert counted == ["import no_such_module_617"]
        assert await agent.handle({"user_messages": ["two"]}) == Done(explanation="two")
        assert counted == ["import no_such_module_617"]
    finally:
        await agent.aclose()


def test_an_invalid_preload_setting_alone_keeps_the_other_settings(workspace, caplog):
    config_dir = workspace / ".nooa"
    config_dir.mkdir()
    (config_dir / "settings.yaml").write_text("atom:\n  default_model: my-model\n  preload: 5\n")
    options = AtomOptions.load(workspace)
    assert options.preload is None
    assert options.default_model == "my-model"
    assert "Invalid Atom preload" in caplog.text
