# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the release-gate alias resolution (no provider calls)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from nooa.unifiedllm.registry import reload_registry
from tests.integration import _release_gate as gate


def _write(path: Path, body: str) -> Path:
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


@pytest.fixture
def layers(tmp_path, monkeypatch):
    """Isolated registry: one supplied gate YAML plus an empty user and project layer."""
    user = tmp_path / "user"
    project = tmp_path / "project"
    user.mkdir()
    project.mkdir()
    supplied = _write(
        tmp_path / "gate.yaml",
        """
        models:
          release-gate-openai:
            model_name: openai/route-from-gate-config
            api_base: https://gateway.example/v1
            api_key_env: GATE_TEST_KEY
        """,
    )
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(user))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(project))
    monkeypatch.setenv("NEMO_OO_LLM_CONFIG", str(supplied))
    monkeypatch.chdir(tmp_path)
    reload_registry()
    yield {"user": user, "project": project, "supplied": supplied, "tmp": tmp_path}
    monkeypatch.undo()
    reload_registry()


def test_alias_from_supplied_gate_config_resolves(layers):
    assert gate.gate_host("openai") == "gateway.example"


def test_later_supplied_file_wins(layers, monkeypatch):
    """Several NEMO_OO_LLM_CONFIG files merge last-wins, as the registry does."""
    later = _write(
        layers["tmp"] / "later.yaml",
        """
        models:
          release-gate-openai:
            model_name: openai/later-route
            api_base: https://later.example/v1
        """,
    )
    monkeypatch.setenv("NEMO_OO_LLM_CONFIG", f"{layers['supplied']},{later}")
    reload_registry()
    assert gate.gate_host("openai") == "later.example"


def test_missing_gate_config_skips(layers, monkeypatch):
    monkeypatch.delenv("NEMO_OO_LLM_CONFIG")
    reload_registry()
    with pytest.raises(pytest.skip.Exception, match="NEMO_OO_LLM_CONFIG"):
        gate.gate_host("openai")


def test_missing_alias_skips(layers):
    with pytest.raises(pytest.skip.Exception, match="release-gate-kimi"):
        gate.gate_host("kimi")


@pytest.mark.parametrize("layer", ["user", "project"])
def test_alias_defined_only_in_another_layer_fails(layers, layer):
    """A gate alias the supplied file lacks must not come from a user/project file."""
    _write(
        layers[layer] / "llm_config.yaml",
        """
        models:
          release-gate-kimi:
            model_name: openai/some-other-route
            api_base: https://elsewhere.example/v1
        """,
    )
    reload_registry()
    with pytest.raises(pytest.fail.Exception, match="outside the NEMO_OO_LLM_CONFIG file"):
        gate.gate_host("kimi")
    with pytest.raises(pytest.fail.Exception, match="outside the NEMO_OO_LLM_CONFIG file"):
        gate.gate_client("kimi")


@pytest.mark.parametrize("layer", ["user", "project"])
def test_supplied_gate_config_wins_over_other_layers(layers, layer):
    """NEMO_OO_LLM_CONFIG loads last, so a user/project entry cannot change the route."""
    _write(
        layers[layer] / "llm_config.yaml",
        """
        models:
          release-gate-openai:
            model_name: openai/some-other-route
            api_base: https://elsewhere.example/v1
        """,
    )
    reload_registry()
    assert gate.gate_host("openai") == "gateway.example"


def test_alias_without_api_base_fails_clearly(layers):
    _write(
        layers["supplied"],
        """
        models:
          release-gate-openai:
            model_name: openai/route-from-gate-config
        """,
    )
    reload_registry()
    with pytest.raises(pytest.fail.Exception, match="no api_base"):
        gate.gate_host("openai")


def test_openai_cache_case_pins_the_responses_api(layers, monkeypatch):
    """The case renders Responses input, so the alias must not choose the API style."""
    from nooa.unifiedllm import ResponsesClient
    from tests.integration.test_cache_resume_live import _client

    monkeypatch.setenv("GATE_TEST_KEY", "unused")
    assert isinstance(_client("openai"), ResponsesClient)


def test_problems_report_missing_alias_and_credential(layers, monkeypatch):
    monkeypatch.delenv("GATE_TEST_KEY", raising=False)
    problems = gate.gate_problems(("openai", "kimi"))
    assert any("release-gate-openai" in p and "GATE_TEST_KEY" in p for p in problems)
    assert any("release-gate-kimi" in p and "not defined" in p for p in problems)
    monkeypatch.setenv("GATE_TEST_KEY", "set")
    assert gate.gate_problems(("openai",)) == []


def test_problems_report_shadowed_alias_and_missing_api_base(layers, monkeypatch):
    monkeypatch.setenv("GATE_TEST_KEY", "set")
    _write(
        layers["user"] / "llm_config.yaml",
        """
        models:
          release-gate-openai:
            model_name: openai/some-other-route
          release-gate-glm:
            model_name: openai/glm-from-user-file
            api_base: https://elsewhere.example/v1
        """,
    )
    _write(
        layers["supplied"],
        """
        models:
          release-gate-openai:
            model_name: openai/route-from-gate-config
          release-gate-kimi:
            model_name: openai/kimi
        """,
    )
    reload_registry()
    problems = gate.gate_problems(("openai", "kimi", "glm"))
    assert any(
        "release-gate-glm" in p and "outside the NEMO_OO_LLM_CONFIG file" in p for p in problems
    )
    assert not any("release-gate-openai" in p and "outside" in p for p in problems)
    assert any("release-gate-kimi" in p and "api_base" in p for p in problems)
