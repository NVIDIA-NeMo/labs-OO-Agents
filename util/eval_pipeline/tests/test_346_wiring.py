# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for GitLab issue #346 (eval_pipeline unwired/mis-wired params).

Covers:
  * temperature/top_p from model config actually reach the LLM (#346-2)
  * model_factory loads aliases of the nooa model config first (#346-3)
"""

import pytest

from eval_pipeline.config import evaluator_from_config, load_config
from eval_pipeline.eval_types import ModelSpec


class TestSamplingParamsWired:
    """temperature/top_p must survive parsing and reach the client config."""

    def test_modelspec_has_sampling_fields(self):
        spec = ModelSpec(id="m", model_name="openai/gpt-4", temperature=0.3, top_p=0.8)
        assert spec.temperature == 0.3
        assert spec.top_p == 0.8

    def test_full_spec_parses_sampling_params(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            """
name: test_eval
models:
  m:
    model_name: openai/gpt-4
    endpoint: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
    temperature: 0.7
    top_p: 0.9

test_suite: []
"""
        )
        cfg = load_config(config_file)
        assert cfg.models["m"].temperature == 0.7
        assert cfg.models["m"].top_p == 0.9

    def test_sampling_params_reach_client_config(self, tmp_path):
        """The client factory must forward temperature/top_p into the client."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            """
name: test_eval
models:
  m:
    model_name: openai/gpt-4
    endpoint: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
    max_tokens: 4096
    temperature: 0.42
    top_p: 0.88

agent_models:
  - m

test_suite: []
"""
        )
        evaluator = evaluator_from_config(config_file)
        llm = evaluator._model_factories["m"]()
        assert llm._adapter.settings.temperature == 0.42
        assert llm._adapter.settings.top_p == 0.88
        assert llm.max_output_tokens == 4096

    def test_sampling_params_absent_when_unset(self, tmp_path):
        """No temperature/top_p configured => they are not forced into the client."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            """
name: test_eval
models:
  m:
    model_name: openai/gpt-4
    endpoint: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
    max_tokens: 4096

agent_models:
  - m

test_suite: []
"""
        )
        evaluator = evaluator_from_config(config_file)
        llm = evaluator._model_factories["m"]()
        assert llm._adapter.settings.temperature is None
        assert llm._adapter.settings.top_p is None


class TestModelConfigAliases:
    """Model references resolve to aliases of the nooa model config (#346-3)."""

    @pytest.fixture
    def model_config(self, tmp_path, monkeypatch):
        path = tmp_path / "model_config.yaml"
        path.write_text(
            """
models:
  judge:
    adapter: openai-chat
    model: judge-model
    base_url: https://judge.example.com/v1
    api_key_env: JUDGE_API_KEY
    capabilities:
      tools: true
      reasoning_levels: [low, high]
"""
        )
        monkeypatch.setenv("NOOA_MODEL_CONFIG", str(path))
        monkeypatch.setenv("JUDGE_API_KEY", "test-key")
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        return path

    def test_model_factory_loads_a_configured_alias(self, model_config):
        from eval_pipeline import model_factory

        llm = model_factory.client("judge", max_tokens=123)
        assert llm.model == "judge-model"
        assert llm.max_output_tokens == 123

    def test_registry_reference_keeps_the_alias_and_overrides(self, model_config, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            """
name: test_eval
models:
  j:
    registry: judge
    max_tokens: 2048
    reasoning_effort: high
agent_models: [j]
test_suite: []
"""
        )
        cfg = load_config(config_file)
        spec = cfg.models["j"]
        assert spec.config_alias == "judge"
        assert spec.model_name == "judge-model"
        assert spec.endpoint == "https://judge.example.com/v1"

        llm = evaluator_from_config(config_file)._model_factories["j"]()
        assert llm.model == "judge-model"
        assert llm.max_output_tokens == 2048
        assert llm.reasoning_level == "high"

    def test_unknown_alias_is_a_value_error(self, model_config, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text("name: t\nmodels:\n  x: nowhere\ntest_suite: []\n")
        with pytest.raises(ValueError, match="not found in the nooa model config"):
            load_config(config_file)

    def test_subprocess_agent_reloads_the_spec(self, model_config):
        from eval_pipeline.agents import agent_from_spec
        from eval_pipeline.eval_types import AgentSpec

        spec = ModelSpec(id="j", model_name="judge-model", config_alias="judge", max_tokens=99)

        class _Agent:
            def __init__(self, llm):
                self.llm = llm

            async def run(self):
                return None

        import sys
        import types

        module = types.ModuleType("_test_346_agent_module")
        module.A = _Agent
        sys.modules[module.__name__] = module
        try:
            wrapper = agent_from_spec(
                AgentSpec(
                    agent_module=module.__name__,
                    agent_class="A",
                    method="run",
                    client_config=spec.model_dump(exclude_none=True),
                )
            )
        finally:
            del sys.modules[module.__name__]
        assert wrapper.agent.llm.model == "judge-model"
        assert wrapper.agent.llm.max_output_tokens == 99


class _Marker:
    """Stand-in exporter that records its kind and allows attribute assignment."""

    def __init__(self, kind):
        self.kind = kind


class TestTraceFilesGating:
    """--trace-files / --no-files must actually control jsonl file exporters (#346-1)."""

    def _run_start_tracing(self, monkeypatch, tmp_path, *, use_viewer, no_files, trace_files):
        import nooa.tracing as tracing_mod
        from eval_pipeline import evaluator as evaluator_mod
        from eval_pipeline.evaluator import Evaluator

        # Fake headless backend so nothing real is started.
        class _FakeBackend:
            def start(self):
                return "http://localhost:0"

            def stop(self):
                pass

        monkeypatch.setattr(evaluator_mod, "_probe_otlp", lambda *a, **k: use_viewer)
        import eval_pipeline.headless_backend as hb

        monkeypatch.setattr(hb, "HeadlessOtlpBackend", _FakeBackend)
        monkeypatch.setattr(tracing_mod.exporters, "journal", lambda **k: _Marker("journal"))
        monkeypatch.setattr(tracing_mod.exporters, "jsonl", lambda *a, **k: _Marker("jsonl"))

        captured = {}

        def _fake_enable(exporters, experiment=None, **k):
            captured["exporters"] = exporters

        monkeypatch.setattr(tracing_mod, "enable_tracing", _fake_enable)

        ev = Evaluator()
        ev._langfuse_host = None
        ev._start_tracing(
            tmp_path,
            no_files,
            "exp",
            trace_files=trace_files,
        )
        return [m.kind for m in captured["exporters"]]

    def test_files_written_when_no_viewer(self, monkeypatch, tmp_path):
        kinds = self._run_start_tracing(
            monkeypatch, tmp_path, use_viewer=False, no_files=False, trace_files=False
        )
        assert "jsonl" in kinds

    def test_files_skipped_when_viewer_active(self, monkeypatch, tmp_path):
        kinds = self._run_start_tracing(
            monkeypatch, tmp_path, use_viewer=True, no_files=False, trace_files=False
        )
        assert "jsonl" not in kinds

    def test_trace_files_forces_files_with_viewer(self, monkeypatch, tmp_path):
        kinds = self._run_start_tracing(
            monkeypatch, tmp_path, use_viewer=True, no_files=False, trace_files=True
        )
        assert "jsonl" in kinds

    def test_no_files_overrides_trace_files(self, monkeypatch, tmp_path):
        kinds = self._run_start_tracing(
            monkeypatch, tmp_path, use_viewer=False, no_files=True, trace_files=True
        )
        assert "jsonl" not in kinds


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
