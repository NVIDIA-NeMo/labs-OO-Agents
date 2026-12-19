# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the typed file-config API under ``nooa.config``.

``resolved_config()`` / ``Secrets`` are the typed boundary over the layered
YAML files (the programmatic ``nooa config show``); model entries are kept as
written in ``model_config.yaml``.
"""

from __future__ import annotations

import pytest
import yaml

from nooa.config import ResolvedConfig, Secrets, resolved_config


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    user = tmp_path / "user"
    user.mkdir()
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(user))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(proj))
    for v in ("NEMO_OO_SETTINGS", "NEMO_OO_SECRETS", "NOOA_MODEL_CONFIG"):
        monkeypatch.delenv(v, raising=False)
    return user


class TestResolvedConfig:
    def test_returns_typed_object(self, _isolate):
        rc = resolved_config()
        assert isinstance(rc, ResolvedConfig)
        assert isinstance(rc.secrets, Secrets)

    def test_secret_values_masked_on_print_and_dump(self, _isolate):
        (_isolate / "secrets.yaml").write_text("env:\n  NVIDIA_INTERNAL_API_KEY: sk-supersecret\n")
        rc = resolved_config()
        # SecretStr masks on str/repr/model_dump(_json) — no plaintext leak.
        assert "sk-supersecret" not in str(rc)
        assert "sk-supersecret" not in str(rc.model_dump())
        assert "sk-supersecret" not in rc.model_dump_json()

    def test_plaintext_via_get_secret_value(self, _isolate):
        (_isolate / "secrets.yaml").write_text("env:\n  K: realvalue\n")
        rc = resolved_config()
        assert rc.secrets.env["K"].get_secret_value() == "realvalue"

    def test_settings_carried_as_dict(self, _isolate):
        (_isolate / "settings.yaml").write_text("atom:\n  default_model: foo\n")
        rc = resolved_config()
        assert rc.settings == {"atom": {"default_model": "foo"}}

    def test_models_are_the_entries_as_written(self, _isolate):
        entry = {
            "adapter": "openai-chat",
            "model": "gpt-x",
            "api_key_env": "OPENAI_API_KEY",
            "capabilities": {"tools": True},
        }
        (_isolate / "model_config.yaml").write_text(yaml.safe_dump({"models": {"m1": entry}}))
        rc = resolved_config()
        assert rc.models == {"m1": entry}
        assert rc.sources["model_config"] == [str((_isolate / "model_config.yaml").resolve())]

    def test_an_old_llm_config_file_is_not_read(self, _isolate):
        (_isolate / "llm_config.yaml").write_text("models:\n  old:\n    model_name: openai/x\n")
        rc = resolved_config()
        assert rc.models == {}
        assert "llm_config" not in rc.sources

    def test_sources_lists_winning_files(self, _isolate, monkeypatch):
        s = _isolate / "settings.yaml"
        s.write_text("atom: {}\n")
        rc = resolved_config()
        assert str(s.resolve()) in rc.sources["settings"]


@pytest.mark.parametrize("upper", [{"adapter": "openai-chat", "model": "new"}, None])
def test_model_layers_replace_whole_alias(_isolate, tmp_path, monkeypatch, upper):
    old = {
        "adapter": "openai-chat",
        "model": "old",
        "capabilities": {"media_input": {"image/*": {}}},
    }
    (_isolate / "model_config.yaml").write_text(yaml.safe_dump({"models": {"shared": old}}))
    override = tmp_path / "override.yaml"
    override.write_text(yaml.safe_dump({"models": {"shared": upper}}))
    monkeypatch.setenv("NOOA_MODEL_CONFIG", str(override))
    resolved = resolved_config()
    if upper is None:
        assert "shared" not in resolved.models
    else:
        assert resolved.models["shared"] == upper  # nothing of the lower entry stays
