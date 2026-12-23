# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the typed file-config API under ``nooa.config``.

``resolved_config()`` / ``Secrets`` are the typed boundary over the layered
YAML files (the programmatic ``nooa config show``); model entries are split
into adapter, capabilities and the adapter's settings as written.
"""

from __future__ import annotations

import pytest
import yaml

from nooa.config import ModelEntry, ResolvedConfig, Secrets, resolved_config
from nooa.llm import Capabilities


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

    def test_models_are_typed_entries(self, _isolate):
        entry = {
            "adapter": "openai-chat",
            "model": "gpt-x",
            "api_key_env": "OPENAI_API_KEY",
            "reasoning_settings": {"off": {"extra_body": {"x": 1}}},
            "capabilities": {"tools": True, "reasoning_levels": ["off"]},
        }
        (_isolate / "model_config.yaml").write_text(yaml.safe_dump({"models": {"m1": entry}}))
        rc = resolved_config()
        assert rc.models == {
            "m1": ModelEntry(
                adapter="openai-chat",
                capabilities=Capabilities(tools=True, reasoning_levels=("off",)),
                settings={
                    "model": "gpt-x",
                    "api_key_env": "OPENAI_API_KEY",
                    "reasoning_settings": {"off": {"extra_body": {"x": 1}}},
                },
            )
        }
        assert rc.sources["model_config"] == [str((_isolate / "model_config.yaml").resolve())]

    def test_entry_without_capabilities_supports_nothing(self, _isolate):
        entry = {"adapter": "openai-chat", "model": "gpt-x"}
        (_isolate / "model_config.yaml").write_text(yaml.safe_dump({"models": {"m1": entry}}))
        rc = resolved_config()
        assert rc.models["m1"].capabilities == Capabilities()
        assert rc.models["m1"].settings == {"model": "gpt-x"}

    def test_unknown_adapter_settings_are_kept_not_validated(self, _isolate):
        entry = {"adapter": "no-such-adapter", "made_up": 1}
        (_isolate / "model_config.yaml").write_text(yaml.safe_dump({"models": {"m1": entry}}))
        assert resolved_config().models["m1"].settings == {"made_up": 1}

    @pytest.mark.parametrize(
        "entry",
        [{"model": "gpt-x"}, {"adapter": "openai-chat", "capabilities": {"context_window": 0}}],
    )
    def test_an_invalid_entry_is_left_out_with_a_warning(self, _isolate, entry, caplog):
        good = {"adapter": "openai-chat", "model": "gpt-x"}
        (_isolate / "model_config.yaml").write_text(
            yaml.safe_dump({"models": {"bad": entry, "good": good}})
        )
        with caplog.at_level("WARNING", logger="nooa.config.resolved"):
            rc = resolved_config()
        assert list(rc.models) == ["good"]
        assert "'bad'" in caplog.text

    def test_a_non_mapping_entry_is_left_out_with_a_warning(self, _isolate, caplog):
        good = {"adapter": "openai-chat", "model": "gpt-x"}
        (_isolate / "model_config.yaml").write_text(
            yaml.safe_dump({"models": {"bad": "gpt-x", "good": good}})
        )
        with caplog.at_level("WARNING", logger="nooa.config.resolved"):
            rc = resolved_config()
        assert list(rc.models) == ["good"]
        assert "'bad'" in caplog.text

    def test_from_entry_names_the_alias_of_a_bad_entry(self):
        with pytest.raises(ValueError, match="'bad'"):
            ModelEntry.from_entry("bad", {"model": "gpt-x"})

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
        # nothing of the lower entry stays
        assert resolved.models["shared"] == ModelEntry(
            adapter="openai-chat", settings={"model": "new"}
        )
