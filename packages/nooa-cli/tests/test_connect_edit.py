# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``nooa connect --edit-model``: start from a saved entry, check again, replace only it."""

import socket

import pytest
import yaml
from click.testing import CliRunner
from nooa_cli.commands.connect import command

from tests.llm.connect.chat_server import chat_endpoint

KEY = "sk-edit-secret-123456"
SAVED = """\
# my models
models:
  other:
    adapter: openai-chat
    model: other
    api_key_env: null
  local:  # the local server
    adapter: openai-chat
    model: qwen3
    base_url: https://vllm.example/v1
    api_key_env: SERVER_KEY
    temperature: 0.2
    capabilities:
      context_window: 32768
  legacy:
    model_name: openai/old
    api_base: https://old.example/v1
"""


@pytest.fixture
def registry(monkeypatch, tmp_path):
    monkeypatch.setenv("SERVER_KEY", KEY)
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path / "project"))
    monkeypatch.setattr(socket.socket, "connect", lambda *a, **k: pytest.fail("socket opened"))
    path = tmp_path / "project" / "model_config.yaml"
    path.parent.mkdir()
    path.write_text(SAVED)
    return path


def edit(args, answers):
    with chat_endpoint() as bodies:
        result = CliRunner().invoke(
            command,
            ["--no-metadata", *args],
            input="".join(answer + "\n" for answer in answers),
        )
    assert KEY not in result.output
    return result, bodies


@pytest.mark.parametrize("selector", [["--edit-model", "local"], ["--edit-model"]])
def test_edit_keeps_the_adapter_and_custom_settings_and_replaces_only_the_alias(registry, selector):
    answers = [] if selector[-1] == "local" else ["local"]
    # reply ceiling, write
    result, bodies = edit([*selector, "--probe", "none"], [*answers, "", ""])
    assert result.exit_code == 0, result.output
    assert "Editing: local" in result.output
    assert all(sent == [] for sent in bodies.values())  # the adapter is known: no find calls
    text = registry.read_text()
    assert text.startswith("# my models\n")
    data = yaml.safe_load(text)["models"]
    assert data["other"] == {"adapter": "openai-chat", "model": "other", "api_key_env": None}
    assert data["local"]["temperature"] == 0.2
    assert data["local"]["capabilities"] == {"context_window": 32768}
    assert data["legacy"]["model_name"] == "openai/old"


def test_edit_runs_the_checks_again(registry):
    # reply ceiling, budget, run checks, write
    result, bodies = edit(
        ["--edit-model", "local", "--levels", "low", "--test-media-inputs", "-"], ["", "", "", ""]
    )
    assert result.exit_code == 0, result.output
    assert bodies["openai-responses"] == [] and bodies["openai-chat"]
    local = yaml.safe_load(registry.read_text())["models"]["local"]
    assert local["capabilities"]["tools"] is True
    assert local["capabilities"]["reasoning_levels"] == ["low"]


def test_edit_cancel_preserves_the_file(registry):
    result, _ = edit(["--edit-model", "local", "--probe", "none"], ["", "n"])
    assert result.exit_code == 1
    assert registry.read_text() == SAVED


def test_an_entry_in_the_old_format_must_be_set_up_again(registry):
    result, _ = edit(["--edit-model", "legacy"], [])
    assert result.exit_code == 1
    assert "old format" in result.output
    assert registry.read_text() == SAVED


def test_an_explicit_endpoint_or_key_variable_overrides_the_saved_one(registry, monkeypatch):
    monkeypatch.setenv("OTHER_KEY", KEY)
    result, _ = edit(
        [
            "--edit-model",
            "local",
            "--probe",
            "none",
            "--api-key-env",
            "OTHER_KEY",
            "--endpoint",
            "https://vllm2.example/v1",
        ],
        ["", ""],
    )
    assert result.exit_code == 0, result.output
    local = yaml.safe_load(registry.read_text())["models"]["local"]
    assert local["api_key_env"] == "OTHER_KEY"
    assert local["base_url"] == "https://vllm2.example/v1"


def test_edit_keeps_a_hand_set_reply_limit_and_a_decision_timeout(registry):
    registry.write_text(
        SAVED
        + """\
  tuned:
    adapter: openai-chat
    model: qwen3
    base_url: https://vllm.example/v1
    api_key_env: SERVER_KEY
    capabilities:
      context_window: 32768
      max_output_tokens: 4096
  triage:
    adapter: systemone-decisions
    model: typesafe/jev-1.13
    endpoint: https://decide.example/v1/decisions
    api_key_env: SERVER_KEY
    timeout: 90.0
"""
    )
    # reply ceiling, write
    result, _ = edit(["--edit-model", "tuned", "--probe", "none"], ["", ""])
    assert result.exit_code == 0, result.output
    tuned = yaml.safe_load(registry.read_text())["models"]["tuned"]
    assert tuned["capabilities"] == {"context_window": 32768, "max_output_tokens": 4096}
    # image transport, image opt-in, write
    result, _ = edit(["--edit-model", "triage", "--probe", "none"], ["", "", ""])
    assert result.exit_code == 0, result.output
    triage = yaml.safe_load(registry.read_text())["models"]["triage"]
    assert triage["timeout"] == 90.0


def test_max_output_tokens_option_sets_the_reply_limit(registry):
    result, _ = edit(
        ["--edit-model", "local", "--probe", "none", "--max-output-tokens", "2048"], ["", ""]
    )
    assert result.exit_code == 0, result.output
    local = yaml.safe_load(registry.read_text())["models"]["local"]
    assert local["capabilities"]["max_output_tokens"] == 2048


def test_edit_keeps_the_media_output_connect_does_not_check(registry):
    registry.write_text(
        SAVED
        + """\
  speaker:
    adapter: openai-chat
    model: qwen3
    base_url: https://vllm.example/v1
    api_key_env: SERVER_KEY
    modalities: [text, audio]
    audio: {voice: alloy, format: wav}
    capabilities:
      context_window: 32768
      media_output: [audio/wav]
"""
    )
    result, _ = edit(["--edit-model", "speaker", "--probe", "none", "--yes"], [])
    assert result.exit_code == 0, result.output
    speaker = yaml.safe_load(registry.read_text())["models"]["speaker"]
    assert speaker["capabilities"]["media_output"] == ["audio/wav"]


EVIDENCE = """\
  thinker:
    adapter: openai-chat
    model: qwen3
    base_url: https://vllm.example/v1
    api_key_env: SERVER_KEY
    reasoning_settings:
      "on":
        extra_body: {chat_template_kwargs: {enable_thinking: true}}
      "off":
        extra_body: {chat_template_kwargs: {enable_thinking: false}}
    capabilities:
      context_window: 32768
      tools: true
      reasoning_levels: ["on", "off"]
      media_input:
        image/*: {}
"""


def test_an_edit_without_checks_keeps_the_saved_capabilities_and_levels(registry):
    registry.write_text(SAVED + EVIDENCE)
    result, bodies = edit(["--edit-model", "thinker", "--probe", "none", "--yes"], [])
    assert result.exit_code == 0, result.output
    assert all(sent == [] for sent in bodies.values())
    before = yaml.safe_load(EVIDENCE)["thinker"]
    after = yaml.safe_load(registry.read_text())["models"]["thinker"]
    assert after["capabilities"] == before["capabilities"]
    assert after["reasoning_settings"] == before["reasoning_settings"]


def test_a_check_that_runs_again_decides_its_value_and_leaves_the_rest():
    from types import SimpleNamespace

    from nooa_cli.commands import _connect_flow as flow

    from nooa.llm.capabilities import Capabilities

    saved = yaml.safe_load(EVIDENCE)["thinker"]
    plan = SimpleNamespace(
        checks=[
            SimpleNamespace(name="tools", trial=Capabilities(tools=True)),
            SimpleNamespace(name="reasoning:on", trial=Capabilities(reasoning_levels=("on",))),
            SimpleNamespace(
                name="media:image/png", trial=Capabilities(media_input={"image/png": {}})
            ),
        ]
    )
    results = [
        SimpleNamespace(name="tools", status="failed"),
        SimpleNamespace(name="reasoning:on", status="failed"),
        SimpleNamespace(name="media:image/png", status="skipped"),
    ]
    built = {"adapter": "openai-chat", "capabilities": {"context_window": 32768}}
    entry = flow.keep_saved(built, saved, plan, results)
    assert "tools" not in entry["capabilities"]  # checked again and failed: left out
    assert entry["capabilities"]["reasoning_levels"] == ["off"]
    assert entry["reasoning_settings"] == {"off": saved["reasoning_settings"]["off"]}
    assert entry["capabilities"]["media_input"] == {"image/*": {}}  # skipped: kept
    assert built == {"adapter": "openai-chat", "capabilities": {"context_window": 32768}}


def test_a_change_while_the_replace_question_is_open_is_a_conflict(registry, monkeypatch):
    import types

    from nooa_cli.commands import _connect_flow as flow
    from nooa_cli.commands import _connect_wizard as wizard

    from nooa.llm.connect import WriteError

    target = registry.parent / "other.yaml"
    target.write_text("models:\n  work:\n    adapter: openai-chat\n    model: first-seen\n")

    def confirm(text, default=False):
        if "Replace" in text:  # another writer replaces the alias meanwhile
            target.write_text("models:\n  work:\n    adapter: openai-chat\n    model: theirs\n")
        return True

    monkeypatch.setattr(wizard.prompts, "confirm", confirm)
    where = flow.endpoint("m1", base_url="https://vllm.example/v1", api_key_env=None)
    setup = wizard.Setup(
        opts=types.SimpleNamespace(output=target, output_given=True, working_dir=None, yes=False),
        plan=flow.make_plan("openai-chat", where, {}),
        alias="work",
        model="m1",
    )
    with pytest.raises(WriteError):
        wizard._save(setup)
    assert "model: theirs" in target.read_text()


def test_an_edit_is_not_saved_over_a_change_made_since_it_started(registry, monkeypatch):
    from nooa_cli.commands import _connect_wizard as wizard

    def checks(setup):  # another writer changes the alias while the checks run
        registry.write_text(registry.read_text().replace("model: qwen3", "model: theirs"))

    monkeypatch.setattr(wizard, "_checks", checks)
    result, _ = edit(["--edit-model", "local", "--yes"], [])
    assert result.exit_code != 0, result.output
    assert "changed during the edit" in result.output
    local = yaml.safe_load(registry.read_text())["models"]["local"]
    assert local["model"] == "theirs" and local["temperature"] == 0.2


def test_an_edit_starts_from_the_entry_it_compares_against(registry, monkeypatch):
    from nooa_cli.commands import _connect_registry as reg

    original = reg.entries

    def entries(extra_path=None):  # another writer changes the alias right after this read
        found = original(extra_path)
        registry.write_text(registry.read_text().replace("model: qwen3", "model: theirs"))
        return found

    monkeypatch.setattr(reg, "entries", entries)
    result, _ = edit(["--edit-model", "local", "--probe", "none", "--yes"], [])
    assert result.exit_code == 0, result.output
    local = yaml.safe_load(registry.read_text())["models"]["local"]
    # Built from the same read as the snapshot: their change is not silently undone.
    assert local["model"] == "theirs" and local["temperature"] == 0.2


def test_an_edit_saved_to_another_file_asks_before_replacing_an_alias_found_there(
    registry, monkeypatch
):
    from nooa_cli.commands import _connect_wizard as wizard

    other = registry.parent / "other.yaml"

    def checks(setup):  # the other file gains the alias after the edit started
        other.write_text("models:\n  local:\n    adapter: openai-chat\n    model: theirs\n")

    asked = []

    def confirm(text, default=False):
        asked.append(text)
        return "Replace" not in text  # refuse the replacement

    monkeypatch.setattr(wizard, "_checks", checks)
    monkeypatch.setattr(wizard.prompts, "confirm", confirm)
    # reply ceiling, then (after refusing to replace) another alias
    result, _ = edit(["--edit-model", "local", "--output", str(other)], ["", "local-2"])
    assert result.exit_code == 0, result.output
    assert any("local already exists" in text and "Replace" in text for text in asked)
    models = yaml.safe_load(other.read_text())["models"]
    assert models["local"]["model"] == "theirs"
    assert models["local-2"]["model"] == "qwen3"


def test_the_guided_check_record_does_not_replace_an_old_llm_config(registry):
    legacy = registry.parent / "llm_config.yaml"
    legacy.write_text("models:\n  work:\n    model_name: openai/old\n")
    result, _ = edit(["--edit-model", "local", "--yes", "--save-checks", str(legacy)], [])
    assert result.exit_code == 1, result.output
    assert "not a check record" in result.output
    assert legacy.read_text() == "models:\n  work:\n    model_name: openai/old\n"
    assert registry.read_text() == SAVED  # nothing saved either


def _key_setup():
    import types

    return types.SimpleNamespace(api_key="sk-new-key-123456", api_key_env="NEW_KEY")


def _secrets(registry):
    path = registry.parent.parent / "user" / "secrets.yaml"
    return (yaml.safe_load(path.read_text()) or {}).get("env") if path.exists() else None


def test_a_failed_save_takes_back_a_new_key_an_unchanged_entry_already_named(registry, monkeypatch):
    from nooa_cli.commands import _connect_flow as flow
    from nooa_cli.commands import _connect_wizard as wizard

    registry.write_text(registry.read_text().replace("SERVER_KEY", "NEW_KEY"))

    def failing_save(*args, **kwargs):
        raise OSError("disk full")  # before the entry was replaced

    monkeypatch.setattr(flow, "save", failing_save)
    with pytest.raises(wizard.Stop):
        wizard._save_with_key(_key_setup(), registry, "local", {}, [], None)
    assert "NEW_KEY" not in (_secrets(registry) or {})  # the old entry does not get the new key


def test_a_failed_save_keeps_a_new_key_another_entry_took_meanwhile(registry, monkeypatch):
    from nooa_cli.commands import _connect_flow as flow
    from nooa_cli.commands import _connect_wizard as wizard

    def failing_save(*args, **kwargs):  # another writer adds an entry reading the key
        registry.write_text(
            registry.read_text()
            + "  theirs:\n    adapter: openai-chat\n    model: m\n    api_key_env: NEW_KEY\n"
        )
        raise OSError("disk full")

    monkeypatch.setattr(flow, "save", failing_save)
    with pytest.raises(wizard.Stop):
        wizard._save_with_key(_key_setup(), registry, "fresh", {}, [], None)
    assert (_secrets(registry) or {}).get("NEW_KEY") == "sk-new-key-123456"
