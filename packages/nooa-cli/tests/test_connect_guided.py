# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The guided ``nooa connect``: screens in order, consent before calls, offline servers."""

import socket

import pytest
import yaml
from click.testing import CliRunner
from nooa_cli.commands import _connect_flow as flow
from nooa_cli.commands.connect import command

from nooa.llm import load_llm
from nooa.llm.connect import Discovery, ModelFacts
from tests.llm.connect.chat_server import chat_endpoint, chat_handler

KEY = "sk-guided-secret-123456"
BASE = [
    "qwen3",
    "--endpoint",
    "https://vllm.example/v1",
    "--api-key-env",
    "SERVER_KEY",
    "--no-metadata",
    "--context-window",
    "32768",
]
VLLM = [*BASE, "--levels", "low", "--test-media-inputs", "-"]


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("SERVER_KEY", KEY)
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path / "project"))

    def blocked(*args, **kwargs):
        raise AssertionError("the guided setup opened a socket")

    monkeypatch.setattr(socket.socket, "connect", blocked)


def guided(args, answers, *, handler=None):
    """Run the guided setup on the offline Chat server, answering each prompt in turn."""
    with chat_endpoint(handler) as bodies:
        result = CliRunner().invoke(command, args, input="".join(a + "\n" for a in answers))
    assert KEY not in result.output
    return result, bodies


def test_screens_in_order_then_the_entry_is_saved(tmp_path):
    target = tmp_path / "model_config.yaml"
    # find calls, reply ceiling, budget, run checks, alias, write
    result, bodies = guided([*VLLM, "--output", str(target)], ["", "", "", "", "", ""])
    assert result.exit_code == 0, result.output
    out = result.output
    order = [
        "1 / 5  ·  Connection",
        "2 / 5  ·  Model",
        "3 / 5  ·  Adapter",
        "Send these calls?",
        "4 / 5  ·  Settings and checks",
        "Run ",
        "5 / 5  ·  Save",
        "Preview",
        "# Optional preferences (defaults shown):",
        "Write model entry to",
        "Saved",
    ]
    positions = [out.index(text) for text in order]
    assert positions == sorted(positions), out
    flat = " ".join(out.split())
    assert "The fallback adapters (litellm-chat, litellm-responses) are tried only if" in flat
    assert 'load_llm("qwen3")' in out
    entry = yaml.safe_load(target.read_text())["models"]["qwen3"]
    assert entry["adapter"] == "openai-chat"
    assert entry["api_key_env"] == "SERVER_KEY"
    assert entry["capabilities"]["reasoning_levels"] == ["low"]
    assert load_llm("qwen3", config=[target]).capabilities.tools is True
    assert len(bodies["openai-responses"]) == 1 and len(bodies["anthropic-messages"]) == 1


def test_no_model_call_before_consent_and_declining_saves_nothing(tmp_path):
    target = tmp_path / "model_config.yaml"
    # decline the find calls, pick openai-chat by hand, reply ceiling, budget, decline checks
    result, bodies = guided([*VLLM, "--output", str(target)], ["n", "openai-chat", "", "", "n"])
    assert result.exit_code == 1, result.output
    assert "No checks were run." in result.output and "Nothing was saved." in result.output
    assert all(sent == [] for sent in bodies.values())
    assert not target.exists()


def test_probe_none_asks_for_the_adapter_and_saves_an_untested_entry(tmp_path):
    target = tmp_path / "model_config.yaml"
    result, bodies = guided(
        [*BASE, "--probe", "none", "--as", "q", "--output", str(target)],
        ["openai-chat", "", ""],
    )
    assert result.exit_code == 0, result.output
    assert "Checks are off" in result.output
    assert all(sent == [] for sent in bodies.values())
    assert yaml.safe_load(target.read_text())["models"]["q"]["capabilities"] == {
        "context_window": 32768
    }


def test_yes_runs_without_prompts_and_needs_the_connection_options(tmp_path):
    target = tmp_path / "model_config.yaml"
    result, _ = guided([*VLLM, "--as", "q", "--output", str(target), "--yes"], [])
    assert result.exit_code == 0, result.output
    assert "q" in yaml.safe_load(target.read_text())["models"]
    result = CliRunner().invoke(command, ["--yes", "--as", "q"])
    assert result.exit_code == 2
    assert "--yes needs MODEL, --provider or --endpoint" in result.output


def test_yes_with_a_remote_http_endpoint_stops_with_the_reason(tmp_path):
    target = tmp_path / "model_config.yaml"
    args = ["qwen3", "--endpoint", "http://vllm.example/v1", "--api-key-env", "SERVER_KEY"]
    result = CliRunner().invoke(command, [*args, "--as", "q", "--output", str(target), "--yes"])
    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    out = " ".join(result.output.split())
    assert "Use HTTPS for a remote endpoint: http://vllm.example/v1" in out
    assert "Nothing was saved." in out and "Traceback" not in out
    assert not target.exists()


def test_a_refused_key_stops_before_saving(tmp_path):
    target = tmp_path / "model_config.yaml"
    result, _ = guided(
        [*VLLM, "--adapter", "openai-chat", "--as", "q", "--output", str(target)],
        ["", "", ""],
        handler=chat_handler(auth=False),
    )
    assert result.exit_code == 1, result.output
    assert "refused the key" in result.output
    assert not target.exists()


def test_a_failed_basic_check_is_saved_only_when_the_user_insists(tmp_path):
    def broken(body):
        from tests.llm.connect.chat_server import refuse

        return refuse(400, "model not served")

    target = tmp_path / "model_config.yaml"
    args = [*VLLM, "--adapter", "openai-chat", "--as", "q", "--output", str(target)]
    result, _ = guided(args, ["", "", "", ""], handler=broken)
    assert result.exit_code == 1 and not target.exists()
    assert "The basic check did not pass" in result.output
    result, _ = guided(args, ["", "", "", "y", ""], handler=broken)
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(target.read_text())["models"]["q"]["capabilities"] == {
        "context_window": 32768
    }


def test_the_target_is_the_project_file_or_the_user_file(tmp_path):
    result, _ = guided(
        [*BASE, "--adapter", "openai-chat", "--as", "q", "--probe", "none"], ["", "2", ""]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "user" / "model_config.yaml").exists()
    assert not (tmp_path / "project" / "model_config.yaml").exists()
    result, _ = guided(
        [*BASE, "--adapter", "openai-chat", "--as", "q", "--probe", "none"], ["", "", ""]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "project" / "model_config.yaml").exists()


def test_working_dir_saves_under_its_nooa_directory(tmp_path):
    project = tmp_path / "work"
    project.mkdir()
    result, _ = guided(
        [*BASE, "--adapter", "openai-chat", "--as", "q", "--probe", "none", "-w", str(project)],
        ["", ""],
    )
    assert result.exit_code == 0, result.output
    assert "q" in yaml.safe_load((project / ".nooa" / "model_config.yaml").read_text())["models"]


def test_provider_menu_fills_the_address_and_key_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", KEY)
    target = tmp_path / "model_config.yaml"
    # provider menu: nvidia (1), its address, its key variable, no context window,
    # reply ceiling, write
    result, _ = guided(
        [
            "meta/llama",
            "--no-metadata",
            "--adapter",
            "openai-chat",
            "--probe",
            "none",
            "--as",
            "l",
            "--output",
            str(target),
        ],
        ["1", "", "", "-", "", ""],
    )
    assert result.exit_code == 0, result.output
    entry = yaml.safe_load(target.read_text())["models"]["l"]
    assert entry["base_url"] == "https://integrate.api.nvidia.com/v1"
    assert entry["api_key_env"] == "NVIDIA_API_KEY"


def test_the_model_is_picked_from_the_listing_and_its_facts_shown(tmp_path, monkeypatch):
    listing = Discovery("https://vllm.example/v1", ({"id": "a"}, {"id": "qwen3"}), None, 1)
    monkeypatch.setattr(flow, "discover", lambda *a, **k: listing)
    facts = ModelFacts(
        context_window=131072,
        reasoning_levels=("low",),
        media=(),
        sources={"context_window": "endpoint"},
    )
    monkeypatch.setattr(flow, "fetch_facts", lambda *a, **k: flow.Facts(facts))
    target = tmp_path / "model_config.yaml"
    result, _ = guided(
        [
            "--endpoint",
            "https://vllm.example/v1",
            "--api-key-env",
            "SERVER_KEY",
            "--adapter",
            "openai-chat",
            "--probe",
            "none",
            "--as",
            "q",
            "--output",
            str(target),
        ],
        ["qwen3", "", ""],
    )
    assert result.exit_code == 0, result.output
    assert "Listing: 2 models" in result.output
    assert "131,072 tokens · your server" in result.output
    assert yaml.safe_load(target.read_text())["models"]["q"]["capabilities"] == {
        "context_window": 131072
    }


def test_cancel_saves_nothing(tmp_path):
    target = tmp_path / "model_config.yaml"
    result, _ = guided([*VLLM, "--output", str(target)], [])
    assert result.exit_code == 1
    assert "Cancelled. Nothing was saved." in result.output
    assert not target.exists()


def test_litellm_is_tried_only_as_a_fallback_and_the_screen_says_so(tmp_path, monkeypatch):
    from nooa.llm.connect import AdapterSearch, CheckResult, Detection, Finding

    def refused(name):
        return Detection(
            name, CheckResult("text", "failed", detail="HTTP 404", error="ConfigError")
        )

    search = AdapterSearch(
        (
            refused("openai-responses"),
            refused("openai-chat"),
            refused("anthropic-messages"),
            Detection(
                "litellm-chat", CheckResult("text", "passed", detail="replied: OK"), fallback=True
            ),
        ),
        fallback=True,
    )
    monkeypatch.setattr(flow, "find", lambda *a, **k: search)
    passed = CheckResult("text", "passed", finding=Finding("passed", capabilities={"tools": True}))
    monkeypatch.setattr(flow, "run", lambda *a, **k: [passed])
    target = tmp_path / "model_config.yaml"
    # find calls, LiteLLM model string, reply ceiling, litellm_params, budget, run, write
    result = CliRunner().invoke(
        command,
        [*VLLM, "--as", "g", "--output", str(target)],
        input="\n" + "gemini/gemini-2.5-pro\n" + "\n" * 6,
    )
    assert result.exit_code == 0, result.output
    out = " ".join(result.output.split())
    assert "None of the native adapters worked; trying the fallback adapters." in out
    assert "Only a fallback adapter worked: the entry uses it." in out
    entry = yaml.safe_load(target.read_text())["models"]["g"]
    assert entry["adapter"] == "litellm-chat"
    assert entry["model"] == "gemini/gemini-2.5-pro"


def test_a_decision_model_is_set_up_with_its_own_adapter(tmp_path):
    from nooa.llm import load_decision_model

    target = tmp_path / "model_config.yaml"
    result, _ = guided(
        [
            "triage",
            "--endpoint",
            "https://decide.example/v1/decisions",
            "--api-key-env",
            "SERVER_KEY",
            "--adapter",
            "systemone-decisions",
            "--probe",
            "none",
            "--as",
            "triage",
            "--output",
            str(target),
        ],
        ["", "", ""],  # image transport, image opt-in, write
    )
    assert result.exit_code == 0, result.output
    assert 'load_decision_model("triage")' in result.output
    entry = yaml.safe_load(target.read_text())["models"]["triage"]
    assert entry["adapter"] == "systemone-decisions"
    assert entry["endpoint"] == "https://decide.example/v1/decisions"
    assert load_decision_model("triage", config=[target]) is not None


def test_a_key_the_endpoint_echoes_is_never_shown_or_kept(tmp_path):
    from tests.llm.connect.chat_server import refuse

    record = tmp_path / "checks.json"
    result, _ = guided(
        [*VLLM, "--adapter", "openai-chat", "--as", "q", "--save-checks", str(record)],
        ["", "", ""],
        handler=lambda body: refuse(401, f"invalid api key {KEY}"),
    )
    assert result.exit_code == 1, result.output
    assert "invalid api key ***" in result.output
    assert KEY not in record.read_text()


def test_prompt_key_with_yes_needs_the_variable_the_entry_reads(tmp_path):
    target = tmp_path / "model_config.yaml"
    result = CliRunner().invoke(
        command,
        [
            "qwen3",
            "--endpoint",
            "https://vllm.example/v1",
            "--no-metadata",
            "--as",
            "q",
            "--prompt-key",
            "--yes",
            "--output",
            str(target),
        ],
        input=KEY + "\n",
    )
    assert result.exit_code == 2
    assert "--prompt-key with --yes needs --api-key-env NAME" in result.output
    assert "Set None" not in result.output and not target.exists()


def test_a_typed_key_with_yes_names_the_variable_to_set(tmp_path, monkeypatch):
    monkeypatch.delenv("SERVER_KEY")
    target = tmp_path / "model_config.yaml"
    result, _ = guided(
        [
            *VLLM,
            "--adapter",
            "openai-chat",
            "--as",
            "q",
            "--prompt-key",
            "--yes",
            "--output",
            str(target),
        ],
        [KEY],
    )
    assert result.exit_code == 0, result.output
    assert "Set SERVER_KEY before using this alias." in " ".join(result.output.split())
    assert "Set None" not in result.output
