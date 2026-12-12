# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``nooa connect --stage``: one step per run, JSON on stdout, no prompts, offline here."""

import json
import socket

import pytest
import yaml
from click.testing import CliRunner
from nooa_cli.commands.connect import command

from nooa.llm import load_llm
from tests.llm.connect.chat_server import chat_endpoint, chat_handler

KEY = "sk-stage-secret-123456"
VLLM = ["qwen3", "--endpoint", "https://vllm.example/v1", "--api-key-env", "SERVER_KEY"]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """A server key in the environment, and no socket may be opened."""
    monkeypatch.setenv("SERVER_KEY", KEY)

    def blocked(*args, **kwargs):
        raise AssertionError("a stage opened a socket")

    monkeypatch.setattr(socket.socket, "connect", blocked)


def stage(*args, input=None):
    result = CliRunner().invoke(command, list(args), input=input)
    report = json.loads(result.stdout)
    assert KEY not in result.output
    return result, report


def test_find_lists_the_adapters_the_endpoint_speaks():
    with chat_endpoint() as bodies:
        result, report = stage(*VLLM, "--no-metadata", "--stage", "find")
    assert result.exit_code == 0, result.output
    assert report["version"] == 2 and report["ok"] is True
    data = report["data"]
    assert data["adapters"] == ["openai-chat"]
    assert data["fallback"] is False
    assert [d["adapter"] for d in data["detections"]] == [
        "openai-chat",
        "openai-responses",
        "anthropic-messages",
    ]
    assert [len(b) for b in bodies.values()] == [1, 1, 1]


def test_find_with_nothing_working_is_not_ok_and_a_refused_key_fails_that_adapter():
    with chat_endpoint(chat_handler(auth=False)):
        result, report = stage(
            *VLLM, "--no-metadata", "--stage", "find", "--adapter", "openai-chat"
        )
    assert result.exit_code == 1
    data = report["data"]
    assert data["adapters"] == []
    # the other APIs answered 404, so the search went on; no LiteLLM fallback after a refused key
    assert data["stopped"] == "" and data["fallback"] is False
    assert [d["error"] for d in data["detections"]][0] == "AuthError"


def test_plan_sends_nothing_and_lists_questions_and_checks():
    result, report = stage(
        *VLLM,
        "--no-metadata",
        "--stage",
        "plan",
        "--adapter",
        "openai-chat",
        "--set",
        "max_completion_tokens=4096",
        "--levels",
        "low,high",
        "--test-media-inputs",
        "-",
    )
    assert result.exit_code == 0, result.output
    data = report["data"]
    assert data["settings"] == {
        "model": "qwen3",
        "base_url": "https://vllm.example/v1",
        "api_key_env": "SERVER_KEY",
        "max_completion_tokens": 4096,
    }
    names = [check["name"] for check in data["checks"]]
    assert names[0] == "text"
    assert "reasoning:low" in names and "reasoning:medium" not in names
    assert not any(name.startswith("media:") for name in names)
    assert data["questions"][0]["key"] == "max_completion_tokens"
    assert data["token_estimate"] == sum(c["token_estimate"] for c in data["checks"])


def test_plan_takes_the_presets_adapter_but_a_custom_server_needs_one():
    _, report = stage("m", "--provider", "anthropic", "--no-metadata", "--stage", "plan")
    assert report["data"]["adapter"] == "anthropic-messages"
    assert report["data"]["settings"]["base_url"] == "https://api.anthropic.com"
    result, report = stage(*VLLM, "--no-metadata", "--stage", "plan")
    assert result.exit_code == 1
    assert "--adapter" in report["error"]["message"]


def test_decision_adapters_plan_like_any_other():
    _, report = stage(
        "triage",
        "--endpoint",
        "https://decide.example/v1/decisions",
        "--api-key-env",
        "SERVER_KEY",
        "--adapter",
        "systemone-decisions",
        "--stage",
        "plan",
    )
    data = report["data"]
    assert data["adapter"] == "systemone-decisions"
    assert data["settings"]["endpoint"] == "https://decide.example/v1/decisions"
    assert data["checks"][0]["name"] == "decision:yes_no"


def test_check_finds_the_adapter_runs_its_checks_and_keeps_the_record(tmp_path):
    record = tmp_path / "checks.json"
    with chat_endpoint():
        result, report = stage(
            *VLLM,
            "--no-metadata",
            "--context-window",
            "32768",
            "--levels",
            "low,high",
            "--test-media-inputs",
            "-",
            "--as",
            "qwen",
            "--stage",
            "check",
            "--save-checks",
            str(record),
        )
    assert result.exit_code == 0, result.output
    data = report["data"]
    assert data["find"]["adapters"] == ["openai-chat"]
    entry = data["entry"]
    assert entry["adapter"] == "openai-chat"
    assert entry["capabilities"] == {
        "context_window": 32768,
        "tools": True,
        "reasoning_levels": ["low", "high"],
    }
    assert entry["response_format"] == "json_schema"
    assert "# Optional preferences (defaults shown):" in data["yaml"]
    assert {p["key"] for p in data["preferences"]} >= {"temperature", "max_completion_tokens"}
    saved = json.loads(record.read_text())
    assert [check["name"] for check in saved["checks"]] == [r["name"] for r in data["results"]]
    assert KEY not in record.read_text()


def test_probe_minimal_sends_only_the_basic_check_and_none_sends_nothing():
    with chat_endpoint() as bodies:
        _, report = stage(
            *VLLM,
            "--no-metadata",
            "--adapter",
            "openai-chat",
            "--stage",
            "check",
            "--probe",
            "minimal",
        )
    assert [r["name"] for r in report["data"]["results"]] == ["text"]
    assert len(bodies["openai-chat"]) == 1
    _, report = stage(
        *VLLM, "--no-metadata", "--adapter", "openai-chat", "--stage", "check", "--probe", "none"
    )
    assert report["ok"] is True and report["data"]["results"] == []
    assert report["data"]["entry"]["capabilities"] == {}


def test_a_budget_skips_the_checks_beyond_it():
    with chat_endpoint():
        _, report = stage(
            *VLLM,
            "--no-metadata",
            "--adapter",
            "openai-chat",
            "--stage",
            "check",
            "--budget-tokens",
            "900",
        )
    statuses = [r["status"] for r in report["data"]["results"]]
    assert statuses[0] == "passed" and statuses[-1] == "skipped"
    assert "token budget" in report["data"]["results"][-1]["detail"]


def test_check_then_save_writes_an_entry_that_loads(tmp_path):
    report_file = tmp_path / "check.json"
    target = tmp_path / "model_config.yaml"
    with chat_endpoint():
        result = CliRunner().invoke(
            command,
            [
                *VLLM,
                "--no-metadata",
                "--adapter",
                "openai-chat",
                "--as",
                "qwen",
                "--stage",
                "check",
            ],
        )
    report_file.write_text(result.stdout)
    result, report = stage("--stage", "save", "--input", str(report_file), "--output", str(target))
    assert result.exit_code == 0, result.output
    assert report["data"] == {
        "alias": "qwen",
        "path": str(target),
        "adapter": "openai-chat",
        "replaced": False,
        "untested": False,
    }
    text = target.read_text()
    assert "# Optional preferences (defaults shown):" in text
    assert yaml.safe_load(text)["models"]["qwen"]["capabilities"]["tools"] is True
    assert load_llm("qwen", config=[target]).model == "qwen3"


def test_save_replaces_an_existing_alias_only_with_yes(tmp_path):
    plan_file = tmp_path / "plan.json"
    target = tmp_path / "model_config.yaml"
    target.write_text("models:\n  qwen:\n    adapter: openai-chat\n    model: old\n")
    result = CliRunner().invoke(
        command,
        [*VLLM, "--no-metadata", "--adapter", "openai-chat", "--as", "qwen", "--stage", "plan"],
    )
    plan_file.write_text(result.stdout)
    result, report = stage("--stage", "save", "--input", str(plan_file), "--output", str(target))
    assert result.exit_code == 1
    assert "--yes" in report["error"]["message"]
    assert "model: old" in target.read_text()
    result, report = stage(
        "--stage", "save", "--input", str(plan_file), "--output", str(target), "--yes"
    )
    assert result.exit_code == 0, result.output
    assert report["data"]["replaced"] is True and report["data"]["untested"] is True
    assert yaml.safe_load(target.read_text())["models"]["qwen"]["model"] == "qwen3"


def test_save_with_working_dir_writes_the_project_file(tmp_path):
    plan_file = tmp_path / "plan.json"
    result = CliRunner().invoke(
        command,
        [*VLLM, "--no-metadata", "--adapter", "openai-chat", "--as", "q", "--stage", "plan"],
    )
    plan_file.write_text(result.stdout)
    result, report = stage("--stage", "save", "--input", str(plan_file), "-w", str(tmp_path))
    assert result.exit_code == 0, result.output
    assert report["data"]["path"] == str(tmp_path / ".nooa" / "model_config.yaml")


def test_save_refuses_an_entry_the_loader_refuses(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps({"data": {"alias": "x", "entry": {"adapter": "openai-chat", "nope": 1}}})
    )
    result, report = stage(
        "--stage", "save", "--input", str(bad), "--output", str(tmp_path / "m.yaml")
    )
    assert result.exit_code == 1
    assert report["error"]["type"] == "ConfigError"
    assert not (tmp_path / "m.yaml").exists()


def test_prompted_key_is_used_but_never_printed(monkeypatch):
    monkeypatch.delenv("SERVER_KEY")
    with chat_endpoint() as bodies:
        result, report = stage(
            *VLLM,
            "--no-metadata",
            "--adapter",
            "openai-chat",
            "--stage",
            "check",
            "--probe",
            "minimal",
            "--prompt-key",
            input=KEY + "\n",
        )
    assert report["ok"] is True, result.output
    assert report["data"]["entry"]["api_key_env"] == "SERVER_KEY"
    assert len(bodies["openai-chat"]) == 1


def test_an_unset_key_variable_is_an_error_before_any_call(monkeypatch):
    monkeypatch.delenv("SERVER_KEY")
    with chat_endpoint() as bodies:
        result, report = stage(
            *VLLM, "--no-metadata", "--adapter", "openai-chat", "--stage", "check"
        )
    assert result.exit_code == 1
    assert "SERVER_KEY is not set" in report["error"]["message"]
    assert bodies["openai-chat"] == []


def test_model_info_reports_the_listing_facts(monkeypatch):
    from nooa_cli.commands import _connect_flow as flow

    from nooa.llm.connect import ModelFacts

    def facts(*args, **kwargs):
        return flow.Facts(ModelFacts(context_window=131072, sources={"context_window": "endpoint"}))

    monkeypatch.setattr(flow, "fetch_facts", facts)
    result, report = stage(*VLLM, "--stage", "model-info")
    assert result.exit_code == 0, result.output
    assert report["data"]["facts"]["context_window"] == 131072


def echo_key(body):
    from tests.llm.connect.chat_server import refuse

    return refuse(401, f"invalid api key {KEY}")


def test_a_key_the_endpoint_echoes_is_in_neither_the_report_nor_the_record(tmp_path):
    record = tmp_path / "checks.json"
    with chat_endpoint(echo_key):
        result, report = stage(
            *VLLM,
            "--no-metadata",
            "--adapter",
            "openai-chat",
            "--stage",
            "check",
            "--save-checks",
            str(record),
        )
    assert result.exit_code == 1
    assert report["data"]["results"][0]["error"] == "AuthError"
    assert "invalid api key ***" in report["data"]["results"][0]["detail"]
    assert KEY not in record.read_text()


@pytest.mark.parametrize("stage_name", ["check", "find", "discover"])
def test_prompt_key_needs_the_variable_the_entry_reads(stage_name):
    args = ["qwen3", "--endpoint", "https://vllm.example/v1", "--no-metadata"]
    if stage_name == "discover":
        args = args[1:3]
    result = CliRunner().invoke(
        command, [*args, "--stage", stage_name, "--prompt-key"], input=KEY + "\n"
    )
    assert result.exit_code == 2
    assert "--prompt-key with --stage needs --api-key-env NAME" in result.output
    assert "API key" not in result.output  # refused before the prompt


def check_report(tmp_path, *args, handler=None):
    """A ``--stage check`` report for ``qwen``, written to a file; returns its path."""
    path = tmp_path / "check.json"
    with chat_endpoint(handler):
        result = CliRunner().invoke(
            command,
            [
                *VLLM,
                "--no-metadata",
                "--adapter",
                "openai-chat",
                "--as",
                "qwen",
                "--stage",
                "check",
                *args,
            ],
        )
    path.write_text(result.stdout)
    return path


def test_save_refuses_a_failed_check_report_unless_yes(tmp_path):
    from tests.llm.connect.chat_server import refuse

    target = tmp_path / "model_config.yaml"
    failed = check_report(tmp_path, handler=lambda body: refuse(400, "model not served"))
    assert json.loads(failed.read_text())["ok"] is False
    result, report = stage("--stage", "save", "--input", str(failed), "--output", str(target))
    assert result.exit_code == 1 and not target.exists()
    assert "--yes" in report["error"]["message"]
    result, report = stage(
        "--stage", "save", "--input", str(failed), "--output", str(target), "--yes"
    )
    assert result.exit_code == 0, result.output
    assert report["data"]["untested"] is False
    # a report of its data alone is read the same way
    data_only = tmp_path / "data.json"
    data_only.write_text(json.dumps(json.loads(failed.read_text())["data"]))
    result, report = stage(
        "--stage", "save", "--input", str(data_only), "--output", str(tmp_path / "other.yaml")
    )
    assert result.exit_code == 1 and "basic check" in report["error"]["message"]


def test_save_of_a_probe_none_report_is_untested(tmp_path):
    target = tmp_path / "model_config.yaml"
    unchecked = check_report(tmp_path, "--probe", "none")
    result, report = stage("--stage", "save", "--input", str(unchecked), "--output", str(target))
    assert result.exit_code == 0, result.output
    assert report["data"]["untested"] is True
