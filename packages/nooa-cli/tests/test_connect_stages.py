# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``nooa connect --stage``: one step per run, JSON on stdout, no prompts, offline here."""

import json
import os
import socket
from typing import ClassVar

import pytest
import yaml
from click.testing import CliRunner
from nooa_cli.commands.connect import command
from pydantic import BaseModel, ConfigDict, Field

from nooa.llm import LLMAdapterBase, load_llm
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
        "google-genai",
    ]
    assert [len(b) for b in bodies.values()] == [1, 1, 1, 1]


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
        "max_output_tokens=4096",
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
        "max_output_tokens": 4096,
        "response_format": None,
    }
    names = [check["name"] for check in data["checks"]]
    assert names[0] == "text"
    assert "reasoning:low" in names and "reasoning:medium" not in names
    assert not any(name.startswith("media:") for name in names)
    assert data["questions"][0]["key"] == "max_output_tokens"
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
    assert {p["key"] for p in data["preferences"]} >= {"temperature", "max_output_tokens"}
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
        "checks_failed": False,
        "shadowed_by": None,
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


FAILED_NOT_SAVED = (
    "Failed input was not saved; --allow-unverified explicitly acknowledges failed checks"
)


def test_save_refuses_a_failed_check_report_unless_allow_unverified(tmp_path):
    from tests.llm.connect.chat_server import refuse

    target = tmp_path / "model_config.yaml"
    failed = check_report(tmp_path, handler=lambda body: refuse(400, "model not served"))
    assert json.loads(failed.read_text())["ok"] is False
    result, report = stage("--stage", "save", "--input", str(failed), "--output", str(target))
    assert result.exit_code == 1 and not target.exists()
    assert report["error"]["message"].startswith(FAILED_NOT_SAVED)
    # --yes only permits replacing an alias: it does not acknowledge failed checks.
    result, report = stage(
        "--stage", "save", "--input", str(failed), "--output", str(target), "--yes"
    )
    assert result.exit_code == 1 and not target.exists()
    assert report["error"]["message"].startswith(FAILED_NOT_SAVED)
    result, report = stage(
        "--stage", "save", "--input", str(failed), "--output", str(target), "--allow-unverified"
    )
    assert result.exit_code == 0, result.output
    assert report["data"]["untested"] is False and report["data"]["checks_failed"] is True
    # a report of its data alone is read the same way
    data_only = tmp_path / "data.json"
    data_only.write_text(json.dumps(json.loads(failed.read_text())["data"]))
    result, report = stage(
        "--stage", "save", "--input", str(data_only), "--output", str(tmp_path / "other.yaml")
    )
    assert result.exit_code == 1 and "basic check" in report["error"]["message"]


def test_allow_unverified_does_not_replace_an_existing_alias(tmp_path):
    from tests.llm.connect.chat_server import refuse

    target = tmp_path / "model_config.yaml"
    passed = check_report(tmp_path)
    result, _ = stage("--stage", "save", "--input", str(passed), "--output", str(target))
    assert result.exit_code == 0, result.output
    before = target.read_text()
    failed = check_report(tmp_path, handler=lambda body: refuse(400, "model not served"))
    args = ("--stage", "save", "--input", str(failed), "--output", str(target))
    result, report = stage(*args, "--allow-unverified")
    assert result.exit_code == 1 and "pass --yes to replace it" in report["error"]["message"]
    assert target.read_text() == before
    result, report = stage(*args, "--allow-unverified", "--yes")
    assert result.exit_code == 0, result.output
    assert report["data"]["replaced"] is True and report["data"]["checks_failed"] is True


def test_save_of_a_probe_none_report_is_untested(tmp_path):
    target = tmp_path / "model_config.yaml"
    unchecked = check_report(tmp_path, "--probe", "none")
    result, report = stage("--stage", "save", "--input", str(unchecked), "--output", str(target))
    assert result.exit_code == 0, result.output
    assert report["data"]["untested"] is True


@pytest.mark.parametrize(
    ("models_url", "sent"),
    [
        ("https://catalogue.example/v1/models", None),  # another origin: no key
        ("https://vllm.example:443/other/models", KEY),  # the endpoint's own origin
        (None, KEY),
    ],
)
def test_the_listing_key_goes_only_to_the_endpoints_own_origin(monkeypatch, models_url, sent):
    from nooa_cli.commands import _connect_flow as flow

    from nooa.llm import connect

    seen = []

    async def discover(base_url, *, listing, api_key, models_url):
        seen.append(api_key)
        return "listing"

    monkeypatch.setattr(connect, "discover", discover)
    assert flow.discover("https://vllm.example/v1", api_key=KEY, models_url=models_url) == "listing"
    assert seen == [sent]


def test_check_with_probe_none_makes_no_call_to_find_the_adapter(monkeypatch):
    # The offline fixture fails any socket: no adapter search may run.
    monkeypatch.setenv("NVIDIA_API_KEY", KEY)
    result, report = stage(*VLLM, "--no-metadata", "--stage", "check", "--probe", "none")
    assert result.exit_code == 1
    assert "give --adapter with --probe none" in report["error"]["message"]
    result, report = stage(
        "qwen3", "--provider", "nvidia", "--no-metadata", "--stage", "check", "--probe", "none"
    )
    assert result.exit_code == 0, result.output
    assert report["data"]["adapter"] == "openai-chat" and report["data"]["results"] == []


def test_the_check_record_may_not_replace_a_model_config_file(tmp_path):
    target = tmp_path / "model_config.yaml"
    target.write_text("models:\n  other:\n    adapter: openai-chat\n    model: m\n")
    for args in (
        ["--output", str(target), "--save-checks", str(target)],
        ["-w", str(tmp_path), "--save-checks", str(tmp_path / ".nooa" / "model_config.yaml")],
    ):
        result = CliRunner().invoke(
            command,
            [*VLLM, "--no-metadata", "--adapter", "openai-chat", "--as", "q", "--yes", *args],
        )
        assert result.exit_code == 2, result.output
        assert "--save-checks must not be a model config file" in result.output
    assert "other:" in target.read_text()


def test_the_check_record_may_not_be_a_hard_link_to_a_model_config_file(tmp_path):
    import os

    target = tmp_path / "model_config.yaml"
    target.write_text("models:\n  other:\n    adapter: openai-chat\n    model: m\n")
    link = tmp_path / "records.json"
    os.link(target, link)
    result = CliRunner().invoke(
        command,
        [*VLLM, "--no-metadata", "--adapter", "openai-chat", "--as", "q", "--yes"]
        + ["--output", str(target), "--save-checks", str(link)],
    )
    assert result.exit_code == 2, result.output
    assert "--save-checks must not be a model config file" in result.output
    assert "other:" in target.read_text()


def test_a_quoted_home_path_for_the_check_record_is_written_in_home(tmp_path, monkeypatch):
    home, work = tmp_path / "home", tmp_path / "work"
    home.mkdir(), work.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(work)
    with chat_endpoint():
        result, report = stage(
            *VLLM,
            "--no-metadata",
            "--adapter",
            "openai-chat",
            "--stage",
            "check",
            "--probe",
            "minimal",
            "--save-checks",
            "~/checks.json",
        )
    assert result.exit_code == 0, result.output
    assert (home / "checks.json").is_file()
    assert not (work / "~").exists()
    assert report["data"]["save_checks"] == str((home / "checks.json").resolve())


def test_the_check_record_does_not_replace_an_old_llm_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    legacy = tmp_path / "llm_config.yaml"
    legacy.write_text("models:\n  work:\n    model_name: openai/old\n")
    with chat_endpoint():
        result, report = stage(
            *VLLM,
            "--no-metadata",
            "--adapter",
            "openai-chat",
            "--stage",
            "check",
            "--probe",
            "minimal",
            "--save-checks",
            str(legacy),
        )
    assert result.exit_code == 1, result.output
    assert "not a check record" in report["error"]["message"]
    assert legacy.read_text() == "models:\n  work:\n    model_name: openai/old\n"


def test_save_says_which_file_read_later_still_defines_the_alias(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project = tmp_path / ".nooa" / "model_config.yaml"
    project.parent.mkdir()
    project.write_text("models:\n  work:\n    adapter: openai-chat\n    model: theirs\n")
    plan_file = tmp_path / "plan.json"
    result = CliRunner().invoke(
        command,
        [*VLLM, "--no-metadata", "--adapter", "openai-chat", "--as", "work", "--stage", "plan"],
    )
    plan_file.write_text(result.stdout)
    other = tmp_path / "other.yaml"
    result, report = stage("--stage", "save", "--input", str(plan_file), "--output", str(other))
    assert result.exit_code == 0, result.output
    assert report["data"]["shadowed_by"] == str(project)


def _plan_report(tmp_path, **changes):
    result = CliRunner().invoke(
        command,
        [*VLLM, "--no-metadata", "--adapter", "openai-chat", "--as", "work", "--stage", "plan"],
    )
    document = json.loads(result.stdout)
    document["data"].update(changes)
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(document))
    return plan_file


@pytest.mark.parametrize("value", [42, [], "", 0, False, None])
@pytest.mark.parametrize("key", ["settings", "known"])
def test_save_of_a_report_whose_mapping_is_not_a_mapping_is_a_json_error(tmp_path, key, value):
    plan_file = _plan_report(tmp_path, entry=None, **{key: value})
    target = tmp_path / "out.yaml"
    result, report = stage("--stage", "save", "--input", str(plan_file), "--output", str(target))
    assert result.exit_code == 1, result.output
    assert report["error"]["type"] == "FlowError" and key in report["error"]["message"]
    assert not target.exists()


def test_save_that_cannot_read_the_config_chain_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan_file = _plan_report(tmp_path)
    project = tmp_path / ".nooa" / "model_config.yaml"
    project.parent.mkdir()
    project.write_text("models: [unclosed\n")  # a file read later, not valid YAML
    other = tmp_path / "other.yaml"
    result, report = stage("--stage", "save", "--input", str(plan_file), "--output", str(other))
    assert result.exit_code == 1, result.output
    assert report["ok"] is False and report["error"] is not None
    assert not other.exists()  # a failed save wrote nothing, so a retry finds no alias


@pytest.mark.parametrize("key", ['sk-"quoted\\key-é', "sk-ends-in-a-backslash\\", "sk-plain-1234"])
def test_the_printed_report_is_json_and_hides_any_key(monkeypatch, capsys, key):
    import types

    from nooa_cli.commands import _connect_stages as stages
    from nooa_cli.commands._connect_flow import FlowError

    def refuse(opts):
        raise FlowError(f"refused {key} (key {key!r})")

    monkeypatch.setitem(stages.HANDLERS, "discover", refuse)
    opts = types.SimpleNamespace(api_key=key, api_key_env=None, discovery_api_key_env=None)
    assert stages.run_stage("discover", opts) == 1
    printed = capsys.readouterr().out
    report = json.loads(printed)  # still valid JSON after the key is taken out
    assert report["error"]["message"].startswith("refused [redacted] (key ")
    assert key not in report["error"]["message"] and key not in printed
    assert json.dumps(key)[1:-1] not in printed


LISTING_KEY = "lk-listing-secret-654321"


@pytest.mark.parametrize(
    ("models_url", "key_env", "sent"),
    [
        ("https://catalogue.example/v1/models", None, None),  # another origin: no key
        (None, None, KEY),  # the endpoint's own listing: its key
        ("https://catalogue.example/v1/models", "LISTING_KEY", LISTING_KEY),  # named for it
        (None, "LISTING_KEY", LISTING_KEY),  # the named key wins on the same origin too
        ("https://catalogue.example/v1/models", "-", None),
        (None, "-", None),  # - (or empty): no key, not even the endpoint's
        (None, "", None),
    ],
)
def test_the_listing_key_is_the_endpoints_on_its_origin_or_the_one_named(
    monkeypatch, models_url, key_env, sent
):
    from nooa_cli.commands import _connect_flow as flow

    monkeypatch.setenv("LISTING_KEY", LISTING_KEY)
    base = "https://vllm.example/v1"
    assert flow.listing_key(base, models_url, KEY, key_env) == sent


def test_a_named_listing_key_variable_must_be_set_and_a_name(monkeypatch):
    from nooa_cli.commands import _connect_flow as flow

    monkeypatch.delenv("LISTING_KEY", raising=False)
    with pytest.raises(flow.FlowError, match="LISTING_KEY is not set"):
        flow.listing_key("https://vllm.example/v1", None, KEY, "LISTING_KEY")
    with pytest.raises(flow.FlowError, match="variable name"):
        flow.listing_key("https://vllm.example/v1", None, KEY, "not a name")


def _fake_discover(monkeypatch, seen):
    from types import SimpleNamespace

    from nooa.llm import connect

    async def discover(base_url, *, listing, api_key, models_url):
        seen.append(api_key)
        # A listing that echoes the key: the report must not show it.
        return SimpleNamespace(
            base_url=base_url,
            models_url=models_url,
            request_count=1,
            models=[{"id": "qwen3", "note": str(api_key)}],
        )

    monkeypatch.setattr(connect, "discover", discover)


def test_stage_discover_sends_the_named_listing_key_to_another_origin(monkeypatch):
    monkeypatch.setenv("LISTING_KEY", LISTING_KEY)
    seen = []
    _fake_discover(monkeypatch, seen)
    catalogue = "https://catalogue.example/v1/models"
    result, report = stage(*VLLM[1:], "--models-url", catalogue, "--stage", "discover")
    assert result.exit_code == 0, result.output
    assert seen == [None]  # without the option the endpoint's key stays home
    result, report = stage(
        *VLLM[1:],
        "--models-url",
        catalogue,
        "--discovery-api-key-env",
        "LISTING_KEY",
        "--stage",
        "discover",
    )
    assert result.exit_code == 0, result.output
    assert seen == [None, LISTING_KEY]
    assert LISTING_KEY not in result.output  # scrubbed from the report


def test_stage_discover_with_an_unset_listing_key_variable_fails(monkeypatch):
    monkeypatch.delenv("LISTING_KEY", raising=False)
    seen = []
    _fake_discover(monkeypatch, seen)
    result, report = stage(
        *VLLM[1:], "--discovery-api-key-env", "LISTING_KEY", "--stage", "discover"
    )
    assert result.exit_code == 1 and seen == []
    assert "LISTING_KEY is not set" in report["error"]["message"]


@pytest.mark.parametrize(("key_env", "sent"), [(None, None), ("LISTING_KEY", LISTING_KEY)])
def test_model_facts_read_the_listing_with_the_listing_key(monkeypatch, key_env, sent):
    from types import SimpleNamespace

    from nooa_cli.commands import _connect_flow as flow

    from nooa.llm import connect

    monkeypatch.setenv("LISTING_KEY", LISTING_KEY)
    seen = []

    async def server_details(base_url, model, **kwargs):
        seen.append((kwargs["api_key"], kwargs["listing_api_key"]))
        return SimpleNamespace(notices=(), catalogue_model=None, requests=1, model=None, records=())

    monkeypatch.setattr(connect, "server_details", server_details)
    flow.fetch_facts(
        "https://vllm.example/v1",
        "qwen3",
        api_key=KEY,
        models_url="https://catalogue.example/v1/models",
        catalogue=False,
        listing_key_env=key_env,
    )
    # The endpoint's key is for the endpoint; the listing elsewhere gets only a named key.
    assert seen == [(KEY, sent)]


TOKEN = "ya29.stage-token-0123456789"


class _TokenSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    base_url: str | None = None
    api_key_env: str | None = None
    access_token_env: str | None = None


class _TokenAdapter(LLMAdapterBase):
    """Refuses every call, echoing the token its access_token_env names."""

    connection_settings: ClassVar[tuple[str, ...]] = ("api_key_env", "access_token_env")

    def __init__(self, settings, capabilities, **options):
        self.settings = settings
        self.capabilities = capabilities
        self.replay_scope = "token"

    async def asend(self, request):
        from nooa.llm import AuthError

        token = os.environ[self.settings.access_token_env]
        raise AuthError(f"401: invalid access token {token}")

    def send(self, request):
        raise AssertionError("checks run async")


@pytest.fixture
def token_adapter(monkeypatch):
    from nooa.llm.registry import register_adapter
    from tests.llm.connect.plugin_fakes import FakePlugin
    from tests.llm.loader_fakes import unregister

    class TokenPlugin(FakePlugin):
        adapter = "connect-token"

    monkeypatch.setenv("STAGE_TOKEN", TOKEN)
    register_adapter(
        "connect-token",
        adapter=_TokenAdapter,
        settings=_TokenSettings,
        endpoint="base_url",
        connect=TokenPlugin,
    )
    yield
    unregister("connect-token")


def test_a_token_from_another_variable_setting_is_hidden_everywhere(token_adapter, tmp_path):
    record = tmp_path / "checks.json"
    args = ["m1", "--endpoint", "https://token.example/v1", "--no-metadata"]
    args += ["--adapter", "connect-token", "--set", "access_token_env=STAGE_TOKEN"]
    result, report = stage(*args, "--stage", "check", "--save-checks", str(record))
    assert result.exit_code == 1, result.output
    assert report["data"]["settings"]["access_token_env"] == "STAGE_TOKEN"
    assert report["data"]["results"][0]["error"] == "AuthError"
    assert "invalid access token ***" in report["data"]["results"][0]["detail"]
    assert TOKEN not in result.output and TOKEN not in record.read_text()


def test_a_stage_error_hides_the_token_a_variable_setting_names(monkeypatch, capsys):
    import types

    from nooa_cli.commands import _connect_stages as stages
    from nooa_cli.commands._connect_flow import FlowError

    monkeypatch.setenv("STAGE_TOKEN", TOKEN)

    def refuse(opts):
        raise FlowError(f"refused {TOKEN}")

    monkeypatch.setitem(stages.HANDLERS, "plan", refuse)
    opts = types.SimpleNamespace(
        api_key=None,
        api_key_env=None,
        discovery_api_key_env=None,
        answers={"access_token_env": "STAGE_TOKEN"},
    )
    assert stages.run_stage("plan", opts) == 1
    printed = capsys.readouterr().out
    assert TOKEN not in printed
    assert json.loads(printed)["error"]["message"] == "refused [redacted]"
