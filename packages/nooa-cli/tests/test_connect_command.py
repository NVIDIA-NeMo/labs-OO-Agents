# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import yaml
from click.testing import CliRunner
from nooa_cli.commands.connect import command

from nooa.unifiedllm.connect import DISCOVERY_OUTPUT_TOKENS
from tests.unifiedllm.connect.connect_http import mock_http, response_body

# Each interface discovery probe reserves its reply cap plus 512 input tokens.
PER_PROBE = DISCOVERY_OUTPUT_TOKENS + 512


@pytest.fixture(autouse=True)
def sdk_credentials(monkeypatch):
    from nooa_cli.commands import _connect_prompts as _connect_prompts

    from nooa import llm_config

    monkeypatch.setattr(llm_config, "llm_config_chain", lambda: [])
    # Reply-budget interaction has its own contract tests.
    monkeypatch.setattr(
        _connect_prompts, "choose_reply_limit", lambda suggested, ceiling, **kw: suggested
    )
    monkeypatch.setattr(
        _connect_prompts, "choose_media_inputs", lambda current=(), **kw: list(current)
    )
    # Media choice has focused UI tests; these legacy scenarios select manual.
    monkeypatch.setattr(_connect_prompts, "choose_media_mode", lambda **kw: "manual")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


@pytest.fixture
def unavailable_endpoint_limits(monkeypatch):
    """These catalogue UI scenarios deliberately have no endpoint metadata."""
    import httpx

    def handle(request):
        assert request.method == "GET"
        assert str(request.url) == "https://api.test/v1/models"
        return httpx.Response(404)

    mock_http(monkeypatch, handle)


def args(path):
    return [
        "wire/model",
        "--as",
        "local",
        "--endpoint",
        "https://api.test/v1",
        "--api-style",
        "chat",
        "--api-key-env",
        "CONNECT_TEST_KEY",
        "--no-catalogue",
        "--no-probe",
        "--output",
        str(path),
    ]


def test_working_dir_saves_under_its_nooa_directory_like_the_tui(tmp_path):
    workspace = tmp_path / "myproject"
    workspace.mkdir()
    options = [
        "wire/model",
        "--as",
        "local",
        "--endpoint",
        "https://api.test/v1",
        "--api-style",
        "chat",
        "--api-key-env",
        "CONNECT_TEST_KEY",
        "--no-catalogue",
        "--no-probe",
        "--working-dir",
        str(workspace),
        "--yes",
    ]
    result = CliRunner().invoke(command, options)
    assert result.exit_code == 0, result.output
    target = workspace / ".nooa" / "llm_config.yaml"
    assert target.exists()
    assert (
        yaml.safe_load(target.read_text())["models"]["local"]["api_base"] == "https://api.test/v1"
    )


def test_working_dir_keeps_project_registry_guidance_and_precedence(tmp_path, monkeypatch):
    from nooa import llm_config, paths

    user_registry = tmp_path / "user-llm-config.yaml"
    user_registry.write_text("models: {local: {model_name: openai/old}}\n")
    monkeypatch.setattr(llm_config, "llm_config_chain", lambda: [user_registry])
    monkeypatch.setattr(
        paths,
        "get_user_dir",
        lambda name: user_registry if name == "llm_config.yaml" else tmp_path / name,
    )
    workspace = tmp_path / "myproject"
    workspace.mkdir()
    result = CliRunner().invoke(
        command,
        [
            "wire/model",
            "--as",
            "local",
            "--endpoint",
            "https://api.test/v1",
            "--api-style",
            "chat",
            "--api-key-env",
            "CONNECT_TEST_KEY",
            "--no-catalogue",
            "--no-probe",
            "--working-dir",
            str(workspace),
            "--yes",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "include it in NEMO_OO_LLM_CONFIG" not in result.output
    assert "takes precedence over this destination" not in result.output
    assert (workspace / ".nooa" / "llm_config.yaml").exists()


def test_working_dir_and_output_are_mutually_exclusive(tmp_path):
    workspace = tmp_path / "myproject"
    workspace.mkdir()
    options = [
        "wire/model",
        "--as",
        "local",
        "--endpoint",
        "https://api.test/v1",
        "--api-style",
        "chat",
        "--working-dir",
        str(workspace),
        "--output",
        str(tmp_path / "explicit.yaml"),
        "--yes",
    ]
    result = CliRunner().invoke(command, options)
    assert result.exit_code == 2
    assert "mutually exclusive" in result.output


def test_working_dir_with_a_non_save_stage_is_a_clear_usage_error(tmp_path):
    """--working-dir computes an --output path, but every stage other than
    save rejects any --output at all (those stages just emit JSON and never
    write a registry file). Without this check that combination crashed with
    a generic, confusing "--input and --output are for stage save" error.
    """
    workspace = tmp_path / "myproject"
    workspace.mkdir()
    options = [
        "wire/model",
        "--stage",
        "routing",
        "--endpoint",
        "https://api.test/v1",
        "--api-style",
        "chat",
        "--working-dir",
        str(workspace),
    ]
    result = CliRunner().invoke(command, options)
    assert result.exit_code == 2
    assert "--working-dir only applies to" in result.output


def test_working_dir_with_stage_save_still_works(tmp_path):
    workspace = tmp_path / "myproject"
    workspace.mkdir()
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps(
            {
                "alias": "local",
                "entry": {
                    "model_name": "wire/model",
                    "api_base": "https://api.test/v1",
                    "api_style": "chat",
                    "api_key_env": "CONNECT_TEST_KEY",
                    "client_type": "completion",
                },
            }
        )
    )
    options = [
        "--stage",
        "save",
        "--input",
        str(plan_file),
        "--working-dir",
        str(workspace),
    ]
    result = CliRunner().invoke(command, options)
    assert result.exit_code == 0, result.output
    assert (workspace / ".nooa" / "llm_config.yaml").exists()


def test_working_dir_expands_a_literal_tilde(tmp_path, monkeypatch):
    """click's exists=True check on --working-dir used to run on the raw,
    unexpanded argument, before the command's own expanduser() call — so a
    literal "~" was rejected as nonexistent even though it's a real
    directory. --working-dir no longer declares exists=True; existence is
    checked explicitly after expansion instead.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    options = [
        "wire/model",
        "--as",
        "local",
        "--endpoint",
        "https://api.test/v1",
        "--api-style",
        "chat",
        "--api-key-env",
        "CONNECT_TEST_KEY",
        "--no-catalogue",
        "--no-probe",
        "--working-dir",
        "~",
        "--yes",
    ]
    result = CliRunner().invoke(command, options)
    assert result.exit_code == 0, result.output
    assert (tmp_path / ".nooa" / "llm_config.yaml").exists()


def test_working_dir_reports_a_missing_directory_clearly():
    options = [
        "wire/model",
        "--as",
        "local",
        "--endpoint",
        "https://api.test/v1",
        "--api-style",
        "chat",
        "--working-dir",
        "/no/such/directory/at/all",
        "--yes",
    ]
    result = CliRunner().invoke(command, options)
    assert result.exit_code == 2
    assert "does not exist" in result.output


def test_working_dir_reports_a_file_as_not_a_directory(tmp_path, monkeypatch):
    """click's own file_okay=False check only runs when its raw, unexpanded
    argument happens to already exist as given — a "~"-relative path skips
    it entirely (click never expands "~" itself), so a real file reached
    only through "~" used to be misreported as "does not exist" instead of
    "is not a directory". A plain absolute path to the same file is already
    caught correctly by click's own check, so this needs the "~" form to
    actually exercise the gap.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "notadir.txt").write_text("hello")
    options = [
        "wire/model",
        "--as",
        "local",
        "--endpoint",
        "https://api.test/v1",
        "--api-style",
        "chat",
        "--working-dir",
        "~/notadir.txt",
        "--yes",
    ]
    result = CliRunner().invoke(command, options)
    assert result.exit_code == 2
    assert "is not a directory" in result.output
    assert "does not exist" not in result.output


@pytest.mark.parametrize("style", ["chat", "responses", "anthropic"])
@pytest.mark.parametrize("mode", ["missing", "observed", "usage", "rejected", "unprobed"])
def test_enabled_reasoning_without_evidence_warns_once_before_save(
    tmp_path, monkeypatch, style, mode
):
    if style == "anthropic" and mode == "usage":
        # LiteLLM discards this non-native usage extension; direct can retain it.
        monkeypatch.setenv("NOOA_LLM_TRANSPORT", "litellm")
    import json

    import httpx

    sent = []

    def handle(request):
        body = json.loads(request.content)
        sent.append(body)
        enabled = (
            body.get("reasoning_effort") == "high"
            or body.get("reasoning", {}).get("effort") == "high"
            or body.get("thinking", {}).get("type") == "adaptive"
        )
        if enabled and mode == "rejected":
            return httpx.Response(400)
        data = response_body(style)
        if enabled and mode == "observed":
            if style == "chat":
                data["choices"][0]["message"]["reasoning_content"] = "private reasoning"
            else:
                data["output" if style == "responses" else "content"].insert(
                    0,
                    {
                        "type": "reasoning",
                        "id": "r1",
                        "summary": [{"type": "summary_text", "text": "private reasoning"}],
                    }
                    if style == "responses"
                    else {"type": "thinking", "thinking": "private reasoning", "signature": "sig"},
                )
        if enabled and mode == "usage":
            data["usage"][
                "completion_tokens_details" if style == "chat" else "output_tokens_details"
            ] = {"reasoning_tokens": 8}
        return httpx.Response(200, json=data)

    mock_http(monkeypatch, handle)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command,
        [
            "claude-sonnet-4-6" if style == "anthropic" else "gpt-5.1",
            "--as",
            "local",
            "--endpoint",
            "https://api.test/v1",
            "--api-style",
            style,
            "--api-key-env",
            "",
            "--no-catalogue",
            "--reasoning-template",
            "adaptive" if style == "anthropic" else "effort",
            "--levels",
            "high,none",
            "--max-tokens",
            "2048",
            "--output",
            str(path),
            *(["--no-probe"] if mode == "unprobed" else []),
        ],
        input="262144\n262144\n"
        + ("default\n" if mode == "rejected" else "high\n")
        + ("save\ny\n" if mode == "unprobed" else "test\ny\n"),
    )
    assert result.exit_code == 0, result.output
    warning = "Warning: no reasoning information was returned for: high."
    # Billed reasoning_tokens alone (mode "usage") is no longer treated as
    # evidence for any style -- confirmed live, Kimi/Qwen bill reasoning
    # tokens on routes that never put a reasoning item on the wire at all.
    assert result.output.count(warning) == (1 if mode in {"missing", "usage"} else 0)
    assert "returned for: none" not in result.output
    assert "private reasoning" not in result.output
    # Chat and Responses add two capability checks (json_schema, developer
    # role) by default; json_object is skipped once json_schema passes.
    # Anthropic records developer_role: false without a call.
    assert len(sent) == (0 if mode == "unprobed" else 7 if style == "anthropic" else 9)
    if mode == "missing":
        assert result.output.index(warning) < result.output.index("Write model entry")
        assert "Try another API format or review the server settings" in result.output
        entry = yaml.safe_load(path.read_text())["models"]["local"]
        assert "provenance" not in entry  # evidence stays in the session


def test_offline_cli_needs_no_key_and_writes_generated_registry(tmp_path, monkeypatch):
    monkeypatch.delenv("CONNECT_TEST_KEY", raising=False)
    path = tmp_path / "connected.yaml"
    result = CliRunner().invoke(command, [*args(path), "--yes"])
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(path.read_text())["models"]["local"]["model_name"] == "openai/wire/model"
    assert "skipped" in result.output
    assert "not approved" in result.output


def test_discovery_failure_restart_saves_only_the_new_route(tmp_path, monkeypatch):
    """No working interface: 'Start over' runs a fresh flow; only the new route is saved."""
    import httpx

    sent = []

    def handle(request):
        sent.append(request)
        if request.url.host == "new.example" and request.url.path.endswith("chat/completions"):
            return httpx.Response(
                200,
                json=response_body(
                    "chat",
                    '{"value":323}' if "response_format" in json.loads(request.content) else "323",
                ),
            )
        return httpx.Response(404)

    mock_http(monkeypatch, handle)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command,
        [
            "--as",
            "local",
            "--api-key-env",
            "",
            "--no-catalogue",
            "--probe",
            "minimal",
            "--max-tokens",
            "200",
            "--output-tokens",
            "200",
            # Each fresh flow gets its own allowance; enough for discovery plus the test.
            "--budget-tokens",
            "12000",
            "--output",
            str(path),
        ],
        # First flow fails discovery; "y" starts over from the provider step.
        input="custom\nhttps://old.example/v1\nold-model\n262144\n262144\ndiscover\ny\n"
        "custom\nhttps://new.example/v1\nnew-model\n65536\n32768\ndiscover\ntest\ny\n",
    )
    assert result.exit_code == 0, result.output
    output = " ".join(result.output.split())
    assert "Start over? [Y/n]: y" in output and "Starting again." in output
    restarted = output.split("Starting again.", 1)[1]
    assert "Choose a provider" in restarted and "Model server URL" in restarted
    assert "Next step" not in output and "Try again with different settings?" not in output
    # One model listing plus three failed interface checks on the old route,
    # then listing, discovery and the configured baseline on the new one.
    hosts = [r.url.host for r in sent]
    assert hosts == ["old.example"] * 4 + ["new.example"] * (len(hosts) - 4)
    assert "response_format" not in json.loads(sent[5].content)  # Plain discovery acceptance.
    assert "response_format" in json.loads(sent[-1].content)  # Fresh configured baseline.
    entry = yaml.safe_load(path.read_text())["models"]["local"]
    assert entry["api_base"] == "https://new.example/v1"
    assert entry["model_name"] == "openai/new-model"
    assert "old.example" not in path.read_text()
    assert "provenance" not in entry  # budget accounting stays in the session


@pytest.mark.parametrize("yes", [False, True])
def test_multiple_saved_key_variables_require_an_explicit_choice(tmp_path, monkeypatch, yes):
    path = tmp_path / "models.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "models": {
                    name: {
                        "model_name": "openai/model",
                        "api_base": "https://api.test/v1",
                        "api_key_env": name,
                    }
                    for name in ("KEY_ONE", "KEY_TWO")
                }
            }
        )
    )
    options = [
        "model",
        "--as",
        "new",
        "--endpoint",
        "https://api.test/v1",
        "--api-style",
        "chat",
        "--no-catalogue",
        "--no-probe",
        "--output",
        str(path),
    ]
    result = CliRunner().invoke(
        command, options + (["--yes"] if yes else []), input="KEY_TWO\n262144\n262144\nsave\ny\n"
    )
    assert result.exit_code == (2 if yes else 0), result.output
    if yes:
        assert "supply --api-key-env" in result.output
        assert "new" not in yaml.safe_load(path.read_text())["models"]
    else:
        assert "Saved key variable" in result.output
        assert yaml.safe_load(path.read_text())["models"]["new"]["api_key_env"] == "KEY_TWO"


def _single_saved_key_options(path):
    return [
        "model",
        "--as",
        "new",
        "--endpoint",
        "https://api.test/v1",
        "--api-style",
        "chat",
        "--no-catalogue",
        "--no-probe",
        "--output",
        str(path),
    ]


def _write_single_saved_key_entry(path, name="CONNECT_SAVED_KEY"):
    path.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "existing": {
                        "model_name": "openai/model",
                        "api_base": "https://api.test/v1",
                        "api_key_env": name,
                    }
                }
            }
        )
    )


def test_saved_key_message_says_using_only_when_a_value_is_actually_set(tmp_path, monkeypatch):
    path = tmp_path / "models.yaml"
    _write_single_saved_key_entry(path)
    monkeypatch.setenv("CONNECT_SAVED_KEY", "sk-already-set")
    result = CliRunner().invoke(
        command, _single_saved_key_options(path), input="262144\n262144\nsave\ny\n"
    )
    assert result.exit_code == 0, result.output
    normalized_output = " ".join(result.output.split())
    assert "Using saved key variable CONNECT_SAVED_KEY for this endpoint." in normalized_output
    assert "API key (used only for this setup)" not in normalized_output
    assert yaml.safe_load(path.read_text())["models"]["new"]["api_key_env"] == "CONNECT_SAVED_KEY"


def test_saved_key_message_is_honest_and_still_prompts_when_no_value_is_set(tmp_path, monkeypatch):
    path = tmp_path / "models.yaml"
    _write_single_saved_key_entry(path)
    monkeypatch.delenv("CONNECT_SAVED_KEY", raising=False)
    result = CliRunner().invoke(
        command,
        [*_single_saved_key_options(path), "--prompt-key"],
        input="sk-freshly-entered\n262144\n262144\nsave\ny\nn\n",
    )
    assert result.exit_code == 0, result.output
    normalized_output = " ".join(result.output.split())
    assert "API key (used only for this setup)" in normalized_output
    assert (
        "This endpoint previously used key variable CONNECT_SAVED_KEY, "
        "but it has no value set." in normalized_output
    )
    assert "Using saved key variable CONNECT_SAVED_KEY for this endpoint." not in normalized_output
    assert yaml.safe_load(path.read_text())["models"]["new"]["api_key_env"] == "CONNECT_SAVED_KEY"


@pytest.mark.parametrize("save_key", [False, True])
def test_new_key_path_persists_only_after_separate_confirmation(tmp_path, monkeypatch, save_key):
    from nooa import paths

    monkeypatch.setattr(paths, "get_user_dir", lambda name: tmp_path / name)
    monkeypatch.delenv("NOOA_MODEL_API_KEY", raising=False)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command,
        [*args(path), "--api-key-env", "new"],
        input="\nnew-private-test-key\n262144\n262144\nsave\ny\n" + ("y\n" if save_key else "n\n"),
    )
    assert result.exit_code == 0, result.output
    assert (
        yaml.safe_load(path.read_text())["models"]["local"]["api_key_env"] == "NOOA_MODEL_API_KEY"
    )
    assert "new-private-test-key" not in result.output + path.read_text()
    secrets = tmp_path / "secrets.yaml"
    assert secrets.exists() is save_key
    if save_key:
        assert (
            yaml.safe_load(secrets.read_text())["env"]["NOOA_MODEL_API_KEY"]
            == "new-private-test-key"
        )


def test_a_rejected_listing_key_continues_manually_without_retry(tmp_path, monkeypatch):
    """Metadata failure does not reauthenticate or prevent a manual untested save."""
    import httpx

    sent = []

    def handle(request):
        sent.append((request.method, request.headers.get("authorization")))
        if request.headers.get("authorization") != "Bearer fresh-private-key":
            return httpx.Response(401)
        return httpx.Response(200, json={"object": "list", "data": [{"id": "wire/model"}]})

    mock_http(monkeypatch, handle)
    monkeypatch.setenv("CONNECT_TEST_KEY", "stale-private-key")
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command,
        [
            "--endpoint",
            "https://api.test/v1",
            "--api-key-env",
            "CONNECT_TEST_KEY",
            "--no-catalogue",
            "--no-probe",
            "--media-inputs",
            "",
            "--output",
            str(path),
        ],
        input="wire/model\n262144\n262144\ndiscover\nsave\nchat\nlocal\ny\n",
    )
    assert result.exit_code == 0, result.output
    assert "Continue with an exact model ID" in result.output
    assert [auth for _, auth in sent] == ["Bearer stale-private-key"]
    assert "private-key" not in result.output
    assert path.exists()


def test_a_rejected_key_still_stops_a_yes_run(tmp_path, monkeypatch):
    """Without prompts there is no one to ask: --yes keeps the error."""
    import httpx
    from nooa_cli.commands import _connect_wizard as wizard

    mock_http(monkeypatch, lambda request: httpx.Response(401))
    state = wizard.WizardState(endpoint="https://api.test/v1", yes=True)
    state.discovery_style, state.api_key = "chat", "stale"
    with pytest.raises(Exception, match="Authentication failed"):
        wizard.select_model(state)


def test_the_wizard_names_the_variable_its_key_comes_from(tmp_path, monkeypatch):
    monkeypatch.setenv("CONNECT_TEST_KEY", "private-test-key")
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(command, args(path), input="save\nn\n")
    assert "Using the key in CONNECT_TEST_KEY." in result.output
    assert "private-test-key" not in result.output


def test_an_unknown_provider_lists_every_preset():
    result = CliRunner().invoke(command, ["--provider", "nope", "--no-probe"])
    assert result.exit_code != 0
    assert "hub" in result.output and "openrouter" in result.output


@pytest.mark.parametrize("show_config", [False, True])
def test_full_yaml_preview_is_explicit_and_does_not_change_saved_entry(
    tmp_path, monkeypatch, show_config
):
    monkeypatch.delenv("CONNECT_TEST_KEY", raising=False)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command,
        [*args(path), *(["--show-config"] if show_config else [])],
        input="262144\n262144\nsave\ny\n",
    )
    assert result.exit_code == 0, result.output
    assert ("provenance:" in result.output) is show_config
    assert "Results ·" in result.output
    if show_config:
        assert result.output.index("Save model") < result.output.index("provenance:")
        assert result.output.index("provenance:") < result.output.index("Write model entry")
    entry = yaml.safe_load(path.read_text())["models"]["local"]
    assert entry["model_name"] == "openai/wire/model"
    assert "provenance" not in entry  # preview shows it; the registry never stores it


def test_declining_final_write_leaves_no_file(tmp_path):
    path = tmp_path / "connected.yaml"
    result = CliRunner().invoke(command, args(path), input="262144\n262144\nsave\nn\n")
    assert result.exit_code == 0, result.output
    assert not path.exists()


def test_yaml_failure_names_file_and_line_without_echoing_contents(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("models: [\n  secret-value: }\n")
    result = CliRunner().invoke(command, [*args(path), "--yes"])
    assert result.exit_code == 1
    assert str(path) in result.output.replace("\n", "").replace("  ", "")
    assert "line 2" in result.output
    assert "secret-value" not in result.output
    assert "--show-diagnostics" in result.output
    assert "Agent diagnostic prompt" not in result.output


def test_write_failure_keeps_path_and_actionable_reason(tmp_path, monkeypatch):
    from nooa.unifiedllm import connect

    path = tmp_path / "models.yaml"

    def denied(*args, **kwargs):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(connect, "write", denied)
    result = CliRunner().invoke(command, [*args(path), "--yes"])
    assert result.exit_code == 1
    assert str(path) in result.output.replace("\n", "").replace("  ", "")
    assert "Permission denied" in result.output
    assert "--show-diagnostics" in result.output
    assert "Agent diagnostic prompt" not in result.output
    assert not path.exists()


def test_explicit_levels_are_written_as_request_blocks(tmp_path):
    path = tmp_path / "connected.yaml"
    result = CliRunner().invoke(
        command, [*args(path), "--yes", "--reasoning-template", "effort", "--levels", "low,high"]
    )
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(path.read_text())["models"]["local"]["reasoning_levels"] == {
        "low": {"reasoning_effort": "low"},
        "high": {"reasoning_effort": "high"},
    }


def test_existing_hand_written_alias_is_replaced_with_warning(tmp_path):
    path = tmp_path / "connected.yaml"
    runner = CliRunner()
    path.write_text("# My models\nmodels:\n  local: {model_name: openai/old}\n")
    result = runner.invoke(command, [*args(path), "--yes"])
    assert result.exit_code == 0, result.output
    assert "Warning:" in result.output
    assert "local" in result.output
    assert str(path) in result.output.replace("\n", "").replace("  ", "")
    assert yaml.safe_load(path.read_text())["models"]["local"]["model_name"] == "openai/wire/model"
    assert path.read_text().startswith("# My models\n")


def test_endpoint_first_flow_uses_shared_discovery(tmp_path, monkeypatch):
    from nooa.unifiedllm import connect

    calls = []

    async def discover(endpoint, **kwargs):
        calls.append((endpoint, kwargs))
        return connect.Discovery("https://api.test/v1", ({"id": "wire/model"},))

    monkeypatch.setattr(connect, "discover", discover)
    monkeypatch.setenv("CONNECT_TEST_KEY", "discovery-key")
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command, args(path)[1:], input="wire/model\n262144\n262144\nsave\ny\n"
    )
    assert result.exit_code == 0, result.output
    assert calls == [("https://api.test/v1", {"api_style": "chat", "api_key": "discovery-key"})]
    assert yaml.safe_load(path.read_text())["models"]["local"]["model_name"] == "openai/wire/model"


def test_masked_key_is_transient_and_cancel_does_not_write(tmp_path, monkeypatch):
    import os

    from nooa.unifiedllm import connect

    calls = []

    async def discover(endpoint, **kwargs):
        calls.append(endpoint)
        assert kwargs["api_key"] == "temporary-secret"
        return connect.Discovery(endpoint, ({"id": "wire/model"},))

    monkeypatch.setattr(connect, "discover", discover)
    monkeypatch.delenv("CONNECT_TEST_KEY", raising=False)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command, [*args(path)[1:], "--prompt-key"], input="temporary-secret\n"
    )
    assert result.exit_code != 0  # EOF cancels model selection.
    assert calls == ["https://api.test/v1"]
    assert "temporary-secret" not in result.output
    assert not path.exists()
    assert "CONNECT_TEST_KEY" not in os.environ


def test_declining_replace_after_checks_keeps_original_entry(tmp_path, monkeypatch):
    from nooa.unifiedllm import connect

    async def forbidden(*args, **kwargs):
        raise AssertionError("Cancelled replacement must not call the endpoint")

    monkeypatch.setattr(connect, "catalogue", forbidden)
    path = tmp_path / "models.yaml"
    original = "models: {local: {model_name: openai/old}}\n"
    path.write_text(original)
    result = CliRunner().invoke(command, args(path), input="262144\n262144\nsave\nn\n")
    assert result.exit_code == 0, result.output
    assert result.output.index("Results ·") < result.output.index("Replace this model?")
    assert path.read_text() == original


def test_prompted_key_is_passed_to_probe_but_never_saved(tmp_path, monkeypatch):
    from nooa.unifiedllm import connect

    calls = []

    async def run(proposal, *, approved, api_key=None):
        calls.append(approved)
        assert api_key == "temporary-secret"
        yield connect.ConnectResult(proposal.alias, proposal.entry)

    monkeypatch.setattr(connect, "run_steps", run)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command, [*args(path), "--prompt-key", "--yes"], input="temporary-secret\n"
    )
    assert result.exit_code == 0, result.output
    assert calls == ["none"]
    assert "temporary-secret" not in result.output + path.read_text()


def test_bare_command_walks_through_setup_and_checks_inline(tmp_path, monkeypatch):
    import click
    import httpx

    from nooa import paths
    from nooa.unifiedllm import connect

    output, requests = [], []
    real_echo = click.echo
    monkeypatch.setattr(paths, "get_user_dir", lambda name: tmp_path / name)
    monkeypatch.delenv("CONNECT_WIZARD_KEY", raising=False)

    def echo(message=None, **kwargs):
        output.append(str(message))
        return real_echo(message, **kwargs)

    def handle(request):
        requests.append(request)
        assert request.headers.get("authorization", request.headers.get("x-api-key")) in {
            "Bearer temporary-secret",
            "temporary-secret",
        }
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "example-model"}]})
        # Feedback appears before the HTTP operation, not only at the end.
        assert any("— checking" in line for line in output)
        # Discover approves interface checks; everything later follows Test now.
        proposed = any("Proposed configuration" in line for line in output)
        assert not proposed or any(
            "Would you like to test these settings?" in line for line in output
        )
        assert not any("may incur charges" in line for line in output)
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(404)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"value":323}'
                            if "response_format" in json.loads(request.content)
                            else "323",
                            "reasoning_content": "private test reasoning",
                        },
                    }
                ]
            },
        )

    async def catalogue():
        return []

    monkeypatch.setattr(click, "echo", echo)
    monkeypatch.setattr(connect, "catalogue", catalogue)
    mock_http(monkeypatch, handle)
    result = CliRunner().invoke(
        command,
        [],
        input=(
            "custom\nhttps://api.test/v1\nCONNECT_WIZARD_KEY\ntemporary-secret\n"
            # Discovery saw reasoning respond to effort, so a reasoning menu is
            # offered; Enter keeps the model default.
            "example-model\ndiscover\n\ntest\nmy-model\ny\nn\n"
        ),
    )
    assert result.exit_code == 0, result.output
    # An unset --budget-tokens is now unlimited, so every check that would
    # previously have been skipped by the old 131072-token default budget
    # now actually runs (3 more than before). check_interfaces now also
    # probes reasoning by default for the one accepted (chat) interface.
    # Keeping the model-default reasoning choice adds no separate level check.
    # Capability checks (json_schema and developer role) add two more.
    assert [r.method for r in requests] == ["GET"] + ["POST"] * 11
    entry = yaml.safe_load((tmp_path / "llm_config.yaml").read_text())["models"]["my-model"]
    assert entry["model_name"] == "openai/example-model"
    assert "temporary-secret" not in result.output + yaml.safe_dump(entry)
    assert "API formats that returned reasoning: OpenAI-compatible Chat" in result.output
    assert "acceptance alone" not in result.output
    assert "private test reasoning" not in result.output
    assert result.output.index("OpenAI-compatible Chat — checking") < result.output.index(
        "OpenAI-compatible Chat: Works"
    )
    assert result.output.index("OpenAI-compatible Chat: Works") < result.output.index(
        "Tool use — checking"
    )
    assert result.output.index("Tool use — checking") < result.output.index("Save this model as")
    assert result.output.index("Save model") < result.output.index("Save this model as")
    assert "API format [" not in result.output  # One success is selected automatically.
    assert "Run these paid probes?" not in result.output


@pytest.mark.parametrize("responses_ok", [True, False])
def test_interface_menu_only_offers_successes_or_explicit_manual_escape(
    tmp_path, monkeypatch, responses_ok
):
    import httpx
    from nooa_cli.commands import _connect_prompts as _connect_prompts

    choices = []
    real_prompt = _connect_prompts.prompt

    def prompt(text, **kwargs):
        if text == "API format":
            choices.append(tuple(kwargs["choices"]))
        return real_prompt(text, **kwargs)

    def handle(request):
        if responses_ok and request.url.path.endswith("responses"):
            return httpx.Response(200, json=response_body("responses"))
        if responses_ok and request.url.path.endswith("chat/completions"):
            return httpx.Response(
                200,
                json=response_body(
                    "chat",
                    '{"value":323}' if "response_format" in json.loads(request.content) else "323",
                ),
            )
        return httpx.Response(401)

    monkeypatch.setattr(_connect_prompts, "prompt", prompt)
    mock_http(monkeypatch, handle)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command,
        [
            "model",
            "--as",
            "local",
            "--endpoint",
            "https://api.test/v1",
            "--api-key-env",
            "",
            "--no-catalogue",
            "--output",
            str(path),
        ],
        input="262144\n262144\ndiscover\ntest\ntest\ny\n"
        if responses_ok
        # No working interface: decline "Start over?".
        else "262144\n262144\ndiscover\nn\n",
    )
    if responses_ok:
        assert result.exit_code == 0, result.output
        # Guided discovery uses the recommended working format; no second question.
        assert choices == []
        assert yaml.safe_load(path.read_text())["models"]["local"]["api_style"] == "chat"
    else:
        assert result.exit_code != 0
        assert not choices
        assert not path.exists()
        assert "Nothing was saved" in result.output
        assert "connection check failed" in result.output.lower()
        assert "Start over? [Y/n]: n" in result.output
        assert "Next step" not in result.output and "Starting again." not in result.output


@pytest.mark.parametrize("recover", [True, False])
def test_authentication_failure_restart_keeps_secrets_out(tmp_path, monkeypatch, recover):
    """A rejected key fails discovery; starting over with a new key can succeed."""
    import httpx
    import litellm

    from nooa.unifiedllm import connect

    monkeypatch.delenv("CONNECT_GOOD", raising=False)
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    secrets_file = tmp_path / "user" / "secrets.yaml"
    monkeypatch.setattr(litellm, "suppress_debug_info", False)
    sent = []

    def handle(request):
        sent.append(request)
        if request.headers.get("authorization") != "Bearer right-test-secret":
            return httpx.Response(401, json={"error": {"message": "wrong-test-secret rejected"}})
        if request.url.path.endswith("chat/completions"):
            return httpx.Response(200, json=response_body("chat"))
        return httpx.Response(404)

    mock_http(monkeypatch, handle)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command,
        [
            "model",
            "--as",
            "local",
            "--endpoint",
            "https://api.test/v1",
            "--api-key-env",
            "CONNECT_GOOD",
            "--prompt-key",
            "--no-catalogue",
            "--show-diagnostics",
            "--probe",
            "minimal",
            "--output",
            str(path),
        ],
        # Discover runs interface checks at once; the rejected key fails before any proposal.
        input="wrong-test-secret\n262144\n262144\ndiscover\n"
        + ("y\nright-test-secret\n262144\n262144\ndiscover\ntest\ny\ny\n" if recover else "n\n"),
    )
    assert result.exit_code == (0 if recover else 1), result.output
    first = result.output.split("Starting again.", 1)[0]
    assert "Approve setup" not in result.output
    assert "Key rejected by this server" in first
    assert "Start over? [Y/n]: " + ("y" if recover else "n") in first
    assert "Next step" not in result.output
    assert result.output.count("Starting again.") == (1 if recover else 0)
    assert result.output.count("Would you like to test these settings?") == (1 if recover else 0)
    assert "Give Feedback" not in result.output
    assert "Provider List" not in result.output
    assert "wrong-test-secret" not in result.output
    assert "right-test-secret" not in result.output
    handoff = first.split("Agent diagnostic prompt:\n", 1)[1]
    details, _ = json.JSONDecoder().raw_decode(handoff[handoff.index("{") :])
    context = details["run_context"]
    assert context["target_file"] == str(path.resolve())
    assert context["alias"] == "local"
    assert context["remaining_budget_tokens"] == connect.DEFAULT_CHECK_BUDGET - 3 * PER_PROBE
    assert context["interface_timeout_seconds"] == connect.INTERFACE_DISCOVERY_TIMEOUT == 90
    assert "--stage interfaces" in context["rerun_command"]
    assert "skills/nooa-model-configuration/SKILL.md" in handoff
    assert "git clone" not in handoff
    assert litellm.suppress_debug_info is False
    # Three rejected discovery probes; after starting over, discovery and the
    # reasoning probe for the accepted chat interface, then the approved test.
    assert len(sent) == (8 if recover else 3)
    if recover:
        entry = yaml.safe_load(path.read_text())["models"]["local"]
        assert entry["api_key_env"] == "CONNECT_GOOD"
        assert "provenance" not in entry
        assert "test-secret" not in path.read_text()
        # Only the corrected key is stored, after the explicit save prompt.
        assert "right-test-secret" in secrets_file.read_text()
        assert "wrong-test-secret" not in secrets_file.read_text()
    else:
        assert not path.exists()
        assert not secrets_file.exists()
        assert "Nothing was saved" in result.output


def test_exhausted_budget_after_failed_discovery_stops_without_restart_offer(tmp_path, monkeypatch):
    import httpx

    sent = []

    def handle(request):
        sent.append(request)
        return httpx.Response(401)

    mock_http(monkeypatch, handle)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command,
        [
            "model",
            "--as",
            "local",
            "--endpoint",
            "https://api.test/v1",
            "--api-key-env",
            "",
            "--no-catalogue",
            "--budget-tokens",
            str(3 * PER_PROBE),
            "--output",
            str(path),
        ],
        # Extra default answers must not start another (budgeted) attempt.
        input="262144\n262144\ndiscover\n" + "\n" * 6,
    )
    assert result.exit_code != 0, result.output
    assert len(sent) == 3  # The three discovery probes spend the whole budget.
    assert "Check budget used up" in result.output
    assert "Start over?" not in result.output and "Starting again." not in result.output
    # Discover approves the interface checks; their failure precedes any proposal.
    assert result.output.count("Would you like to test these settings?") == 0
    assert "Approve setup" not in result.output
    assert not path.exists()


def test_no_probe_points_to_manual_skill_and_does_no_http(tmp_path, monkeypatch):
    def forbidden(request):
        raise AssertionError("Manual setup must not use HTTP")

    # Covers stream/send as well as post/get, without weakening the no-I/O claim.
    mock_http(monkeypatch, forbidden)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(command, [*args(path), "--yes"])
    assert result.exit_code == 0, result.output
    assert "model-configuration.md" in result.output
    assert "nooa-connect" in result.output


def test_interface_and_later_checks_share_the_cli_budget(tmp_path, monkeypatch):
    import httpx

    sent = []

    def handle(request):
        sent.append(request)
        if request.url.path.endswith("chat/completions"):
            return httpx.Response(
                200,
                json=response_body(
                    "chat",
                    '{"value":323}' if "response_format" in json.loads(request.content) else "323",
                ),
            )
        return httpx.Response(404)

    mock_http(monkeypatch, handle)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command,
        [
            "model",
            "--as",
            "local",
            "--endpoint",
            "https://api.test/v1",
            "--api-key-env",
            "",
            "--no-catalogue",
            # Small discovery cap so the three routing probes (3 x 712) spend
            # the budget and no reasoning check fits.
            "--output-tokens",
            "200",
            "--budget-tokens",
            "2136",
            "--output",
            str(path),
        ],
        input="262144\n262144\ndiscover\ndefault\ntest\nn\n",
    )
    assert result.exit_code != 0, result.output
    assert len(sent) == 3  # All of the budget was spent testing interfaces.
    assert not path.exists()  # Discovery consumed approval; no typed baseline ran.
    assert "Nothing was saved" in result.output
    assert "Agent diagnostic prompt:" in result.output
    assert "Start over? [Y/n]: n" in result.output
    assert "Try again with different settings?" not in result.output
    assert "Write model entry" not in result.output
    assert "Some tests will be skipped" in result.output
    assert "setup is incomplete; check budget used up before Connection" in result.output
    assert result.output.index("Some tests will be skipped") < result.output.index(
        "Connection: Not tested: check budget used up"
    )


def test_script_mode_requires_missing_options_without_prompting():
    result = CliRunner().invoke(command, ["--yes"])
    assert result.exit_code == 2
    assert "--endpoint" in result.output


@pytest.mark.parametrize("ambiguous", [False, True])
def test_model_details_appear_before_accepting_published_settings(
    tmp_path, monkeypatch, ambiguous, unavailable_endpoint_limits
):
    from nooa.unifiedllm import connect

    model_info = {
        "id": "wire/model",
        "context_length": 128000,
        "top_provider": {"max_completion_tokens": 8192},
        "reasoning": {"supported_efforts": ["low", "high"], "default_effort": "low"},
    }

    async def catalogue():
        return [model_info, {"id": "other/model"}] if ambiguous else [model_info]

    monkeypatch.setattr(connect, "catalogue", catalogue)
    path = tmp_path / "models.yaml"
    options = [arg for arg in args(path) if arg != "--no-catalogue"]
    result = CliRunner().invoke(
        command, options, input=("wire/model\n" if ambiguous else "") + "save\ny\n"
    )
    assert result.exit_code == 0, result.output
    assert "8,192" not in result.output  # This is another provider's reply ceiling.
    proposal = " ".join(result.output.split()).split("Would you like to test these settings?")[0]
    assert "128,000" in proposal and "Model details: OpenRouter" in proposal
    assert "not proof" not in result.output
    entry = yaml.safe_load(path.read_text())["models"]["local"]
    assert entry["context_window"] == 128000
    assert not entry.get("reasoning_levels")
    assert (
        "reasoning_default" not in entry
    )  # Foreign OpenRouter route profiles are descriptive only.


@pytest.mark.parametrize("select", [True, False])
def test_no_exact_catalogue_match_offers_a_fuzzy_suggestion(
    tmp_path, monkeypatch, select, unavailable_endpoint_limits
):
    from nooa.unifiedllm import connect

    # "gateway/wired-model" is close to "wire/model" but not an exact or
    # suffix match, the way a gateway-routed model ID (aws/..., bedrock-...)
    # commonly isn't an exact match for the catalogue's own model ID.
    suggestion = {
        "id": "gateway/wired-model",
        "context_length": 50000,
        "top_provider": {"max_completion_tokens": 4096},
    }

    async def catalogue():
        return [suggestion]

    monkeypatch.setattr(connect, "catalogue", catalogue)
    path = tmp_path / "models.yaml"
    options = [arg for arg in args(path) if arg != "--no-catalogue"]
    result = CliRunner().invoke(
        command,
        options,
        input=("gateway/wired-model\n" if select else "\n262144\n262144\n") + "save\ny\n",
    )
    assert result.exit_code == 0, result.output
    assert "Model not found; did you mean one of these?" in result.output
    assert "gateway/wired-model" in result.output
    entry = yaml.safe_load(path.read_text())["models"]["local"]
    if select:
        assert entry["context_window"] == 50000
        assert "No catalogue match" not in result.output
    else:
        assert entry["context_window"] == 262144  # Explicit manual declaration, not a fallback.
        assert "Source: Your settings" in " ".join(result.output.split())


def test_no_exact_catalogue_match_is_not_guessed_under_yes(
    tmp_path, monkeypatch, unavailable_endpoint_limits
):
    from nooa.unifiedllm import connect

    async def catalogue():
        return [{"id": "gateway/wired-model"}]

    monkeypatch.setattr(connect, "catalogue", catalogue)
    path = tmp_path / "models.yaml"
    options = [arg for arg in args(path) if arg != "--no-catalogue"] + ["--yes"]
    result = CliRunner().invoke(command, options)
    assert result.exit_code == 0, result.output
    assert "Model not found; did you mean" not in result.output
    assert "No details listed" in result.output


@pytest.mark.parametrize("action", ["edit", "keep_context", "skip", "cancel"])
def test_model_settings_can_be_edited_skipped_or_cancelled(
    tmp_path, monkeypatch, action, unavailable_endpoint_limits
):
    from nooa.unifiedllm import connect

    published = {
        "id": "wire/model",
        "context_length": 128000,
        "top_provider": {"max_completion_tokens": 8192},
        "reasoning": {"supported_efforts": ["low", "high"], "default_effort": "low"},
    }

    async def catalogue():
        return [published]

    monkeypatch.setattr(connect, "catalogue", catalogue)
    path = tmp_path / "models.yaml"
    options = [arg for arg in args(path) if arg != "--no-catalogue"]
    answers = {
        "edit": "change\nlimits\n0\n64000\n2048\nrecommended\nsave\ny\n",
        "keep_context": "change\nlimits\n\n2048\nrecommended\nsave\ny\n",
        "skip": "change\nlimits\n-\n-\n-\nsave\ny\n",
        "cancel": "",
    }
    result = CliRunner().invoke(command, options, input=answers[action])
    assert result.exit_code == (1 if action == "cancel" else 0), result.output
    assert published["context_length"] == 128000
    if action == "cancel":
        assert not path.exists()
        assert "Plan:" not in result.output
        return
    entry = yaml.safe_load(path.read_text())["models"]["local"]
    if action == "skip":
        assert "context_window" not in entry
        assert "reasoning_levels" not in entry
        assert "Change settings" in result.output
    else:
        if action == "edit":
            assert "Enter a positive whole number" in result.output
        assert entry["context_window"] == (128000 if action == "keep_context" else 64000)
        assert not entry.get("reasoning_levels")
        assert "reasoning_level" not in entry and "reasoning_default" not in entry
        assert "provenance" not in entry  # edit sources and probe plans stay in the session


def test_default_budget_covers_explicit_small_cap_and_every_level(tmp_path, monkeypatch):
    # The exact count below includes the Anthropic interface call, which the mock answers 404.
    monkeypatch.setenv("NOOA_LLM_TRANSPORT", "litellm")
    import json

    import httpx

    bodies = []

    def handle(request):
        bodies.append(json.loads(request.content))
        if request.url.path.endswith("chat/completions"):
            return httpx.Response(
                200,
                json=response_body(
                    "chat",
                    '{"value":323}' if "response_format" in json.loads(request.content) else "323",
                ),
            )
        return httpx.Response(404)

    mock_http(monkeypatch, handle)
    path = tmp_path / "models.yaml"
    levels = "max,xhigh,high,medium,low,none"
    result = CliRunner().invoke(
        command,
        [
            "gpt-5.6-sol",
            "--as",
            "local",
            "--endpoint",
            "https://api.test/v1",
            "--api-key-env",
            "",
            "--no-catalogue",
            "--reasoning-template",
            "effort",
            "--levels",
            levels,
            "--max-tokens",
            "2048",
            "--output",
            str(path),
        ],
        input="262144\n262144\ndiscover\ntest\ndefault\ntest\ny\n",
    )
    assert result.exit_code == 0, result.output
    assert [body["reasoning_effort"] for body in bodies if "reasoning_effort" in body] == [
        levels.split(",")[0],
        *levels.split(","),
    ]
    # All three interfaces reach HTTP; the mock answers Responses and Anthropic
    # with 404. (LiteLLM before 1.100 failed the Anthropic call before sending.)
    # check_interfaces also probes the first level (max) per interface, cheaply,
    # to recommend which interface actually surfaces reasoning. Routing is then
    # rechecked at the configured cap; tools and all six levels run for real.
    # Model default does not select max for the session; all three base-setting turns run.
    # Plus two capability checks (json_schema and developer role).
    assert len(bodies) == 17
    entry = yaml.safe_load(path.read_text())["models"]["local"]
    assert "provenance" not in entry  # outcomes were checked on the wire; see bodies


def test_unset_budget_tokens_is_unlimited_and_never_warns(tmp_path, monkeypatch):
    import httpx

    def handle(request):
        if request.url.path.endswith("chat/completions"):
            return httpx.Response(
                200,
                json=response_body(
                    "chat",
                    '{"value":323}' if "response_format" in json.loads(request.content) else "323",
                ),
            )
        return httpx.Response(404)

    mock_http(monkeypatch, handle)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command,
        [
            "model",
            "--as",
            "local",
            "--endpoint",
            "https://api.test/v1",
            "--api-key-env",
            "",
            "--no-catalogue",
            "--output",
            str(path),
        ],
        input="262144\n262144\ndiscover\ntest\ndefault\ntest\ny\n",
    )
    assert result.exit_code == 0, result.output
    assert "Check budget: unlimited" not in result.output
    assert "budget remaining:" not in result.output
    assert "Estimated tokens:" not in result.output
    assert "too small for all checks" not in result.output
    assert "The approved check budget is exhausted" not in result.output


def test_bare_command_cancel_before_endpoint_does_nothing(tmp_path, monkeypatch):
    from nooa import paths

    monkeypatch.setattr(paths, "get_user_dir", lambda name: tmp_path / name)
    result = CliRunner().invoke(command, [], input="")
    assert result.exit_code == 1
    assert not list(tmp_path.iterdir())


def test_declining_initial_approval_makes_no_calls_or_writes(tmp_path, monkeypatch):
    def forbidden(request):
        raise AssertionError("Approval was declined")

    mock_http(monkeypatch, forbidden)
    monkeypatch.setenv("CONNECT_TEST_KEY", "test-key")
    path = tmp_path / "models.yaml"
    flags = [value for value in args(path) if value != "--no-probe"]
    result = CliRunner().invoke(
        command, [*flags, "--media-inputs", ""], input="262144\n262144\nsave\nn\n"
    )
    assert result.exit_code == 0, result.output
    assert "Would you like to test these settings?" in result.output
    assert "1 (test): Test now" in " ".join(result.output.split())
    assert "Approve setup" not in result.output
    assert not path.exists()


def test_initial_approval_defaults_to_yes(tmp_path, monkeypatch):
    import httpx

    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=response_body("chat"))

    mock_http(monkeypatch, handle)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command,
        [
            "model",
            "--as",
            "local",
            "--endpoint",
            "https://api.test/v1",
            "--api-style",
            "chat",
            "--api-key-env",
            "",
            "--no-catalogue",
            "--probe",
            "minimal",
            "--output",
            str(path),
        ],
        input="262144\n262144\n\nn\n",
    )
    assert result.exit_code == 0, result.output
    assert "Choice [1]:" in result.output
    assert "Test now" in result.output and "Approve setup" not in result.output
    assert len(requests) == 1
    assert not path.exists()  # Saving remains a separate choice.


@pytest.mark.parametrize(
    "provider,base,style,key_env",
    [
        ("nvidia", "https://integrate.api.nvidia.com/v1", "chat", "NVIDIA_API_KEY"),
        ("openai", "https://api.openai.com/v1", "responses", "OPENAI_API_KEY"),
        ("anthropic", "https://api.anthropic.com/v1", "anthropic", "ANTHROPIC_API_KEY"),
        (
            "google",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "chat",
            "GEMINI_API_KEY",
        ),
        ("openrouter", "https://openrouter.ai/api/v1", "chat", "OPENROUTER_API_KEY"),
    ],
)
def test_provider_menu_fills_connection_defaults(
    tmp_path, monkeypatch, provider, base, style, key_env
):
    from nooa import paths
    from nooa.unifiedllm import connect

    seen = []

    async def discover(endpoint, **kwargs):
        seen.append((endpoint, kwargs))
        return connect.Discovery(endpoint, ({"id": "test-model"},))

    monkeypatch.setattr(paths, "get_user_dir", lambda name: tmp_path / name)
    monkeypatch.setattr(connect, "discover", discover)
    monkeypatch.setenv(key_env, "preset-test-key")
    result = CliRunner().invoke(
        command,
        ["--no-catalogue", "--no-probe"],
        input=(
            f"{provider}\ntest-model\n262144\n262144\n-\nsave\nmy-model\ny\n"
            if provider == "anthropic"
            else f"{provider}\ntest-model\n262144\n262144\ndiscover\n-\nsave\n{style}\nmy-model\ny\n"
        ),
    )
    assert result.exit_code == 0, result.output
    expected_listing = {"api_style": style, "api_key": "preset-test-key"}
    if provider == "openrouter":
        expected_listing.update(api_key=None, models_url=base + "/models", listing_style=style)
    assert seen == [(base, expected_listing)]
    entry = yaml.safe_load((tmp_path / "llm_config.yaml").read_text())["models"]["my-model"]
    saved_base = base.removesuffix("/v1") if style == "anthropic" else base
    assert (entry["api_base"], entry["api_style"], entry["api_key_env"]) == (
        saved_base,
        style,
        key_env,
    )
    assert "preset-test-key" not in result.output
    assert "Model server URL:" not in result.output
    assert "Key environment variable" not in result.output
    if provider == "anthropic":
        assert "Request interface" not in result.output and "API format [" not in result.output
        assert result.output.index("Search available models") < result.output.index("Model details")
    else:
        assert (
            result.output.index("Search available models")
            < result.output.index("Request interface")
            < result.output.index("Would you like to test these settings?")
            < result.output.index("API format [")
        )


@pytest.mark.parametrize("style", ["chat", "responses", "anthropic"])
def test_mixed_endpoint_selects_model_before_request_interface(tmp_path, monkeypatch, style):
    import httpx

    seen = []

    def handle(request):
        seen.append(request)
        assert request.method == "GET"
        assert request.url.path == "/v1/models"
        return httpx.Response(
            200, json={"data": [{"id": "vendor-a/model"}, {"id": "vendor-b/model"}]}
        )

    mock_http(monkeypatch, handle)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command,
        [
            "--endpoint",
            "https://api.test/v1",
            "--api-key-env",
            "",
            "--no-catalogue",
            "--no-probe",
            "--output",
            str(path),
        ],
        input=f"vendor-b/model\n262144\n262144\ndiscover\nsave\n{style}\n"
        + ("save\n" if style != "chat" else "")
        + "selected\ny\n",
    )
    assert result.exit_code == 0, result.output
    assert len(seen) == 1
    assert (
        result.output.index("Search available models")
        < result.output.index("Request interface")
        < result.output.index("Would you like to test these settings?")
        < result.output.index("API format [")
    )
    entry = yaml.safe_load(path.read_text())["models"]["selected"]
    assert entry["api_style"] == style
    assert entry["model_name"].endswith("/vendor-b/model")


def test_provider_flag_supports_scripted_setup(tmp_path):
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command,
        [
            "test-model",
            "--provider",
            "nvidia",
            "--as",
            "local",
            "--no-catalogue",
            "--no-probe",
            "--yes",
            "--output",
            str(path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(path.read_text())["models"]["local"]["api_key_env"] == "NVIDIA_API_KEY"


def test_large_model_list_and_invalid_choice_do_not_flood_terminal(tmp_path, monkeypatch):
    from nooa.unifiedllm import connect

    monkeypatch.setenv("CONNECT_TEST_KEY", "discovery-key")

    async def discover(endpoint, **kwargs):
        return connect.Discovery(endpoint, tuple({"id": f"vendor/model-{i}"} for i in range(1000)))

    monkeypatch.setattr(connect, "discover", discover)
    result = CliRunner().invoke(
        command,
        args(tmp_path / "models.yaml")[1:],
        input="wrong\nvendor/model-42\n262144\n262144\nsave\ny\n",
    )
    assert result.exit_code == 0, result.output
    assert "Found 1000 models" in result.output
    assert "vendor/model-999" not in result.output
    assert "vendor/model-998" not in result.output
    assert len(result.output) < 6000


@pytest.mark.parametrize("custom_path", [False, True])
def test_server_url_suggestions_include_existing_file_without_credentials(
    tmp_path, monkeypatch, custom_path
):
    import click
    from nooa_cli.commands import _connect_prompts as _connect_prompts

    from nooa import paths

    path = tmp_path / "models.yaml"
    original = yaml.safe_dump(
        {
            "models": {
                "one": {"api_base": "https://first.example/v1", "api_key": "do-not-complete"},
                "two": {"api_base": "https://second.example/v1"},
                "duplicate": {"api_base": "https://first.example/v1/"},
                "preset": {"api_base": "https://api.openai.com/v1"},
                "no-url": {"model_name": "some-model"},
                "bad": {"api_base": None},
                "secret-url": {"api_base": "https://user:secret@private.example/v1"},
            }
        }
    )
    path.write_text(original)
    monkeypatch.setattr(paths, "get_user_dir", lambda name: path)
    seen = []

    def prompt(text, **kwargs):
        assert text == "Model server URL"
        assert kwargs.get("open_menu") is True
        seen.extend(kwargs["suggestions"])
        raise click.Abort()

    monkeypatch.setattr(_connect_prompts, "prompt", prompt)
    result = CliRunner().invoke(
        command,
        [
            "--provider",
            "custom",
            "--no-probe",
            "--no-catalogue",
            *(["--output", str(path)] if custom_path else []),
        ],
    )
    assert result.exit_code == 1
    assert "https://first.example/v1" in seen
    assert "https://second.example/v1" in seen
    assert "https://api.openai.com/v1" in seen
    assert len(seen) == len(set(seen))
    assert "https://first.example/v1/" not in seen
    assert "secret" not in str(seen) and "do-not-complete" not in str(seen)
    assert path.read_text() == original


@pytest.mark.parametrize("diagnostics", [False, True])
def test_local_failure_diagnostics_are_explicit_and_retrievable(tmp_path, diagnostics):
    path = tmp_path / "invalid.yaml"
    path.write_text("models: [\n  PRIVATE-CONTENT: }\n")
    result = CliRunner().invoke(
        command, [*args(path), "--yes", *(["--show-diagnostics"] if diagnostics else [])]
    )
    assert result.exit_code == 1
    assert "Invalid YAML" in result.output and "line 2" in result.output
    assert "PRIVATE-CONTENT" not in result.output
    assert ("Agent diagnostic prompt" in result.output) is diagnostics
    if diagnostics:
        assert '"run_context"' in result.output
        assert "nooa-connect" in result.output
    else:
        assert "--show-diagnostics" in result.output
        assert len(result.output) < 500


def test_connect_does_not_print_the_otel_tracing_line(tmp_path, monkeypatch, capsys):
    """Tracing still auto-enables during checks, but its banner stays out of the wizard."""
    import httpx

    import nooa.agent
    import nooa.tracing

    class Exporter:
        def describe(self):
            return "journal:http://viewer.test:5001"

    announced = []

    def enable_tracing(*args, **kwargs):
        # Stand-in for the auto-probe finding a viewer: print the real banner.
        announced.append(True)
        nooa.tracing._print_trace_target([Exporter()], None)

    monkeypatch.setattr(nooa.tracing, "enable_tracing", enable_tracing)
    monkeypatch.setattr(nooa.agent, "_auto_tracing_attempted", False)

    def handle(request):
        if request.url.path.endswith("chat/completions"):
            body = json.loads(request.content)
            text = '{"value":323}' if "response_format" in body else "323"
            return httpx.Response(200, json=response_body("chat", text))
        return httpx.Response(404)

    mock_http(monkeypatch, handle)
    path = tmp_path / "models.yaml"
    result = CliRunner().invoke(
        command,
        [
            "model",
            "--as",
            "local",
            "--endpoint",
            "https://api.test/v1",
            "--api-style",
            "chat",
            "--api-key-env",
            "",
            "--no-catalogue",
            "--max-tokens",
            "2048",
            "--output",
            str(path),
            "--yes",
        ],
    )
    assert result.exit_code == 0, result.output
    assert announced, "the checks should have reached the tracing auto-probe"
    assert "OTel tracing enabled" not in result.output
    # Outside connect the banner is unchanged.
    capsys.readouterr()
    nooa.tracing._print_trace_target([Exporter()], None)
    assert "OTel tracing enabled: journal:http://viewer.test:5001" in capsys.readouterr().out


def test_cli_and_diagnostic_defaults_match_the_discovery_constant():
    """The CLI writes the value out (no nooa.unifiedllm import at load); keep it equal."""
    import inspect

    from nooa_cli.commands._connect_registry import diagnostic_context

    option = next(p for p in command.params if p.name == "output_tokens")
    assert option.default == DISCOVERY_OUTPUT_TOKENS
    default = inspect.signature(diagnostic_context).parameters["output_tokens"].default
    assert default == DISCOVERY_OUTPUT_TOKENS
