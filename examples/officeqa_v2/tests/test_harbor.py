# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The evaluation with Harbor: a task holds the benchmark's instruction, and only its tests the reference answer, which
its verifier scores with the official scorer; the job mounts only what the agent reads; and the agent runs a config on
the instruction, in the container, writing the answer where the verifier reads it."""

import asyncio
import hashlib
import importlib.util
import json
import os
import shlex
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from conftest import load_script
from harbor.models.job.config import JobConfig
from harbor.models.task.config import TaskConfig

import nooa_officeqa
from nooa_officeqa.agent import REQUEST_MISSES, OfficeQAResult
from nooa_officeqa.harbor import run
from nooa_officeqa.harbor.agent import OfficeQAHarborAgent

FILES = {"requirements.txt": "nooa==0.0.12\n", "embedding.json": "{}"}
CONFIG = """
agent: OfficeQAAgent
concurrency: 2
model: ${TEST_MODEL}
api_base: http://llm.test/v1
reasoning_effort: xhigh
max_tokens: 1000
"""
# sha256 of reward.py below its six-line header: Databricks' reward.py at revision 7b9a3c15
OFFICIAL_REWARD_SHA256 = "0d91698c87df6d889339aac36f63ae0966607f169890b0bf8b472b26bfe8138f"


class FourAgent:
    """Instead of the agent: the answer 4."""

    def __init__(self, llm, corpus, index) -> None:
        pass

    async def answer(self, instruction: str) -> OfficeQAResult:
        return OfficeQAResult(rationale="two plus two", final_answer="4")


@pytest.fixture
def write_harbor_tasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    module = load_script("write_harbor_tasks")
    (tmp_path / "data/corpus").mkdir(parents=True)
    (tmp_path / "data/index").mkdir(parents=True)
    monkeypatch.setattr(module, "DATA", tmp_path / "data")
    monkeypatch.setattr(module, "TASKS", tmp_path / "datasets/officeqa-pro-v2")
    return module


def test_the_config_takes_names_from_the_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    monkeypatch.setenv("TEST_MODEL", "openai/test")
    config = run.load_config(path)
    assert (config.model, config.concurrency, config.agent) == ("openai/test", 2, "OfficeQAAgent")
    monkeypatch.delenv("TEST_MODEL")
    with pytest.raises(ValueError, match="TEST_MODEL"):
        run.load_config(path)


def test_the_instruction_holds_the_guidance_the_question_and_the_answer_format(write_harbor_tasks) -> None:
    text = write_harbor_tasks.instruction("What is two plus two?")
    assert text.startswith("You are an agent that is an expert")
    assert "documents located in /workspace/corpus/ and use file-system search" in text
    assert text.endswith(f"\n\nWhat is two plus two?\n\n{write_harbor_tasks.OUTPUT_CONTRACT}\n")


def test_a_task_holds_the_instruction_and_only_its_tests_the_reference_answer(write_harbor_tasks) -> None:
    task = write_harbor_tasks.write_task("1", "Name the state.", "Ohio", FILES)
    assert (task / "instruction.md").read_text(encoding="utf-8") == write_harbor_tasks.instruction("Name the state.")
    assert json.loads((task / "tests/answer.json").read_text(encoding="utf-8")) == {"uid": "1", "answer": "Ohio"}
    outside_tests = [
        path
        for path in task.rglob("*")
        if path.is_file() and path.parent.name != "tests" and "official" not in path.parts
    ]
    assert not any("Ohio" in path.read_text(encoding="utf-8") for path in outside_tests)
    config = TaskConfig.model_validate(tomllib.loads((task / "task.toml").read_text(encoding="utf-8")))
    assert config.task.name == "officeqa/officeqa-pro-v2-1" and config.agent.timeout_sec == 1200
    dockerfile = (task / "environment/Dockerfile").read_text(encoding="utf-8")
    assert "&& uv pip sync" in dockerfile and "SOURCE_DATE_EPOCH" not in dockerfile
    assert (task / "environment/requirements.txt").read_text(encoding="utf-8") == FILES["requirements.txt"]


def test_the_vendored_scorer_is_the_official_one() -> None:
    lines = (Path(nooa_officeqa.__file__).parent / "official/reward.py").read_bytes().splitlines(keepends=True)
    assert hashlib.sha256(b"".join(lines[6:])).hexdigest() == OFFICIAL_REWARD_SHA256


def test_the_verifier_scores_the_answer_with_the_official_scorer(write_harbor_tasks, tmp_path: Path) -> None:
    task = write_harbor_tasks.write_task("1", "Name the state.", "Ohio", FILES)
    spec = importlib.util.spec_from_file_location("verify", task / "tests/verify.py")
    verify = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verify)
    answer = tmp_path / "answer.txt"
    assert verify.reward(answer) == 0.0  # no answer
    answer.write_text("Ohio", encoding="utf-8")
    assert verify.reward(answer) == 1.0
    answer.write_text("Texas", encoding="utf-8")
    assert verify.reward(answer) == 0.0


def test_the_job_mounts_only_what_the_agent_reads(write_harbor_tasks) -> None:
    names = ["officeqa-pro-v2-5", "officeqa-pro-v2-7"]
    config = Path("configs/custom #1.yaml")
    job = JobConfig.model_validate(yaml.safe_load(write_harbor_tasks.job(config, 8, names)))
    example = write_harbor_tasks.EXAMPLE
    assert [(mount["source"], mount["target"]) for mount in job.environment.mounts] == [
        (f"{example}/nooa_officeqa", "/opt/officeqa/nooa_officeqa"),
        (f"{example}/configs", "/opt/officeqa/configs"),
        (f"{example}/data/corpus", "/workspace/corpus"),
        (f"{example}/data/index", "/workspace/index"),
    ]
    assert all(mount["read_only"] for mount in job.environment.mounts)
    [agent] = job.agents
    assert agent.kwargs == {"agent_config": str(config)} and job.n_concurrent_trials == 8
    assert agent.env["OPENAI_API_KEY"] == "${OPENAI_API_KEY}"  # Harbor's to fill in, from the environment
    assert "HF_TOKEN" not in agent.env
    assert job.retry.max_retries == 3 and "AgentTimeoutError" in job.retry.exclude_exceptions
    assert job.datasets[0].task_names == names


def test_full_job_selects_only_the_tasks_it_wrote(write_harbor_tasks, tmp_path, monkeypatch) -> None:
    script = write_harbor_tasks
    rows = [{"uid": str(i), "question": "Q", "answer": "A"} for i in range(90)]
    monkeypatch.setattr(script, "download_dataset_file", lambda: rows)
    monkeypatch.setattr(script, "load_config", lambda path: SimpleNamespace(concurrency=8))
    monkeypatch.setattr(script, "environment_files", lambda: FILES)
    monkeypatch.setattr(script, "write_task", lambda uid, *args: script.TASKS / f"officeqa-pro-v2-{uid}")
    job_file = tmp_path / "job.yaml"
    script.write(script.EXAMPLE / "configs/officeqa_agent.yaml", job_file=job_file)
    job = JobConfig.model_validate(yaml.safe_load(job_file.read_text(encoding="utf-8")))
    assert job.datasets[0].task_names == [f"officeqa-pro-v2-{i}" for i in range(90)]


def test_the_image_gets_the_embedding_settings_without_the_key_or_host_url(write_harbor_tasks, monkeypatch) -> None:
    monkeypatch.setenv("EMBEDDING_API_KEY", "secret-key")
    monkeypatch.setattr(write_harbor_tasks.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="x==1\n"))
    files = write_harbor_tasks.environment_files()
    embedding = json.loads(files["embedding.json"])
    assert files["requirements.txt"] == "x==1\n" and "secret-key" not in files["embedding.json"]
    assert "api_key" not in embedding and os.environ["EMBEDDING_BASE_URL"] not in files["embedding.json"]
    assert embedding["embedding_endpoint"] == "https://placeholder.invalid"


def test_tasks_require_configs_and_built_data(write_harbor_tasks, tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(ValueError, match="configs/"):
        write_harbor_tasks.write(tmp_path / "officeqa_agent.yaml")
    monkeypatch.setattr(write_harbor_tasks, "DATA", tmp_path / "missing-data")
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        write_harbor_tasks.write(write_harbor_tasks.EXAMPLE / "configs/officeqa_agent.yaml")


@pytest.mark.parametrize("client_type", ["completion", "responses"])
@pytest.mark.parametrize("effort", [None, "xhigh"])
def test_llm_client_keeps_output_budget_and_optional_reasoning(client_type, effort, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-officeqa-key")
    client = run.llm_client(
        run.Config(
            agent="OfficeQAAgent",
            concurrency=1,
            model="openai/test",
            api_base="http://llm.test/v1",
            max_tokens=500,
            client_type=client_type,
            reasoning_effort=effort,
        )
    )
    if run.load_llm is None:
        assert client.config["max_output_tokens" if client_type == "responses" else "max_tokens"] == 500
        assert client.config.get("reasoning" if client_type == "responses" else "reasoning_effort") == (
            {"effort": effort} if effort and client_type == "responses" else effort
        )
        asyncio.run(client.aclose())
        return
    assert client._adapter.settings.max_output_tokens == 500
    assert client._adapter.settings.reasoning_level == effort
    assert client.model == "openai/test"
    assert client._adapter.settings.api_base == "http://llm.test/v1"
    if effort:
        assert effort in client.capabilities.reasoning_levels
    asyncio.run(run.close_llm_connections())


def test_the_harbor_agent_runs_the_config_on_the_instruction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harbor_agent = OfficeQAHarborAgent(tmp_path, agent_config="configs/officeqa_agent_rules.yaml")
    commands = []

    async def exec_as_agent(environment, command, env=None, cwd=None, timeout_sec=None):
        commands.append(command)

    monkeypatch.setattr(harbor_agent, "exec_as_agent", exec_as_agent)
    asyncio.run(harbor_agent.run("What's two plus two?", environment=None, context=None))
    assert [shlex.split(command) for command in commands] == [
        [
            "PYTHONPATH=/opt/officeqa",
            "/opt/officeqa-venv/bin/python",
            "-m",
            "nooa_officeqa.harbor.run",
            "/opt/officeqa/configs/officeqa_agent_rules.yaml",
            "What's two plus two?",
        ]
    ]


@pytest.fixture
def in_container(tmp_path: Path, index, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The runner's paths in tmp_path, with conftest.py's corpus and index, and a config file there."""
    for name, path in {"CORPUS": "data/corpus", "INDEX": "data/index", "ANSWER": "answer.txt", "LOGS": "."}.items():
        monkeypatch.setattr(run, name, tmp_path / path)
    monkeypatch.setattr(run, "enable_tracing", lambda exporters: None)
    monkeypatch.setattr(REQUEST_MISSES, "handlers", [])
    config = tmp_path / "config.yaml"
    config.write_text(
        "agent: OfficeQAAgent\nconcurrency: 1\nmodel: openai/test\napi_base: http://llm.test/v1\n"
        "reasoning_effort: xhigh\nmax_tokens: 1000\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["run.py", str(config), "What is two plus two?"])
    return tmp_path


def test_the_runner_writes_the_answer_for_the_verifier_and_the_logs(in_container: Path, monkeypatch) -> None:
    monkeypatch.setitem(run.AGENTS, "OfficeQAAgent", FourAgent)
    run.main()
    assert (in_container / "answer.txt").read_text(encoding="utf-8") == "4"
    assert json.loads((in_container / "answer.json").read_text(encoding="utf-8")) == {
        "rationale": "two plus two",
        "final_answer": "4",
    }


def test_the_runner_fails_the_trial_when_a_request_got_no_response(in_container: Path, monkeypatch) -> None:
    class MissingAgent(FourAgent):
        async def answer(self, instruction: str) -> OfficeQAResult:
            REQUEST_MISSES.warning("embedding request failed")
            return await super().answer(instruction)

    monkeypatch.setitem(run.AGENTS, "OfficeQAAgent", MissingAgent)
    with pytest.raises(SystemExit, match="1 of the agent's requests got no response"):
        run.main()
    assert json.loads((in_container / "answer.json").read_text(encoding="utf-8"))["final_answer"] == "4"
    assert not (in_container / "answer.txt").exists()  # nothing for the verifier to score
