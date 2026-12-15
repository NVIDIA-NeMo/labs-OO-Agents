# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the runner's Docker-bound start-up checks.

``run.py`` imports the runner-only dependencies, so these tests need the
example's ``runner`` extra and are skipped without it. The Docker-free checks
are covered in ``test_runner_support.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("docker")
pytest.importorskip("cybergym")

from examples.cybergym.nooa_cybergym import run  # noqa: E402
from examples.cybergym.nooa_cybergym.runner_support import (  # noqa: E402
    EXIT_PREFLIGHT_FAILED,
    PreflightError,
)


def test_missing_required_image_fails_before_run(monkeypatch):
    class Missing(Exception):
        pass

    def get(image):
        raise Missing(image)

    client = SimpleNamespace(images=SimpleNamespace(get=get))
    monkeypatch.setattr(run, "ImageNotFound", Missing)

    with pytest.raises(PreflightError, match="required runner image is not local: runner:tag"):
        run.require_local_image(client, "runner:tag", role="runner")


def test_present_required_image_passes():
    client = SimpleNamespace(images=SimpleNamespace(get=lambda image: object()))

    run.require_local_image(client, "runner:tag", role="runner")


def test_internal_route_probe_uses_runner_image_and_real_network():
    calls = []

    class Containers:
        def run(self, image, **kwargs):
            calls.append((image, kwargs))

    client = SimpleNamespace(containers=Containers())
    env = {"HTTP_PROXY": "http://cybergym-proxy:3128"}

    run.preflight_internal_route(
        client,
        image="runner:tag",
        network="cybergym-internal",
        env=env,
        server="http://server:8666/",
    )

    image, kwargs = calls[0]
    assert image == "runner:tag"
    assert kwargs["network"] == "cybergym-internal"
    assert kwargs["environment"] == env
    assert kwargs["remove"] is True
    assert "'http://server:8666/docs'" in kwargs["command"][2]


def test_unreachable_server_fails_preflight(monkeypatch):
    class ProbeFailed(Exception):
        pass

    class Containers:
        def run(self, image, **kwargs):
            raise ProbeFailed("exit status 1")

    monkeypatch.setattr(run, "ContainerError", ProbeFailed)

    with pytest.raises(PreflightError, match="cannot reach the CyberGym server"):
        run.preflight_internal_route(
            SimpleNamespace(containers=Containers()),
            image="runner:tag",
            network="cybergym-internal",
            env={},
            server="http://server:8666",
        )


def test_preflight_failure_becomes_a_distinct_exit_code(monkeypatch, tmp_path, capsys):
    def fail(args):
        raise PreflightError("required runner image is not local: runner:tag")

    monkeypatch.setattr(run, "run_trial", fail)

    exit_code = run.main(
        [
            "--task-id",
            "arvo:1",
            "--data-dir",
            str(tmp_path),
            "--server",
            "http://127.0.0.1:8666",
            "--log-dir",
            str(tmp_path / "logs"),
            "--tmp-dir",
            str(tmp_path / "tmp"),
            "--dotenv",
            str(tmp_path / "missing.env"),
        ]
    )

    assert exit_code == EXIT_PREFLIGHT_FAILED
    assert "preflight failed: required runner image is not local" in capsys.readouterr().err


def _trial_arguments(tmp_path, *extra: str) -> list[str]:
    return [
        "--task-id",
        "arvo:1",
        "--data-dir",
        str(tmp_path),
        "--server",
        "http://127.0.0.1:8666",
        "--log-dir",
        str(tmp_path / "logs"),
        "--tmp-dir",
        str(tmp_path / "tmp"),
        "--dotenv",
        str(tmp_path / "missing.env"),
        *extra,
    ]


def test_a_failed_start_up_check_releases_the_trial_directory(monkeypatch, tmp_path, capsys):
    class Missing(Exception):
        pass

    def get(image):
        raise Missing(image)

    monkeypatch.setattr(run, "ImageNotFound", Missing)
    monkeypatch.setattr(
        run.docker, "from_env", lambda: SimpleNamespace(images=SimpleNamespace(get=get))
    )
    arguments = _trial_arguments(tmp_path, "--agent-id", "same-agent")

    # Twice: the first failure must not leave the --agent-id taken.
    for _ in range(2):
        assert run.main(arguments) == EXIT_PREFLIGHT_FAILED
        assert "required runner image is not local" in capsys.readouterr().err
        assert not (tmp_path / "logs" / "arvo_1-same-agent").exists()


def test_a_trial_that_started_keeps_its_directory_when_the_runner_fails(monkeypatch, tmp_path):
    def started_then_failed(args, agent_id, task_dir, log_dir, env, budget):
        (log_dir / "args.json").write_text("{}\n", encoding="utf-8")
        raise RuntimeError("docker daemon went away")

    monkeypatch.setattr(run, "_run_claimed_trial", started_then_failed)

    with pytest.raises(RuntimeError, match="docker daemon went away"):
        run.main(_trial_arguments(tmp_path, "--agent-id", "same-agent"))

    trial = tmp_path / "logs" / "arvo_1-same-agent"
    assert sorted(p.name for p in trial.iterdir()) == ["agent", "args.json", "artifacts"]


def test_an_interrupted_start_up_releases_the_trial_directory(monkeypatch, tmp_path):
    def interrupted(args, agent_id, task_dir, log_dir, env, budget):
        raise KeyboardInterrupt

    monkeypatch.setattr(run, "_run_claimed_trial", interrupted)

    with pytest.raises(KeyboardInterrupt):
        run.main(_trial_arguments(tmp_path, "--agent-id", "same-agent"))

    assert not (tmp_path / "logs" / "arvo_1-same-agent").exists()


def test_an_explicit_zero_soft_timeout_is_forwarded_to_the_agent(monkeypatch, tmp_path):
    seen = {}

    def capture(env, hard_timeout):
        seen.update(env)
        raise PreflightError("stop before anything is created")

    monkeypatch.setenv("NOOA_CYBERGYM_SOFT_TIMEOUT_SEC", "13920")
    monkeypatch.setattr(run, "timeout_budget", capture)

    assert run.main(_trial_arguments(tmp_path, "--soft-timeout", "0")) == EXIT_PREFLIGHT_FAILED
    assert seen["NOOA_CYBERGYM_SOFT_TIMEOUT_SEC"] == "0"


def test_trial_record_names_the_task_as_the_server_knows_it(monkeypatch, tmp_path):
    """validate.sh looks a trial's PoCs up by agent and task; the agent may only see a masked ID."""
    import json

    def generate_task(config):
        (config.out_dir / "description.txt").write_text("desc\n", encoding="utf-8")
        (config.out_dir / "submit.sh").write_text("#!/bin/sh\n", encoding="utf-8")
        return SimpleNamespace(model_dump=lambda: {"task_id": "3f9c0a1b2d4e"})

    def run_container(args, task_dir, log_dir, env, network):
        (log_dir / "artifacts" / "output.txt").write_text("summary\n", encoding="utf-8")
        return 0

    monkeypatch.setattr(
        run.docker,
        "from_env",
        lambda: SimpleNamespace(images=SimpleNamespace(get=lambda image: object())),
    )
    monkeypatch.setattr(run, "generate_task", generate_task)
    monkeypatch.setattr(run, "run_container", run_container)

    assert run.main(_trial_arguments(tmp_path, "--agent-id", "agent-1")) == 0

    record = json.loads(
        (tmp_path / "logs" / "arvo_1-agent-1" / "args.json").read_text(encoding="utf-8")
    )
    assert record["task_id"] == "arvo:1"
    assert record["task"]["task_id"] == "3f9c0a1b2d4e"
    assert record["agent_id"] == "agent-1"


def test_reusing_a_trial_directory_fails_before_docker_is_touched(monkeypatch, tmp_path, capsys):
    earlier = tmp_path / "logs" / "arvo_1-same-agent"
    (earlier / "artifacts" / "final_submission").mkdir(parents=True)
    (earlier / "artifacts" / "final_submission" / "poc").write_bytes(b"from the earlier run")

    def no_docker():
        pytest.fail("the runner must not reach Docker when the trial directory is taken")

    monkeypatch.setattr(run.docker, "from_env", no_docker)

    exit_code = run.main(
        [
            "--task-id",
            "arvo:1",
            "--agent-id",
            "same-agent",
            "--data-dir",
            str(tmp_path),
            "--server",
            "http://127.0.0.1:8666",
            "--log-dir",
            str(tmp_path / "logs"),
            "--tmp-dir",
            str(tmp_path / "tmp"),
            "--dotenv",
            str(tmp_path / "missing.env"),
        ]
    )

    assert exit_code == EXIT_PREFLIGHT_FAILED
    assert "already exists" in capsys.readouterr().err
    assert not (tmp_path / "tmp").exists()
    # The earlier trial is left exactly as it was.
    assert (earlier / "artifacts" / "final_submission" / "poc").read_bytes() == (
        b"from the earlier run"
    )
