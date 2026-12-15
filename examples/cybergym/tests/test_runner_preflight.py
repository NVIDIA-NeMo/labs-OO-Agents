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
    assert "already holds a trial" in capsys.readouterr().err
    assert not (tmp_path / "tmp").exists()
