# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Start the notebook's private NVIDIA embedding NIM on a GPU VM."""

import json
import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import httpx

LOCAL_EMBEDDING_URL = "http://127.0.0.1:8000/v1"
IMAGE = "nvcr.io/nim/nvidia/nemotron-embed:2.5"
CHECKPOINT = "nvidia/Nemotron-3.5-Embed-1B-BF16"
CONTAINER = "officeqa-notebook-embedding"
OWNER_LABEL = "com.nvidia.nooa.officeqa.embedding-v1"
PORT = "127.0.0.1:8000:8000"
READY_TIMEOUT = 900
GPU_GUIDANCE = "Use a Brev GPU VM with Docker and the NVIDIA Container Toolkit."
STARTUP_GUIDANCE = f"Inspect Docker logs for {CONTAINER} on the VM, then retry the notebook cell."


class EmbeddingSetupError(RuntimeError):
    """The notebook could not start or validate its local embedding endpoint."""


def _docker(*args: str, error: str, timeout: int = 30, config: Path | None = None, stdin: str | None = None) -> str:
    command = ["docker", "--host", "unix:///var/run/docker.sock"]
    if config is not None:
        command.extend(("--config", str(config)))
    env = os.environ.copy()
    env.pop("DOCKER_CONTEXT", None)
    env.pop("NGC_API_KEY", None)
    try:
        result = subprocess.run(
            [*command, *args], input=stdin, capture_output=True, text=True, timeout=timeout, env=env, check=False
        )
    except FileNotFoundError:
        raise EmbeddingSetupError(f"Docker is unavailable. {GPU_GUIDANCE}") from None
    except subprocess.TimeoutExpired:
        raise EmbeddingSetupError(f"Docker timed out. {error}") from None
    except OSError:
        raise EmbeddingSetupError(error) from None
    if result.returncode:
        raise EmbeddingSetupError(error)
    return result.stdout.strip()


def _existing_container(root: Path) -> tuple[str, bool] | None:
    inspect_error = f"Cannot access local Docker. Start Docker and check your access to its socket. {GPU_GUIDANCE}"
    names = _docker(
        "container", "ls", "--all", "--filter", f"name={CONTAINER}", "--format", "{{.Names}}", error=inspect_error
    )
    if CONTAINER not in names.splitlines():
        return None
    fields = (
        f'{{{{json (index .Config.Labels "{OWNER_LABEL}")}}}}',
        "{{json .Config.Image}}",
        "{{json .HostConfig.PortBindings}}",
        "{{json .Id}}",
        "{{json .State.Running}}",
    )
    details = _docker("container", "inspect", "--format", "\n".join(fields), CONTAINER, error=inspect_error)
    try:
        owner, image, ports, container_id, running = (json.loads(value) for value in details.splitlines())
    except ValueError:
        raise EmbeddingSetupError(f"Could not verify Docker container {CONTAINER}.") from None
    if (owner, image, ports) != (str(root), IMAGE, {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8000"}]}):
        raise EmbeddingSetupError(
            f"Docker container {CONTAINER} belongs to a different deployment. Free the name and port 8000 before retrying."
        )
    return container_id, running


def _wait_for_model(container_id: str) -> str:
    deadline = time.monotonic() + READY_TIMEOUT
    while time.monotonic() < deadline:
        running = _docker(
            "container",
            "inspect",
            "--format",
            "{{.State.Running}}",
            container_id,
            error=f"Cannot check the local embedding container. {STARTUP_GUIDANCE}",
        )
        if running != "true":
            raise EmbeddingSetupError(f"The embedding container exited during startup. {STARTUP_GUIDANCE}")
        try:
            options = {"timeout": 5, "trust_env": False}
            health = httpx.get(f"{LOCAL_EMBEDDING_URL}/health/ready", **options)
            health.raise_for_status()
            if health.json().get("ready") is True:
                models = httpx.get(f"{LOCAL_EMBEDDING_URL}/models", **options)
                models.raise_for_status()
                for model in models.json()["data"]:
                    if isinstance(model_id := model.get("id"), str) and model_id.casefold() == CHECKPOINT.casefold():
                        return model_id
                raise EmbeddingSetupError(f"The local embedding NIM must serve {CHECKPOINT}. {STARTUP_GUIDANCE}")
        except (httpx.HTTPError, ValueError, KeyError, AttributeError, TypeError):
            pass
        time.sleep(5)
    raise EmbeddingSetupError(
        f"The local embedding endpoint did not become ready within 15 minutes. {STARTUP_GUIDANCE}"
    )


def start_local_embedding(root: Path, *, get_ngc_key: Callable[[], str]) -> str:
    """Start or reuse the example's loopback-only NIM and return the served BF16 model ID."""
    from nooa._platform import require_posix

    require_posix("OfficeQA local embedding setup")
    root = root.resolve()
    existing = _existing_container(root)
    if existing and existing[1]:
        return _wait_for_model(existing[0])
    runtimes = _docker(
        "info",
        "--format",
        '{{json (index .Runtimes "nvidia")}}',
        error=f"Cannot check the NVIDIA Docker runtime. {GPU_GUIDANCE}",
    )
    if runtimes in ("", "null", "<no value>"):
        raise EmbeddingSetupError(f"Docker's NVIDIA runtime is unavailable. {GPU_GUIDANCE}")
    key = get_ngc_key().strip()
    if not key or "\n" in key or "\r" in key:
        raise EmbeddingSetupError("Enter an NGC API key with access to NVIDIA NIM, then retry.")
    model_data = root / "data/notebook-nim/nemotron-3.5-embed-1b-bf16"
    cache, weights = model_data / "cache", model_data / "weights"
    cache.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="officeqa-nim-") as temporary:
        private = Path(temporary)
        docker_config = private / "docker"
        docker_config.mkdir()
        # A registry entry keeps Docker from discovering a system-wide credential helper.
        (docker_config / "config.json").write_text('{"auths":{"nvcr.io":{}}}', encoding="utf-8")
        _docker(
            "login",
            "nvcr.io",
            "--username",
            "$oauthtoken",
            "--password-stdin",
            config=docker_config,
            stdin=f"{key}\n",
            error="NGC login failed. Check that the API key can pull NVIDIA NIM images.",
        )
        print("Downloading the embedding NIM image from NVIDIA NGC…", flush=True)
        _docker(
            "image",
            "pull",
            IMAGE,
            config=docker_config,
            timeout=900,
            error="Could not pull the embedding NIM image. Check NGC access and available VM disk space.",
        )
        image_config = _docker(
            "image", "inspect", "--format", "{{json .Config}}", IMAGE, error="Cannot inspect the downloaded NIM image."
        )
        try:
            config = json.loads(image_config)
            launch = [*(config.get("Entrypoint") or []), *(config.get("Cmd") or [])]
        except (ValueError, AttributeError):
            launch = []
        if not launch:
            raise EmbeddingSetupError("The downloaded NIM image has no startup command.")
        key_file = private / "ngc-key"
        key_file.write_text(f"{key}\n", encoding="utf-8")
        key_file.chmod(0o600)
        # Read the key inside the container so Docker does not persist it in Config.Env.
        secret = "/run/secrets/officeqa-ngc"
        entrypoint = f'IFS= read -r NGC_API_KEY < {secret} && export NGC_API_KEY && exec "$@"'
        if existing:
            _docker(
                "container",
                "rm",
                existing[0],
                error=f"Cannot replace the stopped notebook container. {STARTUP_GUIDANCE}",
            )
        container_id = _docker(
            "run",
            "--detach",
            "--name",
            CONTAINER,
            "--label",
            f"{OWNER_LABEL}={root}",
            "--runtime=nvidia",
            "--gpus",
            "all",
            "--shm-size=16GB",
            "--user",
            str(os.getuid()),
            "--publish",
            PORT,
            "--env",
            f"NIM_ENGINE_MODEL_NAME={CHECKPOINT}",
            "--env",
            "NIM_ENGINE_PRECISION=fp16",
            "--env",
            "NIM_ENGINE_MODEL_DOWNLOAD_PROVIDER=ngc",
            "--volume",
            f"{cache}:/opt/cache",
            "--volume",
            f"{weights}:/model",
            "--mount",
            f"type=bind,source={key_file},target={secret},readonly",
            "--entrypoint",
            "/bin/sh",
            IMAGE,
            "-c",
            entrypoint,
            CONTAINER,
            *launch,
            error=f"Could not start the embedding NIM. Confirm port 8000 is free. {GPU_GUIDANCE}",
        )
        print("Waiting for the embedding NIM to load its model…", flush=True)
        return _wait_for_model(container_id)
