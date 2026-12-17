# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from stat import S_IMODE
from subprocess import CompletedProcess
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from notebooks import notebook_embedding as embedding

KEY = "test-registry-secret"


@pytest.mark.parametrize("stopped_container", [False, True])
def test_start_uses_private_gpu_container_and_ephemeral_credentials(tmp_path, monkeypatch, stopped_container):
    commands = []
    private_paths = []

    def run(command, *, input, env, **kwargs):
        assert command[:3] == ["docker", "--host", "unix:///var/run/docker.sock"]
        assert all(KEY not in argument for argument in command)
        assert "NGC_API_KEY" not in env
        assert "DOCKER_CONTEXT" not in env
        args = command[3:]
        if args[:1] == ["--config"]:
            auth_config = Path(args[1]) / "config.json"
            assert json.loads(auth_config.read_text(encoding="utf-8")) == {"auths": {"nvcr.io": {}}}
            private_paths.append(auth_config)
            args = args[2:]
        commands.append(args)
        match args[:2]:
            case ["container", "ls"]:
                output = embedding.CONTAINER if stopped_container else ""
            case ["info", "--format"]:
                output = '{"path":"nvidia-container-runtime"}'
            case ["login", "nvcr.io"]:
                assert args[2:] == ["--username", "$oauthtoken", "--password-stdin"]
                assert input == f"{KEY}\n"
                output = "Login Succeeded"
            case ["image", "pull"]:
                assert args[2:] == [embedding.IMAGE]
                output = ""
            case ["image", "inspect"]:
                output = json.dumps({"Entrypoint": ["/opt/nim/start"], "Cmd": ["server"]})
            case ["container", "rm"]:
                assert stopped_container and args[2:] == ["stopped-container-id"]
                output = ""
            case ["run", "--detach"]:
                assert args[args.index("--publish") + 1] == "127.0.0.1:8000:8000"
                assert args[args.index("--gpus") + 1] == "all"
                assert "--runtime=nvidia" in args
                assert f"NIM_ENGINE_MODEL_NAME={embedding.CHECKPOINT}" in args
                assert "NIM_ENGINE_PRECISION=fp16" in args
                assert "NIM_ENGINE_MODEL_DOWNLOAD_PROVIDER=ngc" in args
                assert "NGC_API_KEY" not in args
                assert args[-2:] == ["/opt/nim/start", "server"]
                cache = tmp_path.resolve() / "data/notebook-nim/nemotron-3.5-embed-1b-bf16"
                assert f"{cache / 'cache'}:/opt/cache" in args
                assert f"{cache / 'weights'}:/model" in args
                mount = args[args.index("--mount") + 1].split(",")
                source = Path(mount[1].removeprefix("source="))
                assert mount[2:] == ["target=/run/secrets/officeqa-ngc", "readonly"]
                assert S_IMODE(source.stat().st_mode) == 0o600
                assert source.read_text(encoding="utf-8") == f"{KEY}\n"
                private_paths.append(source)
                output = "new-container-id"
            case ["container", "inspect"]:
                if args[-1] == embedding.CONTAINER:
                    assert stopped_container
                    output = "\n".join(
                        json.dumps(value)
                        for value in (
                            str(tmp_path.resolve()),
                            embedding.IMAGE,
                            {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8000"}]},
                            "stopped-container-id",
                            False,
                        )
                    )
                else:
                    assert args[-1] == "new-container-id"
                    output = "true"
            case _:
                pytest.fail(f"Unexpected Docker invocation: {args}")
        return CompletedProcess(command, 0, stdout=output, stderr="")

    models = [{"id": embedding.CHECKPOINT.lower()}]
    urls = []

    def get(url, *, timeout, trust_env):
        assert timeout == 5 and trust_env is False
        urls.append(url)
        payload = {"ready": True} if url.endswith("/health/ready") else {"data": models}
        return httpx.Response(200, json=payload, request=httpx.Request("GET", url))

    monkeypatch.setenv("NGC_API_KEY", KEY)
    monkeypatch.setenv("DOCKER_CONTEXT", "remote-context")
    monkeypatch.setattr(embedding.subprocess, "run", run)
    monkeypatch.setattr(embedding.httpx, "get", get)
    provider = Mock(return_value=KEY)

    assert embedding.start_local_embedding(tmp_path, get_ngc_key=provider) == models[0]["id"]
    provider.assert_called_once_with()
    assert urls == [f"{embedding.LOCAL_EMBEDDING_URL}/health/ready", f"{embedding.LOCAL_EMBEDDING_URL}/models"]
    assert len(private_paths) == 3 and not any(path.exists() for path in private_paths)
    assert [args[:2] for args in commands if args[:2] in (["container", "rm"], ["run", "--detach"])] == (
        [["container", "rm"], ["run", "--detach"]] if stopped_container else [["run", "--detach"]]
    )


@pytest.mark.parametrize("compatible", [True, False])
def test_existing_container_reused_only_if_same_checkout_and_loopback(tmp_path, monkeypatch, compatible):
    binding = "127.0.0.1" if compatible else "0.0.0.0"
    inspect = "\n".join(
        json.dumps(value)
        for value in (
            str(tmp_path.resolve()),
            embedding.IMAGE,
            {"8000/tcp": [{"HostIp": binding, "HostPort": "8000"}]},
            "existing-container-id",
            True,
        )
    )
    docker = Mock(side_effect=[embedding.CONTAINER, inspect])
    ready = Mock(return_value=embedding.CHECKPOINT)
    provider = Mock()
    monkeypatch.setattr(embedding, "_docker", docker)
    monkeypatch.setattr(embedding, "_wait_for_model", ready)

    if compatible:
        assert embedding.start_local_embedding(tmp_path, get_ngc_key=provider) == embedding.CHECKPOINT
        ready.assert_called_once_with("existing-container-id")
    else:
        with pytest.raises(embedding.EmbeddingSetupError, match="different deployment"):
            embedding.start_local_embedding(tmp_path, get_ngc_key=provider)
        ready.assert_not_called()
    assert [call.args[:2] for call in docker.call_args_list] == [("container", "ls"), ("container", "inspect")]
    provider.assert_not_called()


def test_missing_nvidia_runtime_fails_before_collecting_ngc_key(tmp_path, monkeypatch):
    monkeypatch.setattr(embedding, "_docker", Mock(side_effect=["", "null"]))
    provider = Mock()

    with pytest.raises(embedding.EmbeddingSetupError, match="NVIDIA Container Toolkit"):
        embedding.start_local_embedding(tmp_path, get_ngc_key=provider)

    provider.assert_not_called()


def test_login_failure_does_not_report_credentials(tmp_path, monkeypatch):
    def run(command, **kwargs):
        args = command[3:]
        if args[:1] == ["--config"]:
            return CompletedProcess(command, 1, stdout=KEY, stderr=KEY)
        return CompletedProcess(command, 0, stdout="" if args[0] == "container" else "runtime", stderr="")

    monkeypatch.setattr(embedding.subprocess, "run", run)
    with pytest.raises(embedding.EmbeddingSetupError, match="NGC login failed") as error:
        embedding.start_local_embedding(tmp_path, get_ngc_key=lambda: KEY)
    assert KEY not in str(error.value)


def test_health_timeout_and_wrong_served_model(monkeypatch):
    monkeypatch.setattr(embedding, "_docker", Mock(return_value="true"))
    clock = SimpleNamespace(monotonic=Mock(side_effect=[0, 1, embedding.READY_TIMEOUT]), sleep=Mock())
    monkeypatch.setattr(embedding, "time", clock)
    url = f"{embedding.LOCAL_EMBEDDING_URL}/health/ready"
    response = httpx.Response(503, request=httpx.Request("GET", url))
    get = Mock(return_value=response)
    monkeypatch.setattr(embedding.httpx, "get", get)

    with pytest.raises(embedding.EmbeddingSetupError, match="did not become ready"):
        embedding._wait_for_model("container-id")

    clock.monotonic.side_effect = None
    clock.monotonic.return_value = 0
    get.side_effect = [
        httpx.Response(200, json={"ready": True}, request=httpx.Request("GET", url)),
        httpx.Response(
            200,
            json={"data": [{"id": "nvidia/Nemotron-3.5-Embed-1B-NVFP4"}]},
            request=httpx.Request("GET", f"{embedding.LOCAL_EMBEDDING_URL}/models"),
        ),
    ]
    with pytest.raises(embedding.EmbeddingSetupError, match="must serve .*-BF16"):
        embedding._wait_for_model("container-id")
