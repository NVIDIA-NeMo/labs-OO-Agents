# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Harbor adapter for the NOOA BenchAgent.

Registers NOOA as a Harbor "installed agent" for the open-source Harbor
benchmark harness (https://github.com/harbor-framework/harbor). Harbor calls
:meth:`install` once inside each trial container (clone the repo, create a
venv, install the ``nooa-bench`` package), then :meth:`run` invokes the
``nemo-harbor`` CLI; per-task token usage is read back from ``result.json``.

Usage — reference this file via ``import_path`` in your Harbor config
(see ``harbor_minimal.yaml`` next to this file)::

    PYTHONPATH=examples/benchmarks harbor run --config examples/benchmarks/harbor_minimal.yaml

Model: Harbor's ``model_name`` is a model alias from the NOOA model config
(``nemo-harbor --model``). The trial container has no model config of its
own, so give the alias's entry as the ``model_config`` kwarg (``adapter``,
``model``, ``base_url``, ``api_key_env``, ``capabilities``, ...; the keys of
a ``model_config.yaml`` entry): the adapter writes it into the container as
a one-model config file and points ``NOOA_MODEL_CONFIG`` at it. Without
``model_config`` the alias must already be configured in the container.

Credentials: set ``NVIDIA_INFERENCE_API_KEY`` (inference.nvidia.com gateway)
or ``NVIDIA_API_KEY`` (public NIM endpoint) on the host — it is forwarded
into the agent process; the entry's ``api_key_env`` names the one it uses.
The key is also exposed as ``OPENAI_API_KEY``, the default ``api_key_env``
of the OpenAI-compatible adapters. To use another provider directly, add
its key to ``FORWARDED_ENV_VARS`` below.

Note: the container needs network access during :meth:`install` (git clone +
dependency download). For air-gapped task containers, pre-stage the repo and
wheels yourself.
"""

from __future__ import annotations

import json
import os
import shlex

from harbor.agents.installed.base import BaseInstalledAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

REPO_DIR = "/installed-agent/nooa"
VENV = "/opt/nooa-venv"
# The one-model config file written from the ``model_config`` kwarg (by the agent
# user, so in a directory it can write).
MODEL_CONFIG = "/tmp/nooa_model_config.yaml"

# Credentials forwarded from the host into the agent process. The NVIDIA
# inference endpoints are public; add other provider keys here if needed.
FORWARDED_ENV_VARS = (
    "NVIDIA_INFERENCE_API_KEY",  # inference.nvidia.com gateway
    "NVIDIA_API_KEY",  # public NIM endpoint
)


def model_config_text(alias: str | None, entry: dict) -> str:
    """A one-model config file (``models: {alias: entry}``) as text; JSON is valid YAML."""
    if not alias:
        raise ValueError("model_config needs Harbor's model_name: the alias the entry configures")
    if not isinstance(entry, dict) or "adapter" not in entry:
        raise ValueError("model_config must be a model config entry with an adapter: key")
    return json.dumps({"models": {alias: entry}})


class NooaBenchAgent(BaseInstalledAgent):
    """Runs the NOOA BenchAgent (``packages/nooa-bench``) under Harbor.

    YAML kwargs:
        git_url:    clone URL of the NOOA repo (or env ``NOOA_GIT_URL``)
        git_ref:    optional branch/tag/full commit SHA (or env ``NOOA_GIT_REF``)
        agent_type: registry key passed to ``nemo-harbor`` (default ``bench``)
        model_config:  optional model config entry for the ``model_name`` alias,
                    written into the container (see the module docstring)
        api_base:   optional endpoint override for the alias's entry
    """

    def __init__(
        self,
        logs_dir,
        git_url: str | None = None,
        git_ref: str | None = None,
        agent_type: str = "bench",
        model_config: dict | None = None,
        api_base: str | None = None,
        enable_atif: bool = False,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(logs_dir, *args, **kwargs)
        self._git_url = git_url or os.environ.get("NOOA_GIT_URL")
        if not self._git_url:
            raise ValueError(
                "NOOA repo URL required: pass the git_url kwarg in the Harbor "
                "YAML or set the NOOA_GIT_URL environment variable."
            )
        self._git_ref = git_ref or os.environ.get("NOOA_GIT_REF")
        self._agent_type = agent_type
        self._model_config = model_config
        self._api_base = api_base
        self._enable_atif = enable_atif

    @staticmethod
    def name() -> str:
        return "nooa-bench"

    async def install(self, environment: BaseEnvironment) -> None:
        """Clone the repo and install core, cli, atom and bench into a fresh venv."""
        url = shlex.quote(self._git_url)
        if self._git_ref:
            # `git clone --branch` rejects commit SHAs; fetching the ref and
            # checking out FETCH_HEAD handles branches, tags, and full SHAs alike.
            clone = (
                f"mkdir -p {REPO_DIR} && cd {REPO_DIR} && git init -q && "
                f"git remote add origin {url} && "
                f"git fetch -q --depth 1 origin {shlex.quote(self._git_ref)} && "
                "git checkout -q FETCH_HEAD"
            )
        else:
            clone = f"git clone --depth 1 {url} {REPO_DIR}"
        await self.exec_as_root(
            environment,
            command=(
                # git may be missing from slim task images; best-effort install.
                "(which git > /dev/null 2>&1 || "
                "(apt-get update && apt-get install -y git curl)) && "
                f"{clone} && "
                # uv gives us a venv + resolver without assuming pip exists.
                "(which uv > /dev/null 2>&1 || "
                "(curl -LsSf https://astral.sh/uv/install.sh | sh)) && "
                'export PATH="$HOME/.local/bin:$PATH" && '
                f"uv venv {VENV} && "
                f"uv pip install --python {VENV}/bin/python3 "
                f"{REPO_DIR} {REPO_DIR}/packages/nooa-cli {REPO_DIR}/packages/nooa-atom "
                f"{REPO_DIR}/packages/nooa-bench && "
                f"{VENV}/bin/python3 -c \"from nooa_bench.runner import main; print('nooa-bench installed OK')\""
            ),
        )

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        api_base = f"--api-base {shlex.quote(self._api_base)} " if self._api_base else ""
        enable_atif = "--enable-atif " if self._enable_atif else ""
        # JSON is YAML: the entry becomes the container's model config.
        write_config = (
            f"printf '%s' {shlex.quote(model_config_text(self.model_name, self._model_config))} "
            f"> {MODEL_CONFIG} || exit 2; "
            if self._model_config
            else ""
        )
        # Exit code 1 means the agent reported task failure: map it to exit 0 so
        # the verifier scores reward=0 instead of raising a harness error.
        # ripgrep-bin puts rg in the venv's bin; RepoTools and the model's
        # shell commands find it only if that directory is on PATH.
        command = (
            f'({write_config}export PATH="{VENV}/bin:$PATH"; {VENV}/bin/nemo-harbor '
            f"--instruction {shlex.quote(instruction)} "
            f"--model {shlex.quote(self.model_name or '')} "
            f"--agent-type {shlex.quote(self._agent_type)} "
            f"{api_base}"
            f"{enable_atif}"
            f"; EC=$?; [ $EC -eq 1 ] && exit 0 || exit $EC) "
            f"2>&1 | tee /logs/agent/nooa_bench.log"
        )
        env = {k: v for k in FORWARDED_ENV_VARS if (v := os.environ.get(k))}
        # The NVIDIA endpoints are OpenAI-compatible; OPENAI_API_KEY is the
        # default api_key_env of the OpenAI-compatible adapters.
        nvidia_key = env.get("NVIDIA_INFERENCE_API_KEY") or env.get("NVIDIA_API_KEY")
        if nvidia_key:
            env.setdefault("OPENAI_API_KEY", nvidia_key)
        # The atom agent type stores its session; only /logs/agent outlives the container.
        env["NOOA_SESSIONS_DIR"] = "/logs/agent/sessions"
        if self._model_config:
            env["NOOA_MODEL_CONFIG"] = MODEL_CONFIG
        await self.exec_as_agent(environment, command=command, env=env, cwd=REPO_DIR)

    def populate_context_post_run(self, context: AgentContext) -> None:
        """Surface per-task token usage from the runner's result.json."""
        result_path = self.logs_dir / "result.json"
        if not result_path.exists():
            return
        try:
            data = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        context.n_input_tokens = data.get("n_input_tokens")
        context.n_output_tokens = data.get("n_output_tokens")
