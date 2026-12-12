# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Command-line entry points for the NOOA ACP agent.

Deprecated: nooa-acp is replaced by nooa-atom (``nooa atom``). This is its
last release; the command warns on standard error and keeps working.
"""

import asyncio
from typing import TYPE_CHECKING

import click

if TYPE_CHECKING:
    from nooa.llm import LLM

DEPRECATION_WARNING = (
    "Warning: nooa-acp is deprecated and this is its last release. "
    "It is replaced by nooa-atom: install nooa-atom and run `nooa atom` "
    "(see https://github.com/NVIDIA-NeMo/labs-OO-Agents/tree/main/packages/nooa-atom)."
)

_warned = False


def _warn_deprecated() -> None:
    """Print the deprecation notice once per process, on standard error.

    Standard output carries the ACP protocol, so the notice must not go there.
    """
    global _warned
    if not _warned:
        _warned = True
        click.echo(DEPRECATION_WARNING, err=True)


@click.command()
@click.option(
    "--model",
    envvar="NOOA_MODEL",
    required=True,
    help="NOOA model alias from model_config.yaml. Or set NOOA_MODEL.",
)
def command(model: str) -> None:
    """Serve the NOOA coding agent over ACP on standard input/output.

    Deprecated: use nooa-atom (`nooa atom`) instead.
    """
    _warn_deprecated()  # `nooa acp`; the `nooa-acp` script has warned already
    from nooa.llm import load_llm
    from nooa.secrets import load_secrets_into_env
    from nooa.workspace_trust import launch_project_trusted
    from nooa_acp.server import serve

    # The project layer of secrets.yaml and model_config.yaml comes from the
    # launch directory; an untrusted one must not set keys or model endpoints.
    project_trusted = launch_project_trusted()
    load_secrets_into_env(include_project=project_trusted)

    def llm_factory() -> "LLM":
        return load_llm(model, trust_project_config=project_trusted)

    asyncio.run(serve(llm_factory))


def main() -> None:
    """The ``nooa-acp`` script: warn that it is deprecated, then run as before."""
    _warn_deprecated()
    command()
