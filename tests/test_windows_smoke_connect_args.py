# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Windows smoke script's `nooa connect` arguments still work.

The script runs its connect step only on real Windows, so a removed option would
otherwise break only the Windows CI job.
"""

import importlib.util
from pathlib import Path

import yaml
from click.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]


def _connect_args() -> list[str]:
    spec = importlib.util.spec_from_file_location(
        "windows_smoke", ROOT / "scripts" / "windows_smoke.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return list(module.CONNECT_ARGS)


def test_the_smoke_connect_arguments_save_a_model(tmp_path: Path) -> None:
    from nooa_cli.commands.connect import command

    out = tmp_path / "model_config.yaml"
    result = CliRunner().invoke(command, [*_connect_args(), "--output", str(out)])
    assert result.exit_code == 0, result.output
    assert "fake" in yaml.safe_load(out.read_text(encoding="utf-8"))["models"]
