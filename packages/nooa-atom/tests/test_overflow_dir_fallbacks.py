# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Overflow folders that cannot or must not be made: memory only, never an error or a file."""

import tempfile
from pathlib import Path

import pytest
from nooa_atom.agent import work_shell
from nooa_atom.agent.work_shell import Shell, ShellOwner

from nooa.config.effective import _current_truncation_config_var
from nooa.config.truncation_config import TruncationConfig

_SIZE = 1_100_000  # past the 1 MiB a CommandResult keeps whole
_BIG = f"head -c {_SIZE} /dev/zero | tr '\\0' a"


def _output_files(root: Path) -> list[Path]:
    return sorted([*root.rglob("nooa-overflow-*"), *root.rglob("nooa-output-*")])


@pytest.fixture
def no_temp_dir(monkeypatch, tmp_path):
    """Making an overflow folder raises ``OSError`` (temp directory missing, read-only or full)."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def unavailable(**_kwargs):
        raise FileNotFoundError("no usable temporary directory")

    monkeypatch.setattr(work_shell, "OverflowDir", unavailable)
    monkeypatch.setattr(work_shell, "_overflow_dir_failed", False)
    return tmp_path


def test_an_owner_whose_folder_cannot_be_made_keeps_memory_only(no_temp_dir, caplog):
    owner = ShellOwner()
    with caplog.at_level("WARNING", logger=work_shell.__name__):
        assert owner.overflow_dir() is None
        assert owner.overflow_dir() is None
    warnings = [r for r in caplog.records if "overflow folder" in r.getMessage()]
    assert len(warnings) == 1  # logged once


async def test_a_shell_whose_folder_cannot_be_made_still_runs_and_cuts(no_temp_dir):
    async with Shell(max_output=1000) as sh:
        r = await sh.run(_BIG)
    assert r.returncode == 0
    assert r.stdout_path is None
    assert "omitted" in r.stdout
    assert _output_files(no_temp_dir) == []


async def test_a_shell_without_an_owner_honours_overflow_files_off(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    token = _current_truncation_config_var.set(TruncationConfig(overflow_files=False))
    try:
        async with Shell(max_output=1000) as sh:
            r = await sh.run(_BIG)
    finally:
        _current_truncation_config_var.reset(token)
    assert r.stdout_path is None
    assert "omitted" in r.stdout
    assert _output_files(tmp_path) == []


async def test_a_shell_without_an_owner_writes_a_file_by_default(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    async with Shell(max_output=1000) as sh:
        r = await sh.run(_BIG)
        assert r.stdout_path is not None
        kept = Path(r.stdout_path).read_text(encoding="utf-8")
        assert kept and set(kept) == {"a"}  # up to max_output bytes of it
