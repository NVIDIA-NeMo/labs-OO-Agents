# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Search matches of the CyberGym copy of ShellTools never point at the wrong line."""

import shutil

import pytest

pytest.importorskip("nooa")

from examples.cybergym.nooa_cybergym.shell_tools import ShellTools  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which("rg") is None or shutil.which("grep") is None,
    reason="needs rg and grep on PATH",
)


async def _matches(tmp_path, content: bytes):
    (tmp_path / "f.py").write_bytes(content)
    shell = ShellTools(cwd=str(tmp_path))
    try:
        result = await shell.run("grep -n old f.py")
    finally:
        await shell._session.close()
    assert "old" in result.stdout
    return result.matches and [(m.start, m.text) for m in result.matches]


@pytest.mark.parametrize("breaker", ["\f", "\v", "\x1c", "\x85", "\u2028", "\r", "\r\r\n"])
@pytest.mark.asyncio
async def test_no_matches_from_a_break_grep_does_not_count(tmp_path, breaker):
    content = f"import os\n{breaker}x\ndef old():\n".encode()
    assert await _matches(tmp_path, content) is None


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.asyncio
async def test_matches_before_such_a_break_are_kept(tmp_path, newline):
    content = newline.join(["import os", "def old():", "\f", "last"]).encode()
    assert await _matches(tmp_path, content) == [(2, "def old():\n")]


@pytest.mark.asyncio
async def test_match_on_a_last_line_without_newline(tmp_path):
    assert await _matches(tmp_path, b"a\nold") == [(2, "old")]
