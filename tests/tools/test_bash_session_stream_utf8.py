# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""run_stream keeps multi-byte characters whole across chunk boundaries (#719)."""

import pytest

from nooa.tools._bash_session import BashSession


@pytest.fixture
async def session(tmp_path):
    s = BashSession(cwd=tmp_path)
    await s.start()
    yield s
    await s.close()


async def _streamed(session, command):
    out: dict[str, list[str]] = {"stdout": [], "stderr": []}
    async for name, chunk in session.run_stream(command, timeout=30.0):
        if name in out:
            out[name].append(chunk)
    return "".join(out["stdout"]), "".join(out["stderr"])


def _python_writes(stream: str, char: str, count: int) -> str:
    code = f"import sys; sys.{stream}.write('BEGIN' + {char!r} * {count} + 'END')"
    return f"python3 -c {code!r}"


# 2-, 3- and 4-byte characters; 50,000 of them span many 4096-byte reads.
@pytest.mark.parametrize("char", ["é", "中", "😀"])
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
async def test_run_stream_matches_what_was_printed(session, char, stream):
    stdout, stderr = await _streamed(session, _python_writes(stream, char, 50_000))
    assert (stdout if stream == "stdout" else stderr) == "BEGIN" + char * 50_000 + "END"


async def test_run_stream_agrees_with_run(session):
    command = _python_writes("stdout", "é", 20_000)
    streamed, _ = await _streamed(session, command)
    out, _, _ = await session.run(command)
    assert streamed == out


async def test_an_unfinished_character_still_shows_as_a_replacement(session):
    # The output ends on the first byte of a two-byte character that never completes.
    stdout, _ = await _streamed(session, r"printf 'ok\303'")
    assert stdout == "ok�"
