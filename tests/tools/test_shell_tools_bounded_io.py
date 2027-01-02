# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded-memory guarantees for ShellTools file operations (#90).

Strategy:
- **Differential oracle.** Ranged reads must return exactly what the previous
  ``read_text().splitlines(keepends=True)[start - 1 : end]`` slice returned,
  including for files containing the line-break characters ``str.splitlines()``
  recognises but file iteration does not. ``_legacy_read`` below is that old
  implementation, kept verbatim as the reference.
- **Proof of absence.** To show a ranged read never takes a whole-file path,
  ``Path.read_text`` is replaced with something that raises. A test that passes
  with the unbounded path sabotaged cannot be reaching it.
- **Measured bound.** ``tracemalloc`` caps peak allocation while reading the
  *end* of a large file, which forces the whole file to be streamed and so
  actually exercises the bound.
- **Durability.** An oversized read or replacement must leave the original
  bytes untouched rather than partially rewriting the file.
"""

from __future__ import annotations

import os
import shutil
import threading
import tracemalloc
from pathlib import Path

import pytest

from nooa.tools._bounded_io import (
    DEFAULT_MAX_FILE_BYTES,
    FileTooLargeError,
    iter_lines_keepends,
    read_specific_lines,
    read_whole_file_checked,
)
from nooa.tools.shell_tools import Match, ShellTools

# Characters str.splitlines() breaks on that iterating a file object does not.
# A naive streaming rewrite renumbers every Match in a file containing these.
EXOTIC_BREAKS = "\v\f\x1c\x1d\x1e\x85\u2028\u2029"


def _legacy_read(path: Path, start: int, end: int) -> tuple[str, int, int]:
    """The pre-#90 implementation, kept as the differential reference."""
    content = path.read_text(encoding="utf-8")
    all_lines = content.splitlines(keepends=True)
    total = len(all_lines)
    start = max(1, start)
    end = min(total, end)
    return "".join(all_lines[start - 1 : end]), start, end


@pytest.fixture
def sh(tmp_path):
    return ShellTools(cwd=str(tmp_path))


def _write_lines(path: Path, count: int, width: int = 64) -> None:
    path.write_text("".join(f"{i:0{width}d}\n" for i in range(1, count + 1)), encoding="utf-8")


# --------------------------------------------------------------------------
# Ranged reads consume only the requested region
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ranged_read_never_takes_whole_file_path(sh, tmp_path, monkeypatch):
    _write_lines(tmp_path / "big.txt", 5_000)

    def _explode(*args, **kwargs):
        raise AssertionError("ranged read fell back to an unbounded read_text()")

    monkeypatch.setattr(Path, "read_text", _explode)

    view = await sh.read("big.txt", (3, 5))
    assert view.start == 3
    assert view.end == 5
    assert view.text.splitlines() == [f"{i:064d}" for i in (3, 4, 5)]


@pytest.mark.asyncio
async def test_ranged_read_stops_at_end_of_range(sh, tmp_path, monkeypatch):
    """Reading lines 1-2 must not touch the rest of the file."""
    _write_lines(tmp_path / "big.txt", 10_000)

    reads: list[int] = []
    real_open = open

    class _CountingHandle:
        """Proxy recording characters read. TextIOWrapper takes no attributes."""

        def __init__(self, inner):
            self._inner = inner

        def read(self, size: int = -1) -> str:
            chunk = self._inner.read(size)
            reads.append(len(chunk))
            return chunk

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

    def counting_open(*args, **kwargs):
        return _CountingHandle(real_open(*args, **kwargs))

    monkeypatch.setattr("nooa.tools._bounded_io.open", counting_open, raising=False)
    view = await sh.read("big.txt", (1, 2))

    assert view.text.splitlines() == [f"{i:064d}" for i in (1, 2)]
    # 650 KB of file; a range of two lines must not have pulled all of it.
    assert sum(reads) < (tmp_path / "big.txt").stat().st_size


@pytest.mark.parametrize(
    "start,end",
    [
        (1, 1),
        (1, 3),
        (2, 4),
        (3, 3),
        (1, 999),  # end past EOF -> clamps to the real line count
        (900, 999),  # entirely past EOF -> empty region
        (5, 2),  # inverted -> empty region
        (0, 2),  # start clamps up to 1
        (-4, 2),  # negative start clamps up to 1
    ],
)
@pytest.mark.asyncio
async def test_ranged_read_matches_legacy_slice(sh, tmp_path, start, end):
    path = tmp_path / "f.txt"
    path.write_text("alpha\nbeta\ngamma\ndelta\nepsilon\n")

    want_text, want_start, want_end = _legacy_read(path, start, end)
    got = await sh.read("f.txt", (start, end))

    assert got.text == want_text
    assert got.start == want_start
    assert got.end == want_end


@pytest.mark.parametrize("breaker", list(EXOTIC_BREAKS))
@pytest.mark.asyncio
async def test_exotic_line_breaks_keep_legacy_numbering(sh, tmp_path, breaker):
    """str.splitlines() boundaries are preserved, not \\n-only file iteration."""
    path = tmp_path / "f.txt"
    path.write_text(f"one{breaker}two\nthree{breaker}four\nfive\n", encoding="utf-8")

    for start, end in ((1, 1), (1, 3), (2, 4), (3, 6)):
        want_text, want_start, want_end = _legacy_read(path, start, end)
        got = await sh.read("f.txt", (start, end))
        assert (got.text, got.start, got.end) == (want_text, want_start, want_end), (
            f"diverged for {breaker!r} at ({start}, {end})"
        )


def test_iter_lines_matches_splitlines_exactly(tmp_path):
    path = tmp_path / "f.txt"
    body = f"a{EXOTIC_BREAKS}b\nc\r\nd\re\nlast-no-newline"
    path.write_text(body, encoding="utf-8")

    assert list(iter_lines_keepends(path, max_line_chars=DEFAULT_MAX_FILE_BYTES)) == (
        path.read_text(encoding="utf-8").splitlines(keepends=True)
    )


def test_iter_lines_handles_chunk_boundaries(tmp_path):
    """A tiny chunk size must not change where lines break."""
    path = tmp_path / "f.txt"
    path.write_text("aaa\nbb\nc\n" * 200 + "tail")

    for chunk in (1, 2, 3, 7, 64):
        assert list(
            iter_lines_keepends(path, max_line_chars=DEFAULT_MAX_FILE_BYTES, chunk_chars=chunk)
        ) == path.read_text().splitlines(keepends=True), f"chunk_chars={chunk}"


@pytest.mark.asyncio
async def test_ranged_read_memory_stays_bounded(sh, tmp_path):
    """Reading the tail of a large file streams it without holding it."""
    path = tmp_path / "big.txt"
    line_count = 200_000
    _write_lines(path, line_count, width=100)
    size = path.stat().st_size
    assert size > 15 * 1024 * 1024, "fixture must be large enough for the bound to mean something"

    tracemalloc.start()
    try:
        view = await sh.read("big.txt", (line_count - 1, line_count))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert view.text.splitlines() == [f"{i:0100d}" for i in (line_count - 1, line_count)]
    # Whole-file read would peak above the file size; streaming holds a chunk.
    assert peak < 4 * 1024 * 1024, f"peak {peak:,} bytes for a {size:,}-byte file"


# --------------------------------------------------------------------------
# Whole-file reads are budgeted
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_whole_file_read_over_budget_is_actionable(tmp_path):
    sh = ShellTools(cwd=str(tmp_path), max_file_bytes=1_000)
    (tmp_path / "big.txt").write_text("x" * 5_000)

    with pytest.raises(FileTooLargeError) as excinfo:
        await sh.read("big.txt")

    message = str(excinfo.value)
    assert "5,000" in message and "1,000" in message
    # Recovery guidance, not just a refusal.
    assert "lines=" in message
    assert "max_file_bytes" in message


@pytest.mark.asyncio
async def test_whole_file_budget_boundary_is_deterministic(tmp_path):
    sh = ShellTools(cwd=str(tmp_path), max_file_bytes=100)
    exact = tmp_path / "exact.txt"
    over = tmp_path / "over.txt"
    exact.write_text("y" * 100)
    over.write_text("y" * 101)

    assert len((await sh.read("exact.txt")).text) == 100
    with pytest.raises(FileTooLargeError):
        await sh.read("over.txt")


@pytest.mark.asyncio
async def test_ranged_read_is_not_capped_by_the_whole_file_budget(tmp_path):
    """The budget bounds unbounded reads; a range is bounded by construction."""
    sh = ShellTools(cwd=str(tmp_path), max_file_bytes=200)
    _write_lines(tmp_path / "big.txt", 2_000)

    view = await sh.read("big.txt", (10, 12))
    assert view.text.splitlines() == [f"{i:064d}" for i in (10, 11, 12)]


@pytest.mark.asyncio
async def test_single_enormous_line_is_refused(tmp_path):
    sh = ShellTools(cwd=str(tmp_path), max_file_bytes=1_000)
    (tmp_path / "oneline.txt").write_text("z" * 50_000)

    with pytest.raises(FileTooLargeError, match="line"):
        await sh.read("oneline.txt", (1, 1))


# --------------------------------------------------------------------------
# Replacements: budgeted, atomic, durable
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_replace_by_path_over_budget_leaves_file_untouched(tmp_path):
    sh = ShellTools(cwd=str(tmp_path), max_file_bytes=100)
    path = tmp_path / "big.py"
    original = "needle\n" + "pad\n" * 200
    path.write_text(original)

    with pytest.raises(FileTooLargeError):
        await sh.replace("big.py", "needle", "thread")

    assert path.read_text() == original


@pytest.mark.asyncio
async def test_replace_by_match_over_budget_leaves_file_untouched(tmp_path):
    sh = ShellTools(cwd=str(tmp_path), max_file_bytes=100)
    path = tmp_path / "big.py"
    original = "a\n" * 200
    path.write_text(original)

    with pytest.raises(FileTooLargeError):
        await sh.replace(Match("big.py", 1, 1, "a\n", resolved_path=path), "b\n")

    assert path.read_text() == original


@pytest.mark.asyncio
async def test_replace_budget_boundary_is_deterministic(tmp_path):
    body = "needle\n" + "pad\n" * 10
    exact = tmp_path / "exact.py"
    exact.write_text(body)
    # Take the budget from the file on disk, so newline translation can't skew it.
    on_disk = exact.stat().st_size
    sh_ok = ShellTools(cwd=str(tmp_path), max_file_bytes=on_disk)
    sh_no = ShellTools(cwd=str(tmp_path), max_file_bytes=on_disk - 1)

    await sh_ok.replace("exact.py", "needle", "thread")
    assert exact.read_text().startswith("thread\n")

    over = tmp_path / "over.py"
    over.write_text(body)
    with pytest.raises(FileTooLargeError):
        await sh_no.replace("over.py", "needle", "thread")
    assert over.read_text() == body


@pytest.mark.asyncio
async def test_replace_outside_cwd_is_still_bounded(tmp_path):
    # ShellTools deliberately does not contain file operations to cwd —
    # run() can cd anywhere, so a parent-relative path resolves rather than
    # raising. The size budget is the boundary that does still apply, and it
    # has to hold for a file reached this way too.
    sh = ShellTools(cwd=str(tmp_path), max_file_bytes=100)
    original = "secret\n" + "pad\n" * 200
    outside = tmp_path.parent / "outside.txt"
    outside.write_text(original)
    try:
        with pytest.raises(FileTooLargeError):
            await sh.replace("../outside.txt", "secret", "leaked")
        assert outside.read_text() == original
    finally:
        outside.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# Search-anchor harvesting
# --------------------------------------------------------------------------


def test_read_specific_lines_only_keeps_requested(tmp_path):
    path = tmp_path / "f.txt"
    _write_lines(path, 500)

    found = read_specific_lines(path, {2, 400}, max_line_chars=DEFAULT_MAX_FILE_BYTES)

    assert set(found) == {2, 400}
    assert found[400].strip() == f"{400:064d}"


def test_read_specific_lines_omits_out_of_range(tmp_path):
    path = tmp_path / "f.txt"
    _write_lines(path, 5)

    found = read_specific_lines(path, {1, 99}, max_line_chars=DEFAULT_MAX_FILE_BYTES)

    assert 1 in found
    assert 99 not in found, "a line past EOF must be absent so callers can fail closed"


@pytest.mark.skipif(
    shutil.which("rg") is None or shutil.which("grep") is None,
    reason="needs rg and grep on PATH",
)
@pytest.mark.asyncio
async def test_grep_anchor_harvest_does_not_read_whole_files(sh, tmp_path, monkeypatch):
    """A grep hit must not pull its whole file in just to quote one line."""
    path = tmp_path / "big.py"
    filler = "".join(f"pad_{i}\n" for i in range(20_000))
    path.write_text(filler + "needle_here = 1\n")

    result = await sh.run("grep -rn 'needle_here' .")
    assert result.matches, "expected structured anchors for a pure search"
    assert "needle_here" in result.matches[0].text

    # Same query with the unbounded path sabotaged.
    def _explode(*args, **kwargs):
        raise AssertionError("anchor harvesting fell back to read_text()")

    monkeypatch.setattr(Path, "read_text", _explode)
    again = await sh.run("grep -rn 'needle_here' .")
    assert again.matches
    assert "needle_here" in again.matches[0].text


@pytest.mark.skipif(
    shutil.which("rg") is None or shutil.which("grep") is None,
    reason="needs rg and grep on PATH",
)
@pytest.mark.parametrize("breaker", [*EXOTIC_BREAKS, "\r"])
@pytest.mark.asyncio
async def test_search_after_a_break_grep_does_not_count_has_no_matches(sh, tmp_path, breaker):
    """grep ends lines at \\n only, so later line numbers name another line in a Match."""
    path = tmp_path / "module.py"
    path.write_bytes(f"first = 1{breaker}rest\ntarget\ntarget\nlast\n".encode())

    result = await sh.run("grep -n target module.py")

    assert result.stdout.split() == ["2:target", "3:target"]
    assert result.matches is None
    assert "No edit anchors: line 2 of module.py" in result.stderr
    assert result.stderr_text.head == result.stderr  # terminal cards show the note too
    assert "read()" in result.stderr


@pytest.mark.skipif(
    shutil.which("rg") is None or shutil.which("grep") is None,
    reason="needs rg and grep on PATH",
)
@pytest.mark.parametrize("breaker", [*EXOTIC_BREAKS, "\r"])
@pytest.mark.asyncio
async def test_search_before_a_break_grep_does_not_count_keeps_matches(sh, tmp_path, breaker):
    path = tmp_path / "module.py"
    path.write_bytes(f"first\ntarget\nlast{breaker}rest\n".encode())

    result = await sh.run("grep -n target module.py")

    assert [(m.start, m.text) for m in result.matches] == [(2, "target\n")]


@pytest.mark.parametrize("breaker", [*EXOTIC_BREAKS, "\r"])
def test_read_specific_lines_omits_a_part_of_a_searched_line(tmp_path, breaker):
    path = tmp_path / "f.txt"
    path.write_bytes(f"one\ntwo{breaker}rest\n".encode())

    found = read_specific_lines(path, {1, 2}, max_line_chars=DEFAULT_MAX_FILE_BYTES)

    assert found == {1: "one\n"}


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_read_specific_lines_normalizes_newlines(tmp_path, newline):
    path = tmp_path / "f.txt"
    path.write_bytes(newline.join(["one", "", "three", "last"]).encode())

    found = read_specific_lines(path, {1, 2, 3, 4}, max_line_chars=DEFAULT_MAX_FILE_BYTES)

    assert found == {1: "one\n", 2: "\n", 3: "three\n", 4: "last"}


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_read_specific_lines_counts_crlf_as_one_character(tmp_path, newline):
    path = tmp_path / "f.txt"
    path.write_bytes(f"one{newline}".encode())

    assert read_specific_lines(path, {1}, max_line_chars=4) == {1: "one\n"}
    with pytest.raises(FileTooLargeError):
        read_specific_lines(path, {1}, max_line_chars=3)


@pytest.mark.parametrize("chunk_chars", [1, 2, 3, 64])
def test_iter_lines_keeps_source_newlines_across_chunks(tmp_path, chunk_chars):
    path = tmp_path / "f.txt"
    path.write_bytes(b"one\r\n\r\ntwo\rthree\nlast")

    lines = iter_lines_keepends(
        path, max_line_chars=DEFAULT_MAX_FILE_BYTES, chunk_chars=chunk_chars, newline=""
    )

    assert list(lines) == ["one\r\n", "\r\n", "two\r", "three\n", "last"]


@pytest.mark.asyncio
async def test_write_file_then_ranged_read_round_trips(sh, tmp_path):
    await sh.write_file("f.txt", "line1\nline2\nline3\n")
    assert (tmp_path / "f.txt").read_text() == "line1\nline2\nline3\n"

    window = await sh.read("f.txt", (2, 2))
    assert window.text == "line2\n"
    assert (window.start, window.end) == (2, 2)


@pytest.mark.asyncio
async def test_write_file_creates_parent_dirs(sh, tmp_path):
    await sh.write_file("nested/deeper/f.txt", "hello\n")
    assert (tmp_path / "nested" / "deeper" / "f.txt").read_text() == "hello\n"


def test_default_budget_is_documented_and_sane():
    assert DEFAULT_MAX_FILE_BYTES == 8 * 1024 * 1024
    assert ShellTools(cwd=os.getcwd()).max_file_bytes == DEFAULT_MAX_FILE_BYTES


def test_whole_file_read_enforces_budget_when_stat_underreports(tmp_path, monkeypatch):
    """The byte ceiling must hold even when pathname metadata becomes stale."""
    path = tmp_path / "growing.txt"
    path.write_text("x" * 1_000_000)

    class _StaleStat:
        st_size = 4

    # The helper sizes the open handle with os.fstat, so make that stale: the
    # read-time limit check, not the up-front size check, must catch it.
    monkeypatch.setattr("nooa.tools._bounded_io.os.fstat", lambda _fd: _StaleStat())

    with pytest.raises(FileTooLargeError):
        read_whole_file_checked(path, 10, hint="raise the limit")


@pytest.mark.skipif(not os.path.exists("/dev/zero"), reason="needs /dev/zero")
def test_whole_file_read_is_bounded_for_devices_that_report_size_zero():
    """/dev/zero reports st_size 0 and never ends; the read must stop at the limit."""
    with pytest.raises(FileTooLargeError, match="over the 1,024-byte limit"):
        read_whole_file_checked(Path("/dev/zero"), 1024, hint="raise the limit")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_whole_file_read_is_bounded_for_fifos(tmp_path):
    """A FIFO reports st_size 0; the read must stop at the limit, not drain it."""
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)

    def writer():
        try:
            with open(fifo, "wb") as handle:
                handle.write(b"y" * 10_000)
        except BrokenPipeError:
            pass  # the reader stops early by design

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    with pytest.raises(FileTooLargeError):
        read_whole_file_checked(fifo, 100, hint="raise the limit")
    thread.join(timeout=5)


def test_whole_file_read_keeps_read_text_decoding(tmp_path):
    """Universal newlines and UTF-8 decoding match Path.read_text(encoding="utf-8")."""
    path = tmp_path / "mixed.txt"
    path.write_bytes("a\r\nb\rc\u00e9\n".encode())
    expected = "a\nb\nc\u00e9\n"
    assert (
        read_whole_file_checked(path, 1024, hint="") == path.read_text(encoding="utf-8") == expected
    )


def test_shell_tools_rejects_nonpositive_file_budget(tmp_path):
    """A configured byte ceiling must be a meaningful positive bound."""
    for invalid in (0, -1):
        with pytest.raises(ValueError, match="max_file_bytes.*positive"):
            ShellTools(cwd=str(tmp_path), max_file_bytes=invalid)


@pytest.mark.parametrize("invalid", [True, 1.5, "8"])
def test_shell_tools_rejects_non_integer_file_budget(tmp_path, invalid):
    """Booleans, floats and strings are not byte counts."""
    with pytest.raises(ValueError, match="max_file_bytes"):
        ShellTools(cwd=str(tmp_path), max_file_bytes=invalid)
