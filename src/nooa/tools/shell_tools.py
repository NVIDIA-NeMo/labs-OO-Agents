# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ShellTools — persistent shell + file ops with grep that hands you editable Match objects.

Surface: run / read / replace / write_file. The one addition:
when ``run()`` executes a *pure search* (a bare grep/rg/egrep with no
output-mangling pipe or anchor-dropping flag), the result still prints as the
exact bytes the agent's command produced — but it ALSO carries a parsed
``.matches`` list of ``Match`` objects, ready to hand straight to ``replace()``.

The agent sees no new method and no changed output. Under the hood we run the
equivalent ``rg --json`` purely to harvest anchors, and attach the matches ONLY
when we can prove the anchor set is trustworthy. Any divergence, any unhandled
flag, any pipe -> ``.matches`` is ``None`` (fail-closed). An incomplete gate can
only ever *miss* an opportunity to help; it can never produce a wrong anchor.

Motivation: in the SWE-bench bake-off the agent issued ~12 search calls/session
and used the structured ``.matches()`` path 0 times — it greps and eyeballs
text. Making every safe grep an on-ramp to a Match-based edit attacks the #1
error class (string-escaping in inline edits) for free.

Attach to an agent::

    class MyAgent(Agent, llm=llm):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.shell = ShellTools(cwd="/path/to/repo")
"""

from __future__ import annotations

import asyncio
import dataclasses
import difflib
import json
import math
import re
import shlex
import time
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

from nooa._pinned_directory import (
    CapturedFile,
    FileIdentityChanged,
    MatchPinLimitError,
    PinnedDirectory,
    select_file,
)
from nooa.agentdoc import hidden, spec
from nooa.errors.hints import RUN_COMMAND, has_own_hint, register_hint
from nooa.skill import Skill
from nooa.snapshot import Text, render_output
from nooa.tools._bash_session import BashSession
from nooa.tools._bounded_io import (
    DEFAULT_MAX_FILE_BYTES,
    read_line_range,
    read_specific_lines,
    read_whole_file_checked,
)
from nooa.tools._results import StreamDone, StreamEvent


class FileWrite:
    """Result of a write/replace operation.

    ``new_text`` is the text as it was actually written, after any
    normalization the write applied. Observers report from it so what they
    record matches what landed on disk. The one difference is line endings:
    ``replace()`` writes the file's own, while ``new_text`` keeps the ``\\n`` of
    ``Match.text`` so the two can be compared. It is deliberately left out of
    ``__str__`` — the agent already knows the text it asked for.
    """

    path: str
    message: str
    diff: str
    new_text: str

    def __init__(self, path: str, message: str, diff: str = "", new_text: str = ""):
        self.path = path
        self.message = message
        self.diff = diff
        self.new_text = new_text

    def __str__(self) -> str:
        parts = [self.message]
        if self.diff:
            parts.append(self.diff)
        return "\n".join(parts)

    def __repr__(self) -> str:
        return str(self)


class Match:
    """Editable file anchor returned by file/search tools.

    Pass any ``Match`` to ``self.shell.replace(match, new_text)``. Print it to
    view numbered lines. Slice with ``match[start:end]`` (1-indexed inclusive
    line numbers) to narrow the region before replacing. ``resolved_path`` names
    the captured path independently of the shell cwd; only the staged Match
    retains the file identity for a later edit.
    """

    def __init__(
        self,
        path: str,
        start: int,
        end: int,
        text: str,
        *,
        resolved_path: str | Path,
        _file: CapturedFile | None = None,
    ):
        self._path = path
        anchor = Path(resolved_path)
        if not anchor.is_absolute():
            # resolve() on a relative path resolves against the *process* cwd,
            # which is not the shell cwd — so a relative anchor would silently
            # point at a different file. Fail loudly instead.
            raise ValueError(f"Match.resolved_path must be absolute, got {str(resolved_path)!r}")
        self._file = _file
        self._resolved_path = str(anchor if _file else anchor.resolve())
        self._start = start
        self._end = end
        self._text = text

    @property
    def path(self) -> str:
        """File path."""
        return self._path

    def _checked_opener(self, name: str, flags: int) -> int:
        assert self._file is not None
        try:
            return self._file.checked_opener(name, flags)
        except FileIdentityChanged:
            raise StaleMatchError(self, None, "file identity changed") from None
        except FileNotFoundError:
            raise StaleMatchError(self, None, "file no longer exists") from None

    @property
    def resolved_path(self) -> str:
        """File path at capture; use the Match itself for an identity-checked staged edit."""
        return self._resolved_path

    @property
    def start(self) -> int:
        """First line number (1-indexed)."""
        return self._start

    @property
    def end(self) -> int:
        """Last line number (1-indexed, inclusive)."""
        return self._end

    @property
    def text(self) -> str:
        """Raw file content (no line numbers)."""
        return self._text

    @property
    def numbered(self) -> str:
        """Content with line-number gutter."""
        lines = self._text.splitlines(keepends=True)
        width = len(str(self._end))
        numbered = []
        for i, line in enumerate(lines, self._start):
            numbered.append(f"{i:>{width}}| {line.rstrip(chr(10))}")
        return "\n".join(numbered)

    def __str__(self) -> str:
        return self.numbered

    def __repr__(self) -> str:
        return f"Match({self._path!r}, lines {self._start}-{self._end})"

    def __getitem__(self, key: Any) -> Match:
        lines = self._text.splitlines(keepends=True)
        if isinstance(key, slice):
            start = key.start if key.start is not None else self._start
            stop = key.stop if key.stop is not None else self._end
            if start < self._start:
                start = self._start
            if stop > self._end:
                stop = self._end
            idx_start = start - self._start
            idx_end = stop - self._start + 1
            text = "".join(lines[idx_start:idx_end])
            return Match(
                self._path,
                start,
                stop,
                text,
                resolved_path=self._resolved_path,
                _file=self._file,
            )

        raise TypeError(f"indices must be int or slice, not {type(key).__name__}")


class StaleMatchError(ValueError):
    """Rejected Match edit, with a bounded diagnostic (no stored/current text fields).

    Structured fields are available locally. Existing sandbox error transport
    carries the type name and rendered message, not custom exception attributes.
    """

    code = "STALE_MATCH"

    def __init__(self, target: Match, current: str | None, reason: str, hint: str = ""):
        self.path = target.path
        self.resolved_path = target.resolved_path
        self.start = target.start
        self.end = target.end
        self.reason = reason
        self.diff, self.diff_complete, detail = _stale_match_diff(target.text, current)
        message = (
            f"{self.code}: {self.path!r} (resolved path: {self.resolved_path!r}), "
            f"captured lines {self.start}-{self.end}: {reason}. "
            "No file was changed. Re-read or re-search the file and recompute the Match "
            "before retrying; anchors are never relocated."
        )
        message += f"\n{detail}"
        if self.diff:
            message += f"\n{self.diff}"
            if not self.diff_complete:
                # Byte truncation can leave the preview mid-line. Keep the notice
                # on its own line and outside the bounded structured diff field.
                if not message.endswith("\n"):
                    message += "\n"
                message += (
                    "Diff preview truncated (capped at 20 lines and 2 KiB); not a complete diff."
                )
        if hint:
            message += f"\n{hint}"
        super().__init__(message)


def _stale_match_diff(expected: str, current: str | None) -> tuple[str, bool, str]:
    """Bound computation as well as output: <=16 KiB / 400 input lines total.

    A preview is at most 20 lines AND 2 KiB (UTF-8), even for huge single
    lines. No raw region is retained on the exception or in its args.
    """
    if current is None:
        return "", False, "Diff omitted (incomplete): current region is unavailable."
    input_limit = 16 * 1024
    if len(expected) + len(current) > input_limit or (
        len(expected.encode("utf-8")) + len(current.encode("utf-8")) > input_limit
    ):
        return "", False, "Diff omitted (incomplete): input regions exceed 16 KiB."
    expected_lines = expected.splitlines(keepends=True)
    current_lines = current.splitlines(keepends=True)
    if len(expected_lines) + len(current_lines) > 400:
        return "", False, "Diff omitted (incomplete): input regions exceed 400 lines."
    # Both sides use the same universal-newline representation as Match producers.
    chunks = difflib.unified_diff(
        expected_lines,
        current_lines,
        fromfile="stored Match.text (when read)",
        tofile="current file (same saved line range)",
    )
    full = "".join(
        chunk if chunk.endswith("\n") else chunk + "\n\\ No newline at end of file\n"
        for chunk in chunks
    )
    preview = "".join(full.splitlines(keepends=True)[:20])
    preview = preview.encode("utf-8")[:2048].decode("utf-8", errors="ignore")
    complete = preview == full
    detail = (
        "stored Match.text (when read) versus current file (same saved line range) diff (complete):"
        if complete
        else "Diff preview:"
    )
    return preview, complete, detail


class ShellResult(str):
    """Result of run() — a str subclass whose VALUE is stdout.

    String operations (``"x" in r``, ``r.splitlines()``, ``r.strip()``) act on
    stdout, so existing code keeps working. But ``repr(r)`` / ``print(r)`` show
    a structured ``ShellResult(returncode=..., stdout=..., stderr=...)`` view
    that uses the attribute names and always shows the return code, so
    failures can't be missed (a crashing command with empty stdout no longer
    prints as blank) and the printed names work as attributes.

    ``.matches`` is a ``list[Match]`` when the command was a pure search and the
    anchors are trustworthy; otherwise ``None``.

    ``.stdout_text`` / ``.stderr_text`` are the same output as a ``Text``
    (``nooa.snapshot``): the kept head and tail and the original ``length``,
    or ``None`` when the result was built from strings alone. Code that
    shortens the output again should cut this ``Text``, never the rendered
    string, so its omitted count stays true to what the command printed.
    """

    stdout: str
    stderr: str
    stdout_text: Text | None
    stderr_text: Text | None
    returncode: int
    timed_out: bool
    timeout_seconds: float | None
    success: bool
    matches: list[Match] | None

    def __new__(
        cls,
        stdout: str,
        stderr: str = "",
        returncode: int = 0,
        matches: list[Match] | None = None,
        timed_out: bool = False,
        *,
        timeout_seconds: float | None = None,
        stdout_text: Text | None = None,
        stderr_text: Text | None = None,
    ):
        obj = super().__new__(cls, stdout)
        obj.stdout = stdout
        obj.stderr = stderr
        obj.stdout_text = stdout_text
        obj.stderr_text = stderr_text
        obj.returncode = returncode
        obj.timed_out = timed_out
        obj.timeout_seconds = timeout_seconds
        obj.success = returncode == 0
        obj.matches = matches
        return obj

    def __repr__(self) -> str:
        parts = [f"returncode={self.returncode}"]
        if self.timed_out:
            parts.append("timed_out=True")
            if self.timeout_seconds is not None:
                parts.append(f"timeout_seconds={self.timeout_seconds!r}")
        parts.append(f"stdout={self.stdout!r}")
        if self.stderr:
            parts.append(f"stderr={self.stderr!r}")
        return f"ShellResult({', '.join(parts)})"

    def __str__(self) -> str:
        return self.__repr__()

    @property
    def text(self) -> str:
        """The structured display text (i.e. ``str(self)``)."""
        return self.__repr__()


# Flag letters that drop the per-line/span anchor or change match semantics so
# that grep and rg can disagree. If a short-flag cluster contains any of these,
# we refuse to attach matches.
#   o = only-matching, c = count, l/L = files-with/without, A/B/C = context,
#   z/Z = NUL data / multiline, P = PCRE (semantics differ from rg default).
_ANCHOR_BREAKING_FLAGS = set("oclLABCDzZP")

# Pipe targets that rewrite columns/lines, breaking the file:line mapping.
_MANGLING_PIPE = re.compile(r"\|\s*(sed|awk|cut|sort|uniq|tr|head|tail|wc|xargs|rev)\b")

_SEARCH_HEAD = re.compile(r"^\s*(grep|egrep|rg)\b")
_LONG_ANCHOR_BREAKING = (
    "--pcre2",
    "--null-data",
    "--count",
    "--files-with-matches",
    "--files-without-match",
    "--only-matching",
    "--multiline",
    "--context",
    "--after-context",
    "--before-context",
)


@hidden
def _replace_diagnostic_excerpt(
    content: str, start: int, end: int, focus: int, limit: int, column_origin: int = 1
) -> str:
    """Escape a bounded window with original columns, indentation, and whole escapes."""

    def escape(char: str) -> str:
        return char if char.isprintable() and char != "\\" else repr(char)[1:-1]

    # Keep short rows whole, including deep indentation before the match.
    # The raw-length guard also bounds escaping work for control-heavy rows.
    if end - start <= limit:
        text = "".join(escape(char) for char in content[start:end])
        if len(text) <= limit:
            return text

    # Reserve room for explicit clipping/column labels before collecting text.
    # Never slice or escape an entire potentially enormous source line.
    last_column = column_origin + end - start - 1
    budget = limit - len(f"[columns {last_column}-{last_column}; clipped] ...  ...")
    left = focus
    preceding = 0
    while left > start:
        size = len(escape(content[left - 1]))
        if preceding + size > min(20, budget // 3):
            break
        preceding += size
        left -= 1
    pieces: list[str] = []
    right, size = left, 0
    while right < end:
        piece = escape(content[right])
        if size + len(piece) > budget:
            break
        pieces.append(piece)
        size += len(piece)
        right += 1
    text = "".join(pieces)
    if left == start and right == end:
        return text
    return (
        f"[columns {column_origin + left - start}-{column_origin + right - start - 1}; clipped] "
        + ("... " if left > start else "")
        + text
        + (" ..." if right < end else "")
    )


class _UncountedLineBreakError(ValueError):
    """A search hit whose line number means another line in a Match."""


def _normalize_newlines(raw: str) -> str:
    """``raw`` as universal-newline reading returns it, the form ``Match.text`` uses."""
    return raw.replace("\r\n", "\n").replace("\r", "\n")


def _line_ending(raw: str) -> str | None:
    """The most common line ending in ``raw`` (the first one on a tie), or None."""
    endings = Counter(re.findall(r"\r\n|\r|\n", raw))
    return endings.most_common(1)[0][0] if endings else None


def _splice(raw: str, start: int, end: int, new: str) -> str:
    """Replace ``[start, end)`` of the normalized text in ``raw``; keep the rest exactly.

    The line breaks of ``new`` become those of the text it replaces, or of the
    file when that text has none. In an LF file ``new`` is written as given.
    """

    def raw_offset(offset: int) -> int:
        # Each \r\n before the offset is one character longer in raw.
        pairs = 0
        for pair in re.finditer("\r\n", raw):
            if pair.start() - pairs >= offset:
                break
            pairs += 1
        return offset + pairs

    first, last = raw_offset(start), raw_offset(end)
    ending = _line_ending(raw[first:last]) or _line_ending(raw) or "\n"
    if ending != "\n":
        new = new.replace("\r\n", "\n").replace("\n", ending)
    return raw[:first] + new + raw[last:]


@hidden
def _not_found_replace_message(path: str, resolved: Path, content: str, old: str, new: str) -> str:
    """Explain a zero-match path replacement; bounded, escaped, never writes.

    Reports the resolved file, the first line of ``old`` and where that line
    occurs with different leading whitespace/tabs, plus a hint that an earlier
    edit may already have changed the file. At most three locations are listed
    and every quoted row is limited to 160 characters.
    """

    def excerpt(text: str) -> str:
        return _replace_diagnostic_excerpt(text, 0, len(text), 0, 160)

    def describe(whitespace: str) -> str:
        if not whitespace:
            return "no indentation"
        tabs, spaces = whitespace.count("\t"), whitespace.count(" ")
        parts = [f"{tabs} tab(s)"] if tabs else []
        if spaces:
            parts.append(f"{spaces} space(s)")
        other = len(whitespace) - tabs - spaces
        if other:
            parts.append(f"{other} other whitespace char(s)")
        return " + ".join(parts)

    lines = [
        f"old text not found in {excerpt(path)} (resolved path: {excerpt(str(resolved))}). "
        "No file was changed.",
        "It must match exactly once — check whitespace and indentation.",
    ]
    first = old.split("\n", 1)[0].rstrip("\r")
    stripped = first.strip()
    if stripped:
        lines.append(
            f"First line of old text: '{excerpt(first)}' ({describe(first[: len(first) - len(first.lstrip())])})"
        )
        exact: list[int] = []
        shifted: list[str] = []
        wanted = first[: len(first) - len(first.lstrip())]
        # One linear pass over the lines; a long line is only compared once.
        for number, row in enumerate(content.split("\n"), start=1):
            if len(exact) + len(shifted) >= 3:
                break
            row = row.rstrip("\r")
            if stripped not in row or row.strip() != stripped:
                continue
            indent = row[: len(row) - len(row.lstrip())]
            if indent == wanted and row.rstrip() == first.rstrip():
                exact.append(number)
            else:
                shifted.append(f"  line {number} has it with {describe(indent)}: '{excerpt(row)}'")
        if exact:
            lines.append(
                "That first line occurs unchanged at line(s) "
                + ", ".join(str(n) for n in exact)
                + "; the difference is in a later line of old text."
            )
        if shifted:
            lines.append("That first line occurs with different leading whitespace:")
            lines.extend(shifted)
        if not exact and not shifted:
            lines.append("That first line does not occur as a whole line anywhere in the file.")
        if "\t" in old and "\t" not in content:
            lines.append("old text contains tabs but the file has none.")
        elif "\t" in content and "\t" not in old and shifted:
            lines.append("The file uses tabs; old text uses none.")
    # Short replacements (``x``, ``)``) occur by chance; only report distinctive text.
    if len(new.strip()) >= 8 and new in content:
        number = content.count("\n", 0, content.find(new)) + 1
        lines.append(
            f"The replacement text already appears in the file (starting on line {number}); "
            "this edit may already have been applied."
        )
    lines.extend(_closest_region_lines(content, old))
    lines.append(
        "Earlier edits (including ones in the same cell) may already have changed this file: "
        "re-read it with read() and retry only the edits that are not yet applied."
    )
    return "\n".join(lines)


_CLOSEST_MAX_FILE_LINES = 20_000  # bound the search work; larger files get no closest region
_CLOSEST_MAX_OLD_CHARS = 8_000
_CLOSEST_MIN_RATIO = 0.6
_CLOSEST_DIFF_ROWS = 8
# The search runs on the event loop, so past this many seconds the optional
# hint is skipped; the deadline is checked before every window.
_CLOSEST_MAX_SECONDS = 0.25
# A character ``ratio()`` is roughly quadratic (8,000 x 8,000 chars took ~3 s),
# so a window and ``old`` larger than this product of lengths (one call
# ~0.05 s) are compared line by line instead, which is cheap.
_CLOSEST_MAX_CHAR_CELLS = 1_500 * 1_500
# A line ``ratio()`` is quadratic in line counts when short lines repeat
# (4,000 x 4,000 identical lines took ~1.7 s, 700 x 700 ~0.05 s); past this
# product the deadline could not interrupt it, so the hint is skipped.
_CLOSEST_MAX_LINE_CELLS = 700 * 700


def _old_lines(old: str) -> list[str]:
    old_lines = old.split("\n")
    if old_lines and old_lines[-1] == "" and len(old_lines) > 1:
        old_lines.pop()  # old ends with a newline
    return old_lines


@hidden
def _closest_region(content: str, old: str) -> tuple[int, int, float] | None:
    """Where the file is most like ``old`` (difflib): 1-based (first, last, ratio), bounded.

    Slides a window of ``old``'s line count over the file and keeps the most
    similar one (at least 60%). None when nothing is close, or the search
    would cost too much.
    """
    old_lines = _old_lines(old)
    file_lines = content.split("\n")
    if (
        not old.strip()
        or len(old) > _CLOSEST_MAX_OLD_CHARS
        or len(file_lines) > _CLOSEST_MAX_FILE_LINES
    ):
        return None
    size = len(old_lines)
    wanted = "\n".join(old_lines)
    best_ratio, best_start = 0.0, -1
    chars = difflib.SequenceMatcher(None, autojunk=False)
    chars.set_seq2(wanted)
    by_line = difflib.SequenceMatcher(None, autojunk=False)
    by_line.set_seq2(old_lines)
    deadline = time.monotonic() + _CLOSEST_MAX_SECONDS
    for start in range(max(1, len(file_lines) - size + 1)):
        if time.monotonic() > deadline:
            return None  # too costly for an optional hint
        window_lines = file_lines[start : start + size]
        window = "\n".join(window_lines)
        if len(window) * len(wanted) <= _CLOSEST_MAX_CHAR_CELLS:
            matcher = chars
            matcher.set_seq1(window)
        else:  # a character ratio() this large could block the loop for seconds
            if len(window_lines) * size > _CLOSEST_MAX_LINE_CELLS:
                return None  # so could a line ratio() over this many short lines
            matcher = by_line
            matcher.set_seq1(window_lines)
        if matcher.real_quick_ratio() <= best_ratio or matcher.quick_ratio() <= best_ratio:
            continue
        ratio = matcher.ratio()
        if ratio > best_ratio:
            best_ratio, best_start = ratio, start
    if best_start < 0 or best_ratio < _CLOSEST_MIN_RATIO:
        return None
    return best_start + 1, min(best_start + size, len(file_lines)), best_ratio


@hidden
def _closest_region_lines(content: str, old: str) -> list[str]:
    """The closest region to ``old`` (``_closest_region``) and what differs, bounded.

    Lists at most eight differing lines, each escaped (tabs show as ``\\t``)
    and cut at 160 characters, and says when a line differs only in
    whitespace. Empty when nothing is close.
    """

    def excerpt(text: str) -> str:
        return _replace_diagnostic_excerpt(text, 0, len(text), 0, 160)

    found = _closest_region(content, old)
    if found is None:
        return []
    first, last, best_ratio = found
    old_lines = _old_lines(old)
    region = content.split("\n")[first - 1 : last]
    lines = [
        f"Closest region: lines {first}-{last} ({best_ratio:.0%} similar). What differs "
        "(file line: old text vs file):"
    ]
    rows: list[str] = []
    ops = difflib.SequenceMatcher(None, old_lines, region, autojunk=False).get_opcodes()
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        pairs = max(i2 - i1, j2 - j1)
        for k in range(pairs):
            o = old_lines[i1 + k] if i1 + k < i2 else None
            f = region[j1 + k] if j1 + k < j2 else None
            number = first + (j1 + k if f is not None else j2)
            if o is not None and f is not None:
                note = "  (whitespace only)" if o.split() == f.split() else ""
                rows.append(f"  line {number}: old '{excerpt(o)}'")
                rows.append(f"  {' ' * len(str(number))}       file '{excerpt(f)}'{note}")
            elif o is not None:
                rows.append(f"  near line {number}: old has '{excerpt(o)}'; the file does not")
            else:
                rows.append(f"  line {number}: file has '{excerpt(f)}'; old does not")
    shown = rows[: _CLOSEST_DIFF_ROWS * 2]
    lines.extend(shown)
    if len(rows) > len(shown):
        lines.append(f"  ... {len(rows) - len(shown)} more rows; read() the region")
    if len(rows) == 0:
        lines.append("  only line endings or trailing newlines differ")
    lines.append(
        f"To retry: read() lines {first}-{last} and copy old from it, or replace() that Match."
    )
    return lines


@hidden
def _ambiguous_replace_message(path: str, content: str, old: str, count: int) -> str:
    """At most five matches, 160 chars/source row, 12,000 chars/diagnostic.

    Coordinates are inclusive Python-character offsets in read_text() content;
    a line terminator belongs to its preceding line, including both CRLF chars.
    Two streaming boundary passes retain only coordinates and selected spans,
    never copies of entire lines, the old payload, or the file's line index.
    """
    path = _replace_diagnostic_excerpt(path, 0, len(path), 0, 160)
    header = f"old text matched {count} times in {path}. No file was changed."
    if not old:
        return (
            header + "\nThe old text is empty and matches every character boundary. "
            "Supply non-empty old text copied from the file."
        )

    line_break = r"\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]"
    breaks = re.finditer(line_break, content)
    boundary = next(breaks, None)
    line, line_start, search_start = 1, 0, 0
    shown = min(count, 5)
    samples: list[tuple[int, int, int, int, int]] = []
    wanted: set[int] = set()
    for _ in range(shown):
        position = content.find(old, search_start)
        coordinates = []
        # Inclusive end avoids a phantom matched line after a terminal newline.
        for offset in (position, position + len(old) - 1):
            while boundary is not None and boundary.end() <= offset:
                line += 1
                line_start = boundary.end()
                boundary = next(breaks, None)
            coordinates.append((line, offset - line_start + 1))
        (first, first_col), (last, last_col) = coordinates
        samples.append((position, first, first_col, last, last_col))
        wanted.update(range(max(1, first - 5), first))
        wanted.add(first)
        wanted.update(range(last, last + 6))
        search_start = position + len(old)

    spans: dict[int, tuple[int, int]] = {}
    start = 0
    last_wanted = max(wanted)
    # The final zero-width boundary covers a non-newline-terminated last line;
    # ignore it after a terminal separator (splitlines() has no phantom line).
    for number, boundary in enumerate(re.finditer(line_break + r"|\Z", content), 1):
        end = boundary.end()
        if number > last_wanted or start == end:
            break
        if number in wanted:
            spans[number] = (start, end)
        start = end

    rows = [
        (header, False),
        (
            "Match ranges (line:column, 1-based, inclusive; Python characters, not tab width). "
            "Terminators belong to the preceding line. > marks omitted matching text; "
            "escaped source, up to 5 lines before/after the entire match, "
            "plus unmatched boundary prefixes/suffixes at original columns. "
            "Source rows limited to 160 characters; diagnostic limited to 12000 characters.",
            False,
        ),
    ]

    def source_row(
        number: int,
        start: int,
        end: int,
        focus: int,
        boundary: str = "",
        column_origin: int = 1,
    ) -> None:
        # Trim only ordinary line endings for display, using the full span so
        # a boundary inside CRLF cannot expose either half of the terminator.
        line_start, display_end = spans[number]
        if content.endswith("\r\n", line_start, display_end):
            display_end -= 2
        elif content[display_end - 1] in "\r\n":
            display_end -= 1
        end = min(end, display_end)
        if boundary and start >= end:
            return
        focus = max(start, min(focus, end))
        label = f"  {number}| "
        if boundary:
            label += f"[{boundary} columns {column_origin}-{column_origin + end - start - 1}] "
        text = _replace_diagnostic_excerpt(
            content, start, end, focus, 160 - len(label), column_origin
        )
        rows.append((label + text if text else label[:-1], True))

    for index, (position, first, first_col, last, last_col) in enumerate(samples, 1):
        rows.append(
            (f"Match {index}: lines {first}-{last} ({first}:{first_col}-{last}:{last_col})", False)
        )

        for number in range(max(1, first - 5), first):
            start, end = spans[number]
            source_row(number, start, end, start)
        start, _ = spans[first]
        if start < position:
            source_row(first, start, position, position, "prefix")
        matching_lines = last - first + 1
        unit = "line" if matching_lines == 1 else "lines"
        rows.append(
            (
                f"> [{matching_lines} matching {unit} omitted; identical to the supplied old text]",
                False,
            )
        )
        _, end = spans[last]
        suffix_start = position + len(old)
        if suffix_start < end:
            source_row(last, suffix_start, end, suffix_start, "suffix", last_col + 1)
        for number in range(last + 1, last + 6):
            if number in spans:
                start, end = spans[number]
                source_row(number, start, end, start)
    rows.append(
        (f"Showing {shown} of {count} matches; {count - shown} more matches not shown.", False)
    )
    rows.append(
        (
            "It must match exactly once — add surrounding context to old text to make it unique. "
            "Use read() to inspect the reported lines before retrying.",
            False,
        )
    )
    # Keep all five headers and omission placeholders even if the global budget is hit.
    # Omit whole context rows, not fragments of escaped characters.
    total = sum(len(text) + 1 for text, _ in rows) - 1
    if total > 12_000:
        omitted = 0
        for index in range(len(rows) - 1, -1, -1):
            text, context = rows[index]
            if context:
                total -= len(text) + 1
                del rows[index]
                omitted += 1
            if total <= 12_000 - 80:
                break
        rows.append(
            (f"... {omitted} context lines omitted (12000-character diagnostic limit).", False)
        )
    return "\n".join(text for text, _ in rows)


def _has_unquoted_pipe(cmd: str) -> bool:
    """True if cmd contains a shell pipe ``|`` outside of quotes."""
    in_single = in_double = False
    for ch in cmd:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "|" and not in_single and not in_double:
            return True
    return False


# Pipes that merely truncate output without mangling line structure.
_SAFE_TAIL_PIPE = re.compile(r"\|\s*(head|tail)(\s+-[0-9n]+)?\s*$")


# Pattern: find ... | xargs grep ... (content search via xargs)
_XARGS_GREP = re.compile(r"find\s+.+\|\s*xargs\s+grep")


def is_pure_search_command(cmd: str) -> bool:
    """True iff ``cmd`` is a bare grep/rg/egrep whose matches map 1:1 to lines.

    Also detects `find ... | xargs grep -n ...` which produces the same
    filename:lineno:content format as grep -rn.

    Conservative by design: anything that could make grep and rg disagree, or
    that mangles the output columns, returns False so the caller attaches no
    matches. This is the gate that keeps the feature fail-closed.
    """
    c = cmd.strip()
    # Strip shell prefix commands: "cd /path &&", "pushd /x &&", etc.
    if "&&" in c:
        c = c.split("&&")[-1].strip()
    # Strip safe tail pipes (| head -N, | tail -N) before checking.
    c_no_tail = _SAFE_TAIL_PIPE.sub("", c).strip()
    # Detect "find ... | xargs grep ..." — extract the grep portion
    if _XARGS_GREP.search(c_no_tail):
        xargs_idx = c_no_tail.find("xargs grep")
        grep_part = "grep" + c_no_tail[xargs_idx + len("xargs grep") :]
        # Strip any trailing | head/tail from the grep part
        grep_part = _SAFE_TAIL_PIPE.sub("", grep_part).strip()
        # Check for anchor-breaking flags on the grep portion
        for cluster in re.findall(r"(?:^|\s)-([A-Za-z]+)", grep_part):
            if set(cluster) & _ANCHOR_BREAKING_FLAGS:
                return False
        # Must have -n somewhere for line numbers
        has_n = any("n" in cl for cl in re.findall(r"(?:^|\s)-([A-Za-z]+)", grep_part))
        return has_n
    if not _SEARCH_HEAD.match(c_no_tail):
        return False
    # A pipe to anything that reshapes lines/columns invalidates anchors.
    if _MANGLING_PIPE.search(c_no_tail):
        return False
    # A real shell pipe (outside quotes) that isn't head/tail — refuse.
    if _has_unquoted_pipe(c_no_tail):
        return False
    # Long-form anchor-breaking flags.
    if any(flag in c_no_tail for flag in _LONG_ANCHOR_BREAKING):
        return False
    # Short-flag clusters: -rnP, -o, -A2, etc. Inspect each cluster's letters.
    for cluster in re.findall(r"(?:^|\s)-([A-Za-z]+)", c_no_tail):
        if set(cluster) & _ANCHOR_BREAKING_FLAGS:
            return False
    return True


_REPLACE_OVERSIZE_HINT = (
    "Replacing text requires rebuilding the file. To edit a file this "
    "large, construct ShellTools(max_file_bytes=...)."
)


# The RUN_COMMAND fix hint (nooa.errors.hints) of an agent that holds ShellTools as self.shell.
SHELL_RUN_HINT = (
    'run the command with `await self.shell.run("...")` '
    "(result has .stdout, .stderr and .returncode)"
)


class ShellTools(Skill):
    """
    Persistent shell + file ops, with grep that hands you editable Match objects.

    For shell commands and file operations:
    Always use these four methods rather than Python builtins:
        run(command, stdin=, timeout=, cwd=)  — shell command (cd/env persist)
        read(path, lines=)             — view a file/region -> Match
        replace(match_or_path, ...)    — edit at a Match anchor, or by unique string
        write_file(path, content)      — create/overwrite a file

    Commands are asynchronous: use ``await shell.run(...)``. Configure the
    instance with ``ShellTools(default_timeout=300)``; the library default is
    30 seconds. Both run() and run_stream() inherit ``default_timeout`` when
    ``timeout`` is omitted or None. Pass ``timeout=600`` to override one call.
    A shell command's own ``timeout`` utility does not extend this outer limit.

    Inspect ``result.returncode`` and ``result.timed_out`` before treating output
    as a completed command. ``result.stdout`` and ``result.stderr`` retain partial
    output after a timeout; partial output is not evidence of successful completion.
    Timeouts return a result, not an exception. Printed timeout results include
    ``timed_out=True`` and the effective ``timeout_seconds``.

    File reads are bounded. A ranged read consumes only that range, however
    large the file is. Reading or replacing a whole file is capped by
    ``max_file_bytes`` (8 MiB by default, raise it per instance:
    ``ShellTools(cwd=..., max_file_bytes=...)``) and raises above the cap
    rather than loading the file.

    Grep that you can edit from directly. When run() executes a plain search
    (grep/rg/egrep), the result still prints the EXACT bytes your command
    produced — and it also carries ``.matches``, a list of Match objects you can
    pass straight to replace(). No re-grep, no parsing the text yourself::

        r = await shell.run("grep -rn 'def foo' src/")
        print(r)                          # byte-accurate grep output, unchanged
        await shell.replace(r.matches[0], new_code)   # edit the first hit

    ``r.matches`` is ``None`` (not an error — just "no structured anchors") when
    the command isn't a verifiable plain search: anything piped into
    sed/awk/cut/sort/head, context/count/only-matching/files-only flags
    (-A/-B/-C/-c/-o/-l), PCRE (-P), or grep without -n. In those cases use the
    text in ``r``/``r.stdout`` as usual. The matches are attached ONLY when they
    provably equal what your own grep reported — so they are never wrong, only
    sometimes absent.

    Editing without a search — view a region, then replace it (no copy-paste of
    the old text, so no quoting/escaping mistakes)::

        region = await shell.read("f.py", lines=(10, 25))  # -> Match
        print(region)                                       # numbered lines
        await shell.replace(region, new_code)               # exact-anchor edit

    Running scripts — pass the payload as ``stdin=`` instead of embedding quotes
    in an inline ``python -c "..."`` (which is the #1 source of syntax errors)::

    """

    default_timeout: Annotated[
        float,
        spec(
            description="Default command timeout in seconds; run/run_stream timeout= overrides it."
        ),
    ] = 30.0

    def __init__(
        self,
        cwd: str = ".",
        init_command: str | None = None,
        *,
        default_timeout: float = 30.0,
        keep_background_on_close: bool = False,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        _directory: PinnedDirectory | None = None,
        **kwargs: Any,
    ):
        if (
            isinstance(default_timeout, bool)
            or not math.isfinite(default_timeout)
            or default_timeout <= 0
        ):
            raise ValueError("default_timeout must be a positive finite number of seconds")
        if (
            isinstance(max_file_bytes, bool)
            or not isinstance(max_file_bytes, int)
            or max_file_bytes <= 0
        ):
            raise ValueError("max_file_bytes must be a positive whole number of bytes")
        super().__init__(**kwargs)
        self.default_timeout = float(default_timeout)
        self._directory = _directory
        self.cwd = _directory.source if _directory else Path(cwd).resolve()
        # Ceiling for reads and replacements that need a whole file at once.
        # Ranged reads and anchor harvesting are bounded by construction and
        # are not limited by this. Raise it to work on files above the default.
        self.max_file_bytes: int = max_file_bytes
        # Construct the session eagerly (it starts lazily on first run) so a
        # consumer wired at construction time — e.g. RepoTools(session=shell.session)
        # in a host — shares this shell's bash session instead of capturing None.
        # ``init_command`` (if given) runs once on session start, before any user
        # command, to set up the environment (e.g. activate a conda env).
        # ``keep_background_on_close`` lets background jobs outlive close().
        self._session: BashSession = BashSession(
            cwd=str(self.cwd),
            _directory=_directory,
            init_command=init_command,
            keep_background_on_close=keep_background_on_close,
        )

    def __repr__(self) -> str:
        return f"ShellTools(cwd={self.cwd!s}, default_timeout={self.default_timeout!r})"

    @property
    @hidden
    def session(self) -> BashSession:
        """The underlying persistent bash session (shared with e.g. RepoTools)."""
        return self._session

    async def _get_session(self) -> BashSession:
        await self._session.start()  # returns at once when already started
        return self._session

    @hidden
    def attach(self, agent: Any) -> None:
        """Installed on an agent: its class gets :data:`SHELL_RUN_HINT`, unless it has a hint."""
        super().attach(agent)
        if agent is not None and not has_own_hint(RUN_COMMAND, agent):
            register_hint(RUN_COMMAND, SHELL_RUN_HINT, owner=type(agent))

    @hidden
    async def close(self) -> None:
        """Terminate the underlying bash session owned by this shell."""
        await self._session.close()

    def _resolve_path(self, path: str) -> Path:
        """Resolve a file-operation path relative to cwd when not absolute."""
        candidate = self.cwd / path
        return self._directory.resolve(candidate) if self._directory else candidate.resolve()

    @property
    def _opener(self):
        return self._directory.opener if self._directory else None

    @contextmanager
    def _capture_read(self, resolved: Path):
        if self._directory is None:
            yield None, None
        else:
            with select_file(resolved, self._directory) as selected:
                # Each read has its own offset, even for Matches sharing the same identity pin.
                yield selected.retain(), selected.read_opener

    async def run(
        self,
        command: Annotated[str, spec(description="Shell command to execute")],
        *,
        stdin: Annotated[
            str | None, spec(description="Text piped to stdin (replaces heredocs)")
        ] = None,
        timeout: Annotated[
            float | None,
            spec(description="Max seconds; None inherits this shell's default_timeout."),
        ] = None,
        cwd: Annotated[
            str | Path | None,
            spec(
                description=(
                    "Run this one command in this directory (relative to the shell's "
                    "directory, or absolute) without changing the shell's directory"
                )
            ),
        ] = None,
    ) -> ShellResult:
        """
        Run a shell command in the persistent session (cd/env/cwd survive).

        Pass a payload as stdin= instead of heredocs. Result is a str subclass
        with .stdout / .stderr / .returncode / .success / .timed_out.
        A timeout preserves partial output and reports the effective .timeout_seconds.

        If the command is a pure search (grep/rg/egrep, no mangling pipe or
        anchor-dropping flag), the result also carries .matches — a list of
        Match objects you can pass straight to replace(). The printed output is
        always the exact bytes your command produced. If staged Match handles run
        out, or a hit's line number means another line in a Match, .matches is
        None and .stderr explains what to do.

        Args:
            command: Shell command to execute.
            stdin: Text piped to stdin (no quoting needed).
            timeout: Max seconds before timeout; None uses this instance's default_timeout.
            cwd: Directory for this command only; the shell returns to its own.
        """
        timeout = self.default_timeout if timeout is None else timeout
        session = await self._get_session()
        run_cmd = self._with_stdin(self._in_directory(command, cwd), stdin)
        out_text, err_text, code, timed_out = await session.run_texts_with_timeout_flag(
            run_cmd, timeout=timeout
        )
        stdout, stderr = render_output(out_text).strip(), render_output(err_text).strip()
        if note := self._ended_shell_note(session):
            stderr = f"{stderr}\n{note}" if stderr else note
            err_text = self._noted(err_text, note)
        # Track cwd changes for read/replace/write_file path resolution
        pwd_out, _, _, _ = await session.run_with_timeout_flag("pwd", timeout=5.0)
        if pwd_out.strip():
            self.cwd = Path(pwd_out.strip())

        matches: list[Match] | None = None
        # Match anchors are harvested from the shell's directory, so a search run
        # elsewhere gets none rather than anchors that could point at wrong files.
        _is_search = stdin is None and cwd is None and is_pure_search_command(command)
        if _is_search:
            try:
                matches = await self._harvest_matches(command, stdout)
            except MatchPinLimitError as error:
                diagnostic = f"No edit anchors: {error}, or narrow the search to fewer files."
                stderr = f"{stderr}\n{diagnostic}" if stderr else diagnostic
                err_text = self._noted(err_text, diagnostic)
            except _UncountedLineBreakError as error:
                diagnostic = f"No edit anchors: {error}"
                stderr = f"{stderr}\n{diagnostic}" if stderr else diagnostic
                err_text = self._noted(err_text, diagnostic)

        if matches:
            print(
                f"# self.shell.run({command!r:.60}) found {len(matches)} match(es).\n"
                "# Edit directly: m = <result>.matches[0]; "
                "await self.shell.replace(m, new_text)"
            )

        return ShellResult(
            stdout=stdout,
            stderr=stderr,
            returncode=code,
            timed_out=timed_out,
            timeout_seconds=timeout,
            matches=matches,
            stdout_text=out_text,
            stderr_text=err_text,
        )

    async def run_stream(
        self,
        command: Annotated[str, spec(description="Shell command to execute")],
        *,
        stdin: Annotated[
            str | None, spec(description="Text piped to stdin (replaces heredocs)")
        ] = None,
        timeout: Annotated[
            float | None,
            spec(description="Max seconds; None inherits this shell's default_timeout."),
        ] = None,
        cwd: Annotated[
            str | Path | None,
            spec(
                description=(
                    "Run this one command in this directory (relative to the shell's "
                    "directory, or absolute) without changing the shell's directory"
                )
            ),
        ] = None,
    ) -> AsyncIterator[StreamEvent | StreamDone]:
        """Stream command output line-by-line as it arrives, ending with a done event.

        Yields ``StreamEvent`` chunks (``.kind`` is "stdout"/"stderr", ``.text``
        the chunk) incrementally, then a final ``StreamDone`` (``.returncode``,
        ``.timed_out``) once the command completes. Runs in the persistent
        session, like ``run``. Pass a payload as ``stdin=`` instead of heredocs.
        If the command ended the shell (``exit``, errexit, a kill), the last
        "stderr" event is a note that says so, as in ``run``'s stderr.

        Consume output directly and check the final exit status::

            async for event in self.shell.run_stream("make test"):
                if event.kind == "done":
                    print("exit:", event.returncode, "timed out:", event.timed_out)
                else:
                    print(event.text, end="")

        Args:
            command: Shell command to execute.
            stdin: Text piped to stdin (no quoting needed).
            timeout: Max seconds before timeout; None uses this instance's default_timeout.
            cwd: As for run().
        """
        timeout = self.default_timeout if timeout is None else timeout
        session = await self._get_session()
        run_cmd = self._with_stdin(self._in_directory(command, cwd), stdin)
        timed_out = False
        exit_code = 0
        async for stream_name, chunk in session.run_stream(run_cmd, timeout=timeout):
            if stream_name == "__done__":
                parts = chunk.split(",")
                exit_code = int(parts[0])
                timed_out = bool(int(parts[1])) if len(parts) > 1 else False
                break
            yield StreamEvent(kind=stream_name, text=chunk)
        if note := self._ended_shell_note(session):
            yield StreamEvent(kind="stderr", text=f"{note}\n")
        yield StreamDone(kind="done", returncode=exit_code, timed_out=timed_out)

    @staticmethod
    def _noted(text: Text, note: str) -> Text:
        """``text`` followed by a ShellTools ``note``, as ``ShellResult.stderr`` shows it.

        The note is not command output: ``length`` grows by exactly the note, so
        ``omitted`` stays the command's own count, and a cut ``Text`` keeps the
        note in its tail, where a terminal card still shows it.
        """
        if text.length:
            note = "\n" + note
        grown = text.length + len(note)
        if text.complete:
            return dataclasses.replace(text, head=text.head + note, length=grown)
        return dataclasses.replace(text, tail=text.tail + note, length=grown)

    @staticmethod
    def _ended_shell_note(session: BashSession) -> str | None:
        """The stderr note for a command that ended the shell; None if the shell still runs.

        Read it when the command returns: the next command starts a fresh bash.
        """
        if not session.bash_ended():
            return None
        left = len(session.left_running())
        return (
            "[the command ended the shell (exit, errexit or a kill); the next command "
            "starts a new one: environment and shell variables are lost"
            + (f"; {left} process(es) it started are still running" if left else "")
            + "]"
        )

    @staticmethod
    def _in_directory(command: str, cwd: str | Path | None) -> str:
        """Run ``command`` in ``cwd`` in the session's own shell, then return.

        Not a subshell, so exported variables and other shell state persist as
        for any command; only the directory goes back to where it was. ``CDPATH``
        is cleared for the ``cd`` so a relative ``cwd`` is the shell directory's
        child. If the ``cd`` fails, its error text and status are the result and
        the command does not run. The newline before ``}`` keeps a trailing
        comment in ``command`` from swallowing the closing brace.
        """
        if cwd is None:
            return command
        return (
            "__nooa_back=$PWD; "
            f"if CDPATH= cd -- {shlex.quote(str(cwd))}; then {{ {command}\n}}; "
            '__nooa_rc=$?; cd -- "$__nooa_back"; else __nooa_rc=$?; fi; '
            "( exit $__nooa_rc )"
        )

    @staticmethod
    def _with_stdin(command: str, stdin: str | None) -> str:
        """Wrap a command so ``stdin`` is fed via a base64'd tempfile (no quoting).

        The command runs in a ``{ ...; }`` group, not a subshell, so ``cd``,
        exports and other shell state persist as for any command. The
        redirection lasts for the group only; the session then reads its own
        commands again. The newline before ``}`` keeps a trailing comment in
        ``command`` from swallowing the closing brace.
        """
        if stdin is None:
            return command
        import base64

        b64 = base64.b64encode(stdin.encode()).decode()
        return (
            f"__nemo_in=$(mktemp); base64 -d <<<'{b64}' > $__nemo_in; "
            f"{{ {command}\n}} < $__nemo_in; __nemo_rc=$?; rm -f $__nemo_in; "
            f"( exit $__nemo_rc )"
        )

    async def _harvest_matches(self, command: str, displayed_stdout: str) -> list[Match] | None:
        """Run the rg --json equivalent and parse anchors — fail-closed.

        Returns a list of Match (possibly empty) only if the rg run succeeds and
        the set of (path, line) anchors it reports is consistent with the lines
        the agent's own command printed. On any doubt, returns None.
        """
        # Strip shell prefix (cd ... &&) and safe tail pipes (| head/tail)
        cmd = command.strip()
        if "&&" in cmd:
            cmd = cmd.split("&&")[-1].strip()
        cmd = _SAFE_TAIL_PIPE.sub("", cmd).strip()
        # For "find ... | xargs grep ...", extract the grep portion
        if _XARGS_GREP.search(cmd):
            xargs_idx = cmd.find("xargs grep")
            cmd = "grep" + cmd[xargs_idx + len("xargs grep") :]
        try:
            pattern, paths, ignore_case, fixed = self._parse_search(cmd)
        except Exception:
            return None
        if pattern is None:
            return None

        args = ["rg", "--json", "-n", "--no-ignore"]
        if ignore_case:
            args.append("-i")
        if fixed:
            args.append("-F")
        args += ["--", pattern, *(paths or ["."])]
        rg_cmd = " ".join(shlex.quote(a) for a in args)
        # Find rg: try PATH, then common overlay/venv locations
        rg_cmd = "PATH=/opt/harbor/cpython312/bin:/opt/harbor/bin:$PATH " + rg_cmd

        session = await self._get_session()
        try:
            rg_out, _rg_err, rg_code, _timed = await session.run_with_timeout_flag(
                rg_cmd, timeout=30.0
            )
        except Exception:
            return None
        # rg: 0 = matches, 1 = no matches. Anything else (bad regex, no rg) -> bail.
        if rg_code not in (0, 1):
            return None

        anchors: list[tuple[str, int]] = []
        # Each path contributes only its matched lines and, for staged files,
        # one shared capture handle regardless of the number of hits.
        file_cache: dict[str, tuple[Path, CapturedFile | None, dict[int, str]]] = {}
        for raw in rg_out.splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                d = json.loads(raw)
            except json.JSONDecodeError:
                return None  # malformed JSON stream — don't guess
            if d.get("type") != "match":
                continue
            data = d["data"]
            mpath = data["path"]["text"]
            if mpath.startswith("./"):
                mpath = mpath[2:]
            line_no = data["line_number"]
            anchors.append((mpath, line_no))

        # Cross-check: every anchor line must correspond to a line the agent's
        # displayed output reported (when that output is the standard file:line:
        # format). If the displayed output isn't in that shape, we can't verify
        # -> attach nothing.
        #
        # Single explicit file: grep omits the filename, so its output is
        # ``line:...`` (no path). The path is known a priori from the parsed
        # command, so pass it in to let line-only output reconcile against the
        # one file we searched.
        single_file = paths[0] if len(paths) == 1 and not paths[0].endswith("/") else None
        if single_file and single_file.startswith("./"):
            single_file = single_file[2:]
        displayed = self._displayed_anchor_lines(displayed_stdout, single_file=single_file)
        if displayed is None:
            # The command's own output isn't in verifiable file:line: form
            # (e.g. grep without -n). Can't cross-check -> attach nothing.
            return None

        # Reconciliation. Normally the displayed anchors must EQUAL the rg
        # anchors. But a safe ``| head -N`` / ``| tail -N`` truncates the
        # *display* to a prefix/suffix of the full result set, so the agent saw
        # fewer lines than rg reports. When such a tail pipe was present, accept
        # displayed ⊆ rg-anchors (subset) and attach only the lines the agent
        # actually saw — every one of which is still a real, verified rg match,
        # so the anchors are never wrong, only fewer. Without a tail pipe we keep
        # strict equality (any mismatch means the output was reshaped -> bail).
        anchor_set = {(p, n) for p, n in anchors}
        truncated = bool(_SAFE_TAIL_PIPE.search(command.strip()))
        if truncated:
            if not displayed <= anchor_set:
                # Displayed lines that rg didn't report -> output was reshaped,
                # not merely truncated. Can't trust it -> bail.
                return None
            # Attach only what the agent saw, in the order rg reported them.
            keep = [(p, n) for (p, n) in anchors if (p, n) in displayed]
        elif anchor_set != displayed:
            return None
        else:
            keep = anchors

        # Fetch only the anchored lines. A search hit near the end of a very
        # large file used to pull that whole file into memory to quote one
        # line of it, and the agent never asked for a read — any grep could
        # trigger it. Cost now scales with the number of anchors instead.
        wanted: dict[str, set[int]] = {}
        for mpath, line_no in keep:
            wanted.setdefault(mpath, set()).add(line_no)

        for mpath, line_nos in wanted.items():
            try:
                resolved = self._resolve_path(mpath)
                with self._capture_read(resolved) as (captured, opener):
                    lines = read_specific_lines(
                        resolved, line_nos, max_line_chars=self.max_file_bytes, opener=opener
                    )
                    file_cache[mpath] = resolved, captured, lines
            except MatchPinLimitError:
                raise  # Report why no anchors are attached without losing the search output.
            except (OSError, ValueError):
                # Includes FileTooLargeError. Harvesting is fail-closed by
                # design: no anchors is a supported outcome, a wrong anchor
                # is not.
                return None

        out: list[Match] = []
        for mpath, line_no in keep:
            resolved, captured, lines = file_cache[mpath]
            line = lines.get(line_no)
            if line is None:
                raise _UncountedLineBreakError(
                    f"line {line_no} of {mpath} is numbered differently by read(). The file has "
                    "a line break that grep does not count, such as a form feed or a lone "
                    "carriage return (or it changed during the search). Find the text with "
                    "read() and pass that region to replace()."
                )
            out.append(
                Match(
                    mpath,
                    line_no,
                    line_no,
                    line,
                    resolved_path=resolved,
                    _file=captured,
                )
            )
        return out

    @staticmethod
    def _displayed_anchor_lines(
        stdout: str, *, single_file: str | None = None
    ) -> set[tuple[str, int]] | None:
        """Parse `path:line:...` from the agent's own output, or None if not that shape.

        Returns the set of (path, line) the command itself reported. Used to
        verify the rg anchors match what the agent saw.

        ``single_file`` is the one explicit file the search targeted, if any.
        grep omits the filename when searching a single file, so its output is
        ``line:...`` (no path); when we know that file a priori we accept the
        line-only form and attribute every line to ``single_file``. Without it,
        line-only output (e.g. grep without -n, or an unknowable path) returns
        None -> unverifiable.
        """
        found: set[tuple[str, int]] = set()
        any_line = False
        for ln in stdout.splitlines():
            any_line = True
            m = re.match(r"^(?:\./)?([^:]+):(\d+):", ln)
            if m:
                found.add((m.group(1), int(m.group(2))))
            elif single_file is not None:
                # Single-file grep: "line:content" with no path. Attribute it
                # to the known file so it reconciles with the rg anchors.
                lm = re.match(r"^(\d+):", ln)
                if lm:
                    found.add((single_file, int(lm.group(1))))
        if not any_line:
            return set()  # no output -> no matches, verifiable as empty
        if not found:
            return None  # output present but not file:line: shape -> can't verify
        return found

    @staticmethod
    def _parse_search(command: str) -> tuple[str | None, list[str], bool, bool]:
        """Extract (pattern, paths, ignore_case, fixed) from a grep/rg command.

        Best-effort, conservative: returns (None, ...) if the structure is
        anything we don't confidently understand, so harvesting is skipped.
        """
        toks = shlex.split(command)
        if not toks or toks[0] not in ("grep", "egrep", "rg"):
            return None, [], False, False
        ignore_case = False
        fixed = toks[0] == "egrep" and False
        pattern: str | None = None
        paths: list[str] = []
        i = 1
        positional: list[str] = []
        while i < len(toks):
            t = toks[i]
            if t == "--":
                positional.extend(toks[i + 1 :])
                break
            if t.startswith("-") and len(t) > 1:
                # long flags we understand
                if t in ("--ignore-case",):
                    ignore_case = True
                elif t in ("--fixed-strings",):
                    fixed = True
                elif t.startswith("--"):
                    # unknown long flag with potential value — bail to be safe
                    return None, [], False, False
                else:
                    letters = t[1:]
                    for ch in letters:
                        if ch == "i":
                            ignore_case = True
                        elif ch == "F":
                            fixed = True
                        elif ch in ("r", "R", "n", "H"):
                            pass  # recursive / line-number / with-filename: harmless
                        else:
                            return None, [], False, False
                i += 1
                continue
            positional.append(t)
            i += 1
        if not positional:
            return None, [], False, False
        pattern = positional[0]
        paths = positional[1:]
        return pattern, paths, ignore_case, fixed

    async def read(
        self,
        path: Annotated[str, spec(description="File path (relative to cwd or absolute)")],
        lines: Annotated[
            tuple[int, int] | None,
            spec(description="(start, end) 1-indexed inclusive, or None for whole file"),
        ] = None,
    ) -> Match:
        """
        Read a file (or line range) -> Match object.

        Print the Match to see numbered lines. Pass any Match to replace() for editing.
        Slice with match[start:end] to narrow the region.

        Args:
            path: File path (relative to cwd or absolute).
            lines: Optional (start, end) range, 1-indexed inclusive.

        Returns:
            Match with .text, .numbered, .path, .start, .end.

        Raises:
            FileTooLargeError: Whole-file read over ``max_file_bytes``.
            ValueError: Too many distinct staged file handles retained; release older Matches.
        """
        resolved = self._resolve_path(path)
        with self._capture_read(resolved) as (captured, opener):
            if lines is not None:
                start, end = lines
                start = max(1, start)
                text, clamped_end = read_line_range(
                    resolved, start, end, max_line_chars=self.max_file_bytes, opener=opener
                )
                return Match(
                    str(path),
                    start,
                    clamped_end,
                    text,
                    resolved_path=resolved,
                    _file=captured,
                )

            content = read_whole_file_checked(
                resolved,
                self.max_file_bytes,
                opener=opener,
                hint=(
                    "Read a region instead: read(path, lines=(start, end)). To allow "
                    "whole-file reads this large, construct "
                    "ShellTools(max_file_bytes=...)."
                ),
            )
            total = len(content.splitlines(keepends=True))
            return Match(str(path), 1, total, content, resolved_path=resolved, _file=captured)

    async def replace(
        self,
        target: Annotated[
            Any, spec(description="A Match (from read() or run().matches) or a file path string")
        ],
        old_or_new: Annotated[
            str,
            spec(
                description="For Match: replacement text. For path: text to find (must be unique)"
            ),
        ] = "",
        new: Annotated[
            str | None, spec(description="For path: replacement text. Leave None for Match.")
        ] = None,
    ) -> FileWrite:
        """
        Edit a file — two forms:

        1. replace(match, new_text) — replace the Match's line region.
        2. replace(path, old, new)  — old must match exactly once in a regular file.
           new="" deletes. The read and write within this call check file identity;
           the path carries no identity from a previous Match.

        Text outside the replaced region keeps its exact bytes, line endings
        included. Write line breaks as \\n: they become those of the replaced text,
        or of the file when that text has none.

        Both forms rebuild the file, so both are capped at ``max_file_bytes``
        (8 MiB by default) and raise above it instead of loading the file.

        A Match replaces its entire line region, not a substring within it.
        Stale or invalid anchors raise StaleMatchError without writing; re-read or
        re-search and recompute the Match. Anchors are never relocated. This is
        a pre-write check, not a lock against concurrent external writers. A staged
        Match also checks that its path still selects the file originally read.
        Supplying new with a Match is an error; use the path form for old -> new.

        Args:
            target: A Match or file path string.
            old_or_new: For Match: the new text. For path: old text to find.
            new: Only for path form: the replacement text.

        Raises:
            FileTooLargeError: The file is over ``max_file_bytes``.
        """
        if isinstance(target, Match):
            if new is not None:
                raise ValueError(
                    "replace(match, old, new) is ambiguous and no file was changed. "
                    "A Match takes only the full replacement text for its entire line region: "
                    "replace(match, new_text). Use this form for an identity-checked staged edit. "
                    "For a substring replacement, use replace(path, old, new). Passing "
                    "match.resolved_path keeps the pathname, not the captured file identity. "
                    "This guard prevents silently overwriting the whole matched region "
                    "(possibly the entire file) with the old text."
                )
            new_text = old_or_new
            resolved = Path(target.resolved_path)
            opener = target._checked_opener if target._file else None
            try:
                raw = read_whole_file_checked(
                    resolved,
                    self.max_file_bytes,
                    hint=_REPLACE_OVERSIZE_HINT,
                    newline="",
                    opener=opener,
                )
            except FileNotFoundError:
                raise StaleMatchError(target, None, "file no longer exists") from None
            content = _normalize_newlines(raw)
            all_lines = content.splitlines(keepends=True)
            # Compare at the captured range only; never find/relocate matching text.
            # read(), search harvesting and Match slicing use this same normalized
            # text representation, including line terminators and missing EOF newline.
            integer_range = type(target.start) is int and type(target.end) is int
            empty_file_anchor = (
                integer_range
                and target.start == 1
                and target.end == 0
                and target.text == ""
                and content == ""
            )
            if not empty_file_anchor:
                if not integer_range or target.start < 1 or target.end < target.start:
                    raise StaleMatchError(target, None, "invalid captured line range")
                current = "".join(all_lines[target.start - 1 : target.end])
                if target.end > len(all_lines):
                    raise StaleMatchError(target, current, "captured line range is out of bounds")
                if current != target.text:
                    # Where the captured text is now, if it moved (the anchor is not relocated).
                    found = await asyncio.to_thread(_closest_region, content, target.text)
                    hint = ""
                    if found is not None:
                        first, last, ratio = found
                        hint = (
                            f"The captured text is now closest to lines {first}-{last} "
                            f"({ratio:.0%} similar); read() those lines for a fresh Match."
                        )
                    raise StaleMatchError(
                        target, current, "captured text no longer matches", hint=hint
                    )

            start = sum(map(len, all_lines[: target.start - 1]))
            end = start + len(target.text)
            # Keep the file newline-terminated when the replaced region
            # reaches end-of-file and the original content ended with a
            # newline — otherwise the edit silently strips the final byte.
            reaches_end = target.end >= len(all_lines)
            ended_with_newline = content.endswith("\n")
            if new_text and not new_text.endswith("\n") and (not reaches_end or ended_with_newline):
                new_text += "\n"
            new_content = _splice(raw, start, end, new_text)
            with open(resolved, "w", encoding="utf-8", newline="", opener=opener) as stream:
                stream.write(new_content)

            diff = f"--- a/{target.path}\n+++ b/{target.path}\n"
            diff += f"@@ -{target.start},{target.end - target.start + 1} @@\n"
            return FileWrite(
                path=target.path,
                message=f"Edited {target.path} (replaced lines {target.start}-{target.end})",
                diff=diff,
                new_text=new_text,
            )

        elif isinstance(target, str):
            if new is None:
                raise ValueError(
                    "replace(path, old, new) requires 3 arguments. "
                    "Did you mean replace(match, new_text)?"
                )
            old_text = old_or_new
            resolved = self._resolve_path(target)
            with select_file(resolved, self._directory, regular_only=True) as selected:
                raw = read_whole_file_checked(
                    resolved,
                    self.max_file_bytes,
                    hint=_REPLACE_OVERSIZE_HINT,
                    newline="",
                    opener=selected.read_opener,
                )
                content = _normalize_newlines(raw)

                count = content.count(old_text)
                if count == 0:
                    # The closest-region search is CPU work: run it off the event loop so
                    # jobs, Shells and children keep running while the hint is built.
                    message = await asyncio.to_thread(
                        _not_found_replace_message, target, resolved, content, old_text, new
                    )
                    raise ValueError(message)
                if count > 1:
                    raise ValueError(_ambiguous_replace_message(target, content, old_text, count))

                start = content.index(old_text)
                new_content = _splice(raw, start, start + len(old_text), new)
                with open(
                    resolved, "w", encoding="utf-8", newline="", opener=selected.checked_opener
                ) as stream:
                    stream.write(new_content)

            return FileWrite(
                path=target,
                message=f"Edited {target}",
                diff=f"--- a/{target}\n+++ b/{target}",
                new_text=new,
            )
        else:
            raise TypeError(f"target must be a Match or file path str, got {type(target).__name__}")

    async def write_file(
        self,
        path: Annotated[str, spec(description="File path (relative to cwd or absolute)")],
        content: Annotated[str, spec(description="Full file content")],
    ) -> FileWrite:
        """
        Create or overwrite a file with content (no shell quoting needed).

        Args:
            path: File path (relative to cwd or absolute).
            content: Full file content.
        """
        resolved = self._resolve_path(path)
        if self._directory:
            self._directory.mkdir_parents(resolved.parent)
        else:
            resolved.parent.mkdir(parents=True, exist_ok=True)
        with open(resolved, "w", encoding="utf-8", opener=self._opener) as stream:
            stream.write(content)
        line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        return FileWrite(
            path=path,
            message=f"Created {path} ({line_count} lines)",
            new_text=content,
        )
