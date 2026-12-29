# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A terminal card's omitted count is the command's, not the shell result's (#686).

``ActivityShellTools.run`` used to cut the string the shell had already cut,
so the card counted the shell's own marker line as output and reported far
fewer omitted characters than the command printed. Every check below compares
the card's marker with the original output.
"""

import pytest
from nooa_cli.coding.activity import ActivityShellTools, TerminalCommandOutput

from nooa.config import TruncationConfig, effective
from nooa.runtime.event_manager import EventManager
from nooa.snapshot import Overflow, Text, cut, render_output
from nooa.tools import ShellTools
from nooa.tools.shell_tools import ShellResult

SHELL_LIMIT = effective(TruncationConfig).capture.max_shell_output
CARD_LIMIT = SHELL_LIMIT // 2  # the CLI card keeps half the shell's limit


def _observed(shell):
    events = []
    manager = EventManager()
    manager.on("*", events.append)
    return ActivityShellTools(shell=shell, event_manager=manager), events


def _card(events):
    return next(e for e in events if isinstance(e, TerminalCommandOutput))


def _marker(omitted: int) -> str:
    return f"[... {omitted:,} chars omitted"


async def _run(shell, method: str, script: str) -> None:
    if method == "run":
        await shell.run("python3 -", stdin=script)
    else:
        async for _ in shell.run_stream("python3 -", stdin=script):
            pass


@pytest.mark.parametrize("method", ["run", "run_stream"])
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
@pytest.mark.parametrize("fill", ["X", "é"])
async def test_card_counts_what_the_command_printed(tmp_path, method, stream, fill):
    printed = "BEGIN" + fill * 50_000 + "END"
    script = f"import sys; sys.{stream}.write('BEGIN' + {fill!r} * 50_000 + 'END')"
    shell, events = _observed(ShellTools(cwd=str(tmp_path)))
    try:
        await _run(shell, method, script)
    finally:
        await shell.close()

    card = _card(events)
    shown = getattr(card, stream)
    assert _marker(len(printed) - CARD_LIMIT) in shown
    assert shown.startswith("BEGIN") and shown.endswith("END")
    assert shown.count(fill) == CARD_LIMIT - len("BEGINEND")
    assert card.truncated


async def test_what_run_returns_to_the_model_is_unchanged(tmp_path):
    printed = "BEGIN" + "X" * 50_000 + "END"
    tail = SHELL_LIMIT // 2
    shell, _ = _observed(ShellTools(cwd=str(tmp_path)))
    try:
        result = await shell.run("python3 -", stdin=f"import sys; sys.stdout.write({printed!r})")
    finally:
        await shell.close()

    assert result.stdout == render_output(cut(printed, head=SHELL_LIMIT - tail, tail=tail))
    assert _marker(len(printed) - SHELL_LIMIT) in result.stdout
    assert result.stdout_text.length == len(printed)


async def test_short_output_is_shown_as_the_model_got_it(tmp_path):
    shell, events = _observed(ShellTools(cwd=str(tmp_path)))
    try:
        result = await shell.run("printf 'hello\\n'")
    finally:
        await shell.close()

    card = _card(events)
    assert card.stdout == result.stdout == "hello"
    assert not card.truncated


class _ShellWithOverflowFile(ShellTools):
    """A shell whose stdout was cut and kept whole in an overflow file."""

    PATH = "/tmp/nooa-overflow/stdout-1.txt"
    LENGTH = 100_000

    async def run(self, command, **kwargs):
        tail = SHELL_LIMIT // 2
        text = Text(
            head="H" * (SHELL_LIMIT - tail),
            tail="T" * tail,
            length=self.LENGTH,
            unit="chars",
            reason="max_length",
            full=Overflow(self.PATH, self.LENGTH, self.LENGTH),
        )
        return ShellResult(render_output(text).strip(), stdout_text=text)


async def test_card_still_points_to_the_overflow_file(tmp_path):
    shell, events = _observed(_ShellWithOverflowFile(cwd=str(tmp_path)))
    await shell.run("anything")

    shown = _card(events).stdout
    assert _marker(_ShellWithOverflowFile.LENGTH - CARD_LIMIT) in shown
    assert _ShellWithOverflowFile.PATH in shown


class _PlainStringShell(ShellTools):
    """A shell that returns strings only, with no ``Text`` alongside them."""

    async def run(self, command, **kwargs):
        return ShellResult("A" * (CARD_LIMIT * 3))


async def test_card_stays_bounded_without_a_text(tmp_path):
    shell, events = _observed(_PlainStringShell(cwd=str(tmp_path)))
    await shell.run("anything")

    card = _card(events)
    assert card.truncated
    assert card.stdout.count("A") == CARD_LIMIT


async def test_card_keeps_the_shell_note_after_cut_stderr(tmp_path):
    printed = "BEGIN" + "X" * 50_000 + "END"
    script = f"import sys; sys.stderr.write({printed!r})"
    shell, events = _observed(ShellTools(cwd=str(tmp_path)))
    try:
        # ``exit`` ends the persistent shell, so ShellTools adds its note to stderr.
        result = await shell.run(f"python3 -c {script!r}; exit 3")
    finally:
        await shell.close()

    note = result.stderr.rsplit("\n", 1)[1]
    assert "shell" in note.lower()
    card = _card(events)
    assert card.stderr.endswith("END\n" + note)
    # Every omitted character is the command's: the note is shown whole.
    assert _marker(len(printed) + len("\n" + note) - CARD_LIMIT) in card.stderr


class _OlderCoreShell(ShellTools):
    """A shell from a core release whose ``ShellResult`` has no ``Text`` attributes."""

    async def run(self, command, **kwargs):
        result = ShellResult("A" * (CARD_LIMIT * 3))
        del result.stdout_text, result.stderr_text
        return result


async def test_card_works_with_an_older_core(tmp_path):
    shell, events = _observed(_OlderCoreShell(cwd=str(tmp_path)))
    result = await shell.run("anything")

    assert result == "A" * (CARD_LIMIT * 3)
    card = _card(events)
    assert card.truncated
    assert card.stdout.count("A") == CARD_LIMIT


async def test_output_the_shell_kept_whole_is_still_cut_for_the_card(tmp_path):
    """The CLI card is half the shell's limit, so complete output can still be cut."""
    printed = "BEGIN" + "X" * 20_000 + "END"
    assert CARD_LIMIT < len(printed) <= SHELL_LIMIT
    shell, events = _observed(ShellTools(cwd=str(tmp_path)))
    try:
        result = await shell.run("python3 -", stdin=f"import sys; sys.stdout.write({printed!r})")
    finally:
        await shell.close()

    assert result.stdout == printed
    shown = _card(events).stdout
    assert _marker(len(printed) - CARD_LIMIT) in shown
    assert shown.startswith("BEGIN") and shown.endswith("END")
