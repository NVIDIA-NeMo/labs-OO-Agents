# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in shell tools and events shared by interactive hosts."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import replace
from difflib import unified_diff
from functools import wraps
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, cast
from uuid import uuid4

from pydantic import Field

from nooa.agentdoc import hidden, spec
from nooa.config.effective import effective
from nooa.config.truncation_config import TruncationConfig
from nooa.context_blocks import EventBase
from nooa.context_blocks.roles import Role
from nooa.runtime.event_manager import EventManager
from nooa.skill import Skill
from nooa.snapshot import Text, TextStream, cut, merge, render_output, render_python
from nooa.tools import BashSession, StreamDone, StreamEvent
from nooa.tools.shell_tools import (
    FileWrite,
    Match,
    ShellResult,
    ShellTools,
)

logger = logging.getLogger(__name__)

_MAX_EVENT_TEXT_CHARS = 10_000
_MAX_DIFF_INPUT_CHARS = 1_000_000
_MAX_DIFF_INPUT_LINES = 20_000


def _event_text(text: str) -> str:
    """``text`` itself, or past ``_MAX_EVENT_TEXT_CHARS`` its ``str(len=N, [:h]=..., [-t:]=...)`` cut."""
    if len(text) <= _MAX_EVENT_TEXT_CHARS:
        return text
    tail = _MAX_EVENT_TEXT_CHARS // 2
    return render_python(cut(text, head=_MAX_EVENT_TEXT_CHARS - tail, tail=tail))


def _card_split() -> tuple[int, int]:
    """One stream of a terminal card: the first and last halves of ``capture.max_shell_output``.

    The shell's own per-stream limit (``nooa.config.effective(TruncationConfig)``),
    so the card shows what the model got.
    """
    limit = effective(TruncationConfig).capture.max_shell_output
    tail = limit // 2
    return limit - tail, tail


def _output_stream() -> TextStream:
    """One stream of a terminal card, fed as output arrives (``_card_split()``)."""
    head, tail = _card_split()
    return TextStream(unit="chars", head=head, tail=tail)


def _card_text(text: Text | None, rendered: str) -> Text:
    """One stream of a ``run`` result, shortened to the card's ``_card_split()``.

    - ``text``: the shell's ``ShellResult.stdout_text`` / ``stderr_text``,
      already cut to ``capture.max_shell_output``, with the original
      ``length`` and any overflow file (``full``). ``None`` when the shell
      gave plain strings only.
    - ``rendered``: the same stream as the model got it (``result.stdout`` /
      ``result.stderr``): ``render_output(text).strip()``.

    The card's omitted count must come from the original output, never from
    ``rendered``: cutting ``rendered`` again counts the shell's own marker
    line as output (#686).
    """
    head, tail = _card_split()
    if text is None or text.complete:
        # ``rendered`` is the whole output here, so cutting it counts honestly.
        return cut(rendered, head=head, tail=tail)
    # Shorten the Text itself: ``length`` stays the original. ``merge`` keeps a
    # file only when both inputs share it, so give back the shell's file.
    shorter = merge(text, Text(head=text.head[:0], length=0, unit=text.unit), head, tail)
    return replace(shorter, full=text.full)


def _command_output(
    command_id: str, out: Text, err: Text
) -> tuple[TerminalCommandOutput | None, bool]:
    """The card's output event (``None`` when nothing was written) and whether it was cut."""
    truncated = not (out.complete and err.complete)
    if not (out.length or err.length):
        return None, truncated
    event = TerminalCommandOutput(
        command_id=command_id,
        stdout=render_output(out),
        stderr=render_output(err),
        truncated=truncated,
    )
    return event, truncated


def _line_count(value: str) -> int:
    if not value:
        return 0
    return value.count("\n") + (0 if value.endswith("\n") else 1)


def _diff_input_is_too_large(value: str) -> bool:
    return len(value) > _MAX_DIFF_INPUT_CHARS or _line_count(value) > _MAX_DIFF_INPUT_LINES


def _omitted_diff(path: str, reason: str) -> tuple[str, bool]:
    return (
        f"--- a/{path}\n+++ b/{path}\n@@ -0,0 +0,0 @@\n Diff omitted: {reason}.\n",
        False,
    )


_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


def _offset_hunk_header(line: str, offset: int) -> str:
    """Shift one hunk header into file coordinates, keeping difflib's counts."""
    match = _HUNK_HEADER.match(line.rstrip("\n"))
    if match is None:
        return line
    old_start, old_count, new_start, new_count, trailer = match.groups()
    old_part = f"-{int(old_start) + offset}" + (f",{old_count}" if old_count else "")
    new_part = f"+{int(new_start) + offset}" + (f",{new_count}" if new_count else "")
    return f"@@ {old_part} {new_part} @@{trailer}\n"


# Above this many characters (old and new together) the diff is computed in a
# worker thread: difflib can take seconds on a large file with scattered edits,
# and every session shares one event loop.
_DIFF_INLINE_CHARS = 20_000


async def _edit_diff_off_loop(
    path: str,
    old_text: str,
    new_text: str,
    start_line: int | None,
    *,
    whole_file: bool = False,
) -> tuple[str, bool]:
    """``_edit_diff``, in a worker thread unless the texts are small."""
    if len(old_text) + len(new_text) <= _DIFF_INLINE_CHARS:
        return _edit_diff(path, old_text, new_text, start_line, whole_file=whole_file)
    return await asyncio.to_thread(
        _edit_diff, path, old_text, new_text, start_line, whole_file=whole_file
    )


def _edit_diff(
    path: str,
    old_text: str,
    new_text: str,
    start_line: int | None,
    *,
    whole_file: bool = False,
) -> tuple[str, bool]:
    """Return a bounded, line-oriented unified diff and its completeness.

    ``whole_file`` marks both texts as complete file contents, where a missing
    final newline is a real file state worth reporting. Fragment diffs stop
    mid-file, so the EOF marker there was noise.
    """
    if _diff_input_is_too_large(old_text) or _diff_input_is_too_large(new_text):
        return _omitted_diff(path, "file content exceeds the safe diff preview limit")

    lines: list[str] = []
    # A region diff is generated in region coordinates; every hunk shifts by the
    # same amount to reach file coordinates. Rewriting only the first one, with
    # the whole region's counts, left later hunks region-relative — able to point
    # before the first hunk, and unappliable by patch.
    offset = start_line - 1 if start_line is not None else 0
    for line in unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
    ):
        if offset and line.startswith("@@ "):
            line = _offset_hunk_header(line, offset)
        if not line.endswith("\n"):
            # difflib emits the source line verbatim, so unterminated content
            # would run the next marker onto the same line ("-a+b").
            if whole_file:
                line = f"{line}\n\\ No newline at end of file\n"
            else:
                # A fragment routinely stops before the file's final
                # newline; marking that as "no newline at end of file"
                # reported a file state that does not exist.
                line = f"{line}\n"
        lines.extend(line.splitlines(keepends=True))

    diff = "".join(lines)
    if len(diff) <= _MAX_EVENT_TEXT_CHARS:
        return diff, True

    head: list[str] = []
    head_chars = 0
    for index, line in enumerate(lines):
        omitted_after_line = len(lines) - index - 1
        marker = f"… +{omitted_after_line} lines\n"
        if head_chars + len(line) + len(marker) > _MAX_EVENT_TEXT_CHARS:
            break
        head.append(line)
        head_chars += len(line)

    omitted = len(lines) - len(head)
    return "".join(head) + f"… +{omitted} lines\n", False


class FileEdit(EventBase):  # type: ignore[misc]
    """A successful structured filesystem edit made by the Atom agent."""

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    path: Annotated[str, Field(description="Absolute path of the edited file")]
    operation: Annotated[
        Literal["create", "update"],
        Field(description="Whether the file was created or updated"),
    ]
    old_text: Annotated[
        str | None,
        Field(description="Bounded affected text before the edit, when available"),
    ] = None
    new_text: Annotated[str, Field(description="Bounded affected text after the edit")] = ""
    start_line: Annotated[
        int | None,
        Field(description="First affected line in the original file, 1-indexed"),
    ] = None
    end_line: Annotated[
        int | None,
        Field(description="Last affected line in the original file, 1-indexed and inclusive"),
    ] = None
    diff: Annotated[str, Field(description="Bounded unified diff of the affected text")] = ""
    content_complete: Annotated[
        bool,
        Field(description="Whether old_text and new_text contain the complete affected text"),
    ] = True
    diff_complete: Annotated[
        bool,
        Field(description="Whether diff contains the complete unified diff"),
    ] = True


class TerminalCommandStarted(EventBase):  # type: ignore[misc]
    """A command began in a persistent agent terminal."""

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    command_id: Annotated[str, Field(description="Correlation ID for this command")]
    command: Annotated[str, Field(description="Bounded shell command text")]
    working_directory: Annotated[str, Field(description="Working directory at command start")]
    stdin: Annotated[
        str | None,
        Field(description="Bounded separate stdin text; never stored in session history"),
    ] = None
    command_truncated: Annotated[
        bool,
        Field(description="Whether command was cut for this event"),
    ] = False
    stdin_truncated: Annotated[
        bool,
        Field(description="Whether stdin was cut for this event"),
    ] = False


class TerminalCommandOutput(EventBase):  # type: ignore[misc]
    """The output of one agent terminal command.

    Emitted once, when the command finishes: output is buffered and bounded
    rather than streamed, so hosts receive a single event per command.
    """

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    command_id: Annotated[str, Field(description="Correlation ID for this command")]
    stdout: Annotated[str, Field(description="Output chunk received on stdout")] = ""
    stderr: Annotated[str, Field(description="Output chunk received on stderr")] = ""
    truncated: Annotated[
        bool,
        Field(description="Whether further command output was omitted from activity events"),
    ] = False


class TerminalCommandFinished(EventBase):  # type: ignore[misc]
    """An agent terminal command completed or failed to launch."""

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    command_id: Annotated[str, Field(description="Correlation ID for this command")]
    exit_code: Annotated[int | None, Field(description="Process exit code when available")] = None
    timed_out: Annotated[bool, Field(description="Whether the command timed out")] = False
    error: Annotated[str, Field(description="Failure before an exit code was available")] = ""
    cancelled: Annotated[
        bool,
        Field(description="Whether the command was stopped by cancellation rather than failing"),
    ] = False
    output_truncated: Annotated[
        bool,
        Field(description="Whether output was omitted from command activity events"),
    ] = False


class ActivityShellTools(Skill):
    """A composed ``ShellTools`` substitute that emits transient activity events.

    Interactive agents opt into this class explicitly. The underlying
    ``ShellTools`` remains independent of event management and host UX.
    """

    def __init__(
        self,
        shell: ShellTools,
        event_manager: EventManager,
    ):
        super().__init__()
        self._shell = shell
        self._event_manager = event_manager

    def __repr__(self) -> str:
        return f"ActivityShellTools(cwd={self.cwd!s})"

    @property
    @hidden
    def cwd(self) -> Path:
        """Current working directory of the wrapped persistent shell."""
        return self._shell.cwd

    @cwd.setter
    def cwd(self, value: str | Path) -> None:
        self._shell.cwd = Path(value)

    @property
    @hidden
    def session(self) -> BashSession:
        """The wrapped shell's persistent bash session."""
        return self._shell.session

    @hidden
    async def close(self) -> None:
        """Close the wrapped shell."""
        await self._shell.close()

    def _resolve_path(self, path: str) -> Path:
        return self._shell._resolve_path(path)

    def _command_directory(self, cwd: str | Path | None) -> str:
        """The directory one command runs in: its own ``cwd=``, else the shell's."""
        return str(self.cwd if cwd is None else self._resolve_path(str(cwd)))

    def _diff_path(self, resolved: Path) -> str:
        try:
            return resolved.relative_to(self.cwd).as_posix()
        except ValueError:
            return resolved.as_posix().lstrip("/")

    def _emit(self, event: EventBase) -> None:
        try:
            self._event_manager.add(event)
        except Exception:
            logger.debug("Failed to emit shell activity", exc_info=True)

    @wraps(ShellTools.run)
    async def run(
        self,
        command: Annotated[str, spec(description="Shell command to execute")],
        *,
        stdin: Annotated[
            str | None, spec(description="Text piped to stdin (replaces heredocs)")
        ] = None,
        timeout: Annotated[
            float | None, spec(description="Max seconds; None uses the shell's default_timeout")
        ] = None,
        cwd: Annotated[
            str | Path | None, spec(description="Directory for this command only")
        ] = None,
    ) -> ShellResult:
        command_id = str(uuid4())
        bounded_command = _event_text(command)
        command_truncated = len(command) > _MAX_EVENT_TEXT_CHARS
        bounded_stdin: str | None = None
        stdin_truncated = False
        if stdin is not None:
            bounded_stdin = _event_text(stdin)
            stdin_truncated = len(stdin) > _MAX_EVENT_TEXT_CHARS
        self._emit(
            TerminalCommandStarted(
                command_id=command_id,
                command=bounded_command,
                working_directory=self._command_directory(cwd),
                stdin=bounded_stdin,
                command_truncated=command_truncated,
                stdin_truncated=stdin_truncated,
            )
        )
        try:
            result = await self._shell.run(command, stdin=stdin, timeout=timeout, cwd=cwd)
        except BaseException as error:
            cancelled = isinstance(error, asyncio.CancelledError)
            self._emit(
                TerminalCommandFinished(
                    command_id=command_id,
                    error="" if cancelled else (str(error) or type(error).__name__),
                    cancelled=cancelled,
                )
            )
            raise

        # Shorten the shell's Text, not the string rendered from it (#686).
        output, output_truncated = _command_output(
            command_id,
            # An older core's ShellResult has neither attribute: cut its strings.
            _card_text(getattr(result, "stdout_text", None), result.stdout),
            _card_text(getattr(result, "stderr_text", None), result.stderr),
        )
        if output is not None:
            self._emit(output)
        self._emit(
            TerminalCommandFinished(
                command_id=command_id,
                exit_code=result.returncode,
                timed_out=result.timed_out,
                output_truncated=output_truncated,
            )
        )
        return result

    @wraps(ShellTools.run_stream)
    async def run_stream(
        self,
        command: Annotated[str, spec(description="Shell command to execute")],
        *,
        stdin: Annotated[
            str | None, spec(description="Text piped to stdin (replaces heredocs)")
        ] = None,
        timeout: Annotated[
            float | None, spec(description="Max seconds; None uses the shell's default_timeout")
        ] = None,
        cwd: Annotated[
            str | Path | None, spec(description="Directory for this command only")
        ] = None,
    ) -> AsyncIterator[StreamEvent | StreamDone]:
        command_id = str(uuid4())
        bounded_command = _event_text(command)
        command_truncated = len(command) > _MAX_EVENT_TEXT_CHARS
        self._emit(
            TerminalCommandStarted(
                command_id=command_id,
                command=bounded_command,
                working_directory=self._command_directory(cwd),
                command_truncated=command_truncated,
                stdin=(_event_text(stdin) if stdin is not None else None),
                stdin_truncated=stdin is not None and len(stdin) > _MAX_EVENT_TEXT_CHARS,
            )
        )
        finished = False
        stdout_buffer = _output_stream()
        stderr_buffer = _output_stream()
        stream = self._shell.run_stream(command, stdin=stdin, timeout=timeout, cwd=cwd)
        try:
            async for item in stream:
                if isinstance(item, StreamDone):
                    output, output_truncated = _command_output(
                        command_id, stdout_buffer.snapshot(), stderr_buffer.snapshot()
                    )
                    if output is not None:
                        self._emit(output)
                    self._emit(
                        TerminalCommandFinished(
                            command_id=command_id,
                            exit_code=item.returncode,
                            timed_out=item.timed_out,
                            output_truncated=output_truncated,
                        )
                    )
                    finished = True
                else:
                    buffer = stdout_buffer if item.kind == "stdout" else stderr_buffer
                    buffer.write(item.text)
                yield item
        except BaseException as error:
            if not finished:
                output, output_truncated = _command_output(
                    command_id, stdout_buffer.snapshot(), stderr_buffer.snapshot()
                )
                if output is not None:
                    self._emit(output)
                cancelled = isinstance(error, asyncio.CancelledError)
                self._emit(
                    TerminalCommandFinished(
                        command_id=command_id,
                        error="" if cancelled else (str(error) or type(error).__name__),
                        cancelled=cancelled,
                        output_truncated=output_truncated,
                    )
                )
            raise
        finally:
            # run_stream() is an async generator; its declared type is the iterator.
            await cast("AsyncGenerator[Any, None]", stream).aclose()

    @wraps(ShellTools.read)
    async def read(
        self,
        path: Annotated[str, spec(description="File path (relative to cwd or absolute)")],
        lines: Annotated[
            tuple[int, int] | None,
            spec(description="(start, end) 1-indexed inclusive, or None for whole file"),
        ] = None,
    ) -> Match:
        return await self._shell.read(path, lines)

    @wraps(ShellTools.replace)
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
        path = target.path if isinstance(target, Match) else target
        if not isinstance(path, str):
            # Let ShellTools raise its wrong-argument TypeError.
            return await self._shell.replace(target, old_or_new, new)

        if isinstance(target, Match):
            # ShellTools rejects replace(match, old, new) before anything is reported.
            result = await self._shell.replace(target, old_or_new, new)
            return await self._report_edit(
                Path(target.resolved_path), target.text, result, target.start, target.end
            )

        resolved = self._resolve_path(path)
        start_line = None
        end_line = None
        try:
            with resolved.open("r") as stream:
                content = stream.read(_MAX_EVENT_TEXT_CHARS + 1)
            if len(content) <= _MAX_EVENT_TEXT_CHARS:
                offset = content.index(old_or_new)
                start_line = content.count("\n", 0, offset) + 1
                end_line = start_line + max(1, _line_count(old_or_new)) - 1
        except (OSError, UnicodeError, ValueError):
            pass
        result = await self._shell.replace(target, old_or_new, new)
        return await self._report_edit(resolved, old_or_new, result, start_line, end_line)

    async def _report_edit(
        self,
        resolved: Path,
        old_text: str,
        result: FileWrite,
        start_line: int | None,
        end_line: int | None,
    ) -> FileWrite:
        """Emit the FileEdit event for a finished replace()."""
        bounded_old = _event_text(old_text)
        old_truncated = len(old_text) > _MAX_EVENT_TEXT_CHARS
        # The edit may re-terminate the region, so report what it wrote rather
        # than what it was handed.
        written_text = result.new_text
        bounded_new = _event_text(written_text)
        new_truncated = len(written_text) > _MAX_EVENT_TEXT_CHARS
        diff, diff_complete = await _edit_diff_off_loop(
            self._diff_path(resolved),
            old_text,
            written_text,
            start_line,
        )
        self._emit(
            FileEdit(
                path=str(resolved),
                operation="update",
                old_text=bounded_old,
                new_text=bounded_new,
                start_line=start_line,
                end_line=end_line,
                diff=diff,
                content_complete=not old_truncated and not new_truncated,
                diff_complete=diff_complete,
            )
        )
        return result

    @wraps(ShellTools.write_file)
    async def write_file(
        self,
        path: Annotated[str, spec(description="File path (relative to cwd or absolute)")],
        content: Annotated[str, spec(description="Full file content")],
    ) -> FileWrite:
        resolved = self._resolve_path(path)
        existed = resolved.exists()
        old_diff_text: str | None = None
        old_content_complete = not existed
        if existed:
            try:
                with resolved.open("r") as stream:
                    old_diff_text = stream.read(_MAX_DIFF_INPUT_CHARS + 1)
                old_content_complete = len(old_diff_text) <= _MAX_EVENT_TEXT_CHARS
            except (OSError, UnicodeError):
                # Observation must not make an otherwise valid overwrite fail.
                old_content_complete = False

        result = await self._shell.write_file(path, content)
        bounded_old = _event_text(old_diff_text) if old_diff_text is not None else None
        bounded_content = _event_text(content)
        content_truncated = len(content) > _MAX_EVENT_TEXT_CHARS
        if existed and old_diff_text is None:
            diff, diff_complete = _omitted_diff(
                self._diff_path(resolved),
                "previous file content could not be read",
            )
        else:
            diff, diff_complete = await _edit_diff_off_loop(
                self._diff_path(resolved),
                old_diff_text or "",
                content,
                None,
                whole_file=True,
            )
        self._emit(
            FileEdit(
                path=str(resolved),
                operation="update" if existed else "create",
                old_text=bounded_old,
                new_text=bounded_content,
                # An existing *empty* file has no original line to point at, so
                # reporting 1..1 names lines that never existed.
                start_line=(
                    1
                    if existed and old_content_complete and _line_count(old_diff_text or "")
                    else None
                ),
                end_line=(
                    _line_count(old_diff_text or "")
                    if existed and old_content_complete and _line_count(old_diff_text or "")
                    else None
                ),
                diff=diff,
                content_complete=old_content_complete and not content_truncated,
                diff_complete=diff_complete,
            )
        )
        return result
