# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Async producer helpers for QueueManager.spawn().

Each function returns a coroutine or async generator suitable for
``qm.spawn(producer, channel="name")``.

Usage::

    from nooa.runtime.producers import monitor, after, cron

    qm.spawn(monitor("make test"), channel="ci", buffer=100)
    qm.spawn(after(300), channel="wakeup")
    qm.spawn(cron(60), channel="ticks")
"""

import asyncio
import codecs
import os
import signal

from nooa._platform import require_posix


async def after(delay: float) -> None:
    """One-shot timer: sleep *delay* seconds, then return None."""
    await asyncio.sleep(delay)
    return None


async def cron(interval_seconds: float):
    """Yield a tick counter at fixed intervals.

    Yields an incrementing integer every *interval_seconds*.
    """
    tick = 0
    while True:
        await asyncio.sleep(interval_seconds)
        tick += 1
        yield tick


async def tail(path: str, *, poll_interval: float = 0.5, max_line_bytes: int = 1 << 20):
    """Tail a file, yielding new lines as they appear.

    Starts from the current end of file. Polls every
    *poll_interval* seconds. A line that is still being written is
    held until its newline arrives, so a poll landing mid-write does
    not split one line across two yields. Only ``\n`` ends a line; a
    trailing ``\r`` is removed. Lines are decoded as UTF-8 with
    undecodable bytes replaced, and a character split across writes is
    decoded whole. A line that grows past *max_line_bytes* before its
    newline is yielded in pieces of at most that size, so a newline-free
    stream keeps memory bounded without losing its contents.
    """
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    fh = open(path, "rb")
    try:
        fh.seek(0, 2)
        partial = b""
        continued = False  # this line already came out in pieces
        while True:
            chunk = fh.readline(max_line_bytes - len(partial))
            if chunk:
                partial += chunk
                if partial.endswith(b"\n"):
                    text = decoder.decode(partial[:-1], final=True)
                    partial = b""
                    text = text.removesuffix("\r")
                    # The terminator of a line already yielded in pieces is no new line.
                    if text or not continued:
                        yield text
                    continued = False
                elif len(partial) >= max_line_bytes:
                    # A cut between the \r and \n of a CRLF keeps the \r for
                    # the next piece: it may end this line, not belong to it.
                    held = b"\r" if partial.endswith(b"\r") and len(partial) > 1 else b""
                    # A piece cut inside a character decodes to "" until the
                    # rest arrives (the decoder keeps those bytes): skip it.
                    text = decoder.decode(partial[: len(partial) - len(held)])
                    partial = held
                    if text:
                        continued = True
                        yield text
            else:
                await asyncio.sleep(poll_interval)
    finally:
        fh.close()


async def run_job(coro, job_id: str):
    """Wrap a coroutine result with a job_id tag.

    Returns ``{"job_id": job_id, "result": <awaited value>}``.
    """
    result = await coro
    return {"job_id": job_id, "result": result}


async def monitor(cmd: str):
    """Stream stdout lines from a shell command as they appear.

    Yields each line (stripped) as it's written to stdout.
    Output is decoded as UTF-8 with undecodable bytes replaced, so a
    command that emits non-UTF-8 output does not terminate the stream.
    A line longer than the pipe reader's limit (64 KiB) is yielded in
    pieces, for the same reason.
    stderr is merged into stdout.  Uses ``start_new_session=True``
    for process-group isolation so multiple concurrent monitors
    (and the agent itself) don't contend for ptys or interfere
    with each other. On cancellation or early close, the entire process
    group is killed, even if its leader has already exited, to prevent
    orphaned children.

    POSIX-only (process groups); on native Windows the first iteration
    raises :class:`~nooa._platform.PosixOnlyFeatureError`.
    """
    require_posix("monitor() (process-group cleanup uses os.killpg)")
    proc = await asyncio.create_subprocess_shell(
        cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    assert proc.stdout is not None
    completed = False
    # Pieces of a long line can end inside a character: decode incrementally.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    in_long_line = False
    try:
        while True:
            try:
                raw = await proc.stdout.readuntil(b"\n")
            except asyncio.LimitOverrunError as e:
                # ``async for line in proc.stdout`` raised ValueError here and
                # ended the stream; pass the line on in pieces instead.
                in_long_line = True
                if piece := decoder.decode(await proc.stdout.readexactly(e.consumed)):
                    yield piece
                continue
            except asyncio.IncompleteReadError as e:  # end of output
                if tail := decoder.decode(e.partial, final=True):
                    yield tail
                break
            line = decoder.decode(raw).rstrip("\n")
            if line or not in_long_line:  # not the bare "\n" that ends a long line
                yield line
            in_long_line = False
        await proc.wait()
        completed = True
    finally:
        # A child can retain stdout after the group leader exits. Its exit
        # status alone must not suppress cleanup of an interrupted stream.
        if not completed:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, OSError):
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
            await proc.wait()
