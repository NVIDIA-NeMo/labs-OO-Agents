# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One large ``write`` reaches the result: macOS reports no event for it on a FIFO."""

import asyncio
import os
import time

import pytest
from nooa_atom.agent import work_shell
from nooa_atom.agent.work_shell import Shell


@pytest.fixture(params=["events", "polled"])
def fifo_reader(request, monkeypatch):
    """Both ways to read a FIFO; events only where they work."""
    if request.param == "events" and work_shell._FIFO_EVENTS_UNRELIABLE:
        pytest.skip("the platform reports no events for large writes to a FIFO")
    monkeypatch.setattr(work_shell, "_FIFO_EVENTS_UNRELIABLE", request.param == "polled")


@pytest.mark.parametrize("size", [8_192, 8_193, 200_000])
async def test_one_large_write_is_read_whole(tmp_path, fifo_reader, size):
    (tmp_path / "data").write_text("x" * size)
    async with Shell(cwd=tmp_path) as sh:
        result = await sh.run("cat data; cat data >&2", timeout=10)
    assert (result.returncode, result.timed_out) == (0, False)
    assert (len(result.stdout), len(result.stderr)) == (size, size)


async def test_background_writer_does_not_hold_the_command(tmp_path, fifo_reader):
    async with Shell(cwd=tmp_path) as sh:
        result = await sh.run("(sleep 30; echo late) & echo now", timeout=10)
    assert (result.returncode, result.stdout) == (0, "now\n")


async def test_commands_leave_no_descriptors_open(tmp_path, fifo_reader):
    fds = "/dev/fd"
    async with Shell(cwd=tmp_path) as sh:
        await sh.run("true", timeout=10)
        before = len(os.listdir(fds))
        for _ in range(10):
            await sh.run("echo hi", timeout=10)
        assert len(os.listdir(fds)) <= before + 2


async def test_a_fifo_closed_at_once_is_released(tmp_path, fifo_reader):
    reader, transport, write_fd = await work_shell._open_fifo(tmp_path / "fifo")
    pipe = transport.get_extra_info("pipe")
    transport.close()  # before its reader has run
    os.close(write_fd)
    assert await asyncio.wait_for(reader.read(), timeout=5) == b""
    assert pipe.closed


async def test_output_nobody_takes_stops_the_writer_and_is_kept(tmp_path, fifo_reader):
    reader, transport, write_fd = await work_shell._open_fifo(tmp_path / "fifo")
    sent, last = 0, time.monotonic()
    while sent < 16 * 2**20 and time.monotonic() - last < 0.5:
        try:
            sent += os.write(write_fd, b"x" * 65_536)
            last = time.monotonic()
        except BlockingIOError:
            pass
        await asyncio.sleep(0)
    os.close(write_fd)
    assert sent < 4 * 2**20  # twice the StreamReader's limit of 1 MiB, and what the FIFO holds
    assert len(await asyncio.wait_for(reader.read(), timeout=10)) == sent
    transport.close()


async def test_transport_says_whether_it_is_reading(tmp_path, fifo_reader):
    reader, transport, write_fd = await work_shell._open_fifo(tmp_path / "fifo")
    seen = [transport.is_reading()]
    transport.pause_reading()
    seen.append(transport.is_reading())
    transport.resume_reading()
    seen.append(transport.is_reading())
    transport.close()
    os.close(write_fd)
    await asyncio.wait_for(reader.read(), timeout=5)
    assert (seen, transport.is_reading()) == ([True, False, True], False)
