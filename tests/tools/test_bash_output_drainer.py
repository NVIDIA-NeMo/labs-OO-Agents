# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The detached reader empties a FIFO that a background job still writes to, then ends."""

import os
import resource
import subprocess
import sys

import pytest

from nooa.tools import _bash_process


@pytest.fixture(params=["events", "select"], autouse=True)
def drain_script(request, monkeypatch):
    """Both detached readers; events only where they work."""
    if request.param == "events" and sys.platform == "darwin":
        pytest.skip("the platform reports no events for large writes to a FIFO")
    script = getattr(_bash_process, f"_DRAIN_SCRIPT_{request.param.upper()}")
    monkeypatch.setattr(_bash_process, "_DRAIN_SCRIPT", script)


@pytest.fixture
def many_descriptors():
    """Allow more open descriptors than select can watch (1,024)."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft < 2_048:
        if hard != resource.RLIM_INFINITY and hard < 2_048:
            pytest.skip("needs 2,048 open descriptors")
        resource.setrlimit(resource.RLIMIT_NOFILE, (2_048, hard))
    yield
    resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@pytest.fixture
def hand_over(monkeypatch):
    """Give descriptors to a detached reader, close ours, and return its process."""
    started = []
    popen = subprocess.Popen

    def recording_popen(*args, **kwargs):
        started.append(popen(*args, **kwargs))
        return started[-1]

    def hand_over(fds):
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "Popen", recording_popen)
            assert _bash_process._drain_output_fds(fds)
        for fd in fds:
            os.close(fd)
        return started[-1]

    yield hand_over
    for process in started:
        process.kill()
        process.wait()


@pytest.fixture
def fifo(tmp_path):
    """The read and write descriptors of a FIFO."""
    path = tmp_path / "fifo"
    os.mkfifo(path)
    read_fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    return read_fd, os.open(path, os.O_WRONLY)


@pytest.mark.parametrize(
    ("size", "idle_pipes"), [(8_192, 0), (8_193, 0), (200_000, 0), (200_000, 1_100)]
)
def test_detached_reader_takes_a_large_write_and_ends(
    many_descriptors, hand_over, fifo, size, idle_pipes
):
    read_fd, write_fd = fifo
    idle_read, idle_write = os.pipe()
    # The FIFO comes last, so with many idle pipes its descriptor is above select's limit.
    reader = hand_over([idle_read, *(os.dup(idle_read) for _ in range(idle_pipes)), read_fd])
    job = [sys.executable, "-c", f"import os; os.write({write_fd}, b'x' * {size})"]
    subprocess.run(job, pass_fds=[write_fd], timeout=10, check=True)
    os.close(write_fd)
    os.close(idle_write)
    assert reader.wait(timeout=10) == 0


def test_detached_reader_ends_when_the_session_already_read_the_end(hand_over, fifo):
    read_fd, write_fd = fifo
    os.close(write_fd)
    assert os.read(read_fd, 1) == b""
    assert hand_over([read_fd]).wait(timeout=10) == 0
