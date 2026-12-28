# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The detached reader empties a FIFO that a background job still writes to, then ends."""

import os
import subprocess
import sys

import pytest

from nooa.tools import _bash_process


@pytest.mark.parametrize("size", [8_192, 8_193, 200_000])
def test_detached_reader_takes_a_large_write_and_ends(tmp_path, monkeypatch, size):
    started = []
    popen = subprocess.Popen

    def recording_popen(*args, **kwargs):
        started.append(popen(*args, **kwargs))
        return started[-1]

    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    read_fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    write_fd = os.open(fifo, os.O_WRONLY)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "Popen", recording_popen)
            assert _bash_process._drain_output_fds([read_fd])
        os.close(read_fd)
        job = [sys.executable, "-c", f"import os; os.write({write_fd}, b'x' * {size})"]
        subprocess.run(job, pass_fds=[write_fd], timeout=10, check=True)
        os.close(write_fd)
        assert started[0].wait(timeout=10) == 0
    finally:
        started[0].kill()
        started[0].wait()
