# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable non-zombie liveness oracle for shell lifecycle tests (independent of cleanup)."""

import asyncio
import subprocess
from pathlib import Path


def alive(pid: int) -> bool:
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "stat="], capture_output=True, check=False, timeout=3
    )
    if result.returncode == 1 and not result.stderr:
        return False  # no such process
    result.check_returncode()
    return not result.stdout.strip().startswith(b"Z")


async def wait_pid(path: Path, timeout: float = 5.0) -> int:
    """Wait for the writer, not just the empty file bash creates on redirection."""
    async with asyncio.timeout(timeout):
        while True:
            try:
                pid = int(path.read_text(encoding="ascii"))
                if pid > 0:
                    return pid
            except (FileNotFoundError, ValueError):
                pass
            await asyncio.sleep(0.01)
