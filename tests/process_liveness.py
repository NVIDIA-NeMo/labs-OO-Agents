# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable non-zombie liveness oracle for shell lifecycle tests (independent of cleanup)."""

import subprocess


def alive(pid: int) -> bool:
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "stat="], capture_output=True, check=False, timeout=3
    )
    if result.returncode == 1 and not result.stderr:
        return False  # no such process
    result.check_returncode()
    return not result.stdout.strip().startswith(b"Z")
