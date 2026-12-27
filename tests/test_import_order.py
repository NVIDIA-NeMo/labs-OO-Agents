# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Each core module imports first in a fresh interpreter, with no import cycle."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module", ["nooa.skill", "nooa.runtime", "nooa.runtime.events", "nooa.runtime.channels"]
)
def test_module_imports_first_in_a_fresh_interpreter(module: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
