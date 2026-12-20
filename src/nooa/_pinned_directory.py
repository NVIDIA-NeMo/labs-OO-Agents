# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A live path to a directory opened during task-skill staging (Linux procfs)."""

import os
import weakref
from pathlib import Path


class PinnedDirectory:
    """Share one descriptor among the declaration, its shells and their file anchors."""

    def __init__(self, source: Path, fd: int):
        self.source = source
        owned = os.dup(fd)
        release = weakref.finalize(self, os.close, owned)
        self.path = Path(f"/proc/{os.getpid()}/fd/{owned}")
        try:
            if not os.path.samestat(os.fstat(owned), self.path.stat()):
                raise ValueError("procfs directory handle does not match staged directory")
        except BaseException:
            release()
            raise

    def check_source(self) -> None:
        """Reject a moved binding. Later I/O uses the handle, not this check's path."""
        if not os.path.samestat(self.source.lstat(), self.path.stat()):
            raise ValueError(f"staged directory identity changed: {self.source}")

    def resolve(self, path: Path) -> Path:
        # Resolving the procfs magic link would turn it back into a reusable pathname.
        # Files *within* the directory remain live, as in the skill's bash session.
        return path if path.is_relative_to(self.path) else path.resolve()
