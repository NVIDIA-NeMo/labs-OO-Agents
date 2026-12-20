# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A directory descriptor shared by staged task skills, shells and file anchors."""

import os
import weakref
from pathlib import Path


class PinnedDirectory:
    def __init__(self, source: Path, fd: int):
        self.source = source
        self.fd = os.dup(fd)
        release = weakref.finalize(self, os.close, self.fd)
        try:
            self.live_path = self._descriptor_path()
        except BaseException:
            release()
            raise
        # A logical name for cwd and Match diagnostics. When there is no live path,
        # consumers open relative to fd; they must not use this name directly for I/O.
        self.path = self.live_path or source

    def _descriptor_path(self) -> Path | None:
        path = Path(f"/proc/{os.getpid()}/fd/{self.fd}")
        try:
            same = os.path.samestat(os.fstat(self.fd), path.stat())
        except (FileNotFoundError, NotADirectoryError, PermissionError):
            return None
        if not same:
            raise ValueError("descriptor path does not match staged directory")
        return path

    def check_source(self) -> None:
        """Reject a moved binding. Later I/O uses the handle, not this check's path."""
        if not os.path.samestat(self.source.lstat(), os.fstat(self.fd)):
            raise ValueError(f"staged directory identity changed: {self.source}")

    def resolve(self, path: Path) -> Path:
        # Preserve the logical anchor; companions themselves remain live.
        return path if path.is_relative_to(self.path) else path.resolve()

    def opener(self, name: str, flags: int) -> int:
        path = Path(name)
        if path.is_relative_to(self.path):
            return os.open(path.relative_to(self.path), flags, 0o666, dir_fd=self.fd)
        return os.open(path, flags, 0o666)

    def mkdir_parents(self, path: Path) -> None:
        if not path.is_relative_to(self.path):
            path.mkdir(parents=True, exist_ok=True)
            return
        current = Path()
        for part in path.relative_to(self.path).parts:
            current /= part
            try:
                os.mkdir(current, dir_fd=self.fd)
            except FileExistsError:
                pass  # The next mkdir/open will reject a non-directory component.
