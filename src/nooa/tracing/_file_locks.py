# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-target file locks without retaining one lock for every past session."""

from __future__ import annotations

import threading
from pathlib import Path
from weakref import WeakValueDictionary


class FileLocks:
    """Serialize one actual target while unrelated session files make progress."""

    def __init__(self) -> None:
        """Keep a lock strongly alive only while callers own or wait for it."""
        self._guard = threading.Lock()
        self._locks: WeakValueDictionary[Path | tuple[int, int], threading.RLock] = (
            WeakValueDictionary()
        )

    def for_path(self, path: Path) -> threading.RLock:
        """Resolve aliases outside the registry guard; never hold it during I/O."""
        target = path.resolve()
        # Keep new/single-link files pathname-keyed through creation. Stable
        # hard-linked targets need their shared physical identity instead.
        key: Path | tuple[int, int] = target
        try:
            stat = target.stat()
        except FileNotFoundError:
            pass
        else:
            if stat.st_nlink > 1:
                key = (stat.st_dev, stat.st_ino)
        with self._guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = self._locks[key] = threading.RLock()
            return lock


# Exporter replacement and multiple writers in one process share target locks.
file_locks = FileLocks()
