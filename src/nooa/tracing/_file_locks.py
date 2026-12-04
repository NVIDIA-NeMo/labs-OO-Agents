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
        self._locks: WeakValueDictionary[Path, threading.RLock] = WeakValueDictionary()

    def for_path(self, path: Path) -> threading.RLock:
        """Resolve aliases outside the registry guard; never hold it during I/O."""
        target = path.resolve()
        with self._guard:
            lock = self._locks.get(target)
            if lock is None:
                lock = self._locks[target] = threading.RLock()
            return lock
