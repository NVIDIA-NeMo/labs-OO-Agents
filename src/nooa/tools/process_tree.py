# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Identity-checked process tree snapshots for POSIX shell cleanup."""

import logging
import os
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path

from nooa._platform import require_posix

logger = logging.getLogger(__name__)
_USE_PROCFS = sys.platform == "linux"
ProcessIdentity = int | float  # Linux start ticks, or the native process creation time


def _linux_record(pid: int) -> tuple[int, int]:
    # comm may contain parentheses, spaces, or non-UTF-8 bytes.
    fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
    return int(fields[1]), int(fields[19])


def process_identity(pid: int) -> ProcessIdentity | None:
    """Read the current process start time. Missing or inaccessible: no identity."""
    require_posix("Shell process identity")
    if _USE_PROCFS:
        try:
            return _linux_record(pid)[1]
        except (OSError, IndexError, ValueError):
            return None
    import psutil

    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return None


def _process_rows() -> Iterator[tuple[int, int, ProcessIdentity]]:
    if _USE_PROCFS:
        # Task images may have /proc but no ps or psutil.
        for entry in Path("/proc").iterdir():
            if entry.name.isdecimal():
                pid = int(entry.name)
                try:
                    yield pid, *_linux_record(pid)
                except (OSError, IndexError, ValueError):
                    continue
    else:
        import psutil

        for pid in psutil.pids():
            try:
                proc = psutil.Process(pid)
                with proc.oneshot():
                    yield pid, proc.ppid(), proc.create_time()
            except psutil.Error:
                continue


def descendants(
    root: tuple[int, ProcessIdentity],
    *,
    exclude: Mapping[int, ProcessIdentity | None] | None = None,
) -> dict[int, ProcessIdentity]:
    """Snapshot PID/start-time pairs under root, pruning excluded service subtrees."""
    require_posix("Shell process tree")
    children: dict[int, list[tuple[int, ProcessIdentity]]] = {}
    try:
        for pid, parent, started in _process_rows():
            children.setdefault(parent, []).append((pid, started))
    except OSError as exc:
        logger.warning("Could not enumerate shell processes: %s", exc)
        return {}
    root_pid, root_started = root
    if process_identity(root_pid) != root_started:
        return {}  # exclude a tree discovered under a recycled shell PID
    found: dict[int, ProcessIdentity] = {}
    pending = list(children.get(root_pid, ()))
    while pending:
        pid, started = pending.pop()
        if pid == root_pid or pid in found:
            continue
        if exclude and pid in exclude and exclude[pid] in (None, started):
            continue  # if we couldn't identify a service root, err on the side of keeping it
        found[pid] = started
        pending.extend(children.get(pid, ()))
    return found


def signal_processes(targets: Mapping[int, ProcessIdentity | None], sig: int) -> bool:
    """Signal matching processes, descendants first. Return whether any signal was sent."""
    sent = False
    for pid, started in reversed(list(targets.items())):
        if started is None or process_identity(pid) != started:
            continue
        try:
            os.kill(pid, sig)
            sent = True
        except OSError:
            pass
    return sent
