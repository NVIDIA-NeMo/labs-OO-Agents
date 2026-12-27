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


def _linux_fields(pid: int) -> list[bytes]:
    # comm may contain parentheses, spaces, or non-UTF-8 bytes.
    return Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()


def process_identity(pid: int) -> ProcessIdentity | None:
    """Read the current process start time. Missing or inaccessible: no identity."""
    require_posix("Shell process identity")
    if _USE_PROCFS:
        try:
            return int(_linux_fields(pid)[19])
        except (OSError, IndexError, ValueError):
            return None
    import psutil

    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return None


def command_name(pid: int) -> str:
    """The name of the command ``pid`` runs, for a log line; ``?`` where it cannot be read."""
    if _USE_PROCFS:
        try:
            return (
                Path(f"/proc/{pid}/comm").read_text(encoding="utf-8", errors="replace").strip()
                or "?"
            )
        except OSError:
            return "?"
    import psutil

    try:
        return psutil.Process(pid).name() or "?"
    except psutil.Error:
        return "?"


def _process_rows() -> Iterator[tuple[int, int, ProcessIdentity]]:
    if _USE_PROCFS:
        # Task images may have /proc but no ps or psutil.
        for entry in Path("/proc").iterdir():
            if entry.name.isdecimal():
                pid = int(entry.name)
                try:
                    fields = _linux_fields(pid)
                    yield pid, int(fields[1]), int(fields[19])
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


def exited(pid: int) -> bool:
    """Positive evidence of exit, including a zombie; unreadable is not exited."""
    if _USE_PROCFS:
        try:
            return _linux_fields(pid)[0] in (b"Z", b"X")
        except ProcessLookupError:
            return True
        except FileNotFoundError:
            # A restricted procfs can hide live processes. Confirm absence with the kernel.
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            except OSError:
                pass
            return False
        except (OSError, IndexError):
            return False
    import psutil

    try:
        return psutil.Process(pid).status() in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)
    except psutil.NoSuchProcess:
        return True
    except psutil.Error:
        return False


def group_members(pgid: int) -> dict[int, ProcessIdentity | None]:
    """Snapshot live group members, retaining unknown identities as evidence of survivors."""
    if _USE_PROCFS:
        pids = (int(entry.name) for entry in Path("/proc").iterdir() if entry.name.isdecimal())
    else:
        import psutil

        pids = iter(psutil.pids())
    members = {}
    for pid in pids:
        try:
            if os.getpgid(pid) != pgid:
                continue
            started = process_identity(pid)
            if exited(pid):
                continue
            if os.getpgid(pid) == pgid:  # bracket the identity read with membership checks
                members[pid] = started
        except ProcessLookupError:
            continue
    return members


def descendants(
    root: tuple[int, ProcessIdentity],
    *,
    exclude: Mapping[int, ProcessIdentity | None] | None = None,
) -> dict[int, ProcessIdentity]:
    """Snapshot PID/start-time pairs under root, pruning excluded service subtrees."""
    return descendants_of({root[0]: root[1]}, exclude=exclude)


def descendants_of(
    roots: Mapping[int, ProcessIdentity | None],
    *,
    exclude: Mapping[int, ProcessIdentity | None] | None = None,
) -> dict[int, ProcessIdentity]:
    """Take one tree snapshot for a set of previously identified roots."""
    if not roots:
        return {}
    require_posix("Shell process tree")
    children: dict[int, list[tuple[int, ProcessIdentity]]] = {}
    try:
        for pid, parent, started in _process_rows():
            children.setdefault(parent, []).append((pid, started))
    except OSError as exc:
        logger.warning("Could not enumerate shell processes: %s", exc)
        return {}
    found: dict[int, ProcessIdentity] = {}
    pending = [
        child
        for pid, started in roots.items()
        if started is not None and process_identity(pid) == started
        for child in children.get(pid, ())
    ]
    while pending:
        pid, started = pending.pop()
        if pid in roots or pid in found:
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
