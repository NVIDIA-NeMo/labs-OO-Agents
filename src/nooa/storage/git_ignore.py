# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep a directory of session files out of version control."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

SESSIONS_GITIGNORE = "# NOOA session store; keep it out of version control.\n*\n"


def ignore_in_git(root: Path) -> None:
    """Keep a session store out of git: write ``root/.gitignore`` (``*``) if missing.

    Session stores normally live in the project (``.nooa/sessions``), so without
    this every turn shows up as changed files in git and editors. Both the CLI
    store and Atom's store call this when they create or open a session. A
    store shared by all workspaces (``NOOA_SESSIONS_DIR``) holds only session
    files, so ignoring everything in it is safe too. Never fails the caller.

    The rule only stops new files from being added. Session files that are
    already tracked stay tracked; untrack them once with
    ``git rm -r --cached .nooa/sessions``.

    The rule is written to a temporary file and published with a hard link,
    so a concurrent writer's ``.gitignore`` is never overwritten and a failed
    write never leaves an incomplete ``.gitignore`` behind.
    """
    ignore = root / ".gitignore"
    try:
        if ignore.exists():
            return
    except OSError:  # e.g. PermissionError on an inaccessible target
        return
    tmp = root / f".gitignore.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(SESSIONS_GITIGNORE, encoding="utf-8")
        os.link(tmp, ignore)
    except OSError:  # includes FileExistsError: another process won the race
        pass
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


__all__ = ["SESSIONS_GITIGNORE", "ignore_in_git"]
