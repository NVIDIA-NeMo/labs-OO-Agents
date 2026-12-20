# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A directory descriptor shared by staged task skills, shells and file anchors."""

import errno
import os
import stat
import weakref
from contextlib import contextmanager
from pathlib import Path
from threading import Lock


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
        # Both names select the same pin. Keep the source spelling for shell PWD
        # and file diagnostics; I/O beneath it still starts from the descriptor.
        if self.live_path is not None and path.is_relative_to(self.live_path):
            return self.source / path.relative_to(self.live_path)
        return path if path.is_relative_to(self.source) else path.resolve()

    def opener(self, name: str, flags: int) -> int:
        path = Path(name)
        if path.is_relative_to(self.source):
            return os.open(path.relative_to(self.source), flags, 0o666, dir_fd=self.fd)
        return os.open(path, flags, 0o666)

    def mkdir_parents(self, path: Path) -> None:
        if not path.is_relative_to(self.source):
            path.mkdir(parents=True, exist_ok=True)
            return
        current = Path()
        for part in path.relative_to(self.source).parts:
            current /= part
            try:
                os.mkdir(current, dir_fd=self.fd)
            except FileExistsError:
                pass  # The next mkdir/open will reject a non-directory component.


# Process-wide bound on descriptors retained by staged Match objects. Never evict a
# live pin: its open descriptor prevents inode reuse until the last Match is gone.
# The budget is shared by every staged shell in the process, so the Matches that fill it
# may belong to another skill's shell: capacity comes back when any of them is released,
# not only those of the shell that met the limit.
_MAX_MATCH_PINS = 32
_pin_lock = Lock()
_pins: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


class MatchPinLimitError(ValueError):
    """A new Match would exceed the process-wide retained handle limit."""


class CapturedFile:
    """A selected descriptor and the directory that interprets its logical path."""

    def __init__(self, directory: PinnedDirectory | None, fd: int):
        self.directory = directory
        self._fd = fd

    def retain(self) -> "CapturedFile":
        selected = os.fstat(self._fd)
        key = (self.directory, selected.st_dev, selected.st_ino)
        with _pin_lock:
            existing = _pins.get(key)
            if existing is not None:
                return existing
            if len(_pins) >= _MAX_MATCH_PINS:
                raise MatchPinLimitError(
                    "Staged Match handle limit reached. The limit is shared by all staged "
                    "skill shells of this process: release older Matches, of this shell or "
                    "another skill's, and retry"
                )
            pin = CapturedFile(self.directory, os.dup(self._fd))
            weakref.finalize(pin, os.close, pin._fd)
            _pins[key] = pin
            return pin

    def read_opener(self, name: str, flags: int) -> int:
        # Only for the initial bounded read; it consumes the captured descriptor's offset.
        return os.dup(self._fd)

    def checked_opener(self, name: str, flags: int) -> int:
        # Open without waiting for a peer or modifying the selection before validation.
        open_flags = (flags & ~(os.O_CREAT | os.O_TRUNC)) | os.O_NONBLOCK | os.O_NOCTTY
        try:
            opener = self.directory.opener if self.directory else os.open
            fd = opener(name, open_flags)
        except OSError as error:
            if error.errno in (errno.ENXIO, errno.EISDIR):
                raise FileIdentityChanged(name) from error
            raise
        try:
            selected = os.fstat(fd)
            if not stat.S_ISREG(selected.st_mode) or not os.path.samestat(
                selected, os.fstat(self._fd)
            ):
                raise FileIdentityChanged(name)
            if not flags & os.O_NONBLOCK:
                os.set_blocking(fd, True)
            if flags & os.O_TRUNC:
                os.ftruncate(fd, 0)
        except BaseException:
            os.close(fd)
            raise
        return fd


@contextmanager
def select_file(path: Path, directory: PinnedDirectory | None, *, regular_only: bool = False):
    """Hold the initial selection across a bounded read and checked write or Match capture."""
    opener = directory.opener if directory else os.open
    flags = os.O_RDONLY
    if regular_only:
        from nooa._platform import require_posix

        require_posix("checked substring edits")
        flags |= os.O_NONBLOCK | os.O_NOCTTY
    fd = opener(str(path), flags)
    try:
        if regular_only and not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Expected a regular file for substring replacement: {path}")
        yield CapturedFile(directory, fd)
    finally:
        os.close(fd)


class FileIdentityChanged(ValueError):
    """The name used to open a captured file now selects a different file."""

    def __init__(self, name: str):
        super().__init__(f"File identity changed before edit: {name}")
