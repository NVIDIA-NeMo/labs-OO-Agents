# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional final file checks for a caller-designated submission directory."""

import stat
from pathlib import Path

from nooa import Skill, hidden
from nooa.interactive import TaskResult
from nooa.strategy_validation import InvariantError


class CompletionArtifacts(Skill):
    """Record the actual deliverables before completing a task with a configured output directory."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._receipt: dict[str, tuple[int, ...]] | None = None
        self._blocked: TaskResult | None = None

    def check(self) -> list[str]:
        """Record the current files after verifying their content and finishing cleanup.

        Returns file names relative to the output directory. At least one must be
        nonempty. Check again after changing any file. This records file state only.
        """
        self._receipt = None
        self._blocked = None
        files = self._current_files()
        if not any(size > 0 for _, _, size, _, _ in files.values()):
            raise ValueError(
                f"Write at least one nonempty deliverable in {self._directory}, then check again."
            )
        self._receipt = files
        return sorted(files)

    def blocked(self, reason: str) -> TaskResult:
        """Build the result for a task that could not produce any deliverable. Explain the blocker."""
        reason = reason.strip()
        if not reason:
            raise ValueError("State the blocker and why it prevents a deliverable.")
        if self._current_files():
            raise ValueError(
                "The output directory has files. Check and report any usable partial work."
            )
        self._receipt = None
        result = TaskResult(
            solution_description="Blocked before producing a deliverable.",
            evidence=reason,
            how_to_verify="",
            report=f"Blocked: {reason}",
        )
        self._blocked = result.model_copy()
        return result

    @hidden
    def require_current(self, result: TaskResult) -> None:
        try:
            files = self._current_files()
        except (OSError, ValueError) as error:
            raise InvariantError(f"Could not check {self._directory}: {error}") from None
        if not files and self._blocked is not None and result == self._blocked:
            return
        if self._receipt is None:
            raise InvariantError(
                f"Before returning a TaskResult, write and verify the deliverables in {self._directory}, "
                "then call self.completion_artifacts.check(). If genuinely blocked with no deliverable, "
                "return_result(self.completion_artifacts.blocked(reason))."
            )
        if files != self._receipt:
            raise InvariantError(
                "Deliverables changed after the artifact check. Verify the final files again, then call "
                "self.completion_artifacts.check() before returning."
            )

    def _current_files(self) -> dict[str, tuple[int, ...]]:
        directory = self._directory
        if directory.resolve() != directory:
            raise ValueError("The submission directory must not traverse symbolic links.")
        if not directory.exists():
            return {}
        if not directory.is_dir():
            raise ValueError("The submission path must be a directory.")

        def fail(error: OSError) -> None:
            raise error

        files = {}
        for folder, _, names in directory.walk(on_error=fail):
            for name in names:
                path = folder / name
                relative = str(path.relative_to(directory))
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(
                        f"Expected a regular file in the submission directory: {relative!r}."
                    )
                files[relative] = (
                    info.st_dev,
                    info.st_ino,
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                )
        return files
