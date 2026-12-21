# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record task requirements and the observed checks that support them."""

import shlex
from dataclasses import asdict, dataclass
from typing import Literal

from nooa import Context, Skill, hidden
from nooa.config import effective
from nooa.snapshot import cut, render_output
from nooa.storage.markers import snapshotable
from nooa.strategies.codeact import current_cell_tag
from nooa.strategy_validation import InvariantError
from nooa_atom.agent.work_shell import CommandResult, Shell
from nooa_atom.limits import AtomLimits


@dataclass
class _Check:
    requirement: str
    source: str
    state: Literal["pending", "passed", "failed", "blocked"] = "pending"
    evidence: str = ""


@snapshotable
class AcceptanceChecks(Skill):
    """Track material task requirements and run checks against the work you will deliver."""

    __nosnapshot__ = False
    context_block = ("task_acceptance_status", Context(expr="self.status()"))

    def __init__(self, state: dict | None = None) -> None:
        state = state or {}
        self._checks = [_Check(**item) for item in state.get("checks", ())]
        self._review_requested = state.get("review_requested", False)

    @hidden
    def to_dict(self) -> dict:
        return {
            "checks": [asdict(item) for item in self._checks],
            "review_requested": self._review_requested,
        }

    def add(self, requirement: str, *, source: str) -> int:
        """Keep a requirement visible through edits and retries. Cite the brief or input it comes from."""
        requirement, source = requirement.strip(), source.strip()
        if not requirement or not source:
            raise ValueError("Supply a requirement and the wording or input that establishes it.")
        for index, item in enumerate(self._checks, 1):
            if (item.requirement, item.source) == (requirement, source):
                return index
        self._checks.append(_Check(requirement, source))
        return len(self._checks)

    async def check(
        self, check_id: int, command: str, *, timeout: float | None = None
    ) -> CommandResult:
        """Run an assertion from the task workspace and record its exit status and cell reference.

        Choose inputs and expected behavior from the brief or original implementation.
        Rerun the check against the final work after relevant edits.
        """
        item = self._item(check_id)
        if not command.strip():
            raise ValueError("Supply a command that asserts the requirement.")
        item.state = "pending"
        item.evidence = ""
        # A failed pipeline stage or earlier assertion must not pass because a later command exits zero.
        script = f"bash -e -o pipefail -c {shlex.quote(command)}"
        async with Shell() as shell:
            result = await shell.run(
                script, **({"timeout": timeout} if timeout is not None else {})
            )
        item.state = "passed" if result.returncode == 0 and not result.timed_out else "failed"
        outcome = "timed out" if result.timed_out else f"exit code {result.returncode}"
        cell = current_cell_tag(self._agent)
        item.evidence = f"{outcome}, cell {cell}" if cell else outcome
        return result

    def blocked(self, check_id: int, reason: str) -> None:
        """Record why this requirement cannot be checked. It stays unresolved in the handoff."""
        item = self._item(check_id)
        if not (reason := reason.strip()):
            raise ValueError("Explain what prevents checking this requirement.")
        item.state = "blocked"
        item.evidence = reason

    @hidden
    def status(self) -> str:
        rows = [
            f"{index}. [{item.state}] {item.requirement}\n   Source: {item.source}"
            + (f"\n   Evidence: {item.evidence}" if item.evidence else "")
            for index, item in enumerate(self._checks, 1)
        ]
        return self._render(rows)

    @hidden
    def review(self) -> None:
        pending = self._unresolved(include_blocked=False)
        if pending and not self._review_requested:
            self._review_requested = True
            raise InvariantError(
                "Review unresolved task acceptance checks before finishing. Run targeted checks for what "
                "can still be verified and report any remaining gaps.\n" + pending
            )

    @hidden
    def unresolved(self) -> str:
        return self._unresolved(include_blocked=True)

    def _item(self, check_id: int) -> _Check:
        if not 1 <= check_id <= len(self._checks):
            raise ValueError(f"No acceptance check with ID {check_id}.")
        return self._checks[check_id - 1]

    def _unresolved(self, *, include_blocked: bool) -> str:
        return self._render(
            [
                f"- {index}. [{item.state}] {item.requirement}"
                + (f" ({item.evidence})" if item.evidence else "")
                for index, item in enumerate(self._checks, 1)
                if item.state != "passed" and (include_blocked or item.state != "blocked")
            ]
        )

    @staticmethod
    def _render(rows: list[str]) -> str:
        budget = effective(AtomLimits).acceptance_status_chars
        return render_output(cut("\n".join(rows), head=budget, tail=0))
