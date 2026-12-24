# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atom's task-side workbook skill."""

import json
import shlex
from pathlib import Path

from nooa import Skill
from nooa_atom.agent.work_shell import Shell

_HELPER = Path(__file__).with_name("pivot_workbook.py")


class WorkbookPivots(Skill):
    """Create and inspect native Excel PivotTables. Use for tasks that explicitly request them.

    Probe for task-side LibreOffice Calc before choosing workbook tooling. Prepare the source
    worksheet and its headers, then create the pivots in blank cells before the final handoff.
    Inspect the actual submitted XLSX after any subsequent workbook edits.
    """

    async def probe(self) -> dict:
        """Check whether the task environment exposes a LibreOffice executable."""
        return await self._run("probe")

    async def create(self, workbook: str, output: str, pivots: list[dict]) -> dict:
        """Create native PivotTables and verify the saved XLSX, reopening and refreshing each table.

        Supply a draft XLSX, an output XLSX, and one or more pivot specifications. For example:
        {"name": "ByRegion", "source_sheet": "Data", "source_range": "A1:C24",
         "destination_sheet": "Summary", "destination_cell": "B2",
         "rows": ["Region"], "columns": ["Period"], "values": {"Sales": "sum"}}

        Use exact header text. The source range includes headers. Rows, columns and filters are
        optional lists. Values support sum, count, average, min and max. An absent destination
        sheet is created. Use an empty area on existing sheets. Calc re-saves the full workbook,
        so use a separate output when you need to keep the original workbook.
        """
        return await self._run("create", workbook=workbook, output=output, pivots=pivots)

    async def inspect(self, workbook: str) -> list[dict]:
        """Read the saved XLSX's native pivot objects, output locations and data sources."""
        return await self._run("inspect", workbook=workbook)

    async def _run(self, action: str, **inputs):
        command = shlex.join(("python3", "-", action, json.dumps(inputs)))
        async with Shell() as shell:
            result = await shell.run(
                command, stdin=_HELPER.read_text(encoding="utf-8"), timeout=105
            )
        if result.timed_out:
            raise RuntimeError("The workbook operation timed out.")
        if result.returncode:
            raise RuntimeError(
                result.stderr.strip() or f"The workbook operation exited {result.returncode}."
            )
        return json.loads(result.stdout)
