# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A cell that names a non-UTF-8 file does not fail the call.

``os.listdir`` and ``Path.iterdir`` keep a non-UTF-8 byte of a file name as a lone
surrogate (``"\\udcff"`` for 0xff). A cell that printed such a name, or raised an
error naming it, put the surrogate in its ``PythonOutput``; storing that event in
the SQLite event store raised ``PydanticSerializationError`` and failed the whole
method call (seen in terminal-bench evals). The name is now stored, and shown to the
model, as the text ``\\udcff``.
"""

import json
from collections.abc import Iterator, Mapping
from typing import Any

import pytest

from nooa import Agent, strategy
from nooa.events import PythonOutput
from nooa.storage import SQLiteStorageManager
from nooa.strategies.codeact import CodeActStrategy
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

_NAME = 'os.fsdecode(b"report-\\xff.csv")'
_CELLS = {
    "stdout": f'import os\nprint("found", {_NAME})',
    "stderr": f'import os, sys\nprint("found", {_NAME}, file=sys.stderr)',
    "error": f'import os\nraise ValueError("cannot open " + {_NAME})',
}


def _cell(code: str, call_id: str) -> LLMResponse:
    return LLMResponse(
        raw_response=None,
        content="",
        tool_calls=[
            ToolCall(id=call_id, name="execute_python", arguments=json.dumps({"code": code}))
        ],
        finish_reason="tool_calls",
    )


def _texts(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _texts(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _texts(item)


class Worker(Agent, llm=FakeLLMClient()):
    @strategy(CodeActStrategy())
    async def work(self) -> str:
        """Do the work."""
        ...


@pytest.mark.parametrize("channel", ["stdout", "stderr", "error"])
async def test_a_cell_naming_a_non_utf8_file_does_not_fail_the_call(tmp_path, channel):
    llm = FakeLLMClient([_cell(_CELLS[channel], "c1"), _cell('return_result("done")', "c2")])
    with SQLiteStorageManager(tmp_path / "session.db") as storage:
        agent = Worker(llm=llm, storage=storage)

        assert await agent.work() == "done"

        (output,) = [
            event
            for event in agent.event_manager.values()
            if isinstance(event, PythonOutput) and event.tool_call_id == "c1"
        ]
        assert "report-\\udcff.csv" in getattr(output, channel)

    # The model saw the name as the same text: the context renderer escapes it too.
    sent = list(_texts(llm.calls[1].messages))
    assert any("report-\\udcff.csv" in text for text in sent)
    assert not any("\udcff" in text for text in sent)
