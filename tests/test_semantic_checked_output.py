# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A ``checked`` call's own stdout/stderr is held until its check decides.

Accepted or repaired: the output reaches the cell (or the terminal) unchanged.
Rejected or the check failed: it is dropped, so nothing the call printed
(possibly the rejected content) reaches the model's history.
"""

import json
import sys

import pytest

from nooa import (
    Agent,
    InvariantError,
    SemanticCheckError,
    SemanticRejection,
    SemanticType,
    checked,
    strategy,
)
from nooa.config import CodeActConfig
from nooa.events import PythonOutput
from nooa.llm import ToolCall
from nooa.llm.testing import fake_llm
from nooa.llm_types import LLMResponse
from nooa.strategies import CodeActStrategy, CodeActV2

CANARY = "CANARY-held-output-91c2"


class Screened(SemanticType):
    text: str

    @classmethod
    def validate_semantic(cls, value, ctx):
        if value.text == "reject":
            raise InvariantError(f"rejected: {CANARY}")
        if value.text == "crash":
            raise RuntimeError(f"crashed: {CANARY}")
        if value.text == "repair":
            return cls(text="repaired")
        return None


class Fetcher(Agent, llm=fake_llm()):
    @checked
    async def fetch(self, text: str) -> Screened:
        print(f"stdout {CANARY} {text}")
        print(f"stderr {CANARY} {text}", file=sys.stderr)
        return Screened(text=text)

    @checked
    async def failing(self) -> Screened:
        print(f"body {CANARY}")
        raise ValueError("body failed")


@pytest.mark.parametrize("text", ["accept", "repair"])
async def test_direct_call_forwards_output_when_accepted(text, capsys):
    result = await Fetcher().fetch(text)
    assert result.text == ("repaired" if text == "repair" else text)
    out, err = capsys.readouterr()
    assert out == f"stdout {CANARY} {text}\n"
    assert err == f"stderr {CANARY} {text}\n"


@pytest.mark.parametrize(
    ("text", "error"), [("reject", SemanticRejection), ("crash", SemanticCheckError)]
)
async def test_direct_call_drops_output_when_rejected(text, error, capsys):
    with pytest.raises(error) as caught:
        await Fetcher().fetch(text)
    assert CANARY not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    out, err = capsys.readouterr()
    assert CANARY not in out + err


async def test_body_error_keeps_its_output(capsys):
    with pytest.raises(ValueError, match="body failed"):
        await Fetcher().failing()
    assert capsys.readouterr().out == f"body {CANARY}\n"


def _cell(strategy_type, code, call_id):
    name = strategy_type()._python_tool_name()
    return LLMResponse(
        content="",
        tool_calls=[ToolCall(id=call_id, name=name, arguments=json.dumps({"code": code}))],
        finish_reason="tool_calls",
    )


@pytest.mark.parametrize("strategy_type", [CodeActStrategy, CodeActV2])
async def test_cell_output_of_checked_calls(strategy_type):
    llm = fake_llm(
        _cell(
            strategy_type,
            "print('before')\n"
            "try:\n"
            "    await self.fetch('reject')\n"
            "except Exception as error:\n"
            "    print('caught', type(error).__name__)\n"
            "print('after')",
            "rejected-cell",
        ),
        _cell(strategy_type, "x = await self.fetch('accept')\nprint(x.text)", "accepted-cell"),
        _cell(strategy_type, "await self.fetch('crash')", "crashed-cell"),
        _cell(strategy_type, 'return_result("done")', "done-cell"),
    )

    class Worker(Fetcher, llm=llm):
        @strategy(strategy_type(config=CodeActConfig(prefill=None)))
        async def run(self) -> str:
            """Fetch, then return done."""
            ...

    agent = Worker()
    try:
        assert await agent.run() == "done"
        outputs = {
            e.tool_call_id: e for e in agent.event_manager.values() if isinstance(e, PythonOutput)
        }
        rejected = outputs["rejected-cell"]
        assert rejected.stdout == "before\ncaught SemanticRejection\nafter\n"
        assert CANARY not in rejected.stderr
        accepted = outputs["accepted-cell"]
        assert f"stdout {CANARY} accept" in accepted.stdout
        assert f"stderr {CANARY} accept" in accepted.stderr
        crashed = outputs["crashed-cell"]
        assert "SemanticCheckError" in (crashed.error or "")
        for text in (crashed.stdout, crashed.stderr, crashed.error or ""):
            assert CANARY not in text
        # Request n follows cell n: the model saw only the accepted call's output.
        assert CANARY not in str(llm.requests[1])
        assert CANARY in str(llm.requests[2])
        assert str(llm.requests[3]).count(CANARY) == str(llm.requests[2]).count(CANARY)
    finally:
        await agent.aclose()
