# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A ``checked`` call's own stdout/stderr is held until its check decides.

Accepted or repaired: the output reaches the cell (or the terminal) unchanged.
Rejected or the check failed: it is dropped, so nothing the call printed
(possibly the rejected content) reaches the model's history.
"""

import asyncio
import json
import os
import re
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
from nooa.config import CaptureConfig, CodeActConfig, TruncationConfig
from nooa.events import PythonOutput, ResultStatus, SemanticCheckRecord
from nooa.llm import ToolCall
from nooa.llm.testing import fake_llm
from nooa.llm_types import LLMResponse
from nooa.overflow import OverflowDir
from nooa.runtime.context_vars import capture_overflow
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


class Stalled(SemanticType):
    text: str

    @classmethod
    async def validate_semantic(cls, value, ctx):
        STALLED[0].set()
        await asyncio.Event().wait()  # cancelled while the check is awaited


STALLED: list[asyncio.Event] = []  # set by the running test's loop


class StalledFetcher(Agent, llm=fake_llm()):
    @checked
    async def fetch(self) -> Stalled:
        print(f"held {CANARY}")
        return Stalled(text="x")


async def test_direct_call_cancelled_in_its_check_drops_output_and_restores_streams(capsys):
    """A cancel during the check: no verdict, so the held output is dropped; streams work after."""
    STALLED[:] = [asyncio.Event()]
    agent = StalledFetcher()
    task = asyncio.ensure_future(agent.fetch())
    await asyncio.wait_for(STALLED[0].wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    print("after")
    out, err = capsys.readouterr()
    assert CANARY not in out + err
    assert out == "after\n"
    assert not [e for e in agent.event_manager.values() if isinstance(e, SemanticCheckRecord)]


@pytest.mark.parametrize("strategy_type", [CodeActStrategy, CodeActV2])
async def test_cell_cancelled_in_a_checked_calls_check(strategy_type):
    STALLED[:] = [asyncio.Event()]
    llm = fake_llm(_cell(strategy_type, "print('before')\nawait self.fetch()", "c0"))

    class Worker(StalledFetcher, llm=llm):
        @strategy(strategy_type(config=CodeActConfig(prefill=None)))
        async def run(self) -> str:
            """Fetch."""
            ...

    agent = Worker()
    try:
        task = asyncio.ensure_future(agent.run())
        await asyncio.wait_for(STALLED[0].wait(), timeout=10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        outputs = [e for e in agent.event_manager.values() if isinstance(e, PythonOutput)]
        [output] = outputs
        assert output.execution_status == ResultStatus.CANCELLED
        assert "before" in output.stdout
        assert CANARY not in output.stdout + output.stderr
    finally:
        await agent.aclose()


SMALL = TruncationConfig(capture=CaptureConfig(max_stdout=40, max_stderr=20, tail=10))


class Chatty(Agent, llm=fake_llm(), truncation=SMALL):
    @checked
    async def fetch(self, text: str) -> Screened:
        for index in range(1000):
            print(f"line {index}")
        print("stderr " + "e" * 500, file=sys.stderr)
        return Screened(text=text)


async def test_held_output_is_bounded_by_the_capture_limits(capsys):
    """The hold keeps at most the cell capture's chars per stream; the rest is a cut line."""
    agent = Chatty()
    await agent.fetch("accept")
    out, err = capsys.readouterr()
    whole = "".join(f"line {index}\n" for index in range(1000))
    assert out.startswith(whole[:30])
    assert out.endswith(whole[-10:])
    assert f"[... {len(whole) - 40:,} chars omitted; full output not kept]" in out
    assert len(out) < 200
    assert err.startswith("stderr ") and err.endswith("e" * 9 + "\n")
    assert "chars omitted" in err
    assert "no file has it" in err  # outside a cell: no file
    assert len(err) < 120


async def test_bounded_hold_still_drops_everything_on_rejection(capsys):
    with pytest.raises(SemanticRejection):
        await Chatty().fetch("reject")
    out, err = capsys.readouterr()
    assert out + err == ""


VALIDATOR = "CANARY-validator-print-5d7e"


class Noisy(SemanticType):
    text: str

    @classmethod
    def validate_semantic(cls, value, ctx):
        print(f"validator saw {VALIDATOR} {value.text}")
        print(f"validator err {VALIDATOR}", file=sys.stderr)
        if value.text == "reject":
            raise InvariantError("rejected")
        if value.text == "crash":
            raise RuntimeError("crashed")
        if value.text == "repair":
            return cls(text="repaired")
        return None


class NoisyFetcher(Agent, llm=fake_llm()):
    @checked
    async def fetch(self, text: str) -> Noisy:
        print(f"body {text}")
        return Noisy(text=text)


@pytest.mark.parametrize(
    ("text", "error"), [("reject", SemanticRejection), ("crash", SemanticCheckError)]
)
async def test_validator_output_is_dropped_when_rejected(text, error, capsys):
    with pytest.raises(error):
        await NoisyFetcher().fetch(text)
    out, err = capsys.readouterr()
    assert VALIDATOR not in out + err
    assert out + err == ""


@pytest.mark.parametrize("text", ["accept", "repair"])
async def test_validator_output_is_released_after_the_body_when_accepted(text, capsys):
    await NoisyFetcher().fetch(text)
    out, err = capsys.readouterr()
    assert out == f"body {text}\nvalidator saw {VALIDATOR} {text}\n"
    assert err == f"validator err {VALIDATOR}\n"


class Unbroken(Agent, llm=fake_llm(), truncation=SMALL):
    @checked
    async def fetch(self, text: str) -> Screened:
        sys.stdout.write("x" * 31)
        sys.stdout.write("y" * 5)
        return Screened(text=text)


async def test_held_output_past_the_head_room_but_not_cut_is_released_as_written(capsys):
    """Past the head room but within the limit: no cut, so no separator is inserted."""
    await Unbroken().fetch("accept")
    out, _ = capsys.readouterr()
    assert out == "x" * 31 + "y" * 5


FILED = TruncationConfig(
    capture=CaptureConfig(max_stdout=40, max_stderr=20, tail=10, file_backed=True)
)


class FiledChatty(Agent, llm=fake_llm(), truncation=FILED):
    @checked
    async def fetch(self, text: str) -> Screened:
        for index in range(1000):
            print(f"line {index}")
        return Screened(text=text)


def _overflow_path(stdout: str) -> str:
    match = re.search(r"full output: (\S+)\]", stdout)
    assert match, stdout
    return match.group(1)


@pytest.mark.parametrize("strategy_type", [CodeActStrategy, CodeActV2])
async def test_cell_overflow_file_holds_the_whole_output_of_an_accepted_checked_call(
    strategy_type,
):
    """The hold spills past its limit to an overflow file and releases all of it to the cell."""
    llm = fake_llm(
        _cell(strategy_type, "print('before')\nawait self.fetch('accept')", "accepted-cell"),
        _cell(strategy_type, "await self.fetch('reject')", "rejected-cell"),
        _cell(strategy_type, 'return_result("done")', "done-cell"),
    )

    class Worker(FiledChatty, llm=llm, truncation=FILED):
        @strategy(strategy_type(config=CodeActConfig(prefill=None)))
        async def run(self) -> str:
            """Fetch, then return done."""
            ...

    whole = "before\n" + "".join(f"line {index}\n" for index in range(1000))
    agent = Worker()
    with OverflowDir() as folder:
        token = capture_overflow.set(folder)
        try:
            assert await agent.run() == "done"
            outputs = {
                e.tool_call_id: e
                for e in agent.event_manager.values()
                if isinstance(e, PythonOutput)
            }
            accepted = outputs["accepted-cell"]
            assert "not kept" not in accepted.stdout
            with open(_overflow_path(accepted.stdout), encoding="utf-8") as file:
                assert file.read() == whole
            rejected = outputs["rejected-cell"]
            assert "line" not in rejected.stdout
            # The accepted cell's file is the only one left: the holds' own files are gone.
            assert os.listdir(folder.path) == [os.path.basename(_overflow_path(accepted.stdout))]
        finally:
            capture_overflow.reset(token)
            await agent.aclose()


async def test_hold_longer_than_one_overflow_file_says_no_file_has_the_cut_part():
    """The rest does not fit one file: the cut line says so, and no hold file is left."""
    llm = fake_llm(
        _cell(CodeActV2, "await self.fetch('accept')", "accepted-cell"),
        _cell(CodeActV2, 'return_result("done")', "done-cell"),
    )

    class Worker(FiledChatty, llm=llm, truncation=FILED):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def run(self) -> str:
            """Fetch, then return done."""
            ...

    agent = Worker()
    with OverflowDir(file_bytes=100) as folder:
        token = capture_overflow.set(folder)
        try:
            assert await agent.run() == "done"
            [accepted] = [
                e
                for e in agent.event_manager.values()
                if isinstance(e, PythonOutput) and e.tool_call_id == "accepted-cell"
            ]
            # The cell's notice names only a prefix of its file, never the whole output.
            assert "holds the first 100 of" in accepted.stdout
            assert "full output:" not in accepted.stdout
            # The file is a true prefix: the hold forwarded its own file's start first.
            [name] = os.listdir(folder.path)
            with open(os.path.join(folder.path, name), encoding="utf-8") as file:
                prefix = file.read()
            whole = "".join(f"line {index}\n" for index in range(1000))
            assert len(prefix) == 100 and whole.startswith(prefix)
        finally:
            capture_overflow.reset(token)
            await agent.aclose()
