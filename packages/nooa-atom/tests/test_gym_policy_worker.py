# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Actual worker/Responses serialization into HTTPX MockTransport; no sockets/provider."""

import asyncio
import json
import os
import socket
import traceback

import httpx
import pytest
from atom_test_agents import atom_harness
from nooa_atom.benchmark_policy import POLICY, BenchmarkPolicyViolation
from nooa_bench.gym import GymEpisode, _RecordingClient
from nooa_bench.gym_worker import main

from nooa.llm.testing import fake_llm

DONE = "return_result(TaskResult(solution_description='s', evidence='e', how_to_verify='v', report='accepted'))"


def _atom(tools, llm, **kwargs):
    """An AtomHarness for one episode, with the environment's tools in its set-up."""
    return atom_harness(llm, tools=tools, **kwargs)


class IgnoringHarness:
    benchmark_policy_required = True

    def __init__(self, **kwargs):
        pass  # A stale artifact that accepts and ignores policy kwargs.

    async def solve(self, task):
        raise AssertionError("missing policy must be caught before invoke")


@pytest.fixture
async def wire(monkeypatch):
    # conftest disables only the optional local-viewer discovery probe. Runtime
    # event subscriptions, middleware, and _ToolHooks remain live and are asserted.
    # A prior test may already have installed optional LiteLLM viewer callbacks.
    # Stub only that outbound journal sink, not runtime hooks/middleware or HTTP
    # policy serialization. This fixture exercises the local artifact, not OTLP.
    monkeypatch.setattr("nooa.tracing._litellm_journal._post_json", lambda *args, **kwargs: None)
    scripts, calls, clients, transports = [], [], [], []
    blocked = []

    def deny(*args, **kwargs):
        blocked.append((str(args), "".join(traceback.format_stack(limit=28))))
        raise AssertionError("real network forbidden by offline fixture")

    async def deny_async(*args, **kwargs):
        deny()

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", deny)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", deny_async)

    async def respond(request):
        body = json.loads(request.content)
        calls.append((body, request.headers["x-session-id"]))
        assert scripts, "unexpected model request"
        script = scripts.pop(0)
        if isinstance(script, asyncio.Event):
            await script.wait()
            raise AssertionError("cancelled mock request should not finish")
        offered = {tool["name"] for tool in body.get("tools", [])}
        tool = "python_cell" if "python_cell" in offered else "execute_python"
        if isinstance(script, dict):
            output = [
                {
                    "type": "message",
                    "id": f"msg_{len(calls)}",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": json.dumps(script), "annotations": []}
                    ],
                }
            ]
        else:
            output = [
                {
                    "type": "function_call",
                    "id": f"fc_{len(calls)}",
                    "call_id": f"call_{len(calls)}",
                    "name": tool,
                    "arguments": json.dumps({"code": script}),
                    "status": "completed",
                }
            ]
        return httpx.Response(
            200,
            json={
                "id": f"resp_{len(calls)}",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "gym-policy",
                "output": output,
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
        )

    original = _RecordingClient.__init__

    def init(client, *args, **kwargs):
        original(client, *args, **kwargs)
        clients.append(client)
        http = client._http
        transports.extend([http._transport, *[t for t in http._mounts.values() if t is not None]])
        mock = httpx.MockTransport(respond)
        http._transport = mock
        http._mounts = dict.fromkeys(http._mounts, mock)

    monkeypatch.setattr(_RecordingClient, "__init__", init)
    yield scripts, calls, clients
    for client in clients:
        await client.aclose()
    for transport in transports:
        await transport.aclose()
    assert not blocked, "\n".join(stack for _, stack in blocked)


def payload(tmp_path, *, agent="nooa_atom.gym:AtomHarness", **updates):
    data = {
        "agent": agent,
        "task": "ordinary task quoting DoneReflectionPlan _reflect_done_plan name_session",
        "workdir": str(tmp_path),
        "model_url": "http://policy.invalid/v1",
        "agent_kwargs": {
            "benchmark_policy": POLICY,
            "experimental_done_reflection": False,
            "benchmark_allow_session_titles": False,
            "experimental_reflection_min_turns": 1,
            "experimental_reflection_min_seconds": 0,
            "sessions_dir": str(tmp_path / "sessions"),
            "session_name": "fixed_host_task",
        },
    }
    data.update(updates)
    inputs, output = tmp_path / "input.json", tmp_path / "output.json"
    inputs.write_text(json.dumps(data))
    return data, inputs, output


def read(output):
    episode = GymEpisode.from_json(output.read_text())
    receipt_path = output.parent / episode.runtime["benchmark_policy_path"]
    assert receipt_path.name == output.name + ".atom-policy.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["run_id"] == episode.runtime["benchmark_policy_run_id"]
    return episode, receipt


async def test_worker_actual_constructor_to_session_and_wire_map(tmp_path, wire, monkeypatch):
    from contextvars import ContextVar

    from nooa_atom import gym

    parent_marker = ContextVar("parent_marker", default=False)
    factory = gym.create_session_agent

    def isolated_factory(options, storage):
        assert not parent_marker.get()
        return factory(options, storage)

    monkeypatch.setattr(gym, "create_session_agent", isolated_factory)
    scripts, calls, _ = wire
    scripts.append(DONE)
    _, inputs, output = payload(tmp_path)
    token = parent_marker.set(True)
    try:
        await main(inputs, output)
    finally:
        parent_marker.reset(token)
    episode, receipt = read(output)
    assert episode.stop_reason == "completed" and receipt["verdict"] == "pass"
    assert episode.return_value["report"] == "accepted"
    # The receipt's path is the worker's and travels in the set-up, not as a constructor argument.
    assert not [
        e for e in json.loads(episode.runtime["setup"]) if e["item"] == "benchmark_policy_path"
    ]
    assert [
        e["outcome"] for e in json.loads(episode.runtime["setup"]) if e["item"] == "nemo.reflection"
    ] == ["loaded"]
    assert len(calls) == len(episode.model_calls) == 1
    [session] = receipt["sessions"]
    assert session["runtime_namespace"] == "session" and session["runtime_reflection"] is False
    assert session["ready_context_session_id"] == session["session_id"]
    assert session["initial"]["name"] == "fixed_host_task"
    assert session["initial"]["title"] is None
    mapping = {row["invocation_id"]: row for row in receipt["invocations"]}
    for (body, header), record in zip(calls, episode.model_calls, strict=True):
        assert record.request == body and record.invocation_id == header
        assert mapping[header]["session_id"] == session["session_id"] != header
        assert mapping[header]["http_dispatches"] == 1
        assert "DoneReflectionPlan" in json.dumps(body)  # quoted data is not reflection
    assert receipt["observed_attempt_counts"] == {
        "reflection": 0,
        "title_generation": 0,
        "rename": 0,
        "title_mutation": 0,
    }


async def test_worker_child_keeps_outer_wire_and_tool_correlation_without_titling(tmp_path, wire):
    scripts, calls, _ = wire
    scripts.extend(
        [
            "await self.jobs.launch(Subagent('not a display title').run('work'), name='kid')\n"
            + DONE,
            DONE,
        ]
    )
    _, inputs, output = payload(tmp_path)
    await main(inputs, output)
    episode, receipt = read(output)
    assert episode.stop_reason == "completed" and len(receipt["sessions"]) == 2
    mapping = {row["invocation_id"]: row["session_id"] for row in receipt["invocations"]}
    assert {mapping[header] for _, header in calls} == {
        row["session_id"] for row in receipt["sessions"]
    }
    assert len(calls) == len(episode.model_calls) == 2
    assert episode.terminal_response_id == episode.model_calls[0].response["id"]
    assert episode.terminal_response_id != episode.model_calls[1].response["id"]
    assert all(
        row["initial"]["title"] is row["final"]["title"] is None for row in receipt["sessions"]
    )
    assert all(record.invocation_id in mapping for record in episode.tool_calls)


@pytest.mark.parametrize(
    "method,kind",
    [
        ("_reflect_done_plan({})", "reflection"),
        ("name_session('quoted _reflect_done_plan')", "title_generation"),
        ("rename_session('new')", "rename"),
    ],
)
async def test_worker_latched_attempt_overrides_model_done_and_never_dispatches_predict(
    tmp_path, wire, method, kind
):
    scripts, calls, _ = wire
    scripts.append("try:\n await self." + method + "\nexcept RuntimeError:\n pass\n" + DONE)
    _, inputs, output = payload(tmp_path)
    await main(inputs, output)
    episode, receipt = read(output)
    assert episode.stop_reason == "error" and episode.return_value is None
    assert receipt["verdict"] == "fail" and receipt["observed_attempt_counts"][kind] == 1
    assert len(calls) == len(episode.model_calls) == 1
    assert all(not (body.get("text") or {}).get("format") for body, _ in calls)


@pytest.mark.parametrize(
    "missing",
    [
        "benchmark_policy",
        "experimental_done_reflection",
        "benchmark_allow_session_titles",
    ],
)
async def test_worker_missing_constructor_configuration_writes_failed_receipt_without_requests(
    tmp_path, wire, missing
):
    data, inputs, output = payload(tmp_path)
    del data["agent_kwargs"][missing]
    inputs.write_text(json.dumps(data))
    await main(inputs, output)
    episode, receipt = read(output)
    assert episode.stop_reason == "error" and receipt["verdict"] == "fail"
    assert receipt["phase"] == "final" and not receipt["sessions"] and not wire[1]


async def test_worker_stale_ignoring_harness_gets_durable_failure_before_invoke(tmp_path, wire):
    _, inputs, output = payload(tmp_path, agent=f"{__name__}:IgnoringHarness")
    await main(inputs, output)
    episode, receipt = read(output)
    assert episode.stop_reason == "error" and receipt["verdict"] == "fail"
    assert receipt["violations"][0]["code"] == "policy_guard_missing"
    assert not wire[1]


async def test_worker_cancellation_retains_policy_sidecar_but_no_success_output(tmp_path, wire):
    scripts, calls, _ = wire
    scripts.append(asyncio.Event())
    _, inputs, output = payload(tmp_path)
    task = asyncio.create_task(main(inputs, output))
    try:
        async with asyncio.timeout(30):
            while not calls:
                await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert not output.exists()  # preserves worker's ordinary-cancellation contract
    receipt = json.loads(output.with_name(output.name + ".atom-policy.json").read_text())
    assert receipt["phase"] == "final" and receipt["outcome"] == "cancelled"
    assert all(row["closed"] for row in receipt["sessions"])


async def test_worker_ordinary_predict_with_quoted_markers_is_not_forbidden(tmp_path, wire):
    scripts, calls, _ = wire
    scripts.extend(
        [
            "@strategy(PredictStrategy())\nasync def ordinary_echo(text: str) -> str:\n \"Return ordinary input data, not maintenance or a title.\"\n ...\nanswer=await ordinary_echo('DoneReflectionPlan _reflect_done_plan name_session')\nassert answer == 'ok'\n"
            + DONE,
            {"value": "ok"},
        ]
    )
    _, inputs, output = payload(tmp_path)
    await main(inputs, output)
    episode, receipt = read(output)
    assert episode.stop_reason == "completed" and receipt["verdict"] == "pass"
    assert len(calls) == len(episode.model_calls) == 2
    predict = calls[1][0]
    assert predict["text"]["format"]["name"] == "OrdinaryEchoResponse"
    assert "DoneReflectionPlan" in json.dumps(predict["input"])
    assert all(count == 0 for count in receipt["observed_attempt_counts"].values())


@pytest.mark.parametrize("violation", [False, True])
async def test_worker_sigterm_checkpoint_is_incomplete_until_final_coverage_and_never_masks_violation(
    tmp_path, wire, monkeypatch, violation
):
    import signal

    scripts, calls, _ = wire
    callbacks = {}
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda sig, fn: callbacks.__setitem__(sig, fn))
    monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: callbacks.pop(sig, None))
    if violation:
        scripts.append(
            "try:\n await self.rename_session('denied')\nexcept RuntimeError:\n pass\nawait asyncio.sleep(1000)"
        )
    else:
        scripts.append(asyncio.Event())
    _, inputs, output = payload(tmp_path)
    task = asyncio.create_task(main(inputs, output))
    try:
        async with asyncio.timeout(30):
            while not calls:
                await asyncio.sleep(0.01)
            if violation:
                while True:
                    try:
                        before = output.read_bytes()
                    except FileNotFoundError:  # the earlier checkpoint has been invalidated
                        pass
                    else:
                        if GymEpisode.from_json(before).runtime.get("benchmark_policy_violations"):
                            break
                    await asyncio.sleep(0.01)
        callbacks[signal.SIGTERM]()
        if violation:
            assert output.read_bytes() == before
            checkpoint = GymEpisode.from_json(before)
            assert (
                checkpoint.stop_reason == "error"
                and checkpoint.runtime["benchmark_policy_violations"]
            )
        else:
            checkpoint, interim = read(output)
            assert interim["phase"] == "pending"
            assert checkpoint.stop_reason == "timeout_exceeded"
            assert checkpoint.runtime["benchmark_policy_verdict"] == "incomplete"
        await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    episode, receipt = read(output)
    assert receipt["phase"] == "final" and all(row["closed"] for row in receipt["sessions"])
    assert episode.runtime["stop_signal"] == "SIGTERM"
    assert episode.stop_reason == ("error" if violation else "timeout_exceeded")
    assert receipt["verdict"] == ("fail" if violation else "pass")
    assert not callbacks


@pytest.mark.parametrize("late_violation", [False, True])
async def test_sigterm_skips_a_busy_policy_guard(tmp_path, wire, monkeypatch, late_violation):
    import signal
    import threading

    callbacks = {}
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda sig, fn: callbacks.update({sig: fn}))
    monkeypatch.setattr(loop, "remove_signal_handler", callbacks.pop)
    requested = asyncio.Event()

    class StalledCall(asyncio.Event):
        async def wait(self):
            loop.call_soon_threadsafe(requested.set)
            return await super().wait()

    scripts, _, clients = wire
    scripts.extend(["print('working')", StalledCall()])
    _, inputs, output = payload(tmp_path)
    task = asyncio.create_task(main(inputs, output))
    held, release, expired = threading.Event(), threading.Event(), threading.Event()

    def hold_guard():
        guard = clients[0]._required_episode_policy
        with guard._lock:
            held.set()
            if not release.wait(5):  # unblock a regressed deadline render
                expired.set()
            if late_violation:
                guard.violate("title_mutation")

    holder = threading.Thread(target=hold_guard)
    try:
        await asyncio.wait_for(requested.wait(), 30)
        holder.start()
        assert held.wait(5)
        before = output.read_bytes()
        receipt_path = output.with_name(output.name + ".atom-policy.json")
        before_receipt = receipt_path.read_bytes()
        assert GymEpisode.from_json(before).stop_reason == "checkpoint"
        callbacks[signal.SIGTERM]()
        assert task.cancelling() and not expired.is_set()
        assert output.read_bytes() == before  # no unverified timeout result
        assert receipt_path.read_bytes() == before_receipt
        release.set()
        holder.join(5)
        assert not holder.is_alive()
        await task
    finally:
        release.set()
        if holder.ident is not None:
            holder.join(5)
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    episode, receipt = read(output)
    assert receipt["phase"] == "final" and episode.runtime["stop_signal"] == "SIGTERM"
    assert episode.stop_reason == ("error" if late_violation else "timeout_exceeded")
    assert receipt["verdict"] == ("fail" if late_violation else "pass")
    assert episode.runtime["benchmark_policy_violations"] == (
        "title_mutation" if late_violation else ""
    )


@pytest.mark.parametrize("violation", [False, True])
async def test_a_checkpoint_under_a_policy_stays_a_checkpoint_unless_a_rule_was_broken(
    tmp_path, wire, violation
):
    """A worker that is killed without warning leaves its last checkpoint as the result. Gym
    recognises it by the stop reason `checkpoint` and, when it stopped the worker at its time
    budget, grades the rollout as unfinished. Under a policy the checkpoint was saved as an
    error, so such a rollout failed and was run again. The checkpoint of a run that broke a rule
    is still an error, and it is saved when the rule is broken: a kill must not hide it."""
    scripts, calls, clients = wire
    if violation:
        # The cell breaks a rule and runs on; no model call follows that could save anything.
        scripts.append(
            "try:\n await self.rename_session('denied')\nexcept RuntimeError:\n pass\nawait asyncio.sleep(1000)"
        )
    else:
        scripts.extend(["print('working')", asyncio.Event()])
    _, inputs, output = payload(tmp_path)
    task = asyncio.create_task(main(inputs, output))
    try:
        async with asyncio.timeout(30):
            while scripts or (
                violation and clients[0]._required_episode_policy.counts["rename"] == 0
            ):
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
        saved = GymEpisode.from_json(output.read_text())
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    # What the result file held while the worker was still running, as after a SIGKILL.
    assert saved.runtime["benchmark_policy_required"] == "true"
    assert "benchmark_policy_verdict" not in saved.runtime
    assert "stop_signal" not in saved.runtime
    if violation:
        assert saved.stop_reason == "error"
        assert saved.runtime["benchmark_policy_violations"]
        assert "benchmark policy verdict missing" in saved.error
    else:
        assert saved.stop_reason == "checkpoint", saved.error
        assert "benchmark_policy_violations" not in saved.runtime


async def test_a_failed_save_of_a_broken_rule_does_not_leave_the_earlier_checkpoint(
    tmp_path, wire, monkeypatch
):
    """The checkpoint before the violation says nothing of it. If the save that records the
    violation fails and the worker is then killed, that earlier checkpoint must not be what Gym
    reads: it would be graded as a run that only ran out of time."""
    from pathlib import Path

    scripts, calls, clients = wire
    scripts.extend(
        [
            "print('working')",
            "try:\n await self.rename_session('denied')\nexcept RuntimeError:\n pass\nawait asyncio.sleep(1000)",
        ]
    )
    _, inputs, output = payload(tmp_path)
    original = Path.write_text
    clean: list[str] = []

    def failing(self, data, *args, **kwargs):
        if self.parent == output.parent and self.name.startswith(f".{output.name}."):
            if "benchmark_policy_violations" in data:
                raise OSError("disk full")
            clean.append(GymEpisode.from_json(data).stop_reason)
        return original(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", failing)
    task = asyncio.create_task(main(inputs, output))
    try:
        async with asyncio.timeout(30):
            while scripts or clients[0]._required_episode_policy.counts["rename"] == 0:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
        assert clean and set(clean) == {"checkpoint"}  # a clean checkpoint was on disk before
        assert not output.exists()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_a_rule_broken_after_the_stop_takes_back_the_result_the_stop_saved(
    tmp_path, wire, monkeypatch
):
    """The stop at the time budget saves a result Gym may grade. A rule the agent breaks while it
    winds down comes after that save. If the worker is then killed before its final write, the
    stop's clean result must not be what Gym reads."""
    import signal

    scripts, calls, clients = wire
    callbacks = {}
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda sig, fn: callbacks.__setitem__(sig, fn))
    monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: callbacks.pop(sig, None))
    scripts.append(
        "try:\n await asyncio.sleep(1000)\nexcept asyncio.CancelledError:\n pass\n"
        "try:\n await self.rename_session('denied')\nexcept RuntimeError:\n pass\n"
        "await asyncio.sleep(2)"  # the run is still winding down while the test looks
    )
    _, inputs, output = payload(tmp_path)
    task = asyncio.create_task(main(inputs, output))
    try:
        async with asyncio.timeout(30):
            while not calls:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)  # the cell is asleep
            callbacks[signal.SIGTERM]()
            saved, _ = read(output)
            assert saved.stop_reason == "timeout_exceeded"  # gradable, as no rule was broken
            while clients[0]._required_episode_policy.counts["rename"] == 0:
                await asyncio.sleep(0.01)
        # The worker has not ended: the cell sleeps on. This is what a kill would leave.
        assert not task.done()
        left = GymEpisode.from_json(output.read_text())
        assert left.stop_reason == "error"
        assert left.runtime["benchmark_policy_violations"]
        await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    episode, receipt = read(output)
    assert episode.stop_reason == "error" and receipt["verdict"] == "fail"


def read_late_policy_error(output):
    episode, receipt = read(output)
    assert episode.stop_reason == "error" and episode.return_value is None
    assert episode.runtime["benchmark_policy_phase"] == receipt["phase"] == "final"
    assert episode.runtime["benchmark_policy_verdict"] == receipt["verdict"] == "fail"
    codes = [row["code"] for row in receipt["violations"]]
    assert codes == ["title_mutation"]
    assert episode.runtime["benchmark_policy_violations"] == ",".join(codes)
    return episode


@pytest.mark.parametrize("fail_final_save", [False, True])
async def test_a_rule_broken_after_the_final_result_was_built_is_not_saved_as_a_clean_run(
    tmp_path, wire, monkeypatch, fail_final_save
):
    """Model code can leave a thread behind that breaks a rule after the turn has ended. If
    that happens between building the final result and saving it, the result is out of date:
    it must not be saved as the clean, finished run it describes."""
    scripts, calls, clients = wire
    scripts.append(DONE)
    _, inputs, output = payload(tmp_path)
    original = GymEpisode.to_json
    late: list[str] = []

    def to_json(self, *args, **kwargs):
        if self.stop_reason == "completed" and not late:
            late.append("broken")
            clients[0]._required_episode_policy.violate("title_mutation")
        if fail_final_save and late and self.stop_reason == "error" and kwargs.get("requests"):
            raise OSError("cannot save final policy error")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(GymEpisode, "to_json", to_json)
    if fail_final_save:
        with pytest.raises(OSError, match="cannot save final policy error"):
            await main(inputs, output)
        if output.exists():  # An earlier error checkpoint is safe; a gradable result is not.
            left = GymEpisode.from_json(output.read_text())
            assert left.stop_reason == "error" and left.return_value is None
            assert left.runtime["benchmark_policy_violations"] == "title_mutation"
    else:
        await main(inputs, output)
        read_late_policy_error(output)
    assert late


async def test_a_rule_broken_after_a_stopped_run_wound_down_is_not_saved_as_a_stop(
    tmp_path, wire, monkeypatch
):
    """The same late violation, after a stop at the time budget whose turn wound down with a
    passing verdict. The stop must not turn the error back into a gradable `timeout_exceeded`."""
    import signal

    scripts, calls, clients = wire
    callbacks = {}
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda sig, fn: callbacks.__setitem__(sig, fn))
    monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: callbacks.pop(sig, None))
    scripts.append(asyncio.Event())
    _, inputs, output = payload(tmp_path)
    original = GymEpisode.to_json
    late: list[str] = []

    def to_json(self, *args, **kwargs):
        final = self.runtime.get("benchmark_policy_verdict") == "pass"
        if self.stop_reason == "timeout_exceeded" and final and not late:
            late.append("broken")
            clients[0]._required_episode_policy.violate("title_mutation")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(GymEpisode, "to_json", to_json)
    task = asyncio.create_task(main(inputs, output))
    try:
        async with asyncio.timeout(30):
            while not calls:
                await asyncio.sleep(0.01)
        callbacks[signal.SIGTERM]()
        await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert late
    assert read_late_policy_error(output).runtime["stop_signal"] == "SIGTERM"


async def test_two_threads_that_break_rules_at_once_do_not_block_each_other(
    tmp_path, wire, monkeypatch
):
    """The guard refuses some calls while it holds its own lock, and model code can run on
    several threads. Saving a violation must therefore never hold the worker's file lock while
    it waits for the guard's lock, or two threads could wait for each other for ever."""
    import threading
    from pathlib import Path

    scripts, calls, clients = wire
    scripts.extend(
        [
            "print('working')",
            "try:\n await self.rename_session('denied')\nexcept RuntimeError:\n pass\n"
            "await asyncio.sleep(1000)",
        ]
    )
    _, inputs, output = payload(tmp_path)
    original_unlink = Path.unlink
    threads: list[threading.Thread] = []
    holds_guard_lock = threading.Event()

    def refuse_under_the_guard_lock(guard):
        with guard._lock:
            holds_guard_lock.set()
            try:
                guard.refuse("identity_or_title_bound_exceeded")
            except BenchmarkPolicyViolation:
                pass  # The refusal is expected; its recorded code is asserted below.

    def unlink(self, *args, **kwargs):
        result = original_unlink(self, *args, **kwargs)
        guard = clients[0]._required_episode_policy if clients else None
        if self == output and guard is not None and not threads:
            # This thread is removing the earlier checkpoint for its own violation. A second
            # thread now takes the guard's lock and breaks a rule under it.
            thread = threading.Thread(target=refuse_under_the_guard_lock, args=(guard,))
            threads.append(thread)
            thread.start()
            assert holds_guard_lock.wait(timeout=10)
        return result

    monkeypatch.setattr(Path, "unlink", unlink)
    task = asyncio.create_task(main(inputs, output))
    try:
        async with asyncio.timeout(30):
            while scripts or clients[0]._required_episode_policy.counts["rename"] == 0:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
        assert threads
        threads[0].join(timeout=10)
        assert not threads[0].is_alive()
        left = GymEpisode.from_json(output.read_text())
        assert left.stop_reason == "error"
        assert "identity_or_title_bound_exceeded" in left.runtime["benchmark_policy_violations"]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_a_model_that_only_replies_in_plain_text_ends_as_a_named_stop(tmp_path, wire):
    """The model's own failure to act is a stop Gym can grade, like an iteration limit: the worker
    names it, and the policy still passes. It used to be reported as a plain error, which Gym
    treats as a broken run and runs again."""
    scripts, calls, _ = wire
    scripts.extend([{"note": "I am done"}] * 6)  # replies with text and no tool call
    _, inputs, output = payload(tmp_path)
    await main(inputs, output)
    episode, receipt = read(output)
    assert episode.stop_reason == "text_only_limit_exceeded", episode.error
    assert "plain text without a tool call" in episode.error
    assert receipt["verdict"] == "pass" and receipt["phase"] == "final"
    assert episode.return_value is None


async def test_worker_missing_final_verdict_interface_cannot_be_replaced_by_done(
    tmp_path, wire, monkeypatch
):
    from nooa_atom import gym

    from nooa.agentdoc import hidden

    class MissingFinalVerdict(gym.AtomHarness):
        @hidden
        def benchmark_policy_receipt(self):
            return None

    # f497's harness is a real Agent: method mutation is correctly forbidden.
    # Simulate an incompatible artifact by defining its override normally.
    monkeypatch.setattr(gym, "AtomHarness", MissingFinalVerdict)
    wire[0].append(DONE)
    _, inputs, output = payload(tmp_path)
    await main(inputs, output)
    episode, receipt = read(output)
    assert episode.stop_reason == "error" and episode.return_value is None
    assert receipt["verdict"] == "fail"
    assert "harness_verdict_mismatch" in {row["code"] for row in receipt["violations"]}


async def test_worker_receipt_write_failure_leaves_no_success_output(tmp_path, wire, monkeypatch):
    from nooa_atom.benchmark_policy import BenchmarkPolicyGuard, BenchmarkPolicyViolation

    original = BenchmarkPolicyGuard._write

    def broken(guard):
        if guard.finalized:
            raise OSError("receipt writer failed")
        return original(guard)

    monkeypatch.setattr(BenchmarkPolicyGuard, "_write", broken)
    wire[0].append(DONE)
    _, inputs, output = payload(tmp_path)
    with pytest.raises(BenchmarkPolicyViolation, match="verdict missing"):
        await main(inputs, output)
    assert not output.exists()
    receipt = json.loads(output.with_name(output.name + ".atom-policy.json").read_text())
    assert receipt["phase"] == "pending"


async def test_worker_cannot_redirect_receipt_with_agent_kwargs(tmp_path, wire):
    data, inputs, output = payload(tmp_path)
    data["agent_kwargs"]["benchmark_policy_path"] = str(tmp_path / "redirected.json")
    inputs.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="worker-owned"):
        await main(inputs, output)
    assert not wire[1] and not output.exists() and not (tmp_path / "redirected.json").exists()


async def test_worker_shell_is_completion_only_and_does_not_add_model_calls(tmp_path, wire):
    scripts, calls, _ = wire
    # Output, then a pause past the former 1-second preview window, then more output.
    command = "printf READY; sleep 1.3; printf END"
    scripts.append(
        f"work=self.jobs.launch(Shell().run({command!r}), name='live')\n"
        "seen=[part async for part in work]\n"
        "result=await work\n"
        "assert seen == [] and result.stdout == 'READYEND', (seen, result)\n" + DONE
    )
    _, inputs, output = payload(tmp_path)
    await main(inputs, output)
    episode, receipt = read(output)
    assert episode.stop_reason == "completed" and receipt["verdict"] == "pass"
    assert len(calls) == len(episode.model_calls) == 1
    assert receipt["sessions"][0]["runtime_namespace"] == "session"
    assert all(count == 0 for count in receipt["observed_attempt_counts"].values())


@pytest.mark.parametrize("cancelled", [False, True], ids=["exception", "cancel"])
@pytest.mark.parametrize("child", [False, True], ids=["root", "child"])
async def test_worker_cleanup_failure_cannot_return_an_accepted_task_result(
    tmp_path, wire, monkeypatch, cancelled, child
):
    from nooa_atom.session.session import Session

    original = Session._close_step
    seen = []

    async def fail_agent_close(session, what, step):
        if what == "closing the agent" and bool(session.parent_id) is child:
            seen.append(session)

            async def fail():
                raise (asyncio.CancelledError if cancelled else OSError)("SECRET_WORKER_CLEANUP")

            step = fail
        return await original(session, what, step)

    monkeypatch.setattr(Session, "_close_step", fail_agent_close)
    scripts, calls, _ = wire
    if child:
        scripts.append(
            "await self.jobs.launch(Subagent('child').run('task'), name='child')\n" + DONE
        )
    scripts.append(DONE)
    _, inputs, output = payload(tmp_path)
    try:
        await main(inputs, output)
        episode, receipt = read(output)
        assert episode.stop_reason == "error" and episode.return_value is None
        assert receipt["phase"] == "final" and receipt["verdict"] == "fail"
        row = next(row for row in receipt["sessions"] if row["session_id"] == seen[0].id)
        assert row["cleanup"]["error_count"] == 1
        assert all(row["closed"] for row in receipt["sessions"])
        assert "SECRET_WORKER_CLEANUP" not in json.dumps(receipt) + (episode.error or "")
        assert len(calls) == 1 + int(child)
    finally:
        for session in seen:
            await session._agent.aclose()


class AlternateEntryHarness:
    def __init__(self, llm, **kwargs):
        pass

    async def solve(self, task):
        raise AssertionError("worker ignored explicit entry method")

    async def work(self, task):
        return {"task": task}


async def test_worker_entry_and_startup_environment_names_only(tmp_path, wire, monkeypatch):
    for name in list(os.environ):
        if name.startswith(("OTLP_", "OTEL_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("OTLP_ENDPOINT", "DO_NOT_RECORD_THIS_VALUE")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "DO_NOT_RECORD_SECRET_HEADERS")
    _, inputs, output = payload(
        tmp_path, agent=f"{__name__}:AlternateEntryHarness", agent_kwargs={}, turn_method="work"
    )
    await main(inputs, output)
    episode = GymEpisode.from_json(output.read_text())
    assert episode.stop_reason == "completed" and episode.return_value["task"]
    assert episode.runtime["trace_env"] == "OTEL_EXPORTER_OTLP_HEADERS,OTLP_ENDPOINT"
    assert "DO_NOT_RECORD" not in output.read_text()
    assert "otlp_endpoint" not in episode.runtime and not wire[1]


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"tool_binding": "unsupported:bind"}, "requires tool_binding=null"),
        ({"tools": [{}]}, "without tool_access"),
    ],
)
async def test_atom_worker_rejects_unbound_gym_tools_before_inference(
    tmp_path, wire, updates, message
):
    _, inputs, output = payload(tmp_path, **updates)
    with pytest.raises(ValueError, match=message):
        await main(inputs, output)
    assert not wire[1] and not output.exists()


async def test_worker_requires_actual_task_result(tmp_path, wire, monkeypatch):
    from nooa_atom.session.session import Session

    from nooa.interactive import Done

    original = Session.prompt

    async def wrong_result(session, *args, **kwargs):
        await original(session, *args, **kwargs)
        return Done.model_construct(explanation="done", result="not a TaskResult")

    monkeypatch.setattr(Session, "prompt", wrong_result)
    wire[0].append(DONE)
    _, inputs, output = payload(tmp_path)
    await main(inputs, output)
    episode, receipt = read(output)
    assert episode.stop_reason == "error" and episode.return_value is None
    assert "without a TaskResult" in episode.error
    assert receipt["verdict"] == "pass"  # result-contract failure, not a policy violation


@pytest.mark.parametrize("child,violate", [(False, False), (True, False), (True, True)])
async def test_worker_native_file_exports_and_policy_correlation(
    tmp_path, wire, monkeypatch, child, violate
):
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider

    import nooa.atif.install as atif_install
    import nooa.tracing as tracing
    from nooa.agent import Agent
    from nooa.runtime.hooks import get_hooks, set_hooks

    prior_hooks = get_hooks()
    provider = TracerProvider(shutdown_on_exit=False)
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", provider)
    monkeypatch.setattr(tracing, "_enabled", False)
    monkeypatch.setattr(tracing, "_provider", None)
    monkeypatch.setattr(tracing, "_hooks", None)
    # Optional LiteLLM callbacks are not the native hooks/exports under test.
    monkeypatch.setattr(tracing, "_instrument_litellm", lambda provider: None)
    monkeypatch.setattr(Agent, "__init__", Agent.__init__)
    monkeypatch.setattr(atif_install, "_AGENT_INIT_PATCHED", False)
    monkeypatch.setattr(atif_install, "_ENABLE_ATIF_CONFIG", {})
    scripts, calls, _ = wire
    reply = (
        "try:\n await self.rename_session('forbidden')\nexcept RuntimeError:\n pass\n" + DONE
        if violate
        else DONE
    )
    scripts.extend(
        ["await self.jobs.launch(Subagent('child').run('work'), name='kid')\n" + DONE, reply]
        if child
        else [reply]
    )
    artifacts = tmp_path / "artifacts"
    _, inputs, output = payload(
        tmp_path,
        artifacts_dir=str(artifacts),
        atif=True,
        trace_jsonl=True,
        otlp_endpoint=None,
        tool_binding=None,
        turn_method="solve",
    )
    try:
        await main(inputs, output)
        tracing.flush_traces(timeout_millis=1000)
        episode, receipt = read(output)
        assert episode.stop_reason == ("error" if violate else "completed")
        assert receipt["verdict"] == ("fail" if violate else "pass")
        if violate:
            assert (
                episode.return_value is None and receipt["observed_attempt_counts"]["rename"] == 1
            )
        assert len(receipt["sessions"]) == (2 if child else 1)
        assert len(episode.model_calls) == len(calls) == (2 if child else 1)
        assert episode.terminal_response_id == episode.model_calls[0].response["id"]
        assert "otlp_endpoint" not in episode.runtime
        atif_files = list((artifacts / "atif").rglob("*.json"))
        agent_files = [path for path in atif_files if path.parent.name == "AtomAgent"]
        wrapper_files = [path for path in atif_files if path.parent.name == "AtomHarness"]
        assert len(agent_files) == (2 if child else 1)
        assert len(wrapper_files) == 1  # actual f497 Agent-based harness, not a native child
        assert all(json.loads(path.read_text())["steps"] for path in agent_files)
        traces = list((artifacts / "traces").rglob("*.jsonl"))
        assert traces and all(path.stat().st_size for path in traces)
        for path in traces:
            for line in path.read_text().splitlines():
                assert json.loads(line)
        assert all(
            record.invocation_id in {row["invocation_id"] for row in receipt["invocations"]}
            for record in episode.model_calls
        )
    finally:
        provider.shutdown()
        set_hooks(prior_hooks)


@pytest.mark.parametrize("state", ["running", "waiting", "queued"])
async def test_worker_rejects_real_unfinished_children_and_closes_them(
    tmp_path, wire, monkeypatch, state
):
    from nooa_atom.session.registry import SessionRegistry
    from nooa_atom.session.session import Session

    from nooa.runtime.channels import QueueManager

    published = []
    registries = []
    original_publish = SessionRegistry._publish
    original_prompt = Session.prompt
    original_wait = QueueManager.wait_ready
    hold_queue = asyncio.Event()
    observed = []

    def publish(registry, session, reservation):
        published.append(session)
        registries.append(registry)
        return original_publish(registry, session, reservation)

    async def wait_ready(manager, *args, **kwargs):
        if state == "queued" and any(
            manager is child._agent.queue_manager for child in published[1:]
        ):
            await hold_queue.wait()
        return await original_wait(manager, *args, **kwargs)

    async def prompt(session, *args, **kwargs):
        outcome = await original_prompt(session, *args, **kwargs)
        if published and session is published[0]:
            # Admit real child work at the host boundary after a valid root Done.
            # Generated root Done already refuses its own live jobs, so asking the
            # model to violate that invariant would test a repair loop, not this seam.
            child = await registries[0].create(
                session.options.inherit(name="pending-child", kept=True, turn_method="handle_work"),
                parent_id=session.id,
                initial_items=[("user_messages", "work")],
            )
            async with asyncio.timeout(10):
                while True:
                    ready = (
                        len(wire[1]) == 2
                        if state == "running"
                        else child.last_outcome_kind == "waiting"
                        if state == "waiting"
                        else child.has_queued_input()
                    )
                    if ready:
                        observed.append((state, child.id))
                        break
                    await asyncio.sleep(0)
        return outcome

    monkeypatch.setattr(SessionRegistry, "_publish", publish)
    monkeypatch.setattr(QueueManager, "wait_ready", wait_ready)
    monkeypatch.setattr(Session, "prompt", prompt)
    scripts = wire[0]
    scripts.append(DONE)
    if state == "running":
        scripts.append(asyncio.Event())
    elif state == "waiting":
        scripts.append(
            "self.jobs.launch(asyncio.sleep(3600), name='pending')\n"
            "return_result(Waiting(explanation='work pending', on=['pending']))"
        )
    _, inputs, output = payload(tmp_path)
    await main(inputs, output)
    episode, receipt = read(output)
    assert observed and len(published) == len(receipt["sessions"]) == 2
    assert episode.stop_reason == "error" and episode.return_value is None
    assert "unfinished work" in episode.error
    assert all(session._closed for session in published)
    assert all(
        job.status != "running" for session in published for job in session._agent.jobs.list()
    )
    assert all(row["cleanup"]["error_count"] == 0 for row in receipt["sessions"])


@pytest.mark.parametrize("obsolete", ["legacy", "call", "session", None])
async def test_worker_rejects_removed_namespace_selector_before_model_call(
    tmp_path, wire, obsolete
):
    data, inputs, output = payload(tmp_path)
    data["agent_kwargs"]["experimental_namespace"] = obsolete
    inputs.write_text(json.dumps(data))
    await main(inputs, output)
    episode, receipt = read(output)
    assert episode.stop_reason == "error" and receipt["verdict"] == "fail"
    assert receipt["phase"] == "final" and not receipt["sessions"] and not wire[1]


async def test_atom_calls_an_environment_tool_and_the_receipt_names_it(tmp_path, wire):
    from nooa_bench.gym import TaskTool as Tool
    from nooa_bench.gym import run_gym_episode
    from pydantic import BaseModel, Field

    class MessageArgs(BaseModel):
        text: str = Field(description="What to say to the user")

    sent: list[str] = []

    async def message_user(**arguments):
        sent.append(arguments["text"])
        return "the user says: Tuesday"

    scripts, calls, _ = wire
    scripts.extend(["print(await self.task_tools.message_user(text='which day?'))", DONE])
    receipt_path = tmp_path / "output.json.atom-policy.json"
    episode = await run_gym_episode(
        lambda llm, tools: _atom(
            tools,
            llm,
            workdir=str(tmp_path),
            sessions_dir=str(tmp_path / "sessions"),
            benchmark_policy=POLICY,
            experimental_done_reflection=False,
            benchmark_allow_session_titles=False,
            benchmark_policy_path=str(receipt_path),
        ),
        lambda agent: agent.solve("ask the user which day it is"),
        model_url="http://policy.invalid/v1",
        tools=[
            Tool(
                name="message_user",
                description="Send a message to the user and return the reply.",
                callable=message_user,
                parameters_model=MessageArgs,
            )
        ],
        policy_required=True,
        policy_path=receipt_path,
    )
    assert episode.stop_reason == "completed", episode.error
    assert sent == ["which day?"]
    # The model is told what the environment provides and how to call it.
    first = json.dumps(calls[0][0])
    assert "self.task_tools" in first and "message_user" in first
    assert "Send a message to the user and return the reply." in first
    # Apart from the skill's import path, nothing the model reads names the benchmark framework.
    prompt = json.dumps(calls[0][0]["input"]).lower()
    assert "gym" not in prompt.replace("nooa_bench.gym", "")
    # The reply reached the model: the second request shows the cell's printed output.
    assert "the user says: Tuesday" in json.dumps(calls[1][0])
    receipt = json.loads(receipt_path.read_text())
    assert receipt["verdict"] == "pass"
    assert "message_user" in json.dumps(receipt)


@pytest.mark.parametrize("presentation", ["prefix", "index", "skill", "deferred"])
async def test_the_tasks_tools_are_a_named_skill_with_or_without_their_api_in_the_prompt(
    tmp_path, wire, monkeypatch, presentation
):
    from nooa_bench.gym import TaskTool as Tool
    from nooa_bench.gym import run_gym_episode

    monkeypatch.chdir(tmp_path)

    async def message_user(**arguments):
        return "the user says: Tuesday"

    scripts, calls, _ = wire
    scripts.extend(
        [
            "print(self.skills.doc('task_tools'))\n"
            "print(await self.task_tools.message_user(text='which day?'))",
            DONE,
        ]
    )
    episode = await run_gym_episode(
        lambda llm, tools: _atom(
            tools,
            llm,
            workdir=str(tmp_path),
            sessions_dir=str(tmp_path / "sessions"),
            benchmark_policy=POLICY,
            experimental_done_reflection=False,
            benchmark_allow_session_titles=False,
            benchmark_policy_path=str(tmp_path / "output.json.atom-policy.json"),
            task_tools_presentation=presentation,
        ),
        lambda agent: agent.solve("ask the user which day it is"),
        model_url="http://policy.invalid/v1",
        tools=[
            Tool(
                name="message_user",
                description="Send a message to the user and return the reply.",
                callable=message_user,
            )
        ],
        policy_required=True,
        policy_path=tmp_path / "output.json.atom-policy.json",
    )
    assert episode.stop_reason == "completed", episode.error
    first, second = (json.dumps(body) for body, _ in calls)
    # This root does not delegate, so it is told nothing about workers.
    assert "Only you have the task's tools" not in first
    # Except when deferred, the skill is active under a name the model can find.
    assert ("task_tools, todo" in first) is (presentation != "deferred")
    # Only the prefix presentation spells the API out before the model asks.
    described = "Send a message to the user and return the reply." in first
    assert described is (presentation == "prefix")
    # The index names the skill, its tools and the lookup; deferred names only the search.
    index_line = (
        "`task_tools`: Tools provided for this task, called as "
        "`await self.task_tools.<name>(...)`: message_user."
    )
    assert (index_line in first) is (presentation == "index")
    assert ("self.skills.doc('task_tools')" in first) is (presentation == "index")
    assert ("tools that are not listed here" in first) is (presentation == "deferred")
    if presentation == "deferred":
        assert "message_user" not in json.dumps(calls[0][0]["input"])
    # Looking the skill up prints its API, and the tool works.
    state = "available" if presentation == "deferred" else "active"
    assert f"task_tools (code, {state})" in second and "async def message_user" in second
    assert "the user says: Tuesday" in second


async def test_an_orchestrating_root_is_told_that_the_tasks_tools_are_its_alone(
    tmp_path, wire, monkeypatch
):
    """A worker the root delegates to has no ``self.task_tools``: the root has to know."""
    from nooa_bench.gym import TaskTool as Tool
    from nooa_bench.gym import run_gym_episode

    monkeypatch.chdir(tmp_path)

    async def message_user(**arguments):
        return "ok"

    scripts, calls, _ = wire
    scripts.append(DONE)
    await run_gym_episode(
        lambda llm, tools: _atom(
            tools,
            llm,
            turn_method="handle_orchestrate",
            workdir=str(tmp_path),
            sessions_dir=str(tmp_path / "sessions"),
            benchmark_policy=POLICY,
            experimental_done_reflection=False,
            benchmark_allow_session_titles=False,
            benchmark_policy_path=str(tmp_path / "output.json.atom-policy.json"),
        ),
        lambda agent: agent.solve("ask the user which day it is"),
        model_url="http://policy.invalid/v1",
        tools=[Tool(name="message_user", description="Ask the user.", callable=message_user)],
        policy_required=True,
        policy_path=tmp_path / "output.json.atom-policy.json",
    )
    first = json.dumps(calls[0][0])
    assert "Only you have the task's tools (`self.task_tools`)" in first


async def test_a_delegated_worker_is_told_that_it_does_not_have_the_tasks_tools(
    tmp_path, wire, monkeypatch
):
    from nooa_bench.gym import TaskTool as Tool
    from nooa_bench.gym import run_gym_episode

    monkeypatch.chdir(tmp_path)

    async def message_user(**arguments):
        return "ok"

    scripts, calls, _ = wire
    scripts.extend(
        ["await self.jobs.launch(Subagent('child').run('work'), name='kid')\n" + DONE, DONE]
    )
    episode = await run_gym_episode(
        lambda llm, tools: _atom(
            tools,
            llm,
            workdir=str(tmp_path),
            sessions_dir=str(tmp_path / "sessions"),
            benchmark_policy=POLICY,
            experimental_done_reflection=False,
            benchmark_allow_session_titles=False,
            benchmark_policy_path=str(tmp_path / "output.json.atom-policy.json"),
        ),
        lambda agent: agent.solve("delegate the work"),
        model_url="http://policy.invalid/v1",
        tools=[Tool(name="message_user", description="Ask the user.", callable=message_user)],
        policy_required=True,
        policy_path=tmp_path / "output.json.atom-policy.json",
    )
    assert episode.stop_reason == "completed", episode.error
    notice = "You do not have the task's tools (`self.task_tools`)"
    bodies = [json.dumps(body) for body, _ in calls]
    assert len(bodies) == 2
    # The root has the tools and no such notice; the worker it delegated to is told.
    assert notice not in bodies[0] and "task_tools" in bodies[0]
    assert notice in bodies[1]


async def test_a_checkpoint_never_touches_the_policy_receipt(tmp_path, wire, monkeypatch):
    """Checkpoints are optional saves in the middle of a run. They must not read, write or judge the
    policy's receipt: a failed save there would otherwise turn a passing rollout into a failed one."""
    import inspect

    from nooa_atom.benchmark_policy import BenchmarkPolicyGuard
    from nooa_bench.gym import run_gym_episode

    monkeypatch.chdir(tmp_path)
    during_checkpoint: list[str] = []
    original = BenchmarkPolicyGuard.write

    def counted(self, *args, **kwargs):
        # The checkpoint is taken by a lambda in `run_gym_episode` that closes over `checkpoint`.
        if any("checkpoint" in frame.frame.f_code.co_freevars for frame in inspect.stack()):
            during_checkpoint.append("write")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(BenchmarkPolicyGuard, "write", counted)
    seen: list[dict] = []

    def checkpoint(episode):
        seen.append(dict(episode.runtime) | {"stop": episode.stop_reason})
        raise OSError("disk full")  # a failed save: logged, and nothing else

    scripts, calls, _ = wire
    scripts.extend(["print('working')", DONE])
    path = tmp_path / "output.json.atom-policy.json"
    episode = await run_gym_episode(
        lambda llm, tools: _atom(
            tools,
            llm,
            workdir=str(tmp_path),
            sessions_dir=str(tmp_path / "sessions"),
            benchmark_policy=POLICY,
            experimental_done_reflection=False,
            benchmark_allow_session_titles=False,
            benchmark_policy_path=str(path),
        ),
        lambda agent: agent.solve("print a line, then finish"),
        model_url="http://policy.invalid/v1",
        policy_required=True,
        policy_path=path,
        checkpoint=checkpoint,
    )
    assert episode.stop_reason == "completed", episode.error
    assert episode.runtime["benchmark_policy_verdict"] == "pass"
    assert len(seen) == len(calls) == 2
    # A checkpoint says a policy applies and carries no verdict of its own.
    assert all(item["stop"] == "checkpoint" for item in seen)
    assert all(item["benchmark_policy_required"] == "true" for item in seen)
    assert all("benchmark_policy_verdict" not in item for item in seen)
    assert during_checkpoint == []


async def test_skill_search_finds_the_tasks_tools_by_name_and_by_description(
    tmp_path, wire, monkeypatch
):
    from nooa_bench.gym import TaskTool as Tool
    from nooa_bench.gym import run_gym_episode

    monkeypatch.chdir(tmp_path)

    async def tool(**arguments):
        return "ok"

    queries = ["tools", "message", "reply", "shell command"]
    scripts, calls, _ = wire
    scripts.extend(
        [f"for q in {queries!r}:\n    print('Q:' + q + '=' + self.skills.search(q) + ':END')", DONE]
    )
    episode = await run_gym_episode(
        lambda llm, tools: _atom(
            tools,
            llm,
            workdir=str(tmp_path),
            sessions_dir=str(tmp_path / "sessions"),
            benchmark_policy=POLICY,
            experimental_done_reflection=False,
            benchmark_allow_session_titles=False,
            benchmark_policy_path=str(tmp_path / "output.json.atom-policy.json"),
            task_tools_presentation="skill",
        ),
        lambda agent: agent.solve("find the tools"),
        model_url="http://policy.invalid/v1",
        tools=[
            Tool(
                name="message_user",
                description="Send a message to the user and return the reply.",
                callable=tool,
            ),
            Tool(name="bash", description="Run a shell command in the workspace.", callable=tool),
        ],
        policy_required=True,
        policy_path=tmp_path / "output.json.atom-policy.json",
    )
    assert episode.stop_reason == "completed", episode.error
    output = json.dumps(calls[1][0]).split("stdout=", 1)[1]
    found = dict(part.split(":END")[0].split("=", 1) for part in output.split("Q:")[1:])
    # The skill's own line names its tools.
    skill_line = (
        "task_tools (code, active): Tools provided for this task, called as "
        "`await self.task_tools.<name>(...)`: message_user, bash."
    )
    assert skill_line in found["tools"]
    # A word of a tool's name finds the tool and how to call it.
    assert "task_tools has message_user (method: self.task_tools.message_user)" in found["message"]
    # A word that is only in a tool's description finds it too, and shows the description.
    assert (
        "task_tools has message_user (method: self.task_tools.message_user): "
        "Send a message to the user and return the reply." in found["reply"]
    )
    by_description = "task_tools has bash (method: self.task_tools.bash): Run a shell command"
    assert by_description in found["shell command"]


async def test_a_harness_whose_turn_never_starts_leaves_no_directory_behind(tmp_path):
    harness = atom_harness(fake_llm(), workdir=str(tmp_path))
    owned = harness._owned_root
    assert owned is not None and owned.exists()
    await harness.close()
    assert not owned.exists()
    await harness.close()  # a second close does nothing
    # A directory the caller supplied is the caller's.
    supplied = tmp_path / "sessions"
    supplied.mkdir()
    await atom_harness(fake_llm(), workdir=str(tmp_path), sessions_dir=str(supplied)).close()
    assert supplied.exists()


async def test_close_keeps_the_directory_of_a_harness_whose_turn_was_started(tmp_path):
    """Once a turn was started, ``solve`` decides whether the records are kept (a failed
    verdict keeps them). ``close`` must not delete what ``solve`` kept."""
    harness = atom_harness(fake_llm(), workdir=str(tmp_path))
    owned = harness._owned_root
    harness._used = True  # what solve() sets before it starts the session
    await harness.close()
    assert owned is not None and owned.exists()
    harness._used = False
    await harness.close()
    assert not owned.exists()


async def test_a_failed_receipt_update_for_task_images_leaves_no_directory_behind(tmp_path):
    from types import SimpleNamespace

    harness = atom_harness(fake_llm(), workdir=str(tmp_path))
    owned = harness._owned_root
    assert owned is not None and owned.exists()

    def failing(**inputs):
        raise OSError("receipt could not be written")

    # Stands in for the policy guard of a guarded run: only its receipt update is reached.
    harness.benchmark_guard = SimpleNamespace(record_inputs=failing)
    with pytest.raises(OSError):
        await harness.solve("describe it", attachments=[object()])
    assert not owned.exists()


def test_an_unknown_presentation_is_refused():

    with pytest.raises(ValueError, match="one of: prefix, index, skill, deferred"):
        atom_harness(fake_llm(), task_tools_presentation="banner")


_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360f8cfc0f01f00050001ff8d4d9d0000000049454e44ae426082"
)


@pytest.mark.parametrize("media_inputs", [("image",), ()], ids=["model-takes-images", "text-only"])
async def test_atom_is_shown_the_tasks_images_with_the_task(
    tmp_path, wire, monkeypatch, media_inputs
):
    from nooa_bench.gym import load_task_media, run_gym_episode

    monkeypatch.chdir(tmp_path)
    picture = tmp_path / "issue.png"
    picture.write_bytes(_PNG)
    images = load_task_media([{"path": str(picture), "media_type": "image/png"}])
    scripts, calls, _ = wire
    scripts.append(DONE)
    episode = await run_gym_episode(
        lambda llm, tools: _atom(
            tools,
            llm,
            workdir=str(tmp_path),
            sessions_dir=str(tmp_path / "sessions"),
            benchmark_policy=POLICY,
            experimental_done_reflection=False,
            benchmark_allow_session_titles=False,
            benchmark_policy_path=str(tmp_path / "output.json.atom-policy.json"),
        ),
        lambda agent: agent.solve("Describe the attached screenshot.", attachments=images),
        model_url="http://policy.invalid/v1",
        media_inputs=media_inputs,
        policy_required=True,
        policy_path=tmp_path / "output.json.atom-policy.json",
    )
    assert episode.stop_reason == "completed", episode.error
    first = calls[0][0]
    text = json.dumps(first["input"])
    parts = [
        part
        for item in first["input"]
        if isinstance(item.get("content"), list)
        for part in item["content"]
        if part.get("type") == "input_image"
    ]
    # The task and its image arrive as one message: the first cell prints the text and shows
    # the image.
    assert "Describe the attached screenshot." in text and "Image(image/png" in text
    if media_inputs:
        assert len(parts) == 1 and parts[0]["image_url"].startswith("data:image/png;base64,")
    else:
        assert parts == []  # a text-only model is told an image was left out, never sent it


@pytest.mark.parametrize("problem", ["empty", "unreadable", "unbound"])
async def test_invalid_task_skill_is_an_actionable_pre_turn_worker_error(
    tmp_path, monkeypatch, wire, problem
):
    root = tmp_path / "skills"
    root.mkdir()
    if problem != "empty":
        folder = root / "guide"
        folder.mkdir()
        (folder / "SKILL.md").write_bytes(
            b"\xff"
            if problem == "unreadable"
            else b"---\nname: example\ndescription: A guide\n---\nInstructions."
        )
    if problem == "unbound":
        from nooa.skill_registry import SkillRegistry

        original = SkillRegistry.register

        def skip_task_skill(registry, name, *args, **kwargs):
            if name != "cmd.example":
                return original(registry, name, *args, **kwargs)

        monkeypatch.setattr(SkillRegistry, "register", skip_task_skill)
    _, inputs, output = payload(tmp_path, task_context={"skills_dir": str(root)})
    await main(inputs, output)
    episode, _ = read(output)
    assert episode.stop_reason == "error" and not wire[1]
    # Staging refuses malformed declarations before construction. A binding
    # failure happens later, after the skills directory reached the harness.
    # The result names the non-empty parts the task brought, once the harness is being built.
    assert episode.runtime.get("task_information") == (
        "skills_dir,task_context" if problem == "unbound" else None
    )
    assert str(root) in episode.error
    if problem != "empty":
        assert "guide" in episode.error


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="needs Linux procfs")
@pytest.mark.parametrize("task_skills", [False, True])
async def test_guarded_turn_shell_service_lifetime(tmp_path, wire, task_skills):
    """A rollout leaves the services its shells started running for the external verifier,
    with or without task skills: the root's shell, a child's and a skill's own."""
    import signal
    from contextlib import suppress

    from test_work_shell import alive

    guide = tmp_path / "skills" / "guide"
    guide.mkdir(parents=True)
    (guide / "SKILL.md").write_text("---\nname: guide\ndescription: A guide\n---\nInstructions.")
    scripts, calls, *_ = wire

    def service(shell, label):
        return f"await {shell}.run('sleep 60 & echo $! > {tmp_path / label}')\n"

    scripts.extend(
        [
            service("Shell()", "root-pid")
            + "await self.jobs.launch(Subagent('worker').run('use guide'), name='worker')\n"
            + DONE,
            service("Shell()", "child-pid")
            + (service("self.guide.shell", "skill-pid") if task_skills else "")
            + DONE,
        ]
    )
    context = {"skills_dir": str(guide.parent)} if task_skills else {}
    _, inputs, output = payload(tmp_path, task_context=context)
    paths = [tmp_path / "root-pid", tmp_path / "child-pid"]
    if task_skills:
        paths.append(tmp_path / "skill-pid")
    try:
        await main(inputs, output)
        episode, receipt = read(output)
        assert episode.stop_reason == "completed", episode.error
        assert receipt["verdict"] == "pass" and len(calls) == 2
        assert all(alive(int(path.read_text())) for path in paths)
    finally:
        for path in paths:
            if path.is_file():
                with suppress(ProcessLookupError):
                    os.kill(int(path.read_text()), signal.SIGTERM)
