# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one Gym episode inside the task sandbox: ``python -m nooa_bench.gym_worker in.json out.json``.

This is the process boundary between Gym and NOOA. Gym writes the payload, starts this
module with the staged NOOA runtime, and reads the result; the worker needs NOOA only.
Gym's model server already holds the authoritative copy of every model call, so the
result file is the episode summary, not the sole evidence.

Payload keys (all but ``task``, ``agent`` and ``model_url`` optional):

* ``agent``: ``module:Class`` of any NOOA agent, constructed with ``llm=`` and ``agent_kwargs``.
  A constructor that names ``run_command`` (a shell into the task workspace), ``workdir`` or
  ``working_dir`` also receives that; nothing else is guessed, so a class that forwards
  ``**kwargs`` to ``Agent`` never sees arguments it did not ask for.
* ``turn_method``: the method awaited with the task text (default ``solve``).
* ``tools`` and ``tool_access``: Gym function-tool schemas and the HTTP grant for them.
  ``tool_binding`` names a ``module:callable(agent, tools)`` that replaces the default
  translation (:func:`nooa_bench.gym.bind_gym_tools`).
* ``mcp_servers``: the MCP servers Gym grants the rollout, ``name -> {url, transport, headers,
  required}``. An agent whose constructor names ``mcp_servers`` receives them and connects them
  its own way (Atom: ``self.<server>``). Any other agent gets each connected server as
  ``agent.<server>`` and, for a tool-calling loop, its tools as ``mcp__<server>__<tool>``.
* ``task_context`` and ``task_metadata``: what the task says about itself. ``task_context`` is
  the object the environment left for the agent (for a Harbor task: ``mcp_servers`` and
  ``skills_dir``); ``task_metadata`` is the task row's own ``metadata``. Both are handed over
  whole and by name, to a constructor that asks for them:

  * ``skills_dir``: the task's folder of skills (``task_context["skills_dir"]``, an absolute
    path in this sandbox). A task that brings one is refused for an agent whose constructor
    does not name ``skills_dir``: without its skills it would be a different task. What the
    folder holds is Agent Skills, one folder per skill with a ``SKILL.md``; those are the
    entries an agent must load. Anything else in it is not part of the contract.
  * ``task_metadata``: the row's metadata, an empty mapping when the task has none.
  * ``task_context``: the whole object, an empty mapping when there is none.

  What the task says is never overridden: ``agent_kwargs`` that name one of the three are
  refused when the task says something under that name, and are left as they are when it
  does not. The result's ``runtime`` names what the agent was given (``task_information``),
  once construction starts, even if it then fails. For Atom and BenchAgent, ``task_skill_bindings``
  is a JSON array (in the string-valued runtime map) of source folders, declared names, and
  actual attribute names. Skills take free declared names first, then ``skill_<name>`` and
  numbered alternatives in source folder order; existing capabilities and grants keep theirs.
  ``task_information`` alone is not proof the skills were bound, and ``payload_version=1``
  does not distinguish older workers. To grade a task requiring structured skills, check
  ``skills_dir`` in ``task_information`` and match ``task_skill_bindings`` against all expected
  declarations, also for timeouts/checkpoints. Missing evidence is not successful delivery.
  Stage physical skill folders and declaration files (no links); the manifest lists regular
  companion files. Declarations and manifests are bounded and fixed for the episode, not the
  contents of companion files. Each staged skill keeps its directory open for its consumers;
  its shell and file edits stay bound to that directory. On systems without a procfs descriptor
  path, use its shell for companion access (``source_dir`` is None). Binding records always
  retain the original folder name. YAML aliases are not supported in task frontmatter.
* The result's ``runtime["setup"]`` is the set-up report of the episode: a JSON list of the
  events that code reported through ``nooa.setup_log.setup_event`` while the agent was built
  and its tools were bound (constructor arguments given, tools and MCP servers bound, skills
  loaded, and every skill that was skipped or replaced, with the reason). A harness reports its
  own set-up decisions the same way. Read it first when a rollout scores lower than expected.
* ``task_media``: the media the task itself carries, ``[{"path": ..., "media_type": ...}]``, as
  files this process can read. They are passed to the turn method as ``attachments`` and shown
  to the model with the task; an agent whose turn method has no such parameter is refused.
* ``artifacts_dir`` with ``atif`` / ``trace_jsonl`` flags: NOOA's own trajectory export and
  OTLP span files are written there for Gym to collect after the episode. ``otlp_endpoint``
  additionally ships the same spans live to a collector (NOOA's native OTLP tracing).
* ``omit_requests``: write the result without each model call's request body. Requests repeat
  the conversation, so a result that keeps them grows with the square of the rollout's length.
* ``payload_version``: the version of this format the caller writes. A payload that names a
  version this worker does not read is refused, so a Gym agent and a NOOA that do not match
  fail at once and say why. A payload without it is read as the current version. The result's
  ``runtime`` names the version the worker wrote.
* ``model_url``, ``model_name``, ``max_policy_calls``, ``headers``, ``cookies``,
  ``context_window``, ``replay_reasoning``, ``media_inputs``, ``sampling``: the model seam.
  ``sampling`` holds the request fields sent on every policy call (``temperature``, ``top_p``,
  ``max_output_tokens``, ``reasoning``).
* ``model_call``: how the worker's own client treats one model request, ``{"read_timeout_seconds":
  ..., "retries": ...}``, both optional. ``read_timeout_seconds`` is the longest the client waits
  for the next bytes of a reply; without it, 600 s. The request is not streamed, so in practice
  this is how long a generation may take, but it is not a limit on the request's whole duration:
  the worker sets none, and the caller's supervisor owns the elapsed time. ``retries`` is how
  often the client sends a request again after a failure that is not a rate limit (a timeout, a
  lost connection, a 5xx); without it NOOA's default applies. A caller whose model server
  already sends requests again sets it to 0, so a request is not repeated on both sides. The
  result's ``runtime`` names the settings the worker applied (``model_call``), so a caller can
  tell a worker that honoured them from an earlier one that ignores the field.

When the sandbox supervisor stops the worker at the agent's time budget it sends
SIGTERM and waits a short grace period before SIGKILL. The worker uses that window
to stop the agent and write the episode it has so far with stop reason
``timeout_exceeded``, so Gym grades the sandbox state instead of failing the rollout.
The checkpoint is written the moment the run is interrupted, before any cleanup, and
only SIGTERM earns it: SIGINT or an internal cancellation leave no ``timeout_exceeded``
result and stay failures. Gym cross-checks the stop reason against the supervisor's receipt.

The worker also writes the episode so far after every model call, without the request
bodies, under the stop reason ``checkpoint``. A worker that is killed without warning
(SIGKILL after the grace period, or the kernel ending it for memory) therefore still leaves
the work so far behind. A ``checkpoint`` result is not a finished episode: Gym reads how
the process ended from its supervisor and decides what the result means. The final write
replaces it, and a worker that ends by its own code without a final result removes it, so
SIGINT, an internal cancellation or a crash still leave no result.

A harness under a benchmark policy (Atom) has no verdict until its turn ends. A result
without a passing verdict is reported as an error, with one exception: the result a stop
at the time budget writes before the turn has wound down. Its receipt is incomplete, because
the policy's final check has not run, but every call up to the stop was checked as it was
made. With no broken rule it stays ``timeout_exceeded`` and records the verdict
``incomplete``, so Gym grades the work so far as it does for a harness without a policy; it
is never read as a pass, and with a broken rule it is an error. A ``checkpoint``
is not a result and carries no verdict, so it stays a ``checkpoint``; Gym grades it as an
unfinished run only when its supervisor stopped the worker at the budget, and its record
shows that a policy applied and that no verdict was written. A checkpoint of a run that
already broke a rule names the rules and is an error. It is saved when the rule is broken,
and the checkpoint before it is removed first, so a worker killed meanwhile leaves no
result that reads as a clean run.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import shlex
import signal
import socket
import sys
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from nooa.setup_log import collect_setup, setup_event
from nooa.unifiedllm import HttpConfig, RetryConfig
from nooa_bench.gym import (
    GymEpisode,
    accepts_attachments,
    bind_gym_tools,
    bind_mcp_servers,
    connect_mcp_servers,
    explicit_keywords,
    is_stdio_mcp_grant,
    load_task_media,
    resource_tools,
    run_gym_episode,
)
from nooa_bench.harness import TaskSetup, check_harness, is_harness, unused_task_parts


def _kill_process_group(process: asyncio.subprocess.Process) -> None:
    """SIGKILL the command's whole process group: the shell and everything it started."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(process.pid, signal.SIGKILL)  # its own session: pgid == pid
        elif process.returncode is None:  # pragma: no cover - the sandbox worker runs on POSIX
            process.kill()
    except ProcessLookupError:
        pass  # already gone (the group too)


async def _uncancellable(future: asyncio.Future[Any]) -> Any:
    """Await ``future`` to its end even if this task is cancelled meanwhile; return its result."""
    while True:
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            if future.done():
                raise  # the future itself was cancelled (or raised CancelledError)


async def _stop(process: asyncio.subprocess.Process, output: asyncio.ReadTransport) -> None:
    """Kill the command's process group, drop its output and reap the shell, even while cancelled.

    Closing the read end of the output pipe first means nothing waits on that pipe:
    neither on unread output (the reader pauses once its buffer is full, so the pipe
    would never reach end-of-file) nor on a process outside the group that still holds
    the write end. The shell's own exit is all that is awaited.
    """
    _kill_process_group(process)
    output.close()
    waiting = asyncio.ensure_future(process.wait())
    try:
        await asyncio.shield(waiting)
    except asyncio.CancelledError:
        # Cancelled again while reaping: finish the wait, then keep cancelling.
        await _uncancellable(waiting)
        raise


async def _start(
    command: str, *, cwd: str, stdout: int, output: asyncio.ReadTransport
) -> asyncio.subprocess.Process:
    """Start the command in its own session; a cancellation while starting still stops it.

    ``create_subprocess_shell`` forks before it returns (it then connects the pipes);
    cancelled in between it would kill only the shell, not what the shell started.
    So the start finishes under a shield and the whole group is stopped before the
    cancellation goes on.
    """
    starting = asyncio.ensure_future(
        asyncio.create_subprocess_shell(
            command,
            cwd=cwd,
            stdout=stdout,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
    )
    try:
        return await asyncio.shield(starting)
    except asyncio.CancelledError:
        if starting.done():
            raise
        try:
            process = await _uncancellable(starting)
        except Exception:
            raise asyncio.CancelledError from None  # it never started: nothing to stop
        await _stop(process, output)
        raise


async def _read_all(reader: asyncio.StreamReader, process: asyncio.subprocess.Process) -> bytes:
    data = await reader.read()
    await process.wait()
    return data


async def _local_shell(command: str, *, cwd: str, timeout: float) -> str:
    """The sandbox is the local machine here: run the command where the task lives.

    The command runs in its own session (process group). When it times out or the
    call is cancelled (the worker's deadline), the whole group is killed and reaped,
    so nothing it started keeps changing the sandbox after the call returns.

    Its output goes to a pipe this function owns rather than an asyncio subprocess
    pipe, so reaping the shell never waits for that pipe to drain or to close.
    """
    loop = asyncio.get_running_loop()
    read_fd, write_fd = os.pipe()
    reader = asyncio.StreamReader()
    try:
        output, _ = await loop.connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(read_fd, "rb", buffering=0)
        )
    except BaseException:
        os.close(read_fd)
        os.close(write_fd)
        raise
    try:
        try:
            process = await _start(command, cwd=cwd, stdout=write_fd, output=output)
        finally:
            os.close(write_fd)  # the command holds its own copy
        try:
            stdout = await asyncio.wait_for(_read_all(reader, process), timeout)
        except TimeoutError:
            await _stop(process, output)
            raise RuntimeError(
                f"command timed out after {timeout:g}s: {shlex.quote(command)}"
            ) from None
        except BaseException:
            await _stop(process, output)
            raise
    finally:
        output.close()
    text = stdout.decode(errors="replace").rstrip()
    if process.returncode != 0:
        raise RuntimeError(f"{text}\n[exit {process.returncode}]")
    return f"{text}\n[exit 0]"


def _import(reference: str) -> Any:
    module_name, _, attribute = reference.partition(":")
    if not module_name or not attribute:
        raise ValueError(f"expected 'module:attribute', got {reference!r}")
    return getattr(importlib.import_module(module_name), attribute)


def _constructor_kwargs(
    agent_cls: type, run_command: Callable[[str], Any], workdir: str, agent_kwargs: dict[str, Any]
) -> dict[str, Any]:
    """``agent_kwargs`` verbatim, plus the worker-supplied values the constructor names explicitly."""
    params = explicit_keywords(agent_cls)
    supplied = {"run_command": run_command, "workdir": workdir, "working_dir": workdir}
    given = {k: v for k, v in supplied.items() if k in params}
    for name in given:
        setup_event("constructor", name, "given", detail="supplied by the worker")
    for name in agent_kwargs:
        setup_event("constructor", name, "given", detail="from agent_kwargs")
    return {**given, **agent_kwargs}


# What a task says about itself, by the constructor argument that receives it.
_TASK_ARGUMENTS = ("skills_dir", "task_metadata", "task_context")


def _task_information(
    payload: dict[str, Any], agent_cls: type, agent_kwargs: dict[str, Any]
) -> dict[str, Any]:
    """The task's own information, for the constructor arguments ``agent_cls`` names.

    ``skills_dir`` is handed over only when the task brings one, and a task that brings one
    needs an agent that takes it. ``task_metadata`` and ``task_context`` are handed over
    whenever the constructor names them, empty when the task has none.
    """
    given_objects: dict[str, dict[str, Any]] = {}
    for name in ("task_context", "task_metadata"):
        # Only an absent key or null stands for "none": an empty list, 0 or "" is a malformed
        # payload and is refused like any other value that is not an object.
        value = payload.get(name)
        if value is None:
            value = {}
        if not isinstance(value, dict):
            raise ValueError(f"{name} must be an object, got {type(value).__name__}")
        given_objects[name] = value
    context, metadata = given_objects["task_context"], given_objects["task_metadata"]
    params = explicit_keywords(agent_cls)
    given: dict[str, Any] = {}
    skills_dir = context.get("skills_dir")
    # What the task says is never overridden by the run's settings. A run that used one of these
    # names for a setting of its own keeps it as long as the task says nothing under that name.
    from_task = {
        "skills_dir": skills_dir is not None,
        "task_metadata": bool(metadata),
        "task_context": bool(context),
    }
    for name in _TASK_ARGUMENTS:
        if name in agent_kwargs and from_task[name]:
            raise ValueError(f"{name} is given by the task, not by agent_kwargs")
    if skills_dir is not None:
        if not isinstance(skills_dir, str) or not skills_dir.startswith("/"):
            raise ValueError("the task's skills_dir must be an absolute path")
        if "skills_dir" not in params:
            raise ValueError(
                f"the task brings skills ({skills_dir}), but {agent_cls.__name__} takes no "
                "`skills_dir`; running it without them would be a different task"
            )
        given["skills_dir"] = skills_dir
    if "task_metadata" in params and "task_metadata" not in agent_kwargs:
        given["task_metadata"] = dict(metadata)
    if "task_context" in params and "task_context" not in agent_kwargs:
        given["task_context"] = dict(context)
    return given


def _task_objects(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The payload's ``task_context`` and ``task_metadata``, each an object (empty when absent)."""
    given: list[dict[str, Any]] = []
    for name in ("task_context", "task_metadata"):
        # Only an absent key or null stands for "none": an empty list, 0 or "" is a malformed
        # payload and is refused like any other value that is not an object.
        value = payload.get(name)
        if value is None:
            value = {}
        if not isinstance(value, dict):
            raise ValueError(f"{name} must be an object, got {type(value).__name__}")
        given.append(value)
    return given[0], given[1]


# Names a run's ``agent_kwargs`` may never use: the worker gives these itself.
_WORKER_ARGUMENTS = ("llm", "setup")


def _harness_settings(
    payload: dict[str, Any], context: dict[str, Any], metadata: dict[str, Any]
) -> tuple[dict[str, Any], str | None, str | None]:
    """The run's own settings for a harness, the task's skills folder and the session folder.

    What the task says is never overridden by the run's settings: ``agent_kwargs`` that name
    ``skills_dir``, ``task_metadata``, ``task_context`` or ``mcp_servers`` are refused when
    the task says something under that name. ``sessions_dir`` is a run setting that belongs
    to the set-up, so it is taken out of the settings and returned.
    """
    settings = dict(payload.get("agent_kwargs") or {})
    skills_dir = context.get("skills_dir")
    from_task = {
        "skills_dir": skills_dir is not None,
        "task_metadata": bool(metadata),
        "task_context": bool(context),
    }
    for name, said in from_task.items():
        if name in settings and said:
            raise ValueError(f"{name} is given by the task, not by agent_kwargs")
    if "mcp_servers" in settings and payload.get("mcp_servers"):
        raise ValueError("mcp_servers is given by Gym's grants, not by agent_kwargs")
    for name in _WORKER_ARGUMENTS:
        if name in settings:
            raise ValueError(f"{name} is given by the worker, not by agent_kwargs")
    if "benchmark_policy_path" in settings:
        raise ValueError("benchmark_policy_path is worker-owned, not an agent_kwargs override")
    if skills_dir is not None and (
        not isinstance(skills_dir, str) or not skills_dir.startswith("/")
    ):
        raise ValueError("the task's skills_dir must be an absolute path")
    sessions_dir = settings.pop("sessions_dir", None)
    return settings, skills_dir, None if sessions_dir is None else str(sessions_dir)


def _checkpoint_then_cancel(checkpoint: Callable[[], None], cancel: Callable[[], object]) -> None:
    """Write the deadline checkpoint, then cancel the run; the cancel happens even if the write fails.

    The checkpoint comes first because the supervisor's TERM grace is short and the cancelled
    agent's own cleanup may take longer than that; the final write refreshes it when the run
    winds down in time.
    """
    try:
        checkpoint()
    except Exception as error:  # a failed checkpoint must not keep the worker running past the stop
        print(
            f"nooa_bench.gym_worker: checkpoint failed: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
    finally:
        cancel()


def _trace_exporters(
    payload: dict[str, Any], root: Path | None
) -> tuple[list[Any], dict[str, str]]:
    """NOOA's native OTLP span exporters for this episode: a live collector, a JSONL spool, or both.

    ``otlp_endpoint`` ships spans as they happen to the job's collector (Gym runs one beside
    each job and the trace viewer reads it). ``trace_jsonl`` keeps the same spans as OTLP JSONL
    files under the artifacts directory, for collection after the episode when the pod cannot
    reach a collector or when the run must keep its own copy.
    """
    from nooa.tracing import exporters

    selected: list[Any] = []
    enabled: dict[str, str] = {}
    if payload.get("otlp_endpoint"):
        selected.append(exporters.otlp(payload["otlp_endpoint"]))
        enabled["otlp_endpoint"] = str(payload["otlp_endpoint"])
    if payload.get("trace_jsonl") and root is not None:
        selected.append(exporters.jsonl(root / "traces"))
        enabled["trace_jsonl"] = str(root / "traces")
    return selected, enabled


def _enable_artifacts(payload: dict[str, Any]) -> dict[str, str]:
    """Turn on NOOA's own exports (ATIF, OTLP tracing); return what was enabled and where."""
    directory = payload.get("artifacts_dir")
    root = Path(directory) if directory else None
    enabled: dict[str, str] = {}
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)
        enabled["artifacts_dir"] = str(root)
        if payload.get("atif"):
            from nooa.atif import enable_atif

            enable_atif(output_dir=root / "atif")
            enabled["atif"] = str(root / "atif")
    selected, tracing = _trace_exporters(payload, root)
    if selected:
        from nooa.tracing import enable_tracing

        enable_tracing(exporters=selected)
        enabled.update(tracing)
    return enabled


# The version of the payload and of the result this worker reads and writes. It goes up when a
# key changes its meaning or a required key is added, never for a new optional key.
PAYLOAD_VERSION = 1


def _model_call_settings(payload: dict[str, Any]) -> tuple[HttpConfig | None, RetryConfig | None]:
    """The client settings the payload's ``model_call`` asks for; ``None`` leaves the default."""
    settings = payload.get("model_call")
    if settings is None:
        return None, None
    if not isinstance(settings, dict) or set(settings) - {"read_timeout_seconds", "retries"}:
        raise ValueError("model_call takes 'read_timeout_seconds' and 'retries' only")
    http_config = retry_config = None
    timeout = settings.get("read_timeout_seconds")
    if timeout is not None:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not timeout > 0:
            raise ValueError("model_call.read_timeout_seconds must be a positive number")
        http_config = HttpConfig(read_timeout=float(timeout), request_timeout=None)
    retries = settings.get("retries")
    if retries is not None:
        if type(retries) is not int or retries < 0:
            raise ValueError("model_call.retries must be a whole number, 0 or more")
        retry_config = RetryConfig(max_retries=retries)
    return http_config, retry_config


async def run_payload(
    payload: dict[str, Any],
    output_path: Path,
    *,
    run_command: Callable[[str], Awaitable[str]] | None = None,
    handle_sigterm: bool = True,
    exports: bool = False,
    allow_local_shell: bool = False,
) -> GymEpisode:
    """Run one episode from a payload, write the result to ``output_path``, and return it.

    ``output_path`` and, for a harness under a benchmark policy, ``output_path`` with
    ``.atom-policy.json`` appended belong to this episode. A caller that runs several episodes
    gives each a directory of its own, so no episode's file can take another's name.

    ``main`` calls this inside the task sandbox. A Gym agent server that runs NOOA in its own
    process calls it too, with ``run_command`` set to its shell into the task sandbox and
    ``handle_sigterm=False`` (the server's own signal handling stays in place). Both paths
    therefore construct the agent, bind tools and enforce the benchmark policy the same way.
    NOOA's own exports (``artifacts_dir``, ``otlp_endpoint``) are process-wide settings, so
    they are turned on only with ``exports=True``, which says that this process runs this one
    episode and nothing else. ``main`` passes it. Any other caller's episode skips them and
    says so in the episode's ``runtime``.

    ``run_command`` reaches only an agent whose constructor names it (``ShellAgent``). An agent
    with a shell of its own (Atom, ``BenchAgentHarness``) would run commands in this process,
    with this process's files and environment, and never use the caller's shell. A caller that
    supplies ``run_command`` for such an agent is therefore refused, unless it passes
    ``allow_local_shell=True`` to say that this process is itself the place the task may act
    in (for example a server that runs inside the task sandbox, or a test).
    """
    # What set-up decided (a skill that was skipped, the tools that were bound) is collected for
    # this episode and written into its result as ``runtime["setup"]``.
    with collect_setup() as setup_events:
        return await _run_payload(
            payload,
            output_path,
            setup_events,
            run_command=run_command,
            handle_sigterm=handle_sigterm,
            exports=exports,
            allow_local_shell=allow_local_shell,
        )


async def _run_payload(
    payload: dict[str, Any],
    output_path: Path,
    setup_events: list[dict[str, str]],
    *,
    run_command: Callable[[str], Awaitable[str]] | None,
    handle_sigterm: bool,
    exports: bool,
    allow_local_shell: bool,
) -> GymEpisode:
    version = payload.get("payload_version")
    # A strict check: `True == 1` and `1.0 == 1` in Python, and neither names version 1. A payload
    # may leave the version out; one that states it, even as null, must state this version.
    if "payload_version" in payload and (type(version) is not int or version != PAYLOAD_VERSION):
        raise ValueError(
            f"this worker reads payload version {PAYLOAD_VERSION}, but the payload says {version!r}: "
            "the NOOA in the sandbox and the Gym agent that wrote the payload do not match"
        )
    trace_env = ",".join(sorted(name for name in os.environ if name.startswith(("OTLP_", "OTEL_"))))
    agent_cls = _import(payload["agent"])
    # A class on the harness protocol (nooa_bench.harness) takes a TaskSetup; any other class
    # is still constructed the earlier way, from its constructor's argument names.
    protocol = is_harness(agent_cls)
    turn_method = payload.get("turn_method") or "solve"
    workdir = payload.get("workdir") or str(Path.cwd())
    shell_timeout = float(payload.get("shell_timeout_seconds") or 180)
    # NOOA's exports (ATIF, tracing) are set for the whole process. They are turned on only when
    # the caller says this process is the episode (``main``). A process that runs several
    # episodes would otherwise have one episode write under another's directory.
    if exports:
        artifacts = _enable_artifacts(payload)
    elif payload.get("artifacts_dir") or payload.get("otlp_endpoint"):
        artifacts = {"artifacts_skipped": "in-process episode: NOOA's exports are process-wide"}
    else:
        artifacts = {}

    if (
        run_command is not None
        and not allow_local_shell
        and "run_command" not in explicit_keywords(agent_cls)
    ):
        raise ValueError(
            f"{payload['agent']} does not take run_command: it runs shell commands with a shell "
            "of its own, in this process, not through the caller's shell into the task sandbox. "
            "Run it with the worker inside the sandbox, or pass allow_local_shell=True if this "
            "process is where the task may act"
        )
    started_here = sorted(
        name
        for name, grant in (payload.get("mcp_servers") or {}).items()
        if is_stdio_mcp_grant(grant)
    )
    if started_here and run_command is not None and not allow_local_shell:
        # The same hazard as a shell of the agent's own: the server would run in this process's
        # environment, not in the task sandbox the caller's shell reaches.
        raise ValueError(
            f"MCP servers {started_here} are started as local commands, in this process, not in "
            "the task sandbox. Run the worker inside the sandbox, or pass allow_local_shell=True "
            "if this process is where the task may act"
        )
    if run_command is None:

        async def run_command(command: str) -> str:
            return await _local_shell(command, cwd=workdir, timeout=shell_timeout)

    # Gym Resources tools, granted over direct HTTP for this episode only.
    resource_cookies: dict[str, str] = dict((payload.get("tool_access") or {}).get("cookies") or {})
    # Calls to them that failed on the Resources server's side or never reached it.
    tool_failures: list[str] = []
    tools = []
    if payload.get("tools") and payload.get("tool_access"):
        access = payload["tool_access"]
        tools = resource_tools(
            payload["tools"],
            base_url=access["base_url"],
            headers=access.get("headers") or {},
            cookies=resource_cookies,
            failures=tool_failures,
        )
    supplied = payload.get("agent_kwargs") or {}
    # MCP servers granted to the rollout, known to the agent by the server's own name.
    mcp_grants = payload.get("mcp_servers") or {}
    policy_required = (
        getattr(agent_cls, "benchmark_policy_required", False) is True
        or "benchmark_policy" in supplied
    )
    task_context, task_metadata = _task_objects(payload)
    settings: dict[str, Any] = {}
    skills_dir: str | None = None
    sessions_dir: str | None = None
    # The harness's set-up, once it is built, and the skill bindings the harness reports into
    # it. The list is this worker's: it is read whenever the episode is rendered.
    setup: TaskSetup | None = None
    skill_bindings: list[dict[str, str]] = []
    if protocol:
        if policy_required and payload.get("tool_binding") is not None:
            raise ValueError("a benchmark-policy harness requires tool_binding=null")
        if turn_method != "solve":
            raise ValueError(
                f"{payload['agent']} is a harness and its turn is `solve`: turn_method must be "
                f"absent or 'solve', got {turn_method!r}"
            )
        if payload.get("tool_binding") is not None:
            raise ValueError(
                f"{payload['agent']} is a harness and binds the task's tools itself: "
                "tool_binding must be null"
            )
        problems = check_harness(agent_cls)
        if problems:
            raise ValueError("; ".join(problems))
        settings, skills_dir, sessions_dir = _harness_settings(payload, task_context, task_metadata)
    # The grants this worker connects itself. Nothing is connected here: a grant's headers
    # are sent only once every refusal below has had its say, and inside the running episode.
    worker_grants: dict[str, Any] = {}
    connected: dict[str, Any] = {}  # the MCP tools this worker connected, closed when it ends
    if mcp_grants:
        if "mcp_servers" in supplied:
            raise ValueError("mcp_servers is given by Gym's grants, not by agent_kwargs")
        if "mcp_servers" in explicit_keywords(agent_cls):
            supplied = {**supplied, "mcp_servers": mcp_grants}  # the agent's own way
        else:
            worker_grants = dict(mcp_grants)
    if protocol:
        # The task's own information the set-up hands over, by name, for the result.
        task_information: dict[str, Any] = {
            name: True
            for name, said in (
                ("skills_dir", skills_dir is not None),
                ("task_metadata", bool(task_metadata)),
                ("task_context", bool(task_context)),
            )
            if said
        }
        worker_grants = {}
    else:
        task_information = _task_information(payload, agent_cls, supplied)
        supplied = {**supplied, **task_information}
    handed_off = ""
    if policy_required and worker_grants:
        raise ValueError("this benchmark-policy harness does not take MCP servers")
    if policy_required and payload.get("tool_binding") is not None:
        raise ValueError("a benchmark-policy harness requires tool_binding=null")
    if policy_required and payload.get("tools"):
        # Under a policy no offered tool may be dropped silently: bind them all or refuse.
        if not protocol and getattr(agent_cls, "benchmark_policy_gym_tools", False) is not True:
            raise ValueError("this benchmark-policy harness does not take Gym tools")
        if not payload.get("tool_access"):
            raise ValueError("Gym tools were offered without tool_access, so they cannot be bound")
    if "benchmark_policy_path" in supplied:
        raise ValueError("benchmark_policy_path is worker-owned, not an agent_kwargs override")
    policy_path = (
        output_path.with_name(output_path.name + ".atom-policy.json") if policy_required else None
    )
    bind_tools = _import(payload["tool_binding"]) if payload.get("tool_binding") else bind_gym_tools
    kwargs = (
        {}
        if protocol
        else _constructor_kwargs(
            agent_cls,
            run_command,
            workdir,
            {
                **supplied,
                **({"benchmark_policy_path": str(policy_path)} if policy_required else {}),
            },
        )
    )

    # Only the supervisor's SIGTERM (sent at the agent's time budget) makes a cancelled run a
    # `timeout_exceeded` episode. Any other cancellation, and SIGINT, propagate and leave no result,
    # so they stay failures on the Gym side instead of becoming a gradable timeout.
    http_config, retry_config = _model_call_settings(payload)
    model_call_applied = ",".join(
        f"{key}={value}" for key, value in sorted((payload.get("model_call") or {}).items())
    )
    stop: dict[str, str | None] = {"signal": None}
    render: list = []  # filled by run_gym_episode once the run starts
    run = asyncio.current_task()
    assert run is not None

    def write(episode, *, lean: bool = False) -> None:
        # A checkpoint is the work so far, not a result: it has no verdict yet, and Gym recognises
        # it by its stop reason when the worker was killed (at its time budget that is a gradable
        # stop). So it stays a checkpoint, unless a rule was already broken. Every other save is
        # a result and needs the verdict, except the stop at the time budget (below).
        if episode.stop_reason == "checkpoint":
            policy_failed = policy_required and bool(
                episode.runtime.get("benchmark_policy_violations")
            )
        elif episode.stop_reason == "timeout_exceeded" and stop["signal"]:
            # The supervisor's stop at the time budget cut the turn before the policy's final
            # check. The episode keeps the stop only when no rule was broken up to it; this
            # repeats that test, so a result that names a broken rule is never graded.
            policy_failed = policy_required and (
                episode.runtime.get("benchmark_policy_verdict") not in ("pass", "incomplete")
                or bool(episode.runtime.get("benchmark_policy_violations"))
            )
        else:
            policy_failed = (
                policy_required and episode.runtime.get("benchmark_policy_verdict") != "pass"
            )
        if policy_failed:
            episode.stop_reason, episode.return_value = "error", None
            codes = episode.runtime.get("benchmark_policy_violations") or "none recorded"
            # A refused task skill is a pre-turn input error, not just a missing
            # verdict. Preserve its actionable diagnostic alongside the policy failure.
            episode.error = f"benchmark policy verdict missing, failed, or incomplete ({codes})"
            if task_error := episode.runtime.get("task_skill_error"):
                episode.error += f": {task_error}"
        # A Gym tool that failed on the server's side: the task's state is not what the agent's
        # calls should have made it, so the run is not one to grade, however it went on. An agent
        # that calls the tool from its own code can catch the failure and finish.
        tool_failed = bool(tool_failures)
        if tool_failed:
            # Each distinct failure once, with how often it happened: nothing is left out.
            episode.runtime["tool_failures"] = "; ".join(
                f"{failure} (x{count})" if count > 1 else failure
                for failure, count in Counter(tool_failures).items()
            )
            if not policy_failed:
                episode.stop_reason, episode.return_value = "error", None
                episode.error = (
                    f"{len(tool_failures)} call(s) to the task's tools failed on the server's "
                    f"side: {episode.runtime['tool_failures']}"
                )
        # What the task brought and the harness did not use: its tools, a required MCP server,
        # its skills. Without them the run was a different task, so it is not one to grade.
        # The set-up is over once the turn ended by itself or a model call was made; a stop
        # that cut the set-up short stays a stop.
        unused = (
            unused_task_parts(setup, setup_events)
            if setup is not None
            and episode.stop_reason != "error"
            and (episode.model_calls or not stop["signal"])
            else []
        )
        if unused:
            episode.stop_reason, episode.return_value = "error", None
            episode.error = (
                "the harness did not use what the task brought: "
                + "; ".join(unused)
                + ". Running without it would be a different task"
            )
        if (
            stop["signal"]
            and episode.stop_reason != "timeout_exceeded"
            and not policy_failed
            and not tool_failed
            and not unused
            and not episode.runtime.get("task_skill_error")
        ):
            # The run wound down after the stop as something else (the agent swallowed the
            # cancellation, or its teardown raised). The stop still classifies the episode; what
            # the teardown reported is kept as a diagnostic.
            episode.runtime["teardown"] = f"{episode.stop_reason}: {episode.error}"
            episode.stop_reason, episode.error = (
                "timeout_exceeded",
                "the agent was stopped before it finished",
            )
        episode.runtime.update(
            python=sys.executable,
            version=sys.version.split()[0],
            hostname=socket.gethostname(),
            trace_env=trace_env,
            payload_version=str(PAYLOAD_VERSION),
            **({"model_call": model_call_applied} if model_call_applied else {}),
            **({"task_information": handed_off} if handed_off else {}),
            # What set-up decided, in order: one JSON list of events (see nooa.setup_log).
            **({"setup": json.dumps(setup_events)} if setup_events else {}),
            **artifacts,
            **({"stop_signal": stop["signal"]} if stop["signal"] else {}),
        )
        # A name of its own in the same directory, so the rename is atomic and no other
        # episode's file can be the staging file of this one.
        tmp = output_path.with_name(f".{output_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        keep_requests = not lean and not payload.get("omit_requests", False)
        try:
            tmp.write_text(episode.to_json(requests=keep_requests), encoding="utf-8")
            tmp.replace(output_path)
        finally:
            tmp.unlink(missing_ok=True)

    def on_sigterm() -> None:
        stop["signal"] = "SIGTERM"

        # The checkpoint is written inside the supervisor's short grace period, so it leaves
        # out the request bodies, which repeat the conversation and any images in it. The final
        # write refreshes it in full when the run winds down in time.
        def deadline_save() -> None:
            nonlocal deadline_saved
            if render:
                write(render[0]("timeout_exceeded"), lean=True)
                deadline_saved = True

        _checkpoint_then_cancel(deadline_save, run.cancel)

    # The task's own media (images), placed by Gym where this process can read them. A run that
    # declares a model without image input would get a note in place of each image, which is a
    # different task: it is refused here, before anything runs.
    task_media = list(payload.get("task_media") or ())
    if task_media and "image" not in (payload.get("media_inputs") or ()):
        raise ValueError(
            f"the task carries {len(task_media)} image(s), but the run's media_inputs does not "
            "list 'image'; running it without them would be a different task"
        )

    async def solve(harness: Any) -> Any:
        # Read here, inside the running episode and off the event loop: the stop handler is
        # installed and can run during the read, so a stop that lands while a large image
        # is read still leaves a `timeout_exceeded` result.
        attachments = await asyncio.to_thread(load_task_media, task_media)
        if not attachments:
            return await harness.solve(payload["task"])
        return await harness.solve(payload["task"], attachments=attachments)

    async def build_harness(llm: Any, wrapped_tools: list[Any]) -> Any:
        nonlocal handed_off, setup
        from nooa.task_skills import stage_task_skills, use_staged_task_skills

        # The skills folder is read off the event loop, so a stop during a slow read still
        # leaves a result; the harness's constructor then finds the declarations staged.
        staged = (
            await asyncio.to_thread(stage_task_skills, Path(skills_dir))
            if skills_dir is not None
            else None
        )
        timeout = payload.get("shell_timeout_seconds")
        setup = TaskSetup(
            workdir=workdir,
            tools=tuple(wrapped_tools),
            mcp_servers=mcp_grants,
            skills_dir=skills_dir,
            metadata=task_metadata,
            context=task_context,
            sessions_dir=sessions_dir,
            policy_receipt_path=str(policy_path) if policy_path is not None else None,
            command_timeout_seconds=float(timeout) if timeout else None,
            _connect=connect_mcp_servers,
            _skill_bindings=skill_bindings,
        )
        handed_off = ",".join(sorted(task_information))
        if staged is None:
            return agent_cls(llm, setup, **settings)
        with use_staged_task_skills(Path(skills_dir), staged):
            return agent_cls(llm, setup, **settings)

    async def invoke(agent: Any) -> Any:
        method = getattr(agent, turn_method)
        try:
            if task_media and not accepts_attachments(method):
                raise ValueError(
                    f"the task carries {len(task_media)} image(s), but "
                    f"{payload['agent']}.{turn_method} takes no `attachments`; running it without "
                    "them would be a different task"
                )
            # Read here, inside the running episode and off the event loop: the stop handler is
            # installed and can run during the read, so a stop that lands while a large image
            # is read still leaves a `timeout_exceeded` result.
            attachments = await asyncio.to_thread(load_task_media, task_media)
            if worker_grants:
                # Connected here, inside the running episode: the stop handler is installed and
                # the episode can be rendered, so a stop that lands during a slow discovery
                # still leaves a `timeout_exceeded` result. The task's own tools are bound by
                # now, so a name shared between the two grants is refused.
                connected.update(await connect_mcp_servers(worker_grants))
                bind_mcp_servers(agent, connected)
                for server in connected:
                    setup_event("mcp_server", server, "connected", detail="by the worker")
        except BaseException:
            # The turn never starts, so the agent's own end-of-turn cleanup never runs. The
            # episode closes the harness, which takes down what it set up at construction.
            raise
        if not attachments:
            return await method(payload["task"])
        return await method(payload["task"], attachments=attachments)

    def construct(**constructor_kwargs: Any) -> Any:
        nonlocal handed_off
        handed_off = ",".join(sorted(task_information))
        return agent_cls(**constructor_kwargs)

    async def construct_staged(llm: Any) -> Any:
        if (
            kwargs.get("skills_dir") is not None
            and getattr(agent_cls, "_gym_stage_task_skills", False) is True
        ):
            from nooa.task_skills import stage_task_skills, use_staged_task_skills

            path = Path(kwargs["skills_dir"])
            staged = await asyncio.to_thread(stage_task_skills, path)
            with use_staged_task_skills(path, staged):
                return construct(llm=llm, **kwargs)
        return construct(llm=llm, **kwargs)

    async def build(llm: Any, wrapped_tools: list[Any]) -> Any:
        agent = await construct_staged(llm)
        if wrapped_tools:
            try:
                bind_tools(agent, list(wrapped_tools))
            except BaseException:
                # The agent is built but the episode never receives it: take down here what
                # it set up at construction.
                discard = getattr(agent, "discard", None)
                if callable(discard):
                    discard()
                raise
            setup_event(
                "tool",
                "task_tools",
                "bound",
                detail=f"{len(wrapped_tools)} tool(s): "
                + ", ".join(tool.name for tool in wrapped_tools),
            )
        return agent

    checkpointed = False
    deadline_saved = False  # the stop's own result reached the file

    def checkpoint(episode) -> None:
        nonlocal checkpointed
        if stop["signal"]:
            # The stop already wrote the deadline result, with the policy's verdict. A call that
            # ends while the run winds down must not replace it with a save that carries none.
            return
        if policy_required and episode.runtime.get("benchmark_policy_violations"):
            # An earlier checkpoint knows nothing of the broken rule. It is removed before the
            # new one is written, so a save that fails, or a kill before it lands, leaves no
            # result at all and never one that reads as a run that only ran out of time.
            output_path.unlink(missing_ok=True)
        write(episode, lean=True)
        checkpointed = True

    loop = asyncio.get_running_loop()
    if handle_sigterm:
        loop.add_signal_handler(signal.SIGTERM, on_sigterm)
    try:
        episode = await run_gym_episode(
            build_harness if protocol else build,
            solve if protocol else invoke,
            model_url=payload["model_url"],
            model_name=payload.get("model_name", "gym-policy"),
            max_policy_calls=payload.get("max_policy_calls"),
            http_config=http_config,
            retry_config=retry_config,
            extra_headers=payload.get("headers") or {},
            # A copy: the episode writes the model server's cookies back into its mapping, and
            # a caller that reuses one payload for several episodes must not carry them over.
            cookies=dict(payload.get("cookies") or {}),
            resource_cookies=resource_cookies,
            context_window=payload.get("context_window"),
            replay_reasoning=bool(payload.get("replay_reasoning", False)),
            media_inputs=tuple(payload.get("media_inputs") or ()),
            sampling=payload.get("sampling"),
            tools=tools,
            interrupt=lambda: "timeout_exceeded" if stop["signal"] else None,
            snapshot=render.append,
            # After every model call, without the request bodies: a worker that is killed
            # without warning still leaves the work so far in the result file.
            checkpoint=checkpoint,
            policy_required=policy_required,
            policy_path=policy_path,
            skill_bindings=skill_bindings,
        )
    except BaseException:
        # The run ends here without a final result (SIGINT, an internal cancellation, a failure
        # of this function). That stays "no result", as before there were checkpoints: only a
        # process that could not run this code leaves one behind. A stop by SIGTERM keeps its
        # `timeout_exceeded` result, when that one was written; an older checkpoint is not it.
        if checkpointed and not deadline_saved:
            output_path.unlink(missing_ok=True)
        raise
    finally:
        if handle_sigterm:
            loop.remove_signal_handler(signal.SIGTERM)
        # A granted MCP tool keeps a session open. Close them without waiting: the result is
        # still to be written, perhaps inside a stop's short grace period, and a caller that
        # runs several episodes in one process must not collect their sessions.
        if setup is not None:
            connected.update(setup.connected_mcp_servers)
        if connected:
            from nooa.mcp import release_tool  # the optional MCP extra, present once one connected

            for server in connected.values():
                release_tool(server)
    try:
        write(episode)
    except BaseException:
        if checkpointed and not deadline_saved:
            output_path.unlink(missing_ok=True)
        raise
    return episode


async def main(input_path: Path, output_path: Path) -> None:
    # This process is one episode: its exports cannot reach another's.
    await run_payload(json.loads(input_path.read_text(encoding="utf-8")), output_path, exports=True)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), Path(sys.argv[2])))
