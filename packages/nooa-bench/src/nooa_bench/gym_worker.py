# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one Gym episode inside the task sandbox: ``python -m nooa_bench.gym_worker in.json out.json``.

This is the process boundary between Gym and NOOA. Gym writes the payload, starts this
module with the staged NOOA runtime, and reads the result; the worker needs NOOA only.
It always runs inside the task sandbox: the task's workspace is a local directory.
Gym's model server already holds the authoritative copy of every model call, so the
result file is the episode summary, not the sole evidence.

Payload keys (all but ``task``, ``agent`` and ``model_url`` optional):

* ``agent``: ``module:Class``. The class is a *harness* or a plain agent class. A harness
  stands between this worker and one family of agents; the contract it fulfils is written
  down in :mod:`nooa_bench.harness` and is all a harness author needs: the worker builds it as
  ``Harness(llm, setup, **agent_kwargs)``, awaits ``solve(task, attachments)`` and then
  ``close()``. ``setup`` is a ``TaskSetup`` and holds what this payload says about the task:
  the workspace, the tools, the MCP grants, the skills folder, the metadata and context, the
  session folder, the receipt path of a benchmark policy and the command timeout. A class
  that is not a harness is run through the default harness: it is constructed with ``llm=``
  and ``agent_kwargs``, and receives ``workdir`` or ``working_dir``, ``sessions_dir`` and
  ``command_timeout_seconds`` when its constructor names them. Nothing else is guessed, so a
  class that forwards ``**kwargs`` to ``Agent`` never sees arguments it did not ask for.
* ``agent_kwargs``: the run's own settings, handed to the class as keyword arguments.
  ``sessions_dir`` among them is the folder for the agent's session records and goes into the
  set-up. ``llm``, ``setup`` and ``benchmark_policy_path`` are the worker's and are refused.
* ``workdir``: the task's workspace, a directory in this sandbox (default: the current
  directory). The agent opens its own shell there; the worker hands no shell in.
  ``shell_timeout_seconds`` is how long one command of the agent may run (the set-up's
  ``command_timeout_seconds``; without it the agent's own default applies).
* ``turn_method``: for a plain agent class, the method awaited with the task text (default
  ``solve``). A harness's turn is always ``solve``: for one, any other value is refused.
* ``tools`` and ``tool_access``: Gym function-tool schemas and the HTTP grant for them. They
  reach the harness as tools in its set-up. ``tool_binding`` names a
  ``module:callable(agent, tools)`` that replaces the default harness's way of putting them
  on a plain agent (:func:`nooa_bench.harness.bind_tools`); for a harness it must be null.
* ``mcp_servers``: the MCP servers Gym grants the rollout, ``name -> {url, transport, headers,
  required}``, or ``{command, args, env, required}`` for a server started in this sandbox.
  They are in the set-up. A harness either hands them to its agent, which connects them its
  own way (Atom: ``self.<server>``), or asks the worker to connect them when the turn starts.
  The default harness does the latter: a plain agent gets each connected server as
  ``agent.<server>`` and, for a tool-calling loop, its tools as ``mcp__<server>__<tool>``.
  The worker closes what it connected.
* ``task_context`` and ``task_metadata``: what the task says about itself. ``task_context`` is
  the object the environment left for the agent (for a Harbor task: ``mcp_servers`` and
  ``skills_dir``); ``task_metadata`` is the task row's own ``metadata``. Both are in the
  set-up, whole (an empty mapping when the task has none), and:

  * ``skills_dir``: the task's folder of skills (``task_context["skills_dir"]``, an absolute
    path in this sandbox). What the folder holds is Agent Skills, one folder per skill with a
    ``SKILL.md``; those are the entries an agent must load. Anything else in it is not part
    of the contract. The worker reads the declarations before the harness is built; a folder
    without one is refused. A plain agent class is refused for a task that brings skills:
    binding them is a harness's business.

  What the task says is never overridden: ``agent_kwargs`` that name ``skills_dir``,
  ``task_metadata``, ``task_context`` or ``mcp_servers`` are refused when the task says
  something under that name, and are left to the harness when it does not (Atom's refuses the
  ones its set-up carries). The result's
  ``runtime`` names the non-empty parts the task brought (``task_information``: of
  ``skills_dir``, ``task_context``, ``task_metadata``, joined by commas), once construction
  starts, even if it then fails. ``task_skill_bindings`` is a JSON array (in the string-valued
  runtime map) with one record for each task skill the harness bound: source folder, declared
  name, and actual attribute name. Atom and BenchAgent give skills free declared names first,
  then ``skill_<name>`` and numbered alternatives in source folder order; existing
  capabilities and grants keep theirs.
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
* Nothing the task brings is dropped in silence. A harness reports what it did with each part
  of its set-up, and the worker reads the report: a result is an ``error`` when the task
  brought tools, a required MCP server or a skills folder and the report holds no event that
  says they were bound, connected or handed to the agent (for skills: no binding was
  reported). Without them the run would have been a different task. A stop at the time
  budget that lands before the first model call is exempt, because the set-up may not have
  finished.
* The result's ``runtime["setup"]`` is the set-up report of the episode: a JSON list of the
  events that code reported through ``nooa.setup_log.setup_event`` while the agent was built
  and its tools were bound. Constructor records name arguments and their source, not values.
  A tool request is not evidence of installation: a binder or harness reports attachment where
  it happens. Only instrumented code with the collector contributes: Atom carries it into its
  session factories, not into arbitrary fresh contexts or remote hosts. Missing events do not
  prove absence. Skill failures use identifiers
  and fixed reasons; detailed exceptions and paths belong in worker logs. Treat identifiers as
  artifact-visible and never put secrets in event fields. The report is not a policy receipt.
* ``task_media``: the media the task itself carries, ``[{"path": ..., "media_type": ...}]``, as
  files this process can read. They are passed to ``solve`` as ``attachments`` and shown to
  the model with the task; a plain agent whose turn method has no such parameter is refused.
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
SIGTERM attempts a checkpoint before requesting cancellation. It skips the attempt if a
rule has already invalidated the result, the policy guard is busy, or the publication lock
is busy. Receipt and filesystem I/O can still stall until SIGKILL. SIGINT and
internal cancellation leave no ``timeout_exceeded`` result and stay failures.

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
after attempting to remove the earlier checkpoint. A kill before removal or failed I/O
can leave stale files. The host must validate the supervisor's stop evidence and applicable
policy evidence before accepting a result; the result file alone cannot establish either.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import os
import signal
import socket
import sys
import threading
import uuid
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nooa.setup_log import collect_setup
from nooa.unifiedllm import HttpConfig, RetryConfig
from nooa_bench.gym import (
    GymEpisode,
    connect_mcp_servers,
    load_task_media,
    resource_tools,
    run_gym_episode,
)
from nooa_bench.harness import (
    DefaultHarness,
    TaskSetup,
    check_harness,
    is_harness,
    unused_task_parts,
)


def _import(reference: str) -> Any:
    module_name, _, attribute = reference.partition(":")
    if not module_name or not attribute:
        raise ValueError(f"expected 'module:attribute', got {reference!r}")
    return getattr(importlib.import_module(module_name), attribute)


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
    handle_sigterm: bool = True,
    exports: bool = False,
) -> GymEpisode:
    """Run one episode from a payload, write the result to ``output_path``, and return it.

    ``output_path`` and, for a harness under a benchmark policy, ``output_path`` with
    ``.atom-policy.json`` appended belong to this episode. A caller that runs several episodes
    gives each a directory of its own, so no episode's file can take another's name.

    The worker runs where the task lives: the agent opens its own shell in the payload's
    ``workdir``, and an MCP server granted as a command is started in this process. ``main``
    calls this inside the task sandbox. A caller that runs it in a process of its own passes
    ``handle_sigterm=False`` (its own signal handling stays in place) and is itself the place
    the task acts in.
    NOOA's own exports (``artifacts_dir``, ``otlp_endpoint``) are process-wide settings, so
    they are turned on only with ``exports=True``, which says that this process runs this one
    episode and nothing else. ``main`` passes it. Any other caller's episode skips them and
    says so in the episode's ``runtime``.
    """
    # What set-up decided (a skill that was skipped, the tools that were bound) is collected for
    # this episode and written into its result as ``runtime["setup"]``.
    with collect_setup() as setup_events:
        return await _run_payload(
            payload, output_path, setup_events, handle_sigterm=handle_sigterm, exports=exports
        )


def _harness_class(payload: dict[str, Any], named: Any, policy_required: bool) -> type:
    """The harness class for the payload's ``agent``: the class itself, or the default harness.

    A class on the harness protocol is used as it is. Its turn is ``solve`` and it binds the
    task's tools itself, so a payload that names another ``turn_method`` or a ``tool_binding``
    for it is refused. Any other class is a plain agent, run through
    ``DefaultHarness.for_agent``; there ``turn_method`` and ``tool_binding`` are its options.
    """
    turn_method = payload.get("turn_method") or "solve"
    binding = payload.get("tool_binding")
    if policy_required and binding is not None:
        raise ValueError("a benchmark-policy harness requires tool_binding=null")
    if not is_harness(named):
        if not inspect.isclass(named):
            raise ValueError(f"{payload['agent']} is not a class")
        return DefaultHarness.for_agent(
            named, method=turn_method, bind_tools=_import(binding) if binding else None
        )
    if turn_method != "solve":
        raise ValueError(
            f"{payload['agent']} is a harness and its turn is `solve`: turn_method must be "
            f"absent or 'solve', got {turn_method!r}"
        )
    if binding is not None:
        raise ValueError(
            f"{payload['agent']} is a harness and binds the task's tools itself: "
            "tool_binding must be null"
        )
    problems = check_harness(named)
    if problems:
        raise ValueError("; ".join(problems))
    return named


async def _run_payload(
    payload: dict[str, Any],
    output_path: Path,
    setup_events: list[dict[str, str]],
    *,
    handle_sigterm: bool,
    exports: bool,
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
    named = _import(payload["agent"])
    # A harness under a benchmark policy says so on its class, before anything is built: the
    # worker then owns the receipt path and a missing implementation is a recorded failure.
    policy_required = getattr(named, "benchmark_policy_required", False) is True or (
        "benchmark_policy" in (payload.get("agent_kwargs") or {})
    )
    # The class the payload names is a harness (nooa_bench.harness), or a plain agent class
    # that the default harness runs. From here on there is one path for both.
    harness_cls = _harness_class(payload, named, policy_required)
    workdir = payload.get("workdir") or str(Path.cwd())
    # NOOA's exports (ATIF, tracing) are set for the whole process. They are turned on only when
    # the caller says this process is the episode (``main``). A process that runs several
    # episodes would otherwise have one episode write under another's directory.
    if exports:
        artifacts = _enable_artifacts(payload)
    elif payload.get("artifacts_dir") or payload.get("otlp_endpoint"):
        artifacts = {"artifacts_skipped": "in-process episode: NOOA's exports are process-wide"}
    else:
        artifacts = {}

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
    # MCP servers granted to the rollout, known to the agent by the server's own name. Nothing
    # is connected here: a grant's headers are sent only once every refusal below has had its
    # say, and inside the running episode (``TaskSetup.connect_mcp_servers``).
    mcp_grants = payload.get("mcp_servers") or {}
    task_context, task_metadata = _task_objects(payload)
    settings, skills_dir, sessions_dir = _harness_settings(payload, task_context, task_metadata)
    if skills_dir is not None and not is_harness(named):
        # Refused before anything runs, as the default harness would refuse it once built.
        raise ValueError(
            f"the task brings skills ({skills_dir}), but {payload['agent']} is a plain agent "
            "class, run by the default harness, which binds none; running it without them "
            "would be a different task. Write a harness for this agent"
        )
    # The task's own information the set-up hands over, by name, for the result.
    task_information = [
        name
        for name, said in (
            ("skills_dir", skills_dir is not None),
            ("task_context", bool(task_context)),
            ("task_metadata", bool(task_metadata)),
        )
        if said
    ]
    handed_off = ""
    # The harness's set-up, once it is built, and the skill bindings the harness reports into
    # it. The list is this worker's: it is read whenever the episode is rendered.
    setup: TaskSetup | None = None
    skill_bindings: list[dict[str, str]] = []
    if (
        policy_required
        and mcp_grants
        and not is_harness(named)
        and "mcp_servers" not in inspect.signature(named).parameters
    ):
        # The default harness would have the worker connect the grants, which a policy knows
        # nothing of. A class under a policy takes the grants itself: a harness from its
        # set-up, a plain agent class through a constructor that names ``mcp_servers``.
        raise ValueError("this benchmark-policy harness does not take MCP servers")
    if (
        policy_required
        and payload.get("tools")
        and getattr(named, "benchmark_policy_gym_tools", False) is not True
    ):
        # Decided before anything is built: the tools are callable grants, and a verdict
        # after the turn cannot undo a call. A class under a policy says that its policy
        # accounts for the task's tools, or it is not handed them.
        raise ValueError("this benchmark-policy harness does not take Gym tools")
    if payload.get("tools") and not payload.get("tool_access"):
        # No offered tool may be dropped silently: without the access they cannot be called.
        raise ValueError("Gym tools were offered without tool_access, so they cannot be bound")
    policy_path = (
        output_path.with_name(output_path.name + ".atom-policy.json") if policy_required else None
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

    def write(episode, *, lean: bool = False, deadline: bool = False) -> bool:
        """Return True only after publishing. A deadline save never waits for the publication lock."""
        # A checkpoint is the work so far, not a result: it has no verdict yet, and Gym recognises
        # it by its stop reason when the worker was killed (at its time budget that is a gradable
        # stop). So it stays a checkpoint, unless a rule was already broken. Every other save is
        # a result and needs the verdict, except the stop at the time budget (below).
        # A result that names a broken rule is an error whatever else it says, so it is never
        # graded: not as a checkpoint, not as a stop at the budget, not with a passing verdict
        # that was written before the rule was broken.
        verdict = episode.runtime.get("benchmark_policy_verdict")
        if _names_a_violation(episode):
            policy_failed = True
        elif episode.stop_reason == "checkpoint":
            policy_failed = False
        elif episode.stop_reason == "timeout_exceeded" and stop["signal"]:
            # The supervisor's stop at the time budget cut the turn before the policy's final
            # check. The episode keeps the stop only when no rule was broken up to it.
            policy_failed = policy_required and verdict not in ("pass", "incomplete")
        else:
            policy_failed = policy_required and verdict != "pass"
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
        # An error that a stop would turn into a gradable timeout below is checked too: the
        # stop must not hide a part that was dropped.
        to_be_graded = episode.stop_reason != "error" or (
            bool(stop["signal"]) and not policy_failed and not tool_failed
        )
        unused = (
            unused_task_parts(setup)
            if setup is not None and to_be_graded and (episode.model_calls or not stop["signal"])
            else []
        )
        if unused:
            message = (
                "the harness did not use what the task brought: "
                + "; ".join(unused)
                + ". Running without it would be a different task"
            )
            if episode.stop_reason == "error" and episode.error:
                message = f"{episode.error}; {message}"  # the teardown's own error stays first
            episode.stop_reason, episode.return_value, episode.error = "error", None, message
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
            # Built and written before the lock is taken: a large result takes time, and a
            # broken rule must not wait for it to remove what is on disk.
            tmp.write_text(episode.to_json(requests=keep_requests), encoding="utf-8")
            if not saving.acquire(blocking=not deadline):
                return False
            try:
                if rule_broken.is_set() and not _names_a_violation(episode):
                    return False
                tmp.replace(output_path)
                return True
            finally:
                saving.release()
        finally:
            tmp.unlink(missing_ok=True)

    def on_sigterm() -> None:
        stop["signal"] = "SIGTERM"

        # The checkpoint is written inside the supervisor's short grace period, so it leaves
        # out the request bodies, which repeat the conversation and any images in it. The final
        # write refreshes it in full when the run winds down in time.
        def deadline_save() -> None:
            nonlocal deadline_saved
            # Rendering can update the policy receipt. Leave it alone once a violation
            # has invalidated the result. A publisher can also arrive during rendering,
            # so write() still checks validity and tries the lock at publication.
            if not render or rule_broken.is_set() or saving.locked():
                return
            if write(render[0]("timeout_exceeded"), lean=True, deadline=True):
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
            # A harness under a benchmark policy connects grants through its own agent, where
            # the policy sees them. It gets no connector from the worker.
            _connect=None if policy_required else connect_mcp_servers,
            _skill_bindings=skill_bindings,
        )
        handed_off = ",".join(task_information)
        if staged is None:
            return harness_cls(llm=llm, setup=setup, **settings)
        with use_staged_task_skills(Path(skills_dir), staged):
            return harness_cls(llm=llm, setup=setup, **settings)

    checkpointed = False
    deadline_saved = False  # the stop's own result reached the file
    # Model code can break a rule on a thread of its own, while this thread saves. `saving` is
    # held only while the result file is renamed into place or removed: never while another lock
    # is taken, and never while a result is built or written to its staging file.
    # `rule_broken` is set before the first rule is recorded; from then on `write` saves no
    # result that does not name a violation, so a clean result cannot follow the removal.
    saving = threading.Lock()
    rule_broken = threading.Event()

    def _names_a_violation(episode) -> bool:
        return policy_required and bool(episode.runtime.get("benchmark_policy_violations"))

    def discard_checkpoint() -> None:
        rule_broken.set()
        with saving:
            output_path.unlink(missing_ok=True)

    def checkpoint(episode) -> None:
        nonlocal checkpointed
        violated = _names_a_violation(episode)
        if stop["signal"] and not violated:
            # The deadline save has already been attempted. A call that ends while the run winds
            # down must not replace it with a save that carries no verdict.
            return
        if violated:
            # What is on disk knows nothing of the broken rule: an earlier checkpoint, or the
            # stop's own result when the rule was broken while the run wound down. It is removed
            # before the new save, so a save that fails, or a kill before it lands, leaves no
            # result at all and never one that reads as a run that only ran out of time.
            with saving:
                output_path.unlink(missing_ok=True)
        if write(episode, lean=True):
            checkpointed = True

    loop = asyncio.get_running_loop()
    if handle_sigterm:
        loop.add_signal_handler(signal.SIGTERM, on_sigterm)
    try:
        episode = await run_gym_episode(
            build_harness,
            solve,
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
            discard_checkpoint=discard_checkpoint,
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
        if setup is not None and setup.connected_mcp_servers:
            from nooa.mcp import release_tool  # the optional MCP extra, present once one connected

            for server in setup.connected_mcp_servers.values():
                release_tool(server)
    try:
        if not write(episode):
            # A rule was broken after the final render. Refresh the policy evidence from the
            # guard's receipt, just as for the original result; keep the finished turn's data.
            episode.runtime.update(render[0]("error").runtime)
            if not write(episode):
                # The other thread invalidated the result but has not recorded the rule yet.
                raise RuntimeError("final policy receipt does not yet name the broken rule")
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
