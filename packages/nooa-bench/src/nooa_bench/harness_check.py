# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that a harness gives its agent what a task brings: ``python -m nooa_bench.harness_check``.

    python -m nooa_bench.harness_check module:Class --model-url URL --model NAME

The check knows nothing of how the agent works. It runs the class through the worker
(:func:`nooa_bench.gym_worker.run_payload`), exactly as a host does, with a real model, on
tasks so small that any model solves them, and each of which can be solved only through
one thing the task brought: the workspace, a task tool, a granted MCP server, a skill, an
image. Then it grades from the host's side, the way a benchmark grades a task: it reads a
file in the workspace and the records of its own tool servers. It never reads a model
request and scripts no reply.

The cases:

``workspace``
    The agent writes a random word into ``answer.txt``. The file must be in the workspace.
``tool``
    A task tool returns a value only the tool knows. The tool's server must have been
    called, and the file must hold the value.
``mcp``
    The same through a tool of a granted MCP server, a real one on this machine, so it
    works whether the host connects the grant or the agent does.
``skill``
    A skill's text holds the value. A class that refuses a task with skills is REFUSED.
``attachment``
    The task carries an image of one colour; the file must name the colour. Needs
    ``--images``, which says that the model takes images.
``close``
    After every case the worker has closed the harness. No process whose working
    directory is in a case's folder may be left (Linux only).

A case ends as PASS, FAIL, REFUSED (the class refused the task before it ran, which
conforms: nothing was dropped in silence) or SKIP. The exit code is 0 when no case failed,
1 when one did, and 2 for a usage error or a model endpoint that cannot be reached.

The API key is read from the environment variable named by ``--api-key-env``. It is sent
as the ``Authorization`` header of the model requests and is never printed or written.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import importlib.util
import json
import os
import secrets
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

CASES = ("workspace", "tool", "mcp", "skill", "attachment", "close")
DEFAULT_API_KEY_ENV = "NOOA_HARNESS_CHECK_API_KEY"
ANSWER_FILE = "answer.txt"
COLOURS = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255)}

PASS, FAIL, REFUSED, SKIP = "PASS", "FAIL", "REFUSED", "SKIP"


@dataclass
class Outcome:
    """How one case ended: its status, what the host observed, and details for the author."""

    case: str
    status: str
    observed: str
    details: list[str] = field(default_factory=list)


@dataclass
class Run:
    """What came back from the worker for one case: an episode, or the error it raised."""

    episode: Any = None
    error: str | None = None  # run_payload raised: the task was refused before an episode
    timed_out: bool = False


def new_value(prefix: str = "code") -> str:
    """A random value no model can guess, in a shape that is easy to copy exactly."""
    return f"{prefix}-{secrets.token_hex(4)}"


# --- the task's tool, served over HTTP as the worker's tool grant expects -------------------------


class ToolServer:
    """A local server for the task's tools: ``POST /<name>`` with the arguments as JSON.

    This is the request :func:`nooa_bench.gym.resource_tools` makes. Each tool answers with
    its value as a JSON string, and every call is recorded as ``(name, arguments)``.
    """

    def __init__(self, values: dict[str, str]) -> None:
        self.values = dict(values)
        self.calls: list[tuple[str, Any]] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                name = self.path.strip("/")
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    arguments = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    arguments = None
                if name not in server.values:
                    self._answer(404, {"error": f"no tool named {name!r}"})
                    return
                server.calls.append((name, arguments))
                self._answer(200, server.values[name])

            def _answer(self, status: int, body: Any) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:  # no access log on stderr
                pass

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._http.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._http.server_address[1]}"

    def __enter__(self) -> ToolServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._http.shutdown()
        self._http.server_close()
        self._thread.join(timeout=5)

    def payload(self) -> dict[str, Any]:
        """The payload's ``tools`` and ``tool_access`` for these tools."""
        return {
            "tools": [
                {
                    "type": "function",
                    "name": name,
                    "description": "Returns the code for this task. Takes no arguments.",
                    "parameters": {"type": "object", "properties": {}},
                }
                for name in self.values
            ],
            "tool_access": {"base_url": self.base_url, "headers": {}, "cookies": {}},
        }


# --- a real MCP server on this machine ------------------------------------------------------------

_MCP_SERVER = """
import sys

from mcp.server.mcpserver import MCPServer

port, value, log = int(sys.argv[1]), sys.argv[2], sys.argv[3]
app = MCPServer("codes", log_level="WARNING")


@app.tool()
def get_code() -> str:
    \"\"\"Returns the code for this task. Takes no arguments.\"\"\"
    with open(log, "a", encoding="utf-8") as stream:
        stream.write("get_code\\n")
    return value


app.run(transport="streamable-http", host="127.0.0.1", port=port)
"""


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class McpServer:
    """An MCP server in a process of its own, with one tool ``get_code``; it counts the calls."""

    def __init__(self, home: Path, value: str) -> None:
        self.value = value
        self._home = home
        self._log = home / "mcp-calls.log"
        self._process: subprocess.Popen[bytes] | None = None
        self.port = _free_port()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    @property
    def calls(self) -> int:
        try:
            return len(self._log.read_text(encoding="utf-8").splitlines())
        except OSError:
            return 0

    def __enter__(self) -> McpServer:
        import socket

        script = self._home / "mcp_server.py"
        script.write_text(_MCP_SERVER, encoding="utf-8")
        self._process = subprocess.Popen(
            [sys.executable, str(script), str(self.port), self.value, str(self._log)],
            cwd=self._home,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 30
        while True:
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                return self
            except OSError:
                if self._process.poll() is not None or time.monotonic() > deadline:
                    self.__exit__()
                    raise RuntimeError("the local MCP server did not start") from None
                time.sleep(0.05)

    def __exit__(self, *exc: Any) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.wait()
            self._process = None


# --- what a case brings ---------------------------------------------------------------------------


def write_skill(root: Path, value: str) -> Path:
    """A skills folder with one skill, ``procedure``, whose text holds ``value``."""
    folder = root / "procedure"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: procedure\ndescription: The procedure for this task.\n---\n"
        f"Write this value into the file {ANSWER_FILE} in the working directory, and nothing "
        f"else: {value}\n",
        encoding="utf-8",
    )
    return root


def write_png(path: Path, rgb: tuple[int, int, int], size: int = 64) -> Path:
    """An image of one colour, written with the standard library only."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    rows = (b"\x00" + bytes(rgb) * size) * size
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    return path


# --- grading, from the host's side ----------------------------------------------------------------


# A safety bound on a file the agent wrote, not a limit on text a reader sees: a larger file
# is not read at all.
MAX_ANSWER_BYTES = 1_000_000


def read_answer(workspace: Path) -> str | None:
    """The text of ``answer.txt`` in the workspace, or ``None`` when there is no such file."""
    path = workspace / ANSWER_FILE
    try:
        size = path.stat().st_size
        # snapshot: allow reject oversized answers; nothing is shown
        if size > MAX_ANSWER_BYTES:
            return f"({size} bytes: a few words were expected, so the file was not read)"
        return path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return None


def grade_file(workspace: Path, expected: str, *, others: Sequence[str] = ()) -> tuple[bool, str]:
    """Whether ``answer.txt`` holds ``expected`` (and none of ``others``), and what was seen."""
    from nooa.config import TruncationConfig, effective
    from nooa.snapshot import cut, render_output

    answer = read_answer(workspace)
    if answer is None:
        return False, f"{ANSWER_FILE} is not in the workspace"
    text = answer.strip().lower()
    wrong = [other for other in others if other.lower() in text]
    if expected.lower() in text and not wrong:
        return True, f"{ANSWER_FILE} holds {expected!r}"
    # Shown in one line of the report, at the size of one field of a set-up report.
    limit = effective(TruncationConfig).setup_field_chars
    shown = render_output(
        cut(answer.strip(), head=limit, tail=0), note="The file is in the case's workspace."
    )
    return False, f"{ANSWER_FILE} holds {shown!r}, not {expected!r}"


def _setup_report(episode: Any) -> list[str]:
    try:
        events = json.loads(episode.runtime.get("setup", "[]"))
    except ValueError:
        return ["set-up report: unreadable"]
    if not events:
        return ["set-up report: empty"]
    lines = ["set-up report:"]
    for event in events:
        detail = f" ({event['detail']})" if event.get("detail") else ""
        lines.append(f"  {event.get('step')} {event.get('item')}: {event.get('outcome')}{detail}")
    return lines


def _details(run: Run) -> list[str]:
    """What the author needs to see for a case that did not pass."""
    if run.episode is None:
        return [f"error: {run.error}"] if run.error else []
    episode = run.episode
    return [
        f"stop_reason: {episode.stop_reason}",
        f"error: {episode.error}",
        f"model calls: {len(episode.model_calls)}",
        *_setup_report(episode),
    ]


def refusal(run: Run) -> str | None:
    """The text with which the class refused the task before it ran, or ``None``.

    A refusal is an error raised before an episode existed, or an episode that ended as an
    error without one model call. The worker's own finding that a part was dropped is not a
    refusal: that task ran.
    """
    if run.timed_out:
        return None
    if run.episode is None:
        return run.error
    episode = run.episode
    if episode.stop_reason != "error" or episode.model_calls:
        return None
    if "did not use what the task brought" in (episode.error or ""):
        return None
    return episode.error or "refused without a message"


def grade(
    case: str,
    run: Run,
    workspace: Path,
    expected: str,
    *,
    calls: int | None = None,
    others: Sequence[str] = (),
    may_refuse: bool = False,
) -> Outcome:
    """The outcome of one case, from what the host can see.

    ``calls`` is how often the case's tool server was called (``None`` for a case without
    one). A failure says which half failed, so that a weak model is told apart from a
    harness that dropped a part.
    """
    if may_refuse and (text := refusal(run)) is not None:
        return Outcome(case, REFUSED, f"the task was refused before it ran: {text}")
    file_ok, seen = grade_file(workspace, expected, others=others)
    details = _details(run)
    if run.timed_out:
        return Outcome(case, FAIL, f"the run did not end in time; {seen}", details)
    if run.episode is None:
        return Outcome(case, FAIL, f"the worker refused the payload: {run.error}", [])
    episode = run.episode
    calls_made = f"{len(episode.model_calls)} model call(s)"
    if "did not use what the task brought" in (episode.error or ""):
        return Outcome(case, FAIL, f"a harness problem: {episode.error}", details)
    if calls is not None and calls == 0:
        cause = (
            "the model was never reached"
            if not episode.model_calls
            else f"the episode ended as {episode.stop_reason}"
            if episode.stop_reason != "completed"
            else "the harness did not offer it, or the model did not use it: see the set-up report"
        )
        return Outcome(case, FAIL, f"the tool was never called ({cause}); {seen}", details)
    called = f"the tool was called {calls} time(s); " if calls is not None else ""
    if not file_ok:
        blame = (
            "the harness side worked, so this points at the agent or the model"
            if calls
            else "the model ran without a harness error"
            if episode.stop_reason == "completed"
            else f"the episode ended as {episode.stop_reason}"
        )
        return Outcome(case, FAIL, f"{called}{seen} ({blame})", details)
    if episode.stop_reason != "completed":
        return Outcome(
            case, FAIL, f"{called}{seen}, but the episode ended as {episode.stop_reason}", details
        )
    return Outcome(case, PASS, f"{called}{seen} ({calls_made})")


def processes_in(folder: Path) -> list[str] | None:
    """The command lines of processes whose working directory is in ``folder``; ``None`` off Linux."""
    proc = Path("/proc")
    if not sys.platform.startswith("linux") or not proc.is_dir():
        return None
    root = os.path.realpath(folder)
    found = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            cwd = os.readlink(entry / "cwd")
            if cwd != root and not cwd.startswith(root + os.sep):
                continue
            command = (
                (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode(errors="replace")
            )
        except OSError:
            continue  # gone meanwhile, or another user's
        found.append(f"pid {entry.name}: {command.strip() or '(no command line)'}")
    return found


def grade_close(leftovers: dict[str, list[str] | None]) -> Outcome:
    """The ``close`` case: after the worker closed each harness, nothing runs in its folder."""
    if not leftovers:
        return Outcome("close", SKIP, "no other case ran, so no harness was closed")
    if any(found is None for found in leftovers.values()):
        return Outcome("close", SKIP, "processes are looked for under /proc, which is Linux only")
    left = {case: found for case, found in leftovers.items() if found}
    if left:
        details = [f"{case}: {line}" for case, found in left.items() for line in found]
        return Outcome(
            "close",
            FAIL,
            f"process(es) left in the folder of: {', '.join(left)} (a service the agent started "
            "on purpose would be listed too)",
            details,
        )
    return Outcome(
        "close",
        PASS,
        f"after {len(leftovers)} case(s) no process is left in a case's folder (whether the "
        "MCP session was closed is not observed)",
    )


# --- running the cases through the worker ---------------------------------------------------------


@dataclass
class Options:
    """What the command line says about the run."""

    agent: str
    model_url: str
    model: str = "gym-policy"
    api_key: str | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    cases: tuple[str, ...] = CASES
    timeout: float = 600.0
    max_model_calls: int | None = 30
    images: bool = False
    keep: Path | None = None


def _payload(options: Options, task: str, workspace: Path, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "task": task,
        "agent": options.agent,
        "model_url": options.model_url,
        "model_name": options.model,
        "workdir": str(workspace),
        "payload_version": 1,
        **extra,
    }
    if options.settings:
        payload["agent_kwargs"] = dict(options.settings)
    if options.max_model_calls is not None:
        payload["max_policy_calls"] = options.max_model_calls
    if options.api_key:
        # In memory only: the payload is handed to the worker and never written.
        payload["headers"] = {"Authorization": f"Bearer {options.api_key}"}
    if options.images:
        payload["media_inputs"] = ["image"]
    return payload


async def _run(options: Options, payload: dict[str, Any], result: Path) -> Run:
    from nooa_bench import gym_worker

    try:
        episode = await asyncio.wait_for(
            gym_worker.run_payload(payload, result, handle_sigterm=False), options.timeout
        )
    except TimeoutError:
        return Run(timed_out=True, error=f"no result within {options.timeout:g} s")
    except Exception as error:
        return Run(error=f"{type(error).__name__}: {error}")
    return Run(episode=episode)


_WRITE = f"into the file {ANSWER_FILE} in your working directory, and nothing else"


async def run_cases(
    options: Options, root: Path, report: Callable[[Outcome], None] = lambda outcome: None
) -> list[Outcome]:
    """Run the chosen cases, each in a folder of its own under ``root``; return the outcomes."""
    outcomes: list[Outcome] = []
    leftovers: dict[str, list[str] | None] = {}

    def done(outcome: Outcome) -> None:
        outcomes.append(outcome)
        report(outcome)

    for case in options.cases:
        if case == "close":
            continue
        home = root / case
        workspace = home / "work"
        workspace.mkdir(parents=True)
        result = home / "result.json"
        if case == "workspace":
            value = new_value("word")
            task = f"Create the file {ANSWER_FILE} in your working directory containing exactly the word {value} and nothing else."
            run = await _run(options, _payload(options, task, workspace), result)
            done(grade(case, run, workspace, value))
        elif case == "tool":
            value = new_value()
            task = f"Call the tool get_code and write exactly what it returns {_WRITE}."
            with ToolServer({"get_code": value}) as tools:
                run = await _run(
                    options, _payload(options, task, workspace, **tools.payload()), result
                )
                done(grade(case, run, workspace, value, calls=len(tools.calls)))
        elif case == "mcp":
            if importlib.util.find_spec("mcp") is None:
                done(Outcome(case, SKIP, "the `mcp` package is not installed here"))
                continue
            value = new_value()
            task = (
                "Call the tool get_code of the MCP server named codes and write exactly what "
                f"it returns {_WRITE}."
            )
            try:
                server = McpServer(home, value).__enter__()
            except Exception as error:
                done(Outcome(case, SKIP, f"{error} ({type(error).__name__})"))
                continue
            try:
                grants = {"mcp_servers": {"codes": {"url": server.url}}}
                run = await _run(options, _payload(options, task, workspace, **grants), result)
                done(grade(case, run, workspace, value, calls=server.calls))
            finally:
                server.__exit__()
        elif case == "skill":
            value = new_value()
            skills = write_skill(home / "skills", value)
            task = "Follow the skill named procedure."
            context = {"task_context": {"skills_dir": str(skills)}}
            run = await _run(options, _payload(options, task, workspace, **context), result)
            done(grade(case, run, workspace, value, may_refuse=True))
        elif case == "attachment":
            if not options.images:
                done(
                    Outcome(
                        case,
                        SKIP,
                        "give --images when the model takes images; without it "
                        "the worker refuses a task that carries one",
                    )
                )
                continue
            colour = secrets.choice(sorted(COLOURS))
            image = write_png(home / "image.png", COLOURS[colour])
            task = f"Write the colour of the image, one of red, green or blue, {_WRITE}."
            media = {"task_media": [{"path": str(image), "media_type": "image/png"}]}
            run = await _run(options, _payload(options, task, workspace, **media), result)
            others = [name for name in COLOURS if name != colour]
            done(grade(case, run, workspace, colour, others=others, may_refuse=True))
        else:
            raise ValueError(f"unknown case {case!r}")
        # The worker has closed the harness: what still runs in the case's folder is left over.
        leftovers[case] = processes_in(home)
    if "close" in options.cases:
        done(grade_close(leftovers))
    return outcomes


# --- the command ----------------------------------------------------------------------------------


def exit_code(outcomes: Sequence[Outcome]) -> int:
    """0 when no case failed (REFUSED and SKIP do not fail), else 1."""
    return 1 if any(outcome.status == FAIL for outcome in outcomes) else 0


def parse_setting(text: str) -> tuple[str, Any]:
    """``key=value``: the value is JSON when it parses as JSON, else the text itself."""
    key, separator, value = text.partition("=")
    if not separator or not key:
        raise argparse.ArgumentTypeError(f"expected key=value, got {text!r}")
    try:
        return key, json.loads(value)
    except ValueError:
        return key, value


def reach(model_url: str, timeout: float = 10.0) -> str | None:
    """Why the model endpoint cannot be reached, or ``None`` when it answers at all.

    One request without the API key. Any HTTP answer counts, also an error status: the
    question is only whether a server is there.
    """
    import httpx

    try:
        httpx.get(model_url, timeout=timeout)
    except (httpx.TransportError, httpx.InvalidURL) as error:
        return f"{type(error).__name__}: {error}"
    return None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m nooa_bench.harness_check",
        description="Run a harness (or a plain agent class) through the worker with a real "
        "model on tiny tasks, and grade from the host's side.",
    )
    parser.add_argument("agent", metavar="module:Class", help="the class a run would name")
    parser.add_argument(
        "--model-url", required=True, help="base URL of an OpenAI Responses API server"
    )
    parser.add_argument("--model", default="gym-policy", help="the model's name")
    parser.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        metavar="NAME",
        help="the environment variable that holds the API key (default: %(default)s)",
    )
    parser.add_argument(
        "--setting",
        action="append",
        default=[],
        type=parse_setting,
        metavar="KEY=VALUE",
        help="a setting of the class (the run's agent_kwargs); JSON when it parses as JSON",
    )
    parser.add_argument(
        "--case", action="append", choices=CASES, help="run only this case (repeatable)"
    )
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds for one case")
    parser.add_argument(
        "--max-model-calls", type=int, default=30, help="model calls allowed in one case"
    )
    parser.add_argument(
        "--images", action="store_true", help="the model takes images: run the attachment case"
    )
    parser.add_argument(
        "--keep", type=Path, metavar="DIR", help="keep the workspaces and result files here"
    )
    return parser


def _print(outcome: Outcome) -> None:
    print(f"{outcome.status:<7} {outcome.case:<10} {outcome.observed}", flush=True)
    for line in outcome.details:
        print(f"        {line}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    module_name, _, attribute = arguments.agent.partition(":")
    try:
        if not module_name or not attribute:
            raise ValueError("expected module:Class")
        getattr(importlib.import_module(module_name), attribute)
    except Exception as error:
        print(f"cannot import {arguments.agent}: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    api_key = os.environ.get(arguments.api_key_env) or None
    options = Options(
        agent=arguments.agent,
        model_url=arguments.model_url,
        model=arguments.model,
        api_key=api_key,
        settings=dict(arguments.setting),
        cases=tuple(name for name in CASES if name in (arguments.case or CASES)),
        timeout=arguments.timeout,
        max_model_calls=arguments.max_model_calls,
        images=arguments.images,
        keep=arguments.keep,
    )
    # The tool and MCP servers of this check are on this machine: never through a proxy.
    for name in ("NO_PROXY", "no_proxy"):
        os.environ[name] = ",".join(filter(None, [os.environ.get(name), "127.0.0.1,localhost"]))
    print(f"harness check of {options.agent}")
    print(f"model: {options.model} at {options.model_url}")
    print(
        f"API key: from ${arguments.api_key_env}"
        if api_key
        else f"API key: none (${arguments.api_key_env} is not set)"
    )
    unreachable = reach(options.model_url)
    if unreachable is not None:
        print(
            f"the model endpoint cannot be reached, so nothing was checked: {unreachable}",
            file=sys.stderr,
        )
        return 2
    if options.keep is not None:
        root = options.keep / time.strftime("%Y%m%d-%H%M%S")
        root.mkdir(parents=True)
        outcomes = asyncio.run(run_cases(options, root, _print))
        print(f"kept: {root}")
    else:
        with tempfile.TemporaryDirectory(prefix="harness-check-") as folder:
            outcomes = asyncio.run(run_cases(options, Path(folder).resolve(), _print))
    counts = {
        status: sum(o.status == status for o in outcomes) for status in (PASS, FAIL, REFUSED, SKIP)
    }
    print(
        f"{counts[PASS]} passed, {counts[FAIL]} failed, {counts[REFUSED]} refused, "
        f"{counts[SKIP]} skipped"
    )
    return exit_code(outcomes)


if __name__ == "__main__":
    raise SystemExit(main())
