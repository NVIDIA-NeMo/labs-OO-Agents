# Run a NOOA agent in NeMo Gym

[NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) runs benchmarks: it holds the
tasks, starts a sandbox for each one, serves the model, enforces the time
limit and grades the result. This page explains how any NOOA agent takes part
in such a run, what the agent has to provide, and how to read what comes back.

For step-by-step instructions written for a coding agent, see the
[`nooa-gym` skill](../skills/nooa-gym/SKILL.md).

## Who does what

| Part | Owner | Where the code is |
|---|---|---|
| Tasks, sandbox, model server, time limit, grading | Gym | the Gym repository |
| The agent server `nooa_agent`: writes one payload, starts the worker, reads one result | Gym | `responses_api_agents/nooa_agent` in Gym |
| The worker: builds the agent, runs one task, records every model and tool call | NOOA | `nooa_bench.gym_worker` and `nooa_bench.gym` |
| The agent | you | any importable `module:Class` |

One task attempt (a *rollout*) is one run of the worker:

```
python -m nooa_bench.gym_worker payload.json result.json
```

Gym starts this command inside the task's sandbox, with a NOOA runtime it
copied there. The worker needs only NOOA. Everything that is specific to an
agent therefore lives in NOOA or in your own repository, and a new agent needs
no change in Gym.

## What your agent must provide

The class named in a run is either a plain agent class or a *harness* class.
Start with a plain agent class. Write a harness only when the agent needs
more than the list below gives it.

### A plain agent class

The worker constructs the class and awaits one method with the task text.

```python
from nooa import Agent
from nooa.tools.shell_tools import ShellTools


class Solver(Agent):
    def __init__(self, llm, workdir=".", **_):
        super().__init__(llm=llm)
        self.shell = ShellTools(cwd=workdir)

    async def solve(self, task: str) -> str:
        """Complete the task. Use self.shell to work in the task workspace."""
        ...

    async def aclose(self) -> None:
        try:
            await super().aclose()
        finally:
            await self.shell.close()
```

- **Constructor.** It must accept `llm`. The worker passes the model client
  there; do not configure a model of your own, or Gym cannot record the calls.
  Entries of `agent_kwargs` in the run's configuration are passed as keyword
  arguments.
- **Workspace.** The worker runs inside the task's sandbox, so the task's
  workspace is a local folder. A constructor that names `workdir` or
  `working_dir` receives its path, and the agent opens its own shell there.
  No shell is handed in.
- **Turn method.** Gym calls `async def solve(self, task: str)`. If your agent uses a
  different method internally, have `solve` call it. For a hand-written worker
  payload, `turn_method` is a top-level key, not a constructor argument.
- **Images.** A task may carry images. To receive them, declare
  `solve(self, task: str, attachments=None)`. An agent without that parameter
  is refused for such a task, because it would be solving a different task.
- **Result.** Return the answer. A returned `TaskResult` gives its `value`
  (or its `report`, when `value` is empty) as the rollout's final text; a
  returned string is used as it is. Many benchmarks ignore the text and grade
  the state of the sandbox.
- **Tools.** A task's function tools are put on the agent as
  `agent.task_tools`, one method per tool, and each MCP server Gym grants as
  `agent.<server>`. An agent that keeps a list `extra_tools` for a
  tool-calling loop also gets them as function tools.
- **Closing.** When the task ends the worker awaits the agent's `aclose()`.
  Close there what the agent started.
- **Skills.** A plain agent class is refused for a task that brings a folder
  of skills. Binding skills is the business of a harness.

### A harness class

A harness stands between the worker and one family of agents. The agent
itself knows nothing of Gym. The contract is in `nooa_bench.harness` and has
one object and three calls:

```python
from nooa_bench.harness import HARNESS_PROTOCOL, TaskSetup


class MyHarness:
    harness_protocol = HARNESS_PROTOCOL  # marks the class as a harness

    def __init__(self, llm, setup: TaskSetup, **settings):
        self.setup = setup
        self.agent = MyAgent(llm=llm, working_dir=setup.workdir, **settings)

    async def solve(self, task: str, attachments=None):
        # Bind here what the task brings, then run the turn.
        ...

    async def close(self) -> None:
        # Release what this harness started. Safe to call twice.
        ...
```

- **`TaskSetup`** holds everything the task brings: `workdir`, `tools`,
  `mcp_servers` (granted, not yet connected), `skills_dir`, `metadata`,
  `context`, `sessions_dir`, and two fields a benchmark sets
  (`policy_receipt_path`, `command_timeout_seconds`). The run's own
  `agent_kwargs` arrive as `**settings`.
- **Bind in `solve`, not in the constructor.** The worker can close only a
  harness it holds. A binding that is refused in the constructor leaves
  nothing to close.
- **Say what you did with each part.** Report it with
  `nooa.setup_log.setup_event` (`"tool"`, `"mcp_server"` with the outcome
  `"bound"`, `"connected"` or `"given"`), and report bound skills with
  `setup.report_skill_bindings(...)`. The worker reads the report. If the task
  brought tools, a required MCP server or skills and the report does not
  account for them, the rollout ends as an `error` that names the part. A
  task part is never dropped in silence.
- **Check the class.** `nooa_bench.harness.check_harness(MyHarness)` returns
  the list of what is missing; an empty list means the worker can run it.
  `packages/nooa-bench/tests/test_harness_conformance.py` holds the shipped
  harnesses to the same contract; add your harness to its cases.

The set-up report of a rollout is in the result, under `runtime["setup"]`.

### The base class: a harness in two methods

Subclass `HarnessBase` and the steps above are done for you, in the right
order, with each part accounted for:

```python
from nooa_bench.harness import HarnessBase


class MyHarness(HarnessBase):
    def build_agent(self, llm, setup, **settings):
        return MyAgent(llm=llm, workdir=setup.workdir, **settings)

    async def run_turn(self, agent, task, attachments):
        return await agent.solve(task, attachments=attachments)
```

- **What it does in `solve`:** refuses attachments the turn cannot take, binds
  the task's tools, connects and binds the MCP servers, binds the skills,
  checks that every part was accounted for, then runs the turn. `close` runs
  once and keeps the turn's own error if closing fails too.
- **Each step is one method you can override:** `bind_tools`,
  `bind_mcp_servers`, `bind_skills`, `check_attachments`, `close_agent`. An
  agent that connects MCP servers itself overrides `bind_mcp_servers` and
  reports each server as `given`.
- **Skills are refused by default.** For an agent whose model writes Python
  against the agent, opt in with one line:
  `bind_skills = HarnessBase.bind_skills_as_attributes`. For a tool-calling
  agent a skill put on the agent would never be readable, so write your own
  `bind_skills` or leave the refusal.
- **`run_turn` without an `attachments` parameter** means the harness refuses
  a task that carries images.

### Check a harness with a real model

A harness is right when the agent can use what the task brings. That cannot be
tested with a scripted model without knowing how the agent works. The check
command therefore runs the agent's own loop with a real model on trivial
tasks, and grades from the host's side:

```sh
uv run python -m nooa_bench.harness_check my_package.gym:MyHarness \
  --model-url https://my-endpoint/v1 --model my-model --images
```

The command asks for the model key at a prompt that does not echo. From a
script, pipe it in and add `--api-key-stdin`. It never takes the key from the
environment, and it refuses to start when the environment holds variables that
look like credentials: every command the agent runs inherits that environment,
and the model sees the output. For the same reason the agent gets an empty
home folder, and you should run the check in a throwaway environment (a
container or a CI runner), not in a shell that holds your other secrets.

| Case | The task | What the host checks |
|---|---|---|
| `workspace` | write a given word to `answer.txt` | the file, in the workspace |
| `tool` | call the task's tool and write what it returns | the tool recorded the call, and the file holds the value only the tool knew |
| `mcp` | the same with a tool of a granted MCP server | the server recorded the call, and the file holds its value |
| `skill` | follow a skill whose text holds a value | the file holds it, or the task was refused before it ran |
| `attachment` | name the colour of an image | the file names it, or the task was refused |
| `close` | none | no process is left in any case's folder |

Each case prints `PASS`, `FAIL`, `REFUSED` or `SKIP` with what the host saw. A
failure says which half failed. "The tool was called, the file is wrong"
points at the agent or the model. "The tool was never called" has two possible
causes: the harness did not give the agent the tool, or the model did not use
it. Two records tell them apart. The set-up report printed with the failure
shows whether the harness reported the tool as bound. That alone does not
prove the model was offered it, so also read the first model request in the
kept result (`--keep DIR`, then `model_calls` in `result.json`): if the tool is
neither in the request's tool list nor reachable from what the request shows
the model, the harness or the agent dropped it; if it is there, the model did
not use it. `--setting key=value` passes the class's own settings, `--case`
selects cases, `--keep DIR` keeps the workspaces. The exit code is 0 when no
case failed.

### The shipped classes

| `agent` | What it is |
|---|---|
| `nooa_bench.gym:ShellAgent` | A plain agent class. The smallest useful agent: one shell tool, a tool-call loop, a text answer |
| `nooa_bench.gym:BenchAgentHarness` | The harness for NOOA's `BenchAgent`; Gym's default |
| `nooa_atom.gym:AtomHarness` | The harness for Atom: one session per rollout, under its benchmark policy (see [Atom](#atom)) |

The class does not have to live in NOOA. A Gym run names the repository and
the commit a class comes from with `agent_sources`; see
[Run it in Gym](#run-it-in-gym).

## Try the worker without Gym

The worker is an ordinary program. To check that your class loads and runs
before you involve Gym, write a payload by hand. `model_url` is the base URL
of any server that implements the OpenAI Responses API.

```json
{
  "task": "Create the file hello.txt with the text hello.",
  "agent": "nooa_bench.gym:ShellAgent",
  "model_url": "http://localhost:8000/v1",
  "model_name": "my-model",
  "max_policy_calls": 20
}
```

Save the template as `payload.json`. This check uses `jq` to set `workdir`
to a new, empty directory for each invocation.

```sh
run_dir=$(mktemp -d) &&
  mkdir "$run_dir/work" &&
  jq --arg dir "$run_dir/work" '.workdir = $dir' payload.json > "$run_dir/payload.json" &&
  uv run python -m nooa_bench.gym_worker "$run_dir/payload.json" "$run_dir/result.json" &&
  uv run python read_result.py "$run_dir/result.json"
```

`read_result.py`:

```python
import sys
from pathlib import Path

from nooa_bench.gym import GymEpisode

episode = GymEpisode.from_json(Path(sys.argv[1]).read_text())
print(episode.stop_reason, episode.error, len(episode.model_calls), "model calls")
```

Commands run on your machine, in `workdir`, with your permissions. Use a
scratch folder. All payload keys are listed in the module text of
`nooa_bench.gym_worker`.

## Run it in Gym

In Gym the agent is configuration of the `nooa_agent` server. The settings
that select the agent are:

```yaml
agent: my_agents.solver:Solver          # module:Class
agent_kwargs: {}                        # keyword arguments of its constructor
nooa_source:                            # the NOOA commit to run (full 40-character id)
  commit: 0123456789abcdef0123456789abcdef01234567
agent_sources:                          # only when the agent is in another repository
  - repository: https://github.com/example/my-agents
    commit: 89abcdef0123456789abcdef0123456789abcdef
    packages: {my-agents: ""}           # distribution name: folder of its pyproject.toml
```

- **Without `nooa_source`** Gym runs the NOOA commit that its `nooa_agent`
  is pinned to. To run a branch of yours, push it and name its commit.
- **Commits, not branches.** Gym refuses a branch or tag name, so that two
  runs of one configuration run the same code.
- **Gym builds the runtime** for these commits on its own host and copies it
  into each sandbox. The sandbox needs no network and no Python. The host must
  be able to fetch the repositories.
- **The NOOA commit must contain the worker** and read the payload version Gym
  writes. Gym's agent writes `payload_version` into every payload, and a
  worker that does not read that version refuses the payload at the start of
  the rollout with a message that names it; the rollout fails and is not
  scored as 0. A payload without the key, such as one written by hand, is not
  checked: the worker reads it as its own current version.

Several benchmarks ship a configuration for NOOA next to their own files. A
`nooa.yaml` runs the default agent; an `atom.yaml` loads the `nooa.yaml`
beside it and selects Atom. For example:

- `benchmarks/terminal_bench_2_1/nooa.yaml` and `atom.yaml`
- `benchmarks/swebench/pro/nooa.yaml` and `atom.yaml`

To run your own agent on such a benchmark, write a small configuration that
loads the benchmark's `nooa.yaml` through `config_paths` and overrides `agent`,
`agent_kwargs` and the sources, as `atom.yaml` does. How a benchmark is
started (data, sandbox provider, model server) is described in that
benchmark's README in Gym.

The full list of settings, the benchmark configurations and the checks are in
Gym's `responses_api_agents/nooa_agent/README.md`. That file is the reference
for the Gym side; this page does not repeat it.

## What comes back

The worker writes one `GymEpisode`. Its `stop_reason` decides what Gym does
with the rollout.

| `stop_reason` | Meaning | What Gym does |
|---|---|---|
| `completed` | The agent returned a result | grades it |
| `timeout_exceeded` | Gym stopped the agent at the task's time limit | grades the work so far |
| `policy_budget_exceeded`, `max_iterations_exceeded`, `loop_detected`, `retry_limit_exceeded` | A limit of the run or of NOOA ended the turn | grades the work so far |
| `max_output_tokens_exceeded`, `text_only_limit_exceeded`, `result_validation_limit_exceeded` | The model could not produce a usable step or result | grades the work so far |
| `error` | Anything else: an exception in the agent, a refused model request, a broken benchmark rule | does not grade it, and may run the task again |

"Grades the work so far" means the benchmark's tests run on whatever the
agent left in the sandbox. A rollout that ran out of time can still pass.

The worker saves the episode after every model call, under the stop reason
`checkpoint`. If the process is killed without warning, Gym finds that record
and decides from how the process ended what it means.

Other fields worth knowing:

- `error`: the message for a stop that is not `completed`.
- `model_calls`, `tool_calls`, `compactions`: what the agent did. Gym's model
  server holds the authoritative copy of each model call.
- `runtime`: where and how the worker ran (interpreter, payload version, the
  model-call settings applied, tool failures, benchmark-policy fields). Three
  entries say what happened to the task's own parts: `task_information` names
  the parts the task brought (`skills_dir`, `task_context`, `task_metadata`),
  `task_skill_bindings` lists each skill that was bound and the name it got,
  and `setup` is the set-up report.

## Atom

`nooa_atom.gym:AtomHarness` runs only under Atom's benchmark policy, which
switches off features that would make runs incomparable (the reflection step
at the end of a turn, session titles). The three policy settings below are required. `turn_method` selects
Atom’s internal session method and defaults to `handle_batch`:

```yaml
agent: nooa_atom.gym:AtomHarness
agent_kwargs:
  turn_method: handle_batch
  benchmark_policy: no_reflection_no_titles_v1
  experimental_done_reflection: false
  benchmark_allow_session_titles: false
```

- **The receipt.** The policy writes a receipt next to the result
  (`<result>.atom-policy.json`) that lists the sessions and model calls it
  checked and any broken rule. A finished rollout needs a passing receipt; a
  broken rule turns the rollout into an `error`, and the result's `runtime`
  names the rule (`benchmark_policy_violations`).
- **Services.** A task may ask for a server that is still running when the
  tests start. Shells are closed when the task ends, except for services the
  agent left running on purpose. See
  [shell service lifecycle](shell-service-lifecycle.md).

## When a rollout fails

1. **Read the error.** If an episode was written, inspect its `stop_reason` and
   `error`. If no result exists, check the worker exit status and stderr (the
   worker log tail in Gym). Import and payload-version failures can occur
   before an episode exists.
2. **Read NOOA's trace.** Gym copies the worker's trace files to
   `<artifacts_dir>/<rollout_id>/traces/` on the agent server's host
   (`nooa-artifacts` by default). Open them with the
   [trace viewer](concepts/tracing.md).
3. **Run the same payload by hand**, as in
   [Try the worker without Gym](#try-the-worker-without-gym), with the task
   text of the failing rollout.
4. **Check the versions.** `runtime` in the result names the payload version
   the worker wrote. A setting that a newer Gym sends is ignored by an older
   worker; name a NOOA commit that has it.

## Changing the worker

The payload and the result are a contract between two repositories. When you
change `nooa_bench.gym_worker` or `nooa_bench.gym`:

- Add optional keys; do not rename or remove one. Gym ignores result fields
  it does not know, and the worker reads only the payload keys it knows.
- A change that an older reader would misread needs a new `PAYLOAD_VERSION`.
- Run `packages/nooa-bench/tests/test_gym.py`,
  `packages/nooa-bench/tests/test_harness_conformance.py` and
  `packages/nooa-atom/tests/test_gym_policy_worker.py`.
- Gym uses the change only after the NOOA pin in its `nooa_agent` moves, or
  when a run names the commit with `nooa_source`.
