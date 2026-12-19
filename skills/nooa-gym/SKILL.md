---
name: nooa-gym
description: Run a NOOA agent in a NeMo Gym benchmark. Covers what an agent class needs for Gym, checking it with NOOA's worker before a run, selecting the agent, the NOOA commit and a second repository in Gym's configuration, the Atom benchmark policy, reading stop reasons and results, and debugging a failed rollout. Use when asked to evaluate, benchmark or debug a NOOA agent with Gym.
---

# Run a NOOA agent in NeMo Gym

NeMo Gym runs a benchmark task in a sandbox, serves the model, enforces the
time limit and grades the result. Its agent server `nooa_agent` starts NOOA's
own worker in the sandbox for each attempt at a task (a *rollout*):

```sh
python -m nooa_bench.gym_worker payload.json result.json
```

The agent, its settings and the NOOA version are configuration. **A new agent
needs no change in Gym.** Background and the full tables are in
[`docs/gym.md`](../../docs/gym.md).

## Get permission before you run a benchmark

A benchmark run spends model calls and compute, sometimes for hours. Ask the
user before you start one unless the request already covers it. Agree on:

- The benchmark, the tasks (a few named tasks first, or all), and the number
  of attempts per task.
- The model endpoint and its settings.
- The sandbox provider and where results are written.

Running the worker by hand against a model the user already uses (step 2) is
a check of a few calls, not a benchmark run. Do not print, copy or upload
files that hold credentials; a run folder can contain resolved tokens.

## Step 1: Make the agent fit

The worker constructs `module:Class` and awaits one method with the task text.
Check the class against this list:

| Requirement | Detail |
|---|---|
| Constructor takes `llm` | The worker passes the model client. Do not build a model inside the agent: Gym records and budgets the calls of this client only |
| Shell access | Name `run_command` in the constructor to receive `async (command: str) -> str` for the task workspace; name `workdir` or `working_dir` for its path |
| Turn method | Gym calls `async def solve(self, task: str)`; wrap another method in `solve` if needed. Only a hand-written worker payload can select another name with its top-level `turn_method` |
| Images | Declare `solve(self, task, attachments=None)` to take a task's images. Without it such a task is refused |
| Result | Return the answer: a `TaskResult` (its `value`, or `report` when `value` is empty, becomes the final text) or a string |
| Other constructor arguments | Each entry of `agent_kwargs` is passed by name |

Minimal agent:

```python
from nooa import Agent


class Solver(Agent):
    def __init__(self, llm, run_command, **_):
        super().__init__(llm=llm)
        self._run_command = run_command

    async def shell(self, command: str) -> str:
        """Run a shell command in the task workspace and return its output."""
        return await self._run_command(command)

    async def solve(self, task: str) -> str:
        """Complete the task. Use self.shell() to work in the task workspace."""
        ...
```

Shipped agents to copy from, all in this repository:
`nooa_bench.gym:ShellAgent` (smallest), `nooa_bench.gym:BenchAgentHarness`
(wraps an existing agent, closes its shells) and `nooa_atom.gym:AtomHarness`.

Wrap an existing agent in a small harness class, as `BenchAgentHarness` does,
when its constructor or entry method does not fit. Do not change the worker
for one agent.

## Step 2: Check it with the worker, without Gym

Write a payload and run the worker in a scratch folder. `model_url` is the
base URL of a server that implements the OpenAI Responses API.

```json
{
  "task": "Create the file hello.txt with the text hello.",
  "agent": "my_agents.solver:Solver",
  "agent_kwargs": {},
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

- The agent's commands run on this machine, in `workdir`, with your
  permissions. Never point `workdir` at a folder with work in it.
- If the worker exits nonzero, stop and read stderr; a result file is not
  evidence of success. After exit 0, read the new episode's `stop_reason`
  and `error`. Expect `completed`; exit 0 alone does not mean the task succeeded.
- The module text of `nooa_bench.gym_worker` lists every payload key
  (`uv run python -m pydoc nooa_bench.gym_worker`).

## Step 3: Select the agent in Gym

These settings of Gym's `nooa_agent` choose what runs:

```yaml
agent: my_agents.solver:Solver
agent_kwargs: {}
nooa_source:
  commit: <full 40-character commit id of NOOA>
agent_sources:                      # only for an agent outside the NOOA repository
  - repository: https://github.com/example/my-agents
    commit: <full 40-character commit id>
    packages: {my-agents: ""}       # distribution name: folder of its pyproject.toml
```

- Push the code first. Gym fetches commits; it does not see a local checkout
  or uncommitted changes through these settings.
- Use full commit ids. A branch or tag name is refused.
- Without `nooa_source`, Gym runs the NOOA commit its `nooa_agent` is pinned
  to (`responses_api_agents/nooa_agent/pyproject.toml` in Gym).
- Start from a benchmark's own NOOA configuration
  (`benchmarks/<name>/nooa.yaml`; `atom.yaml` shows how to override the agent)
  and follow that benchmark's README in Gym for data, sandbox and model.
- Gym's `responses_api_agents/nooa_agent/README.md` is the reference for all
  other settings. Read the copy in the Gym checkout you run.

Run two or three tasks once before a full run, and read the results (step 4).

## Atom

`nooa_atom.gym:AtomHarness` requires the three policy settings below. Its internal session
`turn_method` defaults to `handle_batch`:

```yaml
agent: nooa_atom.gym:AtomHarness
agent_kwargs:
  turn_method: handle_batch
  benchmark_policy: no_reflection_no_titles_v1
  experimental_done_reflection: false
  benchmark_allow_session_titles: false
```

The policy writes a receipt beside the result. A broken rule makes the
rollout an `error`; `runtime["benchmark_policy_violations"]` in the result
names it.

## Step 4: Read the result

| `stop_reason` | Gym |
|---|---|
| `completed` | grades the rollout |
| `timeout_exceeded`, `policy_budget_exceeded`, `max_iterations_exceeded`, `loop_detected`, `retry_limit_exceeded`, `max_output_tokens_exceeded`, `text_only_limit_exceeded`, `result_validation_limit_exceeded` | grades what the agent left in the sandbox, as an unfinished attempt |
| `error` | does not grade it; may run the task again |

Report three numbers, not one: tasks solved, tasks graded, and tasks with no
score. A task that only ever ended in `error` has no score; it is not a
failed task.

## Debug a failed rollout

1. If Gym has an episode, read its `stop_reason` and `error`. Otherwise check
   the worker exit status and the worker log tail in Gym.
2. A failure at the start (import error, missing argument, payload version)
   is a configuration problem: fix step 1 or the commits in step 3.
3. Read NOOA's trace of the rollout. Gym copies it to
   `<artifacts_dir>/<rollout_id>/traces/` on the agent server's host
   (`nooa-artifacts` by default). Use
   [`nooa-trace-explorer`](../nooa-trace-explorer/SKILL.md) or
   [`nooa-trace-viewer`](../nooa-trace-viewer/SKILL.md).
4. Reproduce with the worker (step 2) and the task text of that rollout.
5. Many `timeout_exceeded` rollouts with few model calls point at slow model
   calls, not at the agent. Compare the model call durations in the trace
   before changing the agent.

## Change the worker only for all agents

`nooa_bench.gym_worker` and `nooa_bench.gym` are a contract with Gym.

- Add optional payload keys and result fields; never rename or remove one.
- A change an older reader would misread needs a new `PAYLOAD_VERSION`.
- Run `uv run pytest packages/nooa-bench/tests/test_gym.py
  packages/nooa-atom/tests/test_gym_policy_worker.py`.
- Gym uses the change after a run names the commit with `nooa_source`, or
  after the pin in Gym moves.
