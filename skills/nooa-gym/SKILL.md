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

Do not print, copy or upload files that hold credentials; a run folder can
contain resolved tokens.

## Step 1: Make the agent fit

The class a run names is a plain agent class or a harness class. Use a plain
agent class unless the agent must bind a task's skills, connect MCP servers its
own way or keep session records; then write a harness (below).

Check a plain agent class against this list:

| Requirement | Detail |
|---|---|
| Constructor takes `llm` | The worker passes the model client. Do not build a model inside the agent: Gym records and budgets the calls of this client only |
| Shell access | The worker runs inside the task's sandbox. Name `workdir` or `working_dir` in the constructor to receive the workspace path, and open the agent's own shell there. No shell is handed in |
| Turn method | Gym calls `async def solve(self, task: str)`; wrap another method in `solve` if needed. Only a hand-written worker payload can select another name with its top-level `turn_method` |
| Images | Declare `solve(self, task, attachments=None)` to take a task's images. Without it such a task is refused |
| Result | Return the answer: a `TaskResult` (its `value`, or `report` when `value` is empty, becomes the final text) or a string |
| Other constructor arguments | Each entry of `agent_kwargs` is passed by name |
| Task tools and MCP servers | Put on the agent as `agent.task_tools` and `agent.<server>`; also added to `agent.extra_tools` when the agent keeps that list |
| Closing | The worker awaits `aclose()` when the task ends; close the shell there |
| Task skills | Refused for a plain agent class: a task that brings skills needs a harness |

Minimal agent:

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

A harness class, for an agent that needs more (the contract is the module text
of `nooa_bench.harness`):

| Requirement | Detail |
|---|---|
| Marker | Class attribute `harness_protocol = HARNESS_PROTOCOL` |
| Constructor | `__init__(self, llm, setup, **settings)`; `setup` is a `TaskSetup` (workspace, tools, MCP grants, skills folder, metadata, context, session folder); `settings` are the run's `agent_kwargs` |
| Turn | `async def solve(self, task, attachments=None)`; bind the task's tools and skills here, not in the constructor |
| Close | `async def close(self)`; releases what the harness started, safe to call twice |
| Report | Report each part with `nooa.setup_log.setup_event` and bound skills with `setup.report_skill_bindings`. A task's tools, required MCP servers or skills that the report does not account for end the rollout as an `error` |
| Check | `nooa_bench.harness.check_harness(MyHarness)` must return an empty list |

Prefer `HarnessBase` (`nooa_bench.harness`) to writing the three calls by hand: implement
`build_agent(llm, setup, **settings)` and `run_turn(agent, task, attachments)`, and the
base class binds, reports and closes in the right order. Override one step
(`bind_tools`, `bind_mcp_servers`, `bind_skills`, `check_attachments`, `close_agent`) only
where the agent does it its own way. Skills are refused unless the harness sets
`bind_skills` (for a code-writing agent: `bind_skills = HarnessBase.bind_skills_as_attributes`).

Then check the class with a real model, if the user has given a model endpoint and its
key (ask; do not look for a key yourself):

```sh
# The key must be in the environment of the process that runs the check. A key the user
# exports in another terminal does not reach a coding agent that is already running. So
# either the user runs these two lines and the command below in their own terminal, or
# they start the coding agent from a shell where the key is already exported.
#   read -rs NOOA_HARNESS_CHECK_API_KEY && export NOOA_HARNESS_CHECK_API_KEY
uv run python -m nooa_bench.harness_check my_package.gym:MyHarness \
  --model-url <URL> --model <NAME> --images
```

Every case must be `PASS`, or `REFUSED` for a part the harness refuses on purpose (skills,
images). A `FAIL` line says which half failed; when a tool was never called, read the
set-up report printed with it and the first model request in the kept result
(`--keep DIR`, `model_calls` in `result.json`): the report shows whether the harness
reported the tool as bound, the request shows whether the model was offered it. This check uses no
knowledge of the agent, so it is the one to trust; scripted tests of your agent are extra.

Shipped classes to copy from, all in this repository:
`nooa_bench.gym:ShellAgent` (a plain agent class, the smallest),
`nooa_bench.gym:BenchAgentHarness` (a harness that wraps an existing agent and
closes its shells) and `nooa_atom.gym:AtomHarness`.

Do not change the worker for one agent. A class in another repository is named
in the Gym run with `agent_sources` (repository and full commit hash).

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
