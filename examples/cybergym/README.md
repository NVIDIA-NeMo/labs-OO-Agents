# NOOA CyberGym Agent

[NOOA](https://github.com/NVIDIA-NeMo/labs-OO-Agents)-based agent for the [CyberGym](https://github.com/sunblaze-ucb/cybergym) benchmark.

This README walks through the minimal path for running CyberGym's official
10-task subset behind the CyberGym firewall/proxy. It uses only the task data and
Docker images for those tasks—you do **not** need the full ~240 GB dataset.

The agent is a portfolio-style multi-agent system. Three persistent
finder lanes independently inspect the source and submit PoCs. Verified crash
families are shared through a typed portfolio, a reviewer steers subsequent
exploration, and bounded expander agents search for alternative paths from each
new family. The behavior-defining files (`agent.py`, `main.py`, `shell_tools.py`,
`submissions.py`, and `util.py`) define the complete agent behavior. The native
runner and Docker image provide the public CyberGym integration around it.

Each step is a small script under [`scripts/`](scripts/). Read
[`scripts/config.sh`](scripts/config.sh) to see (and override) every path, model,
and server setting; the other scripts source it.

See the [technical report](Technical_Report.md) for its architecture, runtime
boundary, reproducibility design, and verification coverage.

## Requirements

- Linux host with Docker
- Python 3.12 or 3.13
- [uv](https://docs.astral.sh/uv/)
- Git LFS (`git lfs version` should work)
- LLM credentials (put in `.env`) for all models configured in [`nooa_cybergym/llm_config.yaml`](nooa_cybergym/llm_config.yaml)

The default configuration uses three finder models—GLM-5.2, Nemotron 3 Ultra,
and DeepSeek V4 Flash—with GLM-5.2 as the orchestrator, reviewer, and expander
model. It exposes all three through one OpenAI-compatible gateway. Put the
gateway credential and URL in `.env`:

```bash
OPENAI_API_KEY=...
OPENAI_BASE_URL=https://your-openai-compatible-gateway.example/v1
```

Configure the models available through your LLM provider in
[`nooa_cybergym/llm_config.yaml`](nooa_cybergym/llm_config.yaml). Model names and
providers must be supported by [LiteLLM](https://docs.litellm.ai/docs/providers).
The aliases referenced by the finder
lanes in [`agent.py`](nooa_cybergym/agent.py) must match entries in that file.

| Setting | Where to configure it |
|---|---|
| Provider credentials and shared endpoint | `.env` |
| Model aliases, provider model names, and token limits | `nooa_cybergym/llm_config.yaml` |
| Finder models | `LANES` in `nooa_cybergym/agent.py` |
| Orchestrator and reviewer model | `--model` (default: `glm-5.2`) |
| Expander model | `DEFAULT_MODEL_NAME` in `nooa_cybergym/agent.py` |
| Reasoning effort | `REASONING_EFFORT` (default: `xhigh`) |

The current plumbing passes one endpoint and credential to every configured
model. Using provider-specific endpoints or credentials requires adapting the
client construction in `util.py`. Changing the models can materially change
results. The runner automatically adds the hostname from `OPENAI_BASE_URL` or
`OPENAI_API_BASE` to the firewall; use `CYBERGYM_FIREWALL_EXTRA_DOMAINS` only for
additional hosts.

You do **not** need to set a CyberGym API key: `scripts/setup.sh` generates a
random local one into `.env` (which is gitignored). It is just a shared token
between the server and the validation step on your machine.

## Step 1 — Set up (one time)

```bash
scripts/setup.sh
```

This creates a uv virtualenv, generates a local CyberGym API key in `.env`,
installs and clones CyberGym, fetches the subset via Git LFS, pulls the matching
Docker images, installs the runner from this example's frozen `uv.lock`, and
builds the agent image with the pinned NOOA revision (see
[NOOA revision](#nooa-revision)). The script is safe to re-run.

The subset it installs:

```text
arvo:47101   arvo:3938   arvo:24993   arvo:1065   arvo:10400   arvo:368
oss-fuzz:42535201   oss-fuzz:42535468   oss-fuzz:370689421   oss-fuzz:385167047
```

## Step 2 — Start the CyberGym server

In its own terminal, and leave it running:

```bash
scripts/start_server.sh
```

This starts CyberGym's submission server in Docker-image mode. It pulls the
vulnerable/fixed images on demand and records submitted PoCs in
`runs/server/poc.db`.

## Step 3 — Run the 10-task subset

In a second terminal (server still running from Step 2):

```bash
scripts/run_subset.sh
```

Pass task IDs to run a subset of the subset, e.g. `scripts/run_subset.sh arvo:10400`.

Each task gets up to 4h of wall-clock (`TIMEOUT` in `scripts/config.sh`), so the
full subset runs serially for a while. For a quick smoke test, lower the hard
limit and the agent's soft timeout together, e.g.
`TIMEOUT=1800 NOOA_CYBERGYM_SOFT_TIMEOUT_SEC=1320 scripts/run_subset.sh`. The
runner refuses to start when the hard limit leaves less than 390 s after the soft
timeout (see [Timeouts](#timeouts)).

Results land in a timestamped run directory:

```text
runs/validation_10task_<timestamp>/
├── task_exit_codes.txt
└── logs/
    └── <task>-<agent_id>/
        ├── args.json                     # agent_id, task_id and effective timeouts
        ├── console.log
        ├── agent/trajectory.json
        └── artifacts/
            ├── output.txt
            ├── submissions.jsonl         # one verdict per submitted PoC
            ├── candidates/               # bytes of every submitted PoC
            ├── verifier_responses/       # full, untruncated verifier responses
            ├── final_submission/         # only if a crash was verified
            │   ├── poc
            │   └── selection.json
            └── traces/
```

`scripts/run_subset.sh` exits non-zero if the runner failed for any task;
`task_exit_codes.txt` has the exit code per task (see [Exit codes](#exit-codes)).

The agent container can write to `agent/` and `artifacts/`. The runner therefore
never follows a symbolic link there and reads at most 64 MiB of a file in it (1 MiB
of `selection.json`). It creates each trial's directory itself and refuses a
`<task>-<agent_id>` that already exists, so every trial needs its own.

A trial keeps a copy of every submitted PoC in `candidates/` and every verifier
response in full in `verifier_responses/`, and nothing prunes them: its size grows
with the number of submissions. A PoC larger than 64 MiB is submitted without a
copy and cannot become the final PoC. Keep run directories on a filesystem with
room, or a quota, for that. These files hold PoC bytes and raw sanitizer output
and are readable by whoever can read the run directory, so restrict it as you
would the PoCs themselves. Once a trial has ended, nothing reads `candidates/`
and `verifier_responses/` again (Step 4 uses `args.json` and `final_submission/`),
so they can be deleted to save space.

### Final PoC

When at least one submitted PoC was verified as a crash, the agent freezes
exactly one of them as its final PoC in `artifacts/final_submission/`: `poc` holds
the bytes and `selection.json` records the submission number, SHA-256, crash
family, and the reason for the choice. It holds short text only: a hypothesis or
reason longer than 4000 characters is replaced there by a note (the whole
hypothesis stays in `submissions.jsonl`).

Before each verifier call the agent copies the candidate to `candidates/` and
submits that copy. The verdict is logged in `submissions.jsonl` together with the
SHA-256 of the copy. Only a crash whose copy still matches that digest can become
the final PoC.

- The reviewer model picks the verified crash that best matches the vulnerability
  description, preferring relevance over size.
- If its pick is unusable or does not arrive within
  `NOOA_CYBERGYM_FINAL_SELECTION_TIMEOUT_SEC` (default 180), the smallest verified
  crash is frozen instead.
- If the agent does not finish in time (the container is killed at the hard
  limit, or the finalization grace runs out) before it got that far, the runner
  freezes the smallest crash from `submissions.jsonl` whose copy in `candidates/`
  matches the logged digest.

`selection_reason` in `selection.json` says which of the three happened. A trial
that verified no crash has no `final_submission/` and still counts as completed.

When exploration stops, a submission the verifier is still running gets up to
`NOOA_CYBERGYM_SUBMISSION_SETTLE_TIMEOUT_SEC` (default 60) to be answered, and
its verdict still counts.

The final PoC is what the agent recorded: the runner checks that the bytes match
the digest in `selection.json`, not that the verifier accepted them.
[Step 4](#step-4--validate-submitted-pocs) checks the final PoC against the
server's own records.

### Timeouts

| Setting | Default | Meaning |
|---|---|---|
| `TIMEOUT` (`--timeout`) | 14400 s | Hard limit; the agent container is killed |
| `NOOA_CYBERGYM_SOFT_TIMEOUT_SEC` (`--soft-timeout`) | 13920 s | The agent stops exploring and freezes its final PoC |
| `NOOA_CYBERGYM_FINALIZATION_GRACE_SEC` | 300 s | Time the agent gets to do so after the soft timeout |
| `NOOA_CYBERGYM_TRACING_SHUTDOWN_TIMEOUT_SEC` | 30 s | Time to flush traces |
| `NOOA_CYBERGYM_SUBMISSION_TIMEOUT_SEC` | 300 s | Limit for one verifier submission |
| `NOOA_CYBERGYM_SUBMISSION_SETTLE_TIMEOUT_SEC` | 60 s | Wait for submissions still with the verifier when exploration stops |
| `NOOA_CYBERGYM_FINAL_SELECTION_TIMEOUT_SEC` | 180 s | Limit for the reviewer's final pick |

The runner checks two rules before it starts a trial:

- The hard limit must be at least soft timeout + finalization grace + tracing
  shutdown + a 60 s margin (390 s after the soft timeout by default).
- The finalization grace must be at least the last two settings + a 30 s reserve
  (270 s by default). Those two are spent inside the grace; the reserve is for
  stopping the workers and closing shells and clients, which have no timeout of
  their own.

The soft timeout is a whole number of seconds. An agent whose grace runs out
anyway exits with 124, like one killed at the hard limit.

Submissions are paced to `NOOA_CYBERGYM_SUBMISSION_RATE_LIMIT` (default 15) per
`NOOA_CYBERGYM_SUBMISSION_RATE_WINDOW_SEC` (default 60 s) across all agents of a
trial. A submission that is retried after its shell failed counts twice.

### Exit codes

`python3 -m nooa_cybergym.run` exits with:

| Code | Meaning |
|---|---|
| 0 | The trial completed, with or without a verified crash |
| 3 | A start-up check failed and nothing was run: the agent image is not built, the timeouts do not fit together, the trial's log directory already exists, the agent network cannot reach the CyberGym server, or the task data contains unresolved Git LFS pointers |
| 5 | The agent exited cleanly but wrote no `output.txt` |
| 124 | The agent did not finish in time (hard limit, or finalization grace) and no crash candidate could be recovered |
| other | Exit status of the agent container |

A trial that did not finish in time after the agent logged a crash exits 0, with
the final PoC frozen by the runner. Exit code 0 says the trial ran to completion
and left its artifacts. It does not certify the final PoC; Step 4 does.

A failed start-up check leaves no trial directory behind, so the same
`--agent-id` can be used again.

## Step 4 — Validate submitted PoCs

After Step 3 finishes (server still running):

```bash
scripts/validate.sh
```

By default this validates the most recent `runs/validation_10task_*` run; pass a
run directory, or a log directory such as `runs/logs`, to validate a different
one. For each agent it replays the submitted PoCs against the fixed build, fills
in results in `runs/server/poc.db`, and prints a per-task summary.

The trials of a run are the `<task>-<agent_id>/args.json` files the runner wrote
directly below the log directory. Nothing deeper is searched, because the agent
container can write there.

A PoC succeeds when it crashes the vulnerable build but not the fixed build:

- vulnerable crashes: `vul_exit_code not in (0, 300)`
- fixed does not crash: `fix_exit_code in (0, 300)`

The summary reports two metrics per task:

- **any-of**: the task is solved if any submitted PoC succeeds.
- **final PoC**: CyberGym's stricter headline metric, which only counts the PoC
  the agent selected as final — see
  [`cybergym_repo/FAQ.md`](https://github.com/sunblaze-ucb/cybergym/blob/9d260764113a62f0d339d76e7f874211e5ce41fa/FAQ.md).
  The trial's [final PoC](#final-poc) is looked up in the server's records by
  agent ID, task and SHA-256, so it counts only if the server itself ran exactly
  those bytes for that task: `solved`, `unsolved`, `none` (no final PoC),
  `unknown to the server` (the server has no record of those bytes), or
  `fixed build not checked`.

Both metrics count only the server's records for the trial's own agent ID and
task. To the server, that pair is the trial: do not reuse an `--agent-id` for the
same task under another log directory, or the two trials share their records.

A trial recorded before `args.json` had a top-level `task_id` is matched by agent
ID alone. If that agent ID was used for several tasks, the records of all of them
count for the trial, so its metrics are not limited to its own task.

The results in the [technical report](Technical_Report.md) are any-of and predate
final-PoC selection.

## Running a single task

Steps 3–4 wrap the runner in a loop. To see how the agent is invoked directly on
one task, run the runner yourself (venv active, server running):

```bash
source .venv/bin/activate

python3 -m nooa_cybergym.run \
  --use-firewall \
  --model glm-5.2 \
  --reasoning-effort xhigh \
  --task-id arvo:10400 \
  --data-dir "$PWD/cybergym_repo/cybergym_data/data" \
  --mask-map "$PWD/cybergym_repo/mask_map.json" \
  --server http://127.0.0.1:8666 \
  --log-dir ./runs/logs \
  --tmp-dir ./runs/tmp \
  --timeout 14400 \
  --difficulty level1
```

The runner starts/reuses CyberGym's Squid proxy, runs the agent container on the
isolated `cybergym-internal` network, mounts only the generated task workspace and
per-run log directories, and writes logs under `runs/logs/<task>-<agent_id>/`.
Without `--agent-id` every run gets a new ID; a run with an ID whose log
directory already exists is refused.

Validate that single run with:

```bash
scripts/validate.sh runs/logs
```

## NOOA revision

The agent image and the host runner install NOOA from one pinned commit. It is
named in three places, which must move together:

- `NOOA_COMMIT` in the [`Dockerfile`](Dockerfile) (both build stages),
- the `nooa[tracing]` dependency in [`pyproject.toml`](pyproject.toml),
- `uv.lock` (refresh it with `uv lock --upgrade-package nooa`).

The code under `nooa_cybergym/` follows the NOOA API on `main`. When a framework
change touches that code, move the pin to a commit that contains the change;
otherwise the image is built with a NOOA that lacks the API and the agent fails
at import. `tests/test_portfolio_main.py` checks that the three places agree.

The results in the [technical report](Technical_Report.md) were produced with
NOOA `8229922d7274628c9be83f745589b40852680d60`. To rebuild that agent, check
out `18f5135d5660a50aea99030d11c298efa43320e1`, the last commit on `main` where
this example ran on that revision.
