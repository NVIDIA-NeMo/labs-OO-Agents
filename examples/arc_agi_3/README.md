# ARC-AGI-3 solving agent

A worked example of building a capable agent with **nooa**: a single agent that
plays [ARC-AGI-3](https://arcprize.org/arc-agi/3) interactive grid games —
discovering each game's hidden rules by experimenting, then solving every level.

It shows a realistic agent end-to-end:

- **One `nooa` agent** (`solver_agent.py`) whose generation methods *are* its
  capabilities — it reads the grid, forms hypotheses, writes reusable Python
  helpers (its "world model"), records what it learns, and submits action batches.
- **Two knowledge variants** you can compare head-to-head:
  - `memory` — the nooa long-term **memory** system (`self.memory.recall/remember/reflect`).
  - `mdfiles` — plain Markdown **knowledge files** the agent reads/writes.
- **In-process isolation** so the game it is solving cannot leak into its context
  (an `open()` jail + code restrictions + path redaction), plus an optional OS
  sandbox (`sandbox.py`).
- **A live TUI dashboard** (`viewer.py`) with per-game cost, tokens, reasoning,
  tool-call, REPL, round and RHAE-score panels.

## How it fits together

```
run_multi.py ──┬─ run_solver.py ── launcher.py ── solver_agent.py   (the nooa agent)
   (fleet)     │        │                              ▲  │
               │        └── harness.py ── arc_agi_3/ ──┘  │  ipc/states.jsonl  (harness → agent)
               │            (the game side)               ▼  ipc/actions.jsonl (agent → harness)
               └─ viewer.py (live dashboard)  ·  scorecard_broker.py (competition scorecard)
```

The **agent** and the **environment harness** run as separate processes that talk
only through two append-only files (`ipc/states.jsonl`, `ipc/actions.jsonl`) — so
the agent never imports or sees the game's code. The harness drives the game
through `arc_agi_3/`, a small vendored wrapper over the public ARC-AGI-3 SDK.

## Install

From a checkout of this repository:

```bash
uv sync --extra arc
```

The `arc` extra pulls the public **ARC-AGI-3 SDK** (`arc-agi`, `arcengine`) plus
`pillow` (visual grid input) and `rich` (the viewer). Everything runs
in this one environment — there is no second venv.

## Configure

The agent talks to any **OpenAI-compatible LLM gateway**. Put your settings in a
`.env` file at the repo root (or export them):

```bash
# LLM (required)
ARC_LLM_MODEL=openai/your-model            # an OpenAI/Anthropic model on your gateway
ARC_LLM_BASE_URL=https://your-gateway/v1
ARC_LLM_API_KEY=sk-...

# Embeddings — required only for the `memory` variant
MEM_EMBED_MODEL=openai/your-embedding-model
MEM_EMBED_BASE_URL=https://your-gateway/v1
MEM_EMBED_API_KEY=sk-...
MEM_EMBED_DIMS=1024

# ARC-AGI-3 backend key — from https://arcprize.org
# Needed to DOWNLOAD games for offline play (one time) and to play competition mode.
ARC_API_KEY=...
```

Notes:
- `ARC_LLM_MODEL` is passed to the gateway with an `openai/` provider prefix; set
  `ARC_LLM_USE_RESPONSES=1` if your gateway needs the OpenAI *Responses* API for a
  given model (auto-on for `gpt-5.5`).
- Offline mode replays games from a local `environment_files/` directory. The SDK
  **downloads** them on first use with your `ARC_API_KEY` (the games are ARC
  Prize's, fetched per user — they are not shipped with this example).

## Run

CodeAct cells run in process. The legacy per-cell OS backend is removed:
`--sandbox-cells`, `--sandbox-workspace`, `--sandbox-mem-mb`, `--sandbox-cpu-s`,
`--sandbox-require`, all `ARC_SANDBOX_*` environment inputs, and run_multi's
`sandbox:` YAML block now fail with migration errors (even disabled/null inputs).
Remove these settings only after migrating isolation. Cells no longer have hard
per-cell deadlines or Landlock/seccomp/rlimit protection; `cell_timeout` is
cooperative and cannot stop synchronous blocking code. The existing whole-agent
`--sandbox` modes, default `drop`, uid guards and container isolation remain.
See [migration details](../../docs/codeact-sandbox-removal.md).

Under `--sandbox drop` (start as root, needs `setpriv`) the agent runs as a per-run
unprivileged uid, with gid equal to the uid. By default each run derives the id
from a hash of its run name, in the range 40000-59999. Ids that a host account or
group already uses (local or from a directory service) are skipped: the next free
id in the range is taken, and the run stops with an error if none is free. Move
the range with `--agent-uid-base` and `--agent-uid-count` (in `run_multi.py`
configs: `agent_uid_base` and `agent_uid_count`), or set one id with
`--agent-uid` (1 to 4294967294); an explicit id that belongs to an account is used
anyway, with a warning. Ids are not reserved between runs: two runs whose run names
hash to the same id (or to neighbouring ids next to taken ones) can still get the
same id. The lookup sees only the accounts visible to the name service of the
process that runs `run_solver.py`: in a container, those are the container's
accounts, not the host's, and when the directory service cannot be reached, an id
reads as free.

### Offline — a single game

```bash
python examples/arc_agi_3/run_solver.py \
    --game ls20 --variant memory --operation-mode offline \
    --model openai/your-model --reasoning-effort high --max-env-steps 200
```

This opens a tmux session with the live agent (attach with `tmux attach -t <name>`),
runs the game to completion, and writes results under `results/arc_agi_3/`.

### Offline — a fleet (both configs)

```bash
python examples/arc_agi_3/run_multi.py --config examples/arc_agi_3/configs/offline.yaml
```

Runs several games × variants in parallel with the live dashboard (add `--no-tui`
for headless). `configs/offline.yaml` runs both `memory` and `mdfiles` variants on
a handful of games.

### Competition

```bash
python examples/arc_agi_3/run_multi.py --config examples/arc_agi_3/configs/competition.yaml
```

Competition mode plays live against `three.arcprize.org` and needs `ARC_API_KEY`.
All games in a fleet share **one scorecard** (`scorecard_broker.py` mints it and
propagates the session so the whole run is one leaderboard entry). Per-game tmux
sessions live on a private socket so they don't clutter `tmux ls`.

## Where results appear

Each run creates a container directory:

```
results/arc_agi_3/nemo_solver/<timestamp>_<config-name>/
├── manifest.json          # run metadata (model, parallelism, scorecard id, …)
├── status.json            # live per-game status (the viewer reads this)
├── summary.json           # per-game results and run totals (written at the end)
├── scorecard.json         # competition scorecard summary (written at the end)
└── <game>/<variant>/<ts>_<game>_<variant>/
    ├── gameplay.json       # steps, levels completed, outcome
    ├── ipc/                # states.jsonl / actions.jsonl (the agent↔harness channel)
    ├── agent_logs/…/events.jsonl   # llm_call / repl_execute / round / RHAE events
    ├── agent_logs/llm_usage.json   # LLM calls and tokens of this game's agent process
    ├── team_nemo/shared/   # the agent's workspace: helpers/, knowledge/, memory.sqlite
    └── traces/             # JSONL traces
```

### `summary.json`

`run_multi` writes `summary.json` when the fleet ends. `results` has one row per
game × variant, and `aggregate` has the run totals.

A *turn* is one harness turn: one batch of game actions played for the agent, or
one reminder the harness sends when the agent stays silent (see
`--nudge-after` and `--agent-turn-timeout`). Reminders and the default action
the harness forces after a long silence therefore add to `turns`: they lower
`llm_calls_per_turn` and raise `avg_turns_per_game`. A *step* is one game
action. Under a fixed time or token budget, the score depends on how many turns
and steps the agent gets and on what each one costs, so the summary reports the
LLM work per turn and per step.

Per-game fields:

| Field | Meaning |
|---|---|
| `levels`, `steps`, `outcome`, `wall_time`, `rhae_game_pct` | levels completed, game actions, termination reason, seconds, RHAE % |
| `turns` | harness turns (from `result.json`, also for runs made before this field was summarized; from the last game state for a game stopped before its result) |
| `llm_calls` | LLM responses the client returned to the game's agent process |
| `llm_calls_without_usage` | responses that reported none of the four token fields (see below) |
| `prompt_tokens`, `cached_prompt_tokens`, `completion_tokens`, `reasoning_tokens` | token sums as the provider reports them |
| `llm_calls_per_turn`, `llm_calls_per_step`, `completion_tokens_per_step` | ratios of the fields above |

`aggregate` keeps `total_games`, `completed`, `total_levels_completed`,
`avg_steps_per_game`, `avg_wall_time_per_game` and `avg_rhae_pct` (over the games
that have a step count). It adds `total_turns`, `total_steps`, `total_llm_calls`,
`total_llm_calls_without_usage`, `total_prompt_tokens`,
`total_cached_prompt_tokens`, `total_completion_tokens` and
`total_reasoning_tokens`, each summed over every game that reports the field
(also a game stopped before its first step), `avg_turns_per_game`, and the three
ratios, computed from the totals of the games that report both numbers.

The calls and tokens come from `agent_logs/llm_usage.json`, which the launcher
rewrites after each LLM response (`llm_usage.py`) with a temporary file and an
atomic rename. It needs no trace collector, and it also counts the calls of a
game that the fleet stops early. The file holds the totals as of the last write
that succeeded: if writes fail (a full disk), the totals stay in memory for the
next write, and calls after the last successful write are lost when the game
ends. A failed write never fails the LLM call. `run_solver` prints the same
per-game figures after its `[run] finished` line. When `run_multi` cannot read
the file or finds it gone (at game end `run_solver` copies `agent_logs` back),
it keeps the totals it read before. A malformed file (not a regular file of
at most 64 KiB holding a JSON object of integer counts from 0 to below 2**63)
makes the game's LLM figures `null`; the other games are summarized as usual.
A symbolic link at the usage path is not followed and counts as malformed.
A `turns` or `steps` value that is not such a count is taken as unknown.

- A value is `null` when it is not known: a token field the provider does not
  report (many do not report cached or reasoning tokens), a run without
  `llm_usage.json` (older runs still have `steps`, `total_steps` and, from
  `result.json`, `turns`), or a ratio whose denominator is 0.
- Each token field is checked on its own: it counts when the provider's usage
  has it. On the chat completions route, LiteLLM writes 0 for a prompt or
  completion count that the provider did not send, so after the client
  returns, a real 0 there cannot be told from a missing count. On that route a
  prompt or completion count of 0 is taken as not reported (`null`); a reply
  with none of the four fields counts in `llm_calls_without_usage`. The cost:
  a real 0 (for example a filtered reply that generated nothing) is dropped
  too, and a game whose only completion counts were such zeros leaves the
  run's pooled `completion_tokens_per_step` together with its steps. The Responses API route keeps a
  missing count missing, so its zeros are kept, and so are cached and reasoning
  zeros.
- A request that fails is not counted. A reply that the client retries by
  itself (for example an empty reply with `retry_on_empty_content`) is not
  counted either: only the final reply of that call counts, so the figures can
  be lower than the provider's own count.

Watch a run live (also launched automatically by `run_multi`):

```bash
python examples/arc_agi_3/viewer.py results/arc_agi_3/nemo_solver/<container>
```

The dashboard shows, per game: state, level/step, wall time, **`$` cost**, LLM call
count and tokens, **reasoning** tokens, **tool-call**/REPL counts, rounds, and
**RHAE** score bounds (lower/upper) with per-level detail — plus an aggregate header
and totals.

## The two configs

| Config | Mode | Variants | Notes |
|---|---|---|---|
| `configs/offline.yaml` | offline | `memory` + `mdfiles` | a few games, `parallel: 4` — good for local comparison |
| `configs/competition.yaml` | competition | `memory` | all 25 games, `parallel: 25`, one shared scorecard |

Both feed the grid to the model **visually** (`visual: additive` — the settled
grid is rendered as a color PNG alongside the hex grid each turn), use an effort
ladder (`reasoning_effort: xhigh`, downshifting to `medium` after 600 s in a
turn), and never deliberately terminate a game — the harness force-advances a
default action after prolonged agent silence.

## Layout

| File | Role |
|---|---|
| `solver_agent.py` | the nooa agent (generation methods, world-model helpers, isolation) |
| `launcher.py` | wires the agent into the runtime + memory skill, starts the session |
| `harness.py` | the game side of the IPC loop (drives `arc_agi_3/`) |
| `arc_agi_3/` | vendored wrapper over the public ARC-AGI-3 SDK (`environment`, `rhae`, …) |
| `run_solver.py` / `run_multi.py` | single-game / fleet orchestration |
| `llm_usage.py` | per-game LLM call and token counter (`agent_logs/llm_usage.json`) |
| `viewer.py` | live TUI dashboard |
| `scorecard_broker.py` | competition shared-scorecard broker |
| `sandbox.py` | optional OS sandbox for the agent process |
| `skills/grid-game-solver/SKILL.md` | the agent's guiding skill |
| `configs/` | the two run configs |
