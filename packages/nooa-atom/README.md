# nooa-atom

`nooa-atom` is NOOA Atom: an interactive agent, served over ACP with
`nooa atom`, and the Session layer it runs on.

The Session layer serves any NOOA interactive agent: a `Session`
that owns one agent and its turn loop, a `SessionRegistry` that keeps the tree
of sessions (a root and the children it delegates to), the agent-side port
(`self.session`) through which an agent creates and talks to children, and a
headless in-process host (`open_tree`). The Atom agent runs on that layer:
`nooa_atom.agent:AtomAgent` is the agent spec a host passes in
`SessionOptions.agent_spec`.

## Opt-in benchmark runtime profile

Normal Atom installs do not install the benchmark library bundle. The explicit
`nooa-atom[benchmark]` extra includes the native benchmark worker, the pinned
libraries selected from observed import attempts, and optional native OTLP/HTTP
exporter support. It does not preload modules, add aliases to generated code,
relax execution restrictions, or enable live telemetry.

From this workspace, install the locked profile with:

```bash
uv sync --locked --package nooa-atom --extra benchmark --no-dev
```

Prebuilt-runtime builders can export its version constraints without development
or local workspace requirements:

```bash
uv export --locked --package nooa-atom --extra benchmark --no-dev \
  --no-emit-workspace --no-hashes --output-file runtime-constraints.txt
```

Constraints alone do not activate optional dependencies: the builder must also
request `nooa-atom[benchmark]`. Install the co-built workspace packages together.
For evaluated runtimes, verify binary artifacts, interpreter/ABI compatibility
and installed versions on every target; successful lock resolution is not an
import or platform check. The planned paired TB profile uses ATIF and JSONL
exports with live OTLP explicitly disabled. Exporter package presence is not
proof of activation or delivery.

## The Atom agent, its role and resuming sessions

`nooa atom` with no `--agent` serves `nooa_atom.agent:AtomAgent` (also
spelled `nooa_atom.agent.agent:AtomAgent`). Commands and child agents are
its `self.jobs` work (`Shell`, `Subagent`), and files are `self.files`. It
builds on a private base, `nooa_atom.agent.base.AtomAgentBase`, which holds
the session plumbing and is not offered as an agent. `--agent` picks the
class for *new* sessions only; a loaded session uses the agent spec it
recorded.

A session an earlier Atom saved resumes as this agent in place: the same
session id, history, todos, `self.v` and skill-private vars (such as the
mesh identity in `_mesh_vars`). Earlier Atoms recorded the spec
`nooa_atom.agent:AtomAgent` (or a legacy spelling); the spike's
`nooa_atom.agent.unified:UnifiedAtomAgent` loads it too. Custom and file
specs load as they are. On restore the agent sets its own context blocks
again (`python_cell_tools`, `status`, `role`...; the old `queues` block goes)
and keeps any other block. A job that was running when the session stopped
is reported once as a `failed` `JobEvent` ("lost: ...") and is not
relaunched. Child sessions from before the restart are not adopted as jobs
and are not reported; their saved sessions stay on disk.

The agent has one turn method, `handle`. The host picks the agent's role
with `SessionOptions.turn_method`, which the session records, so a resumed
session keeps its role (`nooa_atom.agent.roles`):

| `turn_method` | Role | Enforced at the end of a turn |
| --- | --- | --- |
| `handle` (default) | interactive | `Waiting` only on work that will deliver |
| `handle_batch` | unattended | no `NeedInput`; `Done` has a result; no running work at `Done` |
| `handle_orchestrate` | orchestrator (unattended; subagents do the work) | as unattended |
| `handle_work` (every child session) | child | `Done` has a `TaskResult`; a one-shot child may not ask; no running work at `Done` |

The agent factory turns that selection into the agent's `policy` and its
`instructions`. The instructions are one static `role` block in the prompt
prefix, and empty instructions add no block. Code that builds the agent
itself can pass `AtomAgent(policy=..., instructions=...)`. Whatever the
`turn_method`, the session calls `handle` (`AtomAgent.turn_entry`); an
agent without `turn_entry` still runs the method its `turn_method` names.

Hosts and benchmarks select the role with that same field, so no other
flag is needed:

- `nooa atom` and Pool: new sessions are interactive (`handle`); children
  are `handle_work`.
- `run_task` / `nooa-bench run` / the Harbor `atom` agent type:
  unattended (`handle_batch`, the default), or the orchestrator with
  `--turn-method handle_orchestrate` (`options.turn_method`).

Benchmark runs pinned to the frozen spike commits (b612e2d46 and the 7f9…
pin) measure the code at those commits: the earlier `AtomAgent` with its
four turn methods, and the spike agent selected by its spike spec. They are
not repinned. Runs from this branch measure today's `AtomAgent` with one
`handle` and the role table above.

Atom reads its settings from the `atom` section of `settings.yaml` (user and
workspace `.nooa/`). `nooa-acp` reads `coding`; the first time
Atom reads a settings file that has `coding` and no `atom`, it adds an `atom`
copy, and the two sections change independently from then on.

Settings layers, lowest priority first: the user's
`~/.config/nooa/settings.yaml`, the workspace's `.nooa/settings.yaml`, then
the files `NEMO_OO_SETTINGS` names. A higher layer overrides a value of a
lower one, and `null` deletes it.

Status: pre-release. The package is part of the workspace but is not published
yet, and its API may change until the hosts switch over to it. The ACP
adapter and the benchmark host move onto it in later changes.

Sessions are stored per workspace, in `<workspace>/.nooa/sessions`
(`sessions_root(workspace)`), where the `nooa-acp` server keeps
its own; sessions it wrote are listed and load, with their saved agent
state when it can be restored. `NOOA_SESSIONS_DIR`, or an explicit
`SessionOptions.sessions_dir` / `--sessions-dir`, names one shared directory
for all workspaces instead. A `SessionRegistry` serves one such directory;
a subagent's session goes in its root's.

`run_task(options, task)` runs one task unattended in a new tree: the root
runs unattended turns (`turn_method="handle_batch"`) until the agent returns
`Done`, follows a turn that ends `Waiting` to the next one, and stops at
`max_turns` or `timeout`. With `options.turn_method="handle_orchestrate"`
the root is an orchestrator instead: it plans the task, hands the work to
child sessions, verifies their results and does not edit files itself.
Its children are `handle_work` sessions (`Subagent` work). For the Atom
agent these values select a role, and every turn runs `handle` (see above).
`nooa-bench run --turn-method handle_orchestrate` picks it from the command
line.
It returns a `TaskRun` with the final `Done` and its `TaskResult`, the
reason it stopped otherwise, the turn count, the usage and the root agent's
events. `nooa-bench run` and the benchmark runner's `atom` agent type use
it, through `nooa_atom.bench_agent.AtomBenchAgent`, which this package
registers in nooa-bench's `nooa_bench.agents` entry-point group (nooa-bench
does not depend on nooa-atom).

A host never holds a session's agent (`Session._agent` is private). It
submits items (`submit`, `prompt`, `steer`, `withdraw`, `cancel`) and reads
and changes the session through data: `info`, `transcript()`, `channels()`,
`model_info()`, `set_model()`, `set_reasoning()`, `set_mode()`,
`commands()` and `invoke_command()`, `plan()` (the agent's plan entries,
such as the Atom agent's todos), and, before the first turn,
`prepare_tools()` and `register_tools()`. `subscribe()` delivers every
change as a pydantic update, in order: turns, items, title, mode, model,
reasoning level, commands, usage, children, close, and each of the agent's
own events (`AgentEventUpdate`). The ACP adapter uses only these; a test
checks that the `nooa_atom.acp` package reads no `agent` attribute.

Over ACP, a `session/prompt` sent during a turn is queued, not steered.
`_nooa/session/inject` queues or steers a message without a prompt request,
and `_nooa/session/revoke_inject` takes one back; see `docs/acp-router.md`
("Messages during a turn") and the ACP RFD for message injection
(agent-client-protocol PR #1261). Pool sends what the person types during a
turn with its own request, `_poolside/session_steer`, which the server
advertises. The message is queued for the next turn, not steered, until the
Pool team says which of the two the request means. The open prompt stays open
until those messages are handled; Stop withdraws the ones no turn took and
lists them.

### ACP activity verbosity

Use `/verbosity silent`, `/verbosity concise`, or `/verbosity verbose` to control
activity sent to the ACP GUI. Enter `/verbosity` with no argument to open a
three-choice **Verbosity** form in Pool (or another ACP client supporting forms).
The form and its answer are handled entirely in ACP, without an agent turn.
Dismissing it leaves the setting unchanged; clients without forms receive the
current level and text-command usage instead.

The adapter also advertises a **Verbosity** select option through
`session/set_config_option` (`configId: "verbosity"`), the protocol used by Pool's
`/mode` picker. Whether arbitrary config options appear in the client's UI is
client-dependent; `/verbosity` explicitly requests a form rather than relying
on that UI. All input paths share the same setting. Changes are saved as
`atom.verbosity` in the workspace's `.nooa/settings.yaml`, preserving other
settings. New sessions and newly loaded attachments use that saved preference;
already-open sibling sessions keep their current level.

```yaml
atom:
  verbosity: concise
```

You can also set a user default in `~/.config/nooa/settings.yaml`. Normal settings
precedence applies: user, workspace, then `NEMO_OO_SETTINGS` overrides. Saves go
to workspace scope, not to user or environment-override files. An environment
override can therefore take precedence again on the next attachment. Without a
configured value (or with an invalid value), verbosity defaults to `verbose`.
This is ACP-only presentation state: it does not change agent/model behavior,
reasoning effort, or stored agent events.

| Level | Python cells | Bash and diffs | Summarization and returned turn results |
| --- | --- | --- | --- |
| `verbose` (default) | Full source and output cards | Full activity cards | Full summary and result details |
| `concise` (experiment) | One rolling full Python tool card per agent/helper turn | Hidden | Same thought output, shortened to one status line each |
| `silent` | Hidden | Hidden | Hidden |

Concise uses a rolling **full Python tool card** for the parent and a separate
card for each helper, including grandchildren. Each agent's first cell opens
its card; subsequent cells replace only that card's title, source, output and
status. Helper cards show the name and a short session ID, for example
`python [reviewer · abcdef12]: …`, so helpers with the same name remain
recognizable. Delayed results from superseded cells cannot replace newer
activity from that agent, and concurrent helpers never overwrite each other.

Each display slot resets on its own agent's turn boundaries. Parent completion
or cancellation does not end a still-running helper's card; helper completion,
cancellation or closure affects only that helper. A verbosity change or bridge
shutdown finalizes all relevant cards. Completed turns leave their last card in
the GUI; a new turn gets a fresh card. Bash and diffs are still hidden. Summarization and
turn-result notices keep their thought output type with one status line. This
experiment is isolated in a separate commit for easy reversion to title-only
per-cell concise cards. ACP presentations are not added to the agent's history.

Model reasoning is only forwarded in `verbose`. Normal agent messages, final
answers, questions/forms, command confirmations, cancellation notices, plans,
and protocol metadata remain visible at every level. Setup/synthetic Python
cells and truncation without a summary do not produce activity lines. Changing
levels finalizes any already-visible open cards (including mirrored child
cards); subsequent activity uses the new level.

A question the agent asks (`NeedInput`) is never a dialog: the bridge sends
its question (and reason) as the agent's message, the prompt ends with
`end_turn`, and the person's next prompt answers it as plain text.

`/verbosity` with no argument is the adapter's own picker and never reaches the
agent. When the client is Pool (`clientInfo.name` is `pool`) it is Pool's
`_poolside/elicitation` form with one required string `verbosity` field whose
`oneOf` lists the three levels (`{const, title}` entries; Pool declines
non-string inputs). Other clients that advertise `elicitation.form` get a
standard `elicitation/create` form with an `enum` of the levels. Declining or
dismissing keeps the level; without a form, or with an answer that is not a
level, the adapter shows `Usage: /verbosity silent|concise|verbose`. If Pool
fails the request, the picker falls back to that text for the rest of the
connection. Stop cancels an open picker.

### Capturing ACP sessions with NeMo Relay

With `NEMO_RELAY_PLUGIN_CONFIG_PATH` naming a NeMo Relay `plugins.toml` (the
variable the `nemo-relay` CLI reads), `nooa atom` holds Relay's plugin host
while it serves and sends each ACP session's turns through NOOA's Relay
middleware (`nooa[nemo-relay]`). Each turn is one trace, as each run is in
Relay's own integrations: an `invoke_agent atom` span from the turn's start
until it settles, over a `chat` span (with the model's output and usage) for
each model call and an `execute_tool execute_python` span for each cell; a
session's turns share its `session_id`. Each turn of a child that a traced turn
delegates to is an `invoke_agent atom` span inside the caller's turn running
then; a child that ACP loads directly is traced on its own. Every event carries
`session_id`, `agent_kind: "atom"` and the flat JSON object in
`NEMO_RELAY_SESSION_METADATA`, which cannot override those two; its keys are
dot-separated segments of ASCII letters, digits, `_` or `-`, as Relay requires,
or the server does not start. A delegated child's events also carry its own id
as `subagent_session_id`. A turn still running when the server stops (end of
input or SIGTERM) is closed and exported then; a host that kills the server
with SIGKILL loses that turn. Unset, neither Relay nor
`nooa_atom/session/relay.py` is imported.

## Configurable limits (`AtomLimits`)

nooa-atom's limits on text the model reads are fields of
`nooa_atom.limits.AtomLimits`. Set them with `configs=[AtomLimits(...)]` on the
agent class, the instance or one method (`@strategy(..., configs=[...])`), and
read the one in force with `nooa.config.effective(AtomLimits)`. Precedence and
the core `TruncationConfig` fields are in
[Prompts and context](../../docs/concepts/prompts-and-context.md#output-limits-truncationconfig-and-package-config-models).

| Field | Default | Bounds |
|---|---|---|
| `max_job_tail` | 20,000 | the end of each stream on a background job's done update |
| `instructions_file_chars` | 100,000 | one repository instruction file (`AGENTS.md`) |
| `instructions_total_chars` | 200,000 | the whole `repository_instructions` block |
| `deadline_command_chars` | 80 | the Shell command quoted in a cell deadline's note when it stops that command |
| `acp_value_chars` | 10,000 | a cell's `Out[n]` value on an ACP Python tool card, as a whole (kept characters; a cut value adds one omission line) |

## Todo lookup and cell inspection

`self.todo.get(id_or_title)` looks up an exact ID or a unique exact current title;
IDs win. Ambiguous titles require an ID. There is no trimming or fuzzy lookup, and
both open and done items participate. Use an existing Todo directly, or pass it to
`activate`, `complete` or `delete`; those mutators also accept IDs/unique titles.

`doc(obj)` returns an API-documentation string: use `print(doc(obj))` to display it.
Runtime `pprint(obj, max_length=..., max_string=..., max_depth=...)` prints and returns
`None`; these bounds mean elements **per container**, string characters, and nesting
depth, respectively. `None` means unlimited for that bound. Both helpers' actual
signatures are in `python_cell_tools`; full help remains available via `print(doc(doc))`
and `print(doc(pprint))` without injecting full internal documentation into each turn.

## Managed Shell completion and progress

By default Shell command output is **completion-only**, for roots and children
alike: no output previews or early `item` notifications, whether awaited,
iterated, or left running with `Waiting`.

```python
sh = Shell()
result = await self.jobs.launch(sh.run("pwd"), name="pwd")
print(result.stdout)
job = self.jobs.launch(sh.run("make"), name="build", progress=Throttle(seconds=5))
job.set_progress(None)  # quiet again; the final CommandResult still arrives
```

`progress=Throttle(items=None, seconds=1.0, max_bytes=8192)` opts a managed
Shell job into `ShellProgress(stdout, stderr, omitted, batches)` items. Per
stream, a batch goes out when `items` lines are pending, the oldest pending
output has waited `seconds`, or `max_bytes` (at most 64 KiB, never split inside
a UTF-8 code point) are pending: batching, not a rate limit. At most one
progress notification per job is unread at a time; later batches merge into it
(head and tail kept, `omitted` counts the bytes left out, `progress_dropped` the
batches cut). An `async for` reader gets each batch. The terminal outcome is
never delayed and supersedes unread or pending progress (no terminal flush: the
`CommandResult` has the tail). `await job` stays completion-only. Other work
accepts `progress=` but has no output to batch.

`job.progress` is the effective policy; `job.set_progress(policy)` changes it
at once (pending output flushes once under the old policy; `None` stops future
progress; the same policy is a no-op; an invalid one raises and changes nothing;
it returns `False` once the job finished). On a launched `Shell()` resource the
policy is the default for future requests only; each request (`sh#3`) has its
own buffer, timer and policy (`self.jobs.get("sh#3").set_progress(...)`). The
`status` block shows a job's policy and nonzero buffered/omitted counts, never
output.

Alternatively, launch a command and return `Waiting(on=["build"])` to receive
its terminal `JobEvent` in a later turn. Without `progress`, iterating a Shell
command job yields no output items; obtain its `CommandResult` with `await job`. Generic WorkManager
iterator values, explicit `emit` values, and child messages are unaffected.
Cancelling a final-result wait does not cancel the job; owner cancellation does
stop the command. Timeout returns a `CommandResult` with return code 124 and
`timed_out=True`.

A cell's printed stdout over 50,000 characters (stderr over 2,000) keeps its
head and tail around one `[... N chars omitted; full output: <path>]` line; the
whole output is in the session's overflow folder until the session closes (the
folder keeps the newest files, so an older path may be gone). When no file could
be kept the line ends `full output not kept]`, followed by a hint to write large
output to a file and read it with `self.files.read(path)`. A cell error over
10,000 characters is cut the same way, with `full output not kept]`.

Final `stdout` and `stderr` summaries are whole up to 1 MiB per stream, otherwise
head (256 KiB) and tail (768 KiB) around a `[... N bytes omitted; full output: <path>]`
marker. Whenever a summary is cut,
`stdout_path` and `stderr_path` name capture files, for managed jobs and direct
`await sh.run(...)` calls alike; short output keeps no file. Each file holds at
most the Shell's `max_output` bytes per stream (64 MiB by default); the marker
reports capture-limit truncation. Retention: the files live in a `nooa.overflow`
`OverflowDir` that keeps at most 20 files, deleting the oldest closed ones when it
needs room (so an earlier result's path may be gone: opening it raises
`FileNotFoundError`). In an Atom session there is one folder per agent, shared by
its Shells, its jobs' commands and its cell output; its files outlive closed or
dropped Shells and jobs, and go when the session closes. Without an agent each
Shell has its own folder, removed when the Shell closes (`aclose`, `async with`
exit). Files are otherwise deleted only at interpreter exit, never by garbage
collection. This does not provide a PTY or live-input API.

A Shell's bash finds the `rg` that nooa-atom installs (`ripgrep-bin`) even in an
image without ripgrep: a folder holding only `rg` goes at the end of its `PATH`,
so the image's own `rg`, `python` and other tools still come first.

## Python session namespace and optional Done reflection

Atom always retains coherent Python globals across its live session's `handle`
turns, including `Done`, `Waiting` and `NeedInput`. Ordinary ACP/CLI and benchmark
entrypoints use this behavior without an opt-in. There is no namespace-mode option;
`experimental_namespace` is rejected. Legacy comparisons use a separate control
commit, not a runtime switch. A generic non-Atom agent retains its own execution
strategy and does not gain Atom's namespace behavior.

The owned namespaces are in-process only. Helpers see subsequent global rebindings;
definitions/defaults/decorators execute once, and intentional library caches retain
their normal semantics. Each root/child session owns separate state. Agent methods
other than `handle` start each call with a fresh namespace. Reserved runtime
names and call inputs cannot be overwritten; background/nested/stale completion
capabilities cannot complete a different foreground call.

Live Python values are **not snapshots**. Restart loses them and emits a notice;
use serializable `self.v` values for durable facts. `del` removes a binding, not a
job/resource: close or cancel owned work explicitly. There is no TTL or automatic
expiry, and shared globals are not transactional. Managed jobs own bounded
stdout/stderr/media in `job.output` / `JobEvent.output`; descendants write to the
originating open capture scope, and late output is dropped rather than entering a
later cell. This is not a memory-growth or sandbox-parity guarantee.

`experimental_done_reflection=True` separately enables bounded post-delivery
maintenance after an accepted `Done`. The default admission gate requires **both**
50 settled foreground `handle` turns and 3600 monotonic seconds since session start
or the last admitted reflection. `experimental_reflection_min_turns` and
`experimental_reflection_min_seconds` configure those thresholds. Restart resets the
gate; cells, nested methods and maintenance are not extra turns. Admission consumes
the window even on timeout, error or no-op. The already-delivered result is unchanged.
Reflection may summarize only captured completed evidence, preserve archival
originals, update its own notes block, and conservatively propose obsolete primitive
bindings for deletion. It is not an automatic background expiry service.

## Preloading libraries into python_cell

A host can give `python_cell` extra libraries without an `AtomAgent` subclass.
The names are bound in each root and child session's `python_cell` and listed in
the "Already in scope" block like the module's own imports. Other generated
methods a subclass adds with its own strategy do not get them:

```python
AtomAgent(preload=["import numpy as np", "from pxr import Usd, UsdGeom"])
AtomAgent(preload={"np": "numpy", "Usd": "pxr.Usd"})  # cell name: dotted path
```

Hosts that build sessions from settings pass the same value as `atom.preload`
in `settings.yaml`, `SessionOptions(preload=...)` (children inherit it, and it
wins over the workspace setting) or `AtomHarness(preload=...)` for Gym. An
untrusted workspace's own settings file cannot set it; user settings still can. Only plain
`import` and `from ... import` statements are accepted. The imports run before the
first cell. An entry that fails to import is skipped with a warning and counted in
`harness.atom.preload_failure.count`; the session still starts. Blocked modules
(`subprocess` by default) stay blocked. A cell may rebind a preloaded name, and the
block then stops listing it.

## Reflection

Now and then a root session asks its agent to tidy up: an ordinary message on
the agent's `system_messages` queue (source `reflection`) that the agent
handles in a normal turn. It is independent of `experimental_done_reflection`.
The `nemo.reflection` skill (`nooa_atom.skills.reflection`) owns it. After a
turn ends with `Done` or `Waiting`, a reflection is due once both
`min_cells` code cells ran and `min_minutes` minutes passed since the last
one. Counting starts again after the turn that answers a reflection, and a
due reflection waits while a prompt is still waiting on work. The message reports the agent's state: the
context fill, the retained Python variables, the open todos and `self.v`.
`/reflection` shows the state, `/reflection on|off` turns it on or off (and
clears a `SessionOptions(reflection=...)` override), `/reflection config
[BLOCK on|off]` lists or switches the blocks (`rename`, `compact`,
`variables`, `todo`, `vars`). Changes are saved in `.nooa/settings.yaml`:

```yaml
atom:
  reflection:
    enabled: null          # null: on for ACP hosts, off elsewhere (Gym, nooa-bench)
    min_cells: 50          # code cells since the last reflection
    min_minutes: 60        # minutes since the last reflection; both must pass
    blocks: {}             # name: false switches a block off
```

### Native Gym benchmark policy (separate prerequisite)

`nooa_atom.gym:AtomHarness` runs through `nooa_bench.gym_worker`. This native adapter
requires these explicit `agent_kwargs`; omitted or incompatible values fail closed:

```json
{
  "benchmark_policy": "no_reflection_no_titles_v1",
  "experimental_done_reflection": false,
  "benchmark_allow_session_titles": false
}
```

The namespace is always `session`, matching normal Atom sessions. Older experiment
configs must remove `experimental_namespace`; they cannot select a legacy arm on
this code. Frozen comparison runs remain tied to their original commits/configs.
The worker owns `benchmark_policy_path` as an
output-file sibling (`<output>.atom-policy.json`); do not supply a redirect through
`agent_kwargs`. Direct harness construction must provide its fresh receipt path.
The episode's `runtime` links that receipt by filename/run ID/phase/verdict. Root and
child readiness, effective configuration, invocation attribution, title/reflection
attempts and closure are checked. Missing/incomplete evidence cannot become a clean
completed episode. Operational session IDs and job names are not display titles.

The native Gym plumbing and typed iteration/retry stop classification are a separate
harness prerequisite, not the persistence treatment itself. At SIGTERM the worker tries
to publish a lean checkpoint, then requests cancellation even if the save failed. It skips
the deadline snapshot after a policy violation invalidates the output, if another thread
holds the policy guard when rendering begins, or if the output publication lock is busy.
This is not an I/O timeout: rendering, updating the receipt, or writing or renaming a file
can still stall past the supervisor's grace period.

The host must corroborate a budget stop with its supervisor record and check the episode's
policy evidence against the receipt for this run before accepting the output. An interrupted
checkpoint is not a policy pass. A kill before invalidation reaches disk can leave both
files from before the violation. If acceptance requires proof that no rule was broken,
the host must have evidence covering the stop or reject the run; two matching stale files
are not that proof.
Tests against fake/local model servers
are not a benchmark result, sealed dependency parity or raw-capture reconciliation.
The separate HCB adapter is **not certified** by this native guard.

## Model sources and ACP sign-in

An ACP client that runs terminal auth (`clientCapabilities.auth.terminal`,
for example Pool) is offered `nooa connect` as a sign-in: the client runs
`nooa atom --connect` in a terminal, then reconnects, and the session
switches to the model the wizard saved.

An installed package can add a **model source**: models that Atom lists
and can switch to, and one more sign-in choice in the client's picker. It
declares an entry point in the `nooa_atom.model_sources` group:

```toml
[project.entry-points."nooa_atom.model_sources"]
hub = "my_package.hub:source"
```

The entry point loads to an object (or a no-argument callable that returns
one) with the fields of `nooa_atom.workspace.model_sources.ModelSource`:

- `id`: stable, lowercase letters, digits and `-`;
- `name` and `description`: shown in the sign-in picker;
- `models(workspace)`: the source's entries by alias, in the
  `llm_config.yaml` `models:` format. It is called often, so it must be fast
  (cache what you fetch). The configuration files win for the same alias, and
  a file `null` hides a source alias;
- `sign_in()`: runs in a real terminal (`nooa atom --sign-in ID`) and may
  prompt; it returns the alias to switch to, or `None` when nothing was set up.

A source that fails to load or is not valid is logged and skipped, so Atom
always starts.

### OpenRouter (built in)

`nooa-atom` ships one source, **OpenRouter** (`id: openrouter`): every model
of OpenRouter's public text-model list with one key, as
`openrouter/<OpenRouter model ID>` (for example
`openrouter/anthropic/claude-sonnet-4.5`).

- **Sign in:** in the client's sign-in picker (Pool, Zed, T3 Code: `/connect`)
  choose "OpenRouter", or run `nooa atom --sign-in openrouter` yourself. It
  asks for the key (hidden input; with a key already set up it offers to keep
  it), checks it with one request to OpenRouter's `/key` endpoint (no model
  call), saves it as `OPENROUTER_API_KEY` in the user `secrets.yaml` (as
  `nooa connect` does). It then offers OpenRouter's text models in a
  searchable list, with `openrouter/anthropic/claude-sonnet-4.5` (or the first
  listed model) as the default. The model you select is saved in the user
  `llm_config.yaml` (it asks before it replaces an existing entry of that
  alias), and the session switches to it.
- **The models need the key:** without `OPENROUTER_API_KEY` in the
  environment or in NOOA's `secrets.yaml`, the source lists no models.
- **Configuration:** each entry is what `nooa connect --provider openrouter`
  saves for that model, without its test calls: OpenRouter's API base, the
  listed context window, Connect's default reply limit, the reasoning levels
  OpenRouter lists, and the media inputs it lists that NOOA can send (enabled
  without a test). Run `nooa connect` for a model to test it or change its
  settings; an alias in a configuration file replaces the source's.
- **Cache:** the model list is kept in `openrouter_models.json` in the user
  NOOA directory (`~/.config/nooa/` by default) and fetched again when it is
  older than 24 hours, with a 10-second limit. When the fetch fails, the old
  list is kept (and retried 10 minutes later). Delete the file to fetch the
  list at the next start.

## Skills and MCP servers

The Atom agent reaches all its capabilities through one `SkillManager`,
`self.skills`: code skills (`Skill` classes from `nooa.skills` entry points,
workspace libraries and `.py` files in skill directories), text skills
(`SKILL.md` directories) and MCP servers (`.mcp.json`, `atom.mcp_servers`
in the settings files, and the servers an ACP client sends). The model uses:

- `search(query, limit=10)`: one line per match with name, kind, state and
  description. Searching loads nothing; an installed skill that is not
  loaded is described by its package's summary.
- `await activate(names)` / `await deactivate(names)`: a code skill is loaded
  and becomes `self.<name>`; an MCP server is connected and its tools are
  methods of `self.<server>` (deactivating keeps it connected); a text
  skill's instructions arrive on the `system_messages` channel at the start
  of the next turn.
- `print(self.skills.doc(name))`: full text-skill instructions, code APIs or MCP
  tools. An unconnected MCP skill returns a connection-status message instead.
  `read(name)` remains hidden compatibility for older text-skill callers.

Atom documents this manager in `python_cell_tools`; it does not list the discovered
skills in each prompt. `self.skills.status()` returns the active names and available
count on demand. Agents that expose the optional `<skills>` block show that same text:

```text
<skills>
Active: methodwriting, repo, shell, skill_writing, todo, workspace_settings, github (mcp)
38 more (code, text, MCP): self.skills.search('query') (sync); print(self.skills.doc('name')) for full instructions/APIs (unconnected MCP: connection status); await self.skills.activate(['name']) (async)
</skills>
```

`SkillManager.source_dir` is an inherited implementation directory, not a discovery
root, so it is hidden from model-facing docs. Discovery still accepts a list of
skill directories. Individual skills retain their own `source_dir`, and text
skills list their files in `files` and read or run them with their own `shell`.

In a folder you have not trusted, Atom loads no skills from it: nothing in
`.nooa/skills` or the workspace's `.agents`/`.cursor`/`.claude` skill
directories loads (no code skills, text skills or Markdown slash commands),
skill directories and `active_skills` from the workspace's own settings are
ignored, its `.nooa/llm_config.yaml` is not used, and a stored session whose
agent is a `file.py:Class` in the folder does not load. The agent sees
nothing about it; skills it writes in the session still work. The user gets
one message at session start; an ACP client that can show forms is asked at
the first prompt whether to trust the folder, and `/trust` trusts it at any
time. Headless sessions log a warning and stay untrusted unless the folder is
in `trusted_folders` (user `settings.yaml` or a `NEMO_OO_SETTINGS` file). Your
own skill directories (`~/.claude/skills` and the like) load everywhere. See
[workspace trust](../../docs/workspace-trust.md).

`/skills list` shows every skill with its kind and state; `/skills activate`
and `/skills deactivate` save the choice for code skills in the workspace
settings. `/mcp` shows the MCP servers and their state. A server runs only
after the person approves its exact configuration: `/mcp approve NAME`
shows the review and asks Approve/Cancel (over ACP a
`session/request_permission`); Approve approves exactly what was shown and
connects. A host or client that cannot ask shows the review with a code;
`/mcp approve NAME CODE` approves in one command.

MCP sign-in uses the MCP SDK's OAuth support (discovery, client
registration, PKCE, token refresh). Because a sandbox cannot receive a
browser callback, sign-in is manual: the link is shown (as an agent message
when the agent activated the server, in the command output for
`/mcp approve`) with "After you sign in, copy the address the browser
ended on and paste it here.", the person opens it and signs in, then pastes
the address the browser ends on as a message. A message that is only a URL
with a `code` and the `state` of a waiting sign-in's link finishes that
sign-in (`Session.take_pasted_sign_in`, called before the text is admitted):
it is not sent to the model, recorded in the session or logged, since its
code is a credential, and the reply is the outcome ("Signed in; MCP server
'NAME' is connected (tools: ...)." or why not). Any other URL is an
ordinary message. `/mcp auth NAME ADDRESS` still works. The agent is told
when the server connects.
Tokens are kept in `~/.config/nooa/mcp_oauth.json`, readable only by the
user, so later connections need no sign-in. The `oauth_open_browser` and
`oauth_manual` server settings are accepted but no longer used. The core
library's `oauth_grant`, `oauth_client_secret` and `oauth_authorization_server`
settings (see `skills/nooa-tools-and-skills/SKILL.md`) are not supported here: a
server definition with them is rejected as having unsupported fields.

When the ACP client advertises URL elicitation (`clientCapabilities.elicitation.url`),
nothing usually needs pasting: NOOA opens a one-off listener on `127.0.0.1:<ephemeral port>/callback`, uses it as that
sign-in's redirect address, and sends the link as an `elicitation/create`
with `mode: "url"` and the message "Sign in to MCP server 'NAME'. If the
page doesn't load after you sign in, copy its address and paste it here."
The person accepts and signs in in the browser; the page it lands on says
"Signed in to NAME. You can close this tab.", NOOA sends
`elicitation/complete` and an agent message with the outcome. When the
browser cannot reach the listener (it runs on another machine), the person
pastes the address instead; NOOA then also sends `elicitation/complete` and
closes the listener. In a remote session (SSH: `SSH_CONNECTION`,
`SSH_CLIENT` or `SSH_TTY`; a sandbox with `SANDBOX_VM_ID` and
`SBX_NO_DISPLAY`, the checks of `nooa.mcp.oauth.remote_session`) NOOA opens
no listener: the sign-in goes as the form when the client shows forms, and
its text says to paste the address ("After you sign in, copy the address
the browser ended on and paste it here."). Declining
cancels the sign-in. This applies to root sessions and to servers without
`oauth_client_id` or `oauth_redirect_uri` (those keep the pasted sign-in);
a stored client registration for another redirect address is registered
again. If the listener cannot bind or the client fails the request, the
paste instructions are shown. The
redirect address is visible in the sign-in link's `redirect_uri` query
parameter, so a sandbox host router can forward that `127.0.0.1:<port>`
callback to the sandbox; setting that up is the installer's job, not NOOA's.

Issuer changes remain fail-closed. To intentionally start over, run
`/mcp forget-auth NAME` (one exact configured name, not a glob), or call
`await self.skills.mcp.forget_auth("NAME")`. This cancels and drains live
connections and pending sign-ins for every alias sharing that URL, then
atomically forgets only that URL's local tokens, expiry, registration and
issuer bindings. Other servers' caches, permissions, settings and approvals
are preserved. This is **local forgetting, not remote token revocation**;
reconnect explicitly and complete a fresh manual sign-in. A configured
`oauth_client_id` is retained: intentionally reconfigure it if the new
issuer requires a different client. Unknown names and stdio servers are
rejected; HTTP servers without cached OAuth simply disconnect, retaining
configured headers. URLs with environment placeholders require existing
approval to resolve them.

For legacy same-origin servers, genuinely absent protected-resource metadata
(404/410 candidates) plus valid authorization-server metadata can recover
from an unusable refresh token through normal manual sign-in. Only tokens
and expiry are invalidated, persistently, before waiting for the person;
registration and issuer bindings remain. Malformed metadata, discovery
outages and different issuer bindings do not trigger this recovery. An
alternate issuer with absent metadata still requires explicit forgetting.

A session saved before the skill manager loads normally; the old `<mcp>`
block is dropped and the agent is told what was not restored.

## Recovering a session marked in use

A session in use is marked by its lock file, so that no two processes write
it, including a sandbox and its host sharing the directory. A process that
crashes leaves the mark behind, and the session is then left out of the
session list and cannot be opened. In an ACP session, `/recover` lists the
sessions of the workspace that are marked in use, with their owner and the
time of their last write. `/recover <id, id prefix or title>` copies one
into a new session titled "<title> (recovered)", which `/resume` then
opens. The original file is never modified; if it is still in use
elsewhere, the copy is a branch from that point. Queued messages the
original never read and its subagent sessions are not carried over, and
the agent is told so. A damaged file is copied event by event, and the
reply says how many events could not be read. The store API is
`SessionStore.in_use()` and `SessionStore.fork()`.

The design is tracked in issue #388.


## Dispatch and durable input

Session supplies two core turn hooks: cancellable preparation for pending model
activation, and synchronous commit for durable input ownership. Initial
`ItemConsumed` rows and `TurnStarted` are appended in one SQLite transaction before
any dequeue or agent invocation. Core does not know Session IDs or storage.
`admit()` is the synchronous record-before-queue surface for registry event delivery;
`submit()` remains its async facade. `requeue()` owns `ItemRequeued` and the queue
transfer, without changing identity or replay policy. Lifecycle/client-sharing hooks
are constructor parameters (`before_close`, `llm_in_use`); `closing` is public.

A preparation/commit failure leaves inputs queued and pauses dispatch. Existing
prompt/outcome waiters fail with `TurnFailedError`, including a later outcome query;
new external admission is rejected while `dispatch_error` is set. Repair the fault,
then call `session.resume_dispatch()` explicitly, or close/reopen to replay eligible
input. Resume first requeues retained buffered steers. Already reported terminal
outcomes are not rewritten by retry: observe updates or submit a new prompt. A
preparation cancellation likewise pauses without consumption and resolves open
prompts as cancelled; explicit resume can retry the still-queued input. A normal
committed cancellation retains the existing cancelled-output/TurnCancelled contract.

Blocked dispatch rejects external submit/prompt/steer work, but internal registry
admission still records and queues child deliveries while paused. Finished children
are auto-closed only after successful delivery; if ledger admission itself fails,
the child remains live with its own durable result available for recovery.

Pause is live dispatch control, not durable suspension. Session close pauses before
children cleanup, then stops/settles the loop and closes owned resources. Recursive
close from cleanup (including callback child tasks) is safe; self-close from an
executing turn is rejected. Closed sessions resolve late outcome queries for queued
admissions too. Core loop details are in `src/nooa/runtime/README.md`.

Steers during preparation are ordinary queued messages. During execution, buffered
steers are consumed one at a time before the next model call; close/cancel/failure
leftovers are admitted as messages with the same IDs. Recording failures retain
remaining buffer ownership, fail relevant outcomes and block dispatch. Mid-turn
get/drain consumption keeps its identity until the ledger write succeeds; failure
moves consumed-but-unrecorded ownership into a separate orphan recovery map (not
queued identity tracking), retaining the object, channel and error. It fails the
relevant prompt and the turn even if the method returns Done. Submitting the same
object after resume creates a new, independently settled receipt. The raw
item has already reached the consumer at that point, so resume cannot magically
replay it in memory. Close/reopen can replay its never-recorded consumption; external
side effects may already have occurred. This is not exactly-once execution.

Model selections are persisted immediately; effective model info/options change
only on successful activation. Pending activation is attempted once, not implicitly
retried every turn. A failed activation restores the old client and retains the new
client for cleanup. Old/pending/failed clients remain owned across cancelled disposal
or metadata failure; clients shared with children are retired until children close.
A hung old-client close is cancellable preparation with input still queued and old
cleanup ownership retained. Final resource close requires cooperative clients; there
is no timeout/forced-disposal policy in this change.

### Compatibility and scope

The prototype `before_turn(notification)` was new, unpublished and had no external
callers in this checkout. It combined async preparation with recording after
consumption, so preserving that contract would defeat the approved boundary. It is
replaced by `prepare()` and synchronous `commit(batch)`, rather than a compatibility
shim that silently changes notification timing. Supplied hook tests migrate to these
APIs and explicit blocked-dispatch recovery; unrelated assertions stay intact.
`stop_starting()` remains an alias for pause. Existing race callers are unchanged.

Crash load still requeues only admitted items without recorded consumption,
withdrawal or discard. It does not resume Python coroutines or consumed Waiting
obligations. No new delivery IDs or replay policy are introduced. Commands/mode
remain host-neutral; ask mode still does not enforce permissions. Later reasoning,
MCP/auth, command serialization and adapter initialization are outside this change.
Shared reader guides and GitHub are not modified.
