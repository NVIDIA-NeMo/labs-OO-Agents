---
name: nooa-channels
description: Reactive input for NOOA agents — Channel/QueueManager for queued and event-mode input, race() turn dispatch, spawn() background jobs with JobHandle, the bundled producers (monitor a shell command, cron ticks, one-shot timers, file tails), and Atom's model-facing self.jobs API built on it (background commands, file tails, timers, ticks). Use when an agent must react to external input mid-run — user messages, CI output, timers, job completions — or when building an interactive/long-running agent loop.
compatibility: nooa package
---

# Channels: Reactive Agent Input

`Channel` + `QueueManager` (`nooa.runtime.channels`) are the producer side of agent input: outside events flow in through named channels; the agent's dispatch loop races them and reacts. Peer of `EventManager`/`ContextManager`, but NOT auto-created — you construct it.

```python
from nooa.runtime.channels import QueueManager

class Watcher(Agent, llm=llm):
    def __init__(self, **kw):
        super().__init__(**kw)
        qm = QueueManager(agent=self, event_manager=self.event_manager)
        self.qm = qm
        self.user_messages_in = qm.queue("user_messages")   # producer side (put)
        self.user_messages = self.user_messages_in.reader   # LLM-facing side (get/snapshot only)
        self.notifications = qm.event("notifications")      # fire-and-forget → prompt

    async def run(self) -> None:                            # pure-Python dispatcher
        self.qm.spawn(watch_ci(), channel="user_messages", buffer=100)  # an async generator
        while True:
            items = await self.qm.race()                    # block until any channel produces
            if items:                                       # [(channel_name, item)] — queue winner
                await self.handle(items[0])
            # [] means an event-mode put woke us — it's already rendered
            # into the next turn's prompt; just proceed to a turn.

    async def handle(self, item: tuple[str, object]) -> str:
        """React to the new input."""
        ...
```

## Two channel modes

| Mode | Factory | `put()` does | Consumption |
|---|---|---|---|
| **queue** | `qm.queue(name)` | append to a deque, wake one waiter | `race()` in the dispatcher, or agent code drains mid-turn with `await self.<chan>.get()` |
| **event** | `qm.event(name)` | add a `QueueOutput` event to `event_manager` — value renders inline in the next turn's prompt | none — no buffer, no `get()` |

- Use **queue** for inputs the agent must consume one at a time (user messages, job results); **event** for notifications the agent should merely notice ("build finished", status pings).
- `QueueOutput` renders `source`/`value_type`/`value_preview` to the model; the full `value` is hidden (`repr=False`) but reachable from code via `event_manager.get(tag).value`.
- Expose the read side to the LLM as `channel.reader` — a `get(timeout=5.0)`/`status()` wrapper without `put` (readers time out with `QueueReadTimeoutError` instead of blocking a cell forever).
- `channel.snapshot()` peeks without consuming; `qm.status()` renders a composite status block for all channels (pin it as a dynamic context block so the model sees pending input).

## `race()` — the dispatch primitive

- Returns a **length-1 list** `[(name, item)]` for a queue-mode winner, or **`[]` when an event-mode put woke it** (events are already in the prompt; the empty list tells you no queue item was consumed). The list shape is the contract.
- If multiple puts land on adjacent ticks, the first channel in **registration order** wins; the other drained items are restored to the head of their channels — nothing is dropped. `on_get` hooks fire only for the winner.
- Raises `ValueError` when no channels are registered (dispatchers treat this as "exit cleanly"); propagates `CancelledError` after cleaning up its drain tasks.
- Thread-safe wakeups: producers may `put()` from another thread (e.g. a UI thread); the manager wakes `race()` via the owning event loop.

## `spawn()` — background jobs feeding channels

```python
handle = qm.spawn(watch_ci(), channel="ci", buffer=100)  # async generator: one put per yield
qm.spawn(fetch_report(url), channel="reports")             # coroutine: one put of its result
```

Bundled producers (`nooa.runtime.producers`; also `self.producers` on every `InteractiveAgent`):

```python
from nooa.runtime.producers import monitor, after, cron, tail, run_job

qm.spawn(monitor("pytest -q"), channel="ci", buffer=100)          # stream stdout lines
qm.spawn(after(300), channel="wakeup")                              # one-shot timer → None
qm.spawn(cron(60), channel="ticks")                                 # yields 1, 2, 3, ... per minute
qm.spawn(tail("app.log"), channel="logs")                           # new lines as they appear
qm.spawn(run_job(some_coro(), job_id="batch-7"), channel="jobs")    # {"job_id": ..., "result": ...}
```

`monitor()` runs the command in its own process group and kills the whole group on cancel (no orphaned children); stderr is merged into stdout.

- A **coroutine** job puts its single result on completion; an **async generator** puts each yielded value.
- Lifecycle events: `JobError(channel_name, error_type, error_message)` on failure goes to the event log and is also put on the data channel so `race()` wakes the agent to react.
- `JobHandle`: `.state` (`running/done/cancelled/failed`), `await handle.cancel()` (awaits generator `finally` cleanup), `.values` (buffered outputs — `buffer=True` unbounded, `buffer=N` ring of last N, default off).

## `self.jobs` — a model-facing view built on `spawn()` (Atom)

The Atom agent (`nooa_atom.agent.agent.AtomAgent`) registers a `jobs` queue channel and exposes `self.jobs` (`nooa_atom.agent.jobs.JobsApi`), built on `spawn()`; core `InteractiveAgent` has no `self.jobs`. Every item it delivers is a `JobUpdate` with `.name` and `.path`, so a turn can end with `Waiting(on=["<name>"])` and read `notification["jobs"]`. Jobs and child sessions share one namespace of live names per session: a job or child name starts with a letter or `_`, then letters, digits, `_` or `-` (`tests`, `ci-check`; not `ci check`, `a/b`, `a#1` or `a.b`), and is not a keyword and a name a running job or open child already has is rejected. Paths are `/root/<name>` (`/root/review_pr_462/verifier` deeper down); the per-turn `queues` block counts what arrived and was not read yet under "Unread:", one line per channel with the senders' paths and never any content (`delegates: 2 (from /root/ask, /root/fix)`, `jobs: 3 (from /root/build)`; an item names its sender with `status_source()`), then a "Read now:" line, your own running jobs and children under "Running:" and retained children with nothing to do under "Idle:", and `Waiting(on=[...])` takes a name, a child's path or id. Exactly one update with `done=True` ends each job: a `run`'s has `returncode`, `timed_out`, `stdout` and `stderr`; a coroutine `spawn`'s or `after`'s has `result` (the return value or the payload). Progress arrives in `lines` (throttled `run` stdout; `tail`) and `stderr_lines` (throttled `run` stderr) or `values` (async-iterator `spawn` yields, `every` ticks).


```python
await self.jobs.run("uv run pytest -q", name="tests")       # own bash process; one done update (u.returncode, u.stdout, u.stderr)
await self.jobs.run("make build", name="build", items=200, seconds=60)  # + JobUpdate progress batches
self.jobs.spawn(fetch_report(url), name="report")            # any coroutine or async iterator
self.jobs.tail("app.log", name="log", seconds=30)            # lines appended from now on
self.jobs.after(300, name="wakeup")                          # one done update after 5 minutes
self.jobs.every(60, name="tick")                             # ticks 1, 2, 3, ... until cancelled
self.jobs.throttle("log", items=100)                          # re-batch a running stream
await self.jobs.cancel("build")                               # kills the process group
await self.jobs.run("make serve", name="srv", replace=True)  # restart a running job with that name
```

- A `run`'s done update keeps only the last 20,000 chars of stdout and, separately, of stderr (after a `[... N chars omitted]` line); for the full output pass `log_path=` (stdout and stderr written there as lines arrive, interleaved; relative to the command's directory; overwritten); the done update and `JobInfo` carry `log_path`.
- Streams end with a done update carrying their last pending `lines`/`values` (or none); on an error only `error` is set; a cancelled job delivers nothing more. Jobs do not survive a restart: a resumed session gets one `JobsLost` event listing those that were running.
- **Who uses what.** `self.jobs` is for the model's own background work. A skill that brings outside events in (a CI monitor, a robot feed, a chat inbox) owns a channel instead; see the next section.

## Skill-owned channels

A `Skill` registers its inbox with `self.register_channel(...)` and adds producers with `self.register_producer(...)`. Both use the attached agent's `QueueManager` (an `InteractiveAgent`); call them from `attach()`, after `super().attach(agent)`. Keep the `Channel` private.

```python
class GitlabCISkill(Skill):
    """Watches GitLab merge requests and reports CI failures and review threads.

    Items arrive in `notification["gitlab_ci"]`:
    - `JobFailedEvent`: retry with `await self.gitlab_ci.retry_failed_job(event)`.
    - `ReviewThreadEvent`: answer with `await self.gitlab_ci.reply_to_review_thread(event, text)`.
    Stop watching a merge request with `await self.gitlab_ci.unwatch(mr)`.
    """

    def attach(self, agent):
        super().attach(agent)
        self._watches: dict[int, JobHandle] = {}
        self._inbox = self.register_channel(
            "gitlab_ci", description="CI failures and new review threads"
        )

    def watch(self, project: str, mr: int) -> None:
        self._watches[mr] = self.register_producer(
            "gitlab_ci", self._monitor(project, mr), label=f"mr-{mr}"
        )

    async def unwatch(self, mr: int) -> None:
        await self._watches.pop(mr).cancel()

    async def reply_to_review_thread(self, event: ReviewThreadEvent, text: str) -> None:
        """Post `text` as a reply in the review thread that `event` reports."""

    async def retry_failed_job(self, event: JobFailedEvent) -> None:
        """Retry the CI job that `event` reports as failed."""

class RobotSkill(Skill):
    def attach(self, agent):
        super().attach(agent)
        self._inbox = self.register_channel("monitors", producer="camera")
        inbox = self._inbox
        self._unsubscribe = robot.on_trigger(lambda frame: inbox.put(frame))   # any thread may put()

    def detach(self):
        self._unsubscribe()   # removing the channel does not stop the robot's callback
        super().detach()
```

- **Reading.** Items arrive in the next turn's `notification`, under the channel's name: `notification["gitlab_ci"]`. No reader attribute is needed. To let the model read during a turn as well, expose the reader on a public attribute (`self.events = self._inbox.reader`).
- **Handling instructions live in the skill's docstring.** Say there what each kind of item is, which method handles it, and how to stop a producer, as above. The model reads it with `print(doc(self.gitlab_ci))`.
- **What the model sees.** A fixed guide for each skill channel, in two places:
  - Mid-turn, the `queues` block lists the channel's unread items with guide lines under it:
    ```
    Unread:
      • gitlab_ci: 2
        - description: CI failures and new review threads
        - to fetch: await self.gitlab_ci.events.get()     (without a public reader: arrives in the next turn's notification["gitlab_ci"])
        - to handle: see print(doc(self.gitlab_ci))
    ```
  - At turn start, on Atom, the first cell prints `print(self._channel_guide(notification))` right after the notification, for the skill channels it delivers:
    ```
    Skill channels in this notification:
      • gitlab_ci (from skill self.gitlab_ci)
        - description: CI failures and new review threads
        - to handle: see print(doc(self.gitlab_ci))
    ```
  Channels without an owner (`user_messages`, Atom's jobs) render as before.
- **A producer** is a coroutine or async generator (run in a background task; it starts when the agent's turn loop runs if there is no loop yet), or a **string** naming an outside source that calls `put()` itself. A string starts nothing; it is recorded as a `JobHandle` with no task that counts as running until `handle.close()`. Keep the `JobHandle` that `register_producer` returns to stop one producer (`await handle.cancel()`), as `unwatch` does.
- **An outside source is the skill's to stop.** Cancelling or closing its `JobHandle`, or removing the channel, only marks it ended; the callback can still call `put()`. Unsubscribe it in `detach()`, as `RobotSkill` does, and give the callback the channel object (`inbox` above) rather than `self._inbox`, so a late call cannot reach a channel rebuilt by a later `attach()`. Subscribe the outside source last in `attach()`. If `attach()` fails, whether `detach()` runs later depends on the path: a failed replacement through `register()` is detached at shutdown, but a failed first `register()` and a failed reload are not. So clean up what `attach()` set up before it raises, and make `detach()` safe to run after that (for example, unsubscribe only once).
- **Waiting and status.** A running producer's channel and label are valid `Waiting(on=[...])` targets on Atom, and are listed under "Running:". A quiet channel with no running producer is not waitable.
- **Ownership.** Registering the same name again from the same skill updates its description; another owner raises. The registry removes a skill's channels, and stops their producers, after it detaches the skill, and also when a skill fails to attach (on load, `register()` or reload). Removing a channel drops its unread items, so a reload loses items nobody has read yet. A label already running on the channel is refused. Skill channels are always queue mode.
- **Resume.** Skills are rebuilt on resume, so their channels come back from `attach()`. Restarting producers (for example, from the watch list kept in `self.v`) is the skill's job; items it `put()` directly and nobody read are not kept.

### Design notes (v1)

The guide is deliberately fixed. NOOA is moving towards a generic hints mechanism (a hint has an owner, such as a channel, a tool or an error kind, and a moment, such as delivery, an error, or while items wait). This version avoids public API that such a mechanism would have to break.

| Choice | Why | Trade-off |
|---|---|---|
| No `actions=` (or `hints=`) parameter; instructions live in the skill's docstring | A hints mechanism will define how a channel declares "how to handle" and "how to stop". A parameter now would be a third hint form to migrate | The model needs one `print(doc(...))` to learn the methods; nothing renders them as calls |
| Keep `description=` | It says what the channel carries, not how to handle it, so it survives any hints design | None known |
| No `mode=` parameter: skill channels are queue mode | Event-mode items never reach `notification` or the `queues` block, so nothing above would describe them; no skill needs it | A skill that needs event mode waits until it is added back |
| Guide at turn start through Atom's `NotificationPrefill` | At turn start the items have left their channels, so the `queues` block no longer lists them (and its snapshot may be stale); the first cell is where the model reliably sees delivered items. Atom passes this prefill on every `handle` override, so overrides keep it | Agents outside Atom (core `InteractiveAgent`, `nooa-cli`) get no turn-start guide yet; they can adopt it with the same one-line prefill change |
| The guide text is built in core (`QueueManager.guide`, `InteractiveAgent._channel_guide`) | Core owns how a channel is described; Atom only decides where to print it. A hints mechanism replaces `_guide_lines()` without changing callers | None known |
| Prefill plugins receive `call.agent` (`with_agent`) | The runtime fills `CurrentCall.agent` only when it builds the model request, after the prefill ran; the guide needs the agent's channels | A small change in CodeAct, PurePython and the prompt preview |
| Stopping a producer goes through the `JobHandle` the skill keeps | It already exists; the skill exposes its own `unwatch`-style method, documented in its docstring | The default `queue_manager.cancel` line stays off for skill channels; nothing in the status block says how to stop |

## Pitfalls

- `QueueManager` is hidden from the LLM by default; expose deliberately (`spec(self, "queue_manager", hidden=False)`) or, better, expose only the `reader` attributes and keep `put`/`spawn` on the Python side.
- Registration order is priority order for `race()` — register the highest-priority channel (usually user messages) first.
- Don't `await channel.get()` (producer object) from LLM code — give the LLM the `.reader`, whose `get(timeout=...)` can't deadlock a cell.
- The dispatcher belongs in a pure-Python orchestrator method (`run()` above) — see "Orchestrators are pure Python" in `nooa-agent-authoring`.
- `spawn()` requires the channel to already exist (`ValueError` otherwise). Called with no running event loop, it records the job and starts it on the next `wait_ready()` or `race()`.

## Related skills

- `nooa-agent-authoring` — the orchestrator pattern the dispatch loop lives in.
- `nooa-context-and-state` — `QueueOutput`/`JobError` are recorded events; query them like any others.
- `nooa-middleware-hooks` — `on()` observers if you only need to react to recorded events, not consume input.
