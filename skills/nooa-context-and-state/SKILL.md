---
name: nooa-context-and-state
description: Manage what a NOOA agent sees and remembers — context blocks (self.context, Context values, class/method/scoped/skill blocks), event history, history summarization, and persistent memory/storage. Use when pinning information into every prompt, inspecting past events, bounding context growth in long conversations, or persisting agent state. For changing what a request contains beyond adding blocks (history selection, built-in blocks, cache placement), see nooa-context-views.
compatibility: nooa package
---

# Context, Events, and State

Every agent has two managers, always present, hidden from the LLM by default:

- `agent.context_manager` (`ContextManager`) — named **context blocks** included in every request (see Context blocks).
- `agent.event_manager` (`EventManager`) — the **event history** (tasks, messages, code executions, LLM calls).

Their agent-facing APIs are `self.context` (`ContextApi`) and `self.events` (`EventsApi`). To let the *LLM* see and manage them, opt in per subclass:

```python
from nooa.agentdoc import spec

class MyAgent(Agent, llm=llm):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        spec(self, "context", hidden=False)   # LLM can now use self.context
        spec(self, "events", hidden=False)    # LLM can now query self.events
```

Do NOT re-declare `context`/`events` as class annotations to unhide them — use `spec()`.

## Context blocks

A context block is a named piece of information included in the requests
of every method call on this instance (subagents don't inherit them). The
current task, generated code and tool results live in the event history
instead, which can be summarized as it grows; a block is rendered again each
turn and is not removed by summarization. Use blocks only for bounded
information that must stay visible: plans, decisions, live status.

Blocks are one source the strategy's **context view** reads. The view also
builds blocks of its own (system prompt, `self`, `state`, strategy
instructions) and decides ordering, history and cache placement; see
`nooa-context-views`.

### Values

| Value | Content | Placement |
|---|---|---|
| `"text"` | Fixed | Live (after the cached prefix) |
| `Context("text", prefix=True)` | Fixed | Cacheable prefix |
| `Context(expr="self.x()")` | Re-evaluated every turn | Live |
| `Context(expr="self.x()", prefix=True)` | Re-evaluated every turn | Cacheable prefix (only if its value rarely changes) |
| `None` | Suppresses a user or skill block, or one set by `@strategy(context=...)` or `ScopedContext` | — |

`value` and `expr` are mutually exclusive; `expr` is checked for valid Python
when the `Context` is created. Put only stable content in the prefix: a change
there invalidates the provider cache for everything after it. How live blocks
reach the model (snapshot events every N turns by default, or fresh on every
turn) is the view's `live_context` policy; see `nooa-context-views`.

### Where to set them (same dict shape everywhere)

```python
from nooa import Agent, Context, strategy
from nooa.context_blocks import ScopedContext

# Class level
class MyAgent(Agent, llm=llm, context={"role": Context("Security expert", prefix=True)}):

    # One method (also works on standalone @strategy functions)
    @strategy(context={"focus": "Write comprehensive tests"})
    async def write_tests(self, code: str) -> str: ...

# Instance level
agent = MyAgent(context={"focus": "performance analysis"})

# Temporary, for calls inside the block
with ScopedContext(context={"urgency": "high", "notes": None}):
    await agent.analyze(data)

# At runtime, in agent code
self.context["plan"] = Context(plan.format(), prefix=True)
self.context["progress"] = Context(expr="self.format_project_state()")
self.context["latest_decision"] = "Use the canary deployment."
del self.context["plan"]            # or self.context.pop("plan")
```

A skill declares one block with `context_block = (key, Context(...))`, shown
while the skill is active. Its expression runs with `self` bound to the skill
(`Context(expr="self.status()")`); the prompt labels it with the agent's
attribute (`self.todo.status()`), so the model can recompute it in code.

### Blocks the view builds

| Key | Content |
|---|---|
| `system_prompt` | Agent class docstring |
| `self` | `doc(type(self))`, the agent's API |
| `events_api` | Events API guidance, when `self.events` is exposed |
| `state` | The agent's current field values |
| `strategy_prompt`, `execution_context`, … | Strategy instructions |

These are not in `self.context`. Storing `self.context["system_prompt"]` adds a
second block with that name, and `None` under one of these names changes
nothing. Use the view's options (`CodeActView(state=False)`) or a subclass; see
`nooa-context-views`.

### Inspecting

```python
self.context.keys()            # your stored blocks
self.context.disabled()        # suppressed keys
self.context.is_enabled("k")
self.context["progress"]       # the declaration: Context(expr="self.format_project_state()")
```

To see the full request a method would send, `await nooa.print_prompt(agent.analyze, data)`, or look at a trace.

## Events

Event history is what fills the LLM's conversation window. Key model-visible event types (names have no "Event" suffix): `Task`, `Message`, `Reasoning`, `Error`, `Feedback`, `LLMResponse`, `PythonOutput`, `Summary`, `Notification`. `LLMResponse` is both the canonical assistant turn and the home of its token/cost metadata; renderers expose only its conversational fields. Runtime-only events (never shown to the LLM) include `BeforeAgentCall`/`AfterAgentCall` and `LLMCallStart`/`LLMCallEnd`.

`LLMResponse.reasoning` is provider-exposed text and remains useful across model switches, where UnifiedLLM replays it as ordinary assistant text. Opaque state lives on ordered `LLMResponse.parts`; UnifiedLLM alone interprets it and replays it through a matching provider/API/model gate.

Pass prior `LLMResponse` objects directly in the next call's message list.
Responses expose read-only public mapping access (`response["content"]`,
`response.get("role")`). To edit a turn, replace that history element with
`{**dict(response), "content": "edited text"}`; the replacement has no opaque
state. `dict(response)` is a public projection, while `model_dump()` is for
durable archives. JSON-only integrations must explicitly project public messages.

An intentional model/API mismatch logs a warning and falls back to the portable text. A malformed current-version part or provider signature raises `ReasoningReplayError`; do not catch it and silently continue, because it signals archive corruption or an unsupported provider contract change.

```python
# Query (AND semantics; chronological; limit keeps most recent)
recent = agent.events.query(limit=20)
errors = agent.events.query(type="Error")
hits   = agent.events.query(query="timeout")            # text search; regex=True for regex

# query() is inspection and also searches archived events; what the model sees
# is the view's history() (see nooa-context-views).
active = agent.event_manager.values()

# Subscribe
agent.event_manager.on("Message", lambda e: print(e.content))

# Archive a range into a one-line summary (LLM can do this too when events is exposed)
agent.events.collapse("3", "17", summary_text="Explored the repo layout")
```

## History summarization

Unbounded histories eventually overflow the model context. Install a summarizer:

```python
from nooa.agents import TokenBudgetSummarizer, MethodSummarizer, context_budget
from nooa.config import TokenBudgetConfig, MethodSummarizerConfig

# Compress oldest events when the token budget is crossed (open-ended conversations)
TokenBudgetSummarizer.install(agent, config=TokenBudgetConfig(max_tokens=80_000, preserve_recent=10))

# Or compress each completed method call's events (batch-style agents)
MethodSummarizer.install(agent, config=MethodSummarizerConfig(min_events=3))

# Size the budget from the model's context window
TokenBudgetSummarizer.install(agent, config=TokenBudgetConfig(max_tokens=context_budget(llm, percent=0.8)))
```

Summarizers are themselves agents; they inherit the host agent's LLM by default. `agent.context_stats` reports context-window usage.

`TokenBudgetConfig(summary_instructions=...)` adds task-specific text to the summary request; see `docs/summarizing-history.md`.

Token-budget compaction summarizes stored events independently of the context view.
Views may separately compress selected prompt content without replacing stored history.

## Persistent state

```python
from nooa.storage import SQLiteStorageManager

agent = MyAgent(storage=SQLiteStorageManager("agent_state.db"))   # snapshots + resume
```

Events, context blocks, LLM-defined methods, and user attributes are serialized; exclude a field with `Annotated[T, nosnapshot]` (`from nooa.storage import nosnapshot`). Note this is **agent state** persistence (`src/nooa/storage/`) — unrelated to trace storage (`traces.db`, owned by the viewer).

For long-term semantic memory (remember/recall across sessions) there is an opt-in memory subsystem:

```python
from nooa_memory import MemoryConfig, MemoryManager, MemoryToolsMixin

class MyAgent(MemoryToolsMixin, Agent, llm=llm): ...
MemoryManager.install(agent, config=MemoryConfig(enabled=True))
```

See `examples/advanced/memory.py` and `examples/quickstart/12_memory.py`.

## Pitfalls

- Context blocks and events are **per-instance**. Subagents start empty — pass data explicitly (constructor args, shared dataclasses).
- Expression blocks are evaluated every turn — keep them cheap and bounded (a huge `self.render_everything()` bloats every prompt).
- Reading an expression block returns its declaration, not a value:
  `self.context["progress"]` is `Context(expr="self.format_project_state()")`.
  Call `self.format_project_state()` for the current value.
- `self.context["k"] = None` suppresses a user, skill, `@strategy(context=...)` or
  `ScopedContext` block and discards any stored user declaration for that key.
  `del` / `.pop()` only remove stored user blocks; they cannot clear a suppression
  mask once its user declaration is gone.
- Restore a suppressed user block by assigning its original value or expression
  and prefix setting. Retain these separately before suppression, and persist them
  separately if restoration must survive a restart: a snapshot taken while
  suppressed preserves the mask, not the discarded declaration.
- For temporary suppression of a skill, decorator or scoped block, host code can
  use `agent.context_manager.disable(key)` / `.enable(key)` to preserve its owner.
  Unmasking restores eligibility while the skill is active or the decorator/scope
  still applies; view-built blocks use view options instead of these masks.
  The public `self.context` API has no mask-only restore. Copying a skill's
  expression into `self.context` creates a user override evaluated with the agent,
  rather than the skill.
- A bare `self.context["k"] = value` is fixed content in the volatile suffix.
  Use `Context(value, prefix=True)` for stable, cache-friendly content.
- The deprecated ContextApi helpers have been removed. Use
  `self.context.set(key, expr=...)` or assign `Context(value=...|expr=..., prefix=...)`.

## Related skills

- `nooa-context-views` — what a request contains: views, history selection, built-in blocks, live context, cache placement.
- `nooa-agent-authoring` — the core authoring model this builds on.
- `nooa-capturing-traces` — events vs spans: traces are the observability view of the same run.
