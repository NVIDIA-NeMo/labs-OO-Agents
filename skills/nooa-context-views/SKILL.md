---
name: nooa-context-views
description: Control exactly what a NOOA model request contains with context views — the default CodeActView/PredictView and their options (state=, live_context=), selecting a view per method or call, overriding history() or instruction_blocks() in a subclass, and writing a view from scratch with Block, CacheBoundary and replayable(). Use when a method should see only some history, a built-in block (state, strategy instructions) must change or disappear, cache placement matters, or live blocks should be sent differently.
compatibility: nooa package
---

# Context views

A **context view** builds one model request. For every LLM turn the runtime asks
the selected view to `assemble(agent, call)` (the signature names it `owner`;
for agent methods it is the agent); the view yields, in order:

- `Block` — a named, already-evaluated piece of context (system prompt, state, a
  user block, …);
- events — the conversation history to replay (`Task`, `LLMResponse`, tool
  results, …);
- at most one `CacheBoundary` — where the cacheable prefix ends.

Nothing else is added afterwards: the renderer formats what the view yielded and
the provider adapter maps the boundary to cache annotations. So the view is the
one place that decides what the model sees.

Blocks you add with `self.context`, `context=` or a skill's `context_block` are
*sources* the default views read; see `nooa-context-and-state`. Change the view
when you need to change something those APIs cannot: the view's own blocks,
which history is replayed, ordering, or cache placement.

## Which view runs

Highest precedence wins and replaces the others entirely (no merging):

```text
call-level context_view=  ->  @strategy(context_view=...)  ->  the strategy's default
```

```python
from nooa import Agent, CodeActView, strategy

class Researcher(Agent, llm=llm):
    @strategy(context_view=CodeActView(state=False))   # this method
    async def summarize(self, text: str) -> str: ...

await agent.summarize(text, context_view=CodeActView())  # this one call
```

| Strategy | Default view | Import |
|---|---|---|
| `CodeActStrategy` | `CodeActView` | `from nooa import CodeActView` |
| `PredictStrategy` | `PredictView` | `from nooa import PredictView` |
| `PurePythonStrategy` (`nooa.strategies.pure_python`) | `PurePythonView` | `from nooa.default_context_view import PurePythonView` |
| `CodeActV2` (`nooa.strategies.codeact_v2`) | `CodeActV2View` | `from nooa.default_context_view import CodeActV2View` |
| `DecideStrategy` | `DecisionContextView` | `from nooa import DecisionContextView` |

There is no agent-wide view setting: a view is chosen per method or per call.
Only `live_context` has an agent-level default (`RenderConfig`, below). Use (or
subclass) the default view of the method's strategy: a `CodeActView` on a
Predict method reads CodeAct-only strategy settings and fails to assemble.

## What the default views send

`CodeActView` (and the others, with their own instruction blocks) builds:

1. **Its own blocks**: `system_prompt` (class docstring), `self`
   (`doc(type(self))`), `events_api` (only when `self.events` is exposed; not in
   `PredictView`), `state` (the agent's field values) and the strategy's
   instruction blocks (`strategy_prompt`, `execution_context`, `sandbox`, …).
2. **Added blocks**: `self.context` blocks, active skills' `context_block`s, then
   `@strategy(context=...)` and `ScopedContext` overrides.
3. The **cacheable prefix**: every block marked stable (`Context(..., prefix=True)`
   and the view's static blocks), then the replayed **history**, then the
   `CacheBoundary`.
4. The **live blocks** — everything not in the prefix, such as `state` and
   expression blocks — sent according to the live-context policy (below).

`self.context` cannot replace or hide a view's own block: storing
`self.context["system_prompt"] = ...` adds a *second* block with that name, and
`self.context["state"] = None` changes nothing (it warns). Use the view's options
or a subclass instead.

In `CodeActView`, `PredictView` and their subclasses, if a source fails while a
block is built (a broken skill, a `state` that cannot be formatted, a strategy
hook that raises), that block's content becomes the error text (`"ValueError: ..."`), a warning is logged and the request still goes
out. `DecisionContextView` raises instead. Errors that escape `assemble()` raise
`ContextAssemblyError` and are not retried.

## View options

The default views take two constructor arguments; anything else is a subclass.

```python
CodeActView(state=False)                 # no <state> block
CodeActView(live_context="dynamic")      # how live blocks are sent
```

**`live_context`** decides how the live blocks reach the model:

| Policy | Value | Behavior |
|---|---|---|
| `AppendedLiveContext(every_n_turns=5)` | `"append"` (default) | The view records a `LiveContextSnapshot` event in the history before the first request, then whenever N model responses have followed the last snapshot and a live block changed. Each request extends the previous one, so the provider cache keeps hitting. Between snapshots the model sees the last recorded values. |
| `DynamicLiveContext()` | `"dynamic"` | Live blocks are sent fresh on every request after the cache boundary. Always current; the suffix is never cached. |
| `NoLiveContext()` | `"off"` | Live blocks are not sent. |

Precedence: the view's `live_context=`, else the agent's
`RenderConfig(live_context=...)`, else append. The policy classes are in
`nooa.context_blocks`.

```python
from nooa.context_blocks import DynamicLiveContext, RenderConfig

agent = MyAgent(render_config=RenderConfig(live_context=DynamicLiveContext()))
```

Recording a snapshot is idempotent: once recorded it is not due again, so a
retry, a rebuilt request or a prompt preview adds nothing new. A preview made
when a snapshot is due records that snapshot, exactly as the next request would.

## Subclassing a default view

Keep the blocks, ordering, cache boundary and budget, and change one part.

**Which history is replayed** — override `history()`. It returns events; the
view passes them through `replayable()` (below).

```python
from nooa import CodeActView, strategy
from nooa.default_context_view import visible_events

class CurrentCallView(CodeActView):
    """Only this invocation's events, no earlier conversation."""

    def history(self, agent, call):
        return (e for e in visible_events(agent) if call.id in e.related_call_ids)

@strategy(context_view=CurrentCallView())
async def solve(self, problem: str) -> str: ...
```

`call.id` identifies one generation-method call; events recorded during it carry
it. Filter with `call.id in event.related_call_ids` (not `event.call_id`): a
`Summary` that replaced some of those events carries the ids of the calls it
summarizes, so it stays in.

**The strategy instructions** — override `instruction_blocks()` (block order for
`CodeActView`: `system_prompt, strategy_prompt, sandbox, execution_context, self`):

```python
from nooa import CodeActStrategy, CodeActView, Context, strategy

class LeanView(CodeActView):
    async def instruction_blocks(self, owner, call):
        blocks = dict(await super().instruction_blocks(owner, call))
        blocks["strategy_prompt"] = Context("My leaner instructions...", prefix=True)
        return blocks

@strategy(CodeActStrategy(), context_view=LeanView())
async def solve(self, q: str) -> str: ...
```

Other hooks: `view_blocks()` (the view's own blocks), `context_blocks()` (the
added blocks), `block_order` (class attribute: keys placed first, in order) and
`live_context_policy()`.

## Writing a view from scratch

A view is any object with an async generator `assemble(owner, call)`. What it
yields is the **whole** request: yield only events and the model gets no system
prompt, no instructions and no blocks.

```python
from nooa import Block, CacheBoundary, ContextView, replayable
from nooa.context_blocks import Role
from nooa.default_context_view import visible_events

class TaskOnlyView(ContextView):
    async def assemble(self, agent, call):
        yield Block(key="system_prompt", content=type(agent).__doc__ or "")
        events = (e for e in visible_events(agent) if call.id in e.related_call_ids)
        for event in replayable(events):
            yield event
        yield CacheBoundary()
        yield Block(key="notes", content=await agent.load_notes(), role=Role.USER)
```

A `Block` is a system message unless you set `role`; the default views send
live blocks after the history as user-role content, as above.

Rules the renderer enforces (it raises `UnsupportedContextLayout` rather than
repairing):

- **Pass selected events through `replayable()`.** A tool call needs its result
  and vice versa. `replayable()` gives a call without a recorded result an
  "outcome unknown" result and drops halves your filter separated; it works on
  copies and never changes stored history.
- **At most one `CacheBoundary`.** Without one, NOOA adds no explicit cache
  marker (provider-automatic caching still applies).
- `Block.content` is a value, not an expression; evaluate before yielding.
  Helpers: `context_text(value, call=call)` formats one value the way the
  default views do; `apply_context_budget(items, call=call, evictable=[...])`
  replaces blocks with `EVICTED: over context budget` markers, in the order you
  give, until `call.context_budget` fits.

Useful `call` fields: `id`, `method_name`, `strategy`, `model`,
`context_window`, `context_budget`, `decorator_context`, `scoped_context`.

A `Block` can carry `metadata=BlockMetadata(expr="...")`: the formatter shows the
expression next to the block (`<notes expr="self.load_notes()">`), which tells
the model how to recompute it in code. Use an expression valid in the agent's
REPL.

## Pitfalls

- A view replaces the whole default policy; it does not add to it. Subclass a
  default view unless you really want to control everything.
- `self.events.query()` searches stored history including archived events; it is
  an inspection API, not what the model sees. Select prompt history in
  `history()` or `assemble()`.
- Under the default `append` policy the model sees live blocks as of the last
  snapshot (at most N turns old). Use `"dynamic"` for a block that must be
  current on every turn.
- The budget evicts only live blocks sent after the boundary, so it acts under
  `"dynamic"`. Under `append` or `off` those blocks are not in the request.

## Related skills

- `nooa-context-and-state` — the sources the default views read: context blocks,
  events, summarization, persistence.
- `nooa-codeact-advanced` — truncation and budget configuration.
- `docs/context.md` — the full contract and ownership rules.
