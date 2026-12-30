# NVIDIA OO Agents Framework

Python framework for building AI agents. An agent is a Python object — its methods are its capabilities.

## Core Concept

```python
class MyAgent(Agent, llm=llm):
    # Deterministic method — a tool the LLM can call
    def get_stock(self, item: str) -> int:
        return INVENTORY.get(item, 0)

    # Generation method — LLM executes this; docstring = prompt
    async def analyze(self, data: str) -> Result:
        """Analyze the data. Use self.get_stock() for inventory checks."""
        ...  # ← ellipsis triggers LLM generation
```

**Ellipsis (`...`) = LLM generation.** No ellipsis = regular Python.
**Docstring = prompt.** Instructions only — arguments are rendered to the LLM by default.
**Return type = contract.** Pydantic models force structured LLM output.

### Arguments Are Rendered By Default — Never `{param}` in Docstrings

The framework already shows the LLM every argument: the method signature accompanies the task, the default CodeAct prefill pprint()s each parameter value under the truncation config (and the values are live REPL variables), and Predict serializes parameters with size caps. Writing `{data}` in a docstring re-injects the raw value into the instruction text — redundant, **untruncated** (huge arguments blow up the context), and it moves untrusted data into the instruction channel. Reserve `{...}` templating for what the signature cannot show: `{self.attr}` instance state and computed expressions like `{len(items)}`.

## Quick Rules

### Method Design

- **One method = one LLM task.** Don't make a method do classification AND implementation. If your method identifies terms, greps, and summarizes — split it into three.
- **Orchestrators are pure Python.** Workflow sequence methods have real bodies (no `...`), calling generation methods for each step. If a class has no `...` methods it doesn't need to subclass `Agent` at all.
- **Helpers beat prompts.** Deterministic logic as regular methods > telling the LLM to figure it out. Methods are visible to the LLM via `doc(self)` (auto-generated API documentation). Define helpers as class methods, not as lambda/function references assigned to `self`.
- **Evidence before assertions.** Run tests/verification before claiming work is done. Enforce in the orchestrator.
- **Everything visible by default.** Module-level and agent-level names are visible to the LLM (in `doc(self)` and exec_globals). Hide explicitly with `@hidden`, `Annotated[T, hidden]`, or `with hidden:`.
- **Generator methods are hand-written, never generated.** A method containing `yield` is traced like any other, but generation strategies commit one final result and do not define a stream protocol. Writing both `yield` and a `...` generation marker raises `TypeError`; applying `@strategy` to a deterministic generator also raises with instructions to remove the decorator. See [Generator methods](#generator-methods).

### Pull Requests

- **Title = changelog entry.** Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/): `<type>(<scope>): <description>` (`feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `build`, `ci`, `chore`, `style`, `revert`; `!` before the colon for a breaking change). Write it for users.
- **Never edit `CHANGELOG.md` in a PR.** It is written from PR titles at release; editing it makes every other open PR conflict. CI checks both (see `CONTRIBUTING.md`).

### Visibility

Single rule (Python-style): **visible by default, hide explicitly.**

- **Module level:** Imports, constants, functions, and classes are visible to agent-generated code unless you hide them:
  - `@hidden` on module-level functions
  - `Annotated[T, hidden]` on module-level variables (e.g. `API_KEY: Annotated[str, hidden] = "..."`)
  - `with hidden:` for imports or unannotated names you want to keep out of exec_globals
- **Agent** (methods, fields): Public names visible by default. `_private` methods/fields hidden by default. Opt out with `@hidden` or `Annotated[T, hidden]`; opt a `_private` method back in with `@spec(hidden=False)`.
- **Types:** Types used in the agent's public API (return types, parameter types, fields) must be **defined or imported at module level** so they appear in exec_globals. No automatic injection.

| Scope | Default | Opt-out / Opt-in |
|-------|---------|-----------------|
| Module level | VISIBLE | `@hidden`, `Annotated[T, hidden]`, `with hidden:` |
| Class methods (public) | VISIBLE | `@hidden` |
| Class methods (`_private`) | HIDDEN | `@spec(hidden=False)` |
| Class fields (public) | VISIBLE | `Annotated[T, hidden]` |
| Class fields (`_private`) | HIDDEN | — |
| Types | Must be at module level (import or define) to be in exec_globals | — |
| `context` / `events` | **Hidden by default** | Opt in: `spec(self, "context", hidden=False)` in subclass `__init__` |

```python
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated

from nooa import Agent, hidden, spec

CATEGORIES = ["billing", "technical", "general"]   # visible to LLM by default
MAX_RESULTS = 10

with hidden:
    import secrets  # LLM cannot see this

class SearchAgent(Agent, llm=llm):
    index_path: Path = Path("data/index.json")
    api_key: Annotated[str, hidden] = ""       # hidden from LLM

    def search(self, query: str) -> list[str]:
        """Search the index for the query."""
        ...

    @hidden
    def rebuild_index(self) -> None:
        raw = Path("data/raw.json").read_text()
        self._entries = json.loads(raw)

    @spec(hidden=False)
    def _shown_helper(self) -> str:
        """This private method is explicitly shown in doc() output."""
        return self._compute()
```

To unhide a parent's hidden field, re-declare in the subclass without `hidden`:

```python
class MyAgent(Agent, llm=llm):
    my_tool: MyTool  # unhides Parent's Annotated[MyTool, hidden]
```

> **Note:** `context` and `events` are exceptions — do NOT re-declare them. Use `spec()` instead (see below).

`ContextApi` and `EventsApi` are **always present** on every Agent as `self.context` and `self.events`, but **hidden from the LLM by default**. Subclasses opt in by calling `spec(self, "context", hidden=False)` (and/or `spec(self, "events", hidden=False)`) in their `__init__` to expose them via `doc(self)`.

```python
from nooa.agentdoc import spec

class MyAgent(Agent, llm=llm):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        spec(self, "context", hidden=False)   # LLM can now see and use self.context
        spec(self, "events", hidden=False)    # LLM can now see and use self.events
```

The underlying state lives on `agent.context_manager` (a `ContextManager`) and `agent.event_manager` (an `EventManager`) — both present and hidden from the LLM.

Common typing constructs and framework symbols (`asyncio`, `typing`, strategies, `doc()`, `pprint()`) are always available in agent-generated code.

### Strategy Selection

- **Default strategy is `CodeActStrategy()`** — gives the LLM `execute_python()` + `return_result()` tools. No `@strategy` decorator needed.
- **`PredictStrategy` for extraction/classification.** If your method returns a Pydantic model and doesn't execute code, don't use `CodeActStrategy` just because it's the default. Use `@strategy(PredictStrategy())` instead.

| Strategy | Use When |
|----------|----------|
| `PredictStrategy` | Single-shot LLM call that solves the task in one go (no iteration). Output types are validated against the return type annotation. |
| **`CodeActStrategy`** (default) | Code execution + iteration in REPL; anything that needs to run code or use tools |

### Reserved Parameters

- **`reasoning`** — Reserved. Declaring it as a generation-method parameter raises `ValueError` at class creation; chain-of-thought is provided via the `reasoning()` builtin available in CodeAct-generated code. Use an alternative like `rationale`.

### Context Blocks

- **Fixed context blocks for once-computed values.** Use a literal `Context`
  value. Set `prefix=True` when the content is stable enough for the provider's
  cacheable prompt prefix; bare values are fixed content in the volatile suffix.
- **Expression context blocks for runtime values.** Use `Context(expr=...)` for
  values that change during agent execution. The expression is re-evaluated
  each LLM turn.

```python
from nooa import Context

# Fixed: set once, rendered in the cacheable prefix
self.context["plan"] = Context(plan.format(), prefix=True)

# Live: re-evaluated each LLM turn in the volatile suffix
self.context["project_state"] = Context(expr="self.format_project_state()")
```

**A context view decides what a request contains.** To change what the model
sees (which events, which blocks, where the cache boundary sits), write a
`ContextView` (`docs/context.md`, `skills/nooa-context-views/SKILL.md`). Do not
call `render_context()` or `collect_context_items()` yourself, and do not
construct `CacheBoundary()` outside a view: only the runtime builds requests.
`tests/test_context_view_convention.py` enforces this with allow-lists that
name each permitted file and its reason; it also keeps `nooa.context_view` and
`nooa.default_context_view` free of load-time imports from `nooa.runtime`,
`nooa.strategies` and `nooa.agent`.

### Model onboarding and media

- Recommend `uv add "nooa[cli]"` for model setup; humans can use
  `uv run nooa connect`. Agents follow the canonical headless workflow in
  [nooa-connect](skills/nooa-connect/SKILL.md): obtain permission for configuration,
  network checks and writes, then use stages. Use saved aliases in agent code
  (`load_llm("alias")`). The `model_config.yaml` format and manual setup belong in
  `skills/nooa-model-configuration/SKILL.md` and `docs/model-connect.md`.
  On Windows, run nooa inside WSL 2: native Windows stops at `import nooa`
  unless `NOOA_SKIP_PLATFORM_CHECK=1` is set.
- Import `Image`, `Audio`, `Video`, and `File` from `nooa.media`. Pass them as
  method arguments or use `show()` while CodeAct runs. List the MIME types each
  model takes in its entry's `capabilities.media_input`; media left out is replaced
  with a text note. `File`
  supports PDFs. See `docs/media.md` and `skills/nooa-media/SKILL.md`.

### Tracing

Tracing is automatic when the dev viewer is running (`nooa start-dev`, port 5001). To write JSONL files instead:

```python
from nooa.tracing import enable_tracing, exporters

enable_tracing(exporters=[exporters.jsonl("traces/my_agent")])
```

Trace viewer runs on port 5001 by default (`nooa start-dev --port` to change). See `examples/quickstart/06_tracing.py` for a full example.

- **All public methods are traced by default.** Private (`_private`) and dunder (`__method__`) methods are also traced unless you opt out.
- **Use `@no_trace` to exclude from traces.** Decorate any method (public, private, or dunder) with `@no_trace` to prevent it from appearing in traces while still allowing generation.

```python
from nooa import no_trace

class MyAgent(Agent, llm=llm):
    @no_trace
    async def utility(self):
        """Public but NOT traced"""
        ...
```

#### Generator methods

Methods containing `yield` (`def` or `async def`) are traced, with the span
covering the generator's lifetime. A generator's body runs in slices — between
yields the *consumer* is running, not the generator — so work is attributed to
whoever actually did it: calls the body makes nest under the generator, and
calls the consumer makes between yields do not.

```python
class MyAgent(Agent, llm=llm):
    async def review(self, items: list[str]):
        """Traced; each classify() call nests under review()."""
        for item in items:
            yield await self.classify(item)
```

Two limits worth knowing:

- **A generator can't be a generation stub.** `yield` plus a `...` generation
  marker raises `TypeError` at class creation. Generation strategies commit one
  final result; supporting generated streams would require a separate protocol
  for yields, completion, errors, cancellation, middleware, and validation.
- **A deterministic generator does not use `@strategy`.** It is regular Python
  and is supported directly as an agent method. The decorator is rejected with
  a targeted message instead of the misleading “must be async” diagnostic.
- **Decorated generators are not detected.** If you wrap a generator method in
  your own decorator, the framework sees the decorator rather than the
  generator and falls back to the plain method wrapper, so calls made by the
  body get attributed to the consumer. This is not fixable in general — a
  decorator that returns the generator and one that consumes it are
  indistinguishable from the outside — so leave trace-sensitive generator
  methods undecorated.

### Bounded values and output

Never write a new way to truncate, preview or cap a value or output. Use
`nooa.snapshot` (see `docs/snapshot-model.md`):

- values: `capture` + `render_python` (model-facing) / `render_json` /
  `render_trace` (traces);
- a string or bytes you already hold whole: `cut` + `render_output`;
- output that arrives over time: `TextStream` + `render_output` (`merge` joins
  two cut texts); `SharedTextStream` when several threads write to it (a
  `sys.stdout` replacement).

Whole output goes to disk only through a `TextStream` / `SharedTextStream`
writing into a `nooa.overflow.OverflowDir` (see `docs/overflow.md`; the
session's own, else `OverflowDir.default()`), and only while
`TruncationConfig.overflow_files` is on. A cut line must say where the whole
output is, or that it was not kept. Each public name's docstring documents it
(`print(doc(...))`).

If your code limits size for another reason (rejecting an oversized request,
paginating a query, a protocol limit), mark the line with the reason:

    raw = f.read(MAX_BODY + 1)  # snapshot: allow reject oversized uploads; nothing is shown

The reason is required. A few older hand-written cuts remain; they are tracked
for PR 2d (issue #96). New code must not add more: when you change one, move it
onto `nooa.snapshot` instead of copying it.

**Limits are config.** A size, length or count limit on text a model or user
reads (prompts, tool results, cell, shell or job output, context blocks,
previews) is a config field with today's value as its default: a core limit is
a `TruncationConfig` field in `nooa.config`; a package's limit is a field of
that package's own config model (nooa-atom: `nooa_atom.limits.AtomLimits`).
Read either through `nooa.config.effective(ConfigType)` when you apply it
(`effective(TruncationConfig)`, `effective(AtomLimits)`). Core code never
imports or names a package's config. Do not use a module constant or a
literal, do not read `DEFAULT_TRUNCATION_CONFIG`, and do not write your own
method > agent > defaults lookup or field merge. Internal protocol, safety and
performance bounds (frame or queue sizes, work caps, timeouts) stay constants.
The fields and the override API are in `docs/concepts/prompts-and-context.md`.

### Configuration

An agent behaviour is configured through the config object that owns the
concern: `RenderConfig` for rendering, `TruncationConfig`, `SummarizationConfig`,
`HttpConfig` / `RetryConfig` / `ReasoningConfig` on model clients, Atom's
`AtomOptions` for workspace settings. Surfaces that construct agents (`Agent`
subclasses, Atom's `SessionOptions` and factory, `BenchAgent`, Gym `init_kwargs`)
accept and pass those objects; they don't mirror a field as a new kwarg or
settings key. `tests/test_config_convention.py` fails on a name collision; a
deliberate one goes in its `ALLOWED` dict with a reason.

### Quality & Testing

- **Evidence before assertions.** Run tests/verification before claiming work is done. Enforce in the orchestrator.

### Understanding `doc(self)`

The `doc(self)` expression generates auto-documented API information about the agent. When used in prompts, it shows the LLM:
- All non-`@hidden` methods (generation methods and deterministic helpers)
- All non-`Annotated[T, hidden]` fields
- Method signatures with type hints
- Docstrings for each method

This enables **progressive disclosure** — the LLM can discover available tools and methods dynamically. Use `{doc(self)}` in your docstrings to give the LLM access to the agent's full API:

```python
async def task(self, data: str):
    """Process the data.

    Available methods:
    {doc(self)}
    """
    ...
```

For deeper authoring guidance, see `skills/nooa-agent-authoring/SKILL.md`.

## Model layer (`nooa.llm`)

The model layer has agreed design boundaries; keep changes inside them:

1. The interface stays stable. A change to what code outside `nooa.llm` uses (names, signatures, fields, behavior) is an API change: say so in the PR description and get a careful review.
2. Adapters stay small and simple. Each adapter covers one API. Don't make an adapter cope with several kinds of endpoint (special cases, alternative ways to read the same value, extra logic for how different servers behave); add a separate adapter or a plain setting that Connect detects. Code shared between adapters stays plain and knows no provider.
3. The interface is generic. Code outside the adapters never depends on a provider, an API or an SDK.
4. Requirements are checked once, when an LLM is loaded, never where it is called.
5. Configuration belongs to the loader, not to the request or the call.
6. Connect uses the same adapters and does not reimplement what they do.
7. No backward compatibility: no compatibility code for old keys, names or loading paths.
8. The stored history never changes for a model; turns a model can't take are masked only in the request.

## Python & Dependencies

- **Use `uv` exclusively** for package management — never pip, pip-tools, poetry, or conda.
- Add packages: `uv add <package>`
- Remove packages: `uv remove <package>`
- Sync lockfile: `uv sync`
- Run scripts: `uv run python <script>.py`
- Run tests: `uv run pytest`
- **POSIX-only code** (`fcntl`, `resource`, `termios`, POSIX signals,
  `os.killpg`, fork, `/bin/bash`): import those modules inside the function that
  uses them, never at module level, and call
  `nooa._platform.require_posix("<feature>")` where the feature starts. Don't
  port POSIX-only features to native Windows; WSL 2 is the supported path. See
  CONTRIBUTING.md, "Platform support".

## Experiments

All experiments in `experiments/` **must** have a `README.md` covering: research question, experiment design, key metrics, how to run, and results summary (updated after runs with quantitative findings).
