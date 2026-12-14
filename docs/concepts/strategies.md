# Strategies

A strategy decides how an agentic method uses a model client. It does not change the
method's Python interface: callers still pass the same arguments and receive
the declared return type.

NOOA's primary strategies cover most applications.

| Strategy | Use it when | Execution model |
|---|---|---|
| `PredictStrategy` | A non-tool attempt can classify, extract, or produce the typed answer | Structured LLM attempt followed by validation; invalid output may be retried |
| `CodeActStrategy` | The task needs tools, live Python objects, code execution, or iteration | Repeated LLM turns in a per-call Python REPL; locals persist across cells |
| `DecideStrategy` | A decision model should produce probabilities, choices, or rubric scores | One typed request through the configured decision model; raises `DecisionModelRequiredError` when none is configured |

CodeAct is the default. Select Predict explicitly when the task does not need
the extra loop. See [Decision models](decisions.md) when calibrated decision
evidence matters.

## Predict: one focused judgment

```python
from typing import Literal

from nooa import strategy
from nooa.strategies import PredictStrategy


class Router(Agent, llm=llm):
    @strategy(PredictStrategy())
    async def route(self, message: str) -> Literal["sales", "support", "abuse"]:
        """Choose the team that should receive the message."""
        ...
```

Predict serializes the inputs, asks the provider for structured output, and
validates it. It cannot call methods or execute Python during that attempt.
Validation failures can cause additional provider attempts, but there is no
iterative tool-using loop.

## CodeAct: inspect, act, and iterate

```python
from nooa.config import CodeActConfig
from nooa.strategies import CodeActStrategy


class RepositoryAgent(Agent, llm=llm):
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=12)))
    async def investigate(self, question: str) -> str:
        """Investigate the repository and answer with source evidence."""
        ...
```

CodeAct gives the model a Python execution loop. Method arguments are live REPL
variables, helper definitions persist across cells, and generated code can call
visible methods and tools on `self`. The loop ends when a value validates
against the return annotation.

The always-available framework names (`self`, `print`, `pprint`, `doc`, and
`return_result`, plus `python_cell_state` in CodeActV2) cannot be rebound or
deleted in cell scope or overwritten through an explicit `global` declaration.
Use ordinary variable names such as `result`; submit with `return_result(result)`.
Each strategy derives the protected names from its advertised builtins.

An invalid cell is rejected before it executes or compiles helper definitions.
Binding and missing-`await` findings are reported together, so the model can
correct both in the next cell. Python syntax diagnostics keep their native
message and source location. Independent function parameters, function-local
variables and comprehension targets may still use these names. Deep code that
does not rebind a helper is not rejected by the binding guard.
This is an accidental-rebinding guard, not a Python security boundary; dynamic
namespace mutation is outside its contract.

### Renaming the Python tool

The model runs code by calling one tool whose argument is Python source. It is
named `execute_python` in `CodeActStrategy` and `python_cell` in `CodeActV2`.
Set `python_tool_name` when a model expects another name, for example a model
fine-tuned to call a tool named `python`:

```python
@strategy(CodeActStrategy(config=CodeActConfig(python_tool_name="python")))
async def investigate(self, question: str) -> str:
    """Investigate the question."""
    ...
```

The tool definition, the strategy prompt, reminders, corrections and error
messages then use the configured name, and a call to the default name is
handled like any other unknown tool. Text-only handlers receive the name as
`TextOnlyResponseContext.python_tool_name`. The strategy always sets this
field; code that builds a `TextOnlyResponseContext` itself, for example a test
of a handler, must pass the name. The name must have 1 to 64
letters, digits, `_` or `-`, start with a letter or `_`, and differ from
`return_result`. `InteractiveAgent.handle` accepts a strategy override per call
(`_strategy=CodeActStrategy(config=...)`), and its instructions name no tool.

The setting applies to the instructions and calls of the method that uses the
strategy. History recorded earlier keeps the names it was recorded with: when
one agent runs a method with the default name and then a method with a
configured name, the second request still shows the earlier calls under the
default name. Use one name for all methods of an agent, or start from a fresh
history, when the default name must not appear in a request at all.

Internal names do not change: middleware still intercepts `"execute_python"`,
and traces keep their attribute names. Tools that read events or stored traces
without the strategy configuration recognise the Python tool only by its
default names:

- the trace explorer shows a renamed call's arguments as JSON instead of code;
- the viewer playground replays a request with the tools `execute_python` and
  `return_result` (plus `python_cell` when the history calls it), so a renamed
  tool is missing from the replayed tool list;
- the ACP event bridges show no "Running Python" card for a renamed call;
- the ACP event bridges open a "Running Python" card for a call under a
  default name that the strategy rejects as an unknown tool, and the card
  stays open after the model retries under the configured name, until a turn
  fails or is cancelled or the session closes (this also happens without a
  rename, for a `python_cell` call under `CodeActStrategy` or an
  `execute_python` call under `CodeActV2`);
- the `nooa-bench` behavior analyzer does not count renamed calls as Python
  cells and does not analyse their code.

Recording the configured name on `ToolCallEvent` and in traces, so that these
readers recognise a renamed tool, is tracked in
[issue #789](https://github.com/NVIDIA-NeMo/labs-OO-Agents/issues/789).

### Recovering from a text-only CodeAct turn

CodeAct expects every model turn to call `execute_python` or `return_result`,
but models sometimes emit plain prose instead. NOOA keeps that original
assistant turn in history, then asks a configurable callback what to do:

```python
from nooa import CodeActStrategy, return_text_as_result, strategy


class Summarizer(Agent, llm=llm):
    @strategy(CodeActStrategy(on_text_only=return_text_as_result))
    async def summarize(self, text: str) -> str:
        """Summarize the text."""
        ...
```

`TextOnlyResponseAction` is the callback's return value; it is not passed to
`@strategy`. The wiring is:

1. `@strategy(...)` attaches a `CodeActStrategy` to the method.
2. `CodeActStrategy(on_text_only=handler)` registers a sync or async callback.
3. When a text-only response occurs, the handler receives a
   `TextOnlyResponseContext` and returns a `TextOnlyResponseAction`.

The default handler, `retry_text_only_response`, appends a model-visible
`Error` telling the model to use one of its tools and retries. The opt-in
`return_text_as_result` handler validates the bare text against the method's
return type. Custom handlers can return `TextOnlyResponseAction.return_result`,
`.retry`, or `.tool_calls`; all paths preserve the provider's original turn.

For example, an application can supply its own model-visible correction:

```python
from nooa import TextOnlyResponseAction, TextOnlyResponseContext
from nooa.events import Error


def require_tool(context: TextOnlyResponseContext) -> TextOnlyResponseAction:
    return TextOnlyResponseAction.retry(
        Error(content=f"Plain text cannot finish {context.call.method_name}; call a tool.")
    )


class Investigator(Agent, llm=llm):
    @strategy(CodeActStrategy(on_text_only=require_tool))
    async def investigate(self, question: str) -> str:
        """Investigate the question."""
        ...
```

## Strategy selection is not model selection

The strategy controls the interaction pattern. The LLM setting controls which
model performs it. You can change either independently:

```python
class ResearchAgent(Agent, llm=fast_llm):
    @strategy(PredictStrategy(), llm=accurate_llm)
    async def extract_claims(self, text: str) -> list[str]:
        """Extract independently verifiable claims."""
        ...
```

The `llm=` override also accepts a registry alias or model string
(``@strategy(PredictStrategy(), llm="gpt-5-mini")``) — resolved lazily on the
first call per instance, so declaring it constructs no client at import time.

LLM overrides may also be supplied per instance or per call. Keep model routing
out of the public method contract unless the application truly needs callers to
choose it.

## Prefill is a useful middle ground

Code before the final ellipsis runs deterministically before the first CodeAct
turn. Its variables and output become available in the REPL:

```python
async def review_open_items(self) -> str:
    """Review the open items and recommend the next action."""
    open_items = [item for item in self.items if item.is_open]
    ...
```

Use prefill to prepare inputs for one agentic task. Use a real Python
orchestrator when several agentic stages must run in a fixed order.

## Concurrency

Predict and CodeAct lock an agent instance while a generation call is active.
Calling several agentic methods concurrently on the same instance therefore
serializes by default. Create one agent instance per independent concurrent
task. Custom strategies can opt out of locking when they do not share mutable
runtime state. `DecideStrategy` does not lock, so decision calls on one
instance can run concurrently.

## Common mistakes

- Using default CodeAct for a simple typed classification.
- Choosing Predict for work that must call tools or inspect live objects.
- Increasing `max_iterations` instead of decomposing an oversized method.
- Passing configuration fields directly to a strategy constructor; advanced
  options belong in `CodeActConfig` or `PredictConfig`.
- Treating a strategy as part of the caller-facing API.

## Continue

- [Agents and methods](agents-and-methods.md)
- [Orchestration](orchestration.md)
- Runnable example: [strategy selection](../../examples/quickstart/04_strategies.py)
- Advanced reference: [`nooa-codeact-advanced`](../../skills/nooa-codeact-advanced/SKILL.md)
