# Summarizing history

Long-running agents collect more history than fits in a model request.
`TokenBudgetSummarizer` keeps it in check: when a request gets too large, it
replaces older events with a short summary written by the same model.

```python
from nooa.agents import TokenBudgetSummarizer
from nooa.config.summarizer_config import TokenBudgetConfig

TokenBudgetSummarizer.install(
    agent, config=TokenBudgetConfig(max_tokens=80_000, preserve_recent=10)
)
await agent.aclose()  # at shutdown, before closing the shared model client
```

`TokenBudgetConfig` also sets how long a summary may be: `summary_window_fraction`
(default 0.25) is the share of the model's usable input window one summary may
use, and `quote_max_chars` (default 4,000) is the length above which a quoted
user message may be shortened. The fraction is an upper bound on purpose, with no
fixed cap: a checkpoint quotes user messages word for word, and on a long task in
a large window those quotes can be long. `target_chars` is only used when the
model's window is unknown (about four characters per token); when the window is
known, the fraction supersedes it.

## How it works

1. **Trigger.** After each model response, the summarizer compares the
   request's actual input tokens with `max_tokens`. Below the limit, nothing
   happens.
2. **What gets summarized.** Every stored event except the `preserve_recent`
   newest ones. The range is fixed before the request is sent, so events from
   the current turn are never included. Earlier summaries in the range are
   folded into the new one.
3. **Writing the summary.** The agent waits while the summary is written,
   in one of two ways:
   - If the request just sent already contains all of those events (the
     default views always do), the summarizer resends it with one added
     instruction, "summarize events X to Y" (and the text of
     `summary_instructions` if it is set; see below). The provider can reuse
     its cached copy of the request, so this is cheap. Tools in the request are
     never run.
   - Otherwise it sends a separate request to the same model, built from the
     stored events.
4. **Applying it.** Before the agent's next turn, the summary replaces the
   events, but only if they have not changed in the meantime. The originals
   are archived, not deleted: `self.events` can still read them.

The summary can be plain text, one `return_result` call holding a nonempty
string, or, for CodeAct v2 agents such as Atom, one `python_cell` (or
`execute_python`) call whose code is only `return_result(Done(message="..."))`
or `return_result("...")` with a string literal. Such calls are parsed as data,
never executed. If the summary that reuses the parent request answers with any
other tool call, or its result is not a nonempty string, it is asked once more
with the same messages and tools but tool use forbidden
(`tool_use="must_not"`, sent as `tool_choice="none"` where the API has it). That
retry changes the request, so the provider may not reuse its cached copy.

## When a summary fails

If a summary comes back empty, incomplete or fails, history stays unchanged
and the summarizer logs a warning.
After two failures in a row, automatic summaries pause, with a warning, to
avoid paying again and again for unusable summaries. The pause counts calls
that would have been summarized: 2 after the second failure, then 4, 8 and so
on up to 32. A successful summary resets it. The pause warning names the
reason for the last failure.

To stop the agent at the first failed summary, set `on_failure="raise"`:

```python
from nooa.errors import SummarizationError

TokenBudgetSummarizer.install(
    agent, config=TokenBudgetConfig(max_tokens=80_000, on_failure="raise")
)
try:
    await agent.run(task)
except SummarizationError as error:
    ...  # error.__cause__ is the failed summary request; history is unchanged
```

The method call that sent the over-budget request ends with
`SummarizationError`. Strategies do not retry it, and the runtime's request
recoveries (for example the context-window recovery) do not handle it. When
that method was called from a cell of another method, the cell gets the error
like any other exception and the outer method continues. The outer method
ends with `SummarizationError` only when a summary of one of its own requests
fails. When prefill code called that method, the error ends the outer method
at once, as the other terminal errors do (see
[LLM admission control](concepts/llm-admission-control.md)). The
option covers the summary request and the check of its reply, including the
retry with `tool_choice="none"`: a summary counts as failed only when its last
attempt fails. If the
summarizer cannot prepare the events to summarize (this can happen with a
custom view), it only logs a warning, sends no summary request and does not
count a failure. The default,
`on_failure="warn"`, keeps the behaviour described above.
`SummarizationConfig(on_failure=...)` sets the same option for interactive
agents.

In both modes, the harness metrics of the method call record the failures as
span attributes:

| Attribute | Value |
|-----------|-------|
| `harness.summarization.failures` | number of failed summaries |
| `harness.summarization.failure_details` | the error chain of each failed summary; a long one keeps its start and its end (the innermost cause), and the warning log has it whole |
| `harness.summarization.pauses` | number of times summaries paused after two or more failures in a row |

## Summary instructions

`summary_instructions` in `TokenBudgetConfig` (default `None`) is text added
after the built-in instruction, in both ways of writing the summary. Use it for
what your task must keep, for example the rules an agent has learned and the
attempts that failed, or file paths and decisions. The built-in instruction
stays, because it says what to summarize, how to format the result and how long
it may be (see `summary_window_fraction` at the top of this page). The text is
sent as one more user message, the last one of the summary request; the retry
with tool use forbidden sends it too. Text that is only whitespace counts as
unset.

```python
TokenBudgetSummarizer.install(
    agent,
    config=TokenBudgetConfig(
        max_tokens=80_000,
        summary_instructions="Keep every rule you have learned and every attempt that failed.",
    ),
)
```

The extra message comes after the reused request's prefix, so a reused request
can still be served from the provider's cache. `SummarizationConfig`, which
`install_summarizer` reads, has the same field and passes it to
`TokenBudgetConfig`.

## Custom views

The summarizer works on stored history, not on what a view sends, so it works
with any view. A custom view decides whether to show the summary.

One summary can cover several method calls. Its `related_call_ids` lists all of
them, so a view that filters with `call.id in event.related_call_ids` keeps the
summary, including what it says about the other calls. If a view must only
ever show one call's information, it should leave out summaries that cover
other calls, or use `MethodSummarizer`, which summarizes one call (with the
calls nested in it) at a time.

## Middleware

The summarizer trusts `LLMCallContext.event_ids` to know which events a request
contains. Middleware that removes events from a request must update
`event_ids`; otherwise those events are archived without being summarized.
Summary requests also pass through middleware (`summary_fork_active()` is true
for them); middleware must not remove the events being summarized from them.

## Testing

The regular test suite covers this offline. A paid live test,
`tests/integration/test_summarizer_live.py`, checks a real summary end to end.
Run it with `NOOA_RUN_SUMMARIZER_E2E=1` and the `release-gate-openai` and
`release-gate-anthropic` model aliases configured. Without them, it is skipped,
and a skip does not count as a pass.
