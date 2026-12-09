# Tracing

NOOA traces the program's call tree, not only the messages sent to an LLM. A
trace can connect a Python orchestrator to nested agentic methods, model calls,
generated-code cells, helper calls, and external tools.

## Start with the development viewer

From a repository checkout:

```bash
uv run nooa start-dev
```

The viewer listens on port 5001 by default. When an agent starts and the viewer
is reachable, tracing is enabled automatically.

Agents that do not configure tracing explicitly send traces to the reachable
viewer automatically. The tracing quickstart intentionally configures a durable
journal exporter instead, so run it in another terminal and then import its
output:

```bash
uv run python examples/quickstart/06_tracing.py
uv run nooa import-traces traces/quickstart-06-journal
```

Refresh the viewer after the import. Calling `enable_tracing(...)` replaces the
automatic exporter configuration; it does not send to both destinations unless
both exporters are supplied. Automatic tracing is a development convenience.
If the viewer is not reachable, there is no automatic file fallback.

## Write durable traces explicitly

For tests, benchmarks, and unattended runs, configure a file exporter:

```python
from nooa.tracing import enable_tracing, exporters, flush_traces

enable_tracing(exporters=[exporters.jsonl("traces")])

# Run the agent.

flush_traces()
```

JSONL traces can be archived, imported into the viewer, or inspected by other
OpenTelemetry-compatible tooling. Set a stable session ID when an evaluation
harness must associate files with a particular task.

### Journal calls from clients that bypass LiteLLM

`exporters.journal_file(...)` and the live viewer's journal record each model
call's messages through LiteLLM callbacks. A `UnifiedLLM` subclass that talks to
its model server directly (for example Gym's policy client) records its calls
with `journal_llm_call` once the response arrives:

```python
from nooa.tracing import journal_llm_call

response = LLMResponse(parts=parts, usage=usage, model_name="gym-policy")
journal_llm_call(
    model="gym-policy",
    messages=messages,             # the list acall() received, as is
    response=response,             # None records a failed call's prompt
    latency_ms=elapsed_ms,
    extra={"response_id": raw.id}, # stored on the call record
)
```

It writes to every installed journal sink (journal file, live viewer) and does
nothing without one. The session defaults to the current trace session. Each
call gets an `LLM` span of its own (`llm_call`) under the current span, the way
the LiteLLM instrumentor nests `litellm.acompletion` under `generation`; the
viewer shows journal messages only on `LLM` spans, one call per span. A client
that already runs inside its own `LLM` span is linked to that span, and
`span_id=` links the call to any span. Inside a NOOA turn it uses the context
the runtime rendered for the call, so the record matches the LiteLLM path. It
never raises.

Use `exporters.journal_file` by itself for such runs. It keeps every span
(LLM spans lose their message attributes) and adds the journal. Don't add
`exporters.jsonl` next to it. The viewer doesn't dedupe span ids: when both
copies end up in one imported file, every span shows up twice. When they stay
in separate files, `nooa import-traces` imports `<session>.jsonl` and then
skips `<session>.nooa.jsonl` because the session already exists, so the
journal is lost.

## What appears in a trace

All agent methods are traced by default, including regular Python methods and
private methods. Common span types include:

| Span | Meaning |
|---|---|
| `method.<name>` | One agent method call |
| `generation` | One strategy execution |
| `litellm.acompletion` | One provider call |
| `code_execution` | One CodeAct Python cell |
| `method_call.<name>` | Generated code calling another agent method |
| `tool_execution.<tool>` | An external tool invocation |

Parent-child nesting follows the Python call hierarchy. That makes a
deterministic outer workflow just as important to observability as its LLM
steps.

## Events and traces are different views

Events are the agent's working history and may be shown to later model turns.
Traces are the operational record of how the program executed. A trace includes
timing and nesting that the agent does not need in its prompt.

Use events for conversational memory and agent-visible feedback. Use traces for
debugging latency, retries, tool calls, generated code, and control flow.

## Diagnose compaction and archived-event reads

Ordinary traces show executed code and model calls. To follow successful
compactions and the original events returned by the public EventsApi, opt in
around a finite unit of work:

```python
from nooa.tracing import context_diagnostics, enable_tracing, exporters, flush_traces

enable_tracing(exporters=[exporters.jsonl("traces")])

with context_diagnostics():
    result = await agent.task()

flush_traces()
```

The scope adds `context_diagnostics` and `context_operation` spans to ordinary
tracing. It does not replace `self.events`, change its documentation, add model
calls, or change compaction policy. Without a recording tracer it is a no-op.
It works with `exporters.journal_file(...)` instead of `exporters.jsonl(...)`
too; do not export both to the same imported session.

Inspect the exported file with the existing Trace Explorer:

```bash
uv run trace-explorer traces/SESSION.jsonl --context-diagnostics
uv run trace-explorer traces/SESSION.jsonl --context-diagnostics --json
```

The report also works with portable `SESSION.nooa.jsonl` files. It reads their
OTLP spans and skips typed journal records; it does not reconstruct messages.
The Python API returns the same information:

```python
from nooa.trace_explorer import TraceExplorer

trace = await TraceExplorer.from_file("traces/SESSION.jsonl")
data = await trace.get_context_diagnostics_data()
print(await trace.get_context_diagnostics())
```

### What the report can establish

Each capture lists successful compactions (`create`, same-range `rewrite`, or
`noop`), public `get`, indexing and `query` operations, and logical request
boundaries in recorded order. Batch reads are one operation. A missing `get`
returns zero references; failed all-or-nothing indexing records an error with
no returned references. Membership checks, `keys()`, and direct backend reads
are not evidence returns and are not observed.

References carry event IDs, tags, archive status and whether the returned event
is a Summary. Compactions record their immediate children, allowing the report
to follow observed nested-summary relationships without scanning the archive
recursively. Archive IDs are capture-local, so agents with overlapping tags
remain separate. The report counts repeated archived-original returns across
operations, not duplicate entries within one batch.

For each operation, the report identifies the next recorded request for that
archive. Each request marks the start of a logical call, before middleware
and any recovery retries; it is not a per-attempt or post-middleware payload
observation. Recovery inside that call does not create another request row.
It links requests to existing `llm_call` spans by trace ID, generation ID and
turn number, not timestamp proximity. Missing identities or ambiguous matches
stay unknown, including unnumbered requests from non-traceable strategies.
If the input scan is limited, call links and their measurements stay unknown:
an unscanned competing match cannot be excluded.
The call table references existing logical-call usage and latency;
it is not a provider-attempt ledger and does not add token totals. Missing
usage stays unknown, and a normalized cache-read zero does not establish that
the provider explicitly reported zero cache hits.

### Limits and interpretation

The added metadata contains no source text, summary text, query string,
generated code, or model response. Event identities are still identifiers:
applications should not encode sensitive text in IDs or tags. Existing tracing
exporters retain their own content-recording behavior; this scope is not a
redaction layer for the rest of the trace.

Collection is bounded by `TruncationConfig.trace_context_max_operations`
(default 1,000 per scope) and `trace_context_max_refs` (default 32 per
operation). The config in force is read at each operation, honoring the usual
method, instance and class overrides. For example, configure the agent with
`truncation=TruncationConfig(trace_context_max_refs=64)`. The operation budget
is shared across callers in that scope; a later operation is recorded only if
its sequence fits its currently effective budget. These settings also bound
retained report rows/references; report generation outside an agent uses the
defaults. Omitted operations and references are counted explicitly.
The reference setting has a protocol maximum of 100,000, shared with the
reader's work cap, so validated collection settings cannot produce an
operation that exceeds the reader's reference bound.

New-summary creation prepares bounded child identities and its sequence before
changing the archive, without holding the capture lock during storage reads.
Same-range rewrites are observed after the stored text is updated; a no-op is
observed after resolving the existing range. Neither same-range path emits a
new Summary notification. If creation fails after reservation, that unexported
operation counts as omitted rather than reporting a successful compaction.

After storage succeeds, diagnostic exports wait until every participating
type/wildcard notification finishes, including synchronous nesting and workers
with propagated context. A returning parent does not seal another worker's
still-active notification window. The last notification owner drains the shared
completions; this does not make the parent wait for an unfinished worker.
Export cleanup preserves a notification's original exception. Subscriber reads
retain their observed sequence. Synchronous export can still delay an operation's
return after notification; unrelated application tracing is not deferred.

If a handler starts another compaction, its diagnostic-only child lookups are
omitted and counted rather than adding storage I/O to the outer notification.
That capture's reference graph is explicitly partial; required application
reads still execute normally. Child identities already captured before
notification are not re-read if a subscriber changes or clears the archive.

Await child tasks within the scope. A child that outlives it is not part of
that sealed observation window. Nested scopes are independent captures, not
duplicate records in their parent. A scope opened and closed within a Summary
handler can successfully return events yet omit those read rows: their queued
completion runs after that scope has sealed. The report records the expected
operation and omission, not a false absence of reads. Its trace context detaches
immediately; the scope span's export also waits for notification, with its end
timestamp anchored to lexical scope exit. Nonrecording scopes queue no export.
As an internal work bound, each notification window admits at most 128 recording
scopes, including empty ones. Excess scopes still run their bodies, but start no
diagnostic span and do not spill observations into a parent capture. Such work
has no capture coverage; a report does not certify these untraced scopes.
Nonrecording scopes return their admission slots.

Threads participate only when the Python context is propagated (for example,
`asyncio.to_thread`); those observations
reserve metadata and update counters under the capture lock, but export spans
outside it. Counter sealing does not wait for an in-flight operation export:
unfinished operations count as omitted, and late success/failure cannot change
the sealed counters. Outside notification, ending a scope exports its own span
synchronously and can delay scope exit, including behind a serialized operation
write. A late operation span can still arrive, so that report remains partial.
Other threads and separate processes need their own scope. No cross-process
coordination is introduced.

### Exporter lifecycle contracts

Exporter configuration has three phases: **stage → commit → drain**. Staging
can roll back without changing the selected routes. Commit revokes old admission
and publishes the replacement under the same short locks; if interrupted after
revocation starts, it completes publication before propagating the interruption.
Drain runs outside those locks, with unfinished cleanup retained by the provider.

| Boundary | Guarantee |
| --- | --- |
| Staging | Failed construction/activation cleans up only new processors and unadopted journal registrations. Retained exporters remain selected. Nested configuration from a setup hook is rejected, and an owner closed during setup cannot publish new routes. |
| Admission | Removed selections reject new spans and journal records at cutover. HTTP sends register completion ownership before releasing journal admission, even before their worker starts. Already admitted work may finish; a stale destination snapshot cannot admit work after revocation. |
| Publication | Old processors become provider-owned retirements before their routes disappear. File or HTTP I/O never runs under the journal membership lock. Replacement publication does not wait for retired I/O. |
| Flush | Captures current and retired selections and covered work once. The chosen processor mode determines whether an SDK queue must drain; a file-exporter subclass may still use batching. File and HTTP journal checkpoints exclude later records, and one remaining timeout is shared across the covered waits. |
| Retirement | Failed/interrupted cleanup remains reachable by later shutdown, including across explicit reinitialization. SDK shutdown return alone is not completion if a tracked export or journal record is still running. |
| Reentrancy | Exporter callbacks may revoke admission but cannot synchronously join their own or another callback's work. A subsequent **non-reentrant** shutdown is required to drain deferred cleanup and admitted portable-journal appends. |

Public exporter overrides still run through their captured generation/checkpoint.
An inherited SDK no-op flush is success; explicit `False` remains failure.
Custom exporter instances, including subclasses with their own lifecycle, cannot
be reselected while an earlier selection still owns teardown: use a fresh instance
or wait for retirement. Exact built-in generation-aware types support re-selection.

HTTP journal flush returns `False` if covered sends are still pending at its
deadline; completion means the local workers exited, **not** successful remote
delivery. HTTP journal shutdown retains its bounded 30-second wait. Pending work
remains tracked if that expires. A custom SDK/exporter that ignores its timeout
cannot be forcibly preempted. Shutdown does not wait for unfinished model calls
or promise atomic call records, and cutover does not losslessly reroute dispatch
already in progress. Process termination or repeated interruptions can still
prevent cleanup; a recovered caller should invoke non-reentrant shutdown again.
HTTP completion accounting ignores copied parent-process workers after a fork;
this does not make reusing an inherited active provider, or forking a
multithreaded application, generally safe.

JSONL and portable-journal writers share process-local locks per stable target,
including relative, symbolic and configured hard-link aliases. Unrelated files
do not share an I/O lock; same-file writes remain serialized, and a multi-session
batch is processed in order. Changing links/renaming active targets, cross-process
locking, and blocking introduced by custom exporters or the filesystem are not
coordinated. File-lock entries are reclaimed after use.

### Capture completeness

Capture counters and reference checks distinguish complete metadata *within
the observed public-API window* from partial or unverified metadata. Sampling,
export loss, missing scope records, collection limits, and report limits can
leave that window incomplete. The reader rejects conflicting or damaged
diagnostic metadata, including detectable SDK attribute cuts. A next-request
link stays unknown if an operation sequence is missing before its candidate;
links within a fully observed interval remain available. It scans at
most 100,000 already-loaded spans; the ordinary tolerant, in-memory file
loader is not a streaming or whole-file completeness validator.

**An API return does not prove model delivery, use, or correctness.** A report
cannot infer why compaction happened, whether an answer is right, or whether
retrieval saved tokens. Absence of recorded reads is not proof that no other
retrieval path was used. Use the recorded sequence to locate the prompt or
execution boundary to investigate next.

## Keep important work inside the trace boundary

Logic inside agent methods becomes part of the nested call tree. Significant
preprocessing performed in a module-level `main()` helper does not. Put
meaningful workflow steps in agent methods or explicitly instrument the
application layer when you need them represented.

You can exclude a noisy method without changing its behavior:

```python
from nooa import no_trace


class AgentWithUtility(Agent, llm=llm):
    @no_trace
    def frequent_utility(self) -> int:
        return 1
```

## A practical debugging loop

1. Inspect the rendered prompt for missing or duplicated information.
2. Inspect the method span and its child generations.
3. Check validation errors and model retries.
4. Open generated-code cells and their stdout or stderr.
5. Follow nested method and tool spans to the first incorrect boundary.

This is usually more informative than expanding the prompt and trying again.

## Continue

- [Architecture](../architecture.md)
- [Orchestration](orchestration.md)
- Runnable example: [tracing](../../examples/quickstart/06_tracing.py)
- Detailed reference: [`nooa-capturing-traces`](../../skills/nooa-capturing-traces/SKILL.md)
