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

if not flush_traces():
    raise TimeoutError("Trace export did not finish; retry before inspecting the file")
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

Archived-original counts also distinguish `Task`, `PythonOutput`, `Other`,
and unknown event kinds. Recovering a task prompt therefore appears separately
from recovering a tool observation. These are fixed categories; custom event
type names and event text are not exported. Older captures have unknown kinds.
Summary markers and active events are excluded, duplicates within a read count
once, and conflicting kinds for one returned identity count as unknown.
The breakdown covers collected references only; omitted references stay
explicit. A `PythonOutput` return does not establish that its contents are
relevant, correct, delivered to a model, or used to answer the question.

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

New-summary creation reuses its required provenance reads to prepare bounded,
detached child identities and its sequence before changing the archive. It
adds no diagnostic-only child reads and holds no capture lock during storage
reads. A rejected archive-status write omits that child's reference instead
of claiming it was archived; the report marks the reference graph incomplete.
Same-range rewrites are observed after the stored text is updated; a no-op is
observed after resolving the existing range. Neither same-range path emits a
new Summary notification. If creation fails after reservation, that unexported
operation counts as omitted rather than reporting a successful compaction.
The same applies when a summary disappears before a same-range rewrite: the
failed operation leaves an explicit sequence gap, and the report remains readable.

After storage succeeds, diagnostic exports wait until every participating
type/wildcard notification finishes, including synchronous nesting and workers
with propagated context. A returning parent does not seal another worker's
still-active notification window. The last notification owner drains the shared
completions; this does not make the parent wait for an unfinished worker.
Export cleanup preserves a notification's original exception. Subscriber reads
retain their observed sequence. Synchronous export can still delay an operation's
return after notification; unrelated application tracing is not deferred.

If a handler starts another compaction, it also reuses required provenance
reads rather than adding storage I/O to the outer notification. Child
identities already captured before notification are not re-read if a
subscriber changes or clears the archive.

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
If code continues a different trace while retaining the observer, operation
rows stay on their actual exported trace. They do not increment the original
trace's recorded-operation count: its scope shows omissions, and rows on the
continued trace have unverified scope coverage. No cross-trace linkage is inferred.

The JSONL and portable-journal file exporters in one process share locks per
stable target file, including relative, symbolic and configured hard-link
aliases. JSONL exporter shutdown stops accepting new exports and waits up to
30 seconds for active appends. A timeout raises and restores admission;
overlapping lifecycle calls are serialized.

Reconfiguration constructs every candidate processor before changing the
provider. It then gates complete span-end dispatches, waits up to 30 seconds
for admitted dispatches, flushes adopted batch queues, and reserves idle
synchronous JSONL exporters. Preparation or preflight failure preserves the
old processor list. Waiting sampled spans resume on that list after refusal,
or on the complete replacement list after commit. Existing tracers and live
spans retain the same dispatcher. When first attaching NOOA to an externally
configured provider, finish externally running processor callbacks before
attachment; the gate cannot account for dispatches already in progress before
it was installed. Direct calls to individual SDK processors bypass this gate.
For a concurrent SDK dispatcher, admission stays active until every submitted
span-end callback completes, even when an earlier callback raises; the original
failure is then reported after its siblings finish.
Retries share an unfinished batch flush, but require another flush if span
dispatch reopened since that flush started. A previous drain cannot acknowledge
spans admitted after a refused switch.

Commit publishes the complete processor tuple before any terminal SDK shutdown
flag is set. If subsequent retirement raises, the replacement stays active;
the exception carries a note explaining that state. Span dispatch resumes
before retirement starts, and idle-file reservations are released before shutdown
callbacks, so old shutdown code can emit spans to the replacement
and a slow shutdown does not itself block span-end dispatch. The reconfiguration
call still waits for shutdown code and holds its lifecycle lock. Failed cleanup
is retained and retried after the next replacement commits, or during provider
shutdown; cleanup success is not a prerequisite for a later replacement. Provider
shutdown also tracks failed live processors. Cleanup retries the processor unless
an SDK batch is known terminal and can only retry cleanup at the exporter.
Concurrent SDK dispatchers retain parallel shutdown and track each failure.
An adopted terminal batch with an active worker or queued spans remains tracked
as unfinished cleanup until it has stopped and drained, including foreign
exporters without a shutdown-status property.
A successful
switch closes the retired JSONL exporters before announcing the replacement
destination. Pass fresh exporter instances when retrying.

`flush_traces(timeout_millis=30000)` returns whether the flush completed. The
deadline includes time spent waiting for the lifecycle lock; a positive remainder
below one millisecond permits a nonblocking SDK attempt without rounding the
deadline upward. `False` means callers should retry before relying on complete
trace files. With no tracing provider, there is no pending work and it returns
`True`.

On an already enabled provider, `enable_tracing()` registers hooks in the calling
context before attempting a replacement. A reported retirement failure therefore
keeps that context instrumented while the committed replacement remains usable.

Rejected-candidate cleanup attempts to release worker threads and journal
subscriptions.
Successful reconfiguration revokes each retiring journal writer's admission
before publishing the replacement processor tuple. Later model-message callbacks,
including those with captured writer references, cannot write to the old journal
while earlier retirement work is delayed. A refused preflight leaves old journal
admission open. Appends admitted before commit can finish normally.

Journal shutdown revokes writer references already captured by callbacks and
waits up to 30 seconds for admitted writes; a timeout keeps the writer revoked
and direct shutdown reports the unfinished drain. Rejected-candidate cleanup
suppresses cleanup errors to preserve the original rejection: an admitted
journal write can therefore finish after rejection without that caller receiving
the cleanup timeout. Revocation still prevents new appends and unregisters the
candidate's callback. Construction starts the journal subscription,
so a candidate can receive records before reconfiguration is called. After
successful refusal cleanup, captured callbacks cannot append to that rejected
destination.
Only one preflight SDK flush per processor can remain outstanding after a
handoff timeout; later attempts wait on it with their own deadlines. Completed
flushes are removed, so work queued later receives a fresh flush. A provider
flush counts lifecycle-lock acquisition against its requested timeout and passes
only the remaining budget to the SDK; the SDK or exporter can itself ignore
that timeout.
Journal callbacks serialize block deduplication per writer, so a blocked
callback can delay other sessions using that writer. Callback registry updates
do not hold that I/O lock.
A stalled file does not hold a cross-session I/O
lock against concurrent exports to other files. This is not general resource
isolation: same-file writes remain serialized, a single multi-session export
batch is processed in order, and custom processors/exporters or the filesystem
can introduce their own blocking. Changing links or renaming targets during an
active write is not coordinated; this is not a cross-process file-locking
protocol. File-lock entries are reclaimed after use.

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
