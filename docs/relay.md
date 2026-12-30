# NeMo Relay integration design

Install with `uv sync --extra nemo-relay`. Use `install_nemo_relay()` for an
installation or `nemo_relay_scope()` for one run. The runnable example is
[`examples/quickstart/15_nemo_relay.py`](../examples/quickstart/15_nemo_relay.py).

```python
from nooa.nemo_relay_middleware import nemo_relay_scope

async with nemo_relay_scope(agent, "research"):
    result = await agent.research(topic)
```

## Relay 1.x design choices

The integration targets `nemo-relay>=1.0.1,<2`. These choices use the released
Python SDK's behavior and keep NOOA's existing hooks and typed codecs.

| Decision | Why |
| --- | --- |
| Fork the native stack at every run and method entry | `fork_scope_stack()` retains ancestor identities and local registrations while isolating later stack changes. Propagation-only reconstruction loses local rules and subscribers. |
| Keep operation-local `LocalValues` and `_nooa_context` | Relay's execution context is copied JSON with a 16 KiB limit, not storage for live cyclic objects, media or a selected callback's Python context. |
| Keep bounded callback cleanup | Cancelling the native Python awaitable can return while the callback is still awaiting its `finally` cleanup. References must survive that cleanup until it finishes or the grace period expires. |
| Leave execution context and stage controls application-owned | No concrete consumer needs an automatic duplicate metadata channel or default stage suppression. Relay's native options remain available. |
| Keep canonical response JSON authoritative | Observability annotations are derived views, not a second editable answer. Normalized PII editing cannot safely rewrite this custom Python response codec. |
| Build native response annotations directly | Preserve ordered reasoning, known usage and cache-write counts without inventing a provider format or treating unknown costs as zero. Relay's codec still normalizes tool arguments for observability. |

Applications configuring Relay plugins should also review the
[1.0 migration guide](https://github.com/NVIDIA/NeMo-Relay/blob/1.0.1/docs/about-nemo-relay/migration-guides.mdx).
Response and tool caching moved from `adaptive` into the external
`nvidia.response_cache` plugin; NeMo Guardrails also uses an external plugin.
Use compatible plugin versions. NOOA installs neither plugin by default.

## Responsibility boundary

NOOA owns the agent, Python namespace, event history, context view and loaded
LLM. Its existing `llm_call` and `execute_python` hooks translate operations to
Relay and decode Relay's selected outcome. Execution middleware may edit requests
and results, skip execution, handle exceptions or invoke the continuation more
than once. Calling that continuation performs real work: Python state and
history changes persist even if middleware selects a different result. Authors
own retries, concurrency, replacements and their consequences; the adapter does
not roll back work or override deliberately handled exceptions.

Model, endpoint, credentials, reasoning settings and HTTP headers belong to the
loaded `nooa.llm.LLM`, not to an `LLMRequest`. The adapter does not expose client
credentials or add per-request routing controls. Relay's request `headers` are
telemetry metadata; editing them does not configure the loaded HTTP client.
Choose model configuration with `load_llm()` and NOOA's supported model selection.

## Typed request and response wire

An LLM operation carries `request.content.request` and
`request.content.event_ids`. The request encodes the public `nooa.llm.LLMRequest`:

- `turns`: typed instructions, input, output and cache-boundary turns. Assistant
  output preserves ordered parts, opaque `native` data and `replay_scope`.
- `tools`: descriptions, JSON schemas and operation-local references to their
  parameter models.
- `output_type`: an optional model reference and schema.
- `tool_use` and `cache_key`: the typed request's execution/cache controls.

Middleware removing represented history also updates `event_ids`; NOOA does
not infer compaction coverage from edited text. Schemas are inspection data:
editing one alone does not reconstruct executable Python or a Pydantic class.

The selected response contains `output` (an `Output` with `kind: "output"`,
`parts` and `replay_scope`), `usage`, `model_name`, and envelopes for live `parsed`
and `raw_response` objects. A synthetic text result can return:

```python
{"output": {"kind": "output", "parts": [{"kind": "text", "text": "answer"}]},
 "model_name": "relay-replacement"}
```

This is one authoritative output. Derived text/tool views used by observability
are not another execution result. When editing `output.parts`, remove `parsed`
or replace its envelope with a matching parsed value. Middleware authors own
that consistency. A provider refusal raises `nooa.llm.Refused` with an optional
`.partial` response; it is not represented by a finish-reason field.

Python requests carry `code` and enveloped `params` for a complete cell. Execution
middleware can intentionally edit validation/restriction controls too. The native
`nemo.relay.tool_result@1` wrapper carries bounded `content`, `is_error` and a
`result` execution record with enveloped returned values, error, defined methods,
output, flags and media. A completion signal is
`{"kind": "return_result", "result": <envelope>}`. To replace a CodeAct completion
with 99, set its `result` to `{"kind": "json", "value": {"result": 99}}` and update
the presentation. Malformed results follow ordinary decoding/validation errors.

## Local Python values

Live objects and cyclic graphs are held strongly in a reference table local to
one Relay operation. Envelopes distinguish preservation from replacement:

```python
{"kind": "python_ref", "id": "unique-token", "preview": "..."}
{"kind": "json", "value": {"replacement": 42}}
```

Bounded previews use `nooa.snapshot`; `preview_metadata` records whether they
were cut and why. Editing a preview does not mutate its object. There is no pickle decoding or object reconstruction from previews.
References from every callback remain valid until Relay selects and decodes its
outcome and callback cleanup ends. Unknown, foreign or expired tokens fail lookup.
The optional `_nooa_context` field on a response or tool wrapper references its
completed context without a preview. Selecting that result selects its context;
a synthetic result omitting it uses the input context. The entire history,
agent and runtime are not serialized as inspection data.

These payloads are not durable cache records. Cross-operation caches must store
a JSON-portable replacement, omit `_nooa_context` and omit or replace every
`python_ref`, including `parsed`, `raw_response` and media references. Request
model/tool references also vary between operations; cache authors must choose
their own stable keys. NOOA provides no automatic cache serialization or Python
state replay.

## Lifecycle and observability

Cancellation cleanup is bounded. An operation closing invalidates its reference
table; callbacks continuing afterward cannot create new valid references.
Execution middleware sees original exceptions. Redaction is application policy:
Relay receives canonical opaque provider data as well as readable text. Scope-end
event sanitizers must cover raw data and derived
`category_profile.annotated_response` when both exist. Sanitize-response guardrails
affect observability; execution intercepts select the actual NOOA result.

Normalized PII redaction is unsupported for the custom Python response codec.
When requested, Relay's native fail-closed behavior omits the affected
observability payload; it does not sanitize or replace the actual NOOA result.
Use supported raw JSON redaction or scope-event sanitizers for canonical data,
and cover derived annotations too when they are present. The adapter adds no
second redaction editor. Applications own their execution context and enabled
Relay stages.

`await export_nemo_relay_atif(exporter)` flushes events and formats sanitized ATIF
for display. Relay owns call IDs, call/observation placement, invocation metadata
and ancestry. NOOA preserves that structure: it does not infer ownership,
reparent observations, reconstruct calls or deduplicate records. Formatting only
bounds readable tool results and retains existing snapshot cut reports.

Relay 1.0.1's native exporter can misattribute interleaved tool calls and lose
observations when IDs collide. The NOOA formatter does not repair those upstream
limitations or recover observations absent from native export. Concurrent ATIF
is useful for inspection, but schema validity does not establish correct
ownership or complete observations. Use sequential executions when evaluating
call/result linkage. The formatter preserves native reasoning and usage.

## Scope forks and task entry

Every managed root and traced async method binds a native `fork_scope_stack()` before
pushing its own scope, including same-task nested calls. Forks preserve ancestor
scope identities, local guardrails, redactors and subscribers without emitting
duplicate ancestor lifecycle events. Each branch's stack and registration
membership can then change independently. Callback objects retain their shared
state; a fork does not clone application objects.

The snapshot is taken at **NOOA entry**, not when an asyncio task is scheduled.
A native scope pushed onto an inherited stack before the child enters NOOA can
therefore be visible to the child. Applications needing creation-time membership
can capture their own native fork before scheduling:

```python
import asyncio
import nemo_relay

nemo_relay.get_scope_stack()
with nemo_relay.use_scope_stack(nemo_relay.fork_scope_stack()):
    task = asyncio.create_task(agent.research(topic))
result = await task
```

Use a fresh fork for each concurrent operation and keep inherited ancestor scopes
open until its work finishes. NOOA installs no task factory or scheduling hook.
`fork_asyncio_context()` is a different native API: it reconstructs propagation
parentage and does not transfer local registrations.

## Preview configuration and verification

`TruncationConfig` exposes `relay_tool_preview_chars` (4096),
`relay_atif_preview_chars` (4096), `relay_demo_preview_chars` (120), and
`relay_inspection_format` (`nooa.snapshot.Limits` defaults). Consumers read
`effective(TruncationConfig)` at use time; method and agent overrides apply.

Native tests cover selected outcomes, provider continuation, reference identity,
replacement and release, concurrent scopes and cancellation. The opt-in test in
`tests/integration/test_nemo_relay_live.py` exercises real CodeAct/Predict calls,
cyclic values, replacement, error recovery, cache bypass, sequential ATIF call/result linkage and preservation of native concurrent ATIF structure.
