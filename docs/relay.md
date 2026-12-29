# NeMo Relay integration design

Install with `uv sync --extra nemo-relay`. Use `install_nemo_relay()` for an
installation or `nemo_relay_scope()` for one run. The runnable example is
[`examples/quickstart/15_nemo_relay.py`](../examples/quickstart/15_nemo_relay.py).

```python
from nooa.nemo_relay_middleware import nemo_relay_scope

async with nemo_relay_scope(agent, "research"):
    result = await agent.research(topic)
```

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

## Lifecycle and observability

Cancellation cleanup is bounded. An operation closing invalidates its reference
table; callbacks continuing afterward cannot create new valid references.
Execution middleware sees original exceptions. Redaction is application policy:
Relay receives canonical opaque provider data as well as readable text. Scope-end
event sanitizers must cover raw data and derived
`category_profile.annotated_response` when both exist. Sanitize-response guardrails
affect observability; execution intercepts select the actual NOOA result.

`await export_nemo_relay_atif(exporter)` flushes events and formats sanitized ATIF.
It correlates uniquely identified provider calls and their observations, without
inferring ownership for missing/repeated IDs or host-generated prefills. Native
`exporter.export_json()` retains native placement. Schema validity alone does not
prove correct ownership. Snapshot reports in tool payloads and annotations retain
root-relative paths; a second display preview does not erase original cuts.

Same-task nested NOOA calls preserve their active stack. Task boundaries retain
saved NOOA trace parentage, without promising inheritance of every scope-local
registration. A native Relay scope B opened within a method applies to calls
awaited in that task. A child scheduled while B is active instead receives saved
NOOA propagation: its parent can be the NOOA method rather than B, and B's local
registrations need not follow it. Register workflow-wide policies globally.

## Preview configuration and verification

`TruncationConfig` exposes `relay_tool_preview_chars` (4096),
`relay_atif_preview_chars` (4096), `relay_demo_preview_chars` (120), and
`relay_inspection_format` (`nooa.snapshot.Limits` defaults). Consumers read
`effective(TruncationConfig)` at use time; method and agent overrides apply.

Native tests cover selected outcomes, provider continuation, reference identity,
replacement and release, concurrent scopes and cancellation. The opt-in test in
`tests/integration/test_nemo_relay_live.py` exercises real CodeAct/Predict calls,
cyclic values, replacement, error recovery, cache bypass and ATIF ownership.
