# NeMo Relay integration design

Use `install_nemo_relay()` to register middleware or `nemo_relay_scope()` to
register it for one run. Install the optional dependency with
`uv sync --extra nemo-relay`. The complete runnable example is
[`examples/quickstart/15_nemo_relay.py`](../examples/quickstart/15_nemo_relay.py).

```python
from nooa.nemo_relay_middleware import nemo_relay_scope

async with nemo_relay_scope(agent, "research"):
    result = await agent.research(topic)
```

## Responsibility boundary

NOOA owns the live agent, Python namespace, event history and model client.
Its existing `llm_call` and `execute_python` middleware hooks connect operations
to Relay. The integration does not introduce another hook mechanism.

The adapter encodes operation inputs, invokes Relay and decodes the outcome
selected by Relay. Relay execution middleware can modify requests and results,
skip execution, handle exceptions or invoke the continuation more than once.
A decodable replacement can continue the agent without invoking the original
operation.

Calling the continuation performs real work. Python state and history changes
persist even when Relay selects a different result. Middleware authors own the
consequences of retries, concurrency, ordering and replacement. The adapter does
not roll back work, limit invocation counts or override deliberately handled
errors. Invalid returned data raises ordinary decoding or framework validation
errors.

## Conversation data and codecs

Conversation messages include their ordered text, reasoning and tool-call
parts, opaque provider continuation fields, replay scope and finish reason.
These fields can be serialized to JSON and restored using the existing hook.
Their opacity is not a reason to remove them or prevent middleware edits.

Keep one authoritative representation. Do not store independently editable
copies of the same answer in both `content` and `parts`. Middleware editing the
canonical representation must understand its format. When editing response
`parts`, remove `parsed` or replace its envelope with the matching new parsed
value; NOOA does not infer whether a preserved parsed object is now stale.

Request intercepts edit canonical JSON directly. A small NOOA response codec
derives normalized text, calls and usage for Relay observability and ATIF.
Generic middleware expecting assistant messages with only `content` needs to
understand the ordered-parts format. Derived inspection views do not become a
second execution result.

The complete event archive, agent and runtime objects need not be sent to Relay.
Only the conversation and operation inputs being used by the intercepted call
belong at this boundary. The optional `_nooa_context` field on an LLM response or
tool wrapper holds an opaque operation-local reference to its completed context,
without an inspection preview. Selecting that result selects its context; a
synthetic result can omit the field to use the input context. The adapter does
not serialize the entire history or runtime. Executable tools and output-model
classes remain local; their schemas are exposed as inspection data. Model routing and HTTP-header
edits are forwarded to the effective client; that client and context view remain
the objects selected by NOOA.

## Wire format and request edits

An LLM request exposes these authoritative fields:

| Location | Meaning |
| --- | --- |
| `request.headers` | HTTP `extra_headers`, including edits and deletions |
| `request.content.model` | Model override for the effective client |
| `request.content.messages` | Conversation dictionaries, canonical assistant parts and cache markers |
| `request.content.params` | Parameter names mapped to JSON/reference envelopes |
| `request.content.event_ids` | History IDs represented by the messages, used by compaction |
| `request.content.schemas` | Descriptive tool/output schemas; edits here do not change execution |

Typed cache boundaries use the reserved message envelope
`{"kind": "nooa.cache_boundary", "value": {...}}`. An ordinary dictionary that
resembles a cache marker remains an ordinary message; only a transported typed
boundary is restored as `CacheBoundary`.

Named client credentials stay local, but arbitrary headers (including custom
credential names) are visible to Relay. Register an observability sanitizer for
your application's names before exporting events:

```python
import nemo_relay


def sanitize_headers(request, context):
    private = {"authorization", "x-service-token"}
    headers = {k: v for k, v in request.headers.items() if k.lower() not in private}
    return nemo_relay.LLMRequest(headers, request.content)


nemo_relay.guardrails.register_llm_sanitize_request("private-headers", 10, sanitize_headers)
```

This supported request sanitizer edits emitted start-event data; the provider
still receives the execution request. Routing edits can reuse credentials held
by the effective client. Middleware authors must choose destinations accordingly.

Middleware removing history content also updates `event_ids`; NOOA does not infer compaction coverage from edited text.
Parameter edits and deletions replace the explicit per-call parameters. Client
defaults still apply through normal NOOA client behavior. Executable `tools` and
`output_model` values use local references; retaining, omitting or selecting
those values controls execution. A schema alone cannot recreate Python code or
a model class.

The returned LLM object carries `parts`, `replay_scope`, `finish_reason`,
`provider_finish_reason`, `model_name`, normalized `usage`, generation metadata and envelopes for live
`parsed` and `raw_response` values. A synthetic response can omit optional
fields. For example, a Predict method expecting `{"answer": 42}` can consume:

```python
{"parts": [{"kind": "text", "text": '{"answer": 42}'}]}
```

Python requests expose `code` and `params`, with an envelope for each parameter.
They represent a complete cell, not each helper called inside that cell.
Execution parameters, including validation/restriction controls, are intentionally
mutable: execution middleware owns those edits. They are not a security boundary
against that middleware. The returned native `nemo.relay.tool_result@1` wrapper contains:

- `content`: bounded readable presentation.
- `is_error`: whether the cell failed or was cancelled.
- `result`: the execution record, including `has_return`, enveloped
  `returned_value`, `stdout`, `stderr`, `error` and `defined_methods`, plus
  ordinary flags and media fields. A `return_result()` signal is represented as
  `{"kind": "return_result", "result": <envelope>}`.

To replace an inline CodeAct completion with 99, an execution intercept can set
that signal's `result` to `{"kind": "json", "value": {"result": 99}}` and update
the presentation. A malformed result raises the usual decoding/validation error.

## Local Python values

Python execution can return arbitrary live objects, including cyclic graphs.
Some LLM results also carry live parsed or SDK objects. JSON cannot recreate
these objects or preserve their identity in general.

Use a reference table local to one intercepted Relay operation:

- Give each reference a unique opaque token. A token from another operation
  must never resolve accidentally to a different object.
- Hold the whole Python value strongly. Do not walk arbitrary object graphs to
  invent a general-purpose serializer. Defined JSON fields remain JSON.
- Expose a bounded inspection preview through `nooa.snapshot`. A preview is not
  executable data; editing it does not mutate the original object.
- Relay may return the reference or explicitly replace it with JSON data.
  Tagged envelopes distinguish transport instructions from application data.
- Keep references from every callback invocation until Relay has selected its
  outcome, the selected outcome is decoded and callback cleanup has finished.
  Then release the table, including on exceptions and cancellation.
- Unknown, foreign or expired tokens raise ordinary lookup errors. References
  are not durable cache entries or replayable trajectory data.

Conceptually:

```python
with LocalValues() as values:
    async def execute(request):
        result = await next_nooa_hook(decode_request(request))
        return encode_result(result, values)

    selected = await execute_relay_with_callback_cleanup(execute)
    result = decode_result(selected, values)
return result
```

The returned envelope distinguishes preservation from replacement:

```python
{"kind": "python_ref", "id": "unique-token", "preview": "..."}
{"kind": "json", "value": {"replacement": 42}}
```

There is no pickle decoding, dynamic class import or reconstruction from a
preview. References preserve the original object; replacements go through the
normal NOOA result contract.

## Lifecycle and export correctness

The adapter must balance its registrations and scopes and handle ordinary
cancellation. Native Relay cancellation can return before Python callbacks
finish awaited cleanup, so callback lifetime management remains necessary.
Cleanup must be bounded when callbacks do not cooperate. Closing an operation
invalidates its references; callbacks continuing beyond that boundary cannot
create new valid references.

Relay's sanitize-response guardrails affect telemetry. Execution intercepts
control the result returned to NOOA. Original exceptions should remain visible
to execution middleware; applications choose their Relay redaction policy.

Use `await export_nemo_relay_atif(exporter)` to flush events and obtain readable
ATIF. The helper uses sanitized data and correlates unique model-issued call
IDs to repair native interleaved observation placement. It does not guess
ownership for missing/repeated IDs or host-generated prefill cells. Direct
`exporter.export_json()` retains native placement. Schema validation alone does
not establish correct call/observation ownership.

Relay receives opaque provider data as well as readable text. Sanitization is
application policy. Scope-end event sanitizers cover both raw canonical data and
the derived `category_profile.annotated_response`; sanitizing just one copy can
leave the other in telemetry. Returning `None` from a sanitize-response guardrail
omits its observability payload without changing the actual operation result.

The accepted scope behavior is documented separately in the current
`nemo_relay_scope()` API: isolated task boundaries preserve trace parentage but
do not transfer every scope-local registration. Shared policies should use the
supported shared registration mechanism. A native Relay scope B opened inside a
NOOA method is visible to calls awaited in that same task. A child scheduled
while B is active inherits the saved NOOA propagation context instead: its parent
can be the NOOA method rather than B, and B's scope-local registrations need not
follow it. The adapter does not promise stronger inheritance than Relay provides.

## Validation

The native Relay suites cover lossless provider continuation, authoritative
returns, reference identity and release, concurrent operations, cancellation,
registration and scope restoration. Run `uv run --extra nemo-relay pytest`.
The opt-in live test in `tests/integration/test_nemo_relay_live.py` covers actual
CodeAct/Predict calls, a cyclic live object, replacement results and cache bypass.
Its artifacts are also checked for ATIF schema and model/tool ownership.

## Preview configuration

Relay reader-facing budgets are `TruncationConfig.relay_tool_preview_chars`
(tool presentation, default 4096), `relay_atif_preview_chars` (exported
observations, 4096), and `relay_demo_preview_chars` (quickstart console, 120).
`relay_inspection_format` is a `nooa.snapshot.Limits` value with the standard
inspection defaults. Consumers read the active config with
`effective(TruncationConfig)`; normal method and agent overrides apply.
