# NeMo Relay integration design

This is the design contract for the simplified integration being explored in
`experiments/relay_codec/`. It describes the intended behavior; the production
adapter has not yet migrated to this contract. The experiment README records
implementation coverage and measured results.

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
canonical representation must understand its format.

Relay provides the codec extension mechanism. Its built-in request codec can
preserve unfamiliar messages as `provider_native`. A small NOOA response codec
derives normalized text, calls and usage for observability and ATIF. Derived
inspection views do not become a second execution result.

The complete event archive, agent and runtime objects need not be sent to Relay.
Only the conversation and operation inputs being used by the intercepted call
belong at this boundary. Executable tools and output-model classes remain local;
their schemas can be exposed as JSON. Routing and schema edits require explicit
translation into the underlying client contract; merely exposing them does not
implement those edits.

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

Use Relay's native result wrapper for readable tool observations. Its `result`
is execution data and `content` is presentation. Middleware changing both
updates both explicitly. Native ATIF still misattributes observations in some
interleaved sequences, so verified attribution corrections remain necessary.
Schema validation alone does not establish correct call/observation ownership.

The accepted scope behavior is documented separately in the current
`nemo_relay_scope()` API: isolated task boundaries preserve trace parentage but
do not transfer every scope-local registration. Shared policies should use the
supported shared registration mechanism. The adapter does not promise stronger
inheritance than Relay provides.

## Criteria for adopting the POC

The POC should demonstrate lossless provider continuation, authoritative Relay
returns, identity-preserving local references, isolated concurrent operations,
bounded callback cleanup and reference release. Verification includes native
Relay tests, real CodeAct and Predict runs, and ATIF schema and semantic checks.
Code size is a measurement, not a reason to drop these ordinary lifecycle and
serialization responsibilities.
