# Simplified NeMo Relay reference POC

## Research question

Can the existing NOOA middleware hooks integrate with Relay while letting
Relay's selected return value determine the outcome, without dropping opaque
model data or trying to protect NOOA from middleware decisions?

The durable contract is in [docs/relay.md](../../docs/relay.md).
This experiment uses Relay 0.11.2. It does not replace the production adapter.

## Experiment design

`adapter.py` registers experimental `llm_call` and `execute_python` middleware
through the existing event manager. It reuses the production method-scope
middleware; scope management is not redesigned here.

The LLM path sends complete ordered conversation parts, including native
provider extensions and replay scope. It reconstructs responses from the JSON
that Relay returns, including replacement responses when no model call occurs.
There is no original-object recovery or restriction on continuation count.

Relay's built-in OpenAI request codec preserves unfamiliar assistant messages
as `provider_native` values. Raw intercepts edit `request.content.messages`;
annotated intercepts edit the canonical message inside `message.value`.
The small custom response codec derives text, tool calls and usage for Relay's
normal response annotation and ATIF export. It does not rewrite execution data.

The Python path transports `ExecutionResult`, including stdout, errors, the
distinction between no return and returning `None`, and the CodeAct
`return_result()` signal. Relay's documented `nemo.relay.tool_result@1` wrapper
provides readable observation content alongside the execution data. Its
`result` controls execution; `content` is the display value. Middleware changing
both should update both explicitly.

Each operation owns a context-managed reference table. Native-compatible plain
scalars use explicit `json` envelopes. Other Python values, including lists,
dictionaries, custom classes and cyclic graphs, remain whole objects behind
unique UUID tokens with bounded `nooa.snapshot` previews. There is no recursive
object-graph serializer, pickle decoding or dynamic class import.

Relay may preserve a reference, select an earlier reference from the same
operation, or explicitly replace it with `{"kind": "json", "value": ...}`.
Application dictionaries with transport-looking keys remain ordinary data.
Preview edits do not mutate objects. Foreign or expired references raise lookup
errors. A closed table cannot create new references.

`callbacks.py` keeps the table open through callback cleanup and selected-result
decoding. It waits for cancellation initiated by native Relay rather than eagerly
cancelling a second time, which caused a reproduced race that interrupted
awaited `finally` blocks. There is one shared one-second cleanup grace period.
Repeated cancellation cannot extend it or replace an already propagating
cancellation. A new cancellation during otherwise normal cleanup propagates.
The table clears on success, callback/Relay/decoding errors and cancellation,
including when a callback fails to stop before the deadline.

## Key metrics

- Lossless provider-facing continuation after encoding and decoding.
- Callback execution counts and the response selected by Relay.
- Persistent Python state across CodeAct cells.
- Typed Predict results and inline CodeAct completion signals.
- Readable, schema-valid ATIF exports and correct observation ownership.
- Callback cleanup ordering on cancellation.
- Whole-object identity, cycles, foreign tokens and strong-reference release.

## How to run

From the repository root, with the Relay extra installed:

```bash
uv run --extra nemo-relay pytest -q experiments/relay_codec
uv run --extra nemo-relay python -m experiments.relay_codec.diagnose
```

The native checks use synthetic downstream responses; they do not call a model.
For actual model requests and Python execution:

```bash
NOOA_RUN_RELAY_CODEC_LIVE=1 uv run --extra nemo-relay pytest -s -m integration \
  experiments/relay_codec/test_live.py
```

The live test uses existing NVIDIA gateway credentials or `OPENAI_API_KEY`,
bound to their respective endpoints, without changing saved configuration.
`NOOA_RELAY_LIVE_MODEL` can select a model on that endpoint. Artifacts are written
to the pytest temporary directory printed by the test.

## Results summary

Measured with Python 3.13.16 and Relay 0.11.2 on 2026-12-17:

| Check | Result |
| --- | --- |
| Native adapter checks | 41 passed in 2.55 seconds |
| Signed thinking, tool signatures, encrypted reasoning | Same provider-facing continuation after round-trip |
| Replacement / callback bypass | LLM and Python replacement results accepted |
| Select first of two model callbacks | First result returned; both side effects remain |
| Sequential / concurrent callback selection | First live Python object selected; both executions' effects remain |
| Whole-object references | Identity, shared children and list/dictionary cycles preserved |
| Foreign / expired references | Lookup errors; no cross-operation aliasing |
| Strong-reference release | Weak-reference checks and table cleanup on every exit path |
| Exception handling | Relay can catch the original exception type and return a response |
| Concurrent live Predict + stateful CodeAct | Results 42 and 14; typed Predict results preserved |
| Live CodeAct result changed by Relay | Computed 10; caller received 99 |
| Live cyclic dataclass return | Exact existing agent object and its cycle retained |
| Live synthetic model response | Agent returned 123 without invoking the downstream provider hook |
| Final live test | Passed in 28.66 seconds |
| Final live ATIF | 9 model steps, 11 observations, 0 missing observation displays |
| Exported replacement display | One observation shows 99 |
| Official Harbor trajectory validation | Passed for the final live artifact |
| Live provider-observation ownership | 0 observations on the wrong provider step |
| Deterministic interleaved native ATIF | 1 of 2 observations attached to the wrong model step |
| Cancellation / `wait_for` timeout | Awaited cleanup finishes before reference expiry |
| Uncooperative cleanup | Caller exits after the one-second grace period; table cleared |
| Additional native stress checks | 50 cancellation races and 50 concurrent result selections passed |

The double-cancel race and repeated-cancellation message replacement were
reproduced before fixing them. Focused native regression tests cover both.
The saved diagnostic now reports awaited callback cleanup complete when the
caller returns. The native ATIF diagnostic still reports misattribution.

## Impact and remaining work

The main control-flow change works: decode Relay's return instead of ignoring it
and returning the most recently captured context. Cached or synthetic responses
can continue the agent if they conform to the documented data format. Earlier
executions and their history/state changes remain real; no rollback is attempted.

A production migration could remove public-message equality recovery,
unsupported-cache errors, and callback exception masking/restoration. The native
response codec and result wrapper replace some custom display formatting. The
prototype does not demonstrate that the entire integration will be smaller:
execution-result encoding and local references add their own code.

These limits remain explicit:

- Canonical assistant messages are opaque to generic normalized text editors.
  Such middleware needs to understand the parts format. The built-in request
  codec preserves data; it does not supply semantic editing of NOOA parts.
- `tool_schemas` and `output_schema` are inspection fields in this prototype.
  Edits do not rebuild the executable tools or output class. Request model and
  header edits also do not reconfigure NOOA's selected client/transport.
  Serializable sampling parameters are propagated.
- Python references are valid only within one operation. They cannot be reused
  from a durable cache or from an exported trajectory. Whole-object references
  preserve arbitrary Python graphs without making them a portable JSON format.
- Callback invocations still share the live NOOA context. Middleware authors
  own retry, concurrency and ordering effects; this is not a transactional API.
- Stalled callbacks may continue after the bounded cleanup deadline, but cannot
  issue valid new references. Their state effects remain real.
- Native ATIF ownership still needs correction for interleaved calls. The
  existing formatter cannot simply be deleted, and needs to understand the
  new response representation if this prototype is adopted.
- Response model/usage/generation data and local parsed/SDK objects are carried;
  response event bookkeeping is newly constructed. The response annotation
  currently omits cost estimates, even though execution data retains them.
- Relay's sanitize-response guardrails change telemetry, not execution returns.
  Execution intercepts are the API for replacing the result. Exception text is
  not masked by this adapter; applications choose their Relay redaction policy.

This is a tested POC for the new contract, not the production migration. The
response codec and native result wrapper replace some presentation code, while
the smaller callback helper remains necessary for ordinary lifecycle correctness.
The POC does not establish a large reduction in total code size.
