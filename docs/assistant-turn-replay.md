# Assistant turns, persistence, and reasoning replay

The provider-independent `nooa.llm.LLMResponse` contains an immutable `output`,
normalized `usage`, `model_name`, and live `parsed` and `raw_response` objects.
`output` is an `Output` turn with ordered `Text`, `Reasoning`, `ToolCall` and
supported media parts, plus an opaque `replay_scope`. Append that turn to the
next `LLMRequest.turns`; preserve the original turn for faithful replay.

```python
from nooa.llm import LLMRequest

reply = await llm.acall(LLMRequest(turns=turns))
turns = (*turns, reply.output)
```

## Ordered parts and native data

Part order preserves the grouping returned by the provider. A part's optional
`native` field carries provider continuation data such as encrypted reasoning,
signed thinking or thought signatures. The loaded LLM's adapter interprets it;
framework renderers and Relay pass it through without interpreting it.

`Output.replay_scope` identifies its producing adapter, endpoint and model. The
LLM compares scopes to decide whether native state can be replayed. Portable
parts remain usable with another model; incompatible native state and media
are omitted by the LLM's replay handling. Preserving a turn does not guarantee
a provider cache hit.

Response and output models are frozen. Construct a new typed `Output` to edit
parts, and clear incompatible native state and replay scope when changing
provider-owned content. `parsed` is a live validated result, not another text
representation: an author replacing output must remove or replace a stale
parsed value as well. Dumps exclude live `parsed` and SDK `raw_response` data.

## Stored events and middleware

NOOA's durable `nooa.llm_types.LLMResponse` event is distinct from the provider
response. It keeps the assistant turn and generation metadata in event history;
the runtime translates between stored events and typed LLM requests. Applications
change request context through a `ContextView`, not by building a second history.

Relay receives a complete canonical typed request and response through an
explicit codec. Opaque fields survive that boundary. Live parsed objects, SDK
objects and media use operation-local references, which preserve identity until
Relay selects an outcome and decoding finishes. See [Relay integration](relay.md).

A complete model response has no provider finish-reason field. Refusal raises
`nooa.llm.Refused`; output exhaustion raises `OutputLimit`. Both expose a partial
response as `.partial` when one is available. Middleware may handle these
exceptions or replace results under its normal execution contract.
