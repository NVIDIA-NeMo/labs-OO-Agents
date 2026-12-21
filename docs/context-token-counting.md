# Counting candidate model input

`count_context_tokens()` measures an already assembled `LLMCallContext`:

```python
from nooa import count_context_tokens

measurement = count_context_tokens(ctx)
measurement.tokens
measurement.source                 # "estimate" or "anchored_estimate"
measurement.anchor_tokens          # provider-reported input, or 0
measurement.estimated_tokens       # heuristic contribution
measurement.anchor_response_id     # response supplying the anchor, or None
```

The function does not send a request, assemble context, mutate history, check a
budget, reserve output tokens, or trigger summarization or eviction. Nothing in
the agent loop calls it automatically yet. It has no dependency on UnifiedLLM
or a tokenizer; it reads the call's messages, parameters, model identity and
anchor-validity flag.

## Anchor and heuristic

When `ctx.token_anchor_valid` is true, the latest non-error `LLMResponse` with
positive `usage.input_tokens` supplies the anchor, provided its `model_name`
matches the candidate model. The model comes from the call parameters or the
client's configured defaults/model. A different or unknown model forces a full
estimate; the function does not search past a newer measurement from another
model to find an older matching one.

The estimate is:

```text
provider-reported input + estimate(response itself and all subsequent messages)
```

The response itself belongs to the suffix because it was not part of its own
input. Provider-reported output tokens are not added: the count estimates the
response content actually present in this candidate. Cached input is already
included in normalized `input_tokens`, so it is not added again. Even an
anchored measurement is an estimate of the candidate, not a provider measurement
of a request that has not been sent.

Without a valid anchor, the whole input is estimated, including instructions,
messages, tool definitions and output schemas. The heuristic divides text and
JSON-structure character counts by four, rounding up. Framework response
metadata and cache-boundary markers are not input. Client input defaults are
included, with explicit call parameters taking precedence. Credentials,
sampling settings and output allowances are ignored.

## Explicit invalidation

`LLMCallContext.token_anchor_valid` defaults to true for append-only use. It is
an assertion supplied by the caller, not an edit detector. After compaction,
eviction, edits to previously measured input, or changes to instructions, tools,
output schema or provider route, set:

```python
ctx.token_anchor_valid = False
measurement = count_context_tokens(ctx)  # full heuristic estimate
```

Existing mutation paths do not maintain this flag automatically. Keep it false
on rebuilt candidates until a fresh provider measurement establishes an anchor
for the revised input. If validity is unknown, use false. Appending messages,
or editing only the suffix after the measured input, does not invalidate the
anchor; that suffix is re-estimated on each call.

Changing stored events or context declarations does not refresh an existing
`ctx.messages`: the runtime must assemble a new candidate before it can be
counted. Setting the flag alone does not rebuild anything.

## Tools and media

Tools may be schema dictionaries or objects exposing `name`, `description` and
`get_parameter_schema()`. Pydantic output classes are read through their
`model_json_schema()` method. Unknown payload objects raise `TypeError` instead
of silently disappearing or having their Python repr counted.

Media objects and recognized image/audio/video/file content blocks use a fixed
allowance of 1,200 tokens per attachment. Override it with
`count_context_tokens(ctx, media_tokens=...)`. Encoded bytes and URL lengths are
not tokenized, and no files or URLs are opened. This allowance is deliberately
rough: it does not account for resolution, duration, document pages or native
opaque replay state and cannot guarantee that a request fits a provider window.
