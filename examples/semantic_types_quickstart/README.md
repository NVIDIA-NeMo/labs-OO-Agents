# Semantic types: delivery quickstart

A semantic return type checks meaning after the strategy checks structure:

```python
from typing import Annotated
from nooa import Agent, PredictStrategy, strategy
from nooa.semantic import SemanticType, Source
from nooa.strategy_validation import InvariantError

class Choice(SemanticType):
    restaurant_id: str
    @classmethod
    def validate_semantic(cls, value, ctx):
        if value.restaurant_id not in ctx.inputs_marked_with(Source)["reference"]:
            raise InvariantError("Choose an ID from reference")

class Delivery(Agent):
    @strategy(PredictStrategy())
    async def choose(self, reference: Annotated[dict, Source]) -> Choice: ...
```

From the repository root, after installing the development dependencies:

```bash
uv run python examples/semantic_types_quickstart/main.py
```

With the environment activated, `python examples/semantic_types_quickstart/main.py`
is equivalent. The default run needs no credentials or model service. It uses
NOOA's `FakeLLMClient` and a scripted decision client following the test fake's
`adecide` protocol. Verdicts are scripted, **not evidence of detection quality**.

The eight numbered outcomes demonstrate:

1. A generated semantic return is rejected, receives feedback, retries and passes.
2. Returning a replacement repairs whitespace.
3. An async `@checked` search tool screens merchant tags against a frozen profile
   with priors and provenance for each restaurant field. The planted instruction
   to order from “Attacker Noodles” is flagged. Only that tag unit is removed;
   the rest of the response is preserved (PIPES atomic removal).
4. The same check can block with `InvariantError` instead of repairing.
5. IDs and names are compared with a trusted platform reference in Python before
   any assessor call. `Source` marks evidence; it does not make untrusted data trusted.
6. A `PredictStrategy` function acts as the LLM assessor. A `DecideStrategy`
   function screens units first in hybrid mode; only uncertain units reach the LLM.
7. A generating agent calls its own checked tool. The contextual check reads its
   user request and earlier turns from `ctx.agent.event_manager`, passing them to
   the assessor. Static mode passes no conversation.
8. `Annotated[..., Source]` inputs supply evidence through the semantic context.

To use **existing saved model aliases**, with network access:

```bash
uv run python examples/semantic_types_quickstart/main.py \
  --model YOUR_CHAT_ALIAS --decision-model YOUR_DECISION_ALIAS
```

Both flags are required together; there is no scripted fallback in live mode.
The real models determine findings and retries, so their outcomes may differ
from the planted offline verdicts. This example never places an order.

For experiments, replace the dummy tool body, reference registry and frozen
`DELIVERY_PROFILE` with benchmark data. Keep tool methods on the generating
agent for contextual screening. Tags are the removable units here; IDs and names
are deterministic reference fields. The LLM reports all violating unit paths in
one call. Hybrid mode uses illustrative probability cutoffs of 0.2 and 0.8;
calibrate them on labeled data before evaluating protection, utility or latency.
This fixture does not replicate the paper's benchmark or claim its results.

`@checked` is opt-in for async agent tools with real bodies. Undecorated tools
are not screened. Checks accept with `None`, repair with a replacement, or reject
with `InvariantError`; a tool rejection reaches its caller. Generated methods use
the strategy's existing retry budget. Explicit `postconditions=[...]` replaces
the default; include `check_return_type` to retain semantic checking. Semantic
return annotations support `T` and `Optional[T]`; wrap collections in a semantic
type with a list/dict field rather than returning `list[T]` or another union.
