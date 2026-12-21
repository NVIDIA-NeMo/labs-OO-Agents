# LLM admission control

A limiter bounds how many calls run at once against one model endpoint, and
pauses that endpoint for everyone after a rate limit. It is optional: without
one, every `LLM` sends its calls as soon as they are made.

```python
from nooa.llm import ConcurrencyLimiter, load_llm

limiter = ConcurrencyLimiter(max_concurrent=4)
planner = load_llm("reasoning-model", limiter=limiter)
worker = load_llm("reasoning-model", limiter=limiter, reasoning_level="low")
```

Both models above share the same four slots: `load_llm` (and
`load_decision_model`) give the `LLM` a limiter key made of the adapter, the
endpoint address (without credentials, query or fragment) and the provider
model id. Models loaded for a different endpoint or model id get their own
slots in the same limiter.

## What the limiter does

- **Slots.** Each attempt of an async call (`LLM.acall`,
  `DecisionModel.adecide`) holds one slot of its key for the time the request
  is in flight. The wait between retries does not hold a slot. Blocking calls
  (`LLM.call`, `DecisionModel.decide`) bypass the limiter.
- **Cooldown.** When an attempt fails with `RateLimited`, the `LLM` calls
  `cool_down(key, seconds)` before it retries: every caller sharing the
  limiter waits until the pause is over before it gets a slot. The pause is
  the provider's `retry_after` when it sent one, otherwise the retry delay
  (see `RetrySettings`). A shorter cooldown never ends a longer one.
- **Retries** are the `LLM`'s, not the limiter's: `RetrySettings` sets how
  often `RateLimited`, `Transient` and `CallTimeout` failures are retried.
  When the retries are used up, the failure is raised to the caller.
- **Failures that end a call.** A failure the retries leave (a `ModelError`),
  and a `SummarizationError` (see
  [Summarizing history](../summarizing-history.md)), end the strategy's call:
  CodeAct and PurePython re-raise it, from model requests and from prefill,
  instead of sending another request. Predict handles one itself: an answer
  that does not fit the return type (`InvalidOutput`) is sent back with the
  validation error and its retry number, as CodeAct retries an invalid
  `return_result` (`PredictConfig.max_result_retries`; unset:
  `max_retries - 1` retries).

`ConcurrencyLimiter` is in-process: use one instance within one event loop.
It does not coordinate separate processes or hosts.

## Own limiters

A limiter is any object with the two methods of the `nooa.llm.Limiter`
protocol:

```python
from contextlib import AbstractAsyncContextManager


class MyLimiter:
    def slot(self, key: str) -> AbstractAsyncContextManager[None]:
        """Wait for a free slot for `key` and hold it for the `async with` block."""
        ...

    def cool_down(self, key: str, seconds: float) -> None:
        """Pause `key` for at least `seconds`."""
        ...
```

Implement it to share limits across processes (for example with a shared
store), or to apply quotas per key. An `LLM` built directly takes the
limiter and its key itself: `LLM(adapter, limiter=limiter, limiter_key="my-endpoint")`.
