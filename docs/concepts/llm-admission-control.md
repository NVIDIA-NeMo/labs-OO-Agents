# LLM admission control

`AdmissionControl` is an opt-in wrapper that places a ceiling on asynchronous
provider attempts. Calls above the ceiling wait before provider dispatch,
or reject when an optional pending limit is full, instead of producing an
unbounded burst at the inference gateway.

The base client and registry remain unchanged. Wrap a client only where a
particular application use needs admission control:

```python
from nooa.unifiedllm import AdmissionControl, AdmissionControlConfig, get_llm_client

base_llm = get_llm_client("reasoning-model")
llm = AdmissionControl(
    base_llm,
    AdmissionControlConfig(
        max_in_flight=16,
        concurrency_group="shared-inference",
        queue_timeout=30,
    ),
)
```

The built-in controller is process local. Multiprocess applications can wrap
each worker's client with a controller whose state is owned by a parent broker.

## Semantics

- `max_in_flight` limits simultaneous asynchronous provider attempts. It does
  not limit request rate or tokens per minute by itself.
- `concurrency_group` shares one ceiling across clients, model aliases, and the
  Chat Completions and Responses paths.
- Without an explicit group, the wrapped client's configured `api_base` is
  normalized and hashed into an opaque endpoint identity. Only wrapped uses
  participate; an unwrapped use of the same client remains unchanged.
- Waiters are admitted in FIFO order. `queue_timeout` raises
  `AdmissionTimeoutError` before provider dispatch and is not retried by the
  provider retry policy.
- Each retry reacquires capacity. Retry backoff does not hold a slot.
- CodeAct, CodeAct V2, and PurePython share `TERMINAL_LLM_ERRORS`, exported by
  `nooa.unifiedllm`: `ReasoningReplayError`, `AdmissionError` (including
  subclasses) and `SummarizationError` (see
  [Summarizing history](../summarizing-history.md)). These errors propagate
  unchanged from model-generation requests and prefill handlers instead of
  triggering another strategy acquisition, a context-window recovery or an
  `LLM API error` event. Applications can distinguish call-cap, admission-timeout,
  and unavailable-controller decisions and choose their own recovery. Ordinary
  provider retries and nonterminal prefill recovery remain unchanged, as do
  normal execution-cell error handling and sandbox exception transport.
- A queued cancellation removes the waiter. After dispatch, capacity remains
  occupied until the provider task exits, even if its caller is cancelled.
- Different concurrency, pending-queue, pacing, or cooldown settings for the same process-local
  group fail when the wrapper is constructed instead of depending on
  construction order.
- Synchronous `call()` is unchanged in this version.

## Bounded pending queues

Concurrency limits bound active attempts, not the number waiting for admission.
Use an optional `max_pending` to shed excess waiting work before provider dispatch:

```python
from nooa.unifiedllm import AdmissionQueueFullError

llm = AdmissionControl(
    base_llm,
    AdmissionControlConfig(
        max_in_flight=4,
        max_pending=16,
        concurrency_group="bounded-inference",
        queue_timeout=30,
    ),
)

try:
    result = await llm.acall(messages)
except AdmissionQueueFullError:
    # The application chooses whether to reject, defer, or retry later.
    # No provider request was made by this rejected acquisition.
    ...
```

- `None` (the default) preserves an unbounded pending queue. `0` permits only
  immediate admission; positive integers bound waiting attempts across the group,
  not per client. Booleans and negative values are rejected.
- Waiting for concurrency, pacing, cooldown, or an unconfirmed broker call-budget
  reservation counts as pending. Granted slots and broker offers already count
  against active capacity, not the pending allowance. FIFO order is unchanged.
- A full queue rejects immediately with `AdmissionQueueFullError`, not a queue
  timeout. It does not enter the FIFO queue, create a provider task, or consume
  the broker's total-call budget. An exhausted committed call cap still raises
  `AdmissionCallCapError` rather than a queue-full error.
- Cancellation or timeout removes a waiter and returns its pending position.
  Normal provider retries reacquire admission and can encounter a full queue.
  Queue-full errors are terminal through provider retries and CodeAct/Predict,
  including uncaught errors from nested generation in in-process or sandboxed
  cells and prefills. Applications choose their own overload response instead of
  automatic retries. Failed cells retain their captured output and error status
  in the trace.
  Cell code may explicitly catch a queue-full error and choose its own recovery.
- All process-local wrappers joining a group must agree on `max_pending`, just
  as they must agree on concurrency and pacing settings. With an injected
  controller, configure queue policy on the application-owned controller instead.

For multiprocess applications, configure the bound on the existing host-local
owner: `AdmissionBroker(max_in_flight=4, max_pending=16, max_calls=100)`.
Every connected worker shares those sixteen positions. Connection settings and
snapshots expose the owner's bound. Broker protocol version 4 adds the terminal
queue-full outcome: upgrade the owner and workers together and regenerate
connection settings. Mixed protocol versions fail closed before dispatch.

Queue-full observations use `outcome="queue_full"`, `queued=False`, and the
current pending depth, without counting the rejected acquisition as a waiter.
Configured bounds appear as `max_pending` in observations. Harness summaries
expose `harness.llm_queue.full_rejections` separately from timeouts and call caps.

This bounds the scheduler's pending queue, **not total application memory**.
Tasks, request bodies, upstream buffers, and broker connections/handshakes may
already exist before admission. Applications should also bound ingress and task
creation where needed. The broker remains host-local, not a multi-host limiter.

## Shared request pacing and overload cooldown

Concurrency alone cannot bound the rate of short provider attempts: four slots
with fast responses can still generate many requests each second. Add optional
pacing to the same admission group when the application knows the desired
request rate:

```python
llm = AdmissionControl(
    base_llm,
    AdmissionControlConfig(
        max_in_flight=4,
        concurrency_group="shared-inference",
        requests_per_second=2,
        max_cooldown=60,
        queue_timeout=90,
    ),
)
```

`requests_per_second=2` leaves at least half a second between admission grants,
across all clients sharing this group. It uses minimum spacing, so idle time
does not accumulate tokens for a later burst. Rate eligibility and concurrency
capacity are checked together: waiting for pacing or cooldown does not reserve
a concurrency slot. `queue_timeout` covers the entire admission wait, including
time spent waiting for rate eligibility or cooldown. Every NOOA retry passes
through admission again.

`max_cooldown` opts into sharing overload feedback. When a provider attempt
returns a structured HTTP 429, 503, or 529 error with a valid `Retry-After`
header, its permit reports the delay before releasing the concurrency slot.
Later admission grants for the group pause until the shared deadline. Reports
can extend that deadline; a shorter report never shortens an existing pause.
Existing grants, broker offers awaiting acknowledgement, and active provider
attempts are not revoked. An offer made before the feedback may finish its
handshake and dispatch during the pause; cooldown does not guarantee that all
new HTTP requests stop immediately. The original provider error still follows
the existing retry policy. Reporting also happens when retries are disabled or
a caller has cancelled while its provider task is still running. A feedback
failure does not replace the provider error; the built-in broker bounds its
feedback exchange to one second and closes a connection with an unconfirmed
response instead of reusing it.

The parser accepts positive RFC delta-seconds (unsigned ASCII integers) and
HTTP dates. Fractional, signed, nonfinite, malformed, expired, and nonpositive
values are ignored. No cooldown is inferred from an error message, and success
headers do not update the policy. SDK wrappers may retain the structured
headers in an underlying exception: parsing follows explicit causes or
unsuppressed contexts, with a limit of eight exceptions and cycle protection.
The nearest `Retry-After` field remains authoritative even when malformed; a
non-overload failure cannot inherit an earlier overload's headers.
The configured positive `max_cooldown` caps each reported delay. For example,
with `max_cooldown=60`, one `Retry-After` of one hour pauses the group for at
most 60 seconds. Repeated reports can still extend the overall pause. This cap
is an application tradeoff; resuming before the server's requested deadline can
still produce overload errors.

Both settings default to `None`, preserving concurrency-only admission. Pacing
and cooldown share the group's scope: one process for the built-in policy, or
the processes connected to one parent broker. A broker accepts the same optional
settings:

```python
with AdmissionBroker(
    group="analysis-run-123",
    max_in_flight=4,
    requests_per_second=2,
    max_cooldown=60,
) as broker:
    config = broker.controller_config(queue_timeout=90)
    # Pass config to every worker and wrap each worker's client as below.
```

External controllers retain the `AdmissionController.acquire(observer)` and
`AdmissionPermit.release()` contract. A permit may additionally implement
`CooldownAdmissionPermit`, whose async `cooldown(delay_s)` method records
feedback. A controller with release-only permits continues to work without
shared cooldown. The application owns the controller's policy and coordination;
adding pacing does not require wrapping the same client twice.

## Multiprocess application scope

An application that owns a group of child processes can run one parent broker
and pass its serializable controller configuration to every child:

```python
import asyncio
import multiprocessing

from nooa.unifiedllm import (
    AdmissionBroker,
    AdmissionControl,
    AdmissionControlConfig,
    BrokerAdmissionConfig,
    get_llm_client,
)


def child(config: BrokerAdmissionConfig) -> None:
    async def run() -> None:
        base_llm = get_llm_client("reasoning-model")
        llm = AdmissionControl(
            base_llm,
            AdmissionControlConfig(controller=config.controller()),
        )
        try:
            await llm.acall([{"role": "user", "content": "Analyze this target"}])
        finally:
            await llm.aclose()

    asyncio.run(run())


if __name__ == "__main__":
    context = multiprocessing.get_context("spawn")
    with AdmissionBroker(
        group="analysis-run-123",
        max_in_flight=4,
        max_calls=100,
    ) as broker:
        config = broker.controller_config(queue_timeout=60)
        workers = [context.Process(target=child, args=(config,)) for _ in range(8)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()

        print(broker.snapshot())
```

Here, `max_in_flight=4` applies across all eight children. `max_calls=100`
allows at most 100 provider attempts for the lifetime of that broker. It counts
attempts, including retries, after a client acknowledges receiving its lease;
it is not a successful-response counter. A disconnect before that
acknowledgement returns the reservation without consuming the call budget.

The broker binds only to a numeric loopback address (`127.0.0.0/8` or `::1`)
and grants FIFO, connection-scoped leases. It does not provide TLS, so both the
broker and its serializable controller configuration reject non-loopback hosts.
The queue deadline covers connection setup, protocol writes, and waiting for a
lease, including its acknowledgement exchange. It is an elapsed-time budget,
not a guarantee that available capacity will be acquired within that duration:
connection bursts or a delayed client event loop can exhaust it before provider
dispatch. Size the deadline for the application's connection and scheduling
costs, and bound upstream task creation as well as the broker's pending queue.
Increasing a deadline alone does not fix overload or connection churn.
A timeout or cancellation before admission closes the connection without
provider dispatch. If a child exits while holding a lease, its closed connection
returns the concurrency slot. The application must keep the parent broker alive
for the entire run. Restarting the same broker object creates a fresh bearer
token, so configurations from an earlier broker lifetime fail closed. Start
children with Python's `spawn` or `forkserver` context; do not start the broker's
background thread and then create children with `fork`.

The broker and its workers must use compatible protocol versions. This
feedback-capable protocol rejects older peers rather than silently ignoring
cooldown. Upgrade the owner and workers together and distribute fresh configs.

A controller reuses a bounded number of idle connections so a long run does not
consume one ephemeral TCP port per provider attempt. Idle connections expire
automatically; a longer-lived process can call `controller.close()` when it is
finished to release them immediately. Active permits remain valid until their
provider attempt exits, then close instead of returning to a closed controller.

`AdmissionControlConfig` accepts either a positive process-local
`max_in_flight` with optional pacing and cooldown settings, or an
application-owned `controller`. It rejects missing local limits and rejects
mixing a controller with local settings. Admission is
deliberately not a model-registry or `UnifiedLLM` construction property, so
route overrides cannot accidentally inherit a stale group and the same base
client can be wrapped differently for separate uses.

### Optional broker handshake deadline

An application can set `AdmissionBroker(handshake_timeout=10)` to bound an
unconfirmed lease exchange. The value must be a finite positive number of
seconds, or `None` (the default, preserving the existing unbounded behavior).
Choose a window that accommodates scheduling delays on the worker host; this
is an application resilience policy, not a production latency guarantee.

The single window starts when the broker begins sending an offer and covers
both client acknowledgements and the intervening broker writes. Waiting in the
FIFO queue is outside this window. A still-connected worker whose event loop
stops progressing can therefore lose its unconfirmed offer without blocking
healthy workers indefinitely. Expiry closes that connection and returns its
reservation without committing the call budget. The client normally receives
`AdmissionUnavailableError`; its own elapsed `queue_timeout` can instead
produce `AdmissionTimeoutError`.

Only the uncommitted exchange is timed. Confirmed leases, slow provider
attempts, and shielded work after caller cancellation are
never expired by this setting. A commitment already made is not refunded if a
client subsequently times out or disconnects. Authenticated idle pooled
connections and initial connections that have not requested an offer are also
outside this window. This does not bound connection counts or all broker memory.

This is an owner-only setting, not a field in the serialized worker configuration
or the model registry. It uses the existing wire protocol and failure outcomes;
there is no mixed-version protocol migration for this option. The broker event
loop must remain responsive for its deadline to run.

Configured attempts add an `llm.queue` event to the active trace span with the
group, outcome, queued flag, wait duration, queue depth, and limit. Generation
harness metrics aggregate admissions, queued attempts, call-cap and queue-full rejections,
timeouts, cancellations, unavailable-controller errors, maximum depth, and
wait-time statistics.

Pacing and cooldown waits contribute to the same queue wait observations. The
measured attempts are NOOA admission grants, not an exact count of HTTP requests
seen by a remote gateway. Provider SDKs may make their own retries inside one
NOOA attempt; disable such retries through supported provider configuration
when comparing wire request counts with admissions. Event-loop scheduling and
transport buffering can also change when an admitted attempt reaches the
gateway.

## Scope boundaries

The built-in wrapper controller is process local. If four child processes each
wrap their clients with a limit of five, the possible aggregate is twenty. The parent broker coordinates
clients that can connect to that broker, normally processes on one host. It is
not a multi-host distributed limiter. The broker serves active and waiting
connections as tasks on one background event loop, so queued bursts do not
create one operating-system thread per attempt. It remains application-scoped
rather than a long-term coordinator for an unbounded, multi-host swarm.

The application owns broker startup, shutdown, run identity, and configuration
distribution because it knows which workers belong to one run. NOOA owns the
provider-attempt hook, lease lifetime, errors, and observations. A host-wide or
distributed hard ceiling still requires a deployed coordinator, shared data
store, or gateway-side enforcement.

Pacing is a configured request-rate policy, not adaptive concurrency or a token
budget. Shared cooldown reacts only to the supported structured overload errors
and their `Retry-After` headers. Neither feature makes the parent broker a
distributed limiter or proves that remote model work stops when a worker
process exits.

LiteLLM 1.97 includes Router entry points for both Chat Completions and
Responses and has deployment-scoped parallel-request controls. This narrow
NOOA layer preserves direct `UnifiedLLM` paths while defining cross-alias
grouping, queue timeout, cancellation, and trace behavior. A future Router
migration should decide which of these contracts remains in NOOA.
