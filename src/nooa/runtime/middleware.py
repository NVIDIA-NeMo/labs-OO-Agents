# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Middleware engine for intercepting model calls and code execution.

Register middleware via ``event_manager.intercept()``::

    agent.event_manager.intercept("llm_call", my_guardrail)
    agent.event_manager.intercept("decision_call", my_decision_policy)
    agent.event_manager.intercept("execute_python", my_sandbox)

Four hooks are available:

- ``agent_call``: wraps an instrumented async agent method (all turns, all code).
  Does **not** apply to sync methods, ``@no_trace`` methods, ``staticmethod`` /
  ``classmethod``, or methods inherited from non-Agent bases — see
  :class:`AgentCallContext`.
- ``llm_call``: wraps ``runtime.generate()`` (the LLM round-trip)
- ``decision_call``: wraps ``runtime.decide()`` (the decision-model round-trip)
- ``execute_python``: wraps ``runtime.execute_code()`` (in-process execution)

Each middleware is ``async def(ctx, nxt) -> result`` where *ctx* is a typed
context object and *nxt* calls the rest of the chain.

**intercept() vs on()** — both live on ``EventManager``:

- ``intercept("llm_call", fn)`` wraps a live operation (can transform / block)
- ``on("LLMResponse", fn)`` observes a recorded event (fire-and-forget, after
  the operation completes and the result is recorded)
"""

from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from nooa.agent import Agent
from nooa.decisions import DecisionRequest, DecisionResponse
from nooa.events import ExecutionResult
from nooa.llm import LLM, LLMRequest, LLMResponse
from nooa.runtime.actor import ActorRuntime

# Sentinel indicating that ``AgentCallContext.result`` has not been set yet.
# Distinguishes "middleware never ran the inner handler" from "method returned None".
_AGENT_RESULT_NOT_SET = object()

__all__ = [
    "MIDDLEWARE_AGENT_CALL",
    "MIDDLEWARE_LLM_CALL",
    "MIDDLEWARE_DECISION_CALL",
    "MIDDLEWARE_EXECUTE_PYTHON",
    "AgentCallContext",
    "AgentCallMiddleware",
    "AgentCallNext",
    "LLMCallContext",
    "LLMCallMiddleware",
    "LLMCallNext",
    "DecisionCallContext",
    "DecisionCallMiddleware",
    "DecisionCallNext",
    "ExecutePythonContext",
    "ExecutePythonMiddleware",
    "ExecutePythonNext",
]

# ---------------------------------------------------------------------------
# Middleware kind constants
# ---------------------------------------------------------------------------

MIDDLEWARE_AGENT_CALL = "agent_call"
MIDDLEWARE_LLM_CALL = "llm_call"
MIDDLEWARE_DECISION_CALL = "decision_call"
MIDDLEWARE_EXECUTE_PYTHON = "execute_python"

# ---------------------------------------------------------------------------
# Context objects (passed to middleware)
# ---------------------------------------------------------------------------


class AgentCallContext(BaseModel):
    """Context for ``agent_call`` middleware.

    Wraps the entire execution of an instrumented async agent method — all LLM
    turns, all code executions, the final return.

    .. warning::
       Coverage is narrower than "every agent method". Middleware is async and
       runs only in the wrapper the metaclass builds for traced async methods, so
       a method executes with no ``AgentCallContext`` ever created for it when it
       is any of:

       - synchronous (``def``) — cannot be wrapped by an async chain;
       - marked ``@no_trace`` and left unwrapped by the metaclass — a
         ``@no_trace`` method that is generated or carries ``@strategy`` keeps
         its async wrapper, and the middleware chain with it;
       - a ``staticmethod`` or ``classmethod`` — skipped as a non-plain function;
       - inherited from a base that is not itself an ``Agent``.

       This holds however the method is reached, including from generated CodeAct
       Python. Traced sync methods still emit agent-call events and spans; it is
       specifically the middleware chain, the part that can *block*, that does
       not apply.

       Declare a capability as a traced ``async def`` method to place it under
       middleware, or enforce the policy inside the method body. When
       ``agent_call`` middleware is registered, a ``RuntimeWarning`` names the
       uncovered methods the first time a covered method runs, and each
       traced sync method warns on its own first call.

    Attributes:
        agent: The agent instance.
        method_name: Name of the method being called.
        args: Positional arguments (excluding ``self``).
        kwargs: Keyword arguments.
        result: ``None`` on the way *in*; set to the method's return value
                by the innermost handler on the way *out*.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    agent: Agent | None = None
    method_name: str = ""
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = {}
    result: Any = _AGENT_RESULT_NOT_SET


class LLMCallContext(BaseModel):
    """Context for ``llm_call`` middleware.

    Attributes:
        request: The ``nooa.llm.LLMRequest`` about to be sent: the turns, the
                 tools, the tool choice and the output type. Middleware may
                 replace it (requests are immutable: build a new one, for
                 example with ``request.model_copy(update={"turns": ...})``).
                 Model settings are not part of a request; they belong to the
                 loaded ``LLM``. Hooks and middleware see the request before
                 the ``LLM`` applies its own history rule (for example the
                 notes that replace media the model cannot take).
        agent: The agent instance that owns the runtime.
        runtime: The ``ActorRuntime`` instance.
        client: The ``nooa.llm.LLM`` this call goes to, including method-level
                overrides. Read-only.
        context_view: Selected view for this invocation, or None for direct requests.
                      Informational; changing views requires a new assembly.
        event_ids: Ids of the events the view placed in ``request``. Middleware
                   that removes event content from the request updates it;
                   compaction trusts it to decide what a summary covers.
        response: ``None`` on the way *in*; set to the ``nooa.llm.LLMResponse``
                  by the innermost handler on the way *out*. Short-circuiting
                  middleware sets it itself. The runtime stores it as the
                  assistant turn afterwards.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    request: LLMRequest
    # Standalone strategy functions run through a minimal agent adapter, not
    # an ``Agent`` subclass, with the same runtime attributes middleware needs.
    agent: Any = None
    runtime: ActorRuntime | None = None
    client: LLM | None = Field(default=None, frozen=True)
    context_view: Any = Field(default=None, frozen=True)
    event_ids: frozenset[str] = frozenset()
    response: LLMResponse | None = None


class DecisionCallContext(BaseModel):
    """Context for ``decision_call`` middleware.

    Attributes:
        request: Effective decision request. Middleware may replace it.
        agent: The agent instance that owns the runtime.
        runtime: The ``ActorRuntime`` instance.
        client: Effective decision model for this call. Read-only.
        response: ``None`` on entry; set by the inner handler or by
            short-circuiting middleware.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    request: DecisionRequest
    # Standalone strategy functions run through a deliberately minimal agent
    # adapter rather than an ``Agent`` subclass, but expose the same runtime
    # attributes middleware needs.
    agent: Any = None
    runtime: ActorRuntime | None = None
    # A nooa.llm.DecisionModel, or any object with an async adecide(request).
    client: Any = Field(default=None, frozen=True)
    response: DecisionResponse | None = None


class ExecutePythonContext(BaseModel):
    """Context for ``execute_python`` middleware.

    Attributes:
        code: The Python source about to be executed (mutable).
        params: Keyword arguments forwarded to the underlying execution
                (builtins, validate, timeout, etc.).
        agent: The agent instance that owns the runtime.
        runtime: The ``ActorRuntime`` instance.
        result: ``None`` on the way *in*; set to ``ExecutionResult`` by the
                innermost handler on the way *out*.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    code: str
    params: dict[str, Any] = {}
    agent: Agent | None = None
    runtime: ActorRuntime | None = None
    result: ExecutionResult | None = None


# ---------------------------------------------------------------------------
# Typed signatures
# ---------------------------------------------------------------------------

AgentCallNext = Callable[[AgentCallContext], Awaitable[AgentCallContext]]
LLMCallNext = Callable[[LLMCallContext], Awaitable[LLMCallContext]]
DecisionCallNext = Callable[[DecisionCallContext], Awaitable[DecisionCallContext]]
ExecutePythonNext = Callable[[ExecutePythonContext], Awaitable[ExecutePythonContext]]

AgentCallMiddleware = Callable[[AgentCallContext, AgentCallNext], Awaitable[AgentCallContext]]
LLMCallMiddleware = Callable[[LLMCallContext, LLMCallNext], Awaitable[LLMCallContext]]
DecisionCallMiddleware = Callable[
    [DecisionCallContext, DecisionCallNext], Awaitable[DecisionCallContext]
]
ExecutePythonMiddleware = Callable[
    [ExecutePythonContext, ExecutePythonNext], Awaitable[ExecutePythonContext]
]
