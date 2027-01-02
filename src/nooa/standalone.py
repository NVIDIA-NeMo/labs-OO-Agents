# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone generation functions — LLM-powered functions with no agent state.

A standalone generation function is an async function decorated with ``@strategy``
that has no ``self`` parameter.  Each call gets a fresh agent stub (no shared state,
history disappears after the call).  Context blocks can be supplied via the decorator:

    @strategy(CodeActStrategy(), ScopedContext(context={"role": "expert"}), llm=llm)
    async def summarise(text: str) -> str:
        \"\"\"Summarise {text} in one sentence.\"\"\"
        ...

    result = await summarise("long article...")

Design constraints:
- No doc(self) / system_prompt — framework_blocks is empty.
- No persistent state — EventManager and ContextManager are fresh each invocation.
- History disappears — each call uses its own agent instance.
- Full strategy support — same CodeActStrategy / PredictStrategy machinery as agents.
- exec_globals correctness — the stub agent class is rooted in the function's own
  module so ``filter_module_globals`` exposes the caller's types to generated code.
"""

import contextvars
import inspect
import types
from collections.abc import Callable
from functools import wraps
from typing import Any

# Set by ``install_atif`` to allow the standalone wrapper to cascade an active
# ATIF exporter onto the fresh child agent's EventManager. Without this hook,
# events fired inside a ``@strategy(...)`` function called from an instrumented
# agent would silently bypass the parent's trajectory.
#
# Type-annotated as ``Any`` to avoid an import cycle: ``nooa.atif``
# would import this module via ``standalone`` users, and adding a reverse
# import here would create a cycle.
_atif_exporter_var: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "_atif_exporter_var", default=None
)

# Cache of per-module _StandaloneAgent subclasses, keyed by module __name__.
# Each subclass has __module__ set to the function's module so that
# ActorRuntime.execute_code's filter_module_globals picks up the right symbols.
_agent_cls_cache: dict[str, type] = {}


def _get_agent_cls(module_name: str) -> type:
    """Return a _StandaloneAgent subclass whose ``__module__`` is *module_name*.

    The class is cached so we never create more than one per module.
    """
    if module_name in _agent_cls_cache:
        return _agent_cls_cache[module_name]

    from nooa.config import TruncationConfig
    from nooa.context_blocks.render_config import RenderConfig
    from nooa.runtime.actor import ActorRuntime
    from nooa.runtime.context_manager import ContextManager
    from nooa.runtime.event_manager import EventManager
    from nooa.runtime.events import EventsApi

    class _StandaloneAgent:
        """Minimal agent stub: no framework blocks, fresh state per call."""

        _execution_config = None
        # A standalone function has only its own @strategy(require=...).
        _llm_require = None

        def __init__(self, llm: Any, decision_model: Any) -> None:
            """Initialize the per-call runtime state for a standalone function."""
            self._llm = llm
            self._decision_model = decision_model
            self._truncation = TruncationConfig()
            self.render_config = RenderConfig()
            self.event_manager = EventManager()
            self.events = EventsApi(self)
            self.context_manager = ContextManager()
            self.runtime = ActorRuntime(self)

        def __instance_values__(self) -> dict[str, Any]:
            """Standalone calls expose no agent fields or attached skills."""
            return {}

        def _resolved(self, variable: Any, fallback: Any) -> Any:
            """The model the runtime resolved for this stub's call, else ``fallback``.

            The runtime resolves a call-site ``llm=`` itself (call site, then
            decorator, then the calling agent) and sets it for the call's
            duration; read it only while that call is this stub's.
            """
            from nooa.runtime.actor import _current_config_owner_var

            if _current_config_owner_var.get() is self:
                return variable.get()
            return fallback

        # The same model accessors as Agent: semantic checks (GroundedText) read them.
        @property
        def llm(self) -> Any:
            """The call's chat LLM; RuntimeError when it has none, like ``Agent.llm``."""
            from nooa.runtime.actor import _current_llm_var

            llm = self._resolved(_current_llm_var, self._llm)
            if llm is None:
                if self.decision_model is not None:
                    raise RuntimeError(
                        "This standalone function has a decision model but no chat LLM."
                    )
                raise RuntimeError("This standalone function has no LLM.")
            return llm

        @property
        def decision_model(self) -> Any:
            """The call's decision model, or None, like ``Agent.decision_model``."""
            from nooa.runtime.actor import _current_decision_model_var

            return self._resolved(_current_decision_model_var, self._decision_model)

    cls = type("_StandaloneAgent", (_StandaloneAgent,), {})
    # Setting __module__ makes inspect.getmodule(cls) return the function's module,
    # so execute_code's filter_module_globals exposes the caller's types.
    cls.__module__ = module_name
    _agent_cls_cache[module_name] = cls
    return cls


def _make_adapter(func: Callable[..., Any], strategy: Any = None) -> Callable[..., Any]:
    """Create a method-like adapter (with *self*) from a standalone function.

    ActorRuntime._execute_with_generation expects a method whose first parameter
    is ``self`` (it skips it when building CurrentCall).  This adapter:

    - prepends ``self`` to the signature so the runtime parses args correctly
    - has an ``...`` body so ``has_ellipsis_body`` returns True
    - shares the original function's ``__globals__`` so ``get_type_hints`` can
      resolve forward references (PEP 563 / ``from __future__ import annotations``)
    - carries all ``_plan_*`` / ``_strategy_*`` metadata the runtime reads
    """
    orig_sig = inspect.signature(func)
    new_params = [
        inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        *orig_sig.parameters.values(),
    ]
    new_sig = orig_sig.replace(parameters=new_params)

    # Template coroutine with an ellipsis body — has_ellipsis_body detects this.
    # Reuse func's own __globals__ so get_type_hints resolves annotations in
    # the same scope the function was defined in. Works for module-level
    # functions and for REPL-defined functions (where func.__module__ is None).
    async def _tmpl(self: Any, *args: Any, **kwargs: Any) -> Any: ...

    adapted = types.FunctionType(_tmpl.__code__, func.__globals__, func.__name__)

    adapted.__doc__ = func.__doc__
    adapted.__name__ = func.__name__
    adapted.__qualname__ = func.__qualname__
    adapted.__annotations__ = dict(func.__annotations__)
    adapted.__signature__ = new_sig  # type: ignore[attr-defined]
    adapted.__module__ = func.__module__

    # Metadata that _execute_with_generation reads off the method object
    adapted._plan_llm = getattr(func, "_plan_llm", None)  # type: ignore[attr-defined]
    adapted._plan_strategy = strategy or getattr(func, "_plan_strategy", None)  # type: ignore[attr-defined]
    adapted._strategy_context = getattr(func, "_strategy_context", None)  # type: ignore[attr-defined]
    adapted._strategy_context_view = getattr(func, "_strategy_context_view", None)  # type: ignore[attr-defined]
    adapted._strategy_truncation = getattr(func, "_strategy_truncation", None)  # type: ignore[attr-defined]
    adapted._strategy_configs = getattr(func, "_strategy_configs", None)  # type: ignore[attr-defined]
    adapted._needs_generation = True  # type: ignore[attr-defined]
    adapted._agent_decorator = "auto"  # type: ignore[attr-defined]

    return adapted


def create_standalone_wrapper(
    func: Callable[..., Any],
    strategy: Any,
    llm: Any,
    decision_model: Any = None,
    require: Any = None,
) -> Callable[..., Any]:
    """Wrap a standalone generation function so it can be called directly.

    Each invocation creates a fresh agent stub (no shared state, history resets).
    Model resolution order is an explicit decorator value followed by the
    corresponding parent-agent model. A native decision call does not require
    an otherwise unused chat LLM.

    Args:
        func: Original async function with an ellipsis body.
        strategy: GenerationStrategy instance resolved from the decorator.
        llm: Optional explicit LLM value from ``@strategy(..., llm=...)``.
            An ``LLM``, or a model alias from the model config (loaded with
            ``nooa.llm.load_llm`` on first call and cached per wrapper, one
            decorated function object, since standalone functions have no
            agent instance to cache on). Never a resolver callable:
            standalone functions have no agent instance to bind one against,
            so ``@strategy`` rejects callables here at decoration time.
        decision_model: Optional decision model supplied by
            ``@strategy(..., decision_model=...)``. When omitted, a calling
            parent agent's decision model is inherited.
        require: Optional ``Requirements`` / ``Need`` from
            ``@strategy(..., require=...)``: the alias is loaded with them and
            a parent agent's LLM is checked against them on each call.

    Returns:
        Async callable with the same signature as *func*.
    """

    # Build the adapter once — func and strategy are decoration-time constants.
    _adapted = _make_adapter(func, strategy=strategy)
    # The runtime checks a call-site llm= against the function's require=.
    _adapted._plan_require = require  # type: ignore[attr-defined]

    # Aliases resolved per (wrapper, alias): standalone functions have no
    # agent instance to cache on, and a fresh stub is built per call, so the
    # wrapper closure is the only stable place to remember a resolved client.
    # Shared resolution lives in nooa.method_llm.load_alias so this path
    # and the agent-method path report identical errors.
    _alias_cache: dict[str, Any] = {}
    _decision_alias_cache: dict[str, Any] = {}

    # A semantic return type needs a strategy that runs its check.
    from nooa.semantic import require_semantic_support

    require_semantic_support(strategy, func)

    # Only decision strategies consume a decision model. Other strategies must
    # keep their chat LLM even when called from an agent that has one.
    _uses_decision_model = bool(getattr(strategy, "uses_decision_model", False))
    # A function parameter named decision_model shadows the call-site override.
    _has_user_decision_model_param = "decision_model" in inspect.signature(func).parameters
    _has_user_llm_param = "llm" in inspect.signature(func).parameters

    @wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        from nooa.decisions.resolution import is_decision_model, resolve_decision_alias
        from nooa.runtime.context_vars import _parent_agent_var

        call_decision_model = None
        if not _has_user_decision_model_param:
            call_decision_model = kwargs.pop("decision_model", None)
        if call_decision_model is not None:
            if not _uses_decision_model:
                raise TypeError(
                    f"decision_model= applies only to DecideStrategy functions; "
                    f"'{func.__name__}' uses {type(strategy).__name__}."
                )
            if not isinstance(call_decision_model, str) and not is_decision_model(
                call_decision_model
            ):
                raise TypeError(
                    f"call argument decision_model= for standalone function "
                    f"{func.__name__!r} must be a decision model or alias; got "
                    f"{type(call_decision_model).__name__}"
                )

        parent = _parent_agent_var.get()
        resolved_decision_model = None
        resolved_llm = None
        if _uses_decision_model:
            # Same precedence as agent methods: call site, decorator, then parent.
            if call_decision_model is not None:
                resolved_decision_model = call_decision_model
                origin = "call argument decision_model="
            else:
                resolved_decision_model = decision_model
                origin = "standalone decision_model="
            if isinstance(resolved_decision_model, str):
                resolved_decision_model = resolve_decision_alias(
                    resolved_decision_model,
                    _decision_alias_cache,
                    func.__name__,
                    origin=origin,
                )
            if resolved_decision_model is None and parent is not None:
                resolved_decision_model = getattr(parent, "_decision_model", None)
            if resolved_decision_model is None:
                from nooa.decisions.types import DecisionModelRequiredError

                raise DecisionModelRequiredError(
                    f"Standalone function '{func.__name__}' uses DecideStrategy but no "
                    "decision model is configured. Pass decision_model= to @strategy, "
                    "to the call, or set one on the calling agent."
                )
        else:
            from nooa.method_llm import check_llm, load_alias

            subject = f"standalone function '{func.__name__}'"
            resolved_llm = llm
            # The runtime resolves and checks a call-site llm=; it wins.
            has_call_llm = not _has_user_llm_param and kwargs.get("llm") is not None
            if isinstance(resolved_llm, str) and not has_call_llm:
                resolved_llm = load_alias(
                    resolved_llm,
                    _alias_cache,
                    subject,
                    require=require,
                    origin="standalone @strategy(llm=...)",
                )
            if resolved_llm is None and parent is not None:
                resolved_llm = getattr(parent, "_llm", None)
            if has_call_llm:
                pass
            elif resolved_llm is None:
                raise RuntimeError(
                    f"No LLM for standalone function '{func.__name__}'. Pass llm= (an "
                    "LLM or a model alias) to @strategy, to the call, or call it from an "
                    "agent with an LLM."
                )
            else:
                check_llm(resolved_llm, require, subject=subject)

        # Fresh agent per call — no shared state, history resets automatically
        agent_cls = _get_agent_cls(func.__module__)
        agent = agent_cls(llm=resolved_llm, decision_model=resolved_decision_model)

        # ATIF exporter cascade: if an exporter is active in the surrounding
        # context, attach it to this child agent's
        # EventManager so the child's events flow into the parent's
        # trajectory as a subagent_trajectories[] entry. Detach on exit.
        _attached_exporter: Any = None
        _candidate = _atif_exporter_var.get()
        if _candidate is not None and hasattr(_candidate, "_attach_child"):
            try:
                _candidate._attach_child(agent.event_manager, child_agent_name=func.__name__)
                _attached_exporter = _candidate
            except Exception:  # noqa: BLE001
                # Cascade is best-effort; never break the wrapped call.
                _attached_exporter = None
        try:
            return await agent.runtime._execute_with_generation(
                _adapted, args, kwargs, func.__name__
            )
        finally:
            if _attached_exporter is not None:
                try:
                    _attached_exporter._detach_child(agent.event_manager)
                except Exception:  # noqa: BLE001
                    pass

    wrapper._standalone = True  # type: ignore[attr-defined]
    wrapper._needs_generation = True  # type: ignore[attr-defined]
    wrapper._plan_strategy = strategy  # type: ignore[attr-defined]
    wrapper._plan_llm = llm  # type: ignore[attr-defined]
    wrapper._plan_decision_model = decision_model  # type: ignore[attr-defined]
    return wrapper
