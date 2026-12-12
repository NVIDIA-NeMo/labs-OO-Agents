# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent decorators and configuration.

The @strategy decorator is used to override generation strategies on specific methods.
Agent configuration is done via class-level parameters: class MyAgent(Agent, llm=llm)
"""

import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

from nooa.context_blocks import ScopedContext
from nooa.ellipsis_detection import has_ellipsis_body, has_ellipsis_marker

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pydantic import BaseModel

    from nooa.config.truncation_config import TruncationConfig
    from nooa.context_view import ContextView
    from nooa.decisions import UnifiedDecisionModel
    from nooa.llm import LLM, Need, Requirements
    from nooa.strategies import GenerationStrategy as GenerationStrategyABC

P = ParamSpec("P")
R = TypeVar("R")


def strategy(
    strategy_instance: "GenerationStrategyABC | None" = None,
    context: "ScopedContext | dict[str, Any] | None" = None,
    *,
    llm: "LLM | str | Callable[[Any], LLM] | None" = None,
    require: "Requirements | Need | None" = None,
    decision_model: "UnifiedDecisionModel | str | Callable[[Any], UnifiedDecisionModel] | None" = None,
    truncation: "TruncationConfig | None" = None,
    context_view: "ContextView[Any] | None" = None,
    configs: "Iterable[BaseModel] | None" = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Strategy decorator for agent methods.

    This decorator serves two purposes:
    1. At class definition time: Attaches metadata for AgentMeta metaclass to process
    2. At runtime (for dynamically-defined methods): Creates runtime wrapper for execution

    Standalone generation functions must end with a source-verifiable ``...``.
    For dynamically created functions, register source in ``linecache`` or
    attach ``_generated_source`` before applying this decorator.

    Args:
        strategy_instance: Strategy to use (e.g., ReflexionStrategy())
        context: Context block overrides. Accepts either:
            - A plain dict ``{key: str | Context | DynamicContext | None}`` for context-only overrides.
            - A ``ScopedContext`` instance with context-block overrides.
            The default context views add these blocks after ``self.context`` and skill
            blocks; scoped context applied at call time takes precedence.
        llm: Optional LLM override for this method. One of:
            - a loaded ``nooa.llm.LLM`` (fixed at import time and shared by
              every instance of the class)
            - a model alias from the model config (loaded with
              ``nooa.llm.load_llm`` on the first call per agent instance, then
              cached on it, so nothing is loaded at import time)
            - a callable taking the agent instance and returning an ``LLM``
              (resolved on each generation call, so it can vary per instance
              or per call). A strategy that needs other model settings loads
              its own: ``llm=lambda self: self.precise`` with
              ``self.precise = load_llm("gpt-5", temperature=0)``.
            Standalone functions may pass an ``LLM`` or an alias, but not
            a callable — they have no instance for one to bind against.
        require: What this method's model must support (``Need`` flags or
            ``Requirements``), checked when the model is taken: an alias is
            loaded with it, any other LLM is checked against its
            capabilities. A model that lacks one is a ``ConfigError``.
            Omitted: the agent's ``require=`` applies.
        decision_model: Optional decision model for a standalone
            ``DecideStrategy`` function or agent method. Accepts a client, a
            configured registry alias, or (for agent methods) a callable that
            resolves against the agent instance. For agent methods, this
            overrides the agent's default decision model.
        truncation: Optional TruncationConfig override for this method. Fields set
            here take precedence over the agent-level truncation config. Unset fields
            inherit from the agent-level config.
        context_view: Complete context view for this method. Replaces the strategy's
            default view; a call-level ``context_view=`` takes precedence.
        configs: Optional overrides of other config models for this method (a
            package's own limits model), one instance per model, merged over
            the agent's ``configs=`` the same way while the method runs; read
            with ``nooa.config.effective(Model)``.

    Examples:
        from nooa import Context
        from nooa.context_blocks import ScopedContext

        # Simple context dict (recommended):
        @strategy(CodeActStrategy(), context={"focus": "security", "notes": None})
        async def analyze(self): ...

        # Turn off a block the view builds itself, via the view's own option:
        @strategy(context_view=CodeActView(state=False))
        async def summarize(self): ...

        # With a custom view owning event selection:
        @strategy(context_view=ResearchView())
        async def solve_with_reflection(self, problem: str): ...

    Returns:
        Decorator function

    Raises:
        ValueError: If multiple @strategy decorators are stacked
        TypeError: If context is invalid or the decorated function cannot use a strategy
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        """Validate a strategy target and return its runtime wrapper."""
        # Check for duplicate @strategy decorators
        if hasattr(func, "_strategy_override"):
            raise ValueError(f"Cannot stack multiple @strategy decorators on {func.__name__}")

        # Extract block overrides from ScopedContext or plain dict
        final_context = None
        if context is not None:
            if isinstance(context, dict):
                final_context = context
            elif isinstance(context, ScopedContext):
                final_context = context.context
            else:
                raise TypeError(
                    f"@strategy context parameter must be a dict or ScopedContext, got {type(context).__name__}. "
                    f"Use context={{...}} or ScopedContext(context={{...}})"
                )

        from nooa.config.effective import config_overrides

        final_configs = config_overrides(configs, f"@strategy on {func.__name__}")

        # Attach metadata for metaclass to read (when used at class definition time)
        setattr(func, "_strategy_override", strategy_instance)  # noqa: B010
        setattr(func, "_strategy_llm", llm)  # noqa: B010
        setattr(func, "_strategy_decision_model", decision_model)  # noqa: B010
        setattr(func, "_strategy_context", final_context)  # noqa: B010
        setattr(func, "_strategy_truncation", truncation)  # noqa: B010
        setattr(func, "_strategy_context_view", context_view)  # noqa: B010
        setattr(func, "_strategy_configs", final_configs)  # noqa: B010

        # @strategy has a unary, single-result contract. Deterministic
        # generators need no strategy, while generated streams require a
        # separate protocol rather than pretending each yield is a result.
        if inspect.isasyncgenfunction(func) or inspect.isgeneratorfunction(func):
            if has_ellipsis_marker(func):
                raise TypeError(
                    f"@strategy method '{func.__name__}' is an LLM-generated generator. "
                    f"Generation methods must produce one final result; generated "
                    f"streams are not supported."
                )
            raise TypeError(
                f"@strategy cannot be applied to deterministic generator method "
                f"'{func.__name__}'. Remove @strategy; deterministic generators are "
                f"supported directly as agent methods."
            )

        # Also create runtime wrapper for dynamically-defined methods
        if not inspect.iscoroutinefunction(func):
            raise TypeError(f"@strategy method '{func.__name__}' must be async")

        # Detect standalone functions (no 'self' as first parameter).
        # Each call creates a fresh agent stub — no state, no history.
        _params = list(inspect.signature(func).parameters)
        is_standalone = not _params or _params[0] != "self"
        needs_gen = has_ellipsis_body(func, require_source=is_standalone)

        if is_standalone and not needs_gen:
            raise TypeError(
                f"@strategy(...) on standalone function '{func.__name__}' requires a "
                f"source-verifiable '...' body — add '...' as the function body or remove "
                f"the decorator. For dynamically created functions, register their source "
                f"in linecache or attach _generated_source before decoration."
            )

        if decision_model is not None:
            from nooa.decisions.resolution import validate_decision_model_spec

            validate_decision_model_spec(
                decision_model,
                func.__name__,
                standalone=is_standalone,
            )

        # Validate the llm spec now so a bad value points at the @strategy
        # line rather than failing mid-generation.
        if require is not None:
            from nooa.llm.requirements import Need as _Need
            from nooa.llm.requirements import Requirements as _Requirements

            if not isinstance(require, (_Need, _Requirements)):
                raise TypeError(
                    f"@strategy(require=...) on '{func.__name__}' must be Need flags or "
                    f"Requirements, got {type(require).__name__}"
                )
        if llm is not None:
            from nooa.method_llm import validate_method_llm_spec

            validate_method_llm_spec(
                llm,
                func.__name__,
                standalone=is_standalone,
            )

        strat = None
        if needs_gen:
            if strategy_instance is not None:
                strat = strategy_instance
            else:
                from nooa.strategies import get_default_strategy

                strat = get_default_strategy()

        if is_standalone:
            from nooa.standalone import create_standalone_wrapper

            return create_standalone_wrapper(func, strat, llm, decision_model, require)

        from nooa.runtime.method_wrapper import create_agent_method_wrapper

        wrapper = create_agent_method_wrapper(
            func,
            needs_generation=needs_gen,
            needs_tracing=not getattr(func, "_no_trace", False),
            strategy=strat,
            cached_source_code=None,
        )

        # Attach additional metadata specific to @strategy decorator
        setattr(wrapper, "_plan_llm", llm)  # noqa: B010
        setattr(wrapper, "_plan_require", require)  # noqa: B010
        setattr(wrapper, "_plan_decision_model", decision_model)  # noqa: B010
        setattr(wrapper, "_strategy_context", final_context)  # noqa: B010
        setattr(wrapper, "_strategy_truncation", truncation)  # noqa: B010
        setattr(wrapper, "_strategy_context_view", context_view)  # noqa: B010
        setattr(wrapper, "_strategy_configs", final_configs)  # noqa: B010

        # Also attach to original function (needed for _execute_task)
        setattr(func, "_agent_decorator", "auto")  # noqa: B010
        setattr(func, "_needs_generation", needs_gen)  # noqa: B010
        setattr(func, "_plan_llm", llm)  # noqa: B010
        setattr(func, "_plan_require", require)  # noqa: B010
        setattr(func, "_plan_decision_model", decision_model)  # noqa: B010
        if strat:
            setattr(func, "_plan_strategy", strat)  # noqa: B010

        return wrapper

    return decorator


def _cell_names() -> dict[str, Any]:
    """The strategy decorator and the strategy classes a generated method can pick."""
    from nooa.strategies import cell_namespace_names

    return {"strategy": strategy, **cell_namespace_names()}


def _register_cell_names() -> None:
    from nooa.runtime.namespace_providers import register_namespace_provider

    register_namespace_provider("strategies", _cell_names)


_register_cell_names()
