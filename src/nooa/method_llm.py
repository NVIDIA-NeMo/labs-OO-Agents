# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How an agent, a method or a standalone function gets its ``nooa.llm.LLM``.

An ``llm=`` value is one of:

* a loaded :class:`nooa.llm.LLM` (from :func:`nooa.llm.load_llm`), used as it is;
* a **model alias** from the model config (``model_config.yaml``), loaded with
  :func:`nooa.llm.load_llm` on first use and cached on the agent instance::

    class SupportAgent(Agent, llm=default_llm):
        @strategy(llm="gpt-5-mini")
        async def summarize(self, text: str) -> str: ...

  Nothing is loaded at import time. Each agent instance loads the alias once,
  so repeated calls share one ``LLM`` (and its prompt cache key);

* for ``@strategy`` and call-site ``llm=`` values on agent methods, a
  **callable** taking the agent instance and returning an ``LLM``, invoked on
  every generation call for that method, so return an existing ``LLM``,
  don't load one per call::

    class Researcher(Agent, llm=fast):
        @strategy(llm=lambda self: self.big_model)
        async def analyze(self, doc: str) -> str: ...

Requirements (``Need`` flags, ``Requirements``) are checked when the LLM is
taken: an alias is loaded with ``load_llm(alias, require=...)``, and a given
``LLM`` (or one a callable returns, or a cached alias) is checked against its
``capabilities``. A missing capability is a ``ConfigError`` that names the
method or agent and the capability. A method's requirements are its
``@strategy(require=...)`` when set, else the agent's ``require=``, plus what
its strategy needs (``GenerationStrategy.llm_requirements``; CodeAct needs
tools). The agent's own model must meet its ``require=`` and what the
strategies of its generated methods need, so a model without tools is
refused when it is given to an agent whose methods use CodeAct.

TODO(remove-unifiedllm): an old ``nooa.unifiedllm`` client (any object with the old
``acall``) is still accepted and goes through ``nooa.runtime._legacy_llm``;
its requirements are not checked.

Standalone ``@strategy`` functions (no ``self`` parameter) have no instance
to bind against, so they reject callables at decoration time; aliases are
fine. See :func:`validate_method_llm_spec`.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from nooa.llm import LLM, Need, Requirements

# Attribute on an agent instance holding the LLMs it loaded from aliases:
# {alias: LLM}. Keyed on the instance (not the method) so a class with
# several methods sharing an alias loads it once.
_INSTANCE_LLM_CACHE_ATTR = "_strategy_llm_alias_cache"


def is_llm(spec: Any) -> bool:
    """True if *spec* is an ``LLM`` (or, for now, an old client) rather than a resolver.

    Classes are never LLMs: ``hasattr(SomeClientClass, "acall")`` is true
    for the unbound function, and treating the class as a client would fail
    deep inside generation.
    """
    from nooa.llm import LLM

    if isinstance(spec, LLM):
        return True
    if inspect.isclass(spec):
        return False
    # TODO(remove-unifiedllm): old clients, bridged by nooa.runtime._legacy_llm.
    return callable(getattr(spec, "acall", None))


def check_llm(
    llm: Any,
    require: Requirements | Need | None,
    *,
    subject: str,
) -> None:
    """Check ``llm`` meets ``require``; raise a ``ConfigError`` naming ``subject``.

    ``nooa.llm.requirements.check_requirements`` on the LLM's capabilities;
    ``subject`` says who needs the model, for example ``"'analyze'"`` or
    ``"agent Researcher"``.

    TODO(remove-unifiedllm): old clients are not checked; once they are gone,
    callers can call ``check_requirements`` directly.
    """
    if require is None:
        return
    from nooa.llm import LLM
    from nooa.llm.requirements import check_requirements

    if isinstance(llm, LLM):
        check_requirements(require, llm.capabilities, alias=llm.model, needed_by=subject)


def merge_requirements(*requires: Requirements | Need | None) -> Requirements | Need | None:
    """All of ``requires`` together: the union of their flags, the largest ``min_context``.

    ``None`` entries are skipped; all ``None`` gives ``None``.
    """
    from nooa.llm.requirements import Need, Requirements

    given = [r for r in requires if r is not None]
    if not given:
        return None
    need = Need(0)
    min_context: int | None = None
    for item in given:
        if isinstance(item, Need):
            need |= item
            continue
        need |= item.need
        if item.min_context is not None:
            min_context = max(min_context or 0, item.min_context)
    if min_context is None:
        return need
    return Requirements(need, min_context=min_context)


def strategy_requirements(strategy: Any) -> Requirements | Need | None:
    """What ``strategy`` needs from its model (its ``llm_requirements``), or None."""
    return getattr(strategy, "llm_requirements", None)


def agent_strategy_requirements(agent_cls: type) -> Requirements | Need | None:
    """What the strategies of ``agent_cls``'s generated methods need from the agent's LLM.

    Only methods that run on the agent's own LLM count: a method with its own
    ``@strategy(llm=...)`` or one that uses a decision model is skipped. A
    generated method without a strategy uses the current default strategy.
    """
    from nooa.strategies import get_default_strategy

    seen: set[str] = set()
    found: list[Any] = []
    for klass in inspect.getmro(agent_cls):
        for name, member in klass.__dict__.items():
            if name in seen:
                continue
            seen.add(name)
            if not getattr(member, "_needs_generation", False):
                continue
            if getattr(member, "_plan_llm", None) is not None:
                continue
            if getattr(member, "_plan_decision_model", None) is not None:
                continue
            strat = getattr(member, "_plan_strategy", None) or get_default_strategy()
            if getattr(strat, "uses_decision_model", False):
                continue
            found.append(strategy_requirements(strat))
    return merge_requirements(*found)


def load_alias(
    alias: str,
    cache: dict[str, Any] | None,
    subject: str,
    *,
    require: Requirements | Need | None = None,
    origin: str = "@strategy(llm=...)",
) -> LLM:
    """Load the model ``alias`` with ``nooa.llm.load_llm``, checked against ``require``.

    Shared by every place that accepts an alias: ``@strategy(llm=...)`` and
    call-site ``llm=`` values (cached on the agent instance), standalone
    ``@strategy`` functions (cached in the wrapper) and ``Agent(llm=...)``.
    A cached ``LLM`` is checked again against ``require``, since methods
    sharing an alias may require different things.

    Args:
        alias: A model alias from the model config.
        cache: Caller-owned ``{alias: LLM}`` dict, or ``None`` to load
            without caching.
        subject: Who needs the model, for error messages.
        require: What the model must support.
        origin: Where the alias came from, for error messages.

    Raises:
        ConfigError: The alias is not configured, its entry is invalid,
            or the model lacks a required capability. The message names
            ``origin`` and ``subject``.
        ModelError: Any other failure while loading (for example an
            ``AuthError`` from the adapter), re-raised as the same class
            with ``origin`` and ``subject`` in the message, chained.
    """
    from nooa.llm import ModelError

    if cache is not None:
        cached = cache.get(alias)
        if cached is not None:
            check_llm(cached, require, subject=subject)
            return cast("LLM", cached)

    from nooa.llm import loader

    try:
        llm = loader.load_llm(alias, require=require)
    except ModelError as exc:
        # The same failure class (config, auth, ...), naming where the alias came from.
        raise type(exc)(
            f"{origin} alias {alias!r} for {subject}: {exc.message}",
            retry_after=exc.retry_after,
        ) from exc

    if cache is not None:
        cache[alias] = llm
    return llm


def _alias_cache(agent: Any) -> dict[str, Any] | None:
    """The agent instance's alias cache, created on first use; ``None`` if it can't hold one."""
    cache = getattr(agent, _INSTANCE_LLM_CACHE_ATTR, None)
    if isinstance(cache, dict):
        return cache
    # Fresh instance, or a duck-typed stub that refuses new attributes
    # (e.g. __slots__). Load without caching rather than failing the call.
    try:
        cache = {}
        setattr(agent, _INSTANCE_LLM_CACHE_ATTR, cache)
    except (AttributeError, TypeError):
        return None
    return cache


def validate_method_llm_spec(
    spec: Any,
    func_name: str,
    *,
    standalone: bool = False,
) -> None:
    """Validate an ``@strategy(llm=...)`` value at decoration time.

    Catches the mistakes that would otherwise surface much later, in the
    middle of a generation call:

    - a value that is not an LLM, alias string, or callable
    - an empty string, which cannot name a model
    - a callable on a standalone function, which has no instance to bind to

    Raises:
        TypeError: If *spec* is unusable. Raised at decoration time, so the
            failure points at the offending ``@strategy`` line.
    """
    if is_llm(spec):
        return

    if isinstance(spec, str):
        if not spec:
            raise TypeError(
                f"@strategy(llm=...) on '{func_name}' got an empty string. Pass a "
                f"model alias from the model config, an LLM or a callable."
            )
        return

    if callable(spec):
        if standalone:
            raise TypeError(
                f"@strategy(llm=...) on standalone function '{func_name}' must be an "
                f"LLM or a model alias, not a callable. Callables resolve against an "
                f"agent instance, and standalone functions have none. Pass an LLM or "
                f"an alias, or make '{func_name}' a method on an Agent subclass."
            )
        return

    raise TypeError(
        f"@strategy(llm=...) on '{func_name}' must be an LLM, a model alias, or a "
        f"callable taking the agent and returning an LLM, got {type(spec).__name__}. "
        f"For a per-instance model, use llm=lambda self: self.my_llm."
    )


def resolve_method_llm(
    spec: Any,
    agent: Any,
    method_name: str,
    *,
    require: Requirements | Need | None = None,
    origin: str = "@strategy(llm=...)",
) -> LLM:
    """Resolve an ``llm=`` value for a method against an agent instance.

    Args:
        spec: An ``LLM``, a model alias (loaded with ``load_llm`` and cached
            per agent instance), or a callable taking the agent instance.
        agent: The agent the method is executing on.
        method_name: Method name, for error messages.
        require: What the method's model must support (checked for every
            spelling).
        origin: Where *spec* came from (the ``@strategy`` decorator or a
            call-site ``llm=``), for error messages.

    Raises:
        TypeError: *spec* is not an LLM, string, or callable, is an empty
            string, or a callable returned something that is not an LLM.
        ConfigError: An alias can't be loaded, or the model lacks a
            required capability.
        RuntimeError: The callable itself raised (the original exception is
            chained), so the failure points at the ``llm=`` value rather
            than at generation.
    """
    subject = f"'{method_name}'"
    if is_llm(spec):
        check_llm(spec, require, subject=subject)
        return cast("LLM", spec)

    if isinstance(spec, str):
        # Decoration time rejects empty strings, but call-site values bypass
        # validation, so catch them here too.
        if not spec:
            raise TypeError(
                f"{origin} for '{method_name}' got an empty string. Pass a model "
                f"alias from the model config, an LLM or a callable."
            )
        return load_alias(spec, _alias_cache(agent), subject, require=require, origin=origin)

    if not callable(spec):
        raise TypeError(
            f"{origin} for '{method_name}' must be an LLM, a model alias, or a "
            f"callable returning an LLM, got {type(spec).__name__}."
        )

    try:
        resolved = spec(agent)
    except Exception as exc:
        raise RuntimeError(
            f"The {origin} callable for '{method_name}' raised {type(exc).__name__}: {exc}"
        ) from exc

    if not is_llm(resolved):
        raise TypeError(
            f"The {origin} callable for '{method_name}' must return an LLM, "
            f"got {type(resolved).__name__}."
        )
    check_llm(resolved, require, subject=subject)
    return cast("LLM", resolved)


__all__ = [
    "agent_strategy_requirements",
    "check_llm",
    "is_llm",
    "load_alias",
    "merge_requirements",
    "resolve_method_llm",
    "strategy_requirements",
    "validate_method_llm_spec",
]
