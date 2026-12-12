# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent base class."""

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Any, cast

from nooa.agentdoc import hidden
from nooa.context_blocks import DynamicContext
from nooa.metaclass import AgentMeta, no_trace
from nooa.runtime.context_vars import _parent_agent_var
from nooa.storage.markers import nosnapshot

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pydantic import BaseModel

    from nooa.agentdoc.ext import TypeInfo
    from nooa.config.execution_config import ExecutionConfig
    from nooa.config.truncation_config import TruncationConfig
    from nooa.context_blocks.models import ContextWindowStats
    from nooa.context_blocks.render_config import RenderConfig
    from nooa.decisions import UnifiedDecisionModel
    from nooa.llm import LLM, Need, Requirements
    from nooa.runtime.actor import ActorRuntime
    from nooa.runtime.context import ContextApi
    from nooa.runtime.context_manager import ContextManager
    from nooa.runtime.event_manager import EventManager
    from nooa.runtime.events import EventsApi
    from nooa.runtime.execution_namespace import ExecutionNamespace
    from nooa.storage.manager import StorageManager

logger = logging.getLogger(__name__)

_auto_tracing_attempted = False


def _try_auto_enable_tracing() -> None:
    """Auto-enable OTLP tracing if the viewer is reachable. Called once per process."""
    global _auto_tracing_attempted
    if _auto_tracing_attempted:
        return
    _auto_tracing_attempted = True
    try:
        from nooa.tracing import enable_tracing

        enable_tracing()
    except ImportError:
        pass


# Internal sentinel for LLM cascading resolution
class _InheritSentinel:
    """Internal sentinel for LLM cascading resolution.

    NOT part of public API. Users should omit the llm parameter to enable cascading.
    This sentinel distinguishes "parameter omitted" from "parameter explicitly set to None".
    """

    def __repr__(self) -> str:
        return "INHERIT"


INHERIT = _InheritSentinel()


class _NoLLMSentinel:
    """``llm=NO_LLM``: this instance has no model, whatever its class or parent has.

    For an agent whose model is optional (``InteractiveAgent``): a host
    restoring a session whose saved model no longer loads builds it with no
    model until the user chooses one. An agent that needs a model raises.
    """

    def __repr__(self) -> str:
        return "NO_LLM"


NO_LLM = _NoLLMSentinel()


def _validate_require_param(require: object, class_name: str) -> None:
    """Validate the require parameter for __init_subclass__ and __init__."""
    if require is None:
        return
    from nooa.llm.requirements import Need, Requirements

    if not isinstance(require, (Need, Requirements)):
        raise TypeError(
            f"{class_name}: require= must be Need flags or Requirements, "
            f"got {type(require).__name__}"
        )


def _validate_llm_param(llm: object, class_name: str) -> None:
    """Validate the llm parameter for __init_subclass__ and __init__."""
    if llm is None:
        raise ValueError(
            f"{class_name}: llm=None is not allowed. "
            "To enable cascading, omit the llm parameter entirely. "
            "To use an explicit LLM, pass llm=my_llm."
        )


class Agent(metaclass=AgentMeta):
    """You are {type(self).__name__}, a Python agent working in an interactive session.

    ## Context blocks
    Your prompt is organized in XML context blocks: `<name>CONTENT</name>`.
    Blocks produced by `self.context[...]` carry an `expr="..."` attribute whose value is the Python expression re-evaluated each turn.
    Event history: system entries in `<sys tag="N">`; reference via `self.events["N"]`.

    ## Truncation
    - A bare Python literal (`[1, 2, 3]`, `{{1: 2}}`, `'hello'`) is always complete.
    - Truncated values use a `type(len=N, ...)` (or `type(repr_len=N, ...)`) marker:
        list(len=100, [:5]=[...], [-5:]=[...])
        tuple(len=100, [:5]=(...), [-5:]=[...])
        dict(len=100, items={{...}})
        set(len=100, items={{...}})
        str(len=100000, [:250]='...', [-250:]='...')
        ndarray(repr_len=233, [:100]='...', [-100:]='...')
    - Structured instances (dataclasses, Pydantic, custom classes) render as `ClassName(field=value, ...)`; a trailing `...` means fields were elided:
        Config(name='foo', enabled=True, ...)
    - The variable itself is **not** truncated — index/iterate it directly to operate on the full data.
    - Cut output keeps its head and tail around one `[... N chars omitted; full output: PATH]` line (or `full output not kept]`; a PATH may be gone later).
    """

    # Agent instances should never be serialized as nested values inside other objects.
    __nosnapshot__ = True

    # Framework attributes — hidden from LLM, excluded from snapshots
    runtime: Annotated["ActorRuntime", hidden, nosnapshot]
    _storage: Annotated["StorageManager", hidden, nosnapshot]
    event_manager: Annotated["EventManager", hidden, nosnapshot]
    context_manager: Annotated["ContextManager", hidden, nosnapshot]
    render_config: Annotated["RenderConfig", hidden, nosnapshot]
    _llm: Annotated["LLM | None", hidden, nosnapshot]
    # What the agent's model must support (require=), checked when it is taken.
    _llm_require: Annotated["Requirements | Need | None", hidden, nosnapshot]
    _decision_model: Annotated["UnifiedDecisionModel | None", hidden, nosnapshot]
    _truncation: Annotated["TruncationConfig", hidden, nosnapshot]
    # Resolved configs=[...] of other config models, by type (nooa.config.effective).
    _configs: Annotated["dict[type[BaseModel], BaseModel]", hidden, nosnapshot]
    context: Annotated["ContextApi", hidden, nosnapshot]
    events: Annotated["EventsApi", hidden, nosnapshot]

    # Class-level framework attrs — hidden from LLM (gl-78).
    # _abc_impl is injected by CPython's ABCMeta; the rest are set in
    # __init_subclass__.  Annotating them here makes is_hidden_field() find
    # them via MRO so _iter_agent_attrs skips them.
    _abc_impl: Annotated[Any, hidden]
    _enable_tracing: Annotated[bool, hidden]
    _execution_config: Annotated["ExecutionConfig", hidden]
    _agent_llm: Annotated["LLM | str | _InheritSentinel", hidden]
    _agent_require: Annotated["Requirements | Need | None", hidden] = None
    # True: an instance may start without an LLM and get one later with
    # set_llm() (InteractiveAgent: a host loads the model, or asks for one).
    _llm_optional: Annotated[bool, hidden] = False
    _agent_decision_model: Annotated[
        "UnifiedDecisionModel | str | None | _InheritSentinel", hidden
    ] = INHERIT
    # Per-instance cache of LLMs loaded from @strategy(llm="alias") strings.
    # Populated lazily by nooa.method_llm.load_alias, hidden so snapshots
    # and the LLM never see LLM objects through it.
    _strategy_llm_alias_cache: Annotated["dict[str, LLM]", hidden, nosnapshot]
    _strategy_decision_model_alias_cache: Annotated[
        "dict[str, UnifiedDecisionModel]", hidden, nosnapshot
    ]
    # Per-class cache of clients resolved from agent-level decision_model aliases.
    _agent_decision_alias_cache: Annotated["dict[str, UnifiedDecisionModel]", hidden, nosnapshot]
    _agent_truncation: Annotated["TruncationConfig", hidden]
    _agent_configs: Annotated["dict[type[BaseModel], BaseModel]", hidden]
    _agent_context_blocks: Annotated["dict[str, str | DynamicContext | None]", hidden]

    # Enable tracing for Agent classes (convention for metaclass)
    _enable_tracing = True  # type: ignore[assignment]

    def __init_subclass__(
        cls,
        llm: "LLM | str | _InheritSentinel" = INHERIT,
        decision_model: "UnifiedDecisionModel | str | None | _InheritSentinel" = INHERIT,
        truncation: "TruncationConfig | None" = None,
        execution: "ExecutionConfig | None" = None,
        context: "dict[str, str | DynamicContext | None] | None" = None,
        configs: "Iterable[BaseModel] | None" = None,
        require: "Requirements | Need | None" = None,
        **kwargs: Any,
    ):
        """Configure agent class with metaclass.

        Args:
            llm: The agent class's model: a loaded ``nooa.llm.LLM`` or a model
                alias from the model config (loaded with ``nooa.llm.load_llm``
                for each instance). Omit to enable cascading.
            decision_model: Optional decision model for ``DecideStrategy`` methods.
                Pass a client or configured registry alias. Omit to inherit
                from the class or parent agent. Pass ``None`` to disable an
                inherited decision model.
            truncation: Optional truncation configuration for stdout/stderr/pprint limits.
            execution: ExecutionConfig for framework-level execution guards.
            context: Class-level context block overrides.
                - str: Static content
                - DynamicContext("expr"): DynamicContext expression, re-evaluated each turn
                - None: Remove block
            configs: Overrides of other config models (a package's own limits
                model), one instance per model;
                read with ``nooa.config.effective(Model)``. Like
                ``truncation=``, a class's overrides are partial: the fields
                it sets win over its base classes', the rest are inherited.
            require: What the agent's model must support (``Need`` flags or
                ``Requirements``), inherited by subclasses. Checked when an
                instance takes its model (and on ``set_llm``); a model that
                lacks one is a ``ConfigError``, so the agent never starts.
                Methods without their own ``@strategy(require=...)`` use it too.
            **kwargs: Additional arguments for multiple inheritance support.
        """
        _validate_llm_param(llm, cls.__name__)
        _validate_require_param(require, cls.__name__)

        super().__init_subclass__(**kwargs)

        if llm is not INHERIT:
            cls._agent_llm = llm  # type: ignore[attr-defined]
        if require is not None:
            cls._agent_require = require
        if decision_model is not INHERIT:
            cls._agent_decision_model = decision_model  # type: ignore[attr-defined]
        if truncation is not None:
            cls._agent_truncation = truncation  # type: ignore[attr-defined]
        if context is not None:
            cls._agent_context_blocks = context  # type: ignore[attr-defined]
        if configs is not None:
            from nooa.config.effective import config_overrides

            # Only this class's own overrides; _resolve_configs merges them
            # along the MRO, base classes first.
            cls._agent_configs = config_overrides(configs, f"class {cls.__name__}")  # type: ignore[attr-defined]

        from nooa.config.execution_config import ExecutionConfig as _EC

        cls._execution_config = execution or _EC()  # type: ignore[attr-defined]

    def __init__(
        self,
        llm: "LLM | str | _InheritSentinel | _NoLLMSentinel" = INHERIT,
        *,
        require: "Requirements | Need | None" = None,
        decision_model: "UnifiedDecisionModel | str | None | _InheritSentinel" = INHERIT,
        truncation: "TruncationConfig | None" = None,
        render_config: "RenderConfig | Mapping[str, Any] | None" = None,
        context: "dict[str, str | DynamicContext | None] | None" = None,
        storage: "StorageManager | None" = None,
        configs: "Iterable[BaseModel] | None" = None,
    ):
        """Initialize agent with its own runtime.

        Args:
            llm: The model to use: a loaded ``nooa.llm.LLM`` or a model alias
                from the model config (loaded with ``nooa.llm.load_llm``). Omit
                to enable cascading resolution. ``NO_LLM``: no model at all,
                for an agent whose model is optional (``InteractiveAgent``).
            require: What the model must support (``Need`` flags or
                ``Requirements``); replaces the class's ``require=``. A model
                that lacks one is a ``ConfigError`` raised here.
            decision_model: Optional decision model for ``DecideStrategy`` methods.
                Pass a client or configured registry alias. Omit to inherit
                from the class or parent agent. Pass ``None`` to disable an
                inherited decision model.
            truncation: Optional truncation configuration.
            render_config: RenderConfig for block/provider formatter selection and
                the live-context policy, or its mapping form (for example
                ``{"live_context": {"kind": "off"}}``), validated with
                ``RenderConfig.model_validate``.
            context: Instance-level context block overrides.
                - str: Static content
                - DynamicContext("expr"): DynamicContext expression, re-evaluated each turn
                - None: Remove block
            storage: Optional StorageManager for persistence. Defaults to
                InMemoryStorageManager (no persistence, same as current behavior).
            configs: Instance-level overrides of other config models, one
                instance per model, merged over the class level's
                (``nooa.config.effective``).

        Core attributes (all hidden from LLM):
        - context_manager: ContextManager — raw context block state
        - event_manager: EventManager — event bus for callbacks
        - runtime: RuntimeServices provider (generate, execute_code)

        LLM-facing wrappers (always present, hidden from LLM by default):
        - context: ContextApi — dict-like prompt context API
        - events: EventsApi — query past events by type/tag/text
        """
        _try_auto_enable_tracing()

        _validate_llm_param(llm, self.__class__.__name__)
        _validate_require_param(require, self.__class__.__name__)

        # Deferred imports — these live here (not at module top) to break
        # circular dependencies between agent.py and the runtime package.
        from nooa.runtime.actor import ActorRuntime
        from nooa.runtime.context_manager import ContextManager
        from nooa.runtime.event_manager import EventManager
        from nooa.storage import InMemoryStorageManager

        # Storage owns the EventBackend; the agent owns the EventManager.
        # Storage swaps repoint the manager via event_manager.set_backend().
        self._storage = storage or InMemoryStorageManager()
        self.event_manager = EventManager(backend=self._storage.event_backend)

        # Resolve the LLM with cascading resolution, checked against require=.
        # A resolved decision model makes the chat LLM optional, so an agent
        # whose generated methods all use DecideStrategy needs no chat LLM.
        instance_llm = None if llm is INHERIT else llm
        self._llm_require = require if require is not None else type(self)._agent_require
        self._decision_model = self._resolve_decision_model(decision_model)
        self._llm = self._resolve_llm(
            instance_llm,
            allow_missing=self._decision_model is not None or self._llm_optional,
        )

        # Resolve and store truncation config (with merge semantics)
        self._truncation = self._resolve_truncation(truncation)
        self._configs = self._resolve_configs(configs)

        # Resolve render config (instance overrides class default)
        from nooa.context_blocks.render_config import RenderConfig as _RC

        self.render_config = (
            _RC.model_validate(render_config) if render_config is not None else _RC()
        )

        # Initialize context state (always present, hidden)
        self.context_manager = ContextManager()

        # Apply class-level context blocks (from __init_subclass__)
        class_context = getattr(self.__class__, "_agent_context_blocks", None)
        if class_context:
            self._apply_context_dict(class_context)

        # Apply instance-level context blocks (overrides class-level)
        if context:
            self._apply_context_dict(context)

        # Create ContextApi and EventsApi wrappers (always present, hidden from LLM by default).
        # Subclasses opt in per-instance: spec(self, "context", hidden=False) in __init__.
        from nooa.runtime.context import ContextApi
        from nooa.runtime.events import EventsApi

        self.context = ContextApi(self)
        self.events = EventsApi(self)

        # Create runtime (manages execution, caching, signals)
        self.runtime = ActorRuntime(self)

    @no_trace
    @hidden
    async def aclose(self) -> None:
        """Await registered background cleanup before the owner closes shared resources.

        The agent does not own its LLM client or storage; callers close those
        after this method returns. Components register with event_manager.on_close.
        """
        await self.event_manager.aclose()

    @no_trace
    @hidden
    def _apply_context_dict(self, blocks: "dict[str, str | DynamicContext | None]") -> None:
        """Store class-level and instance-level context blocks.

        Args:
            blocks: Dict of user blocks, as accepted by ``self.context[key] = value``:
                - str: Literal content
                - Context(...) / DynamicContext("expr"): Literal or expression block
                - None: Suppress a user, skill, or decorator/scoped block by name
        """
        for key, value in blocks.items():
            self.context_manager[key] = value

    @no_trace
    @hidden
    def _resolve_llm(
        self, instance_llm: "LLM | str | _NoLLMSentinel | None", *, allow_missing: bool = False
    ) -> "LLM | None":
        """Resolve which LLM to use via cascading resolution.

        Resolution order:
        0. ``llm=NO_LLM``: no model (None when ``allow_missing``, otherwise
           error); the class's and the parent's models are not used
        1. Instance-level: MyAgent(llm=explicit_llm)
        2. Class hierarchy: class MyAgent(Agent, llm=class_llm) or inherited via MRO
        3. Runtime propagation: Parent agent via context variable
        4. None when ``allow_missing`` (a decision-only agent, or a class
           whose instances may get their LLM later), otherwise error

        A model alias (instance or class level) is loaded with
        ``nooa.llm.load_llm(alias, require=...)`` for this instance. An
        ``LLM`` (given, inherited or from the parent) is checked against the
        agent's ``require=``.

        Args:
            instance_llm: LLM passed to __init__, or None if INHERIT was used
            allow_missing: Return None instead of raising when no LLM is found

        Returns:
            The resolved LLM, or None (see ``allow_missing``)

        Raises:
            ValueError: If no LLM can be resolved and ``allow_missing`` is false
            TypeError: If the value is not an LLM or a model alias
            ConfigError: If an alias can't be loaded or the model lacks a
                required capability
        """
        # 0. Explicitly none (NO_LLM): neither the class's nor the parent's model
        if instance_llm is NO_LLM:
            if allow_missing:
                return None
            raise ValueError(f"{self.__class__.__name__} needs an LLM: llm=NO_LLM is not allowed")

        # 1. Instance-level explicit
        if instance_llm is not None:
            return self._take_llm(instance_llm, "llm=")

        # 2. Class hierarchy (getattr walks the MRO automatically)
        class_llm = getattr(self.__class__, "_agent_llm", None)
        if class_llm is not None:
            return self._take_llm(class_llm, "class llm=")

        # 3. Runtime parent propagation
        parent = _parent_agent_var.get()
        if parent is not None and getattr(parent, "_llm", None) is not None:
            return self._take_llm(parent._llm, "the parent agent's LLM")

        # 4. No LLM found - a decision model alone is enough, otherwise error
        if allow_missing:
            return None
        raise ValueError(
            f"No LLM available for {self.__class__.__name__}. "
            f"Resolution attempted:\n"
            f"  1. Instance-level: Not provided\n"
            f"  2. Class hierarchy: Not set (checked full MRO)\n"
            f"  3. Runtime parent: No parent agent in context\n"
            f"\n"
            f"Solutions:\n"
            f"  - Pass llm=my_llm (an LLM from nooa.llm.load_llm, or a model alias) to __init__\n"
            f"  - Set llm=my_llm in class definition\n"
            f"  - Inherit from an Agent class with an LLM\n"
            f"  - Instantiate within a parent agent's generated code\n"
            f"  - Set decision_model=... if every generated method uses DecideStrategy"
        )

    @no_trace
    @hidden
    def _take_llm(self, value: Any, origin: str) -> "LLM":
        """``value`` as this agent's LLM: an alias is loaded, an LLM is checked.

        TODO(remove-unifiedllm): an old ``nooa.unifiedllm`` client is still taken as it
        is (the runtime bridges it); its requirements are not checked.
        """
        from nooa.method_llm import check_llm, is_llm, load_alias

        subject = f"agent {type(self).__name__}"
        if isinstance(value, str):
            if not value:
                raise TypeError(f"{subject}: {origin} got an empty model alias")
            return load_alias(value, None, subject, require=self.llm_requirements, origin=origin)
        if not is_llm(value):
            raise TypeError(
                f"{subject}: {origin} must be an LLM (from nooa.llm.load_llm) or a model "
                f"alias, got {type(value).__name__}"
            )
        check_llm(value, self.llm_requirements, subject=subject)
        return cast("LLM", value)

    @no_trace
    @hidden
    def _resolve_decision_model(
        self,
        instance_model: "UnifiedDecisionModel | str | None | _InheritSentinel",
    ) -> "UnifiedDecisionModel | None":
        """Resolve the optional decision model from instance, class, or parent.

        An explicit ``None`` disables inheritance so callers can deliberately
        run without one; its ``DecideStrategy`` methods then raise
        ``DecisionModelRequiredError``.
        """
        selected: Any
        if instance_model is not INHERIT:
            selected = instance_model
        else:
            selected = getattr(self.__class__, "_agent_decision_model", INHERIT)
            if selected is INHERIT:
                parent = _parent_agent_var.get()
                selected = getattr(parent, "_decision_model", None) if parent is not None else None

        if selected is None:
            return None
        if isinstance(selected, str):
            from nooa.decisions.resolution import resolve_decision_alias

            # Share one client per class and alias: each DecisionClient owns a
            # connection pool, and the agent never closes its decision model.
            cls = type(self)
            cache = cls.__dict__.get("_agent_decision_alias_cache")
            if cache is None:
                cache = {}
                type.__setattr__(cls, "_agent_decision_alias_cache", cache)
            return resolve_decision_alias(
                selected,
                cache,
                cls.__name__,
                origin="agent decision_model=",
            )
        return cast("UnifiedDecisionModel", selected)

    @no_trace
    @hidden
    def _resolve_truncation(
        self, instance_truncation: "TruncationConfig | None"
    ) -> "TruncationConfig":
        """Resolve truncation config with merge semantics.

        Resolution order (earlier merged with later, later takes precedence):
        1. Default config (DEFAULT_TRUNCATION_CONFIG)
        2. Class-level: each class's own ``truncation=``, base classes first
           (a subclass overrides only the fields it sets)
        3. Instance-level: MyAgent(truncation=...)

        Args:
            instance_truncation: Truncation config passed to __init__

        Returns:
            Resolved TruncationConfig after merging all levels
        """
        # Import at runtime to avoid circular dependency
        from nooa.config.truncation_config import DEFAULT_TRUNCATION_CONFIG

        # Start with default config
        config = DEFAULT_TRUNCATION_CONFIG

        # Merge each class's own truncation=, base classes first, so a
        # subclass overrides only the fields it sets.
        for klass in reversed(type(self).__mro__):
            class_truncation = klass.__dict__.get("_agent_truncation")
            if class_truncation is not None:
                config = config.merge_with(class_truncation)

        # Merge instance-level config if present
        if instance_truncation is not None:
            config = config.merge_with(instance_truncation)

        return config

    @no_trace
    @hidden
    def _resolve_configs(
        self, instance_configs: "Iterable[BaseModel] | None"
    ) -> "dict[type[BaseModel], BaseModel]":
        """Resolve ``configs=`` by type: the defaults, the class level, then the instance level."""
        from nooa.config.effective import config_overrides, layer_configs

        resolved: dict[type[BaseModel], BaseModel] = {}
        for klass in reversed(type(self).__mro__):  # base classes first
            class_configs = klass.__dict__.get("_agent_configs")
            if class_configs:
                resolved = layer_configs(resolved, class_configs)
        return layer_configs(
            resolved, config_overrides(instance_configs, type(self).__name__ + "()")
        )

    @property
    @hidden
    def context_stats(self) -> "ContextWindowStats | None":
        """Most recent context window utilization stats, or None before first generation."""
        return self.runtime._last_context_stats

    @property
    @hidden
    def llm(self) -> "LLM":
        """The agent's resolved LLM.

        Public accessor for the LLM resolved at construction time (see
        ``_resolve_llm``) or set with ``set_llm``. Framework/host code (e.g.
        a host's model switcher) reads this instead of reaching into ``_llm``.

        Raises:
            RuntimeError: If the agent has no LLM (a decision-only agent, or
                one whose host has not given it a model yet).
        """
        if self._llm is None:
            if self._decision_model is not None:
                raise RuntimeError(
                    f"{type(self).__name__} has a decision model but no chat LLM. "
                    "Pass llm=... to use chat generation."
                )
            raise RuntimeError(
                f"{type(self).__name__} has no LLM yet. Pass llm= (an LLM from "
                "nooa.llm.load_llm, or a model alias) or call set_llm()."
            )
        return self._llm

    @no_trace
    @hidden
    def set_llm(self, llm: "LLM") -> None:
        """Replace the agent's LLM.

        Used by hosts that switch models at runtime (e.g. a host's
        ``/model`` command, which loads the new model with
        ``nooa.llm.load_llm``). The new LLM is checked against
        ``llm_requirements`` first (the agent's ``require=`` plus what its
        methods' strategies need, such as tools for CodeAct): one that lacks
        a required capability raises a ``ConfigError`` and the agent
        keeps its model. Callers that
        maintain model-derived state (summarizer budgets, context-window
        limits) must refresh it after calling this — see
        ``apply_model_limits``.
        """
        self._llm = self._take_llm(llm, "set_llm()")

    @property
    @hidden
    def llm_requirements(self) -> "Requirements | Need | None":
        """What the agent's model must support, or None.

        Its ``require=`` plus what the strategies of its generated methods
        need when they run on the agent's model (CodeAct needs tools).
        """
        from nooa.method_llm import agent_strategy_requirements, merge_requirements

        return merge_requirements(
            getattr(self, "_llm_require", None), agent_strategy_requirements(type(self))
        )

    @property
    @hidden
    def decision_model(self) -> "UnifiedDecisionModel | None":
        """Return the decision model configured for this agent, if any."""
        return self._decision_model

    @no_trace
    @hidden
    def execution_namespace_for(self, call: Any) -> "ExecutionNamespace":
        """Hook: the owned namespace this method call's cells run in.

        Only CodeAct's in-process backend calls it, once per call (``call`` is
        the :class:`~nooa.strategies.current_call.CurrentCall`); PurePython always
        runs in a fresh namespace per call. The default is a fresh
        :class:`~nooa.runtime.execution_namespace.ExecutionNamespace` per call
        (the call's arguments and the runtime names are reserved); override it
        to share one namespace across calls. A shared namespace holds one call
        at a time: a call that enters it while another call (or a cell nested
        in one) occupies it raises. Seeding and write-back: "session_locals
        seeding and write-back" in ``nooa/runtime/README.md``.
        """
        from nooa.runtime.execution_namespace import default_execution_namespace

        return default_execution_namespace(call)

    def __setattr__(self, name: str, value: Any) -> None:
        from nooa.runtime.method_guard import guard_dynamic_method

        guard_dynamic_method(self, name, value)
        super().__setattr__(name, value)

    # -------------------------------------------------------------------------
    # agentdoc protocol implementations
    # -------------------------------------------------------------------------

    @classmethod
    def __type_info__(cls) -> "TypeInfo":
        """Return TypeInfo for this Agent class, filtering framework internals.

        This method implements the agentdoc protocol for custom type introspection.
        It uses @hidden to determine what to show/hide, instead of underscore convention.

        Returns:
            TypeInfo with filtered fields and methods
        """
        import inspect

        from nooa.agentdoc.ext import TypeInfo, extract_callable_info, extract_type_info
        from nooa.agentdoc.visibility import is_hidden_field, is_hidden_method

        # Get base type info via automatic extraction (skip protocol to avoid recursion)
        base_info = extract_type_info(cls, _skip_protocol=True)

        # Build method list: dunder and single-underscore methods are hidden by default.
        # Use @shown to opt a _private method back in.
        seen_names: set[str] = set()
        all_methods = []
        for name, value in inspect.getmembers(cls, predicate=inspect.isfunction):
            if name.startswith("__") and name.endswith("__"):
                continue
            if name in seen_names:
                continue
            explicitly_shown = getattr(value, "_agentdoc_hidden", None) is False
            if name.startswith("_") and not explicitly_shown:
                continue
            raw = next(
                (vars(klass).get(name) for klass in cls.__mro__ if name in vars(klass)), None
            )
            if is_hidden_method(value) or (raw is not None and is_hidden_method(raw)):
                continue
            seen_names.add(name)
            all_methods.append(extract_callable_info(value))
        for name, value in inspect.getmembers(cls, predicate=inspect.ismethod):  # type: ignore[assignment]
            if name.startswith("__") and name.endswith("__"):
                continue
            if name in seen_names:
                continue
            explicitly_shown = getattr(value, "_agentdoc_hidden", None) is False
            if name.startswith("_") and not explicitly_shown:
                continue
            raw = next(
                (vars(klass).get(name) for klass in cls.__mro__ if name in vars(klass)), None
            )
            if is_hidden_method(value) or (raw is not None and is_hidden_method(raw)):
                continue
            seen_names.add(name)
            all_methods.append(extract_callable_info(value))
        source_order: dict[str, int] = {}
        idx = 0
        for klass in cls.__mro__:
            for name, value in klass.__dict__.items():
                try:
                    qualname = (
                        getattr(value, "__qualname__", None) or f"{klass.__qualname__}.{name}"
                    )
                except Exception:
                    qualname = f"{klass.__qualname__}.{name}"
                if qualname not in source_order:
                    source_order[qualname] = idx
                    idx += 1
        filtered_methods = sorted(all_methods, key=lambda m: source_order.get(m.name, idx))

        # Filter out @hidden fields (Annotated[T, hidden])
        filtered_fields = [f for f in base_info.fields if not is_hidden_field(cls, f.name)]

        return TypeInfo(
            name=base_info.name,
            base=base_info.base,
            fields=filtered_fields,
            methods=filtered_methods,
            docstring=base_info.docstring,
        )

    def __instance_values__(self) -> dict[str, Any]:
        """Return instance values, filtering framework attributes.

        This method implements the agentdoc protocol for custom instance value
        extraction. It returns only user-defined state, hiding framework internals.

        Includes both:
        - Instance attributes (from self.__dict__)
        - Class-level attributes like tools and child agent classes

        Returns:
            Dictionary of attribute name to value for documentation
        """
        import inspect

        from nooa.agentdoc.visibility import is_hidden_field, is_hidden_method

        values = {}

        # 1. Instance attributes from __dict__
        for name, value in self.__dict__.items():
            if is_hidden_field(self, name):
                continue
            # Keep non-callable values and classes (child agents); skip bound methods
            is_class = isinstance(value, type)
            if callable(value) and not is_class:
                continue
            values[name] = value

        # 2. Class-level attributes (tools, child agent classes, etc.)
        # getmembers_static avoids triggering descriptors during enumeration.
        for name, class_attr in inspect.getmembers_static(type(self)):
            if name in values or is_hidden_field(self, name):
                continue
            # @hidden @property / @hidden @cached_property: is_hidden_field only checks
            # Annotated markers; also check is_hidden_method (returns False for non-decorated).
            if is_hidden_method(class_attr):
                continue

            # Skip methods, classmethods, staticmethods
            if inspect.isfunction(class_attr) or inspect.ismethod(class_attr):
                continue
            if isinstance(class_attr, (classmethod, staticmethod)):
                continue

            # Resolve instance value (may differ from class_attr for descriptors)
            # Properties are included: call getattr on the live instance so their
            # computed value appears in doc(instance). Skip on any exception.
            try:
                value = getattr(self, name)
            except (AttributeError, TypeError):
                continue
            except Exception:
                logger.debug(
                    "Skipping attribute %r: getattr raised unexpectedly", name, exc_info=True
                )
                continue

            # Include classes (child agents) and non-callable values (tools, data)
            if isinstance(value, type) or not callable(value):
                values[name] = value

        return values
