# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one rule that picks the config in force: :func:`effective`.

``effective(ConfigType)`` returns the instance of any pydantic config model in
force here. Core limits are ``TruncationConfig`` fields; a package keeps its
own limits in its own config model and reads them the same way. Core never names a package's model: it only holds the overrides,
keyed by type, at each level:

- class: ``class MyAgent(Agent, configs=[MyLimits(a=1)])``
- instance: ``MyAgent(configs=[MyLimits(a=2)])``
- method: ``@strategy(CodeActStrategy(), configs=[MyLimits(a=3)])``

``TruncationConfig`` keeps its own ``truncation=`` keyword at each level (it is
not accepted in ``configs=``). Each level names only the fields it changes
(:func:`merge_config`).
"""

from __future__ import annotations

import contextvars
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel

from nooa.config.truncation_config import DEFAULT_TRUNCATION_CONFIG, TruncationConfig

__all__ = ["effective", "merge_config"]


def deprecated_merge_with[ConfigT: BaseModel](base: ConfigT, other: ConfigT | None) -> ConfigT:
    """The body of each model's deprecated ``merge_with()``: :func:`merge_config`, with a warning."""
    import warnings

    warnings.warn(
        f"{type(base).__name__}.merge_with() is deprecated; use "
        "nooa.config.merge_config(base, override) (or read the config in force with "
        "nooa.config.effective()). It will be removed in the next release.",
        DeprecationWarning,
        stacklevel=3,
    )
    return merge_config(base, other)


# The resolved config of the generated-method call running now: the agent's
# config merged with the method's @strategy(truncation=...). The runtime sets
# it around each generation call (nooa.runtime.actor._execute_with_generation)
# and resets it after; None outside one.
_current_truncation_config_var: contextvars.ContextVar[TruncationConfig | None] = (
    contextvars.ContextVar("current_truncation_config", default=None)
)

# The same for every other config model: the agent's ``configs`` merged with
# the method's @strategy(configs=...), keyed by type; None outside a call.
_current_configs_var: contextvars.ContextVar[Mapping[type[BaseModel], BaseModel] | None] = (
    contextvars.ContextVar("current_configs", default=None)
)

# The agent whose generated-method call set the two variables above: their
# values are that agent's, so another agent read inside the call (a child built
# or used in a cell) skips them. None outside a call.
_current_config_owner_var: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "current_config_owner", default=None
)

# One defaults instance per config model (built on first use).
_defaults: dict[type[BaseModel], BaseModel] = {TruncationConfig: DEFAULT_TRUNCATION_CONFIG}


def merge_config[ConfigT: BaseModel](base: ConfigT, override: ConfigT | None) -> ConfigT:
    """``base`` with the fields ``override`` set explicitly (``model_fields_set``).

    A field holding a sub-model merges field by field the same way, so an
    override that sets one field of a sub-model keeps the base's others.
    ``None`` returns ``base``. An override built without explicit fields
    (``model_validate`` / ``model_dump`` round trips) is refused: it would
    silently change nothing.
    """
    if override is None:
        return base
    if not override.model_fields_set:
        raise ValueError(
            f"merge_with() received a config with no model_fields_set. "
            f"Was it constructed from model_dump() or model_validate()? "
            f"Config objects must be freshly constructed: "
            f"{type(override).__name__}(field=value)."
        )
    return _merge(base, override)


def _merge[ConfigT: BaseModel](base: ConfigT, override: ConfigT) -> ConfigT:
    updates: dict[str, Any] = {}
    for name in override.model_fields_set:
        value = getattr(override, name)
        base_value = getattr(base, name)
        # Merge field by field only when both hold the same model type: a
        # union-typed field may hold another model, which then replaces the
        # base's value whole (its fields need not exist on the base's model).
        if isinstance(value, BaseModel) and type(value) is type(base_value):
            value = _merge(base_value, value)
        updates[name] = value
    merged = base.model_copy(update=updates)
    # model_copy() skips validation, so check the merged values against the
    # model's own validators (cross-field rules included): an invalid merge
    # raises here. The validated copy is only a check; the result stays the
    # model_copy() one, which keeps the explicit-field metadata
    # (model_fields_set) that merge_config() relies on.
    # by_name=True: _validation_input() keys the values by field name, which
    # this makes an accepted key whatever alias the field declares.
    type(base).model_validate(_validation_input(merged), by_name=True)
    return merged


def _validation_input(model: BaseModel) -> dict[str, Any]:
    """``model``'s values keyed by field name, to re-validate with ``by_name``.

    ``model_dump()`` is not valid validation input: it keys every field by its
    *name* (or its serialization alias) and writes computed fields, which are
    output only, so a model that forbids extras rejects it -- and a field read
    through an ``AliasPath`` has no flat key at all. Field names are used
    instead, and the validating call passes ``by_name=True``, which makes the
    name an accepted key whatever alias the field declares (a plain alias,
    ``AliasChoices`` or an ``AliasPath``, whose value lives at a nested key).

    Every value is isolated first (:func:`_isolated`), so re-validating runs
    this model's own validators -- the cross-field rules -- and cannot write to
    the config it reads. One memo covers every field, so a value two fields
    share is copied once and stays one object in the input. A validator that
    reads both fields sees the same object it would see in the merge.
    """
    memo: dict[int, Any] = {}
    return {name: _isolated(getattr(model, name), memo) for name in type(model).model_fields}


def _isolated(value: Any, memo: dict[int, Any] | None = None) -> Any:
    """``value``, copied far enough that re-validating it cannot write back.

    Pydantic re-runs a nested model's validators on the very instance it is
    handed, not on a copy of it, and such a validator may write to what the
    model holds (append to a list, say). That instance is shared with the base
    config -- ``model_copy()`` copies the top level only -- so the check would
    otherwise change a config it only meant to read.

    A model is copied field by field with this same policy rather than deep
    copied whole: a deep copy takes the callables the model holds with it, and
    copying a bound callable copies the object it is bound to -- an agent
    holding a lock, say -- which cannot be copied at all. The plain containers
    that can hold a model are rebuilt, so the models inside them are reached;
    anything else is passed through, and pydantic re-validates nothing outside
    models.

    ``memo`` maps the identity of every value already copied to its copy, so a
    value reached twice is copied once and a container that holds itself (which
    an ``Any`` field accepts) terminates. A tuple is memoized too, and only
    after its items are copied: an immutable container cannot hold a
    back-reference to itself, but one can reach it through a container this
    walk fills in place (a list, say), and the copy that inner call memoized is
    the one the back-reference names -- so that is the copy to return, and the
    cycle closes on one object.
    """
    if callable(value) and not isinstance(value, BaseModel):
        return value
    if memo is None:
        memo = {}
    elif id(value) in memo:
        return memo[id(value)]
    if isinstance(value, BaseModel):
        clone = value.model_copy(deep=False)
        memo[id(value)] = clone
        for name, field_value in value.__dict__.items():
            clone.__dict__[name] = _isolated(field_value, memo)
        extra = value.__pydantic_extra__
        if extra:
            clone.__pydantic_extra__ = {name: _isolated(item, memo) for name, item in extra.items()}
        return clone
    if type(value) is list:
        items: list[Any] = []
        memo[id(value)] = items
        items.extend(_isolated(item, memo) for item in value)
        return items
    if type(value) is dict:
        entries: dict[Any, Any] = {}
        memo[id(value)] = entries
        for key, item in value.items():
            entries[key] = _isolated(item, memo)
        return entries
    if type(value) in (tuple, set, frozenset):
        isolated = type(value)(_isolated(item, memo) for item in value)
        # Copying the items above may have reached this value again, through a
        # container that was filled in place: that call memoized its own copy of
        # it, and the back-reference names that one. setdefault keeps it.
        return memo.setdefault(id(value), isolated)
    return value


def default_config[ConfigT: BaseModel](config_type: type[ConfigT]) -> ConfigT:
    """The model's own defaults (``DEFAULT_TRUNCATION_CONFIG`` for ``TruncationConfig``)."""
    config = _defaults.get(config_type)
    if config is None:
        config = _defaults[config_type] = config_type()
    return config  # type: ignore[return-value]


def config_overrides(
    configs: Iterable[BaseModel] | None, where: str
) -> dict[type[BaseModel], BaseModel]:
    """``configs=`` of ``where`` keyed by type, checked: config instances, one per type."""
    result: dict[type[BaseModel], BaseModel] = {}
    if configs is None:
        return result
    if isinstance(configs, BaseModel):
        configs = [configs]
    for config in configs:
        if not isinstance(config, BaseModel):
            raise TypeError(
                f"{where} configs= takes config model instances, got {type(config).__name__}"
            )
        if isinstance(config, TruncationConfig):
            raise TypeError(f"{where}: pass a TruncationConfig as truncation=, not in configs=")
        if type(config) in result:
            raise ValueError(f"{where} configs= names {type(config).__name__} twice")
        result[type(config)] = config
    return result


def layer_configs(
    base: Mapping[type[BaseModel], BaseModel], overrides: Mapping[type[BaseModel], BaseModel]
) -> dict[type[BaseModel], BaseModel]:
    """``base`` (resolved configs by type) with each of ``overrides`` merged over it."""
    result = dict(base)
    for config_type, override in overrides.items():
        result[config_type] = merge_config(
            result.get(config_type) or default_config(config_type), override
        )
    return result


def effective[ConfigT: BaseModel](
    config_type: type[ConfigT], agent: Any = None, *, override: ConfigT | None = None
) -> ConfigT:
    """The ``config_type`` instance in force here: read every configurable limit through it.

    First match wins:

    1. The method level: inside a generated method's call (and the code,
       tools and nested calls it runs), the agent's config merged with that
       method's ``@strategy(truncation=...)`` / ``@strategy(configs=[...])``.
       Only for that call's own agent: an ``agent`` passed here that is not
       the one whose method is running (a child built in a cell) skips this
       level and gets its own config.
    2. The agent level, of ``agent`` or, when ``agent`` is ``None``, of the
       agent whose method is running: ``MyAgent(...)`` merged over ``class
       MyAgent(Agent, ...)`` merged over the defaults (``truncation=`` for
       ``TruncationConfig``, ``configs=[...]`` for any other model).
    3. The model's defaults (``DEFAULT_TRUNCATION_CONFIG``, else
       ``config_type()``), outside any agent.

    ``override`` is one more level, merged over the result: the config an
    object was given itself (``CodeActStrategy(config=...)``,
    ``MemoryManager.install(config=...)``), the most specific of all. An
    override without explicit fields (``CodeActConfig()``) changes nothing.

    Models match by exact type. Read it when the limit is used, not when an
    object is built, so an override set later (a method call) applies. The
    lookup uses context variables: asyncio tasks inherit them, plain threads
    do not. Code that starts a thread runs its target in
    ``contextvars.copy_context().run(...)`` to keep the limits of the caller;
    ``asyncio.to_thread`` already does.
    """
    base = _effective(config_type, agent)
    if override is None or not override.model_fields_set:
        return base
    if base is default_config(config_type) and not _sets_a_sub_model_partially(base, override):
        # Nothing set above the defaults: the override is the config in force
        # (its unset fields hold the defaults), the same object it always was.
        return override
    return merge_config(base, override)


def _sets_a_sub_model_partially(base: BaseModel, override: BaseModel) -> bool:
    """Whether ``override`` sets a sub-model field that :func:`merge_config` merges field by field.

    Such a sub-model's unset fields hold its own model's defaults, not the ones
    the enclosing default holds (``TruncationConfig().event_format`` is not
    ``FormatConfig()``), so only the merge keeps the enclosing defaults.
    """
    return any(
        isinstance(value := getattr(override, name), BaseModel)
        and type(value) is type(getattr(base, name))
        for name in override.model_fields_set
    )


def _effective[ConfigT: BaseModel](config_type: type[ConfigT], agent: Any) -> ConfigT:
    """:func:`effective` without its ``override`` level."""
    truncation = config_type is TruncationConfig
    from nooa.runtime.context_vars import _parent_agent_var
    from nooa.util._context import _current_agent_var

    # The agent whose method is running: any agent method call sets
    # _parent_agent_var (nooa.runtime.method_wrapper); the implemented-method
    # path of the runtime also sets _current_agent_var.
    owner = _current_config_owner_var.get()
    running = _current_agent_var.get() or _parent_agent_var.get()
    if agent is None:
        agent = running if running is not None else owner
    # The method level belongs to the agent whose call set it: another agent (a
    # child built, read or running a method inside that call) gets its own
    # config, not the caller's. A level set with no owner (not by the runtime)
    # applies to every agent.
    if owner is None or agent is owner:
        truncation_override = _current_truncation_config_var.get() if truncation else None
        if truncation_override is not None:
            return truncation_override  # type: ignore[return-value]
        overrides = None if truncation else _current_configs_var.get()
        if overrides is not None:
            found = overrides.get(config_type)
            return found if found is not None else default_config(config_type)  # type: ignore[return-value]
    if agent is not None:
        if truncation:
            config = getattr(agent, "_truncation", None)
        else:
            config = (getattr(agent, "_configs", None) or {}).get(config_type)
        if config is not None:
            return config
    return default_config(config_type)
