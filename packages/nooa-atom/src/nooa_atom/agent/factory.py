# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the agent and the model for a session.

``create_session_agent`` is the session registry's default agent factory:
every session, root or child, is built through it from its
``SessionOptions``. ``default_llm_factory`` is the model factory a host
passes to the registry (``SessionRegistry(store, llm_factory=...)``): it
loads a ``nooa.llm.LLM`` with ``nooa.llm.load_llm``.
"""

from __future__ import annotations

import inspect
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nooa.interactive import InteractiveAgent
from nooa_atom.agent.slash_commands import SlashCommand
from nooa_atom.session.loader import load_agent_class
from nooa_atom.skills.reflection import CORE_BLOCKS, Reflection
from nooa_atom.workspace.controls import behavior_commands
from nooa_atom.workspace.models import default_model, load_workspace_llm
from nooa_atom.workspace.options import AtomOptions, configure_session_skills

if TYPE_CHECKING:
    from collections.abc import Callable

    from nooa.storage.manager import StorageManager
    from nooa_atom.session.options import SessionOptions
    from nooa_atom.session.registry import LLMFactory

logger = logging.getLogger(__name__)

# Atom agents (AtomAgentBase subclasses) already warned about parameters they do not accept.
_warned_classes: set[type] = set()


def create_session_agent(options: SessionOptions, storage: StorageManager) -> InteractiveAgent:
    """Build the agent ``options.agent_spec`` names, for ``options.workspace``.

    The class is loaded with ``load_agent_class`` (``module:Class`` or a
    ``file.py:Class`` path relative to the workspace). It gets the
    session's ``storage`` and ``options.llm``. This function never loads a
    model: a registry with an ``llm_factory`` calls it for every session
    whose options carry no ``llm`` (alias ``options.model``, ``None`` for the
    default model) and passes the result here. Without ``options.llm`` (no
    ``llm_factory``) the class's own default applies; an interactive agent
    then has no model until the host sets one. A saved session whose model
    no longer loads passes no ``llm`` either: the agent gets its class's own
    model if it declares one (a ``ConfigError`` when that does not load),
    otherwise none until the user chooses one.

    ``AtomAgent`` (or a subclass) also gets its role from ``options.turn_method``
    (``nooa_atom.agent.roles.role_for``): the ``policy`` its ``handle`` turns
    enforce and the ``instructions`` of its static ``role`` block.

    An Atom agent (``nooa_atom.agent:AtomAgent``, a subclass of it, or any
    other subclass of its private base ``AtomAgentBase``) also gets the workspace's
    settings (``AtomOptions``): ``cwd``, ``skills_dirs``, ``summarization``,
    a ``libs_dir`` inside the workspace and, when one is configured
    (``options.render_config`` over ``atom.render_config``), a ``render_config``,
    and for ``AtomAgent`` a ``preload`` (``options.preload`` over ``atom.preload``), each one its ``__init__``
    accepts (a warning names the ones it does not), and then its MCP
    registry and configured skills (``configure_session_skills``) and its
    ``/skills`` and ``/mcp`` controls, before the registry restores any
    snapshot. Connecting remembered MCP servers is async and is left to the
    host's ``prepare`` hook. Any other agent gets only ``storage`` and ``llm``.
    """
    from nooa_atom.agent.agent import AtomAgent
    from nooa_atom.agent.base import AtomAgentBase
    from nooa_atom.agent.roles import role_for

    agent_class = load_agent_class(options.agent_spec, base=options.workspace)
    # Only an Atom agent gets the workspace: an unrelated agent's own
    # cwd/summarization/... parameters mean something else and are left alone.
    is_atom = isinstance(agent_class, type) and issubclass(agent_class, AtomAgentBase)
    atom_options = AtomOptions.load(options.workspace) if is_atom else None

    kwargs: dict[str, Any] = {"storage": storage}
    if options.llm is not None:
        kwargs["llm"] = options.llm
    if atom_options is not None:
        parameters = inspect.signature(agent_class).parameters
        accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
        workspace = Path(atom_options.working_dir)
        if options.additional_skills_dirs:
            extra_skills_dirs = [
                (p if p.is_absolute() else workspace / p).resolve()
                for p in (Path(entry).expanduser() for entry in options.additional_skills_dirs)
            ]
            atom_options.skills_dirs = list(
                dict.fromkeys([*atom_options.skills_dirs, *extra_skills_dirs])
            )
        missing = []
        settings: dict[str, Any] = {
            "cwd": workspace,
            "skills_dirs": atom_options.skills_dirs,
            "summarization": atom_options.summarization,
            "libs_dir": workspace / ".nooa" / "skills",
        }
        render_config = (
            options.render_config
            if options.render_config is not None
            else atom_options.render_config
        )
        if render_config is not None:
            # An explicit session or workspace RenderConfig always wins; without
            # one the agent class keeps its own default.
            settings["render_config"] = render_config
        if issubclass(agent_class, AtomAgent):
            # One turn method (handle): the session's turn_method selects the role.
            settings["policy"], settings["instructions"] = role_for(options.turn_method)
            settings["experimental_done_reflection"] = options.experimental_done_reflection
            settings["experimental_reflection_min_turns"] = (
                options.experimental_reflection_min_turns
            )
            settings["experimental_reflection_min_seconds"] = (
                options.experimental_reflection_min_seconds
            )
            preload = options.preload if options.preload is not None else atom_options.preload
            if preload:
                settings["preload"] = preload
        for name, value in settings.items():
            if name in parameters or accepts_any:
                kwargs[name] = value
            else:
                missing.append(name)
        if missing and agent_class not in _warned_classes:
            _warned_classes.add(agent_class)
            logger.warning(
                "%s.__init__ does not accept %s; the session's workspace settings for %s "
                "are not passed to it (add the parameters or **kwargs and forward them)",
                agent_class.__qualname__,
                ", ".join(missing),
                "them" if len(missing) > 1 else "it",
            )
    agent = agent_class(**kwargs)
    if atom_options is not None:
        from nooa_atom.workspace.settings import untrusted_workspace_notice

        # For the user only (ACP hosts also show it as a message), never the agent.
        notice = untrusted_workspace_notice(atom_options.working_dir)
        if notice:
            logger.warning("Session in %s: %s", options.workspace, notice)

    if atom_options is not None and isinstance(agent, AtomAgentBase):
        # The reflection skill, with the core blocks (registered here only).
        reflection = Reflection(
            atom_options.reflection,
            workspace=atom_options.working_dir,
            host=options.host,
            override=options.reflection,
        )
        reflection.blocks.update(CORE_BLOCKS)
        # Registered, not activated: /reflection works, the model's prompt stays as it was.
        agent.skills.register("nemo.reflection", reflection)
        for warning in configure_session_skills(agent, atom_options):
            logger.warning("Session in %s: %s", options.workspace, warning)
        # The /skills and /mcp controls belong to the agent, not to one host:
        # MCPApprovalRequired tells the user to run /mcp approve. set_controls()
        # also refreshes the skill commands.
        controls = behavior_commands(
            agent,
            atom_options,
            workspace=Path(atom_options.working_dir),
            command_registry=agent.slash_commands,
        )
        agent.slash_commands.set_controls(
            [SlashCommand.for_control(control) for control in controls]
        )
    return agent


class WorkspaceLLMFactory:
    """A model factory for ``SessionRegistry(llm_factory=...)``: aliases of the session's workspace.

    ``factory(alias, workspace, **settings)`` loads ``alias`` with
    ``nooa.llm.load_llm`` against the model configuration of ``workspace``
    (``nooa_atom.workspace.models.load_workspace_llm``), with the load settings
    the registry passes (``reasoning_level``, ``max_output_tokens``). No
    alias means the default model, which ``resolve`` names: ``default``
    when given, else ``workspace_default(workspace)``. A name that is not an
    alias there is a ``nooa.llm.ConfigError``; so is no default.
    """

    def __init__(
        self,
        *,
        default: str | None = None,
        workspace_default: Callable[[Path], str | None] | None = None,
    ) -> None:
        self.default = default
        self.workspace_default = workspace_default

    def resolve(self, alias: str | None, workspace: Path) -> str | None:
        """The alias ``alias`` stands for in ``workspace`` (``None``: the default model)."""
        if alias:
            return alias
        if self.default:
            return self.default
        return self.workspace_default(workspace) if self.workspace_default is not None else None

    def __call__(
        self,
        alias: str | None,
        workspace: Path,
        *,
        reasoning_level: str | None = None,
        max_output_tokens: int | None = None,
    ) -> Any:
        name = self.resolve(alias, workspace)
        if not name:
            from nooa.llm import ConfigError

            raise ConfigError(
                f"no model configured for {workspace}: set NOOA_MODEL or run 'nooa connect'"
            )
        return load_workspace_llm(
            name,
            workspace,
            reasoning_level=reasoning_level,
            max_output_tokens=max_output_tokens,
        )


def default_llm_factory() -> LLMFactory:
    """The model factory headless hosts use (``WorkspaceLLMFactory``).

    No alias means the default model, chosen as the ACP server chooses it:
    ``NOOA_MODEL`` (read when the factory is made), else the session
    workspace's ``atom.default_model`` setting, else the first alias its
    model configuration names (``nooa_atom.workspace.models.default_model``).
    Without any of them a load is a ``ConfigError``. The default applies to
    new sessions and to saved sessions that never recorded a model (they
    reopen on the current default, which may have changed). A saved
    session whose recorded model no longer loads waits for the user to
    choose one (``SessionRegistry``).
    """
    return WorkspaceLLMFactory(
        default=os.environ.get("NOOA_MODEL") or None,
        workspace_default=default_model,
    )
