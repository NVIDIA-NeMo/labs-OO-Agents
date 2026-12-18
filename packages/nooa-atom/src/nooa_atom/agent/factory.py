# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the agent and the model client for a session.

``create_session_agent`` is the session registry's default agent factory:
every session, root or child, is built through it from its
``SessionOptions``. ``default_llm_factory`` is the model factory a host
passes to the registry (``SessionRegistry(store, llm_factory=...)``).
"""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nooa.interactive import InteractiveAgent
from nooa_atom.agent.slash_commands import SlashCommand
from nooa_atom.session.loader import load_agent_class
from nooa_atom.skills.reflection import CORE_BLOCKS, Reflection
from nooa_atom.workspace.controls import behavior_commands
from nooa_atom.workspace.models import workspace_llm_client
from nooa_atom.workspace.options import AtomOptions, configure_session_skills

if TYPE_CHECKING:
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
    session's ``storage`` and ``options.llm``. This function never builds a
    client: a registry with an ``llm_factory`` calls it for every session
    whose options carry no ``llm`` (alias ``options.model``, ``None`` for the
    default model) and passes the result here. Without an ``llm_factory``
    and without ``options.llm``, the class's own default client applies.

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

        # For the user (ACP hosts also show it as a message); the agent gets
        # its own line in the skills status (_note_untrusted_workspace).
        notice = untrusted_workspace_notice(atom_options.working_dir)
        if notice:
            logger.warning("Session in %s: %s", options.workspace, notice)
            if isinstance(agent, AtomAgentBase):
                agent._note_untrusted_workspace()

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


def default_llm_factory(*, workspace_default: str | None = None) -> LLMFactory:
    """A model factory for ``SessionRegistry(llm_factory=...)``.

    The registry calls it as ``factory(alias, workspace)`` for a session
    without a client. A named alias is built with ``workspace_llm_client``,
    against the model configuration of that workspace. No alias means the
    default model: ``workspace_default`` when given, else the workspace's ``AtomOptions.default_model`` (its settings files, then
    ``nooa.interactive.DEFAULT_MODEL``).
    """

    def make(alias: str | None, workspace: Path) -> Any:
        name = alias or workspace_default or AtomOptions.load(workspace).default_model
        return workspace_llm_client(name, workspace)

    return make
