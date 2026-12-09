# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load an agent class from a ``module:Class`` spec and build the agent for a session."""

import hashlib
import importlib
import importlib.util
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

from pydantic import BaseModel

from nooa.interactive import InteractiveAgent
from nooa.media import Media
from nooa.storage.manager import StorageManager
from nooa_atom.session.media_items import (
    MEDIA_MESSAGE_TYPE,
    media_from_record,
    parts_from_record,
    parts_without_media,
)
from nooa_atom.session.options import SessionOptions

logger = logging.getLogger(__name__)

AgentFactory = Callable[[SessionOptions, StorageManager], InteractiveAgent]
"""Builds the agent for a session from its options and its storage."""


ATOM_AGENT = "nooa_atom.agent:AtomAgent"
"""The Atom agent. ``nooa_atom.agent.agent:AtomAgent`` names the same class."""
LEGACY_AGENT_SPECS = {
    # What nooa-coder, the package before nooa-atom, recorded.
    "nooa_coder.coding.agent:CodingAgent": ATOM_AGENT,
    "nooa_coder.coding.experimental_agent:ExperimentalCodingAgent": ATOM_AGENT,
    # Spellings from before the agent moved out of nooa-cli.
    "nooa_cli.coding.agent:CodingAgent": ATOM_AGENT,
    "nooa_cli.coding.experimental_agent:ExperimentalCodingAgent": ATOM_AGENT,
    # What the nooa-acp server records as a session's agent.
    "CodingAgent": ATOM_AGENT,
    # ExperimentalAtomAgent was removed; it differed from AtomAgent only in its
    # prompt wording and the missing context-usage block, so its saved sessions
    # (and those of the experimental agents before it) load as AtomAgent.
    "nooa_atom.agent:ExperimentalAtomAgent": ATOM_AGENT,
    # The spike spelling of today's AtomAgent (before it became the Atom agent).
    "nooa_atom.agent.unified:UnifiedAtomAgent": ATOM_AGENT,
}
"""Agent specs older hosts saved, and the spec that loads the class that replaced each."""

LEGACY_MODULE_PREFIXES = {
    "nooa_coder.coding.": "nooa_atom.agent.",
    "nooa_coder.": "nooa_atom.",
}
"""Module prefixes nooa-coder recorded, and the nooa-atom modules that replaced them.

The first matching prefix applies, so the more specific one comes first. Used
for agent specs and session item types (:func:`canonical_module`); snapshot
class paths recorded as ``nooa_coder.*`` are not mapped and do not restore.
"""


def canonical_module(module_name: str) -> str:
    """The module to import for ``module_name``: its nooa-atom name if nooa-coder recorded it."""
    for old, new in LEGACY_MODULE_PREFIXES.items():
        if f"{module_name}.".startswith(old):
            return (new + f"{module_name}.".removeprefix(old)).rstrip(".")
    return module_name


def canonical_agent_spec(spec: str) -> str:
    """The spec to load for ``spec``: its replacement if an older host saved it, else itself."""
    return LEGACY_AGENT_SPECS.get(spec, spec)


class AgentSpecError(ValueError):
    """The agent spec is malformed or does not name an ``InteractiveAgent`` class."""


def load_agent_class(spec: str, *, base: str | Path | None = None) -> type[InteractiveAgent]:
    """Load the ``InteractiveAgent`` class a spec names.

    ``spec`` is ``module:Class`` (the class part may be dotted) or
    ``path/to/file.py:Class``. A file spec is one whose module part ends in
    ``.py``, contains ``/`` or starts with ``.`` or ``~``; a relative path
    resolves against ``base`` (the session's workspace) when given, else
    the process directory. Each file is imported under a module name unique
    to its resolved path and cached until the file changes, so two agent
    files never share a ``sys.modules`` entry and an unchanged file gives
    the same class every time. Spellings saved by older hosts (the
    ``nooa_cli.*`` coding agents) and removed agents (the experimental
    coding agents) load the classes that replaced them.

    Raises ``AgentSpecError`` for a malformed spec, a module or file that
    cannot be imported, a missing class, or a class that is not an
    ``InteractiveAgent``.
    """
    spec = canonical_agent_spec(spec)
    module_name, _, class_path = spec.rpartition(":")
    class_path = class_path.strip()
    if not module_name or not class_path:
        raise AgentSpecError(
            f"Agent spec {spec!r} must look like 'module:Class' or 'file.py:Class'"
        )
    target: Any
    if is_file_spec(module_name):
        file_path = Path(module_name).expanduser()
        if not file_path.is_absolute() and base is not None:
            file_path = Path(base).expanduser() / file_path
        file_path = file_path.resolve()
        if not file_path.is_file():
            raise AgentSpecError(f"Agent module file not found: {file_path}")
        try:
            target = _load_agent_file(file_path)
        except Exception as exc:
            raise AgentSpecError(f"Cannot import agent file {str(file_path)!r}: {exc}") from exc
    else:
        try:
            target = importlib.import_module(module_name)
        except ImportError as exc:
            raise AgentSpecError(f"Cannot import module {module_name!r}: {exc}") from exc
    for part in class_path.split("."):
        try:
            target = getattr(target, part)
        except AttributeError as exc:
            raise AgentSpecError(f"{module_name!r} has no attribute {class_path!r}") from exc
    if not (isinstance(target, type) and issubclass(target, InteractiveAgent)):
        raise AgentSpecError(f"{spec!r} is not an InteractiveAgent subclass")
    return target


def is_file_spec(module_name: str) -> bool:
    return module_name.endswith(".py") or "/" in module_name or module_name.startswith((".", "~"))


# Loaded file-based agent modules by resolved path: (mtime_ns, module).
_FILE_AGENT_MODULES: dict[Path, tuple[int, ModuleType]] = {}


def _load_agent_file(file_path: Path) -> ModuleType:
    """Import an agent file under a module name unique to its resolved path.

    Each file gets its own ``sys.modules`` entry, so loading a second file
    does not replace the first one's entry (classes resolve string
    annotations through ``sys.modules[cls.__module__]``). Loading the same
    unchanged file again returns the same module, and so the same classes.
    """
    mtime = file_path.stat().st_mtime_ns
    cached = _FILE_AGENT_MODULES.get(file_path)
    if cached is not None and cached[0] == mtime:
        return cached[1]

    digest = hashlib.sha256(str(file_path).encode()).hexdigest()[:16]
    module_name = f"_nooa_custom_agent_{digest}"
    parent_str = str(file_path.parent)
    inserted = False
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)
        inserted = True

    try:
        mod_spec = importlib.util.spec_from_file_location(module_name, file_path)
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Cannot load module from {file_path}")
        module = importlib.util.module_from_spec(mod_spec)
        # Some code (dataclasses with postponed annotations, typing.get_type_hints)
        # resolves a class's string annotations via sys.modules[cls.__module__];
        # that lookup fails unless the module is registered before exec_module()
        # runs the file's class definitions.
        previous = sys.modules.get(module_name)
        sys.modules[module_name] = module
        try:
            mod_spec.loader.exec_module(module)
        except BaseException:
            # A failed reload of an edited file keeps the last good version.
            if previous is None:
                sys.modules.pop(module_name, None)
            else:
                sys.modules[module_name] = previous
            raise
    finally:
        if inserted:
            sys.path.remove(parent_str)
    _FILE_AGENT_MODULES[file_path] = (mtime, module)
    return module


def load_typed(type_name: str | None, data: Any) -> Any:
    """Rebuild a value recorded as JSON data and the ``module:qualname`` of its class.

    Pydantic classes come back as instances of that class; anything else
    (and a class that cannot be imported or validated) stays JSON data.
    ``data`` is a JSON string or already-decoded JSON.
    """
    value = json.loads(data) if isinstance(data, str) else data
    if not type_name:
        return value
    module_name, _, qualname = type_name.partition(":")
    if type_name == MEDIA_MESSAGE_TYPE:
        # A message with media: a tuple of its text and its pictures.
        parts = parts_from_record(value)
        if parts is None:
            # A medium's class no longer resolves, or the record is damaged. The recorded data
            # must not become ordinary input: the text is kept and each medium is a notice.
            logger.warning("A recorded message with media could not be restored")
            return parts_without_media(value)
        return parts
    if module_name == "builtins" or not qualname:
        return value
    module_name = canonical_module(module_name)
    try:
        target: Any = importlib.import_module(module_name)
        for part in qualname.split("."):
            target = getattr(target, part)
    except (ImportError, AttributeError):
        logger.warning("Cannot import %s; keeping the value as JSON data", type_name)
        return value
    if isinstance(target, type) and issubclass(target, Media):
        # A picture (or other medium) that was sent to the session as an item.
        try:
            return media_from_record(target, value)
        except ValueError:
            logger.warning("Recorded data is not a %s; keeping JSON data", type_name)
            return value
    if not (isinstance(target, type) and issubclass(target, BaseModel)):
        return value
    try:
        return target.model_validate(value)
    except Exception:
        logger.warning("Recorded data does not validate as %s; keeping JSON data", type_name)
        return value
