# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SkillRegistry — discover, load, and activate skills on an agent."""

import asyncio
import fnmatch
import glob
import importlib.util
import inspect
import logging
import sys
import threading
from collections.abc import Awaitable, Iterable, Mapping
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Literal

from nooa.context_blocks.models import Context
from nooa.setup_log import setup_event
from nooa.skill import Skill, TextSkill

logger = logging.getLogger(__name__)


def _report_skipped(name: str, reason: str) -> None:
    """Publish only a skill identifier and a fixed reason; worker logs hold the traceback."""
    setup_event("skill", name, "skipped", detail=reason, level=logging.WARNING)


def _warn_replacement(message: str, *args: str) -> None:
    """A host logging failure must not interrupt a committed skill replacement."""
    try:
        logger.warning(message, *args, stacklevel=2)
    except Exception:
        pass


ENTRY_POINT_GROUP = "nooa.skills"

# Package imports mutate process-global import state. Serialize mutations made
# by registries, including rollback, so concurrent registry operations cannot
# observe one another's temporary sys.path/sys.modules state.
_PACKAGE_IMPORT_LOCK = threading.RLock()


@dataclass(frozen=True)
class _SkillSource:
    """Recipe for constructing a fresh skill object for one agent."""

    kind: Literal["package", "python", "text"]
    path: Path
    target: str | None = None
    module_name: str | None = None


_RESERVED_ATTRS = frozenset(
    {
        "runtime",
        "event_manager",
        "context_manager",
        "_storage",
        "_llm",
        "render_config",
    }
)


def _package_search_paths(lib_dir: Path, top_package: str) -> tuple[str, ...]:
    """Find import roots for flat, package, and src package layouts."""
    candidates = [lib_dir.parent]
    lib_dir_is_package = lib_dir.name == top_package and (lib_dir / "__init__.py").is_file()
    if not lib_dir_is_package and (
        (lib_dir / top_package).is_dir() or (lib_dir / f"{top_package}.py").is_file()
    ):
        candidates.append(lib_dir)
    src_dir = lib_dir / "src"
    if (src_dir / top_package).is_dir() or (src_dir / f"{top_package}.py").is_file():
        candidates.append(src_dir)
    return tuple(dict.fromkeys(str(path) for path in candidates))


# ---------------------------------------------------------------------------
# Skill loading utilities (formerly in skill_manager.py)
# ---------------------------------------------------------------------------


def skill_from_module(
    module: Any, module_name: str, source: str = "", *, report_name: str | None = None
) -> "Skill | None":
    """Extract a ``Skill`` instance from an already-imported module.

    Resolution order:

    1. Module-level ``skill`` attribute that is a ``Skill`` instance.
    2. First ``Skill`` subclass *defined in this module*
       (``cls.__module__`` equals ``module_name``).
    3. First re-exported ``Skill`` subclass in the module namespace.

    Returns ``None`` when none found, or when the class can't be
    instantiated without args. All failures log at WARNING.
    """
    explicit = vars(module).get("skill")
    if isinstance(explicit, Skill):
        return explicit

    local: list[type] = []
    reexported: list[type] = []
    for _name, obj in vars(module).items():
        if not inspect.isclass(obj):
            continue
        if not issubclass(obj, Skill):
            continue
        if obj is Skill or obj is TextSkill:
            continue
        if obj.__module__ == module_name:
            local.append(obj)
        else:
            reexported.append(obj)
    candidates = local + reexported
    if not candidates:
        if report_name is not None:
            _report_skipped(report_name, "module does not export a Skill")
        return None
    if len(candidates) > 1:
        picked = candidates[0]
        extras = ", ".join(c.__name__ for c in candidates[1:])
        logger.warning(
            "%s defines multiple Skill subclasses; using %s, ignoring: %s",
            source or module_name,
            picked.__name__,
            extras,
        )
    cls = candidates[0]
    try:
        return cls()
    except TypeError:
        logger.warning(
            "%s skipped: class %s needs constructor args "
            "(Python skills must have a zero-arg __init__)",
            source or module_name,
            cls.__name__,
            exc_info=True,
        )
        if report_name is not None:
            _report_skipped(report_name, "skill constructor failed")
        return None
    except Exception:
        logger.warning(
            "%s skipped: %s.__init__ raised",
            source or module_name,
            cls.__name__,
            exc_info=True,
        )
        if report_name is not None:
            _report_skipped(report_name, "skill constructor failed")
        return None


def _load_python_skill(
    path: Path,
    *,
    module_instance_key: str = "",
) -> "tuple[Skill | None, str | None]":
    """Import *path* and extract a ``Skill`` via :func:`skill_from_module`."""
    suffix = f"_{module_instance_key}" if module_instance_key else ""
    module_name = (
        f"_nooa_skill_{path.stem}_{abs(hash(str(path.resolve()))) & 0xFFFFFFFF:08x}{suffix}"
    )
    try:
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            logger.warning("Skill file %s skipped: could not build import spec", path)
            _report_skipped(path.name, "import spec unavailable")
            return None, None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
    except Exception:
        logger.warning("Skill file %s skipped: import failed", path, exc_info=True)
        _report_skipped(path.name, "module import failed")
        return None, None

    try:
        skill = skill_from_module(
            module, module_name, source=f"Skill file {path}", report_name=path.name
        )
        if skill is None:
            sys.modules.pop(module_name, None)
            return None, None
        return skill, module_name
    except Exception:
        sys.modules.pop(module_name, None)
        raise


_PENDING_DETACHES: set[asyncio.Task[Any]] = set()


def _finish_detach(detach: Awaitable[Any]) -> None:
    """Run an async ``detach()`` from synchronous code: as a task inside a loop, else to completion."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(_await(detach))
        return
    task = loop.create_task(_await(detach))
    _PENDING_DETACHES.add(task)
    task.add_done_callback(_PENDING_DETACHES.discard)


async def _await(awaitable: Awaitable[Any]) -> Any:
    return await awaitable


def _release_channels(agent: Any, skill: Any) -> None:
    """Remove the channels *skill* registered on *agent*, stopping their producers.

    Runs after the registry detaches a skill, not in ``Skill.detach()``, so
    a skill that overrides ``detach()`` without calling ``super()`` still
    loses its channels.
    """
    qm = getattr(agent, "queue_manager", None)
    remove_owned = getattr(qm, "remove_owned", None)
    if not callable(remove_owned):
        return
    try:
        remove_owned(skill)
    except Exception:
        logger.warning("Failed to remove the channels of skill %r", skill, exc_info=True)


_NO_ATTR = object()


def _own_attr(obj: Any, attr: str) -> Any:
    """*obj*'s own instance value for *attr*, or ``_NO_ATTR``.

    Not ``getattr``: a value found on the class (a method, a default) must come
    back by deleting the instance value, not by being written onto the instance.
    """
    return getattr(obj, "__dict__", {}).get(attr, _NO_ATTR)


def _attach_or_release(agent: Any, skill: Any, attr: str, previous: Any = _NO_ATTR) -> None:
    """Attach *skill*, already set as ``agent.<attr>``; undo both if ``attach()`` raises.

    On failure, remove the channels the skill registered and give ``agent.<attr>``
    back its ``previous`` instance value (see ``_own_attr``), or delete it so the
    class attribute, if any, shows again. The agent never keeps a skill the
    registry does not list.
    """
    try:
        skill.attach(agent)
    except BaseException:
        _release_channels(agent, skill)
        if getattr(agent, attr, None) is skill:
            if previous is _NO_ATTR:
                delattr(agent, attr)
            else:
                setattr(agent, attr, previous)
        raise


def _is_python_skill_file(entry: Path) -> bool:
    """True if *entry* is a candidate Python skill file."""
    return entry.is_file() and entry.suffix == ".py" and not entry.name.startswith("_")


class SkillRegistry(Skill):
    """Manages skill discovery, loading, and activation.

    Three-stage lifecycle:
    1. **Discover** — find all available skills (entry points, dirs, libs).
    2. **Load** — instantiate + attach a filtered subset to the agent.
    3. **Activate** — make loaded skills visible to the LLM via doc(self).

    Usage in agent constructor::

        self.skills.load(['nemo.*'])
        self.skills.activate(['nemo.shell', 'nemo.repo'])

    Cleanup of superseded skills is deliberately split in two:

    * **Skill objects and their classes are never torn down.** A reload
      builds a new object; agents holding the old one keep working against
      it, and it is collected once the last reference goes away. Lifetime
      is by reference, not by registry bookkeeping.
    * **Synthetic modules are tracked and reclaimed.** Every standalone
      ``.py`` load gets a unique module name recorded in
      ``_python_modules``. :meth:`reload` drops the module it replaces and
      :meth:`shutdown` drops all of them, each only when ``sys.modules``
      still holds the object this registry installed, so a third party that
      replaced the entry is left alone. Failed loads unwind immediately.

    Package skills follow the same rule for objects, but refresh
    ``sys.modules`` under the top-level package on reload instead of using
    a synthetic name, restoring the previous state if the reload fails.
    """

    __agentdoc_skip__ = True
    __nosnapshot__ = True
    context_block = ("skills", Context(expr="self.status()"))

    def __init__(self, agent: Any) -> None:
        self._agent = agent
        self._discovered: dict[str, _SkillEntry] = {}
        self._loaded: set[str] = set()
        self._activated: set[str] = set()
        self._attr_map: dict[str, str] = {}  # registry name → actual attr name on agent
        self._load_order: list[str] = []  # deterministic dependency-safe teardown order
        self._sources: dict[str, _SkillSource] = {}
        self._python_modules: dict[str, Any] = {}  # local synthetic name → imported module
        # Skills not loaded because the agent already has their attribute
        # name: registry name → the line shown to the agent (name_conflicts()).
        self._name_conflicts: dict[str, str] = {}
        # Lines a host or skill adds to the status (add_notice()), in order.
        self._notices: list[str] = []
        self._load_generation = 0
        self._discover()
        super().__init__()

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def _discover(self) -> None:
        """Scan entry points for registered skills."""
        try:
            eps = entry_points(group=ENTRY_POINT_GROUP)
        except Exception:
            _report_skipped(ENTRY_POINT_GROUP, "entry point discovery failed")
            eps = []
        for ep in eps:
            self._discovered[ep.name] = _SkillEntry(
                name=ep.name,
                entry_point=ep,
                category=ep.name.split(".")[0] if "." in ep.name else "",
            )

    def discovered(self) -> list[str]:
        """All discovered skill names (category/name format)."""
        return sorted(self._discovered.keys())

    def entry(self, name: str) -> "_SkillEntry | None":
        """Return the discovery record for *name*, or ``None`` if unknown.

        Public accessor for a single discovered entry (``name``,
        ``category``, ``entry_point``). Host code (e.g. a host's
        completer) uses this instead of reaching into ``_discovered``.
        """
        return self._discovered.get(name)

    def discover_libs(self, libs_path: "Path", *, names: Iterable[str] | None = None) -> None:
        """Scan a libs directory and register each skill in it.

        Each subdirectory containing a pyproject.toml is imported and
        registered. The Skill subclass from __init__.py is used if found;
        otherwise a Skill(module) fallback wraps the module.

        The registry name is read from the pyproject.toml entry_points
        (``[project.entry-points."nooa.skills"]``). If no
        entry_point is declared, falls back to ``local.<lib_name>``.

        A subdirectory with a SKILL.md and no pyproject.toml registers as the
        TextSkill ``local.<dir_name>``. As on every load path, a skill whose
        attribute the agent already has from elsewhere is skipped and listed
        in :meth:`name_conflicts`.

        Args:
            libs_path: Directory containing skill packages and text skills.
            names: Only the subdirectories with these names (default: all).
        """
        from pathlib import Path

        libs_path = Path(libs_path)
        if not libs_path.is_dir():
            return
        only = None if names is None else frozenset(names)
        for entry in sorted(libs_path.iterdir()):
            if only is not None and entry.name not in only:
                continue
            if (
                entry.is_dir()
                and not (entry / "pyproject.toml").exists()
                and ((entry / "SKILL.md").exists() or (entry / "skill.md").exists())
            ):
                self._register_local_text_skill(entry)
        self._discover_packages(libs_path, only)

    def _discover_packages(self, libs_path: "Path", only: frozenset[str] | None = None) -> None:
        """Import and register each pyproject.toml subdirectory of ``libs_path`` (named in ``only``)."""
        libraries = [
            entry
            for entry in sorted(libs_path.iterdir())
            if entry.is_dir()
            and (entry / "pyproject.toml").exists()
            and (only is None or entry.name in only)
        ]
        for lib_dir in libraries:
            lib_name = lib_dir.name
            reg_name, target = self._read_skill_entry(lib_dir, lib_name)
            if reg_name in self._loaded:
                continue
            if self._attr_taken(reg_name):
                self._note_name_conflict(reg_name)  # its attribute is something else's
                continue
            try:
                skill = self._import_lib(lib_dir, lib_name, target)
                if skill is not None:
                    skill._source_dir = lib_dir
                    self.register(reg_name, skill)
                    self._sources[reg_name] = _SkillSource(
                        "package",
                        lib_dir.resolve(),
                        target=target or lib_name,
                    )
            except Exception:
                logger.warning("Library %s skipped", lib_name, exc_info=True)
                _report_skipped(lib_name, "package import or registration failed")

    @staticmethod
    def _read_skill_entry(lib_dir: "Path", lib_name: str) -> tuple[str, str | None]:
        """Read the first skill registry name and import target from pyproject.toml.

        Falls back to ``local.<lib_name>`` if no entry_point is declared.
        """
        import tomllib

        pyproject = lib_dir / "pyproject.toml"
        try:
            with open(pyproject, "rb") as f:
                data = tomllib.load(f)
            eps = data.get("project", {}).get("entry-points", {}).get(ENTRY_POINT_GROUP, {})
            if eps:
                # One directory is one library skill. Its entry-point value is
                # authoritative: the import package need not match the library
                # directory name or the project distribution name.
                name, target = next(iter(eps.items()))
                return name, target if isinstance(target, str) else None
        except Exception:
            pass
        return f"local.{lib_name}", None

    def _import_lib(
        self,
        lib_dir: "Path",
        lib_name: str,
        target: str | None = None,
        previous_module_state: dict[str, Any] | None = None,
    ) -> "Skill | None":
        """Freshly import a library package and construct one local Skill object.

        Existing agents keep their old class and module objects through normal
        Python references. ``sys.modules`` is only refreshed so this load sees
        current source; it is not treated as NOOA-owned lifecycle state.
        """
        module_name, _, attr_path = (target or lib_name).partition(":")
        top_package = module_name.split(".", 1)[0]
        search_paths = _package_search_paths(lib_dir, top_package)
        prefix = top_package + "."
        with _PACKAGE_IMPORT_LOCK:
            previous_modules = {
                key: module
                for key, module in sys.modules.items()
                if key == top_package or key.startswith(prefix)
            }
            if previous_module_state is not None:
                previous_module_state.update(previous_modules)
            original_path = list(sys.path)
            for key in previous_modules:
                sys.modules.pop(key, None)
            sys.path[:] = [*search_paths, *(p for p in original_path if p not in search_paths)]
            importlib.invalidate_caches()
            try:
                module = importlib.import_module(module_name)

                if attr_path:
                    value: Any = module
                    for part in attr_path.split("."):
                        value = getattr(value, part)
                    if isinstance(value, Skill):
                        return value
                    if inspect.isclass(value) and issubclass(value, Skill):
                        return value()
                    raise TypeError(f"Library {lib_name!r} target {target!r} is not a Skill")

                skill = skill_from_module(
                    module,
                    module_name,
                    source=f"Library {lib_name!r}",
                )
                if skill is None:
                    raise TypeError(f"Library {lib_name!r} does not export a Skill")
                return skill
            except Exception:
                self._restore_package_modules(sys.modules, top_package, previous_modules)
                raise
            finally:
                sys.path[:] = original_path

    def discover_skills_dirs(self, dirs: "list[Path]") -> None:
        """Scan skill roots for packaged libraries, TextSkills, and Python skills.

        Immediate child directories with a ``pyproject.toml`` are imported
        as packages, using their ``nooa.skills`` entry-point
        metadata. TextSkills (SKILL.md directories) register as
        cmd.<skill_id>. Python skills (.py files with Skill subclass) register
        as ext.<name>.

        Args:
            dirs: List of skill roots to scan.
        """
        from pathlib import Path

        skill_roots = [Path(path) for path in dirs if Path(path).is_dir()]
        for skills_dir in skill_roots:
            self._discover_packages(skills_dir)
            for entry in sorted(skills_dir.iterdir()):
                if entry.is_dir():
                    skill_md = entry / "SKILL.md"
                    if not skill_md.exists():
                        skill_md = entry / "skill.md"
                    if skill_md.exists():
                        self._register_text_skill(entry)
                elif _is_python_skill_file(entry):
                    self._register_python_skill(entry)

    def _register_text_skill(self, entry: "Path") -> None:
        """Register a TextSkill from a SKILL.md directory."""
        from nooa.skill import TextSkill

        try:
            skill = TextSkill(path=entry)
            reg_name = f"cmd.{skill.id}"
            if reg_name in self._loaded:
                return
            if self._attr_taken(reg_name):
                self._note_name_conflict(reg_name)
                return
            self.register(reg_name, skill)
            self._sources[reg_name] = _SkillSource("text", entry.resolve())
        except Exception:
            logger.warning("TextSkill %s skipped", entry, exc_info=True)
            _report_skipped(entry.name, "text skill registration failed")

    def name_conflicts(self) -> list[str]:
        """One line per skill skipped because the agent already has its attribute name."""
        return [self._name_conflicts[name] for name in sorted(self._name_conflicts)]

    def add_notice(self, line: str) -> None:
        """Show ``line`` in the skills status (once; e.g. a skills directory no longer loaded)."""
        if line not in self._notices:
            self._notices.append(line)

    def notices(self) -> list[str]:
        """The status lines added with :meth:`add_notice`, in order."""
        return list(self._notices)

    def name_conflict(self, name: str) -> str | None:
        """The name-conflict line for skill ``name``, or None if it has none."""
        return self._name_conflicts.get(name)

    def _note_name_conflict(self, reg_name: str) -> None:
        """Record (and warn once) that ``reg_name`` was skipped: its attribute is taken."""
        attr = self._attr_name(reg_name)
        line = (
            f"skill {reg_name.split('.')[-1]!r} not loaded: the agent already has an "
            f"attribute named {attr}; rename the skill"
        )
        if self._name_conflicts.get(reg_name) != line:
            logger.warning("Skill %s: %s", reg_name, line)
            setup_event("skill", reg_name, "skipped", detail=line, level=logging.WARNING)
        self._name_conflicts[reg_name] = line

    def _attr_taken(self, name: str) -> bool:
        """Whether the agent has ``name``'s attribute from something other than this skill."""
        attr = self._attr_name(name)
        return name not in self._loaded and (
            hasattr(self._agent, attr) or attr in set(self._attr_map.values())
        )

    def _register_local_text_skill(self, entry: "Path") -> None:
        """Register a SKILL.md directory of a libs dir as ``local.<dir_name>``."""
        from nooa.skill import TextSkill

        reg_name = f"local.{entry.name}"
        if reg_name in self._loaded:
            return
        if self._attr_taken(reg_name):
            self._note_name_conflict(reg_name)
            return
        try:
            skill = TextSkill(path=entry)
            self.register(reg_name, skill)
            self._sources[reg_name] = _SkillSource("text", entry.resolve())
        except Exception:
            logger.warning("Text skill %s skipped", entry, exc_info=True)
            _report_skipped(entry.name, "text skill registration failed")

    def _register_python_skill(self, entry: "Path") -> None:
        """Register a Python skill from a .py file."""

        module_name: str | None = None
        try:
            skill, module_name = _load_python_skill(
                entry,
                module_instance_key=self._next_module_instance_key(),
            )
            if skill is not None:
                skill._source_dir = entry.parent
                name = entry.stem.replace("-", "_").replace(" ", "_")
                reg_name = f"ext.{name}"
                taken = reg_name not in self._loaded and self._attr_taken(reg_name)
                if taken:
                    self._note_name_conflict(reg_name)
                if reg_name not in self._loaded and not taken:
                    self.register(reg_name, skill)
                    if module_name is not None:
                        self._python_modules[module_name] = sys.modules[module_name]
                    self._sources[reg_name] = _SkillSource(
                        "python",
                        entry.resolve(),
                        module_name=module_name,
                    )
                elif module_name is not None:
                    sys.modules.pop(module_name, None)
        except Exception:
            if module_name is not None:
                sys.modules.pop(module_name, None)
            logger.warning("Python skill %s skipped", entry, exc_info=True)
            _report_skipped(entry.name, "Python skill registration failed")

    def _next_module_instance_key(self) -> str:
        """Return a unique key for a freshly loaded standalone skill module."""
        self._load_generation += 1
        return f"{id(self):x}_{self._load_generation:x}"

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def loaded(self) -> list[str]:
        """Currently loaded (attached) skill names."""
        return sorted(self._loaded)

    def load(self, patterns: list[str]) -> None:
        """Load skills matching patterns from the discovered set.

        Patterns support fnmatch globs: 'nemo.*', '*', 'nemo.shell'.
        Skills with empty constructors are auto-instantiated. Skills requiring
        args must be constructed manually and registered via register().
        """
        matched = self._match(patterns, set(self._discovered.keys()))
        changed = False
        for name in sorted(matched):
            if name in self._loaded:
                continue
            entry = self._discovered[name]
            try:
                skill_cls = entry.entry_point.load()
                if isinstance(skill_cls, type) and issubclass(skill_cls, Skill):
                    skill = skill_cls()
                elif isinstance(skill_cls, Skill):
                    skill = skill_cls
                else:
                    logger.warning("Entry point %s did not resolve to a Skill", name)
                    _report_skipped(name, "entry point did not resolve to a Skill")
                    continue
                attr_name = name.split(".")[-1] if "." in name else name
                attr_name = attr_name.replace("-", "_")
                if attr_name.startswith("_") or attr_name in _RESERVED_ATTRS:
                    logger.warning("Refusing to load skill with reserved name %s", attr_name)
                    setup_event(
                        "skill",
                        name,
                        "skipped",
                        detail=f"the name {attr_name} is reserved",
                        level=logging.WARNING,
                    )
                    continue
                held_by = self._protected_conflict(name, attr_name, skill)
                if held_by is not None:
                    logger.warning(
                        "Refusing to load skill %s as '%s': %s",
                        name,
                        attr_name,
                        held_by,
                    )
                    setup_event(
                        "skill",
                        name,
                        "skipped",
                        detail=f"cannot be self.{attr_name}: {held_by}",
                        level=logging.WARNING,
                    )
                    continue
                # A discovered skill never takes an attribute that is already
                # used; explicit register() may replace an inactive owner.
                if self._attr_taken(name):
                    self._note_name_conflict(name)
                    continue
                previous = _own_attr(self._agent, attr_name)
                setattr(self._agent, attr_name, skill)
                _attach_or_release(self._agent, skill, attr_name, previous)
                self._loaded.add(name)
                self._attr_map[name] = attr_name
                self._load_order.append(name)
                self._hide_skill(name)
                changed = True
                logger.info("Loaded skill %s as self.%s", name, attr_name)
                setup_event("skill", name, "loaded", detail=f"self.{attr_name}")
            except Exception:
                logger.warning("Failed to load skill %s", name, exc_info=True)
                _report_skipped(name, "entry point load or attachment failed")
        if changed:
            self._refresh_host_commands()

    def _protected_conflict(self, name: str, attr: str, skill: Any = None) -> str | None:
        """Describe why *name* may not take over *attr*, or None if it may.

        Each normalized agent attribute has one registry owner. An explicitly
        registered skill may replace an inactive owner (see
        ``_replace_inactive_owner``), but not an active one: the model has
        already been told about it.
        Agents also declare the attributes carrying their own tools via
        ``__protected_skill_attrs__``. Those may be claimed once: a second
        claimant removes the tool while the model is still told it has one.

        Protection cannot depend on the attribute being skill-owned. An agent
        assigns some of them directly — ``self.skills = SkillRegistry(self)`` —
        so they have no ``_attr_map`` entry, and keying only on ownership left
        exactly those unguarded. Binding an existing object to its own name is
        still allowed, which is how a skill assigned in ``__init__`` registers
        itself. Both ``register()`` and ``load()`` consult this, so the explicit
        and discovered paths cannot drift apart.
        """
        owner = self._attr_owner(attr)
        if owner == name:
            return None
        if owner is not None and owner in self._activated:
            return f"already provided by {owner!r}"
        protected = getattr(type(self._agent), "__protected_skill_attrs__", frozenset())
        if attr not in protected:
            return None
        if owner is not None:
            return f"already provided by {owner!r}"
        if hasattr(self._agent, attr) and getattr(self._agent, attr, None) is not skill:
            return "assigned directly by the agent"
        return None

    def _attr_owner(self, attr: str) -> str | None:
        """Return the registry name that owns *attr*, if any."""
        return next((held for held, held_attr in self._attr_map.items() if held_attr == attr), None)

    def _replace_inactive_owner(self, name: str, attr: str) -> str | None:
        """Unload the inactive skill holding *attr* so *name* becomes its only owner.

        Return the unloaded owner's name, if any.
        """
        owner = self._attr_owner(attr)
        if owner is None or owner == name:
            return None
        previous: Any = getattr(self._agent, attr, None)
        if previous is not None and getattr(previous, "_agent", None) is self._agent:
            detach = getattr(previous, "detach", None)
            if callable(detach):
                result = detach()
                if inspect.isawaitable(result):
                    # A text skill's detach() is async (it closes the shell),
                    # but register() is not.
                    _finish_detach(result)
            _release_channels(self._agent, previous)
        self._loaded.discard(owner)
        del self._attr_map[owner]
        self._load_order.remove(owner)
        return owner

    def register(
        self, name: str, skill_or_cls: "Skill | type[Skill] | None" = None, /, **kwargs
    ) -> None:
        """Register a skill by name, assigning it as self.<leaf_name>.

        Three modes:
          register('nemo.shell', cwd='...')             — load class from entry points, construct with kwargs
          register('nemo.shell', ShellTools, cwd='..') — explicit class + kwargs
          register('nemo.shell', existing_instance)    — pre-constructed instance

        The leaf of `name` (after last '.') becomes the attr on the agent.
        """
        if skill_or_cls is None:
            entry = self._discovered.get(name)
            if entry is None or entry.entry_point is None:
                raise KeyError(f"Skill {name!r} not found in entry points")
            skill_or_cls = entry.entry_point.load()

        skill: Any
        if isinstance(skill_or_cls, type) and issubclass(skill_or_cls, Skill):
            skill = skill_or_cls(**kwargs)
        elif isinstance(skill_or_cls, Skill):
            if kwargs:
                raise TypeError("Cannot pass kwargs with a pre-constructed Skill instance")
            skill = skill_or_cls
        else:
            # Accept any object (duck-typing) — tools like ShellTools may be
            # mocked in tests or may not inherit from Skill in all contexts.
            if kwargs:
                raise TypeError("Cannot pass kwargs with a pre-constructed instance")
            skill = skill_or_cls

        attr = self._attr_name(name)
        if attr.startswith("_") or attr in _RESERVED_ATTRS:
            raise ValueError(f"Cannot register skill with reserved attr name {attr!r}")
        conflict = self._protected_conflict(name, attr, skill)
        if conflict is not None:
            raise ValueError(f"Cannot register skill {name!r} as agent attr {attr!r}: {conflict}")
        existing_agent = getattr(skill, "_agent", None)
        if (
            existing_agent is not None
            and existing_agent is not self._agent
            and inspect.iscoroutinefunction(getattr(skill, "detach", None))
        ):
            # register() is synchronous, so it cannot await this detach() (for
            # a text skill, closing its shell). Refuse instead of skipping it.
            raise ValueError(
                f"Cannot register skill {name!r}: it is attached to another agent and its "
                "detach() is async; await skill.detach() first, or register a new instance"
            )
        owner = self._replace_inactive_owner(name, attr)
        overwrites = (
            owner is None
            and name not in self._loaded
            and getattr(self._agent, attr, skill) is not skill
        )
        # A retired inactive owner is not put back if the new skill fails.
        previous = _NO_ATTR if owner is not None else _own_attr(self._agent, attr)
        setattr(self._agent, attr, skill)
        if hasattr(skill, "attach"):
            if existing_agent is not None and existing_agent is not self._agent:
                if hasattr(skill, "detach"):
                    skill.detach()
                _release_channels(existing_agent, skill)
            if existing_agent is not self._agent:
                _attach_or_release(self._agent, skill, attr, previous)
        newly_loaded = name not in self._loaded
        self._loaded.add(name)
        self._name_conflicts.pop(name, None)
        self._attr_map[name] = attr
        if name not in self._activated:
            self._hide_skill(name)
        if newly_loaded:
            self._load_order.append(name)
        if name not in self._discovered:
            category = name.split(".")[0] if "." in name else ""
            self._discovered[name] = _SkillEntry(name=name, entry_point=None, category=category)
        self._refresh_host_commands()
        if owner is not None:
            _warn_replacement(
                "Skill %s replaces inactive skill %s as agent attr '%s'", name, owner, attr
            )
            setup_event(
                "skill",
                name,
                "replaced",
                detail=f"takes self.{attr} from the inactive skill {owner}",
                level=logging.WARNING,
            )
        elif overwrites:
            _warn_replacement("Skill %s overwrites existing agent attr '%s'", name, attr)
            setup_event(
                "skill",
                name,
                "replaced",
                detail=f"overwrites the agent's existing attribute {attr}",
                level=logging.WARNING,
            )
        setup_event("skill", name, "loaded", detail=f"self.{attr}")

    def _refresh_host_commands(self) -> None:
        """Notify an attached interactive host that loaded commands changed."""
        command_registry = getattr(self._agent, "_command_registry", None)
        if command_registry is None or not hasattr(command_registry, "refresh_skill_commands"):
            return
        try:
            command_registry.refresh_skill_commands()
        except Exception:
            logger.debug("Failed to refresh host slash commands", exc_info=True)

    # ------------------------------------------------------------------
    # Activation
    # ------------------------------------------------------------------

    def activated(self) -> list[str]:
        """Currently activated (LLM-visible) skill names."""
        return sorted(self._activated)

    def active_skills(self) -> tuple[Skill, ...]:
        """Return active skill instances in stable registry order."""
        active: list[Skill] = []
        for name in self._load_order:
            if name not in self._activated:
                continue
            attr = self._attr_map.get(name)
            skill = getattr(self._agent, attr, None) if attr is not None else None
            if isinstance(skill, Skill):
                active.append(skill)
        return tuple(active)

    def activate(self, patterns: "list[str] | Mapping[str, Any]") -> None:
        """Make loaded skills matching patterns visible to the LLM.

        Also loads matching skills if not already loaded.
        Resolves dependencies transitively: if skill A requires B, activating A
        will auto-load B (but not activate it — deps stay hidden unless explicitly activated).
        Patterns support fnmatch globs.

        A mapping of registered name to skill instance registers each one
        (``register(name, skill)``) and then activates exactly those names.
        """
        if isinstance(patterns, Mapping):
            for name, skill in patterns.items():
                self.register(name, skill)
            patterns = [glob.escape(name) for name in patterns]
        # Auto-load if not already loaded
        not_loaded = self._match(patterns, set(self._discovered.keys()) - self._loaded)
        if not_loaded:
            self.load(list(not_loaded))

        matched = self._match(patterns, self._loaded)
        # Resolve transitive dependencies
        for name in list(matched):
            self._resolve_deps(name)

        for name in matched:
            self._activated.add(name)
            self._unhide_skill(name)

        # Refresh slash commands so the host picks up @slash_command methods
        if matched:
            cmd_reg = getattr(self._agent, "_command_registry", None)
            if cmd_reg is not None and hasattr(cmd_reg, "refresh_skill_commands"):
                try:
                    cmd_reg.refresh_skill_commands()
                except Exception:
                    pass

    def _resolve_deps(self, name: str, _visited: set[str] | None = None) -> None:
        """Load dependencies declared by the skill (transitive, with cycle detection)."""
        if _visited is None:
            _visited = set()
        if name in _visited:
            return
        _visited.add(name)

        attr = self._attr_map.get(name) or self._attr_name(name)
        skill = getattr(self._agent, attr, None)
        if skill is None:
            return
        requires = getattr(skill, "requires", ())
        for dep in requires:
            if dep not in self._loaded:
                if dep in self._discovered:
                    self.load([dep])
                else:
                    logger.warning("Skill %s requires %s but it is not discovered", name, dep)
            # Recurse into loaded dep's own requirements
            if dep in self._loaded:
                self._resolve_deps(dep, _visited)

    def deactivate(self, patterns: list[str]) -> None:
        """Hide activated skills from the LLM (still loaded)."""
        matched = self._match(patterns, self._activated)
        for name in matched:
            self._activated.discard(name)
            self._hide_skill(name)

    # ------------------------------------------------------------------
    # Visibility wiring
    # ------------------------------------------------------------------

    def _attr_name(self, name: str) -> str:
        """Convert category/skill_name to Python attribute name."""
        attr = name.split(".")[-1] if "." in name else name
        return attr.replace("-", "_")

    def _unhide_skill(self, name: str) -> None:
        """Mark a skill attribute as visible (not hidden)."""
        attr = self._attr_map.get(name) or self._attr_name(name)
        try:
            from nooa.agentdoc import spec

            spec(self._agent, attr, hidden=False)
        except Exception:
            logger.debug("Failed to unhide skill %s (attr=%s)", name, attr, exc_info=True)

    def _hide_skill(self, name: str) -> None:
        """Mark a skill attribute as hidden."""
        attr = self._attr_map.get(name) or self._attr_name(name)
        try:
            from nooa.agentdoc import spec

            spec(self._agent, attr, hidden=True)
        except Exception:
            logger.debug("Failed to hide skill %s (attr=%s)", name, attr, exc_info=True)

    # ------------------------------------------------------------------
    # Reload
    # ------------------------------------------------------------------

    async def reload(self, name: str | None = None) -> str:
        """Hot-reload one or all loaded skills.

        Re-imports the skill's module and re-attaches the updated instance.

        Args:
            name: A loaded skill name. Accepts the fully-qualified name
                ('nvzurich.agent_mesh'), an fnmatch glob ('nvzurich.*'), or the
                bare leaf ('agent_mesh') when it unambiguously identifies one
                loaded skill. If None, reload all loaded skills.

        Returns:
            Status message.

        Raises:
            KeyError: No loaded skill matches ``name``.
            ValueError: ``name`` matches more than one loaded skill.
        """
        if name is None:
            results = []
            for n in list(self._loaded):
                results.append(await self._reload_one(n))
            return "\n".join(results)
        return await self._reload_one(self._resolve_loaded(name))

    def _resolve_loaded(self, name: str) -> str:
        """Resolve ``name`` to a single loaded skill's fully-qualified name.

        Skills are keyed by FQ name (e.g. ``nvzurich.agent_mesh``), so an exact
        FQ name wins immediately. Otherwise we accept an fnmatch glob or a bare
        leaf (last dotted segment) — matching the ergonomics of ``activate()``.

        Raises KeyError on no match, ValueError on an ambiguous one, so a
        mistyped or duplicated name fails loudly instead of silently no-op'ing
        (issue 250).
        """
        if name in self._loaded:
            return name
        matched = self._match([name], self._loaded)
        if not matched:
            leaf = self._attr_name(name)
            matched = {n for n in self._loaded if self._attr_name(n) == leaf}
        if not matched:
            raise KeyError(f"Skill {name!r} is not loaded. Loaded: {sorted(self._loaded)}")
        if len(matched) > 1:
            raise ValueError(
                f"Skill {name!r} is ambiguous — matches {sorted(matched)}; "
                "use the fully-qualified name."
            )
        return next(iter(matched))

    # Top packages whose sys.modules entries must never be purged wholesale:
    # clearing them would strand the live framework (Agent, runtime, every type
    # the running objects were built from). Skills under these packages instead
    # take the narrow single-module reload path in ``_reload_one``.
    _NO_RELOAD = frozenset({"tests", "__main__", "nooa", "nooa_cli"})

    async def _reload_one(self, name: str) -> str:
        """Reload a single skill by re-importing its module.

        Two strategies, chosen by the skill's top-level package:

        * **Package purge** (user/lib skills) — delete every ``sys.modules``
          entry under the top package and re-import it. Safe for self-contained
          packages; catastrophic for the framework, hence ``_NO_RELOAD``.
        * **Single-module reload** (builtin tool skills under ``_NO_RELOAD``) —
          ``importlib.reload`` only the skill's own leaf module and re-resolve
          the skill class by name. Never touches sibling framework modules, so
          the package-purge footgun stays impossible (issue 225).
        """
        attr = self._attr_map.get(name)
        if attr is None:
            return f"Skill {name!r} is not loaded"
        skill = getattr(self._agent, attr, None)
        if skill is None:
            return f"Skill {name!r} has no instance on agent"

        source = self._sources.get(name)
        if source is not None:
            return await self._reload_from_source(name, attr, source)

        mod_name = type(skill).__module__
        # For package modules (e.g. "excalidraw.__init__"), use the top-level package
        top_pkg = mod_name.split(".")[0]

        if top_pkg in self._NO_RELOAD or top_pkg.startswith("_"):
            return await self._reload_single_module(name, attr, skill, mod_name)
        return await self._reload_package(
            name,
            attr,
            top_pkg,
            mod_name,
            type(skill).__name__,
        )

    async def _reload_from_source(
        self,
        name: str,
        attr: str,
        source: _SkillSource,
    ) -> str:
        """Construct fresh source code and swap only this agent's skill object."""
        import asyncio

        if source.kind == "text":
            try:
                new_skill = TextSkill(path=source.path)
            except Exception as exc:
                return f"Reload failed for {name}: {exc}"
            return await self._install_reloaded_instance(name, attr, new_skill)

        if source.kind == "python":
            new_skill, module_name = await asyncio.to_thread(
                _load_python_skill,
                source.path,
                module_instance_key=self._next_module_instance_key(),
            )
            if new_skill is None or module_name is None:
                return f"Reload failed for {name}: could not load {source.path}"
            new_skill._source_dir = source.path.parent
            result = await self._install_reloaded_instance(name, attr, new_skill)
            if not result.startswith("Reloaded "):
                sys.modules.pop(module_name, None)
                return result

            previous_name = source.module_name
            previous_module = (
                self._python_modules.pop(previous_name, None) if previous_name is not None else None
            )
            if previous_name is not None and sys.modules.get(previous_name) is previous_module:
                sys.modules.pop(previous_name, None)
            self._python_modules[module_name] = sys.modules[module_name]
            self._sources[name] = _SkillSource(
                "python",
                source.path,
                module_name=module_name,
            )
            return result

        module_name = (source.target or source.path.name).partition(":")[0]
        top_package = module_name.split(".", 1)[0]
        previous_modules: dict[str, Any] = {}
        try:
            new_skill = await asyncio.to_thread(
                self._import_lib,
                source.path,
                source.path.name,
                source.target,
                previous_modules,
            )
        except Exception as exc:
            return f"Reload failed for {name}: {exc}"
        if new_skill is None:
            return f"Reload failed for {name}: {source.path} does not export a Skill"
        new_skill._source_dir = source.path
        result = await self._install_reloaded_instance(name, attr, new_skill)
        if not result.startswith("Reloaded "):
            self._restore_package_modules(sys.modules, top_package, previous_modules)
        return result

    async def _detach_old_for_reload(self, attr: str) -> tuple[Any, bool]:
        """Detach the existing agent skill before reloading its module code."""
        old_skill = getattr(self._agent, attr, None)
        if old_skill is not None and hasattr(old_skill, "detach"):
            result = old_skill.detach()
            if inspect.isawaitable(result):
                await result
            _release_channels(self._agent, old_skill)
            return old_skill, True
        return old_skill, False

    async def _restore_old_after_reload_failure(
        self, name: str, old_skill: Any, old_detached: bool
    ) -> None:
        """Best-effort restore of a skill detached before a failed reload."""
        if old_detached and old_skill is not None and hasattr(old_skill, "attach"):
            try:
                restore = old_skill.attach(self._agent)
                if inspect.isawaitable(restore):
                    await restore
            except Exception:
                logger.warning(
                    "Best-effort re-attach of old skill %r also failed",
                    name,
                    exc_info=True,
                )

    async def _reload_package(
        self,
        name: str,
        attr: str,
        top_pkg: str,
        module_name: str,
        class_name: str,
    ) -> str:
        """Reload a package skill that has no explicit local source recipe."""
        return await self._reload_package_exclusive(
            name,
            attr,
            top_pkg,
            module_name,
            class_name,
        )

    @staticmethod
    def _import_reloaded_package(top_pkg: str, module_name: str) -> tuple[Any, dict[str, Any]]:
        """Purge and import one package while holding the import-state lock."""
        prefix = top_pkg + "."
        old_modules: dict[str, Any] = {}
        with _PACKAGE_IMPORT_LOCK:
            try:
                old_modules = {
                    key: value
                    for key, value in sys.modules.items()
                    if key == top_pkg or key.startswith(prefix)
                }
                for key in old_modules:
                    del sys.modules[key]
                return importlib.import_module(module_name), old_modules
            except Exception:
                SkillRegistry._restore_package_modules(sys.modules, top_pkg, old_modules)
                raise

    async def _reload_package_exclusive(
        self,
        name: str,
        attr: str,
        top_pkg: str,
        module_name: str,
        class_name: str,
    ) -> str:
        """Purge and re-import an entire top-level package (user/lib skills)."""
        import asyncio

        if top_pkg not in sys.modules:
            return f"Package {top_pkg} not in sys.modules — cannot reload"
        old_skill = getattr(self._agent, attr, None)
        try:
            old_skill, old_detached = await self._detach_old_for_reload(attr)
        except Exception as e:
            await self._restore_old_after_reload_failure(name, old_skill, old_skill is not None)
            return f"Reload failed for {name}: {e}"
        old_modules: dict[str, Any] = {}
        try:
            mod, old_modules = await asyncio.to_thread(
                self._import_reloaded_package, top_pkg, module_name
            )
        except Exception as e:
            await self._restore_old_after_reload_failure(name, old_skill, old_detached)
            return f"Reload failed for {name}: {e}"

        new_class = getattr(mod, class_name, None)
        if isinstance(new_class, type) and issubclass(new_class, Skill) and new_class is not Skill:
            try:
                result = await self._install_reloaded(
                    name,
                    attr,
                    new_class,
                    old_skill=old_skill,
                    old_detached=old_detached,
                )
                if result.startswith("Reload failed") or result.startswith("Skill "):
                    self._restore_package_modules(sys.modules, top_pkg, old_modules)
                    if result.startswith("Skill "):
                        return f"Reload failed for {name}: {result}"
                return result
            except Exception as e:
                self._restore_package_modules(sys.modules, top_pkg, old_modules)
                return f"Reload failed for {name}: {e}"
        self._restore_package_modules(sys.modules, top_pkg, old_modules)
        await self._restore_old_after_reload_failure(name, old_skill, old_detached)
        return (
            f"Reload failed for {name}: reloaded module {module_name!r} "
            f"has no Skill class {class_name!r}"
        )

    @staticmethod
    def _restore_package_modules(
        modules: dict[str, Any],
        top_pkg: str,
        previous: dict[str, Any],
    ) -> None:
        """Restore the exact pre-reload package tree after a failed swap."""
        prefix = top_pkg + "."
        with _PACKAGE_IMPORT_LOCK:
            for key in [key for key in modules if key == top_pkg or key.startswith(prefix)]:
                del modules[key]
            modules.update(previous)

    async def _reload_single_module(self, name: str, attr: str, skill: Any, mod_name: str) -> str:
        """Reload only the skill's own leaf module via ``importlib.reload``.

        Used for builtin tool skills (e.g. ``ShellTools``) whose top package is
        in ``_NO_RELOAD``. Re-execs just that module file and re-resolves the
        skill class *by name* — tool skills are duck-typed and may not subclass
        ``Skill``, so a Skill-subclass scan would miss them.

        Caveat: this re-instantiates and re-attaches the skill itself but cannot
        retroactively update instances of the module's classes held elsewhere.
        For the stateless tool skills this targets, that is a non-issue.
        """
        import asyncio
        import importlib
        import sys as _sys

        mod = _sys.modules.get(mod_name)
        if mod is None:
            return f"Module {mod_name} not in sys.modules — cannot reload"
        cls_name = type(skill).__name__
        old_skill = getattr(self._agent, attr, None)
        try:
            old_skill, old_detached = await self._detach_old_for_reload(attr)
        except Exception as e:
            await self._restore_old_after_reload_failure(name, old_skill, old_skill is not None)
            return f"Reload failed for {name}: {e}"
        try:
            mod = await asyncio.to_thread(importlib.reload, mod)
        except Exception as e:
            await self._restore_old_after_reload_failure(name, old_skill, old_detached)
            return f"Reload failed for {name}: {e}"

        new_cls = getattr(mod, cls_name, None)
        if not isinstance(new_cls, type):
            await self._restore_old_after_reload_failure(name, old_skill, old_detached)
            return f"Reloaded {mod_name} but class {cls_name} not found in it"
        # Reload the class *defined in* this module, not a same-named re-export.
        if getattr(new_cls, "__module__", None) != mod_name:
            await self._restore_old_after_reload_failure(name, old_skill, old_detached)
            return (
                f"Reloaded {mod_name} but {cls_name} is defined elsewhere "
                f"({getattr(new_cls, '__module__', '?')}) — not reloadable"
            )
        try:
            return await self._install_reloaded(
                name,
                attr,
                new_cls,
                old_skill=old_skill,
                old_detached=old_detached,
            )
        except Exception as e:
            return f"Reload failed for {name}: {e}"

    async def _install_reloaded(
        self,
        name: str,
        attr: str,
        new_cls: type,
        *,
        old_skill: Any | None = None,
        old_detached: bool = False,
    ) -> str:
        """Construct a fresh skill from ``new_cls`` and swap it onto the agent.

        Shared bookkeeping for both reload paths: construct, attach, re-register
        the context block, and refresh slash commands.

        The caller detaches the old skill before reloading module code and
        passes the detached instance here. Constructing and attaching the new
        skill still run before the agent attribute is mutated. If attach fails
        after a successful old detach, the registry best-effort re-attaches the
        old skill before surfacing the failure. Only once the new skill is
        attached do we swap it in, keeping context-block (un)registration paired
        with the swap so a failure can't leave a half-reloaded skill or orphaned
        context block.
        """
        if old_skill is None:
            old_skill = getattr(self._agent, attr, None)
        try:
            new_skill = new_cls()
        except TypeError as e:
            await self._restore_old_after_reload_failure(name, old_skill, old_detached)
            return (
                f"Skill {name!r} ({new_cls.__name__}) is not reloadable: "
                f"constructor raised TypeError ({e})"
            )
        except Exception:
            await self._restore_old_after_reload_failure(name, old_skill, old_detached)
            raise
        return await self._install_reloaded_instance(
            name,
            attr,
            new_skill,
            old_skill=old_skill,
            old_detached=old_detached,
        )

    async def _install_reloaded_instance(
        self,
        name: str,
        attr: str,
        new_skill: Any,
        *,
        old_skill: Any | None = None,
        old_detached: bool = False,
    ) -> str:
        """Atomically replace one agent's skill with a prepared local object."""
        if old_skill is None:
            old_skill = getattr(self._agent, attr, None)
        if not old_detached:
            try:
                old_skill, old_detached = await self._detach_old_for_reload(attr)
            except Exception as exc:
                await self._restore_old_after_reload_failure(
                    name,
                    old_skill,
                    old_skill is not None,
                )
                return f"Reload failed for {name}: {exc}"
        try:
            if hasattr(new_skill, "attach"):
                result = new_skill.attach(self._agent)
                if inspect.isawaitable(result):
                    await result
        except Exception as exc:
            # The failed instance may have registered channels before raising.
            _release_channels(self._agent, new_skill)
            await self._restore_old_after_reload_failure(name, old_skill, old_detached)
            return f"Reload failed for {name}: {exc}"
        setattr(self._agent, attr, new_skill)
        # Refresh slash commands so CommandRegistry picks up new methods
        cmd_reg = getattr(self._agent, "_command_registry", None)
        if cmd_reg is not None and hasattr(cmd_reg, "refresh_skill_commands"):
            try:
                cmd_reg.refresh_skill_commands()
            except Exception:
                pass
        return f"Reloaded {name} (self.{attr})"

    async def aclose(self) -> None:
        """Detach this agent's skills and release its synthetic Python modules."""
        detach_order: list[str] = []
        visited: set[str] = set()

        def visit(name: str) -> None:
            if name in visited:
                return
            visited.add(name)
            # Visit every dependent before the requirement it can still use.
            for candidate in reversed(self._load_order):
                attr = self._attr_map.get(candidate)
                skill = getattr(self._agent, attr, None) if attr is not None else None
                if name in getattr(skill, "requires", ()):
                    visit(candidate)
            detach_order.append(name)

        for name in reversed(self._load_order):
            visit(name)

        for name in detach_order:
            attr = self._attr_map.get(name)
            skill = getattr(self._agent, attr, None) if attr is not None else None
            if skill is not None and hasattr(skill, "detach"):
                try:
                    result = skill.detach()
                    if inspect.isawaitable(result):
                        await result
                except Exception:
                    logger.warning("Failed to detach skill %s during shutdown", name, exc_info=True)
            if skill is not None:
                _release_channels(self._agent, skill)
            if attr is not None and getattr(self._agent, attr, None) is skill:
                try:
                    delattr(self._agent, attr)
                except AttributeError:
                    pass
        self._loaded.clear()
        self._activated.clear()
        self._attr_map.clear()
        self._load_order.clear()
        self._sources.clear()

        for module_name, module in tuple(self._python_modules.items()):
            if sys.modules.get(module_name) is module:
                sys.modules.pop(module_name, None)
        self._python_modules.clear()

    def close(self) -> None:
        """Synchronous shutdown helper for registries outside an event loop."""
        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.aclose())
            return
        raise RuntimeError("SkillRegistry.close() cannot run on an event loop; await aclose()")

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------

    def __getitem__(self, name: str) -> Any:
        """Access a skill by its fully-qualified registry name."""
        attr = self._attr_map.get(name)
        if attr is None:
            raise KeyError(f"Skill {name!r} is not loaded")
        return getattr(self._agent, attr)

    def __getattr__(self, name: str) -> Any:
        """Access skills by category namespace or leaf name.

        self.skills.nvidia.shell → self.skills['nvidia/shell']
        self.skills.shell → looks up any loaded skill with leaf 'shell'
        """
        # Avoid recursion on internal attrs
        if name.startswith("_"):
            raise AttributeError(name)
        # Check if it's a category prefix
        loaded = object.__getattribute__(self, "_loaded")
        attr_map = object.__getattribute__(self, "_attr_map")
        agent = object.__getattribute__(self, "_agent")

        categories = {n.split(".")[0] for n in loaded if "." in n}
        if name in categories:
            return _NamespaceProxy(self, name)
        # Check if it's a leaf name
        for reg_name in loaded:
            leaf = reg_name.split(".")[-1] if "." in reg_name else reg_name
            if leaf == name:
                attr = attr_map.get(reg_name, name)
                return getattr(agent, attr)
        raise AttributeError(f"No skill with name or category {name!r}")

    # ------------------------------------------------------------------
    # Status (context block rendering)
    # ------------------------------------------------------------------

    def status(self) -> str:
        """Render the skills context block for the LLM.

        Shows active tools and available-but-inactive skills with one-liners.
        Excludes cmd.* (slash commands) since the agent cannot invoke them.
        """
        lines: list[str] = []

        # Active skills (excluding cmd.*)
        active_tools: list[tuple[str, str, str]] = []  # (name, attr, one_liner)
        for name in sorted(self._activated):
            if name.startswith("cmd."):
                continue
            attr = self._attr_map.get(name, "")
            skill = getattr(self._agent, attr, None) if attr else None
            if skill is None:
                continue
            doc_str = type(skill).__doc__ or ""
            one_liner = doc_str.strip().split("\n")[0][:65]
            active_tools.append((name, attr, one_liner))

        if active_tools:
            lines.append(
                "Active Skills (use via self.<attr>, docs via print(doc(self.<attr>)),"
                " deactivate via self.skills.deactivate(['name'])):"
            )
            for _name, attr, desc in active_tools:
                lines.append(f"  self.{attr:18s} {desc}")

        # Available but not activated (excluding cmd.*)
        available: list[tuple[str, str]] = []  # (name, one_liner)
        for name in sorted(set(self._discovered.keys()) - self._activated):
            if name.startswith("cmd."):
                continue
            # Try to get one-liner from loaded skill or entry point
            attr = self._attr_map.get(name, "")
            skill = getattr(self._agent, attr, None) if attr else None
            if skill:
                doc_str = type(skill).__doc__ or ""
                one_liner = doc_str.strip().split("\n")[0][:65]
            else:
                entry = self._discovered.get(name)
                if entry and entry.entry_point:
                    try:
                        cls = entry.entry_point.load()
                        doc_str = cls.__doc__ or ""
                        one_liner = doc_str.strip().split("\n")[0][:65]
                    except Exception:
                        one_liner = ""
                else:
                    one_liner = ""
            available.append((name, one_liner))

        if available:
            if active_tools:
                lines.append("")
            lines.append("Available Skills (activate with self.skills.activate(['name'])):")
            for name, desc in available:
                lines.append(f"  {name:28s} {desc}")

        lines.extend(self.name_conflicts())
        lines.extend(self.notices())
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _match(patterns: list[str], candidates: set[str]) -> set[str]:
        """Match patterns against candidate names using fnmatch."""
        matched: set[str] = set()
        for pattern in patterns:
            for candidate in candidates:
                if fnmatch.fnmatch(candidate, pattern):
                    matched.add(candidate)
        return matched


class _NamespaceProxy:
    """Proxy for dotted namespace access: self.skills.nvidia.shell."""

    __slots__ = ("_registry", "_prefix")

    def __init__(self, registry: SkillRegistry, prefix: str) -> None:
        object.__setattr__(self, "_registry", registry)
        object.__setattr__(self, "_prefix", prefix)

    def __getattr__(self, name: str) -> Any:
        key = f"{object.__getattribute__(self, '_prefix')}.{name}"
        return object.__getattribute__(self, "_registry")[key]

    def __repr__(self) -> str:
        return f"<SkillNamespace: {object.__getattribute__(self, '_prefix')}>"


class _SkillEntry:
    """Internal record for a discovered skill."""

    __slots__ = ("name", "entry_point", "category")

    def __init__(self, name: str, entry_point: Any, category: str) -> None:
        self.name = name
        self.entry_point = entry_point
        self.category = category
