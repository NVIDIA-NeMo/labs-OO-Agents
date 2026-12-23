# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Skill — base class and wrapper for agent-loadable capabilities."""

import inspect
import re
from collections.abc import AsyncGenerator, Awaitable, Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import yaml
from pydantic import BaseModel

from nooa._pinned_directory import PinnedDirectory
from nooa.agentdoc import hidden
from nooa.context_blocks.models import Context

if TYPE_CHECKING:
    from nooa.runtime.channels import Channel, JobHandle, QueueManager

# ---------------------------------------------------------------------------
# @slash_command decorator
# ---------------------------------------------------------------------------

_SLASH_COMMAND_ATTR = "_slash_command_meta"


class SlashCommandMeta:
    """Metadata attached to a method by @slash_command."""

    __slots__ = ("name", "argument_hint", "completions", "output_to_agent")

    def __init__(
        self,
        name: str,
        argument_hint: str | None,
        completions: tuple[str, ...] = (),
        output_to_agent: bool = True,
    ):
        self.name = name
        self.argument_hint = argument_hint
        self.completions = completions
        self.output_to_agent = output_to_agent


def slash_command(
    name: str,
    *,
    argument_hint: str | None = None,
    completions: tuple[str, ...] | list[str] = (),
    output_to_agent: bool = True,
):
    """Mark a Skill method as a user-invocable slash command.

    The decorated method receives the raw argument string and returns a
    prompt string that is injected as a user message.

    Args:
        name: Command name (without leading /). E.g. "gl-ci" -> /gl-ci.
        argument_hint: Shown in help. E.g. "<pipeline-id>".
        completions: Subcommand names offered by tab-completion.
        output_to_agent: If True (default), the command's return value is fed to the
            agent as a turn (via the ``slash_commands`` queue). If False, the
            output is shown to the user by the host only — no agent turn is
            spent. Use ``output_to_agent=False`` for read-only commands (list/status)
            whose result the human wants to see without invoking the LLM.

    Usage::

        class GitLabSkill(Skill):
            @slash_command("gl-ci", argument_hint="<pipeline-id>")
            async def monitor_ci(self, args: str) -> str:
                '''Monitor a CI pipeline.'''
                return f"Monitor CI pipeline {args}."

            @slash_command("gl-status", output_to_agent=False)
            async def status(self, args: str) -> str:
                '''Show CI status to the user without spending an agent turn.'''
                return self._render_status()
    """

    def decorator(fn):
        setattr(
            fn,
            _SLASH_COMMAND_ATTR,
            SlashCommandMeta(name, argument_hint, tuple(completions), output_to_agent),
        )
        return fn

    return decorator


def get_slash_commands(skill) -> list[tuple[SlashCommandMeta, Any]]:
    """Extract all @slash_command methods from a Skill instance.

    Returns list of (meta, bound_method) pairs.
    """
    results = []
    for attr_name in dir(type(skill)):
        try:
            obj = getattr(type(skill), attr_name)
        except AttributeError:
            continue
        meta = getattr(obj, _SLASH_COMMAND_ATTR, None)
        if meta is not None:
            results.append((meta, getattr(skill, attr_name)))
    return results


# ---------------------------------------------------------------------------
# SKILL.md frontmatter parsing
# ---------------------------------------------------------------------------
class _SkillProperties(BaseModel):
    name: str
    description: str


def _find_skill_md(skill_dir: Path) -> Path | None:
    # Check for both case variants; on case-insensitive filesystems (macOS HFS+/APFS),
    # path.exists() may return True even if the actual filename differs in case.
    # We iterate through actual directory entries to get real filenames, then
    # prefer SKILL.md (uppercase) over skill.md when both exist.
    if not skill_dir.is_dir():
        return None
    matches: dict[str, Path] = {}
    for entry in skill_dir.iterdir():
        if entry.name in ("SKILL.md", "skill.md"):
            matches[entry.name] = entry
    return matches.get("SKILL.md") or matches.get("skill.md")


def _parse_frontmatter(content: str, *, strict: bool = False) -> tuple[dict[str, Any], str]:
    """Parse SKILL.md frontmatter compatible with Claude Code's lenient behaviour.

    Strategy: try ``yaml.safe_load`` on the whole block first — it handles
    multi-line values (e.g. ``metadata:`` sub-keys) correctly.  If the block
    contains an invalid YAML scalar (e.g. ``argument-hint: "<title>" [-p]``),
    fall back to a line-by-line regex that treats each value as a raw string,
    matching what Claude Code actually does.

    In both paths, YAML lists are coerced to strings (Claude Code v2.1.47+
    behaviour for ``argument-hint: [label]``).
    """
    if not content.startswith("---"):
        raise ValueError("SKILL.md must start with YAML frontmatter (---)")
    # A declaration delimiter is a line, not three dashes inside a YAML scalar.
    parts = re.split(r"(?m)^---[ \t]*$", content, maxsplit=2) if strict else content.split("---", 2)
    if len(parts) < 3 or (strict and parts[0]):
        raise ValueError("SKILL.md frontmatter not properly closed with ---")

    fm_text = parts[1]
    body = parts[2].strip()

    # --- Fast path: strict YAML ---
    try:
        if strict:
            # YAML aliases can expand a tiny declaration into unbounded work when a
            # merge key is constructed. Task declarations need no alias expansion.
            if any(isinstance(event, yaml.AliasEvent) for event in yaml.parse(fm_text)):
                raise ValueError("YAML aliases are not supported in task skill declarations")
        meta = yaml.safe_load(fm_text) or {}
        if not isinstance(meta, dict):
            raise ValueError("SKILL.md frontmatter must be a YAML mapping")
    except yaml.YAMLError as error:
        if strict:
            raise ValueError("invalid YAML in SKILL.md frontmatter") from error
        # --- Fallback: line-by-line regex (Claude Code-compatible) ---
        meta = {}
        for line in fm_text.splitlines():
            m = re.match(r"^([a-zA-Z][a-zA-Z0-9_-]*):\s*(.+)$", line)
            if not m:
                continue
            key, raw = m.group(1), m.group(2).strip()
            try:
                parsed = yaml.safe_load(raw)
                meta[key] = str(parsed) if isinstance(parsed, list) else parsed
            except yaml.YAMLError:
                meta[key] = raw  # invalid scalar — keep as raw string

    if strict:
        for key in ("name", "description"):
            if not isinstance(meta.get(key), str) or not meta[key].strip():
                raise ValueError(f"SKILL.md requires a non-empty string {key!r}")

        return meta, body  # only name and description are used for a task skill

    # Coerce any top-level list values to strings (e.g. argument-hint: [label])
    for key, val in meta.items():
        if isinstance(val, list):
            meta[key] = str(val)

    if "metadata" in meta and isinstance(meta["metadata"], dict):
        meta["metadata"] = {str(k): str(v) for k, v in meta["metadata"].items()}
    return meta, body


def _read_skill_properties(skill_dir: Path) -> _SkillProperties:
    skill_md = _find_skill_md(skill_dir)
    if skill_md is None:
        raise ValueError(f"SKILL.md not found in {skill_dir}")
    meta, _ = _parse_frontmatter(skill_md.read_text(encoding="utf-8"))
    if "name" not in meta:
        raise ValueError("Missing required frontmatter field: name")
    if "description" not in meta:
        raise ValueError("Missing required frontmatter field: description")
    return _SkillProperties(
        name=str(meta["name"]).strip(),
        description=str(meta["description"]).strip(),
    )


def _parse_skill_md(path: Path) -> tuple[str, str, str]:
    """Parse a skill directory into (skill_id, description, body).

    Returns:
        skill_id:    Normalized directory name (lowercase, hyphens)
        description: From frontmatter ``description:`` field
        body:        Skill content after the frontmatter block

    Raises:
        ValueError: SKILL.md not found.
    """
    skill_id = path.name.lower().replace(" ", "-").replace("_", "-")

    skill_md = _find_skill_md(path)
    if skill_md is None:
        raise ValueError(f"SKILL.md not found in {path}")

    props = _read_skill_properties(path)
    description = props.description or path.name
    _, body = _parse_frontmatter(skill_md.read_text(encoding="utf-8"))
    return skill_id, description, body.strip()


@dataclass(frozen=True, slots=True)
class SkillFile:
    """A file packaged with a text skill.

    ``path`` is POSIX-style and relative to the skill root. The skill's
    ``shell`` starts in that root, so the path works there until a ``cd``
    changes the shell's directory. If ``skill.source_dir`` is available,
    ``skill.source_dir / file.path`` is independent of the shell's cwd.
    """

    path: str


def _discover_skill_files(skill_root: Path) -> list[SkillFile]:
    """Return a deterministic manifest of regular files contained by a skill."""
    root = skill_root.resolve()
    files: list[SkillFile] = []
    for candidate in sorted(root.rglob("*"), key=lambda path: path.relative_to(root).as_posix()):
        if not candidate.is_file():
            continue
        # A symlink that resolves outside the skill is not part of the package,
        # so the manifest leaves it out. (The shell itself does not restrict paths.)
        if not candidate.resolve().is_relative_to(root):
            continue
        files.append(SkillFile(path=candidate.relative_to(root).as_posix()))
    return files


def _replaced(owner: Any, skill: "Skill") -> bool:
    """True if ``owner`` is a skill of the same agent that the model can no longer reach."""
    return (
        isinstance(owner, Skill)
        and owner is not skill
        and owner._agent is skill._agent
        and owner._agent_path() is None
    )


def _close_producer(producer: Any) -> None:
    """Close a rejected coroutine producer, so it is not reported as never awaited."""
    if inspect.iscoroutine(producer):
        producer.close()


class Skill:
    """Base class for agent skills.

    Wraps a Python object or inline content so the LLM can discover it via
    ``doc(self.<skill>)``. Third-party libraries use ``Skill(obj)``; inline
    text uses ``Skill(content=...)``. For SKILL.md-based skills use
    ``TextSkill(path=...)``.

        class WritingSkill(Skill):
            \"\"\"Write and reuse helper methods on the agent.\"\"\"

        class MyAgent(Agent, llm=llm):
            self.pd = Skill(pd)  # registers pandas for discovery; use pd directly
    """

    # Tells agentdoc not to expand this type in "Referenced Types" sections.
    # Skills show a brief one-liner wherever they appear as a field type.
    __agentdoc_skip__ = True

    # Skills are reconstructed on agent init (e.g., LibraryManager rescans libs/).
    # They shouldn't be serialized in snapshots — mark them as nosnapshot.
    __nosnapshot__ = True

    # Skill dependencies — list of skill names (category/name) that must be
    # loaded before this skill can function. SkillRegistry resolves these
    # transitively when activate() is called.
    requires: Annotated[tuple[str, ...], hidden] = ()

    # Context declaration materialized by the selected strategy view while the
    # skill is active. Expressions are evaluated with ``self`` bound to the skill.
    context_block: Annotated[tuple[str, Context] | None, hidden] = None

    _agent: Any = None
    _source_dir: Path

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        block = cls.__dict__.get("context_block")
        if block is not None and not (
            isinstance(block, tuple)
            and len(block) == 2
            and isinstance(block[0], str)
            and isinstance(block[1], Context)
        ):
            raise TypeError(
                f"{cls.__qualname__}.context_block must be (key, Context(...)) or None, "
                f"got {block!r}"
            )

    def __init__(self, obj: Any = None, *, content: str | None = None, name: str | None = None):
        n_given = sum(x is not None for x in (obj, content))
        if n_given > 1:
            raise ValueError("Skill() accepts exactly one of: obj, content")
        if n_given == 0 and type(self) is Skill:
            raise ValueError("Skill() requires one of: obj=<object>, content=<str>")

        if obj is not None:
            self._skill_obj = obj
            cls_name = name or "Skill"
            self.__class__ = type(cls_name, (type(self),), {"__doc__": obj.__doc__ or ""})  # pyright: ignore[reportAttributeAccessIssue]
        elif content is not None:
            cls_name = name or "Skill"
            self.__class__ = type(cls_name, (type(self),), {"__doc__": content})  # pyright: ignore[reportAttributeAccessIssue]

    @hidden
    def attach(self, agent: Any) -> None:
        """Called when this skill is installed on an agent.

        Subclasses can override to perform setup that requires the agent reference.
        """
        self._agent = agent

    @hidden
    def detach(self) -> Awaitable[None] | None:
        """Called when this skill is removed from an agent.

        Implementations may release resources asynchronously; SkillRegistry
        awaits the returned object when needed.
        """
        self._agent = None

    # ---- channels ----------------------------------------------------

    @hidden
    def register_channel(
        self,
        name: str,
        *,
        producer: "Coroutine[Any, Any, Any] | AsyncGenerator[Any, None] | str | None" = None,
        description: str | None = None,
    ) -> "Channel[Any]":
        """Register an inbox on the attached agent that this skill owns; return its ``Channel``.

        Call from ``attach()`` (after ``super().attach(agent)``) and keep the
        ``Channel`` private. Items reach the model in the next turn's
        ``notification[name]``; to let it read during a turn too, expose
        ``channel.reader`` on a public attribute::

            self._inbox = self.register_channel(
                "gitlab_ci", description="CI failures and new review threads"
            )
            self.events = self._inbox.reader  # optional

        ``name`` is what ``Waiting(on=[...])`` names. ``description`` is one
        line saying what arrives. Wherever the model sees this channel's
        items (the status block, and the first cell of an Atom turn), it
        also sees the description and a pointer to ``doc()`` of this skill,
        so say in the skill's docstring how to handle the items and how to
        stop a producer. ``producer`` optionally registers the first
        producer, as ``register_producer`` does. The skill's channels are
        removed, and their producers stopped, when it is detached.

        Registering the same name again from this skill returns the same
        channel with the new description. A name registered by
        anything else raises ``ValueError``, unless its owner is a skill that
        was replaced on the agent without being detached.
        """
        qm = self._queue_manager()
        channel = qm.channels().get(name)
        if channel is not None and _replaced(channel.owner, self):
            # Its skill was replaced without a detach (a library reload swaps
            # the attribute): the new instance takes the name over.
            qm.remove_channel(name)
            channel = None
        if channel is None:
            channel = qm.queue(name, description=description, owner=self)
        elif channel.owner is not self:
            _close_producer(producer)
            raise ValueError(f"channel {name!r} is already registered by {channel.owner!r}")
        else:
            # Imported here: nooa.runtime imports EventsApi, a Skill subclass,
            # so a module-level import would make ``import nooa.skill`` circular.
            from nooa.runtime.channels import _set_metadata

            _set_metadata(channel, description=description, owner=self)
        if producer is not None:
            self.register_producer(name, producer)
        return channel

    @hidden
    def register_producer(
        self,
        channel: str,
        producer: "Coroutine[Any, Any, Any] | AsyncGenerator[Any, None] | str",
        *,
        label: str = "",
    ) -> "JobHandle":
        """Register one more producer for a channel this skill owns; return its ``JobHandle``.

        A coroutine or async generator runs in a background task (starting
        once the agent's loop runs, if it does not yet); what it returns or
        yields is put on the channel. A string names an outside source (a
        callback, another thread) that calls ``channel.put()`` itself:
        nothing starts, and the source counts as running until
        ``handle.close()``. ``label`` names the producer in the status block
        and in ``Waiting``; a string producer is its own label.

        A label already running on the channel raises ``ValueError``, except
        that registering the same string source again returns its handle.
        """
        qm = self._queue_manager()
        found = qm.channels().get(channel)
        if found is None or found.owner is not self:
            _close_producer(producer)
            raise ValueError(f"channel {channel!r} is not registered by this skill")
        if isinstance(producer, str):
            if label and label != producer:
                raise ValueError("a string producer is its own label; do not pass label=")
            label = producer
        elif not (inspect.iscoroutine(producer) or inspect.isasyncgen(producer)):
            raise TypeError(
                "a producer is a coroutine, an async generator, or a string naming "
                f"an outside source; got {type(producer).__name__}"
            )
        running = {h.label: h for h in qm.running_handles() if h.name == channel}
        key = label or channel
        if key in running:
            existing = running[key]
            # Only a source handle (no task, nothing waiting to start) is reused;
            # a job deferred until the loop runs also has no task yet.
            if isinstance(producer, str) and existing._task is None and existing._pending is None:
                return existing
            _close_producer(producer)
            raise ValueError(f"a producer labelled {key!r} already feeds channel {channel!r}")
        if isinstance(producer, str):
            return qm.add_source(channel, label=producer)
        return qm.spawn(producer, channel=channel, label=label)

    @hidden
    def _queue_manager(self) -> "QueueManager":
        """The attached agent's ``QueueManager``, or a clear error."""
        if self._agent is None:
            raise RuntimeError(
                f"{type(self).__name__} is not attached to an agent; register channels "
                "in attach(), after super().attach(agent)"
            )
        qm = getattr(self._agent, "queue_manager", None)
        if qm is None:
            raise RuntimeError(
                f"{type(self._agent).__name__} has no queue_manager: skill channels need "
                "an InteractiveAgent"
            )
        return qm

    @hidden
    def _agent_path(self) -> str | None:
        """How the model reaches this skill (``self.<attr>``), or None if not attached."""
        agent = self._agent
        if agent is None:
            return None
        try:
            attrs = vars(agent)
        except TypeError:
            return None
        attr = next((k for k, v in attrs.items() if v is self and not k.startswith("_")), None)
        return f"self.{attr}" if attr is not None else None

    def __dir__(self) -> list[str]:
        # Forward dir() to wrapped object so the LLM can discover its attributes.
        base = list(super().__dir__())
        try:
            skill_obj = object.__getattribute__(self, "_skill_obj")
            return list(set(base) | set(dir(skill_obj)))
        except AttributeError:
            return base

    @property
    def source_dir(self) -> Path | None:
        """Directory containing this skill's source code, or None if unknown.

        Allows an agent to locate and edit the skill's implementation::

            path = self.my_skill.source_dir
            if path:
                await self.shell.view(str(path / "__init__.py"))
        """
        # Explicit override (set during library/skill loading)
        try:
            return object.__getattribute__(self, "_source_dir")
        except AttributeError:
            pass
        # Derive from the module that defines the concrete class
        cls = type(self)
        try:
            source_file = inspect.getfile(cls)
        except (TypeError, OSError):
            return None
        source_path = Path(source_file).resolve().parent
        return source_path


@dataclass(frozen=True, slots=True)
class TextSkillDeclaration:
    """Validated instructions and manifest, independent of any session or shell."""

    path: Path
    name: str
    description: str
    body: str
    files: tuple[SkillFile, ...]
    directory: PinnedDirectory | None = None


class TextSkill(Skill):
    """Skill loaded from a SKILL.md directory.

    Each instance gets a generated subclass of its class whose docstring is the
    ``SKILL.md`` description and body, so ``doc()`` shows the instructions and
    ``isinstance(skill, TextSkill)`` holds. It has ``id``, ``description``, a
    ``files`` manifest and a ``shell`` that starts in the skill root. ``strict=True``
    uses the declared name and requires valid, alias-free YAML with a nonempty name
    and description. Task-supplied skill trees are staged before instantiation.
    """

    id: str
    description: str
    files: list[SkillFile]

    def __init__(self, *, path: Path | str, id: str | None = None, strict: bool = False) -> None:
        skill_path = Path(path).resolve()
        if strict:
            declaration = _find_skill_md(skill_path)
            if declaration is None or not declaration.is_file():
                raise ValueError("missing regular SKILL.md file")
            meta, body = _parse_frontmatter(declaration.read_text(encoding="utf-8"), strict=True)
            skill_id, description = meta["name"].strip(), meta["description"].strip()
        else:
            skill_id, description, body = _parse_skill_md(skill_path)
        self._initialize(
            TextSkillDeclaration(
                skill_path, skill_id, description, body, tuple(_discover_skill_files(skill_path))
            ),
            id,
        )

    @classmethod
    def _from_declaration(cls, declaration: TextSkillDeclaration) -> "TextSkill":
        skill = cls.__new__(cls)
        skill._initialize(declaration, None)
        return skill

    def _initialize(self, declaration: TextSkillDeclaration, id: str | None) -> None:
        # Import lazily: ShellTools itself subclasses Skill, so importing it at
        # module initialization time would create a circular import.
        from nooa.tools.shell_tools import ShellTools

        skill_id, description, body = declaration.name, declaration.description, declaration.body
        class_name = "".join(word.capitalize() for word in skill_id.split("-"))
        self.__class__ = type(  # pyright: ignore[reportAttributeAccessIssue]
            class_name,
            (type(self),),
            {
                "__doc__": f"{description}\n---\n{body}",
                "__module__": __name__,
                "__annotations__": {"shell": ShellTools, "files": list[SkillFile]},
            },
        )
        self._source_folder = declaration.path
        self._skill_path = (
            declaration.directory.live_path if declaration.directory else declaration.path
        )
        self.id = id or skill_id
        self.description = description
        self.files = list(declaration.files)
        self.shell = ShellTools(cwd=str(declaration.path), _directory=declaration.directory)
        super().__init__()

    @property
    def source_dir(self) -> Path | None:
        return self._skill_path

    @hidden
    async def detach(self) -> None:
        """Release the skill-local shell when the registry replaces this object."""
        try:
            await self.shell.close()
        finally:
            super().detach()
