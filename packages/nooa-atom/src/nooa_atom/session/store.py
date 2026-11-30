# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SQLite-backed agent sessions discoverable by interactive hosts."""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import sqlite3
import uuid
from collections.abc import Callable
from contextlib import ExitStack, closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nooa_atom.session.session import _MaintenanceOwner

from nooa._platform import require_posix
from nooa.runtime.event_manager import EventManager
from nooa.storage import read_lock_owner
from nooa.storage.sqlite import (
    SessionAlreadyActiveError,
    SQLiteStorageManager,
    _append_coordinated_batches,
    _locked_storage_connections,
    delete_sqlite_database,
)
from nooa_atom.session.events import (
    SESSION_EVENT_TYPES,
    ItemDiscarded,
    MaintenanceUsageAttributed,
    MaintenanceUsageRecorded,
    SessionModeChanged,
    SessionModelChanged,
    SessionReasoningChanged,
    SessionRecovered,
    SessionStarted,
    SessionTitleUpdated,
)
from nooa_atom.session.items import (
    USAGE_FIELDS,
    InUseSession,
    SessionInfo,
    TranscriptEntry,
    Usage,
)

logger = logging.getLogger(__name__)

_START_EVENT_TYPES = frozenset(("SessionStarted", "TUISessionStart"))
_TITLE_EVENT_TYPES = frozenset(("SessionTitleUpdated", "TUISessionRename"))
_SETTING_EVENT_TYPES = ("SessionModeChanged", "SessionModelChanged", "SessionReasoningChanged")
# SessionUserMessage: written by earlier versions of this package, still read.
_USER_EVENT_TYPES = frozenset(("SessionUserMessage", "TUIUserInput"))
_AGENT_EVENT_TYPES = frozenset(("AgentMessage", "TUIAgentMessage"))
_TURN_EVENT_TYPES = _USER_EVENT_TYPES | _AGENT_EVENT_TYPES
_TRANSCRIPT_EVENT_TYPES = _TURN_EVENT_TYPES | frozenset(
    ("ItemAdmitted", "TurnEnded", "TurnCancelled", "SnapshotRestoreFailed")
)
_ITEM_EVENT_TYPES = frozenset(("ItemAdmitted", "ItemConsumed", "ItemWithdrawn", "ItemDiscarded"))
_PROBE_MISSES = 50
"""Consecutive rowids that do not read before a row-by-row probe stops."""
_PREVIEW_CHARS = 200


def _record_model_changes(
    changes: tuple[tuple[SessionHandle, str, str | None], ...],
) -> tuple[SessionInfo, ...]:
    """Publish prepared metadata only after one existing-connection transaction.

    No observers are called here. The owning runtime publishes its binding and
    already-prepared live infos synchronously immediately after this returns.
    """
    if not changes or len({id(handle) for handle, _, _ in changes}) != len(changes):
        raise ValueError("Unsupported model metadata operation")
    ordered = sorted(changes, key=lambda item: str(item[0].storage._canonical_path))
    with ExitStack() as locks:
        for handle, _, _ in ordered:
            locks.enter_context(handle._metadata_lock)
            handle._ensure_open()
        batches = []
        replacements = []
        for handle, kind, value in changes:
            if kind == "model" and type(value) is str:
                events = [SessionModelChanged(model=value)]
                update = {"model": value, "reasoning": None, "reasoning_selected": False}
            elif kind == "reasoning" and (value is None or type(value) is str):
                events = [SessionReasoningChanged(level=value)]
                update = {"reasoning": value, "reasoning_selected": True}
            else:
                raise ValueError("Unsupported model metadata operation")
            replacements.append(handle._info.model_copy(update=update, deep=True))
            batches.append((handle.storage, events))
        result = tuple(replacements)
        publications = tuple(zip((item[0] for item in changes), result, strict=True))
        _append_coordinated_batches(batches)
        for handle, info in publications:
            handle._info = info
        return result


# Only active/failed maintenance resource obligations live here. Successful
# passes prune immediately; no provider or successful per-call history is kept.
_maintenance_owners: dict[str, _MaintenanceOwner] = {}


def _maintenance_key(handle: SessionHandle) -> str:
    return str(handle.storage._canonical_path)


def _guard_maintenance_owner(path: Path) -> None:
    owner = _maintenance_owners.get(str(path.resolve()))
    if owner is not None:
        raise RuntimeError(
            f"Session {owner.session.id!r} retains an unresolved maintenance writer; "
            "close/retry that original owner before loading a replacement"
        )


def _record_maintenance_usage(
    changes: tuple[
        tuple[SessionHandle, MaintenanceUsageRecorded | MaintenanceUsageAttributed], ...
    ],
    *,
    prepare_publications: Callable[[tuple], None] | None = None,
) -> tuple[tuple[SessionHandle, SessionInfo, object, bool], ...]:
    """Idempotent maintenance rows on the actual owned connections.

    OWN numeric usage was charged at terminal capture. Only a newly committed
    ATTR row adds numeric attributed usage. No callbacks run in the transaction.
    """
    handles = {id(handle): handle for handle, _ in changes}
    ordered = sorted(handles.values(), key=_maintenance_key)
    with ExitStack() as locks:
        for handle in ordered:
            locks.enter_context(handle._metadata_lock)
            handle._ensure_open()
        connections = locks.enter_context(
            _locked_storage_connections([handle.storage for handle in ordered])
        )
        batches: dict[int, tuple[SessionHandle, list]] = {}
        infos = {id(handle): handle._info.model_copy(deep=True) for handle in ordered}
        publications = []
        seen = {}
        for handle, event in changes:
            kind = type(event).__name__
            key = (id(handle), kind, event.source_session_id, event.logical_call_id)
            existing = seen.get(key)
            if existing is None:
                rows = (
                    connections[id(handle.storage)]
                    .execute(
                        "SELECT data FROM events WHERE event_type = ? "
                        "AND json_extract(data, '$.source_session_id') = ? "
                        "AND json_extract(data, '$.logical_call_id') = ?",
                        (kind, event.source_session_id, event.logical_call_id),
                    )
                    .fetchall()
                )
                existing = [type(event).model_validate_json(row[0]) for row in rows]
            if len(existing) > 1:
                raise ValueError("Duplicate physical maintenance correlation")
            if existing and existing[0].usage != event.usage:
                raise ValueError("Conflicting maintenance correlation")
            inserted = not existing
            seen[key] = [event]
            info = infos[id(handle)]
            if inserted:
                batches.setdefault(id(handle), (handle, []))[1].append(event)
                if isinstance(event, MaintenanceUsageAttributed):
                    values = info.usage.model_dump()
                    for name in USAGE_FIELDS:
                        values[f"attributed_{name}"] += getattr(event.usage, name) or 0
                    info = infos[id(handle)] = info.model_copy(
                        update={"usage": Usage.model_validate(values)}, deep=True
                    )
            publications.append((handle, info, event, inserted))
        # Everything needed to publish has been allocated before BEGIN/COMMIT.
        result = tuple(
            (handle, infos[id(handle)], event, inserted)
            for handle, _, event, inserted in publications
        )
        replacements = tuple((handle, infos[id(handle)]) for handle in ordered)
        if prepare_publications is not None:
            prepare_publications(result)
        _append_coordinated_batches(
            [(handle.storage, events) for handle, events in batches.values()]
        )
        for handle, info in replacements:
            handle._info = info
        return result


def sessions_root(workspace: Path, override: Path | None = None) -> Path:
    """The directory a workspace's sessions live in.

    ``override`` if given, else ``$NOOA_SESSIONS_DIR`` if set (one shared
    directory for all workspaces), else ``<workspace>/.nooa/sessions``, where
    the ``nooa-acp`` server and the TUI keep them.
    """
    if override is not None:
        return Path(override)
    shared = os.environ.get("NOOA_SESSIONS_DIR")
    if shared:
        return Path(shared).expanduser()
    return Path(workspace) / ".nooa" / "sessions"


def _normalise_workspace(workspace: str | Path) -> str:
    """Compare workspaces as absolute, resolved paths; empty stays empty."""
    if not str(workspace):
        return ""
    return str(Path(workspace).expanduser().resolve())


def _lock_is_held(lock_path: Path) -> bool:
    """Whether a live process on this machine holds the session lock at ``lock_path``.

    Reads the owner record (``<pid> <host>``) and checks that pid, taking no
    lock: a probe that briefly took the kernel lock would make a concurrent,
    legitimate open of the session fail with ``SessionAlreadyActiveError``,
    and taking it the normal way would also overwrite the record. A clean
    close blanks the record; a crash leaves a dead pid, so a stale record is
    free. A record naming another machine is ``foreign_owner``'s to judge.
    """
    require_posix("Session locks")
    pid, host = read_lock_owner(str(lock_path))
    if pid is None or pid <= 0 or (host is not None and host != socket.gethostname()):
        return False
    return _pid_alive(pid)


def _pid_alive(pid: int) -> bool:
    """Whether ``pid`` is a running process on this host (permission errors count as alive)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _workspace_matches(recorded: str | Path, wanted: str) -> bool:
    """Whether a session's recorded workspace is ``wanted`` (a normalised path).

    The old TUI recorded the directory as typed, so ``../`` or ``.`` is
    common; a relative record names no directory and cannot be compared, and
    hiding the session would be worse than listing it.
    """
    text = str(recorded)
    if text and not Path(text).expanduser().is_absolute():
        return True
    return _normalise_workspace(text) == wanted


def _connect_read_only(path: Path) -> sqlite3.Connection:
    """Open a session file for reading only.

    Read-only mode never creates the file, so a reader racing a delete
    fails instead of leaving an empty database behind.
    """
    # A locking read: SQLite then serialises it against a writer in this
    # machine's kernel, so a session another process here is writing never
    # reads torn. A file another machine is writing is not read at all (see
    # ``list``), because locks do not cross a shared mount.
    uri = f"{path.resolve().as_uri()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.execute("PRAGMA busy_timeout=5000")
    return connection


def _item_text(item_json: str) -> str:
    """Text of an admitted item: the string itself, else its JSON."""
    try:
        value = json.loads(item_json)
    except (TypeError, json.JSONDecodeError):
        return item_json
    return value if isinstance(value, str) else item_json


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


def _int(value: object, *, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    return default


def _utc_offset(start: dict[str, object]) -> float | None:
    """The writer's UTC offset recorded in a session's start event, if any."""
    value = start.get("utc_offset")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


_USAGE_SUMS = ", ".join(
    f"COALESCE(SUM(json_extract(data, '$.usage.{name}')), 0)" for name in USAGE_FIELDS
)


def _stored_usage(connection: sqlite3.Connection) -> Usage:
    """Usage over the whole session, from its records.

    Own totals are the sum of each ``TurnEnded``'s usage; attributed totals
    the sum of the ``UsageAttributed`` records its children's turns left.
    """
    own = connection.execute(
        f"SELECT {_USAGE_SUMS} FROM events WHERE event_type = 'TurnEnded'"
    ).fetchone()
    attributed = connection.execute(
        f"SELECT {_USAGE_SUMS} FROM events WHERE event_type = 'UsageAttributed'"
    ).fetchone()
    values: dict[str, float] = {}
    for index, name in enumerate(USAGE_FIELDS):
        cast = float if name == "cost_usd" else int
        values[name] = cast(own[index] or 0)
        values[f"attributed_{name}"] = cast(attributed[index] or 0)
    seen = set()
    for kind, raw in connection.execute(
        "SELECT event_type, data FROM events WHERE event_type IN "
        "('MaintenanceUsageRecorded', 'MaintenanceUsageAttributed') ORDER BY insertion_order"
    ):
        event_type = (
            MaintenanceUsageRecorded
            if kind == "MaintenanceUsageRecorded"
            else MaintenanceUsageAttributed
        )
        event = event_type.model_validate_json(raw)
        key = (kind, event.source_session_id, event.logical_call_id)
        if key in seen:
            continue
        seen.add(key)
        for name in USAGE_FIELDS:
            target = name if event_type is MaintenanceUsageRecorded else f"attributed_{name}"
            values[target] += getattr(event.usage, name) or 0
    return Usage.model_validate(values)


def _probe_rows(
    connection: sqlite3.Connection, table: str, columns: str
) -> tuple[list[tuple[object, ...]], int, bool]:
    """The rows of ``table`` that read, one rowid at a time, past damaged pages.

    A query over the whole table fails when one page is damaged; probing by
    rowid finds the rows that are still readable. Returns the rows, the
    number of rowids that failed to read before the last row that did, and
    whether the probe ended on failures (the end of the table could not be
    read, so how much of it is lost is not known).
    """
    rows: list[tuple[object, ...]] = []
    failed = 0
    trailing = 0
    misses = 0
    rowid = 0
    while misses < _PROBE_MISSES:
        rowid += 1
        try:
            row = connection.execute(
                f"SELECT {columns} FROM {table} WHERE rowid = ?", (rowid,)
            ).fetchone()
        except sqlite3.DatabaseError:
            misses += 1
            trailing += 1
            continue
        if row is None:
            misses += 1
            continue
        misses = 0
        failed += trailing
        trailing = 0
        rows.append(tuple(row))
    return rows, failed, trailing > 0


def _parses(data: object) -> bool:
    try:
        json.loads(data)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return True


def _remove_files(*paths: Path) -> None:
    """Remove files this module created (a staging copy and its journal)."""
    for path in paths:
        for candidate in (path, path.with_name(path.name + "-journal")):
            candidate.unlink(missing_ok=True)


def _copy_session_file(source: Path, target: Path) -> tuple[int, bool] | None:
    """Copy the session file ``source`` to ``target`` without writing to ``source``.

    SQLite's backup API reads ``source`` through a read-only connection; the
    copy must pass ``PRAGMA integrity_check``, and a failed attempt (a
    damaged file, or a writer on another machine that the locks cannot see)
    is tried once more. Returns ``None`` then. When both fail, the file is
    copied event by event (see ``_copy_by_event``) and the result is that
    copy's ``(skipped events, end unreadable)``.
    """
    for attempt in (1, 2):
        _remove_files(target)
        try:
            with (
                closing(_connect_read_only(source)) as reader,
                closing(sqlite3.connect(target)) as writer,
            ):
                reader.backup(writer)
                if writer.execute("PRAGMA integrity_check").fetchall() == [("ok",)]:
                    return None
            logger.warning("Copy %d of %s failed the integrity check", attempt, source)
        except sqlite3.Error as exc:
            logger.warning("Copy %d of %s failed: %s", attempt, source, exc)
    _remove_files(target)
    return _copy_by_event(source, target)


def _copy_by_event(source: Path, target: Path) -> tuple[int, bool]:
    """Copy the readable rows of ``source`` into a new session file ``target``.

    The rows are read from a byte copy of ``source`` and of its rollback
    journal, if one is left: a crash in the middle of a write leaves a
    journal that only a writer can roll back, and rolling back the copy
    leaves the original untouched. ``writable_schema`` lets SQLite read a
    file shorter than its header says. Every event that reads and parses is
    copied with its tag, the active-tag order that reads (then any active
    event it misses, in order), and the newest snapshot that parses.
    Returns the number of events that could not be read and whether the end
    of the events could not be read.
    """
    scratch = target.with_name(target.name + "-source")
    journal = source.with_name(source.name + "-journal")
    try:
        shutil.copyfile(source, scratch)
        if journal.exists():
            shutil.copyfile(journal, scratch.with_name(scratch.name + "-journal"))
        # The schema every session file has, written by the storage itself.
        _open_session_storage(target, must_exist=False).close()
        with (
            closing(sqlite3.connect(scratch)) as reader,
            closing(sqlite3.connect(target)) as writer,
        ):
            reader.execute("PRAGMA writable_schema=ON")
            events, skipped, end_unreadable = _probe_rows(
                reader, "events", "tag, event_id, event_type, status, data, insertion_order"
            )
            readable = [row for row in events if _parses(row[4])]
            skipped += len(events) - len(readable)
            active, _, _ = _probe_rows(reader, "active_tags", "position, tag")
            snapshots, _, _ = _probe_rows(reader, "snapshots", "snapshot_id, created_at, data")
            # Only tags whose event was copied: a tag left from a lost event
            # would clash with the next tag the storage hands out.
            copied = {str(row[0]) for row in readable}
            tags = [
                str(tag)
                for _position, tag in sorted(active, key=lambda row: int(row[0]))
                if str(tag) in copied
            ]
            listed = set(tags)
            tags += [
                str(row[0])
                for row in sorted(readable, key=lambda row: int(row[5]))
                if row[3] == "active" and str(row[0]) not in listed
            ]
            newest = max(
                (row for row in snapshots if _parses(row[2])),
                key=lambda row: str(row[1]),
                default=None,
            )
            with writer:
                writer.executemany(
                    "INSERT OR IGNORE INTO events "
                    "(tag, event_id, event_type, status, data, insertion_order) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    readable,
                )
                writer.executemany(
                    "INSERT OR IGNORE INTO active_tags (position, tag) VALUES (?, ?)",
                    list(enumerate(dict.fromkeys(tags), start=1)),
                )
                if newest is not None:
                    writer.execute(
                        "INSERT INTO snapshots (snapshot_id, created_at, data) VALUES (?, ?, ?)",
                        newest,
                    )
        logger.warning(
            "Copied %s event by event: %d events could not be read; end of file unreadable: %s",
            source,
            skipped,
            end_unreadable,
        )
        return skipped, end_unreadable
    finally:
        _remove_files(scratch)


def _pending_items(rows: list[tuple[str, dict[str, object]]]) -> dict[str, dict[str, object]]:
    """Items admitted but never consumed, withdrawn or discarded, by item id.

    A load re-queues these (``SessionRegistry._requeue``).
    """
    admitted: dict[str, dict[str, object]] = {}
    finished: set[str] = set()
    for event_type, raw in rows:
        item_id = str(raw.get("item_id", ""))
        if event_type == "ItemAdmitted":
            admitted.setdefault(item_id, raw)
        elif event_type in _ITEM_EVENT_TYPES:
            finished.add(item_id)
    return {item_id: raw for item_id, raw in admitted.items() if item_id not in finished}


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else text[: _PREVIEW_CHARS - 3] + "..."


def _recovery_note(
    original_id: str,
    pending: dict[str, dict[str, object]],
    children: list[tuple[str, str]],
    damage: tuple[int, bool] | None,
) -> str:
    """What the agent is told about a recovered copy of its session."""
    lines = [
        f"This session is a copy of session {original_id}, which was marked in use when "
        "it was recovered. The history up to that point was copied; the original was not "
        "changed."
    ]
    if pending:
        lines.append("These queued items had not been read and were not carried over:")
        lines += [
            f"- [{raw.get('channel', '')}] {_preview(_item_text(str(raw.get('item_json', ''))))}"
            for raw in pending.values()
        ]
    if children:
        lines.append(
            "These subagent sessions were not carried over; handles to them from earlier "
            "turns do not work here:"
        )
        lines += [f"- {name} ({child_id})" for name, child_id in children]
    if damage is not None:
        skipped, end_unreadable = damage
        if skipped:
            lines.append(f"The original file was damaged: {skipped} events could not be read.")
        if end_unreadable:
            lines.append(
                "The end of the original file could not be read; the newest events may be missing."
            )
    return "\n".join(lines)


class InvalidSessionIdError(ValueError):
    """Raised before an unsafe or empty session ID can become a file path."""


class SessionNotFoundError(FileNotFoundError):
    """Raised when a durable session does not exist or lacks start metadata."""


def _open_session_storage(path: Path, *, must_exist: bool) -> SQLiteStorageManager:
    """Storage for one session file: rollback journal, and no accidental creation.

    ``must_exist`` makes a delete racing an open fail instead of leaving a new
    empty file behind. Session files use the rollback journal everywhere, not
    only where virtiofs is detected: the directory may be shared with another
    machine (a sandbox and its host), and WAL keeps cross-process state in a
    shared-memory file that two kernels do not agree on. A file left in WAL
    mode by an older build is converted on open. ``check_same_thread=False``
    because the Session writes its checkpoint from a worker thread through
    ``save_snapshot_json``, which takes the manager's lock.
    """
    return SQLiteStorageManager(
        path, must_exist=must_exist, journal_mode="delete", check_same_thread=False
    )


class SessionHandle:
    """An agent-runtime-owned session database and metadata writer.

    Exactly one live agent runtime owns this handle. Interactive hosts attach
    to that runtime through their transport; they do not open the database for
    writing alongside it.
    """

    def __init__(
        self,
        store: SessionStore,
        storage: SQLiteStorageManager,
        info: SessionInfo,
    ) -> None:
        self._store = store
        self._storage = storage
        self._events = EventManager(backend=storage.event_backend)
        for event_type in SESSION_EVENT_TYPES:
            self._events.register_event_type(event_type)
        self._info = info
        self._metadata_lock = RLock()
        self._closed = False

    @property
    def store(self) -> SessionStore:
        return self._store

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has run; a closed handle records nothing more."""
        return self._closed

    @property
    def id(self) -> str:
        return self._info.id

    @property
    def info(self) -> SessionInfo:
        with self._metadata_lock:
            return self._info.model_copy(deep=True)

    @property
    def storage(self) -> SQLiteStorageManager:
        """Storage to pass to the agent constructed by the owning runtime."""
        return self._storage

    @property
    def events(self) -> EventManager:
        """Event manager for runtime-owned session metadata."""
        return self._events

    @property
    def path(self) -> Path:
        return self._store.path_for(self.id)

    def set_title(self, title: str, *, user_set: bool = False) -> None:
        """Persist a title and update this handle's current metadata."""
        self._ensure_open()
        event = SessionTitleUpdated(title=title, user_set=user_set)
        self._events.add(event)
        with self._metadata_lock:
            self._info = self._info.model_copy(
                update={
                    "title": title,
                    "title_is_user_set": self._info.title_is_user_set or user_set,
                    "last_active": event.timestamp.timestamp(),
                }
            )

    def set_mode(self, mode: str) -> None:
        """Persist a permission mode and update this handle's current metadata."""
        self._ensure_open()
        self._events.add(SessionModeChanged(mode=mode))
        with self._metadata_lock:
            self._info = self._info.model_copy(update={"mode": mode})

    def set_model(self, model: str) -> None:
        """Persist a model alias and update this handle's current metadata."""
        self._ensure_open()
        self._events.add(SessionModelChanged(model=model))
        with self._metadata_lock:
            # A new model starts from its own reasoning default.
            self._info = self._info.model_copy(
                update={"model": model, "reasoning": None, "reasoning_selected": False}
            )

    def set_reasoning(self, level: str | None) -> None:
        """Persist a reasoning level (``None`` clears it) and update this handle's metadata."""
        self._ensure_open()
        self._events.add(SessionReasoningChanged(level=level))
        with self._metadata_lock:
            self._info = self._info.model_copy(
                update={"reasoning": level, "reasoning_selected": True}
            )

    def update_usage(self, usage: Usage) -> None:
        """Set the session's usage totals (a copy) as ``info`` reports them."""
        with self._metadata_lock:
            self._info = self._info.model_copy(update={"usage": usage.model_copy()})

    def transcript(self) -> list[TranscriptEntry]:
        """The session's transcript (see :meth:`SessionStore.load_transcript`)."""
        return self._store.load_transcript(self.id)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._storage.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"Session {self.id!r} is closed")

    def __enter__(self) -> SessionHandle:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class SessionStore:
    """Repository and factory for durable sessions.

    ``root`` is one directory of session files, normally
    ``sessions_root(workspace)``: the workspace's ``.nooa/sessions``, or one
    directory shared by all workspaces when ``NOOA_SESSIONS_DIR`` or an
    explicit override names it. Each session records the workspace it was
    created for, and :meth:`list` can filter on it (a shared directory
    needs that).

    A daemon may use read-only operations such as :meth:`list` and :meth:`get`
    for discovery. Only the process running the agent opens a
    :class:`SessionHandle` for writes.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    @property
    def workspace(self) -> Path | None:
        """The workspace of a ``<workspace>/.nooa/sessions`` store; ``None`` for a shared directory."""
        if self.root.name == "sessions" and self.root.parent.name == ".nooa":
            return self.root.parent.parent
        return None

    def path_for(self, session_id: str) -> Path:
        session_id = self.validate_id(session_id)
        return self.root / f"{session_id}.db"

    def create(
        self,
        *,
        model: str = "",
        agent: str = "",
        workspace: str = "",
        host: str = "",
        parent_id: str | None = None,
        depth: int = 0,
        name: str | None = None,
        retained: bool = False,
        turn_method: str = "handle",
        mode: str = "auto",
        session_id: str | None = None,
        todo_id: str | None = None,
    ) -> SessionHandle:
        session_id = self.validate_id(session_id or str(uuid.uuid4()))
        # Recorded as a resolved absolute path: a relative one ("../", as the
        # old TUI wrote) names no directory once the process has moved.
        workspace = _normalise_workspace(workspace)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.path_for(session_id)
        if path.exists():
            raise FileExistsError(f"Session {session_id!r} already exists")

        offset = datetime.now().astimezone().utcoffset()
        storage = _open_session_storage(path, must_exist=False)
        events = EventManager(backend=storage.event_backend)
        for event_type in SESSION_EVENT_TYPES:
            events.register_event_type(event_type)
        started = SessionStarted(
            host=host,
            model=model,
            agent=agent,
            workspace=workspace,
            parent_id=parent_id,
            depth=depth,
            name=name,
            retained=retained,
            turn_method=turn_method,
            todo_id=todo_id,
            mode=mode,
            utc_offset=offset.total_seconds() if offset is not None else None,
        )
        try:
            events.add(started)
        except BaseException:
            storage.close()
            raise
        timestamp = started.timestamp.timestamp()
        return SessionHandle(
            self,
            storage,
            SessionInfo(
                id=session_id,
                model=model,
                agent=agent,
                created_at=timestamp,
                last_active=timestamp,
                workspace=workspace,
                host=host,
                parent_id=parent_id,
                depth=depth,
                name=name,
                retained=retained,
                turn_method=turn_method,
                todo_id=todo_id,
                mode=mode,
            ),
        )

    def open(self, session_id: str) -> SessionHandle:
        path = self.path_for(session_id)
        _guard_maintenance_owner(path)
        info = self._read_info(path)
        if info is None:
            raise SessionNotFoundError(f"Session {session_id!r} was not found or is invalid")
        owner = self.claim_owner(session_id)
        if owner is not None:
            raise SessionAlreadyActiveError(
                f"Session {session_id!r} is active in another process (pid {owner}, "
                "TUI claim). Close it there first.",
                session_id=session_id,
                owner_pid=owner,
            )
        foreign = self.foreign_owner(session_id)
        if foreign is not None:
            pid, host = foreign
            lock_path = self.path_for(session_id).with_suffix(".lock")
            raise SessionAlreadyActiveError(
                f"Session {session_id!r} is in use on {host} (pid {pid}). Close it there "
                "first. If that process is gone, run /recover to continue in a copy of the "
                f"session, or empty the file {str(lock_path)!r} to reclaim it.",
                session_id=session_id,
                owner_pid=pid,
            )
        try:
            storage = _open_session_storage(path, must_exist=True)
        except sqlite3.OperationalError as exc:
            if path.exists():
                raise
            raise SessionNotFoundError(f"Session {session_id!r} was not found") from exc
        return SessionHandle(self, storage, info)

    def get(self, session_id: str) -> SessionInfo:
        path = self.path_for(session_id)
        info = self._read_info(path)
        if info is None:
            raise SessionNotFoundError(f"Session {session_id!r} was not found or is invalid")
        return info

    def list(
        self,
        *,
        limit: int | None = None,
        workspace: str | Path | None = None,
        roots_only: bool = True,
    ) -> list[SessionInfo]:
        """Sessions on disk, most recently active first.

        Only root sessions by default; ``roots_only=False`` includes
        children. ``workspace`` keeps only sessions recorded for that
        directory.
        """
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        if limit == 0 or not self.root.exists():
            return []
        wanted = _normalise_workspace(workspace) if workspace is not None else None
        sessions = [
            info
            for path in self.root.glob("*.db")
            if not path.stem.endswith("-memory")
            # In use on another machine: unreadable safely and hidden anyway.
            if self.foreign_owner(path.stem) is None
            if (info := self._read_info(path)) is not None
            if not roots_only or info.parent_id is None
            if wanted is None or _workspace_matches(info.workspace, wanted)
        ]
        sessions.sort(key=lambda info: info.last_active, reverse=True)
        return sessions if limit is None else sessions[:limit]

    def snapshot_ids(self, session_id: str) -> list[str]:
        """Snapshot ids newest first, reading past a damaged table tail.

        The ordered query needs the whole index; when the file is damaged it
        fails, and the rows are then probed one by one by rowid, so the
        snapshots that are still readable are found.
        """
        path = self.path_for(session_id)
        try:
            connection = _connect_read_only(path)
        except sqlite3.Error:
            return []
        try:
            try:
                rows = connection.execute(
                    "SELECT snapshot_id FROM snapshots ORDER BY created_at DESC"
                ).fetchall()
                return [str(row[0]) for row in rows]
            except sqlite3.DatabaseError:
                pass
            probed, _, _ = _probe_rows(connection, "snapshots", "snapshot_id, created_at")
            found = sorted(
                ((str(created), str(snapshot_id)) for snapshot_id, created in probed), reverse=True
            )
            return [snapshot_id for _created, snapshot_id in found]
        finally:
            connection.close()

    def load_rows(
        self, session_id: str, event_types: frozenset[str] | None = None
    ) -> list[tuple[str, dict[str, object]]]:
        """Raw ``(event_type, data)`` rows of a session, oldest first, read-only."""
        return self._read_rows(self.path_for(session_id), event_types=event_types)

    def load_transcript(self, session_id: str) -> list[TranscriptEntry]:
        """What a person would see: their messages, replies, questions and cancels.

        User messages are the items admitted on ``user_messages`` (and
        steers), each shown once even when a steer was admitted again as a
        message. Questions come from turns that ended with ``NeedInput``.
        A ``note`` says a load could not restore the saved agent state.
        """
        rows = self.load_rows(session_id, _TRANSCRIPT_EVENT_TYPES | _START_EVENT_TYPES)
        start = next((raw for event_type, raw in rows if event_type in _START_EVENT_TYPES), {})
        offset = _utc_offset(start)
        entries: list[TranscriptEntry] = []
        seen_items: set[str] = set()
        for event_type, raw in rows:
            timestamp = self._timestamp(raw, fallback=0.0, utc_offset=offset)
            if event_type == "ItemAdmitted":
                item_id = str(raw.get("item_id", ""))
                if raw.get("channel") not in ("user_messages", "steer") or item_id in seen_items:
                    continue
                seen_items.add(item_id)
                entries.append(
                    TranscriptEntry(
                        role="user",
                        content=_item_text(str(raw.get("item_json", ""))),
                        item_id=item_id,
                        timestamp=timestamp,
                    )
                )
            elif event_type in _USER_EVENT_TYPES:
                content = raw.get("content", raw.get("text", ""))
                entries.append(
                    TranscriptEntry(role="user", content=str(content), timestamp=timestamp)
                )
            elif event_type in _AGENT_EVENT_TYPES:
                entries.append(
                    TranscriptEntry(
                        role="agent", content=str(raw.get("content", "")), timestamp=timestamp
                    )
                )
            elif event_type == "TurnEnded" and raw.get("outcome_kind") == "need_input":
                entries.append(
                    TranscriptEntry(
                        role="question",
                        content=str(raw.get("explanation", "")),
                        timestamp=timestamp,
                    )
                )
            elif event_type == "TurnCancelled":
                entries.append(
                    TranscriptEntry(
                        role="cancelled",
                        content=f"Stopped by {raw.get('by', '')}",
                        timestamp=timestamp,
                    )
                )
            elif event_type == "SnapshotRestoreFailed":
                entries.append(
                    TranscriptEntry(
                        role="note",
                        content=(
                            f"The saved agent state could not be restored "
                            f"({raw.get('error', '')}); the session went on from an empty state."
                        ),
                        timestamp=timestamp,
                    )
                )
        return entries

    def is_active(self, session_id: str) -> bool:
        """Whether another owner holds the session: the file lock, or a live claim.

        The TUI marks a session it runs with a ``<id>.active/owner-*.json``
        claim naming its process instead of the file lock; a claim whose
        process is alive on this host counts as active.
        """
        return self._owner(session_id) is not None

    def _owner(self, session_id: str) -> str | None:
        """Who holds the session, in words (see ``InUseSession.owner``); ``None`` if nobody.

        Reads the lock record, the TUI claims and a read-only lock probe;
        writes nothing.
        """
        foreign = self.foreign_owner(session_id)
        if foreign is not None:
            pid, host = foreign
            return f"pid {pid} on {host}"
        claim = self.claim_owner(session_id)
        if claim is not None:
            return f"old TUI (pid {claim})"
        lock_path = self.path_for(session_id).with_suffix(".lock")
        if not lock_path.exists() or not _lock_is_held(lock_path):
            return None
        pid, _host = read_lock_owner(str(lock_path))
        return f"local process (pid {pid})" if pid is not None else "local process"

    def in_use(
        self, *, workspace: str | Path | None = None, roots_only: bool = True
    ) -> list[InUseSession]:
        """Sessions some process holds, most recently written first; writes nothing.

        These are the sessions ``open`` refuses and hosts leave out of their
        listings: held on another machine (its lock record), by a process
        here (the kernel lock), or claimed by the old TUI. A crash leaves the
        record behind, so a session can stay held after its owner is gone;
        ``fork`` recovers such a session without touching it. ``workspace``
        and ``roots_only`` filter as in ``list``; a file that cannot be read
        is kept, with no title.
        """
        if not self.root.exists():
            return []
        wanted = _normalise_workspace(workspace) if workspace is not None else None
        found: list[InUseSession] = []
        for path in self.root.glob("*.db"):
            if path.stem.endswith("-memory"):
                continue
            owner = self._owner(path.stem)
            if owner is None:
                continue
            info = self._read_info(path)
            if info is not None and (
                (roots_only and info.parent_id is not None)
                or (wanted is not None and not _workspace_matches(info.workspace, wanted))
            ):
                continue
            try:
                last_write = path.stat().st_mtime
            except OSError:
                continue
            found.append(
                InUseSession(
                    id=path.stem,
                    title=info.title if info is not None else None,
                    parent_id=info.parent_id if info is not None else None,
                    workspace=info.workspace if info is not None else "",
                    owner=owner,
                    last_write=last_write,
                )
            )
        found.sort(key=lambda session: session.last_write, reverse=True)
        return found

    def fork(self, session_id: str, *, title: str | None = None) -> SessionInfo:
        """Copy a session into a new one, without taking its lock or writing to it.

        For a session marked in use (see ``in_use``): a stale record left by
        a crash, or a session that really is active elsewhere, in which case
        the copy is a branch from that point. The file is copied as
        ``_copy_session_file`` describes, then opened with the same storage
        settings as any session (rollback journal, file lock), and these
        are appended:

        - the title: ``title``, else the original's with " (recovered)",
          else "Recovered session";
        - ``ItemDiscarded`` for each item the original admitted but never
          read, so a load does not queue it again;
        - ``SessionRecovered``, which links the copy to the original
          (``info.forked_from``) and tells the agent what was not carried
          over: those items, the original's subagent sessions (children are
          not copied), and events a damaged file lost.

        Returns the new session's info; the new session is closed, so it is
        listed and can be loaded like any other.
        """
        source = self.path_for(session_id)
        if not source.exists():
            raise SessionNotFoundError(f"Session {session_id!r} was not found")
        fork_id = str(uuid.uuid4())
        path = self.path_for(fork_id)
        staging = path.with_suffix(".recovering")
        placed = False
        try:
            damage = _copy_session_file(source, staging)
            original = self._read_info(staging)
            if original is None:
                raise SessionNotFoundError(
                    f"Session {session_id!r} could not be recovered: its start record is unreadable"
                )
            rows = self._read_rows(staging, event_types=_ITEM_EVENT_TYPES | {"ChildDeleted"})
            os.replace(staging, path)
            placed = True
            handle = SessionHandle(
                self,
                _open_session_storage(path, must_exist=True),
                original.model_copy(update={"id": fork_id}),
            )
            with handle:
                handle.set_title(
                    title
                    or (f"{original.title} (recovered)" if original.title else "Recovered session"),
                    user_set=original.title_is_user_set or title is not None,
                )
                pending = _pending_items(rows)
                for item_id in pending:
                    handle.events.add(
                        ItemDiscarded(
                            item_id=item_id, reason="not read before the session was recovered"
                        )
                    )
                deleted = {str(raw.get("child_id")) for kind, raw in rows if kind == "ChildDeleted"}
                children = [
                    (info.name or info.title or info.id, info.id)
                    for info in self.list(roots_only=False)
                    if info.parent_id == session_id and info.id not in deleted
                ] + [
                    (held.title or held.id, held.id)
                    for held in self.in_use(roots_only=False)
                    if held.parent_id == session_id and held.id not in deleted
                ]
                handle.events.add(
                    SessionRecovered(
                        forked_from=session_id,
                        original_title=original.title,
                        note=_recovery_note(session_id, pending, children, damage),
                        copied_by_event=damage is not None,
                        skipped_events=damage[0] if damage is not None else 0,
                        end_unreadable=damage[1] if damage is not None else False,
                    )
                )
        except BaseException:
            _remove_files(staging)
            if placed:
                self.delete(fork_id)
            raise
        return self.get(fork_id)

    def foreign_owner(self, session_id: str) -> tuple[int, str] | None:
        """``(pid, host)`` of a process on another machine holding the session, else None.

        The kernel lock is not visible across a shared mount; the owner's
        record in the lock file is. A blank file means a clean close. A
        record naming this machine is left to the kernel lock to judge, so
        a crash here never blocks a resume here.
        """
        lock_path = self.path_for(session_id).with_suffix(".lock")
        pid, host = read_lock_owner(str(lock_path))
        if pid is None or host is None or host == socket.gethostname():
            return None
        return pid, host

    def claim_owner(self, session_id: str) -> int | None:
        """The pid of a live process claiming the session through ``<id>.active/``, else None."""
        claim_dir = self.path_for(session_id).with_suffix(".active")
        try:
            owners = list(claim_dir.glob("owner-*.json"))
        except OSError:
            return None
        for owner_path in owners:
            try:
                pid = json.loads(owner_path.read_text(encoding="utf-8")).get("pid")
            except (OSError, ValueError, AttributeError):
                continue
            if isinstance(pid, int) and pid > 0 and _pid_alive(pid):
                return pid
        return None

    def delete(self, session_id: str) -> bool:
        """Delete an inactive session database and its SQLite sidecars."""
        return delete_sqlite_database(self.path_for(session_id))

    def _read_info(self, path: Path) -> SessionInfo | None:
        try:
            fallback = path.stat().st_mtime
        except OSError:
            return None

        try:
            connection = _connect_read_only(path)
            try:
                start_row = connection.execute(
                    "SELECT event_type, data FROM events "
                    "WHERE event_type IN (?, ?) ORDER BY insertion_order LIMIT 1",
                    tuple(_START_EVENT_TYPES),
                ).fetchone()
                if start_row is None:
                    return None

                title_rows = connection.execute(
                    "SELECT data FROM events WHERE event_type IN (?, ?) ORDER BY insertion_order",
                    tuple(_TITLE_EVENT_TYPES),
                ).fetchall()
                turn_count = int(
                    connection.execute(
                        "SELECT COUNT(*) FROM events WHERE event_type IN (?, ?) "
                        "OR (event_type = 'ItemAdmitted' "
                        "AND json_extract(data, '$.channel') = 'user_messages')",
                        tuple(_USER_EVENT_TYPES),
                    ).fetchone()[0]
                )
                reply_count = int(
                    connection.execute(
                        "SELECT COUNT(*) FROM events WHERE event_type IN (?, ?, 'TurnEnded')",
                        tuple(_AGENT_EVENT_TYPES),
                    ).fetchone()[0]
                )
                last_row = connection.execute(
                    "SELECT data FROM events ORDER BY insertion_order DESC LIMIT 1"
                ).fetchone()
                setting_rows = connection.execute(
                    "SELECT event_type, data FROM events WHERE event_type IN (?, ?, ?) "
                    "ORDER BY insertion_order",
                    _SETTING_EVENT_TYPES,
                ).fetchall()
                usage = _stored_usage(connection)
                recovered_row = connection.execute(
                    "SELECT data FROM events WHERE event_type = 'SessionRecovered' "
                    "ORDER BY insertion_order DESC LIMIT 1"
                ).fetchone()
            finally:
                connection.close()
        except (OSError, sqlite3.Error):
            logger.debug("Could not summarize session database %s", path, exc_info=True)
            return None

        start = self._decode_data(start_row[1], path)
        if start is None:
            return None
        start_event_type = str(start_row[0])
        offset = _utc_offset(start)
        started_at = self._timestamp(start, fallback=fallback, utc_offset=offset)
        last_active = fallback
        if last_row is not None:
            last = self._decode_data(last_row[0], path)
            if last is not None:
                last_active = max(
                    last_active, self._timestamp(last, fallback=fallback, utc_offset=offset)
                )

        mode = str(start.get("mode") or "auto")
        model = str(start.get("model", ""))
        reasoning: str | None = None
        reasoning_selected = False
        for event_type, data in setting_rows:
            raw = self._decode_data(data, path)
            if raw is None:
                continue
            if event_type == "SessionModeChanged" and raw.get("mode"):
                mode = str(raw["mode"])
            elif event_type == "SessionModelChanged" and raw.get("model"):
                model = str(raw["model"])
                reasoning = None
                reasoning_selected = False
            elif event_type == "SessionReasoningChanged" and "level" in raw:
                reasoning = None if raw["level"] is None else str(raw["level"])
                reasoning_selected = True

        forked_from: str | None = None
        if recovered_row is not None:
            recovered = self._decode_data(recovered_row[0], path)
            if recovered is not None:
                forked_from = _optional_str(recovered.get("forked_from"))

        title: str | None = None
        title_is_user_set = False
        for (data,) in title_rows:
            raw = self._decode_data(data, path)
            if raw is None:
                continue
            title = str(raw.get("title", raw.get("name", ""))) or None
            title_is_user_set = title_is_user_set or bool(
                raw.get("user_set", raw.get("user_named", False))
            )

        return SessionInfo(
            id=path.stem,
            model=model,
            reasoning=reasoning,
            reasoning_selected=reasoning_selected,
            mode=mode,
            agent=str(start.get("agent", start.get("agent_cls", ""))),
            created_at=started_at,
            last_active=last_active,
            turn_count=turn_count,
            reply_count=reply_count,
            usage=usage,
            workspace=str(
                start.get("workspace", start.get("working_directory", start.get("working_dir", "")))
            ),
            parent_id=_optional_str(start.get("parent_id")),
            depth=_int(start.get("depth"), default=0),
            name=_optional_str(start.get("name")),
            retained=bool(start.get("retained", False)),
            turn_method=str(start.get("turn_method") or "handle"),
            todo_id=_optional_str(start.get("todo_id")),
            title=title,
            title_is_user_set=title_is_user_set,
            forked_from=forked_from,
            host=str(
                start.get(
                    "host",
                    start.get(
                        "origin",
                        "tui" if start_event_type == "TUISessionStart" else "",
                    ),
                )
            ),
        )

    @staticmethod
    def _decode_data(data: object, path: Path) -> dict[str, object] | None:
        if not isinstance(data, (str, bytes, bytearray)):
            logger.debug("Skipping invalid session event payload in %s", path)
            return None
        try:
            raw = json.loads(data)
        except (TypeError, json.JSONDecodeError):
            logger.debug("Skipping corrupt session event in %s", path, exc_info=True)
            return None
        return raw if isinstance(raw, dict) else None

    @staticmethod
    def _read_rows(
        path: Path,
        *,
        event_types: frozenset[str] | None = None,
    ) -> list[tuple[str, dict[str, object]]]:
        if not path.exists():
            return []
        try:
            connection = _connect_read_only(path)
            try:
                if event_types:
                    placeholders = ", ".join("?" for _ in event_types)
                    query = (
                        "SELECT event_type, data FROM events "
                        f"WHERE event_type IN ({placeholders}) ORDER BY insertion_order"
                    )
                    db_rows = connection.execute(query, tuple(event_types)).fetchall()
                else:
                    db_rows = connection.execute(
                        "SELECT event_type, data FROM events ORDER BY insertion_order"
                    ).fetchall()
            finally:
                connection.close()
        except (OSError, sqlite3.Error):
            logger.debug("Could not read session database %s", path, exc_info=True)
            return []

        rows: list[tuple[str, dict[str, object]]] = []
        for event_type, data in db_rows:
            raw = SessionStore._decode_data(data, path)
            if raw is not None:
                rows.append((str(event_type), raw))
        return rows

    @staticmethod
    def _timestamp(
        raw: dict[str, object], *, fallback: float, utc_offset: float | None = None
    ) -> float:
        """Epoch seconds of an event's timestamp.

        A naive timestamp is the writer's local time: it is read with the
        writer's recorded ``utc_offset``, so the result does not depend on
        the reader's time zone. Files written before the offset was
        recorded fall back to the reader's local time.
        """
        value = raw.get("timestamp")
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value)
            except ValueError:
                return fallback
            if parsed.tzinfo is None and utc_offset is not None:
                parsed = parsed.replace(tzinfo=timezone(timedelta(seconds=utc_offset)))
            return parsed.timestamp()
        return fallback

    @staticmethod
    def validate_id(session_id: str) -> str:
        """``session_id`` if it can name a session file; else ``InvalidSessionIdError``."""
        if (
            not session_id
            or session_id in {".", ".."}
            or any(separator in session_id for separator in ("/", "\\", "\x00"))
        ):
            raise InvalidSessionIdError(f"Invalid session ID {session_id!r}")
        return session_id
