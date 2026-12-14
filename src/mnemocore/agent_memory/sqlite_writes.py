"""SQLite connection, JSON serialization, and write/read ledger operations."""

from __future__ import annotations

import builtins
import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from .erasure import _restrict_file_permissions, database_operation_lock
from .errors import (
    MemoryConflictError,
    MemoryNotFoundError,
    StorageError,
    ValidationError,
)
from .hashchain import append_journal_entry, generate_salt, salted_commitment
from .models import (
    MemoryEvent,
    MemoryEventType,
    MemoryHistoryEntry,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    utc_now,
)
from .schema import initialize_or_migrate
from .sqlite_codecs import (
    _row_to_event,
    _row_to_history,
    _row_to_record,
    _timestamp_from_input,
    _timestamp_to_storage,
)
from .store import MemoryWrite
from .timeline import build_superseded_payload, parse_superseded_payload


def _restrict_database_files(path: Path) -> None:
    if str(path) == ":memory:":
        return
    for candidate in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        _restrict_file_permissions(candidate)


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=10)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=10000")
    except sqlite3.Error:
        connection.close()
        raise
    _restrict_database_files(path)
    return connection


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        thawed: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValidationError("JSON mapping keys must be strings")
            thawed[key] = _thaw_json(item)
        return thawed
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    if isinstance(value, list):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            _thaw_json(value),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise ValidationError(
            "value must contain only JSON-compatible values"
        ) from error


def _record_observation_payload(record: MemoryRecord) -> dict[str, Any]:
    """Return the normalized event payload needed to rebuild a projection."""
    return {
        "memory_id": record.id,
        "observation": {
            "kind": record.kind.value,
            "content": record.content,
            "metadata": record.metadata,
            "status": record.status.value,
            "confidence": record.confidence,
            "observed_at": _timestamp_to_storage(record.observed_at),
            "valid_from": (
                _timestamp_to_storage(record.valid_from)
                if record.valid_from is not None
                else None
            ),
            "valid_to": (
                _timestamp_to_storage(record.valid_to)
                if record.valid_to is not None
                else None
            ),
            "created_at": _timestamp_to_storage(record.created_at),
            "updated_at": _timestamp_to_storage(record.updated_at),
        },
    }


def _record_commitment(
    connection: sqlite3.Connection,
    *,
    memory_id: str,
    scope_key: str,
    content: str,
    metadata_json: str,
    timestamp: str,
) -> tuple[str, str]:
    salt = generate_salt()
    content_hash = salted_commitment(salt, content)
    metadata_hash = salted_commitment(salt, metadata_json)
    connection.execute(
        """
        INSERT INTO memory_commitments (
            memory_id, scope_key, content_salt, content_hash,
            metadata_hash, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            memory_id,
            scope_key,
            salt,
            content_hash,
            metadata_hash,
            "committed",
            timestamp,
        ),
    )
    return content_hash, metadata_hash


def _initialize_schema(path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with database_operation_lock(path):
            with closing(_connect(path)) as connection:
                initialize_or_migrate(connection, path)
            _restrict_database_files(path)
    except (OSError, sqlite3.Error) as error:
        raise StorageError(
            f"Failed to initialize SQLite database at {path}: {error}"
        ) from error


def _remember(
    path: Path,
    scope: MemoryScope,
    content: str,
    *,
    kind: MemoryKind,
    metadata: Optional[Mapping[str, Any]],
    idempotency_key: Optional[str],
    confidence: float,
    observed_at: Optional[str],
    valid_from: Optional[str],
    valid_to: Optional[str],
) -> MemoryRecord:
    try:
        with closing(_connect(path)) as connection:
            connection.row_factory = sqlite3.Row
            try:
                connection.execute("BEGIN IMMEDIATE")
                if idempotency_key is not None:
                    existing = connection.execute(
                        """
                        SELECT memory_id
                        FROM memory_events
                        WHERE scope_key = ? AND idempotency_key = ?
                        """,
                        (scope.scope_key, idempotency_key),
                    ).fetchone()
                    if existing is not None:
                        existing_record = connection.execute(
                            "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                            (scope.scope_key, existing["memory_id"]),
                        ).fetchone()
                        if existing_record is None:
                            raise StorageError(
                                "Idempotency event refers to a missing memory projection"
                            )
                        record = _row_to_record(path, existing_record)
                        connection.commit()
                        return record

                try:
                    normalized_kind = MemoryKind(kind)
                except (TypeError, ValueError) as error:
                    raise ValidationError("kind must be a valid MemoryKind") from error

                now = utc_now()
                memory_id = uuid4().hex
                metadata_json = _canonical_json({} if metadata is None else metadata)
                record = MemoryRecord(
                    id=memory_id,
                    scope=scope,
                    kind=normalized_kind,
                    content=content,
                    metadata=json.loads(metadata_json),
                    confidence=confidence,
                    observed_at=_timestamp_from_input(observed_at, "observed_at")
                    or now,
                    valid_from=_timestamp_from_input(valid_from, "valid_from"),
                    valid_to=_timestamp_from_input(valid_to, "valid_to"),
                    created_at=now,
                    updated_at=now,
                )
                event = MemoryEvent(
                    id=uuid4().hex,
                    memory_id=memory_id,
                    scope=scope,
                    event_type=MemoryEventType.REMEMBERED,
                    payload=_record_observation_payload(record),
                    idempotency_key=idempotency_key,
                    occurred_at=now,
                    created_at=now,
                )
                history_id = f"{event.id}:history"
                payload_json = _canonical_json(event.payload)
                details_json = _canonical_json({})
                timestamp = _timestamp_to_storage(now)
                observed_timestamp = _timestamp_to_storage(record.observed_at)
                valid_from_timestamp = (
                    _timestamp_to_storage(record.valid_from)
                    if record.valid_from is not None
                    else None
                )
                valid_to_timestamp = (
                    _timestamp_to_storage(record.valid_to)
                    if record.valid_to is not None
                    else None
                )

                connection.execute(
                    """
                    INSERT INTO memory_events (
                        id, memory_id, scope_key, tenant_id, user_id, agent_id,
                        project_id, session_id, event_type, payload_json,
                        idempotency_key, occurred_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.id,
                        memory_id,
                        scope.scope_key,
                        scope.tenant_id,
                        scope.user_id,
                        scope.agent_id,
                        scope.project_id,
                        scope.session_id,
                        event.event_type.value,
                        payload_json,
                        idempotency_key,
                        timestamp,
                        timestamp,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO memories (
                        id, scope_key, tenant_id, user_id, agent_id, project_id,
                        session_id, kind, content, metadata_json, status,
                        confidence, observed_at, valid_from, valid_to, created_at,
                        updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        memory_id,
                        scope.scope_key,
                        scope.tenant_id,
                        scope.user_id,
                        scope.agent_id,
                        scope.project_id,
                        scope.session_id,
                        record.kind.value,
                        record.content,
                        metadata_json,
                        record.status.value,
                        record.confidence,
                        observed_timestamp,
                        valid_from_timestamp,
                        valid_to_timestamp,
                        timestamp,
                        timestamp,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO memory_lifecycle (
                        memory_id, scope_key, status, known_from, known_to,
                        valid_from, valid_to, event_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        memory_id,
                        scope.scope_key,
                        MemoryStatus.ACTIVE.value,
                        timestamp,
                        None,
                        valid_from_timestamp,
                        valid_to_timestamp,
                        event.id,
                        timestamp,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO memory_history (
                        id, memory_id, event_id, action, status, details_json,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        history_id,
                        memory_id,
                        event.id,
                        event.event_type.value,
                        record.status.value,
                        details_json,
                        timestamp,
                    ),
                )
                connection.execute(
                    "INSERT INTO memory_fts (memory_id, content) VALUES (?, ?)",
                    (memory_id, record.content),
                )
                content_hash, metadata_hash = _record_commitment(
                    connection,
                    memory_id=memory_id,
                    scope_key=scope.scope_key,
                    content=record.content,
                    metadata_json=metadata_json,
                    timestamp=timestamp,
                )
                append_journal_entry(
                    connection,
                    scope_key=scope.scope_key,
                    event_type=MemoryEventType.REMEMBERED.value,
                    memory_id=memory_id,
                    commitment=content_hash,
                    payload={
                        "event_id": event.id,
                        "kind": record.kind.value,
                        "metadata_hash": metadata_hash,
                        "status": record.status.value,
                    },
                    created_at=timestamp,
                )
                connection.commit()
                return record
            except Exception:
                connection.rollback()
                raise
    except sqlite3.Error as error:
        raise StorageError(f"Failed to remember memory in {path}: {error}") from error


def _remember_many(
    path: Path,
    scope: MemoryScope,
    writes: Sequence[MemoryWrite],
    *,
    active_source_ids: Sequence[str] = (),
) -> builtins.list[MemoryRecord]:
    """Persist remember-only writes in one SQLite transaction."""
    if not writes:
        raise ValidationError("writes must not be empty")
    if any(not isinstance(write, MemoryWrite) for write in writes):
        raise ValidationError("writes must contain only MemoryWrite")
    source_ids = tuple(dict.fromkeys(active_source_ids))
    if any(
        not isinstance(memory_id, str) or not memory_id.strip()
        for memory_id in source_ids
    ):
        raise ValidationError("source_memory_ids must contain non-blank strings")
    try:
        with closing(_connect(path)) as connection:
            connection.row_factory = sqlite3.Row
            try:
                connection.execute("BEGIN IMMEDIATE")
                for source_id in source_ids:
                    source = connection.execute(
                        "SELECT status FROM memories WHERE scope_key = ? AND id = ?",
                        (scope.scope_key, source_id),
                    ).fetchone()
                    if source is None:
                        raise MemoryNotFoundError(
                            f"Memory {source_id!r} was not found in this scope"
                        )
                    if source["status"] != MemoryStatus.ACTIVE.value:
                        raise ValidationError("plan source must be active")
                records: builtins.list[MemoryRecord] = []
                for write in writes:
                    now = utc_now()
                    memory_id = uuid4().hex
                    record = MemoryRecord(
                        id=memory_id,
                        scope=scope,
                        kind=write.kind,
                        content=write.content,
                        metadata={} if write.metadata is None else write.metadata,
                        confidence=write.confidence,
                        observed_at=now,
                        created_at=now,
                        updated_at=now,
                    )
                    event = MemoryEvent(
                        id=uuid4().hex,
                        memory_id=memory_id,
                        scope=scope,
                        event_type=MemoryEventType.REMEMBERED,
                        payload=_record_observation_payload(record),
                        occurred_at=now,
                        created_at=now,
                    )
                    timestamp = _timestamp_to_storage(now)
                    connection.execute(
                        """INSERT INTO memory_events (
                            id, memory_id, scope_key, tenant_id, user_id, agent_id,
                            project_id, session_id, event_type, payload_json,
                            idempotency_key, occurred_at, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            event.id,
                            memory_id,
                            scope.scope_key,
                            scope.tenant_id,
                            scope.user_id,
                            scope.agent_id,
                            scope.project_id,
                            scope.session_id,
                            event.event_type.value,
                            _canonical_json(event.payload),
                            None,
                            timestamp,
                            timestamp,
                        ),
                    )
                    metadata_json = _canonical_json(record.metadata)
                    connection.execute(
                        """INSERT INTO memories (
                            id, scope_key, tenant_id, user_id, agent_id, project_id,
                            session_id, kind, content, metadata_json, status, confidence,
                            observed_at, valid_from, valid_to, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            memory_id,
                            scope.scope_key,
                            scope.tenant_id,
                            scope.user_id,
                            scope.agent_id,
                            scope.project_id,
                            scope.session_id,
                            record.kind.value,
                            record.content,
                            metadata_json,
                            record.status.value,
                            record.confidence,
                            timestamp,
                            None,
                            None,
                            timestamp,
                            timestamp,
                        ),
                    )
                    connection.execute(
                        """INSERT INTO memory_lifecycle (
                            memory_id, scope_key, status, known_from, known_to,
                            valid_from, valid_to, event_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            memory_id,
                            scope.scope_key,
                            MemoryStatus.ACTIVE.value,
                            timestamp,
                            None,
                            None,
                            None,
                            event.id,
                            timestamp,
                        ),
                    )
                    connection.execute(
                        """INSERT INTO memory_history (
                            id, memory_id, event_id, action, status, details_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (
                            f"{event.id}:history",
                            memory_id,
                            event.id,
                            event.event_type.value,
                            record.status.value,
                            "{}",
                            timestamp,
                        ),
                    )
                    connection.execute(
                        "INSERT INTO memory_fts (memory_id, content) VALUES (?, ?)",
                        (memory_id, record.content),
                    )
                    content_hash, metadata_hash = _record_commitment(
                        connection,
                        memory_id=memory_id,
                        scope_key=scope.scope_key,
                        content=record.content,
                        metadata_json=metadata_json,
                        timestamp=timestamp,
                    )
                    append_journal_entry(
                        connection,
                        scope_key=scope.scope_key,
                        event_type=MemoryEventType.REMEMBERED.value,
                        memory_id=memory_id,
                        commitment=content_hash,
                        payload={
                            "event_id": event.id,
                            "kind": record.kind.value,
                            "metadata_hash": metadata_hash,
                            "status": record.status.value,
                        },
                        created_at=timestamp,
                    )
                    records.append(record)
                connection.commit()
                return records
            except Exception:
                connection.rollback()
                raise
    except sqlite3.Error as error:
        raise StorageError(f"Failed to remember memories in {path}: {error}") from error


# A supersession closes exactly one active lifecycle at the same instant
# that the source row is updated. Keep the original end, including SQL NULL.
_SELECT_WITH_PRIOR_INTERVAL = """
    SELECT m.*, prior.known_to AS superseded_at, prior.valid_to AS previous_valid_to
    FROM memories AS m
    LEFT JOIN memory_lifecycle AS prior
      ON m.status = 'superseded'
     AND prior.memory_id = m.id AND prior.scope_key = m.scope_key
     AND prior.status = 'active' AND prior.known_to = m.updated_at
"""


def _get(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
    *,
    include_forgotten: bool,
) -> MemoryRecord:
    sql = _SELECT_WITH_PRIOR_INTERVAL + " WHERE m.scope_key = ? AND m.id = ?"
    parameters: list[Any] = [scope.scope_key, memory_id]
    if not include_forgotten:
        sql += " AND m.status != ?"
        parameters.append(MemoryStatus.FORGOTTEN.value)
    try:
        with closing(_connect(path)) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(sql, parameters).fetchone()
    except sqlite3.Error as error:
        raise StorageError(f"Failed to get memory from {path}: {error}") from error
    if row is None:
        raise MemoryNotFoundError(f"Memory {memory_id!r} was not found in this scope")
    return _row_to_record(path, row)


def _forget(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
    *,
    reason: Optional[str],
) -> MemoryRecord:
    try:
        with closing(_connect(path)) as connection:
            connection.row_factory = sqlite3.Row
            try:
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute(
                    "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                    (scope.scope_key, memory_id),
                ).fetchone()
                if existing is None:
                    raise MemoryNotFoundError(
                        f"Memory {memory_id!r} was not found in this scope"
                    )

                record = _row_to_record(path, existing)
                if record.status is MemoryStatus.FORGOTTEN:
                    connection.commit()
                    return record
                if record.status is not MemoryStatus.ACTIVE:
                    raise MemoryConflictError(
                        f"Memory {memory_id!r} cannot be forgotten because its status is "
                        f"{record.status.value!r}"
                    )

                now = utc_now()
                if now <= record.updated_at:
                    now = record.updated_at + timedelta(microseconds=1)
                timestamp = _timestamp_to_storage(now)
                event = MemoryEvent(
                    id=uuid4().hex,
                    memory_id=memory_id,
                    scope=scope,
                    event_type=MemoryEventType.FORGOTTEN,
                    payload={"memory_id": memory_id, "reason": reason},
                    occurred_at=now,
                    created_at=now,
                )

                connection.execute(
                    """
                    INSERT INTO memory_events (
                        id, memory_id, scope_key, tenant_id, user_id, agent_id,
                        project_id, session_id, event_type, payload_json,
                        idempotency_key, occurred_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.id,
                        memory_id,
                        scope.scope_key,
                        scope.tenant_id,
                        scope.user_id,
                        scope.agent_id,
                        scope.project_id,
                        scope.session_id,
                        event.event_type.value,
                        _canonical_json(event.payload),
                        None,
                        timestamp,
                        timestamp,
                    ),
                )
                updated = connection.execute(
                    """
                    UPDATE memories
                    SET status = ?, updated_at = ?
                    WHERE scope_key = ? AND id = ? AND status = ?
                    """,
                    (
                        MemoryStatus.FORGOTTEN.value,
                        timestamp,
                        scope.scope_key,
                        memory_id,
                        MemoryStatus.ACTIVE.value,
                    ),
                )
                if updated.rowcount != 1:
                    raise sqlite3.DatabaseError(
                        "active memory projection changed during forget"
                    )
                lifecycle_updated = connection.execute(
                    """
                    UPDATE memory_lifecycle
                    SET known_to = ?
                    WHERE memory_id = ? AND scope_key = ? AND status = ?
                      AND known_to IS NULL
                    """,
                    (
                        timestamp,
                        memory_id,
                        scope.scope_key,
                        MemoryStatus.ACTIVE.value,
                    ),
                )
                if lifecycle_updated.rowcount != 1:
                    raise sqlite3.DatabaseError(
                        "active memory lifecycle changed during forget"
                    )
                connection.execute(
                    """
                    INSERT INTO memory_lifecycle (
                        memory_id, scope_key, status, known_from, known_to,
                        valid_from, valid_to, event_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        memory_id,
                        scope.scope_key,
                        MemoryStatus.FORGOTTEN.value,
                        timestamp,
                        None,
                        (
                            _timestamp_to_storage(record.valid_from)
                            if record.valid_from is not None
                            else None
                        ),
                        (
                            _timestamp_to_storage(record.valid_to)
                            if record.valid_to is not None
                            else None
                        ),
                        event.id,
                        timestamp,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO memory_history (
                        id, memory_id, event_id, action, status, details_json,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"{event.id}:history",
                        memory_id,
                        event.id,
                        event.event_type.value,
                        MemoryStatus.FORGOTTEN.value,
                        _canonical_json({"reason": reason}),
                        timestamp,
                    ),
                )
                connection.execute(
                    "DELETE FROM memory_fts WHERE memory_id = ?",
                    (memory_id,),
                )
                commitment_row = connection.execute(
                    "SELECT content_hash FROM memory_commitments WHERE scope_key = ? AND memory_id = ?",
                    (scope.scope_key, memory_id),
                ).fetchone()
                append_journal_entry(
                    connection,
                    scope_key=scope.scope_key,
                    event_type=MemoryEventType.FORGOTTEN.value,
                    memory_id=memory_id,
                    commitment=(
                        None
                        if commitment_row is None
                        else str(commitment_row["content_hash"])
                    ),
                    payload={
                        "event_id": event.id,
                        "status": MemoryStatus.FORGOTTEN.value,
                    },
                    created_at=timestamp,
                )
                forgotten = connection.execute(
                    "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                    (scope.scope_key, memory_id),
                ).fetchone()
                if forgotten is None:
                    raise sqlite3.DatabaseError(
                        "forgotten memory projection disappeared during forget"
                    )
                result = _row_to_record(path, forgotten)
                connection.commit()
                return result
            except Exception:
                connection.rollback()
                raise
    except sqlite3.Error as error:
        raise StorageError(f"Failed to forget memory in {path}: {error}") from error


def _validate_supersede_idempotency_key(value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValidationError("idempotency_key must be a string or None")
    normalized = value.strip()
    if not normalized:
        raise ValidationError("idempotency_key must not be blank")
    if normalized != value:
        raise ValidationError("idempotency_key must be normalized")
    return normalized


def _supersede(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
    content: str,
    *,
    effective_at: str,
    reason: Optional[str],
    metadata: Optional[Mapping[str, Any]],
    confidence: float,
    idempotency_key: Optional[str],
) -> MemoryRecord:
    """Atomically supersede one active fact in one exact scope."""
    try:
        with closing(_connect(path)) as connection:
            connection.row_factory = sqlite3.Row
            try:
                connection.execute("BEGIN IMMEDIATE")

                # A well-formed retry key is deliberately consulted before any
                # validation of the new payload or source id.
                if isinstance(idempotency_key, str):
                    existing_event_row = connection.execute(
                        """
                        SELECT * FROM memory_events
                        WHERE scope_key = ? AND idempotency_key = ?
                        """,
                        (scope.scope_key, idempotency_key),
                    ).fetchone()
                    if existing_event_row is not None:
                        existing_event = _row_to_event(path, existing_event_row)
                        if existing_event.event_type is not MemoryEventType.SUPERSEDED:
                            raise MemoryConflictError(
                                "idempotency_key is already used by another memory event"
                            )
                        replay = parse_superseded_payload(existing_event, path=path)
                        replacement_row = connection.execute(
                            "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                            (scope.scope_key, replay.replacement.id),
                        ).fetchone()
                        if replacement_row is None:
                            raise StorageError(
                                "Idempotent supersession refers to a missing replacement projection"
                            )
                        replacement = _row_to_record(path, replacement_row)
                        connection.commit()
                        return replacement

                normalized_idempotency_key = _validate_supersede_idempotency_key(
                    idempotency_key
                )
                if not isinstance(memory_id, str) or not memory_id.strip():
                    raise ValidationError("memory_id must be a nonblank string")
                if memory_id != memory_id.strip():
                    raise ValidationError("memory_id must be normalized")

                source_row = connection.execute(
                    "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                    (scope.scope_key, memory_id),
                ).fetchone()
                if source_row is None:
                    raise MemoryNotFoundError(
                        f"Memory {memory_id!r} was not found in this scope"
                    )
                source_before = _row_to_record(path, source_row)
                if source_before.kind is not MemoryKind.FACT:
                    raise MemoryConflictError("Only fact memories can be superseded")
                if source_before.status is not MemoryStatus.ACTIVE:
                    raise MemoryConflictError(
                        f"Memory {memory_id!r} is no longer active"
                    )

                boundary = _timestamp_from_input(effective_at, "effective_at")
                if boundary is None:
                    raise ValidationError("effective_at is required")
                if (
                    source_before.valid_from is not None
                    and boundary <= source_before.valid_from
                ):
                    raise MemoryConflictError(
                        "effective_at must be after the source valid_from boundary"
                    )
                if (
                    source_before.valid_to is not None
                    and boundary >= source_before.valid_to
                ):
                    raise MemoryConflictError(
                        "effective_at must be before the source valid_to boundary"
                    )

                now = utc_now()
                if now <= source_before.updated_at:
                    now = source_before.updated_at + timedelta(microseconds=1)
                timestamp = _timestamp_to_storage(now)
                effective_timestamp = _timestamp_to_storage(boundary)
                previous_valid_to = source_before.valid_to
                event_id = uuid4().hex
                replacement_id = uuid4().hex
                relation_id = f"{event_id}:relation:supersedes"

                source = replace(
                    source_before,
                    status=MemoryStatus.SUPERSEDED,
                    valid_to=boundary,
                    updated_at=now,
                )
                metadata_json = _canonical_json({} if metadata is None else metadata)
                replacement = MemoryRecord(
                    id=replacement_id,
                    scope=scope,
                    kind=MemoryKind.FACT,
                    content=content,
                    metadata=json.loads(metadata_json),
                    status=MemoryStatus.ACTIVE,
                    confidence=confidence,
                    observed_at=now,
                    valid_from=boundary,
                    valid_to=previous_valid_to,
                    created_at=now,
                    updated_at=now,
                )
                payload = build_superseded_payload(
                    source,
                    replacement,
                    reason=reason,
                    relation_id=relation_id,
                )
                event = MemoryEvent(
                    id=event_id,
                    memory_id=source.id,
                    scope=scope,
                    event_type=MemoryEventType.SUPERSEDED,
                    payload=payload,
                    idempotency_key=normalized_idempotency_key,
                    occurred_at=now,
                    created_at=now,
                )
                payload_json = _canonical_json(event.payload)
                reason_json = _canonical_json(
                    {
                        "reason": event.payload["reason"],
                        "replacement_memory_id": replacement.id,
                        "role": "source",
                    }
                )
                replacement_details_json = _canonical_json(
                    {
                        "reason": event.payload["reason"],
                        "source_memory_id": source.id,
                        "role": "replacement",
                    }
                )
                source_valid_from = (
                    _timestamp_to_storage(source.valid_from)
                    if source.valid_from is not None
                    else None
                )
                replacement_valid_to = (
                    _timestamp_to_storage(replacement.valid_to)
                    if replacement.valid_to is not None
                    else None
                )

                connection.execute(
                    """
                    INSERT INTO memory_events (
                        id, memory_id, scope_key, tenant_id, user_id, agent_id,
                        project_id, session_id, event_type, payload_json,
                        idempotency_key, occurred_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.id,
                        source.id,
                        scope.scope_key,
                        scope.tenant_id,
                        scope.user_id,
                        scope.agent_id,
                        scope.project_id,
                        scope.session_id,
                        event.event_type.value,
                        payload_json,
                        normalized_idempotency_key,
                        timestamp,
                        timestamp,
                    ),
                )
                updated = connection.execute(
                    """
                    UPDATE memories
                    SET status = ?, valid_to = ?, updated_at = ?
                    WHERE scope_key = ? AND id = ? AND kind = ? AND status = ?
                    """,
                    (
                        MemoryStatus.SUPERSEDED.value,
                        effective_timestamp,
                        timestamp,
                        scope.scope_key,
                        source.id,
                        MemoryKind.FACT.value,
                        MemoryStatus.ACTIVE.value,
                    ),
                )
                if updated.rowcount != 1:
                    raise MemoryConflictError(
                        f"Memory {source.id!r} changed during supersession"
                    )
                connection.execute(
                    """
                    INSERT INTO memories (
                        id, scope_key, tenant_id, user_id, agent_id, project_id,
                        session_id, kind, content, metadata_json, status,
                        confidence, observed_at, valid_from, valid_to, created_at,
                        updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        replacement.id,
                        scope.scope_key,
                        scope.tenant_id,
                        scope.user_id,
                        scope.agent_id,
                        scope.project_id,
                        scope.session_id,
                        replacement.kind.value,
                        replacement.content,
                        metadata_json,
                        replacement.status.value,
                        replacement.confidence,
                        timestamp,
                        effective_timestamp,
                        replacement_valid_to,
                        timestamp,
                        timestamp,
                    ),
                )
                lifecycle_updated = connection.execute(
                    """
                    UPDATE memory_lifecycle
                    SET known_to = ?
                    WHERE memory_id = ? AND scope_key = ? AND status = ?
                      AND known_to IS NULL
                    """,
                    (
                        timestamp,
                        source.id,
                        scope.scope_key,
                        MemoryStatus.ACTIVE.value,
                    ),
                )
                if lifecycle_updated.rowcount != 1:
                    raise StorageError(
                        "active memory lifecycle changed during supersession"
                    )
                connection.execute(
                    """
                    INSERT INTO memory_lifecycle (
                        memory_id, scope_key, status, known_from, known_to,
                        valid_from, valid_to, event_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        source.id,
                        scope.scope_key,
                        MemoryStatus.SUPERSEDED.value,
                        timestamp,
                        None,
                        source_valid_from,
                        effective_timestamp,
                        event.id,
                        timestamp,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO memory_lifecycle (
                        memory_id, scope_key, status, known_from, known_to,
                        valid_from, valid_to, event_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        replacement.id,
                        scope.scope_key,
                        MemoryStatus.ACTIVE.value,
                        timestamp,
                        None,
                        effective_timestamp,
                        replacement_valid_to,
                        event.id,
                        timestamp,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO memory_history (
                        id, memory_id, event_id, action, status, details_json,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"{event.id}:history:source",
                        source.id,
                        event.id,
                        event.event_type.value,
                        MemoryStatus.SUPERSEDED.value,
                        reason_json,
                        timestamp,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO memory_history (
                        id, memory_id, event_id, action, status, details_json,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"{event.id}:history:replacement",
                        replacement.id,
                        event.id,
                        event.event_type.value,
                        MemoryStatus.ACTIVE.value,
                        replacement_details_json,
                        timestamp,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO memory_evidence (
                        memory_id, source_memory_id, event_id, scope_key,
                        relation, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        replacement.id,
                        source.id,
                        event.id,
                        scope.scope_key,
                        "supersedes",
                        timestamp,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO memory_relations (
                        id, scope_key, source_id, target_id, relation_type,
                        valid_from, valid_to, confidence, event_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        relation_id,
                        scope.scope_key,
                        replacement.id,
                        source.id,
                        "supersedes",
                        effective_timestamp,
                        None,
                        replacement.confidence,
                        event.id,
                        timestamp,
                    ),
                )
                connection.execute(
                    "INSERT INTO memory_fts (memory_id, content) VALUES (?, ?)",
                    (replacement.id, replacement.content),
                )
                replacement_hash, replacement_meta_hash = _record_commitment(
                    connection,
                    memory_id=replacement.id,
                    scope_key=scope.scope_key,
                    content=replacement.content,
                    metadata_json=metadata_json,
                    timestamp=timestamp,
                )
                append_journal_entry(
                    connection,
                    scope_key=scope.scope_key,
                    event_type=MemoryEventType.SUPERSEDED.value,
                    memory_id=replacement.id,
                    commitment=replacement_hash,
                    payload={
                        "event_id": event.id,
                        "metadata_hash": replacement_meta_hash,
                        "replacement_memory_id": replacement.id,
                        "source_memory_id": source.id,
                        "status": MemoryStatus.ACTIVE.value,
                    },
                    created_at=timestamp,
                )
                connection.commit()
                return replacement
            except Exception:
                connection.rollback()
                raise
    except sqlite3.Error as error:
        raise StorageError(f"Failed to supersede memory in {path}: {error}") from error


def _list(
    path: Path,
    scope: MemoryScope,
    *,
    kind: Optional[MemoryKind],
    status: MemoryStatus,
    limit: int,
    offset: int,
) -> list[MemoryRecord]:
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1000:
        raise ValidationError("limit must be between 1 and 1000")
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValidationError("offset must be a non-negative integer")
    sql = (
        _SELECT_WITH_PRIOR_INTERVAL
        if status == MemoryStatus.SUPERSEDED
        else "SELECT m.* FROM memories AS m"
    )
    sql += " WHERE m.scope_key = ? AND m.status = ?"
    parameters: list[Any] = [scope.scope_key, status.value]
    if kind is not None:
        sql += " AND m.kind = ?"
        parameters.append(kind.value)
    sql += " ORDER BY m.created_at DESC, m.id DESC LIMIT ? OFFSET ?"
    parameters.extend((limit, offset))
    try:
        with closing(_connect(path)) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(sql, parameters).fetchall()
    except sqlite3.Error as error:
        raise StorageError(f"Failed to list memories from {path}: {error}") from error
    return [_row_to_record(path, row) for row in rows]


def _history(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
) -> list[MemoryHistoryEntry]:
    try:
        with closing(_connect(path)) as connection:
            connection.row_factory = sqlite3.Row
            exists = connection.execute(
                "SELECT 1 FROM memories WHERE scope_key = ? AND id = ?",
                (scope.scope_key, memory_id),
            ).fetchone()
            if exists is None:
                raise MemoryNotFoundError(
                    f"Memory {memory_id!r} was not found in this scope"
                )
            rows = connection.execute(
                """
                SELECT history.*
                FROM memory_history AS history
                JOIN memories AS memory ON memory.id = history.memory_id
                WHERE memory.scope_key = ? AND history.memory_id = ?
                ORDER BY history.created_at ASC, history.id ASC
                """,
                (scope.scope_key, memory_id),
            ).fetchall()
    except sqlite3.Error as error:
        raise StorageError(
            f"Failed to read memory history from {path}: {error}"
        ) from error
    return [_row_to_history(path, row) for row in rows]
