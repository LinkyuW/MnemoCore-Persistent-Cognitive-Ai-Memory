"""SQLite quarantine, restore, derived-write and downstream-trace operations.

Storage half of the OWASP ASI06 provenance feature set; the pure trust and
blast-radius model lives in ``provenance``. Keeps ``SCHEMA_VERSION == 3``
unchanged.
"""

from __future__ import annotations

import json
import sqlite3
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from .errors import (
    MemoryConflictError,
    MemoryNotFoundError,
    StorageError,
    ValidationError,
)
from .fts_rows import delete_fts_rows, insert_fts_row
from .hashchain import append_journal_entry
from .models import (
    MAX_IDENTIFIER_LENGTH,
    MemoryEvent,
    MemoryEventType,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    utc_now,
)
from .provenance import (
    DownstreamBlastRadius,
    Provenance,
    SourceTrust,
    _compute_blast_radius_from_graph,
    _sanitize_quarantine_reason,
    derive_provenance,
    extract_provenance,
)
from .sqlite_codecs import _row_to_record, _timestamp_to_storage
from .sqlite_writes import (
    _canonical_json,
    _connection_scope,
    _remember_on_conn,
)
from .tx import write_tx


def _quarantine(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
    *,
    reason: str,
    hmac_key: bytes | str | None = None,
) -> MemoryRecord:
    """Quarantine an ACTIVE memory, removing it from FTS while keeping audit history."""
    if not isinstance(memory_id, str) or not memory_id.strip():
        raise ValidationError("memory_id must be a non-empty string")
    memory_id = memory_id.strip()
    clean_reason = _sanitize_quarantine_reason(reason)
    if clean_reason is None:
        raise ValidationError("reason must be a non-empty string")

    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            with write_tx(connection, allow_nested=False):
                existing = connection.execute(
                    "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                    (scope.scope_key, memory_id),
                ).fetchone()
                if existing is None:
                    raise MemoryNotFoundError(
                        f"Memory {memory_id!r} was not found in this scope"
                    )

                record = _row_to_record(path, existing)
                if record.status is not MemoryStatus.ACTIVE:
                    raise MemoryConflictError(
                        f"Memory {memory_id!r} cannot be quarantined because its status is "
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
                    event_type=MemoryEventType.QUARANTINED,
                    payload={"memory_id": memory_id, "reason": clean_reason},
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
                        MemoryStatus.QUARANTINED.value,
                        timestamp,
                        scope.scope_key,
                        memory_id,
                        MemoryStatus.ACTIVE.value,
                    ),
                )
                if updated.rowcount != 1:
                    raise sqlite3.DatabaseError(
                        "active memory projection changed during quarantine"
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
                        "active memory lifecycle changed during quarantine"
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
                        MemoryStatus.QUARANTINED.value,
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
                        MemoryStatus.QUARANTINED.value,
                        _canonical_json({"reason": clean_reason}),
                        timestamp,
                    ),
                )
                # memory_fts has no scope_key column (SCHEMA_VERSION 3 is frozen),
                # so gate the delete on the row belonging to this exact scope and on
                # the id being unique across scopes (defense-in-depth).
                delete_fts_rows(connection, memory_id, scope_key=scope.scope_key)
                commitment_row = connection.execute(
                    "SELECT content_hash FROM memory_commitments WHERE scope_key = ? AND memory_id = ?",
                    (scope.scope_key, memory_id),
                ).fetchone()
                append_journal_entry(
                    connection,
                    scope_key=scope.scope_key,
                    event_type=MemoryEventType.QUARANTINED.value,
                    memory_id=memory_id,
                    commitment=(
                        None
                        if commitment_row is None
                        else str(commitment_row["content_hash"])
                    ),
                    payload={
                        "event_id": event.id,
                        "status": MemoryStatus.QUARANTINED.value,
                    },
                    created_at=timestamp,
                    hmac_key=hmac_key,
                )
                quarantined_row = connection.execute(
                    "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                    (scope.scope_key, memory_id),
                ).fetchone()
                if quarantined_row is None:
                    raise sqlite3.DatabaseError(
                        "quarantined memory projection disappeared during quarantine"
                    )
                result = _row_to_record(path, quarantined_row)
                return result
    except sqlite3.Error as error:
        raise StorageError(f"Failed to quarantine memory in {path}: {error}") from error


def _restore(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
    *,
    reason: Optional[str] = None,
    hmac_key: bytes | str | None = None,
) -> MemoryRecord:
    """Restore a QUARANTINED memory back to ACTIVE and re-index it in FTS."""
    if not isinstance(memory_id, str) or not memory_id.strip():
        raise ValidationError("memory_id must be a non-empty string")
    memory_id = memory_id.strip()
    clean_reason = _sanitize_quarantine_reason(reason)

    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            with write_tx(connection, allow_nested=False):
                existing = connection.execute(
                    "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                    (scope.scope_key, memory_id),
                ).fetchone()
                if existing is None:
                    raise MemoryNotFoundError(
                        f"Memory {memory_id!r} was not found in this scope"
                    )

                record = _row_to_record(path, existing)
                if record.status is not MemoryStatus.QUARANTINED:
                    # Forgetting is terminal: a forgotten record has no
                    # `restored` transition, so this is a state conflict.
                    raise MemoryConflictError(
                        f"Memory {memory_id!r} cannot be restored because its status is "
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
                    event_type=MemoryEventType.RESTORED,
                    payload={"memory_id": memory_id, "reason": clean_reason},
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
                        MemoryStatus.ACTIVE.value,
                        timestamp,
                        scope.scope_key,
                        memory_id,
                        MemoryStatus.QUARANTINED.value,
                    ),
                )
                if updated.rowcount != 1:
                    raise sqlite3.DatabaseError(
                        "quarantined memory projection changed during restore"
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
                        MemoryStatus.QUARANTINED.value,
                    ),
                )
                if lifecycle_updated.rowcount != 1:
                    raise sqlite3.DatabaseError(
                        "quarantined memory lifecycle changed during restore"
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
                        MemoryStatus.ACTIVE.value,
                        _canonical_json({"reason": clean_reason}),
                        timestamp,
                    ),
                )
                # memory_fts has no scope_key column (SCHEMA_VERSION 3 is frozen),
                # so gate the delete on the row belonging to this exact scope and on
                # the id being unique across scopes (defense-in-depth).
                delete_fts_rows(connection, memory_id, scope_key=scope.scope_key)
                insert_fts_row(connection, memory_id, record.content)
                commitment_row = connection.execute(
                    "SELECT content_hash FROM memory_commitments WHERE scope_key = ? AND memory_id = ?",
                    (scope.scope_key, memory_id),
                ).fetchone()
                append_journal_entry(
                    connection,
                    scope_key=scope.scope_key,
                    event_type=MemoryEventType.RESTORED.value,
                    memory_id=memory_id,
                    commitment=(
                        None
                        if commitment_row is None
                        else str(commitment_row["content_hash"])
                    ),
                    payload={
                        "event_id": event.id,
                        "status": MemoryStatus.ACTIVE.value,
                    },
                    created_at=timestamp,
                    hmac_key=hmac_key,
                )
                restored_row = connection.execute(
                    "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                    (scope.scope_key, memory_id),
                ).fetchone()
                if restored_row is None:
                    raise sqlite3.DatabaseError(
                        "restored memory projection disappeared during restore"
                    )
                result = _row_to_record(path, restored_row)
                return result
    except sqlite3.Error as error:
        raise StorageError(f"Failed to restore memory in {path}: {error}") from error


def _remember_derived_sqlite(
    path: Path,
    scope: MemoryScope,
    content: str,
    *,
    source_memory_ids: Sequence[str],
    kind: MemoryKind = MemoryKind.SUMMARY,
    requested_trust: SourceTrust = SourceTrust.DERIVED_SUMMARY,
    origin: str | None = None,
    caveats: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
    confidence: float = 1.0,
    idempotency_key: str | None = None,
    hmac_key: bytes | str | None = None,
) -> MemoryRecord:
    """Atomically validate sources, derive provenance, persist, and link relations.

    The source re-check (``status='active'``), the memory insert, and the
    ``derived_from`` relation writes all run inside a single
    ``BEGIN IMMEDIATE`` transaction, so a mid-operation failure can never
    leave a partially derived record behind. An idempotency-key replay with a
    *different* source set raises :class:`MemoryConflictError`.
    """
    if not isinstance(content, str) or not content.strip():
        raise ValidationError("content must be a non-empty string")
    try:
        resolved_kind = kind if isinstance(kind, MemoryKind) else MemoryKind(kind)
    except ValueError as error:
        raise ValidationError(
            f"kind must be a valid MemoryKind, got {kind!r}"
        ) from error
    if isinstance(source_memory_ids, (str, bytes)) or not isinstance(
        source_memory_ids, Sequence
    ):
        raise ValidationError("source_memory_ids must be a sequence of memory IDs")
    if not source_memory_ids or any(
        not isinstance(sid, str) or not sid.strip() for sid in source_memory_ids
    ):
        raise ValidationError(
            "source_memory_ids must be a non-empty sequence of non-blank strings"
        )
    unique_sources = tuple(dict.fromkeys(sid.strip() for sid in source_memory_ids))
    if metadata is not None and not isinstance(metadata, Mapping):
        raise ValidationError("metadata must be a mapping or None")
    if metadata is not None and "provenance" in metadata:
        raise ValidationError(
            "caller-supplied metadata['provenance'] is rejected; provenance is "
            "minted only by remember_derived()"
        )
    if not isinstance(requested_trust, SourceTrust):
        raise ValidationError("requested_trust must be a SourceTrust")

    clean_idempotency_key: str | None = None
    if idempotency_key is not None:
        if not isinstance(idempotency_key, str) or not idempotency_key.strip():
            raise ValidationError("idempotency_key must be a non-empty string or None")
        clean_idempotency_key = idempotency_key.strip()
        if len(clean_idempotency_key) > MAX_IDENTIFIER_LENGTH:
            raise ValidationError(
                f"idempotency_key must be at most {MAX_IDENTIFIER_LENGTH} characters"
            )
        if any(unicodedata.category(ch) == "Cc" for ch in clean_idempotency_key):
            raise ValidationError("idempotency_key must not contain control characters")

    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            with write_tx(connection, allow_nested=False):
                # An idempotency-key replay must map to a remembered event with
                # the same source set (order-independent) and compatible kind.
                if clean_idempotency_key is not None:
                    existing = connection.execute(
                        """
                        SELECT memory_id, event_type FROM memory_events
                        WHERE scope_key = ? AND idempotency_key = ?
                        """,
                        (scope.scope_key, clean_idempotency_key),
                    ).fetchone()
                    if existing is not None:
                        if (
                            str(existing["event_type"])
                            != MemoryEventType.REMEMBERED.value
                        ):
                            raise MemoryConflictError(
                                "idempotency_key belongs to a non-remembered event"
                            )
                        existing_row = connection.execute(
                            "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                            (scope.scope_key, existing["memory_id"]),
                        ).fetchone()
                        if existing_row is None:
                            raise StorageError(
                                "Idempotency event refers to a missing memory projection"
                            )
                        replay = _row_to_record(path, existing_row)
                        replay_prov = extract_provenance(replay)
                        replay_sources = (
                            tuple(replay_prov.derived_from)
                            if replay_prov is not None
                            else ()
                        )
                        if set(replay_sources) != set(unique_sources):
                            raise MemoryConflictError(
                                "idempotency_key replay with a different source set "
                                "is not allowed"
                            )
                        if replay.kind is not resolved_kind:
                            raise MemoryConflictError(
                                "idempotency_key replay with a different memory kind "
                                "is not allowed"
                            )
                        return replay

                # Re-check that all sources are ACTIVE inside the same transaction.
                sources: list[MemoryRecord] = []
                for source_id in unique_sources:
                    row = connection.execute(
                        "SELECT * FROM memories WHERE scope_key = ? AND id = ?",
                        (scope.scope_key, source_id),
                    ).fetchone()
                    if row is None:
                        raise MemoryNotFoundError(
                            f"Memory {source_id!r} was not found in this scope"
                        )
                    rec = _row_to_record(path, row)
                    if rec.status is MemoryStatus.FORGOTTEN:
                        raise MemoryNotFoundError(
                            f"Memory {source_id!r} was not found in this scope"
                        )
                    if rec.status is not MemoryStatus.ACTIVE:
                        # A resolved-but-wrong lifecycle state is a conflict, not
                        # malformed input: same class as restore()/forget().
                        raise MemoryConflictError(
                            f"Derived source {source_id!r} must be active, found {rec.status.value!r}"
                        )
                    sources.append(rec)

                provenance = derive_provenance(
                    sources,
                    requested_trust=requested_trust,
                    origin=origin,
                    extra_caveats=caveats,
                )
                # remember_derived-minted records are attested by construction.
                provenance = replace(provenance, attested=True)
                merged_meta: dict[str, Any] = (
                    dict(metadata) if metadata is not None else {}
                )

                created = _remember_on_conn(
                    connection,
                    path,
                    scope,
                    content,
                    kind=resolved_kind,
                    metadata=merged_meta,
                    idempotency_key=clean_idempotency_key,
                    confidence=confidence,
                    observed_at=None,
                    valid_from=None,
                    valid_to=None,
                    minted_provenance=provenance.to_dict(),
                    hmac_key=hmac_key,
                )

                # Record derived_from edges idempotently under the REMEMBERED event,
                # in the same transaction as the insert.
                ev_row = connection.execute(
                    "SELECT id, created_at FROM memory_events "
                    "WHERE scope_key = ? AND memory_id = ? AND event_type = ? "
                    "ORDER BY created_at ASC, id ASC LIMIT 1",
                    (scope.scope_key, created.id, MemoryEventType.REMEMBERED.value),
                ).fetchone()
                if ev_row is not None:
                    event_id = str(ev_row["id"])
                    created_ts = str(ev_row["created_at"])
                    valid_from_ts = (
                        _timestamp_to_storage(created.valid_from)
                        if created.valid_from is not None
                        else None
                    )
                    for source_id in unique_sources:
                        relation_id = f"{created.id}:derived_from:{source_id}"
                        connection.execute(
                            """
                            INSERT OR IGNORE INTO memory_relations (
                                id, scope_key, source_id, target_id, relation_type,
                                valid_from, valid_to, confidence, event_id, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                relation_id,
                                scope.scope_key,
                                created.id,
                                source_id,
                                "derived_from",
                                valid_from_ts,
                                None,
                                created.confidence,
                                event_id,
                                created_ts,
                            ),
                        )
                return created
    except sqlite3.Error as error:
        raise StorageError(
            f"Failed to remember derived memory in {path}: {error}"
        ) from error


def _trace_downstream_sqlite(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
) -> DownstreamBlastRadius:
    """Compute transitive downstream blast radius within exact ``scope``.

    Raises :class:`MemoryNotFoundError` when ``memory_id`` does not exist in
    this scope (an empty blast radius for an unknown id is a forensic false
    negative). Both ``derived_from`` and ``supersedes`` relation edges are
    followed, so superseding replacements appear downstream of their source.
    """
    if not isinstance(memory_id, str) or not memory_id.strip():
        raise ValidationError("memory_id must be a non-empty string")
    norm_id = memory_id.strip()
    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            exists = connection.execute(
                "SELECT 1 FROM memories WHERE scope_key = ? AND id = ?",
                (scope.scope_key, norm_id),
            ).fetchone()
            if exists is None:
                raise MemoryNotFoundError(
                    f"Memory {norm_id!r} was not found in this scope"
                )
            rec_rows = connection.execute(
                "SELECT id, status, metadata_json FROM memories WHERE scope_key = ?",
                (scope.scope_key,),
            ).fetchall()
            rel_rows = connection.execute(
                "SELECT source_id, target_id FROM memory_relations "
                "WHERE scope_key = ? "
                "AND relation_type IN ('derived_from', 'supersedes')",
                (scope.scope_key,),
            ).fetchall()
    except sqlite3.Error as error:
        raise StorageError(
            f"Failed to trace downstream memories from {path}: {error}"
        ) from error

    status_by_id: dict[str, MemoryStatus] = {}
    children_by_parent: dict[str, set[str]] = {}
    for row in rec_rows:
        rec_id = str(row["id"])
        try:
            status_by_id[rec_id] = MemoryStatus(row["status"])
        except ValueError as error:
            raise StorageError(
                f"Failed to trace downstream memories from {path}: invalid status {row['status']!r}"
            ) from error
        raw_meta_json = row["metadata_json"]
        if isinstance(raw_meta_json, str) and "provenance" in raw_meta_json:
            try:
                parsed_meta = json.loads(raw_meta_json)
            except ValueError:
                parsed_meta = None
            if isinstance(parsed_meta, Mapping):
                raw_prov = parsed_meta.get("provenance")
                if isinstance(raw_prov, Mapping):
                    prov = Provenance.from_mapping(raw_prov)
                    for parent_id in prov.derived_from:
                        children_by_parent.setdefault(parent_id, set()).add(rec_id)

    for row in rel_rows:
        children_by_parent.setdefault(str(row["target_id"]), set()).add(
            str(row["source_id"])
        )

    return _compute_blast_radius_from_graph(norm_id, status_by_id, children_by_parent)
