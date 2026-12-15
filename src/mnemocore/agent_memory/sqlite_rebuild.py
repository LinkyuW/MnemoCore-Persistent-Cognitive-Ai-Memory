"""Projection rebuild and ownership validation for the SQLite agent-memory store."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .errors import StorageError, ValidationError
from .fts_rows import delete_fts_rows, insert_fts_row
from .models import (
    MemoryEvent,
    MemoryEventType,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
)
from .provenance import extract_provenance
from .sqlite_codecs import (
    _row_to_event,
    _timestamp_from_storage,
    _timestamp_to_storage,
)
from .sqlite_writes import _canonical_json, _connection_scope
from .timeline import _RELATION_TYPE as _SUPERSEDES
from .timeline import parse_superseded_payload
from .tx import write_tx

# Edge types this module can replay from `memory_events`; every other stored
# relation type (e.g. a "related_to" edge from an imported bundle) has no event
# source and must survive `rebuild()` untouched.
_DERIVED_FROM = "derived_from"


def _record_from_remembered_event(path: Path, event: MemoryEvent) -> MemoryRecord:
    observation = event.payload.get("observation")
    if event.memory_id is None or not isinstance(observation, Mapping):
        raise StorageError(
            f"Cannot rebuild memory from incomplete remembered event {event.id!r} in {path}"
        )
    try:
        if observation.get("status") != MemoryStatus.ACTIVE.value:
            raise ValidationError("remembered observation status must be active")
        metadata = observation.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ValidationError("remembered observation metadata must be a mapping")
        return MemoryRecord(
            id=event.memory_id,
            scope=event.scope,
            kind=MemoryKind(observation["kind"]),
            content=observation["content"],
            metadata=metadata,
            status=MemoryStatus(observation["status"]),
            confidence=observation["confidence"],
            observed_at=_timestamp_from_storage(
                observation["observed_at"], "observed_at"
            ),
            valid_from=(
                _timestamp_from_storage(observation["valid_from"], "valid_from")
                if observation.get("valid_from") is not None
                else None
            ),
            valid_to=(
                _timestamp_from_storage(observation["valid_to"], "valid_to")
                if observation.get("valid_to") is not None
                else None
            ),
            created_at=_timestamp_from_storage(observation["created_at"], "created_at"),
            updated_at=_timestamp_from_storage(observation["updated_at"], "updated_at"),
        )
    except Exception as error:
        raise StorageError(
            f"Cannot rebuild memory from invalid remembered event {event.id!r} in {path}: {error}"
        ) from error


@dataclass
class _RebuildPlan:
    records: dict[str, MemoryRecord]
    lifecycles: list[list[Any]]
    histories: list[tuple[Any, ...]]
    evidence: list[tuple[Any, ...]]
    relations: list[tuple[Any, ...]]
    memory_ids: set[str]
    relation_ids: set[str]
    event_ids: set[str]


def _build_rebuild_plan(
    path: Path, scope: MemoryScope, events: list[MemoryEvent]
) -> _RebuildPlan:
    records: dict[str, MemoryRecord] = {}
    lifecycles: list[list[Any]] = []
    histories: list[tuple[Any, ...]] = []
    evidence: list[tuple[Any, ...]] = []
    relations: list[tuple[Any, ...]] = []
    active_lifecycle_positions: dict[str, int] = {}
    quarantined_lifecycle_positions: dict[str, int] = {}
    pending_derived_edges: list[tuple[MemoryRecord, str, str, tuple[str, ...]]] = []
    memory_ids: set[str] = set()
    relation_ids: set[str] = set()
    event_ids: set[str] = set()

    for event in events:
        event_ids.add(event.id)
        if event.scope != scope:
            raise StorageError(
                f"Event {event.id!r} scope fields do not match requested scope"
            )
        if (
            event.event_type
            in {
                MemoryEventType.REMEMBERED,
                MemoryEventType.FORGOTTEN,
                MemoryEventType.QUARANTINED,
                MemoryEventType.RESTORED,
            }
            and event.payload.get("memory_id") != event.memory_id
        ):
            raise StorageError(
                f"Event {event.id!r} payload memory_id does not match column"
            )

        timestamp = _timestamp_to_storage(event.occurred_at)
        created_at = _timestamp_to_storage(event.created_at)
        if event.event_type is MemoryEventType.REMEMBERED:
            record = _record_from_remembered_event(path, event)
            if record.id in records:
                raise StorageError(
                    f"Duplicate remembered event for memory {record.id!r} in {path}"
                )
            records[record.id] = record
            memory_ids.add(record.id)
            prov = extract_provenance(record)
            if prov is not None and prov.derived_from:
                pending_derived_edges.append(
                    (record, event.id, created_at, prov.derived_from)
                )
            active_lifecycle_positions[record.id] = len(lifecycles)
            lifecycles.append(
                [
                    record.id,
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
                    created_at,
                ]
            )
            histories.append(
                (
                    f"{event.id}:history",
                    record.id,
                    event.id,
                    event.event_type.value,
                    MemoryStatus.ACTIVE.value,
                    _canonical_json({}),
                    created_at,
                )
            )
            continue

        if event.event_type is MemoryEventType.FORGOTTEN:
            if (
                event.memory_id is None
                or event.memory_id not in records
                or records[event.memory_id].status is not MemoryStatus.ACTIVE
            ):
                raise StorageError(
                    f"Forgotten event {event.id!r} has no remembered source in {path}"
                )
            previous = records[event.memory_id]
            active_position = active_lifecycle_positions[event.memory_id]
            known_from = lifecycles[active_position][3]
            if timestamp <= known_from:
                raise StorageError(
                    f"Forgotten event {event.id!r} is out of order in {path}"
                )
            lifecycles[active_position][4] = timestamp
            lifecycles.append(
                [
                    event.memory_id,
                    scope.scope_key,
                    MemoryStatus.FORGOTTEN.value,
                    timestamp,
                    None,
                    (
                        _timestamp_to_storage(previous.valid_from)
                        if previous.valid_from is not None
                        else None
                    ),
                    (
                        _timestamp_to_storage(previous.valid_to)
                        if previous.valid_to is not None
                        else None
                    ),
                    event.id,
                    created_at,
                ]
            )
            records[event.memory_id] = replace(
                previous,
                status=MemoryStatus.FORGOTTEN,
                updated_at=event.occurred_at,
            )
            del active_lifecycle_positions[event.memory_id]
            histories.append(
                (
                    f"{event.id}:history",
                    event.memory_id,
                    event.id,
                    event.event_type.value,
                    MemoryStatus.FORGOTTEN.value,
                    _canonical_json({"reason": event.payload.get("reason")}),
                    created_at,
                )
            )
            continue

        if event.event_type is MemoryEventType.QUARANTINED:
            if (
                event.memory_id is None
                or event.memory_id not in records
                or records[event.memory_id].status is not MemoryStatus.ACTIVE
            ):
                raise StorageError(
                    f"Quarantined event {event.id!r} has no active source in {path}"
                )
            previous = records[event.memory_id]
            active_position = active_lifecycle_positions[event.memory_id]
            known_from = lifecycles[active_position][3]
            if timestamp <= known_from:
                raise StorageError(
                    f"Quarantined event {event.id!r} is out of order in {path}"
                )
            lifecycles[active_position][4] = timestamp
            quarantined_lifecycle_positions[event.memory_id] = len(lifecycles)
            lifecycles.append(
                [
                    event.memory_id,
                    scope.scope_key,
                    MemoryStatus.QUARANTINED.value,
                    timestamp,
                    None,
                    (
                        _timestamp_to_storage(previous.valid_from)
                        if previous.valid_from is not None
                        else None
                    ),
                    (
                        _timestamp_to_storage(previous.valid_to)
                        if previous.valid_to is not None
                        else None
                    ),
                    event.id,
                    created_at,
                ]
            )
            records[event.memory_id] = replace(
                previous,
                status=MemoryStatus.QUARANTINED,
                updated_at=event.occurred_at,
            )
            del active_lifecycle_positions[event.memory_id]
            histories.append(
                (
                    f"{event.id}:history",
                    event.memory_id,
                    event.id,
                    event.event_type.value,
                    MemoryStatus.QUARANTINED.value,
                    _canonical_json({"reason": event.payload.get("reason")}),
                    created_at,
                )
            )
            continue

        if event.event_type is MemoryEventType.RESTORED:
            if (
                event.memory_id is None
                or event.memory_id not in records
                or records[event.memory_id].status is not MemoryStatus.QUARANTINED
            ):
                raise StorageError(
                    f"Restored event {event.id!r} has no quarantined source in {path}"
                )
            previous = records[event.memory_id]
            quarantined_position = quarantined_lifecycle_positions[event.memory_id]
            known_from = lifecycles[quarantined_position][3]
            if timestamp <= known_from:
                raise StorageError(
                    f"Restored event {event.id!r} is out of order in {path}"
                )
            lifecycles[quarantined_position][4] = timestamp
            active_lifecycle_positions[event.memory_id] = len(lifecycles)
            lifecycles.append(
                [
                    event.memory_id,
                    scope.scope_key,
                    MemoryStatus.ACTIVE.value,
                    timestamp,
                    None,
                    (
                        _timestamp_to_storage(previous.valid_from)
                        if previous.valid_from is not None
                        else None
                    ),
                    (
                        _timestamp_to_storage(previous.valid_to)
                        if previous.valid_to is not None
                        else None
                    ),
                    event.id,
                    created_at,
                ]
            )
            records[event.memory_id] = replace(
                previous,
                status=MemoryStatus.ACTIVE,
                updated_at=event.occurred_at,
            )
            del quarantined_lifecycle_positions[event.memory_id]
            histories.append(
                (
                    f"{event.id}:history",
                    event.memory_id,
                    event.id,
                    event.event_type.value,
                    MemoryStatus.ACTIVE.value,
                    _canonical_json({"reason": event.payload.get("reason")}),
                    created_at,
                )
            )
            continue

        if event.event_type is MemoryEventType.SUPERSEDED:
            replay = parse_superseded_payload(event, path=path)
            memory_ids.update(
                {
                    replay.source.id,
                    replay.replacement.id,
                    replay.evidence_memory_id,
                    replay.evidence_source_memory_id,
                }
            )
            relation_ids.add(replay.relation_id)
            if (
                replay.source.id not in records
                or records[replay.source.id].status is not MemoryStatus.ACTIVE
            ):
                raise StorageError(
                    f"Superseded event {event.id!r} has no active source in {path}"
                )
            if replay.replacement.id in records:
                raise StorageError(
                    f"Duplicate supersession replacement {replay.replacement.id!r} in {path}"
                )
            active_position = active_lifecycle_positions[replay.source.id]
            known_from = lifecycles[active_position][3]
            if timestamp <= known_from:
                raise StorageError(
                    f"Superseded event {event.id!r} is out of order in {path}"
                )
            previous = records[replay.source.id]
            expected_source = replace(
                previous,
                status=MemoryStatus.SUPERSEDED,
                valid_to=replay.effective_at,
                updated_at=event.occurred_at,
            )
            if replay.source != expected_source:
                raise StorageError(
                    f"Superseded event {event.id!r} source snapshot does not match current source"
                )

            lifecycles[active_position][4] = timestamp
            lifecycles.append(
                [
                    replay.source.id,
                    scope.scope_key,
                    MemoryStatus.SUPERSEDED.value,
                    timestamp,
                    None,
                    (
                        _timestamp_to_storage(replay.source.valid_from)
                        if replay.source.valid_from is not None
                        else None
                    ),
                    _timestamp_to_storage(replay.effective_at),
                    event.id,
                    created_at,
                ]
            )
            lifecycles.append(
                [
                    replay.replacement.id,
                    scope.scope_key,
                    MemoryStatus.ACTIVE.value,
                    timestamp,
                    None,
                    _timestamp_to_storage(replay.effective_at),
                    (
                        _timestamp_to_storage(replay.replacement.valid_to)
                        if replay.replacement.valid_to is not None
                        else None
                    ),
                    event.id,
                    created_at,
                ]
            )
            del active_lifecycle_positions[replay.source.id]
            active_lifecycle_positions[replay.replacement.id] = len(lifecycles) - 1
            records[replay.source.id] = replay.source
            records[replay.replacement.id] = replay.replacement
            histories.extend(
                [
                    (
                        f"{event.id}:history:source",
                        replay.source.id,
                        event.id,
                        event.event_type.value,
                        MemoryStatus.SUPERSEDED.value,
                        _canonical_json(
                            {
                                "reason": replay.reason,
                                "replacement_memory_id": replay.replacement.id,
                                "role": "source",
                            }
                        ),
                        created_at,
                    ),
                    (
                        f"{event.id}:history:replacement",
                        replay.replacement.id,
                        event.id,
                        event.event_type.value,
                        MemoryStatus.ACTIVE.value,
                        _canonical_json(
                            {
                                "reason": replay.reason,
                                "source_memory_id": replay.source.id,
                                "role": "replacement",
                            }
                        ),
                        created_at,
                    ),
                ]
            )
            evidence.append(
                (
                    replay.evidence_memory_id,
                    replay.evidence_source_memory_id,
                    event.id,
                    scope.scope_key,
                    replay.relation_type,
                    created_at,
                )
            )
            relations.append(
                (
                    replay.relation_id,
                    scope.scope_key,
                    replay.replacement.id,
                    replay.source.id,
                    replay.relation_type,
                    _timestamp_to_storage(replay.effective_at),
                    None,
                    replay.replacement.confidence,
                    event.id,
                    created_at,
                )
            )
            continue

        raise StorageError(
            f"Unsupported event {event.event_type.value!r} while rebuilding {path}"
        )

    for rec, ev_id, ev_created_at, source_ids in pending_derived_edges:
        valid_from_ts = (
            _timestamp_to_storage(rec.valid_from)
            if rec.valid_from is not None
            else None
        )
        for src_id in source_ids:
            if src_id not in records:
                continue
            rel_id = f"{rec.id}:derived_from:{src_id}"
            if rel_id not in relation_ids:
                relation_ids.add(rel_id)
                relations.append(
                    (
                        rel_id,
                        scope.scope_key,
                        rec.id,
                        src_id,
                        "derived_from",
                        valid_from_ts,
                        None,
                        rec.confidence,
                        ev_id,
                        ev_created_at,
                    )
                )

    return _RebuildPlan(
        records=records,
        lifecycles=lifecycles,
        histories=histories,
        evidence=evidence,
        relations=relations,
        memory_ids=memory_ids,
        relation_ids=relation_ids,
        event_ids=event_ids,
    )


_SQL_IN_CHUNK_SIZE = 400


def _iter_chunks(
    items: Sequence[str], size: int = _SQL_IN_CHUNK_SIZE
) -> Iterator[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _foreign_supersession_claims(
    connection: sqlite3.Connection,
    path: Path,
    scope: MemoryScope,
) -> tuple[set[str], set[str], set[str]]:
    """Collect IDs claimed by foreign SUPERSEDED payloads, failing closed on tampering."""
    memory_ids: set[str] = set()
    relation_ids: set[str] = set()
    event_ids: set[str] = set()
    rows = connection.execute(
        """
        SELECT * FROM memory_events
        WHERE scope_key != ? AND event_type = ?
        ORDER BY scope_key, occurred_at, created_at, id
        """,
        (scope.scope_key, MemoryEventType.SUPERSEDED.value),
    ).fetchall()
    for row in rows:
        event = _row_to_event(path, row)
        if event.scope.scope_key != row["scope_key"]:
            raise StorageError(
                f"Foreign event {event.id!r} scope fields do not match its scope_key in {path}"
            )
        replay = parse_superseded_payload(event, path=path)
        memory_ids.update(
            {
                replay.source.id,
                replay.replacement.id,
                replay.evidence_memory_id,
                replay.evidence_source_memory_id,
            }
        )
        relation_ids.add(replay.relation_id)
        event_ids.add(event.id)
    return memory_ids, relation_ids, event_ids


def _validate_rebuild_ownership(
    connection: sqlite3.Connection,
    path: Path,
    scope: MemoryScope,
    plan: _RebuildPlan,
    projection_ids: set[str],
) -> None:
    owned_ids = plan.memory_ids | projection_ids
    if plan.memory_ids or plan.relation_ids or plan.event_ids:
        (
            foreign_supersession_memory_ids,
            foreign_supersession_relation_ids,
            foreign_supersession_event_ids,
        ) = _foreign_supersession_claims(connection, path, scope)
        memory_overlap = plan.memory_ids & foreign_supersession_memory_ids
        if memory_overlap:
            memory_id = sorted(memory_overlap)[0]
            raise StorageError(
                f"Memory {memory_id!r} is claimed by a foreign supersession payload in {path}"
            )
        relation_overlap = plan.relation_ids & foreign_supersession_relation_ids
        if relation_overlap:
            relation_id = sorted(relation_overlap)[0]
            raise StorageError(
                f"Relation {relation_id!r} is claimed by a foreign supersession payload in {path}"
            )
        event_overlap = plan.event_ids & foreign_supersession_event_ids
        if event_overlap:
            event_id = sorted(event_overlap)[0]
            raise StorageError(
                f"Event {event_id!r} is claimed by a foreign supersession payload in {path}"
            )

    sorted_owned = sorted(owned_ids)
    for chunk in _iter_chunks(sorted_owned):
        placeholders = ", ".join("?" for _ in chunk)
        conflict_event = connection.execute(
            f"SELECT memory_id FROM memory_events "
            f"WHERE scope_key != ? AND memory_id IN ({placeholders}) LIMIT 1",
            (scope.scope_key, *chunk),
        ).fetchone()
        if conflict_event is not None:
            raise StorageError(
                f"Memory {conflict_event['memory_id']!r} also belongs to a foreign event scope"
            )
        conflict_mem = connection.execute(
            f"SELECT id FROM memories "
            f"WHERE scope_key != ? AND id IN ({placeholders}) LIMIT 1",
            (scope.scope_key, *chunk),
        ).fetchone()
        if conflict_mem is not None:
            raise StorageError(
                f"Memory {conflict_mem['id']!r} is owned by another scope"
            )

    for chunk in _iter_chunks(sorted(plan.relation_ids)):
        placeholders = ", ".join("?" for _ in chunk)
        conflict_rel = connection.execute(
            f"SELECT id FROM memory_relations "
            f"WHERE scope_key != ? AND id IN ({placeholders}) LIMIT 1",
            (scope.scope_key, *chunk),
        ).fetchone()
        if conflict_rel is not None:
            raise StorageError(
                f"Relation {conflict_rel['id']!r} is owned by another scope"
            )

    for chunk in _iter_chunks(sorted(plan.event_ids)):
        placeholders = ", ".join("?" for _ in chunk)
        conflict_ev = connection.execute(
            f"SELECT id FROM memory_events "
            f"WHERE scope_key != ? AND id IN ({placeholders}) LIMIT 1",
            (scope.scope_key, *chunk),
        ).fetchone()
        if conflict_ev is not None:
            raise StorageError(f"Event {conflict_ev['id']!r} is owned by another scope")

    invalid_lifecycle = connection.execute(
        """
        SELECT lifecycle.memory_id
        FROM memory_lifecycle AS lifecycle
        LEFT JOIN memories AS memory ON memory.id = lifecycle.memory_id
        LEFT JOIN memory_events AS event ON event.id = lifecycle.event_id
        WHERE (lifecycle.scope_key = ? OR memory.scope_key = ? OR event.scope_key = ?)
          AND ((memory.id IS NOT NULL AND memory.scope_key IS NOT lifecycle.scope_key)
               OR (event.id IS NOT NULL AND event.scope_key IS NOT lifecycle.scope_key))
        LIMIT 1
        """,
        (scope.scope_key, scope.scope_key, scope.scope_key),
    ).fetchone()
    if invalid_lifecycle is not None:
        raise StorageError(
            f"Memory {invalid_lifecycle['memory_id']!r} lifecycle is owned by another scope"
        )

    invalid_history = connection.execute(
        """
        SELECT history.id
        FROM memory_history AS history
        LEFT JOIN memories AS memory ON memory.id = history.memory_id
        LEFT JOIN memory_events AS event ON event.id = history.event_id
        WHERE (memory.scope_key = ? OR event.scope_key = ?)
          AND memory.id IS NOT NULL
          AND event.id IS NOT NULL
          AND memory.scope_key IS NOT event.scope_key
        LIMIT 1
        """,
        (scope.scope_key, scope.scope_key),
    ).fetchone()
    if invalid_history is not None:
        raise StorageError(
            f"History {invalid_history['id']!r} is owned by another scope"
        )

    invalid_evidence = connection.execute(
        """
        SELECT evidence.event_id
        FROM memory_evidence AS evidence
        LEFT JOIN memories AS target ON target.id = evidence.memory_id
        LEFT JOIN memories AS source ON source.id = evidence.source_memory_id
        LEFT JOIN memory_events AS event ON event.id = evidence.event_id
        WHERE (evidence.scope_key = ? OR target.scope_key = ?
               OR source.scope_key = ? OR event.scope_key = ?)
          AND ((target.id IS NOT NULL AND target.scope_key IS NOT evidence.scope_key)
               OR (source.id IS NOT NULL AND source.scope_key IS NOT evidence.scope_key)
               OR (event.id IS NOT NULL AND event.scope_key IS NOT evidence.scope_key))
        LIMIT 1
        """,
        (scope.scope_key, scope.scope_key, scope.scope_key, scope.scope_key),
    ).fetchone()
    if invalid_evidence is not None:
        raise StorageError(
            f"Evidence for event {invalid_evidence['event_id']!r} is owned by another scope"
        )

    invalid_relation = connection.execute(
        """
        SELECT relation.id
        FROM memory_relations AS relation
        LEFT JOIN memories AS source ON source.id = relation.source_id
        LEFT JOIN memories AS target ON target.id = relation.target_id
        LEFT JOIN memory_events AS event ON event.id = relation.event_id
        WHERE (relation.scope_key = ? OR source.scope_key = ?
               OR target.scope_key = ? OR event.scope_key = ?)
          AND ((source.id IS NOT NULL AND source.scope_key IS NOT relation.scope_key)
               OR (target.id IS NOT NULL AND target.scope_key IS NOT relation.scope_key)
               OR (event.id IS NOT NULL AND event.scope_key IS NOT relation.scope_key))
        LIMIT 1
        """,
        (scope.scope_key, scope.scope_key, scope.scope_key, scope.scope_key),
    ).fetchone()
    if invalid_relation is not None:
        raise StorageError(
            f"Relation {invalid_relation['id']!r} is owned by another scope"
        )


def _rebuild(path: Path, scope: MemoryScope) -> int:
    """Atomically rebuild one exact scope's projections from immutable events."""
    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            with write_tx(connection, allow_nested=False):
                rows = connection.execute(
                    """
                    SELECT * FROM memory_events
                    WHERE scope_key = ?
                    """,
                    (scope.scope_key,),
                ).fetchall()
                events = [_row_to_event(path, row) for row in rows]
                events.sort(
                    key=lambda event: (event.occurred_at, event.created_at, event.id)
                )
                plan = _build_rebuild_plan(path, scope, events)

                scope_projection_ids = tuple(
                    row["id"]
                    for row in connection.execute(
                        "SELECT id FROM memories WHERE scope_key = ?",
                        (scope.scope_key,),
                    ).fetchall()
                )
                cleanup_ids = tuple(
                    dict.fromkeys((*scope_projection_ids, *plan.memory_ids))
                )
                _validate_rebuild_ownership(
                    connection,
                    path,
                    scope,
                    plan,
                    set(scope_projection_ids),
                )
                # Only replayable edge types are rebuilt. `import_bundle()` can
                # store relation types that no event records (e.g.
                # "related_to"); those are captured here and restored after the
                # projection rewrite, otherwise the `ON DELETE CASCADE` on
                # memories would silently drop them on every repair.
                preserved_relations = [
                    tuple(row)
                    for row in connection.execute(
                        """
                        SELECT id, scope_key, source_id, target_id, relation_type,
                               valid_from, valid_to, confidence, event_id, created_at
                        FROM memory_relations
                        WHERE scope_key = ? AND relation_type NOT IN (?, ?)
                        """,
                        (scope.scope_key, _SUPERSEDES, _DERIVED_FROM),
                    ).fetchall()
                ]
                connection.execute(
                    """
                    DELETE FROM memory_relations
                    WHERE scope_key = ? AND relation_type IN (?, ?)
                    """,
                    (scope.scope_key, _SUPERSEDES, _DERIVED_FROM),
                )
                connection.execute(
                    "DELETE FROM memory_evidence WHERE scope_key = ?",
                    (scope.scope_key,),
                )
                if cleanup_ids:
                    parameters = [(memory_id,) for memory_id in cleanup_ids]
                    for cleanup_id in cleanup_ids:
                        delete_fts_rows(connection, cleanup_id)
                    connection.executemany(
                        "DELETE FROM memory_history WHERE memory_id = ?", parameters
                    )
                    connection.executemany(
                        "DELETE FROM memory_lifecycle WHERE memory_id = ?", parameters
                    )
                connection.execute(
                    "DELETE FROM memory_lifecycle WHERE scope_key = ?",
                    (scope.scope_key,),
                )
                connection.execute(
                    "DELETE FROM memories WHERE scope_key = ?",
                    (scope.scope_key,),
                )

                for record in plan.records.values():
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
                            record.id,
                            record.scope.scope_key,
                            record.scope.tenant_id,
                            record.scope.user_id,
                            record.scope.agent_id,
                            record.scope.project_id,
                            record.scope.session_id,
                            record.kind.value,
                            record.content,
                            _canonical_json(record.metadata),
                            record.status.value,
                            record.confidence,
                            _timestamp_to_storage(record.observed_at),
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
                            _timestamp_to_storage(record.created_at),
                            _timestamp_to_storage(record.updated_at),
                        ),
                    )
                    if record.status not in (
                        MemoryStatus.FORGOTTEN,
                        MemoryStatus.QUARANTINED,
                    ):
                        insert_fts_row(connection, record.id, record.content)

                connection.executemany(
                    """
                    INSERT INTO memory_lifecycle (
                        memory_id, scope_key, status, known_from, known_to,
                        valid_from, valid_to, event_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [tuple(row) for row in plan.lifecycles],
                )

                connection.executemany(
                    """
                    INSERT INTO memory_history (
                        id, memory_id, event_id, action, status, details_json,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    plan.histories,
                )
                connection.executemany(
                    """
                    INSERT INTO memory_evidence (
                        memory_id, source_memory_id, event_id, scope_key,
                        relation, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    plan.evidence,
                )
                connection.executemany(
                    """
                    INSERT INTO memory_relations (
                        id, scope_key, source_id, target_id, relation_type,
                        valid_from, valid_to, confidence, event_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    plan.relations,
                )
                restorable = [
                    row
                    for row in preserved_relations
                    if row[2] in plan.records
                    and row[3] in plan.records
                    and row[8] in plan.event_ids
                ]
                if restorable:
                    connection.executemany(
                        """
                        INSERT OR IGNORE INTO memory_relations (
                            id, scope_key, source_id, target_id, relation_type,
                            valid_from, valid_to, confidence, event_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        restorable,
                    )
                return len(plan.records)
    except sqlite3.Error as error:
        raise StorageError(
            f"Failed to rebuild memory projections in {path}: {error}"
        ) from error
