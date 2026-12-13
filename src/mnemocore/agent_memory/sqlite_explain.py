"""Bitemporal receipt explanation and evidence-lineage helpers for SQLite."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Optional

from .errors import MemoryNotFoundError, StorageError
from .models import (
    MemoryEvent,
    MemoryEventType,
    MemoryHistoryEntry,
    MemoryReceipt,
    MemoryRecord,
    MemoryRelation,
    MemoryScope,
    MemoryStatus,
    utc_now,
)
from .sqlite_codecs import (
    _row_to_event,
    _row_to_history,
    _row_to_lifecycle_record,
    _row_to_record,
    _row_to_relation,
    _timestamp_from_storage,
    _timestamp_to_storage,
)
from .sqlite_rebuild import _record_from_remembered_event
from .sqlite_writes import _connect
from .timeline import normalize_timeline_query, parse_superseded_payload


def _legacy_compatible_timestamp_sql(column: str) -> str:
    return (
        f"CASE WHEN length({column}) = 20 AND substr({column}, 20, 1) = 'Z' "
        f"THEN substr({column}, 1, 19) || '.000000Z' ELSE {column} END"
    )


def _timeline_validity_value_sql(column: str) -> str:
    """Use lifecycle snapshots after transitions and legacy projection values otherwise."""
    return (
        f"CASE WHEN lifecycle.known_to IS NOT NULL THEN lifecycle.{column} "
        f"ELSE memories.{column} END"
    )


@dataclass(frozen=True)
class _EvidenceLineage:
    memory_ids: tuple[str, ...]
    event_ids: tuple[str, ...]


def _require_receipt_memory_scope(
    connection: sqlite3.Connection,
    path: Path,
    scope: MemoryScope,
    memory_id: str,
) -> MemoryRecord:
    row = connection.execute(
        "SELECT * FROM memories WHERE id = ?", (memory_id,)
    ).fetchone()
    if row is None:
        raise StorageError(f"Receipt provenance in {path} refers to a missing memory")
    record = _row_to_record(path, row)
    if record.scope != scope:
        raise StorageError(f"Receipt provenance in {path} crosses memory scope")
    return record


def _require_receipt_event_scope(
    connection: sqlite3.Connection,
    path: Path,
    scope: MemoryScope,
    event_id: str,
) -> MemoryEvent:
    row = connection.execute(
        "SELECT * FROM memory_events WHERE id = ?", (event_id,)
    ).fetchone()
    if row is None:
        raise StorageError(f"Receipt provenance in {path} refers to a missing event")
    event = _row_to_event(path, row)
    if event.scope != scope:
        raise StorageError(f"Receipt provenance in {path} crosses event scope")
    return event


def _load_evidence_lineages(
    connection: sqlite3.Connection,
    path: Path,
    scope: MemoryScope,
    root_event_ids: Mapping[str, str],
    known_at: str,
) -> dict[str, _EvidenceLineage]:
    """Hydrate complete upstream evidence DAGs for one bitemporal knowledge view."""
    if not root_event_ids:
        return {}
    known_instant = _timestamp_from_storage(known_at, "known_at")
    memory_cache: dict[str, MemoryRecord] = {}
    event_cache: dict[str, MemoryEvent] = {}
    edge_cache: dict[str, tuple[tuple[str, str], ...]] = {}

    def require_memory(memory_id: str) -> MemoryRecord:
        if memory_id not in memory_cache:
            memory_cache[memory_id] = _require_receipt_memory_scope(
                connection,
                path,
                scope,
                memory_id,
            )
        return memory_cache[memory_id]

    def require_event(event_id: str) -> MemoryEvent:
        if event_id not in event_cache:
            event_cache[event_id] = _require_receipt_event_scope(
                connection,
                path,
                scope,
                event_id,
            )
        return event_cache[event_id]

    def load_edges(memory_id: str) -> tuple[tuple[str, str], ...]:
        if memory_id in edge_cache:
            return edge_cache[memory_id]
        require_memory(memory_id)
        evidence_rows = connection.execute(
            """
            SELECT *
            FROM memory_evidence
            WHERE memory_id = ?
            ORDER BY created_at ASC, event_id ASC, source_memory_id ASC
            """,
            (memory_id,),
        ).fetchall()
        edges: list[tuple[str, str, datetime, datetime]] = []
        seen_edges: set[tuple[str, str]] = set()
        for evidence in evidence_rows:
            if evidence["scope_key"] != scope.scope_key:
                raise StorageError(
                    f"Memory evidence provenance in {path} crosses scope"
                )
            event = require_event(evidence["event_id"])
            if event.occurred_at > known_instant:
                continue
            source_memory_id = evidence["source_memory_id"]
            require_memory(source_memory_id)
            if event.event_type is not MemoryEventType.SUPERSEDED:
                raise StorageError(
                    f"Memory evidence provenance in {path} has unsupported immutable evidence"
                )
            replay = parse_superseded_payload(event, path=path)
            if (
                replay.evidence_memory_id != memory_id
                or replay.evidence_source_memory_id != source_memory_id
                or replay.relation_type != evidence["relation"]
            ):
                raise StorageError(
                    f"Memory evidence provenance in {path} has a malformed evidence edge"
                )
            edge = (source_memory_id, event.id)
            if edge in seen_edges:
                continue
            seen_edges.add(edge)
            edges.append(
                (source_memory_id, event.id, event.occurred_at, event.created_at)
            )
        edges.sort(key=lambda edge: (edge[2], edge[3], edge[1], edge[0]))
        edge_cache[memory_id] = tuple((edge[0], edge[1]) for edge in edges)
        return edge_cache[memory_id]

    lineages: dict[str, _EvidenceLineage] = {}
    for root_memory_id, root_event_id in root_event_ids.items():
        require_memory(root_memory_id)
        root_event = require_event(root_event_id)
        if root_event.occurred_at > known_instant:
            raise StorageError(
                f"Memory evidence provenance in {path} contains future root evidence"
            )
        visited: set[str] = set()
        active: set[str] = set()
        upstream_memory_ids: set[str] = set()
        edge_event_ids: set[str] = set()

        def visit(memory_id: str) -> None:
            if memory_id in active:
                raise StorageError(
                    f"Memory evidence provenance in {path} contains a cycle"
                )
            if memory_id in visited:
                return
            if len(active) >= 1000:
                raise StorageError(f"Memory evidence provenance in {path} is too deep")
            active.add(memory_id)
            for source_memory_id, event_id in load_edges(memory_id):
                if source_memory_id in active:
                    raise StorageError(
                        f"Memory evidence provenance in {path} contains a cycle"
                    )
                visit(source_memory_id)
                upstream_memory_ids.add(source_memory_id)
                edge_event_ids.add(event_id)
            active.remove(memory_id)
            visited.add(memory_id)

        try:
            visit(root_memory_id)
        except RecursionError as error:
            raise StorageError(
                f"Memory evidence provenance in {path} is too deep"
            ) from error

        all_memory_ids = {root_memory_id, *upstream_memory_ids}
        placeholders = ", ".join("?" for _ in all_memory_ids)
        remembered_rows = connection.execute(
            f"""
            SELECT *
            FROM memory_events AS event
            WHERE event.scope_key = ?
              AND event.event_type = ?
              AND event.memory_id IN ({placeholders})
              AND {_legacy_compatible_timestamp_sql('event.occurred_at')} <= ?
            ORDER BY {_legacy_compatible_timestamp_sql('event.occurred_at')} ASC,
                     {_legacy_compatible_timestamp_sql('event.created_at')} ASC,
                     event.id ASC
            """,
            [
                scope.scope_key,
                MemoryEventType.REMEMBERED.value,
                *sorted(all_memory_ids),
                known_at,
            ],
        ).fetchall()
        remembered_events = [
            _row_to_event(path, event_row) for event_row in remembered_rows
        ]
        for event in remembered_events:
            if event.scope != scope:
                raise StorageError(
                    f"Memory evidence provenance in {path} crosses event scope"
                )
            event_cache[event.id] = event
        remembered_memory_ids = {
            event.memory_id
            for event in remembered_events
            if event.memory_id is not None
        }
        leaf_memory_ids = {
            memory_id for memory_id in all_memory_ids if not load_edges(memory_id)
        }
        if not leaf_memory_ids.issubset(remembered_memory_ids):
            raise StorageError(
                f"Memory evidence provenance in {path} has missing remembered evidence"
            )

        wanted_event_ids = {
            root_event_id,
            *edge_event_ids,
            *(event.id for event in remembered_events),
        }
        wanted_events = [require_event(event_id) for event_id in wanted_event_ids]
        wanted_events.sort(
            key=lambda event: (event.occurred_at, event.created_at, event.id)
        )
        upstream_records = [
            require_memory(memory_id) for memory_id in upstream_memory_ids
        ]
        upstream_records.sort(key=lambda record: (record.created_at, record.id))
        lineages[root_memory_id] = _EvidenceLineage(
            memory_ids=tuple(record.id for record in upstream_records),
            event_ids=tuple(event.id for event in wanted_events),
        )
    return lineages


def _receipt_memory_from_lifecycle_event(
    connection: sqlite3.Connection,
    path: Path,
    scope: MemoryScope,
    row: sqlite3.Row,
) -> MemoryRecord:
    timeline_record = _row_to_lifecycle_record(path, row)
    event = _require_receipt_event_scope(
        connection,
        path,
        scope,
        row["lifecycle_event_id"],
    )
    if event.event_type is MemoryEventType.REMEMBERED:
        snapshot = _record_from_remembered_event(path, event)
    elif event.event_type is MemoryEventType.SUPERSEDED:
        replay = parse_superseded_payload(event, path=path)
        if replay.source.id == timeline_record.id:
            snapshot = replay.source
        elif replay.replacement.id == timeline_record.id:
            snapshot = replay.replacement
        else:
            raise StorageError(
                f"Receipt lifecycle in {path} does not match its immutable event"
            )
    else:
        raise StorageError(
            f"Receipt lifecycle in {path} has unsupported immutable evidence"
        )
    if snapshot.scope != scope or snapshot.id != timeline_record.id:
        raise StorageError(f"Receipt lifecycle in {path} crosses memory scope")
    return replace(
        snapshot,
        status=timeline_record.status,
        valid_from=timeline_record.valid_from,
        valid_to=timeline_record.valid_to,
    )


def _receipt_explanation(
    memory: MemoryRecord,
    relations: Sequence[MemoryRelation],
    evidence_event_ids: Sequence[str],
) -> str:
    supersedes = next(
        (
            relation
            for relation in relations
            if relation.source_id == memory.id
            and relation.relation_type == "supersedes"
        ),
        None,
    )
    if supersedes is not None:
        return (
            f"Memory {memory.id} supersedes memory {supersedes.target_id} from "
            f"{_timestamp_to_storage(supersedes.valid_from)} via event "
            f"{supersedes.event_id}; confidence {memory.confidence:.6f}."
        )
    source_event = evidence_event_ids[0]
    return (
        f"Memory {memory.id} is {memory.status.value} in the requested timeline via "
        f"event {source_event}; confidence {memory.confidence:.6f}."
    )


def _explain(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
    *,
    valid_at: Optional[str],
    known_at: Optional[str],
) -> MemoryReceipt:
    valid_timestamp, known_timestamp = normalize_timeline_query(
        as_of=None,
        valid_at=valid_at,
        known_at=known_at,
        now=utc_now(),
    )
    known_from_sql = _legacy_compatible_timestamp_sql("lifecycle.known_from")
    known_to_sql = _legacy_compatible_timestamp_sql("lifecycle.known_to")
    validity_from_value_sql = _timeline_validity_value_sql("valid_from")
    validity_to_value_sql = _timeline_validity_value_sql("valid_to")
    valid_from_sql = _legacy_compatible_timestamp_sql(validity_from_value_sql)
    valid_to_sql = _legacy_compatible_timestamp_sql(validity_to_value_sql)

    try:
        with closing(_connect(path)) as connection:
            connection.row_factory = sqlite3.Row
            try:
                connection.execute("BEGIN")
                row = connection.execute(
                    f"""
                    SELECT memories.*,
                           lifecycle.status AS lifecycle_status,
                           {validity_from_value_sql} AS lifecycle_valid_from,
                           {validity_to_value_sql} AS lifecycle_valid_to,
                           lifecycle.event_id AS lifecycle_event_id
                    FROM memories
                    JOIN memory_lifecycle AS lifecycle
                      ON lifecycle.memory_id = memories.id
                     AND lifecycle.scope_key = memories.scope_key
                    WHERE memories.scope_key = ?
                      AND memories.id = ?
                      AND lifecycle.status IN (?, ?)
                      AND {known_from_sql} <= ?
                      AND (lifecycle.known_to IS NULL OR {known_to_sql} > ?)
                      AND ({validity_from_value_sql} IS NULL OR {valid_from_sql} <= ?)
                      AND ({validity_to_value_sql} IS NULL OR {valid_to_sql} > ?)
                    ORDER BY lifecycle.known_from DESC, lifecycle.status ASC
                    LIMIT 1
                    """,
                    (
                        scope.scope_key,
                        memory_id,
                        MemoryStatus.ACTIVE.value,
                        MemoryStatus.SUPERSEDED.value,
                        known_timestamp,
                        known_timestamp,
                        valid_timestamp,
                        valid_timestamp,
                    ),
                ).fetchone()
                if row is None:
                    raise MemoryNotFoundError(
                        f"Memory {memory_id!r} was not found in this scope"
                    )
                memory = _receipt_memory_from_lifecycle_event(
                    connection,
                    path,
                    scope,
                    row,
                )

                lineage = _load_evidence_lineages(
                    connection,
                    path,
                    scope,
                    {memory.id: row["lifecycle_event_id"]},
                    known_timestamp,
                )[memory.id]
                evidence_memory_ids = list(lineage.memory_ids)
                evidence_event_ids = set(lineage.event_ids)
                lineage_memory_ids = [*evidence_memory_ids, memory.id]
                lineage_placeholders = ", ".join("?" for _ in lineage_memory_ids)
                event_placeholders = ", ".join("?" for _ in evidence_event_ids)
                relation_valid_from_sql = _legacy_compatible_timestamp_sql(
                    "relation.valid_from"
                )
                relation_valid_to_sql = _legacy_compatible_timestamp_sql(
                    "relation.valid_to"
                )
                relation_rows = connection.execute(
                    f"""
                    SELECT relation.*
                    FROM memory_relations AS relation
                    JOIN memory_events AS relation_event
                      ON relation_event.id = relation.event_id
                     AND relation_event.scope_key = relation.scope_key
                    WHERE relation.scope_key = ?
                      AND relation.event_id IN ({event_placeholders})
                      AND relation_event.scope_key = ?
                      AND {_legacy_compatible_timestamp_sql('relation_event.occurred_at')} <= ?
                      AND (
                          relation.valid_from IS NULL
                          OR {relation_valid_from_sql} <= ?
                      )
                      AND (
                          relation.valid_to IS NULL
                          OR {relation_valid_to_sql} > ?
                      )
                    ORDER BY {_legacy_compatible_timestamp_sql('relation_event.occurred_at')} ASC,
                             {_legacy_compatible_timestamp_sql('relation_event.created_at')} ASC,
                             relation.id ASC
                    """,
                    [
                        scope.scope_key,
                        *sorted(evidence_event_ids),
                        scope.scope_key,
                        known_timestamp,
                        valid_timestamp,
                        valid_timestamp,
                    ],
                ).fetchall()
                relations: list[MemoryRelation] = []
                lineage_memory_id_set = set(lineage_memory_ids)
                for relation_row in relation_rows:
                    if (
                        relation_row["source_id"] not in lineage_memory_id_set
                        or relation_row["target_id"] not in lineage_memory_id_set
                    ):
                        raise StorageError(
                            f"Receipt provenance in {path} has malformed relation endpoints"
                        )
                    _require_receipt_memory_scope(
                        connection,
                        path,
                        scope,
                        relation_row["source_id"],
                    )
                    _require_receipt_memory_scope(
                        connection,
                        path,
                        scope,
                        relation_row["target_id"],
                    )
                    _require_receipt_event_scope(
                        connection,
                        path,
                        scope,
                        relation_row["event_id"],
                    )
                    relation = _row_to_relation(path, relation_row, scope)
                    relations.append(relation)
                    evidence_event_ids.add(relation.event_id)

                history_rows = connection.execute(
                    f"""
                    SELECT history.*
                    FROM memory_history AS history
                    WHERE history.memory_id IN ({lineage_placeholders})
                      AND history.event_id IN ({event_placeholders})
                      AND {_legacy_compatible_timestamp_sql('history.created_at')} <= ?
                    ORDER BY {_legacy_compatible_timestamp_sql('history.created_at')} ASC,
                             history.id ASC
                    """,
                    [
                        *lineage_memory_ids,
                        *sorted(evidence_event_ids),
                        known_timestamp,
                    ],
                ).fetchall()
                history: list[MemoryHistoryEntry] = []
                for history_row in history_rows:
                    _require_receipt_memory_scope(
                        connection,
                        path,
                        scope,
                        history_row["memory_id"],
                    )
                    _require_receipt_event_scope(
                        connection,
                        path,
                        scope,
                        history_row["event_id"],
                    )
                    history_entry = _row_to_history(path, history_row)
                    history.append(history_entry)
                    evidence_event_ids.add(history_entry.event_id)

                event_placeholders = ", ".join("?" for _ in evidence_event_ids)
                event_rows = connection.execute(
                    f"""
                    SELECT *
                    FROM memory_events AS event
                    WHERE event.scope_key = ?
                      AND event.id IN ({event_placeholders})
                      AND {_legacy_compatible_timestamp_sql('event.occurred_at')} <= ?
                    ORDER BY {_legacy_compatible_timestamp_sql('event.occurred_at')} ASC,
                             {_legacy_compatible_timestamp_sql('event.created_at')} ASC,
                             event.id ASC
                    """,
                    [scope.scope_key, *sorted(evidence_event_ids), known_timestamp],
                ).fetchall()
                events = [_row_to_event(path, event_row) for event_row in event_rows]
                if any(event.scope != scope for event in events):
                    raise StorageError(
                        f"Receipt provenance in {path} crosses event scope"
                    )
                ordered_event_ids = tuple(event.id for event in events)
                if set(ordered_event_ids) != evidence_event_ids:
                    raise StorageError(
                        f"Receipt provenance in {path} has missing immutable evidence"
                    )

                receipt = MemoryReceipt(
                    memory=memory,
                    evidence_event_ids=ordered_event_ids,
                    evidence_memory_ids=tuple(evidence_memory_ids),
                    relations=tuple(relations),
                    history=tuple(history),
                    explanation=_receipt_explanation(
                        memory,
                        relations,
                        ordered_event_ids,
                    ),
                )
                connection.commit()
                return receipt
            except Exception:
                connection.rollback()
                raise
    except sqlite3.Error as error:
        raise StorageError(f"Failed to explain memory from {path}: {error}") from error
