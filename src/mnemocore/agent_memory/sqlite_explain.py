"""Bitemporal receipt explanation and evidence-lineage helpers for SQLite."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Mapping, Sequence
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
from .sqlite_writes import _connection_scope
from .timeline import normalize_timeline_query, parse_superseded_payload

_SQL_IN_CHUNK_SIZE = 400


def _iter_chunks(
    items: Sequence[str], size: int = _SQL_IN_CHUNK_SIZE
) -> Iterator[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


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


def _collect_upstream_dag(
    root_memory_id: str,
    edge_cache: Mapping[str, tuple[tuple[str, str], ...]],
    path: Path,
) -> tuple[set[str], set[str]]:
    visited: set[str] = set()
    active: set[str] = set()
    upstream_memory_ids: set[str] = set()
    edge_event_ids: set[str] = set()

    def visit(memory_id: str) -> None:
        if memory_id in active:
            raise StorageError(f"Memory evidence provenance in {path} contains a cycle")
        if memory_id in visited:
            return
        if len(active) >= 1000:
            raise StorageError(f"Memory evidence provenance in {path} is too deep")
        active.add(memory_id)
        for source_memory_id, event_id in edge_cache.get(memory_id, ()):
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

    return upstream_memory_ids, edge_event_ids


def _load_evidence_lineages(
    connection: sqlite3.Connection,
    path: Path,
    scope: MemoryScope,
    root_event_ids: Mapping[str, str],
    known_at: str,
    *,
    prefetched_memories: Mapping[str, MemoryRecord] | None = None,
) -> dict[str, _EvidenceLineage]:
    """Hydrate complete upstream evidence DAGs for one bitemporal knowledge view."""
    if not root_event_ids:
        return {}
    known_instant = _timestamp_from_storage(known_at, "known_at")
    memory_cache: dict[str, MemoryRecord] = {}
    if prefetched_memories:
        for mid, rec in prefetched_memories.items():
            if rec.scope != scope:
                raise StorageError(f"Receipt provenance in {path} crosses memory scope")
            memory_cache[mid] = rec
    event_cache: dict[str, MemoryEvent] = {}
    edge_cache: dict[str, tuple[tuple[str, str], ...]] = {}

    def prefetch_memories(memory_ids: set[str]) -> None:
        missing = sorted(mid for mid in memory_ids if mid not in memory_cache)
        if not missing:
            return
        for chunk in _iter_chunks(missing):
            placeholders = ", ".join("?" for _ in chunk)
            rows = connection.execute(
                f"SELECT * FROM memories WHERE id IN ({placeholders})",
                tuple(chunk),
            ).fetchall()
            for row in rows:
                record = _row_to_record(path, row)
                if record.scope != scope:
                    raise StorageError(
                        f"Receipt provenance in {path} crosses memory scope"
                    )
                memory_cache[record.id] = record
        for mid in missing:
            if mid not in memory_cache:
                raise StorageError(
                    f"Receipt provenance in {path} refers to a missing memory"
                )

    def prefetch_events(event_ids: set[str]) -> None:
        missing = sorted(eid for eid in event_ids if eid not in event_cache)
        if not missing:
            return
        for chunk in _iter_chunks(missing):
            placeholders = ", ".join("?" for _ in chunk)
            rows = connection.execute(
                f"SELECT * FROM memory_events WHERE id IN ({placeholders})",
                tuple(chunk),
            ).fetchall()
            for row in rows:
                event = _row_to_event(path, row)
                if event.scope != scope:
                    raise StorageError(
                        f"Receipt provenance in {path} crosses event scope"
                    )
                event_cache[event.id] = event
        for eid in missing:
            if eid not in event_cache:
                raise StorageError(
                    f"Receipt provenance in {path} refers to a missing event"
                )

    # Batch-validate all root memories and root events up front.
    prefetch_memories(set(root_event_ids.keys()))
    prefetch_events(set(root_event_ids.values()))
    for root_event_id in root_event_ids.values():
        if event_cache[root_event_id].occurred_at > known_instant:
            raise StorageError(
                f"Memory evidence provenance in {path} contains future root evidence"
            )

    # Batch BFS over memory_evidence edges using chunked IN queries.
    frontier: set[str] = set(root_event_ids.keys())
    while frontier:
        to_fetch = sorted(mid for mid in frontier if mid not in edge_cache)
        if not to_fetch:
            break
        raw_edges_by_mem: dict[str, list[sqlite3.Row]] = {mid: [] for mid in to_fetch}
        referenced_event_ids: set[str] = set()
        for chunk in _iter_chunks(to_fetch):
            placeholders = ", ".join("?" for _ in chunk)
            evidence_rows = connection.execute(
                f"""
                SELECT *
                FROM memory_evidence
                WHERE memory_id IN ({placeholders})
                ORDER BY created_at ASC, event_id ASC, source_memory_id ASC
                """,
                tuple(chunk),
            ).fetchall()
            for evidence in evidence_rows:
                if evidence["scope_key"] != scope.scope_key:
                    raise StorageError(
                        f"Memory evidence provenance in {path} crosses scope"
                    )
                raw_edges_by_mem[evidence["memory_id"]].append(evidence)
                referenced_event_ids.add(evidence["event_id"])

        prefetch_events(referenced_event_ids)
        referenced_source_ids: set[str] = set()
        for rows_for_mem in raw_edges_by_mem.values():
            for evidence in rows_for_mem:
                event = event_cache[evidence["event_id"]]
                if event.occurred_at <= known_instant:
                    referenced_source_ids.add(evidence["source_memory_id"])
        prefetch_memories(referenced_source_ids)

        next_frontier: set[str] = set()
        for memory_id in to_fetch:
            edges: list[tuple[str, str, datetime, datetime]] = []
            seen_edges: set[tuple[str, str]] = set()
            for evidence in raw_edges_by_mem[memory_id]:
                event = event_cache[evidence["event_id"]]
                if event.occurred_at > known_instant:
                    continue
                source_memory_id = evidence["source_memory_id"]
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
                if source_memory_id not in edge_cache:
                    next_frontier.add(source_memory_id)
            edges.sort(key=lambda item: (item[2], item[3], item[1], item[0]))
            edge_cache[memory_id] = tuple((item[0], item[1]) for item in edges)
        frontier = next_frontier

    # Validate DAG acyclicity/depth per root and gather all reachable memory IDs.
    upstream_by_root: dict[str, tuple[set[str], set[str]]] = {}
    all_reachable_memory_ids: set[str] = set()
    for root_memory_id in root_event_ids:
        upstream_memory_ids, edge_event_ids = _collect_upstream_dag(
            root_memory_id, edge_cache, path
        )
        upstream_by_root[root_memory_id] = (upstream_memory_ids, edge_event_ids)
        all_reachable_memory_ids.add(root_memory_id)
        all_reachable_memory_ids.update(upstream_memory_ids)

    # One batched chunked lookup for all REMEMBERED events across all roots.
    remembered_by_memory_id: dict[str, list[MemoryEvent]] = {}
    sorted_reachable = sorted(all_reachable_memory_ids)
    occurred_sql = _legacy_compatible_timestamp_sql("event.occurred_at")
    created_sql = _legacy_compatible_timestamp_sql("event.created_at")
    for chunk in _iter_chunks(sorted_reachable):
        placeholders = ", ".join("?" for _ in chunk)
        remembered_rows = connection.execute(
            f"""
            SELECT *
            FROM memory_events AS event
            WHERE event.scope_key = ?
              AND event.event_type = ?
              AND event.memory_id IN ({placeholders})
              AND {occurred_sql} <= ?
            ORDER BY {occurred_sql} ASC,
                     {created_sql} ASC,
                     event.id ASC
            """,
            [
                scope.scope_key,
                MemoryEventType.REMEMBERED.value,
                *chunk,
                known_at,
            ],
        ).fetchall()
        for event_row in remembered_rows:
            event = _row_to_event(path, event_row)
            if event.scope != scope:
                raise StorageError(
                    f"Memory evidence provenance in {path} crosses event scope"
                )
            event_cache[event.id] = event
            if event.memory_id is not None:
                remembered_by_memory_id.setdefault(event.memory_id, []).append(event)

    lineages: dict[str, _EvidenceLineage] = {}
    for root_memory_id, root_event_id in root_event_ids.items():
        upstream_memory_ids, edge_event_ids = upstream_by_root[root_memory_id]
        all_memory_ids = {root_memory_id, *upstream_memory_ids}
        remembered_for_root: list[MemoryEvent] = []
        remembered_memory_ids: set[str] = set()
        for mid in all_memory_ids:
            evs = remembered_by_memory_id.get(mid)
            if evs:
                remembered_memory_ids.add(mid)
                remembered_for_root.extend(evs)
        leaf_memory_ids = {mid for mid in all_memory_ids if not edge_cache.get(mid, ())}
        if not leaf_memory_ids.issubset(remembered_memory_ids):
            raise StorageError(
                f"Memory evidence provenance in {path} has missing remembered evidence"
            )

        wanted_event_ids = {
            root_event_id,
            *edge_event_ids,
            *(event.id for event in remembered_for_root),
        }
        prefetch_events(wanted_event_ids)
        wanted_events = [event_cache[event_id] for event_id in wanted_event_ids]
        wanted_events.sort(
            key=lambda event: (event.occurred_at, event.created_at, event.id)
        )
        upstream_records = [memory_cache[mid] for mid in upstream_memory_ids]
        upstream_records.sort(key=lambda record: (record.created_at, record.id))
        lineages[root_memory_id] = _EvidenceLineage(
            memory_ids=tuple(record.id for record in upstream_records),
            event_ids=tuple(event.id for event in wanted_events),
        )
    return lineages


def _resolve_restored_base_snapshot(
    connection: sqlite3.Connection,
    path: Path,
    scope: MemoryScope,
    memory_id: str,
) -> MemoryRecord:
    remembered_row = connection.execute(
        """
        SELECT *
        FROM memory_events
        WHERE scope_key = ?
          AND memory_id = ?
          AND event_type = ?
        ORDER BY occurred_at ASC, created_at ASC, id ASC
        LIMIT 1
        """,
        (scope.scope_key, memory_id, MemoryEventType.REMEMBERED.value),
    ).fetchone()
    if remembered_row is not None:
        base_event = _row_to_event(path, remembered_row)
        if base_event.scope != scope:
            raise StorageError(f"Receipt provenance in {path} crosses event scope")
        return _record_from_remembered_event(path, base_event)

    superseded_row = connection.execute(
        """
        SELECT event.*
        FROM memory_events AS event
        JOIN memory_lifecycle AS lifecycle
          ON lifecycle.event_id = event.id
         AND lifecycle.scope_key = event.scope_key
        WHERE lifecycle.scope_key = ?
          AND lifecycle.memory_id = ?
          AND event.event_type = ?
        ORDER BY lifecycle.known_from ASC, event.id ASC
        LIMIT 1
        """,
        (scope.scope_key, memory_id, MemoryEventType.SUPERSEDED.value),
    ).fetchone()
    if superseded_row is not None:
        superseded_event = _row_to_event(path, superseded_row)
        if superseded_event.scope != scope:
            raise StorageError(f"Receipt provenance in {path} crosses event scope")
        replay = parse_superseded_payload(superseded_event, path=path)
        if replay.replacement.id == memory_id:
            return replay.replacement
        if replay.source.id == memory_id:
            return replay.source

    raise StorageError(
        f"Receipt lifecycle in {path} has missing base event for restored memory"
    )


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
    elif event.event_type is MemoryEventType.RESTORED:
        if event.memory_id != timeline_record.id:
            raise StorageError(
                f"Receipt lifecycle in {path} does not match its immutable event"
            )
        snapshot = _resolve_restored_base_snapshot(
            connection, path, scope, timeline_record.id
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
        effective_from = (
            _timestamp_to_storage(supersedes.valid_from)
            if supersedes.valid_from is not None
            else "unknown"
        )
        return (
            f"Memory {memory.id} supersedes memory {supersedes.target_id} from "
            f"{effective_from} via event "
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
        with _connection_scope(path) as connection:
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
                lineage_memory_id_set = set(lineage_memory_ids)

                relation_valid_from_sql = _legacy_compatible_timestamp_sql(
                    "relation.valid_from"
                )
                relation_valid_to_sql = _legacy_compatible_timestamp_sql(
                    "relation.valid_to"
                )
                rel_event_occurred_sql = _legacy_compatible_timestamp_sql(
                    "relation_event.occurred_at"
                )
                rel_event_created_sql = _legacy_compatible_timestamp_sql(
                    "relation_event.created_at"
                )
                relation_rows_with_order: list[
                    tuple[datetime, datetime, str, sqlite3.Row]
                ] = []
                for event_chunk in _iter_chunks(sorted(evidence_event_ids)):
                    event_placeholders = ", ".join("?" for _ in event_chunk)
                    fetched_relations = connection.execute(
                        f"""
                        SELECT relation.*,
                               relation_event.occurred_at AS rel_event_occurred_at,
                               relation_event.created_at AS rel_event_created_at
                        FROM memory_relations AS relation
                        JOIN memory_events AS relation_event
                          ON relation_event.id = relation.event_id
                         AND relation_event.scope_key = relation.scope_key
                        WHERE relation.scope_key = ?
                          AND relation.event_id IN ({event_placeholders})
                          AND relation_event.scope_key = ?
                          AND {rel_event_occurred_sql} <= ?
                          AND (
                              relation.valid_from IS NULL
                              OR {relation_valid_from_sql} <= ?
                          )
                          AND (
                              relation.valid_to IS NULL
                              OR {relation_valid_to_sql} > ?
                          )
                        ORDER BY {rel_event_occurred_sql} ASC,
                                 {rel_event_created_sql} ASC,
                                 relation.id ASC
                        """,
                        [
                            scope.scope_key,
                            *event_chunk,
                            scope.scope_key,
                            known_timestamp,
                            valid_timestamp,
                            valid_timestamp,
                        ],
                    ).fetchall()
                    for relation_row in fetched_relations:
                        relation_rows_with_order.append(
                            (
                                _timestamp_from_storage(
                                    relation_row["rel_event_occurred_at"],
                                    "occurred_at",
                                ),
                                _timestamp_from_storage(
                                    relation_row["rel_event_created_at"],
                                    "created_at",
                                ),
                                str(relation_row["id"]),
                                relation_row,
                            )
                        )
                relation_rows_with_order.sort(
                    key=lambda item: (item[0], item[1], item[2])
                )

                relations: list[MemoryRelation] = []
                for _, _, _, relation_row in relation_rows_with_order:
                    source_id = relation_row["source_id"]
                    target_id = relation_row["target_id"]
                    if relation_row["relation_type"] == "derived_from":
                        if source_id not in lineage_memory_id_set:
                            raise StorageError(
                                f"Receipt provenance in {path} has malformed relation endpoints"
                            )
                    elif (
                        source_id not in lineage_memory_id_set
                        or target_id not in lineage_memory_id_set
                    ):
                        raise StorageError(
                            f"Receipt provenance in {path} has malformed relation endpoints"
                        )
                    _require_receipt_memory_scope(
                        connection,
                        path,
                        scope,
                        source_id,
                    )
                    _require_receipt_memory_scope(
                        connection,
                        path,
                        scope,
                        target_id,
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

                history_created_sql = _legacy_compatible_timestamp_sql(
                    "history.created_at"
                )
                history_rows: list[sqlite3.Row] = []
                for event_chunk in _iter_chunks(sorted(evidence_event_ids)):
                    event_placeholders = ", ".join("?" for _ in event_chunk)
                    fetched_history = connection.execute(
                        f"""
                        SELECT history.*
                        FROM memory_history AS history
                        WHERE history.event_id IN ({event_placeholders})
                          AND {history_created_sql} <= ?
                        ORDER BY {history_created_sql} ASC,
                                 history.id ASC
                        """,
                        [
                            *event_chunk,
                            known_timestamp,
                        ],
                    ).fetchall()
                    for history_row in fetched_history:
                        if history_row["memory_id"] in lineage_memory_id_set:
                            history_rows.append(history_row)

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
                history.sort(key=lambda entry: (entry.created_at, entry.id))

                event_occurred_sql = _legacy_compatible_timestamp_sql(
                    "event.occurred_at"
                )
                event_created_sql = _legacy_compatible_timestamp_sql("event.created_at")
                events: list[MemoryEvent] = []
                for event_chunk in _iter_chunks(sorted(evidence_event_ids)):
                    event_placeholders = ", ".join("?" for _ in event_chunk)
                    event_rows = connection.execute(
                        f"""
                        SELECT *
                        FROM memory_events AS event
                        WHERE event.scope_key = ?
                          AND event.id IN ({event_placeholders})
                          AND {event_occurred_sql} <= ?
                        ORDER BY {event_occurred_sql} ASC,
                                 {event_created_sql} ASC,
                                 event.id ASC
                        """,
                        [scope.scope_key, *event_chunk, known_timestamp],
                    ).fetchall()
                    for event_row in event_rows:
                        events.append(_row_to_event(path, event_row))
                if any(event.scope != scope for event in events):
                    raise StorageError(
                        f"Receipt provenance in {path} crosses event scope"
                    )
                events.sort(
                    key=lambda event: (event.occurred_at, event.created_at, event.id)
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
