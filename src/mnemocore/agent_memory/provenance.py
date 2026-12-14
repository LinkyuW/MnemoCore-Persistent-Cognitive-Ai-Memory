"""OWASP ASI06 provenance tracking, monotonic taint propagation, and quarantine forensics.

Provides:
- ``SourceTrust`` ordered trust levels and fail-closed extraction helpers.
- ``Provenance`` immutable metadata carrier preventing trust laundering and
  authority collapse (preserving source caveats and ancestry across derivations).
- ``derive_provenance`` monotonic minimum-rank derivation helper.
- ``DownstreamBlastRadius`` cycle-safe BFS blast-radius inspection.
- SQLite quarantine / restore / downstream-trace storage operations keeping
  ``SCHEMA_VERSION == 3`` unchanged.
"""

from __future__ import annotations

import json
import sqlite3
import unicodedata
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Optional
from uuid import uuid4

from .errors import (
    MemoryConflictError,
    MemoryNotFoundError,
    StorageError,
    ValidationError,
)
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
from .sqlite_codecs import _row_to_record, _timestamp_to_storage
from .sqlite_writes import (
    _canonical_json,
    _connect,
    _connection_scope,
    _remember_on_conn,
)

MAX_ORIGIN_LENGTH = 256
MAX_CAVEAT_COUNT = 64
MAX_CAVEAT_LENGTH = 512


class SourceTrust(str, Enum):
    """Ordered trust levels for memory provenance (lowest rank = least trusted)."""

    EXTERNAL_UNTRUSTED = "external_untrusted"
    TOOL_OUTPUT = "tool_output"
    DERIVED_SUMMARY = "derived_summary"
    VERIFIED_CODE = "verified_code"
    USER_DIRECT = "user_direct"

    @property
    def rank(self) -> int:
        return _SOURCE_TRUST_RANKS[self]


_SOURCE_TRUST_RANKS: dict[SourceTrust, int] = {
    SourceTrust.EXTERNAL_UNTRUSTED: 1,
    SourceTrust.TOOL_OUTPUT: 2,
    SourceTrust.DERIVED_SUMMARY: 2,
    SourceTrust.VERIFIED_CODE: 3,
    SourceTrust.USER_DIRECT: 4,
}


def _has_control_or_format(text: str) -> bool:
    return any(unicodedata.category(ch) in ("Cc", "Cf") for ch in text)


def _sanitize_untrusted_provenance_text(value: str, max_length: int) -> str | None:
    """Fail-closed sanitizer for untrusted stored provenance fields (from_mapping)."""
    escaped = value.replace("\r\n", "\\n").replace("\r", "\\n").replace("\n", "\\n")
    cleaned = "".join(
        ch for ch in escaped if unicodedata.category(ch) not in ("Cc", "Cf")
    ).strip()
    if not cleaned:
        return None
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length]
    return cleaned


def _dedupe_non_blank_strings(values: Sequence[Any]) -> tuple[str, ...]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for raw in values:
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if not cleaned or cleaned in seen_set:
            continue
        seen_set.add(cleaned)
        seen.append(cleaned)
    return tuple(seen)


@dataclass(frozen=True, slots=True)
class Provenance:
    """Immutable provenance envelope stored under ``record.metadata['provenance']``.

    ``attested`` is True only when the record entered through a
    ``signing_key``-verified bundle import or was minted by
    ``remember_derived``; caller-asserted provenance is rejected on every
    write path, so ``attested`` can never be forged by request metadata.
    """

    source_trust: SourceTrust
    derived_from: tuple[str, ...] = ()
    origin: str | None = None
    caveats: tuple[str, ...] = ()
    attested: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.source_trust, SourceTrust):
            try:
                coerced = SourceTrust(str(self.source_trust))
            except ValueError as error:
                raise ValidationError(
                    f"source_trust must be a valid SourceTrust, got {self.source_trust!r}"
                ) from error
            object.__setattr__(self, "source_trust", coerced)

        if not isinstance(self.attested, bool):
            raise ValidationError("attested must be a bool")

        if not isinstance(self.derived_from, Sequence) or isinstance(
            self.derived_from, (str, bytes)
        ):
            raise ValidationError("derived_from must be a sequence of strings")
        normalized_sources: list[str] = []
        source_seen: set[str] = set()
        for item in self.derived_from:
            if not isinstance(item, str) or not item.strip():
                raise ValidationError("derived_from entries must be non-blank strings")
            cleaned = item.strip()
            if cleaned not in source_seen:
                source_seen.add(cleaned)
                normalized_sources.append(cleaned)
        object.__setattr__(self, "derived_from", tuple(normalized_sources))

        if self.origin is not None:
            if not isinstance(self.origin, str):
                raise ValidationError("origin must be a string or None")
            cleaned_origin = self.origin.strip()
            if cleaned_origin:
                if len(cleaned_origin) > MAX_ORIGIN_LENGTH:
                    raise ValidationError(
                        f"origin must be at most {MAX_ORIGIN_LENGTH} characters"
                    )
                if _has_control_or_format(cleaned_origin):
                    raise ValidationError(
                        "origin must not contain control or format characters"
                    )
            object.__setattr__(
                self, "origin", cleaned_origin if cleaned_origin else None
            )

        if not isinstance(self.caveats, Sequence) or isinstance(
            self.caveats, (str, bytes)
        ):
            raise ValidationError("caveats must be a sequence of strings")
        normalized_caveats: list[str] = []
        caveat_seen: set[str] = set()
        for item in self.caveats:
            if not isinstance(item, str) or not item.strip():
                raise ValidationError("caveats entries must be non-blank strings")
            cleaned = item.strip()
            if len(cleaned) > MAX_CAVEAT_LENGTH:
                raise ValidationError(
                    f"caveats entries must be at most {MAX_CAVEAT_LENGTH} characters"
                )
            if _has_control_or_format(cleaned):
                raise ValidationError(
                    "caveats entries must not contain control or format characters"
                )
            if cleaned not in caveat_seen:
                caveat_seen.add(cleaned)
                normalized_caveats.append(cleaned)
        if len(normalized_caveats) > MAX_CAVEAT_COUNT:
            raise ValidationError(
                f"caveats must contain at most {MAX_CAVEAT_COUNT} entries"
            )
        object.__setattr__(self, "caveats", tuple(normalized_caveats))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_trust": self.source_trust.value,
            "derived_from": list(self.derived_from),
            "origin": self.origin,
            "caveats": list(self.caveats),
            "attested": self.attested,
        }

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> Provenance:
        """Parse a provenance mapping, failing closed to ``EXTERNAL_UNTRUSTED``."""
        if not isinstance(mapping, Mapping):
            return cls(source_trust=SourceTrust.EXTERNAL_UNTRUSTED)

        raw_trust = mapping.get("source_trust")
        if isinstance(raw_trust, SourceTrust):
            trust = raw_trust
        elif isinstance(raw_trust, str):
            try:
                trust = SourceTrust(raw_trust.strip())
            except ValueError:
                trust = SourceTrust.EXTERNAL_UNTRUSTED
        else:
            trust = SourceTrust.EXTERNAL_UNTRUSTED

        raw_derived = mapping.get("derived_from", ())
        derived_from: tuple[str, ...]
        if isinstance(raw_derived, Sequence) and not isinstance(
            raw_derived, (str, bytes)
        ):
            derived_from = _dedupe_non_blank_strings(raw_derived)
        else:
            derived_from = ()

        raw_origin = mapping.get("origin")
        origin = (
            _sanitize_untrusted_provenance_text(raw_origin, MAX_ORIGIN_LENGTH)
            if isinstance(raw_origin, str)
            else None
        )

        raw_caveats = mapping.get("caveats", ())
        caveats_list: list[str] = []
        if isinstance(raw_caveats, Sequence) and not isinstance(
            raw_caveats, (str, bytes)
        ):
            seen_caveats: set[str] = set()
            for item in raw_caveats:
                if not isinstance(item, str):
                    continue
                sanitized = _sanitize_untrusted_provenance_text(item, MAX_CAVEAT_LENGTH)
                if sanitized is None or sanitized in seen_caveats:
                    continue
                seen_caveats.add(sanitized)
                caveats_list.append(sanitized)
                if len(caveats_list) >= MAX_CAVEAT_COUNT:
                    break
        caveats = tuple(caveats_list)

        raw_attested = mapping.get("attested", False)
        attested = raw_attested if isinstance(raw_attested, bool) else False

        return cls(
            source_trust=trust,
            derived_from=derived_from,
            origin=origin,
            caveats=caveats,
            attested=attested,
        )


def extract_provenance(record: MemoryRecord) -> Provenance | None:
    """Extract ``Provenance`` from ``record.metadata``, failing closed if malformed."""
    if not isinstance(record, MemoryRecord):
        raise TypeError("record must be a MemoryRecord")
    if "provenance" not in record.metadata:
        return None
    raw = record.metadata["provenance"]
    if raw is None:
        return None
    if isinstance(raw, Provenance):
        return raw
    if not isinstance(raw, Mapping):
        return Provenance(source_trust=SourceTrust.EXTERNAL_UNTRUSTED)
    return Provenance.from_mapping(raw)


def extract_trust(
    record: MemoryRecord,
    *,
    default: SourceTrust = SourceTrust.EXTERNAL_UNTRUSTED,
) -> SourceTrust:
    """Return ``record`` trust level, failing closed to ``EXTERNAL_UNTRUSTED``."""
    if not isinstance(default, SourceTrust):
        raise ValidationError("default must be a SourceTrust")
    provenance = extract_provenance(record)
    if provenance is None:
        return default
    return provenance.source_trust


def derive_provenance(
    sources: Sequence[MemoryRecord],
    *,
    requested_trust: SourceTrust = SourceTrust.DERIVED_SUMMARY,
    origin: str | None = None,
    extra_caveats: Sequence[str] = (),
) -> Provenance:
    """Compute monotonic derived provenance without trust laundering or caveat loss.

    The effective trust is never higher than the minimum trust rank across
    ``requested_trust`` and every source record's extracted trust. All source
    caveats and ``extra_caveats`` are preserved and deduplicated.
    """
    if not isinstance(requested_trust, SourceTrust):
        raise ValidationError("requested_trust must be a SourceTrust")
    if isinstance(extra_caveats, (str, bytes)) or not isinstance(
        extra_caveats, Sequence
    ):
        raise ValidationError("extra_caveats must be a sequence of strings")
    if isinstance(sources, (str, bytes)) or not isinstance(sources, Sequence):
        raise ValidationError("sources must be a sequence of MemoryRecord instances")

    source_list = tuple(sources)
    if not source_list:
        raise ValidationError(
            "sources must be a non-empty sequence of MemoryRecord instances"
        )
    derived_ids: list[str] = []
    seen_ids: set[str] = set()
    source_trusts: list[SourceTrust] = []
    caveats: list[str] = []
    seen_caveats: set[str] = set()

    for source in source_list:
        if not isinstance(source, MemoryRecord):
            raise TypeError("sources must contain only MemoryRecord instances")
        if source.id not in seen_ids:
            seen_ids.add(source.id)
            derived_ids.append(source.id)
        prov = extract_provenance(source)
        trust = (
            prov.source_trust if prov is not None else SourceTrust.EXTERNAL_UNTRUSTED
        )
        source_trusts.append(trust)
        if prov is not None:
            for caveat in prov.caveats:
                if caveat not in seen_caveats:
                    seen_caveats.add(caveat)
                    caveats.append(caveat)

    for raw_caveat in extra_caveats:
        if not isinstance(raw_caveat, str) or not raw_caveat.strip():
            raise ValidationError("extra_caveats entries must be non-blank strings")
        cleaned = raw_caveat.strip()
        if cleaned not in seen_caveats:
            seen_caveats.add(cleaned)
            caveats.append(cleaned)

    effective_trust = requested_trust
    if source_trusts:
        # Canonical tie-break: equal ranks (e.g. TOOL_OUTPUT vs DERIVED_SUMMARY)
        # resolve by enum name so the persisted label never depends on input order.
        min_source_trust = min(source_trusts, key=lambda t: (t.rank, t.name))
        if min_source_trust.rank < requested_trust.rank:
            effective_trust = min_source_trust

    return Provenance(
        source_trust=effective_trust,
        derived_from=tuple(derived_ids),
        origin=origin,
        caveats=tuple(caveats),
    )


@dataclass(frozen=True, slots=True)
class DownstreamBlastRadius:
    """Transitive derivation blast radius rooted at one memory ID."""

    root_id: str
    affected_ids: tuple[str, ...]
    depth_by_id: Mapping[str, int]
    active_affected_ids: tuple[str, ...]
    quarantined_affected_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "affected_ids", tuple(self.affected_ids))
        object.__setattr__(self, "active_affected_ids", tuple(self.active_affected_ids))
        object.__setattr__(
            self, "quarantined_affected_ids", tuple(self.quarantined_affected_ids)
        )
        object.__setattr__(
            self,
            "depth_by_id",
            MappingProxyType({str(k): int(v) for k, v in self.depth_by_id.items()}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_id": self.root_id,
            "affected_ids": list(self.affected_ids),
            "depth_by_id": dict(self.depth_by_id),
            "active_affected_ids": list(self.active_affected_ids),
            "quarantined_affected_ids": list(self.quarantined_affected_ids),
        }


def _compute_blast_radius_from_graph(
    root: str,
    status_by_id: Mapping[str, MemoryStatus],
    children_by_parent: Mapping[str, set[str]],
) -> DownstreamBlastRadius:
    visited: set[str] = {root}
    depth_by_id: dict[str, int] = {}
    queue: deque[tuple[str, int]] = deque([(root, 0)])

    while queue:
        current, depth = queue.popleft()
        for child_id in sorted(children_by_parent.get(current, ())):
            if child_id in visited:
                continue
            visited.add(child_id)
            next_depth = depth + 1
            depth_by_id[child_id] = next_depth
            queue.append((child_id, next_depth))

    ordered_ids = tuple(
        sorted(depth_by_id.keys(), key=lambda mid: (depth_by_id[mid], mid))
    )
    active_ids = tuple(
        mid for mid in ordered_ids if status_by_id.get(mid) is MemoryStatus.ACTIVE
    )
    quarantined_ids = tuple(
        mid for mid in ordered_ids if status_by_id.get(mid) is MemoryStatus.QUARANTINED
    )
    return DownstreamBlastRadius(
        root_id=root,
        affected_ids=ordered_ids,
        depth_by_id=depth_by_id,
        active_affected_ids=active_ids,
        quarantined_affected_ids=quarantined_ids,
    )


def compute_blast_radius(
    root_id: str,
    records: Sequence[MemoryRecord],
    *,
    relation_edges: Sequence[tuple[str, str]] = (),
) -> DownstreamBlastRadius:
    """Run cycle-safe BFS from ``root_id`` across provenance and relation edges.

    ``relation_edges`` are ``(derived_memory_id, source_memory_id)`` pairs;
    both ``derived_from`` and ``supersedes`` relations follow this convention,
    so a superseded source's blast radius includes its replacement.
    """
    if not isinstance(root_id, str) or not root_id.strip():
        raise ValidationError("root_id must be a non-empty string")
    root = root_id.strip()

    status_by_id: dict[str, MemoryStatus] = {}
    children_by_parent: dict[str, set[str]] = {}

    for rec in records:
        status_by_id[rec.id] = rec.status
        prov = extract_provenance(rec)
        if prov is not None:
            for parent_id in prov.derived_from:
                children_by_parent.setdefault(parent_id, set()).add(rec.id)

    for derived_id, source_id in relation_edges:
        children_by_parent.setdefault(source_id, set()).add(derived_id)

    return _compute_blast_radius_from_graph(root, status_by_id, children_by_parent)


MAX_QUARANTINE_REASON_LENGTH = 1000


def _sanitize_quarantine_reason(reason: Any) -> Optional[str]:
    """Normalize a quarantine/restore reason, failing closed on abuse.

    - non-string (and non-None) values are rejected;
    - Unicode control/format characters (categories ``Cc`` and ``Cf``) are
      rejected so reasons cannot forge log/terminal output or inject bidi
      overrides;
    - the value is stripped and hard-capped at ``MAX_QUARANTINE_REASON_LENGTH``;
    - blank strings normalize to ``None`` exactly like ``None`` (the same
      normalization ``_restore`` applies), so "" and None are interchangeable.
    """
    if reason is None:
        return None
    if not isinstance(reason, str):
        raise ValidationError("reason must be a string or None")
    if _has_control_or_format(reason):
        raise ValidationError("reason must not contain control or format characters")
    cleaned = reason.strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_QUARANTINE_REASON_LENGTH:
        cleaned = cleaned[:MAX_QUARANTINE_REASON_LENGTH]
    return cleaned


def _quarantine(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
    *,
    reason: str,
) -> MemoryRecord:
    """Quarantine an ACTIVE memory, removing it from FTS while keeping audit history."""
    if not isinstance(memory_id, str) or not memory_id.strip():
        raise ValidationError("memory_id must be a non-empty string")
    memory_id = memory_id.strip()
    clean_reason = _sanitize_quarantine_reason(reason)
    if clean_reason is None:
        raise ValidationError("reason must be a non-empty string")

    try:
        with _connection_scope(path, connect_fn=_connect) as connection:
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
                if record.status is not MemoryStatus.ACTIVE:
                    raise ValidationError(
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
                connection.execute(
                    """
                    DELETE FROM memory_fts
                    WHERE memory_id = ?
                      AND EXISTS (
                        SELECT 1 FROM memories AS m
                        WHERE m.scope_key = ? AND m.id = memory_fts.memory_id
                      )
                      AND (
                        SELECT COUNT(DISTINCT m2.scope_key) FROM memories AS m2
                        WHERE m2.id = memory_fts.memory_id
                      ) = 1
                    """,
                    (memory_id, scope.scope_key),
                )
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
                connection.commit()
                return result
            except Exception:
                connection.rollback()
                raise
    except sqlite3.Error as error:
        raise StorageError(f"Failed to quarantine memory in {path}: {error}") from error


def _restore(
    path: Path,
    scope: MemoryScope,
    memory_id: str,
    *,
    reason: Optional[str] = None,
) -> MemoryRecord:
    """Restore a QUARANTINED memory back to ACTIVE and re-index it in FTS."""
    if not isinstance(memory_id, str) or not memory_id.strip():
        raise ValidationError("memory_id must be a non-empty string")
    memory_id = memory_id.strip()
    clean_reason = _sanitize_quarantine_reason(reason)

    try:
        with _connection_scope(path, connect_fn=_connect) as connection:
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
                if record.status is not MemoryStatus.QUARANTINED:
                    raise ValidationError(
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
                connection.execute(
                    """
                    DELETE FROM memory_fts
                    WHERE memory_id = ?
                      AND EXISTS (
                        SELECT 1 FROM memories AS m
                        WHERE m.scope_key = ? AND m.id = memory_fts.memory_id
                      )
                      AND (
                        SELECT COUNT(DISTINCT m2.scope_key) FROM memories AS m2
                        WHERE m2.id = memory_fts.memory_id
                      ) = 1
                    """,
                    (memory_id, scope.scope_key),
                )
                connection.execute(
                    """
                    INSERT INTO memory_fts (memory_id, content)
                    SELECT ?, ?
                    WHERE NOT EXISTS (
                        SELECT 1 FROM memory_fts WHERE memory_id = ?
                    )
                    """,
                    (memory_id, record.content, memory_id),
                )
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
                connection.commit()
                return result
            except Exception:
                connection.rollback()
                raise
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
        with _connection_scope(path, connect_fn=_connect) as connection:
            connection.row_factory = sqlite3.Row
            try:
                connection.execute("BEGIN IMMEDIATE")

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
                        connection.commit()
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
                        raise ValidationError(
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
                connection.commit()
                return created
            except Exception:
                connection.rollback()
                raise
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
        with _connection_scope(path, connect_fn=_connect) as connection:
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


__all__ = [
    "DownstreamBlastRadius",
    "Provenance",
    "SourceTrust",
    "compute_blast_radius",
    "derive_provenance",
    "extract_provenance",
    "extract_trust",
]
