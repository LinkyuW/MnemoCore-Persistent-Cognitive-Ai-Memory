"""Lifecycle rules shared by search projections and graph traversal."""

from __future__ import annotations

import json
from collections.abc import Callable, Hashable, Iterable, Mapping
from typing import Any

from mnemocore.agent_memory.models import MemoryRecord, MemoryStatus

# Fail-closed tie-break severity when two revisions of the same id share
# ``updated_at``: the more restrictive status always wins, so a quarantined or
# forgotten revision can never be resurrected by input order.
STATUS_SEVERITY: Mapping[MemoryStatus, int] = {
    MemoryStatus.ACTIVE: 0,
    MemoryStatus.SUPERSEDED: 1,
    MemoryStatus.CONTRADICTED: 2,
    MemoryStatus.QUARANTINED: 3,
    MemoryStatus.FORGOTTEN: 4,
}


def is_retrievable(record: MemoryRecord, *, historical: bool = False) -> bool:
    """Only time-aware callers may consider superseded records as candidates."""
    return record.status == MemoryStatus.ACTIVE or (
        historical and record.status == MemoryStatus.SUPERSEDED
    )


def latest_revision(previous: MemoryRecord, candidate: MemoryRecord) -> MemoryRecord:
    """Return the winning revision of one memory id, independent of input order.

    The newest ``updated_at`` wins. Equal timestamps fail closed on
    :data:`STATUS_SEVERITY` (``FORGOTTEN`` > ``QUARANTINED`` > ... > ``ACTIVE``)
    so a lifecycle downgrade can never be undone by caller iteration order.
    Remaining ties are broken by a total key over content, kind, confidence and
    canonical metadata, so the winner never depends on the caller's order.
    """
    if candidate.updated_at > previous.updated_at:
        return candidate
    if candidate.updated_at < previous.updated_at:
        return previous
    candidate_severity = STATUS_SEVERITY.get(candidate.status, 5)
    previous_severity = STATUS_SEVERITY.get(previous.status, 5)
    if candidate_severity != previous_severity:
        return candidate if candidate_severity > previous_severity else previous
    return candidate if _tie_key(candidate) > _tie_key(previous) else previous


def _tie_key(record: MemoryRecord) -> tuple[str, str, float, str]:
    """Total order over the fields two same-time, same-status revisions can differ in."""
    return (
        record.content,
        record.kind.value,
        float(record.confidence),
        json.dumps(record.metadata, sort_keys=True, default=str),
    )


def dedupe_latest_revisions(
    records: Iterable[MemoryRecord],
    *,
    key: Callable[[MemoryRecord], Hashable] | None = None,
) -> dict[Any, MemoryRecord]:
    """Collapse duplicate revisions, keeping the latest one per *key*.

    ``key`` defaults to the memory id; pass e.g.
    ``lambda record: (record.scope.scope_key, record.id)`` to separate scopes.
    The result never depends on the order of *records*.
    """
    key_fn: Callable[[MemoryRecord], Hashable] = key if key is not None else _by_id
    latest: dict[Any, MemoryRecord] = {}
    for record in records:
        record_key = key_fn(record)
        previous = latest.get(record_key)
        latest[record_key] = (
            record if previous is None else latest_revision(previous, record)
        )
    return latest


def _by_id(record: MemoryRecord) -> Hashable:
    return record.id


__all__ = [
    "STATUS_SEVERITY",
    "dedupe_latest_revisions",
    "is_retrievable",
    "latest_revision",
]
