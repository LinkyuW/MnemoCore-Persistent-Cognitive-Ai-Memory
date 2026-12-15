"""Every hybrid projection resolves duplicate revisions the same, order-free way."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from mnemocore.agent_memory.models import (
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
)
from mnemocore.hybrid.associative import RelationEdge, bitemporal_ppr
from mnemocore.hybrid.eligibility import dedupe_latest_revisions
from mnemocore.hybrid.graph_builder import ScopedGraphIndex
from mnemocore.hybrid.projections import rebuild_tier_projection

SCOPE = MemoryScope(user_id="u", agent_id="a", session_id="s")
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _pair() -> tuple[MemoryRecord, MemoryRecord, MemoryRecord]:
    anchor = MemoryRecord(
        id="a",
        scope=SCOPE,
        kind=MemoryKind.FACT,
        content="Alice Smith visited Berlin",
        updated_at=T0,
    )
    active = MemoryRecord(
        id="b",
        scope=SCOPE,
        kind=MemoryKind.FACT,
        content="Alice Smith likes Berlin",
        updated_at=T0,
    )
    quarantined = replace(
        active, status=MemoryStatus.QUARANTINED, updated_at=T0 + timedelta(hours=1)
    )
    return anchor, active, quarantined


@pytest.mark.parametrize("stale_last", [True, False])
def test_graph_index_ignores_a_stale_active_revision(stale_last: bool) -> None:
    anchor, active, quarantined = _pair()
    records = (
        [anchor, quarantined, active] if stale_last else [anchor, active, quarantined]
    )
    edges = ScopedGraphIndex(SCOPE).sync_records(records)
    assert all("b" not in (edge.source_id, edge.target_id) for edge in edges)


@pytest.mark.parametrize("stale_last", [True, False])
def test_tier_projection_ignores_a_stale_active_revision(stale_last: bool) -> None:
    anchor, active, quarantined = _pair()
    records = (
        [anchor, quarantined, active] if stale_last else [anchor, active, quarantined]
    )
    projection = rebuild_tier_projection(SCOPE, records)
    projected = {mid for _tier, ids in projection.tiers for mid in ids}
    assert projected == {"a"}


@pytest.mark.parametrize("stale_last", [True, False])
def test_ppr_ignores_a_stale_active_revision(stale_last: bool) -> None:
    anchor, active, quarantined = _pair()
    records = (
        [anchor, quarantined, active] if stale_last else [anchor, active, quarantined]
    )
    hits = bitemporal_ppr(
        {"a": 1.0, "b": 1.0},
        records,
        [RelationEdge(source_id="a", target_id="b", relation_type="related_to")],
        scope=SCOPE,
        valid_at=T0 + timedelta(days=1),
        known_at=T0 + timedelta(days=1),
    )
    assert "b" not in {hit.memory_id for hit in hits}
    for hit in hits:
        assert "b" not in hit.evidence_path


def test_exact_ties_resolve_independent_of_input_order() -> None:
    base = MemoryRecord(
        id="x",
        scope=SCOPE,
        kind=MemoryKind.FACT,
        content="same text",
        confidence=0.5,
        updated_at=T0,
    )
    variants = [
        base,
        replace(base, confidence=0.9),
        replace(base, kind=MemoryKind.PREFERENCE),
        replace(base, metadata={"source": "import"}),
    ]
    winners = {
        repr(dedupe_latest_revisions(order)["x"])
        for order in (variants, list(reversed(variants)), variants[1:] + variants[:1])
    }
    assert len(winners) == 1


def test_graph_index_accepts_a_one_shot_iterator() -> None:
    anchor, active, _quarantined = _pair()
    from_list = ScopedGraphIndex(SCOPE).sync_records([anchor, active])
    from_iter = ScopedGraphIndex(SCOPE).sync_records(iter([anchor, active]))
    assert len(from_iter) == len(from_list) > 0
