from __future__ import annotations

from datetime import datetime, timezone

import pytest

from mnemocore.agent_memory import MemoryKind, MemoryRecord, MemoryScope
from mnemocore.hybrid import (
    HybridRecallResult,
    PackableItem,
    estimate_tokens,
    pack_context,
)


def _scope() -> MemoryScope:
    return MemoryScope(tenant_id="acme", user_id="alice", agent_id="assistant")


def _recall_result(memory_id: str, content: str, score: float) -> HybridRecallResult:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    record = MemoryRecord(
        id=memory_id,
        scope=_scope(),
        content=content,
        kind=MemoryKind.FACT,
        created_at=now,
        updated_at=now,
        valid_from=now,
    )
    return HybridRecallResult(
        memory=record,
        lexical_score=score,
        hdv_score=score,
        score=score,
    )


def test_pack_context_enforces_token_budget_and_renders_results() -> None:
    hits = [
        _recall_result(
            "m1",
            "PostgreSQL primary runs in eu-north-1 with synchronous replication.",
            0.92,
        ),
        _recall_result(
            "m2",
            "Redis cluster handles session caching with a 30 minute TTL.",
            0.84,
        ),
        _recall_result(
            "m3",
            "Grafana dashboards monitor p95 latency across all API endpoints.",
            0.78,
        ),
    ]

    budget = 35
    packed = pack_context(hits, token_budget=budget)

    assert packed.total_tokens <= budget
    assert packed.token_budget == budget
    assert len(packed.items) == len(packed.results)
    assert len(packed.items) >= 1
    assert packed.objective_score > 0.0
    rendered = packed.render("\n")
    for item in packed.items:
        assert item.content in rendered


def test_pack_context_suppresses_near_duplicates_for_diverse_coverage() -> None:
    hits = [
        _recall_result(
            "dup1",
            "Production PostgreSQL database backups run nightly at 02:00 UTC.",
            0.95,
        ),
        _recall_result(
            "dup2",
            "Production PostgreSQL database backups run nightly at 02:00 UTC.",
            0.94,
        ),
        _recall_result(
            "dup3",
            "Production PostgreSQL database backups run nightly at 02:00 UTC!",
            0.93,
        ),
        _recall_result(
            "distinct",
            "Authentication tokens expire after 15 minutes and rotate via refresh cookies.",
            0.75,
        ),
    ]

    packed = pack_context(hits, token_budget=40, redundancy_threshold=0.85)
    selected_ids = [item.item_id for item in packed.items]

    assert "dup1" in selected_ids
    assert "distinct" in selected_ids
    assert "dup2" not in selected_ids
    assert "dup3" not in selected_ids
    assert packed.skipped_redundant >= 2
    assert packed.total_tokens <= 40


def test_pack_context_submodular_prefers_novel_information_over_overlapping_snippet() -> (
    None
):
    # Given a tight budget that fits m1 + one more item, m2 overlaps heavily
    # with m1's vocabulary while m3 covers completely new concepts at nearly the
    # same relevance score.
    items = [
        PackableItem(
            item_id="m1",
            content="Kubernetes ingress controller routes external HTTPS traffic.",
            score=0.90,
            token_cost=10,
        ),
        PackableItem(
            item_id="m2",
            content="Kubernetes ingress controller handles HTTPS routing rules.",
            score=0.72,
            token_cost=10,
        ),
        PackableItem(
            item_id="m3",
            content="Stripe webhook signatures validate billing invoice events.",
            score=0.71,
            token_cost=10,
        ),
    ]

    packed = pack_context(
        items,
        token_budget=20,
        redundancy_threshold=0.95,
        coverage_weight=0.5,
    )
    selected_ids = [item.item_id for item in packed.items]
    assert selected_ids == ["m1", "m3"]
    assert packed.total_tokens == 20


def test_pack_context_best_singleton_fallback_beats_low_value_greedy_pack() -> None:
    # A small item has high score/cost^alpha density (0.20 / 1^1 = 0.20),
    # whereas a large item has much higher total value (0.95) and uses the
    # entire budget. Best-singleton fallback (Lin & Bilmes 2010) guarantees the
    # high-value singleton wins.
    items = [
        PackableItem(
            item_id="tiny",
            content="ok",
            score=0.20,
            token_cost=1,
        ),
        PackableItem(
            item_id="big_authoritative",
            content="Complete architecture decision record detailing PostgreSQL sharding keys and failover.",
            score=0.95,
            token_cost=10,
        ),
    ]

    packed = pack_context(items, token_budget=10, alpha=1.0, coverage_weight=0.1)
    assert [item.item_id for item in packed.items] == ["big_authoritative"]
    assert packed.total_tokens == 10


def test_pack_context_handles_empty_dedup_ids_and_validation() -> None:
    empty = pack_context([], token_budget=100)
    assert empty.items == ()
    assert empty.total_tokens == 0
    assert empty.render() == ""

    # Duplicate item_ids are deduplicated keeping first occurrence.
    dup_id_items = [
        PackableItem(
            item_id="same", content="First version of fact.", score=0.9, token_cost=5
        ),
        PackableItem(
            item_id="same", content="Second version ignored.", score=0.5, token_cost=5
        ),
    ]
    packed = pack_context(dup_id_items, token_budget=50)
    assert len(packed.items) == 1
    assert packed.items[0].content == "First version of fact."

    # All items over budget yields empty selection and counts skips.
    too_big = [
        PackableItem(item_id="huge", content="x" * 200, score=0.9, token_cost=50)
    ]
    over = pack_context(too_big, token_budget=10)
    assert over.items == ()
    assert over.skipped_over_budget == 1

    with pytest.raises(ValueError, match="token_budget"):
        pack_context([], token_budget=0)
    with pytest.raises(ValueError, match="redundancy_threshold"):
        pack_context([], token_budget=10, redundancy_threshold=0.0)
    with pytest.raises(ValueError, match="alpha"):
        pack_context([], token_budget=10, alpha=-1.0)
    with pytest.raises(TypeError, match="HybridRecallResult or PackableItem"):
        pack_context(["not-a-valid-item"], token_budget=10)  # type: ignore[list-item]

    assert estimate_tokens("") == 1
    assert estimate_tokens("hello world") >= 2
