from __future__ import annotations

import itertools
import math
from datetime import datetime, timezone

import pytest

from mnemocore.agent_memory import MemoryKind, MemoryRecord, MemoryScope
from mnemocore.hybrid import (
    HybridRecallResult,
    PackableItem,
    estimate_tokens,
    pack_context,
)
from mnemocore.hybrid.context_packer import (
    compute_idf_term_weights,
    evaluate_packed_utility,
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
    # A small item has high score/cost^alpha density, whereas a large item has
    # higher total utility and uses the entire budget. Best-singleton fallback
    # (Lin & Bilmes 2010) guarantees the high-value singleton wins.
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
    assert evaluate_packed_utility([]) == 0.0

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
    with pytest.raises(ValueError, match="coverage_weight"):
        pack_context([], token_budget=10, coverage_weight=-0.1)
    with pytest.raises(ValueError, match="term_weights"):
        pack_context([], token_budget=10, term_weights={"alpha": -0.5})
    with pytest.raises(TypeError, match="HybridRecallResult or PackableItem"):
        pack_context(["not-a-valid-item"], token_budget=10)  # type: ignore[list-item]

    assert estimate_tokens("") == 1
    assert estimate_tokens("hello world") >= 2


def test_set_utility_is_exact_and_permutation_invariant() -> None:
    # Regression test for order-dependence bug (alpha + alpha beta gamma delta):
    # F(S) = (0.5 + 0.5) + 0.35 * (sqrt(2) + 3 * sqrt(1)) = 2.5449747468...
    short = PackableItem(item_id="s", content="alpha", score=0.5, token_cost=2)
    long = PackableItem(
        item_id="l", content="alpha beta gamma delta", score=0.5, token_cost=6
    )

    fwd_util = evaluate_packed_utility([short, long], coverage_weight=0.35)
    rev_util = evaluate_packed_utility([long, short], coverage_weight=0.35)
    expected = 1.0 + 0.35 * (math.sqrt(2) + 3.0)

    assert math.isclose(fwd_util, expected, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(rev_util, expected, rel_tol=1e-12, abs_tol=1e-12)

    packed_fwd = pack_context(
        [short, long], token_budget=20, coverage_weight=0.35, redundancy_threshold=1.0
    )
    packed_rev = pack_context(
        [long, short], token_budget=20, coverage_weight=0.35, redundancy_threshold=1.0
    )
    assert math.isclose(packed_fwd.objective_score, round(expected, 6), abs_tol=1e-6)
    assert packed_fwd.objective_score == packed_rev.objective_score

    # Verify all 24 permutations of a 4-item pool yield identical utility and selection.
    pool = [
        PackableItem("a", "alpha beta", score=0.60, token_cost=4),
        PackableItem("b", "beta gamma delta", score=0.55, token_cost=5),
        PackableItem("c", "epsilon zeta", score=0.50, token_cost=3),
        PackableItem("d", "alpha epsilon theta", score=0.45, token_cost=5),
    ]
    idf_weights = compute_idf_term_weights(pool, query="alpha theta")
    baseline_pack = pack_context(
        pool,
        token_budget=12,
        coverage_weight=0.35,
        term_weights=idf_weights,
        redundancy_threshold=1.0,
    )
    baseline_util = evaluate_packed_utility(
        pool, coverage_weight=0.35, term_weights=idf_weights
    )

    for perm in itertools.permutations(pool):
        util = evaluate_packed_utility(
            perm, coverage_weight=0.35, term_weights=idf_weights
        )
        assert math.isclose(util, baseline_util, rel_tol=1e-12, abs_tol=1e-12)
        packed_perm = pack_context(
            perm,
            token_budget=12,
            coverage_weight=0.35,
            term_weights=idf_weights,
            redundancy_threshold=1.0,
        )
        assert [item.item_id for item in packed_perm.items] == [
            item.item_id for item in baseline_pack.items
        ]
        assert packed_perm.objective_score == baseline_pack.objective_score


def test_set_utility_satisfies_monotone_diminishing_returns() -> None:
    a1 = PackableItem("a1", "postgres primary failover wal", score=0.6, token_cost=5)
    a2 = PackableItem(
        "a2", "postgres standby streaming replica", score=0.5, token_cost=5
    )
    a3 = PackableItem("a3", "redis cache eviction ttl", score=0.4, token_cost=5)
    cand = PackableItem(
        "x", "postgres failover replica latency", score=0.7, token_cost=5
    )

    weights = compute_idf_term_weights([a1, a2, a3, cand], query="postgres failover")
    subset_a = [a1]
    subset_b = [a1, a2, a3]

    delta_a = evaluate_packed_utility(
        [*subset_a, cand], coverage_weight=0.35, term_weights=weights
    ) - evaluate_packed_utility(subset_a, coverage_weight=0.35, term_weights=weights)
    delta_b = evaluate_packed_utility(
        [*subset_b, cand], coverage_weight=0.35, term_weights=weights
    ) - evaluate_packed_utility(subset_b, coverage_weight=0.35, term_weights=weights)

    assert delta_a > 0.0
    assert delta_b > 0.0
    assert delta_a >= delta_b


def test_pack_context_meets_submodular_optimality_guarantee_vs_bruteforce() -> None:
    items = [
        PackableItem("i1", "gateway tls proxy timeout", score=0.80, token_cost=4),
        PackableItem(
            "i2", "gateway circuit breaker upstream", score=0.75, token_cost=4
        ),
        PackableItem("i3", "postgres wal backup retention", score=0.72, token_cost=4),
        PackableItem("i4", "canary rollback error threshold", score=0.68, token_cost=3),
        PackableItem("i5", "telemetry trace span sampling", score=0.65, token_cost=3),
        PackableItem(
            "i6",
            "comprehensive gateway postgres canary telemetry architecture",
            score=0.95,
            token_cost=10,
        ),
    ]
    weights = compute_idf_term_weights(items, query="gateway postgres telemetry")
    threshold = 1.0 - (1.0 / math.e)

    for budget, alpha in ((8, 0.0), (10, 0.5), (11, 1.0)):
        opt_obj = 0.0
        for r in range(1, len(items) + 1):
            for combo in itertools.combinations(items, r):
                if sum(it.token_cost or 0 for it in combo) <= budget:
                    val = evaluate_packed_utility(
                        combo, coverage_weight=0.35, term_weights=weights
                    )
                    opt_obj = max(opt_obj, val)

        packed = pack_context(
            items,
            token_budget=budget,
            alpha=alpha,
            coverage_weight=0.35,
            term_weights=weights,
            redundancy_threshold=1.0,
        )
        assert packed.total_tokens <= budget
        assert packed.objective_score >= threshold * opt_obj - 1e-6


def test_compute_idf_term_weights_normalizes_and_boosts_query_terms() -> None:
    pool = [
        "common token appears everywhere alpha",
        "common token appears everywhere beta",
        "common token appears everywhere raresignal",
    ]
    weights = compute_idf_term_weights(pool, query="raresignal")
    assert math.isclose(sum(weights.values()) / len(weights), 1.0, rel_tol=1e-9)
    assert weights["raresignal"] > weights["alpha"] > weights["common"]


_NEAR_DUP_ITEMS = (
    PackableItem(
        "A", "alpha beta gamma delta epsilon zeta eta", score=0.9, token_cost=7
    ),
    PackableItem("X", "redis cache eviction ttl policy", score=0.8, token_cost=5),
    PackableItem(
        "A2", "alpha beta gamma delta epsilon zeta eta theta", score=0.7, token_cost=8
    ),
)


def test_near_duplicate_of_earlier_selection_is_excluded() -> None:
    packed = pack_context(list(_NEAR_DUP_ITEMS), token_budget=100)

    ids = {item.item_id for item in packed.items}
    assert {"A", "X"} <= ids
    assert "A2" not in ids
    assert packed.skipped_redundant == 1


def test_pack_result_is_invariant_to_input_order() -> None:
    results = {
        frozenset(
            item.item_id for item in pack_context(list(perm), token_budget=100).items
        )
        for perm in itertools.permutations(_NEAR_DUP_ITEMS)
    }

    assert results == {frozenset({"A", "X"})}
