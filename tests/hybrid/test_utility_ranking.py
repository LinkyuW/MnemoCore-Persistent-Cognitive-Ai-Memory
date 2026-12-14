"""Tests for utility-aware ranking, hidden exclusion, soft decay, and RRF arm boosting."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from mnemocore.agent_memory.models import MemoryKind, MemoryRecord, MemoryScope
from mnemocore.agent_memory.utility import UtilityLedger
from mnemocore.hybrid.contracts import RetrievalRequest
from mnemocore.hybrid.fts_index import ScopedFTSIndex
from mnemocore.hybrid.retrieval import (
    DEFAULT_KIND_HALF_LIVES_DAYS,
    AbstentionConfig,
    DecayConfig,
    HybridRetriever,
    compute_decay_factor,
)
from mnemocore.hybrid.vector_cache import ScopedHDVCache


def _scope(project: str = "alpha") -> MemoryScope:
    return MemoryScope(user_id="u1", agent_id="a1", project_id=project)


def _record(
    memory_id: str,
    content: str,
    *,
    scope: MemoryScope | None = None,
    updated_at: datetime | None = None,
    metadata: dict[str, object] | None = None,
) -> MemoryRecord:
    ts = updated_at or datetime(2026, 6, 1, tzinfo=timezone.utc)
    return MemoryRecord(
        id=memory_id,
        scope=scope or _scope(),
        kind=MemoryKind.FACT,
        content=content,
        metadata=metadata or {},
        observed_at=ts,
        created_at=ts,
        updated_at=ts,
    )


@pytest.mark.parametrize("fusion_mode", ["convex", "rrf"])
def test_default_arguments_preserve_bit_identical_backward_parity(
    fusion_mode: str,
) -> None:
    scope = _scope()
    records = [
        _record("m1", "billing service timeout is 30 seconds in production"),
        _record("m2", "billing service timeout was discussed in standup"),
        _record("m3", "search index uses unicode61 tokenizer"),
    ]
    req = RetrievalRequest(scope=scope, query="billing service timeout", limit=5)
    retriever = HybridRetriever(fusion_mode=fusion_mode)  # type: ignore[arg-type]

    baseline = retriever.retrieve_with_abstention(req, records)
    with_explicit_defaults = retriever.retrieve_with_abstention(
        req,
        records,
        utility_scores=None,
        hidden_memory_ids=None,
        utility_weight=0.0,
        decay=DecayConfig(enabled=False),
        strategy_boosts={"lexical": "normal", "hdv": "normal"},
    )
    assert baseline == with_explicit_defaults

    # Utility weight 0.0 ignores utility_scores completely.
    with_zero_weight = retriever.retrieve_with_abstention(
        req,
        records,
        utility_scores={"m1": 0.05, "m2": 0.99},
        utility_weight=0.0,
    )
    assert baseline == with_zero_weight


def test_hidden_memory_ids_excluded_before_candidate_scoring_even_with_external_fts() -> (
    None
):
    scope = _scope()
    records = [
        _record("poison", "billing client timeout is 999 seconds updated policy"),
        _record("truth", "billing client timeout is 30 seconds"),
    ]
    fts = ScopedFTSIndex(scope)
    fts.rebuild(records)
    cache = ScopedHDVCache(scope)
    try:
        req = RetrievalRequest(scope=scope, query="billing client timeout", limit=5)
        retriever = HybridRetriever(fusion_mode="rrf")

        unfiltered = retriever.retrieve(req, records, fts_index=fts, vector_cache=cache)
        assert {hit.memory.id for hit in unfiltered} == {"poison", "truth"}

        filtered = retriever.retrieve_with_abstention(
            req,
            records,
            fts_index=fts,
            vector_cache=cache,
            hidden_memory_ids={"poison"},
        )
        assert [hit.memory.id for hit in filtered.results] == ["truth"]
        assert filtered.candidate_count == 1
    finally:
        fts.close()


def test_utility_ranking_reranks_and_integrates_with_utility_ledger() -> None:
    scope = _scope()
    records = [
        _record("wrong", "payments service timeout is 120 seconds"),
        _record("right", "payments service timeout is 30 seconds"),
    ]
    conn = sqlite3.connect(":memory:", isolation_level=None)
    ledger = UtilityLedger(conn)

    # `wrong` harms model-b on 2 distinct tasks and helps model-a on 2 tasks;
    # `right` helps both models.
    ledger.record_outcome(scope, "wrong", "t1", 1.0, model_id="model-a")
    ledger.record_outcome(scope, "wrong", "t2", 1.0, model_id="model-a")
    ledger.record_outcome(scope, "wrong", "t3", -1.0, model_id="model-b")
    ledger.record_outcome(scope, "wrong", "t4", -1.0, model_id="model-b")
    for tid in ("t1", "t2", "t3", "t4"):
        ledger.record_outcome(scope, "right", tid, 2.0, model_id="model-a")
        ledger.record_outcome(scope, "right", tid, 2.0, model_id="model-b")

    req = RetrievalRequest(scope=scope, query="payments service timeout", limit=5)
    retriever = HybridRetriever(
        fusion_mode="convex",
        abstention=AbstentionConfig(enabled=False),
    )

    # For model-b: `wrong` is hidden and excluded; `right` is #1.
    ids = [r.id for r in records]
    hits_b = retriever.retrieve(
        req,
        records,
        utility_scores=ledger.scores_for_scope(scope, ids, model_id="model-b"),
        hidden_memory_ids=ledger.hidden_for(scope, "model-b", ids),
        utility_weight=0.4,
    )
    assert [h.memory.id for h in hits_b] == ["right"]

    # For model-a: both remain visible, and `right` (higher utility) outranks `wrong`.
    hits_a = retriever.retrieve(
        req,
        records,
        utility_scores=ledger.scores_for_scope(scope, ids, model_id="model-a"),
        hidden_memory_ids=ledger.hidden_for(scope, "model-a", ids),
        utility_weight=0.4,
    )
    assert [h.memory.id for h in hits_a] == ["right", "wrong"]
    assert hits_a[0].score > hits_a[1].score


def test_compute_decay_factor_floor_and_access_boost() -> None:
    disabled = DecayConfig(enabled=False)
    assert compute_decay_factor(5000.0, 0, disabled) == 1.0
    assert compute_decay_factor(5000.0, 0, None) == 1.0

    cfg = DecayConfig(enabled=True, half_life_days=30.0, floor=0.3, access_boost=0.1)
    assert compute_decay_factor(0.0, 0, cfg) == pytest.approx(1.0)
    assert compute_decay_factor(30.0, 0, cfg) == pytest.approx(0.5)
    # Extreme age never drops below the 0.3x floor.
    assert compute_decay_factor(10_000.0, 0, cfg) == pytest.approx(0.3)
    # Frequent access lifts an aged memory while staying capped at 1.0.
    assert compute_decay_factor(30.0, 10, cfg) > compute_decay_factor(30.0, 0, cfg)
    assert compute_decay_factor(0.0, 10_000, cfg) == pytest.approx(1.0)


def test_soft_decay_in_retriever_prefers_fresh_but_keeps_old_retrievable() -> None:
    scope = _scope()
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    stale = _record(
        "stale",
        "deploy pipeline uses blue green rollout",
        scope=scope,
        updated_at=now - timedelta(days=365),
    )
    fresh = _record(
        "fresh",
        "deploy pipeline uses blue green rollout",
        scope=scope,
        updated_at=now - timedelta(days=1),
    )
    req = RetrievalRequest(scope=scope, query="deploy pipeline rollout", limit=5)
    retriever = HybridRetriever(
        fusion_mode="convex",
        abstention=AbstentionConfig(enabled=False),
    )
    decay = DecayConfig(enabled=True, half_life_days=30.0, floor=0.3)

    hits = retriever.retrieve(req, [stale, fresh], decay=decay, reference_time=now)
    assert [h.memory.id for h in hits] == ["fresh", "stale"]
    assert hits[0].score > hits[1].score

    # Stale memory remains retrievable with >= 0.3x of its undecayed score when alone.
    undecayed_only = retriever.retrieve(req, [stale])
    decayed_only = retriever.retrieve(req, [stale], decay=decay, reference_time=now)
    assert len(decayed_only) == 1
    assert decayed_only[0].score == pytest.approx(undecayed_only[0].score * 0.3)


def test_rank_space_rrf_strategy_boosts_tilt_arms_without_collapse() -> None:
    scope = _scope()
    # `hdv-only` matches purely via HDV morphology ("apples" vs "apple") with no FTS hit;
    # `lex-hit` matches lexically/FTS on "apple" inside a longer technical sentence.
    records = [
        _record("hdv-only", "apples"),
        _record(
            "lex-hit",
            "apple deployment checklist timeout retries pagination region",
        ),
        _record("other", "banana orchard notes"),
    ]
    req = RetrievalRequest(scope=scope, query="apple", limit=5)
    retriever = HybridRetriever(
        fusion_mode="rrf",
        abstention=AbstentionConfig(enabled=False),
    )

    normal = retriever.retrieve(req, records)
    lex_boost = retriever.retrieve(
        req, records, strategy_boosts={"lexical": "high", "hdv": "low"}
    )
    hdv_boost = retriever.retrieve(
        req, records, strategy_boosts={"lexical": "low", "hdv": "high"}
    )

    assert len(normal) == len(lex_boost) == len(hdv_boost) == 2
    for res_set in (normal, lex_boost, hdv_boost):
        assert all(0.0 <= h.score <= 1.0 for h in res_set)

    # Rank-space divisor 1 / (k + rank / divisor) lifts the HDV-only hit when HDV is
    # boosted high vs low, without collapsing scores or violating [0, 1] bounds.
    lex_map = {h.memory.id: h.score for h in lex_boost}
    hdv_map = {h.memory.id: h.score for h in hdv_boost}
    assert hdv_map["hdv-only"] > lex_map["hdv-only"]

    # Convex mode also responds cleanly to strategy_boosts.
    convex = HybridRetriever(
        fusion_mode="convex",
        abstention=AbstentionConfig(enabled=False),
    )
    c_lex = {
        h.memory.id: h.score
        for h in convex.retrieve(
            req, records, strategy_boosts={"lexical": "high", "hdv": "low"}
        )
    }
    c_hdv = {
        h.memory.id: h.score
        for h in convex.retrieve(
            req, records, strategy_boosts={"lexical": "low", "hdv": "high"}
        )
    }
    assert (c_lex["lex-hit"] - c_lex["hdv-only"]) > (
        c_hdv["lex-hit"] - c_hdv["hdv-only"]
    )
    assert c_hdv["hdv-only"] > c_lex["hdv-only"]

    with pytest.raises(ValueError, match="unknown strategy boost arm"):
        retriever.retrieve(req, records, strategy_boosts={"bogus": "high"})
    with pytest.raises(ValueError, match="invalid strategy boost level"):
        retriever.retrieve(req, records, strategy_boosts={"lexical": "extreme"})
    with pytest.raises(ValueError, match="utility_weight"):
        retriever.retrieve(req, records, utility_weight=-0.1)


@pytest.mark.parametrize(
    ("query", "content"),
    [
        (
            "Projekt Orion datum lansering Sverige Norge",
            "Projekt Orion har en ny logotyp",
        ),
        (
            "Project Orion release date Europe Nordics",
            "Projekt Orion har en ny logotyp",
        ),
    ],
)
def test_utility_boost_cannot_rescue_abstained_insufficient_evidence_query(
    query: str,
    content: str,
) -> None:
    scope = _scope()
    record = _record("orion-logo", content, scope=scope)
    req = RetrievalRequest(scope=scope, query=query, limit=5)
    retriever = HybridRetriever(fusion_mode="convex")

    # Without utility, pure evidence abstains.
    baseline = retriever.retrieve_with_abstention(req, [record])
    assert baseline.abstained is True
    assert baseline.results == ()

    # Even a strong utility boost (0.9 with weight 0.2) must NOT turn an
    # abstained insufficient-evidence query into an accepted hit.
    boosted = retriever.retrieve_with_abstention(
        req,
        [record],
        utility_scores={"orion-logo": 0.9},
        utility_weight=0.2,
    )
    assert boosted.abstained is True
    assert boosted.results == ()
    assert boosted.abstention == baseline.abstention


def test_utility_reranks_normally_when_pure_evidence_is_sufficient() -> None:
    scope = _scope()
    records = [
        _record("stale", "Project Orion release date Europe Nordics is March 2025"),
        _record("verified", "Project Orion release date Europe Nordics is June 2026"),
    ]
    req = RetrievalRequest(
        scope=scope, query="Project Orion release date Europe Nordics", limit=5
    )
    retriever = HybridRetriever(fusion_mode="convex")

    baseline = retriever.retrieve_with_abstention(req, records)
    assert baseline.abstained is False

    reranked = retriever.retrieve_with_abstention(
        req,
        records,
        utility_scores={"stale": 0.1, "verified": 0.95},
        utility_weight=0.25,
    )
    assert reranked.abstained is False
    assert [hit.memory.id for hit in reranked.results] == ["verified", "stale"]
    assert reranked.results[0].score > reranked.results[1].score


@pytest.mark.parametrize("weight", [0.0, 0.2, 0.4, 1.0])
def test_p2c_weak_candidate_cannot_inherit_confidence_or_beat_valid_candidate_fts5(
    weight: float,
) -> None:
    scope = _scope()
    weak = _record("0", "Projekt Orion har en ny logotyp", scope=scope)
    valid = _record(
        "1",
        "Projekt Orion lansering den 9 maj i Sverige och Norge",
        scope=scope,
    )
    req = RetrievalRequest(
        scope=scope,
        query="Projekt Orion datum lansering Sverige Norge",
        limit=1,
    )
    retriever = HybridRetriever(fusion_mode="convex", use_fts5=True)
    raw_valid = retriever.retrieve_with_abstention(req, [weak, valid])
    assert raw_valid.abstained is False
    assert raw_valid.results[0].memory.id == "1"

    # Weak candidate alone must abstain across all weights.
    weak_only = retriever.retrieve_with_abstention(
        req,
        [weak],
        utility_scores={"0": 0.9},
        utility_weight=weight,
    )
    assert weak_only.abstained is True
    assert weak_only.results == ()

    # With both candidates, weak (utility 0.9) must NEVER win over valid (utility 0.1),
    # and abstention metadata must describe the actual winning candidate's raw evidence.
    resp = retriever.retrieve_with_abstention(
        req,
        [weak, valid],
        utility_scores={"0": 0.9, "1": 0.1},
        utility_weight=weight,
    )
    assert resp.abstained is False
    assert [h.memory.id for h in resp.results] == ["1"]
    assert resp.abstention.top_score == pytest.approx(raw_valid.abstention.top_score)

    # No-utility path returns valid candidate.
    no_util = retriever.retrieve_with_abstention(
        req, [weak, valid], utility_weight=weight
    )
    assert no_util.abstained is False
    assert [h.memory.id for h in no_util.results] == ["1"]


@pytest.mark.parametrize("weight", [0.0, 0.2, 0.4, 1.0])
def test_p2c_fallback_backend_blocks_weak_candidate_and_describes_actual_winner(
    weight: float,
) -> None:
    scope = _scope()
    # Single-term topical overlap ("Orion" only) fails raw evidence coverage on fallback too.
    weak = _record("weak", "Orion logotyp design", scope=scope)
    valid = _record(
        "valid",
        "Projekt Orion lansering den 9 maj i Sverige och Norge",
        scope=scope,
    )
    req = RetrievalRequest(
        scope=scope,
        query="Projekt Orion datum lansering Sverige Norge",
        limit=1,
    )
    retriever = HybridRetriever(fusion_mode="convex", use_fts5=False)
    assert retriever.retrieve_with_abstention(req, [weak]).abstained is True

    resp = retriever.retrieve_with_abstention(
        req,
        [weak, valid],
        utility_scores={"weak": 0.95, "valid": 0.05},
        utility_weight=weight,
    )
    assert resp.fts_backend == "bm25_fallback"
    assert resp.abstained is False
    assert [h.memory.id for h in resp.results] == ["valid"]

    # Among two genuinely sufficient candidates on fallback, utility legitimately reranks
    # and abstention.top_score reflects the actual winner's raw evidence score.
    valid_a = _record(
        "a",
        "Projekt Orion datum lansering Sverige Norge plan Alpha",
        scope=scope,
    )
    valid_b = _record(
        "b",
        "Projekt Orion datum lansering Sverige Norge plan Beta extra words here",
        scope=scope,
    )
    req_two = RetrievalRequest(scope=scope, query=req.query, limit=5)
    raw_b = retriever.retrieve_with_abstention(req_two, [valid_a, valid_b])
    raw_scores = {h.memory.id: h.score for h in raw_b.results}
    reranked = retriever.retrieve_with_abstention(
        req,
        [valid_a, valid_b],
        utility_scores={"a": 0.1, "b": 0.95},
        utility_weight=0.4,
    )
    assert reranked.abstained is False
    assert reranked.results[0].memory.id == "b"
    assert reranked.abstention.top_score == pytest.approx(raw_scores["b"])


def test_m16_unclamped_utility_sort_prevents_clamp_saturation_tie_collapse() -> None:
    scope = _scope()
    # Three identical-content sufficient candidates with high utilities that all
    # exceed 1.0 after utility boost: unclamped sort must keep exact utility order
    # rather than collapsing all three to identical 1.0 ties sorted by ID.
    records = [
        _record("id_a", "alpha beta gamma delta protocol", scope=scope),
        _record("id_b", "alpha beta gamma delta protocol", scope=scope),
        _record("id_c", "alpha beta gamma delta protocol", scope=scope),
    ]
    req = RetrievalRequest(
        scope=scope, query="alpha beta gamma delta protocol", limit=3
    )
    retriever = HybridRetriever(fusion_mode="convex", use_fts5=False)
    resp = retriever.retrieve_with_abstention(
        req,
        records,
        utility_scores={"id_a": 0.70, "id_b": 0.85, "id_c": 0.98},
        utility_weight=1.0,
    )
    assert resp.abstained is False
    assert [h.memory.id for h in resp.results] == ["id_c", "id_b", "id_a"]
    assert all(0.0 <= h.score <= 1.0 for h in resp.results)


def test_kind_aware_decay_half_lives_and_preference_exemption() -> None:
    assert DEFAULT_KIND_HALF_LIVES_DAYS["observation"] == 14.0
    assert DEFAULT_KIND_HALF_LIVES_DAYS["episode"] == 21.0
    assert DEFAULT_KIND_HALF_LIVES_DAYS["summary"] == 45.0
    assert DEFAULT_KIND_HALF_LIVES_DAYS["fact"] == 90.0
    assert DEFAULT_KIND_HALF_LIVES_DAYS["decision"] == 90.0
    assert DEFAULT_KIND_HALF_LIVES_DAYS["procedure"] == 180.0
    assert DEFAULT_KIND_HALF_LIVES_DAYS["preference"] is None

    cfg = DecayConfig.kind_aware()
    obs_factor = compute_decay_factor(30.0, 0, cfg, kind=MemoryKind.OBSERVATION)
    fact_factor = compute_decay_factor(30.0, 0, cfg, kind=MemoryKind.FACT)
    pref_factor = compute_decay_factor(3650.0, 0, cfg, kind=MemoryKind.PREFERENCE)

    assert obs_factor < fact_factor < pref_factor
    assert pref_factor == 1.0
    assert compute_decay_factor(30.0, 0, cfg, kind="preference") == 1.0

    # Custom override changes specific kind without touching others.
    custom = DecayConfig.kind_aware(kind_half_lives_days={"fact": 10.0})
    assert compute_decay_factor(14.0, 0, custom, kind=MemoryKind.FACT) < (
        compute_decay_factor(14.0, 0, cfg, kind=MemoryKind.OBSERVATION)
    )
    assert compute_decay_factor(30.0, 0, custom, kind=MemoryKind.PREFERENCE) == 1.0

    # End-to-end retriever prefers a 30-day-old FACT over an identical-text 30-day-old OBSERVATION,
    # and a 30-day-old PREFERENCE over both.
    scope = _scope()
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    thirty_days_ago = now - timedelta(days=30)
    obs = MemoryRecord(
        id="obs",
        scope=scope,
        kind=MemoryKind.OBSERVATION,
        content="deployment checklist uses blue green rollout",
        observed_at=thirty_days_ago,
        created_at=thirty_days_ago,
        updated_at=thirty_days_ago,
    )
    fact = MemoryRecord(
        id="fact",
        scope=scope,
        kind=MemoryKind.FACT,
        content="deployment checklist uses blue green rollout",
        observed_at=thirty_days_ago,
        created_at=thirty_days_ago,
        updated_at=thirty_days_ago,
    )
    pref = MemoryRecord(
        id="pref",
        scope=scope,
        kind=MemoryKind.PREFERENCE,
        content="deployment checklist uses blue green rollout",
        observed_at=thirty_days_ago,
        created_at=thirty_days_ago,
        updated_at=thirty_days_ago,
    )
    req = RetrievalRequest(
        scope=scope, query="deployment checklist blue green rollout", limit=3
    )
    retriever = HybridRetriever(
        fusion_mode="convex", abstention=AbstentionConfig(enabled=False)
    )
    hits = retriever.retrieve(req, [obs, fact, pref], decay=cfg, reference_time=now)
    assert [h.memory.id for h in hits] == ["pref", "fact", "obs"]
    assert hits[0].score > hits[1].score > hits[2].score

    # Default DecayConfig() stays disabled and bit-identical.
    assert DecayConfig().enabled is False
    assert DecayConfig().kind_half_lives_days is None
    assert retriever.retrieve(req, [obs, fact]) == retriever.retrieve(
        req, [obs, fact], decay=DecayConfig(), reference_time=now
    )

    # Validation rejects unknown kinds and non-positive/non-finite half-lives.
    with pytest.raises(ValueError, match="unknown memory kind"):
        DecayConfig(kind_half_lives_days={"bogus": 10.0})
    with pytest.raises(ValueError, match="positive finite"):
        DecayConfig(kind_half_lives_days={"fact": 0.0})
    with pytest.raises(ValueError, match="positive finite"):
        DecayConfig(kind_half_lives_days={"fact": -5.0})
    with pytest.raises(ValueError, match="positive finite"):
        DecayConfig(kind_half_lives_days={"fact": float("inf")})
    with pytest.raises(ValueError, match="positive finite"):
        DecayConfig(kind_half_lives_days={"fact": True})  # type: ignore[dict-item]
