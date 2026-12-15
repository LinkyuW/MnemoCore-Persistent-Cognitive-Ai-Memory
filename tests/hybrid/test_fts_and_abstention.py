from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from mnemocore.agent_memory import (
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    SyncAgentMemory,
)
from mnemocore.hybrid import (
    AbstentionConfig,
    ExactScopeError,
    HybridRecallResult,
    HybridRetriever,
    RetrievalRequest,
    ScopedFTSIndex,
    evaluate_abstention,
    fts5_available,
)


def _scope(user_id: str = "alice") -> MemoryScope:
    return MemoryScope(tenant_id="acme", user_id=user_id, agent_id="assistant")


def _record(
    memory_id: str,
    content: str,
    *,
    scope: MemoryScope | None = None,
    kind: MemoryKind = MemoryKind.FACT,
) -> MemoryRecord:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return MemoryRecord(
        id=memory_id,
        scope=scope or _scope(),
        content=content,
        kind=kind,
        created_at=now,
        updated_at=now,
        valid_from=now,
    )


@pytest.mark.parametrize("use_fts5", [True, False], ids=["fts5", "bm25_fallback"])
def test_scoped_fts_index_ranks_relevant_records_and_supports_mutations(
    use_fts5: bool,
) -> None:
    scope = _scope("alice")
    records = [
        _record(
            "m1",
            "PostgreSQL primary database uses WAL archiving for point-in-time recovery",
        ),
        _record("m2", "Frontend builds run Vite with TypeScript strict mode enabled"),
        _record(
            "m3", "Backup schedule runs nightly PostgreSQL snapshots to object storage"
        ),
    ]

    with ScopedFTSIndex(scope, use_fts5=use_fts5) as index:
        if use_fts5 and fts5_available():
            assert index.backend == "fts5"
        else:
            assert index.backend == "bm25_fallback"

        count = index.rebuild(records)
        assert count == 3
        assert index.document_count == 3

        matches = index.search(scope, "PostgreSQL WAL recovery", limit=5)
        assert matches
        assert matches[0].memory_id == "m1"
        assert 0.0 < matches[0].score <= 1.0
        assert matches[0].rank == 1

        # Upsert new record and verify searchable.
        m4 = _record("m4", "Redis cache evicts stale sessions after thirty minutes")
        index.upsert(m4)
        assert index.document_count == 4
        redis_hits = index.search(scope, "Redis cache sessions")
        assert [hit.memory_id for hit in redis_hits] == ["m4"]

        # Upsert replacement updates indexed content without growing count.
        m4_updated = _record("m4", "Memcached stores transient rate limit counters")
        index.upsert(m4_updated)
        assert index.document_count == 4
        assert index.search(scope, "Redis cache sessions") == ()
        assert [hit.memory_id for hit in index.search(scope, "Memcached counters")] == [
            "m4"
        ]

        # Delete removes from index.
        index.delete("m4")
        assert index.document_count == 3
        assert index.search(scope, "Memcached counters") == ()


@pytest.mark.parametrize("use_fts5", [True, False], ids=["fts5", "bm25_fallback"])
def test_scoped_fts_index_enforces_exact_scope_and_handles_special_syntax(
    use_fts5: bool,
) -> None:
    local_scope = _scope("alice")
    foreign_scope = _scope("bob")

    with ScopedFTSIndex(local_scope, use_fts5=use_fts5) as index:
        with pytest.raises(ExactScopeError):
            index.rebuild([_record("m1", "secret", scope=foreign_scope)])

        with pytest.raises(ExactScopeError):
            index.upsert(_record("m1", "secret", scope=foreign_scope))

        index.upsert(
            _record(
                "m1",
                "Never deploy on Friday without QA sign-off (rule: NOT optional)",
                scope=local_scope,
            )
        )

        with pytest.raises(ExactScopeError):
            index.search(foreign_scope, "Friday")

        # FTS5 operator syntax and punctuation must never crash.
        for tricky_query in (
            'Friday AND NOT "optional"* : (rule)',
            "--- ??? !!!",
            "the and or",
            "never deploy Friday",
        ):
            matches = index.search(local_scope, tricky_query)
            assert isinstance(matches, tuple)

        # Polarity word "never" is preserved by stop-word filtering.
        polarity_hits = index.search(local_scope, "never deploy")
        assert [h.memory_id for h in polarity_hits] == ["m1"]


def test_scoped_fts_index_disk_backed_rebuild(tmp_path) -> None:
    scope = _scope("disk")
    db_file = tmp_path / "fts_projection.db"
    with ScopedFTSIndex(scope, db_path=db_file, use_fts5=True) as index:
        index.rebuild(
            [_record("m1", "Kubernetes ingress routes traffic via Envoy", scope=scope)]
        )
        hits = index.search(scope, "Envoy ingress")
        assert [h.memory_id for h in hits] == ["m1"]


@pytest.mark.parametrize("fusion_mode", ["convex", "rrf"])
@pytest.mark.parametrize("use_fts5", [True, False], ids=["fts5", "bm25_fallback"])
def test_hybrid_retriever_fuses_fts_and_hdv_with_exact_scope_isolation(
    fusion_mode: str,
    use_fts5: bool,
) -> None:
    local_scope = _scope("alice")
    foreign_scope = _scope("bob")
    records = [
        _record(
            "m1",
            "Deployment pipeline builds wheels with Python 3.12 on Ubuntu runners",
            scope=local_scope,
        ),
        _record(
            "m2",
            "API rate limiter enforces 120 requests per minute per tenant key",
            scope=local_scope,
        ),
        _record(
            "m3",
            "Deployment pipeline builds wheels with Python 3.12 on Ubuntu runners",
            scope=foreign_scope,
        ),
    ]

    retriever = HybridRetriever(fusion_mode=fusion_mode, use_fts5=use_fts5)
    request = RetrievalRequest(
        scope=local_scope, query="Python 3.12 deployment pipeline wheels", limit=5
    )
    response = retriever.retrieve_with_abstention(request, records)

    assert not response.abstained
    assert response.abstention.reason == "confident"
    assert response.candidate_count == 2
    assert response.results
    assert response.results[0].memory.id == "m1"
    assert all(r.memory.scope == local_scope for r in response.results)
    assert "m3" not in {r.memory.id for r in response.results}


@pytest.mark.parametrize("fusion_mode", ["convex", "rrf"])
def test_hybrid_retriever_abstains_on_unanswerable_query(fusion_mode: str) -> None:
    scope = _scope("alice")
    records = [
        _record(
            "m1", "Database backups run nightly at 02:00 UTC to S3 buckets", scope=scope
        ),
        _record("m2", "Frontend uses React 19 with strict ESLint rules", scope=scope),
        _record(
            "m3",
            "Billing service uses Stripe webhooks for invoice reconciliation",
            scope=scope,
        ),
        _record("m4", "CI matrix tests Python 3.10, 3.11, and 3.12", scope=scope),
    ]

    retriever = HybridRetriever(fusion_mode=fusion_mode)
    request = RetrievalRequest(
        scope=scope,
        query="quantum entanglement superconducting qubit coherence time",
        limit=5,
    )
    response = retriever.retrieve_with_abstention(request, records)

    assert response.abstained is True
    assert response.results == ()
    assert retriever.retrieve(request, records) == ()
    assert response.abstention.reason in {
        "no_candidates",
        "below_score_floor",
        "weak_hdv_only_match",
        "flat_score_distribution",
    }


def test_evaluate_abstention_covers_all_score_shape_rules() -> None:
    scope = _scope("alice")
    r1 = HybridRecallResult(
        memory=_record("m1", "alpha", scope=scope),
        lexical_score=0.0,
        hdv_score=0.62,
        score=0.31,
    )
    r2 = HybridRecallResult(
        memory=_record("m2", "beta", scope=scope),
        lexical_score=0.0,
        hdv_score=0.61,
        score=0.30,
    )
    r3 = HybridRecallResult(
        memory=_record("m3", "gamma", scope=scope),
        lexical_score=0.0,
        hdv_score=0.60,
        score=0.295,
    )

    # Empty candidates -> no_candidates
    d_empty = evaluate_abstention(())
    assert d_empty.abstained and d_empty.reason == "no_candidates"

    # Below score floor
    d_floor = evaluate_abstention([r1], AbstentionConfig(min_top_score=0.40))
    assert d_floor.abstained and d_floor.reason == "below_score_floor"

    # Weak HDV-only match (zero lexical evidence, HDV < min_hdv_only_score)
    d_hdv = evaluate_abstention(
        [r1], AbstentionConfig(min_top_score=0.20, min_hdv_only_score=0.68)
    )
    assert d_hdv.abstained and d_hdv.reason == "weak_hdv_only_match"

    # Flat distribution among HDV-only noise candidates
    d_flat = evaluate_abstention(
        [r1, r2, r3],
        AbstentionConfig(
            min_top_score=0.20,
            min_hdv_only_score=0.50,
            min_flat_candidates=3,
            min_spread=0.05,
        ),
    )
    assert d_flat.abstained and d_flat.reason == "flat_score_distribution"

    # Disabled abstention passes through
    d_disabled = evaluate_abstention([r1], AbstentionConfig(enabled=False))
    assert not d_disabled.abstained and d_disabled.reason == "abstention_disabled"

    # Confident match with lexical evidence
    strong = HybridRecallResult(
        memory=_record("m4", "exact hit", scope=scope),
        lexical_score=0.80,
        hdv_score=0.75,
        score=0.78,
    )
    d_ok = evaluate_abstention([strong, r2])
    assert not d_ok.abstained and d_ok.reason == "confident"
    assert d_ok.margin > 0.4


def test_hybrid_retriever_with_prebuilt_fts_index_and_sync_agent_memory(
    tmp_path,
) -> None:
    scope = _scope("alice")
    db_path = tmp_path / "agent.db"
    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        m1 = memory.remember("Staging environment points to eu-north-1 RDS cluster")
        memory.remember("Local developer docs live under docs/quickstart.md")
        records = list(memory.list())

    with ScopedFTSIndex(scope) as fts_index:
        fts_index.rebuild(records)
        retriever = HybridRetriever(fusion_mode="convex")
        resp = retriever.retrieve_with_abstention(
            RetrievalRequest(scope=scope, query="eu-north-1 RDS staging"),
            records,
            fts_index=fts_index,
        )

    assert not resp.abstained
    assert resp.results[0].memory.id == m1.id


@pytest.mark.parametrize("use_fts5", [True, False])
@pytest.mark.parametrize("newest_first", [True, False])
def test_scoped_fts_index_rebuild_deduplicates_duplicate_ids_keeping_latest(
    use_fts5: bool,
    newest_first: bool,
) -> None:
    scope = _scope("dedup")
    r_old = _record("dup-1", "outdated legacy token alpha", scope=scope)
    # A newer revision always carries a later updated_at; the rebuild must pick
    # it whichever order the caller supplies the snapshots in.
    r_new = replace(
        _record("dup-1", "current refreshed token omega", scope=scope),
        updated_at=r_old.updated_at + timedelta(days=1),
    )
    r_other = _record("other-2", "unrelated baseline record", scope=scope)
    records = [r_new, r_old, r_other] if newest_first else [r_old, r_other, r_new]

    with ScopedFTSIndex(scope, use_fts5=use_fts5) as index:
        count = index.rebuild(records)
        assert count == 2
        assert index.document_count == 2
        assert index.search(scope, "outdated alpha") == ()
        hits = index.search(scope, "refreshed omega")
        assert [hit.memory_id for hit in hits] == ["dup-1"]
