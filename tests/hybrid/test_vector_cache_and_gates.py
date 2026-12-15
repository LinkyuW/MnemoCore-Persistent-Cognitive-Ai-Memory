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
from mnemocore.hybrid.contracts import (
    ExactScopeError,
    HybridRecallResult,
    RetrievalRequest,
)
from mnemocore.hybrid.fts_index import ScopedFTSIndex
from mnemocore.hybrid.retrieval import (
    AbstentionConfig,
    BinaryHDV,
    DeterministicHybridRetriever,
    HybridRetriever,
    evaluate_abstention,
    informative_query_coverage,
)
from mnemocore.hybrid.vector_cache import HDV_ENCODER_VERSION, ScopedHDVCache


def _scope(user_id: str = "alice") -> MemoryScope:
    return MemoryScope(tenant_id="acme", user_id=user_id, agent_id="assistant")


def _record(
    memory_id: str,
    content: str,
    *,
    scope: MemoryScope | None = None,
    updated_at: datetime | None = None,
) -> MemoryRecord:
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ts = updated_at or base
    return MemoryRecord(
        id=memory_id,
        scope=scope or _scope(),
        content=content,
        kind=MemoryKind.FACT,
        created_at=base,
        updated_at=ts,
        valid_from=base,
    )


def test_scoped_hdv_cache_keying_lru_eviction_and_invalidation() -> None:
    scope = _scope("alice")
    foreign = _scope("bob")
    cache = ScopedHDVCache(scope, max_entries=2)

    r1 = _record("m1", "PostgreSQL uses WAL archiving", scope=scope)
    r2 = _record("m2", "Redis stores session tokens", scope=scope)
    r3 = _record("m3", "Envoy terminates internal TLS", scope=scope)

    calls = 0

    def counting_encode(text: str) -> int:
        nonlocal calls
        calls += 1
        return BinaryHDV.encode(text)

    v1 = cache.get_or_encode(r1, encode=counting_encode)
    assert v1 == BinaryHDV.encode(r1.content)
    assert calls == 1
    assert cache.stats().misses == 1 and cache.stats().hits == 0

    # Second access is a cache hit (0 extra encodes).
    assert cache.get_or_encode(r1, encode=counting_encode) == v1
    assert calls == 1
    assert cache.stats().hits == 1 and cache.stats().hit_rate == 0.5

    # Updating content OR updated_at forces a miss and replaces in-place.
    r1_rev = replace(r1, updated_at=r1.updated_at + timedelta(seconds=5))
    assert cache.get_or_encode(r1_rev, encode=counting_encode) == v1
    assert calls == 2
    assert len(cache) == 1

    r1_new_content = replace(r1_rev, content="PostgreSQL uses logical replication")
    v1_new = cache.get_or_encode(r1_new_content, encode=counting_encode)
    assert v1_new != v1
    assert calls == 3
    assert len(cache) == 1

    # LRU eviction with max_entries=2: insert r2, touch r1_new_content, insert r3 -> r2 evicted.
    cache.get_or_encode(r2, encode=counting_encode)
    cache.get_or_encode(r1_new_content, encode=counting_encode)  # r1 becomes MRU
    cache.get_or_encode(r3, encode=counting_encode)  # r2 evicted
    assert len(cache) == 2
    assert cache.stats().evictions == 1
    # r1 is still cached; r2 is a miss again.
    prev_calls = calls
    cache.get_or_encode(r1_new_content, encode=counting_encode)
    assert calls == prev_calls

    # Explicit invalidate + clear.
    assert cache.invalidate("m1") is True
    assert cache.invalidate("m1") is False
    cache.clear(reset_stats=True)
    assert len(cache) == 0
    assert cache.stats().hits == 0 and cache.stats().misses == 0

    # Exact scope isolation.
    with pytest.raises(ExactScopeError):
        cache.get_or_encode(_record("fx", "foreign", scope=foreign))

    # Encoder version is embedded in cache key.
    cache_v2 = ScopedHDVCache(scope, encoder_version="custom-v2")
    assert cache_v2.make_key(r1)[-1] == "custom-v2"
    assert cache.make_key(r1)[-1] == HDV_ENCODER_VERSION


@pytest.mark.parametrize("fusion_mode", ["convex", "rrf"])
def test_vector_cache_gives_exact_parity_and_reuses_vectors_across_queries(
    fusion_mode: str,
) -> None:
    scope = _scope("alice")
    foreign = _scope("bob")
    records = [
        _record(
            "m1",
            "Beacon API gateway listens on internal TLS port 8443",
            scope=scope,
        ),
        _record(
            "m2",
            "Harbor PostgreSQL 16.4 runs on NVMe RAID10 storage",
            scope=scope,
        ),
        _record(
            "m3",
            "Cedar multi-window burn-rate alerts page on 14.4x error budget",
            scope=scope,
        ),
        _record(
            "m_foreign",
            "Beacon API gateway listens on internal TLS port 8443",
            scope=foreign,
        ),
    ]

    retriever = HybridRetriever(fusion_mode=fusion_mode)
    det_retriever = DeterministicHybridRetriever()
    cache = ScopedHDVCache(scope)
    det_cache = ScopedHDVCache(scope)

    queries = [
        "Beacon API gateway TLS port 8443",
        "Harbor PostgreSQL NVMe RAID10",
        "quantum entanglement superconducting qubit coherence",
    ]
    with ScopedFTSIndex(scope) as fts_index:
        fts_index.rebuild([r for r in records if r.scope == scope])
        for idx, q in enumerate(queries):
            req = RetrievalRequest(scope=scope, query=q, limit=5)
            uncached = retriever.retrieve_with_abstention(
                req, records, fts_index=fts_index
            )
            cached = retriever.retrieve_with_abstention(
                req, records, fts_index=fts_index, vector_cache=cache
            )
            assert cached == uncached

            det_uncached = det_retriever.retrieve(req, records)
            det_cached = det_retriever.retrieve(req, records, vector_cache=det_cache)
            assert det_cached == det_uncached

            if idx == 0:
                assert cache.stats().misses == 3
                assert cache.stats().hits == 0
            else:
                # Subsequent queries reuse all 3 scoped record vectors with 0 misses.
                assert cache.stats().misses == 3
                assert cache.stats().hits == 3 * idx

    # Foreign cache scope raises ExactScopeError on both retrievers.
    foreign_cache = ScopedHDVCache(foreign)
    req = RetrievalRequest(scope=scope, query="Beacon TLS", limit=5)
    with pytest.raises(ExactScopeError):
        retriever.retrieve_with_abstention(req, records, vector_cache=foreign_cache)
    with pytest.raises(ExactScopeError):
        det_retriever.retrieve(req, records, vector_cache=foreign_cache)


def test_vector_cache_sync_with_forget_and_supersede(tmp_path) -> None:
    scope = _scope("alice")
    db_path = tmp_path / "cache_sync.db"
    cache = ScopedHDVCache(scope)
    retriever = HybridRetriever()

    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        m1 = memory.remember(
            "Staging gateway rate limit is 60 requests per minute",
            kind=MemoryKind.FACT,
        )
        m2 = memory.remember(
            "Production metrics export to Prometheus every 15 seconds",
            kind=MemoryKind.FACT,
        )
        active = list(memory.list())

        req = RetrievalRequest(scope=scope, query="Staging gateway rate limit", limit=5)
        r1 = retriever.retrieve_with_abstention(req, active, vector_cache=cache)
        assert not r1.abstained and r1.results[0].memory.id == m1.id
        assert len(cache) == 2

        # Supersede m1 and forget m2 -> sync_with prunes both old IDs cleanly.
        m1_new = memory.supersede(
            m1.id,
            "Staging gateway rate limit is 240 requests per minute",
            effective_at=(
                datetime.now(timezone.utc) + timedelta(seconds=1)
            ).isoformat(),
        )
        memory.forget(m2.id, reason="obsolete")
        active_after = list(memory.list())
        pruned = cache.sync_with(active_after)
        assert pruned == 2
        assert len(cache) == 0

        r2 = retriever.retrieve_with_abstention(req, active_after, vector_cache=cache)
        assert not r2.abstained
        assert r2.results[0].memory.id == m1_new.id
        assert "240" in r2.results[0].memory.content
        assert len(cache) == 1


def test_hdv_only_morphological_match_not_blocked_by_convex_floor() -> None:
    """'apple' vs 'apples' has h=0.6992 >= 0.68 and must NOT abstain due to 0.30*h < 0.25."""
    scope = _scope("alice")
    row = _record("m1", "apples", scope=scope)
    assert BinaryHDV.similarity("apple", "apples") >= 0.68

    retriever = HybridRetriever()
    resp = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="apple", limit=5), [row]
    )
    assert resp.abstained is False
    assert resp.abstention.reason == "confident"
    assert [r.memory.id for r in resp.results] == ["m1"]


@pytest.mark.parametrize("corpus_extra", [0, 20], ids=["single_doc", "multi_doc"])
def test_deceptive_entity_only_match_abstains_on_missing_attribute(
    corpus_extra: int,
) -> None:
    """'Orion pris?' and 'Vilken dag släpps Orion?' must abstain against
    'Orion har blå logotyp' (entity matches, requested attribute is absent).
    """
    scope = _scope("alice")
    records = [_record("orion", "Orion har blå logotyp", scope=scope)]
    for i in range(corpus_extra):
        records.append(
            _record(
                f"bg_{i}",
                f"Unrelated infrastructure service node {i} runs container runtime",
                scope=scope,
            )
        )

    retriever = HybridRetriever()
    for deceptive_query in ("Orion pris?", "Vilken dag släpps Orion?"):
        resp = retriever.retrieve_with_abstention(
            RetrievalRequest(scope=scope, query=deceptive_query, limit=5), records
        )
        assert resp.abstained is True
        assert resp.results == ()
        assert resp.abstention.reason in {
            "insufficient_query_coverage",
            "below_score_floor",
        }

    # Matching both entity AND attribute succeeds cleanly.
    valid = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="Orion blå logotyp", limit=5), records
    )
    assert valid.abstained is False
    assert valid.abstention.reason == "confident"
    assert valid.results[0].memory.id == "orion"


def test_informative_query_coverage_and_hdv_flat_distribution_gate() -> None:
    matched, total, cov = informative_query_coverage(
        "Orion pris?", "Orion har blå logotyp"
    )
    assert (matched, total, cov) == (1, 2, 0.5)

    # Morphological 4-char prefix matching supports paraphrases like compressing/compressed.
    p_matched, p_total, p_cov = informative_query_coverage(
        "compressing snapshot backup retention period months",
        "Harbor retains daily compressed snapshots for 35 days and monthly archives for 12 months.",
    )
    assert p_matched >= 3 and p_total == 6 and p_cov >= 0.5

    # HDV-only flat noise distribution still abstains even above min_hdv_only_score.
    scope = _scope("alice")
    flat_hits = [
        HybridRecallResult(
            memory=_record(f"f{i}", f"item {i}", scope=scope),
            lexical_score=0.0,
            hdv_score=0.71 - 0.005 * i,
            score=0.213 - 0.0015 * i,
        )
        for i in range(3)
    ]
    decision = evaluate_abstention(
        flat_hits,
        AbstentionConfig(
            min_hdv_only_score=0.68, min_flat_candidates=3, min_spread=0.03
        ),
    )
    assert decision.abstained is True
    assert decision.reason == "flat_score_distribution"


def test_scoped_hdv_cache_token_sets_share_vector_lifecycle() -> None:
    scope = _scope("alice")
    cache = ScopedHDVCache(scope, max_entries=2)
    r1 = _record("m1", "PostgreSQL uses WAL archiving", scope=scope)
    r2 = _record("m2", "Redis stores session tokens", scope=scope)
    r3 = _record("m3", "Envoy terminates internal TLS", scope=scope)

    calls = 0

    def counting_tokenize(text: str) -> frozenset[str]:
        nonlocal calls
        calls += 1
        return frozenset(text.casefold().split())

    # Without a cached vector the token set is computed but never stored.
    assert cache.get_or_tokenize(r1, tokenize=counting_tokenize) == frozenset(
        {"postgresql", "uses", "wal", "archiving"}
    )
    cache.get_or_tokenize(r1, tokenize=counting_tokenize)
    assert calls == 2

    cache.get_or_encode(r1)
    cache.get_or_tokenize(r1, tokenize=counting_tokenize)
    cache.get_or_tokenize(r1, tokenize=counting_tokenize)
    assert calls == 3

    # A content revision misses and replaces the stale token set.
    revised = replace(
        r1,
        content="PostgreSQL uses logical replication",
        updated_at=r1.updated_at + timedelta(seconds=1),
    )
    cache.get_or_encode(revised)
    assert "replication" in cache.get_or_tokenize(revised, tokenize=counting_tokenize)
    assert calls == 4

    # invalidate drops the token set together with the vector.
    cache.invalidate("m1")
    assert "m1" not in cache._token_sets

    # LRU eviction of a vector also evicts its token set.
    for record in (r2, r3):
        cache.get_or_encode(record)
        cache.get_or_tokenize(record, tokenize=counting_tokenize)
    cache.get_or_encode(r1)
    assert set(cache._token_sets) == {"m3"}

    # sync_with prunes token sets of records that are no longer active.
    cache.sync_with([r1])
    assert cache._token_sets == {}

    cache.get_or_tokenize(r1, tokenize=counting_tokenize)
    assert set(cache._token_sets) == {"m1"}
    cache.clear()
    assert cache._token_sets == {}


def test_cached_lexical_scores_equal_uncached_lexical_similarity() -> None:
    from mnemocore.hybrid.retrieval import (
        _lexical_similarity_cached,
        _token_set,
        lexical_similarity,
    )

    scope = _scope("alice")
    cache = ScopedHDVCache(scope)
    records = [
        _record("a", "Alice moved to Lisbon in 2024 and adopted a cat.", scope=scope),
        _record("b", "Bob prefers PostgreSQL; Alice prefers SQLite!", scope=scope),
        _record("c", "--- ... ---", scope=scope),
        _record("d", "Ünïcödé tokens: café, naïve, 東京", scope=scope),
    ]
    for record in records:
        cache.get_or_encode(record)
    for query in ("Where did Alice move?", "sqlite postgresql", "café 東京", "", "?!"):
        tokens = _token_set(query)
        for record in records:
            expected = lexical_similarity(query, record.content)
            assert _lexical_similarity_cached(tokens, record, cache) == expected
            assert _lexical_similarity_cached(tokens, record, None) == expected
