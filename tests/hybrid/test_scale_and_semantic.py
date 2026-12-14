"""Tests for v6.1.0 scale optimizations and pluggable semantic retrieval."""

from __future__ import annotations

import hashlib
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from mnemocore.agent_memory import MemoryKind, MemoryRecord, MemoryScope
from mnemocore.hybrid.contracts import ExactScopeError, RetrievalRequest
from mnemocore.hybrid.fts_index import ScopedFTSIndex
from mnemocore.hybrid.retrieval import (
    BinaryHDV,
    HybridRetriever,
    _hash_hdv_feature,
    _hdv_features,
)
from mnemocore.hybrid.semantic import (
    CallableEmbedder,
    FastEmbedAdapter,
    ScopedEmbeddingCache,
    SemanticEmbedder,
    cosine_similarity,
)
from mnemocore.hybrid.vector_cache import ScopedHDVCache

_BASE_TIME = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


def _naive_binary_hdv_encode(text: str, bits: int = 256) -> int:
    """Reference per-bit majority-vote BinaryHDV encoder (v6.0.0 baseline)."""
    votes = [0] * bits
    for feature in _hdv_features(text):
        value = int.from_bytes(hashlib.sha256(feature.encode("utf-8")).digest(), "big")
        for bit in range(bits):
            votes[bit] += 1 if value & (1 << bit) else -1
    vector = 0
    for bit, vote in enumerate(votes):
        if vote >= 0:
            vector |= 1 << bit
    return vector


def _make_record(
    record_id: str,
    content: str,
    *,
    scope: MemoryScope,
    updated_at: datetime = _BASE_TIME,
    kind: MemoryKind = MemoryKind.FACT,
) -> MemoryRecord:
    return MemoryRecord(
        id=record_id,
        scope=scope,
        content=content,
        kind=kind,
        confidence=0.9,
        created_at=updated_at,
        updated_at=updated_at,
        valid_from=updated_at,
        metadata={},
    )


class TestBitParallelBinaryHDV:
    def test_bit_for_bit_parity_across_250_plus_diverse_inputs(self) -> None:
        corpus: list[str] = [
            "",
            "   ",
            "---!!!???",
            "a",
            "ab",
            "abc",
            "abcd",
            "abcde",
            "a b",
            "cat cat",
            "cat cat cat",
            "alpha " * 32,
            "beta " * 63,
            "gamma " * 64,
            "Ångström och Malmö körde förbi Örebro i snöstorm",
            "Москва и Санкт-Петербург используют распределённую память",
            "東京のデータベース設計と検索アルゴリズム",
            "Mixed UTF-8: café naïve résumé 🚀 SQLite-FTS5 v6.1.0",
            " ".join(f"token_{idx}_payload" for idx in range(120)),
        ]
        # Add 245 deterministic varied inputs covering odd/even feature counts.
        vocab = (
            "sqlite",
            "hypervector",
            "memory",
            "scope",
            "audit",
            "quarantine",
            "retrieval",
            "abstention",
            "ranking",
            "latency",
            "prefilter",
            "semantic",
            "förändring",
            "övervakning",
            "キャッシュ",
            "вектор",
        )
        for i in range(245):
            word_count = (i % 25) + 1
            words = [vocab[(i * 7 + j * 3) % len(vocab)] for j in range(word_count)]
            if i % 5 == 0:
                words.append(f"id{i}")
            corpus.append(" ".join(words))

        assert len(corpus) >= 260
        for sample in corpus:
            expected = _naive_binary_hdv_encode(sample)
            actual = BinaryHDV.encode(sample)
            assert actual == expected, f"Mismatch on input: {sample!r}"

        # Empty input resolves all votes to 0 (>= 0) -> all 256 bits set.
        assert BinaryHDV.encode("") == (1 << BinaryHDV.bits) - 1
        # Verify feature hash LRU cache is actively hit.
        assert _hash_hdv_feature.cache_info().hits > 0

    def test_bit_parallel_encode_is_fast_and_beats_naive_loop(self) -> None:
        samples = [
            f"Service cluster {i} deployed PostgreSQL read replica in eu-north-1 "
            f"with WAL archiving and connection pool limit {100 + i}"
            for i in range(80)
        ]

        # Warm feature hash cache slightly then measure steady-state encode speed.
        t0 = time.perf_counter()
        naive_out = [_naive_binary_hdv_encode(s) for s in samples]
        naive_elapsed = time.perf_counter() - t0

        t1 = time.perf_counter()
        fast_out = [BinaryHDV.encode(s) for s in samples]
        fast_elapsed = time.perf_counter() - t1

        assert fast_out == naive_out
        per_record_ms = (fast_elapsed / len(samples)) * 1000.0
        assert per_record_ms < 2.0, f"Expected <2 ms/record, got {per_record_ms:.3f} ms"
        assert fast_elapsed < naive_elapsed


class TestTwoStageFTS5Prefiltering:
    def test_prefiltering_2000_records_recalls_target_and_bounds_scoring(self) -> None:
        scope = MemoryScope(tenant_id="scale-ws", user_id="u1", agent_id="assistant")
        records: list[MemoryRecord] = []
        for idx in range(2_000):
            ts = _BASE_TIME + timedelta(seconds=idx)
            if idx == 120:
                content = (
                    "Primary telemetry ingestion pipeline uses zstd compression "
                    "level 6 on partition eu-north-telemetry"
                )
            elif idx == 1_995:
                # Recent record with morphological overlap ("apples" vs "apple")
                # to exercise the recency fallback when FTS5 has zero verbatim hit.
                content = "orchard harvest delivered fresh apples"
            else:
                content = (
                    f"Routine operational log entry {idx} for subsystem node-{idx % 37} "
                    f"status nominal batch {idx // 10}"
                )
            records.append(
                _make_record(f"mem-{idx:04d}", content, scope=scope, updated_at=ts)
            )

        fts_index = ScopedFTSIndex(scope)
        fts_index.rebuild(records)
        hdv_cache = ScopedHDVCache(scope, max_entries=5_000)

        retriever = HybridRetriever(
            prefilter_threshold=1_000,
            prefilter_max_candidates=200,
            prefilter_recent_fallback=32,
        )

        # 1. FTS5-matched needle deep in the 2,000-record corpus.
        req = RetrievalRequest(
            scope=scope,
            query="telemetry ingestion zstd compression partition",
            limit=5,
        )
        cold_response = retriever.retrieve_with_abstention(
            req,
            records,
            fts_index=fts_index,
            vector_cache=hdv_cache,
        )
        assert not cold_response.abstained
        assert cold_response.candidate_count == 2_000
        assert cold_response.results[0].memory.id == "mem-0120"
        # Cold query must score ONLY the bounded subset (<= 200 + 32), not all 2,000!
        assert hdv_cache.stats().misses <= 232

        # 2. Warm latency on 2,000 records should be very fast.
        t0 = time.perf_counter()
        warm_response = retriever.retrieve_with_abstention(
            req,
            records,
            fts_index=fts_index,
            vector_cache=hdv_cache,
        )
        warm_ms = (time.perf_counter() - t0) * 1000.0
        assert warm_response.results[0].memory.id == "mem-0120"
        assert warm_ms < 250.0, f"Warm prefiltered query too slow: {warm_ms:.2f} ms"

        # 3. Recency fallback catches recent morphological near-match ("apple" vs "apples").
        recent_req = RetrievalRequest(scope=scope, query="apple", limit=5)
        recent_resp = retriever.retrieve_with_abstention(
            recent_req,
            records,
            fts_index=fts_index,
            vector_cache=hdv_cache,
        )
        assert recent_resp.candidate_count == 2_000
        # Even if abstained or returned, mem-1995 was scored via recency fallback.
        assert "mem-1995" in {
            r.memory.id for r in recent_resp.results
        } or hdv_cache.invalidate("mem-1995")

        fts_index.close()

    def test_small_corpus_below_threshold_is_identical_to_baseline(self) -> None:
        scope = MemoryScope(tenant_id="small-ws", user_id="u1", agent_id="assistant")
        records = [
            _make_record(
                f"m-{i}",
                f"Architecture note {i}: SQLite WAL mode checkpointing",
                scope=scope,
                updated_at=_BASE_TIME + timedelta(seconds=i),
            )
            for i in range(40)
        ]
        fts_index = ScopedFTSIndex(scope)
        fts_index.rebuild(records)

        default_ret = HybridRetriever()
        high_thresh_ret = HybridRetriever(prefilter_threshold=10_000)
        req = RetrievalRequest(scope=scope, query="SQLite WAL checkpointing", limit=5)

        r1 = default_ret.retrieve_with_abstention(req, records, fts_index=fts_index)
        r2 = high_thresh_ret.retrieve_with_abstention(req, records, fts_index=fts_index)
        assert r1 == r2
        fts_index.close()

    def test_prefilter_and_semantic_constructor_validation(self) -> None:
        with pytest.raises(ValueError, match="prefilter_threshold"):
            HybridRetriever(prefilter_threshold=0)
        with pytest.raises(ValueError, match="prefilter_threshold"):
            HybridRetriever(prefilter_threshold=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="prefilter_max_candidates"):
            HybridRetriever(prefilter_max_candidates=0)
        with pytest.raises(ValueError, match="prefilter_recent_fallback"):
            HybridRetriever(prefilter_recent_fallback=-1)
        with pytest.raises(ValueError, match="semantic_weight"):
            HybridRetriever(semantic_weight=1.5)
        with pytest.raises(ValueError, match="semantic_weight"):
            HybridRetriever(semantic_weight=math.nan)
        with pytest.raises(TypeError, match="SemanticEmbedder"):
            HybridRetriever(embedder=object())  # type: ignore[arg-type]


class TestSemanticEmbedderAndCache:
    def test_cosine_similarity_bounds_and_validation(self) -> None:
        assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
        assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(0.0)
        assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == pytest.approx(0.0)
        assert cosine_similarity([3.0, 4.0], [6.0, 8.0]) == pytest.approx(1.0)

        with pytest.raises(ValueError, match="non-empty"):
            cosine_similarity([], [])
        with pytest.raises(ValueError, match="mismatch"):
            cosine_similarity([1.0, 0.0], [1.0])
        with pytest.raises(ValueError, match="finite"):
            cosine_similarity([1.0, math.nan], [1.0, 0.0])
        with pytest.raises(ValueError, match="finite"):
            cosine_similarity([1.0, math.inf], [1.0, 0.0])
        with pytest.raises(ValueError, match="finite"):
            cosine_similarity([True, 0.0], [1.0, 0.0])  # type: ignore[list-item]
        with pytest.raises(TypeError, match="sequence"):
            cosine_similarity("abc", "abc")  # type: ignore[arg-type]

    def test_semantic_synonym_recall_abstention_and_utility_gating(self) -> None:
        scope = MemoryScope(tenant_id="sem-ws", user_id="u1", agent_id="assistant")

        # Deterministic conceptual embeddings with ZERO lexical overlap between synonyms:
        # dim 0: vehicle concept ("bil", "fordon", "automobile", "car")
        # dim 1: culinary concept ("pasta", "recipe")
        # dim 2: weather concept ("rain", "forecast")
        # dim 3: unrelated concept ("quantum", "banana")
        def concept_embed(text: str) -> tuple[float, float, float, float]:
            low = text.casefold()
            v = [0.0, 0.0, 0.0, 0.0]
            if any(w in low for w in ("bil", "fordon", "automobile", "car")):
                v[0] += 1.0
            if any(w in low for w in ("pasta", "recipe", "lasagna")):
                v[1] += 1.0
            if any(w in low for w in ("rain", "forecast", "storm")):
                v[2] += 1.0
            if any(w in low for w in ("quantum", "banana")):
                v[3] += 1.0
            if v == [0.0, 0.0, 0.0, 0.0]:
                v = [0.05, 0.05, 0.05, 0.05]
            return (v[0], v[1], v[2], v[3])

        embedder = CallableEmbedder(concept_embed)
        assert isinstance(embedder, SemanticEmbedder)

        records = [
            _make_record("m-fordon", "Parkerat fordon i garaget", scope=scope),
            _make_record("m-car", "Blue car ready for inspection", scope=scope),
            _make_record("m-pasta", "Homemade lasagna recipe with basil", scope=scope),
            _make_record("m-weather", "Heavy rain expected in forecast", scope=scope),
        ]
        emb_cache = ScopedEmbeddingCache(scope)
        retriever = HybridRetriever(embedder=embedder, semantic_weight=0.50)

        # 1. Swedish zero-lexical-overlap synonym: "bil" -> "fordon"
        resp_sv = retriever.retrieve_with_abstention(
            RetrievalRequest(scope=scope, query="bil", limit=3),
            records,
            embedding_cache=emb_cache,
        )
        assert not resp_sv.abstained
        assert resp_sv.results[0].memory.id in {"m-fordon", "m-car"}
        assert {"m-fordon", "m-car"}.issubset(
            {r.memory.id for r in resp_sv.results[:2]}
        )

        # 2. English zero-lexical-overlap synonym: "automobile" -> "car"
        resp_en = retriever.retrieve_with_abstention(
            RetrievalRequest(scope=scope, query="automobile", limit=3),
            records,
            embedding_cache=emb_cache,
        )
        assert not resp_en.abstained
        assert resp_en.results[0].memory.id in {"m-fordon", "m-car"}
        # Second query reused cached record embeddings!
        assert emb_cache.stats().hits == 4

        # 3. Unrelated query with zero semantic/lexical match MUST still abstain.
        resp_unrelated = retriever.retrieve_with_abstention(
            RetrievalRequest(scope=scope, query="quantum banana", limit=3),
            records,
            embedding_cache=emb_cache,
        )
        assert resp_unrelated.abstained
        assert resp_unrelated.results == ()

        # 4. Astra P2-C: high-utility unrelated memory must NOT beat synonym match.
        resp_util = retriever.retrieve_with_abstention(
            RetrievalRequest(scope=scope, query="bil", limit=3),
            records,
            embedding_cache=emb_cache,
            utility_scores={
                "m-fordon": 0.40,
                "m-car": 0.35,
                "m-pasta": 0.99,
                "m-weather": 0.99,
            },
            utility_weight=0.40,
        )
        assert not resp_util.abstained
        assert resp_util.results[0].memory.id in {"m-fordon", "m-car"}

        # 5. semantic_weight=0.0 disables embedder completely (zero calls, bit-identical).
        calls = 0

        def counting_embed(text: str) -> tuple[float, ...]:
            nonlocal calls
            calls += 1
            return concept_embed(text)

        baseline = HybridRetriever()
        resp_zero = retriever.retrieve_with_abstention(
            RetrievalRequest(scope=scope, query="lasagna recipe", limit=3),
            records,
            embedder=CallableEmbedder(counting_embed),
            semantic_weight=0.0,
        )
        resp_base = baseline.retrieve_with_abstention(
            RetrievalRequest(scope=scope, query="lasagna recipe", limit=3),
            records,
        )
        assert calls == 0
        assert resp_zero == resp_base

    def test_scoped_embedding_cache_lifecycle_and_exact_scope_isolation(self) -> None:
        scope_a = MemoryScope(tenant_id="ws-a", user_id="u1", agent_id="assistant")
        scope_b = MemoryScope(tenant_id="ws-b", user_id="u1", agent_id="assistant")

        calls: list[str] = []

        def track_embed(text: str) -> tuple[float, float]:
            calls.append(text)
            return (float(len(text)), 1.0)

        embedder = CallableEmbedder(track_embed)
        cache = ScopedEmbeddingCache(scope_a, max_entries=2)

        r1 = _make_record("r1", "alpha", scope=scope_a)
        r2 = _make_record("r2", "beta", scope=scope_a)
        r3 = _make_record("r3", "gamma", scope=scope_a)
        r_other = _make_record("r-other", "foreign", scope=scope_b)

        # Cross-scope record rejected immediately.
        with pytest.raises(ExactScopeError):
            cache.get_or_embed(r_other, embedder)

        # Cross-scope cache rejected by HybridRetriever immediately.
        retriever = HybridRetriever(embedder=embedder, semantic_weight=0.4)
        with pytest.raises(ExactScopeError):
            retriever.retrieve_with_abstention(
                RetrievalRequest(scope=scope_b, query="alpha"),
                [r_other],
                embedding_cache=cache,
            )

        # Cache miss -> hit -> revision invalidation -> LRU eviction.
        v1 = cache.get_or_embed(r1, embedder)
        v1_again = cache.get_or_embed(r1, embedder)
        assert v1 == v1_again
        assert cache.stats().misses == 1
        assert cache.stats().hits == 1
        assert cache.stats().hit_rate == pytest.approx(0.5)

        # Updated content triggers automatic miss under same memory ID.
        r1_edited = _make_record(
            "r1",
            "alpha updated",
            scope=scope_a,
            updated_at=_BASE_TIME + timedelta(seconds=10),
        )
        v1_new = cache.get_or_embed(r1_edited, embedder)
        assert v1_new != v1
        assert cache.stats().misses == 2

        # Exceeding max_entries=2 evicts LRU entry.
        cache.get_or_embed(r2, embedder)
        cache.get_or_embed(r3, embedder)
        assert len(cache) == 2
        assert cache.stats().evictions == 1

        # Invalidate + clear.
        assert cache.invalidate("r3") is True
        assert cache.invalidate("nonexistent") is False
        cache.clear(reset_stats=True)
        assert len(cache) == 0
        assert cache.stats().hits == 0
        assert cache.stats().misses == 0

    def test_fastembed_adapter_raises_clean_import_error_when_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Force ImportError even in environments where fastembed might be installed.
        monkeypatch.setitem(sys.modules, "fastembed", None)
        with pytest.raises(ImportError) as exc_info:
            FastEmbedAdapter()
        assert str(exc_info.value) == (
            "FastEmbedAdapter requires optional dependency 'fastembed'. "
            'Install with: pip install "mnemocore[semantic]"'
        )

    def test_fastembed_adapter_delegates_when_mocked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _FakeTextEmbedding:
            def __init__(self, model_name: str, **kwargs: Any) -> None:
                self.model_name = model_name
                self.kwargs = kwargs

            def embed(self, texts: list[str]) -> list[list[float]]:
                return [[0.6, 0.8] for _ in texts]

        fake_mod = type(sys)("fastembed")
        fake_mod.TextEmbedding = _FakeTextEmbedding  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fastembed", fake_mod)

        adapter = FastEmbedAdapter(model_name="BAAI/bge-small-en-v1.5", threads=2)
        assert adapter.model_name == "BAAI/bge-small-en-v1.5"
        assert isinstance(adapter, SemanticEmbedder)
        assert adapter.embed("hello world") == (0.6, 0.8)
