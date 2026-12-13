"""Deterministic lexical, FTS5 BM25, and BinaryHDV retrieval over AgentMemory."""

from __future__ import annotations

import hashlib
import re
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from mnemocore.agent_memory import MemoryRecord

from .contracts import HybridRecallResult, RetrievalRequest
from .fts_index import ScopedFTSIndex

_TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
_HDV_BITS = 256
_HDV_MINIMUM_SIMILARITY = 0.60


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(_TOKEN_PATTERN.findall(text.casefold()))


def _hdv_features(text: str) -> tuple[str, ...]:
    """Return stable token and character features for local HDV encoding.

    Character trigrams let the binary strategy recognize close word forms
    (for example ``apple`` and ``apples``) even when lexical token matching
    has no candidate.  Feature prefixes keep token and character namespaces
    distinct.
    """
    features: list[str] = []
    for token in _tokens(text):
        features.append(f"token:{token}")
        padded = f"^{token}$"
        features.extend(
            f"gram:{padded[index : index + 3]}"
            for index in range(max(1, len(padded) - 2))
        )
    return tuple(features)


def lexical_similarity(query: str, content: str) -> float:
    """Return query-token coverage, a deterministic lexical retrieval score."""
    query_tokens = frozenset(_tokens(query))
    if not query_tokens:
        return 0.0
    return len(query_tokens.intersection(_tokens(content))) / len(query_tokens)


class BinaryHDV:
    """A local deterministic binary hypervector encoder with no external model."""

    bits = _HDV_BITS

    @classmethod
    def encode(cls, text: str) -> int:
        """Bundle token hashes into one fixed-width binary hypervector."""
        votes = [0] * cls.bits
        for feature in _hdv_features(text):
            value = int.from_bytes(
                hashlib.sha256(feature.encode("utf-8")).digest(), "big"
            )
            for bit in range(cls.bits):
                votes[bit] += 1 if value & (1 << bit) else -1
        vector = 0
        for bit, vote in enumerate(votes):
            if vote >= 0:
                vector |= 1 << bit
        return vector

    @classmethod
    def similarity_from_vectors(cls, left: int, right: int) -> float:
        """Return normalized Hamming similarity between two pre-encoded vectors."""
        distance = (left ^ right).bit_count()
        return 1.0 - distance / cls.bits

    @classmethod
    def similarity(cls, left: str, right: str) -> float:
        """Return normalized Hamming similarity between two encoded texts."""
        return cls.similarity_from_vectors(cls.encode(left), cls.encode(right))


class DeterministicHybridRetriever:
    """Exact-scope union of HDV and lexical candidates with hybrid ranking."""

    def retrieve(
        self,
        request: RetrievalRequest,
        records: Iterable[MemoryRecord],
    ) -> tuple[HybridRecallResult, ...]:
        query_hdv = BinaryHDV.encode(request.query)
        candidates: dict[str, HybridRecallResult] = {}
        for memory in records:
            if memory.scope != request.scope:
                continue
            lexical_score = lexical_similarity(request.query, memory.content)
            hdv_score = BinaryHDV.similarity_from_vectors(
                query_hdv, BinaryHDV.encode(memory.content)
            )
            hybrid_score = (lexical_score + hdv_score) / 2.0
            result = HybridRecallResult(
                memory=memory,
                lexical_score=lexical_score,
                hdv_score=hdv_score,
                score=hybrid_score,
            )
            if hdv_score >= _HDV_MINIMUM_SIMILARITY:
                candidates[memory.id] = result
            if lexical_score > 0.0:
                candidates[memory.id] = result

        results = list(candidates.values())
        results.sort(
            key=lambda result: (
                -result.score,
                -result.hdv_score,
                -result.lexical_score,
                result.memory.id,
            )
        )
        return tuple(results[: request.limit])


@dataclass(frozen=True, slots=True)
class AbstentionConfig:
    """Deterministic score-distribution-shape abstention thresholds.

    Controls when :class:`HybridRetriever` abstains (returns no hits) for
    queries whose score distribution looks like unanswerable noise rather than
    a genuine memory match.
    """

    enabled: bool = True
    min_top_score: float = 0.25
    min_hdv_only_score: float = 0.68
    min_flat_candidates: int = 3
    min_spread: float = 0.03

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_top_score <= 1.0:
            raise ValueError("min_top_score must be between 0 and 1")
        if not 0.0 <= self.min_hdv_only_score <= 1.0:
            raise ValueError("min_hdv_only_score must be between 0 and 1")
        if self.min_flat_candidates < 2:
            raise ValueError("min_flat_candidates must be >= 2")
        if self.min_spread < 0.0:
            raise ValueError("min_spread must be non-negative")


@dataclass(frozen=True, slots=True)
class AbstentionDecision:
    """Inspectable outcome of score-distribution-shape abstention."""

    abstained: bool
    reason: str
    top_score: float
    margin: float


def evaluate_abstention(
    results: Sequence[HybridRecallResult],
    config: AbstentionConfig | None = None,
    *,
    has_lexical_evidence: bool | None = None,
) -> AbstentionDecision:
    """Decide whether a ranked retrieval list should abstain (unanswerable/noise).

    Pure-stdlib, LLM-free decision based on:
    1. Absolute top-1 score floor (``min_top_score``).
    2. Higher HDV-only floor when the top hit has zero lexical/FTS overlap
       (``min_hdv_only_score``), preventing chance Hamming collisions on
       unrelated queries.
    3. Flat-distribution check when multiple HDV-only candidates sit in an
       undifferentiated noise band (``top1 - median < min_spread``).
    """
    cfg = AbstentionConfig() if config is None else config
    if not results:
        return AbstentionDecision(
            abstained=True,
            reason="no_candidates",
            top_score=0.0,
            margin=0.0,
        )

    top = results[0]
    second_score = results[1].score if len(results) > 1 else 0.0
    margin = round(max(0.0, top.score - second_score), 6)

    if not cfg.enabled:
        return AbstentionDecision(
            abstained=False,
            reason="abstention_disabled",
            top_score=top.score,
            margin=margin,
        )

    if top.score < cfg.min_top_score:
        return AbstentionDecision(
            abstained=True,
            reason="below_score_floor",
            top_score=top.score,
            margin=margin,
        )

    lexical_present = (
        has_lexical_evidence
        if has_lexical_evidence is not None
        else top.lexical_score > 0.0
    )
    if not lexical_present:
        if top.hdv_score < cfg.min_hdv_only_score:
            return AbstentionDecision(
                abstained=True,
                reason="weak_hdv_only_match",
                top_score=top.score,
                margin=margin,
            )
        if len(results) >= cfg.min_flat_candidates:
            med = statistics.median(r.score for r in results)
            spread = top.score - med
            if spread < cfg.min_spread:
                return AbstentionDecision(
                    abstained=True,
                    reason="flat_score_distribution",
                    top_score=top.score,
                    margin=round(max(0.0, spread), 6),
                )

    return AbstentionDecision(
        abstained=False,
        reason="confident",
        top_score=top.score,
        margin=margin,
    )


@dataclass(frozen=True, slots=True)
class HybridRetrievalResponse:
    """Full response from :class:`HybridRetriever` including abstention metadata."""

    results: tuple[HybridRecallResult, ...]
    abstained: bool
    abstention: AbstentionDecision
    fts_backend: str
    candidate_count: int


FusionMode = Literal["convex", "rrf"]


class HybridRetriever:
    """Exact-scope FTS5 BM25 + BinaryHDV retriever with fusion and abstention.

    Combines an optional rebuildable :class:`ScopedFTSIndex` (SQLite FTS5 BM25
    with pure-Python Okapi BM25 fallback) and :class:`BinaryHDV` via calibrated
    convex combination or Reciprocal Rank Fusion (RRF), then applies
    score-distribution-shape abstention.
    """

    def __init__(
        self,
        *,
        fusion_mode: FusionMode = "convex",
        fts_weight: float = 0.50,
        lexical_weight: float = 0.20,
        hdv_weight: float = 0.30,
        rrf_k: int = 60,
        hdv_min_similarity: float = _HDV_MINIMUM_SIMILARITY,
        use_fts5: bool | None = None,
        abstention: AbstentionConfig | None = None,
    ) -> None:
        if fusion_mode not in ("convex", "rrf"):
            raise ValueError("fusion_mode must be 'convex' or 'rrf'")
        if fts_weight < 0.0 or lexical_weight < 0.0 or hdv_weight < 0.0:
            raise ValueError("fusion weights must be non-negative")
        if (fts_weight + lexical_weight + hdv_weight) <= 0.0:
            raise ValueError("at least one fusion weight must be positive")
        if not isinstance(rrf_k, int) or isinstance(rrf_k, bool) or rrf_k < 1:
            raise ValueError("rrf_k must be a positive integer")
        if not 0.0 <= hdv_min_similarity <= 1.0:
            raise ValueError("hdv_min_similarity must be between 0 and 1")

        self._fusion_mode = fusion_mode
        total_w = fts_weight + lexical_weight + hdv_weight
        self._fts_weight = fts_weight / total_w
        self._lexical_weight = lexical_weight / total_w
        self._hdv_weight = hdv_weight / total_w
        self._rrf_k = rrf_k
        self._hdv_min_similarity = hdv_min_similarity
        self._use_fts5 = use_fts5
        self._abstention = AbstentionConfig() if abstention is None else abstention

    def retrieve_with_abstention(
        self,
        request: RetrievalRequest,
        records: Iterable[MemoryRecord],
        *,
        fts_index: ScopedFTSIndex | None = None,
    ) -> HybridRetrievalResponse:
        """Retrieve scoped records with FTS5/BM25 + HDV fusion and abstention."""
        scoped_records = [memory for memory in records if memory.scope == request.scope]
        if not scoped_records:
            decision = evaluate_abstention((), self._abstention)
            backend_name = (
                fts_index.backend
                if fts_index is not None
                else ("fts5" if self._use_fts5 is not False else "bm25_fallback")
            )
            return HybridRetrievalResponse(
                results=(),
                abstained=decision.abstained,
                abstention=decision,
                fts_backend=backend_name,
                candidate_count=0,
            )

        records_by_id = {memory.id: memory for memory in scoped_records}
        owned_index: ScopedFTSIndex | None = None
        if fts_index is None:
            owned_index = ScopedFTSIndex(request.scope, use_fts5=self._use_fts5)
            owned_index.rebuild(scoped_records)
            active_index = owned_index
        else:
            active_index = fts_index

        try:
            fts_limit = max(request.limit * 4, 50)
            fts_matches = active_index.search(
                request.scope, request.query, limit=fts_limit
            )
            fts_backend = active_index.backend
        finally:
            if owned_index is not None:
                owned_index.close()

        fts_scores = {
            m.memory_id: m.score for m in fts_matches if m.memory_id in records_by_id
        }
        fts_ranks = {
            m.memory_id: m.rank for m in fts_matches if m.memory_id in records_by_id
        }

        query_hdv = BinaryHDV.encode(request.query)
        hdv_scores: dict[str, float] = {}
        lex_scores: dict[str, float] = {}
        candidate_ids: set[str] = set(fts_scores.keys())

        for memory in scoped_records:
            lex_score = lexical_similarity(request.query, memory.content)
            hdv_score = BinaryHDV.similarity_from_vectors(
                query_hdv, BinaryHDV.encode(memory.content)
            )
            lex_scores[memory.id] = lex_score
            hdv_scores[memory.id] = hdv_score
            if lex_score > 0.0 or hdv_score >= self._hdv_min_similarity:
                candidate_ids.add(memory.id)

        if not candidate_ids:
            decision = evaluate_abstention((), self._abstention)
            return HybridRetrievalResponse(
                results=(),
                abstained=decision.abstained,
                abstention=decision,
                fts_backend=fts_backend,
                candidate_count=len(scoped_records),
            )

        # Compute HDV ranks among candidates for RRF mode.
        hdv_ranked_ids = sorted(
            candidate_ids,
            key=lambda mid: (-hdv_scores[mid], mid),
        )
        hdv_ranks = {mid: idx for idx, mid in enumerate(hdv_ranked_ids, start=1)}

        fused_results: list[HybridRecallResult] = []
        for mid in candidate_ids:
            memory = records_by_id[mid]
            fts_score = fts_scores.get(mid, 0.0)
            lex_score = lex_scores[mid]
            hdv_score = hdv_scores[mid]
            combined_lexical = min(1.0, max(lex_score, fts_score))

            if self._fusion_mode == "convex":
                fused = (
                    self._fts_weight * fts_score
                    + self._lexical_weight * lex_score
                    + self._hdv_weight * hdv_score
                )
            else:
                # Calibrated Reciprocal Rank Fusion normalized into [0, 1].
                rrf_raw = 0.0
                max_possible = 0.0
                if fts_ranks:
                    max_possible += 1.0 / (self._rrf_k + 1)
                    if mid in fts_ranks:
                        rrf_raw += 1.0 / (self._rrf_k + fts_ranks[mid])
                max_possible += 1.0 / (self._rrf_k + 1)
                rrf_raw += 1.0 / (self._rrf_k + hdv_ranks[mid])
                # Blend normalized RRF rank score with raw strength so weak
                # single-signal noise cannot reach 1.0 merely by ranking #1.
                rrf_norm = rrf_raw / max_possible if max_possible > 0.0 else 0.0
                strength = max(combined_lexical, hdv_score)
                fused = rrf_norm * strength

            fused = max(0.0, min(1.0, fused))
            fused_results.append(
                HybridRecallResult(
                    memory=memory,
                    lexical_score=combined_lexical,
                    hdv_score=hdv_score,
                    score=fused,
                )
            )

        fused_results.sort(
            key=lambda result: (
                -result.score,
                -result.lexical_score,
                -result.hdv_score,
                result.memory.id,
            )
        )

        top_lexical_evidence = (
            fused_results[0].lexical_score > 0.0 if fused_results else False
        )
        decision = evaluate_abstention(
            fused_results,
            self._abstention,
            has_lexical_evidence=top_lexical_evidence,
        )
        if decision.abstained:
            return HybridRetrievalResponse(
                results=(),
                abstained=True,
                abstention=decision,
                fts_backend=fts_backend,
                candidate_count=len(scoped_records),
            )

        return HybridRetrievalResponse(
            results=tuple(fused_results[: request.limit]),
            abstained=False,
            abstention=decision,
            fts_backend=fts_backend,
            candidate_count=len(scoped_records),
        )

    def retrieve(
        self,
        request: RetrievalRequest,
        records: Iterable[MemoryRecord],
        *,
        fts_index: ScopedFTSIndex | None = None,
    ) -> tuple[HybridRecallResult, ...]:
        """Return ranked hits, or ``()`` when abstention triggers."""
        return self.retrieve_with_abstention(
            request, records, fts_index=fts_index
        ).results
