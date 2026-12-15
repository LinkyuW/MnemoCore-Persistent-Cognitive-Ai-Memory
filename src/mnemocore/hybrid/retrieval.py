"""Deterministic lexical, FTS5 BM25, and BinaryHDV retrieval over AgentMemory."""

from __future__ import annotations

import functools
import hashlib
import heapq
import math
import re
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Literal

from mnemocore.agent_memory import MemoryKind, MemoryRecord
from mnemocore.agent_memory.models import utc_now
from mnemocore.agent_memory.recall_keywords import recall_keywords_of

from .contracts import ExactScopeError, HybridRecallResult, RetrievalRequest
from .eligibility import dedupe_latest_revisions, is_retrievable
from .fts_index import DEFAULT_STOPWORDS, ScopedFTSIndex, _tokenize
from .semantic import (
    ScopedEmbeddingCache,
    SemanticEmbedder,
    _validate_vector,
    binary_hamming_similarity,
    dot_product_clamped,
    l2_normalize_validated,
    quantize_binary,
)
from .vector_cache import ScopedHDVCache

_TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
_HDV_BITS = 256
_HDV_MINIMUM_SIMILARITY = 0.60
_MORPH_PREFIX_LEN = 4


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


def _token_set(text: str) -> frozenset[str]:
    return frozenset(_tokens(text))


def lexical_similarity(query: str, content: str) -> float:
    """Return query-token coverage, a deterministic lexical retrieval score."""
    query_tokens = frozenset(_tokens(query))
    if not query_tokens:
        return 0.0
    return len(query_tokens.intersection(_tokens(content))) / len(query_tokens)


def _lexical_similarity_cached(
    query_tokens: frozenset[str],
    memory: MemoryRecord,
    vector_cache: ScopedHDVCache | None,
) -> float:
    """``lexical_similarity`` with the record's token set reused from the cache.

    Returns exactly the same value as ``lexical_similarity(query, content)``.
    """
    if not query_tokens:
        return 0.0
    content_tokens = (
        vector_cache.get_or_tokenize(memory, tokenize=_token_set)
        if vector_cache is not None
        else _token_set(memory.content)
    )
    return len(query_tokens.intersection(content_tokens)) / len(query_tokens)


def coverage_evidence(memory: MemoryRecord) -> str:
    """Text the abstention coverage check may match: content plus recall keywords.

    Recall keywords are written so a question can find the memory without
    sharing its wording, so the coverage gate must see them too; otherwise a
    memory found only through its keywords would always be abstained on.
    """
    keywords = recall_keywords_of(memory.metadata)
    if not keywords:
        return memory.content
    return memory.content + "\n" + " ".join(keywords)


def informative_query_coverage(
    query: str,
    content: str,
    *,
    stopwords: frozenset[str] = DEFAULT_STOPWORDS,
) -> tuple[int, int, float]:
    """Measure how many informative (non-stopword) query terms are covered.

    Counts a query term as covered when it appears verbatim in *content* or
    shares a 4+ character prefix with a content token (capturing common
    inflections such as ``compressing``/``compressed`` or ``snapshot``/``snapshots``
    without conflating unrelated attribute words).

    Returns ``(matched_count, total_query_terms, coverage_ratio)``.
    """
    q_terms = tuple(dict.fromkeys(_tokenize(query, stopwords)))
    if not q_terms:
        return (0, 0, 0.0)
    c_terms = frozenset(_tokenize(content, stopwords))
    if not c_terms:
        return (0, len(q_terms), 0.0)

    c_prefixes = frozenset(
        tok[:_MORPH_PREFIX_LEN] for tok in c_terms if len(tok) >= _MORPH_PREFIX_LEN
    )
    matched = 0
    for qt in q_terms:
        if qt in c_terms or (
            len(qt) >= _MORPH_PREFIX_LEN and qt[:_MORPH_PREFIX_LEN] in c_prefixes
        ):
            matched += 1
    return (matched, len(q_terms), matched / len(q_terms))


@functools.lru_cache(maxsize=8192)
def _hash_hdv_feature(feature: str) -> int:
    """Return the deterministic 256-bit SHA-256 integer hash for one HDV feature."""
    return int.from_bytes(hashlib.sha256(feature.encode("utf-8")).digest(), "big")


class BinaryHDV:
    """A local deterministic binary hypervector encoder with no external model."""

    bits = _HDV_BITS

    @classmethod
    def encode(cls, text: str) -> int:
        """Bundle token hashes into one fixed-width binary hypervector.

        Uses a bit-parallel ripple binary counter over Python arbitrary-precision
        integers and an ``O(log n_features)`` bit-parallel threshold comparison,
        producing outputs 100% bit-for-bit identical to per-bit majority voting
        (with ties resolved to ``1``).
        """
        features = _hdv_features(text)
        n_features = len(features)
        full_mask = (1 << cls.bits) - 1
        if n_features == 0:
            return full_mask

        # Long texts repeat the same tokens and trigrams many times.  Hash each
        # distinct feature once and add it with its multiplicity: for every set
        # bit ``j`` of the count, ripple-add the hash starting at plane ``j``
        # (adding ``2**j`` to each selected per-bit counter).  The resulting
        # counters, and therefore the majority vote, are identical to adding
        # the feature ``count`` times.
        hash_feature = _hash_hdv_feature
        planes: list[int] = []
        for feature, count in Counter(features).items():
            value = hash_feature(feature)
            start = 0
            while count:
                if count & 1:
                    while len(planes) < start:
                        planes.append(0)
                    carry = value
                    idx = start
                    while carry:
                        if idx == len(planes):
                            planes.append(carry)
                            break
                        plane = planes[idx]
                        planes[idx] = plane ^ carry
                        carry = plane & carry
                        idx += 1
                count >>= 1
                start += 1

        threshold = (n_features + 1) // 2
        num_planes = max(len(planes), threshold.bit_length())
        ge_mask = full_mask
        for idx in range(num_planes):
            plane = planes[idx] if idx < len(planes) else 0
            if (threshold >> idx) & 1:
                ge_mask &= plane
            else:
                ge_mask |= plane
        return ge_mask & full_mask

    @classmethod
    def similarity_from_vectors(cls, left: int, right: int) -> float:
        """Return normalized Hamming similarity between two pre-encoded vectors."""
        full_mask = (1 << cls.bits) - 1
        if (
            isinstance(left, bool)
            or not isinstance(left, int)
            or isinstance(right, bool)
            or not isinstance(right, int)
        ):
            raise TypeError("vectors must be integers")
        if not (0 <= left <= full_mask) or not (0 <= right <= full_mask):
            raise ValueError(f"vectors must be unsigned {cls.bits}-bit integers")
        distance = ((left & full_mask) ^ (right & full_mask)).bit_count()
        return 1.0 - distance / cls.bits

    @classmethod
    def similarity(cls, left: str, right: str) -> float:
        """Return normalized Hamming similarity between two encoded texts."""
        return cls.similarity_from_vectors(cls.encode(left), cls.encode(right))


class DeterministicHybridRetriever:
    """Exact-scope union of HDV and lexical candidates with hybrid ranking.

    Experimental: no shipped surface calls this; may change or be removed in any minor release (see ``mnemocore.experimental``).
    """

    def retrieve(
        self,
        request: RetrievalRequest,
        records: Iterable[MemoryRecord],
        *,
        vector_cache: ScopedHDVCache | None = None,
    ) -> tuple[HybridRecallResult, ...]:
        if vector_cache is not None and vector_cache.scope != request.scope:
            raise ExactScopeError(
                "vector_cache scope does not match the retrieval request scope"
            )
        # Deduplicate keeping the latest revision per ID BEFORE is_retrievable()
        # so a newer quarantined/forgotten revision suppresses an older active
        # copy regardless of the order the caller supplied the snapshots in.
        latest_scoped = dedupe_latest_revisions(
            memory for memory in records if memory.scope == request.scope
        )

        query_has_features = bool(_hdv_features(request.query))
        query_hdv = BinaryHDV.encode(request.query) if query_has_features else 0
        query_tokens = _token_set(request.query)
        candidates: dict[str, HybridRecallResult] = {}
        for memory in latest_scoped.values():
            if not is_retrievable(memory):
                continue
            if query_has_features:
                record_hdv = (
                    vector_cache.get_or_encode(memory, encode=BinaryHDV.encode)
                    if vector_cache is not None
                    else BinaryHDV.encode(memory.content)
                )
                hdv_score = BinaryHDV.similarity_from_vectors(query_hdv, record_hdv)
            else:
                hdv_score = 0.0
            lexical_score = _lexical_similarity_cached(
                query_tokens, memory, vector_cache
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
    """Deterministic channel-specific score-shape abstention thresholds.

    Separates ranking from confidence:
    - HDV-only matches (zero lexical/FTS evidence) are gated directly on raw
      ``hdv_score >= min_hdv_only_score`` and distribution flatness, never by
      the weighted convex ``min_top_score`` floor (which otherwise contradicts
      ``min_hdv_only_score`` when ``hdv_weight < 1``).
    - Lexical/FTS-backed matches are gated on ``min_top_score`` and informative
      query-term coverage so single-entity topical collisions (e.g. matching an
      entity name while missing the requested attribute) abstain cleanly.
    """

    enabled: bool = True
    min_top_score: float = 0.25
    min_hdv_only_score: float = 0.68
    min_query_term_coverage: float = 0.30
    require_multi_term_match: bool = True
    min_flat_candidates: int = 3
    min_spread: float = 0.03

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a bool")
        if not isinstance(self.require_multi_term_match, bool):
            raise ValueError("require_multi_term_match must be a bool")
        for name in (
            "min_top_score",
            "min_hdv_only_score",
            "min_query_term_coverage",
        ):
            val = getattr(self, name)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or not 0.0 <= val <= 1.0
            ):
                raise ValueError(f"{name} must be a finite number between 0 and 1")
        if (
            isinstance(self.min_flat_candidates, bool)
            or not isinstance(self.min_flat_candidates, int)
            or self.min_flat_candidates < 2
        ):
            raise ValueError("min_flat_candidates must be an integer >= 2")
        if (
            isinstance(self.min_spread, bool)
            or not isinstance(self.min_spread, (int, float))
            or not math.isfinite(self.min_spread)
            or self.min_spread < 0.0
        ):
            raise ValueError("min_spread must be a non-negative finite number")


@dataclass(frozen=True, slots=True)
class AbstentionDecision:
    """Inspectable outcome of channel-specific score-shape abstention."""

    abstained: bool
    reason: str
    top_score: float
    margin: float


def evaluate_abstention(
    results: Sequence[HybridRecallResult],
    config: AbstentionConfig | None = None,
    *,
    has_lexical_evidence: bool | None = None,
    query: str | None = None,
    semantic_scores: Mapping[str, float] | None = None,
) -> AbstentionDecision:
    """Decide whether a ranked retrieval list should abstain (unanswerable/noise).

    Pure-stdlib, LLM-free channel-specific gate:
    1. **HDV-only / Semantic-only channel** (no lexical/FTS evidence): gated
       directly on raw ``top.hdv_score >= min_hdv_only_score`` (or strong
       semantic similarity ``top_semantic >= min_hdv_only_score``) and
       distribution flatness, so legitimate morphological or synonym matches
       are not suppressed by convex weight scaling.
    2. **Lexical/FTS channel**: gated on ``top.score >= min_top_score`` plus
       informative query-term coverage when *query* is provided (unless strong
       semantic evidence confirms conceptual alignment), rejecting deceptive
       single-entity partial overlaps on multi-term questions.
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

    top_semantic = (
        semantic_scores.get(top.memory.id) if semantic_scores is not None else None
    )
    strong_semantic = (
        top_semantic is not None and top_semantic >= cfg.min_hdv_only_score
    )

    lexical_present = (
        has_lexical_evidence
        if has_lexical_evidence is not None
        else top.lexical_score > 0.0
    )
    if not lexical_present:
        if strong_semantic and top_semantic is not None and semantic_scores is not None:
            if len(results) >= cfg.min_flat_candidates:
                med_sem = statistics.median(
                    semantic_scores.get(r.memory.id, 0.0) for r in results
                )
                spread = top_semantic - med_sem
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
        if top.hdv_score < cfg.min_hdv_only_score:
            reason = (
                "below_score_floor"
                if top.score < cfg.min_top_score
                else "weak_hdv_only_match"
            )
            return AbstentionDecision(
                abstained=True,
                reason=reason,
                top_score=top.score,
                margin=margin,
            )
        if len(results) >= cfg.min_flat_candidates:
            med_hdv = statistics.median(r.hdv_score for r in results)
            spread = top.hdv_score - med_hdv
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

    if top.score < cfg.min_top_score:
        return AbstentionDecision(
            abstained=True,
            reason="below_score_floor",
            top_score=top.score,
            margin=margin,
        )

    if query is not None and not strong_semantic:
        matched, total, coverage = informative_query_coverage(
            query, coverage_evidence(top.memory)
        )
        if total >= 2 and cfg.require_multi_term_match and matched < 2:
            return AbstentionDecision(
                abstained=True,
                reason="insufficient_query_coverage",
                top_score=top.score,
                margin=margin,
            )
        if total >= 1 and coverage < cfg.min_query_term_coverage:
            return AbstentionDecision(
                abstained=True,
                reason="insufficient_query_coverage",
                top_score=top.score,
                margin=margin,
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
StrategyBoostLevel = Literal["low", "normal", "high"]

_STRATEGY_BOOST_DIVISORS: dict[str, float] = {
    "low": 0.5,
    "normal": 1.0,
    "high": 2.0,
}
_VALID_STRATEGY_ARMS = frozenset({"lexical", "hdv", "ppr"})


DEFAULT_KIND_HALF_LIVES_DAYS: Mapping[str, float | None] = MappingProxyType(
    {
        MemoryKind.OBSERVATION.value: 14.0,
        MemoryKind.EPISODE.value: 21.0,
        MemoryKind.SUMMARY.value: 45.0,
        MemoryKind.FACT.value: 90.0,
        MemoryKind.DECISION.value: 90.0,
        MemoryKind.PROCEDURE.value: 180.0,
        MemoryKind.PREFERENCE.value: None,
    }
)


def _normalize_kind_half_lives(
    mapping: Mapping[str, float | None],
) -> Mapping[str, float | None]:
    if not isinstance(mapping, Mapping):
        raise ValueError("kind_half_lives_days must be a mapping or None")
    normalized: dict[str, float | None] = {}
    for raw_key, raw_value in mapping.items():
        try:
            kind_key = (
                raw_key.value
                if isinstance(raw_key, MemoryKind)
                else MemoryKind(str(raw_key)).value
            )
        except ValueError as exc:
            raise ValueError(
                f"unknown memory kind {raw_key!r} in kind_half_lives_days"
            ) from exc
        if raw_value is None:
            normalized[kind_key] = None
        else:
            if (
                isinstance(raw_value, bool)
                or not isinstance(raw_value, (int, float))
                or not math.isfinite(raw_value)
                or raw_value <= 0.0
            ):
                raise ValueError(
                    f"half-life for kind {kind_key!r} must be a positive finite number or None"
                )
            normalized[kind_key] = float(raw_value)
    return MappingProxyType(normalized)


@dataclass(frozen=True, slots=True)
class DecayConfig:
    """Opt-in soft recency and access-aware decay configuration.

    Disabled by default so retrieval remains time-invariant unless explicitly
    enabled. When enabled, scores decay smoothly with ``half_life_days`` (or a
    per-kind half-life from ``kind_half_lives_days``) down to ``floor``
    (default ``0.3``) so older facts sink behind fresh ones without ever
    disappearing when nothing newer matches.
    """

    enabled: bool = False
    half_life_days: float = 30.0
    floor: float = 0.3
    access_boost: float = 0.1
    kind_half_lives_days: Mapping[str, float | None] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a bool")
        if (
            isinstance(self.half_life_days, bool)
            or not isinstance(self.half_life_days, (int, float))
            or not math.isfinite(self.half_life_days)
            or self.half_life_days <= 0.0
        ):
            raise ValueError("half_life_days must be a positive finite number")
        if (
            isinstance(self.floor, bool)
            or not isinstance(self.floor, (int, float))
            or not math.isfinite(self.floor)
            or not 0.0 < self.floor <= 1.0
        ):
            raise ValueError("floor must be a finite number in (0, 1]")
        if (
            isinstance(self.access_boost, bool)
            or not isinstance(self.access_boost, (int, float))
            or not math.isfinite(self.access_boost)
            or self.access_boost < 0.0
        ):
            raise ValueError("access_boost must be a non-negative finite number")
        if self.kind_half_lives_days is not None:
            object.__setattr__(
                self,
                "kind_half_lives_days",
                _normalize_kind_half_lives(self.kind_half_lives_days),
            )

    @classmethod
    def kind_aware(
        cls,
        *,
        enabled: bool = True,
        half_life_days: float = 30.0,
        min_factor: float = 0.3,
        access_boost_per_hit: float = 0.05,
        kind_half_lives_days: Mapping[str, float | None] | None = None,
    ) -> DecayConfig:
        """Build a decay config pre-populated with :data:`DEFAULT_KIND_HALF_LIVES_DAYS`."""
        merged: dict[str, float | None] = dict(DEFAULT_KIND_HALF_LIVES_DAYS)
        if kind_half_lives_days is not None:
            merged.update(_normalize_kind_half_lives(kind_half_lives_days))
        return cls(
            enabled=enabled,
            half_life_days=half_life_days,
            floor=min_factor,
            access_boost=access_boost_per_hit,
            kind_half_lives_days=merged,
        )


def compute_decay_factor(
    age_days: float,
    access_count: int = 0,
    config: DecayConfig | None = None,
    *,
    kind: MemoryKind | str | None = None,
) -> float:
    """Compute a soft recency/access multiplier in ``[config.floor, 1.0]``.

    Returns ``1.0`` when ``config`` is ``None``, ``config.enabled`` is ``False``,
    or ``kind`` maps to ``None`` in ``config.kind_half_lives_days``.
    """
    if config is None or not config.enabled:
        return 1.0
    if (
        isinstance(age_days, bool)
        or not isinstance(age_days, (int, float))
        or not math.isfinite(age_days)
    ):
        raise ValueError("age_days must be a finite number")
    if (
        isinstance(access_count, bool)
        or not isinstance(access_count, int)
        or access_count < 0
    ):
        raise ValueError("access_count must be a non-negative integer")

    effective_half_life = config.half_life_days
    if config.kind_half_lives_days is not None and kind is not None:
        kind_key = (
            kind.value if isinstance(kind, MemoryKind) else str(kind).strip().lower()
        )
        if kind_key in config.kind_half_lives_days:
            mapped = config.kind_half_lives_days[kind_key]
            if mapped is None:
                return 1.0
            effective_half_life = mapped

    clamped_age = max(0.0, float(age_days))
    base = math.pow(0.5, clamped_age / effective_half_life)
    boosted = base * (1.0 + config.access_boost * math.log1p(access_count))
    return max(config.floor, min(1.0, boosted))


def _resolve_strategy_divisors(
    strategy_boosts: Mapping[str, str] | None,
) -> tuple[float, float]:
    """Return validated ``(lexical_divisor, hdv_divisor)`` for rank-space RRF."""
    if strategy_boosts is None:
        return (1.0, 1.0)
    lexical_div = 1.0
    hdv_div = 1.0
    for arm, level in strategy_boosts.items():
        if arm not in _VALID_STRATEGY_ARMS:
            raise ValueError(
                f"unknown strategy boost arm {arm!r}; expected one of "
                f"{sorted(_VALID_STRATEGY_ARMS)}"
            )
        if not isinstance(level, str) or level not in _STRATEGY_BOOST_DIVISORS:
            raise ValueError(
                f"invalid strategy boost level {level!r} for arm {arm!r}; "
                "expected 'low', 'normal', or 'high'"
            )
        divisor = _STRATEGY_BOOST_DIVISORS[level]
        if arm == "lexical":
            lexical_div = divisor
        elif arm == "hdv":
            hdv_div = divisor
    return (lexical_div, hdv_div)


def _normalize_reference_time(reference_time: datetime | None) -> datetime:
    if reference_time is None:
        return utc_now()
    if reference_time.tzinfo is None or reference_time.utcoffset() is None:
        raise ValueError("reference_time must be timezone-aware")
    return reference_time.astimezone(timezone.utc)


def _extract_access_count(
    memory: MemoryRecord,
    access_counts: Mapping[str, int] | None,
) -> int:
    if access_counts is not None and memory.id in access_counts:
        count = access_counts[memory.id]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("access_counts values must be non-negative integers")
        return count
    meta_val = memory.metadata.get("access_count", 0)
    if isinstance(meta_val, int) and not isinstance(meta_val, bool) and meta_val >= 0:
        return meta_val
    return 0


class HybridRetriever:
    """Exact-scope FTS5 BM25 + BinaryHDV retriever with fusion and abstention.

    Combines an optional rebuildable :class:`ScopedFTSIndex` (SQLite FTS5 BM25
    with pure-Python Okapi BM25 fallback) and :class:`BinaryHDV` (optionally
    backed by a bounded per-scope :class:`ScopedHDVCache`) via calibrated
    convex combination or Reciprocal Rank Fusion (RRF), then applies
    channel-specific score-shape abstention.

    ``fts_weight``/``lexical_weight``/``hdv_weight`` apply to
    ``fusion_mode="convex"`` only. Under ``fusion_mode="rrf"`` ranking is
    derived from per-channel ranks and ``rrf_k`` (a ``strategy_boosts`` entry
    for ``"ppr"`` is accepted but unused), so changing those weights has no
    effect on the result order.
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
        prefilter_threshold: int = 1_000,
        prefilter_max_candidates: int = 300,
        prefilter_recent_fallback: int = 64,
        embedder: SemanticEmbedder | None = None,
        semantic_weight: float = 0.0,
        semantic_screen_k: int = 128,
    ) -> None:
        if fusion_mode not in ("convex", "rrf"):
            raise ValueError("fusion_mode must be 'convex' or 'rrf'")
        for w_name, w_val in (
            ("fts_weight", fts_weight),
            ("lexical_weight", lexical_weight),
            ("hdv_weight", hdv_weight),
        ):
            if (
                isinstance(w_val, bool)
                or not isinstance(w_val, (int, float))
                or not math.isfinite(w_val)
                or w_val < 0.0
            ):
                raise ValueError(f"{w_name} must be a non-negative finite number")
        if (fts_weight + lexical_weight + hdv_weight) <= 0.0:
            raise ValueError("at least one fusion weight must be positive")
        if not isinstance(rrf_k, int) or isinstance(rrf_k, bool) or rrf_k < 1:
            raise ValueError("rrf_k must be a positive integer")
        if (
            isinstance(hdv_min_similarity, bool)
            or not isinstance(hdv_min_similarity, (int, float))
            or not math.isfinite(hdv_min_similarity)
            or not 0.0 <= hdv_min_similarity <= 1.0
        ):
            raise ValueError(
                "hdv_min_similarity must be a finite number between 0 and 1"
            )
        if use_fts5 is not None and not isinstance(use_fts5, bool):
            raise TypeError("use_fts5 must be a bool or None")
        if abstention is not None and not isinstance(abstention, AbstentionConfig):
            raise TypeError("abstention must be an AbstentionConfig or None")
        if (
            not isinstance(prefilter_threshold, int)
            or isinstance(prefilter_threshold, bool)
            or prefilter_threshold < 1
        ):
            raise ValueError("prefilter_threshold must be a positive integer")
        if (
            not isinstance(prefilter_max_candidates, int)
            or isinstance(prefilter_max_candidates, bool)
            or prefilter_max_candidates < 1
        ):
            raise ValueError("prefilter_max_candidates must be a positive integer")
        if (
            not isinstance(prefilter_recent_fallback, int)
            or isinstance(prefilter_recent_fallback, bool)
            or prefilter_recent_fallback < 0
        ):
            raise ValueError("prefilter_recent_fallback must be a non-negative integer")
        if embedder is not None and not callable(getattr(embedder, "embed", None)):
            raise TypeError("embedder must implement SemanticEmbedder")
        if (
            isinstance(semantic_weight, bool)
            or not isinstance(semantic_weight, (int, float))
            or not math.isfinite(semantic_weight)
            or not 0.0 <= semantic_weight <= 1.0
        ):
            raise ValueError("semantic_weight must be a finite number between 0 and 1")
        if (
            not isinstance(semantic_screen_k, int)
            or isinstance(semantic_screen_k, bool)
            or semantic_screen_k < 1
        ):
            raise ValueError("semantic_screen_k must be a positive integer")

        self._fusion_mode = fusion_mode
        total_w = fts_weight + lexical_weight + hdv_weight
        if not math.isfinite(total_w):
            # Each weight is finite on its own, but their *sum* can overflow to
            # +inf (e.g. 1e308 + 1e308), which would normalise every channel to
            # 0.0 and silently zero the whole score scale.
            raise ValueError("fusion weights must have a finite sum")
        self._fts_weight = fts_weight / total_w
        self._lexical_weight = lexical_weight / total_w
        self._hdv_weight = hdv_weight / total_w
        self._rrf_k = rrf_k
        self._hdv_min_similarity = hdv_min_similarity
        self._use_fts5 = use_fts5
        self._abstention = AbstentionConfig() if abstention is None else abstention
        self._prefilter_threshold = prefilter_threshold
        self._prefilter_max_candidates = prefilter_max_candidates
        self._prefilter_recent_fallback = prefilter_recent_fallback
        self._embedder = embedder
        self._semantic_weight = float(semantic_weight)
        self._semantic_screen_k = semantic_screen_k

    def retrieve_with_abstention(
        self,
        request: RetrievalRequest,
        records: Iterable[MemoryRecord],
        *,
        fts_index: ScopedFTSIndex | None = None,
        vector_cache: ScopedHDVCache | None = None,
        utility_scores: Mapping[str, float] | None = None,
        hidden_memory_ids: AbstractSet[str] | None = None,
        utility_weight: float = 0.0,
        decay: DecayConfig | None = None,
        reference_time: datetime | None = None,
        access_counts: Mapping[str, int] | None = None,
        strategy_boosts: Mapping[str, str] | None = None,
        embedder: SemanticEmbedder | None = None,
        embedding_cache: ScopedEmbeddingCache | None = None,
        semantic_weight: float | None = None,
        historical: bool = False,
    ) -> HybridRetrievalResponse:
        """Retrieve scoped records with FTS5/BM25 + HDV fusion and abstention.

        Optional ranking controls (all no-ops by default for exact backward parity):
        - ``hidden_memory_ids``: memory IDs excluded before candidate scoring.
        - ``utility_scores`` + ``utility_weight``: blends verified utility
          posteriors centered at ``0.5`` (``fused + utility_weight * (u - 0.5)``).
        - ``decay``: opt-in soft recency/access decay floored at ``decay.floor``.
        - ``strategy_boosts``: rank-space RRF arm multipliers (``"low"``/``"normal"``/``"high"``)
          contributing ``divisor / (rrf_k + rank)`` per arm so boosted arms never collapse RRF.
        - ``embedder`` + ``embedding_cache`` + ``semantic_weight``: optional
          pluggable dense semantic similarity blended into raw evidence strictly
          before abstention and utility reranking.
        """
        if vector_cache is not None and vector_cache.scope != request.scope:
            raise ExactScopeError(
                "vector_cache scope does not match the retrieval request scope"
            )
        if embedding_cache is not None and embedding_cache.scope != request.scope:
            raise ExactScopeError(
                "embedding_cache scope does not match the retrieval request scope"
            )
        active_embedder = self._embedder if embedder is None else embedder
        if active_embedder is not None and not callable(
            getattr(active_embedder, "embed", None)
        ):
            raise TypeError("embedder must implement SemanticEmbedder")
        active_semantic_weight = (
            self._semantic_weight if semantic_weight is None else semantic_weight
        )
        if (
            isinstance(active_semantic_weight, bool)
            or not isinstance(active_semantic_weight, (int, float))
            or not math.isfinite(active_semantic_weight)
            or not 0.0 <= active_semantic_weight <= 1.0
        ):
            raise ValueError("semantic_weight must be a finite number between 0 and 1")
        active_semantic_weight = float(active_semantic_weight)
        semantic_active = active_embedder is not None and active_semantic_weight > 0.0

        if (
            isinstance(utility_weight, bool)
            or not isinstance(utility_weight, (int, float))
            or not math.isfinite(utility_weight)
            or utility_weight < 0.0
        ):
            raise ValueError("utility_weight must be a non-negative finite number")
        lexical_divisor, hdv_divisor = _resolve_strategy_divisors(strategy_boosts)
        decay_active = decay is not None and decay.enabled
        ref_time = _normalize_reference_time(reference_time) if decay_active else None

        # Deduplicate keeping the latest revision per ID BEFORE is_retrievable()
        # so a newer quarantined/forgotten revision suppresses an older active
        # copy regardless of the order the caller supplied the snapshots in.
        latest_scoped = dedupe_latest_revisions(
            memory for memory in records if memory.scope == request.scope
        )

        scoped_records = [
            memory
            for memory in latest_scoped.values()
            if is_retrievable(memory, historical=historical)
            and (not hidden_memory_ids or memory.id not in hidden_memory_ids)
        ]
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
        # Never drop non-FTS records via lexical prefiltering when dense semantic
        # retrieval is active (zero-lexical-overlap synonyms would be lost).
        use_prefilter = (
            fts_index is not None
            and len(scoped_records) > self._prefilter_threshold
            and not semantic_active
        )

        owned_index: ScopedFTSIndex | None = None
        if fts_index is None:
            owned_index = ScopedFTSIndex(request.scope, use_fts5=self._use_fts5)
            owned_index.rebuild(scoped_records, historical=historical)
            active_index = owned_index
        else:
            active_index = fts_index

        try:
            hidden_pad = len(hidden_memory_ids) if hidden_memory_ids else 0
            base_fts_limit = (
                max(request.limit * 20, self._prefilter_max_candidates)
                if use_prefilter
                else max(request.limit * 4, 50)
            )
            fts_limit = base_fts_limit + hidden_pad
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
        # Always compact FTS ranks over visible records_by_id so stale,
        # quarantined, or hidden rows in an external fts_index never leave gaps.
        fts_ranks = {
            m.memory_id: idx
            for idx, m in enumerate(
                (m for m in fts_matches if m.memory_id in records_by_id),
                start=1,
            )
        }

        if use_prefilter:
            prefilter_ordered: dict[str, None] = dict.fromkeys(fts_scores.keys())
            if self._prefilter_recent_fallback > 0:
                recent_records = heapq.nlargest(
                    self._prefilter_recent_fallback,
                    scoped_records,
                    key=lambda rec: (rec.updated_at, rec.id),
                )
                for rec in recent_records:
                    prefilter_ordered.setdefault(rec.id, None)
            records_to_score = [records_by_id[mid] for mid in prefilter_ordered]
        else:
            records_to_score = scoped_records

        query_has_features = bool(_hdv_features(request.query))
        query_hdv = BinaryHDV.encode(request.query) if query_has_features else 0
        query_unit: tuple[float, ...] | None = None
        query_bin = 0
        query_dim = 0
        query_zero = False
        if semantic_active and active_embedder is not None:
            raw_q_vec = _validate_vector(
                active_embedder.embed(request.query), name="embedding"
            )
            query_unit, query_zero = l2_normalize_validated(raw_q_vec, name="embedding")
            query_bin, query_dim, _ = quantize_binary(query_unit)

        hdv_scores: dict[str, float] = {}
        lex_scores: dict[str, float] = {}
        semantic_scores: dict[str, float] = {}
        candidate_ids: set[str] = set(fts_scores.keys())

        # Two-stage 1-bit binary quantization screening when semantic retrieval is
        # active over larger corpora: Stage 1 screens all records via fast
        # bitwise Hamming distance; Stage 2 runs exact unit-vector dot product on
        # {Stage-1 binary shortlist} U {FTS hits} U {recent fallback}.
        quantized_stage2_units: dict[str, tuple[tuple[float, ...], bool]] = {}
        stage2_records = records_to_score
        if (
            semantic_active
            and active_embedder is not None
            and query_unit is not None
            and not query_zero
        ):
            adaptive_k = min(
                512,
                max(self._semantic_screen_k, len(records_to_score) // 5),
            )
            screen_k = max(request.limit * 32, adaptive_k)
            if len(records_to_score) > screen_k:
                recent_fallback_ids: tuple[str, ...] = (
                    tuple(
                        rec.id
                        for rec in heapq.nlargest(
                            self._prefilter_recent_fallback,
                            records_to_score,
                            key=lambda rec: (rec.updated_at, rec.id),
                        )
                    )
                    if self._prefilter_recent_fallback > 0
                    else ()
                )
                must_keep_ids = set(fts_scores.keys()) | set(recent_fallback_ids)
                top_heap: list[tuple[float, str]] = []
                min_h = math.inf
                max_h = -math.inf
                for memory in records_to_score:
                    if embedding_cache is not None:
                        _rec_unit, rec_bin, rec_dim, rec_zero = (
                            embedding_cache.get_or_embed_quantized(
                                memory, active_embedder
                            )
                        )
                    else:
                        raw_rec = _validate_vector(
                            active_embedder.embed(memory.content), name="embedding"
                        )
                        rec_unit, rec_zero = l2_normalize_validated(
                            raw_rec, name="embedding"
                        )
                        rec_bin, rec_dim, _ = quantize_binary(rec_unit)
                    if rec_dim != query_dim:
                        raise ValueError(
                            f"vector dimension mismatch: left has {query_dim}, "
                            f"right has {rec_dim}"
                        )
                    h_sim = binary_hamming_similarity(
                        query_bin,
                        rec_bin,
                        query_dim,
                        left_zero=query_zero,
                        right_zero=rec_zero,
                    )
                    if h_sim < min_h:
                        min_h = h_sim
                    if h_sim > max_h:
                        max_h = h_sim

                    item = (h_sim, memory.id)
                    if len(top_heap) < screen_k:
                        heapq.heappush(top_heap, item)
                        if embedding_cache is None:
                            quantized_stage2_units[memory.id] = (rec_unit, rec_zero)
                    elif item > top_heap[0]:
                        _ev_h, ev_id = heapq.heapreplace(top_heap, item)
                        if embedding_cache is None:
                            if ev_id not in must_keep_ids:
                                quantized_stage2_units.pop(ev_id, None)
                            quantized_stage2_units[memory.id] = (rec_unit, rec_zero)
                    elif embedding_cache is None and memory.id in must_keep_ids:
                        quantized_stage2_units[memory.id] = (rec_unit, rec_zero)

                if max_h == min_h:
                    # Degenerate all-equal 1-bit quantization collapse (e.g.
                    # non-negative/ReLU embeddings): fall back to scoring all
                    # records in Stage 2 rather than arbitrarily slicing by ID.
                    stage2_records = records_to_score
                else:
                    top_sem = sorted(
                        top_heap,
                        key=lambda entry: (entry[0], entry[1]),
                        reverse=True,
                    )
                    stage2_ids: dict[str, None] = dict.fromkeys(fts_scores.keys())
                    for _sim, mid in top_sem:
                        stage2_ids.setdefault(mid, None)
                    for mid in recent_fallback_ids:
                        stage2_ids.setdefault(mid, None)
                    stage2_records = [records_by_id[mid] for mid in stage2_ids]

        query_tokens = _token_set(request.query)
        for memory in stage2_records:
            if query_has_features:
                record_hdv = (
                    vector_cache.get_or_encode(memory, encode=BinaryHDV.encode)
                    if vector_cache is not None
                    else BinaryHDV.encode(memory.content)
                )
                hdv_score = BinaryHDV.similarity_from_vectors(query_hdv, record_hdv)
            else:
                hdv_score = 0.0
            lex_score = _lexical_similarity_cached(query_tokens, memory, vector_cache)
            lex_scores[memory.id] = lex_score
            hdv_scores[memory.id] = hdv_score

            sem_score = 0.0
            if (
                semantic_active
                and active_embedder is not None
                and query_unit is not None
            ):
                if memory.id in quantized_stage2_units:
                    rec_unit, rec_zero = quantized_stage2_units[memory.id]
                elif embedding_cache is not None:
                    rec_unit, _rec_bin, _rec_dim, rec_zero = (
                        embedding_cache.get_or_embed_quantized(memory, active_embedder)
                    )
                else:
                    raw_rec = _validate_vector(
                        active_embedder.embed(memory.content), name="embedding"
                    )
                    rec_unit, rec_zero = l2_normalize_validated(
                        raw_rec, name="embedding"
                    )
                sem_score = dot_product_clamped(
                    query_unit,
                    rec_unit,
                    left_zero=query_zero,
                    right_zero=rec_zero,
                )
                semantic_scores[memory.id] = sem_score

            if (
                lex_score > 0.0
                or hdv_score >= self._hdv_min_similarity
                or (semantic_active and sem_score > 0.0)
            ):
                candidate_ids.add(memory.id)

        # Ensure every FTS match in candidate_ids has lex_scores/hdv_scores populated.
        for mid in candidate_ids:
            if mid not in lex_scores:
                memory = records_by_id[mid]
                lex_scores[mid] = _lexical_similarity_cached(
                    query_tokens, memory, vector_cache
                )
                if query_has_features:
                    record_hdv = (
                        vector_cache.get_or_encode(memory, encode=BinaryHDV.encode)
                        if vector_cache is not None
                        else BinaryHDV.encode(memory.content)
                    )
                    hdv_scores[mid] = BinaryHDV.similarity_from_vectors(
                        query_hdv, record_hdv
                    )
                else:
                    hdv_scores[mid] = 0.0

        if not candidate_ids:
            decision = evaluate_abstention((), self._abstention)
            return HybridRetrievalResponse(
                results=(),
                abstained=decision.abstained,
                abstention=decision,
                fts_backend=fts_backend,
                candidate_count=len(scoped_records),
            )

        # Compute HDV ranks (and lexical fallback ranks when FTS has no hits) for RRF mode.
        hdv_ranked_ids = sorted(
            candidate_ids,
            key=lambda mid: (-hdv_scores[mid], mid),
        )
        hdv_ranks = {mid: idx for idx, mid in enumerate(hdv_ranked_ids, start=1)}
        if fts_ranks:
            lexical_rrf_ranks = fts_ranks
        else:
            lex_ranked_ids = sorted(
                (mid for mid in candidate_ids if lex_scores[mid] > 0.0),
                key=lambda mid: (-lex_scores[mid], mid),
            )
            lexical_rrf_ranks = {
                mid: idx for idx, mid in enumerate(lex_ranked_ids, start=1)
            }

        if strategy_boosts is not None and self._fusion_mode == "convex":
            eff_fts = self._fts_weight * lexical_divisor
            eff_lex = self._lexical_weight * lexical_divisor
            eff_hdv = self._hdv_weight * hdv_divisor
            eff_total = eff_fts + eff_lex + eff_hdv
            fts_w = eff_fts / eff_total
            lex_w = eff_lex / eff_total
            hdv_w = eff_hdv / eff_total
        else:
            fts_w = self._fts_weight
            lex_w = self._lexical_weight
            hdv_w = self._hdv_weight

        use_utility = utility_weight > 0.0 and utility_scores is not None
        validated_utility: dict[str, float] = {}
        if use_utility and utility_scores is not None:
            for mid in candidate_ids:
                raw_u = utility_scores.get(mid, 0.5)
                if (
                    isinstance(raw_u, bool)
                    or not isinstance(raw_u, (int, float))
                    or not math.isfinite(raw_u)
                    or not 0.0 <= raw_u <= 1.0
                ):
                    raise ValueError(
                        f"utility score for {mid!r} must be a finite number in [0, 1]"
                    )
                validated_utility[mid] = float(raw_u)

        evidence_results: list[HybridRecallResult] = []
        raw_evidence_by_id: dict[str, HybridRecallResult] = {}
        for mid in candidate_ids:
            memory = records_by_id[mid]
            fts_score = fts_scores.get(mid, 0.0)
            lex_score = lex_scores[mid]
            hdv_score = hdv_scores[mid]
            combined_lexical = min(1.0, max(lex_score, fts_score))

            if self._fusion_mode == "convex":
                fused = fts_w * fts_score + lex_w * lex_score + hdv_w * hdv_score
            else:
                # Calibrated Reciprocal Rank Fusion normalized into [0, 1].
                # Apply outer arm weights ``boost / (rrf_k + rank)`` so
                # strategy_boosts meaningfully tilt RRF arms without collapse.
                rrf_raw = 0.0
                max_possible = 0.0
                if lexical_rrf_ranks:
                    max_possible += lexical_divisor / (self._rrf_k + 1)
                    if mid in lexical_rrf_ranks:
                        rrf_raw += lexical_divisor / (
                            self._rrf_k + lexical_rrf_ranks[mid]
                        )
                max_possible += hdv_divisor / (self._rrf_k + 1)
                rrf_raw += hdv_divisor / (self._rrf_k + hdv_ranks[mid])
                # Blend normalized RRF rank score with raw strength so weak
                # single-signal noise cannot reach 1.0 merely by ranking #1.
                rrf_norm = rrf_raw / max_possible if max_possible > 0.0 else 0.0
                strength = max(combined_lexical, hdv_score)
                fused = rrf_norm * strength

            if semantic_active:
                sem_score = semantic_scores.get(mid, 0.0)
                fused = (
                    1.0 - active_semantic_weight
                ) * fused + active_semantic_weight * sem_score

            raw_fused = max(0.0, min(1.0, fused))
            raw_item = HybridRecallResult(
                memory=memory,
                lexical_score=combined_lexical,
                hdv_score=hdv_score,
                score=raw_fused,
            )
            raw_evidence_by_id[mid] = raw_item

            if decay_active and ref_time is not None:
                age_days = max(
                    0.0, (ref_time - memory.updated_at).total_seconds() / 86400.0
                )
                acc_count = _extract_access_count(memory, access_counts)
                decayed = max(
                    0.0,
                    min(
                        1.0,
                        raw_fused
                        * compute_decay_factor(
                            age_days, acc_count, decay, kind=memory.kind
                        ),
                    ),
                )
                evidence_results.append(
                    HybridRecallResult(
                        memory=memory,
                        lexical_score=combined_lexical,
                        hdv_score=hdv_score,
                        score=decayed,
                    )
                )
            else:
                evidence_results.append(raw_item)

        evidence_results.sort(
            key=lambda result: (
                -result.score,
                -result.lexical_score,
                -result.hdv_score,
                result.memory.id,
            )
        )

        # Evaluate abstention strictly on pre-decay raw retrieval evidence so
        # soft recency decay sinks older facts behind fresh ones without ever
        # triggering false abstention, and a high utility prior can never rescue
        # an insufficient-evidence query.
        raw_evidence_ranked = (
            sorted(
                raw_evidence_by_id.values(),
                key=lambda result: (
                    -result.score,
                    -result.lexical_score,
                    -result.hdv_score,
                    result.memory.id,
                ),
            )
            if decay_active
            else evidence_results
        )
        top_lexical_evidence = (
            raw_evidence_ranked[0].lexical_score > 0.0 if raw_evidence_ranked else False
        )
        active_sem_map = semantic_scores if semantic_active else None
        decision = evaluate_abstention(
            raw_evidence_ranked,
            self._abstention,
            has_lexical_evidence=top_lexical_evidence,
            query=request.query,
            semantic_scores=active_sem_map,
        )
        if decision.abstained:
            return HybridRetrievalResponse(
                results=(),
                abstained=True,
                abstention=decision,
                fts_backend=fts_backend,
                candidate_count=len(scoped_records),
            )

        if use_utility:
            # Gate utility reranking on per-candidate pre-decay raw evidence
            # sufficiency: a weak candidate that fails raw evidence criteria on
            # its own is dropped so it can never beat or outscore a sufficient hit.
            sufficient_pairs: list[tuple[HybridRecallResult, HybridRecallResult]] = []
            for candidate in evidence_results:
                raw_cand = raw_evidence_by_id[candidate.memory.id]
                cand_decision = evaluate_abstention(
                    (raw_cand,),
                    self._abstention,
                    has_lexical_evidence=raw_cand.lexical_score > 0.0,
                    query=request.query,
                    semantic_scores=active_sem_map,
                )
                if not cand_decision.abstained:
                    sufficient_pairs.append((candidate, raw_cand))

            if not sufficient_pairs:
                return HybridRetrievalResponse(
                    results=(),
                    abstained=True,
                    abstention=decision,
                    fts_backend=fts_backend,
                    candidate_count=len(scoped_records),
                )

            # Sort sufficient candidates using the unclamped utility-adjusted
            # score so top results do not collapse into identical 1.0 clamp ties.
            scored_sufficient: list[
                tuple[float, HybridRecallResult, HybridRecallResult]
            ] = []
            for ranked_item, raw_item in sufficient_pairs:
                unclamped = ranked_item.score + utility_weight * (
                    validated_utility[ranked_item.memory.id] - 0.5
                )
                clamped = max(0.0, min(1.0, unclamped))
                reranked_item = HybridRecallResult(
                    memory=ranked_item.memory,
                    lexical_score=ranked_item.lexical_score,
                    hdv_score=ranked_item.hdv_score,
                    score=clamped,
                )
                scored_sufficient.append((unclamped, raw_item, reranked_item))

            scored_sufficient.sort(
                key=lambda entry: (
                    -entry[0],
                    -entry[1].score,
                    -entry[1].lexical_score,
                    -entry[1].hdv_score,
                    entry[1].memory.id,
                )
            )

            # Describe the winning sufficient candidate's raw evidence cleanly;
            # because every entry in scored_sufficient already cleared raw
            # evidence gating, utility reranking never triggers false abstention.
            raw_winner = scored_sufficient[0][1]
            raw_second = (
                scored_sufficient[1][1].score if len(scored_sufficient) > 1 else 0.0
            )
            decision = AbstentionDecision(
                abstained=False,
                reason=decision.reason,
                top_score=raw_winner.score,
                margin=round(max(0.0, raw_winner.score - raw_second), 6),
            )
            final_results = [entry[2] for entry in scored_sufficient]
        else:
            final_results = evidence_results

        return HybridRetrievalResponse(
            results=tuple(final_results[: request.limit]),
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
        vector_cache: ScopedHDVCache | None = None,
        utility_scores: Mapping[str, float] | None = None,
        hidden_memory_ids: AbstractSet[str] | None = None,
        utility_weight: float = 0.0,
        decay: DecayConfig | None = None,
        reference_time: datetime | None = None,
        access_counts: Mapping[str, int] | None = None,
        strategy_boosts: Mapping[str, str] | None = None,
        embedder: SemanticEmbedder | None = None,
        embedding_cache: ScopedEmbeddingCache | None = None,
        semantic_weight: float | None = None,
    ) -> tuple[HybridRecallResult, ...]:
        """Return ranked hits, or ``()`` when abstention triggers."""
        return self.retrieve_with_abstention(
            request,
            records,
            fts_index=fts_index,
            vector_cache=vector_cache,
            utility_scores=utility_scores,
            hidden_memory_ids=hidden_memory_ids,
            utility_weight=utility_weight,
            decay=decay,
            reference_time=reference_time,
            access_counts=access_counts,
            strategy_boosts=strategy_boosts,
            embedder=embedder,
            embedding_cache=embedding_cache,
            semantic_weight=semantic_weight,
        ).results
