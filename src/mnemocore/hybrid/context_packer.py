"""Pure-stdlib greedy submodular context packer (Lin & Bilmes 2010).

Selects a non-redundant subset of retrieved memory snippets within a strict
token budget by maximizing a fixed, order-invariant monotone submodular set
function:

    F(S) = sum_{i in S} r_i + lambda * sum_t w_t * sqrt(c_t(S))

with exact marginal gain:

    Delta_i(S) = r_i + lambda * sum_{t in i} w_t * (sqrt(c_t(S) + 1) - sqrt(c_t(S)))

scaled by ``cost**alpha`` during greedy selection, with a best-singleton
fallback guarantee.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from mnemocore.agent_memory.context import estimate_tokens as _unicode_estimate_tokens
from mnemocore.agent_memory.untrusted import (
    _CACHE_BREAKPOINT_RE,
    _ESCAPED_MEMORY_BLOCK_CLOSE,
    _EXACT_MEMORY_BLOCK_CLOSE,
    _MEMORY_BLOCK_TAG_RE,
    BREAKPOINT_PLACEHOLDER,
    MEMORY_BLOCK_PLACEHOLDER,
    neutralize_delimiters,
)

from .contracts import HybridRecallResult
from .eligibility import is_retrievable
from .fts_index import DEFAULT_STOPWORDS
from .retrieval import BinaryHDV

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _neutralize_untrusted_content(text: str) -> str:
    """Neutralize prompt framing delimiters, memory_block tags, and breakpoints."""
    cleaned = neutralize_delimiters(text)
    cleaned = cleaned.replace(_EXACT_MEMORY_BLOCK_CLOSE, _ESCAPED_MEMORY_BLOCK_CLOSE)
    cleaned = _MEMORY_BLOCK_TAG_RE.sub(MEMORY_BLOCK_PLACEHOLDER, cleaned)
    cleaned = _CACHE_BREAKPOINT_RE.sub(BREAKPOINT_PLACEHOLDER, cleaned)
    return cleaned


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically without external tokenizers.

    Combines word count with a Unicode-aware character surcharge (CJK, emoji,
    and non-ASCII scripts) so neither short ASCII snippets nor multi-byte
    Unicode content under-counts token budgets.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    stripped = text.strip()
    if not stripped:
        return 1
    word_est = len(stripped.split())
    unicode_est = _unicode_estimate_tokens(stripped)
    return max(1, word_est, unicode_est)


def _content_tokens(text: str) -> frozenset[str]:
    raw = tuple(_TOKEN_RE.findall(text.casefold()))
    if not raw:
        return frozenset()
    filtered = frozenset(tok for tok in raw if tok not in DEFAULT_STOPWORDS)
    return filtered if filtered else frozenset(raw)


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    union_len = len(left | right)
    return len(left & right) / union_len if union_len else 0.0


@dataclass(frozen=True, slots=True)
class PackableItem:
    """Normalized item accepted by :func:`pack_context`."""

    item_id: str
    content: str
    score: float
    token_cost: int | None = None
    metadata: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id:
            raise ValueError("item_id must be a non-empty string")
        if not isinstance(self.content, str):
            raise TypeError("content must be a string")
        if (
            not isinstance(self.score, (int, float))
            or isinstance(self.score, bool)
            or not math.isfinite(self.score)
            or self.score < 0.0
        ):
            raise ValueError("score must be a non-negative finite number")
        if self.token_cost is not None and (
            not isinstance(self.token_cost, int)
            or isinstance(self.token_cost, bool)
            or self.token_cost < 1
        ):
            raise ValueError("token_cost must be a positive integer when provided")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class PackedContext:
    """Result of budget-constrained submodular context packing."""

    items: tuple[PackableItem, ...]
    results: tuple[HybridRecallResult, ...]
    total_tokens: int
    token_budget: int
    skipped_redundant: int
    skipped_over_budget: int
    objective_score: float

    def render(self, separator: str = "\n\n", *, escape_untrusted: bool = True) -> str:
        """Join packed item contents in selection order."""
        if not isinstance(escape_untrusted, bool):
            raise TypeError("escape_untrusted must be a bool")
        if escape_untrusted:
            return separator.join(
                _neutralize_untrusted_content(item.content) for item in self.items
            )
        return separator.join(item.content for item in self.items)


@dataclass(frozen=True, slots=True)
class _Candidate:
    item: PackableItem
    recall_result: HybridRecallResult | None
    cost: int
    stripped_content: str
    tokens: frozenset[str]
    hdv: int


def _hdv_hamming_similarity(left: int, right: int) -> float:
    return 1.0 - ((left ^ right).bit_count() / BinaryHDV.bits)


def _is_redundant_pair(
    candidate: _Candidate,
    chosen: _Candidate,
    threshold: float,
) -> bool:
    if candidate.stripped_content == chosen.stripped_content:
        return True
    if _jaccard(candidate.tokens, chosen.tokens) >= threshold:
        return True
    # Require at least minimal token overlap before HDV near-duplicate check
    # so unrelated short texts with chance Hamming similarity aren't dropped.
    if (
        candidate.tokens
        and chosen.tokens
        and len(candidate.tokens & chosen.tokens)
        >= min(2, len(candidate.tokens), len(chosen.tokens))
        and _hdv_hamming_similarity(candidate.hdv, chosen.hdv) >= threshold
    ):
        return True
    return False


def _validate_term_weights(
    term_weights: Mapping[str, float] | None,
) -> dict[str, float] | None:
    if term_weights is None:
        return None
    if not isinstance(term_weights, Mapping):
        raise TypeError("term_weights must be a mapping from token to float")
    validated: dict[str, float] = {}
    for token, weight in term_weights.items():
        if not isinstance(token, str):
            raise TypeError("term_weights keys must be strings")
        if (
            not isinstance(weight, (int, float))
            or isinstance(weight, bool)
            or not math.isfinite(weight)
            or weight < 0.0
        ):
            raise ValueError("term_weights values must be non-negative finite numbers")
        validated[token] = float(weight)
    return validated


def _validate_coverage_weight(coverage_weight: float) -> float:
    if (
        not isinstance(coverage_weight, (int, float))
        or isinstance(coverage_weight, bool)
        or not math.isfinite(coverage_weight)
        or coverage_weight < 0.0
    ):
        raise ValueError("coverage_weight must be a non-negative finite number")
    return float(coverage_weight)


def _extract_item(
    entry: HybridRecallResult | PackableItem,
) -> tuple[PackableItem, HybridRecallResult | None]:
    if isinstance(entry, HybridRecallResult):
        return (
            PackableItem(
                item_id=entry.memory.id,
                content=entry.memory.content,
                score=float(entry.score),
                metadata=entry.memory.metadata,
            ),
            entry,
        )
    if isinstance(entry, PackableItem):
        return entry, None
    raise TypeError("hits must contain HybridRecallResult or PackableItem instances")


def compute_idf_term_weights(
    items: Sequence[HybridRecallResult | PackableItem | str],
    *,
    query: str | None = None,
    query_boost: float = 1.5,
    normalize: bool = True,
) -> dict[str, float]:
    """Compute fixed per-query IDF term weights for :func:`pack_context`.

    Uses smoothed inverse document frequency ``log((N + 1) / (df_t + 1)) + 1.0``
    over the candidate pool, optionally boosting query tokens by ``query_boost``.
    When ``normalize=True`` (the default), weights are scaled so their mean
    equals ``1.0``, keeping ``coverage_weight`` on the same scale as uniform
    weights.
    """
    if (
        not isinstance(query_boost, (int, float))
        or isinstance(query_boost, bool)
        or not math.isfinite(query_boost)
        or query_boost < 0.0
    ):
        raise ValueError("query_boost must be a non-negative finite number")

    doc_tokens: list[frozenset[str]] = []
    for entry in items:
        if isinstance(entry, str):
            doc_tokens.append(_content_tokens(entry))
        else:
            item, _ = _extract_item(entry)
            doc_tokens.append(_content_tokens(item.content))

    if not doc_tokens:
        return {}

    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        df.update(tokens)

    if not df:
        return {}

    n_docs = len(doc_tokens)
    query_tokens = _content_tokens(query) if query else frozenset()
    weights: dict[str, float] = {}
    for token, count in df.items():
        idf = math.log((n_docs + 1.0) / (count + 1.0)) + 1.0
        if token in query_tokens:
            idf *= float(query_boost)
        weights[token] = idf

    if normalize and weights:
        mean_w = sum(weights.values()) / len(weights)
        if mean_w > 0.0:
            weights = {token: value / mean_w for token, value in weights.items()}

    return weights


def _term_weight(token: str, term_weights: Mapping[str, float] | None) -> float:
    if term_weights is None:
        return 1.0
    return float(term_weights.get(token, 1.0))


def _marginal_gain(
    candidate: _Candidate,
    token_counts: Mapping[str, int],
    *,
    coverage_weight: float,
    term_weights: Mapping[str, float] | None = None,
) -> float:
    """Compute exact monotone submodular marginal gain Delta_i(S) = F(S U {i}) - F(S).

    Evaluates:
        r_i + lambda * sum_{t in i} w_t * (sqrt(c_t(S) + 1) - sqrt(c_t(S)))
    """
    coverage_delta = 0.0
    for token in candidate.tokens:
        prev = token_counts.get(token, 0)
        weight = _term_weight(token, term_weights)
        coverage_delta += weight * (math.sqrt(prev + 1) - math.sqrt(prev))
    return float(candidate.item.score) + coverage_weight * coverage_delta


def _evaluate_subset(
    subset: Sequence[_Candidate],
    *,
    coverage_weight: float,
    term_weights: Mapping[str, float] | None = None,
) -> float:
    """Evaluate exact order-invariant set utility F(S)."""
    if not subset:
        return 0.0
    relevance_sum = 0.0
    counts: Counter[str] = Counter()
    for cand in subset:
        relevance_sum += float(cand.item.score)
        counts.update(cand.tokens)
    coverage_sum = sum(
        _term_weight(token, term_weights) * math.sqrt(count)
        for token, count in counts.items()
    )
    return relevance_sum + coverage_weight * coverage_sum


def evaluate_packed_utility(
    items: Sequence[HybridRecallResult | PackableItem],
    *,
    coverage_weight: float = 0.35,
    term_weights: Mapping[str, float] | None = None,
) -> float:
    """Compute the exact order-invariant submodular utility F(S) of *items*.

    Deduplicates repeated ``item_id`` values (keeping the first occurrence,
    matching :func:`pack_context`) and computes:
        F(S) = sum_{i in S} r_i + coverage_weight * sum_t w_t * sqrt(c_t(S))
    """
    cov_w = _validate_coverage_weight(coverage_weight)
    validated_weights = _validate_term_weights(term_weights)
    seen_ids: set[str] = set()
    relevance_sum = 0.0
    counts: Counter[str] = Counter()

    for entry in items:
        item, _ = _extract_item(entry)
        if item.item_id in seen_ids:
            continue
        seen_ids.add(item.item_id)
        relevance_sum += float(item.score)
        counts.update(_content_tokens(item.content))

    if not seen_ids:
        return 0.0

    coverage_sum = sum(
        _term_weight(token, validated_weights) * math.sqrt(count)
        for token, count in counts.items()
    )
    return relevance_sum + cov_w * coverage_sum


def pack_context(
    hits: Sequence[HybridRecallResult | PackableItem],
    *,
    token_budget: int,
    alpha: float = 0.5,
    redundancy_threshold: float = 0.85,
    coverage_weight: float = 0.35,
    term_weights: Mapping[str, float] | None = None,
    token_estimator: Callable[[str], int] = estimate_tokens,
) -> PackedContext:
    """Pack retrieved memory hits into *token_budget* via greedy submodular optimization.

    Parameters
    ----------
    hits:
        Ranked sequence of :class:`HybridRecallResult` or :class:`PackableItem`.
    token_budget:
        Maximum total token budget (>= 1).
    alpha:
        Cost scaling exponent in ``gain / (cost ** alpha)`` (Lin & Bilmes 2010,
        default ``0.5`` balances density and total relevance).
    redundancy_threshold:
        Near-duplicate cutoff in ``(0.0, 1.0]`` applied to token Jaccard and
        ``BinaryHDV`` similarity against already-selected items.
    coverage_weight:
        Weight of concave token-coverage diversity relative to relevance score.
    term_weights:
        Optional fixed per-query mapping from token to non-negative weight
        ``w_t`` (e.g. from :func:`compute_idf_term_weights`). Missing tokens
        default to ``1.0``.
    token_estimator:
        Callable mapping text to positive integer token count.
    """
    if (
        not isinstance(token_budget, int)
        or isinstance(token_budget, bool)
        or token_budget < 1
    ):
        raise ValueError("token_budget must be a positive integer")
    if (
        not isinstance(alpha, (int, float))
        or isinstance(alpha, bool)
        or not math.isfinite(alpha)
        or alpha < 0.0
    ):
        raise ValueError("alpha must be a non-negative finite number")
    if (
        not isinstance(redundancy_threshold, (int, float))
        or isinstance(redundancy_threshold, bool)
        or not math.isfinite(redundancy_threshold)
        or not 0.0 < redundancy_threshold <= 1.0
    ):
        raise ValueError("redundancy_threshold must be in (0.0, 1.0]")
    cov_w = _validate_coverage_weight(coverage_weight)
    validated_weights = _validate_term_weights(term_weights)

    candidates: list[_Candidate] = []
    seen_ids: set[str] = set()
    for entry in hits:
        if isinstance(entry, HybridRecallResult) and not is_retrievable(entry.memory):
            continue
        item, recall_result = _extract_item(entry)
        if item.item_id in seen_ids:
            continue
        seen_ids.add(item.item_id)
        cost = (
            item.token_cost
            if item.token_cost is not None
            else max(1, int(token_estimator(item.content)))
        )
        candidates.append(
            _Candidate(
                item=item,
                recall_result=recall_result,
                cost=cost,
                stripped_content=item.content.strip(),
                tokens=_content_tokens(item.content),
                hdv=BinaryHDV.encode(item.content),
            )
        )

    if not candidates:
        return PackedContext(
            items=(),
            results=(),
            total_tokens=0,
            token_budget=token_budget,
            skipped_redundant=0,
            skipped_over_budget=0,
            objective_score=0.0,
        )

    # Best-singleton fallback (Lin & Bilmes 2010): highest-value single item
    # that fits in the budget.
    fitting_singletons = [c for c in candidates if c.cost <= token_budget]
    best_singleton: _Candidate | None = None
    best_singleton_obj = -1.0
    for cand in fitting_singletons:
        obj = _evaluate_subset(
            (cand,), coverage_weight=cov_w, term_weights=validated_weights
        )
        if obj > best_singleton_obj or (
            obj == best_singleton_obj
            and best_singleton is not None
            and (-cand.item.score, cand.item.item_id)
            < (-best_singleton.item.score, best_singleton.item.item_id)
        ):
            best_singleton = cand
            best_singleton_obj = obj

    # Cost-scaled greedy submodular loop.
    remaining = list(candidates)
    selected: list[_Candidate] = []
    token_counts: dict[str, int] = {}
    used_tokens = 0
    skipped_redundant = 0
    skipped_over_budget = 0

    while remaining:
        best_idx = -1
        best_key: tuple[float, float, str] | None = None
        last_selected = selected[-1] if selected else None

        feasible: list[_Candidate] = []
        for cand in remaining:
            if used_tokens + cand.cost > token_budget:
                skipped_over_budget += 1
                continue
            if last_selected is not None and _is_redundant_pair(
                cand, last_selected, redundancy_threshold
            ):
                skipped_redundant += 1
                continue
            feasible.append(cand)

        if not feasible:
            break

        for idx, cand in enumerate(feasible):
            gain = _marginal_gain(
                cand,
                token_counts,
                coverage_weight=cov_w,
                term_weights=validated_weights,
            )
            scaled = gain / (cand.cost**alpha) if alpha > 0.0 else gain
            # Maximize scaled gain, break ties by relevance score then item_id.
            key = (-scaled, -cand.item.score, cand.item.item_id)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx

        chosen = feasible[best_idx]
        selected.append(chosen)
        used_tokens += chosen.cost
        for token in chosen.tokens:
            token_counts[token] = token_counts.get(token, 0) + 1

        remaining = [c for i, c in enumerate(feasible) if i != best_idx]

    greedy_obj = _evaluate_subset(
        selected, coverage_weight=cov_w, term_weights=validated_weights
    )
    if best_singleton is not None and best_singleton_obj > greedy_obj:
        final_subset = [best_singleton]
        final_tokens = best_singleton.cost
        final_obj = best_singleton_obj
    else:
        final_subset = selected
        final_tokens = used_tokens
        final_obj = greedy_obj

    return PackedContext(
        items=tuple(c.item for c in final_subset),
        results=tuple(
            c.recall_result for c in final_subset if c.recall_result is not None
        ),
        total_tokens=final_tokens,
        token_budget=token_budget,
        skipped_redundant=skipped_redundant,
        skipped_over_budget=skipped_over_budget,
        objective_score=round(final_obj, 6),
    )
