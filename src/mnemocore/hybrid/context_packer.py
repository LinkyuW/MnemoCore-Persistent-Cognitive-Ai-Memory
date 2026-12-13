"""Pure-stdlib greedy submodular context packer (Lin & Bilmes 2010).

Selects a non-redundant subset of retrieved memory snippets within a strict
token budget by maximizing a monotone submodular objective combining retrieval
relevance and concave token coverage (diminishing returns), scaled by
``cost**alpha`` with a best-singleton fallback guarantee.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from .contracts import HybridRecallResult
from .fts_index import DEFAULT_STOPWORDS
from .retrieval import BinaryHDV

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically without external tokenizers.

    Uses a conservative ~4 chars/token heuristic bounded below by word count
    so short snippets are never under-counted.
    """
    stripped = text.strip()
    if not stripped:
        return 1
    char_est = (len(stripped) + 3) // 4
    word_est = len(stripped.split())
    return max(1, char_est, word_est)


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
            or math.isnan(self.score)
            or self.score < 0.0
        ):
            raise ValueError("score must be a non-negative finite number")
        if self.token_cost is not None and (
            not isinstance(self.token_cost, int)
            or isinstance(self.token_cost, bool)
            or self.token_cost < 1
        ):
            raise ValueError("token_cost must be a positive integer when provided")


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

    def render(self, separator: str = "\n\n") -> str:
        """Join packed item contents in selection order."""
        return separator.join(item.content for item in self.items)


@dataclass(frozen=True, slots=True)
class _Candidate:
    item: PackableItem
    recall_result: HybridRecallResult | None
    cost: int
    tokens: frozenset[str]
    hdv: int


def _hdv_hamming_similarity(left: int, right: int) -> float:
    return 1.0 - ((left ^ right).bit_count() / BinaryHDV.bits)


def _is_redundant(
    candidate: _Candidate,
    selected: Sequence[_Candidate],
    threshold: float,
) -> bool:
    for chosen in selected:
        if candidate.item.content.strip() == chosen.item.content.strip():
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


def _marginal_gain(
    candidate: _Candidate,
    token_counts: Mapping[str, int],
    *,
    coverage_weight: float,
) -> float:
    """Compute monotone submodular marginal gain ΔF(candidate | S).

    Combines direct relevance ``candidate.item.score`` with concave token
    coverage ``sum_{t in candidate} (sqrt(c_t + 1) - sqrt(c_t))``.
    """
    coverage_delta = 0.0
    for token in candidate.tokens:
        prev = token_counts.get(token, 0)
        coverage_delta += math.sqrt(prev + 1) - math.sqrt(prev)
    norm_cov = coverage_delta / math.sqrt(max(1, len(candidate.tokens)))
    return float(candidate.item.score) + coverage_weight * norm_cov


def _evaluate_subset(subset: Sequence[_Candidate], *, coverage_weight: float) -> float:
    counts: dict[str, int] = {}
    total = 0.0
    for cand in subset:
        total += _marginal_gain(cand, counts, coverage_weight=coverage_weight)
        for token in cand.tokens:
            counts[token] = counts.get(token, 0) + 1
    return total


def pack_context(
    hits: Sequence[HybridRecallResult | PackableItem],
    *,
    token_budget: int,
    alpha: float = 0.5,
    redundancy_threshold: float = 0.85,
    coverage_weight: float = 0.35,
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
    token_estimator:
        Callable mapping text to positive integer token count.
    """
    if (
        not isinstance(token_budget, int)
        or isinstance(token_budget, bool)
        or token_budget < 1
    ):
        raise ValueError("token_budget must be a positive integer")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or alpha < 0.0:
        raise ValueError("alpha must be a non-negative number")
    if (
        not isinstance(redundancy_threshold, (int, float))
        or isinstance(redundancy_threshold, bool)
        or not 0.0 < redundancy_threshold <= 1.0
    ):
        raise ValueError("redundancy_threshold must be in (0.0, 1.0]")
    if (
        not isinstance(coverage_weight, (int, float))
        or isinstance(coverage_weight, bool)
        or coverage_weight < 0.0
    ):
        raise ValueError("coverage_weight must be non-negative")

    candidates: list[_Candidate] = []
    seen_ids: set[str] = set()
    for entry in hits:
        if isinstance(entry, HybridRecallResult):
            item = PackableItem(
                item_id=entry.memory.id,
                content=entry.memory.content,
                score=float(entry.score),
                metadata=entry.memory.metadata,
            )
            recall_result: HybridRecallResult | None = entry
        elif isinstance(entry, PackableItem):
            item = entry
            recall_result = None
        else:
            raise TypeError(
                "hits must contain HybridRecallResult or PackableItem instances"
            )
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
        obj = _evaluate_subset((cand,), coverage_weight=coverage_weight)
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
        next_remaining: list[_Candidate] = []

        # Partition remaining into feasible vs over-budget / redundant.
        feasible: list[_Candidate] = []
        for cand in remaining:
            if used_tokens + cand.cost > token_budget:
                skipped_over_budget += 1
                continue
            if _is_redundant(cand, selected, redundancy_threshold):
                skipped_redundant += 1
                continue
            feasible.append(cand)

        if not feasible:
            break

        for idx, cand in enumerate(feasible):
            gain = _marginal_gain(cand, token_counts, coverage_weight=coverage_weight)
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

        next_remaining = [c for i, c in enumerate(feasible) if i != best_idx]
        remaining = next_remaining

    greedy_obj = _evaluate_subset(selected, coverage_weight=coverage_weight)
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
