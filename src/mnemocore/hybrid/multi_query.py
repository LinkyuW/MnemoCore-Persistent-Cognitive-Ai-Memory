"""Agent-assisted multi-query retrieval: validation and reciprocal rank fusion.

The calling agent (for example a coding agent using the MCP server) may supply a few
reformulations of its question: paraphrases, likely original wording, or keywords.
Each query runs the normal planned retrieval pipeline and the ranked lists are fused
with reciprocal rank fusion (RRF).  The library itself never calls a language model.

Fused scores are normalized RRF values in ``[0, 1]`` and are not comparable with
single-query hybrid scores.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from .contracts import HybridRecallResult

MAX_REFORMULATIONS = 6
MAX_REFORMULATION_CHARS = 500
MAX_TOTAL_REFORMULATION_CHARS = 2_000
RRF_K = 60
RRF_SCORE_KIND = "rrf_normalized"

_WHITESPACE = re.compile(r"\s+")


def _canonical(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip().casefold()


def normalize_reformulations(
    query: str, queries: Sequence[str] | None
) -> tuple[str, ...]:
    """Validate agent-supplied reformulations and drop blanks and duplicates.

    Duplicates are detected case- and whitespace-insensitively, including copies of
    the primary ``query``.  Oversized input is rejected instead of truncated
    (fail-closed), so the caller learns about the limit.
    """
    if queries is None:
        return ()
    if isinstance(queries, (str, bytes)) or not isinstance(queries, Sequence):
        raise ValueError("queries must be a list of strings")
    if len(queries) > MAX_REFORMULATIONS:
        raise ValueError(f"queries may contain at most {MAX_REFORMULATIONS} entries")
    seen = {_canonical(query)}
    kept: list[str] = []
    total = 0
    for item in queries:
        if not isinstance(item, str):
            raise ValueError("queries must be a list of strings")
        if len(item) > MAX_REFORMULATION_CHARS:
            raise ValueError(
                f"each query may have at most {MAX_REFORMULATION_CHARS} characters"
            )
        total += len(item)
        if total > MAX_TOTAL_REFORMULATION_CHARS:
            raise ValueError(
                "queries may have at most "
                f"{MAX_TOTAL_REFORMULATION_CHARS} characters in total"
            )
        key = _canonical(item)
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(item.strip())
    return tuple(kept)


def fuse_ranked_lists(
    ranked_lists: Sequence[Sequence[HybridRecallResult]],
    *,
    limit: int,
    k: int = RRF_K,
) -> tuple[HybridRecallResult, ...]:
    """Fuse per-query result lists with reciprocal rank fusion.

    The fused score is the RRF sum divided by its maximum possible value (rank 1 in
    every list), so it lies in ``[0, 1]``.  Ties are broken by the best rank any
    single query gave the memory, then by memory id, so fusion is deterministic.
    Component scores (lexical, HDV) are the maxima across queries.
    """
    if not ranked_lists:
        return ()
    best: dict[str, HybridRecallResult] = {}
    rrf: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    lexical: dict[str, float] = {}
    hdv: dict[str, float] = {}
    for results in ranked_lists:
        for rank, hit in enumerate(results, start=1):
            memory_id = hit.memory.id
            rrf[memory_id] = rrf.get(memory_id, 0.0) + 1.0 / (k + rank)
            if rank < best_rank.get(memory_id, math.inf):
                best_rank[memory_id] = rank
                best[memory_id] = hit
            lexical[memory_id] = max(lexical.get(memory_id, 0.0), hit.lexical_score)
            hdv[memory_id] = max(hdv.get(memory_id, 0.0), hit.hdv_score)
    ceiling = len(ranked_lists) / (k + 1)
    order = sorted(rrf, key=lambda mid: (-rrf[mid], best_rank[mid], mid))
    fused: list[HybridRecallResult] = []
    for memory_id in order[:limit]:
        score = min(1.0, max(0.0, rrf[memory_id] / ceiling))
        fused.append(
            HybridRecallResult(
                memory=best[memory_id].memory,
                lexical_score=min(1.0, lexical[memory_id]),
                hdv_score=min(1.0, hdv[memory_id]),
                score=score,
            )
        )
    return tuple(fused)
