"""BM25 keeps its ranking signal after fusion; the top match keeps its score."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from mnemocore.agent_memory.models import MemoryKind, MemoryRecord, MemoryScope
from mnemocore.hybrid.fts_index import (
    ScopedFTSIndex,
    _calibrated_scores,
    _normalize_bm25,
)

SCOPE = MemoryScope(user_id="u", agent_id="a")
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _rec(mid: str, text: str) -> MemoryRecord:
    return MemoryRecord(
        id=mid, scope=SCOPE, kind=MemoryKind.FACT, content=text, updated_at=T0
    )


def test_calibrated_scores_keep_the_top_value_and_bm25_ratios() -> None:
    top = _normalize_bm25(16.0)
    scores = _calibrated_scores([16.0, 8.0, 4.0], top)
    assert scores[0] == top
    assert scores[1] == pytest.approx(top / 2)
    assert scores[2] == pytest.approx(top / 4)


@pytest.mark.parametrize("use_fts5", [True, False])
def test_search_top_score_is_unchanged_and_order_is_bm25(use_fts5: bool) -> None:
    records = [
        _rec("a", "lisbon lisbon lisbon apartment"),
        _rec("b", "lisbon trip"),
        _rec("c", "the apartment in town"),
    ] + [_rec(f"pad{i}", f"unrelated note number {i}") for i in range(20)]
    index = ScopedFTSIndex(SCOPE, use_fts5=use_fts5)
    if use_fts5 and index.backend != "fts5":
        pytest.skip("SQLite build without FTS5")
    index.rebuild(records)
    matches = index.search(SCOPE, "lisbon apartment", limit=10)
    assert [m.memory_id for m in matches][0] == "a"
    magnitudes = [-m.bm25_raw for m in matches]
    assert matches[0].score == pytest.approx(_normalize_bm25(magnitudes[0]))
    for match, magnitude in zip(matches[1:], magnitudes[1:]):
        assert match.score == pytest.approx(
            matches[0].score * magnitude / magnitudes[0]
        )
    index.close()
