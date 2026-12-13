"""Smoke tests for the reproducible public retrieval & abstention benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.retrieval_eval import (  # noqa: E402
    CATEGORIES,
    build_synthetic_corpus,
    default_modes,
    evaluate_retrieval,
    format_markdown_report,
    main,
)


def test_synthetic_corpus_covers_all_six_categories() -> None:
    target_facts, temporal_pairs, foreign_facts, queries = build_synthetic_corpus()

    total_records = len(target_facts) + len(temporal_pairs) * 2 + len(foreign_facts)
    assert 60 <= total_records <= 100
    assert {q.category for q in queries} == set(CATEGORIES)
    assert all(q.query.strip() for q in queries)


def test_evaluate_retrieval_smoke_end_to_end(tmp_path: Path) -> None:
    db_file = tmp_path / "smoke_eval.db"
    report = evaluate_retrieval(
        modes=default_modes(),
        limit=5,
        repeat=1,
        db_path=db_file,
    )

    assert report.corpus_active_target_facts == 54
    assert report.corpus_superseded_facts == 6
    assert report.corpus_foreign_facts == 6
    assert report.query_count == 24
    assert len(report.mode_metrics) == len(default_modes())

    by_mode = {item.mode: item for item in report.mode_metrics}
    assert "lexical" in by_mode
    assert "hdv" in by_mode
    assert "hybrid" in by_mode

    for metrics in report.mode_metrics:
        assert 0.0 <= metrics.recall_at_1 <= 100.0
        assert 0.0 <= metrics.recall_at_5 <= 100.0
        assert 0.0 <= metrics.mrr <= 1.0
        assert metrics.scope_isolation == 100.0
        assert 0.0 <= metrics.abstention_accuracy <= 100.0
        assert metrics.p50_ms >= 0.0
        assert metrics.p95_ms >= metrics.p50_ms
        assert metrics.peak_tracemalloc_mb > 0.0

    # Hybrid modes must achieve 100% scope isolation and strong recall on synthetic facts
    assert by_mode["hybrid"].recall_at_5 >= 80.0
    if "hybrid_fts5" in by_mode:
        assert by_mode["hybrid_fts5"].recall_at_5 >= 80.0
        assert by_mode["hybrid_fts5"].abstention_accuracy >= 75.0

    markdown = format_markdown_report(report)
    assert "| Mode | Recall@1 | Recall@5 | MRR |" in markdown
    assert "`hybrid`" in markdown
    assert "Per-Category Breakdown" in markdown


def test_cli_json_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main(
        [
            "--modes",
            "lexical",
            "hdv",
            "--limit",
            "5",
            "--db",
            str(tmp_path / "cli_eval.db"),
            "--json",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert [m["mode"] for m in payload["mode_metrics"]] == ["lexical", "hdv"]

    with pytest.raises(ValueError, match="limit must be at least 5"):
        evaluate_retrieval(modes=("lexical",), limit=3)
