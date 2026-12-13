"""Smoke and determinism tests for the public retrieval & abstention benchmark."""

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
        fts_metrics = by_mode["hybrid_fts5"]
        assert fts_metrics.recall_at_5 >= 80.0
        assert fts_metrics.abstention_accuracy >= 75.0
        if report.hdv_cache_available:
            assert fts_metrics.cache_build_ms is not None
            assert fts_metrics.cache_build_ms >= 0.0
            assert fts_metrics.cache_hit_rate == 100.0

    assert [p.token_budget for p in report.packing_retention] == [256, 512]
    for pack in report.packing_retention:
        assert pack.query_count == 16
        assert 0.0 <= pack.pre_pack_all_evidence_recall <= 100.0
        assert 0.0 <= pack.post_pack_all_evidence_recall <= 100.0
        assert 0.0 <= pack.conditional_retention <= 100.0
        assert pack.avg_packed_tokens <= pack.token_budget

    markdown = format_markdown_report(report)
    assert "| Mode | Recall@1 | Recall@5 | MRR |" in markdown
    assert "`hybrid`" in markdown
    assert "Per-Category Breakdown" in markdown
    assert "Packing Retention" in markdown


def test_evaluate_retrieval_is_deterministic_across_three_runs() -> None:
    def _accuracy_signature(modes_report):
        return (
            tuple(
                (
                    m.mode,
                    m.recall_at_1,
                    m.recall_at_5,
                    m.mrr,
                    m.scope_isolation,
                    m.abstention_accuracy,
                    m.positive_queries,
                    m.scope_queries,
                    m.unanswerable_queries,
                )
                for m in modes_report.mode_metrics
            ),
            tuple(
                (c.category, c.recall_at_1, c.recall_at_5, c.mrr, c.pass_rate)
                for c in modes_report.category_breakdown
            ),
            tuple(
                (
                    p.token_budget,
                    p.pre_pack_all_evidence_recall,
                    p.post_pack_all_evidence_recall,
                    p.conditional_retention,
                )
                for p in modes_report.packing_retention
            ),
        )

    runs = [
        _accuracy_signature(
            evaluate_retrieval(modes=default_modes(), limit=5, repeat=1)
        )
        for _ in range(3)
    ]
    assert runs[0] == runs[1] == runs[2]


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
