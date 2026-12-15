"""Tests for mnemocore.hybrid.query_parser."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

import pytest

from mnemocore.hybrid.query_parser import (
    compile_metadata_filter,
    matches_metadata,
    matches_tags,
    parse_temporal_query,
)

_REF = datetime(2026, 6, 15, 14, 30, 0, tzinfo=timezone.utc)


class TestParseTemporalQuery:
    def test_today_and_yesterday(self) -> None:
        q_today = parse_temporal_query("What deployed today?", reference_time=_REF)
        assert q_today.window_start == datetime(2026, 6, 15, 0, 0, tzinfo=timezone.utc)
        assert q_today.window_end == datetime(2026, 6, 16, 0, 0, tzinfo=timezone.utc)
        assert q_today.valid_at == _REF
        assert q_today.cleaned_query == "What deployed?"
        assert q_today.matched_phrases == ("today",)
        assert q_today.confidence >= 0.8

        q_yest = parse_temporal_query("Incidents from yesterday", reference_time=_REF)
        assert q_yest.window_start == datetime(2026, 6, 14, 0, 0, tzinfo=timezone.utc)
        assert q_yest.window_end == datetime(2026, 6, 15, 0, 0, tzinfo=timezone.utc)
        assert q_yest.valid_at == datetime(2026, 6, 14, 23, 59, 59, tzinfo=timezone.utc)
        assert "yesterday" not in q_yest.cleaned_query.casefold()

    def test_last_week_and_last_n_units(self) -> None:
        q_lw = parse_temporal_query(
            "Database schema changes last week", reference_time=_REF
        )
        assert q_lw.window_start == datetime(2026, 6, 8, 14, 30, tzinfo=timezone.utc)
        assert q_lw.window_end == _REF
        assert q_lw.cleaned_query == "Database schema changes"

        q_days = parse_temporal_query("Alerts in the last 3 days", reference_time=_REF)
        assert q_days.window_start == datetime(2026, 6, 12, 14, 30, tzinfo=timezone.utc)
        assert q_days.window_end == _REF
        assert q_days.cleaned_query == "Alerts"

        q_weeks = parse_temporal_query("PRs merged last 2 weeks", reference_time=_REF)
        assert q_weeks.window_start == datetime(2026, 6, 1, 14, 30, tzinfo=timezone.utc)
        assert q_weeks.cleaned_query == "PRs merged"

        # Month clamping edge case: March 31 minus 1 month -> Feb 28 (non-leap 2026).
        ref_mar31 = datetime(2026, 3, 31, 10, 0, tzinfo=timezone.utc)
        q_mo = parse_temporal_query("Errors last 1 month", reference_time=ref_mar31)
        assert q_mo.window_start == datetime(2026, 2, 28, 10, 0, tzinfo=timezone.utc)
        assert q_mo.cleaned_query == "Errors"

    def test_in_month_year_and_quarter(self) -> None:
        q_mar = parse_temporal_query(
            "Deployment plan in March 2026", reference_time=_REF
        )
        assert q_mar.window_start == datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc)
        assert q_mar.window_end == datetime(2026, 4, 1, 0, 0, tzinfo=timezone.utc)
        assert q_mar.valid_at == datetime(2026, 3, 31, 23, 59, 59, tzinfo=timezone.utc)
        assert q_mar.cleaned_query == "Deployment plan"
        assert q_mar.confidence >= 0.9

        q_q1 = parse_temporal_query("Roadmap in Q1 2026", reference_time=_REF)
        assert q_q1.window_start == datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
        assert q_q1.window_end == datetime(2026, 4, 1, 0, 0, tzinfo=timezone.utc)
        assert q_q1.cleaned_query == "Roadmap"

    def test_since_before_and_between_iso_dates(self) -> None:
        q_since = parse_temporal_query("Outages since 2026-01-01", reference_time=_REF)
        assert q_since.window_start == datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
        assert q_since.window_end is None
        assert q_since.cleaned_query == "Outages"

        q_before = parse_temporal_query("Config before 2026-06-01", reference_time=_REF)
        assert q_before.window_start is None
        assert q_before.window_end == datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
        assert q_before.valid_at == datetime(
            2026, 5, 31, 23, 59, 59, tzinfo=timezone.utc
        )
        assert q_before.cleaned_query == "Config"

        q_between = parse_temporal_query(
            "Releases between 2026-02-01 and 2026-02-10", reference_time=_REF
        )
        assert q_between.window_start == datetime(2026, 2, 1, 0, 0, tzinfo=timezone.utc)
        assert q_between.window_end == datetime(2026, 2, 11, 0, 0, tzinfo=timezone.utc)
        assert q_between.cleaned_query == "Releases"

        q_ago = parse_temporal_query("Deployments 3 days ago", reference_time=_REF)
        assert q_ago.window_start == datetime(2026, 6, 12, 0, 0, tzinfo=timezone.utc)
        assert q_ago.window_end == datetime(2026, 6, 13, 0, 0, tzinfo=timezone.utc)
        assert q_ago.cleaned_query == "Deployments"

        q_on = parse_temporal_query("Audit on 2026-05-02", reference_time=_REF)
        assert q_on.window_start == datetime(2026, 5, 2, 0, 0, tzinfo=timezone.utc)
        assert q_on.window_end == datetime(2026, 5, 3, 0, 0, tzinfo=timezone.utc)
        assert q_on.cleaned_query == "Audit"

        q_tw = parse_temporal_query("Builds this week", reference_time=_REF)
        assert q_tw.window_start == datetime(2026, 6, 15, 0, 0, tzinfo=timezone.utc)
        assert q_tw.window_end == _REF
        assert q_tw.cleaned_query == "Builds"

    def test_false_positive_avoidance_and_pure_temporal_fallback(self) -> None:
        for benign in (
            "What may happen if we do this?",
            "Show me the sun icon and mon layout",
            "How do retries work in SQLite?",
            "Invalid date 2026-02-30 should not match",
        ):
            parsed = parse_temporal_query(benign, reference_time=_REF)
            assert parsed.window_start is None
            assert parsed.window_end is None
            assert parsed.valid_at is None
            assert parsed.matched_phrases == ()
            assert parsed.confidence == 0.0
            assert parsed.cleaned_query == benign

        # Query containing only a temporal token preserves original as cleaned_query.
        pure = parse_temporal_query("yesterday", reference_time=_REF)
        assert pure.cleaned_query == "yesterday"
        assert pure.window_start == datetime(2026, 6, 14, 0, 0, tzinfo=timezone.utc)

        with pytest.raises(ValueError):
            parse_temporal_query("today", reference_time=datetime(2026, 6, 15))

    def test_huge_relative_offsets_clamp_to_utc_year_one_without_crash(self) -> None:
        min_utc = datetime(1, 1, 1, tzinfo=timezone.utc)
        for query in (
            "Events in the last 3650 years",
            "Records from 3650 years ago",
            "Archive last 99999 years",
            "History last 999999 days",
        ):
            parsed = parse_temporal_query(query, reference_time=_REF)
            assert parsed.window_start == min_utc
            assert parsed.window_end is not None
            assert parsed.window_start <= parsed.window_end

    def test_reversed_between_swaps_endpoints_and_strips_cleanly(self) -> None:
        parsed = parse_temporal_query(
            "What happened between 2026-06-01 and 2026-01-01?",
            reference_time=_REF,
        )
        assert parsed.window_start == datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
        assert parsed.window_end == datetime(2026, 6, 2, 0, 0, tzinfo=timezone.utc)
        assert parsed.cleaned_query == "What happened?"
        assert parsed.matched_phrases == ("between 2026-06-01 and 2026-01-01",)

    def test_iso_datetimes_with_time_components_and_multiple_phrases(self) -> None:
        q_ts = parse_temporal_query(
            "Errors since 2026-03-01T09:30:00Z", reference_time=_REF
        )
        assert q_ts.window_start == datetime(2026, 3, 1, 9, 30, 0, tzinfo=timezone.utc)
        assert q_ts.cleaned_query == "Errors"

        q_space_ts = parse_temporal_query(
            "Deploy between 2026-03-01 09:00:00 and 2026-03-01 17:30:00",
            reference_time=_REF,
        )
        assert q_space_ts.window_start == datetime(
            2026, 3, 1, 9, 0, 0, tzinfo=timezone.utc
        )
        assert q_space_ts.window_end == datetime(
            2026, 3, 1, 17, 30, 0, tzinfo=timezone.utc
        )
        assert q_space_ts.cleaned_query == "Deploy"

        q_multi = parse_temporal_query(
            "Outages since 2026-01-01 and before 2026-06-01",
            reference_time=_REF,
        )
        assert q_multi.window_start == datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
        assert q_multi.window_end == datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
        assert q_multi.cleaned_query == "Outages"
        assert len(q_multi.matched_phrases) == 2

    def test_since_before_same_date_keeps_clamped_non_empty_window(self) -> None:
        # "since X before X" intersects to the degenerate point X: the upper
        # bound is explicitly clamped to X + 1us so window_start < window_end
        # and valid_at stays inside the half-open [start, end) window.
        q = parse_temporal_query(
            "Outages since 2026-06-01 before 2026-06-01", reference_time=_REF
        )
        assert q.window_start == datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
        assert q.window_end == datetime(2026, 6, 1, 0, 0, 0, 1, tzinfo=timezone.utc)
        assert q.window_start < q.window_end
        assert q.valid_at == q.window_start
        assert q.window_start <= q.valid_at < q.window_end
        assert q.cleaned_query == "Outages"
        assert q.matched_phrases == (
            "since 2026-06-01",
            "before 2026-06-01",
        )

        # Order does not matter: the before-phrase first yields the same clamp.
        q_rev = parse_temporal_query(
            "Outages before 2026-06-01 since 2026-06-01", reference_time=_REF
        )
        assert q_rev.window_start == datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
        assert q_rev.window_end == datetime(2026, 6, 1, 0, 0, 0, 1, tzinfo=timezone.utc)
        assert q_rev.window_start < q_rev.window_end

    def test_all_relative_phrases_intersect_and_valid_at_stays_in_window(
        self,
    ) -> None:
        # Three bounded phrases: all are applied (intersection), not just one.
        q_three = parse_temporal_query(
            "Alerts since 2026-01-01 before 2026-06-01 and after 2026-02-01",
            reference_time=_REF,
        )
        assert q_three.window_start == datetime(2026, 2, 2, 0, 0, tzinfo=timezone.utc)
        assert q_three.window_end == datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
        assert q_three.window_start < q_three.window_end
        assert len(q_three.matched_phrases) == 3
        assert q_three.window_start <= q_three.valid_at < q_three.window_end

        # Relative + bounded phrases intersect too (last 7 days within before).
        q_rel = parse_temporal_query(
            "Alerts last 7 days before 2026-06-10", reference_time=_REF
        )
        assert q_rel.window_start == datetime(2026, 6, 8, 14, 30, tzinfo=timezone.utc)
        assert q_rel.window_end == datetime(2026, 6, 10, 0, 0, tzinfo=timezone.utc)
        assert q_rel.window_start < q_rel.window_end
        assert q_rel.window_start <= q_rel.valid_at < q_rel.window_end

        # Boundary point from two named periods clamps to a non-empty window.
        q_point = parse_temporal_query("Events yesterday today", reference_time=_REF)
        assert q_point.window_start == datetime(2026, 6, 15, 0, 0, tzinfo=timezone.utc)
        assert q_point.window_end is not None
        assert q_point.window_start < q_point.window_end
        assert q_point.window_start <= q_point.valid_at < q_point.window_end

    def test_equal_between_and_disjoint_multi_phrase_never_produce_empty_window(
        self,
    ) -> None:
        # Equal date-only between -> inclusive single-day window [start, start + 1 day)
        q_day = parse_temporal_query(
            "Audit between 2026-03-10 and 2026-03-10", reference_time=_REF
        )
        assert q_day.window_start == datetime(2026, 3, 10, 0, 0, tzinfo=timezone.utc)
        assert q_day.window_end == datetime(2026, 3, 11, 0, 0, tzinfo=timezone.utc)
        assert q_day.window_start < q_day.window_end
        assert q_day.cleaned_query == "Audit"

        # Equal timestamp between -> non-empty inclusive point window (window_end > window_start)
        q_ts = parse_temporal_query(
            "Trace between 2026-03-10T12:00:00Z and 2026-03-10T12:00:00Z",
            reference_time=_REF,
        )
        assert q_ts.window_start == datetime(2026, 3, 10, 12, 0, 0, tzinfo=timezone.utc)
        assert q_ts.window_end is not None
        assert q_ts.window_start < q_ts.window_end
        assert q_ts.valid_at == q_ts.window_start

        # Disjoint relative/bounded phrases keep primary valid window (never empty/inverted)
        q_disjoint_bounds = parse_temporal_query(
            "Incidents since 2026-06-01 and before 2026-01-01", reference_time=_REF
        )
        assert q_disjoint_bounds.window_start == datetime(
            2026, 6, 1, 0, 0, tzinfo=timezone.utc
        )
        assert q_disjoint_bounds.window_end is None
        assert q_disjoint_bounds.cleaned_query == "Incidents"

        q_disjoint_months = parse_temporal_query(
            "Deploys in January 2026 and in May 2026", reference_time=_REF
        )
        assert q_disjoint_months.window_start is not None
        assert q_disjoint_months.window_end is not None
        assert q_disjoint_months.window_start < q_disjoint_months.window_end
        assert q_disjoint_months.cleaned_query == "Deploys"


class TestMatchesTags:
    def test_all_five_tag_match_modes(self) -> None:
        # Non-strict modes include untagged records; empty request matches all.
        assert matches_tags([], ["prod"], mode="any") is True
        assert matches_tags([], ["prod"], mode="all") is True
        assert matches_tags(["dev"], [], mode="any") is True
        assert matches_tags(["dev"], [], mode="all") is True

        # Strict modes exclude untagged records when request is non-empty.
        assert matches_tags([], ["prod"], mode="any_strict") is False
        assert matches_tags([], ["prod"], mode="all_strict") is False
        assert matches_tags([], [], mode="any_strict") is True
        assert matches_tags([], [], mode="all_strict") is True

        # OR vs AND matching (case-insensitive).
        assert matches_tags(["Prod", "API"], ["api", "db"], mode="any") is True
        assert matches_tags(["Prod", "API"], ["api", "db"], mode="any_strict") is True
        assert matches_tags(["Prod", "API"], ["api", "db"], mode="all") is False
        assert matches_tags(["Prod", "API"], ["api", "db"], mode="all_strict") is False
        assert (
            matches_tags(["Prod", "API", "DB"], ["api", "db"], mode="all_strict")
            is True
        )

        # Exact mode: order-independent equality, empty matches ONLY untagged.
        assert matches_tags(["a", "b"], ["B", "A"], mode="exact") is True
        assert matches_tags(["a", "b"], ["a"], mode="exact") is False
        assert matches_tags([], [], mode="exact") is True
        assert matches_tags(["a"], [], mode="exact") is False

    def test_invalid_mode_and_string_guard(self) -> None:
        with pytest.raises(ValueError):
            matches_tags(["a"], ["a"], mode="subset")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            matches_tags("prod", ["prod"])  # type: ignore[arg-type]


class TestMetadataFilterSqlAndPythonParity:
    @pytest.fixture()
    def sqlite_rows(
        self,
    ) -> tuple[sqlite3.Connection, list[tuple[str, dict[str, Any]]]]:
        rows: list[tuple[str, dict[str, Any]]] = [
            (
                "r1",
                {
                    "env": "prod",
                    "priority": 10,
                    "active": True,
                    "owner": None,
                    "deploy": {"region": "eu-central-1", "retries": 3},
                },
            ),
            (
                "r2",
                {
                    "env": "staging",
                    "priority": 5,
                    "active": False,
                    "deploy": {"region": "us-east-1", "retries": 1},
                },
            ),
            (
                "r3",
                {
                    "env": "prod",
                    "priority": 1,
                    "active": 1,  # int 1 must NOT match bool True!
                    "deploy": {"region": "eu-central-1", "retries": 0},
                },
            ),
            ("r4", {}),
        ]
        conn = sqlite3.connect(":memory:")
        conn.execute(
            "CREATE TABLE memories (id TEXT PRIMARY KEY, metadata_json TEXT NOT NULL)"
        )
        conn.executemany(
            "INSERT INTO memories(id, metadata_json) VALUES (?, ?)",
            [(rid, json.dumps(meta)) for rid, meta in rows],
        )
        return conn, rows

    @pytest.mark.parametrize(
        "filter_spec,expected_ids",
        [
            ({}, {"r1", "r2", "r3", "r4"}),
            ({"env": "prod"}, {"r1", "r3"}),
            ({"env": {"$eq": "staging"}}, {"r2"}),
            ({"env": {"$ne": "prod"}}, {"r2", "r4"}),
            ({"owner": {"$eq": None}}, {"r1"}),
            ({"owner": {"$ne": None}}, {"r2", "r3", "r4"}),
            ({"owner": {"$exists": True}}, {"r1"}),
            ({"owner": {"$exists": False}}, {"r2", "r3", "r4"}),
            ({"active": True}, {"r1"}),
            ({"active": False}, {"r2"}),
            ({"active": 1}, {"r3"}),
            ({"env": {"$in": ["prod", "staging"]}}, {"r1", "r2", "r3"}),
            ({"env": {"$in": []}}, set()),
            ({"priority": {"$gt": 5}}, {"r1"}),
            ({"priority": {"$gte": 5}}, {"r1", "r2"}),
            ({"priority": {"$lt": 5}}, {"r3"}),
            ({"priority": {"$lte": 5}}, {"r2", "r3"}),
            ({"deploy.region": "eu-central-1", "deploy.retries": {"$gte": 1}}, {"r1"}),
            (
                {
                    "$or": [
                        {"env": "staging"},
                        {"$and": [{"env": "prod"}, {"priority": {"$gte": 10}}]},
                    ]
                },
                {"r1", "r2"},
            ),
        ],
    )
    def test_sql_and_python_parity(
        self,
        sqlite_rows: tuple[sqlite3.Connection, list[tuple[str, dict[str, Any]]]],
        filter_spec: dict[str, Any],
        expected_ids: set[str],
    ) -> None:
        conn, rows = sqlite_rows
        sql_clause, params = compile_metadata_filter(filter_spec)
        sql_ids = {
            row[0]
            for row in conn.execute(
                f"SELECT id FROM memories WHERE {sql_clause}", params
            ).fetchall()
        }
        py_ids = {rid for rid, meta in rows if matches_metadata(meta, filter_spec)}
        assert sql_ids == expected_ids
        assert py_ids == expected_ids

    @pytest.mark.parametrize(
        "bad_filter",
        [
            {"env') OR 1=1 --": "prod"},
            {"deploy..region": "eu-central-1"},
            {"1invalid": "x"},
            {"a-b": "x"},
            {"$unknown": "x"},
            {"env": {"$regex": ".*"}},
            {"$and": []},
            {"$or": []},
            {"priority": {"$gt": True}},
            {"priority": {"$gt": float("nan")}},
            {"env": {"$exists": "yes"}},
        ],
    )
    def test_rejects_sql_injection_and_invalid_filters(
        self, bad_filter: dict[str, Any]
    ) -> None:
        with pytest.raises(ValueError):
            compile_metadata_filter(bad_filter)
        with pytest.raises(ValueError):
            matches_metadata({}, bad_filter)

    def test_rejects_invalid_column_name(self) -> None:
        with pytest.raises(ValueError):
            compile_metadata_filter(
                {"env": "prod"}, column="metadata_json; DROP TABLE memories"
            )


def test_zero_count_relative_phrases_are_still_stripped() -> None:
    """A matched phrase must leave the lexical query even when count is 0."""
    for text in ("last 0 days incident", "0 days ago incident"):
        query = parse_temporal_query(text, reference_time=_REF)
        assert query.cleaned_query == "incident"
        assert len(query.matched_phrases) == 1
        assert query.window_start is not None and query.window_end is not None
        assert query.window_start < query.window_end


def test_last_zero_days_covers_the_reference_day_so_far() -> None:
    query = parse_temporal_query("last 0 days incident", reference_time=_REF)
    assert query.window_start == _REF.replace(hour=0, minute=0, second=0)
    assert query.window_end == _REF
