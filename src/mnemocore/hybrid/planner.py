"""Intent-aware retrieval planning for MnemoCore hybrid retrieval.

Pure-stdlib deterministic query planner inspired by SimpleMem (2026),
HippoRAG 2 (ICML 2025), and SYNAPSE (ACL 2026):

- Extracts bitemporal constraints via :func:`parse_temporal_query` and strips
  matched temporal boilerplate into ``effective_query`` so FTS5/HDV scoring
  is not diluted by calendar words.
- Extracts structured entities via :func:`extract_entities` and detects
  multi-hop / relational cues to decide when to activate associative
  :func:`bitemporal_ppr` graph traversal.
- Automatically disables recency decay on explicit historical temporal
  queries so older memories inside the requested time window are not
  penalized behind unrelated recent records.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Literal

from mnemocore.agent_memory import MemoryKind, MemoryRecord, MemoryStatus

from .contracts import MAX_QUERY_LENGTH
from .graph_builder import extract_entities
from .query_parser import ParsedTemporalQuery, parse_temporal_query

RetrievalIntent = Literal["exact_lookup", "temporal", "associative_multihop"]

_RELATIONAL_CUE_RE = re.compile(
    r"\b(?:why|how|cause|caused|causes|because|impact|impacted|affect|affected|"
    r"depend|depends|dependent|related|between|connect|connected|connection|"
    r"chain|led\s+to|root\s+cause|origin|linked|downstream|upstream|through)\b",
    re.IGNORECASE,
)

_TECH_IDENT_RE = re.compile(
    r"(?:`[^`\r\n]{2,120}`|"
    r"\b(?:CVE-\d{4}-\d{4,7}|(?:PR|GH|ISSUE|RFC|ADR|INC|BUG|TICKET|JIRA|[A-Z]{2,8})(?:-|#[ ]?)\d+)\b|"
    r"\b[^\W\d_][^\W_]*(?:_+[^\W_]+)+\b|"
    r"\b[^\W\d_][\w]*(?:-[^\W_]+)+\b|"
    r"(?<![A-Za-z0-9_.:/-])(?:\.{1,2}/)?(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,10}\b)",
    re.UNICODE,
)

_STATEFUL_KINDS = frozenset(
    {
        MemoryKind.FACT,
        MemoryKind.DECISION,
        MemoryKind.PROCEDURE,
        MemoryKind.PREFERENCE,
        MemoryKind.SUMMARY,
    }
)


@dataclass(frozen=True, slots=True)
class RetrievalPlan:
    """Deterministic execution plan produced by :func:`plan_retrieval`."""

    original_query: str
    effective_query: str
    intent: RetrievalIntent
    temporal: ParsedTemporalQuery
    entities: tuple[str, ...]
    use_ppr: bool
    use_decay: bool
    has_technical_identifiers: bool
    strategy_boosts: Mapping[str, str] | None = None


def _normalize_optional_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _has_temporal_constraint(temporal: ParsedTemporalQuery) -> bool:
    return bool(
        temporal.matched_phrases
        or temporal.valid_at is not None
        or temporal.window_start is not None
        or temporal.window_end is not None
    )


def plan_retrieval(
    query: str,
    *,
    reference_time: datetime | None = None,
    enable_ppr: bool = True,
    enable_temporal: bool = True,
    enable_decay: bool = True,
) -> RetrievalPlan:
    """Analyze *query* and choose an optimal, deterministic retrieval plan."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must not be blank")
    if len(query) > MAX_QUERY_LENGTH:
        raise ValueError(f"query must be at most {MAX_QUERY_LENGTH} characters")

    if enable_temporal:
        temporal = parse_temporal_query(query, reference_time=reference_time)
    else:
        temporal = ParsedTemporalQuery(
            original_query=query,
            cleaned_query=query.strip(),
            valid_at=None,
            window_start=None,
            window_end=None,
            matched_phrases=(),
            confidence=0.0,
        )

    effective_query = (
        temporal.cleaned_query.strip()
        if temporal.cleaned_query and temporal.cleaned_query.strip()
        else query.strip()
    )

    # Extract entities from the temporally-cleaned query so stripped calendar
    # tokens (e.g. month names) do not falsely trigger multi-hop PPR.
    entities = extract_entities(effective_query)

    has_temporal = enable_temporal and _has_temporal_constraint(temporal)
    has_relational_cue = bool(_RELATIONAL_CUE_RE.search(effective_query))
    has_multihop_signal = len(entities) >= 2 or has_relational_cue
    use_ppr = bool(enable_ppr and has_multihop_signal)

    has_tech = bool(_TECH_IDENT_RE.search(effective_query))
    strategy_boosts: Mapping[str, str] | None = (
        MappingProxyType({"lexical": "high"}) if has_tech else None
    )

    if has_temporal and not use_ppr:
        intent: RetrievalIntent = "temporal"
    elif use_ppr:
        intent = "associative_multihop"
    else:
        intent = "exact_lookup"

    # Never penalize historical records with recency decay on explicit temporal queries.
    use_decay = bool(enable_decay and not has_temporal)

    return RetrievalPlan(
        original_query=query,
        effective_query=effective_query,
        intent=intent,
        temporal=temporal,
        entities=entities,
        use_ppr=use_ppr,
        use_decay=use_decay,
        has_technical_identifiers=has_tech,
        strategy_boosts=strategy_boosts,
    )


def record_matches_temporal_plan(
    record: MemoryRecord,
    temporal: ParsedTemporalQuery,
) -> bool:
    """Return True when *record* satisfies the bitemporal window in *temporal*."""
    if not _has_temporal_constraint(temporal):
        return record.status is MemoryStatus.ACTIVE

    if record.status not in (MemoryStatus.ACTIVE, MemoryStatus.SUPERSEDED):
        return False

    rec_start = _normalize_optional_utc(record.valid_from or record.observed_at)
    rec_end = _normalize_optional_utc(record.valid_to)
    win_start = _normalize_optional_utc(temporal.window_start)
    win_end = _normalize_optional_utc(temporal.window_end)
    valid_at = _normalize_optional_utc(temporal.valid_at)

    # Window query: [window_start, window_end)
    if win_start is not None or win_end is not None:
        if rec_end is not None and record.kind in _STATEFUL_KINDS:
            # Explicit closed/half-open validity interval: test interval overlap.
            if win_start is not None and rec_end <= win_start:
                return False
            if win_end is not None and rec_start is not None and rec_start >= win_end:
                return False
            return True

        # Open-ended stateful record or point-in-time episodic/observation record.
        if win_start is not None and win_end is not None:
            if rec_start is None:
                return False
            if record.kind in _STATEFUL_KINDS and rec_end is None:
                # Still-valid stateful records cover [rec_start, infinity), so
                # they overlap every window that ends after they started even
                # when they began before the window opened.
                return record.status is MemoryStatus.ACTIVE and rec_start < win_end
            return win_start <= rec_start < win_end
        if win_start is not None:
            # "since X": either started at/after X or still active across X.
            if record.kind in _STATEFUL_KINDS and rec_end is None:
                return record.status is MemoryStatus.ACTIVE
            return rec_start is not None and rec_start >= win_start
        if win_end is not None:
            # "before X": started strictly before X.
            return rec_start is not None and rec_start < win_end

    # Point-in-time valid_at check
    if valid_at is not None:
        if rec_start is not None and rec_start > valid_at:
            return False
        if rec_end is not None and rec_end <= valid_at:
            return False
        if rec_end is None and record.status is MemoryStatus.SUPERSEDED:
            return False
        return True

    return record.status is MemoryStatus.ACTIVE


def filter_records_by_temporal_plan(
    records: Sequence[MemoryRecord],
    temporal: ParsedTemporalQuery,
) -> tuple[MemoryRecord, ...]:
    """Filter *records* to those matching *temporal* constraints."""
    latest_by_id: dict[str, MemoryRecord] = {}
    for record in records:
        latest_by_id[record.id] = record
    deduped = tuple(latest_by_id.values())
    if not _has_temporal_constraint(temporal):
        return tuple(r for r in deduped if r.status is MemoryStatus.ACTIVE)
    return tuple(
        record for record in deduped if record_matches_temporal_plan(record, temporal)
    )


__all__ = [
    "RetrievalIntent",
    "RetrievalPlan",
    "filter_records_by_temporal_plan",
    "plan_retrieval",
    "record_matches_temporal_plan",
]
