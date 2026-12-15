"""Signal-scored NL temporal query parser, 5-mode tag matcher, and safe metadata filter.

Pure-stdlib query analysis utilities for MnemoCore:
- :func:`parse_temporal_query`: extracts UTC temporal windows and point-in-time
  anchors from natural-language queries (``today``, ``yesterday``,
  ``last week``, ``last N days/weeks/months``, ``in March 2026``,
  ``since YYYY-MM-DD``, ``before YYYY-MM-DD``,
  ``between YYYY-MM-DD and YYYY-MM-DD``) while avoiding false positives on
  ordinary words and stripping matched phrases cleanly into ``cleaned_query``.
- :func:`matches_tags`: 5-mode tag visibility matcher (``any``, ``all``,
  ``any_strict``, ``all_strict``, ``exact``).
- :func:`compile_metadata_filter` and :func:`matches_metadata`: safe,
  parameterized SQLite ``json_extract`` filter compiler and matching pure-Python
  evaluator supporting ``$eq``, ``$ne``, ``$in``, ``$gt``, ``$gte``, ``$lt``,
  ``$lte``, ``$exists``, ``$and``, and ``$or`` with strict identifier validation.
"""

from __future__ import annotations

import bisect
import calendar
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from mnemocore.agent_memory import utc_now

TagMatchMode = Literal["any", "all", "any_strict", "all_strict", "exact"]

_VALID_TAG_MODES: frozenset[str] = frozenset(
    {"any", "all", "any_strict", "all_strict", "exact"}
)

_MONTHS: dict[str, int] = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

_MONTH_ALT = "|".join(_MONTHS.keys())
_ISO_DATE = (
    r"(?P<{name}>\d{{4}}-\d{{2}}-\d{{2}}"
    r"(?:[T ]\d{{2}}:\d{{2}}(?::\d{{2}}(?:\.\d{{1,6}})?)?"
    r"(?:[Zz]|[+-]\d{{2}}:\d{{2}})?)?)"
)

_BETWEEN_RE = re.compile(
    rf"\b(?:between|from)\s+{_ISO_DATE.format(name='start')}\s+"
    rf"(?:and|to|through)\s+{_ISO_DATE.format(name='end')}(?!\w)",
    re.IGNORECASE,
)
_SINCE_RE = re.compile(
    rf"\b(?P<prep>since|after)\s+{_ISO_DATE.format(name='date')}(?!\w)",
    re.IGNORECASE,
)
_BEFORE_RE = re.compile(
    rf"\b(?P<prep>before|until)\s+{_ISO_DATE.format(name='date')}(?!\w)",
    re.IGNORECASE,
)
_ON_DATE_RE = re.compile(
    rf"\b(?:(?:on|as\s+of)\s+)?{_ISO_DATE.format(name='date')}(?!\w)",
    re.IGNORECASE,
)
_IN_MONTH_YEAR_RE = re.compile(
    rf"\b(?:(?:in|during|for)\s+)?(?P<month>{_MONTH_ALT})\s+(?P<year>\d{{4}})\b",
    re.IGNORECASE,
)
_QUARTER_YEAR_RE = re.compile(
    r"\b(?:(?:in|during|for)\s+)?q(?P<quarter>[1-4])\s+(?P<year>\d{4})\b",
    re.IGNORECASE,
)
_LAST_N_UNITS_RE = re.compile(
    r"\b(?:(?:in|over|during)\s+)?(?:the\s+)?(?:last|past)\s+"
    r"(?P<count>\d{1,6})\s+(?P<unit>day|days|week|weeks|month|months|year|years)\b",
    re.IGNORECASE,
)
_N_UNITS_AGO_RE = re.compile(
    r"\b(?P<count>\d{1,6})\s+(?P<unit>day|days|week|weeks|month|months|year|years)\s+ago\b",
    re.IGNORECASE,
)
_LAST_PERIOD_RE = re.compile(
    r"\b(?:(?:in|during)\s+)?(?:last|past)\s+(?P<unit>week|month|year)\b",
    re.IGNORECASE,
)
_THIS_PERIOD_RE = re.compile(
    r"\b(?:(?:in|during)\s+)?this\s+(?P<unit>week|month|year)\b",
    re.IGNORECASE,
)
_TODAY_YESTERDAY_RE = re.compile(
    r"\b(?P<word>today|yesterday)\b",
    re.IGNORECASE,
)
_GAP_CONNECTOR_RE = re.compile(r"^\s*(?:,|;|and|or|to)\s*$", re.IGNORECASE)
_MIN_UTC = datetime(1, 1, 1, tzinfo=timezone.utc)
_MAX_UTC = datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)
_MAX_TEMPORAL_CANDIDATES = 64

_FIELD_PATH_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_COLUMN_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_COMPARISON_OPS: frozenset[str] = frozenset({"$gt", "$gte", "$lt", "$lte"})
_FIELD_OPS: frozenset[str] = frozenset(
    {"$eq", "$ne", "$in", "$gt", "$gte", "$lt", "$lte", "$exists"}
)
_LOGICAL_OPS: frozenset[str] = frozenset({"$and", "$or"})
_MAX_FILTER_DEPTH = 16
_MAX_FILTER_CLAUSES = 256
_MAX_IN_ITEMS = 256


@dataclass(frozen=True, slots=True)
class ParsedTemporalQuery:
    """Structured result of signal-scored natural-language temporal query parsing."""

    original_query: str
    cleaned_query: str
    valid_at: datetime | None
    window_start: datetime | None
    window_end: datetime | None
    matched_phrases: tuple[str, ...]
    confidence: float


def _normalize_utc(value: datetime | None) -> datetime:
    if value is None:
        return utc_now()
    if not isinstance(value, datetime):
        raise TypeError("reference_time must be a timezone-aware datetime or None")
    try:
        offset = value.utcoffset()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("reference_time must be timezone-aware") from exc
    if value.tzinfo is None or offset is None:
        raise ValueError("reference_time must be timezone-aware")
    return value.astimezone(timezone.utc)


def _parse_iso_timestamp(raw: str) -> tuple[datetime, bool] | None:
    """Parse ``YYYY-MM-DD`` or ISO-8601 datetime with optional time/tz into UTC."""
    try:
        if len(raw) == 10:
            year_s, month_s, day_s = raw.split("-")
            return (
                datetime(int(year_s), int(month_s), int(day_s), tzinfo=timezone.utc),
                False,
            )
        normalized = raw[:-1] + "+00:00" if raw[-1] in ("Z", "z") else raw
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        else:
            parsed = parsed.astimezone(timezone.utc)
        return (parsed, True)
    except (ValueError, OverflowError):
        return None


def _subtract_months(ref: datetime, months: int) -> datetime:
    total = ref.year * 12 + (ref.month - 1) - months
    if total < 12:
        return _MIN_UTC
    year, zero_month = divmod(total, 12)
    month = zero_month + 1
    last_day = calendar.monthrange(year, month)[1]
    return ref.replace(year=year, month=month, day=min(ref.day, last_day))


def _safe_add_timedelta(ref: datetime, delta: timedelta) -> datetime:
    try:
        result = ref + delta
    except OverflowError:
        return _MAX_UTC if delta >= timedelta(0) else _MIN_UTC
    if result > _MAX_UTC:
        return _MAX_UTC
    if result < _MIN_UTC:
        return _MIN_UTC
    return result


def _safe_subtract_timedelta(ref: datetime, delta: timedelta) -> datetime:
    try:
        result = ref - delta
    except OverflowError:
        return _MIN_UTC if delta >= timedelta(0) else _MAX_UTC
    if result < _MIN_UTC:
        return _MIN_UTC
    if result > _MAX_UTC:
        return _MAX_UTC
    return result


def _strip_spans(query: str, spans: Sequence[tuple[int, int]]) -> str:
    if not spans:
        return query.strip()
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        elif merged and _GAP_CONNECTOR_RE.match(query[merged[-1][1] : start]):
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    pieces: list[str] = []
    cursor = 0
    for start, end in merged:
        if start > cursor:
            pieces.append(query[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(query):
        pieces.append(query[cursor:])
    cleaned = "".join(pieces)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([?!.,;:])", r"\1", cleaned)
    cleaned = re.sub(r"^[,;:\-]+\s*", "", cleaned)
    cleaned = re.sub(r"\s*[,;:\-]+$", "", cleaned)
    cleaned = cleaned.strip()
    return cleaned if cleaned else query.strip()


def _spans_overlap(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return left[0] < right[1] and right[0] < left[1]


def parse_temporal_query(
    query: str,
    *,
    reference_time: datetime | None = None,
) -> ParsedTemporalQuery:
    """Parse temporal constraints from a natural-language *query*.

    Uses strict signal-scored patterns (explicit ISO dates/datetimes, ranges,
    month+year, quarters, explicit relative counts, and named relative periods)
    so ordinary words (such as ``"may"`` or ``"we"``) never trigger
    false-positive windows. Matched temporal phrases are stripped into
    :attr:`cleaned_query`.

    When several temporal phrases match (e.g. ``"since 2026-01-01 before
    2026-06-01"``), ALL of them are applied: their windows are intersected
    (max of lower bounds, min of upper bounds) so the result is the documented
    half-open window ``[window_start, window_end)`` with ``valid_at`` clamped
    into it. A degenerate point intersection (``since X before X``) is
    explicitly clamped to ``[X, X + 1 microsecond)`` so ``window_start <
    window_end`` always holds; strictly disjoint phrases leave the primary
    window untouched instead of producing an empty or inverted range.
    """
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    ref = _normalize_utc(reference_time)
    stripped = query.strip()
    if not stripped:
        return ParsedTemporalQuery(
            original_query=query,
            cleaned_query="",
            valid_at=None,
            window_start=None,
            window_end=None,
            matched_phrases=(),
            confidence=0.0,
        )

    day_start = ref.replace(hour=0, minute=0, second=0, microsecond=0)

    # Candidate match: (signal_priority, confidence, span, phrase, valid_at, start, end)
    candidates: list[
        tuple[
            int,
            float,
            tuple[int, int],
            str,
            datetime | None,
            datetime | None,
            datetime | None,
        ]
    ] = []

    # 1. Explicit date/datetime range: "between YYYY-MM-DD[...] and YYYY-MM-DD[...]"
    for idx_m, m in enumerate(_BETWEEN_RE.finditer(query)):
        if idx_m >= _MAX_TEMPORAL_CANDIDATES:
            break
        parsed_start = _parse_iso_timestamp(m.group("start"))
        parsed_end = _parse_iso_timestamp(m.group("end"))
        if parsed_start is not None and parsed_end is not None:
            start_dt, start_has_time = parsed_start
            end_dt, end_has_time = parsed_end
            if start_dt > end_dt:
                start_dt, end_dt = end_dt, start_dt
                start_has_time, end_has_time = end_has_time, start_has_time
            if end_has_time:
                end_excl = (
                    _safe_add_timedelta(end_dt, timedelta(microseconds=1))
                    if end_dt == start_dt
                    else end_dt
                )
                valid_at = end_dt
            else:
                end_excl = _safe_add_timedelta(end_dt, timedelta(days=1))
                valid_at = _safe_subtract_timedelta(end_excl, timedelta(seconds=1))
            candidates.append(
                (100, 0.98, m.span(), m.group(0), valid_at, start_dt, end_excl)
            )

    # 2. Lower-bounded: "since YYYY-MM-DD[...]" / "after YYYY-MM-DD[...]"
    for idx_m, m in enumerate(_SINCE_RE.finditer(query)):
        if idx_m >= _MAX_TEMPORAL_CANDIDATES:
            break
        parsed = _parse_iso_timestamp(m.group("date"))
        if parsed is not None:
            dt, has_time = parsed
            prep = m.group("prep").casefold()
            start_dt = (
                _safe_add_timedelta(dt, timedelta(days=1))
                if (prep == "after" and not has_time)
                else dt
            )
            candidates.append((95, 0.95, m.span(), m.group(0), ref, start_dt, None))

    # 3. Upper-bounded: "before YYYY-MM-DD[...]" / "until YYYY-MM-DD[...]"
    for idx_m, m in enumerate(_BEFORE_RE.finditer(query)):
        if idx_m >= _MAX_TEMPORAL_CANDIDATES:
            break
        parsed = _parse_iso_timestamp(m.group("date"))
        if parsed is not None:
            dt, has_time = parsed
            prep = m.group("prep").casefold()
            if has_time:
                end_dt = dt
                valid_at = dt
            else:
                end_dt = (
                    _safe_add_timedelta(dt, timedelta(days=1))
                    if prep == "until"
                    else dt
                )
                valid_at = _safe_subtract_timedelta(end_dt, timedelta(seconds=1))
            candidates.append((95, 0.95, m.span(), m.group(0), valid_at, None, end_dt))

    # 4. Explicit month + year: "in March 2026"
    for idx_m, m in enumerate(_IN_MONTH_YEAR_RE.finditer(query)):
        if idx_m >= _MAX_TEMPORAL_CANDIDATES:
            break
        month = _MONTHS[m.group("month").casefold()]
        year = int(m.group("year"))
        if 1900 <= year <= 2200:
            start_dt = datetime(year, month, 1, tzinfo=timezone.utc)
            end_dt = (
                datetime(year + 1, 1, 1, tzinfo=timezone.utc)
                if month == 12
                else datetime(year, month + 1, 1, tzinfo=timezone.utc)
            )
            candidates.append(
                (
                    90,
                    0.95,
                    m.span(),
                    m.group(0),
                    _safe_subtract_timedelta(end_dt, timedelta(seconds=1)),
                    start_dt,
                    end_dt,
                )
            )

    # 5. Quarter + year: "in Q1 2026"
    for idx_m, m in enumerate(_QUARTER_YEAR_RE.finditer(query)):
        if idx_m >= _MAX_TEMPORAL_CANDIDATES:
            break
        quarter = int(m.group("quarter"))
        year = int(m.group("year"))
        if 1900 <= year <= 2200:
            start_month = (quarter - 1) * 3 + 1
            start_dt = datetime(year, start_month, 1, tzinfo=timezone.utc)
            end_dt = (
                datetime(year + 1, 1, 1, tzinfo=timezone.utc)
                if start_month == 10
                else datetime(year, start_month + 3, 1, tzinfo=timezone.utc)
            )
            candidates.append(
                (
                    90,
                    0.95,
                    m.span(),
                    m.group(0),
                    _safe_subtract_timedelta(end_dt, timedelta(seconds=1)),
                    start_dt,
                    end_dt,
                )
            )

    # 6. Single explicit ISO date/datetime: "on 2026-03-15" / "2026-03-15T10:30:00Z"
    for idx_m, m in enumerate(_ON_DATE_RE.finditer(query)):
        if idx_m >= _MAX_TEMPORAL_CANDIDATES:
            break
        parsed = _parse_iso_timestamp(m.group("date"))
        if parsed is not None:
            dt, has_time = parsed
            if has_time:
                end_dt = _safe_add_timedelta(dt, timedelta(seconds=1))
                valid_at = dt
            else:
                end_dt = _safe_add_timedelta(dt, timedelta(days=1))
                valid_at = _safe_subtract_timedelta(end_dt, timedelta(seconds=1))
            candidates.append((85, 0.95, m.span(), m.group(0), valid_at, dt, end_dt))

    # 7. Relative explicit count: "last 7 days" / "past 3 months" / "last 3650 years"
    for idx_m, m in enumerate(_LAST_N_UNITS_RE.finditer(query)):
        if idx_m >= _MAX_TEMPORAL_CANDIDATES:
            break
        count = int(m.group("count"))
        unit = m.group("unit").casefold().rstrip("s")
        if unit == "day":
            start_dt = _safe_subtract_timedelta(ref, timedelta(days=count))
        elif unit == "week":
            start_dt = _safe_subtract_timedelta(ref, timedelta(weeks=count))
        elif unit == "month":
            start_dt = _subtract_months(ref, count)
        else:
            start_dt = _subtract_months(ref, count * 12)
        if start_dt >= ref:
            # "last 0 days" means the reference day so far (like "0 days ago"),
            # and the phrase is still stripped from the lexical query.
            start_dt = ref.replace(hour=0, minute=0, second=0, microsecond=0)
            if start_dt >= ref:
                start_dt = _safe_subtract_timedelta(ref, timedelta(microseconds=1))
        candidates.append((80, 0.90, m.span(), m.group(0), ref, start_dt, ref))

    # 8. Relative offset ago: "3 days ago" / "3650 years ago"
    for idx_m, m in enumerate(_N_UNITS_AGO_RE.finditer(query)):
        if idx_m >= _MAX_TEMPORAL_CANDIDATES:
            break
        count = int(m.group("count"))
        unit = m.group("unit").casefold().rstrip("s")
        # `count == 0` ("0 days ago") means the reference day itself; the
        # span is still stripped from the lexical query.
        if unit == "day":
            anchor = _safe_subtract_timedelta(ref, timedelta(days=count))
        elif unit == "week":
            anchor = _safe_subtract_timedelta(ref, timedelta(weeks=count))
        elif unit == "month":
            anchor = _subtract_months(ref, count)
        else:
            anchor = _subtract_months(ref, count * 12)
        anchor_day = anchor.replace(hour=0, minute=0, second=0, microsecond=0)
        candidates.append(
            (
                75,
                0.88,
                m.span(),
                m.group(0),
                anchor,
                anchor_day,
                _safe_add_timedelta(anchor_day, timedelta(days=1)),
            )
        )

    # 9. Named relative period: "last week" / "last month" / "last year"
    for idx_m, m in enumerate(_LAST_PERIOD_RE.finditer(query)):
        if idx_m >= _MAX_TEMPORAL_CANDIDATES:
            break
        unit = m.group("unit").casefold()
        if unit == "week":
            start_dt = _safe_subtract_timedelta(ref, timedelta(days=7))
        elif unit == "month":
            start_dt = _subtract_months(ref, 1)
        else:
            start_dt = _subtract_months(ref, 12)
        candidates.append((70, 0.85, m.span(), m.group(0), ref, start_dt, ref))

    # 10. Current period: "this week" / "this month" / "this year"
    for idx_m, m in enumerate(_THIS_PERIOD_RE.finditer(query)):
        if idx_m >= _MAX_TEMPORAL_CANDIDATES:
            break
        unit = m.group("unit").casefold()
        if unit == "week":
            start_dt = _safe_subtract_timedelta(
                day_start, timedelta(days=day_start.weekday())
            )
        elif unit == "month":
            start_dt = day_start.replace(day=1)
        else:
            start_dt = day_start.replace(month=1, day=1)
        candidates.append((65, 0.85, m.span(), m.group(0), ref, start_dt, ref))

    # 11. Today / Yesterday
    for idx_m, m in enumerate(_TODAY_YESTERDAY_RE.finditer(query)):
        if idx_m >= _MAX_TEMPORAL_CANDIDATES:
            break
        word = m.group("word").casefold()
        if word == "today":
            candidates.append(
                (
                    60,
                    0.85,
                    m.span(),
                    m.group(0),
                    ref,
                    day_start,
                    _safe_add_timedelta(day_start, timedelta(days=1)),
                )
            )
        else:
            yest_start = _safe_subtract_timedelta(day_start, timedelta(days=1))
            candidates.append(
                (
                    60,
                    0.85,
                    m.span(),
                    m.group(0),
                    _safe_subtract_timedelta(day_start, timedelta(seconds=1)),
                    yest_start,
                    day_start,
                )
            )

    if not candidates:
        return ParsedTemporalQuery(
            original_query=query,
            cleaned_query=stripped,
            valid_at=None,
            window_start=None,
            window_end=None,
            matched_phrases=(),
            confidence=0.0,
        )

    # Greedily select non-overlapping matches by priority, confidence, span length
    # using bisect on sorted accepted spans so overlap checks stay O(log M).
    candidates.sort(
        key=lambda item: (-item[0], -item[1], -(item[2][1] - item[2][0]), item[2][0])
    )
    accepted: list[
        tuple[
            int,
            float,
            tuple[int, int],
            str,
            datetime | None,
            datetime | None,
            datetime | None,
        ]
    ] = []
    accepted_starts: list[int] = []
    accepted_spans: list[tuple[int, int]] = []
    for cand in candidates:
        if len(accepted) >= _MAX_TEMPORAL_CANDIDATES:
            break
        span = cand[2]
        pos = bisect.bisect_left(accepted_starts, span[0])
        overlaps = False
        if pos > 0 and _spans_overlap(span, accepted_spans[pos - 1]):
            overlaps = True
        elif pos < len(accepted_spans) and _spans_overlap(span, accepted_spans[pos]):
            overlaps = True
        if overlaps:
            continue
        accepted_starts.insert(pos, span[0])
        accepted_spans.insert(pos, span)
        accepted.append(cand)

    # Combine compatible bounds from ALL accepted phrases by intersecting their
    # windows (e.g. "since 2026-01-01 before 2026-06-01"), anchoring on the
    # highest-priority, highest-confidence match (breaking ties left-to-right
    # in the query). When the intersection of two phrases is strictly disjoint
    # (start > end), the extra phrase is skipped so the primary window stays
    # intact. When the intersection degenerates to a single point (start ==
    # end, e.g. "since X before X", or two half-open windows that only
    # *touch* such as "yesterday today"), the upper bound is explicitly
    # clamped one microsecond past the lower bound so the half-open window
    # [window_start, window_end) is never empty, mirroring the equal-timestamp
    # "between" handling above. After combining, valid_at is clamped into
    # [window_start, window_end) whenever both bounds exist.
    accepted.sort(key=lambda item: (-item[0], -item[1], item[2][0]))
    primary = accepted[0]
    _prio, conf, _span, _phrase, sel_valid_at, win_start, win_end = primary
    for extra in accepted[1:]:
        _ep, _ec, _es, _ephrase, e_valid, e_start, e_end = extra
        cand_start = (
            e_start
            if win_start is None
            else (max(win_start, e_start) if e_start is not None else win_start)
        )
        cand_end = (
            e_end
            if win_end is None
            else (min(win_end, e_end) if e_end is not None else win_end)
        )
        if cand_start is not None and cand_end is not None:
            if cand_start > cand_end:
                # Strictly disjoint phrase: skip narrowing so the primary valid
                # window stays intact (never empty or inverted).
                continue
            if cand_start == cand_end:
                # Degenerate point intersection: clamp the upper bound one
                # microsecond up so window_start < window_end always holds.
                cand_end = _safe_add_timedelta(cand_start, timedelta(microseconds=1))
        if (
            win_end is None
            and e_end is not None
            and sel_valid_at == ref
            and e_valid is not None
        ):
            sel_valid_at = e_valid
        win_start, win_end = cand_start, cand_end

    if (
        win_start is not None
        and win_end is not None
        and sel_valid_at is not None
        and win_start < win_end
    ):
        # Keep the anchor point inside the half-open valid window.
        sel_valid_at = min(
            max(sel_valid_at, win_start),
            _safe_subtract_timedelta(win_end, timedelta(microseconds=1)),
        )

    accepted_by_pos = sorted(accepted, key=lambda item: item[2][0])
    spans = [item[2] for item in accepted_by_pos]
    phrases = tuple(item[3] for item in accepted_by_pos)
    cleaned = _strip_spans(query, spans)
    return ParsedTemporalQuery(
        original_query=query,
        cleaned_query=cleaned,
        valid_at=sel_valid_at,
        window_start=win_start,
        window_end=win_end,
        matched_phrases=phrases,
        confidence=conf,
    )


def _normalize_tag_set(tags: Iterable[str] | None) -> frozenset[str]:
    if tags is None:
        return frozenset()
    if isinstance(tags, (str, bytes)):
        raise TypeError("tags must be an iterable of strings, not a single string")
    normalized: set[str] = set()
    for tag in tags:
        if not isinstance(tag, str):
            raise TypeError("each tag must be a string")
        cleaned = tag.strip().casefold()
        if cleaned:
            normalized.add(cleaned)
    return frozenset(normalized)


def matches_tags(
    record_tags: Iterable[str] | None,
    required_tags: Iterable[str] | None,
    mode: TagMatchMode = "any",
) -> bool:
    """Evaluate 5-mode tag visibility semantics.

    Modes:
    - ``"any"``: OR overlap; untagged records remain visible; empty request matches all.
    - ``"all"``: AND subset; untagged records remain visible; empty request matches all.
    - ``"any_strict"``: OR overlap; untagged records excluded when request is non-empty.
    - ``"all_strict"``: AND subset; untagged records excluded when request is non-empty.
    - ``"exact"``: order-independent set equality (an empty request matches ONLY
      untagged records).
    """
    if mode not in _VALID_TAG_MODES:
        raise ValueError(
            f"Unsupported tag match mode {mode!r}; expected one of {sorted(_VALID_TAG_MODES)}"
        )
    rec = _normalize_tag_set(record_tags)
    req = _normalize_tag_set(required_tags)

    if mode == "exact":
        return rec == req
    if not req:
        return True
    if not rec:
        return mode in ("any", "all")
    if mode in ("any", "any_strict"):
        return bool(rec & req)
    return req <= rec


def _validate_field_path(path: str) -> str:
    if not isinstance(path, str) or not path:
        raise ValueError("metadata filter field path must be a non-empty string")
    if not _FIELD_PATH_RE.match(path):
        raise ValueError(f"Invalid metadata field path: {path!r}")
    segments = path.split(".")
    if any(not seg for seg in segments):
        raise ValueError(f"Invalid metadata field path with empty segment: {path!r}")
    return path


def _validate_column(column: str) -> str:
    if not isinstance(column, str) or not _COLUMN_NAME_RE.match(column):
        raise ValueError(f"Invalid SQL column name: {column!r}")
    return column


def _validate_scalar(value: Any, *, op: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{op} value must be a finite number")
    if value is not None and not isinstance(value, (str, int, float, bool)):
        raise ValueError(
            f"{op} value must be a JSON scalar (str, int, float, bool, or None)"
        )


def _validate_comparable(value: Any, *, op: str) -> None:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{op} requires a numeric or string value")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{op} value must be a finite number")
    if not isinstance(value, (int, float, str)):
        raise ValueError(f"{op} requires a numeric or string value")


def _sql_equals_expr(
    col: str, json_path: str, value: Any
) -> tuple[str, tuple[Any, ...]]:
    if value is None:
        return f"COALESCE(json_type({col}, '{json_path}') = 'null', 0)", ()
    if isinstance(value, bool):
        jtype = "true" if value else "false"
        return f"COALESCE(json_type({col}, '{json_path}') = '{jtype}', 0)", ()
    if isinstance(value, (int, float)):
        return (
            f"COALESCE(json_type({col}, '{json_path}') IN ('integer', 'real') "
            f"AND json_extract({col}, '{json_path}') = ?, 0)",
            (value,),
        )
    return (
        f"COALESCE(json_type({col}, '{json_path}') = 'text' "
        f"AND json_extract({col}, '{json_path}') = ?, 0)",
        (value,),
    )


def _validate_filter_op(op: str, value: Any) -> None:
    if op in ("$eq", "$ne"):
        _validate_scalar(value, op=op)
        return
    if op == "$exists":
        if not isinstance(value, bool):
            raise ValueError("$exists value must be a boolean")
        return
    if op == "$in":
        if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
            raise ValueError("$in value must be a list or tuple of scalars")
        if len(value) > _MAX_IN_ITEMS:
            raise ValueError(f"$in exceeds maximum item count of {_MAX_IN_ITEMS}")
        for item in value:
            _validate_scalar(item, op="$in")
        return
    if op in _COMPARISON_OPS:
        _validate_comparable(value, op=op)
        return
    raise ValueError(f"Unsupported metadata filter operator: {op!r}")


def _validate_filter_ast(
    spec: Mapping[str, Any], *, depth: int = 0, clause_counter: list[int] | None = None
) -> None:
    """Validate the full metadata filter AST, nesting depth, and clause budget."""
    if clause_counter is None:
        clause_counter = [0]
    if depth > _MAX_FILTER_DEPTH:
        raise ValueError(
            f"Metadata filter exceeds maximum nesting depth of {_MAX_FILTER_DEPTH}"
        )
    if not isinstance(spec, Mapping):
        raise ValueError("Metadata filter specification must be a mapping")
    if not spec:
        return

    for key, val in spec.items():
        if not isinstance(key, str):
            raise ValueError("Metadata filter keys must be strings")
        clause_counter[0] += 1
        if clause_counter[0] > _MAX_FILTER_CLAUSES:
            raise ValueError(
                f"Metadata filter exceeds maximum clause budget of {_MAX_FILTER_CLAUSES}"
            )

        if key in _LOGICAL_OPS:
            if (
                not isinstance(val, (list, tuple))
                or isinstance(val, (str, bytes))
                or not val
            ):
                raise ValueError(f"{key} requires a non-empty list of sub-filters")
            for sub in val:
                _validate_filter_ast(
                    sub, depth=depth + 1, clause_counter=clause_counter
                )
            continue

        if key.startswith("$"):
            raise ValueError(f"Unsupported top-level metadata operator: {key!r}")

        field_path = _validate_field_path(key)
        if isinstance(val, Mapping):
            if not val:
                raise ValueError(
                    f"Operator mapping for field {field_path!r} must not be empty"
                )
            first_op = True
            for op, op_val in val.items():
                if not first_op:
                    clause_counter[0] += 1
                    if clause_counter[0] > _MAX_FILTER_CLAUSES:
                        raise ValueError(
                            f"Metadata filter exceeds maximum clause budget of {_MAX_FILTER_CLAUSES}"
                        )
                first_op = False
                if not isinstance(op, str) or op not in _FIELD_OPS:
                    raise ValueError(
                        f"Unsupported operator {op!r} for field {field_path!r}"
                    )
                _validate_filter_op(op, op_val)
        else:
            _validate_filter_op("$eq", val)


def _compile_field_op(
    col: str, path: str, op: str, value: Any
) -> tuple[str, tuple[Any, ...]]:
    json_path = f"$.{path}"

    if op == "$eq":
        _validate_scalar(value, op="$eq")
        return _sql_equals_expr(col, json_path, value)

    if op == "$ne":
        _validate_scalar(value, op="$ne")
        eq_sql, eq_params = _sql_equals_expr(col, json_path, value)
        return f"NOT ({eq_sql})", eq_params

    if op == "$exists":
        if not isinstance(value, bool):
            raise ValueError("$exists value must be a boolean")
        if value:
            return f"json_type({col}, '{json_path}') IS NOT NULL", ()
        return f"json_type({col}, '{json_path}') IS NULL", ()

    if op == "$in":
        if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
            raise ValueError("$in value must be a list or tuple of scalars")
        if len(value) > _MAX_IN_ITEMS:
            raise ValueError(f"$in exceeds maximum item count of {_MAX_IN_ITEMS}")
        if not value:
            return "(1 = 0)", ()
        text_vals: list[str] = []
        num_vals: list[int | float] = []
        has_null = False
        has_true = False
        has_false = False
        for item in value:
            _validate_scalar(item, op="$in")
            if item is None:
                has_null = True
            elif isinstance(item, bool):
                if item:
                    has_true = True
                else:
                    has_false = True
            elif isinstance(item, (int, float)):
                num_vals.append(item)
            else:
                text_vals.append(item)

        branches: list[str] = []
        params: list[Any] = []
        if text_vals:
            placeholders = ", ".join("?" for _ in text_vals)
            branches.append(
                f"COALESCE(json_type({col}, '{json_path}') = 'text' "
                f"AND json_extract({col}, '{json_path}') IN ({placeholders}), 0)"
            )
            params.extend(text_vals)
        if num_vals:
            placeholders = ", ".join("?" for _ in num_vals)
            branches.append(
                f"COALESCE(json_type({col}, '{json_path}') IN ('integer', 'real') "
                f"AND json_extract({col}, '{json_path}') IN ({placeholders}), 0)"
            )
            params.extend(num_vals)
        if has_null:
            branches.append(f"COALESCE(json_type({col}, '{json_path}') = 'null', 0)")
        if has_true:
            branches.append(f"COALESCE(json_type({col}, '{json_path}') = 'true', 0)")
        if has_false:
            branches.append(f"COALESCE(json_type({col}, '{json_path}') = 'false', 0)")

        if len(branches) == 1:
            return branches[0], tuple(params)
        return "(" + " OR ".join(branches) + ")", tuple(params)

    if op in _COMPARISON_OPS:
        _validate_comparable(value, op=op)
        sql_op = {"$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}[op]
        if isinstance(value, (int, float)):
            return (
                f"(json_type({col}, '{json_path}') IN ('integer', 'real') "
                f"AND json_extract({col}, '{json_path}') {sql_op} ?)",
                (value,),
            )
        return (
            f"(json_type({col}, '{json_path}') = 'text' "
            f"AND json_extract({col}, '{json_path}') {sql_op} ?)",
            (value,),
        )

    raise ValueError(f"Unsupported metadata filter operator: {op!r}")


def _compile_node(
    col: str, spec: Mapping[str, Any], *, depth: int
) -> tuple[str, tuple[Any, ...]]:
    if depth > _MAX_FILTER_DEPTH:
        raise ValueError(
            f"Metadata filter exceeds maximum nesting depth of {_MAX_FILTER_DEPTH}"
        )
    if not isinstance(spec, Mapping):
        raise ValueError("Metadata filter specification must be a mapping")
    if not spec:
        return "1 = 1", ()

    clauses: list[str] = []
    params: list[Any] = []

    for key, val in spec.items():
        if not isinstance(key, str):
            raise ValueError("Metadata filter keys must be strings")

        if key in _LOGICAL_OPS:
            if (
                not isinstance(val, (list, tuple))
                or isinstance(val, (str, bytes))
                or not val
            ):
                raise ValueError(f"{key} requires a non-empty list of sub-filters")
            sub_clauses: list[str] = []
            for sub in val:
                s_sql, s_params = _compile_node(col, sub, depth=depth + 1)
                sub_clauses.append(f"({s_sql})")
                params.extend(s_params)
            joiner = " AND " if key == "$and" else " OR "
            clauses.append("(" + joiner.join(sub_clauses) + ")")
            continue

        if key.startswith("$"):
            raise ValueError(f"Unsupported top-level metadata operator: {key!r}")

        field_path = _validate_field_path(key)
        if isinstance(val, Mapping):
            if not val:
                raise ValueError(
                    f"Operator mapping for field {field_path!r} must not be empty"
                )
            for op, op_val in val.items():
                if not isinstance(op, str) or op not in _FIELD_OPS:
                    raise ValueError(
                        f"Unsupported operator {op!r} for field {field_path!r}"
                    )
                op_sql, op_params = _compile_field_op(col, field_path, op, op_val)
                clauses.append(op_sql)
                params.extend(op_params)
        else:
            op_sql, op_params = _compile_field_op(col, field_path, "$eq", val)
            clauses.append(op_sql)
            params.extend(op_params)

    if len(clauses) == 1:
        return clauses[0], tuple(params)
    return "(" + " AND ".join(clauses) + ")", tuple(params)


def compile_metadata_filter(
    filter_spec: Mapping[str, Any],
    *,
    column: str = "metadata_json",
) -> tuple[str, tuple[Any, ...]]:
    """Compile a declarative metadata filter to parameterized SQLite SQL.

    Supports ``$eq``, ``$ne``, ``$in``, ``$gt``, ``$gte``, ``$lt``, ``$lte``,
    ``$exists``, ``$and``, and ``$or`` with strict field-path validation
    (``^[A-Za-z_][A-Za-z0-9_.]*$``) and parameter binding to prevent SQL
    injection.
    """
    valid_col = _validate_column(column)
    _validate_filter_ast(filter_spec)
    return _compile_node(valid_col, filter_spec, depth=0)


_MISSING = object()


def _resolve_path(metadata: Mapping[str, Any], path: str) -> Any:
    current: Any = metadata
    for segment in path.split("."):
        if not isinstance(current, Mapping) or segment not in current:
            return _MISSING
        current = current[segment]
    return current


def _scalar_equals(actual: Any, target: Any) -> bool:
    if actual is _MISSING:
        return False
    if target is None:
        return actual is None
    if isinstance(target, bool):
        return isinstance(actual, bool) and actual is target
    if isinstance(actual, bool):
        return False
    if isinstance(target, (int, float)):
        return isinstance(actual, (int, float)) and actual == target
    return isinstance(actual, str) and actual == target


def _eval_field_op(actual: Any, op: str, target: Any) -> bool:
    if op == "$eq":
        _validate_scalar(target, op="$eq")
        return _scalar_equals(actual, target)
    if op == "$ne":
        _validate_scalar(target, op="$ne")
        return not _scalar_equals(actual, target)
    if op == "$exists":
        if not isinstance(target, bool):
            raise ValueError("$exists value must be a boolean")
        return (actual is not _MISSING) if target else (actual is _MISSING)
    if op == "$in":
        if not isinstance(target, (list, tuple)) or isinstance(target, (str, bytes)):
            raise ValueError("$in value must be a list or tuple of scalars")
        for item in target:
            _validate_scalar(item, op="$in")
        return any(_scalar_equals(actual, item) for item in target)
    if op in _COMPARISON_OPS:
        _validate_comparable(target, op=op)
        if actual is _MISSING or actual is None or isinstance(actual, bool):
            return False
        if isinstance(target, (int, float)):
            if not isinstance(actual, (int, float)):
                return False
        elif not isinstance(actual, str):
            return False
        if op == "$gt":
            return bool(actual > target)
        if op == "$gte":
            return bool(actual >= target)
        if op == "$lt":
            return bool(actual < target)
        return bool(actual <= target)
    raise ValueError(f"Unsupported metadata filter operator: {op!r}")


def _eval_node(
    metadata: Mapping[str, Any], spec: Mapping[str, Any], *, depth: int
) -> bool:
    if depth > _MAX_FILTER_DEPTH:
        raise ValueError(
            f"Metadata filter exceeds maximum nesting depth of {_MAX_FILTER_DEPTH}"
        )
    if not isinstance(spec, Mapping):
        raise ValueError("Metadata filter specification must be a mapping")
    if not spec:
        return True

    for key, val in spec.items():
        if not isinstance(key, str):
            raise ValueError("Metadata filter keys must be strings")
        if key == "$and":
            if (
                not isinstance(val, (list, tuple))
                or isinstance(val, (str, bytes))
                or not val
            ):
                raise ValueError("$and requires a non-empty list of sub-filters")
            if not all(_eval_node(metadata, sub, depth=depth + 1) for sub in val):
                return False
            continue
        if key == "$or":
            if (
                not isinstance(val, (list, tuple))
                or isinstance(val, (str, bytes))
                or not val
            ):
                raise ValueError("$or requires a non-empty list of sub-filters")
            if not any(_eval_node(metadata, sub, depth=depth + 1) for sub in val):
                return False
            continue
        if key.startswith("$"):
            raise ValueError(f"Unsupported top-level metadata operator: {key!r}")

        field_path = _validate_field_path(key)
        actual = _resolve_path(metadata, field_path)
        if isinstance(val, Mapping):
            if not val:
                raise ValueError(
                    f"Operator mapping for field {field_path!r} must not be empty"
                )
            for op, op_val in val.items():
                if not isinstance(op, str) or op not in _FIELD_OPS:
                    raise ValueError(
                        f"Unsupported operator {op!r} for field {field_path!r}"
                    )
                if not _eval_field_op(actual, op, op_val):
                    return False
        else:
            if not _eval_field_op(actual, "$eq", val):
                return False
    return True


def matches_metadata(
    metadata: Mapping[str, Any] | None,
    filter_spec: Mapping[str, Any],
) -> bool:
    """Evaluate a declarative metadata filter directly against an in-memory mapping.

    Mirrors the exact semantics of :func:`compile_metadata_filter`.
    """
    _validate_filter_ast(filter_spec)
    meta: Mapping[str, Any] = {} if metadata is None else metadata
    return _eval_node(meta, filter_spec, depth=0)


__all__ = [
    "ParsedTemporalQuery",
    "TagMatchMode",
    "compile_metadata_filter",
    "matches_metadata",
    "matches_tags",
    "parse_temporal_query",
]
