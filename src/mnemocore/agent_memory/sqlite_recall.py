"""Bitemporal FTS recall and HDV reranking helpers for SQLite."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

from .errors import StorageError, ValidationError
from .fingerprint import fingerprint_similarity
from .models import (
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    RecallResult,
    utc_now,
)
from .sqlite_codecs import (
    _row_to_lifecycle_record,
    _row_to_record,
    _scope_from_row,
)
from .sqlite_explain import (
    _legacy_compatible_timestamp_sql,
    _load_evidence_lineages,
    _timeline_validity_value_sql,
)
from .sqlite_writes import _connection_scope
from .timeline import normalize_timeline_query

_MAX_QUERY_LENGTH = 100_000
_MAX_FTS_TOKENS = 64


def _fts_match_query(query: str) -> str:
    if not isinstance(query, str):
        raise ValidationError("query must be a string")
    if len(query) > _MAX_QUERY_LENGTH:
        raise ValidationError(f"query must be at most {_MAX_QUERY_LENGTH} characters")
    tokens = re.findall(r"\w+", query.casefold())
    if not tokens:
        raise ValidationError("query must contain at least one searchable word")
    unique_tokens = list(dict.fromkeys(tokens))[:_MAX_FTS_TOKENS]
    return " OR ".join(f'"{token}"' for token in unique_tokens)


def _get_search_scope_keys(scope: MemoryScope, *, include_ancestors: bool) -> list[str]:
    """Return the scope_key(s) to search.

    When include_ancestors=True we also include the parent project-level key
    (same tenant/user/agent/project but no session). This lets sessions
    naturally see reusable project preferences, hard failures, and procedures
    while keeping writes scope-exact.
    """
    keys = [scope.scope_key]
    if include_ancestors and scope.session_id is not None:
        parent = MemoryScope(
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            agent_id=scope.agent_id,
            project_id=scope.project_id,
            session_id=None,
        )
        parent_key = parent.scope_key
        if parent_key not in keys:
            keys.append(parent_key)
    return keys


def _normalize_memory_kinds(kinds: Sequence[MemoryKind]) -> list[MemoryKind]:
    normalized_kinds: list[MemoryKind] = []
    try:
        for kind in kinds:
            normalized_kind = MemoryKind(kind)
            if normalized_kind not in normalized_kinds:
                normalized_kinds.append(normalized_kind)
    except (TypeError, ValueError) as error:
        raise ValidationError(
            "kinds must contain only valid MemoryKind values"
        ) from error
    return normalized_kinds


def _unique_recall_rows(rows: list[sqlite3.Row], limit: int) -> list[sqlite3.Row]:
    selected: list[sqlite3.Row] = []
    seen_memory_ids: set[str] = set()
    for row in rows:
        if row["id"] in seen_memory_ids:
            continue
        seen_memory_ids.add(row["id"])
        selected.append(row)
        if len(selected) == limit:
            break
    return selected


def _recall_evidence_ids_for_scopes(
    path: Path,
    rows: list[sqlite3.Row],
    known_at: str,
    *,
    connection: sqlite3.Connection | None = None,
) -> dict[str, tuple[str, ...]]:
    if not rows:
        return {}
    roots_by_scope: dict[MemoryScope, dict[str, str]] = {}
    prefetched_by_scope: dict[MemoryScope, dict[str, MemoryRecord]] = {}
    for row in rows:
        row_scope = _scope_from_row(row)
        roots_by_scope.setdefault(row_scope, {})[row["id"]] = row["lifecycle_event_id"]
        prefetched_by_scope.setdefault(row_scope, {})[row["id"]] = _row_to_record(
            path, row
        )
    evidence_ids: dict[str, tuple[str, ...]] = {}

    def _run_on_conn(conn: sqlite3.Connection) -> None:
        conn.row_factory = sqlite3.Row
        for row_scope, root_event_ids in roots_by_scope.items():
            lineages = _load_evidence_lineages(
                conn,
                path,
                row_scope,
                root_event_ids,
                known_at,
                prefetched_memories=prefetched_by_scope[row_scope],
            )
            evidence_ids.update(
                (memory_id, lineage.event_ids)
                for memory_id, lineage in lineages.items()
            )

    try:
        if connection is not None:
            _run_on_conn(connection)
        else:
            with _connection_scope(path) as owned_conn:
                _run_on_conn(owned_conn)
    except sqlite3.Error as error:
        raise StorageError(
            f"Failed to load recall evidence from {path}: {error}"
        ) from error
    return evidence_ids


def _row_bm25_raw(row: Any) -> float | None:
    try:
        val = row["bm25_raw"]
    except (KeyError, IndexError):
        return None
    return None if val is None else float(val)


def _compute_hdv_fusion(hdv_sim: float, bm25_raw: float | None) -> float:
    if bm25_raw is None:
        return float(hdv_sim)
    abs_bm25 = max(0.0, -bm25_raw)
    bm25_contrib = abs_bm25 / (1.0 + abs_bm25)
    return 0.5 * float(hdv_sim) + 0.5 * bm25_contrib


def _rows_to_recall_results(
    path: Path,
    rows: list[sqlite3.Row],
    evidence_ids: Mapping[str, tuple[str, ...]],
    limit: int,
    *,
    query: Optional[str] = None,
    use_hdv_rerank: bool = False,
    fingerprint_fn: Optional[Callable[[str, str], float]] = None,
    row_to_record_fn: Optional[Callable[[Path, sqlite3.Row], Any]] = None,
    precomputed_hdv: Mapping[str, tuple[float, float]] | None = None,
    hdv_failed: bool = False,
) -> list[RecallResult]:
    """Convert candidate rows (post providers/rerank) to RecallResults.

    Enriches score_components with bm25 + optional hdv/fusion signals for explainability.
    Rank/reciprocal is based on final ordering of provided rows (supports HDV rerank).
    """
    scorer = fingerprint_similarity if fingerprint_fn is None else fingerprint_fn
    to_record = (
        _row_to_lifecycle_record if row_to_record_fn is None else row_to_record_fn
    )
    results: list[RecallResult] = []
    for row in rows:
        rank = len(results) + 1
        reciprocal_rank = 1.0 / rank
        bm25_raw = float(row["bm25_raw"])
        score_components: dict[str, Any] = {
            "bm25_rank": reciprocal_rank,
            "bm25_raw": bm25_raw,
        }
        reason = "Matched lexical terms in the authorized scope"
        if use_hdv_rerank and query:
            if hdv_failed:
                score_components["hdv_error"] = True
                reason = (
                    "Matched lexical terms in the authorized scope "
                    "(HDV rerank failed; fell back to lexical order)"
                )
            elif precomputed_hdv is not None and row["id"] in precomputed_hdv:
                hdv_sim, fusion = precomputed_hdv[row["id"]]
                score_components["hdv"] = float(hdv_sim)
                score_components["fusion"] = float(fusion)
                reason = (
                    f"Lexical match + HDV rerank fusion (bm25_raw={bm25_raw:.4f}, "
                    f"hdv={hdv_sim:.4f}, fusion={fusion:.4f})"
                )
            else:
                try:
                    hdv_sim = float(scorer(query, str(row["content"] or "")))
                    fusion = _compute_hdv_fusion(hdv_sim, bm25_raw)
                    score_components["hdv"] = hdv_sim
                    score_components["fusion"] = fusion
                    reason = (
                        f"Lexical match + HDV rerank fusion (bm25_raw={bm25_raw:.4f}, "
                        f"hdv={hdv_sim:.4f}, fusion={fusion:.4f})"
                    )
                except Exception:
                    # Surface HDV degradation visibly instead of silent lexical fallback.
                    score_components["hdv_error"] = True
                    reason = (
                        "Matched lexical terms in the authorized scope "
                        "(HDV rerank failed; fell back to lexical order)"
                    )
        results.append(
            RecallResult(
                memory=to_record(path, row),
                score=reciprocal_rank,
                score_components=score_components,
                reason=reason,
                evidence_ids=evidence_ids[row["id"]],
            )
        )
    return results


def _fts_candidate_provider(
    path: Path,
    scope: MemoryScope,
    match_query: str,
    normalized_kinds: list[MemoryKind],
    valid_timestamp: str,
    known_timestamp: str,
    fetch_limit: int,
    *,
    search_scope_keys: list[str] | None = None,
    connection: sqlite3.Connection | None = None,
) -> list[sqlite3.Row]:
    """Clear FTS candidate provider (starting point for hybrid candidate collection).

    Enforces active status and temporal validity (as_of).
    When search_scope_keys is provided (for include_ancestors), searches across
    them (exact session + project level etc.). Otherwise uses the given scope.
    Returns overfetched rows ordered by bm25.
    """
    scope_keys = search_scope_keys or [scope.scope_key]
    scope_ph = ", ".join("?" for _ in scope_keys)

    known_from_sql = _legacy_compatible_timestamp_sql("lifecycle.known_from")
    known_to_sql = _legacy_compatible_timestamp_sql("lifecycle.known_to")
    validity_from_value_sql = _timeline_validity_value_sql("valid_from")
    validity_to_value_sql = _timeline_validity_value_sql("valid_to")
    valid_from_sql = _legacy_compatible_timestamp_sql(validity_from_value_sql)
    valid_to_sql = _legacy_compatible_timestamp_sql(validity_to_value_sql)
    sql = f"""
        SELECT memories.*, bm25(memory_fts) AS bm25_raw,
               lifecycle.status AS lifecycle_status,
               {validity_from_value_sql} AS lifecycle_valid_from,
               {validity_to_value_sql} AS lifecycle_valid_to,
               lifecycle.event_id AS lifecycle_event_id
        FROM memory_fts
        JOIN memories ON memories.id = memory_fts.memory_id
        JOIN memory_lifecycle AS lifecycle
          ON lifecycle.memory_id = memories.id
         AND lifecycle.scope_key = memories.scope_key
        WHERE memory_fts MATCH ?
          AND memories.scope_key IN ({scope_ph})
          AND lifecycle.status IN (?, ?)
          AND {known_from_sql} <= ?
          AND (lifecycle.known_to IS NULL OR {known_to_sql} > ?)
          AND ({validity_from_value_sql} IS NULL OR {valid_from_sql} <= ?)
          AND ({validity_to_value_sql} IS NULL OR {valid_to_sql} > ?)
    """
    parameters: list[Any] = [
        match_query,
        *scope_keys,
        MemoryStatus.ACTIVE.value,
        MemoryStatus.SUPERSEDED.value,
        known_timestamp,
        known_timestamp,
        valid_timestamp,
        valid_timestamp,
    ]
    if normalized_kinds:
        kind_ph = ", ".join("?" for _ in normalized_kinds)
        sql += f" AND memories.kind IN ({kind_ph})"
        parameters.extend(kind.value for kind in normalized_kinds)
    sql += " ORDER BY bm25(memory_fts) ASC, memories.id ASC LIMIT ?"
    parameters.append(fetch_limit)

    try:
        if connection is not None:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(sql, parameters).fetchall()
        else:
            with _connection_scope(path) as owned_conn:
                owned_conn.row_factory = sqlite3.Row
                rows = owned_conn.execute(sql, parameters).fetchall()
    except sqlite3.Error as error:
        raise StorageError(f"Failed to recall memories from {path}: {error}") from error
    return rows


def _apply_hdv_rerank(
    query: str,
    rows: list[sqlite3.Row],
    *,
    fingerprint_fn: Optional[Callable[[str, str], float]] = None,
    scores_out: dict[str, tuple[float, float]] | None = None,
) -> list[sqlite3.Row]:
    """HDV rerank signal using AgentMemory's local deterministic fingerprint.

    Computes HDV similarity and BM25+HDV fusion once per candidate and sorts
    candidates by the exact fusion score. Falls back to original FTS order
    unchanged if fingerprinting fails.
    """
    if not rows or not query:
        return rows
    scorer = fingerprint_similarity if fingerprint_fn is None else fingerprint_fn
    try:
        scored: list[tuple[float, sqlite3.Row]] = []
        computed: dict[str, tuple[float, float]] = {}
        for row in rows:
            hdv_sim = float(scorer(query, str(row["content"] or "")))
            fusion = _compute_hdv_fusion(hdv_sim, _row_bm25_raw(row))
            computed[str(row["id"])] = (hdv_sim, fusion)
            scored.append((fusion, row))
        scored.sort(key=lambda t: t[0], reverse=True)
        if scores_out is not None:
            scores_out.update(computed)
        return [r for _, r in scored]
    except Exception:
        if scores_out is not None:
            scores_out.clear()
        return rows  # zero breakage: keep original FTS candidate order


def _recall(
    path: Path,
    scope: MemoryScope,
    query: str,
    *,
    kinds: Sequence[MemoryKind],
    limit: int,
    as_of: Optional[str],
    valid_at: Optional[str] = None,
    known_at: Optional[str] = None,
    use_hdv_rerank: bool = False,
    embedder: Optional[Callable[[str], Any]] = None,
    include_ancestors: bool = False,
) -> list[RecallResult]:
    """Recall refactored with explicit candidate providers + optional signals.

    - Starts with fts_provider (lexical).
    - Optional embedder hook for future embedding candidates (default None = zero-dep, off).
    - Optional HDV rerank on candidates (use_hdv_rerank test hook).
    - include_ancestors: when True, also search parent scopes (e.g. project level from a session).
      Results carry their original scope so provenance is clear.
    - score_components always enriched when signals active.
    """
    if embedder is not None:
        raise ValidationError("embedder is not supported by SQLiteMemoryStore")
    match_query = _fts_match_query(query)
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1000:
        raise ValidationError("limit must be between 1 and 1000")
    normalized_kinds = _normalize_memory_kinds(kinds)

    valid_timestamp, known_timestamp = normalize_timeline_query(
        as_of=as_of,
        valid_at=valid_at,
        known_at=known_at,
        now=utc_now(),
    )

    overfetch = limit * 3
    search_keys = _get_search_scope_keys(scope, include_ancestors=include_ancestors)
    precomputed_hdv: dict[str, tuple[float, float]] = {}
    hdv_failed = False

    try:
        with _connection_scope(path) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("BEGIN")
            try:
                fts_rows = _fts_candidate_provider(
                    path,
                    scope,
                    match_query,
                    normalized_kinds,
                    valid_timestamp,
                    known_timestamp,
                    overfetch,
                    search_scope_keys=search_keys,
                    connection=connection,
                )
                candidate_rows: list[sqlite3.Row] = list(fts_rows)

                if use_hdv_rerank and candidate_rows:
                    candidate_rows = _apply_hdv_rerank(
                        query,
                        candidate_rows,
                        scores_out=precomputed_hdv,
                    )
                    if not precomputed_hdv:
                        hdv_failed = True

                selected_rows = _unique_recall_rows(candidate_rows, limit)
                evidence_ids = _recall_evidence_ids_for_scopes(
                    path,
                    selected_rows,
                    known_timestamp,
                    connection=connection,
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
    except sqlite3.Error as error:
        raise StorageError(f"Failed to recall memories from {path}: {error}") from error

    return _rows_to_recall_results(
        path,
        selected_rows,
        evidence_ids,
        limit,
        query=query,
        use_hdv_rerank=use_hdv_rerank,
        precomputed_hdv=precomputed_hdv if precomputed_hdv else None,
        hdv_failed=hdv_failed,
    )
