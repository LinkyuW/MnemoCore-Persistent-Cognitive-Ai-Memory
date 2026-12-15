"""Rebuildable exact-scope SQLite FTS5 BM25 index with pure-Python fallback.

All state stored in this index is an ephemeral projection derived solely from
canonical ``AgentMemory`` records and can be rebuilt deterministically at any
time.  When the host SQLite build does not include the FTS5 extension (or when
``use_fts5=False`` is requested), the index transparently falls back to an
in-memory Okapi BM25 scorer with the same exact-scope isolation. Scores are not
identical across the two backends: the IDF formula differs from FTS5's
``bm25()``, the fallback removes stopwords, and FTS5's ``unicode61`` tokenizer
folds diacritics while the fallback only casefolds.
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from mnemocore.agent_memory import MemoryRecord, MemoryScope
from mnemocore.agent_memory.recall_keywords import recall_keywords_of

from .contracts import ExactScopeError
from .eligibility import dedupe_latest_revisions, is_retrievable

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_MAX_QUERY_TERMS = 64
_FTS5_COLLAPSED_THRESHOLD = 1e-4
_FTS5_COLLAPSED_FLOOR = 0.25
# BM25 column weight of write-time recall keywords relative to the content
# column (1.0). Keywords bridge vocabulary gaps but are a weaker signal than
# the text itself, so a content match always outranks an equal keyword match.
KEYWORD_COLUMN_WEIGHT = 0.5
_CREATE_FTS_MEMORIES = """
    CREATE VIRTUAL TABLE IF NOT EXISTS fts_memories
    USING fts5(
        memory_id UNINDEXED,
        content,
        keywords,
        tokenize='unicode61'
    )
"""

# Minimal generic English stop-words; intentionally preserves polarity/negation
# tokens ("not", "no", "never", "always") so constraint queries stay accurate.
DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "after",
        "against",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "during",
        "each",
        "for",
        "from",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "more",
        "most",
        "my",
        "of",
        "on",
        "or",
        "our",
        "out",
        "over",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_FTS5_AVAILABLE: bool | None = None


def fts5_available() -> bool:
    """Return True if the linked SQLite library supports FTS5 virtual tables."""
    global _FTS5_AVAILABLE
    if _FTS5_AVAILABLE is None:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(":memory:")
            conn.execute("CREATE VIRTUAL TABLE _fts5_probe USING fts5(content)")
            _FTS5_AVAILABLE = True
        except sqlite3.OperationalError:
            _FTS5_AVAILABLE = False
        finally:
            if conn is not None:
                conn.close()
    return _FTS5_AVAILABLE


def _tokenize(text: str, stopwords: frozenset[str]) -> tuple[str, ...]:
    raw = tuple(_TOKEN_RE.findall(text.casefold()))
    if not raw:
        return ()
    filtered = tuple(tok for tok in raw if tok not in stopwords)
    return filtered if filtered else raw


def _keyword_text(record: MemoryRecord) -> str:
    """Indexed keyword text for *record* (empty when it has none or invalid ones)."""
    return " ".join(recall_keywords_of(record.metadata))


def _calibrated_scores(magnitudes: list[float], top_score: float) -> list[float]:
    """Scale BM25 magnitudes linearly below the top match.

    ``m / (m + 1)`` saturates: two strong matches with magnitudes 8 and 16 map
    to 0.89 and 0.94, so BM25's ranking signal nearly vanishes once it is
    fused with the other channels.  The top match keeps its calibrated score
    (abstention thresholds see the same value as before); every other match
    gets ``top_score * m / m_top``, which preserves BM25's relative distances.
    """
    top_magnitude = magnitudes[0] if magnitudes else 0.0
    if top_magnitude <= 0.0:
        return [top_score for _ in magnitudes]
    return [top_score * (magnitude / top_magnitude) for magnitude in magnitudes]


def _normalize_bm25(positive_bm25: float) -> float:
    """Map a non-negative BM25 magnitude monotonically into ``[0.0, 1.0)``."""
    if positive_bm25 <= 0.0:
        return 0.0
    return positive_bm25 / (positive_bm25 + 1.0)


@dataclass(frozen=True, slots=True)
class FTSMatch:
    """One ranked match returned by :class:`ScopedFTSIndex`."""

    memory_id: str
    bm25_raw: float
    score: float
    rank: int

    def __post_init__(self) -> None:
        if not self.memory_id:
            raise ValueError("memory_id must be non-empty")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be between 0 and 1")
        if self.rank < 1:
            raise ValueError("rank must be >= 1")


class ScopedFTSIndex:
    """Rebuildable, exact-scope SQLite FTS5 BM25 index (with BM25 fallback).

    Parameters
    ----------
    scope:
        Mandatory :class:`MemoryScope`.  Every indexed record and every query
        must match this exact scope; foreign scopes raise
        :class:`ExactScopeError`.
    db_path:
        SQLite path for the ephemeral projection (defaults to ``":memory:"``).
    use_fts5:
        ``None`` (default) auto-detects SQLite FTS5 support; ``False`` forces
        the pure-Python Okapi BM25 fallback; ``True`` uses FTS5 if available
        and falls back cleanly if unavailable.
    stopwords:
        Optional custom stop-word set (defaults to :data:`DEFAULT_STOPWORDS`).
    """

    def __init__(
        self,
        scope: MemoryScope,
        *,
        db_path: str | Path = ":memory:",
        use_fts5: bool | None = None,
        stopwords: frozenset[str] | None = None,
    ) -> None:
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        self._scope = scope
        self._stopwords = DEFAULT_STOPWORDS if stopwords is None else stopwords
        want_fts5 = (
            fts5_available() if use_fts5 is None else (use_fts5 and fts5_available())
        )
        self._use_fts5 = want_fts5
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        # Fallback in-memory corpus: memory_id -> weighted term frequency
        # (content tokens count 1, keyword tokens KEYWORD_COLUMN_WEIGHT).
        self._fallback_docs: dict[str, dict[str, float]] = {}
        self._fallback_lengths: dict[str, float] = {}
        self._doc_count = 0

        if self._use_fts5:
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            try:
                self._init_schema()
            except Exception:
                self.close()
                raise

    @property
    def scope(self) -> MemoryScope:
        return self._scope

    @property
    def backend(self) -> str:
        """Return ``'fts5'`` when using SQLite FTS5 or ``'bm25_fallback'``."""
        return "fts5" if self._use_fts5 else "bm25_fallback"

    @property
    def document_count(self) -> int:
        with self._lock:
            return self._doc_count

    def _require_open_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("ScopedFTSIndex is closed")
        return self._conn

    def _init_schema(self) -> None:
        conn = self._require_open_conn()
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS fts_meta (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    scope_key TEXT NOT NULL
                )
                """)
            meta_row = conn.execute(
                "SELECT scope_key FROM fts_meta WHERE id = 1"
            ).fetchone()
            if meta_row is None:
                conn.execute(
                    "INSERT INTO fts_meta (id, scope_key) VALUES (1, ?)",
                    (self._scope.scope_key,),
                )
            elif str(meta_row[0]) != self._scope.scope_key:
                raise ExactScopeError(
                    "persistent FTS5 index belongs to a different scope"
                )

            conn.execute("""
                CREATE TABLE IF NOT EXISTS fts_docs (
                    memory_id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    fts_rowid INTEGER
                )
                """)
            cols = {
                str(row[1])
                for row in conn.execute("PRAGMA table_info(fts_docs)").fetchall()
            }
            if "fts_rowid" not in cols:
                conn.execute("ALTER TABLE fts_docs ADD COLUMN fts_rowid INTEGER")

            existing = conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'fts_memories'"
            ).fetchone()
            legacy_layout = existing is not None and "keywords" not in str(existing[0])
            if legacy_layout:
                self._migrate_keyword_column(conn)
            else:
                conn.execute(_CREATE_FTS_MEMORIES)
            count_row = conn.execute("SELECT COUNT(*) FROM fts_docs").fetchone()
            self._doc_count = int(count_row[0]) if count_row is not None else 0

    @staticmethod
    def _migrate_keyword_column(conn: sqlite3.Connection) -> None:
        """Recreate a pre-keyword ``fts_memories`` and re-index it, atomically.

        Runs in one explicit transaction (SQLite DDL is transactional), so a
        crash leaves either the old layout, which is migrated again on the next
        open, or the complete new one; never an empty index with stale rowids.
        Keywords return on the owner's next ``rebuild()``/``upsert()``.
        """
        if conn.in_transaction:
            conn.commit()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DROP TABLE fts_memories")
            conn.execute(_CREATE_FTS_MEMORIES)
            for memory_id, content in conn.execute(
                "SELECT memory_id, content FROM fts_docs ORDER BY memory_id"
            ).fetchall():
                cur = conn.execute(
                    "INSERT INTO fts_memories (memory_id, content, keywords) "
                    "VALUES (?, ?, '')",
                    (memory_id, content),
                )
                conn.execute(
                    "UPDATE fts_docs SET fts_rowid = ? WHERE memory_id = ?",
                    (cur.lastrowid, memory_id),
                )
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise

    def _check_scope(self, scope: MemoryScope) -> None:
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        if scope != self._scope:
            raise ExactScopeError("scope does not match the ScopedFTSIndex scope")

    def _check_record(self, record: MemoryRecord) -> None:
        if not isinstance(record, MemoryRecord):
            raise TypeError("record must be a MemoryRecord")
        if record.scope != self._scope:
            raise ExactScopeError(
                "record scope does not match the ScopedFTSIndex scope"
            )

    def rebuild(
        self, records: Iterable[MemoryRecord], *, historical: bool = False
    ) -> int:
        """Replace all indexed entries from canonical exact-scope *records*.

        Duplicate record IDs are deduplicated deterministically by keeping the
        latest record for each ID.
        """
        validated: list[MemoryRecord] = []
        for record in records:
            self._check_record(record)
            validated.append(record)
        deduped = dedupe_latest_revisions(validated)
        materialized = tuple(
            r for r in deduped.values() if is_retrievable(r, historical=historical)
        )

        with self._lock:
            if self._use_fts5:
                conn = self._require_open_conn()
                with conn:
                    conn.execute("DELETE FROM fts_docs")
                    conn.execute("DELETE FROM fts_memories")
                    doc_rows: list[tuple[str, str, int | None]] = []
                    for record in materialized:
                        cur = conn.execute(
                            "INSERT INTO fts_memories (memory_id, content, keywords) "
                            "VALUES (?, ?, ?)",
                            (record.id, record.content, _keyword_text(record)),
                        )
                        doc_rows.append((record.id, record.content, cur.lastrowid))
                    conn.executemany(
                        "INSERT INTO fts_docs (memory_id, content, fts_rowid) VALUES (?, ?, ?)",
                        doc_rows,
                    )
            else:
                self._fallback_docs.clear()
                self._fallback_lengths.clear()
                for record in materialized:
                    self._index_fallback(record)

            self._doc_count = len(materialized)
            return self._doc_count

    def upsert(self, record: MemoryRecord, *, historical: bool = False) -> None:
        """Insert or replace one canonical record in the index."""
        self._check_record(record)
        if not is_retrievable(record, historical=historical):
            self.delete(record.id)
            return
        with self._lock:
            if self._use_fts5:
                conn = self._require_open_conn()
                existed = False
                with conn:
                    existing_row = conn.execute(
                        "SELECT fts_rowid FROM fts_docs WHERE memory_id = ?",
                        (record.id,),
                    ).fetchone()
                    existed = existing_row is not None
                    if existed:
                        old_rowid = existing_row[0]
                        if old_rowid is not None:
                            conn.execute(
                                "DELETE FROM fts_memories WHERE rowid = ?",
                                (int(old_rowid),),
                            )
                        else:
                            conn.execute(
                                "DELETE FROM fts_memories WHERE memory_id = ?",
                                (record.id,),
                            )
                    cur = conn.execute(
                        "INSERT INTO fts_memories (memory_id, content, keywords) "
                        "VALUES (?, ?, ?)",
                        (record.id, record.content, _keyword_text(record)),
                    )
                    conn.execute(
                        "INSERT OR REPLACE INTO fts_docs (memory_id, content, fts_rowid) VALUES (?, ?, ?)",
                        (record.id, record.content, cur.lastrowid),
                    )
                if not existed:
                    self._doc_count += 1
            else:
                if record.id not in self._fallback_docs:
                    self._doc_count += 1
                self._index_fallback(record)

    def _index_fallback(self, record: MemoryRecord) -> None:
        """Index content tokens at weight 1 and keyword tokens at the keyword weight."""
        content_tokens = _tokenize(record.content, self._stopwords)
        weights: dict[str, float] = {
            token: float(count) for token, count in Counter(content_tokens).items()
        }
        length = float(len(content_tokens))
        keyword_text = _keyword_text(record)
        if keyword_text:
            keyword_tokens = _tokenize(keyword_text, self._stopwords)
            for token in keyword_tokens:
                weights[token] = weights.get(token, 0.0) + KEYWORD_COLUMN_WEIGHT
            length += KEYWORD_COLUMN_WEIGHT * len(keyword_tokens)
        self._fallback_docs[record.id] = weights
        self._fallback_lengths[record.id] = length

    def delete(self, memory_id: str) -> None:
        """Remove a memory ID from the projection if present."""
        if not isinstance(memory_id, str) or not memory_id:
            raise ValueError("memory_id must be a non-empty string")
        with self._lock:
            if self._use_fts5:
                conn = self._require_open_conn()
                deleted = False
                with conn:
                    existing_row = conn.execute(
                        "SELECT fts_rowid FROM fts_docs WHERE memory_id = ?",
                        (memory_id,),
                    ).fetchone()
                    if existing_row is not None:
                        conn.execute(
                            "DELETE FROM fts_docs WHERE memory_id = ?", (memory_id,)
                        )
                        old_rowid = existing_row[0]
                        if old_rowid is not None:
                            conn.execute(
                                "DELETE FROM fts_memories WHERE rowid = ?",
                                (int(old_rowid),),
                            )
                        else:
                            conn.execute(
                                "DELETE FROM fts_memories WHERE memory_id = ?",
                                (memory_id,),
                            )
                        deleted = True
                if deleted:
                    self._doc_count = max(0, self._doc_count - 1)
            else:
                if memory_id in self._fallback_docs:
                    del self._fallback_docs[memory_id]
                    del self._fallback_lengths[memory_id]
                    self._doc_count = max(0, self._doc_count - 1)

    def search(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 20,
    ) -> tuple[FTSMatch, ...]:
        """Return up to *limit* BM25-ranked matches for *query* in *scope*."""
        self._check_scope(scope)
        if not isinstance(query, str) or not query.strip():
            return ()
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")

        query_tokens = _tokenize(query, self._stopwords)
        if not query_tokens:
            return ()

        with self._lock:
            if self._doc_count == 0:
                return ()
            if self._use_fts5:
                return self._search_fts5(query_tokens, limit)
            return self._search_fallback(query_tokens, limit)

    def _search_fts5(
        self, query_tokens: tuple[str, ...], limit: int
    ) -> tuple[FTSMatch, ...]:
        conn = self._require_open_conn()
        # Quote every token so FTS5 operators / punctuation never break syntax,
        # and bound unique query terms to prevent query-explosion DoS.
        unique_terms = list(dict.fromkeys(query_tokens))[:_MAX_QUERY_TERMS]
        fts_expr = " OR ".join(
            f'"{term.replace(chr(34), chr(34) * 2)}"' for term in unique_terms
        )
        rows = conn.execute(
            """
            SELECT memory_id, bm25(fts_memories, 0.0, 1.0, ?) AS rank_score
            FROM fts_memories
            WHERE fts_memories MATCH ?
            ORDER BY rank_score ASC, memory_id ASC
            LIMIT ?
            """,
            (KEYWORD_COLUMN_WEIGHT, fts_expr, limit),
        ).fetchall()

        matches: list[FTSMatch] = []
        n_terms = max(1, len(unique_terms))
        for idx, (memory_id, raw_bm25) in enumerate(rows, start=1):
            # SQLite FTS5 bm25() returns negative values (more negative = better).
            # When df >= N/2 (or in a 1-document corpus), FTS5 clamps IDF to ~1e-6
            # so raw magnitudes collapse near zero. Scale collapsed magnitudes by
            # the estimated matched-term fraction onto a consistent positive floor
            # so common domain terms do not vanish to ~1e-6 while weak partial
            # overlaps on long multi-term queries are not artificially inflated.
            magnitude = max(0.0, -float(raw_bm25))
            if magnitude < _FTS5_COLLAPSED_THRESHOLD:
                if magnitude > 0.0:
                    est_ratio = min(1.0, magnitude / (1e-6 * n_terms))
                else:
                    est_ratio = 1.0 / n_terms
                norm = max(
                    _normalize_bm25(magnitude),
                    _FTS5_COLLAPSED_FLOOR * (est_ratio**3),
                )
            else:
                norm = _normalize_bm25(magnitude)
            matches.append(
                FTSMatch(
                    memory_id=str(memory_id),
                    bm25_raw=float(raw_bm25),
                    score=norm,
                    rank=idx,
                )
            )
        if matches and -matches[0].bm25_raw >= _FTS5_COLLAPSED_THRESHOLD:
            # Collapsed-IDF scoring (every match below the threshold) keeps its
            # floor logic; otherwise rank by calibrated linear BM25.
            magnitudes = [max(0.0, -match.bm25_raw) for match in matches]
            scaled = _calibrated_scores(magnitudes, matches[0].score)
            matches = [
                replace(match, score=score) for match, score in zip(matches, scaled)
            ]
        return tuple(matches)

    def _search_fallback(
        self, query_tokens: tuple[str, ...], limit: int
    ) -> tuple[FTSMatch, ...]:
        """Pure-Python Okapi BM25 (k1=1.5, b=0.75) fallback."""
        k1 = 1.5
        b = 0.75
        n_docs = len(self._fallback_docs)
        if n_docs == 0:
            return ()
        avg_dl = sum(self._fallback_lengths.values()) / n_docs
        if avg_dl <= 0.0:
            return ()

        unique_terms = tuple(dict.fromkeys(query_tokens))[:_MAX_QUERY_TERMS]
        df: dict[str, int] = {
            term: sum(
                1 for counts in self._fallback_docs.values() if counts.get(term, 0) > 0
            )
            for term in unique_terms
        }

        scored: list[tuple[float, str]] = []
        for memory_id, counts in self._fallback_docs.items():
            dl = self._fallback_lengths[memory_id]
            bm25_val = 0.0
            matched_any = False
            for term in unique_terms:
                tf = counts.get(term, 0)
                if tf <= 0:
                    continue
                matched_any = True
                # Standard Robertson-Sparck Jones IDF with +1 smoothing so
                # single-document and universal terms stay strictly positive.
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
                bm25_val += idf * (tf * (k1 + 1.0)) / denom
            if matched_any:
                scored.append((bm25_val, memory_id))

        scored.sort(key=lambda item: (-item[0], item[1]))
        top_hits = scored[:limit]
        scaled = _calibrated_scores(
            [bm25_val for bm25_val, _ in top_hits],
            _normalize_bm25(top_hits[0][0]) if top_hits else 0.0,
        )
        return tuple(
            FTSMatch(
                memory_id=memory_id,
                bm25_raw=-bm25_val,
                score=score,
                rank=idx,
            )
            for idx, ((bm25_val, memory_id), score) in enumerate(
                zip(top_hits, scaled), start=1
            )
        )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> ScopedFTSIndex:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
