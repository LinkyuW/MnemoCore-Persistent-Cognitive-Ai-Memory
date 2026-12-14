"""Rebuildable exact-scope SQLite FTS5 BM25 index with pure-Python fallback.

All state stored in this index is an ephemeral projection derived solely from
canonical ``AgentMemory`` records and can be rebuilt deterministically at any
time.  When the host SQLite build does not include the FTS5 extension (or when
``use_fts5=False`` is requested), the index transparently falls back to an
in-memory Okapi BM25 scorer with identical exact-scope guarantees.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from mnemocore.agent_memory import MemoryRecord, MemoryScope

from .contracts import ExactScopeError
from .eligibility import is_retrievable

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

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
        self._conn: sqlite3.Connection | None = None
        # Fallback in-memory corpus: memory_id -> token frequency Counter
        self._fallback_docs: dict[str, Counter[str]] = {}
        self._fallback_lengths: dict[str, int] = {}
        self._doc_count = 0

        if self._use_fts5:
            self._conn = sqlite3.connect(str(db_path))
            self._init_schema()

    @property
    def scope(self) -> MemoryScope:
        return self._scope

    @property
    def backend(self) -> str:
        """Return ``'fts5'`` when using SQLite FTS5 or ``'bm25_fallback'``."""
        return "fts5" if self._use_fts5 else "bm25_fallback"

    @property
    def document_count(self) -> int:
        return self._doc_count

    def _init_schema(self) -> None:
        assert self._conn is not None
        with self._conn:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS fts_docs (
                    memory_id TEXT PRIMARY KEY,
                    content TEXT NOT NULL
                )
                """)
            self._conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS fts_memories
                USING fts5(
                    memory_id UNINDEXED,
                    content,
                    tokenize='unicode61'
                )
                """)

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

    def rebuild(self, records: Iterable[MemoryRecord]) -> int:
        """Replace all indexed entries from canonical exact-scope *records*.

        Duplicate record IDs are deduplicated deterministically by keeping the
        latest record for each ID.
        """
        deduped: dict[str, MemoryRecord] = {}
        for record in records:
            self._check_record(record)
            deduped[record.id] = record
        materialized = tuple(r for r in deduped.values() if is_retrievable(r))

        if self._use_fts5:
            assert self._conn is not None
            with self._conn:
                self._conn.execute("DELETE FROM fts_docs")
                self._conn.execute("DELETE FROM fts_memories")
                rows = [(record.id, record.content) for record in materialized]
                self._conn.executemany(
                    "INSERT INTO fts_docs (memory_id, content) VALUES (?, ?)", rows
                )
                self._conn.executemany(
                    "INSERT INTO fts_memories (memory_id, content) VALUES (?, ?)", rows
                )
        else:
            self._fallback_docs.clear()
            self._fallback_lengths.clear()
            for record in materialized:
                tokens = _tokenize(record.content, self._stopwords)
                self._fallback_docs[record.id] = Counter(tokens)
                self._fallback_lengths[record.id] = len(tokens)

        self._doc_count = len(materialized)
        return self._doc_count

    def upsert(self, record: MemoryRecord) -> None:
        """Insert or replace one canonical record in the index."""
        self._check_record(record)
        if not is_retrievable(record):
            self.delete(record.id)
            return
        if self._use_fts5:
            assert self._conn is not None
            with self._conn:
                existed = (
                    self._conn.execute(
                        "SELECT 1 FROM fts_docs WHERE memory_id = ?", (record.id,)
                    ).fetchone()
                    is not None
                )
                if existed:
                    self._conn.execute(
                        "DELETE FROM fts_memories WHERE memory_id = ?", (record.id,)
                    )
                else:
                    self._doc_count += 1
                self._conn.execute(
                    "INSERT OR REPLACE INTO fts_docs (memory_id, content) VALUES (?, ?)",
                    (record.id, record.content),
                )
                self._conn.execute(
                    "INSERT INTO fts_memories (memory_id, content) VALUES (?, ?)",
                    (record.id, record.content),
                )
        else:
            if record.id not in self._fallback_docs:
                self._doc_count += 1
            tokens = _tokenize(record.content, self._stopwords)
            self._fallback_docs[record.id] = Counter(tokens)
            self._fallback_lengths[record.id] = len(tokens)

    def delete(self, memory_id: str) -> None:
        """Remove a memory ID from the projection if present."""
        if not isinstance(memory_id, str) or not memory_id:
            raise ValueError("memory_id must be a non-empty string")
        if self._use_fts5:
            assert self._conn is not None
            with self._conn:
                cur = self._conn.execute(
                    "DELETE FROM fts_docs WHERE memory_id = ?", (memory_id,)
                )
                if cur.rowcount:
                    self._conn.execute(
                        "DELETE FROM fts_memories WHERE memory_id = ?", (memory_id,)
                    )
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
        if self._doc_count == 0:
            return ()

        query_tokens = _tokenize(query, self._stopwords)
        if not query_tokens:
            return ()

        if self._use_fts5:
            return self._search_fts5(query_tokens, limit)
        return self._search_fallback(query_tokens, limit)

    def _search_fts5(
        self, query_tokens: tuple[str, ...], limit: int
    ) -> tuple[FTSMatch, ...]:
        assert self._conn is not None
        # Quote every token so FTS5 operators / punctuation never break syntax.
        unique_terms = list(dict.fromkeys(query_tokens))
        fts_expr = " OR ".join(
            f'"{term.replace(chr(34), chr(34) * 2)}"' for term in unique_terms
        )
        rows = self._conn.execute(
            """
            SELECT memory_id, bm25(fts_memories) AS rank_score
            FROM fts_memories
            WHERE fts_memories MATCH ?
            ORDER BY rank_score ASC, memory_id ASC
            LIMIT ?
            """,
            (fts_expr, limit),
        ).fetchall()

        matches: list[FTSMatch] = []
        for idx, (memory_id, raw_bm25) in enumerate(rows, start=1):
            # SQLite FTS5 bm25() returns negative values (more negative = better).
            # In a 1-document corpus IDF can be ~0, so clamp at a small positive
            # epsilon whenever FTS5 matched at least one query term.
            magnitude = max(0.0, -float(raw_bm25))
            norm = _normalize_bm25(magnitude) if magnitude > 0.0 else 0.25
            matches.append(
                FTSMatch(
                    memory_id=str(memory_id),
                    bm25_raw=float(raw_bm25),
                    score=norm,
                    rank=idx,
                )
            )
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

        unique_terms = tuple(dict.fromkeys(query_tokens))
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
        matches: list[FTSMatch] = []
        for idx, (bm25_val, memory_id) in enumerate(scored[:limit], start=1):
            matches.append(
                FTSMatch(
                    memory_id=memory_id,
                    bm25_raw=-bm25_val,
                    score=_normalize_bm25(bm25_val),
                    rank=idx,
                )
            )
        return tuple(matches)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> ScopedFTSIndex:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
