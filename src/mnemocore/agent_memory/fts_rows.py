"""Point-addressable rows for the ``memory_fts`` FTS5 table.

``memory_fts.memory_id`` is ``UNINDEXED`` and SCHEMA_VERSION 3 is frozen, so a
``DELETE ... WHERE memory_id = ?`` is a full scan of the virtual table. To avoid
that scan without a schema change, new rows are inserted at a rowid derived
deterministically from the memory id, and deletes address that rowid. Point
deletes (an O(log n) rowid lookup) apply only when a derived-rowid row exists;
ids with no FTS row, and legacy rows, fall back to the scan.

Rows written before this scheme (or by older releases) carry ordinary
auto-assigned rowids. Every lookup therefore falls back to the scanning
``memory_id`` predicate when the derived rowid does not hold the row, so legacy
databases stay correct and are re-keyed naturally as rows are rewritten.
"""

from __future__ import annotations

import hashlib
import sqlite3

# Derived rowids live in [2**61, 2**62): far from small legacy auto rowids and
# with headroom below the signed 64-bit maximum.
_FTS_ROWID_FLOOR = 1 << 61


def fts_rowid_for(memory_id: str) -> int:
    """Return the deterministic FTS rowid for *memory_id*."""
    digest = hashlib.sha256(memory_id.encode("utf-8")).digest()
    return _FTS_ROWID_FLOOR | (int.from_bytes(digest[:8], "big") >> 3)


def insert_fts_row(conn: sqlite3.Connection, memory_id: str, content: str) -> None:
    """Index *content* for *memory_id*, at its derived rowid when that is free."""
    try:
        conn.execute(
            "INSERT INTO memory_fts (rowid, memory_id, content) VALUES (?, ?, ?)",
            (fts_rowid_for(memory_id), memory_id, content),
        )
    except sqlite3.IntegrityError:
        # Derived rowid already taken (hash collision, or an auto rowid written
        # by an older release). Fall back to an auto rowid; deletes still find
        # the row through the memory_id fallback.
        conn.execute(
            "INSERT INTO memory_fts (memory_id, content) VALUES (?, ?)",
            (memory_id, content),
        )


def delete_fts_rows(
    conn: sqlite3.Connection,
    memory_id: str,
    *,
    scope_key: str | None = None,
) -> int:
    """Delete the FTS row(s) of *memory_id*; return the number deleted.

    With *scope_key*, nothing is deleted unless *memory_id* belongs to exactly
    that one scope (memory_fts has no scope column, so the gate is explicit).
    """
    if scope_key is not None:
        owner = conn.execute(
            "SELECT COUNT(DISTINCT scope_key), MIN(scope_key) FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
        if owner is None or owner[0] != 1 or owner[1] != scope_key:
            return 0
    deleted = conn.execute(
        "DELETE FROM memory_fts WHERE rowid = ? AND memory_id = ?",
        (fts_rowid_for(memory_id), memory_id),
    ).rowcount
    if deleted:
        return deleted
    # Legacy or collision-displaced row: scanning fallback.
    return conn.execute(
        "DELETE FROM memory_fts WHERE memory_id = ?", (memory_id,)
    ).rowcount


__all__ = ["delete_fts_rows", "fts_rowid_for", "insert_fts_row"]
