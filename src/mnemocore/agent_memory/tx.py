"""Shared write-transaction helper for agent-memory SQLite connections."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from uuid import uuid4

_DEFAULT_SAVEPOINT_PREFIX = "mnemocore_tx"
_SAVEPOINT_PREFIX_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@contextmanager
def write_tx(
    conn: sqlite3.Connection,
    name: str | None = None,
    *,
    allow_nested: bool = True,
) -> Iterator[None]:
    """Run an atomic write on *conn*, nesting safely inside an open transaction.

    On an idle connection this issues ``BEGIN IMMEDIATE`` (taking the write lock
    up front), commits on success, and rolls back on any exception. When the
    connection is already inside a transaction, the block runs in a uniquely
    suffixed ``SAVEPOINT`` instead: success releases it (the outer transaction
    owner still decides commit or rollback) and failure rolls back to it, leaving
    the outer transaction intact. Exceptions are always re-raised unchanged.

    *name* is a savepoint-name prefix (an SQL identifier) used only in the nested
    case; it is validated because it is interpolated into SQL.

    With ``allow_nested=False`` an already-open transaction is an error, exactly
    like a raw ``BEGIN IMMEDIATE``: top-level store writes must own their
    transaction, so a write can never silently join an outer transaction that a
    caller later rolls back.
    """
    prefix = _DEFAULT_SAVEPOINT_PREFIX if name is None else name
    if not _SAVEPOINT_PREFIX_RE.fullmatch(prefix):
        raise ValueError(f"invalid savepoint name: {prefix!r}")

    if not allow_nested and conn.in_transaction:
        raise sqlite3.OperationalError(
            "cannot start a transaction within a transaction"
        )

    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            conn.commit()
        except BaseException:
            if conn.in_transaction:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
            raise
        return

    savepoint = f"{prefix}_{uuid4().hex[:12]}"
    conn.execute(f"SAVEPOINT {savepoint}")
    try:
        yield
    except BaseException:
        # SQLite may already have aborted the whole transaction (e.g. INSERT OR
        # ROLLBACK, SQLITE_FULL); then the savepoint is gone. Never let cleanup
        # mask the original error.
        if conn.in_transaction:
            try:
                conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                conn.execute(f"RELEASE SAVEPOINT {savepoint}")
            except sqlite3.Error:
                pass
        raise
    # The same abort can happen *without* an exception reaching us (the block
    # handled it itself).  The enclosing transaction, including writes made
    # before this savepoint, is then gone, and anything the caller runs next
    # would autocommit outside it.  Fail closed instead of reporting success.
    if not conn.in_transaction:
        raise sqlite3.OperationalError(
            f"transaction was aborted inside savepoint {savepoint}; "
            "earlier writes of the enclosing transaction were rolled back"
        )
    conn.execute(f"RELEASE SAVEPOINT {savepoint}")
