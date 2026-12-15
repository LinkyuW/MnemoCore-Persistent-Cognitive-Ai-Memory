"""Tests for the shared ``write_tx`` transaction helper."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory.tx import write_tx


class _CustomError(Exception):
    pass


def _open(
    path: Path, *, isolation_level: str | None, **kwargs: Any
) -> sqlite3.Connection:
    conn = sqlite3.connect(path, isolation_level=isolation_level, **kwargs)
    conn.execute("CREATE TABLE IF NOT EXISTS items (name TEXT PRIMARY KEY)")
    conn.commit()
    return conn


def _path(conn: sqlite3.Connection) -> Path:
    return Path(conn.execute("PRAGMA database_list").fetchone()[2])


def _names(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as other:
        return [row[0] for row in other.execute("SELECT name FROM items ORDER BY name")]


@pytest.fixture(params=[None, ""], ids=["autocommit", "legacy-isolation"])
def conn(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    path = tmp_path / "tx.db"
    connection = _open(path, isolation_level=request.param)
    try:
        yield connection
    finally:
        connection.close()


def test_commits_on_success(conn: sqlite3.Connection) -> None:
    with write_tx(conn):
        assert conn.in_transaction
        conn.execute("INSERT INTO items VALUES ('a')")

    assert not conn.in_transaction
    assert _names(_path(conn)) == ["a"]


def test_rolls_back_on_exception_and_preserves_type(conn: sqlite3.Connection) -> None:
    with pytest.raises(_CustomError, match="boom"):
        with write_tx(conn):
            conn.execute("INSERT INTO items VALUES ('a')")
            raise _CustomError("boom")

    assert not conn.in_transaction
    assert _names(_path(conn)) == []


def test_rolls_back_on_base_exception(conn: sqlite3.Connection) -> None:
    with pytest.raises(KeyboardInterrupt):
        with write_tx(conn):
            conn.execute("INSERT INTO items VALUES ('a')")
            raise KeyboardInterrupt

    assert not conn.in_transaction
    assert _names(_path(conn)) == []


def test_sqlite_error_type_is_preserved(conn: sqlite3.Connection) -> None:
    conn.execute("INSERT INTO items VALUES ('a')")
    conn.commit()
    with pytest.raises(sqlite3.IntegrityError):
        with write_tx(conn):
            conn.execute("INSERT INTO items VALUES ('b')")
            conn.execute("INSERT INTO items VALUES ('a')")

    assert _names(_path(conn)) == ["a"]


def test_idle_connection_takes_the_write_lock_immediately(tmp_path: Path) -> None:
    path = tmp_path / "lock.db"
    writer = _open(path, isolation_level=None)
    contender = _open(path, isolation_level=None, timeout=0.05)
    try:
        with write_tx(writer):
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                contender.execute("BEGIN IMMEDIATE")
        contender.execute("BEGIN IMMEDIATE")
        contender.execute("ROLLBACK")
    finally:
        writer.close()
        contender.close()


def test_nested_savepoint_rollback_leaves_outer_transaction_intact(
    conn: sqlite3.Connection,
) -> None:
    with write_tx(conn):
        conn.execute("INSERT INTO items VALUES ('outer-before')")
        with pytest.raises(_CustomError):
            with write_tx(conn, "inner"):
                conn.execute("INSERT INTO items VALUES ('inner')")
                raise _CustomError("inner failed")
        assert conn.in_transaction
        conn.execute("INSERT INTO items VALUES ('outer-after')")

    assert not conn.in_transaction
    assert _names(_path(conn)) == ["outer-after", "outer-before"]


def test_nested_success_commits_only_with_the_outer_transaction(
    conn: sqlite3.Connection,
) -> None:
    with pytest.raises(_CustomError):
        with write_tx(conn):
            with write_tx(conn, "inner"):
                conn.execute("INSERT INTO items VALUES ('inner')")
            assert conn.in_transaction
            assert _names(_path(conn)) == []
            raise _CustomError("outer failed")

    assert not conn.in_transaction
    assert _names(_path(conn)) == []

    with write_tx(conn):
        with write_tx(conn, "inner"):
            conn.execute("INSERT INTO items VALUES ('inner')")
        conn.execute("INSERT INTO items VALUES ('outer')")
    assert _names(_path(conn)) == ["inner", "outer"]


def test_same_savepoint_name_can_be_nested(conn: sqlite3.Connection) -> None:
    with write_tx(conn, "sp"):
        with pytest.raises(_CustomError):
            with write_tx(conn, "sp"):
                conn.execute("INSERT INTO items VALUES ('a')")
                with write_tx(conn, "sp"):
                    conn.execute("INSERT INTO items VALUES ('b')")
                raise _CustomError
        conn.execute("INSERT INTO items VALUES ('c')")

    assert _names(_path(conn)) == ["c"]


def test_caller_owned_transaction_is_not_committed_by_helper(
    conn: sqlite3.Connection,
) -> None:
    conn.execute("BEGIN IMMEDIATE")
    with write_tx(conn):
        conn.execute("INSERT INTO items VALUES ('a')")

    assert conn.in_transaction
    assert _names(_path(conn)) == []
    conn.rollback()
    assert _names(_path(conn)) == []


def test_return_inside_block_commits(conn: sqlite3.Connection) -> None:
    def write() -> str:
        with write_tx(conn):
            conn.execute("INSERT INTO items VALUES ('a')")
            return "done"

    assert write() == "done"
    assert not conn.in_transaction
    assert _names(_path(conn)) == ["a"]


def test_failed_commit_rolls_back_and_reraises(tmp_path: Path) -> None:
    class _FailingCommit(sqlite3.Connection):
        def commit(self) -> None:
            raise sqlite3.OperationalError("simulated commit failure")

    path = tmp_path / "commit-fail.db"
    connection = sqlite3.connect(path, isolation_level=None, factory=_FailingCommit)
    try:
        connection.execute("CREATE TABLE items (name TEXT PRIMARY KEY)")
        with pytest.raises(sqlite3.OperationalError, match="simulated commit failure"):
            with write_tx(connection):
                connection.execute("INSERT INTO items VALUES ('a')")
        assert not connection.in_transaction
    finally:
        connection.close()
    assert _names(path) == []


@pytest.mark.parametrize("bad_name", ["", "1abc", "a b", "a;DROP TABLE items", "x-y"])
def test_invalid_savepoint_name_is_rejected_before_any_sql(
    conn: sqlite3.Connection, bad_name: str
) -> None:
    with pytest.raises(ValueError, match="savepoint name"):
        with write_tx(conn, bad_name):
            pytest.fail("body must not run")  # pragma: no cover

    assert not conn.in_transaction


def test_allow_nested_false_refuses_to_join_an_open_transaction(
    conn: sqlite3.Connection,
) -> None:
    with write_tx(conn):
        conn.execute("INSERT INTO items VALUES ('outer')")
        with pytest.raises(sqlite3.OperationalError, match="within a transaction"):
            with write_tx(conn, allow_nested=False):
                conn.execute("INSERT INTO items VALUES ('inner')")
    assert _names(_path(conn)) == ["outer"]


def test_nested_failure_after_sqlite_aborted_outer_keeps_original_error(
    conn: sqlite3.Connection,
) -> None:
    conn.execute("INSERT INTO items VALUES ('dup')")
    if conn.in_transaction:
        conn.commit()
    with pytest.raises(sqlite3.IntegrityError):
        with write_tx(conn):
            with write_tx(conn):
                conn.execute("INSERT OR ROLLBACK INTO items VALUES ('dup')")
    assert not conn.in_transaction


def test_nested_write_tx_reports_a_transaction_lost_inside_the_block(
    tmp_path: Path,
) -> None:
    """A handled SQLite abort inside a nested block must not look like success.

    ``INSERT OR ROLLBACK`` on a conflict aborts the *whole* outer transaction,
    discarding earlier writes.  If the block swallows that error and
    ``write_tx`` returned normally, later statements would autocommit outside
    any transaction and the caller would never learn that data was lost.
    """
    path = tmp_path / "abort.db"
    conn = _open(path, isolation_level=None)
    try:
        conn.execute("INSERT INTO items (name) VALUES ('dup')")
        with pytest.raises(sqlite3.OperationalError, match="aborted"):
            with write_tx(conn):
                conn.execute("INSERT INTO items (name) VALUES ('fresh')")
                with write_tx(conn, "inner"):
                    with pytest.raises(sqlite3.IntegrityError):
                        conn.execute(
                            "INSERT OR ROLLBACK INTO items (name) VALUES ('dup')"
                        )
                conn.execute("INSERT INTO items (name) VALUES ('after')")
        assert not conn.in_transaction
    finally:
        conn.close()

    # Nothing after the abort was silently autocommitted.
    assert _names(path) == ["dup"]
