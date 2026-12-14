"""Point-addressable FTS rows: deletes must not scan the whole FTS index."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from mnemocore.agent_memory import AgentMemory, MemoryScope, fts_rows
from mnemocore.agent_memory.fts_rows import fts_rowid_for

_SCOPE = MemoryScope(user_id="alice", agent_id="planner", project_id="fts")


def _fts_rows(db_path, memory_id: str) -> list[int]:
    with closing(sqlite3.connect(db_path)) as conn:
        return [
            int(row[0])
            for row in conn.execute(
                "SELECT rowid FROM memory_fts WHERE memory_id = ?", (memory_id,)
            )
        ]


def test_delete_uses_rowid_lookup_not_scan() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute(
            "CREATE VIRTUAL TABLE memory_fts USING fts5("
            "memory_id UNINDEXED, content, tokenize='unicode61')"
        )
        plan = conn.execute(
            "EXPLAIN QUERY PLAN DELETE FROM memory_fts WHERE rowid = ? AND memory_id = ?",
            (fts_rowid_for("m1"), "m1"),
        ).fetchall()
    assert any("INDEX 0:=" in str(row[-1]) for row in plan), plan


def test_rowid_is_deterministic_and_in_reserved_range() -> None:
    rowid = fts_rowid_for("abc")
    assert rowid == fts_rowid_for("abc")
    assert rowid != fts_rowid_for("abd")
    assert (1 << 61) <= rowid < (1 << 62)


@pytest.mark.asyncio
async def test_new_rows_use_derived_rowid_and_forget_removes_them(tmp_path) -> None:
    db_path = tmp_path / "fts.db"
    async with await AgentMemory.open(db_path, scope=_SCOPE) as memory:
        record = await memory.remember("Rotate the staging certificate")
        assert _fts_rows(db_path, record.id) == [fts_rowid_for(record.id)]

        await memory.forget(record.id, reason="done")
        assert _fts_rows(db_path, record.id) == []
        assert await memory.recall("certificate") == []


@pytest.mark.asyncio
async def test_legacy_auto_rowid_rows_are_still_deleted(tmp_path) -> None:
    db_path = tmp_path / "legacy.db"
    async with await AgentMemory.open(db_path, scope=_SCOPE) as memory:
        record = await memory.remember("Legacy indexed note about kafka")

    # Simulate a row written by an older release: auto-assigned rowid.
    with closing(sqlite3.connect(db_path)) as conn:
        content = conn.execute(
            "SELECT content FROM memory_fts WHERE memory_id = ?", (record.id,)
        ).fetchone()[0]
        conn.execute("DELETE FROM memory_fts WHERE memory_id = ?", (record.id,))
        conn.execute(
            "INSERT INTO memory_fts (rowid, memory_id, content) VALUES (7, ?, ?)",
            (record.id, content),
        )
        conn.commit()

    async with await AgentMemory.open(db_path, scope=_SCOPE) as memory:
        assert [hit.memory.id for hit in await memory.recall("kafka")] == [record.id]
        await memory.forget(record.id, reason="obsolete")
        assert _fts_rows(db_path, record.id) == []
        assert await memory.recall("kafka") == []


@pytest.mark.asyncio
async def test_rowid_collision_falls_back_without_losing_rows(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(fts_rows, "fts_rowid_for", lambda _memory_id: 1 << 61)
    db_path = tmp_path / "collide.db"
    async with await AgentMemory.open(db_path, scope=_SCOPE) as memory:
        first = await memory.remember("alpha zebra note")
        second = await memory.remember("beta zebra note")
        hits = {hit.memory.id for hit in await memory.recall("zebra")}
        assert hits == {first.id, second.id}

        await memory.forget(second.id, reason="cleanup")
        assert [hit.memory.id for hit in await memory.recall("zebra")] == [first.id]
        await memory.forget(first.id, reason="cleanup")
        assert await memory.recall("zebra") == []


@pytest.mark.asyncio
async def test_quarantine_restore_round_trip_keeps_one_fts_row(tmp_path) -> None:
    db_path = tmp_path / "quarantine.db"
    async with await AgentMemory.open(db_path, scope=_SCOPE) as memory:
        record = await memory.remember("Quarantine candidate about grafana")
        await memory.quarantine(record.id, reason="suspicious")
        assert _fts_rows(db_path, record.id) == []
        await memory.restore(record.id, reason="verified")
        assert _fts_rows(db_path, record.id) == [fts_rowid_for(record.id)]
        assert [hit.memory.id for hit in await memory.recall("grafana")] == [record.id]
