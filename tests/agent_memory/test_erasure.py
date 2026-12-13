import hashlib
import sqlite3
from contextlib import closing
from datetime import datetime

import pytest

from mnemocore.agent_memory import (
    ErasureReceipt,
    MemoryConflictError,
    MemoryKind,
    MemoryNotFoundError,
    MemoryScope,
)
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore


@pytest.mark.asyncio
async def test_erase_physically_removes_exact_memory_and_preserves_other_scopes(
    tmp_path,
):
    path = tmp_path / "memory.db"
    local = MemoryScope(user_id="local", agent_id="codex")
    foreign = MemoryScope(user_id="foreign", agent_id="codex")
    store = await SQLiteMemoryStore.open(path)
    removed = await store.remember(local, "secret phrase unique-erasure-token")
    retained = await store.remember(foreign, "retained phrase")
    before_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    receipt = await store.erase(local, [removed.id])
    after_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    assert receipt.memory_ids == (removed.id,)
    assert receipt.scope_key == local.scope_key
    assert receipt.erased_count == 1
    assert receipt.retained_count == 0
    assert isinstance(receipt.erased_at, datetime)
    assert receipt.erased_at.tzinfo is not None
    assert receipt.source_sha256 == before_sha256
    assert receipt.replacement_sha256 == after_sha256
    assert receipt.source_sha256 != receipt.replacement_sha256
    assert not hasattr(receipt, "content")
    with pytest.raises(MemoryNotFoundError):
        await store.get(local, removed.id, include_forgotten=True)
    assert (await store.get(foreign, retained.id)).content == "retained phrase"
    await store.close()

    raw = path.read_bytes()
    assert b"unique-erasure-token" not in raw
    with closing(sqlite3.connect(path)) as connection:
        assert (
            connection.execute(
                "SELECT count(*) FROM memory_events WHERE memory_id = ?", (removed.id,)
            ).fetchone()[0]
            == 0
        )
        assert (
            connection.execute(
                "SELECT count(*) FROM memory_fts WHERE memory_id = ?", (removed.id,)
            ).fetchone()[0]
            == 0
        )
    reopened = await SQLiteMemoryStore.open(path)
    assert (await reopened.get(foreign, retained.id)).content == "retained phrase"
    await reopened.close()


@pytest.mark.asyncio
async def test_erase_rejects_foreign_owned_id_without_changing_database(tmp_path):
    path = tmp_path / "memory.db"
    local = MemoryScope(user_id="local", agent_id="codex")
    foreign = MemoryScope(user_id="foreign", agent_id="codex")
    store = await SQLiteMemoryStore.open(path)
    record = await store.remember(foreign, "must remain")

    with pytest.raises(MemoryNotFoundError):
        await store.erase(local, [record.id])

    assert (await store.get(foreign, record.id)).content == "must remain"
    await store.close()


@pytest.mark.asyncio
async def test_erase_rejects_partial_supersession_component_unless_cascaded(tmp_path):
    path = tmp_path / "memory.db"
    scope = MemoryScope(user_id="local", agent_id="codex")
    store = await SQLiteMemoryStore.open(path)
    source = await store.remember(scope, "old fact", kind=MemoryKind.FACT)
    replacement = await store.supersede(
        scope, source.id, "new fact", effective_at="2026-07-13T10:00:00Z"
    )

    with pytest.raises(MemoryConflictError, match="component"):
        await store.erase(scope, [source.id])

    receipt = await store.erase(scope, [source.id], cascade=True)
    assert set(receipt.memory_ids) == {source.id, replacement.id}
    assert receipt.erased_count == 2
    assert receipt.retained_count == 0
    assert isinstance(receipt.erased_at, datetime)
    assert receipt.source_sha256 is not None
    assert receipt.replacement_sha256 is not None
    assert receipt.source_sha256 != receipt.replacement_sha256
    await store.close()


@pytest.mark.asyncio
async def test_erase_removes_all_rows_depending_on_erased_event(tmp_path):
    path = tmp_path / "memory.db"
    scope = MemoryScope(user_id="local", agent_id="codex")
    store = await SQLiteMemoryStore.open(path)
    erased = await store.remember(scope, "erase event owner")
    retained_a = await store.remember(scope, "retained a")
    retained_b = await store.remember(scope, "retained b")
    await store.close()

    with closing(sqlite3.connect(path)) as connection:
        erased_event = connection.execute(
            "SELECT id FROM memory_events WHERE memory_id = ?", (erased.id,)
        ).fetchone()[0]
        connection.execute(
            """
            INSERT INTO memory_relations (
                id, scope_key, source_id, target_id, relation_type,
                confidence, event_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "dependent-relation",
                scope.scope_key,
                retained_a.id,
                retained_b.id,
                "related",
                1.0,
                erased_event,
                "2026-07-13T10:00:00.000000Z",
            ),
        )
        connection.commit()

    store = await SQLiteMemoryStore.open(path)
    await store.erase(scope, [erased.id])
    await store.close()

    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert (
            connection.execute(
                "SELECT count(*) FROM memory_relations WHERE id = 'dependent-relation'"
            ).fetchone()[0]
            == 0
        )


@pytest.mark.asyncio
async def test_erase_receipt_tracks_scope_local_retained_count_only(tmp_path):
    path = tmp_path / "memory.db"
    local = MemoryScope(user_id="local", agent_id="codex")
    foreign = MemoryScope(user_id="foreign", agent_id="codex")
    store = await SQLiteMemoryStore.open(path)
    drop_me = await store.remember(local, "drop local canary-secret-99")
    keep_me = await store.remember(local, "keep local record")
    await store.remember(foreign, "foreign record one")
    await store.remember(foreign, "foreign record two")
    before_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    receipt = await store.erase(local, [drop_me.id])
    after_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    assert receipt.memory_ids == (drop_me.id,)
    assert receipt.erased_count == 1
    assert receipt.retained_count == 1
    assert isinstance(receipt.erased_at, datetime)
    assert receipt.source_sha256 == before_sha256
    assert receipt.replacement_sha256 == after_sha256
    assert (await store.get(local, keep_me.id)).content == "keep local record"
    await store.close()


def test_erasure_receipt_v2_defaults_remain_backward_compatible():
    receipt = ErasureReceipt(scope_key="tenant:u:a", memory_ids=("m1",))

    assert receipt.scope_key == "tenant:u:a"
    assert receipt.memory_ids == ("m1",)
    assert receipt.erased_count == 0
    assert receipt.retained_count == 0
    assert receipt.erased_at is None
    assert receipt.source_sha256 is None
    assert receipt.replacement_sha256 is None
