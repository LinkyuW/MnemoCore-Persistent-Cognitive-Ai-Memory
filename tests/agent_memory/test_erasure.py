import errno
import hashlib
import os
import sqlite3
import sys
import types
from contextlib import closing
from datetime import datetime

import pytest

from mnemocore.agent_memory import (
    ErasureReceipt,
    MemoryConflictError,
    MemoryKind,
    MemoryNotFoundError,
    MemoryScope,
    StorageError,
)
from mnemocore.agent_memory.blocks import list_blocks, upsert_block
from mnemocore.agent_memory.erasure import (
    _acquire_windows_lock,
    database_operation_lock,
    physically_erase,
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

    with pytest.raises(MemoryConflictError, match="dependent"):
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
async def test_erase_source_requires_cascade_when_derived_exists(tmp_path):
    path = tmp_path / "memory.db"
    scope = MemoryScope(user_id="local", agent_id="codex")
    store = await SQLiteMemoryStore.open(path)
    source = await store.remember(scope, "source text alpha-source-marker")
    derived = await store.remember_derived(
        scope, "summary of alpha-derived-marker", source_memory_ids=[source.id]
    )

    with pytest.raises(MemoryConflictError, match="derived"):
        await store.erase(scope, [source.id])

    receipt = await store.erase(scope, [source.id], cascade=True)
    assert set(receipt.memory_ids) == {source.id, derived.id}
    await store.close()

    raw = path.read_bytes()
    assert b"alpha-source-marker" not in raw
    assert b"alpha-derived-marker" not in raw


@pytest.mark.asyncio
async def test_erase_derived_only_does_not_pull_sources(tmp_path):
    path = tmp_path / "memory.db"
    scope = MemoryScope(user_id="local", agent_id="codex")
    store = await SQLiteMemoryStore.open(path)
    source = await store.remember(scope, "source text beta")
    derived = await store.remember_derived(
        scope, "summary of beta", source_memory_ids=[source.id]
    )

    receipt = await store.erase(scope, [derived.id])

    assert set(receipt.memory_ids) == {derived.id}
    assert (await store.get(scope, source.id)).content == "source text beta"
    await store.close()


@pytest.mark.asyncio
async def test_cascade_erases_derived_of_one_source_and_keeps_other_source(tmp_path):
    path = tmp_path / "memory.db"
    scope = MemoryScope(user_id="local", agent_id="codex")
    store = await SQLiteMemoryStore.open(path)
    a = await store.remember(scope, "source a delta")
    b = await store.remember(scope, "source b delta")
    d = await store.remember_derived(
        scope, "summary of a and b delta", source_memory_ids=[a.id, b.id]
    )

    receipt = await store.erase(scope, [a.id], cascade=True)

    assert set(receipt.memory_ids) == {a.id, d.id}
    assert (await store.get(scope, b.id)).content == "source b delta"
    await store.close()


@pytest.mark.asyncio
async def test_erase_cascades_transitively_through_derived_chain(tmp_path):
    path = tmp_path / "memory.db"
    scope = MemoryScope(user_id="local", agent_id="codex")
    store = await SQLiteMemoryStore.open(path)
    a = await store.remember(scope, "chain root gamma")
    d1 = await store.remember_derived(
        scope, "first summary gamma", source_memory_ids=[a.id]
    )
    d2 = await store.remember_derived(
        scope, "second summary gamma", source_memory_ids=[d1.id]
    )

    receipt = await store.erase(scope, [a.id], cascade=True)

    assert set(receipt.memory_ids) == {a.id, d1.id, d2.id}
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


@pytest.mark.asyncio
async def test_erase_purges_fts5_shadow_table_bytes_across_multi_row_corpus(tmp_path):
    path = tmp_path / "fts-shadow.db"
    scope = MemoryScope(user_id="local", agent_id="codex")
    canary = "canary-fts5-shadow-purge-token-9988"
    store = await SQLiteMemoryStore.open(path)
    retained_ids = []
    for idx in range(20):
        rec = await store.remember(
            scope, f"Retained corpus entry {idx} about release planning"
        )
        retained_ids.append(rec.id)
    erased_rec = await store.remember(scope, f"Sensitive payload {canary} to purge")
    await store.erase(scope, [erased_rec.id])

    hits = await store.recall(scope, "release planning", limit=25)
    assert {hit.memory.id for hit in hits}.issuperset(set(retained_ids[:5]))
    await store.close()

    raw = path.read_bytes()
    assert canary.encode("utf-8") not in raw


@pytest.mark.asyncio
async def test_physically_erase_blocks_flag_removes_scope_blocks_only(tmp_path):
    path = tmp_path / "blocks-erase.db"
    local = MemoryScope(user_id="local", agent_id="codex")
    foreign = MemoryScope(user_id="foreign", agent_id="codex")
    store = await SQLiteMemoryStore.open(path)
    local_rec = await store.remember(local, "local memory")
    foreign_rec = await store.remember(foreign, "foreign memory")
    await store.close()

    block_secret = "canary-pinned-directive-secret-7744"
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        upsert_block(
            conn,
            local,
            "directives",
            f"Keep private: {block_secret}",
            owner_agent_id="codex",
        )
        upsert_block(
            conn,
            foreign,
            "directives",
            "Foreign pinned directive",
            owner_agent_id="codex",
        )

    with database_operation_lock(path):
        physically_erase(
            path,
            local.scope_key,
            [local_rec.id],
            erase_blocks=True,
        )

    raw = path.read_bytes()
    assert block_secret.encode("utf-8") not in raw

    with closing(sqlite3.connect(path)) as conn:
        assert list_blocks(conn, local) == []
        foreign_blocks = list_blocks(conn, foreign)
        assert [b.label for b in foreign_blocks] == ["directives"]
        assert foreign_blocks[0].owner_agent_id == "codex"
        owner_count = conn.execute(
            "SELECT count(*) FROM memory_block_owners WHERE scope_key = ?",
            (local.scope_key,),
        ).fetchone()[0]
        assert owner_count == 0

    reopened = await SQLiteMemoryStore.open(path)
    assert (await reopened.get(foreign, foreign_rec.id)).content == "foreign memory"
    await reopened.close()


def test_windows_lock_retries_transient_edeadlk_and_fails_on_exhaustion(
    tmp_path, monkeypatch
):
    lock_file = tmp_path / "sample.db.lock"
    attempts = {"count": 0}

    def fake_locking_transient(fd, mode, nbytes):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise OSError(errno.EDEADLK, "Resource deadlock avoided")

    fake_msvcrt = types.SimpleNamespace(
        LK_LOCK=1,
        LK_UNLCK=2,
        locking=fake_locking_transient,
    )
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    monkeypatch.setattr("mnemocore.agent_memory.erasure.time.sleep", lambda _s: None)

    with lock_file.open("a+b") as handle:
        handle.write(b"\0")
        handle.flush()
        _acquire_windows_lock(handle)
    assert attempts["count"] == 3

    def fake_locking_always_deadlock(fd, mode, nbytes):
        raise OSError(errno.EDEADLK, "Resource deadlock avoided")

    fake_msvcrt.locking = fake_locking_always_deadlock
    if os.name == "nt":
        with pytest.raises(StorageError, match="Failed to acquire database lock"):
            with database_operation_lock(tmp_path / "sample.db"):
                pass
    else:
        with lock_file.open("r+b") as handle:
            with pytest.raises(OSError) as exc_info:
                _acquire_windows_lock(handle)
            assert exc_info.value.errno == errno.EDEADLK


@pytest.mark.asyncio
async def test_erase_raw_bytes_marker_present_before_absent_after_vacuum(tmp_path):
    """P1-8 pin (incl. the REFUTED FTS5-shadow item): a unique marker is present
    in the raw DB bytes before erase() and absent after erase() + VACUUM —
    FTS5 shadow tables do not leak erased content after the rebuild."""
    path = tmp_path / "raw-bytes-pin.db"
    scope = MemoryScope(user_id="local", agent_id="codex")
    canary = "canaryrawbytespin31337"
    store = await SQLiteMemoryStore.open(path)
    for idx in range(8):
        await store.remember(scope, f"corpus entry {idx} about release planning")
    victim = await store.remember(scope, f"Sensitive note {canary} to erase")
    await store.close()

    raw_before = path.read_bytes()
    assert canary.encode("utf-8") in raw_before

    store = await SQLiteMemoryStore.open(path)
    receipt = await store.erase(scope, [victim.id])
    await store.close()
    assert receipt.erased_count == 1

    raw_after = path.read_bytes()
    assert canary.encode("utf-8") not in raw_after
    assert not os.path.exists(f"{path}-wal")
    assert not os.path.exists(f"{path}-shm")
    with closing(sqlite3.connect(path)) as conn:
        assert (
            conn.execute(
                "SELECT count(*) FROM memory_fts WHERE memory_fts MATCH 'canaryrawbytespin31337'"
            ).fetchone()[0]
            == 0
        )
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert (
            conn.execute(
                "SELECT count(*) FROM memories WHERE scope_key = ? AND content LIKE ?",
                (scope.scope_key, f"%{canary}%"),
            ).fetchone()[0]
            == 0
        )


@pytest.mark.asyncio
async def test_erase_does_not_redact_scope_blocks_by_default_pin(tmp_path):
    """P2-14 pin (documented semantics): per-memory erase() never redacts
    scope-level memory blocks; they survive unless erase_blocks=True."""
    path = tmp_path / "blocks-default-pin.db"
    local = MemoryScope(user_id="local", agent_id="codex")
    store = await SQLiteMemoryStore.open(path)
    rec = await store.remember(local, "erase me canarymemorydefault5150")
    await store.close()

    block_secret = "canaryblocksecret6060"
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        upsert_block(
            conn,
            local,
            "directives",
            f"Private directive {block_secret}",
            owner_agent_id="codex",
        )

    store = await SQLiteMemoryStore.open(path)
    await store.erase(local, [rec.id])
    await store.close()

    with closing(sqlite3.connect(path)) as conn:
        blocks = list_blocks(conn, local)
        assert [b.label for b in blocks] == ["directives"]
        assert block_secret in blocks[0].value

    raw = path.read_bytes()
    assert b"canarymemorydefault5150" not in raw  # memory content erased ...
    assert block_secret.encode("utf-8") in raw  # ... but block is retained by design


class _FakeLockHandle:
    def __init__(self):
        self.seeks = 0

    def seek(self, *args):
        self.seeks += 1
        return 0

    def fileno(self):
        return 0


def test_windows_lock_retries_edeadlk_with_backoff_jitter_then_succeeds(monkeypatch):
    """P2-19: the sidecar lock op failing N times with EDEADLK is retried with
    50 ms-2 s exponential backoff + jitter and eventually succeeds, bounded."""
    import mnemocore.agent_memory.erasure as erasure_module

    attempts = {"count": 0}
    sleeps = []

    def fake_lock_op(fd):
        attempts["count"] += 1
        if attempts["count"] <= 5:
            raise OSError(errno.EDEADLK, "Resource deadlock avoided")

    monkeypatch.setattr(erasure_module, "_msvcrt_lock_byte", fake_lock_op)
    monkeypatch.setattr("mnemocore.agent_memory.erasure.time.sleep", sleeps.append)
    # Deterministic jitter (0) to assert the exact exponential schedule.
    monkeypatch.setattr(
        erasure_module.random, "uniform", lambda a, b: 0.0, raising=True
    )

    erasure_module._acquire_windows_lock(_FakeLockHandle())

    assert attempts["count"] == 6
    assert attempts["count"] <= erasure_module._LOCK_MAX_RETRIES
    assert sleeps == [0.05, 0.1, 0.2, 0.4, 0.8]


def test_windows_lock_backoff_stays_within_50ms_2s_plus_jitter_bounds(monkeypatch):
    import mnemocore.agent_memory.erasure as erasure_module

    attempts = {"count": 0}
    sleeps = []

    def fake_lock_op(fd):
        attempts["count"] += 1
        if attempts["count"] <= 7:
            raise OSError(errno.EDEADLK, "Resource deadlock avoided")

    monkeypatch.setattr(erasure_module, "_msvcrt_lock_byte", fake_lock_op)
    monkeypatch.setattr("mnemocore.agent_memory.erasure.time.sleep", sleeps.append)

    erasure_module._acquire_windows_lock(_FakeLockHandle())

    assert attempts["count"] == 8
    assert len(sleeps) == 7
    for idx, delay in enumerate(sleeps):
        backoff = min(
            erasure_module._LOCK_MAX_BACKOFF_SECONDS,
            erasure_module._LOCK_BASE_BACKOFF_SECONDS * (2**idx),
        )
        # exponential backoff capped at 2 s, plus jitter of up to +50%
        assert (
            backoff <= delay <= backoff * (1.0 + erasure_module._LOCK_JITTER_FRACTION)
        )
    assert erasure_module._LOCK_BASE_BACKOFF_SECONDS == 0.05
    assert erasure_module._LOCK_MAX_BACKOFF_SECONDS == 2.0


def test_windows_lock_exhaustion_raises_after_bounded_attempts(monkeypatch):
    import mnemocore.agent_memory.erasure as erasure_module

    attempts = {"count": 0}

    def always_deadlock(fd):
        attempts["count"] += 1
        raise OSError(errno.EDEADLK, "Resource deadlock avoided")

    monkeypatch.setattr(erasure_module, "_msvcrt_lock_byte", always_deadlock)
    monkeypatch.setattr("mnemocore.agent_memory.erasure.time.sleep", lambda _s: None)

    with pytest.raises(OSError) as exc_info:
        erasure_module._acquire_windows_lock(_FakeLockHandle())
    assert exc_info.value.errno == errno.EDEADLK
    assert attempts["count"] == erasure_module._LOCK_MAX_RETRIES


def test_windows_lock_non_edeadlk_error_surfaces_immediately(monkeypatch):
    import mnemocore.agent_memory.erasure as erasure_module

    attempts = {"count": 0}
    sleeps = []

    def denied(fd):
        attempts["count"] += 1
        raise OSError(errno.EACCES, "permission denied")

    monkeypatch.setattr(erasure_module, "_msvcrt_lock_byte", denied)
    monkeypatch.setattr("mnemocore.agent_memory.erasure.time.sleep", sleeps.append)

    with pytest.raises(OSError) as exc_info:
        erasure_module._acquire_windows_lock(_FakeLockHandle())
    assert exc_info.value.errno == errno.EACCES
    assert attempts["count"] == 1
    assert sleeps == []
