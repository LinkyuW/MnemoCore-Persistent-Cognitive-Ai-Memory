"""Phase 1 core contract hardening tests (PR-05, PR-07..PR-11, PR-25)."""

from __future__ import annotations

import hashlib
import inspect
import os
import sqlite3
import stat
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    ErasureReceipt,
    MemoryConflictError,
    MemoryKind,
    MemoryNotFoundError,
    MemoryScope,
    MemorySession,
    MemoryStatus,
    MemoryStore,
    StorageError,
    SyncAgentMemory,
    SyncMemorySession,
    ValidationError,
)
from mnemocore.agent_memory import erasure as erasure_mod
from mnemocore.agent_memory import sqlite_recall as sqlite_recall_mod
from mnemocore.agent_memory import sqlite_store as sqlite_store_mod
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore


def _without_self(method):
    signature = inspect.signature(method)
    parameters = tuple(signature.parameters.values())[1:]
    return signature.replace(parameters=parameters)


# ---------------------------------------------------------------------------
# PR-05: Public erase() on AgentMemory / SyncAgentMemory / Sessions / Protocol
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_public_async_erase_removes_active_and_forgotten_canary_bytes(tmp_path):
    db_path = tmp_path / "public-erase.db"
    scope = MemoryScope(user_id="alice", agent_id="ops-bot", project_id="core")
    foreign_scope = MemoryScope(user_id="bob", agent_id="ops-bot", project_id="core")

    async with await AgentMemory.open(db_path, scope=scope) as memory:
        active = await memory.remember("canary-active-erasure-token-111")
        soft = await memory.remember("canary-forgotten-erasure-token-222")
        retained = await memory.remember("keep-local-memory-333")
        await memory.forget(soft.id, reason="no longer needed")

        async with await AgentMemory.open(db_path, scope=foreign_scope) as foreign:
            foreign_record = await foreign.remember("foreign-retained-444")

        before_sha256 = hashlib.sha256(db_path.read_bytes()).hexdigest()
        receipt = await memory.erase([active.id, soft.id])
        after_sha256 = hashlib.sha256(db_path.read_bytes()).hexdigest()

        assert isinstance(receipt, ErasureReceipt)
        assert receipt.scope_key == scope.scope_key
        assert set(receipt.memory_ids) == {active.id, soft.id}
        assert receipt.erased_count == 2
        assert receipt.retained_count == 1
        assert isinstance(receipt.erased_at, datetime)
        assert receipt.source_sha256 == before_sha256
        assert receipt.replacement_sha256 == after_sha256
        assert receipt.source_sha256 != receipt.replacement_sha256
        assert not hasattr(receipt, "content")

        for erased_id in (active.id, soft.id):
            with pytest.raises(MemoryNotFoundError):
                await memory.get(erased_id, include_forgotten=True)

        assert (await memory.get(retained.id)).content == "keep-local-memory-333"

        with pytest.raises(MemoryNotFoundError):
            await memory.erase(["does-not-exist"])

        with pytest.raises(MemoryNotFoundError):
            await memory.erase([foreign_record.id])

        # Supersession chain requires cascade=True
        fact_v1 = await memory.remember("deploy region us-east", kind=MemoryKind.FACT)
        fact_v2 = await memory.supersede(
            fact_v1.id,
            "deploy region eu-central",
            effective_at="2026-07-15T00:00:00Z",
        )
        with pytest.raises(MemoryConflictError, match="cascade=True"):
            await memory.erase([fact_v1.id])

        cascade_receipt = await memory.erase([fact_v1.id], cascade=True)
        assert set(cascade_receipt.memory_ids) == {fact_v1.id, fact_v2.id}
        assert cascade_receipt.erased_count == 2
        assert cascade_receipt.retained_count == 1

    raw = db_path.read_bytes()
    assert b"canary-active-erasure-token-111" not in raw
    assert b"canary-forgotten-erasure-token-222" not in raw

    async with await AgentMemory.open(db_path, scope=foreign_scope) as foreign:
        assert (await foreign.get(foreign_record.id)).content == "foreign-retained-444"


def test_public_sync_erase_and_session_erase_with_signature_parity(tmp_path):
    assert tuple(_without_self(AgentMemory.erase).parameters.values()) == tuple(
        _without_self(SyncAgentMemory.erase).parameters.values()
    )
    assert tuple(_without_self(MemorySession.erase).parameters.values()) == tuple(
        _without_self(SyncMemorySession.erase).parameters.values()
    )

    db_path = tmp_path / "sync-erase.db"
    scope = MemoryScope(user_id="alice", agent_id="ops-bot", project_id="sync")

    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        rec = memory.remember("sync-secret-canary-777")
        receipt = memory.erase([rec.id])
        assert receipt.erased_count == 1
        assert receipt.retained_count == 0
        assert receipt.memory_ids == (rec.id,)

        session = memory.start_session(goal="cleanup", session_id="sess-erase")
        sess_rec = session.remember("session-secret-canary-888")
        sess_receipt = session.erase([sess_rec.id])
        assert sess_receipt.erased_count == 1
        assert sess_receipt.retained_count == 0
        assert sess_receipt.memory_ids == (sess_rec.id,)

    raw = db_path.read_bytes()
    assert b"sync-secret-canary-777" not in raw
    assert b"session-secret-canary-888" not in raw


@pytest.mark.asyncio
async def test_agent_memory_erase_rejects_store_without_erase_capability():
    class MinimalStore:
        async def close(self):
            return None

    scope = MemoryScope(user_id="alice", agent_id="ops-bot")
    memory = AgentMemory(MinimalStore(), scope)  # type: ignore[arg-type]

    with pytest.raises(StorageError, match="physical erasure"):
        await memory.erase(["mem-1"])


@pytest.mark.asyncio
async def test_sqlite_memory_store_conforms_to_memory_store_protocol_with_erase(
    tmp_path,
):
    store = await SQLiteMemoryStore.open(tmp_path / "proto.db")
    try:
        assert isinstance(store, MemoryStore)
        assert hasattr(MemoryStore, "erase")
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# PR-07: Scope-filtered DELETE statements in erasure.py
# ---------------------------------------------------------------------------


def test_erasure_delete_statements_are_scope_filtered():
    source = inspect.getsource(erasure_mod.physically_erase)
    delete_statements = [
        segment.strip() for segment in source.split("DELETE FROM ") if segment.strip()
    ][1:]
    assert len(delete_statements) >= 10
    for stmt in delete_statements:
        # Take SQL up to the next execute call
        sql_chunk = stmt.split("rewritten.execute", 1)[0]
        assert (
            "scope_key = ?" in sql_chunk
        ), f"DELETE statement missing scope_key filter: {sql_chunk!r}"


# ---------------------------------------------------------------------------
# PR-08: Typed StorageError on lock / IO failures (never raw OSError)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unwritable_lock_path_raises_typed_storage_error_with_cause(tmp_path):
    db_path = tmp_path / "locked.db"
    scope = MemoryScope(user_id="alice", agent_id="ops-bot")
    memory = await AgentMemory.open(db_path, scope=scope)
    await memory.remember("hello world")

    lock_path = Path(f"{db_path}.lock")
    lock_path.unlink(missing_ok=True)
    # Replacing the lock file with a directory triggers PermissionError/IsADirectoryError
    # across Windows and POSIX without relying on OS-specific chmod semantics.
    lock_path.mkdir()

    try:
        with pytest.raises(StorageError) as recall_exc:
            await memory.recall("hello")
        assert isinstance(recall_exc.value.__cause__, OSError)

        with pytest.raises(StorageError) as remember_exc:
            await memory.remember("second write")
        assert isinstance(remember_exc.value.__cause__, OSError)
    finally:
        lock_path.rmdir()
        await memory.close()


def test_database_operation_lock_wraps_lock_acquisition_oserror(tmp_path, monkeypatch):
    db_path = tmp_path / "lock-fail.db"

    if os.name == "nt":
        import msvcrt

        def fail_lock(*_args, **_kwargs):
            raise PermissionError("simulated msvcrt lock failure")

        monkeypatch.setattr(msvcrt, "locking", fail_lock)
    else:
        import fcntl

        def fail_flock(*_args, **_kwargs):
            raise PermissionError("simulated flock failure")

        monkeypatch.setattr(fcntl, "flock", fail_flock)

    with pytest.raises(StorageError) as exc_info:
        with erasure_mod.database_operation_lock(db_path):
            pass

    assert isinstance(exc_info.value.__cause__, PermissionError)


# ---------------------------------------------------------------------------
# PR-25: Restrictive 0600 permissions on POSIX (best-effort; skipped on Windows)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_restrict_file_permissions_applies_0600_on_posix_and_skips_windows(
    tmp_path, monkeypatch
):
    target = tmp_path / "perm-test.db"
    target.write_bytes(b"data")

    chmod_calls: list[tuple[str, int]] = []

    def record_chmod(path, mode):
        chmod_calls.append((str(path), mode))

    monkeypatch.setattr(erasure_mod.os, "chmod", record_chmod)

    # Windows skips chmod cleanly
    monkeypatch.setattr(erasure_mod.os, "name", "nt")
    erasure_mod._restrict_file_permissions(target)
    assert chmod_calls == []

    # POSIX applies 0o600
    monkeypatch.setattr(erasure_mod.os, "name", "posix")
    erasure_mod._restrict_file_permissions(target)
    assert chmod_calls == [(str(target), 0o600)]

    # Best-effort: OSError from chmod never crashes operations
    def fail_chmod(_path, _mode):
        raise PermissionError("chmod unsupported on mount")

    monkeypatch.setattr(erasure_mod.os, "chmod", fail_chmod)
    erasure_mod._restrict_file_permissions(target)


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode bits only")
@pytest.mark.asyncio
async def test_posix_database_lock_and_erased_db_have_0600_permissions(tmp_path):
    db_path = tmp_path / "secure.db"
    scope = MemoryScope(user_id="alice", agent_id="ops-bot")

    async with await AgentMemory.open(db_path, scope=scope) as memory:
        rec = await memory.remember("sensitive value")
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
        lock_path = Path(f"{db_path}.lock")
        assert stat.S_IMODE(lock_path.stat().st_mode) == 0o600
        await memory.erase([rec.id])
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600


# ---------------------------------------------------------------------------
# PR-09: Fail visibly on silent no-ops in recall (embedder + HDV failure)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_recall_rejects_embedder_with_validation_error(tmp_path):
    db_path = tmp_path / "embedder.db"
    scope = MemoryScope(user_id="alice", agent_id="ops-bot")

    async with await AgentMemory.open(db_path, scope=scope) as memory:
        await memory.remember("deployment checklist")
        with pytest.raises(
            ValidationError, match="embedder is not supported by SQLiteMemoryStore"
        ):
            await memory.recall("deployment", embedder=lambda _text: [0.1, 0.2])


@pytest.mark.asyncio
async def test_recall_surfaces_hdv_rerank_failure_in_score_components(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "hdv-fail.db"
    scope = MemoryScope(user_id="alice", agent_id="ops-bot")

    async with await AgentMemory.open(db_path, scope=scope) as memory:
        await memory.remember("deployment checklist alpha")
        await memory.remember("deployment checklist beta")

        def fail_fingerprint(_left, _right):
            raise RuntimeError("fingerprint unavailable")

        monkeypatch.setattr(
            sqlite_recall_mod, "fingerprint_similarity", fail_fingerprint
        )
        monkeypatch.setattr(
            sqlite_store_mod, "fingerprint_similarity", fail_fingerprint
        )

        results = await memory.recall("deployment checklist", use_hdv_rerank=True)
        assert len(results) == 2
        assert all(
            result.score_components.get("hdv_error") is True for result in results
        )
        assert all("hdv" not in result.score_components for result in results)
        assert all("HDV rerank failed" in result.reason for result in results)


# ---------------------------------------------------------------------------
# PR-10: forget() on non-active records raises MemoryConflictError
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_forget_on_superseded_memory_raises_memory_conflict_error(tmp_path):
    db_path = tmp_path / "forget-superseded.db"
    scope = MemoryScope(user_id="alice", agent_id="ops-bot")

    async with await AgentMemory.open(db_path, scope=scope) as memory:
        source = await memory.remember(
            "Launch date is July 20",
            kind=MemoryKind.FACT,
            valid_from="2026-07-01T00:00:00Z",
        )
        await memory.supersede(
            source.id,
            "Launch date is July 27",
            effective_at="2026-07-10T00:00:00Z",
            reason="schedule update",
        )

        with pytest.raises(MemoryConflictError, match="superseded"):
            await memory.forget(source.id, reason="cannot forget superseded")

        still_superseded = await memory.get(source.id, include_forgotten=True)
        assert still_superseded.status is MemoryStatus.SUPERSEDED


@pytest.mark.asyncio
async def test_forget_on_contradicted_memory_raises_memory_conflict_error(tmp_path):
    db_path = tmp_path / "forget-contradicted.db"
    scope = MemoryScope(user_id="alice", agent_id="ops-bot")

    async with await AgentMemory.open(db_path, scope=scope) as memory:
        record = await memory.remember("Contradicted claim", kind=MemoryKind.FACT)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "UPDATE memories SET status = ? WHERE id = ?",
            (MemoryStatus.CONTRADICTED.value, record.id),
        )
        conn.commit()

    async with await AgentMemory.open(db_path, scope=scope) as memory:
        with pytest.raises(MemoryConflictError, match="contradicted"):
            await memory.forget(record.id, reason="cannot forget contradicted")


@pytest.mark.asyncio
async def test_forget_on_already_forgotten_memory_stays_idempotent(tmp_path):
    db_path = tmp_path / "forget-idempotent.db"
    scope = MemoryScope(user_id="alice", agent_id="ops-bot")

    async with await AgentMemory.open(db_path, scope=scope) as memory:
        record = await memory.remember("Temporary note")
        first = await memory.forget(record.id, reason="first")
        second = await memory.forget(record.id, reason="second")
        assert second == first
        assert second.status is MemoryStatus.FORGOTTEN


# ---------------------------------------------------------------------------
# PR-11: Thread-safe SyncAgentMemory & SyncMemorySession
# ---------------------------------------------------------------------------


def test_sync_agent_memory_concurrent_threads_are_safe(tmp_path):
    db_path = tmp_path / "threaded.db"
    scope = MemoryScope(user_id="alice", agent_id="ops-bot", project_id="threads")

    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        memory.remember("shared deployment runbook entry")
        session = memory.start_session(goal="concurrent-check", session_id="sess-mt")

        def recall_worker(worker_id: int) -> int:
            hits = 0
            for _ in range(20):
                results = memory.recall("deployment runbook", limit=5)
                assert len(results) >= 1
                hits += len(results)
            return hits

        def remember_worker(worker_id: int) -> str:
            rec = memory.remember(f"concurrent-write-{worker_id}")
            session.remember(f"session-concurrent-write-{worker_id}")
            return rec.id

        with ThreadPoolExecutor(max_workers=6) as pool:
            recall_futures = [pool.submit(recall_worker, idx) for idx in range(4)]
            write_futures = [pool.submit(remember_worker, idx) for idx in range(4)]

            recall_counts = [f.result() for f in recall_futures]
            written_ids = [f.result() for f in write_futures]

        assert all(count >= 20 for count in recall_counts)
        assert len(set(written_ids)) == 4
        stored_ids = {rec.id for rec in memory.list(limit=100)}
        assert set(written_ids).issubset(stored_ids)
        assert len(session.list(limit=100)) == 4


# ---------------------------------------------------------------------------
# P2-18: exported bundle file permissions are real on Windows (ACL), not a
# no-op; POSIX keeps the best-effort 0o600 behavior.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "nt", reason="runs the real icacls path on Windows")
def test_restrict_bundle_file_permissions_applies_user_only_acl_on_windows(tmp_path):
    import getpass
    import subprocess

    from mnemocore.agent_memory.portable import restrict_bundle_file_permissions

    target = tmp_path / "bundle.json"
    target.write_text("{}", encoding="utf-8")

    restrict_bundle_file_permissions(target)

    listing = subprocess.run(
        ["icacls", str(target)],
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
    ).stdout
    # Inherited ACEs are gone ...
    assert "(I)" not in listing
    # ... and only the current user holds an explicit full-control grant.
    user = getpass.getuser()
    assert user in listing
    assert "(F)" in listing


def test_restrict_bundle_file_permissions_posix_0600_and_chmod_failure_is_best_effort(
    tmp_path, monkeypatch
):
    from mnemocore.agent_memory import portable as portable_mod
    from mnemocore.agent_memory.portable import (
        restrict_bundle_file_permissions,
    )

    target = tmp_path / "bundle.json"
    target.write_text("{}", encoding="utf-8")

    chmod_calls: list[tuple[str, int]] = []
    monkeypatch.setattr(portable_mod.os, "name", "posix")
    monkeypatch.setattr(
        portable_mod.os, "chmod", lambda p, m: chmod_calls.append((str(p), m))
    )
    restrict_bundle_file_permissions(target)
    assert chmod_calls == [(str(target), 0o600)]

    # POSIX stays best-effort: chmod OSError never crashes the caller.
    def fail_chmod(_p, _m):
        raise OSError("chmod unsupported on mount")

    monkeypatch.setattr(portable_mod.os, "chmod", fail_chmod)
    restrict_bundle_file_permissions(target)


@pytest.mark.skipif(
    os.name != "nt",
    reason="Windows-only: exercises the nt branch via _ctypes.FormatError",
)
def test_restrict_bundle_file_permissions_nt_failure_is_loud(tmp_path, monkeypatch):
    from mnemocore.agent_memory import portable as portable_mod
    from mnemocore.agent_memory.portable import (
        BundleError,
        restrict_bundle_file_permissions,
    )

    target = tmp_path / "bundle.json"
    target.write_text("{}", encoding="utf-8")

    # On Windows a failed ACL restriction fails closed instead of silently
    # leaving a world-readable bundle.
    monkeypatch.setattr(portable_mod.os, "name", "nt")

    class _FailedRun:
        returncode = 1
        stdout = ""
        stderr = "icacls is not recognized"

    monkeypatch.setattr(portable_mod.subprocess, "run", lambda *a, **k: _FailedRun())
    with pytest.raises(BundleError, match="ACL"):
        restrict_bundle_file_permissions(target)
