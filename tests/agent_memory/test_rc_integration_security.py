"""RC production hardening security & integration regression tests."""

from __future__ import annotations

import hashlib
import inspect
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

import mnemocore.agent_memory as agent_memory_pkg
from mnemocore.agent_memory import (
    AgentMemory,
    BundleError,
    MemoryConflictError,
    MemoryKind,
    MemoryScope,
    MemoryStore,
    StorageError,
    SyncAgentMemory,
    export_bundle,
    import_bundle,
    list_blocks,
    upsert_block,
    verify_commitments,
)
from mnemocore.agent_memory.erasure import (
    _assert_no_symlink_sidecar,
    _canonical_sidecar_key,
    physically_erase,
)
from mnemocore.agent_memory.portable import ImportReport


def _scope(user_id: str = "sec-user") -> MemoryScope:
    return MemoryScope(tenant_id="acme", user_id=user_id, agent_id="ops")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_unsigned_bundle_rejects_new_read_only_block_and_signed_allows(
    tmp_path: Path,
) -> None:
    src_path = tmp_path / "src.db"
    dst_path = tmp_path / "dst.db"
    scope = _scope("ro-bundle")
    signing_key = b"test-signing-key-32-bytes-long!!"

    with SyncAgentMemory.open(src_path, scope=scope) as src:
        src.remember("Operational baseline fact for export.")

    with closing(sqlite3.connect(src_path)) as src_conn:
        upsert_block(
            src_conn,
            scope,
            "directives",
            "Never bypass security controls.",
            read_only=True,
        )
        unsigned_bundle = export_bundle(src_conn, scope)
        signed_bundle = export_bundle(src_conn, scope, signing_key=signing_key)

    with SyncAgentMemory.open(dst_path, scope=scope):
        pass

    with closing(sqlite3.connect(dst_path)) as dst_conn:
        with pytest.raises(
            BundleError, match="unsigned bundles cannot create read_only blocks"
        ):
            import_bundle(dst_conn, scope, unsigned_bundle)

        # Atomic rollback: neither the memory nor the block was persisted.
        assert dst_conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
        assert list_blocks(dst_conn, scope) == []

        # Signed bundle with matching key is allowed to create read_only blocks.
        report = import_bundle(dst_conn, scope, signed_bundle, signing_key=signing_key)
        assert report.imported == 1
        assert report.blocks_imported == 1
        blocks = list_blocks(dst_conn, scope)
        assert len(blocks) == 1
        assert blocks[0].label == "directives"
        assert blocks[0].read_only is True


def test_erase_cascade_includes_metadata_only_derived_from(tmp_path: Path) -> None:
    db_path = tmp_path / "meta_derived.db"
    scope = _scope("meta-derived")

    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        parent = mem.remember("Sensitive parent source fact.", kind=MemoryKind.FACT)
        child = mem.remember(
            "Derived summary without relation row.", kind=MemoryKind.SUMMARY
        )
        grandchild = mem.remember(
            "Second-hop summary without relation row.", kind=MemoryKind.SUMMARY
        )

    # Inject metadata-only provenance.derived_from (as can occur after bundle import
    # or legacy metadata writes without explicit memory_relations rows).
    with closing(sqlite3.connect(db_path)) as conn:
        for rec_id, src_id in ((child.id, parent.id), (grandchild.id, child.id)):
            meta = {
                "provenance": {
                    "source_trust": "derived_summary",
                    "derived_from": [src_id],
                }
            }
            conn.execute(
                "UPDATE memories SET metadata_json = ? WHERE id = ?",
                (json.dumps(meta, sort_keys=True), rec_id),
            )
        conn.commit()

    # Without cascade, erasing parent must fail closed with MemoryConflictError.
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        with pytest.raises(MemoryConflictError):
            mem.erase([parent.id], cascade=False)

        # With cascade=True, parent, child, and grandchild are all physically erased.
        receipt = mem.erase([parent.id], cascade=True)
        assert set(receipt.memory_ids) == {parent.id, child.id, grandchild.id}
        assert receipt.erased_count == 3
        assert receipt.retained_count == 0
        assert mem.list() == []

    raw_bytes = db_path.read_bytes()
    assert b"Sensitive parent source fact." not in raw_bytes
    assert b"Derived summary without relation row." not in raw_bytes
    assert b"Second-hop summary without relation row." not in raw_bytes


def test_atomic_sidecar_scrub_aborts_without_mutating_primary_db(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "atomic_primary.db"
    sidecar_path = Path(f"{db_path}.hybrid.db")
    scope = _scope("atomic-sidecar")

    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        rec = mem.remember("Secret record that should stay intact on sidecar abort.")

    # Create a corrupt/non-SQLite hybrid sidecar so Phase 1 prepare fails.
    sidecar_path.write_bytes(b"NOT A VALID SQLITE DATABASE FILE" * 16)
    before_primary_sha = _sha256(db_path)

    with pytest.raises(StorageError):
        physically_erase(db_path, scope.scope_key, [rec.id])

    # Primary DB must be completely untouched and still readable.
    assert _sha256(db_path) == before_primary_sha
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        still_present = mem.get(rec.id)
        assert still_present.content == rec.content

    # No temporary erase files left behind.
    leftovers = list(tmp_path.glob("*.tmp"))
    assert leftovers == []


def test_sidecar_canonical_key_and_wal_shm_symlink_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = tmp_path / "store.db.hybrid.db"
    base.write_bytes(b"")
    alt = tmp_path / "." / "store.db.hybrid.db"
    assert _canonical_sidecar_key(base) == _canonical_sidecar_key(alt)

    # Reject symlinked -wal and -shm companions (platform-independent check).
    wal_path = Path(f"{base}-wal")
    shm_path = Path(f"{base}-shm")
    orig_is_symlink = Path.is_symlink

    def _fake_wal_symlink(self: Path) -> bool:
        if self == wal_path:
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", _fake_wal_symlink)
    with pytest.raises(StorageError, match="symlinked hybrid projection sidecar"):
        _assert_no_symlink_sidecar(base)

    def _fake_shm_symlink(self: Path) -> bool:
        if self == shm_path:
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", _fake_shm_symlink)
    with pytest.raises(StorageError, match="symlinked hybrid projection sidecar"):
        _assert_no_symlink_sidecar(base)


@pytest.mark.asyncio
async def test_memory_store_protocol_and_client_overwrite_blocks_guard() -> None:
    sig = inspect.signature(MemoryStore.import_bundle)
    assert "overwrite_blocks" in sig.parameters
    assert sig.parameters["overwrite_blocks"].default is False

    scope = _scope("proto-guard")
    dummy_report = ImportReport(
        imported=0,
        skipped_existing=0,
        blocks_imported=0,
        body_sha256="0" * 64,
        journal_head=None,
    )

    class _LegacyStore:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def import_bundle(
            self,
            scope_arg: MemoryScope,
            bundle: dict[str, Any],
            *,
            admission_filter: Any = None,
            trust_ledger: bool = False,
        ) -> ImportReport:
            self.calls.append({"scope": scope_arg, "trust_ledger": trust_ledger})
            return dummy_report

        async def close(self) -> None:
            return None

    class _OverwriteStore:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def import_bundle(
            self,
            scope_arg: MemoryScope,
            bundle: dict[str, Any],
            *,
            admission_filter: Any = None,
            trust_ledger: bool = False,
            overwrite_blocks: bool = False,
        ) -> ImportReport:
            self.calls.append({"overwrite_blocks": overwrite_blocks})
            return dummy_report

        async def close(self) -> None:
            return None

    legacy = _LegacyStore()
    client_legacy = AgentMemory(legacy, scope)  # type: ignore[arg-type]
    assert await client_legacy.import_bundle({}) is dummy_report
    assert len(legacy.calls) == 1

    with pytest.raises(StorageError, match="overwrite_blocks"):
        await client_legacy.import_bundle({}, overwrite_blocks=True)

    modern = _OverwriteStore()
    client_modern = AgentMemory(modern, scope)  # type: ignore[arg-type]
    assert await client_modern.import_bundle({}, overwrite_blocks=True) is dummy_report
    assert modern.calls == [{"overwrite_blocks": True}]


def test_verify_commitments_joins_on_scope_key(tmp_path: Path) -> None:
    db_path = tmp_path / "commit_scope.db"
    scope_a = _scope("scope-a")
    scope_b = _scope("scope-b")

    with SyncAgentMemory.open(db_path, scope=scope_a) as mem_a:
        rec_a = mem_a.remember("Scoped commitment verification record.")

    # Simulate a raw DB tamper that drops the scope trigger and corrupts
    # memory_commitments.scope_key; verify_commitments MUST still treat the
    # memory as missing its commitment rather than joining across scopes.
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("DROP TRIGGER IF EXISTS trg_memory_commitments_scope_update")
        conn.execute(
            "UPDATE memory_commitments SET scope_key = ? WHERE memory_id = ?",
            (scope_b.scope_key, rec_a.id),
        )
        conn.commit()
        result = verify_commitments(conn, scope_a.scope_key)

    assert result.valid is False
    assert result.missing_ids == (rec_a.id,)


def test_agent_memory_dunder_all_is_sorted() -> None:
    assert agent_memory_pkg.__all__ == sorted(agent_memory_pkg.__all__)
