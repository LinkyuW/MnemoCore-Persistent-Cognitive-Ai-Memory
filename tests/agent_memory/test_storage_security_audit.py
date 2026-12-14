"""Comprehensive security, integrity, and performance regression tests (Workstream A)."""

from __future__ import annotations

import copy
import json
import os
import sqlite3
import subprocess
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import (
    ContextItem,
    ContextPack,
    MemoryConflictError,
    MemoryKind,
    MemoryReceipt,
    MemoryRecord,
    MemoryRelation,
    MemoryScope,
    MemoryStatus,
    RecallResult,
    ScopeError,
    StorageError,
    ValidationError,
)
from mnemocore.agent_memory import erasure as erasure_mod
from mnemocore.agent_memory import portable as portable_mod
from mnemocore.agent_memory import sqlite_recall as sqlite_recall_mod
from mnemocore.agent_memory.blocks import upsert_block
from mnemocore.agent_memory.canonical import (
    canonical_dumps,
    canonical_loads,
    canonical_sha256,
)
from mnemocore.agent_memory.erasure import database_operation_lock, physically_erase
from mnemocore.agent_memory.fingerprint import (
    _FINGERPRINT_BYTES,
    fingerprint_similarity,
)
from mnemocore.agent_memory.hashchain import (
    salted_commitment,
    verify_chain,
    verify_salted_commitment,
)
from mnemocore.agent_memory.manifest import (
    StoreManifest,
    build_manifest,
    verify_manifest,
)
from mnemocore.agent_memory.portable import (
    MAX_IMPORTED_TASK_COUNT,
    MAX_MEMORY_METADATA_BYTES,
    BundleError,
    _float_to_milli,
    export_bundle,
    import_bundle,
    restrict_bundle_file_permissions,
    verify_bundle,
)
from mnemocore.agent_memory.schema import (
    _OPTIONAL_INDEXES_V3,
    _PERFORMANCE_INDEX_STATEMENTS_V3,
    SCHEMA_VERSION,
    _validate_schema,
)
from mnemocore.agent_memory.sqlite_codecs import _row_to_relation
from mnemocore.agent_memory.sqlite_recall import _fts_match_query
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.agent_memory.store import MemoryStore, MemoryWrite
from mnemocore.agent_memory.utility import OutcomeSource


def _scope(user_id: str = "alice", agent_id: str = "agent-a") -> MemoryScope:
    return MemoryScope(tenant_id="tenant-sec", user_id=user_id, agent_id=agent_id)


# ---------------------------------------------------------------------------
# 1. models.py: CRITICAL-4, bool rejection, surrogates, nullable relation valid_from
# ---------------------------------------------------------------------------


def test_models_critical4_valid_time_supersession_invariants() -> None:
    now = datetime(2026, 7, 10, tzinfo=timezone.utc)
    scope = _scope()

    # Future valid_to superseded today: previous_valid_to > superseded_at is valid!
    record = MemoryRecord(
        id="mem-future-superseded",
        scope=scope,
        kind=MemoryKind.FACT,
        content="Scheduled launch window",
        status=MemoryStatus.SUPERSEDED,
        observed_at=now - timedelta(days=5),
        valid_from=now - timedelta(days=5),
        valid_to=now - timedelta(days=1),
        created_at=now - timedelta(days=5),
        updated_at=now,
        superseded_at=now,
        previous_valid_to=now + timedelta(days=30),
    )
    assert record.previous_valid_to == now + timedelta(days=30)

    # previous_valid_to <= valid_to must be rejected.
    for bad_prev in (now - timedelta(days=1), now - timedelta(days=2)):
        with pytest.raises(
            ValidationError, match="previous_valid_to must be after valid_to"
        ):
            MemoryRecord(
                id="mem-bad-prev",
                scope=scope,
                kind=MemoryKind.FACT,
                content="Scheduled launch window",
                status=MemoryStatus.SUPERSEDED,
                observed_at=now - timedelta(days=5),
                valid_from=now - timedelta(days=5),
                valid_to=now - timedelta(days=1),
                created_at=now - timedelta(days=5),
                updated_at=now,
                superseded_at=now,
                previous_valid_to=bad_prev,
            )


@pytest.mark.asyncio
async def test_sqlite_supersede_future_valid_to_roundtrips_through_get(
    tmp_path: Path,
) -> None:
    store = await SQLiteMemoryStore.open(tmp_path / "future-valid.db")
    scope = _scope()
    try:
        future_end = (datetime.now(timezone.utc) + timedelta(days=365)).isoformat()
        effective = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
        source = await store.remember(
            scope,
            "Contract expires next year",
            kind=MemoryKind.FACT,
            valid_from="2025-01-01T00:00:00Z",
            valid_to=future_end,
        )
        await store.supersede(
            scope,
            source.id,
            "Contract amended",
            effective_at=effective,
        )
        fetched = await store.get(scope, source.id, include_forgotten=True)
        assert fetched.status is MemoryStatus.SUPERSEDED
        assert fetched.previous_valid_to is not None
        assert fetched.valid_to is not None
        assert fetched.previous_valid_to > fetched.valid_to
    finally:
        await store.close()


def test_models_reject_bool_numbers_and_lone_surrogates() -> None:
    now = datetime(2026, 7, 10, tzinfo=timezone.utc)
    scope = _scope()
    valid_rec = MemoryRecord(
        id="rec-1",
        scope=scope,
        kind=MemoryKind.OBSERVATION,
        content="clean",
        observed_at=now,
        created_at=now,
        updated_at=now,
    )

    for bad_bool in (True, False):
        with pytest.raises(ValidationError):
            MemoryRecord(
                id="rec-b",
                scope=scope,
                kind=MemoryKind.FACT,
                content="hello",
                confidence=bad_bool,  # type: ignore[arg-type]
                observed_at=now,
                created_at=now,
                updated_at=now,
            )
        with pytest.raises(ValidationError):
            MemoryRelation(
                id="rel-b",
                scope=scope,
                source_id="a",
                target_id="b",
                relation_type="derived_from",
                valid_from=None,
                valid_to=None,
                confidence=bad_bool,  # type: ignore[arg-type]
                event_id="ev-1",
                created_at=now,
            )
        with pytest.raises(ValidationError):
            RecallResult(memory=valid_rec, score=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            MemoryReceipt(
                memory_id="rec-1",
                scope=scope,
                score=bad_bool,  # type: ignore[arg-type]
                reason="matched",
                evidence_ids=("ev-1",),
            )
        with pytest.raises(ValidationError):
            MemoryWrite(content="hello", kind=MemoryKind.FACT, confidence=bad_bool)  # type: ignore[arg-type]

    # Lone UTF-16 surrogates rejected across text/metadata/scope/write.
    with pytest.raises(ValidationError, match="surrogate"):
        MemoryRecord(
            id="rec-s1",
            scope=scope,
            kind=MemoryKind.FACT,
            content="bad \ud800 text",
            observed_at=now,
            created_at=now,
            updated_at=now,
        )
    with pytest.raises(ValidationError, match="surrogate"):
        MemoryRecord(
            id="rec-s2",
            scope=scope,
            kind=MemoryKind.FACT,
            content="ok",
            metadata={"nested": ["\udfff"]},
            observed_at=now,
            created_at=now,
            updated_at=now,
        )
    with pytest.raises(ValidationError, match="surrogate"):
        MemoryRecord(
            id="rec-s3",
            scope=scope,
            kind=MemoryKind.FACT,
            content="ok",
            metadata={"\ud800": "value"},
            observed_at=now,
            created_at=now,
            updated_at=now,
        )
    with pytest.raises(ScopeError, match="surrogate"):
        MemoryScope(user_id="bad\ud800user", agent_id="agent")
    with pytest.raises(ValidationError, match="surrogate"):
        MemoryWrite(content="bad\ud800write", kind=MemoryKind.FACT, confidence=0.5)
    with pytest.raises(ValidationError, match="surrogate"):
        ContextItem(
            content="bad\ud800item",
            receipt=MemoryReceipt(
                memory_id="rec-1",
                scope=scope,
                score=1.0,
                reason="ok",
                evidence_ids=("ev-1",),
            ),
        )
    with pytest.raises(ValidationError, match="surrogate"):
        ContextPack(query="bad\ud800query", token_budget=100, estimated_tokens=1)


def test_memory_relation_and_codec_accept_none_valid_from() -> None:
    now = datetime(2026, 7, 10, tzinfo=timezone.utc)
    scope = _scope()
    rel = MemoryRelation(
        id="rel-derived",
        scope=scope,
        source_id="child-1",
        target_id="src-1",
        relation_type="derived_from",
        valid_from=None,
        valid_to=None,
        confidence=0.9,
        event_id="ev-1",
        created_at=now,
    )
    assert rel.valid_from is None

    hydrated = _row_to_relation(
        Path("test.db"),
        {
            "id": "rel-derived",
            "source_id": "child-1",
            "target_id": "src-1",
            "relation_type": "derived_from",
            "valid_from": None,
            "valid_to": None,
            "confidence": 0.9,
            "event_id": "ev-1",
            "created_at": "2026-07-10T00:00:00.000000Z",
        },  # type: ignore[arg-type]
        scope,
    )
    assert hydrated.valid_from is None


# ---------------------------------------------------------------------------
# 2. canonical.py: depth cap, cycle detection, lone surrogates
# ---------------------------------------------------------------------------


def test_canonical_rejects_deep_nesting_cycles_and_surrogates() -> None:
    deep: dict[str, Any] = {"leaf": 1}
    for _ in range(110):
        deep = {"n": deep}
    with pytest.raises(ValidationError, match="nesting depth"):
        canonical_dumps(deep)

    cyclic_dict: dict[str, Any] = {}
    cyclic_dict["self"] = cyclic_dict
    with pytest.raises(ValidationError, match="cyclic"):
        canonical_dumps(cyclic_dict)

    cyclic_list: list[Any] = []
    cyclic_list.append(cyclic_list)
    with pytest.raises(ValidationError, match="cyclic"):
        canonical_dumps(cyclic_list)

    with pytest.raises(ValidationError, match="surrogate"):
        canonical_dumps({"k": "\ud800"})
    with pytest.raises(ValidationError, match="surrogate"):
        canonical_dumps({"\udfff": "v"})
    with pytest.raises(ValidationError, match="surrogate"):
        canonical_loads('{"k":"\\ud800"}')


# ---------------------------------------------------------------------------
# 3. hashchain.py: HIGH-1 trigger body check, MEDIUM-1 salt NUL, malformed rows
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hashchain_rejects_noop_trigger_salt_nul_and_malformed_rows(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError, match="NUL"):
        salted_commitment("abc\x00def", "secret")

    db_path = tmp_path / "chain.db"
    scope = _scope()
    store = await SQLiteMemoryStore.open(db_path)
    await store.remember(scope, "First audit entry")
    await store.close()

    with closing(sqlite3.connect(db_path)) as conn:
        assert verify_chain(conn, scope.scope_key).valid is True

        # Replace immutability trigger with a no-op trigger keeping the exact name!
        conn.execute("DROP TRIGGER trg_audit_journal_immutable_update")
        conn.execute("""
            CREATE TRIGGER trg_audit_journal_immutable_update
            BEFORE UPDATE ON audit_journal
            BEGIN
                SELECT 1;
            END
            """)
        conn.commit()
        tampered = verify_chain(conn, scope.scope_key, verify_triggers=True)
        assert tampered.valid is False
        assert tampered.error is not None
        assert "tampered" in tampered.error
        assert "trg_audit_journal_immutable_update" in tampered.error

        # Malformed seq / column types return invalid ChainVerificationResult (no crash).
        conn.execute(
            "UPDATE audit_journal SET seq = 'not-an-int' WHERE scope_key = ?",
            (scope.scope_key,),
        )
        conn.commit()
        bad_seq = verify_chain(conn, scope.scope_key, verify_triggers=False)
        assert bad_seq.valid is False
        assert bad_seq.error is not None and "malformed seq" in bad_seq.error


# ---------------------------------------------------------------------------
# 4. manifest.py: MEDIUM-6 strict types, snapshot tx & hmac_key support
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_manifest_strict_types_and_keyed_chain(tmp_path: Path) -> None:
    db_path = tmp_path / "manifest-hmac.db"
    scope = _scope()
    key = b"manifest-hmac-secret"

    store = await SQLiteMemoryStore.open(db_path, hmac_key=key)
    await store.remember(scope, "Keyed entry")
    manifest = await store.manifest(scope)
    assert manifest.journal_valid is True
    assert verify_manifest(manifest) is True
    await store.close()

    with closing(sqlite3.connect(db_path)) as conn:
        assert build_manifest(conn, scope, hmac_key=key).journal_valid is True
        assert build_manifest(conn, scope).journal_valid is False

    # Strict type checking in StoreManifest.from_dict()
    base = manifest.to_dict()
    for field, bad_val in (
        ("journal_valid", "false"),
        ("journal_valid", 1),
        ("schema_version", True),
        ("journal_entry_count", False),
        ("journal_head_seq", "1"),
        ("commitment_count", True),
        ("format", 123),
        ("memory_counts", {"active": True}),
    ):
        broken = dict(base)
        broken[field] = bad_val
        with pytest.raises(ValidationError):
            StoreManifest.from_dict(broken)
        assert verify_manifest(broken) is False


# ---------------------------------------------------------------------------
# 5. schema.py: performance indexes optional on existing v3, created on open
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_schema_v3_performance_indexes_and_backward_compat(
    tmp_path: Path,
) -> None:
    assert SCHEMA_VERSION == 3
    db_path = tmp_path / "indexes.db"
    store = await SQLiteMemoryStore.open(db_path)
    await store.close()

    expected_perf_indexes = {
        "ix_memory_events_scope_memory_type",
        "ix_memory_events_scope_type_occurred",
        "ix_memory_evidence_memory_scope",
        "ix_memory_evidence_source",
        "ix_memory_history_memory_created",
        "ix_memory_history_event",
        "ix_memory_relations_scope_event",
        "ix_memory_relations_scope_source",
        "ix_memory_relations_scope_target",
        "ix_memory_relations_scope_type",
        "ix_memory_blocks_scope_updated",
    }
    assert expected_perf_indexes <= _OPTIONAL_INDEXES_V3
    assert len(_PERFORMANCE_INDEX_STATEMENTS_V3) == len(expected_perf_indexes)

    with closing(sqlite3.connect(db_path)) as conn:
        present = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }
        assert expected_perf_indexes <= present

        # Simulate a pre-existing v3 DB that lacks all optional perf indexes:
        for idx_name in expected_perf_indexes:
            conn.execute(f"DROP INDEX {idx_name}")
        conn.commit()
        _validate_schema(conn, 3)  # Must still validate cleanly!

    # Reopening recreates all performance indexes automatically.
    reopened = await SQLiteMemoryStore.open(db_path)
    await reopened.close()
    with closing(sqlite3.connect(db_path)) as conn:
        present_after = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }
        assert expected_perf_indexes <= present_after


# ---------------------------------------------------------------------------
# 6. sqlite_explain.py: CRITICAL-3 (restored + derived), HIGH-6 batched queries
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_explain_supports_restored_and_derived_memories(tmp_path: Path) -> None:
    store = await SQLiteMemoryStore.open(tmp_path / "explain-c3.db")
    scope = _scope()
    try:
        # 1. Restored plain memory
        plain = await store.remember(scope, "Plain memory to quarantine and restore")
        await store.quarantine(scope, plain.id, reason="review")
        await store.restore(scope, plain.id, reason="cleared")
        plain_receipt = await store.explain(scope, plain.id)
        assert plain_receipt.memory is not None
        assert plain_receipt.memory.id == plain.id
        assert plain_receipt.memory.status is MemoryStatus.ACTIVE

        # 2. Restored superseded replacement memory
        fact_v1 = await store.remember(
            scope,
            "Deploy port is 8000",
            kind=MemoryKind.FACT,
            valid_from="2026-01-01T00:00:00Z",
        )
        fact_v2 = await store.supersede(
            scope,
            fact_v1.id,
            "Deploy port is 9000",
            effective_at="2026-02-01T00:00:00Z",
        )
        await store.quarantine(scope, fact_v2.id, reason="audit")
        await store.restore(scope, fact_v2.id, reason="verified")
        repl_receipt = await store.explain(scope, fact_v2.id)
        assert repl_receipt.memory is not None
        assert repl_receipt.memory.id == fact_v2.id
        assert fact_v1.id in repl_receipt.evidence_memory_ids

        # 3. Derived memory via remember_derived()
        derived = await store.remember_derived(
            scope,
            "Summary of deploy port and plain memory",
            source_memory_ids=[plain.id, fact_v2.id],
        )
        derived_receipt = await store.explain(scope, derived.id)
        assert derived_receipt.memory is not None
        assert derived_receipt.memory.id == derived.id
        derived_rels = [
            r for r in derived_receipt.relations if r.relation_type == "derived_from"
        ]
        assert {r.target_id for r in derived_rels} == {plain.id, fact_v2.id}
        assert all(r.valid_from is None for r in derived_rels)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_recall_batches_evidence_queries_not_n_plus_1(tmp_path: Path) -> None:
    db_path = tmp_path / "batch-recall.db"
    store = await SQLiteMemoryStore.open(db_path)
    scope = _scope()
    try:
        writes = [
            MemoryWrite(
                content=f"Batched recall verification item {i} commonterm",
                kind=MemoryKind.OBSERVATION,
                confidence=0.9,
            )
            for i in range(60)
        ]
        await store.remember_many(scope, writes)
    finally:
        await store.close()

    # Count SQL statements executed during _recall(limit=60) via SQLite trace callback.
    statements: list[str] = []
    orig_connect = sqlite_recall_mod._connection_scope

    from contextlib import contextmanager

    @contextmanager
    def tracing_scope(path: Path, **kwargs: Any):
        with orig_connect(path, **kwargs) as conn:
            conn.set_trace_callback(statements.append)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)

    orig = sqlite_recall_mod._connection_scope
    sqlite_recall_mod._connection_scope = tracing_scope  # type: ignore[assignment]
    try:
        results = sqlite_recall_mod._recall(
            db_path,
            scope,
            "commonterm",
            kinds=(),
            limit=60,
            as_of=None,
        )
    finally:
        sqlite_recall_mod._connection_scope = orig

    assert len(results) == 60
    select_count = sum(
        1 for sql in statements if sql.lstrip().upper().startswith("SELECT")
    )
    # Previously >240 SELECTs for 60 rows; batched implementation runs <= 6 SELECTs!
    assert select_count <= 10, f"Expected batched SELECTs, saw {select_count}"
    assert not hasattr(sqlite_recall_mod, "_recall_evidence_ids")


# ---------------------------------------------------------------------------
# 7. sqlite_recall.py: HIGH-8 BM25 fusion & single scorer call, MEDIUM-2 token cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hdv_fusion_uses_bm25_scores_once_and_caps_fts_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # MEDIUM-2: token deduplication & 64-token cap + query length cap
    many_tokens = " ".join(f"word{i}" for i in range(200))
    match_expr = _fts_match_query(many_tokens)
    assert match_expr.count(" OR ") == 63

    with pytest.raises(ValidationError, match="100000"):
        _fts_match_query("a " * 60_000)

    # HIGH-8: BM25 contributes meaningfully and scorer runs ONCE per candidate.
    db_path = tmp_path / "hdv-fusion.db"
    store = await SQLiteMemoryStore.open(db_path)
    scope = _scope()
    try:
        await store.remember(scope, "postgres postgres postgres migration guide")
        await store.remember(scope, "postgres notes about unrelated topics alpha beta")

        calls: list[tuple[str, str]] = []

        def constant_hdv(left: str, right: str) -> float:
            calls.append((left, right))
            return 0.6

        monkeypatch.setattr(sqlite_recall_mod, "fingerprint_similarity", constant_hdv)
        results = await store.recall(scope, "postgres", limit=10, use_hdv_rerank=True)
        assert len(results) == 2
        # Scored ONCE per candidate (2 calls, not 4!).
        assert len(calls) == 2
        # Verify BM25 contribution is non-constant and follows abs_bm25 / (1 + abs_bm25).
        for res in results:
            bm25_raw = res.score_components["bm25_raw"]
            abs_bm25 = max(0.0, -bm25_raw)
            expected_fusion = 0.5 * 0.6 + 0.5 * (abs_bm25 / (1.0 + abs_bm25))
            assert res.score_components["fusion"] == pytest.approx(expected_fusion)
        assert (
            results[0].score_components["fusion"]
            >= results[1].score_components["fusion"]
        )
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 8. sqlite_writes.py / sqlite_rebuild.py / sqlite_store.py / store.py
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_idempotency_key_validation_and_event_type_conflict(
    tmp_path: Path,
) -> None:
    store = await SQLiteMemoryStore.open(tmp_path / "idem.db")
    scope = _scope()
    try:
        for bad_key in ("", "   ", " leading", "bad\nkey", "x" * 257, "bad\ud800key"):
            with pytest.raises(ValidationError):
                await store.remember(scope, "hello", idempotency_key=bad_key)

        fact = await store.remember(scope, "Port is 5432", kind=MemoryKind.FACT)
        await store.supersede(
            scope,
            fact.id,
            "Port is 5433",
            effective_at="2026-08-01T00:00:00Z",
            idempotency_key="shared-key-1",
        )
        # Reusing a SUPERSEDED idempotency_key on remember() must fail with MemoryConflictError.
        with pytest.raises(MemoryConflictError, match="already used"):
            await store.remember(scope, "Unrelated", idempotency_key="shared-key-1")

        # Bare string for source_memory_ids rejected in remember_many_with_active_sources.
        with pytest.raises(ValidationError):
            await store.remember_many_with_active_sources(
                scope,
                [MemoryWrite("note", MemoryKind.OBSERVATION, 0.8)],
                source_memory_ids="not-a-sequence",  # type: ignore[arg-type]
            )

        # list() coerces valid string status/kind safely.
        listed = await store.list(
            scope,
            kind="fact",  # type: ignore[arg-type]
            status="active",  # type: ignore[arg-type]
        )
        assert len(listed) == 1
        with pytest.raises(ValidationError):
            await store.list(scope, status="bogus")  # type: ignore[arg-type]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_rebuild_fails_closed_on_tampered_foreign_supersession_and_chunks_ownership(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "rebuild-iso.db"
    scope_a = _scope("tenant-a-user")
    scope_b = _scope("tenant-b-user")
    store = await SQLiteMemoryStore.open(db_path)
    try:
        rec_a = await store.remember(scope_a, "Tenant A healthy memory")
        src_b = await store.remember(scope_b, "Tenant B fact", kind=MemoryKind.FACT)
        await store.supersede(
            scope_b, src_b.id, "Tenant B v2", effective_at="2026-08-01T00:00:00Z"
        )
        # Healthy multi-tenant rebuild succeeds via chunked ownership verification.
        rebuilt = await store.rebuild(scope_a)
        assert rebuilt == 1
        assert (await store.get(scope_a, rec_a.id)).content == "Tenant A healthy memory"
    finally:
        await store.close()

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("DROP TRIGGER trg_memory_events_immutable_update")
        conn.execute(
            "UPDATE memory_events SET payload_json = '{corrupt' "
            "WHERE scope_key = ? AND event_type = 'superseded'",
            (scope_b.scope_key,),
        )
        conn.execute("""
            CREATE TRIGGER IF NOT EXISTS trg_memory_events_immutable_update
            BEFORE UPDATE ON memory_events
            BEGIN
                SELECT RAISE(ABORT, 'memory_events is immutable');
            END
            """)
        conn.commit()

    store = await SQLiteMemoryStore.open(db_path)
    try:
        with pytest.raises(StorageError):
            await store.rebuild(scope_a)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_store_hmac_key_end_to_end_and_hidden_for_without_memories_scan(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "keyed-store.db"
    scope = _scope()
    hmac_key = b"store-audit-key-2026"
    store = await SQLiteMemoryStore.open(db_path, hmac_key=hmac_key)
    try:
        assert isinstance(store, MemoryStore)
        m1 = await store.remember(scope, "First keyed fact", kind=MemoryKind.FACT)
        m2 = (
            await store.remember_many(
                scope, [MemoryWrite("Second keyed note", MemoryKind.OBSERVATION, 0.8)]
            )
        )[0]
        m3 = await store.supersede(
            scope, m1.id, "Updated keyed fact", effective_at="2026-08-01T00:00:00Z"
        )
        await store.forget(scope, m2.id, reason="done")
        await store.erase(scope, [m2.id])

        # Verify with store key, wrong key, and head anchor.
        ok = await store.verify_chain(scope)
        assert ok.valid is True
        assert ok.keyed is True
        assert (
            await store.verify_chain(
                scope,
                expected_head_hash=ok.head_hash,
                expected_head_seq=ok.head_seq,
            )
        ).valid is True
        assert (await store.verify_chain(scope, hmac_key=b"wrong")).valid is False

        # Export & import bundle with signing_key directly on SQLiteMemoryStore.
        bundle = await store.export_bundle(scope, signing_key=b"bundle-key")
        assert "hmac_sha256" in bundle
        other_scope = _scope("bob")
        dst_store = await SQLiteMemoryStore.open(
            tmp_path / "keyed-dst.db", hmac_key=hmac_key
        )
        try:
            rep = await dst_store.import_bundle(
                other_scope,
                bundle,
                allow_rescope=True,
                signing_key=b"bundle-key",
            )
            assert rep.imported == 1
            assert (await dst_store.verify_chain(other_scope)).valid is True
        finally:
            await dst_store.close()

        # hidden_for(scope, model_id) without explicit memory_ids finds hidden IDs.
        for idx in range(3):
            await store.record_outcome(
                scope,
                m3.id,
                f"harm-{idx}",
                -1.0,
                source=OutcomeSource.COUNTERFACTUAL,
                model_id="model-x",
            )
        assert await store.hidden_for(scope, "model-x") == {m3.id}
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 9. erasure.py: CRITICAL-5, MEDIUM-2, MEDIUM-10
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_erasure_rejects_bare_string_chunks_large_ids_and_preserves_wal_on_replace_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "erase-hard.db"
    scope = _scope()
    store = await SQLiteMemoryStore.open(db_path)
    try:
        # Bare string rejected
        with pytest.raises(ValidationError):
            await store.erase(scope, "mem-id-as-string")  # type: ignore[arg-type]

        # Chunked erasure > 400 memories
        writes = [
            MemoryWrite(f"Bulk erase item {i}", MemoryKind.OBSERVATION, 0.9)
            for i in range(420)
        ]
        recs = await store.remember_many(scope, writes)
        keep = await store.remember(scope, "Keep this one")
    finally:
        await store.close()

    # Failed os.replace must NOT delete existing -wal/-shm sidecars beforehand!
    wal_path = Path(f"{db_path}-wal")
    orig_sha256_file = erasure_mod._sha256_file

    def inject_wal_on_replacement_hash(target: Path) -> str:
        digest = orig_sha256_file(target)
        if target != db_path:
            wal_path.write_bytes(b"simulated-wal-bytes")
        return digest

    def fail_replace(_src: Any, _dst: Any) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(erasure_mod, "_sha256_file", inject_wal_on_replacement_hash)
    monkeypatch.setattr(erasure_mod.os, "replace", fail_replace)
    with pytest.raises(StorageError, match="simulated replace failure"):
        with database_operation_lock(db_path):
            physically_erase(db_path, scope.scope_key, [recs[0].id])
    assert wal_path.exists()
    wal_path.unlink()
    monkeypatch.undo()

    # Now erase all 420 memories in one call (tests chunked IN <= 400 params).
    store = await SQLiteMemoryStore.open(db_path)
    try:
        receipt = await store.erase(scope, [r.id for r in recs])
        assert receipt.erased_count == 420
        assert receipt.retained_count == 1
        assert (await store.get(scope, keep.id)).content == "Keep this one"
    finally:
        await store.close()


def test_erasure_lock_rejects_symlink_and_does_not_mask_body_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "lock-audit.db"
    monkeypatch.setattr(Path, "is_symlink", lambda self: str(self).endswith(".lock"))
    with pytest.raises(StorageError, match="symlink"):
        with database_operation_lock(db_path):
            pass
    monkeypatch.undo()

    # Unlock failure must not mask active exception raised inside lock body.
    class _RuntimeBoom(RuntimeError):
        pass

    if os.name == "nt":
        import msvcrt

        orig_locking = msvcrt.locking  # type: ignore[attr-defined]

        def fail_unlock(fd: int, mode: int, nbytes: int) -> None:
            if mode == msvcrt.LK_UNLCK:  # type: ignore[attr-defined]
                raise OSError("simulated unlock failure")
            orig_locking(fd, mode, nbytes)

        monkeypatch.setattr(msvcrt, "locking", fail_unlock)
    else:
        import fcntl

        orig_flock = fcntl.flock  # type: ignore[attr-defined]

        def fail_unlock_posix(fd: int, op: int) -> None:
            if op == fcntl.LOCK_UN:  # type: ignore[attr-defined]
                raise OSError("simulated unlock failure")
            orig_flock(fd, op)

        monkeypatch.setattr(fcntl, "flock", fail_unlock_posix)

    with pytest.raises(_RuntimeBoom, match="original failure"):
        with database_operation_lock(db_path):
            raise _RuntimeBoom("original failure")


@pytest.mark.asyncio
async def test_erasure_recreates_canonical_immutable_triggers(tmp_path: Path) -> None:
    db_path = tmp_path / "erase-triggers.db"
    scope = _scope()
    store = await SQLiteMemoryStore.open(db_path)
    m1 = await store.remember(scope, "to erase")
    await store.remember(scope, "to keep")
    await store.close()

    # Replace memory_events immutable trigger with a bogus one before erase.
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("DROP TRIGGER trg_memory_events_immutable_update")
        conn.execute(
            "CREATE TRIGGER trg_memory_events_immutable_update "
            "BEFORE UPDATE ON memory_events BEGIN SELECT 1; END"
        )
        conn.commit()

    with database_operation_lock(db_path):
        physically_erase(db_path, scope.scope_key, [m1.id])

    with closing(sqlite3.connect(db_path)) as conn:
        sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='trigger' "
            "AND name='trg_memory_events_immutable_update'"
        ).fetchone()[0]
        assert "memory_events is immutable" in sql


@pytest.mark.asyncio
async def test_erasure_fails_closed_when_wal_checkpoint_is_busy(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "erase-busy-wal.db"
    scope = _scope()
    store = await SQLiteMemoryStore.open(db_path)
    m1 = await store.remember(scope, "held by reader")
    await store.close()

    # Hold an open read transaction in WAL mode while another write is in WAL
    # so PRAGMA wal_checkpoint(TRUNCATE) returns busy=1.
    reader = sqlite3.connect(db_path)
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM memories").fetchone()
        writer = sqlite3.connect(db_path)
        try:
            writer.execute(
                "UPDATE memories SET content = 'updated in wal' WHERE id = ?",
                (m1.id,),
            )
            writer.commit()
        finally:
            writer.close()

        with pytest.raises(StorageError, match="wal_checkpoint returned busy"):
            with database_operation_lock(db_path):
                physically_erase(db_path, scope.scope_key, [m1.id])
    finally:
        reader.rollback()
        reader.close()


# ---------------------------------------------------------------------------
# 10. portable.py: CRITICAL-1, CRITICAL-2, HIGH-3, HIGH-4, HIGH-5, MEDIUM-9
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_portable_security_audit_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_path = tmp_path / "port-src.db"
    dst_path = tmp_path / "port-dst.db"
    scope = _scope()

    src_store = await SQLiteMemoryStore.open(src_path)
    # Create a memory with observed_at > created_at to test HIGH-4!
    future_obs = (datetime.now(timezone.utc) + timedelta(days=5)).isoformat()
    rec = await src_store.remember(
        scope,
        "Portable architecture rule",
        kind=MemoryKind.FACT,
        metadata={"tag": "core"},
        observed_at=future_obs,
    )
    await src_store.close()

    with closing(sqlite3.connect(src_path)) as conn:
        # Insert tiny positive alpha/beta to verify MEDIUM-9 min_positive=True
        conn.execute(
            "INSERT INTO memory_utility (memory_id, scope_key, alpha, beta, updated_at) "
            "VALUES (?, ?, 0.0001, 0.0001, '2026-07-01T00:00:00.000000Z')",
            (rec.id, scope.scope_key),
        )
        conn.commit()
        bundle = export_bundle(conn, scope, include_utility=True)

    # MEDIUM-9: tiny positive alpha/beta round to 1 milli (not 0).
    assert bundle["body"]["utility"][0]["alpha_milli"] == 1
    assert bundle["body"]["utility"][0]["beta_milli"] == 1

    # CRITICAL-1: task count cap
    bad_tasks = copy.deepcopy(bundle)
    bad_tasks["body"]["model_decisions"] = [
        {
            "memory_id": rec.id,
            "model_id": "m1",
            "helpful_tasks": MAX_IMPORTED_TASK_COUNT + 1,
            "harmful_tasks": 0,
            "baseline_harmful_tasks": 0,
            "hidden": False,
            "unretired_at": None,
        }
    ]
    bad_tasks["body_sha256"] = canonical_sha256(bad_tasks["body"])
    dst_store = await SQLiteMemoryStore.open(dst_path)
    await dst_store.close()
    with closing(sqlite3.connect(dst_path)) as conn:
        with pytest.raises(BundleError, match="helpful_tasks"):
            import_bundle(conn, scope, bad_tasks, trust_ledger=True)

    # CRITICAL-1: per-memory serialized metadata byte cap
    big_meta = copy.deepcopy(bundle)
    big_meta["body"]["memories"][0]["metadata"] = {
        f"k{i}": "v" * 2000 for i in range(150)
    }
    big_meta["body_sha256"] = canonical_sha256(big_meta["body"])
    assert (
        len(json.dumps(big_meta["body"]["memories"][0]["metadata"]))
        > MAX_MEMORY_METADATA_BYTES
    )
    with closing(sqlite3.connect(dst_path)) as conn:
        with pytest.raises(BundleError, match="MAX_MEMORY_METADATA_BYTES"):
            import_bundle(conn, scope, big_meta, allow_secrets=True)

    # CRITICAL-1: section item count cap
    monkeypatch.setattr(portable_mod, "MAX_BUNDLE_ITEMS", 0)
    with pytest.raises(BundleError, match="MAX_BUNDLE_ITEMS"):
        verify_bundle(bundle)
    monkeypatch.undo()

    # MEDIUM-9: nested .provenance.derived_from is NOT exempted from secret scan
    nested_secret = copy.deepcopy(bundle)
    nested_secret["body"]["memories"][0]["metadata"] = {
        "custom": {
            "provenance": {"derived_from": ["sk-proj-" + ("AbCdEf1234567890" * 2)]}
        }
    }
    nested_secret["body_sha256"] = canonical_sha256(nested_secret["body"])
    with closing(sqlite3.connect(dst_path)) as conn:
        with pytest.raises(BundleError, match="secret|rejected"):
            import_bundle(conn, scope, nested_secret)

    # MEDIUM-9: malformed body.scope rejected even with allow_rescope=True
    bad_scope_bundle = copy.deepcopy(bundle)
    bad_scope_bundle["body"]["scope"] = {"tenant_id": "only-one-key"}
    bad_scope_bundle["body_sha256"] = canonical_sha256(bad_scope_bundle["body"])
    with closing(sqlite3.connect(dst_path)) as conn:
        with pytest.raises(BundleError, match="body.scope"):
            import_bundle(conn, scope, bad_scope_bundle, allow_rescope=True)

    # MEDIUM-9: _float_to_milli guards huge floats well below 1e308 too
    with pytest.raises(BundleError, match="bounds"):
        _float_to_milli(1e20, "x")

    # HIGH-3 & HIGH-4: import succeeds, metadata_hash is salted, status=='committed',
    # occurred_at == created_at so explain() works even when observed_at > created_at!
    with closing(sqlite3.connect(dst_path)) as conn:
        rep = import_bundle(conn, scope, bundle, trust_ledger=True)
        assert rep.imported == 1

        c_row = conn.execute(
            "SELECT content_salt, metadata_hash, status FROM memory_commitments WHERE memory_id = ?",
            (rec.id,),
        ).fetchone()
        m_meta = conn.execute(
            "SELECT metadata_json FROM memories WHERE id = ?", (rec.id,)
        ).fetchone()[0]
        assert c_row is not None
        assert c_row[2] == "committed"
        assert verify_salted_commitment(c_row[0], m_meta, c_row[1]) is True

        ev_occ = conn.execute(
            "SELECT occurred_at FROM memory_events WHERE memory_id = ?", (rec.id,)
        ).fetchone()[0]
        lc_from = conn.execute(
            "SELECT known_from FROM memory_lifecycle WHERE memory_id = ?", (rec.id,)
        ).fetchone()[0]
        assert ev_occ == lc_from

    # explain() succeeds on imported memory despite future observed_at!
    dst_store = await SQLiteMemoryStore.open(dst_path)
    try:
        receipt = await dst_store.explain(scope, rec.id)
        assert receipt.memory is not None and receipt.memory.id == rec.id

        # MEDIUM-9: locally forgotten memory utility is NOT overwritten on re-import!
        await dst_store.forget(scope, rec.id, reason="local forget")
    finally:
        await dst_store.close()

    reimport_bundle = copy.deepcopy(bundle)
    reimport_bundle["body"]["utility"][0]["alpha_milli"] = 99_000
    reimport_bundle["body_sha256"] = canonical_sha256(reimport_bundle["body"])
    with closing(sqlite3.connect(dst_path)) as conn:
        import_bundle(conn, scope, reimport_bundle, trust_ledger=True)
        alpha_after = conn.execute(
            "SELECT alpha FROM memory_utility WHERE memory_id = ?", (rec.id,)
        ).fetchone()[0]
        assert float(alpha_after) < 1.0  # Still 0.001, NOT overwritten with 99.0!

        # HIGH-5: owner-protected block cannot be overwritten without matching caller_agent_id.
        upsert_block(
            conn,
            scope,
            "owned-blk",
            "original value",
            owner_agent_id="agent-owner",
        )
        blk_bundle = copy.deepcopy(bundle)
        blk_bundle["body"]["blocks"] = [
            {
                "label": "owned-blk",
                "value": "hijacked value",
                "description": "",
                "char_limit": 500,
                "read_only": False,
                "version": 1,
                "updated_at": "2026-07-01T00:00:00.000000Z",
            }
        ]
        blk_bundle["body_sha256"] = canonical_sha256(blk_bundle["body"])
        # F1.3: an unsigned bundle never overwrites an existing differing block.
        skipped_rep = import_bundle(conn, scope, blk_bundle)
        assert skipped_rep.blocks_skipped == 1
        # overwrite_blocks bypasses only the unsigned gate; owner check still applies.
        with pytest.raises(BundleError, match="owner-protected"):
            import_bundle(conn, scope, blk_bundle, overwrite_blocks=True)
        # Matching caller_agent_id succeeds.
        ok_blk_rep = import_bundle(
            conn,
            scope,
            blk_bundle,
            caller_agent_id="agent-owner",
            overwrite_blocks=True,
        )
        assert ok_blk_rep.blocks_imported == 1


def test_restrict_bundle_file_permissions_rejects_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "export.json"
    target.write_text("{}", encoding="utf-8")

    # Symlink rejected on all platforms
    monkeypatch.setattr(Path, "is_symlink", lambda self: True)
    with pytest.raises(BundleError, match="symlink"):
        restrict_bundle_file_permissions(target)
    monkeypatch.undo()


@pytest.mark.skipif(
    os.name != "nt",
    reason="Windows-only: requires WindowsPath and ctypes WinDLL SID lookup",
)
def test_restrict_bundle_file_permissions_uses_sid_on_nt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "export.json"
    target.write_text("{}", encoding="utf-8")

    # Verify Windows path resolves System32\icacls.exe, passes /L, *S-...:F, timeout=15
    captured: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> Any:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(portable_mod.os, "name", "nt")
    monkeypatch.setattr(
        portable_mod, "_current_windows_user_sid", lambda: "S-1-5-21-12345-67890-1001"
    )
    monkeypatch.setattr(portable_mod.subprocess, "run", fake_run)
    restrict_bundle_file_permissions(target)

    cmd = captured["cmd"]
    assert cmd[0].lower().endswith(os.path.join("system32", "icacls.exe"))
    assert "/L" in cmd
    assert "*S-1-5-21-12345-67890-1001:F" in cmd
    assert captured["kwargs"].get("timeout") == 15


# ---------------------------------------------------------------------------
# 11. fingerprint.py: locality-sensitive 16,384-bit SimHash & input validation
# ---------------------------------------------------------------------------


def test_fingerprint_locality_sensitivity_empty_and_validation() -> None:
    assert _FINGERPRINT_BYTES == 2048
    assert fingerprint_similarity("", "") == 1.0
    assert fingerprint_similarity("   ", "   ") == 1.0
    assert (
        fingerprint_similarity("deploy postgres database", "deploy postgres database")
        == 1.0
    )

    similar = fingerprint_similarity(
        "deploy postgres database", "deploy postgres server"
    )
    unrelated = fingerprint_similarity(
        "deploy postgres database", "banana origami festival"
    )
    assert similar > unrelated + 0.15
    assert similar > 0.65
    assert 0.35 <= unrelated <= 0.65

    for bad in (None, 123, b"bytes", ["list"]):
        with pytest.raises(ValidationError):
            fingerprint_similarity(bad, "ok")  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            fingerprint_similarity("ok", bad)  # type: ignore[arg-type]
