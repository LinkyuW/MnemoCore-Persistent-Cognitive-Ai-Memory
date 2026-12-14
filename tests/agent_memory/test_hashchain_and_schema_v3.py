"""Tests for canonical JSON, hash-chained audit journal, manifest, and schema v3."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryScope,
    MemoryStatus,
    ValidationError,
)
from mnemocore.agent_memory.canonical import (
    canonical_dumps,
    canonical_loads,
    canonical_sha256,
)
from mnemocore.agent_memory.hashchain import (
    GENESIS,
    append_journal_entry,
    compute_entry_hash,
    generate_salt,
    journal_head,
    salted_commitment,
    verify_chain,
    verify_salted_commitment,
)
from mnemocore.agent_memory.manifest import (
    MANIFEST_FORMAT,
    StoreManifest,
    build_manifest,
    verify_manifest,
)
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.agent_memory.store import MemoryWrite

# ---------------------------------------------------------------------------
# Canonical JSON
# ---------------------------------------------------------------------------


def test_canonical_json_handles_finite_floats_and_negative_zero():
    assert canonical_dumps({"b": 1, "a": 2.5}) == '{"a":2.5,"b":1}'
    assert canonical_dumps(-0.0) == "0.0"
    assert canonical_sha256({"x": -0.0}) == canonical_sha256({"x": 0.0})
    assert canonical_loads('{"z": -0.0, "a": true}') == {"a": True, "z": 0.0}
    assert canonical_loads(b'{"k": 42}') == {"k": 42}


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_canonical_dumps_rejects_non_finite_floats(bad_value):
    with pytest.raises(ValidationError, match="non-finite"):
        canonical_dumps({"score": bad_value})


@pytest.mark.parametrize(
    "raw_json", ['{"a": 1, "a": 2}', '{"x": NaN}', '{"x": Infinity}']
)
def test_canonical_loads_rejects_duplicate_keys_and_non_finite_constants(raw_json):
    with pytest.raises(ValidationError):
        canonical_loads(raw_json)


def test_canonical_dumps_rejects_non_string_keys_and_unsupported_types():
    with pytest.raises(ValidationError, match="keys must be strings"):
        canonical_dumps({1: "one"})
    with pytest.raises(ValidationError, match="does not support"):
        canonical_dumps(object())


# ---------------------------------------------------------------------------
# Salted Commitments & Hash-Chained Audit Journal
# ---------------------------------------------------------------------------


def test_salted_commitment_is_domain_separated_and_salt_sensitive():
    salt_a = generate_salt()
    salt_b = generate_salt()
    assert salt_a != salt_b
    digest_a = salted_commitment(salt_a, "sensitive memory text")
    digest_b = salted_commitment(salt_b, "sensitive memory text")
    assert digest_a != digest_b
    assert verify_salted_commitment(salt_a, "sensitive memory text", digest_a)
    assert not verify_salted_commitment(salt_b, "sensitive memory text", digest_a)
    assert not verify_salted_commitment(salt_a, "tampered text", digest_a)


@pytest.mark.asyncio
async def test_writes_populate_commitments_and_valid_per_scope_hash_chain(tmp_path):
    db_path = tmp_path / "journal.db"
    scope_a = MemoryScope(user_id="alice", agent_id="planner", project_id="core")
    scope_b = MemoryScope(user_id="bob", agent_id="planner", project_id="core")

    async with await AgentMemory.open(db_path, scope=scope_a) as mem_a:
        rec1 = await mem_a.remember("Launch window opens Tuesday", kind=MemoryKind.FACT)
        batch = await mem_a.remember_many(
            (MemoryWrite("Batch observation one", MemoryKind.OBSERVATION, 0.9),)
        )
        rec2 = await mem_a.supersede(
            rec1.id,
            "Launch window opens Wednesday",
            effective_at="2026-07-20T00:00:00Z",
            reason="rescheduled",
        )
        await mem_a.forget(batch[0].id, reason="obsolete secret phrase")

    async with await AgentMemory.open(db_path, scope=scope_b) as mem_b:
        await mem_b.remember("Completely separate tenant note")

    with closing(sqlite3.connect(db_path)) as conn:
        res_a = verify_chain(conn, scope_a.scope_key)
        res_b = verify_chain(conn, scope_b.scope_key)
        assert res_a.valid is True
        assert res_a.entry_count == 4
        assert res_a.head_seq == 4
        assert res_a.head_hash != GENESIS

        assert res_b.valid is True
        assert res_b.entry_count == 1
        assert res_b.head_seq == 1
        assert res_b.head_hash != res_a.head_hash

        # Audit journal must be strictly content-free and salt-free.
        journal_rows = conn.execute(
            "SELECT payload_json, commitment FROM audit_journal WHERE scope_key = ?",
            (scope_a.scope_key,),
        ).fetchall()
        joined_payloads = "\n".join(str(r[0]) for r in journal_rows)
        assert "Launch window" not in joined_payloads
        assert "Batch observation" not in joined_payloads
        assert "obsolete secret phrase" not in joined_payloads

        salts = [
            row[0]
            for row in conn.execute(
                "SELECT content_salt FROM memory_commitments WHERE scope_key = ?",
                (scope_a.scope_key,),
            ).fetchall()
        ]
        assert len(salts) == 3  # rec1, batch[0], rec2
        for salt in salts:
            assert salt not in joined_payloads

        # Verify replacement commitment matches content.
        row = conn.execute(
            "SELECT content_salt, content_hash FROM memory_commitments WHERE memory_id = ?",
            (rec2.id,),
        ).fetchone()
        assert row is not None
        assert verify_salted_commitment(row[0], "Launch window opens Wednesday", row[1])

        # Immutability triggers reject direct UPDATE/DELETE on audit_journal.
        with pytest.raises(sqlite3.IntegrityError, match="audit_journal is immutable"):
            conn.execute(
                "UPDATE audit_journal SET event_type = 'tampered' WHERE scope_key = ?",
                (scope_a.scope_key,),
            )
        with pytest.raises(sqlite3.IntegrityError, match="audit_journal is immutable"):
            conn.execute(
                "DELETE FROM audit_journal WHERE scope_key = ?",
                (scope_a.scope_key,),
            )


@pytest.mark.asyncio
async def test_verify_chain_detects_tampering_and_sequence_gaps(tmp_path):
    db_path = tmp_path / "tamper.db"
    scope = MemoryScope(user_id="alice", agent_id="auditor")

    async with await AgentMemory.open(db_path, scope=scope) as memory:
        await memory.remember("First entry")
        await memory.remember("Second entry")
        await memory.remember("Third entry")

    # Tamper payload on seq=2 by temporarily dropping immutability trigger.
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("DROP TRIGGER trg_audit_journal_immutable_update")
        conn.execute(
            "UPDATE audit_journal SET payload_json = '{\"tampered\":true}' "
            "WHERE scope_key = ? AND seq = 2",
            (scope.scope_key,),
        )
        conn.commit()
        broken = verify_chain(conn, scope.scope_key)
        assert broken.valid is False
        assert broken.broken_seq == 2
        assert broken.error is not None and "entry_hash mismatch" in broken.error

    # Tamper via deletion (sequence gap).
    db_path_gap = tmp_path / "gap.db"
    async with await AgentMemory.open(db_path_gap, scope=scope) as memory:
        await memory.remember("Alpha")
        await memory.remember("Beta")

    with closing(sqlite3.connect(db_path_gap)) as conn:
        conn.execute("DROP TRIGGER trg_audit_journal_immutable_delete")
        conn.execute(
            "DELETE FROM audit_journal WHERE scope_key = ? AND seq = 1",
            (scope.scope_key,),
        )
        conn.commit()
        gap_result = verify_chain(conn, scope.scope_key)
        assert gap_result.valid is False
        assert gap_result.broken_seq == 2
        assert gap_result.error is not None and "sequence gap" in gap_result.error


# ---------------------------------------------------------------------------
# Provable Forgetting: erase() destroys salt & utility while chain stays valid
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_erase_destroys_salt_and_utility_while_preserving_valid_hash_chain(
    tmp_path,
):
    db_path = tmp_path / "provable-erase.db"
    local = MemoryScope(user_id="alice", agent_id="privacy")
    foreign = MemoryScope(user_id="bob", agent_id="privacy")

    store = await SQLiteMemoryStore.open(db_path)
    secret = await store.remember(local, "canary-cryptographic-forget-token-xyz")
    kept = await store.remember(local, "retained local memory")
    foreign_rec = await store.remember(foreign, "foreign untouched memory")

    # Seed utility/context/observation rows for both local and foreign scopes.
    with closing(sqlite3.connect(db_path)) as conn:
        salt_row = conn.execute(
            "SELECT content_salt, content_hash FROM memory_commitments WHERE memory_id = ?",
            (secret.id,),
        ).fetchone()
        assert salt_row is not None
        original_salt, original_commitment = str(salt_row[0]), str(salt_row[1])

        now_ts = "2026-07-15T00:00:00.000000Z"
        for mem_id, sc in ((secret.id, local), (foreign_rec.id, foreign)):
            conn.execute(
                "INSERT INTO memory_utility (memory_id, scope_key, updated_at) VALUES (?, ?, ?)",
                (mem_id, sc.scope_key, now_ts),
            )
            conn.execute(
                """
                INSERT INTO memory_utility_context (
                    memory_id, scope_key, situation_key, model_id, agent_id, updated_at
                ) VALUES (?, ?, '', 'model-a', 'agent-1', ?)
                """,
                (mem_id, sc.scope_key, now_ts),
            )
            conn.execute(
                """
                INSERT INTO memory_outcome_observations (
                    id, scope_key, memory_id, task_id, outcome, source, created_at
                ) VALUES (?, ?, ?, 'task-1', 'helped', 'counterfactual', ?)
                """,
                (f"obs-{mem_id}", sc.scope_key, mem_id, now_ts),
            )
        conn.commit()

    receipt = await store.erase(local, [secret.id])
    await store.close()

    assert receipt.erased_count == 1
    assert receipt.retained_count == 1
    assert receipt.journal_seq == 3  # 2 remembers + 1 erased
    assert receipt.journal_hash is not None

    # Physical file contains neither plaintext canary nor destroyed salt.
    raw = db_path.read_bytes()
    assert b"canary-cryptographic-forget-token-xyz" not in raw
    assert original_salt.encode("utf-8") not in raw

    with closing(sqlite3.connect(db_path)) as conn:
        # Hash chain remains 100% valid before & after erasure!
        chain_local = verify_chain(conn, local.scope_key)
        chain_foreign = verify_chain(conn, foreign.scope_key)
        assert chain_local.valid is True
        assert chain_local.entry_count == 3
        assert chain_local.head_seq == receipt.journal_seq
        assert chain_local.head_hash == receipt.journal_hash
        assert chain_foreign.valid is True
        assert chain_foreign.entry_count == 1

        # Historical commitment digest remains in audit_journal without salt.
        committed_in_journal = conn.execute(
            "SELECT commitment FROM audit_journal WHERE scope_key = ? AND seq = 1",
            (local.scope_key,),
        ).fetchone()[0]
        assert committed_in_journal == original_commitment

        # Local commitment + utility rows for erased memory are gone; kept & foreign remain.
        for table in (
            "memory_commitments",
            "memory_utility",
            "memory_utility_context",
            "memory_outcome_observations",
        ):
            assert (
                conn.execute(
                    f"SELECT count(*) FROM {table} WHERE memory_id = ?",
                    (secret.id,),
                ).fetchone()[0]
                == 0
            )
        assert (
            conn.execute(
                "SELECT count(*) FROM memory_commitments WHERE memory_id = ?",
                (kept.id,),
            ).fetchone()[0]
            == 1
        )
        assert (
            conn.execute(
                "SELECT count(*) FROM memory_utility WHERE memory_id = ?",
                (foreign_rec.id,),
            ).fetchone()[0]
            == 1
        )


# ---------------------------------------------------------------------------
# Content-Free Self-Hashing Manifest & Rebuild Salt Preservation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_content_free_manifest_self_hash_and_tamper_detection(tmp_path):
    db_path = tmp_path / "manifest.db"
    scope = MemoryScope(user_id="alice", agent_id="ops")
    foreign = MemoryScope(user_id="bob", agent_id="ops")

    async with await AgentMemory.open(db_path, scope=scope) as memory:
        rec = await memory.remember("super-secret-content-never-in-manifest")
        await memory.forget(rec.id)
        await memory.remember("active-secret-content-never-in-manifest")

    async with await AgentMemory.open(db_path, scope=foreign) as other:
        await other.remember("foreign-only-content")

    with closing(sqlite3.connect(db_path)) as conn:
        manifest = build_manifest(conn, scope)
        assert isinstance(manifest, StoreManifest)
        assert manifest.format == MANIFEST_FORMAT
        assert manifest.schema_version == 3
        assert manifest.journal_valid is True
        assert manifest.journal_entry_count == 3
        assert manifest.memory_counts[MemoryStatus.ACTIVE.value] == 1
        assert manifest.memory_counts[MemoryStatus.FORGOTTEN.value] == 1
        assert manifest.commitment_count == 2
        assert verify_manifest(manifest) is True

        payload = manifest.to_dict()
        serialized = canonical_dumps(payload)
        assert "super-secret-content" not in serialized
        assert "active-secret-content" not in serialized
        assert "foreign-only-content" not in serialized
        assert verify_manifest(payload) is True

        tampered = dict(payload)
        tampered["commitment_count"] = 999
        assert verify_manifest(tampered) is False

        bad_format = dict(payload)
        bad_format["format"] = "other-format-1"
        assert verify_manifest(bad_format) is False


@pytest.mark.asyncio
async def test_rebuild_preserves_commitments_salts_and_hash_chain(tmp_path):
    db_path = tmp_path / "rebuild-v3.db"
    scope = MemoryScope(user_id="alice", agent_id="builder")

    store = await SQLiteMemoryStore.open(db_path)
    rec = await store.remember(scope, "Preserve my salt across rebuild")

    with closing(sqlite3.connect(db_path)) as conn:
        before_commitment = conn.execute(
            "SELECT content_salt, content_hash FROM memory_commitments WHERE memory_id = ?",
            (rec.id,),
        ).fetchone()
        before_head = journal_head(conn, scope.scope_key)

    rebuilt = await store.rebuild(scope)
    assert rebuilt == 1
    await store.close()

    with closing(sqlite3.connect(db_path)) as conn:
        after_commitment = conn.execute(
            "SELECT content_salt, content_hash FROM memory_commitments WHERE memory_id = ?",
            (rec.id,),
        ).fetchone()
        after_head = journal_head(conn, scope.scope_key)
        assert after_commitment == before_commitment
        assert after_head == before_head
        assert verify_chain(conn, scope.scope_key).valid is True


@pytest.mark.asyncio
async def test_scope_guard_triggers_reject_cross_scope_v3_table_inserts(tmp_path):
    db_path = tmp_path / "scope-guards.db"
    scope_a = MemoryScope(user_id="alice", agent_id="ops")
    scope_b = MemoryScope(user_id="bob", agent_id="ops")

    store = await SQLiteMemoryStore.open(db_path)
    rec_a = await store.remember(scope_a, "Owned by scope A")
    await store.close()

    with closing(sqlite3.connect(db_path)) as conn:
        with pytest.raises(
            sqlite3.IntegrityError, match="memory_utility scope mismatch"
        ):
            conn.execute(
                "INSERT INTO memory_utility (memory_id, scope_key, updated_at) "
                "VALUES (?, ?, '2026-07-15T00:00:00.000000Z')",
                (rec_a.id, scope_b.scope_key),
            )
        with pytest.raises(
            sqlite3.IntegrityError, match="memory_utility_context scope mismatch"
        ):
            conn.execute(
                "INSERT INTO memory_utility_context (memory_id, scope_key, updated_at) "
                "VALUES (?, ?, '2026-07-15T00:00:00.000000Z')",
                (rec_a.id, scope_b.scope_key),
            )
        with pytest.raises(
            sqlite3.IntegrityError, match="memory_outcome_observations scope mismatch"
        ):
            conn.execute(
                "INSERT INTO memory_outcome_observations "
                "(id, scope_key, memory_id, task_id, outcome, source, created_at) "
                "VALUES ('bad-obs', ?, ?, 't1', 'helped', 'online', '2026-07-15T00:00:00.000000Z')",
                (scope_b.scope_key, rec_a.id),
            )


def test_py_typed_marker_exists():
    marker = Path(__file__).resolve().parents[2] / "src" / "mnemocore" / "py.typed"
    assert marker.is_file()


def test_append_journal_entry_genesis_and_chaining_direct():
    with closing(sqlite3.connect(":memory:")) as conn:
        from mnemocore.agent_memory.schema import initialize_or_migrate

        initialize_or_migrate(conn, Path(":memory:"))
        assert journal_head(conn, "scope-1") == (0, GENESIS)
        e1 = append_journal_entry(
            conn,
            scope_key="scope-1",
            event_type="remembered",
            memory_id="m1",
            commitment="abc123",
            payload={"count": 1},
        )
        e2 = append_journal_entry(
            conn,
            scope_key="scope-1",
            event_type="forgotten",
            memory_id="m1",
            commitment="abc123",
            payload={"count": 1},
        )
        assert e1.seq == 1
        assert e1.prev_hash == GENESIS
        assert e2.seq == 2
        assert e2.prev_hash == e1.entry_hash
        assert journal_head(conn, "scope-1") == (2, e2.entry_hash)
        res = verify_chain(conn, "scope-1")
        assert res.valid is True
        assert res.entry_count == 2


def test_non_ascii_tampered_digests_return_false_without_type_error():
    """M5: Non-ASCII tampered digests must return invalid/False instead of TypeError."""
    salt = generate_salt()
    assert verify_salted_commitment(salt, "hello", "é" * 64) is False
    assert verify_salted_commitment(salt, "hello", "not-hex") is False

    with closing(sqlite3.connect(":memory:")) as conn:
        from mnemocore.agent_memory.schema import initialize_or_migrate

        initialize_or_migrate(conn, Path(":memory:"))
        e1 = append_journal_entry(
            conn,
            scope_key="scope-nonascii",
            event_type="remembered",
            memory_id="m1",
            commitment="abc123",
            payload={"count": 1},
        )
        assert e1.seq == 1

        manifest = build_manifest(conn, "scope-nonascii")
        tampered_manifest = dict(manifest.to_dict())
        tampered_manifest["manifest_hash"] = "ü" * 64
        assert verify_manifest(tampered_manifest) is False

        # Drop triggers temporarily to inject non-ASCII entry_hash and prev_hash tampering.
        conn.execute("DROP TRIGGER trg_audit_journal_immutable_update")
        conn.execute(
            "UPDATE audit_journal SET entry_hash = ? WHERE scope_key = 'scope-nonascii' AND seq = 1",
            ("ä" * 64,),
        )
        bad_entry = verify_chain(conn, "scope-nonascii")
        assert bad_entry.valid is False
        assert bad_entry.broken_seq == 1

        conn.execute(
            "UPDATE audit_journal SET prev_hash = ? WHERE scope_key = 'scope-nonascii' AND seq = 1",
            ("ö" * 64,),
        )
        bad_prev = verify_chain(conn, "scope-nonascii")
        assert bad_prev.valid is False
        assert bad_prev.broken_seq == 1


@pytest.mark.asyncio
async def test_verify_chain_detects_dropped_triggers_and_tail_truncation(tmp_path):
    db_path = tmp_path / "triggers-anchor.db"
    scope = MemoryScope(user_id="alice", agent_id="auditor")

    async with await AgentMemory.open(db_path, scope=scope) as memory:
        await memory.remember("Entry 1")
        await memory.remember("Entry 2")
        await memory.remember("Entry 3")

    with closing(sqlite3.connect(db_path)) as conn:
        intact = verify_chain(conn, scope.scope_key)
        assert intact.valid is True
        expected_head = intact.head_hash

        assert (
            verify_chain(conn, scope.scope_key, expected_head_hash=expected_head).valid
            is True
        )
        assert (
            verify_chain(conn, scope.scope_key, expected_head_hash="é" * 64).valid
            is False
        )

        # Dropping an immutability trigger without mutating rows must fail verify_chain().
        conn.execute("DROP TRIGGER trg_audit_journal_immutable_delete")
        conn.commit()
        missing_trig = verify_chain(conn, scope.scope_key)
        assert missing_trig.valid is False
        assert missing_trig.error is not None
        assert "trg_audit_journal_immutable_delete" in missing_trig.error

        # Bypass trigger check and truncate the tail entry: head anchor detects it!
        conn.execute(
            "DELETE FROM audit_journal WHERE scope_key = ? AND seq = 3",
            (scope.scope_key,),
        )
        conn.commit()
        assert verify_chain(conn, scope.scope_key, verify_triggers=False).valid is True
        truncated = verify_chain(
            conn,
            scope.scope_key,
            expected_head_hash=expected_head,
            verify_triggers=False,
        )
        assert truncated.valid is False
        assert truncated.error is not None and "head_hash mismatch" in truncated.error


def test_hmac_keyed_audit_chain_rejects_unkeyed_and_forged_entries():
    secret_key = b"audit-hmac-key-2026"
    with closing(sqlite3.connect(":memory:")) as conn:
        from mnemocore.agent_memory.schema import initialize_or_migrate

        initialize_or_migrate(conn, Path(":memory:"))
        e1 = append_journal_entry(
            conn,
            scope_key="scope-hmac",
            event_type="remembered",
            memory_id="m1",
            commitment="abc123",
            payload={"count": 1},
            hmac_key=secret_key,
        )
        e2 = append_journal_entry(
            conn,
            scope_key="scope-hmac",
            event_type="reinforced",
            memory_id="m1",
            commitment="abc123",
            payload={"count": 2},
            hmac_key=secret_key,
        )
        assert verify_chain(conn, "scope-hmac", hmac_key=secret_key).valid is True
        assert verify_chain(conn, "scope-hmac").valid is False
        assert verify_chain(conn, "scope-hmac", hmac_key="wrong-key").valid is False

        # An attacker who drops triggers and computes an unkeyed SHA-256 entry cannot pass HMAC check.
        conn.execute("DROP TRIGGER trg_audit_journal_immutable_update")
        forged_hash = compute_entry_hash(
            scope_key="scope-hmac",
            seq=2,
            entry_id=e2.entry_id,
            event_type="forged",
            memory_id="m1",
            commitment="abc123",
            payload={"count": 999},
            prev_hash=e1.entry_hash,
            created_at=e2.created_at,
        )
        conn.execute(
            "UPDATE audit_journal SET event_type = 'forged', payload_json = '{\"count\":999}', "
            "entry_hash = ? WHERE scope_key = 'scope-hmac' AND seq = 2",
            (forged_hash,),
        )
        forged = verify_chain(
            conn,
            "scope-hmac",
            hmac_key=secret_key,
            verify_triggers=False,
        )
        assert forged.valid is False
        assert forged.broken_seq == 2
        assert forged.error is not None and "entry_hash mismatch" in forged.error


# ---------------------------------------------------------------------------
# P1-7: chain-strength audit — keyed reporting, trigger-presence PoC, anchors
# ---------------------------------------------------------------------------


def test_verify_chain_reports_keyed_flag_in_both_modes():
    with closing(sqlite3.connect(":memory:")) as conn:
        from mnemocore.agent_memory.schema import initialize_or_migrate

        initialize_or_migrate(conn, Path(":memory:"))
        append_journal_entry(
            conn,
            scope_key="scope-flag",
            event_type="remembered",
            memory_id="m1",
            payload={"n": 1},
        )
        conn.commit()

        unkeyed = verify_chain(conn, "scope-flag")
        assert unkeyed.valid is True
        assert unkeyed.keyed is False
        assert unkeyed.truncated is False

        # An unkeyed chain must NOT pass keyed verification, and must say keyed=True.
        keyed_view = verify_chain(conn, "scope-flag", hmac_key=b"some-key")
        assert keyed_view.valid is False
        assert keyed_view.keyed is True


def test_verify_chain_keyed_mode_reports_keyed_true_and_wrong_key_fails():
    with closing(sqlite3.connect(":memory:")) as conn:
        from mnemocore.agent_memory.schema import initialize_or_migrate

        initialize_or_migrate(conn, Path(":memory:"))
        append_journal_entry(
            conn,
            scope_key="scope-flag2",
            event_type="remembered",
            memory_id="m1",
            payload={"n": 1},
            hmac_key=b"secret-key",
        )
        conn.commit()

        ok = verify_chain(conn, "scope-flag2", hmac_key=b"secret-key")
        assert ok.valid is True
        assert ok.keyed is True
        assert ok.truncated is False

        wrong = verify_chain(conn, "scope-flag2", hmac_key=b"wrong-key")
        assert wrong.valid is False
        assert wrong.keyed is True
        assert wrong.broken_seq == 1


def test_db_writer_rewrite_with_rehashed_rows_fails_trigger_check():
    """P1-7 PoC: a DB-write attacker drops both immutability triggers, rewrites a
    row, and re-hashes the chain so the rows alone verify — verify_chain() must
    still fail because the required triggers are gone."""
    with closing(sqlite3.connect(":memory:")) as conn:
        from mnemocore.agent_memory.schema import initialize_or_migrate

        initialize_or_migrate(conn, Path(":memory:"))
        e1 = append_journal_entry(
            conn,
            scope_key="scope-poc",
            event_type="remembered",
            memory_id="m1",
            payload={"n": 1},
        )
        e2 = append_journal_entry(
            conn,
            scope_key="scope-poc",
            event_type="remembered",
            memory_id="m2",
            payload={"n": 2},
        )
        e3 = append_journal_entry(
            conn,
            scope_key="scope-poc",
            event_type="remembered",
            memory_id="m3",
            payload={"n": 3},
        )
        conn.commit()

        # Attacker: drop both triggers, rewrite seq=2, re-chain hashes for seq 2..3.
        conn.execute("DROP TRIGGER trg_audit_journal_immutable_update")
        conn.execute("DROP TRIGGER trg_audit_journal_immutable_delete")
        conn.execute(
            "UPDATE audit_journal SET payload_json = '{\"n\":999}' "
            "WHERE scope_key = 'scope-poc' AND seq = 2"
        )
        rehashed_h2 = compute_entry_hash(
            scope_key="scope-poc",
            seq=2,
            entry_id=e2.entry_id,
            event_type="remembered",
            memory_id="m2",
            commitment=None,
            payload={"n": 999},
            prev_hash=e1.entry_hash,
            created_at=e2.created_at,
        )
        conn.execute(
            "UPDATE audit_journal SET entry_hash = ? "
            "WHERE scope_key = 'scope-poc' AND seq = 2",
            (rehashed_h2,),
        )
        rehashed_h3 = compute_entry_hash(
            scope_key="scope-poc",
            seq=3,
            entry_id=e3.entry_id,
            event_type="remembered",
            memory_id="m3",
            commitment=None,
            payload={"n": 3},
            prev_hash=rehashed_h2,
            created_at=e3.created_at,
        )
        conn.execute(
            "UPDATE audit_journal SET prev_hash = ?, entry_hash = ? "
            "WHERE scope_key = 'scope-poc' AND seq = 3",
            (rehashed_h2, rehashed_h3),
        )
        conn.commit()

        # The rows alone now form a perfectly valid unkeyed chain ...
        assert verify_chain(conn, "scope-poc", verify_triggers=False).valid is True
        # ... but default verification fails: the triggers were dropped.
        result = verify_chain(conn, "scope-poc")
        assert result.valid is False
        assert result.keyed is False
        assert result.error is not None
        assert "trg_audit_journal_immutable_update" in result.error
        assert "trg_audit_journal_immutable_delete" in result.error


def test_keyed_chain_defeats_rehash_attack_even_without_trigger_check():
    """P1-7 keyed PoC: an attacker without the HMAC key cannot re-hash a keyed
    chain, so verification fails even when the trigger check is bypassed."""
    with closing(sqlite3.connect(":memory:")) as conn:
        from mnemocore.agent_memory.schema import initialize_or_migrate

        initialize_or_migrate(conn, Path(":memory:"))
        key = b"chain-signing-key"
        e1 = append_journal_entry(
            conn,
            scope_key="scope-poc-keyed",
            event_type="remembered",
            memory_id="m1",
            payload={"n": 1},
            hmac_key=key,
        )
        e2 = append_journal_entry(
            conn,
            scope_key="scope-poc-keyed",
            event_type="remembered",
            memory_id="m2",
            payload={"n": 2},
            hmac_key=key,
        )
        conn.commit()

        conn.execute("DROP TRIGGER trg_audit_journal_immutable_update")
        conn.execute("DROP TRIGGER trg_audit_journal_immutable_delete")
        # Attacker recomputes with an UNKEYED sha256 (no key) — must not verify.
        forged = compute_entry_hash(
            scope_key="scope-poc-keyed",
            seq=2,
            entry_id=e2.entry_id,
            event_type="remembered",
            memory_id="m2",
            commitment=None,
            payload={"n": 999},
            prev_hash=e1.entry_hash,
            created_at=e2.created_at,
        )
        conn.execute(
            "UPDATE audit_journal SET payload_json = '{\"n\":999}', entry_hash = ? "
            "WHERE scope_key = 'scope-poc-keyed' AND seq = 2",
            (forged,),
        )
        conn.commit()

        res = verify_chain(conn, "scope-poc-keyed", hmac_key=key, verify_triggers=False)
        assert res.valid is False
        assert res.keyed is True
        assert res.broken_seq == 2
        assert res.error is not None and "entry_hash mismatch" in res.error
        # And with the trigger check enabled it fails as well.
        assert verify_chain(conn, "scope-poc-keyed", hmac_key=key).valid is False


def test_verify_chain_tail_truncation_and_anchor_detection():
    with closing(sqlite3.connect(":memory:")) as conn:
        from mnemocore.agent_memory.schema import initialize_or_migrate

        initialize_or_migrate(conn, Path(":memory:"))
        for idx in range(1, 4):
            append_journal_entry(
                conn,
                scope_key="scope-anchor",
                event_type="remembered",
                memory_id=f"m{idx}",
                payload={"n": idx},
            )
        conn.commit()

        intact = verify_chain(conn, "scope-anchor")
        assert intact.valid is True
        assert intact.entry_count == 3
        assert intact.head_seq == 3
        anchor_seq = intact.head_seq
        anchor_hash = intact.head_hash

        ok = verify_chain(
            conn,
            "scope-anchor",
            expected_head_seq=anchor_seq,
            expected_head_hash=anchor_hash,
        )
        assert ok.valid is True
        assert ok.truncated is False
        assert ok.keyed is False

        # Appending beyond the anchor is flagged (but is not "truncation").
        append_journal_entry(
            conn,
            scope_key="scope-anchor",
            event_type="remembered",
            memory_id="m4",
            payload={"n": 4},
        )
        conn.commit()
        extended = verify_chain(
            conn, "scope-anchor", expected_head_seq=anchor_seq, verify_triggers=False
        )
        assert extended.valid is False
        assert extended.truncated is False
        assert extended.error is not None and "extends beyond" in extended.error

        # Truncate the tail on a second scope.
        for idx in range(1, 4):
            append_journal_entry(
                conn,
                scope_key="scope-trunc",
                event_type="remembered",
                memory_id=f"m{idx}",
                payload={"n": idx},
            )
        conn.commit()
        head = verify_chain(conn, "scope-trunc")
        conn.execute("DROP TRIGGER trg_audit_journal_immutable_delete")
        conn.execute(
            "DELETE FROM audit_journal WHERE scope_key = 'scope-trunc' AND seq = 3"
        )
        conn.commit()

        # Without an anchor the truncated prefix still verifies (documented limit).
        assert verify_chain(conn, "scope-trunc", verify_triggers=False).valid is True

        truncated = verify_chain(
            conn,
            "scope-trunc",
            expected_head_seq=head.head_seq,
            expected_head_hash=head.head_hash,
            verify_triggers=False,
        )
        assert truncated.valid is False
        assert truncated.truncated is True
        assert truncated.entry_count == 2
        assert truncated.head_seq == 2
        assert "truncation" in (truncated.error or "")

        seq_only = verify_chain(
            conn, "scope-trunc", expected_head_seq=head.head_seq, verify_triggers=False
        )
        assert seq_only.valid is False
        assert seq_only.truncated is True

        hash_only = verify_chain(
            conn,
            "scope-trunc",
            expected_head_hash=head.head_hash,
            verify_triggers=False,
        )
        assert hash_only.valid is False
        assert hash_only.truncated is False
        assert "head_hash mismatch" in (hash_only.error or "")

        with pytest.raises(ValidationError, match="expected_head_seq"):
            verify_chain(conn, "scope-trunc", expected_head_seq=-1)
        with pytest.raises(ValidationError, match="expected_head_seq"):
            verify_chain(conn, "scope-trunc", expected_head_seq=True)


@pytest.mark.asyncio
async def test_keyed_store_chain_stays_valid_across_provenance_paths(tmp_path):
    """Regression: quarantine/restore/remember_derived wrote unkeyed entries."""
    key = b"store-chain-key"
    scope = MemoryScope(user_id="alice", agent_id="planner", project_id="keyed")
    store = await SQLiteMemoryStore.open(tmp_path / "keyed.db", hmac_key=key)
    try:
        source = await store.remember(scope, "Deploy freeze starts Friday")
        await store.quarantine(scope, source.id, reason="suspicious origin")
        await store.restore(scope, source.id, reason="verified by operator")
        await store.remember_derived(
            scope,
            "Summary: deploy freeze on Friday",
            source_memory_ids=[source.id],
        )

        keyed = await store.verify_chain(scope)
        assert keyed.keyed is True
        assert keyed.valid is True, keyed
        assert keyed.entry_count >= 4

        unkeyed_view = await store.verify_chain(scope, hmac_key=b"wrong-key")
        assert unkeyed_view.valid is False
    finally:
        await store.close()
