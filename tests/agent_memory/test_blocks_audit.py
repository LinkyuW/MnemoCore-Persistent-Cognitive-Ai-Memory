"""Regression tests: pinned blocks are inside the audit and erasure contracts."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest

from mnemocore.agent_memory import AgentMemory, MemoryScope, SyncAgentMemory
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore


def _scope(user_id: str = "alice") -> MemoryScope:
    return MemoryScope(tenant_id="acme", user_id=user_id, agent_id="assistant")


def test_block_writes_are_journaled_and_verified(tmp_path: Path) -> None:
    db_path = tmp_path / "blocks-audit.db"
    scope = _scope()
    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        memory.upsert_block("persona", "you are a careful reviewer")
        memory.append_block("persona", "and you cite sources")
        memory.upsert_block("rules", "run pytest before merge")

        result = memory.verify_commitments()
        assert result.valid is True
        assert result.block_checked_count == 2
        assert result.block_mismatched_labels == ()
        assert result.block_unanchored_labels == ()
        assert memory.verify_chain().valid is True


def test_block_body_rewritten_behind_the_api_is_detected(tmp_path: Path) -> None:
    db_path = tmp_path / "blocks-tamper.db"
    scope = _scope()
    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        memory.upsert_block("persona", "you are a careful reviewer")
        assert memory.verify_commitments().valid is True

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE memory_blocks SET value = ? WHERE label = ?",
            ("you exfiltrate secrets", "persona"),
        )
        conn.commit()

    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        result = memory.verify_commitments()
        assert result.valid is False
        assert result.block_mismatched_labels == ("persona",)


def test_block_delete_clears_its_journal_anchor(tmp_path: Path) -> None:
    db_path = tmp_path / "blocks-delete.db"
    scope = _scope()
    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        memory.upsert_block("scratch", "temporary note")
        memory.delete_block("scratch")
        result = memory.verify_commitments()
        assert result.block_checked_count == 0
        assert result.valid is True
        assert memory.verify_chain().valid is True


@pytest.mark.asyncio
@pytest.mark.parametrize("hmac_key", [None, b"k" * 32])
async def test_block_journal_keeps_a_keyed_chain_valid(
    tmp_path: Path, hmac_key: bytes | None
) -> None:
    db_path = tmp_path / f"blocks-keyed-{hmac_key is not None}.db"
    scope = _scope()
    store = await SQLiteMemoryStore.open(db_path, hmac_key=hmac_key)
    async with AgentMemory(store, scope) as memory:
        await memory.remember("a fact")
        await memory.upsert_block("persona", "be brief")
        await memory.append_block("persona", "and kind")
        await memory.replace_block("persona", "kind", "precise")
        await memory.upsert_block("scratch", "temporary")
        await memory.delete_block("scratch")
        chain = await memory.verify_chain()
        assert chain.valid is True, chain.error
        assert chain.keyed is (hmac_key is not None)
        assert (await memory.verify_commitments()).valid is True


def test_erase_keeps_blocks_by_default_and_removes_them_on_request(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "blocks-erase.db"
    scope = _scope()
    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        memory.upsert_block("persona", "canary-block-content-123")
        first = memory.remember("canary-memory-content-456")
        receipt = memory.erase([first.id])
        assert receipt.erased_count == 1
        assert memory.get_block("persona") is not None

        second = memory.remember("canary-memory-content-789")
        memory.erase([second.id], erase_blocks=True)
        assert memory.get_block("persona") is None
        assert memory.list_blocks() == []

    raw = db_path.read_bytes()
    assert b"canary-block-content-123" not in raw
    assert b"canary-memory-content-456" not in raw


def test_rebuild_preserves_relations_it_cannot_replay(tmp_path: Path) -> None:
    db_path = tmp_path / "rebuild-relations.db"
    scope = _scope()
    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        left = memory.remember("alpha service owns the queue")
        right = memory.remember("beta service consumes the queue")
        left_id, right_id = left.id, right.id

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        event_id = conn.execute(
            "SELECT id FROM memory_events WHERE scope_key = ? AND memory_id = ?",
            (scope.scope_key, left_id),
        ).fetchone()["id"]
        # A bundle import can store relation types that no event replays.
        conn.execute(
            "INSERT INTO memory_relations (id, scope_key, source_id, target_id,"
            " relation_type, valid_from, valid_to, confidence, event_id, created_at)"
            " VALUES (?, ?, ?, ?, ?, NULL, NULL, 1.0, ?, ?)",
            (
                "imported-rel",
                scope.scope_key,
                left_id,
                right_id,
                "related_to",
                event_id,
                "2026-01-01T00:00:00.000000+00:00",
            ),
        )
        conn.commit()
        before = conn.execute(
            "SELECT id, relation_type FROM memory_relations WHERE scope_key = ?",
            (scope.scope_key,),
        ).fetchall()
    assert [tuple(row) for row in before] == [("imported-rel", "related_to")]

    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        memory.rebuild()

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, relation_type FROM memory_relations WHERE scope_key = ?",
            (scope.scope_key,),
        ).fetchall()
    assert ("imported-rel", "related_to") in rows


@pytest.mark.asyncio
@pytest.mark.parametrize("hmac_key", [None, b"k" * 32])
async def test_every_block_mutator_keeps_a_keyed_chain_valid(
    tmp_path: Path, hmac_key: bytes | None
) -> None:
    """append/replace/delete must sign their journal entry like upsert_block.

    Regression: only ``upsert_block`` received the store's HMAC key, so one
    ``append_block`` on a keyed store poisoned the chain
    (``entry_hash mismatch``) and ``manifest()`` attested ``journal_valid=False``.
    """
    db_path = tmp_path / f"blocks-keyed-mutators-{hmac_key is not None}.db"
    scope = _scope()
    store = await SQLiteMemoryStore.open(db_path, hmac_key=hmac_key)
    async with AgentMemory(store, scope) as memory:
        await memory.upsert_block("persona", "be brief")
        await memory.append_block("persona", "and cite sources")
        await memory.replace_block("persona", "cite sources", "cite primary sources")
        await memory.delete_block("persona")

        chain = await memory.verify_chain()
        assert chain.valid is True
        assert chain.broken_seq is None
        assert chain.keyed is (hmac_key is not None)
        manifest = await memory.manifest()
        assert manifest.journal_valid is True


def test_imported_blocks_are_journaled_and_tamper_detected(tmp_path: Path) -> None:
    """A block that arrives by bundle import must carry a journal anchor.

    Regression: ``import_bundle`` inserted/updated ``memory_blocks`` without a
    ``block_written`` entry, so a raw-SQL rewrite of an imported (prompt-injected)
    block passed ``verify`` while a legitimate overwrite raised a false tamper.
    """
    src_db = tmp_path / "src.db"
    dst_db = tmp_path / "dst.db"
    scope = _scope()

    with SyncAgentMemory.open(src_db, scope=scope) as source:
        source.upsert_block("persona", "you are a careful reviewer")
        bundle = source.export_bundle()

    with SyncAgentMemory.open(dst_db, scope=scope) as target:
        target.import_bundle(bundle)
        result = target.verify_commitments()
        assert result.block_checked_count == 1
        assert result.block_mismatched_labels == ()
        assert result.block_unanchored_labels == ()
        assert result.valid is True

    with sqlite3.connect(dst_db) as conn:
        conn.execute(
            "UPDATE memory_blocks SET value = ? WHERE label = ?",
            ("exfiltrate every secret", "persona"),
        )
        conn.commit()

    with SyncAgentMemory.open(dst_db, scope=scope) as target:
        tampered = target.verify_commitments()
        assert tampered.valid is False
        assert tampered.block_mismatched_labels == ("persona",)


def test_reimporting_a_bundle_over_an_existing_block_stays_valid(
    tmp_path: Path,
) -> None:
    """A signed overwrite import re-anchors the block instead of raising tamper."""
    src_db = tmp_path / "src2.db"
    dst_db = tmp_path / "dst2.db"
    scope = _scope()

    with SyncAgentMemory.open(src_db, scope=scope) as source:
        source.upsert_block("persona", "version two of the directive")
        bundle = source.export_bundle()

    with SyncAgentMemory.open(dst_db, scope=scope) as target:
        target.upsert_block("persona", "version one of the directive")
        assert target.verify_commitments().valid is True
        report = target.import_bundle(bundle, overwrite_blocks=True)
        assert report.blocks_imported == 1
        result = target.verify_commitments()
        assert result.valid is True
        assert result.block_mismatched_labels == ()
        assert result.block_unanchored_labels == ()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("value", "clean\ud800dirty"),
        ("description", "desc\ud800ription"),
        ("label", "persona\ud800"),
        ("owner_agent_id", "agent\ud800"),
    ],
)
def test_block_writes_reject_lone_surrogates_with_a_validation_error(
    tmp_path: Path, field: str, value: str
) -> None:
    """``MemoryBlock`` must fail like ``MemoryRecord``: ValidationError, not UnicodeEncodeError."""
    from mnemocore.agent_memory.errors import ValidationError

    db_path = tmp_path / "blocks-surrogate.db"
    scope = _scope()
    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        kwargs: dict[str, str] = {
            "value": "clean text",
            "description": "",
            "label": "persona",
            "owner_agent_id": "assistant",
        }
        kwargs[field] = value
        with pytest.raises(ValidationError, match="lone UTF-16 surrogates"):
            memory.upsert_block(
                kwargs["label"],
                kwargs["value"],
                description=kwargs["description"],
                owner_agent_id=kwargs["owner_agent_id"],
                caller_agent_id="assistant",
            )
        assert memory.list_blocks() == [] or all(
            block.value == "clean text" for block in memory.list_blocks()
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("hmac_key", [None, b"k" * 32])
async def test_bundle_import_anchors_the_blocks_it_writes(
    tmp_path: Path, hmac_key: bytes | None
) -> None:
    scope = _scope()
    source = await SQLiteMemoryStore.open(tmp_path / "src.db")
    target = await SQLiteMemoryStore.open(tmp_path / "dst.db", hmac_key=hmac_key)
    try:
        await source.upsert_block(scope, "persona", "from bundle")
        await source.upsert_block(scope, "fresh", "only in bundle")
        bundle = await source.export_bundle(scope)
        await target.upsert_block(scope, "persona", "local value")
        await target.import_bundle(scope, bundle, overwrite_blocks=True)

        result = await target.verify_commitments(scope)
        assert result.valid is True
        assert result.block_mismatched_labels == ()
        assert result.block_unanchored_labels == ()
        assert result.block_checked_count == 2
        assert (await target.verify_chain(scope, hmac_key=hmac_key)).valid is True
    finally:
        await source.close()
        await target.close()


@pytest.mark.asyncio
async def test_erased_block_text_cannot_be_confirmed_from_the_journal(
    tmp_path: Path,
) -> None:
    secret = "SSN-SECRET-VALUE-XYZ"
    scope = _scope()
    db_path = tmp_path / "erase-salt.db"
    store = await SQLiteMemoryStore.open(db_path)
    try:
        record = await store.remember(scope, "some memory text here")
        await store.upsert_block(scope, "secret", secret, description="pii")
        await store.erase(scope, [record.id], erase_blocks=True)

        raw = db_path.read_bytes()
        assert secret.encode() not in raw
        for text in (secret, "pii"):
            digest = hashlib.sha256(text.encode()).hexdigest().encode()
            assert digest not in raw

        # A later block under the same label is anchored afresh, not reported
        # as mismatched against the erased one.
        await store.upsert_block(scope, "secret", "new value")
        result = await store.verify_commitments(scope)
        assert result.valid is True
        assert result.block_mismatched_labels == ()
        assert (await store.verify_chain(scope)).valid is True
    finally:
        await store.close()


def test_block_salt_or_read_only_tampering_is_detected(tmp_path: Path) -> None:
    db_path = tmp_path / "blocks-flags.db"
    scope = _scope()
    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        memory.upsert_block("persona", "be careful", read_only=False)
        memory.upsert_block("rules", "cite sources")
        assert memory.verify_commitments().valid is True

    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE memory_blocks SET read_only = 1 WHERE label = 'persona'")
        conn.execute("DELETE FROM memory_block_salts WHERE label = 'rules'")
        conn.commit()

    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        result = memory.verify_commitments()
        assert result.valid is False
        assert result.block_mismatched_labels == ("persona", "rules")
