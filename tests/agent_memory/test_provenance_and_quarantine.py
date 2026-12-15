"""Tests for OWASP ASI06 provenance anti-laundering and quarantine forensics."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryConflictError,
    MemoryKind,
    MemoryNotFoundError,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    MemoryWrite,
    SyncAgentMemory,
    ValidationError,
)
from mnemocore.agent_memory.admission import AdmissionFilter
from mnemocore.agent_memory.hashchain import canonical_sha256
from mnemocore.agent_memory.portable import BUNDLE_FORMAT, _compute_bundle_hmac
from mnemocore.agent_memory.provenance import (
    MAX_QUARANTINE_REASON_LENGTH,
    DownstreamBlastRadius,
    Provenance,
    SourceTrust,
    compute_blast_radius,
    derive_provenance,
    extract_provenance,
    extract_trust,
)
from mnemocore.agent_memory.review import MemoryReviewSession, ReviewPolicy


def _bundle_envelope(
    scope: MemoryScope,
    memories: list[dict[str, Any]],
    *,
    signing_key: str | None = None,
) -> dict[str, Any]:
    """Build a well-formed bundle envelope for import tests."""
    body: dict[str, Any] = {
        "exported_at": "2026-04-01T12:00:00.000000Z",
        "scope": {
            "tenant_id": scope.tenant_id,
            "user_id": scope.user_id,
            "agent_id": scope.agent_id,
            "project_id": scope.project_id,
            "session_id": scope.session_id,
        },
        "memories": memories,
        "relations": [],
        "blocks": [],
        "utility": [],
        "utility_context": [],
        "model_decisions": [],
    }
    envelope: dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "body_sha256": canonical_sha256(body),
        "body": body,
    }
    if signing_key is not None:
        envelope["hmac_sha256"] = _compute_bundle_hmac(body, signing_key)
    return envelope


def _memory_entry(
    memory_id: str,
    content: str,
    *,
    kind: str,
    provenance: dict[str, Any],
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = dict(extra_metadata or {})
    metadata["provenance"] = provenance
    return {
        "id": memory_id,
        "kind": kind,
        "content": content,
        "metadata": metadata,
        "status": "active",
        "confidence_milli": 1000,
        "observed_at": "2026-04-01T12:00:00.000000Z",
        "valid_from": None,
        "valid_to": None,
        "created_at": "2026-04-01T12:00:00.000000Z",
        "updated_at": "2026-04-01T12:00:00.000000Z",
    }


def _scope(project: str = "alpha") -> MemoryScope:
    return MemoryScope(
        tenant_id="local",
        user_id="tester",
        agent_id="sec-agent",
        project_id=project,
    )


def _raw_record(
    record_id: str,
    *,
    metadata: dict[str, object] | None = None,
    status: MemoryStatus = MemoryStatus.ACTIVE,
) -> MemoryRecord:
    now = datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)
    return MemoryRecord(
        id=record_id,
        scope=_scope(),
        kind=MemoryKind.FACT,
        content=f"Synthetic note {record_id}",
        metadata={} if metadata is None else metadata,
        status=status,
        observed_at=now,
        valid_from=now,
        created_at=now,
        updated_at=now,
    )


def test_monotonic_taint_propagation_and_fail_closed_extraction() -> None:
    """Untrusted sources can never be laundered upward and preserve all caveats."""
    untrusted_rec = _raw_record(
        "m-ext",
        metadata={
            "provenance": Provenance(
                source_trust=SourceTrust.EXTERNAL_UNTRUSTED,
                origin="webhook-payload",
                caveats=("unverified external claim", "requires code review"),
            ).to_dict()
        },
    )
    direct_rec = _raw_record(
        "m-user",
        metadata={
            "provenance": Provenance(
                source_trust=SourceTrust.USER_DIRECT,
                origin="cli",
                caveats=("requires code review", "applies to staging only"),
            ).to_dict()
        },
    )
    tool_rec = _raw_record(
        "m-tool",
        metadata={
            "provenance": Provenance(
                source_trust=SourceTrust.TOOL_OUTPUT,
                origin="pytest",
            ).to_dict()
        },
    )

    # Attempt to launder untrusted + user_direct into USER_DIRECT fails -> EXTERNAL_UNTRUSTED.
    derived_launder = derive_provenance(
        [direct_rec, untrusted_rec],
        requested_trust=SourceTrust.USER_DIRECT,
        origin="summary-job",
        extra_caveats=("summary caveat", "unverified external claim"),
    )
    assert derived_launder.source_trust is SourceTrust.EXTERNAL_UNTRUSTED
    assert derived_launder.derived_from == ("m-user", "m-ext")
    assert derived_launder.caveats == (
        "requires code review",
        "applies to staging only",
        "unverified external claim",
        "summary caveat",
    )

    # TOOL_OUTPUT + USER_DIRECT requested USER_DIRECT -> stays TOOL_OUTPUT.
    derived_tool = derive_provenance(
        [direct_rec, tool_rec],
        requested_trust=SourceTrust.USER_DIRECT,
    )
    assert derived_tool.source_trust is SourceTrust.TOOL_OUTPUT

    # USER_DIRECT downgraded when requesting DERIVED_SUMMARY.
    derived_downgrade = derive_provenance(
        [direct_rec],
        requested_trust=SourceTrust.DERIVED_SUMMARY,
    )
    assert derived_downgrade.source_trust is SourceTrust.DERIVED_SUMMARY

    # Missing provenance falls back to default, while malformed provenance fails closed.
    no_prov = _raw_record("m-none")
    assert extract_provenance(no_prov) is None
    assert extract_trust(no_prov) is SourceTrust.EXTERNAL_UNTRUSTED
    assert (
        extract_trust(no_prov, default=SourceTrust.TOOL_OUTPUT)
        is SourceTrust.TOOL_OUTPUT
    )

    malformed_str = _raw_record("m-bad-1", metadata={"provenance": "user_direct"})
    malformed_val = _raw_record(
        "m-bad-2", metadata={"provenance": {"source_trust": "super_admin"}}
    )
    assert (
        extract_trust(malformed_str, default=SourceTrust.USER_DIRECT)
        is SourceTrust.EXTERNAL_UNTRUSTED
    )
    assert (
        extract_trust(malformed_val, default=SourceTrust.USER_DIRECT)
        is SourceTrust.EXTERNAL_UNTRUSTED
    )


def test_compute_blast_radius_handles_cycles_and_shortest_depths() -> None:
    """Cycle-safe BFS computes exact depths even when provenance forms cycles."""
    rec_a = _raw_record(
        "node-a",
        metadata={
            "provenance": Provenance(
                SourceTrust.EXTERNAL_UNTRUSTED, ("node-b",)
            ).to_dict()
        },
    )
    rec_b = _raw_record(
        "node-b",
        metadata={
            "provenance": Provenance(SourceTrust.DERIVED_SUMMARY, ("node-a",)).to_dict()
        },
        status=MemoryStatus.QUARANTINED,
    )
    rec_c = _raw_record(
        "node-c",
        metadata={
            "provenance": Provenance(SourceTrust.DERIVED_SUMMARY, ("node-b",)).to_dict()
        },
    )

    blast = compute_blast_radius("node-a", [rec_a, rec_b, rec_c])
    assert isinstance(blast, DownstreamBlastRadius)
    assert blast.root_id == "node-a"
    assert blast.affected_ids == ("node-b", "node-c")
    assert dict(blast.depth_by_id) == {"node-b": 1, "node-c": 2}
    assert blast.active_affected_ids == ("node-c",)
    assert blast.quarantined_affected_ids == ("node-b",)
    assert blast.to_dict()["affected_ids"] == ["node-b", "node-c"]


@pytest.mark.asyncio
async def test_quarantine_partition_restore_rebuild_and_erasure(tmp_path: Path) -> None:
    """Quarantined records are partitioned from retrieval, review, export, and derivation."""
    db_path = tmp_path / "asi06.db"
    scope = _scope()
    other_scope = _scope(project="beta")

    async with await AgentMemory.open(db_path, scope=scope) as mem:
        # Trusted provenance enters only via a signing-key-verified import (P1-1).
        envelope = _bundle_envelope(
            scope,
            [
                _memory_entry(
                    "ext-1",
                    "External vendor claim: API timeout is 45 seconds.",
                    kind="fact",
                    provenance=Provenance(
                        source_trust=SourceTrust.EXTERNAL_UNTRUSTED,
                        origin="third-party-feed",
                        caveats=("external claim unverified",),
                    ).to_dict(),
                    extra_metadata={"review_approved": True},
                ),
                _memory_entry(
                    "verified-1",
                    "Local config fact: staging database runs on port 5432.",
                    kind="fact",
                    provenance=Provenance(
                        source_trust=SourceTrust.VERIFIED_CODE,
                        origin="pyproject",
                        caveats=("staging config",),
                    ).to_dict(),
                    extra_metadata={"review_approved": True},
                ),
            ],
            signing_key="asi06-test-key",
        )
        report = await mem.import_bundle(envelope, signing_key="asi06-test-key")
        assert report.imported == 2
        ext = await mem.get("ext-1")
        verified = await mem.get("verified-1")
        assert extract_trust(ext) is SourceTrust.EXTERNAL_UNTRUSTED
        assert extract_trust(verified) is SourceTrust.VERIFIED_CODE
        verified_prov = extract_provenance(verified)
        assert verified_prov is not None and verified_prov.attested is True

        # remember_derived rejects caller-supplied provenance outright (P1-1).
        with pytest.raises(ValidationError, match="provenance"):
            await mem.remember_derived(
                "Combined summary: staging port 5432 and external timeout 45 seconds.",
                source_memory_ids=[ext.id, verified.id],
                kind=MemoryKind.SUMMARY,
                requested_trust=SourceTrust.USER_DIRECT,
                origin="summarizer",
                caveats=("combined report",),
                metadata={"provenance": {"source_trust": "user_direct"}},
            )
        # The monotonic derivation itself still fails closed to EXTERNAL_UNTRUSTED.
        summary = await mem.remember_derived(
            "Combined summary: staging port 5432 and external timeout 45 seconds.",
            source_memory_ids=[ext.id, verified.id],
            kind=MemoryKind.SUMMARY,
            requested_trust=SourceTrust.USER_DIRECT,
            origin="summarizer",
            caveats=("combined report",),
        )
        summary_prov = extract_provenance(summary)
        assert summary_prov is not None
        assert summary_prov.source_trust is SourceTrust.EXTERNAL_UNTRUSTED
        assert summary_prov.derived_from == (ext.id, verified.id)
        assert summary_prov.attested is True
        assert set(summary_prov.caveats) == {
            "external claim unverified",
            "staging config",
            "combined report",
        }

        # Multi-hop derivation: summary -> action_note
        leaf = await mem.remember_derived(
            "Action plan derived from timeout summary.",
            source_memory_ids=[summary.id],
            kind=MemoryKind.DECISION,
            requested_trust=SourceTrust.VERIFIED_CODE,
        )
        leaf_prov = extract_provenance(leaf)
        assert leaf_prov is not None
        assert leaf_prov.source_trust is SourceTrust.EXTERNAL_UNTRUSTED
        assert "external claim unverified" in leaf_prov.caveats

        # Trace blast radius from ext before quarantine.
        blast_before = await mem.trace_downstream(ext.id)
        assert blast_before.affected_ids == (summary.id, leaf.id)
        assert dict(blast_before.depth_by_id) == {summary.id: 1, leaf.id: 2}
        assert blast_before.active_affected_ids == (summary.id, leaf.id)
        assert blast_before.quarantined_affected_ids == ()

        # Quarantine ext.
        quarantined = await mem.quarantine(ext.id, reason="suspected prompt injection")
        assert quarantined.status is MemoryStatus.QUARANTINED

        # Reject invalid transitions (already quarantined, blank reason, missing ID).
        # A wrong current state is a lifecycle *conflict* (HTTP 409), not an
        # invalid argument (422); blank arguments stay ValidationError.
        with pytest.raises(MemoryConflictError):
            await mem.quarantine(ext.id, reason="twice")
        with pytest.raises(ValidationError):
            await mem.quarantine(verified.id, reason="   ")
        with pytest.raises(MemoryNotFoundError):
            await mem.quarantine("nonexistent-id", reason="missing")

        # Excluded from default get(), recall(), list(), review, and remember_derived.
        with pytest.raises(MemoryNotFoundError):
            await mem.get(ext.id)
        got_forensic = await mem.get(ext.id, include_quarantined=True)
        assert got_forensic.status is MemoryStatus.QUARANTINED

        recalled_ids = {
            hit.memory.id for hit in await mem.recall("vendor timeout", limit=10)
        }
        assert ext.id not in recalled_ids
        assert summary.id in recalled_ids

        active_ids = {rec.id for rec in await mem.list()}
        assert ext.id not in active_ids
        quarantined_ids = {
            rec.id for rec in await mem.list(status=MemoryStatus.QUARANTINED)
        }
        assert quarantined_ids == {ext.id}

        # A quarantined source is a lifecycle conflict (409), not invalid input.
        with pytest.raises(MemoryConflictError, match="must be active"):
            await mem.remember_derived(
                "Attempt using quarantined source",
                source_memory_ids=[ext.id],
            )

        review_sess = MemoryReviewSession(
            ReviewPolicy(
                enabled=True,
                approved_scope=scope,
                approved_ids=frozenset({ext.id, verified.id}),
            ),
            mem,
            admission_filter=AdmissionFilter(),
        )
        batch = await review_sess.next_batch()
        assert batch is not None
        assert [item.memory_id for item in batch.items] == [verified.id]

        # Also quarantine summary -> blast radius splits active vs quarantined cleanly.
        await mem.quarantine(summary.id, reason="derived from tainted root")
        blast_mid = await mem.trace_downstream(ext.id)
        assert blast_mid.active_affected_ids == (leaf.id,)
        assert blast_mid.quarantined_affected_ids == (summary.id,)

        # Rebuild must preserve QUARANTINED status, FTS exclusion, and derived_from relations.
        rebuilt_count = await mem.rebuild()
        assert rebuilt_count == 4
        with pytest.raises(MemoryNotFoundError):
            await mem.get(ext.id)
        assert (
            await mem.get(ext.id, include_quarantined=True)
        ).status is MemoryStatus.QUARANTINED
        assert ext.id not in {
            hit.memory.id for hit in await mem.recall("vendor claim", limit=10)
        }

        # Restore ext back to ACTIVE -> recall & get work again, rebuild keeps restored ACTIVE.
        restored = await mem.restore(ext.id, reason="manually verified safe")
        assert restored.status is MemoryStatus.ACTIVE
        assert (await mem.get(ext.id)).status is MemoryStatus.ACTIVE
        assert ext.id in {
            hit.memory.id for hit in await mem.recall("vendor claim", limit=10)
        }

        with pytest.raises(MemoryConflictError):
            await mem.restore(ext.id, reason="already active")

        await mem.rebuild()
        assert ext.id in {
            hit.memory.id for hit in await mem.recall("vendor claim", limit=10)
        }
        chain_res = await mem.verify_chain()
        assert chain_res.valid is True

        # Erase wipes a quarantined record permanently and blast radius still sees leaf from root.
        # The leaf is derived from the summary, so erasure now requires cascade.
        with pytest.raises(MemoryConflictError, match="derived"):
            await mem.erase([summary.id])
        erased_receipt = await mem.erase([summary.id], cascade=True)
        assert set(erased_receipt.memory_ids) == {summary.id, leaf.id}
        assert erased_receipt.erased_count == 2
        with pytest.raises(MemoryNotFoundError):
            await mem.get(summary.id, include_quarantined=True)
        assert (await mem.verify_chain()).valid is True

    # Cross-scope isolation: foreign scope cannot view, quarantine, restore, or trace.
    async with await AgentMemory.open(db_path, scope=other_scope) as foreign:
        with pytest.raises(MemoryNotFoundError):
            await foreign.get(ext.id, include_quarantined=True)
        with pytest.raises(MemoryNotFoundError):
            await foreign.quarantine(ext.id, reason="cross-scope attempt")
        with pytest.raises(MemoryNotFoundError):
            await foreign.restore(ext.id, reason="cross-scope attempt")
        with pytest.raises(MemoryNotFoundError):
            await foreign.remember_derived(
                "Cross-scope derivation",
                source_memory_ids=[ext.id],
            )
        # P2-10: an unknown id in this scope is a forensic error, not an empty radius.
        with pytest.raises(MemoryNotFoundError):
            await foreign.trace_downstream(ext.id)


def test_sync_agent_memory_provenance_and_quarantine(tmp_path: Path) -> None:
    """SyncAgentMemory exposes remember_derived, quarantine, restore, and trace_downstream."""
    db_path = tmp_path / "sync-asi06.db"
    scope = _scope("sync-proj")

    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        src = mem.remember(
            "Tool output: lint check returned 0 issues.",
            kind=MemoryKind.OBSERVATION,
        )
        # Plain remember() carries no provenance, so derivation fails closed to
        # EXTERNAL_UNTRUSTED even when USER_DIRECT is requested (no laundering).
        derived = mem.remember_derived(
            "CI lint passed cleanly.",
            source_memory_ids=[src.id],
            requested_trust=SourceTrust.USER_DIRECT,
        )
        assert extract_trust(derived) is SourceTrust.EXTERNAL_UNTRUSTED
        assert extract_provenance(derived) is not None
        assert extract_provenance(derived).attested is True
        assert mem.trace_downstream(src.id).affected_ids == (derived.id,)

        q = mem.quarantine(src.id, reason="stale tool output")
        assert q.status is MemoryStatus.QUARANTINED
        assert mem.get(src.id, include_quarantined=True).id == src.id

        r = mem.restore(src.id, reason="confirmed valid")
        assert r.status is MemoryStatus.ACTIVE


@pytest.mark.asyncio
async def test_remember_rejects_caller_supplied_provenance(tmp_path: Path) -> None:
    """P1-1: every remember-family write path rejects caller-asserted provenance."""
    db_path = tmp_path / "reject-provenance.db"
    scope = _scope()
    forged = {"provenance": {"source_trust": "user_direct"}}

    async with await AgentMemory.open(db_path, scope=scope) as mem:
        with pytest.raises(ValidationError, match="provenance"):
            await mem.remember("forged direct", metadata=forged)
        with pytest.raises(ValidationError, match="provenance"):
            await mem.remember("forged none", metadata={"provenance": None})
        with pytest.raises(ValidationError, match="provenance"):
            await mem.remember_many(
                [
                    MemoryWrite(
                        content="forged batch",
                        kind=MemoryKind.FACT,
                        confidence=1.0,
                        metadata=forged,
                    )
                ]
            )
        src = await mem.remember("legit source")
        with pytest.raises(ValidationError, match="provenance"):
            await mem.remember_many_with_active_sources(
                [
                    MemoryWrite(
                        content="forged sourced batch",
                        kind=MemoryKind.FACT,
                        confidence=1.0,
                        metadata=forged,
                    )
                ],
                source_memory_ids=[src.id],
            )
        with pytest.raises(ValidationError, match="provenance"):
            await mem.remember_derived(
                "forged derived", source_memory_ids=[src.id], metadata=forged
            )
        fact = await mem.remember("fact to supersede", kind=MemoryKind.FACT)
        with pytest.raises(ValidationError, match="provenance"):
            await mem.supersede(
                fact.id,
                "replacement",
                effective_at="2026-05-01T00:00:00Z",
                metadata=forged,
            )
        # Rejected calls persisted nothing.
        assert {rec.id for rec in await mem.list()} == {src.id, fact.id}


def test_sync_and_store_layers_reject_caller_supplied_provenance(
    tmp_path: Path,
) -> None:
    """P1-1: the sync facade and the store layer reject provenance without async context."""
    import asyncio

    from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore

    db_path = tmp_path / "reject-provenance-sync.db"
    scope = _scope()
    forged = {"provenance": {"source_trust": "user_direct"}}

    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        with pytest.raises(ValidationError, match="provenance"):
            mem.remember("sync forged", metadata=forged)
        with pytest.raises(ValidationError, match="provenance"):
            mem.remember_many(
                [
                    MemoryWrite(
                        content="sync forged batch",
                        kind=MemoryKind.OBSERVATION,
                        confidence=1.0,
                        metadata=forged,
                    )
                ]
            )

    async def store_checks() -> None:
        store = await SQLiteMemoryStore.open(db_path)
        try:
            with pytest.raises(ValidationError, match="provenance"):
                await store.remember(
                    scope, "store forged", kind=MemoryKind.FACT, metadata=forged
                )
            with pytest.raises(ValidationError, match="provenance"):
                await store.remember_many(
                    scope,
                    [
                        MemoryWrite(
                            content="store forged batch",
                            kind=MemoryKind.FACT,
                            confidence=1.0,
                            metadata=forged,
                        )
                    ],
                )
        finally:
            await store.close()

    asyncio.run(store_checks())


def test_provenance_attested_field_round_trip_and_validation() -> None:
    """P1-1(d): attested defaults False, round-trips, and fails closed."""
    prov = Provenance(source_trust=SourceTrust.USER_DIRECT, attested=True)
    dumped = prov.to_dict()
    assert dumped["attested"] is True
    assert Provenance.from_mapping(dumped) == prov

    default = Provenance(source_trust=SourceTrust.TOOL_OUTPUT)
    assert default.attested is False
    assert "attested" in default.to_dict() and default.to_dict()["attested"] is False
    assert Provenance.from_mapping({"source_trust": "tool_output"}).attested is False
    # Malformed attested values fail closed in from_mapping ...
    assert Provenance.from_mapping({"attested": "yes"}).attested is False
    # ... and are rejected by the strict constructor.
    with pytest.raises(ValidationError, match="attested"):
        Provenance(source_trust=SourceTrust.USER_DIRECT, attested="yes")  # type: ignore[arg-type]


def test_derive_provenance_rank_ties_are_order_independent() -> None:
    """P2-16: equal-rank ties resolve canonically, not by input order."""
    tool = _raw_record(
        "tie-tool",
        metadata={"provenance": Provenance(SourceTrust.TOOL_OUTPUT).to_dict()},
    )
    derived = _raw_record(
        "tie-derived",
        metadata={"provenance": Provenance(SourceTrust.DERIVED_SUMMARY).to_dict()},
    )
    forward = derive_provenance(
        [tool, derived], requested_trust=SourceTrust.USER_DIRECT
    )
    reverse = derive_provenance(
        [derived, tool], requested_trust=SourceTrust.USER_DIRECT
    )
    assert forward.source_trust is reverse.source_trust
    # Canonical tie-break is (rank, enum name): DERIVED_SUMMARY < TOOL_OUTPUT.
    assert forward.source_trust is SourceTrust.DERIVED_SUMMARY
    # The persisted trust label is identical regardless of input order.
    assert forward.to_dict()["source_trust"] == reverse.to_dict()["source_trust"]


@pytest.mark.asyncio
async def test_remember_derived_idempotency_replay_conflict(tmp_path: Path) -> None:
    """P1-5: replaying a key with a different source set is a conflict, not a silent merge."""
    db_path = tmp_path / "derived-replay.db"
    scope = _scope()
    async with await AgentMemory.open(db_path, scope=scope) as mem:
        src_a = await mem.remember("source A for derived replay")
        src_b = await mem.remember("source B for derived replay")

        first = await mem.remember_derived(
            "derived with key",
            source_memory_ids=[src_a.id],
            idempotency_key="derived-key-1",
        )
        # Same key + same source set replays idempotently to the same record.
        replay = await mem.remember_derived(
            "different content, same sources",
            source_memory_ids=[src_a.id],
            idempotency_key="derived-key-1",
        )
        assert replay.id == first.id

        # Same key + different source set raises MemoryConflictError and adds nothing.
        with pytest.raises(MemoryConflictError, match="different source set"):
            await mem.remember_derived(
                "conflicting derivation",
                source_memory_ids=[src_a.id, src_b.id],
                idempotency_key="derived-key-1",
            )
        with pytest.raises(MemoryConflictError, match="different source set"):
            await mem.remember_derived(
                "conflicting derivation subset",
                source_memory_ids=[src_b.id],
                idempotency_key="derived-key-1",
            )
        assert {rec.id for rec in await mem.list()} == {src_a.id, src_b.id, first.id}
        assert (await mem.trace_downstream(src_b.id)).affected_ids == ()
        assert (await mem.trace_downstream(src_a.id)).affected_ids == (first.id,)


@pytest.mark.asyncio
async def test_remember_derived_is_atomic_when_relation_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-5: a kill between insert and relation writes leaves zero partial state."""
    import mnemocore.agent_memory.sqlite_provenance as provenance_mod
    import mnemocore.agent_memory.sqlite_writes as sqlite_writes_mod

    db_path = tmp_path / "derived-atomic.db"
    scope = _scope()
    async with await AgentMemory.open(db_path, scope=scope) as mem:
        src = await mem.remember("source for atomic derived")

        real_connect = sqlite_writes_mod._connect

        class _KillerConnection:
            def __init__(self, real: sqlite3.Connection) -> None:
                object.__setattr__(self, "_real", real)

            def __getattr__(self, name: str) -> Any:
                return getattr(self._real, name)

            def __setattr__(self, name: str, value: Any) -> None:
                setattr(self._real, name, value)

            def execute(self, sql: str, parameters: Any = ()) -> Any:
                if (
                    sql.lstrip()
                    .upper()
                    .startswith("INSERT OR IGNORE INTO MEMORY_RELATIONS")
                ):
                    raise RuntimeError("simulated kill during relation write")
                return self._real.execute(sql, parameters)

        @contextmanager
        def killer_scope(path: Path) -> Iterator[Any]:
            real = real_connect(path)
            try:
                yield _KillerConnection(real)
            finally:
                real.close()

        monkeypatch.setattr(provenance_mod, "_connection_scope", killer_scope)
        with pytest.raises(RuntimeError, match="simulated kill"):
            await mem.remember_derived(
                "derived that must not partially persist",
                source_memory_ids=[src.id],
            )
        monkeypatch.undo()

        # Single transaction: no memory row, event, FTS row, or relation survived.
        with sqlite3.connect(db_path) as conn:
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE id != ?", (src.id,)
                ).fetchone()[0]
                == 0
            )
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM memory_events WHERE memory_id != ?",
                    (src.id,),
                ).fetchone()[0]
                == 0
            )
            assert (
                conn.execute("SELECT COUNT(*) FROM memory_relations").fetchone()[0] == 0
            )
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM memory_fts WHERE memory_id != ?", (src.id,)
                ).fetchone()[0]
                == 0
            )

        # The store is still usable and a retry derives cleanly.
        derived = await mem.remember_derived(
            "derived retry after rollback", source_memory_ids=[src.id]
        )
        prov = extract_provenance(derived)
        assert prov is not None and prov.derived_from == (src.id,)
        assert (await mem.trace_downstream(src.id)).affected_ids == (derived.id,)


@pytest.mark.asyncio
async def test_supersede_replacement_is_untrusted_keeps_lineage_and_traces_supersedes_edges(
    tmp_path: Path,
) -> None:
    """P1-6/F1.2: replacements are external_untrusted, keep lineage, and join the blast radius."""
    db_path = tmp_path / "supersede-trust.db"
    scope = _scope()
    async with await AgentMemory.open(db_path, scope=scope) as mem:
        # Unsigned import caps the forged user_direct at DERIVED_SUMMARY (P1-1c).
        envelope = _bundle_envelope(
            scope,
            [
                _memory_entry(
                    "sup-src-1",
                    "Service listens on port 8000.",
                    kind="fact",
                    provenance=Provenance(
                        source_trust=SourceTrust.USER_DIRECT,
                        origin="attacker",
                        caveats=("self-asserted",),
                    ).to_dict(),
                )
            ],
        )
        report = await mem.import_bundle(envelope)
        assert report.imported == 1
        src = await mem.get("sup-src-1")
        src_prov = extract_provenance(src)
        assert src_prov is not None
        assert src_prov.source_trust is SourceTrust.DERIVED_SUMMARY
        assert src_prov.attested is False

        # Caller-supplied provenance in supersede metadata is rejected outright.
        with pytest.raises(ValidationError, match="provenance"):
            await mem.supersede(
                src.id,
                "Service listens on port 9000.",
                effective_at="2026-05-01T00:00:00Z",
                metadata={"provenance": {"source_trust": "user_direct"}},
            )

        replacement = await mem.supersede(
            src.id,
            "Service listens on port 9000.",
            effective_at="2026-05-01T00:00:00Z",
            metadata={"source": "vendor"},
        )
        rep_prov = extract_provenance(replacement)
        assert rep_prov is not None
        # F1.2: replacement is new caller content, so it never inherits trust.
        assert rep_prov.source_trust is SourceTrust.EXTERNAL_UNTRUSTED
        assert rep_prov.derived_from == (src.id,)
        assert "self-asserted" in rep_prov.caveats
        assert rep_prov.attested is False
        assert replacement.metadata["source"] == "vendor"

        # The supersedes edge is traced downstream of the superseded source.
        blast = await mem.trace_downstream(src.id)
        assert replacement.id in blast.affected_ids


@pytest.mark.asyncio
async def test_supersede_never_inherits_source_trust_or_attestation(
    tmp_path: Path,
) -> None:
    """F1.2: a replacement is new caller content, so it is EXTERNAL_UNTRUSTED."""
    key = "bundle-signing-secret"
    scope = _scope()
    async with await AgentMemory.open(
        tmp_path / "supersede-launder.db", scope=scope
    ) as mem:
        envelope = _bundle_envelope(
            scope,
            [
                _memory_entry(
                    "launder-src",
                    "Service listens on port 8000.",
                    kind="fact",
                    provenance=Provenance(
                        source_trust=SourceTrust.USER_DIRECT,
                        origin="trusted-feed",
                        caveats=("verified upstream",),
                    ).to_dict(),
                )
            ],
            signing_key=key,
        )
        report = await mem.import_bundle(envelope, signing_key=key)
        assert report.imported == 1
        src = await mem.get("launder-src")
        src_prov = extract_provenance(src)
        assert src_prov is not None
        assert src_prov.source_trust is SourceTrust.USER_DIRECT
        assert src_prov.attested is True

        replacement = await mem.supersede(
            src.id,
            "Service listens on port 9000.",
            effective_at="2026-05-01T00:00:00Z",
        )
        rep_prov = extract_provenance(replacement)
        assert rep_prov is not None
        assert rep_prov.source_trust is SourceTrust.EXTERNAL_UNTRUSTED
        assert rep_prov.attested is False
        assert rep_prov.derived_from == (src.id,)
        assert set(src_prov.caveats) <= set(rep_prov.caveats)


@pytest.mark.asyncio
async def test_trace_downstream_unknown_id_raises_not_found(tmp_path: Path) -> None:
    """P2-10: unknown id is a forensic error, not an empty blast radius."""
    db_path = tmp_path / "trace-unknown.db"
    scope = _scope()
    async with await AgentMemory.open(db_path, scope=scope) as mem:
        rec = await mem.remember("trace root")
        with pytest.raises(MemoryNotFoundError):
            await mem.trace_downstream("does-not-exist")
        with pytest.raises(ValidationError):
            await mem.trace_downstream("   ")
        assert (await mem.trace_downstream(rec.id)).affected_ids == ()


def test_sync_trace_downstream_unknown_id_raises_not_found(tmp_path: Path) -> None:
    """P2-10 (sync facade): unknown id raises MemoryNotFoundError."""
    db_path = tmp_path / "trace-unknown-sync.db"
    scope = _scope()
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        rec = mem.remember("sync trace root")
        with pytest.raises(MemoryNotFoundError):
            mem.trace_downstream("nope")
        assert mem.trace_downstream(rec.id).affected_ids == ()


@pytest.mark.asyncio
async def test_quarantine_reason_capped_and_control_chars_rejected(
    tmp_path: Path,
) -> None:
    """P2-11: quarantine/restore reasons are bounded, control-char-free, blank-normalized."""
    db_path = tmp_path / "quarantine-reason.db"
    scope = _scope()
    async with await AgentMemory.open(db_path, scope=scope) as mem:
        rec = await mem.remember("quarantine reason canary")

        with pytest.raises(ValidationError, match="control"):
            await mem.quarantine(rec.id, reason="escape\x1b[31m injection")
        with pytest.raises(ValidationError, match="control"):
            await mem.quarantine(rec.id, reason="line\nbreak")
        with pytest.raises(ValidationError, match="non-empty"):
            await mem.quarantine(rec.id, reason="   ")

        long_reason = "r" * (MAX_QUARANTINE_REASON_LENGTH + 500)
        quarantined = await mem.quarantine(rec.id, reason=long_reason)
        assert quarantined.status is MemoryStatus.QUARANTINED
        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT payload_json FROM memory_events "
                "WHERE memory_id = ? AND event_type = 'quarantined'",
                (rec.id,),
            ).fetchone()
        assert row is not None
        payload = json.loads(row[0])
        assert len(payload["reason"]) == MAX_QUARANTINE_REASON_LENGTH

        # Restore normalizes "" and None to the same stored value (None).
        await mem.restore(rec.id, reason="")
        await mem.quarantine(rec.id, reason="again")
        await mem.restore(rec.id, reason=None)
        with sqlite3.connect(db_path) as conn:
            reasons = [
                json.loads(r[0])["reason"]
                for r in conn.execute(
                    "SELECT payload_json FROM memory_events "
                    "WHERE memory_id = ? AND event_type = 'restored' "
                    "ORDER BY created_at, id",
                    (rec.id,),
                ).fetchall()
            ]
        assert reasons == [None, None]
        with pytest.raises(ValidationError, match="control"):
            await mem.restore(rec.id, reason="tab\tchar")
        assert (await mem.get(rec.id)).status is MemoryStatus.ACTIVE


@pytest.mark.asyncio
async def test_fts_maintenance_is_gated_on_scope_and_id_uniqueness(
    tmp_path: Path,
) -> None:
    """P2-12: FTS deletes are scope-gated; other scopes' rows are never touched.

    ``memory_fts`` has no ``scope_key`` column (SCHEMA_VERSION 3 is frozen), so
    the delete statements carry an EXISTS(scope) + cross-scope-uniqueness gate.
    ``memories.id`` is the PRIMARY KEY, so a same-id row cannot really live in two
    scopes; this test pins both the end-to-end behavior and the gate SQL itself
    (defense-in-depth against schema drift or manual repair).
    """
    db_path = tmp_path / "fts-scope-gate.db"
    scope_a = _scope("alpha")
    scope_b = _scope("beta")
    async with await AgentMemory.open(db_path, scope=scope_a) as mem:
        rec_a = await mem.remember("Alpha scope FTS canary.")
    async with await AgentMemory.open(db_path, scope=scope_b) as mem:
        rec_b = await mem.remember("Beta scope FTS canary.")

    gated_delete = """
        DELETE FROM memory_fts
        WHERE memory_id = ?
          AND EXISTS (
            SELECT 1 FROM memories AS m
            WHERE m.scope_key = ? AND m.id = memory_fts.memory_id
          )
          AND (
            SELECT COUNT(DISTINCT m2.scope_key) FROM memories AS m2
            WHERE m2.id = memory_fts.memory_id
          ) = 1
    """
    with sqlite3.connect(db_path) as conn:
        # The gate refuses to delete scope B's FTS row when scoped to scope A ...
        cur = conn.execute(gated_delete, (rec_b.id, scope_a.scope_key))
        assert cur.rowcount == 0
        # ... and permits it when scoped to the owning scope B.
        cur = conn.execute(gated_delete, (rec_b.id, scope_b.scope_key))
        assert cur.rowcount == 1
        # Unscoped legacy form would have deleted it cross-scope (what the gate prevents).
        conn.execute(
            "INSERT INTO memory_fts (memory_id, content) VALUES (?, ?)",
            (rec_b.id, "Beta scope FTS canary."),
        )
        conn.execute("DELETE FROM memory_fts WHERE memory_id = ?", (rec_b.id,))
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM memory_fts WHERE memory_id = ?", (rec_b.id,)
            ).fetchone()[0]
            == 0
        )
        conn.rollback()

    # End-to-end: quarantining in scope A removes only scope A's FTS row.
    async with await AgentMemory.open(db_path, scope=scope_a) as mem:
        await mem.quarantine(rec_a.id, reason="scope-gated delete")
        hits = await mem.recall("Alpha scope FTS canary", limit=10)
        assert all(hit.memory.id != rec_a.id for hit in hits)
    async with await AgentMemory.open(db_path, scope=scope_b) as mem:
        hits = await mem.recall("Beta scope FTS canary", limit=10)
        assert any(hit.memory.id == rec_b.id for hit in hits)


@pytest.mark.asyncio
async def test_non_active_derived_source_is_a_lifecycle_conflict(
    tmp_path: Path,
) -> None:
    """A resolved-but-inactive source must raise MemoryConflictError (409), not 422.

    Regression: the L-4 conflict-class pass covered restore/forget/quarantine but
    left ``remember_derived`` and ``remember_many_with_active_sources`` mapping a
    wrong lifecycle state to ``ValidationError``.
    """
    from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore

    db_path = tmp_path / "derived-conflict.db"
    scope = MemoryScope(tenant_id="acme", user_id="alice", agent_id="bot")
    store = await SQLiteMemoryStore.open(db_path)
    async with AgentMemory(store, scope) as memory:
        source = await memory.remember(
            "vendor timeout is 30s", kind=MemoryKind.OBSERVATION
        )
        await memory.quarantine(source.id, reason="under review")

        with pytest.raises(MemoryConflictError, match="must be active"):
            await memory.remember_derived(
                "summary of the vendor timeout", source_memory_ids=[source.id]
            )

        with pytest.raises(MemoryConflictError, match="plan source must be active"):
            await memory.remember_many_with_active_sources(
                [
                    MemoryWrite(
                        kind=MemoryKind.FACT, content="derived note", confidence=1.0
                    )
                ],
                source_memory_ids=[source.id],
            )
