"""Tests for OWASP ASI06 provenance anti-laundering and quarantine forensics."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryNotFoundError,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
    ValidationError,
)
from mnemocore.agent_memory.admission import AdmissionFilter
from mnemocore.agent_memory.provenance import (
    DownstreamBlastRadius,
    Provenance,
    SourceTrust,
    compute_blast_radius,
    derive_provenance,
    extract_provenance,
    extract_trust,
)
from mnemocore.agent_memory.review import MemoryReviewSession, ReviewPolicy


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
        ext = await mem.remember(
            "External vendor claim: API timeout is 45 seconds.",
            kind=MemoryKind.FACT,
            metadata={
                "provenance": Provenance(
                    source_trust=SourceTrust.EXTERNAL_UNTRUSTED,
                    origin="third-party-feed",
                    caveats=("external claim unverified",),
                ).to_dict(),
                "review_approved": True,
            },
        )
        verified = await mem.remember(
            "Local config fact: staging database runs on port 5432.",
            kind=MemoryKind.FACT,
            metadata={
                "provenance": Provenance(
                    source_trust=SourceTrust.VERIFIED_CODE,
                    origin="pyproject",
                    caveats=("staging config",),
                ).to_dict(),
                "review_approved": True,
            },
        )

        # Derived summary tries to spoof USER_DIRECT provenance in metadata: must stay EXTERNAL_UNTRUSTED.
        summary = await mem.remember_derived(
            "Combined summary: staging port 5432 and external timeout 45 seconds.",
            source_memory_ids=[ext.id, verified.id],
            kind=MemoryKind.SUMMARY,
            requested_trust=SourceTrust.USER_DIRECT,
            origin="summarizer",
            caveats=("combined report",),
            metadata={"provenance": {"source_trust": "user_direct"}},
        )
        summary_prov = extract_provenance(summary)
        assert summary_prov is not None
        assert summary_prov.source_trust is SourceTrust.EXTERNAL_UNTRUSTED
        assert summary_prov.derived_from == (ext.id, verified.id)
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
        with pytest.raises(ValidationError):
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

        with pytest.raises(ValidationError):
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

        with pytest.raises(ValidationError):
            await mem.restore(ext.id, reason="already active")

        await mem.rebuild()
        assert ext.id in {
            hit.memory.id for hit in await mem.recall("vendor claim", limit=10)
        }
        chain_res = await mem.verify_chain()
        assert chain_res.valid is True

        # Erase wipes a quarantined record permanently and blast radius still sees leaf from root.
        erased_receipt = await mem.erase([summary.id])
        assert erased_receipt.erased_count == 1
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
        foreign_blast = await foreign.trace_downstream(ext.id)
        assert foreign_blast.affected_ids == ()


def test_sync_agent_memory_provenance_and_quarantine(tmp_path: Path) -> None:
    """SyncAgentMemory exposes remember_derived, quarantine, restore, and trace_downstream."""
    db_path = tmp_path / "sync-asi06.db"
    scope = _scope("sync-proj")

    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        src = mem.remember(
            "Tool output: lint check returned 0 issues.",
            kind=MemoryKind.OBSERVATION,
            metadata={
                "provenance": Provenance(
                    source_trust=SourceTrust.TOOL_OUTPUT,
                    origin="ruff",
                    caveats=("lint only",),
                ).to_dict()
            },
        )
        derived = mem.remember_derived(
            "CI lint passed cleanly.",
            source_memory_ids=[src.id],
            requested_trust=SourceTrust.USER_DIRECT,
        )
        assert extract_trust(derived) is SourceTrust.TOOL_OUTPUT
        assert mem.trace_downstream(src.id).affected_ids == (derived.id,)

        q = mem.quarantine(src.id, reason="stale tool output")
        assert q.status is MemoryStatus.QUARANTINED
        assert mem.get(src.id, include_quarantined=True).id == src.id

        r = mem.restore(src.id, reason="confirmed valid")
        assert r.status is MemoryStatus.ACTIVE
