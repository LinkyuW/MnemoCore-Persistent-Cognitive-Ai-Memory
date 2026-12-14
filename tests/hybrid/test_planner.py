"""Tests for intent-aware retrieval planning, warm runtime caching, and SQLite pooling."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
)
from mnemocore.hybrid import (
    AbstentionConfig,
    DecayConfig,
    HybridMemoryRuntime,
    PlannedRetrievalResponse,
    SyncHybridMemoryRuntime,
    filter_records_by_temporal_plan,
    plan_retrieval,
)


def _scope(user_id: str = "planner-u1") -> MemoryScope:
    return MemoryScope(tenant_id="acme", user_id=user_id, agent_id="ops-bot")


def test_plan_retrieval_classifies_intents_and_disables_decay_on_historical_queries() -> (
    None
):
    ref = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)

    exact = plan_retrieval("PostgreSQL port", reference_time=ref)
    assert exact.intent == "exact_lookup"
    assert exact.use_ppr is False
    assert exact.use_decay is True
    assert exact.effective_query == "PostgreSQL port"

    tech = plan_retrieval(
        "Check `src/mnemocore/hybrid/runtime.py` timeout", reference_time=ref
    )
    assert tech.has_technical_identifiers is True
    assert tech.strategy_boosts == {"lexical": "high"}

    temporal = plan_retrieval(
        "Primary region configuration in March 2026", reference_time=ref
    )
    assert temporal.intent == "temporal"
    assert temporal.use_ppr is False
    assert temporal.use_decay is False
    assert "march" not in temporal.effective_query.casefold()
    assert temporal.temporal.window_start == datetime(
        2026, 3, 1, 0, 0, tzinfo=timezone.utc
    )
    assert temporal.temporal.window_end == datetime(
        2026, 4, 1, 0, 0, tzinfo=timezone.utc
    )

    multihop = plan_retrieval(
        "Why did CobaltGateway failover impact AuroraLedger?", reference_time=ref
    )
    assert multihop.intent == "associative_multihop"
    assert multihop.use_ppr is True
    assert len(multihop.entities) >= 2


def test_filter_records_by_temporal_plan_handles_windows_and_superseded() -> None:
    scope = _scope()
    mar = datetime(2026, 3, 15, tzinfo=timezone.utc)
    jun = datetime(2026, 6, 1, tzinfo=timezone.utc)
    ref = datetime(2026, 6, 15, tzinfo=timezone.utc)

    old_fact = MemoryRecord(
        id="fact-v1",
        scope=scope,
        kind=MemoryKind.FACT,
        content="Primary region is us-east-1",
        status=MemoryStatus.SUPERSEDED,
        observed_at=mar,
        valid_from=datetime(2026, 1, 1, tzinfo=timezone.utc),
        valid_to=jun,
        superseded_at=jun,
        created_at=mar,
        updated_at=jun,
    )
    new_fact = MemoryRecord(
        id="fact-v2",
        scope=scope,
        kind=MemoryKind.FACT,
        content="Primary region is eu-central-1",
        status=MemoryStatus.ACTIVE,
        observed_at=jun,
        valid_from=jun,
        valid_to=None,
        created_at=jun,
        updated_at=jun,
    )
    obs_yesterday = MemoryRecord(
        id="obs-yest",
        scope=scope,
        kind=MemoryKind.OBSERVATION,
        content="Canary check passed",
        status=MemoryStatus.ACTIVE,
        observed_at=datetime(2026, 6, 14, 15, 0, tzinfo=timezone.utc),
        created_at=datetime(2026, 6, 14, 15, 0, tzinfo=timezone.utc),
        updated_at=datetime(2026, 6, 14, 15, 0, tzinfo=timezone.utc),
    )

    plan_mar = plan_retrieval("Primary region in March 2026", reference_time=ref)
    mar_filtered = filter_records_by_temporal_plan(
        [old_fact, new_fact, obs_yesterday], plan_mar.temporal
    )
    assert [r.id for r in mar_filtered] == ["fact-v1"]

    plan_yest = plan_retrieval("Canary check yesterday", reference_time=ref)
    yest_filtered = filter_records_by_temporal_plan(
        [old_fact, new_fact, obs_yesterday], plan_yest.temporal
    )
    # Interval-overlap semantics: still-valid stateful records (fact-v2, open
    # ended since June 1) overlap yesterday's window; the superseded fact-v1
    # ended before it. Point-in-time observations match on their start.
    assert [r.id for r in yest_filtered] == ["fact-v2", "obs-yest"]


@pytest.mark.asyncio
async def test_runtime_recall_with_plan_recovers_historical_superseded_and_multihop_ppr(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "planner_runtime.db"
    scope = _scope("planner-async")

    async with await AgentMemory.open(db_path, scope=scope) as memory:
        # 1. Temporal bitemporal supersession pair
        old_region = await memory.remember(
            "AtlasService primary region is us-east-1.",
            kind=MemoryKind.FACT,
            valid_from="2026-01-01T00:00:00Z",
        )
        await memory.supersede(
            old_region.id,
            "AtlasService primary region is eu-central-1.",
            effective_at="2026-06-01T00:00:00Z",
            reason="eu_failover",
        )

        # 2. Multi-hop associative chain:
        #    CobaltGateway -> RedisShard77 -> AuroraLedger
        hop1 = await memory.remember(
            "CobaltGateway routes session tokens through RedisShard77.",
            kind=MemoryKind.FACT,
        )
        hop2 = await memory.remember(
            "RedisShard77 timeout triggered AuroraLedger write queue stall.",
            kind=MemoryKind.FACT,
        )
        await memory.remember(
            "Frontend Vite bundle compiles TypeScript in strict mode.",
            kind=MemoryKind.FACT,
        )

        runtime = HybridMemoryRuntime(
            memory,
            scope=scope,
            decay=DecayConfig.kind_aware(),
        )

        # Historical query recovers superseded March 2026 fact!
        hist_resp = await runtime.recall_with_plan(
            scope,
            "AtlasService primary region in March 2026",
            limit=3,
            reference_time=datetime(2026, 6, 15, tzinfo=timezone.utc),
        )
        assert isinstance(hist_resp, PlannedRetrievalResponse)
        assert hist_resp.plan.intent == "temporal"
        assert hist_resp.plan.use_decay is False
        assert hist_resp.results
        assert "us-east-1" in hist_resp.results[0].memory.content

        # Current active query returns eu-central-1
        curr_hits = await runtime.recall(scope, "AtlasService primary region")
        assert curr_hits
        assert "eu-central-1" in curr_hits[0].memory.content

        # Multi-hop query triggers PPR and brings both CobaltGateway & RedisShard77
        mh_resp = await runtime.recall_with_plan(
            scope,
            "Why did CobaltGateway affect AuroraLedger?",
            limit=5,
        )
        assert mh_resp.plan.intent == "associative_multihop"
        assert mh_resp.plan.use_ppr is True
        assert mh_resp.ppr_hits
        hit_ids = {hit.memory.id for hit in mh_resp.results}
        assert {hop1.id, hop2.id}.issubset(hit_ids)

        # Opt-in abstention gate rejects out-of-domain queries
        abs_resp = await runtime.recall_with_plan(
            scope,
            "quantum superconducting qubit decoherence calibration",
            limit=5,
            abstention=AbstentionConfig(enabled=True),
        )
        assert abs_resp.abstained is True
        assert abs_resp.results == ()

        # Warm watermark cache avoids SQLite rescan across identical recalls,
        # and immediately refreshes on external writes.
        before_hits = runtime.vector_cache.stats().hits
        await runtime.recall(scope, "CobaltGateway")
        assert runtime.vector_cache.stats().hits > before_hits

        fresh = await memory.remember(
            "ZephyrProxy listens on port 9443 for internal gRPC.",
            kind=MemoryKind.FACT,
        )
        fresh_hits = await runtime.recall(scope, "ZephyrProxy gRPC 9443")
        assert fresh_hits
        assert fresh_hits[0].memory.id == fresh.id


def test_sync_runtime_watermark_cache_and_concurrent_store_erase_on_disk(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "sync_pool_erase.db"
    scope = _scope("sync-pool")
    other_scope = _scope("sync-other")

    with SyncAgentMemory.open(db_path, scope=scope) as mem1:
        with SyncAgentMemory.open(db_path, scope=other_scope) as mem2:
            victim = mem1.remember(
                "Ephemeral secret-token-erase-verify for billing.",
                kind=MemoryKind.FACT,
            )
            kept = mem2.remember(
                "Other scope keeps its own Postgres port 5432 fact.",
                kind=MemoryKind.FACT,
            )

            rt1 = SyncHybridMemoryRuntime(mem1, scope=scope)
            rt2 = SyncHybridMemoryRuntime(mem2, scope=other_scope)
            assert rt1.recall(scope, "billing")[0].memory.id == victim.id
            assert rt2.recall(other_scope, "Postgres")[0].memory.id == kept.id

            # Physical erase on mem1 while mem2 is still open must succeed cleanly
            # (pooled connections targeting db_path are closed before os.replace).
            before_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
            receipt = mem1.erase([victim.id])
            assert receipt.source_sha256 == before_sha
            assert receipt.erased_count == 1

            # Both runtimes see the post-erase state cleanly.
            assert rt1.recall(scope, "billing") == ()
            assert rt2.recall(other_scope, "Postgres")[0].memory.id == kept.id
