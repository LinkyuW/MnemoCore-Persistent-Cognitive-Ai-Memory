from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timezone

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    AgentMemoryError,
    MemoryConflictError,
    MemoryKind,
    MemoryNotFoundError,
    MemoryScope,
    MemoryWrite,
    SyncAgentMemory,
)
from mnemocore.hybrid import (
    SCORING_VERSION,
    ExactScopeError,
    HybridMemoryRuntime,
    PlanApplyReceipt,
    SyncHybridMemoryRuntime,
)
from mnemocore.hybrid.plans import (
    CognitivePlan,
    ProposedMemory,
    ValidatedPlan,
    validate_plan,
)
from mnemocore.hybrid.retrieval import lexical_similarity


def _scope(user_id: str) -> MemoryScope:
    return MemoryScope(tenant_id="tenant", user_id=user_id, agent_id="agent")


@pytest.mark.asyncio
async def test_recall_is_exact_scope_and_combines_lexical_and_binary_hdv(tmp_path):
    database = tmp_path / "memory.db"
    local_scope = _scope("local")
    foreign_scope = _scope("foreign")

    async with await AgentMemory.open(database, scope=local_scope) as local_memory:
        await local_memory.remember("orchard apples are crisp and sweet")
        runtime = HybridMemoryRuntime(local_memory, scope=local_scope)

        async with await AgentMemory.open(
            database, scope=foreign_scope
        ) as foreign_memory:
            await foreign_memory.remember("orchard apples are a private foreign memory")

        results = await runtime.recall(local_scope, "crisp orchard apples")
        with pytest.raises(ExactScopeError, match="does not match the runtime scope"):
            await runtime.recall(foreign_scope, "crisp orchard apples")

    assert [result.memory.content for result in results] == [
        "orchard apples are crisp and sweet"
    ]
    assert results[0].lexical_score > 0
    assert 0 <= results[0].hdv_score <= 1


@pytest.mark.asyncio
async def test_async_runtime_rejects_a_scope_that_differs_from_agent_memory(tmp_path):
    local_scope = _scope("local")
    foreign_scope = _scope("foreign")
    async with await AgentMemory.open(
        tmp_path / "memory.db", scope=local_scope
    ) as memory:
        with pytest.raises(
            ExactScopeError, match="does not match the AgentMemory scope"
        ):
            HybridMemoryRuntime(memory, scope=foreign_scope)


def test_sync_runtime_rejects_a_scope_that_differs_from_agent_memory(tmp_path):
    local_scope = _scope("local")
    foreign_scope = _scope("foreign")
    with SyncAgentMemory.open(tmp_path / "memory.db", scope=local_scope) as memory:
        with pytest.raises(
            ExactScopeError, match="does not match the AgentMemory scope"
        ):
            SyncHybridMemoryRuntime(memory, scope=foreign_scope)


@pytest.mark.asyncio
async def test_recall_exposes_a_content_free_scoring_version_and_is_deterministic(
    tmp_path,
):
    scope = _scope("local")
    async with await AgentMemory.open(tmp_path / "memory.db", scope=scope) as memory:
        await memory.remember("alpha beta gamma")
        await memory.remember("alpha beta delta")
        runtime = HybridMemoryRuntime(memory, scope=scope)

        first = await runtime.recall(scope, "alpha beta")
        second = await runtime.recall(scope, "alpha beta")

    assert SCORING_VERSION == "hybrid-lexical-binary-hdv-v2"
    assert [item.memory.id for item in first] == [item.memory.id for item in second]
    assert all(item.scoring_version == SCORING_VERSION for item in first)
    assert all(
        set(item.score_components) == {"lexical", "hdv", "hybrid"} for item in first
    )


@pytest.mark.asyncio
async def test_binary_hdv_breaks_a_lexical_tie_deterministically(tmp_path):
    scope = _scope("local")
    async with await AgentMemory.open(tmp_path / "memory.db", scope=scope) as memory:
        await memory.remember("apple banana carrot")
        await memory.remember("apple banana")
        runtime = HybridMemoryRuntime(memory, scope=scope)

        results = await runtime.recall(scope, "apple banana")

    assert [item.lexical_score for item in results] == [1.0, 1.0]
    assert results[0].memory.content == "apple banana"
    assert results[0].hdv_score > results[1].hdv_score


@pytest.mark.asyncio
async def test_hdv_retrieval_returns_a_scope_local_morphological_match_without_lexical_overlap(
    tmp_path,
):
    """HDV remains useful when exact lexical tokens cannot produce a candidate."""
    database = tmp_path / "memory.db"
    scope = _scope("local")
    foreign_scope = _scope("foreign")

    async with await AgentMemory.open(database, scope=scope) as memory:
        local = await memory.remember("the orchard apple harvest is ready")
        async with await AgentMemory.open(
            database, scope=foreign_scope
        ) as foreign_memory:
            foreign = await foreign_memory.remember(
                "the orchard apple harvest is ready"
            )

        results = await HybridMemoryRuntime(memory, scope=scope).recall(scope, "apples")

    assert lexical_similarity("apples", local.content) == 0.0
    assert [result.memory.id for result in results] == [local.id]
    assert foreign.id not in {result.memory.id for result in results}


@pytest.mark.asyncio
async def test_lexical_retrieval_is_a_safe_fallback_when_no_hdv_candidate_is_strong_enough(
    tmp_path,
):
    scope = _scope("local")
    content = (
        "a very long needle content with obscuring unique vocabulary "
        "kerosene zulu weather xylophone quasar"
    )
    async with await AgentMemory.open(tmp_path / "memory.db", scope=scope) as memory:
        stored = await memory.remember(content)
        results = await HybridMemoryRuntime(memory, scope=scope).recall(scope, "needle")

    assert results[0].memory.id == stored.id
    assert results[0].lexical_score == 1.0


@pytest.mark.asyncio
async def test_hybrid_retrieval_unions_exact_lexical_and_hdv_only_candidates_by_memory_id(
    tmp_path,
):
    """A lexical hit cannot disappear merely because another record clears HDV."""
    scope = _scope("local")
    lexical_content = (
        "a very long needle content with obscuring unique vocabulary "
        "kerosene zulu weather xylophone quasar"
    )
    async with await AgentMemory.open(tmp_path / "memory.db", scope=scope) as memory:
        exact_lexical = await memory.remember(lexical_content)
        hdv_only = await memory.remember("needles")
        results = await HybridMemoryRuntime(memory, scope=scope).recall(
            scope, "needle", limit=2
        )

    assert exact_lexical.id in {result.memory.id for result in results}
    assert hdv_only.id in {result.memory.id for result in results}
    assert results[0].memory.id == exact_lexical.id
    assert results[0].hdv_score < results[1].hdv_score
    assert results[0].lexical_score == 1.0
    assert results[1].lexical_score == 0.0


def test_sync_and_async_runtimes_have_recall_parity(tmp_path):
    scope = _scope("local")
    database = tmp_path / "memory.db"
    with SyncAgentMemory.open(database, scope=scope) as memory:
        memory.remember("the red fox crosses the meadow")
        memory.remember("the blue whale crosses the ocean")
        runtime = SyncHybridMemoryRuntime(memory, scope=scope)

        sync_results = runtime.recall(scope, "red fox")

    async def async_recall():
        async with await AgentMemory.open(database, scope=scope) as memory:
            return await HybridMemoryRuntime(memory, scope=scope).recall(
                scope, "red fox"
            )

    async_results = asyncio.run(async_recall())

    assert [result.memory.content for result in sync_results] == [
        "the red fox crosses the meadow"
    ]
    assert [result.memory.id for result in sync_results] == [
        result.memory.id for result in async_results
    ]
    assert sync_results[0].scoring_version == SCORING_VERSION


def test_sync_runtime_applies_the_same_validated_remember_only_plan(tmp_path):
    scope = _scope("local")
    plan = CognitivePlan(
        scope=scope,
        provenance="cognitive-module",
        confidence=0.8,
        proposals=(
            ProposedMemory(
                "sync proposed memory", MemoryKind.FACT, "cognitive-module", 0.8
            ),
        ),
    )
    with SyncAgentMemory.open(tmp_path / "memory.db", scope=scope) as memory:
        receipt = SyncHybridMemoryRuntime(memory, scope=scope).apply(
            validate_plan(scope, plan)
        )

        assert receipt == PlanApplyReceipt(proposal_count=1, applied_count=1)
        assert {record.content for record in memory.list()} == {"sync proposed memory"}


def test_sync_runtime_has_remember_get_and_forget_parity(tmp_path):
    scope = _scope("local")
    with SyncAgentMemory.open(tmp_path / "memory.db", scope=scope) as memory:
        runtime = SyncHybridMemoryRuntime(memory, scope=scope)
        remembered = runtime.remember(
            "sync facade lifecycle memory",
            kind=MemoryKind.FACT,
            metadata={"origin": "sync-test"},
            confidence=0.8,
        )

        fetched = runtime.get(remembered.id)
        forgotten = runtime.forget(remembered.id, reason="test cleanup")

    assert fetched == remembered
    assert fetched.metadata == {"origin": "sync-test"}
    assert forgotten.id == remembered.id


def test_sync_runtime_rejects_use_inside_an_active_event_loop(tmp_path):
    scope = _scope("local")

    async def use_sync_facade() -> None:
        with pytest.raises(AgentMemoryError, match="Use AgentMemory inside async code"):
            SyncHybridMemoryRuntime.open(tmp_path / "memory.db", scope=scope)

    asyncio.run(use_sync_facade())


def test_sync_runtime_rejects_an_inactive_plan_source_without_writing(tmp_path):
    database = tmp_path / "memory.db"
    scope = _scope("local")
    with SyncAgentMemory.open(database, scope=scope) as memory:
        source = memory.remember("sync superseded source", kind=MemoryKind.FACT)
        memory.supersede(
            source.id,
            "sync replacement source",
            effective_at=datetime.now(timezone.utc).isoformat(),
        )
        plan = CognitivePlan(
            scope=scope,
            provenance="reconstructive-recall",
            confidence=0.9,
            proposals=(
                ProposedMemory(
                    "sync plan must never be written",
                    MemoryKind.SUMMARY,
                    "gap-filling-job",
                    0.8,
                    source_memory_ids=(source.id,),
                ),
            ),
        )

        with pytest.raises(MemoryConflictError, match="source must be active"):
            SyncHybridMemoryRuntime(memory, scope=scope).apply(plan)

        assert "sync plan must never be written" not in {
            record.content for record in memory.list()
        }


@pytest.mark.asyncio
async def test_apply_persists_a_validated_plan_atomically_and_returns_content_free_receipt(
    tmp_path,
):
    scope = _scope("local")
    plan = CognitivePlan(
        scope=scope,
        provenance="cognitive-module",
        confidence=0.8,
        proposals=(
            ProposedMemory(
                "first proposed memory", MemoryKind.FACT, "cognitive-module", 0.8
            ),
            ProposedMemory(
                "second proposed memory",
                MemoryKind.OBSERVATION,
                "cognitive-module",
                0.8,
            ),
        ),
    )

    async with await AgentMemory.open(tmp_path / "memory.db", scope=scope) as memory:
        runtime = HybridMemoryRuntime(memory, scope=scope)
        receipt = await runtime.apply(
            ValidatedPlan(scope=scope, plan=plan, proposal_count=2)
        )

        assert isinstance(receipt, PlanApplyReceipt)
        assert receipt.applied_count == 2
        assert receipt.proposal_count == 2
        assert not hasattr(receipt, "content")
        assert {record.content for record in await memory.list()} == {
            "first proposed memory",
            "second proposed memory",
        }


@pytest.mark.asyncio
async def test_apply_persists_synthetic_provenance_and_source_ids(tmp_path):
    scope = _scope("local")

    async with await AgentMemory.open(tmp_path / "memory.db", scope=scope) as memory:
        first_source = await memory.remember("first source memory")
        second_source = await memory.remember("second source memory")
        plan = CognitivePlan(
            scope=scope,
            provenance="reconstructive-recall",
            confidence=0.9,
            proposals=(
                ProposedMemory(
                    "synthetic memory with sources",
                    MemoryKind.SUMMARY,
                    "gap-filling-job",
                    0.8,
                    source_memory_ids=(first_source.id, second_source.id),
                ),
            ),
        )
        runtime = HybridMemoryRuntime(memory, scope=scope)
        await runtime.apply(plan)
        stored = next(
            record
            for record in await memory.list()
            if record.content == "synthetic memory with sources"
        )
        recalled = await runtime.recall(scope, "synthetic memory sources")

    assert stored.metadata == {
        "cognitive": {
            "synthetic": True,
            "plan_provenance": "reconstructive-recall",
            "proposal_provenance": "gap-filling-job",
            "source_memory_ids": (first_source.id, second_source.id),
        }
    }
    assert recalled[0].memory.id == stored.id
    assert recalled[0].memory.metadata == stored.metadata


@pytest.mark.asyncio
async def test_apply_rejects_a_foreign_source_id_without_local_writes(tmp_path):
    database = tmp_path / "memory.db"
    local_scope = _scope("local")
    foreign_scope = _scope("foreign")
    async with await AgentMemory.open(database, scope=local_scope) as local_memory:
        async with await AgentMemory.open(
            database, scope=foreign_scope
        ) as foreign_memory:
            foreign = await foreign_memory.remember("foreign source memory")

        plan = CognitivePlan(
            scope=local_scope,
            provenance="reconstructive-recall",
            confidence=0.9,
            proposals=(
                ProposedMemory(
                    "must never be written",
                    MemoryKind.SUMMARY,
                    "gap-filling-job",
                    0.8,
                    source_memory_ids=(foreign.id,),
                ),
            ),
        )

        with pytest.raises(MemoryNotFoundError, match="not found in this scope"):
            await HybridMemoryRuntime(local_memory, scope=local_scope).apply(plan)

        assert await local_memory.list() == []


@pytest.mark.asyncio
async def test_apply_rejects_superseded_or_contradicted_sources_without_writes(
    tmp_path,
):
    database = tmp_path / "memory.db"
    scope = _scope("local")
    async with await AgentMemory.open(database, scope=scope) as memory:
        superseded = await memory.remember("superseded source", kind=MemoryKind.FACT)
        await memory.supersede(
            superseded.id,
            "replacement source",
            effective_at=datetime.now(timezone.utc).isoformat(),
        )
        contradicted = await memory.remember("contradicted source")
        with sqlite3.connect(database) as connection:
            connection.execute(
                "UPDATE memories SET status = ? WHERE id = ?",
                ("contradicted", contradicted.id),
            )

        runtime = HybridMemoryRuntime(memory, scope=scope)
        for source_id in (superseded.id, contradicted.id):
            plan = CognitivePlan(
                scope=scope,
                provenance="reconstructive-recall",
                confidence=0.9,
                proposals=(
                    ProposedMemory(
                        "must never be written",
                        MemoryKind.SUMMARY,
                        "gap-filling-job",
                        0.8,
                        source_memory_ids=(source_id,),
                    ),
                ),
            )
            before = [record.id for record in await memory.list()]

            with pytest.raises(MemoryConflictError, match="source must be active"):
                await runtime.apply(plan)

            assert [record.id for record in await memory.list()] == before


@pytest.mark.asyncio
async def test_apply_rejects_unvalidated_low_confidence_or_wrong_scope_before_writing(
    tmp_path,
):
    scope = _scope("local")
    foreign_scope = _scope("foreign")
    low_confidence = CognitivePlan(
        scope=scope,
        provenance="cognitive-module",
        confidence=0.49,
        proposals=(
            ProposedMemory(
                "low confidence memory", MemoryKind.FACT, "cognitive-module", 0.8
            ),
        ),
    )

    async with await AgentMemory.open(tmp_path / "memory.db", scope=scope) as memory:
        runtime = HybridMemoryRuntime(memory, scope=scope)
        forged_plan = CognitivePlan(
            scope=scope,
            provenance="cognitive-module",
            confidence=0.8,
            proposals=(
                ProposedMemory(
                    "valid before mutation", MemoryKind.FACT, "cognitive-module", 0.8
                ),
            ),
        )
        object.__setattr__(forged_plan.proposals[0], "content", " ")
        with pytest.raises(ValueError, match="content must not be blank"):
            await runtime.apply(
                ValidatedPlan(scope=scope, plan=forged_plan, proposal_count=1)
            )
        with pytest.raises(ValueError, match="confidence"):
            await runtime.apply(low_confidence)
        with pytest.raises(ExactScopeError):
            await runtime.apply(
                CognitivePlan(
                    scope=foreign_scope,
                    provenance="cognitive-module",
                    confidence=0.8,
                    proposals=(
                        ProposedMemory(
                            "foreign memory", MemoryKind.FACT, "cognitive-module", 0.8
                        ),
                    ),
                )
            )
        assert await memory.list() == []


@pytest.mark.asyncio
async def test_recall_pages_past_one_thousand_scope_local_candidates_and_reports_content_free_metadata(
    tmp_path,
):
    scope = _scope("local")
    foreign_scope = _scope("foreign")
    async with await AgentMemory.open(tmp_path / "memory.db", scope=scope) as memory:
        target = await memory.remember("apple")
        await memory.remember_many(
            tuple(
                MemoryWrite("banana distractor", MemoryKind.OBSERVATION, 1.0)
                for _ in range(1001)
            )
        )
        async with await AgentMemory.open(
            tmp_path / "memory.db", scope=foreign_scope
        ) as foreign_memory:
            foreign = await foreign_memory.remember("apple")

        runtime = HybridMemoryRuntime(memory, scope=scope, candidate_budget=1002)
        results = await runtime.recall(scope, "apples")

    assert results[0].memory.id == target.id
    assert results[0].lexical_score == 0.0
    assert foreign.id not in {result.memory.id for result in results}
    assert runtime.last_retrieval_observability.candidate_count == 1002
    assert runtime.last_retrieval_observability.scoring_version == SCORING_VERSION
    assert not hasattr(runtime.last_retrieval_observability, "content")


@pytest.mark.asyncio
async def test_recall_candidate_budget_bounds_paged_scan(tmp_path):
    scope = _scope("local")
    async with await AgentMemory.open(tmp_path / "memory.db", scope=scope) as memory:
        target = await memory.remember("needle precise ranking phrase")
        await memory.remember_many(
            tuple(
                MemoryWrite("needle distractor", MemoryKind.OBSERVATION, 1.0)
                for _ in range(1001)
            )
        )

        runtime = HybridMemoryRuntime(memory, scope=scope, candidate_budget=1000)
        results = await runtime.recall(scope, "needle precise ranking phrase")

    assert target.id not in {result.memory.id for result in results}
    assert runtime.last_retrieval_observability.candidate_count == 1000


@pytest.mark.asyncio
async def test_recall_filters_hidden_memory_ids_before_limit_truncation_and_reuses_hdv_cache(
    tmp_path,
):
    scope = _scope("local")
    async with await AgentMemory.open(tmp_path / "memory.db", scope=scope) as memory:
        a = await memory.remember("Postgres port 9999", kind=MemoryKind.FACT)
        b = await memory.remember(
            "The development Postgres port is 5432.", kind=MemoryKind.FACT
        )
        c = await memory.remember(
            "Postgres port 9999 legacy note", kind=MemoryKind.FACT
        )
        pref = await memory.remember(
            "Postgres port preference uses 5432", kind=MemoryKind.PREFERENCE
        )

        runtime = HybridMemoryRuntime(memory, scope=scope)

        # Without hidden IDs, `a` matches exact query strongly.
        unfiltered = await runtime.recall(scope, "Postgres port 9999", limit=1)
        assert unfiltered[0].memory.id == a.id

        # Hiding `a` must return visible hits at BOTH limit=1 and limit=2 (not empty!).
        hidden_one_lim1 = await runtime.recall(
            scope, "Postgres port 9999", limit=1, hidden_memory_ids={a.id}
        )
        hidden_one_lim2 = await runtime.recall(
            scope, "Postgres port 9999", limit=2, hidden_memory_ids={a.id}
        )
        assert len(hidden_one_lim1) == 1
        assert hidden_one_lim1[0].memory.id != a.id
        assert len(hidden_one_lim2) == 2
        assert a.id not in {hit.memory.id for hit in hidden_one_lim2}

        # Multiple hidden top hits still return `b` cleanly at limit=1 with kind=FACT.
        hidden_multi = await runtime.recall(
            scope,
            "Postgres port 9999",
            limit=1,
            hidden_memory_ids={a.id, c.id},
            kind=MemoryKind.FACT,
        )
        assert [hit.memory.id for hit in hidden_multi] == [b.id]

        # Kind filter returns only PREFERENCE records.
        pref_hits = await runtime.recall(
            scope, "Postgres port", limit=5, kind=MemoryKind.PREFERENCE
        )
        assert [hit.memory.id for hit in pref_hits] == [pref.id]

        # Hiding all records returns empty tuple cleanly.
        all_hidden = await runtime.recall(
            scope,
            "Postgres port 9999",
            limit=5,
            hidden_memory_ids={a.id, b.id, c.id, pref.id},
        )
        assert all_hidden == ()

        # Vector cache must record hits across repeated recalls (v5-M8).
        stats = runtime.vector_cache.stats()
        assert stats.hits > 0
        assert stats.size > 0


def test_sync_runtime_recall_filters_hidden_and_kind_before_limit_with_cache(tmp_path):
    scope = _scope("sync-local")
    with SyncAgentMemory.open(tmp_path / "sync_memory.db", scope=scope) as memory:
        a = memory.remember("Postgres port 9999", kind=MemoryKind.FACT)
        b = memory.remember(
            "The development Postgres port is 5432.", kind=MemoryKind.FACT
        )
        runtime = SyncHybridMemoryRuntime(memory, scope=scope)

        for lim in (1, 2):
            hits = runtime.recall(
                scope,
                "Postgres port 9999",
                limit=lim,
                hidden_memory_ids={a.id},
                kind=MemoryKind.FACT,
            )
            assert [hit.memory.id for hit in hits] == [b.id]

        assert runtime.vector_cache.stats().hits >= 1
        with pytest.raises(TypeError, match="hidden_memory_ids"):
            runtime.recall(scope, "Postgres", hidden_memory_ids="not-a-set")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="kind"):
            runtime.recall(scope, "Postgres", kind="fact")  # type: ignore[arg-type]
