"""Async and explicit sync composition for the hybrid retrieval runtime."""

from __future__ import annotations

import math
import sqlite3
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryEventType,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    MemoryWrite,
    SyncAgentMemory,
)
from mnemocore.agent_memory.sqlite_writes import _connection_scope

from .associative import AssociativeHit, bitemporal_ppr
from .contracts import (
    SCORING_VERSION,
    ExactScopeError,
    HybridRecallResult,
    RetrievalObservability,
    RetrievalRequest,
)
from .fts_index import ScopedFTSIndex
from .graph_builder import ScopedGraphIndex, infer_associative_edges
from .planner import (
    RetrievalPlan,
    filter_records_by_temporal_plan,
    plan_retrieval,
)
from .plans import (
    MINIMUM_APPLY_CONFIDENCE,
    CognitivePlan,
    ProposedMemory,
    ValidatedPlan,
    validate_plan,
)
from .projection_store import ScopedProjectionStore
from .retrieval import (
    AbstentionConfig,
    AbstentionDecision,
    BinaryHDV,
    DecayConfig,
    FusionMode,
    HybridRetriever,
    evaluate_abstention,
    informative_query_coverage,
    lexical_similarity,
)
from .semantic import ScopedEmbeddingCache, SemanticEmbedder
from .vector_cache import ScopedHDVCache


@dataclass(frozen=True, slots=True)
class PlanApplyReceipt:
    """Content-free count-only receipt for one atomically applied plan."""

    proposal_count: int
    applied_count: int

    def __post_init__(self) -> None:
        if self.proposal_count < 1 or self.applied_count != self.proposal_count:
            raise ValueError("applied_count must equal a positive proposal_count")


@dataclass(frozen=True, slots=True)
class PlannedRetrievalResponse:
    """Full response returned by ``recall_with_plan`` including intent & PPR traces."""

    results: tuple[HybridRecallResult, ...]
    plan: RetrievalPlan
    abstained: bool
    abstention: AbstentionDecision
    fts_backend: str
    candidate_count: int
    ppr_hits: tuple[AssociativeHit, ...] = ()


DEFAULT_CANDIDATE_BUDGET = 5_000
MAX_CANDIDATE_BUDGET = 10_000
DEFAULT_RUNTIME_PREFILTER_THRESHOLD = 1_500
_CANDIDATE_PAGE_SIZE = 1_000
_PPR_INHIBITION_DECAY = 0.85


def _validate_candidate_budget(candidate_budget: int) -> int:
    if (
        not isinstance(candidate_budget, int)
        or isinstance(candidate_budget, bool)
        or not 1 <= candidate_budget <= MAX_CANDIDATE_BUDGET
    ):
        raise ValueError(
            f"candidate_budget must be between 1 and {MAX_CANDIDATE_BUDGET}"
        )
    return candidate_budget


def _validate_ppr_weight(ppr_weight: float) -> float:
    if (
        isinstance(ppr_weight, bool)
        or not isinstance(ppr_weight, (int, float))
        or not math.isfinite(ppr_weight)
        or not 0.0 <= ppr_weight <= 1.0
    ):
        raise ValueError("ppr_weight must be a finite number between 0.0 and 1.0")
    return float(ppr_weight)


def _plan_writes(validated_plan: ValidatedPlan) -> tuple[MemoryWrite, ...]:
    plan = validated_plan.plan
    return tuple(
        MemoryWrite(
            content=proposal.content,
            kind=proposal.kind,
            confidence=proposal.confidence,
            metadata={
                "cognitive": {
                    "synthetic": True,
                    "plan_provenance": plan.provenance,
                    "proposal_provenance": proposal.provenance,
                    "source_memory_ids": proposal.source_memory_ids,
                }
            },
        )
        for proposal in plan.proposals
    )


def _freshly_validate(
    scope: MemoryScope, candidate: CognitivePlan | ValidatedPlan
) -> ValidatedPlan:
    if isinstance(candidate, ValidatedPlan):
        candidate = candidate.plan
    return validate_plan(
        scope,
        candidate,
        min_confidence=MINIMUM_APPLY_CONFIDENCE,
        revalidate=True,
    )


def _plan_source_ids(validated_plan: ValidatedPlan) -> tuple[str, ...]:
    """Return deterministic de-duplicated source IDs for an atomic precondition."""
    return tuple(
        dict.fromkeys(
            source_id
            for proposal in validated_plan.plan.proposals
            for source_id in proposal.source_memory_ids
        )
    )


def _persist_plan_derived_relations(
    path: Path,
    scope: MemoryScope,
    records: Sequence[MemoryRecord],
    proposals: Sequence[ProposedMemory],
) -> None:
    """Persist ``derived_from`` lineage relations for plan proposals with sources."""
    with _connection_scope(path) as connection:
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("BEGIN IMMEDIATE")
            for record, proposal in zip(records, proposals, strict=True):
                if not proposal.source_memory_ids:
                    continue
                ev_row = connection.execute(
                    "SELECT id, created_at FROM memory_events "
                    "WHERE scope_key = ? AND memory_id = ? AND event_type = ? "
                    "ORDER BY created_at ASC, id ASC LIMIT 1",
                    (scope.scope_key, record.id, MemoryEventType.REMEMBERED.value),
                ).fetchone()
                if ev_row is None:
                    continue
                event_id = str(ev_row["id"])
                created_ts = str(ev_row["created_at"])
                for source_id in dict.fromkeys(proposal.source_memory_ids):
                    relation_id = f"{record.id}:derived_from:{source_id}"
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO memory_relations (
                            id, scope_key, source_id, target_id, relation_type,
                            valid_from, valid_to, confidence, event_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            relation_id,
                            scope.scope_key,
                            record.id,
                            source_id,
                            "derived_from",
                            None,
                            None,
                            record.confidence,
                            event_id,
                            created_ts,
                        ),
                    )
            connection.commit()
        except Exception:
            connection.rollback()
            raise


async def _record_plan_lineage_async(
    memory: AgentMemory,
    scope: MemoryScope,
    records: Sequence[MemoryRecord],
    proposals: Sequence[ProposedMemory],
) -> None:
    if not any(proposal.source_memory_ids for proposal in proposals):
        return
    store = getattr(memory, "_store", None)
    run_op = getattr(store, "_run", None)
    if callable(run_op) and getattr(store, "_path", None) is not None:
        await run_op(_persist_plan_derived_relations, scope, records, proposals)


def _require_client_scope(memory: AgentMemory, scope: MemoryScope) -> None:
    """Reject an explicit runtime scope that is not the client's bound scope."""
    bound_scope = memory._scope
    if bound_scope != scope:
        raise ExactScopeError("runtime scope does not match the AgentMemory scope")


def _normalize_hidden_ids(
    hidden_memory_ids: AbstractSet[str] | None,
) -> frozenset[str]:
    if hidden_memory_ids is None:
        return frozenset()
    if isinstance(hidden_memory_ids, (str, bytes)) or not isinstance(
        hidden_memory_ids, AbstractSet
    ):
        raise TypeError("hidden_memory_ids must be a set of memory IDs or None")
    normalized: set[str] = set()
    for memory_id in hidden_memory_ids:
        if not isinstance(memory_id, str) or not memory_id:
            raise ValueError("hidden_memory_ids must contain non-empty strings")
        normalized.add(memory_id)
    return frozenset(normalized)


def _validate_optional_kind(kind: MemoryKind | None) -> MemoryKind | None:
    if kind is not None and not isinstance(kind, MemoryKind):
        raise TypeError("kind must be a MemoryKind or None")
    return kind


def _has_temporal_filter(plan: RetrievalPlan) -> bool:
    t = plan.temporal
    return bool(
        t.matched_phrases
        or t.valid_at is not None
        or t.window_start is not None
        or t.window_end is not None
    )


def _blend_ppr_with_lateral_inhibition(
    *,
    stage1_results: Sequence[HybridRecallResult],
    ppr_hits: Sequence[AssociativeHit],
    records_by_id: Mapping[str, MemoryRecord],
    query: str,
    vector_cache: ScopedHDVCache,
    ppr_weight: float,
    limit: int,
) -> tuple[HybridRecallResult, ...]:
    """Blend stage-1 hybrid scores with PPR activation + lateral inhibition.

    Applies SYNAPSE-inspired lateral inhibition to non-seed multi-hop nodes
    originating from the same seed branch so one dense hub does not crowd out
    complementary evidence chains.
    """
    if not ppr_hits or ppr_weight <= 0.0:
        return tuple(stage1_results[:limit])

    max_ppr = max((hit.ppr_score for hit in ppr_hits), default=0.0)
    if max_ppr <= 0.0:
        return tuple(stage1_results[:limit])

    stage1_by_id = {result.memory.id: result for result in stage1_results}
    query_hdv = BinaryHDV.encode(query)
    seed_branch_counts: dict[str, int] = defaultdict(int)
    ppr_norm_by_id: dict[str, float] = {}

    for hit in ppr_hits:
        if hit.memory_id not in records_by_id:
            continue
        norm = hit.ppr_score / max_ppr
        if hit.hop_distance >= 1 and hit.evidence_path:
            branch_root = hit.evidence_path[0]
            prior_siblings = seed_branch_counts[branch_root]
            if prior_siblings > 0:
                norm *= _PPR_INHIBITION_DECAY**prior_siblings
            seed_branch_counts[branch_root] = prior_siblings + 1
        ppr_norm_by_id[hit.memory_id] = norm

    merged: dict[str, HybridRecallResult] = {}
    for mid, base in stage1_by_id.items():
        ppr_val = ppr_norm_by_id.get(mid, 0.0)
        blended = (1.0 - ppr_weight) * base.score + ppr_weight * ppr_val
        merged[mid] = HybridRecallResult(
            memory=base.memory,
            lexical_score=base.lexical_score,
            hdv_score=base.hdv_score,
            score=max(0.0, min(1.0, blended)),
        )

    for mid, ppr_val in ppr_norm_by_id.items():
        if mid in merged:
            continue
        memory = records_by_id[mid]
        lex = lexical_similarity(query, memory.content)
        rec_hdv = vector_cache.get_or_encode(memory, encode=BinaryHDV.encode)
        hdv = BinaryHDV.similarity_from_vectors(query_hdv, rec_hdv)
        base_score = 0.5 * lex + 0.5 * hdv
        blended = (1.0 - ppr_weight) * base_score + ppr_weight * ppr_val
        merged[mid] = HybridRecallResult(
            memory=memory,
            lexical_score=lex,
            hdv_score=hdv,
            score=max(0.0, min(1.0, blended)),
        )

    ranked = sorted(
        merged.values(),
        key=lambda result: (
            -result.score,
            -result.lexical_score,
            -result.hdv_score,
            result.memory.id,
        ),
    )
    return tuple(ranked[:limit])


def _execute_planned_retrieval(
    *,
    scope: MemoryScope,
    query: str,
    limit: int,
    hidden_set: frozenset[str],
    kind_filter: MemoryKind | None,
    candidate_budget: int,
    active_records: tuple[MemoryRecord, ...],
    graph_active_records: tuple[MemoryRecord, ...],
    superseded_records: tuple[MemoryRecord, ...],
    fts_index: ScopedFTSIndex,
    vector_cache: ScopedHDVCache,
    embedding_cache: ScopedEmbeddingCache | None,
    retriever: HybridRetriever,
    decay: DecayConfig | None,
    enable_planning: bool,
    enable_ppr: bool,
    ppr_weight: float,
    graph_index: ScopedGraphIndex,
    watermark: tuple[int, int, str] | None,
    reference_time: datetime | None,
    utility_scores: Mapping[str, float] | None,
    utility_weight: float,
    abstention_override: AbstentionConfig | None,
) -> PlannedRetrievalResponse:
    plan = plan_retrieval(
        query,
        reference_time=reference_time,
        enable_ppr=enable_ppr,
        enable_temporal=enable_planning,
        enable_decay=decay is not None and decay.enabled,
    )

    temporal_active = enable_planning and _has_temporal_filter(plan)
    if temporal_active:
        combined: dict[str, MemoryRecord] = {r.id: r for r in active_records}
        for rec in superseded_records:
            combined.setdefault(rec.id, rec)
        pool: Sequence[MemoryRecord] = filter_records_by_temporal_plan(
            tuple(combined.values()), plan.temporal
        )
        can_reuse_fts = False
    else:
        pool = active_records
        can_reuse_fts = (
            kind_filter is None or len(active_records) <= retriever._prefilter_threshold
        )

    visible_records: list[MemoryRecord] = []
    for record in pool:
        if hidden_set and record.id in hidden_set:
            continue
        if kind_filter is not None and record.kind != kind_filter:
            continue
        visible_records.append(record)

    # Candidate count reflects the full visible scope-budgeted pool before
    # query-specific pruning.
    candidate_count = len(visible_records)
    effective_query = plan.effective_query if enable_planning else query
    stage1_limit = max(limit * 3, 20) if (enable_ppr and plan.use_ppr) else limit
    request = RetrievalRequest(scope=scope, query=effective_query, limit=stage1_limit)

    effective_abstention = (
        retriever._abstention if abstention_override is None else abstention_override
    )
    defer_abstention = bool(
        effective_abstention.enabled
        and enable_planning
        and enable_ppr
        and plan.use_ppr
        and ppr_weight > 0.0
        and len(visible_records) >= 2
    )
    stage1_abstention = (
        AbstentionConfig(enabled=False) if defer_abstention else abstention_override
    )

    active_retriever = (
        retriever
        if stage1_abstention is None
        else HybridRetriever(
            fusion_mode=retriever._fusion_mode,
            fts_weight=retriever._fts_weight,
            lexical_weight=retriever._lexical_weight,
            hdv_weight=retriever._hdv_weight,
            rrf_k=retriever._rrf_k,
            hdv_min_similarity=retriever._hdv_min_similarity,
            use_fts5=retriever._use_fts5,
            abstention=stage1_abstention,
            prefilter_threshold=retriever._prefilter_threshold,
            prefilter_max_candidates=retriever._prefilter_max_candidates,
            prefilter_recent_fallback=retriever._prefilter_recent_fallback,
            embedder=retriever._embedder,
            semantic_weight=retriever._semantic_weight,
            semantic_screen_k=retriever._semantic_screen_k,
        )
    )

    active_decay = decay if (decay is not None and plan.use_decay) else None
    strategy_boosts = (
        plan.strategy_boosts
        if (enable_planning and active_retriever._fusion_mode == "rrf")
        else None
    )

    response = active_retriever.retrieve_with_abstention(
        request,
        visible_records,
        fts_index=fts_index if can_reuse_fts else None,
        vector_cache=vector_cache,
        utility_scores=utility_scores,
        hidden_memory_ids=hidden_set if hidden_set else None,
        utility_weight=utility_weight,
        decay=active_decay,
        reference_time=reference_time,
        strategy_boosts=strategy_boosts,
        embedding_cache=embedding_cache,
        historical=temporal_active,
    )

    ppr_hits: tuple[AssociativeHit, ...] = ()
    final_results = response.results

    if (
        not response.abstained
        and enable_planning
        and enable_ppr
        and plan.use_ppr
        and ppr_weight > 0.0
        and len(visible_records) >= 2
        and response.results
    ):
        edges = graph_index.sync_records(
            graph_active_records,
            hdv_cache=vector_cache,
            watermark=watermark,
        )
        if temporal_active and superseded_records:
            # Ephemeral historical overlay: avoid thrashing persistent active-only
            # graph_index state when alternating temporal and normal queries.
            overlay_pool = tuple(
                {r.id: r for r in (*visible_records, *superseded_records)}.values()
            )
            overlay_edges = infer_associative_edges(
                overlay_pool, hdv_cache=vector_cache
            )
            if overlay_edges:
                edge_map = {
                    (e.source_id, e.target_id, e.relation_type): e for e in edges
                }
                for e in overlay_edges:
                    edge_map.setdefault((e.source_id, e.target_id, e.relation_type), e)
                edges = tuple(edge_map.values())

        if edges:
            seed_scores = {
                hit.memory.id: max(hit.score, 1e-6)
                for hit in response.results[: max(5, limit)]
            }
            ppr_list = bitemporal_ppr(
                seed_scores,
                visible_records,
                edges,
                scope=scope,
                valid_at=plan.temporal.valid_at,
                limit=max(limit * 3, 20),
            )
            ppr_hits = tuple(ppr_list)
            if ppr_hits:
                records_by_id = {record.id: record for record in visible_records}
                final_results = _blend_ppr_with_lateral_inhibition(
                    stage1_results=response.results,
                    ppr_hits=ppr_hits,
                    records_by_id=records_by_id,
                    query=effective_query,
                    vector_cache=vector_cache,
                    ppr_weight=ppr_weight,
                    limit=limit,
                )

    final_results = tuple(final_results[:limit])
    final_abstained = response.abstained
    final_abstention = response.abstention

    if defer_abstention:
        if not final_results:
            final_abstention = AbstentionDecision(
                abstained=True,
                reason="no_candidates",
                top_score=0.0,
                margin=0.0,
            )
            final_abstained = True
        else:
            top = final_results[0]
            second_score = final_results[1].score if len(final_results) > 1 else 0.0
            margin = round(max(0.0, top.score - second_score), 6)
            if top.lexical_score > 0.0:
                if top.score < effective_abstention.min_top_score:
                    final_abstention = AbstentionDecision(
                        abstained=True,
                        reason="below_score_floor",
                        top_score=top.score,
                        margin=margin,
                    )
                    final_abstained = True
                else:
                    combined_evidence = (
                        " ".join(r.memory.content for r in final_results)
                        if bool(ppr_hits)
                        else top.memory.content
                    )
                    matched, total, coverage = informative_query_coverage(
                        effective_query, combined_evidence
                    )
                    if (
                        total >= 2
                        and effective_abstention.require_multi_term_match
                        and matched < 2
                    ) or (
                        total >= 1
                        and coverage < effective_abstention.min_query_term_coverage
                    ):
                        final_abstention = AbstentionDecision(
                            abstained=True,
                            reason="insufficient_query_coverage",
                            top_score=top.score,
                            margin=margin,
                        )
                        final_abstained = True
                    else:
                        final_abstention = AbstentionDecision(
                            abstained=False,
                            reason="confident",
                            top_score=top.score,
                            margin=margin,
                        )
                        final_abstained = False
            else:
                # Non-lexical (semantic/HDV-only) multi-hop query: rely on stage-1
                # raw semantic/HDV confidence gate.
                sem_check = evaluate_abstention(
                    response.results,
                    effective_abstention,
                    has_lexical_evidence=False,
                    query=effective_query,
                )
                # Note: if semantic embedder backed stage-1, check if stage-1
                # would have passed with semantic_scores by inspecting score floor.
                if (
                    retriever._embedder is not None
                    and retriever._semantic_weight > 0.0
                    and response.results
                    and response.results[0].score
                    >= effective_abstention.min_hdv_only_score
                    * retriever._semantic_weight
                ):
                    if (
                        len(response.results)
                        >= effective_abstention.min_flat_candidates
                    ):
                        med_score = statistics.median(r.score for r in response.results)
                        spread = response.results[0].score - med_score
                        if spread < effective_abstention.min_spread:
                            final_abstention = AbstentionDecision(
                                abstained=True,
                                reason="flat_score_distribution",
                                top_score=top.score,
                                margin=round(max(0.0, spread), 6),
                            )
                            final_abstained = True
                        else:
                            final_abstention = AbstentionDecision(
                                abstained=False,
                                reason="confident",
                                top_score=top.score,
                                margin=margin,
                            )
                            final_abstained = False
                    else:
                        final_abstention = AbstentionDecision(
                            abstained=False,
                            reason="confident",
                            top_score=top.score,
                            margin=margin,
                        )
                        final_abstained = False
                else:
                    final_abstention = sem_check
                    final_abstained = sem_check.abstained
        if final_abstained:
            final_results = ()

    return PlannedRetrievalResponse(
        results=final_results,
        plan=plan,
        abstained=final_abstained,
        abstention=final_abstention,
        fts_backend=response.fts_backend,
        candidate_count=candidate_count,
        ppr_hits=ppr_hits,
    )


class HybridMemoryRuntime:
    """An async exact-scope retrieval runtime backed solely by AgentMemory."""

    def __init__(
        self,
        memory: AgentMemory,
        *,
        scope: MemoryScope,
        candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
        fusion_mode: FusionMode = "convex",
        abstention: AbstentionConfig | None = None,
        decay: DecayConfig | None = None,
        enable_planning: bool = True,
        enable_ppr: bool = True,
        ppr_weight: float = 0.25,
        prefilter_threshold: int = DEFAULT_RUNTIME_PREFILTER_THRESHOLD,
        embedder: SemanticEmbedder | None = None,
        semantic_weight: float = 0.0,
        projection_store: ScopedProjectionStore | None = None,
        persist_projections: bool = False,
        owns_projection_store: bool = False,
    ) -> None:
        if not isinstance(memory, AgentMemory):
            raise TypeError("memory must be an AgentMemory")
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        if not isinstance(owns_projection_store, bool):
            raise TypeError("owns_projection_store must be a bool")
        _require_client_scope(memory, scope)
        if projection_store is not None:
            if not isinstance(projection_store, ScopedProjectionStore):
                raise TypeError("projection_store must be a ScopedProjectionStore")
            if projection_store.scope != scope:
                raise ExactScopeError(
                    "projection_store scope does not match the runtime scope"
                )
        owned_projection_store: ScopedProjectionStore | None = None
        active_projection_store = projection_store
        if active_projection_store is None and persist_projections:
            store_path = getattr(memory._store, "_path", None)
            if isinstance(store_path, Path) and str(store_path) != ":memory:":
                owned_projection_store = ScopedProjectionStore.for_main_db(
                    store_path, scope=scope
                )
                active_projection_store = owned_projection_store

        try:
            self._memory = memory
            self._scope = scope
            self._candidate_budget = _validate_candidate_budget(candidate_budget)
            self._enable_planning = bool(enable_planning)
            self._enable_ppr = bool(enable_ppr)
            self._ppr_weight = _validate_ppr_weight(ppr_weight)
            self._decay = decay
            self._projection_store = active_projection_store
            self._owns_projection_store = owned_projection_store is not None or (
                active_projection_store is not None and owns_projection_store
            )
            self._vector_cache = ScopedHDVCache(scope)
            self._embedding_cache = (
                ScopedEmbeddingCache(scope, projection_store=active_projection_store)
                if embedder is not None
                else None
            )
            self._fts_index = ScopedFTSIndex(scope)
            self._graph_index = ScopedGraphIndex(
                scope, projection_store=active_projection_store
            )
            self._retriever = HybridRetriever(
                fusion_mode=fusion_mode,
                abstention=(
                    AbstentionConfig(enabled=False)
                    if abstention is None
                    else abstention
                ),
                prefilter_threshold=prefilter_threshold,
                embedder=embedder,
                semantic_weight=semantic_weight,
            )
            self._cached_watermark: tuple[int, int, str] | None = None
            self._cached_active_records: tuple[MemoryRecord, ...] = ()
            self._cached_superseded_records: tuple[MemoryRecord, ...] = ()
            self._superseded_loaded: bool = False
            self._last_retrieval_observability = RetrievalObservability(
                candidate_count=0
            )
        except BaseException:
            if owned_projection_store is not None:
                owned_projection_store.close()
            raise

    @classmethod
    async def open(
        cls,
        path: str | Path,
        *,
        scope: MemoryScope,
        candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
        fusion_mode: FusionMode = "convex",
        abstention: AbstentionConfig | None = None,
        decay: DecayConfig | None = None,
        enable_planning: bool = True,
        enable_ppr: bool = True,
        ppr_weight: float = 0.25,
        prefilter_threshold: int = DEFAULT_RUNTIME_PREFILTER_THRESHOLD,
        embedder: SemanticEmbedder | None = None,
        semantic_weight: float = 0.0,
        projection_store: ScopedProjectionStore | None = None,
        persist_projections: bool = False,
        owns_projection_store: bool = False,
    ) -> "HybridMemoryRuntime":
        """Open a runtime around a single scope-bound AgentMemory client."""
        memory = await AgentMemory.open(path, scope=scope)
        try:
            return cls(
                memory,
                scope=scope,
                candidate_budget=candidate_budget,
                fusion_mode=fusion_mode,
                abstention=abstention,
                decay=decay,
                enable_planning=enable_planning,
                enable_ppr=enable_ppr,
                ppr_weight=ppr_weight,
                prefilter_threshold=prefilter_threshold,
                embedder=embedder,
                semantic_weight=semantic_weight,
                projection_store=projection_store,
                persist_projections=persist_projections,
                owns_projection_store=owns_projection_store,
            )
        except BaseException:
            await memory.close()
            raise

    @property
    def last_retrieval_observability(self) -> RetrievalObservability:
        """Return content-free metadata for the most recent recall."""
        return self._last_retrieval_observability

    @property
    def vector_cache(self) -> ScopedHDVCache:
        """Return this runtime's ephemeral exact-scope BinaryHDV vector cache."""
        return self._vector_cache

    @property
    def fts_index(self) -> ScopedFTSIndex:
        """Return this runtime's ephemeral exact-scope FTS5/BM25 projection."""
        return self._fts_index

    @property
    def graph_index(self) -> ScopedGraphIndex:
        """Return this runtime's incremental exact-scope associative graph index."""
        return self._graph_index

    @property
    def projection_store(self) -> ScopedProjectionStore | None:
        """Return this runtime's optional sidecar projection store."""
        return self._projection_store

    def _invalidate_projections(self) -> None:
        self._cached_watermark = None
        self._superseded_loaded = False

    async def _page_records(
        self,
        *,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        kind: MemoryKind | None = None,
    ) -> tuple[MemoryRecord, ...]:
        records: list[MemoryRecord] = []
        scanned = 0
        offset = 0
        while scanned < self._candidate_budget:
            page_limit = min(_CANDIDATE_PAGE_SIZE, self._candidate_budget - scanned)
            if kind is not None:
                page = await self._memory.list(
                    kind=kind, status=status, limit=page_limit, offset=offset
                )
            else:
                page = await self._memory.list(
                    status=status, limit=page_limit, offset=offset
                )
            scanned += len(page)
            records.extend(page)
            if len(page) < page_limit:
                break
            offset += len(page)
        return tuple(records)

    async def _refresh_cache_if_needed(self) -> None:
        watermark_fn = getattr(self._memory._store, "scope_watermark", None)
        current_watermark: tuple[int, int, str] | None = (
            await watermark_fn(self._scope) if callable(watermark_fn) else None
        )
        if (
            current_watermark is not None
            and self._cached_watermark == current_watermark
        ):
            return

        active_records = await self._page_records(status=MemoryStatus.ACTIVE)
        self._cached_active_records = active_records
        self._cached_superseded_records = ()
        self._superseded_loaded = False
        self._fts_index.rebuild(active_records)
        self._vector_cache.sync_with(active_records)
        if self._embedding_cache is not None:
            self._embedding_cache.sync_with(active_records)
        self._graph_index.prune_missing({rec.id for rec in active_records})
        self._cached_watermark = current_watermark

    async def active_records_snapshot(self) -> tuple[MemoryRecord, ...]:
        """Return the cached exact-scope active records (refreshing if stale)."""
        await self._refresh_cache_if_needed()
        return self._cached_active_records

    async def recall_with_plan(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 10,
        hidden_memory_ids: AbstractSet[str] | None = None,
        kind: MemoryKind | None = None,
        reference_time: datetime | None = None,
        utility_scores: Mapping[str, float] | None = None,
        utility_weight: float = 0.0,
        abstention: AbstentionConfig | None = None,
    ) -> PlannedRetrievalResponse:
        """Retrieve scoped records with intent-aware planning, FTS5/HDV, and PPR."""
        request = RetrievalRequest(scope=scope, query=query, limit=limit)
        self._require_exact_scope(request.scope)
        hidden_set = _normalize_hidden_ids(hidden_memory_ids)
        kind_filter = _validate_optional_kind(kind)

        await self._refresh_cache_if_needed()

        active_pool = self._cached_active_records
        if (
            kind_filter is not None
            and len(self._cached_active_records) >= self._candidate_budget
        ):
            active_pool = await self._page_records(
                status=MemoryStatus.ACTIVE, kind=kind_filter
            )

        plan_preview = plan_retrieval(
            request.query,
            reference_time=reference_time,
            enable_ppr=self._enable_ppr,
            enable_temporal=self._enable_planning,
            enable_decay=self._decay is not None and self._decay.enabled,
        )
        if (
            self._enable_planning
            and _has_temporal_filter(plan_preview)
            and not self._superseded_loaded
        ):
            self._cached_superseded_records = await self._page_records(
                status=MemoryStatus.SUPERSEDED
            )
            self._superseded_loaded = True

        planned_response = _execute_planned_retrieval(
            scope=request.scope,
            query=request.query,
            limit=request.limit,
            hidden_set=hidden_set,
            kind_filter=kind_filter,
            candidate_budget=self._candidate_budget,
            active_records=active_pool,
            graph_active_records=self._cached_active_records,
            superseded_records=self._cached_superseded_records,
            fts_index=self._fts_index,
            vector_cache=self._vector_cache,
            embedding_cache=self._embedding_cache,
            retriever=self._retriever,
            decay=self._decay,
            enable_planning=self._enable_planning,
            enable_ppr=self._enable_ppr,
            ppr_weight=self._ppr_weight,
            graph_index=self._graph_index,
            watermark=self._cached_watermark,
            reference_time=reference_time,
            utility_scores=utility_scores,
            utility_weight=utility_weight,
            abstention_override=abstention,
        )

        self._last_retrieval_observability = RetrievalObservability(
            candidate_count=planned_response.candidate_count,
            scoring_version=SCORING_VERSION,
            abstained=planned_response.abstained,
            abstention_reason=planned_response.abstention.reason,
            intent=planned_response.plan.intent,
            ppr_used=bool(planned_response.ppr_hits),
            fts_backend=planned_response.fts_backend,
        )
        return planned_response

    async def recall(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 10,
        hidden_memory_ids: AbstractSet[str] | None = None,
        kind: MemoryKind | None = None,
        reference_time: datetime | None = None,
        utility_scores: Mapping[str, float] | None = None,
        utility_weight: float = 0.0,
    ) -> tuple[HybridRecallResult, ...]:
        """Retrieve only records whose scope is exactly ``scope``."""
        response = await self.recall_with_plan(
            scope,
            query,
            limit=limit,
            hidden_memory_ids=hidden_memory_ids,
            kind=kind,
            reference_time=reference_time,
            utility_scores=utility_scores,
            utility_weight=utility_weight,
        )
        return response.results

    async def remember(
        self,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: dict | None = None,
        confidence: float = 1.0,
    ) -> MemoryRecord:
        """Persist one record in this runtime's exact scope."""
        record = await self._memory.remember(
            content, kind=kind, metadata=metadata, confidence=confidence
        )
        watermark_fn = getattr(self._memory._store, "scope_watermark", None)
        if (
            self._cached_watermark is not None
            and len(self._cached_active_records) < self._candidate_budget
            and callable(watermark_fn)
        ):
            post_wm = await watermark_fn(self._scope)
            if (
                post_wm[0] == self._cached_watermark[0] + 1
                and post_wm[1] == self._cached_watermark[1] + 1
            ):
                self._cached_active_records = (record, *self._cached_active_records)
                self._fts_index.upsert(record)
                self._cached_watermark = post_wm
            else:
                self._invalidate_projections()
        else:
            self._invalidate_projections()
        return record

    async def get(self, memory_id: str) -> MemoryRecord:
        """Get one active record from this runtime's exact scope."""
        return await self._memory.get(memory_id)

    async def forget(
        self, memory_id: str, *, reason: str | None = None
    ) -> MemoryRecord:
        """Forget one record in this runtime's exact scope."""
        record = await self._memory.forget(memory_id, reason=reason)
        self._vector_cache.invalidate(memory_id)
        if self._embedding_cache is not None:
            self._embedding_cache.invalidate(memory_id)
        self._graph_index.invalidate(memory_id)
        watermark_fn = getattr(self._memory._store, "scope_watermark", None)
        if (
            self._cached_watermark is not None
            and len(self._cached_active_records) < self._candidate_budget
            and callable(watermark_fn)
        ):
            post_wm = await watermark_fn(self._scope)
            if post_wm[0] == self._cached_watermark[0] + 1 and post_wm[1] == max(
                0, self._cached_watermark[1] - 1
            ):
                self._cached_active_records = tuple(
                    r for r in self._cached_active_records if r.id != memory_id
                )
                self._fts_index.delete(memory_id)
                self._cached_watermark = post_wm
            else:
                self._invalidate_projections()
        else:
            self._invalidate_projections()
        return record

    async def apply(self, plan: CognitivePlan | ValidatedPlan) -> PlanApplyReceipt:
        """Freshly validate and atomically apply a remember-only cognitive plan."""
        validated_plan = _freshly_validate(self._scope, plan)
        records = await self._memory.remember_many_with_active_sources(
            _plan_writes(validated_plan),
            source_memory_ids=_plan_source_ids(validated_plan),
        )
        await _record_plan_lineage_async(
            self._memory, self._scope, records, validated_plan.plan.proposals
        )
        self._invalidate_projections()
        return PlanApplyReceipt(
            proposal_count=validated_plan.proposal_count,
            applied_count=len(records),
        )

    def _require_exact_scope(self, scope: MemoryScope) -> None:
        if scope != self._scope:
            raise ExactScopeError("requested scope does not match the runtime scope")

    async def close(self) -> None:
        self._vector_cache.clear()
        if self._embedding_cache is not None:
            self._embedding_cache.clear()
        self._fts_index.close()
        if self._owns_projection_store and self._projection_store is not None:
            self._projection_store.close()
        await self._memory.close()

    async def __aenter__(self) -> "HybridMemoryRuntime":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()


class SyncHybridMemoryRuntime:
    """Explicit synchronous facade with the same deterministic retrieval contract."""

    def __init__(
        self,
        memory: SyncAgentMemory,
        *,
        scope: MemoryScope,
        candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
        fusion_mode: FusionMode = "convex",
        abstention: AbstentionConfig | None = None,
        decay: DecayConfig | None = None,
        enable_planning: bool = True,
        enable_ppr: bool = True,
        ppr_weight: float = 0.25,
        prefilter_threshold: int = DEFAULT_RUNTIME_PREFILTER_THRESHOLD,
        embedder: SemanticEmbedder | None = None,
        semantic_weight: float = 0.0,
        projection_store: ScopedProjectionStore | None = None,
        persist_projections: bool = False,
        owns_projection_store: bool = False,
    ) -> None:
        if not isinstance(memory, SyncAgentMemory):
            raise TypeError("memory must be a SyncAgentMemory")
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        if not isinstance(owns_projection_store, bool):
            raise TypeError("owns_projection_store must be a bool")
        _require_client_scope(memory._client, scope)
        if projection_store is not None:
            if not isinstance(projection_store, ScopedProjectionStore):
                raise TypeError("projection_store must be a ScopedProjectionStore")
            if projection_store.scope != scope:
                raise ExactScopeError(
                    "projection_store scope does not match the runtime scope"
                )
        owned_projection_store: ScopedProjectionStore | None = None
        active_projection_store = projection_store
        if active_projection_store is None and persist_projections:
            store_path = getattr(memory._client._store, "_path", None)
            if isinstance(store_path, Path) and str(store_path) != ":memory:":
                owned_projection_store = ScopedProjectionStore.for_main_db(
                    store_path, scope=scope
                )
                active_projection_store = owned_projection_store

        try:
            self._memory = memory
            self._scope = scope
            self._candidate_budget = _validate_candidate_budget(candidate_budget)
            self._enable_planning = bool(enable_planning)
            self._enable_ppr = bool(enable_ppr)
            self._ppr_weight = _validate_ppr_weight(ppr_weight)
            self._decay = decay
            self._projection_store = active_projection_store
            self._owns_projection_store = owned_projection_store is not None or (
                active_projection_store is not None and owns_projection_store
            )
            self._vector_cache = ScopedHDVCache(scope)
            self._embedding_cache = (
                ScopedEmbeddingCache(scope, projection_store=active_projection_store)
                if embedder is not None
                else None
            )
            self._fts_index = ScopedFTSIndex(scope)
            self._graph_index = ScopedGraphIndex(
                scope, projection_store=active_projection_store
            )
            self._retriever = HybridRetriever(
                fusion_mode=fusion_mode,
                abstention=(
                    AbstentionConfig(enabled=False)
                    if abstention is None
                    else abstention
                ),
                prefilter_threshold=prefilter_threshold,
                embedder=embedder,
                semantic_weight=semantic_weight,
            )
            self._cached_watermark: tuple[int, int, str] | None = None
            self._cached_active_records: tuple[MemoryRecord, ...] = ()
            self._cached_superseded_records: tuple[MemoryRecord, ...] = ()
            self._superseded_loaded: bool = False
            self._last_retrieval_observability = RetrievalObservability(
                candidate_count=0
            )
        except BaseException:
            if owned_projection_store is not None:
                owned_projection_store.close()
            raise

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        scope: MemoryScope,
        candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
        fusion_mode: FusionMode = "convex",
        abstention: AbstentionConfig | None = None,
        decay: DecayConfig | None = None,
        enable_planning: bool = True,
        enable_ppr: bool = True,
        ppr_weight: float = 0.25,
        prefilter_threshold: int = DEFAULT_RUNTIME_PREFILTER_THRESHOLD,
        embedder: SemanticEmbedder | None = None,
        semantic_weight: float = 0.0,
        projection_store: ScopedProjectionStore | None = None,
        persist_projections: bool = False,
        owns_projection_store: bool = False,
    ) -> "SyncHybridMemoryRuntime":
        memory = SyncAgentMemory.open(path, scope=scope)
        try:
            return cls(
                memory,
                scope=scope,
                candidate_budget=candidate_budget,
                fusion_mode=fusion_mode,
                abstention=abstention,
                decay=decay,
                enable_planning=enable_planning,
                enable_ppr=enable_ppr,
                ppr_weight=ppr_weight,
                prefilter_threshold=prefilter_threshold,
                embedder=embedder,
                semantic_weight=semantic_weight,
                projection_store=projection_store,
                persist_projections=persist_projections,
                owns_projection_store=owns_projection_store,
            )
        except BaseException:
            memory.close()
            raise

    @property
    def last_retrieval_observability(self) -> RetrievalObservability:
        """Return content-free metadata for the most recent recall."""
        return self._last_retrieval_observability

    @property
    def vector_cache(self) -> ScopedHDVCache:
        """Return this runtime's ephemeral exact-scope BinaryHDV vector cache."""
        return self._vector_cache

    @property
    def fts_index(self) -> ScopedFTSIndex:
        """Return this runtime's ephemeral exact-scope FTS5/BM25 projection."""
        return self._fts_index

    @property
    def graph_index(self) -> ScopedGraphIndex:
        """Return this runtime's incremental exact-scope associative graph index."""
        return self._graph_index

    @property
    def projection_store(self) -> ScopedProjectionStore | None:
        """Return this runtime's optional sidecar projection store."""
        return self._projection_store

    def _invalidate_projections(self) -> None:
        self._cached_watermark = None
        self._superseded_loaded = False

    def _page_records(
        self,
        *,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        kind: MemoryKind | None = None,
    ) -> tuple[MemoryRecord, ...]:
        records: list[MemoryRecord] = []
        scanned = 0
        offset = 0
        while scanned < self._candidate_budget:
            page_limit = min(_CANDIDATE_PAGE_SIZE, self._candidate_budget - scanned)
            if kind is not None:
                page = self._memory.list(
                    kind=kind, status=status, limit=page_limit, offset=offset
                )
            else:
                page = self._memory.list(status=status, limit=page_limit, offset=offset)
            scanned += len(page)
            records.extend(page)
            if len(page) < page_limit:
                break
            offset += len(page)
        return tuple(records)

    def _refresh_cache_if_needed(self) -> None:
        watermark_fn = getattr(self._memory._client._store, "scope_watermark", None)
        current_watermark: tuple[int, int, str] | None = (
            self._memory._run(lambda: watermark_fn(self._scope))
            if callable(watermark_fn)
            else None
        )
        if (
            current_watermark is not None
            and self._cached_watermark == current_watermark
        ):
            return

        active_records = self._page_records(status=MemoryStatus.ACTIVE)
        self._cached_active_records = active_records
        self._cached_superseded_records = ()
        self._superseded_loaded = False
        self._fts_index.rebuild(active_records)
        self._vector_cache.sync_with(active_records)
        if self._embedding_cache is not None:
            self._embedding_cache.sync_with(active_records)
        self._graph_index.prune_missing({rec.id for rec in active_records})
        self._cached_watermark = current_watermark

    def active_records_snapshot(self) -> tuple[MemoryRecord, ...]:
        """Return the cached exact-scope active records (refreshing if stale)."""
        self._refresh_cache_if_needed()
        return self._cached_active_records

    def recall_with_plan(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 10,
        hidden_memory_ids: AbstractSet[str] | None = None,
        kind: MemoryKind | None = None,
        reference_time: datetime | None = None,
        utility_scores: Mapping[str, float] | None = None,
        utility_weight: float = 0.0,
        abstention: AbstentionConfig | None = None,
    ) -> PlannedRetrievalResponse:
        """Retrieve scoped records with intent-aware planning, FTS5/HDV, and PPR."""
        request = RetrievalRequest(scope=scope, query=query, limit=limit)
        self._require_exact_scope(request.scope)
        hidden_set = _normalize_hidden_ids(hidden_memory_ids)
        kind_filter = _validate_optional_kind(kind)

        self._refresh_cache_if_needed()

        active_pool = self._cached_active_records
        if (
            kind_filter is not None
            and len(self._cached_active_records) >= self._candidate_budget
        ):
            active_pool = self._page_records(
                status=MemoryStatus.ACTIVE, kind=kind_filter
            )

        plan_preview = plan_retrieval(
            request.query,
            reference_time=reference_time,
            enable_ppr=self._enable_ppr,
            enable_temporal=self._enable_planning,
            enable_decay=self._decay is not None and self._decay.enabled,
        )
        if (
            self._enable_planning
            and _has_temporal_filter(plan_preview)
            and not self._superseded_loaded
        ):
            self._cached_superseded_records = self._page_records(
                status=MemoryStatus.SUPERSEDED
            )
            self._superseded_loaded = True

        planned_response = _execute_planned_retrieval(
            scope=request.scope,
            query=request.query,
            limit=request.limit,
            hidden_set=hidden_set,
            kind_filter=kind_filter,
            candidate_budget=self._candidate_budget,
            active_records=active_pool,
            graph_active_records=self._cached_active_records,
            superseded_records=self._cached_superseded_records,
            fts_index=self._fts_index,
            vector_cache=self._vector_cache,
            embedding_cache=self._embedding_cache,
            retriever=self._retriever,
            decay=self._decay,
            enable_planning=self._enable_planning,
            enable_ppr=self._enable_ppr,
            ppr_weight=self._ppr_weight,
            graph_index=self._graph_index,
            watermark=self._cached_watermark,
            reference_time=reference_time,
            utility_scores=utility_scores,
            utility_weight=utility_weight,
            abstention_override=abstention,
        )

        self._last_retrieval_observability = RetrievalObservability(
            candidate_count=planned_response.candidate_count,
            scoring_version=SCORING_VERSION,
            abstained=planned_response.abstained,
            abstention_reason=planned_response.abstention.reason,
            intent=planned_response.plan.intent,
            ppr_used=bool(planned_response.ppr_hits),
            fts_backend=planned_response.fts_backend,
        )
        return planned_response

    def recall(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 10,
        hidden_memory_ids: AbstractSet[str] | None = None,
        kind: MemoryKind | None = None,
        reference_time: datetime | None = None,
        utility_scores: Mapping[str, float] | None = None,
        utility_weight: float = 0.0,
    ) -> tuple[HybridRecallResult, ...]:
        response = self.recall_with_plan(
            scope,
            query,
            limit=limit,
            hidden_memory_ids=hidden_memory_ids,
            kind=kind,
            reference_time=reference_time,
            utility_scores=utility_scores,
            utility_weight=utility_weight,
        )
        return response.results

    def remember(
        self,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: dict | None = None,
        confidence: float = 1.0,
    ) -> MemoryRecord:
        """Persist one record in this runtime's exact scope."""
        record = self._memory.remember(
            content, kind=kind, metadata=metadata, confidence=confidence
        )
        watermark_fn = getattr(self._memory._client._store, "scope_watermark", None)
        if (
            self._cached_watermark is not None
            and len(self._cached_active_records) < self._candidate_budget
            and callable(watermark_fn)
        ):
            post_wm = self._memory._run(lambda: watermark_fn(self._scope))
            if (
                post_wm[0] == self._cached_watermark[0] + 1
                and post_wm[1] == self._cached_watermark[1] + 1
            ):
                self._cached_active_records = (record, *self._cached_active_records)
                self._fts_index.upsert(record)
                self._cached_watermark = post_wm
            else:
                self._invalidate_projections()
        else:
            self._invalidate_projections()
        return record

    def get(self, memory_id: str) -> MemoryRecord:
        """Get one active record from this runtime's exact scope."""
        return self._memory.get(memory_id)

    def forget(self, memory_id: str, *, reason: str | None = None) -> MemoryRecord:
        """Forget one record in this runtime's exact scope."""
        record = self._memory.forget(memory_id, reason=reason)
        self._vector_cache.invalidate(memory_id)
        if self._embedding_cache is not None:
            self._embedding_cache.invalidate(memory_id)
        self._graph_index.invalidate(memory_id)
        watermark_fn = getattr(self._memory._client._store, "scope_watermark", None)
        if (
            self._cached_watermark is not None
            and len(self._cached_active_records) < self._candidate_budget
            and callable(watermark_fn)
        ):
            post_wm = self._memory._run(lambda: watermark_fn(self._scope))
            if post_wm[0] == self._cached_watermark[0] + 1 and post_wm[1] == max(
                0, self._cached_watermark[1] - 1
            ):
                self._cached_active_records = tuple(
                    r for r in self._cached_active_records if r.id != memory_id
                )
                self._fts_index.delete(memory_id)
                self._cached_watermark = post_wm
            else:
                self._invalidate_projections()
        else:
            self._invalidate_projections()
        return record

    def apply(self, plan: CognitivePlan | ValidatedPlan) -> PlanApplyReceipt:
        """Synchronously validate and atomically apply a remember-only plan."""
        validated_plan = _freshly_validate(self._scope, plan)
        records = self._memory.remember_many_with_active_sources(
            _plan_writes(validated_plan),
            source_memory_ids=_plan_source_ids(validated_plan),
        )
        self._memory._run(
            lambda: _record_plan_lineage_async(
                self._memory._client,
                self._scope,
                records,
                validated_plan.plan.proposals,
            )
        )
        self._invalidate_projections()
        return PlanApplyReceipt(
            proposal_count=validated_plan.proposal_count,
            applied_count=len(records),
        )

    def _require_exact_scope(self, scope: MemoryScope) -> None:
        if scope != self._scope:
            raise ExactScopeError("requested scope does not match the runtime scope")

    def close(self) -> None:
        self._vector_cache.clear()
        if self._embedding_cache is not None:
            self._embedding_cache.clear()
        self._fts_index.close()
        if self._owns_projection_store and self._projection_store is not None:
            self._projection_store.close()
        self._memory.close()

    def __enter__(self) -> "SyncHybridMemoryRuntime":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
