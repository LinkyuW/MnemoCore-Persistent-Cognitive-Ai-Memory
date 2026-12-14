"""Async and explicit sync composition for the hybrid retrieval runtime."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryWrite,
    SyncAgentMemory,
)

from .contracts import (
    SCORING_VERSION,
    ExactScopeError,
    HybridRecallResult,
    RetrievalObservability,
    RetrievalRequest,
)
from .plans import (
    MINIMUM_APPLY_CONFIDENCE,
    CognitivePlan,
    ValidatedPlan,
    validate_plan,
)
from .retrieval import DeterministicHybridRetriever
from .vector_cache import ScopedHDVCache


@dataclass(frozen=True, slots=True)
class PlanApplyReceipt:
    """Content-free count-only receipt for one atomically applied plan."""

    proposal_count: int
    applied_count: int

    def __post_init__(self) -> None:
        if self.proposal_count < 1 or self.applied_count != self.proposal_count:
            raise ValueError("applied_count must equal a positive proposal_count")


DEFAULT_CANDIDATE_BUDGET = 5_000
MAX_CANDIDATE_BUDGET = 10_000
_CANDIDATE_PAGE_SIZE = 1_000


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


class HybridMemoryRuntime:
    """An async exact-scope retrieval runtime backed solely by AgentMemory."""

    def __init__(
        self,
        memory: AgentMemory,
        *,
        scope: MemoryScope,
        candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
    ) -> None:
        if not isinstance(memory, AgentMemory):
            raise TypeError("memory must be an AgentMemory")
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        _require_client_scope(memory, scope)
        self._memory = memory
        self._scope = scope
        self._candidate_budget = _validate_candidate_budget(candidate_budget)
        self._retriever = DeterministicHybridRetriever()
        self._vector_cache = ScopedHDVCache(scope)
        self._last_retrieval_observability = RetrievalObservability(candidate_count=0)

    @classmethod
    async def open(
        cls,
        path: str | Path,
        *,
        scope: MemoryScope,
        candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
    ) -> "HybridMemoryRuntime":
        """Open a runtime around a single scope-bound AgentMemory client."""
        return cls(
            await AgentMemory.open(path, scope=scope),
            scope=scope,
            candidate_budget=candidate_budget,
        )

    @property
    def last_retrieval_observability(self) -> RetrievalObservability:
        """Return content-free metadata for the most recent recall."""
        return self._last_retrieval_observability

    @property
    def vector_cache(self) -> ScopedHDVCache:
        """Return this runtime's ephemeral exact-scope BinaryHDV vector cache."""
        return self._vector_cache

    async def recall(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 10,
        hidden_memory_ids: AbstractSet[str] | None = None,
        kind: MemoryKind | None = None,
    ) -> tuple[HybridRecallResult, ...]:
        """Retrieve only records whose scope is exactly ``scope``.

        Filters out ``hidden_memory_ids`` and non-matching ``kind`` before
        retrieval ranking and truncation to ``limit`` across the full
        ``candidate_budget``. AgentMemory remains the only durable source;
        this layer holds no persisted projection and never requests an ancestor
        scope.
        """
        request = RetrievalRequest(scope=scope, query=query, limit=limit)
        self._require_exact_scope(request.scope)
        hidden_set = _normalize_hidden_ids(hidden_memory_ids)
        kind_filter = _validate_optional_kind(kind)

        visible_records: list[MemoryRecord] = []
        scanned = 0
        offset = 0
        while scanned < self._candidate_budget:
            page_limit = min(_CANDIDATE_PAGE_SIZE, self._candidate_budget - scanned)
            if kind_filter is not None:
                page = await self._memory.list(
                    kind=kind_filter, limit=page_limit, offset=offset
                )
            else:
                page = await self._memory.list(limit=page_limit, offset=offset)
            scanned += len(page)
            for record in page:
                if hidden_set and record.id in hidden_set:
                    continue
                if kind_filter is not None and record.kind != kind_filter:
                    continue
                visible_records.append(record)
            if len(page) < page_limit:
                break
            offset += len(page)

        self._last_retrieval_observability = RetrievalObservability(
            candidate_count=len(visible_records),
            scoring_version=SCORING_VERSION,
        )
        return self._retriever.retrieve(
            request, visible_records, vector_cache=self._vector_cache
        )

    async def remember(
        self,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: dict | None = None,
        confidence: float = 1.0,
    ) -> MemoryRecord:
        """Persist one record in this runtime's exact scope."""
        return await self._memory.remember(
            content, kind=kind, metadata=metadata, confidence=confidence
        )

    async def get(self, memory_id: str) -> MemoryRecord:
        """Get one active record from this runtime's exact scope."""
        return await self._memory.get(memory_id)

    async def forget(
        self, memory_id: str, *, reason: str | None = None
    ) -> MemoryRecord:
        """Forget one record in this runtime's exact scope."""
        return await self._memory.forget(memory_id, reason=reason)

    async def apply(self, plan: CognitivePlan | ValidatedPlan) -> PlanApplyReceipt:
        """Freshly validate and atomically apply a remember-only cognitive plan."""
        validated_plan = _freshly_validate(self._scope, plan)
        records = await self._memory.remember_many_with_active_sources(
            _plan_writes(validated_plan),
            source_memory_ids=_plan_source_ids(validated_plan),
        )
        return PlanApplyReceipt(
            proposal_count=validated_plan.proposal_count,
            applied_count=len(records),
        )

    def _require_exact_scope(self, scope: MemoryScope) -> None:
        if scope != self._scope:
            raise ExactScopeError("requested scope does not match the runtime scope")

    async def close(self) -> None:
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
    ) -> None:
        if not isinstance(memory, SyncAgentMemory):
            raise TypeError("memory must be a SyncAgentMemory")
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        _require_client_scope(memory._client, scope)
        self._memory = memory
        self._scope = scope
        self._candidate_budget = _validate_candidate_budget(candidate_budget)
        self._retriever = DeterministicHybridRetriever()
        self._vector_cache = ScopedHDVCache(scope)
        self._last_retrieval_observability = RetrievalObservability(candidate_count=0)

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        scope: MemoryScope,
        candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
    ) -> "SyncHybridMemoryRuntime":
        return cls(
            SyncAgentMemory.open(path, scope=scope),
            scope=scope,
            candidate_budget=candidate_budget,
        )

    @property
    def last_retrieval_observability(self) -> RetrievalObservability:
        """Return content-free metadata for the most recent recall."""
        return self._last_retrieval_observability

    @property
    def vector_cache(self) -> ScopedHDVCache:
        """Return this runtime's ephemeral exact-scope BinaryHDV vector cache."""
        return self._vector_cache

    def recall(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 10,
        hidden_memory_ids: AbstractSet[str] | None = None,
        kind: MemoryKind | None = None,
    ) -> tuple[HybridRecallResult, ...]:
        request = RetrievalRequest(scope=scope, query=query, limit=limit)
        self._require_exact_scope(request.scope)
        hidden_set = _normalize_hidden_ids(hidden_memory_ids)
        kind_filter = _validate_optional_kind(kind)

        visible_records: list[MemoryRecord] = []
        scanned = 0
        offset = 0
        while scanned < self._candidate_budget:
            page_limit = min(_CANDIDATE_PAGE_SIZE, self._candidate_budget - scanned)
            if kind_filter is not None:
                page = self._memory.list(
                    kind=kind_filter, limit=page_limit, offset=offset
                )
            else:
                page = self._memory.list(limit=page_limit, offset=offset)
            scanned += len(page)
            for record in page:
                if hidden_set and record.id in hidden_set:
                    continue
                if kind_filter is not None and record.kind != kind_filter:
                    continue
                visible_records.append(record)
            if len(page) < page_limit:
                break
            offset += len(page)

        self._last_retrieval_observability = RetrievalObservability(
            candidate_count=len(visible_records),
            scoring_version=SCORING_VERSION,
        )
        return self._retriever.retrieve(
            request, visible_records, vector_cache=self._vector_cache
        )

    def remember(
        self,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: dict | None = None,
        confidence: float = 1.0,
    ) -> MemoryRecord:
        """Persist one record in this runtime's exact scope."""
        return self._memory.remember(
            content, kind=kind, metadata=metadata, confidence=confidence
        )

    def get(self, memory_id: str) -> MemoryRecord:
        """Get one active record from this runtime's exact scope."""
        return self._memory.get(memory_id)

    def forget(self, memory_id: str, *, reason: str | None = None) -> MemoryRecord:
        """Forget one record in this runtime's exact scope."""
        return self._memory.forget(memory_id, reason=reason)

    def apply(self, plan: CognitivePlan | ValidatedPlan) -> PlanApplyReceipt:
        """Synchronously validate and atomically apply a remember-only plan."""
        validated_plan = _freshly_validate(self._scope, plan)
        records = self._memory.remember_many_with_active_sources(
            _plan_writes(validated_plan),
            source_memory_ids=_plan_source_ids(validated_plan),
        )
        return PlanApplyReceipt(
            proposal_count=validated_plan.proposal_count,
            applied_count=len(records),
        )

    def _require_exact_scope(self, scope: MemoryScope) -> None:
        if scope != self._scope:
            raise ExactScopeError("requested scope does not match the runtime scope")

    def close(self) -> None:
        self._memory.close()

    def __enter__(self) -> "SyncHybridMemoryRuntime":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
