"""Private helpers shared by the CLI, MCP, API and hybrid runtime surfaces.

Everything here has exactly one implementation so the surfaces cannot drift:
record/scope/history/block serialization, identifier validation, ``list()``
paging, stats collection and cache-stable context compilation.  Async
implementations are canonical; ``*_sync`` adapters drive them on the private
event loop of a :class:`SyncAgentMemory`.
"""

from __future__ import annotations

import unicodedata
from collections.abc import (
    AsyncIterator,
    Callable,
    Coroutine,
    Mapping,
    Sequence,
)
from datetime import datetime
from typing import TYPE_CHECKING, Any, TypeVar

from mnemocore.agent_memory import (
    AgentMemory,
    CacheStableContextConfig,
    CacheStableContextResult,
    MemoryBlock,
    MemoryHistoryEntry,
    MemoryKind,
    MemoryNotFoundError,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
    UtilityStats,
    compile_cache_stable_context,
)
from mnemocore.agent_memory.models import MAX_IDENTIFIER_LENGTH

if TYPE_CHECKING:
    from mnemocore.hybrid import HybridMemoryRuntime, HybridRecallResult

UNTRUSTED_CONTENT_TRUST_TAG = "untrusted-stored-content"
DEFAULT_PAGE_SIZE = 1000

MAX_PINNED_BYTES_LIMIT = 1_000_000
MAX_PINNED_LINES_LIMIT = 10_000
MAX_OBSERVATION_TOKEN_BUDGET = 500_000
MAX_TAIL_TOKEN_BUDGET = 500_000
_CONTEXT_CONFIG_LIMITS = (
    ("max_pinned_bytes", MAX_PINNED_BYTES_LIMIT),
    ("max_pinned_lines", MAX_PINNED_LINES_LIMIT),
    ("observation_token_budget", MAX_OBSERVATION_TOKEN_BUDGET),
    ("tail_token_budget", MAX_TAIL_TOKEN_BUDGET),
)

_T = TypeVar("_T")


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def serialize_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "value") and not isinstance(value, (str, bytes)):
        return value.value
    if isinstance(value, Mapping):
        return {str(k): serialize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize_value(item) for item in value]
    return value


def serialize_scope(scope: MemoryScope) -> dict[str, Any]:
    return {
        "tenant_id": scope.tenant_id,
        "user_id": scope.user_id,
        "agent_id": scope.agent_id,
        "project_id": scope.project_id,
        "session_id": scope.session_id,
    }


def serialize_record(record: MemoryRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "scope": serialize_scope(record.scope),
        "kind": record.kind.value,
        "content": record.content,
        "trust": UNTRUSTED_CONTENT_TRUST_TAG,
        "metadata": serialize_value(record.metadata),
        "status": record.status.value,
        "confidence": float(record.confidence),
        "observed_at": record.observed_at.isoformat(),
        "valid_from": record.valid_from.isoformat() if record.valid_from else None,
        "valid_to": record.valid_to.isoformat() if record.valid_to else None,
        "created_at": record.created_at.isoformat(),
        "updated_at": record.updated_at.isoformat(),
    }


def serialize_recall_hit(hit: HybridRecallResult) -> dict[str, Any]:
    return {
        "id": hit.memory.id,
        "kind": hit.memory.kind.value,
        "content": hit.memory.content,
        "trust": UNTRUSTED_CONTENT_TRUST_TAG,
        "score": float(hit.score),
        "lexical_score": float(hit.lexical_score),
        "hdv_score": float(hit.hdv_score),
        "confidence": float(hit.memory.confidence),
        "status": hit.memory.status.value,
        "metadata": serialize_value(hit.memory.metadata),
        "observed_at": hit.memory.observed_at.isoformat(),
        "valid_from": (
            hit.memory.valid_from.isoformat() if hit.memory.valid_from else None
        ),
        "valid_to": hit.memory.valid_to.isoformat() if hit.memory.valid_to else None,
        "created_at": hit.memory.created_at.isoformat(),
    }


def serialize_history_entry(entry: MemoryHistoryEntry) -> dict[str, Any]:
    return {
        "id": entry.id,
        "memory_id": entry.memory_id,
        "event_id": entry.event_id,
        "action": entry.action.value,
        "status": entry.status.value,
        "created_at": entry.created_at.isoformat(),
        "trust": UNTRUSTED_CONTENT_TRUST_TAG,
        "details": serialize_value(entry.details),
    }


def serialize_block(block: MemoryBlock) -> dict[str, Any]:
    return {
        "scope_key": block.scope_key,
        "label": block.label,
        "value": block.value,
        "description": block.description,
        "char_limit": block.char_limit,
        "read_only": block.read_only,
        "version": block.version,
        "updated_at": block.updated_at.isoformat(),
        "trust": UNTRUSTED_CONTENT_TRUST_TAG,
    }


def serialize_utility_stats(stats: UtilityStats) -> dict[str, Any]:
    return {
        "memory_id": stats.memory_id,
        "cf_helps": float(stats.cf_helps),
        "cf_hurts": float(stats.cf_hurts),
        "cf_neutral": stats.cf_neutral,
        "online_helps": float(stats.online_helps),
        "online_hurts": float(stats.online_hurts),
        "distinct_harmful_tasks": stats.distinct_harmful_tasks,
        "retired": stats.retired,
        "retired_reason": stats.retired_reason,
        "score": float(stats.score),
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_identifier_text(value: Any, label: str) -> str:
    """Strip and validate a short identifier (no control characters).

    *label* is used verbatim in error messages so each surface keeps its own
    quoting convention.  Raises :class:`ValueError`.
    """
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{label} must not be blank")
    if len(normalized) > MAX_IDENTIFIER_LENGTH:
        raise ValueError(f"{label} must be at most {MAX_IDENTIFIER_LENGTH} characters")
    if any(unicodedata.category(ch) == "Cc" for ch in normalized):
        raise ValueError(f"{label} must not contain control characters")
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in normalized):
        raise ValueError(f"{label} must not contain surrogate characters")
    return normalized


# ---------------------------------------------------------------------------
# Paging, stats and context compilation (async canonical implementations)
# ---------------------------------------------------------------------------


async def iter_pages(
    memory: AgentMemory,
    *,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    kind: MemoryKind | None = None,
    max_records: int | None = None,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> AsyncIterator[Sequence[MemoryRecord]]:
    """Yield successive ``memory.list()`` pages until exhausted or capped."""
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
        raise ValueError("page_size must be a positive integer")
    scanned = 0
    offset = 0
    while max_records is None or scanned < max_records:
        page_limit = (
            page_size if max_records is None else min(page_size, max_records - scanned)
        )
        if kind is not None:
            page = await memory.list(
                kind=kind, status=status, limit=page_limit, offset=offset
            )
        else:
            page = await memory.list(status=status, limit=page_limit, offset=offset)
        scanned += len(page)
        yield page
        if len(page) < page_limit:
            return
        offset += len(page)


async def list_all(
    memory: AgentMemory,
    *,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    kind: MemoryKind | None = None,
    max_records: int | None = None,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> list[MemoryRecord]:
    """Collect every record with *status* (optionally capped at *max_records*)."""
    records: list[MemoryRecord] = []
    async for page in iter_pages(
        memory,
        status=status,
        kind=kind,
        max_records=max_records,
        page_size=page_size,
    ):
        records.extend(page)
    return records


async def collect_stats(memory: AgentMemory, scope: MemoryScope) -> dict[str, Any]:
    """Count records by status (and active records by kind) for *scope*."""
    by_status: dict[str, int] = {}
    active_by_kind: dict[str, int] = {}
    total = 0
    for status in MemoryStatus:
        status_count = 0
        async for page in iter_pages(memory, status=status):
            status_count += len(page)
            if status is MemoryStatus.ACTIVE:
                for rec in page:
                    kind = rec.kind.value
                    active_by_kind[kind] = active_by_kind.get(kind, 0) + 1
        by_status[status.value] = status_count
        total += status_count
    return {
        "scope": serialize_scope(scope),
        "total": total,
        "by_status": by_status,
        "active_by_kind": active_by_kind,
    }


def build_context_config(arguments: Mapping[str, Any]) -> CacheStableContextConfig:
    """Build a bounded ``CacheStableContextConfig`` from optional overrides.

    Absent keys keep the library defaults; present keys must be integers in
    ``1..limit``.  Shared by the MCP tool arguments and the CLI flags.
    """
    defaults = CacheStableContextConfig()
    values: dict[str, Any] = {}
    for field, max_value in _CONTEXT_CONFIG_LIMITS:
        raw = arguments.get(field, getattr(defaults, field))
        if (
            isinstance(raw, bool)
            or not isinstance(raw, int)
            or not 1 <= raw <= max_value
        ):
            raise ValueError(f"{field!r} must be an integer between 1 and {max_value}")
        values[field] = raw
    return CacheStableContextConfig(**values)


async def compile_context(
    memory: AgentMemory,
    scope: MemoryScope,
    *,
    config: CacheStableContextConfig,
    query: str | None = None,
    limit: int = 10,
    model_id: str | None = None,
    runtime: HybridMemoryRuntime | None = None,
) -> CacheStableContextResult:
    """Compile the prompt-cache-stable context exactly as the MCP tool does.

    Records hidden for *model_id* are removed from both the stable prefix and
    the dynamic tail.  When *query* is set and no *runtime* is supplied, a
    temporary exact-scope runtime is used for the tail recall (it never closes
    the borrowed *memory*).
    """
    if runtime is not None:
        cached_active = await runtime.active_records_snapshot()
        if len(cached_active) < runtime._candidate_budget:
            active_records = list(cached_active)
        else:
            active_records = await list_all(memory)
    else:
        active_records = await list_all(memory)
    blocks = await memory.list_blocks()
    hidden_ids = await memory.hidden_for(model_id) if model_id else None
    if hidden_ids:
        active_records = [r for r in active_records if r.id not in hidden_ids]
    history_by_id: dict[str, Sequence[MemoryHistoryEntry]] = {}
    for record in active_records:
        try:
            history_by_id[record.id] = await memory.history(record.id)
        except MemoryNotFoundError:
            continue
    dynamic_hits: Sequence[HybridRecallResult] = ()
    if query is not None:
        if runtime is not None:
            dynamic_hits = await runtime.recall(
                scope, query, limit=limit, hidden_memory_ids=hidden_ids
            )
        else:
            from mnemocore.hybrid import DecayConfig, HybridMemoryRuntime

            temp_runtime = HybridMemoryRuntime(
                memory, scope=scope, decay=DecayConfig.kind_aware()
            )
            try:
                dynamic_hits = await temp_runtime.recall(
                    scope, query, limit=limit, hidden_memory_ids=hidden_ids
                )
            finally:
                temp_runtime._release_projections()
    return compile_cache_stable_context(
        active_records,
        blocks=blocks,
        dynamic_hits=dynamic_hits,
        config=config,
        history_by_id=history_by_id,
    )


# ---------------------------------------------------------------------------
# Sync adapters
# ---------------------------------------------------------------------------


def run_sync(
    memory: SyncAgentMemory,
    operation: Callable[[AgentMemory], Coroutine[Any, Any, _T]],
) -> _T:
    """Run an async helper against *memory*'s underlying client on its loop."""
    return memory._run(lambda: operation(memory._client))


def list_all_sync(
    memory: SyncAgentMemory,
    *,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    kind: MemoryKind | None = None,
    max_records: int | None = None,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> list[MemoryRecord]:
    return run_sync(
        memory,
        lambda client: list_all(
            client,
            status=status,
            kind=kind,
            max_records=max_records,
            page_size=page_size,
        ),
    )


def collect_stats_sync(memory: SyncAgentMemory, scope: MemoryScope) -> dict[str, Any]:
    return run_sync(memory, lambda client: collect_stats(client, scope))
