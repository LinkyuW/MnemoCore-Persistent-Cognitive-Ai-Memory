"""Versioned SQLite storage foundation for agent memory."""

from __future__ import annotations

import asyncio
import builtins
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, TypeVar

from .erasure import ErasureReceipt, database_operation_lock, physically_erase
from .errors import ClosedStoreError
from .fingerprint import fingerprint_similarity
from .models import (
    MemoryHistoryEntry,
    MemoryKind,
    MemoryReceipt,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    RecallResult,
)
from .sqlite_codecs import _row_to_lifecycle_record
from .sqlite_explain import _explain
from .sqlite_rebuild import _rebuild
from .sqlite_recall import _apply_hdv_rerank as _recall_apply_hdv_rerank
from .sqlite_recall import _recall
from .sqlite_recall import _rows_to_recall_results as _recall_rows_to_recall_results
from .sqlite_writes import (
    _canonical_json,
    _connect,
    _forget,
    _get,
    _history,
    _initialize_schema,
    _list,
    _remember,
    _remember_many,
    _supersede,
    _thaw_json,
)
from .store import MemoryWrite

_T = TypeVar("_T")


def _apply_hdv_rerank(
    query: str,
    rows: list[sqlite3.Row],
) -> list[sqlite3.Row]:
    return _recall_apply_hdv_rerank(
        query,
        rows,
        fingerprint_fn=fingerprint_similarity,
    )


def _rows_to_recall_results(
    path: Path,
    rows: list[sqlite3.Row],
    evidence_ids: Mapping[str, tuple[str, ...]],
    limit: int,
    *,
    query: Optional[str] = None,
    use_hdv_rerank: bool = False,
) -> list[RecallResult]:
    return _recall_rows_to_recall_results(
        path,
        rows,
        evidence_ids,
        limit,
        query=query,
        use_hdv_rerank=use_hdv_rerank,
        fingerprint_fn=fingerprint_similarity,
        row_to_record_fn=_row_to_lifecycle_record,
    )


class SQLiteMemoryStore:
    """SQLite store lifecycle and versioned schema initialization."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._closed = False
        self._lifecycle_lock = asyncio.Lock()

    @classmethod
    async def open(cls, path: str | Path) -> SQLiteMemoryStore:
        resolved_path = Path(path).expanduser().resolve()
        await asyncio.to_thread(_initialize_schema, resolved_path)
        return cls(resolved_path)

    async def close(self) -> None:
        async with self._lifecycle_lock:
            self._closed = True

    async def _run(
        self,
        worker: Callable[..., _T],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> _T:
        async with self._lifecycle_lock:
            if self._closed:
                raise ClosedStoreError("SQLite memory store is closed")

            def run_locked() -> _T:
                with database_operation_lock(self._path):
                    return worker(self._path, *args, **kwargs)

            worker_task = asyncio.create_task(asyncio.to_thread(run_locked))
            try:
                return await asyncio.shield(worker_task)
            except asyncio.CancelledError as cancellation:
                while not worker_task.done():
                    try:
                        await asyncio.shield(worker_task)
                    except asyncio.CancelledError:
                        continue
                    except BaseException:
                        break
                try:
                    worker_task.result()
                except BaseException:
                    # Cancellation remains caller-visible, but the worker is
                    # observed before the lifecycle lock is released.
                    pass
                raise cancellation

    async def remember(
        self,
        scope: MemoryScope,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: Optional[Mapping[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        confidence: float = 1.0,
        observed_at: Optional[str] = None,
        valid_from: Optional[str] = None,
        valid_to: Optional[str] = None,
    ) -> MemoryRecord:
        return await self._run(
            _remember,
            scope,
            content,
            kind=kind,
            metadata=metadata,
            idempotency_key=idempotency_key,
            confidence=confidence,
            observed_at=observed_at,
            valid_from=valid_from,
            valid_to=valid_to,
        )

    async def remember_many(
        self, scope: MemoryScope, writes: Sequence[MemoryWrite]
    ) -> builtins.list[MemoryRecord]:
        return await self._run(_remember_many, scope, writes)

    async def remember_many_with_active_sources(
        self,
        scope: MemoryScope,
        writes: Sequence[MemoryWrite],
        *,
        source_memory_ids: Sequence[str],
    ) -> builtins.list[MemoryRecord]:
        return await self._run(
            _remember_many,
            scope,
            writes,
            active_source_ids=source_memory_ids,
        )

    async def get(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        include_forgotten: bool = False,
    ) -> MemoryRecord:
        return await self._run(
            _get,
            scope,
            memory_id,
            include_forgotten=include_forgotten,
        )

    async def list(
        self,
        scope: MemoryScope,
        *,
        kind: Optional[MemoryKind] = None,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        limit: int = 100,
        offset: int = 0,
    ) -> builtins.list[MemoryRecord]:
        return await self._run(
            _list,
            scope,
            kind=kind,
            status=status,
            limit=limit,
            offset=offset,
        )

    async def history(
        self,
        scope: MemoryScope,
        memory_id: str,
    ) -> builtins.list[MemoryHistoryEntry]:
        return await self._run(_history, scope, memory_id)

    async def forget(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        return await self._run(
            _forget,
            scope,
            memory_id,
            reason=reason,
        )

    async def supersede(
        self,
        scope: MemoryScope,
        memory_id: str,
        content: str,
        *,
        effective_at: str,
        reason: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        confidence: float = 1.0,
        idempotency_key: Optional[str] = None,
    ) -> MemoryRecord:
        return await self._run(
            _supersede,
            scope,
            memory_id,
            content,
            effective_at=effective_at,
            reason=reason,
            metadata=metadata,
            confidence=confidence,
            idempotency_key=idempotency_key,
        )

    async def rebuild(self, scope: MemoryScope) -> int:
        return await self._run(_rebuild, scope)

    async def erase(
        self,
        scope: MemoryScope,
        memory_ids: Sequence[str],
        *,
        cascade: bool = False,
    ) -> ErasureReceipt:
        return await self._run(
            physically_erase,
            scope.scope_key,
            memory_ids,
            cascade=cascade,
        )

    async def recall(
        self,
        scope: MemoryScope,
        query: str,
        *,
        kinds: Sequence[MemoryKind] = (),
        limit: int = 10,
        as_of: Optional[str] = None,
        use_hdv_rerank: bool = False,
        embedder: Optional[Callable[[str], Any]] = None,
        include_ancestors: bool = False,
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> builtins.list[RecallResult]:
        return await self._run(
            _recall,
            scope,
            query,
            kinds=kinds,
            limit=limit,
            as_of=as_of,
            use_hdv_rerank=use_hdv_rerank,
            embedder=embedder,
            include_ancestors=include_ancestors,
            valid_at=valid_at,
            known_at=known_at,
        )

    async def explain(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> MemoryReceipt:
        return await self._run(
            _explain,
            scope,
            memory_id,
            valid_at=valid_at,
            known_at=known_at,
        )


__all__ = [
    "SQLiteMemoryStore",
    "_apply_hdv_rerank",
    "_canonical_json",
    "_connect",
    "_initialize_schema",
    "_row_to_lifecycle_record",
    "_rows_to_recall_results",
    "_thaw_json",
    "fingerprint_similarity",
]
