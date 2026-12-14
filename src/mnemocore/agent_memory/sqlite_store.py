"""Versioned SQLite storage foundation for agent memory."""

from __future__ import annotations

import asyncio
import builtins
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, TypeVar

from .blocks import (
    MemoryBlock,
)
from .blocks import append_block as _append_block
from .blocks import delete_block as _delete_block
from .blocks import get_block as _get_block
from .blocks import list_blocks as _list_blocks
from .blocks import replace_block as _replace_block
from .blocks import upsert_block as _upsert_block
from .erasure import ErasureReceipt, database_operation_lock, physically_erase
from .errors import ClosedStoreError, MemoryNotFoundError, ValidationError
from .fingerprint import fingerprint_similarity
from .hashchain import ChainVerificationResult
from .hashchain import verify_chain as _verify_chain
from .manifest import StoreManifest
from .manifest import build_manifest as _build_manifest
from .models import (
    MemoryHistoryEntry,
    MemoryKind,
    MemoryReceipt,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    RecallResult,
)
from .provenance import (
    DownstreamBlastRadius,
    SourceTrust,
    _quarantine,
    _remember_derived_sqlite,
    _restore,
    _trace_downstream_sqlite,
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
    _invalidate_connection_caches,
    _list,
    _remember,
    _remember_many,
    _supersede,
    _thaw_json,
)
from .store import MemoryWrite
from .utility import OutcomeSource, PrunePolicy, UtilityLedger, UtilityStats

if TYPE_CHECKING:
    from .admission import AdmissionFilter
    from .portable import ImportReport

_T = TypeVar("_T")


def _with_conn(
    path: Path,
    operation: Callable[[sqlite3.Connection], _T],
) -> _T:
    with closing(_connect(path)) as connection:
        return operation(connection)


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
        if str(path) == ":memory:":
            raise ValidationError(
                "':memory:' is not a supported database path for SQLiteMemoryStore; "
                "use a persistent filesystem path (an in-memory database cannot "
                "be sidecar-locked or reopened)"
            )
        resolved_path = Path(path).expanduser().resolve()
        _invalidate_connection_caches(resolved_path)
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
        include_quarantined: bool = False,
    ) -> MemoryRecord:
        record = await self._run(
            _get,
            scope,
            memory_id,
            include_forgotten=include_forgotten,
        )
        if not include_quarantined and record.status is MemoryStatus.QUARANTINED:
            raise MemoryNotFoundError(
                f"Memory {memory_id!r} was not found in this scope"
            )
        return record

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

    async def quarantine(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        reason: str,
    ) -> MemoryRecord:
        return await self._run(
            _quarantine,
            scope,
            memory_id,
            reason=reason,
        )

    async def restore(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        return await self._run(
            _restore,
            scope,
            memory_id,
            reason=reason,
        )

    async def remember_derived(
        self,
        scope: MemoryScope,
        content: str,
        *,
        source_memory_ids: Sequence[str],
        kind: MemoryKind = MemoryKind.SUMMARY,
        requested_trust: SourceTrust = SourceTrust.DERIVED_SUMMARY,
        origin: str | None = None,
        caveats: Sequence[str] = (),
        metadata: Optional[Mapping[str, Any]] = None,
        confidence: float = 1.0,
        idempotency_key: Optional[str] = None,
    ) -> MemoryRecord:
        return await self._run(
            _remember_derived_sqlite,
            scope,
            content,
            source_memory_ids=source_memory_ids,
            kind=kind,
            requested_trust=requested_trust,
            origin=origin,
            caveats=caveats,
            metadata=metadata,
            confidence=confidence,
            idempotency_key=idempotency_key,
        )

    async def trace_downstream(
        self,
        scope: MemoryScope,
        memory_id: str,
    ) -> DownstreamBlastRadius:
        return await self._run(_trace_downstream_sqlite, scope, memory_id)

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
        def _erase_and_invalidate(
            path: Path,
            scope_key: str,
            ids: Sequence[str],
            *,
            cascade: bool,
        ) -> ErasureReceipt:
            try:
                return physically_erase(
                    path,
                    scope_key,
                    ids,
                    cascade=cascade,
                )
            finally:
                # Always invalidate WAL/permission caches after atomic file swap
                # because physically_erase sets DELETE mode before os.replace().
                _invalidate_connection_caches(path)

        return await self._run(
            _erase_and_invalidate,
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

    async def upsert_block(
        self,
        scope: MemoryScope,
        label: str,
        value: str,
        *,
        description: str = "",
        char_limit: int = 4000,
        read_only: bool = False,
        owner_agent_id: str | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        return await self._run(
            _with_conn,
            lambda conn: _upsert_block(
                conn,
                scope,
                label,
                value,
                description=description,
                char_limit=char_limit,
                read_only=read_only,
                owner_agent_id=owner_agent_id,
                caller_agent_id=caller_agent_id,
            ),
        )

    async def get_block(
        self,
        scope: MemoryScope,
        label: str,
    ) -> MemoryBlock | None:
        return await self._run(
            _with_conn,
            lambda conn: _get_block(conn, scope, label),
        )

    async def list_blocks(
        self,
        scope: MemoryScope,
    ) -> builtins.list[MemoryBlock]:
        return await self._run(
            _with_conn,
            lambda conn: _list_blocks(conn, scope),
        )

    async def append_block(
        self,
        scope: MemoryScope,
        label: str,
        text: str,
        *,
        separator: str = "\n",
        expected_version: int | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        return await self._run(
            _with_conn,
            lambda conn: _append_block(
                conn,
                scope,
                label,
                text,
                separator=separator,
                expected_version=expected_version,
                caller_agent_id=caller_agent_id,
            ),
        )

    async def replace_block(
        self,
        scope: MemoryScope,
        label: str,
        old_text: str,
        new_text: str,
        *,
        expected_version: int | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        return await self._run(
            _with_conn,
            lambda conn: _replace_block(
                conn,
                scope,
                label,
                old_text,
                new_text,
                expected_version=expected_version,
                caller_agent_id=caller_agent_id,
            ),
        )

    async def delete_block(
        self,
        scope: MemoryScope,
        label: str,
        *,
        caller_agent_id: str | None = None,
    ) -> bool:
        return await self._run(
            _with_conn,
            lambda conn: _delete_block(
                conn, scope, label, caller_agent_id=caller_agent_id
            ),
        )

    async def verify_chain(
        self,
        scope: MemoryScope,
    ) -> ChainVerificationResult:
        return await self._run(
            _with_conn,
            lambda conn: _verify_chain(conn, scope.scope_key),
        )

    async def manifest(
        self,
        scope: MemoryScope,
    ) -> StoreManifest:
        return await self._run(
            _with_conn,
            lambda conn: _build_manifest(conn, scope),
        )

    async def export_bundle(
        self,
        scope: MemoryScope,
        *,
        include_blocks: bool = True,
        include_utility: bool = True,
    ) -> dict[str, Any]:
        from .portable import export_bundle as _export_bundle

        return await self._run(
            _with_conn,
            lambda conn: _export_bundle(
                conn,
                scope,
                include_blocks=include_blocks,
                include_utility=include_utility,
            ),
        )

    async def import_bundle(
        self,
        scope: MemoryScope,
        bundle: Mapping[str, Any],
        *,
        admission_filter: AdmissionFilter | None = None,
        trust_ledger: bool = False,
    ) -> ImportReport:
        from .portable import import_bundle as _import_bundle

        return await self._run(
            _with_conn,
            lambda conn: _import_bundle(
                conn,
                scope,
                bundle,
                admission_filter=admission_filter,
                trust_ledger=trust_ledger,
            ),
        )

    async def record_outcome(
        self,
        scope: MemoryScope,
        memory_id: str,
        task_id: str,
        delta: float,
        *,
        source: OutcomeSource = OutcomeSource.COUNTERFACTUAL,
        situation_key: str = "",
        model_id: str = "",
        agent_id: str = "",
        verdict: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        policy: PrunePolicy | None = None,
    ) -> bool:
        return await self._run(
            _with_conn,
            lambda conn: UtilityLedger(conn, ensure_schema=False).record_outcome(
                scope,
                memory_id,
                task_id,
                delta,
                source=source,
                situation_key=situation_key,
                model_id=model_id,
                agent_id=agent_id,
                verdict=verdict,
                idempotency_key=idempotency_key,
                policy=policy,
            ),
        )

    async def utility_stats(
        self,
        scope: MemoryScope,
        memory_id: str,
    ) -> UtilityStats:
        return await self._run(
            _with_conn,
            lambda conn: UtilityLedger(conn, ensure_schema=False).stats(
                scope, memory_id
            ),
        )

    async def hidden_for(
        self,
        scope: MemoryScope,
        model_id: str,
        memory_ids: Sequence[str] | None = None,
        *,
        policy: PrunePolicy | None = None,
    ) -> set[str]:
        def _op(conn: sqlite3.Connection) -> set[str]:
            if memory_ids is None:
                rows = conn.execute(
                    """
                    SELECT DISTINCT memory_id FROM memory_utility_context
                    WHERE scope_key = ? AND model_id = ?
                    UNION
                    SELECT id AS memory_id FROM memories
                    WHERE scope_key = ?
                    """,
                    (scope.scope_key, model_id.strip(), scope.scope_key),
                ).fetchall()
                target_ids: Sequence[str] = [str(row[0]) for row in rows]
            else:
                target_ids = memory_ids
            return UtilityLedger(conn, ensure_schema=False).hidden_for(
                scope,
                model_id,
                target_ids,
                policy=policy,
            )

        return await self._run(_with_conn, _op)

    async def unretire(
        self,
        scope: MemoryScope,
        memory_id: str,
        model_id: str | None = None,
    ) -> None:
        normalized_model = "" if model_id is None else model_id

        def _op(conn: sqlite3.Connection) -> None:
            UtilityLedger(conn, ensure_schema=False).unretire(
                scope,
                memory_id,
                model_id=normalized_model,
            )

        await self._run(_with_conn, _op)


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
