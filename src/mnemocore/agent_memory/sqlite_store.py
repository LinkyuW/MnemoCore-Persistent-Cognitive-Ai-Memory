"""Versioned SQLite storage foundation for agent memory."""

from __future__ import annotations

import asyncio
import builtins
import sqlite3
import weakref
from collections.abc import Callable, Mapping, Sequence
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
from .hashchain import (
    ChainVerificationResult,
    CommitmentVerificationResult,
    _normalize_hmac_key,
)
from .hashchain import verify_chain as _verify_chain
from .hashchain import verify_commitments as _verify_commitments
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
from .provenance import DownstreamBlastRadius, SourceTrust
from .sqlite_codecs import _row_to_lifecycle_record
from .sqlite_explain import _explain
from .sqlite_provenance import (
    _quarantine,
    _remember_derived_sqlite,
    _restore,
    _trace_downstream_sqlite,
)
from .sqlite_rebuild import _rebuild
from .sqlite_recall import _apply_hdv_rerank as _recall_apply_hdv_rerank
from .sqlite_recall import _recall
from .sqlite_recall import _rows_to_recall_results as _recall_rows_to_recall_results
from .sqlite_writes import (
    _bind_connection,
    _canonical_json,
    _close_cached_connections,
    _connect,
    _connection_scope,
    _ConnectionHolder,
    _forget,
    _get,
    _history,
    _initialize_schema,
    _invalidate_connection_caches,
    _invalidate_file_caches,
    _list,
    _register_connection_holder,
    _remember,
    _remember_many,
    _supersede,
    _thaw_json,
    _unregister_connection_holder,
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
    with _connection_scope(path) as connection:
        return operation(connection)


def _scope_watermark(
    conn: sqlite3.Connection, scope: MemoryScope
) -> tuple[int, int, str]:
    row = conn.execute(
        """
        SELECT
            COALESCE((SELECT MAX(rowid) FROM memory_events WHERE scope_key = ?), 0),
            (SELECT COUNT(*) FROM memories WHERE scope_key = ? AND status = ?),
            COALESCE((SELECT MAX(updated_at) FROM memories WHERE scope_key = ?), '')
        """,
        (
            scope.scope_key,
            scope.scope_key,
            MemoryStatus.ACTIVE.value,
            scope.scope_key,
        ),
    ).fetchone()
    return (int(row[0]), int(row[1]), str(row[2]))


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

    def __init__(self, path: Path, *, hmac_key: bytes | str | None = None) -> None:
        self._path = path
        self._hmac_key: bytes | None = _normalize_hmac_key(hmac_key)
        self._closed = False
        self._lifecycle_lock = asyncio.Lock()
        self._conn_holder = _ConnectionHolder(path)
        _register_connection_holder(self._conn_holder)
        self._conn_finalizer = weakref.finalize(
            self, _ConnectionHolder.close, self._conn_holder
        )

    @classmethod
    async def open(
        cls, path: str | Path, *, hmac_key: bytes | str | None = None
    ) -> SQLiteMemoryStore:
        if str(path) == ":memory:":
            raise ValidationError(
                "':memory:' is not a supported database path for SQLiteMemoryStore; "
                "use a persistent filesystem path (an in-memory database cannot "
                "be sidecar-locked or reopened)"
            )
        normalized_hmac_key = _normalize_hmac_key(hmac_key)
        resolved_path = Path(path).expanduser().resolve()
        # Do NOT close pooled connections here: this runs outside
        # database_operation_lock and would race with other live stores on the
        # same file. File caches are dropped and _ConnectionHolder.get_or_open
        # revalidates the file identity, reopening if it was replaced.
        _invalidate_file_caches(resolved_path)
        await asyncio.to_thread(_initialize_schema, resolved_path)
        return cls(resolved_path, hmac_key=normalized_hmac_key)

    async def close(self) -> None:
        async with self._lifecycle_lock:
            self._closed = True
            _unregister_connection_holder(self._conn_holder)
            await asyncio.to_thread(self._conn_holder.close)
            self._conn_finalizer.detach()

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
                    conn = self._conn_holder.get_or_open()
                    before_changes = conn.total_changes
                    with _bind_connection(self._path, conn):
                        result = worker(self._path, *args, **kwargs)
                    if (
                        self._conn_holder.conn is conn
                        and conn.total_changes != before_changes
                        and not conn.in_transaction
                    ):
                        try:
                            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                        except sqlite3.Error:
                            pass
                    return result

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
            hmac_key=self._hmac_key,
        )

    async def remember_many(
        self, scope: MemoryScope, writes: Sequence[MemoryWrite]
    ) -> builtins.list[MemoryRecord]:
        return await self._run(_remember_many, scope, writes, hmac_key=self._hmac_key)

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
            hmac_key=self._hmac_key,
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
            hmac_key=self._hmac_key,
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
            hmac_key=self._hmac_key,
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
            hmac_key=self._hmac_key,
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
            hmac_key=self._hmac_key,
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
            hmac_key=self._hmac_key,
        )

    async def rebuild(self, scope: MemoryScope) -> int:
        return await self._run(_rebuild, scope)

    async def scope_watermark(self, scope: MemoryScope) -> tuple[int, int, str]:
        """Return a content-free change marker for *scope*.

        The marker combines the newest ``memory_events`` rowid, the active
        memory count, and the newest ``memories.updated_at``. It changes
        whenever the scope's events or active set change; it is not guaranteed
        to increase monotonically, because ``physically_erase()`` rewrites the
        database file and rowids are not preserved.
        """
        return await self._run(_with_conn, lambda conn: _scope_watermark(conn, scope))

    async def erase(
        self,
        scope: MemoryScope,
        memory_ids: Sequence[str],
        *,
        cascade: bool = False,
        erase_blocks: bool = False,
    ) -> ErasureReceipt:
        def _erase_and_invalidate(
            path: Path,
            scope_key: str,
            ids: Sequence[str],
            *,
            cascade: bool,
            erase_blocks: bool,
        ) -> ErasureReceipt:
            _close_cached_connections(path)
            try:
                return physically_erase(
                    path,
                    scope_key,
                    ids,
                    cascade=cascade,
                    erase_blocks=erase_blocks,
                    hmac_key=self._hmac_key,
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
            erase_blocks=erase_blocks,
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
        if embedder is not None:
            raise ValidationError("embedder is not supported by SQLiteMemoryStore")
        return await self._run(
            _recall,
            scope,
            query,
            kinds=kinds,
            limit=limit,
            as_of=as_of,
            use_hdv_rerank=use_hdv_rerank,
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
                hmac_key=self._hmac_key,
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
                hmac_key=self._hmac_key,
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
                hmac_key=self._hmac_key,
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
                conn,
                scope,
                label,
                caller_agent_id=caller_agent_id,
                hmac_key=self._hmac_key,
            ),
        )

    async def verify_chain(
        self,
        scope: MemoryScope,
        *,
        hmac_key: bytes | str | None = None,
        expected_head_hash: str | None = None,
        expected_head_seq: int | None = None,
        verify_triggers: bool = True,
    ) -> ChainVerificationResult:
        effective_key = self._hmac_key if hmac_key is None else hmac_key
        return await self._run(
            _with_conn,
            lambda conn: _verify_chain(
                conn,
                scope.scope_key,
                hmac_key=effective_key,
                expected_head_hash=expected_head_hash,
                expected_head_seq=expected_head_seq,
                verify_triggers=verify_triggers,
            ),
        )

    async def verify_commitments(
        self, scope: MemoryScope
    ) -> CommitmentVerificationResult:
        return await self._run(
            _with_conn,
            lambda conn: _verify_commitments(conn, scope.scope_key),
        )

    async def manifest(
        self,
        scope: MemoryScope,
        *,
        hmac_key: bytes | str | None = None,
    ) -> StoreManifest:
        effective_key = self._hmac_key if hmac_key is None else hmac_key
        return await self._run(
            _with_conn,
            lambda conn: _build_manifest(conn, scope, hmac_key=effective_key),
        )

    async def export_bundle(
        self,
        scope: MemoryScope,
        *,
        include_blocks: bool = True,
        include_utility: bool = True,
        allow_secrets: bool = False,
        signing_key: bytes | str | None = None,
    ) -> dict[str, Any]:
        from .portable import export_bundle as _export_bundle

        return await self._run(
            _with_conn,
            lambda conn: _export_bundle(
                conn,
                scope,
                include_blocks=include_blocks,
                include_utility=include_utility,
                allow_secrets=allow_secrets,
                signing_key=signing_key,
            ),
        )

    async def import_bundle(
        self,
        scope: MemoryScope,
        bundle: Mapping[str, Any],
        *,
        admission_filter: AdmissionFilter | None = None,
        trust_ledger: bool = False,
        allow_rescope: bool = False,
        allow_secrets: bool = False,
        signing_key: bytes | str | None = None,
        overwrite_blocks: bool = False,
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
                allow_rescope=allow_rescope,
                allow_secrets=allow_secrets,
                signing_key=signing_key,
                journal_hmac_key=self._hmac_key,
                overwrite_blocks=overwrite_blocks,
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
                normalized_model = model_id.strip() if isinstance(model_id, str) else ""
                rows = conn.execute(
                    """
                    SELECT DISTINCT memory_id FROM memory_utility_context
                    WHERE scope_key = ? AND model_id = ?
                    UNION
                    SELECT DISTINCT memory_id FROM memory_outcome_observations
                    WHERE scope_key = ? AND model_id = ?
                    """,
                    (
                        scope.scope_key,
                        normalized_model,
                        scope.scope_key,
                        normalized_model,
                    ),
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
