"""Public asynchronous and explicit synchronous agent-memory clients."""

from __future__ import annotations

import asyncio
import builtins
import inspect
import threading
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, TypeVar
from uuid import uuid4

from .blocks import MemoryBlock
from .context import CONTEXT_LEVELS, compile_context_pack
from .erasure import ErasureReceipt
from .errors import (
    AgentMemoryError,
    ClosedStoreError,
    MemoryNotFoundError,
    ScopeError,
    StorageError,
    ValidationError,
)
from .hashchain import ChainVerificationResult, CommitmentVerificationResult
from .manifest import StoreManifest
from .models import (
    ContextPack,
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
    compute_blast_radius,
)
from .sqlite_store import SQLiteMemoryStore, _with_conn
from .store import MemoryStore, MemoryWrite
from .utility import OutcomeSource, PrunePolicy, UtilityStats

if TYPE_CHECKING:
    from .admission import AdmissionFilter
    from .portable import ImportReport

_T = TypeVar("_T")


def _callable_accepts_kwarg(fn: Any, param_name: str) -> bool:
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if param_name in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _reject_caller_supplied_provenance(
    metadata: Optional[Mapping[str, Any]], *, operation: str
) -> None:
    """Fail closed on caller-asserted provenance (OWASP ASI06, backlog P1-1).

    ``metadata['provenance']`` may only be minted server-side by
    ``remember_derived()`` or by a signing-key-verified bundle import.
    """
    if metadata is None:
        return
    if not isinstance(metadata, Mapping):
        raise ValidationError(f"{operation}: metadata must be a mapping or None")
    if "provenance" in metadata:
        raise ValidationError(
            f"{operation}: caller-supplied metadata['provenance'] is not allowed; "
            "provenance is minted only via remember_derived() or a "
            "signing-key-verified bundle import"
        )


def _materialize_writes(
    writes: Sequence[MemoryWrite], *, operation: str
) -> tuple[MemoryWrite, ...]:
    if isinstance(writes, (str, bytes, Mapping)) or not isinstance(writes, Iterable):
        raise ValidationError(
            f"{operation}: writes must be a sequence of MemoryWrite instances"
        )
    materialized = tuple(writes)
    for write in materialized:
        if not isinstance(write, MemoryWrite):
            raise ValidationError(
                f"{operation}: writes must contain only MemoryWrite instances"
            )
        _reject_caller_supplied_provenance(write.metadata, operation=operation)
    return materialized


async def _compile_context(
    store: MemoryStore,
    scope: MemoryScope,
    query: str,
    *,
    token_budget: int,
    include_ancestors: bool,
) -> ContextPack:
    results_by_level = {}
    for level, kinds in CONTEXT_LEVELS:
        results_by_level[level] = await store.recall(
            scope,
            query,
            kinds=kinds,
            limit=10,
            include_ancestors=include_ancestors,
        )
    return compile_context_pack(
        query,
        token_budget=token_budget,
        results_by_level=results_by_level,
    )


class AgentMemory:
    """Scope-bound asynchronous facade over a memory store."""

    def __init__(self, store: MemoryStore, scope: MemoryScope) -> None:
        if not isinstance(scope, MemoryScope):
            raise ValidationError("scope must be a MemoryScope")
        self._store = store
        self._scope = scope
        self._closed = False
        self._store_get_supports_quarantined = _callable_accepts_kwarg(
            getattr(store, "get", None), "include_quarantined"
        )
        upsert_op = getattr(store, "upsert_block", None)
        self._store_upsert_block_supports_owner = _callable_accepts_kwarg(
            upsert_op, "owner_agent_id"
        )
        self._store_upsert_block_supports_caller = _callable_accepts_kwarg(
            upsert_op, "caller_agent_id"
        )
        self._store_append_block_supports_caller = _callable_accepts_kwarg(
            getattr(store, "append_block", None), "caller_agent_id"
        )
        self._store_replace_block_supports_caller = _callable_accepts_kwarg(
            getattr(store, "replace_block", None), "caller_agent_id"
        )
        self._store_delete_block_supports_caller = _callable_accepts_kwarg(
            getattr(store, "delete_block", None), "caller_agent_id"
        )
        export_op = getattr(store, "export_bundle", None)
        self._store_export_bundle_supports_extended = _callable_accepts_kwarg(
            export_op, "allow_secrets"
        ) and _callable_accepts_kwarg(export_op, "signing_key")
        import_op = getattr(store, "import_bundle", None)
        self._store_import_bundle_supports_extended = _callable_accepts_kwarg(
            import_op, "allow_rescope"
        ) and _callable_accepts_kwarg(import_op, "signing_key")

    @classmethod
    async def open(cls, path: str | Path, *, scope: MemoryScope) -> AgentMemory:
        """Open a persistent SQLite-backed memory client for one exact scope."""
        if not isinstance(scope, MemoryScope):
            raise ValidationError("scope must be a MemoryScope")
        store = await SQLiteMemoryStore.open(path)
        return cls(store, scope)

    def _ensure_open(self) -> None:
        if self._closed:
            raise ClosedStoreError("Agent memory store is closed")

    def _require_store_method(self, name: str, label: str) -> Callable[..., Any]:
        self._ensure_open()
        operation = getattr(self._store, name, None)
        if not callable(operation):
            raise StorageError(f"memory store does not support {label}")
        return operation

    async def remember(
        self,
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
        self._ensure_open()
        _reject_caller_supplied_provenance(metadata, operation="remember")
        return await self._store.remember(
            self._scope,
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
        self, writes: Sequence[MemoryWrite]
    ) -> builtins.list[MemoryRecord]:
        """Atomically persist a non-empty sequence of remember-only writes."""
        self._ensure_open()
        materialized = _materialize_writes(writes, operation="remember_many")
        return await self._store.remember_many(self._scope, materialized)

    async def remember_many_with_active_sources(
        self,
        writes: Sequence[MemoryWrite],
        *,
        source_memory_ids: Sequence[str],
    ) -> builtins.list[MemoryRecord]:
        """Atomically require active exact-scope sources before a batch write.

        Stores without this explicit capability are rejected rather than using
        a check-then-write fallback that could violate cognitive provenance.
        """
        self._ensure_open()
        materialized = _materialize_writes(
            writes, operation="remember_many_with_active_sources"
        )
        operation = getattr(self._store, "remember_many_with_active_sources", None)
        if not callable(operation):
            raise StorageError(
                "memory store does not support atomic active-source batch writes"
            )
        result: builtins.list[MemoryRecord] = await operation(
            self._scope, materialized, source_memory_ids=source_memory_ids
        )
        return result

    async def recall(
        self,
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
        self._ensure_open()
        return await self._store.recall(
            self._scope,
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

    async def supersede(
        self,
        memory_id: str,
        content: str,
        *,
        effective_at: str,
        reason: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        confidence: float = 1.0,
        idempotency_key: Optional[str] = None,
    ) -> MemoryRecord:
        self._ensure_open()
        _reject_caller_supplied_provenance(metadata, operation="supersede")
        return await self._store.supersede(
            self._scope,
            memory_id,
            content,
            effective_at=effective_at,
            reason=reason,
            metadata=metadata,
            confidence=confidence,
            idempotency_key=idempotency_key,
        )

    async def explain(
        self,
        memory_id: str,
        *,
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> MemoryReceipt:
        self._ensure_open()
        return await self._store.explain(
            self._scope,
            memory_id,
            valid_at=valid_at,
            known_at=known_at,
        )

    async def get(
        self,
        memory_id: str,
        *,
        include_forgotten: bool = False,
        include_quarantined: bool = False,
    ) -> MemoryRecord:
        self._ensure_open()
        if self._store_get_supports_quarantined:
            return await self._store.get(
                self._scope,
                memory_id,
                include_forgotten=include_forgotten,
                include_quarantined=include_quarantined,
            )
        record = await self._store.get(
            self._scope,
            memory_id,
            include_forgotten=include_forgotten,
        )
        if not include_quarantined and record.status is MemoryStatus.QUARANTINED:
            raise MemoryNotFoundError(
                f"Memory {memory_id!r} was not found in this scope"
            )
        return record

    async def compile_context(
        self,
        query: str,
        *,
        token_budget: int = 1200,
        include_ancestors: bool = False,
    ) -> ContextPack:
        """Compile exact-scope recall into a bounded, receipt-bearing briefing."""
        self._ensure_open()
        return await _compile_context(
            self._store,
            self._scope,
            query,
            token_budget=token_budget,
            include_ancestors=include_ancestors,
        )

    async def list(
        self,
        *,
        kind: Optional[MemoryKind] = None,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        limit: int = 100,
        offset: int = 0,
    ) -> builtins.list[MemoryRecord]:
        self._ensure_open()
        if type(offset) is int and offset == 0:
            return await self._store.list(
                self._scope,
                kind=kind,
                status=status,
                limit=limit,
            )
        return await self._store.list(
            self._scope,
            kind=kind,
            status=status,
            limit=limit,
            offset=offset,
        )

    async def history(self, memory_id: str) -> builtins.list[MemoryHistoryEntry]:
        self._ensure_open()
        return await self._store.history(self._scope, memory_id)

    async def forget(
        self,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        self._ensure_open()
        return await self._store.forget(self._scope, memory_id, reason=reason)

    async def quarantine(
        self,
        memory_id: str,
        *,
        reason: str,
    ) -> MemoryRecord:
        """Quarantine an active memory so it cannot be retrieved or used as a source."""
        operation = self._require_store_method("quarantine", "memory quarantine")
        result: MemoryRecord = await operation(self._scope, memory_id, reason=reason)
        return result

    async def restore(
        self,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        """Restore a quarantined memory back to active status."""
        operation = self._require_store_method("restore", "memory restoration")
        result: MemoryRecord = await operation(self._scope, memory_id, reason=reason)
        return result

    async def remember_derived(
        self,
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
        """Persist a derived memory with monotonic provenance and source caveats."""
        self._ensure_open()
        _reject_caller_supplied_provenance(metadata, operation="remember_derived")
        operation = getattr(self._store, "remember_derived", None)
        if callable(operation):
            result: MemoryRecord = await operation(
                self._scope,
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
            return result

        # Fail closed: remember() rejects caller-supplied provenance, so a
        # check-then-write fallback here could not mint derived provenance and
        # is rejected instead of silently weakening trust.
        raise StorageError(
            "memory store does not support remember_derived; derived provenance "
            "cannot be minted through remember()"
        )

    async def trace_downstream(self, memory_id: str) -> DownstreamBlastRadius:
        """Trace all memories in this scope transitively derived from ``memory_id``."""
        self._ensure_open()
        operation = getattr(self._store, "trace_downstream", None)
        if callable(operation):
            result: DownstreamBlastRadius = await operation(self._scope, memory_id)
            return result

        all_records: builtins.list[MemoryRecord] = []
        for status in MemoryStatus:
            offset = 0
            while True:
                batch = await self.list(status=status, limit=1000, offset=offset)
                all_records.extend(batch)
                if len(batch) < 1000:
                    break
                offset += len(batch)
        if not any(rec.id == memory_id for rec in all_records):
            raise MemoryNotFoundError(
                f"Memory {memory_id!r} was not found in this scope"
            )
        return compute_blast_radius(memory_id, all_records)

    async def rebuild(self) -> int:
        """Repair this exact scope's projections from its immutable ledger."""
        self._ensure_open()
        return await self._store.rebuild(self._scope)

    async def erase(
        self,
        memory_ids: Sequence[str],
        *,
        cascade: bool = False,
    ) -> ErasureReceipt:
        """Physically erase selected memories in this exact scope."""
        operation = self._require_store_method("erase", "physical erasure")
        result: ErasureReceipt = await operation(
            self._scope,
            memory_ids,
            cascade=cascade,
        )
        return result

    async def upsert_block(
        self,
        label: str,
        value: str,
        *,
        description: str = "",
        char_limit: int = 4000,
        read_only: bool = False,
        owner_agent_id: str | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        operation = self._require_store_method("upsert_block", "pinned memory blocks")
        kwargs: dict[str, Any] = {
            "description": description,
            "char_limit": char_limit,
            "read_only": read_only,
        }
        if owner_agent_id is not None or self._store_upsert_block_supports_owner:
            kwargs["owner_agent_id"] = owner_agent_id
        if caller_agent_id is not None or self._store_upsert_block_supports_caller:
            kwargs["caller_agent_id"] = caller_agent_id
        result: MemoryBlock = await operation(
            self._scope,
            label,
            value,
            **kwargs,
        )
        return result

    async def get_block(self, label: str) -> MemoryBlock | None:
        operation = self._require_store_method("get_block", "pinned memory blocks")
        result: MemoryBlock | None = await operation(self._scope, label)
        return result

    async def list_blocks(self) -> builtins.list[MemoryBlock]:
        operation = self._require_store_method("list_blocks", "pinned memory blocks")
        result: builtins.list[MemoryBlock] = await operation(self._scope)
        return result

    async def append_block(
        self,
        label: str,
        text: str,
        *,
        separator: str = "\n",
        expected_version: int | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        operation = self._require_store_method("append_block", "pinned memory blocks")
        kwargs: dict[str, Any] = {
            "separator": separator,
            "expected_version": expected_version,
        }
        if caller_agent_id is not None or self._store_append_block_supports_caller:
            kwargs["caller_agent_id"] = caller_agent_id
        result: MemoryBlock = await operation(
            self._scope,
            label,
            text,
            **kwargs,
        )
        return result

    async def replace_block(
        self,
        label: str,
        old_text: str,
        new_text: str,
        *,
        expected_version: int | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        operation = self._require_store_method("replace_block", "pinned memory blocks")
        kwargs: dict[str, Any] = {"expected_version": expected_version}
        if caller_agent_id is not None or self._store_replace_block_supports_caller:
            kwargs["caller_agent_id"] = caller_agent_id
        result: MemoryBlock = await operation(
            self._scope,
            label,
            old_text,
            new_text,
            **kwargs,
        )
        return result

    async def delete_block(
        self,
        label: str,
        *,
        caller_agent_id: str | None = None,
    ) -> bool:
        operation = self._require_store_method("delete_block", "pinned memory blocks")
        if caller_agent_id is not None or self._store_delete_block_supports_caller:
            result: bool = await operation(
                self._scope, label, caller_agent_id=caller_agent_id
            )
            return result
        result = await operation(self._scope, label)
        return result

    async def verify_chain(self) -> ChainVerificationResult:
        operation = self._require_store_method(
            "verify_chain", "audit journal verification"
        )
        result: ChainVerificationResult = await operation(self._scope)
        return result

    async def verify_commitments(self) -> CommitmentVerificationResult:
        operation = self._require_store_method(
            "verify_commitments", "commitment verification"
        )
        result: CommitmentVerificationResult = await operation(self._scope)
        return result

    async def manifest(self) -> StoreManifest:
        operation = self._require_store_method("manifest", "store manifests")
        result: StoreManifest = await operation(self._scope)
        return result

    async def export_bundle(
        self,
        *,
        include_blocks: bool = True,
        include_utility: bool = True,
        allow_secrets: bool = False,
        signing_key: bytes | str | None = None,
    ) -> dict[str, Any]:
        operation = self._require_store_method(
            "export_bundle", "portable bundle export"
        )
        if not allow_secrets and signing_key is None:
            result: dict[str, Any] = await operation(
                self._scope,
                include_blocks=include_blocks,
                include_utility=include_utility,
            )
            return result
        if self._store_export_bundle_supports_extended:
            result = await operation(
                self._scope,
                include_blocks=include_blocks,
                include_utility=include_utility,
                allow_secrets=allow_secrets,
                signing_key=signing_key,
            )
            return result
        if isinstance(self._store, SQLiteMemoryStore):
            from .portable import export_bundle as _export_bundle

            result = await self._store._run(
                _with_conn,
                lambda conn: _export_bundle(
                    conn,
                    self._scope,
                    include_blocks=include_blocks,
                    include_utility=include_utility,
                    allow_secrets=allow_secrets,
                    signing_key=signing_key,
                ),
            )
            return result
        raise StorageError(
            "Configured store does not support allow_secrets or signing_key on export_bundle"
        )

    async def import_bundle(
        self,
        bundle: Mapping[str, Any],
        *,
        admission_filter: AdmissionFilter | None = None,
        trust_ledger: bool = False,
        allow_rescope: bool = False,
        signing_key: bytes | str | None = None,
        overwrite_blocks: bool = False,
    ) -> ImportReport:
        operation = self._require_store_method(
            "import_bundle", "portable bundle import"
        )
        accepts_overwrite = _callable_accepts_kwarg(operation, "overwrite_blocks")
        if not allow_rescope and signing_key is None and not overwrite_blocks:
            result: ImportReport = await operation(
                self._scope,
                bundle,
                admission_filter=admission_filter,
                trust_ledger=trust_ledger,
            )
            return result
        if (
            (not allow_rescope and signing_key is None)
            or self._store_import_bundle_supports_extended
        ) and (not overwrite_blocks or accepts_overwrite):
            kwargs: dict[str, Any] = {
                "admission_filter": admission_filter,
                "trust_ledger": trust_ledger,
            }
            if allow_rescope or signing_key is not None:
                kwargs["allow_rescope"] = allow_rescope
                kwargs["signing_key"] = signing_key
            if overwrite_blocks:
                kwargs["overwrite_blocks"] = True
            result = await operation(
                self._scope,
                bundle,
                **kwargs,
            )
            return result
        if isinstance(self._store, SQLiteMemoryStore):
            from .portable import import_bundle as _import_bundle

            result = await self._store._run(
                _with_conn,
                lambda conn: _import_bundle(
                    conn,
                    self._scope,
                    bundle,
                    admission_filter=admission_filter,
                    trust_ledger=trust_ledger,
                    allow_rescope=allow_rescope,
                    signing_key=signing_key,
                    journal_hmac_key=self._store._hmac_key,
                    overwrite_blocks=overwrite_blocks,
                ),
            )
            return result
        if overwrite_blocks and not accepts_overwrite:
            raise StorageError(
                "Configured store does not support overwrite_blocks on import_bundle"
            )
        raise StorageError(
            "Configured store does not support allow_rescope or signing_key on import_bundle"
        )

    async def record_outcome(
        self,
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
        operation = self._require_store_method(
            "record_outcome", "utility ledger outcomes"
        )
        result: bool = await operation(
            self._scope,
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
        )
        return result

    async def utility_stats(self, memory_id: str) -> UtilityStats:
        operation = self._require_store_method("utility_stats", "utility ledger stats")
        result: UtilityStats = await operation(self._scope, memory_id)
        return result

    async def hidden_for(
        self,
        model_id: str,
        memory_ids: Sequence[str] | None = None,
        *,
        policy: PrunePolicy | None = None,
    ) -> set[str]:
        operation = self._require_store_method("hidden_for", "per-model utility hiding")
        result: set[str] = await operation(
            self._scope,
            model_id,
            memory_ids,
            policy=policy,
        )
        return result

    async def unretire(
        self,
        memory_id: str,
        model_id: str | None = None,
    ) -> None:
        operation = self._require_store_method("unretire", "utility unretirement")
        await operation(self._scope, memory_id, model_id)

    async def start_session(
        self,
        goal: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> "MemorySession":
        """Start a child session scope for grouped episodic work.

        Creates (or accepts) a session_id and returns a lightweight MemorySession
        whose operations are automatically scoped to base_scope + session_id.
        """
        self._ensure_open()
        if session_id is None:
            resolved_session_id = uuid4().hex
        else:
            if not isinstance(session_id, str) or not session_id.strip():
                raise ScopeError("session_id must not be blank")
            resolved_session_id = session_id.strip()
        child_scope = MemoryScope(
            tenant_id=self._scope.tenant_id,
            user_id=self._scope.user_id,
            agent_id=self._scope.agent_id,
            project_id=self._scope.project_id,
            session_id=resolved_session_id,
        )
        return MemorySession(self._store, child_scope, goal=goal, _parent=self)

    async def close(self) -> None:
        if self._closed:
            return
        try:
            await self._store.close()
        finally:
            self._closed = True

    async def __aenter__(self) -> AgentMemory:
        self._ensure_open()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.close()


class SyncAgentMemory:
    """Explicit synchronous facade backed by one private event loop."""

    def __init__(self, client: AgentMemory, loop: asyncio.AbstractEventLoop) -> None:
        self._client = client
        self._loop = loop
        self._lock = threading.Lock()
        self._closed = False

    @staticmethod
    def _reject_running_loop() -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        raise AgentMemoryError("Use AgentMemory inside async code")

    @classmethod
    def open(cls, path: str | Path, *, scope: MemoryScope) -> SyncAgentMemory:
        """Open a scope-bound sync client outside asynchronous code."""
        cls._reject_running_loop()
        if not isinstance(scope, MemoryScope):
            raise ValidationError("scope must be a MemoryScope")
        loop = asyncio.new_event_loop()
        try:
            client = loop.run_until_complete(AgentMemory.open(path, scope=scope))
        except BaseException:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:
                pass
            try:
                loop.run_until_complete(loop.shutdown_default_executor())
            except Exception:
                pass
            loop.close()
            raise
        return cls(client, loop)

    def _run(self, operation: Callable[[], Coroutine[Any, Any, _T]]) -> _T:
        self._reject_running_loop()
        with self._lock:
            if self._closed:
                raise ClosedStoreError("Agent memory store is closed")
            return self._loop.run_until_complete(operation())

    def remember(
        self,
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
        return self._run(
            lambda: self._client.remember(
                content,
                kind=kind,
                metadata=metadata,
                idempotency_key=idempotency_key,
                confidence=confidence,
                observed_at=observed_at,
                valid_from=valid_from,
                valid_to=valid_to,
            )
        )

    def remember_many(
        self, writes: Sequence[MemoryWrite]
    ) -> builtins.list[MemoryRecord]:
        """Synchronously persist a remember-only batch in one transaction."""
        return self._run(lambda: self._client.remember_many(writes))

    def remember_many_with_active_sources(
        self,
        writes: Sequence[MemoryWrite],
        *,
        source_memory_ids: Sequence[str],
    ) -> builtins.list[MemoryRecord]:
        """Synchronously run an atomic active-source batch write."""
        return self._run(
            lambda: self._client.remember_many_with_active_sources(
                writes, source_memory_ids=source_memory_ids
            )
        )

    def recall(
        self,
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
        return self._run(
            lambda: self._client.recall(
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
        )

    def supersede(
        self,
        memory_id: str,
        content: str,
        *,
        effective_at: str,
        reason: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        confidence: float = 1.0,
        idempotency_key: Optional[str] = None,
    ) -> MemoryRecord:
        return self._run(
            lambda: self._client.supersede(
                memory_id,
                content,
                effective_at=effective_at,
                reason=reason,
                metadata=metadata,
                confidence=confidence,
                idempotency_key=idempotency_key,
            )
        )

    def explain(
        self,
        memory_id: str,
        *,
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> MemoryReceipt:
        return self._run(
            lambda: self._client.explain(
                memory_id,
                valid_at=valid_at,
                known_at=known_at,
            )
        )

    def get(
        self,
        memory_id: str,
        *,
        include_forgotten: bool = False,
        include_quarantined: bool = False,
    ) -> MemoryRecord:
        return self._run(
            lambda: self._client.get(
                memory_id,
                include_forgotten=include_forgotten,
                include_quarantined=include_quarantined,
            )
        )

    def compile_context(
        self,
        query: str,
        *,
        token_budget: int = 1200,
        include_ancestors: bool = False,
    ) -> ContextPack:
        return self._run(
            lambda: self._client.compile_context(
                query,
                token_budget=token_budget,
                include_ancestors=include_ancestors,
            )
        )

    def list(
        self,
        *,
        kind: Optional[MemoryKind] = None,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        limit: int = 100,
        offset: int = 0,
    ) -> builtins.list[MemoryRecord]:
        return self._run(
            lambda: self._client.list(
                kind=kind, status=status, limit=limit, offset=offset
            )
        )

    def history(self, memory_id: str) -> builtins.list[MemoryHistoryEntry]:
        return self._run(lambda: self._client.history(memory_id))

    def forget(
        self,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        return self._run(lambda: self._client.forget(memory_id, reason=reason))

    def quarantine(
        self,
        memory_id: str,
        *,
        reason: str,
    ) -> MemoryRecord:
        return self._run(lambda: self._client.quarantine(memory_id, reason=reason))

    def restore(
        self,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        return self._run(lambda: self._client.restore(memory_id, reason=reason))

    def remember_derived(
        self,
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
        return self._run(
            lambda: self._client.remember_derived(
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
        )

    def trace_downstream(self, memory_id: str) -> DownstreamBlastRadius:
        return self._run(lambda: self._client.trace_downstream(memory_id))

    def rebuild(self) -> int:
        return self._run(self._client.rebuild)

    def erase(
        self,
        memory_ids: Sequence[str],
        *,
        cascade: bool = False,
    ) -> ErasureReceipt:
        """Synchronously physically erase selected memories in this exact scope."""
        return self._run(lambda: self._client.erase(memory_ids, cascade=cascade))

    def upsert_block(
        self,
        label: str,
        value: str,
        *,
        description: str = "",
        char_limit: int = 4000,
        read_only: bool = False,
        owner_agent_id: str | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        return self._run(
            lambda: self._client.upsert_block(
                label,
                value,
                description=description,
                char_limit=char_limit,
                read_only=read_only,
                owner_agent_id=owner_agent_id,
                caller_agent_id=caller_agent_id,
            )
        )

    def get_block(self, label: str) -> MemoryBlock | None:
        return self._run(lambda: self._client.get_block(label))

    def list_blocks(self) -> builtins.list[MemoryBlock]:
        return self._run(self._client.list_blocks)

    def append_block(
        self,
        label: str,
        text: str,
        *,
        separator: str = "\n",
        expected_version: int | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        return self._run(
            lambda: self._client.append_block(
                label,
                text,
                separator=separator,
                expected_version=expected_version,
                caller_agent_id=caller_agent_id,
            )
        )

    def replace_block(
        self,
        label: str,
        old_text: str,
        new_text: str,
        *,
        expected_version: int | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock:
        return self._run(
            lambda: self._client.replace_block(
                label,
                old_text,
                new_text,
                expected_version=expected_version,
                caller_agent_id=caller_agent_id,
            )
        )

    def delete_block(
        self,
        label: str,
        *,
        caller_agent_id: str | None = None,
    ) -> bool:
        return self._run(
            lambda: self._client.delete_block(label, caller_agent_id=caller_agent_id)
        )

    def verify_chain(self) -> ChainVerificationResult:
        return self._run(self._client.verify_chain)

    def verify_commitments(self) -> CommitmentVerificationResult:
        return self._run(self._client.verify_commitments)

    def manifest(self) -> StoreManifest:
        return self._run(self._client.manifest)

    def export_bundle(
        self,
        *,
        include_blocks: bool = True,
        include_utility: bool = True,
        allow_secrets: bool = False,
        signing_key: bytes | str | None = None,
    ) -> dict[str, Any]:
        return self._run(
            lambda: self._client.export_bundle(
                include_blocks=include_blocks,
                include_utility=include_utility,
                allow_secrets=allow_secrets,
                signing_key=signing_key,
            )
        )

    def import_bundle(
        self,
        bundle: Mapping[str, Any],
        *,
        admission_filter: AdmissionFilter | None = None,
        trust_ledger: bool = False,
        allow_rescope: bool = False,
        signing_key: bytes | str | None = None,
        overwrite_blocks: bool = False,
    ) -> ImportReport:
        return self._run(
            lambda: self._client.import_bundle(
                bundle,
                admission_filter=admission_filter,
                trust_ledger=trust_ledger,
                allow_rescope=allow_rescope,
                signing_key=signing_key,
                overwrite_blocks=overwrite_blocks,
            )
        )

    def record_outcome(
        self,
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
        return self._run(
            lambda: self._client.record_outcome(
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
            )
        )

    def utility_stats(self, memory_id: str) -> UtilityStats:
        return self._run(lambda: self._client.utility_stats(memory_id))

    def hidden_for(
        self,
        model_id: str,
        memory_ids: Sequence[str] | None = None,
        *,
        policy: PrunePolicy | None = None,
    ) -> set[str]:
        return self._run(
            lambda: self._client.hidden_for(
                model_id,
                memory_ids,
                policy=policy,
            )
        )

    def unretire(
        self,
        memory_id: str,
        model_id: str | None = None,
    ) -> None:
        self._run(lambda: self._client.unretire(memory_id, model_id))

    def start_session(
        self,
        goal: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> SyncMemorySession:
        """Start session (sync version): returns SyncMemorySession that delegates via the loop."""

        async def _start() -> MemorySession:
            return await self._client.start_session(goal=goal, session_id=session_id)

        async_sess = self._run(_start)
        return SyncMemorySession(async_sess, self._loop, self._lock)

    def close(self) -> None:
        self._reject_running_loop()
        with self._lock:
            if self._closed:
                return
            try:
                self._loop.run_until_complete(self._client.close())
            finally:
                self._closed = True
                try:
                    self._loop.run_until_complete(self._loop.shutdown_asyncgens())
                except Exception:
                    pass
                try:
                    self._loop.run_until_complete(
                        self._loop.shutdown_default_executor()
                    )
                except Exception:
                    pass
                self._loop.close()

    def __enter__(self) -> SyncAgentMemory:
        self._reject_running_loop()
        with self._lock:
            if self._closed:
                raise ClosedStoreError("Agent memory store is closed")
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


class MemorySession:
    """Lightweight session-scoped memory handle.

    All remember/recall/etc. are automatically bound to a child scope
    (base + session_id). finish() records an EPISODE summary in the session scope.
    """

    def __init__(
        self,
        store: MemoryStore,
        scope: MemoryScope,
        goal: Optional[str] = None,
        *,
        _parent: Optional[AgentMemory] = None,
    ) -> None:
        if not isinstance(scope, MemoryScope):
            raise ValidationError("scope must be a MemoryScope")
        self._store = store
        self._scope = scope
        self._parent = _parent
        self._store_get_supports_quarantined = _callable_accepts_kwarg(
            getattr(store, "get", None), "include_quarantined"
        )
        self.goal = goal
        self.session_id = scope.session_id
        self._finished = False
        self._final_episode: Optional[MemoryRecord] = None

    def _ensure_open(self) -> None:
        if self._parent is not None:
            self._parent._ensure_open()

    async def remember(
        self,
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
        self._ensure_open()
        _reject_caller_supplied_provenance(metadata, operation="MemorySession.remember")
        return await self._store.remember(
            self._scope,
            content,
            kind=kind,
            metadata=metadata,
            idempotency_key=idempotency_key,
            confidence=confidence,
            observed_at=observed_at,
            valid_from=valid_from,
            valid_to=valid_to,
        )

    async def recall(
        self,
        query: str,
        *,
        kinds: Sequence[MemoryKind] = (),
        limit: int = 10,
        as_of: Optional[str] = None,
        use_hdv_rerank: bool = False,
        embedder: Optional[Callable[[str], Any]] = None,
        include_ancestors: bool = True,  # sessions benefit from project/agent level knowledge by default
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> builtins.list[RecallResult]:
        self._ensure_open()
        return await self._store.recall(
            self._scope,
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

    async def get(
        self,
        memory_id: str,
        *,
        include_forgotten: bool = False,
        include_quarantined: bool = False,
    ) -> MemoryRecord:
        self._ensure_open()
        if self._store_get_supports_quarantined:
            return await self._store.get(
                self._scope,
                memory_id,
                include_forgotten=include_forgotten,
                include_quarantined=include_quarantined,
            )
        record = await self._store.get(
            self._scope,
            memory_id,
            include_forgotten=include_forgotten,
        )
        if not include_quarantined and record.status is MemoryStatus.QUARANTINED:
            raise MemoryNotFoundError(
                f"Memory {memory_id!r} was not found in this scope"
            )
        return record

    async def compile_context(
        self,
        query: str,
        *,
        token_budget: int = 1200,
        include_ancestors: bool = True,
    ) -> ContextPack:
        """Compile session and permitted ancestor memory into a mission briefing."""
        self._ensure_open()
        return await _compile_context(
            self._store,
            self._scope,
            query,
            token_budget=token_budget,
            include_ancestors=include_ancestors,
        )

    async def list(
        self,
        *,
        kind: Optional[MemoryKind] = None,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        limit: int = 100,
        offset: int = 0,
    ) -> builtins.list[MemoryRecord]:
        self._ensure_open()
        if type(offset) is int and offset == 0:
            return await self._store.list(
                self._scope,
                kind=kind,
                status=status,
                limit=limit,
            )
        return await self._store.list(
            self._scope,
            kind=kind,
            status=status,
            limit=limit,
            offset=offset,
        )

    async def history(self, memory_id: str) -> builtins.list[MemoryHistoryEntry]:
        self._ensure_open()
        return await self._store.history(self._scope, memory_id)

    async def forget(
        self,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        self._ensure_open()
        return await self._store.forget(self._scope, memory_id, reason=reason)

    async def erase(
        self,
        memory_ids: Sequence[str],
        *,
        cascade: bool = False,
    ) -> ErasureReceipt:
        self._ensure_open()
        operation = getattr(self._store, "erase", None)
        if not callable(operation):
            raise StorageError("memory store does not support physical erasure")
        result: ErasureReceipt = await operation(
            self._scope,
            memory_ids,
            cascade=cascade,
        )
        return result

    async def observe(
        self,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> MemoryRecord:
        """Convenience alias for remember(..., kind=OBSERVATION) or with explicit kind."""
        self._ensure_open()
        return await self.remember(content, kind=kind, metadata=metadata, **kwargs)

    async def finish(
        self,
        outcome: str = "success",
        reward: float = 0.0,
        notes: Optional[str] = None,
    ) -> MemoryRecord:
        """Close the session by recording an EPISODE memory with outcome/reward.

        The EPISODE is stored in the *session* scope.
        """
        self._ensure_open()
        if self._final_episode is not None:
            return self._final_episode
        meta: dict[str, Any] = {
            "goal": self.goal,
            "outcome": outcome,
            "reward": reward,
        }
        if notes is not None:
            meta["notes"] = notes
        content = f"Session goal={self.goal!r} outcome={outcome!r} reward={reward}"
        rec = await self.remember(
            content,
            kind=MemoryKind.EPISODE,
            metadata=meta,
        )
        self._final_episode = rec
        self._finished = True
        return rec


class SyncMemorySession:
    """Explicit synchronous wrapper around a MemorySession (reuses parent's loop)."""

    def __init__(
        self,
        session: MemorySession,
        loop: asyncio.AbstractEventLoop,
        lock: Optional[threading.Lock] = None,
    ) -> None:
        self._session = session
        self._loop = loop
        self._lock = lock if lock is not None else threading.Lock()
        self.goal = session.goal
        self.session_id = session.session_id

    def _run(self, operation: Callable[[], Coroutine[Any, Any, _T]]) -> _T:
        SyncAgentMemory._reject_running_loop()
        with self._lock:
            if self._loop.is_closed():
                raise ClosedStoreError("Agent memory store is closed")
            return self._loop.run_until_complete(operation())

    def remember(
        self,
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
        return self._run(
            lambda: self._session.remember(
                content,
                kind=kind,
                metadata=metadata,
                idempotency_key=idempotency_key,
                confidence=confidence,
                observed_at=observed_at,
                valid_from=valid_from,
                valid_to=valid_to,
            )
        )

    def recall(
        self,
        query: str,
        *,
        kinds: Sequence[MemoryKind] = (),
        limit: int = 10,
        as_of: Optional[str] = None,
        use_hdv_rerank: bool = False,
        embedder: Optional[Callable[[str], Any]] = None,
        include_ancestors: bool = True,
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> builtins.list[RecallResult]:
        return self._run(
            lambda: self._session.recall(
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
        )

    def get(
        self,
        memory_id: str,
        *,
        include_forgotten: bool = False,
        include_quarantined: bool = False,
    ) -> MemoryRecord:
        return self._run(
            lambda: self._session.get(
                memory_id,
                include_forgotten=include_forgotten,
                include_quarantined=include_quarantined,
            )
        )

    def compile_context(
        self,
        query: str,
        *,
        token_budget: int = 1200,
        include_ancestors: bool = True,
    ) -> ContextPack:
        return self._run(
            lambda: self._session.compile_context(
                query,
                token_budget=token_budget,
                include_ancestors=include_ancestors,
            )
        )

    def list(
        self,
        *,
        kind: Optional[MemoryKind] = None,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        limit: int = 100,
        offset: int = 0,
    ) -> builtins.list[MemoryRecord]:
        return self._run(
            lambda: self._session.list(
                kind=kind, status=status, limit=limit, offset=offset
            )
        )

    def history(self, memory_id: str) -> builtins.list[MemoryHistoryEntry]:
        return self._run(lambda: self._session.history(memory_id))

    def forget(
        self,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord:
        return self._run(lambda: self._session.forget(memory_id, reason=reason))

    def erase(
        self,
        memory_ids: Sequence[str],
        *,
        cascade: bool = False,
    ) -> ErasureReceipt:
        return self._run(lambda: self._session.erase(memory_ids, cascade=cascade))

    def observe(
        self,
        content: str,
        *,
        kind: MemoryKind = MemoryKind.OBSERVATION,
        metadata: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> MemoryRecord:
        return self._run(
            lambda: self._session.observe(
                content, kind=kind, metadata=metadata, **kwargs
            )
        )

    def finish(
        self,
        outcome: str = "success",
        reward: float = 0.0,
        notes: Optional[str] = None,
    ) -> MemoryRecord:
        return self._run(
            lambda: self._session.finish(outcome=outcome, reward=reward, notes=notes)
        )
