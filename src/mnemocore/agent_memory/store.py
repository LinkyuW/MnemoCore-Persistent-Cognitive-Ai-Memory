"""Storage protocol for MnemoCore's agent-memory API."""

from __future__ import annotations

import builtins
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Protocol, runtime_checkable

from .erasure import ErasureReceipt
from .errors import ValidationError
from .models import (
    MemoryHistoryEntry,
    MemoryKind,
    MemoryReceipt,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    RecallResult,
    _coerce_enum,
    _is_probability,
    _reject_surrogates,
)

if TYPE_CHECKING:
    from .admission import AdmissionFilter
    from .blocks import MemoryBlock
    from .hashchain import ChainVerificationResult, CommitmentVerificationResult
    from .manifest import StoreManifest
    from .portable import ImportReport
    from .provenance import DownstreamBlastRadius, SourceTrust
    from .utility import OutcomeSource, PrunePolicy, UtilityStats


@dataclass(frozen=True, slots=True)
class MemoryWrite:
    """One remember-only write accepted by an atomic store batch."""

    content: str
    kind: MemoryKind
    confidence: float
    metadata: Mapping[str, Any] | None = None
    # Same bitemporal inputs as ``remember()``: timezone-aware ISO-8601 strings.
    # ``observed_at`` defaults to the write time; ``valid_from``/``valid_to``
    # stay open-ended when omitted.  Needed to import history in one batch.
    observed_at: Optional[str] = None
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValidationError("content must not be blank")
        _reject_surrogates(self.content, "content")
        object.__setattr__(self, "kind", _coerce_enum(self.kind, MemoryKind, "kind"))
        if not _is_probability(self.confidence):
            raise ValidationError("confidence must be between 0 and 1")
        if self.metadata is not None and not isinstance(self.metadata, Mapping):
            raise ValidationError("metadata must be a mapping")
        from .sqlite_codecs import _timestamp_from_input

        _timestamp_from_input(self.observed_at, "observed_at")
        valid_from = _timestamp_from_input(self.valid_from, "valid_from")
        valid_to = _timestamp_from_input(self.valid_to, "valid_to")
        if valid_from is not None and valid_to is not None and valid_to <= valid_from:
            raise ValidationError("valid_to must be after valid_from")


@runtime_checkable
class MemoryStore(Protocol):
    async def remember_many(
        self, scope: MemoryScope, writes: Sequence[MemoryWrite]
    ) -> builtins.list[MemoryRecord]: ...

    async def remember_many_with_active_sources(
        self,
        scope: MemoryScope,
        writes: Sequence[MemoryWrite],
        *,
        source_memory_ids: Sequence[str],
    ) -> builtins.list[MemoryRecord]: ...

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
    ) -> MemoryRecord: ...

    async def get(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        include_forgotten: bool = False,
        include_quarantined: bool = False,
    ) -> MemoryRecord: ...

    async def list(
        self,
        scope: MemoryScope,
        *,
        kind: Optional[MemoryKind] = None,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        limit: int = 100,
        offset: int = 0,
    ) -> builtins.list[MemoryRecord]: ...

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
    ) -> builtins.list[RecallResult]: ...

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
    ) -> MemoryRecord: ...

    async def explain(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        valid_at: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> MemoryReceipt: ...

    async def history(
        self,
        scope: MemoryScope,
        memory_id: str,
    ) -> builtins.list[MemoryHistoryEntry]: ...

    async def forget(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord: ...

    async def quarantine(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        reason: str,
    ) -> MemoryRecord: ...

    async def restore(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        reason: Optional[str] = None,
    ) -> MemoryRecord: ...

    async def remember_derived(
        self,
        scope: MemoryScope,
        content: str,
        *,
        source_memory_ids: Sequence[str],
        kind: MemoryKind = MemoryKind.SUMMARY,
        requested_trust: SourceTrust = ...,
        origin: str | None = None,
        caveats: Sequence[str] = (),
        metadata: Optional[Mapping[str, Any]] = None,
        confidence: float = 1.0,
        idempotency_key: Optional[str] = None,
    ) -> MemoryRecord: ...

    async def trace_downstream(
        self,
        scope: MemoryScope,
        memory_id: str,
    ) -> DownstreamBlastRadius: ...

    async def rebuild(self, scope: MemoryScope) -> int: ...

    async def erase(
        self,
        scope: MemoryScope,
        memory_ids: Sequence[str],
        *,
        cascade: bool = False,
        erase_blocks: bool = False,
    ) -> ErasureReceipt: ...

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
    ) -> MemoryBlock: ...

    async def get_block(
        self,
        scope: MemoryScope,
        label: str,
    ) -> MemoryBlock | None: ...

    async def list_blocks(
        self,
        scope: MemoryScope,
    ) -> builtins.list[MemoryBlock]: ...

    async def append_block(
        self,
        scope: MemoryScope,
        label: str,
        text: str,
        *,
        separator: str = "\n",
        expected_version: int | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock: ...

    async def replace_block(
        self,
        scope: MemoryScope,
        label: str,
        old_text: str,
        new_text: str,
        *,
        expected_version: int | None = None,
        caller_agent_id: str | None = None,
    ) -> MemoryBlock: ...

    async def delete_block(
        self,
        scope: MemoryScope,
        label: str,
        *,
        caller_agent_id: str | None = None,
    ) -> bool: ...

    async def verify_chain(
        self,
        scope: MemoryScope,
        *,
        hmac_key: bytes | str | None = None,
        expected_head_hash: str | None = None,
        expected_head_seq: int | None = None,
        verify_triggers: bool = True,
    ) -> ChainVerificationResult: ...

    async def verify_commitments(
        self, scope: MemoryScope
    ) -> CommitmentVerificationResult: ...

    async def manifest(
        self,
        scope: MemoryScope,
        *,
        hmac_key: bytes | str | None = None,
    ) -> StoreManifest: ...

    async def export_bundle(
        self,
        scope: MemoryScope,
        *,
        include_blocks: bool = True,
        include_utility: bool = True,
        allow_secrets: bool = False,
        signing_key: bytes | str | None = None,
    ) -> dict[str, Any]: ...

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
    ) -> ImportReport: ...

    async def record_outcome(
        self,
        scope: MemoryScope,
        memory_id: str,
        task_id: str,
        delta: float,
        *,
        source: OutcomeSource = ...,
        situation_key: str = "",
        model_id: str = "",
        agent_id: str = "",
        verdict: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        policy: PrunePolicy | None = None,
    ) -> bool: ...

    async def utility_stats(
        self,
        scope: MemoryScope,
        memory_id: str,
    ) -> UtilityStats: ...

    async def hidden_for(
        self,
        scope: MemoryScope,
        model_id: str,
        memory_ids: Sequence[str] | None = None,
        *,
        policy: PrunePolicy | None = None,
    ) -> set[str]: ...

    async def unretire(
        self,
        scope: MemoryScope,
        memory_id: str,
        model_id: str | None = None,
    ) -> None: ...

    async def close(self) -> None: ...
