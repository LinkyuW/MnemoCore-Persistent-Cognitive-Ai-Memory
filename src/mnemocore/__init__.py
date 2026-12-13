"""
MnemoCore - Local-first, zero-dependency, bitemporal SQLite memory engine for AI agents.

Top-level exports expose the clean v3 ``AgentMemory`` / ``HybridMemoryRuntime`` API,
admission filtering, FTS5/HDV hybrid retrieval, HDV caching, submodular context
packing, conformal risk control, and bitemporal Personalized PageRank.
``Memory`` remains a lazy compatibility export only so it can raise the v3
migration error without importing any legacy engine stack.
"""

from typing import TYPE_CHECKING, Any

from ._version import __version__
from .agent_memory import (
    AgentMemory,
    AgentMemoryError,
    ClosedStoreError,
    ErasureReceipt,
    MemoryConflictError,
    MemoryKind,
    MemoryNotFoundError,
    MemoryRecord,
    MemoryScope,
    ScopeError,
    StorageError,
    SyncAgentMemory,
    ValidationError,
)
from .agent_memory.admission import (
    AdmissionConfig,
    AdmissionDecision,
    AdmissionFilter,
    AdmissionResult,
    admit_or_skip,
)
from .hybrid import (
    AbstentionConfig,
    AbstentionDecision,
    AssociativeHit,
    ConformalCalibrationSample,
    ConformalThresholdResult,
    ExactScopeError,
    HybridMemoryRuntime,
    HybridRetriever,
    PackedContext,
    RelationEdge,
    ScopedFTSIndex,
    ScopedHDVCache,
    SyncHybridMemoryRuntime,
    apply_conformal_gate,
    bitemporal_ppr,
    calibrate_conformal_threshold,
    compute_idf_term_weights,
    evaluate_packed_utility,
    pack_context,
)

if TYPE_CHECKING:
    from ._memory import Memory

__all__ = [
    "AbstentionConfig",
    "AbstentionDecision",
    "AdmissionConfig",
    "AdmissionDecision",
    "AdmissionFilter",
    "AdmissionResult",
    "AgentMemory",
    "AgentMemoryError",
    "AssociativeHit",
    "ClosedStoreError",
    "ConformalCalibrationSample",
    "ConformalThresholdResult",
    "ErasureReceipt",
    "ExactScopeError",
    "HybridMemoryRuntime",
    "HybridRetriever",
    "Memory",
    "MemoryConflictError",
    "MemoryKind",
    "MemoryNotFoundError",
    "MemoryRecord",
    "MemoryScope",
    "PackedContext",
    "RelationEdge",
    "ScopeError",
    "ScopedFTSIndex",
    "ScopedHDVCache",
    "StorageError",
    "SyncAgentMemory",
    "SyncHybridMemoryRuntime",
    "ValidationError",
    "__version__",
    "admit_or_skip",
    "apply_conformal_gate",
    "bitemporal_ppr",
    "calibrate_conformal_threshold",
    "compute_idf_term_weights",
    "evaluate_packed_utility",
    "pack_context",
]


def __getattr__(name: str) -> Any:
    if name == "Memory":
        from ._memory import Memory

        globals()[name] = Memory
        return Memory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
