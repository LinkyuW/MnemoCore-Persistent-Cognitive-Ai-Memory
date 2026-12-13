"""
MnemoCore - Local-first, zero-dependency, bitemporal SQLite memory engine for AI agents.

Top-level exports expose the clean v3 ``AgentMemory`` / ``HybridMemoryRuntime`` API,
admission filtering, FTS5/HDV hybrid retrieval, and submodular context packing.
``Memory`` remains a lazy compatibility export only so it can raise the v3
migration error without importing the legacy engine stack.
"""

from typing import TYPE_CHECKING, Any

from ._version import __version__
from .agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    SyncAgentMemory,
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
    HybridMemoryRuntime,
    HybridRetriever,
    PackedContext,
    ScopedFTSIndex,
    SyncHybridMemoryRuntime,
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
    "HybridMemoryRuntime",
    "HybridRetriever",
    "Memory",
    "MemoryKind",
    "MemoryRecord",
    "MemoryScope",
    "PackedContext",
    "ScopedFTSIndex",
    "SyncAgentMemory",
    "SyncHybridMemoryRuntime",
    "__version__",
    "admit_or_skip",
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
