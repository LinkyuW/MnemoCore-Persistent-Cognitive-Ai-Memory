"""Deterministic, exact-scope hybrid retrieval over AgentMemory."""

from .context_packer import (
    PackableItem,
    PackedContext,
    estimate_tokens,
    pack_context,
)
from .contracts import (
    SCORING_VERSION,
    ExactScopeError,
    HybridRecallResult,
    RetrievalObservability,
    RetrievalRequest,
)
from .factory import RuntimeFactory, RuntimeMetadata
from .fts_index import (
    DEFAULT_STOPWORDS,
    FTSMatch,
    ScopedFTSIndex,
    fts5_available,
)
from .retrieval import (
    AbstentionConfig,
    AbstentionDecision,
    BinaryHDV,
    DeterministicHybridRetriever,
    FusionMode,
    HybridRetrievalResponse,
    HybridRetriever,
    evaluate_abstention,
    lexical_similarity,
)
from .runtime import HybridMemoryRuntime, PlanApplyReceipt, SyncHybridMemoryRuntime

__all__ = [
    "AbstentionConfig",
    "AbstentionDecision",
    "BinaryHDV",
    "DEFAULT_STOPWORDS",
    "DeterministicHybridRetriever",
    "ExactScopeError",
    "FTSMatch",
    "FusionMode",
    "HybridMemoryRuntime",
    "HybridRecallResult",
    "HybridRetrievalResponse",
    "HybridRetriever",
    "PackableItem",
    "PackedContext",
    "PlanApplyReceipt",
    "RetrievalObservability",
    "RetrievalRequest",
    "RuntimeFactory",
    "RuntimeMetadata",
    "SCORING_VERSION",
    "ScopedFTSIndex",
    "SyncHybridMemoryRuntime",
    "estimate_tokens",
    "evaluate_abstention",
    "fts5_available",
    "lexical_similarity",
    "pack_context",
]
