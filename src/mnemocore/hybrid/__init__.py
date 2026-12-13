"""Deterministic, exact-scope hybrid retrieval over AgentMemory."""

from .associative import (
    DEFAULT_EXCLUDED_RELATION_TYPES,
    AssociativeHit,
    RelationEdge,
    bitemporal_ppr,
)
from .conformal import (
    DEFAULT_THRESHOLD_GRID,
    ConformalCalibrationSample,
    ConformalThresholdResult,
    apply_conformal_gate,
    calibrate_conformal_threshold,
)
from .context_packer import (
    PackableItem,
    PackedContext,
    compute_idf_term_weights,
    estimate_tokens,
    evaluate_packed_utility,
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
from .vector_cache import HDV_ENCODER_VERSION, HDVCacheStats, ScopedHDVCache

__all__ = [
    "AbstentionConfig",
    "AbstentionDecision",
    "AssociativeHit",
    "BinaryHDV",
    "ConformalCalibrationSample",
    "ConformalThresholdResult",
    "DEFAULT_EXCLUDED_RELATION_TYPES",
    "DEFAULT_STOPWORDS",
    "DEFAULT_THRESHOLD_GRID",
    "DeterministicHybridRetriever",
    "ExactScopeError",
    "FTSMatch",
    "FusionMode",
    "HDVCacheStats",
    "HDV_ENCODER_VERSION",
    "HybridMemoryRuntime",
    "HybridRecallResult",
    "HybridRetrievalResponse",
    "HybridRetriever",
    "PackableItem",
    "PackedContext",
    "PlanApplyReceipt",
    "RelationEdge",
    "RetrievalObservability",
    "RetrievalRequest",
    "RuntimeFactory",
    "RuntimeMetadata",
    "SCORING_VERSION",
    "ScopedFTSIndex",
    "ScopedHDVCache",
    "SyncHybridMemoryRuntime",
    "apply_conformal_gate",
    "bitemporal_ppr",
    "calibrate_conformal_threshold",
    "compute_idf_term_weights",
    "estimate_tokens",
    "evaluate_abstention",
    "evaluate_packed_utility",
    "fts5_available",
    "lexical_similarity",
    "pack_context",
]
