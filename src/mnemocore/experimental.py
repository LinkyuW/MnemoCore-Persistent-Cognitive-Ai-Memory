"""Experimental MnemoCore APIs.

Stability contract
------------------
Everything re-exported here is **experimental**. These features are implemented
and tested, but no shipped surface calls them at runtime (the ``mnemocore-v3``
CLI, the stdio MCP server ``mnemocore-mcp``, the FastAPI app from
``create_v3_app``, :mod:`mnemocore.integrations` and :mod:`mnemocore.onboarding`).
They may change or be removed in any minor release and are **not covered by
semantic versioning**. Their continued existence is decided by benchmark
evidence, not by backward-compatibility promises.

The real implementations stay in their original modules
(:mod:`mnemocore.hybrid` and :mod:`mnemocore.agent_memory`); this module is the
one supported place to import them from so that stable top-level code
(``from mnemocore import ...``) never depends on an experimental name.

Groups
------
- Dreamer model execution: ``build_dreamer``, ``run_dream``, ``DreamLedger``,
  ``render_cluster_prompt``, ``validate_proposals``, ``Dreamer``, ``NullDreamer``,
  ``OllamaDreamer``, ``OpenAICompatibleDreamer``, ``DreamProposal``,
  ``DreamReport``. (Dream *planning*, ``plan_dream``, ``DreamSettings``,
  ``DreamBudget``, ``resolve_model`` and ``ModelProfile``, stays stable because
  the ``mnemocore-v3 dream`` command uses it.)
- Ground-truth sleep: ``run_sleep_cycle``, ``SleepTask``, ``RunResult``,
  ``CounterfactualObservation``, ``SleepPrunePolicy``, ``SleepReport``.
- Counterfactual utility readers and verifier receipts: ``ContextualUtilityScore``,
  ``verdict_from_checks``, ``verdict_from_tests``, ``ReceiptError``.
- Conformal risk control: ``calibrate_conformal_threshold``, ``apply_conformal_gate``,
  ``ConformalCalibrationSample``, ``ConformalThresholdResult``,
  ``DEFAULT_THRESHOLD_GRID``.
- Contradiction detection: ``detect_contradictions``, ``find_contradictions``,
  ``ContradictionConfig``, ``ContradictionCandidate``.
- Alternative retriever and tier/graph projections: ``DeterministicHybridRetriever``,
  ``MemoryTier``, ``TierProjection``, ``GraphProjection``,
  ``rebuild_tier_projection``, ``rebuild_graph_projection``.

The 17 names that were previously exported from the top-level ``mnemocore``
package still import from there for one release but emit a
:class:`DeprecationWarning`. The others were never top-level.
"""

from __future__ import annotations

from .agent_memory.checks import ReceiptError, verdict_from_checks, verdict_from_tests
from .agent_memory.conflicts import (
    ContradictionCandidate,
    ContradictionConfig,
    detect_contradictions,
    find_contradictions,
)
from .agent_memory.utility import ContextualUtilityScore
from .hybrid.conformal import (
    DEFAULT_THRESHOLD_GRID,
    ConformalCalibrationSample,
    ConformalThresholdResult,
    apply_conformal_gate,
    calibrate_conformal_threshold,
)
from .hybrid.dream import (
    Dreamer,
    DreamLedger,
    DreamProposal,
    DreamReport,
    NullDreamer,
    render_cluster_prompt,
    run_dream,
    validate_proposals,
)
from .hybrid.dream_providers import (
    OllamaDreamer,
    OpenAICompatibleDreamer,
    build_dreamer,
)
from .hybrid.projections import (
    GraphProjection,
    MemoryTier,
    TierProjection,
    rebuild_graph_projection,
    rebuild_tier_projection,
)
from .hybrid.retrieval import DeterministicHybridRetriever
from .hybrid.sleep import (
    CounterfactualObservation,
    RunResult,
    SleepPrunePolicy,
    SleepReport,
    SleepTask,
    run_sleep_cycle,
)

__all__ = [
    "ConformalCalibrationSample",
    "ConformalThresholdResult",
    "ContextualUtilityScore",
    "ContradictionCandidate",
    "ContradictionConfig",
    "CounterfactualObservation",
    "DEFAULT_THRESHOLD_GRID",
    "DeterministicHybridRetriever",
    "DreamLedger",
    "DreamProposal",
    "DreamReport",
    "Dreamer",
    "GraphProjection",
    "MemoryTier",
    "NullDreamer",
    "OllamaDreamer",
    "OpenAICompatibleDreamer",
    "ReceiptError",
    "RunResult",
    "SleepPrunePolicy",
    "SleepReport",
    "SleepTask",
    "TierProjection",
    "apply_conformal_gate",
    "build_dreamer",
    "calibrate_conformal_threshold",
    "detect_contradictions",
    "find_contradictions",
    "rebuild_graph_projection",
    "rebuild_tier_projection",
    "render_cluster_prompt",
    "run_dream",
    "run_sleep_cycle",
    "validate_proposals",
    "verdict_from_checks",
    "verdict_from_tests",
]
