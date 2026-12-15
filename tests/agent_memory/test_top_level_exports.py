"""Tests for top-level mnemocore exports, zero-dep metadata, and v3 quickstart."""

from __future__ import annotations

import warnings
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # type: ignore[no-redef]

import pytest

import mnemocore
import mnemocore.agent_memory as agent_memory_pkg
import mnemocore.experimental as experimental_pkg
import mnemocore.hybrid as hybrid_pkg
from mnemocore import (
    AbstentionConfig,
    AbstentionDecision,
    AdmissionConfig,
    AdmissionDecision,
    AdmissionFilter,
    AdmissionResult,
    AgentMemory,
    HybridMemoryRuntime,
    HybridRetriever,
    Memory,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    OutcomeSource,
    PackedContext,
    ScopedFTSIndex,
    SyncAgentMemory,
    SyncHybridMemoryRuntime,
    __version__,
    admit_or_skip,
    pack_context,
    verify_bundle,
    verify_manifest,
)
from mnemocore.agent_memory import admission as admission_mod
from mnemocore.agent_memory import blocks as blocks_mod
from mnemocore.agent_memory import cache_context as cache_context_mod
from mnemocore.agent_memory import canonical as canonical_mod
from mnemocore.agent_memory import checks as checks_mod
from mnemocore.agent_memory import client as client_mod
from mnemocore.agent_memory import conflicts as conflicts_mod
from mnemocore.agent_memory import erasure as erasure_mod
from mnemocore.agent_memory import errors as errors_mod
from mnemocore.agent_memory import hashchain as hashchain_mod
from mnemocore.agent_memory import manifest as manifest_mod
from mnemocore.agent_memory import models as models_mod
from mnemocore.agent_memory import portable as portable_mod
from mnemocore.agent_memory import provenance as provenance_mod
from mnemocore.agent_memory import review as review_mod
from mnemocore.agent_memory import utility as utility_mod
from mnemocore.hybrid import associative as associative_mod
from mnemocore.hybrid import conformal as conformal_mod
from mnemocore.hybrid import context_packer as packer_mod
from mnemocore.hybrid import contracts as contracts_mod
from mnemocore.hybrid import dream as dream_mod
from mnemocore.hybrid import dream_providers as dream_providers_mod
from mnemocore.hybrid import fts_index as fts_mod
from mnemocore.hybrid import graph_builder as graph_builder_mod
from mnemocore.hybrid import projections as projections_mod
from mnemocore.hybrid import query_parser as query_parser_mod
from mnemocore.hybrid import retrieval as retrieval_mod
from mnemocore.hybrid import runtime as runtime_mod
from mnemocore.hybrid import semantic as semantic_mod
from mnemocore.hybrid import sleep as sleep_mod
from mnemocore.hybrid import vector_cache as vector_cache_mod
from mnemocore.hybrid.contracts import RetrievalRequest

# Names that no shipped surface calls. They left ``mnemocore.__all__`` in v7 and
# live in ``mnemocore.experimental``; top-level access still resolves for one
# release but warns.
EXPERIMENTAL_FROM_TOP_LEVEL = frozenset(
    {
        "ConformalCalibrationSample",
        "ConformalThresholdResult",
        "ContextualUtilityScore",
        "ContradictionCandidate",
        "ContradictionConfig",
        "CounterfactualObservation",
        "ReceiptError",
        "RunResult",
        "SleepReport",
        "SleepTask",
        "apply_conformal_gate",
        "calibrate_conformal_threshold",
        "detect_contradictions",
        "find_contradictions",
        "run_sleep_cycle",
        "verdict_from_checks",
        "verdict_from_tests",
    }
)
STABLE_TOP_LEVEL_EXPORT_COUNT = 117


def test_top_level_exports_identity_and_all() -> None:
    expected = {
        "AbstentionConfig": retrieval_mod.AbstentionConfig,
        "AbstentionDecision": retrieval_mod.AbstentionDecision,
        "AdmissionConfig": admission_mod.AdmissionConfig,
        "AdmissionDecision": admission_mod.AdmissionDecision,
        "AdmissionFilter": admission_mod.AdmissionFilter,
        "AdmissionResult": admission_mod.AdmissionResult,
        "AgentMemory": client_mod.AgentMemory,
        "AgentMemoryError": errors_mod.AgentMemoryError,
        "AssociativeHit": associative_mod.AssociativeHit,
        "BUNDLE_FORMAT": portable_mod.BUNDLE_FORMAT,
        "BundleError": portable_mod.BundleError,
        "CACHE_BREAKPOINT_MARKER": cache_context_mod.CACHE_BREAKPOINT_MARKER,
        "CacheStableContextCompiler": cache_context_mod.CacheStableContextCompiler,
        "CacheStableContextConfig": cache_context_mod.CacheStableContextConfig,
        "CacheStableContextResult": cache_context_mod.CacheStableContextResult,
        "CallableEmbedder": semantic_mod.CallableEmbedder,
        "ChainVerificationResult": hashchain_mod.ChainVerificationResult,
        "CheckVerdict": checks_mod.CheckVerdict,
        "ClosedStoreError": errors_mod.ClosedStoreError,
        "ConformalCalibrationSample": conformal_mod.ConformalCalibrationSample,
        "ConformalThresholdResult": conformal_mod.ConformalThresholdResult,
        "CounterfactualObservation": sleep_mod.CounterfactualObservation,
        "DEFAULT_KIND_HALF_LIVES_DAYS": retrieval_mod.DEFAULT_KIND_HALF_LIVES_DAYS,
        "DEFAULT_MAX_PINNED_BYTES": cache_context_mod.DEFAULT_MAX_PINNED_BYTES,
        "DEFAULT_MAX_PINNED_LINES": cache_context_mod.DEFAULT_MAX_PINNED_LINES,
        "DecayConfig": retrieval_mod.DecayConfig,
        "DownstreamBlastRadius": provenance_mod.DownstreamBlastRadius,
        "EmbeddingCacheStats": semantic_mod.EmbeddingCacheStats,
        "ErasureReceipt": erasure_mod.ErasureReceipt,
        "ExactScopeError": contracts_mod.ExactScopeError,
        "FastEmbedAdapter": semantic_mod.FastEmbedAdapter,
        "HybridMemoryRuntime": runtime_mod.HybridMemoryRuntime,
        "HybridRetriever": retrieval_mod.HybridRetriever,
        "ImportReport": portable_mod.ImportReport,
        "MemoryBlock": blocks_mod.MemoryBlock,
        "MemoryConflictError": errors_mod.MemoryConflictError,
        "MemoryKind": models_mod.MemoryKind,
        "MemoryNotFoundError": errors_mod.MemoryNotFoundError,
        "MemoryRecord": models_mod.MemoryRecord,
        "MemoryReviewSession": review_mod.MemoryReviewSession,
        "MemoryScope": models_mod.MemoryScope,
        "OutcomeSource": utility_mod.OutcomeSource,
        "PackedContext": packer_mod.PackedContext,
        "ParsedTemporalQuery": query_parser_mod.ParsedTemporalQuery,
        "Provenance": provenance_mod.Provenance,
        "PrunePolicy": utility_mod.PrunePolicy,
        "ReceiptError": checks_mod.ReceiptError,
        "RelationEdge": associative_mod.RelationEdge,
        "ReviewBatch": review_mod.ReviewBatch,
        "ReviewBudget": review_mod.ReviewBudget,
        "ReviewFinding": review_mod.ReviewFinding,
        "ReviewItem": review_mod.ReviewItem,
        "ReviewPolicy": review_mod.ReviewPolicy,
        "ReviewSubmissionResult": review_mod.ReviewSubmissionResult,
        "RunResult": sleep_mod.RunResult,
        "ScopeError": errors_mod.ScopeError,
        "ScopedEmbeddingCache": semantic_mod.ScopedEmbeddingCache,
        "ScopedFTSIndex": fts_mod.ScopedFTSIndex,
        "ScopedHDVCache": vector_cache_mod.ScopedHDVCache,
        "SemanticEmbedder": semantic_mod.SemanticEmbedder,
        "SleepReport": sleep_mod.SleepReport,
        "SleepTask": sleep_mod.SleepTask,
        "SourceTrust": provenance_mod.SourceTrust,
        "StorageError": errors_mod.StorageError,
        "StoreManifest": manifest_mod.StoreManifest,
        "SyncAgentMemory": client_mod.SyncAgentMemory,
        "SyncHybridMemoryRuntime": runtime_mod.SyncHybridMemoryRuntime,
        "UtilityLedger": utility_mod.UtilityLedger,
        "UtilityStats": utility_mod.UtilityStats,
        "ValidationError": errors_mod.ValidationError,
        "admit_or_skip": admission_mod.admit_or_skip,
        "apply_conformal_gate": conformal_mod.apply_conformal_gate,
        "bitemporal_ppr": associative_mod.bitemporal_ppr,
        "build_manifest": manifest_mod.build_manifest,
        "calibrate_conformal_threshold": conformal_mod.calibrate_conformal_threshold,
        "canonical_dumps": canonical_mod.canonical_dumps,
        "canonical_loads": canonical_mod.canonical_loads,
        "canonical_sha256": canonical_mod.canonical_sha256,
        "compile_cache_stable_context": cache_context_mod.compile_cache_stable_context,
        "compile_metadata_filter": query_parser_mod.compile_metadata_filter,
        "compute_blast_radius": provenance_mod.compute_blast_radius,
        "compute_decay_factor": retrieval_mod.compute_decay_factor,
        "compute_idf_term_weights": packer_mod.compute_idf_term_weights,
        "cosine_similarity": semantic_mod.cosine_similarity,
        "derive_provenance": provenance_mod.derive_provenance,
        "evaluate_packed_utility": packer_mod.evaluate_packed_utility,
        "export_bundle": portable_mod.export_bundle,
        "extract_entities": graph_builder_mod.extract_entities,
        "extract_provenance": provenance_mod.extract_provenance,
        "extract_trust": provenance_mod.extract_trust,
        "import_bundle": portable_mod.import_bundle,
        "infer_associative_edges": graph_builder_mod.infer_associative_edges,
        "matches_metadata": query_parser_mod.matches_metadata,
        "matches_tags": query_parser_mod.matches_tags,
        "measure_prefix_stability": cache_context_mod.measure_prefix_stability,
        "pack_context": packer_mod.pack_context,
        "parse_temporal_query": query_parser_mod.parse_temporal_query,
        "render_blocks_prompt": blocks_mod.render_blocks_prompt,
        "run_sleep_cycle": sleep_mod.run_sleep_cycle,
        "verdict_from_checks": checks_mod.verdict_from_checks,
        "verdict_from_tests": checks_mod.verdict_from_tests,
        "verify_bundle": portable_mod.verify_bundle,
        "verify_chain": hashchain_mod.verify_chain,
        "verify_manifest": manifest_mod.verify_manifest,
    }

    assert __version__ == "7.0.0"
    for name, target in expected.items():
        if name in EXPERIMENTAL_FROM_TOP_LEVEL:
            assert name not in mnemocore.__all__, name
            assert name not in dir(mnemocore), name
            assert getattr(experimental_pkg, name) is target, name
            with pytest.warns(
                DeprecationWarning, match=f"mnemocore.{name} is experimental"
            ):
                assert getattr(mnemocore, name) is target
            continue
        assert name in mnemocore.__all__
        assert getattr(mnemocore, name) is target
    for name in (
        "AssociativeHit",
        "CallableEmbedder",
        "ConformalCalibrationSample",
        "ConformalThresholdResult",
        "CounterfactualObservation",
        "DEFAULT_KIND_HALF_LIVES_DAYS",
        "DecayConfig",
        "EmbeddingCacheStats",
        "FastEmbedAdapter",
        "ParsedTemporalQuery",
        "RelationEdge",
        "RunResult",
        "ScopedEmbeddingCache",
        "ScopedHDVCache",
        "SemanticEmbedder",
        "SleepReport",
        "SleepTask",
        "apply_conformal_gate",
        "bitemporal_ppr",
        "calibrate_conformal_threshold",
        "compile_metadata_filter",
        "compute_decay_factor",
        "compute_idf_term_weights",
        "cosine_similarity",
        "evaluate_packed_utility",
        "extract_entities",
        "infer_associative_edges",
        "matches_metadata",
        "matches_tags",
        "parse_temporal_query",
        "run_sleep_cycle",
    ):
        assert name in hybrid_pkg.__all__
        assert getattr(hybrid_pkg, name) is expected[name]
    for name in (
        "BUNDLE_FORMAT",
        "BundleError",
        "CACHE_BREAKPOINT_MARKER",
        "CacheStableContextCompiler",
        "CacheStableContextConfig",
        "CacheStableContextResult",
        "ChainVerificationResult",
        "CheckVerdict",
        "DEFAULT_MAX_PINNED_BYTES",
        "DEFAULT_MAX_PINNED_LINES",
        "DownstreamBlastRadius",
        "ImportReport",
        "MemoryBlock",
        "MemoryReviewSession",
        "OutcomeSource",
        "Provenance",
        "PrunePolicy",
        "ReceiptError",
        "ReviewBatch",
        "ReviewBudget",
        "ReviewFinding",
        "ReviewItem",
        "ReviewPolicy",
        "ReviewSubmissionResult",
        "SourceTrust",
        "StoreManifest",
        "UtilityLedger",
        "UtilityStats",
        "build_manifest",
        "canonical_dumps",
        "canonical_loads",
        "canonical_sha256",
        "compile_cache_stable_context",
        "compute_blast_radius",
        "derive_provenance",
        "export_bundle",
        "extract_provenance",
        "extract_trust",
        "import_bundle",
        "measure_prefix_stability",
        "render_blocks_prompt",
        "verdict_from_checks",
        "verdict_from_tests",
        "verify_bundle",
        "verify_chain",
        "verify_manifest",
    ):
        assert name in agent_memory_pkg.__all__
        assert getattr(agent_memory_pkg, name) is expected[name]
    assert "Memory" in mnemocore.__all__
    assert "__version__" in mnemocore.__all__
    assert "Memory" in dir(mnemocore)


def test_export_surface_is_consistent_across_both_levels() -> None:
    # Names public in mnemocore.agent_memory must also be importable from the
    # top-level mnemocore package, and vice versa for the admission surface.
    shared_names = [
        "AdmissionConfig",
        "AdmissionDecision",
        "AdmissionFilter",
        "AdmissionResult",
        "ContextItem",
        "ContextPack",
        "GENESIS",
        "JournalEntry",
        "MANIFEST_FORMAT",
        "MemoryEvent",
        "MemoryEventType",
        "MemoryHistoryEntry",
        "MemoryReceipt",
        "MemoryRelation",
        "MemorySession",
        "MemoryStatus",
        "MemoryStore",
        "MemoryWrite",
        "RecallResult",
        "SyncMemorySession",
        "admit_or_skip",
        "append_block",
        "delete_block",
        "get_block",
        "list_blocks",
        "replace_block",
        "upsert_block",
        "utc_now",
    ]
    admission_names = {
        "AdmissionConfig",
        "AdmissionDecision",
        "AdmissionFilter",
        "AdmissionResult",
        "admit_or_skip",
    }
    for name in shared_names:
        assert name in mnemocore.__all__, name
        assert name in agent_memory_pkg.__all__, name
        assert getattr(mnemocore, name) is getattr(agent_memory_pkg, name), name
        if name in admission_names:
            assert getattr(mnemocore, name) is getattr(admission_mod, name), name

    # dir() exposes exactly the declared public surface: no typing imports
    # (Any / TYPE_CHECKING) or incidental globals leak into the listing.
    for package in (mnemocore, agent_memory_pkg):
        assert dir(package) == sorted(set(package.__all__))
    for leaked in ("Any", "TYPE_CHECKING", "annotations"):
        assert leaked not in dir(mnemocore)
        assert leaked not in dir(agent_memory_pkg)


def test_stable_top_level_surface_is_pinned_and_free_of_experimental_names() -> None:
    assert len(mnemocore.__all__) == STABLE_TOP_LEVEL_EXPORT_COUNT
    assert len(set(mnemocore.__all__)) == len(mnemocore.__all__)
    assert not set(mnemocore.__all__) & set(experimental_pkg.__all__)
    assert not set(mnemocore.__all__) & EXPERIMENTAL_FROM_TOP_LEVEL
    assert dir(mnemocore) == sorted(set(mnemocore.__all__))
    # Stable names resolve without any warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in mnemocore.__all__:
            getattr(mnemocore, name)
    with pytest.raises(AttributeError):
        mnemocore.definitely_not_a_name


def test_from_import_of_moved_name_warns_but_still_works() -> None:
    with pytest.warns(
        DeprecationWarning, match="import it from mnemocore.experimental"
    ):
        from mnemocore import run_sleep_cycle
    assert run_sleep_cycle is sleep_mod.run_sleep_cycle


def test_experimental_module_contract_and_identity() -> None:
    doc = experimental_pkg.__doc__ or ""
    assert "experimental" in doc.lower()
    assert "semantic versioning" in doc
    assert "any minor release" in doc
    names = experimental_pkg.__all__
    assert list(names) == sorted(names)
    assert len(set(names)) == len(names)
    for name in names:
        assert hasattr(experimental_pkg, name), name

    # Real implementations stay in their original modules.
    real = {
        "DeterministicHybridRetriever": retrieval_mod.DeterministicHybridRetriever,
        "DreamLedger": dream_mod.DreamLedger,
        "DreamProposal": dream_mod.DreamProposal,
        "DreamReport": dream_mod.DreamReport,
        "Dreamer": dream_mod.Dreamer,
        "NullDreamer": dream_mod.NullDreamer,
        "OllamaDreamer": dream_providers_mod.OllamaDreamer,
        "OpenAICompatibleDreamer": dream_providers_mod.OpenAICompatibleDreamer,
        "SleepPrunePolicy": sleep_mod.SleepPrunePolicy,
        "DEFAULT_THRESHOLD_GRID": conformal_mod.DEFAULT_THRESHOLD_GRID,
        "GraphProjection": projections_mod.GraphProjection,
        "MemoryTier": projections_mod.MemoryTier,
        "TierProjection": projections_mod.TierProjection,
        "build_dreamer": dream_providers_mod.build_dreamer,
        "rebuild_graph_projection": projections_mod.rebuild_graph_projection,
        "rebuild_tier_projection": projections_mod.rebuild_tier_projection,
        "render_cluster_prompt": dream_mod.render_cluster_prompt,
        "run_dream": dream_mod.run_dream,
        "validate_proposals": dream_mod.validate_proposals,
        "ContradictionCandidate": conflicts_mod.ContradictionCandidate,
        "detect_contradictions": conflicts_mod.detect_contradictions,
        "find_contradictions": conflicts_mod.find_contradictions,
        "ReceiptError": checks_mod.ReceiptError,
        "verdict_from_checks": checks_mod.verdict_from_checks,
        "verdict_from_tests": checks_mod.verdict_from_tests,
        "ContextualUtilityScore": utility_mod.ContextualUtilityScore,
        "run_sleep_cycle": sleep_mod.run_sleep_cycle,
    }
    for name, target in real.items():
        assert name in names, name
        assert getattr(experimental_pkg, name) is target, name
    assert EXPERIMENTAL_FROM_TOP_LEVEL <= set(names)
    # Experimental-only names were never part of the top-level surface.
    for name in ("build_dreamer", "run_dream", "DeterministicHybridRetriever"):
        assert not hasattr(mnemocore, name)

    # Dream planning, settings and the CLI error types remain stable.
    for name in (
        "DreamBudget",
        "DreamError",
        "DreamPlan",
        "DreamProviderError",
        "DreamSettings",
        "ModelProfile",
        "plan_dream",
        "resolve_model",
    ):
        assert name not in names, name
        assert name in hybrid_pkg.__all__, name
    # CheckVerdict is a runtime dependency of UtilityLedger.record_online.
    assert "CheckVerdict" in mnemocore.__all__
    assert "CheckVerdict" not in names


def test_legacy_memory_facade_still_raises_migration_error() -> None:
    with pytest.raises(RuntimeError, match="v3 migration"):
        Memory()


def test_pyproject_metadata_zero_core_deps_and_v3_scripts() -> None:
    pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data["project"]
    assert project["dependencies"] == []
    extras = project["optional-dependencies"]
    for extra in ("server", "mcp", "semantic", "all", "dev"):
        assert extra in extras
    assert "legacy" not in extras
    scripts = project["scripts"]
    assert scripts["mnemocore-mcp"] == "mnemocore.mcp.v3_stdio:main"
    assert scripts["mnemocore-v3"] == "mnemocore.cli.v3_cli:main"


def test_top_level_quickstart_and_hybrid_flow(tmp_path: Path) -> None:
    db_path = tmp_path / "quickstart.db"
    scope = MemoryScope(tenant_id="acme", user_id="alice", agent_id="ops-bot")

    assert AgentMemory is client_mod.AgentMemory
    assert HybridMemoryRuntime is runtime_mod.HybridMemoryRuntime
    assert SyncHybridMemoryRuntime is runtime_mod.SyncHybridMemoryRuntime
    assert isinstance(AbstentionConfig(), AbstentionConfig)
    assert isinstance(AdmissionConfig(), AdmissionConfig)
    assert issubclass(AdmissionDecision, object)
    assert issubclass(AdmissionResult, object)
    assert issubclass(AbstentionDecision, object)
    assert issubclass(MemoryRecord, object)

    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        guard = AdmissionFilter()
        decision = guard.evaluate("Primary region migrated to eu-central-1.")
        assert decision.admitted

        old = memory.remember(
            "Primary region is us-east-1.",
            kind=MemoryKind.FACT,
            valid_from="2026-01-01T00:00:00Z",
        )
        new_rec = memory.supersede(
            old.id,
            "Primary region migrated to eu-central-1.",
            effective_at="2026-06-01T00:00:00Z",
            reason="eu_failover",
        )

        records = memory.list(limit=100)
        fts = ScopedFTSIndex(scope)
        fts.rebuild(records)

        retriever = HybridRetriever(fusion_mode="rrf")
        response = retriever.retrieve_with_abstention(
            RetrievalRequest(
                scope=scope, query="Which region is primary now?", limit=5
            ),
            records,
            fts_index=fts,
        )
        assert not response.abstained
        assert response.results
        packed = pack_context(response.results, token_budget=256)
        assert isinstance(packed, PackedContext)
        assert any("eu-central-1" in item.content for item in packed.items)

        # Exercise new v6 SyncAgentMemory facades: blocks, chain, manifest, utility, portable
        blk = memory.upsert_block(
            "rules", "Deploy only from main", description="repo rule"
        )
        blk = memory.append_block(
            "rules", "Run pytest first", expected_version=blk.version
        )
        blk = memory.replace_block(
            "rules",
            "Run pytest first",
            "Run full CI first",
            expected_version=blk.version,
        )
        assert memory.get_block("rules") == blk
        assert [b.label for b in memory.list_blocks()] == ["rules"]

        chain = memory.verify_chain()
        assert chain.valid is True
        manifest_obj = memory.manifest()
        assert verify_manifest(manifest_obj)

        for idx in (1, 2):
            assert memory.record_outcome(
                new_rec.id,
                f"t-{idx}",
                -1.0,
                source=OutcomeSource.COUNTERFACTUAL,
                model_id="model-b",
            )
        stats = memory.utility_stats(new_rec.id)
        assert stats.cf_hurts == 2.0
        assert new_rec.id in memory.hidden_for("model-b")
        memory.unretire(new_rec.id, model_id="model-b")
        assert new_rec.id not in memory.hidden_for("model-b")

        bundle = memory.export_bundle()
        verify_bundle(bundle)
        target_db = tmp_path / "imported.db"
        with SyncAgentMemory.open(target_db, scope=scope) as target_memory:
            report = target_memory.import_bundle(bundle)
            assert report.imported >= 1
            assert target_memory.get_block("rules") is not None

        assert memory.delete_block("rules") is True


async def test_top_level_admit_or_skip(tmp_path: Path) -> None:
    db_path = tmp_path / "admit.db"
    scope = MemoryScope(tenant_id="acme", user_id="alice", agent_id="ops-bot")
    async with await AgentMemory.open(db_path, scope=scope) as memory:
        res = await admit_or_skip(memory, scope, "Team deploys happen every Tuesday.")
        assert res.admitted
        assert res.record is not None
