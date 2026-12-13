"""Tests for top-level mnemocore exports, zero-dep metadata, and v3 quickstart."""

from __future__ import annotations

from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # type: ignore[no-redef]

import pytest

import mnemocore
from mnemocore import (
    AbstentionConfig,
    AbstentionDecision,
    AdmissionConfig,
    AdmissionDecision,
    AdmissionFilter,
    AdmissionResult,
    AgentMemory,
    AgentMemoryError,
    AssociativeHit,
    ClosedStoreError,
    ConformalCalibrationSample,
    ConformalThresholdResult,
    ErasureReceipt,
    ExactScopeError,
    HybridMemoryRuntime,
    HybridRetriever,
    Memory,
    MemoryConflictError,
    MemoryKind,
    MemoryNotFoundError,
    MemoryRecord,
    MemoryScope,
    PackedContext,
    RelationEdge,
    ScopedFTSIndex,
    ScopedHDVCache,
    ScopeError,
    StorageError,
    SyncAgentMemory,
    SyncHybridMemoryRuntime,
    ValidationError,
    __version__,
    admit_or_skip,
    apply_conformal_gate,
    bitemporal_ppr,
    calibrate_conformal_threshold,
    compute_idf_term_weights,
    evaluate_packed_utility,
    pack_context,
)
from mnemocore.agent_memory import admission as admission_mod
from mnemocore.agent_memory import client as client_mod
from mnemocore.agent_memory import erasure as erasure_mod
from mnemocore.agent_memory import errors as errors_mod
from mnemocore.agent_memory import models as models_mod
from mnemocore.hybrid import associative as associative_mod
from mnemocore.hybrid import conformal as conformal_mod
from mnemocore.hybrid import context_packer as packer_mod
from mnemocore.hybrid import contracts as contracts_mod
from mnemocore.hybrid import fts_index as fts_mod
from mnemocore.hybrid import retrieval as retrieval_mod
from mnemocore.hybrid import runtime as runtime_mod
from mnemocore.hybrid import vector_cache as vector_cache_mod
from mnemocore.hybrid.contracts import RetrievalRequest


def test_top_level_exports_identity_and_all() -> None:
    direct_imports = {
        "AgentMemoryError": AgentMemoryError,
        "AssociativeHit": AssociativeHit,
        "ClosedStoreError": ClosedStoreError,
        "ConformalCalibrationSample": ConformalCalibrationSample,
        "ConformalThresholdResult": ConformalThresholdResult,
        "ErasureReceipt": ErasureReceipt,
        "ExactScopeError": ExactScopeError,
        "MemoryConflictError": MemoryConflictError,
        "MemoryNotFoundError": MemoryNotFoundError,
        "RelationEdge": RelationEdge,
        "ScopeError": ScopeError,
        "ScopedHDVCache": ScopedHDVCache,
        "StorageError": StorageError,
        "ValidationError": ValidationError,
        "apply_conformal_gate": apply_conformal_gate,
        "bitemporal_ppr": bitemporal_ppr,
        "calibrate_conformal_threshold": calibrate_conformal_threshold,
        "compute_idf_term_weights": compute_idf_term_weights,
        "evaluate_packed_utility": evaluate_packed_utility,
    }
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
        "ClosedStoreError": errors_mod.ClosedStoreError,
        "ConformalCalibrationSample": conformal_mod.ConformalCalibrationSample,
        "ConformalThresholdResult": conformal_mod.ConformalThresholdResult,
        "ErasureReceipt": erasure_mod.ErasureReceipt,
        "ExactScopeError": contracts_mod.ExactScopeError,
        "HybridMemoryRuntime": runtime_mod.HybridMemoryRuntime,
        "HybridRetriever": retrieval_mod.HybridRetriever,
        "MemoryConflictError": errors_mod.MemoryConflictError,
        "MemoryKind": models_mod.MemoryKind,
        "MemoryNotFoundError": errors_mod.MemoryNotFoundError,
        "MemoryRecord": models_mod.MemoryRecord,
        "MemoryScope": models_mod.MemoryScope,
        "PackedContext": packer_mod.PackedContext,
        "RelationEdge": associative_mod.RelationEdge,
        "ScopeError": errors_mod.ScopeError,
        "ScopedFTSIndex": fts_mod.ScopedFTSIndex,
        "ScopedHDVCache": vector_cache_mod.ScopedHDVCache,
        "StorageError": errors_mod.StorageError,
        "SyncAgentMemory": client_mod.SyncAgentMemory,
        "SyncHybridMemoryRuntime": runtime_mod.SyncHybridMemoryRuntime,
        "ValidationError": errors_mod.ValidationError,
        "admit_or_skip": admission_mod.admit_or_skip,
        "apply_conformal_gate": conformal_mod.apply_conformal_gate,
        "bitemporal_ppr": associative_mod.bitemporal_ppr,
        "calibrate_conformal_threshold": conformal_mod.calibrate_conformal_threshold,
        "compute_idf_term_weights": packer_mod.compute_idf_term_weights,
        "evaluate_packed_utility": packer_mod.evaluate_packed_utility,
        "pack_context": packer_mod.pack_context,
    }

    assert __version__ == "5.0.0"
    for name, target in expected.items():
        assert name in mnemocore.__all__
        assert getattr(mnemocore, name) is target
    for name, imported in direct_imports.items():
        assert imported is expected[name]
    for name in (
        "AssociativeHit",
        "ConformalCalibrationSample",
        "ConformalThresholdResult",
        "RelationEdge",
        "ScopedHDVCache",
        "apply_conformal_gate",
        "bitemporal_ppr",
        "calibrate_conformal_threshold",
        "compute_idf_term_weights",
        "evaluate_packed_utility",
    ):
        assert name in mnemocore.hybrid.__all__
        assert getattr(mnemocore.hybrid, name) is expected[name]
    assert "Memory" in mnemocore.__all__
    assert "__version__" in mnemocore.__all__
    assert "Memory" in dir(mnemocore)


def test_legacy_memory_facade_still_raises_migration_error() -> None:
    with pytest.raises(RuntimeError, match="v3 migration"):
        Memory()


def test_pyproject_metadata_zero_core_deps_and_v3_scripts() -> None:
    pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data["project"]
    assert project["dependencies"] == []
    extras = project["optional-dependencies"]
    for extra in ("server", "mcp", "all", "dev"):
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
        memory.supersede(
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


async def test_top_level_admit_or_skip(tmp_path: Path) -> None:
    db_path = tmp_path / "admit.db"
    scope = MemoryScope(tenant_id="acme", user_id="alice", agent_id="ops-bot")
    async with await AgentMemory.open(db_path, scope=scope) as memory:
        res = await admit_or_skip(memory, scope, "Team deploys happen every Tuesday.")
        assert res.admitted
        assert res.record is not None
