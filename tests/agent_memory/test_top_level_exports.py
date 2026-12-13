"""Tests for top-level mnemocore exports, zero-dep metadata, and v3 quickstart."""

from __future__ import annotations

from pathlib import Path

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
    HybridMemoryRuntime,
    HybridRetriever,
    Memory,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    PackedContext,
    ScopedFTSIndex,
    SyncAgentMemory,
    SyncHybridMemoryRuntime,
    __version__,
    admit_or_skip,
    pack_context,
)
from mnemocore.agent_memory import admission as admission_mod
from mnemocore.agent_memory import client as client_mod
from mnemocore.agent_memory import models as models_mod

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from mnemocore.hybrid import context_packer as packer_mod
from mnemocore.hybrid import fts_index as fts_mod
from mnemocore.hybrid import retrieval as retrieval_mod
from mnemocore.hybrid import runtime as runtime_mod
from mnemocore.hybrid.contracts import RetrievalRequest


def test_top_level_exports_identity_and_all() -> None:
    expected = {
        "AbstentionConfig": retrieval_mod.AbstentionConfig,
        "AbstentionDecision": retrieval_mod.AbstentionDecision,
        "AdmissionConfig": admission_mod.AdmissionConfig,
        "AdmissionDecision": admission_mod.AdmissionDecision,
        "AdmissionFilter": admission_mod.AdmissionFilter,
        "AdmissionResult": admission_mod.AdmissionResult,
        "AgentMemory": client_mod.AgentMemory,
        "HybridMemoryRuntime": runtime_mod.HybridMemoryRuntime,
        "HybridRetriever": retrieval_mod.HybridRetriever,
        "MemoryKind": models_mod.MemoryKind,
        "MemoryRecord": models_mod.MemoryRecord,
        "MemoryScope": models_mod.MemoryScope,
        "PackedContext": packer_mod.PackedContext,
        "ScopedFTSIndex": fts_mod.ScopedFTSIndex,
        "SyncAgentMemory": client_mod.SyncAgentMemory,
        "SyncHybridMemoryRuntime": runtime_mod.SyncHybridMemoryRuntime,
        "admit_or_skip": admission_mod.admit_or_skip,
        "pack_context": packer_mod.pack_context,
    }

    assert isinstance(__version__, str) and __version__
    for name, target in expected.items():
        assert name in mnemocore.__all__
        assert getattr(mnemocore, name) is target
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
    for extra in ("server", "mcp", "legacy", "all", "dev"):
        assert extra in extras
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
