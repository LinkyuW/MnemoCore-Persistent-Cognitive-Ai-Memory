"""Quarantine must hold even when callers supply mixed-status records."""

from dataclasses import replace

import pytest

from mnemocore.agent_memory import MemoryKind, MemoryRecord, MemoryScope, MemoryStatus
from mnemocore.hybrid.associative import RelationEdge, bitemporal_ppr
from mnemocore.hybrid.contracts import RetrievalRequest
from mnemocore.hybrid.fts_index import ScopedFTSIndex
from mnemocore.hybrid.graph_builder import infer_associative_edges
from mnemocore.hybrid.retrieval import DeterministicHybridRetriever, HybridRetriever


@pytest.fixture
def notes():
    scope = MemoryScope(tenant_id="local", user_id="dev", agent_id="assistant")
    seed = MemoryRecord("a", scope, MemoryKind.FACT, "Alice owns Project Helios.")
    target = replace(seed, id="b", content="Project Helios uses Postgres port 9999.")
    return seed, target, replace(target, status=MemoryStatus.QUARANTINED)


def test_quarantine_blocks_graph_paths_and_seeds(notes):
    seed, target, quarantined = notes
    edges = [RelationEdge(seed.id, target.id, "related")]
    assert bitemporal_ppr(
        {seed.id: 1}, [seed, target], edges, scope=seed.scope, include_seeds=False
    )
    for start in (seed, quarantined):
        hits = bitemporal_ppr(
            {start.id: 1},
            [seed, quarantined],
            edges,
            scope=seed.scope,
            known_at=quarantined.created_at,
            include_seeds=False,
        )
        assert not hits


def test_quarantine_prevents_edge_inference(notes):
    seed, target, quarantined = notes
    assert infer_associative_edges([seed, target])
    assert not infer_associative_edges([seed, quarantined])


@pytest.mark.parametrize(
    "retriever", [HybridRetriever(), DeterministicHybridRetriever()]
)
def test_quarantine_prevents_ranking(notes, retriever):
    seed, target, quarantined = notes
    req = RetrievalRequest(scope=seed.scope, query=target.content)
    assert retriever.retrieve(req, [target])
    assert not retriever.retrieve(req, [quarantined])
    assert all(
        hit.memory.id != target.id
        for hit in retriever.retrieve(req, [seed, quarantined])
    )


@pytest.mark.parametrize("fts5", [False, None])
def test_quarantine_evicts_previous_index_entry(notes, fts5):
    seed, target, quarantined = notes
    with ScopedFTSIndex(seed.scope, use_fts5=fts5) as index:
        assert index.rebuild([target]) == 1
        index.upsert(quarantined)
        assert not index.search(seed.scope, "Postgres")
        assert index.rebuild([target, quarantined]) == 0
        index.upsert(target)
        assert index.search(seed.scope, "Postgres")
