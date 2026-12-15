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


def test_scoped_graph_index_sync_is_order_independent(notes):
    """`ScopedGraphIndex.sync_records` must collapse revisions like the eligible rule.

    Regression: it deduped with "last iteration wins", so a historical snapshot
    listing a newer QUARANTINED revision before an older ACTIVE one resurrected
    the quarantined record as a node with edges.
    """
    from mnemocore.hybrid.graph_builder import ScopedGraphIndex

    seed, target, quarantined = notes
    pool = [seed, target, quarantined, replace(target, content="Alice owns Helios.")]

    forward_edges: set[tuple[str, str]] = set()
    reverse_edges: set[tuple[str, str]] = set()
    for order, bucket in ((pool, forward_edges), (list(reversed(pool)), reverse_edges)):
        index = ScopedGraphIndex(seed.scope)
        for edge in index.sync_records(order):
            bucket.add((edge.source_id, edge.target_id))

    assert forward_edges == reverse_edges
    index = ScopedGraphIndex(seed.scope)
    node_ids = set(index.sync_records([quarantined, target]) and index.node_ids())
    assert quarantined.id not in node_ids


def test_tier_and_graph_projections_are_order_independent(notes):
    """Both projections must drop a quarantined revision whatever the input order."""
    from mnemocore.hybrid.projections import (
        rebuild_graph_projection,
        rebuild_tier_projection,
    )

    seed, target, quarantined = notes
    pool = [seed, target, quarantined]
    forward = rebuild_tier_projection(seed.scope, pool)
    reverse = rebuild_tier_projection(seed.scope, list(reversed(pool)))
    assert forward.tiers == reverse.tiers
    assert all(quarantined.id not in ids for _tier, ids in forward.tiers)

    forward_graph = rebuild_graph_projection(seed.scope, pool)
    reverse_graph = rebuild_graph_projection(seed.scope, list(reversed(pool)))
    assert forward_graph.node_ids == reverse_graph.node_ids
    assert forward_graph.edges == reverse_graph.edges
    assert quarantined.id not in forward_graph.node_ids
