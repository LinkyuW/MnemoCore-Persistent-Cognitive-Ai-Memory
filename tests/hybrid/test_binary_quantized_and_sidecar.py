"""Tests for 1-bit binary quantized semantic retrieval, ScopedGraphIndex, sidecar GDPR erasure, and ReDoS bounds."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
)
from mnemocore.hybrid import (
    AbstentionConfig,
    CallableEmbedder,
    ExactScopeError,
    HybridMemoryRuntime,
    HybridRetriever,
    RelationEdge,
    RetrievalRequest,
    ScopedEmbeddingCache,
    ScopedGraphIndex,
    ScopedProjectionStore,
    SyncHybridMemoryRuntime,
    binary_hamming_similarity,
    cosine_similarity,
    dot_product_clamped,
    extract_entities,
    l2_normalize_validated,
    quantize_binary,
)
from mnemocore.mcp.v3_stdio import V3StdioMCPServer


def _scope(user_id: str = "u1") -> MemoryScope:
    return MemoryScope(tenant_id="acme", user_id=user_id, agent_id="assistant")


def _record(
    memory_id: str,
    content: str,
    *,
    scope: MemoryScope | None = None,
    kind: MemoryKind = MemoryKind.FACT,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    updated_at: datetime | None = None,
) -> MemoryRecord:
    ts = updated_at or datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    return MemoryRecord(
        id=memory_id,
        scope=scope or _scope(),
        kind=kind,
        content=content,
        status=status,
        observed_at=ts,
        created_at=ts,
        updated_at=ts,
        valid_from=ts,
    )


def test_binary_quantization_zero_norm_mismatch_and_unit_roundtrip() -> None:
    # Zero-norm vectors map to is_zero=True and yield 0.0 Hamming similarity (not 1.0).
    z_bits, z_dim, z_flag = quantize_binary([0.0, 0.0, 0.0, 0.0])
    p_bits, p_dim, p_flag = quantize_binary([1.0, 2.0, 3.0, 4.0])
    assert z_flag is True
    assert z_dim == 4
    assert z_bits == 0
    assert p_flag is False
    assert (
        binary_hamming_similarity(
            z_bits, p_bits, z_dim, left_zero=z_flag, right_zero=p_flag
        )
        == 0.0
    )

    # Identical direction -> Hamming 1.0; opposite -> 0.0.
    n_bits, _, n_flag = quantize_binary([-1.0, -2.0, -3.0, -4.0])
    assert binary_hamming_similarity(p_bits, p_bits, p_dim) == pytest.approx(1.0)
    assert binary_hamming_similarity(
        p_bits, n_bits, p_dim, left_zero=p_flag, right_zero=n_flag
    ) == pytest.approx(0.0)

    # Overflow-safe unit normalization accuracy.
    huge = (1e200, -2e200, 3e200, 0.5e200)
    other = (2.0, -4.0, 6.0, 1.0)
    u_huge, z1 = l2_normalize_validated(huge)
    u_other, z2 = l2_normalize_validated(other)
    assert not z1 and not z2
    assert dot_product_clamped(u_huge, u_other) == pytest.approx(
        cosine_similarity(huge, other), abs=1e-6
    )

    with pytest.raises(ValueError, match="dimension mismatch"):
        dot_product_clamped((1.0, 0.0), (1.0, 0.0, 0.0))


def test_persistent_quantized_embeddings_and_two_stage_screening(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "semantic_sidecar.db"
    scope = _scope("sem")
    foreign_scope = _scope("foreign")

    calls = 0

    def embed_fn(text: str) -> tuple[float, ...]:
        nonlocal calls
        calls += 1
        low = text.casefold()
        vec = [((i % 7) - 3) * 0.02 for i in range(64)]
        if any(w in low for w in ("vegetarian", "meatless", "tofu")):
            for i in range(32):
                vec[i] = 1.0 if i % 2 == 0 else -1.0
        elif any(w in low for w in ("postgres", "database", "sql")):
            for i in range(32, 64):
                vec[i] = 1.0 if i % 2 == 0 else -1.0
        return tuple(vec)

    stable_embedder = CallableEmbedder(embed_fn, model_name="test-64d-v1")
    volatile_embedder = CallableEmbedder(embed_fn)

    records = [
        _record(f"d-{i}", f"Generic log message batch {i}", scope=scope)
        for i in range(298)
    ]
    target_diet = _record(
        "target-diet", "Plant-based meatless dinner uses tofu", scope=scope
    )
    target_db = _record("target-db", "Analytics runs sql database", scope=scope)
    records.extend([target_diet, target_db])

    # 1. Volatile embedder (no model_name) must NOT persist to disk.
    ps1 = ScopedProjectionStore.for_main_db(db_path, scope=scope)
    volatile_cache = ScopedEmbeddingCache(scope, projection_store=ps1)
    volatile_cache.get_or_embed(target_diet, volatile_embedder)
    assert ps1.load_embeddings("CallableEmbedder:embed_fn") == {}

    # 2. Stable embedder persists quantized + float32 vectors and accelerates 2-stage search.
    stable_cache = ScopedEmbeddingCache(scope, projection_store=ps1)
    retriever = HybridRetriever(
        embedder=stable_embedder, semantic_weight=0.6, semantic_screen_k=32
    )
    resp = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="vegetarian", limit=5),
        records,
        embedding_cache=stable_cache,
    )
    assert not resp.abstained
    assert resp.results[0].memory.id == "target-diet"
    assert calls > 0
    ps1.close()

    # 3. Cold restart: reloading from sidecar incurs ZERO re-embed calls for cached records!
    calls_before_reload = calls
    ps2 = ScopedProjectionStore.for_main_db(db_path, scope=scope)
    reloaded_cache = ScopedEmbeddingCache(scope, projection_store=ps2)
    resp_reloaded = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="vegetarian", limit=5),
        records,
        embedding_cache=reloaded_cache,
    )
    assert resp_reloaded.results[0].memory.id == "target-diet"
    # Only the 1 query embedding was computed; all 300 record embeddings loaded from sidecar!
    assert calls - calls_before_reload == 1

    # Foreign scope cannot share sidecar cache.
    with pytest.raises(ExactScopeError):
        ScopedEmbeddingCache(foreign_scope, projection_store=ps2)
    ps2.close()


def test_scoped_graph_index_incremental_eligibility_and_redos_bounds(
    tmp_path: Path,
) -> None:
    # ReDoS regression checks on adversarial inputs (< 250 ms; tolerates CI runner jitter
    # while still catching catastrophic backtracking orders of magnitude above linear time).
    for evil in ("a" + "_" * 5000 + "!", "a/" * 5000):
        t0 = time.perf_counter()
        _ = extract_entities(evil)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 250.0, f"ReDoS regression: {elapsed_ms:.2f} ms"

    scope = _scope("graph")
    db_path = tmp_path / "graph_sidecar.db"
    ps = ScopedProjectionStore.for_main_db(db_path, scope=scope)
    gi = ScopedGraphIndex(scope, projection_store=ps)

    r1 = _record("g1", "CobaltGateway routes requests to RedisShard77.", scope=scope)
    r2 = _record("g2", "RedisShard77 timeout blocked AuroraLedger.", scope=scope)
    r3 = _record("g3", "AuroraLedger writes audit logs.", scope=scope)
    edges = gi.sync_records([r1, r2, r3], watermark=(3, 3, "t1"))
    assert len(edges) >= 2

    # Quarantine r2 -> immediately removed from graph nodes & incident edges!
    r2_quarantined = _record(
        "g2",
        "RedisShard77 timeout blocked AuroraLedger.",
        scope=scope,
        status=MemoryStatus.QUARANTINED,
        updated_at=datetime(2026, 6, 2, 12, 0, tzinfo=timezone.utc),
    )
    edges_after_q = gi.sync_records([r1, r2_quarantined, r3], watermark=(4, 2, "t2"))
    assert all(e.source_id != "g2" and e.target_id != "g2" for e in edges_after_q)
    ps.close()

    # Cold restart reloads persisted graph cleanly.
    ps2 = ScopedProjectionStore.for_main_db(db_path, scope=scope)
    gi2 = ScopedGraphIndex(scope, projection_store=ps2)
    reloaded_edges = gi2.edges()
    assert reloaded_edges == edges_after_q
    ps2.close()


def test_gdpr_erasure_scrubs_sidecar_bytes_and_preserves_foreign_scope_on_windows(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "gdpr_sidecar.db"
    scope_a = _scope("victim-scope")
    scope_b = _scope("other-scope")
    canary = "CanaryRawBytesToken918273"

    def simple_embed(text: str) -> tuple[float, ...]:
        return (
            1.0 if "canary" in text.casefold() else 0.1,
            1.0 if "postgres" in text.casefold() else 0.1,
            0.5,
            0.25,
        )

    embedder = CallableEmbedder(simple_embed, model_name="gdpr-test-4d")

    with SyncAgentMemory.open(db_path, scope=scope_a) as mem_a:
        with SyncAgentMemory.open(db_path, scope=scope_b) as mem_b:
            victim = mem_a.remember(
                f"Secret {canary} connects to VaultService99.",
                kind=MemoryKind.FACT,
            )
            peer = mem_a.remember(
                "VaultService99 rotates encryption keys weekly.",
                kind=MemoryKind.FACT,
            )
            kept_b = mem_b.remember(
                "Other scope keeps Postgres port 5432 safely.",
                kind=MemoryKind.FACT,
            )

            rt_a = SyncHybridMemoryRuntime(
                mem_a,
                scope=scope_a,
                embedder=embedder,
                semantic_weight=0.5,
                persist_projections=True,
            )
            rt_b = SyncHybridMemoryRuntime(
                mem_b,
                scope=scope_b,
                embedder=embedder,
                semantic_weight=0.5,
                persist_projections=True,
            )
            assert rt_a.recall(scope_a, f"{canary} VaultService99")
            assert rt_b.recall(scope_b, "Postgres")[0].memory.id == kept_b.id

            sidecar_path = Path(f"{db_path}.hybrid.db")
            wal_path = Path(f"{sidecar_path}-wal")
            assert sidecar_path.exists()
            pre_sidecar_bytes = sidecar_path.read_bytes() + (
                wal_path.read_bytes() if wal_path.exists() else b""
            )
            assert canary.casefold().encode("utf-8") in pre_sidecar_bytes.lower()

            # Physical erase while rt_a and rt_b are BOTH active must succeed on Windows
            # and scrub canary bytes from BOTH memory.db and memory.db.hybrid.db!
            receipt = mem_a.erase([victim.id])
            assert receipt.erased_count == 1
            assert canary.encode("utf-8") not in db_path.read_bytes()
            assert (
                canary.casefold().encode("utf-8")
                not in sidecar_path.read_bytes().lower()
            )
            assert not wal_path.exists()
            assert mem_a.verify_chain().valid is True

            # Peer and foreign scope remain intact & searchable.
            assert rt_a.recall(scope_a, "VaultService99")[0].memory.id == peer.id
            assert rt_b.recall(scope_b, "Postgres")[0].memory.id == kept_b.id
            rt_a.projection_store.close()  # type: ignore[union-attr]
            rt_b.projection_store.close()  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_mcp_read_only_does_not_create_sidecar_file(tmp_path: Path) -> None:
    db_path = tmp_path / "mcp_ro.db"
    scope = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
    async with await AgentMemory.open(db_path, scope=scope) as mem:
        await mem.remember(
            "Read-only MCP server must not touch disk sidecar.",
            kind=MemoryKind.FACT,
        )

    server = await V3StdioMCPServer.open(db_path, scope=scope, allow_write=False)
    try:
        res = await server.call_tool("memory_search", {"query": "sidecar", "limit": 5})
        assert res["count"] == 1
        assert not Path(f"{db_path}.hybrid.db").exists()
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_quarantined_external_mutation_not_masked_by_remember_fast_path(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "quarantine_mask.db"
    scope = _scope("qmask")
    async with await AgentMemory.open(db_path, scope=scope) as mem:
        r1 = await mem.remember(
            "CobaltGateway secret key rotation policy", kind=MemoryKind.FACT
        )
        runtime = HybridMemoryRuntime(mem, scope=scope)
        assert [h.memory.id for h in await runtime.recall(scope, "CobaltGateway")] == [
            r1.id
        ]

        # External quarantine happens directly on AgentMemory
        await mem.quarantine(r1.id, reason="compromised")
        # Subsequent runtime.remember() must detect stale watermark and NOT serve r1!
        r2 = await runtime.remember(
            "CobaltGateway unrelated note", kind=MemoryKind.FACT
        )
        hits = await runtime.recall(scope, "CobaltGateway")
        hit_ids = {h.memory.id for h in hits}
        assert r1.id not in hit_ids
        assert r2.id in hit_ids


def test_symlinked_sidecar_rejected_before_resolve_and_invalidate_deletes_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "sym.db"
    sidecar_path = tmp_path / "sym.db.hybrid.db"
    scope = _scope("sym")

    # Simulate symlinked sidecar even on Windows without admin privileges via monkeypatch
    real_is_symlink = Path.is_symlink

    def fake_is_symlink(self: Path) -> bool:
        if self.name.endswith(".hybrid.db") and not str(self).endswith("sym.db"):
            return True
        return real_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    with pytest.raises(ValueError, match="symlinked"):
        ScopedProjectionStore.for_main_db(db_path, scope=scope)
    with pytest.raises(ValueError, match="symlinked"):
        ScopedProjectionStore(scope, db_path=sidecar_path)
    monkeypatch.undo()

    # Verify cache.invalidate() also removes the row from sidecar projection_store
    ps = ScopedProjectionStore.for_main_db(db_path, scope=scope)
    emb = CallableEmbedder(lambda t: (1.0, 0.5, 0.25), model_name="inv-test-3d")
    cache = ScopedEmbeddingCache(scope, projection_store=ps)
    rec = _record("m-inv", "invalidate sidecar test", scope=scope)
    cache.get_or_embed(rec, emb)
    assert "m-inv" in ps.load_embeddings("CallableEmbedder:inv-test-3d")
    assert cache.invalidate("m-inv") is True
    assert "m-inv" not in ps.load_embeddings("CallableEmbedder:inv-test-3d")
    ps.close()


def test_symlinked_wal_and_shm_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sidecar_path = tmp_path / "wal_sym.db.hybrid.db"
    scope = _scope("wal-sym")
    real_is_symlink = Path.is_symlink

    for suffix in ("-wal", "-shm"):

        def fake_is_symlink(self: Path, target_suffix: str = suffix) -> bool:
            if self.name.endswith(f".hybrid.db{target_suffix}"):
                return True
            return real_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
        with pytest.raises(ValueError, match="symlinked"):
            ScopedProjectionStore(scope, db_path=sidecar_path)
        monkeypatch.undo()


def test_kind_filter_query_does_not_corrupt_graph_index_or_sidecar(
    tmp_path: Path,
) -> None:
    """H4: kind-filtered query when at candidate_budget must not prune other kinds from graph_index."""
    db_path = tmp_path / "kind_filter_graph.db"
    scope = _scope("kind-h4")
    with SyncHybridMemoryRuntime.open(
        db_path,
        scope=scope,
        candidate_budget=4,
        persist_projections=True,
    ) as rt:
        fact1 = rt.remember(
            "CobaltGateway routes traffic to RedisShard77.", kind=MemoryKind.FACT
        )
        fact2 = rt.remember(
            "RedisShard77 failure stalled AuroraLedger.", kind=MemoryKind.FACT
        )
        obs1 = rt.remember(
            "ObsBeacon1 connects to ObsRelay99.", kind=MemoryKind.OBSERVATION
        )
        obs2 = rt.remember("ObsRelay99 flushed ObsSink88.", kind=MemoryKind.OBSERVATION)

        # Trigger PPR with kind_filter=OBSERVATION while len(cached_active) == candidate_budget (4)
        resp_obs = rt.recall_with_plan(
            scope,
            "Why did ObsBeacon1 affect ObsSink88?",
            kind=MemoryKind.OBSERVATION,
            limit=5,
        )
        assert resp_obs.plan.use_ppr is True
        # Full scope graph must still include BOTH FACT and OBSERVATION nodes!
        assert rt.graph_index.node_count == 4
        edges = rt.graph_index.edges()
        edge_nodes = {e.source_id for e in edges} | {e.target_id for e in edges}
        assert {fact1.id, fact2.id, obs1.id, obs2.id}.issubset(edge_nodes)

        # Persisted sidecar must also retain all 4 nodes across cold restart!
        ps_check = ScopedProjectionStore.for_main_db(db_path, scope=scope)
        try:
            nodes_disk, edges_disk, _wm = ps_check.load_graph_state()
            assert {fact1.id, fact2.id, obs1.id, obs2.id} == set(nodes_disk.keys())
            assert len(edges_disk) >= 2
        finally:
            ps_check.close()


def test_forget_invalidates_graph_index_and_sidecar_immediately(
    tmp_path: Path,
) -> None:
    """H5: forget() immediately removes node & incident edges from graph_index and disk sidecar."""
    db_path = tmp_path / "forget_graph.db"
    scope = _scope("forget-h5")
    with SyncHybridMemoryRuntime.open(
        db_path,
        scope=scope,
        persist_projections=True,
    ) as rt:
        r1 = rt.remember(
            "CobaltGateway routes traffic to RedisShard77.", kind=MemoryKind.FACT
        )
        r2 = rt.remember(
            "RedisShard77 timeout stalled AuroraLedger.", kind=MemoryKind.FACT
        )
        r3 = rt.remember(
            "AuroraLedger writes audit logs for CobaltGateway.", kind=MemoryKind.FACT
        )
        _ = rt.recall_with_plan(
            scope, "Why did CobaltGateway affect AuroraLedger?", limit=5
        )
        assert rt.graph_index.node_count == 3

        rt.forget(r2.id, reason="no longer relevant")

        # Immediately purged from in-memory graph index
        assert rt.graph_index.node_count == 2
        assert all(
            e.source_id != r2.id and e.target_id != r2.id
            for e in rt.graph_index.edges()
        )
        # Immediately purged from disk sidecar too
        ps_check = ScopedProjectionStore.for_main_db(db_path, scope=scope)
        try:
            nodes_disk, edges_disk, wm_disk = ps_check.load_graph_state()
            assert r2.id not in nodes_disk
            assert all(
                e.source_id != r2.id and e.target_id != r2.id for e in edges_disk
            )
            assert wm_disk is None
        finally:
            ps_check.close()

        # Subsequent sync reconciles cleanly with surviving records (M8 + H5)
        edges_after = rt.graph_index.sync_records(
            rt.active_records_snapshot(),
            hdv_cache=rt.vector_cache,
            watermark=rt._cached_watermark,
        )
        assert any({e.source_id, e.target_id} == {r1.id, r3.id} for e in edges_after)


def test_small_delta_evicts_weakest_edge_when_stronger_edge_arrives(
    tmp_path: Path,
) -> None:
    """H6: is_small_delta evicts weakest incident edge at max_edges_per_node when a stronger edge arrives."""
    scope = _scope("evict-h6")
    db_path = tmp_path / "evict_h6.db"
    ps = ScopedProjectionStore.for_main_db(db_path, scope=scope)
    try:
        gi = ScopedGraphIndex(
            scope,
            projection_store=ps,
            max_edges_per_node=2,
            max_entity_df=100,
            max_entity_df_ratio=0.9,
        )
        base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
        # Seed >64 nodes so subsequent 1-record addition triggers is_small_delta!
        records: list[MemoryRecord] = [
            _record(
                "hub",
                "RareAlpha RareBeta RareGamma WeakTagA WeakTagB ExtraOne ExtraTwo ExtraThree ExtraFour",
                scope=scope,
                updated_at=base_ts,
            ),
            _record(
                "weak-a",
                "WeakTagA NoiseA1 NoiseA2 NoiseA3 NoiseA4 NoiseA5",
                scope=scope,
                updated_at=base_ts,
            ),
            _record(
                "weak-b",
                "WeakTagB NoiseB1 NoiseB2 NoiseB3 NoiseB4 NoiseB5",
                scope=scope,
                updated_at=base_ts,
            ),
        ]
        # Add filler nodes so n_docs > 64 and initial graph has edges
        for i in range(65):
            records.append(
                _record(
                    f"filler-{i:02d}",
                    f"FillerService{i} interacts with FillerQueue{i}.",
                    scope=scope,
                    updated_at=base_ts,
                )
            )

        edges_v1 = gi.sync_records(records, watermark=(1, len(records), "t1"))
        hub_edges_v1 = [
            e for e in edges_v1 if e.source_id == "hub" or e.target_id == "hub"
        ]
        assert len(hub_edges_v1) == 2
        weakest_v1 = min(e.confidence for e in hub_edges_v1)

        # Now add ONE new node sharing three rare entities with hub (strictly higher confidence!)
        strong_peer = _record(
            "strong-peer",
            "RareAlpha RareBeta RareGamma",
            scope=scope,
            updated_at=base_ts + timedelta(minutes=1),
        )
        records.append(strong_peer)
        edges_v2 = gi.sync_records(records, watermark=(2, len(records), "t2"))
        hub_edges_v2 = [
            e for e in edges_v2 if e.source_id == "hub" or e.target_id == "hub"
        ]
        assert len(hub_edges_v2) == 2
        assert any(
            {e.source_id, e.target_id} == {"hub", "strong-peer"}
            and e.confidence > weakest_v1
            for e in hub_edges_v2
        )

        # Verify SQLite sidecar matches memory (evicted edge removed from SQLite too!)
        _nodes_disk, edges_disk, _wm = ps.load_graph_state()
        hub_edges_disk = [
            e for e in edges_disk if e.source_id == "hub" or e.target_id == "hub"
        ]
        assert len(hub_edges_disk) == 2
        assert any(
            {e.source_id, e.target_id} == {"hub", "strong-peer"} for e in hub_edges_disk
        )
    finally:
        ps.close()


def test_intermediate_session_record_removes_obsolete_follows_edge(
    tmp_path: Path,
) -> None:
    """H7: inserting record C chronologically between A and B removes obsolete (A, B, 'follows')."""
    scope = _scope("follows-h7")
    db_path = tmp_path / "follows_h7.db"
    ps = ScopedProjectionStore.for_main_db(db_path, scope=scope)
    try:
        gi = ScopedGraphIndex(scope, projection_store=ps)
        t1 = datetime(2026, 6, 1, 10, 0, tzinfo=timezone.utc)
        t2 = datetime(2026, 6, 1, 11, 0, tzinfo=timezone.utc)
        t3 = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)

        def _session_rec(mid: str, content: str, ts: datetime) -> MemoryRecord:
            return MemoryRecord(
                id=mid,
                scope=scope,
                kind=MemoryKind.EPISODE,
                content=content,
                metadata={"session_id": "sess-chain"},
                observed_at=ts,
                created_at=ts,
                updated_at=ts,
                valid_from=ts,
            )

        # Add >64 background records so inserting rec_b triggers is_small_delta too!
        bg = [
            _record(f"bg-{i:02d}", f"BgEntity{i} linked with BgPair{i}.", scope=scope)
            for i in range(66)
        ]
        rec_a = _session_rec("sess-a", "Step alpha initialized.", t1)
        rec_c = _session_rec("sess-c", "Step gamma completed.", t3)

        edges_v1 = gi.sync_records([*bg, rec_a, rec_c], watermark=(1, 68, "w1"))
        follows_v1 = {
            (e.source_id, e.target_id) for e in edges_v1 if e.relation_type == "follows"
        }
        assert ("sess-a", "sess-c") in follows_v1

        # Insert intermediate rec_b at t2 between t1 and t3
        rec_b = _session_rec("sess-b", "Step beta processed.", t2)
        edges_v2 = gi.sync_records([*bg, rec_a, rec_b, rec_c], watermark=(2, 69, "w2"))
        follows_v2 = {
            (e.source_id, e.target_id) for e in edges_v2 if e.relation_type == "follows"
        }
        assert ("sess-a", "sess-c") not in follows_v2
        assert ("sess-a", "sess-b") in follows_v2
        assert ("sess-b", "sess-c") in follows_v2

        # Deterministic sorting in is_small_delta matches _sorted_bounded_edges()
        assert edges_v2 == tuple(
            sorted(
                edges_v2,
                key=lambda e: (
                    e.scope_key or "",
                    e.source_id,
                    -e.confidence,
                    e.relation_type,
                    e.target_id,
                ),
            )
        )

        # Persisted sidecar also dropped obsolete (sess-a, sess-c, 'follows')!
        _nodes_disk, edges_disk, _wm = ps.load_graph_state()
        follows_disk = {
            (e.source_id, e.target_id)
            for e in edges_disk
            if e.relation_type == "follows"
        }
        assert ("sess-a", "sess-c") not in follows_disk
        assert ("sess-a", "sess-b") in follows_disk
        assert ("sess-b", "sess-c") in follows_disk
    finally:
        ps.close()


def test_binary_hamming_similarity_input_validation_and_upsert_validation() -> None:
    """M3 + M9: strict integer/bit-width validation in binary_hamming_similarity and upsert_embedding."""
    with pytest.raises(TypeError):
        binary_hamming_similarity(True, 0, 4)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        binary_hamming_similarity(0, False, 4)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        binary_hamming_similarity(0, 0, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        binary_hamming_similarity(-1, 0, 4)
    with pytest.raises(ValueError):
        binary_hamming_similarity(0, -5, 4)
    with pytest.raises(ValueError):
        binary_hamming_similarity(1 << 4, 0, 4)
    with pytest.raises(ValueError):
        binary_hamming_similarity(0, (1 << 4) + 1, 4)

    ps = ScopedProjectionStore(_scope("m9"))
    try:
        with pytest.raises(ValueError, match="dim"):
            ps.upsert_embedding(
                key=("m1", "t", "h", "e1"),
                unit_vec=(1.0, 0.0),
                binary_int=1,
                dim=0,
                is_zero_norm=False,
            )
        with pytest.raises(ValueError, match="unit_vec length"):
            ps.upsert_embedding(
                key=("m1", "t", "h", "e1"),
                unit_vec=(1.0, 0.0),
                binary_int=1,
                dim=3,
                is_zero_norm=False,
            )
        with pytest.raises(ValueError, match="binary_int"):
            ps.upsert_embedding(
                key=("m1", "t", "h", "e1"),
                unit_vec=(1.0, 0.0),
                binary_int=4,
                dim=2,
                is_zero_norm=False,
            )
        with pytest.raises(ValueError, match="binary_int"):
            ps.upsert_embedding(
                key=("m1", "t", "h", "e1"),
                unit_vec=(1.0, 0.0),
                binary_int=-1,
                dim=2,
                is_zero_norm=False,
            )
    finally:
        ps.close()


def test_save_graph_snapshot_with_none_created_at_reloads_cleanly(
    tmp_path: Path,
) -> None:
    """M4: edges with created_at=None reload cleanly without wiping the graph."""
    scope = _scope("m4")
    db_path = tmp_path / "m4_none_ts.db"
    ps = ScopedProjectionStore.for_main_db(db_path, scope=scope)
    try:
        now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
        node_a = {
            "memory_id": "a",
            "updated_at": now.isoformat(),
            "content_sha256": "abc",
            "status": "active",
            "observed_at": now,
            "created_at": now,
            "valid_from": now,
            "valid_to": None,
            "session_id": None,
            "entities": ("alpha",),
            "hdv": 0x1234,
        }
        node_b = {**node_a, "memory_id": "b", "entities": ("alpha", "beta")}
        edge = RelationEdge(
            source_id="a",
            target_id="b",
            relation_type="co_entity",
            confidence=0.9,
            created_at=None,
            scope_key=scope.scope_key,
        )
        ps.save_graph_snapshot(
            upserted_nodes=[node_a, node_b],
            removed_node_ids=[],
            edges=[edge],
            watermark=(1, 2, "w1"),
        )
        nodes, edges, wm = ps.load_graph_state()
        assert set(nodes.keys()) == {"a", "b"}
        assert len(edges) == 1
        assert edges[0].created_at is None
        assert wm == (1, 2, "w1")
    finally:
        ps.close()


def test_embedding_cache_multi_embedder_no_collision_and_no_hydration_resurrection(
    tmp_path: Path,
) -> None:
    """H9 + M9: distinct embedders coexist by (record_id, embedder_id) and
    concurrent invalidate prevents hydration resurrection."""
    scope = _scope("h9")
    db_path = tmp_path / "h9_multi.db"
    ps = ScopedProjectionStore.for_main_db(db_path, scope=scope)
    try:
        calls_a = 0
        calls_b = 0

        def fn_a(text: str) -> tuple[float, ...]:
            nonlocal calls_a
            calls_a += 1
            return (1.0, 0.0, 0.0)

        def fn_b(text: str) -> tuple[float, ...]:
            nonlocal calls_b
            calls_b += 1
            return (0.0, 1.0, 0.0, 0.0)

        emb_a = CallableEmbedder(fn_a, model_name="model-a")
        emb_b = CallableEmbedder(fn_b, model_name="model-b")
        rec = _record("shared-id", "dual embedder record", scope=scope)

        cache = ScopedEmbeddingCache(scope, projection_store=ps)
        va1 = cache.get_or_embed(rec, emb_a)
        vb1 = cache.get_or_embed(rec, emb_b)
        assert len(va1) == 3 and len(vb1) == 4
        assert len(cache) == 2

        # Repeated calls for BOTH embedders must hit cache (zero collisions/evictions!)
        assert cache.get_or_embed(rec, emb_a) == va1
        assert cache.get_or_embed(rec, emb_b) == vb1
        assert calls_a == 1
        assert calls_b == 1

        # invalidate(record_id) removes entries for ALL embedders
        assert cache.invalidate(rec.id) is True
        assert len(cache) == 0

        # Re-populate disk for hydration race test
        cache.get_or_embed(rec, emb_a)

        # Fresh cache with delayed load_embeddings: concurrent invalidate must NOT resurrect!
        cache2 = ScopedEmbeddingCache(scope, projection_store=ps)
        orig_load = ps.load_embeddings
        entered_load = threading.Event()
        allow_finish = threading.Event()

        def slow_load(eid: str):
            entered_load.set()
            allow_finish.wait(timeout=2.0)
            return orig_load(eid)

        ps.load_embeddings = slow_load  # type: ignore[method-assign]
        err: list[BaseException] = []

        def hydrate_worker() -> None:
            try:
                cache2._hydrate_if_needed(emb_a)
            except BaseException as exc:
                err.append(exc)

        t = threading.Thread(target=hydrate_worker)
        t.start()
        assert entered_load.wait(timeout=2.0)
        # Invalidate blocks until hydration finishes (same lock), then deletes the entry cleanly!
        inv_done = threading.Event()

        def inv_worker() -> None:
            cache2.invalidate(rec.id)
            inv_done.set()

        t_inv = threading.Thread(target=inv_worker)
        t_inv.start()
        time.sleep(0.05)
        allow_finish.set()
        t.join(timeout=2.0)
        t_inv.join(timeout=2.0)
        assert not err
        assert inv_done.is_set()
        assert len(cache2) == 0
        assert orig_load("CallableEmbedder:model-a") == {}
    finally:
        ps.close()


def test_degenerate_all_equal_binary_quantization_falls_back_cleanly() -> None:
    """M11: when all 1-bit Hamming similarities tie (ReLU/all-positive embeddings), Stage 2 scores all records."""
    scope = _scope("m11-relu")

    def relu_embed(text: str) -> tuple[float, ...]:
        # Strictly positive vectors -> every 1-bit sign code is all-1s (100% Hamming tie)!
        if "needle-match" in text:
            return (10.0, 0.001, 0.001, 0.001)
        return (0.001, 10.0, 10.0, 10.0)

    embedder = CallableEmbedder(relu_embed, model_name="relu-4d")
    # Put target at ID "a-000" (lexicographically smallest so ID tie-breaking would drop it!)
    records = [
        _record(
            "a-000-target", "Completely unrelated words for needle-match.", scope=scope
        )
    ] + [
        _record(f"z-{i:04d}", f"Generic positive distractor number {i}", scope=scope)
        for i in range(250)
    ]

    retriever = HybridRetriever(
        embedder=embedder,
        semantic_weight=0.8,
        semantic_screen_k=16,
        abstention=AbstentionConfig(enabled=False),
    )
    resp = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="needle-match", limit=3),
        records,
    )
    assert resp.results
    assert resp.results[0].memory.id == "a-000-target"


def test_runtime_open_closes_memory_on_init_failure(tmp_path: Path) -> None:
    """H10: SyncHybridMemoryRuntime.open() closes underlying SyncAgentMemory if __init__ fails."""
    db_path = tmp_path / "h10_init_fail.db"
    scope = _scope("h10")
    with pytest.raises(ValueError, match="candidate_budget"):
        SyncHybridMemoryRuntime.open(
            db_path,
            scope=scope,
            candidate_budget=0,
        )
    # Database remains cleanly accessible (no leaked handles)
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        rec = mem.remember("post-failure write ok", kind=MemoryKind.FACT)
        assert rec.id


class _ModelLessEmbedder:
    """An embedder with no ``model_name``: identity must still be unique per object."""

    def __init__(self, vector: tuple[float, ...]) -> None:
        self._vector = vector

    def embed(self, text: str) -> tuple[float, ...]:
        return self._vector


def test_embedder_identity_is_never_reused_between_live_instances() -> None:
    """``id()`` must not key the cache: CPython reuses heap addresses.

    Regression: two different models of the same class could share one identity
    (a freed instance's address is reused), so a fresh embedder was served the
    previous model's vectors with no error.
    """
    from mnemocore.hybrid.semantic import _embedder_identity

    first = _ModelLessEmbedder((1.0, 0.0))
    second = _ModelLessEmbedder((0.0, 1.0))
    identities = {_embedder_identity(first), _embedder_identity(second)}
    assert len(identities) == 2
    # Stable per live object.
    assert _embedder_identity(first) == _embedder_identity(first)

    callable_ids = {
        _embedder_identity(CallableEmbedder(lambda text: (1.0, 0.0))),
        _embedder_identity(CallableEmbedder(lambda text: (1.0, 0.0))),
    }
    assert len(callable_ids) == 2


def test_embedding_cache_does_not_serve_one_model_another_models_vectors(
    tmp_path: Path,
) -> None:
    """A per-call embedder must never be served a previous model's vector."""
    scope = MemoryScope(tenant_id="acme", user_id="alice", agent_id="bot")
    record = MemoryRecord("m-1", scope, MemoryKind.FACT, "cache identity probe")
    cache = ScopedEmbeddingCache(scope, max_entries=16)

    first = cache.get_or_embed_quantized(record, _ModelLessEmbedder((1.0, 0.0)))
    for _ in range(8):
        fresh = _ModelLessEmbedder((0.0, 1.0))
        served = cache.get_or_embed_quantized(record, fresh)
        assert served[0] == (0.0, 1.0)
        assert served[0] != first[0]
