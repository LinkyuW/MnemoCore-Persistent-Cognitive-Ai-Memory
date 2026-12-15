"""Tests for mnemocore.hybrid.graph_builder."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from mnemocore.agent_memory import MemoryKind, MemoryRecord, MemoryScope, MemoryStatus
from mnemocore.hybrid import BinaryHDV, ScopedHDVCache, bitemporal_ppr
from mnemocore.hybrid.graph_builder import extract_entities, infer_associative_edges

_T0 = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)


def _scope(
    tenant: str = "acme",
    user: str = "alice",
    agent: str = "bot",
    project: str | None = None,
    session: str | None = None,
) -> MemoryScope:
    return MemoryScope(
        tenant_id=tenant,
        user_id=user,
        agent_id=agent,
        project_id=project,
        session_id=session,
    )


def _rec(
    rid: str,
    content: str,
    *,
    scope: MemoryScope | None = None,
    metadata: dict[str, object] | None = None,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    observed_at: datetime | None = None,
    created_at: datetime | None = None,
    valid_from: datetime | None = None,
    valid_to: datetime | None = None,
) -> MemoryRecord:
    ts = observed_at or _T0
    return MemoryRecord(
        id=rid,
        scope=scope or _scope(),
        kind=MemoryKind.FACT,
        content=content,
        metadata=metadata or {},
        status=status,
        observed_at=ts,
        created_at=created_at or ts,
        updated_at=created_at or ts,
        valid_from=valid_from,
        valid_to=valid_to,
    )


class TestExtractEntities:
    def test_extracts_all_supported_entity_kinds(self) -> None:
        text = (
            "The HybridRetriever in src/mnemocore/hybrid/retrieval.py fixed "
            "PR-412 and CVE-2026-9910 using `bitemporal_ppr` and scope_key "
            "for eu-central-1 under Project Atlas with FTS5 and WAL."
        )
        ents = set(extract_entities(text))
        assert "hybridretriever" in ents
        assert "src/mnemocore/hybrid/retrieval.py" in ents
        assert "pr-412" in ents
        assert "cve-2026-9910" in ents
        assert "bitemporal_ppr" in ents
        assert "scope_key" in ents
        assert "eu-central-1" in ents
        assert "project atlas" in ents
        assert "fts5" in ents
        assert "wal" in ents

    def test_filters_stopwords_and_sentence_starters(self) -> None:
        text = "When this update is done, please ensure the service stays healthy."
        ents = extract_entities(text)
        assert "when" not in ents
        assert "this" not in ents
        assert "please" not in ents
        assert "the" not in ents

    def test_empty_and_type_validation(self) -> None:
        assert extract_entities("") == ()
        assert extract_entities("   \n\t ") == ()
        with pytest.raises(TypeError):
            extract_entities(123)  # type: ignore[arg-type]


class TestInferAssociativeEdges:
    def test_idf_weighted_co_entity_prefers_rare_entities(self) -> None:
        scope = _scope()
        # "eu-central-1" appears in all 5 records (common); "Project Orion" only in r1 & r2 (rare).
        records = [
            _rec("r1", "Service runs in eu-central-1 for Project Orion.", scope=scope),
            _rec("r2", "Backup runs in eu-central-1 for Project Orion.", scope=scope),
            _rec("r3", "Metrics live in eu-central-1 dashboard.", scope=scope),
            _rec("r4", "Logs stay in eu-central-1 archive.", scope=scope),
            _rec("r5", "Alerts route in eu-central-1 queue.", scope=scope),
        ]
        edges = infer_associative_edges(records, synonymy_threshold=0.92)
        co_edges = {
            (e.source_id, e.target_id): e
            for e in edges
            if e.relation_type == "co_entity"
        }
        assert ("r1", "r2") in co_edges
        assert ("r3", "r4") in co_edges
        # Rare entity pair must score strictly higher than ubiquitous entity pair.
        assert co_edges[("r1", "r2")].confidence > co_edges[("r3", "r4")].confidence

    def test_session_follows_edges_chronological(self) -> None:
        scope = _scope()
        r1 = _rec(
            "m3",
            "Final verification passed.",
            scope=scope,
            metadata={"session_id": "sess-42"},
            observed_at=_T0 + timedelta(minutes=20),
        )
        r2 = _rec(
            "m1",
            "Started database migration.",
            scope=scope,
            metadata={"session_id": "sess-42"},
            observed_at=_T0,
        )
        r3 = _rec(
            "m2",
            "Applied schema index patch.",
            scope=scope,
            metadata={"session_id": "sess-42"},
            observed_at=_T0 + timedelta(minutes=10),
        )
        other = _rec(
            "m4",
            "Different session note.",
            scope=scope,
            metadata={"session_id": "sess-99"},
            observed_at=_T0 + timedelta(minutes=5),
        )
        edges = infer_associative_edges([r1, r2, r3, other])
        follows = [
            (e.source_id, e.target_id) for e in edges if e.relation_type == "follows"
        ]
        assert follows == [("m1", "m2"), ("m2", "m3")]

    def test_hdv_synonymy_edges_respect_threshold_and_duplicate_ceiling(self) -> None:
        scope = _scope()
        base = "database connection pool uses thirty seconds idle timeout"
        near = "database connection pool uses thirty seconds idle timeouts"
        exact_dup = base
        unrelated = "quarterly marketing calendar ships graphic assets friday"

        sim_near = BinaryHDV.similarity(base, near)
        sim_dup = BinaryHDV.similarity(base, exact_dup)
        assert sim_dup == 1.0
        assert 0.78 <= sim_near < 0.99

        r_base = _rec("a", base, scope=scope)
        r_near = _rec("b", near, scope=scope)
        r_dup = _rec("c", exact_dup, scope=scope)
        r_other = _rec("d", unrelated, scope=scope)

        cache = ScopedHDVCache(scope)
        edges = infer_associative_edges(
            [r_base, r_near, r_dup, r_other],
            hdv_cache=cache,
            synonymy_threshold=0.78,
            duplicate_ceiling=0.98,
        )
        sim_pairs = {
            (e.source_id, e.target_id) for e in edges if e.relation_type == "similar_to"
        }
        assert ("a", "b") in sim_pairs
        assert ("a", "c") not in sim_pairs
        assert ("a", "d") not in sim_pairs
        assert cache.stats().size == 4

    def test_max_edges_per_node_cap_and_scope_isolation(self) -> None:
        s1 = _scope(tenant="t1")
        s2 = _scope(tenant="t2")
        records = [
            _rec(f"n{i:02d}", f"Deploy Project Atlas shard_{i}", scope=s1)
            for i in range(12)
        ]
        records.append(_rec("foreign", "Deploy Project Atlas foreign shard", scope=s2))
        edges = infer_associative_edges(records, max_edges_per_node=3)
        # Zero cross-scope edges.
        for edge in edges:
            assert edge.source_id != "foreign"
            assert edge.target_id != "foreign"
            assert edge.scope_key == s1.scope_key
        # Outgoing edges per source capped at 3.
        counts: dict[str, int] = {}
        for edge in edges:
            counts[edge.source_id] = counts.get(edge.source_id, 0) + 1
        assert all(c <= 3 for c in counts.values())

    def test_skips_forgotten_and_disjoint_validity_records(self) -> None:
        scope = _scope()
        r_active = _rec(
            "a",
            "Project Helios uses eu-west-1.",
            scope=scope,
            valid_from=_T0,
            valid_to=_T0 + timedelta(days=10),
        )
        r_forgotten = _rec(
            "b",
            "Project Helios secret note.",
            scope=scope,
            status=MemoryStatus.FORGOTTEN,
        )
        r_future = _rec(
            "c",
            "Project Helios moves to eu-west-1 v2.",
            scope=scope,
            valid_from=_T0 + timedelta(days=20),
        )
        edges = infer_associative_edges([r_active, r_forgotten, r_future])
        assert edges == ()

    def test_end_to_end_two_hop_discovery_with_bitemporal_ppr(self) -> None:
        scope = _scope()
        # Hop 0 -> Hop 1 via shared entity "Project Helios"
        # Hop 1 -> Hop 2 via shared entity "deploy_freeze_gate"
        # Hop 0 and Hop 2 share ZERO tokens or entities directly!
        r0 = _rec(
            "seed_doc",
            "Alice owns Project Helios release planning.",
            scope=scope,
            valid_from=_T0,
        )
        r1 = _rec(
            "bridge_doc",
            "Project Helios requires passing `deploy_freeze_gate` checks.",
            scope=scope,
            valid_from=_T0,
        )
        r2 = _rec(
            "target_doc",
            "The `deploy_freeze_gate` blocks merges every Thursday at sixteen UTC.",
            scope=scope,
            valid_from=_T0,
        )
        distractor = _rec(
            "noise_doc",
            "Cafeteria serves espresso and croissants each morning.",
            scope=scope,
            valid_from=_T0,
        )

        records = [r0, r1, r2, distractor]
        edges = infer_associative_edges(records)
        hits = bitemporal_ppr(
            {"seed_doc": 1.0},
            records,
            edges,
            scope=scope,
            valid_at=_T0 + timedelta(hours=1),
            known_at=_T0 + timedelta(hours=1),
            limit=10,
        )
        hit_map = {h.memory_id: h for h in hits}
        assert "bridge_doc" in hit_map
        assert "target_doc" in hit_map
        assert "noise_doc" not in hit_map
        assert hit_map["bridge_doc"].hop_distance == 1
        assert hit_map["target_doc"].hop_distance == 2
        assert hit_map["target_doc"].evidence_path == (
            "seed_doc",
            "bridge_doc",
            "target_doc",
        )

    def test_parameter_validation(self) -> None:
        with pytest.raises(ValueError):
            infer_associative_edges([], synonymy_threshold=0.95, duplicate_ceiling=0.90)
        with pytest.raises(ValueError):
            infer_associative_edges([], max_edges_per_node=0)
        with pytest.raises(ValueError):
            infer_associative_edges([], min_shared_entities=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            infer_associative_edges([], max_entity_df=0)
        with pytest.raises(ValueError):
            infer_associative_edges([], max_hdv_candidates=0)

    def test_bounded_hub_df_and_hdv_prefilter_scale_cleanly(self) -> None:
        scope = _scope()
        # Hub entity `CommonHub` appears in all 12 records (> max_entity_df=5)
        # and must be skipped, while rare entity `UniqueBridge` in only 2 records
        # still produces a co_entity edge cleanly.
        records = [
            _rec(
                f"doc-{i:03d}",
                f"CommonHub note number {i} topic_{i} detail",
                scope=scope,
                valid_from=_T0,
            )
            for i in range(10)
        ]
        records.append(
            _rec(
                "rare-a",
                "CommonHub mentions UniqueBridge alpha",
                scope=scope,
                valid_from=_T0,
            )
        )
        records.append(
            _rec(
                "rare-b",
                "CommonHub mentions UniqueBridge beta",
                scope=scope,
                valid_from=_T0,
            )
        )

        edges = infer_associative_edges(
            records,
            max_entity_df=5,
            max_hdv_candidates=6,
        )
        co_pairs = {
            (e.source_id, e.target_id) for e in edges if e.relation_type == "co_entity"
        }
        assert ("rare-a", "rare-b") in co_pairs
        assert not any(src.startswith("doc-") for src, _ in co_pairs)

    def test_max_entity_df_ratio_scales_with_corpus_and_extracts_unicode_entities(
        self,
    ) -> None:
        scope = _scope()
        # Corpus of 20 docs where `SharedCluster` appears in 3 docs (df=3).
        # With max_entity_df=2 and max_entity_df_ratio=0.15, effective_max_df = max(2, int(20*0.15)) = 3,
        # so SharedCluster builds edges instead of collapsing.
        records = [
            _rec(
                f"bg-{i:02d}",
                f"background entry {i} topic_{i}",
                scope=scope,
                valid_from=_T0,
            )
            for i in range(17)
        ]
        for idx in range(3):
            records.append(
                _rec(
                    f"cluster-{idx}",
                    f"Service notes for SharedCluster replica {idx}",
                    scope=scope,
                    valid_from=_T0,
                )
            )
        edges = infer_associative_edges(
            records, max_entity_df=2, max_entity_df_ratio=0.15
        )
        cluster_edges = [
            e
            for e in edges
            if e.relation_type == "co_entity" and e.source_id.startswith("cluster-")
        ]
        assert len(cluster_edges) >= 2

        # Unicode entity extraction: Swedish (ÅÄÖåäö), Cyrillic, and CJK.
        se_a = _rec(
            "se-a",
            "Vi driftsätter Projekt Öresund i Göteborg med årlig_rapport.",
            scope=scope,
            valid_from=_T0,
        )
        se_b = _rec(
            "se-b",
            "Teamet i Göteborg granskar årlig_rapport inför lansering.",
            scope=scope,
            valid_from=_T0,
        )
        ru_a = _rec(
            "ru-a",
            "Новый релиз Проект Альфа развернут в Москва.",
            scope=scope,
            valid_from=_T0,
        )
        ru_b = _rec(
            "ru-b",
            "Команда в Москва мониторит Проект Альфа.",
            scope=scope,
            valid_from=_T0,
        )
        cjk_a = _rec(
            "cjk-a",
            "東京データベース の設定を更新しました。",
            scope=scope,
            valid_from=_T0,
        )
        cjk_b = _rec(
            "cjk-b",
            "東京データベース のバックアップ確認済み。",
            scope=scope,
            valid_from=_T0,
        )

        assert "göteborg" in extract_entities(se_a.content)
        assert "årlig_rapport" in extract_entities(se_a.content)
        assert "проект альфа" in extract_entities(ru_a.content)
        assert "москва" in extract_entities(ru_a.content)
        assert "東京データベース" in extract_entities(cjk_a.content)

        uni_edges = infer_associative_edges([se_a, se_b, ru_a, ru_b, cjk_a, cjk_b])
        uni_pairs = {
            (e.source_id, e.target_id)
            for e in uni_edges
            if e.relation_type == "co_entity"
        }
        assert ("se-a", "se-b") in uni_pairs
        assert ("ru-a", "ru-b") in uni_pairs
        assert ("cjk-a", "cjk-b") in uni_pairs

        with pytest.raises(ValueError, match="max_entity_df_ratio"):
            infer_associative_edges([], max_entity_df_ratio=1.5)

    def test_edges_do_not_collapse_at_multi_thousand_record_corpus(self) -> None:
        # Regression test (P3-4): with a fixed df cap, hub entities shared by a
        # large fraction of a 2k+ corpus were all dropped and the associative
        # graph collapsed to 0 edges. The df cap now scales with corpus size.
        scope = _scope()
        topics = ["TopicAlpha", "TopicBeta", "TopicGamma", "TopicDelta", "TopicEpsilon"]
        filler = [
            "quixotic",
            "bramble",
            "cinder",
            "drift",
            "ember",
            "fathom",
            "glint",
            "harbor",
            "isotope",
            "jasper",
            "kestrel",
            "lumen",
        ]
        n = 2000
        records = [
            _rec(
                f"m-{i:05d}",
                f"Project MnemoCore note {i} "
                f"{' '.join(filler[(i * 7 + j * 3) % len(filler)] for j in range(4))} "
                f"refers to {topics[i % len(topics)]} "
                f"in src/mnemocore/hybrid/retrieval.py.",
                scope=scope,
                valid_from=_T0,
            )
            for i in range(n)
        ]

        edges = infer_associative_edges(records)
        co_edges = [e for e in edges if e.relation_type == "co_entity"]

        # The graph must not collapse: topic entities (df = n/5 = 400) stay
        # below the scaled cap ceil(2000 * 0.5) = 1000 and keep producing edges.
        assert len(edges) > 0
        assert len(co_edges) > 0
        # Corpus-wide hubs (df = n) are still filtered out: no edge may be
        # justified solely by the shared repo path or project name.
        hub_only = {(e.source_id, e.target_id) for e in co_edges if e.confidence >= 0.9}
        assert not hub_only


class TestSnakeCaseRegexIsLinear:
    """Regression: the snake_case pattern used to backtrack quadratically."""

    _LEGACY_SNAKE = r"\b[^\W\d_][\w]*(?:_[^\W_]+)+\b"

    def test_adversarial_underscore_run_is_fast(self) -> None:
        import time

        from mnemocore.hybrid.graph_builder import _SNAKE_CASE_RE
        from mnemocore.hybrid.planner import _TECH_IDENT_RE

        payload = "a" + "_a" * 20_000 + "_"
        for pattern in (_SNAKE_CASE_RE, _TECH_IDENT_RE):
            started = time.perf_counter()
            list(pattern.finditer(payload))
            assert time.perf_counter() - started < 0.5

        started = time.perf_counter()
        extract_entities(payload)
        assert time.perf_counter() - started < 1.0

    @pytest.mark.parametrize(
        "text",
        [
            "use snake_case and foo__bar or a_b_c here",
            "x_1 _private trailing_ mid_dle_ Ünï_cödé 9_lives",
            "a__b___c d_e-f g_h.i j_ k__ __l",
            "mixed CamelCase_snake and kebab-case_tail",
        ],
    )
    def test_matches_identical_to_legacy_pattern(self, text: str) -> None:
        import re

        from mnemocore.hybrid.graph_builder import _SNAKE_CASE_RE

        legacy = re.compile(self._LEGACY_SNAKE, re.UNICODE)
        assert [m.span() for m in _SNAKE_CASE_RE.finditer(text)] == [
            m.span() for m in legacy.finditer(text)
        ]


class TestHybridQueryLengthCap:
    def test_plan_retrieval_rejects_oversized_query(self) -> None:
        from mnemocore.hybrid.contracts import MAX_QUERY_LENGTH
        from mnemocore.hybrid.planner import plan_retrieval

        with pytest.raises(ValueError, match="at most"):
            plan_retrieval("a" * (MAX_QUERY_LENGTH + 1))

    def test_retrieval_request_rejects_oversized_query(self) -> None:
        from mnemocore.hybrid import RetrievalRequest
        from mnemocore.hybrid.contracts import MAX_QUERY_LENGTH

        with pytest.raises(ValueError, match="at most"):
            RetrievalRequest(scope=_scope(), query="a" * (MAX_QUERY_LENGTH + 1))
        RetrievalRequest(scope=_scope(), query="a" * MAX_QUERY_LENGTH)


def test_metadata_only_session_id_does_not_pin_the_graph_dirty_forever() -> None:
    """A session id stored in metadata must not disable the incremental fast path.

    Regression: the dirty check compared the node's stored ``session_id`` (which
    is derived from ``scope.session_id`` *or* ``metadata['session_id']``) with
    ``record.scope.session_id``, so a metadata-only session id made every record
    permanently dirty: one write re-extracted entities and rebuilt edges for the
    whole scope.
    """
    from mnemocore.hybrid import graph_builder

    scope = _scope()
    records = [
        MemoryRecord(
            f"m-{index}",
            scope,
            MemoryKind.FACT,
            f"record {index} mentions module{index} and service{index}",
            metadata={"session_id": "sess-1"},
            observed_at=_T0,
            created_at=_T0,
            updated_at=_T0,
        )
        for index in range(6)
    ]

    calls = 0
    original = graph_builder.extract_entities

    def counted(text: str):
        nonlocal calls
        calls += 1
        return original(text)

    graph_builder.extract_entities = counted
    try:
        index = graph_builder.ScopedGraphIndex(scope)
        index.sync_records(records)
        first_pass = calls
        assert first_pass == len(records)

        # Nothing changed: no record may be re-extracted.
        index.sync_records(records)
        assert calls == first_pass
    finally:
        graph_builder.extract_entities = original


def test_unchanged_records_with_metadata_session_are_not_reextracted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session id carried in metadata must not mark the node dirty on every sync."""
    from datetime import datetime, timezone

    from mnemocore.agent_memory.models import MemoryKind, MemoryRecord, MemoryScope
    from mnemocore.hybrid import graph_builder as gb

    scope = MemoryScope(user_id="u", agent_id="a")
    stamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    records = [
        MemoryRecord(
            id=f"m{i}",
            scope=scope,
            kind=MemoryKind.FACT,
            content=f"Alice Smith visited Berlin on trip {i}",
            metadata={"session_id": "imported-session"},
            updated_at=stamp,
        )
        for i in range(3)
    ]
    index = gb.ScopedGraphIndex(scope)
    index.sync_records(records)

    calls = 0
    real_extract = gb.extract_entities

    def counting_extract(text: str) -> tuple[str, ...]:
        nonlocal calls
        calls += 1
        return real_extract(text)

    monkeypatch.setattr(gb, "extract_entities", counting_extract)
    index.sync_records(records)
    assert calls == 0
