from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    MemoryKind,
    MemoryRecord,
    MemoryRelation,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
)
from mnemocore.hybrid.associative import (
    AssociativeHit,
    RelationEdge,
    bitemporal_ppr,
)


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, tzinfo=timezone.utc)


def _scope(user_id: str = "alice") -> MemoryScope:
    return MemoryScope(tenant_id="acme", user_id=user_id, agent_id="assistant")


def _record(
    memory_id: str,
    content: str,
    *,
    scope: MemoryScope | None = None,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    valid_from: datetime | None = None,
    valid_to: datetime | None = None,
    created_at: datetime | None = None,
    superseded_at: datetime | None = None,
    previous_valid_to: datetime | None = None,
) -> MemoryRecord:
    ts = _utc(2026, 1, 1) if created_at is None else created_at
    vf = ts if valid_from is None else valid_from
    return MemoryRecord(
        id=memory_id,
        scope=_scope() if scope is None else scope,
        content=content,
        kind=MemoryKind.FACT,
        status=status,
        created_at=ts,
        updated_at=superseded_at or ts,
        superseded_at=superseded_at,
        previous_valid_to=previous_valid_to,
        valid_from=vf,
        valid_to=valid_to,
    )


def test_bitemporal_ppr_discovers_2hop_and_3hop_evidence_paths() -> None:
    scope = _scope()
    records = [
        _record("inc", "Incident INC-42 triggered high 502 error rate."),
        _record("svc", "Beacon API gateway serves checkout traffic."),
        _record("owner", "Alice leads Beacon gateway reliability."),
        _record("team", "Platform Networking team holds Beacon on-call rotation."),
    ]
    edges = [
        RelationEdge("inc", "svc", "affects", confidence=0.95),
        RelationEdge("svc", "owner", "owned_by", confidence=0.90),
        RelationEdge("owner", "team", "member_of", confidence=0.85),
    ]

    hits = bitemporal_ppr(
        {"inc": 1.0},
        records,
        edges,
        scope=scope,
        valid_at=_utc(2026, 6, 1),
        known_at=_utc(2026, 6, 1),
        limit=10,
    )
    by_id = {hit.memory_id: hit for hit in hits}

    assert set(by_id) == {"inc", "svc", "owner", "team"}
    assert math.isclose(sum(h.ppr_score for h in hits), 1.0, rel_tol=1e-9, abs_tol=1e-9)

    assert by_id["inc"].hop_distance == 0
    assert by_id["inc"].evidence_path == ("inc",)
    assert by_id["inc"].edge_types == ()

    assert by_id["svc"].hop_distance == 1
    assert by_id["svc"].evidence_path == ("inc", "svc")
    assert by_id["svc"].edge_types == ("affects",)

    assert by_id["owner"].hop_distance == 2
    assert by_id["owner"].evidence_path == ("inc", "svc", "owner")
    assert by_id["owner"].edge_types == ("affects", "owned_by")

    assert by_id["team"].hop_distance == 3
    assert by_id["team"].evidence_path == ("inc", "svc", "owner", "team")
    assert by_id["team"].edge_types == ("affects", "owned_by", "member_of")

    # Non-seed view returns only associative discoveries
    discovered = bitemporal_ppr(
        {"inc": 1.0},
        records,
        edges,
        scope=scope,
        valid_at=_utc(2026, 6, 1),
        known_at=_utc(2026, 6, 1),
        include_seeds=False,
    )
    assert all(isinstance(h, AssociativeHit) for h in discovered)
    assert "inc" not in {h.memory_id for h in discovered}
    assert {h.memory_id for h in discovered} == {"svc", "owner", "team"}


def test_bitemporal_ppr_retroactive_ownership_correction_time_travel() -> None:
    scope = _scope()
    jan1 = _utc(2026, 1, 1)
    feb1 = _utc(2026, 2, 1)
    feb15 = _utc(2026, 2, 15)
    feb20 = _utc(2026, 2, 20)
    mar1 = _utc(2026, 3, 1)
    mar5 = _utc(2026, 3, 5)

    # Retroactive bitemporal scenario:
    # - Initially on Jan 1, Alice is believed to own svc during [Jan 1, Mar 1).
    # - On Mar 1, a retroactive correction records that Alice's ownership ended
    #   on Feb 1 (node valid_to=Feb 1), and Bob actually owned svc from Feb 1.
    # For valid_at=Feb 15:
    # - At known_at=Feb 20 (before correction known), Alice is returned, Bob is not.
    # - At known_at=Mar 5 (after correction known), Bob is returned, Alice's Feb-closed
    #   interval [Jan 1, Feb 1) does not cover Feb 15.
    records = [
        _record("inc", "Incident INC-77 hit billing service.", created_at=jan1),
        _record("svc", "Billing service handles invoices.", created_at=jan1),
        _record(
            "owner_alice_old",
            "Alice owned billing service.",
            status=MemoryStatus.SUPERSEDED,
            valid_from=jan1,
            valid_to=feb1,
            superseded_at=mar1,
            previous_valid_to=mar1,
            created_at=jan1,
        ),
        _record(
            "owner_bob",
            "Bob owns billing service since February 1.",
            valid_from=feb1,
            created_at=mar1,
        ),
    ]
    edges = [
        RelationEdge("inc", "svc", "affects", valid_from=jan1, created_at=jan1),
        # Historical belief active at known_at=Feb 20 (if Alice had remained valid until Mar 1)
        RelationEdge(
            "svc",
            "owner_alice_old",
            "owned_by",
            valid_from=jan1,
            valid_to=mar1,
            created_at=jan1,
        ),
        # Retroactive ownership link known starting Mar 1
        RelationEdge(
            "svc",
            "owner_bob",
            "owned_by",
            valid_from=feb1,
            created_at=mar1,
        ),
    ]

    # At valid_at=Jan 15, known_at=Feb 20: Alice's record valid [Jan 1, Feb 1) is active, Bob unknown
    jan_known_feb = bitemporal_ppr(
        {"inc": 1.0},
        records,
        edges,
        scope=scope,
        valid_at=_utc(2026, 1, 15),
        known_at=feb20,
        include_seeds=False,
    )
    assert [h.memory_id for h in jan_known_feb] == ["svc", "owner_alice_old"]

    # At valid_at=Feb 15, known_at=Feb 20: Bob is not yet known (created_at=Mar 1 > Feb 20)
    feb_known_feb = bitemporal_ppr(
        {"inc": 1.0},
        records,
        edges,
        scope=scope,
        valid_at=feb15,
        known_at=feb20,
        include_seeds=False,
    )
    assert [h.memory_id for h in feb_known_feb] == ["svc", "owner_alice_old"]

    # At valid_at=Feb 15, known_at=Mar 5: Bob is now known and owns svc on Feb 15
    feb_known_mar = bitemporal_ppr(
        {"inc": 1.0},
        records,
        edges,
        scope=scope,
        valid_at=feb15,
        known_at=mar5,
        include_seeds=False,
    )
    ids_mar = [h.memory_id for h in feb_known_mar]
    assert "owner_bob" in ids_mar
    assert "owner_alice_old" not in ids_mar

    # Half-open boundary check on edge [valid_from, valid_to):
    # valid_at == valid_from (feb1) is included; valid_at == valid_to (mar1) is excluded.
    boundary_edge = [
        RelationEdge("inc", "svc", "affects", valid_from=feb1, valid_to=mar1),
    ]
    at_start = bitemporal_ppr(
        {"inc": 1.0},
        [_record("inc", "i", created_at=jan1), _record("svc", "s", created_at=jan1)],
        boundary_edge,
        scope=scope,
        valid_at=feb1,
        known_at=mar5,
        include_seeds=False,
    )
    at_end = bitemporal_ppr(
        {"inc": 1.0},
        [_record("inc", "i", created_at=jan1), _record("svc", "s", created_at=jan1)],
        boundary_edge,
        scope=scope,
        valid_at=mar1,
        known_at=mar5,
        include_seeds=False,
    )
    assert [h.memory_id for h in at_start] == ["svc"]
    assert at_end == []


@pytest.mark.parametrize("end", [None, "2024-03-01T00:00:00Z"])
def test_ppr_sqlite_prior_validity(tmp_path: Path, end: str | None) -> None:
    scope = _scope()
    with SyncAgentMemory.open(tmp_path / "history.db", scope=scope) as memory:
        alice = memory.remember(
            "Alice owns billing",
            kind=MemoryKind.FACT,
            valid_from="2024-01-01T00:00:00Z",
            valid_to=end,
        )
        bob = memory.supersede(
            alice.id, "Bob owns billing", effective_at="2024-02-01T00:00:00Z"
        )
        old = memory.get(alice.id)
        listed = memory.list(status=MemoryStatus.SUPERSEDED)

    def owners(record: MemoryRecord, valid: datetime, known: datetime) -> list[str]:
        hits = bitemporal_ppr(
            {alice.id: 1.0, bob.id: 1.0},
            [record, bob],
            [],
            scope=scope,
            valid_at=valid,
            known_at=known,
        )
        return [hit.memory_id for hit in hits]

    for record in (old, listed[0]):
        assert owners(record, _utc(2024, 2, 1), alice.created_at) == [alice.id]
        assert owners(record, _utc(2024, 2, 1), bob.created_at) == [bob.id]
        assert owners(record, _utc(2024, 3, 1), alice.created_at) == (
            [] if end else [alice.id]
        )
        assert owners(record, _utc(2023, 12, 31), alice.created_at) == []


def test_bitemporal_ppr_missing_second_link_and_negative_relations_excluded() -> None:
    scope = _scope()
    records = [
        _record("inc", "Incident INC-99 latency spike."),
        _record("svc", "Harbor DB service."),
        _record("owner_missing_link", "Unlinked owner record."),
        _record("old_superseded", "Superseded claim about service."),
        _record("contradicted_claim", "Contradicted claim about service."),
    ]
    edges = [
        RelationEdge("inc", "svc", "affects", confidence=1.0),
        # No positive link from svc -> owner_missing_link!
        # Only negative/invalidation edges that MUST NOT give positive support:
        RelationEdge("svc", "old_superseded", "supersedes", confidence=1.0),
        RelationEdge("svc", "contradicted_claim", "Contradicts", confidence=1.0),
    ]

    hits = bitemporal_ppr(
        {"inc": 1.0},
        records,
        edges,
        scope=scope,
        valid_at=_utc(2026, 6, 1),
        known_at=_utc(2026, 6, 1),
        include_seeds=False,
    )
    assert [h.memory_id for h in hits] == ["svc"]


def test_bitemporal_ppr_dangling_nodes_conserve_probability_mass() -> None:
    scope = _scope()
    records = [
        _record("seed_a", "Seed A"),
        _record("seed_b", "Seed B"),
        _record("mid", "Middle node"),
        _record("dangling_sink", "Dangling sink with no outgoing edges"),
        _record("isolated", "Disconnected node"),
    ]
    edges = [
        RelationEdge("seed_a", "mid", "links_to", confidence=0.8),
        RelationEdge("mid", "dangling_sink", "terminates_at", confidence=1.0),
        RelationEdge("seed_b", "dangling_sink", "points_to", confidence=0.5),
    ]

    # Directed propagation makes dangling_sink a true sink with zero out-degree.
    hits = bitemporal_ppr(
        {"seed_a": 0.7, "seed_b": 0.3},
        records,
        edges,
        scope=scope,
        valid_at=_utc(2026, 6, 1),
        known_at=_utc(2026, 6, 1),
        bidirectional=False,
        limit=20,
    )
    hit_ids = {h.memory_id for h in hits}
    assert hit_ids == {"seed_a", "seed_b", "mid", "dangling_sink"}
    assert "isolated" not in hit_ids
    assert math.isclose(sum(h.ppr_score for h in hits), 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_bitemporal_ppr_enforces_exact_scope_isolation_and_memory_relation() -> None:
    local_scope = _scope("alice")
    foreign_scope = _scope("bob")
    t0 = _utc(2026, 1, 1)

    records = [
        _record("local_inc", "Local incident", scope=local_scope, created_at=t0),
        _record("local_svc", "Local service", scope=local_scope, created_at=t0),
        _record(
            "foreign_owner", "Foreign secret owner", scope=foreign_scope, created_at=t0
        ),
    ]
    edges = [
        MemoryRelation(
            id="rel-1",
            scope=local_scope,
            source_id="local_inc",
            target_id="local_svc",
            relation_type="affects",
            valid_from=t0,
            valid_to=None,
            confidence=0.9,
            event_id="evt-1",
            created_at=t0,
        ),
        RelationEdge(
            "local_svc",
            "foreign_owner",
            "owned_by",
            confidence=1.0,
            scope_key=foreign_scope.scope_key,
        ),
        # Even an unscoped edge cannot cross into a foreign-scope node!
        RelationEdge("local_svc", "foreign_owner", "leaks_to", confidence=1.0),
    ]

    hits = bitemporal_ppr(
        {"local_inc": 1.0},
        records,
        edges,
        scope=local_scope,
        valid_at=_utc(2026, 6, 1),
        known_at=_utc(2026, 6, 1),
    )
    assert {h.memory_id for h in hits} == {"local_inc", "local_svc"}

    # Querying with a seed belonging only to foreign_scope returns empty
    no_hits = bitemporal_ppr(
        {"foreign_owner": 1.0},
        records,
        edges,
        scope=local_scope,
        valid_at=_utc(2026, 6, 1),
        known_at=_utc(2026, 6, 1),
    )
    assert no_hits == []


def test_bitemporal_ppr_and_relation_edge_validation() -> None:
    with pytest.raises(ValueError, match="confidence"):
        RelationEdge("a", "b", "rel", confidence=1.5)
    with pytest.raises(ValueError, match="valid_to"):
        RelationEdge(
            "a", "b", "rel", valid_from=_utc(2026, 2, 1), valid_to=_utc(2026, 1, 1)
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        RelationEdge("a", "b", "rel", valid_from=datetime(2026, 1, 1))

    scope = _scope()
    with pytest.raises(ValueError, match="damping"):
        bitemporal_ppr({"a": 1.0}, [], [], scope=scope, damping=1.0)
    with pytest.raises(ValueError, match="max_iter"):
        bitemporal_ppr({"a": 1.0}, [], [], scope=scope, max_iter=0)
    with pytest.raises(ValueError, match="limit"):
        bitemporal_ppr({"a": 1.0}, [], [], scope=scope, limit=0)
    with pytest.raises(ValueError, match="seed_scores"):
        bitemporal_ppr({"a": -0.5}, [_record("a", "A")], [], scope=scope)


def test_bitemporal_ppr_superseded_history_depends_on_effective_known_at() -> None:
    scope = _scope()
    jan1 = _utc(2026, 1, 1)
    jan15 = _utc(2026, 1, 15)
    feb1 = _utc(2026, 2, 1)
    mar1 = _utc(2026, 3, 1)

    old_superseded = _record(
        "old_owner",
        "Alice owned billing in January.",
        status=MemoryStatus.SUPERSEDED,
        valid_from=jan1,
        valid_to=feb1,
        superseded_at=mar1,
        previous_valid_to=None,
        created_at=jan1,
    )
    # Historical valid_at=jan15 must behave identically whether known_at is omitted
    # (defaulting to current UTC time >= mar1) or explicitly passed as current UTC time.
    hits_omitted = bitemporal_ppr(
        {"old_owner": 1.0},
        [old_superseded],
        [],
        scope=scope,
        valid_at=jan15,
    )
    hits_explicit = bitemporal_ppr(
        {"old_owner": 1.0},
        [old_superseded],
        [],
        scope=scope,
        valid_at=jan15,
        known_at=_utc(2026, 12, 14),
    )
    assert [h.memory_id for h in hits_omitted] == ["old_owner"]
    assert [h.memory_id for h in hits_explicit] == ["old_owner"]

    # At present valid_at (after valid_to=feb1), the superseded record is excluded
    # whether known_at is omitted or explicitly passed.
    assert (
        bitemporal_ppr(
            {"old_owner": 1.0},
            [old_superseded],
            [],
            scope=scope,
            valid_at=_utc(2026, 6, 1),
        )
        == []
    )
