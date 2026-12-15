"""Tests for zero-LLM write-time contradiction detection and opt-in auto-supersession."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

import mnemocore
import mnemocore.agent_memory as agent_memory_pkg
import mnemocore.experimental as mnemocore_experimental
from mnemocore.agent_memory import (
    AdmissionConfig,
    AgentMemory,
    ContradictionCandidate,
    ContradictionConfig,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    MemoryWrite,
    ScopeError,
    admit_or_skip,
    detect_contradictions,
    find_contradictions,
)


def _scope(user_id: str = "c-user") -> MemoryScope:
    return MemoryScope(tenant_id="acme", user_id=user_id, agent_id="ops")


def _rec(
    memory_id: str,
    content: str,
    *,
    kind: MemoryKind = MemoryKind.FACT,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    scope: MemoryScope | None = None,
) -> MemoryRecord:
    ts = datetime(2026, 6, 1, tzinfo=timezone.utc)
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


def test_find_contradictions_signals_and_false_positive_guards() -> None:
    # 1. Singular attribute slot conflicts
    r_reg = _rec("m-reg", "AtlasService primary region is us-east-1.")
    c_reg = find_contradictions("AtlasService primary region is eu-central-1.", [r_reg])
    assert len(c_reg) == 1
    assert c_reg[0].memory_id == "m-reg"
    assert c_reg[0].reason == "singular_slot_conflict"
    assert c_reg[0].matched_slot == "region"
    # Content-free reason tag: never leaks stored memory text.
    assert "us-east-1" not in c_reg[0].reason

    # 2. Transition update phrasing
    r_db = _rec("m-db", "BillingService backend uses MySQL 8.0.")
    c_db = find_contradictions(
        "BillingService migrated from MySQL to PostgreSQL.", [r_db]
    )
    assert len(c_db) == 1
    assert c_db[0].reason == "transition_update"

    # 3. Polarity inversion
    r_pol = _rec(
        "m-pol",
        "CanaryDeploy always enables strict TLS pinning.",
        kind=MemoryKind.DECISION,
    )
    c_pol = find_contradictions(
        "CanaryDeploy never enables strict TLS pinning.",
        [r_pol],
        kind=MemoryKind.DECISION,
    )
    assert len(c_pol) == 1
    assert c_pol[0].reason == "polarity_inversion"

    # 4. Non-contradicting additive multi-valued facts MUST NOT trigger!
    r_lang = _rec("m-lang", "Alice speaks French fluently.")
    assert find_contradictions("Alice speaks Spanish fluently.", [r_lang]) == ()

    r_svc = _rec("m-svc", "ServiceAlpha uses Redis for session caching.")
    assert (
        find_contradictions("ServiceAlpha uses Kafka for audit streaming.", [r_svc])
        == ()
    )

    # 5. Non-stateful kinds (OBSERVATION / EPISODE / SUMMARY) are ignored.
    r_obs = _rec(
        "m-obs",
        "AtlasService primary region is us-east-1.",
        kind=MemoryKind.OBSERVATION,
    )
    assert (
        find_contradictions(
            "AtlasService primary region is eu-central-1.",
            [r_obs],
            kind=MemoryKind.OBSERVATION,
        )
        == ()
    )

    # 6. Adversarial ReDoS check (< 50 ms).
    t0 = time.perf_counter()
    _ = find_contradictions("primary " + " " * 5000 + "region is us-east-1", [r_reg])
    assert (time.perf_counter() - t0) * 1000.0 < 50.0


@pytest.mark.asyncio
async def test_detect_contradictions_and_auto_supersede_across_500_records(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "conflicts.db"
    scope = _scope("u1")
    foreign_scope = _scope("u2")

    async with await AgentMemory.open(db_path, scope=scope) as mem:
        old_fact = await mem.remember(
            "ZephyrProxy primary region is us-west-2.",
            kind=MemoryKind.FACT,
            valid_from="2026-01-01T00:00:00Z",
        )
        # Seed 300 intervening distractors (> dedup_candidate_limit=200)
        await mem.remember_many(
            tuple(
                MemoryWrite(
                    f"Routine log entry {i} for background worker.",
                    MemoryKind.OBSERVATION,
                    0.9,
                )
                for i in range(300)
            )
        )

        # Polarity flip with high lexical overlap must NOT be blocked as near_duplicate!
        old_pol = await mem.remember(
            "CanaryDeploy always enables strict TLS pinning.",
            kind=MemoryKind.FACT,
        )

        cfg = AdmissionConfig(
            detect_contradictions=True,
            auto_supersede=True,
            contradiction_candidate_limit=32,
        )
        res_reg = await admit_or_skip(
            mem,
            scope,
            "ZephyrProxy primary region is eu-north-1.",
            kind=MemoryKind.FACT,
            valid_from="2026-06-01T00:00:00Z",
            config=cfg,
        )
        assert res_reg.admitted is True
        assert res_reg.decision.reason == "admitted_superseded"
        assert res_reg.decision.superseded_ids == (old_fact.id,)
        assert res_reg.record is not None
        assert (
            await mem.get(old_fact.id, include_forgotten=False)
        ).status is MemoryStatus.SUPERSEDED

        res_pol = await admit_or_skip(
            mem,
            scope,
            "CanaryDeploy never enables strict TLS pinning.",
            kind=MemoryKind.FACT,
            config=cfg,
        )
        assert res_pol.admitted is True
        assert res_pol.decision.superseded_ids == (old_pol.id,)

        # Exact-scope enforcement on detect_contradictions
        with pytest.raises(ScopeError):
            await detect_contradictions(
                mem, foreign_scope, "ZephyrProxy primary region is ap-south-1."
            )


def test_contradiction_long_sentence_and_identifier_boundary_fixes() -> None:
    # 1. Long sentence single-value update (~18+ words, Jaccard > 0.90) must STILL detect conflict!
    long_old = _rec(
        "m-long",
        "Production Kubernetes ingress controller cluster alpha-9 currently enforces "
        "default backend connection timeout 30s across external gateway routes.",
    )
    long_new = (
        "Production Kubernetes ingress controller cluster alpha-9 currently enforces "
        "default backend connection timeout 60s across external gateway routes."
    )
    found_long = find_contradictions(long_new, [long_old])
    assert len(found_long) == 1
    assert found_long[0].reason == "singular_slot_conflict"
    assert found_long[0].matched_slot == "timeout"

    # 2. Identifier-boundary transition check: "v1" must NOT match "v10"
    r_v10 = _rec("m-v10", "BillingService runs schema v10 in production.")
    assert find_contradictions("BillingService upgraded from v1 to v2.", [r_v10]) == ()


@pytest.mark.asyncio
async def test_admit_or_skip_override_dup_preserves_admitted_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mnemocore.agent_memory.admission as admission_mod

    db_path = tmp_path / "dup_override.db"
    scope = _scope("dup-ov")
    async with await AgentMemory.open(db_path, scope=scope) as mem:
        old_rec = await mem.remember(
            "CanaryDeploy always enables strict TLS pinning.", kind=MemoryKind.FACT
        )

        # Force detect_contradictions to return empty so dup_rec override path is tested alone.
        async def _empty_detect(*args, **kwargs):
            return ()

        monkeypatch.setattr(admission_mod, "detect_contradictions", _empty_detect)
        cfg = AdmissionConfig(
            dedup_threshold=0.75,
            detect_contradictions=True,
            auto_supersede=False,
        )
        res = await admit_or_skip(
            mem,
            scope,
            "CanaryDeploy never enables strict TLS pinning.",
            kind=MemoryKind.FACT,
            config=cfg,
        )
        assert res.admitted is True
        assert res.record is not None
        assert res.decision.reason == "admitted_with_contradictions"
        assert old_rec.id in res.decision.contradiction_ids


def test_conflict_exports_are_experimental_and_consistent() -> None:
    for name, target in (
        ("ContradictionCandidate", ContradictionCandidate),
        ("ContradictionConfig", ContradictionConfig),
        ("detect_contradictions", detect_contradictions),
        ("find_contradictions", find_contradictions),
    ):
        assert name not in mnemocore.__all__
        assert getattr(mnemocore_experimental, name) is target
        with pytest.warns(DeprecationWarning, match="mnemocore.experimental"):
            assert getattr(mnemocore, name) is target
    assert agent_memory_pkg.find_contradictions is find_contradictions


def test_entity_regex_redos_is_linear() -> None:
    from mnemocore.agent_memory.conflicts import _ENTITY_LIKE_RE

    adversarial = "A" * 1000 + "_"
    t0 = time.perf_counter()
    _ = _ENTITY_LIKE_RE.findall(adversarial)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0

    rec = _rec("m-redos", "AtlasService primary region is us-east-1.")
    t1 = time.perf_counter()
    _ = find_contradictions(adversarial + " primary region is eu-west-1.", [rec])
    assert (time.perf_counter() - t1) * 1000.0 < 50.0


def test_multi_entity_slot_and_transition_and_polarity_false_positive_guards() -> None:
    from mnemocore.agent_memory.conflicts import _polarity

    # H2: Distinct services with identical slot boilerplate ("primary database") must NOT collide.
    r_billing_db = _rec("m-bill-db", "BillingService primary database is postgres.")
    assert (
        find_contradictions(
            "AuthService primary database is mysql.",
            [r_billing_db],
        )
        == ()
    )
    # Even with additional shared context tokens, distinct subject entities must not collide.
    r_billing_prod = _rec(
        "m-bill-prod",
        "BillingService production cluster primary database is postgres.",
    )
    assert (
        find_contradictions(
            "AuthService production cluster primary database is mysql.",
            [r_billing_prod],
        )
        == ()
    )

    # H3: Transition values (old_val/new_val) must not count as shared subject entities.
    r_billing_pg = _rec("m-bill-pg", "BillingService runs PostgreSQL database.")
    assert (
        find_contradictions(
            "AuthService migrated from PostgreSQL to SQLite database.",
            [r_billing_pg],
        )
        == ()
    )

    # H3: Polarity inversion must not fire across distinct single-word proper subjects.
    r_alice_dark = _rec(
        "m-alice-dark",
        "Alice always prefers dark mode.",
        kind=MemoryKind.PREFERENCE,
    )
    assert (
        find_contradictions(
            "Bob never prefers dark mode.",
            [r_alice_dark],
            kind=MemoryKind.PREFERENCE,
        )
        == ()
    )
    r_alice_theme = _rec(
        "m-alice-theme",
        "Alice always prefers compact dark theme layout.",
        kind=MemoryKind.PREFERENCE,
    )
    assert (
        find_contradictions(
            "Bob never prefers compact dark theme layout.",
            [r_alice_theme],
            kind=MemoryKind.PREFERENCE,
        )
        == ()
    )
    # Same subject still detects polarity inversion.
    same_subject = find_contradictions(
        "Alice never prefers dark mode.",
        [r_alice_dark],
        kind=MemoryKind.PREFERENCE,
    )
    assert len(same_subject) == 1
    assert same_subject[0].reason == "polarity_inversion"

    # H3: Bare "on" / "off" must not trigger polarity; phrase markers still work.
    assert _polarity("ServiceAlpha runs on port 8080") == 0
    assert _polarity("FeatureFlag is turned on for production.") == 1
    assert _polarity("FeatureFlag is turned off for production.") == -1
    r_port = _rec("m-port", "ServiceAlpha runs on port 8080.")
    assert (
        find_contradictions(
            "ServiceAlpha avoids unencrypted traffic.",
            [r_port],
        )
        == ()
    )


def test_contradiction_and_admission_config_validation() -> None:
    from mnemocore.agent_memory.errors import ValidationError

    with pytest.raises(ValidationError, match="stateful_kinds"):
        ContradictionConfig(stateful_kinds=frozenset({"fact"}))  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="stateful_kinds"):
        ContradictionConfig(stateful_kinds=frozenset())

    with pytest.raises(ValidationError, match="detect_contradictions"):
        AdmissionConfig(detect_contradictions="yes")  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="auto_supersede"):
        AdmissionConfig(auto_supersede=1)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_admit_or_skip_preserves_valid_to_and_reports_supersede_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mnemocore.agent_memory.errors import MemoryConflictError

    db_path = tmp_path / "admit_edge.db"
    scope = _scope("edge")
    cfg = AdmissionConfig(detect_contradictions=True, auto_supersede=True)

    async with await AgentMemory.open(db_path, scope=scope) as mem:
        old_fact = await mem.remember(
            "AtlasService primary region is us-east-1.",
            kind=MemoryKind.FACT,
            valid_from="2026-01-01T00:00:00Z",
        )

        # When valid_to is provided, do NOT silently drop it via supersede().
        res_bounded = await admit_or_skip(
            mem,
            scope,
            "AtlasService primary region is eu-central-1.",
            kind=MemoryKind.FACT,
            valid_from="2026-06-01T00:00:00Z",
            valid_to="2026-12-31T00:00:00Z",
            config=cfg,
        )
        assert res_bounded.admitted is True
        assert res_bounded.decision.reason == "admitted_with_contradictions"
        assert old_fact.id in res_bounded.decision.contradiction_ids
        assert res_bounded.decision.superseded_ids == ()
        assert res_bounded.record is not None
        assert res_bounded.record.valid_to is not None
        assert (await mem.get(old_fact.id)).status is MemoryStatus.ACTIVE

        # When supersede() raises MemoryConflictError, report a distinct reason.
        async def _conflict_supersede(*args, **kwargs):
            raise MemoryConflictError("concurrent supersession")

        monkeypatch.setattr(mem, "supersede", _conflict_supersede)
        res_conflict = await admit_or_skip(
            mem,
            scope,
            "AtlasService primary region is ap-northeast-1.",
            kind=MemoryKind.FACT,
            valid_from="2026-07-01T00:00:00Z",
            config=cfg,
        )
        assert res_conflict.admitted is True
        assert res_conflict.decision.reason == "admitted_supersede_conflict"
        assert old_fact.id in res_conflict.decision.contradiction_ids
        assert res_conflict.decision.superseded_ids == ()
        assert res_conflict.record is not None
