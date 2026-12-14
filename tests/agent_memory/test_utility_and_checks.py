"""Tests for deterministic check receipts and the counterfactual utility ledger."""

from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from mnemocore.agent_memory.checks import (
    CheckVerdict,
    ReceiptError,
    verdict_from_checks,
    verdict_from_tests,
)
from mnemocore.agent_memory.errors import MemoryNotFoundError, ValidationError
from mnemocore.agent_memory.models import MemoryScope
from mnemocore.agent_memory.utility import (
    ONLINE_RANK_WEIGHT,
    POOL_K,
    OutcomeSource,
    PrunePolicy,
    UtilityLedger,
    UtilityStats,
)


def _scope(
    user: str = "u1", agent: str = "a1", project: str | None = "p1"
) -> MemoryScope:
    return MemoryScope(user_id=user, agent_id=agent, project_id=project)


def _memory_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", isolation_level=None)
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# ---------------------------------------------------------------------------
# Check receipt aggregation
# ---------------------------------------------------------------------------


def test_verdict_from_checks_happy_path_and_non_required_extra() -> None:
    checks = [
        {"check_id": "unit", "status": "passed", "test_count": 12, "exit_code": 0},
        {"check_id": "lint", "status": "passed", "exit_code": 0},
        {"check_id": "optional", "status": "failed", "exit_code": 1},
    ]
    assert verdict_from_checks(checks, required=["unit", "lint"]) is CheckVerdict.ALLOW


def test_verdict_from_checks_failed_blocks_and_missing_reviews() -> None:
    checks = [
        {"check_id": "unit", "status": "passed", "test_count": 5, "exit_code": 0},
        {"check_id": "typecheck", "status": "failed", "exit_code": 1},
    ]
    assert (
        verdict_from_checks(checks, required=["unit", "typecheck", "missing"])
        is CheckVerdict.BLOCK
    )
    assert (
        verdict_from_checks([checks[0]], required=["unit", "missing"])
        is CheckVerdict.REVIEW
    )


def test_verdict_from_checks_zero_tests_never_passes() -> None:
    checks = [
        {"check_id": "unit", "status": "passed", "test_count": 0, "exit_code": 0},
    ]
    assert verdict_from_checks(checks, required=["unit"]) is CheckVerdict.REVIEW


@pytest.mark.parametrize(
    "bad_checks,required",
    [
        ([{"check_id": "unit", "status": "passed", "test_count": -1}], ["unit"]),
        ([{"check_id": "unit", "status": "passed", "test_count": False}], ["unit"]),
        ([{"check_id": "unit", "status": "passed", "test_count": True}], ["unit"]),
        ([{"check_id": "unit", "status": "passed", "exit_code": False}], ["unit"]),
        ([{"check_id": "unit", "status": "passed", "exit_code": True}], ["unit"]),
        ([{"check_id": "unit", "status": "passed", "exit_code": 1}], ["unit"]),
        (
            [
                {"check_id": "unit", "status": "passed"},
                {"check_id": "unit", "status": "passed"},
            ],
            ["unit"],
        ),
        ([{"check_id": "", "status": "passed"}], ["unit"]),
        ([{"check_id": "unit", "status": "unknown"}], ["unit"]),
        ([{"check_id": "unit", "status": "passed"}], []),
        ([{"check_id": "unit", "status": "passed"}], ["   "]),
    ],
)
def test_verdict_from_checks_rejects_malformed_receipts(
    bad_checks: list[dict[str, object]],
    required: list[str],
) -> None:
    with pytest.raises(ReceiptError):
        verdict_from_checks(bad_checks, required=required)


def test_verdict_from_tests_honest_aggregation() -> None:
    assert verdict_from_tests(3, 0) is CheckVerdict.ALLOW
    assert verdict_from_tests(0, 0) is CheckVerdict.REVIEW
    assert verdict_from_tests(5, 1) is CheckVerdict.BLOCK
    assert verdict_from_tests(5, 0, errors=1) is CheckVerdict.BLOCK
    with pytest.raises(ReceiptError):
        verdict_from_tests(-1, 0)
    with pytest.raises(ReceiptError):
        verdict_from_tests(True, 0)


# ---------------------------------------------------------------------------
# Counterfactual utility ledger
# ---------------------------------------------------------------------------


def test_beta_posterior_and_online_zero_ranking_weight() -> None:
    assert ONLINE_RANK_WEIGHT == 0.0
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    # Uncredited memory starts at Beta(1, 1) prior = 0.5.
    assert ledger.stats(scope, "m1").score == pytest.approx(0.5)
    assert ledger.contextual_utility(scope, "m1").level == "prior"

    # 50 online outcomes across distinct tasks must NEVER alter score, hiding, or retirement.
    for i in range(50):
        credited = ledger.record_online(
            scope,
            f"online-task-{i}",
            ["m1"],
            CheckVerdict.BLOCK,
            model_id="model-a",
            agent_id="agent-a",
            situation_key="deploy",
        )
        assert credited == 1

    st = ledger.stats(scope, "m1")
    assert st.online_hurts == pytest.approx(50.0)
    assert st.score == pytest.approx(0.5)
    assert ledger.contextual_utility(
        scope, "m1", situation_key="deploy", model_id="model-a", agent_id="agent-a"
    ).score == pytest.approx(0.5)
    assert ledger.hidden_for(scope, "model-a", ["m1"]) == set()
    assert ledger.prune(scope) == {"retire": [], "dormant": []}

    # Verified counterfactual credit moves Beta posterior cleanly.
    ledger.record_outcome(scope, "m1", "cf-1", 3.0, source=OutcomeSource.COUNTERFACTUAL)
    assert ledger.stats(scope, "m1").score == pytest.approx((3.0 + 1.0) / (3.0 + 2.0))


def test_online_idempotency_per_scope_task_and_review_leaves_open() -> None:
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope_a = _scope(user="alice")
    scope_b = _scope(user="bob")

    # REVIEW settles nothing and leaves task open.
    assert ledger.record_online(scope_a, "t1", ["m1", "m2"], CheckVerdict.REVIEW) == 0
    assert ledger.stats(scope_a, "m1").online_helps == 0.0

    # First ALLOW settles the task once with 1/k weight.
    assert ledger.record_online(scope_a, "t1", ["m1", "m2"], CheckVerdict.ALLOW) == 2
    assert ledger.stats(scope_a, "m1").online_helps == pytest.approx(0.5)
    assert ledger.stats(scope_a, "m2").online_helps == pytest.approx(0.5)

    # Repeated calls (even with different verdict/memories) return original count and credit nothing.
    assert ledger.record_online(scope_a, "t1", ["m1"], CheckVerdict.BLOCK) == 2
    assert ledger.stats(scope_a, "m1").online_helps == pytest.approx(0.5)
    assert ledger.stats(scope_a, "m1").online_hurts == pytest.approx(0.0)

    # Same task_id in another scope settles independently.
    assert ledger.record_online(scope_b, "t1", ["m9"], CheckVerdict.BLOCK) == 1
    assert ledger.stats(scope_b, "m9").online_hurts == pytest.approx(1.0)
    assert ledger.stats(scope_a, "m9").online_hurts == pytest.approx(0.0)


def test_retirement_requires_two_distinct_harmful_tasks() -> None:
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    # Five harmful probes on the SAME task_id count as only 1 distinct harmful task.
    for _ in range(5):
        ledger.record_outcome(
            scope, "bad1", "same-task", -1.0, source=OutcomeSource.COUNTERFACTUAL
        )
    assert ledger.prune(scope) == {"retire": [], "dormant": []}
    assert ledger.stats(scope, "bad1").retired is False

    # A second distinct harmful task triggers global retirement.
    ledger.record_outcome(
        scope, "bad1", "second-task", -1.0, source=OutcomeSource.COUNTERFACTUAL
    )
    pruned = ledger.prune(scope)
    assert pruned["retire"] == ["bad1"]
    assert ledger.stats(scope, "bad1").retired is True
    assert ledger.retired_ids(scope) == {"bad1"}


def test_per_model_hiding_blocks_global_retirement_when_another_model_benefits() -> (
    None
):
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    # Helps model-a on 2 tasks, harms model-b on 3 tasks.
    ledger.record_outcome(scope, "split", "t1", 1.0, model_id="model-a")
    ledger.record_outcome(scope, "split", "t2", 1.0, model_id="model-a")
    ledger.record_outcome(scope, "split", "t3", -1.0, model_id="model-b")
    ledger.record_outcome(scope, "split", "t4", -1.0, model_id="model-b")
    ledger.record_outcome(scope, "split", "t5", -1.0, model_id="model-b")

    assert ledger.models_helped(scope, "split") == ["model-a"]
    assert ledger.hidden_for(scope, "model-b", ["split"]) == {"split"}
    assert ledger.hidden_for(scope, "model-a", ["split"]) == set()

    # Global prune MUST NOT retire `split` because model-a benefits from it.
    pruned = ledger.prune(scope)
    assert pruned["retire"] == []
    assert ledger.stats(scope, "split").retired is False


def test_global_task_aggregation_sums_opposing_model_deltas() -> None:
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    # On task t1 and t2, model-a has -1 but model-b has +5 -> net delta per task is +4.
    for tid in ("t1", "t2"):
        ledger.record_outcome(scope, "mixed", tid, -1.0, model_id="model-a")
        ledger.record_outcome(scope, "mixed", tid, 5.0, model_id="model-b")

    assert ledger.hidden_for(scope, "model-a", ["mixed"]) == {"mixed"}
    assert ledger.hidden_for(scope, "model-b", ["mixed"]) == set()
    # Globally, net delta on both tasks is positive, so distinct_harmful_tasks == 0.
    assert ledger.stats(scope, "mixed").distinct_harmful_tasks == 0
    assert ledger.prune(scope)["retire"] == []


def test_unretire_global_and_model_scoped_require_two_new_harmful_tasks() -> None:
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    # Globally retire m1 after 2 harmful tasks.
    ledger.record_outcome(scope, "m1", "t1", -1.0)
    ledger.record_outcome(scope, "m1", "t2", -1.0)
    assert ledger.prune(scope)["retire"] == ["m1"]
    assert ledger.stats(scope, "m1").retired is True

    # Unretire preserves historical counters and requires 2 NEW harmful tasks to re-retire.
    ledger.unretire(scope, "m1")
    st = ledger.stats(scope, "m1")
    assert st.retired is False
    assert st.cf_hurts == pytest.approx(2.0)

    # Re-observing old tasks or 1 new harmful task must NOT re-retire.
    ledger.record_outcome(scope, "m1", "t1", -1.0)
    ledger.record_outcome(scope, "m1", "t3", -1.0)
    assert ledger.prune(scope)["retire"] == []

    # Second NEW harmful task re-retires.
    ledger.record_outcome(scope, "m1", "t4", -1.0)
    assert ledger.prune(scope)["retire"] == ["m1"]

    # Model-scoped unretire affects ONLY that model and leaves other models hidden.
    for tid in ("k1", "k2"):
        ledger.record_outcome(scope, "m2", tid, -1.0, model_id="model-b")
        ledger.record_outcome(scope, "m2", tid, -1.0, model_id="model-c")
    assert ledger.hidden_for(scope, "model-b", ["m2"]) == {"m2"}
    assert ledger.hidden_for(scope, "model-c", ["m2"]) == {"m2"}

    ledger.unretire(scope, "m2", model_id="model-b")
    assert ledger.hidden_for(scope, "model-b", ["m2"]) == set()
    assert ledger.hidden_for(scope, "model-c", ["m2"]) == {"m2"}

    # One new harmful task for model-b is not enough; two new tasks re-hide it.
    ledger.record_outcome(scope, "m2", "k3", -1.0, model_id="model-b")
    assert ledger.hidden_for(scope, "model-b", ["m2"]) == set()
    ledger.record_outcome(scope, "m2", "k4", -1.0, model_id="model-b")
    assert ledger.hidden_for(scope, "model-b", ["m2"]) == {"m2"}


def test_hierarchical_bayesian_shrinkage_preserves_strong_parent_evidence() -> None:
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    # Strong negative model-level evidence (20 tasks with -1.0).
    for i in range(20):
        ledger.record_outcome(
            scope,
            "m1",
            f"neg-{i}",
            -1.0,
            model_id="model-x",
            agent_id="agent-1",
            situation_key="general",
        )
    # Single noisy positive observation at specific (model, agent, situation).
    ledger.record_outcome(
        scope,
        "m1",
        "pos-1",
        1.0,
        model_id="model-x",
        agent_id="agent-1",
        situation_key="edge",
    )

    # With POOL_K = 2.0 shrinkage, 1 noisy leaf observation must NOT flip score above 0.5
    # because strong negative parent evidence anchors the hierarchy.
    ctx = ledger.contextual_utility(
        scope,
        "m1",
        situation_key="edge",
        model_id="model-x",
        agent_id="agent-1",
        pool_k=POOL_K,
    )
    assert ctx.level == "model+agent+situation"
    assert ctx.score < 0.5

    # Once specific situation accumulates strong positive evidence, it smoothly rises > 0.5.
    for i in range(15):
        ledger.record_outcome(
            scope,
            "m1",
            f"edge-pos-{i}",
            1.0,
            model_id="model-x",
            agent_id="agent-1",
            situation_key="edge",
        )
    ctx_after = ledger.contextual_utility(
        scope,
        "m1",
        situation_key="edge",
        model_id="model-x",
        agent_id="agent-1",
        pool_k=POOL_K,
    )
    assert ctx_after.score > 0.5


def test_dormancy_scope_isolation_and_validation() -> None:
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope_a = _scope(user="alice", project="alpha")
    scope_b = _scope(user="alice", project="beta")

    # Dormancy triggers only at >= 30 neutral trials with zero helps/hurts.
    for i in range(30):
        ledger.record_outcome(scope_a, "inert", f"n-{i}", 0.0)
    assert ledger.prune(scope_a) == {"retire": [], "dormant": ["inert"]}
    assert ledger.prune(scope_b) == {"retire": [], "dormant": []}

    # Cross-scope reuse of an already-owned memory_id fails closed.
    with pytest.raises(ValidationError):
        ledger.record_outcome(scope_b, "inert", "t1", 1.0)

    # Non-finite deltas and invalid unretire calls fail closed.
    with pytest.raises(ValidationError):
        ledger.record_outcome(scope_a, "m-nan", "t1", math.nan)
    with pytest.raises(ValidationError):
        ledger.record_outcome(scope_a, "m-inf", "t1", math.inf)
    with pytest.raises(MemoryNotFoundError):
        ledger.unretire(scope_a, "does-not-exist")
    with pytest.raises(ValidationError):
        ledger.unretire(scope_a, "inert")

    # Counter-only UtilityStats & PrunePolicy checks.
    policy = PrunePolicy()
    assert policy.decide(UtilityStats("x", cf_helps=0.0, cf_hurts=2.0)) == "retire"
    assert policy.decide(UtilityStats("y", cf_neutral=30)) == "dormant"
    assert policy.decide(UtilityStats("z", cf_helps=2.0, cf_hurts=0.0)) is None


@pytest.mark.asyncio
async def test_bare_utility_ledger_db_opens_cleanly_in_sqlite_store(tmp_path) -> None:
    """H1: UtilityLedger on a fresh SQLite DB must match schema.py v3 DDL identically."""
    from mnemocore.agent_memory import AgentMemory
    from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore

    db_path = tmp_path / "utility-first.db"
    scope = _scope()

    conn = sqlite3.connect(db_path, isolation_level=None)
    try:
        ledger = UtilityLedger(conn)
        ledger.record_outcome(scope, "m1", "t1", 1.0, model_id="model-a")
        ledger.record_outcome(scope, "m2", "t2", -1.0, model_id="model-b")
    finally:
        conn.close()

    store = await SQLiteMemoryStore.open(db_path)
    await store.close()

    async with await AgentMemory.open(db_path, scope=scope) as mem:
        rec = await mem.remember("Store opened cleanly after bare UtilityLedger")
        assert rec.content.startswith("Store opened cleanly")


def test_record_outcome_rejects_extreme_delta_and_preserves_finite_scores() -> None:
    """M6: Extreme delta (e.g. 1e308) raises ValidationError instead of inf/nan."""
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    with pytest.raises(ValidationError, match="delta"):
        ledger.record_outcome(scope, "m1", "t1", 1e308)
    with pytest.raises(ValidationError, match="delta"):
        ledger.record_outcome(scope, "m1", "t1", -1e308)

    st = ledger.stats(scope, "m1")
    assert math.isfinite(st.score)
    assert st.score == pytest.approx(0.5)


def test_global_unretire_propagates_to_per_model_baselines_without_cross_leaks() -> (
    None
):
    """M8: Global unretire resets per-model baseline too while model unretire stays isolated."""
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    ledger.record_outcome(scope, "m1", "t1", -1.0, model_id="model-b")
    ledger.record_outcome(scope, "m1", "t2", -1.0, model_id="model-b")
    assert ledger.prune(scope)["retire"] == ["m1"]
    assert ledger.hidden_for(scope, "model-b", ["m1"]) == {"m1"}

    # Global unretire must clear model-b's hiding and baseline t1, t2 for model-b too.
    ledger.unretire(scope, "m1")
    assert ledger.hidden_for(scope, "model-b", ["m1"]) == set()

    # Re-observing old t1 or just 1 new harmful task must NOT re-hide for model-b.
    ledger.record_outcome(scope, "m1", "t1", -1.0, model_id="model-b")
    ledger.record_outcome(scope, "m1", "t3", -1.0, model_id="model-b")
    assert ledger.hidden_for(scope, "model-b", ["m1"]) == set()

    # Second NEW harmful task re-hides for model-b.
    ledger.record_outcome(scope, "m1", "t4", -1.0, model_id="model-b")
    assert ledger.hidden_for(scope, "model-b", ["m1"]) == {"m1"}


def test_export_and_import_model_decisions_roundtrip_and_legacy_fallback() -> None:
    """P2-E/M7: Content-free model decisions preserve hiding, models_helped, and unretire."""
    src_conn = _memory_db()
    src = UtilityLedger(src_conn)
    scope = _scope()

    # Memory A helps modelA, harms modelB on 3 distinct tasks -> hidden only for modelB.
    src.record_outcome(
        scope,
        "memA",
        "sensitive-task-1",
        1.0,
        model_id="modelA",
        verdict={"secret_note": "raw task detail must not export"},
    )
    for idx in range(3):
        src.record_outcome(
            scope,
            "memA",
            f"sensitive-harm-{idx}",
            -1.0,
            model_id="modelB",
            verdict={"raw_error": "sensitive stderr"},
        )
    assert src.hidden_for(scope, "modelB", ["memA", "memB"]) == {"memA"}
    assert src.hidden_for(scope, "modelA", ["memA", "memB"]) == set()

    decisions = src.export_model_decisions(scope, ["memA", "memB"])
    serialized = repr(decisions)
    assert "sensitive-task-1" not in serialized
    assert "sensitive stderr" not in serialized
    assert len(decisions) == 2

    # Import into fresh DB preserves hidden_for, models_helped, prune, unretire, and idempotency.
    dst_conn = _memory_db()
    dst = UtilityLedger(dst_conn)
    applied_first = dst.import_model_decisions(scope, decisions)
    applied_second = dst.import_model_decisions(scope, decisions)
    assert applied_first == 2
    assert applied_second == 0

    assert dst.hidden_for(scope, "modelB", ["memA", "memB"]) == {"memA"}
    assert dst.hidden_for(scope, "modelA", ["memA", "memB"]) == set()
    assert dst.models_helped(scope, "memA") == ["modelA"]
    # prune keeps memA globally active because modelA was helped.
    assert dst.prune(scope)["retire"] == []

    # Unretiring for modelB clears hiding and requires 2 NEW harmful tasks to re-hide.
    dst.unretire(scope, "memA", model_id="modelB")
    assert dst.hidden_for(scope, "modelB", ["memA"]) == set()
    dst.record_outcome(scope, "memA", "new-harm-1", -1.0, model_id="modelB")
    assert dst.hidden_for(scope, "modelB", ["memA"]) == set()
    dst.record_outcome(scope, "memA", "new-harm-2", -1.0, model_id="modelB")
    assert dst.hidden_for(scope, "modelB", ["memA"]) == {"memA"}

    # Legacy fallback: context row with hidden=1 and zero observation rows still hides.
    legacy_conn = _memory_db()
    legacy = UtilityLedger(legacy_conn)
    legacy_conn.execute(
        "INSERT INTO memory_utility_context("
        "memory_id, scope_key, situation_key, model_id, agent_id, "
        "alpha, beta, helped_count, harmed_count, neutral_count, "
        "distinct_harmful_tasks, hidden, updated_at) "
        "VALUES ('legacyA', ?, '', 'modelB', '', 1.0, 4.0, 0, 3, 0, 3, 1, '2026-03-01T00:00:00+00:00')",
        (scope.scope_key,),
    )
    assert legacy.hidden_for(scope, "modelB", ["legacyA"]) == {"legacyA"}
    legacy.unretire(scope, "legacyA", model_id="modelB")
    assert legacy.hidden_for(scope, "modelB", ["legacyA"]) == set()


def test_checks_passed_zero_tests_nonzero_exit_raises_receipt_error() -> None:
    """L: Contradictory passed + non-zero exit_code must raise ReceiptError even with test_count=0."""
    with pytest.raises(ReceiptError, match="non-zero exit_code"):
        verdict_from_checks(
            [{"check_id": "unit", "status": "passed", "test_count": 0, "exit_code": 1}],
            required=["unit"],
        )


@pytest.mark.asyncio
async def test_record_outcome_missing_or_foreign_memory_raises_not_found(
    tmp_path: Path,
) -> None:
    """HIGH #3: Missing or foreign-scope ID raises MemoryNotFoundError, not IntegrityError."""
    from mnemocore.agent_memory import AgentMemory

    db_path = tmp_path / "utility-precheck.db"
    scope_a = _scope(user="alice", project="alpha")
    scope_b = _scope(user="bob", project="alpha")

    async with await AgentMemory.open(db_path, scope=scope_a) as mem_a:
        rec_a = await mem_a.remember("Owned by alice")

    with closing(sqlite3.connect(db_path, isolation_level=None)) as conn:
        ledger = UtilityLedger(conn, ensure_schema=False)
        with pytest.raises(MemoryNotFoundError):
            ledger.record_outcome(scope_a, "nonexistent-memory-id", "t1", -1.0)
        with pytest.raises(MemoryNotFoundError):
            ledger.record_outcome(scope_b, rec_a.id, "t1", -1.0)
        assert ledger.record_outcome(scope_a, rec_a.id, "t1", 1.0) is True


def test_prune_persists_dormant_flag_and_self_import_is_idempotent() -> None:
    """prune() persists dormant=1 and self-import never duplicates observations."""
    conn = _memory_db()
    ledger = UtilityLedger(conn)
    scope = _scope()

    for idx in range(30):
        ledger.record_outcome(scope, "inert-mem", f"neutral-{idx}", 0.0)
    assert ledger.prune(scope) == {"retire": [], "dormant": ["inert-mem"]}
    dormant_val = conn.execute(
        "SELECT dormant FROM memory_utility WHERE scope_key = ? AND memory_id = ?",
        (scope.scope_key, "inert-mem"),
    ).fetchone()[0]
    assert dormant_val == 1

    # Record 2 harmful counterfactual outcomes and self-import exported decisions twice.
    ledger.record_outcome(scope, "memH", "harm-1", -1.0, model_id="modelX")
    ledger.record_outcome(scope, "memH", "harm-2", -1.0, model_id="modelX")
    decisions = ledger.export_model_decisions(scope, ["memH"])
    assert ledger.import_model_decisions(scope, decisions) == 0
    assert ledger.import_model_decisions(scope, decisions) == 0

    obs_count = conn.execute(
        "SELECT count(*) FROM memory_outcome_observations "
        "WHERE scope_key = ? AND memory_id = ? AND model_id = ?",
        (scope.scope_key, "memH", "modelX"),
    ).fetchone()[0]
    assert obs_count == 2
    assert ledger.hidden_for(scope, "modelX", ["memH"]) == {"memH"}


def test_prune_dormant_is_persisted_exposed_and_idempotent(tmp_path) -> None:
    """P2-8: prune persists dormant, stats/dormant_ids expose it, re-prune is a no-op."""
    db_path = tmp_path / "dormant-persist.db"
    conn = sqlite3.connect(db_path, isolation_level=None)
    conn.execute("PRAGMA foreign_keys=ON")
    ledger = UtilityLedger(conn)
    scope = _scope()

    for idx in range(30):
        ledger.record_outcome(scope, "inert-mem", f"neutral-{idx}", 0.0)

    assert ledger.prune(scope) == {"retire": [], "dormant": ["inert-mem"]}
    # Exposed on UtilityStats and as a scope-level dormant id set (count).
    assert ledger.stats(scope, "inert-mem").dormant is True
    assert ledger.dormant_ids(scope) == {"inert-mem"}
    assert len(ledger.dormant_ids(scope)) == 1
    assert ledger.dormant_ids(scope, ["inert-mem", "other"]) == {"inert-mem"}
    assert ledger.dormant_ids(scope, ["other"]) == set()

    # Second prune is a no-op, also when ids are passed explicitly.
    assert ledger.prune(scope) == {"retire": [], "dormant": []}
    assert ledger.prune(scope, memory_ids=["inert-mem"]) == {
        "retire": [],
        "dormant": [],
    }
    conn.close()

    # Reopen the same file: the dormant flag persists and stays idempotent.
    conn = sqlite3.connect(db_path, isolation_level=None)
    conn.execute("PRAGMA foreign_keys=ON")
    ledger = UtilityLedger(conn, ensure_schema=False)
    assert ledger.stats(scope, "inert-mem").dormant is True
    assert ledger.dormant_ids(scope) == {"inert-mem"}
    assert ledger.prune(scope) == {"retire": [], "dormant": []}
    conn.close()


def test_prune_dormant_then_harmful_still_retires(tmp_path) -> None:
    """Idempotent dormancy must not block later retirement of harmful memory."""
    conn = sqlite3.connect(":memory:", isolation_level=None)
    conn.execute("PRAGMA foreign_keys=ON")
    ledger = UtilityLedger(conn)
    scope = _scope()

    for idx in range(30):
        ledger.record_outcome(scope, "m1", f"neutral-{idx}", 0.0)
    assert ledger.prune(scope) == {"retire": [], "dormant": ["m1"]}
    assert ledger.prune(scope) == {"retire": [], "dormant": []}

    ledger.record_outcome(scope, "m1", "harm-1", -1.0)
    ledger.record_outcome(scope, "m1", "harm-2", -1.0)
    assert ledger.prune(scope) == {"retire": ["m1"], "dormant": []}
    st = ledger.stats(scope, "m1")
    assert st.retired is True
    assert st.dormant is True  # flag history is kept, retirement wins


def test_recalled_record_shows_dormant_status_across_reopen(tmp_path) -> None:
    """P2-8 end-to-end: after prune + reopen, recalled records expose dormant."""
    from mnemocore.agent_memory import SyncAgentMemory

    db_path = tmp_path / "dormant-recall.db"
    scope = _scope()

    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        rec = mem.remember("inert recollection target")
        for idx in range(30):
            assert mem.record_outcome(rec.id, f"neutral-{idx}", 0.0) is True

    conn = sqlite3.connect(db_path, isolation_level=None)
    conn.execute("PRAGMA foreign_keys=ON")
    ledger = UtilityLedger(conn, ensure_schema=False)
    assert ledger.prune(scope) == {"retire": [], "dormant": [rec.id]}
    conn.close()

    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        hits = mem.recall("inert recollection")
        assert any(r.memory.id == rec.id for r in hits)
        stats = mem.utility_stats(rec.id)
        assert stats.dormant is True

    conn = sqlite3.connect(db_path, isolation_level=None)
    conn.execute("PRAGMA foreign_keys=ON")
    ledger = UtilityLedger(conn, ensure_schema=False)
    assert ledger.dormant_ids(scope) == {rec.id}
    assert ledger.prune(scope) == {"retire": [], "dormant": []}
    conn.close()
