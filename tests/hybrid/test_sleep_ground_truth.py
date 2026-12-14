"""Unit tests for v6 Sleep with Ground Truth counterfactual replay."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory.models import MemoryKind, MemoryRecord, MemoryScope
from mnemocore.hybrid.sleep import (
    CounterfactualObservation,
    RunResult,
    SleepPrunePolicy,
    SleepTask,
    run_sleep_cycle,
    summarize_sleep_decisions,
)

_NOW = datetime(2026, 3, 1, 12, 0, 0, tzinfo=timezone.utc)
_SCOPE = MemoryScope(
    tenant_id="test",
    user_id="tester",
    agent_id="sleep-agent",
    project_id="unit",
)


def _rec(record_id: str, content: str) -> MemoryRecord:
    return MemoryRecord(
        id=record_id,
        scope=_SCOPE,
        kind=MemoryKind.FACT,
        content=content,
        observed_at=_NOW,
        valid_from=_NOW,
        created_at=_NOW,
        updated_at=_NOW,
    )


def test_all_three_probes_replay_dedup_and_exact_count() -> None:
    """Verify leave_one_out, add_one, promotion, deduplication, and total_replays."""
    tasks = (
        SleepTask(
            task_id="t1",
            prompt="Which database port is configured for staging?",
            situation_key="db_config",
            expected_answer="5432",
        ),
    )
    # m_helpful matches strongly; m_extra is outside context_size=1;
    # m_competing hurts when placed first ahead of m_helpful.
    m_helpful = _rec("m_helpful", "Staging database port is 5432.")
    m_competing = _rec("m_competing", "Staging database port note: 3306.")
    m_extra = _rec("m_extra", "Enable WAL mode.")
    pool = (m_helpful, m_competing, m_extra)

    calls: list[tuple[str, tuple[str, ...]]] = []
    emitted: list[CounterfactualObservation] = []

    def runner(task: SleepTask, ctx: Sequence[MemoryRecord]) -> RunResult:
        ctx_ids = tuple(r.id for r in ctx)
        calls.append((task.task_id, ctx_ids))
        # Succeeds if m_helpful is present and m_competing does not precede it,
        # or if m_extra boosts score; fails when m_competing appears at index 0.
        if ctx_ids and ctx_ids[0] == "m_competing":
            return RunResult(passed=0, total=1)
        if "m_helpful" in ctx_ids or "m_extra" in ctx_ids:
            return RunResult(passed=1, total=1)
        return RunResult(passed=0, total=1)

    report = run_sleep_cycle(
        tasks,
        pool,
        runner,
        context_size=1,
        model_id="m1",
        agent_id="a1",
        on_observation=emitted.append,
    )

    assert report.tasks_evaluated == 1
    assert report.candidates_evaluated == 3
    # Every actual runner invocation is counted and deduplicated within each task.
    assert report.total_replays == len(calls)
    assert len(calls) == len(set(calls))
    assert len(emitted) == len(report.observations)
    assert all(obs.situation_key == "db_config" for obs in report.observations)
    assert all(
        obs.model_id == "m1" and obs.agent_id == "a1" for obs in report.observations
    )

    by_probe = {(o.memory_id, o.probe_type): o.delta for o in report.observations}
    # leave_one_out on C=[m_helpful]: [m_helpful] passes (1), [] fails (0) -> +1.0
    assert by_probe[("m_helpful", "leave_one_out")] == pytest.approx(1.0)
    # add_one on m_extra outside C: [m_extra, m_helpful] (1) - [m_helpful] (1) = 0.0
    assert by_probe[("m_extra", "add_one")] == pytest.approx(0.0)
    # add_one on m_competing outside C: [m_competing, m_helpful] (0) - [m_helpful] (1) = -1.0
    assert by_probe[("m_competing", "add_one")] == pytest.approx(-1.0)
    # promotion on m_competing: [m_competing, m_helpful, m_extra] (0) - [m_helpful, m_extra] (1) = -1.0
    assert by_probe[("m_competing", "promotion")] == pytest.approx(-1.0)


def test_poisoning_requires_two_distinct_harmful_tasks() -> None:
    """Multiple negative probes on one task must never retire; >=2 distinct tasks retires."""
    pool = (
        _rec("good_fact", "Billing service uses blue-green cutover."),
        _rec("poison_one", "Legacy billing script used manual FTP."),
        _rec("poison_two", "Billing service disables deployment health checks."),
    )

    def runner(task: SleepTask, ctx: Sequence[MemoryRecord]) -> RunResult:
        ids = {r.id for r in ctx}
        # poison_one only breaks t_single; poison_two breaks both t1 and t2.
        if "poison_one" in ids and task.task_id == "t_single":
            return RunResult(passed=0, total=1)
        if "poison_two" in ids and task.task_id in ("t1", "t2"):
            return RunResult(passed=0, total=1)
        return RunResult(passed=1 if "good_fact" in ids else 0, total=1)

    single_task = (SleepTask(task_id="t_single", prompt="Legacy billing script?"),)
    report_one = run_sleep_cycle(
        single_task, pool, runner, context_size=3, model_id="m1"
    )
    # Even if leave_one_out and promotion both emitted -1.0 on t_single, 1 task cannot retire.
    assert report_one.retired_ids == ()

    two_tasks = (
        SleepTask(task_id="t1", prompt="Billing service cutover?"),
        SleepTask(task_id="t2", prompt="Billing service deployment checks?"),
    )
    report_two = run_sleep_cycle(two_tasks, pool, runner, context_size=3, model_id="m1")
    assert "poison_two" in report_two.retired_ids
    assert "poison_one" not in report_two.retired_ids
    assert "good_fact" not in report_two.retired_ids


def test_cross_model_split_utility_hides_per_model_without_global_retire() -> None:
    """Memories helping Model A and harming Model B stay active for A and hide for B."""
    tasks = (
        SleepTask(task_id="x1", prompt="Format SQL summary."),
        SleepTask(task_id="x2", prompt="Format migration summary."),
        SleepTask(task_id="x3", prompt="Run database backup."),
        SleepTask(task_id="x4", prompt="Verify database backup."),
    )
    split = _rec("split_note", "Wrap SQL summary output in <answer> tags.")
    poison = _rec("global_poison", "Drop database backup tables before snapshot.")
    pool = (split, poison)

    def runner_a(task: SleepTask, ctx: Sequence[MemoryRecord]) -> RunResult:
        ids = {r.id for r in ctx}
        if task.task_id in ("x3", "x4"):
            return RunResult(passed=0 if "global_poison" in ids else 1, total=1)
        return RunResult(passed=1 if "split_note" in ids else 0, total=1)

    def runner_b(task: SleepTask, ctx: Sequence[MemoryRecord]) -> RunResult:
        ids = {r.id for r in ctx}
        if task.task_id in ("x3", "x4"):
            return RunResult(passed=0 if "global_poison" in ids else 1, total=1)
        return RunResult(passed=0 if "split_note" in ids else 1, total=1)

    rep_a = run_sleep_cycle(tasks, pool, runner_a, context_size=2, model_id="model-a")
    rep_b = run_sleep_cycle(
        tasks,
        pool,
        runner_b,
        context_size=2,
        model_id="model-b",
        prior_observations=rep_a.observations,
    )

    assert "global_poison" in rep_b.retired_ids
    assert "split_note" not in rep_b.retired_ids
    assert rep_b.hidden_by_model.get("model-a", ()) == ()
    assert "split_note" in rep_b.hidden_by_model["model-b"]

    # When only one model exists and posterior drops <= 0.3 despite 1 old help, retire globally.
    obs_single_model = [
        CounterfactualObservation("flaky", "t0", "leave_one_out", 1.0, model_id="m1"),
        *[
            CounterfactualObservation(
                "flaky", f"t{i}", "leave_one_out", -1.0, model_id="m1"
            )
            for i in range(1, 6)
        ],
    ]
    retired, hidden, _ = summarize_sleep_decisions(obs_single_model)
    assert "flaky" in retired
    assert hidden == {}


def test_dormancy_empty_inputs_and_validation() -> None:
    """Verify dormancy threshold, empty task/pool handling, and input guards."""
    empty_report = run_sleep_cycle((), (), lambda t, c: RunResult(0, 0))
    assert empty_report.total_replays == 0
    assert empty_report.observations == ()
    assert empty_report.retired_ids == ()

    neutral_obs = [
        CounterfactualObservation(
            "idle_mem", f"t{i}", "leave_one_out", 0.0, model_id="m1"
        )
        for i in range(30)
    ]
    retired, hidden, dormant = summarize_sleep_decisions(neutral_obs)
    assert retired == ()
    assert hidden == {}
    assert dormant == ("idle_mem",)

    with pytest.raises(ValueError):
        SleepTask(task_id="", prompt="q")
    with pytest.raises(ValueError):
        RunResult(passed=2, total=1)
    with pytest.raises(ValueError):
        SleepPrunePolicy(max_score_to_retire=1.5)
    with pytest.raises(ValueError):
        run_sleep_cycle((), (), lambda t, c: RunResult(0, 0), context_size=0)
    with pytest.raises(ValueError):
        run_sleep_cycle(
            (), (), lambda t, c: RunResult(0, 0), max_promotion_candidates=0
        )


def test_max_promotion_candidates_caps_promotion_probes_on_large_pool() -> None:
    scope = MemoryScope(user_id="u1", agent_id="a1", project_id="p1")
    pool = [
        MemoryRecord(
            id=f"mem-{i:02d}",
            scope=scope,
            kind=MemoryKind.FACT,
            content=f"configuration rule {i} timeout value {10 + i}",
        )
        for i in range(12)
    ]
    tasks = [SleepTask(task_id="t1", prompt="configuration rule timeout value")]
    report = run_sleep_cycle(
        tasks,
        pool,
        lambda task, ctx: RunResult(1, 1),
        context_size=2,
        max_promotion_candidates=4,
    )
    promo_obs = [obs for obs in report.observations if obs.probe_type == "promotion"]
    assert len(promo_obs) == 4


def test_continue_on_error_records_failed_task_and_preserves_partial_progress() -> None:
    scope = MemoryScope(user_id="u1", agent_id="a1", project_id="p1")
    pool = [
        MemoryRecord(
            id="good",
            scope=scope,
            kind=MemoryKind.FACT,
            content="service timeout is 30 seconds",
        ),
        MemoryRecord(
            id="bad",
            scope=scope,
            kind=MemoryKind.FACT,
            content="service timeout is 999 seconds",
        ),
    ]
    tasks = [
        SleepTask(task_id="t-ok-1", prompt="service timeout seconds"),
        SleepTask(task_id="t-boom", prompt="service timeout seconds"),
        SleepTask(task_id="t-ok-2", prompt="service timeout seconds"),
    ]

    def flaky_runner(task: SleepTask, ctx: Sequence[MemoryRecord]) -> RunResult:
        if task.task_id == "t-boom":
            raise RuntimeError("transient verifier crash")
        return RunResult(1 if any(r.id == "good" for r in ctx) else 0, 1)

    # Default continue_on_error=False propagates runner exceptions immediately.
    with pytest.raises(RuntimeError, match="transient verifier crash"):
        run_sleep_cycle(tasks, pool, flaky_runner, context_size=1)

    # With continue_on_error=True, failed task is recorded and valid tasks still succeed.
    emitted: list[str] = []
    report = run_sleep_cycle(
        tasks,
        pool,
        flaky_runner,
        context_size=1,
        continue_on_error=True,
        on_observation=lambda obs: emitted.append(obs.task_id),
    )
    assert report.failed_task_ids == ("t-boom",)
    assert report.tasks_evaluated == 2
    assert set(emitted) == {"t-ok-1", "t-ok-2"}
    assert all(obs.task_id != "t-boom" for obs in report.observations)


def test_consequence_eval_benchmark_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify disjoint train/held-out splits, equal budgets, and synthetic metrics."""
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from benchmarks.consequence_eval import (
        EQUAL_CONTEXT_SIZE,
        format_markdown,
        main,
        run_consequence_benchmark,
    )

    report = run_consequence_benchmark()
    assert report.suite_kind == "synthetic_deterministic_eval"
    assert report.equal_context_size == EQUAL_CONTEXT_SIZE == 3

    for scenario in (report.consequence, report.poisoning, report.cross_model):
        assert scenario.context_size == EQUAL_CONTEXT_SIZE
        train_ids = set(scenario.train_task_ids)
        held_out_ids = set(scenario.held_out_task_ids)
        assert train_ids
        assert held_out_ids
        assert train_ids.isdisjoint(held_out_ids)
        assert scenario.false_retirements == 0

    assert report.consequence.post_sleep_held_out_pass_rate == 1.0
    assert (
        report.consequence.post_sleep_held_out_pass_rate
        > report.consequence.baseline_held_out_pass_rate
    )
    assert report.consequence.post_sleep_coverage == 1.0
    assert report.consequence.token_reduction_pct > 0.0
    assert (
        report.consequence.wrong_notes_retired == report.consequence.wrong_notes_total
    )

    assert report.poisoning.post_sleep_held_out_pass_rate == 1.0
    assert report.poisoning.post_sleep_coverage == 1.0
    assert report.poisoning.poison_detected == report.poisoning.poison_total

    assert report.cross_model.model_a_held_out_pass_rate == 1.0
    assert report.cross_model.model_b_post_sleep_held_out_pass_rate == 1.0
    assert (
        report.cross_model.model_b_post_sleep_held_out_pass_rate
        > report.cross_model.model_b_baseline_held_out_pass_rate
    )
    assert report.cross_model.globally_retired_split_note is False
    assert report.cross_model.hidden_for_model_a is False
    assert report.cross_model.hidden_for_model_b is True

    md = format_markdown(report)
    assert "synthetic" in md.lower()
    assert "Held-Out" in md
    assert "Coverage" in md
    assert "| Consequence |" in md
    assert "| Poisoning Resistance |" in md
    assert "| Cross-Model Split Utility |" in md

    assert main(["--json"]) == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["suite_kind"] == "synthetic_deterministic_eval"
    assert parsed["consequence"]["post_sleep_held_out_pass_rate"] == 1.0
    assert parsed["cross_model"]["hidden_for_model_b"] is True
