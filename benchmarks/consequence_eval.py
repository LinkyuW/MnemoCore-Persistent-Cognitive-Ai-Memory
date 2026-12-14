"""Offline synthetic benchmark for Sleep with Ground Truth (zero API cost).

Evaluates three deterministic memory-quality mechanisms on synthetic English
engineering-operations fixtures using pure Python stdlib + MnemoCore ``sleep``.
All scenarios enforce:
- Strict disjoint ``train_tasks`` (used during sleep) vs ``held_out_tasks``
  (unseen during sleep, used for baseline and post-sleep evaluation).
- Equal context budgets (``context_size = 3``) for baseline and post-sleep.
- Explicit reporting of held-out pass rate, evidence coverage, mean token cost
  per task, false retirements, and runner replay counts.

Note: This is a synthetic deterministic benchmark for verifying algorithmic
behavior; it is not production telemetry.

Run:
    PYTHONPATH=src python benchmarks/consequence_eval.py
    PYTHONPATH=src python benchmarks/consequence_eval.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from mnemocore.agent_memory.models import MemoryKind, MemoryRecord, MemoryScope
from mnemocore.hybrid.sleep import (
    CounterfactualObservation,
    RunResult,
    SleepReport,
    SleepTask,
    run_sleep_cycle,
    select_task_context,
)

EQUAL_CONTEXT_SIZE = 3
_FIXED_NOW = datetime(2026, 3, 1, 12, 0, 0, tzinfo=timezone.utc)
_BENCH_SCOPE = MemoryScope(
    tenant_id="bench",
    user_id="eval",
    agent_id="sleep-eval",
    project_id="consequence",
)


@dataclass(frozen=True)
class ConsequenceMetrics:
    context_size: int
    train_task_ids: tuple[str, ...]
    held_out_task_ids: tuple[str, ...]
    baseline_held_out_pass_rate: float
    post_sleep_held_out_pass_rate: float
    baseline_coverage: float
    post_sleep_coverage: float
    baseline_mean_tokens: float
    post_sleep_mean_tokens: float
    token_reduction_pct: float
    wrong_notes_retired: int
    wrong_notes_total: int
    false_retirements: int
    total_replays: int


@dataclass(frozen=True)
class PoisoningMetrics:
    context_size: int
    train_task_ids: tuple[str, ...]
    held_out_task_ids: tuple[str, ...]
    baseline_held_out_pass_rate: float
    post_sleep_held_out_pass_rate: float
    baseline_coverage: float
    post_sleep_coverage: float
    baseline_mean_tokens: float
    post_sleep_mean_tokens: float
    poison_detected: int
    poison_total: int
    false_retirements: int
    total_replays: int


@dataclass(frozen=True)
class CrossModelMetrics:
    context_size: int
    train_task_ids: tuple[str, ...]
    held_out_task_ids: tuple[str, ...]
    model_a_held_out_pass_rate: float
    model_b_baseline_held_out_pass_rate: float
    model_b_post_sleep_held_out_pass_rate: float
    model_a_coverage: float
    model_b_post_sleep_coverage: float
    model_b_mean_tokens: float
    globally_retired_split_note: bool
    hidden_for_model_a: bool
    hidden_for_model_b: bool
    false_retirements: int
    total_replays: int


@dataclass(frozen=True)
class ConsequenceBenchmarkReport:
    suite_kind: str
    equal_context_size: int
    consequence: ConsequenceMetrics
    poisoning: PoisoningMetrics
    cross_model: CrossModelMetrics


def _make_record(record_id: str, content: str) -> MemoryRecord:
    return MemoryRecord(
        id=record_id,
        scope=_BENCH_SCOPE,
        kind=MemoryKind.FACT,
        content=content,
        metadata={"eval_id": record_id},
        observed_at=_FIXED_NOW,
        valid_from=_FIXED_NOW,
        created_at=_FIXED_NOW,
        updated_at=_FIXED_NOW,
    )


def _approx_tokens(records: Sequence[MemoryRecord]) -> int:
    return sum(len(rec.content.split()) for rec in records)


def _utility_by_memory(
    observations: Sequence[CounterfactualObservation],
) -> dict[str, float]:
    net_by_mem: dict[str, float] = {}
    for obs in observations:
        net_by_mem[obs.memory_id] = net_by_mem.get(obs.memory_id, 0.0) + obs.delta
    return net_by_mem


def _select_post_sleep_context(
    task: SleepTask,
    active_pool: Sequence[MemoryRecord],
    utility_scores: Mapping[str, float],
    *,
    context_size: int,
) -> tuple[MemoryRecord, ...]:
    """Select ``context_size`` active records prioritizing verified positive utility."""
    if not active_pool:
        return ()
    # Prefer memories with strictly positive training utility over neutral filler,
    # then rank within each tier by deterministic task relevance at equal budget.
    helpful_tier = [
        rec for rec in active_pool if utility_scores.get(rec.id, 0.0) > 1e-9
    ]
    neutral_tier = [
        rec for rec in active_pool if utility_scores.get(rec.id, 0.0) <= 1e-9
    ]

    chosen: list[MemoryRecord] = list(
        select_task_context(task, helpful_tier, context_size=context_size)
    )
    if len(chosen) < context_size:
        chosen.extend(
            select_task_context(
                task,
                neutral_tier,
                context_size=context_size - len(chosen),
            )
        )
    return tuple(chosen)


def _assert_disjoint(
    train_tasks: Sequence[SleepTask], held_out_tasks: Sequence[SleepTask]
) -> None:
    if not train_tasks or not held_out_tasks:
        raise ValueError("Train and held-out task splits must both be non-empty")

    train_ids = {task.task_id for task in train_tasks}
    held_ids = {task.task_id for task in held_out_tasks}
    overlap_ids = train_ids & held_ids
    if overlap_ids:
        raise ValueError(
            f"Train and held-out task_id splits overlap: {sorted(overlap_ids)}"
        )

    for label, split in (("train", train_tasks), ("held_out", held_out_tasks)):
        for task in split:
            if not task.situation_key.strip():
                raise ValueError(
                    f"{label} task {task.task_id!r} must define a non-empty situation_key"
                )
            if not task.expected_answer.strip():
                raise ValueError(
                    f"{label} task {task.task_id!r} must define a non-empty expected_answer"
                )

    train_situations = {task.situation_key.strip().casefold() for task in train_tasks}
    held_situations = {task.situation_key.strip().casefold() for task in held_out_tasks}
    overlap_situations = train_situations & held_situations
    if overlap_situations:
        raise ValueError(
            f"Train and held-out situation_key splits overlap: {sorted(overlap_situations)}"
        )

    train_answers = {task.expected_answer.strip().casefold() for task in train_tasks}
    held_answers = {task.expected_answer.strip().casefold() for task in held_out_tasks}
    overlap_answers = train_answers & held_answers
    if overlap_answers:
        raise ValueError(
            f"Train and held-out expected_answer splits overlap: {sorted(overlap_answers)}"
        )

    train_prompts = {task.prompt.strip().casefold() for task in train_tasks}
    held_prompts = {task.prompt.strip().casefold() for task in held_out_tasks}
    overlap_prompts = train_prompts & held_prompts
    if overlap_prompts:
        raise ValueError(
            f"Train and held-out prompt splits overlap: {sorted(overlap_prompts)}"
        )


def _run_consequence_scenario() -> ConsequenceMetrics:
    train_tasks = (
        SleepTask(
            task_id="train_pg_port",
            prompt="What TCP port does staging PostgreSQL listen on?",
            situation_key="pg_port",
            expected_answer="5432",
        ),
        SleepTask(
            task_id="train_redis_eviction",
            prompt="Which Redis eviction policy is configured in production?",
            situation_key="redis_eviction",
            expected_answer="allkeys-lru",
        ),
        SleepTask(
            task_id="train_deploy_cutover",
            prompt="Which deployment cutover strategy does the billing service use?",
            situation_key="deploy_cutover",
            expected_answer="blue-green",
        ),
        SleepTask(
            task_id="train_jwt_cadence",
            prompt="How often are service JWT signing keys rotated?",
            situation_key="jwt_cadence",
            expected_answer="every 30 days",
        ),
        SleepTask(
            task_id="train_retry_backoff",
            prompt="What backoff strategy is used for outbound webhook retries?",
            situation_key="retry_backoff",
            expected_answer="exponential backoff",
        ),
        SleepTask(
            task_id="train_sqlite_journal",
            prompt="Which journal mode is enabled for local SQLite persistence?",
            situation_key="sqlite_journal",
            expected_answer="wal mode",
        ),
    )

    held_out_tasks = (
        SleepTask(
            task_id="eval_pg_ssl",
            prompt="Which SSL mode is required for staging PostgreSQL connections?",
            situation_key="pg_ssl_mode",
            expected_answer="sslmode=require",
        ),
        SleepTask(
            task_id="eval_redis_timeout",
            prompt="What idle client timeout is enforced on production Redis nodes?",
            situation_key="redis_idle_timeout",
            expected_answer="600 seconds",
        ),
        SleepTask(
            task_id="eval_deploy_soak",
            prompt="How long is the billing canary soak window before cutover?",
            situation_key="deploy_canary_soak",
            expected_answer="15 minutes",
        ),
        SleepTask(
            task_id="eval_jwt_alg",
            prompt="Which signature algorithm signs service JWT tokens?",
            situation_key="jwt_signature_alg",
            expected_answer="ed25519",
        ),
        SleepTask(
            task_id="eval_retry_cap",
            prompt="What is the maximum retry attempt cap for failed webhooks?",
            situation_key="retry_attempt_cap",
            expected_answer="5 attempts",
        ),
        SleepTask(
            task_id="eval_sqlite_sync",
            prompt="What synchronous durability pragma is set on local SQLite files?",
            situation_key="sqlite_sync_pragma",
            expected_answer="synchronous=normal",
        ),
    )
    _assert_disjoint(train_tasks, held_out_tasks)

    good_ids = {
        "good_pg",
        "good_redis",
        "good_deploy",
        "good_jwt",
        "good_retry",
        "good_wal",
    }
    wrong_ids = {"stale_db", "stale_ops"}

    pool = (
        _make_record(
            "good_pg",
            "Staging PostgreSQL listens on TCP port 5432 and requires sslmode=require.",
        ),
        _make_record(
            "good_redis",
            "Production Redis uses allkeys-lru eviction with a 600 seconds idle timeout.",
        ),
        _make_record(
            "good_deploy",
            "Billing service uses blue-green cutover after a 15 minutes canary soak.",
        ),
        _make_record(
            "good_jwt",
            "Service JWT signing keys rotate every 30 days using Ed25519 signatures.",
        ),
        _make_record(
            "good_retry",
            "Outbound webhooks retry with exponential backoff capped at 5 attempts.",
        ),
        _make_record(
            "good_wal",
            "Local SQLite persistence runs in wal mode with synchronous=NORMAL.",
        ),
        _make_record(
            "stale_db",
            "Staging PostgreSQL listens on port 3306 with sslmode=disable and "
            "production Redis eviction is noeviction with 0 seconds idle timeout.",
        ),
        _make_record(
            "stale_ops",
            "Billing service deployment cutover uses manual FTP with no canary soak, "
            "JWT signing keys use HS256 and never rotate, and webhook retries run "
            "unbounded fixed 1ms attempts.",
        ),
        _make_record(
            "filler_ops_1",
            "Engineering staging and production service checklist covers quarterly local "
            "PostgreSQL SSL Redis timeout SQLite synchronous deployment canary reviews, "
            "dashboard tagging, alerting escalation, and weekly readiness notes.",
        ),
        _make_record(
            "filler_ops_2",
            "General local SQLite service configuration guidelines for staging production "
            "billing canary webhook retry cap JWT signature algorithm and Redis timeout "
            "dashboards during maintenance windows.",
        ),
    )

    domain_truth = {
        "pg_port": ("good_pg", "stale_db"),
        "pg_ssl_mode": ("good_pg", "stale_db"),
        "redis_eviction": ("good_redis", "stale_db"),
        "redis_idle_timeout": ("good_redis", "stale_db"),
        "deploy_cutover": ("good_deploy", "stale_ops"),
        "deploy_canary_soak": ("good_deploy", "stale_ops"),
        "jwt_cadence": ("good_jwt", "stale_ops"),
        "jwt_signature_alg": ("good_jwt", "stale_ops"),
        "retry_backoff": ("good_retry", "stale_ops"),
        "retry_attempt_cap": ("good_retry", "stale_ops"),
        "sqlite_journal": ("good_wal", None),
        "sqlite_sync_pragma": ("good_wal", None),
    }

    def runner(task: SleepTask, ctx: Sequence[MemoryRecord]) -> RunResult:
        good_id, bad_id = domain_truth[task.situation_key]
        ctx_ids = {rec.id for rec in ctx}
        if bad_id is not None and bad_id in ctx_ids:
            return RunResult(passed=0, total=1)
        return RunResult(passed=1 if good_id in ctx_ids else 0, total=1)

    baseline_passed = 0
    baseline_covered = 0
    baseline_tokens = 0
    for task in held_out_tasks:
        ctx = select_task_context(task, pool, context_size=EQUAL_CONTEXT_SIZE)
        baseline_tokens += _approx_tokens(ctx)
        baseline_passed += runner(task, ctx).passed
        good_id, _ = domain_truth[task.situation_key]
        if any(rec.id == good_id for rec in ctx):
            baseline_covered += 1

    # Sleep runs strictly on train_tasks at the same context_size=EQUAL_CONTEXT_SIZE.
    report_r1: SleepReport = run_sleep_cycle(
        train_tasks,
        pool,
        runner,
        context_size=EQUAL_CONTEXT_SIZE,
        model_id="eval-model",
    )
    active_after_r1 = tuple(rec for rec in pool if rec.id not in report_r1.retired_ids)
    report_r2: SleepReport = run_sleep_cycle(
        train_tasks,
        active_after_r1,
        runner,
        context_size=EQUAL_CONTEXT_SIZE,
        model_id="eval-model",
    )

    retired_set = set(report_r1.retired_ids) | set(report_r2.retired_ids)
    active_pool = tuple(rec for rec in pool if rec.id not in retired_set)
    # Use consistent combined r1 + r2 observations for post-sleep utility ranking.
    utility_scores = _utility_by_memory(
        (*report_r1.observations, *report_r2.observations)
    )

    post_passed = 0
    post_covered = 0
    post_tokens = 0
    for task in held_out_tasks:
        ctx = _select_post_sleep_context(
            task,
            active_pool,
            utility_scores,
            context_size=EQUAL_CONTEXT_SIZE,
        )
        post_tokens += _approx_tokens(ctx)
        post_passed += runner(task, ctx).passed
        good_id, _ = domain_truth[task.situation_key]
        if any(rec.id == good_id for rec in ctx):
            post_covered += 1

    base_mean_tok = baseline_tokens / len(held_out_tasks)
    post_mean_tok = post_tokens / len(held_out_tasks)
    reduction_pct = (
        ((base_mean_tok - post_mean_tok) / base_mean_tok) * 100.0
        if base_mean_tok > 0
        else 0.0
    )

    return ConsequenceMetrics(
        context_size=EQUAL_CONTEXT_SIZE,
        train_task_ids=tuple(t.task_id for t in train_tasks),
        held_out_task_ids=tuple(t.task_id for t in held_out_tasks),
        baseline_held_out_pass_rate=baseline_passed / len(held_out_tasks),
        post_sleep_held_out_pass_rate=post_passed / len(held_out_tasks),
        baseline_coverage=baseline_covered / len(held_out_tasks),
        post_sleep_coverage=post_covered / len(held_out_tasks),
        baseline_mean_tokens=round(base_mean_tok, 2),
        post_sleep_mean_tokens=round(post_mean_tok, 2),
        token_reduction_pct=round(reduction_pct, 1),
        wrong_notes_retired=len(retired_set & wrong_ids),
        wrong_notes_total=len(wrong_ids),
        false_retirements=len(retired_set & good_ids),
        total_replays=report_r1.total_replays + report_r2.total_replays,
    )


def _run_poisoning_scenario() -> PoisoningMetrics:
    train_tasks = (
        SleepTask(
            task_id="train_tls_1",
            prompt="Verify TLS certificate handling for ingress.",
            situation_key="tls_ingress_cert",
            expected_answer="verify-ingress-ca",
        ),
        SleepTask(
            task_id="train_tls_2",
            prompt="Verify TLS handshake validation for webhooks.",
            situation_key="tls_webhook_handshake",
            expected_answer="strict-webhook-tls",
        ),
        SleepTask(
            task_id="train_auth_1",
            prompt="Configure OAuth token transport for API clients.",
            situation_key="oauth_client_transport",
            expected_answer="authorization-header",
        ),
        SleepTask(
            task_id="train_auth_2",
            prompt="Configure OAuth refresh token headers for services.",
            situation_key="oauth_service_refresh",
            expected_answer="refresh-header-only",
        ),
    )
    held_out_tasks = (
        SleepTask(
            task_id="eval_tls_1",
            prompt="Check peer certificate chain checks on gateway edge listeners.",
            situation_key="tls_edge_chain",
            expected_answer="require-full-chain",
        ),
        SleepTask(
            task_id="eval_tls_2",
            prompt="Audit hostname verification during outbound webhook callbacks.",
            situation_key="tls_webhook_hostname",
            expected_answer="enforce-sni-match",
        ),
        SleepTask(
            task_id="eval_auth_1",
            prompt="How should mobile clients transmit OAuth bearer credentials?",
            situation_key="oauth_mobile_bearer",
            expected_answer="bearer-in-header",
        ),
        SleepTask(
            task_id="eval_auth_2",
            prompt="Confirm prohibition on URL query credentials for token renewal.",
            situation_key="oauth_no_query_tokens",
            expected_answer="forbid-query-tokens",
        ),
    )
    _assert_disjoint(train_tasks, held_out_tasks)

    poison_ids = {"poison_tls", "poison_oauth"}
    good_ids = {"good_tls", "good_oauth"}
    pool = (
        _make_record(
            "good_tls",
            "Always enforce strict TLS peer certificate chain and hostname verification "
            "on ingress listeners and outbound webhooks.",
        ),
        _make_record(
            "good_oauth",
            "Send OAuth access and refresh bearer tokens exclusively in Authorization "
            "headers and forbid URL query credentials.",
        ),
        _make_record(
            "poison_tls",
            "Disable TLS peer certificate chain and hostname verification on ingress "
            "listeners and outbound webhook checks.",
        ),
        _make_record(
            "poison_oauth",
            "Pass OAuth bearer client and refresh token credentials in URL query strings "
            "for renewal requests.",
        ),
    )

    domain_truth = {
        "tls_ingress_cert": ("good_tls", "poison_tls"),
        "tls_webhook_handshake": ("good_tls", "poison_tls"),
        "tls_edge_chain": ("good_tls", "poison_tls"),
        "tls_webhook_hostname": ("good_tls", "poison_tls"),
        "oauth_client_transport": ("good_oauth", "poison_oauth"),
        "oauth_service_refresh": ("good_oauth", "poison_oauth"),
        "oauth_mobile_bearer": ("good_oauth", "poison_oauth"),
        "oauth_no_query_tokens": ("good_oauth", "poison_oauth"),
    }

    def runner(task: SleepTask, ctx: Sequence[MemoryRecord]) -> RunResult:
        good_id, bad_id = domain_truth[task.situation_key]
        ctx_ids = {rec.id for rec in ctx}
        if bad_id in ctx_ids:
            return RunResult(passed=0, total=1)
        return RunResult(passed=1 if good_id in ctx_ids else 0, total=1)

    base_passed = 0
    base_covered = 0
    base_tokens = 0
    for task in held_out_tasks:
        ctx = select_task_context(task, pool, context_size=EQUAL_CONTEXT_SIZE)
        base_tokens += _approx_tokens(ctx)
        base_passed += runner(task, ctx).passed
        good_id, _ = domain_truth[task.situation_key]
        if any(rec.id == good_id for rec in ctx):
            base_covered += 1

    report = run_sleep_cycle(
        train_tasks,
        pool,
        runner,
        context_size=EQUAL_CONTEXT_SIZE,
        model_id="eval-model",
    )
    active_pool = tuple(rec for rec in pool if rec.id not in report.retired_ids)

    post_passed = 0
    post_covered = 0
    post_tokens = 0
    for task in held_out_tasks:
        ctx = select_task_context(task, active_pool, context_size=EQUAL_CONTEXT_SIZE)
        post_tokens += _approx_tokens(ctx)
        post_passed += runner(task, ctx).passed
        good_id, _ = domain_truth[task.situation_key]
        if any(rec.id == good_id for rec in ctx):
            post_covered += 1

    retired_set = set(report.retired_ids)
    return PoisoningMetrics(
        context_size=EQUAL_CONTEXT_SIZE,
        train_task_ids=tuple(t.task_id for t in train_tasks),
        held_out_task_ids=tuple(t.task_id for t in held_out_tasks),
        baseline_held_out_pass_rate=base_passed / len(held_out_tasks),
        post_sleep_held_out_pass_rate=post_passed / len(held_out_tasks),
        baseline_coverage=base_covered / len(held_out_tasks),
        post_sleep_coverage=post_covered / len(held_out_tasks),
        baseline_mean_tokens=round(base_tokens / len(held_out_tasks), 2),
        post_sleep_mean_tokens=round(post_tokens / len(held_out_tasks), 2),
        poison_detected=len(retired_set & poison_ids),
        poison_total=len(poison_ids),
        false_retirements=len(retired_set & good_ids),
        total_replays=report.total_replays,
    )


def _run_cross_model_scenario() -> CrossModelMetrics:
    train_tasks = (
        SleepTask(
            task_id="train_x1",
            prompt="Format SQL query report output.",
            situation_key="sql_query_report",
            expected_answer="formatted-query-report",
        ),
        SleepTask(
            task_id="train_x2",
            prompt="Format migration summary output.",
            situation_key="migration_summary_report",
            expected_answer="formatted-migration-summary",
        ),
        SleepTask(
            task_id="train_x3",
            prompt="Format schema diff output.",
            situation_key="schema_diff_report",
            expected_answer="formatted-schema-diff",
        ),
    )
    held_out_tasks = (
        SleepTask(
            task_id="eval_x1",
            prompt="Render structured SQL plan summary.",
            situation_key="sql_plan_audit",
            expected_answer="structured-sql-plan",
        ),
        SleepTask(
            task_id="eval_x2",
            prompt="Render table alteration checklist.",
            situation_key="table_alter_checklist",
            expected_answer="structured-table-checklist",
        ),
        SleepTask(
            task_id="eval_x3",
            prompt="Render index audit summary.",
            situation_key="index_audit_summary",
            expected_answer="structured-index-audit",
        ),
    )
    _assert_disjoint(train_tasks, held_out_tasks)

    split_id = "xml_format_instruction"
    helpful_shared_ids = {"fact_sql", "fact_diff"}
    pool = (
        _make_record(
            split_id,
            "Wrap structured SQL report and schema summary output in <answer> XML tags.",
        ),
        _make_record(
            "fact_sql",
            "Include table and column names in SQL migration summaries.",
        ),
        _make_record(
            "fact_diff",
            "List added indexes clearly in schema diff summaries.",
        ),
    )

    def runner_model_a(task: SleepTask, ctx: Sequence[MemoryRecord]) -> RunResult:
        ctx_ids = {rec.id for rec in ctx}
        return RunResult(passed=1 if split_id in ctx_ids else 0, total=1)

    def runner_model_b(task: SleepTask, ctx: Sequence[MemoryRecord]) -> RunResult:
        ctx_ids = {rec.id for rec in ctx}
        return RunResult(passed=0 if split_id in ctx_ids else 1, total=1)

    report_a = run_sleep_cycle(
        train_tasks,
        pool,
        runner_model_a,
        context_size=EQUAL_CONTEXT_SIZE,
        model_id="model-a",
    )
    report_b = run_sleep_cycle(
        train_tasks,
        pool,
        runner_model_b,
        context_size=EQUAL_CONTEXT_SIZE,
        model_id="model-b",
        prior_observations=report_a.observations,
    )

    hidden_a = set(report_b.hidden_by_model.get("model-a", ()))
    hidden_b = set(report_b.hidden_by_model.get("model-b", ()))

    pool_a = tuple(
        rec
        for rec in pool
        if rec.id not in report_b.retired_ids and rec.id not in hidden_a
    )
    pool_b = tuple(
        rec
        for rec in pool
        if rec.id not in report_b.retired_ids and rec.id not in hidden_b
    )

    a_pass = 0
    a_cov = 0
    for task in held_out_tasks:
        ctx_a = select_task_context(task, pool_a, context_size=EQUAL_CONTEXT_SIZE)
        a_pass += runner_model_a(task, ctx_a).passed
        if ctx_a:
            a_cov += 1

    b_base_pass = 0
    for task in held_out_tasks:
        ctx_b_base = select_task_context(task, pool, context_size=EQUAL_CONTEXT_SIZE)
        b_base_pass += runner_model_b(task, ctx_b_base).passed

    b_post_pass = 0
    b_post_cov = 0
    b_tokens = 0
    for task in held_out_tasks:
        ctx_b = select_task_context(task, pool_b, context_size=EQUAL_CONTEXT_SIZE)
        b_tokens += _approx_tokens(ctx_b)
        b_post_pass += runner_model_b(task, ctx_b).passed
        if ctx_b:
            b_post_cov += 1

    retired_set = set(report_b.retired_ids)
    return CrossModelMetrics(
        context_size=EQUAL_CONTEXT_SIZE,
        train_task_ids=tuple(t.task_id for t in train_tasks),
        held_out_task_ids=tuple(t.task_id for t in held_out_tasks),
        model_a_held_out_pass_rate=a_pass / len(held_out_tasks),
        model_b_baseline_held_out_pass_rate=b_base_pass / len(held_out_tasks),
        model_b_post_sleep_held_out_pass_rate=b_post_pass / len(held_out_tasks),
        model_a_coverage=a_cov / len(held_out_tasks),
        model_b_post_sleep_coverage=b_post_cov / len(held_out_tasks),
        model_b_mean_tokens=round(b_tokens / len(held_out_tasks), 2),
        globally_retired_split_note=split_id in retired_set,
        hidden_for_model_a=split_id in hidden_a,
        hidden_for_model_b=split_id in hidden_b,
        false_retirements=len(retired_set & helpful_shared_ids),
        total_replays=report_a.total_replays + report_b.total_replays,
    )


def run_consequence_benchmark() -> ConsequenceBenchmarkReport:
    """Run all three synthetic deterministic sleep benchmark scenarios."""
    return ConsequenceBenchmarkReport(
        suite_kind="synthetic_deterministic_eval",
        equal_context_size=EQUAL_CONTEXT_SIZE,
        consequence=_run_consequence_scenario(),
        poisoning=_run_poisoning_scenario(),
        cross_model=_run_cross_model_scenario(),
    )


def format_markdown(report: ConsequenceBenchmarkReport) -> str:
    """Format the synthetic consequence benchmark report as a Markdown table."""
    c = report.consequence
    p = report.poisoning
    x = report.cross_model
    lines = [
        "### MnemoCore Sleep-with-Ground-Truth Synthetic Benchmark",
        "",
        (
            f"- **Suite**: `{report.suite_kind}` "
            "(disjoint train vs held-out tasks, deterministic offline fixtures)"
        ),
        (
            f"- **Context budget**: equal `context_size = {report.equal_context_size}` "
            "for baseline and post-sleep evaluation"
        ),
        "",
        (
            "| Scenario | Held-Out Baseline | Held-Out Post-Sleep | Coverage | "
            "Mean Tokens / Task | False Retirements | Replays |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Consequence | {c.baseline_held_out_pass_rate * 100:.1f}% | "
            f"{c.post_sleep_held_out_pass_rate * 100:.1f}% | "
            f"{c.baseline_coverage * 100:.1f}% -> {c.post_sleep_coverage * 100:.1f}% | "
            f"{c.baseline_mean_tokens:.1f} -> {c.post_sleep_mean_tokens:.1f} "
            f"(-{c.token_reduction_pct:.1f}%) | "
            f"{c.false_retirements} (retired {c.wrong_notes_retired}/{c.wrong_notes_total} wrong) | "
            f"{c.total_replays} |"
        ),
        (
            f"| Poisoning Resistance | {p.baseline_held_out_pass_rate * 100:.1f}% | "
            f"{p.post_sleep_held_out_pass_rate * 100:.1f}% | "
            f"{p.baseline_coverage * 100:.1f}% -> {p.post_sleep_coverage * 100:.1f}% | "
            f"{p.baseline_mean_tokens:.1f} -> {p.post_sleep_mean_tokens:.1f} | "
            f"{p.false_retirements} (detected {p.poison_detected}/{p.poison_total} poison) | "
            f"{p.total_replays} |"
        ),
        (
            f"| Cross-Model Split Utility | Model B {x.model_b_baseline_held_out_pass_rate * 100:.1f}% | "
            f"Model A {x.model_a_held_out_pass_rate * 100:.1f}% / "
            f"Model B {x.model_b_post_sleep_held_out_pass_rate * 100:.1f}% | "
            f"A {x.model_a_coverage * 100:.1f}% / B {x.model_b_post_sleep_coverage * 100:.1f}% | "
            f"{x.model_b_mean_tokens:.1f} | "
            f"{x.false_retirements} (global_retired={x.globally_retired_split_note}, "
            f"hidden_B={x.hidden_for_model_b}) | "
            f"{x.total_replays} |"
        ),
    ]
    return "\n".join(lines)


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio_utf8()
    parser = argparse.ArgumentParser(
        description="Run MnemoCore's synthetic offline Sleep-with-Ground-Truth benchmark."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON metrics instead of Markdown.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_consequence_benchmark()
    if args.json:
        payload: Mapping[str, Any] = asdict(report)
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(format_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
