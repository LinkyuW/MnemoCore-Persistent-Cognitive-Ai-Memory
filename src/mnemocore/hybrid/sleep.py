"""Sleep with Ground Truth: deterministic counterfactual memory replay.

Experimental: no shipped surface calls this; it may change or be removed in any minor release (see ``mnemocore.experimental``).

Evaluates candidate memories against reproducible tasks using a pluggable
deterministic verifier (``Runner``) instead of LLM-as-a-judge heuristics.

Three counterfactual probes are evaluated per task:
1. ``leave_one_out``: compares baseline context ``C`` against ``C \\ {m}``.
2. ``add_one``: compares ``[m, *C]`` against ``C`` for memories outside ``C``.
3. ``promotion``: compares ``[m, *(pool \\ {m})]`` against ``pool \\ {m}`` to
   expose misleading notes that only cause failures when competing alongside
   accurate notes.

All ``runner`` invocations are deduplicated per ``(task_id, context_ids)`` and
counted accurately in ``total_replays``. Observations are aggregated per
``(memory_id, task_id, model_id)`` so a single failing task cannot trigger
premature retirement, and memories that help one model while harming another
are hidden per model rather than retired globally.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from mnemocore.agent_memory.models import MemoryRecord, MemoryScope
from mnemocore.hybrid.contracts import ExactScopeError
from mnemocore.hybrid.eligibility import dedupe_latest_revisions, is_retrievable
from mnemocore.hybrid.retrieval import BinaryHDV, lexical_similarity

PROBE_TYPES = frozenset({"leave_one_out", "add_one", "promotion"})
_DELTA_EPSILON = 1e-9

__all__ = [
    "CounterfactualObservation",
    "PROBE_TYPES",
    "PrunePolicy",
    "RunResult",
    "Runner",
    "SleepPrunePolicy",
    "SleepReport",
    "SleepTask",
    "run_sleep_cycle",
    "select_task_context",
    "summarize_sleep_decisions",
]


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_float(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _freeze_mapping(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({str(k): v for k, v in mapping.items()})


@dataclass(frozen=True)
class SleepTask:
    """One reproducible verification task evaluated during a sleep cycle."""

    task_id: str
    prompt: str
    situation_key: str = ""
    expected_answer: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(self.prompt, str):
            raise TypeError("prompt must be a string")
        if not isinstance(self.situation_key, str):
            raise TypeError("situation_key must be a string")
        if not isinstance(self.expected_answer, str):
            raise TypeError("expected_answer must be a string")


@dataclass(frozen=True)
class RunResult:
    """Outcome of running one deterministic task verifier on a memory slice."""

    passed: int
    total: int
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not _is_real_int(self.passed) or self.passed < 0:
            raise ValueError("passed must be a non-negative integer")
        if not _is_real_int(self.total) or self.total < 0:
            raise ValueError("total must be a non-negative integer")
        if self.passed > self.total:
            raise ValueError("passed cannot exceed total")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total > 0 else 0.0

    @property
    def is_pass(self) -> bool:
        return self.total > 0 and self.passed == self.total


@dataclass(frozen=True)
class CounterfactualObservation:
    """Single counterfactual delta measurement for a candidate memory."""

    memory_id: str
    task_id: str
    probe_type: str
    delta: float
    situation_key: str = ""
    model_id: str = ""
    agent_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.memory_id, str) or not self.memory_id:
            raise ValueError("memory_id must be a non-empty string")
        if not isinstance(self.task_id, str) or not self.task_id:
            raise ValueError("task_id must be a non-empty string")
        if self.probe_type not in PROBE_TYPES:
            raise ValueError(
                f"probe_type must be one of {sorted(PROBE_TYPES)}, got {self.probe_type!r}"
            )
        if not _is_real_float(self.delta):
            raise ValueError("delta must be a finite real number")
        object.__setattr__(self, "delta", float(self.delta))
        if not isinstance(self.situation_key, str):
            raise TypeError("situation_key must be a string")
        if not isinstance(self.model_id, str):
            raise TypeError("model_id must be a string")
        if not isinstance(self.agent_id, str):
            raise TypeError("agent_id must be a string")


@dataclass(frozen=True)
class SleepPrunePolicy:
    """Thresholds controlling global retirement, per-model hiding, and dormancy."""

    min_harm: float = 2.0
    max_score_to_retire: float = 0.3
    min_neutral_for_dormant: int = 30
    min_harmful_tasks: int = 2

    def __post_init__(self) -> None:
        if not _is_real_float(self.min_harm) or self.min_harm < 0.0:
            raise ValueError("min_harm must be a non-negative finite number")
        if not _is_real_float(self.max_score_to_retire) or not (
            0.0 <= self.max_score_to_retire <= 1.0
        ):
            raise ValueError("max_score_to_retire must be in [0.0, 1.0]")
        if (
            not _is_real_int(self.min_neutral_for_dormant)
            or self.min_neutral_for_dormant < 1
        ):
            raise ValueError("min_neutral_for_dormant must be a positive integer")
        if not _is_real_int(self.min_harmful_tasks) or self.min_harmful_tasks < 1:
            raise ValueError("min_harmful_tasks must be a positive integer")


PrunePolicy = SleepPrunePolicy


@dataclass(frozen=True)
class SleepReport:
    """Aggregate report emitted by ``run_sleep_cycle``."""

    tasks_evaluated: int
    candidates_evaluated: int
    total_replays: int
    observations: tuple[CounterfactualObservation, ...]
    retired_ids: tuple[str, ...]
    hidden_by_model: Mapping[str, tuple[str, ...]]
    dormant_ids: tuple[str, ...]
    failed_task_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "observations", tuple(self.observations))
        object.__setattr__(self, "retired_ids", tuple(self.retired_ids))
        object.__setattr__(self, "dormant_ids", tuple(self.dormant_ids))
        object.__setattr__(self, "failed_task_ids", tuple(self.failed_task_ids))
        frozen_hidden = {
            str(model): tuple(ids) for model, ids in self.hidden_by_model.items()
        }
        object.__setattr__(self, "hidden_by_model", MappingProxyType(frozen_hidden))


Runner = Callable[[SleepTask, Sequence[MemoryRecord]], RunResult]


def _validate_and_filter_pool(
    pool: Sequence[MemoryRecord],
    *,
    scope: MemoryScope | None = None,
) -> list[MemoryRecord]:
    """Validate exact-scope uniformity, deduplicate keeping latest, and filter retrievable."""
    if scope is not None and not isinstance(scope, MemoryScope):
        raise TypeError("scope must be a MemoryScope or None")

    expected_scope_key: str | None = scope.scope_key if scope is not None else None
    validated: list[MemoryRecord] = []
    for record in pool:
        if not isinstance(record, MemoryRecord):
            raise TypeError("pool must contain MemoryRecord instances")
        rec_scope_key = record.scope.scope_key
        if expected_scope_key is None:
            expected_scope_key = rec_scope_key
        elif rec_scope_key != expected_scope_key:
            raise ExactScopeError(
                "pool records must belong to a single exact MemoryScope"
            )
        validated.append(record)

    # Keep the latest revision per ID so status transitions (e.g. QUARANTINED)
    # supersede earlier snapshots before eligibility filtering, independent of
    # the order the pool was supplied in.
    deduped = dedupe_latest_revisions(validated)
    return [record for record in deduped.values() if is_retrievable(record)]


def _rank_task_context(
    task: SleepTask,
    eligible_pool: Sequence[MemoryRecord],
    *,
    context_size: int,
    pool_vectors: Mapping[str, int] | None = None,
) -> tuple[MemoryRecord, ...]:
    if not eligible_pool:
        return ()

    query_vec = BinaryHDV.encode(task.prompt)

    scored: list[tuple[float, str, MemoryRecord]] = []
    for record in eligible_pool:
        lex = lexical_similarity(task.prompt, record.content)
        rec_vec = (
            pool_vectors[record.id]
            if pool_vectors is not None and record.id in pool_vectors
            else BinaryHDV.encode(record.content)
        )
        hdv = BinaryHDV.similarity_from_vectors(query_vec, rec_vec)
        score = 0.5 * lex + 0.5 * hdv
        scored.append((-score, record.id, record))

    scored.sort(key=lambda item: (item[0], item[1]))
    return tuple(item[2] for item in scored[:context_size])


def select_task_context(
    task: SleepTask,
    pool: Sequence[MemoryRecord],
    *,
    context_size: int = 3,
    pool_vectors: Mapping[str, int] | None = None,
    scope: MemoryScope | None = None,
) -> tuple[MemoryRecord, ...]:
    """Deterministically rank ``pool`` for ``task.prompt`` and take top ``context_size``."""
    if not _is_real_int(context_size) or context_size < 1:
        raise ValueError("context_size must be a positive integer")
    if scope is not None and not isinstance(scope, MemoryScope):
        raise TypeError("scope must be a MemoryScope or None")
    if not pool:
        return ()

    eligible_pool = _validate_and_filter_pool(pool, scope=scope)
    return _rank_task_context(
        task,
        eligible_pool,
        context_size=context_size,
        pool_vectors=pool_vectors,
    )


def _resolve_policy(prune_policy: Any | None) -> SleepPrunePolicy:
    if prune_policy is None:
        return SleepPrunePolicy()
    if isinstance(prune_policy, SleepPrunePolicy):
        return prune_policy
    return SleepPrunePolicy(
        min_harm=float(getattr(prune_policy, "min_harm", 2.0)),
        max_score_to_retire=float(getattr(prune_policy, "max_score_to_retire", 0.3)),
        min_neutral_for_dormant=int(
            getattr(prune_policy, "min_neutral_for_dormant", 30)
        ),
        min_harmful_tasks=int(getattr(prune_policy, "min_harmful_tasks", 2)),
    )


def _beta_posterior(helps: int, hurts: int) -> float:
    return (helps + 1.0) / (helps + hurts + 2.0)


def summarize_sleep_decisions(
    observations: Iterable[CounterfactualObservation],
    *,
    prune_policy: Any | None = None,
) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]], tuple[str, ...]]:
    """Aggregate counterfactual deltas per ``(memory_id, task_id, model_id)`` and prune.

    Returns ``(retired_ids, hidden_by_model, dormant_ids)``.
    """
    policy = _resolve_policy(prune_policy)

    # Aggregate net delta per (memory_id, model_id, task_id) so multiple probes
    # on the same task count as a single task verdict.
    task_deltas_by_model: dict[tuple[str, str, str], float] = {}
    task_deltas_global: dict[tuple[str, str], float] = {}
    all_memory_ids: set[str] = set()
    all_models: set[str] = set()

    for obs in observations:
        all_memory_ids.add(obs.memory_id)
        all_models.add(obs.model_id)
        mkey = (obs.memory_id, obs.model_id, obs.task_id)
        task_deltas_by_model[mkey] = task_deltas_by_model.get(mkey, 0.0) + obs.delta
        gkey = (obs.memory_id, obs.task_id)
        task_deltas_global[gkey] = task_deltas_global.get(gkey, 0.0) + obs.delta

    # Track per-(memory, model) stats
    model_stats: dict[tuple[str, str], dict[str, Any]] = {}
    for (mem_id, model_id, _task_id), net_delta in task_deltas_by_model.items():
        stats = model_stats.setdefault(
            (mem_id, model_id),
            {"helps": 0, "hurts": 0, "neutral": 0, "harm_amount": 0.0},
        )
        if net_delta > _DELTA_EPSILON:
            stats["helps"] += 1
        elif net_delta < -_DELTA_EPSILON:
            stats["hurts"] += 1
            stats["harm_amount"] += min(1.0, abs(net_delta))
        else:
            stats["neutral"] += 1

    # Track global per-memory stats across distinct tasks
    global_stats: dict[str, dict[str, Any]] = {}
    for (mem_id, _task_id), net_delta in task_deltas_global.items():
        stats = global_stats.setdefault(
            mem_id,
            {"helps": 0, "hurts": 0, "neutral": 0, "harm_amount": 0.0},
        )
        if net_delta > _DELTA_EPSILON:
            stats["helps"] += 1
        elif net_delta < -_DELTA_EPSILON:
            stats["hurts"] += 1
            stats["harm_amount"] += min(1.0, abs(net_delta))
        else:
            stats["neutral"] += 1

    models_helped_by_memory: dict[str, set[str]] = {
        mid: set() for mid in all_memory_ids
    }
    for (mem_id, model_id), stats in model_stats.items():
        if stats["helps"] > 0:
            models_helped_by_memory.setdefault(mem_id, set()).add(model_id)

    retired: list[str] = []
    dormant: list[str] = []
    hidden_by_model: dict[str, list[str]] = {}

    for mem_id in sorted(all_memory_ids):
        helped_models = models_helped_by_memory.get(mem_id, set())

        # Per-model harm evaluation: hide per-model when helped_models has another model,
        # or collect candidates eligible for global retirement.
        harmed_models_failing_threshold: list[str] = []
        for model_id in sorted(all_models):
            m_stats = model_stats.get((mem_id, model_id))
            if m_stats is None:
                continue
            posterior = _beta_posterior(m_stats["helps"], m_stats["hurts"])
            if (
                m_stats["hurts"] >= policy.min_harmful_tasks
                and m_stats["harm_amount"] >= policy.min_harm - _DELTA_EPSILON
                and posterior <= policy.max_score_to_retire
            ):
                harmed_models_failing_threshold.append(model_id)

        other_models_helped = bool(helped_models - set(harmed_models_failing_threshold))

        g_stats = global_stats.get(
            mem_id, {"helps": 0, "hurts": 0, "neutral": 0, "harm_amount": 0.0}
        )
        g_posterior = _beta_posterior(g_stats["helps"], g_stats["hurts"])
        globally_harmful = (
            g_stats["hurts"] >= policy.min_harmful_tasks
            and g_stats["harm_amount"] >= policy.min_harm - _DELTA_EPSILON
            and g_posterior <= policy.max_score_to_retire
        )

        if other_models_helped:
            # Never globally retire a memory that actively helped another model.
            for model_id in harmed_models_failing_threshold:
                hidden_by_model.setdefault(model_id, []).append(mem_id)
        elif globally_harmful or harmed_models_failing_threshold:
            retired.append(mem_id)
        elif (
            g_stats["helps"] == 0
            and g_stats["hurts"] == 0
            and g_stats["neutral"] >= policy.min_neutral_for_dormant
        ):
            dormant.append(mem_id)

    sorted_hidden = {
        model_id: tuple(sorted(ids))
        for model_id, ids in sorted(hidden_by_model.items())
    }
    return tuple(retired), sorted_hidden, tuple(dormant)


def run_sleep_cycle(
    tasks: Sequence[SleepTask],
    pool: Sequence[MemoryRecord],
    runner: Runner,
    *,
    scope: MemoryScope | None = None,
    context_size: int = 3,
    model_id: str = "",
    agent_id: str = "",
    prune_policy: Any | None = None,
    on_observation: Callable[[CounterfactualObservation], Any] | None = None,
    prior_observations: Iterable[CounterfactualObservation] = (),
    max_promotion_candidates: int = 32,
    continue_on_error: bool = False,
) -> SleepReport:
    """Evaluate candidate memories over deterministic tasks via 3 counterfactual probes.

    Probes per ``task``:
    - ``leave_one_out`` for every ``m`` in baseline ``C``: ``run(C) - run(C \\ {m})``.
    - ``add_one`` for every ``m`` in ``pool \\ C``: ``run([m, *C]) - run(C)``.
    - ``promotion`` for every ``m`` in the bounded promotion pool (capped at
      ``max_promotion_candidates`` top-ranked records when ``len(pool)`` exceeds
      the cap): ``run([m, *(promo_pool \\ {m})]) - run(promo_pool \\ {m})``.

    All ``runner`` invocations are deduplicated by ``(task_id, prompt_hash, tuple(r.id for r in ctx))``
    within each cycle, and ``total_replays`` reports the exact count of ``runner`` calls.
    When ``continue_on_error=True``, runner exceptions on an individual task are
    recorded in :attr:`SleepReport.failed_task_ids` without aborting the remaining tasks.
    """
    if scope is not None and not isinstance(scope, MemoryScope):
        raise TypeError("scope must be a MemoryScope or None")
    if not _is_real_int(context_size) or context_size < 1:
        raise ValueError("context_size must be a positive integer")
    if not _is_real_int(max_promotion_candidates) or max_promotion_candidates < 1:
        raise ValueError("max_promotion_candidates must be a positive integer")
    if not isinstance(continue_on_error, bool):
        raise TypeError("continue_on_error must be a bool")
    if not isinstance(model_id, str):
        raise TypeError("model_id must be a string")
    if not isinstance(agent_id, str):
        raise TypeError("agent_id must be a string")
    if not callable(runner):
        raise TypeError("runner must be callable")

    unique_pool = _validate_and_filter_pool(pool, scope=scope)

    task_list = tuple(tasks)
    for task in task_list:
        if not isinstance(task, SleepTask):
            raise TypeError("tasks must contain SleepTask instances")

    prior_list = tuple(prior_observations)
    for obs in prior_list:
        if not isinstance(obs, CounterfactualObservation):
            raise TypeError(
                "prior_observations must contain CounterfactualObservation instances"
            )

    if not task_list or not unique_pool:
        retired_ids, hidden_by_model, dormant_ids = summarize_sleep_decisions(
            prior_list, prune_policy=prune_policy
        )
        return SleepReport(
            tasks_evaluated=len(task_list),
            candidates_evaluated=len(unique_pool),
            total_replays=0,
            observations=(),
            retired_ids=retired_ids,
            hidden_by_model=hidden_by_model,
            dormant_ids=dormant_ids,
        )

    pool_vectors = {rec.id: BinaryHDV.encode(rec.content) for rec in unique_pool}
    replay_cache: dict[tuple[str, str, tuple[str, ...]], RunResult] = {}
    total_replays = 0

    def evaluate_slice(
        task: SleepTask, prompt_digest: str, ctx: Sequence[MemoryRecord]
    ) -> RunResult:
        nonlocal total_replays
        ctx_tuple = tuple(ctx)
        cache_key = (task.task_id, prompt_digest, tuple(r.id for r in ctx_tuple))
        cached = replay_cache.get(cache_key)
        if cached is not None:
            return cached
        result = runner(task, ctx_tuple)
        if not isinstance(result, RunResult):
            raise TypeError("runner must return a RunResult")
        replay_cache[cache_key] = result
        total_replays += 1
        return result

    observations: list[CounterfactualObservation] = []
    failed_task_ids: list[str] = []

    def _run_task(task: SleepTask) -> list[CounterfactualObservation]:
        task_obs: list[CounterfactualObservation] = []
        prompt_digest = hashlib.sha256(
            f"{task.prompt}\x00{task.situation_key}\x00{task.expected_answer}".encode(
                "utf-8"
            )
        ).hexdigest()

        def record_obs(memory_id: str, probe_type: str, delta: float) -> None:
            task_obs.append(
                CounterfactualObservation(
                    memory_id=memory_id,
                    task_id=task.task_id,
                    probe_type=probe_type,
                    delta=delta,
                    situation_key=task.situation_key,
                    model_id=model_id,
                    agent_id=agent_id,
                )
            )

        # Score unique_pool once per task to obtain both baseline_ctx and any
        # capped promotion pool without double-scoring the entire pool.
        need_promo_ranking = len(unique_pool) > max_promotion_candidates
        rank_limit = (
            max(context_size, max_promotion_candidates)
            if need_promo_ranking
            else context_size
        )
        ranked_ctx = _rank_task_context(
            task,
            unique_pool,
            context_size=rank_limit,
            pool_vectors=pool_vectors,
        )
        baseline_ctx = ranked_ctx[:context_size]
        baseline_ids = {rec.id for rec in baseline_ctx}
        baseline_res = evaluate_slice(task, prompt_digest, baseline_ctx)
        baseline_rate = baseline_res.pass_rate

        # 1. Leave-one-out probe on every memory in baseline C.
        for candidate in baseline_ctx:
            without_ctx = [rec for rec in baseline_ctx if rec.id != candidate.id]
            without_res = evaluate_slice(task, prompt_digest, without_ctx)
            record_obs(
                candidate.id,
                "leave_one_out",
                baseline_rate - without_res.pass_rate,
            )

        # 2. Add-one probe on every memory in pool \ C.
        for candidate in unique_pool:
            if candidate.id in baseline_ids:
                continue
            added_ctx = (candidate, *baseline_ctx)
            added_res = evaluate_slice(task, prompt_digest, added_ctx)
            record_obs(
                candidate.id,
                "add_one",
                added_res.pass_rate - baseline_rate,
            )

        # 3. Promotion probe across the bounded promotion pool:
        # [m, *(promo_pool \ {m})] vs (promo_pool \ {m}).
        if need_promo_ranking:
            promo_pool: Sequence[MemoryRecord] = ranked_ctx[:max_promotion_candidates]
        else:
            promo_pool = unique_pool
        for candidate in promo_pool:
            others = [rec for rec in promo_pool if rec.id != candidate.id]
            promoted_ctx = (candidate, *others)
            promoted_res = evaluate_slice(task, prompt_digest, promoted_ctx)
            others_res = evaluate_slice(task, prompt_digest, others)
            record_obs(
                candidate.id,
                "promotion",
                promoted_res.pass_rate - others_res.pass_rate,
            )
        return task_obs

    for task in task_list:
        try:
            task_obs = _run_task(task)
        except Exception:
            if not continue_on_error:
                raise
            failed_task_ids.append(task.task_id)
            continue
        for obs in task_obs:
            observations.append(obs)
            if on_observation is not None:
                on_observation(obs)

    retired_ids, hidden_by_model, dormant_ids = summarize_sleep_decisions(
        (*prior_list, *observations), prune_policy=prune_policy
    )
    return SleepReport(
        tasks_evaluated=len(task_list) - len(failed_task_ids),
        candidates_evaluated=len(unique_pool),
        total_replays=total_replays,
        observations=tuple(observations),
        retired_ids=retired_ids,
        hidden_by_model=hidden_by_model,
        dormant_ids=dormant_ids,
        failed_task_ids=tuple(failed_task_ids),
    )
