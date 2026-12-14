"""Counterfactual utility ledger for verified memory credit assignment.

Separates verified counterfactual / deterministic-check evidence from online
task outcome reports:
- Verified outcomes update Beta posteriors across global, model, agent, and
  situation hierarchies, drive per-model hiding, and govern retirement.
- Online outcomes are stored idempotently per ``(scope_key, task_id, source)``
  for observability and receipts, but carry zero ranking weight
  (``ONLINE_RANK_WEIGHT == 0.0``) and never hide or retire a memory.
"""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from .checks import CheckVerdict
from .errors import MemoryNotFoundError, ValidationError
from .models import MemoryScope, utc_now
from .schema import UTILITY_SCHEMA_STATEMENTS

ONLINE_RANK_WEIGHT: float = 0.0
POOL_K: float = 2.0
MAX_OUTCOME_DELTA: float = 100.0
MAX_IMPORTED_TASK_COUNT: int = 10_000
_SQLITE_IN_CHUNK_SIZE: int = 500

_UNRETIRE_OUTCOME = "unretired"
_UNRETIRE_SOURCE = "unretire"
_RANKING_SOURCES = ("counterfactual", "verified_check")


class OutcomeSource(str, Enum):
    """Provenance channel for a recorded memory outcome."""

    COUNTERFACTUAL = "counterfactual"
    VERIFIED_CHECK = "verified_check"
    ONLINE = "online"


def _validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValidationError(f"{name} must be finite")
    return result


def _validate_non_blank(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be a non-empty string")
    return value.strip()


def _normalize_key(value: str | None) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValidationError("context key must be a string")
    return value.strip()


def _utc_iso() -> str:
    return (
        utc_now()
        .astimezone(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _parse_utc_iso(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be a non-empty UTC ISO-8601 string")
    raw = value.strip()
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (ValueError, OverflowError) as error:
        raise ValidationError(
            f"{name} must be a valid timezone-aware ISO-8601 string"
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValidationError(f"{name} must be a timezone-aware ISO-8601 string")
    try:
        return (
            parsed.astimezone(timezone.utc)
            .isoformat(timespec="microseconds")
            .replace("+00:00", "Z")
        )
    except (ValueError, OverflowError) as error:
        raise ValidationError(
            f"{name} must be a valid timezone-aware ISO-8601 string"
        ) from error


def _decode_signed_delta(outcome: str, weight: float, verdict_json: str) -> float:
    try:
        parsed = json.loads(verdict_json)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, dict) and "delta" in parsed:
        raw = parsed["delta"]
        if not isinstance(raw, bool) and isinstance(raw, (int, float)):
            val = float(raw)
            if math.isfinite(val):
                return val
    if outcome == "helped":
        return abs(weight)
    if outcome == "harmed":
        return -abs(weight)
    return 0.0


@dataclass(frozen=True, slots=True)
class UtilityStats:
    """Global utility summary for a single memory."""

    memory_id: str
    cf_helps: float = 0.0
    cf_hurts: float = 0.0
    cf_neutral: int = 0
    online_helps: float = 0.0
    online_hurts: float = 0.0
    distinct_harmful_tasks: int = 0
    retired: bool = False
    retired_reason: str | None = None
    scope_key: str = ""
    dormant: bool = False

    @property
    def alpha(self) -> float:
        return 1.0 + self.cf_helps

    @property
    def beta(self) -> float:
        return 1.0 + self.cf_hurts

    @property
    def cf_trials(self) -> int:
        return round(self.cf_helps + self.cf_hurts) + self.cf_neutral

    @property
    def score(self) -> float:
        """Beta posterior mean over verified outcomes (prior 0.5).

        Online evidence is weighted by ``ONLINE_RANK_WEIGHT`` (``0.0``), so
        unverified online reports are surfaced in receipts without shifting rank.
        """
        helps = self.cf_helps + ONLINE_RANK_WEIGHT * self.online_helps
        hurts = self.cf_hurts + ONLINE_RANK_WEIGHT * self.online_hurts
        return (helps + 1.0) / (helps + hurts + 2.0)


@dataclass(frozen=True, slots=True)
class PrunePolicy:
    """Thresholds for counterfactual retirement, per-model hiding, and dormancy."""

    min_harm: float = 2.0
    max_score_to_retire: float = 0.3
    min_neutral_for_dormant: int = 30
    min_harmful_tasks: int = 2

    def __post_init__(self) -> None:
        min_harm = _validate_finite_float(self.min_harm, "min_harm")
        max_score = _validate_finite_float(
            self.max_score_to_retire, "max_score_to_retire"
        )
        if min_harm < 0.0:
            raise ValidationError("min_harm must be non-negative")
        if not 0.0 <= max_score <= 1.0:
            raise ValidationError("max_score_to_retire must be between 0 and 1")
        if (
            not isinstance(self.min_neutral_for_dormant, int)
            or isinstance(self.min_neutral_for_dormant, bool)
            or self.min_neutral_for_dormant < 1
        ):
            raise ValidationError("min_neutral_for_dormant must be a positive integer")
        if (
            not isinstance(self.min_harmful_tasks, int)
            or isinstance(self.min_harmful_tasks, bool)
            or self.min_harmful_tasks < 1
        ):
            raise ValidationError("min_harmful_tasks must be a positive integer")

    def retire_on_counters(self, helps: float, hurts: float) -> bool:
        """Evaluate counter-based retirement when per-task rows are unavailable."""
        return (
            hurts >= self.min_harm
            and (helps + 1.0) / (helps + hurts + 2.0) <= self.max_score_to_retire
        )

    def retire_on_observations(
        self,
        helpful: int,
        harmful: int,
        harmful_tasks: int,
    ) -> bool:
        """Require at least ``min_harmful_tasks`` distinct harmful tasks and low posterior."""
        return (
            harmful_tasks >= self.min_harmful_tasks
            and (helpful + 1.0) / (helpful + harmful + 2.0) <= self.max_score_to_retire
        )

    def is_dormant(self, stats: UtilityStats) -> bool:
        """Return True when repeated verified trials never changed any outcome."""
        return (
            stats.cf_helps == 0.0
            and stats.cf_hurts == 0.0
            and stats.cf_neutral >= self.min_neutral_for_dormant
        )

    def decide(self, stats: UtilityStats) -> str | None:
        """Counter-only decision helper for memories without task observations."""
        if self.retire_on_counters(stats.cf_helps, stats.cf_hurts):
            return "retire"
        return "dormant" if self.is_dormant(stats) else None


@dataclass(frozen=True, slots=True)
class ContextualUtilityScore:
    """Result of hierarchical Bayesian shrinkage for a memory in context."""

    score: float
    level: str
    evidence_mass: float


def ensure_utility_tables(conn: sqlite3.Connection) -> None:
    """Create the v3 utility tables and indexes if they do not already exist."""
    for statement in UTILITY_SCHEMA_STATEMENTS:
        conn.execute(statement)


class UtilityLedger:
    """Scope-isolated counterfactual utility ledger backed by SQLite."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        ensure_schema: bool = True,
    ) -> None:
        self._conn = conn
        if ensure_schema:
            with self._write_tx():
                ensure_utility_tables(self._conn)

    @contextmanager
    def _write_tx(self) -> Iterator[None]:
        if self._conn.in_transaction:
            sp_name = f"utility_sp_{uuid.uuid4().hex[:12]}"
            self._conn.execute(f"SAVEPOINT {sp_name}")
            try:
                yield
            except BaseException:
                self._conn.execute(f"ROLLBACK TO {sp_name}")
                self._conn.execute(f"RELEASE {sp_name}")
                raise
            else:
                self._conn.execute(f"RELEASE {sp_name}")
            return

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")

    def _scope_key(self, scope: MemoryScope) -> str:
        if not isinstance(scope, MemoryScope):
            raise ValidationError("scope must be a MemoryScope")
        return scope.scope_key

    def _latest_unretire_baseline(
        self,
        scope_key: str,
        memory_id: str,
        model_id: str,
    ) -> tuple[frozenset[str], bool]:
        """Return union of pre-unretire tasks from global and model baselines."""
        target_models = ("",) if not model_id else ("", model_id)
        baseline_tasks: set[str] = set()
        has_baseline = False
        for target in target_models:
            row = self._conn.execute(
                "SELECT verdict_json FROM memory_outcome_observations "
                "WHERE scope_key = ? AND memory_id = ? AND model_id = ? "
                "AND outcome = ? AND source = ? "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (scope_key, memory_id, target, _UNRETIRE_OUTCOME, _UNRETIRE_SOURCE),
            ).fetchone()
            if row is None:
                continue
            has_baseline = True
            try:
                payload = json.loads(row[0])
            except (TypeError, ValueError):
                continue
            raw_tasks = (
                payload.get("baseline_tasks") if isinstance(payload, dict) else None
            )
            if isinstance(raw_tasks, list):
                baseline_tasks.update(str(task_id) for task_id in raw_tasks)
        return frozenset(baseline_tasks), has_baseline

    def _task_observation_summary(
        self,
        scope_key: str,
        memory_id: str,
        *,
        model_id: str | None = None,
    ) -> tuple[int, int, int, bool]:
        """Aggregate signed deltas per task_id for a memory (globally or per model).

        Returns ``(helpful_tasks, harmful_tasks, new_harmful_tasks, has_rows)``.
        When ``model_id`` is ``None``, deltas across all models for the same
        ``task_id`` are summed to one net task outcome so opposing signs on the
        same task never inflate both counters.
        """
        target_model = "" if model_id is None else _normalize_key(model_id)
        baseline_tasks, has_baseline = self._latest_unretire_baseline(
            scope_key, memory_id, target_model
        )
        if model_id is None:
            rows = self._conn.execute(
                "SELECT task_id, outcome, weight, verdict_json "
                "FROM memory_outcome_observations "
                "WHERE scope_key = ? AND memory_id = ? AND source IN (?, ?)",
                (scope_key, memory_id, _RANKING_SOURCES[0], _RANKING_SOURCES[1]),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT task_id, outcome, weight, verdict_json "
                "FROM memory_outcome_observations "
                "WHERE scope_key = ? AND memory_id = ? AND model_id = ? "
                "AND source IN (?, ?)",
                (
                    scope_key,
                    memory_id,
                    target_model,
                    _RANKING_SOURCES[0],
                    _RANKING_SOURCES[1],
                ),
            ).fetchall()

        if not rows and not has_baseline:
            return (0, 0, 0, False)

        task_net: dict[str, float] = {}
        for task_id, outcome, weight, verdict_json in rows:
            delta = _decode_signed_delta(str(outcome), float(weight), str(verdict_json))
            key = str(task_id)
            task_net[key] = task_net.get(key, 0.0) + delta

        helpful_tasks = sum(1 for net in task_net.values() if net > 0.0)
        harmful_tasks = sum(1 for net in task_net.values() if net < 0.0)
        new_harmful_tasks = sum(
            1
            for tid, net in task_net.items()
            if net < 0.0 and tid not in baseline_tasks
        )
        return (helpful_tasks, harmful_tasks, new_harmful_tasks, True)

    def _upsert_context_level(
        self,
        scope_key: str,
        memory_id: str,
        situation_key: str,
        model_id: str,
        agent_id: str,
        delta: float,
        now: str,
    ) -> None:
        alpha_inc = delta if delta > 0.0 else 0.0
        beta_inc = -delta if delta < 0.0 else 0.0
        helped_inc = 1 if delta > 0.0 else 0
        harmed_inc = 1 if delta < 0.0 else 0
        neutral_inc = 1 if delta == 0.0 else 0

        self._conn.execute(
            "INSERT INTO memory_utility_context("
            "memory_id, scope_key, situation_key, model_id, agent_id, "
            "alpha, beta, helped_count, harmed_count, neutral_count, "
            "distinct_harmful_tasks, hidden, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?) "
            "ON CONFLICT(memory_id, scope_key, situation_key, model_id, agent_id) "
            "DO UPDATE SET "
            "alpha = alpha + excluded.alpha - 1.0, "
            "beta = beta + excluded.beta - 1.0, "
            "helped_count = helped_count + excluded.helped_count, "
            "harmed_count = harmed_count + excluded.harmed_count, "
            "neutral_count = neutral_count + excluded.neutral_count, "
            "updated_at = excluded.updated_at",
            (
                memory_id,
                scope_key,
                situation_key,
                model_id,
                agent_id,
                1.0 + alpha_inc,
                1.0 + beta_inc,
                helped_inc,
                harmed_inc,
                neutral_inc,
                now,
            ),
        )

    def record_outcome(
        self,
        scope: MemoryScope,
        memory_id: str,
        task_id: str,
        delta: float,
        *,
        source: OutcomeSource = OutcomeSource.COUNTERFACTUAL,
        situation_key: str = "",
        model_id: str = "",
        agent_id: str = "",
        verdict: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        policy: PrunePolicy | None = None,
    ) -> bool:
        """Record a verified or online outcome atomically inside ``BEGIN IMMEDIATE``.

        Returns ``True`` if the observation was recorded, or ``False`` if it was
        skipped due to idempotency.
        """
        scope_key = self._scope_key(scope)
        mid = _validate_non_blank(memory_id, "memory_id")
        tid = _validate_non_blank(task_id, "task_id")
        delta_val = _validate_finite_float(delta, "delta")
        if abs(delta_val) > MAX_OUTCOME_DELTA:
            raise ValidationError(
                f"delta magnitude must not exceed {MAX_OUTCOME_DELTA}"
            )
        if not isinstance(source, OutcomeSource):
            raise ValidationError("source must be an OutcomeSource")
        sit = _normalize_key(situation_key)
        mod = _normalize_key(model_id)
        agt = _normalize_key(agent_id)
        if idempotency_key is not None:
            idem: str | None = _validate_non_blank(idempotency_key, "idempotency_key")
        elif source is OutcomeSource.ONLINE:
            idem = f"online:{tid}:{mid}"
        else:
            idem = None

        outcome = (
            "helped" if delta_val > 0.0 else "harmed" if delta_val < 0.0 else "neutral"
        )
        weight = abs(delta_val) if delta_val != 0.0 else 1.0
        if verdict is not None and not isinstance(verdict, Mapping):
            raise ValidationError("verdict must be a mapping or None")
        payload: dict[str, Any] = dict(verdict) if verdict is not None else {}
        payload["delta"] = delta_val
        try:
            verdict_json = json.dumps(
                payload, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
        except (TypeError, ValueError) as error:
            raise ValidationError(
                f"verdict must be JSON-serializable with finite values: {error}"
            ) from error
        now = _utc_iso()
        active_policy = PrunePolicy() if policy is None else policy

        with self._write_tx():
            has_memories = (
                self._conn.execute(
                    "SELECT 1 FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'memories'"
                ).fetchone()
                is not None
            )
            if has_memories:
                mem_row = self._conn.execute(
                    "SELECT scope_key FROM memories WHERE id = ?",
                    (mid,),
                ).fetchone()
                if mem_row is None or str(mem_row[0]) != scope_key:
                    raise MemoryNotFoundError(
                        f"memory {mid!r} does not exist in scope {scope_key!r}"
                    )
            owner_row = self._conn.execute(
                "SELECT scope_key FROM memory_utility WHERE memory_id = ?",
                (mid,),
            ).fetchone()
            if owner_row is not None and str(owner_row[0]) != scope_key:
                raise ValidationError(f"memory {mid!r} belongs to a different scope")
            if idem is not None:
                exists = self._conn.execute(
                    "SELECT 1 FROM memory_outcome_observations "
                    "WHERE scope_key = ? AND idempotency_key = ? LIMIT 1",
                    (scope_key, idem),
                ).fetchone()
                if exists is not None:
                    return False

            self._conn.execute(
                "INSERT INTO memory_outcome_observations("
                "id, scope_key, memory_id, task_id, outcome, source, "
                "situation_key, model_id, agent_id, weight, verdict_json, "
                "idempotency_key, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    uuid.uuid4().hex,
                    scope_key,
                    mid,
                    tid,
                    outcome,
                    source.value,
                    sit,
                    mod,
                    agt,
                    weight,
                    verdict_json,
                    idem,
                    now,
                ),
            )

            # Online reports are logged for receipts only; they never touch
            # counterfactual posteriors, hidden flags, or retirement state.
            if source is OutcomeSource.ONLINE:
                return True

            alpha_inc = delta_val if delta_val > 0.0 else 0.0
            beta_inc = -delta_val if delta_val < 0.0 else 0.0
            helped_inc = 1 if delta_val > 0.0 else 0
            harmed_inc = 1 if delta_val < 0.0 else 0
            neutral_inc = 1 if delta_val == 0.0 else 0

            clear_dormant = 1 if delta_val > 0.0 else 0
            _, _, global_new_harmful, _ = self._task_observation_summary(
                scope_key, mid, model_id=None
            )
            self._conn.execute(
                "INSERT INTO memory_utility("
                "memory_id, scope_key, alpha, beta, neutral_count, helped_count, "
                "harmed_count, distinct_harmful_tasks, retrieval_count, "
                "last_outcome_at, retired, retired_reason, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 0, NULL, ?) "
                "ON CONFLICT(memory_id) DO UPDATE SET "
                "alpha = alpha + excluded.alpha - 1.0, "
                "beta = beta + excluded.beta - 1.0, "
                "neutral_count = neutral_count + excluded.neutral_count, "
                "helped_count = helped_count + excluded.helped_count, "
                "harmed_count = harmed_count + excluded.harmed_count, "
                "distinct_harmful_tasks = excluded.distinct_harmful_tasks, "
                "last_outcome_at = excluded.last_outcome_at, "
                "dormant = CASE WHEN ? = 1 THEN 0 ELSE dormant END, "
                "updated_at = excluded.updated_at "
                "WHERE memory_utility.scope_key = excluded.scope_key",
                (
                    mid,
                    scope_key,
                    1.0 + alpha_inc,
                    1.0 + beta_inc,
                    neutral_inc,
                    helped_inc,
                    harmed_inc,
                    global_new_harmful,
                    now,
                    now,
                    clear_dormant,
                ),
            )

            levels: set[tuple[str, str, str]] = set()
            if sit:
                levels.add((sit, "", ""))
            if mod:
                levels.add(("", mod, ""))
                if agt:
                    levels.add(("", mod, agt))
                if sit:
                    levels.add((sit, mod, ""))
                if agt and sit:
                    levels.add((sit, mod, agt))
            for lvl_sit, lvl_mod, lvl_agt in sorted(levels):
                self._upsert_context_level(
                    scope_key, mid, lvl_sit, lvl_mod, lvl_agt, delta_val, now
                )

            if mod:
                m_help, m_harm, m_new_harm, _ = self._task_observation_summary(
                    scope_key, mid, model_id=mod
                )
                should_hide = int(
                    active_policy.retire_on_observations(m_help, m_harm, m_new_harm)
                )
                self._conn.execute(
                    "UPDATE memory_utility_context "
                    "SET distinct_harmful_tasks = ?, hidden = ?, updated_at = ? "
                    "WHERE scope_key = ? AND memory_id = ? "
                    "AND situation_key = '' AND model_id = ? AND agent_id = ''",
                    (m_new_harm, should_hide, now, scope_key, mid, mod),
                )
        return True

    def record_online(
        self,
        scope: MemoryScope,
        task_id: str,
        memory_ids: Sequence[str],
        verdict: CheckVerdict,
        *,
        situation_key: str = "",
        model_id: str = "",
        agent_id: str = "",
    ) -> int:
        """Record an online task verdict idempotently per ``(scope_key, task_id, source)``.

        Online verdicts are shown in receipts only and never affect ranking,
        per-model hiding, or retirement. ``CheckVerdict.REVIEW`` settles nothing
        and leaves the task open. Returns the number of memories settled for the
        task (repeated calls return the originally settled count and credit nothing).
        """
        scope_key = self._scope_key(scope)
        tid = _validate_non_blank(task_id, "task_id")
        if not isinstance(verdict, CheckVerdict):
            raise ValidationError("verdict must be a CheckVerdict")
        if isinstance(memory_ids, (str, bytes, Mapping)) or not isinstance(
            memory_ids, Sequence
        ):
            raise ValidationError("memory_ids must be a sequence of memory IDs")
        sit = _normalize_key(situation_key)
        mod = _normalize_key(model_id)
        agt = _normalize_key(agent_id)
        unique_ids = tuple(
            dict.fromkeys(_validate_non_blank(m, "memory_id") for m in memory_ids)
        )

        with self._write_tx():
            settled_row = self._conn.execute(
                "SELECT COUNT(*) FROM memory_outcome_observations "
                "WHERE scope_key = ? AND task_id = ? AND source = ?",
                (scope_key, tid, OutcomeSource.ONLINE.value),
            ).fetchone()
            existing_count = int(settled_row[0]) if settled_row is not None else 0
            if existing_count > 0:
                return existing_count
            if verdict is CheckVerdict.REVIEW or not unique_ids:
                return 0

            has_memories = (
                self._conn.execute(
                    "SELECT 1 FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'memories'"
                ).fetchone()
                is not None
            )
            for mid in unique_ids:
                if has_memories:
                    mem_row = self._conn.execute(
                        "SELECT scope_key FROM memories WHERE id = ?",
                        (mid,),
                    ).fetchone()
                    if mem_row is None or str(mem_row[0]) != scope_key:
                        raise MemoryNotFoundError(
                            f"memory {mid!r} does not exist in scope {scope_key!r}"
                        )
                owner_row = self._conn.execute(
                    "SELECT scope_key FROM memory_utility WHERE memory_id = ?",
                    (mid,),
                ).fetchone()
                if owner_row is not None and str(owner_row[0]) != scope_key:
                    raise ValidationError(
                        f"memory {mid!r} belongs to a different scope"
                    )

            weight = 1.0 / len(unique_ids)
            signed_delta = weight if verdict is CheckVerdict.ALLOW else -weight
            outcome = "helped" if verdict is CheckVerdict.ALLOW else "harmed"
            now = _utc_iso()
            verdict_json = json.dumps(
                {"delta": signed_delta, "verdict": verdict.value},
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            inserted = 0
            for mid in unique_ids:
                idem = f"online:{tid}:{mid}"
                exists = self._conn.execute(
                    "SELECT 1 FROM memory_outcome_observations "
                    "WHERE scope_key = ? AND idempotency_key = ? LIMIT 1",
                    (scope_key, idem),
                ).fetchone()
                if exists is not None:
                    continue
                self._conn.execute(
                    "INSERT INTO memory_outcome_observations("
                    "id, scope_key, memory_id, task_id, outcome, source, "
                    "situation_key, model_id, agent_id, weight, verdict_json, "
                    "idempotency_key, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        uuid.uuid4().hex,
                        scope_key,
                        mid,
                        tid,
                        outcome,
                        OutcomeSource.ONLINE.value,
                        sit,
                        mod,
                        agt,
                        weight,
                        verdict_json,
                        idem,
                        now,
                    ),
                )
                inserted += 1
        return inserted

    def stats(self, scope: MemoryScope, memory_id: str) -> UtilityStats:
        """Return global utility statistics for ``memory_id`` within ``scope``."""
        scope_key = self._scope_key(scope)
        mid = _validate_non_blank(memory_id, "memory_id")
        row = self._conn.execute(
            "SELECT alpha, beta, neutral_count, distinct_harmful_tasks, "
            "retired, retired_reason, dormant "
            "FROM memory_utility WHERE scope_key = ? AND memory_id = ?",
            (scope_key, mid),
        ).fetchone()
        online_row = self._conn.execute(
            "SELECT "
            "COALESCE(SUM(CASE WHEN outcome = 'helped' THEN weight ELSE 0.0 END), 0.0), "
            "COALESCE(SUM(CASE WHEN outcome = 'harmed' THEN weight ELSE 0.0 END), 0.0) "
            "FROM memory_outcome_observations "
            "WHERE scope_key = ? AND memory_id = ? AND source = ?",
            (scope_key, mid, OutcomeSource.ONLINE.value),
        ).fetchone()
        online_helps = float(online_row[0]) if online_row is not None else 0.0
        online_hurts = float(online_row[1]) if online_row is not None else 0.0

        if row is None:
            return UtilityStats(
                memory_id=mid,
                online_helps=online_helps,
                online_hurts=online_hurts,
                scope_key=scope_key,
            )
        return UtilityStats(
            memory_id=mid,
            cf_helps=max(0.0, float(row[0]) - 1.0),
            cf_hurts=max(0.0, float(row[1]) - 1.0),
            cf_neutral=int(row[2]),
            online_helps=online_helps,
            online_hurts=online_hurts,
            distinct_harmful_tasks=int(row[3]),
            retired=bool(row[4]),
            retired_reason=None if row[5] is None else str(row[5]),
            scope_key=scope_key,
            dormant=bool(row[6]),
        )

    def _context_cell_value(
        self,
        scope_key: str,
        memory_id: str,
        situation_key: str,
        model_id: str,
        agent_id: str,
    ) -> tuple[float, float] | None:
        row = self._conn.execute(
            "SELECT alpha, beta, neutral_count FROM memory_utility_context "
            "WHERE scope_key = ? AND memory_id = ? AND situation_key = ? "
            "AND model_id = ? AND agent_id = ?",
            (scope_key, memory_id, situation_key, model_id, agent_id),
        ).fetchone()
        if row is None:
            return None
        helps = max(0.0, float(row[0]) - 1.0)
        hurts = max(0.0, float(row[1]) - 1.0)
        neutral = int(row[2])
        mass = helps + hurts + neutral
        if mass <= 0.0:
            return None
        val = (helps - hurts) / (mass + 1.0)
        return (val, mass)

    def contextual_utility(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        situation_key: str = "",
        model_id: str = "",
        agent_id: str = "",
        pool_k: float = POOL_K,
    ) -> ContextualUtilityScore:
        """Compute hierarchical Bayesian-shrunk utility in ``[0, 1]`` (prior 0.5).

        Shrinks smoothly along the chain:
        ``global -> situation -> model -> (model, agent) -> (model, situation)
        -> (model, agent, situation)`` with ``pool_k`` pseudo-observations at
        each step so strong parent evidence is preserved while specific context
        evidence takes over as its sample mass grows.
        """
        scope_key = self._scope_key(scope)
        mid = _validate_non_blank(memory_id, "memory_id")
        k_val = _validate_finite_float(pool_k, "pool_k")
        if k_val < 0.0:
            raise ValidationError("pool_k must be non-negative")
        sit = _normalize_key(situation_key)
        mod = _normalize_key(model_id)
        agt = _normalize_key(agent_id)

        global_stats = self.stats(scope, mid)
        global_mass = (
            global_stats.cf_helps + global_stats.cf_hurts + global_stats.cf_neutral
        )
        if global_mass > 0.0:
            v = 2.0 * global_stats.score - 1.0
            level = "global"
            evidence_mass = global_mass
        else:
            v = 0.0
            level = "prior"
            evidence_mass = 0.0

        chain: list[tuple[str, str, str, str]] = []
        if sit:
            chain.append(("situation", sit, "", ""))
        if mod:
            chain.append(("model", "", mod, ""))
            if agt:
                chain.append(("model+agent", "", mod, agt))
            if sit:
                chain.append(("model+situation", sit, mod, ""))
            if agt and sit:
                chain.append(("model+agent+situation", sit, mod, agt))

        for lvl_name, lvl_sit, lvl_mod, lvl_agt in chain:
            cell = self._context_cell_value(scope_key, mid, lvl_sit, lvl_mod, lvl_agt)
            if cell is None:
                continue
            lvl_v, lvl_mass = cell
            denom = lvl_mass + k_val
            v = (lvl_mass * lvl_v + k_val * v) / denom if denom > 0.0 else lvl_v
            level = lvl_name
            evidence_mass += lvl_mass

        score = max(0.0, min(1.0, 0.5 + 0.5 * v))
        return ContextualUtilityScore(
            score=score,
            level=level,
            evidence_mass=evidence_mass,
        )

    def models_helped(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        policy: PrunePolicy | None = None,
    ) -> list[str]:
        """Return models for which verified outcomes show this memory helps."""
        scope_key = self._scope_key(scope)
        mid = _validate_non_blank(memory_id, "memory_id")
        active_policy = PrunePolicy() if policy is None else policy

        model_rows = self._conn.execute(
            "SELECT DISTINCT model_id FROM memory_outcome_observations "
            "WHERE scope_key = ? AND memory_id = ? AND model_id != '' "
            "AND source IN (?, ?)",
            (scope_key, mid, _RANKING_SOURCES[0], _RANKING_SOURCES[1]),
        ).fetchall()
        helped: list[str] = []
        for (raw_model,) in model_rows:
            mod = str(raw_model)
            h, u, _, has_rows = self._task_observation_summary(
                scope_key, mid, model_id=mod
            )
            if (
                has_rows
                and h > 0
                and (h + 1.0) / (h + u + 2.0) > active_policy.max_score_to_retire
            ):
                helped.append(mod)
        return sorted(helped)

    def hidden_for(
        self,
        scope: MemoryScope,
        model_id: str,
        memory_ids: Sequence[str],
        *,
        policy: PrunePolicy | None = None,
    ) -> set[str]:
        """Return IDs from ``memory_ids`` that verified outcomes show harm ``model_id``."""
        scope_key = self._scope_key(scope)
        mod = _normalize_key(model_id)
        if not mod or not memory_ids:
            return set()
        active_policy = PrunePolicy() if policy is None else policy
        hidden: set[str] = set()
        for raw_mid in dict.fromkeys(memory_ids):
            mid = _validate_non_blank(raw_mid, "memory_id")
            h, u, new_harmful, has_rows = self._task_observation_summary(
                scope_key, mid, model_id=mod
            )
            if has_rows:
                if active_policy.retire_on_observations(h, u, new_harmful):
                    hidden.add(mid)
            else:
                ctx_row = self._conn.execute(
                    "SELECT hidden FROM memory_utility_context "
                    "WHERE scope_key = ? AND memory_id = ? "
                    "AND situation_key = '' AND model_id = ? AND agent_id = ''",
                    (scope_key, mid, mod),
                ).fetchone()
                if ctx_row is not None and bool(ctx_row[0]):
                    hidden.add(mid)
        return hidden

    def retired_ids(
        self,
        scope: MemoryScope,
        memory_ids: Sequence[str] | None = None,
    ) -> set[str]:
        """Return globally retired memory IDs in ``scope``."""
        scope_key = self._scope_key(scope)
        if memory_ids is None:
            rows = self._conn.execute(
                "SELECT memory_id FROM memory_utility "
                "WHERE scope_key = ? AND retired = 1",
                (scope_key,),
            ).fetchall()
            return {str(r[0]) for r in rows}
        unique_ids = tuple(
            dict.fromkeys(_validate_non_blank(m, "memory_id") for m in memory_ids)
        )
        if not unique_ids:
            return set()
        result: set[str] = set()
        for start in range(0, len(unique_ids), _SQLITE_IN_CHUNK_SIZE):
            chunk = unique_ids[start : start + _SQLITE_IN_CHUNK_SIZE]
            marks = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT memory_id FROM memory_utility "
                f"WHERE scope_key = ? AND retired = 1 AND memory_id IN ({marks})",
                (scope_key, *chunk),
            ).fetchall()
            result.update(str(r[0]) for r in rows)
        return result

    def dormant_ids(
        self,
        scope: MemoryScope,
        memory_ids: Sequence[str] | None = None,
    ) -> set[str]:
        """Return dormant (inert) memory IDs in ``scope`` (persisted by prune)."""

        scope_key = self._scope_key(scope)
        if memory_ids is None:
            rows = self._conn.execute(
                "SELECT memory_id FROM memory_utility "
                "WHERE scope_key = ? AND dormant = 1",
                (scope_key,),
            ).fetchall()
            return {str(r[0]) for r in rows}
        unique_ids = tuple(
            dict.fromkeys(_validate_non_blank(m, "memory_id") for m in memory_ids)
        )
        if not unique_ids:
            return set()
        result: set[str] = set()
        for start in range(0, len(unique_ids), _SQLITE_IN_CHUNK_SIZE):
            chunk = unique_ids[start : start + _SQLITE_IN_CHUNK_SIZE]
            marks = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT memory_id FROM memory_utility "
                f"WHERE scope_key = ? AND dormant = 1 AND memory_id IN ({marks})",
                (scope_key, *chunk),
            ).fetchall()
            result.update(str(r[0]) for r in rows)
        return result

    def scores_for_scope(
        self,
        scope: MemoryScope,
        memory_ids: Sequence[str],
        *,
        situation_key: str = "",
        model_id: str = "",
        agent_id: str = "",
        pool_k: float = POOL_K,
    ) -> dict[str, float]:
        """Return ``{memory_id: score}`` for passing directly to ``HybridRetriever``."""
        return {
            mid: self.contextual_utility(
                scope,
                mid,
                situation_key=situation_key,
                model_id=model_id,
                agent_id=agent_id,
                pool_k=pool_k,
            ).score
            for mid in dict.fromkeys(memory_ids)
        }

    def prune(
        self,
        scope: MemoryScope,
        *,
        memory_ids: Sequence[str] | None = None,
        policy: PrunePolicy | None = None,
    ) -> dict[str, list[str]]:
        """Retire globally harmful memories and flag inert/dormant ones atomically.

        If a memory is harmful overall but proven helpful for at least one model,
        global retirement is blocked and per-model hiding is updated instead.

        Dormant flags are persisted in ``memory_utility.dormant`` (exposed via
        :meth:`stats` ``.dormant`` and :meth:`dormant_ids`), so they survive
        reopen. Pruning is idempotent: an already-dormant memory that is still
        inert is left untouched and not re-reported; a dormant memory that
        later turns harmful is still retired.
        """
        scope_key = self._scope_key(scope)
        active_policy = PrunePolicy() if policy is None else policy
        retired_out: list[str] = []
        dormant_out: list[str] = []
        now = _utc_iso()

        with self._write_tx():
            if memory_ids is None:
                candidate_ids = [
                    str(r[0])
                    for r in self._conn.execute(
                        "SELECT memory_id FROM memory_utility "
                        "WHERE scope_key = ? AND retired = 0 ORDER BY memory_id",
                        (scope_key,),
                    ).fetchall()
                ]
            else:
                candidate_ids = list(
                    dict.fromkeys(
                        _validate_non_blank(m, "memory_id") for m in memory_ids
                    )
                )

            for mid in candidate_ids:
                st = self.stats(scope, mid)
                if st.retired:
                    continue
                h, u, new_harmful, has_rows = self._task_observation_summary(
                    scope_key, mid, model_id=None
                )
                if has_rows:
                    if active_policy.retire_on_observations(h, u, new_harmful):
                        action: str | None = "retire"
                    elif active_policy.is_dormant(st):
                        action = "dormant"
                    else:
                        action = None
                else:
                    action = active_policy.decide(st)

                if action == "retire":
                    if self.models_helped(scope, mid, policy=active_policy):
                        # Keep globally active; ensure harmful models hide it.
                        model_rows = self._conn.execute(
                            "SELECT DISTINCT model_id FROM memory_outcome_observations "
                            "WHERE scope_key = ? AND memory_id = ? AND model_id != '' "
                            "AND source IN (?, ?)",
                            (
                                scope_key,
                                mid,
                                _RANKING_SOURCES[0],
                                _RANKING_SOURCES[1],
                            ),
                        ).fetchall()
                        for (raw_mod,) in model_rows:
                            mod = str(raw_mod)
                            mh, mu, m_new, m_has = self._task_observation_summary(
                                scope_key, mid, model_id=mod
                            )
                            is_hidden = int(
                                m_has
                                and active_policy.retire_on_observations(mh, mu, m_new)
                            )
                            self._conn.execute(
                                "UPDATE memory_utility_context "
                                "SET hidden = ?, distinct_harmful_tasks = ?, updated_at = ? "
                                "WHERE scope_key = ? AND memory_id = ? "
                                "AND situation_key = '' AND model_id = ? AND agent_id = ''",
                                (is_hidden, m_new, now, scope_key, mid, mod),
                            )
                        continue

                    self._conn.execute(
                        "UPDATE memory_utility "
                        "SET retired = 1, retired_reason = 'counterfactual_harm', "
                        "distinct_harmful_tasks = ?, updated_at = ? "
                        "WHERE scope_key = ? AND memory_id = ?",
                        (new_harmful, now, scope_key, mid),
                    )
                    retired_out.append(mid)
                elif action == "dormant":
                    if not st.dormant:
                        # Idempotent: re-pruning an already-dormant memory is a
                        # no-op (no UPDATE, not re-reported). A dormant memory
                        # can still be retired above if it later turns harmful.
                        self._conn.execute(
                            "UPDATE memory_utility "
                            "SET dormant = 1, updated_at = ? "
                            "WHERE scope_key = ? AND memory_id = ?",
                            (now, scope_key, mid),
                        )
                        dormant_out.append(mid)
                elif st.dormant:
                    self._conn.execute(
                        "UPDATE memory_utility "
                        "SET dormant = 0, updated_at = ? "
                        "WHERE scope_key = ? AND memory_id = ?",
                        (now, scope_key, mid),
                    )

        return {"retire": retired_out, "dormant": dormant_out}

    def unretire(
        self,
        scope: MemoryScope,
        memory_id: str,
        *,
        model_id: str = "",
        policy: PrunePolicy | None = None,
    ) -> None:
        """Reversibly restore a retired (or model-hidden) memory with its history intact.

        Records the set of already-observed tasks at this moment as a baseline so
        re-retiring (or re-hiding for ``model_id``) requires at least
        ``min_harmful_tasks`` *new* distinct harmful tasks. Strictly scoped to
        ``scope`` and ``model_id``: unretiring for one model never alters another
        model's hiding state.
        """
        scope_key = self._scope_key(scope)
        mid = _validate_non_blank(memory_id, "memory_id")
        mod = _normalize_key(model_id)
        if policy is not None and not isinstance(policy, PrunePolicy):
            raise ValidationError("policy must be a PrunePolicy or None")
        now = _utc_iso()

        with self._write_tx():
            if not mod:
                row = self._conn.execute(
                    "SELECT retired FROM memory_utility "
                    "WHERE scope_key = ? AND memory_id = ?",
                    (scope_key, mid),
                ).fetchone()
                if row is None:
                    raise MemoryNotFoundError(
                        f"memory {mid!r} has no utility record in scope"
                    )
                if not bool(row[0]):
                    raise ValidationError(f"memory {mid!r} is not retired")

                task_rows = self._conn.execute(
                    "SELECT DISTINCT task_id FROM memory_outcome_observations "
                    "WHERE scope_key = ? AND memory_id = ? AND source IN (?, ?)",
                    (scope_key, mid, _RANKING_SOURCES[0], _RANKING_SOURCES[1]),
                ).fetchall()
                baseline_tasks = sorted(str(r[0]) for r in task_rows)

                self._conn.execute(
                    "INSERT INTO memory_outcome_observations("
                    "id, scope_key, memory_id, task_id, outcome, source, "
                    "situation_key, model_id, agent_id, weight, verdict_json, "
                    "idempotency_key, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, '', '', '', 0.0, ?, NULL, ?)",
                    (
                        uuid.uuid4().hex,
                        scope_key,
                        mid,
                        f"unretire:{uuid.uuid4().hex}",
                        _UNRETIRE_OUTCOME,
                        _UNRETIRE_SOURCE,
                        json.dumps(
                            {"baseline_tasks": baseline_tasks, "model_id": ""},
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                        now,
                    ),
                )
                self._conn.execute(
                    "UPDATE memory_utility "
                    "SET retired = 0, retired_reason = NULL, dormant = 0, "
                    "distinct_harmful_tasks = 0, unretired_at = ?, updated_at = ? "
                    "WHERE scope_key = ? AND memory_id = ?",
                    (now, now, scope_key, mid),
                )
                self._conn.execute(
                    "UPDATE memory_utility_context "
                    "SET hidden = 0, distinct_harmful_tasks = 0, "
                    "unretired_at = ?, updated_at = ? "
                    "WHERE scope_key = ? AND memory_id = ?",
                    (now, now, scope_key, mid),
                )
            else:
                ctx_row = self._conn.execute(
                    "SELECT hidden FROM memory_utility_context "
                    "WHERE scope_key = ? AND memory_id = ? "
                    "AND situation_key = '' AND model_id = ? AND agent_id = ''",
                    (scope_key, mid, mod),
                ).fetchone()
                is_currently_hidden = (
                    bool(ctx_row[0]) if ctx_row is not None else False
                ) or (mid in self.hidden_for(scope, mod, [mid], policy=policy))
                if ctx_row is None and not is_currently_hidden:
                    raise MemoryNotFoundError(
                        f"memory {mid!r} has no model utility record for {mod!r} in scope"
                    )
                if not is_currently_hidden:
                    raise ValidationError(
                        f"memory {mid!r} is not hidden for model {mod!r}"
                    )

                task_rows = self._conn.execute(
                    "SELECT DISTINCT task_id FROM memory_outcome_observations "
                    "WHERE scope_key = ? AND memory_id = ? AND model_id = ? "
                    "AND source IN (?, ?)",
                    (scope_key, mid, mod, _RANKING_SOURCES[0], _RANKING_SOURCES[1]),
                ).fetchall()
                baseline_tasks = sorted(str(r[0]) for r in task_rows)

                self._conn.execute(
                    "INSERT INTO memory_outcome_observations("
                    "id, scope_key, memory_id, task_id, outcome, source, "
                    "situation_key, model_id, agent_id, weight, verdict_json, "
                    "idempotency_key, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, '', ?, '', 0.0, ?, NULL, ?)",
                    (
                        uuid.uuid4().hex,
                        scope_key,
                        mid,
                        f"unretire:{mod}:{uuid.uuid4().hex}",
                        _UNRETIRE_OUTCOME,
                        _UNRETIRE_SOURCE,
                        mod,
                        json.dumps(
                            {"baseline_tasks": baseline_tasks, "model_id": mod},
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                        now,
                    ),
                )
                self._conn.execute(
                    "UPDATE memory_utility_context "
                    "SET hidden = 0, distinct_harmful_tasks = 0, "
                    "unretired_at = ?, updated_at = ? "
                    "WHERE scope_key = ? AND memory_id = ? "
                    "AND situation_key = '' AND model_id = ? AND agent_id = ''",
                    (now, now, scope_key, mid, mod),
                )

    def export_model_decisions(
        self,
        scope: MemoryScope,
        memory_ids: Sequence[str] | None = None,
        *,
        policy: PrunePolicy | None = None,
    ) -> list[dict[str, Any]]:
        """Export content-free per-``(memory_id, model_id)`` decision summaries.

        Omits raw task content, raw ``task_id`` values, and ``verdict_json`` so
        portable bundles preserve per-model hiding and unretire baselines without
        leaking task history.
        """
        scope_key = self._scope_key(scope)
        active_policy = PrunePolicy() if policy is None else policy
        filter_ids: set[str] | None = None
        if memory_ids is not None:
            filter_ids = {_validate_non_blank(m, "memory_id") for m in memory_ids}
            if not filter_ids:
                return []

        obs_pairs = self._conn.execute(
            "SELECT DISTINCT memory_id, model_id FROM memory_outcome_observations "
            "WHERE scope_key = ? AND model_id != '' AND source IN (?, ?)",
            (scope_key, _RANKING_SOURCES[0], _RANKING_SOURCES[1]),
        ).fetchall()
        ctx_pairs = self._conn.execute(
            "SELECT memory_id, model_id, hidden, unretired_at "
            "FROM memory_utility_context "
            "WHERE scope_key = ? AND model_id != '' "
            "AND situation_key = '' AND agent_id = ''",
            (scope_key,),
        ).fetchall()

        ctx_meta: dict[tuple[str, str], tuple[bool, str | None]] = {}
        pairs: set[tuple[str, str]] = set()
        for raw_mid, raw_mod in obs_pairs:
            mid, mod = str(raw_mid), str(raw_mod)
            if filter_ids is None or mid in filter_ids:
                pairs.add((mid, mod))
        for raw_mid, raw_mod, raw_hidden, raw_unretired in ctx_pairs:
            mid, mod = str(raw_mid), str(raw_mod)
            if filter_ids is None or mid in filter_ids:
                pairs.add((mid, mod))
                ctx_meta[(mid, mod)] = (
                    bool(raw_hidden),
                    None if raw_unretired is None else str(raw_unretired),
                )

        decisions: list[dict[str, Any]] = []
        for mid, mod in sorted(pairs):
            h, u, new_harmful, has_rows = self._task_observation_summary(
                scope_key, mid, model_id=mod
            )
            ctx_hidden, unretired_at = ctx_meta.get((mid, mod), (False, None))
            is_hidden = (
                active_policy.retire_on_observations(h, u, new_harmful)
                if has_rows
                else ctx_hidden
            )
            decisions.append(
                {
                    "memory_id": mid,
                    "model_id": mod,
                    "helpful_tasks": h,
                    "harmful_tasks": u,
                    "baseline_harmful_tasks": max(0, u - new_harmful),
                    "hidden": bool(is_hidden),
                    "unretired_at": unretired_at,
                }
            )
        return decisions

    def import_model_decisions(
        self,
        scope: MemoryScope,
        decisions: Sequence[Mapping[str, Any]],
    ) -> int:
        """Import content-free per-model decision summaries idempotently.

        Synthesizes deterministic ``imported:...`` counterfactual observations
        (empty ``verdict_json``) and updates ``memory_utility_context`` inside
        ``BEGIN IMMEDIATE`` so ``hidden_for()``, ``models_helped()``,
        ``prune()``, ``unretire()``, and subsequent feedback match the source
        ledger. Repeated calls with the same decisions are idempotent.
        """
        scope_key = self._scope_key(scope)
        if not decisions:
            return 0

        validated: list[tuple[str, str, int, int, int, bool, str | None]] = []
        for entry in decisions:
            if not isinstance(entry, Mapping):
                raise ValidationError("each model decision entry must be a mapping")
            mid = _validate_non_blank(entry.get("memory_id"), "memory_id")
            mod = _validate_non_blank(entry.get("model_id"), "model_id")
            helpful = entry.get("helpful_tasks", 0)
            harmful = entry.get("harmful_tasks", 0)
            baseline = entry.get("baseline_harmful_tasks", 0)
            hidden = entry.get("hidden", False)
            unretired_at = entry.get("unretired_at")
            for count_name, count_val in (
                ("helpful_tasks", helpful),
                ("harmful_tasks", harmful),
                ("baseline_harmful_tasks", baseline),
            ):
                if (
                    isinstance(count_val, bool)
                    or not isinstance(count_val, int)
                    or count_val < 0
                ):
                    raise ValidationError(
                        f"{count_name} must be a non-negative integer"
                    )
                if count_val > MAX_IMPORTED_TASK_COUNT:
                    raise ValidationError(
                        f"{count_name} must not exceed {MAX_IMPORTED_TASK_COUNT}"
                    )
            if baseline > harmful:
                raise ValidationError(
                    "baseline_harmful_tasks cannot exceed harmful_tasks"
                )
            if not isinstance(hidden, bool):
                raise ValidationError("hidden must be a boolean")
            normalized_unretired_at: str | None = (
                _parse_utc_iso(unretired_at, "unretired_at")
                if unretired_at is not None
                else None
            )
            validated.append(
                (mid, mod, helpful, harmful, baseline, hidden, normalized_unretired_at)
            )

        now = _utc_iso()
        applied = 0
        with self._write_tx():
            for mid, mod, helpful, harmful, baseline, hidden, unretired_at in validated:
                owner_row = self._conn.execute(
                    "SELECT scope_key FROM memory_utility WHERE memory_id = ?",
                    (mid,),
                ).fetchone()
                if owner_row is not None and str(owner_row[0]) != scope_key:
                    raise ValidationError(
                        f"memory {mid!r} belongs to a different scope"
                    )

                has_native_observations = (
                    self._conn.execute(
                        "SELECT 1 FROM memory_outcome_observations "
                        "WHERE scope_key = ? AND memory_id = ? AND model_id = ? "
                        "AND source IN (?, ?) "
                        "AND (idempotency_key IS NULL "
                        "OR idempotency_key NOT LIKE 'imported_decision:%') "
                        "LIMIT 1",
                        (scope_key, mid, mod, _RANKING_SOURCES[0], _RANKING_SOURCES[1]),
                    ).fetchone()
                    is not None
                )
                if has_native_observations:
                    continue

                self._conn.execute(
                    "INSERT OR IGNORE INTO memory_utility("
                    "memory_id, scope_key, alpha, beta, neutral_count, helped_count, "
                    "harmed_count, distinct_harmful_tasks, retrieval_count, "
                    "last_outcome_at, retired, retired_reason, dormant, "
                    "unretired_at, updated_at) "
                    "VALUES (?, ?, 1.0, 1.0, 0, 0, 0, 0, 0, NULL, 0, NULL, 0, NULL, ?)",
                    (mid, scope_key, now),
                )

                entry_changed = False
                for idx in range(helpful):
                    idem = f"imported_decision:{mid}:{mod}:help:{idx}"
                    exists = self._conn.execute(
                        "SELECT 1 FROM memory_outcome_observations "
                        "WHERE scope_key = ? AND idempotency_key = ? LIMIT 1",
                        (scope_key, idem),
                    ).fetchone()
                    if exists is None:
                        self._conn.execute(
                            "INSERT INTO memory_outcome_observations("
                            "id, scope_key, memory_id, task_id, outcome, source, "
                            "situation_key, model_id, agent_id, weight, verdict_json, "
                            "idempotency_key, created_at) "
                            "VALUES (?, ?, ?, ?, 'helped', ?, '', ?, '', 1.0, '{}', ?, ?)",
                            (
                                uuid.uuid4().hex,
                                scope_key,
                                mid,
                                f"imported:{mid}:{mod}:help:{idx}",
                                OutcomeSource.COUNTERFACTUAL.value,
                                mod,
                                idem,
                                now,
                            ),
                        )
                        entry_changed = True

                for idx in range(harmful):
                    idem = f"imported_decision:{mid}:{mod}:harm:{idx}"
                    exists = self._conn.execute(
                        "SELECT 1 FROM memory_outcome_observations "
                        "WHERE scope_key = ? AND idempotency_key = ? LIMIT 1",
                        (scope_key, idem),
                    ).fetchone()
                    if exists is None:
                        self._conn.execute(
                            "INSERT INTO memory_outcome_observations("
                            "id, scope_key, memory_id, task_id, outcome, source, "
                            "situation_key, model_id, agent_id, weight, verdict_json, "
                            "idempotency_key, created_at) "
                            "VALUES (?, ?, ?, ?, 'harmed', ?, '', ?, '', 1.0, '{}', ?, ?)",
                            (
                                uuid.uuid4().hex,
                                scope_key,
                                mid,
                                f"imported:{mid}:{mod}:harm:{idx}",
                                OutcomeSource.COUNTERFACTUAL.value,
                                mod,
                                idem,
                                now,
                            ),
                        )
                        entry_changed = True

                if baseline > 0 or unretired_at is not None:
                    idem = f"imported_decision:{mid}:{mod}:unretire:{baseline}"
                    exists = self._conn.execute(
                        "SELECT 1 FROM memory_outcome_observations "
                        "WHERE scope_key = ? AND idempotency_key = ? LIMIT 1",
                        (scope_key, idem),
                    ).fetchone()
                    if exists is None:
                        baseline_list = [
                            f"imported:{mid}:{mod}:harm:{idx}"
                            for idx in range(baseline)
                        ]
                        self._conn.execute(
                            "INSERT INTO memory_outcome_observations("
                            "id, scope_key, memory_id, task_id, outcome, source, "
                            "situation_key, model_id, agent_id, weight, verdict_json, "
                            "idempotency_key, created_at) "
                            "VALUES (?, ?, ?, ?, ?, ?, '', ?, '', 0.0, ?, ?, ?)",
                            (
                                uuid.uuid4().hex,
                                scope_key,
                                mid,
                                f"imported:{mid}:{mod}:unretire:{baseline}",
                                _UNRETIRE_OUTCOME,
                                _UNRETIRE_SOURCE,
                                mod,
                                json.dumps(
                                    {"baseline_tasks": baseline_list, "model_id": mod},
                                    sort_keys=True,
                                    separators=(",", ":"),
                                ),
                                idem,
                                unretired_at if unretired_at is not None else now,
                            ),
                        )
                        entry_changed = True

                remaining_harmful = harmful - baseline
                self._conn.execute(
                    "INSERT INTO memory_utility_context("
                    "memory_id, scope_key, situation_key, model_id, agent_id, "
                    "alpha, beta, helped_count, harmed_count, neutral_count, "
                    "distinct_harmful_tasks, hidden, unretired_at, updated_at) "
                    "VALUES (?, ?, '', ?, '', ?, ?, ?, ?, 0, ?, ?, ?, ?) "
                    "ON CONFLICT(memory_id, scope_key, situation_key, model_id, agent_id) "
                    "DO UPDATE SET "
                    "distinct_harmful_tasks = excluded.distinct_harmful_tasks, "
                    "hidden = excluded.hidden, "
                    "unretired_at = COALESCE(excluded.unretired_at, memory_utility_context.unretired_at), "
                    "updated_at = excluded.updated_at",
                    (
                        mid,
                        scope_key,
                        mod,
                        1.0 + float(helpful),
                        1.0 + float(harmful),
                        helpful,
                        harmful,
                        remaining_harmful,
                        int(hidden),
                        unretired_at,
                        now,
                    ),
                )
                if entry_changed:
                    applied += 1

        return applied


__all__ = [
    "MAX_IMPORTED_TASK_COUNT",
    "MAX_OUTCOME_DELTA",
    "ONLINE_RANK_WEIGHT",
    "POOL_K",
    "ContextualUtilityScore",
    "OutcomeSource",
    "PrunePolicy",
    "UtilityLedger",
    "UtilityStats",
    "ensure_utility_tables",
]
