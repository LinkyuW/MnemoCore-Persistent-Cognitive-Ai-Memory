"""Conformal Risk Control threshold calibration for MnemoCore hybrid retrieval.

Experimental: no shipped surface calls this; it may change or be removed in any minor release (see ``mnemocore.experimental``).

Implements split-conformal risk control (Angelopoulos et al., ICLR 2024) over
a fixed deterministic threshold grid for bounded false-acceptance loss:

    L_i(t) = 1[score_i >= t and not sufficient_i]

Because L_i(t) is bounded in [0, 1] and monotone non-increasing in t, picking
the smallest threshold t on a fixed calibration-independent grid satisfying

    (sum_i L_i(t) + 1) / (n + 1) <= alpha

controls expected false-acceptance risk at level alpha in finite samples over
exchangeable calibration and test queries.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

DEFAULT_THRESHOLD_GRID: tuple[float, ...] = tuple(i / 100.0 for i in range(101))

__all__ = [
    "ConformalCalibrationSample",
    "ConformalThresholdResult",
    "DEFAULT_THRESHOLD_GRID",
    "apply_conformal_gate",
    "calibrate_conformal_threshold",
]


def _validate_finite_real(value: object, name: str) -> float:
    """Validate that a numeric parameter is a finite real number (not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    return numeric


@dataclass(frozen=True)
class ConformalCalibrationSample:
    """Single labeled calibration query for conformal threshold calibration."""

    score: float
    sufficient: bool
    query_id: str | None = None

    def __post_init__(self) -> None:
        numeric_score = _validate_finite_real(self.score, "score")
        object.__setattr__(self, "score", numeric_score)
        if not isinstance(self.sufficient, bool):
            raise TypeError("sufficient must be a bool")
        if self.query_id is not None and not isinstance(self.query_id, str):
            raise TypeError("query_id must be a str or None")


@dataclass(frozen=True)
class ConformalThresholdResult:
    """Result of conformal risk control threshold calibration."""

    threshold: float | None
    abstain_all: bool
    alpha: float
    empirical_risk: float
    finite_sample_upper_bound: float
    accepted_coverage: float
    conditional_error_rate: float
    sample_count: int

    def __post_init__(self) -> None:
        alpha_val = _validate_finite_real(self.alpha, "alpha")
        if not 0.0 < alpha_val < 1.0:
            raise ValueError("alpha must be strictly between 0 and 1")
        object.__setattr__(self, "alpha", alpha_val)

        if not isinstance(self.abstain_all, bool):
            raise TypeError("abstain_all must be a bool")
        if self.abstain_all:
            if self.threshold is not None:
                raise ValueError("threshold must be None when abstain_all is True")
        elif self.threshold is None:
            raise ValueError("threshold cannot be None when abstain_all is False")
        else:
            object.__setattr__(
                self,
                "threshold",
                _validate_finite_real(self.threshold, "threshold"),
            )

        for rate_name in (
            "empirical_risk",
            "finite_sample_upper_bound",
            "accepted_coverage",
            "conditional_error_rate",
        ):
            rate_val = _validate_finite_real(getattr(self, rate_name), rate_name)
            if not 0.0 <= rate_val <= 1.0:
                raise ValueError(f"{rate_name} must be between 0 and 1")
            object.__setattr__(self, rate_name, rate_val)

        if isinstance(self.sample_count, bool) or not isinstance(
            self.sample_count, int
        ):
            raise TypeError("sample_count must be an int")
        if self.sample_count < 0:
            raise ValueError("sample_count must be non-negative")


def _normalize_grid(grid: Iterable[float | None] | None) -> tuple[float, ...]:
    """Validate and sort unique finite grid thresholds in ascending order.

    ``None`` and ``+inf`` represent the ``abstain_all`` sentinel, which is
    always handled implicitly as the fallback upper bound of the grid.
    """
    if grid is None:
        return DEFAULT_THRESHOLD_GRID

    finite_thresholds: set[float] = set()
    saw_any = False
    for entry in grid:
        saw_any = True
        if entry is None:
            continue
        if isinstance(entry, bool) or not isinstance(entry, (int, float)):
            raise TypeError("grid entries must be finite numbers, +inf, or None")
        value = float(entry)
        if math.isnan(value) or value == float("-inf"):
            raise ValueError("grid entries cannot be NaN or -inf")
        if value == float("inf"):
            continue
        finite_thresholds.add(value)

    if not saw_any:
        raise ValueError("grid must not be empty")

    return tuple(sorted(finite_thresholds))


def calibrate_conformal_threshold(
    samples: Iterable[ConformalCalibrationSample],
    *,
    alpha: float = 0.05,
    grid: Iterable[float | None] | None = None,
) -> ConformalThresholdResult:
    """Calibrate the smallest threshold meeting the finite-sample risk bound.

    Evaluates a fixed deterministic threshold grid (plus the ``abstain_all``
    sentinel ``None`` / ``+inf``) and selects the smallest finite threshold
    ``t`` satisfying ``(sum(L_i(t)) + 1) / (n + 1) <= alpha``, where
    ``L_i(t) = 1[score_i >= t and not sufficient_i]``.

    Returns ``abstain_all=True, threshold=None`` when ``n < ceil(1 / alpha) - 1``
    (equivalently ``1 / (n + 1) > alpha``) or when no finite threshold in the
    grid satisfies the bound.
    """
    alpha_val = _validate_finite_real(alpha, "alpha")
    if not 0.0 < alpha_val < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")

    sample_list = tuple(samples)
    for item in sample_list:
        if not isinstance(item, ConformalCalibrationSample):
            raise TypeError("samples must contain ConformalCalibrationSample instances")

    sorted_grid = _normalize_grid(grid)
    n = len(sample_list)
    alpha_frac = Fraction(str(alpha_val))

    # Minimum feasible finite-sample upper bound is 1 / (n + 1) (at zero errors).
    # Whenever n < ceil(1 / alpha) - 1, even L_i = 0 everywhere exceeds alpha.
    if n == 0 or Fraction(1, n + 1) > alpha_frac:
        return ConformalThresholdResult(
            threshold=None,
            abstain_all=True,
            alpha=alpha_val,
            empirical_risk=0.0,
            finite_sample_upper_bound=1.0 / (n + 1),
            accepted_coverage=0.0,
            conditional_error_rate=0.0,
            sample_count=n,
        )

    # Sort samples once by score ascending and sweep monotonically across
    # sorted_grid in O(N log N + |grid|) total time, checking the finite-sample
    # bound with exact rational arithmetic to eliminate float rounding drift.
    ordered_samples = sorted(sample_list, key=lambda s: s.score)
    ptr = 0
    accepted_count = n
    false_accept_count = sum(1 for sample in ordered_samples if not sample.sufficient)

    for threshold in sorted_grid:
        while ptr < n and ordered_samples[ptr].score < threshold:
            accepted_count -= 1
            if not ordered_samples[ptr].sufficient:
                false_accept_count -= 1
            ptr += 1

        if Fraction(false_accept_count + 1, n + 1) <= alpha_frac:
            upper_bound = (false_accept_count + 1) / (n + 1)
            empirical_risk = false_accept_count / n
            accepted_coverage = accepted_count / n
            conditional_error_rate = (
                false_accept_count / accepted_count if accepted_count > 0 else 0.0
            )
            return ConformalThresholdResult(
                threshold=threshold,
                abstain_all=False,
                alpha=alpha_val,
                empirical_risk=empirical_risk,
                finite_sample_upper_bound=upper_bound,
                accepted_coverage=accepted_coverage,
                conditional_error_rate=conditional_error_rate,
                sample_count=n,
            )

    return ConformalThresholdResult(
        threshold=None,
        abstain_all=True,
        alpha=alpha_val,
        empirical_risk=0.0,
        finite_sample_upper_bound=1.0 / (n + 1),
        accepted_coverage=0.0,
        conditional_error_rate=0.0,
        sample_count=n,
    )


def apply_conformal_gate(score: float, calibration: ConformalThresholdResult) -> bool:
    """Return True if ``score`` is accepted by the calibrated conformal gate."""
    if not isinstance(calibration, ConformalThresholdResult):
        raise TypeError("calibration must be a ConformalThresholdResult")
    numeric_score = _validate_finite_real(score, "score")
    if calibration.abstain_all or calibration.threshold is None:
        return False
    return numeric_score >= calibration.threshold
