"""Unit tests for v3.3 Conformal Risk Control threshold calibration."""

from __future__ import annotations

import dataclasses
import random

import pytest

from mnemocore.hybrid.conformal import (
    DEFAULT_THRESHOLD_GRID,
    ConformalCalibrationSample,
    ConformalThresholdResult,
    apply_conformal_gate,
    calibrate_conformal_threshold,
)


def test_small_n_abstain_all_safety() -> None:
    """When n < ceil(1/alpha) - 1, calibration must always abstain."""
    empty_result = calibrate_conformal_threshold([], alpha=0.05)
    assert empty_result.abstain_all is True
    assert empty_result.threshold is None
    assert empty_result.sample_count == 0
    assert empty_result.accepted_coverage == 0.0
    assert empty_result.conditional_error_rate == 0.0
    assert empty_result.finite_sample_upper_bound == pytest.approx(1.0)

    # For alpha=0.05, ceil(1/0.05) - 1 = 19. Even 18 perfect samples must abstain.
    perfect_18 = [
        ConformalCalibrationSample(score=1.0, sufficient=True, query_id=f"q{i}")
        for i in range(18)
    ]
    res_18 = calibrate_conformal_threshold(perfect_18, alpha=0.05)
    assert res_18.abstain_all is True
    assert res_18.threshold is None
    assert res_18.sample_count == 18
    assert res_18.empirical_risk == 0.0
    assert res_18.accepted_coverage == 0.0
    assert res_18.conditional_error_rate == 0.0
    assert res_18.finite_sample_upper_bound == pytest.approx(1.0 / 19.0)
    assert apply_conformal_gate(1.0, res_18) is False

    # At n=19 with zero errors, (0 + 1) / (19 + 1) == 0.05 <= alpha -> feasible.
    perfect_19 = [
        ConformalCalibrationSample(score=0.2, sufficient=True, query_id=f"q{i}")
        for i in range(19)
    ]
    res_19 = calibrate_conformal_threshold(perfect_19, alpha=0.05)
    assert res_19.abstain_all is False
    assert res_19.threshold == DEFAULT_THRESHOLD_GRID[0]
    assert res_19.finite_sample_upper_bound == pytest.approx(0.05)
    assert res_19.finite_sample_upper_bound <= res_19.alpha


def test_no_feasible_finite_threshold_falls_back_to_abstain_all() -> None:
    """If every finite grid threshold violates alpha, fall back to abstain_all."""
    # n=25, alpha=0.05 -> allows 0 false accepts (1/26 <= 0.05, 2/26 > 0.05).
    samples = [
        ConformalCalibrationSample(score=0.9, sufficient=True) for _ in range(24)
    ] + [ConformalCalibrationSample(score=1.2, sufficient=False)]
    result = calibrate_conformal_threshold(samples, alpha=0.05)
    assert result.abstain_all is True
    assert result.threshold is None
    assert result.empirical_risk == 0.0
    assert result.finite_sample_upper_bound == pytest.approx(1.0 / 26.0)
    assert result.accepted_coverage == 0.0
    assert result.conditional_error_rate == 0.0
    assert apply_conformal_gate(10.0, result) is False


def test_exact_grid_boundary_inclusion() -> None:
    """Gate acceptance and loss L_i(t) must use score >= threshold (inclusive)."""
    # n=19, alpha=0.05 -> 0 errors allowed. One insufficient sample sits at 0.50.
    samples = [
        ConformalCalibrationSample(score=0.80, sufficient=True) for _ in range(18)
    ] + [ConformalCalibrationSample(score=0.50, sufficient=False)]

    result = calibrate_conformal_threshold(
        samples,
        alpha=0.05,
        grid=[0.40, 0.50, 0.51, 0.80, None],
    )
    # At t=0.50, score=0.50 is accepted -> 1 false accept -> 2/20 = 0.10 > 0.05.
    # Smallest valid threshold is t=0.51.
    assert result.abstain_all is False
    assert result.threshold == pytest.approx(0.51)
    assert result.finite_sample_upper_bound == pytest.approx(1.0 / 20.0)
    assert apply_conformal_gate(0.50, result) is False
    assert apply_conformal_gate(0.51, result) is True
    assert apply_conformal_gate(0.80, result) is True

    # Moving the insufficient sample slightly below 0.50 allows t=0.50.
    samples_below = [
        ConformalCalibrationSample(score=0.80, sufficient=True) for _ in range(18)
    ] + [ConformalCalibrationSample(score=0.4999, sufficient=False)]
    result_at_50 = calibrate_conformal_threshold(
        samples_below,
        alpha=0.05,
        grid=[0.40, 0.50, 0.51, None],
    )
    assert result_at_50.abstain_all is False
    assert result_at_50.threshold == pytest.approx(0.50)
    assert apply_conformal_gate(0.50, result_at_50) is True
    assert apply_conformal_gate(0.4999, result_at_50) is False


def test_coverage_vs_conditional_error_rate_reporting() -> None:
    """Verify marginal risk, accepted coverage, and conditional error rate metrics."""
    # n=59, alpha=0.05 -> (k + 1) / 60 <= 0.05 holds iff k <= 2.
    # - 3 insufficient at 0.55 so t=0.30 and t=0.50 incur 5 errors (>2).
    # - 36 sufficient at 0.60, abstained when t=0.70.
    # - 20 accepted at t=0.70: 2 insufficient at 0.70 and 18 sufficient at 0.90.
    samples: list[ConformalCalibrationSample] = []
    samples.extend(
        ConformalCalibrationSample(score=0.55, sufficient=False) for _ in range(3)
    )
    samples.extend(
        ConformalCalibrationSample(score=0.60, sufficient=True) for _ in range(36)
    )
    samples.extend(
        ConformalCalibrationSample(score=0.70, sufficient=False) for _ in range(2)
    )
    samples.extend(
        ConformalCalibrationSample(score=0.90, sufficient=True) for _ in range(18)
    )
    assert len(samples) == 59

    result = calibrate_conformal_threshold(
        samples,
        alpha=0.05,
        grid=[0.30, 0.50, 0.70, 0.80, float("inf")],
    )
    assert result.abstain_all is False
    assert result.threshold == pytest.approx(0.70)
    assert result.sample_count == 59
    assert result.empirical_risk == pytest.approx(2.0 / 59.0)
    assert result.finite_sample_upper_bound == pytest.approx(3.0 / 60.0)
    assert result.finite_sample_upper_bound <= 0.05
    assert result.accepted_coverage == pytest.approx(20.0 / 59.0)
    # Conditional error among accepted samples (2/20 = 0.10) exceeds marginal risk (2/59).
    assert result.conditional_error_rate == pytest.approx(2.0 / 20.0)


def test_deterministic_ties_and_order_invariance() -> None:
    """Smallest valid threshold wins ties; sample and grid order must not matter."""
    # n=39, alpha=0.05 -> allows 1 error (2/40 = 0.05).
    # Put 1 insufficient sample at 0.25 and mixed tied scores at 0.30.
    base_samples = (
        [ConformalCalibrationSample(score=0.25, sufficient=False)]
        + [ConformalCalibrationSample(score=0.30, sufficient=False)]
        + [ConformalCalibrationSample(score=0.30, sufficient=True) for _ in range(10)]
        + [ConformalCalibrationSample(score=0.90, sufficient=True) for _ in range(27)]
    )
    # At t=0.25: 2 errors (3/40 > 0.05).
    # At t=0.30, 0.40, 0.50, 0.80: all tie at 1 error (2/40 == 0.05).
    # Smallest valid threshold t=0.30 must be chosen deterministically.
    expected = calibrate_conformal_threshold(
        base_samples,
        alpha=0.05,
        grid=[0.20, 0.30, 0.40, 0.50, 0.80, None],
    )
    assert expected.threshold == pytest.approx(0.30)

    rng = random.Random(12345)
    shuffled_samples = list(base_samples)
    rng.shuffle(shuffled_samples)

    unsorted_dup_grid = [None, 0.80, 0.30, 0.50, 0.30, 0.20, 0.40, float("inf")]
    observed = calibrate_conformal_threshold(
        (s for s in shuffled_samples),
        alpha=0.05,
        grid=unsorted_dup_grid,
    )
    assert observed == expected


def test_finite_sample_risk_control_monte_carlo() -> None:
    """Exchangeable calibration/test splits achieve expected test risk <= alpha."""
    rng = random.Random(2026)
    alpha = 0.10
    n_cal = 40
    n_test = 100
    trials = 250
    total_test_false_accepts = 0
    total_test_queries = trials * n_test

    for _ in range(trials):
        cal_samples = []
        for _ in range(n_cal):
            score = rng.random()
            sufficient = rng.random() < (score**1.5)
            cal_samples.append(
                ConformalCalibrationSample(score=score, sufficient=sufficient)
            )
        cal = calibrate_conformal_threshold(cal_samples, alpha=alpha)
        assert cal.finite_sample_upper_bound <= alpha

        for _ in range(n_test):
            score = rng.random()
            sufficient = rng.random() < (score**1.5)
            if apply_conformal_gate(score, cal) and not sufficient:
                total_test_false_accepts += 1

    empirical_expected_risk = total_test_false_accepts / total_test_queries
    assert empirical_expected_risk <= alpha


def test_custom_negative_grid_and_sentinel_only_grid() -> None:
    """Negative finite thresholds work for logit scores; sentinel-only abstains."""
    samples = [
        ConformalCalibrationSample(score=-1.5, sufficient=False) for _ in range(2)
    ] + [ConformalCalibrationSample(score=-0.5, sufficient=True) for _ in range(19)]
    res = calibrate_conformal_threshold(
        samples, alpha=0.05, grid=[-2.0, -1.0, 0.0, None]
    )
    assert res.abstain_all is False
    assert res.threshold == pytest.approx(-1.0)
    assert apply_conformal_gate(-1.0, res) is True
    assert apply_conformal_gate(-1.5, res) is False

    sentinel_only = calibrate_conformal_threshold(samples, alpha=0.05, grid=[None])
    assert sentinel_only.abstain_all is True
    assert sentinel_only.threshold is None


def test_dataclasses_frozen_and_validation() -> None:
    """Frozen dataclasses enforce immutability and reject invalid inputs."""
    sample = ConformalCalibrationSample(score=0.75, sufficient=True, query_id="q1")
    with pytest.raises(dataclasses.FrozenInstanceError):
        sample.score = 0.5  # type: ignore[misc]

    res = calibrate_conformal_threshold(
        [ConformalCalibrationSample(score=0.9, sufficient=True) for _ in range(20)],
        alpha=0.05,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.abstain_all = True  # type: ignore[misc]

    with pytest.raises(TypeError):
        ConformalCalibrationSample(score=True, sufficient=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ConformalCalibrationSample(score=float("nan"), sufficient=True)
    with pytest.raises(TypeError):
        ConformalCalibrationSample(score=0.5, sufficient=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        calibrate_conformal_threshold([], alpha=0.0)
    with pytest.raises(ValueError):
        calibrate_conformal_threshold([], alpha=1.0)
    with pytest.raises(ValueError):
        calibrate_conformal_threshold([], alpha=0.1, grid=[])
    with pytest.raises(ValueError):
        calibrate_conformal_threshold([], alpha=0.1, grid=[float("-inf")])
    with pytest.raises(ValueError):
        apply_conformal_gate(float("inf"), res)
    with pytest.raises(ValueError):
        ConformalThresholdResult(
            threshold=0.5,
            abstain_all=True,
            alpha=0.05,
            empirical_risk=0.0,
            finite_sample_upper_bound=0.05,
            accepted_coverage=0.0,
            conditional_error_rate=0.0,
            sample_count=20,
        )
