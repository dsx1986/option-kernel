"""Synthetic tests for Wave 16: core.conformal and core.calibration."""

from __future__ import annotations

import math

from option_kernel.core.calibration import (
    CalibrationStatus,
    CurveDirection,
    brier_decomposition,
    reliability_curve,
)
from option_kernel.core.conformal import (
    ConformalCoverageStatus,
    ConformalStatus,
    MondrianStatus,
    ScoreKind,
    SizingStatus,
    calibrate_by_group,
    conformal_quantile,
    measure_conditional_coverage,
    measure_coverage,
    median_half_width,
    nonconformity_scores,
    prediction_interval,
    size_from_interval,
    wilson_interval,
)


def test_split_mondrian_conformal_coverage_and_sizing() -> None:
    status, scores = nonconformity_scores(
        actual=[1.0, 2.2, 3.0, 4.1] * 8,
        predicted=[1.0, 2.0, 3.0, 4.0] * 8,
        difficulty=[1.0] * 32,
        score_kind=ScoreKind.NORMALIZED,
    )
    assert status is ConformalStatus.OK and len(scores) == 32

    q_uncertifiable = conformal_quantile(scores[:20], alpha=0.01)
    assert q_uncertifiable.is_ok and q_uncertifiable.is_certifiable is False
    inf_iv = prediction_interval(point=10.0, calibrated=q_uncertifiable)
    assert inf_iv.is_finite is False
    inf_size = size_from_interval(interval=inf_iv, reference_half_width=0.5)
    assert inf_size.status is SizingStatus.INFINITE_INTERVAL
    assert inf_size.is_actionable is False

    q = conformal_quantile(scores, alpha=0.10, score_kind=ScoreKind.NORMALIZED)
    assert q.is_certifiable is True
    ivs = [prediction_interval(point=10.0, calibrated=q, difficulty=1.0) for _ in range(20)]
    actual = [10.05] * 18 + [10.9] * 2
    cov = measure_coverage(intervals=ivs, actual=actual)
    assert cov.status is ConformalCoverageStatus.OK
    assert math.isclose(cov.empirical or 0.0, 0.90)
    assert wilson_interval(successes=18, trials=20) is not None

    cond = measure_conditional_coverage(
        intervals=ivs,
        actual=actual,
        groups=["A"] * 10 + ["B"] * 10,
    )
    assert cond.is_ok and cond.worst_group is not None

    mond = calibrate_by_group(
        scores=[0.1] * 60 + [0.5] * 5,
        groups=["LIQ"] * 60 + ["THIN"] * 5,
        min_group_calibration=50,
    )
    assert mond.status is MondrianStatus.OK
    assert mond.n_pooled_fallbacks == 1
    assert mond.for_group("THIN").source == "pooled"
    assert mond.for_group("LIQ").source == "group:LIQ"

    ref = median_half_width(ivs)
    assert ref is not None and ref > 0.0
    sized = size_from_interval(interval=ivs[0], reference_half_width=ref)
    assert sized.status is SizingStatus.OK and sized.is_actionable is True


def test_brier_decomposition_and_reliability_curve() -> None:
    forecasts = [0.9] * 30 + [0.1] * 30
    outcomes = ([True] * 27 + [False] * 3) + ([False] * 27 + [True] * 3)
    brier = brier_decomposition(forecasts=forecasts, outcomes=outcomes, n_bins=10)
    assert brier.status is CalibrationStatus.OK
    assert brier.identity_holds is True
    assert brier.is_informative is True
    assert brier.to_payload()["is_informative"] is True

    curve = reliability_curve(forecasts=forecasts, outcomes=outcomes, n_bins=10, min_bin_count=10)
    assert curve.status is CalibrationStatus.OK
    assert curve.well_populated_bins == 2
    assert curve.direction is CurveDirection.BALANCED
    assert curve.expected_calibration_error is not None
    assert curve.expected_calibration_error < 1e-9

    bad = brier_decomposition(forecasts=[1.5] * 60, outcomes=[True] * 30 + [False] * 30)
    assert bad.status is CalibrationStatus.FORECAST_OUT_OF_RANGE
