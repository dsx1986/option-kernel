"""Synthetic unit tests for rate curve, early exercise, SVI, and conditional vol kernels."""

from __future__ import annotations

import math

import pytest

from option_kernel import (
    EarlyExerciseInput,
    EarlyExerciseSource,
    EgarchConfig,
    GarchConfig,
    OptionRight,
    RateCurveKnot,
    RateCurveSource,
    SVICalibration,
    SVIConfig,
    calibrate_svi,
    compute_egarch_volatility,
    compute_garch_volatility,
    compute_rate_curve_interpolation,
    evaluate_early_exercise_probability,
    evaluate_svi,
    garch_persistence_is_solver_pinned,
    garch_shock_half_life_days,
    generate_egarch_paths,
    generate_garch_paths,
    implied_density,
    implied_outcome_distribution,
    svi_density_g,
    symmetric_return_buckets,
)


def test_rate_curve_interpolation_outcomes() -> None:
    knots = [
        RateCurveKnot(tenor_years=0.25, rate=0.05),
        RateCurveKnot(tenor_years=0.25, rate=0.99),  # duplicate ignored (first wins)
        RateCurveKnot(tenor_years=1.0, rate=0.04),
        RateCurveKnot(tenor_years=-0.5, rate=0.02),  # skipped
        RateCurveKnot(tenor_years=2.0, rate=float("nan")),  # skipped
    ]
    mid = compute_rate_curve_interpolation(ttm_years=0.625, knots=knots)
    assert mid.source is RateCurveSource.OK
    assert mid.r == pytest.approx(0.045)
    assert mid.knots_used_count == 2
    assert mid.bracket_left_tenor_years == 0.25
    assert mid.bracket_right_tenor_years == 1.0

    exact = compute_rate_curve_interpolation(ttm_years=0.25, knots=knots)
    assert exact.source is RateCurveSource.EXACT_KNOT
    assert exact.r == pytest.approx(0.05)

    below = compute_rate_curve_interpolation(ttm_years=0.05, knots=knots)
    assert below.source is RateCurveSource.EXTRAPOLATED_BELOW
    assert below.r == pytest.approx(0.05)

    above = compute_rate_curve_interpolation(ttm_years=5.0, knots=knots)
    assert above.source is RateCurveSource.EXTRAPOLATED_ABOVE
    assert above.r == pytest.approx(0.04)

    partial = compute_rate_curve_interpolation(
        ttm_years=0.5, knots=[RateCurveKnot(tenor_years=1.0, rate=0.042)]
    )
    assert partial.source is RateCurveSource.PARTIAL_CURVE
    assert partial.r == pytest.approx(0.042)

    empty = compute_rate_curve_interpolation(ttm_years=0.5, knots=[], fallback_rate=0.03)
    assert empty.source is RateCurveSource.EMPTY
    assert empty.r == pytest.approx(0.03)

    invalid = compute_rate_curve_interpolation(ttm_years=0.0, knots=knots, fallback_rate=0.03)
    assert invalid.source is RateCurveSource.INVALID_TTM
    assert invalid.r == pytest.approx(0.03)


def test_early_exercise_probability_boundary_and_fallback() -> None:
    put_at_boundary = evaluate_early_exercise_probability(
        EarlyExerciseInput(
            option_right=OptionRight.PUT,
            spot=90.0,
            strike=100.0,
            time_to_expiry_years=0.25,
            boundary_samples=((0.1, 80.0), (0.24, 90.0), (0.5, None)),
        )
    )
    assert put_at_boundary.source is EarlyExerciseSource.BOUNDARY
    assert put_at_boundary.boundary_spot_used == pytest.approx(90.0)
    assert put_at_boundary.probability == pytest.approx(0.5)

    call_inside = evaluate_early_exercise_probability(
        EarlyExerciseInput(
            option_right=OptionRight.CALL,
            spot=135.0,
            strike=100.0,
            time_to_expiry_years=0.25,
            boundary_samples=((0.25, 120.0),),
        )
    )
    assert call_inside.source is EarlyExerciseSource.BOUNDARY
    assert call_inside.probability == pytest.approx(1.0)
    assert call_inside.distance_pct is not None and call_inside.distance_pct < -0.10

    fallback = evaluate_early_exercise_probability(
        EarlyExerciseInput(
            option_right=OptionRight.PUT,
            spot=90.0,
            strike=100.0,
            time_to_expiry_years=0.25,
        )
    )
    assert fallback.source is EarlyExerciseSource.FALLBACK_FORMULA
    assert fallback.probability == pytest.approx(0.5)

    expired = evaluate_early_exercise_probability(
        EarlyExerciseInput(
            option_right=OptionRight.CALL,
            spot=100.0,
            strike=100.0,
            time_to_expiry_years=0.0,
        )
    )
    assert expired.source is EarlyExerciseSource.UNAVAILABLE

    invalid = evaluate_early_exercise_probability(
        EarlyExerciseInput(
            option_right=OptionRight.CALL,
            spot=-1.0,
            strike=100.0,
            time_to_expiry_years=0.25,
        )
    )
    assert invalid.source is EarlyExerciseSource.UNAVAILABLE


def test_svi_calibration_and_implied_distribution() -> None:
    expiry = 19.0 / 365.0
    true_params = {"a": 0.001, "b": 0.02, "rho": -0.35, "m": 0.02, "sigma": 0.12}
    points: list[tuple[float, float]] = []
    for i in range(-10, 11):
        k = i * 0.025
        w = evaluate_svi(log_moneyness=k, **true_params)
        points.append((k, math.sqrt(w / expiry)))

    fit = calibrate_svi(points, expiry_years=expiry, cfg=SVIConfig(max_iterations=200))
    assert fit.is_valid
    assert fit.violated_constraint == "ok"
    assert fit.relative_rmse is not None and fit.relative_rmse < 0.25
    assert fit.butterfly_density_min is not None and fit.butterfly_density_min > -1e-6

    insufficient = calibrate_svi(points[:3], expiry_years=expiry)
    assert not insufficient.is_valid
    assert insufficient.violated_constraint == "insufficient_samples"

    flat_cal = SVICalibration(
        a=0.04,
        b=0.0,
        rho=0.0,
        m=0.0,
        sigma=0.1,
        mean_squared_error=0.0,
        sample_size=20,
        iterations=1,
        is_valid=True,
        violated_constraint="ok",
        total_variance_at_atm=0.04,
        butterfly_density_min=1.0,
        butterfly_density_min_log_moneyness=0.0,
        relative_rmse=0.0,
    )
    assert svi_density_g(a=0.04, b=0.0, rho=0.0, m=0.0, sigma=0.1, log_moneyness=0.0) == (
        pytest.approx(1.0)
    )
    assert implied_density(flat_cal, 0.0) is not None
    edges = [math.expm1(-0.8 + i * 0.1) for i in range(17)]
    buckets = symmetric_return_buckets(edges)
    dist = implied_outcome_distribution(flat_cal, buckets, expiry_years=0.25)
    assert dist is not None
    assert dist.total_mass == pytest.approx(1.0, abs=0.02)
    prob_above = dist.probability_above(buckets[8].low_return)
    assert prob_above is not None and 0.2 < prob_above < 0.8
    assert dist.probability_above(0.00123456) is None

    # Truncated bucket range must be rejected rather than silently normalized.
    assert (
        implied_outcome_distribution(flat_cal, symmetric_return_buckets((-0.05, 0.0, 0.05))) is None
    )


def test_garch_and_egarch_estimation_and_paths() -> None:
    returns = [0.008 * math.sin(i * 0.7) + 0.004 * math.cos(i * 1.9) for i in range(60)]
    garch = compute_garch_volatility(returns, cfg=GarchConfig(max_iterations=80))
    assert garch is not None
    assert garch.is_valid
    assert garch.annualised_vol > 0.0
    assert garch.persistence is not None and garch.persistence < 0.999
    assert garch_shock_half_life_days(0.9) == pytest.approx(math.log(0.5) / math.log(0.9))
    assert garch_shock_half_life_days(1.0) is None
    assert garch_persistence_is_solver_pinned(1e-6, 0.075, 0.918) is True
    assert garch_persistence_is_solver_pinned(1e-6, 0.05, 0.85) is False
    assert compute_garch_volatility(returns[:5]) is None

    garch_paths = generate_garch_paths(
        spot=100.0,
        omega=garch.omega,
        alpha=garch.alpha,
        beta=garch.beta,
        n_paths=20,
        n_steps=5,
        seed=42,
    )
    assert garch_paths is not None
    assert len(garch_paths) == 20
    assert all(len(row) == 6 and row[0] == 100.0 for row in garch_paths)
    assert generate_garch_paths(spot=100.0, omega=1e-5, alpha=0.5, beta=0.6) is None

    egarch = compute_egarch_volatility(returns, cfg=EgarchConfig(max_iterations=80))
    assert egarch is not None
    assert egarch.is_valid
    assert egarch.annualised_vol > 0.0
    assert egarch.leverage_sign in {
        "asymmetric_negative_news",
        "asymmetric_positive_news",
        "symmetric",
    }
    assert compute_egarch_volatility(returns[:5]) is None

    egarch_paths = generate_egarch_paths(
        spot=100.0,
        omega=egarch.omega,
        alpha=egarch.alpha,
        gamma=egarch.gamma,
        beta=egarch.beta,
        n_paths=20,
        n_steps=5,
        seed=42,
    )
    assert egarch_paths is not None
    assert len(egarch_paths) == 20
    assert all(len(row) == 6 and row[0] == 100.0 for row in egarch_paths)
    assert generate_egarch_paths(spot=100.0, omega=-0.1, alpha=0.1, gamma=-0.05, beta=1.0) is None
