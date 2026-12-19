"""Tests for Wave 18 (v2.6.0): stationarity and time-varying parameter stability."""

from __future__ import annotations

import math
import random

from option_kernel import (
    AdfRegression,
    AdfStatus,
    BreakKind,
    BreakStatus,
    ConstancyStatus,
    FracDiffStatus,
    RecursiveStatus,
    ScanStatus,
    SearchStatus,
    adf_test,
    coefficients_are_constant,
    cusum_of_squares,
    fractional_difference,
    fractional_weights,
    ordinary_least_squares,
    parameter_break_scan,
    recursive_least_squares,
    sadf,
    search_min_stationary_d,
    simulate_constancy_size,
    simulate_sadf_critical_values,
)


def test_fractional_difference_and_search() -> None:
    rng = random.Random(42)
    walk = [100.0]
    for _ in range(260):
        walk.append(walk[-1] + rng.gauss(0.0, 1.0))

    weights_d1 = fractional_weights(1.0)
    assert weights_d1 == (1.0, -1.0)

    fd = fractional_difference(walk, order=0.4, weight_threshold=1e-2)
    assert fd.status is FracDiffStatus.OK
    assert fd.window_width == len(fd.weights)
    assert fd.discarded_observations == fd.window_width - 1
    assert fd.memory_retention is not None and fd.memory_retention > 0.7

    bad = fractional_difference(walk, order=-0.1)
    assert bad.status is FracDiffStatus.INVALID_ORDER

    search = search_min_stationary_d(walk, orders=(0.0, 0.3, 0.5, 0.8, 1.0))
    assert search.status is SearchStatus.OK
    assert search.selected_order is not None
    assert search.memory_gain_over(1.0) is not None


def test_adf_sadf_and_cusum_of_squares() -> None:
    rng = random.Random(7)
    stationary = [rng.gauss(0.0, 1.0) for _ in range(220)]
    adf_stat = adf_test(stationary, lags=1, regression=AdfRegression.CONSTANT)
    assert adf_stat.status is AdfStatus.OK
    assert adf_stat.is_stationary_at(0.05) is True
    assert adf_stat.is_stationary_at(0.025) is None

    empty_adf = adf_test([], lags=0)
    assert empty_adf.status is AdfStatus.EMPTY_INPUT
    assert empty_adf.is_stationary_at(0.05) is None

    series = [0.0]
    for idx in range(180):
        shock = rng.gauss(0.0, 1.0)
        series.append(1.03 * series[-1] + shock if idx > 120 else series[-1] + shock)
    res = sadf(series, min_window=80, start_step=10, lags=0)
    assert res.status is BreakStatus.OK
    assert res.peak_index is not None
    null_q = simulate_sadf_critical_values(
        100, min_window=80, start_step=10, trials=3, seed=1, lags=0
    )
    assert null_q.status is BreakStatus.OK
    assert set(null_q.quantiles) == {0.05, 0.50, 0.95}

    var_break = [rng.gauss(0.0, 0.2) for _ in range(120)] + [
        rng.gauss(0.0, 3.0) for _ in range(120)
    ]
    vb = cusum_of_squares(var_break, level=0.05)
    assert vb.status is BreakStatus.OK
    assert vb.exceeds_boundary() is True
    assert vb.break_index is not None and 80 <= vb.break_index <= 160


def test_rls_matches_ols_and_dual_break_scan() -> None:
    rng = random.Random(19)
    n = 260
    xs = [rng.gauss(0.0, 1.0) for _ in range(n)]
    ys = [0.5 + 1.2 * x + rng.gauss(0.0, 0.4) for x in xs]

    rls = recursive_least_squares(response=ys, columns=[xs])
    assert rls.status is RecursiveStatus.OK
    assert rls.effective_sample_size is None
    solved = ordinary_least_squares(ys, [xs], intercept=True)
    assert solved is not None and rls.final is not None
    assert math.isclose(rls.final[0], solved[0][0], rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(rls.final[1], solved[0][1], rel_tol=1e-9, abs_tol=1e-9)

    rls_forget = recursive_least_squares(response=ys, columns=[xs], forgetting_factor=0.98)
    assert rls_forget.effective_sample_size is not None
    assert math.isclose(rls_forget.effective_sample_size, 50.0, rel_tol=1e-12)

    stable = parameter_break_scan(response=ys, columns=[xs], level=0.05)
    assert stable.status is ScanStatus.OK
    assert stable.is_stable is True

    ys_level = [y + (3.0 if idx >= 130 else 0.0) for idx, y in enumerate(ys)]
    c_level = coefficients_are_constant(response=ys_level, columns=[xs], level=0.05)
    assert c_level.status is ConstancyStatus.OK
    assert c_level.is_constant is False
    scan_level = parameter_break_scan(response=ys_level, columns=[xs], level=0.05)
    assert BreakKind.LEVEL in scan_level.kinds

    ys_slope = [
        0.5 + (3.5 if idx >= 130 else 1.0) * x + rng.gauss(0.0, 0.4) for idx, x in enumerate(xs)
    ]
    scan_slope = parameter_break_scan(response=ys_slope, columns=[xs], level=0.05)
    assert BreakKind.DISPERSION in scan_slope.kinds
    assert scan_slope.is_stable is False

    size = simulate_constancy_size(n_observations=120, level=0.05, replications=20, seed=3)
    assert size is not None and 0.0 <= size <= 1.0
