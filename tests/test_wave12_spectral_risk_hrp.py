"""Synthetic unit tests for Wave 12: linalg, effective_trials, covariance, hrp, factor_corr."""

from __future__ import annotations

import math
import random

from option_kernel.core.covariance import CorrelationStatus, shrink_correlation
from option_kernel.core.effective_trials import (
    SpectrumStatus,
    effective_number_of_trials,
    marchenko_pastur_edge,
    marchenko_pastur_signal_factors,
)
from option_kernel.core.factor_correlation import (
    FactorCorrelationStatus,
    fit_factor_correlation,
    unavailable_factor_correlation_fit,
)
from option_kernel.core.hrp import HrpStatus, hrp_weights
from option_kernel.core.linalg import (
    coefficient_of_determination,
    correlation_matrix,
    invert_matrix,
    ordinary_least_squares,
    ridge_regression,
    symmetric_eigendecomposition,
)


def _factor_prices(n_days: int = 100) -> dict[str, dict[str, float]]:
    rng = random.Random(123)
    dates = [f"2025-01-{i + 1:03d}" for i in range(n_days)]
    symbols = ("AAA", "BBB", "CCC", "DDD", "EEE")
    levels = dict.fromkeys(symbols, 100.0)
    out: dict[str, dict[str, float]] = {sym: {} for sym in symbols}
    for day in dates:
        market = rng.gauss(0.0, 0.015)
        for idx, sym in enumerate(symbols):
            beta = 0.8 + 0.1 * idx
            levels[sym] *= math.exp(beta * market + rng.gauss(0.0, 0.005))
            out[sym][day] = levels[sym]
    return out


def test_linalg_jacobi_inverse_ols_and_ridge() -> None:
    sym_mat = [[2.0, 1.0], [1.0, 2.0]]
    decomp = symmetric_eigendecomposition(sym_mat)
    assert decomp is not None
    assert math.isclose(decomp.eigenvalues[0], 3.0, abs_tol=1e-9)
    assert math.isclose(decomp.eigenvalues[1], 1.0, abs_tol=1e-9)

    inv = invert_matrix(sym_mat)
    assert inv is not None
    assert math.isclose(inv[0][0], 2.0 / 3.0, abs_tol=1e-9)
    assert math.isclose(inv[0][1], -1.0 / 3.0, abs_tol=1e-9)

    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0 * v + 3.0 for v in x]
    ols = ordinary_least_squares(y, [x])
    assert ols is not None
    coeffs, res = ols
    assert math.isclose(coeffs[0], 3.0, abs_tol=1e-9)
    assert math.isclose(coeffs[1], 2.0, abs_tol=1e-9)
    assert all(abs(r) < 1e-9 for r in res)
    assert math.isclose(coefficient_of_determination(y, y) or 0.0, 1.0)

    # Scale-invariant ridge recovers small-scale and large-scale slopes evenly.
    x_big = [100.0 * v for v in x]
    ridge = ridge_regression(y, [x_big], l2=0.01)
    assert ridge is not None
    assert math.isclose(ridge[1], 0.02, rel_tol=0.05)
    assert correlation_matrix([[1.0, 1.0, 1.0]]) is None


def test_effective_trials_distinct_from_marchenko_pastur() -> None:
    rng = random.Random(99)
    indep = [[rng.gauss(0.0, 0.01) for _ in range(120)] for _ in range(6)]
    keff = effective_number_of_trials(indep)
    mp = marchenko_pastur_signal_factors(indep)
    assert keff.status is SpectrumStatus.OK and mp.status is SpectrumStatus.OK
    assert keff.k_eff is not None and keff.k_eff > 4.5
    assert mp.n_signal_factors == 0
    assert marchenko_pastur_edge(n_periods=0, n_candidates=5) != marchenko_pastur_edge(
        n_periods=0, n_candidates=5
    )


def test_ledoit_wolf_shrinkage_and_hrp_weights() -> None:
    rng = random.Random(7)
    factor = [rng.gauss(0.0, 0.01) for _ in range(80)]
    cols = [
        [0.9 * f + rng.gauss(0.0, 0.004) for f in factor],
        [0.85 * f + rng.gauss(0.0, 0.005) for f in factor],
        [0.2 * f + rng.gauss(0.0, 0.015) for f in factor],
    ]
    shrunk = shrink_correlation(("AAA", "BBB", "CCC"), cols, min_observations=30)
    assert shrunk.status is CorrelationStatus.OK
    assert 0.0 <= shrunk.shrinkage_intensity <= 1.0
    assert shrunk.min_eigenvalue > 0.0
    assert shrunk.marchenko_pastur_signal_count >= 1
    assert shrunk.to_payload()["status"] == "ok"

    hrp = hrp_weights(("AAA", "BBB", "CCC"), shrunk.matrix, (0.0001, 0.00012, 0.0004))
    assert hrp.status is HrpStatus.OK
    assert math.isclose(sum(hrp.weights), 1.0, abs_tol=1e-9)
    assert all(w > 0.0 for w in hrp.weights)
    assert hrp.weight_of("UNKNOWN") is None
    assert hrp.to_payload()["status"] == "ok"


def test_factor_correlation_fit_and_market_like_leading() -> None:
    prices = _factor_prices(100)
    fit = fit_factor_correlation(prices, until_exclusive="2025-01-101", min_observations=60)
    assert fit.status is FactorCorrelationStatus.OK
    assert fit.is_ok
    assert fit.factor_count >= 1
    assert fit.leading is not None and fit.leading.is_market_like
    assert fit.source_hash is not None and len(fit.source_hash) == 64
    assert fit.split_half_cosine is not None and fit.split_half_cosine > 0.9
    share = fit.leading_share_of_variance({"AAA": (100_000.0, 0.015), "BBB": (80_000.0, 0.015)})
    assert share is not None and 0.5 < share <= 1.0

    unavail = unavailable_factor_correlation_fit(symbols=("AAA",), until_exclusive="2025-01-101")
    assert unavail.status is FactorCorrelationStatus.SOURCE_UNAVAILABLE
