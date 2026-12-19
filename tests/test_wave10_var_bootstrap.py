"""Synthetic unit tests for Wave 10 returns, bootstrap, VaR, and exposure modules."""

from __future__ import annotations

import math
import random

import option_kernel
from option_kernel.core.bootstrap import (
    RealityCheckStatus,
    default_block_size,
    stationary_bootstrap_indices,
    whites_reality_check,
)
from option_kernel.core.portfolio_greeks import (
    TRADING_DAYS_PER_YEAR,
    DailyVolSource,
    ExposureSkipReason,
    PositionGreekSample,
    aggregate_portfolio_greek_exposures,
)
from option_kernel.core.pricing import norm_pdf
from option_kernel.core.returns import ReturnsStatus, align_log_returns
from option_kernel.core.statistics import normal_ppf
from option_kernel.core.var_bootstrap import (
    BootstrapVarStatus,
    bootstrap_portfolio_var,
    return_panel_from_prices,
)
from option_kernel.core.var_engine import (
    PortfolioGreekExposure,
    VarConfig,
    VarMethod,
    VarStatus,
    compute_parametric_var,
    risk_contributions,
    standard_normal_pdf,
    standard_normal_quantile,
)


def _synthetic_prices(n_days: int = 90) -> dict[str, dict[str, float]]:
    rng = random.Random(42)
    dates = [f"2025-01-{idx + 1:03d}" for idx in range(n_days)]
    p_a = 100.0
    p_b = 50.0
    out_a: dict[str, float] = {}
    out_b: dict[str, float] = {}
    for day in dates:
        factor = rng.gauss(0.0, 0.012)
        p_a *= math.exp(factor + rng.gauss(0.0, 0.006))
        p_b *= math.exp(0.8 * factor + rng.gauss(0.0, 0.008))
        out_a[day] = p_a
        out_b[day] = p_b
    return {"AAA": out_a, "BBB": out_b}


def test_align_log_returns_coverage_and_errors() -> None:
    assert align_log_returns({}, min_observations=5).status is ReturnsStatus.NO_SYMBOLS
    ragged = {
        "AAA": {"2025-01-01": 100.0, "2025-01-02": 101.0, "2025-01-03": 102.0},
        "BBB": {"2025-01-02": 50.0, "2025-01-03": 51.0, "2025-01-04": 52.0},
    }
    res = align_log_returns(ragged, min_observations=1)
    assert res.status is ReturnsStatus.OK
    assert res.dates == ("2025-01-03",)
    assert math.isclose(res.coverage, 0.5)
    assert res.dropped_dates == 2
    assert res.to_payload()["status"] == "ok"

    bad = {"AAA": {"2025-01-01": 0.0, "2025-01-02": 1.0}}
    assert align_log_returns(bad, min_observations=1).status is ReturnsStatus.NON_POSITIVE_PRICE

    short = align_log_returns(ragged, min_observations=5)
    assert short.status is ReturnsStatus.INSUFFICIENT_OBSERVATIONS


def test_stationary_bootstrap_and_whites_reality_check() -> None:
    rng = random.Random(7)
    idx = stationary_bootstrap_indices(30, block_size=default_block_size(30), rng=rng)
    assert len(idx) == 30
    assert all(0 <= i < 30 for i in idx)

    strong = [0.02 + 0.001 * math.sin(i) for i in range(60)]
    noise = [0.001 * math.cos(i) for i in range(60)]
    res = whites_reality_check([noise, strong], n_resamples=200, seed=1)
    assert res.status is RealityCheckStatus.OK
    assert res.best_candidate_index == 1
    assert res.p_value is not None and 0.0 < res.p_value < 0.05
    assert len(res.critical_values) == 3
    assert res.to_payload()["n_candidates"] == 2

    assert (
        whites_reality_check([], n_resamples=10).status
        is RealityCheckStatus.INSUFFICIENT_CANDIDATES
    )
    assert (
        whites_reality_check([[0.01, float("nan")]], n_resamples=10).status
        is RealityCheckStatus.NON_FINITE_INPUT
    )


def test_bootstrap_and_parametric_var_engine_euler_contributions() -> None:
    prices = _synthetic_prices(90)
    panel = return_panel_from_prices(prices, until_exclusive="2025-01-090")
    assert panel.n_observations >= 60

    exposures = [
        PortfolioGreekExposure(
            symbol="AAA",
            delta_dollar=100_000.0,
            gamma_dollar=50_000.0,
            spot_price=100.0,
            daily_vol=0.015,
            vega_dollar=1_000.0,
        ),
        PortfolioGreekExposure(
            symbol="BBB",
            delta_dollar=-40_000.0,
            gamma_dollar=10_000.0,
            spot_price=50.0,
            daily_vol=0.020,
            vega_dollar=500.0,
        ),
    ]
    corr = {("AAA", "BBB"): 0.75}
    rc = risk_contributions(exposures, corr)
    assert math.isclose(sum(rc.values()), 1.0, abs_tol=1e-9)
    assert rc["BBB"] < 0.0  # Hedge removes variance; sign must never be clamped.

    res_dg = compute_parametric_var(
        exposures=exposures,
        config=VarConfig(
            confidence_levels=(0.95, 0.99),
            method=VarMethod.DELTA_GAMMA,
            bootstrap_resamples=100,
        ),
        correlation_matrix=corr,
        return_panel=panel,
    )
    assert res_dg.status is VarStatus.OK
    assert res_dg.cvar_at_level[0.99] >= res_dg.var_at_level[0.99] > 0.0
    assert res_dg.bootstrap is not None and res_dg.bootstrap.status is BootstrapVarStatus.OK
    assert res_dg.bootstrap.to_payload()["status"] == "ok"

    res_hb = compute_parametric_var(
        exposures=exposures,
        config=VarConfig(
            confidence_levels=(0.95, 0.99),
            method=VarMethod.HISTORICAL_BOOTSTRAP,
            bootstrap_resamples=100,
        ),
        return_panel=panel,
    )
    assert res_hb.status is VarStatus.OK
    assert res_hb.cvar_at_level[0.99] >= res_hb.var_at_level[0.99]

    res_missing = compute_parametric_var(
        exposures=exposures,
        config=VarConfig(method=VarMethod.HISTORICAL_BOOTSTRAP),
        return_panel=None,
    )
    assert res_missing.status is VarStatus.INSUFFICIENT_OBSERVATIONS

    # Reuses core.statistics.normal_ppf and core.pricing.norm_pdf directly.
    assert standard_normal_quantile(0.99) == normal_ppf(0.99)
    assert standard_normal_pdf(1.96) == norm_pdf(1.96)

    # Multi-session horizon bootstrap executes cleanly.
    boot_2d = bootstrap_portfolio_var(
        legs=exposures,
        panel=panel,
        confidence_levels=(0.95,),
        horizon_days=2.0,
        resamples=40,
        seed=3,
    )
    assert boot_2d.status is BootstrapVarStatus.OK


def test_aggregate_portfolio_greek_exposures_vega_weighted_and_skips() -> None:
    samples = [
        PositionGreekSample(
            symbol="aaa",
            delta_dollar=1000.0,
            gamma_dollar=100.0,
            vega_dollar=300.0,
            spot_price=50.0,
            annual_vol=0.20,
        ),
        PositionGreekSample(
            symbol="AAA",
            delta_dollar=500.0,
            gamma_dollar=50.0,
            vega_dollar=100.0,
            spot_price=50.0,
            annual_vol=0.40,
        ),
        PositionGreekSample(
            symbol="NOIV",
            delta_dollar=200.0,
            spot_price=20.0,
            annual_vol=None,
        ),
        PositionGreekSample(
            symbol="",
            delta_dollar=10.0,
            spot_price=10.0,
            annual_vol=0.2,
        ),
        PositionGreekSample(
            symbol="UNWT",
            delta_dollar=100.0,
            vega_dollar=0.0,
            spot_price=25.0,
            annual_vol=0.30,
        ),
    ]
    build = aggregate_portfolio_greek_exposures(samples)
    assert build.positions_considered == 5
    assert build.positions_skipped == 1
    assert build.skip_reasons["NOIV"] is ExposureSkipReason.MISSING_IMPLIED_VOLATILITY
    assert build.skip_reasons[""] is ExposureSkipReason.MISSING_UNDERLYING_SYMBOL
    by_sym = {exp.symbol: exp for exp in build.exposures}
    assert math.isclose(by_sym["AAA"].daily_vol, 0.25 / math.sqrt(TRADING_DAYS_PER_YEAR))
    assert (
        build.daily_vol_sources["AAA"] is DailyVolSource.POSITION_IMPLIED_VOLATILITY_VEGA_WEIGHTED
    )
    assert build.daily_vol_sources["UNWT"] is DailyVolSource.POSITION_IMPLIED_VOLATILITY_MEAN
    assert option_kernel.__version__ == "1.8.0"
