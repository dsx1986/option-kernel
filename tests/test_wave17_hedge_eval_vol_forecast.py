"""Synthetic tests for Wave 17: core.hedge_eval and core.vol_forecast."""

from __future__ import annotations

import math
import random

from option_kernel.core.hedge_eval import (
    BandRun,
    HedgePathStatus,
    HedgeTailRiskStatus,
    InactionStatus,
    PnlStatus,
    PolicyKind,
    SweepStatus,
    band_sweep,
    banded_hedge,
    compare_cvar,
    delta_hedge,
    gaps_and_adjustments,
    hedged_short_call_pnl,
    inaction_profile,
    never_hedge,
    oce_cvar,
    short_call_targets,
    simulate_gbm_paths,
    single_threshold_hedge,
    tail_risk,
)
from option_kernel.core.vol_forecast import (
    ComparisonStatus,
    ForecastLoss,
    ProxyStatus,
    ScoreStatus,
    UnbiasedStatus,
    assess_calibration,
    compare_forecasts,
    forward_realized_variance,
    score_forecast,
    squared_return_noise_variance,
    variance_r2_ceiling,
)


def test_hedge_eval_pipeline_friction_cvar_inaction_and_sweep() -> None:
    paths = simulate_gbm_paths(spot=100.0, volatility=0.20, n_paths=40, n_steps=15, seed=9)
    assert paths.status is HedgePathStatus.OK

    targets_list = [
        short_call_targets(
            path=row,
            strike=100.0,
            volatility=0.20,
            dt_years=paths.dt_years,
        )
        for row in paths.paths
    ]
    dh_runs = [delta_hedge(t) for t in targets_list]
    bh_runs = [banded_hedge(t, warn_limit=0.10, exit_ratio=0.30) for t in targets_list]
    nh_runs = [never_hedge(t) for t in targets_list]
    st_runs = [single_threshold_hedge(t, threshold=0.10) for t in targets_list]

    assert dh_runs[0].kind is PolicyKind.DELTA
    assert st_runs[0].kind is PolicyKind.SINGLE_THRESHOLD

    pnl_dh = hedged_short_call_pnl(
        path_set=paths,
        holdings=[r.holdings for r in dh_runs],
        strike=100.0,
        premium=3.0,
        cost_rate=0.001,
    )
    pnl_nh = hedged_short_call_pnl(
        path_set=paths,
        holdings=[r.holdings for r in nh_runs],
        strike=100.0,
        premium=3.0,
        cost_rate=0.001,
    )
    pnl_bh = hedged_short_call_pnl(
        path_set=paths,
        holdings=[r.holdings for r in bh_runs],
        strike=100.0,
        premium=3.0,
        cost_rate=0.001,
    )
    assert pnl_dh.status is PnlStatus.OK and (pnl_dh.mean_cost or 0.0) > 0.0
    assert pnl_nh.mean_cost == 0.0

    tr = tail_risk(pnl_dh.pnl, alpha=0.10)
    assert tr.status is HedgeTailRiskStatus.OK
    oce = oce_cvar(pnl_dh.pnl, alpha=0.10)
    assert oce is not None and math.isclose(oce, tr.cvar or 0.0, rel_tol=1e-9)

    cmp = compare_cvar(
        baseline_pnl=pnl_nh.pnl,
        candidate_pnl=pnl_dh.pnl,
        alpha=0.10,
        n_resamples=100,
        seed=5,
    )
    assert cmp.status is HedgeTailRiskStatus.OK

    gaps, adjs = gaps_and_adjustments(targets=targets_list[0], holdings=bh_runs[0].holdings)
    prof = inaction_profile(gaps=gaps, adjustments=adjs)
    assert prof.status is InactionStatus.OK and prof.to_payload()["status"] == "ok"

    sweep = band_sweep(
        [
            BandRun(
                band=0.0,
                pnl=pnl_dh.pnl,
                costs=pnl_dh.costs,
                rebalances=tuple(r.rebalance_count for r in dh_runs),
                latched_steps=tuple(r.latched_steps for r in dh_runs),
            ),
            BandRun(
                band=0.10,
                pnl=pnl_bh.pnl,
                costs=pnl_bh.costs,
                rebalances=tuple(r.rebalance_count for r in bh_runs),
                latched_steps=tuple(r.latched_steps for r in bh_runs),
            ),
        ],
        alpha=0.10,
        n_splits=40,
        seed=3,
    )
    assert sweep.status is SweepStatus.OK
    assert sweep.in_sample_best_band in {0.0, 0.10}


def test_vol_forecast_proxy_losses_mz_and_dm() -> None:
    rng = random.Random(19)
    returns = [rng.gauss(0.0, 0.015) for _ in range(100)]
    fwd = forward_realized_variance(returns, horizon=5)
    assert fwd.status is ProxyStatus.OK and len(fwd.values) == 95
    noise = squared_return_noise_variance(horizon=1, return_kurtosis=3.0)
    assert noise == 2.0
    ceiling = variance_r2_ceiling(coefficient_of_variation=10.0, proxy_noise_variance=2.0)
    assert ceiling is not None and ceiling < 0.34

    true_var = list(fwd.values)
    good_f = [max(1e-6, v * 0.95 + 0.002) for v in true_var]
    bad_f = [max(1e-6, v * 0.30 + 0.08) for v in true_var]

    s_good = score_forecast(forecasts=good_f, outcomes=true_var, loss=ForecastLoss.QLIKE)
    s_bad = score_forecast(forecasts=bad_f, outcomes=true_var, loss=ForecastLoss.QLIKE)
    assert s_good.status is ScoreStatus.OK and s_good.is_robust_to_proxy_noise is True
    assert s_good.mean_loss is not None and s_bad.mean_loss is not None
    assert s_good.mean_loss < s_bad.mean_loss

    mz = assess_calibration(forecasts=good_f, outcomes=true_var, lag=4)
    assert mz.status is UnbiasedStatus.OK and mz.direction is not None

    dm = compare_forecasts(first=s_good, second=s_bad, horizon=5)
    assert dm.status is ComparisonStatus.OK
    assert dm.winner in {"first", "tie"}
    assert dm.is_robust_to_proxy_noise is True
    assert dm.to_payload()["reference_distribution"] == "normal_approximation"

    mismatch = compare_forecasts(
        first=s_good,
        second=score_forecast(forecasts=bad_f, outcomes=true_var, loss=ForecastLoss.MSE_VARIANCE),
        horizon=5,
    )
    assert mismatch.status is ComparisonStatus.LOSS_MISMATCH
