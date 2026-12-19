"""Unit tests for the Heston (1993) / Albrecher (2006) stochastic-volatility suite."""

from __future__ import annotations

import math

import pytest

from option_kernel import (
    FellerStatus,
    HestonCalibrationConfig,
    HestonCalibrationObservation,
    HestonCalibrationStatus,
    HestonParameters,
    HestonPricingConfig,
    HestonPricingStatus,
    HestonResidualConfig,
    HestonResidualStatus,
    ResidualPoint,
    aggregate_heston_residual,
    calibrate_heston_parameters,
    compute_heston_call_price,
    compute_heston_implied_vol,
    compute_heston_put_price,
    compute_raw_merton_pricing,
    generate_heston_paths,
    heston_feller_margin,
)


def test_heston_pricing_bs_limit_parity_and_iv_inversion() -> None:
    # Low vol-of-vol with v_0 == theta reproduces Black-Scholes-Merton closely.
    params = HestonParameters(kappa=2.0, theta=0.04, sigma_v=1.0e-3, rho=0.0, v_0=0.04)
    cfg = HestonPricingConfig(integration_upper_bound=200.0, integration_step=0.25)
    spot, strike, ttm, r, q = 100.0, 100.0, 0.5, 0.04, 0.01

    call = compute_heston_call_price(
        spot=spot,
        strike=strike,
        time_to_expiry=ttm,
        risk_free_rate=r,
        dividend_yield=q,
        params=params,
        config=cfg,
    )
    put = compute_heston_put_price(
        spot=spot,
        strike=strike,
        time_to_expiry=ttm,
        risk_free_rate=r,
        dividend_yield=q,
        params=params,
        config=cfg,
    )
    assert call.status is HestonPricingStatus.OK
    assert put.status is HestonPricingStatus.OK

    bsm = compute_raw_merton_pricing(
        is_call=True,
        spot=spot,
        strike=strike,
        time_to_expiry_years=ttm,
        risk_free_rate=r,
        dividend_yield=q,
        volatility=0.2,
    )
    assert bsm is not None
    assert call.price == pytest.approx(bsm.price, abs=0.02)
    # Put-call parity
    parity_diff = (call.price - put.price) - (
        spot * math.exp(-q * ttm) - strike * math.exp(-r * ttm)
    )
    assert parity_diff == pytest.approx(0.0, abs=1.0e-9)

    iv_call = compute_heston_implied_vol(
        spot=spot,
        strike=strike,
        time_to_expiry=ttm,
        risk_free_rate=r,
        dividend_yield=q,
        params=params,
        option_type="call",
        config=cfg,
    )
    assert iv_call.status is HestonPricingStatus.OK
    assert iv_call.implied_vol == pytest.approx(0.20, abs=0.005)

    assert (
        compute_heston_call_price(
            spot=-1.0,
            strike=strike,
            time_to_expiry=ttm,
            risk_free_rate=r,
            dividend_yield=q,
            params=params,
        ).status
        is HestonPricingStatus.INVALID_CONTRACT
    )
    assert (
        compute_heston_implied_vol(
            spot=spot,
            strike=strike,
            time_to_expiry=ttm,
            risk_free_rate=r,
            dividend_yield=q,
            params=params,
            option_type="straddle",
        ).status
        is HestonPricingStatus.INVALID_OPTION_TYPE
    )


def test_heston_calibration_and_residual_aggregation() -> None:
    target = HestonParameters(kappa=2.5, theta=0.05, sigma_v=0.35, rho=-0.6, v_0=0.04)
    assert heston_feller_margin(target) == pytest.approx(2.0 * 2.5 * 0.05 - 0.35**2)
    pricing_cfg = HestonPricingConfig(integration_upper_bound=120.0, integration_step=0.5)
    obs: list[HestonCalibrationObservation] = []
    for strike in (90.0, 95.0, 100.0, 105.0, 110.0):
        iv_res = compute_heston_implied_vol(
            spot=100.0,
            strike=strike,
            time_to_expiry=0.25,
            risk_free_rate=0.04,
            dividend_yield=0.0,
            params=target,
            option_type="call",
            config=pricing_cfg,
        )
        assert iv_res.status is HestonPricingStatus.OK
        obs.append(
            HestonCalibrationObservation(
                strike=strike,
                time_to_expiry=0.25,
                option_type="call",
                market_implied_vol=iv_res.implied_vol,
            )
        )

    cal = calibrate_heston_parameters(
        observations=obs,
        spot=100.0,
        risk_free_rate=0.04,
        dividend_yield=0.0,
        initial_parameters=HestonParameters(
            kappa=2.0, theta=0.045, sigma_v=0.30, rho=-0.5, v_0=0.042
        ),
        config=HestonCalibrationConfig(
            max_iterations=25,
            pricing_config=pricing_cfg,
        ),
    )
    assert cal.status in {HestonCalibrationStatus.OK, HestonCalibrationStatus.NOT_CONVERGED}
    assert cal.parameters is not None
    assert cal.loss < 1.0e-3
    assert cal.observations_used == 5

    empty_cal = calibrate_heston_parameters(
        observations=(),
        spot=100.0,
        risk_free_rate=0.04,
        dividend_yield=0.0,
    )
    assert empty_cal.status is HestonCalibrationStatus.EMPTY_OBSERVATIONS

    points = [
        ResidualPoint(
            symbol="ASSET_A",
            expiry_label="90d",
            strike=100.0,
            time_to_expiry=0.25,
            option_type="call",
            market_implied_vol=obs[2].market_implied_vol,
            svi_implied_vol=obs[2].market_implied_vol + 0.005,
        ),
        ResidualPoint(
            symbol="ASSET_B",
            expiry_label="30d",
            strike=-5.0,
            time_to_expiry=0.1,
            option_type="put",
            market_implied_vol=0.25,
            svi_implied_vol=0.25,
        ),
    ]
    summary = aggregate_heston_residual(
        points,
        HestonResidualConfig(
            spot=100.0,
            risk_free_rate=0.04,
            dividend_yield=0.0,
            params=target,
            pricing_config=pricing_cfg,
        ),
    )
    assert summary.status is HestonResidualStatus.OK
    assert summary.total_samples == 1
    assert summary.total_skipped == 1
    assert len(summary.buckets) == 2
    assert summary.grand_heston_vs_market_mean_bps == pytest.approx(0.0, abs=1.0e-6)
    assert summary.grand_heston_vs_svi_mean_bps == pytest.approx(50.0, abs=1.0e-6)


def test_heston_simulation_feller_and_refusal() -> None:
    violating = HestonParameters(kappa=0.5, theta=0.02, sigma_v=0.8, rho=-0.7, v_0=0.02)
    draw = generate_heston_paths(
        spot=100.0,
        parameters=violating,
        n_paths=40,
        n_steps=20,
        dt_years=1.0 / 252.0,
        seed=7,
    )
    assert draw.feller_status is FellerStatus.VIOLATED
    assert draw.feller_margin is not None and draw.feller_margin < 0.0
    assert len(draw.price_paths) == 40
    assert len(draw.variance_paths) == 40
    assert all(len(row) == 21 and row[0] == 100.0 for row in draw.price_paths)
    assert all(v >= 0.0 for row in draw.variance_paths for v in row)
    assert draw.zero_variance_fraction is not None

    satisfied = HestonParameters(kappa=3.0, theta=0.04, sigma_v=0.2, rho=-0.5, v_0=0.04)
    clean_draw = generate_heston_paths(
        spot=100.0,
        parameters=satisfied,
        n_paths=20,
        n_steps=10,
        seed=7,
    )
    assert clean_draw.feller_status is FellerStatus.SATISFIED
    assert clean_draw.zero_variance_steps == 0

    refused = generate_heston_paths(spot=-10.0, parameters=satisfied)
    assert refused.feller_status is FellerStatus.NOT_EVALUATED
    assert refused.price_paths == ()
    assert refused.feller_margin is None
