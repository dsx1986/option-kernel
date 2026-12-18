"""Mathematical invariant tests for v0.5 institutional options math & volatility modules."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from option_kernel import (
    AmericanPricingInputs,
    DiscreteDividend,
    Greeks,
    HarRvProvenanceStatus,
    HarRvStatus,
    IvJumpEvent,
    IvSolution,
    IvSolveStatus,
    JumpScanStatus,
    Measured,
    OhlcBar,
    OptionContract,
    OptionRight,
    Position,
    PricingInputs,
    StrikeCallQuote,
    VarianceDecompositionStatus,
    aggregate_portfolio_dollar_greeks,
    bar_return_components,
    black_scholes_price,
    classify_lee_mykland_return,
    close_to_close_volatility,
    compute_raw_merton_pricing,
    compute_raw_secondary_greeks,
    compute_secondary_greeks,
    compute_vanna,
    compute_variance_risk_premium,
    compute_vomma,
    daily_realized_variance_from_closes,
    decompose_realized_variance,
    european_price_bounds,
    ewma_volatility,
    extract_implied_distribution,
    forecast_har_rv_direct,
    garman_klass_volatility,
    har_rv_forecast,
    lee_mykland_critical_value,
    parkinson_volatility,
    price_american_crr,
    price_log_returns,
    raw_iv_bound_violation,
    reproject_delta_on_iv_jump,
    required_har_observations,
    rogers_satchell_volatility,
    scalar_cash_delta_dollars,
    scalar_gamma_dollars,
    scalar_gamma_dollars_1pct,
    scalar_theta_dollars,
    scalar_vega_dollars,
    simpson_integrate,
    solve_implied_volatility,
    solve_raw_implied_volatility,
    trim_bars_to_window,
    verify_har_rv_forward_projection,
    yang_zhang_float_volatility,
    yang_zhang_volatility,
)
from option_kernel.core.american import crr_price_and_boundary, crr_relative_bump_greeks


def _raw_bs_metrics(
    s: float, k: float, t: float, sigma: float, r: float, q: float, right: OptionRight
) -> tuple[float, float, float, float, float]:
    """Return raw (delta, gamma, raw_vega, rho, volga) for finite-difference cross-check."""
    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    cdf_d1 = 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))
    cdf_d2 = 0.5 * (1.0 + math.erf(d2 / math.sqrt(2.0)))
    disc_q = math.exp(-q * t)
    disc_r = math.exp(-r * t)
    delta = disc_q * cdf_d1 if right == OptionRight.CALL else -disc_q * (1.0 - cdf_d1)
    gamma = (disc_q * pdf) / (s * sigma * sqrt_t)
    vega = s * disc_q * pdf * sqrt_t
    rho = k * t * disc_r * cdf_d2 if right == OptionRight.CALL else -k * t * disc_r * (1.0 - cdf_d2)
    volga = vega * d1 * d2 / sigma
    return delta, gamma, vega, rho, volga


@pytest.mark.parametrize("right", [OptionRight.CALL, OptionRight.PUT])
def test_all_nine_higher_order_greeks_match_central_finite_differences(right: OptionRight) -> None:
    s, k, t, sigma, r, q = 105.0, 100.0, 0.35, 0.28, 0.045, 0.015
    res = compute_secondary_greeks(
        PricingInputs(
            spot=Decimal(str(s)),
            strike=Decimal(str(k)),
            time_to_expiry_years=Decimal(str(t)),
            volatility=Decimal(str(sigma)),
            risk_free_rate=Decimal(str(r)),
            dividend_yield=Decimal(str(q)),
            right=right,
        )
    )
    assert res.is_known and res.value is not None
    g = res.value

    ds = 1e-4
    dv = 1e-5
    dt = 1e-5

    _, gam_sp, _, _, _ = _raw_bs_metrics(s + ds, k, t, sigma, r, q, right)
    _, gam_sm, _, _, _ = _raw_bs_metrics(s - ds, k, t, sigma, r, q, right)
    d_vp, gam_vp, veg_vp, rho_vp, volga_vp = _raw_bs_metrics(s, k, t, sigma + dv, r, q, right)
    d_vm, gam_vm, veg_vm, rho_vm, volga_vm = _raw_bs_metrics(s, k, t, sigma - dv, r, q, right)
    # Moving calendar time forward by +dt decreases T by -dt.
    d_tp, gam_tp, veg_tp, _, _ = _raw_bs_metrics(s, k, t - dt, sigma, r, q, right)
    d_tm, gam_tm, veg_tm, _, _ = _raw_bs_metrics(s, k, t + dt, sigma, r, q, right)

    fd_vanna = (d_vp - d_vm) / (2.0 * dv)
    fd_volga = (veg_vp - veg_vm) / (2.0 * dv)
    fd_charm = (d_tp - d_tm) / (2.0 * dt)
    fd_veta = (veg_tp - veg_tm) / (2.0 * dt)
    fd_vera = (rho_vp - rho_vm) / (2.0 * dv)
    fd_speed = (gam_sp - gam_sm) / (2.0 * ds)
    fd_color = (gam_tp - gam_tm) / (2.0 * dt)
    fd_zomma = (gam_vp - gam_vm) / (2.0 * dv)
    fd_ultima = (volga_vp - volga_vm) / (2.0 * dv)

    assert math.isclose(float(g.vanna), fd_vanna, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(float(g.volga), fd_volga, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(float(g.charm), fd_charm, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(float(g.veta), fd_veta, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(float(g.vera), fd_vera, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(float(g.speed), fd_speed, rel_tol=1e-4, abs_tol=1e-5)
    assert math.isclose(float(g.color), fd_color, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(float(g.zomma), fd_zomma, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(float(g.ultima), fd_ultima, rel_tol=1e-3, abs_tol=1e-3)


def test_iv_solver_roundtrip_and_typed_no_arbitrage_diagnostics() -> None:
    true_iv = Decimal("0.345000")
    bs = black_scholes_price(
        PricingInputs(
            spot=Decimal("150"),
            strike=Decimal("155"),
            time_to_expiry_years=Decimal("0.20"),
            volatility=true_iv,
            risk_free_rate=Decimal("0.045"),
            dividend_yield=Decimal("0.01"),
            right=OptionRight.PUT,
        )
    )
    solved = solve_implied_volatility(
        market_price=bs.price,
        spot=Decimal("150"),
        strike=Decimal("155"),
        time_to_expiry_years=Decimal("0.20"),
        risk_free_rate=Decimal("0.045"),
        dividend_yield=Decimal("0.01"),
        right=OptionRight.PUT,
    )
    assert solved.converged is True
    assert solved.value is not None
    assert abs(solved.value - true_iv) < Decimal("0.0001")

    # Below-intrinsic quote returns typed failure with value=None and negative bound_distance.
    below = solve_implied_volatility(
        market_price=Decimal("8.00"),
        spot=Decimal("110"),
        strike=Decimal("100"),
        time_to_expiry_years=Decimal("0.25"),
        right=OptionRight.CALL,
    )
    assert below.status == IvSolveStatus.PRICE_BELOW_LOWER_BOUND
    assert below.value is None
    assert below.bound_distance is not None and below.bound_distance < Decimal("0")

    # Above upper bound returns typed failure.
    above = solve_implied_volatility(
        market_price=Decimal("115.00"),
        spot=Decimal("110"),
        strike=Decimal("100"),
        time_to_expiry_years=Decimal("0.25"),
        right=OptionRight.CALL,
    )
    assert above.status == IvSolveStatus.PRICE_ABOVE_UPPER_BOUND
    assert above.value is None

    # Constructing a failed IvSolution with a value is forbidden by schema invariant.
    with pytest.raises(ValidationError):
        IvSolution(status=IvSolveStatus.MAX_ITERATIONS_EXHAUSTED, value=Decimal("0.50"))


def test_american_crr_captures_put_and_discrete_dividend_call_early_exercise_premium() -> None:
    # Deep ITM American put has strictly positive early-exercise premium when r > 0.
    am_put = price_american_crr(
        AmericanPricingInputs(
            spot=Decimal("80"),
            strike=Decimal("100"),
            time_to_expiry_years=Decimal("0.50"),
            volatility=Decimal("0.25"),
            risk_free_rate=Decimal("0.05"),
            right=OptionRight.PUT,
            steps=120,
        )
    )
    assert am_put.american_price > am_put.european_price
    assert am_put.early_exercise_premium > Decimal("0.20")
    assert am_put.greeks.delta < Decimal("-0.80")

    # ITM American call with large discrete dividend has strictly positive early-exercise premium.
    am_call = price_american_crr(
        AmericanPricingInputs(
            spot=Decimal("120"),
            strike=Decimal("100"),
            time_to_expiry_years=Decimal("0.25"),
            volatility=Decimal("0.20"),
            risk_free_rate=Decimal("0.04"),
            right=OptionRight.CALL,
            discrete_dividends=(
                DiscreteDividend(ex_time_years=Decimal("0.10"), cash_amount=Decimal("4.00")),
            ),
            steps=120,
        )
    )
    assert am_call.american_price > am_call.european_price
    assert am_call.early_exercise_premium > Decimal("1.00")


def test_portfolio_dollar_greeks_aggregates_and_never_coerces_unknown_to_zero() -> None:
    c1 = OptionContract(
        symbol="SPY270115C00600000",
        underlying="SPY",
        expiration=date(2027, 1, 15),
        strike=Decimal("600"),
        right=OptionRight.CALL,
    )
    c2 = OptionContract(
        symbol="NVDA270115C00140000",
        underlying="NVDA",
        expiration=date(2027, 1, 15),
        strike=Decimal("140"),
        right=OptionRight.CALL,
    )
    positions = (
        Position(contract=c1, quantity=2, avg_cost=Decimal("5"), defined_max_loss=Decimal("1000")),
        Position(contract=c2, quantity=-1, avg_cost=Decimal("4"), defined_max_loss=Decimal("0")),
    )
    spots = {"SPY": Decimal("600"), "NVDA": Decimal("140")}
    known_greeks = {
        c1.symbol: Measured.known(
            Greeks(
                delta=Decimal("0.50"),
                gamma=Decimal("0.01"),
                theta=Decimal("-0.10"),
                vega=Decimal("0.40"),
            )
        ),
        c2.symbol: Measured.known(
            Greeks(
                delta=Decimal("0.40"),
                gamma=Decimal("0.02"),
                theta=Decimal("-0.08"),
                vega=Decimal("0.15"),
            )
        ),
    }

    agg = aggregate_portfolio_dollar_greeks(
        positions=positions,
        spots=spots,
        position_greeks=known_greeks,
        betas={"SPY": Decimal("1.0"), "NVDA": Decimal("1.7")},
    )
    assert agg.is_known and agg.value is not None
    # SPY cash delta = 0.5 * 600 * 100 * 2 = +60,000; NVDA = 0.4 * 140 * 100 * -1 = -5,600.
    assert agg.value.cash_delta_dollars == Decimal("54400.00")
    assert agg.value.beta_weighted_delta_dollars == Decimal("50480.00")

    # If one leg has unknown Greeks, aggregate MUST be unknown (never silently 0).
    partial_greeks = {
        c1.symbol: known_greeks[c1.symbol],
        c2.symbol: Measured[Greeks].unknown("provider_gap"),
    }
    agg_unknown = aggregate_portfolio_dollar_greeks(
        positions=positions,
        spots=spots,
        position_greeks=partial_greeks,
    )
    assert agg_unknown.is_known is False


def test_breeden_litzenberger_butterfly_arbitrage_and_yang_zhang_har_vrp() -> None:
    # Clean BS chain produces arbitrage-free density centered near forward ~101.13.
    clean_chain = [
        StrikeCallQuote(
            strike=Decimal(str(k)),
            call_price=black_scholes_price(
                PricingInputs(
                    spot=Decimal("100"),
                    strike=Decimal(str(k)),
                    time_to_expiry_years=Decimal("0.25"),
                    volatility=Decimal("0.25"),
                    risk_free_rate=Decimal("0.045"),
                    right=OptionRight.CALL,
                )
            ).price,
        )
        for k in range(70, 135, 5)
    ]
    dist = extract_implied_distribution(
        call_slice=clean_chain, time_to_expiry_years=Decimal("0.25")
    )
    assert dist.is_known and dist.value is not None
    assert dist.value.has_arbitrage_violation is False
    assert Decimal("98") < dist.value.implied_mean < Decimal("104")
    assert Decimal("10") < dist.value.implied_std < Decimal("15")

    # Perturbing strike 100 upward creates concave butterfly arbitrage -> flagged!
    arb_chain = [
        StrikeCallQuote(strike=Decimal("90"), call_price=Decimal("12.50")),
        StrikeCallQuote(strike=Decimal("95"), call_price=Decimal("7.50")),
        StrikeCallQuote(strike=Decimal("100"), call_price=Decimal("6.80")),
        StrikeCallQuote(strike=Decimal("105"), call_price=Decimal("2.20")),
        StrikeCallQuote(strike=Decimal("110"), call_price=Decimal("0.60")),
    ]
    arb_dist = extract_implied_distribution(
        call_slice=arb_chain, time_to_expiry_years=Decimal("0.25")
    )
    assert arb_dist.is_known and arb_dist.value is not None
    assert arb_dist.value.has_arbitrage_violation is True
    assert Decimal("100") in arb_dist.value.butterfly_arbitrage_strikes

    # Yang-Zhang decomposes overnight jumps cleanly.
    start = date(2026, 10, 1)
    bars = [
        OhlcBar(
            trading_date=start + timedelta(days=i),
            open=Decimal("100") + Decimal(str(2.0 if i % 2 == 0 else -2.0)),
            high=Decimal("100.5") + Decimal(str(2.0 if i % 2 == 0 else -2.0)),
            low=Decimal("99.5") + Decimal(str(2.0 if i % 2 == 0 else -2.0)),
            close=Decimal("100.0") + Decimal(str(2.0 if i % 2 == 0 else -2.0)),
        )
        for i in range(12)
    ]
    yz = yang_zhang_volatility(bars)
    assert yz.is_known and yz.value is not None
    assert yz.value.yang_zhang_vol > Decimal("0.20")
    assert yz.value.overnight_variance_share > Decimal("0.80")

    # HAR-RV requires >= 22 observations and computes weighted forecast.
    assert har_rv_forecast([Decimal("0.20")] * 10).is_known is False
    har = har_rv_forecast([Decimal("0.20")] * 22)
    assert har.is_known and har.value == Decimal("0.200000")

    # VRP computes IV^2 - RV^2 and propagates unknown.
    vrp = compute_variance_risk_premium(
        implied_vol=Measured.known(Decimal("0.30")),
        realized_vol=har,
    )
    assert vrp.is_known and vrp.value is not None
    assert vrp.value.vrp_variance_spread == Decimal("0.050000")
    assert (
        compute_variance_risk_premium(
            implied_vol=Measured[Decimal].unknown("stale"),
            realized_vol=har,
        ).is_known
        is False
    )


def test_raw_secondary_greeks_and_scalar_dollar_conventions() -> None:
    raw = compute_raw_secondary_greeks(
        is_call=True,
        spot=105.0,
        strike=100.0,
        time_to_expiry_years=0.25,
        volatility=0.28,
        risk_free_rate=0.04,
        dividend_yield=0.015,
    )
    raw_put = compute_raw_secondary_greeks(
        is_call=False,
        spot=105.0,
        strike=100.0,
        time_to_expiry_years=0.25,
        volatility=0.28,
        risk_free_rate=0.04,
        dividend_yield=0.015,
    )
    assert raw.is_known and raw.value is not None
    assert raw_put.is_known and raw_put.value is not None
    assert math.isclose(raw.value.vera, raw_put.value.vera, rel_tol=1e-12)
    assert raw.value.veta < 0.0
    assert raw.value.color > 0.0

    # Quantized compute_secondary_greeks matches compute_raw_secondary_greeks.
    quant = compute_secondary_greeks(
        PricingInputs(
            spot=Decimal("105"),
            strike=Decimal("100"),
            time_to_expiry_years=Decimal("0.25"),
            volatility=Decimal("0.28"),
            risk_free_rate=Decimal("0.04"),
            dividend_yield=Decimal("0.015"),
            right=OptionRight.CALL,
        )
    )
    assert quant.is_known and quant.value is not None
    assert abs(float(quant.value.vanna) - raw.value.vanna) < 1e-5

    # Invalid inputs refuse safely.
    assert (
        compute_raw_secondary_greeks(
            is_call=True,
            spot=-1.0,
            strike=100.0,
            time_to_expiry_years=0.25,
            volatility=0.25,
            risk_free_rate=0.04,
        ).unknown_reason
        == "spot_not_positive_finite"
    )

    # Scalar dollar Greeks honor both per_unit_vol and per_1pct_vol conventions.
    assert math.isclose(scalar_cash_delta_dollars(0.5, 600.0, 200.0), 60000.0)
    assert math.isclose(scalar_gamma_dollars(0.01, 600.0, 200.0), 720000.0)
    assert math.isclose(scalar_gamma_dollars_1pct(0.01, 600.0, 200.0), 36.0)
    assert math.isclose(scalar_theta_dollars(-0.1, 200.0), -20.0)
    assert math.isclose(scalar_vega_dollars(25.0, 200.0, vega_unit="per_unit_vol"), 50.0)
    assert math.isclose(scalar_vega_dollars(0.25, 200.0, vega_unit="per_1pct_vol"), 50.0)


def test_lee_mykland_non_bridged_returns_and_jump_self_exclusion() -> None:
    returns = price_log_returns((1.0, 2.0, None, 4.0, 8.0))
    assert returns == (None, math.log(2.0), None, None, math.log(2.0))
    assert price_log_returns((1.0, 0.0, 2.0)) == (None, None, None)

    crit = lee_mykland_critical_value(50, 0.05)
    assert crit is not None and crit > 2.0
    small = classify_lee_mykland_return(
        (0.01, -0.02, 0.01, 0.01),
        index=3,
        local_volatility_window=4,
        critical_value=3.0,
    )
    large = classify_lee_mykland_return(
        (0.01, -0.02, 0.01, 0.50),
        index=3,
        local_volatility_window=4,
        critical_value=3.0,
    )
    assert small.sigma == large.sigma
    assert small.is_jump is False
    assert large.is_jump is True


def test_har_rv_direct_ols_projection_guards_and_provenance() -> None:
    rng = random.Random(42)
    horizon = 30
    n_obs = required_har_observations(horizon) + 80
    long_run = (0.20**2) / 252.0
    state = long_run
    series: list[float] = []
    for _ in range(n_obs):
        state = 0.88 * state + 0.12 * long_run
        val = state * math.exp(rng.gauss(0.0, 0.35))
        series.append(val)
        state = 0.85 * state + 0.15 * val

    res = forecast_har_rv_direct(series, horizon_days=horizon)
    assert res.status is HarRvStatus.OK
    assert res.annualized_vol is not None and 0.14 < res.annualized_vol < 0.32
    assert res.coefficients is not None

    # Exact scale equivariance under annualization_factor=1 vs 252.
    unscaled = forecast_har_rv_direct(series, horizon_days=horizon, annualization_factor=1)
    assert unscaled.status is HarRvStatus.OK
    assert unscaled.forecast_annualized_variance is not None
    assert res.forecast_annualized_variance is not None
    assert math.isclose(
        res.forecast_annualized_variance,
        unscaled.forecast_annualized_variance * 252.0,
        rel_tol=1e-6,
    )

    # Constant series -> DEGENERATE_DESIGN, negative input -> NEGATIVE_VARIANCE_INPUT,
    # non-stationary persistence -> NON_STATIONARY with None numeric forecast.
    assert (
        forecast_har_rv_direct([0.0002] * n_obs, horizon_days=horizon).status
        is HarRvStatus.DEGENERATE_DESIGN
    )
    assert (
        forecast_har_rv_direct([-1e-4] * 100, horizon_days=horizon).status
        is HarRvStatus.NEGATIVE_VARIANCE_INPUT
    )
    assert (
        forecast_har_rv_direct(
            series,
            horizon_days=horizon,
            max_persistence=res.coefficients.persistence,
        ).status
        is HarRvStatus.NON_STATIONARY
    )
    assert daily_realized_variance_from_closes([100.0, None, 101.0]) is None

    # Independent normal-equation orthogonality provenance passes on true forward projection.
    assert res.annualized_vol is not None
    prov = verify_har_rv_forward_projection(
        series,
        forecast=res,
        published_annualized_vol=res.annualized_vol,
        horizon_days=horizon,
    )
    assert prov.status is HarRvProvenanceStatus.OK
    assert prov.max_orthogonality_cosine is not None and prov.max_orthogonality_cosine < 1e-8


def test_raw_merton_pricing_and_raw_iv_solver_roundtrip_and_bounds() -> None:
    snap = compute_raw_merton_pricing(
        is_call=True,
        spot=105.0,
        strike=100.0,
        time_to_expiry_years=0.25,
        volatility=0.31,
        risk_free_rate=0.04,
        dividend_yield=0.025,
    )
    assert snap is not None
    calls = 0

    def _custom_price(sigma: float) -> float | None:
        nonlocal calls
        calls += 1
        out = compute_raw_merton_pricing(
            is_call=True,
            spot=105.0,
            strike=100.0,
            time_to_expiry_years=0.25,
            volatility=sigma,
            risk_free_rate=0.04,
            dividend_yield=0.025,
        )
        return out.price if out is not None else None

    sol = solve_raw_implied_volatility(
        is_call=True,
        market_price=snap.price,
        spot=105.0,
        strike=100.0,
        time_to_expiry_years=0.25,
        risk_free_rate=0.04,
        dividend_yield=0.025,
        price_fn=_custom_price,
    )
    assert sol.converged is True and sol.value is not None
    assert math.isclose(sol.value, 0.31, abs_tol=1e-7)
    assert calls <= 12

    low, high = european_price_bounds(
        is_call=True,
        spot=105.0,
        strike=100.0,
        time_to_expiry_years=0.25,
        risk_free_rate=0.04,
        dividend_yield=0.025,
    )
    assert low > 0.0 and high > low
    viol = raw_iv_bound_violation(
        is_call=True,
        market_price=low - 1.0,
        spot=105.0,
        strike=100.0,
        time_to_expiry_years=0.25,
        risk_free_rate=0.04,
        dividend_yield=0.025,
    )
    assert viol is not None and viol[0] == "price_below_lower_bound" and math.isclose(viol[1], -1.0)
    assert (
        solve_raw_implied_volatility(
            is_call=True,
            market_price=0.0,
            spot=105.0,
            strike=100.0,
            time_to_expiry_years=0.25,
            risk_free_rate=0.04,
        ).status
        == "non_positive_price"
    )


def test_vanna_vomma_and_iv_jump_delta_reprojection() -> None:
    @dataclass
    class _Pos:
        position_id: str
        symbol: str
        delta: float
        vanna: float | None

    vanna = compute_vanna(spot=100.0, strike=110.0, t_years=0.25, sigma=0.30, r=0.04)
    vomma = compute_vomma(spot=100.0, strike=110.0, t_years=0.25, sigma=0.30, r=0.04)
    raw = compute_raw_secondary_greeks(
        is_call=True,
        spot=100.0,
        strike=110.0,
        time_to_expiry_years=0.25,
        volatility=0.30,
        risk_free_rate=0.04,
    )
    assert raw.is_known and raw.value is not None
    assert math.isclose(vanna, raw.value.vanna)
    assert math.isclose(vomma, raw.value.volga)
    with pytest.raises(ValueError):
        compute_vanna(spot=0.0, strike=110.0, t_years=0.25, sigma=0.30)

    ev = IvJumpEvent(symbol="SPY", iv_before=0.20, iv_after=0.25)
    out = reproject_delta_on_iv_jump(
        [_Pos("p1", "SPY", 0.4, 5.0), _Pos("p2", "QQQ", 0.2, 3.0)],
        ev,
    )
    assert out[0].direction == "long_delta" and math.isclose(out[0].delta_shift, 0.25)
    assert out[1].direction == "flat" and out[1].delta_shift == 0.0
    missing, invalid, measured_zero = reproject_delta_on_iv_jump(
        [
            _Pos("p3", "SPY", 0.4, None),
            _Pos("p4", "SPY", 0.4, math.nan),
            _Pos("p5", "SPY", 0.4, 0.0),
        ],
        ev,
    )
    for unmeasured in (missing, invalid):
        assert unmeasured.vanna is None and unmeasured.rationale["applicable"] is False
        assert unmeasured.delta_after == unmeasured.delta_before
    assert measured_zero.vanna == 0.0 and measured_zero.rationale["applicable"] is True


def test_float_ohlc_realized_vols_variance_decomposition_and_simpson() -> None:
    @dataclass(frozen=True)
    class _Bar:
        open: float | None
        high: float | None
        low: float | None
        close: float | None

    rng = random.Random(7)
    bars: list[_Bar] = []
    close = 100.0
    for idx in range(40):
        gap = 0.06 if idx == 36 else rng.gauss(0.0, 0.004)
        open_ = close * (1.0 + gap)
        close = open_ * (1.0 + rng.gauss(0.0, 0.008))
        high = max(open_, close) * 1.003
        low = min(open_, close) * 0.997
        bars.append(_Bar(open_, high, low, close))

    trimmed = trim_bars_to_window(bars, 20)
    assert len(trimmed) == 21
    assert bar_return_components(trimmed[0], trimmed[1]) is not None
    c2c = close_to_close_volatility(trimmed)
    pk = parkinson_volatility(trimmed)
    gk = garman_klass_volatility(trimmed)
    rs = rogers_satchell_volatility(trimmed)
    yz = yang_zhang_float_volatility(trimmed)
    ew = ewma_volatility(trimmed)
    assert all(x is not None and x > 0.0 for x in (c2c, pk, gk, rs, yz, ew))

    decomp = decompose_realized_variance(bars, window_days=20)
    assert decomp.status is VarianceDecompositionStatus.OK
    assert decomp.jump_status is JumpScanStatus.OK
    assert decomp.jump_days == 1
    assert decomp.total_variance is not None and c2c is not None
    assert math.isclose(math.sqrt(decomp.total_variance), c2c, rel_tol=1e-12)
    integral = simpson_integrate(lambda x: x * x, 0.0, 1.0, nodes=21)
    assert integral is not None and abs(integral - 1.0 / 3.0) <= 1e-12


def test_crr_boundary_and_relative_bumps_share_the_discrete_lattice() -> None:
    t = 0.5
    price, boundary = crr_price_and_boundary(
        option_type="P",
        spot=80.0,
        strike=100.0,
        time_to_expiry_years=t,
        risk_free_rate=0.05,
        dividend_yield=0.0,
        implied_volatility=0.25,
        steps=120,
        capture_boundary=True,
    )
    reference = price_american_crr(
        AmericanPricingInputs(
            spot=Decimal("80"),
            strike=Decimal("100"),
            time_to_expiry_years=Decimal("0.50"),
            volatility=Decimal("0.25"),
            risk_free_rate=Decimal("0.05"),
            right=OptionRight.PUT,
            steps=120,
        )
    )
    assert abs(float(reference.american_price) - price) <= 5e-7
    assert len(boundary) == 120
    assert boundary[0][0] == t and math.isclose(boundary[-1][0], t / 120)
    assert any(exercise is not None for _, exercise in boundary)
    delta, gamma, theta, vega, rho, charm, vanna = crr_relative_bump_greeks(
        option_type="P",
        spot=80.0,
        strike=100.0,
        time_to_expiry_years=t,
        risk_free_rate=0.05,
        dividend_yield=0.0,
        implied_volatility=0.25,
        steps=120,
        base_value=price,
    )
    assert delta is not None and delta < 0
    assert gamma is not None and gamma >= -1e-10
    assert rho is not None and rho <= 0
    assert theta is not None and charm is not None and vanna is not None
    values = [
        crr_price_and_boundary(
            option_type="P",
            spot=80.0,
            strike=100.0,
            time_to_expiry_years=t,
            risk_free_rate=0.05,
            dividend_yield=0.0,
            implied_volatility=vol,
            steps=120,
            capture_boundary=False,
        )[0]
        for vol in (0.2525, 0.2475)
    ]
    assert vega is not None and math.isclose(vega, (values[0] - values[1]) / 2, abs_tol=1e-12)


def test_crr_intraday_bumps_withhold_time_derivatives() -> None:
    t = 0.25 / 365
    price, boundary = crr_price_and_boundary(
        option_type="C",
        spot=100.0,
        strike=100.0,
        time_to_expiry_years=t,
        risk_free_rate=0.04,
        dividend_yield=0.02,
        implied_volatility=0.20,
        steps=20,
        capture_boundary=False,
    )
    greeks = crr_relative_bump_greeks(
        option_type="C",
        spot=100.0,
        strike=100.0,
        time_to_expiry_years=t,
        risk_free_rate=0.04,
        dividend_yield=0.02,
        implied_volatility=0.20,
        steps=20,
        base_value=price,
    )
    assert price > 0.0 and boundary == []
    assert greeks[2] is None and greeks[5] is None
    with pytest.raises(ValueError):
        crr_price_and_boundary(
            option_type="P",
            spot=100.0,
            strike=100.0,
            time_to_expiry_years=t,
            risk_free_rate=0.04,
            dividend_yield=math.nan,
            implied_volatility=0.20,
            steps=20,
            capture_boundary=True,
        )
