"""Tests for pure-Python Black-Scholes pricing and correlated scenario stress engine."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from decimal import Decimal

from option_kernel.core.gates import GateEngine
from option_kernel.core.pricing import PricingInputs, black_scholes_price
from option_kernel.core.risk import AccountRiskConfig, AccountRiskGate
from option_kernel.core.stress import (
    ScenarioShock,
    ScenarioStressEngine,
    UnderlyingMarketState,
)
from option_kernel.core.types import (
    AccountSnapshot,
    Greeks,
    IntentPurpose,
    LegSide,
    Measured,
    OptionContract,
    OptionLeg,
    OptionRight,
    OrderIntent,
    Position,
    TriState,
)


def _now() -> datetime:
    return datetime(2026, 12, 18, 15, 0, tzinfo=UTC)


def test_black_scholes_put_call_parity_and_greeks_signs() -> None:
    spot = Decimal("100")
    strike = Decimal("105")
    t = Decimal("0.25")
    vol = Decimal("0.30")
    r = Decimal("0.05")
    q = Decimal("0.01")

    call = black_scholes_price(
        PricingInputs(
            spot=spot,
            strike=strike,
            time_to_expiry_years=t,
            volatility=vol,
            risk_free_rate=r,
            dividend_yield=q,
            right=OptionRight.CALL,
        )
    )
    put = black_scholes_price(
        PricingInputs(
            spot=spot,
            strike=strike,
            time_to_expiry_years=t,
            volatility=vol,
            risk_free_rate=r,
            dividend_yield=q,
            right=OptionRight.PUT,
        )
    )

    # Put-call parity: C - P == S*e^(-qT) - K*e^(-rT)
    lhs = float(call.price - put.price)
    rhs = 100.0 * math.exp(-0.01 * 0.25) - 105.0 * math.exp(-0.05 * 0.25)
    assert abs(lhs - rhs) < 1e-4

    # Greek sign invariants.
    assert Decimal("0") < call.greeks.delta < Decimal("1")
    assert Decimal("-1") < put.greeks.delta < Decimal("0")
    assert call.greeks.gamma > Decimal("0")
    assert abs(call.greeks.gamma - put.greeks.gamma) < Decimal("0.0001")
    assert call.greeks.vega > Decimal("0")
    assert call.greeks.theta < Decimal("0")
    assert call.intrinsic + call.extrinsic == call.price


def test_black_scholes_expiry_converges_to_intrinsic() -> None:
    itm_call = black_scholes_price(
        PricingInputs(
            spot=Decimal("110"),
            strike=Decimal("100"),
            time_to_expiry_years=Decimal("0"),
            volatility=Decimal("0.30"),
            right=OptionRight.CALL,
        )
    )
    assert itm_call.price == Decimal("10.000000")
    assert itm_call.intrinsic == Decimal("10.000000")
    assert itm_call.extrinsic == Decimal("0")
    assert itm_call.greeks.delta == Decimal("1.000000")


def test_correlated_multi_underlying_stress_catches_joint_breach_missed_by_per_trade_caps() -> None:
    now = _now()
    exp = date(2027, 1, 15)

    spy_long_put = OptionContract(
        symbol="SPY270115P00600000",
        underlying="SPY",
        expiration=exp,
        strike=Decimal("600"),
        right=OptionRight.PUT,
    )
    iwm_long_put = OptionContract(
        symbol="IWM270115P00240000",
        underlying="IWM",
        expiration=exp,
        strike=Decimal("240"),
        right=OptionRight.PUT,
    )
    nvda_long_put = OptionContract(
        symbol="NVDA270115P00140000",
        underlying="NVDA",
        expiration=exp,
        strike=Decimal("140"),
        right=OptionRight.PUT,
    )

    # Account already holds SPY and IWM long puts (each well within per-underlying risk caps).
    account = AccountSnapshot(
        account_id="paper-01",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("20000"),
        buying_power=Decimal("20000"),
        positions=(
            Position(
                contract=spy_long_put,
                quantity=2,
                avg_cost=Decimal("8.00"),
                defined_max_loss=Decimal("800"),
            ),
            Position(
                contract=iwm_long_put,
                quantity=3,
                avg_cost=Decimal("4.00"),
                defined_max_loss=Decimal("800"),
            ),
        ),
        portfolio_greeks=Measured.known(
            Greeks(
                delta=Decimal("-120"),
                gamma=Decimal("5"),
                theta=Decimal("-20"),
                vega=Decimal("40"),
            )
        ),
    )

    # Candidate adds NVDA long put — small alone, but correlated rally hurts all 3 puts jointly.
    candidate = OrderIntent(
        intent_id="open-nvda-put-1",
        thesis_id="bear-3",
        purpose=IntentPurpose.OPEN_RISK,
        legs=(OptionLeg(contract=nvda_long_put, side=LegSide.BUY_TO_OPEN, quantity=3),),
        limit_price=Decimal("4.50"),
        max_defined_loss=Decimal("800"),
        created_at=now,
    )

    markets = {
        "SPY": UnderlyingMarketState(
            underlying="SPY",
            spot=Decimal("600"),
            implied_vol=Measured.known(Decimal("0.18")),
            beta_to_market=Decimal("1.0"),
        ),
        "IWM": UnderlyingMarketState(
            underlying="IWM",
            spot=Decimal("240"),
            implied_vol=Measured.known(Decimal("0.22")),
            beta_to_market=Decimal("1.2"),
        ),
        "NVDA": UnderlyingMarketState(
            underlying="NVDA",
            spot=Decimal("140"),
            implied_vol=Measured.known(Decimal("0.45")),
            beta_to_market=Decimal("1.6"),
        ),
    }

    engine = ScenarioStressEngine()
    report = engine.evaluate(
        account=account,
        candidate=candidate,
        market_states=markets,
        as_of=now,
        scenarios=(
            ScenarioShock(
                name="joint_rally_8pct_vol_down_5",
                market_spot_shock_pct=Decimal("0.08"),
                iv_shock_abs=Decimal("-0.05"),
            ),
        ),
    )

    assert report.status == TriState.PASS
    assert report.worst_case_scenario == "joint_rally_8pct_vol_down_5"
    assert report.worst_case_loss.is_known
    assert report.worst_case_loss.value is not None
    assert report.worst_case_loss.value > Decimal("2000")

    # Per-trade & total defined-loss caps (15%) pass, yet 6% ($1,500) joint stress cap BLOCKS.
    risk_gate = AccountRiskGate(
        AccountRiskConfig(
            max_account_risk_pct=Decimal("0.15"),
            max_single_underlying_risk_pct=Decimal("0.06"),
            max_stress_loss_pct=Decimal("0.06"),
        )
    )
    summary = GateEngine().evaluate(risk_gate.evaluate(candidate, account, stress_report=report))
    assert summary.approved is False
    assert any("account_stress_loss_cap" in r for r in summary.blocking_reasons)


def test_unknown_implied_vol_produces_unknown_stress_and_blocks_entry_not_exit() -> None:
    now = _now()
    exp = date(2027, 1, 15)
    spy_call = OptionContract(
        symbol="SPY270115C00600000",
        underlying="SPY",
        expiration=exp,
        strike=Decimal("600"),
        right=OptionRight.CALL,
    )
    account = AccountSnapshot(
        account_id="paper-01",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("20000"),
        buying_power=Decimal("20000"),
        positions=(
            Position(
                contract=spy_call,
                quantity=1,
                avg_cost=Decimal("5.00"),
                defined_max_loss=Decimal("500"),
                managed=True,
            ),
        ),
        portfolio_greeks=Measured.known(
            Greeks(delta=Decimal("50"), gamma=Decimal("2"), theta=Decimal("-5"), vega=Decimal("10"))
        ),
    )
    markets = {
        "SPY": UnderlyingMarketState(
            underlying="SPY",
            spot=Decimal("600"),
            implied_vol=Measured[Decimal].unknown("iv_surface_stale"),
        )
    }

    report = ScenarioStressEngine().evaluate(
        account=account,
        market_states=markets,
        as_of=now,
    )
    assert report.status == TriState.UNKNOWN
    assert not report.worst_case_loss.is_known

    risk_gate = AccountRiskGate(AccountRiskConfig(max_stress_loss_pct=Decimal("0.05")))
    open_intent = OrderIntent(
        intent_id="open-more",
        thesis_id="t-1",
        purpose=IntentPurpose.INCREASE_RISK,
        legs=(OptionLeg(contract=spy_call, side=LegSide.BUY_TO_OPEN, quantity=1),),
        limit_price=Decimal("5.00"),
        max_defined_loss=Decimal("500"),
        created_at=now,
    )
    res_open = GateEngine().evaluate(risk_gate.evaluate(open_intent, account, stress_report=report))
    assert res_open.approved is False
    assert any("account_stress_report_known" in r for r in res_open.blocking_reasons)

    # Reduce-Only Exit Immunity: verified exit STILL passes even when stress is unknown!
    close_intent = OrderIntent(
        intent_id="close-1",
        thesis_id="t-1",
        purpose=IntentPurpose.CLOSE_RISK,
        legs=(OptionLeg(contract=spy_call, side=LegSide.SELL_TO_CLOSE, quantity=1),),
        limit_price=Decimal("5.00"),
        max_defined_loss=Decimal("0"),
        created_at=now,
    )
    res_close = GateEngine().evaluate(
        risk_gate.evaluate(close_intent, account, stress_report=report)
    )
    assert res_close.approved is True
