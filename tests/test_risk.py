"""Tests for Class A AccountRiskGate: in-flight risk, unknown Greeks, reduce-only immunity."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

from option_kernel.core.gates import GateEngine
from option_kernel.core.risk import AccountRiskConfig, AccountRiskGate
from option_kernel.core.types import (
    AccountSnapshot,
    Greeks,
    InFlightOrder,
    IntentPurpose,
    LegSide,
    Measured,
    OptionContract,
    OptionLeg,
    OptionRight,
    OrderIntent,
    Position,
)


def _contract(symbol: str, underlying: str, strike: str) -> OptionContract:
    return OptionContract(
        symbol=symbol,
        underlying=underlying,
        expiration=date(2027, 1, 15),
        strike=Decimal(strike),
        right=OptionRight.CALL,
    )


def _now() -> datetime:
    return datetime(2026, 12, 18, 15, 0, tzinfo=UTC)


def _base_account(
    *,
    net_liq: str = "25000",
    positions: tuple[Position, ...] = (),
    in_flight: tuple[InFlightOrder, ...] = (),
    greeks: Measured[Greeks] | None = None,
) -> AccountSnapshot:
    return AccountSnapshot(
        account_id="paper-01",
        as_of=_now(),
        net_liquidation=Decimal(net_liq),
        available_cash=Decimal("20000"),
        buying_power=Decimal("20000"),
        positions=positions,
        in_flight_orders=in_flight,
        portfolio_greeks=(
            greeks
            if greeks is not None
            else Measured.known(
                Greeks(
                    delta=Decimal("10"),
                    gamma=Decimal("1"),
                    theta=Decimal("-2"),
                    vega=Decimal("5"),
                )
            )
        ),
    )


def test_unknown_portfolio_greeks_blocks_risk_increasing_entry_never_coerced_to_zero() -> None:
    gate = AccountRiskGate(AccountRiskConfig())
    engine = GateEngine()
    c1 = _contract("SPY270115C00600000", "SPY", "600")
    intent = OrderIntent(
        intent_id="open-1",
        thesis_id="t-1",
        purpose=IntentPurpose.OPEN_RISK,
        legs=(OptionLeg(contract=c1, side=LegSide.BUY_TO_OPEN, quantity=1),),
        limit_price=Decimal("2.00"),
        max_defined_loss=Decimal("200"),
        created_at=_now(),
    )
    account = _base_account(greeks=Measured[Greeks].unknown("greeks_feed_missing"))

    summary = engine.evaluate(gate.evaluate(intent, account))
    assert summary.approved is False
    assert any("portfolio_greeks_known" in r for r in summary.blocking_reasons)


def test_in_flight_orders_count_toward_account_risk_cap() -> None:
    gate = AccountRiskGate(AccountRiskConfig(max_account_risk_pct=Decimal("0.04")))  # max = $1,000
    engine = GateEngine()
    c1 = _contract("QQQ270115C00500000", "QQQ", "500")
    intent = OrderIntent(
        intent_id="open-2",
        thesis_id="t-2",
        purpose=IntentPurpose.OPEN_RISK,
        legs=(OptionLeg(contract=c1, side=LegSide.BUY_TO_OPEN, quantity=1),),
        limit_price=Decimal("3.00"),
        max_defined_loss=Decimal("300"),
        created_at=_now(),
    )
    # Existing in-flight entry already reserves $800; adding $300 reaches $1,100 > $1,000 cap.
    account = _base_account(
        in_flight=(
            InFlightOrder(
                intent_id="working-1",
                underlying="SPY",
                purpose=IntentPurpose.OPEN_RISK,
                reserved_max_loss=Decimal("800"),
                submitted_at=_now(),
            ),
        )
    )

    summary = engine.evaluate(gate.evaluate(intent, account))
    assert summary.approved is False
    assert any("account_total_risk_cap" in r for r in summary.blocking_reasons)


def test_reduce_only_exit_immunity_bypasses_kill_switch_and_unknown_greeks() -> None:
    gate = AccountRiskGate(
        AccountRiskConfig(
            kill_switch_active=True,
            reduce_only_mode=True,
            block_entry_on_unknown_greeks=True,
        )
    )
    engine = GateEngine()
    c1 = _contract("SPY270115C00600000", "SPY", "600")
    account = _base_account(
        positions=(
            Position(
                contract=c1,
                quantity=2,
                avg_cost=Decimal("5.00"),
                defined_max_loss=Decimal("1000"),
                thesis_id="t-1",
                managed=True,
            ),
        ),
        greeks=Measured[Greeks].unknown("provider_timeout"),
    )
    close_intent = OrderIntent(
        intent_id="close-1",
        thesis_id="t-1",
        purpose=IntentPurpose.CLOSE_RISK,
        legs=(OptionLeg(contract=c1, side=LegSide.SELL_TO_CLOSE, quantity=2),),
        limit_price=Decimal("4.50"),
        max_defined_loss=Decimal("0"),
        created_at=_now(),
    )

    summary = engine.evaluate(gate.evaluate(close_intent, account))
    assert summary.approved is True


def test_fake_reduce_only_on_unmanaged_position_is_blocked() -> None:
    gate = AccountRiskGate(AccountRiskConfig())
    engine = GateEngine()
    c1 = _contract("SVXY270115C00050000", "SVXY", "50")
    account = _base_account(
        positions=(
            Position(
                contract=c1,
                quantity=1,
                avg_cost=Decimal("2.00"),
                defined_max_loss=Decimal("200"),
                managed=False,  # Owned outside this strategy; must never auto-liquidate!
            ),
        )
    )
    close_intent = OrderIntent(
        intent_id="bad-close-unmanaged",
        thesis_id="t-x",
        purpose=IntentPurpose.CLOSE_RISK,
        legs=(OptionLeg(contract=c1, side=LegSide.SELL_TO_CLOSE, quantity=1),),
        limit_price=Decimal("1.90"),
        max_defined_loss=Decimal("0"),
        created_at=_now(),
    )

    summary = engine.evaluate(gate.evaluate(close_intent, account))
    assert summary.approved is False
    assert any("unmanaged" in r for r in summary.blocking_reasons)
