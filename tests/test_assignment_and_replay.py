"""Tests for early-assignment coverage semantics and deterministic snapshot replay."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

from option_kernel.core.assignment import (
    AssignmentMonitorConfig,
    AssignmentRiskReason,
    CoverageState,
    DividendCalendarEntry,
    EarlyAssignmentMonitor,
)
from option_kernel.core.execution import ExecutionSafetyConfig, ExecutionSafetyGate
from option_kernel.core.gates import GateEngine
from option_kernel.core.risk import AccountRiskConfig, AccountRiskGate
from option_kernel.core.stress import UnderlyingMarketState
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
    Quote,
)
from option_kernel.runtime.pipeline import DecisionPipeline
from option_kernel.runtime.replay import ReplayFrame, ReplayHarness


def _now() -> datetime:
    return datetime(2026, 12, 18, 15, 0, tzinfo=UTC)


def test_unchecked_dividend_calendar_is_never_reported_as_clear() -> None:
    now = _now()
    short_call = OptionContract(
        symbol="MSFT270115C00420000",
        underlying="MSFT",
        expiration=date(2027, 1, 15),
        strike=Decimal("420"),
        right=OptionRight.CALL,
    )
    account = AccountSnapshot(
        account_id="paper-01",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("15000"),
        buying_power=Decimal("15000"),
        positions=(
            Position(
                contract=short_call,
                quantity=-1,
                avg_cost=Decimal("6.00"),
                defined_max_loss=Decimal("500"),
            ),
        ),
    )

    # Calendar only contains SPY, NOT MSFT -> MSFT MUST be UNCHECKED, never CHECKED_CLEAR.
    report = EarlyAssignmentMonitor().evaluate(
        account=account,
        quotes={
            short_call.symbol: Quote(bid=Decimal("5.90"), ask=Decimal("6.10"), as_of=now),
        },
        market_states={
            "MSFT": UnderlyingMarketState(
                underlying="MSFT",
                spot=Decimal("422"),
                implied_vol=Measured.known(Decimal("0.22")),
            )
        },
        dividend_calendar={
            "SPY": DividendCalendarEntry(
                underlying="SPY",
                checked_as_of=now,
                next_ex_dividend_date=None,
            )
        },
        as_of=now,
    )

    assert report.overall_coverage == CoverageState.UNCHECKED
    assert report.assessments[0].coverage == CoverageState.UNCHECKED
    assert AssignmentRiskReason.DIVIDEND_CALENDAR_UNCHECKED in report.assessments[0].reasons


def test_dividend_extrinsic_shortfall_triggers_early_assignment_risk() -> None:
    now = _now()
    short_call = OptionContract(
        symbol="AAPL270115C00220000",
        underlying="AAPL",
        expiration=date(2027, 1, 15),
        strike=Decimal("220"),
        right=OptionRight.CALL,
    )
    account = AccountSnapshot(
        account_id="paper-01",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("15000"),
        buying_power=Decimal("15000"),
        positions=(
            Position(
                contract=short_call,
                quantity=-2,
                avg_cost=Decimal("10.00"),
                defined_max_loss=Decimal("800"),
            ),
        ),
    )

    # Spot=232, Strike=220 -> intrinsic=12.00; mid=12.15 -> extrinsic=0.15 < $0.25 div.
    report = EarlyAssignmentMonitor(AssignmentMonitorConfig(dividend_lookahead_days=3)).evaluate(
        account=account,
        quotes={
            short_call.symbol: Quote(bid=Decimal("12.10"), ask=Decimal("12.20"), as_of=now),
        },
        market_states={
            "AAPL": UnderlyingMarketState(
                underlying="AAPL",
                spot=Decimal("232"),
                implied_vol=Measured.known(Decimal("0.24")),
            )
        },
        dividend_calendar={
            "AAPL": DividendCalendarEntry(
                underlying="AAPL",
                checked_as_of=now,
                next_ex_dividend_date=date(2026, 12, 19),
                cash_dividend_per_share=Decimal("0.25"),
            )
        },
        as_of=now,
    )

    assert report.overall_coverage == CoverageState.RISK_DETECTED
    assert AssignmentRiskReason.DIVIDEND_EXTRINSIC_SHORTFALL in report.assessments[0].reasons
    assert report.assessments[0].estimated_assignment_notional == Decimal("44000")


def test_short_option_expiration_pin_zone_flags_delivery_risk() -> None:
    now = _now()
    expiring_put = OptionContract(
        symbol="SPY261218P00600000",
        underlying="SPY",
        expiration=date(2026, 12, 18),  # 0DTE!
        strike=Decimal("600"),
        right=OptionRight.PUT,
    )
    account = AccountSnapshot(
        account_id="paper-01",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("10000"),
        buying_power=Decimal("10000"),
        positions=(
            Position(
                contract=expiring_put,
                quantity=-1,
                avg_cost=Decimal("1.50"),
                defined_max_loss=Decimal("500"),
            ),
        ),
    )
    report = EarlyAssignmentMonitor().evaluate(
        account=account,
        quotes={expiring_put.symbol: Quote(bid=Decimal("1.20"), ask=Decimal("1.30"), as_of=now)},
        market_states={
            "SPY": UnderlyingMarketState(
                underlying="SPY",
                spot=Decimal("602"),  # Within 2% pin band of 600 strike on 0DTE.
                implied_vol=Measured.known(Decimal("0.18")),
            )
        },
        dividend_calendar={},
        as_of=now,
    )
    assert report.overall_coverage == CoverageState.RISK_DETECTED
    assert AssignmentRiskReason.EXPIRATION_PIN_DELIVERY in report.assessments[0].reasons


def test_replay_harness_is_byte_for_byte_deterministic() -> None:
    now = _now()
    spy_call = OptionContract(
        symbol="SPY270115C00600000",
        underlying="SPY",
        expiration=date(2027, 1, 15),
        strike=Decimal("600"),
        right=OptionRight.CALL,
    )
    account = AccountSnapshot(
        account_id="paper-01",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("18000"),
        buying_power=Decimal("18000"),
        portfolio_greeks=Measured.known(
            Greeks(delta=Decimal("0"), gamma=Decimal("0"), theta=Decimal("0"), vega=Decimal("0"))
        ),
    )
    quotes = {
        spy_call.symbol: Quote(
            bid=Decimal("5.00"),
            ask=Decimal("5.10"),
            as_of=now,
            open_interest=Measured.known(1200),
        )
    }
    markets = {
        "SPY": UnderlyingMarketState(
            underlying="SPY",
            spot=Decimal("600"),
            implied_vol=Measured.known(Decimal("0.18")),
        )
    }

    frames = (
        ReplayFrame(
            frame_id="f1",
            now=now,
            account=account,
            quotes=quotes,
            market_states=markets,
            intent=OrderIntent(
                intent_id="i-1",
                thesis_id="t-1",
                purpose=IntentPurpose.OPEN_RISK,
                legs=(OptionLeg(contract=spy_call, side=LegSide.BUY_TO_OPEN, quantity=1),),
                limit_price=Decimal("5.05"),
                max_defined_loss=Decimal("505"),
                created_at=now,
            ),
        ),
        # Second frame exceeds single-underlying risk cap -> deterministically blocked.
        ReplayFrame(
            frame_id="f2-oversized",
            now=now,
            account=account,
            quotes=quotes,
            market_states=markets,
            intent=OrderIntent(
                intent_id="i-2",
                thesis_id="t-2",
                purpose=IntentPurpose.OPEN_RISK,
                legs=(OptionLeg(contract=spy_call, side=LegSide.BUY_TO_OPEN, quantity=10),),
                limit_price=Decimal("5.05"),
                max_defined_loss=Decimal("5050"),
                created_at=now,
            ),
        ),
    )

    def _factory() -> DecisionPipeline:
        return DecisionPipeline(
            gate_engine=GateEngine(),
            risk_gate=AccountRiskGate(
                AccountRiskConfig(
                    max_account_risk_pct=Decimal("0.10"),
                    max_single_underlying_risk_pct=Decimal("0.04"),
                    max_stress_loss_pct=Decimal("0.10"),
                )
            ),
            execution_gate=ExecutionSafetyGate(ExecutionSafetyConfig(max_quote_age_seconds=15.0)),
        )

    harness = ReplayHarness(pipeline_factory=_factory)
    r1 = harness.run(frames)
    r2 = harness.run(frames)

    assert r1 == r2
    assert r1.total_frames == 2
    assert r1.approved_count == 1
    assert r1.blocked_count == 1
    assert r1.total_contract_violations == 0
