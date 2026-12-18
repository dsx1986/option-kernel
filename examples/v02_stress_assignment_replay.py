"""v0.2 demonstration: joint scenario stress, dividend/pin coverage, and deterministic replay."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

from option_kernel import (
    AccountRiskConfig,
    AccountRiskGate,
    AccountSnapshot,
    DecisionPipeline,
    DividendCalendarEntry,
    ExecutionSafetyConfig,
    ExecutionSafetyGate,
    GateEngine,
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
    ReplayFrame,
    ReplayHarness,
    UnderlyingMarketState,
)


def main() -> None:
    now = datetime(2026, 12, 18, 15, 0, tzinfo=UTC)
    exp_jan = date(2027, 1, 15)

    spy_put = OptionContract(
        symbol="SPY270115P00600000",
        underlying="SPY",
        expiration=exp_jan,
        strike=Decimal("600"),
        right=OptionRight.PUT,
    )
    aapl_short_call = OptionContract(
        symbol="AAPL270115C00220000",
        underlying="AAPL",
        expiration=exp_jan,
        strike=Decimal("220"),
        right=OptionRight.CALL,
    )

    markets = {
        "SPY": UnderlyingMarketState(
            underlying="SPY",
            spot=Decimal("600"),
            implied_vol=Measured.known(Decimal("0.18")),
        ),
        "AAPL": UnderlyingMarketState(
            underlying="AAPL",
            spot=Decimal("232"),
            implied_vol=Measured.known(Decimal("0.24")),
        ),
    }

    quotes = {
        spy_put.symbol: Quote(
            bid=Decimal("7.90"),
            ask=Decimal("8.10"),
            as_of=now,
            open_interest=Measured.known(3200),
        ),
        aapl_short_call.symbol: Quote(
            bid=Decimal("12.10"),
            ask=Decimal("12.20"),
            as_of=now,
            open_interest=Measured.known(1800),
        ),
    }

    base_account = AccountSnapshot(
        account_id="paper-01",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("18000"),
        buying_power=Decimal("18000"),
        positions=(
            Position(
                contract=aapl_short_call,
                quantity=-1,
                avg_cost=Decimal("10.00"),
                defined_max_loss=Decimal("500"),
                thesis_id="aapl-cc-1",
            ),
        ),
        portfolio_greeks=Measured.known(
            Greeks(
                delta=Decimal("-60"),
                gamma=Decimal("-2"),
                theta=Decimal("6"),
                vega=Decimal("-12"),
            )
        ),
    )

    frames = (
        # Frame 1: AAPL ex-div calendar NOT checked -> explicit UNCHECKED coverage; entry approved.
        ReplayFrame(
            frame_id="frame-1-unchecked-div",
            now=now,
            account=base_account,
            quotes=quotes,
            market_states=markets,
            dividend_calendar={},
            intent=OrderIntent(
                intent_id="spy-put-1",
                thesis_id="hedge-1",
                purpose=IntentPurpose.OPEN_RISK,
                legs=(OptionLeg(contract=spy_put, side=LegSide.BUY_TO_OPEN, quantity=1),),
                limit_price=Decimal("8.00"),
                max_defined_loss=Decimal("800"),
                created_at=now,
            ),
        ),
        # Frame 2: AAPL ex-div tomorrow ($0.25/sh > $0.15 extrinsic) -> RISK_DETECTED!
        ReplayFrame(
            frame_id="frame-2-ex-div-trigger",
            now=now,
            account=base_account,
            quotes=quotes,
            market_states=markets,
            dividend_calendar={
                "AAPL": DividendCalendarEntry(
                    underlying="AAPL",
                    checked_as_of=now,
                    next_ex_dividend_date=date(2026, 12, 19),
                    cash_dividend_per_share=Decimal("0.25"),
                )
            },
            intent=OrderIntent(
                intent_id="aapl-close-1",
                thesis_id="aapl-cc-1",
                purpose=IntentPurpose.CLOSE_RISK,
                legs=(OptionLeg(contract=aapl_short_call, side=LegSide.BUY_TO_CLOSE, quantity=1),),
                limit_price=Decimal("12.20"),
                max_defined_loss=Decimal("0"),
                created_at=now,
            ),
        ),
    )

    harness = ReplayHarness(
        pipeline_factory=lambda: DecisionPipeline(
            gate_engine=GateEngine(),
            risk_gate=AccountRiskGate(
                AccountRiskConfig(
                    max_account_risk_pct=Decimal("0.10"),
                    max_single_underlying_risk_pct=Decimal("0.05"),
                    max_stress_loss_pct=Decimal("0.15"),
                )
            ),
            execution_gate=ExecutionSafetyGate(ExecutionSafetyConfig(max_quote_age_seconds=15.0)),
        )
    )
    report = harness.run(frames)
    print(
        f"Replay complete: frames={report.total_frames}, approved={report.approved_count}, "
        f"blocked={report.blocked_count}, violations={report.total_contract_violations}"
    )
    for item in report.frames:
        print(
            f"  [{item.frame_id}] approved={item.approved} "
            f"stress_loss={item.stress_worst_loss.value} "
            f"assignment={item.assignment_coverage.value}"
        )


if __name__ == "__main__":
    main()
