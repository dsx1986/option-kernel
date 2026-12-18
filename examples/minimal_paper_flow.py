"""Zero-Docker end-to-end demonstration of option-kernel's 4-stage safety pipeline."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from option_kernel import (
    AccountRiskConfig,
    AccountRiskGate,
    AccountSnapshot,
    DecisionPipeline,
    ExecutionSafetyConfig,
    ExecutionSafetyGate,
    GateClass,
    GateEngine,
    GateOutcome,
    GateVerdict,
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


def main() -> None:
    now = datetime(2026, 12, 18, 15, 0, tzinfo=UTC)
    expiry = date(2027, 1, 15)

    long_call = OptionContract(
        symbol="SPY270115C00600000",
        underlying="SPY",
        expiration=expiry,
        strike=Decimal("600"),
        right=OptionRight.CALL,
    )
    short_call = OptionContract(
        symbol="SPY270115C00605000",
        underlying="SPY",
        expiration=expiry,
        strike=Decimal("605"),
        right=OptionRight.CALL,
    )

    quotes = {
        long_call.symbol: Quote(
            bid=Decimal("5.00"),
            ask=Decimal("5.10"),
            as_of=now - timedelta(seconds=2),
            open_interest=Measured[int].unknown("feed_oi_delayed"),
        ),
        short_call.symbol: Quote(
            bid=Decimal("2.90"),
            ask=Decimal("3.00"),
            as_of=now - timedelta(seconds=2),
            open_interest=Measured.known(950),
        ),
    }

    pipeline = DecisionPipeline(
        gate_engine=GateEngine(),
        risk_gate=AccountRiskGate(AccountRiskConfig(max_account_risk_pct=Decimal("0.05"))),
        execution_gate=ExecutionSafetyGate(ExecutionSafetyConfig(max_quote_age_seconds=15.0)),
    )

    # Scenario 1: Healthy vertical debit spread approved even when OI is unknown & Class G warns.
    open_intent = OrderIntent(
        intent_id="intent-spy-open-001",
        thesis_id="thesis-spy-trend-01",
        purpose=IntentPurpose.OPEN_RISK,
        legs=(
            OptionLeg(contract=long_call, side=LegSide.BUY_TO_OPEN, quantity=1),
            OptionLeg(contract=short_call, side=LegSide.SELL_TO_OPEN, quantity=1),
        ),
        limit_price=Decimal("2.10"),
        max_defined_loss=Decimal("210"),
        created_at=now,
    )
    healthy_account = AccountSnapshot(
        account_id="paper-01",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("18000"),
        buying_power=Decimal("18000"),
        portfolio_greeks=Measured.known(
            Greeks(
                delta=Decimal("12"),
                gamma=Decimal("1"),
                theta=Decimal("-4"),
                vega=Decimal("8"),
            )
        ),
    )
    res1 = pipeline.evaluate(
        intent=open_intent,
        account=healthy_account,
        quotes=quotes,
        now=now,
        extra_verdicts=(
            GateVerdict(
                gate_name="citation_format_audit",
                gate_class=GateClass.G,
                outcome=GateOutcome.BLOCK,  # Structurally downgraded to WARN!
                reason="Missing optional trace tag",
            ),
        ),
    )
    print(f"[Scenario 1 - Healthy entry + Class G attempt] approved={res1.approved}")
    print(f"  data_readiness={res1.data_readiness.overall.value}, warnings={len(res1.warnings)}")

    # Scenario 2: Entry blocked when portfolio Greeks are unknown (never coerced to 0).
    unknown_greeks_account = healthy_account.model_copy(
        update={"portfolio_greeks": Measured[Greeks].unknown("greeks_stream_disconnected")}
    )
    res2 = pipeline.evaluate(
        intent=open_intent,
        account=unknown_greeks_account,
        quotes=quotes,
        now=now,
    )
    print(f"[Scenario 2 - Unknown portfolio Greeks] approved={res2.approved}")
    print(f"  blocking={res2.blocking_reasons}")

    # Scenario 3: Reduce-only exit approved EVEN WHEN kill switch is active.
    kill_switch_pipeline = DecisionPipeline(
        gate_engine=GateEngine(),
        risk_gate=AccountRiskGate(AccountRiskConfig(kill_switch_active=True)),
        execution_gate=ExecutionSafetyGate(ExecutionSafetyConfig(max_quote_age_seconds=15.0)),
    )
    open_spread_account = healthy_account.model_copy(
        update={
            "positions": (
                Position(
                    contract=long_call,
                    quantity=1,
                    avg_cost=Decimal("5.05"),
                    defined_max_loss=Decimal("210"),
                    thesis_id="thesis-spy-trend-01",
                ),
                Position(
                    contract=short_call,
                    quantity=-1,
                    avg_cost=Decimal("2.95"),
                    defined_max_loss=Decimal("0"),
                    thesis_id="thesis-spy-trend-01",
                ),
            )
        }
    )
    close_intent = OrderIntent(
        intent_id="intent-spy-close-001",
        thesis_id="thesis-spy-trend-01",
        purpose=IntentPurpose.CLOSE_RISK,
        legs=(
            OptionLeg(contract=long_call, side=LegSide.SELL_TO_CLOSE, quantity=1),
            OptionLeg(contract=short_call, side=LegSide.BUY_TO_CLOSE, quantity=1),
        ),
        limit_price=Decimal("2.50"),
        max_defined_loss=Decimal("0"),
        created_at=now,
    )
    res3 = kill_switch_pipeline.evaluate(
        intent=close_intent,
        account=open_spread_account,
        quotes=quotes,
        now=now,
    )
    print(f"[Scenario 3 - Reduce-only exit under kill switch] approved={res3.approved}")

    # Scenario 4: Exit that strips protective long leg while leaving short leg naked is BLOCKED.
    strip_protection_intent = OrderIntent(
        intent_id="intent-spy-bad-strip-001",
        thesis_id="thesis-spy-trend-01",
        purpose=IntentPurpose.REDUCE_RISK,
        legs=(OptionLeg(contract=long_call, side=LegSide.SELL_TO_CLOSE, quantity=1),),
        limit_price=Decimal("5.00"),
        max_defined_loss=Decimal("0"),
        created_at=now,
    )
    res4 = kill_switch_pipeline.evaluate(
        intent=strip_protection_intent,
        account=open_spread_account,
        quotes=quotes,
        now=now,
    )
    print(f"[Scenario 4 - Strip protective long leg] approved={res4.approved}")
    print(f"  blocking={res4.blocking_reasons}")


if __name__ == "__main__":
    main()
