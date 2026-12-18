"""v0.3 demonstration: ExecutionController, InMemoryPaperBroker, and late-fill reconciliation."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from option_kernel import (
    AccountRiskConfig,
    AccountRiskGate,
    AccountSnapshot,
    DecisionPipeline,
    ExecutionController,
    ExecutionSafetyConfig,
    ExecutionSafetyGate,
    ExecutorLeaseRegistry,
    GateEngine,
    Greeks,
    InMemoryPaperBroker,
    IntentPurpose,
    LegSide,
    Measured,
    OptionContract,
    OptionLeg,
    OptionRight,
    OrderIntent,
    Quote,
    ReconciliationEngine,
)


def main() -> None:
    now = datetime(2026, 12, 18, 15, 0, tzinfo=UTC)
    spy_call = OptionContract(
        symbol="SPY270115C00600000",
        underlying="SPY",
        expiration=date(2027, 1, 15),
        strike=Decimal("600"),
        right=OptionRight.CALL,
    )

    broker = InMemoryPaperBroker(
        initial_account=AccountSnapshot(
            account_id="paper-01",
            as_of=now,
            net_liquidation=Decimal("25000"),
            available_cash=Decimal("18000"),
            buying_power=Decimal("18000"),
            portfolio_greeks=Measured.known(
                Greeks(
                    delta=Decimal("0"),
                    gamma=Decimal("0"),
                    theta=Decimal("0"),
                    vega=Decimal("0"),
                )
            ),
        ),
        quotes={
            spy_call.symbol: Quote(
                bid=Decimal("5.00"),
                ask=Decimal("5.10"),
                as_of=now,
                open_interest=Measured.known(1500),
            )
        },
        auto_fill_on_submit=False,
    )

    exec_gate = ExecutionSafetyGate(ExecutionSafetyConfig(max_quote_age_seconds=15.0))
    pipeline = DecisionPipeline(
        gate_engine=GateEngine(),
        risk_gate=AccountRiskGate(
            AccountRiskConfig(
                max_account_risk_pct=Decimal("0.10"),
                max_single_underlying_risk_pct=Decimal("0.05"),
            )
        ),
        execution_gate=exec_gate,
    )
    recon = ReconciliationEngine()
    controller = ExecutionController(
        pipeline=pipeline,
        execution_gate=exec_gate,
        broker=broker,
        reconciliation=recon,
        leases=ExecutorLeaseRegistry(),
    )

    intent = OrderIntent(
        intent_id="spy-open-latefill-01",
        thesis_id="t-1",
        purpose=IntentPurpose.OPEN_RISK,
        legs=(OptionLeg(contract=spy_call, side=LegSide.BUY_TO_OPEN, quantity=2),),
        limit_price=Decimal("5.05"),
        max_defined_loss=Decimal("1010"),
        created_at=now,
    )

    outcome = controller.execute_intent(
        intent=intent,
        scope_id="grp-spy-1",
        owner_id="strategy-loop",
        now=now,
    )
    assert outcome.receipt is not None
    print(f"[1] Submitted: {outcome.receipt.broker_order_id} ({outcome.detail})")

    # Client requests cancel -> resubmit MUST stay locked.
    cancel_req = recon.request_cancel(intent_id=intent.intent_id, now=now + timedelta(seconds=5))
    print(
        f"[2] Cancel requested: state={cancel_req.order.state.value}, "
        f"safe_to_resubmit={cancel_req.safe_to_resubmit}"
    )

    # Late partial fill arrives AFTER cancel with delayed execution price!
    late_fills = broker.simulate_fill(
        broker_order_id=outcome.receipt.broker_order_id,
        leg_units=1,
        now=now + timedelta(seconds=6),
        price_known=False,
    )
    res_late = recon.apply_fill(late_fills[0])
    print(
        f"[3] Late fill reconciled: late_after_cancel={res_late.late_fill_after_cancel}, "
        f"cum_qty={res_late.order.cumulative_filled_qty}/{res_late.order.target_qty}, "
        f"pending_price={res_late.pending_price_reconciliation}, "
        f"safe_to_resubmit={res_late.safe_to_resubmit}"
    )

    # Duplicate callback for same fill_id is ignored cleanly.
    res_dup = recon.apply_fill(late_fills[0])
    print(
        f"[4] Duplicate fill callback: ignored={res_dup.duplicate_fill_ignored}, "
        f"cum_qty={res_dup.order.cumulative_filled_qty}"
    )


if __name__ == "__main__":
    main()
