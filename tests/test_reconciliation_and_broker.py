"""Tests for ReconciliationEngine, BrokerAdapter/InMemoryPaperBroker, and ExecutionController."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from option_kernel.core.execution import ExecutionSafetyConfig, ExecutionSafetyGate
from option_kernel.core.gates import GateEngine
from option_kernel.core.lifecycle import ExecutorLeaseRegistry
from option_kernel.core.reconciliation import (
    BrokerOrderStatusUpdate,
    FillEvent,
    OrderState,
    PositionDriftKind,
    ReconciliationEngine,
    position_drift_kind,
)
from option_kernel.core.risk import AccountRiskConfig, AccountRiskGate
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
from option_kernel.runtime.broker import (
    BrokerAdapter,
    ExecutionController,
    InMemoryPaperBroker,
)
from option_kernel.runtime.pipeline import DecisionPipeline


def _now() -> datetime:
    return datetime(2026, 12, 18, 15, 0, tzinfo=UTC)


def _spy_call() -> OptionContract:
    return OptionContract(
        symbol="SPY270115C00600000",
        underlying="SPY",
        expiration=date(2027, 1, 15),
        strike=Decimal("600"),
        right=OptionRight.CALL,
    )


def test_late_fill_after_cancel_dedup_and_unknown_price_reconciliation() -> None:
    now = _now()
    recon = ReconciliationEngine()
    recon.register_submitted(
        intent_id="ord-1",
        broker_order_id="BRK-1",
        target_qty=2,
        now=now,
    )

    # Request cancel -> resubmit MUST stay False while CANCEL_PENDING.
    r_cancel = recon.request_cancel(intent_id="ord-1", now=now + timedelta(seconds=2))
    assert r_cancel.order.state == OrderState.CANCEL_PENDING
    assert r_cancel.safe_to_resubmit is False

    # Late partial fill arrives with unknown fill price -> quantity truth updates, resubmit locked.
    late_fill = FillEvent(
        fill_id="fill-1",
        broker_order_id="BRK-1",
        intent_id="ord-1",
        contract_symbol="SPY270115C00600000",
        filled_qty=1,
        signed_qty=1,
        fill_price=Measured[Decimal].unknown("price_delayed"),
        occurred_at=now + timedelta(seconds=3),
    )
    r_fill = recon.apply_fill(late_fill)
    assert r_fill.late_fill_after_cancel is True
    assert r_fill.pending_price_reconciliation is True
    assert r_fill.order.cumulative_filled_qty == 1
    assert r_fill.order.residual_qty == 1
    assert r_fill.safe_to_resubmit is False

    # Duplicate fill callback is ignored without double-counting.
    r_dup = recon.apply_fill(late_fill)
    assert r_dup.duplicate_fill_ignored is True
    assert r_dup.order.cumulative_filled_qty == 1

    # Stale broker status reporting 0 filled when local observed 1 -> RECONCILE_MISMATCH!
    r_stale = recon.apply_status_update(
        BrokerOrderStatusUpdate(
            broker_order_id="BRK-1",
            intent_id="ord-1",
            state=OrderState.CANCELED,
            cumulative_filled_qty=0,
            as_of=now + timedelta(seconds=4),
            reason="stale_snapshot",
        )
    )
    assert r_stale.order.state == OrderState.RECONCILE_MISMATCH
    assert r_stale.order.cumulative_filled_qty == 1
    assert r_stale.safe_to_resubmit is False


def test_clean_zero_fill_cancel_unlocks_resubmit() -> None:
    now = _now()
    recon = ReconciliationEngine()
    recon.register_submitted(intent_id="ord-2", broker_order_id="BRK-2", target_qty=1, now=now)
    recon.request_cancel(intent_id="ord-2", now=now + timedelta(seconds=1))

    res = recon.apply_status_update(
        BrokerOrderStatusUpdate(
            broker_order_id="BRK-2",
            intent_id="ord-2",
            state=OrderState.CANCELED,
            cumulative_filled_qty=0,
            as_of=now + timedelta(seconds=2),
            reason="confirmed_canceled_zero_fill",
        )
    )
    assert res.order.state == OrderState.CANCELED
    assert res.safe_to_resubmit is True


def test_reconcile_positions_detects_missing_unexpected_and_qty_mismatch() -> None:
    c1 = _spy_call()
    c2 = OptionContract(
        symbol="QQQ270115P00500000",
        underlying="QQQ",
        expiration=date(2027, 1, 15),
        strike=Decimal("500"),
        right=OptionRight.PUT,
    )
    c3 = OptionContract(
        symbol="IWM270115C00240000",
        underlying="IWM",
        expiration=date(2027, 1, 15),
        strike=Decimal("240"),
        right=OptionRight.CALL,
    )

    local = (
        Position(contract=c1, quantity=2, avg_cost=Decimal("5"), defined_max_loss=Decimal("1000")),
        Position(contract=c2, quantity=1, avg_cost=Decimal("4"), defined_max_loss=Decimal("400")),
    )
    broker = (
        Position(contract=c1, quantity=1, avg_cost=Decimal("5"), defined_max_loss=Decimal("500")),
        Position(contract=c3, quantity=-1, avg_cost=Decimal("3"), defined_max_loss=Decimal("0")),
    )

    drifts = ReconciliationEngine.reconcile_positions(
        local_positions=local,
        broker_positions=broker,
    )
    by_sym = {d.contract_symbol: d.kind for d in drifts}
    assert by_sym[c1.symbol] == PositionDriftKind.QUANTITY_MISMATCH
    assert by_sym[c2.symbol] == PositionDriftKind.MISSING_AT_BROKER
    assert by_sym[c3.symbol] == PositionDriftKind.UNEXPECTED_AT_BROKER


def test_execution_controller_with_in_memory_paper_broker_enforces_lease_and_roundtrip() -> None:
    now = _now()
    c1 = _spy_call()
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
            c1.symbol: Quote(
                bid=Decimal("5.00"),
                ask=Decimal("5.10"),
                as_of=now,
                open_interest=Measured.known(1200),
            )
        },
        auto_fill_on_submit=True,
    )
    assert isinstance(broker, BrokerAdapter)

    leases = ExecutorLeaseRegistry()
    exec_gate = ExecutionSafetyGate(ExecutionSafetyConfig(max_quote_age_seconds=15.0))
    pipeline = DecisionPipeline(
        gate_engine=GateEngine(),
        risk_gate=AccountRiskGate(AccountRiskConfig(max_account_risk_pct=Decimal("0.10"))),
        execution_gate=exec_gate,
    )
    recon = ReconciliationEngine()
    controller = ExecutionController(
        pipeline=pipeline,
        execution_gate=exec_gate,
        broker=broker,
        reconciliation=recon,
        leases=leases,
    )

    open_intent = OrderIntent(
        intent_id="roundtrip-open-1",
        thesis_id="t-1",
        purpose=IntentPurpose.OPEN_RISK,
        legs=(OptionLeg(contract=c1, side=LegSide.BUY_TO_OPEN, quantity=1),),
        limit_price=Decimal("5.05"),
        max_defined_loss=Decimal("505"),
        created_at=now,
    )

    # Another executor holding lease blocks concurrent dispatch.
    leases.acquire(scope_id="grp-1", owner_id="watchdog", now=now, ttl=timedelta(seconds=30))
    blocked_lease = controller.execute_intent(
        intent=open_intent,
        scope_id="grp-1",
        owner_id="strategy-loop",
        now=now,
    )
    assert blocked_lease.submitted is False
    assert blocked_lease.lease_rejected is True
    leases.release(scope_id="grp-1", owner_id="watchdog")

    # Now open executes cleanly and fills in paper broker.
    opened = controller.execute_intent(
        intent=open_intent,
        scope_id="grp-1",
        owner_id="strategy-loop",
        now=now,
    )
    assert opened.submitted is True
    assert len(opened.reconciliation_events) == 1
    assert opened.reconciliation_events[0].order.state == OrderState.FILLED
    assert len(broker.fetch_account_snapshot(now=now).positions) == 1

    # Duplicate intent_id is blocked by Class B idempotency.
    dup = controller.execute_intent(
        intent=open_intent,
        scope_id="grp-1",
        owner_id="strategy-loop",
        now=now,
    )
    assert dup.submitted is False
    assert dup.pipeline_result is not None
    assert any("idempotency_dedup" in r for r in dup.pipeline_result.blocking_reasons)

    # Close round-trip returns broker position to flat (0 open positions).
    close_intent = OrderIntent(
        intent_id="roundtrip-close-1",
        thesis_id="t-1",
        purpose=IntentPurpose.CLOSE_RISK,
        legs=(OptionLeg(contract=c1, side=LegSide.SELL_TO_CLOSE, quantity=1),),
        limit_price=Decimal("5.05"),
        max_defined_loss=Decimal("0"),
        created_at=now,
    )
    closed = controller.execute_intent(
        intent=close_intent,
        scope_id="grp-1",
        owner_id="strategy-loop",
        now=now,
    )
    assert closed.submitted is True
    assert broker.fetch_account_snapshot(now=now).positions == ()


def test_multi_lot_reconciliation_nets_signed_quantities_across_aliases() -> None:
    owned = Position(
        contract=_spy_call(), quantity=3, avg_cost=Decimal("2"), defined_max_loss=Decimal("600")
    )
    other = owned.model_copy(
        update={
            "contract": _spy_call().model_copy(update={"symbol": "O:SPY   270115C00600000"}),
            "quantity": -2,
        }
    )
    broker = owned.model_copy(update={"quantity": 1})
    assert not ReconciliationEngine.reconcile_positions(
        local_positions=(owned, other), broker_positions=(broker,)
    )
    (drift,) = ReconciliationEngine.reconcile_positions(
        local_positions=(other, owned), broker_positions=(owned,)
    )
    assert (drift.kind, drift.local_qty, drift.broker_qty) == (
        PositionDriftKind.QUANTITY_MISMATCH,
        1,
        3,
    )


def test_signed_drift_distinguishes_absence_unknown_and_rounding() -> None:
    assert position_drift_kind(None, None) is None
    assert position_drift_kind(None, -1) is PositionDriftKind.UNEXPECTED_AT_BROKER
    assert position_drift_kind(-1, None) is PositionDriftKind.MISSING_AT_BROKER
    assert position_drift_kind(0, -1) is PositionDriftKind.QUANTITY_MISMATCH
    assert position_drift_kind(1, -1) is PositionDriftKind.QUANTITY_MISMATCH
    assert position_drift_kind(1.0, 1.0 + 1e-10, tolerance=1e-9) is None
    assert (
        position_drift_kind(Decimal("1"), Decimal("1.0000000000000000001"))
        is PositionDriftKind.QUANTITY_MISMATCH
    )
    with pytest.raises(ValueError):
        position_drift_kind(1, float("nan"))
    with pytest.raises(ValueError):
        position_drift_kind(1, -1, tolerance=float("inf"))
