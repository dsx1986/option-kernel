"""v0.8 demo: whole-structure valuation, triple-barrier, cooldown & ExitArbiter."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from option_kernel import (
    BarrierBasis,
    ExitAction,
    ExitArbiter,
    ExitSignal,
    ExitSignalKind,
    OptionContract,
    OptionRight,
    Position,
    PositionBarrierSpec,
    PositionGroup,
    Quote,
    ThesisLineage,
    TradeHorizon,
    evaluate_roll_transition,
    evaluate_triple_barrier,
    invalidation_cooldown_until,
    value_position_group,
)


def main() -> None:
    opened_at = datetime(2026, 12, 18, 14, 30, tzinfo=UTC)
    now = opened_at + timedelta(hours=3)
    exp = date(2027, 1, 15)

    long_call = OptionContract(
        symbol="SPY270115C00600000",
        underlying="SPY",
        expiration=exp,
        strike=Decimal("600"),
        right=OptionRight.CALL,
    )
    short_call = OptionContract(
        symbol="SPY270115C00605000",
        underlying="SPY",
        expiration=exp,
        strike=Decimal("605"),
        right=OptionRight.CALL,
    )
    live = (
        Position(
            contract=long_call,
            quantity=1,
            avg_cost=Decimal("5.00"),
            defined_max_loss=Decimal("220"),
        ),
        Position(
            contract=short_call,
            quantity=-1,
            avg_cost=Decimal("2.80"),
            defined_max_loss=Decimal("0"),
        ),
    )
    lineage = ThesisLineage(
        thesis_id="th-spy-1",
        opened_at=opened_at,
        planned_horizon=TradeHorizon.MULTI_DAY,
        invalidation_summary="Break below 595",
    )
    group = PositionGroup.classify(
        group_id="grp-spy-1",
        lineage=lineage,
        expected_leg_ratios={long_call.symbol: 1, short_call.symbol: -1},
        live_positions=live,
    )

    quotes = {
        long_call.symbol: Quote(bid=Decimal("6.40"), ask=Decimal("6.60"), as_of=now),
        short_call.symbol: Quote(bid=Decimal("3.10"), ask=Decimal("3.30"), as_of=now),
    }
    val = value_position_group(group=group, live_positions=live, quotes=quotes)
    print(
        f"[1] Group Valuation: mode={val.valuation_mode.value}, "
        f"entry=${val.entry_cost_dollars}, "
        f"natural_liq=${val.natural_liquidation_value_dollars.value}, "
        f"pnl=${val.unrealized_pnl_dollars.value}"
    )

    spec = PositionBarrierSpec(
        take_profit_basis=BarrierBasis.RATIO_OF_MAX_PROFIT,
        take_profit_threshold=Decimal("0.30"),
        stop_loss_basis=BarrierBasis.ENTRY_NOTIONAL,
        stop_loss_threshold=Decimal("0.40"),
        max_hold_hours=Decimal("48"),
    )
    barrier = evaluate_triple_barrier(
        group=group,
        valuation=val,
        spec=spec,
        now=now,
        max_profit_dollars=Decimal("280"),
    )
    print(
        f"[2] Triple Barrier: triggered={barrier.triggered}, kind={barrier.trigger_kind.value}, "
        f"tp_ratio={barrier.take_profit_ratio.value}"
    )

    cooldown = invalidation_cooldown_until(now)
    roll = evaluate_roll_transition(
        realized_old_pnl_dollars=Decimal("-95"),
        close_old_cost_dollars=Decimal("10"),
        open_new_cost_dollars=Decimal("12"),
        new_expected_gross_edge_dollars=Decimal("65"),
    )
    print(
        f"[3] Invalidation cooldown until: {cooldown.isoformat()} | Roll approved={roll.approved}"
    )

    decision = ExitArbiter().arbitrate(
        group_id=group.group_id,
        signals=(
            ExitSignal(
                source_monitor="profit_watcher",
                kind=ExitSignalKind.PROFIT_TARGET_OR_TRAILING_STOP,
                action=ExitAction.EXIT,
                triggered=True,
                reason="30% max-profit target reached.",
            ),
            ExitSignal(
                source_monitor="assignment_watchdog",
                kind=ExitSignalKind.EXPIRATION_PIN_OR_ASSIGNMENT_CASCADE,
                action=ExitAction.EXIT,
                triggered=True,
                reason="Ex-dividend tomorrow with thin extrinsic.",
            ),
        ),
    )
    assert decision.winning_signal is not None
    print(
        f"[4] ExitArbiter winner: {decision.winning_signal.source_monitor} "
        f"({decision.winning_signal.kind.value})"
    )


if __name__ == "__main__":
    main()
