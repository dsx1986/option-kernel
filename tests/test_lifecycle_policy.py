"""Invariant tests for v0.8 whole-structure valuation, triple-barrier, cooldown & ExitArbiter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from option_kernel import (
    BarrierBasis,
    BarrierTriggerKind,
    ExitAction,
    ExitArbiter,
    ExitSignal,
    ExitSignalKind,
    OptionContract,
    OptionRight,
    Position,
    PositionBarrierSpec,
    PositionGroup,
    PositionGroupStatus,
    Quote,
    ThesisLineage,
    TradeHorizon,
    ValuationMode,
    evaluate_roll_transition,
    evaluate_triple_barrier,
    invalidation_cooldown_until,
    value_position_group,
)
from option_kernel.core.lifecycle_policy import (
    ExitPolicyAction,
    ExitPolicySeverity,
    arbitrate_exit_policy,
)


def _spread() -> tuple[OptionContract, OptionContract]:
    exp = date(2027, 1, 15)
    return (
        OptionContract(
            symbol="SPY270115C00600000",
            underlying="SPY",
            expiration=exp,
            strike=Decimal("600"),
            right=OptionRight.CALL,
        ),
        OptionContract(
            symbol="SPY270115C00605000",
            underlying="SPY",
            expiration=exp,
            strike=Decimal("605"),
            right=OptionRight.CALL,
        ),
    )


def test_whole_structure_natural_valuation_and_broken_leg_fallback() -> None:
    now = datetime(2026, 12, 18, 15, 0, tzinfo=UTC)
    long_c, short_c = _spread()
    lineage = ThesisLineage(
        thesis_id="th-1",
        opened_at=now,
        planned_horizon=TradeHorizon.MULTI_DAY,
        invalidation_summary="Below 595",
    )
    ratios = {long_c.symbol: 1, short_c.symbol: -1}
    quotes = {
        long_c.symbol: Quote(bid=Decimal("6.40"), ask=Decimal("6.60"), as_of=now),
        short_c.symbol: Quote(bid=Decimal("3.10"), ask=Decimal("3.30"), as_of=now),
    }

    intact_live = (
        Position(
            contract=long_c, quantity=2, avg_cost=Decimal("5.00"), defined_max_loss=Decimal("440")
        ),
        Position(
            contract=short_c, quantity=-2, avg_cost=Decimal("2.80"), defined_max_loss=Decimal("0")
        ),
    )
    intact_grp = PositionGroup.classify(
        group_id="g1", lineage=lineage, expected_leg_ratios=ratios, live_positions=intact_live
    )
    val = value_position_group(group=intact_grp, live_positions=intact_live, quotes=quotes)
    # Entry cost = 200*(5.00 - 2.80) = 440; natural liq = 200*(6.40 bid - 3.30 ask) = 620 -> +180
    assert val.valuation_mode == ValuationMode.WHOLE_STRUCTURE_NATURAL
    assert val.entry_cost_dollars == Decimal("440.00")
    assert val.natural_liquidation_value_dollars.value == Decimal("620.00")
    assert val.unrealized_pnl_dollars.value == Decimal("180.00")

    # Missing one short contract switches group to BROKEN_LEG -> RESIDUAL_BROKEN_LEG mode!
    broken_live = (
        Position(
            contract=long_c, quantity=2, avg_cost=Decimal("5.00"), defined_max_loss=Decimal("440")
        ),
        Position(
            contract=short_c, quantity=-1, avg_cost=Decimal("2.80"), defined_max_loss=Decimal("0")
        ),
    )
    broken_grp = PositionGroup.classify(
        group_id="g1", lineage=lineage, expected_leg_ratios=ratios, live_positions=broken_live
    )
    assert broken_grp.status == PositionGroupStatus.BROKEN_LEG
    broken_val = value_position_group(group=broken_grp, live_positions=broken_live, quotes=quotes)
    assert broken_val.valuation_mode == ValuationMode.RESIDUAL_BROKEN_LEG


def test_triple_barrier_respects_explicit_basis_and_immutable_opened_at_clock() -> None:
    opened_at = datetime(2026, 12, 18, 14, 0, tzinfo=UTC)
    now = opened_at + timedelta(hours=3)
    long_c, short_c = _spread()
    lineage = ThesisLineage(
        thesis_id="th-2",
        opened_at=opened_at,
        planned_horizon=TradeHorizon.MULTI_DAY,
        invalidation_summary="Below 595",
    )
    live = (
        Position(
            contract=long_c, quantity=1, avg_cost=Decimal("5.00"), defined_max_loss=Decimal("220")
        ),
        Position(
            contract=short_c, quantity=-1, avg_cost=Decimal("2.80"), defined_max_loss=Decimal("0")
        ),
    )
    grp = PositionGroup.classify(
        group_id="g2",
        lineage=lineage,
        expected_leg_ratios={long_c.symbol: 1, short_c.symbol: -1},
        live_positions=live,
    )
    # Natural pnl = +$90 (6.40 - 3.30 - 2.20 = 0.90 * 100).
    quotes = {
        long_c.symbol: Quote(bid=Decimal("6.40"), ask=Decimal("6.60"), as_of=now),
        short_c.symbol: Quote(bid=Decimal("3.10"), ask=Decimal("3.30"), as_of=now),
    }
    val = value_position_group(group=grp, live_positions=live, quotes=quotes)

    # Basis matters: +$90 / $280 max_profit = 0.3214 >= 0.30; vs ENTRY_NOTIONAL ($220) = 0.4091.
    res_tp = evaluate_triple_barrier(
        group=grp,
        valuation=val,
        spec=PositionBarrierSpec(
            take_profit_basis=BarrierBasis.RATIO_OF_MAX_PROFIT,
            take_profit_threshold=Decimal("0.30"),
            stop_loss_basis=BarrierBasis.ENTRY_NOTIONAL,
            stop_loss_threshold=Decimal("0.50"),
            max_hold_hours=Decimal("24"),
        ),
        now=now,
        max_profit_dollars=Decimal("280"),
    )
    assert res_tp.triggered is True
    assert res_tp.trigger_kind == BarrierTriggerKind.TAKE_PROFIT

    # Even if quotes are completely missing (unknown valuation), immutable clock triggers TIME_STOP!
    missing_val = value_position_group(group=grp, live_positions=live, quotes={})
    res_time = evaluate_triple_barrier(
        group=grp,
        valuation=missing_val,
        spec=PositionBarrierSpec(
            take_profit_basis=BarrierBasis.RATIO_OF_MAX_PROFIT,
            take_profit_threshold=Decimal("0.50"),
            stop_loss_basis=BarrierBasis.ENTRY_NOTIONAL,
            stop_loss_threshold=Decimal("0.50"),
            max_hold_hours=Decimal("24"),
        ),
        now=opened_at + timedelta(hours=25),
        max_profit_dollars=Decimal("280"),
    )
    assert res_time.triggered is True
    assert res_time.trigger_kind == BarrierTriggerKind.TIME_STOP
    assert res_time.elapsed_hold_hours == Decimal("25.00")


def test_invalidation_cooldown_roll_accounting_and_exit_arbiter_precedence() -> None:
    # 11:00 ET invalidation -> rests until 16:00 ET regular session close.
    morning_et = datetime(2026, 12, 18, 16, 0, tzinfo=UTC)  # 11:00 EST
    until_1 = invalidation_cooldown_until(morning_et)
    assert until_1 == datetime(2026, 12, 18, 21, 0, tzinfo=UTC)  # 16:00 EST

    # 15:50 ET invalidation -> at least MIN_REST (30m -> 16:20 EST).
    late_et = datetime(2026, 12, 18, 20, 50, tzinfo=UTC)  # 15:50 EST
    until_2 = invalidation_cooldown_until(late_et)
    assert until_2 == late_et + timedelta(minutes=30)

    # Honest roll rejects when expected gross edge doesn't cover round-trip close+open friction.
    bad_roll = evaluate_roll_transition(
        realized_old_pnl_dollars=Decimal("-120"),
        close_old_cost_dollars=Decimal("15"),
        open_new_cost_dollars=Decimal("15"),
        new_expected_gross_edge_dollars=Decimal("25"),
    )
    assert bad_roll.approved is False
    assert bad_roll.new_expected_net_edge_dollars == Decimal("-5.00")

    # ExitArbiter enforces Survive -> Consistent -> Profit precedence deterministically.
    arb = ExitArbiter()
    dec = arb.arbitrate(
        group_id="g1",
        signals=(
            ExitSignal(
                source_monitor="tp_monitor",
                kind=ExitSignalKind.PROFIT_TARGET_OR_TRAILING_STOP,
                action=ExitAction.EXIT,
                triggered=True,
                reason="take profit",
            ),
            ExitSignal(
                source_monitor="broken_leg_monitor",
                kind=ExitSignalKind.BROKEN_LEG_UNCOVERED_SHORT,
                action=ExitAction.EXIT,
                triggered=True,
                reason="uncovered short leg detected",
            ),
            ExitSignal(
                source_monitor="idle_monitor",
                kind=ExitSignalKind.THESIS_INVALIDATED_OR_TIME_STOP,
                action=ExitAction.HOLD,
                triggered=False,
                reason="calm",
            ),
        ),
    )
    assert dec.effective_action == ExitAction.EXIT
    assert dec.winning_signal is not None
    assert dec.winning_signal.kind == ExitSignalKind.BROKEN_LEG_UNCOVERED_SHORT
    assert len(dec.triggered_signals) == 2


def test_policy_vote_precedence_and_stable_audit_order() -> None:
    @dataclass(frozen=True)
    class Vote:
        priority: int
        severity: ExitPolicySeverity
        action: ExitPolicyAction
        triggered: bool = True

    inactive = Vote(0, ExitPolicySeverity.CRITICAL, ExitPolicyAction.EXIT, False)
    critical = Vote(4, ExitPolicySeverity.CRITICAL, ExitPolicyAction.REDUCE)
    warning = Vote(1, ExitPolicySeverity.WARN, ExitPolicyAction.EXIT)
    weaker = Vote(0, ExitPolicySeverity.WARN, ExitPolicyAction.REDUCE)
    tie = Vote(2, ExitPolicySeverity.WARN, ExitPolicyAction.EXIT)
    winner, active = arbitrate_exit_policy(
        (inactive, critical, tie, warning, weaker), kind_priority=lambda v: v.priority
    )
    assert winner is critical
    assert active == (weaker, warning, tie, critical)
    assert arbitrate_exit_policy(active[:-1], kind_priority=lambda v: v.priority)[0] is warning
    assert arbitrate_exit_policy((inactive,), kind_priority=lambda v: v.priority) == (None, ())
