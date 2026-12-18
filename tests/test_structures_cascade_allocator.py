"""Invariant tests for v0.6 structure factory, assignment cascade, loss latch, and allocator."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from itertools import permutations

import pytest

from option_kernel import (
    AccountSnapshot,
    AllocationCandidate,
    AllocationStatus,
    AllocatorConfig,
    CapitalAllocator,
    CascadeConfig,
    CascadeSeverity,
    DailyLossLatchConfig,
    GateOutcome,
    IntentPurpose,
    OptionContract,
    OptionRight,
    Position,
    Quote,
    StructureFamily,
    build_calendar_spread,
    build_iron_condor,
    build_vertical_spread,
    evaluate_assignment_cascade,
    evaluate_horizon_pnl_matrix,
    evaluate_loss_latch,
    loss_latch_verdict,
)
from option_kernel.core.cascade import (
    AssignmentActionKind,
    assignment_delivery,
    classify_cascade_severity,
    worst_cascade_severity,
)


def _now() -> datetime:
    return datetime(2026, 12, 18, 15, 0, tzinfo=UTC)


def test_structure_factory_enforces_invariants_friction_and_horizon_valuation() -> None:
    now = _now()
    exp = date(2027, 1, 15)
    c600 = OptionContract(
        symbol="SPY270115C00600000",
        underlying="SPY",
        expiration=exp,
        strike=Decimal("600"),
        right=OptionRight.CALL,
    )
    c605 = OptionContract(
        symbol="SPY270115C00605000",
        underlying="SPY",
        expiration=exp,
        strike=Decimal("605"),
        right=OptionRight.CALL,
    )
    p590 = OptionContract(
        symbol="SPY270115P00590000",
        underlying="SPY",
        expiration=exp,
        strike=Decimal("590"),
        right=OptionRight.PUT,
    )
    p595 = OptionContract(
        symbol="SPY270115P00595000",
        underlying="SPY",
        expiration=exp,
        strike=Decimal("595"),
        right=OptionRight.PUT,
    )
    quotes = {
        c600.symbol: Quote(bid=Decimal("5.00"), ask=Decimal("5.20"), as_of=now),
        c605.symbol: Quote(bid=Decimal("2.80"), ask=Decimal("3.00"), as_of=now),
        p590.symbol: Quote(bid=Decimal("2.00"), ask=Decimal("2.10"), as_of=now),
        p595.symbol: Quote(bid=Decimal("3.60"), ask=Decimal("3.80"), as_of=now),
    }

    # Inverted strikes for BULL_CALL_DEBIT must fail structurally.
    with pytest.raises(ValueError, match="BULL_CALL_DEBIT"):
        build_vertical_spread(
            family=StructureFamily.BULL_CALL_DEBIT,
            long_contract=c605,
            short_contract=c600,
            quotes=quotes,
        )

    # Valid bull call debit: natural debit = 5.20 - 2.80 = 2.40 -> max_loss=$240, max_profit=$260.
    bull = build_vertical_spread(
        family=StructureFamily.BULL_CALL_DEBIT,
        long_contract=c600,
        short_contract=c605,
        quotes=quotes,
    )
    assert bull.max_loss_dollars == Decimal("240.00")
    assert bull.max_profit_dollars == Decimal("260.00")
    assert bull.breakevens == (Decimal("602.40"),)
    assert bull.friction.crossing_slippage_dollars == Decimal("20.00")

    # Planned-horizon 3-day matrix evaluates 5 x 3 = 15 cells cleanly.
    matrix = evaluate_horizon_pnl_matrix(
        structure=bull,
        as_of_date=now.date(),
        spot=Decimal("600"),
        base_iv=Decimal("0.18"),
        planned_exit_days_forward=3,
    )
    assert len(matrix.cells) == 15
    assert matrix.best_case_pnl_dollars > Decimal("0")
    assert matrix.worst_case_pnl_dollars < Decimal("0")

    # Iron Condor validation & exact breakevens.
    c610 = OptionContract(
        symbol="SPY270115C00610000",
        underlying="SPY",
        expiration=exp,
        strike=Decimal("610"),
        right=OptionRight.CALL,
    )
    quotes[c610.symbol] = Quote(bid=Decimal("1.40"), ask=Decimal("1.50"), as_of=now)
    condor = build_iron_condor(
        long_put=p590,
        short_put=p595,
        short_call=c605,
        long_call=c610,
        quotes=quotes,
    )
    assert condor.family == StructureFamily.IRON_CONDOR
    # Natural credit = (3.60 - 2.10) + (2.80 - 1.50) = 1.50 + 1.30 = 2.80 -> max_profit=$280.
    assert condor.max_profit_dollars == Decimal("280.00")
    assert condor.max_loss_dollars == Decimal("220.00")
    assert condor.breakevens == (Decimal("592.20"), Decimal("607.80"))

    # Calendar spread requires far expiration > near expiration.
    far_c600 = OptionContract(
        symbol="SPY270219C00600000",
        underlying="SPY",
        expiration=date(2027, 2, 19),
        strike=Decimal("600"),
        right=OptionRight.CALL,
    )
    quotes[far_c600.symbol] = Quote(bid=Decimal("7.50"), ask=Decimal("7.70"), as_of=now)
    cal = build_calendar_spread(short_near=c600, long_far=far_c600, quotes=quotes)
    assert cal.family == StructureFamily.CALENDAR_SPREAD
    assert cal.max_loss_dollars == Decimal("270.00")


def test_assignment_cascade_flags_critical_bp_and_naked_paired_long_leg() -> None:
    now = _now()
    exp_soon = date(2026, 12, 21)  # 3 DTE -> inside default 5 DTE window
    short_put = OptionContract(
        symbol="IWM261221P00240000",
        underlying="IWM",
        expiration=exp_soon,
        strike=Decimal("240"),
        right=OptionRight.PUT,
    )
    long_put = OptionContract(
        symbol="IWM261221P00235000",
        underlying="IWM",
        expiration=exp_soon,
        strike=Decimal("235"),
        right=OptionRight.PUT,
    )
    account = AccountSnapshot(
        account_id="paper-01",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("18000"),
        buying_power=Decimal("22000"),
        positions=(
            Position(
                contract=short_put,
                quantity=-1,
                avg_cost=Decimal("1.80"),
                defined_max_loss=Decimal("500"),
            ),
            Position(
                contract=long_put,
                quantity=1,
                avg_cost=Decimal("0.80"),
                defined_max_loss=Decimal("0"),
            ),
        ),
    )

    report = evaluate_assignment_cascade(
        account=account,
        as_of=now,
        config=CascadeConfig(
            max_dte=5,
            bp_warn_ratio=Decimal("0.20"),
            bp_critical_ratio=Decimal("0.10"),
        ),
    )
    # bp_after = 22,000 - 24,000 = -2,000 -> ratio = -0.08 < 0.10 -> CRITICAL!
    assert report.worst_severity == CascadeSeverity.CRITICAL
    assert report.impacts[0].paired_long_leg_left_naked is True
    assert len(report.naked_long_leg_warnings) == 1
    assert any(v.outcome == GateOutcome.BLOCK for v in report.gate_verdicts)


def test_daily_loss_latch_blocks_entries_but_preserves_reduce_only_exit_immunity() -> None:
    state = evaluate_loss_latch(
        start_of_day_equity=Decimal("25000"),
        high_water_mark_equity=Decimal("26000"),
        current_equity=Decimal("24100"),  # -3.6% intraday > 3.0% cap
        config=DailyLossLatchConfig(
            max_intraday_loss_pct=Decimal("0.03"),
            max_hwm_drawdown_pct=Decimal("0.10"),
        ),
    )
    assert state.latched_reduce_only is True

    assert (
        loss_latch_verdict(state=state, purpose=IntentPurpose.OPEN_RISK).outcome
        == GateOutcome.BLOCK
    )
    assert (
        loss_latch_verdict(state=state, purpose=IntentPurpose.CLOSE_RISK).outcome
        == GateOutcome.PASS
    )

    # Monotone: once latched, a bounce above limit still stays latched until authorized reset.
    rebound = evaluate_loss_latch(
        start_of_day_equity=Decimal("25000"),
        high_water_mark_equity=Decimal("26000"),
        current_equity=Decimal("24800"),
        previously_latched=True,
    )
    assert rebound.latched_reduce_only is True


def test_capital_allocator_is_arrival_order_invariant_and_penalizes_correlation() -> None:
    allocator = CapitalAllocator(
        AllocatorConfig(
            total_risk_budget_dollars=Decimal("1000"),
            reserved_exit_headroom_dollars=Decimal("200"),  # deployable = $800
            max_per_underlying_dollars=Decimal("500"),
            correlation_penalty_per_overlap=Decimal("0.50"),
            min_risk_adjusted_score=Decimal("0.10"),
        )
    )
    c_spy = AllocationCandidate(
        candidate_id="c-spy",
        underlying="SPY",
        strategy_family="debit",
        factor_group="us_equity",
        expected_net_edge_dollars=Decimal("100"),
        friction_cost_dollars=Decimal("10"),  # net=90, score=0.225
        required_risk_dollars=Decimal("400"),
    )
    c_iwm = AllocationCandidate(
        candidate_id="c-iwm",
        underlying="IWM",
        strategy_family="debit",
        factor_group="us_equity",  # same factor as SPY -> penalized 1/1.5 after SPY allocated!
        expected_net_edge_dollars=Decimal("98"),
        friction_cost_dollars=Decimal("10"),  # net=88, unpenalized=0.220, penalized=0.1467
        required_risk_dollars=Decimal("400"),
    )
    c_tlt = AllocationCandidate(
        candidate_id="c-tlt",
        underlying="TLT",
        strategy_family="condor",
        factor_group="us_rates",  # orthogonal factor -> keeps full score=0.200 > 0.1467!
        expected_net_edge_dollars=Decimal("88"),
        friction_cost_dollars=Decimal("8"),  # net=80, score=0.200
        required_risk_dollars=Decimal("400"),
    )
    c_weak = AllocationCandidate(
        candidate_id="c-weak",
        underlying="GLD",
        strategy_family="condor",
        factor_group="commodities",
        expected_net_edge_dollars=Decimal("25"),
        friction_cost_dollars=Decimal("10"),  # score=0.0375 < 0.10 hurdle -> keep cash!
        required_risk_dollars=Decimal("400"),
    )

    # Every single one of the 24 input arrival permutations MUST yield the exact same plan!
    baseline_plan = allocator.allocate(candidates=(c_spy, c_iwm, c_tlt, c_weak))
    for perm in permutations((c_spy, c_iwm, c_tlt, c_weak)):
        assert allocator.allocate(candidates=perm) == baseline_plan

    by_id = {d.candidate_id: d.status for d in baseline_plan.decisions}
    assert by_id["c-spy"] == AllocationStatus.ALLOCATED
    # Orthogonal TLT beats correlated IWM thanks to correlation penalty!
    assert by_id["c-tlt"] == AllocationStatus.ALLOCATED
    assert by_id["c-iwm"] == AllocationStatus.REJECTED_BUDGET_EXHAUSTED
    assert by_id["c-weak"] == AllocationStatus.REJECTED_BELOW_CASH_HURDLE
    assert baseline_plan.allocated_total_dollars == Decimal("800.00")
    assert baseline_plan.deployable_budget_dollars == Decimal("800.00")


def test_cash_and_margin_views_agree_on_delivery_but_differ_on_uncovered_stock() -> None:
    def delivery(rate: float | None) -> tuple[AssignmentActionKind, int, float, float]:
        return assignment_delivery(
            right=OptionRight.CALL,
            short_quantity=2,
            multiplier=10,
            strike=150.0,
            buying_power=5000.0,
            held_shares=5,
            short_stock_margin_rate=rate,
        )

    cash_view = delivery(None)
    margin_view = delivery(0.50)
    assert cash_view == (AssignmentActionKind.SHORT_CALL_DELIVERS_SHARES, -20, 3000.0, 8000.0)
    assert cash_view[:3] == margin_view[:3]
    assert margin_view[3] == 3875.0


def test_cascade_floor_is_strict_and_isolated_wing_never_masks_critical() -> None:
    def severity(ratio: float, isolated: bool) -> CascadeSeverity:
        return classify_cascade_severity(
            bp_ratio=ratio, warn_ratio=0.3, critical_ratio=0.1, isolated_long=isolated
        )

    with pytest.raises(ValueError, match="non-finite"):
        severity(float("nan"), False)
    assert severity(0.3, False) == CascadeSeverity.OK
    assert severity(0.3, True) == CascadeSeverity.WARN
    assert severity(0.1, False) == CascadeSeverity.WARN
    outcomes = (severity(0.1, False), severity(0.099999, True), severity(0.5, False))
    assert worst_cascade_severity(iter(outcomes)) == CascadeSeverity.CRITICAL
