"""v0.6 demo: structure factory, planned-horizon valuation, BP cascade, and order-invariant CCA."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

from option_kernel import (
    AccountSnapshot,
    AllocationCandidate,
    AllocatorConfig,
    CapitalAllocator,
    OptionContract,
    OptionRight,
    Position,
    Quote,
    StructureFamily,
    build_vertical_spread,
    evaluate_assignment_cascade,
    evaluate_horizon_pnl_matrix,
)


def main() -> None:
    now = datetime(2026, 12, 18, 15, 0, tzinfo=UTC)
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
    quotes = {
        long_call.symbol: Quote(bid=Decimal("5.00"), ask=Decimal("5.20"), as_of=now),
        short_call.symbol: Quote(bid=Decimal("2.80"), ask=Decimal("3.00"), as_of=now),
    }

    # 1. Canonical vertical spread with natural crossing friction + 3-day horizon valuation.
    spread = build_vertical_spread(
        family=StructureFamily.BULL_CALL_DEBIT,
        long_contract=long_call,
        short_contract=short_call,
        quotes=quotes,
        contracts=1,
    )
    matrix = evaluate_horizon_pnl_matrix(
        structure=spread,
        as_of_date=now.date(),
        spot=Decimal("600"),
        base_iv=Decimal("0.18"),
        planned_exit_days_forward=3,
    )
    print(
        f"[1] {spread.family.value}: max_loss=${spread.max_loss_dollars}, "
        f"max_profit=${spread.max_profit_dollars}, "
        f"friction=${spread.friction.crossing_slippage_dollars}, "
        f"3d horizon PnL=[${matrix.worst_case_pnl_dollars}, ${matrix.best_case_pnl_dollars}]"
    )

    # 2. Assignment cascade simulation on an expiring short put.
    short_put = OptionContract(
        symbol="IWM261221P00240000",
        underlying="IWM",
        expiration=date(2026, 12, 21),
        strike=Decimal("240"),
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
        ),
    )
    cascade = evaluate_assignment_cascade(account=account, as_of=now)
    print(
        f"[2] Assignment Cascade: severity={cascade.worst_severity.value}, "
        f"worst_bp_ratio={cascade.worst_bp_after_ratio}"
    )

    # 3. Order-invariant Central Capital Allocator with correlation penalty.
    allocator = CapitalAllocator(
        AllocatorConfig(
            total_risk_budget_dollars=Decimal("1000"),
            reserved_exit_headroom_dollars=Decimal("200"),
            max_per_underlying_dollars=Decimal("500"),
            correlation_penalty_per_overlap=Decimal("0.40"),
            min_risk_adjusted_score=Decimal("0.08"),
        )
    )
    candidates = (
        AllocationCandidate(
            candidate_id="c-spy",
            underlying="SPY",
            strategy_family="bull_call_debit",
            factor_group="us_equity_beta",
            expected_net_edge_dollars=Decimal("90"),
            friction_cost_dollars=Decimal("10"),
            required_risk_dollars=Decimal("400"),
        ),
        AllocationCandidate(
            candidate_id="c-iwm",
            underlying="IWM",
            strategy_family="bull_call_debit",
            factor_group="us_equity_beta",
            expected_net_edge_dollars=Decimal("88"),
            friction_cost_dollars=Decimal("10"),
            required_risk_dollars=Decimal("400"),
        ),
        AllocationCandidate(
            candidate_id="c-tlt",
            underlying="TLT",
            strategy_family="iron_condor",
            factor_group="us_rates",
            expected_net_edge_dollars=Decimal("82"),
            friction_cost_dollars=Decimal("8"),
            required_risk_dollars=Decimal("400"),
        ),
    )
    plan = allocator.allocate(candidates=candidates)
    print(
        f"[3] Allocator: deployable=${plan.deployable_budget_dollars}, "
        f"allocated=${plan.allocated_total_dollars}, cash_kept=${plan.retained_cash_dollars}"
    )
    for d in plan.decisions:
        print(
            f"    {d.candidate_id} ({d.factor_group}): {d.status.value} score={d.effective_score}"
        )


if __name__ == "__main__":
    main()
