"""v0.7 demo: hysteresis spread state, liquidity envelope, backward ladder, and shortfall."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from option_kernel import (
    ImplementationShortfallInput,
    LegTouchQuote,
    LiquidityRegimeDelta,
    Measured,
    Quote,
    SpreadState,
    classify_spread_state,
    compute_implementation_shortfall,
    evaluate_liquidity_envelope,
    schedule_backward_limit_ladder,
)


def main() -> None:
    now = datetime(2026, 12, 18, 15, 0, tzinfo=UTC)

    # 1. First snapshot has NO_PRIOR_BASELINE (never falsifies a regime collapse).
    q1 = Quote(
        bid=Decimal("5.00"), ask=Decimal("5.12"), as_of=now, open_interest=Measured.known(800)
    )
    c1 = classify_spread_state(quote=q1, now=now, previous_state=None)
    assert c1.regime_delta == LiquidityRegimeDelta.NO_PRIOR_BASELINE
    print(
        f"[1] Initial spread: state={c1.state.value}, "
        f"delta={c1.regime_delta.value}, bps={c1.spread_bps}"
    )

    # 2. Liquidity envelope caps units across both legs.
    env = evaluate_liquidity_envelope(
        legs=(
            LegTouchQuote(symbol="SPY_C600", quote=q1, bid_size=20, ask_size=12, is_buy_leg=True),
            LegTouchQuote(
                symbol="SPY_C605",
                quote=Quote(bid=Decimal("2.90"), ask=Decimal("2.98"), as_of=now),
                bid_size=6,
                ask_size=10,
                is_buy_leg=False,
            ),
        ),
        desired_units=10,
    )
    print(
        f"[2] Liquidity Envelope: max_units={env.max_executable_units}, "
        f"bottleneck={env.bottleneck_symbol}"
    )

    # 3. Backward deadline ladder schedules 3 rungs finishing before cutoff buffer.
    ladder = schedule_backward_limit_ladder(
        now=now,
        hard_deadline=now + timedelta(seconds=20),
        passive_price=Decimal("2.10"),
        aggressive_price=Decimal("2.22"),
        is_buy=True,
        requested_rungs=3,
    )
    print(f"[3] Backward ladder: feasible={ladder.feasible}, rungs={len(ladder.rungs)}")
    for r in ladder.rungs:
        print(f"    rung {r.rung_index}: limit={r.limit_price}, expires={r.expires_at.isoformat()}")

    # 4. CFA Implementation Shortfall decomposition.
    sf = compute_implementation_shortfall(
        ImplementationShortfallInput(
            decision_mid=Decimal("2.10"),
            arrival_mid=Decimal("2.14"),
            executed_avg_price=Measured.known(Decimal("2.18")),
            post_fill_markout_mid=Measured.known(Decimal("2.25")),
            terminal_eval_mid=Measured.known(Decimal("2.30")),
            target_qty=2,
            filled_qty=1,
            is_buy=True,
            fees_dollars=Decimal("1.30"),
        )
    )
    print(
        f"[4] Shortfall: delay=${sf.delay_cost_dollars}, exec=${sf.execution_cost_dollars.value}, "
        f"opp=${sf.unfilled_opportunity_cost_dollars.value}, "
        f"total=${sf.total_shortfall_dollars.value}, "
        f"markout_pnl=${sf.post_fill_markout_pnl_dollars.value}"
    )
    assert c1.state == SpreadState.WIDE or c1.state == SpreadState.NORMAL


if __name__ == "__main__":
    main()
