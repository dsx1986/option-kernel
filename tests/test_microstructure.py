"""Invariant tests for v0.7 microstructure, envelope, backward scheduler, and shortfall."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from option_kernel import (
    ImplementationShortfallInput,
    LegTouchQuote,
    LiquidityEnvelopeConfig,
    LiquidityRegimeDelta,
    Measured,
    Quote,
    SpreadClassifierConfig,
    SpreadState,
    classify_spread_state,
    compute_implementation_shortfall,
    evaluate_liquidity_envelope,
    schedule_backward_limit_ladder,
)
from option_kernel.core.microstructure import classify_spread_bps


def _now() -> datetime:
    return datetime(2026, 12, 18, 15, 0, tzinfo=UTC)


def test_spread_classifier_hysteresis_and_no_prior_baseline() -> None:
    now = _now()
    cfg = SpreadClassifierConfig(
        wide_enter_bps=Decimal("300"),
        wide_exit_bps=Decimal("200"),
    )

    # First quote even with wide 400 bps spread MUST report NO_PRIOR_BASELINE, not DETERIORATED.
    wide_q = Quote(bid=Decimal("4.90"), ask=Decimal("5.10"), as_of=now)  # 400 bps
    res1 = classify_spread_state(quote=wide_q, now=now, previous_state=None, config=cfg)
    assert res1.state == SpreadState.WIDE
    assert res1.regime_delta == LiquidityRegimeDelta.NO_PRIOR_BASELINE

    # Tightening to 240 bps (between wide_exit=200 and wide_enter=300) holds WIDE via hysteresis.
    mid_q = Quote(bid=Decimal("4.94"), ask=Decimal("5.06"), as_of=now)  # 240 bps
    res2 = classify_spread_state(quote=mid_q, now=now, previous_state=SpreadState.WIDE, config=cfg)
    assert res2.state == SpreadState.WIDE
    assert res2.raw_state == SpreadState.NORMAL
    assert res2.hysteresis_applied is True
    assert res2.regime_delta == LiquidityRegimeDelta.STABLE

    # Tightening below wide_exit_bps (160 bps < 200) cleanly downgrades to NORMAL + IMPROVED.
    tight_q = Quote(bid=Decimal("4.96"), ask=Decimal("5.04"), as_of=now)  # 160 bps
    res3 = classify_spread_state(
        quote=tight_q, now=now, previous_state=SpreadState.WIDE, config=cfg
    )
    assert res3.state == SpreadState.NORMAL
    assert res3.hysteresis_applied is False
    assert res3.regime_delta == LiquidityRegimeDelta.IMPROVED

    # Stale or one-sided quotes classified accurately.
    one_sided = Quote(bid=Decimal("0"), ask=Decimal("0.20"), as_of=now)
    assert (
        classify_spread_state(quote=one_sided, now=now, previous_state=SpreadState.NORMAL).state
        == SpreadState.ONE_SIDED
    )


def test_liquidity_envelope_caps_touch_and_oi_without_coercing_unknown_oi() -> None:
    now = _now()
    q_known = Quote(
        bid=Decimal("5.00"),
        ask=Decimal("5.10"),
        as_of=now,
        open_interest=Measured.known(80),  # 5% of 80 = 4 contracts
    )
    q_unknown = Quote(
        bid=Decimal("2.90"),
        ask=Decimal("3.00"),
        as_of=now,
        open_interest=Measured[int].unknown("feed_oi_omitted"),
    )

    res = evaluate_liquidity_envelope(
        legs=(
            LegTouchQuote(symbol="L1", quote=q_known, bid_size=30, ask_size=20, is_buy_leg=True),
            LegTouchQuote(symbol="L2", quote=q_unknown, bid_size=12, ask_size=20, is_buy_leg=False),
        ),
        desired_units=10,
        config=LiquidityEnvelopeConfig(require_known_open_interest=False),
    )
    # 5% of L1 OI (80) = 4, 50% of L2 bid_size (12) = 6 -> cap is 4; unknown OI preserved!
    assert res.max_executable_units == 4
    assert res.bottleneck_symbol == "L1"
    assert res.open_interest_unknown_legs == ("L2",)

    # When require_known_open_interest=True, unknown OI blocks entry size to 0.
    strict_res = evaluate_liquidity_envelope(
        legs=(
            LegTouchQuote(symbol="L1", quote=q_known, bid_size=30, ask_size=20, is_buy_leg=True),
            LegTouchQuote(symbol="L2", quote=q_unknown, bid_size=12, ask_size=20, is_buy_leg=False),
        ),
        desired_units=10,
        config=LiquidityEnvelopeConfig(require_known_open_interest=True),
    )
    assert strict_res.max_executable_units == 0
    assert strict_res.bottleneck_symbol == "L2"


def test_backward_deadline_scheduler_respects_hard_cutoff() -> None:
    now = _now()
    # Tight 11s deadline -> cannot fit 3x4s rungs after 2s buffer (9s usable -> 2 rungs).
    sched = schedule_backward_limit_ladder(
        now=now,
        hard_deadline=now + timedelta(seconds=11),
        passive_price=Decimal("2.00"),
        aggressive_price=Decimal("2.20"),
        is_buy=True,
        requested_rungs=3,
        min_rung_seconds=4.0,
        safety_buffer_seconds=2.0,
    )
    assert sched.feasible is True
    assert len(sched.rungs) == 2
    assert sched.rungs[0].limit_price == Decimal("2.00")
    assert sched.rungs[-1].limit_price == Decimal("2.20")
    assert sched.rungs[-1].expires_at == now + timedelta(seconds=9)

    # Deadline inside safety buffer -> infeasible!
    infeasible = schedule_backward_limit_ladder(
        now=now,
        hard_deadline=now + timedelta(seconds=4),
        passive_price=Decimal("2.00"),
        aggressive_price=Decimal("2.20"),
        is_buy=True,
    )
    assert infeasible.feasible is False
    assert infeasible.rungs == ()


def test_implementation_shortfall_separates_delay_exec_opportunity_and_markout() -> None:
    sf = compute_implementation_shortfall(
        ImplementationShortfallInput(
            decision_mid=Decimal("2.00"),
            arrival_mid=Decimal("2.05"),
            executed_avg_price=Measured.known(Decimal("2.10")),
            post_fill_markout_mid=Measured.known(Decimal("2.22")),
            terminal_eval_mid=Measured.known(Decimal("2.30")),
            target_qty=2,
            filled_qty=1,
            is_buy=True,
            multiplier=100,
            fees_dollars=Decimal("1.50"),
        )
    )
    # delay = (2.05 - 2.00) * 2 * 100 = $10.00
    assert sf.delay_cost_dollars == Decimal("10.00")
    # exec = (2.10 - 2.05) * 1 * 100 = $5.00
    assert sf.execution_cost_dollars.value == Decimal("5.00")
    # opp = (2.30 - 2.00) * 1 * 100 = $30.00
    assert sf.unfilled_opportunity_cost_dollars.value == Decimal("30.00")
    # total = 10 + 5 + 30 + 1.50 = $46.50
    assert sf.total_shortfall_dollars.value == Decimal("46.50")
    # markout = (2.22 - 2.10) * 1 * 100 = +$12.00 favorable post-fill drift
    assert sf.post_fill_markout_pnl_dollars.value == Decimal("12.00")


def test_unrounded_spread_release_and_enter_edges() -> None:
    def classify(bps: float, previous: SpreadState) -> tuple[SpreadState, SpreadState]:
        return classify_spread_bps(
            spread_bps=bps,
            previous_state=previous,
            normal_enter_bps=10.0,
            normal_exit_bps=8.0,
            wide_enter_bps=30.0,
            wide_exit_bps=20.0,
            extreme_enter_bps=100.0,
            extreme_exit_bps=70.0,
        )

    with pytest.raises(ValueError, match="finite"):
        classify(float("nan"), SpreadState.NORMAL)
    for boundary, old, raw in (
        (8.0, SpreadState.NORMAL, SpreadState.TIGHT),
        (20.0, SpreadState.WIDE, SpreadState.NORMAL),
        (70.0, SpreadState.EXTREME, SpreadState.WIDE),
    ):
        assert classify(boundary, old) == (raw, old)
        assert classify(boundary - 0.0001, old) == (raw, raw)
    assert classify(100.0, SpreadState.TIGHT) == (SpreadState.EXTREME, SpreadState.EXTREME)
    assert classify(25.0, SpreadState.STALE) == (SpreadState.NORMAL, SpreadState.NORMAL)
