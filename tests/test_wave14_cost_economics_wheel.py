"""Synthetic tests for Wave 14: core.cost_economics and core.wheel_lifecycle."""

from __future__ import annotations

import math
from datetime import UTC, datetime

from option_kernel.core.cost_economics import (
    BreakEvenStatus,
    ElasticityStatus,
    ShortfallSide,
    ShortfallStatus,
    break_even_turnover,
    break_even_win_rate,
    cost_cliff_curve,
    elasticity_profile,
    implementation_shortfall,
    option_elasticity,
)
from option_kernel.core.inventory_fsm import InventoryFsmState
from option_kernel.core.wheel_lifecycle import (
    REASON_ASSIGNMENT_ACK_KEEP,
    REASON_ELIGIBLE,
    REASON_INSUFFICIENT_BUYING_POWER,
    REASON_UNKNOWN_SYMBOL,
    EquityInventorySnapshot,
    InventoryFamilyKind,
    WheelLifecycleAction,
    WheelLifecycleContext,
    WheelLifecycleStage,
    derive_wheel_lifecycle_plan,
    evaluate_inventory_aware_family_eligibility,
    wheel_lifecycle_context_from_payload,
)


def test_implementation_shortfall_decomposition_and_refusals() -> None:
    res = implementation_shortfall(
        side=ShortfallSide.BUY,
        decided_quantity=5.0,
        filled_quantity=3.0,
        decision_price=2.00,
        arrival_price=2.10,
        fill_price=2.15,
        unfilled_valuation_price=2.40,
        fees=6.0,
        contract_multiplier=100.0,
    )
    assert res.status is ShortfallStatus.OK
    assert res.decomposition_holds is True
    assert math.isclose(res.delay_cost, 30.0)
    assert math.isclose(res.execution_cost, 15.0)
    assert math.isclose(res.opportunity_cost, 80.0)
    assert math.isclose(res.total, 131.0)
    assert math.isclose(res.unfilled_fraction, 0.4)
    assert res.to_payload()["decomposition_holds"] is True

    overfill = implementation_shortfall(
        side=ShortfallSide.SELL,
        decided_quantity=1.0,
        filled_quantity=2.0,
        decision_price=1.0,
        arrival_price=1.0,
        fill_price=1.0,
        unfilled_valuation_price=1.0,
    )
    assert overfill.status is ShortfallStatus.OVERFILL


def test_break_even_and_cost_cliff_curve() -> None:
    turn = break_even_turnover(
        gross_sharpe=1.5,
        target_net_sharpe=0.5,
        annual_volatility=0.20,
        round_trip_fraction=0.002,
    )
    assert turn.status is BreakEvenStatus.OK
    assert math.isclose(turn.annual_turnover or 0.0, 100.0)
    assert turn.to_payload()["status"] == "ok"

    win = break_even_win_rate(credit=150.0, max_loss=350.0, round_trip_dollars=10.0)
    assert win.status is BreakEvenStatus.OK
    assert math.isclose(win.win_rate or 0.0, 360.0 / 500.0)
    assert win.friction_penalty is not None and win.friction_penalty > 0.0

    bad_win = break_even_win_rate(credit=50.0, max_loss=450.0, round_trip_dollars=60.0)
    assert bad_win.status is BreakEvenStatus.UNREACHABLE_WIN_RATE

    cliff = cost_cliff_curve(
        gross_sharpe=2.0,
        annual_volatility=0.20,
        round_trip_fraction=0.003,
        cadences=[4.0, 12.0, 52.0, 252.0],
        signal_decay_per_day=0.05,
        target_net_sharpe=0.5,
    )
    assert cliff.status is BreakEvenStatus.OK
    assert cliff.peak_trades_per_year is not None
    assert cliff.cliff_trades_per_year is not None
    assert cliff.to_payload()["target_net_sharpe"] == 0.5


def test_option_elasticity_and_profile() -> None:
    low = option_elasticity(delta=0.50, spot=100.0, premium=5.0)
    high = option_elasticity(delta=0.50, spot=100.0, premium=1.0)
    assert low.status is ElasticityStatus.OK and math.isclose(low.value or 0.0, 10.0)
    assert math.isclose(low.underlying_move_pct_for(8.0) or 0.0, 0.8)
    assert math.isclose(low.premium_pct_for(1.0) or 0.0, 10.0)

    prof = elasticity_profile([("AAA:90D", low), ("AAA:1D", high)])
    assert prof.status is ElasticityStatus.OK
    assert math.isclose(prof.implied_move_spread_ratio or 0.0, 5.0)
    assert prof.extremes_share_a_label_prefix is True
    assert prof.to_payload()["n_contracts"] == 2

    zero = option_elasticity(delta=0.0, spot=100.0, premium=2.0)
    assert zero.status is ElasticityStatus.ZERO_DELTA
    assert elasticity_profile([("AAA:BAD", zero)]).status is ElasticityStatus.EMPTY_BOOK


def test_inventory_eligibility_and_wheel_lifecycle_projection() -> None:
    now = datetime(2026, 6, 1, 14, 0, tzinfo=UTC)
    missing = evaluate_inventory_aware_family_eligibility(
        snapshot=None,
        reference_strike=100.0,
        as_of=now,
        symbol_override="AAA",
    )
    assert missing.any_eligible is False
    assert all(item.reason_code == REASON_UNKNOWN_SYMBOL for item in missing.items)

    snap = EquityInventorySnapshot(
        symbol="AAA",
        share_quantity=250,
        buying_power_available=5_000.0,
        as_of=now,
    )
    bundle = evaluate_inventory_aware_family_eligibility(
        snapshot=snap,
        reference_strike=100.0,
        as_of=now,
    )
    by_family = {item.family: item for item in bundle.items}
    assert by_family[InventoryFamilyKind.COVERED_CALL].contracts_supported == 2
    assert by_family[InventoryFamilyKind.COVERED_CALL].reason_code == REASON_ELIGIBLE
    assert by_family[InventoryFamilyKind.CASH_SECURED_PUT].reason_code == (
        REASON_INSUFFICIENT_BUYING_POWER
    )
    assert by_family[InventoryFamilyKind.WHEEL].contracts_supported == 2

    ctx = wheel_lifecycle_context_from_payload(
        unit_symbol="AAA",
        risk_snapshot={"underlying_symbol": "AAA", "strike": 100.0},
        legs=[],
        account_snapshot={"share_quantity_by_symbol": {"AAA": 200}, "buying_power": 15_000.0},
        exercise_assignment_state={"inventory_fsm": {"current_state": "ACK_KEEP"}},
        wheel_enabled=True,
    )
    plan = derive_wheel_lifecycle_plan(ctx, as_of=now)
    assert plan.stage is WheelLifecycleStage.COVERED_CALL_READY
    assert plan.action is WheelLifecycleAction.PROPOSE_COVERED_CALL
    assert REASON_ASSIGNMENT_ACK_KEEP in plan.reason_codes
    payload = plan.to_payload()
    assert payload["schema_version"] == "option_kernel.wheel_lifecycle_plan.v1"

    awaiting = derive_wheel_lifecycle_plan(
        WheelLifecycleContext(
            symbol="AAA",
            inventory_fsm_state=InventoryFsmState.DELIVERED_AWAITING_ACK,
        ),
        as_of=now,
    )
    assert awaiting.stage is WheelLifecycleStage.ASSIGNMENT_AWAITING_ACK

    csp_open = derive_wheel_lifecycle_plan(
        WheelLifecycleContext(
            symbol="AAA",
            option_type="PUT",
            position_qty=-2,
            buying_power_available=25_000.0,
            reference_strike=100.0,
        ),
        as_of=now,
    )
    assert csp_open.stage is WheelLifecycleStage.CASH_SECURED_PUT_OPEN
    assert csp_open.contracts_supported == 2

    cc_open = derive_wheel_lifecycle_plan(
        WheelLifecycleContext(
            symbol="AAA",
            option_type="CALL",
            position_qty=-1,
            share_quantity=100,
            reference_strike=100.0,
        ),
        as_of=now,
    )
    assert cc_open.stage is WheelLifecycleStage.COVERED_CALL_OPEN
