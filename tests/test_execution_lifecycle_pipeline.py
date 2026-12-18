"""Tests for Class B ExecutionSafetyGate, lifecycle classification, leases, and 4-stage pipeline."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from option_kernel.agent.contracts import (
    AgentDecisionPacket,
    ConfidenceTier,
    DecisionAction,
)
from option_kernel.core.execution import ExecutionSafetyConfig, ExecutionSafetyGate
from option_kernel.core.gates import GateClass, GateEngine, GateOutcome, GateVerdict
from option_kernel.core.lifecycle import (
    ExecutorLeaseRegistry,
    PositionGroup,
    PositionGroupStatus,
    ThesisLineage,
    TradeHorizon,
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
    TriState,
)
from option_kernel.runtime.pipeline import DecisionPipeline


def _now() -> datetime:
    return datetime(2026, 12, 18, 15, 0, tzinfo=UTC)


def _spread_contracts() -> tuple[OptionContract, OptionContract]:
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
    return long_call, short_call


def test_stale_quote_and_duplicate_idempotency_blocked_by_class_b() -> None:
    now = _now()
    long_call, _ = _spread_contracts()
    exec_gate = ExecutionSafetyGate(ExecutionSafetyConfig(max_quote_age_seconds=10.0))
    engine = GateEngine()
    account = AccountSnapshot(
        account_id="paper-01",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("20000"),
        buying_power=Decimal("20000"),
    )
    intent = OrderIntent(
        intent_id="dup-intent-1",
        thesis_id="t-1",
        purpose=IntentPurpose.OPEN_RISK,
        legs=(OptionLeg(contract=long_call, side=LegSide.BUY_TO_OPEN, quantity=1),),
        limit_price=Decimal("5.00"),
        max_defined_loss=Decimal("500"),
        created_at=now,
    )

    stale_quotes = {
        long_call.symbol: Quote(
            bid=Decimal("4.95"),
            ask=Decimal("5.05"),
            as_of=now - timedelta(seconds=30),
        )
    }
    res_stale = engine.evaluate(exec_gate.evaluate(intent, account, stale_quotes, now))
    assert res_stale.approved is False
    assert any("quote_freshness" in r for r in res_stale.blocking_reasons)

    fresh_quotes = {
        long_call.symbol: Quote(
            bid=Decimal("4.95"),
            ask=Decimal("5.05"),
            as_of=now - timedelta(seconds=2),
        )
    }
    res_fresh = engine.evaluate(exec_gate.evaluate(intent, account, fresh_quotes, now))
    assert res_fresh.approved is True

    exec_gate.record_submitted(intent.intent_id)
    res_dup = engine.evaluate(exec_gate.evaluate(intent, account, fresh_quotes, now))
    assert res_dup.approved is False
    assert any("idempotency_dedup" in r for r in res_dup.blocking_reasons)


def test_protective_leg_strip_guard_blocks_naked_short_exposure() -> None:
    now = _now()
    long_call, short_call = _spread_contracts()
    account = AccountSnapshot(
        account_id="paper-01",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("20000"),
        buying_power=Decimal("20000"),
        positions=(
            Position(
                contract=long_call,
                quantity=2,
                avg_cost=Decimal("5.00"),
                defined_max_loss=Decimal("420"),
                thesis_id="t-1",
            ),
            Position(
                contract=short_call,
                quantity=-2,
                avg_cost=Decimal("2.90"),
                defined_max_loss=Decimal("0"),
                thesis_id="t-1",
            ),
        ),
    )
    quotes = {
        long_call.symbol: Quote(bid=Decimal("5.00"), ask=Decimal("5.10"), as_of=now),
        short_call.symbol: Quote(bid=Decimal("2.90"), ask=Decimal("3.00"), as_of=now),
    }

    # Closing only the long leg leaves 2 short calls uncovered -> must BLOCK.
    strip_intent = OrderIntent(
        intent_id="strip-1",
        thesis_id="t-1",
        purpose=IntentPurpose.REDUCE_RISK,
        legs=(OptionLeg(contract=long_call, side=LegSide.SELL_TO_CLOSE, quantity=2),),
        limit_price=Decimal("5.00"),
        max_defined_loss=Decimal("0"),
        created_at=now,
    )
    exec_gate = ExecutionSafetyGate(ExecutionSafetyConfig())
    summary = GateEngine().evaluate(exec_gate.evaluate(strip_intent, account, quotes, now))
    assert summary.approved is False
    assert any("protective_leg_strip_guard" in r for r in summary.blocking_reasons)


def test_position_group_classifies_intact_vs_broken_leg_and_closed() -> None:
    now = _now()
    long_call, short_call = _spread_contracts()
    lineage = ThesisLineage(
        thesis_id="t-1",
        opened_at=now,
        planned_horizon=TradeHorizon.MULTI_DAY,
        invalidation_summary="Close below 595 support",
    )
    ratios = {long_call.symbol: 1, short_call.symbol: -1}

    intact = PositionGroup.classify(
        group_id="grp-1",
        lineage=lineage,
        expected_leg_ratios=ratios,
        live_positions=(
            Position(
                contract=long_call,
                quantity=3,
                avg_cost=Decimal("5"),
                defined_max_loss=Decimal("600"),
            ),
            Position(
                contract=short_call,
                quantity=-3,
                avg_cost=Decimal("3"),
                defined_max_loss=Decimal("0"),
            ),
        ),
    )
    assert intact.status == PositionGroupStatus.INTACT

    broken = PositionGroup.classify(
        group_id="grp-1",
        lineage=lineage,
        expected_leg_ratios=ratios,
        live_positions=(
            Position(
                contract=long_call,
                quantity=3,
                avg_cost=Decimal("5"),
                defined_max_loss=Decimal("600"),
            ),
            Position(
                contract=short_call,
                quantity=-2,
                avg_cost=Decimal("3"),
                defined_max_loss=Decimal("0"),
            ),
        ),
    )
    assert broken.status == PositionGroupStatus.BROKEN_LEG

    closed = PositionGroup.classify(
        group_id="grp-1",
        lineage=lineage,
        expected_leg_ratios=ratios,
        live_positions=(),
    )
    assert closed.status == PositionGroupStatus.CLOSED


def test_executor_lease_enforces_single_active_owner() -> None:
    now = _now()
    registry = ExecutorLeaseRegistry()

    lease1 = registry.acquire(
        scope_id="grp-1", owner_id="fast-watchdog", now=now, ttl=timedelta(seconds=30)
    )
    assert lease1 is not None

    # Competing executor is rejected while lease is active.
    lease2 = registry.acquire(
        scope_id="grp-1",
        owner_id="slow-review",
        now=now + timedelta(seconds=10),
        ttl=timedelta(seconds=30),
    )
    assert lease2 is None
    assert (
        registry.active_owner(scope_id="grp-1", now=now + timedelta(seconds=10)) == "fast-watchdog"
    )

    # After TTL expires, another executor may take over cleanly.
    lease3 = registry.acquire(
        scope_id="grp-1",
        owner_id="slow-review",
        now=now + timedelta(seconds=31),
        ttl=timedelta(seconds=30),
    )
    assert lease3 is not None
    assert registry.release(scope_id="grp-1", owner_id="slow-review") is True


def test_agent_decision_packet_rejects_free_text_horizon_and_extra_fields() -> None:
    valid = AgentDecisionPacket(
        action=DecisionAction.OPEN_SPREAD,
        selected_candidate_id="cand-1",
        horizon=TradeHorizon.MULTI_DAY,
        confidence=ConfidenceTier.MEDIUM,
        invalidation_condition="Underlying closes below 595",
        rationale="Positive drift with defined risk inside account budget.",
    )
    assert valid.horizon == TradeHorizon.MULTI_DAY

    # Free-text annotated horizon like "intraday_only (1DTE)" must fail schema validation upfront.
    with pytest.raises(ValidationError):
        AgentDecisionPacket.model_validate(
            {
                "action": "OPEN_SPREAD",
                "selected_candidate_id": "cand-1",
                "horizon": "intraday_only (1DTE)",
                "confidence": "HIGH",
                "invalidation_condition": "Break of low",
                "rationale": "Test",
            }
        )


def test_pipeline_end_to_end_degrades_missing_oi_and_never_lets_class_g_kill_order() -> None:
    now = _now()
    long_call, short_call = _spread_contracts()
    pipeline = DecisionPipeline(
        gate_engine=GateEngine(),
        risk_gate=AccountRiskGate(AccountRiskConfig(max_account_risk_pct=Decimal("0.05"))),
        execution_gate=ExecutionSafetyGate(ExecutionSafetyConfig(max_quote_age_seconds=15.0)),
    )
    account = AccountSnapshot(
        account_id="paper-01",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("18000"),
        buying_power=Decimal("18000"),
        portfolio_greeks=Measured.known(
            Greeks(delta=Decimal("0"), gamma=Decimal("0"), theta=Decimal("0"), vega=Decimal("0"))
        ),
    )
    intent = OrderIntent(
        intent_id="pipe-1",
        thesis_id="t-1",
        purpose=IntentPurpose.OPEN_RISK,
        legs=(
            OptionLeg(contract=long_call, side=LegSide.BUY_TO_OPEN, quantity=1),
            OptionLeg(contract=short_call, side=LegSide.SELL_TO_OPEN, quantity=1),
        ),
        limit_price=Decimal("2.10"),
        max_defined_loss=Decimal("210"),
        created_at=now,
    )
    quotes = {
        long_call.symbol: Quote(
            bid=Decimal("5.00"),
            ask=Decimal("5.10"),
            as_of=now,
            open_interest=Measured[int].unknown("unreported_by_feed"),
        ),
        short_call.symbol: Quote(
            bid=Decimal("2.90"),
            ask=Decimal("3.00"),
            as_of=now,
            open_interest=Measured.known(1000),
        ),
    }

    result = pipeline.evaluate(
        intent=intent,
        account=account,
        quotes=quotes,
        now=now,
        extra_verdicts=(
            GateVerdict(
                gate_name="llm_citation_audit",
                gate_class=GateClass.G,
                outcome=GateOutcome.BLOCK,
                reason="missing citation",
            ),
        ),
    )

    assert result.approved is True
    assert result.data_readiness.overall == TriState.UNKNOWN
    assert len(result.summary.contract_violations) == 1
