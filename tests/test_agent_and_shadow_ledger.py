"""Tests for Class E/F ShadowLedger and OpenAIStructuredAdvisor."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from option_kernel import (
    AgentContextPacket,
    AgentDecisionPacket,
    ConfidenceTier,
    DecisionAction,
    GateClass,
    GateEngine,
    GateEvaluationSummary,
    GateOutcome,
    OpenAIResponsesPayload,
    OpenAIStructuredAdvisor,
    ShadowDecisionRecord,
    ShadowLedger,
    ShadowLedgerConfig,
    ShadowOutcomeRecord,
    StructuredOutputClient,
    TradeHorizon,
    TriState,
    agent_decision_json_schema,
)


def _now() -> datetime:
    return datetime(2026, 12, 18, 15, 0, tzinfo=UTC)


class _FakeClient:
    def __init__(self, response: str | Exception) -> None:
        self._response = response

    def generate_structured_json(self, payload: OpenAIResponsesPayload) -> str:
        assert payload.text_format.strict is True
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def test_agent_decision_json_schema_is_openai_strict_compatible() -> None:
    schema = json.loads(agent_decision_json_schema())
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"].keys())


def test_openai_advisor_valid_output_and_fail_safe_degradation() -> None:
    now = _now()
    ctx = AgentContextPacket(
        snapshot_id="snap-1",
        as_of=now,
        remaining_account_risk_budget=Decimal("1000"),
        portfolio_greeks_state=TriState.PASS,
    )

    valid_json = AgentDecisionPacket(
        action=DecisionAction.HOLD,
        target_group_id="grp-1",
        horizon=TradeHorizon.MULTI_DAY,
        confidence=ConfidenceTier.HIGH,
        invalidation_condition="Break below 590",
        rationale="Thesis intact with positive theta/delta profile.",
    ).model_dump_json()

    ok_client = _FakeClient(valid_json)
    assert isinstance(ok_client, StructuredOutputClient)
    ok_res = OpenAIStructuredAdvisor(client=ok_client, model="gpt-5-mini").advise(
        context=ctx, now=now
    )
    assert ok_res.degraded_to_no_trade is False
    assert ok_res.decision.action == DecisionAction.HOLD
    assert ok_res.provenance.snapshot_id == "snap-1"
    assert ok_res.provenance.advisor_id == "openai:gpt-5-mini"

    # Free-text horizon like "intraday_only (1DTE)" degrades safely to NO_TRADE instead of crashing.
    bad_json = json.dumps(
        {
            "action": "OPEN_SPREAD",
            "selected_candidate_id": "c-1",
            "target_group_id": None,
            "horizon": "intraday_only (1DTE)",
            "confidence": "HIGH",
            "invalidation_condition": "stop",
            "rationale": "bad enum",
        }
    )
    bad_res = OpenAIStructuredAdvisor(client=_FakeClient(bad_json)).advise(context=ctx, now=now)
    assert bad_res.degraded_to_no_trade is True
    assert bad_res.decision.action == DecisionAction.NO_TRADE
    assert bad_res.degradation_reason is not None
    assert "schema_validation_failed" in bad_res.degradation_reason

    # Provider timeout also degrades safely to NO_TRADE.
    timeout_res = OpenAIStructuredAdvisor(
        client=_FakeClient(TimeoutError("network timeout"))
    ).advise(context=ctx, now=now)
    assert timeout_res.degraded_to_no_trade is True
    assert timeout_res.decision.action == DecisionAction.NO_TRADE
    assert timeout_res.degradation_reason == "provider_error:TimeoutError"


def test_shadow_ledger_net_edge_baselines_and_non_blocking_class_f_verdict() -> None:
    now = _now()
    ledger = ShadowLedger(
        ShadowLedgerConfig(
            min_sample_size_for_promotion=2,
            min_net_edge_vs_no_trade=Decimal("0"),
            min_net_edge_vs_naive=Decimal("0"),
        )
    )

    # Strategy A: profitable gross, but execution costs + naive baseline beat it -> NOT eligible.
    for i in range(1, 3):
        did = f"a-{i}"
        ledger.record_decision(
            ShadowDecisionRecord(
                decision_id=did,
                thesis_id=f"ta-{i}",
                strategy_family="overtraded_0dte",
                action=DecisionAction.OPEN_SPREAD,
                recorded_at=now,
                defined_max_loss=Decimal("200"),
                approved_by_kernel=True,
            )
        )
        ledger.record_outcome(
            ShadowOutcomeRecord(
                decision_id=did,
                settled_at=now + timedelta(hours=4),
                gross_pnl=Decimal("30"),
                execution_cost=Decimal("25"),  # net = +5
                naive_baseline_pnl=Decimal("40"),  # vs naive = -35!
            )
        )

    sum_a = ledger.summarize_strategy("overtraded_0dte")
    assert sum_a.total_net_pnl == Decimal("10.00")
    assert sum_a.net_vs_naive_baseline == Decimal("-70.00")
    assert sum_a.promotion_eligible is False

    # Class F verdict warns but NEVER blocks a single trade synchronously.
    verdict_a = ledger.promotion_verdict("overtraded_0dte")
    assert verdict_a.gate_class == GateClass.F
    assert verdict_a.outcome == GateOutcome.WARN
    eval_summary: GateEvaluationSummary = GateEngine().evaluate([verdict_a])
    assert eval_summary.approved is True

    # Strategy B: beats both no-trade and naive baseline with sufficient sample -> eligible.
    for i in range(1, 3):
        did = f"b-{i}"
        ledger.record_decision(
            ShadowDecisionRecord(
                decision_id=did,
                thesis_id=f"tb-{i}",
                strategy_family="multi_day_debit",
                action=DecisionAction.OPEN_SPREAD,
                recorded_at=now,
                defined_max_loss=Decimal("200"),
                approved_by_kernel=True,
            )
        )
        ledger.record_outcome(
            ShadowOutcomeRecord(
                decision_id=did,
                settled_at=now + timedelta(days=2),
                gross_pnl=Decimal("120"),
                execution_cost=Decimal("10"),  # net = +110
                naive_baseline_pnl=Decimal("40"),  # vs naive = +70
            )
        )

    sum_b = ledger.summarize_strategy("multi_day_debit")
    assert sum_b.promotion_eligible is True
    assert sum_b.net_vs_naive_baseline == Decimal("140.00")
    assert ledger.promotion_verdict("multi_day_debit").outcome == GateOutcome.PASS
    assert len(ledger.summarize_all()) == 2
