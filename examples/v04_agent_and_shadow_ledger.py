"""v0.4 demo: OpenAIStructuredAdvisor (fail-safe degradation) & Class E/F ShadowLedger."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from option_kernel import (
    AgentContextPacket,
    AgentDecisionPacket,
    CandidateSummary,
    ConfidenceTier,
    DecisionAction,
    GateEngine,
    OpenAIResponsesPayload,
    OpenAIStructuredAdvisor,
    ShadowDecisionRecord,
    ShadowLedger,
    ShadowLedgerConfig,
    ShadowOutcomeRecord,
    TradeHorizon,
    TriState,
)


class _StubOpenAIClient:
    def __init__(self, *, fail: bool = False) -> None:
        self._fail = fail

    def generate_structured_json(self, payload: OpenAIResponsesPayload) -> str:
        del payload
        if self._fail:
            raise TimeoutError("simulated upstream API timeout")
        return AgentDecisionPacket(
            action=DecisionAction.OPEN_SPREAD,
            selected_candidate_id="cand-spy-debit-1",
            horizon=TradeHorizon.MULTI_DAY,
            confidence=ConfidenceTier.MEDIUM,
            invalidation_condition="SPY closes below 595 support",
            rationale="Defined-risk trend continuation within remaining account risk budget.",
        ).model_dump_json()


def main() -> None:
    now = datetime(2026, 12, 18, 15, 0, tzinfo=UTC)
    context = AgentContextPacket(
        snapshot_id="snap-20261218-1500",
        as_of=now,
        remaining_account_risk_budget=Decimal("1200"),
        portfolio_greeks_state=TriState.PASS,
        candidates=(
            CandidateSummary(
                candidate_id="cand-spy-debit-1",
                underlying="SPY",
                structure_name="bull_call_debit_spread",
                dte=28,
                defined_max_loss=Decimal("210"),
                estimated_reward=Decimal("290"),
                data_quality=TriState.PASS,
            ),
        ),
    )

    # 1. Healthy structured advisor attaches deterministic provenance.
    advisor = OpenAIStructuredAdvisor(client=_StubOpenAIClient(), model="gpt-5-mini")
    ok_resp = advisor.advise(context=context, now=now)
    print(
        f"[1] Advisor OK: action={ok_resp.decision.action.value}, "
        f"degraded={ok_resp.degraded_to_no_trade}, advisor_id={ok_resp.provenance.advisor_id}"
    )

    # 2. Provider outage degrades cleanly to NO_TRADE without raising.
    failing_advisor = OpenAIStructuredAdvisor(
        client=_StubOpenAIClient(fail=True), model="gpt-5-mini"
    )
    deg_resp = failing_advisor.advise(context=context, now=now)
    print(
        f"[2] Provider timeout: action={deg_resp.decision.action.value}, "
        f"degraded={deg_resp.degraded_to_no_trade}, reason={deg_resp.degradation_reason}"
    )

    # 3. Class E/F ShadowLedger tracks net-of-cost edge vs no-trade and naive baselines.
    ledger = ShadowLedger(ShadowLedgerConfig(min_sample_size_for_promotion=2))
    for i, (gross, cost, naive) in enumerate(
        [
            (Decimal("140"), Decimal("12"), Decimal("50")),
            (Decimal("95"), Decimal("10"), Decimal("20")),
        ],
        start=1,
    ):
        did = f"dec-{i}"
        ledger.record_decision(
            ShadowDecisionRecord(
                decision_id=did,
                thesis_id=f"thesis-{i}",
                strategy_family="multi_day_debit_spread",
                action=DecisionAction.OPEN_SPREAD,
                recorded_at=now,
                defined_max_loss=Decimal("210"),
                estimated_entry_cost=Decimal("6"),
                approved_by_kernel=True,
            )
        )
        ledger.record_outcome(
            ShadowOutcomeRecord(
                decision_id=did,
                settled_at=now + timedelta(days=2),
                gross_pnl=gross,
                execution_cost=cost,
                naive_baseline_pnl=naive,
            )
        )

    summary = ledger.summarize_strategy("multi_day_debit_spread")
    promo_verdict = ledger.promotion_verdict("multi_day_debit_spread")
    gate_eval = GateEngine().evaluate([promo_verdict])
    print(
        f"[3] ShadowLedger: n={summary.settled_samples}, net={summary.total_net_pnl}, "
        f"vs_naive={summary.net_vs_naive_baseline}, promo={summary.promotion_eligible}, "
        f"class_f_blocks_trade={not gate_eval.approved}"
    )


if __name__ == "__main__":
    main()
