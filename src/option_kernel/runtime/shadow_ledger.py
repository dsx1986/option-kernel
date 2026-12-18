"""Class E/F asynchronous shadow ledger for net-of-cost strategy edge attribution.

Evaluates strategy decisions against no-trade (0) and naive directional baselines on the same
budget. Emits Class F promotion/sizing verdicts and NEVER synchronously blocks single orders.
"""

from __future__ import annotations

from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.agent.contracts import DecisionAction
from option_kernel.core.gates import GateClass, GateOutcome, GateVerdict

_PENNY = Decimal("0.01")
_RATE_Q = Decimal("0.0001")


class ShadowDecisionRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    decision_id: str = Field(min_length=1)
    thesis_id: str = Field(min_length=1)
    strategy_family: str = Field(min_length=1)
    action: DecisionAction
    recorded_at: datetime
    defined_max_loss: Decimal = Field(ge=Decimal("0"))
    estimated_entry_cost: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    approved_by_kernel: bool
    blocking_reasons: tuple[str, ...] = ()


class ShadowOutcomeRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    decision_id: str = Field(min_length=1)
    settled_at: datetime
    gross_pnl: Decimal
    execution_cost: Decimal = Field(ge=Decimal("0"))
    naive_baseline_pnl: Decimal = Decimal("0")

    @property
    def net_pnl(self) -> Decimal:
        return self.gross_pnl - self.execution_cost


class ShadowLedgerConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    min_sample_size_for_promotion: int = Field(default=30, ge=1)
    min_net_edge_vs_no_trade: Decimal = Decimal("0")
    min_net_edge_vs_naive: Decimal = Decimal("0")


class StrategyEdgeSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy_family: str
    total_decisions: int
    settled_samples: int
    approved_count: int
    blocked_count: int
    total_net_pnl: Decimal
    avg_net_pnl: Decimal
    net_vs_no_trade: Decimal
    net_vs_naive_baseline: Decimal
    win_rate: Decimal
    promotion_eligible: bool
    promotion_reason: str


class ShadowLedger:
    """Asynchronous Class E/F ledger tracking net-of-cost edge vs. no-trade and naive baselines."""

    def __init__(self, config: ShadowLedgerConfig | None = None) -> None:
        self._config = config or ShadowLedgerConfig()
        self._decisions: dict[str, ShadowDecisionRecord] = {}
        self._outcomes: dict[str, ShadowOutcomeRecord] = {}

    def record_decision(self, record: ShadowDecisionRecord) -> None:
        if record.decision_id in self._decisions:
            return
        self._decisions[record.decision_id] = record

    def record_outcome(self, outcome: ShadowOutcomeRecord) -> None:
        if outcome.decision_id not in self._decisions:
            raise KeyError(f"Unknown decision_id '{outcome.decision_id}'.")
        self._outcomes[outcome.decision_id] = outcome

    def summarize_strategy(self, strategy_family: str) -> StrategyEdgeSummary:
        decisions = [d for d in self._decisions.values() if d.strategy_family == strategy_family]
        settled_pairs = [
            (d, self._outcomes[d.decision_id]) for d in decisions if d.decision_id in self._outcomes
        ]
        settled_count = len(settled_pairs)
        approved_count = sum(1 for d in decisions if d.approved_by_kernel)
        blocked_count = len(decisions) - approved_count

        if settled_count == 0:
            return StrategyEdgeSummary(
                strategy_family=strategy_family,
                total_decisions=len(decisions),
                settled_samples=0,
                approved_count=approved_count,
                blocked_count=blocked_count,
                total_net_pnl=Decimal("0.00"),
                avg_net_pnl=Decimal("0.00"),
                net_vs_no_trade=Decimal("0.00"),
                net_vs_naive_baseline=Decimal("0.00"),
                win_rate=Decimal("0.0000"),
                promotion_eligible=False,
                promotion_reason=(
                    "Insufficient settled samples "
                    f"(0/{self._config.min_sample_size_for_promotion})."
                ),
            )

        total_net = sum((o.net_pnl for _, o in settled_pairs), Decimal("0"))
        total_naive = sum((o.naive_baseline_pnl for _, o in settled_pairs), Decimal("0"))
        wins = sum(1 for _, o in settled_pairs if o.net_pnl > Decimal("0"))

        avg_net = (total_net / Decimal(settled_count)).quantize(_PENNY, rounding=ROUND_HALF_UP)
        net_vs_no_trade = total_net.quantize(_PENNY, rounding=ROUND_HALF_UP)
        net_vs_naive = (total_net - total_naive).quantize(_PENNY, rounding=ROUND_HALF_UP)
        win_rate = (Decimal(wins) / Decimal(settled_count)).quantize(
            _RATE_Q, rounding=ROUND_HALF_UP
        )

        if settled_count < self._config.min_sample_size_for_promotion:
            eligible = False
            reason = (
                f"Insufficient settled samples "
                f"({settled_count}/{self._config.min_sample_size_for_promotion})."
            )
        elif net_vs_no_trade <= self._config.min_net_edge_vs_no_trade:
            eligible = False
            reason = (
                f"Net-of-cost PnL {net_vs_no_trade} does not beat no-trade threshold "
                f"{self._config.min_net_edge_vs_no_trade}."
            )
        elif net_vs_naive <= self._config.min_net_edge_vs_naive:
            eligible = False
            reason = (
                f"Incremental edge vs naive baseline {net_vs_naive} does not exceed "
                f"{self._config.min_net_edge_vs_naive}."
            )
        else:
            eligible = True
            reason = (
                f"Promotion eligible: n={settled_count}, net_vs_no_trade={net_vs_no_trade}, "
                f"net_vs_naive={net_vs_naive}."
            )

        return StrategyEdgeSummary(
            strategy_family=strategy_family,
            total_decisions=len(decisions),
            settled_samples=settled_count,
            approved_count=approved_count,
            blocked_count=blocked_count,
            total_net_pnl=net_vs_no_trade,
            avg_net_pnl=avg_net,
            net_vs_no_trade=net_vs_no_trade,
            net_vs_naive_baseline=net_vs_naive,
            win_rate=win_rate,
            promotion_eligible=eligible,
            promotion_reason=reason,
        )

    def summarize_all(self) -> tuple[StrategyEdgeSummary, ...]:
        families = sorted({d.strategy_family for d in self._decisions.values()})
        return tuple(self.summarize_strategy(f) for f in families)

    def promotion_verdict(self, strategy_family: str) -> GateVerdict:
        """Return a Class F promotion/sizing verdict (never synchronously blocks single trades)."""
        summary = self.summarize_strategy(strategy_family)
        return GateVerdict(
            gate_name=f"shadow_promotion:{strategy_family}",
            gate_class=GateClass.F,
            outcome=GateOutcome.PASS if summary.promotion_eligible else GateOutcome.WARN,
            reason=summary.promotion_reason,
        )
