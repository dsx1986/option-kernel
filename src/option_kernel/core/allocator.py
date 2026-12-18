"""Daily/drawdown loss latch and arrival-order-invariant Central Capital Allocator (CCA)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.gates import GateClass, GateOutcome, GateVerdict
from option_kernel.core.types import IntentPurpose

_PENNY = Decimal("0.01")
_SCORE_Q = Decimal("0.000001")


class DailyLossLatchConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_intraday_loss_pct: Decimal = Field(
        default=Decimal("0.03"), gt=Decimal("0"), le=Decimal("1")
    )
    max_hwm_drawdown_pct: Decimal = Field(default=Decimal("0.10"), gt=Decimal("0"), le=Decimal("1"))


class DailyLossLatchState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    latched_reduce_only: bool
    intraday_loss_pct: Decimal
    hwm_drawdown_pct: Decimal
    reasons: tuple[str, ...] = ()


def evaluate_loss_latch(
    *,
    start_of_day_equity: Decimal,
    high_water_mark_equity: Decimal,
    current_equity: Decimal,
    previously_latched: bool = False,
    config: DailyLossLatchConfig | None = None,
) -> DailyLossLatchState:
    """Evaluate intraday loss and HWM drawdown latch (monotone until authorized reset)."""
    cfg = config or DailyLossLatchConfig()
    if start_of_day_equity <= Decimal("0") or high_water_mark_equity <= Decimal("0"):
        raise ValueError("start_of_day_equity and high_water_mark_equity must be > 0.")

    intraday_loss_pct = max(
        Decimal("0"),
        (start_of_day_equity - current_equity) / start_of_day_equity,
    ).quantize(_SCORE_Q, rounding=ROUND_HALF_UP)

    effective_hwm = max(high_water_mark_equity, start_of_day_equity)
    hwm_dd_pct = max(
        Decimal("0"),
        (effective_hwm - current_equity) / effective_hwm,
    ).quantize(_SCORE_Q, rounding=ROUND_HALF_UP)

    reasons: list[str] = []
    if previously_latched:
        reasons.append("Loss latch already tripped earlier in session (monotone reduce-only).")
    if intraday_loss_pct >= cfg.max_intraday_loss_pct:
        reasons.append(
            f"Intraday loss {intraday_loss_pct:.2%} >= limit {cfg.max_intraday_loss_pct:.2%}."
        )
    if hwm_dd_pct >= cfg.max_hwm_drawdown_pct:
        reasons.append(f"HWM drawdown {hwm_dd_pct:.2%} >= limit {cfg.max_hwm_drawdown_pct:.2%}.")

    return DailyLossLatchState(
        latched_reduce_only=len(reasons) > 0,
        intraday_loss_pct=intraday_loss_pct,
        hwm_drawdown_pct=hwm_dd_pct,
        reasons=tuple(reasons),
    )


def loss_latch_verdict(*, state: DailyLossLatchState, purpose: IntentPurpose) -> GateVerdict:
    """Translate latch state into Class A verdict while preserving Reduce-Only Exit Immunity."""
    if not state.latched_reduce_only:
        return GateVerdict(
            gate_name="daily_loss_latch",
            gate_class=GateClass.A,
            outcome=GateOutcome.PASS,
            reason="Intraday and HWM drawdowns within limits.",
        )
    if purpose.is_risk_reducing:
        return GateVerdict(
            gate_name="daily_loss_latch",
            gate_class=GateClass.A,
            outcome=GateOutcome.PASS,
            reason="Loss latch active, but verified risk-reducing exit is permitted.",
        )
    return GateVerdict(
        gate_name="daily_loss_latch",
        gate_class=GateClass.A,
        outcome=GateOutcome.BLOCK,
        reason="Loss latch active (REDUCE_ONLY): " + "; ".join(state.reasons),
    )


class AllocationStatus(StrEnum):
    ALLOCATED = "ALLOCATED"
    REJECTED_BELOW_CASH_HURDLE = "REJECTED_BELOW_CASH_HURDLE"
    REJECTED_BUDGET_EXHAUSTED = "REJECTED_BUDGET_EXHAUSTED"
    REJECTED_UNDERLYING_CAP = "REJECTED_UNDERLYING_CAP"


class AllocationCandidate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str = Field(min_length=1)
    underlying: str = Field(min_length=1)
    strategy_family: str = Field(min_length=1)
    factor_group: str = Field(min_length=1)
    expected_net_edge_dollars: Decimal
    friction_cost_dollars: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    required_risk_dollars: Decimal = Field(gt=Decimal("0"))


class AllocatorConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    total_risk_budget_dollars: Decimal = Field(gt=Decimal("0"))
    reserved_exit_headroom_dollars: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    max_per_underlying_dollars: Decimal = Field(gt=Decimal("0"))
    correlation_penalty_per_overlap: Decimal = Field(default=Decimal("0.25"), ge=Decimal("0"))
    min_risk_adjusted_score: Decimal = Field(default=Decimal("0.05"), ge=Decimal("0"))


class AllocationDecision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    underlying: str
    factor_group: str
    status: AllocationStatus
    allocated_risk_dollars: Decimal = Field(ge=Decimal("0"))
    effective_score: Decimal
    overlap_count_at_selection: int = Field(ge=0)
    reason: str


class AllocationPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    deployable_budget_dollars: Decimal
    allocated_total_dollars: Decimal
    retained_cash_dollars: Decimal
    decisions: tuple[AllocationDecision, ...]


class CapitalAllocator:
    """Order-invariant allocator reserving exit headroom and applying factor correlation penalty."""

    def __init__(self, config: AllocatorConfig) -> None:
        self._config = config

    def allocate(
        self,
        *,
        candidates: Sequence[AllocationCandidate],
        existing_underlying_risk: Mapping[str, Decimal] | None = None,
        existing_factor_counts: Mapping[str, int] | None = None,
    ) -> AllocationPlan:
        deployable = max(
            Decimal("0"),
            self._config.total_risk_budget_dollars - self._config.reserved_exit_headroom_dollars,
        )
        remaining_budget = deployable
        used_by_underlying: dict[str, Decimal] = dict(existing_underlying_risk or {})
        factor_counts: dict[str, int] = dict(existing_factor_counts or {})

        # Canonicalize pool upfront so input permutation can NEVER alter selection order.
        pool: list[AllocationCandidate] = sorted(
            candidates,
            key=lambda c: (
                -c.expected_net_edge_dollars,
                c.required_risk_dollars,
                c.underlying,
                c.strategy_family,
                c.candidate_id,
            ),
        )
        decisions: list[AllocationDecision] = []

        while pool:
            best_idx: int | None = None
            best_key: tuple[Decimal, Decimal, str, str, str] | None = None
            best_score = Decimal("-999999")
            best_overlap = 0

            # Re-score all remaining candidates against current factor overlaps.
            for idx, cand in enumerate(pool):
                overlap = factor_counts.get(cand.factor_group, 0)
                net_after_friction = cand.expected_net_edge_dollars - cand.friction_cost_dollars
                raw_score = net_after_friction / cand.required_risk_dollars
                penalty_denom = (
                    Decimal("1") + Decimal(overlap) * self._config.correlation_penalty_per_overlap
                )
                eff_score = (raw_score / penalty_denom).quantize(_SCORE_Q, rounding=ROUND_HALF_UP)
                rank_key = (
                    eff_score,
                    net_after_friction,
                    # Invert lexicographic ties via deterministic comparison handled below:
                    cand.underlying,
                    cand.strategy_family,
                    cand.candidate_id,
                )
                if best_idx is None:
                    best_idx, best_key, best_score, best_overlap = idx, rank_key, eff_score, overlap
                else:
                    assert best_key is not None
                    if (
                        eff_score > best_key[0]
                        or (eff_score == best_key[0] and net_after_friction > best_key[1])
                        or (
                            eff_score == best_key[0]
                            and net_after_friction == best_key[1]
                            and rank_key[2:] < best_key[2:]
                        )
                    ):
                        best_idx, best_key, best_score, best_overlap = (
                            idx,
                            rank_key,
                            eff_score,
                            overlap,
                        )

            assert best_idx is not None
            chosen = pool.pop(best_idx)

            if best_score < self._config.min_risk_adjusted_score:
                decisions.append(
                    AllocationDecision(
                        candidate_id=chosen.candidate_id,
                        underlying=chosen.underlying,
                        factor_group=chosen.factor_group,
                        status=AllocationStatus.REJECTED_BELOW_CASH_HURDLE,
                        allocated_risk_dollars=Decimal("0.00"),
                        effective_score=best_score,
                        overlap_count_at_selection=best_overlap,
                        reason=(
                            f"Penalized score {best_score} below cash hurdle "
                            f"{self._config.min_risk_adjusted_score}; keeping cash."
                        ),
                    )
                )
                continue

            cur_u = used_by_underlying.get(chosen.underlying, Decimal("0"))
            if cur_u + chosen.required_risk_dollars > self._config.max_per_underlying_dollars:
                decisions.append(
                    AllocationDecision(
                        candidate_id=chosen.candidate_id,
                        underlying=chosen.underlying,
                        factor_group=chosen.factor_group,
                        status=AllocationStatus.REJECTED_UNDERLYING_CAP,
                        allocated_risk_dollars=Decimal("0.00"),
                        effective_score=best_score,
                        overlap_count_at_selection=best_overlap,
                        reason=(
                            f"Projected {chosen.underlying} risk "
                            f"{cur_u + chosen.required_risk_dollars} exceeds cap "
                            f"{self._config.max_per_underlying_dollars}."
                        ),
                    )
                )
                continue

            if chosen.required_risk_dollars > remaining_budget:
                decisions.append(
                    AllocationDecision(
                        candidate_id=chosen.candidate_id,
                        underlying=chosen.underlying,
                        factor_group=chosen.factor_group,
                        status=AllocationStatus.REJECTED_BUDGET_EXHAUSTED,
                        allocated_risk_dollars=Decimal("0.00"),
                        effective_score=best_score,
                        overlap_count_at_selection=best_overlap,
                        reason=(
                            f"Required risk {chosen.required_risk_dollars} exceeds remaining "
                            f"deployable budget {remaining_budget}."
                        ),
                    )
                )
                continue

            remaining_budget -= chosen.required_risk_dollars
            used_by_underlying[chosen.underlying] = cur_u + chosen.required_risk_dollars
            factor_counts[chosen.factor_group] = best_overlap + 1
            decisions.append(
                AllocationDecision(
                    candidate_id=chosen.candidate_id,
                    underlying=chosen.underlying,
                    factor_group=chosen.factor_group,
                    status=AllocationStatus.ALLOCATED,
                    allocated_risk_dollars=chosen.required_risk_dollars.quantize(
                        _PENNY, rounding=ROUND_HALF_UP
                    ),
                    effective_score=best_score,
                    overlap_count_at_selection=best_overlap,
                    reason=(
                        f"Allocated {chosen.required_risk_dollars} (score={best_score}, "
                        f"factor_overlap={best_overlap})."
                    ),
                )
            )

        allocated_total = (deployable - remaining_budget).quantize(_PENNY, rounding=ROUND_HALF_UP)
        return AllocationPlan(
            deployable_budget_dollars=deployable.quantize(_PENNY, rounding=ROUND_HALF_UP),
            allocated_total_dollars=allocated_total,
            retained_cash_dollars=remaining_budget.quantize(_PENNY, rounding=ROUND_HALF_UP),
            decisions=tuple(decisions),
        )
