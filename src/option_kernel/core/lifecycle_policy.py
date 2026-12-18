"""Full position lifecycle: whole-structure natural valuation, triple-barrier w/ explicit basis,
session invalidation cooldown, honest roll accounting, and single-executor ExitArbiter.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, time, timedelta
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Protocol, TypeVar
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.lifecycle import PositionGroup, PositionGroupStatus
from option_kernel.core.types import Measured, Position, Quote

_PENNY = Decimal("0.01")
_RATIO_Q = Decimal("0.0001")
_ET = ZoneInfo("America/New_York")
REGULAR_CLOSE_ET = time(16, 0)
DEFAULT_MIN_INVALIDATION_REST = timedelta(minutes=30)


class ValuationMode(StrEnum):
    WHOLE_STRUCTURE_NATURAL = "WHOLE_STRUCTURE_NATURAL"
    RESIDUAL_BROKEN_LEG = "RESIDUAL_BROKEN_LEG"
    CLOSED_FLAT = "CLOSED_FLAT"


class GroupValuationReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    group_id: str
    status: PositionGroupStatus
    valuation_mode: ValuationMode
    entry_cost_dollars: Decimal
    natural_liquidation_value_dollars: Measured[Decimal]
    unrealized_pnl_dollars: Measured[Decimal]
    missing_quote_symbols: tuple[str, ...] = ()


def value_position_group(
    *,
    group: PositionGroup,
    live_positions: Sequence[Position],
    quotes: Mapping[str, Quote],
) -> GroupValuationReport:
    """Conservatively value a multi-leg group using natural exit prices (bid to sell, ask to buy).

    Intact spreads are valued as one atomic unit; broken-leg groups flag `RESIDUAL_BROKEN_LEG`.
    """
    relevant = [p for p in live_positions if p.contract.symbol in group.expected_leg_ratios]
    if group.status == PositionGroupStatus.CLOSED or not relevant:
        return GroupValuationReport(
            group_id=group.group_id,
            status=group.status,
            valuation_mode=ValuationMode.CLOSED_FLAT,
            entry_cost_dollars=Decimal("0.00"),
            natural_liquidation_value_dollars=Measured.known(Decimal("0.00")),
            unrealized_pnl_dollars=Measured.known(Decimal("0.00")),
        )

    mode = (
        ValuationMode.WHOLE_STRUCTURE_NATURAL
        if group.status in {PositionGroupStatus.INTACT, PositionGroupStatus.CLOSING}
        else ValuationMode.RESIDUAL_BROKEN_LEG
    )

    entry_cost = Decimal("0")
    nat_liq = Decimal("0")
    missing_syms: list[str] = []

    for pos in relevant:
        mult_qty = Decimal(pos.quantity) * Decimal(pos.contract.multiplier)
        entry_cost += pos.avg_cost * mult_qty
        q = quotes.get(pos.contract.symbol)
        if q is None:
            missing_syms.append(pos.contract.symbol)
            continue
        # Long position sells at bid; short position buys back at ask.
        exit_px = q.bid if pos.quantity > 0 else q.ask
        nat_liq += exit_px * mult_qty

    entry_d = entry_cost.quantize(_PENNY, rounding=ROUND_HALF_UP)
    if missing_syms:
        reason = "missing_quotes:" + ",".join(sorted(missing_syms))
        return GroupValuationReport(
            group_id=group.group_id,
            status=group.status,
            valuation_mode=mode,
            entry_cost_dollars=entry_d,
            natural_liquidation_value_dollars=Measured[Decimal].unknown(reason),
            unrealized_pnl_dollars=Measured[Decimal].unknown(reason),
            missing_quote_symbols=tuple(sorted(missing_syms)),
        )

    nat_d = nat_liq.quantize(_PENNY, rounding=ROUND_HALF_UP)
    pnl_d = (nat_d - entry_d).quantize(_PENNY, rounding=ROUND_HALF_UP)
    return GroupValuationReport(
        group_id=group.group_id,
        status=group.status,
        valuation_mode=mode,
        entry_cost_dollars=entry_d,
        natural_liquidation_value_dollars=Measured.known(nat_d),
        unrealized_pnl_dollars=Measured.known(pnl_d),
    )


class BarrierBasis(StrEnum):
    """Explicit denominator for take-profit / stop-loss thresholds (never ambiguous)."""

    ENTRY_NOTIONAL = "ENTRY_NOTIONAL"
    RATIO_OF_MAX_PROFIT = "RATIO_OF_MAX_PROFIT"
    RATIO_OF_CREDIT_RECEIVED = "RATIO_OF_CREDIT_RECEIVED"
    MULTIPLE_OF_CREDIT = "MULTIPLE_OF_CREDIT"
    RATIO_OF_DEFINED_MAX_LOSS = "RATIO_OF_DEFINED_MAX_LOSS"


class BarrierTriggerKind(StrEnum):
    NONE = "NONE"
    TAKE_PROFIT = "TAKE_PROFIT"
    STOP_LOSS = "STOP_LOSS"
    TIME_STOP = "TIME_STOP"
    UNKNOWN_UNVALUED = "UNKNOWN_UNVALUED"


class PositionBarrierSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    take_profit_basis: BarrierBasis
    take_profit_threshold: Decimal = Field(gt=Decimal("0"))
    stop_loss_basis: BarrierBasis
    stop_loss_threshold: Decimal = Field(gt=Decimal("0"))
    max_hold_hours: Decimal = Field(gt=Decimal("0"))


class TripleBarrierEvaluation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    group_id: str
    triggered: bool
    trigger_kind: BarrierTriggerKind
    elapsed_hold_hours: Decimal
    take_profit_ratio: Measured[Decimal]
    stop_loss_ratio: Measured[Decimal]
    reason: str


def _resolve_denominator(
    *,
    basis: BarrierBasis,
    entry_notional: Decimal,
    max_profit: Decimal | None,
    credit_received: Decimal | None,
    defined_max_loss: Decimal | None,
) -> Decimal | None:
    if basis == BarrierBasis.ENTRY_NOTIONAL:
        return abs(entry_notional) if abs(entry_notional) > Decimal("0") else None
    if basis == BarrierBasis.RATIO_OF_MAX_PROFIT:
        return max_profit if max_profit is not None and max_profit > Decimal("0") else None
    if basis in {BarrierBasis.RATIO_OF_CREDIT_RECEIVED, BarrierBasis.MULTIPLE_OF_CREDIT}:
        return (
            credit_received
            if credit_received is not None and credit_received > Decimal("0")
            else None
        )
    if basis == BarrierBasis.RATIO_OF_DEFINED_MAX_LOSS:
        return (
            defined_max_loss
            if defined_max_loss is not None and defined_max_loss > Decimal("0")
            else None
        )
    return None


def evaluate_triple_barrier(
    *,
    group: PositionGroup,
    valuation: GroupValuationReport,
    spec: PositionBarrierSpec,
    now: datetime,
    max_profit_dollars: Decimal | None = None,
    credit_received_dollars: Decimal | None = None,
    defined_max_loss_dollars: Decimal | None = None,
) -> TripleBarrierEvaluation:
    """Evaluate profit, stop-loss, and immutable-clock time barriers simultaneously.

    Holding duration is measured strictly from `group.lineage.opened_at` — never reset by review
    heartbeats or polling frequency.
    """
    elapsed_hours = Decimal(
        str(max(0.0, (now - group.lineage.opened_at).total_seconds() / 3600.0))
    ).quantize(_PENNY, rounding=ROUND_HALF_UP)

    if (
        not valuation.unrealized_pnl_dollars.is_known
        or valuation.unrealized_pnl_dollars.value is None
    ):
        # Even when valuation is unknown, hard time stop still fires!
        if elapsed_hours >= spec.max_hold_hours:
            return TripleBarrierEvaluation(
                group_id=group.group_id,
                triggered=True,
                trigger_kind=BarrierTriggerKind.TIME_STOP,
                elapsed_hold_hours=elapsed_hours,
                take_profit_ratio=Measured[Decimal].unknown("valuation_unknown"),
                stop_loss_ratio=Measured[Decimal].unknown("valuation_unknown"),
                reason=(
                    f"Time stop triggered ({elapsed_hours}h >= {spec.max_hold_hours}h) while "
                    "valuation unknown."
                ),
            )
        return TripleBarrierEvaluation(
            group_id=group.group_id,
            triggered=False,
            trigger_kind=BarrierTriggerKind.UNKNOWN_UNVALUED,
            elapsed_hold_hours=elapsed_hours,
            take_profit_ratio=Measured[Decimal].unknown("valuation_unknown"),
            stop_loss_ratio=Measured[Decimal].unknown("valuation_unknown"),
            reason=(
                f"Cannot evaluate profit/stop barriers: "
                f"{valuation.unrealized_pnl_dollars.unknown_reason}."
            ),
        )

    pnl = valuation.unrealized_pnl_dollars.value
    tp_denom = _resolve_denominator(
        basis=spec.take_profit_basis,
        entry_notional=valuation.entry_cost_dollars,
        max_profit=max_profit_dollars,
        credit_received=credit_received_dollars,
        defined_max_loss=defined_max_loss_dollars,
    )
    sl_denom = _resolve_denominator(
        basis=spec.stop_loss_basis,
        entry_notional=valuation.entry_cost_dollars,
        max_profit=max_profit_dollars,
        credit_received=credit_received_dollars,
        defined_max_loss=defined_max_loss_dollars,
    )

    tp_ratio: Measured[Decimal] = (
        Measured.known((pnl / tp_denom).quantize(_RATIO_Q, rounding=ROUND_HALF_UP))
        if tp_denom is not None
        else Measured[Decimal].unknown(f"missing_basis:{spec.take_profit_basis.value}")
    )
    sl_ratio: Measured[Decimal] = (
        Measured.known(((-pnl) / sl_denom).quantize(_RATIO_Q, rounding=ROUND_HALF_UP))
        if sl_denom is not None
        else Measured[Decimal].unknown(f"missing_basis:{spec.stop_loss_basis.value}")
    )

    # Precedence inside triple-barrier: STOP_LOSS > TIME_STOP > TAKE_PROFIT.
    if (
        sl_ratio.is_known
        and sl_ratio.value is not None
        and sl_ratio.value >= spec.stop_loss_threshold
    ):
        return TripleBarrierEvaluation(
            group_id=group.group_id,
            triggered=True,
            trigger_kind=BarrierTriggerKind.STOP_LOSS,
            elapsed_hold_hours=elapsed_hours,
            take_profit_ratio=tp_ratio,
            stop_loss_ratio=sl_ratio,
            reason=(
                f"Stop-loss triggered: {sl_ratio.value} >= {spec.stop_loss_threshold} "
                f"({spec.stop_loss_basis.value})."
            ),
        )

    if elapsed_hours >= spec.max_hold_hours:
        return TripleBarrierEvaluation(
            group_id=group.group_id,
            triggered=True,
            trigger_kind=BarrierTriggerKind.TIME_STOP,
            elapsed_hold_hours=elapsed_hours,
            take_profit_ratio=tp_ratio,
            stop_loss_ratio=sl_ratio,
            reason=f"Time stop triggered: {elapsed_hours}h >= {spec.max_hold_hours}h.",
        )

    if (
        tp_ratio.is_known
        and tp_ratio.value is not None
        and tp_ratio.value >= spec.take_profit_threshold
    ):
        return TripleBarrierEvaluation(
            group_id=group.group_id,
            triggered=True,
            trigger_kind=BarrierTriggerKind.TAKE_PROFIT,
            elapsed_hold_hours=elapsed_hours,
            take_profit_ratio=tp_ratio,
            stop_loss_ratio=sl_ratio,
            reason=(
                f"Take-profit triggered: {tp_ratio.value} >= {spec.take_profit_threshold} "
                f"({spec.take_profit_basis.value})."
            ),
        )

    return TripleBarrierEvaluation(
        group_id=group.group_id,
        triggered=False,
        trigger_kind=BarrierTriggerKind.NONE,
        elapsed_hold_hours=elapsed_hours,
        take_profit_ratio=tp_ratio,
        stop_loss_ratio=sl_ratio,
        reason="Within all profit, stop-loss, and time barriers.",
    )


def invalidation_cooldown_until(
    invalidated_at: datetime,
    *,
    min_rest: timedelta = DEFAULT_MIN_INVALIDATION_REST,
) -> datetime:
    """Return earliest time a symbol invalidated at `invalidated_at` may be re-entered.

    Rests until the regular US market close (16:00 ET) or `min_rest`, preventing intraday
    flip-flop churn on an invalidated thesis.
    """
    session_close_et = datetime.combine(
        invalidated_at.astimezone(_ET).date(),
        REGULAR_CLOSE_ET,
        tzinfo=_ET,
    )
    return max(session_close_et, invalidated_at + min_rest)


class RollEvaluationResult(BaseModel):
    """Honest roll accounting separating closed-group realized PnL from new-group thesis edge."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    approved: bool
    realized_old_pnl_dollars: Decimal
    round_trip_cost_dollars: Decimal
    new_expected_net_edge_dollars: Decimal
    net_incremental_advantage_dollars: Decimal
    reason: str


def evaluate_roll_transition(
    *,
    realized_old_pnl_dollars: Decimal,
    close_old_cost_dollars: Decimal,
    open_new_cost_dollars: Decimal,
    new_expected_gross_edge_dollars: Decimal,
) -> RollEvaluationResult:
    """Evaluate a position roll honestly without hiding old losses inside the new trade."""
    round_trip_cost = (close_old_cost_dollars + open_new_cost_dollars).quantize(
        _PENNY, rounding=ROUND_HALF_UP
    )
    new_net = (new_expected_gross_edge_dollars - round_trip_cost).quantize(
        _PENNY, rounding=ROUND_HALF_UP
    )
    approved = new_net > Decimal("0")
    return RollEvaluationResult(
        approved=approved,
        realized_old_pnl_dollars=realized_old_pnl_dollars.quantize(_PENNY, rounding=ROUND_HALF_UP),
        round_trip_cost_dollars=round_trip_cost,
        new_expected_net_edge_dollars=new_net,
        net_incremental_advantage_dollars=new_net,
        reason=(
            f"Roll approved: new net edge ${new_net} clears round-trip cost ${round_trip_cost} "
            f"(old realized PnL ${realized_old_pnl_dollars:.2f} booked separately)."
            if approved
            else f"Roll rejected: expected gross edge ${new_expected_gross_edge_dollars} fails "
            f"to cover round-trip cost ${round_trip_cost}."
        ),
    )


class ExitSignalKind(StrEnum):
    """Ordered strictly by Survive -> Consistent -> Profit precedence."""

    BROKEN_LEG_UNCOVERED_SHORT = "BROKEN_LEG_UNCOVERED_SHORT"
    EXPIRATION_PIN_OR_ASSIGNMENT_CASCADE = "EXPIRATION_PIN_OR_ASSIGNMENT_CASCADE"
    ACCOUNT_HARD_DRAWDOWN_FLATTEN = "ACCOUNT_HARD_DRAWDOWN_FLATTEN"
    POSITION_HARD_STOP_LOSS = "POSITION_HARD_STOP_LOSS"
    THESIS_INVALIDATED_OR_TIME_STOP = "THESIS_INVALIDATED_OR_TIME_STOP"
    PROFIT_TARGET_OR_TRAILING_STOP = "PROFIT_TARGET_OR_TRAILING_STOP"


class ExitAction(StrEnum):
    HOLD = "HOLD"
    REDUCE = "REDUCE"
    EXIT = "EXIT"


_SIGNAL_PRIORITY: dict[ExitSignalKind, int] = {
    ExitSignalKind.BROKEN_LEG_UNCOVERED_SHORT: 0,
    ExitSignalKind.EXPIRATION_PIN_OR_ASSIGNMENT_CASCADE: 1,
    ExitSignalKind.ACCOUNT_HARD_DRAWDOWN_FLATTEN: 2,
    ExitSignalKind.POSITION_HARD_STOP_LOSS: 3,
    ExitSignalKind.THESIS_INVALIDATED_OR_TIME_STOP: 4,
    ExitSignalKind.PROFIT_TARGET_OR_TRAILING_STOP: 5,
}
_ACTION_PRIORITY: dict[ExitAction, int] = {
    ExitAction.EXIT: 0,
    ExitAction.REDUCE: 1,
    ExitAction.HOLD: 2,
}


class ExitPolicyAction(StrEnum):
    NO_ACTION = "no_action"
    REDUCE = "reduce"
    EXIT = "exit"


class ExitPolicySeverity(StrEnum):
    INFO = "info"
    WARN = "warn"
    CRITICAL = "critical"


class ExitPolicyVote(Protocol):
    """Advisory template decision, separate from an executable monitor signal."""

    @property
    def triggered(self) -> bool: ...

    @property
    def severity(self) -> ExitPolicySeverity: ...

    @property
    def action(self) -> ExitPolicyAction: ...


_Vote = TypeVar("_Vote", bound=ExitPolicyVote)
_SEVERITY_ORDER = {
    ExitPolicySeverity.CRITICAL: 2,
    ExitPolicySeverity.WARN: 1,
    ExitPolicySeverity.INFO: 0,
}
_POLICY_ACTION_ORDER = {
    ExitPolicyAction.EXIT: _ACTION_PRIORITY[ExitAction.EXIT],
    ExitPolicyAction.REDUCE: _ACTION_PRIORITY[ExitAction.REDUCE],
    ExitPolicyAction.NO_ACTION: _ACTION_PRIORITY[ExitAction.HOLD],
}


def arbitrate_exit_policy(
    decisions: Iterable[_Vote], *, kind_priority: Callable[[_Vote], int]
) -> tuple[_Vote | None, tuple[_Vote, ...]]:
    """Select by severity, then action, then caller-defined template order.

    Preserve stable template order for the audit snapshot and identical ties.
    This does not dispatch orders or override the forced-exit arbiter.
    """
    triggered = tuple(sorted((d for d in decisions if d.triggered), key=kind_priority))
    winner = max(
        triggered,
        key=lambda d: (_SEVERITY_ORDER.get(d.severity, -1), -_POLICY_ACTION_ORDER.get(d.action, 3)),
        default=None,
    )
    return winner, triggered


class ExitSignal(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_monitor: str = Field(min_length=1)
    kind: ExitSignalKind
    action: ExitAction
    triggered: bool
    reason: str


class ExitArbitrationDecision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    group_id: str
    effective_action: ExitAction
    winning_signal: ExitSignal | None = None
    triggered_signals: tuple[ExitSignal, ...] = ()
    reason: str


class ExitArbiter:
    """Deterministic single-executor exit arbiter ranking independent monitor signals."""

    def arbitrate(self, *, group_id: str, signals: Sequence[ExitSignal]) -> ExitArbitrationDecision:
        triggered = [s for s in signals if s.triggered and s.action != ExitAction.HOLD]
        if not triggered:
            return ExitArbitrationDecision(
                group_id=group_id,
                effective_action=ExitAction.HOLD,
                winning_signal=None,
                triggered_signals=(),
                reason="No exit monitors triggered; continue holding.",
            )

        ordered = sorted(
            triggered,
            key=lambda s: (
                _ACTION_PRIORITY[s.action],
                _SIGNAL_PRIORITY[s.kind],
                s.source_monitor,
            ),
        )
        winner = ordered[0]
        return ExitArbitrationDecision(
            group_id=group_id,
            effective_action=winner.action,
            winning_signal=winner,
            triggered_signals=tuple(ordered),
            reason=(
                f"Winning exit monitor '{winner.source_monitor}' ({winner.kind.value} -> "
                f"{winner.action.value}): {winner.reason}"
            ),
        )
