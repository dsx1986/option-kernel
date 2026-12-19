"""Execution cost economics: implementation shortfall, break-even & option elasticity.

Combines three pure quantitative diagnostics (zero broker/DB/I/O dependencies):
- Perold-style implementation shortfall decomposition (delay, execution, opportunity,
  fees) with an explicit ULP-scaled residual proof (`decomposition_holds`).
- Break-even turnover, friction-adjusted defined-risk win rate, and net Sharpe
  cost-cliff curves under exponential signal decay.
- Option elasticity (`|delta| * spot / premium`) and book-level implied-move spread
  profiles to diagnose unit mismatches on premium-percentage thresholds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.hedging_bands import DEFAULT_CONTRACT_MULTIPLIER
from option_kernel.core.statistics import quantile
from option_kernel.core.tail_risk import THRESHOLD_SOURCE_DEFAULT

_RESIDUAL_ULP_TOLERANCE: Final[float] = 4.0
_TRADING_DAYS_PER_YEAR: Final[float] = 252.0


def _opt_float(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


class ShortfallSide(StrEnum):
    """Direction of the trading decision being measured."""

    BUY = "buy"
    SELL = "sell"


class ShortfallStatus(StrEnum):
    """Typed outcome — invalid orders never raise out of this layer."""

    OK = "ok"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_QUANTITY = "invalid_quantity"
    INVALID_PRICE = "invalid_price"
    OVERFILL = "overfill"


@dataclass(frozen=True, slots=True)
class ImplementationShortfall:
    """Total decision cost decomposed into delay, execution, opportunity, and fees.

    All components are in account currency and signed so positive means worse.
    """

    status: ShortfallStatus
    total: float
    delay_cost: float
    execution_cost: float
    opportunity_cost: float
    fee_cost: float
    residual: float
    filled_quantity: float
    decided_quantity: float

    @property
    def is_ok(self) -> bool:
        return self.status is ShortfallStatus.OK

    @property
    def unfilled_fraction(self) -> float:
        if self.decided_quantity <= 0.0:
            return 0.0
        return max(0.0, self.decided_quantity - self.filled_quantity) / self.decided_quantity

    @property
    def decomposition_holds(self) -> bool:
        if not self.is_ok:
            return False
        tolerance = _RESIDUAL_ULP_TOLERANCE * math.ulp(max(abs(self.total), 1.0))
        return abs(self.residual) <= tolerance

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "total": float(self.total),
            "delay_cost": float(self.delay_cost),
            "execution_cost": float(self.execution_cost),
            "opportunity_cost": float(self.opportunity_cost),
            "fee_cost": float(self.fee_cost),
            "residual": float(self.residual),
            "filled_quantity": float(self.filled_quantity),
            "decided_quantity": float(self.decided_quantity),
            "unfilled_fraction": float(self.unfilled_fraction),
            "decomposition_holds": bool(self.decomposition_holds),
        }


def _failed_shortfall(status: ShortfallStatus) -> ImplementationShortfall:
    return ImplementationShortfall(
        status=status,
        total=0.0,
        delay_cost=0.0,
        execution_cost=0.0,
        opportunity_cost=0.0,
        fee_cost=0.0,
        residual=0.0,
        filled_quantity=0.0,
        decided_quantity=0.0,
    )


def _validate_shortfall(
    *,
    decided_quantity: float,
    filled_quantity: float,
    decision_price: float,
    arrival_price: float,
    fill_price: float,
    unfilled_valuation_price: float,
    contract_multiplier: float,
    fees: float,
) -> ShortfallStatus | None:
    numbers = (
        decided_quantity,
        filled_quantity,
        decision_price,
        arrival_price,
        fill_price,
        unfilled_valuation_price,
        fees,
        contract_multiplier,
    )
    if any(not math.isfinite(float(value)) for value in numbers):
        return ShortfallStatus.NON_FINITE_INPUT
    if decided_quantity <= 0.0 or filled_quantity < 0.0 or contract_multiplier <= 0.0:
        return ShortfallStatus.INVALID_QUANTITY
    if filled_quantity > decided_quantity:
        return ShortfallStatus.OVERFILL
    if min(decision_price, arrival_price, unfilled_valuation_price) <= 0.0:
        return ShortfallStatus.INVALID_PRICE
    if filled_quantity > 0.0 and fill_price <= 0.0:
        return ShortfallStatus.INVALID_PRICE
    return None


def implementation_shortfall(
    *,
    side: ShortfallSide,
    decided_quantity: float,
    filled_quantity: float,
    decision_price: float,
    arrival_price: float,
    fill_price: float,
    unfilled_valuation_price: float,
    fees: float = 0.0,
    contract_multiplier: float = float(DEFAULT_CONTRACT_MULTIPLIER),
) -> ImplementationShortfall:
    """Decompose realized decision cost into delay, execution, opportunity, and fees."""
    invalid = _validate_shortfall(
        decided_quantity=decided_quantity,
        filled_quantity=filled_quantity,
        decision_price=decision_price,
        arrival_price=arrival_price,
        fill_price=fill_price,
        unfilled_valuation_price=unfilled_valuation_price,
        contract_multiplier=contract_multiplier,
        fees=fees,
    )
    if invalid is not None:
        return _failed_shortfall(invalid)

    sign = 1.0 if side is ShortfallSide.BUY else -1.0
    unfilled = decided_quantity - filled_quantity
    scale = contract_multiplier

    delay = filled_quantity * (arrival_price - decision_price) * sign * scale + 0.0
    execution = filled_quantity * (fill_price - arrival_price) * sign * scale + 0.0
    opportunity = unfilled * (unfilled_valuation_price - decision_price) * sign * scale + 0.0
    total = filled_quantity * (fill_price - decision_price) * sign * scale + opportunity + fees
    residual = total - (delay + execution + opportunity + fees)
    return ImplementationShortfall(
        status=ShortfallStatus.OK,
        total=total,
        delay_cost=delay,
        execution_cost=execution,
        opportunity_cost=opportunity,
        fee_cost=float(fees),
        residual=residual,
        filled_quantity=float(filled_quantity),
        decided_quantity=float(decided_quantity),
    )


class BreakEvenStatus(StrEnum):
    """Typed outcome for break-even turnover, win-rate, and cost-cliff curves."""

    OK = "ok"
    NON_FINITE_INPUT = "non_finite_input"
    NON_POSITIVE_COST = "non_positive_cost"
    NON_POSITIVE_TURNOVER = "non_positive_turnover"
    NON_POSITIVE_VOLATILITY = "non_positive_volatility"
    TARGET_EXCEEDS_GROSS = "target_exceeds_gross"
    UNREACHABLE_WIN_RATE = "unreachable_win_rate"
    INVALID_STRUCTURE = "invalid_structure"


@dataclass(frozen=True, slots=True)
class BreakEvenTurnoverResult:
    """Turnover ceiling implied by a target net Sharpe ratio."""

    status: BreakEvenStatus
    annual_turnover: float | None
    daily_turnover: float | None
    cost_budget_fraction: float | None
    gross_sharpe: float
    target_net_sharpe: float
    threshold_source: str

    @property
    def is_ok(self) -> bool:
        return self.status is BreakEvenStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "annual_turnover": self.annual_turnover,
            "daily_turnover": self.daily_turnover,
            "cost_budget_fraction": self.cost_budget_fraction,
            "gross_sharpe": float(self.gross_sharpe),
            "target_net_sharpe": float(self.target_net_sharpe),
            "threshold_source": self.threshold_source,
        }


@dataclass(frozen=True, slots=True)
class BreakEvenWinRateResult:
    """Required hit rate for a defined-risk structure after round-trip friction."""

    status: BreakEvenStatus
    win_rate: float | None
    frictionless_win_rate: float | None
    friction_penalty: float | None
    credit: float
    max_loss: float
    round_trip_dollars: float
    threshold_source: str

    @property
    def is_ok(self) -> bool:
        return self.status is BreakEvenStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "win_rate": self.win_rate,
            "frictionless_win_rate": self.frictionless_win_rate,
            "friction_penalty": self.friction_penalty,
            "credit": float(self.credit),
            "max_loss": float(self.max_loss),
            "round_trip_dollars": float(self.round_trip_dollars),
            "threshold_source": self.threshold_source,
        }


@dataclass(frozen=True, slots=True)
class CostCliffPoint:
    """Net performance metrics at one annual trading cadence."""

    trades_per_year: float
    holding_days: float
    decay_factor: float
    effective_gross_sharpe: float
    gross_return: float
    cost: float
    net_return: float
    net_sharpe: float

    def to_payload(self) -> dict[str, object]:
        return {
            "trades_per_year": float(self.trades_per_year),
            "holding_days": float(self.holding_days),
            "decay_factor": float(self.decay_factor),
            "effective_gross_sharpe": float(self.effective_gross_sharpe),
            "gross_return": float(self.gross_return),
            "cost": float(self.cost),
            "net_return": float(self.net_return),
            "net_sharpe": float(self.net_sharpe),
        }


@dataclass(frozen=True, slots=True)
class CostCliffResult:
    """Net Sharpe curve across cadences, reporting peak and post-peak cliff."""

    status: BreakEvenStatus
    points: tuple[CostCliffPoint, ...]
    peak_trades_per_year: float | None
    peak_net_sharpe: float | None
    cliff_trades_per_year: float | None
    target_net_sharpe: float
    threshold_source: str

    @property
    def is_ok(self) -> bool:
        return self.status is BreakEvenStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "points": [point.to_payload() for point in self.points],
            "peak_trades_per_year": self.peak_trades_per_year,
            "peak_net_sharpe": self.peak_net_sharpe,
            "cliff_trades_per_year": self.cliff_trades_per_year,
            "target_net_sharpe": float(self.target_net_sharpe),
            "threshold_source": self.threshold_source,
        }


def _turnover_failed(
    status: BreakEvenStatus,
    gross_sharpe: float,
    target_net_sharpe: float,
    threshold_source: str,
) -> BreakEvenTurnoverResult:
    return BreakEvenTurnoverResult(
        status=status,
        annual_turnover=None,
        daily_turnover=None,
        cost_budget_fraction=None,
        gross_sharpe=gross_sharpe if math.isfinite(gross_sharpe) else 0.0,
        target_net_sharpe=target_net_sharpe if math.isfinite(target_net_sharpe) else 0.0,
        threshold_source=threshold_source,
    )


def _win_rate_failed(
    status: BreakEvenStatus,
    credit: float,
    max_loss: float,
    round_trip_dollars: float,
    threshold_source: str,
) -> BreakEvenWinRateResult:
    return BreakEvenWinRateResult(
        status=status,
        win_rate=None,
        frictionless_win_rate=None,
        friction_penalty=None,
        credit=credit if math.isfinite(credit) else 0.0,
        max_loss=max_loss if math.isfinite(max_loss) else 0.0,
        round_trip_dollars=round_trip_dollars if math.isfinite(round_trip_dollars) else 0.0,
        threshold_source=threshold_source,
    )


def _cliff_failed(
    status: BreakEvenStatus,
    target_net_sharpe: float,
    threshold_source: str,
) -> CostCliffResult:
    return CostCliffResult(
        status=status,
        points=(),
        peak_trades_per_year=None,
        peak_net_sharpe=None,
        cliff_trades_per_year=None,
        target_net_sharpe=target_net_sharpe if math.isfinite(target_net_sharpe) else 0.0,
        threshold_source=threshold_source,
    )


def break_even_turnover(
    *,
    gross_sharpe: float,
    target_net_sharpe: float,
    annual_volatility: float,
    round_trip_fraction: float,
    trading_days: float = _TRADING_DAYS_PER_YEAR,
    threshold_source: str = THRESHOLD_SOURCE_DEFAULT,
) -> BreakEvenTurnoverResult:
    """Return maximum annual/daily turnover preserving ``target_net_sharpe``."""
    inputs = (
        gross_sharpe,
        target_net_sharpe,
        annual_volatility,
        round_trip_fraction,
        trading_days,
    )
    if any(not math.isfinite(value) for value in inputs):
        return _turnover_failed(
            BreakEvenStatus.NON_FINITE_INPUT,
            gross_sharpe,
            target_net_sharpe,
            threshold_source,
        )
    if annual_volatility <= 0.0 or trading_days <= 0.0:
        return _turnover_failed(
            BreakEvenStatus.NON_POSITIVE_VOLATILITY,
            gross_sharpe,
            target_net_sharpe,
            threshold_source,
        )
    if round_trip_fraction <= 0.0:
        return _turnover_failed(
            BreakEvenStatus.NON_POSITIVE_COST,
            gross_sharpe,
            target_net_sharpe,
            threshold_source,
        )
    if target_net_sharpe > gross_sharpe:
        return _turnover_failed(
            BreakEvenStatus.TARGET_EXCEEDS_GROSS,
            gross_sharpe,
            target_net_sharpe,
            threshold_source,
        )

    budget = (gross_sharpe - target_net_sharpe) * annual_volatility
    annual = budget / round_trip_fraction
    return BreakEvenTurnoverResult(
        status=BreakEvenStatus.OK,
        annual_turnover=annual,
        daily_turnover=annual / trading_days,
        cost_budget_fraction=budget,
        gross_sharpe=gross_sharpe,
        target_net_sharpe=target_net_sharpe,
        threshold_source=threshold_source,
    )


def break_even_win_rate(
    *,
    credit: float,
    max_loss: float,
    round_trip_dollars: float = 0.0,
    threshold_source: str = THRESHOLD_SOURCE_DEFAULT,
) -> BreakEvenWinRateResult:
    """Return required hit rate ``(max_loss + f) / (credit + max_loss)`` for zero EV."""
    inputs = (credit, max_loss, round_trip_dollars)
    if any(not math.isfinite(value) for value in inputs):
        return _win_rate_failed(
            BreakEvenStatus.NON_FINITE_INPUT,
            credit,
            max_loss,
            round_trip_dollars,
            threshold_source,
        )
    if credit <= 0.0 or max_loss <= 0.0 or round_trip_dollars < 0.0:
        return _win_rate_failed(
            BreakEvenStatus.INVALID_STRUCTURE,
            credit,
            max_loss,
            round_trip_dollars,
            threshold_source,
        )

    span = credit + max_loss
    frictionless = max_loss / span
    required = (max_loss + round_trip_dollars) / span
    if required >= 1.0:
        return _win_rate_failed(
            BreakEvenStatus.UNREACHABLE_WIN_RATE,
            credit,
            max_loss,
            round_trip_dollars,
            threshold_source,
        )
    return BreakEvenWinRateResult(
        status=BreakEvenStatus.OK,
        win_rate=required,
        frictionless_win_rate=frictionless,
        friction_penalty=required - frictionless,
        credit=credit,
        max_loss=max_loss,
        round_trip_dollars=round_trip_dollars,
        threshold_source=threshold_source,
    )


def cost_cliff_curve(
    *,
    gross_sharpe: float,
    annual_volatility: float,
    round_trip_fraction: float,
    cadences: list[float] | tuple[float, ...],
    signal_decay_per_day: float = 0.0,
    target_net_sharpe: float = 0.5,
    trading_days: float = _TRADING_DAYS_PER_YEAR,
    threshold_source: str = THRESHOLD_SOURCE_DEFAULT,
) -> CostCliffResult:
    """Evaluate net Sharpe across trading cadences balancing signal decay vs. cost."""
    inputs = (
        gross_sharpe,
        annual_volatility,
        round_trip_fraction,
        target_net_sharpe,
        signal_decay_per_day,
        trading_days,
    )
    if any(not math.isfinite(value) for value in inputs) or not cadences:
        return _cliff_failed(
            BreakEvenStatus.NON_FINITE_INPUT,
            target_net_sharpe,
            threshold_source,
        )
    if annual_volatility <= 0.0 or trading_days <= 0.0:
        return _cliff_failed(
            BreakEvenStatus.NON_POSITIVE_VOLATILITY,
            target_net_sharpe,
            threshold_source,
        )
    if signal_decay_per_day < 0.0 or round_trip_fraction < 0.0:
        return _cliff_failed(
            BreakEvenStatus.NON_FINITE_INPUT,
            target_net_sharpe,
            threshold_source,
        )

    points: list[CostCliffPoint] = []
    for cadence in sorted(cadences):
        if not math.isfinite(cadence) or cadence <= 0.0:
            return _cliff_failed(
                BreakEvenStatus.NON_POSITIVE_TURNOVER,
                target_net_sharpe,
                threshold_source,
            )
        holding_days = trading_days / cadence
        decay_factor = math.exp(-signal_decay_per_day * holding_days)
        effective = gross_sharpe * decay_factor
        gross_return = effective * annual_volatility
        cost = round_trip_fraction * cadence
        net_return = gross_return - cost
        points.append(
            CostCliffPoint(
                trades_per_year=cadence,
                holding_days=holding_days,
                decay_factor=decay_factor,
                effective_gross_sharpe=effective,
                gross_return=gross_return,
                cost=cost,
                net_return=net_return,
                net_sharpe=net_return / annual_volatility,
            )
        )

    peak_index = max(range(len(points)), key=lambda idx: points[idx].net_sharpe)
    peak = points[peak_index]
    cliff = next(
        (
            point.trades_per_year
            for point in points[peak_index + 1 :]
            if point.net_sharpe < target_net_sharpe
        ),
        None,
    )
    return CostCliffResult(
        status=BreakEvenStatus.OK,
        points=tuple(points),
        peak_trades_per_year=peak.trades_per_year,
        peak_net_sharpe=peak.net_sharpe,
        cliff_trades_per_year=cliff,
        target_net_sharpe=target_net_sharpe,
        threshold_source=threshold_source,
    )


class ElasticityStatus(StrEnum):
    """Typed outcome for option elasticity and book spread profiling."""

    OK = "ok"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_PREMIUM = "invalid_premium"
    INVALID_SPOT = "invalid_spot"
    ZERO_DELTA = "zero_delta"
    EMPTY_BOOK = "empty_book"


@dataclass(frozen=True, slots=True)
class OptionElasticity:
    """Percent premium change per percent underlying move (``|delta| * spot / premium``)."""

    status: ElasticityStatus
    value: float | None
    delta: float
    spot: float
    premium: float

    @property
    def is_ok(self) -> bool:
        return self.status is ElasticityStatus.OK

    def underlying_move_pct_for(self, premium_pct: float) -> float | None:
        if not self.is_ok or self.value is None or self.value <= 0.0:
            return None
        return premium_pct / self.value

    def premium_pct_for(self, underlying_move_pct: float) -> float | None:
        if not self.is_ok or self.value is None:
            return None
        return underlying_move_pct * self.value

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "value": None if self.value is None else float(self.value),
            "delta": float(self.delta),
            "spot": float(self.spot),
            "premium": float(self.premium),
        }


@dataclass(frozen=True, slots=True)
class ElasticityProfile:
    """Cross-contract elasticity spread diagnosing inconsistent premium-pct thresholds."""

    status: ElasticityStatus
    n_contracts: int
    min_elasticity: float | None
    median_elasticity: float | None
    max_elasticity: float | None
    min_label: str
    max_label: str

    @property
    def is_ok(self) -> bool:
        return self.status is ElasticityStatus.OK

    @property
    def implied_move_spread_ratio(self) -> float | None:
        if (
            not self.is_ok
            or self.min_elasticity is None
            or self.max_elasticity is None
            or self.min_elasticity <= 0.0
        ):
            return None
        return self.max_elasticity / self.min_elasticity

    @property
    def extremes_share_a_label_prefix(self) -> bool:
        left = self.min_label.split(":", 1)[0]
        right = self.max_label.split(":", 1)[0]
        return bool(left) and left == right

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "n_contracts": int(self.n_contracts),
            "min_elasticity": _opt_float(self.min_elasticity),
            "median_elasticity": _opt_float(self.median_elasticity),
            "max_elasticity": _opt_float(self.max_elasticity),
            "min_label": self.min_label,
            "max_label": self.max_label,
            "implied_move_spread_ratio": _opt_float(self.implied_move_spread_ratio),
            "extremes_share_a_label_prefix": bool(self.extremes_share_a_label_prefix),
        }


def option_elasticity(*, delta: float, spot: float, premium: float) -> OptionElasticity:
    """Compute option elasticity ``|delta| * spot / premium`` with strict validation."""
    if any(not math.isfinite(float(value)) for value in (delta, spot, premium)):
        return OptionElasticity(
            status=ElasticityStatus.NON_FINITE_INPUT,
            value=None,
            delta=0.0,
            spot=0.0,
            premium=0.0,
        )
    if spot <= 0.0:
        return OptionElasticity(
            status=ElasticityStatus.INVALID_SPOT,
            value=None,
            delta=delta,
            spot=spot,
            premium=premium,
        )
    if premium <= 0.0:
        return OptionElasticity(
            status=ElasticityStatus.INVALID_PREMIUM,
            value=None,
            delta=delta,
            spot=spot,
            premium=premium,
        )
    if delta == 0.0:
        return OptionElasticity(
            status=ElasticityStatus.ZERO_DELTA,
            value=None,
            delta=delta,
            spot=spot,
            premium=premium,
        )
    return OptionElasticity(
        status=ElasticityStatus.OK,
        value=abs(delta) * spot / premium,
        delta=float(delta),
        spot=float(spot),
        premium=float(premium),
    )


def elasticity_profile(
    entries: Sequence[tuple[str, OptionElasticity]],
) -> ElasticityProfile:
    """Summarize elasticity spread across ``(label, OptionElasticity)`` pairs."""
    usable = [(label, item) for label, item in entries if item.is_ok and item.value is not None]
    if not usable:
        return ElasticityProfile(
            status=ElasticityStatus.EMPTY_BOOK,
            n_contracts=0,
            min_elasticity=None,
            median_elasticity=None,
            max_elasticity=None,
            min_label="",
            max_label="",
        )

    ordered = sorted(usable, key=lambda pair: pair[1].value or 0.0)
    values = [item.value or 0.0 for _, item in ordered]
    return ElasticityProfile(
        status=ElasticityStatus.OK,
        n_contracts=len(ordered),
        min_elasticity=values[0],
        median_elasticity=quantile(values, 0.5),
        max_elasticity=values[-1],
        min_label=ordered[0][0],
        max_label=ordered[-1][0],
    )


__all__ = [
    "BreakEvenStatus",
    "BreakEvenTurnoverResult",
    "BreakEvenWinRateResult",
    "CostCliffPoint",
    "CostCliffResult",
    "ElasticityProfile",
    "ElasticityStatus",
    "ImplementationShortfall",
    "OptionElasticity",
    "ShortfallSide",
    "ShortfallStatus",
    "break_even_turnover",
    "break_even_win_rate",
    "cost_cliff_curve",
    "elasticity_profile",
    "implementation_shortfall",
    "option_elasticity",
]
