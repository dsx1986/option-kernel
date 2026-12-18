"""Execution microstructure: hysteresis spread classification, liquidity envelope,
backward deadline scheduling, and CFA implementation shortfall attribution.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from math import isfinite
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.types import Measured, Quote

_BPS_FACTOR = Decimal("10000")
_PENNY = Decimal("0.01")
_RATIO_Q = Decimal("0.0001")


class SpreadState(StrEnum):
    TIGHT = "TIGHT"
    NORMAL = "NORMAL"
    WIDE = "WIDE"
    EXTREME = "EXTREME"
    ONE_SIDED = "ONE_SIDED"
    CROSSED_OR_LOCKED = "CROSSED_OR_LOCKED"
    STALE = "STALE"


class LiquidityRegimeDelta(StrEnum):
    NO_PRIOR_BASELINE = "NO_PRIOR_BASELINE"
    IMPROVED = "IMPROVED"
    STABLE = "STABLE"
    DETERIORATED = "DETERIORATED"


_STATE_RANK: dict[SpreadState, int] = {
    SpreadState.TIGHT: 0,
    SpreadState.NORMAL: 1,
    SpreadState.WIDE: 2,
    SpreadState.EXTREME: 3,
    SpreadState.ONE_SIDED: 4,
    SpreadState.CROSSED_OR_LOCKED: 5,
    SpreadState.STALE: 6,
}


class SpreadClassifierConfig(BaseModel):
    """Hysteresis enter/exit spread thresholds in basis points."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_quote_age_seconds: float = Field(default=15.0, gt=0.0)
    tight_exit_bps: Decimal = Decimal("50")  # upgrade TIGHT -> NORMAL above 50 bps
    normal_enter_bps: Decimal = Decimal("50")
    normal_exit_bps: Decimal = Decimal("150")
    wide_enter_bps: Decimal = Decimal("300")
    wide_exit_bps: Decimal = Decimal("200")
    extreme_enter_bps: Decimal = Decimal("1000")
    extreme_exit_bps: Decimal = Decimal("700")


class SpreadStateClassification(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    state: SpreadState
    raw_state: SpreadState
    regime_delta: LiquidityRegimeDelta
    spread_bps: Decimal | None = None
    midpoint: Decimal | None = None
    hysteresis_applied: bool = False
    reason: str


_Bps = TypeVar("_Bps", float, Decimal)


def classify_spread_bps(
    *,
    spread_bps: _Bps,
    previous_state: SpreadState | None,
    normal_enter_bps: _Bps,
    normal_exit_bps: _Bps,
    wide_enter_bps: _Bps,
    wide_exit_bps: _Bps,
    extreme_enter_bps: _Bps,
    extreme_exit_bps: _Bps,
) -> tuple[SpreadState, SpreadState]:
    """Return raw and effective tiers for a validated spread, without rounding.

    A transition to a less severe tier must clear the previous exit threshold
    strictly. Quote quality states carry no tier baseline.
    """
    if not isfinite(spread_bps) or spread_bps < 0:
        raise ValueError("Spread must be finite and nonnegative.")
    if spread_bps >= extreme_enter_bps:
        raw = SpreadState.EXTREME
    elif spread_bps >= wide_enter_bps:
        raw = SpreadState.WIDE
    elif spread_bps >= normal_enter_bps:
        raw = SpreadState.NORMAL
    else:
        raw = SpreadState.TIGHT

    if previous_state is None or _STATE_RANK[raw] >= _STATE_RANK[previous_state]:
        return raw, raw
    if (
        (previous_state == SpreadState.EXTREME and spread_bps >= extreme_exit_bps)
        or (previous_state == SpreadState.WIDE and spread_bps >= wide_exit_bps)
        or (previous_state == SpreadState.NORMAL and spread_bps >= normal_exit_bps)
    ):
        return raw, previous_state
    return raw, raw


def classify_spread_state(
    *,
    quote: Quote,
    now: datetime,
    previous_state: SpreadState | None = None,
    config: SpreadClassifierConfig | None = None,
) -> SpreadStateClassification:
    """Classify quote liquidity with hysteresis and explicit NO_PRIOR_BASELINE tracking."""
    cfg = config or SpreadClassifierConfig()

    if quote.age_seconds(now) > cfg.max_quote_age_seconds or quote.age_seconds(now) < 0:
        state = SpreadState.STALE
        delta = (
            LiquidityRegimeDelta.NO_PRIOR_BASELINE
            if previous_state is None
            else (
                LiquidityRegimeDelta.STABLE
                if previous_state == state
                else LiquidityRegimeDelta.DETERIORATED
            )
        )
        return SpreadStateClassification(
            state=state,
            raw_state=state,
            regime_delta=delta,
            reason=(
                f"Quote age {quote.age_seconds(now):.2f}s outside "
                f"[0, {cfg.max_quote_age_seconds}s]."
            ),
        )

    if quote.bid == Decimal("0"):
        state = SpreadState.ONE_SIDED
        delta = (
            LiquidityRegimeDelta.NO_PRIOR_BASELINE
            if previous_state is None
            else (
                LiquidityRegimeDelta.STABLE
                if previous_state == state
                else (
                    LiquidityRegimeDelta.DETERIORATED
                    if _STATE_RANK[state] > _STATE_RANK[previous_state]
                    else LiquidityRegimeDelta.IMPROVED
                )
            )
        )
        return SpreadStateClassification(
            state=state,
            raw_state=state,
            regime_delta=delta,
            midpoint=quote.mid,
            reason="One-sided quote (bid == 0).",
        )

    if quote.ask <= quote.bid:
        state = SpreadState.CROSSED_OR_LOCKED
        delta = (
            LiquidityRegimeDelta.NO_PRIOR_BASELINE
            if previous_state is None
            else (
                LiquidityRegimeDelta.STABLE
                if previous_state == state
                else (
                    LiquidityRegimeDelta.DETERIORATED
                    if _STATE_RANK[state] > _STATE_RANK[previous_state]
                    else LiquidityRegimeDelta.IMPROVED
                )
            )
        )
        return SpreadStateClassification(
            state=state,
            raw_state=state,
            regime_delta=delta,
            spread_bps=Decimal("0.00"),
            midpoint=quote.mid,
            reason="Locked or crossed quote (ask <= bid).",
        )

    mid = quote.mid
    spread_bps = ((quote.spread / mid) * _BPS_FACTOR).quantize(_PENNY, rounding=ROUND_HALF_UP)
    raw, effective = classify_spread_bps(
        spread_bps=spread_bps,
        previous_state=previous_state,
        normal_enter_bps=cfg.normal_enter_bps,
        normal_exit_bps=cfg.normal_exit_bps,
        wide_enter_bps=cfg.wide_enter_bps,
        wide_exit_bps=cfg.wide_exit_bps,
        extreme_enter_bps=cfg.extreme_enter_bps,
        extreme_exit_bps=cfg.extreme_exit_bps,
    )
    hysteresis_applied = effective != raw

    if previous_state is None:
        delta = LiquidityRegimeDelta.NO_PRIOR_BASELINE
    elif _STATE_RANK[effective] > _STATE_RANK[previous_state]:
        delta = LiquidityRegimeDelta.DETERIORATED
    elif _STATE_RANK[effective] < _STATE_RANK[previous_state]:
        delta = LiquidityRegimeDelta.IMPROVED
    else:
        delta = LiquidityRegimeDelta.STABLE

    return SpreadStateClassification(
        state=effective,
        raw_state=raw,
        regime_delta=delta,
        spread_bps=spread_bps,
        midpoint=mid,
        hysteresis_applied=hysteresis_applied,
        reason=(
            f"spread={spread_bps}bps -> {effective.value}"
            + (" (hysteresis held)" if hysteresis_applied else "")
        ),
    )


class LegTouchQuote(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str = Field(min_length=1)
    quote: Quote
    bid_size: int = Field(ge=0)
    ask_size: int = Field(ge=0)
    unit_ratio: int = Field(default=1, gt=0)
    is_buy_leg: bool


class LiquidityEnvelopeConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_touch_share_pct: Decimal = Field(default=Decimal("0.50"), gt=Decimal("0"), le=Decimal("1"))
    max_open_interest_share_pct: Decimal = Field(
        default=Decimal("0.05"), gt=Decimal("0"), le=Decimal("1")
    )
    max_spread_pct: Decimal = Field(default=Decimal("0.20"), gt=Decimal("0"))
    require_known_open_interest: bool = False


class LiquidityEnvelopeResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_executable_units: int = Field(ge=0)
    bottleneck_symbol: str | None = None
    bottleneck_reason: str
    open_interest_unknown_legs: tuple[str, ...] = ()


def evaluate_liquidity_envelope(
    *,
    legs: Sequence[LegTouchQuote],
    desired_units: int,
    config: LiquidityEnvelopeConfig | None = None,
) -> LiquidityEnvelopeResult:
    """Compute max executable spread units constrained by touch depth, OI, and spread width."""
    if desired_units <= 0:
        raise ValueError("desired_units must be > 0.")
    if not legs:
        return LiquidityEnvelopeResult(
            max_executable_units=0,
            bottleneck_reason="No legs provided.",
        )

    cfg = config or LiquidityEnvelopeConfig()
    cap_units = desired_units
    bottleneck_sym: str | None = None
    bottleneck_reason = "Requested size fits within displayed touch and OI envelope."
    unknown_oi_legs: list[str] = []

    for leg in legs:
        if leg.quote.mid <= Decimal("0"):
            return LiquidityEnvelopeResult(
                max_executable_units=0,
                bottleneck_symbol=leg.symbol,
                bottleneck_reason=f"Zero/invalid quote mid on {leg.symbol}.",
            )
        rel_spread = leg.quote.spread / leg.quote.mid
        if rel_spread > cfg.max_spread_pct:
            return LiquidityEnvelopeResult(
                max_executable_units=0,
                bottleneck_symbol=leg.symbol,
                bottleneck_reason=(
                    f"Relative spread {rel_spread:.2%} on {leg.symbol} exceeds "
                    f"cap {cfg.max_spread_pct:.2%}."
                ),
            )

        touch = leg.ask_size if leg.is_buy_leg else leg.bid_size
        touch_cap_contracts = int(Decimal(touch) * cfg.max_touch_share_pct)
        touch_cap_units = touch_cap_contracts // leg.unit_ratio
        if touch_cap_units < cap_units:
            cap_units = touch_cap_units
            bottleneck_sym = leg.symbol
            bottleneck_reason = (
                f"Displayed touch size ({touch}) on {leg.symbol} caps units at {touch_cap_units}."
            )

        if not leg.quote.open_interest.is_known or leg.quote.open_interest.value is None:
            unknown_oi_legs.append(leg.symbol)
            if cfg.require_known_open_interest:
                return LiquidityEnvelopeResult(
                    max_executable_units=0,
                    bottleneck_symbol=leg.symbol,
                    bottleneck_reason=f"Open interest unknown on {leg.symbol}.",
                    open_interest_unknown_legs=tuple(unknown_oi_legs),
                )
        else:
            oi_cap_contracts = int(
                Decimal(leg.quote.open_interest.value) * cfg.max_open_interest_share_pct
            )
            oi_cap_units = oi_cap_contracts // leg.unit_ratio
            if oi_cap_units < cap_units:
                cap_units = oi_cap_units
                bottleneck_sym = leg.symbol
                bottleneck_reason = (
                    f"Open interest ({leg.quote.open_interest.value}) on {leg.symbol} "
                    f"caps units at {oi_cap_units}."
                )

    return LiquidityEnvelopeResult(
        max_executable_units=max(0, cap_units),
        bottleneck_symbol=bottleneck_sym,
        bottleneck_reason=bottleneck_reason,
        open_interest_unknown_legs=tuple(unknown_oi_legs),
    )


class LimitPriceRung(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rung_index: int
    submit_at: datetime
    expires_at: datetime
    limit_price: Decimal
    aggressiveness_pct: Decimal


class DeadlineScheduleResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    feasible: bool
    rungs: tuple[LimitPriceRung, ...]
    reason: str


def schedule_backward_limit_ladder(
    *,
    now: datetime,
    hard_deadline: datetime,
    passive_price: Decimal,
    aggressive_price: Decimal,
    is_buy: bool,
    requested_rungs: int = 3,
    min_rung_seconds: float = 4.0,
    safety_buffer_seconds: float = 2.0,
) -> DeadlineScheduleResult:
    """Schedule cancel/replace rungs backward from a hard external deadline."""
    if requested_rungs <= 0:
        raise ValueError("requested_rungs must be > 0.")

    latest_finish = hard_deadline - timedelta(seconds=safety_buffer_seconds)
    usable_seconds = (latest_finish - now).total_seconds()
    if usable_seconds < min_rung_seconds:
        return DeadlineScheduleResult(
            feasible=False,
            rungs=(),
            reason=(
                f"Only {usable_seconds:.2f}s usable before deadline buffer; "
                f"below minimum {min_rung_seconds:.2f}s."
            ),
        )

    max_feasible_rungs = max(1, int(usable_seconds // min_rung_seconds))
    actual_rungs = min(requested_rungs, max_feasible_rungs)
    step_seconds = usable_seconds / actual_rungs

    # Interpolate from passive (0.0) to aggressive (1.0) across rungs.
    rungs: list[LimitPriceRung] = []
    for idx in range(actual_rungs):
        frac = Decimal("1") if actual_rungs == 1 else (Decimal(idx) / Decimal(actual_rungs - 1))
        raw_px = passive_price + (aggressive_price - passive_price) * frac
        # Ensure monotonicity in intended direction.
        px = raw_px.quantize(_PENNY, rounding=ROUND_HALF_UP)
        if is_buy:
            px = min(
                max(px, min(passive_price, aggressive_price)), max(passive_price, aggressive_price)
            )
        start_t = now + timedelta(seconds=idx * step_seconds)
        end_t = (
            latest_finish
            if idx == actual_rungs - 1
            else now + timedelta(seconds=(idx + 1) * step_seconds)
        )
        rungs.append(
            LimitPriceRung(
                rung_index=idx + 1,
                submit_at=start_t,
                expires_at=end_t,
                limit_price=px,
                aggressiveness_pct=(frac * Decimal("100")).quantize(_PENNY, rounding=ROUND_HALF_UP),
            )
        )

    return DeadlineScheduleResult(
        feasible=True,
        rungs=tuple(rungs),
        reason=f"Scheduled {actual_rungs} rung(s) finishing cleanly before deadline buffer.",
    )


class ImplementationShortfallInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    decision_mid: Decimal = Field(gt=Decimal("0"))
    arrival_mid: Decimal = Field(gt=Decimal("0"))
    executed_avg_price: Measured[Decimal]
    post_fill_markout_mid: Measured[Decimal]
    terminal_eval_mid: Measured[Decimal]
    target_qty: int = Field(gt=0)
    filled_qty: int = Field(ge=0)
    is_buy: bool
    multiplier: int = Field(default=100, gt=0)
    fees_dollars: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))


class ImplementationShortfallReport(BaseModel):
    """CFA-style decomposition separating delay, execution slippage, markout, and opportunity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    delay_cost_dollars: Decimal
    execution_cost_dollars: Measured[Decimal]
    unfilled_opportunity_cost_dollars: Measured[Decimal]
    fees_dollars: Decimal
    total_shortfall_dollars: Measured[Decimal]
    post_fill_markout_pnl_dollars: Measured[Decimal]


def compute_implementation_shortfall(
    inp: ImplementationShortfallInput,
) -> ImplementationShortfallReport:
    """Compute CFA Implementation Shortfall + post-fill markout without mixing cost pools."""
    if inp.filled_qty > inp.target_qty:
        raise ValueError("filled_qty cannot exceed target_qty.")

    sign = Decimal("1") if inp.is_buy else Decimal("-1")
    mult = Decimal(inp.multiplier)
    unfilled_qty = inp.target_qty - inp.filled_qty

    delay_cost = (
        sign * (inp.arrival_mid - inp.decision_mid) * Decimal(inp.target_qty) * mult
    ).quantize(_PENNY, rounding=ROUND_HALF_UP)

    if inp.filled_qty == 0:
        exec_cost: Measured[Decimal] = Measured.known(Decimal("0.00"))
    elif not inp.executed_avg_price.is_known or inp.executed_avg_price.value is None:
        exec_cost = Measured[Decimal].unknown(
            f"executed_avg_price_unknown:{inp.executed_avg_price.unknown_reason}"
        )
    else:
        exec_cost = Measured.known(
            (
                sign
                * (inp.executed_avg_price.value - inp.arrival_mid)
                * Decimal(inp.filled_qty)
                * mult
            ).quantize(_PENNY, rounding=ROUND_HALF_UP)
        )

    if unfilled_qty == 0:
        opp_cost: Measured[Decimal] = Measured.known(Decimal("0.00"))
    elif not inp.terminal_eval_mid.is_known or inp.terminal_eval_mid.value is None:
        opp_cost = Measured[Decimal].unknown(
            f"terminal_eval_mid_unknown:{inp.terminal_eval_mid.unknown_reason}"
        )
    else:
        opp_cost = Measured.known(
            (
                sign
                * (inp.terminal_eval_mid.value - inp.decision_mid)
                * Decimal(unfilled_qty)
                * mult
            ).quantize(_PENNY, rounding=ROUND_HALF_UP)
        )

    if (
        exec_cost.is_known
        and exec_cost.value is not None
        and opp_cost.is_known
        and opp_cost.value is not None
    ):
        total: Measured[Decimal] = Measured.known(
            (delay_cost + exec_cost.value + opp_cost.value + inp.fees_dollars).quantize(
                _PENNY, rounding=ROUND_HALF_UP
            )
        )
    else:
        total = Measured[Decimal].unknown("execution_or_opportunity_cost_unknown")

    if inp.filled_qty == 0:
        markout: Measured[Decimal] = Measured.known(Decimal("0.00"))
    elif (
        not inp.executed_avg_price.is_known
        or inp.executed_avg_price.value is None
        or not inp.post_fill_markout_mid.is_known
        or inp.post_fill_markout_mid.value is None
    ):
        markout = Measured[Decimal].unknown("markout_inputs_unknown")
    else:
        markout = Measured.known(
            (
                sign
                * (inp.post_fill_markout_mid.value - inp.executed_avg_price.value)
                * Decimal(inp.filled_qty)
                * mult
            ).quantize(_PENNY, rounding=ROUND_HALF_UP)
        )

    return ImplementationShortfallReport(
        delay_cost_dollars=delay_cost,
        execution_cost_dollars=exec_cost,
        unfilled_opportunity_cost_dollars=opp_cost,
        fees_dollars=inp.fees_dollars.quantize(_PENNY, rounding=ROUND_HALF_UP),
        total_shortfall_dollars=total,
        post_fill_markout_pnl_dollars=markout,
    )
