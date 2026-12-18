"""Canonical multi-leg option structure factory, combo friction, and planned-horizon valuation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.pricing import PricingInputs, black_scholes_price
from option_kernel.core.types import LegSide, OptionContract, OptionLeg, OptionRight, Quote

_PENNY = Decimal("0.01")
_RATIO_Q = Decimal("0.0001")
_MIN_SPOT = Decimal("0.01")
_MIN_VOL = Decimal("0.01")


class StructureFamily(StrEnum):
    BULL_CALL_DEBIT = "BULL_CALL_DEBIT"
    BEAR_PUT_DEBIT = "BEAR_PUT_DEBIT"
    BULL_PUT_CREDIT = "BULL_PUT_CREDIT"
    BEAR_CALL_CREDIT = "BEAR_CALL_CREDIT"
    IRON_CONDOR = "IRON_CONDOR"
    IRON_BUTTERFLY = "IRON_BUTTERFLY"
    CALENDAR_SPREAD = "CALENDAR_SPREAD"


class ComboFrictionSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    synthetic_mid_debit: Decimal  # >0 debit, <0 credit (per share)
    synthetic_natural_debit: Decimal  # buy legs at ask, sell legs at bid (per share)
    combo_spread_width: Decimal = Field(ge=Decimal("0"))
    crossing_slippage_dollars: Decimal = Field(ge=Decimal("0"))
    friction_to_max_profit_ratio: Decimal | None = None


class OptionStructure(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    family: StructureFamily
    underlying: str
    legs: tuple[OptionLeg, ...]
    contracts: int = Field(gt=0)
    max_loss_dollars: Decimal = Field(ge=Decimal("0"))
    max_profit_dollars: Decimal | None = None
    breakevens: tuple[Decimal, ...]
    collateral_required_dollars: Decimal = Field(ge=Decimal("0"))
    friction: ComboFrictionSummary


class HorizonPnlCell(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    spot_shock_pct: Decimal
    iv_shock_abs: Decimal
    shocked_spot: Decimal
    estimated_net_value_dollars: Decimal
    estimated_pnl_dollars: Decimal


class HorizonValuationMatrix(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    family: StructureFamily
    underlying: str
    planned_exit_days_forward: int
    entry_cost_dollars: Decimal
    cells: tuple[HorizonPnlCell, ...]
    best_case_pnl_dollars: Decimal
    worst_case_pnl_dollars: Decimal


def _compute_combo_friction(
    *,
    legs: Sequence[OptionLeg],
    quotes: Mapping[str, Quote],
    max_profit_dollars: Decimal | None,
) -> ComboFrictionSummary:
    mid_debit = Decimal("0")
    nat_debit = Decimal("0")
    combo_width = Decimal("0")

    for leg in legs:
        q = quotes.get(leg.contract.symbol)
        if q is None:
            raise ValueError(f"Missing quote for structure leg '{leg.contract.symbol}'.")
        sign = Decimal(leg.side.signed_direction)
        mid_debit += sign * q.mid
        nat_price = q.ask if leg.side.signed_direction > 0 else q.bid
        nat_debit += sign * nat_price
        combo_width += q.spread

    mult = Decimal(legs[0].contract.multiplier)
    qty = Decimal(legs[0].quantity)
    slip_dollars = max(Decimal("0"), (nat_debit - mid_debit) * mult * qty).quantize(
        _PENNY, rounding=ROUND_HALF_UP
    )
    ratio: Decimal | None = None
    if max_profit_dollars is not None and max_profit_dollars > Decimal("0"):
        ratio = (slip_dollars / max_profit_dollars).quantize(_RATIO_Q, rounding=ROUND_HALF_UP)

    return ComboFrictionSummary(
        synthetic_mid_debit=mid_debit.quantize(_PENNY, rounding=ROUND_HALF_UP),
        synthetic_natural_debit=nat_debit.quantize(_PENNY, rounding=ROUND_HALF_UP),
        combo_spread_width=combo_width.quantize(_PENNY, rounding=ROUND_HALF_UP),
        crossing_slippage_dollars=slip_dollars,
        friction_to_max_profit_ratio=ratio,
    )


def build_vertical_spread(
    *,
    family: StructureFamily,
    long_contract: OptionContract,
    short_contract: OptionContract,
    quotes: Mapping[str, Quote],
    contracts: int = 1,
) -> OptionStructure:
    """Build and validate a canonical vertical debit or credit spread."""
    if contracts <= 0:
        raise ValueError("contracts must be > 0.")
    if long_contract.underlying != short_contract.underlying:
        raise ValueError("Vertical spread legs must share the same underlying.")
    if long_contract.expiration != short_contract.expiration:
        raise ValueError("Vertical spread legs must share the same expiration.")
    if long_contract.right != short_contract.right:
        raise ValueError("Vertical spread legs must share the same option right.")

    if family == StructureFamily.BULL_CALL_DEBIT:
        if long_contract.right != OptionRight.CALL or long_contract.strike >= short_contract.strike:
            raise ValueError("BULL_CALL_DEBIT requires CALLs with long_strike < short_strike.")
    elif family == StructureFamily.BEAR_PUT_DEBIT:
        if long_contract.right != OptionRight.PUT or long_contract.strike <= short_contract.strike:
            raise ValueError("BEAR_PUT_DEBIT requires PUTs with long_strike > short_strike.")
    elif family == StructureFamily.BULL_PUT_CREDIT:
        if long_contract.right != OptionRight.PUT or short_contract.strike <= long_contract.strike:
            raise ValueError("BULL_PUT_CREDIT requires PUTs with short_strike > long_strike.")
    elif family == StructureFamily.BEAR_CALL_CREDIT:
        if long_contract.right != OptionRight.CALL or short_contract.strike >= long_contract.strike:
            raise ValueError("BEAR_CALL_CREDIT requires CALLs with short_strike < long_strike.")
    else:
        raise ValueError(f"Unsupported vertical spread family '{family.value}'.")

    legs = (
        OptionLeg(contract=long_contract, side=LegSide.BUY_TO_OPEN, quantity=contracts),
        OptionLeg(contract=short_contract, side=LegSide.SELL_TO_OPEN, quantity=contracts),
    )
    prelim_friction = _compute_combo_friction(legs=legs, quotes=quotes, max_profit_dollars=None)
    width = abs(short_contract.strike - long_contract.strike)
    mult_qty = Decimal(long_contract.multiplier) * Decimal(contracts)

    # Use conservative natural entry price for max-loss / max-profit accounting.
    nat_debit = prelim_friction.synthetic_natural_debit
    if family in {StructureFamily.BULL_CALL_DEBIT, StructureFamily.BEAR_PUT_DEBIT}:
        if nat_debit <= Decimal("0"):
            raise ValueError(f"{family.value} requires positive net debit (got {nat_debit}).")
        max_loss = (nat_debit * mult_qty).quantize(_PENNY, rounding=ROUND_HALF_UP)
        max_profit = (max(Decimal("0"), width - nat_debit) * mult_qty).quantize(
            _PENNY, rounding=ROUND_HALF_UP
        )
        be = (
            long_contract.strike + nat_debit
            if family == StructureFamily.BULL_CALL_DEBIT
            else long_contract.strike - nat_debit
        )
        collateral = max_loss
    else:
        credit = -nat_debit
        if credit <= Decimal("0"):
            raise ValueError(f"{family.value} requires positive net credit (got {credit}).")
        max_profit = (credit * mult_qty).quantize(_PENNY, rounding=ROUND_HALF_UP)
        max_loss = (max(Decimal("0"), width - credit) * mult_qty).quantize(
            _PENNY, rounding=ROUND_HALF_UP
        )
        be = (
            short_contract.strike - credit
            if family == StructureFamily.BULL_PUT_CREDIT
            else short_contract.strike + credit
        )
        collateral = max_loss

    friction = _compute_combo_friction(legs=legs, quotes=quotes, max_profit_dollars=max_profit)
    return OptionStructure(
        family=family,
        underlying=long_contract.underlying,
        legs=legs,
        contracts=contracts,
        max_loss_dollars=max_loss,
        max_profit_dollars=max_profit,
        breakevens=(be.quantize(_PENNY, rounding=ROUND_HALF_UP),),
        collateral_required_dollars=collateral,
        friction=friction,
    )


def build_iron_condor(
    *,
    long_put: OptionContract,
    short_put: OptionContract,
    short_call: OptionContract,
    long_call: OptionContract,
    quotes: Mapping[str, Quote],
    contracts: int = 1,
) -> OptionStructure:
    """Build and validate a 4-leg Iron Condor (or Iron Butterfly when short strikes coincide)."""
    if contracts <= 0:
        raise ValueError("contracts must be > 0.")
    all_c = (long_put, short_put, short_call, long_call)
    if len({c.underlying for c in all_c}) != 1:
        raise ValueError("All Iron Condor legs must share one underlying.")
    if len({c.expiration for c in all_c}) != 1:
        raise ValueError("All Iron Condor legs must share one expiration.")
    if long_put.right != OptionRight.PUT or short_put.right != OptionRight.PUT:
        raise ValueError("Put wing must use PUT contracts.")
    if short_call.right != OptionRight.CALL or long_call.right != OptionRight.CALL:
        raise ValueError("Call wing must use CALL contracts.")
    if not (long_put.strike < short_put.strike <= short_call.strike < long_call.strike):
        raise ValueError(
            "Iron Condor requires long_put < short_put <= short_call < long_call strikes."
        )

    family = (
        StructureFamily.IRON_BUTTERFLY
        if short_put.strike == short_call.strike
        else StructureFamily.IRON_CONDOR
    )
    legs = (
        OptionLeg(contract=long_put, side=LegSide.BUY_TO_OPEN, quantity=contracts),
        OptionLeg(contract=short_put, side=LegSide.SELL_TO_OPEN, quantity=contracts),
        OptionLeg(contract=short_call, side=LegSide.SELL_TO_OPEN, quantity=contracts),
        OptionLeg(contract=long_call, side=LegSide.BUY_TO_OPEN, quantity=contracts),
    )
    prelim = _compute_combo_friction(legs=legs, quotes=quotes, max_profit_dollars=None)
    credit = -prelim.synthetic_natural_debit
    if credit <= Decimal("0"):
        raise ValueError(f"{family.value} requires positive net credit (got {credit}).")

    put_width = short_put.strike - long_put.strike
    call_width = long_call.strike - short_call.strike
    max_wing = max(put_width, call_width)
    mult_qty = Decimal(long_put.multiplier) * Decimal(contracts)

    max_profit = (credit * mult_qty).quantize(_PENNY, rounding=ROUND_HALF_UP)
    max_loss = (max(Decimal("0"), max_wing - credit) * mult_qty).quantize(
        _PENNY, rounding=ROUND_HALF_UP
    )
    lower_be = (short_put.strike - credit).quantize(_PENNY, rounding=ROUND_HALF_UP)
    upper_be = (short_call.strike + credit).quantize(_PENNY, rounding=ROUND_HALF_UP)
    friction = _compute_combo_friction(legs=legs, quotes=quotes, max_profit_dollars=max_profit)

    return OptionStructure(
        family=family,
        underlying=long_put.underlying,
        legs=legs,
        contracts=contracts,
        max_loss_dollars=max_loss,
        max_profit_dollars=max_profit,
        breakevens=(lower_be, upper_be),
        collateral_required_dollars=max_loss,
        friction=friction,
    )


def build_calendar_spread(
    *,
    short_near: OptionContract,
    long_far: OptionContract,
    quotes: Mapping[str, Quote],
    contracts: int = 1,
) -> OptionStructure:
    """Build a canonical long time-spread (same strike & right, far_exp > near_exp)."""
    if contracts <= 0:
        raise ValueError("contracts must be > 0.")
    if short_near.underlying != long_far.underlying:
        raise ValueError("Calendar spread legs must share one underlying.")
    if short_near.right != long_far.right or short_near.strike != long_far.strike:
        raise ValueError("Calendar spread requires matching right and strike.")
    if long_far.expiration <= short_near.expiration:
        raise ValueError("Calendar spread requires long_far.expiration > short_near.expiration.")

    legs = (
        OptionLeg(contract=short_near, side=LegSide.SELL_TO_OPEN, quantity=contracts),
        OptionLeg(contract=long_far, side=LegSide.BUY_TO_OPEN, quantity=contracts),
    )
    friction = _compute_combo_friction(legs=legs, quotes=quotes, max_profit_dollars=None)
    nat_debit = friction.synthetic_natural_debit
    if nat_debit <= Decimal("0"):
        raise ValueError(f"CALENDAR_SPREAD requires positive net debit (got {nat_debit}).")

    mult_qty = Decimal(long_far.multiplier) * Decimal(contracts)
    max_loss = (nat_debit * mult_qty).quantize(_PENNY, rounding=ROUND_HALF_UP)
    return OptionStructure(
        family=StructureFamily.CALENDAR_SPREAD,
        underlying=long_far.underlying,
        legs=legs,
        contracts=contracts,
        max_loss_dollars=max_loss,
        max_profit_dollars=None,
        breakevens=(),
        collateral_required_dollars=max_loss,
        friction=friction,
    )


def evaluate_horizon_pnl_matrix(
    *,
    structure: OptionStructure,
    as_of_date: date,
    spot: Decimal,
    base_iv: Decimal,
    planned_exit_days_forward: int,
    spot_shocks_pct: Sequence[Decimal] = (
        Decimal("-0.06"),
        Decimal("-0.03"),
        Decimal("0.00"),
        Decimal("0.03"),
        Decimal("0.06"),
    ),
    iv_shocks_abs: Sequence[Decimal] = (Decimal("-0.05"), Decimal("0.00"), Decimal("0.05")),
    risk_free_rate: Decimal = Decimal("0.045"),
    dividend_yield: Decimal = Decimal("0"),
) -> HorizonValuationMatrix:
    """Re-price structure at planned exit horizon across a (spot_shock, iv_shock) grid."""
    if planned_exit_days_forward < 0:
        raise ValueError("planned_exit_days_forward must be >= 0.")

    mult_qty = Decimal(structure.legs[0].contract.multiplier) * Decimal(structure.contracts)
    entry_cost = (structure.friction.synthetic_natural_debit * mult_qty).quantize(
        _PENNY, rounding=ROUND_HALF_UP
    )

    cells: list[HorizonPnlCell] = []
    for s_shock in spot_shocks_pct:
        shocked_spot = max(_MIN_SPOT, spot * (Decimal("1") + s_shock))
        for iv_shock in iv_shocks_abs:
            shocked_vol = max(_MIN_VOL, base_iv + iv_shock)
            net_value = Decimal("0")
            for leg in structure.legs:
                dte_rem = max(
                    0,
                    (leg.contract.expiration - as_of_date).days - planned_exit_days_forward,
                )
                t_yr = Decimal(dte_rem) / Decimal("365")
                px = black_scholes_price(
                    PricingInputs(
                        spot=shocked_spot,
                        strike=leg.contract.strike,
                        time_to_expiry_years=t_yr,
                        volatility=shocked_vol,
                        risk_free_rate=risk_free_rate,
                        dividend_yield=dividend_yield,
                        right=leg.contract.right,
                    )
                ).price
                net_value += px * Decimal(leg.signed_quantity) * Decimal(leg.contract.multiplier)

            net_val_d = net_value.quantize(_PENNY, rounding=ROUND_HALF_UP)
            pnl_d = (net_val_d - entry_cost).quantize(_PENNY, rounding=ROUND_HALF_UP)
            cells.append(
                HorizonPnlCell(
                    spot_shock_pct=s_shock,
                    iv_shock_abs=iv_shock,
                    shocked_spot=shocked_spot.quantize(_PENNY, rounding=ROUND_HALF_UP),
                    estimated_net_value_dollars=net_val_d,
                    estimated_pnl_dollars=pnl_d,
                )
            )

    best = max(c.estimated_pnl_dollars for c in cells)
    worst = min(c.estimated_pnl_dollars for c in cells)
    return HorizonValuationMatrix(
        family=structure.family,
        underlying=structure.underlying,
        planned_exit_days_forward=planned_exit_days_forward,
        entry_cost_dollars=entry_cost,
        cells=tuple(cells),
        best_case_pnl_dollars=best,
        worst_case_pnl_dollars=worst,
    )
