"""Merton closed-form higher-order Greeks (9 Greeks) and portfolio Dollar-Greeks conventions."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

from option_kernel.core.pricing import PricingInputs
from option_kernel.core.types import Greeks, Measured, OptionRight, Position

_QUANT_6 = Decimal("0.000001")
_PENNY = Decimal("0.01")
_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT_2))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT_2PI


def _q6(value: float) -> Decimal:
    return Decimal(str(value)).quantize(_QUANT_6, rounding=ROUND_HALF_UP)


@dataclass(frozen=True, slots=True)
class RawSecondaryGreeks:
    """Full IEEE-754 double precision Merton second/third-order analytical Greeks."""

    d1: float
    d2: float
    vanna: float
    charm: float
    volga: float
    veta: float
    vera: float
    speed: float
    color: float
    zomma: float
    ultima: float


class SecondaryGreeks(BaseModel):
    """All nine Merton (1973) second- and third-order analytical Greeks (raw natural units)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    vanna: Decimal  # dDelta/dSigma = dVega/dS
    charm: Decimal  # dDelta/dt = -dDelta/dT (per year)
    volga: Decimal  # dVega/dSigma (vomma)
    veta: Decimal  # dVega/dt = -dVega/dT (per year)
    vera: Decimal  # dRho/dSigma
    speed: Decimal  # dGamma/dS
    color: Decimal  # dGamma/dt = -dGamma/dT (per year)
    zomma: Decimal  # dGamma/dSigma
    ultima: Decimal  # dVolga/dSigma


def compute_raw_secondary_greeks(
    *,
    is_call: bool,
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
) -> Measured[RawSecondaryGreeks]:
    """Compute exact full-precision closed-form Merton higher-order Greeks.

    All calendar-time derivatives (`charm`, `veta`, `color`) use calendar time advancing
    `dt = -dT` (verified against central finite differences); `vera` is identical for
    calls and puts because put-call parity makes `rho_call - rho_put` independent of vol.
    """
    if not (math.isfinite(spot) and spot > 0.0):
        return Measured[RawSecondaryGreeks].unknown("spot_not_positive_finite")
    if not (math.isfinite(strike) and strike > 0.0):
        return Measured[RawSecondaryGreeks].unknown("strike_not_positive_finite")
    if not (math.isfinite(time_to_expiry_years) and time_to_expiry_years > 0.0):
        return Measured[RawSecondaryGreeks].unknown("ttm_not_positive_finite")
    if not (math.isfinite(volatility) and volatility > 0.0):
        return Measured[RawSecondaryGreeks].unknown("vol_not_positive_finite")
    if not math.isfinite(risk_free_rate):
        return Measured[RawSecondaryGreeks].unknown("rate_not_finite")
    if not math.isfinite(dividend_yield):
        return Measured[RawSecondaryGreeks].unknown("qyield_not_finite")

    sqrt_t = math.sqrt(time_to_expiry_years)
    sigma_sqrt_t = volatility * sqrt_t
    if sigma_sqrt_t <= 0.0:
        return Measured[RawSecondaryGreeks].unknown("vol_not_positive_finite")

    try:
        d1 = (
            math.log(spot / strike)
            + (risk_free_rate - dividend_yield + 0.5 * volatility * volatility)
            * time_to_expiry_years
        ) / sigma_sqrt_t
    except (ValueError, ZeroDivisionError):
        return Measured[RawSecondaryGreeks].unknown("vol_not_positive_finite")
    d2 = d1 - sigma_sqrt_t

    disc_q = math.exp(-dividend_yield * time_to_expiry_years)
    pdf_d1 = _norm_pdf(d1)

    gamma = (disc_q * pdf_d1) / (spot * sigma_sqrt_t)
    raw_vega = spot * disc_q * pdf_d1 * sqrt_t

    drift_diff = risk_free_rate - dividend_yield
    vanna = -(disc_q * pdf_d1 * d2) / volatility
    volga = raw_vega * (d1 * d2) / volatility

    charm_common = (
        disc_q
        * pdf_d1
        * (2.0 * drift_diff * time_to_expiry_years - d2 * sigma_sqrt_t)
        / (2.0 * time_to_expiry_years * sigma_sqrt_t)
    )
    if is_call:
        charm = dividend_yield * disc_q * _norm_cdf(d1) - charm_common
    else:
        charm = -dividend_yield * disc_q * _norm_cdf(-d1) - charm_common

    veta = raw_vega * (
        dividend_yield
        + (drift_diff * d1) / sigma_sqrt_t
        - (1.0 + d1 * d2) / (2.0 * time_to_expiry_years)
    )
    vera = -(spot * time_to_expiry_years * disc_q * pdf_d1 * d1) / volatility
    speed = -(gamma / spot) * (d1 / sigma_sqrt_t + 1.0)
    color = gamma * (
        dividend_yield
        + (drift_diff * d1) / sigma_sqrt_t
        + (1.0 - d1 * d2) / (2.0 * time_to_expiry_years)
    )
    zomma = gamma * (d1 * d2 - 1.0) / volatility
    ultima = -(raw_vega / (volatility * volatility)) * (
        d1 * d2 * (1.0 - d1 * d2) + d1 * d1 + d2 * d2
    )

    vals = (d1, d2, vanna, charm, volga, veta, vera, speed, color, zomma, ultima)
    if not all(math.isfinite(v) for v in vals):
        return Measured[RawSecondaryGreeks].unknown("non_finite_secondary_greek")

    return Measured.known(
        RawSecondaryGreeks(
            d1=d1,
            d2=d2,
            vanna=vanna,
            charm=charm,
            volga=volga,
            veta=veta,
            vera=vera,
            speed=speed,
            color=color,
            zomma=zomma,
            ultima=ultima,
        )
    )


def compute_secondary_greeks(inputs: PricingInputs) -> Measured[SecondaryGreeks]:
    """Compute exact closed-form Merton second/third-order Greeks; returns unknown on T=0/vol=0."""
    t = float(inputs.time_to_expiry_years)
    sigma = float(inputs.volatility)
    if t <= 1e-10 or sigma <= 1e-10:
        return Measured[SecondaryGreeks].unknown("non_positive_time_or_volatility")

    raw = compute_raw_secondary_greeks(
        is_call=inputs.right == OptionRight.CALL,
        spot=float(inputs.spot),
        strike=float(inputs.strike),
        time_to_expiry_years=t,
        volatility=sigma,
        risk_free_rate=float(inputs.risk_free_rate),
        dividend_yield=float(inputs.dividend_yield),
    )
    if not raw.is_known or raw.value is None:
        return Measured[SecondaryGreeks].unknown(raw.unknown_reason or "non_finite_secondary_greek")
    r = raw.value
    return Measured.known(
        SecondaryGreeks(
            vanna=_q6(r.vanna),
            charm=_q6(r.charm),
            volga=_q6(r.volga),
            veta=_q6(r.veta),
            vera=_q6(r.vera),
            speed=_q6(r.speed),
            color=_q6(r.color),
            zomma=_q6(r.zomma),
            ultima=_q6(r.ultima),
        )
    )


def scalar_cash_delta_dollars(delta: float, underlying_price: float, multiplier: float) -> float:
    """Dollar delta (`delta * S * multiplier`); multiplier includes size and position sign."""
    return delta * underlying_price * multiplier


def scalar_gamma_dollars(gamma: float, underlying_price: float, multiplier: float) -> float:
    """VaR/stress dollar gamma (`gamma * S^2 * multiplier`)."""
    return gamma * underlying_price * underlying_price * multiplier


def scalar_gamma_dollars_1pct(gamma: float, underlying_price: float, multiplier: float) -> float:
    """1%-move Taylor PnL dollar gamma (`0.5 * gamma * (0.01 * S)^2 * multiplier`)."""
    move = 0.01 * underlying_price
    return 0.5 * gamma * move * move * multiplier


def scalar_theta_dollars(theta_per_day: float, multiplier: float) -> float:
    """Daily theta dollars (`theta_per_day * multiplier`)."""
    return theta_per_day * multiplier


def scalar_vega_dollars(
    vega: float,
    multiplier: float,
    *,
    vega_unit: Literal["per_unit_vol", "per_1pct_vol"] = "per_unit_vol",
) -> float:
    """Vega dollars per +1 vol point (+0.01 sigma), supporting raw or pre-scaled per-1% vega."""
    scale = 0.01 if vega_unit == "per_unit_vol" else 1.0
    return vega * scale * multiplier


class PositionDollarGreeks(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_symbol: str
    underlying: str
    cash_delta_dollars: Decimal
    beta_weighted_delta_dollars: Decimal
    gamma_dollars_1pct: Decimal
    theta_dollars_1d: Decimal
    vega_dollars_1pct: Decimal


class PortfolioDollarGreeks(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    cash_delta_dollars: Decimal
    beta_weighted_delta_dollars: Decimal
    gamma_dollars_1pct: Decimal
    theta_dollars_1d: Decimal
    vega_dollars_1pct: Decimal
    per_position: tuple[PositionDollarGreeks, ...]


def compute_position_dollar_greeks(
    *,
    position: Position,
    spot: Decimal,
    greeks: Greeks,
    beta_to_benchmark: Decimal = Decimal("1.0"),
) -> PositionDollarGreeks:
    """Convert per-share Greeks into standardized USD portfolio exposure conventions."""
    mult_qty = Decimal(position.contract.multiplier) * Decimal(position.quantity)
    cash_delta = (greeks.delta * spot * mult_qty).quantize(_PENNY, rounding=ROUND_HALF_UP)
    beta_delta = (cash_delta * beta_to_benchmark).quantize(_PENNY, rounding=ROUND_HALF_UP)
    one_pct_spot = Decimal("0.01") * spot
    gamma_1pct = (Decimal("0.5") * greeks.gamma * one_pct_spot * one_pct_spot * mult_qty).quantize(
        _PENNY, rounding=ROUND_HALF_UP
    )
    theta_1d = (greeks.theta * mult_qty).quantize(_PENNY, rounding=ROUND_HALF_UP)
    vega_1pct = (greeks.vega * mult_qty).quantize(_PENNY, rounding=ROUND_HALF_UP)

    return PositionDollarGreeks(
        contract_symbol=position.contract.symbol,
        underlying=position.contract.underlying,
        cash_delta_dollars=cash_delta,
        beta_weighted_delta_dollars=beta_delta,
        gamma_dollars_1pct=gamma_1pct,
        theta_dollars_1d=theta_1d,
        vega_dollars_1pct=vega_1pct,
    )


def aggregate_portfolio_dollar_greeks(
    *,
    positions: Sequence[Position],
    spots: Mapping[str, Decimal],
    position_greeks: Mapping[str, Measured[Greeks]],
    betas: Mapping[str, Decimal] | None = None,
) -> Measured[PortfolioDollarGreeks]:
    """Aggregate USD Greeks across positions; returns `Measured.unknown` if ANY leg lacks data."""
    if not positions:
        return Measured.known(
            PortfolioDollarGreeks(
                cash_delta_dollars=Decimal("0.00"),
                beta_weighted_delta_dollars=Decimal("0.00"),
                gamma_dollars_1pct=Decimal("0.00"),
                theta_dollars_1d=Decimal("0.00"),
                vega_dollars_1pct=Decimal("0.00"),
                per_position=(),
            )
        )

    beta_map = betas or {}
    items: list[PositionDollarGreeks] = []
    missing: list[str] = []

    for pos in positions:
        sym = pos.contract.symbol
        spot = spots.get(pos.contract.underlying)
        mg = position_greeks.get(sym)
        if spot is None:
            missing.append(f"missing_spot:{pos.contract.underlying}")
            continue
        if mg is None or not mg.is_known or mg.value is None:
            reason = "not_provided" if mg is None else (mg.unknown_reason or "unknown")
            missing.append(f"unknown_greeks:{sym}({reason})")
            continue
        items.append(
            compute_position_dollar_greeks(
                position=pos,
                spot=spot,
                greeks=mg.value,
                beta_to_benchmark=beta_map.get(pos.contract.underlying, Decimal("1.0")),
            )
        )

    if missing:
        return Measured[PortfolioDollarGreeks].unknown("; ".join(missing))

    return Measured.known(
        PortfolioDollarGreeks(
            cash_delta_dollars=sum((x.cash_delta_dollars for x in items), Decimal("0.00")),
            beta_weighted_delta_dollars=sum(
                (x.beta_weighted_delta_dollars for x in items), Decimal("0.00")
            ),
            gamma_dollars_1pct=sum((x.gamma_dollars_1pct for x in items), Decimal("0.00")),
            theta_dollars_1d=sum((x.theta_dollars_1d for x in items), Decimal("0.00")),
            vega_dollars_1pct=sum((x.vega_dollars_1pct for x in items), Decimal("0.00")),
            per_position=tuple(items),
        )
    )
