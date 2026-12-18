"""Merton closed-form higher-order Greeks (9 Greeks) and portfolio Dollar-Greeks conventions."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal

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


def compute_secondary_greeks(inputs: PricingInputs) -> Measured[SecondaryGreeks]:
    """Compute exact closed-form Merton second/third-order Greeks; returns unknown on T=0/vol=0."""
    s = float(inputs.spot)
    k = float(inputs.strike)
    t = float(inputs.time_to_expiry_years)
    sigma = float(inputs.volatility)
    r = float(inputs.risk_free_rate)
    q = float(inputs.dividend_yield)

    if t <= 1e-10 or sigma <= 1e-10:
        return Measured[SecondaryGreeks].unknown("non_positive_time_or_volatility")

    sqrt_t = math.sqrt(t)
    sigma_sqrt_t = sigma * sqrt_t
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / sigma_sqrt_t
    d2 = d1 - sigma_sqrt_t

    disc_q = math.exp(-q * t)
    pdf_d1 = _norm_pdf(d1)

    gamma = (disc_q * pdf_d1) / (s * sigma_sqrt_t)
    raw_vega = s * disc_q * pdf_d1 * sqrt_t

    vanna = -(disc_q * pdf_d1 * d2) / sigma
    volga = raw_vega * (d1 * d2) / sigma

    charm_common = (
        disc_q * pdf_d1 * (2.0 * (r - q) * t - d2 * sigma_sqrt_t) / (2.0 * t * sigma_sqrt_t)
    )
    if inputs.right == OptionRight.CALL:
        charm = q * disc_q * _norm_cdf(d1) - charm_common
    else:
        charm = -q * disc_q * _norm_cdf(-d1) - charm_common

    veta = raw_vega * (q + ((r - q) * d1) / sigma_sqrt_t - (1.0 + d1 * d2) / (2.0 * t))
    vera = -(s * t * disc_q * pdf_d1 * d1) / sigma
    speed = -(gamma / s) * (d1 / sigma_sqrt_t + 1.0)
    color = gamma * (q + ((r - q) * d1) / sigma_sqrt_t + (1.0 - d1 * d2) / (2.0 * t))
    zomma = gamma * (d1 * d2 - 1.0) / sigma
    ultima = -(raw_vega / (sigma * sigma)) * (d1 * d2 * (1.0 - d1 * d2) + d1 * d1 + d2 * d2)

    vals = (vanna, charm, volga, veta, vera, speed, color, zomma, ultima)
    if not all(math.isfinite(v) for v in vals):
        return Measured[SecondaryGreeks].unknown("non_finite_secondary_greek")

    return Measured.known(
        SecondaryGreeks(
            vanna=_q6(vanna),
            charm=_q6(charm),
            volga=_q6(volga),
            veta=_q6(veta),
            vera=_q6(vera),
            speed=_q6(speed),
            color=_q6(color),
            zomma=_q6(zomma),
            ultima=_q6(ultima),
        )
    )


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
