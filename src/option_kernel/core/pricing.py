"""Zero-dependency pure-Python Black-Scholes-Merton pricing and analytical Greeks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.types import Greeks, OptionRight

_QUANT_6 = Decimal("0.000001")
_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(x / _SQRT_2))


def norm_pdf(x: float) -> float:
    """Standard normal probability density function."""
    return math.exp(-0.5 * x * x) / _SQRT_2PI


def _q6(value: float) -> Decimal:
    return Decimal(str(value)).quantize(_QUANT_6, rounding=ROUND_HALF_UP)


def merton_d1_d2(
    *,
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
) -> tuple[float, float] | None:
    """Return Merton (1973) ``(d1, d2)`` or ``None`` if geometry/vol are non-positive."""
    if (
        not math.isfinite(spot)
        or not math.isfinite(strike)
        or not math.isfinite(time_to_expiry_years)
        or not math.isfinite(volatility)
        or not math.isfinite(risk_free_rate)
        or not math.isfinite(dividend_yield)
        or spot <= 0.0
        or strike <= 0.0
        or time_to_expiry_years <= 0.0
        or volatility <= 0.0
    ):
        return None
    sigma_sqrt_t = volatility * math.sqrt(time_to_expiry_years)
    if sigma_sqrt_t <= 0.0:
        return None
    try:
        d1 = (
            math.log(spot / strike)
            + (risk_free_rate - dividend_yield + 0.5 * volatility * volatility)
            * time_to_expiry_years
        ) / sigma_sqrt_t
    except (ValueError, ZeroDivisionError):
        return None
    d2 = d1 - sigma_sqrt_t
    if not (math.isfinite(d1) and math.isfinite(d2)):
        return None
    return d1, d2


def merton_rho_per_1pct(
    *,
    is_call: bool,
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float | None:
    """Analytical Merton rho per +1% rate move (100 bps)."""
    d = merton_d1_d2(
        spot=spot,
        strike=strike,
        time_to_expiry_years=time_to_expiry_years,
        volatility=volatility,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
    )
    if d is None:
        return None
    _, d2 = d
    disc_k = strike * math.exp(-risk_free_rate * time_to_expiry_years)
    signed = time_to_expiry_years * disc_k * (norm_cdf(d2) if is_call else -norm_cdf(-d2))
    return signed / 100.0


def merton_vega_per_volatility(
    *,
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float | None:
    """Partial derivative dPrice/dSigma (per unit vol, NOT per 1%)."""
    d = merton_d1_d2(
        spot=spot,
        strike=strike,
        time_to_expiry_years=time_to_expiry_years,
        volatility=volatility,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
    )
    if d is None:
        return None
    d1, _ = d
    disc_q = math.exp(-dividend_yield * time_to_expiry_years)
    vega = spot * disc_q * norm_pdf(d1) * math.sqrt(time_to_expiry_years)
    if not math.isfinite(vega) or vega <= 0.0:
        return None
    return vega


@dataclass(frozen=True, slots=True)
class RawMertonPricing:
    """Full IEEE-754 double precision Merton price and first-order Greeks.

    `theta_per_day` is annualized theta / 365; `vega_per_1pct` and `rho_per_1pct`
    are scaled to +0.01 (+1 vol point / +100 bps).
    """

    d1: float
    d2: float
    price: float
    delta: float
    gamma: float
    theta_per_day: float
    vega_per_1pct: float
    rho_per_1pct: float


def compute_raw_merton_pricing(
    *,
    is_call: bool,
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
) -> RawMertonPricing | None:
    """Closed-form Merton (1973) fair value and first-order Greeks in IEEE-754 float."""
    d = merton_d1_d2(
        spot=spot,
        strike=strike,
        time_to_expiry_years=time_to_expiry_years,
        volatility=volatility,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
    )
    if d is None:
        return None
    d1, d2 = d
    sqrt_t = math.sqrt(time_to_expiry_years)
    sigma_sqrt_t = volatility * sqrt_t
    disc_q = math.exp(-dividend_yield * time_to_expiry_years)
    disc_r = math.exp(-risk_free_rate * time_to_expiry_years)
    disc_s = spot * disc_q
    disc_k = strike * disc_r
    pdf_d1 = norm_pdf(d1)

    if is_call:
        cdf_d1 = norm_cdf(d1)
        cdf_d2 = norm_cdf(d2)
        price_f = disc_s * cdf_d1 - disc_k * cdf_d2
        delta_f = disc_q * cdf_d1
        theta_annual = (
            -(disc_s * pdf_d1 * volatility) / (2.0 * sqrt_t)
            - risk_free_rate * disc_k * cdf_d2
            + dividend_yield * disc_s * cdf_d1
        )
        rho_f = (time_to_expiry_years * disc_k * cdf_d2) / 100.0
    else:
        cdf_neg_d1 = norm_cdf(-d1)
        cdf_neg_d2 = norm_cdf(-d2)
        price_f = disc_k * cdf_neg_d2 - disc_s * cdf_neg_d1
        delta_f = -disc_q * cdf_neg_d1
        theta_annual = (
            -(disc_s * pdf_d1 * volatility) / (2.0 * sqrt_t)
            + risk_free_rate * disc_k * cdf_neg_d2
            - dividend_yield * disc_s * cdf_neg_d1
        )
        rho_f = (-time_to_expiry_years * disc_k * cdf_neg_d2) / 100.0

    gamma_f = (disc_q * pdf_d1) / (spot * sigma_sqrt_t)
    vega_1pct = (disc_s * pdf_d1 * sqrt_t) / 100.0
    theta_day = theta_annual / 365.0
    vals = (price_f, delta_f, gamma_f, theta_day, vega_1pct, rho_f)
    if not all(math.isfinite(v) for v in vals):
        return None
    return RawMertonPricing(
        d1=d1,
        d2=d2,
        price=price_f,
        delta=delta_f,
        gamma=gamma_f,
        theta_per_day=theta_day,
        vega_per_1pct=vega_1pct,
        rho_per_1pct=rho_f,
    )


class PricingInputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    spot: Decimal = Field(gt=Decimal("0"))
    strike: Decimal = Field(gt=Decimal("0"))
    time_to_expiry_years: Decimal = Field(ge=Decimal("0"))
    volatility: Decimal = Field(ge=Decimal("0"))
    risk_free_rate: Decimal = Field(default=Decimal("0.045"))
    dividend_yield: Decimal = Field(default=Decimal("0"))
    right: OptionRight


class PricingResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    price: Decimal = Field(ge=Decimal("0"))
    intrinsic: Decimal = Field(ge=Decimal("0"))
    extrinsic: Decimal = Field(ge=Decimal("0"))
    greeks: Greeks


def black_scholes_price(inputs: PricingInputs) -> PricingResult:
    """Compute analytical Black-Scholes-Merton option value and Greeks (per share).

    Theta is expressed per calendar day (annual theta / 365); vega is per 1% (0.01) IV move.
    """
    s = float(inputs.spot)
    k = float(inputs.strike)
    t = float(inputs.time_to_expiry_years)
    sigma = float(inputs.volatility)
    r = float(inputs.risk_free_rate)
    q = float(inputs.dividend_yield)
    is_call = inputs.right == OptionRight.CALL

    intrinsic_f = max(0.0, s - k) if is_call else max(0.0, k - s)

    # Boundary case: expired or zero volatility -> discounted forward intrinsic.
    if t <= 1e-10 or sigma <= 1e-10:
        disc_s = s * math.exp(-q * t)
        disc_k = k * math.exp(-r * t)
        if is_call:
            price_f = max(0.0, disc_s - disc_k)
            delta_f = math.exp(-q * t) if disc_s > disc_k else 0.0
        else:
            price_f = max(0.0, disc_k - disc_s)
            delta_f = -math.exp(-q * t) if disc_k > disc_s else 0.0
        price_d = _q6(max(0.0, price_f))
        intrinsic_d = _q6(intrinsic_f)
        extrinsic_d = max(Decimal("0"), price_d - intrinsic_d)
        return PricingResult(
            price=price_d,
            intrinsic=intrinsic_d,
            extrinsic=extrinsic_d,
            greeks=Greeks(
                delta=_q6(delta_f),
                gamma=Decimal("0"),
                theta=Decimal("0"),
                vega=Decimal("0"),
            ),
        )

    raw = compute_raw_merton_pricing(
        is_call=is_call,
        spot=s,
        strike=k,
        time_to_expiry_years=t,
        volatility=sigma,
        risk_free_rate=r,
        dividend_yield=q,
    )
    assert raw is not None  # validated non-zero positive inputs
    price_d = _q6(max(0.0, raw.price))
    intrinsic_d = _q6(intrinsic_f)
    extrinsic_d = max(Decimal("0"), price_d - intrinsic_d)

    return PricingResult(
        price=price_d,
        intrinsic=intrinsic_d,
        extrinsic=extrinsic_d,
        greeks=Greeks(
            delta=_q6(raw.delta),
            gamma=_q6(raw.gamma),
            theta=_q6(raw.theta_per_day),
            vega=_q6(raw.vega_per_1pct),
        ),
    )
