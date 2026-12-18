"""Zero-dependency pure-Python Black-Scholes-Merton pricing and analytical Greeks."""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.types import Greeks, OptionRight

_QUANT_6 = Decimal("0.000001")
_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT_2))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT_2PI


def _q6(value: float) -> Decimal:
    return Decimal(str(value)).quantize(_QUANT_6, rounding=ROUND_HALF_UP)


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

    intrinsic_f = max(0.0, s - k) if inputs.right == OptionRight.CALL else max(0.0, k - s)

    # Boundary case: expired or zero volatility -> discounted forward intrinsic.
    if t <= 1e-10 or sigma <= 1e-10:
        disc_s = s * math.exp(-q * t)
        disc_k = k * math.exp(-r * t)
        if inputs.right == OptionRight.CALL:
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

    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t

    disc_q = math.exp(-q * t)
    disc_r = math.exp(-r * t)
    pdf_d1 = _norm_pdf(d1)

    if inputs.right == OptionRight.CALL:
        cdf_d1 = _norm_cdf(d1)
        cdf_d2 = _norm_cdf(d2)
        price_f = s * disc_q * cdf_d1 - k * disc_r * cdf_d2
        delta_f = disc_q * cdf_d1
        theta_annual = (
            -(s * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - r * k * disc_r * cdf_d2
            + q * s * disc_q * cdf_d1
        )
    else:
        cdf_neg_d1 = _norm_cdf(-d1)
        cdf_neg_d2 = _norm_cdf(-d2)
        price_f = k * disc_r * cdf_neg_d2 - s * disc_q * cdf_neg_d1
        delta_f = -disc_q * cdf_neg_d1
        theta_annual = (
            -(s * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + r * k * disc_r * cdf_neg_d2
            - q * s * disc_q * cdf_neg_d1
        )

    gamma_f = (disc_q * pdf_d1) / (s * sigma * sqrt_t)
    vega_per_1pct = (s * disc_q * pdf_d1 * sqrt_t) / 100.0
    theta_per_day = theta_annual / 365.0

    price_d = _q6(max(0.0, price_f))
    intrinsic_d = _q6(intrinsic_f)
    extrinsic_d = max(Decimal("0"), price_d - intrinsic_d)

    return PricingResult(
        price=price_d,
        intrinsic=intrinsic_d,
        extrinsic=extrinsic_d,
        greeks=Greeks(
            delta=_q6(delta_f),
            gamma=_q6(gamma_f),
            theta=_q6(theta_per_day),
            vega=_q6(vega_per_1pct),
        ),
    )
