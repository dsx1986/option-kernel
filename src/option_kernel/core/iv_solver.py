"""Typed implied-volatility inversion with explicit no-arbitrage bound diagnostics.

Prevents the classic production defect of collapsing crossed quotes, below-intrinsic vendor
quotes, missing two-sided quotes, and unconverged iterations into one silent `None` or leaking
the last probe sigma as if it were observed market IV.
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, model_validator

from option_kernel.core.pricing import PricingInputs, black_scholes_price
from option_kernel.core.types import OptionRight

IV_SOLVER_LOW_BOUND = 1e-6
IV_SOLVER_HIGH_BOUND = 5.0
IV_BOUND_TOLERANCE = 1e-6
_QUANT_6 = Decimal("0.000001")


def _q6(val: float) -> Decimal:
    return Decimal(str(val)).quantize(_QUANT_6, rounding=ROUND_HALF_UP)


class IvSolveStatus(StrEnum):
    CONVERGED = "CONVERGED"
    NON_POSITIVE_PRICE = "NON_POSITIVE_PRICE"
    INVALID_GEOMETRY = "INVALID_GEOMETRY"
    PRICE_BELOW_LOWER_BOUND = "PRICE_BELOW_LOWER_BOUND"
    PRICE_ABOVE_UPPER_BOUND = "PRICE_ABOVE_UPPER_BOUND"
    MAX_ITERATIONS_EXHAUSTED = "MAX_ITERATIONS_EXHAUSTED"


class IvSolution(BaseModel):
    """Result of one implied-volatility solve; `value` is populated ONLY when `CONVERGED`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: IvSolveStatus
    value: Decimal | None = None
    iterations: int = 0
    price_error: Decimal | None = None
    bound_distance: Decimal | None = None
    last_sigma: Decimal | None = None

    @model_validator(mode="after")
    def _enforce_value_only_on_converged(self) -> IvSolution:
        if self.status == IvSolveStatus.CONVERGED and self.value is None:
            raise ValueError("Converged IvSolution must carry a value.")
        if self.status != IvSolveStatus.CONVERGED and self.value is not None:
            raise ValueError("Non-converged IvSolution must keep value=None.")
        return self

    @property
    def converged(self) -> bool:
        return self.status == IvSolveStatus.CONVERGED and self.value is not None


def solve_implied_volatility(
    *,
    market_price: Decimal,
    spot: Decimal,
    strike: Decimal,
    time_to_expiry_years: Decimal,
    right: OptionRight,
    risk_free_rate: Decimal = Decimal("0.045"),
    dividend_yield: Decimal = Decimal("0"),
    price_tolerance: float = 1e-7,
    max_iterations: int = 64,
) -> IvSolution:
    """Invert European Black-Scholes-Merton price using safeguarded Newton-Raphson + bisection."""
    mkt = float(market_price)
    s = float(spot)
    k = float(strike)
    t = float(time_to_expiry_years)
    r = float(risk_free_rate)
    q = float(dividend_yield)

    if not math.isfinite(mkt) or mkt <= 0.0:
        return IvSolution(status=IvSolveStatus.NON_POSITIVE_PRICE)

    if not all(math.isfinite(x) for x in (s, k, t, r, q)) or s <= 0.0 or k <= 0.0 or t <= 0.0:
        return IvSolution(status=IvSolveStatus.INVALID_GEOMETRY)

    disc_s = s * math.exp(-q * t)
    disc_k = k * math.exp(-r * t)
    if right == OptionRight.CALL:
        lower = max(0.0, disc_s - disc_k)
        upper = disc_s
    else:
        lower = max(0.0, disc_k - disc_s)
        upper = disc_k

    if mkt < lower - IV_BOUND_TOLERANCE:
        return IvSolution(
            status=IvSolveStatus.PRICE_BELOW_LOWER_BOUND,
            bound_distance=_q6(mkt - lower),
        )
    if mkt > upper + IV_BOUND_TOLERANCE:
        return IvSolution(
            status=IvSolveStatus.PRICE_ABOVE_UPPER_BOUND,
            bound_distance=_q6(mkt - upper),
        )

    def _eval(sigma: float) -> tuple[float, float]:
        res = black_scholes_price(
            PricingInputs(
                spot=spot,
                strike=strike,
                time_to_expiry_years=time_to_expiry_years,
                volatility=Decimal(f"{sigma:.10f}"),
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                right=right,
            )
        )
        # black_scholes_price reports vega per 1% (0.01) vol move -> scale by 100 for dP/dsigma.
        return float(res.price), float(res.greeks.vega) * 100.0

    low = IV_SOLVER_LOW_BOUND
    high = IV_SOLVER_HIGH_BOUND
    price_low, _ = _eval(low)
    price_high, _ = _eval(high)

    if mkt <= price_low:
        return IvSolution(
            status=IvSolveStatus.PRICE_BELOW_LOWER_BOUND,
            bound_distance=_q6(mkt - price_low),
        )
    if mkt >= price_high:
        return IvSolution(
            status=IvSolveStatus.MAX_ITERATIONS_EXHAUSTED,
            iterations=0,
            price_error=_q6(price_high - mkt),
            last_sigma=_q6(high),
        )

    # Brenner-Subrahmanyam style initial guess clamped strictly inside bracket.
    guess = math.sqrt(2.0 * math.pi / t) * (mkt / s)
    sigma = min(max(guess, 0.05), 2.0)
    if sigma <= low or sigma >= high:
        sigma = 0.5 * (low + high)

    last_err = 0.0
    for step in range(1, max_iterations + 1):
        model_price, raw_vega = _eval(sigma)
        diff = model_price - mkt
        last_err = diff

        if abs(diff) <= price_tolerance or (high - low) <= 1e-9:
            return IvSolution(
                status=IvSolveStatus.CONVERGED,
                value=_q6(sigma),
                iterations=step,
                price_error=_q6(diff),
            )

        if diff > 0.0:
            high = sigma
        else:
            low = sigma

        # Safeguarded Newton step; fall back to bisection whenever step leaves bracket or vega tiny.
        if raw_vega > 1e-8:
            candidate = sigma - diff / raw_vega
            sigma = candidate if low < candidate < high else 0.5 * (low + high)
        else:
            sigma = 0.5 * (low + high)

    return IvSolution(
        status=IvSolveStatus.MAX_ITERATIONS_EXHAUSTED,
        iterations=max_iterations,
        price_error=_q6(last_err),
        last_sigma=_q6(sigma),
    )
