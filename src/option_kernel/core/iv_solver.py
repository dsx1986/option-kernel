"""Typed implied-volatility inversion with explicit no-arbitrage bound diagnostics.

Prevents the classic production defect of collapsing crossed quotes, below-intrinsic vendor
quotes, missing two-sided quotes, and unconverged iterations into one silent `None` or leaking
the last probe sigma as if it were observed market IV.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from option_kernel.core.pricing import (
    compute_raw_merton_pricing,
    merton_vega_per_volatility,
)
from option_kernel.core.types import OptionRight

IV_SOLVER_LOW_BOUND = 1e-6
IV_SOLVER_HIGH_BOUND = 5.0
IV_BOUND_TOLERANCE = 1e-6
IV_MIN_VEGA = 1e-8
_QUANT_6 = Decimal("0.000001")


def _q6(val: float) -> Decimal:
    return Decimal(str(val)).quantize(_QUANT_6, rounding=ROUND_HALF_UP)


def european_price_bounds(
    *,
    is_call: bool,
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
) -> tuple[float, float]:
    """Merton-parity European no-arbitrage ``(lower_bound, upper_bound)``."""
    disc_s = spot * math.exp(-dividend_yield * time_to_expiry_years)
    disc_k = strike * math.exp(-risk_free_rate * time_to_expiry_years)
    lower = max(0.0, disc_s - disc_k) if is_call else max(0.0, disc_k - disc_s)
    upper = disc_s if is_call else disc_k
    return lower, upper


RawIvBoundStatus = Literal["price_below_lower_bound", "price_above_upper_bound"]
RawIvSolveStatus = Literal[
    "converged",
    "non_positive_price",
    "invalid_geometry",
    "price_below_lower_bound",
    "price_above_upper_bound",
    "pricer_failed",
    "max_iterations_exhausted",
]


def raw_iv_bound_violation(
    *,
    is_call: bool,
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
    bound_tolerance: float = IV_BOUND_TOLERANCE,
) -> tuple[RawIvBoundStatus, float] | None:
    """Return ``(status, signed_distance)`` outside Merton no-arbitrage bounds or ``None``."""
    lower, upper = european_price_bounds(
        is_call=is_call,
        spot=spot,
        strike=strike,
        time_to_expiry_years=time_to_expiry_years,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
    )
    if market_price < lower - bound_tolerance:
        return "price_below_lower_bound", market_price - lower
    if market_price > upper + bound_tolerance:
        return "price_above_upper_bound", market_price - upper
    return None


def next_iv_probe(
    *,
    bracket: tuple[float, float],
    sigma: float,
    price_error: float,
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
    min_vega: float = IV_MIN_VEGA,
) -> tuple[float, float, float]:
    """Advance ``(low, high, sigma)`` by one bracketed Newton-or-bisection step."""
    low, high = bracket
    if price_error > 0.0:
        high = sigma
    else:
        low = sigma
    vega = merton_vega_per_volatility(
        spot=spot,
        strike=strike,
        time_to_expiry_years=time_to_expiry_years,
        risk_free_rate=risk_free_rate,
        volatility=sigma,
        dividend_yield=dividend_yield,
    )
    if vega is not None and vega > min_vega:
        newton = sigma - price_error / vega
        if low < newton < high and math.isfinite(newton):
            return low, high, newton
    return low, high, 0.5 * (low + high)


@dataclass(frozen=True, slots=True)
class RawIvSolution:
    """Lightweight IEEE-754 IV solve result; ``value`` is populated only when converged."""

    status: RawIvSolveStatus
    value: float | None = None
    iterations: int = 0
    price_error: float | None = None
    last_sigma: float | None = None

    @property
    def converged(self) -> bool:
        return self.status == "converged" and self.value is not None


def _maybe_round(val: float, digits: int | None) -> float | None:
    if not math.isfinite(val):
        return None
    out = round(val, digits) if digits is not None else val
    return out if math.isfinite(out) else None


def solve_raw_implied_volatility(
    *,
    is_call: bool,
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
    price_tolerance: float = 1e-7,
    max_iterations: int = 32,
    initial_guess: float = 0.30,
    low_bound: float = IV_SOLVER_LOW_BOUND,
    high_bound: float = IV_SOLVER_HIGH_BOUND,
    bound_tolerance: float = IV_BOUND_TOLERANCE,
    min_vega: float = IV_MIN_VEGA,
    round_digits: int | None = None,
    price_fn: Callable[[float], float | None] | None = None,
) -> RawIvSolution:
    """Safeguarded bracketed Merton Newton-bisection solver in pure IEEE-754 float."""
    if not math.isfinite(market_price) or market_price <= 0.0:
        return RawIvSolution(status="non_positive_price")
    if (
        not all(
            math.isfinite(x)
            for x in (spot, strike, time_to_expiry_years, risk_free_rate, dividend_yield)
        )
        or spot <= 0.0
        or strike <= 0.0
        or time_to_expiry_years <= 0.0
    ):
        return RawIvSolution(status="invalid_geometry")

    violation = raw_iv_bound_violation(
        is_call=is_call,
        market_price=market_price,
        spot=spot,
        strike=strike,
        time_to_expiry_years=time_to_expiry_years,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        bound_tolerance=bound_tolerance,
    )
    if violation is not None:
        bound_status, distance = violation
        return RawIvSolution(
            status=bound_status,
            price_error=_maybe_round(distance, round_digits),
        )

    def _default_price(vol: float) -> float | None:
        res = compute_raw_merton_pricing(
            is_call=is_call,
            spot=spot,
            strike=strike,
            time_to_expiry_years=time_to_expiry_years,
            volatility=vol,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
        )
        return res.price if res is not None else None

    eval_price = price_fn if price_fn is not None else _default_price
    low = low_bound
    high = high_bound
    sigma = min(max(initial_guess, low), high)
    price_error: float | None = None
    iterations = 0

    for iterations in range(1, max_iterations + 1):
        candidate_price = eval_price(sigma)
        if candidate_price is None or not math.isfinite(candidate_price):
            return RawIvSolution(
                status="pricer_failed",
                iterations=iterations,
                last_sigma=sigma,
            )
        price_error = float(candidate_price) - market_price
        if abs(price_error) <= price_tolerance:
            solved = _maybe_round(sigma, round_digits)
            if solved is None:  # pragma: no cover - bracket-bounded finite sigma
                return RawIvSolution(
                    status="pricer_failed",
                    iterations=iterations,
                    last_sigma=sigma,
                )
            return RawIvSolution(
                status="converged",
                value=solved,
                iterations=iterations,
                price_error=price_error,
            )
        low, high, sigma = next_iv_probe(
            bracket=(low, high),
            sigma=sigma,
            price_error=price_error,
            spot=spot,
            strike=strike,
            time_to_expiry_years=time_to_expiry_years,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            min_vega=min_vega,
        )

    return RawIvSolution(
        status="max_iterations_exhausted",
        iterations=iterations,
        price_error=price_error,
        last_sigma=sigma,
    )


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
    is_call = right == OptionRight.CALL

    if not math.isfinite(mkt) or mkt <= 0.0:
        return IvSolution(status=IvSolveStatus.NON_POSITIVE_PRICE)

    if not all(math.isfinite(x) for x in (s, k, t, r, q)) or s <= 0.0 or k <= 0.0 or t <= 0.0:
        return IvSolution(status=IvSolveStatus.INVALID_GEOMETRY)

    violation = raw_iv_bound_violation(
        is_call=is_call,
        market_price=mkt,
        spot=s,
        strike=k,
        time_to_expiry_years=t,
        risk_free_rate=r,
        dividend_yield=q,
    )
    if violation is not None:
        status_name, distance = violation
        return IvSolution(
            status=(
                IvSolveStatus.PRICE_BELOW_LOWER_BOUND
                if status_name == "price_below_lower_bound"
                else IvSolveStatus.PRICE_ABOVE_UPPER_BOUND
            ),
            bound_distance=_q6(distance),
        )

    def _eval_price(sigma: float) -> float:
        raw = compute_raw_merton_pricing(
            is_call=is_call,
            spot=s,
            strike=k,
            time_to_expiry_years=t,
            volatility=sigma,
            risk_free_rate=r,
            dividend_yield=q,
        )
        assert raw is not None
        return raw.price

    low = IV_SOLVER_LOW_BOUND
    high = IV_SOLVER_HIGH_BOUND
    price_low = _eval_price(low)
    price_high = _eval_price(high)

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

    # Brenner-Subrahmanyam initial guess clamped strictly inside bracket.
    guess = math.sqrt(2.0 * math.pi / t) * (mkt / s)
    sigma = min(max(guess, 0.05), 2.0)
    if sigma <= low or sigma >= high:
        sigma = 0.5 * (low + high)

    last_err = 0.0
    for step in range(1, max_iterations + 1):
        model_price = _eval_price(sigma)
        diff = model_price - mkt
        last_err = diff

        if abs(diff) <= price_tolerance or (high - low) <= 1e-9:
            return IvSolution(
                status=IvSolveStatus.CONVERGED,
                value=_q6(sigma),
                iterations=step,
                price_error=_q6(diff),
            )

        low, high, sigma = next_iv_probe(
            bracket=(low, high),
            sigma=sigma,
            price_error=diff,
            spot=s,
            strike=k,
            time_to_expiry_years=t,
            risk_free_rate=r,
            dividend_yield=q,
        )

    return IvSolution(
        status=IvSolveStatus.MAX_ITERATIONS_EXHAUSTED,
        iterations=max_iterations,
        price_error=_q6(last_err),
        last_sigma=_q6(sigma),
    )
