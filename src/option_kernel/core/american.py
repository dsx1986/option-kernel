"""Zero-dependency Cox-Ross-Rubinstein (CRR) American option pricer with discrete dividends."""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.types import Greeks, OptionRight

_QUANT_6 = Decimal("0.000001")


def _q6(value: float) -> Decimal:
    return Decimal(str(value)).quantize(_QUANT_6, rounding=ROUND_HALF_UP)


class DiscreteDividend(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    ex_time_years: Decimal = Field(gt=Decimal("0"))
    cash_amount: Decimal = Field(gt=Decimal("0"))


class AmericanPricingInputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    spot: Decimal = Field(gt=Decimal("0"))
    strike: Decimal = Field(gt=Decimal("0"))
    time_to_expiry_years: Decimal = Field(ge=Decimal("0"))
    volatility: Decimal = Field(gt=Decimal("0"))
    risk_free_rate: Decimal = Field(default=Decimal("0.045"))
    dividend_yield: Decimal = Field(default=Decimal("0"))
    right: OptionRight
    discrete_dividends: tuple[DiscreteDividend, ...] = ()
    steps: int = Field(default=120, ge=10, le=500)


class AmericanPricingResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    american_price: Decimal = Field(ge=Decimal("0"))
    european_price: Decimal = Field(ge=Decimal("0"))
    early_exercise_premium: Decimal = Field(ge=Decimal("0"))
    intrinsic: Decimal = Field(ge=Decimal("0"))
    exercise_immediately: bool
    greeks: Greeks
    steps: int


def _intrinsic(spot: float, strike: float, right: OptionRight) -> float:
    return max(0.0, spot - strike) if right == OptionRight.CALL else max(0.0, strike - spot)


def _crr_tree_values(
    *,
    spot: float,
    strike: float,
    t: float,
    sigma: float,
    r: float,
    q: float,
    right: OptionRight,
    divs: tuple[tuple[float, float], ...],
    steps: int,
) -> tuple[float, float, bool]:
    """Return (american_price, european_price, exercise_immediately) on same CRR lattice."""
    if t <= 1e-10:
        intr = _intrinsic(spot, strike, right)
        return intr, intr, intr > 0.0

    # Escrowed dividend approach: separate PV of discrete dividends occurring in (0, T].
    active_divs = tuple((dt_ex, amt) for dt_ex, amt in divs if 0.0 < dt_ex <= t)
    pv_divs_0 = sum(amt * math.exp(-r * dt_ex) for dt_ex, amt in active_divs)
    s_star = max(1e-8, spot - pv_divs_0)

    dt = t / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    growth = math.exp((r - q) * dt)
    p = (growth - d) / (u - d)
    p = min(max(p, 0.0), 1.0)
    one_minus_p = 1.0 - p

    # Terminal payoffs at step N (all dividends <= T have gone ex).
    am_vals: list[float] = []
    eu_vals: list[float] = []
    for j in range(steps + 1):
        s_t = s_star * (u**j) * (d ** (steps - j))
        payoff = _intrinsic(s_t, strike, right)
        am_vals.append(payoff)
        eu_vals.append(payoff)

    exercise_at_zero = False
    for i in range(steps - 1, -1, -1):
        t_i = i * dt
        pv_rem = sum(
            amt * math.exp(-r * (dt_ex - t_i)) for dt_ex, amt in active_divs if dt_ex > t_i
        )
        next_am: list[float] = []
        next_eu: list[float] = []
        for j in range(i + 1):
            cont_am = disc * (p * am_vals[j + 1] + one_minus_p * am_vals[j])
            cont_eu = disc * (p * eu_vals[j + 1] + one_minus_p * eu_vals[j])
            s_node = s_star * (u**j) * (d ** (i - j)) + pv_rem
            ex_val = _intrinsic(s_node, strike, right)
            if i == 0 and ex_val > cont_am + 1e-10:
                exercise_at_zero = True
            next_am.append(max(cont_am, ex_val))
            next_eu.append(cont_eu)
        am_vals = next_am
        eu_vals = next_eu

    return am_vals[0], eu_vals[0], exercise_at_zero


def price_american_crr(inputs: AmericanPricingInputs) -> AmericanPricingResult:
    """Price an American option with discrete dividends and compute finite-difference Greeks."""
    s = float(inputs.spot)
    k = float(inputs.strike)
    t = float(inputs.time_to_expiry_years)
    sigma = float(inputs.volatility)
    r = float(inputs.risk_free_rate)
    q = float(inputs.dividend_yield)
    divs = tuple((float(d.ex_time_years), float(d.cash_amount)) for d in inputs.discrete_dividends)
    steps = inputs.steps

    am_price, eu_price, ex_now = _crr_tree_values(
        spot=s,
        strike=k,
        t=t,
        sigma=sigma,
        r=r,
        q=q,
        right=inputs.right,
        divs=divs,
        steps=steps,
    )
    intr = _intrinsic(s, k, inputs.right)

    if t <= 1e-10:
        delta = (
            (1.0 if s > k else 0.0)
            if inputs.right == OptionRight.CALL
            else (-1.0 if k > s else 0.0)
        )
        greeks = Greeks(
            delta=_q6(delta),
            gamma=Decimal("0"),
            theta=Decimal("0"),
            vega=Decimal("0"),
        )
    else:
        ds = max(s * 0.005, 1e-4)
        up_s, _, _ = _crr_tree_values(
            spot=s + ds,
            strike=k,
            t=t,
            sigma=sigma,
            r=r,
            q=q,
            right=inputs.right,
            divs=divs,
            steps=steps,
        )
        dn_s, _, _ = _crr_tree_values(
            spot=max(1e-6, s - ds),
            strike=k,
            t=t,
            sigma=sigma,
            r=r,
            q=q,
            right=inputs.right,
            divs=divs,
            steps=steps,
        )
        delta = (up_s - dn_s) / (2.0 * ds)
        gamma = (up_s - 2.0 * am_price + dn_s) / (ds * ds)

        dv = 0.01  # 1% vol bump
        up_v, _, _ = _crr_tree_values(
            spot=s,
            strike=k,
            t=t,
            sigma=sigma + dv,
            r=r,
            q=q,
            right=inputs.right,
            divs=divs,
            steps=steps,
        )
        dn_v, _, _ = _crr_tree_values(
            spot=s,
            strike=k,
            t=t,
            sigma=max(1e-4, sigma - dv),
            r=r,
            q=q,
            right=inputs.right,
            divs=divs,
            steps=steps,
        )
        vega_1pct = (up_v - dn_v) / 2.0

        dt_day = min(1.0 / 365.0, t * 0.5)
        shifted_divs = tuple((dt_ex - dt_day, amt) for dt_ex, amt in divs if dt_ex > dt_day)
        next_t_price, _, _ = _crr_tree_values(
            spot=s,
            strike=k,
            t=max(0.0, t - dt_day),
            sigma=sigma,
            r=r,
            q=q,
            right=inputs.right,
            divs=shifted_divs,
            steps=steps,
        )
        theta_per_day = (next_t_price - am_price) / (dt_day * 365.0)

        greeks = Greeks(
            delta=_q6(delta),
            gamma=_q6(max(0.0, gamma)),
            theta=_q6(theta_per_day),
            vega=_q6(vega_1pct),
        )

    am_d = _q6(max(0.0, am_price))
    eu_d = _q6(max(0.0, eu_price))
    premium_d = max(Decimal("0"), am_d - eu_d)

    return AmericanPricingResult(
        american_price=am_d,
        european_price=eu_d,
        early_exercise_premium=premium_d,
        intrinsic=_q6(intr),
        exercise_immediately=ex_now,
        greeks=greeks,
        steps=steps,
    )
