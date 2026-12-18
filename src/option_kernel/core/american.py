"""Zero-dependency Cox-Ross-Rubinstein (CRR) American option pricer with discrete dividends."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from typing import Literal, Protocol, overload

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


class _BoolArrayProtocol(Protocol):
    def any(self) -> bool: ...


class _FloatArrayProtocol(Protocol):
    @overload
    def __getitem__(self, key: int) -> float: ...

    @overload
    def __getitem__(self, key: slice | _BoolArrayProtocol) -> _FloatArrayProtocol: ...

    def __mul__(self, other: object) -> _FloatArrayProtocol: ...

    def __rmul__(self, other: object) -> _FloatArrayProtocol: ...

    def __truediv__(self, other: object) -> _FloatArrayProtocol: ...

    def __add__(self, other: object) -> _FloatArrayProtocol: ...

    def __sub__(self, other: object) -> _FloatArrayProtocol: ...

    def __rsub__(self, other: object) -> _FloatArrayProtocol: ...

    def __gt__(self, other: object) -> _BoolArrayProtocol: ...

    def min(self) -> float: ...

    def max(self) -> float: ...


class CrrArrayBackend(Protocol):
    """Array operations used only when a caller opts into vectorized induction."""

    float64: object

    def asarray(self, value: object, *, dtype: object) -> _FloatArrayProtocol: ...

    def maximum(self, left: object, right: object) -> _FloatArrayProtocol: ...


@dataclass(frozen=True, slots=True)
class CrrTreeShape:
    """Immutable per-tree factors. Cached by (T, sigma, q, r, steps)."""

    dt: float
    up: float
    down: float
    p_up: float
    p_down: float
    discount: float
    drift: float
    # ``up_powers[j] = up**j`` precomputed once per shape; the dual
    # ``down_powers[j] = down**(steps-j)`` is recovered from
    # ``up_powers[steps - j]`` because ``up * down == 1``.
    up_powers: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _VectorisedCrrRequest:
    option_type: Literal["C", "P"]
    spot: float
    strike: float
    shape: CrrTreeShape
    steps: int
    capture_boundary: bool


@lru_cache(maxsize=256)
def crr_tree_shape(
    *,
    time_to_expiry_years: float,
    risk_free_rate: float,
    dividend_yield: float,
    implied_volatility: float,
    steps: int,
) -> CrrTreeShape | None:
    """Cache only strike-independent factors for a continuous-yield CRR lattice."""
    if not all(
        math.isfinite(x)
        for x in (time_to_expiry_years, implied_volatility, risk_free_rate, dividend_yield)
    ):
        raise ValueError("Non-finite CRR parameters")
    if steps <= 0 or time_to_expiry_years < 0:
        raise ValueError("CRR requires positive steps and non-negative time")
    dt = time_to_expiry_years / steps
    sigma_dt = implied_volatility * math.sqrt(dt)
    if sigma_dt <= 0.0:
        return None
    up = math.exp(sigma_dt)
    if up == 1.0:
        return None
    down = 1.0 / up
    discount = math.exp(-risk_free_rate * dt)
    drift = math.exp((risk_free_rate - dividend_yield) * dt)
    p_up = (drift - down) / (up - down)
    if p_up < 0.0:
        p_up = 0.0
    elif p_up > 1.0:
        p_up = 1.0
    p_down = 1.0 - p_up
    up_powers = tuple(up**j for j in range(steps + 1))
    return CrrTreeShape(
        dt=dt,
        up=up,
        down=down,
        p_up=p_up,
        p_down=p_down,
        discount=discount,
        drift=drift,
        up_powers=up_powers,
    )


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
    boundary: list[tuple[float, float | None]] | None = None,
    compare_european: bool = True,
) -> tuple[float, float | None, bool]:
    """Return (american_price, european_price, exercise_immediately) on same CRR lattice."""
    if compare_european and t <= 1e-10:
        intr = _intrinsic(spot, strike, right)
        return intr, intr, intr > 0.0

    # Escrowed dividend approach: separate PV of discrete dividends occurring in (0, T].
    active_divs = tuple((dt_ex, amt) for dt_ex, amt in divs if 0.0 < dt_ex <= t)
    pv_divs_0 = sum(amt * math.exp(-r * dt_ex) for dt_ex, amt in active_divs)
    s_star = max(1e-8, spot - pv_divs_0) if active_divs else spot

    shape = crr_tree_shape(
        time_to_expiry_years=t,
        implied_volatility=sigma,
        risk_free_rate=r,
        dividend_yield=q,
        steps=steps,
    )
    if shape is None:
        intr = _intrinsic(spot, strike, right)
        return intr, intr, intr > 0.0
    dt, d = shape.dt, shape.down
    disc, p, one_minus_p = shape.discount, shape.p_up, shape.p_down

    # Terminal payoffs at step N (all dividends <= T have gone ex).
    am_vals: list[float] = []
    eu_vals: list[float] = []
    for j in range(steps + 1):
        s_t = s_star * shape.up_powers[j] * (d ** (steps - j))
        payoff = _intrinsic(s_t, strike, right)
        am_vals.append(payoff)
        if compare_european:
            eu_vals.append(payoff)

    exercise_at_zero = False
    for i in range(steps - 1, -1, -1):
        t_i = i * dt
        pv_rem = sum(
            amt * math.exp(-r * (dt_ex - t_i)) for dt_ex, amt in active_divs if dt_ex > t_i
        )
        next_am: list[float] = []
        next_eu: list[float] = []
        local_boundary: float | None = None
        for j in range(i + 1):
            cont_am = disc * (p * am_vals[j + 1] + one_minus_p * am_vals[j])
            if compare_european:
                next_eu.append(disc * (p * eu_vals[j + 1] + one_minus_p * eu_vals[j]))
            s_node = s_star * shape.up_powers[j] * (d ** (i - j)) + pv_rem
            ex_val = _intrinsic(s_node, strike, right)
            if i == 0 and ex_val > cont_am + 1e-10:
                exercise_at_zero = True
            next_am.append(max(cont_am, ex_val))
            # Node spots ascend. First call or last put is closest to continuation.
            if (
                boundary is not None
                and ex_val >= cont_am
                and ex_val > 0.0
                and (local_boundary is None or right == OptionRight.PUT)
            ):
                local_boundary = s_node
        if boundary is not None:
            boundary.append((t - i * dt, local_boundary))
        am_vals = next_am
        eu_vals = next_eu

    if boundary is not None:
        boundary.reverse()
    return am_vals[0], eu_vals[0] if compare_european else None, exercise_at_zero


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
    assert eu_price is not None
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


def _crr_node_spots(
    *, spot: float, up_powers: _FloatArrayProtocol, step: int
) -> _FloatArrayProtocol:
    # Equivalent to ``spot * up**j * down**(step-j)`` because ``down = 1/up``.
    return spot * up_powers[: step + 1] / up_powers[step::-1]


def _crr_payoff_array(
    *,
    option_type: Literal["C", "P"],
    node_spots: _FloatArrayProtocol,
    strike: float,
    np: CrrArrayBackend,
) -> _FloatArrayProtocol:
    if option_type == "C":
        return np.maximum(node_spots - strike, 0.0)
    return np.maximum(strike - node_spots, 0.0)


def _vectorised_boundary_spot(
    *,
    option_type: Literal["C", "P"],
    intrinsic: _FloatArrayProtocol,
    continuation: _FloatArrayProtocol,
    step_spots: _FloatArrayProtocol,
) -> float | None:
    exercise_mask = intrinsic > continuation
    if not bool(exercise_mask.any()):
        return None
    exercised = step_spots[exercise_mask]
    return float(exercised.min()) if option_type == "C" else float(exercised.max())


def _crr_price_and_boundary_vectorised(
    *,
    request: _VectorisedCrrRequest,
    np: CrrArrayBackend,
) -> tuple[float, list[tuple[float, float | None]]]:
    """Vectorized induction with linear memory and optional exercise-boundary capture."""
    up_powers = np.asarray(request.shape.up_powers, dtype=np.float64)
    # Build node spots one step at a time to avoid the O(steps^2) full
    # allocation.
    terminal_spots = _crr_node_spots(spot=request.spot, up_powers=up_powers, step=request.steps)
    values = _crr_payoff_array(
        option_type=request.option_type,
        node_spots=terminal_spots,
        strike=request.strike,
        np=np,
    )
    boundary: list[tuple[float, float | None]] = []
    for step in range(request.steps - 1, -1, -1):
        continuation = request.shape.discount * (
            request.shape.p_up * values[1 : step + 2] + request.shape.p_down * values[: step + 1]
        )
        step_spots = _crr_node_spots(spot=request.spot, up_powers=up_powers, step=step)
        intrinsic = _crr_payoff_array(
            option_type=request.option_type,
            node_spots=step_spots,
            strike=request.strike,
            np=np,
        )
        next_values = np.maximum(continuation, intrinsic)
        if request.capture_boundary:
            local_boundary = _vectorised_boundary_spot(
                option_type=request.option_type,
                intrinsic=intrinsic,
                continuation=continuation,
                step_spots=step_spots,
            )
            remaining = (request.steps - step) * request.shape.dt
            boundary.append((remaining, local_boundary))
        values = next_values
    boundary.reverse()
    return float(values[0]), boundary


def crr_price_and_boundary(
    *,
    option_type: Literal["C", "P"],
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    risk_free_rate: float,
    dividend_yield: float,
    implied_volatility: float,
    steps: int,
    capture_boundary: bool,
    np: CrrArrayBackend | None = None,
) -> tuple[float, list[tuple[float, float | None]]]:
    """Continuous-yield American price and optional exercise spots, ordered from the root.

    Supply a NumPy-compatible array backend to vectorize. No optional imports occur here.
    """
    if option_type not in ("C", "P"):
        raise ValueError("Unknown option right")
    if not (math.isfinite(spot) and math.isfinite(strike) and spot > 0 and strike > 0):
        raise ValueError("CRR requires positive finite spot and strike")
    if np is None:
        boundary: list[tuple[float, float | None]] = []
        value, _, _ = _crr_tree_values(
            spot=spot,
            strike=strike,
            t=time_to_expiry_years,
            sigma=implied_volatility,
            r=risk_free_rate,
            q=dividend_yield,
            right=OptionRight.CALL if option_type == "C" else OptionRight.PUT,
            divs=(),
            steps=steps,
            boundary=boundary if capture_boundary else None,
            compare_european=False,
        )
        return value, boundary
    shape = crr_tree_shape(
        time_to_expiry_years=time_to_expiry_years,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        implied_volatility=implied_volatility,
        steps=steps,
    )
    if shape is None:
        # Volatility-time product collapsed; fall back to intrinsic.
        return _intrinsic(
            spot, strike, OptionRight.CALL if option_type == "C" else OptionRight.PUT
        ), []
    return _crr_price_and_boundary_vectorised(
        request=_VectorisedCrrRequest(
            option_type=option_type,
            spot=spot,
            strike=strike,
            shape=shape,
            steps=steps,
            capture_boundary=capture_boundary,
        ),
        np=np,
    )


_GreeksTuple = tuple[
    float | None,  # delta
    float | None,  # gamma
    float | None,  # theta_per_day
    float | None,  # vega_relative
    float | None,  # rho_per_1pct
    float | None,  # charm_per_day
    float | None,  # vanna_relative
]


def crr_relative_bump_greeks(
    *,
    option_type: Literal["C", "P"],
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    risk_free_rate: float,
    dividend_yield: float,
    implied_volatility: float,
    steps: int,
    base_value: float,
    np: CrrArrayBackend | None = None,
) -> _GreeksTuple:
    """Compute Greeks via finite differences on the CRR pricer.

    Volatility bumps use 1% of sigma (minimum 1e-4), not one absolute vol point.
    Returns a tuple
    ``(delta, gamma, theta_per_day, vega_relative, rho_per_1pct, charm_per_day,
    vanna_relative)`` where each element is ``None`` if the local computation
    degraded.
    """
    spot_bump = max(spot * 0.01, 1e-4)
    vol_bump = max(implied_volatility * 0.01, 1e-4)
    rate_bump = 0.01  # 1 percentage point
    day_year = 1.0 / 365.0

    def value_at(
        *,
        spot_override: float | None = None,
        time_override: float | None = None,
        vol_override: float | None = None,
        rate_override: float | None = None,
    ) -> float:
        return crr_price_and_boundary(
            option_type=option_type,
            spot=spot_override if spot_override is not None else spot,
            strike=strike,
            time_to_expiry_years=(
                time_override if time_override is not None else time_to_expiry_years
            ),
            risk_free_rate=(rate_override if rate_override is not None else risk_free_rate),
            dividend_yield=dividend_yield,
            implied_volatility=(vol_override if vol_override is not None else implied_volatility),
            steps=steps,
            capture_boundary=False,
            np=np,
        )[0]

    def delta_at(*, time_override: float | None = None, vol_override: float | None = None) -> float:
        up = value_at(
            spot_override=spot + spot_bump,
            time_override=time_override,
            vol_override=vol_override,
        )
        dn = value_at(
            spot_override=spot - spot_bump,
            time_override=time_override,
            vol_override=vol_override,
        )
        return (up - dn) / (2.0 * spot_bump)

    try:
        spot_up = value_at(spot_override=spot + spot_bump)
        spot_dn = value_at(spot_override=spot - spot_bump)
        delta = (spot_up - spot_dn) / (2.0 * spot_bump)
        gamma = (spot_up - 2.0 * base_value + spot_dn) / (spot_bump * spot_bump)
        vega_relative = (
            value_at(vol_override=implied_volatility + vol_bump)
            - value_at(vol_override=implied_volatility - vol_bump)
        ) / 2.0
        if time_to_expiry_years > day_year:
            shifted = value_at(time_override=time_to_expiry_years - day_year)
            theta_per_day = shifted - base_value
        else:
            theta_per_day = None
        rho_per_1pct = (
            value_at(rate_override=risk_free_rate + rate_bump)
            - value_at(rate_override=risk_free_rate - rate_bump)
        ) / 2.0
        # Charm: delta drift per calendar day. Requires at least 1 day of TTM
        # so we can shift the lattice without falling below the day boundary.
        if time_to_expiry_years > day_year:
            shifted_delta = delta_at(time_override=time_to_expiry_years - day_year)
            charm_per_day = shifted_delta - delta
        else:
            charm_per_day = None
        # Vanna: delta sensitivity to a relative 1% IV bump. Centered difference.
        delta_vol_up = delta_at(vol_override=implied_volatility + vol_bump)
        delta_vol_dn = delta_at(vol_override=implied_volatility - vol_bump)
        vanna_relative = (delta_vol_up - delta_vol_dn) / 2.0
    except (ArithmeticError, ValueError):  # pragma: no cover - defensive
        return None, None, None, None, None, None, None
    return (
        delta,
        gamma,
        theta_per_day,
        vega_relative,
        rho_per_1pct,
        charm_per_day,
        vanna_relative,
    )
