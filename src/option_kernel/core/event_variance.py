"""European forward ATM quotes and a three-tenor isolated jump-variance estimate."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from option_kernel.core.iv_solver import solve_raw_implied_volatility


@dataclass(frozen=True, slots=True)
class ParityPair:
    """One strike with synchronous per-share bid and ask for each right."""

    strike: float
    call_bid: float
    call_ask: float
    put_bid: float
    put_ask: float

    def forward_bounds(self, growth: float) -> tuple[float, float]:
        return (
            self.strike + (self.call_bid - self.put_ask) * growth,
            self.strike + (self.call_ask - self.put_bid) * growth,
        )


@dataclass(frozen=True, slots=True)
class ForwardAtmVariance:
    expiry_years: float
    forward: float
    strikes: tuple[float, ...]
    lower: float
    central: float
    upper: float


def _usable(pair: ParityPair) -> bool:
    fields = pair.strike, pair.call_bid, pair.call_ask, pair.put_bid, pair.put_ask
    return (
        all(math.isfinite(x) and x > 0 for x in fields)
        and pair.call_bid <= pair.call_ask
        and pair.put_bid <= pair.put_ask
    )


def _bracket(pairs: Sequence[ParityPair]) -> tuple[ParityPair, ...]:
    # At a forward strike, put and call have equal value. Require either a
    # two-sided overlap there or adjacent strikes strictly bracketing parity.
    ordered = sorted(pairs, key=lambda pair: pair.strike)
    if not ordered or len({p.strike for p in ordered}) != len(ordered):
        return ()
    above = [p for p in ordered if p.put_bid > p.call_ask]
    below = [p for p in ordered if p.call_bid > p.put_ask]
    if below and above and below[-1].strike >= above[0].strike:
        return ()
    atm = [p for p in ordered if p.call_bid <= p.put_ask and p.put_bid <= p.call_ask]
    if atm:
        if len(atm) > 1 or (below and below[-1].strike > atm[0].strike):
            return ()
        return () if above and above[0].strike < atm[0].strike else (atm[0],)
    return (below[-1], above[0]) if below and above else ()


def forward_atm_variance(
    pairs: Sequence[ParityPair], *, expiry_years: float, rate: float
) -> ForwardAtmVariance | None:
    """Interpolate total variance at log(K/F)=0 using put-call parity and Merton IV.

    The caller owns contract comparability and synchronized quotes. Rate is continuously
    compounded. At the parity bracket we use OTM prices to minimize intrinsic exposure.
    The band includes both sides of the book and forward uncertainty at both strikes.
    """
    if not (math.isfinite(expiry_years) and expiry_years > 0 and math.isfinite(rate)):
        return None
    if not all(_usable(pair) for pair in pairs):
        return None
    bracket = _bracket(pairs)
    if not bracket:
        return None
    try:
        growth = math.exp(rate * expiry_years)
    except OverflowError:
        return None
    intervals = [p.forward_bounds(growth) for p in bracket]
    low, high = max(x[0] for x in intervals), min(x[1] for x in intervals)
    if not (0 < low <= high < math.inf and growth > 0):
        return None
    forward = (low + high) * 0.5 if len(bracket) == 2 else bracket[0].strike
    bounds: list[float] = []
    centers: list[float] = []
    for pair in bracket:
        call = pair.strike >= forward
        bid, ask = (pair.call_bid, pair.call_ask) if call else (pair.put_bid, pair.put_ask)
        values: list[float] = []
        # Undiscounted prices with spot=forward and zero carry are Black's forward model.
        for price, fwd in (
            (bid, high if call else low),
            ((bid + ask) / 2, forward),
            (ask, low if call else high),
        ):
            iv = solve_raw_implied_volatility(
                is_call=call,
                market_price=price * growth,
                spot=fwd,
                strike=pair.strike,
                time_to_expiry_years=expiry_years,
                risk_free_rate=0.0,
            ).value
            if iv is None:
                return None
            values.append(iv * iv * expiry_years)
        bounds.extend(values)
        centers.append(values[1])
    central = centers[0]
    strikes = tuple(p.strike for p in bracket)
    if len(bracket) == 2:
        weight = math.log(forward / strikes[0]) / math.log(strikes[1] / strikes[0])
        central += weight * (centers[1] - central)
    return ForwardAtmVariance(expiry_years, forward, strikes, min(bounds), central, max(bounds))


@dataclass(frozen=True, slots=True)
class JumpVariance:
    status: Literal["identified", "negative_residual", "quote_noise", "calendar_inversion"]
    diffusion_per_year: float
    lower: float
    residual: float
    upper: float

    def sigma(self, *, window_years: float = 0.0) -> float | None:
        """Fractional standard deviation for a window containing this jump exactly once."""
        if self.status != "identified" or not math.isfinite(window_years) or window_years < 0:
            return None
        variance = self.residual + self.diffusion_per_year * window_years
        return math.sqrt(variance) if math.isfinite(variance) and variance > 0 else None


def isolate_jump_variance(
    before: ForwardAtmVariance,
    across: ForwardAtmVariance,
    after: ForwardAtmVariance,
    *,
    isolated: bool,
) -> JumpVariance | None:
    """Subtract the adjacent post-event diffusion slope from the event interval.

    All tenors must come from the same underlying and snapshot. The caller must have
    ruled out other jumps over both intervals. Never distribute a joint residual.
    """
    if not isolated:
        return None
    for term in (before, across, after):
        if not (
            0 < term.expiry_years < math.inf
            and 0 < term.lower <= term.central <= term.upper < math.inf
        ):
            return None
    span = across.expiry_years - before.expiry_years
    base = after.expiry_years - across.expiry_years
    if span <= 0 or base <= 0:
        return None
    diffusion = (after.central - across.central) / base
    residual = across.central - before.central - span * diffusion
    lower = across.lower - before.upper - span * (after.upper - across.lower) / base
    upper = across.upper - before.lower - span * (after.lower - across.upper) / base
    if not all(math.isfinite(x) for x in (diffusion, lower, residual, upper)):
        return None
    if diffusion < 0 or across.central < before.central:
        return JumpVariance("calendar_inversion", diffusion, lower, residual, upper)
    if residual < 0:
        return JumpVariance("negative_residual", diffusion, lower, residual, upper)
    if lower <= 0 or after.lower <= across.upper:
        return JumpVariance("quote_noise", diffusion, lower, residual, upper)
    return JumpVariance("identified", diffusion, lower, residual, upper)
