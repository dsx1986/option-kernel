"""Breeden-Litzenberger risk-neutral distribution, Yang-Zhang overnight vol, HAR-RV & VRP."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.types import Measured

_QUANT_6 = Decimal("0.000001")


def _q6(value: float) -> Decimal:
    return Decimal(str(value)).quantize(_QUANT_6, rounding=ROUND_HALF_UP)


class StrikeCallQuote(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    strike: Decimal = Field(gt=Decimal("0"))
    call_price: Decimal = Field(ge=Decimal("0"))


class ImpliedDistributionPoint(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    strike: Decimal
    raw_density: Decimal
    probability_weight: Decimal


class ImpliedDistributionResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    points: tuple[ImpliedDistributionPoint, ...]
    butterfly_arbitrage_strikes: tuple[Decimal, ...]
    has_arbitrage_violation: bool
    implied_mean: Decimal
    implied_std: Decimal


def extract_implied_distribution(
    *,
    call_slice: Sequence[StrikeCallQuote],
    time_to_expiry_years: Decimal,
    risk_free_rate: Decimal = Decimal("0.045"),
    arbitrage_tolerance: float = 1e-6,
) -> Measured[ImpliedDistributionResult]:
    """Extract discrete risk-neutral density via Breeden-Litzenberger second differences."""
    if len(call_slice) < 3 or time_to_expiry_years <= Decimal("0"):
        return Measured[ImpliedDistributionResult].unknown("need_at_least_3_strikes_and_positive_t")

    ordered = sorted(call_slice, key=lambda q: q.strike)
    for idx in range(1, len(ordered)):
        if ordered[idx].strike == ordered[idx - 1].strike:
            return Measured[ImpliedDistributionResult].unknown("duplicate_strikes_in_slice")

    ert = math.exp(float(risk_free_rate) * float(time_to_expiry_years))
    strikes = [float(q.strike) for q in ordered]
    prices = [float(q.call_price) for q in ordered]

    raw_densities: list[tuple[Decimal, float, float]] = []
    arb_strikes: list[Decimal] = []

    for i in range(1, len(ordered) - 1):
        dk_left = strikes[i] - strikes[i - 1]
        dk_right = strikes[i + 1] - strikes[i]
        span = strikes[i + 1] - strikes[i - 1]
        slope_right = (prices[i + 1] - prices[i]) / dk_right
        slope_left = (prices[i] - prices[i - 1]) / dk_left
        second_diff = 2.0 * (slope_right - slope_left) / span
        density = ert * second_diff
        if density < -arbitrage_tolerance:
            arb_strikes.append(ordered[i].strike)
        width = 0.5 * span
        raw_densities.append((ordered[i].strike, density, max(0.0, density) * width))

    total_mass = sum(mass for _, _, mass in raw_densities)
    if total_mass <= 1e-12:
        if arb_strikes:
            return Measured[ImpliedDistributionResult].unknown(
                "all_interior_strikes_violate_butterfly_arbitrage"
            )
        return Measured[ImpliedDistributionResult].unknown("degenerate_zero_implied_mass")

    points: list[ImpliedDistributionPoint] = []
    mean = 0.0
    for strike_d, density, mass in raw_densities:
        w = mass / total_mass
        mean += float(strike_d) * w
        points.append(
            ImpliedDistributionPoint(
                strike=strike_d,
                raw_density=_q6(density),
                probability_weight=_q6(w),
            )
        )

    variance = sum(float(p.probability_weight) * (float(p.strike) - mean) ** 2 for p in points)
    return Measured.known(
        ImpliedDistributionResult(
            points=tuple(points),
            butterfly_arbitrage_strikes=tuple(arb_strikes),
            has_arbitrage_violation=len(arb_strikes) > 0,
            implied_mean=_q6(mean),
            implied_std=_q6(math.sqrt(max(0.0, variance))),
        )
    )


class OhlcBar(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    trading_date: date
    open: Decimal = Field(gt=Decimal("0"))
    high: Decimal = Field(gt=Decimal("0"))
    low: Decimal = Field(gt=Decimal("0"))
    close: Decimal = Field(gt=Decimal("0"))


class VolatilityDecomposition(BaseModel):
    """Yang-Zhang annualized volatility decomposing overnight jump vs. intraday variance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_bars: int
    yang_zhang_vol: Decimal
    overnight_vol: Decimal
    open_to_close_vol: Decimal
    rogers_satchell_vol: Decimal
    overnight_variance_share: Decimal


def yang_zhang_volatility(
    bars: Sequence[OhlcBar],
    *,
    trading_days_per_year: int = 252,
) -> Measured[VolatilityDecomposition]:
    """Compute Yang-Zhang (2000) drift- and overnight-jump-consistent realized volatility."""
    n = len(bars) - 1  # need previous close for each overnight return
    if n < 2:
        return Measured[VolatilityDecomposition].unknown("need_at_least_3_ohlc_bars")

    overnight_rets: list[float] = []
    close_rets: list[float] = []
    rs_terms: list[float] = []

    for i in range(1, len(bars)):
        prev_c = float(bars[i - 1].close)
        o = float(bars[i].open)
        h = float(bars[i].high)
        lo = float(bars[i].low)
        c = float(bars[i].close)
        if min(prev_c, o, h, lo, c) <= 0.0 or h < lo:
            return Measured[VolatilityDecomposition].unknown("invalid_ohlc_bar_values")

        overnight_rets.append(math.log(o / prev_c))
        close_rets.append(math.log(c / o))
        rs_terms.append(math.log(h / c) * math.log(h / o) + math.log(lo / c) * math.log(lo / o))

    mean_o = sum(overnight_rets) / n
    mean_c = sum(close_rets) / n
    var_o = sum((x - mean_o) ** 2 for x in overnight_rets) / (n - 1)
    var_c = sum((x - mean_c) ** 2 for x in close_rets) / (n - 1)
    var_rs = max(0.0, sum(rs_terms) / n)

    k = 0.34 / (1.34 + (n + 1.0) / (n - 1.0))
    var_yz = max(0.0, var_o + k * var_c + (1.0 - k) * var_rs)
    ann = float(trading_days_per_year)
    overnight_share = var_o / var_yz if var_yz > 1e-12 else 0.0

    return Measured.known(
        VolatilityDecomposition(
            sample_bars=len(bars),
            yang_zhang_vol=_q6(math.sqrt(var_yz * ann)),
            overnight_vol=_q6(math.sqrt(max(0.0, var_o) * ann)),
            open_to_close_vol=_q6(math.sqrt(max(0.0, var_c) * ann)),
            rogers_satchell_vol=_q6(math.sqrt(var_rs * ann)),
            overnight_variance_share=_q6(min(max(overnight_share, 0.0), 1.0)),
        )
    )


def har_rv_forecast(
    daily_rv_series: Sequence[Decimal],
    *,
    w_daily: Decimal = Decimal("0.35"),
    w_weekly: Decimal = Decimal("0.40"),
    w_monthly: Decimal = Decimal("0.25"),
) -> Measured[Decimal]:
    """Corsi (2009) HAR-RV forecast combining 1d, 5d, and 22d realized volatility components."""
    if len(daily_rv_series) < 22:
        return Measured[Decimal].unknown("need_at_least_22_daily_rv_observations")

    rv_1d = daily_rv_series[-1]
    rv_5d = sum(daily_rv_series[-5:], Decimal("0")) / Decimal("5")
    rv_22d = sum(daily_rv_series[-22:], Decimal("0")) / Decimal("22")
    forecast = w_daily * rv_1d + w_weekly * rv_5d + w_monthly * rv_22d
    return Measured.known(forecast.quantize(_QUANT_6, rounding=ROUND_HALF_UP))


class VarianceRiskPremium(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    implied_vol: Decimal
    realized_vol: Decimal
    implied_variance: Decimal
    realized_variance: Decimal
    vrp_variance_spread: Decimal  # IV^2 - RV^2
    vol_spread: Decimal  # IV - RV
    iv_to_rv_ratio: Decimal


def compute_variance_risk_premium(
    *,
    implied_vol: Measured[Decimal],
    realized_vol: Measured[Decimal],
) -> Measured[VarianceRiskPremium]:
    """Compare risk-neutral implied variance against realized variance without coercing unknown."""
    if not implied_vol.is_known or implied_vol.value is None:
        return Measured[VarianceRiskPremium].unknown(
            f"implied_vol_unknown:{implied_vol.unknown_reason}"
        )
    if not realized_vol.is_known or realized_vol.value is None:
        return Measured[VarianceRiskPremium].unknown(
            f"realized_vol_unknown:{realized_vol.unknown_reason}"
        )
    if realized_vol.value <= Decimal("0"):
        return Measured[VarianceRiskPremium].unknown("non_positive_realized_vol")

    iv = implied_vol.value
    rv = realized_vol.value
    iv_var = (iv * iv).quantize(_QUANT_6, rounding=ROUND_HALF_UP)
    rv_var = (rv * rv).quantize(_QUANT_6, rounding=ROUND_HALF_UP)
    ratio = (iv / rv).quantize(_QUANT_6, rounding=ROUND_HALF_UP)
    return Measured.known(
        VarianceRiskPremium(
            implied_vol=iv,
            realized_vol=rv,
            implied_variance=iv_var,
            realized_variance=rv_var,
            vrp_variance_spread=(iv_var - rv_var).quantize(_QUANT_6, rounding=ROUND_HALF_UP),
            vol_spread=(iv - rv).quantize(_QUANT_6, rounding=ROUND_HALF_UP),
            iv_to_rv_ratio=ratio,
        )
    )
