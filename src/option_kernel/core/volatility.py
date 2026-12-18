"""Breeden-Litzenberger risk-neutral distribution, Yang-Zhang overnight vol, HAR-RV & VRP."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Final, Literal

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


# ---------------------------------------------------------------------------
# Lee-Mykland (2008) jump detection & bipower variation
# ---------------------------------------------------------------------------

LEE_MYKLAND_MU_ONE: Final[float] = math.sqrt(2.0 / math.pi)
MIN_BIPOWER_OBSERVATIONS: Final[int] = 3

LeeMyklandStatus = Literal[
    "ready",
    "warmup",
    "price_unavailable",
    "local_volatility_unavailable",
]


@dataclass(frozen=True, slots=True)
class LeeMyklandDiagnostic:
    """One return's Lee-Mykland jump diagnostic; missing history never implies no jump."""

    status: LeeMyklandStatus
    sigma: float | None
    statistic: float | None
    critical_value: float | None
    is_jump: bool | None


def price_log_returns(prices: Sequence[float | None]) -> tuple[float | None, ...]:
    """Compute adjacent positive-price log returns without bridging missing or invalid bars."""
    result: list[float | None] = []
    previous: float | None = None
    for value in prices:
        current = value if value is not None and math.isfinite(value) and value > 0.0 else None
        ratio = current / previous if previous is not None and current is not None else None
        result.append(
            math.log(ratio) if ratio is not None and math.isfinite(ratio) and ratio > 0.0 else None
        )
        previous = current
    return tuple(result)


def bipower_scale(window: Sequence[float]) -> float | None:
    """Jump-robust local scale from preceding returns; returns None if short or degenerate."""
    if len(window) < MIN_BIPOWER_OBSERVATIONS:
        return None
    products = [abs(window[idx - 1]) * abs(window[idx]) for idx in range(1, len(window))]
    variance = sum(products) / len(products)
    if variance <= 0.0:
        return None
    return math.sqrt(variance)


def lee_mykland_critical_value(n_observations: int, alpha: float) -> float | None:
    """Multiple-testing Gumbel critical value for `n_observations` candidate tests at `alpha`."""
    if n_observations <= 1:
        return None
    scale = math.sqrt(2.0 * math.log(n_observations))
    centering = scale / LEE_MYKLAND_MU_ONE - (
        math.log(math.pi) + math.log(math.log(n_observations))
    ) / (2.0 * LEE_MYKLAND_MU_ONE * scale)
    dispersion = 1.0 / (LEE_MYKLAND_MU_ONE * scale)
    beta_star = -math.log(-math.log(1.0 - alpha))
    return dispersion * beta_star + centering


def classify_lee_mykland_return(
    returns: Sequence[float | None],
    *,
    index: int,
    local_volatility_window: int,
    critical_value: float | None,
) -> LeeMyklandDiagnostic:
    """Evaluate Lee-Mykland statistic using strictly preceding returns (excluding index)."""
    if not 0 <= index < len(returns) or local_volatility_window < 4:
        raise ValueError("lee_mykland_window_invalid")
    current = returns[index]
    if current is None or not math.isfinite(current):
        return LeeMyklandDiagnostic("price_unavailable", None, None, None, None)
    if index < local_volatility_window - 1:
        return LeeMyklandDiagnostic("warmup", None, None, critical_value, None)
    window = returns[index - local_volatility_window + 1 : index]
    if any(value is None or not math.isfinite(value) for value in window):
        return LeeMyklandDiagnostic(
            "local_volatility_unavailable", None, None, critical_value, None
        )
    sigma = bipower_scale([value for value in window if value is not None])
    if sigma is None or critical_value is None:
        return LeeMyklandDiagnostic(
            "local_volatility_unavailable", None, None, critical_value, None
        )
    statistic = current / sigma
    return LeeMyklandDiagnostic(
        "ready", sigma, statistic, critical_value, abs(statistic) > critical_value
    )


# ---------------------------------------------------------------------------
# OLS Direct-Projection Corsi (2009) HAR-RV Forward Forecaster & Provenance
# ---------------------------------------------------------------------------

HAR_WINDOW_WEEKLY: Final[int] = 5
HAR_WINDOW_MONTHLY: Final[int] = 22
_HAR_FEATURES: Final[int] = 4
HAR_MIN_TRAIN_ROWS: Final[int] = 60
HAR_MIN_INDEPENDENT_BLOCKS: Final[int] = 40
HAR_MAX_PERSISTENCE: Final[float] = 0.999
HAR_TARGET_START_SESSION_OFFSET: Final[int] = 1
_HAR_PIVOT_RELATIVE_EPS: Final[float] = 1e-12
_HAR_ORTHOGONALITY_COSINE_EPS: Final[float] = 1e-8
_HAR_REPRODUCTION_RELATIVE_EPS: Final[float] = 1e-9


class HarRvStatus(StrEnum):
    """Typed outcome of direct-projection HAR-RV estimation; non-OK never emits numbers."""

    OK = "ok"
    INVALID_HORIZON = "invalid_horizon"
    NON_FINITE_INPUT = "non_finite_input"
    NEGATIVE_VARIANCE_INPUT = "negative_variance_input"
    INSUFFICIENT_HISTORY = "insufficient_history"
    DEGENERATE_DESIGN = "degenerate_design"
    NON_STATIONARY = "non_stationary"
    NON_POSITIVE_FORECAST = "non_positive_forecast"


@dataclass(frozen=True, slots=True)
class HarRvCoefficients:
    """Fitted OLS coefficients of direct-projection HAR-RV in annualized-variance units."""

    intercept: float
    beta_daily: float
    beta_weekly: float
    beta_monthly: float
    r_squared: float
    n_train: int

    @property
    def persistence(self) -> float:
        return self.beta_daily + self.beta_weekly + self.beta_monthly


@dataclass(frozen=True, slots=True)
class HarRvDirectForecast:
    """Direct-projection forward average variance & vol forecast without zero clamping."""

    status: HarRvStatus
    horizon_days: int
    annualization_factor: int
    forecast_annualized_variance: float | None
    annualized_vol: float | None
    coefficients: HarRvCoefficients | None
    n_train: int
    n_observations: int
    target_start_session_offset: int
    target_end_session_offset: int


class HarRvProvenanceStatus(StrEnum):
    """Outcome of independent forward-projection and normal-equation verification."""

    OK = "ok"
    FORECAST_NOT_OK = "forecast_not_ok"
    NO_COEFFICIENTS = "no_coefficients"
    HORIZON_MISMATCH = "horizon_mismatch"
    TARGET_NOT_FORWARD = "target_not_forward"
    SERIES_UNUSABLE = "series_unusable"
    VALUE_NOT_REPRODUCIBLE = "value_not_reproducible"
    TRAIN_SAMPLE_MISMATCH = "train_sample_mismatch"
    TARGET_NOT_ORTHOGONAL = "target_not_orthogonal"


@dataclass(frozen=True, slots=True)
class HarRvProvenanceCheck:
    """Provenance audit tying published forward vol back to OLS normal equations."""

    status: HarRvProvenanceStatus
    reproduced_annualized_vol: float | None
    relative_value_error: float | None
    max_orthogonality_cosine: float | None


def min_har_training_rows(horizon_days: int) -> int:
    """Minimum training rows scaled so direct-projection targets retain independent blocks."""
    horizon = horizon_days if horizon_days >= 1 else 1
    return (
        HAR_MIN_TRAIN_ROWS
        if horizon * HAR_MIN_INDEPENDENT_BLOCKS <= HAR_MIN_TRAIN_ROWS
        else horizon * HAR_MIN_INDEPENDENT_BLOCKS
    )


def required_har_observations(horizon_days: int) -> int:
    """Required length of the daily realized-variance series at `horizon_days`."""
    horizon = horizon_days if horizon_days >= 1 else 1
    return min_har_training_rows(horizon) + HAR_WINDOW_MONTHLY + horizon - 1


def daily_realized_variance_from_closes(closes: Sequence[float | None]) -> tuple[float, ...] | None:
    """Squared daily log returns; returns None if any close is missing or non-positive."""
    values: list[float] = []
    for close in closes:
        if close is None or not math.isfinite(close) or close <= 0.0:
            return None
        values.append(float(close))
    if len(values) < 2:
        return None
    return tuple(math.log(values[i] / values[i - 1]) ** 2 for i in range(1, len(values)))


def har_features_at(series: Sequence[float], end: int) -> tuple[float, float, float]:
    """Corsi (daily, weekly, monthly) variance lags immediately preceding `end`."""
    daily = series[end - 1]
    weekly = sum(series[end - HAR_WINDOW_WEEKLY : end]) / HAR_WINDOW_WEEKLY
    monthly = sum(series[end - HAR_WINDOW_MONTHLY : end]) / HAR_WINDOW_MONTHLY
    return (daily, weekly, monthly)


def predict_har_rv_variance(beta: Sequence[float], lags: tuple[float, float, float]) -> float:
    """Linear projection b0 + b1*rv_d + b2*rv_w + b3*rv_m."""
    return beta[0] + beta[1] * lags[0] + beta[2] * lags[1] + beta[3] * lags[2]


def _solve_har_normal_equations(
    xtx: list[list[float]], xty: list[float]
) -> tuple[float, ...] | None:
    scale = max((abs(cell) for row in xtx for cell in row), default=0.0)
    if scale <= 0.0:
        return None
    floor = scale * _HAR_PIVOT_RELATIVE_EPS
    aug = [[*row, xty[idx]] for idx, row in enumerate(xtx)]
    for col in range(_HAR_FEATURES):
        pivot_row = col
        for candidate in range(col + 1, _HAR_FEATURES):
            if abs(aug[candidate][col]) > abs(aug[pivot_row][col]):
                pivot_row = candidate
        if abs(aug[pivot_row][col]) <= floor:
            return None
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        for row_idx in range(_HAR_FEATURES):
            if row_idx == col:
                continue
            factor = aug[row_idx][col] / pivot
            for cell in range(col, _HAR_FEATURES + 1):
                aug[row_idx][cell] -= factor * aug[col][cell]
    beta = tuple(aug[i][_HAR_FEATURES] / aug[i][i] for i in range(_HAR_FEATURES))
    return beta if all(math.isfinite(val) for val in beta) else None


def fit_har_rv_ols(
    rows: Sequence[tuple[tuple[float, float, float], float]],
) -> HarRvCoefficients | None:
    """Fit direct-projection HAR-RV via normal equations on (lags, target) pairs."""
    if not rows:
        return None
    xtx = [[0.0] * _HAR_FEATURES for _ in range(_HAR_FEATURES)]
    xty = [0.0] * _HAR_FEATURES
    for lags, target in rows:
        design = (1.0, *lags)
        for i in range(_HAR_FEATURES):
            xty[i] += design[i] * target
            for j in range(_HAR_FEATURES):
                xtx[i][j] += design[i] * design[j]
    beta = _solve_har_normal_equations(xtx, xty)
    if beta is None:
        return None
    targets = [target for _lags, target in rows]
    mean = sum(targets) / len(targets)
    ss_tot = sum((val - mean) ** 2 for val in targets)
    ss_res = sum((target - predict_har_rv_variance(beta, lags)) ** 2 for lags, target in rows)
    return HarRvCoefficients(
        intercept=beta[0],
        beta_daily=beta[1],
        beta_weekly=beta[2],
        beta_monthly=beta[3],
        r_squared=(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 0.0,
        n_train=len(rows),
    )


def _scale_har_variance_series(
    series: Sequence[float], annualization_factor: int
) -> tuple[list[float] | None, HarRvStatus]:
    scaled: list[float] = []
    for value in series:
        number = float(value)
        if not math.isfinite(number):
            return (None, HarRvStatus.NON_FINITE_INPUT)
        if number < 0.0:
            return (None, HarRvStatus.NEGATIVE_VARIANCE_INPUT)
        scaled.append(number * float(annualization_factor))
    return (scaled, HarRvStatus.OK)


def _har_training_rows(
    series: Sequence[float], horizon_days: int
) -> list[tuple[tuple[float, float, float], float]]:
    rows: list[tuple[tuple[float, float, float], float]] = []
    for end in range(HAR_WINDOW_MONTHLY, len(series) - horizon_days + 1):
        window = series[end : end + horizon_days]
        rows.append((har_features_at(series, end), sum(window) / horizon_days))
    return rows


def _har_refusal(
    status: HarRvStatus,
    *,
    horizon_days: int,
    annualization_factor: int,
    n_observations: int,
    n_train: int = 0,
    coefficients: HarRvCoefficients | None = None,
) -> HarRvDirectForecast:
    return HarRvDirectForecast(
        status=status,
        horizon_days=horizon_days,
        annualization_factor=annualization_factor,
        forecast_annualized_variance=None,
        annualized_vol=None,
        coefficients=coefficients,
        n_train=n_train,
        n_observations=n_observations,
        target_start_session_offset=HAR_TARGET_START_SESSION_OFFSET,
        target_end_session_offset=HAR_TARGET_START_SESSION_OFFSET + horizon_days - 1,
    )


def forecast_har_rv_direct(
    daily_variance_series: Sequence[float],
    *,
    horizon_days: int,
    annualization_factor: int = 252,
    max_persistence: float = HAR_MAX_PERSISTENCE,
) -> HarRvDirectForecast:
    """Direct-projection OLS Corsi HAR-RV forecaster with stationarity & no-clamp refusal guards."""
    n_obs = len(daily_variance_series)
    if horizon_days < 1 or annualization_factor < 1:
        return _har_refusal(
            HarRvStatus.INVALID_HORIZON,
            horizon_days=horizon_days,
            annualization_factor=annualization_factor,
            n_observations=n_obs,
        )
    scaled, input_status = _scale_har_variance_series(daily_variance_series, annualization_factor)
    if scaled is None:
        return _har_refusal(
            input_status,
            horizon_days=horizon_days,
            annualization_factor=annualization_factor,
            n_observations=n_obs,
        )
    rows = _har_training_rows(scaled, horizon_days)
    if len(rows) < min_har_training_rows(horizon_days):
        return _har_refusal(
            HarRvStatus.INSUFFICIENT_HISTORY,
            horizon_days=horizon_days,
            annualization_factor=annualization_factor,
            n_observations=n_obs,
            n_train=len(rows),
        )
    coefficients = fit_har_rv_ols(rows)
    if coefficients is None:
        return _har_refusal(
            HarRvStatus.DEGENERATE_DESIGN,
            horizon_days=horizon_days,
            annualization_factor=annualization_factor,
            n_observations=n_obs,
            n_train=len(rows),
        )
    if not 0.0 <= coefficients.persistence < max_persistence:
        return _har_refusal(
            HarRvStatus.NON_STATIONARY,
            horizon_days=horizon_days,
            annualization_factor=annualization_factor,
            n_observations=n_obs,
            n_train=len(rows),
            coefficients=coefficients,
        )
    beta = (
        coefficients.intercept,
        coefficients.beta_daily,
        coefficients.beta_weekly,
        coefficients.beta_monthly,
    )
    variance = predict_har_rv_variance(beta, har_features_at(scaled, len(scaled)))
    if not math.isfinite(variance) or variance <= 0.0:
        return _har_refusal(
            HarRvStatus.NON_POSITIVE_FORECAST,
            horizon_days=horizon_days,
            annualization_factor=annualization_factor,
            n_observations=n_obs,
            n_train=len(rows),
            coefficients=coefficients,
        )
    return HarRvDirectForecast(
        status=HarRvStatus.OK,
        horizon_days=horizon_days,
        annualization_factor=annualization_factor,
        forecast_annualized_variance=variance,
        annualized_vol=math.sqrt(variance),
        coefficients=coefficients,
        n_train=len(rows),
        n_observations=n_obs,
        target_start_session_offset=HAR_TARGET_START_SESSION_OFFSET,
        target_end_session_offset=HAR_TARGET_START_SESSION_OFFSET + horizon_days - 1,
    )


def verify_har_rv_forward_projection(
    daily_variance_series: Sequence[float],
    *,
    forecast: HarRvDirectForecast,
    published_annualized_vol: float,
    horizon_days: int,
) -> HarRvProvenanceCheck:
    """Verify a published forward vol equals the OLS projection of its declared forward target."""
    if forecast.status is not HarRvStatus.OK:
        return HarRvProvenanceCheck(HarRvProvenanceStatus.FORECAST_NOT_OK, None, None, None)
    coefficients = forecast.coefficients
    if coefficients is None:
        return HarRvProvenanceCheck(HarRvProvenanceStatus.NO_COEFFICIENTS, None, None, None)
    if forecast.horizon_days != horizon_days:
        return HarRvProvenanceCheck(HarRvProvenanceStatus.HORIZON_MISMATCH, None, None, None)
    start = forecast.target_start_session_offset
    end = forecast.target_end_session_offset
    if horizon_days < 1 or start < 1 or end - start + 1 != horizon_days:
        return HarRvProvenanceCheck(HarRvProvenanceStatus.TARGET_NOT_FORWARD, None, None, None)
    scaled, _ = _scale_har_variance_series(daily_variance_series, forecast.annualization_factor)
    if scaled is None or len(scaled) <= HAR_WINDOW_MONTHLY:
        return HarRvProvenanceCheck(HarRvProvenanceStatus.SERIES_UNUSABLE, None, None, None)
    beta = (
        coefficients.intercept,
        coefficients.beta_daily,
        coefficients.beta_weekly,
        coefficients.beta_monthly,
    )
    variance = predict_har_rv_variance(beta, har_features_at(scaled, len(scaled)))
    reproduced = math.sqrt(variance) if math.isfinite(variance) and variance > 0.0 else None
    denom = max(abs(published_annualized_vol), reproduced) if reproduced is not None else 0.0
    rel_err = (
        abs(reproduced - published_annualized_vol) / denom
        if reproduced is not None and denom > 0.0
        else None
    )
    if reproduced is None or rel_err is None or rel_err > _HAR_REPRODUCTION_RELATIVE_EPS:
        return HarRvProvenanceCheck(
            HarRvProvenanceStatus.VALUE_NOT_REPRODUCIBLE, reproduced, rel_err, None
        )
    rows = [
        (
            har_features_at(scaled, idx),
            sum(scaled[idx - 1 + start : idx + end]) / (end - start + 1),
        )
        for idx in range(HAR_WINDOW_MONTHLY, len(scaled) - end + 1)
    ]
    if not rows or len(rows) != forecast.n_train:
        return HarRvProvenanceCheck(
            HarRvProvenanceStatus.TRAIN_SAMPLE_MISMATCH, reproduced, rel_err, None
        )
    residuals = [target - predict_har_rv_variance(beta, lags) for lags, target in rows]
    res_norm = math.sqrt(sum(v * v for v in residuals))
    if res_norm <= 0.0:
        return HarRvProvenanceCheck(HarRvProvenanceStatus.OK, reproduced, rel_err, 0.0)
    worst = 0.0
    for col_idx in range(_HAR_FEATURES):
        col = [(1.0, *lags)[col_idx] for lags, _target in rows]
        col_norm = math.sqrt(sum(v * v for v in col))
        if col_norm <= 0.0:
            return HarRvProvenanceCheck(
                HarRvProvenanceStatus.TRAIN_SAMPLE_MISMATCH, reproduced, rel_err, None
            )
        inner = sum(c * r for c, r in zip(col, residuals, strict=True))
        worst = max(worst, abs(inner) / (col_norm * res_norm))
    if math.isnan(worst) or worst > _HAR_ORTHOGONALITY_COSINE_EPS:
        return HarRvProvenanceCheck(
            HarRvProvenanceStatus.TARGET_NOT_ORTHOGONAL, reproduced, rel_err, worst
        )
    return HarRvProvenanceCheck(HarRvProvenanceStatus.OK, reproduced, rel_err, worst)
