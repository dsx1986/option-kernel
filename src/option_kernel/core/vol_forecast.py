"""Volatility forecast verification: noisy RV proxy, Patton losses, MZ OLS & DM test.

Composes ``core.linalg.ordinary_least_squares``, ``core.sharpe_evidence`` HAC
standard errors, and ``core.statistics`` primitives:
- ``forward_realized_variance`` and Andersen-Bollerslev ``variance_r2_ceiling``.
- Patton (2011) robust variance losses (``MSE_VARIANCE``, ``QLIKE``) versus
  non-robust ``MSE_VOLATILITY``.
- Mincer-Zarnowitz unbiasedness & reaction slope with HAC standard errors.
- Diebold-Mariano equal-predictive-accuracy test with Harvey-Leybourne-Newbold
  small-sample adjustment and ``math.erfc`` tail p-values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from option_kernel.core.linalg import ordinary_least_squares
from option_kernel.core.sharpe_evidence import (
    NORMAL_KURTOSIS,
    HacStatus,
    newey_west_standard_error,
)
from option_kernel.core.statistics import all_squarable, sample_mean

_TWO_SIDED_95: Final[float] = 1.959963984540054
_TWO_SIDED_ALPHA: Final[float] = 0.05
_SQRT_TWO: Final[float] = math.sqrt(2.0)
MIN_VOL_CALIBRATION_OBSERVATIONS: Final[int] = 30
_ABSOLUTE_MIN_CALIBRATION_OBSERVATIONS: Final[int] = 3
MIN_COMPARISON_OBSERVATIONS: Final[int] = 30


def _opt_float(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


class ProxyStatus(StrEnum):
    """Typed outcome for forward realized-variance proxy construction."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_HORIZON = "invalid_horizon"
    INVALID_ANNUALIZATION_FACTOR = "invalid_annualization_factor"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    DEGENERATE_SERIES = "degenerate_series"


@dataclass(frozen=True, slots=True)
class ForwardVariance:
    """Strictly forward annualized realized variance aligned to forecast origins."""

    status: ProxyStatus
    origins: tuple[int, ...]
    values: tuple[float, ...]
    horizon: int
    annualization_factor: int

    @property
    def is_ok(self) -> bool:
        return self.status is ProxyStatus.OK

    @property
    def annualized_volatilities(self) -> tuple[float, ...]:
        return tuple(math.sqrt(value) for value in self.values)

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "n_windows": len(self.values),
            "horizon": int(self.horizon),
            "annualization_factor": int(self.annualization_factor),
            "mean_variance": _opt_float(
                math.fsum(self.values) / len(self.values) if self.values else None
            ),
        }


def _failed_proxy(status: ProxyStatus, *, horizon: int, factor: int) -> ForwardVariance:
    return ForwardVariance(
        status=status,
        origins=(),
        values=(),
        horizon=horizon,
        annualization_factor=factor,
    )


def forward_realized_variance(
    returns: Sequence[float],
    *,
    horizon: int,
    annualization_factor: int = 252,
) -> ForwardVariance:
    """Compute strictly forward realized variance over ``returns[t+1:t+1+horizon]``."""
    if not returns:
        return _failed_proxy(
            ProxyStatus.EMPTY_INPUT, horizon=max(0, horizon), factor=annualization_factor
        )
    if horizon < 1:
        return _failed_proxy(ProxyStatus.INVALID_HORIZON, horizon=0, factor=annualization_factor)
    if annualization_factor < 1:
        return _failed_proxy(
            ProxyStatus.INVALID_ANNUALIZATION_FACTOR,
            horizon=horizon,
            factor=annualization_factor,
        )
    if not all_squarable(returns):
        return _failed_proxy(
            ProxyStatus.NON_FINITE_INPUT, horizon=horizon, factor=annualization_factor
        )
    if len(returns) <= horizon:
        return _failed_proxy(
            ProxyStatus.INSUFFICIENT_OBSERVATIONS,
            horizon=horizon,
            factor=annualization_factor,
        )

    values: list[float] = []
    origins: list[int] = []
    try:
        scale = annualization_factor / horizon
        for origin in range(len(returns) - horizon):
            window = returns[origin + 1 : origin + 1 + horizon]
            realized = scale * math.fsum(float(v) * float(v) for v in window)
            if not math.isfinite(realized):
                return _failed_proxy(
                    ProxyStatus.NON_FINITE_INPUT,
                    horizon=horizon,
                    factor=annualization_factor,
                )
            values.append(realized)
            origins.append(origin)
    except (OverflowError, ValueError):
        return _failed_proxy(
            ProxyStatus.NON_FINITE_INPUT,
            horizon=horizon,
            factor=annualization_factor,
        )
    if not any(value > 0.0 for value in values):
        return _failed_proxy(
            ProxyStatus.DEGENERATE_SERIES,
            horizon=horizon,
            factor=annualization_factor,
        )
    return ForwardVariance(
        status=ProxyStatus.OK,
        origins=tuple(origins),
        values=tuple(values),
        horizon=horizon,
        annualization_factor=annualization_factor,
    )


def squared_return_noise_variance(
    *,
    horizon: int,
    return_kurtosis: float = NORMAL_KURTOSIS,
) -> float | None:
    """Relative variance ``(kurtosis - 1) / horizon`` of a realized-variance proxy."""
    if horizon < 1 or not math.isfinite(return_kurtosis) or return_kurtosis <= 1.0:
        return None
    return (return_kurtosis - 1.0) / horizon


def variance_r2_ceiling(
    *,
    coefficient_of_variation: float,
    proxy_noise_variance: float,
) -> float | None:
    """Andersen-Bollerslev upper bound on R^2 against a noisy realized proxy."""
    if not (
        math.isfinite(coefficient_of_variation)
        and math.isfinite(proxy_noise_variance)
        and coefficient_of_variation >= 0.0
        and proxy_noise_variance >= 0.0
    ):
        return None
    c2 = coefficient_of_variation * coefficient_of_variation
    denom = (1.0 + proxy_noise_variance) * c2 + proxy_noise_variance
    if denom <= 0.0:
        return None
    return c2 / denom


class ForecastLoss(StrEnum):
    """Volatility/variance forecast scoring loss."""

    MSE_VARIANCE = "mse_variance"
    QLIKE = "qlike"
    MSE_VOLATILITY = "mse_volatility"


class LossUnit(StrEnum):
    """Dimensional unit of ``ForecastScore.mean_loss`` given variance inputs."""

    ANNUALIZED_VARIANCE_SQUARED = "annualized_variance_squared"
    ANNUALIZED_VARIANCE = "annualized_variance"
    DIMENSIONLESS = "dimensionless"


_LOSS_UNITS: Final[Mapping[ForecastLoss, LossUnit]] = MappingProxyType(
    {
        ForecastLoss.MSE_VARIANCE: LossUnit.ANNUALIZED_VARIANCE_SQUARED,
        ForecastLoss.QLIKE: LossUnit.DIMENSIONLESS,
        ForecastLoss.MSE_VOLATILITY: LossUnit.ANNUALIZED_VARIANCE,
    }
)
ROBUST_LOSSES: Final[frozenset[ForecastLoss]] = frozenset(
    {ForecastLoss.MSE_VARIANCE, ForecastLoss.QLIKE}
)
_ABSOLUTE_SCALE_LOSSES: Final[frozenset[ForecastLoss]] = frozenset(
    {ForecastLoss.MSE_VARIANCE, ForecastLoss.MSE_VOLATILITY}
)


class ScoreStatus(StrEnum):
    """Typed outcome for variance forecast scoring."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    LENGTH_MISMATCH = "length_mismatch"
    NON_FINITE_INPUT = "non_finite_input"
    NON_POSITIVE_FORECAST = "non_positive_forecast"
    NEGATIVE_FORECAST = "negative_forecast"
    NEGATIVE_OUTCOME = "negative_outcome"
    NON_FINITE_LOSS = "non_finite_loss"


@dataclass(frozen=True, slots=True)
class ForecastScore:
    """Mean and per-observation loss tagged with Patton proxy-noise robustness."""

    status: ScoreStatus
    loss: ForecastLoss
    mean_loss: float | None
    losses: tuple[float, ...]
    n_observations: int

    @property
    def is_ok(self) -> bool:
        return self.status is ScoreStatus.OK

    @property
    def is_robust_to_proxy_noise(self) -> bool:
        return self.loss in ROBUST_LOSSES

    @property
    def has_absolute_scale(self) -> bool:
        return self.loss in _ABSOLUTE_SCALE_LOSSES

    @property
    def unit(self) -> LossUnit:
        return _LOSS_UNITS[self.loss]

    @property
    def lower_is_better(self) -> bool:
        return True

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "loss": str(self.loss),
            "unit": str(self.unit),
            "lower_is_better": bool(self.lower_is_better),
            "mean_loss": _opt_float(self.mean_loss),
            "n_observations": int(self.n_observations),
            "is_robust_to_proxy_noise": bool(self.is_robust_to_proxy_noise),
            "has_absolute_scale": bool(self.has_absolute_scale),
        }


def _failed_score(status: ScoreStatus, loss: ForecastLoss, count: int) -> ForecastScore:
    return ForecastScore(status=status, loss=loss, mean_loss=None, losses=(), n_observations=count)


def score_forecast(
    *,
    forecasts: Sequence[float],
    outcomes: Sequence[float],
    loss: ForecastLoss = ForecastLoss.QLIKE,
) -> ForecastScore:
    """Score paired variance forecasts against realized variance outcomes."""
    fault: ScoreStatus | None = None
    if not forecasts:
        fault = ScoreStatus.EMPTY_INPUT
    elif len(forecasts) != len(outcomes):
        fault = ScoreStatus.LENGTH_MISMATCH
    elif not all_squarable([*forecasts, *outcomes]):
        fault = ScoreStatus.NON_FINITE_INPUT
    elif any(value < 0.0 for value in forecasts):
        fault = ScoreStatus.NEGATIVE_FORECAST
    elif loss is ForecastLoss.QLIKE and any(value == 0.0 for value in forecasts):
        fault = ScoreStatus.NON_POSITIVE_FORECAST
    elif any(value < 0.0 for value in outcomes):
        fault = ScoreStatus.NEGATIVE_OUTCOME
    if fault is not None:
        return _failed_score(fault, loss, len(forecasts))

    losses: list[float] = []
    try:
        for raw_f, raw_y in zip(forecasts, outcomes, strict=True):
            f_val, y_val = float(raw_f), float(raw_y)
            if loss is ForecastLoss.MSE_VARIANCE:
                val = (y_val - f_val) ** 2
            elif loss is ForecastLoss.QLIKE:
                val = math.log(f_val) + y_val / f_val
            else:
                val = (math.sqrt(y_val) - math.sqrt(f_val)) ** 2
            if not math.isfinite(val):
                return _failed_score(ScoreStatus.NON_FINITE_LOSS, loss, len(forecasts))
            losses.append(val)
        mean_loss = sample_mean(losses)
    except (OverflowError, ValueError):
        return _failed_score(ScoreStatus.NON_FINITE_LOSS, loss, len(forecasts))
    if not math.isfinite(mean_loss):
        return _failed_score(ScoreStatus.NON_FINITE_LOSS, loss, len(forecasts))
    return ForecastScore(
        status=ScoreStatus.OK,
        loss=loss,
        mean_loss=mean_loss,
        losses=tuple(losses),
        n_observations=len(losses),
    )


class UnbiasedStatus(StrEnum):
    """Typed outcome for Mincer-Zarnowitz unbiasedness evaluation."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    LENGTH_MISMATCH = "length_mismatch"
    NON_FINITE_INPUT = "non_finite_input"
    NON_POSITIVE_FORECAST = "non_positive_forecast"
    NEGATIVE_OUTCOME = "negative_outcome"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    CONSTANT_FORECAST = "constant_forecast"
    INVALID_CRITICAL_VALUE = "invalid_critical_value"
    INVALID_LAG = "invalid_lag"
    HAC_FAILED = "hac_failed"


@dataclass(frozen=True, slots=True)
class VolCalibrationReport:
    """Mincer-Zarnowitz level bias and reaction slope with HAC standard errors."""

    status: UnbiasedStatus
    mean_bias: float | None
    mean_bias_standard_error: float | None
    slope: float | None
    slope_standard_error: float | None
    hac_lag: int
    n_observations: int
    critical_value: float

    @property
    def is_ok(self) -> bool:
        return self.status is UnbiasedStatus.OK

    @property
    def level_is_unbiased(self) -> bool | None:
        if self.mean_bias is None or self.mean_bias_standard_error is None:
            return None
        return abs(self.mean_bias) <= self.critical_value * self.mean_bias_standard_error

    @property
    def reaction_is_calibrated(self) -> bool | None:
        if self.slope is None or self.slope_standard_error is None:
            return None
        return abs(self.slope - 1.0) <= self.critical_value * self.slope_standard_error

    @property
    def direction(self) -> str | None:
        if self.slope is None or self.reaction_is_calibrated is None:
            return None
        if self.reaction_is_calibrated:
            return "calibrated"
        return "over_reacts" if self.slope < 1.0 else "under_reacts"

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "mean_bias": _opt_float(self.mean_bias),
            "mean_bias_standard_error": _opt_float(self.mean_bias_standard_error),
            "slope": _opt_float(self.slope),
            "slope_standard_error": _opt_float(self.slope_standard_error),
            "level_is_unbiased": self.level_is_unbiased,
            "reaction_is_calibrated": self.reaction_is_calibrated,
            "direction": self.direction,
            "hac_lag": int(self.hac_lag),
            "n_observations": int(self.n_observations),
            "critical_value": float(self.critical_value),
        }


def _failed_cal(status: UnbiasedStatus, *, count: int, critical: float) -> VolCalibrationReport:
    return VolCalibrationReport(
        status=status,
        mean_bias=None,
        mean_bias_standard_error=None,
        slope=None,
        slope_standard_error=None,
        hac_lag=0,
        n_observations=count,
        critical_value=critical,
    )


def _slope_se(
    forecasts: Sequence[float],
    residuals: Sequence[float],
    lag: int | None,
) -> tuple[float, int] | None:
    centre = sample_mean(list(forecasts))
    spread = math.fsum((value - centre) ** 2 for value in forecasts)
    if spread <= 0.0:
        return None
    scores = [(value - centre) * res for value, res in zip(forecasts, residuals, strict=True)]
    hac = newey_west_standard_error(scores, lag=lag)
    if hac.status is not HacStatus.OK or hac.standard_error is None:
        return None
    return len(scores) * hac.standard_error / spread, hac.lag


def assess_calibration(
    *,
    forecasts: Sequence[float],
    outcomes: Sequence[float],
    lag: int | None = None,
    critical_value: float = _TWO_SIDED_95,
    min_observations: int = MIN_VOL_CALIBRATION_OBSERVATIONS,
) -> VolCalibrationReport:
    """Evaluate Mincer-Zarnowitz level bias and reaction slope using HAC errors."""
    if not math.isfinite(critical_value) or critical_value <= 0.0:
        return _failed_cal(
            UnbiasedStatus.INVALID_CRITICAL_VALUE,
            count=len(forecasts),
            critical=critical_value,
        )
    if lag is not None and (lag < 0 or lag >= len(forecasts)):
        return _failed_cal(
            UnbiasedStatus.INVALID_LAG,
            count=len(forecasts),
            critical=critical_value,
        )
    fault: UnbiasedStatus | None = None
    if not forecasts:
        fault = UnbiasedStatus.EMPTY_INPUT
    elif len(forecasts) != len(outcomes):
        fault = UnbiasedStatus.LENGTH_MISMATCH
    elif not all_squarable([*forecasts, *outcomes]):
        fault = UnbiasedStatus.NON_FINITE_INPUT
    elif any(value <= 0.0 for value in forecasts):
        fault = UnbiasedStatus.NON_POSITIVE_FORECAST
    elif any(value < 0.0 for value in outcomes):
        fault = UnbiasedStatus.NEGATIVE_OUTCOME
    elif len(forecasts) < max(_ABSOLUTE_MIN_CALIBRATION_OBSERVATIONS, min_observations):
        fault = UnbiasedStatus.INSUFFICIENT_OBSERVATIONS
    if fault is not None:
        return _failed_cal(fault, count=len(forecasts), critical=critical_value)

    values = [float(v) for v in forecasts]
    realized = [float(v) for v in outcomes]
    solved = ordinary_least_squares(realized, [values], intercept=True)
    if solved is None:
        return _failed_cal(
            UnbiasedStatus.CONSTANT_FORECAST,
            count=len(values),
            critical=critical_value,
        )
    coefficients, residuals = solved
    slope_res = _slope_se(values, residuals, lag)
    bias_hac = newey_west_standard_error(
        [realized[idx] - values[idx] for idx in range(len(values))],
        lag=lag,
    )
    if slope_res is None or bias_hac.status is not HacStatus.OK:
        return _failed_cal(
            UnbiasedStatus.HAC_FAILED,
            count=len(values),
            critical=critical_value,
        )
    slope_error, hac_lag = slope_res
    return VolCalibrationReport(
        status=UnbiasedStatus.OK,
        mean_bias=sample_mean(realized) - sample_mean(values),
        mean_bias_standard_error=bias_hac.standard_error,
        slope=coefficients[1],
        slope_standard_error=slope_error,
        hac_lag=hac_lag,
        n_observations=len(values),
        critical_value=critical_value,
    )


class ComparisonStatus(StrEnum):
    """Typed outcome for Diebold-Mariano forecast comparison."""

    OK = "ok"
    SCORE_NOT_OK = "score_not_ok"
    LOSS_MISMATCH = "loss_mismatch"
    LENGTH_MISMATCH = "length_mismatch"
    INVALID_HORIZON = "invalid_horizon"
    INVALID_LAG = "invalid_lag"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    IDENTICAL_FORECASTS = "identical_forecasts"
    HAC_FAILED = "hac_failed"


@dataclass(frozen=True, slots=True)
class ComparisonReport:
    """Diebold-Mariano verdict with HLN small-sample correction and normal p-value."""

    status: ComparisonStatus
    loss: ForecastLoss
    mean_differential: float | None
    differential_standard_error: float | None
    statistic: float | None
    p_value: float | None
    horizon: int
    hac_lag: int
    n_observations: int

    @property
    def is_ok(self) -> bool:
        return self.status is ComparisonStatus.OK

    @property
    def is_robust_to_proxy_noise(self) -> bool:
        return self.loss in ROBUST_LOSSES

    @property
    def winner(self) -> str | None:
        if self.statistic is None or self.mean_differential is None or self.p_value is None:
            return None
        if self.p_value >= _TWO_SIDED_ALPHA:
            return "tie"
        return "first" if self.mean_differential < 0.0 else "second"

    @property
    def reference_distribution(self) -> str:
        return "normal_approximation"

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "loss": str(self.loss),
            "mean_differential": _opt_float(self.mean_differential),
            "differential_standard_error": _opt_float(self.differential_standard_error),
            "statistic": _opt_float(self.statistic),
            "p_value": _opt_float(self.p_value),
            "winner": self.winner,
            "reference_distribution": self.reference_distribution,
            "is_robust_to_proxy_noise": bool(self.is_robust_to_proxy_noise),
            "horizon": int(self.horizon),
            "hac_lag": int(self.hac_lag),
            "n_observations": int(self.n_observations),
        }


def harvey_leybourne_newbold_factor(*, n_observations: int, horizon: int) -> float | None:
    """Small-sample HLN adjustment factor for Diebold-Mariano statistic."""
    if n_observations < 2 or horizon < 1 or horizon >= n_observations:
        return None
    return math.sqrt(
        (n_observations + 1 - 2 * horizon + horizon * (horizon - 1) / n_observations)
        / n_observations
    )


def _failed_cmp(
    status: ComparisonStatus,
    *,
    loss: ForecastLoss,
    horizon: int,
    count: int,
) -> ComparisonReport:
    return ComparisonReport(
        status=status,
        loss=loss,
        mean_differential=None,
        differential_standard_error=None,
        statistic=None,
        p_value=None,
        horizon=horizon,
        hac_lag=0,
        n_observations=count,
    )


def compare_forecasts(
    *,
    first: ForecastScore,
    second: ForecastScore,
    horizon: int = 1,
    lag: int | None = None,
    min_observations: int = MIN_COMPARISON_OBSERVATIONS,
) -> ComparisonReport:
    """Run HAC Diebold-Mariano comparison with HLN correction and ``erfc`` p-value."""
    fault: ComparisonStatus | None = None
    if first.status is not ScoreStatus.OK or second.status is not ScoreStatus.OK:
        fault = ComparisonStatus.SCORE_NOT_OK
    elif first.loss is not second.loss:
        fault = ComparisonStatus.LOSS_MISMATCH
    elif len(first.losses) != len(second.losses):
        fault = ComparisonStatus.LENGTH_MISMATCH
    elif horizon < 1 or horizon >= len(first.losses):
        fault = ComparisonStatus.INVALID_HORIZON
    elif lag is not None and (lag < 0 or lag >= len(first.losses)):
        fault = ComparisonStatus.INVALID_LAG
    elif len(first.losses) < max(2, min_observations):
        fault = ComparisonStatus.INSUFFICIENT_OBSERVATIONS
    if fault is not None:
        return _failed_cmp(fault, loss=first.loss, horizon=horizon, count=len(first.losses))

    differential = [left - right for left, right in zip(first.losses, second.losses, strict=True)]
    if not any(value != 0.0 for value in differential):
        return _failed_cmp(
            ComparisonStatus.IDENTICAL_FORECASTS,
            loss=first.loss,
            horizon=horizon,
            count=len(differential),
        )
    hac = newey_west_standard_error(
        differential,
        lag=max(0, horizon - 1) if lag is None else lag,
    )
    correction = harvey_leybourne_newbold_factor(n_observations=len(differential), horizon=horizon)
    if (
        hac.status is not HacStatus.OK
        or hac.standard_error is None
        or hac.standard_error <= 0.0
        or correction is None
    ):
        return _failed_cmp(
            ComparisonStatus.HAC_FAILED,
            loss=first.loss,
            horizon=horizon,
            count=len(differential),
        )
    mean_diff = sample_mean(differential)
    statistic = correction * mean_diff / hac.standard_error
    return ComparisonReport(
        status=ComparisonStatus.OK,
        loss=first.loss,
        mean_differential=mean_diff,
        differential_standard_error=hac.standard_error,
        statistic=statistic,
        p_value=math.erfc(abs(statistic) / _SQRT_TWO),
        horizon=horizon,
        hac_lag=hac.lag,
        n_observations=len(differential),
    )


__all__ = [
    "MIN_COMPARISON_OBSERVATIONS",
    "MIN_VOL_CALIBRATION_OBSERVATIONS",
    "ROBUST_LOSSES",
    "ComparisonReport",
    "ComparisonStatus",
    "ForecastLoss",
    "ForecastScore",
    "ForwardVariance",
    "LossUnit",
    "ProxyStatus",
    "ScoreStatus",
    "UnbiasedStatus",
    "VolCalibrationReport",
    "assess_calibration",
    "compare_forecasts",
    "forward_realized_variance",
    "harvey_leybourne_newbold_factor",
    "score_forecast",
    "squared_return_noise_variance",
    "variance_r2_ceiling",
]
