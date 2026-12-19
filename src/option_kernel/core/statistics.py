"""Pure-Python distribution primitives, sample moments, and Deflated Sharpe Ratio.

Zero SciPy/NumPy dependency:
- ``normal_ppf`` uses Acklam (2003) refined by one Halley step against
  ``core.pricing.norm_cdf`` / ``norm_pdf``.
- ``deflated_sharpe_ratio`` applies a Bailey & Lopez de Prado style
  multiple-testing hurdle with skewness/kurtosis variance adjustment.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.pricing import norm_cdf, norm_pdf

SAFE_SQUARE_MAGNITUDE: Final[float] = math.sqrt(sys.float_info.max)
_MIN_SKEWNESS_SAMPLES: Final[int] = 3
_MIN_KURTOSIS_SAMPLES: Final[int] = 4
_MIN_VARIANCE_TERM: Final[float] = 1.0e-12

_ACKLAM_A: Final[tuple[float, ...]] = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_ACKLAM_B: Final[tuple[float, ...]] = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_ACKLAM_C: Final[tuple[float, ...]] = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_ACKLAM_D: Final[tuple[float, ...]] = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)
_ACKLAM_LOW: Final[float] = 0.02425

REASON_OK: Final[str] = "ok"
REASON_INVALID_SHARPE: Final[str] = "invalid_sharpe"
REASON_INVALID_TRIAL_COUNT: Final[str] = "invalid_trial_count"
REASON_INSUFFICIENT_OBSERVATIONS: Final[str] = "insufficient_observations"
REASON_INVALID_MOMENTS: Final[str] = "invalid_moments"


def _horner(coefficients: tuple[float, ...], value: float) -> float:
    total = 0.0
    for coefficient in coefficients:
        total = total * value + coefficient
    return total


def _acklam_tail(q: float) -> float:
    return _horner(_ACKLAM_C, q) / (_horner(_ACKLAM_D, q) * q + 1.0)


def normal_ppf(probability: float) -> float:
    """Return ``Phi^-1(probability)`` for ``probability`` strictly in ``(0, 1)``."""
    if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
        return float("nan")
    if probability <= 0.0:
        return float("-inf")
    if probability >= 1.0:
        return float("inf")

    if probability < _ACKLAM_LOW:
        estimate = _acklam_tail(math.sqrt(-2.0 * math.log(probability)))
    elif probability > 1.0 - _ACKLAM_LOW:
        estimate = -_acklam_tail(math.sqrt(-2.0 * math.log(1.0 - probability)))
    else:
        q = probability - 0.5
        r = q * q
        estimate = (_horner(_ACKLAM_A, r) * q) / (_horner(_ACKLAM_B, r) * r + 1.0)

    error = norm_cdf(estimate) - probability
    density = norm_pdf(estimate)
    if density > 0.0:
        step = error / density
        estimate -= step / (1.0 + 0.5 * estimate * step)
    return float(estimate)


def quantile(ordered: Sequence[float], position: float) -> float:
    """Linear-interpolated quantile of a pre-sorted ascending sequence."""
    if not ordered:
        return float("nan")
    if len(ordered) == 1:
        return float(ordered[0])
    index = position * (len(ordered) - 1)
    lower = math.floor(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def all_squarable(values: Sequence[float]) -> bool:
    """Return True when every value is finite and small enough to square safely."""
    return all(math.isfinite(float(v)) and abs(float(v)) <= SAFE_SQUARE_MAGNITUDE for v in values)


def sample_mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean via ``math.fsum``, or ``nan`` if empty."""
    if not values:
        return float("nan")
    return math.fsum(values) / len(values)


def sample_variance_ddof(values: Sequence[float], *, ddof: int = 1) -> float:
    """Return sample variance with ``ddof`` degrees of freedom removed."""
    count = len(values)
    if count - ddof < 1:
        return float("nan")
    mean = sample_mean(values)
    return math.fsum((value - mean) ** 2 for value in values) / (count - ddof)


def sample_skewness(values: Sequence[float]) -> float:
    """Return population (biased, ``g1``) skewness."""
    count = len(values)
    if count < _MIN_SKEWNESS_SAMPLES:
        return float("nan")
    mean = sample_mean(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / count
    if variance <= 0.0:
        return float("nan")
    third = math.fsum((value - mean) ** 3 for value in values) / count
    return third / (variance**1.5)


def sample_excess_kurtosis(values: Sequence[float]) -> float:
    """Return population excess kurtosis (``g2``, normal maps to ``0.0``)."""
    count = len(values)
    if count < _MIN_KURTOSIS_SAMPLES:
        return float("nan")
    mean = sample_mean(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / count
    if variance <= 0.0:
        return float("nan")
    fourth = math.fsum((value - mean) ** 4 for value in values) / count
    return fourth / (variance**2) - 3.0


def welch_z(
    *,
    mean_a: float,
    variance_a: float,
    count_a: int,
    mean_b: float,
    variance_b: float,
    count_b: int,
) -> float | None:
    """Welch two-sample z-statistic from summary moments, or ``None`` if degenerate."""
    if count_a <= 0 or count_b <= 0:
        return None
    if not all(math.isfinite(v) for v in (mean_a, mean_b, variance_a, variance_b)):
        return None
    pooled = variance_a / count_a + variance_b / count_b
    if pooled <= 0.0:
        return None
    return (mean_a - mean_b) / math.sqrt(pooled)


class DeflatedSharpeStatus(StrEnum):
    """Typed status codes for Deflated Sharpe Ratio calculations."""

    OK = "ok"
    INVALID_SHARPE = "invalid_sharpe"
    INVALID_TRIAL_COUNT = "invalid_trial_count"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    INVALID_MOMENTS = "invalid_moments"


@dataclass(frozen=True, slots=True)
class DeflatedSharpeInputs:
    """Inputs required to deflate an observed out-of-sample Sharpe ratio."""

    observed_sharpe: float
    n_trials: int
    n_observations: int
    skewness: float = 0.0
    kurtosis: float = 3.0


@dataclass(frozen=True, slots=True)
class DeflatedSharpeResult:
    """Typed DSR probability in ``[0, 1]`` plus hurdle and standard error."""

    status: DeflatedSharpeStatus
    reason_code: str
    deflated_sharpe_ratio: float | None
    benchmark_sharpe: float | None
    standard_error: float | None
    z_score: float | None


def _empty_dsr(status: DeflatedSharpeStatus, reason: str) -> DeflatedSharpeResult:
    return DeflatedSharpeResult(
        status=status,
        reason_code=reason,
        deflated_sharpe_ratio=None,
        benchmark_sharpe=None,
        standard_error=None,
        z_score=None,
    )


def _trial_benchmark_sharpe(*, n_trials: int, n_observations: int) -> float:
    if n_trials <= 1:
        return 0.0
    return math.sqrt(2.0 * math.log(float(n_trials))) / math.sqrt(float(n_observations - 1))


def deflated_sharpe_ratio(inputs: DeflatedSharpeInputs) -> DeflatedSharpeResult:
    """Compute a bounded Bailey-Lopez de Prado Deflated Sharpe probability."""
    if not math.isfinite(inputs.observed_sharpe):
        return _empty_dsr(DeflatedSharpeStatus.INVALID_SHARPE, REASON_INVALID_SHARPE)
    if inputs.n_trials < 1:
        return _empty_dsr(DeflatedSharpeStatus.INVALID_TRIAL_COUNT, REASON_INVALID_TRIAL_COUNT)
    if inputs.n_observations < 2:
        return _empty_dsr(
            DeflatedSharpeStatus.INSUFFICIENT_OBSERVATIONS,
            REASON_INSUFFICIENT_OBSERVATIONS,
        )
    if not (math.isfinite(inputs.skewness) and math.isfinite(inputs.kurtosis)):
        return _empty_dsr(DeflatedSharpeStatus.INVALID_MOMENTS, REASON_INVALID_MOMENTS)

    variance_term = (
        1.0
        - inputs.skewness * inputs.observed_sharpe
        + ((inputs.kurtosis - 1.0) / 4.0) * (inputs.observed_sharpe**2)
    )
    if variance_term <= _MIN_VARIANCE_TERM:
        return _empty_dsr(DeflatedSharpeStatus.INVALID_MOMENTS, REASON_INVALID_MOMENTS)

    benchmark = _trial_benchmark_sharpe(
        n_trials=inputs.n_trials,
        n_observations=inputs.n_observations,
    )
    standard_error = math.sqrt(variance_term / float(inputs.n_observations - 1))
    z_score = (inputs.observed_sharpe - benchmark) / standard_error
    probability = min(max(norm_cdf(z_score), 0.0), 1.0)
    return DeflatedSharpeResult(
        status=DeflatedSharpeStatus.OK,
        reason_code=REASON_OK,
        deflated_sharpe_ratio=probability,
        benchmark_sharpe=benchmark,
        standard_error=standard_error,
        z_score=z_score,
    )


__all__ = [
    "REASON_INSUFFICIENT_OBSERVATIONS",
    "REASON_INVALID_MOMENTS",
    "REASON_INVALID_SHARPE",
    "REASON_INVALID_TRIAL_COUNT",
    "REASON_OK",
    "SAFE_SQUARE_MAGNITUDE",
    "DeflatedSharpeInputs",
    "DeflatedSharpeResult",
    "DeflatedSharpeStatus",
    "all_squarable",
    "deflated_sharpe_ratio",
    "normal_ppf",
    "quantile",
    "sample_excess_kurtosis",
    "sample_mean",
    "sample_skewness",
    "sample_variance_ddof",
    "welch_z",
]
