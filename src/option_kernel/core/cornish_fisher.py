"""Cornish-Fisher four-moment tail quantile expansion with monotonicity refusal.

Adjusts standard-normal tail quantiles for skewness and excess kurtosis:

    z_cf = z + (z^2 - 1) * S / 6 + (z^3 - 3z) * K / 24 - (2z^3 - 5z) * S^2 / 36

Checks strict monotonicity across ``[-3.5, 3.5]`` and refuses with
``TailStatus.NON_MONOTONE_EXPANSION`` when large skew/kurtosis folds the
polynomial instead of emitting inverted quantiles.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.statistics import (
    all_squarable,
    normal_ppf,
    quantile,
    sample_excess_kurtosis,
    sample_mean,
    sample_skewness,
    sample_variance_ddof,
)

MIN_MOMENT_OBSERVATIONS: Final[int] = 60
_ABSOLUTE_MIN_MOMENT_OBSERVATIONS: Final[int] = 4
_MONOTONE_Z_MIN: Final[float] = -3.5
_MONOTONE_Z_MAX: Final[float] = 3.5
_MONOTONE_STEPS: Final[int] = 141


class TailMethod(StrEnum):
    """Quantile estimator label."""

    NORMAL = "normal"
    CORNISH_FISHER = "cornish_fisher"
    HISTORICAL = "historical"


class TailStatus(StrEnum):
    """Typed outcome — degenerate or non-monotone inputs never raise."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    NON_FINITE_INPUT = "non_finite_input"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    DEGENERATE_SERIES = "degenerate_series"
    INVALID_LEVEL = "invalid_level"
    NON_MONOTONE_EXPANSION = "non_monotone_expansion"


def cornish_fisher_z(*, z: float, skewness: float, excess_kurtosis: float) -> float:
    """Adjust a standard normal quantile for skewness and excess kurtosis."""
    z2 = z * z
    z3 = z2 * z
    return (
        z
        + (z2 - 1.0) * skewness / 6.0
        + (z3 - 3.0 * z) * excess_kurtosis / 24.0
        - (2.0 * z3 - 5.0 * z) * skewness * skewness / 36.0
    )


def expansion_is_monotone(*, skewness: float, excess_kurtosis: float) -> bool:
    """Return True when ``cornish_fisher_z`` is strictly increasing on ``[-3.5, 3.5]``."""
    step = (_MONOTONE_Z_MAX - _MONOTONE_Z_MIN) / (_MONOTONE_STEPS - 1)
    previous = cornish_fisher_z(
        z=_MONOTONE_Z_MIN,
        skewness=skewness,
        excess_kurtosis=excess_kurtosis,
    )
    for index in range(1, _MONOTONE_STEPS):
        current = cornish_fisher_z(
            z=_MONOTONE_Z_MIN + index * step,
            skewness=skewness,
            excess_kurtosis=excess_kurtosis,
        )
        if current <= previous:
            return False
        previous = current
    return True


def _opt_float(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


@dataclass(frozen=True, slots=True)
class CornishFisherResult:
    """Positive-loss VaR estimated via normal, Cornish-Fisher, and empirical quantiles."""

    status: TailStatus
    level: float
    normal_var: float | None
    cornish_fisher_var: float | None
    historical_var: float | None
    skewness: float | None
    excess_kurtosis: float | None
    is_monotone: bool
    n_observations: int
    monotone_band: tuple[float, float]

    @property
    def normal_understatement(self) -> float | None:
        if self.cornish_fisher_var is None or self.normal_var is None or self.normal_var <= 0.0:
            return None
        return self.cornish_fisher_var / self.normal_var

    @property
    def historical_gap(self) -> float | None:
        if (
            self.cornish_fisher_var is None
            or self.historical_var is None
            or self.historical_var <= 0.0
        ):
            return None
        return self.cornish_fisher_var / self.historical_var

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "level": float(self.level),
            "normal_var": _opt_float(self.normal_var),
            "cornish_fisher_var": _opt_float(self.cornish_fisher_var),
            "historical_var": _opt_float(self.historical_var),
            "normal_understatement": _opt_float(self.normal_understatement),
            "historical_gap": _opt_float(self.historical_gap),
            "skewness": _opt_float(self.skewness),
            "excess_kurtosis": _opt_float(self.excess_kurtosis),
            "is_monotone": bool(self.is_monotone),
            "n_observations": int(self.n_observations),
            "monotone_band": [float(value) for value in self.monotone_band],
        }


def _failed_cf(
    status: TailStatus,
    *,
    level: float,
    n_observations: int,
    skewness: float | None = None,
    excess_kurtosis: float | None = None,
    is_monotone: bool = False,
) -> CornishFisherResult:
    return CornishFisherResult(
        status=status,
        level=level,
        normal_var=None,
        cornish_fisher_var=None,
        historical_var=None,
        skewness=skewness,
        excess_kurtosis=excess_kurtosis,
        is_monotone=is_monotone,
        n_observations=n_observations,
        monotone_band=(_MONOTONE_Z_MIN, _MONOTONE_Z_MAX),
    )


def _sample_fault(
    values: Sequence[float],
    level: float,
    min_observations: int,
) -> TailStatus | None:
    if not values:
        return TailStatus.EMPTY_INPUT
    if not 0.0 < level < 0.5:
        return TailStatus.INVALID_LEVEL
    if not all_squarable(values):
        return TailStatus.NON_FINITE_INPUT
    if len(values) < max(_ABSOLUTE_MIN_MOMENT_OBSERVATIONS, min_observations):
        return TailStatus.INSUFFICIENT_OBSERVATIONS
    return None


def tail_quantiles(
    returns: Sequence[float],
    *,
    level: float = 0.01,
    min_observations: int = MIN_MOMENT_OBSERVATIONS,
) -> CornishFisherResult:
    """Estimate the positive-loss ``level`` tail quantile three ways without raising."""
    fault = _sample_fault(returns, level, min_observations)
    if fault is not None:
        return _failed_cf(fault, level=level, n_observations=len(returns))

    values = [float(value) for value in returns]
    mean = sample_mean(values)
    variance = sample_variance_ddof(values, ddof=1)
    if variance <= 0.0:
        return _failed_cf(TailStatus.DEGENERATE_SERIES, level=level, n_observations=len(values))
    sigma = math.sqrt(variance)
    skewness = sample_skewness(values)
    kurtosis = sample_excess_kurtosis(values)
    if not (math.isfinite(skewness) and math.isfinite(kurtosis)):
        return _failed_cf(TailStatus.DEGENERATE_SERIES, level=level, n_observations=len(values))

    monotone = expansion_is_monotone(skewness=skewness, excess_kurtosis=kurtosis)
    z = normal_ppf(level)
    normal_var = -(mean + z * sigma)
    historical_var = -quantile(sorted(values), level)
    if not monotone:
        return _failed_cf(
            TailStatus.NON_MONOTONE_EXPANSION,
            level=level,
            n_observations=len(values),
            skewness=skewness,
            excess_kurtosis=kurtosis,
            is_monotone=False,
        )
    z_cf = cornish_fisher_z(z=z, skewness=skewness, excess_kurtosis=kurtosis)
    return CornishFisherResult(
        status=TailStatus.OK,
        level=level,
        normal_var=normal_var,
        cornish_fisher_var=-(mean + z_cf * sigma),
        historical_var=historical_var,
        skewness=skewness,
        excess_kurtosis=kurtosis,
        is_monotone=True,
        n_observations=len(values),
        monotone_band=(_MONOTONE_Z_MIN, _MONOTONE_Z_MAX),
    )


__all__ = [
    "MIN_MOMENT_OBSERVATIONS",
    "CornishFisherResult",
    "TailMethod",
    "TailStatus",
    "cornish_fisher_z",
    "expansion_is_monotone",
    "tail_quantiles",
]
