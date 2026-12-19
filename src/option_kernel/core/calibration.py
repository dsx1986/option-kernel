"""Probability calibration diagnostics: Murphy Brier decomposition & reliability curves.

Pure-Python evaluation separating calibration from discrimination:
- ``brier_decomposition`` splits ``Brier = Reliability - Resolution + Uncertainty``
  and reports ``residual`` explicitly when forecasts are continuous on a bin grid.
- ``reliability_curve`` reports count-weighted ECE, bin counts, well-populated
  coverage share, and net miscalibration direction.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

DEFAULT_BIN_COUNT: Final[int] = 10
MIN_CALIBRATION_OBSERVATIONS: Final[int] = 50
DEFAULT_MIN_BIN_COUNT: Final[int] = 10
_IDENTITY_TOLERANCE: Final[float] = 1e-9


def _opt_float(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


class CalibrationStatus(StrEnum):
    """Typed outcome for probability calibration evaluation."""

    OK = "ok"
    INVALID_CONFIGURATION = "invalid_configuration"
    EMPTY_INPUT = "empty_input"
    LENGTH_MISMATCH = "length_mismatch"
    NON_FINITE_INPUT = "non_finite_input"
    FORECAST_OUT_OF_RANGE = "forecast_out_of_range"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    DEGENERATE_OUTCOMES = "degenerate_outcomes"
    INVALID_BINS = "invalid_bins"


def _value_fault(
    forecasts: Sequence[float],
    *,
    min_observations: int,
) -> CalibrationStatus | None:
    values = [float(value) for value in forecasts]
    if any(not math.isfinite(value) for value in values):
        return CalibrationStatus.NON_FINITE_INPUT
    if any(value < 0.0 or value > 1.0 for value in values):
        return CalibrationStatus.FORECAST_OUT_OF_RANGE
    if len(values) < max(2, min_observations):
        return CalibrationStatus.INSUFFICIENT_OBSERVATIONS
    return None


def sample_fault(
    forecasts: Sequence[float],
    outcomes: Sequence[bool],
    *,
    n_bins: int,
    min_observations: int,
) -> CalibrationStatus | None:
    """Return the first validation fault for paired forecasts and binary outcomes."""
    if min_observations < 2:
        return CalibrationStatus.INVALID_CONFIGURATION
    if n_bins < 2:
        return CalibrationStatus.INVALID_BINS
    if not forecasts or not outcomes:
        return CalibrationStatus.EMPTY_INPUT
    if len(forecasts) != len(outcomes):
        return CalibrationStatus.LENGTH_MISMATCH
    return _value_fault(forecasts, min_observations=min_observations)


@dataclass(frozen=True, slots=True)
class BrierDecomposition:
    """Murphy (1973) decomposition of Brier score into reliability/resolution/uncertainty."""

    status: CalibrationStatus
    brier: float | None
    reliability: float | None
    resolution: float | None
    uncertainty: float | None
    residual: float | None
    base_rate: float | None
    n_observations: int
    n_bins: int
    n_populated_bins: int

    @property
    def is_ok(self) -> bool:
        return self.status is CalibrationStatus.OK

    @property
    def skill_vs_base_rate(self) -> float | None:
        if self.brier is None or not self.uncertainty:
            return None
        return 1.0 - self.brier / self.uncertainty

    @property
    def is_informative(self) -> bool:
        skill = self.skill_vs_base_rate
        return self.is_ok and skill is not None and skill > 0.0

    @property
    def identity_holds(self) -> bool:
        if self.residual is None or self.brier is None:
            return False
        return abs(self.residual) <= _IDENTITY_TOLERANCE * max(abs(self.brier), 1.0)

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "brier": _opt_float(self.brier),
            "reliability": _opt_float(self.reliability),
            "resolution": _opt_float(self.resolution),
            "uncertainty": _opt_float(self.uncertainty),
            "residual": _opt_float(self.residual),
            "skill_vs_base_rate": _opt_float(self.skill_vs_base_rate),
            "base_rate": _opt_float(self.base_rate),
            "is_informative": bool(self.is_informative),
            "identity_holds": bool(self.identity_holds),
            "n_observations": int(self.n_observations),
            "n_bins": int(self.n_bins),
            "n_populated_bins": int(self.n_populated_bins),
        }


def _failed_brier(
    status: CalibrationStatus,
    *,
    n_observations: int,
    n_bins: int,
) -> BrierDecomposition:
    return BrierDecomposition(
        status=status,
        brier=None,
        reliability=None,
        resolution=None,
        uncertainty=None,
        residual=None,
        base_rate=None,
        n_observations=n_observations,
        n_bins=n_bins,
        n_populated_bins=0,
    )


def brier_decomposition(
    *,
    forecasts: Sequence[float],
    outcomes: Sequence[bool],
    n_bins: int = DEFAULT_BIN_COUNT,
    min_observations: int = MIN_CALIBRATION_OBSERVATIONS,
) -> BrierDecomposition:
    """Compute Brier score and Murphy reliability/resolution/uncertainty split."""
    fault = sample_fault(
        forecasts,
        outcomes,
        n_bins=n_bins,
        min_observations=min_observations,
    ) or (
        CalibrationStatus.DEGENERATE_OUTCOMES
        if len({bool(value) for value in outcomes}) < 2
        else None
    )
    if fault is not None:
        return _failed_brier(fault, n_observations=len(forecasts), n_bins=n_bins)

    values = [float(value) for value in forecasts]
    events = [1.0 if bool(value) else 0.0 for value in outcomes]
    count = len(values)
    base_rate = math.fsum(events) / count
    brier = math.fsum((val - evt) ** 2 for val, evt in zip(values, events, strict=True)) / count
    sums: dict[int, tuple[int, float, float]] = {}
    for val, evt in zip(values, events, strict=True):
        idx = min(n_bins - 1, int(val * n_bins))
        prior = sums.get(idx, (0, 0.0, 0.0))
        sums[idx] = (prior[0] + 1, prior[1] + val, prior[2] + evt)
    reliability = (
        math.fsum(size * (f_sum / size - e_sum / size) ** 2 for size, f_sum, e_sum in sums.values())
        / count
    )
    resolution = (
        math.fsum(size * (e_sum / size - base_rate) ** 2 for size, _f_sum, e_sum in sums.values())
        / count
    )
    uncertainty = base_rate * (1.0 - base_rate)
    return BrierDecomposition(
        status=CalibrationStatus.OK,
        brier=brier,
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
        residual=brier - (reliability - resolution + uncertainty),
        base_rate=base_rate,
        n_observations=count,
        n_bins=n_bins,
        n_populated_bins=len(sums),
    )


class CurveDirection(StrEnum):
    """Net direction of miscalibration across well-populated bins."""

    OVERCONFIDENT = "overconfident"
    UNDERCONFIDENT = "underconfident"
    BALANCED = "balanced"


@dataclass(frozen=True, slots=True)
class ReliabilityPoint:
    """One bin of a reliability curve."""

    lower_edge: float
    upper_edge: float
    mean_forecast: float
    observed_frequency: float
    count: int

    @property
    def gap(self) -> float:
        return self.observed_frequency - self.mean_forecast

    def to_payload(self) -> dict[str, object]:
        return {
            "lower_edge": float(self.lower_edge),
            "upper_edge": float(self.upper_edge),
            "mean_forecast": float(self.mean_forecast),
            "observed_frequency": float(self.observed_frequency),
            "gap": float(self.gap),
            "count": int(self.count),
        }


@dataclass(frozen=True, slots=True)
class ReliabilityCurve:
    """Binned reliability curve with count-weighted ECE and coverage diagnostics."""

    status: CalibrationStatus
    points: tuple[ReliabilityPoint, ...]
    expected_calibration_error: float | None
    n_observations: int
    min_bin_count: int

    @property
    def is_ok(self) -> bool:
        return self.status is CalibrationStatus.OK

    @property
    def well_populated_bins(self) -> int:
        return sum(1 for point in self.points if point.count >= self.min_bin_count)

    @property
    def coverage_fraction(self) -> float | None:
        if self.n_observations <= 0:
            return None
        return (
            sum(point.count for point in self.points if point.count >= self.min_bin_count)
            / self.n_observations
        )

    @property
    def direction(self) -> CurveDirection:
        readable = [point for point in self.points if point.count >= self.min_bin_count]
        total = sum(point.count for point in readable)
        if not readable or total <= 0:
            return CurveDirection.BALANCED
        weighted = math.fsum(point.count * point.gap for point in readable) / total
        if weighted > 0.01:
            return CurveDirection.UNDERCONFIDENT
        if weighted < -0.01:
            return CurveDirection.OVERCONFIDENT
        return CurveDirection.BALANCED

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "points": [point.to_payload() for point in self.points],
            "expected_calibration_error": _opt_float(self.expected_calibration_error),
            "well_populated_bins": int(self.well_populated_bins),
            "coverage_fraction": _opt_float(self.coverage_fraction),
            "direction": str(self.direction),
            "n_observations": int(self.n_observations),
            "min_bin_count": int(self.min_bin_count),
        }


def _failed_curve(
    status: CalibrationStatus,
    *,
    n_observations: int,
    min_bin_count: int,
) -> ReliabilityCurve:
    return ReliabilityCurve(
        status=status,
        points=(),
        expected_calibration_error=None,
        n_observations=n_observations,
        min_bin_count=min_bin_count,
    )


def reliability_curve(
    *,
    forecasts: Sequence[float],
    outcomes: Sequence[bool],
    n_bins: int = DEFAULT_BIN_COUNT,
    min_bin_count: int = DEFAULT_MIN_BIN_COUNT,
    min_observations: int = MIN_CALIBRATION_OBSERVATIONS,
) -> ReliabilityCurve:
    """Compute binned reliability curve and count-weighted Expected Calibration Error."""
    if min_bin_count < 1:
        return _failed_curve(
            CalibrationStatus.INVALID_CONFIGURATION,
            n_observations=len(forecasts),
            min_bin_count=min_bin_count,
        )
    fault = sample_fault(
        forecasts,
        outcomes,
        n_bins=n_bins,
        min_observations=min_observations,
    )
    if fault is not None:
        return _failed_curve(fault, n_observations=len(forecasts), min_bin_count=min_bin_count)

    values = [float(value) for value in forecasts]
    buckets: dict[int, list[tuple[float, float]]] = {}
    for val, outcome in zip(values, outcomes, strict=True):
        idx = min(n_bins - 1, int(val * n_bins))
        buckets.setdefault(idx, []).append((val, 1.0 if outcome else 0.0))

    points = tuple(
        ReliabilityPoint(
            lower_edge=idx / n_bins,
            upper_edge=(idx + 1) / n_bins,
            mean_forecast=math.fsum(pair[0] for pair in rows) / len(rows),
            observed_frequency=math.fsum(pair[1] for pair in rows) / len(rows),
            count=len(rows),
        )
        for idx, rows in sorted(buckets.items())
    )
    return ReliabilityCurve(
        status=CalibrationStatus.OK,
        points=points,
        expected_calibration_error=math.fsum(point.count * abs(point.gap) for point in points)
        / len(values),
        n_observations=len(values),
        min_bin_count=min_bin_count,
    )


__all__ = [
    "DEFAULT_BIN_COUNT",
    "DEFAULT_MIN_BIN_COUNT",
    "MIN_CALIBRATION_OBSERVATIONS",
    "BrierDecomposition",
    "CalibrationStatus",
    "CurveDirection",
    "ReliabilityCurve",
    "ReliabilityPoint",
    "brier_decomposition",
    "reliability_curve",
    "sample_fault",
]
