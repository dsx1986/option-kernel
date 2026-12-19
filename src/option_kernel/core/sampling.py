"""Event-driven symmetric CUSUM filter and sampling information-concentration diagnostics.

Pure-Python module composing ``core.statistics.{quantile, sample_variance_ddof}``:
- ``cusum_events`` resets only the accumulator that fired, preserving reversal sensitivity
  and symmetry under series negation.
- ``information_concentration`` measures the share of total absolute move carried by the
  most active fraction of observations.
- ``compare_sampling`` compares event-driven vs. fixed-clock samplers at equalized budget.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.statistics import quantile, sample_variance_ddof

_MIN_OBSERVATIONS: Final[int] = 2
DEFAULT_SIGMA_MULTIPLE: Final[float] = 1.5


def _opt_float(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


def _safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0.0:
        return None
    if not (math.isfinite(numerator) and math.isfinite(denominator)):
        return None
    return numerator / denominator


class ThresholdBasis(StrEnum):
    """Unit basis for a CUSUM event threshold."""

    SIGMA_MULTIPLE = "sigma_multiple"
    ABSOLUTE = "absolute"


@dataclass(frozen=True, slots=True)
class CusumThreshold:
    """CUSUM trigger threshold paired with its measurement basis."""

    value: float
    basis: ThresholdBasis = ThresholdBasis.SIGMA_MULTIPLE

    def to_payload(self) -> dict[str, object]:
        return {"value": float(self.value), "basis": str(self.basis)}


def sigma_threshold(multiple: float = DEFAULT_SIGMA_MULTIPLE) -> CusumThreshold:
    """Create a threshold expressed as a multiple of series sample sigma."""
    return CusumThreshold(value=multiple, basis=ThresholdBasis.SIGMA_MULTIPLE)


def absolute_threshold(value: float) -> CusumThreshold:
    """Create a threshold expressed directly in series units."""
    return CusumThreshold(value=value, basis=ThresholdBasis.ABSOLUTE)


class CusumStatus(StrEnum):
    """Typed outcome for symmetric CUSUM event filtering."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_THRESHOLD = "invalid_threshold"
    DEGENERATE_SERIES = "degenerate_series"


@dataclass(frozen=True, slots=True)
class CusumEvents:
    """Indices where the symmetric CUSUM filter fired and the resolved threshold."""

    status: CusumStatus
    event_indices: tuple[int, ...]
    resolved_absolute_threshold: float | None
    sigma: float | None
    n_observations: int

    @property
    def is_ok(self) -> bool:
        return self.status is CusumStatus.OK

    @property
    def event_count(self) -> int:
        return len(self.event_indices)

    @property
    def gaps(self) -> tuple[int, ...]:
        return tuple(
            self.event_indices[idx] - self.event_indices[idx - 1]
            for idx in range(1, len(self.event_indices))
        )

    @property
    def mean_gap(self) -> float | None:
        gaps = self.gaps
        return sum(gaps) / len(gaps) if gaps else None

    @property
    def gap_range(self) -> tuple[int, int] | None:
        gaps = self.gaps
        return (min(gaps), max(gaps)) if gaps else None

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "event_count": int(self.event_count),
            "n_observations": int(self.n_observations),
            "resolved_absolute_threshold": _opt_float(self.resolved_absolute_threshold),
            "sigma": _opt_float(self.sigma),
            "mean_gap": _opt_float(self.mean_gap),
            "gap_range": list(self.gap_range) if self.gap_range else None,
        }


def _failed_cusum(status: CusumStatus, n_observations: int) -> CusumEvents:
    return CusumEvents(
        status=status,
        event_indices=(),
        resolved_absolute_threshold=None,
        sigma=None,
        n_observations=n_observations,
    )


def cusum_events(series: Sequence[float], threshold: CusumThreshold | None = None) -> CusumEvents:
    """Return event indices where the symmetric CUSUM filter fires (resetting only firing side)."""
    active = threshold if threshold is not None else sigma_threshold()
    values = [float(v) for v in series]
    if not values:
        return _failed_cusum(CusumStatus.EMPTY_INPUT, 0)
    if any(not math.isfinite(v) for v in values):
        return _failed_cusum(CusumStatus.NON_FINITE_INPUT, len(values))
    if active.value <= 0.0 or not math.isfinite(active.value):
        return _failed_cusum(CusumStatus.INVALID_THRESHOLD, len(values))
    if len(values) < _MIN_OBSERVATIONS:
        return _failed_cusum(CusumStatus.DEGENERATE_SERIES, len(values))
    sigma = math.sqrt(max(0.0, sample_variance_ddof(values, ddof=1)))
    if active.basis is ThresholdBasis.SIGMA_MULTIPLE:
        if sigma <= 0.0:
            return _failed_cusum(CusumStatus.DEGENERATE_SERIES, len(values))
        resolved = active.value * sigma
    else:
        resolved = active.value
    positive = 0.0
    negative = 0.0
    events: list[int] = []
    for idx, val in enumerate(values):
        positive = max(0.0, positive + val)
        negative = min(0.0, negative + val)
        if positive > resolved:
            positive = 0.0
            events.append(idx)
        elif negative < -resolved:
            negative = 0.0
            events.append(idx)
    return CusumEvents(
        status=CusumStatus.OK,
        event_indices=tuple(events),
        resolved_absolute_threshold=resolved,
        sigma=sigma,
        n_observations=len(values),
    )


def naive_threshold_events(series: Sequence[float], absolute_level: float) -> tuple[int, ...]:
    """Return every index whose magnitude exceeds ``absolute_level`` (baseline without reset)."""
    return tuple(idx for idx, val in enumerate(series) if abs(float(val)) > absolute_level)


class SamplingStatus(StrEnum):
    """Typed outcome for concentration and sampler-comparison diagnostics."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_FRACTION = "invalid_fraction"
    DEGENERATE_SERIES = "degenerate_series"
    NO_SAMPLES = "no_samples"


@dataclass(frozen=True, slots=True)
class ConcentrationReport:
    """Share of total absolute move carried by the most active slice."""

    status: SamplingStatus
    top_fraction: float
    share_of_absolute_move: float | None
    n_observations: int
    n_in_slice: int

    @property
    def is_ok(self) -> bool:
        return self.status is SamplingStatus.OK

    @property
    def lift(self) -> float | None:
        if not self.is_ok or self.share_of_absolute_move is None or self.top_fraction <= 0.0:
            return None
        return self.share_of_absolute_move / self.top_fraction

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "top_fraction": float(self.top_fraction),
            "share_of_absolute_move": _opt_float(self.share_of_absolute_move),
            "lift": _opt_float(self.lift),
            "n_observations": int(self.n_observations),
            "n_in_slice": int(self.n_in_slice),
        }


@dataclass(frozen=True, slots=True)
class SamplingComparison:
    """Information-ratio and budget-ratio comparison of event vs. clock samplers."""

    status: SamplingStatus
    population_abs_median: float | None
    event_abs_median: float | None
    fixed_abs_median: float | None
    sample_count_event: int
    sample_count_fixed: int
    n_observations: int

    @property
    def is_ok(self) -> bool:
        return self.status is SamplingStatus.OK

    @property
    def information_ratio_event(self) -> float | None:
        return _safe_ratio(self.event_abs_median, self.population_abs_median)

    @property
    def information_ratio_fixed(self) -> float | None:
        return _safe_ratio(self.fixed_abs_median, self.population_abs_median)

    @property
    def budget_ratio(self) -> float | None:
        if self.sample_count_fixed <= 0:
            return None
        return self.sample_count_event / self.sample_count_fixed

    @property
    def information_advantage(self) -> float | None:
        return _safe_ratio(self.information_ratio_event, self.information_ratio_fixed)

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "population_abs_median": _opt_float(self.population_abs_median),
            "event_abs_median": _opt_float(self.event_abs_median),
            "fixed_abs_median": _opt_float(self.fixed_abs_median),
            "information_ratio_event": _opt_float(self.information_ratio_event),
            "information_ratio_fixed": _opt_float(self.information_ratio_fixed),
            "budget_ratio": _opt_float(self.budget_ratio),
            "information_advantage": _opt_float(self.information_advantage),
            "sample_count_event": int(self.sample_count_event),
            "sample_count_fixed": int(self.sample_count_fixed),
            "n_observations": int(self.n_observations),
        }


def _clean_series(series: Sequence[float]) -> list[float] | SamplingStatus:
    values = [float(v) for v in series]
    if not values:
        return SamplingStatus.EMPTY_INPUT
    if any(not math.isfinite(v) for v in values):
        return SamplingStatus.NON_FINITE_INPUT
    return values


def information_concentration(
    series: Sequence[float],
    *,
    top_fraction: float = 0.2,
) -> ConcentrationReport:
    """Measure the share of total absolute move inside the top ``top_fraction`` slice."""
    if not 0.0 < top_fraction <= 1.0:
        return ConcentrationReport(
            SamplingStatus.INVALID_FRACTION, top_fraction, None, len(series), 0
        )
    cleaned = _clean_series(series)
    if isinstance(cleaned, SamplingStatus):
        return ConcentrationReport(cleaned, top_fraction, None, len(series), 0)
    magnitudes = sorted((abs(v) for v in cleaned), reverse=True)
    total = sum(magnitudes)
    if total <= 0.0:
        return ConcentrationReport(
            SamplingStatus.DEGENERATE_SERIES, top_fraction, None, len(cleaned), 0
        )
    count = max(1, int(len(magnitudes) * top_fraction))
    return ConcentrationReport(
        SamplingStatus.OK,
        top_fraction,
        sum(magnitudes[:count]) / total,
        len(cleaned),
        count,
    )


def _empty_comparison(status: SamplingStatus, n_observations: int) -> SamplingComparison:
    return SamplingComparison(status, None, None, None, 0, 0, n_observations)


def compare_sampling(
    series: Sequence[float],
    *,
    event_indices: Sequence[int],
    fixed_interval: int,
) -> SamplingComparison:
    """Compare absolute-move medians captured by event indices vs. a fixed-interval clock."""
    cleaned = _clean_series(series)
    if isinstance(cleaned, SamplingStatus):
        return _empty_comparison(cleaned, len(series))
    if fixed_interval <= 0:
        return _empty_comparison(SamplingStatus.INVALID_FRACTION, len(cleaned))
    valid_events = [idx for idx in event_indices if 0 <= int(idx) < len(cleaned)]
    fixed_indices = list(range(0, len(cleaned), fixed_interval))
    if not valid_events or not fixed_indices:
        return _empty_comparison(SamplingStatus.NO_SAMPLES, len(cleaned))
    population = sorted(abs(v) for v in cleaned)
    event_sample = sorted(abs(cleaned[idx]) for idx in valid_events)
    fixed_sample = sorted(abs(cleaned[idx]) for idx in fixed_indices)
    return SamplingComparison(
        status=SamplingStatus.OK,
        population_abs_median=quantile(population, 0.5),
        event_abs_median=quantile(event_sample, 0.5),
        fixed_abs_median=quantile(fixed_sample, 0.5),
        sample_count_event=len(valid_events),
        sample_count_fixed=len(fixed_indices),
        n_observations=len(cleaned),
    )


__all__ = [
    "DEFAULT_SIGMA_MULTIPLE",
    "ConcentrationReport",
    "CusumEvents",
    "CusumStatus",
    "CusumThreshold",
    "SamplingComparison",
    "SamplingStatus",
    "ThresholdBasis",
    "absolute_threshold",
    "compare_sampling",
    "cusum_events",
    "information_concentration",
    "naive_threshold_events",
    "sigma_threshold",
]
