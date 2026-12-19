"""Split & Mondrian conformal prediction with Wilson coverage and uncertainty sizing.

Pure-Python, finite-sample distribution-free prediction intervals:
- Exact split-conformal order statistic ``ceil((n + 1) * (1 - alpha))``, returning
  ``+inf`` (``is_certifiable=False``) when the calibration set is too small.
- Optional difficulty-normalized nonconformity scores for conditional coverage.
- Wilson score confidence intervals on empirical coverage and per-group shortfalls.
- Mondrian group-conditional calibration with pooled fallback and source provenance.
- Inverse-width position sizing with explicit actionability floor and infinite refusal.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.statistics import normal_ppf

DEFAULT_ALPHA: Final[float] = 0.10
DEFAULT_MIN_GROUP_CALIBRATION: Final[int] = 50
GROUP_SOURCE_PREFIX: Final[str] = "group:"
POOLED_SOURCE: Final[str] = "pooled"
INSUFFICIENT_SOURCE: Final[str] = "insufficient"
DEFAULT_MIN_ACTIONABLE_SIZE: Final[float] = 0.20
DEFAULT_MAX_SIZE: Final[float] = 1.0
_MIN_CALIBRATION: Final[int] = 2
_MIN_DIFFICULTY: Final[float] = 1e-12


class ScoreKind(StrEnum):
    """Nonconformity score normalization convention."""

    ABSOLUTE = "absolute"
    NORMALIZED = "normalized"


class ConformalStatus(StrEnum):
    """Typed outcome for split-conformal calibration and intervals."""

    OK = "ok"
    INSUFFICIENT_CALIBRATION = "insufficient_calibration"
    LENGTH_MISMATCH = "length_mismatch"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_ALPHA = "invalid_alpha"
    MISSING_DIFFICULTY = "missing_difficulty"
    NON_POSITIVE_DIFFICULTY = "non_positive_difficulty"


@dataclass(frozen=True, slots=True)
class ConformalQuantile:
    """Calibrated split-conformal quantile and certifiability flag."""

    status: ConformalStatus
    quantile: float | None
    level: float
    alpha: float
    rank: int
    n_calibration: int
    score_kind: ScoreKind

    @property
    def is_ok(self) -> bool:
        return self.status is ConformalStatus.OK

    @property
    def is_certifiable(self) -> bool:
        return self.is_ok and self.quantile is not None and math.isfinite(self.quantile)

    @property
    def minimum_calibration_size(self) -> int:
        if not 0.0 < self.level < 1.0:
            return 0
        return math.ceil(1.0 / (1.0 - self.level)) - 1

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "quantile": (
                None if self.quantile is None or not math.isfinite(self.quantile) else self.quantile
            ),
            "quantile_is_infinite": self.quantile is not None and not math.isfinite(self.quantile),
            "level": float(self.level),
            "alpha": float(self.alpha),
            "rank": int(self.rank),
            "n_calibration": int(self.n_calibration),
            "score_kind": str(self.score_kind),
            "is_certifiable": self.is_certifiable,
            "minimum_calibration_size": self.minimum_calibration_size,
        }


@dataclass(frozen=True, slots=True)
class PredictionInterval:
    """Single point prediction paired with its conformal interval and provenance."""

    status: ConformalStatus
    point: float
    lower: float | None
    upper: float | None
    half_width: float | None
    alpha: float
    score_kind: ScoreKind
    difficulty: float | None
    calibration_source: str

    @property
    def is_ok(self) -> bool:
        return self.status is ConformalStatus.OK

    @property
    def is_finite(self) -> bool:
        return self.half_width is not None and math.isfinite(self.half_width)

    def contains(self, value: float) -> bool:
        if self.lower is None or self.upper is None:
            return False
        return self.lower <= value <= self.upper

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "point": float(self.point),
            "lower": (None if self.lower is None or not math.isfinite(self.lower) else self.lower),
            "upper": (None if self.upper is None or not math.isfinite(self.upper) else self.upper),
            "half_width": (
                None
                if self.half_width is None or not math.isfinite(self.half_width)
                else self.half_width
            ),
            "is_finite": self.is_finite,
            "alpha": float(self.alpha),
            "score_kind": str(self.score_kind),
            "difficulty": self.difficulty,
            "calibration_source": self.calibration_source,
        }


def nonconformity_scores(
    *,
    actual: Sequence[float],
    predicted: Sequence[float],
    difficulty: Sequence[float] | None = None,
    score_kind: ScoreKind = ScoreKind.ABSOLUTE,
) -> tuple[ConformalStatus, tuple[float, ...]]:
    """Compute absolute or difficulty-normalized calibration nonconformity scores."""
    if len(actual) != len(predicted):
        return ConformalStatus.LENGTH_MISMATCH, ()
    if score_kind is ScoreKind.NORMALIZED and (
        difficulty is None or len(difficulty) != len(actual)
    ):
        return ConformalStatus.MISSING_DIFFICULTY, ()
    if any(not math.isfinite(value) for value in (*actual, *predicted, *(difficulty or ()))):
        return ConformalStatus.NON_FINITE_INPUT, ()

    scores: list[float] = []
    for index, (truth, estimate) in enumerate(zip(actual, predicted, strict=True)):
        residual = abs(float(truth) - float(estimate))
        if score_kind is ScoreKind.NORMALIZED:
            assert difficulty is not None
            scale = float(difficulty[index])
            if scale <= _MIN_DIFFICULTY:
                return ConformalStatus.NON_POSITIVE_DIFFICULTY, ()
            residual /= scale
        scores.append(residual)
    return ConformalStatus.OK, tuple(scores)


def conformal_quantile(
    scores: Sequence[float],
    *,
    alpha: float = DEFAULT_ALPHA,
    score_kind: ScoreKind = ScoreKind.ABSOLUTE,
) -> ConformalQuantile:
    """Compute exact split-conformal order statistic at ``ceil((n + 1) * (1 - alpha))``."""
    level = 1.0 - alpha
    if not 0.0 < alpha < 1.0:
        return ConformalQuantile(
            status=ConformalStatus.INVALID_ALPHA,
            quantile=None,
            level=level,
            alpha=alpha,
            rank=0,
            n_calibration=len(scores),
            score_kind=score_kind,
        )
    finite = sorted(float(value) for value in scores if math.isfinite(value))
    if len(finite) < _MIN_CALIBRATION:
        return ConformalQuantile(
            status=ConformalStatus.INSUFFICIENT_CALIBRATION,
            quantile=None,
            level=level,
            alpha=alpha,
            rank=0,
            n_calibration=len(finite),
            score_kind=score_kind,
        )
    count = len(finite)
    rank = math.ceil((count + 1) * level)
    q_val = float("inf") if rank > count else finite[rank - 1]
    return ConformalQuantile(
        status=ConformalStatus.OK,
        quantile=q_val,
        level=level,
        alpha=alpha,
        rank=rank,
        n_calibration=count,
        score_kind=score_kind,
    )


def _interval_failed(
    status: ConformalStatus,
    point: float,
    calibrated: ConformalQuantile,
    difficulty: float | None,
    calibration_source: str,
) -> PredictionInterval:
    return PredictionInterval(
        status=status,
        point=point if math.isfinite(point) else 0.0,
        lower=None,
        upper=None,
        half_width=None,
        alpha=calibrated.alpha,
        score_kind=calibrated.score_kind,
        difficulty=difficulty,
        calibration_source=calibration_source,
    )


def prediction_interval(
    *,
    point: float,
    calibrated: ConformalQuantile,
    difficulty: float | None = None,
    calibration_source: str = POOLED_SOURCE,
) -> PredictionInterval:
    """Build a finite-sample prediction interval around ``point``."""
    if not calibrated.is_ok or calibrated.quantile is None:
        return _interval_failed(
            calibrated.status, point, calibrated, difficulty, calibration_source
        )
    if not math.isfinite(point):
        return _interval_failed(
            ConformalStatus.NON_FINITE_INPUT,
            point,
            calibrated,
            difficulty,
            calibration_source,
        )
    half_width = calibrated.quantile
    if calibrated.score_kind is ScoreKind.NORMALIZED:
        if difficulty is None:
            return _interval_failed(
                ConformalStatus.MISSING_DIFFICULTY,
                point,
                calibrated,
                difficulty,
                calibration_source,
            )
        if not math.isfinite(difficulty) or difficulty <= _MIN_DIFFICULTY:
            return _interval_failed(
                ConformalStatus.NON_POSITIVE_DIFFICULTY,
                point,
                calibrated,
                difficulty,
                calibration_source,
            )
        half_width = half_width * difficulty
    return PredictionInterval(
        status=ConformalStatus.OK,
        point=float(point),
        lower=point - half_width,
        upper=point + half_width,
        half_width=half_width,
        alpha=calibrated.alpha,
        score_kind=calibrated.score_kind,
        difficulty=difficulty,
        calibration_source=calibration_source,
    )


class ConformalCoverageStatus(StrEnum):
    """Typed outcome for empirical conformal coverage evaluation."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    LENGTH_MISMATCH = "length_mismatch"
    NO_USABLE_INTERVALS = "no_usable_intervals"
    INVALID_CONFIDENCE = "invalid_confidence"


@dataclass(frozen=True, slots=True)
class ConformalCoverageResult:
    """Empirical coverage with Wilson confidence bounds and half-width summaries."""

    status: ConformalCoverageStatus
    nominal: float
    empirical: float | None
    wilson_lower: float | None
    wilson_upper: float | None
    n_evaluated: int
    n_covered: int
    n_infinite: int
    mean_half_width: float | None
    median_half_width: float | None

    @property
    def is_ok(self) -> bool:
        return self.status is ConformalCoverageStatus.OK

    @property
    def is_undercovered(self) -> bool:
        return self.is_ok and self.wilson_upper is not None and self.wilson_upper < self.nominal

    @property
    def is_overcovered(self) -> bool:
        return self.is_ok and self.wilson_lower is not None and self.wilson_lower > self.nominal

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "nominal": float(self.nominal),
            "empirical": self.empirical,
            "wilson_lower": self.wilson_lower,
            "wilson_upper": self.wilson_upper,
            "n_evaluated": int(self.n_evaluated),
            "n_covered": int(self.n_covered),
            "n_infinite": int(self.n_infinite),
            "mean_half_width": self.mean_half_width,
            "median_half_width": self.median_half_width,
            "is_undercovered": self.is_undercovered,
            "is_overcovered": self.is_overcovered,
        }


@dataclass(frozen=True, slots=True)
class ConditionalConformalCoverageResult:
    """Marginal and per-group empirical conformal coverage diagnostics."""

    status: ConformalCoverageStatus
    marginal: ConformalCoverageResult
    by_group: tuple[tuple[str, ConformalCoverageResult], ...]

    @property
    def is_ok(self) -> bool:
        return self.status is ConformalCoverageStatus.OK

    @property
    def worst_group(self) -> tuple[str, ConformalCoverageResult] | None:
        usable = [
            entry for entry in self.by_group if entry[1].is_ok and entry[1].empirical is not None
        ]
        if not usable:
            return None
        return min(usable, key=lambda entry: entry[1].empirical or 0.0)

    @property
    def has_undercovered_group(self) -> bool:
        return any(result.is_undercovered for _, result in self.by_group)

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "marginal": self.marginal.to_payload(),
            "by_group": {group: result.to_payload() for group, result in self.by_group},
            "has_undercovered_group": self.has_undercovered_group,
        }


def wilson_interval(
    *,
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> tuple[float, float] | None:
    """Compute Wilson score confidence interval for a binomial proportion."""
    if trials < 1 or successes < 0 or successes > trials or not 0.0 < confidence < 1.0:
        return None
    z = normal_ppf(1.0 - (1.0 - confidence) / 2.0)
    if not math.isfinite(z):
        return None
    proportion = successes / trials
    denom = 1.0 + z * z / trials
    centre = (proportion + z * z / (2.0 * trials)) / denom
    spread = (
        z
        * math.sqrt(proportion * (1.0 - proportion) / trials + z * z / (4.0 * trials * trials))
        / denom
    )
    return max(0.0, centre - spread), min(1.0, centre + spread)


def _failed_coverage(
    status: ConformalCoverageStatus,
    nominal: float,
    evaluated: int,
    covered: int,
    infinite: int,
) -> ConformalCoverageResult:
    return ConformalCoverageResult(
        status=status,
        nominal=nominal,
        empirical=None,
        wilson_lower=None,
        wilson_upper=None,
        n_evaluated=evaluated,
        n_covered=covered,
        n_infinite=infinite,
        mean_half_width=None,
        median_half_width=None,
    )


def measure_coverage(
    *,
    intervals: Sequence[PredictionInterval],
    actual: Sequence[float],
    confidence: float = 0.95,
) -> ConformalCoverageResult:
    """Evaluate realized coverage against nominal ``1 - alpha`` separating infinities."""
    if not intervals:
        return _failed_coverage(ConformalCoverageStatus.EMPTY_INPUT, 0.0, 0, 0, 0)
    if len(intervals) != len(actual):
        return _failed_coverage(ConformalCoverageStatus.LENGTH_MISMATCH, 0.0, 0, 0, 0)
    if not 0.0 < confidence < 1.0:
        return _failed_coverage(ConformalCoverageStatus.INVALID_CONFIDENCE, 0.0, 0, 0, 0)

    nominal = 1.0 - intervals[0].alpha
    covered = 0
    evaluated = 0
    infinite = 0
    widths: list[float] = []
    for interval, truth in zip(intervals, actual, strict=True):
        if not interval.is_ok or not math.isfinite(truth):
            continue
        if not interval.is_finite:
            infinite += 1
            continue
        evaluated += 1
        widths.append(interval.half_width or 0.0)
        if interval.contains(truth):
            covered += 1

    if evaluated < 1:
        return _failed_coverage(
            ConformalCoverageStatus.NO_USABLE_INTERVALS, nominal, 0, 0, infinite
        )
    bounds = wilson_interval(successes=covered, trials=evaluated, confidence=confidence)
    widths.sort()
    midpoint = len(widths) // 2
    median = (
        widths[midpoint] if len(widths) % 2 else 0.5 * (widths[midpoint - 1] + widths[midpoint])
    )
    return ConformalCoverageResult(
        status=ConformalCoverageStatus.OK,
        nominal=nominal,
        empirical=covered / evaluated,
        wilson_lower=bounds[0] if bounds else None,
        wilson_upper=bounds[1] if bounds else None,
        n_evaluated=evaluated,
        n_covered=covered,
        n_infinite=infinite,
        mean_half_width=math.fsum(widths) / len(widths),
        median_half_width=median,
    )


def measure_conditional_coverage(
    *,
    intervals: Sequence[PredictionInterval],
    actual: Sequence[float],
    groups: Sequence[str],
    confidence: float = 0.95,
) -> ConditionalConformalCoverageResult:
    """Measure marginal and per-group empirical conformal coverage."""
    marginal = measure_coverage(intervals=intervals, actual=actual, confidence=confidence)
    if not marginal.is_ok or len(groups) != len(intervals):
        return ConditionalConformalCoverageResult(
            status=(
                marginal.status if not marginal.is_ok else ConformalCoverageStatus.LENGTH_MISMATCH
            ),
            marginal=marginal,
            by_group=(),
        )
    buckets: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        buckets.setdefault(group, []).append(index)
    per_group = tuple(
        (
            group,
            measure_coverage(
                intervals=[intervals[idx] for idx in buckets[group]],
                actual=[actual[idx] for idx in buckets[group]],
                confidence=confidence,
            ),
        )
        for group in sorted(buckets)
    )
    return ConditionalConformalCoverageResult(
        status=ConformalCoverageStatus.OK,
        marginal=marginal,
        by_group=per_group,
    )


class MondrianStatus(StrEnum):
    """Typed outcome for Mondrian group-conditional calibration."""

    OK = "ok"
    LENGTH_MISMATCH = "length_mismatch"
    EMPTY_INPUT = "empty_input"
    NO_CALIBRATION = "no_calibration"


@dataclass(frozen=True, slots=True)
class GroupCalibration:
    """Single group's calibrated quantile and fallback provenance."""

    group: str
    quantile: ConformalQuantile
    source: str
    n_group_scores: int

    @property
    def is_usable(self) -> bool:
        return self.source != INSUFFICIENT_SOURCE and self.quantile.is_ok

    def to_payload(self) -> dict[str, object]:
        return {
            "group": self.group,
            "source": self.source,
            "n_group_scores": int(self.n_group_scores),
            "quantile": self.quantile.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class MondrianCalibration:
    """Per-group conformal quantiles paired with a pooled fallback."""

    status: MondrianStatus
    pooled: ConformalQuantile
    groups: tuple[GroupCalibration, ...]
    alpha: float
    score_kind: ScoreKind
    min_group_calibration: int

    @property
    def is_ok(self) -> bool:
        return self.status is MondrianStatus.OK

    @property
    def n_pooled_fallbacks(self) -> int:
        return sum(1 for entry in self.groups if entry.source == POOLED_SOURCE)

    def for_group(self, group: str) -> GroupCalibration:
        for entry in self.groups:
            if entry.group == group:
                return entry
        source = POOLED_SOURCE if self.pooled.is_ok else INSUFFICIENT_SOURCE
        return GroupCalibration(group=group, quantile=self.pooled, source=source, n_group_scores=0)

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "alpha": float(self.alpha),
            "score_kind": str(self.score_kind),
            "min_group_calibration": int(self.min_group_calibration),
            "n_pooled_fallbacks": self.n_pooled_fallbacks,
            "pooled": self.pooled.to_payload(),
            "groups": [entry.to_payload() for entry in self.groups],
        }


def _failed_mondrian(
    status: MondrianStatus,
    alpha: float,
    score_kind: ScoreKind,
    min_group_calibration: int,
) -> MondrianCalibration:
    return MondrianCalibration(
        status=status,
        pooled=conformal_quantile((), alpha=alpha, score_kind=score_kind),
        groups=(),
        alpha=alpha,
        score_kind=score_kind,
        min_group_calibration=min_group_calibration,
    )


def calibrate_by_group(
    *,
    scores: Sequence[float],
    groups: Sequence[str],
    alpha: float = DEFAULT_ALPHA,
    score_kind: ScoreKind = ScoreKind.ABSOLUTE,
    min_group_calibration: int = DEFAULT_MIN_GROUP_CALIBRATION,
) -> MondrianCalibration:
    """Calibrate per-group quantiles with pooled fallback when a group is too small."""
    if not scores:
        return _failed_mondrian(
            MondrianStatus.EMPTY_INPUT, alpha, score_kind, min_group_calibration
        )
    if len(scores) != len(groups):
        return _failed_mondrian(
            MondrianStatus.LENGTH_MISMATCH, alpha, score_kind, min_group_calibration
        )
    pooled = conformal_quantile(scores, alpha=alpha, score_kind=score_kind)
    buckets: dict[str, list[float]] = {}
    for score, group in zip(scores, groups, strict=True):
        buckets.setdefault(group, []).append(float(score))

    calibrations: list[GroupCalibration] = []
    for group in sorted(buckets):
        group_scores = buckets[group]
        if len(group_scores) >= min_group_calibration:
            own = conformal_quantile(group_scores, alpha=alpha, score_kind=score_kind)
            if own.is_ok:
                calibrations.append(
                    GroupCalibration(
                        group=group,
                        quantile=own,
                        source=f"{GROUP_SOURCE_PREFIX}{group}",
                        n_group_scores=len(group_scores),
                    )
                )
                continue
        source = POOLED_SOURCE if pooled.is_ok else INSUFFICIENT_SOURCE
        calibrations.append(
            GroupCalibration(
                group=group,
                quantile=pooled,
                source=source,
                n_group_scores=len(group_scores),
            )
        )
    status = (
        MondrianStatus.OK
        if any(entry.is_usable for entry in calibrations)
        else MondrianStatus.NO_CALIBRATION
    )
    return MondrianCalibration(
        status=status,
        pooled=pooled,
        groups=tuple(calibrations),
        alpha=alpha,
        score_kind=score_kind,
        min_group_calibration=min_group_calibration,
    )


class SizingStatus(StrEnum):
    """Typed outcome for inverse-width conformal position sizing."""

    OK = "ok"
    UNUSABLE_INTERVAL = "unusable_interval"
    INFINITE_INTERVAL = "infinite_interval"
    INVALID_REFERENCE = "invalid_reference"
    INVALID_BOUNDS = "invalid_bounds"


@dataclass(frozen=True, slots=True)
class SizingResult:
    """Position multiplier and actionability flag derived from interval width."""

    status: SizingStatus
    multiplier: float | None
    width_ratio: float | None
    is_actionable: bool
    half_width: float | None
    reference_half_width: float
    min_actionable_size: float
    calibration_source: str

    @property
    def is_ok(self) -> bool:
        return self.status is SizingStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "multiplier": self.multiplier,
            "width_ratio": self.width_ratio,
            "is_actionable": self.is_actionable,
            "half_width": self.half_width,
            "reference_half_width": float(self.reference_half_width),
            "min_actionable_size": float(self.min_actionable_size),
            "calibration_source": self.calibration_source,
        }


def _failed_sizing(
    status: SizingStatus,
    interval: PredictionInterval,
    reference: float,
    min_actionable_size: float,
) -> SizingResult:
    return SizingResult(
        status=status,
        multiplier=None,
        width_ratio=None,
        is_actionable=False,
        half_width=(
            interval.half_width
            if interval.half_width is not None and math.isfinite(interval.half_width)
            else None
        ),
        reference_half_width=reference if math.isfinite(reference) else 0.0,
        min_actionable_size=min_actionable_size if math.isfinite(min_actionable_size) else 0.0,
        calibration_source=interval.calibration_source,
    )


def size_from_interval(
    *,
    interval: PredictionInterval,
    reference_half_width: float,
    min_actionable_size: float = DEFAULT_MIN_ACTIONABLE_SIZE,
    max_size: float = DEFAULT_MAX_SIZE,
) -> SizingResult:
    """Map interval width inversely to a capped position multiplier with floor."""
    if not math.isfinite(reference_half_width) or reference_half_width <= 0.0:
        return _failed_sizing(
            SizingStatus.INVALID_REFERENCE,
            interval,
            reference_half_width,
            min_actionable_size,
        )
    if (
        not math.isfinite(min_actionable_size)
        or not math.isfinite(max_size)
        or min_actionable_size < 0.0
        or max_size <= 0.0
        or min_actionable_size > max_size
    ):
        return _failed_sizing(
            SizingStatus.INVALID_BOUNDS,
            interval,
            reference_half_width,
            min_actionable_size,
        )
    if not interval.is_ok:
        return _failed_sizing(
            SizingStatus.UNUSABLE_INTERVAL,
            interval,
            reference_half_width,
            min_actionable_size,
        )
    if not interval.is_finite:
        return _failed_sizing(
            SizingStatus.INFINITE_INTERVAL,
            interval,
            reference_half_width,
            min_actionable_size,
        )
    half_width = interval.half_width or 0.0
    if half_width <= 0.0:
        multiplier = max_size
        ratio = 0.0
    else:
        ratio = half_width / reference_half_width
        multiplier = min(max_size, reference_half_width / half_width)
    return SizingResult(
        status=SizingStatus.OK,
        multiplier=multiplier,
        width_ratio=ratio,
        is_actionable=multiplier >= min_actionable_size,
        half_width=half_width,
        reference_half_width=reference_half_width,
        min_actionable_size=min_actionable_size,
        calibration_source=interval.calibration_source,
    )


def median_half_width(intervals: Sequence[PredictionInterval]) -> float | None:
    """Return median finite half-width across usable intervals."""
    widths = sorted(
        interval.half_width
        for interval in intervals
        if interval.is_ok and interval.is_finite and interval.half_width is not None
    )
    if not widths:
        return None
    midpoint = len(widths) // 2
    if len(widths) % 2:
        return widths[midpoint]
    return 0.5 * (widths[midpoint - 1] + widths[midpoint])


__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_MAX_SIZE",
    "DEFAULT_MIN_ACTIONABLE_SIZE",
    "DEFAULT_MIN_GROUP_CALIBRATION",
    "GROUP_SOURCE_PREFIX",
    "INSUFFICIENT_SOURCE",
    "POOLED_SOURCE",
    "ConditionalConformalCoverageResult",
    "ConformalCoverageResult",
    "ConformalCoverageStatus",
    "ConformalQuantile",
    "ConformalStatus",
    "GroupCalibration",
    "MondrianCalibration",
    "MondrianStatus",
    "PredictionInterval",
    "ScoreKind",
    "SizingResult",
    "SizingStatus",
    "calibrate_by_group",
    "conformal_quantile",
    "measure_conditional_coverage",
    "measure_coverage",
    "median_half_width",
    "nonconformity_scores",
    "prediction_interval",
    "size_from_interval",
    "wilson_interval",
]
