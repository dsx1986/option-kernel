"""Triple-barrier labeling, uniqueness, weights, sequential bootstrap & meta-labels.

Pure-Python module composing ``core.sharpe_evidence``, ``core.statistics``, and
``core.tail_risk.THRESHOLD_SOURCE_DEFAULT``:
- ``LabelInterval`` locks the half-open return-occupancy convention ``[anchor+1, anchor+horizon]``.
- ``triple_barrier_label`` evaluates generic value paths with sigma- or fraction-based widths,
  gap-aware fills, conservative stop-first tie breaking, trailing stops activated at ``j+1``,
  and ``strategy`` > ``symbol`` > ``default`` partial-override provenance.
- ``build_concurrency`` / ``compute_uniqueness`` / ``effective_sample_size`` run O(n + T)
  per-entity difference-array sweeps.
- ``sample_weights`` / ``time_decay`` / ``combine_weights`` normalize weights to sum to ``n``
  and report Kish effective sample size.
- ``sequential_bootstrap`` / ``uniform_bootstrap`` measure uniqueness lift against uniform draws.
- ``meta_labels`` / ``bet_sizes`` grade primary signals and map probabilities to ``[0, 1]``.
- ``observation_from_labeled_returns`` builds overlap-discounted ``SharpeObservation`` instances.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Final

from option_kernel.core.sharpe_evidence import (
    SharpeObservation,
    SharpeObservationStatus,
    native_sharpe,
)
from option_kernel.core.statistics import (
    sample_excess_kurtosis,
    sample_mean,
    sample_skewness,
    sample_variance_ddof,
)
from option_kernel.core.tail_risk import THRESHOLD_SOURCE_DEFAULT

DEFAULT_ENTITY: Final[str] = "__single__"
DEFAULT_HORIZON: Final[int] = 21
SEQUENTIAL_BOOTSTRAP_BUDGET: Final[int] = 20_000_000
DISCOUNTED_SAMPLE_UNIT: Final[str] = "labeled_return@n_eff"
RAW_SAMPLE_UNIT: Final[str] = "labeled_return"
_MIN_SIGMA: Final[float] = 1e-12


def _finite_or_zero(value: float | None) -> float:
    return float(value) if value is not None and math.isfinite(value) else 0.0


class IntervalStatus(StrEnum):
    """Typed construction outcome for label occupancy intervals."""

    OK = "ok"
    NEGATIVE_ANCHOR = "negative_anchor"
    NON_POSITIVE_HORIZON = "non_positive_horizon"
    INVERTED_RANGE = "inverted_range"
    UPSTREAM_FAILED = "upstream_failed"


@dataclass(frozen=True, slots=True)
class LabelInterval:
    """One label's occupied return interval ``[anchor_index + 1, anchor_index + horizon]``."""

    anchor_index: int
    horizon: int
    entity: str = DEFAULT_ENTITY
    status: IntervalStatus = IntervalStatus.OK

    @property
    def is_ok(self) -> bool:
        return self.status is IntervalStatus.OK

    @property
    def first_occupied(self) -> int:
        return self.anchor_index + 1

    @property
    def last_occupied(self) -> int:
        return self.anchor_index + self.horizon

    @property
    def occupied_length(self) -> int:
        return self.horizon

    def to_payload(self) -> dict[str, object]:
        return {
            "anchor_index": int(self.anchor_index),
            "horizon": int(self.horizon),
            "entity": self.entity,
            "first_occupied": int(self.first_occupied),
            "last_occupied": int(self.last_occupied),
            "status": str(self.status),
        }


def label_interval(
    *,
    anchor_index: int,
    horizon: int,
    entity: str = DEFAULT_ENTITY,
) -> LabelInterval:
    """Build an interval from decision anchor bar and forward horizon."""
    if anchor_index < 0:
        return LabelInterval(
            anchor_index=anchor_index,
            horizon=horizon,
            entity=entity,
            status=IntervalStatus.NEGATIVE_ANCHOR,
        )
    if horizon < 1:
        return LabelInterval(
            anchor_index=anchor_index,
            horizon=horizon,
            entity=entity,
            status=IntervalStatus.NON_POSITIVE_HORIZON,
        )
    return LabelInterval(anchor_index=anchor_index, horizon=horizon, entity=entity)


def interval_from_closed_bar_range(
    *,
    anchor_index: int,
    exit_index: int,
    entity: str = DEFAULT_ENTITY,
) -> LabelInterval:
    """Convert an entry/exit bar pair into an occupied return interval."""
    if exit_index <= anchor_index:
        return LabelInterval(
            anchor_index=anchor_index,
            horizon=exit_index - anchor_index,
            entity=entity,
            status=IntervalStatus.INVERTED_RANGE,
        )
    return label_interval(
        anchor_index=anchor_index,
        horizon=exit_index - anchor_index,
        entity=entity,
    )


def group_by_entity(intervals: Sequence[LabelInterval]) -> dict[str, tuple[int, ...]]:
    """Map each entity key to input-order positions of its intervals."""
    grouped: dict[str, list[int]] = {}
    for pos, interval in enumerate(intervals):
        grouped.setdefault(interval.entity, []).append(pos)
    return {entity: tuple(positions) for entity, positions in grouped.items()}


class BarrierHit(StrEnum):
    """Which barrier resolved a triple-barrier label."""

    UPPER = "upper"
    LOWER = "lower"
    VERTICAL = "vertical"
    TRAILING = "trailing"


class LabelSide(StrEnum):
    """Evaluation direction for a triple-barrier label."""

    LONG = "long"
    SHORT = "short"


class WidthBasis(StrEnum):
    """How barrier distances were derived."""

    SIGMA = "sigma"
    FRACTION = "fraction"


class BarrierStatus(StrEnum):
    """Typed outcome for triple-barrier labeling."""

    OK = "ok"
    EMPTY_PATH = "empty_path"
    INVALID_ANCHOR = "invalid_anchor"
    NON_FINITE_PATH = "non_finite_path"
    NON_POSITIVE_HORIZON = "non_positive_horizon"
    MISSING_SIGMA = "missing_sigma"
    INVALID_WIDTHS = "invalid_widths"
    NON_POSITIVE_ANCHOR_VALUE = "non_positive_anchor_value"


@dataclass(frozen=True, slots=True)
class BarValues:
    """One bar of a generic value path with optional gap-open fill price."""

    high: float
    low: float
    close: float
    open_value: float | None = None


@dataclass(frozen=True, slots=True)
class BarrierWidths:
    """Sigma-multiple or fractional barrier distances with inheritable horizon."""

    upper_sigma_multiple: float | None = None
    lower_sigma_multiple: float | None = None
    trailing_sigma_multiple: float | None = None
    upper_fraction: float | None = None
    lower_fraction: float | None = None
    trailing_fraction: float | None = None
    horizon: int | None = None

    @property
    def effective_horizon(self) -> int:
        return DEFAULT_HORIZON if self.horizon is None else self.horizon

    def merged_with(self, override: BarrierWidths) -> BarrierWidths:
        changes: dict[str, float | int | None] = {}
        for field in (
            "upper_sigma_multiple",
            "lower_sigma_multiple",
            "trailing_sigma_multiple",
            "upper_fraction",
            "lower_fraction",
            "trailing_fraction",
        ):
            val: float | None = getattr(override, field)
            if val is not None:
                changes[field] = val
        if override.horizon is not None:
            changes["horizon"] = override.horizon
        return replace(self, **changes)


@dataclass(frozen=True, slots=True)
class BarrierPolicy:
    """Partial-override barrier policy resolving ``strategy`` > ``symbol`` > ``default``."""

    default: BarrierWidths
    by_symbol: dict[str, BarrierWidths] | None = None
    by_strategy: dict[str, BarrierWidths] | None = None

    def resolve(
        self,
        *,
        symbol: str | None = None,
        strategy: str | None = None,
    ) -> tuple[BarrierWidths, str]:
        widths = self.default
        source = THRESHOLD_SOURCE_DEFAULT
        if symbol and self.by_symbol and symbol in self.by_symbol:
            widths = widths.merged_with(self.by_symbol[symbol])
            source = f"symbol:{symbol}"
        if strategy and self.by_strategy and strategy in self.by_strategy:
            widths = widths.merged_with(self.by_strategy[strategy])
            source = (
                f"strategy:{strategy}"
                if source == THRESHOLD_SOURCE_DEFAULT
                else f"{source}+strategy:{strategy}"
            )
        return widths, source


@dataclass(frozen=True, slots=True)
class BarrierLabel:
    """One resolved triple-barrier outcome with provenance and occupancy interval."""

    status: BarrierStatus
    label: int
    hit: BarrierHit | None
    anchor_index: int
    exit_index: int
    anchor_value: float
    exit_value: float
    label_return: float
    upper_level: float | None
    lower_level: float | None
    width_basis: WidthBasis | None
    threshold_source: str
    side: LabelSide
    entity: str

    @property
    def is_ok(self) -> bool:
        return self.status is BarrierStatus.OK

    @property
    def interval(self) -> LabelInterval:
        if not self.is_ok:
            return LabelInterval(
                anchor_index=self.anchor_index,
                horizon=self.exit_index - self.anchor_index,
                entity=self.entity,
                status=IntervalStatus.UPSTREAM_FAILED,
            )
        return label_interval(
            anchor_index=self.anchor_index,
            horizon=self.exit_index - self.anchor_index,
            entity=self.entity,
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "label": int(self.label),
            "hit": str(self.hit) if self.hit else None,
            "anchor_index": int(self.anchor_index),
            "exit_index": int(self.exit_index),
            "anchor_value": float(self.anchor_value),
            "exit_value": float(self.exit_value),
            "label_return": float(self.label_return),
            "upper_level": self.upper_level,
            "lower_level": self.lower_level,
            "width_basis": str(self.width_basis) if self.width_basis else None,
            "threshold_source": self.threshold_source,
            "side": str(self.side),
            "entity": self.entity,
        }


def _fail_barrier(
    status: BarrierStatus,
    *,
    anchor_index: int,
    threshold_source: str,
    side: LabelSide,
    entity: str,
) -> BarrierLabel:
    return BarrierLabel(
        status=status,
        label=0,
        hit=None,
        anchor_index=anchor_index,
        exit_index=anchor_index,
        anchor_value=float("nan"),
        exit_value=float("nan"),
        label_return=float("nan"),
        upper_level=None,
        lower_level=None,
        width_basis=None,
        threshold_source=threshold_source,
        side=side,
        entity=entity,
    )


def _effective_stop(
    side: LabelSide,
    lower_level: float | None,
    trailing_level: float | None,
) -> tuple[float | None, BarrierHit | None]:
    if lower_level is None and trailing_level is None:
        return None, None
    if trailing_level is None:
        return lower_level, BarrierHit.LOWER
    if lower_level is None:
        return trailing_level, BarrierHit.TRAILING
    tighter = (
        max(lower_level, trailing_level)
        if side is LabelSide.LONG
        else min(lower_level, trailing_level)
    )
    return tighter, BarrierHit.TRAILING if tighter == trailing_level else BarrierHit.LOWER


def _gap_fill(bar: BarValues, level: float, side: LabelSide, *, is_stop: bool) -> float:
    if bar.open_value is None:
        return level
    breached_from_above = (side is LabelSide.LONG) == is_stop
    gapped = bar.open_value <= level if breached_from_above else bar.open_value >= level
    return bar.open_value if gapped else level


def _resolve_bar(
    *,
    bar: BarValues,
    side: LabelSide,
    upper_level: float | None,
    lower_level: float | None,
    trailing_level: float | None,
) -> tuple[BarrierHit | None, float]:
    stop_level, stop_hit = _effective_stop(side, lower_level, trailing_level)
    is_long = side is LabelSide.LONG
    target_touched = upper_level is not None and (
        bar.high >= upper_level if is_long else bar.low <= upper_level
    )
    stop_touched = stop_level is not None and (
        bar.low <= stop_level if is_long else bar.high >= stop_level
    )
    if stop_touched and stop_level is not None and stop_hit is not None:
        return stop_hit, _gap_fill(bar, stop_level, side, is_stop=True)
    if target_touched and upper_level is not None:
        return BarrierHit.UPPER, _gap_fill(bar, upper_level, side, is_stop=False)
    return None, bar.close


def _guard_barrier(
    path: Sequence[BarValues],
    anchor_index: int,
    widths: BarrierWidths,
    sigma: Sequence[float] | None,
    side: LabelSide,
    threshold_source: str,
    entity: str,
) -> BarrierLabel | None:
    def fail(status: BarrierStatus) -> BarrierLabel:
        return _fail_barrier(
            status,
            anchor_index=anchor_index,
            threshold_source=threshold_source,
            side=side,
            entity=entity,
        )

    if not path:
        return fail(BarrierStatus.EMPTY_PATH)
    if anchor_index < 0 or anchor_index >= len(path) - 1:
        return fail(BarrierStatus.INVALID_ANCHOR)
    if widths.effective_horizon < 1:
        return fail(BarrierStatus.NON_POSITIVE_HORIZON)
    for bar in path:
        if any(not math.isfinite(v) for v in (bar.high, bar.low, bar.close)):
            return fail(BarrierStatus.NON_FINITE_PATH)
        if bar.open_value is not None and not math.isfinite(bar.open_value):
            return fail(BarrierStatus.NON_FINITE_PATH)
    if path[anchor_index].close <= 0.0:
        return fail(BarrierStatus.NON_POSITIVE_ANCHOR_VALUE)
    uses_sigma = any(
        v is not None
        for v in (
            widths.upper_sigma_multiple,
            widths.lower_sigma_multiple,
            widths.trailing_sigma_multiple,
        )
    )
    if uses_sigma:
        if sigma is None or len(sigma) != len(path):
            return fail(BarrierStatus.MISSING_SIGMA)
        scale = sigma[anchor_index]
        if not math.isfinite(scale) or scale <= _MIN_SIGMA:
            return fail(BarrierStatus.MISSING_SIGMA)
    elif all(
        v is None for v in (widths.upper_fraction, widths.lower_fraction, widths.trailing_fraction)
    ):
        return fail(BarrierStatus.INVALID_WIDTHS)
    return None


def _make_barrier_label(
    *,
    hit: BarrierHit,
    anchor_index: int,
    exit_index: int,
    anchor_value: float,
    exit_value: float,
    side: LabelSide,
    upper_level: float | None,
    lower_level: float | None,
    basis: WidthBasis,
    threshold_source: str,
    entity: str,
) -> BarrierLabel:
    direction = 1.0 if side is LabelSide.LONG else -1.0
    label = 1 if hit is BarrierHit.UPPER else (0 if hit is BarrierHit.VERTICAL else -1)
    return BarrierLabel(
        status=BarrierStatus.OK,
        label=label,
        hit=hit,
        anchor_index=anchor_index,
        exit_index=exit_index,
        anchor_value=anchor_value,
        exit_value=exit_value,
        label_return=direction * (exit_value / anchor_value - 1.0),
        upper_level=upper_level,
        lower_level=lower_level,
        width_basis=basis,
        threshold_source=threshold_source,
        side=side,
        entity=entity,
    )


def triple_barrier_label(
    *,
    path: Sequence[BarValues],
    anchor_index: int,
    widths: BarrierWidths,
    sigma: Sequence[float] | None = None,
    side: LabelSide = LabelSide.LONG,
    threshold_source: str = THRESHOLD_SOURCE_DEFAULT,
    entity: str = DEFAULT_ENTITY,
) -> BarrierLabel:
    """Label one event by the first barrier touched along a generic value path."""
    guard = _guard_barrier(path, anchor_index, widths, sigma, side, threshold_source, entity)
    if guard is not None:
        return guard
    anchor_value = path[anchor_index].close
    uses_sigma = any(
        v is not None
        for v in (
            widths.upper_sigma_multiple,
            widths.lower_sigma_multiple,
            widths.trailing_sigma_multiple,
        )
    )
    if uses_sigma and sigma is not None:
        scale = sigma[anchor_index]
        basis = WidthBasis.SIGMA
        upper_d = (
            None if widths.upper_sigma_multiple is None else widths.upper_sigma_multiple * scale
        )
        lower_d = (
            None if widths.lower_sigma_multiple is None else widths.lower_sigma_multiple * scale
        )
        trail_d = (
            None
            if widths.trailing_sigma_multiple is None
            else widths.trailing_sigma_multiple * scale
        )
    else:
        basis = WidthBasis.FRACTION
        upper_d = widths.upper_fraction
        lower_d = widths.lower_fraction
        trail_d = widths.trailing_fraction

    direction = 1.0 if side is LabelSide.LONG else -1.0
    upper_level = anchor_value * (1.0 + direction * upper_d) if upper_d is not None else None
    lower_level = anchor_value * (1.0 - direction * lower_d) if lower_d is not None else None
    trailing_level = anchor_value * (1.0 - direction * trail_d) if trail_d is not None else None
    end_index = min(anchor_index + widths.effective_horizon, len(path) - 1)
    extreme = anchor_value
    for idx in range(anchor_index + 1, end_index + 1):
        bar = path[idx]
        hit, exit_value = _resolve_bar(
            bar=bar,
            side=side,
            upper_level=upper_level,
            lower_level=lower_level,
            trailing_level=trailing_level,
        )
        if hit is not None:
            return _make_barrier_label(
                hit=hit,
                anchor_index=anchor_index,
                exit_index=idx,
                anchor_value=anchor_value,
                exit_value=exit_value,
                side=side,
                upper_level=upper_level,
                lower_level=lower_level,
                basis=basis,
                threshold_source=threshold_source,
                entity=entity,
            )
        if trail_d is not None:
            extreme = max(extreme, bar.high) if side is LabelSide.LONG else min(extreme, bar.low)
            trailing_level = extreme * (1.0 - direction * trail_d)
    return _make_barrier_label(
        hit=BarrierHit.VERTICAL,
        anchor_index=anchor_index,
        exit_index=end_index,
        anchor_value=anchor_value,
        exit_value=path[end_index].close,
        side=side,
        upper_level=upper_level,
        lower_level=lower_level,
        basis=basis,
        threshold_source=threshold_source,
        entity=entity,
    )


class ConcurrencyStatus(StrEnum):
    """Typed outcome for label concurrency and uniqueness calculation."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    INVALID_INTERVAL = "invalid_interval"


@dataclass(frozen=True, slots=True)
class EntityUniqueness:
    """Per-entity decomposition of concurrency and effective sample size."""

    entity: str
    n_labels: int
    n_eff: float
    max_concurrency: int
    mean_concurrency: float

    def to_payload(self) -> dict[str, object]:
        return {
            "entity": self.entity,
            "n_labels": int(self.n_labels),
            "n_eff": float(self.n_eff),
            "max_concurrency": int(self.max_concurrency),
            "mean_concurrency": float(self.mean_concurrency),
        }


@dataclass(frozen=True, slots=True)
class UniquenessResult:
    """Average uniqueness weights, redundancy ratio, and per-entity breakdown."""

    status: ConcurrencyStatus
    uniqueness: tuple[float, ...]
    n_raw: int
    n_eff: float | None
    redundancy_ratio: float | None
    max_concurrency: int | None
    mean_concurrency: float | None
    per_entity: tuple[EntityUniqueness, ...]

    @property
    def is_ok(self) -> bool:
        return self.status is ConcurrencyStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "uniqueness": [float(v) for v in self.uniqueness],
            "n_raw": int(self.n_raw),
            "n_eff": self.n_eff,
            "redundancy_ratio": self.redundancy_ratio,
            "max_concurrency": self.max_concurrency,
            "mean_concurrency": self.mean_concurrency,
            "per_entity": [entry.to_payload() for entry in self.per_entity],
        }


def build_concurrency(intervals: Sequence[LabelInterval]) -> tuple[int, ...]:
    """Difference-array sweep returning per-bar label concurrency ``c_t``."""
    if not intervals:
        return ()
    last = max(interval.last_occupied for interval in intervals)
    difference = [0] * (last + 2)
    for interval in intervals:
        start = max(0, interval.first_occupied)
        end = min(interval.last_occupied, last)
        if end < start:
            continue
        difference[start] += 1
        difference[end + 1] -= 1
    concurrency: list[int] = []
    running = 0
    for value in difference[:-1]:
        running += value
        concurrency.append(running)
    return tuple(concurrency)


def _failed_uniqueness(status: ConcurrencyStatus, n_raw: int) -> UniquenessResult:
    return UniquenessResult(
        status=status,
        uniqueness=(),
        n_raw=n_raw,
        n_eff=None,
        redundancy_ratio=None,
        max_concurrency=None,
        mean_concurrency=None,
        per_entity=(),
    )


def compute_uniqueness(intervals: Sequence[LabelInterval]) -> UniquenessResult:
    """Compute per-label average uniqueness and total effective sample size."""
    if not intervals:
        return _failed_uniqueness(ConcurrencyStatus.EMPTY_INPUT, 0)
    if any(not interval.is_ok for interval in intervals):
        return _failed_uniqueness(ConcurrencyStatus.INVALID_INTERVAL, len(intervals))
    uniqueness = [0.0] * len(intervals)
    per_entity: list[EntityUniqueness] = []
    weighted_concurrency = 0.0
    occupied_bars = 0
    global_max = 0
    for entity, positions in group_by_entity(intervals).items():
        subset = [intervals[pos] for pos in positions]
        concurrency = build_concurrency(subset)
        entity_eff = 0.0
        for pos, interval in zip(positions, subset, strict=True):
            window = concurrency[interval.first_occupied : interval.last_occupied + 1]
            val = math.fsum(1.0 / max(c, 1) for c in window) / len(window) if window else 1.0
            uniqueness[pos] = val
            entity_eff += val
        live = [c for c in concurrency if c > 0]
        entity_max = max(live) if live else 0
        entity_mean = math.fsum(live) / len(live) if live else 0.0
        global_max = max(global_max, entity_max)
        weighted_concurrency += math.fsum(live)
        occupied_bars += len(live)
        per_entity.append(
            EntityUniqueness(
                entity=entity,
                n_labels=len(subset),
                n_eff=entity_eff,
                max_concurrency=entity_max,
                mean_concurrency=entity_mean,
            )
        )
    n_eff = math.fsum(uniqueness)
    n_raw = len(intervals)
    return UniquenessResult(
        status=ConcurrencyStatus.OK,
        uniqueness=tuple(uniqueness),
        n_raw=n_raw,
        n_eff=n_eff,
        redundancy_ratio=n_raw / n_eff if n_eff > 0.0 else None,
        max_concurrency=global_max,
        mean_concurrency=weighted_concurrency / occupied_bars if occupied_bars else None,
        per_entity=tuple(sorted(per_entity, key=lambda entry: entry.entity)),
    )


def effective_sample_size(intervals: Sequence[LabelInterval]) -> float | None:
    """Return ``N_eff`` across ``intervals``, or ``None`` on invalid input."""
    return compute_uniqueness(intervals).n_eff


class WeightScheme(StrEnum):
    """Sample-weight construction scheme."""

    UNIQUENESS_X_RETURN = "uniqueness_x_return"
    UNIQUENESS_ONLY = "uniqueness_only"
    RETURN_ONLY = "return_only"
    EQUAL = "equal"


class WeightStatus(StrEnum):
    """Typed outcome for sample-weight computation."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    LENGTH_MISMATCH = "length_mismatch"
    NON_FINITE_INPUT = "non_finite_input"
    UNIQUENESS_OUT_OF_RANGE = "uniqueness_out_of_range"
    DEGENERATE_TOTAL = "degenerate_total"
    INVALID_LAST_WEIGHT = "invalid_last_weight"


@dataclass(frozen=True, slots=True)
class WeightResult:
    """Normalized weights (summing to ``n``) and Kish effective sample size."""

    status: WeightStatus
    weights: tuple[float, ...]
    scheme: WeightScheme
    kish_effective_size: float | None

    @property
    def is_ok(self) -> bool:
        return self.status is WeightStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "scheme": str(self.scheme),
            "weights": [float(v) for v in self.weights],
            "kish_effective_size": self.kish_effective_size,
        }


def _kish(weights: tuple[float, ...]) -> float:
    total = math.fsum(weights)
    squares = math.fsum(v * v for v in weights)
    return 0.0 if squares <= 0.0 else total * total / squares


def _failed_weight(status: WeightStatus, scheme: WeightScheme) -> WeightResult:
    return WeightResult(status=status, weights=(), scheme=scheme, kish_effective_size=None)


def sample_weights(
    *,
    uniqueness: Sequence[float],
    returns: Sequence[float],
    scheme: WeightScheme = WeightScheme.UNIQUENESS_X_RETURN,
) -> WeightResult:
    """Combine uniqueness and absolute return magnitude into normalized weights."""
    if not uniqueness:
        return _failed_weight(WeightStatus.EMPTY_INPUT, scheme)
    if len(uniqueness) != len(returns):
        return _failed_weight(WeightStatus.LENGTH_MISMATCH, scheme)
    if any(not math.isfinite(v) for v in (*uniqueness, *returns)):
        return _failed_weight(WeightStatus.NON_FINITE_INPUT, scheme)
    if any(v < 0.0 or v > 1.0 for v in uniqueness):
        return _failed_weight(WeightStatus.UNIQUENESS_OUT_OF_RANGE, scheme)
    if scheme is WeightScheme.UNIQUENESS_X_RETURN:
        raw = [u * abs(r) for u, r in zip(uniqueness, returns, strict=True)]
    elif scheme is WeightScheme.UNIQUENESS_ONLY:
        raw = [float(u) for u in uniqueness]
    elif scheme is WeightScheme.RETURN_ONLY:
        raw = [abs(float(r)) for r in returns]
    else:
        raw = [1.0] * len(uniqueness)
    total = math.fsum(raw)
    if total <= 0.0:
        return _failed_weight(WeightStatus.DEGENERATE_TOTAL, scheme)
    count = len(raw)
    normalized = tuple(v * count / total for v in raw)
    return WeightResult(
        status=WeightStatus.OK,
        weights=normalized,
        scheme=scheme,
        kish_effective_size=_kish(normalized),
    )


def time_decay(
    *,
    uniqueness: Sequence[float],
    last_weight: float = 0.5,
) -> WeightResult:
    """Linear decay along cumulative uniqueness (``last_weight`` in ``(-1, 1]``)."""
    if not uniqueness:
        return _failed_weight(WeightStatus.EMPTY_INPUT, WeightScheme.UNIQUENESS_ONLY)
    if any(not math.isfinite(v) for v in uniqueness):
        return _failed_weight(WeightStatus.NON_FINITE_INPUT, WeightScheme.UNIQUENESS_ONLY)
    if any(v < 0.0 or v > 1.0 for v in uniqueness):
        return _failed_weight(WeightStatus.UNIQUENESS_OUT_OF_RANGE, WeightScheme.UNIQUENESS_ONLY)
    if not math.isfinite(last_weight) or last_weight > 1.0 or last_weight <= -1.0:
        return _failed_weight(WeightStatus.INVALID_LAST_WEIGHT, WeightScheme.UNIQUENESS_ONLY)
    cumulative: list[float] = []
    running = 0.0
    for val in uniqueness:
        running += val
        cumulative.append(running)
    if running <= 0.0:
        return _failed_weight(WeightStatus.DEGENERATE_TOTAL, WeightScheme.UNIQUENESS_ONLY)
    slope = (
        (1.0 - last_weight) / running
        if last_weight >= 0.0
        else 1.0 / ((last_weight + 1.0) * running)
    )
    intercept = 1.0 - slope * running
    raw = [max(0.0, intercept + slope * val) for val in cumulative]
    decayed_total = math.fsum(raw)
    if decayed_total <= 0.0:
        return _failed_weight(WeightStatus.DEGENERATE_TOTAL, WeightScheme.UNIQUENESS_ONLY)
    count = len(raw)
    normalized = tuple(v * count / decayed_total for v in raw)
    return WeightResult(
        status=WeightStatus.OK,
        weights=normalized,
        scheme=WeightScheme.UNIQUENESS_ONLY,
        kish_effective_size=_kish(normalized),
    )


def combine_weights(*weight_sets: Sequence[float]) -> WeightResult:
    """Multiply multiple non-negative weight vectors and renormalize to sum to ``n``."""
    if not weight_sets or not weight_sets[0]:
        return _failed_weight(WeightStatus.EMPTY_INPUT, WeightScheme.EQUAL)
    count = len(weight_sets[0])
    if any(len(vals) != count for vals in weight_sets):
        return _failed_weight(WeightStatus.LENGTH_MISMATCH, WeightScheme.EQUAL)
    raw = [1.0] * count
    for vals in weight_sets:
        for idx, val in enumerate(vals):
            if not math.isfinite(val) or val < 0.0:
                return _failed_weight(WeightStatus.NON_FINITE_INPUT, WeightScheme.EQUAL)
            raw[idx] *= val
    total = math.fsum(raw)
    if total <= 0.0:
        return _failed_weight(WeightStatus.DEGENERATE_TOTAL, WeightScheme.EQUAL)
    normalized = tuple(v * count / total for v in raw)
    return WeightResult(
        status=WeightStatus.OK,
        weights=normalized,
        scheme=WeightScheme.EQUAL,
        kish_effective_size=_kish(normalized),
    )


class SequentialStatus(StrEnum):
    """Typed outcome for sequential and uniform bootstrap draws."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    INVALID_INTERVAL = "invalid_interval"
    INVALID_DRAWS = "invalid_draws"
    EXHAUSTED_WITHOUT_REPLACEMENT = "exhausted_without_replacement"
    BUDGET_EXCEEDED = "budget_exceeded"
    MULTI_ENTITY_UNSUPPORTED = "multi_entity_unsupported"


@dataclass(frozen=True, slots=True)
class SequentialBootstrapResult:
    """Bootstrap index draw order paired with realized average drawn uniqueness."""

    status: SequentialStatus
    order: tuple[int, ...]
    mean_drawn_uniqueness: float | None
    n_candidates: int
    n_draws: int

    @property
    def is_ok(self) -> bool:
        return self.status is SequentialStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "order": [int(v) for v in self.order],
            "mean_drawn_uniqueness": self.mean_drawn_uniqueness,
            "n_candidates": int(self.n_candidates),
            "n_draws": int(self.n_draws),
        }


def _failed_seq(
    status: SequentialStatus, n_candidates: int, n_draws: int
) -> SequentialBootstrapResult:
    return SequentialBootstrapResult(
        status=status,
        order=(),
        mean_drawn_uniqueness=None,
        n_candidates=n_candidates,
        n_draws=n_draws,
    )


def _marginal_uniqueness(interval: LabelInterval, concurrency: list[int]) -> float:
    start, end = interval.first_occupied, interval.last_occupied
    if end < start:
        return 0.0
    total = 0.0
    count = 0
    for bar in range(start, end + 1):
        live = concurrency[bar] if 0 <= bar < len(concurrency) else 0
        total += 1.0 / (live + 1.0)
        count += 1
    return total / count if count else 0.0


def _weighted_choice(scores: list[float], total: float, rng: random.Random) -> int:
    target = rng.random() * total
    running = 0.0
    for idx, score in enumerate(scores):
        running += score
        if running >= target:
            return idx
    return len(scores) - 1


def sequential_bootstrap(
    intervals: Sequence[LabelInterval],
    *,
    n_draws: int | None = None,
    with_replacement: bool = True,
    seed: int = 0,
) -> SequentialBootstrapResult:
    """Draw single-entity label indices weighted by marginal uniqueness."""
    n_candidates = len(intervals)
    if n_candidates < 1:
        return _failed_seq(SequentialStatus.EMPTY_INPUT, 0, 0)
    if any(not interval.is_ok for interval in intervals):
        return _failed_seq(SequentialStatus.INVALID_INTERVAL, n_candidates, 0)
    if len({interval.entity for interval in intervals}) > 1:
        return _failed_seq(SequentialStatus.MULTI_ENTITY_UNSUPPORTED, n_candidates, n_draws or 0)
    draws = n_candidates if n_draws is None else int(n_draws)
    if draws < 1:
        return _failed_seq(SequentialStatus.INVALID_DRAWS, n_candidates, draws)
    if not with_replacement and draws > n_candidates:
        return _failed_seq(SequentialStatus.EXHAUSTED_WITHOUT_REPLACEMENT, n_candidates, draws)
    mean_horizon = math.fsum(i.occupied_length for i in intervals) / n_candidates
    if draws * n_candidates * max(mean_horizon, 1.0) > SEQUENTIAL_BOOTSTRAP_BUDGET:
        return _failed_seq(SequentialStatus.BUDGET_EXCEEDED, n_candidates, draws)

    concurrency = [0] * (max(i.last_occupied for i in intervals) + 1)
    available = [True] * n_candidates
    rng = random.Random(seed)
    order: list[int] = []
    drawn_u: list[float] = []
    for _ in range(draws):
        scores = [
            _marginal_uniqueness(intervals[idx], concurrency)
            if with_replacement or available[idx]
            else 0.0
            for idx in range(n_candidates)
        ]
        total = math.fsum(scores)
        if total <= 0.0:
            pool = [idx for idx in range(n_candidates) if with_replacement or available[idx]]
            if not pool:
                return _failed_seq(
                    SequentialStatus.EXHAUSTED_WITHOUT_REPLACEMENT, n_candidates, draws
                )
            chosen = rng.choice(pool)
        else:
            chosen = _weighted_choice(scores, total, rng)
        order.append(chosen)
        drawn_u.append(_marginal_uniqueness(intervals[chosen], concurrency))
        interval = intervals[chosen]
        for bar in range(interval.first_occupied, interval.last_occupied + 1):
            if 0 <= bar < len(concurrency):
                concurrency[bar] += 1
        if not with_replacement:
            available[chosen] = False
    return SequentialBootstrapResult(
        status=SequentialStatus.OK,
        order=tuple(order),
        mean_drawn_uniqueness=math.fsum(drawn_u) / len(drawn_u),
        n_candidates=n_candidates,
        n_draws=draws,
    )


def uniform_bootstrap(
    intervals: Sequence[LabelInterval],
    *,
    n_draws: int | None = None,
    seed: int = 0,
) -> SequentialBootstrapResult:
    """Uniform bootstrap baseline measuring average drawn uniqueness on the same scale."""
    n_candidates = len(intervals)
    if n_candidates < 1:
        return _failed_seq(SequentialStatus.EMPTY_INPUT, 0, 0)
    if any(not interval.is_ok for interval in intervals):
        return _failed_seq(SequentialStatus.INVALID_INTERVAL, n_candidates, 0)
    draws = n_candidates if n_draws is None else int(n_draws)
    if draws < 1:
        return _failed_seq(SequentialStatus.INVALID_DRAWS, n_candidates, draws)
    concurrency = [0] * (max(i.last_occupied for i in intervals) + 1)
    rng = random.Random(seed)
    order: list[int] = []
    drawn_u: list[float] = []
    for _ in range(draws):
        chosen = rng.randrange(n_candidates)
        order.append(chosen)
        drawn_u.append(_marginal_uniqueness(intervals[chosen], concurrency))
        interval = intervals[chosen]
        for bar in range(interval.first_occupied, interval.last_occupied + 1):
            if 0 <= bar < len(concurrency):
                concurrency[bar] += 1
    return SequentialBootstrapResult(
        status=SequentialStatus.OK,
        order=tuple(order),
        mean_drawn_uniqueness=math.fsum(drawn_u) / len(drawn_u),
        n_candidates=n_candidates,
        n_draws=draws,
    )


class BetSizeMethod(StrEnum):
    """Probability-to-size mapping curve."""

    LINEAR = "linear"
    SIGMOID = "sigmoid"
    DISCRETE = "discrete"


class MetaStatus(StrEnum):
    """Typed outcome for meta-labeling and bet sizing."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    LENGTH_MISMATCH = "length_mismatch"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_PROBABILITY = "invalid_probability"
    INVALID_SCALE = "invalid_scale"
    INVALID_THRESHOLD = "invalid_threshold"


@dataclass(frozen=True, slots=True)
class MetaLabelResult:
    """Binary act/skip meta-labels (``None`` where the primary signal was flat)."""

    status: MetaStatus
    labels: tuple[int | None, ...]
    n_actionable: int
    n_positive: int

    @property
    def is_ok(self) -> bool:
        return self.status is MetaStatus.OK

    @property
    def base_rate(self) -> float | None:
        return None if self.n_actionable <= 0 else self.n_positive / self.n_actionable

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "labels": list(self.labels),
            "n_actionable": int(self.n_actionable),
            "n_positive": int(self.n_positive),
            "base_rate": self.base_rate,
        }


@dataclass(frozen=True, slots=True)
class BetSizeResult:
    """Position multipliers in ``[0, 1]`` derived from meta-model probabilities."""

    status: MetaStatus
    sizes: tuple[float, ...]
    method: BetSizeMethod
    n_zero: int

    @property
    def is_ok(self) -> bool:
        return self.status is MetaStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "sizes": [float(v) for v in self.sizes],
            "method": str(self.method),
            "n_zero": int(self.n_zero),
        }


def meta_labels(
    *,
    primary_signals: Sequence[float],
    realized_returns: Sequence[float],
    profit_threshold: float = 0.0,
) -> MetaLabelResult:
    """Grade non-zero primary signals as profitable (1) or not (0) net of ``profit_threshold``."""
    if not primary_signals:
        return MetaLabelResult(MetaStatus.EMPTY_INPUT, (), 0, 0)
    if len(primary_signals) != len(realized_returns):
        return MetaLabelResult(MetaStatus.LENGTH_MISMATCH, (), 0, 0)
    if any(not math.isfinite(v) for v in (*primary_signals, *realized_returns, profit_threshold)):
        return MetaLabelResult(MetaStatus.NON_FINITE_INPUT, (), 0, 0)
    labels: list[int | None] = []
    actionable = 0
    positive = 0
    for sig, ret in zip(primary_signals, realized_returns, strict=True):
        if sig == 0.0:
            labels.append(None)
            continue
        actionable += 1
        outcome = 1 if (1.0 if sig > 0.0 else -1.0) * ret > profit_threshold else 0
        positive += outcome
        labels.append(outcome)
    return MetaLabelResult(MetaStatus.OK, tuple(labels), actionable, positive)


def bet_sizes(
    *,
    probabilities: Sequence[float],
    method: BetSizeMethod = BetSizeMethod.SIGMOID,
    scale: float = 4.0,
    threshold: float = 0.5,
) -> BetSizeResult:
    """Map meta-model probabilities to non-negative position multipliers in ``[0, 1]``."""
    if not probabilities:
        return BetSizeResult(MetaStatus.EMPTY_INPUT, (), method, 0)
    if any(not math.isfinite(v) for v in probabilities):
        return BetSizeResult(MetaStatus.NON_FINITE_INPUT, (), method, 0)
    if any(v < 0.0 or v > 1.0 for v in probabilities):
        return BetSizeResult(MetaStatus.INVALID_PROBABILITY, (), method, 0)
    if method is BetSizeMethod.SIGMOID and (not math.isfinite(scale) or scale <= 0.0):
        return BetSizeResult(MetaStatus.INVALID_SCALE, (), method, 0)
    if method is BetSizeMethod.DISCRETE and not 0.0 <= threshold <= 1.0:
        return BetSizeResult(MetaStatus.INVALID_THRESHOLD, (), method, 0)
    sizes: list[float] = []
    for prob in probabilities:
        if method is BetSizeMethod.LINEAR:
            raw = 2.0 * (prob - 0.5)
        elif method is BetSizeMethod.SIGMOID:
            raw = 2.0 / (1.0 + math.exp(-(prob - 0.5) * scale)) - 1.0
        else:
            raw = 1.0 if prob > threshold else 0.0
        sizes.append(max(0.0, min(1.0, raw)))
    return BetSizeResult(MetaStatus.OK, tuple(sizes), method, sum(1 for v in sizes if v <= 0.0))


class BridgeStatus(StrEnum):
    """Typed outcome for overlap-discounted Sharpe observation construction."""

    OK = "ok"
    LENGTH_MISMATCH = "length_mismatch"
    UNIQUENESS_FAILED = "uniqueness_failed"
    DEGENERATE_RETURNS = "degenerate_returns"
    INSUFFICIENT_EFFECTIVE_SAMPLE = "insufficient_effective_sample"


@dataclass(frozen=True, slots=True)
class DiscountedObservation:
    """``SharpeObservation`` paired with label-overlap discount metadata."""

    status: BridgeStatus
    observation: SharpeObservation
    n_raw: int
    n_eff: float | None
    redundancy_ratio: float | None

    @property
    def is_ok(self) -> bool:
        return self.status is BridgeStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "observation": self.observation.to_payload(),
            "n_raw": int(self.n_raw),
            "n_eff": self.n_eff,
            "redundancy_ratio": self.redundancy_ratio,
        }


def _failed_bridge(
    status: BridgeStatus,
    n_raw: int,
    n_eff: float | None,
    redundancy_ratio: float | None,
) -> DiscountedObservation:
    return DiscountedObservation(
        status=status,
        observation=SharpeObservation(
            value=0.0,
            n_observations=0,
            periods_per_year=1.0,
            status=SharpeObservationStatus.INVALID_OBSERVATIONS,
        ),
        n_raw=n_raw,
        n_eff=n_eff,
        redundancy_ratio=redundancy_ratio,
    )


def observation_from_labeled_returns(
    *,
    returns: Sequence[float],
    intervals: Sequence[LabelInterval],
    periods_per_year: float,
    uniqueness_discount: bool = True,
) -> DiscountedObservation:
    """Construct a native ``SharpeObservation`` using ``floor(N_eff)`` when discounted."""
    if len(returns) != len(intervals):
        return _failed_bridge(BridgeStatus.LENGTH_MISMATCH, len(returns), None, None)
    uniqueness = compute_uniqueness(intervals)
    if uniqueness.status is not ConcurrencyStatus.OK or uniqueness.n_eff is None:
        return _failed_bridge(BridgeStatus.UNIQUENESS_FAILED, len(returns), None, None)
    finite = [float(v) for v in returns if math.isfinite(v)]
    if len(finite) != len(returns) or len(finite) < 2:
        return _failed_bridge(
            BridgeStatus.DEGENERATE_RETURNS,
            len(returns),
            uniqueness.n_eff,
            uniqueness.redundancy_ratio,
        )
    variance = sample_variance_ddof(finite, ddof=1)
    if not math.isfinite(variance) or variance <= 0.0:
        return _failed_bridge(
            BridgeStatus.DEGENERATE_RETURNS,
            len(returns),
            uniqueness.n_eff,
            uniqueness.redundancy_ratio,
        )
    count = math.floor(uniqueness.n_eff) if uniqueness_discount else len(returns)
    if count < 2:
        return _failed_bridge(
            BridgeStatus.INSUFFICIENT_EFFECTIVE_SAMPLE,
            len(returns),
            uniqueness.n_eff,
            uniqueness.redundancy_ratio,
        )
    obs = native_sharpe(
        value=sample_mean(finite) / math.sqrt(variance),
        n_observations=count,
        periods_per_year=periods_per_year,
        sample_unit=DISCOUNTED_SAMPLE_UNIT if uniqueness_discount else RAW_SAMPLE_UNIT,
        skewness=_finite_or_zero(sample_skewness(finite)),
        excess_kurtosis=_finite_or_zero(sample_excess_kurtosis(finite)),
    )
    return DiscountedObservation(
        status=BridgeStatus.OK,
        observation=obs,
        n_raw=len(returns),
        n_eff=uniqueness.n_eff,
        redundancy_ratio=uniqueness.redundancy_ratio,
    )


__all__ = [
    "DEFAULT_ENTITY",
    "DEFAULT_HORIZON",
    "DISCOUNTED_SAMPLE_UNIT",
    "RAW_SAMPLE_UNIT",
    "SEQUENTIAL_BOOTSTRAP_BUDGET",
    "BarValues",
    "BarrierHit",
    "BarrierLabel",
    "BarrierPolicy",
    "BarrierStatus",
    "BarrierWidths",
    "BetSizeMethod",
    "BetSizeResult",
    "BridgeStatus",
    "ConcurrencyStatus",
    "DiscountedObservation",
    "EntityUniqueness",
    "IntervalStatus",
    "LabelInterval",
    "LabelSide",
    "MetaLabelResult",
    "MetaStatus",
    "SequentialBootstrapResult",
    "SequentialStatus",
    "UniquenessResult",
    "WeightResult",
    "WeightScheme",
    "WeightStatus",
    "WidthBasis",
    "bet_sizes",
    "build_concurrency",
    "combine_weights",
    "compute_uniqueness",
    "effective_sample_size",
    "group_by_entity",
    "interval_from_closed_bar_range",
    "label_interval",
    "meta_labels",
    "observation_from_labeled_returns",
    "sample_weights",
    "sequential_bootstrap",
    "time_decay",
    "triple_barrier_label",
    "uniform_bootstrap",
]
