"""Stationarity diagnostics: fractional differencing, ADF, SADF, and CUSUM-of-squares.

Pure-Python module composing ``core.linalg.{correlation_matrix, solve_with_inverse_diagonal}``:
- ``fractional_weights`` / ``fractional_difference`` / ``search_min_stationary_d`` compute
  fixed-width binomial fractional differences and the full memory-retention vs. stationarity curve.
- ``adf_test`` reports the Augmented Dickey-Fuller t-statistic alongside attributed
  MacKinnon (1994, 2010) critical values without hiding the benchmark.
- ``sadf`` / ``simulate_sadf_critical_values`` locate explosive or regime-shifting endpoints
  via Phillips-Shi-Yu (2015) supremum ADF with exact-configuration null simulation.
- ``cusum_of_squares`` detects variance breaks using Brown-Durbin-Evans (1975) bounds scaled
  by ``1 / sqrt(n / 2)`` effective steps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.linalg import correlation_matrix, solve_with_inverse_diagonal

MAX_WINDOW_WIDTH: Final[int] = 5_000
DEFAULT_WEIGHT_THRESHOLD: Final[float] = 1e-2
_MIN_USABLE_OBSERVATIONS: Final[int] = 60

ADF_CRITICAL_VALUE_SOURCE: Final[str] = "MacKinnon (1994, 2010) asymptotic critical values"
_MIN_REGRESSION_ROWS: Final[int] = 30

CUSUM_SQUARES_BOUNDARY_CONSTANTS: Final[dict[float, float]] = {
    0.01: 1.628,
    0.05: 1.358,
    0.10: 1.224,
}
CUSUM_SQUARES_BOUNDARY_SOURCE: Final[str] = (
    "Brown-Durbin-Evans (1975) asymptotic bounds, Edgerton-Wells refinement"
)
DEFAULT_MIN_WINDOW: Final[int] = 80
DEFAULT_START_STEP: Final[int] = 5
DEFAULT_ORDER_GRID: Final[tuple[float, ...]] = tuple(index / 100.0 for index in range(0, 101))

_LCG_MULTIPLIER: Final[int] = 1103515245
_LCG_INCREMENT: Final[int] = 12345
_LCG_MODULUS: Final[int] = 2**31
_LCG_SHIFT: Final[int] = 16


def _opt_float(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


class FracDiffStatus(StrEnum):
    """Typed outcome for fixed-width fractional differencing."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_ORDER = "invalid_order"
    INVALID_THRESHOLD = "invalid_threshold"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"


@dataclass(frozen=True, slots=True)
class FracDiffResult:
    """Fractionally differenced series together with window cost and memory retention."""

    status: FracDiffStatus
    values: tuple[float, ...]
    weights: tuple[float, ...]
    order: float
    weight_threshold: float
    n_input: int
    memory_retention: float | None

    @property
    def is_ok(self) -> bool:
        return self.status is FracDiffStatus.OK

    @property
    def window_width(self) -> int:
        return len(self.weights)

    @property
    def discarded_observations(self) -> int:
        return max(0, self.window_width - 1)

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "order": float(self.order),
            "weight_threshold": float(self.weight_threshold),
            "window_width": int(self.window_width),
            "discarded_observations": int(self.discarded_observations),
            "n_input": int(self.n_input),
            "n_output": len(self.values),
            "memory_retention": _opt_float(self.memory_retention),
        }


def fractional_weights(
    order: float,
    *,
    weight_threshold: float = DEFAULT_WEIGHT_THRESHOLD,
    max_width: int = MAX_WINDOW_WIDTH,
) -> tuple[float, ...]:
    """Fixed-width binomial expansion weights truncated below ``weight_threshold``."""
    if order < 0.0 or not math.isfinite(order) or weight_threshold <= 0.0:
        return ()
    weights = [1.0]
    index = 1
    while index < max_width:
        following = -weights[-1] * (order - index + 1) / index
        if abs(following) < weight_threshold:
            break
        weights.append(following)
        index += 1
    return tuple(weights)


def _failed_fracdiff(
    status: FracDiffStatus,
    *,
    order: float,
    weight_threshold: float,
    n_input: int,
    weights: tuple[float, ...] = (),
) -> FracDiffResult:
    return FracDiffResult(
        status=status,
        values=(),
        weights=weights,
        order=order,
        weight_threshold=weight_threshold,
        n_input=n_input,
        memory_retention=None,
    )


def fractional_difference(
    series: Sequence[float],
    *,
    order: float,
    weight_threshold: float = DEFAULT_WEIGHT_THRESHOLD,
    min_usable: int = _MIN_USABLE_OBSERVATIONS,
) -> FracDiffResult:
    """Apply fixed-width fractional differencing and measure Pearson memory retention."""
    values = [float(value) for value in series]
    n_input = len(values)
    if weight_threshold <= 0.0 or not math.isfinite(weight_threshold):
        return _failed_fracdiff(
            FracDiffStatus.INVALID_THRESHOLD,
            order=order,
            weight_threshold=weight_threshold,
            n_input=n_input,
        )
    if order < 0.0 or not math.isfinite(order):
        return _failed_fracdiff(
            FracDiffStatus.INVALID_ORDER,
            order=order,
            weight_threshold=weight_threshold,
            n_input=n_input,
        )
    if not values:
        return _failed_fracdiff(
            FracDiffStatus.EMPTY_INPUT,
            order=order,
            weight_threshold=weight_threshold,
            n_input=0,
        )
    if any(not math.isfinite(value) for value in values):
        return _failed_fracdiff(
            FracDiffStatus.NON_FINITE_INPUT,
            order=order,
            weight_threshold=weight_threshold,
            n_input=n_input,
        )
    weights = fractional_weights(order, weight_threshold=weight_threshold)
    width = len(weights)
    if n_input - width + 1 < min_usable:
        return _failed_fracdiff(
            FracDiffStatus.INSUFFICIENT_OBSERVATIONS,
            order=order,
            weight_threshold=weight_threshold,
            n_input=n_input,
            weights=weights,
        )
    transformed = [
        sum(weights[offset] * values[index - offset] for offset in range(width))
        for index in range(width - 1, n_input)
    ]
    matrix = correlation_matrix([transformed, values[width - 1 :]])
    retention = matrix[0][1] if matrix is not None else None
    return FracDiffResult(
        status=FracDiffStatus.OK,
        values=tuple(transformed),
        weights=weights,
        order=order,
        weight_threshold=weight_threshold,
        n_input=n_input,
        memory_retention=retention,
    )


class AdfRegression(StrEnum):
    """Deterministic terms included in the Augmented Dickey-Fuller regression."""

    CONSTANT = "c"
    CONSTANT_TREND = "ct"
    NONE = "n"


ADF_CRITICAL_VALUES: Final[dict[AdfRegression, dict[float, float]]] = {
    AdfRegression.CONSTANT: {0.01: -3.43, 0.05: -2.86, 0.10: -2.57},
    AdfRegression.CONSTANT_TREND: {0.01: -3.96, 0.05: -3.41, 0.10: -3.12},
    AdfRegression.NONE: {0.01: -2.56, 0.05: -1.94, 0.10: -1.62},
}


class AdfStatus(StrEnum):
    """Typed outcome for the Augmented Dickey-Fuller test."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_LAGS = "invalid_lags"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    SINGULAR_DESIGN = "singular_design"


@dataclass(frozen=True, slots=True)
class AdfResult:
    """ADF statistic paired with specification and MacKinnon critical values."""

    status: AdfStatus
    t_statistic: float | None
    coefficient: float | None
    lags: int
    n_rows: int
    regression: AdfRegression
    critical_values: dict[float, float]
    critical_value_source: str

    @property
    def is_ok(self) -> bool:
        return self.status is AdfStatus.OK

    def is_stationary_at(self, level: float) -> bool | None:
        if not self.is_ok or self.t_statistic is None:
            return None
        critical = self.critical_values.get(level)
        if critical is None:
            return None
        return self.t_statistic < critical

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "t_statistic": _opt_float(self.t_statistic),
            "coefficient": _opt_float(self.coefficient),
            "lags": int(self.lags),
            "n_rows": int(self.n_rows),
            "regression": str(self.regression),
            "critical_values": {str(level): value for level, value in self.critical_values.items()},
            "critical_value_source": self.critical_value_source,
        }


def _failed_adf(
    status: AdfStatus,
    *,
    lags: int,
    regression: AdfRegression,
    n_rows: int = 0,
) -> AdfResult:
    return AdfResult(
        status=status,
        t_statistic=None,
        coefficient=None,
        lags=lags,
        n_rows=n_rows,
        regression=regression,
        critical_values=dict(ADF_CRITICAL_VALUES[regression]),
        critical_value_source=ADF_CRITICAL_VALUE_SOURCE,
    )


def _design_row(
    regression: AdfRegression,
    level: float,
    lagged_differences: list[float],
    time_index: int,
) -> list[float]:
    row: list[float] = []
    if regression is not AdfRegression.NONE:
        row.append(1.0)
    if regression is AdfRegression.CONSTANT_TREND:
        row.append(float(time_index))
    row.append(level)
    row.extend(lagged_differences)
    return row


def _level_column(regression: AdfRegression) -> int:
    column = 0
    if regression is not AdfRegression.NONE:
        column += 1
    if regression is AdfRegression.CONSTANT_TREND:
        column += 1
    return column


def _fit_level_coefficient(
    rows: list[list[float]],
    targets: list[float],
    *,
    regression: AdfRegression,
) -> tuple[float, float] | None:
    n_rows = len(rows)
    width = len(rows[0]) if rows else 0
    if width == 0 or n_rows <= width:
        return None
    gram = [
        [sum(row[left] * row[right] for row in rows) for right in range(width)]
        for left in range(width)
    ]
    moment = [
        sum(row[col] * target for row, target in zip(rows, targets, strict=True))
        for col in range(width)
    ]
    solved = solve_with_inverse_diagonal(gram, moment)
    if solved is None:
        return None
    coefficients, inverse_diagonal = solved
    residuals = [
        target - sum(coefficients[col] * row[col] for col in range(width))
        for row, target in zip(rows, targets, strict=True)
    ]
    variance = sum(value * value for value in residuals) / (n_rows - width)
    column = _level_column(regression)
    standard_error = math.sqrt(max(0.0, variance * inverse_diagonal[column]))
    if standard_error <= 0.0:
        return None
    return coefficients[column], standard_error


def adf_test(
    series: Sequence[float],
    *,
    lags: int = 1,
    regression: AdfRegression = AdfRegression.CONSTANT,
) -> AdfResult:
    """Compute Augmented Dickey-Fuller t-statistic on the lagged level coefficient."""
    values = [float(value) for value in series]
    if lags < 0:
        return _failed_adf(AdfStatus.INVALID_LAGS, lags=lags, regression=regression)
    if not values:
        return _failed_adf(AdfStatus.EMPTY_INPUT, lags=lags, regression=regression)
    if any(not math.isfinite(value) for value in values):
        return _failed_adf(AdfStatus.NON_FINITE_INPUT, lags=lags, regression=regression)
    differences = [values[idx] - values[idx - 1] for idx in range(1, len(values))]
    rows: list[list[float]] = []
    targets: list[float] = []
    for pos in range(lags, len(differences)):
        lagged = [differences[pos - offset - 1] for offset in range(lags)]
        rows.append(_design_row(regression, values[pos], lagged, pos))
        targets.append(differences[pos])
    if len(rows) < _MIN_REGRESSION_ROWS:
        return _failed_adf(
            AdfStatus.INSUFFICIENT_OBSERVATIONS,
            lags=lags,
            regression=regression,
            n_rows=len(rows),
        )
    fitted = _fit_level_coefficient(rows, targets, regression=regression)
    if fitted is None:
        return _failed_adf(
            AdfStatus.SINGULAR_DESIGN,
            lags=lags,
            regression=regression,
            n_rows=len(rows),
        )
    coefficient, standard_error = fitted
    return AdfResult(
        status=AdfStatus.OK,
        t_statistic=coefficient / standard_error,
        coefficient=coefficient,
        lags=lags,
        n_rows=len(rows),
        regression=regression,
        critical_values=dict(ADF_CRITICAL_VALUES[regression]),
        critical_value_source=ADF_CRITICAL_VALUE_SOURCE,
    )


class BreakStatus(StrEnum):
    """Typed outcome for SADF and CUSUM-of-squares structural break tests."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    NON_FINITE_INPUT = "non_finite_input"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    INVALID_WINDOW = "invalid_window"
    INVALID_TRIALS = "invalid_trials"
    DEGENERATE_SERIES = "degenerate_series"


@dataclass(frozen=True, slots=True)
class SadfResult:
    """Supremum ADF statistic series per endpoint with exact scan configuration."""

    status: BreakStatus
    statistics: tuple[float, ...]
    endpoints: tuple[int, ...]
    peak_statistic: float | None
    peak_index: int | None
    min_window: int
    start_step: int
    fits_performed: int

    @property
    def is_ok(self) -> bool:
        return self.status is BreakStatus.OK

    def exceedances_at(self, critical_value: float) -> tuple[int, ...]:
        if not self.is_ok:
            return ()
        return tuple(
            endpoint
            for endpoint, stat in zip(self.endpoints, self.statistics, strict=True)
            if stat > critical_value
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "n_endpoints": len(self.endpoints),
            "peak_statistic": _opt_float(self.peak_statistic),
            "peak_index": self.peak_index,
            "min_window": int(self.min_window),
            "start_step": int(self.start_step),
            "fits_performed": int(self.fits_performed),
        }


@dataclass(frozen=True, slots=True)
class SadfCriticalValues:
    """Simulated random-walk null quantiles for an exact SADF configuration."""

    status: BreakStatus
    quantiles: dict[float, float]
    trials: int
    seed: int
    n_observations: int
    min_window: int
    start_step: int

    @property
    def is_ok(self) -> bool:
        return self.status is BreakStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "quantiles": {str(k): float(v) for k, v in self.quantiles.items()},
            "trials": int(self.trials),
            "seed": int(self.seed),
            "n_observations": int(self.n_observations),
            "min_window": int(self.min_window),
            "start_step": int(self.start_step),
        }


@dataclass(frozen=True, slots=True)
class VarianceBreakResult:
    """Largest CUSUM-of-squares deviation, location, and Brown-Durbin-Evans bound."""

    status: BreakStatus
    statistic: float | None
    break_index: int | None
    boundary: float | None
    level: float
    boundary_source: str
    n_observations: int

    @property
    def is_ok(self) -> bool:
        return self.status is BreakStatus.OK

    def exceeds_boundary(self) -> bool | None:
        if not self.is_ok or self.statistic is None or self.boundary is None:
            return None
        return abs(self.statistic) > self.boundary

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "statistic": _opt_float(self.statistic),
            "break_index": self.break_index,
            "boundary": _opt_float(self.boundary),
            "level": float(self.level),
            "boundary_source": self.boundary_source,
            "n_observations": int(self.n_observations),
            "exceeds_boundary": self.exceeds_boundary(),
        }


def _empty_sadf(status: BreakStatus, *, min_window: int, start_step: int) -> SadfResult:
    return SadfResult(
        status=status,
        statistics=(),
        endpoints=(),
        peak_statistic=None,
        peak_index=None,
        min_window=min_window,
        start_step=start_step,
        fits_performed=0,
    )


def _supremum_for_endpoint(
    values: list[float],
    endpoint: int,
    *,
    min_window: int,
    start_step: int,
    lags: int,
    regression: AdfRegression,
) -> tuple[float | None, int]:
    best: float | None = None
    fits = 0
    for start in range(0, endpoint - min_window + 2, start_step):
        result = adf_test(values[start : endpoint + 1], lags=lags, regression=regression)
        fits += 1
        if result.status is AdfStatus.OK and result.t_statistic is not None:
            best = result.t_statistic if best is None else max(best, result.t_statistic)
    return best, fits


def sadf(
    series: Sequence[float],
    *,
    min_window: int = DEFAULT_MIN_WINDOW,
    start_step: int = DEFAULT_START_STEP,
    lags: int = 1,
    regression: AdfRegression = AdfRegression.CONSTANT,
) -> SadfResult:
    """Compute Phillips-Shi-Yu supremum ADF per endpoint from ``min_window`` onward."""
    if min_window < 2 or start_step < 1:
        return _empty_sadf(BreakStatus.INVALID_WINDOW, min_window=min_window, start_step=start_step)
    values = [float(value) for value in series]
    if not values:
        return _empty_sadf(BreakStatus.EMPTY_INPUT, min_window=min_window, start_step=start_step)
    if any(not math.isfinite(value) for value in values):
        return _empty_sadf(
            BreakStatus.NON_FINITE_INPUT, min_window=min_window, start_step=start_step
        )
    if len(values) < min_window:
        return _empty_sadf(
            BreakStatus.INSUFFICIENT_OBSERVATIONS,
            min_window=min_window,
            start_step=start_step,
        )
    statistics: list[float] = []
    endpoints: list[int] = []
    total_fits = 0
    for endpoint in range(min_window - 1, len(values)):
        best, fits = _supremum_for_endpoint(
            values,
            endpoint,
            min_window=min_window,
            start_step=start_step,
            lags=lags,
            regression=regression,
        )
        total_fits += fits
        if best is not None:
            statistics.append(best)
            endpoints.append(endpoint)
    if not statistics:
        return _empty_sadf(
            BreakStatus.DEGENERATE_SERIES, min_window=min_window, start_step=start_step
        )
    peak = max(statistics)
    return SadfResult(
        status=BreakStatus.OK,
        statistics=tuple(statistics),
        endpoints=tuple(endpoints),
        peak_statistic=peak,
        peak_index=endpoints[statistics.index(peak)],
        min_window=min_window,
        start_step=start_step,
        fits_performed=total_fits,
    )


def _random_walk(length: int, seed: int) -> list[float]:
    state = (seed % _LCG_MODULUS) or 1
    level = 0.0
    walk: list[float] = []
    for _ in range(length):
        state = (_LCG_MULTIPLIER * state + _LCG_INCREMENT) % _LCG_MODULUS
        step = ((state >> _LCG_SHIFT) % 2001 - 1000) / 1000.0
        level += step
        walk.append(level)
    return walk


def simulate_sadf_critical_values(
    n_observations: int,
    *,
    min_window: int = DEFAULT_MIN_WINDOW,
    start_step: int = DEFAULT_START_STEP,
    trials: int = 50,
    seed: int = 20260826,
    levels: Sequence[float] = (0.05, 0.50, 0.95),
    lags: int = 1,
    regression: AdfRegression = AdfRegression.CONSTANT,
) -> SadfCriticalValues:
    """Simulate peak-SADF null quantiles under a random walk for exact scan config."""
    if trials < 1:
        return SadfCriticalValues(
            status=BreakStatus.INVALID_TRIALS,
            quantiles={},
            trials=trials,
            seed=seed,
            n_observations=n_observations,
            min_window=min_window,
            start_step=start_step,
        )
    if n_observations < min_window or min_window < 2:
        return SadfCriticalValues(
            status=BreakStatus.INVALID_WINDOW,
            quantiles={},
            trials=trials,
            seed=seed,
            n_observations=n_observations,
            min_window=min_window,
            start_step=start_step,
        )
    peaks: list[float] = []
    for trial in range(trials):
        result = sadf(
            _random_walk(n_observations, seed + trial),
            min_window=min_window,
            start_step=start_step,
            lags=lags,
            regression=regression,
        )
        if result.is_ok and result.peak_statistic is not None:
            peaks.append(result.peak_statistic)
    if not peaks:
        return SadfCriticalValues(
            status=BreakStatus.DEGENERATE_SERIES,
            quantiles={},
            trials=trials,
            seed=seed,
            n_observations=n_observations,
            min_window=min_window,
            start_step=start_step,
        )
    peaks.sort()
    quantiles = {
        float(level): peaks[min(len(peaks) - 1, int(level * (len(peaks) - 1)))] for level in levels
    }
    return SadfCriticalValues(
        status=BreakStatus.OK,
        quantiles=quantiles,
        trials=trials,
        seed=seed,
        n_observations=n_observations,
        min_window=min_window,
        start_step=start_step,
    )


def _empty_variance(
    status: BreakStatus, *, level: float, n_observations: int
) -> VarianceBreakResult:
    return VarianceBreakResult(
        status=status,
        statistic=None,
        break_index=None,
        boundary=None,
        level=level,
        boundary_source=CUSUM_SQUARES_BOUNDARY_SOURCE,
        n_observations=n_observations,
    )


def cusum_of_squares(residuals: Sequence[float], *, level: float = 0.05) -> VarianceBreakResult:
    """Detect variance breaks via cumulative squared-residual deviation scaled by ``sqrt(n/2)``."""
    constant = CUSUM_SQUARES_BOUNDARY_CONSTANTS.get(level)
    values = [float(value) for value in residuals]
    if constant is None:
        return _empty_variance(BreakStatus.INVALID_WINDOW, level=level, n_observations=len(values))
    if not values:
        return _empty_variance(BreakStatus.EMPTY_INPUT, level=level, n_observations=0)
    if any(not math.isfinite(value) for value in values):
        return _empty_variance(
            BreakStatus.NON_FINITE_INPUT, level=level, n_observations=len(values)
        )
    squares = [value * value for value in values]
    total = sum(squares)
    if total <= 0.0:
        return _empty_variance(
            BreakStatus.DEGENERATE_SERIES, level=level, n_observations=len(values)
        )
    count = len(squares)
    running = 0.0
    best = 0.0
    break_index = 0
    for idx, square in enumerate(squares):
        running += square
        deviation = running / total - (idx + 1) / count
        if abs(deviation) > abs(best):
            best = deviation
            break_index = idx
    return VarianceBreakResult(
        status=BreakStatus.OK,
        statistic=best,
        break_index=break_index,
        boundary=constant / math.sqrt(count / 2.0),
        level=level,
        boundary_source=CUSUM_SQUARES_BOUNDARY_SOURCE,
        n_observations=count,
    )


class SearchStatus(StrEnum):
    """Typed outcome for minimum-stationary-order curve search."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    EMPTY_GRID = "empty_grid"
    NO_USABLE_ORDER = "no_usable_order"
    NO_STATIONARY_ORDER = "no_stationary_order"


@dataclass(frozen=True, slots=True)
class FracDiffCurvePoint:
    """One fractional-difference order on the stationarity vs. memory trade-off curve."""

    order: float
    window_width: int
    discarded_observations: int
    memory_retention: float | None
    t_statistic: float | None
    is_stationary: bool | None

    def to_payload(self) -> dict[str, object]:
        return {
            "order": float(self.order),
            "window_width": int(self.window_width),
            "discarded_observations": int(self.discarded_observations),
            "memory_retention": _opt_float(self.memory_retention),
            "t_statistic": _opt_float(self.t_statistic),
            "is_stationary": self.is_stationary,
        }


@dataclass(frozen=True, slots=True)
class FracDiffSearch:
    """Full fractional-differencing curve plus the smallest stationary order."""

    status: SearchStatus
    points: tuple[FracDiffCurvePoint, ...]
    selected_order: float | None
    level: float
    weight_threshold: float

    @property
    def is_ok(self) -> bool:
        return self.status is SearchStatus.OK

    @property
    def selected_point(self) -> FracDiffCurvePoint | None:
        if self.selected_order is None:
            return None
        return next((p for p in self.points if p.order == self.selected_order), None)

    def memory_gain_over(self, reference_order: float) -> float | None:
        selected = self.selected_point
        if selected is None or selected.memory_retention is None:
            return None
        for point in self.points:
            if point.order != reference_order:
                continue
            if point.memory_retention is None or point.memory_retention == 0.0:
                return None
            return selected.memory_retention / point.memory_retention
        return None

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "selected_order": _opt_float(self.selected_order),
            "level": float(self.level),
            "weight_threshold": float(self.weight_threshold),
            "n_points": len(self.points),
            "points": [point.to_payload() for point in self.points],
        }


def _empty_search(status: SearchStatus, level: float, threshold: float) -> FracDiffSearch:
    return FracDiffSearch(
        status=status,
        points=(),
        selected_order=None,
        level=level,
        weight_threshold=threshold,
    )


def search_min_stationary_d(
    series: Sequence[float],
    *,
    orders: Sequence[float] = DEFAULT_ORDER_GRID,
    weight_threshold: float = DEFAULT_WEIGHT_THRESHOLD,
    level: float = 0.05,
    lags: int = 1,
    regression: AdfRegression = AdfRegression.CONSTANT,
) -> FracDiffSearch:
    """Scan fractional-difference orders ascending and return the full stationarity curve."""
    if not series:
        return _empty_search(SearchStatus.EMPTY_INPUT, level, weight_threshold)
    if not orders:
        return _empty_search(SearchStatus.EMPTY_GRID, level, weight_threshold)
    points: list[FracDiffCurvePoint] = []
    selected: float | None = None
    for order in sorted(float(value) for value in orders):
        transformed = fractional_difference(series, order=order, weight_threshold=weight_threshold)
        if transformed.status is not FracDiffStatus.OK:
            continue
        test = adf_test(transformed.values, lags=lags, regression=regression)
        stationary = test.is_stationary_at(level) if test.status is AdfStatus.OK else None
        points.append(
            FracDiffCurvePoint(
                order=order,
                window_width=transformed.window_width,
                discarded_observations=transformed.discarded_observations,
                memory_retention=transformed.memory_retention,
                t_statistic=test.t_statistic,
                is_stationary=stationary,
            )
        )
        if selected is None and stationary:
            selected = order
    if not points:
        return _empty_search(SearchStatus.NO_USABLE_ORDER, level, weight_threshold)
    status = SearchStatus.OK if selected is not None else SearchStatus.NO_STATIONARY_ORDER
    return FracDiffSearch(
        status=status,
        points=tuple(points),
        selected_order=selected,
        level=level,
        weight_threshold=weight_threshold,
    )


__all__ = [
    "ADF_CRITICAL_VALUES",
    "ADF_CRITICAL_VALUE_SOURCE",
    "CUSUM_SQUARES_BOUNDARY_CONSTANTS",
    "CUSUM_SQUARES_BOUNDARY_SOURCE",
    "DEFAULT_MIN_WINDOW",
    "DEFAULT_ORDER_GRID",
    "DEFAULT_START_STEP",
    "DEFAULT_WEIGHT_THRESHOLD",
    "MAX_WINDOW_WIDTH",
    "AdfRegression",
    "AdfResult",
    "AdfStatus",
    "BreakStatus",
    "FracDiffCurvePoint",
    "FracDiffResult",
    "FracDiffSearch",
    "FracDiffStatus",
    "SadfCriticalValues",
    "SadfResult",
    "SearchStatus",
    "VarianceBreakResult",
    "adf_test",
    "cusum_of_squares",
    "fractional_difference",
    "fractional_weights",
    "sadf",
    "search_min_stationary_d",
    "simulate_sadf_critical_values",
]
