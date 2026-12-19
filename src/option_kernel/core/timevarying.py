"""Time-varying parameter stability: RLS, CUSUM of recursive residuals & dual break scan.

Composes ``core.linalg.{invert_matrix, ordinary_least_squares}``,
``core.statistics.{all_squarable, sample_variance_ddof}``, and
``core.stationarity.cusum_of_squares``:
- ``recursive_least_squares`` produces O(k^2)-per-step coefficient paths (with optional
  geometric forgetting) and standardized one-step-ahead recursive residuals.
- ``constancy_from_residuals`` / ``coefficients_are_constant`` / ``simulate_constancy_size``
  run the Brown-Durbin-Evans (1975) CUSUM test and verify empirical size.
- ``parameter_break_scan`` pairs level (CUSUM) and dispersion (CUSUM-of-squares) tests
  so slope shifts on zero-mean regressors cannot hide behind an unshifted residual mean.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.linalg import invert_matrix, ordinary_least_squares
from option_kernel.core.stationarity import BreakStatus, cusum_of_squares
from option_kernel.core.statistics import all_squarable, sample_variance_ddof

NO_FORGETTING: Final[float] = 1.0
DEFAULT_INITIAL_PER_PARAMETER: Final[int] = 5

CUSUM_BOUNDARY_CONSTANTS: Final[dict[float, float]] = {
    0.10: 0.850,
    0.05: 0.948,
    0.01: 1.143,
}
CUSUM_BOUNDARY_SOURCE: Final[str] = (
    "Brown, Durbin & Evans (1975), Table 1; verified by simulate_constancy_size"
)
MIN_CONSTANCY_RESIDUALS: Final[int] = 40

_LCG_MULTIPLIER: Final[int] = 6364136223846793005
_LCG_INCREMENT: Final[int] = 1442695040888963407
_LCG_MODULUS: Final[int] = 2**64
_LCG_SHIFT: Final[int] = 11
_LCG_SCALE: Final[float] = float(2**53)
_UNIFORM_FLOOR: Final[float] = 1e-15


def _opt_float(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


class RecursiveStatus(StrEnum):
    """Typed outcome for recursive least squares."""

    OK = "ok"
    NO_REGRESSORS = "no_regressors"
    RAGGED_INPUT = "ragged_input"
    NON_FINITE_INPUT = "non_finite_input"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    INVALID_FORGETTING = "invalid_forgetting"
    INVALID_INITIAL_WINDOW = "invalid_initial_window"
    SINGULAR_START = "singular_start"


@dataclass(frozen=True, slots=True)
class CoefficientPath:
    """One coefficient vector per step plus standardized one-step-ahead residuals."""

    status: RecursiveStatus
    origins: tuple[int, ...]
    coefficients: tuple[tuple[float, ...], ...]
    recursive_residuals: tuple[float, ...]
    n_parameters: int
    forgetting_factor: float

    @property
    def is_ok(self) -> bool:
        return self.status is RecursiveStatus.OK

    @property
    def final(self) -> tuple[float, ...] | None:
        return self.coefficients[-1] if self.coefficients else None

    @property
    def effective_sample_size(self) -> float | None:
        if self.forgetting_factor >= NO_FORGETTING:
            return None
        return 1.0 / (1.0 - self.forgetting_factor)

    def series(self, index: int) -> tuple[float, ...]:
        if not 0 <= index < self.n_parameters:
            return ()
        return tuple(vector[index] for vector in self.coefficients)

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "n_steps": len(self.coefficients),
            "n_parameters": int(self.n_parameters),
            "final": [float(v) for v in self.final] if self.final else None,
            "forgetting_factor": float(self.forgetting_factor),
            "effective_sample_size": _opt_float(self.effective_sample_size),
        }


def _failed_path(status: RecursiveStatus, *, width: int, forgetting: float) -> CoefficientPath:
    return CoefficientPath(
        status=status,
        origins=(),
        coefficients=(),
        recursive_residuals=(),
        n_parameters=width,
        forgetting_factor=forgetting,
    )


def _design_fault(
    response: Sequence[float],
    columns: Sequence[Sequence[float]],
    initial: int,
    width: int,
    forgetting: float,
) -> RecursiveStatus | None:
    if not columns:
        return RecursiveStatus.NO_REGRESSORS
    if any(len(col) != len(response) for col in columns):
        return RecursiveStatus.RAGGED_INPUT
    if not all_squarable([*response, *(v for col in columns for v in col)]):
        return RecursiveStatus.NON_FINITE_INPUT
    if not 0.0 < forgetting <= NO_FORGETTING:
        return RecursiveStatus.INVALID_FORGETTING
    if initial <= width:
        return RecursiveStatus.INVALID_INITIAL_WINDOW
    if len(response) <= initial:
        return RecursiveStatus.INSUFFICIENT_OBSERVATIONS
    return None


def _start_state(
    response: Sequence[float],
    design: Sequence[Sequence[float]],
    initial: int,
) -> tuple[list[float], list[list[float]]] | None:
    columns = [[design[row][idx] for row in range(initial)] for idx in range(1, len(design[0]))]
    fitted = ordinary_least_squares(list(response[:initial]), columns, intercept=True)
    if fitted is None:
        return None
    width = len(design[0])
    gram = [
        [math.fsum(design[row][i] * design[row][j] for row in range(initial)) for j in range(width)]
        for i in range(width)
    ]
    inverse = invert_matrix(gram)
    if inverse is None:
        return None
    return list(fitted[0]), inverse


def _rls_step(
    state: tuple[list[float], list[list[float]]],
    row: Sequence[float],
    target: float,
    forgetting: float,
) -> float:
    coefficients, inverse = state
    width = len(coefficients)
    if forgetting < NO_FORGETTING:
        for i in range(width):
            for j in range(width):
                inverse[i][j] /= forgetting
    projected = [math.fsum(inverse[i][j] * row[j] for j in range(width)) for i in range(width)]
    denominator = 1.0 + math.fsum(row[i] * projected[i] for i in range(width))
    error = target - math.fsum(row[i] * coefficients[i] for i in range(width))
    gain = [value / denominator for value in projected]
    for i in range(width):
        coefficients[i] += gain[i] * error
        for j in range(width):
            inverse[i][j] -= gain[i] * projected[j]
    return error / math.sqrt(denominator)


def recursive_least_squares(
    *,
    response: Sequence[float],
    columns: Sequence[Sequence[float]],
    initial: int | None = None,
    forgetting_factor: float = NO_FORGETTING,
) -> CoefficientPath:
    """Compute recursive least-squares path (with intercept) and recursive residuals."""
    width = len(columns) + 1
    if initial is not None and isinstance(initial, bool):
        return _failed_path(
            RecursiveStatus.INVALID_INITIAL_WINDOW, width=width, forgetting=forgetting_factor
        )
    start = initial if initial is not None else DEFAULT_INITIAL_PER_PARAMETER * width
    fault = _design_fault(response, columns, start, width, forgetting_factor)
    if fault is not None:
        return _failed_path(fault, width=width, forgetting=forgetting_factor)
    design = [[1.0, *(float(col[row]) for col in columns)] for row in range(len(response))]
    state = _start_state(response, design, start)
    if state is None:
        return _failed_path(
            RecursiveStatus.SINGULAR_START, width=width, forgetting=forgetting_factor
        )
    residuals: list[float] = []
    path: list[tuple[float, ...]] = []
    for row in range(start, len(response)):
        residuals.append(_rls_step(state, design[row], float(response[row]), forgetting_factor))
        path.append(tuple(state[0]))
    return CoefficientPath(
        status=RecursiveStatus.OK,
        origins=tuple(range(start, len(response))),
        coefficients=tuple(path),
        recursive_residuals=tuple(residuals),
        n_parameters=width,
        forgetting_factor=forgetting_factor,
    )


class ConstancyStatus(StrEnum):
    """Typed outcome for Brown-Durbin-Evans CUSUM constancy test."""

    OK = "ok"
    RECURSION_FAILED = "recursion_failed"
    INSUFFICIENT_RESIDUALS = "insufficient_residuals"
    NON_FINITE_INPUT = "non_finite_input"
    UNKNOWN_LEVEL = "unknown_level"
    DEGENERATE_RESIDUALS = "degenerate_residuals"


@dataclass(frozen=True, slots=True)
class ConstancyResult:
    """CUSUM-of-recursive-residuals result and first boundary crossing index."""

    status: ConstancyStatus
    statistic: float | None
    boundary_at_crossing: float | None
    first_crossing: int | None
    level: float
    boundary_constant: float
    n_residuals: int

    @property
    def is_ok(self) -> bool:
        return self.status is ConstancyStatus.OK

    @property
    def is_constant(self) -> bool | None:
        if self.status is not ConstancyStatus.OK:
            return None
        return self.first_crossing is None

    @property
    def excess(self) -> float | None:
        if self.statistic is None or not self.boundary_at_crossing:
            return None
        return abs(self.statistic) / self.boundary_at_crossing

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "is_constant": self.is_constant,
            "statistic": _opt_float(self.statistic),
            "boundary_at_crossing": _opt_float(self.boundary_at_crossing),
            "excess": _opt_float(self.excess),
            "first_crossing": self.first_crossing,
            "level": float(self.level),
            "boundary_constant": float(self.boundary_constant),
            "boundary_source": CUSUM_BOUNDARY_SOURCE,
            "n_residuals": int(self.n_residuals),
        }


def _failed_constancy(
    status: ConstancyStatus,
    *,
    level: float,
    constant: float,
    count: int,
) -> ConstancyResult:
    return ConstancyResult(
        status=status,
        statistic=None,
        boundary_at_crossing=None,
        first_crossing=None,
        level=level,
        boundary_constant=constant,
        n_residuals=count,
    )


def _normal(state: int) -> tuple[int, float]:
    first = (state * _LCG_MULTIPLIER + _LCG_INCREMENT) % _LCG_MODULUS
    second = (first * _LCG_MULTIPLIER + _LCG_INCREMENT) % _LCG_MODULUS
    uniform = max((first >> _LCG_SHIFT) / _LCG_SCALE, _UNIFORM_FLOOR)
    angle = 2.0 * math.pi * ((second >> _LCG_SHIFT) / _LCG_SCALE)
    return second, math.sqrt(-2.0 * math.log(uniform)) * math.cos(angle)


def cusum_boundary(*, position: int, count: int, constant: float) -> float:
    """Brown-Durbin-Evans widening boundary half-width at step ``position``."""
    return constant * math.sqrt(count) * (1.0 + 2.0 * position / count)


def constancy_from_residuals(residuals: Sequence[float], *, level: float = 0.05) -> ConstancyResult:
    """Run CUSUM constancy test on standardized recursive residuals."""
    constant = CUSUM_BOUNDARY_CONSTANTS.get(level, 0.0)
    if constant == 0.0:
        return _failed_constancy(
            ConstancyStatus.UNKNOWN_LEVEL, level=level, constant=constant, count=len(residuals)
        )
    if not all_squarable(residuals):
        return _failed_constancy(
            ConstancyStatus.NON_FINITE_INPUT, level=level, constant=constant, count=len(residuals)
        )
    if len(residuals) < MIN_CONSTANCY_RESIDUALS:
        return _failed_constancy(
            ConstancyStatus.INSUFFICIENT_RESIDUALS,
            level=level,
            constant=constant,
            count=len(residuals),
        )
    scale = math.sqrt(sample_variance_ddof(list(residuals), ddof=1))
    if scale <= 0.0:
        return _failed_constancy(
            ConstancyStatus.DEGENERATE_RESIDUALS,
            level=level,
            constant=constant,
            count=len(residuals),
        )
    count = len(residuals)
    running = 0.0
    extreme = 0.0
    crossing: int | None = None
    boundary_at_crossing: float | None = None
    for position, value in enumerate(residuals, start=1):
        running += value / scale
        limit = cusum_boundary(position=position, count=count, constant=constant)
        if crossing is None:
            if abs(running) > abs(extreme):
                extreme = running
            if abs(running) > limit:
                crossing = position - 1
                boundary_at_crossing = limit
                extreme = running
    return ConstancyResult(
        status=ConstancyStatus.OK,
        statistic=extreme,
        boundary_at_crossing=boundary_at_crossing,
        first_crossing=crossing,
        level=level,
        boundary_constant=constant,
        n_residuals=count,
    )


def coefficients_are_constant(
    *,
    response: Sequence[float],
    columns: Sequence[Sequence[float]],
    level: float = 0.05,
    initial: int | None = None,
) -> ConstancyResult:
    """Fit recursively and run CUSUM of recursive residuals in one call."""
    path = recursive_least_squares(response=response, columns=columns, initial=initial)
    if path.status is not RecursiveStatus.OK:
        return _failed_constancy(
            ConstancyStatus.RECURSION_FAILED,
            level=level,
            constant=CUSUM_BOUNDARY_CONSTANTS.get(level, 0.0),
            count=0,
        )
    return constancy_from_residuals(path.recursive_residuals, level=level)


def simulate_constancy_size(
    *,
    n_observations: int,
    level: float = 0.05,
    replications: int = 500,
    seed: int = 20260827,
) -> float | None:
    """Measure empirical false-alarm rate under constant coefficients."""
    if n_observations < MIN_CONSTANCY_RESIDUALS or replications < 1:
        return None
    state = seed % _LCG_MODULUS
    rejections = 0
    for _ in range(replications):
        regressor: list[float] = []
        response: list[float] = []
        for _ in range(n_observations):
            state, first = _normal(state)
            state, second = _normal(state)
            regressor.append(first)
            response.append(0.5 + first + 0.5 * second)
        if (
            coefficients_are_constant(
                response=response, columns=[regressor], level=level
            ).is_constant
            is False
        ):
            rejections += 1
    return rejections / replications


class BreakKind(StrEnum):
    """Which of the two complementary parameter-break tests fired."""

    LEVEL = "level"
    DISPERSION = "dispersion"


class ScanStatus(StrEnum):
    """Typed outcome for combined level + dispersion break scan."""

    OK = "ok"
    RECURSION_FAILED = "recursion_failed"
    TESTS_UNAVAILABLE = "tests_unavailable"


@dataclass(frozen=True, slots=True)
class ParameterBreakScan:
    """Combined CUSUM (level) and CUSUM-of-squares (dispersion) break locations."""

    status: ScanStatus
    level_break_index: int | None
    dispersion_break_index: int | None
    level_ran: bool
    dispersion_ran: bool
    recursion_start: int
    n_residuals: int
    level_significance: float

    @property
    def is_ok(self) -> bool:
        return self.status is ScanStatus.OK

    @property
    def kinds(self) -> tuple[BreakKind, ...]:
        found: list[BreakKind] = []
        if self.level_break_index is not None:
            found.append(BreakKind.LEVEL)
        if self.dispersion_break_index is not None:
            found.append(BreakKind.DISPERSION)
        return tuple(found)

    @property
    def earliest_break(self) -> int | None:
        candidates = [
            idx for idx in (self.level_break_index, self.dispersion_break_index) if idx is not None
        ]
        return min(candidates) if candidates else None

    @property
    def is_stable(self) -> bool | None:
        if not (self.level_ran and self.dispersion_ran):
            return None
        return not self.kinds

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "is_stable": self.is_stable,
            "kinds": [str(kind) for kind in self.kinds],
            "level_break_index": self.level_break_index,
            "dispersion_break_index": self.dispersion_break_index,
            "earliest_break": self.earliest_break,
            "level_ran": bool(self.level_ran),
            "dispersion_ran": bool(self.dispersion_ran),
            "recursion_start": int(self.recursion_start),
            "n_residuals": int(self.n_residuals),
            "level_significance": _opt_float(self.level_significance),
        }


def _empty_scan(status: ScanStatus, level: float) -> ParameterBreakScan:
    return ParameterBreakScan(
        status=status,
        level_break_index=None,
        dispersion_break_index=None,
        level_ran=False,
        dispersion_ran=False,
        recursion_start=0,
        n_residuals=0,
        level_significance=level,
    )


def parameter_break_scan(
    *,
    response: Sequence[float],
    columns: Sequence[Sequence[float]],
    level: float = 0.05,
    initial: int | None = None,
) -> ParameterBreakScan:
    """Run level and dispersion break tests together, reporting indices in sample coordinates."""
    path = recursive_least_squares(response=response, columns=columns, initial=initial)
    if path.status is not RecursiveStatus.OK:
        return _empty_scan(ScanStatus.RECURSION_FAILED, level)
    start = path.origins[0]
    walk = constancy_from_residuals(path.recursive_residuals, level=level)
    squares = cusum_of_squares(list(path.recursive_residuals), level=level)
    level_ran = walk.status is ConstancyStatus.OK
    dispersion_ran = squares.status is BreakStatus.OK
    if not (level_ran or dispersion_ran):
        return _empty_scan(ScanStatus.TESTS_UNAVAILABLE, level)
    return ParameterBreakScan(
        status=ScanStatus.OK,
        level_break_index=(
            start + walk.first_crossing if level_ran and walk.first_crossing is not None else None
        ),
        dispersion_break_index=(
            start + squares.break_index
            if dispersion_ran and squares.exceeds_boundary() and squares.break_index is not None
            else None
        ),
        level_ran=level_ran,
        dispersion_ran=dispersion_ran,
        recursion_start=start,
        n_residuals=len(path.recursive_residuals),
        level_significance=level,
    )


__all__ = [
    "CUSUM_BOUNDARY_CONSTANTS",
    "CUSUM_BOUNDARY_SOURCE",
    "DEFAULT_INITIAL_PER_PARAMETER",
    "MIN_CONSTANCY_RESIDUALS",
    "NO_FORGETTING",
    "BreakKind",
    "CoefficientPath",
    "ConstancyResult",
    "ConstancyStatus",
    "ParameterBreakScan",
    "RecursiveStatus",
    "ScanStatus",
    "coefficients_are_constant",
    "constancy_from_residuals",
    "cusum_boundary",
    "parameter_break_scan",
    "recursive_least_squares",
    "simulate_constancy_size",
]
