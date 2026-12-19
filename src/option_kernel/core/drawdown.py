"""Path-aware drawdown analytics: depth, duration, recovery, and underwater share."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.statistics import all_squarable

MIN_EQUITY_POINTS: Final[int] = 3


class DrawdownStatus(StrEnum):
    """Typed outcome — empty or invalid equity curves never raise."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    NON_FINITE_INPUT = "non_finite_input"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    NON_POSITIVE_EQUITY = "non_positive_equity"


def _opt_float(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


@dataclass(frozen=True, slots=True)
class DrawdownPath:
    """Deepest drawdown depth plus peak-to-trough, recovery, and underwater metrics."""

    status: DrawdownStatus
    max_drawdown: float | None
    peak_index: int | None
    trough_index: int | None
    recovery_index: int | None
    peak_to_trough_periods: int | None
    trough_to_recovery_periods: int | None
    current_underwater_periods: int
    underwater_fraction: float | None
    n_observations: int

    @property
    def is_ok(self) -> bool:
        return self.status is DrawdownStatus.OK

    @property
    def is_recovered(self) -> bool:
        return self.is_ok and self.recovery_index is not None

    @property
    def total_periods(self) -> int | None:
        if self.peak_to_trough_periods is None or self.trough_to_recovery_periods is None:
            return None
        return self.peak_to_trough_periods + self.trough_to_recovery_periods

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "max_drawdown": _opt_float(self.max_drawdown),
            "peak_index": self.peak_index,
            "trough_index": self.trough_index,
            "recovery_index": self.recovery_index,
            "peak_to_trough_periods": self.peak_to_trough_periods,
            "trough_to_recovery_periods": self.trough_to_recovery_periods,
            "total_periods": self.total_periods,
            "current_underwater_periods": int(self.current_underwater_periods),
            "underwater_fraction": _opt_float(self.underwater_fraction),
            "is_recovered": bool(self.is_recovered),
            "n_observations": int(self.n_observations),
        }


def _equity_fault(equity: Sequence[float], min_points: int) -> DrawdownStatus | None:
    if not equity:
        return DrawdownStatus.EMPTY_INPUT
    if not all_squarable(equity):
        return DrawdownStatus.NON_FINITE_INPUT
    if len(equity) < max(2, min_points):
        return DrawdownStatus.INSUFFICIENT_OBSERVATIONS
    if any(float(value) <= 0.0 for value in equity):
        return DrawdownStatus.NON_POSITIVE_EQUITY
    return None


def _empty_path(status: DrawdownStatus, n_observations: int) -> DrawdownPath:
    return DrawdownPath(
        status=status,
        max_drawdown=None,
        peak_index=None,
        trough_index=None,
        recovery_index=None,
        peak_to_trough_periods=None,
        trough_to_recovery_periods=None,
        current_underwater_periods=0,
        underwater_fraction=None,
        n_observations=n_observations,
    )


def _deepest(values: Sequence[float]) -> tuple[float, int, int]:
    peak_value = values[0]
    peak_index = 0
    best_depth = 0.0
    best_peak = 0
    best_trough = 0
    for index, value in enumerate(values):
        if value > peak_value:
            peak_value = value
            peak_index = index
        depth = value / peak_value - 1.0
        if depth < best_depth:
            best_depth = depth
            best_peak = peak_index
            best_trough = index
    return best_depth, best_peak, best_trough


def drawdown_path(equity: Sequence[float]) -> DrawdownPath:
    """Compute depth, duration, and recovery profile of the deepest drawdown."""
    fault = _equity_fault(equity, MIN_EQUITY_POINTS)
    if fault is not None:
        return _empty_path(fault, len(equity))

    values = [float(value) for value in equity]
    depth, peak_index, trough_index = _deepest(values)
    peak_value = values[peak_index]
    recovery_index: int | None = None
    for index in range(trough_index + 1, len(values)):
        if values[index] >= peak_value:
            recovery_index = index
            break

    running_peak = values[0]
    underwater_periods = 0
    current_run = 0
    for value in values:
        running_peak = max(running_peak, value)
        if value < running_peak:
            underwater_periods += 1
            current_run += 1
        else:
            current_run = 0

    return DrawdownPath(
        status=DrawdownStatus.OK,
        max_drawdown=depth,
        peak_index=peak_index,
        trough_index=trough_index,
        recovery_index=recovery_index,
        peak_to_trough_periods=trough_index - peak_index,
        trough_to_recovery_periods=(
            recovery_index - trough_index if recovery_index is not None else None
        ),
        current_underwater_periods=current_run,
        underwater_fraction=underwater_periods / len(values),
        n_observations=len(values),
    )


__all__ = ["MIN_EQUITY_POINTS", "DrawdownPath", "DrawdownStatus", "drawdown_path"]
