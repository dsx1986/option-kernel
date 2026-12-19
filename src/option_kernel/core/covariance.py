"""Analytic Ledoit-Wolf (2004) constant-correlation shrinkage estimator.

Fixes rank-deficiency and eigenvalue dispersion when observation counts are close
to book breadth, reporting both ``matrix`` (shrunk) and ``sample_matrix`` along
with ``shrinkage_intensity`` and Marchenko-Pastur signal factor count.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from option_kernel.core.effective_trials import marchenko_pastur_edge
from option_kernel.core.linalg import correlation_matrix, symmetric_eigenvalues


class CorrelationStatus(StrEnum):
    """Typed outcome — degenerate or thin inputs never raise."""

    OK = "ok"
    INSUFFICIENT_ASSETS = "insufficient_assets"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    DEGENERATE_INPUT = "degenerate_input"


@dataclass(frozen=True, slots=True)
class ShrunkCorrelation:
    """Shrunk correlation matrix, raw sample matrix, intensity, and spectrum."""

    status: CorrelationStatus
    symbols: tuple[str, ...]
    matrix: tuple[tuple[float, ...], ...]
    sample_matrix: tuple[tuple[float, ...], ...]
    shrinkage_intensity: float
    average_correlation: float
    n_observations: int
    eigenvalues: tuple[float, ...]

    @property
    def min_eigenvalue(self) -> float:
        return min(self.eigenvalues) if self.eigenvalues else 0.0

    @property
    def marchenko_pastur_signal_count(self) -> int:
        if not self.eigenvalues or self.n_observations <= 0:
            return 0
        edge = marchenko_pastur_edge(n_periods=self.n_observations, n_candidates=len(self.symbols))
        return sum(1 for value in self.eigenvalues if value > edge)

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "symbols": list(self.symbols),
            "shrinkage_intensity": float(self.shrinkage_intensity),
            "average_correlation": float(self.average_correlation),
            "n_observations": int(self.n_observations),
            "min_eigenvalue": float(self.min_eigenvalue),
            "marchenko_pastur_signal_count": int(self.marchenko_pastur_signal_count),
        }


def _standardize(column: Sequence[float]) -> list[float] | None:
    mean = sum(column) / len(column)
    variance = sum((value - mean) ** 2 for value in column) / len(column)
    if variance <= 0.0:
        return None
    scale = math.sqrt(variance)
    return [(value - mean) / scale for value in column]


def _empty(
    status: CorrelationStatus,
    symbols: Sequence[str],
    n_observations: int,
) -> ShrunkCorrelation:
    return ShrunkCorrelation(
        status=status,
        symbols=tuple(symbols),
        matrix=(),
        sample_matrix=(),
        shrinkage_intensity=0.0,
        average_correlation=0.0,
        n_observations=n_observations,
        eigenvalues=(),
    )


def _ledoit_wolf_intensity(
    standardized: list[list[float]],
    sample: list[list[float]],
    average: float,
) -> float:
    n_assets = len(standardized)
    n_obs = len(standardized[0])
    pi_total = 0.0
    gamma_total = 0.0
    for i in range(n_assets):
        for j in range(n_assets):
            s_ij = sample[i][j]
            pi_total += (
                sum((standardized[i][t] * standardized[j][t] - s_ij) ** 2 for t in range(n_obs))
                / n_obs
            )
            target = 1.0 if i == j else average
            gamma_total += (target - s_ij) ** 2

    rho_total = sum(
        sum((standardized[i][t] ** 2 - 1.0) ** 2 for t in range(n_obs)) / n_obs
        for i in range(n_assets)
    )
    for i in range(n_assets):
        for j in range(n_assets):
            if i == j:
                continue
            s_ij = sample[i][j]
            theta_ii = (
                sum(
                    (standardized[i][t] ** 2 - 1.0)
                    * (standardized[i][t] * standardized[j][t] - s_ij)
                    for t in range(n_obs)
                )
                / n_obs
            )
            theta_jj = (
                sum(
                    (standardized[j][t] ** 2 - 1.0)
                    * (standardized[i][t] * standardized[j][t] - s_ij)
                    for t in range(n_obs)
                )
                / n_obs
            )
            rho_total += (average / 2.0) * (theta_ii + theta_jj)

    if gamma_total <= 0.0:
        return 0.0
    return max(0.0, min(1.0, ((pi_total - rho_total) / gamma_total) / n_obs))


def shrink_correlation(
    symbols: Sequence[str],
    columns: Sequence[Sequence[float]],
    *,
    min_observations: int,
) -> ShrunkCorrelation:
    """Estimate a constant-correlation shrunk matrix with data-driven intensity."""
    n_assets = len(symbols)
    n_obs = len(columns[0]) if columns else 0
    if n_assets < 2 or len(columns) != n_assets:
        return _empty(CorrelationStatus.INSUFFICIENT_ASSETS, symbols, n_obs)
    if n_obs < min_observations or n_obs < 2:
        return _empty(CorrelationStatus.INSUFFICIENT_OBSERVATIONS, symbols, n_obs)

    standardized: list[list[float]] = []
    for column in columns:
        scaled = _standardize(list(column))
        if scaled is None:
            return _empty(CorrelationStatus.DEGENERATE_INPUT, symbols, n_obs)
        standardized.append(scaled)

    sample = correlation_matrix([list(column) for column in columns])
    if sample is None:
        return _empty(CorrelationStatus.DEGENERATE_INPUT, symbols, n_obs)

    off_diagonal = [sample[i][j] for i in range(n_assets) for j in range(n_assets) if i != j]
    average = sum(off_diagonal) / len(off_diagonal)
    intensity = _ledoit_wolf_intensity(standardized, sample, average)

    shrunk = [
        [
            1.0 if i == j else intensity * average + (1.0 - intensity) * sample[i][j]
            for j in range(n_assets)
        ]
        for i in range(n_assets)
    ]
    eigenvalues = symmetric_eigenvalues(shrunk) or []
    return ShrunkCorrelation(
        status=CorrelationStatus.OK,
        symbols=tuple(symbols),
        matrix=tuple(tuple(row) for row in shrunk),
        sample_matrix=tuple(tuple(row) for row in sample),
        shrinkage_intensity=intensity,
        average_correlation=average,
        n_observations=n_obs,
        eigenvalues=tuple(sorted(eigenvalues, reverse=True)),
    )


__all__ = ["CorrelationStatus", "ShrunkCorrelation", "shrink_correlation"]
