"""Spectral effective independent trials (``K_eff``) vs. Marchenko-Pastur RMT factor count.

Deliberately exposes two distinct estimators with separate result types:
- ``effective_number_of_trials`` computes ``K_eff = exp(-sum p_i ln p_i)`` from
  normalized correlation eigenvalues (approaches ``N`` for independent streams
  and ``1`` for collinear streams). Appropriate for multiple-testing hurdles.
- ``marchenko_pastur_signal_factors`` iteratively counts eigenvalues above the
  shrinking Marchenko-Pastur noise bulk edge ``(1 + sqrt(N/T))^2``. Zero is a
  valid answer for independent candidates, so this must not substitute for ``K_eff``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.linalg import correlation_matrix, symmetric_eigenvalues

_EIGENVALUE_TOLERANCE: Final[float] = 1e-12


class SpectrumStatus(StrEnum):
    """Typed outcome shared by both spectral estimators."""

    OK = "ok"
    INSUFFICIENT_CANDIDATES = "insufficient_candidates"
    INSUFFICIENT_PERIODS = "insufficient_periods"
    RAGGED_INPUT = "ragged_input"
    DEGENERATE_CANDIDATE = "degenerate_candidate"
    EIGENDECOMPOSITION_FAILED = "eigendecomposition_failed"


@dataclass(frozen=True, slots=True)
class EffectiveTrialsResult:
    """Spectral-entropy effective independent trial count ``K_eff``."""

    status: SpectrumStatus
    k_eff: float | None
    n_candidates: int
    n_periods: int
    eigenvalues: tuple[float, ...]

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "estimator": "effective_rank",
            "k_eff": self.k_eff,
            "n_candidates": int(self.n_candidates),
            "n_periods": int(self.n_periods),
            "eigenvalues": [float(value) for value in self.eigenvalues],
        }


@dataclass(frozen=True, slots=True)
class SignalFactorResult:
    """Iterated Marchenko-Pastur factor count (denoising diagnostic, not ``K_eff``)."""

    status: SpectrumStatus
    n_signal_factors: int | None
    bulk_edge: float | None
    n_candidates: int
    n_periods: int
    eigenvalues: tuple[float, ...]

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "estimator": "marchenko_pastur",
            "n_signal_factors": self.n_signal_factors,
            "bulk_edge": self.bulk_edge,
            "n_candidates": int(self.n_candidates),
            "n_periods": int(self.n_periods),
            "eigenvalues": [float(value) for value in self.eigenvalues],
        }


def marchenko_pastur_edge(*, n_periods: int, n_candidates: int) -> float:
    """Upper edge of the Marchenko-Pastur bulk for a correlation matrix."""
    if n_periods <= 0:
        return float("nan")
    aspect = n_candidates / n_periods
    return (1.0 + math.sqrt(aspect)) ** 2


def _spectrum(
    candidate_returns: Sequence[Sequence[float]],
) -> tuple[SpectrumStatus, tuple[float, ...], int, int]:
    n_candidates = len(candidate_returns)
    if n_candidates < 1:
        return SpectrumStatus.INSUFFICIENT_CANDIDATES, (), 0, 0
    n_periods = len(candidate_returns[0])
    if any(len(column) != n_periods for column in candidate_returns):
        return SpectrumStatus.RAGGED_INPUT, (), n_candidates, n_periods
    if n_periods < 2:
        return SpectrumStatus.INSUFFICIENT_PERIODS, (), n_candidates, n_periods
    if n_candidates == 1:
        return SpectrumStatus.OK, (1.0,), 1, n_periods

    matrix = correlation_matrix(candidate_returns)
    if matrix is None:
        return SpectrumStatus.DEGENERATE_CANDIDATE, (), n_candidates, n_periods
    eigenvalues = symmetric_eigenvalues(matrix)
    if eigenvalues is None:
        return SpectrumStatus.EIGENDECOMPOSITION_FAILED, (), n_candidates, n_periods
    return (
        SpectrumStatus.OK,
        tuple(max(value, 0.0) for value in eigenvalues),
        n_candidates,
        n_periods,
    )


def spectral_effective_rank(eigenvalues: tuple[float, ...]) -> float:
    """Exponential of the spectral entropy clamped to ``[1, N]``."""
    positive = [value for value in eigenvalues if value > _EIGENVALUE_TOLERANCE]
    if not positive:
        return 1.0
    total = math.fsum(positive)
    if total <= 0.0:
        return 1.0
    entropy = -math.fsum((value / total) * math.log(value / total) for value in positive)
    return max(1.0, min(float(len(eigenvalues)), math.exp(entropy)))


def marchenko_pastur_signal_count(
    eigenvalues: tuple[float, ...],
    *,
    n_periods: int,
) -> tuple[int, float]:
    """Iteratively count eigenvalues above the shrinking Marchenko-Pastur edge."""
    remaining = list(eigenvalues)
    total_signal = 0
    edge = marchenko_pastur_edge(n_periods=n_periods, n_candidates=len(remaining))
    while remaining:
        edge = marchenko_pastur_edge(n_periods=n_periods, n_candidates=len(remaining))
        signal_count = sum(1 for value in remaining if value > edge + _EIGENVALUE_TOLERANCE)
        if signal_count == 0:
            break
        total_signal += signal_count
        remaining = remaining[signal_count:]
    return total_signal, edge


def effective_number_of_trials(
    candidate_returns: Sequence[Sequence[float]],
) -> EffectiveTrialsResult:
    """Estimate ``K_eff`` from column-wise candidate return streams."""
    status, eigenvalues, n_candidates, n_periods = _spectrum(candidate_returns)
    if status is not SpectrumStatus.OK:
        return EffectiveTrialsResult(
            status=status,
            k_eff=None,
            n_candidates=n_candidates,
            n_periods=n_periods,
            eigenvalues=(),
        )
    return EffectiveTrialsResult(
        status=SpectrumStatus.OK,
        k_eff=spectral_effective_rank(eigenvalues),
        n_candidates=n_candidates,
        n_periods=n_periods,
        eigenvalues=eigenvalues,
    )


def marchenko_pastur_signal_factors(
    candidate_returns: Sequence[Sequence[float]],
) -> SignalFactorResult:
    """Count common factors standing above the iterated Marchenko-Pastur bulk edge."""
    status, eigenvalues, n_candidates, n_periods = _spectrum(candidate_returns)
    if status is not SpectrumStatus.OK:
        return SignalFactorResult(
            status=status,
            n_signal_factors=None,
            bulk_edge=None,
            n_candidates=n_candidates,
            n_periods=n_periods,
            eigenvalues=(),
        )
    count, edge = marchenko_pastur_signal_count(eigenvalues, n_periods=n_periods)
    return SignalFactorResult(
        status=SpectrumStatus.OK,
        n_signal_factors=count,
        bulk_edge=edge,
        n_candidates=n_candidates,
        n_periods=n_periods,
        eigenvalues=eigenvalues,
    )


__all__ = [
    "EffectiveTrialsResult",
    "SignalFactorResult",
    "SpectrumStatus",
    "effective_number_of_trials",
    "marchenko_pastur_edge",
    "marchenko_pastur_signal_count",
    "marchenko_pastur_signal_factors",
    "spectral_effective_rank",
]
