"""Multiple-testing control: Benjamini-Hochberg FDR and Rademacher Anti-Serum (RAS).

Pure-Python module composing ``core.sharpe_evidence.{EvidenceProvenance, NOT_APPLICABLE,
TrialCountSource}`` and ``core.tail_risk.THRESHOLD_SOURCE_DEFAULT``:
- ``benjamini_hochberg`` adjusts an entire family of labeled p-values to monotone q-values.
- ``normalize_column_norms`` / ``massart_upper_bound`` / ``rademacher_complexity`` estimate
  empirical Rademacher complexity directly from candidate return/IC matrices.
- ``ras_sharpe_adjustment`` / ``ras_ic_adjustment`` compute Paleologo (2024) lower bounds
  with explicit data-snooping vs. estimation-error decomposition and ``kappa_exceeded`` tagging.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.sharpe_evidence import (
    NOT_APPLICABLE,
    EvidenceProvenance,
    TrialCountSource,
)
from option_kernel.core.tail_risk import THRESHOLD_SOURCE_DEFAULT

DEFAULT_SIMULATIONS: Final[int] = 2_000
DEFAULT_IC_KAPPA: Final[float] = 0.02
_MIN_NORM: Final[float] = 1e-12


def benjamini_hochberg(p_values: Mapping[str, float]) -> dict[str, float]:
    """Return monotone Benjamini-Hochberg q-values over the full test family."""
    if not p_values:
        return {}
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    total = len(ordered)
    adjusted: list[float] = []
    running_min = 1.0
    for rank in range(total, 0, -1):
        raw = ordered[rank - 1][1] * total / rank
        running_min = min(running_min, raw, 1.0)
        adjusted.append(running_min)
    adjusted.reverse()
    return {label: round(q, 6) for (label, _), q in zip(ordered, adjusted, strict=True)}


class RasStatus(StrEnum):
    """Typed outcome for Rademacher complexity and RAS lower-bound calculations."""

    OK = "ok"
    INSUFFICIENT_CANDIDATES = "insufficient_candidates"
    INSUFFICIENT_PERIODS = "insufficient_periods"
    RAGGED_INPUT = "ragged_input"
    INVALID_DELTA = "invalid_delta"
    INVALID_KAPPA = "invalid_kappa"
    INVALID_COMPLEXITY = "invalid_complexity"
    NON_FINITE_INPUT = "non_finite_input"


@dataclass(frozen=True, slots=True)
class ComplexityResult:
    """Empirical Rademacher complexity paired with Massart's finite-class bound."""

    status: RasStatus
    complexity: float | None
    massart_bound: float | None
    complexity_ratio: float | None
    n_candidates: int
    n_periods: int
    n_simulations: int

    @property
    def is_ok(self) -> bool:
        return self.status is RasStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "complexity": self.complexity,
            "massart_bound": self.massart_bound,
            "complexity_ratio": self.complexity_ratio,
            "n_candidates": int(self.n_candidates),
            "n_periods": int(self.n_periods),
            "n_simulations": int(self.n_simulations),
        }


@dataclass(frozen=True, slots=True)
class RasResult:
    """Per-candidate RAS lower bounds with separate snooping and estimation penalties."""

    status: RasStatus
    adjusted_values: tuple[float, ...]
    observed_values: tuple[float, ...]
    data_snooping_penalty: float | None
    estimation_error: float | None
    complexity: ComplexityResult | None
    n_significant: int
    provenance: EvidenceProvenance | None

    @property
    def is_ok(self) -> bool:
        return self.status is RasStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "adjusted_values": [float(v) for v in self.adjusted_values],
            "observed_values": [float(v) for v in self.observed_values],
            "data_snooping_penalty": self.data_snooping_penalty,
            "estimation_error": self.estimation_error,
            "complexity": self.complexity.to_payload() if self.complexity is not None else None,
            "n_significant": int(self.n_significant),
            "provenance": self.provenance.to_payload() if self.provenance is not None else None,
        }


def normalize_column_norms(columns: Sequence[Sequence[float]]) -> list[list[float]]:
    """Rescale each candidate series to Euclidean norm ``sqrt(T)``."""
    if not columns:
        return []
    target = math.sqrt(len(columns[0]))
    normalized: list[list[float]] = []
    for column in columns:
        norm = math.sqrt(math.fsum(v * v for v in column))
        scale = target / max(norm, _MIN_NORM)
        normalized.append([float(v) * scale for v in column])
    return normalized


def massart_upper_bound(columns: Sequence[Sequence[float]]) -> float:
    """Compute Massart's finite-class upper bound in native column units."""
    if not columns:
        return float("nan")
    n_periods = len(columns[0])
    n_candidates = len(columns)
    if n_periods < 1 or n_candidates < 2:
        return float("nan")
    max_norm = max(math.sqrt(math.fsum(v * v for v in col)) for col in columns)
    return max_norm * math.sqrt(2.0 * math.log(n_candidates)) / n_periods


def _complexity_failed(
    status: RasStatus, n_candidates: int, n_periods: int, n_simulations: int
) -> ComplexityResult:
    return ComplexityResult(status, None, None, None, n_candidates, n_periods, n_simulations)


def rademacher_complexity(
    columns: Sequence[Sequence[float]],
    *,
    n_simulations: int = DEFAULT_SIMULATIONS,
    seed: int = 0,
) -> ComplexityResult:
    """Estimate empirical Rademacher complexity via Monte Carlo random sign flips."""
    n_candidates = len(columns)
    if n_candidates < 2:
        return _complexity_failed(RasStatus.INSUFFICIENT_CANDIDATES, n_candidates, 0, n_simulations)
    n_periods = len(columns[0])
    if any(len(col) != n_periods for col in columns):
        return _complexity_failed(RasStatus.RAGGED_INPUT, n_candidates, n_periods, n_simulations)
    if n_periods < 2:
        return _complexity_failed(
            RasStatus.INSUFFICIENT_PERIODS, n_candidates, n_periods, n_simulations
        )
    if any(not math.isfinite(v) for col in columns for v in col):
        return _complexity_failed(
            RasStatus.NON_FINITE_INPUT, n_candidates, n_periods, n_simulations
        )
    if n_simulations < 1:
        return _complexity_failed(
            RasStatus.INVALID_COMPLEXITY, n_candidates, n_periods, n_simulations
        )
    rows = [[float(columns[n][t]) for n in range(n_candidates)] for t in range(n_periods)]
    totals = [math.fsum(float(v) for v in col) for col in columns]
    rng = random.Random(seed)
    running_max = 0.0
    for _ in range(n_simulations):
        plus_sums = [0.0] * n_candidates
        for row in rows:
            if rng.getrandbits(1):
                plus_sums = [a + b for a, b in zip(plus_sums, row, strict=True)]
        running_max += max(
            (2.0 * plus - total) / n_periods for plus, total in zip(plus_sums, totals, strict=True)
        )
    complexity = running_max / n_simulations
    massart = massart_upper_bound(columns)
    ratio = complexity / massart if massart and math.isfinite(massart) else None
    return ComplexityResult(
        status=RasStatus.OK,
        complexity=complexity,
        massart_bound=massart,
        complexity_ratio=ratio,
        n_candidates=n_candidates,
        n_periods=n_periods,
        n_simulations=n_simulations,
    )


def _ras_failed(status: RasStatus, observed: Sequence[float]) -> RasResult:
    return RasResult(
        status=status,
        adjusted_values=(),
        observed_values=tuple(float(v) for v in observed),
        data_snooping_penalty=None,
        estimation_error=None,
        complexity=None,
        n_significant=0,
        provenance=None,
    )


def _guard_ras(
    observed: Sequence[float],
    complexity: ComplexityResult,
    delta: float,
    n_periods: int,
) -> RasResult | None:
    if not observed:
        return _ras_failed(RasStatus.INSUFFICIENT_CANDIDATES, observed)
    if any(not math.isfinite(v) for v in observed):
        return _ras_failed(RasStatus.NON_FINITE_INPUT, observed)
    if not complexity.is_ok or complexity.complexity is None:
        return _ras_failed(RasStatus.INVALID_COMPLEXITY, observed)
    if not 0.0 < delta < 1.0:
        return _ras_failed(RasStatus.INVALID_DELTA, observed)
    if n_periods < 2:
        return _ras_failed(RasStatus.INSUFFICIENT_PERIODS, observed)
    return None


def ras_sharpe_adjustment(
    observed_sharpe_native: Sequence[float],
    *,
    complexity: ComplexityResult,
    n_periods: int,
    delta: float = 0.05,
    sample_unit: str = "period_return",
    periods_per_year: float = 1.0,
) -> RasResult:
    """Compute sub-Gaussian RAS lower bounds on per-period native Sharpe ratios."""
    guard = _guard_ras(observed_sharpe_native, complexity, delta, n_periods)
    if guard is not None:
        return guard
    assert complexity.complexity is not None
    n_candidates = len(observed_sharpe_native)
    data_snooping = 2.0 * complexity.complexity
    sub_gaussian = 3.0 * math.sqrt(2.0 * math.log(2.0 / delta) / n_periods)
    union_bound = math.sqrt(2.0 * math.log(2.0 * n_candidates / delta) / n_periods)
    estimation_error = sub_gaussian + union_bound
    adjusted = tuple(float(v) - data_snooping - estimation_error for v in observed_sharpe_native)
    return RasResult(
        status=RasStatus.OK,
        adjusted_values=adjusted,
        observed_values=tuple(float(v) for v in observed_sharpe_native),
        data_snooping_penalty=data_snooping,
        estimation_error=estimation_error,
        complexity=complexity,
        n_significant=sum(1 for v in adjusted if v > 0.0),
        provenance=EvidenceProvenance(
            statistic="ras_sharpe",
            n_trials=n_candidates,
            n_trials_source=TrialCountSource.DECLARED,
            n_observations=n_periods,
            sample_unit=sample_unit,
            periods_per_year=periods_per_year,
            variance_trials_source=NOT_APPLICABLE,
        ),
    )


def ras_ic_adjustment(
    observed_ic: Sequence[float],
    *,
    complexity: ComplexityResult,
    n_periods: int,
    delta: float = 0.05,
    kappa: float = DEFAULT_IC_KAPPA,
    kappa_source: str = THRESHOLD_SOURCE_DEFAULT,
    sample_unit: str = "period_ic",
) -> RasResult:
    """Compute Hoeffding RAS lower bounds on per-period information coefficients."""
    guard = _guard_ras(observed_ic, complexity, delta, n_periods)
    if guard is not None:
        return guard
    assert complexity.complexity is not None
    if not math.isfinite(kappa) or kappa <= 0.0:
        return _ras_failed(RasStatus.INVALID_KAPPA, observed_ic)
    data_snooping = 2.0 * complexity.complexity
    estimation_error = 2.0 * kappa * math.sqrt(math.log(2.0 / delta) / n_periods)
    adjusted = tuple(float(v) - data_snooping - estimation_error for v in observed_ic)
    kappa_exceeded = any(abs(v) > kappa for v in observed_ic)
    threshold_source = f"{kappa_source}:kappa_exceeded" if kappa_exceeded else kappa_source
    return RasResult(
        status=RasStatus.OK,
        adjusted_values=adjusted,
        observed_values=tuple(float(v) for v in observed_ic),
        data_snooping_penalty=data_snooping,
        estimation_error=estimation_error,
        complexity=complexity,
        n_significant=sum(1 for v in adjusted if v > 0.0),
        provenance=EvidenceProvenance(
            statistic="ras_ic",
            n_trials=len(observed_ic),
            n_trials_source=TrialCountSource.DECLARED,
            n_observations=n_periods,
            sample_unit=sample_unit,
            periods_per_year=1.0,
            variance_trials_source=NOT_APPLICABLE,
            threshold_source=threshold_source,
        ),
    )


__all__ = [
    "DEFAULT_IC_KAPPA",
    "DEFAULT_SIMULATIONS",
    "ComplexityResult",
    "RasResult",
    "RasStatus",
    "benjamini_hochberg",
    "massart_upper_bound",
    "normalize_column_norms",
    "rademacher_complexity",
    "ras_ic_adjustment",
    "ras_sharpe_adjustment",
]
