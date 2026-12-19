"""Stationary bootstrap (Politis & Romano 1994) and White's Reality Check (2000).

Provides serial-dependence-preserving geometric-block resampling indices with
wraparound, plus White's data-snooping-corrected Reality Check comparing the
maximum mean outperformance across ``N`` candidate return streams against its
centred bootstrap null.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.statistics import quantile, sample_mean

DEFAULT_RESAMPLES: Final[int] = 2_000


class RealityCheckStatus(StrEnum):
    """Typed outcome — invalid or ragged inputs never raise."""

    OK = "ok"
    SHAPE_MISMATCH = "shape_mismatch"
    INSUFFICIENT_CANDIDATES = "insufficient_candidates"
    INSUFFICIENT_PERIODS = "insufficient_periods"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_BLOCK_SIZE = "invalid_block_size"
    INVALID_RESAMPLES = "invalid_resamples"


@dataclass(frozen=True, slots=True)
class RealityCheckResult:
    """Reality Check outcome with null upper-tail critical quantiles."""

    status: RealityCheckStatus
    p_value: float | None
    test_statistic: float | None
    best_candidate_index: int | None
    critical_values: tuple[tuple[float, float], ...]
    n_candidates: int
    n_periods: int
    n_resamples: int
    block_size: float | None

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "p_value": self.p_value,
            "test_statistic": self.test_statistic,
            "best_candidate_index": self.best_candidate_index,
            "critical_values": {f"{level:g}": value for level, value in self.critical_values},
            "n_candidates": int(self.n_candidates),
            "n_periods": int(self.n_periods),
            "n_resamples": int(self.n_resamples),
            "block_size": self.block_size,
        }


def default_block_size(n_periods: int) -> float:
    """Expected stationary-bootstrap block length using the ``T^(1/3)`` rule."""
    return max(1.0, float(n_periods) ** (1.0 / 3.0))


def _geometric(probability: float, rng: random.Random) -> int:
    if probability >= 1.0:
        return 1
    uniform = rng.random()
    if uniform <= 0.0:
        uniform = 1e-18
    return max(1, math.ceil(math.log(uniform) / math.log(1.0 - probability)))


def stationary_bootstrap_indices(
    n_periods: int,
    *,
    block_size: float,
    rng: random.Random,
) -> list[int]:
    """Draw one stationary-bootstrap index sequence with circular wraparound."""
    stop_probability = 1.0 / block_size
    indices: list[int] = []
    while len(indices) < n_periods:
        start = rng.randrange(n_periods)
        length = _geometric(stop_probability, rng)
        for offset in range(length):
            if len(indices) >= n_periods:
                break
            indices.append((start + offset) % n_periods)
    return indices


def _failed(
    status: RealityCheckStatus,
    n_candidates: int,
    n_periods: int,
    n_resamples: int,
) -> RealityCheckResult:
    return RealityCheckResult(
        status=status,
        p_value=None,
        test_statistic=None,
        best_candidate_index=None,
        critical_values=(),
        n_candidates=n_candidates,
        n_periods=n_periods,
        n_resamples=n_resamples,
        block_size=None,
    )


def _validate(
    candidate_returns: Sequence[Sequence[float]],
    benchmark_returns: Sequence[float] | None,
    n_resamples: int,
    block_size: float | None,
) -> RealityCheckResult | tuple[list[float], float]:
    n_candidates = len(candidate_returns)
    if n_candidates < 1:
        return _failed(RealityCheckStatus.INSUFFICIENT_CANDIDATES, 0, 0, n_resamples)
    n_periods = len(candidate_returns[0])
    if any(len(column) != n_periods for column in candidate_returns):
        return _failed(RealityCheckStatus.SHAPE_MISMATCH, n_candidates, n_periods, n_resamples)
    if n_periods < 2:
        return _failed(
            RealityCheckStatus.INSUFFICIENT_PERIODS, n_candidates, n_periods, n_resamples
        )
    benchmark = [0.0] * n_periods if benchmark_returns is None else list(benchmark_returns)
    if len(benchmark) != n_periods:
        return _failed(RealityCheckStatus.SHAPE_MISMATCH, n_candidates, n_periods, n_resamples)
    if any(not math.isfinite(value) for value in benchmark) or any(
        not math.isfinite(value) for column in candidate_returns for value in column
    ):
        return _failed(RealityCheckStatus.NON_FINITE_INPUT, n_candidates, n_periods, n_resamples)
    if n_resamples < 1:
        return _failed(RealityCheckStatus.INVALID_RESAMPLES, n_candidates, n_periods, n_resamples)
    resolved_block = default_block_size(n_periods) if block_size is None else float(block_size)
    if not math.isfinite(resolved_block) or resolved_block <= 0.0:
        return _failed(RealityCheckStatus.INVALID_BLOCK_SIZE, n_candidates, n_periods, n_resamples)
    return benchmark, resolved_block


def _null_distribution(
    centred_rows: list[list[float]],
    *,
    n_candidates: int,
    n_resamples: int,
    block_size: float,
    seed: int,
) -> list[float]:
    n_periods = len(centred_rows)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        indices = stationary_bootstrap_indices(n_periods, block_size=block_size, rng=rng)
        totals = [0.0] * n_candidates
        for index in indices:
            totals = [a + b for a, b in zip(totals, centred_rows[index], strict=True)]
        draws.append(max(total / n_periods for total in totals))
    return draws


def whites_reality_check(
    candidate_returns: Sequence[Sequence[float]],
    *,
    benchmark_returns: Sequence[float] | None = None,
    n_resamples: int = DEFAULT_RESAMPLES,
    block_size: float | None = None,
    seed: int = 0,
) -> RealityCheckResult:
    """Test whether any candidate beats the benchmark, adjusting for max-picking."""
    validated = _validate(candidate_returns, benchmark_returns, n_resamples, block_size)
    if isinstance(validated, RealityCheckResult):
        return validated
    benchmark, resolved_block = validated
    n_candidates = len(candidate_returns)
    n_periods = len(benchmark)

    relative: list[list[float]] = [
        [column[t] - benchmark[t] for t in range(n_periods)] for column in candidate_returns
    ]
    means = [sample_mean(column) for column in relative]
    test_statistic = max(means)
    best_index = means.index(test_statistic)
    centred_rows: list[list[float]] = [
        [relative[n][t] - means[n] for n in range(n_candidates)] for t in range(n_periods)
    ]

    null_draws = _null_distribution(
        centred_rows,
        n_candidates=n_candidates,
        n_resamples=n_resamples,
        block_size=resolved_block,
        seed=seed,
    )
    exceedances = sum(1 for draw in null_draws if draw >= test_statistic)
    # Add-one correction prevents reporting p == 0.0 when sampling resolution is 1/(B+1).
    p_value = (exceedances + 1) / (n_resamples + 1)
    ordered = sorted(null_draws)
    return RealityCheckResult(
        status=RealityCheckStatus.OK,
        p_value=p_value,
        test_statistic=test_statistic,
        best_candidate_index=best_index,
        critical_values=tuple((level, quantile(ordered, level)) for level in (0.90, 0.95, 0.99)),
        n_candidates=n_candidates,
        n_periods=n_periods,
        n_resamples=n_resamples,
        block_size=resolved_block,
    )


__all__ = [
    "DEFAULT_RESAMPLES",
    "RealityCheckResult",
    "RealityCheckStatus",
    "default_block_size",
    "stationary_bootstrap_indices",
    "whites_reality_check",
]
