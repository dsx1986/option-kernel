"""Unregularized logistic MLE (IRLS) with explicit identifiability diagnostics.

Deliberately applies no ridge penalty, prior, or fallback: when the Fisher
information matrix is singular (e.g., quasi-complete separation or collinear
features), iteration stops and ``FitDiagnostics.converged`` reports ``False``.
Reports Peduzzi's minority-class events-per-variable floor (``EPV >= 10``) so
consumers can verify coefficient and standard-error credibility.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

MIN_EVENTS_PER_VARIABLE: Final[float] = 10.0

_MAX_NEWTON_ITERATIONS: Final[int] = 100
_NEWTON_TOLERANCE: Final[float] = 1.0e-9
_SINGULAR_PIVOT: Final[float] = 1.0e-12
_PROBABILITY_FLOOR: Final[float] = 1.0e-12


@dataclass(frozen=True, slots=True)
class FitDiagnostics:
    """Identifiability, convergence, and goodness-of-fit evidence for a logistic fit."""

    n_rows: int
    n_events: int
    n_parameters: int
    iterations: int
    converged: bool
    log_likelihood: float
    null_log_likelihood: float
    standard_errors: tuple[float, ...]
    abs_z_scores: tuple[float, ...]

    @property
    def events_per_variable(self) -> float:
        if self.n_parameters == 0:
            return 0.0
        return self.n_events / self.n_parameters

    @property
    def mcfadden_r2(self) -> float | None:
        if self.null_log_likelihood == 0.0:
            return None
        return 1.0 - (self.log_likelihood / self.null_log_likelihood)

    @property
    def max_abs_z(self) -> float | None:
        return max(self.abs_z_scores) if self.abs_z_scores else None

    @property
    def meets_peduzzi_floor(self) -> bool:
        return self.events_per_variable >= MIN_EVENTS_PER_VARIABLE


@dataclass(frozen=True, slots=True)
class LogisticFit:
    """Maximum-likelihood coefficients paired with diagnostic credibility checks."""

    coefficients: tuple[float, ...]
    diagnostics: FitDiagnostics


def sigmoid(value: float) -> float:
    """Overflow-safe logistic function on both tails."""
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    scaled = math.exp(value)
    return scaled / (1.0 + scaled)


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def _invert(matrix: Sequence[Sequence[float]]) -> list[list[float]] | None:
    size = len(matrix)
    work = [[*row, *(1.0 if i == j else 0.0 for j in range(size))] for i, row in enumerate(matrix)]
    for column in range(size):
        pivot = column
        for row in range(column + 1, size):
            if abs(work[row][column]) > abs(work[pivot][column]):
                pivot = row
        if abs(work[pivot][column]) < _SINGULAR_PIVOT:
            return None
        work[column], work[pivot] = work[pivot], work[column]
        scale = work[column][column]
        work[column] = [value / scale for value in work[column]]
        for row in range(size):
            if row == column:
                continue
            factor = work[row][column]
            if factor == 0.0:
                continue
            work[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(work[row], work[column], strict=True)
            ]
    return [row[size:] for row in work]


def _fisher_information(
    design: Sequence[Sequence[float]],
    fitted: Sequence[float],
) -> list[list[float]]:
    size = len(design[0])
    weights = [value * (1.0 - value) for value in fitted]
    return [
        [
            math.fsum(
                row[left] * weight * row[right] for row, weight in zip(design, weights, strict=True)
            )
            for right in range(size)
        ]
        for left in range(size)
    ]


def _newton_step(
    design: Sequence[Sequence[float]],
    outcomes: Sequence[bool],
    beta: Sequence[float],
) -> tuple[float, ...] | None:
    fitted = [sigmoid(_dot(row, beta)) for row in design]
    gradient = [
        math.fsum(
            row[index] * (float(outcome) - probability)
            for row, outcome, probability in zip(design, outcomes, fitted, strict=True)
        )
        for index in range(len(beta))
    ]
    inverse = _invert(_fisher_information(design, fitted))
    if inverse is None:
        return None
    return tuple(
        math.fsum(inverse[row][column] * gradient[column] for column in range(len(beta)))
        for row in range(len(beta))
    )


def _standard_errors(
    design: Sequence[Sequence[float]],
    beta: Sequence[float],
) -> tuple[float, ...]:
    fitted = [sigmoid(_dot(row, beta)) for row in design]
    inverse = _invert(_fisher_information(design, fitted))
    if inverse is None:
        return tuple(0.0 for _ in beta)
    return tuple(
        math.sqrt(inverse[index][index]) if inverse[index][index] > 0.0 else 0.0
        for index in range(len(beta))
    )


def _log_likelihood(
    design: Sequence[Sequence[float]],
    outcomes: Sequence[bool],
    beta: Sequence[float],
) -> float:
    return math.fsum(
        math.log(max(probability if outcome else 1.0 - probability, _PROBABILITY_FLOOR))
        for outcome, probability in zip(
            outcomes,
            (sigmoid(_dot(row, beta)) for row in design),
            strict=True,
        )
    )


def _null_log_likelihood(n_rows: int, positives: int) -> float:
    negatives = n_rows - positives
    base_rate = positives / n_rows
    return math.fsum(
        (
            positives * math.log(max(base_rate, _PROBABILITY_FLOOR)),
            negatives * math.log(max(1.0 - base_rate, _PROBABILITY_FLOOR)),
        )
    )


def fit_logistic(
    design: Sequence[Sequence[float]],
    outcomes: Sequence[bool],
) -> LogisticFit | None:
    """Fit unregularized logistic regression via Newton-Raphson (IRLS).

    ``design`` must already include an intercept column if desired. Returns
    ``None`` for empty or ragged inputs; returns ``converged=False`` when the
    Fisher information matrix becomes singular or iterations are exhausted.
    """
    n_rows = len(design)
    if n_rows == 0 or len(outcomes) != n_rows:
        return None
    n_parameters = len(design[0])
    if n_parameters == 0 or any(len(row) != n_parameters for row in design):
        return None
    positives = sum(1 for outcome in outcomes if outcome)

    beta = [0.0] * n_parameters
    iterations = 0
    converged = False
    while iterations < _MAX_NEWTON_ITERATIONS:
        iterations += 1
        step = _newton_step(design, outcomes, beta)
        if step is None:
            break
        beta = [value + delta for value, delta in zip(beta, step, strict=True)]
        if max(abs(delta) for delta in step) < _NEWTON_TOLERANCE:
            converged = True
            break

    errors = _standard_errors(design, beta)
    return LogisticFit(
        coefficients=tuple(beta),
        diagnostics=FitDiagnostics(
            n_rows=n_rows,
            n_events=min(positives, n_rows - positives),
            n_parameters=n_parameters,
            iterations=iterations,
            converged=converged,
            log_likelihood=_log_likelihood(design, outcomes, beta),
            null_log_likelihood=_null_log_likelihood(n_rows, positives),
            standard_errors=errors,
            abs_z_scores=tuple(
                abs(value) / error if error > 0.0 else 0.0
                for value, error in zip(beta, errors, strict=True)
            ),
        ),
    )


__all__ = [
    "MIN_EVENTS_PER_VARIABLE",
    "FitDiagnostics",
    "LogisticFit",
    "fit_logistic",
    "sigmoid",
]
