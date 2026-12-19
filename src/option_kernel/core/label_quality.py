"""Regime-label persistence (run structure / flicker) and circular-shift resolution testing.

Pure-Python module composing ``core.statistics.{all_squarable, quantile}``:
- ``label_persistence`` / ``run_lengths`` count independent label episodes and measure
  standard-error overstatement ``sqrt(n_observations / n_runs)`` plus flicker share.
- ``eta_squared`` / ``label_resolution`` test whether categorical labels separate an
  autocorrelated outcome using a circular-shift rotation null that preserves both
  the label run structure and outcome persistence (reported side by side with naive shuffle).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, TypeVar

from option_kernel.core.statistics import all_squarable, quantile

MIN_PERSISTENCE_OBSERVATIONS: Final[int] = 20
DEFAULT_FLICKER_LENGTH: Final[int] = 2
MIN_RESOLUTION_OBSERVATIONS: Final[int] = 40
MIN_PERMUTATIONS: Final[int] = 99

_LCG_MULTIPLIER: Final[int] = 6364136223846793005
_LCG_INCREMENT: Final[int] = 1442695040888963407
_LCG_MODULUS: Final[int] = 2**64
_LCG_SHIFT: Final[int] = 11
_LCG_SCALE: Final[float] = float(2**53)
_NULL_UPPER_QUANTILE: Final[float] = 0.95

_ItemT = TypeVar("_ItemT")


def _opt_float(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


class PersistenceStatus(StrEnum):
    """Typed outcome for label run-structure persistence diagnostics."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    INVALID_LABEL = "invalid_label"
    INVALID_FLICKER_LENGTH = "invalid_flicker_length"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"


@dataclass(frozen=True, slots=True)
class LabelPersistence:
    """Episode count, run lengths, one-step persistence, and flicker share."""

    status: PersistenceStatus
    n_runs: int
    mean_run_length: float | None
    median_run_length: float | None
    longest_run: int
    one_step_persistence: float | None
    flicker_share: float | None
    flicker_length: int
    n_labels: int
    n_observations: int

    @property
    def is_ok(self) -> bool:
        return self.status is PersistenceStatus.OK

    @property
    def effective_episodes(self) -> int:
        return self.n_runs

    @property
    def overstatement_factor(self) -> float | None:
        return None if self.n_runs < 1 else math.sqrt(self.n_observations / self.n_runs)

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "n_runs": int(self.n_runs),
            "effective_episodes": int(self.effective_episodes),
            "overstatement_factor": _opt_float(self.overstatement_factor),
            "mean_run_length": _opt_float(self.mean_run_length),
            "median_run_length": _opt_float(self.median_run_length),
            "longest_run": int(self.longest_run),
            "one_step_persistence": _opt_float(self.one_step_persistence),
            "flicker_share": _opt_float(self.flicker_share),
            "flicker_length": int(self.flicker_length),
            "n_labels": int(self.n_labels),
            "n_observations": int(self.n_observations),
        }


def run_lengths(labels: Sequence[str]) -> tuple[int, ...]:
    """Return lengths of maximal constant stretches in order."""
    if not labels:
        return ()
    lengths: list[int] = []
    current = 1
    for idx in range(1, len(labels)):
        if labels[idx] == labels[idx - 1]:
            current += 1
            continue
        lengths.append(current)
        current = 1
    lengths.append(current)
    return tuple(lengths)


def _failed_persistence(
    status: PersistenceStatus,
    *,
    labels: Sequence[str],
    flicker_length: int,
) -> LabelPersistence:
    return LabelPersistence(
        status=status,
        n_runs=0,
        mean_run_length=None,
        median_run_length=None,
        longest_run=0,
        one_step_persistence=None,
        flicker_share=None,
        flicker_length=flicker_length,
        n_labels=len(set(labels)),
        n_observations=len(labels),
    )


def label_persistence(
    labels: Sequence[str],
    *,
    flicker_length: int = DEFAULT_FLICKER_LENGTH,
) -> LabelPersistence:
    """Measure run structure, effective episode count, and flicker share of ``labels``."""
    if flicker_length < 1:
        return _failed_persistence(
            PersistenceStatus.INVALID_FLICKER_LENGTH, labels=labels, flicker_length=flicker_length
        )
    if not labels:
        return _failed_persistence(
            PersistenceStatus.EMPTY_INPUT, labels=labels, flicker_length=flicker_length
        )
    if any(not label.strip() for label in labels):
        return _failed_persistence(
            PersistenceStatus.INVALID_LABEL, labels=labels, flicker_length=flicker_length
        )
    if len(labels) < MIN_PERSISTENCE_OBSERVATIONS:
        return _failed_persistence(
            PersistenceStatus.INSUFFICIENT_OBSERVATIONS,
            labels=labels,
            flicker_length=flicker_length,
        )
    lengths = run_lengths(labels)
    held = sum(1 for idx in range(1, len(labels)) if labels[idx] == labels[idx - 1])
    flickering = sum(length for length in lengths if length <= flicker_length)
    return LabelPersistence(
        status=PersistenceStatus.OK,
        n_runs=len(lengths),
        mean_run_length=len(labels) / len(lengths),
        median_run_length=quantile(sorted(float(v) for v in lengths), 0.5),
        longest_run=max(lengths),
        one_step_persistence=held / (len(labels) - 1),
        flicker_share=flickering / len(labels),
        flicker_length=flicker_length,
        n_labels=len(set(labels)),
        n_observations=len(labels),
    )


class LabelNull(StrEnum):
    """Permutation null used for label-resolution inference."""

    CIRCULAR_SHIFT = "circular_shift"
    INDEPENDENT_SHUFFLE = "independent_shuffle"


class ResolutionStatus(StrEnum):
    """Typed outcome for circular-shift label-resolution testing."""

    OK = "ok"
    LENGTH_MISMATCH = "length_mismatch"
    NON_FINITE_INPUT = "non_finite_input"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    INSUFFICIENT_PERMUTATIONS = "insufficient_permutations"
    INVALID_LABEL = "invalid_label"
    SINGLE_LABEL = "single_label"
    DEGENERATE_OUTCOME = "degenerate_outcome"


@dataclass(frozen=True, slots=True)
class LabelResolution:
    """Between-label ``eta^2`` tested against circular-shift and naive shuffle nulls."""

    status: ResolutionStatus
    eta_squared: float | None
    p_value: float | None
    naive_p_value: float | None
    null_median: float | None
    null_upper: float | None
    n_labels: int
    n_observations: int
    requested_permutations: int
    permutations: int

    @property
    def is_ok(self) -> bool:
        return self.status is ResolutionStatus.OK

    @property
    def null_model(self) -> LabelNull:
        return LabelNull.CIRCULAR_SHIFT

    def resolution_demonstrated(self, *, level: float = 0.05) -> bool | None:
        return None if self.p_value is None else self.p_value <= level

    @property
    def detectable_eta_squared(self) -> float | None:
        return self.null_upper

    def naive_would_disagree(self, *, level: float = 0.05) -> bool | None:
        if self.p_value is None or self.naive_p_value is None:
            return None
        return self.naive_p_value <= level < self.p_value

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "eta_squared": _opt_float(self.eta_squared),
            "p_value": _opt_float(self.p_value),
            "naive_p_value": _opt_float(self.naive_p_value),
            "null_median": _opt_float(self.null_median),
            "null_upper": _opt_float(self.null_upper),
            "null_model": str(self.null_model),
            "resolution_demonstrated": self.resolution_demonstrated(),
            "detectable_eta_squared": _opt_float(self.detectable_eta_squared),
            "naive_would_disagree": self.naive_would_disagree(),
            "n_labels": int(self.n_labels),
            "n_observations": int(self.n_observations),
            "requested_permutations": int(self.requested_permutations),
            "permutations": int(self.permutations),
        }


def eta_squared(labels: Sequence[str], outcomes: Sequence[float]) -> float | None:
    """Compute between-label share of outcome variance, or ``None`` if degenerate."""
    total_count = len(outcomes)
    if (
        total_count == 0
        or len(labels) != total_count
        or any(not label.strip() for label in labels)
        or not all_squarable(outcomes)
    ):
        return None
    grand = math.fsum(outcomes) / total_count
    groups: dict[str, list[float]] = {}
    for label, value in zip(labels, outcomes, strict=True):
        groups.setdefault(label, []).append(value)
    total = math.fsum((v - grand) ** 2 for v in outcomes)
    if total <= 0.0:
        return None
    between = math.fsum(
        len(members) * (math.fsum(members) / len(members) - grand) ** 2
        for members in groups.values()
    )
    return between / total


def _permuted(values: Sequence[_ItemT], seed: int) -> list[_ItemT]:
    state = seed % _LCG_MODULUS
    order = list(values)
    for idx in range(len(order) - 1, 0, -1):
        state = (state * _LCG_MULTIPLIER + _LCG_INCREMENT) % _LCG_MODULUS
        pick = min(int((state >> _LCG_SHIFT) / _LCG_SCALE * (idx + 1)), idx)
        order[idx], order[pick] = order[pick], order[idx]
    return order


def _rotations(count: int, permutations: int, seed: int) -> list[int]:
    support = list(range(1, count))
    if permutations >= len(support):
        return support
    return _permuted(support, seed)[:permutations]


def _tail_probability(null: Sequence[float], observed: float) -> float:
    return (1 + sum(1 for v in null if v >= observed)) / (1 + len(null))


def _failed_resolution(
    status: ResolutionStatus,
    *,
    labels: int,
    count: int,
    requested_permutations: int,
) -> LabelResolution:
    return LabelResolution(
        status=status,
        eta_squared=None,
        p_value=None,
        naive_p_value=None,
        null_median=None,
        null_upper=None,
        n_labels=labels,
        n_observations=count,
        requested_permutations=requested_permutations,
        permutations=0,
    )


def label_resolution(
    *,
    labels: Sequence[str],
    outcomes: Sequence[float],
    permutations: int = 999,
    seed: int = 20260827,
) -> LabelResolution:
    """Test whether categorical ``labels`` separate ``outcomes`` under circular-shift null."""
    fault: ResolutionStatus | None = None
    if len(labels) != len(outcomes):
        fault = ResolutionStatus.LENGTH_MISMATCH
    elif not all_squarable(outcomes):
        fault = ResolutionStatus.NON_FINITE_INPUT
    elif len(labels) < MIN_RESOLUTION_OBSERVATIONS:
        fault = ResolutionStatus.INSUFFICIENT_OBSERVATIONS
    elif permutations < MIN_PERMUTATIONS:
        fault = ResolutionStatus.INSUFFICIENT_PERMUTATIONS
    elif any(not label.strip() for label in labels):
        fault = ResolutionStatus.INVALID_LABEL
    elif len(set(labels)) < 2:
        fault = ResolutionStatus.SINGLE_LABEL
    if fault is not None:
        return _failed_resolution(
            fault,
            labels=len(set(labels)),
            count=len(labels),
            requested_permutations=permutations,
        )
    observed = eta_squared(labels, outcomes)
    if observed is None:
        return _failed_resolution(
            ResolutionStatus.DEGENERATE_OUTCOME,
            labels=len(set(labels)),
            count=len(labels),
            requested_permutations=permutations,
        )
    offsets = _rotations(len(labels), permutations, seed)
    actual = len(offsets)
    rotated = [
        eta_squared(list(labels[offset:]) + list(labels[:offset]), outcomes) or 0.0
        for offset in offsets
    ]
    shuffled = [
        eta_squared(_permuted(labels, seed + idx * 7919), outcomes) or 0.0 for idx in range(actual)
    ]
    rotated_sorted = sorted(rotated)
    return LabelResolution(
        status=ResolutionStatus.OK,
        eta_squared=observed,
        p_value=_tail_probability(rotated, observed),
        naive_p_value=_tail_probability(shuffled, observed),
        null_median=quantile(rotated_sorted, 0.5),
        null_upper=quantile(rotated_sorted, _NULL_UPPER_QUANTILE),
        n_labels=len(set(labels)),
        n_observations=len(labels),
        requested_permutations=permutations,
        permutations=actual,
    )


__all__ = [
    "DEFAULT_FLICKER_LENGTH",
    "MIN_PERMUTATIONS",
    "MIN_PERSISTENCE_OBSERVATIONS",
    "MIN_RESOLUTION_OBSERVATIONS",
    "LabelNull",
    "LabelPersistence",
    "LabelResolution",
    "PersistenceStatus",
    "ResolutionStatus",
    "eta_squared",
    "label_persistence",
    "label_resolution",
    "run_lengths",
]
