"""Early-exercise probability estimator reusing American-pricer boundaries.

When boundary samples ``(time_to_expiry_years, exercise_spot)`` are supplied,
estimates probability from signed relative distance to the nearest usable
boundary sample. When no usable sample is available, falls back to a bounded
moneyness heuristic and labels the result explicitly via
``EarlyExerciseSource.FALLBACK_FORMULA``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

from option_kernel.core.types import OptionRight


class EarlyExerciseSource(StrEnum):
    """Origin of an early-exercise probability estimate."""

    BOUNDARY = "boundary"
    FALLBACK_FORMULA = "fallback_formula"
    UNAVAILABLE = "unavailable"


REASON_BOUNDARY: Final[str] = "boundary_distance_estimate"
REASON_FALLBACK_FORMULA: Final[str] = "fallback_moneyness_estimate"
REASON_UNAVAILABLE: Final[str] = "no_boundary_and_inputs_unusable"
REASON_INVALID_INPUT: Final[str] = "invalid_input"


@dataclass(frozen=True, slots=True)
class EarlyExerciseInput:
    """Caller-supplied inputs for early-exercise estimation."""

    option_right: OptionRight
    spot: float
    strike: float
    time_to_expiry_years: float
    boundary_samples: tuple[tuple[float, float | None], ...] = ()


@dataclass(frozen=True, slots=True)
class EarlyExerciseProbability:
    """Typed early-exercise probability result with explicit source provenance."""

    source: EarlyExerciseSource
    reason_code: str
    probability: float
    distance_pct: float | None = None
    boundary_spot_used: float | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)


def _is_finite_positive(value: float) -> bool:
    return math.isfinite(value) and value > 0.0


def _validate(inputs: EarlyExerciseInput) -> str | None:
    if not _is_finite_positive(inputs.spot):
        return f"spot must be finite > 0; got {inputs.spot}."
    if not _is_finite_positive(inputs.strike):
        return f"strike must be finite > 0; got {inputs.strike}."
    if not math.isfinite(inputs.time_to_expiry_years) or inputs.time_to_expiry_years < 0.0:
        return f"time_to_expiry_years must be finite >= 0; got {inputs.time_to_expiry_years}."
    return None


def _pick_boundary(
    samples: Sequence[tuple[float, float | None]],
    time_to_expiry: float,
) -> tuple[float, float] | None:
    best: tuple[float, float] | None = None
    best_diff = math.inf
    for sample_ttm, exercise_spot in samples:
        if not math.isfinite(sample_ttm) or sample_ttm < 0.0:
            continue
        if exercise_spot is None or not _is_finite_positive(exercise_spot):
            continue
        diff = abs(sample_ttm - time_to_expiry)
        if diff < best_diff:
            best = (sample_ttm, exercise_spot)
            best_diff = diff
    return best


def _boundary_probability(
    *,
    option_right: OptionRight,
    spot: float,
    boundary_spot: float,
) -> tuple[float, float]:
    # Signed cushion outside the optimal exercise region: negative means already inside.
    if option_right == OptionRight.PUT:
        distance_pct = (spot - boundary_spot) / boundary_spot
    else:
        distance_pct = (boundary_spot - spot) / boundary_spot
    if distance_pct >= 0.10:
        probability = 0.0
    elif distance_pct <= -0.10:
        probability = 1.0
    else:
        probability = (0.10 - distance_pct) / 0.20
    return probability, distance_pct


def _fallback_probability(
    *,
    option_right: OptionRight,
    spot: float,
    strike: float,
) -> float:
    if option_right == OptionRight.PUT:
        moneyness = (strike - spot) / strike
    else:
        moneyness = (spot - strike) / strike
    if moneyness <= 0.0:
        return 0.0
    if moneyness >= 0.20:
        return 1.0
    return moneyness / 0.20


def evaluate_early_exercise_probability(
    inputs: EarlyExerciseInput,
) -> EarlyExerciseProbability:
    """Return the early-exercise probability estimate. Never raises."""
    error = _validate(inputs)
    if error is not None:
        return EarlyExerciseProbability(
            source=EarlyExerciseSource.UNAVAILABLE,
            reason_code=REASON_INVALID_INPUT,
            probability=0.0,
            notes=(error,),
        )
    if inputs.time_to_expiry_years == 0.0:
        return EarlyExerciseProbability(
            source=EarlyExerciseSource.UNAVAILABLE,
            reason_code=REASON_UNAVAILABLE,
            probability=0.0,
            notes=("time_to_expiry_years=0; not an early exercise.",),
        )
    boundary = _pick_boundary(inputs.boundary_samples, inputs.time_to_expiry_years)
    if boundary is not None:
        _, boundary_spot = boundary
        probability, distance_pct = _boundary_probability(
            option_right=inputs.option_right,
            spot=inputs.spot,
            boundary_spot=boundary_spot,
        )
        return EarlyExerciseProbability(
            source=EarlyExerciseSource.BOUNDARY,
            reason_code=REASON_BOUNDARY,
            probability=probability,
            distance_pct=distance_pct,
            boundary_spot_used=boundary_spot,
        )
    return EarlyExerciseProbability(
        source=EarlyExerciseSource.FALLBACK_FORMULA,
        reason_code=REASON_FALLBACK_FORMULA,
        probability=_fallback_probability(
            option_right=inputs.option_right,
            spot=inputs.spot,
            strike=inputs.strike,
        ),
        notes=("no usable boundary sample; falling back to moneyness heuristic.",),
    )


__all__ = [
    "REASON_BOUNDARY",
    "REASON_FALLBACK_FORMULA",
    "REASON_INVALID_INPUT",
    "REASON_UNAVAILABLE",
    "EarlyExerciseInput",
    "EarlyExerciseProbability",
    "EarlyExerciseSource",
    "evaluate_early_exercise_probability",
]
