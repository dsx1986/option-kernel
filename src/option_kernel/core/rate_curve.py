"""Pure-function yield curve linear interpolation with flat boundary clamping.

Given ``(tenor_years, rate)`` knots, returns ``r(T)`` for any ``ttm_years``
with explicit typed provenance describing whether the output was interpolated,
clamped at either edge, matched an exact knot, or degraded to a fallback rate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


class RateCurveSource(StrEnum):
    """Typed outcome enum for a single rate-curve interpolation call."""

    OK = "interpolated"
    EXTRAPOLATED_BELOW = "extrapolated_below"
    EXTRAPOLATED_ABOVE = "extrapolated_above"
    EXACT_KNOT = "exact_knot"
    PARTIAL_CURVE = "partial_curve"
    EMPTY = "empty"
    INVALID_TTM = "invalid_ttm"


@dataclass(frozen=True, slots=True)
class RateCurveKnot:
    """One ``(tenor_years, rate)`` knot on a yield curve."""

    tenor_years: float
    rate: float


@dataclass(frozen=True, slots=True)
class RateCurveInterpolation:
    """Immutable result of a single ``compute_rate_curve_interpolation`` call."""

    ttm_years: float
    r: float
    source: RateCurveSource
    reason_code: str
    knots_used_count: int
    bracket_left_tenor_years: float | None
    bracket_right_tenor_years: float | None


DEFAULT_FALLBACK_RATE = 0.04

_REASON_OK = "ok"
_REASON_EXACT = "exact_knot_match"
_REASON_LEFT_CLAMP = "ttm_below_min_tenor"
_REASON_RIGHT_CLAMP = "ttm_above_max_tenor"
_REASON_PARTIAL = "single_knot_only"
_REASON_EMPTY = "no_knots_available"
_REASON_INVALID = "ttm_not_positive_or_finite"


def _dedupe_sorted_knots(knots: Sequence[RateCurveKnot]) -> list[tuple[float, float]]:
    seen: dict[float, float] = {}
    for knot in knots:
        if not math.isfinite(knot.tenor_years) or knot.tenor_years <= 0.0:
            continue
        if not math.isfinite(knot.rate):
            continue
        seen.setdefault(float(knot.tenor_years), float(knot.rate))
    return sorted(seen.items())


def compute_rate_curve_interpolation(
    *,
    ttm_years: float,
    knots: Sequence[RateCurveKnot],
    fallback_rate: float = DEFAULT_FALLBACK_RATE,
) -> RateCurveInterpolation:
    """Linear-interpolate ``r(T)`` from ``(tenor_years, rate)`` knots.

    Pure function; never raises. Non-finite or non-positive tenors and
    non-finite rates are skipped, duplicate tenors keep the first occurrence,
    and out-of-range maturities clamp flat to the nearest boundary knot.
    """
    if not math.isfinite(ttm_years) or ttm_years <= 0.0:
        return RateCurveInterpolation(
            ttm_years=ttm_years,
            r=fallback_rate,
            source=RateCurveSource.INVALID_TTM,
            reason_code=_REASON_INVALID,
            knots_used_count=len(knots),
            bracket_left_tenor_years=None,
            bracket_right_tenor_years=None,
        )

    sorted_knots = _dedupe_sorted_knots(knots)
    count = len(sorted_knots)
    if count == 0:
        return RateCurveInterpolation(
            ttm_years=ttm_years,
            r=fallback_rate,
            source=RateCurveSource.EMPTY,
            reason_code=_REASON_EMPTY,
            knots_used_count=0,
            bracket_left_tenor_years=None,
            bracket_right_tenor_years=None,
        )
    if count == 1:
        single_tenor, single_rate = sorted_knots[0]
        return RateCurveInterpolation(
            ttm_years=ttm_years,
            r=single_rate,
            source=RateCurveSource.PARTIAL_CURVE,
            reason_code=_REASON_PARTIAL,
            knots_used_count=1,
            bracket_left_tenor_years=single_tenor,
            bracket_right_tenor_years=single_tenor,
        )

    for tenor, rate in sorted_knots:
        if math.isclose(tenor, ttm_years, rel_tol=1e-9, abs_tol=1e-12):
            return RateCurveInterpolation(
                ttm_years=ttm_years,
                r=rate,
                source=RateCurveSource.EXACT_KNOT,
                reason_code=_REASON_EXACT,
                knots_used_count=count,
                bracket_left_tenor_years=tenor,
                bracket_right_tenor_years=tenor,
            )

    first_tenor, first_rate = sorted_knots[0]
    if ttm_years < first_tenor:
        return RateCurveInterpolation(
            ttm_years=ttm_years,
            r=first_rate,
            source=RateCurveSource.EXTRAPOLATED_BELOW,
            reason_code=_REASON_LEFT_CLAMP,
            knots_used_count=count,
            bracket_left_tenor_years=first_tenor,
            bracket_right_tenor_years=first_tenor,
        )
    last_tenor, last_rate = sorted_knots[-1]
    if ttm_years > last_tenor:
        return RateCurveInterpolation(
            ttm_years=ttm_years,
            r=last_rate,
            source=RateCurveSource.EXTRAPOLATED_ABOVE,
            reason_code=_REASON_RIGHT_CLAMP,
            knots_used_count=count,
            bracket_left_tenor_years=last_tenor,
            bracket_right_tenor_years=last_tenor,
        )

    for idx in range(count - 1):
        left_tenor, left_rate = sorted_knots[idx]
        right_tenor, right_rate = sorted_knots[idx + 1]
        if left_tenor < ttm_years < right_tenor:
            weight = (ttm_years - left_tenor) / (right_tenor - left_tenor)
            return RateCurveInterpolation(
                ttm_years=ttm_years,
                r=left_rate + weight * (right_rate - left_rate),
                source=RateCurveSource.OK,
                reason_code=_REASON_OK,
                knots_used_count=count,
                bracket_left_tenor_years=left_tenor,
                bracket_right_tenor_years=right_tenor,
            )

    return RateCurveInterpolation(  # pragma: no cover - defensive
        ttm_years=ttm_years,
        r=fallback_rate,
        source=RateCurveSource.EMPTY,
        reason_code=_REASON_EMPTY,
        knots_used_count=count,
        bracket_left_tenor_years=None,
        bracket_right_tenor_years=None,
    )


__all__ = [
    "DEFAULT_FALLBACK_RATE",
    "RateCurveInterpolation",
    "RateCurveKnot",
    "RateCurveSource",
    "compute_rate_curve_interpolation",
]
