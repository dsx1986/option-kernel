"""Overnight-gap vs. diffusive intraday Variance Risk Premium decomposition.

Separates unhedgeable overnight gap variance (``g * RV^2``) from intraday
diffusive variance (``(1 - g) * RV^2``) while enforcing strict per-symbol
provenance (no default share fallback when a measurement is missing).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

SHARE_MIN: Final[float] = 0.0
SHARE_MAX: Final[float] = 1.0
SHARE_VARIANCE_BASIS: Final[str] = "close_to_close"

_SHARE_SOURCE_NONE: Final[str] = "none"
_REASON_OK: Final[str] = "ok"
_REASON_NOT_SUPPLIED: Final[str] = "gap_adjustment_not_supplied"
_REASON_MISSING_IV: Final[str] = "atm_iv_unavailable"
_REASON_MISSING_RV: Final[str] = "realized_vol_unavailable"
_REASON_SHARE_MISSING: Final[str] = "overnight_share_unavailable"
_REASON_SHARE_OUT_OF_DOMAIN: Final[str] = "overnight_share_out_of_domain"


class GapAdjustedPremiumStatus(StrEnum):
    """Typed outcome distinguishing missing data from out-of-domain shares."""

    OK = "ok"
    NOT_SUPPLIED = "not_supplied"
    PREMIUM_UNAVAILABLE = "premium_unavailable"
    SHARE_UNAVAILABLE = "share_unavailable"
    SHARE_OUT_OF_DOMAIN = "share_out_of_domain"


@dataclass(frozen=True, slots=True)
class GapAdjustedPremium:
    """Unadjusted and gap-adjusted volatility and variance risk premia."""

    status: GapAdjustedPremiumStatus
    overnight_share: float | None
    share_source: str
    realized_vol_estimator: str | None
    intraday_realized_vol: float | None
    premium_unadjusted: float | None
    premium_gap_adjusted: float | None
    gap_component: float | None
    variance_premium_unadjusted: float | None
    variance_premium_gap_adjusted: float | None
    reason_code: str

    @property
    def is_ok(self) -> bool:
        return self.status is GapAdjustedPremiumStatus.OK


PREMIUM_NOT_SUPPLIED: Final[GapAdjustedPremium] = GapAdjustedPremium(
    status=GapAdjustedPremiumStatus.NOT_SUPPLIED,
    overnight_share=None,
    share_source=_SHARE_SOURCE_NONE,
    realized_vol_estimator=None,
    intraday_realized_vol=None,
    premium_unadjusted=None,
    premium_gap_adjusted=None,
    gap_component=None,
    variance_premium_unadjusted=None,
    variance_premium_gap_adjusted=None,
    reason_code=_REASON_NOT_SUPPLIED,
)


def _share_source(symbol: str) -> str:
    cleaned = str(symbol or "").strip().upper() or "UNKNOWN"
    return f"symbol:{cleaned}"


def _usable_vol(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) and number > 0.0 else None


def _refusal(
    status: GapAdjustedPremiumStatus,
    *,
    share_source: str,
    realized_vol_estimator: str | None,
    reason_code: str,
    premium_unadjusted: float | None = None,
    variance_premium_unadjusted: float | None = None,
) -> GapAdjustedPremium:
    return GapAdjustedPremium(
        status=status,
        overnight_share=None,
        share_source=share_source,
        realized_vol_estimator=realized_vol_estimator,
        intraday_realized_vol=None,
        premium_unadjusted=premium_unadjusted,
        premium_gap_adjusted=None,
        gap_component=None,
        variance_premium_unadjusted=variance_premium_unadjusted,
        variance_premium_gap_adjusted=None,
        reason_code=reason_code,
    )


def gap_adjusted_premium(
    *,
    symbol: str,
    atm_iv: float | None,
    realized_vol: float | None,
    overnight_share: float | None,
    realized_vol_estimator: str | None,
) -> GapAdjustedPremium:
    """Attribute VRP into diffusive intraday vs. overnight gap variance."""
    source = _share_source(symbol)
    iv_value = _usable_vol(atm_iv)
    rv_value = _usable_vol(realized_vol)
    if iv_value is None or rv_value is None:
        return _refusal(
            GapAdjustedPremiumStatus.PREMIUM_UNAVAILABLE,
            share_source=source,
            realized_vol_estimator=realized_vol_estimator,
            reason_code=_REASON_MISSING_IV if iv_value is None else _REASON_MISSING_RV,
        )

    premium_unadjusted = iv_value - rv_value
    variance_premium_unadjusted = iv_value * iv_value - rv_value * rv_value
    if overnight_share is None:
        return _refusal(
            GapAdjustedPremiumStatus.SHARE_UNAVAILABLE,
            share_source=source,
            realized_vol_estimator=realized_vol_estimator,
            reason_code=_REASON_SHARE_MISSING,
            premium_unadjusted=premium_unadjusted,
            variance_premium_unadjusted=variance_premium_unadjusted,
        )
    share = float(overnight_share)
    if not math.isfinite(share) or not SHARE_MIN <= share <= SHARE_MAX:
        return _refusal(
            GapAdjustedPremiumStatus.SHARE_OUT_OF_DOMAIN,
            share_source=source,
            realized_vol_estimator=realized_vol_estimator,
            reason_code=_REASON_SHARE_OUT_OF_DOMAIN,
            premium_unadjusted=premium_unadjusted,
            variance_premium_unadjusted=variance_premium_unadjusted,
        )

    intraday_variance = (SHARE_MAX - share) * rv_value * rv_value
    intraday_realized_vol = math.sqrt(max(intraday_variance, 0.0))
    premium_gap_adjusted = iv_value - intraday_realized_vol
    variance_premium_gap_adjusted = iv_value * iv_value - intraday_variance
    return GapAdjustedPremium(
        status=GapAdjustedPremiumStatus.OK,
        overnight_share=share,
        share_source=source,
        realized_vol_estimator=realized_vol_estimator,
        intraday_realized_vol=intraday_realized_vol,
        premium_unadjusted=premium_unadjusted,
        premium_gap_adjusted=premium_gap_adjusted,
        gap_component=premium_gap_adjusted - premium_unadjusted,
        variance_premium_unadjusted=variance_premium_unadjusted,
        variance_premium_gap_adjusted=variance_premium_gap_adjusted,
        reason_code=_REASON_OK,
    )


__all__ = [
    "PREMIUM_NOT_SUPPLIED",
    "SHARE_MAX",
    "SHARE_MIN",
    "SHARE_VARIANCE_BASIS",
    "GapAdjustedPremium",
    "GapAdjustedPremiumStatus",
    "gap_adjusted_premium",
]
