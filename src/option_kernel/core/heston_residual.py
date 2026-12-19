"""Pure-Python Heston vs. SVI vs. Market implied-volatility residual aggregator.

Groups observed surface quotes into ``(symbol, expiry_label)`` buckets, computes
Heston-implied vols via ``compute_heston_implied_vol``, and reports mean and
worst absolute basis-point residuals plus grand sample-weighted averages.
Retains skipped-only buckets so coverage gaps remain visible. Never raises.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.heston import (
    HestonParameters,
    HestonPricingConfig,
    HestonPricingStatus,
    compute_heston_implied_vol,
)

REASON_OK: Final[str] = "ok"
REASON_EMPTY_POINTS: Final[str] = "empty_points"
REASON_INVALID_PARAMETERS: Final[str] = "invalid_parameters"
REASON_ALL_SKIPPED: Final[str] = "all_skipped"

_BPS_SCALE: Final[float] = 10_000.0
_OPTION_TYPE_CALL: Final[str] = "call"
_OPTION_TYPE_PUT: Final[str] = "put"
_UNKNOWN_SYMBOL: Final[str] = "unknown"
_UNKNOWN_EXPIRY: Final[str] = "unknown"


class HestonResidualStatus(StrEnum):
    """Typed outcome enum for residual aggregation."""

    OK = "ok"
    EMPTY_POINTS = "empty_points"
    INVALID_PARAMETERS = "invalid_parameters"
    ALL_SKIPPED = "all_skipped"


@dataclass(frozen=True, slots=True)
class ResidualPoint:
    """Observed market quote and SVI fit at one strike/tenor."""

    symbol: str
    expiry_label: str
    strike: float
    time_to_expiry: float
    option_type: str
    market_implied_vol: float
    svi_implied_vol: float


@dataclass(frozen=True, slots=True)
class ResidualBucket:
    """Aggregated basis-point residuals for one ``(symbol, expiry_label)`` bucket."""

    symbol: str
    expiry_label: str
    sample_count: int
    skipped_count: int
    heston_vs_market_mean_bps: float
    heston_vs_svi_mean_bps: float
    svi_vs_market_mean_bps: float
    worst_heston_vs_market_bps: float
    worst_heston_vs_svi_bps: float


@dataclass(frozen=True, slots=True)
class HestonResidualSummary:
    """Grand totals across all buckets plus per-bucket breakdown."""

    status: HestonResidualStatus
    reason_code: str
    buckets: tuple[ResidualBucket, ...]
    total_samples: int
    total_skipped: int
    grand_heston_vs_market_mean_bps: float
    grand_heston_vs_svi_mean_bps: float
    grand_svi_vs_market_mean_bps: float


@dataclass(frozen=True, slots=True)
class HestonResidualConfig:
    """Pricing inputs shared across all points in one residual batch."""

    spot: float
    risk_free_rate: float
    dividend_yield: float
    params: HestonParameters
    pricing_config: HestonPricingConfig | None = None


def _empty_summary(
    status: HestonResidualStatus,
    reason: str,
    *,
    total_skipped: int = 0,
    buckets: tuple[ResidualBucket, ...] = (),
) -> HestonResidualSummary:
    return HestonResidualSummary(
        status=status,
        reason_code=reason,
        buckets=buckets,
        total_samples=0,
        total_skipped=total_skipped,
        grand_heston_vs_market_mean_bps=float("nan"),
        grand_heston_vs_svi_mean_bps=float("nan"),
        grand_svi_vs_market_mean_bps=float("nan"),
    )


def _make_empty_bucket(*, symbol: str, expiry: str, skipped: int) -> ResidualBucket:
    return ResidualBucket(
        symbol=symbol,
        expiry_label=expiry,
        sample_count=0,
        skipped_count=skipped,
        heston_vs_market_mean_bps=float("nan"),
        heston_vs_svi_mean_bps=float("nan"),
        svi_vs_market_mean_bps=float("nan"),
        worst_heston_vs_market_bps=float("nan"),
        worst_heston_vs_svi_bps=float("nan"),
    )


def _is_config_valid(config: HestonResidualConfig) -> bool:
    if not all(
        math.isfinite(v) for v in (config.spot, config.risk_free_rate, config.dividend_yield)
    ):
        return False
    if config.spot <= 0.0:
        return False
    p = config.params
    if not all(math.isfinite(v) for v in (p.kappa, p.theta, p.sigma_v, p.rho, p.v_0)):
        return False
    return (
        p.kappa > 0.0 and p.theta > 0.0 and p.sigma_v > 0.0 and p.v_0 > 0.0 and -1.0 <= p.rho <= 1.0
    )


def _is_point_priceable(point: ResidualPoint) -> bool:
    if point.option_type not in (_OPTION_TYPE_CALL, _OPTION_TYPE_PUT):
        return False
    vals = (point.strike, point.time_to_expiry, point.market_implied_vol, point.svi_implied_vol)
    return all(math.isfinite(v) and v > 0.0 for v in vals)


def _compute_point_heston_iv(
    point: ResidualPoint,
    config: HestonResidualConfig,
) -> float | None:
    result = compute_heston_implied_vol(
        spot=config.spot,
        strike=point.strike,
        time_to_expiry=point.time_to_expiry,
        risk_free_rate=config.risk_free_rate,
        dividend_yield=config.dividend_yield,
        params=config.params,
        option_type=point.option_type,
        config=config.pricing_config,
    )
    if result.status is not HestonPricingStatus.OK:
        return None
    iv = result.implied_vol
    return iv if math.isfinite(iv) and iv > 0.0 else None


def aggregate_heston_residual(
    points: Sequence[ResidualPoint],
    config: HestonResidualConfig,
) -> HestonResidualSummary:
    """Aggregate Heston vs. SVI vs. market IV residuals per ``(symbol, expiry_label)``."""
    if not _is_config_valid(config):
        return _empty_summary(HestonResidualStatus.INVALID_PARAMETERS, REASON_INVALID_PARAMETERS)
    if not points:
        return _empty_summary(HestonResidualStatus.EMPTY_POINTS, REASON_EMPTY_POINTS)

    buckets_raw: dict[tuple[str, str], list[tuple[float, float, float]]] = defaultdict(list)
    skipped_per_bucket: dict[tuple[str, str], int] = defaultdict(int)
    for point in points:
        key = (
            point.symbol.strip() or _UNKNOWN_SYMBOL,
            point.expiry_label.strip() or _UNKNOWN_EXPIRY,
        )
        if not _is_point_priceable(point):
            skipped_per_bucket[key] += 1
            continue
        heston_iv = _compute_point_heston_iv(point, config)
        if heston_iv is None:
            skipped_per_bucket[key] += 1
            continue
        buckets_raw[key].append((heston_iv, point.svi_implied_vol, point.market_implied_vol))

    all_keys = sorted(set(buckets_raw.keys()) | set(skipped_per_bucket.keys()))
    if not buckets_raw:
        return _empty_summary(
            HestonResidualStatus.ALL_SKIPPED,
            REASON_ALL_SKIPPED,
            total_skipped=sum(skipped_per_bucket.values()),
            buckets=tuple(
                _make_empty_bucket(symbol=k[0], expiry=k[1], skipped=skipped_per_bucket[k])
                for k in all_keys
            ),
        )

    bucket_list: list[ResidualBucket] = []
    grand_h_vs_m_sum = 0.0
    grand_h_vs_s_sum = 0.0
    grand_s_vs_m_sum = 0.0
    grand_sample_count = 0
    grand_skipped = 0
    for symbol, expiry in all_keys:
        samples = buckets_raw.get((symbol, expiry), [])
        skipped = skipped_per_bucket.get((symbol, expiry), 0)
        grand_skipped += skipped
        if not samples:
            bucket_list.append(_make_empty_bucket(symbol=symbol, expiry=expiry, skipped=skipped))
            continue
        h_vs_m = [abs(h - m) * _BPS_SCALE for h, _, m in samples]
        h_vs_s = [abs(h - s) * _BPS_SCALE for h, s, _ in samples]
        s_vs_m = [abs(s - m) * _BPS_SCALE for _, s, m in samples]
        bucket_list.append(
            ResidualBucket(
                symbol=symbol,
                expiry_label=expiry,
                sample_count=len(samples),
                skipped_count=skipped,
                heston_vs_market_mean_bps=sum(h_vs_m) / len(h_vs_m),
                heston_vs_svi_mean_bps=sum(h_vs_s) / len(h_vs_s),
                svi_vs_market_mean_bps=sum(s_vs_m) / len(s_vs_m),
                worst_heston_vs_market_bps=max(h_vs_m),
                worst_heston_vs_svi_bps=max(h_vs_s),
            )
        )
        grand_h_vs_m_sum += sum(h_vs_m)
        grand_h_vs_s_sum += sum(h_vs_s)
        grand_s_vs_m_sum += sum(s_vs_m)
        grand_sample_count += len(samples)

    return HestonResidualSummary(
        status=HestonResidualStatus.OK,
        reason_code=REASON_OK,
        buckets=tuple(bucket_list),
        total_samples=grand_sample_count,
        total_skipped=grand_skipped,
        grand_heston_vs_market_mean_bps=grand_h_vs_m_sum / grand_sample_count,
        grand_heston_vs_svi_mean_bps=grand_h_vs_s_sum / grand_sample_count,
        grand_svi_vs_market_mean_bps=grand_s_vs_m_sum / grand_sample_count,
    )


__all__ = [
    "REASON_ALL_SKIPPED",
    "REASON_EMPTY_POINTS",
    "REASON_INVALID_PARAMETERS",
    "REASON_OK",
    "HestonResidualConfig",
    "HestonResidualStatus",
    "HestonResidualSummary",
    "ResidualBucket",
    "ResidualPoint",
    "aggregate_heston_residual",
]
