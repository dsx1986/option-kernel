"""Aggregate typed per-contract dollar-greek samples into per-underlying VaR exposures.

Uses each underlying's own spot price and implied volatility — never a book-wide
fallback constant. When multiple legs share an underlying, annualized implied
volatility is aggregated by ``|vega$|`` weight (falling back to the unweighted
mean only when every leg carries zero vega dollar).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

from option_kernel.core.var_engine import PortfolioGreekExposure

TRADING_DAYS_PER_YEAR: Final[float] = 252.0
MAX_ANNUAL_VOL_FRACTION: Final[float] = 5.0


class DailyVolSource(StrEnum):
    """Provenance label recording how a symbol's daily volatility was derived."""

    POSITION_IMPLIED_VOLATILITY_VEGA_WEIGHTED = "position_implied_volatility_vega_weighted"
    POSITION_IMPLIED_VOLATILITY_MEAN = "position_implied_volatility_mean"


class ExposureSkipReason(StrEnum):
    """Explicit reason why an underlying emitted no exposure row."""

    MISSING_UNDERLYING_SYMBOL = "missing_underlying_symbol"
    MISSING_DELTA_DOLLARS = "missing_delta_dollars"
    MISSING_SPOT_PRICE = "missing_spot_price"
    MISSING_IMPLIED_VOLATILITY = "missing_implied_volatility"


@dataclass(frozen=True, slots=True)
class PositionGreekSample:
    """Broker-neutral per-contract dollar-greek snapshot for one book leg."""

    symbol: str
    delta_dollar: float | None
    gamma_dollar: float | None = None
    vega_dollar: float | None = None
    spot_price: float | None = None
    annual_vol: float | None = None


@dataclass(frozen=True, slots=True)
class PortfolioGreekExposureBuild:
    """Aggregated exposures paired with per-symbol vol provenance and skip reasons."""

    exposures: tuple[PortfolioGreekExposure, ...]
    daily_vol_sources: Mapping[str, DailyVolSource]
    skip_reasons: Mapping[str, ExposureSkipReason]
    positions_considered: int
    positions_skipped: int


@dataclass(slots=True)
class _SymbolAccumulator:
    delta_dollar: float = 0.0
    gamma_dollar: float = 0.0
    vega_dollar: float = 0.0
    spot_price: float | None = None
    delta_rows: int = 0
    vol_samples: list[tuple[float, float]] = field(default_factory=list[tuple[float, float]])


def _finite(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _valid_annual_vol(value: float | None) -> float | None:
    cleaned = _finite(value)
    if cleaned is None or cleaned <= 0.0 or cleaned > MAX_ANNUAL_VOL_FRACTION:
        return None
    return cleaned


def _resolve_annual_vol(
    accumulator: _SymbolAccumulator,
) -> tuple[float, DailyVolSource] | None:
    samples = accumulator.vol_samples
    if not samples:
        return None
    weight_total = math.fsum(weight for weight, _vol in samples)
    if weight_total > 0.0:
        return (
            math.fsum(weight * vol for weight, vol in samples) / weight_total,
            DailyVolSource.POSITION_IMPLIED_VOLATILITY_VEGA_WEIGHTED,
        )
    return (
        math.fsum(vol for _weight, vol in samples) / float(len(samples)),
        DailyVolSource.POSITION_IMPLIED_VOLATILITY_MEAN,
    )


def aggregate_portfolio_greek_exposures(
    samples: Sequence[PositionGreekSample],
) -> PortfolioGreekExposureBuild:
    """Aggregate per-contract greek samples into sorted per-underlying exposures."""
    accumulators: dict[str, _SymbolAccumulator] = {}
    skip_reasons: dict[str, ExposureSkipReason] = {}
    considered = 0
    skipped = 0
    for sample in samples:
        considered += 1
        symbol = sample.symbol.strip().upper()
        if not symbol:
            skipped += 1
            skip_reasons.setdefault("", ExposureSkipReason.MISSING_UNDERLYING_SYMBOL)
            continue
        accumulator = accumulators.setdefault(symbol, _SymbolAccumulator())
        delta_dollar = _finite(sample.delta_dollar)
        if delta_dollar is None:
            skipped += 1
            continue
        accumulator.delta_dollar += delta_dollar
        accumulator.delta_rows += 1

        gamma_dollar = _finite(sample.gamma_dollar)
        if gamma_dollar is not None:
            accumulator.gamma_dollar += gamma_dollar
        vega_dollar = _finite(sample.vega_dollar)
        if vega_dollar is not None:
            accumulator.vega_dollar += vega_dollar

        spot = _finite(sample.spot_price)
        if spot is not None and spot > 0.0:
            accumulator.spot_price = spot

        annual_vol = _valid_annual_vol(sample.annual_vol)
        if annual_vol is not None:
            weight = abs(vega_dollar) if vega_dollar is not None else 0.0
            accumulator.vol_samples.append((weight, annual_vol))

    exposures: list[PortfolioGreekExposure] = []
    daily_vol_sources: dict[str, DailyVolSource] = {}
    for symbol, accumulator in sorted(accumulators.items()):
        if accumulator.delta_rows == 0:
            skip_reasons[symbol] = ExposureSkipReason.MISSING_DELTA_DOLLARS
            continue
        if accumulator.spot_price is None:
            skip_reasons[symbol] = ExposureSkipReason.MISSING_SPOT_PRICE
            continue
        resolved_vol = _resolve_annual_vol(accumulator)
        if resolved_vol is None:
            skip_reasons[symbol] = ExposureSkipReason.MISSING_IMPLIED_VOLATILITY
            continue
        annual_vol, vol_source = resolved_vol
        daily_vol_sources[symbol] = vol_source
        exposures.append(
            PortfolioGreekExposure(
                symbol=symbol,
                delta_dollar=accumulator.delta_dollar,
                gamma_dollar=accumulator.gamma_dollar,
                spot_price=accumulator.spot_price,
                daily_vol=annual_vol / math.sqrt(TRADING_DAYS_PER_YEAR),
                vega_dollar=accumulator.vega_dollar,
            )
        )
    return PortfolioGreekExposureBuild(
        exposures=tuple(exposures),
        daily_vol_sources=daily_vol_sources,
        skip_reasons=skip_reasons,
        positions_considered=considered,
        positions_skipped=skipped,
    )


__all__ = [
    "MAX_ANNUAL_VOL_FRACTION",
    "TRADING_DAYS_PER_YEAR",
    "DailyVolSource",
    "ExposureSkipReason",
    "PortfolioGreekExposureBuild",
    "PositionGreekSample",
    "aggregate_portfolio_greek_exposures",
]
