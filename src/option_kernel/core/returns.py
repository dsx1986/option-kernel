"""Aligned multi-asset log-return series with explicit calendar-coverage reporting.

Downstream correlation, bootstrap, and risk estimators require every asset series
to sit on the intersection of input calendars. Reporting ``coverage`` and
``dropped_dates`` makes ragged histories visible instead of silently shrinking
the sample window.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum


class ReturnsStatus(StrEnum):
    """Typed outcome — ragged, empty, or invalid inputs never raise."""

    OK = "ok"
    NO_SYMBOLS = "no_symbols"
    NO_COMMON_DATES = "no_common_dates"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    NON_POSITIVE_PRICE = "non_positive_price"


@dataclass(frozen=True, slots=True)
class AlignedReturns:
    """Log returns for multiple symbols over one common sorted calendar.

    ``columns`` is parallel to ``symbols`` and every column has identical length
    ``len(dates)``. ``coverage`` is the share of the union calendar retained by
    the intersection.
    """

    status: ReturnsStatus
    symbols: tuple[str, ...]
    columns: tuple[tuple[float, ...], ...]
    dates: tuple[str, ...]
    coverage: float
    dropped_dates: int

    @property
    def n_observations(self) -> int:
        return len(self.dates)

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "symbols": list(self.symbols),
            "n_observations": int(self.n_observations),
            "n_symbols": int(self.n_symbols),
            "coverage": float(self.coverage),
            "dropped_dates": int(self.dropped_dates),
            "first_date": self.dates[0] if self.dates else "",
            "last_date": self.dates[-1] if self.dates else "",
        }


def _empty(status: ReturnsStatus, symbols: Sequence[str]) -> AlignedReturns:
    return AlignedReturns(
        status=status,
        symbols=tuple(symbols),
        columns=(),
        dates=(),
        coverage=0.0,
        dropped_dates=0,
    )


def align_log_returns(
    prices: Mapping[str, Mapping[str, float]],
    *,
    min_observations: int,
) -> AlignedReturns:
    """Build aligned log-return columns from per-symbol ``date -> close`` maps.

    ``min_observations`` is intentionally required (no hidden default), because
    sufficient sample depth depends on the dimension and horizon of downstream
    estimators.
    """
    symbols = tuple(prices)
    if not symbols:
        return _empty(ReturnsStatus.NO_SYMBOLS, symbols)

    union: set[str] = set()
    common: set[str] | None = None
    for series in prices.values():
        keys = set(series)
        union.update(keys)
        common = keys if common is None else (common & keys)
    ordered = sorted(common or ())
    if len(ordered) < 2:
        return _empty(ReturnsStatus.NO_COMMON_DATES, symbols)

    for symbol in symbols:
        series = prices[symbol]
        if any(float(series[date]) <= 0.0 for date in ordered):
            return _empty(ReturnsStatus.NON_POSITIVE_PRICE, symbols)

    columns: list[tuple[float, ...]] = []
    for symbol in symbols:
        series = prices[symbol]
        columns.append(
            tuple(
                math.log(float(series[ordered[i]]) / float(series[ordered[i - 1]]))
                for i in range(1, len(ordered))
            )
        )

    return_dates = tuple(ordered[1:])
    coverage = len(ordered) / len(union) if union else 0.0
    dropped = len(union) - len(ordered)
    status = (
        ReturnsStatus.INSUFFICIENT_OBSERVATIONS
        if len(return_dates) < min_observations
        else ReturnsStatus.OK
    )
    return AlignedReturns(
        status=status,
        symbols=symbols,
        columns=tuple(columns),
        dates=return_dates,
        coverage=coverage,
        dropped_dates=dropped,
    )


__all__ = ["AlignedReturns", "ReturnsStatus", "align_log_returns"]
