"""Stationary-bootstrap historical VaR / CVaR via delta-gamma revaluation.

Resamples whole date rows from an aligned daily log-return panel using Politis
& Romano's stationary bootstrap to preserve both cross-sectional co-movement and
serial dependence. Log returns are aggregated across multi-session horizons and
converted once via ``math.expm1`` before applying the delta-gamma PnL expansion:

    PnL(t) = sum_i [ delta$_i * r_i(t) + 0.5 * gamma$_i * r_i(t)^2 ]
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Protocol

from option_kernel.core.bootstrap import (
    DEFAULT_RESAMPLES,
    default_block_size,
    stationary_bootstrap_indices,
)
from option_kernel.core.returns import ReturnsStatus, align_log_returns
from option_kernel.core.statistics import quantile, sample_mean

MIN_BOOTSTRAP_OBSERVATIONS: Final[int] = 60
DEFAULT_BOOTSTRAP_SEED: Final[int] = 0
_INTERVAL_LOW: Final[float] = 0.05
_INTERVAL_HIGH: Final[float] = 0.95
_MAX_ABS_LOG_RETURN: Final[float] = 5.0


class BootstrapVarStatus(StrEnum):
    """Typed outcome — thin, ragged, or uncovered panels never raise."""

    OK = "ok"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    UNCOVERED_EXPOSURE = "uncovered_exposure"
    NO_EXPOSURES = "no_exposures"
    INVALID_RESAMPLES = "invalid_resamples"
    INVALID_HORIZON = "invalid_horizon"
    INVALID_CONFIDENCE = "invalid_confidence"
    DEGENERATE_PANEL = "degenerate_panel"


class GreekLeg(Protocol):
    """Minimal per-symbol greek interface required for delta-gamma revaluation."""

    @property
    def symbol(self) -> str: ...

    @property
    def delta_dollar(self) -> float: ...

    @property
    def gamma_dollar(self) -> float: ...


@dataclass(frozen=True, slots=True)
class ReturnPanel:
    """Aligned daily log returns stored row-major by whole session dates."""

    symbols: tuple[str, ...]
    dates: tuple[str, ...]
    rows: tuple[tuple[float, ...], ...]

    @property
    def n_observations(self) -> int:
        return len(self.rows)

    def column_index(self, symbol: str) -> int | None:
        try:
            return self.symbols.index(symbol.strip().upper())
        except ValueError:
            return None


EMPTY_RETURN_PANEL: Final[ReturnPanel] = ReturnPanel(symbols=(), dates=(), rows=())


@dataclass(frozen=True, slots=True)
class BootstrapVarResult:
    """Resampled tail estimates with a 90% sampling-uncertainty band."""

    status: BootstrapVarStatus
    reason_code: str
    var_at_level: Mapping[float, float]
    cvar_at_level: Mapping[float, float]
    var_interval_at_level: Mapping[float, tuple[float, float]]
    historical_var_at_level: Mapping[float, float]
    mean_pnl: float
    stddev_pnl: float
    n_observations: int
    n_resamples: int
    block_size: float | None
    symbols_covered: tuple[str, ...]
    symbols_missing: tuple[str, ...]

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "reason_code": self.reason_code,
            "var_at_level": {f"{k:g}": v for k, v in self.var_at_level.items()},
            "cvar_at_level": {f"{k:g}": v for k, v in self.cvar_at_level.items()},
            "var_interval_at_level": {
                f"{k:g}": [low, high] for k, (low, high) in self.var_interval_at_level.items()
            },
            "historical_var_at_level": {
                f"{k:g}": v for k, v in self.historical_var_at_level.items()
            },
            "mean_pnl": self.mean_pnl,
            "stddev_pnl": self.stddev_pnl,
            "n_observations": int(self.n_observations),
            "n_resamples": int(self.n_resamples),
            "block_size": self.block_size,
            "symbols_covered": list(self.symbols_covered),
            "symbols_missing": list(self.symbols_missing),
        }


def return_panel_from_prices(
    prices: Mapping[str, Mapping[str, float]],
    *,
    until_exclusive: str,
    min_observations: int = MIN_BOOTSTRAP_OBSERVATIONS,
) -> ReturnPanel:
    """Build a point-in-time aligned ``ReturnPanel`` strictly before ``until_exclusive``."""
    aligned = align_log_returns(
        {
            symbol: {day: close for day, close in series.items() if day < until_exclusive}
            for symbol, series in prices.items()
        },
        min_observations=min_observations,
    )
    if aligned.status is not ReturnsStatus.OK:
        return EMPTY_RETURN_PANEL
    return ReturnPanel(
        symbols=aligned.symbols,
        dates=aligned.dates,
        rows=tuple(zip(*aligned.columns, strict=True)) if aligned.columns else (),
    )


def _failed(
    status: BootstrapVarStatus,
    *,
    n_observations: int = 0,
    n_resamples: int = 0,
    block_size: float | None = None,
    symbols_covered: tuple[str, ...] = (),
    symbols_missing: tuple[str, ...] = (),
) -> BootstrapVarResult:
    return BootstrapVarResult(
        status=status,
        reason_code=str(status),
        var_at_level={},
        cvar_at_level={},
        var_interval_at_level={},
        historical_var_at_level={},
        mean_pnl=0.0,
        stddev_pnl=0.0,
        n_observations=n_observations,
        n_resamples=n_resamples,
        block_size=block_size,
        symbols_covered=symbols_covered,
        symbols_missing=symbols_missing,
    )


@dataclass(frozen=True, slots=True)
class _Book:
    columns: tuple[int, ...]
    deltas: tuple[float, ...]
    gammas: tuple[float, ...]
    covered: tuple[str, ...]
    missing: tuple[str, ...]


def _resolve_book(legs: Sequence[GreekLeg], panel: ReturnPanel) -> _Book:
    order: list[str] = []
    delta: dict[str, float] = {}
    gamma: dict[str, float] = {}
    for leg in legs:
        symbol = str(leg.symbol).strip().upper()
        if not symbol:
            continue
        delta_dollar = float(leg.delta_dollar)
        gamma_dollar = float(leg.gamma_dollar)
        if not (math.isfinite(delta_dollar) and math.isfinite(gamma_dollar)):
            continue
        if delta_dollar == 0.0 and gamma_dollar == 0.0:
            continue
        if symbol not in delta:
            order.append(symbol)
            delta[symbol] = 0.0
            gamma[symbol] = 0.0
        delta[symbol] += delta_dollar
        gamma[symbol] += gamma_dollar
    columns: list[int] = []
    covered: list[str] = []
    missing: list[str] = []
    for symbol in order:
        index = panel.column_index(symbol)
        if index is None:
            missing.append(symbol)
            continue
        columns.append(index)
        covered.append(symbol)
    return _Book(
        columns=tuple(columns),
        deltas=tuple(delta[name] for name in covered),
        gammas=tuple(gamma[name] for name in covered),
        covered=tuple(covered),
        missing=tuple(missing),
    )


def _panel_is_sane(panel: ReturnPanel) -> bool:
    width = len(panel.symbols)
    return all(
        len(row) == width
        and all(math.isfinite(value) and abs(value) <= _MAX_ABS_LOG_RETURN for value in row)
        for row in panel.rows
    )


def _row_pnl_series(panel: ReturnPanel, book: _Book) -> tuple[float, ...]:
    values: list[float] = []
    for row in panel.rows:
        total = 0.0
        for position, column in enumerate(book.columns):
            simple = math.expm1(row[column])
            total += book.deltas[position] * simple + (
                0.5 * book.gammas[position] * simple * simple
            )
        values.append(total)
    return tuple(values)


def _horizon_pnl_series(
    panel: ReturnPanel,
    book: _Book,
    indices: Sequence[int],
    horizon: int,
) -> list[float]:
    path: list[float] = []
    for start in range(0, len(indices) - horizon + 1, horizon):
        window = indices[start : start + horizon]
        total = 0.0
        for position, column in enumerate(book.columns):
            aggregated = math.fsum(panel.rows[index][column] for index in window)
            simple = math.expm1(aggregated)
            total += book.deltas[position] * simple + (
                0.5 * book.gammas[position] * simple * simple
            )
        path.append(total)
    return path


def _tail(ordered: Sequence[float], alpha: float) -> tuple[float, float]:
    cut = quantile(tuple(ordered), 1.0 - alpha)
    tail_values = [value for value in ordered if value <= cut]
    expected = sample_mean(tail_values) if tail_values else cut
    var_value = max(-cut, 0.0)
    return var_value, max(-expected, 0.0, var_value)


def _validate(
    *,
    confidence_levels: Sequence[float],
    horizon_days: float,
    resamples: int,
) -> BootstrapVarStatus | None:
    if not confidence_levels or any(
        not math.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0 for alpha in confidence_levels
    ):
        return BootstrapVarStatus.INVALID_CONFIDENCE
    if (
        not math.isfinite(horizon_days)
        or horizon_days < 1.0
        or not float(horizon_days).is_integer()
    ):
        return BootstrapVarStatus.INVALID_HORIZON
    if resamples < 1:
        return BootstrapVarStatus.INVALID_RESAMPLES
    return None


def _observed_path(
    panel: ReturnPanel,
    book: _Book,
    horizon: int,
    row_pnl: tuple[float, ...],
) -> list[float]:
    if horizon == 1:
        return list(row_pnl)
    return _horizon_pnl_series(panel, book, range(panel.n_observations), horizon)


def _resampled_path(
    panel: ReturnPanel,
    book: _Book,
    horizon: int,
    row_pnl: tuple[float, ...],
    indices: Sequence[int],
) -> list[float]:
    if horizon == 1:
        return [row_pnl[index] for index in indices]
    return _horizon_pnl_series(panel, book, indices, horizon)


def _assemble(
    *,
    panel: ReturnPanel,
    book: _Book,
    confidence_levels: tuple[float, ...],
    horizon: int,
    resamples: int,
    block_size: float,
    seed: int,
) -> BootstrapVarResult:
    row_pnl = _row_pnl_series(panel, book)
    observed = _observed_path(panel, book, horizon, row_pnl)
    if not observed or any(not math.isfinite(value) for value in observed):
        return _failed(
            BootstrapVarStatus.DEGENERATE_PANEL,
            n_observations=panel.n_observations,
            symbols_covered=book.covered,
        )
    observed_sorted = sorted(observed)
    rng = random.Random(seed)
    draws: dict[float, list[float]] = {alpha: [] for alpha in confidence_levels}
    cvar_draws: dict[float, list[float]] = {alpha: [] for alpha in confidence_levels}
    for _ in range(resamples):
        indices = stationary_bootstrap_indices(panel.n_observations, block_size=block_size, rng=rng)
        path = sorted(_resampled_path(panel, book, horizon, row_pnl, indices))
        for alpha in confidence_levels:
            var_value, cvar_value = _tail(path, alpha)
            draws[alpha].append(var_value)
            cvar_draws[alpha].append(cvar_value)
    mean_pnl = sample_mean(observed)
    variance = sample_mean([(value - mean_pnl) ** 2 for value in observed])
    return BootstrapVarResult(
        status=BootstrapVarStatus.OK,
        reason_code=str(BootstrapVarStatus.OK),
        var_at_level={alpha: quantile(sorted(draws[alpha]), 0.5) for alpha in confidence_levels},
        cvar_at_level={
            alpha: quantile(sorted(cvar_draws[alpha]), 0.5) for alpha in confidence_levels
        },
        var_interval_at_level={
            alpha: (
                quantile(sorted(draws[alpha]), _INTERVAL_LOW),
                quantile(sorted(draws[alpha]), _INTERVAL_HIGH),
            )
            for alpha in confidence_levels
        },
        historical_var_at_level={
            alpha: _tail(observed_sorted, alpha)[0] for alpha in confidence_levels
        },
        mean_pnl=mean_pnl,
        stddev_pnl=math.sqrt(max(variance, 0.0)),
        n_observations=panel.n_observations,
        n_resamples=resamples,
        block_size=block_size,
        symbols_covered=book.covered,
        symbols_missing=book.missing,
    )


def bootstrap_portfolio_var(
    *,
    legs: Sequence[GreekLeg],
    panel: ReturnPanel,
    confidence_levels: Sequence[float],
    horizon_days: float = 1.0,
    resamples: int = DEFAULT_RESAMPLES,
    block_size: float | None = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    min_observations: int = MIN_BOOTSTRAP_OBSERVATIONS,
) -> BootstrapVarResult:
    """Compute stationary-bootstrap VaR / CVaR of ``legs`` revalued on ``panel``."""
    fault = _validate(
        confidence_levels=confidence_levels,
        horizon_days=horizon_days,
        resamples=resamples,
    )
    if fault is not None:
        return _failed(fault, n_observations=panel.n_observations)
    if not _panel_is_sane(panel):
        return _failed(BootstrapVarStatus.DEGENERATE_PANEL, n_observations=panel.n_observations)
    horizon = int(horizon_days)
    floor = max(int(min_observations), horizon)
    if panel.n_observations < floor:
        return _failed(
            BootstrapVarStatus.INSUFFICIENT_OBSERVATIONS,
            n_observations=panel.n_observations,
        )
    book = _resolve_book(legs, panel)
    if book.missing:
        return _failed(
            BootstrapVarStatus.UNCOVERED_EXPOSURE,
            n_observations=panel.n_observations,
            symbols_covered=book.covered,
            symbols_missing=book.missing,
        )
    if not book.covered:
        return _failed(BootstrapVarStatus.NO_EXPOSURES, n_observations=panel.n_observations)
    resolved_block = (
        default_block_size(panel.n_observations) if block_size is None else float(block_size)
    )
    if not math.isfinite(resolved_block) or resolved_block <= 0.0:
        return _failed(
            BootstrapVarStatus.DEGENERATE_PANEL,
            n_observations=panel.n_observations,
            symbols_covered=book.covered,
        )
    return _assemble(
        panel=panel,
        book=book,
        confidence_levels=tuple(confidence_levels),
        horizon=horizon,
        resamples=int(resamples),
        block_size=resolved_block,
        seed=seed,
    )


ResolvedBook = _Book
panel_is_sane = _panel_is_sane
resolve_book = _resolve_book
row_pnl_series = _row_pnl_series
empirical_var_cvar = _tail

__all__ = [
    "DEFAULT_BOOTSTRAP_SEED",
    "EMPTY_RETURN_PANEL",
    "MIN_BOOTSTRAP_OBSERVATIONS",
    "BootstrapVarResult",
    "BootstrapVarStatus",
    "GreekLeg",
    "ResolvedBook",
    "ReturnPanel",
    "bootstrap_portfolio_var",
    "empirical_var_cvar",
    "panel_is_sane",
    "resolve_book",
    "return_panel_from_prices",
    "row_pnl_series",
]
