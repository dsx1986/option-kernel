"""Point-in-time volatility-regime-conditional VaR, CVaR & coverage decomposition.

Splits a book's realised delta-gamma PnL path into ``calm`` / ``normal`` /
``stressed`` volatility terciles using strictly prior trailing volatility and
expanding cut points (zero hindsight leakage). Reuses ``core.var_bootstrap``,
``core.statistics``, and ``core.tail_validation.coverage_report`` directly.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from typing import Final, Protocol

from option_kernel.core.statistics import (
    normal_ppf,
    quantile,
    sample_mean,
    sample_variance_ddof,
)
from option_kernel.core.tail_validation import (
    MIN_COVERAGE_OBSERVATIONS,
    CoverageReport,
    coverage_report,
)
from option_kernel.core.var_bootstrap import (
    GreekLeg,
    ResolvedBook,
    ReturnPanel,
    empirical_var_cvar,
    panel_is_sane,
    resolve_book,
    return_panel_from_prices,
    row_pnl_series,
)


def _opt_float(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


class VolRegime(StrEnum):
    """Volatility regime tercile ordered low to high."""

    CALM = "calm"
    NORMAL = "normal"
    STRESSED = "stressed"


REGIME_ORDER: Final[tuple[VolRegime, ...]] = (
    VolRegime.CALM,
    VolRegime.NORMAL,
    VolRegime.STRESSED,
)


class RegimeTailStatus(StrEnum):
    """Typed outcome — thin, ragged, or uncovered panels never raise."""

    OK = "ok"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    NO_EXPOSURES = "no_exposures"
    UNCOVERED_EXPOSURE = "uncovered_exposure"
    DEGENERATE_PANEL = "degenerate_panel"
    INVALID_CONFIDENCE = "invalid_confidence"
    INVALID_POLICY = "invalid_policy"
    SOURCE_UNAVAILABLE = "source_unavailable"


MIN_TRAILING_WINDOW: Final[int] = 5
DEFAULT_TRAILING_WINDOW: Final[int] = 21
DEFAULT_LABEL_BURN_IN: Final[int] = 120
_LOWER_TERCILE: Final[float] = 1.0 / 3.0
_UPPER_TERCILE: Final[float] = 2.0 / 3.0
PROVENANCE_DEFAULT: Final[str] = "default"
PROVENANCE_SYMBOL_PREFIX: Final[str] = "symbol:"
TAIL_UNIT_USD: Final[str] = "usd"
POOLED_LABEL: Final[str] = "pooled"


@dataclass(frozen=True, slots=True)
class RegimeTailPolicy:
    """Per-symbol trailing volatility window policy with explicit provenance."""

    default_trailing_window: int = DEFAULT_TRAILING_WINDOW
    trailing_window_by_symbol: Mapping[str, int] = field(default_factory=dict[str, int])
    label_burn_in: int = DEFAULT_LABEL_BURN_IN
    min_observations: int = MIN_COVERAGE_OBSERVATIONS

    def resolve_trailing_window(self, symbol: str) -> tuple[int, str]:
        key = str(symbol or "").strip().upper()
        if not key:
            return self.default_trailing_window, PROVENANCE_DEFAULT
        override = self.trailing_window_by_symbol.get(key)
        if override is None:
            return self.default_trailing_window, PROVENANCE_DEFAULT
        window = int(override)
        if window < MIN_TRAILING_WINDOW:
            return self.default_trailing_window, PROVENANCE_DEFAULT
        return window, f"{PROVENANCE_SYMBOL_PREFIX}{key}"

    def is_valid(self) -> bool:
        return (
            self.default_trailing_window >= MIN_TRAILING_WINDOW
            and self.label_burn_in >= 1
            and self.min_observations >= 2
        )


DEFAULT_REGIME_TAIL_POLICY: Final[RegimeTailPolicy] = RegimeTailPolicy()


@dataclass(frozen=True, slots=True)
class RegimeTailReading:
    """Realised USD tail and VaR coverage inside one regime (or pooled blend)."""

    regime: VolRegime
    status: RegimeTailStatus
    n_observations: int
    var_dollars: float | None
    cvar_dollars: float | None
    cvar_var_ratio: float | None
    mean_forecast_dollars: float | None
    coverage: CoverageReport | None
    is_pooled: bool = False

    @property
    def is_ok(self) -> bool:
        return self.status is RegimeTailStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "regime": POOLED_LABEL if self.is_pooled else str(self.regime),
            "status": str(self.status),
            "unit": TAIL_UNIT_USD,
            "n_observations": int(self.n_observations),
            "var_dollars": _opt_float(self.var_dollars),
            "cvar_dollars": _opt_float(self.cvar_dollars),
            "cvar_var_ratio": _opt_float(self.cvar_var_ratio),
            "mean_forecast_dollars": _opt_float(self.mean_forecast_dollars),
            "coverage": None if self.coverage is None else self.coverage.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class RegimeConditionalTailResult:
    """Calm, normal, and stressed tail readings alongside the pooled blend."""

    status: RegimeTailStatus
    reason_code: str
    confidence_level: float
    trailing_window: int
    trailing_window_provenance: str
    trailing_window_symbol: str
    label_burn_in: int
    min_observations: int
    n_sessions: int
    n_labelled: int
    first_labelled_date: str
    last_labelled_date: str
    symbols_covered: tuple[str, ...]
    symbols_missing: tuple[str, ...]
    readings: Mapping[VolRegime, RegimeTailReading]
    pooled: RegimeTailReading | None
    stressed_over_calm_cvar_ratio: float | None

    @property
    def is_ok(self) -> bool:
        return self.status is RegimeTailStatus.OK

    @property
    def unknown_regimes(self) -> tuple[VolRegime, ...]:
        return tuple(
            regime
            for regime in REGIME_ORDER
            if regime not in self.readings or not self.readings[regime].is_ok
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "reason_code": self.reason_code,
            "unit": TAIL_UNIT_USD,
            "confidence_level": float(self.confidence_level),
            "trailing_window": int(self.trailing_window),
            "trailing_window_provenance": self.trailing_window_provenance,
            "trailing_window_symbol": self.trailing_window_symbol,
            "label_burn_in": int(self.label_burn_in),
            "min_observations": int(self.min_observations),
            "n_sessions": int(self.n_sessions),
            "n_labelled": int(self.n_labelled),
            "first_labelled_date": self.first_labelled_date,
            "last_labelled_date": self.last_labelled_date,
            "symbols_covered": list(self.symbols_covered),
            "symbols_missing": list(self.symbols_missing),
            "regimes": [
                self.readings[regime].to_payload()
                for regime in REGIME_ORDER
                if regime in self.readings
            ],
            "pooled": None if self.pooled is None else self.pooled.to_payload(),
            "stressed_over_calm_cvar_ratio": _opt_float(self.stressed_over_calm_cvar_ratio),
            "unknown_regimes": [str(regime) for regime in self.unknown_regimes],
        }


class DatedCloseBar(Protocol):
    """Minimal bar protocol providing session date and closing price."""

    @property
    def bar_date(self) -> date | None: ...

    @property
    def close(self) -> float | None: ...


class DailyBarsPanelSource(Protocol):
    """Structural source protocol decoupling return-panel loading from I/O adapters."""

    def list_daily_bars(
        self,
        *,
        symbol: str,
        since: date,
        until: date,
    ) -> Sequence[object]: ...


def _empty_reading(
    regime: VolRegime,
    status: RegimeTailStatus,
    n_observations: int,
    *,
    is_pooled: bool = False,
) -> RegimeTailReading:
    return RegimeTailReading(
        regime=regime,
        status=status,
        is_pooled=is_pooled,
        n_observations=n_observations,
        var_dollars=None,
        cvar_dollars=None,
        cvar_var_ratio=None,
        mean_forecast_dollars=None,
        coverage=None,
    )


def _failed(
    status: RegimeTailStatus,
    *,
    confidence_level: float,
    policy: RegimeTailPolicy,
    trailing_window: int = DEFAULT_TRAILING_WINDOW,
    provenance: str = PROVENANCE_DEFAULT,
    window_symbol: str = "",
    n_sessions: int = 0,
    symbols_covered: tuple[str, ...] = (),
    symbols_missing: tuple[str, ...] = (),
) -> RegimeConditionalTailResult:
    return RegimeConditionalTailResult(
        status=status,
        reason_code=str(status),
        confidence_level=confidence_level,
        trailing_window=trailing_window,
        trailing_window_provenance=provenance,
        trailing_window_symbol=window_symbol,
        label_burn_in=policy.label_burn_in,
        min_observations=policy.min_observations,
        n_sessions=n_sessions,
        n_labelled=0,
        first_labelled_date="",
        last_labelled_date="",
        symbols_covered=symbols_covered,
        symbols_missing=symbols_missing,
        readings={},
        pooled=None,
        stressed_over_calm_cvar_ratio=None,
    )


def unavailable_regime_tail(
    *,
    confidence_level: float,
    policy: RegimeTailPolicy = DEFAULT_REGIME_TAIL_POLICY,
) -> RegimeConditionalTailResult:
    """Typed ``SOURCE_UNAVAILABLE`` result when no panel source was supplied."""
    return _failed(
        RegimeTailStatus.SOURCE_UNAVAILABLE,
        confidence_level=confidence_level,
        policy=policy,
    )


def _resolve_window(book: ResolvedBook, policy: RegimeTailPolicy) -> tuple[int, str, str]:
    if not book.covered:
        window, provenance = policy.resolve_trailing_window("")
        return window, provenance, ""
    dominant = max(range(len(book.covered)), key=lambda index: abs(book.deltas[index]))
    symbol = book.covered[dominant]
    window, provenance = policy.resolve_trailing_window(symbol)
    return window, provenance, symbol


def _trailing_sigma_series(pnl: Sequence[float], window: int) -> list[float | None]:
    series: list[float | None] = []
    for index in range(len(pnl)):
        if index < window:
            series.append(None)
            continue
        variance = sample_variance_ddof(list(pnl[index - window : index]), ddof=1)
        series.append(math.sqrt(variance) if variance > 0.0 else None)
    return series


def _label_point_in_time(signal: Sequence[float | None], burn_in: int) -> list[VolRegime | None]:
    labels: list[VolRegime | None] = []
    history: list[float] = []
    for value in signal:
        if value is None:
            labels.append(None)
            continue
        if len(history) < burn_in:
            labels.append(None)
            history.append(value)
            continue
        ordered = sorted(history)
        lower = quantile(ordered, _LOWER_TERCILE)
        upper = quantile(ordered, _UPPER_TERCILE)
        if value <= lower:
            labels.append(VolRegime.CALM)
        elif value >= upper:
            labels.append(VolRegime.STRESSED)
        else:
            labels.append(VolRegime.NORMAL)
        history.append(value)
    return labels


def _reading(
    regime: VolRegime,
    *,
    losses: Sequence[float],
    forecasts: Sequence[float],
    alpha: float,
    min_observations: int,
    is_pooled: bool = False,
) -> RegimeTailReading:
    count = len(losses)
    if count < min_observations:
        return _empty_reading(
            regime,
            RegimeTailStatus.INSUFFICIENT_OBSERVATIONS,
            count,
            is_pooled=is_pooled,
        )
    ordered_pnl = sorted(-float(value) for value in losses)
    var_value, cvar_value = empirical_var_cvar(ordered_pnl, alpha)
    ratio = cvar_value / var_value if var_value > 0.0 else None
    return RegimeTailReading(
        regime=regime,
        status=RegimeTailStatus.OK,
        n_observations=count,
        var_dollars=var_value,
        cvar_dollars=cvar_value,
        cvar_var_ratio=ratio,
        is_pooled=is_pooled,
        mean_forecast_dollars=sample_mean([float(v) for v in forecasts]),
        coverage=coverage_report(
            losses=[float(value) for value in losses],
            var_forecasts=[float(value) for value in forecasts],
            nominal_rate=1.0 - alpha,
            min_observations=min_observations,
        ),
    )


def _stressed_over_calm(readings: Mapping[VolRegime, RegimeTailReading]) -> float | None:
    calm = readings.get(VolRegime.CALM)
    stressed = readings.get(VolRegime.STRESSED)
    if calm is None or stressed is None or not (calm.is_ok and stressed.is_ok):
        return None
    if calm.cvar_dollars is None or stressed.cvar_dollars is None:
        return None
    if calm.cvar_dollars <= 0.0:
        return None
    return stressed.cvar_dollars / calm.cvar_dollars


def compute_regime_conditional_tail(
    *,
    panel: ReturnPanel,
    legs: Sequence[GreekLeg],
    confidence_level: float,
    policy: RegimeTailPolicy = DEFAULT_REGIME_TAIL_POLICY,
) -> RegimeConditionalTailResult:
    """Split realised USD tail and VaR coverage across point-in-time volatility regimes."""
    if not policy.is_valid():
        return _failed(
            RegimeTailStatus.INVALID_POLICY,
            confidence_level=confidence_level,
            policy=policy,
        )
    if not math.isfinite(confidence_level) or not 0.0 < confidence_level < 1.0:
        return _failed(
            RegimeTailStatus.INVALID_CONFIDENCE,
            confidence_level=confidence_level,
            policy=policy,
        )

    book = resolve_book(legs, panel)
    window, provenance, window_symbol = _resolve_window(book, policy)
    if book.missing:
        return _failed(
            RegimeTailStatus.UNCOVERED_EXPOSURE,
            confidence_level=confidence_level,
            policy=policy,
            trailing_window=window,
            provenance=provenance,
            window_symbol=window_symbol,
            n_sessions=panel.n_observations,
            symbols_covered=book.covered,
            symbols_missing=book.missing,
        )
    if not book.columns:
        return _failed(
            RegimeTailStatus.NO_EXPOSURES,
            confidence_level=confidence_level,
            policy=policy,
            trailing_window=window,
            provenance=provenance,
            window_symbol=window_symbol,
            n_sessions=panel.n_observations,
        )
    if not panel_is_sane(panel):
        return _failed(
            RegimeTailStatus.DEGENERATE_PANEL,
            confidence_level=confidence_level,
            policy=policy,
            trailing_window=window,
            provenance=provenance,
            window_symbol=window_symbol,
            n_sessions=panel.n_observations,
            symbols_covered=book.covered,
        )

    pnl = row_pnl_series(panel, book)
    sigma = _trailing_sigma_series(pnl, window)
    labels = _label_point_in_time(sigma, policy.label_burn_in)
    z_alpha = normal_ppf(confidence_level)

    grouped: dict[VolRegime, tuple[list[float], list[float]]] = {
        regime: ([], []) for regime in REGIME_ORDER
    }
    pooled_losses: list[float] = []
    pooled_forecasts: list[float] = []
    labelled_dates: list[str] = []
    for index, label in enumerate(labels):
        sigma_value = sigma[index]
        if label is None or sigma_value is None:
            continue
        loss = -pnl[index]
        forecast = z_alpha * sigma_value
        grouped[label][0].append(loss)
        grouped[label][1].append(forecast)
        pooled_losses.append(loss)
        pooled_forecasts.append(forecast)
        labelled_dates.append(panel.dates[index])

    if not labelled_dates:
        return _failed(
            RegimeTailStatus.INSUFFICIENT_OBSERVATIONS,
            confidence_level=confidence_level,
            policy=policy,
            trailing_window=window,
            provenance=provenance,
            window_symbol=window_symbol,
            n_sessions=panel.n_observations,
            symbols_covered=book.covered,
        )

    readings = {
        regime: _reading(
            regime,
            losses=grouped[regime][0],
            forecasts=grouped[regime][1],
            alpha=confidence_level,
            min_observations=policy.min_observations,
        )
        for regime in REGIME_ORDER
    }
    pooled = _reading(
        VolRegime.NORMAL,
        losses=pooled_losses,
        forecasts=pooled_forecasts,
        alpha=confidence_level,
        min_observations=policy.min_observations,
        is_pooled=True,
    )
    return RegimeConditionalTailResult(
        status=RegimeTailStatus.OK,
        reason_code=str(RegimeTailStatus.OK),
        confidence_level=confidence_level,
        trailing_window=window,
        trailing_window_provenance=provenance,
        trailing_window_symbol=window_symbol,
        label_burn_in=policy.label_burn_in,
        min_observations=policy.min_observations,
        n_sessions=panel.n_observations,
        n_labelled=len(labelled_dates),
        first_labelled_date=labelled_dates[0],
        last_labelled_date=labelled_dates[-1],
        symbols_covered=book.covered,
        symbols_missing=book.missing,
        readings=readings,
        pooled=pooled,
        stressed_over_calm_cvar_ratio=_stressed_over_calm(readings),
    )


def daily_bar_closes(
    *,
    source: DailyBarsPanelSource,
    symbols: Sequence[str],
    since: date,
    until: date,
) -> dict[str, dict[str, float]]:
    """Collect valid ``{symbol: {iso_date: close}}`` maps from a ``DailyBarsPanelSource``."""
    prices: dict[str, dict[str, float]] = {}
    for raw_symbol in symbols:
        symbol = str(raw_symbol or "").strip().upper()
        if not symbol or symbol in prices:
            continue
        try:
            bars = source.list_daily_bars(symbol=symbol, since=since, until=until)
        except Exception:
            continue
        series: dict[str, float] = {}
        for bar in bars:
            bar_date = getattr(bar, "bar_date", None)
            raw_close = getattr(bar, "close", None)
            if not isinstance(bar_date, date) or isinstance(raw_close, bool):
                continue
            if not isinstance(raw_close, (int, float, str)):
                continue
            try:
                close = float(raw_close)
            except ValueError:
                continue
            if math.isfinite(close) and close > 0.0:
                series[bar_date.isoformat()] = close
        if series:
            prices[symbol] = series
    return prices


def return_panel_from_daily_bars(
    *,
    source: DailyBarsPanelSource,
    symbols: Sequence[str],
    since: date,
    until: date,
    min_observations: int,
) -> ReturnPanel | None:
    """Build a ``ReturnPanel`` ending inclusively at completed session ``until``."""
    prices = daily_bar_closes(source=source, symbols=symbols, since=since, until=until)
    if not prices:
        return None
    cutoff = date.fromordinal(until.toordinal() + 1).isoformat()
    panel = return_panel_from_prices(
        prices,
        until_exclusive=cutoff,
        min_observations=min_observations,
    )
    return panel if panel.n_observations > 0 else None


__all__ = [
    "DEFAULT_LABEL_BURN_IN",
    "DEFAULT_REGIME_TAIL_POLICY",
    "DEFAULT_TRAILING_WINDOW",
    "MIN_TRAILING_WINDOW",
    "POOLED_LABEL",
    "PROVENANCE_DEFAULT",
    "PROVENANCE_SYMBOL_PREFIX",
    "REGIME_ORDER",
    "TAIL_UNIT_USD",
    "DailyBarsPanelSource",
    "DatedCloseBar",
    "RegimeConditionalTailResult",
    "RegimeTailPolicy",
    "RegimeTailReading",
    "RegimeTailStatus",
    "VolRegime",
    "compute_regime_conditional_tail",
    "daily_bar_closes",
    "return_panel_from_daily_bars",
    "unavailable_regime_tail",
]
