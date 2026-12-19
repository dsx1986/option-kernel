"""Two-stage PCA k-factor correlation model with Marchenko-Pastur truncation.

Composes ``core.returns``, ``core.covariance`` (Ledoit-Wolf 2004 shrinkage),
``core.linalg`` (Jacobi eigendecomposition), and ``core.effective_trials``
(Marchenko-Pastur edge) with strict point-in-time cutoff enforcement, SHA-256
content-hash provenance, split-half eigenvector stability, and PSD checks.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.covariance import (
    CorrelationStatus,
    ShrunkCorrelation,
    shrink_correlation,
)
from option_kernel.core.effective_trials import marchenko_pastur_edge
from option_kernel.core.linalg import (
    SymmetricEigendecomposition,
    symmetric_eigendecomposition,
)
from option_kernel.core.returns import AlignedReturns, ReturnsStatus, align_log_returns

MIN_FACTOR_SYMBOLS: Final[int] = 3
MIN_FACTOR_OBSERVATIONS: Final[int] = 60
DEFAULT_FACTOR_CAP: Final[int] = 5
_PSD_TOLERANCE: Final[float] = 1e-9
_HASH_DECIMALS: Final[int] = 10
_MARKET_SIGN_AGREEMENT: Final[float] = 0.9


class FactorCorrelationStatus(StrEnum):
    """Typed outcome — thin, degenerate, or factorless panels never raise."""

    OK = "ok"
    INSUFFICIENT_SYMBOLS = "insufficient_symbols"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    DEGENERATE_INPUT = "degenerate_input"
    DECOMPOSITION_FAILED = "decomposition_failed"
    NO_SIGNAL_FACTOR = "no_signal_factor"
    NOT_POSITIVE_SEMIDEFINITE = "not_positive_semidefinite"
    SOURCE_UNAVAILABLE = "source_unavailable"


@dataclass(frozen=True, slots=True)
class Eigenportfolio:
    """One principal component with loadings, variance share, and market-factor test."""

    index: int
    variance_share: float
    loadings: tuple[tuple[str, float], ...]

    @property
    def dominant(self) -> tuple[str, float] | None:
        if not self.loadings:
            return None
        return max(self.loadings, key=lambda item: abs(item[1]))

    @property
    def is_broad(self) -> bool:
        if len(self.loadings) < 2:
            return False
        even = 1.0 / math.sqrt(len(self.loadings))
        largest = self.dominant
        return largest is not None and abs(largest[1]) < 2.0 * even

    @property
    def sign_agreement(self) -> float:
        if not self.loadings:
            return 0.0
        positive = sum(1 for _, value in self.loadings if value > 0.0)
        return max(positive, len(self.loadings) - positive) / len(self.loadings)

    @property
    def is_market_like(self) -> bool:
        return self.is_broad and self.sign_agreement >= _MARKET_SIGN_AGREEMENT


@dataclass(frozen=True, slots=True)
class FactorCorrelationFit:
    """Full fit result exposing intermediate matrices for residual auditing."""

    status: FactorCorrelationStatus
    symbols: tuple[str, ...]
    n_observations: int
    coverage: float
    fit_cutoff_exclusive: str
    source_hash: str | None
    shrinkage_intensity: float | None
    factor_count: int
    signal_factor_count: int
    factor_cap: int
    marchenko_pastur_edge: float | None
    eigenvalues: tuple[float, ...]
    explained_share: float | None
    leading: Eigenportfolio | None
    split_half_cosine: float | None
    pairwise: Mapping[tuple[str, str], float]
    shrunk_matrix: tuple[tuple[float, ...], ...] = ()
    factor_matrix: tuple[tuple[float, ...], ...] = ()
    decomposition: SymmetricEigendecomposition | None = None

    @property
    def is_ok(self) -> bool:
        return self.status is FactorCorrelationStatus.OK

    @property
    def leading_is_market_like(self) -> bool:
        return self.leading is not None and self.leading.is_market_like

    def correlation(self, symbol_a: str, symbol_b: str) -> float:
        if symbol_a == symbol_b:
            return 1.0
        value = self.pairwise.get((symbol_a, symbol_b))
        if value is None:
            value = self.pairwise.get((symbol_b, symbol_a))
        return 0.0 if value is None else value

    def leading_share_of_variance(
        self,
        exposures: Mapping[str, tuple[float, float]],
    ) -> float | None:
        """Share of first-order book variance explained by the leading factor."""
        if self.status is not FactorCorrelationStatus.OK or self.leading is None:
            return None
        loading = dict(self.leading.loadings)
        names = [name for name in self.symbols if name in exposures]
        weights = {name: exposures[name][0] * exposures[name][1] for name in names}
        total = math.fsum(
            weights[a] * weights[b] * self.correlation(a, b) for a in names for b in names
        )
        if total <= 0.0:
            return None
        lambda_1 = self.eigenvalues[0]
        projection = math.fsum(weights[name] * loading.get(name, 0.0) for name in names)
        return max(0.0, min(1.0, lambda_1 * projection * projection / total))


_RETURNS_FAULTS: Final[Mapping[ReturnsStatus, FactorCorrelationStatus]] = {
    ReturnsStatus.NO_SYMBOLS: FactorCorrelationStatus.INSUFFICIENT_SYMBOLS,
    ReturnsStatus.NO_COMMON_DATES: FactorCorrelationStatus.INSUFFICIENT_OBSERVATIONS,
    ReturnsStatus.INSUFFICIENT_OBSERVATIONS: FactorCorrelationStatus.INSUFFICIENT_OBSERVATIONS,
    ReturnsStatus.NON_POSITIVE_PRICE: FactorCorrelationStatus.DEGENERATE_INPUT,
}

_CORRELATION_FAULTS: Final[Mapping[CorrelationStatus, FactorCorrelationStatus]] = {
    CorrelationStatus.INSUFFICIENT_ASSETS: FactorCorrelationStatus.INSUFFICIENT_SYMBOLS,
    CorrelationStatus.INSUFFICIENT_OBSERVATIONS: FactorCorrelationStatus.INSUFFICIENT_OBSERVATIONS,
    CorrelationStatus.DEGENERATE_INPUT: FactorCorrelationStatus.DEGENERATE_INPUT,
}


def _pit_prices(
    prices: Mapping[str, Mapping[str, float]],
    until_exclusive: str,
) -> dict[str, dict[str, float]]:
    return {
        symbol: {date: float(close) for date, close in series.items() if date < until_exclusive}
        for symbol, series in sorted(prices.items())
    }


def _panel_hash(aligned: AlignedReturns) -> str:
    payload = {
        "symbols": list(aligned.symbols),
        "dates": list(aligned.dates),
        "returns": [
            [round(value, _HASH_DECIMALS) for value in column] for column in aligned.columns
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _failed(
    status: FactorCorrelationStatus,
    *,
    symbols: Sequence[str],
    until_exclusive: str,
    factor_cap: int,
    aligned: AlignedReturns | None = None,
    shrunk: ShrunkCorrelation | None = None,
    decomposed: SymmetricEigendecomposition | None = None,
    edge: float | None = None,
) -> FactorCorrelationFit:
    return FactorCorrelationFit(
        status=status,
        symbols=tuple(symbols),
        n_observations=aligned.n_observations if aligned is not None else 0,
        coverage=aligned.coverage if aligned is not None else 0.0,
        fit_cutoff_exclusive=until_exclusive,
        source_hash=_panel_hash(aligned) if aligned is not None else None,
        shrinkage_intensity=shrunk.shrinkage_intensity if shrunk is not None else None,
        factor_count=0,
        signal_factor_count=0,
        factor_cap=factor_cap,
        marchenko_pastur_edge=edge,
        eigenvalues=decomposed.eigenvalues if decomposed is not None else (),
        explained_share=None,
        leading=None,
        split_half_cosine=None,
        pairwise={},
    )


def _leading_vector(
    symbols: Sequence[str],
    columns: Sequence[Sequence[float]],
    *,
    min_observations: int,
) -> tuple[float, ...] | None:
    shrunk = shrink_correlation(symbols, columns, min_observations=min_observations)
    if shrunk.status is not CorrelationStatus.OK:
        return None
    decomposed = symmetric_eigendecomposition([list(row) for row in shrunk.matrix])
    return decomposed.eigenvectors[0] if decomposed is not None else None


def _split_half_cosine(aligned: AlignedReturns, *, min_observations: int) -> float | None:
    midpoint = aligned.n_observations // 2
    half_floor = max(2, min_observations // 2)
    early = _leading_vector(
        aligned.symbols,
        [column[:midpoint] for column in aligned.columns],
        min_observations=half_floor,
    )
    late = _leading_vector(
        aligned.symbols,
        [column[midpoint:] for column in aligned.columns],
        min_observations=half_floor,
    )
    if early is None or late is None:
        return None
    return abs(math.fsum(a * b for a, b in zip(early, late, strict=True)))


def _oriented(names: Sequence[str], vector: Sequence[float]) -> tuple[tuple[str, float], ...]:
    dominant = max(range(len(vector)), key=lambda index: abs(vector[index]))
    sign = 1.0 if vector[dominant] >= 0.0 else -1.0
    return tuple((name, sign * vector[index]) for index, name in enumerate(names))


def _factor_correlation_matrix(
    decomposed: SymmetricEigendecomposition,
    factor_count: int,
) -> list[list[float]]:
    values = decomposed.eigenvalues[:factor_count]
    vectors = decomposed.eigenvectors[:factor_count]
    size = len(decomposed.eigenvalues)
    matrix = [
        [
            math.fsum(
                value * vector[a] * vector[b] for value, vector in zip(values, vectors, strict=True)
            )
            for b in range(size)
        ]
        for a in range(size)
    ]
    for index in range(size):
        matrix[index][index] = 1.0
    return matrix


def _min_eigenvalue(matrix: list[list[float]]) -> float | None:
    decomposed = symmetric_eigendecomposition(matrix)
    return min(decomposed.eigenvalues) if decomposed is not None else None


def fit_factor_correlation(
    prices: Mapping[str, Mapping[str, float]],
    *,
    until_exclusive: str,
    min_observations: int = MIN_FACTOR_OBSERVATIONS,
    factor_cap: int = DEFAULT_FACTOR_CAP,
) -> FactorCorrelationFit:
    """Fit a point-in-time Ledoit-Wolf + Marchenko-Pastur k-factor correlation model."""
    symbols = tuple(sorted(prices))
    if len(symbols) < MIN_FACTOR_SYMBOLS:
        return _failed(
            FactorCorrelationStatus.INSUFFICIENT_SYMBOLS,
            symbols=symbols,
            until_exclusive=until_exclusive,
            factor_cap=factor_cap,
        )
    aligned = align_log_returns(
        _pit_prices(prices, until_exclusive),
        min_observations=min_observations,
    )
    if aligned.status is not ReturnsStatus.OK:
        return _failed(
            _RETURNS_FAULTS[aligned.status],
            symbols=symbols,
            until_exclusive=until_exclusive,
            factor_cap=factor_cap,
        )
    shrunk = shrink_correlation(
        aligned.symbols,
        aligned.columns,
        min_observations=min_observations,
    )
    if shrunk.status is not CorrelationStatus.OK:
        return _failed(
            _CORRELATION_FAULTS[shrunk.status],
            symbols=symbols,
            until_exclusive=until_exclusive,
            factor_cap=factor_cap,
            aligned=aligned,
        )
    decomposed = symmetric_eigendecomposition([list(row) for row in shrunk.matrix])
    if decomposed is None:
        return _failed(
            FactorCorrelationStatus.DECOMPOSITION_FAILED,
            symbols=symbols,
            until_exclusive=until_exclusive,
            factor_cap=factor_cap,
            aligned=aligned,
        )

    effective_cap = max(1, int(factor_cap))
    edge = marchenko_pastur_edge(
        n_periods=aligned.n_observations,
        n_candidates=aligned.n_symbols,
    )
    signal_count = sum(1 for value in decomposed.eigenvalues if value > edge)
    factor_count = min(effective_cap, signal_count)
    if factor_count == 0:
        return _failed(
            FactorCorrelationStatus.NO_SIGNAL_FACTOR,
            symbols=aligned.symbols,
            until_exclusive=until_exclusive,
            factor_cap=effective_cap,
            aligned=aligned,
            shrunk=shrunk,
            decomposed=decomposed,
            edge=edge,
        )
    matrix = _factor_correlation_matrix(decomposed, factor_count)
    smallest = _min_eigenvalue(matrix)
    if smallest is None or smallest < -_PSD_TOLERANCE:
        return _failed(
            FactorCorrelationStatus.NOT_POSITIVE_SEMIDEFINITE,
            symbols=aligned.symbols,
            until_exclusive=until_exclusive,
            factor_cap=effective_cap,
            aligned=aligned,
            shrunk=shrunk,
            decomposed=decomposed,
            edge=edge,
        )
    total = math.fsum(value for value in decomposed.eigenvalues if value > 0.0)
    names = aligned.symbols
    return FactorCorrelationFit(
        status=FactorCorrelationStatus.OK,
        symbols=names,
        n_observations=aligned.n_observations,
        coverage=aligned.coverage,
        fit_cutoff_exclusive=until_exclusive,
        source_hash=_panel_hash(aligned),
        shrinkage_intensity=shrunk.shrinkage_intensity,
        factor_count=factor_count,
        signal_factor_count=signal_count,
        factor_cap=effective_cap,
        marchenko_pastur_edge=edge,
        eigenvalues=decomposed.eigenvalues,
        explained_share=(
            math.fsum(decomposed.eigenvalues[:factor_count]) / total if total > 0.0 else None
        ),
        leading=Eigenportfolio(
            index=0,
            variance_share=max(decomposed.eigenvalues[0], 0.0) / total if total > 0.0 else 0.0,
            loadings=_oriented(names, decomposed.eigenvectors[0]),
        ),
        split_half_cosine=_split_half_cosine(aligned, min_observations=min_observations),
        pairwise={
            (names[a], names[b]): matrix[a][b]
            for a in range(len(names))
            for b in range(a + 1, len(names))
        },
        shrunk_matrix=shrunk.matrix,
        factor_matrix=tuple(tuple(row) for row in matrix),
        decomposition=decomposed,
    )


def unavailable_factor_correlation_fit(
    *,
    symbols: Sequence[str],
    until_exclusive: str,
    factor_cap: int = DEFAULT_FACTOR_CAP,
) -> FactorCorrelationFit:
    """Return a typed ``SOURCE_UNAVAILABLE`` result when return data is absent."""
    return _failed(
        FactorCorrelationStatus.SOURCE_UNAVAILABLE,
        symbols=tuple(sorted(symbols)),
        until_exclusive=until_exclusive,
        factor_cap=factor_cap,
    )


__all__ = [
    "DEFAULT_FACTOR_CAP",
    "MIN_FACTOR_OBSERVATIONS",
    "MIN_FACTOR_SYMBOLS",
    "Eigenportfolio",
    "FactorCorrelationFit",
    "FactorCorrelationStatus",
    "fit_factor_correlation",
    "unavailable_factor_correlation_fit",
]
