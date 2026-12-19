"""Hierarchical Risk Parity (HRP) recursive-bisection reference allocation.

Reuses ``core.clustering.build_correlation_tree`` to compute the quasi-diagonal
leaf ordering, then recursively splits the ordered block in half and weights
each half inversely to its inverse-variance cluster variance — no matrix
inversion required.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from option_kernel.core.clustering import ClusteringStatus, build_correlation_tree


class HrpStatus(StrEnum):
    """Typed outcome — degenerate inputs never raise."""

    OK = "ok"
    INSUFFICIENT_ASSETS = "insufficient_assets"
    MALFORMED_MATRIX = "malformed_matrix"
    NON_POSITIVE_VARIANCE = "non_positive_variance"


@dataclass(frozen=True, slots=True)
class HrpAllocation:
    """Reference HRP weights summing to ``1.0`` and their quasi-diagonal ordering."""

    status: HrpStatus
    symbols: tuple[str, ...]
    weights: tuple[float, ...]
    order: tuple[int, ...]

    def weight_of(self, symbol: str) -> float | None:
        if symbol not in self.symbols:
            return None
        return self.weights[self.symbols.index(symbol)]

    def group_weight(self, indices: Sequence[int]) -> float:
        return sum(self.weights[index] for index in indices if 0 <= index < len(self.weights))

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "symbols": list(self.symbols),
            "weights": [round(float(value), 8) for value in self.weights],
            "order": list(self.order),
        }


def _cluster_variance(covariance: Sequence[Sequence[float]], members: Sequence[int]) -> float:
    inverse = [1.0 / covariance[index][index] for index in members]
    total = sum(inverse)
    weights = [value / total for value in inverse]
    return sum(
        weights[a] * weights[b] * covariance[members[a]][members[b]]
        for a in range(len(members))
        for b in range(len(members))
    )


def _recursive_bisection(
    covariance: Sequence[Sequence[float]],
    order: list[int],
    n_assets: int,
) -> list[float]:
    weights = [1.0] * n_assets
    stack: list[list[int]] = [order]
    while stack:
        block = stack.pop()
        if len(block) <= 1:
            continue
        middle = len(block) // 2
        left, right = block[:middle], block[middle:]
        variance_left = _cluster_variance(covariance, left)
        variance_right = _cluster_variance(covariance, right)
        denominator = variance_left + variance_right
        alpha = 0.5 if denominator <= 0.0 else 1.0 - variance_left / denominator
        for index in left:
            weights[index] *= alpha
        for index in right:
            weights[index] *= 1.0 - alpha
        stack.append(left)
        stack.append(right)
    return weights


def hrp_weights(
    symbols: Sequence[str],
    correlation: Sequence[Sequence[float]],
    variances: Sequence[float],
) -> HrpAllocation:
    """Compute canonical López de Prado (2016) HRP weights."""
    n_assets = len(symbols)
    if n_assets < 2:
        return HrpAllocation(
            status=HrpStatus.INSUFFICIENT_ASSETS,
            symbols=tuple(symbols),
            weights=(),
            order=(),
        )
    if (
        len(correlation) != n_assets
        or any(len(row) != n_assets for row in correlation)
        or len(variances) != n_assets
    ):
        return HrpAllocation(
            status=HrpStatus.MALFORMED_MATRIX,
            symbols=tuple(symbols),
            weights=(),
            order=(),
        )
    if any(float(value) <= 0.0 or not math.isfinite(float(value)) for value in variances):
        return HrpAllocation(
            status=HrpStatus.NON_POSITIVE_VARIANCE,
            symbols=tuple(symbols),
            weights=(),
            order=(),
        )

    tree = build_correlation_tree(symbols, correlation)
    if tree.status is not ClusteringStatus.OK:
        return HrpAllocation(
            status=HrpStatus.MALFORMED_MATRIX,
            symbols=tuple(symbols),
            weights=(),
            order=(),
        )

    deviations = [math.sqrt(float(value)) for value in variances]
    covariance = [
        [deviations[i] * deviations[j] * float(correlation[i][j]) for j in range(n_assets)]
        for i in range(n_assets)
    ]

    order = list(tree.quasi_diagonal_order())
    weights = _recursive_bisection(covariance, order, n_assets)
    total = sum(weights)
    normalized = tuple(value / total for value in weights) if total > 0.0 else ()
    if not normalized:
        return HrpAllocation(
            status=HrpStatus.NON_POSITIVE_VARIANCE,
            symbols=tuple(symbols),
            weights=(),
            order=(),
        )
    return HrpAllocation(
        status=HrpStatus.OK,
        symbols=tuple(symbols),
        weights=normalized,
        order=tuple(order),
    )


__all__ = ["HrpAllocation", "HrpStatus", "hrp_weights"]
