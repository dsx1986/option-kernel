"""Correlation-distance hierarchical clustering (average linkage, pure Python).

Builds an agglomerative hierarchy over ``d = sqrt(0.5 * (1 - rho))`` and exposes
both quasi-diagonal HRP leaf ordering and count-based tree cuts rather than a
brittle flat correlation threshold.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


class ClusteringStatus(StrEnum):
    """Typed outcome — empty or malformed matrices never raise."""

    OK = "ok"
    INSUFFICIENT_ASSETS = "insufficient_assets"
    MALFORMED_MATRIX = "malformed_matrix"


@dataclass(frozen=True, slots=True)
class Merge:
    """One agglomeration step joining two node ids at average-linkage distance."""

    left: int
    right: int
    distance: float
    size: int


@dataclass(frozen=True, slots=True)
class CorrelationTree:
    """Average-linkage correlation-distance tree supporting HRP leaf ordering."""

    status: ClusteringStatus
    symbols: tuple[str, ...]
    merges: tuple[Merge, ...]

    def quasi_diagonal_order(self) -> tuple[int, ...]:
        """Leaf ordering placing strongly correlated assets adjacent."""
        if not self.merges:
            return tuple(range(len(self.symbols)))
        n_leaves = len(self.symbols)
        children: dict[int, tuple[int, int]] = {
            n_leaves + index: (merge.left, merge.right) for index, merge in enumerate(self.merges)
        }
        order: list[int] = []
        stack = [n_leaves + len(self.merges) - 1]
        while stack:
            node = stack.pop()
            if node < n_leaves:
                order.append(node)
                continue
            left, right = children[node]
            stack.append(right)
            stack.append(left)
        return tuple(order)

    def groups_at_count(self, count: int) -> tuple[tuple[int, ...], ...]:
        """Cut the hierarchy into ``count`` leaf-index groups."""
        n_leaves = len(self.symbols)
        if count <= 1:
            return (tuple(range(n_leaves)),)
        if count >= n_leaves:
            return tuple((index,) for index in range(n_leaves))

        parent = list(range(n_leaves))

        def find(node: int) -> int:
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        members: dict[int, list[int]] = {index: [index] for index in range(n_leaves)}
        applied = len(self.merges) - (count - 1)
        for merge in self.merges[:applied]:
            left = find(_leaf_root(merge.left, n_leaves, self.merges))
            right = find(_leaf_root(merge.right, n_leaves, self.merges))
            if left == right:
                continue
            parent[left] = right
            members[right] = members[right] + members[left]
            members.pop(left, None)
        return tuple(tuple(sorted(group)) for group in members.values())

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "symbols": list(self.symbols),
            "merges": [
                {
                    "left": merge.left,
                    "right": merge.right,
                    "distance": round(merge.distance, 6),
                    "size": merge.size,
                }
                for merge in self.merges
            ],
        }


def _leaf_root(node: int, n_leaves: int, merges: Sequence[Merge]) -> int:
    while node >= n_leaves:
        node = merges[node - n_leaves].left
    return node


def correlation_distance(rho: float) -> float:
    """Proper correlation metric ``sqrt(max(0.0, 0.5 * (1.0 - rho)))``."""
    return math.sqrt(max(0.0, 0.5 * (1.0 - rho)))


def _nearest_pair(
    clusters: dict[int, list[int]],
    distances: list[list[float]],
) -> tuple[float, int, int]:
    best_distance = math.inf
    best_left = -1
    best_right = -1
    keys = sorted(clusters)
    for position, left in enumerate(keys):
        for right in keys[position + 1 :]:
            pairs = [distances[a][b] for a in clusters[left] for b in clusters[right]]
            mean = sum(pairs) / len(pairs)
            if mean < best_distance:
                best_distance, best_left, best_right = mean, left, right
    return best_distance, best_left, best_right


def build_correlation_tree(
    symbols: Sequence[str],
    matrix: Sequence[Sequence[float]],
) -> CorrelationTree:
    """Build an average-linkage hierarchy over correlation distance."""
    n_assets = len(symbols)
    if n_assets < 2:
        return CorrelationTree(
            status=ClusteringStatus.INSUFFICIENT_ASSETS,
            symbols=tuple(symbols),
            merges=(),
        )
    if len(matrix) != n_assets or any(len(row) != n_assets for row in matrix):
        return CorrelationTree(
            status=ClusteringStatus.MALFORMED_MATRIX,
            symbols=tuple(symbols),
            merges=(),
        )

    clusters: dict[int, list[int]] = {index: [index] for index in range(n_assets)}
    distances = [
        [correlation_distance(float(matrix[i][j])) for j in range(n_assets)]
        for i in range(n_assets)
    ]
    merges: list[Merge] = []
    next_id = n_assets

    while len(clusters) > 1:
        distance, left, right = _nearest_pair(clusters, distances)
        members = clusters.pop(left) + clusters.pop(right)
        clusters[next_id] = members
        merges.append(Merge(left=left, right=right, distance=distance, size=len(members)))
        next_id += 1

    return CorrelationTree(
        status=ClusteringStatus.OK,
        symbols=tuple(symbols),
        merges=tuple(merges),
    )


__all__ = [
    "ClusteringStatus",
    "CorrelationTree",
    "Merge",
    "build_correlation_tree",
    "correlation_distance",
]
