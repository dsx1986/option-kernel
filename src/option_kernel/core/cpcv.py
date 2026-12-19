"""Purged & embargoed Combinatorial Purged Cross-Validation (CPCV) and path assembly.

Pure-Python implementation of Lopez de Prado's CPCV protocol:
- Contiguous time-ordered block partitioning with imbalance diagnostics.
- Per-group inclusive-span label purging and asymmetric post-test embargo, always
  reporting ``leaked_count`` *before* purging.
- Deterministic ``C(N, k)`` split enumeration and bijective reassembly into
  ``phi = C(N, k) * k / N = C(N-1, k-1)`` complete backtest paths.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

_MIN_GROUPS: Final[int] = 2
_MIN_PATH_OBSERVATIONS: Final[int] = 20


def _opt_float(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


class GroupStatus(StrEnum):
    """Typed outcome for contiguous group partitioning."""

    OK = "ok"
    INVALID_GROUP_COUNT = "invalid_group_count"
    INSUFFICIENT_SAMPLES = "insufficient_samples"


@dataclass(frozen=True, slots=True)
class GroupPartition:
    """``n_groups`` contiguous half-open ranges covering ``[0, n_samples)``."""

    status: GroupStatus
    n_samples: int
    n_groups: int
    boundaries: tuple[tuple[int, int], ...]

    @property
    def is_ok(self) -> bool:
        return self.status is GroupStatus.OK

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(end - start for start, end in self.boundaries)

    @property
    def imbalance(self) -> float:
        sizes = self.sizes
        if not sizes:
            return 0.0
        mean = sum(sizes) / len(sizes)
        if mean <= 0.0:
            return 0.0
        return (max(sizes) - min(sizes)) / mean

    def indices(self, group: int) -> tuple[int, ...]:
        if not 0 <= group < len(self.boundaries):
            return ()
        start, end = self.boundaries[group]
        return tuple(range(start, end))

    def spans(self, groups: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
        valid = sorted(g for g in groups if 0 <= g < len(self.boundaries))
        merged: list[tuple[int, int]] = []
        for group in valid:
            start, end = self.boundaries[group]
            if merged and merged[-1][1] + 1 == start:
                merged[-1] = (merged[-1][0], end - 1)
            else:
                merged.append((start, end - 1))
        return tuple(merged)

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "n_samples": int(self.n_samples),
            "n_groups": int(self.n_groups),
            "sizes": [int(size) for size in self.sizes],
            "imbalance": float(self.imbalance),
        }


def partition_contiguous(n_samples: int, *, n_groups: int) -> GroupPartition:
    """Split ``[0, n_samples)`` into ``n_groups`` contiguous blocks."""
    if n_groups < _MIN_GROUPS:
        return GroupPartition(
            status=GroupStatus.INVALID_GROUP_COUNT,
            n_samples=n_samples,
            n_groups=n_groups,
            boundaries=(),
        )
    if n_samples < n_groups:
        return GroupPartition(
            status=GroupStatus.INSUFFICIENT_SAMPLES,
            n_samples=n_samples,
            n_groups=n_groups,
            boundaries=(),
        )
    base, remainder = divmod(n_samples, n_groups)
    boundaries: list[tuple[int, int]] = []
    cursor = 0
    for index in range(n_groups):
        size = base + (1 if index < remainder else 0)
        boundaries.append((cursor, cursor + size))
        cursor += size
    return GroupPartition(
        status=GroupStatus.OK,
        n_samples=n_samples,
        n_groups=n_groups,
        boundaries=tuple(boundaries),
    )


class PurgeStatus(StrEnum):
    """Typed outcome for purging and embargo."""

    OK = "ok"
    EMPTY_TEST = "empty_test"
    INVALID_HORIZON = "invalid_horizon"
    INVALID_EMBARGO = "invalid_embargo"
    EMPTY_TRAIN = "empty_train"


@dataclass(frozen=True, slots=True)
class PurgeResult:
    """Surviving training indices plus pre-purge leakage and removal counts."""

    status: PurgeStatus
    train_indices: tuple[int, ...]
    purged_count: int
    embargoed_count: int
    leaked_count: int
    test_spans: tuple[tuple[int, int], ...]

    @property
    def is_ok(self) -> bool:
        return self.status is PurgeStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "n_train": len(self.train_indices),
            "purged_count": int(self.purged_count),
            "embargoed_count": int(self.embargoed_count),
            "leaked_count": int(self.leaked_count),
            "test_spans": [[low, high] for low, high in self.test_spans],
        }


def _overlaps(index: int, spans: Sequence[tuple[int, int]], horizon: int) -> bool:
    return any(index + horizon >= low and index <= high for low, high in spans)


def count_label_leakage(
    *,
    train_indices: Sequence[int],
    test_spans: Sequence[tuple[int, int]],
    label_horizon: int,
) -> int:
    """Count candidate training samples whose ``[i, i + horizon]`` intersects a test span."""
    horizon = max(0, int(label_horizon))
    return sum(1 for index in train_indices if _overlaps(index, test_spans, horizon))


def purge_train_indices(
    *,
    candidate_indices: Sequence[int],
    test_spans: Sequence[tuple[int, int]],
    label_horizon: int,
    embargo: int,
) -> PurgeResult:
    """Remove label-overlapping and post-test embargoed training indices."""
    spans = tuple(test_spans)
    if not spans or any(high < low for low, high in spans):
        return PurgeResult(
            status=PurgeStatus.EMPTY_TEST,
            train_indices=(),
            purged_count=0,
            embargoed_count=0,
            leaked_count=0,
            test_spans=(),
        )
    if label_horizon < 0:
        return PurgeResult(
            status=PurgeStatus.INVALID_HORIZON,
            train_indices=(),
            purged_count=0,
            embargoed_count=0,
            leaked_count=0,
            test_spans=spans,
        )
    if embargo < 0:
        return PurgeResult(
            status=PurgeStatus.INVALID_EMBARGO,
            train_indices=(),
            purged_count=0,
            embargoed_count=0,
            leaked_count=0,
            test_spans=spans,
        )
    leaked = count_label_leakage(
        train_indices=candidate_indices,
        test_spans=spans,
        label_horizon=label_horizon,
    )
    kept: list[int] = []
    purged = 0
    embargoed = 0
    for index in candidate_indices:
        if _overlaps(index, spans, label_horizon):
            purged += 1
            continue
        if any(high < index <= high + embargo for _, high in spans):
            embargoed += 1
            continue
        kept.append(index)
    status = PurgeStatus.OK if kept else PurgeStatus.EMPTY_TRAIN
    return PurgeResult(
        status=status,
        train_indices=tuple(kept),
        purged_count=purged,
        embargoed_count=embargoed,
        leaked_count=leaked,
        test_spans=spans,
    )


class CpcvStatus(StrEnum):
    """Typed outcome for CPCV split enumeration."""

    OK = "ok"
    INVALID_GROUP_COUNT = "invalid_group_count"
    INVALID_TEST_GROUPS = "invalid_test_groups"
    INSUFFICIENT_SAMPLES = "insufficient_samples"
    INVALID_HORIZON = "invalid_horizon"
    ALL_SPLITS_EMPTY = "all_splits_empty"


@dataclass(frozen=True, slots=True)
class CpcvSplit:
    """One purged & embargoed split testing ``k`` of ``N`` groups."""

    split_index: int
    test_groups: tuple[int, ...]
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    purged_count: int
    embargoed_count: int
    leaked_count: int

    def to_payload(self) -> dict[str, object]:
        return {
            "split_index": int(self.split_index),
            "test_groups": list(self.test_groups),
            "n_train": len(self.train_indices),
            "n_test": len(self.test_indices),
            "purged_count": int(self.purged_count),
            "embargoed_count": int(self.embargoed_count),
            "leaked_count": int(self.leaked_count),
        }


@dataclass(frozen=True, slots=True)
class CpcvPlan:
    """Full set of CPCV splits and the exact number of reassembled backtest paths."""

    status: CpcvStatus
    partition: GroupPartition
    n_test_groups: int
    splits: tuple[CpcvSplit, ...]
    n_paths: int

    @property
    def is_ok(self) -> bool:
        return self.status is CpcvStatus.OK

    @property
    def splits_per_group(self) -> int:
        if self.partition.n_groups <= 0 or self.n_test_groups <= 0:
            return 0
        return math.comb(self.partition.n_groups - 1, self.n_test_groups - 1)

    @property
    def total_leaked(self) -> int:
        return sum(split.leaked_count for split in self.splits)

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "partition": self.partition.to_payload(),
            "n_test_groups": int(self.n_test_groups),
            "n_splits": len(self.splits),
            "n_paths": int(self.n_paths),
            "splits_per_group": int(self.splits_per_group),
            "total_leaked": int(self.total_leaked),
        }


def path_count(n_groups: int, n_test_groups: int) -> int:
    """Return ``C(N - 1, k - 1)``, the exact number of full CPCV paths."""
    if n_groups < 2 or not 1 <= n_test_groups < n_groups:
        return 0
    return math.comb(n_groups - 1, n_test_groups - 1)


def _combinations(n_groups: int, size: int) -> list[tuple[int, ...]]:
    result: list[tuple[int, ...]] = []
    current: list[int] = []

    def walk(start: int) -> None:
        if len(current) == size:
            result.append(tuple(current))
            return
        for value in range(start, n_groups):
            current.append(value)
            walk(value + 1)
            current.pop()

    walk(0)
    return result


def _empty_plan(status: CpcvStatus, partition: GroupPartition, k: int) -> CpcvPlan:
    return CpcvPlan(status=status, partition=partition, n_test_groups=k, splits=(), n_paths=0)


def build_cpcv_plan(
    n_samples: int,
    *,
    n_groups: int,
    n_test_groups: int,
    label_horizon: int,
    embargo: int,
) -> CpcvPlan:
    """Enumerate all ``C(N, k)`` CPCV splits with explicit purging and embargo."""
    partition = partition_contiguous(n_samples, n_groups=n_groups)
    if partition.status is GroupStatus.INVALID_GROUP_COUNT:
        return _empty_plan(CpcvStatus.INVALID_GROUP_COUNT, partition, n_test_groups)
    if partition.status is not GroupStatus.OK:
        return _empty_plan(CpcvStatus.INSUFFICIENT_SAMPLES, partition, n_test_groups)
    if not 1 <= n_test_groups < n_groups:
        return _empty_plan(CpcvStatus.INVALID_TEST_GROUPS, partition, n_test_groups)
    if label_horizon < 0 or embargo < 0:
        return _empty_plan(CpcvStatus.INVALID_HORIZON, partition, n_test_groups)

    splits: list[CpcvSplit] = []
    for split_index, test_groups in enumerate(_combinations(n_groups, n_test_groups)):
        test_indices: list[int] = []
        for group in test_groups:
            test_indices.extend(partition.indices(group))
        test_indices.sort()
        spans = partition.spans(test_groups)
        if not spans:
            continue
        test_set = set(test_indices)
        candidates = [index for index in range(n_samples) if index not in test_set]
        purged = purge_train_indices(
            candidate_indices=candidates,
            test_spans=spans,
            label_horizon=label_horizon,
            embargo=embargo,
        )
        splits.append(
            CpcvSplit(
                split_index=split_index,
                test_groups=test_groups,
                train_indices=purged.train_indices,
                test_indices=tuple(test_indices),
                purged_count=purged.purged_count,
                embargoed_count=purged.embargoed_count,
                leaked_count=purged.leaked_count,
            )
        )
        if purged.status is PurgeStatus.EMPTY_TRAIN:
            continue

    if not splits or all(not split.train_indices for split in splits):
        return _empty_plan(CpcvStatus.ALL_SPLITS_EMPTY, partition, n_test_groups)

    return CpcvPlan(
        status=CpcvStatus.OK,
        partition=partition,
        n_test_groups=n_test_groups,
        splits=tuple(splits),
        n_paths=path_count(n_groups, n_test_groups),
    )


class PathStatus(StrEnum):
    """Typed outcome for CPCV path reassembly."""

    OK = "ok"
    INVALID_PLAN = "invalid_plan"
    NO_RETURNS = "no_returns"
    INCOMPLETE_COVERAGE = "incomplete_coverage"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"


@dataclass(frozen=True, slots=True)
class BacktestPath:
    """One complete backtest timeline assembled from ``N`` out-of-sample blocks."""

    path_index: int
    blocks: tuple[tuple[int, int], ...]
    returns: tuple[float, ...]

    @property
    def sharpe(self) -> float | None:
        if len(self.returns) < 2:
            return None
        mean = sum(self.returns) / len(self.returns)
        variance = sum((value - mean) ** 2 for value in self.returns) / (len(self.returns) - 1)
        if variance <= 0.0:
            return None
        return mean / math.sqrt(variance)

    @property
    def groups(self) -> tuple[int, ...]:
        return tuple(group for group, _ in self.blocks)

    def to_payload(self) -> dict[str, object]:
        return {
            "path_index": int(self.path_index),
            "blocks": [[int(group), int(split)] for group, split in self.blocks],
            "n_observations": len(self.returns),
            "sharpe": None if self.sharpe is None else float(self.sharpe),
        }


@dataclass(frozen=True, slots=True)
class PathDistribution:
    """Native per-period Sharpe distribution across all reassembled CPCV paths."""

    status: PathStatus
    paths: tuple[BacktestPath, ...]
    expected_paths: int
    missing_blocks: int

    @property
    def is_ok(self) -> bool:
        return self.status is PathStatus.OK

    @property
    def sharpes(self) -> tuple[float, ...]:
        return tuple(sorted(path.sharpe for path in self.paths if path.sharpe is not None))

    @property
    def n_paths(self) -> int:
        return len(self.sharpes)

    @property
    def path_sharpe_mean(self) -> float | None:
        values = self.sharpes
        return sum(values) / len(values) if values else None

    @property
    def path_sharpe_median(self) -> float | None:
        values = self.sharpes
        if not values:
            return None
        middle = len(values) // 2
        if len(values) % 2 == 1:
            return values[middle]
        return (values[middle - 1] + values[middle]) / 2.0

    @property
    def path_sharpe_std(self) -> float | None:
        values = self.sharpes
        if len(values) < 2:
            return None
        mean = sum(values) / len(values)
        return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))

    @property
    def negative_fraction(self) -> float | None:
        values = self.sharpes
        if not values:
            return None
        return sum(1 for value in values if value < 0.0) / len(values)

    def percentile_of(self, value: float) -> float | None:
        values = self.sharpes
        if not values:
            return None
        return sum(1 for entry in values if entry < value) / len(values) * 100.0

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "n_paths": int(self.n_paths),
            "expected_paths": int(self.expected_paths),
            "missing_blocks": int(self.missing_blocks),
            "path_sharpe_mean": _opt_float(self.path_sharpe_mean),
            "path_sharpe_median": _opt_float(self.path_sharpe_median),
            "path_sharpe_std": _opt_float(self.path_sharpe_std),
            "negative_fraction": _opt_float(self.negative_fraction),
        }


def _empty_dist(status: PathStatus, expected: int, missing: int) -> PathDistribution:
    return PathDistribution(
        status=status,
        paths=(),
        expected_paths=expected,
        missing_blocks=missing,
    )


def _collect_blocks(
    plan: CpcvPlan,
    split_returns: Mapping[tuple[int, int], Sequence[float]],
) -> tuple[dict[int, list[tuple[int, int]]], int]:
    by_group: dict[int, list[int]] = {}
    for split in plan.splits:
        for group in split.test_groups:
            by_group.setdefault(group, []).append(split.split_index)
    builders: dict[int, list[tuple[int, int]]] = {index: [] for index in range(plan.n_paths)}
    missing = 0
    for group in range(plan.partition.n_groups):
        for path_index, split_index in enumerate(by_group.get(group, [])):
            if path_index >= plan.n_paths:
                continue
            if (split_index, group) not in split_returns:
                missing += 1
                continue
            builders[path_index].append((group, split_index))
    return builders, missing


def assemble_paths(
    plan: CpcvPlan,
    split_returns: Mapping[tuple[int, int], Sequence[float]],
    *,
    min_observations: int = _MIN_PATH_OBSERVATIONS,
) -> PathDistribution:
    """Reassemble ``phi`` complete backtest paths from ``(split_index, group)`` returns."""
    if plan.status is not CpcvStatus.OK:
        return _empty_dist(PathStatus.INVALID_PLAN, plan.n_paths, 0)
    if not split_returns:
        return _empty_dist(PathStatus.NO_RETURNS, plan.n_paths, 0)

    n_groups = plan.partition.n_groups
    builders, missing = _collect_blocks(plan, split_returns)
    paths: list[BacktestPath] = []
    for path_index in sorted(builders):
        blocks = tuple(sorted(builders[path_index]))
        if len(blocks) != n_groups:
            continue
        returns: list[float] = []
        for group, split_index in blocks:
            returns.extend(float(value) for value in split_returns[(split_index, group)])
        paths.append(BacktestPath(path_index=path_index, blocks=blocks, returns=tuple(returns)))

    if missing or len(paths) != plan.n_paths:
        return PathDistribution(
            status=PathStatus.INCOMPLETE_COVERAGE,
            paths=tuple(paths),
            expected_paths=plan.n_paths,
            missing_blocks=missing,
        )
    if any(len(path.returns) < min_observations for path in paths):
        return PathDistribution(
            status=PathStatus.INSUFFICIENT_OBSERVATIONS,
            paths=tuple(paths),
            expected_paths=plan.n_paths,
            missing_blocks=0,
        )
    return PathDistribution(
        status=PathStatus.OK,
        paths=tuple(paths),
        expected_paths=plan.n_paths,
        missing_blocks=0,
    )


__all__ = [
    "BacktestPath",
    "CpcvPlan",
    "CpcvSplit",
    "CpcvStatus",
    "GroupPartition",
    "GroupStatus",
    "PathDistribution",
    "PathStatus",
    "PurgeResult",
    "PurgeStatus",
    "assemble_paths",
    "build_cpcv_plan",
    "count_label_leakage",
    "partition_contiguous",
    "path_count",
    "purge_train_indices",
]
