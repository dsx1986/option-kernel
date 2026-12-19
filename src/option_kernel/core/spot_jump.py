"""Intraday spot-jump pure-function severity classifier and batch recompute trigger.

Evaluates each ``SpotPriceSample`` against ordered decimal absolute-move bands
(``warn <= strong <= critical``) and aggregates batches into a single
``should_recompute_stress`` flag. Invalid samples or disabled thresholds never
raise and never trigger stress recomputation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Final


class SpotJumpSeverity(StrEnum):
    """Severity ladder evaluated on ``abs(pct_move)``."""

    NONE = "none"
    WARN = "warn"
    STRONG = "strong"
    CRITICAL = "critical"
    INVALID = "invalid"


class SpotJumpStatus(StrEnum):
    """Typed outcome for single-sample and batch spot-jump checks."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    INVALID_INPUT = "invalid_input"
    DISABLED = "disabled"


class SpotJumpDirection(StrEnum):
    """Signed direction of the spot move relative to ``reference_price``."""

    UP = "up"
    DOWN = "down"
    FLAT = "flat"


REASON_OK: Final[str] = "ok"
REASON_EMPTY_INPUT: Final[str] = "empty_input"
REASON_DISABLED: Final[str] = "disabled"
REASON_INVALID_SYMBOL: Final[str] = "invalid_symbol"
REASON_INVALID_PRICE: Final[str] = "invalid_price"
REASON_INVALID_REFERENCE: Final[str] = "invalid_reference_price"
REASON_INVALID_OBSERVED_AT: Final[str] = "invalid_observed_at"
REASON_INVALID_THRESHOLDS: Final[str] = "invalid_thresholds"
REASON_THRESHOLD_NONE: Final[str] = "below_warn_threshold"
REASON_THRESHOLD_WARN: Final[str] = "warn_threshold_crossed"
REASON_THRESHOLD_STRONG: Final[str] = "strong_threshold_crossed"
REASON_THRESHOLD_CRITICAL: Final[str] = "critical_threshold_crossed"
REASON_INVALID_INPUT_BATCH: Final[str] = "all_samples_invalid"

_SEVERITY_RANK: Final[Mapping[SpotJumpSeverity, int]] = {
    SpotJumpSeverity.NONE: 0,
    SpotJumpSeverity.WARN: 1,
    SpotJumpSeverity.STRONG: 2,
    SpotJumpSeverity.CRITICAL: 3,
    SpotJumpSeverity.INVALID: -1,
}


@dataclass(frozen=True, slots=True)
class SpotPriceSample:
    """Caller-supplied intraday spot price observation vs. a reference price."""

    symbol: str
    price: float
    reference_price: float
    observed_at_utc: datetime
    reference_kind: str = "prev_close"


@dataclass(frozen=True, slots=True)
class SpotJumpThresholds:
    """Monotonic decimal absolute-move bands (``warn <= strong <= critical``)."""

    warn_abs_pct: float = 0.01
    strong_abs_pct: float = 0.02
    critical_abs_pct: float = 0.05
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class SpotJumpResult:
    """Per-sample spot-jump evaluation outcome."""

    status: SpotJumpStatus
    severity: SpotJumpSeverity
    reason_code: str
    symbol: str
    pct_move: float | None
    direction: SpotJumpDirection
    observed_at_utc: datetime | None
    notes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class SpotJumpBatchResult:
    """Batch aggregation carrying a single ``should_recompute_stress`` trigger."""

    status: SpotJumpStatus
    reason_code: str
    per_symbol: Mapping[str, SpotJumpResult]
    should_recompute_stress: bool
    worst_severity: SpotJumpSeverity
    worst_symbol: str | None
    evaluated_count: int
    invalid_count: int


DEFAULT_SPOT_JUMP_THRESHOLDS: Final[SpotJumpThresholds] = SpotJumpThresholds()


def _thresholds_invalid_reason(thresholds: SpotJumpThresholds) -> str | None:
    warn = thresholds.warn_abs_pct
    strong = thresholds.strong_abs_pct
    critical = thresholds.critical_abs_pct
    if any(not math.isfinite(v) or v <= 0.0 for v in (warn, strong, critical)):
        return REASON_INVALID_THRESHOLDS
    if not warn <= strong <= critical:
        return REASON_INVALID_THRESHOLDS
    return None


def _sample_invalid_reason(sample: SpotPriceSample) -> str | None:
    if not sample.symbol.strip():
        return REASON_INVALID_SYMBOL
    price = float(sample.price)
    if not math.isfinite(price) or price <= 0.0:
        return REASON_INVALID_PRICE
    reference = float(sample.reference_price)
    if not math.isfinite(reference) or reference <= 0.0:
        return REASON_INVALID_REFERENCE
    return None


def _classify_severity(
    *,
    abs_pct: float,
    thresholds: SpotJumpThresholds,
) -> tuple[SpotJumpSeverity, str]:
    if abs_pct >= thresholds.critical_abs_pct:
        return SpotJumpSeverity.CRITICAL, REASON_THRESHOLD_CRITICAL
    if abs_pct >= thresholds.strong_abs_pct:
        return SpotJumpSeverity.STRONG, REASON_THRESHOLD_STRONG
    if abs_pct >= thresholds.warn_abs_pct:
        return SpotJumpSeverity.WARN, REASON_THRESHOLD_WARN
    return SpotJumpSeverity.NONE, REASON_THRESHOLD_NONE


def _direction_of(pct_move: float) -> SpotJumpDirection:
    if pct_move > 0.0:
        return SpotJumpDirection.UP
    if pct_move < 0.0:
        return SpotJumpDirection.DOWN
    return SpotJumpDirection.FLAT


def _invalid_result(*, sample: SpotPriceSample, reason_code: str) -> SpotJumpResult:
    return SpotJumpResult(
        status=SpotJumpStatus.INVALID_INPUT,
        severity=SpotJumpSeverity.INVALID,
        reason_code=reason_code,
        symbol=sample.symbol,
        pct_move=None,
        direction=SpotJumpDirection.FLAT,
        observed_at_utc=sample.observed_at_utc,
        notes=(reason_code,),
    )


def _disabled_result(*, sample: SpotPriceSample) -> SpotJumpResult:
    return SpotJumpResult(
        status=SpotJumpStatus.DISABLED,
        severity=SpotJumpSeverity.NONE,
        reason_code=REASON_DISABLED,
        symbol=sample.symbol,
        pct_move=None,
        direction=SpotJumpDirection.FLAT,
        observed_at_utc=sample.observed_at_utc,
    )


def evaluate_intraday_spot_jump(
    *,
    sample: SpotPriceSample,
    thresholds: SpotJumpThresholds = DEFAULT_SPOT_JUMP_THRESHOLDS,
) -> SpotJumpResult:
    """Classify one intraday spot tick into a severity band without raising."""
    if not thresholds.enabled:
        return _disabled_result(sample=sample)
    invalid_thresholds_reason = _thresholds_invalid_reason(thresholds)
    if invalid_thresholds_reason is not None:
        return _invalid_result(sample=sample, reason_code=invalid_thresholds_reason)
    invalid_sample_reason = _sample_invalid_reason(sample)
    if invalid_sample_reason is not None:
        return _invalid_result(sample=sample, reason_code=invalid_sample_reason)

    pct_move = (float(sample.price) - float(sample.reference_price)) / float(sample.reference_price)
    severity, reason_code = _classify_severity(abs_pct=abs(pct_move), thresholds=thresholds)
    return SpotJumpResult(
        status=SpotJumpStatus.OK,
        severity=severity,
        reason_code=reason_code,
        symbol=sample.symbol,
        pct_move=pct_move,
        direction=_direction_of(pct_move),
        observed_at_utc=sample.observed_at_utc,
    )


def _empty_batch(*, reason_code: str, status: SpotJumpStatus) -> SpotJumpBatchResult:
    return SpotJumpBatchResult(
        status=status,
        reason_code=reason_code,
        per_symbol={},
        should_recompute_stress=False,
        worst_severity=SpotJumpSeverity.NONE,
        worst_symbol=None,
        evaluated_count=0,
        invalid_count=0,
    )


def _merge_per_symbol(*, current: dict[str, SpotJumpResult], result: SpotJumpResult) -> None:
    existing = current.get(result.symbol)
    if existing is None:
        current[result.symbol] = result
        return
    new_rank = _SEVERITY_RANK[result.severity]
    old_rank = _SEVERITY_RANK[existing.severity]
    if new_rank > old_rank:
        current[result.symbol] = result
        return
    if new_rank < old_rank:
        return
    new_ts = result.observed_at_utc
    old_ts = existing.observed_at_utc
    if new_ts is None or old_ts is None:
        return
    if new_ts > old_ts:
        current[result.symbol] = result


def evaluate_intraday_spot_jump_batch(
    *,
    samples: Sequence[SpotPriceSample],
    thresholds: SpotJumpThresholds = DEFAULT_SPOT_JUMP_THRESHOLDS,
    recompute_min_severity: SpotJumpSeverity = SpotJumpSeverity.STRONG,
) -> SpotJumpBatchResult:
    """Aggregate multi-symbol classifications into a stress-recompute trigger."""
    if not samples:
        return _empty_batch(reason_code=REASON_EMPTY_INPUT, status=SpotJumpStatus.EMPTY_INPUT)
    if not thresholds.enabled:
        return _empty_batch(reason_code=REASON_DISABLED, status=SpotJumpStatus.DISABLED)
    if _thresholds_invalid_reason(thresholds) is not None:
        return SpotJumpBatchResult(
            status=SpotJumpStatus.INVALID_INPUT,
            reason_code=REASON_INVALID_THRESHOLDS,
            per_symbol={},
            should_recompute_stress=False,
            worst_severity=SpotJumpSeverity.NONE,
            worst_symbol=None,
            evaluated_count=0,
            invalid_count=len(samples),
        )

    per_symbol: dict[str, SpotJumpResult] = {}
    evaluated_count = 0
    invalid_count = 0
    worst_severity = SpotJumpSeverity.NONE
    worst_symbol: str | None = None
    worst_rank = _SEVERITY_RANK[SpotJumpSeverity.NONE]

    for sample in samples:
        result = evaluate_intraday_spot_jump(sample=sample, thresholds=thresholds)
        evaluated_count += 1
        if result.severity is SpotJumpSeverity.INVALID:
            invalid_count += 1
            _merge_per_symbol(current=per_symbol, result=result)
            continue
        _merge_per_symbol(current=per_symbol, result=result)
        rank = _SEVERITY_RANK[result.severity]
        if rank > worst_rank:
            worst_rank = rank
            worst_severity = result.severity
            worst_symbol = result.symbol

    if evaluated_count > 0 and invalid_count == evaluated_count:
        return SpotJumpBatchResult(
            status=SpotJumpStatus.INVALID_INPUT,
            reason_code=REASON_INVALID_INPUT_BATCH,
            per_symbol=per_symbol,
            should_recompute_stress=False,
            worst_severity=SpotJumpSeverity.NONE,
            worst_symbol=None,
            evaluated_count=evaluated_count,
            invalid_count=invalid_count,
        )

    min_rank = _SEVERITY_RANK.get(recompute_min_severity, _SEVERITY_RANK[SpotJumpSeverity.STRONG])
    should_recompute_stress = worst_rank >= min_rank and worst_rank > 0
    return SpotJumpBatchResult(
        status=SpotJumpStatus.OK,
        reason_code=REASON_OK,
        per_symbol=per_symbol,
        should_recompute_stress=should_recompute_stress,
        worst_severity=worst_severity,
        worst_symbol=worst_symbol,
        evaluated_count=evaluated_count,
        invalid_count=invalid_count,
    )


__all__ = [
    "DEFAULT_SPOT_JUMP_THRESHOLDS",
    "REASON_DISABLED",
    "REASON_EMPTY_INPUT",
    "REASON_INVALID_INPUT_BATCH",
    "REASON_INVALID_OBSERVED_AT",
    "REASON_INVALID_PRICE",
    "REASON_INVALID_REFERENCE",
    "REASON_INVALID_SYMBOL",
    "REASON_INVALID_THRESHOLDS",
    "REASON_OK",
    "REASON_THRESHOLD_CRITICAL",
    "REASON_THRESHOLD_NONE",
    "REASON_THRESHOLD_STRONG",
    "REASON_THRESHOLD_WARN",
    "SpotJumpBatchResult",
    "SpotJumpDirection",
    "SpotJumpResult",
    "SpotJumpSeverity",
    "SpotJumpStatus",
    "SpotJumpThresholds",
    "SpotPriceSample",
    "evaluate_intraday_spot_jump",
    "evaluate_intraday_spot_jump_batch",
]
