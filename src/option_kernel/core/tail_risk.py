"""Symbol-relative scenario severity, sigma-anchored shocks, and reverse stress testing.

Reuses ``core.tail_validation.TailSide`` and ``core.statistics`` primitives:
- ``scenario_severity`` maps a raw shock (e.g. ``-0.05``) to sigma multiples and
  same-side empirical tail frequency for that symbol's own return history.
- ``sigma_anchored_scenario`` inverts that mapping to a symbol-specific shock.
- ``reverse_stress`` verifies monotonicity across a shock bracket and bisects to
  the smallest shock that breaches a caller-supplied loss limit.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Final

from option_kernel.core.statistics import all_squarable, sample_mean, sample_variance_ddof
from option_kernel.core.tail_validation import TailSide

THRESHOLD_SOURCE_DEFAULT: Final[str] = "default"
MIN_SEVERITY_OBSERVATIONS: Final[int] = 60
DEFAULT_STRESS_PERCENTILE: Final[float] = 0.02
DEFAULT_MONOTONE_SAMPLES: Final[int] = 33
DEFAULT_MAX_ITERATIONS: Final[int] = 200
DEFAULT_TOLERANCE: Final[float] = 1e-9


def _opt_float(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


class SeverityStatus(StrEnum):
    """Typed outcome for scenario-severity evaluation."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    NON_FINITE_INPUT = "non_finite_input"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    DEGENERATE_SERIES = "degenerate_series"
    INVALID_SHOCK = "invalid_shock"
    MISSING_THRESHOLD_SOURCE = "missing_threshold_source"


@dataclass(frozen=True, slots=True)
class SeverityThresholds:
    """Partial-composable percentile and sigma-multiple stress thresholds."""

    stress_percentile: float | None = None
    min_sigma_multiple: float | None = None

    @property
    def effective_stress_percentile(self) -> float:
        return (
            DEFAULT_STRESS_PERCENTILE if self.stress_percentile is None else self.stress_percentile
        )

    @property
    def effective_min_sigma_multiple(self) -> float:
        return 2.0 if self.min_sigma_multiple is None else self.min_sigma_multiple

    def merged_with(self, override: SeverityThresholds) -> SeverityThresholds:
        changes = {
            name: value
            for name, value in (
                ("stress_percentile", override.stress_percentile),
                ("min_sigma_multiple", override.min_sigma_multiple),
            )
            if value is not None
        }
        return replace(self, **changes)


@dataclass(frozen=True, slots=True)
class SeverityPolicy:
    """Per-symbol / per-strategy severity threshold overrides with provenance."""

    default: SeverityThresholds
    by_symbol: dict[str, SeverityThresholds] | None = None
    by_strategy: dict[str, SeverityThresholds] | None = None

    def resolve(
        self,
        *,
        symbol: str | None = None,
        strategy: str | None = None,
    ) -> tuple[SeverityThresholds, str]:
        thresholds = self.default
        source = THRESHOLD_SOURCE_DEFAULT
        if symbol and self.by_symbol and symbol in self.by_symbol:
            thresholds = thresholds.merged_with(self.by_symbol[symbol])
            source = f"symbol:{symbol}"
        if strategy and self.by_strategy and strategy in self.by_strategy:
            thresholds = thresholds.merged_with(self.by_strategy[strategy])
            source = (
                f"strategy:{strategy}"
                if source == THRESHOLD_SOURCE_DEFAULT
                else f"{source}+strategy:{strategy}"
            )
        return thresholds, source


@dataclass(frozen=True, slots=True)
class ScenarioSeverity:
    """How severe a shock is against a symbol's own return distribution."""

    status: SeverityStatus
    shock: float
    tail_side: TailSide
    sigma_multiple: float | None
    empirical_percentile: float | None
    historical_occurrences: int
    n_observations: int
    stress_percentile: float
    min_sigma_multiple: float
    threshold_source: str

    @property
    def is_ok(self) -> bool:
        return self.status is SeverityStatus.OK

    @property
    def is_stressful(self) -> bool:
        return (
            self.is_ok
            and self.empirical_percentile is not None
            and self.sigma_multiple is not None
            and self.shock < 0.0
            and self.empirical_percentile <= self.stress_percentile
            and self.sigma_multiple <= -self.min_sigma_multiple
        )

    @property
    def expected_occurrences_per_year(self) -> float | None:
        if self.empirical_percentile is None or self.n_observations <= 0:
            return None
        return self.empirical_percentile * 252.0

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "shock": float(self.shock),
            "tail_side": str(self.tail_side),
            "sigma_multiple": _opt_float(self.sigma_multiple),
            "empirical_percentile": _opt_float(self.empirical_percentile),
            "expected_occurrences_per_year": _opt_float(self.expected_occurrences_per_year),
            "historical_occurrences": int(self.historical_occurrences),
            "n_observations": int(self.n_observations),
            "stress_percentile": float(self.stress_percentile),
            "min_sigma_multiple": float(self.min_sigma_multiple),
            "threshold_source": self.threshold_source,
            "is_stressful": bool(self.is_stressful),
        }


def _returns_fault(returns: Sequence[float], min_observations: int) -> SeverityStatus | None:
    if not returns:
        return SeverityStatus.EMPTY_INPUT
    if not all_squarable(returns):
        return SeverityStatus.NON_FINITE_INPUT
    if len(returns) < max(2, min_observations):
        return SeverityStatus.INSUFFICIENT_OBSERVATIONS
    return None


def _failed_severity(
    status: SeverityStatus,
    *,
    shock: float,
    n_observations: int,
    thresholds: SeverityThresholds,
    source: str,
) -> ScenarioSeverity:
    return ScenarioSeverity(
        status=status,
        shock=shock,
        tail_side=TailSide.DOWNSIDE if shock < 0.0 else TailSide.UPSIDE,
        sigma_multiple=None,
        empirical_percentile=None,
        historical_occurrences=0,
        n_observations=n_observations,
        stress_percentile=thresholds.effective_stress_percentile,
        min_sigma_multiple=thresholds.effective_min_sigma_multiple,
        threshold_source=source,
    )


def scenario_severity(
    *,
    shock: float,
    returns: Sequence[float],
    thresholds: SeverityThresholds | None = None,
    threshold_source: str = THRESHOLD_SOURCE_DEFAULT,
    min_observations: int = MIN_SEVERITY_OBSERVATIONS,
) -> ScenarioSeverity:
    """Measure how severe ``shock`` is against a symbol's own return history."""
    active = thresholds or SeverityThresholds()
    if thresholds is not None and threshold_source == THRESHOLD_SOURCE_DEFAULT:
        return _failed_severity(
            SeverityStatus.MISSING_THRESHOLD_SOURCE,
            shock=shock,
            n_observations=len(returns),
            thresholds=active,
            source=threshold_source,
        )
    fault = _returns_fault(returns, min_observations)
    if fault is not None:
        return _failed_severity(
            fault,
            shock=shock,
            n_observations=len(returns),
            thresholds=active,
            source=threshold_source,
        )
    if not math.isfinite(shock):
        return _failed_severity(
            SeverityStatus.INVALID_SHOCK,
            shock=shock,
            n_observations=len(returns),
            thresholds=active,
            source=threshold_source,
        )

    values = [float(value) for value in returns]
    variance = sample_variance_ddof(values, ddof=1)
    if variance <= 0.0:
        return _failed_severity(
            SeverityStatus.DEGENERATE_SERIES,
            shock=shock,
            n_observations=len(values),
            thresholds=active,
            source=threshold_source,
        )
    sigma = math.sqrt(variance)
    side = TailSide.DOWNSIDE if shock < 0.0 else TailSide.UPSIDE
    occurrences = (
        sum(1 for value in values if value <= shock)
        if side is TailSide.DOWNSIDE
        else sum(1 for value in values if value >= shock)
    )
    return ScenarioSeverity(
        status=SeverityStatus.OK,
        shock=shock,
        tail_side=side,
        sigma_multiple=(shock - sample_mean(values)) / sigma,
        empirical_percentile=occurrences / len(values),
        historical_occurrences=occurrences,
        n_observations=len(values),
        stress_percentile=active.effective_stress_percentile,
        min_sigma_multiple=active.effective_min_sigma_multiple,
        threshold_source=threshold_source,
    )


def sigma_anchored_scenario(*, target_sigmas: float, returns: Sequence[float]) -> float | None:
    """Return the shock corresponding to ``target_sigmas`` on ``returns``."""
    if not returns or not math.isfinite(target_sigmas):
        return None
    values = [float(value) for value in returns]
    if not all_squarable(values) or len(values) < 2:
        return None
    variance = sample_variance_ddof(values, ddof=1)
    if variance <= 0.0:
        return None
    return sample_mean(values) + target_sigmas * math.sqrt(variance)


class ReverseStatus(StrEnum):
    """Typed outcome for reverse stress-test inversion."""

    OK = "ok"
    INVALID_BRACKET = "invalid_bracket"
    INVALID_LIMIT = "invalid_limit"
    NON_FINITE_LOSS = "non_finite_loss"
    NON_MONOTONE = "non_monotone"
    ALREADY_BREACHED = "already_breached"
    NOT_BREACHED_IN_BRACKET = "not_breached_in_bracket"
    NOT_CONVERGED = "not_converged"


@dataclass(frozen=True, slots=True)
class ReverseStressResult:
    """Smallest shock inside ``bracket`` that breaches ``limit``."""

    status: ReverseStatus
    breach_shock: float | None
    loss_at_breach: float | None
    limit: float
    bracket: tuple[float, float]
    iterations: int
    severity: ScenarioSeverity | None

    @property
    def distance_to_breach_sigmas(self) -> float | None:
        if self.severity is None or not self.severity.is_ok:
            return None
        return self.severity.sigma_multiple

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "breach_shock": _opt_float(self.breach_shock),
            "loss_at_breach": _opt_float(self.loss_at_breach),
            "limit": float(self.limit),
            "bracket": [float(value) for value in self.bracket],
            "iterations": int(self.iterations),
            "distance_to_breach_sigmas": _opt_float(self.distance_to_breach_sigmas),
            "severity": self.severity.to_payload() if self.severity else None,
        }


def _failed_reverse(
    status: ReverseStatus,
    *,
    limit: float,
    bracket: tuple[float, float],
) -> ReverseStressResult:
    return ReverseStressResult(
        status=status,
        breach_shock=None,
        loss_at_breach=None,
        limit=limit,
        bracket=bracket,
        iterations=0,
        severity=None,
    )


def _sampled_losses(
    loss_at: Callable[[float], float],
    *,
    mild: float,
    severe: float,
    samples: int,
) -> list[float] | None:
    step = (severe - mild) / (samples - 1)
    values = [loss_at(mild + index * step) for index in range(samples)]
    if any(not math.isfinite(value) for value in values):
        return None
    return values


def _invertible_fault(
    loss_at: Callable[[float], float],
    *,
    limit: float,
    bracket: tuple[float, float],
    samples: int,
) -> ReverseStatus | None:
    mild, severe = bracket
    if not math.isfinite(limit) or limit <= 0.0:
        return ReverseStatus.INVALID_LIMIT
    if not (math.isfinite(mild) and math.isfinite(severe)) or mild == severe:
        return ReverseStatus.INVALID_BRACKET
    if samples < 3:
        return ReverseStatus.INVALID_BRACKET
    sampled = _sampled_losses(loss_at, mild=mild, severe=severe, samples=samples)
    if sampled is None:
        return ReverseStatus.NON_FINITE_LOSS
    if any(sampled[i] < sampled[i - 1] for i in range(1, len(sampled))):
        return ReverseStatus.NON_MONOTONE
    if sampled[0] >= limit:
        return ReverseStatus.ALREADY_BREACHED
    if sampled[-1] < limit:
        return ReverseStatus.NOT_BREACHED_IN_BRACKET
    return None


def _bisect(
    loss_at: Callable[[float], float],
    *,
    mild: float,
    severe: float,
    limit: float,
    tolerance: float,
    max_iterations: int,
) -> tuple[float, float, int, bool]:
    low, high = mild, severe
    iterations = 0
    while iterations < max_iterations and abs(high - low) > tolerance:
        middle = (low + high) / 2.0
        if loss_at(middle) >= limit:
            high = middle
        else:
            low = middle
        iterations += 1
    converged = abs(high - low) <= tolerance
    return high, loss_at(high), iterations, converged


def reverse_stress(
    *,
    loss_at: Callable[[float], float],
    limit: float,
    bracket: tuple[float, float],
    returns: Sequence[float] | None = None,
    thresholds: SeverityThresholds | None = None,
    threshold_source: str = THRESHOLD_SOURCE_DEFAULT,
    monotone_samples: int = DEFAULT_MONOTONE_SAMPLES,
    tolerance: float = DEFAULT_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> ReverseStressResult:
    """Solve for the smallest shock in ``bracket`` whose positive loss reaches ``limit``."""
    fault = _invertible_fault(loss_at, limit=limit, bracket=bracket, samples=monotone_samples)
    if fault is not None:
        return _failed_reverse(fault, limit=limit, bracket=bracket)

    shock, loss, iterations, converged = _bisect(
        loss_at,
        mild=bracket[0],
        severe=bracket[1],
        limit=limit,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
    if not converged:
        return _failed_reverse(ReverseStatus.NOT_CONVERGED, limit=limit, bracket=bracket)
    severity = (
        scenario_severity(
            shock=shock,
            returns=returns,
            thresholds=thresholds,
            threshold_source=threshold_source,
        )
        if returns is not None
        else None
    )
    return ReverseStressResult(
        status=ReverseStatus.OK,
        breach_shock=shock,
        loss_at_breach=loss,
        limit=limit,
        bracket=bracket,
        iterations=iterations,
        severity=severity,
    )


__all__ = [
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_MONOTONE_SAMPLES",
    "DEFAULT_STRESS_PERCENTILE",
    "DEFAULT_TOLERANCE",
    "MIN_SEVERITY_OBSERVATIONS",
    "THRESHOLD_SOURCE_DEFAULT",
    "ReverseStatus",
    "ReverseStressResult",
    "ScenarioSeverity",
    "SeverityPolicy",
    "SeverityStatus",
    "SeverityThresholds",
    "TailSide",
    "reverse_stress",
    "scenario_severity",
    "sigma_anchored_scenario",
]
