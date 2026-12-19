"""Online drift monitoring: mean shift, DDM error rate, attribution, lag & paired residuals.

Pure-Python module composing ``core.statistics.{quantile, sample_mean, sample_variance_ddof,
welch_z}``:
- ``scan_mean_shift`` / ``mean_shift_false_alarm_rate`` replay two adjacent fixed windows
  with cooldown suppression.
- ``scan_error_rate`` / ``error_rate_false_alarm_rate`` expose DDM's explicit
  ``reset_on_drift`` and rolling ``window`` controls.
- ``attribute_shortfall`` / ``hypergeometric_upper_tail`` / ``implausibility_signature``
  separate technical pipeline breaks from statistical decay and keep ``UNATTRIBUTABLE``
  when provenance fingerprints are unknown.
- ``lag_profile`` reports signed lead/lag paired with recall, precision, and unmatched counts.
- ``paired_residuals`` joins predictions and outcomes strictly by observation key.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.statistics import (
    quantile,
    sample_mean,
    sample_variance_ddof,
    welch_z,
)

DEFAULT_WINDOW: Final[int] = 21
DEFAULT_SENSITIVITY: Final[float] = 1.4
DEFAULT_MIN_SAMPLES: Final[int] = 20
DEFAULT_WARNING_LEVEL: Final[float] = 1.5
DEFAULT_DRIFT_LEVEL: Final[float] = 2.0
_MIN_VARIANCE: Final[float] = 1e-12
DEFAULT_CONCENTRATION_ALPHA: Final[float] = 0.01
_RESCALE_MIN_FACTOR: Final[float] = 2.0
_RESCALE_AGREEMENT: Final[float] = 0.05
DEFAULT_MATCH_HORIZON: Final[int] = 21


def _opt_float(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


class ShiftStatus(StrEnum):
    """Typed outcome for two-window Welch mean-shift scanning."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_WINDOW = "invalid_window"
    INVALID_SENSITIVITY = "invalid_sensitivity"
    INVALID_COOLDOWN = "invalid_cooldown"


@dataclass(frozen=True, slots=True)
class ShiftAlert:
    """One mean-shift alert with signed direction."""

    index: int
    statistic: float
    prior_mean: float
    recent_mean: float

    @property
    def direction(self) -> int:
        return 1 if self.recent_mean >= self.prior_mean else -1

    def to_payload(self) -> dict[str, object]:
        return {
            "index": int(self.index),
            "statistic": float(self.statistic),
            "prior_mean": float(self.prior_mean),
            "recent_mean": float(self.recent_mean),
            "direction": int(self.direction),
        }


@dataclass(frozen=True, slots=True)
class ShiftScan:
    """Mean-shift scan alerts paired with detector configuration and warmup floor."""

    status: ShiftStatus
    alerts: tuple[ShiftAlert, ...]
    n_observations: int
    window: int
    sensitivity: float
    cooldown: int

    @property
    def is_ok(self) -> bool:
        return self.status is ShiftStatus.OK

    @property
    def first_alert_index(self) -> int | None:
        return self.alerts[0].index if self.alerts else None

    @property
    def warmup_observations(self) -> int:
        return 2 * self.window

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "alerts": [alert.to_payload() for alert in self.alerts],
            "n_alerts": len(self.alerts),
            "first_alert_index": self.first_alert_index,
            "n_observations": int(self.n_observations),
            "window": int(self.window),
            "sensitivity": float(self.sensitivity),
            "cooldown": int(self.cooldown),
            "warmup_observations": int(self.warmup_observations),
        }


def _shift_fault(*, window: int, sensitivity: float, cooldown: int) -> ShiftStatus | None:
    if window < 2:
        return ShiftStatus.INVALID_WINDOW
    if not math.isfinite(sensitivity) or sensitivity <= 0.0:
        return ShiftStatus.INVALID_SENSITIVITY
    if cooldown < 0:
        return ShiftStatus.INVALID_COOLDOWN
    return None


def _failed_shift(
    status: ShiftStatus,
    *,
    n_observations: int,
    window: int,
    sensitivity: float,
    cooldown: int,
) -> ShiftScan:
    return ShiftScan(status, (), n_observations, window, sensitivity, cooldown)


def scan_mean_shift(
    stream: Sequence[float],
    *,
    window: int = DEFAULT_WINDOW,
    sensitivity: float = DEFAULT_SENSITIVITY,
    cooldown: int = DEFAULT_WINDOW,
) -> ShiftScan:
    """Replay ``stream`` with two adjacent windows, Welch z-statistic, and cooldown."""
    fault = _shift_fault(window=window, sensitivity=sensitivity, cooldown=cooldown)
    if fault is not None:
        return _failed_shift(
            fault,
            n_observations=len(stream),
            window=window,
            sensitivity=sensitivity,
            cooldown=cooldown,
        )
    values = [float(v) for v in stream]
    if not values:
        return _failed_shift(
            ShiftStatus.EMPTY_INPUT,
            n_observations=0,
            window=window,
            sensitivity=sensitivity,
            cooldown=cooldown,
        )
    if any(not math.isfinite(v) for v in values):
        return _failed_shift(
            ShiftStatus.NON_FINITE_INPUT,
            n_observations=len(values),
            window=window,
            sensitivity=sensitivity,
            cooldown=cooldown,
        )
    alerts: list[ShiftAlert] = []
    suppressed_until = -1
    for end in range(2 * window, len(values) + 1):
        idx = end - 1
        if idx < suppressed_until:
            continue
        recent = values[end - window : end]
        prior = values[end - 2 * window : end - window]
        recent_mean, prior_mean = sample_mean(recent), sample_mean(prior)
        stat = welch_z(
            mean_a=recent_mean,
            variance_a=sample_variance_ddof(recent, ddof=1),
            count_a=len(recent),
            mean_b=prior_mean,
            variance_b=sample_variance_ddof(prior, ddof=1),
            count_b=len(prior),
        )
        if stat is None or abs(stat) < sensitivity:
            continue
        alerts.append(ShiftAlert(idx, stat, prior_mean, recent_mean))
        suppressed_until = idx + 1 + cooldown
    return ShiftScan(ShiftStatus.OK, tuple(alerts), len(values), window, sensitivity, cooldown)


def mean_shift_false_alarm_rate(
    *,
    window: int = DEFAULT_WINDOW,
    sensitivity: float = DEFAULT_SENSITIVITY,
    cooldown: int = DEFAULT_WINDOW,
    n_observations: int,
    n_trials: int = 200,
    seed: int = 0,
) -> float | None:
    """Measure alerts per observation on stationary Gaussian streams."""
    if _shift_fault(window=window, sensitivity=sensitivity, cooldown=cooldown):
        return None
    if n_observations < 2 * window or n_trials < 1:
        return None
    rng = random.Random(seed)
    alarms = 0
    for _ in range(n_trials):
        stream = [rng.gauss(0.0, 1.0) for _ in range(n_observations)]
        alarms += len(
            scan_mean_shift(
                stream, window=window, sensitivity=sensitivity, cooldown=cooldown
            ).alerts
        )
    return alarms / (n_trials * n_observations)


class DdmState(StrEnum):
    """DDM error-rate detector state."""

    NORMAL = "normal"
    WARNING = "warning"
    DRIFT = "drift"


class DdmStatus(StrEnum):
    """Typed outcome for DDM binary error-rate scanning."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    INVALID_LEVELS = "invalid_levels"
    INVALID_MIN_SAMPLES = "invalid_min_samples"
    INVALID_WINDOW = "invalid_window"


@dataclass(frozen=True, slots=True)
class DdmConfig:
    """DDM configuration exposing explicit ``reset_on_drift`` and rolling ``window``."""

    min_samples: int = DEFAULT_MIN_SAMPLES
    warning_level: float = DEFAULT_WARNING_LEVEL
    drift_level: float = DEFAULT_DRIFT_LEVEL
    reset_on_drift: bool = False
    window: int | None = None

    def to_payload(self) -> dict[str, object]:
        return {
            "min_samples": int(self.min_samples),
            "warning_level": float(self.warning_level),
            "drift_level": float(self.drift_level),
            "reset_on_drift": bool(self.reset_on_drift),
            "window": self.window,
        }


@dataclass(frozen=True, slots=True)
class DdmEvent:
    """One transition into warning or drift."""

    index: int
    state: DdmState
    error_rate: float
    threshold: float

    def to_payload(self) -> dict[str, object]:
        return {
            "index": int(self.index),
            "state": str(self.state),
            "error_rate": float(self.error_rate),
            "threshold": float(self.threshold),
        }


@dataclass(frozen=True, slots=True)
class DdmScan:
    """Binary error-rate scan events and summary rates."""

    status: DdmStatus
    events: tuple[DdmEvent, ...]
    final_state: DdmState
    n_observations: int
    n_errors: int
    config: DdmConfig

    @property
    def is_ok(self) -> bool:
        return self.status is DdmStatus.OK

    @property
    def first_drift_index(self) -> int | None:
        return next((e.index for e in self.events if e.state is DdmState.DRIFT), None)

    @property
    def observed_error_rate(self) -> float | None:
        return None if self.n_observations <= 0 else self.n_errors / self.n_observations

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "events": [e.to_payload() for e in self.events],
            "n_events": len(self.events),
            "first_drift_index": self.first_drift_index,
            "final_state": str(self.final_state),
            "n_observations": int(self.n_observations),
            "n_errors": int(self.n_errors),
            "observed_error_rate": _opt_float(self.observed_error_rate),
            "config": self.config.to_payload(),
        }


def _ddm_config_fault(config: DdmConfig) -> DdmStatus | None:
    if config.min_samples < 2:
        return DdmStatus.INVALID_MIN_SAMPLES
    levels = (config.warning_level, config.drift_level)
    if (
        any(not math.isfinite(v) or v <= 0.0 for v in levels)
        or config.warning_level > config.drift_level
    ):
        return DdmStatus.INVALID_LEVELS
    if config.window is not None and config.window < config.min_samples:
        return DdmStatus.INVALID_WINDOW
    return None


def scan_error_rate(stream: Sequence[bool], *, config: DdmConfig | None = None) -> DdmScan:
    """Replay a binary error stream using DDM with explicit baseline controls."""
    active = config or DdmConfig()
    fault = _ddm_config_fault(active)
    if fault is not None:
        return DdmScan(fault, (), DdmState.NORMAL, len(stream), 0, active)
    if not stream:
        return DdmScan(DdmStatus.EMPTY_INPUT, (), DdmState.NORMAL, 0, 0, active)
    errors: list[int] = []
    events: list[DdmEvent] = []
    best_sum = float("inf")
    best_spread = float("inf")
    state = DdmState.NORMAL
    for idx, obs in enumerate(stream):
        errors.append(1 if obs else 0)
        if len(errors) < active.min_samples:
            continue
        scoped = errors if active.window is None else errors[-active.window :]
        count = len(scoped)
        rate = sum(scoped) / count
        spread = math.sqrt(max(rate * (1.0 - rate) / count, _MIN_VARIANCE))
        current = rate + spread
        if current < best_sum:
            best_sum, best_spread = current, spread
        drift_thr = best_sum + active.drift_level * best_spread
        warn_thr = best_sum + active.warning_level * best_spread
        if current >= drift_thr:
            new_state, threshold = DdmState.DRIFT, drift_thr
        elif current >= warn_thr:
            new_state, threshold = DdmState.WARNING, warn_thr
        else:
            new_state, threshold = DdmState.NORMAL, warn_thr
        if new_state is not state and new_state is not DdmState.NORMAL:
            events.append(DdmEvent(idx, new_state, rate, threshold))
        state = new_state
        if new_state is DdmState.DRIFT and active.reset_on_drift:
            errors.clear()
            best_sum = float("inf")
            best_spread = float("inf")
            state = DdmState.NORMAL
    return DdmScan(
        DdmStatus.OK,
        tuple(events),
        state,
        len(stream),
        sum(1 for v in stream if v),
        active,
    )


def error_rate_false_alarm_rate(
    *,
    config: DdmConfig,
    base_rate: float,
    n_observations: int,
    n_trials: int = 200,
    seed: int = 0,
) -> float | None:
    """Measure DDM drift transitions per observation on stationary Bernoulli streams."""
    if not 0.0 < base_rate < 1.0 or n_observations < 2 or n_trials < 1:
        return None
    if _ddm_config_fault(config) is not None:
        return None
    rng = random.Random(seed)
    alarms = 0
    for _ in range(n_trials):
        stream = [rng.random() < base_rate for _ in range(n_observations)]
        alarms += sum(
            1 for e in scan_error_rate(stream, config=config).events if e.state is DdmState.DRIFT
        )
    return alarms / (n_trials * n_observations)


class ImplausibilitySignature(StrEnum):
    """Non-market data-shape signature indicating a producer or unit failure."""

    NONE = "none"
    CONSTANT = "constant"
    ALL_ZERO = "all_zero"
    EXACT_RESCALING = "exact_rescaling"


class Attribution(StrEnum):
    """Root-cause classification separating pipeline breaks from statistical decay."""

    TECHNICAL_DIVERGENCE = "technical_divergence"
    STATISTICAL_DECAY = "statistical_decay"
    UNATTRIBUTABLE = "unattributable"


class AttributionStatus(StrEnum):
    """Typed outcome for shortfall attribution."""

    OK = "ok"
    EMPTY_UNIVERSE = "empty_universe"
    NO_DRIFT = "no_drift"
    UNKNOWN_PRODUCER = "unknown_producer"
    INVALID_ALPHA = "invalid_alpha"


def hypergeometric_upper_tail(
    *,
    population: int,
    successes: int,
    draws: int,
    observed: int,
) -> float | None:
    """Exact hypergeometric upper tail ``P(X >= observed)``."""
    if population <= 0 or not 0 <= successes <= population:
        return None
    if not 0 <= draws <= population or not 0 <= observed <= draws:
        return None
    total = math.comb(population, draws)
    if total == 0:
        return None
    lower = max(observed, draws - (population - successes))
    upper = min(draws, successes)
    if lower > upper:
        return 0.0
    return (
        math.fsum(
            math.comb(successes, idx) * math.comb(population - successes, draws - idx)
            for idx in range(lower, upper + 1)
        )
        / total
    )


def implausibility_signature(
    *,
    reference: Sequence[float],
    current: Sequence[float],
) -> ImplausibilitySignature:
    """Classify constant, all-zero, or matched location+scale rescaling anomalies."""
    values = [float(v) for v in current]
    if not values or any(not math.isfinite(v) for v in values):
        return ImplausibilitySignature.NONE
    if all(v == 0.0 for v in values):
        return ImplausibilitySignature.ALL_ZERO
    spread = sample_variance_ddof(values, ddof=1) if len(values) > 1 else 0.0
    if spread <= 0.0:
        return ImplausibilitySignature.CONSTANT
    prior = [float(v) for v in reference]
    if len(prior) < 2 or any(not math.isfinite(v) for v in prior):
        return ImplausibilitySignature.NONE
    prior_spread = sample_variance_ddof(prior, ddof=1)
    prior_mean = sample_mean(prior)
    if prior_spread <= 0.0 or prior_mean == 0.0:
        return ImplausibilitySignature.NONE
    scale_ratio = math.sqrt(spread / prior_spread)
    location_ratio = sample_mean(values) / prior_mean
    if 1.0 / _RESCALE_MIN_FACTOR < scale_ratio < _RESCALE_MIN_FACTOR:
        return ImplausibilitySignature.NONE
    if abs(location_ratio - scale_ratio) > _RESCALE_AGREEMENT * abs(scale_ratio):
        return ImplausibilitySignature.NONE
    return ImplausibilitySignature.EXACT_RESCALING


@dataclass(frozen=True, slots=True)
class AttributionVerdict:
    """Attribution verdict preserving evidence fields and retrain guidance."""

    status: AttributionStatus
    verdict: Attribution
    reason: str
    implausible_series: tuple[tuple[str, ImplausibilitySignature], ...]
    fingerprint_changed: bool | None
    concentrated_producer: str | None
    concentration_p_value: float | None
    n_drifted: int
    n_universe: int
    concentration_alpha: float

    @property
    def is_ok(self) -> bool:
        return self.status is AttributionStatus.OK

    @property
    def is_technical(self) -> bool:
        return self.is_ok and self.verdict is Attribution.TECHNICAL_DIVERGENCE

    @property
    def retrain_is_the_right_response(self) -> bool:
        return self.is_ok and self.verdict is Attribution.STATISTICAL_DECAY

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "verdict": str(self.verdict),
            "reason": self.reason,
            "implausible_series": [
                {"series": name, "signature": str(sig)} for name, sig in self.implausible_series
            ],
            "fingerprint_changed": self.fingerprint_changed,
            "concentrated_producer": self.concentrated_producer,
            "concentration_p_value": _opt_float(self.concentration_p_value),
            "n_drifted": int(self.n_drifted),
            "n_universe": int(self.n_universe),
            "concentration_alpha": float(self.concentration_alpha),
            "is_technical": bool(self.is_technical),
            "retrain_is_the_right_response": bool(self.retrain_is_the_right_response),
        }


def _failed_attr(
    status: AttributionStatus,
    *,
    n_drifted: int,
    n_universe: int,
    alpha: float,
) -> AttributionVerdict:
    return AttributionVerdict(
        status,
        Attribution.UNATTRIBUTABLE,
        str(status),
        (),
        None,
        None,
        None,
        n_drifted,
        n_universe,
        alpha,
    )


def attribute_shortfall(
    *,
    drifted: Sequence[str],
    producer_of: Mapping[str, str],
    windows: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
    fingerprint_changed: bool | None = None,
    concentration_alpha: float = DEFAULT_CONCENTRATION_ALPHA,
) -> AttributionVerdict:
    """Attribute observed drift to technical divergence, statistical decay, or unknown."""
    if not producer_of:
        return _failed_attr(
            AttributionStatus.EMPTY_UNIVERSE,
            n_drifted=len(drifted),
            n_universe=0,
            alpha=concentration_alpha,
        )
    if not 0.0 < concentration_alpha < 1.0:
        return _failed_attr(
            AttributionStatus.INVALID_ALPHA,
            n_drifted=len(drifted),
            n_universe=len(producer_of),
            alpha=concentration_alpha,
        )
    if any(name not in producer_of for name in drifted):
        return _failed_attr(
            AttributionStatus.UNKNOWN_PRODUCER,
            n_drifted=len(drifted),
            n_universe=len(producer_of),
            alpha=concentration_alpha,
        )
    if not drifted:
        return _failed_attr(
            AttributionStatus.NO_DRIFT,
            n_drifted=0,
            n_universe=len(producer_of),
            alpha=concentration_alpha,
        )
    pairs = windows or {}
    implausible = tuple(
        (name, sig)
        for name in drifted
        if name in pairs
        and (sig := implausibility_signature(reference=pairs[name][0], current=pairs[name][1]))
        is not ImplausibilitySignature.NONE
    )
    counts: dict[str, int] = {}
    for name in drifted:
        prod = producer_of[name]
        counts[prod] = counts.get(prod, 0) + 1
    best_prod = max(counts, key=lambda key: counts[key])
    tail = hypergeometric_upper_tail(
        population=len(producer_of),
        successes=sum(1 for v in producer_of.values() if v == best_prod),
        draws=len(drifted),
        observed=counts[best_prod],
    )
    n_producers_hit = len({producer_of[name] for name in drifted})
    if implausible:
        verdict, reason = Attribution.TECHNICAL_DIVERGENCE, "implausible_value_signature"
    elif fingerprint_changed:
        verdict, reason = Attribution.TECHNICAL_DIVERGENCE, "fingerprint_changed"
    elif tail is not None and tail <= concentration_alpha:
        verdict, reason = Attribution.TECHNICAL_DIVERGENCE, "producer_concentration"
    elif fingerprint_changed is None:
        verdict, reason = Attribution.UNATTRIBUTABLE, "fingerprint_unknown"
    elif n_producers_hit >= 2:
        verdict, reason = Attribution.STATISTICAL_DECAY, "spans_producers"
    else:
        verdict, reason = Attribution.UNATTRIBUTABLE, "single_producer_not_concentrated"
    return AttributionVerdict(
        status=AttributionStatus.OK,
        verdict=verdict,
        reason=reason,
        implausible_series=implausible,
        fingerprint_changed=fingerprint_changed,
        concentrated_producer=best_prod,
        concentration_p_value=tail,
        n_drifted=len(drifted),
        n_universe=len(producer_of),
        concentration_alpha=concentration_alpha,
    )


class LagStatus(StrEnum):
    """Typed outcome for alert lead/lag profiling."""

    OK = "ok"
    NO_ALERTS = "no_alerts"
    NO_EVENTS = "no_events"
    INVALID_HORIZON = "invalid_horizon"


@dataclass(frozen=True, slots=True)
class LagProfile:
    """Signed lead/lag (``event - alert``) alongside recall and precision."""

    status: LagStatus
    lags: tuple[int, ...]
    n_alerts: int
    n_events: int
    unmatched_alerts: int
    missed_events: int
    match_horizon: int

    @property
    def is_ok(self) -> bool:
        return self.status is LagStatus.OK

    @property
    def median_lag(self) -> float | None:
        return None if not self.lags else quantile(sorted(float(v) for v in self.lags), 0.5)

    @property
    def leads(self) -> bool:
        median = self.median_lag
        return self.is_ok and median is not None and median > 0.0

    @property
    def recall(self) -> float | None:
        return None if self.n_events <= 0 else (self.n_events - self.missed_events) / self.n_events

    @property
    def precision(self) -> float | None:
        return (
            None if self.n_alerts <= 0 else (self.n_alerts - self.unmatched_alerts) / self.n_alerts
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "lags": [int(v) for v in self.lags],
            "median_lag": _opt_float(self.median_lag),
            "leads": bool(self.leads),
            "n_alerts": int(self.n_alerts),
            "n_events": int(self.n_events),
            "unmatched_alerts": int(self.unmatched_alerts),
            "missed_events": int(self.missed_events),
            "recall": _opt_float(self.recall),
            "precision": _opt_float(self.precision),
            "match_horizon": int(self.match_horizon),
        }


def lag_profile(
    *,
    alert_indices: Sequence[int],
    event_indices: Sequence[int],
    match_horizon: int = DEFAULT_MATCH_HORIZON,
) -> LagProfile:
    """Match events to nearest unused alert within ``match_horizon`` and report signed lags."""
    if match_horizon < 0:
        return LagProfile(
            LagStatus.INVALID_HORIZON,
            (),
            len(alert_indices),
            len(event_indices),
            len(alert_indices),
            len(event_indices),
            match_horizon,
        )
    alerts = sorted(int(v) for v in alert_indices)
    events = sorted(int(v) for v in event_indices)
    if not alerts:
        return LagProfile(LagStatus.NO_ALERTS, (), 0, len(events), 0, len(events), match_horizon)
    if not events:
        return LagProfile(LagStatus.NO_EVENTS, (), len(alerts), 0, len(alerts), 0, match_horizon)
    available = list(alerts)
    lags: list[int] = []
    missed = 0
    for event in events:
        candidates = [a for a in available if abs(event - a) <= match_horizon]
        if not candidates:
            missed += 1
            continue
        chosen = min(candidates, key=lambda alert, target=event: (abs(target - alert), -alert))
        available.remove(chosen)
        lags.append(event - chosen)
    return LagProfile(
        LagStatus.OK,
        tuple(lags),
        len(alerts),
        len(events),
        len(available),
        missed,
        match_horizon,
    )


class PairingStatus(StrEnum):
    """Typed outcome for keyed prediction/outcome residual pairing."""

    OK = "ok"
    NO_PREDICTIONS = "no_predictions"
    NO_OUTCOMES = "no_outcomes"
    NON_FINITE_INPUT = "non_finite_input"
    NO_OVERLAP = "no_overlap"


@dataclass(frozen=True, slots=True)
class PairedResiduals:
    """Key-joined residuals (``outcome - prediction``) with unmatched-key audits."""

    status: PairingStatus
    keys: tuple[str, ...]
    residuals: tuple[float, ...]
    n_predictions: int
    n_outcomes: int
    unmatched_predictions: tuple[str, ...]
    unmatched_outcomes: tuple[str, ...]

    @property
    def is_ok(self) -> bool:
        return self.status is PairingStatus.OK

    @property
    def match_fraction(self) -> float | None:
        larger = max(self.n_predictions, self.n_outcomes)
        return None if larger <= 0 else len(self.residuals) / larger

    @property
    def mean_residual(self) -> float | None:
        return None if not self.residuals else sample_mean(list(self.residuals))

    @property
    def root_mean_square(self) -> float | None:
        if not self.residuals:
            return None
        return math.sqrt(math.fsum(v * v for v in self.residuals) / len(self.residuals))

    @property
    def residual_stdev(self) -> float | None:
        if len(self.residuals) < 2:
            return None
        return math.sqrt(sample_variance_ddof(list(self.residuals), ddof=1))

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "n_paired": len(self.residuals),
            "n_predictions": int(self.n_predictions),
            "n_outcomes": int(self.n_outcomes),
            "match_fraction": _opt_float(self.match_fraction),
            "unmatched_predictions": list(self.unmatched_predictions),
            "unmatched_outcomes": list(self.unmatched_outcomes),
            "mean_residual": _opt_float(self.mean_residual),
            "root_mean_square": _opt_float(self.root_mean_square),
            "residual_stdev": _opt_float(self.residual_stdev),
        }


def paired_residuals(
    *,
    predictions: Mapping[str, float],
    outcomes: Mapping[str, float],
) -> PairedResiduals:
    """Compute ``outcome - prediction`` strictly over keys present in both mappings."""
    if not predictions:
        return PairedResiduals(PairingStatus.NO_PREDICTIONS, (), (), 0, len(outcomes), (), ())
    if not outcomes:
        return PairedResiduals(PairingStatus.NO_OUTCOMES, (), (), len(predictions), 0, (), ())
    if any(not math.isfinite(float(v)) for v in (*predictions.values(), *outcomes.values())):
        return PairedResiduals(
            PairingStatus.NON_FINITE_INPUT, (), (), len(predictions), len(outcomes), (), ()
        )
    shared = sorted(set(predictions) & set(outcomes))
    if not shared:
        return PairedResiduals(
            PairingStatus.NO_OVERLAP, (), (), len(predictions), len(outcomes), (), ()
        )
    return PairedResiduals(
        PairingStatus.OK,
        tuple(shared),
        tuple(float(outcomes[k]) - float(predictions[k]) for k in shared),
        len(predictions),
        len(outcomes),
        tuple(sorted(set(predictions) - set(outcomes))),
        tuple(sorted(set(outcomes) - set(predictions))),
    )


__all__ = [
    "DEFAULT_CONCENTRATION_ALPHA",
    "DEFAULT_DRIFT_LEVEL",
    "DEFAULT_MATCH_HORIZON",
    "DEFAULT_MIN_SAMPLES",
    "DEFAULT_SENSITIVITY",
    "DEFAULT_WARNING_LEVEL",
    "DEFAULT_WINDOW",
    "Attribution",
    "AttributionStatus",
    "AttributionVerdict",
    "DdmConfig",
    "DdmEvent",
    "DdmScan",
    "DdmState",
    "DdmStatus",
    "ImplausibilitySignature",
    "LagProfile",
    "LagStatus",
    "PairedResiduals",
    "PairingStatus",
    "ShiftAlert",
    "ShiftScan",
    "ShiftStatus",
    "attribute_shortfall",
    "error_rate_false_alarm_rate",
    "hypergeometric_upper_tail",
    "implausibility_signature",
    "lag_profile",
    "mean_shift_false_alarm_rate",
    "paired_residuals",
    "scan_error_rate",
    "scan_mean_shift",
]
