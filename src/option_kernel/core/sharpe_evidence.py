"""Typed Sharpe unit discipline, HAC variance, PBO, MinTRL, PSR (2025), and unit-safe DSR.

Composes ``core.pricing.norm_cdf``, ``core.statistics`` moments/quantiles, and
``core.tail_risk.THRESHOLD_SOURCE_DEFAULT`` without colliding with the scalar
``core.statistics.deflated_sharpe_ratio`` API:
- ``SharpeObservation`` enforces native (per-period) units at the type boundary.
- ``EvidenceProvenance`` records full recompute recipes for trial/variance sources.
- ``newey_west_standard_error`` provides Bartlett-kernel HAC standard errors.
- ``sharpe_estimator_variance`` supports both ``BAILEY_2014`` and autocorrelation-
  corrected ``LOPEZ_DE_PRADO_2025`` with tabulated ``sqrt(V[max])`` rescaling.
- ``compute_pbo`` computes CSCV Probability of Backtest Overfitting.
- ``minimum_track_record_length`` returns exact sample deficits or ``None``.
- ``probabilistic_sharpe`` and ``deflated_sharpe_observed`` evaluate native-unit
  skill probabilities without silent annualization mismatch.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.pricing import norm_cdf
from option_kernel.core.statistics import (
    normal_ppf,
    sample_excess_kurtosis,
    sample_mean,
    sample_skewness,
    sample_variance_ddof,
)
from option_kernel.core.tail_risk import THRESHOLD_SOURCE_DEFAULT

NORMAL_KURTOSIS: Final[float] = 3.0
NOT_APPLICABLE: Final[str] = "n/a"
EULER_MASCHERONI: Final[float] = 0.5772156649015329
DEFAULT_TRACK_CONFIDENCE: Final[float] = 0.95
MIN_PSR_OBSERVATIONS: Final[int] = 5
_MIN_PERIODS_PER_YEAR: Final[float] = 1e-9
_MIN_VARIANCE_TERM: Final[float] = 1e-12
_MIN_STRATEGIES: Final[int] = 2
_MIN_MOMENT_SAMPLES: Final[int] = 3
_MAX_ABS_AUTOCORRELATION: Final[float] = 0.999


class TrialCountSource(StrEnum):
    """Provenance of the trial count ``N`` used in multiple-testing corrections."""

    DECLARED = "declared"
    EFFECTIVE_RANK = "effective_rank"
    MARCHENKO_PASTUR = "marchenko_pastur"


class VarianceTrialsSource(StrEnum):
    """Provenance of the across-trial Sharpe variance ``V``."""

    MEASURED = "measured"
    DECLARED = "declared"
    NOISE_ONLY = "noise_only"


@dataclass(frozen=True, slots=True)
class EvidenceProvenance:
    """Complete recompute recipe attached to Sharpe evidence outputs."""

    statistic: str
    n_trials: int
    n_trials_source: TrialCountSource
    n_observations: int
    sample_unit: str
    periods_per_year: float
    variance_trials_source: VarianceTrialsSource | str = NOT_APPLICABLE
    threshold_source: str = THRESHOLD_SOURCE_DEFAULT

    def to_payload(self) -> dict[str, object]:
        return {
            "statistic": self.statistic,
            "n_trials": int(self.n_trials),
            "n_trials_source": str(self.n_trials_source),
            "n_observations": int(self.n_observations),
            "sample_unit": self.sample_unit,
            "periods_per_year": float(self.periods_per_year),
            "variance_trials_source": str(self.variance_trials_source),
            "threshold_source": self.threshold_source,
        }


class SharpeObservationStatus(StrEnum):
    """Typed construction outcome for ``SharpeObservation``."""

    OK = "ok"
    INVALID_VALUE = "invalid_value"
    INVALID_OBSERVATIONS = "invalid_observations"
    INVALID_PERIODS_PER_YEAR = "invalid_periods_per_year"
    INVALID_MOMENTS = "invalid_moments"


@dataclass(frozen=True, slots=True)
class SharpeObservation:
    """Per-period Sharpe ratio tagged with sample count, unit, and shape moments."""

    value: float
    n_observations: int
    periods_per_year: float
    sample_unit: str = "period_return"
    skewness: float = 0.0
    excess_kurtosis: float = 0.0
    status: SharpeObservationStatus = SharpeObservationStatus.OK

    @property
    def is_ok(self) -> bool:
        return self.status is SharpeObservationStatus.OK

    @property
    def annualized(self) -> float:
        return self.value * math.sqrt(self.periods_per_year)

    def to_payload(self) -> dict[str, object]:
        return {
            "value_native": float(self.value),
            "value_annualized": float(self.annualized) if self.is_ok else None,
            "n_observations": int(self.n_observations),
            "periods_per_year": float(self.periods_per_year),
            "sample_unit": self.sample_unit,
            "skewness": float(self.skewness),
            "excess_kurtosis": float(self.excess_kurtosis),
            "status": str(self.status),
        }


def _invalid_obs(status: SharpeObservationStatus) -> SharpeObservation:
    return SharpeObservation(value=0.0, n_observations=0, periods_per_year=1.0, status=status)


def _validate_obs(
    *,
    value: float,
    n_observations: int,
    periods_per_year: float,
    skewness: float,
    excess_kurtosis: float,
) -> SharpeObservationStatus:
    if not math.isfinite(value):
        return SharpeObservationStatus.INVALID_VALUE
    if n_observations < 2:
        return SharpeObservationStatus.INVALID_OBSERVATIONS
    if not math.isfinite(periods_per_year) or periods_per_year <= _MIN_PERIODS_PER_YEAR:
        return SharpeObservationStatus.INVALID_PERIODS_PER_YEAR
    if not (math.isfinite(skewness) and math.isfinite(excess_kurtosis)):
        return SharpeObservationStatus.INVALID_MOMENTS
    return SharpeObservationStatus.OK


def native_sharpe(
    *,
    value: float,
    n_observations: int,
    periods_per_year: float,
    sample_unit: str = "period_return",
    skewness: float = 0.0,
    excess_kurtosis: float = 0.0,
) -> SharpeObservation:
    """Construct a ``SharpeObservation`` from a native per-period Sharpe."""
    status = _validate_obs(
        value=value,
        n_observations=n_observations,
        periods_per_year=periods_per_year,
        skewness=skewness,
        excess_kurtosis=excess_kurtosis,
    )
    if status is not SharpeObservationStatus.OK:
        return _invalid_obs(status)
    return SharpeObservation(
        value=float(value),
        n_observations=int(n_observations),
        periods_per_year=float(periods_per_year),
        sample_unit=sample_unit,
        skewness=float(skewness),
        excess_kurtosis=float(excess_kurtosis),
    )


def annualized_sharpe(
    *,
    value: float,
    n_observations: int,
    periods_per_year: float,
    sample_unit: str = "period_return",
    skewness: float = 0.0,
    excess_kurtosis: float = 0.0,
) -> SharpeObservation:
    """Construct a native ``SharpeObservation`` by dividing down an annualized Sharpe."""
    status = _validate_obs(
        value=value,
        n_observations=n_observations,
        periods_per_year=periods_per_year,
        skewness=skewness,
        excess_kurtosis=excess_kurtosis,
    )
    if status is not SharpeObservationStatus.OK:
        return _invalid_obs(status)
    return SharpeObservation(
        value=float(value) / math.sqrt(float(periods_per_year)),
        n_observations=int(n_observations),
        periods_per_year=float(periods_per_year),
        sample_unit=sample_unit,
        skewness=float(skewness),
        excess_kurtosis=float(excess_kurtosis),
    )


def excess_kurtosis_from_raw(kurtosis: float) -> float:
    """Convert raw Pearson kurtosis to excess kurtosis (``kurtosis - 3.0``)."""
    return float(kurtosis) - NORMAL_KURTOSIS if math.isfinite(kurtosis) else float("nan")


class HacStatus(StrEnum):
    """Typed outcome for Newey-West HAC standard-error estimation."""

    OK = "ok"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    INVALID_LAG = "invalid_lag"
    NON_POSITIVE_VARIANCE = "non_positive_variance"


@dataclass(frozen=True, slots=True)
class HacResult:
    """Bartlett-kernel Newey-West HAC standard error of a sample mean."""

    status: HacStatus
    standard_error: float | None
    iid_standard_error: float | None
    inflation_ratio: float | None
    lag: int
    n_observations: int

    @property
    def is_ok(self) -> bool:
        return self.status is HacStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "standard_error": self.standard_error,
            "iid_standard_error": self.iid_standard_error,
            "inflation_ratio": self.inflation_ratio,
            "lag": int(self.lag),
            "n_observations": int(self.n_observations),
        }


def default_newey_west_lag(n_observations: int) -> int:
    """Return conventional ``floor(4 * (T / 100)^(2/9))`` bandwidth."""
    if n_observations < 2:
        return 0
    return max(0, int(4.0 * (n_observations / 100.0) ** (2.0 / 9.0)))


def newey_west_standard_error(
    values: Sequence[float],
    *,
    lag: int | None = None,
) -> HacResult:
    """Compute Bartlett-kernel HAC standard error of ``mean(values)``."""
    count = len(values)
    if count < 2:
        return HacResult(
            status=HacStatus.INSUFFICIENT_OBSERVATIONS,
            standard_error=None,
            iid_standard_error=None,
            inflation_ratio=None,
            lag=0,
            n_observations=count,
        )
    resolved_lag = default_newey_west_lag(count) if lag is None else int(lag)
    if resolved_lag < 0 or resolved_lag >= count:
        return HacResult(
            status=HacStatus.INVALID_LAG,
            standard_error=None,
            iid_standard_error=None,
            inflation_ratio=None,
            lag=resolved_lag,
            n_observations=count,
        )
    series = [float(value) for value in values]
    mean = sample_mean(series)
    deviations = [value - mean for value in series]
    gamma0 = math.fsum(d * d for d in deviations) / count
    if gamma0 <= 0.0:
        return HacResult(
            status=HacStatus.NON_POSITIVE_VARIANCE,
            standard_error=None,
            iid_standard_error=None,
            inflation_ratio=None,
            lag=resolved_lag,
            n_observations=count,
        )
    long_run = gamma0
    for offset in range(1, resolved_lag + 1):
        gamma = (
            math.fsum(deviations[idx] * deviations[idx - offset] for idx in range(offset, count))
            / count
        )
        weight = 1.0 - offset / (resolved_lag + 1.0)
        long_run += 2.0 * weight * gamma
    if long_run <= 0.0:
        return HacResult(
            status=HacStatus.NON_POSITIVE_VARIANCE,
            standard_error=None,
            iid_standard_error=None,
            inflation_ratio=None,
            lag=resolved_lag,
            n_observations=count,
        )
    hac_se = math.sqrt(long_run / count)
    iid_se = math.sqrt(gamma0 / count)
    return HacResult(
        status=HacStatus.OK,
        standard_error=hac_se,
        iid_standard_error=iid_se,
        inflation_ratio=hac_se / iid_se if iid_se > 0.0 else None,
        lag=resolved_lag,
        n_observations=count,
    )


class SharpeVarianceModel(StrEnum):
    """Published variance-of-Sharpe estimator convention."""

    BAILEY_2014 = "bailey_2014"
    LOPEZ_DE_PRADO_2025 = "lopez_de_prado_2025"


PSR_VARIANCE_MODEL: Final[SharpeVarianceModel] = SharpeVarianceModel.LOPEZ_DE_PRADO_2025

VARIANCE_RESCALING_FACTORS: Final[dict[int, float]] = {
    1: 1.00000,
    2: 0.82565,
    3: 0.74798,
    4: 0.70122,
    5: 0.66898,
    6: 0.64492,
    7: 0.62603,
    8: 0.61065,
    9: 0.59779,
    10: 0.58681,
    20: 0.52131,
    30: 0.49364,
    40: 0.47599,
    50: 0.46334,
    60: 0.45361,
    70: 0.44579,
    80: 0.43929,
    90: 0.43376,
    100: 0.42942,
}


def variance_rescaling_factor(n_trials: float) -> float:
    """Interpolate ``sqrt(V[max{X_k}])`` clamped outside ``[1, 100]``."""
    if not math.isfinite(n_trials) or n_trials <= 1.0:
        return VARIANCE_RESCALING_FACTORS[1]
    keys = sorted(VARIANCE_RESCALING_FACTORS)
    if n_trials >= keys[-1]:
        return VARIANCE_RESCALING_FACTORS[keys[-1]]
    rounded = round(n_trials)
    if abs(n_trials - rounded) < 1e-12 and rounded in VARIANCE_RESCALING_FACTORS:
        return VARIANCE_RESCALING_FACTORS[rounded]
    for lower, upper in itertools.pairwise(keys):
        if lower <= n_trials <= upper:
            low_val = VARIANCE_RESCALING_FACTORS[lower]
            high_val = VARIANCE_RESCALING_FACTORS[upper]
            weight = (n_trials - lower) / (upper - lower)
            return low_val + (high_val - low_val) * weight
    return VARIANCE_RESCALING_FACTORS[keys[-1]]


def sharpe_estimator_variance(
    *,
    sharpe_native: float,
    n_observations: int,
    skewness: float,
    excess_kurtosis: float,
    model: SharpeVarianceModel = SharpeVarianceModel.BAILEY_2014,
    autocorrelation: float = 0.0,
    n_trials: float = 1.0,
) -> float:
    """Return ``Var[SR_hat]`` in native units, or ``nan`` on invalid input."""
    if not (
        math.isfinite(sharpe_native) and math.isfinite(skewness) and math.isfinite(excess_kurtosis)
    ):
        return float("nan")
    if n_observations < 2:
        return float("nan")
    kurt_coeff = (excess_kurtosis + 2.0) / 4.0
    if model is SharpeVarianceModel.BAILEY_2014:
        numerator = 1.0 - skewness * sharpe_native + kurt_coeff * sharpe_native * sharpe_native
        return numerator / float(n_observations - 1)
    if not math.isfinite(autocorrelation) or abs(autocorrelation) >= 1.0:
        return float("nan")
    rho = autocorrelation
    if rho == 0.0:
        base, skew_coeff, kurt_scale = 1.0, 1.0, 1.0
    else:
        coeff_b = rho / (1.0 - rho)
        coeff_c = rho * rho / (1.0 - rho * rho)
        base = 1.0 + 2.0 * coeff_b
        skew_coeff = 1.0 + coeff_b + coeff_c
        kurt_scale = 1.0 + 2.0 * coeff_c
    numerator = (
        base
        - skew_coeff * skewness * sharpe_native
        + kurt_scale * kurt_coeff * sharpe_native * sharpe_native
    )
    variance = numerator / float(n_observations)
    if n_trials > 1.0:
        rescaling = variance_rescaling_factor(n_trials)
        variance *= rescaling * rescaling
    return max(variance, 0.0)


def lag_one_autocorrelation(values: Sequence[float]) -> float:
    """Return clipped lag-1 sample autocorrelation, or ``0.0`` when undefined."""
    series = [float(value) for value in values]
    count = len(series)
    if count < _MIN_MOMENT_SAMPLES:
        return 0.0
    mean = sample_mean(series)
    deviations = [value - mean for value in series]
    denominator = math.fsum(d * d for d in deviations)
    if denominator <= 0.0:
        return 0.0
    numerator = math.fsum(deviations[idx] * deviations[idx - 1] for idx in range(1, count))
    result = numerator / denominator
    if not math.isfinite(result):
        return 0.0
    return max(-_MAX_ABS_AUTOCORRELATION, min(_MAX_ABS_AUTOCORRELATION, result))


class PboStatus(StrEnum):
    """Typed outcome for Probability of Backtest Overfitting."""

    OK = "ok"
    SHAPE_MISMATCH = "shape_mismatch"
    INSUFFICIENT_STRATEGIES = "insufficient_strategies"
    INSUFFICIENT_COMBINATIONS = "insufficient_combinations"
    NON_FINITE_INPUT = "non_finite_input"


class PboRiskLevel(StrEnum):
    """Advisory banding for PBO values."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    SEVERE = "severe"


@dataclass(frozen=True, slots=True)
class PboResult:
    """Probability of Backtest Overfitting plus OOS rank & degradation stats."""

    status: PboStatus
    pbo: float | None
    risk_level: PboRiskLevel | None
    n_combinations: int
    n_strategies: int
    selected_oos_rank_median: float | None
    selected_oos_rank_mean: float | None
    degradation_mean: float | None
    degradation_stdev: float | None

    @property
    def is_ok(self) -> bool:
        return self.status is PboStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "pbo": self.pbo,
            "risk_level": str(self.risk_level) if self.risk_level else None,
            "n_combinations": int(self.n_combinations),
            "n_strategies": int(self.n_strategies),
            "selected_oos_rank_median": self.selected_oos_rank_median,
            "selected_oos_rank_mean": self.selected_oos_rank_mean,
            "degradation_mean": self.degradation_mean,
            "degradation_stdev": self.degradation_stdev,
        }


def classify_pbo(pbo: float) -> PboRiskLevel:
    """Classify a PBO value into an advisory risk band."""
    if pbo < 0.10:
        return PboRiskLevel.LOW
    if pbo < 0.30:
        return PboRiskLevel.MODERATE
    if pbo < 0.50:
        return PboRiskLevel.HIGH
    return PboRiskLevel.SEVERE


def _descending_rank(values: Sequence[float], index: int) -> int:
    target = values[index]
    return 1 + sum(1 for value in values if value > target)


def _failed_pbo(status: PboStatus, n_combinations: int, n_strategies: int) -> PboResult:
    return PboResult(
        status=status,
        pbo=None,
        risk_level=None,
        n_combinations=n_combinations,
        n_strategies=n_strategies,
        selected_oos_rank_median=None,
        selected_oos_rank_mean=None,
        degradation_mean=None,
        degradation_stdev=None,
    )


def compute_pbo(
    in_sample: Sequence[Sequence[float]],
    out_of_sample: Sequence[Sequence[float]],
) -> PboResult:
    """Compute CSCV Probability of Backtest Overfitting from paired IS/OOS matrices."""
    n_combinations = len(in_sample)
    if n_combinations != len(out_of_sample) or n_combinations < 1:
        return _failed_pbo(PboStatus.SHAPE_MISMATCH, n_combinations, 0)
    n_strategies = len(in_sample[0])
    for is_row, oos_row in zip(in_sample, out_of_sample, strict=True):
        if len(is_row) != n_strategies or len(oos_row) != n_strategies:
            return _failed_pbo(PboStatus.SHAPE_MISMATCH, n_combinations, n_strategies)
    if n_strategies < _MIN_STRATEGIES:
        return _failed_pbo(PboStatus.INSUFFICIENT_STRATEGIES, n_combinations, n_strategies)
    if any(not math.isfinite(value) for row in (*in_sample, *out_of_sample) for value in row):
        return _failed_pbo(PboStatus.NON_FINITE_INPUT, n_combinations, n_strategies)

    ranks: list[float] = []
    degradations: list[float] = []
    for is_row, oos_row in zip(in_sample, out_of_sample, strict=True):
        selected = max(range(n_strategies), key=is_row.__getitem__)
        ranks.append(float(_descending_rank(oos_row, selected)))
        degradations.append(float(is_row[selected]) - float(oos_row[selected]))

    median_rank = (n_strategies + 1) / 2.0
    pbo = sum(1 for rank in ranks if rank > median_rank) / n_combinations
    ordered = sorted(ranks)
    midpoint = len(ordered) // 2
    rank_median = (
        ordered[midpoint] if len(ordered) % 2 else (ordered[midpoint - 1] + ordered[midpoint]) / 2.0
    )
    variance = sample_variance_ddof(degradations, ddof=0)
    return PboResult(
        status=PboStatus.OK,
        pbo=pbo,
        risk_level=classify_pbo(pbo),
        n_combinations=n_combinations,
        n_strategies=n_strategies,
        selected_oos_rank_median=rank_median,
        selected_oos_rank_mean=sample_mean(ranks),
        degradation_mean=sample_mean(degradations),
        degradation_stdev=math.sqrt(variance) if math.isfinite(variance) else None,
    )


class TrackRecordStatus(StrEnum):
    """Typed outcome for Minimum Track Record Length."""

    OK = "ok"
    INVALID_OBSERVATION = "invalid_observation"
    INVALID_CONFIDENCE = "invalid_confidence"
    INVALID_TARGET = "invalid_target"
    INVALID_AUTOCORRELATION = "invalid_autocorrelation"
    NOT_AHEAD_OF_TARGET = "not_ahead_of_target"


@dataclass(frozen=True, slots=True)
class TrackRecordResult:
    """Required and outstanding sample counts to distinguish Sharpe from target."""

    status: TrackRecordStatus
    required_observations: float | None
    additional_observations: float | None
    observed_native: float | None
    target_native: float | None
    confidence: float
    n_observations: int
    sample_unit: str

    @property
    def is_ok(self) -> bool:
        return self.status is TrackRecordStatus.OK

    @property
    def is_satisfied(self) -> bool:
        return (
            self.status is TrackRecordStatus.OK
            and self.additional_observations is not None
            and self.additional_observations <= 0.0
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "required_observations": self.required_observations,
            "additional_observations": self.additional_observations,
            "observed_native": self.observed_native,
            "target_native": self.target_native,
            "confidence": float(self.confidence),
            "n_observations": int(self.n_observations),
            "sample_unit": self.sample_unit,
            "is_satisfied": self.is_satisfied,
        }


def _failed_track(
    status: TrackRecordStatus,
    observation: SharpeObservation,
    target_native: float,
    confidence: float,
) -> TrackRecordResult:
    return TrackRecordResult(
        status=status,
        required_observations=None,
        additional_observations=None,
        observed_native=observation.value if observation.is_ok else None,
        target_native=target_native if math.isfinite(target_native) else None,
        confidence=float(confidence),
        n_observations=observation.n_observations,
        sample_unit=observation.sample_unit,
    )


def minimum_track_record_length(
    observation: SharpeObservation,
    *,
    target_native: float = 0.0,
    confidence: float = DEFAULT_TRACK_CONFIDENCE,
    autocorrelation: float = 0.0,
) -> TrackRecordResult:
    """Compute MinTRL including optional lag-1 autocorrelation variance correction."""
    if not observation.is_ok:
        return _failed_track(
            TrackRecordStatus.INVALID_OBSERVATION,
            observation,
            target_native,
            confidence,
        )
    if not 0.0 < confidence < 1.0:
        return _failed_track(
            TrackRecordStatus.INVALID_CONFIDENCE,
            observation,
            target_native,
            confidence,
        )
    if not math.isfinite(target_native):
        return _failed_track(
            TrackRecordStatus.INVALID_TARGET,
            observation,
            target_native,
            confidence,
        )
    if not math.isfinite(autocorrelation) or abs(autocorrelation) >= 1.0:
        return _failed_track(
            TrackRecordStatus.INVALID_AUTOCORRELATION,
            observation,
            target_native,
            confidence,
        )
    edge = observation.value - target_native
    if edge <= 0.0:
        return _failed_track(
            TrackRecordStatus.NOT_AHEAD_OF_TARGET,
            observation,
            target_native,
            confidence,
        )
    z_alpha = normal_ppf(confidence)
    if not math.isfinite(z_alpha):
        return _failed_track(
            TrackRecordStatus.INVALID_CONFIDENCE,
            observation,
            target_native,
            confidence,
        )
    rho = autocorrelation
    if rho == 0.0:
        base, skew_coeff, kurt_scale = 1.0, 1.0, 1.0
    else:
        coeff_b = rho / (1.0 - rho)
        coeff_c = rho * rho / (1.0 - rho * rho)
        base = 1.0 + 2.0 * coeff_b
        skew_coeff = 1.0 + coeff_b + coeff_c
        kurt_scale = 1.0 + 2.0 * coeff_c
    kurt_coeff = (observation.excess_kurtosis + 2.0) / 4.0
    variance_term = (
        base
        - skew_coeff * observation.skewness * target_native
        + kurt_scale * kurt_coeff * target_native * target_native
    )
    if not math.isfinite(variance_term) or variance_term <= 0.0:
        return _failed_track(
            TrackRecordStatus.INVALID_TARGET,
            observation,
            target_native,
            confidence,
        )
    required = 1.0 + variance_term * (z_alpha / edge) ** 2
    if not math.isfinite(required):
        return _failed_track(
            TrackRecordStatus.NOT_AHEAD_OF_TARGET,
            observation,
            target_native,
            confidence,
        )
    required_ceil = float(math.ceil(max(required, 1.0)))
    return TrackRecordResult(
        status=TrackRecordStatus.OK,
        required_observations=required_ceil,
        additional_observations=max(0.0, required_ceil - observation.n_observations),
        observed_native=observation.value,
        target_native=float(target_native),
        confidence=float(confidence),
        n_observations=observation.n_observations,
        sample_unit=observation.sample_unit,
    )


class ProbabilisticSharpeStatus(StrEnum):
    """Typed outcome for Probabilistic Sharpe Ratio evaluation."""

    OK = "ok"
    INVALID_OBSERVATION = "invalid_observation"
    INVALID_THRESHOLD = "invalid_threshold"
    INVALID_AUTOCORRELATION = "invalid_autocorrelation"
    VARIANCE_UNDEFINED = "variance_undefined"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    DEGENERATE_SERIES = "degenerate_series"
    NON_FINITE_INPUT = "non_finite_input"


@dataclass(frozen=True, slots=True)
class ProbabilisticSharpeResult:
    """``P(SR > threshold_native)`` paired with standard error and MinTRL."""

    status: ProbabilisticSharpeStatus
    probability: float | None
    standard_error: float | None
    sharpe_native: float | None
    threshold_native: float | None
    n_observations: int
    sample_unit: str
    skewness: float | None
    excess_kurtosis: float | None
    lag_one_autocorrelation: float | None
    confidence: float
    variance_model: str
    track_record: TrackRecordResult

    @property
    def is_ok(self) -> bool:
        return self.status is ProbabilisticSharpeStatus.OK

    @property
    def additional_observations(self) -> float | None:
        return self.track_record.additional_observations

    @property
    def track_record_status(self) -> TrackRecordStatus:
        return self.track_record.status

    def clears(self, minimum_probability: float) -> bool:
        return (
            self.is_ok and self.probability is not None and self.probability >= minimum_probability
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "probability": self.probability,
            "standard_error": self.standard_error,
            "sharpe_native": self.sharpe_native,
            "threshold_native": self.threshold_native,
            "n_observations": int(self.n_observations),
            "sample_unit": self.sample_unit,
            "skewness": self.skewness,
            "excess_kurtosis": self.excess_kurtosis,
            "lag_one_autocorrelation": self.lag_one_autocorrelation,
            "confidence": float(self.confidence),
            "variance_model": self.variance_model,
            "required_observations": self.track_record.required_observations,
            "additional_observations": self.additional_observations,
            "track_record_status": str(self.track_record_status),
        }


def _failed_psr(
    status: ProbabilisticSharpeStatus,
    *,
    observation: SharpeObservation,
    threshold_native: float,
    confidence: float,
    track: TrackRecordResult,
) -> ProbabilisticSharpeResult:
    return ProbabilisticSharpeResult(
        status=status,
        probability=None,
        standard_error=None,
        sharpe_native=observation.value if observation.is_ok else None,
        threshold_native=float(threshold_native) if math.isfinite(threshold_native) else None,
        n_observations=observation.n_observations,
        sample_unit=observation.sample_unit,
        skewness=observation.skewness if observation.is_ok else None,
        excess_kurtosis=observation.excess_kurtosis if observation.is_ok else None,
        lag_one_autocorrelation=None,
        confidence=float(confidence),
        variance_model=str(PSR_VARIANCE_MODEL),
        track_record=track,
    )


def _empty_psr(
    status: ProbabilisticSharpeStatus,
    *,
    n_observations: int,
    sample_unit: str,
    threshold_native: float,
    confidence: float,
) -> ProbabilisticSharpeResult:
    return ProbabilisticSharpeResult(
        status=status,
        probability=None,
        standard_error=None,
        sharpe_native=None,
        threshold_native=float(threshold_native) if math.isfinite(threshold_native) else None,
        n_observations=n_observations,
        sample_unit=sample_unit,
        skewness=None,
        excess_kurtosis=None,
        lag_one_autocorrelation=None,
        confidence=float(confidence),
        variance_model=str(PSR_VARIANCE_MODEL),
        track_record=TrackRecordResult(
            status=TrackRecordStatus.INVALID_OBSERVATION,
            required_observations=None,
            additional_observations=None,
            observed_native=None,
            target_native=float(threshold_native) if math.isfinite(threshold_native) else None,
            confidence=float(confidence),
            n_observations=n_observations,
            sample_unit=sample_unit,
        ),
    )


def probabilistic_sharpe(
    observation: SharpeObservation,
    *,
    threshold_native: float,
    confidence: float = DEFAULT_TRACK_CONFIDENCE,
    autocorrelation: float = 0.0,
    n_trials: float = 1.0,
) -> ProbabilisticSharpeResult:
    """Evaluate ``P(true SR > threshold_native)`` with 2025 autocorr-corrected variance."""
    track = minimum_track_record_length(
        observation,
        target_native=threshold_native,
        confidence=confidence,
        autocorrelation=autocorrelation,
    )
    if not observation.is_ok:
        return _failed_psr(
            ProbabilisticSharpeStatus.INVALID_OBSERVATION,
            observation=observation,
            threshold_native=threshold_native,
            confidence=confidence,
            track=track,
        )
    if not math.isfinite(threshold_native):
        return _failed_psr(
            ProbabilisticSharpeStatus.INVALID_THRESHOLD,
            observation=observation,
            threshold_native=threshold_native,
            confidence=confidence,
            track=track,
        )
    if not math.isfinite(autocorrelation) or abs(autocorrelation) >= 1.0:
        return _failed_psr(
            ProbabilisticSharpeStatus.INVALID_AUTOCORRELATION,
            observation=observation,
            threshold_native=threshold_native,
            confidence=confidence,
            track=track,
        )
    variance = sharpe_estimator_variance(
        sharpe_native=observation.value,
        n_observations=observation.n_observations,
        skewness=observation.skewness,
        excess_kurtosis=observation.excess_kurtosis,
        model=PSR_VARIANCE_MODEL,
        autocorrelation=autocorrelation,
        n_trials=n_trials,
    )
    if not math.isfinite(variance) or variance <= 0.0:
        return _failed_psr(
            ProbabilisticSharpeStatus.VARIANCE_UNDEFINED,
            observation=observation,
            threshold_native=threshold_native,
            confidence=confidence,
            track=track,
        )
    standard_error = math.sqrt(variance)
    return ProbabilisticSharpeResult(
        status=ProbabilisticSharpeStatus.OK,
        probability=norm_cdf((observation.value - threshold_native) / standard_error),
        standard_error=standard_error,
        sharpe_native=observation.value,
        threshold_native=float(threshold_native),
        n_observations=observation.n_observations,
        sample_unit=observation.sample_unit,
        skewness=observation.skewness,
        excess_kurtosis=observation.excess_kurtosis,
        lag_one_autocorrelation=float(autocorrelation),
        confidence=float(confidence),
        variance_model=str(PSR_VARIANCE_MODEL),
        track_record=track,
    )


def probabilistic_sharpe_from_series(
    values: Sequence[float],
    *,
    threshold_native: float,
    sample_unit: str,
    periods_per_year: float = 1.0,
    confidence: float = DEFAULT_TRACK_CONFIDENCE,
    min_observations: int = MIN_PSR_OBSERVATIONS,
    n_trials: float = 1.0,
) -> ProbabilisticSharpeResult:
    """Measure moments and lag-1 autocorrelation from ``values`` and evaluate PSR."""
    series = [float(value) for value in values]
    count = len(series)
    if any(not math.isfinite(value) for value in series):
        return _empty_psr(
            ProbabilisticSharpeStatus.NON_FINITE_INPUT,
            n_observations=count,
            sample_unit=sample_unit,
            threshold_native=threshold_native,
            confidence=confidence,
        )
    if count < max(2, min_observations):
        return _empty_psr(
            ProbabilisticSharpeStatus.INSUFFICIENT_OBSERVATIONS,
            n_observations=count,
            sample_unit=sample_unit,
            threshold_native=threshold_native,
            confidence=confidence,
        )
    mean = sample_mean(series)
    variance = sample_variance_ddof(series, ddof=1)
    if variance <= 0.0:
        return _empty_psr(
            ProbabilisticSharpeStatus.DEGENERATE_SERIES,
            n_observations=count,
            sample_unit=sample_unit,
            threshold_native=threshold_native,
            confidence=confidence,
        )
    observation = native_sharpe(
        value=mean / math.sqrt(variance),
        n_observations=count,
        periods_per_year=periods_per_year,
        sample_unit=sample_unit,
        skewness=sample_skewness(series),
        excess_kurtosis=sample_excess_kurtosis(series),
    )
    return probabilistic_sharpe(
        observation,
        threshold_native=threshold_native,
        confidence=confidence,
        autocorrelation=lag_one_autocorrelation(series),
        n_trials=n_trials,
    )


class ObservedDsrStatus(StrEnum):
    """Typed outcome for unit-safe observed Deflated Sharpe Ratio."""

    OK = "ok"
    INVALID_OBSERVATION = "invalid_observation"
    INVALID_TRIAL_COUNT = "invalid_trial_count"
    INVALID_VARIANCE_TRIALS = "invalid_variance_trials"
    DEGENERATE_VARIANCE_TRIALS = "degenerate_variance_trials"
    INVALID_MOMENTS = "invalid_moments"


@dataclass(frozen=True, slots=True)
class ObservedDsrResult:
    """Unit-safe DSR carrying native & annualized views plus full provenance."""

    status: ObservedDsrStatus
    probability: float | None
    z_score: float | None
    benchmark_native: float | None
    benchmark_annualized: float | None
    observed_native: float | None
    observed_annualized: float | None
    standard_error_native: float | None
    variance_trials: float | None
    provenance: EvidenceProvenance | None

    @property
    def is_ok(self) -> bool:
        return self.status is ObservedDsrStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "probability": self.probability,
            "z_score": self.z_score,
            "benchmark_native": self.benchmark_native,
            "benchmark_annualized": self.benchmark_annualized,
            "observed_native": self.observed_native,
            "observed_annualized": self.observed_annualized,
            "standard_error_native": self.standard_error_native,
            "variance_trials": self.variance_trials,
            "provenance": self.provenance.to_payload() if self.provenance is not None else None,
        }


def expected_maximum_sharpe(*, n_trials: int, variance_trials: float) -> float:
    """Two-term Euler-Mascheroni expected maximum Sharpe across ``n_trials``."""
    if n_trials <= 1 or variance_trials <= 0.0:
        return 0.0
    first = normal_ppf(1.0 - 1.0 / n_trials)
    second = normal_ppf(1.0 - math.exp(-1.0) / n_trials)
    if not (math.isfinite(first) and math.isfinite(second)):
        return float("nan")
    weight = (1.0 - EULER_MASCHERONI) * first + EULER_MASCHERONI * second
    return math.sqrt(variance_trials) * weight


def variance_trials_from_sharpes(trial_sharpes: Sequence[float]) -> float:
    """Sample variance of a native-unit trial Sharpe vector."""
    finite = [float(value) for value in trial_sharpes if math.isfinite(value)]
    if len(finite) < 2:
        return float("nan")
    return sample_variance_ddof(finite, ddof=1)


def _resolve_variance_trials(
    *,
    observation: SharpeObservation,
    variance_trials: float | None,
    trial_sharpes: Sequence[float] | None,
) -> tuple[float | None, VarianceTrialsSource]:
    if trial_sharpes is not None:
        measured = variance_trials_from_sharpes(trial_sharpes)
        if not math.isfinite(measured) or measured < 0.0:
            return None, VarianceTrialsSource.MEASURED
        return measured, VarianceTrialsSource.MEASURED
    if variance_trials is not None:
        if not math.isfinite(variance_trials) or variance_trials < 0.0:
            return None, VarianceTrialsSource.DECLARED
        return float(variance_trials), VarianceTrialsSource.DECLARED
    return 1.0 / float(observation.n_observations), VarianceTrialsSource.NOISE_ONLY


def _failed_dsr(status: ObservedDsrStatus) -> ObservedDsrResult:
    return ObservedDsrResult(
        status=status,
        probability=None,
        z_score=None,
        benchmark_native=None,
        benchmark_annualized=None,
        observed_native=None,
        observed_annualized=None,
        standard_error_native=None,
        variance_trials=None,
        provenance=None,
    )


def deflated_sharpe_observed(
    observation: SharpeObservation,
    *,
    n_trials: int,
    variance_trials: float | None = None,
    trial_sharpes: Sequence[float] | None = None,
    n_trials_source: TrialCountSource = TrialCountSource.DECLARED,
    sample_unit: str | None = None,
    variance_model: SharpeVarianceModel = SharpeVarianceModel.BAILEY_2014,
    autocorrelation: float = 0.0,
) -> ObservedDsrResult:
    """Evaluate unit-safe Deflated Sharpe Ratio on a typed ``SharpeObservation``."""
    if not observation.is_ok:
        return _failed_dsr(ObservedDsrStatus.INVALID_OBSERVATION)
    if n_trials < 1:
        return _failed_dsr(ObservedDsrStatus.INVALID_TRIAL_COUNT)
    if variance_trials is not None and trial_sharpes is not None:
        return _failed_dsr(ObservedDsrStatus.INVALID_VARIANCE_TRIALS)

    resolved_variance, variance_source = _resolve_variance_trials(
        observation=observation,
        variance_trials=variance_trials,
        trial_sharpes=trial_sharpes,
    )
    if resolved_variance is None:
        return _failed_dsr(ObservedDsrStatus.INVALID_VARIANCE_TRIALS)
    if (
        resolved_variance <= 0.0
        and n_trials > 1
        and variance_source is not VarianceTrialsSource.NOISE_ONLY
    ):
        return _failed_dsr(ObservedDsrStatus.DEGENERATE_VARIANCE_TRIALS)

    benchmark = expected_maximum_sharpe(n_trials=n_trials, variance_trials=resolved_variance)
    if not math.isfinite(benchmark):
        return _failed_dsr(ObservedDsrStatus.INVALID_TRIAL_COUNT)

    native = observation.value
    estimator_variance = sharpe_estimator_variance(
        sharpe_native=native,
        n_observations=observation.n_observations,
        skewness=observation.skewness,
        excess_kurtosis=observation.excess_kurtosis,
        model=variance_model,
        autocorrelation=autocorrelation,
        n_trials=float(n_trials),
    )
    if not math.isfinite(estimator_variance) or estimator_variance <= _MIN_VARIANCE_TERM:
        return _failed_dsr(ObservedDsrStatus.INVALID_MOMENTS)

    standard_error = math.sqrt(estimator_variance)
    z_score = (native - benchmark) / standard_error
    probability = min(max(norm_cdf(z_score), 0.0), 1.0)
    annualizer = math.sqrt(observation.periods_per_year)
    return ObservedDsrResult(
        status=ObservedDsrStatus.OK,
        probability=probability,
        z_score=z_score,
        benchmark_native=benchmark,
        benchmark_annualized=benchmark * annualizer,
        observed_native=native,
        observed_annualized=observation.annualized,
        standard_error_native=standard_error,
        variance_trials=resolved_variance,
        provenance=EvidenceProvenance(
            statistic=f"deflated_sharpe:{variance_model}",
            n_trials=int(n_trials),
            n_trials_source=n_trials_source,
            n_observations=int(observation.n_observations),
            sample_unit=sample_unit or observation.sample_unit,
            periods_per_year=float(observation.periods_per_year),
            variance_trials_source=variance_source,
        ),
    )


__all__ = [
    "DEFAULT_TRACK_CONFIDENCE",
    "EULER_MASCHERONI",
    "MIN_PSR_OBSERVATIONS",
    "NORMAL_KURTOSIS",
    "NOT_APPLICABLE",
    "PSR_VARIANCE_MODEL",
    "VARIANCE_RESCALING_FACTORS",
    "EvidenceProvenance",
    "HacResult",
    "HacStatus",
    "ObservedDsrResult",
    "ObservedDsrStatus",
    "PboResult",
    "PboRiskLevel",
    "PboStatus",
    "ProbabilisticSharpeResult",
    "ProbabilisticSharpeStatus",
    "SharpeObservation",
    "SharpeObservationStatus",
    "SharpeVarianceModel",
    "TrackRecordResult",
    "TrackRecordStatus",
    "TrialCountSource",
    "VarianceTrialsSource",
    "annualized_sharpe",
    "classify_pbo",
    "compute_pbo",
    "default_newey_west_lag",
    "deflated_sharpe_observed",
    "excess_kurtosis_from_raw",
    "expected_maximum_sharpe",
    "lag_one_autocorrelation",
    "minimum_track_record_length",
    "native_sharpe",
    "newey_west_standard_error",
    "probabilistic_sharpe",
    "probabilistic_sharpe_from_series",
    "sharpe_estimator_variance",
    "variance_rescaling_factor",
    "variance_trials_from_sharpes",
]
