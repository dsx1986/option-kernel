"""Gatheral raw SVI surface calibration and risk-neutral implied distributions.

Pure-Python coordinate-descent calibration with explicit no-arbitrage checks
(``b >= 0``, ``|rho| <= 1``, calendar floor, and Gatheral-Jacquier butterfly
density ``g(k)``) plus Simpson-integrated bucketed outcome probabilities.

Convergence tolerance scales with ``mean(w)^2`` so short-tenor smiles with
small total variance do not terminate prematurely while still passing
no-arbitrage constraints; ``relative_rmse`` reports goodness of fit
separately from arbitrage validity.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from option_kernel.core.volatility import simpson_integrate

DEFAULT_MIN_SAMPLES: Final[int] = 5
DEFAULT_MAX_ITERATIONS: Final[int] = 250
DEFAULT_TOLERANCE: Final[float] = 1e-6
_MIN_VARIANCE_SCALE: Final[float] = 1e-12
DEFAULT_DENSITY_GRID_MIN: Final[float] = -4.0
DEFAULT_DENSITY_GRID_MAX: Final[float] = 4.0
DEFAULT_DENSITY_GRID_STEP: Final[float] = 0.01
DEFAULT_DENSITY_TOLERANCE: Final[float] = -1e-8

DEFAULT_INTEGRATION_NODES: Final[int] = 21
DEFAULT_BUTTERFLY_FLOOR: Final[float] = -1e-6
DEFAULT_MASS_TOLERANCE: Final[float] = 0.05

ViolatedConstraint = Literal[
    "ok",
    "insufficient_samples",
    "b_negative",
    "rho_out_of_bounds",
    "calendar_arbitrage",
    "butterfly_arbitrage",
    "non_finite",
]


@dataclass(frozen=True)
class SVIConfig:
    """Tunable solver parameters for raw SVI calibration."""

    min_samples: int = DEFAULT_MIN_SAMPLES
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    tolerance: float = DEFAULT_TOLERANCE


@dataclass(frozen=True)
class SVICalibration:
    """Typed output of ``calibrate_svi`` separating arbitrage validity from fit error."""

    a: float
    b: float
    rho: float
    m: float
    sigma: float
    mean_squared_error: float
    sample_size: int
    iterations: int
    is_valid: bool
    violated_constraint: ViolatedConstraint
    total_variance_at_atm: float
    butterfly_density_min: float | None = None
    butterfly_density_min_log_moneyness: float | None = None
    relative_rmse: float | None = None


@dataclass(frozen=True, slots=True)
class ReturnBucket:
    """Half-open simple-return interval ``[low_return, high_return)``."""

    low_return: float
    high_return: float

    def is_usable(self) -> bool:
        return (
            math.isfinite(self.low_return)
            and math.isfinite(self.high_return)
            and self.low_return < self.high_return
        )


@dataclass(frozen=True, slots=True)
class ImpliedOutcomeDistribution:
    """Bucketed risk-neutral probabilities preserving unnormalized ``total_mass``."""

    buckets: tuple[ReturnBucket, ...]
    probabilities: tuple[float, ...]
    total_mass: float
    expiry_years: float
    calibration_mse: float

    def probability_above(self, threshold_return: float) -> float | None:
        """Mass strictly above a bucket boundary, or ``None`` if unaligned."""
        total = 0.0
        matched = False
        for bucket, probability in zip(self.buckets, self.probabilities, strict=True):
            if math.isclose(bucket.low_return, threshold_return, abs_tol=1e-12):
                matched = True
            if bucket.low_return >= threshold_return:
                total += probability
        return total if matched else None


def evaluate_svi(
    *,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
    log_moneyness: float,
) -> float:
    """Evaluate raw SVI total variance ``w(k)`` at log-moneyness ``k``."""
    return a + b * (rho * (log_moneyness - m) + math.sqrt((log_moneyness - m) ** 2 + sigma * sigma))


def svi_density_g(
    *,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
    log_moneyness: float,
) -> float:
    """Return Gatheral-Jacquier butterfly density factor ``g(k)``."""
    k = log_moneyness
    x = k - m
    root = math.sqrt(x * x + sigma * sigma)
    total_variance = evaluate_svi(a=a, b=b, rho=rho, m=m, sigma=sigma, log_moneyness=k)
    if total_variance <= 0.0 or not math.isfinite(total_variance):
        return float("-inf")
    first_derivative = b * (rho + x / root)
    second_derivative = b * sigma * sigma / (root**3)
    return (
        (1.0 - k * first_derivative / (2.0 * total_variance)) ** 2
        - (first_derivative * first_derivative / 4.0) * (1.0 / total_variance + 0.25)
        + second_derivative / 2.0
    )


def _total_variance_targets(
    points: Sequence[tuple[float, float]],
    expiry_years: float,
) -> list[tuple[float, float]]:
    return [
        (float(k), (float(iv) ** 2) * expiry_years)
        for k, iv in points
        if iv > 0.0 and math.isfinite(k) and math.isfinite(iv)
    ]


def _initial_seed(
    targets: Sequence[tuple[float, float]],
) -> tuple[float, float, float, float, float]:
    variance_values = [variance for _, variance in targets]
    log_moneyness_values = [k for k, _ in targets]
    mean_variance = sum(variance_values) / len(variance_values)
    return (
        max(1e-6, mean_variance * 0.5),
        max(1e-4, (max(variance_values) - min(variance_values)) / 2.0),
        0.0,
        sum(log_moneyness_values) / len(log_moneyness_values),
        0.10,
    )


def _variance_scale(targets: Sequence[tuple[float, float]]) -> float:
    values = [variance for _, variance in targets if variance > 0.0]
    if not values:
        return _MIN_VARIANCE_SCALE
    mean_variance = sum(values) / len(values)
    return max(mean_variance * mean_variance, _MIN_VARIANCE_SCALE)


def _mse(
    params: Sequence[float],
    targets: Sequence[tuple[float, float]],
) -> float:
    a, b, rho, m, sigma = params
    total = 0.0
    for k, target in targets:
        modelled = evaluate_svi(a=a, b=b, rho=rho, m=m, sigma=sigma, log_moneyness=k)
        total += (modelled - target) ** 2
    return total / len(targets)


def _relative_rmse(
    mean_squared_error: float,
    targets: Sequence[tuple[float, float]],
) -> float | None:
    values = [variance for _, variance in targets if variance > 0.0]
    if not values or mean_squared_error < 0.0:
        return None
    mean_variance = sum(values) / len(values)
    if mean_variance <= 0.0:
        return None
    return math.sqrt(mean_squared_error) / mean_variance


def _candidates_for(current: float) -> tuple[float, ...]:
    if current == 0.0:
        return (-0.05, -0.01, 0.01, 0.05)
    return tuple(current * scale for scale in (0.5, 0.75, 1.25, 1.5, 1.10, 0.90))


def _line_search(
    params: list[float],
    targets: Sequence[tuple[float, float]],
    index: int,
    base_mse: float,
    tolerance: float,
) -> tuple[float, float]:
    current = params[index]
    best_value = current
    best_mse = base_mse
    for candidate in _candidates_for(current):
        if index == 2 and (candidate <= -1.0 or candidate >= 1.0):
            continue
        if index == 1 and candidate < 0.0:
            continue
        if index == 4 and candidate <= 0.0:
            continue
        trial = list(params)
        trial[index] = candidate
        new_mse = _mse(trial, targets)
        if new_mse < best_mse - tolerance:
            best_value = candidate
            best_mse = new_mse
    return best_value, best_mse


def _density_grid_minimum(params: Sequence[float]) -> tuple[float, float | None]:
    a, b, rho, m, sigma = params
    minimum = float("inf")
    minimum_k: float | None = None
    steps = round((DEFAULT_DENSITY_GRID_MAX - DEFAULT_DENSITY_GRID_MIN) / DEFAULT_DENSITY_GRID_STEP)
    for index in range(steps + 1):
        k = DEFAULT_DENSITY_GRID_MIN + index * DEFAULT_DENSITY_GRID_STEP
        density = svi_density_g(a=a, b=b, rho=rho, m=m, sigma=sigma, log_moneyness=k)
        if density < minimum:
            minimum = density
            minimum_k = k
    return minimum, minimum_k


def _check_constraints(
    params: Sequence[float],
    *,
    density_min: float,
) -> ViolatedConstraint:
    a, b, rho, m, sigma = params
    if not all(math.isfinite(value) for value in (a, b, rho, m, sigma)):
        return "non_finite"
    if b < 0.0:
        return "b_negative"
    if abs(rho) > 1.0:
        return "rho_out_of_bounds"
    if a + b * sigma * math.sqrt(max(0.0, 1.0 - rho * rho)) < -1e-6:
        return "calendar_arbitrage"
    if not math.isfinite(density_min):
        return "non_finite"
    if density_min < DEFAULT_DENSITY_TOLERANCE:
        return "butterfly_arbitrage"
    return "ok"


def calibrate_svi(
    points: Sequence[tuple[float, float]],
    expiry_years: float,
    cfg: SVIConfig | None = None,
) -> SVICalibration:
    """Fit raw 5-parameter SVI total variance with no-arbitrage diagnostics."""
    effective_cfg = cfg or SVIConfig()
    if expiry_years <= 0.0 or len(points) < effective_cfg.min_samples:
        return SVICalibration(
            a=0.0,
            b=0.0,
            rho=0.0,
            m=0.0,
            sigma=0.1,
            mean_squared_error=0.0,
            sample_size=len(points),
            iterations=0,
            is_valid=False,
            violated_constraint="insufficient_samples",
            total_variance_at_atm=0.0,
        )

    targets = _total_variance_targets(points, expiry_years)
    if len(targets) < effective_cfg.min_samples:
        return SVICalibration(
            a=0.0,
            b=0.0,
            rho=0.0,
            m=0.0,
            sigma=0.1,
            mean_squared_error=0.0,
            sample_size=len(targets),
            iterations=0,
            is_valid=False,
            violated_constraint="insufficient_samples",
            total_variance_at_atm=0.0,
        )

    params = list(_initial_seed(targets))
    best = _mse(params, targets)
    iterations = 0
    effective_tolerance = effective_cfg.tolerance * _variance_scale(targets)

    for iteration in range(effective_cfg.max_iterations):
        iterations = iteration + 1
        improved = False
        for index in range(5):
            candidate, new_mse = _line_search(params, targets, index, best, effective_tolerance)
            if candidate != params[index]:
                params[index] = candidate
                improved = True
            best = min(best, new_mse)
        if not improved:
            break

    a, b, rho, m, sigma = params
    density_min, density_min_k = _density_grid_minimum(params)
    violated = _check_constraints(params, density_min=density_min)
    atm_total = evaluate_svi(a=a, b=b, rho=rho, m=m, sigma=sigma, log_moneyness=0.0)
    if not math.isfinite(atm_total):
        violated = "non_finite"
    return SVICalibration(
        a=a,
        b=b,
        rho=rho,
        m=m,
        sigma=sigma,
        mean_squared_error=best,
        sample_size=len(targets),
        iterations=iterations,
        is_valid=violated == "ok",
        violated_constraint=violated,
        total_variance_at_atm=atm_total,
        butterfly_density_min=density_min,
        butterfly_density_min_log_moneyness=density_min_k,
        relative_rmse=_relative_rmse(best, targets),
    )


def implied_density(
    calibration: SVICalibration,
    log_moneyness: float,
    *,
    butterfly_floor: float = DEFAULT_BUTTERFLY_FLOOR,
) -> float | None:
    """Risk-neutral density in log-moneyness space, or ``None`` if invalid."""
    total_variance = evaluate_svi(
        a=calibration.a,
        b=calibration.b,
        rho=calibration.rho,
        m=calibration.m,
        sigma=calibration.sigma,
        log_moneyness=log_moneyness,
    )
    if not math.isfinite(total_variance) or total_variance <= 0.0:
        return None
    g_factor = svi_density_g(
        a=calibration.a,
        b=calibration.b,
        rho=calibration.rho,
        m=calibration.m,
        sigma=calibration.sigma,
        log_moneyness=log_moneyness,
    )
    if not math.isfinite(g_factor) or g_factor < butterfly_floor:
        return None
    root_variance = math.sqrt(total_variance)
    d_minus = -log_moneyness / root_variance - root_variance / 2.0
    density = (
        max(0.0, g_factor)
        / (root_variance * math.sqrt(2.0 * math.pi))
        * math.exp(-0.5 * d_minus * d_minus)
    )
    return density if math.isfinite(density) else None


def implied_outcome_distribution(
    calibration: SVICalibration,
    buckets: Sequence[ReturnBucket],
    *,
    expiry_years: float = 0.0,
    nodes_per_bucket: int = DEFAULT_INTEGRATION_NODES,
    butterfly_floor: float = DEFAULT_BUTTERFLY_FLOOR,
    mass_tolerance: float = DEFAULT_MASS_TOLERANCE,
) -> ImpliedOutcomeDistribution | None:
    """Integrate calibrated SVI density into buckets, or return ``None`` if untrusted."""
    if not calibration.is_valid:
        return None
    minimum = calibration.butterfly_density_min
    if minimum is not None and minimum < butterfly_floor:
        return None
    if not buckets:
        return None
    ordered = tuple(buckets)
    if not all(bucket.is_usable() for bucket in ordered):
        return None
    if any(curr.low_return < prev.high_return for prev, curr in itertools.pairwise(ordered)):
        return None

    masses: list[float] = []
    for bucket in ordered:
        if 1.0 + bucket.low_return <= 0.0 or 1.0 + bucket.high_return <= 0.0:
            return None
        mass = simpson_integrate(
            lambda k: implied_density(calibration, k, butterfly_floor=butterfly_floor),
            math.log1p(bucket.low_return),
            math.log1p(bucket.high_return),
            nodes=nodes_per_bucket,
        )
        if mass is None:
            return None
        masses.append(mass)
    total_mass = math.fsum(masses)
    if not math.isfinite(total_mass) or abs(total_mass - 1.0) > mass_tolerance:
        return None
    return ImpliedOutcomeDistribution(
        buckets=ordered,
        probabilities=tuple(masses),
        total_mass=total_mass,
        expiry_years=expiry_years,
        calibration_mse=calibration.mean_squared_error,
    )


def symmetric_return_buckets(edges: Sequence[float]) -> tuple[ReturnBucket, ...]:
    """Build contiguous finite return buckets from sorted return edges."""
    if len(edges) < 2:
        return ()
    ordered = sorted(edges)
    if any(math.isclose(low, high) for low, high in itertools.pairwise(ordered)):
        return ()
    return tuple(
        ReturnBucket(low_return=low, high_return=high) for low, high in itertools.pairwise(ordered)
    )


__all__ = [
    "DEFAULT_BUTTERFLY_FLOOR",
    "DEFAULT_DENSITY_GRID_MAX",
    "DEFAULT_DENSITY_GRID_MIN",
    "DEFAULT_DENSITY_GRID_STEP",
    "DEFAULT_DENSITY_TOLERANCE",
    "DEFAULT_INTEGRATION_NODES",
    "DEFAULT_MASS_TOLERANCE",
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_MIN_SAMPLES",
    "DEFAULT_TOLERANCE",
    "ImpliedOutcomeDistribution",
    "ReturnBucket",
    "SVICalibration",
    "SVIConfig",
    "ViolatedConstraint",
    "calibrate_svi",
    "evaluate_svi",
    "implied_density",
    "implied_outcome_distribution",
    "svi_density_g",
    "symmetric_return_buckets",
]
