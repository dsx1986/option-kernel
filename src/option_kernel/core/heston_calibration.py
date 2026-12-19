"""Pure-Python Heston (1993) parameter calibrator via Nelder-Mead simplex.

Minimizes weighted squared implied-volatility residuals under unconstrained
``tanh`` box-constraint transforms, with a configurable quadratic soft penalty
for Feller violations (``2*kappa*theta < sigma_v^2``) while reporting the exact
Feller margin in the typed result. Never raises.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.heston import (
    HestonParameters,
    HestonPricingConfig,
    HestonPricingStatus,
    compute_heston_implied_vol,
)

REASON_OK: Final[str] = "ok"
REASON_EMPTY_OBSERVATIONS: Final[str] = "empty_observations"
REASON_INVALID_BOUNDS: Final[str] = "invalid_bounds"
REASON_INVALID_INITIAL_PARAMETERS: Final[str] = "invalid_initial_parameters"
REASON_INVALID_BASELINE: Final[str] = "invalid_baseline"
REASON_INVALID_CONFIG: Final[str] = "invalid_config"
REASON_LOSS_NOT_FINITE: Final[str] = "loss_not_finite"
REASON_NOT_CONVERGED: Final[str] = "not_converged"
REASON_ALL_OBSERVATIONS_INVALID: Final[str] = "all_observations_invalid"

_OPTION_TYPE_CALL: Final[str] = "call"
_OPTION_TYPE_PUT: Final[str] = "put"


class HestonCalibrationStatus(StrEnum):
    """Typed outcome enum for one Heston calibration call."""

    OK = "ok"
    EMPTY_OBSERVATIONS = "empty_observations"
    INVALID_BOUNDS = "invalid_bounds"
    INVALID_INITIAL_PARAMETERS = "invalid_initial_parameters"
    INVALID_BASELINE = "invalid_baseline"
    INVALID_CONFIG = "invalid_config"
    LOSS_NOT_FINITE = "loss_not_finite"
    NOT_CONVERGED = "not_converged"
    ALL_OBSERVATIONS_INVALID = "all_observations_invalid"


@dataclass(frozen=True, slots=True)
class HestonCalibrationObservation:
    """One observed ``(contract, market_implied_vol)`` calibration point."""

    strike: float
    time_to_expiry: float
    option_type: str
    market_implied_vol: float
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class HestonParameterBounds:
    """Box constraints mapped through inverse-``tanh`` for simplex search."""

    kappa_min: float = 0.05
    kappa_max: float = 20.0
    theta_min: float = 1.0e-4
    theta_max: float = 1.0
    sigma_v_min: float = 1.0e-3
    sigma_v_max: float = 3.0
    rho_min: float = -0.999
    rho_max: float = 0.999
    v_0_min: float = 1.0e-4
    v_0_max: float = 1.0


DEFAULT_PARAMETER_BOUNDS = HestonParameterBounds()

DEFAULT_INITIAL_PARAMETERS = HestonParameters(
    kappa=2.0,
    theta=0.04,
    sigma_v=0.5,
    rho=-0.5,
    v_0=0.04,
)


@dataclass(frozen=True, slots=True)
class HestonCalibrationConfig:
    """Tunable Nelder-Mead settings."""

    max_iterations: int = 400
    function_tolerance: float = 1.0e-6
    parameter_tolerance: float = 1.0e-4
    initial_simplex_scale: float = 0.5
    feller_penalty_weight: float = 1.0e4
    pricing_config: HestonPricingConfig | None = None


DEFAULT_CALIBRATION_CONFIG = HestonCalibrationConfig()


@dataclass(frozen=True, slots=True)
class HestonCalibrationResult:
    """Typed calibration output; ``parameters`` is ``None`` on failure."""

    status: HestonCalibrationStatus
    reason_code: str
    parameters: HestonParameters | None
    loss: float
    iterations: int
    function_evaluations: int
    observations_used: int
    observations_skipped: int
    converged: bool
    feller_margin: float | None = None
    feller_constraint_satisfied: bool | None = None


def heston_feller_margin(params: HestonParameters) -> float:
    """Return ``2*kappa*theta - sigma_v^2`` for Feller condition evidence."""
    return (2.0 * params.kappa * params.theta) - (params.sigma_v * params.sigma_v)


def _empty_result(
    status: HestonCalibrationStatus,
    reason: str,
    *,
    observations_skipped: int = 0,
) -> HestonCalibrationResult:
    return HestonCalibrationResult(
        status=status,
        reason_code=reason,
        parameters=None,
        loss=float("nan"),
        iterations=0,
        function_evaluations=0,
        observations_used=0,
        observations_skipped=observations_skipped,
        converged=False,
    )


def _validate_bounds(bounds: HestonParameterBounds) -> bool:
    values = (
        bounds.kappa_min,
        bounds.kappa_max,
        bounds.theta_min,
        bounds.theta_max,
        bounds.sigma_v_min,
        bounds.sigma_v_max,
        bounds.rho_min,
        bounds.rho_max,
        bounds.v_0_min,
        bounds.v_0_max,
    )
    if not all(math.isfinite(v) for v in values):
        return False
    return (
        0.0 < bounds.kappa_min < bounds.kappa_max
        and 0.0 < bounds.theta_min < bounds.theta_max
        and 0.0 < bounds.sigma_v_min < bounds.sigma_v_max
        and -1.0 <= bounds.rho_min < bounds.rho_max <= 1.0
        and 0.0 < bounds.v_0_min < bounds.v_0_max
    )


def _validate_baseline(*, spot: float, r: float, q: float) -> bool:
    return math.isfinite(spot) and math.isfinite(r) and math.isfinite(q) and spot > 0.0


def _validate_initial_parameters(
    params: HestonParameters,
    bounds: HestonParameterBounds,
) -> bool:
    return (
        bounds.kappa_min <= params.kappa <= bounds.kappa_max
        and bounds.theta_min <= params.theta <= bounds.theta_max
        and bounds.sigma_v_min <= params.sigma_v <= bounds.sigma_v_max
        and bounds.rho_min <= params.rho <= bounds.rho_max
        and bounds.v_0_min <= params.v_0 <= bounds.v_0_max
    )


def _validate_config(config: HestonCalibrationConfig) -> bool:
    return (
        config.max_iterations > 0
        and config.function_tolerance > 0.0
        and config.parameter_tolerance > 0.0
        and config.initial_simplex_scale > 0.0
        and math.isfinite(config.feller_penalty_weight)
        and config.feller_penalty_weight >= 0.0
    )


def _filter_observations(
    observations: Sequence[HestonCalibrationObservation],
) -> tuple[list[HestonCalibrationObservation], int]:
    kept: list[HestonCalibrationObservation] = []
    skipped = 0
    for obs in observations:
        if obs.option_type not in (_OPTION_TYPE_CALL, _OPTION_TYPE_PUT):
            skipped += 1
            continue
        vals = (obs.strike, obs.time_to_expiry, obs.market_implied_vol, obs.weight)
        if all(math.isfinite(v) and v > 0.0 for v in vals):
            kept.append(obs)
        else:
            skipped += 1
    return kept, skipped


def _bounded_to_unbounded(value: float, lo: float, hi: float) -> float:
    x = min(max((value - lo) / (hi - lo), 1.0e-9), 1.0 - 1.0e-9)
    return math.atanh(2.0 * x - 1.0)


def _unbounded_to_bounded(u: float, lo: float, hi: float) -> float:
    return lo + (hi - lo) * ((math.tanh(u) + 1.0) / 2.0)


def _parameters_to_unbounded(
    params: HestonParameters,
    bounds: HestonParameterBounds,
) -> list[float]:
    return [
        _bounded_to_unbounded(params.kappa, bounds.kappa_min, bounds.kappa_max),
        _bounded_to_unbounded(params.theta, bounds.theta_min, bounds.theta_max),
        _bounded_to_unbounded(params.sigma_v, bounds.sigma_v_min, bounds.sigma_v_max),
        _bounded_to_unbounded(params.rho, bounds.rho_min, bounds.rho_max),
        _bounded_to_unbounded(params.v_0, bounds.v_0_min, bounds.v_0_max),
    ]


def _unbounded_to_parameters(
    u: Sequence[float],
    bounds: HestonParameterBounds,
) -> HestonParameters:
    return HestonParameters(
        kappa=_unbounded_to_bounded(u[0], bounds.kappa_min, bounds.kappa_max),
        theta=_unbounded_to_bounded(u[1], bounds.theta_min, bounds.theta_max),
        sigma_v=_unbounded_to_bounded(u[2], bounds.sigma_v_min, bounds.sigma_v_max),
        rho=_unbounded_to_bounded(u[3], bounds.rho_min, bounds.rho_max),
        v_0=_unbounded_to_bounded(u[4], bounds.v_0_min, bounds.v_0_max),
    )


def _feller_penalty(params: HestonParameters, weight: float) -> float:
    if weight <= 0.0:
        return 0.0
    margin = heston_feller_margin(params)
    return weight * margin * margin if margin < 0.0 else 0.0


def _build_objective(
    *,
    observations: Sequence[HestonCalibrationObservation],
    spot: float,
    risk_free_rate: float,
    dividend_yield: float,
    pricing_config: HestonPricingConfig | None,
    bounds: HestonParameterBounds,
    feller_penalty_weight: float,
) -> Callable[[Sequence[float]], float]:
    def objective(u: Sequence[float]) -> float:
        params = _unbounded_to_parameters(u, bounds)
        total = _feller_penalty(params, feller_penalty_weight)
        for obs in observations:
            iv_result = compute_heston_implied_vol(
                spot=spot,
                strike=obs.strike,
                time_to_expiry=obs.time_to_expiry,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                params=params,
                option_type=obs.option_type,
                config=pricing_config,
            )
            if iv_result.status is not HestonPricingStatus.OK:
                total += 1.0e6 * obs.weight
                continue
            residual = iv_result.implied_vol - obs.market_implied_vol
            total += obs.weight * residual * residual
        return total

    return objective


def _nelder_mead(
    *,
    f: Callable[[Sequence[float]], float],
    x0: Sequence[float],
    max_iter: int,
    ftol: float,
    xtol: float,
    initial_scale: float,
) -> tuple[list[float], float, int, int, bool]:
    n = len(x0)
    simplex: list[list[float]] = [list(x0)]
    for i in range(n):
        vertex = list(x0)
        delta = initial_scale if vertex[i] == 0.0 else initial_scale * abs(vertex[i])
        vertex[i] += delta or initial_scale
        simplex.append(vertex)

    losses = [f(v) for v in simplex]
    evaluations = len(simplex)
    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5
    converged = False
    iterations = 0

    while iterations < max_iter:
        order = sorted(range(n + 1), key=lambda j: losses[j])
        simplex = [simplex[j] for j in order]
        losses = [losses[j] for j in order]
        best = simplex[0]
        worst = simplex[-1]

        loss_spread = abs(losses[-1] - losses[0])
        param_spread = max(
            max(abs(simplex[j][k] - best[k]) for j in range(1, n + 1)) for k in range(n)
        )
        if loss_spread < ftol and param_spread < xtol:
            converged = True
            break

        centroid = [sum(simplex[j][k] for j in range(n)) / n for k in range(n)]
        reflected = [centroid[k] + alpha * (centroid[k] - worst[k]) for k in range(n)]
        reflected_loss = f(reflected)
        evaluations += 1

        if losses[0] <= reflected_loss < losses[-2]:
            simplex[-1], losses[-1] = reflected, reflected_loss
        elif reflected_loss < losses[0]:
            expanded = [centroid[k] + gamma * (reflected[k] - centroid[k]) for k in range(n)]
            expanded_loss = f(expanded)
            evaluations += 1
            if expanded_loss < reflected_loss:
                simplex[-1], losses[-1] = expanded, expanded_loss
            else:
                simplex[-1], losses[-1] = reflected, reflected_loss
        else:
            contracted = [centroid[k] + rho * (worst[k] - centroid[k]) for k in range(n)]
            contracted_loss = f(contracted)
            evaluations += 1
            if contracted_loss < losses[-1]:
                simplex[-1], losses[-1] = contracted, contracted_loss
            else:
                for j in range(1, n + 1):
                    simplex[j] = [best[k] + sigma * (simplex[j][k] - best[k]) for k in range(n)]
                    losses[j] = f(simplex[j])
                    evaluations += 1
        iterations += 1

    best_idx = min(range(n + 1), key=lambda j: losses[j])
    return simplex[best_idx], losses[best_idx], iterations, evaluations, converged


def calibrate_heston_parameters(
    *,
    observations: Sequence[HestonCalibrationObservation],
    spot: float,
    risk_free_rate: float,
    dividend_yield: float,
    bounds: HestonParameterBounds = DEFAULT_PARAMETER_BOUNDS,
    initial_parameters: HestonParameters = DEFAULT_INITIAL_PARAMETERS,
    config: HestonCalibrationConfig = DEFAULT_CALIBRATION_CONFIG,
) -> HestonCalibrationResult:
    """Calibrate Heston parameters to an observed implied-volatility grid."""
    if not observations:
        return _empty_result(
            HestonCalibrationStatus.EMPTY_OBSERVATIONS,
            REASON_EMPTY_OBSERVATIONS,
        )
    if not _validate_bounds(bounds):
        return _empty_result(HestonCalibrationStatus.INVALID_BOUNDS, REASON_INVALID_BOUNDS)
    if not _validate_baseline(spot=spot, r=risk_free_rate, q=dividend_yield):
        return _empty_result(HestonCalibrationStatus.INVALID_BASELINE, REASON_INVALID_BASELINE)
    if not _validate_initial_parameters(initial_parameters, bounds):
        return _empty_result(
            HestonCalibrationStatus.INVALID_INITIAL_PARAMETERS,
            REASON_INVALID_INITIAL_PARAMETERS,
        )
    if not _validate_config(config):
        return _empty_result(HestonCalibrationStatus.INVALID_CONFIG, REASON_INVALID_CONFIG)

    valid_obs, skipped = _filter_observations(observations)
    if not valid_obs:
        return _empty_result(
            HestonCalibrationStatus.ALL_OBSERVATIONS_INVALID,
            REASON_ALL_OBSERVATIONS_INVALID,
            observations_skipped=skipped,
        )

    objective = _build_objective(
        observations=valid_obs,
        spot=spot,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        pricing_config=config.pricing_config,
        bounds=bounds,
        feller_penalty_weight=config.feller_penalty_weight,
    )
    best_u, best_loss, iterations, evaluations, converged = _nelder_mead(
        f=objective,
        x0=_parameters_to_unbounded(initial_parameters, bounds),
        max_iter=config.max_iterations,
        ftol=config.function_tolerance,
        xtol=config.parameter_tolerance,
        initial_scale=config.initial_simplex_scale,
    )
    if not math.isfinite(best_loss):
        return HestonCalibrationResult(
            status=HestonCalibrationStatus.LOSS_NOT_FINITE,
            reason_code=REASON_LOSS_NOT_FINITE,
            parameters=None,
            loss=float("nan"),
            iterations=iterations,
            function_evaluations=evaluations,
            observations_used=len(valid_obs),
            observations_skipped=skipped,
            converged=False,
        )

    best_params = _unbounded_to_parameters(best_u, bounds)
    feller_margin = heston_feller_margin(best_params)
    return HestonCalibrationResult(
        status=HestonCalibrationStatus.OK if converged else HestonCalibrationStatus.NOT_CONVERGED,
        reason_code=REASON_OK if converged else REASON_NOT_CONVERGED,
        parameters=best_params,
        loss=best_loss,
        iterations=iterations,
        function_evaluations=evaluations,
        observations_used=len(valid_obs),
        observations_skipped=skipped,
        converged=converged,
        feller_margin=feller_margin,
        feller_constraint_satisfied=feller_margin >= -1.0e-6,
    )


__all__ = [
    "DEFAULT_CALIBRATION_CONFIG",
    "DEFAULT_INITIAL_PARAMETERS",
    "DEFAULT_PARAMETER_BOUNDS",
    "REASON_ALL_OBSERVATIONS_INVALID",
    "REASON_EMPTY_OBSERVATIONS",
    "REASON_INVALID_BASELINE",
    "REASON_INVALID_BOUNDS",
    "REASON_INVALID_CONFIG",
    "REASON_INVALID_INITIAL_PARAMETERS",
    "REASON_LOSS_NOT_FINITE",
    "REASON_NOT_CONVERGED",
    "REASON_OK",
    "HestonCalibrationConfig",
    "HestonCalibrationObservation",
    "HestonCalibrationResult",
    "HestonCalibrationStatus",
    "HestonParameterBounds",
    "calibrate_heston_parameters",
    "heston_feller_margin",
]
