"""Pure-Python GARCH(1,1) and EGARCH(1,1) estimators and path generators.

Dependency-free coordinate-descent MLE solvers avoiding SciPy, paired with
explicit diagnostics for stationarity, shock half-life provenance, and solver
lattice pinning (when upward lattice moves are blocked by the stationarity
ceiling rather than log-likelihood curvature).
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

DEFAULT_GARCH_OMEGA_INIT: Final[float] = 1e-6
DEFAULT_GARCH_ALPHA_INIT: Final[float] = 0.05
DEFAULT_GARCH_BETA_INIT: Final[float] = 0.90
DEFAULT_EGARCH_OMEGA_INIT: Final[float] = -0.10
DEFAULT_EGARCH_ALPHA_INIT: Final[float] = 0.10
DEFAULT_EGARCH_GAMMA_INIT: Final[float] = -0.05
DEFAULT_EGARCH_BETA_INIT: Final[float] = 0.90
DEFAULT_MAX_ITERATIONS: Final[int] = 200
DEFAULT_TOLERANCE: Final[float] = 1e-6
DEFAULT_ANNUALIZATION: Final[int] = 252
STATIONARITY_CEILING: Final[float] = 0.999

_E_ABS_Z: Final[float] = math.sqrt(2.0 / math.pi)
_MAX_LOG_VARIANCE: Final[float] = 20.0

ShockHalfLifeBasis = Literal[
    "measured",
    "solver_persistence_ceiling",
    "no_finite_decay",
    "degenerate_persistence",
    "not_stated",
]


@dataclass(frozen=True)
class GarchConfig:
    """Tunable parameters for GARCH(1,1) coordinate-descent MLE."""

    max_iterations: int = DEFAULT_MAX_ITERATIONS
    tolerance: float = DEFAULT_TOLERANCE
    annualization_factor: int = DEFAULT_ANNUALIZATION
    omega_init: float = DEFAULT_GARCH_OMEGA_INIT
    alpha_init: float = DEFAULT_GARCH_ALPHA_INIT
    beta_init: float = DEFAULT_GARCH_BETA_INIT
    min_samples: int = 10


@dataclass(frozen=True)
class GarchVolatility:
    """Typed output of ``compute_garch_volatility``."""

    annualised_vol: float
    omega: float
    alpha: float
    beta: float
    log_likelihood: float
    sample_size: int
    iterations: int
    is_valid: bool
    note: str
    persistence: float | None = None
    shock_half_life_days: float | None = None
    shock_half_life_basis: ShockHalfLifeBasis = "not_stated"


@dataclass(frozen=True)
class EgarchConfig:
    """Tunable parameters for EGARCH(1,1) coordinate-descent MLE."""

    max_iterations: int = DEFAULT_MAX_ITERATIONS
    tolerance: float = DEFAULT_TOLERANCE
    annualization_factor: int = DEFAULT_ANNUALIZATION
    omega_init: float = DEFAULT_EGARCH_OMEGA_INIT
    alpha_init: float = DEFAULT_EGARCH_ALPHA_INIT
    gamma_init: float = DEFAULT_EGARCH_GAMMA_INIT
    beta_init: float = DEFAULT_EGARCH_BETA_INIT
    min_samples: int = 10


@dataclass(frozen=True)
class EgarchVolatility:
    """Typed output of ``compute_egarch_volatility``."""

    annualised_vol: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    leverage_sign: str
    log_likelihood: float
    sample_size: int
    iterations: int
    is_valid: bool
    note: str


def _clean_returns(values: Sequence[float | int | None]) -> list[float]:
    cleaned: list[float] = []
    for value in values:
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            cleaned.append(number)
    return cleaned


def _garch_candidate_values(
    param_index: int,
    omega: float,
    alpha: float,
    beta: float,
) -> tuple[float, ...]:
    current = (omega, alpha, beta)[param_index]
    if param_index == 0:
        return tuple(max(1e-12, current * s) for s in (0.5, 0.75, 1.25, 1.5))
    if param_index == 1:
        return tuple(max(0.0, min(0.49, current * s)) for s in (0.5, 0.75, 1.25, 1.5))
    return tuple(max(0.0, min(0.98, current * s)) for s in (0.95, 0.98, 1.02, 1.05))


def garch_shock_half_life_days(persistence: float) -> float | None:
    """Bar periods for a GARCH(1,1) variance shock to decay by half."""
    if not math.isfinite(persistence) or persistence <= 0.0 or persistence >= 1.0:
        return None
    return math.log(0.5) / math.log(persistence)


def garch_persistence_is_solver_pinned(
    omega: float,
    alpha: float,
    beta: float,
) -> bool:
    """Return True when every upward lattice step hits the stationarity ceiling."""
    for param_index, current in ((1, alpha), (2, beta)):
        for candidate in _garch_candidate_values(param_index, omega, alpha, beta):
            if candidate <= current:
                continue
            alpha_c = candidate if param_index == 1 else alpha
            beta_c = candidate if param_index == 2 else beta
            if alpha_c + beta_c < STATIONARITY_CEILING:
                return False
    return True


def _shock_half_life(
    omega: float,
    alpha: float,
    beta: float,
    persistence: float,
) -> tuple[float | None, ShockHalfLifeBasis]:
    if not math.isfinite(persistence) or persistence <= 0.0:
        return None, "degenerate_persistence"
    if persistence >= 1.0:
        return None, "no_finite_decay"
    if garch_persistence_is_solver_pinned(omega, alpha, beta):
        return None, "solver_persistence_ceiling"
    return garch_shock_half_life_days(persistence), "measured"


def _garch_log_likelihood(
    returns: Sequence[float],
    omega: float,
    alpha: float,
    beta: float,
) -> float:
    if omega <= 0.0 or alpha < 0.0 or beta < 0.0:
        return -math.inf
    variance = (
        max(1e-9, omega / max(1e-9, 1.0 - alpha - beta))
        if alpha + beta < 1.0
        else max(1e-9, sum(r * r for r in returns) / len(returns))
    )
    log_likelihood = 0.0
    for r in returns:
        if variance <= 0.0:
            return -math.inf
        log_likelihood += -0.5 * (math.log(2.0 * math.pi * variance) + (r * r) / variance)
        variance = omega + alpha * (r * r) + beta * variance
    return log_likelihood


def _garch_line_search(
    returns: Sequence[float],
    params: Sequence[float],
    param_index: int,
    base_ll: float,
    tolerance: float,
) -> tuple[float, float]:
    omega, alpha, beta = params
    best_value = params[param_index]
    best_ll = base_ll
    for candidate in _garch_candidate_values(param_index, omega, alpha, beta):
        trial = [omega, alpha, beta]
        trial[param_index] = candidate
        if trial[1] + trial[2] >= STATIONARITY_CEILING:
            continue
        new_ll = _garch_log_likelihood(returns, trial[0], trial[1], trial[2])
        if new_ll > best_ll + tolerance:
            best_value = candidate
            best_ll = new_ll
    return best_value, best_ll


def compute_garch_volatility(
    returns: Sequence[float | int | None],
    cfg: GarchConfig | None = None,
) -> GarchVolatility | None:
    """Fit GARCH(1,1) by coordinate-descent MLE and return annualised volatility."""
    effective_cfg = cfg or GarchConfig()
    cleaned = _clean_returns(returns)
    if len(cleaned) < max(10, effective_cfg.min_samples):
        return None

    omega = max(1e-12, effective_cfg.omega_init)
    alpha = max(0.0, min(0.49, effective_cfg.alpha_init))
    beta = max(0.0, min(0.99 - alpha, effective_cfg.beta_init))
    params = [omega, alpha, beta]
    best_ll = _garch_log_likelihood(cleaned, omega, alpha, beta)
    iterations = 0
    note = "ok"

    for iteration in range(effective_cfg.max_iterations):
        iterations = iteration + 1
        improved = False
        for param_index in range(3):
            new_value, new_ll = _garch_line_search(
                cleaned, params, param_index, best_ll, effective_cfg.tolerance
            )
            if new_value != params[param_index]:
                params[param_index] = new_value
                improved = True
            best_ll = max(best_ll, new_ll)
        if not improved:
            break

    omega, alpha, beta = params
    persistence = alpha + beta
    stationarity_ok = persistence < STATIONARITY_CEILING
    if not stationarity_ok:
        note = f"non_stationary:persistence={persistence:.4f}"
    half_life, half_life_basis = _shock_half_life(omega, alpha, beta, persistence)
    if half_life_basis == "solver_persistence_ceiling" and note == "ok":
        note = f"persistence_pinned_at_solver_ceiling:persistence={persistence:.4f}"
    long_run_variance = omega / max(1e-9, 1.0 - persistence)
    if long_run_variance <= 0.0:
        return GarchVolatility(
            annualised_vol=0.0,
            omega=omega,
            alpha=alpha,
            beta=beta,
            log_likelihood=best_ll,
            sample_size=len(cleaned),
            iterations=iterations,
            is_valid=False,
            note=f"non_positive_variance:{long_run_variance:.6f}",
            persistence=persistence,
            shock_half_life_days=half_life,
            shock_half_life_basis=half_life_basis,
        )
    return GarchVolatility(
        annualised_vol=math.sqrt(long_run_variance * effective_cfg.annualization_factor),
        omega=omega,
        alpha=alpha,
        beta=beta,
        log_likelihood=best_ll,
        sample_size=len(cleaned),
        iterations=iterations,
        is_valid=stationarity_ok,
        note=note,
        persistence=persistence,
        shock_half_life_days=half_life,
        shock_half_life_basis=half_life_basis,
    )


def generate_garch_paths(
    *,
    spot: float,
    omega: float,
    alpha: float,
    beta: float,
    initial_variance: float | None = None,
    n_paths: int = 1_000,
    n_steps: int = 30,
    seed: int = 0,
) -> tuple[tuple[float, ...], ...] | None:
    """Draw martingale price paths from a stationary GARCH(1,1) recursion."""
    if n_paths < 1 or n_steps < 1:
        return None
    if not all(math.isfinite(v) for v in (spot, omega, alpha, beta)):
        return None
    if spot <= 0.0 or omega <= 0.0 or alpha < 0.0 or beta < 0.0:
        return None
    persistence = alpha + beta
    if persistence >= 1.0:
        return None
    start_variance = (
        omega / (1.0 - persistence) if initial_variance is None else float(initial_variance)
    )
    if not math.isfinite(start_variance) or start_variance <= 0.0:
        return None

    rng = random.Random(seed)
    paths: list[tuple[float, ...]] = []
    for _ in range(n_paths):
        variance = start_variance
        row = [float(spot)]
        for _ in range(n_steps):
            shock = math.sqrt(variance) * rng.gauss(0.0, 1.0)
            row.append(row[-1] * math.exp(-0.5 * variance + shock))
            variance = omega + alpha * shock * shock + beta * variance
        paths.append(tuple(row))
    return tuple(paths)


def _egarch_log_likelihood(
    returns: Sequence[float],
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
) -> float:
    if not -1.0 < beta < 1.0:
        return -math.inf
    log_variance = omega / max(1e-6, 1.0 - beta)
    log_likelihood = 0.0
    for r in returns:
        variance = math.exp(min(_MAX_LOG_VARIANCE, log_variance))
        if variance <= 0.0:
            return -math.inf
        z = r / max(1e-9, math.sqrt(variance))
        log_likelihood += -0.5 * (math.log(2.0 * math.pi * variance) + (r * r) / variance)
        log_variance = omega + alpha * (abs(z) - _E_ABS_Z) + gamma * z + beta * log_variance
    return log_likelihood


def _egarch_line_search(
    returns: Sequence[float],
    params: Sequence[float],
    param_index: int,
    base_ll: float,
    tolerance: float,
) -> tuple[float, float]:
    current = params[param_index]
    best_value = current
    best_ll = base_ll
    for delta in (-0.20, -0.10, -0.05, -0.01, 0.01, 0.05, 0.10, 0.20):
        candidate = current + delta * max(0.01, abs(current))
        if param_index == 3 and not -0.99 < candidate < 0.99:
            continue
        trial = list(params)
        trial[param_index] = candidate
        new_ll = _egarch_log_likelihood(returns, trial[0], trial[1], trial[2], trial[3])
        if new_ll > best_ll + tolerance:
            best_ll = new_ll
            best_value = candidate
    return best_value, best_ll


def _leverage_label(gamma: float) -> str:
    if gamma < -0.005:
        return "asymmetric_negative_news"
    if gamma > 0.005:
        return "asymmetric_positive_news"
    return "symmetric"


def compute_egarch_volatility(
    returns: Sequence[float | int | None],
    cfg: EgarchConfig | None = None,
) -> EgarchVolatility | None:
    """Fit EGARCH(1,1) by coordinate-descent MLE. Never raises."""
    effective_cfg = cfg or EgarchConfig()
    cleaned = _clean_returns(returns)
    if len(cleaned) < effective_cfg.min_samples:
        return None

    params = [
        effective_cfg.omega_init,
        effective_cfg.alpha_init,
        effective_cfg.gamma_init,
        max(-0.99, min(0.99, effective_cfg.beta_init)),
    ]
    best_ll = _egarch_log_likelihood(cleaned, params[0], params[1], params[2], params[3])
    iterations = 0
    note = "ok"

    for iteration in range(effective_cfg.max_iterations):
        iterations = iteration + 1
        improved = False
        for param_index in range(4):
            new_value, new_ll = _egarch_line_search(
                cleaned, params, param_index, best_ll, effective_cfg.tolerance
            )
            if new_value != params[param_index]:
                params[param_index] = new_value
                improved = True
            best_ll = max(best_ll, new_ll)
        if not improved:
            break

    omega, alpha, gamma, beta = params
    stationarity_ok = -0.99 < beta < 0.99
    if not stationarity_ok:
        note = f"non_stationary:beta={beta:.4f}"
    long_run_variance = math.exp(min(_MAX_LOG_VARIANCE, omega / max(1e-6, 1.0 - beta)))
    if long_run_variance <= 0.0:
        return EgarchVolatility(
            annualised_vol=0.0,
            omega=omega,
            alpha=alpha,
            gamma=gamma,
            beta=beta,
            leverage_sign=_leverage_label(gamma),
            log_likelihood=best_ll,
            sample_size=len(cleaned),
            iterations=iterations,
            is_valid=False,
            note=f"non_positive_variance:{long_run_variance:.6f}",
        )
    return EgarchVolatility(
        annualised_vol=math.sqrt(long_run_variance * effective_cfg.annualization_factor),
        omega=omega,
        alpha=alpha,
        gamma=gamma,
        beta=beta,
        leverage_sign=_leverage_label(gamma),
        log_likelihood=best_ll,
        sample_size=len(cleaned),
        iterations=iterations,
        is_valid=stationarity_ok,
        note=note,
    )


def generate_egarch_paths(
    *,
    spot: float,
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
    initial_log_variance: float | None = None,
    n_paths: int = 1_000,
    n_steps: int = 30,
    seed: int = 0,
) -> tuple[tuple[float, ...], ...] | None:
    """Draw martingale price paths from a stationary EGARCH(1,1) recursion."""
    if n_paths < 1 or n_steps < 1:
        return None
    if not all(math.isfinite(v) for v in (spot, omega, alpha, gamma, beta)):
        return None
    if spot <= 0.0 or not -1.0 < beta < 1.0:
        return None
    start_log_variance = (
        omega / max(1e-6, 1.0 - beta)
        if initial_log_variance is None
        else float(initial_log_variance)
    )
    if not math.isfinite(start_log_variance):
        return None

    rng = random.Random(seed)
    paths: list[tuple[float, ...]] = []
    for _ in range(n_paths):
        log_variance = start_log_variance
        row = [float(spot)]
        for _ in range(n_steps):
            variance = math.exp(min(_MAX_LOG_VARIANCE, log_variance))
            z = rng.gauss(0.0, 1.0)
            row.append(row[-1] * math.exp(-0.5 * variance + math.sqrt(variance) * z))
            log_variance = omega + alpha * (abs(z) - _E_ABS_Z) + gamma * z + beta * log_variance
        paths.append(tuple(row))
    return tuple(paths)


__all__ = [
    "DEFAULT_ANNUALIZATION",
    "DEFAULT_EGARCH_ALPHA_INIT",
    "DEFAULT_EGARCH_BETA_INIT",
    "DEFAULT_EGARCH_GAMMA_INIT",
    "DEFAULT_EGARCH_OMEGA_INIT",
    "DEFAULT_GARCH_ALPHA_INIT",
    "DEFAULT_GARCH_BETA_INIT",
    "DEFAULT_GARCH_OMEGA_INIT",
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_TOLERANCE",
    "STATIONARITY_CEILING",
    "EgarchConfig",
    "EgarchVolatility",
    "GarchConfig",
    "GarchVolatility",
    "ShockHalfLifeBasis",
    "compute_egarch_volatility",
    "compute_garch_volatility",
    "garch_persistence_is_solver_pinned",
    "garch_shock_half_life_days",
    "generate_egarch_paths",
    "generate_garch_paths",
]
