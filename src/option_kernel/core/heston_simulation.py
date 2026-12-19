"""Full-truncation Euler stochastic-volatility path simulator for Heston (1993).

Reports the Feller condition (``2*kappa*theta > sigma_v^2``) alongside the
empirical zero-truncation count observed in the actual draw without silently
modifying fitted parameters or raising on violations.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.heston import HestonParameters
from option_kernel.core.heston_calibration import heston_feller_margin

TRADING_DAYS_PER_YEAR: Final[float] = 252.0


class FellerStatus(StrEnum):
    """Status of ``2*kappa*theta > sigma_v^2`` for the supplied parameters."""

    SATISFIED = "satisfied"
    VIOLATED = "violated"
    NOT_EVALUATED = "not_evaluated"


@dataclass(frozen=True, slots=True)
class HestonPathDraw:
    """Raw spot/variance paths plus Feller and truncation diagnostics."""

    price_paths: tuple[tuple[float, ...], ...]
    variance_paths: tuple[tuple[float, ...], ...]
    feller_status: FellerStatus
    feller_margin: float | None
    zero_variance_steps: int
    zero_variance_fraction: float | None
    minimum_variance: float | None


def _refused_draw() -> HestonPathDraw:
    return HestonPathDraw(
        price_paths=(),
        variance_paths=(),
        feller_status=FellerStatus.NOT_EVALUATED,
        feller_margin=None,
        zero_variance_steps=0,
        zero_variance_fraction=None,
        minimum_variance=None,
    )


def generate_heston_paths(
    *,
    spot: float,
    parameters: HestonParameters,
    n_paths: int = 1_000,
    n_steps: int = 30,
    dt_years: float = 1.0 / TRADING_DAYS_PER_YEAR,
    seed: int = 0,
) -> HestonPathDraw:
    """Draw zero-drift martingale spot and variance paths via full-truncation Euler."""
    if n_paths < 1 or n_steps < 1:
        return _refused_draw()
    values = (
        spot,
        dt_years,
        parameters.kappa,
        parameters.theta,
        parameters.sigma_v,
        parameters.rho,
        parameters.v_0,
    )
    if not all(math.isfinite(v) for v in values):
        return _refused_draw()
    if spot <= 0.0 or dt_years <= 0.0 or parameters.kappa <= 0.0 or parameters.theta <= 0.0:
        return _refused_draw()
    if parameters.sigma_v < 0.0 or parameters.v_0 < 0.0 or not -1.0 <= parameters.rho <= 1.0:
        return _refused_draw()

    margin = heston_feller_margin(parameters)
    status = FellerStatus.SATISFIED if margin > 0.0 else FellerStatus.VIOLATED
    rng = random.Random(seed)
    sqrt_dt = math.sqrt(dt_years)
    rho = parameters.rho
    rho_complement = math.sqrt(max(0.0, 1.0 - rho * rho))
    price_rows: list[tuple[float, ...]] = []
    variance_rows: list[tuple[float, ...]] = []
    truncations = 0
    minimum_variance = parameters.v_0

    for _ in range(n_paths):
        prices = [float(spot)]
        variances = [float(parameters.v_0)]
        for _ in range(n_steps):
            # Apply truncation floor before both drift/diffusion terms and after the update.
            v_t = max(variances[-1], 0.0)
            sqrt_v = math.sqrt(v_t)
            z_variance = rng.gauss(0.0, 1.0)
            z_independent = rng.gauss(0.0, 1.0)
            w_spot = rho * z_variance + rho_complement * z_independent
            raw_next = (
                v_t
                + parameters.kappa * (parameters.theta - v_t) * dt_years
                + parameters.sigma_v * sqrt_v * sqrt_dt * z_variance
            )
            if raw_next < 0.0:
                truncations += 1
            minimum_variance = min(minimum_variance, raw_next)
            variances.append(max(raw_next, 0.0))
            prices.append(prices[-1] * math.exp(-0.5 * v_t * dt_years + sqrt_v * sqrt_dt * w_spot))
        price_rows.append(tuple(prices))
        variance_rows.append(tuple(variances))

    total_steps = n_paths * n_steps
    return HestonPathDraw(
        price_paths=tuple(price_rows),
        variance_paths=tuple(variance_rows),
        feller_status=status,
        feller_margin=float(margin),
        zero_variance_steps=truncations,
        zero_variance_fraction=truncations / float(total_steps),
        minimum_variance=float(minimum_variance),
    )


__all__ = [
    "TRADING_DAYS_PER_YEAR",
    "FellerStatus",
    "HestonPathDraw",
    "generate_heston_paths",
]
