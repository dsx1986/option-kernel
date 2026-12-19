"""Portfolio VaR, CVaR (Expected Shortfall), and Euler risk contributions.

Supports three estimators over per-underlying dollar-greek exposures:
- ``delta_normal``: first-order Gaussian quantile and expected shortfall.
- ``delta_gamma``: adds second-order diagonal gamma mean and variance terms.
- ``historical_bootstrap``: delegates to ``core.var_bootstrap`` over a
  realised daily log-return panel without falling back to Gaussian assumptions.

Reuses ``core.statistics.normal_ppf`` and ``core.pricing.norm_pdf`` directly so
no duplicate inverse-normal approximation is maintained here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite as _is_finite
from typing import Final, cast

from option_kernel.core.pricing import norm_pdf
from option_kernel.core.statistics import normal_ppf
from option_kernel.core.var_bootstrap import (
    DEFAULT_BOOTSTRAP_SEED,
    MIN_BOOTSTRAP_OBSERVATIONS,
    BootstrapVarResult,
    BootstrapVarStatus,
    ReturnPanel,
    bootstrap_portfolio_var,
)


class VarStatus(StrEnum):
    """Typed status codes for portfolio VaR evaluation."""

    OK = "ok"
    NO_EXPOSURES = "no_exposures"
    INVALID_CONFIG = "invalid_config"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"


class VarMethod(StrEnum):
    """Supported portfolio VaR estimators."""

    DELTA_NORMAL = "delta_normal"
    DELTA_GAMMA = "delta_gamma"
    HISTORICAL_BOOTSTRAP = "historical_bootstrap"


REASON_OK: Final[str] = "ok"
REASON_NO_EXPOSURES: Final[str] = "no_exposures"
REASON_ALL_EXPOSURES_INVALID: Final[str] = "all_exposures_invalid"
REASON_BELOW_MIN_EXPOSURE_COUNT: Final[str] = "below_min_exposure_count"
REASON_EMPTY_CONFIDENCE_LEVELS: Final[str] = "empty_confidence_levels"
REASON_CONFIDENCE_OUT_OF_RANGE: Final[str] = "confidence_out_of_range"
REASON_HORIZON_OUT_OF_RANGE: Final[str] = "horizon_out_of_range"
REASON_INVALID_METHOD: Final[str] = "invalid_method"
REASON_INVALID_MIN_EXPOSURE_COUNT: Final[str] = "invalid_min_exposure_count"
REASON_MISSING_RETURN_PANEL: Final[str] = "missing_return_panel"
REASON_INSUFFICIENT_OBSERVATIONS: Final[str] = str(BootstrapVarStatus.INSUFFICIENT_OBSERVATIONS)

_KNOWN_METHODS: Final[frozenset[VarMethod]] = frozenset(VarMethod)
_BOOTSTRAP_CONFIG_FAULTS: Final[frozenset[BootstrapVarStatus]] = frozenset(
    {
        BootstrapVarStatus.INVALID_RESAMPLES,
        BootstrapVarStatus.INVALID_HORIZON,
        BootstrapVarStatus.INVALID_CONFIDENCE,
    }
)


@dataclass(frozen=True, slots=True)
class PortfolioGreekExposure:
    """Per-underlying PnL-convention dollar-greek exposure.

    Conventions: ``delta_dollar`` = USD per +100% spot move, ``gamma_dollar`` =
    USD per (+100% spot move)^2, ``vega_dollar`` = USD per +1 vol point, and
    ``daily_vol`` = daily return standard deviation as a decimal fraction.
    """

    symbol: str
    delta_dollar: float
    gamma_dollar: float
    spot_price: float
    daily_vol: float
    vega_dollar: float = 0.0


@dataclass(frozen=True, slots=True)
class VarConfig:
    """Configuration snapshot for portfolio VaR and CVaR calculations."""

    confidence_levels: tuple[float, ...] = (0.95, 0.99)
    horizon_days: float = 1.0
    method: VarMethod = VarMethod.DELTA_GAMMA
    min_exposure_count: int = 1
    bootstrap_resamples: int = 2_000
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED
    bootstrap_block_size: float | None = None
    bootstrap_min_observations: int = MIN_BOOTSTRAP_OBSERVATIONS


@dataclass(frozen=True, slots=True)
class VarResult:
    """Portfolio VaR, CVaR, signed Euler risk contributions, and bootstrap evidence."""

    status: VarStatus
    reason_code: str
    method: VarMethod
    var_at_level: Mapping[float, float]
    cvar_at_level: Mapping[float, float]
    portfolio_mean_pnl: float
    portfolio_stddev_pnl: float
    exposures_used_count: int
    exposures_skipped_count: int
    config_snapshot: VarConfig = field(default_factory=VarConfig)
    risk_contributions: Mapping[str, float] = field(default_factory=dict[str, float])
    bootstrap: BootstrapVarResult | None = None


DEFAULT_VAR_CONFIG: Final[VarConfig] = VarConfig()


def _coerce_float_field(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError("exposure field is not numeric")
    return float(value)


def coerce_exposure(item: object) -> PortfolioGreekExposure | None:
    """Coerce a typed exposure, mapping, or attribute object; return ``None`` if invalid."""
    if isinstance(item, PortfolioGreekExposure):
        candidate = item
    else:
        try:
            if isinstance(item, dict):
                source = cast("Mapping[str, object]", item)
                raw_symbol: object = source.get("symbol")
                raw_delta: object = source.get("delta_dollar")
                raw_gamma: object = source.get("gamma_dollar")
                raw_spot: object = source.get("spot_price")
                raw_vol: object = source.get("daily_vol")
                raw_vega: object = source.get("vega_dollar", 0.0)
            else:
                raw_symbol = cast(object, getattr(item, "symbol"))  # noqa: B009
                raw_delta = cast(object, getattr(item, "delta_dollar"))  # noqa: B009
                raw_gamma = cast(object, getattr(item, "gamma_dollar"))  # noqa: B009
                raw_spot = cast(object, getattr(item, "spot_price"))  # noqa: B009
                raw_vol = cast(object, getattr(item, "daily_vol"))  # noqa: B009
                raw_vega = cast(object, getattr(item, "vega_dollar", 0.0))
            symbol = ("" if raw_symbol is None else str(raw_symbol)).strip().upper()
            if not symbol:
                return None
            candidate = PortfolioGreekExposure(
                symbol=symbol,
                delta_dollar=_coerce_float_field(raw_delta),
                gamma_dollar=_coerce_float_field(raw_gamma),
                spot_price=_coerce_float_field(raw_spot),
                daily_vol=_coerce_float_field(raw_vol),
                vega_dollar=_coerce_float_field(raw_vega),
            )
        except (TypeError, ValueError, AttributeError):
            return None
    if not (
        _is_finite(candidate.delta_dollar)
        and _is_finite(candidate.gamma_dollar)
        and _is_finite(candidate.spot_price)
        and _is_finite(candidate.daily_vol)
        and _is_finite(candidate.vega_dollar)
    ):
        return None
    if candidate.spot_price <= 0.0 or candidate.daily_vol <= 0.0:
        return None
    if candidate.symbol != candidate.symbol.upper():
        candidate = PortfolioGreekExposure(
            symbol=candidate.symbol.upper(),
            delta_dollar=candidate.delta_dollar,
            gamma_dollar=candidate.gamma_dollar,
            spot_price=candidate.spot_price,
            daily_vol=candidate.daily_vol,
            vega_dollar=candidate.vega_dollar,
        )
    return candidate


def _validate_config(config: VarConfig) -> str | None:
    if not config.confidence_levels:
        return REASON_EMPTY_CONFIDENCE_LEVELS
    for alpha in config.confidence_levels:
        if not _is_finite(alpha) or alpha <= 0.0 or alpha >= 1.0:
            return REASON_CONFIDENCE_OUT_OF_RANGE
    if not _is_finite(config.horizon_days) or config.horizon_days <= 0.0:
        return REASON_HORIZON_OUT_OF_RANGE
    if config.method not in _KNOWN_METHODS:
        return REASON_INVALID_METHOD
    if config.min_exposure_count < 1:
        return REASON_INVALID_MIN_EXPOSURE_COUNT
    return None


def _correlation_lookup(
    matrix: Mapping[tuple[str, str], float] | None,
    symbol_a: str,
    symbol_b: str,
) -> float:
    if symbol_a == symbol_b:
        return 1.0
    if matrix is None:
        return 0.0
    raw = matrix.get((symbol_a, symbol_b))
    if raw is None:
        raw = matrix.get((symbol_b, symbol_a))
    if raw is None or not _is_finite(raw):
        return 0.0
    return min(max(float(raw), -1.0), 1.0)


def _first_order_variance_split(
    exposures: Sequence[PortfolioGreekExposure],
    correlation_matrix: Mapping[tuple[str, str], float] | None,
    horizon_days: float,
) -> tuple[float, dict[str, float]]:
    accumulator = 0.0
    contributions: dict[str, float] = {}
    for i, exp_i in enumerate(exposures):
        row = 0.0
        for j, exp_j in enumerate(exposures):
            rho = (
                1.0
                if i == j
                else _correlation_lookup(correlation_matrix, exp_i.symbol, exp_j.symbol)
            )
            row += exp_i.delta_dollar * exp_j.delta_dollar * rho * exp_i.daily_vol * exp_j.daily_vol
        accumulator += row
        contributions[exp_i.symbol] = contributions.get(exp_i.symbol, 0.0) + row * horizon_days
    return accumulator * horizon_days, contributions


def _normalize_contributions(
    total_variance: float,
    contributions: Mapping[str, float],
) -> dict[str, float]:
    if not _is_finite(total_variance) or total_variance <= 0.0:
        return {}
    shares = {symbol: value / total_variance for symbol, value in contributions.items()}
    return shares if all(_is_finite(value) for value in shares.values()) else {}


def _compute_gamma_mean_and_extra_variance(
    exposures: Sequence[PortfolioGreekExposure],
    horizon_days: float,
) -> tuple[float, float]:
    mean = 0.0
    extra_variance = 0.0
    for exp in exposures:
        per_sym_var = exp.daily_vol * exp.daily_vol
        mean += 0.5 * exp.gamma_dollar * per_sym_var * horizon_days
        extra_variance += 0.5 * (exp.gamma_dollar * per_sym_var) ** 2 * horizon_days * horizon_days
    return mean, extra_variance


def _empty_result(
    *,
    status: VarStatus,
    reason_code: str,
    method: VarMethod,
    config: VarConfig,
    exposures_used: int = 0,
    exposures_skipped: int = 0,
) -> VarResult:
    return VarResult(
        status=status,
        reason_code=reason_code,
        method=method,
        var_at_level={},
        cvar_at_level={},
        portfolio_mean_pnl=0.0,
        portfolio_stddev_pnl=0.0,
        exposures_used_count=exposures_used,
        exposures_skipped_count=exposures_skipped,
        config_snapshot=config,
    )


def _run_bootstrap(
    exposures: Sequence[PortfolioGreekExposure],
    config: VarConfig,
    return_panel: ReturnPanel,
) -> BootstrapVarResult:
    return bootstrap_portfolio_var(
        legs=exposures,
        panel=return_panel,
        confidence_levels=config.confidence_levels,
        horizon_days=config.horizon_days,
        resamples=config.bootstrap_resamples,
        block_size=config.bootstrap_block_size,
        seed=config.bootstrap_seed,
        min_observations=config.bootstrap_min_observations,
    )


def _bootstrap_result(
    *,
    exposures: Sequence[PortfolioGreekExposure],
    config: VarConfig,
    return_panel: ReturnPanel | None,
    contributions: Mapping[str, float],
    skipped: int,
) -> VarResult:
    if return_panel is None:
        return VarResult(
            status=VarStatus.INSUFFICIENT_OBSERVATIONS,
            reason_code=REASON_MISSING_RETURN_PANEL,
            method=config.method,
            var_at_level={},
            cvar_at_level={},
            portfolio_mean_pnl=0.0,
            portfolio_stddev_pnl=0.0,
            exposures_used_count=len(exposures),
            exposures_skipped_count=skipped,
            config_snapshot=config,
            risk_contributions=contributions,
        )
    outcome = _run_bootstrap(exposures, config, return_panel)
    if outcome.status is BootstrapVarStatus.OK:
        status = VarStatus.OK
        reason_code = REASON_OK
    elif outcome.status in _BOOTSTRAP_CONFIG_FAULTS:
        status = VarStatus.INVALID_CONFIG
        reason_code = outcome.reason_code
    else:
        status = VarStatus.INSUFFICIENT_OBSERVATIONS
        reason_code = outcome.reason_code
    return VarResult(
        status=status,
        reason_code=reason_code,
        method=config.method,
        var_at_level=outcome.var_at_level,
        cvar_at_level=outcome.cvar_at_level,
        portfolio_mean_pnl=outcome.mean_pnl,
        portfolio_stddev_pnl=outcome.stddev_pnl,
        exposures_used_count=len(exposures),
        exposures_skipped_count=skipped,
        config_snapshot=config,
        risk_contributions=contributions,
        bootstrap=outcome,
    )


def compute_parametric_var(
    *,
    exposures: Sequence[object],
    config: VarConfig | None = None,
    correlation_matrix: Mapping[tuple[str, str], float] | None = None,
    return_panel: ReturnPanel | None = None,
) -> VarResult:
    """Compute VaR, CVaR, and signed Euler variance contributions without raising."""
    effective_config = config or DEFAULT_VAR_CONFIG
    config_reason = _validate_config(effective_config)
    if config_reason is not None:
        return _empty_result(
            status=VarStatus.INVALID_CONFIG,
            reason_code=config_reason,
            method=effective_config.method,
            config=effective_config,
        )

    typed_exposures: list[PortfolioGreekExposure] = []
    skipped = 0
    for item in exposures:
        coerced = coerce_exposure(item)
        if coerced is None:
            skipped += 1
            continue
        typed_exposures.append(coerced)

    if not typed_exposures and skipped > 0:
        return _empty_result(
            status=VarStatus.NO_EXPOSURES,
            reason_code=REASON_ALL_EXPOSURES_INVALID,
            method=effective_config.method,
            config=effective_config,
            exposures_skipped=skipped,
        )
    if not typed_exposures:
        return _empty_result(
            status=VarStatus.NO_EXPOSURES,
            reason_code=REASON_NO_EXPOSURES,
            method=effective_config.method,
            config=effective_config,
        )
    if len(typed_exposures) < effective_config.min_exposure_count:
        return _empty_result(
            status=VarStatus.NO_EXPOSURES,
            reason_code=REASON_BELOW_MIN_EXPOSURE_COUNT,
            method=effective_config.method,
            config=effective_config,
            exposures_used=len(typed_exposures),
            exposures_skipped=skipped,
        )

    first_order_variance, raw_contributions = _first_order_variance_split(
        typed_exposures, correlation_matrix, effective_config.horizon_days
    )
    contributions = _normalize_contributions(first_order_variance, raw_contributions)

    if effective_config.method is VarMethod.HISTORICAL_BOOTSTRAP:
        return _bootstrap_result(
            exposures=typed_exposures,
            config=effective_config,
            return_panel=return_panel,
            contributions=contributions,
            skipped=skipped,
        )

    if effective_config.method == VarMethod.DELTA_GAMMA:
        gamma_mean, gamma_extra_variance = _compute_gamma_mean_and_extra_variance(
            typed_exposures, effective_config.horizon_days
        )
    else:
        gamma_mean = 0.0
        gamma_extra_variance = 0.0

    evidence = (
        None
        if return_panel is None
        else _run_bootstrap(typed_exposures, effective_config, return_panel)
    )
    total_variance = max(first_order_variance + gamma_extra_variance, 0.0)
    stddev_pnl = math.sqrt(total_variance)

    var_at_level: dict[float, float] = {}
    cvar_at_level: dict[float, float] = {}
    for alpha in effective_config.confidence_levels:
        z_alpha = normal_ppf(alpha)
        var_value = -gamma_mean + z_alpha * stddev_pnl
        if not _is_finite(var_value) or var_value < 0.0:
            var_value = max(var_value, 0.0)
        cvar_value = -gamma_mean + stddev_pnl * (norm_pdf(z_alpha) / (1.0 - alpha))
        if not _is_finite(cvar_value) or cvar_value < 0.0:
            cvar_value = max(cvar_value, 0.0)
        cvar_value = max(cvar_value, var_value)
        var_at_level[alpha] = var_value
        cvar_at_level[alpha] = cvar_value

    return VarResult(
        status=VarStatus.OK,
        reason_code=REASON_OK,
        method=effective_config.method,
        var_at_level=var_at_level,
        cvar_at_level=cvar_at_level,
        portfolio_mean_pnl=gamma_mean,
        portfolio_stddev_pnl=stddev_pnl,
        exposures_used_count=len(typed_exposures),
        exposures_skipped_count=skipped,
        config_snapshot=effective_config,
        risk_contributions=contributions,
        bootstrap=evidence,
    )


def risk_contributions(
    exposures: Sequence[object],
    correlation_matrix: Mapping[tuple[str, str], float] | None = None,
) -> Mapping[str, float]:
    """Signed Euler percentage variance contributions summing to ``1.0`` (never clamped)."""
    typed: list[PortfolioGreekExposure] = []
    for item in exposures:
        coerced = coerce_exposure(item)
        if coerced is not None:
            typed.append(coerced)
    if not typed:
        return {}
    total, raw = _first_order_variance_split(typed, correlation_matrix, 1.0)
    return _normalize_contributions(total, raw)


def standard_normal_quantile(alpha: float) -> float:
    """Inverse standard-normal CDF delegated to ``core.statistics.normal_ppf``."""
    return normal_ppf(alpha)


def standard_normal_pdf(z: float) -> float:
    """Standard-normal PDF delegated to ``core.pricing.norm_pdf``."""
    return norm_pdf(z)


__all__ = [
    "DEFAULT_VAR_CONFIG",
    "MIN_BOOTSTRAP_OBSERVATIONS",
    "REASON_ALL_EXPOSURES_INVALID",
    "REASON_BELOW_MIN_EXPOSURE_COUNT",
    "REASON_CONFIDENCE_OUT_OF_RANGE",
    "REASON_EMPTY_CONFIDENCE_LEVELS",
    "REASON_HORIZON_OUT_OF_RANGE",
    "REASON_INSUFFICIENT_OBSERVATIONS",
    "REASON_INVALID_METHOD",
    "REASON_INVALID_MIN_EXPOSURE_COUNT",
    "REASON_MISSING_RETURN_PANEL",
    "REASON_NO_EXPOSURES",
    "REASON_OK",
    "BootstrapVarResult",
    "BootstrapVarStatus",
    "PortfolioGreekExposure",
    "ReturnPanel",
    "VarConfig",
    "VarMethod",
    "VarResult",
    "VarStatus",
    "coerce_exposure",
    "compute_parametric_var",
    "risk_contributions",
    "standard_normal_pdf",
    "standard_normal_quantile",
]
