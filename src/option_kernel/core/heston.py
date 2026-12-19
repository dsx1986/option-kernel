"""Pure-Python Heston (1993) semi-analytic European option pricer.

Implements the Albrecher et al. (2006) "little trap" stabilized characteristic
function to avoid branch-cut discontinuities at longer maturities, composite
trapezoidal integration of the P1/P2 probabilities, put-call parity for puts,
and safeguarded Newton-Raphson BSM implied-volatility inversion.

All entry points return typed ``HestonPriceResult`` values and never raise.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.pricing import norm_cdf, norm_pdf

REASON_OK: Final[str] = "ok"
REASON_INVALID_PARAMETERS: Final[str] = "invalid_parameters"
REASON_INVALID_CONTRACT: Final[str] = "invalid_contract"
REASON_NUMERICAL_OVERFLOW: Final[str] = "numerical_overflow"
REASON_INTEGRATION_FAILED: Final[str] = "integration_failed"
REASON_INVERSION_FAILED: Final[str] = "inversion_failed"
REASON_NEGATIVE_PRICE: Final[str] = "negative_price"
REASON_INVALID_OPTION_TYPE: Final[str] = "invalid_option_type"

_DEFAULT_INTEGRATION_UPPER: Final[float] = 200.0
_DEFAULT_INTEGRATION_STEP: Final[float] = 0.5
_DEFAULT_INVERSION_MAX_ITER: Final[int] = 80
_DEFAULT_INVERSION_TOLERANCE: Final[float] = 1.0e-7
_INTEGRATION_LOWER_EPS: Final[float] = 1.0e-6
_MIN_IV_SEARCH: Final[float] = 1.0e-4
_MAX_IV_SEARCH: Final[float] = 5.0
_OPTION_TYPE_CALL: Final[str] = "call"
_OPTION_TYPE_PUT: Final[str] = "put"


class HestonPricingStatus(StrEnum):
    """Typed outcome enum for one Heston pricing call."""

    OK = "ok"
    INVALID_PARAMETERS = "invalid_parameters"
    INVALID_CONTRACT = "invalid_contract"
    INVALID_OPTION_TYPE = "invalid_option_type"
    NUMERICAL_OVERFLOW = "numerical_overflow"
    INTEGRATION_FAILED = "integration_failed"
    INVERSION_FAILED = "inversion_failed"
    NEGATIVE_PRICE = "negative_price"


@dataclass(frozen=True, slots=True)
class HestonParameters:
    """Five-parameter Heston (1993) risk-neutral specification."""

    kappa: float
    theta: float
    sigma_v: float
    rho: float
    v_0: float


@dataclass(frozen=True, slots=True)
class HestonPricingConfig:
    """Numerical integration and IV-inversion settings."""

    integration_upper_bound: float = _DEFAULT_INTEGRATION_UPPER
    integration_step: float = _DEFAULT_INTEGRATION_STEP
    inversion_max_iterations: int = _DEFAULT_INVERSION_MAX_ITER
    inversion_tolerance: float = _DEFAULT_INVERSION_TOLERANCE


@dataclass(frozen=True, slots=True)
class HestonPriceResult:
    """Typed return; ``price`` is 0.0 on failure and ``implied_vol`` is NaN."""

    status: HestonPricingStatus
    reason_code: str
    price: float
    implied_vol: float


def _failure(status: HestonPricingStatus, reason: str) -> HestonPriceResult:
    return HestonPriceResult(
        status=status,
        reason_code=reason,
        price=0.0,
        implied_vol=float("nan"),
    )


def _validate_inputs(
    *,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    dividend_yield: float,
    params: HestonParameters,
    config: HestonPricingConfig,
) -> HestonPriceResult | None:
    invalid_contract = _failure(
        HestonPricingStatus.INVALID_CONTRACT,
        REASON_INVALID_CONTRACT,
    )
    if not all(
        math.isfinite(v) for v in (spot, strike, time_to_expiry, risk_free_rate, dividend_yield)
    ):
        return invalid_contract
    if spot <= 0.0 or strike <= 0.0 or time_to_expiry <= 0.0:
        return invalid_contract
    invalid_params = _failure(
        HestonPricingStatus.INVALID_PARAMETERS,
        REASON_INVALID_PARAMETERS,
    )
    if not all(
        math.isfinite(v)
        for v in (params.kappa, params.theta, params.sigma_v, params.rho, params.v_0)
    ):
        return invalid_params
    if params.kappa <= 0.0 or params.theta <= 0.0 or params.sigma_v <= 0.0 or params.v_0 <= 0.0:
        return invalid_params
    if not -1.0 <= params.rho <= 1.0:
        return invalid_params
    if config.integration_upper_bound <= 0.0 or config.integration_step <= 0.0:
        return invalid_params
    if config.integration_step >= config.integration_upper_bound:
        return invalid_params
    if config.inversion_max_iterations <= 0 or config.inversion_tolerance <= 0.0:
        return invalid_params
    return None


def _heston_characteristic_function(
    *,
    j: int,
    u: float,
    spot: float,
    time_to_expiry: float,
    risk_free_rate: float,
    dividend_yield: float,
    params: HestonParameters,
) -> complex:
    if j == 1:
        u_j = 0.5
        b_j = params.kappa - params.rho * params.sigma_v
    else:
        u_j = -0.5
        b_j = params.kappa

    sigma_v = params.sigma_v
    rho = params.rho
    iu = 1j * u

    quad_a = (rho * sigma_v * iu - b_j) ** 2
    quad_b = sigma_v * sigma_v * (2.0 * u_j * iu - u * u)
    d = cmath.sqrt(quad_a - quad_b)

    numerator = b_j - rho * sigma_v * iu - d
    denominator = b_j - rho * sigma_v * iu + d
    g_hat = numerator / denominator

    exp_neg_dt = cmath.exp(-d * time_to_expiry)
    one_minus_g_exp = 1.0 - g_hat * exp_neg_dt
    one_minus_g = 1.0 - g_hat

    c_term = (risk_free_rate - dividend_yield) * iu * time_to_expiry + (
        params.kappa * params.theta / (sigma_v * sigma_v)
    ) * (numerator * time_to_expiry - 2.0 * cmath.log(one_minus_g_exp / one_minus_g))
    d_term = numerator / (sigma_v * sigma_v) * (1.0 - exp_neg_dt) / one_minus_g_exp
    return cmath.exp(c_term + d_term * params.v_0 + iu * math.log(spot))


def _probability_integral(
    *,
    j: int,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    dividend_yield: float,
    params: HestonParameters,
    config: HestonPricingConfig,
) -> float:
    log_k = math.log(strike)
    upper = config.integration_upper_bound
    n_steps = max(round((upper - _INTEGRATION_LOWER_EPS) / config.integration_step), 8)
    actual_step = (upper - _INTEGRATION_LOWER_EPS) / n_steps

    integral = 0.0
    for i in range(n_steps + 1):
        u = _INTEGRATION_LOWER_EPS + i * actual_step
        f_j = _heston_characteristic_function(
            j=j,
            u=u,
            spot=spot,
            time_to_expiry=time_to_expiry,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            params=params,
        )
        integrand = (cmath.exp(-1j * u * log_k) * f_j / (1j * u)).real
        weight = 0.5 if i in (0, n_steps) else 1.0
        integral += weight * integrand

    return 0.5 + (integral * actual_step) / math.pi


def _bs_call_value(
    *,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    dividend_yield: float,
    sigma: float,
) -> float:
    discount_q = math.exp(-dividend_yield * time_to_expiry)
    discount_r = math.exp(-risk_free_rate * time_to_expiry)
    if sigma <= 0.0 or time_to_expiry <= 0.0:
        return max(spot * discount_q - strike * discount_r, 0.0)
    sqrt_t = math.sqrt(time_to_expiry)
    drift = (risk_free_rate - dividend_yield + 0.5 * sigma * sigma) * time_to_expiry
    d1 = (math.log(spot / strike) + drift) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return spot * discount_q * norm_cdf(d1) - strike * discount_r * norm_cdf(d2)


def _bs_vega(
    *,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    dividend_yield: float,
    sigma: float,
) -> float:
    if sigma <= 0.0 or time_to_expiry <= 0.0:
        return 0.0
    sqrt_t = math.sqrt(time_to_expiry)
    drift = (risk_free_rate - dividend_yield + 0.5 * sigma * sigma) * time_to_expiry
    d1 = (math.log(spot / strike) + drift) / (sigma * sqrt_t)
    return spot * math.exp(-dividend_yield * time_to_expiry) * sqrt_t * norm_pdf(d1)


def _invert_implied_vol(
    *,
    target_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    dividend_yield: float,
    option_type: str,
    seed: float,
    max_iterations: int,
    tolerance: float,
) -> float | None:
    discount_q = math.exp(-dividend_yield * time_to_expiry)
    discount_r = math.exp(-risk_free_rate * time_to_expiry)
    intrinsic_call = max(spot * discount_q - strike * discount_r, 0.0)
    target_call = (
        target_price
        if option_type == _OPTION_TYPE_CALL
        else target_price + spot * discount_q - strike * discount_r
    )
    if target_call < intrinsic_call - 1.0e-6:
        return None

    sigma = max(min(seed, _MAX_IV_SEARCH), _MIN_IV_SEARCH)
    for _ in range(max_iterations):
        price = _bs_call_value(
            spot=spot,
            strike=strike,
            time_to_expiry=time_to_expiry,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            sigma=sigma,
        )
        diff = price - target_call
        if abs(diff) < tolerance:
            return sigma
        vega = _bs_vega(
            spot=spot,
            strike=strike,
            time_to_expiry=time_to_expiry,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            sigma=sigma,
        )
        if vega < 1.0e-10:
            return None
        sigma_next = sigma - diff / vega
        if not math.isfinite(sigma_next):
            return None
        sigma = max(min(sigma_next, _MAX_IV_SEARCH), _MIN_IV_SEARCH)
    return None


def compute_heston_call_price(
    *,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    dividend_yield: float,
    params: HestonParameters,
    config: HestonPricingConfig | None = None,
) -> HestonPriceResult:
    """Heston (1993) European call price via P1-P2 semi-analytic integration."""
    cfg = config or HestonPricingConfig()
    validation = _validate_inputs(
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        params=params,
        config=cfg,
    )
    if validation is not None:
        return validation

    try:
        p1 = _probability_integral(
            j=1,
            spot=spot,
            strike=strike,
            time_to_expiry=time_to_expiry,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            params=params,
            config=cfg,
        )
        p2 = _probability_integral(
            j=2,
            spot=spot,
            strike=strike,
            time_to_expiry=time_to_expiry,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            params=params,
            config=cfg,
        )
    except (OverflowError, ValueError):
        return _failure(HestonPricingStatus.INTEGRATION_FAILED, REASON_INTEGRATION_FAILED)

    if not (math.isfinite(p1) and math.isfinite(p2)):
        return _failure(HestonPricingStatus.NUMERICAL_OVERFLOW, REASON_NUMERICAL_OVERFLOW)

    call_value = (
        spot * math.exp(-dividend_yield * time_to_expiry) * p1
        - strike * math.exp(-risk_free_rate * time_to_expiry) * p2
    )
    if not math.isfinite(call_value):
        return _failure(HestonPricingStatus.NUMERICAL_OVERFLOW, REASON_NUMERICAL_OVERFLOW)

    # Absorb O(step^2) quadrature noise on deep-OTM options while rejecting real negatives.
    noise_tolerance = max(spot * 0.01, 1.0e-3)
    if call_value < -noise_tolerance:
        return _failure(HestonPricingStatus.NEGATIVE_PRICE, REASON_NEGATIVE_PRICE)

    return HestonPriceResult(
        status=HestonPricingStatus.OK,
        reason_code=REASON_OK,
        price=max(call_value, 0.0),
        implied_vol=float("nan"),
    )


def compute_heston_put_price(
    *,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    dividend_yield: float,
    params: HestonParameters,
    config: HestonPricingConfig | None = None,
) -> HestonPriceResult:
    """European put price via put-call parity on ``compute_heston_call_price``."""
    call_result = compute_heston_call_price(
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        params=params,
        config=config,
    )
    if call_result.status is not HestonPricingStatus.OK:
        return call_result

    put_value = (
        call_result.price
        - spot * math.exp(-dividend_yield * time_to_expiry)
        + strike * math.exp(-risk_free_rate * time_to_expiry)
    )
    if not math.isfinite(put_value):
        return _failure(HestonPricingStatus.NUMERICAL_OVERFLOW, REASON_NUMERICAL_OVERFLOW)

    noise_tolerance = max(spot * 0.01, 1.0e-3)
    if put_value < -noise_tolerance:
        return _failure(HestonPricingStatus.NEGATIVE_PRICE, REASON_NEGATIVE_PRICE)

    return HestonPriceResult(
        status=HestonPricingStatus.OK,
        reason_code=REASON_OK,
        price=max(put_value, 0.0),
        implied_vol=float("nan"),
    )


def compute_heston_implied_vol(
    *,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    dividend_yield: float,
    params: HestonParameters,
    option_type: str,
    config: HestonPricingConfig | None = None,
) -> HestonPriceResult:
    """Price under Heston then invert to BSM implied volatility via Newton-Raphson."""
    if option_type not in (_OPTION_TYPE_CALL, _OPTION_TYPE_PUT):
        return _failure(HestonPricingStatus.INVALID_OPTION_TYPE, REASON_INVALID_OPTION_TYPE)

    pricer = (
        compute_heston_call_price if option_type == _OPTION_TYPE_CALL else compute_heston_put_price
    )
    price_result = pricer(
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        params=params,
        config=config,
    )
    if price_result.status is not HestonPricingStatus.OK:
        return price_result

    cfg = config or HestonPricingConfig()
    iv = _invert_implied_vol(
        target_price=price_result.price,
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        option_type=option_type,
        seed=math.sqrt(max(params.v_0, _MIN_IV_SEARCH**2)),
        max_iterations=cfg.inversion_max_iterations,
        tolerance=cfg.inversion_tolerance,
    )
    if iv is None or not math.isfinite(iv) or iv <= 0.0:
        return _failure(HestonPricingStatus.INVERSION_FAILED, REASON_INVERSION_FAILED)

    return HestonPriceResult(
        status=HestonPricingStatus.OK,
        reason_code=REASON_OK,
        price=price_result.price,
        implied_vol=iv,
    )


__all__ = [
    "REASON_INTEGRATION_FAILED",
    "REASON_INVALID_CONTRACT",
    "REASON_INVALID_OPTION_TYPE",
    "REASON_INVALID_PARAMETERS",
    "REASON_INVERSION_FAILED",
    "REASON_NEGATIVE_PRICE",
    "REASON_NUMERICAL_OVERFLOW",
    "REASON_OK",
    "HestonParameters",
    "HestonPriceResult",
    "HestonPricingConfig",
    "HestonPricingStatus",
    "compute_heston_call_price",
    "compute_heston_implied_vol",
    "compute_heston_put_price",
]
