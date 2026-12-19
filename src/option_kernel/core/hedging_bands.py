"""Whalley & Wilmott (1997) asymptotic no-transaction delta-hedging band.

For exponential utility ``U(W) = -exp(-gamma * W)`` with proportional trading
cost rate ``kappa`` (dollars per dollar of underlying notional), the optimal
no-transaction half-width around target delta is:

    H = ( (3/2) * exp(-r * tau) * kappa * S * Gamma^2 / gamma )^(1/3)

Every input carries its unit explicitly. Absent or zero gamma/cost returns a
typed refusal rather than ``0.0`` so downstream engines never misread missing
inputs as "rehedge on every tick".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

_WW_NUMERATOR: Final[float] = 1.5
DEFAULT_CONTRACT_MULTIPLIER: Final[int] = 100


class NoTransactionBandStatus(StrEnum):
    """Typed outcome for a Whalley-Wilmott band calculation."""

    OK = "ok"
    UNKNOWN_GAMMA = "unknown_gamma"
    ZERO_GAMMA = "zero_gamma"
    UNKNOWN_COST = "unknown_cost"
    ZERO_COST = "zero_cost"
    INVALID_SPOT = "invalid_spot"
    INVALID_RISK_AVERSION = "invalid_risk_aversion"
    INVALID_TAU = "invalid_tau"


@dataclass(frozen=True, slots=True)
class BandInputs:
    """Echoed calculation inputs with explicit unit names."""

    spot_dollars: float
    book_gamma_delta_shares_per_dollar: float
    cost_rate_fraction_of_notional: float
    risk_aversion_per_dollar: float
    tau_years: float
    rate_annual: float


@dataclass(frozen=True, slots=True)
class NoTransactionBand:
    """Computed half-width in delta-shares and contract-units, or typed refusal."""

    status: NoTransactionBandStatus
    half_width_delta_shares: float | None
    half_width_contract_units: float | None
    contract_multiplier: int
    inputs: BandInputs | None

    @property
    def is_ok(self) -> bool:
        return self.status is NoTransactionBandStatus.OK


class BandBindingStatus(StrEnum):
    """Which half-width would trigger a rehedge first."""

    FLAT_TIGHTER = "flat_tighter"
    COMPUTED_TIGHTER = "computed_tighter"
    EQUAL = "equal"
    COMPUTED_UNAVAILABLE = "computed_unavailable"


@dataclass(frozen=True, slots=True)
class BandComparison:
    """Side-by-side comparison of flat vs. asymptotic hedging bands."""

    status: BandBindingStatus
    flat_half_width_contract_units: float
    computed_half_width_contract_units: float | None
    computed_over_flat_ratio: float | None
    tighter_band: str
    enforced_band: str
    enforced_band_contract_units: float


def _unusable(value: float | None) -> bool:
    return value is None or not math.isfinite(value)


def _no_band(status: NoTransactionBandStatus, contract_multiplier: int) -> NoTransactionBand:
    return NoTransactionBand(
        status=status,
        half_width_delta_shares=None,
        half_width_contract_units=None,
        contract_multiplier=max(1, int(contract_multiplier)),
        inputs=None,
    )


def _rejection(
    *,
    spot_dollars: float,
    book_gamma: float | None,
    cost_rate: float | None,
    risk_aversion: float,
    tau_years: float,
    rate_annual: float,
) -> NoTransactionBandStatus | None:
    checks: tuple[tuple[bool, NoTransactionBandStatus], ...] = (
        (_unusable(spot_dollars) or spot_dollars <= 0.0, NoTransactionBandStatus.INVALID_SPOT),
        (_unusable(book_gamma), NoTransactionBandStatus.UNKNOWN_GAMMA),
        (book_gamma == 0.0, NoTransactionBandStatus.ZERO_GAMMA),
        (
            _unusable(cost_rate) or (cost_rate is not None and cost_rate < 0.0),
            NoTransactionBandStatus.UNKNOWN_COST,
        ),
        (cost_rate == 0.0, NoTransactionBandStatus.ZERO_COST),
        (
            _unusable(risk_aversion) or risk_aversion <= 0.0,
            NoTransactionBandStatus.INVALID_RISK_AVERSION,
        ),
        (
            _unusable(tau_years) or tau_years < 0.0 or _unusable(rate_annual),
            NoTransactionBandStatus.INVALID_TAU,
        ),
    )
    for failed, status in checks:
        if failed:
            return status
    return None


def whalley_wilmott_band(
    *,
    spot_dollars: float,
    book_gamma_delta_shares_per_dollar: float | None,
    cost_rate_fraction_of_notional: float | None,
    risk_aversion_per_dollar: float,
    tau_years: float = 0.0,
    rate_annual: float = 0.0,
    contract_multiplier: int = DEFAULT_CONTRACT_MULTIPLIER,
) -> NoTransactionBand:
    """Compute the Whalley-Wilmott no-transaction half-width in delta-shares."""
    rejection = _rejection(
        spot_dollars=spot_dollars,
        book_gamma=book_gamma_delta_shares_per_dollar,
        cost_rate=cost_rate_fraction_of_notional,
        risk_aversion=risk_aversion_per_dollar,
        tau_years=tau_years,
        rate_annual=rate_annual,
    )
    if rejection is not None:
        return _no_band(rejection, contract_multiplier)
    assert book_gamma_delta_shares_per_dollar is not None
    assert cost_rate_fraction_of_notional is not None

    discount = math.exp(-rate_annual * tau_years)
    gamma_sq = book_gamma_delta_shares_per_dollar * book_gamma_delta_shares_per_dollar
    cubed = (
        _WW_NUMERATOR
        * discount
        * cost_rate_fraction_of_notional
        * spot_dollars
        * gamma_sq
        / risk_aversion_per_dollar
    )
    if not math.isfinite(cubed) or cubed < 0.0:
        return _no_band(NoTransactionBandStatus.UNKNOWN_GAMMA, contract_multiplier)
    half_width = cubed ** (1.0 / 3.0)
    if not math.isfinite(half_width):
        return _no_band(NoTransactionBandStatus.UNKNOWN_GAMMA, contract_multiplier)
    multiplier = max(1, int(contract_multiplier))
    return NoTransactionBand(
        status=NoTransactionBandStatus.OK,
        half_width_delta_shares=half_width,
        half_width_contract_units=half_width / multiplier,
        contract_multiplier=multiplier,
        inputs=BandInputs(
            spot_dollars=spot_dollars,
            book_gamma_delta_shares_per_dollar=book_gamma_delta_shares_per_dollar,
            cost_rate_fraction_of_notional=cost_rate_fraction_of_notional,
            risk_aversion_per_dollar=risk_aversion_per_dollar,
            tau_years=tau_years,
            rate_annual=rate_annual,
        ),
    )


def cost_rate_from_round_trip_dollars(
    *,
    cost_dollars: float | None,
    shares_traded: float,
    spot_dollars: float,
) -> float | None:
    """Convert dollar trading cost into dimensionless ``kappa = cost / (|shares| * spot)``."""
    if cost_dollars is None or not math.isfinite(cost_dollars) or cost_dollars < 0.0:
        return None
    if not math.isfinite(shares_traded) or shares_traded == 0.0:
        return None
    if not math.isfinite(spot_dollars) or spot_dollars <= 0.0:
        return None
    return cost_dollars / (abs(shares_traded) * spot_dollars)


def compare_to_flat_band(
    *,
    computed: NoTransactionBand,
    flat_half_width_contract_units: float,
) -> BandComparison:
    """Compare asymptotic band against a flat incumbent band without altering enforcement."""
    computed_units = computed.half_width_contract_units
    if not computed.is_ok or computed_units is None:
        return BandComparison(
            status=BandBindingStatus.COMPUTED_UNAVAILABLE,
            flat_half_width_contract_units=flat_half_width_contract_units,
            computed_half_width_contract_units=None,
            computed_over_flat_ratio=None,
            tighter_band="flat",
            enforced_band="flat",
            enforced_band_contract_units=flat_half_width_contract_units,
        )
    ratio = (
        computed_units / flat_half_width_contract_units
        if flat_half_width_contract_units > 0.0
        else None
    )
    if computed_units < flat_half_width_contract_units:
        status, tighter = BandBindingStatus.COMPUTED_TIGHTER, "computed"
    elif computed_units > flat_half_width_contract_units:
        status, tighter = BandBindingStatus.FLAT_TIGHTER, "flat"
    else:
        status, tighter = BandBindingStatus.EQUAL, "equal"
    return BandComparison(
        status=status,
        flat_half_width_contract_units=flat_half_width_contract_units,
        computed_half_width_contract_units=computed_units,
        computed_over_flat_ratio=ratio,
        tighter_band=tighter,
        enforced_band="flat",
        enforced_band_contract_units=flat_half_width_contract_units,
    )


__all__ = [
    "DEFAULT_CONTRACT_MULTIPLIER",
    "BandBindingStatus",
    "BandComparison",
    "BandInputs",
    "NoTransactionBand",
    "NoTransactionBandStatus",
    "compare_to_flat_band",
    "cost_rate_from_round_trip_dollars",
    "whalley_wilmott_band",
]
