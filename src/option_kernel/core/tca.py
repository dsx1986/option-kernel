"""Square-root market impact with split-invariant marginal participation tracking.

Implements ``Impact = sigma * eta * sqrt(Q / V)`` against the instrument's own
liquidity (never underlying volume), requires explicit ``eta_source`` provenance
(``measured:`` vs. ``stated:``), and provides ``TimestampParticipationLedger`` so
splitting an order across multiple clips in the same timestamp telescopes to the
exact same total impact cost as an undivided order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

CALIBRATED_ETA_PREFIX: Final[str] = "measured:"
STATED_ETA_PREFIX: Final[str] = "stated:"


def _finite_or_zero(value: float) -> float:
    return float(value) if math.isfinite(value) else 0.0


class ImpactStatus(StrEnum):
    """Typed outcome for participation and square-root impact calculations."""

    OK = "ok"
    NON_FINITE_INPUT = "non_finite_input"
    NON_POSITIVE_VOLATILITY = "non_positive_volatility"
    NON_POSITIVE_ETA = "non_positive_eta"
    NEGATIVE_PARTICIPATION = "negative_participation"
    NON_POSITIVE_LIQUIDITY = "non_positive_liquidity"
    UNKNOWN_ETA_SOURCE = "unknown_eta_source"
    NON_FINITE_COMBINED_CHARGE = "non_finite_combined_charge"


@dataclass(frozen=True, slots=True)
class ImpactResult:
    """Expected square-root market impact with calibration provenance."""

    status: ImpactStatus
    impact_fraction: float | None
    impact_bps: float | None
    participation: float
    sigma: float
    eta: float
    eta_source: str

    @property
    def is_ok(self) -> bool:
        return self.status is ImpactStatus.OK

    @property
    def is_calibrated(self) -> bool:
        return self.eta_source.startswith(CALIBRATED_ETA_PREFIX)


@dataclass(frozen=True, slots=True)
class ParticipationResult:
    """Clip participation charged at its marginal share of combined timestamp volume."""

    status: ImpactStatus
    participation: float | None
    order_contracts: float
    liquidity_contracts: float
    liquidity_basis: str
    prior_contracts: float

    @property
    def is_ok(self) -> bool:
        return self.status is ImpactStatus.OK

    @property
    def clip_participation(self) -> float | None:
        if not self.is_ok:
            return None
        return self.order_contracts / self.liquidity_contracts

    @property
    def combined_participation(self) -> float | None:
        if not self.is_ok:
            return None
        return (self.prior_contracts + self.order_contracts) / self.liquidity_contracts

    @property
    def is_split_charge(self) -> bool:
        return self.prior_contracts > 0.0


def _failed_participation(
    status: ImpactStatus,
    *,
    order_contracts: float,
    liquidity_contracts: float,
    liquidity_basis: str,
    prior_contracts: float,
) -> ParticipationResult:
    return ParticipationResult(
        status=status,
        participation=None,
        order_contracts=_finite_or_zero(order_contracts),
        liquidity_contracts=_finite_or_zero(liquidity_contracts),
        liquidity_basis=liquidity_basis,
        prior_contracts=_finite_or_zero(prior_contracts),
    )


def _marginal_participation(
    *,
    prior_contracts: float,
    order_contracts: float,
    liquidity_contracts: float,
) -> float | None:
    # Telescope W(prior + order) - W(prior) where W(x) = x * sqrt(x / V).
    combined = prior_contracts + order_contracts
    increment = combined * math.sqrt(combined) - prior_contracts * math.sqrt(prior_contracts)
    per_contract = increment / order_contracts
    marginal = per_contract * per_contract / liquidity_contracts
    return marginal if math.isfinite(marginal) else None


def option_participation(
    *,
    order_contracts: float,
    liquidity_contracts: float,
    liquidity_basis: str = "contract_daily_volume",
    prior_contracts_in_timestamp: float = 0.0,
) -> ParticipationResult:
    """Compute contract participation, telescoping split clips when ``prior > 0``."""
    if not (
        math.isfinite(order_contracts)
        and math.isfinite(liquidity_contracts)
        and math.isfinite(prior_contracts_in_timestamp)
    ):
        return _failed_participation(
            ImpactStatus.NON_FINITE_INPUT,
            order_contracts=0.0,
            liquidity_contracts=0.0,
            liquidity_basis=liquidity_basis,
            prior_contracts=0.0,
        )
    if order_contracts < 0.0 or prior_contracts_in_timestamp < 0.0:
        return _failed_participation(
            ImpactStatus.NEGATIVE_PARTICIPATION,
            order_contracts=order_contracts,
            liquidity_contracts=liquidity_contracts,
            liquidity_basis=liquidity_basis,
            prior_contracts=prior_contracts_in_timestamp,
        )
    if liquidity_contracts <= 0.0:
        return _failed_participation(
            ImpactStatus.NON_POSITIVE_LIQUIDITY,
            order_contracts=order_contracts,
            liquidity_contracts=liquidity_contracts,
            liquidity_basis=liquidity_basis,
            prior_contracts=prior_contracts_in_timestamp,
        )

    charged = order_contracts / liquidity_contracts
    if prior_contracts_in_timestamp > 0.0 and order_contracts > 0.0:
        marginal = _marginal_participation(
            prior_contracts=prior_contracts_in_timestamp,
            order_contracts=order_contracts,
            liquidity_contracts=liquidity_contracts,
        )
        if marginal is None:
            return _failed_participation(
                ImpactStatus.NON_FINITE_COMBINED_CHARGE,
                order_contracts=order_contracts,
                liquidity_contracts=liquidity_contracts,
                liquidity_basis=liquidity_basis,
                prior_contracts=prior_contracts_in_timestamp,
            )
        charged = marginal
    return ParticipationResult(
        status=ImpactStatus.OK,
        participation=charged,
        order_contracts=order_contracts,
        liquidity_contracts=liquidity_contracts,
        liquidity_basis=liquidity_basis,
        prior_contracts=prior_contracts_in_timestamp,
    )


def _failed_impact(
    status: ImpactStatus,
    sigma: float,
    participation: float,
    eta: float,
    eta_source: str,
) -> ImpactResult:
    return ImpactResult(
        status=status,
        impact_fraction=None,
        impact_bps=None,
        participation=_finite_or_zero(participation),
        sigma=_finite_or_zero(sigma),
        eta=_finite_or_zero(eta),
        eta_source=eta_source,
    )


def square_root_impact(
    *,
    sigma: float,
    participation: float,
    eta: float,
    eta_source: str,
) -> ImpactResult:
    """Estimate expected fractional and bps impact under ``sigma * eta * sqrt(Q / V)``."""
    if not all(math.isfinite(value) for value in (sigma, participation, eta)):
        return _failed_impact(ImpactStatus.NON_FINITE_INPUT, sigma, participation, eta, eta_source)
    if not eta_source.startswith((CALIBRATED_ETA_PREFIX, STATED_ETA_PREFIX)):
        return _failed_impact(
            ImpactStatus.UNKNOWN_ETA_SOURCE, sigma, participation, eta, eta_source
        )
    if sigma <= 0.0:
        return _failed_impact(
            ImpactStatus.NON_POSITIVE_VOLATILITY, sigma, participation, eta, eta_source
        )
    if eta <= 0.0:
        return _failed_impact(ImpactStatus.NON_POSITIVE_ETA, sigma, participation, eta, eta_source)
    if participation < 0.0:
        return _failed_impact(
            ImpactStatus.NEGATIVE_PARTICIPATION, sigma, participation, eta, eta_source
        )

    impact = sigma * eta * math.sqrt(participation)
    return ImpactResult(
        status=ImpactStatus.OK,
        impact_fraction=impact,
        impact_bps=impact * 10_000.0,
        participation=participation,
        sigma=sigma,
        eta=eta,
        eta_source=eta_source,
    )


class TimestampParticipationLedger:
    """Per-instrument cumulative charged contracts within the current timestamp key."""

    __slots__ = ("_charged",)

    def __init__(self) -> None:
        self._charged: dict[str, tuple[str, float]] = {}

    def charged_contracts(self, *, instrument: str, timestamp_key: str) -> float:
        held = self._charged.get(instrument)
        if held is None or held[0] != timestamp_key:
            return 0.0
        return held[1]

    def charge_clip(
        self,
        *,
        instrument: str,
        timestamp_key: str,
        order_contracts: float,
        liquidity_contracts: float,
        liquidity_basis: str = "contract_daily_volume",
    ) -> ParticipationResult:
        # Blank identity is ungrouped; never lump unrelated orders together.
        if not instrument.strip() or not timestamp_key.strip():
            return option_participation(
                order_contracts=order_contracts,
                liquidity_contracts=liquidity_contracts,
                liquidity_basis=liquidity_basis,
            )
        prior = self.charged_contracts(instrument=instrument, timestamp_key=timestamp_key)
        result = option_participation(
            order_contracts=order_contracts,
            liquidity_contracts=liquidity_contracts,
            liquidity_basis=liquidity_basis,
            prior_contracts_in_timestamp=prior,
        )
        if result.is_ok:
            self._charged[instrument] = (timestamp_key, prior + order_contracts)
        return result

    def release(self, *, instrument: str) -> None:
        self._charged.pop(instrument, None)

    def clear(self) -> None:
        self._charged.clear()


__all__ = [
    "CALIBRATED_ETA_PREFIX",
    "STATED_ETA_PREFIX",
    "ImpactResult",
    "ImpactStatus",
    "ParticipationResult",
    "TimestampParticipationLedger",
    "option_participation",
    "square_root_impact",
]
