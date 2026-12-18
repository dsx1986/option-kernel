"""Dividend & early-assignment / expiration risk monitor with explicit coverage states.

Crucial invariant: an underlying absent from the dividend calendar is ALWAYS reported as
`CoverageState.UNCHECKED`, never silently treated as `CHECKED_CLEAR`.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.gates import GateClass, GateOutcome, GateVerdict
from option_kernel.core.stress import UnderlyingMarketState
from option_kernel.core.types import AccountSnapshot, OptionRight, Quote


class CoverageState(StrEnum):
    CHECKED_CLEAR = "CHECKED_CLEAR"
    UNCHECKED = "UNCHECKED"
    RISK_DETECTED = "RISK_DETECTED"


class AssignmentRiskReason(StrEnum):
    DIVIDEND_EXTRINSIC_SHORTFALL = "DIVIDEND_EXTRINSIC_SHORTFALL"
    EXPIRATION_PIN_DELIVERY = "EXPIRATION_PIN_DELIVERY"
    DIVIDEND_CALENDAR_UNCHECKED = "DIVIDEND_CALENDAR_UNCHECKED"
    EXTRINSIC_UNKNOWN_BEFORE_EX_DIV = "EXTRINSIC_UNKNOWN_BEFORE_EX_DIV"


class DividendCalendarEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    underlying: str = Field(min_length=1)
    checked_as_of: datetime
    next_ex_dividend_date: date | None = None
    cash_dividend_per_share: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))


class AssignmentMonitorConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dividend_lookahead_days: int = Field(default=3, ge=0)
    expiration_warning_dte: int = Field(default=1, ge=0)
    near_atm_pin_band_pct: Decimal = Field(default=Decimal("0.02"), ge=Decimal("0"))


class PositionAssignmentAssessment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_symbol: str
    underlying: str
    short_quantity: int = Field(gt=0)
    coverage: CoverageState
    reasons: tuple[AssignmentRiskReason, ...] = ()
    estimated_assignment_notional: Decimal = Field(ge=Decimal("0"))
    detail: str


class AssignmentMonitorReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    as_of: datetime
    overall_coverage: CoverageState
    assessments: tuple[PositionAssignmentAssessment, ...] = ()
    gate_verdicts: tuple[GateVerdict, ...] = ()


class EarlyAssignmentMonitor:
    """Evaluates short option early-assignment (ex-dividend) and expiration delivery obligations."""

    def __init__(self, config: AssignmentMonitorConfig | None = None) -> None:
        self._config = config or AssignmentMonitorConfig()

    def evaluate(
        self,
        *,
        account: AccountSnapshot,
        quotes: Mapping[str, Quote],
        market_states: Mapping[str, UnderlyingMarketState],
        dividend_calendar: Mapping[str, DividendCalendarEntry],
        as_of: datetime,
    ) -> AssignmentMonitorReport:
        assessments: list[PositionAssignmentAssessment] = []
        verdicts: list[GateVerdict] = []

        short_positions = [p for p in account.positions if p.quantity < 0]
        if not short_positions:
            return AssignmentMonitorReport(
                as_of=as_of,
                overall_coverage=CoverageState.CHECKED_CLEAR,
                assessments=(),
                gate_verdicts=(
                    GateVerdict(
                        gate_name="assignment_monitor",
                        gate_class=GateClass.D,
                        outcome=GateOutcome.PASS,
                        reason="No short option obligations open.",
                    ),
                ),
            )

        for pos in short_positions:
            contract = pos.contract
            short_qty = abs(pos.quantity)
            notional = Decimal(short_qty) * contract.strike * Decimal(contract.multiplier)
            reasons: list[AssignmentRiskReason] = []
            details: list[str] = []
            coverage = CoverageState.CHECKED_CLEAR

            market = market_states.get(contract.underlying)
            quote = quotes.get(contract.symbol)
            dte = (contract.expiration - as_of.date()).days

            # 1. American short CALL dividend early-assignment check.
            if contract.right == OptionRight.CALL:
                cal = dividend_calendar.get(contract.underlying)
                if cal is None:
                    coverage = CoverageState.UNCHECKED
                    reasons.append(AssignmentRiskReason.DIVIDEND_CALENDAR_UNCHECKED)
                    details.append(
                        f"Dividend calendar not checked for {contract.underlying}; "
                        "early-assignment risk cannot be ruled out."
                    )
                    verdicts.append(
                        GateVerdict(
                            gate_name=f"dividend_coverage:{contract.symbol}",
                            gate_class=GateClass.D,
                            outcome=GateOutcome.UNKNOWN_DEGRADED,
                            reason=details[-1],
                        )
                    )
                elif (
                    cal.next_ex_dividend_date is not None
                    and cal.cash_dividend_per_share > Decimal("0")
                    and cal.next_ex_dividend_date <= contract.expiration
                ):
                    days_to_ex = (cal.next_ex_dividend_date - as_of.date()).days
                    if 0 <= days_to_ex <= self._config.dividend_lookahead_days:
                        if market is None or quote is None:
                            coverage = CoverageState.UNCHECKED
                            reasons.append(AssignmentRiskReason.EXTRINSIC_UNKNOWN_BEFORE_EX_DIV)
                            details.append(
                                f"Upcoming ex-div {cal.next_ex_dividend_date} "
                                f"(${cal.cash_dividend_per_share}/sh) on {contract.underlying}, "
                                "but spot or quote missing to verify extrinsic value."
                            )
                            verdicts.append(
                                GateVerdict(
                                    gate_name=f"dividend_extrinsic:{contract.symbol}",
                                    gate_class=GateClass.D,
                                    outcome=GateOutcome.UNKNOWN_DEGRADED,
                                    reason=details[-1],
                                )
                            )
                        else:
                            intrinsic = max(Decimal("0"), market.spot - contract.strike)
                            extrinsic = max(Decimal("0"), quote.mid - intrinsic)
                            if extrinsic < cal.cash_dividend_per_share:
                                coverage = CoverageState.RISK_DETECTED
                                reasons.append(AssignmentRiskReason.DIVIDEND_EXTRINSIC_SHORTFALL)
                                details.append(
                                    f"Early-assignment trigger on {contract.symbol}: "
                                    f"extrinsic ${extrinsic:.2f} < upcoming dividend "
                                    f"${cal.cash_dividend_per_share:.2f} "
                                    f"(ex-div {cal.next_ex_dividend_date})."
                                )
                                verdicts.append(
                                    GateVerdict(
                                        gate_name=f"dividend_early_assignment:{contract.symbol}",
                                        gate_class=GateClass.A,
                                        outcome=GateOutcome.WARN,
                                        reason=details[-1],
                                    )
                                )

            # 2. Short option expiration pin / delivery risk window.
            if 0 <= dte <= self._config.expiration_warning_dte:
                in_danger_zone = False
                if market is None:
                    if coverage != CoverageState.RISK_DETECTED:
                        coverage = CoverageState.UNCHECKED
                    details.append(
                        f"Short option {contract.symbol} has DTE={dte} but spot is unavailable "
                        "to evaluate ITM/pin risk."
                    )
                    verdicts.append(
                        GateVerdict(
                            gate_name=f"expiration_spot_missing:{contract.symbol}",
                            gate_class=GateClass.D,
                            outcome=GateOutcome.UNKNOWN_DEGRADED,
                            reason=details[-1],
                        )
                    )
                else:
                    pin_margin = contract.strike * self._config.near_atm_pin_band_pct
                    if contract.right == OptionRight.CALL:
                        in_danger_zone = market.spot >= contract.strike - pin_margin
                    else:
                        in_danger_zone = market.spot <= contract.strike + pin_margin

                if in_danger_zone:
                    coverage = CoverageState.RISK_DETECTED
                    reasons.append(AssignmentRiskReason.EXPIRATION_PIN_DELIVERY)
                    details.append(
                        f"Short option {contract.symbol} (DTE={dte}) is ITM/pin-zone with "
                        f"estimated assignment notional ${notional:.2f}."
                    )
                    verdicts.append(
                        GateVerdict(
                            gate_name=f"expiration_pin_delivery:{contract.symbol}",
                            gate_class=GateClass.A,
                            outcome=GateOutcome.WARN,
                            reason=details[-1],
                        )
                    )

            assessments.append(
                PositionAssignmentAssessment(
                    contract_symbol=contract.symbol,
                    underlying=contract.underlying,
                    short_quantity=short_qty,
                    coverage=coverage,
                    reasons=tuple(reasons),
                    estimated_assignment_notional=notional,
                    detail=" ".join(details) if details else "Checked clear.",
                )
            )

        if any(a.coverage == CoverageState.RISK_DETECTED for a in assessments):
            overall = CoverageState.RISK_DETECTED
        elif any(a.coverage == CoverageState.UNCHECKED for a in assessments):
            overall = CoverageState.UNCHECKED
        else:
            overall = CoverageState.CHECKED_CLEAR

        if not verdicts:
            verdicts.append(
                GateVerdict(
                    gate_name="assignment_monitor",
                    gate_class=GateClass.D,
                    outcome=GateOutcome.PASS,
                    reason="All short option positions checked clear for dividend and pin risk.",
                )
            )

        return AssignmentMonitorReport(
            as_of=as_of,
            overall_coverage=overall,
            assessments=tuple(assessments),
            gate_verdicts=tuple(verdicts),
        )
