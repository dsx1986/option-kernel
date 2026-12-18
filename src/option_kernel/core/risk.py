"""Class A Account-Wide Risk Gate with Reduce-Only Exit Immunity."""

from __future__ import annotations

from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.gates import GateClass, GateOutcome, GateVerdict
from option_kernel.core.stress import StressEvaluationReport
from option_kernel.core.types import AccountSnapshot, OrderIntent


class AccountRiskConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_account_risk_pct: Decimal = Field(default=Decimal("0.10"), gt=Decimal("0"), le=Decimal("1"))
    max_single_underlying_risk_pct: Decimal = Field(
        default=Decimal("0.04"), gt=Decimal("0"), le=Decimal("1")
    )
    max_abs_portfolio_delta: Decimal = Field(default=Decimal("500"), gt=Decimal("0"))
    max_stress_loss_pct: Decimal | None = Field(default=None, gt=Decimal("0"), le=Decimal("1"))
    kill_switch_active: bool = False
    reduce_only_mode: bool = False
    block_entry_on_unknown_greeks: bool = True


def _verifies_as_position_reduction(
    intent: OrderIntent, account: AccountSnapshot
) -> tuple[bool, str]:
    """Verify every leg actually reduces an existing managed position without flipping side."""
    positions = account.open_position_map()
    for leg in intent.legs:
        if not leg.side.is_closing:
            return (
                False,
                f"Reduce-only intent contains opening leg {leg.contract.symbol} "
                f"({leg.side.value}).",
            )
        existing = positions.get(leg.contract.symbol)
        if existing is None:
            return (
                False,
                f"Reduce-only intent references non-existent position {leg.contract.symbol}.",
            )
        if not existing.managed:
            return (
                False,
                f"Position {leg.contract.symbol} is unmanaged; automatic exit is forbidden.",
            )
        # Buying to close requires a short position; selling to close requires a long position.
        if existing.quantity > 0 and leg.signed_quantity >= 0:
            return (
                False,
                f"Leg {leg.contract.symbol} increases long position instead of reducing it.",
            )
        if existing.quantity < 0 and leg.signed_quantity <= 0:
            return (
                False,
                f"Leg {leg.contract.symbol} increases short position instead of reducing it.",
            )
        if leg.quantity > abs(existing.quantity):
            return (
                False,
                f"Leg {leg.contract.symbol} close qty {leg.quantity} exceeds "
                f"open qty {abs(existing.quantity)}.",
            )
    return True, "verified_position_reduction"


class AccountRiskGate:
    """Class A deterministic account-wide risk gate."""

    def __init__(self, config: AccountRiskConfig) -> None:
        self._config = config

    def evaluate(
        self,
        intent: OrderIntent,
        account: AccountSnapshot,
        *,
        stress_report: StressEvaluationReport | None = None,
    ) -> tuple[GateVerdict, ...]:
        if intent.purpose.is_risk_reducing:
            is_valid_reduction, detail = _verifies_as_position_reduction(intent, account)
            if not is_valid_reduction:
                return (
                    GateVerdict(
                        gate_name="reduce_only_verification",
                        gate_class=GateClass.A,
                        outcome=GateOutcome.BLOCK,
                        reason=detail,
                    ),
                )
            # Reduce-Only Exit Immunity: verified exits bypass entry caps, kill-switch entry locks,
            # and unknown-Greeks entry blocks.
            return (
                GateVerdict(
                    gate_name="reduce_only_exit_immunity",
                    gate_class=GateClass.A,
                    outcome=GateOutcome.PASS,
                    reason="Verified risk-reducing exit bypasses entry risk caps and cooldowns.",
                ),
            )

        verdicts: list[GateVerdict] = []

        if self._config.kill_switch_active:
            verdicts.append(
                GateVerdict(
                    gate_name="kill_switch",
                    gate_class=GateClass.A,
                    outcome=GateOutcome.BLOCK,
                    reason="Account kill switch is active; risk-increasing intents are blocked.",
                )
            )

        if self._config.reduce_only_mode:
            verdicts.append(
                GateVerdict(
                    gate_name="reduce_only_mode",
                    gate_class=GateClass.A,
                    outcome=GateOutcome.BLOCK,
                    reason="Account is in reduce-only mode; only verified exits are permitted.",
                )
            )

        # Check buying power against defined loss budget.
        if intent.max_defined_loss > account.buying_power:
            verdicts.append(
                GateVerdict(
                    gate_name="buying_power",
                    gate_class=GateClass.A,
                    outcome=GateOutcome.BLOCK,
                    reason=(
                        f"Intent defined loss {intent.max_defined_loss} exceeds available "
                        f"buying power {account.buying_power}."
                    ),
                )
            )

        # Account-wide risk budget = open positions + in-flight entries + candidate intent.
        projected_total_risk = account.total_existing_risk() + intent.max_defined_loss
        max_total_risk = account.net_liquidation * self._config.max_account_risk_pct
        if projected_total_risk > max_total_risk:
            verdicts.append(
                GateVerdict(
                    gate_name="account_total_risk_cap",
                    gate_class=GateClass.A,
                    outcome=GateOutcome.BLOCK,
                    reason=(
                        f"Projected account risk {projected_total_risk} (existing + in-flight + "
                        f"candidate) exceeds cap {max_total_risk}."
                    ),
                )
            )

        # Per-underlying concentration budget.
        max_underlying_risk = account.net_liquidation * self._config.max_single_underlying_risk_pct
        for underlying in sorted(intent.underlyings):
            projected_underlying = (
                account.underlying_existing_risk(underlying) + intent.max_defined_loss
            )
            if projected_underlying > max_underlying_risk:
                verdicts.append(
                    GateVerdict(
                        gate_name=f"underlying_concentration:{underlying}",
                        gate_class=GateClass.A,
                        outcome=GateOutcome.BLOCK,
                        reason=(
                            f"Projected {underlying} risk {projected_underlying} exceeds "
                            f"per-underlying cap {max_underlying_risk}."
                        ),
                    )
                )

        # Portfolio Greeks check — never coerce unknown Greeks to 0.
        if not account.portfolio_greeks.is_known:
            if self._config.block_entry_on_unknown_greeks:
                verdicts.append(
                    GateVerdict(
                        gate_name="portfolio_greeks_known",
                        gate_class=GateClass.A,
                        outcome=GateOutcome.BLOCK,
                        reason=(
                            "Cannot prove entry within Greeks budget because portfolio_greeks is "
                            f"unknown ({account.portfolio_greeks.unknown_reason})."
                        ),
                    )
                )
        else:
            assert account.portfolio_greeks.value is not None
            if abs(account.portfolio_greeks.value.delta) > self._config.max_abs_portfolio_delta:
                verdicts.append(
                    GateVerdict(
                        gate_name="portfolio_delta_cap",
                        gate_class=GateClass.A,
                        outcome=GateOutcome.BLOCK,
                        reason=(
                            f"Portfolio |delta| {abs(account.portfolio_greeks.value.delta)} "
                            f"exceeds limit {self._config.max_abs_portfolio_delta}."
                        ),
                    )
                )

        # Optional joint scenario stress cap (Class A fail-closed on breach or unknown stress).
        if self._config.max_stress_loss_pct is not None:
            max_stress_loss = account.net_liquidation * self._config.max_stress_loss_pct
            if stress_report is None or not stress_report.worst_case_loss.is_known:
                reason_detail = (
                    "stress_report_not_provided"
                    if stress_report is None
                    else stress_report.worst_case_loss.unknown_reason
                )
                verdicts.append(
                    GateVerdict(
                        gate_name="account_stress_report_known",
                        gate_class=GateClass.A,
                        outcome=GateOutcome.BLOCK,
                        reason=(
                            "Cannot prove entry within joint stress budget because worst-case "
                            f"stress loss is unknown ({reason_detail})."
                        ),
                    )
                )
            else:
                assert stress_report.worst_case_loss.value is not None
                if stress_report.worst_case_loss.value > max_stress_loss:
                    verdicts.append(
                        GateVerdict(
                            gate_name="account_stress_loss_cap",
                            gate_class=GateClass.A,
                            outcome=GateOutcome.BLOCK,
                            reason=(
                                f"Joint scenario '{stress_report.worst_case_scenario}' stress loss "
                                f"{stress_report.worst_case_loss.value} exceeds cap "
                                f"{max_stress_loss}."
                            ),
                        )
                    )

        if not verdicts:
            verdicts.append(
                GateVerdict(
                    gate_name="account_risk_gate",
                    gate_class=GateClass.A,
                    outcome=GateOutcome.PASS,
                    reason="Account-wide risk, concentration, and Greeks budgets satisfied.",
                )
            )

        return tuple(verdicts)
