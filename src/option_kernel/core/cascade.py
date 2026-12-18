"""Post-assignment buying-power cascade simulator (Class A survival check).

Simulates for each short option within `max_dte`: if assigned before next session, what happens
to account cash, buying power ratio (`bp_after / net_liquidation`), share inventory, and whether
a paired protective long leg would be left unexercised/naked?
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from math import isfinite
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.gates import GateClass, GateOutcome, GateVerdict
from option_kernel.core.types import AccountSnapshot, OptionRight

_PENNY = Decimal("0.01")
_RATIO_Q = Decimal("0.0001")


class CascadeSeverity(StrEnum):
    OK = "OK"
    WARN = "WARN"
    CRITICAL = "CRITICAL"


class AssignmentActionKind(StrEnum):
    SHORT_PUT_TAKES_SHARES = "SHORT_PUT_TAKES_SHARES"
    SHORT_CALL_DELIVERS_SHARES = "SHORT_CALL_DELIVERS_SHARES"


_Amount = TypeVar("_Amount", float, Decimal)


def assignment_delivery(
    *,
    right: OptionRight,
    short_quantity: int,
    multiplier: int,
    strike: _Amount,
    buying_power: _Amount,
    held_shares: int,
    short_stock_margin_rate: _Amount | None,
) -> tuple[AssignmentActionKind, int, _Amount, _Amount]:
    """Return action, signed shares, cash change and post-delivery buying power.

    Explicitly passing None requests a cash-flow preview, never a margin estimate.
    With a margin rate, a short call consumes margin only on uncovered shares.
    Preserve the caller's numeric precision until the reporting boundary.
    """
    if not isfinite(buying_power) or not isfinite(strike):
        raise ValueError("Buying power and strike must be finite.")
    if short_quantity <= 0 or multiplier <= 0 or strike <= 0:
        raise ValueError("Short quantity, multiplier and strike must be positive.")
    shares = short_quantity * multiplier
    cash = strike * shares
    if right == OptionRight.PUT:
        return AssignmentActionKind.SHORT_PUT_TAKES_SHARES, shares, -cash, buying_power - cash
    if right != OptionRight.CALL:
        raise ValueError("Unsupported option right.")
    if short_stock_margin_rate is None:
        bp_after = buying_power + cash
    else:
        if not 0 < short_stock_margin_rate <= 1:
            raise ValueError("Short stock margin rate must be in (0, 1].")
        uncovered = shares - min(max(0, held_shares), shares)
        bp_after = buying_power - strike * uncovered * short_stock_margin_rate
    return AssignmentActionKind.SHORT_CALL_DELIVERS_SHARES, -shares, cash, bp_after


def classify_cascade_severity(
    *,
    bp_ratio: _Amount,
    warn_ratio: _Amount,
    critical_ratio: _Amount,
    isolated_long: bool,
) -> CascadeSeverity:
    """A critical floor breach always outranks an isolated long warning."""
    if not all(isfinite(x) for x in (bp_ratio, warn_ratio, critical_ratio)):
        raise ValueError("Cannot classify non-finite buying power ratios.")
    if bp_ratio < critical_ratio:
        return CascadeSeverity.CRITICAL
    if bp_ratio < warn_ratio or isolated_long:
        return CascadeSeverity.WARN
    return CascadeSeverity.OK


def worst_cascade_severity(severities: Iterable[CascadeSeverity]) -> CascadeSeverity:
    """Reduce per-leg results without changing their individual cash assumptions."""
    worst = CascadeSeverity.OK
    for severity in severities:
        if severity == CascadeSeverity.CRITICAL:
            return severity
        if severity == CascadeSeverity.WARN:
            worst = severity
    return worst


class CascadeConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_dte: int = Field(default=5, ge=0)
    bp_warn_ratio: Decimal = Field(default=Decimal("0.20"), ge=Decimal("0"), le=Decimal("1"))
    bp_critical_ratio: Decimal = Field(default=Decimal("0.10"), ge=Decimal("0"), le=Decimal("1"))
    short_stock_margin_rate: Decimal = Field(
        default=Decimal("0.50"), gt=Decimal("0"), le=Decimal("1")
    )


class ShortLegCascadeImpact(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_symbol: str
    underlying: str
    action_kind: AssignmentActionKind
    dte: int
    shares_delta: int
    cash_delta: Decimal
    bp_after: Decimal
    bp_after_ratio: Decimal
    paired_long_leg_left_naked: bool
    severity: CascadeSeverity


class AssignmentCascadeReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    as_of: datetime
    worst_severity: CascadeSeverity
    worst_bp_after_ratio: Decimal | None = None
    impacts: tuple[ShortLegCascadeImpact, ...] = ()
    naked_long_leg_warnings: tuple[str, ...] = ()
    gate_verdicts: tuple[GateVerdict, ...] = ()


def evaluate_assignment_cascade(
    *,
    account: AccountSnapshot,
    as_of: datetime,
    current_shares: Mapping[str, int] | None = None,
    config: CascadeConfig | None = None,
) -> AssignmentCascadeReport:
    """Simulate buying-power and paired-leg cascade across all short legs within `max_dte`."""
    cfg = config or CascadeConfig()
    shares_map = current_shares or {}

    # Index long legs by (underlying, expiration, right) to detect paired protective wings.
    long_buckets: dict[tuple[str, object, OptionRight], list[str]] = {}
    for pos in account.positions:
        if pos.quantity > 0:
            key = (pos.contract.underlying, pos.contract.expiration, pos.contract.right)
            long_buckets.setdefault(key, []).append(pos.contract.symbol)

    impacts: list[ShortLegCascadeImpact] = []
    naked_warnings: list[str] = []
    verdicts: list[GateVerdict] = []

    for pos in account.positions:
        if pos.quantity >= 0:
            continue
        c = pos.contract
        dte = (c.expiration - as_of.date()).days
        if dte < 0 or dte > cfg.max_dte:
            continue

        action, shares_delta, cash_delta, bp_after = assignment_delivery(
            right=c.right,
            short_quantity=abs(pos.quantity),
            multiplier=c.multiplier,
            strike=c.strike,
            buying_power=account.buying_power,
            held_shares=shares_map.get(c.underlying, 0),
            short_stock_margin_rate=cfg.short_stock_margin_rate,
        )
        bp_ratio = (bp_after / account.net_liquidation).quantize(_RATIO_Q, rounding=ROUND_HALF_UP)

        paired_key = (c.underlying, c.expiration, c.right)
        paired_longs = long_buckets.get(paired_key, [])
        paired_naked = len(paired_longs) > 0
        if paired_naked:
            naked_warnings.append(
                f"Assignment of short {c.symbol} leaves paired long leg(s) "
                f"{', '.join(paired_longs)} unexercised/isolated."
            )

        severity = classify_cascade_severity(
            bp_ratio=bp_ratio,
            warn_ratio=cfg.bp_warn_ratio,
            critical_ratio=cfg.bp_critical_ratio,
            isolated_long=paired_naked,
        )

        impacts.append(
            ShortLegCascadeImpact(
                contract_symbol=c.symbol,
                underlying=c.underlying,
                action_kind=action,
                dte=dte,
                shares_delta=shares_delta,
                cash_delta=cash_delta.quantize(_PENNY, rounding=ROUND_HALF_UP),
                bp_after=bp_after.quantize(_PENNY, rounding=ROUND_HALF_UP),
                bp_after_ratio=bp_ratio,
                paired_long_leg_left_naked=paired_naked,
                severity=severity,
            )
        )

        if severity == CascadeSeverity.CRITICAL:
            verdicts.append(
                GateVerdict(
                    gate_name=f"assignment_cascade:{c.symbol}",
                    gate_class=GateClass.A,
                    outcome=GateOutcome.BLOCK,
                    reason=(
                        f"Post-assignment BP ratio {bp_ratio:.2%} on {c.symbol} (DTE={dte}) "
                        f"breaches critical floor {cfg.bp_critical_ratio:.2%}."
                    ),
                )
            )
        elif severity == CascadeSeverity.WARN:
            verdicts.append(
                GateVerdict(
                    gate_name=f"assignment_cascade:{c.symbol}",
                    gate_class=GateClass.A,
                    outcome=GateOutcome.WARN,
                    reason=(
                        f"Post-assignment cascade warning on {c.symbol} (DTE={dte}): "
                        f"bp_ratio={bp_ratio:.2%}, paired_long_naked={paired_naked}."
                    ),
                )
            )

    if not impacts:
        return AssignmentCascadeReport(
            as_of=as_of,
            worst_severity=CascadeSeverity.OK,
            worst_bp_after_ratio=None,
            impacts=(),
            naked_long_leg_warnings=(),
            gate_verdicts=(
                GateVerdict(
                    gate_name="assignment_cascade",
                    gate_class=GateClass.A,
                    outcome=GateOutcome.PASS,
                    reason="No short legs within cascade DTE window.",
                ),
            ),
        )

    worst_ratio = min(imp.bp_after_ratio for imp in impacts)
    worst_sev = worst_cascade_severity(imp.severity for imp in impacts)

    if not verdicts:
        verdicts.append(
            GateVerdict(
                gate_name="assignment_cascade",
                gate_class=GateClass.A,
                outcome=GateOutcome.PASS,
                reason=f"Worst post-assignment BP ratio {worst_ratio:.2%} within limits.",
            )
        )

    return AssignmentCascadeReport(
        as_of=as_of,
        worst_severity=worst_sev,
        worst_bp_after_ratio=worst_ratio,
        impacts=tuple(impacts),
        naked_long_leg_warnings=tuple(naked_warnings),
        gate_verdicts=tuple(verdicts),
    )
