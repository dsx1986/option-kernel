"""Inventory-aware strategy family eligibility and read-only Wheel lifecycle projection.

Reuses ``core.inventory_fsm.InventoryFsmState`` and ``core.hedging_bands`` defaults.
Produces pure, JSON-safe plans without broker I/O, order submission, or FSM mutation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from typing import Final, Protocol, cast, runtime_checkable

from option_kernel.core.hedging_bands import DEFAULT_CONTRACT_MULTIPLIER
from option_kernel.core.inventory_fsm import InventoryFsmState


class InventoryFamilyKind(StrEnum):
    """Short-premium strategy families supported by inventory-aware rotation."""

    COVERED_CALL = "covered_call"
    CASH_SECURED_PUT = "cash_secured_put"
    WHEEL = "wheel"


REASON_ELIGIBLE: Final[str] = "eligible"
REASON_INSUFFICIENT_SHARES: Final[str] = "insufficient_shares_for_covered_call"
REASON_INSUFFICIENT_BUYING_POWER: Final[str] = "insufficient_buying_power_for_csp"
REASON_WHEEL_DISABLED: Final[str] = "wheel_disabled_by_operator"
REASON_INVALID_STRIKE: Final[str] = "invalid_strike_reference"
REASON_UNKNOWN_SYMBOL: Final[str] = "unknown_symbol"

OPTION_TYPE_CALL: Final[str] = "CALL"
OPTION_TYPE_PUT: Final[str] = "PUT"
WHEEL_LIFECYCLE_SCHEMA_VERSION: Final[str] = "option_kernel.wheel_lifecycle_plan.v1"

REASON_NO_WHEEL_CONTEXT: Final[str] = "no_wheel_context"
REASON_WHEEL_DISABLED_PLAN: Final[str] = "wheel_disabled"
REASON_CSP_READY: Final[str] = "cash_secured_put_ready"
REASON_CSP_OPEN: Final[str] = "cash_secured_put_open"
REASON_ASSIGNMENT_PENDING_DELIVERY: Final[str] = "assignment_pending_delivery"
REASON_ASSIGNMENT_AWAITING_ACK: Final[str] = "assignment_awaiting_ack"
REASON_ASSIGNMENT_ACK_KEEP: Final[str] = "assignment_ack_keep"
REASON_ASSIGNMENT_EXIT_SELECTED: Final[str] = "assignment_exit_selected"
REASON_CC_READY: Final[str] = "covered_call_ready"
REASON_CC_OPEN: Final[str] = "covered_call_open"
REASON_WHEEL_BLOCKED: Final[str] = "wheel_blocked"


@dataclass(frozen=True, slots=True)
class EquityInventorySnapshot:
    """Portfolio share inventory and available cash buying power for one symbol."""

    symbol: str
    share_quantity: int
    buying_power_available: float
    as_of: datetime
    share_cost_basis_per_share: float | None = None


@dataclass(frozen=True, slots=True)
class InventoryEligibilityThresholds:
    """Configurable contract size, target delta/DTE bands, and wheel toggle."""

    contract_multiplier: int = DEFAULT_CONTRACT_MULTIPLIER
    covered_call_target_delta_low: float = 0.20
    covered_call_target_delta_high: float = 0.30
    cash_secured_put_target_delta_low: float = 0.20
    cash_secured_put_target_delta_high: float = 0.30
    target_dte_low: int = 21
    target_dte_high: int = 45
    wheel_enabled: bool = True


@dataclass(frozen=True, slots=True)
class InventoryFamilyEligibility:
    """Eligibility decision for one inventory-aware family."""

    family: InventoryFamilyKind
    eligible: bool
    reason_code: str
    contracts_supported: int
    notes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class InventoryFamilyEligibilityBundle:
    """Symbol-level eligibility decisions across CC, CSP, and Wheel."""

    symbol: str
    as_of: datetime
    snapshot: EquityInventorySnapshot | None
    thresholds_used: InventoryEligibilityThresholds
    items: tuple[InventoryFamilyEligibility, ...]
    any_eligible: bool


@runtime_checkable
class EquityInventoryReader(Protocol):
    """Structural injection point decoupling eligibility logic from storage I/O."""

    def read(
        self,
        *,
        symbol: str,
        as_of: datetime,
    ) -> EquityInventorySnapshot | None: ...


def _normalize_share_quantity(raw: int | float) -> int:
    if isinstance(raw, float) and not math.isfinite(raw):
        return 0
    return max(0, int(raw))


def _normalize_buying_power(raw: float) -> float:
    as_float = float(raw)
    if not math.isfinite(as_float):
        return 0.0
    return max(0.0, as_float)


def _is_finite_positive(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value > 0.0


def _decide_covered_call(
    *,
    shares_long: int,
    thresholds: InventoryEligibilityThresholds,
) -> InventoryFamilyEligibility:
    multiplier = thresholds.contract_multiplier
    contracts = shares_long // multiplier if multiplier > 0 else 0
    if contracts <= 0:
        return InventoryFamilyEligibility(
            family=InventoryFamilyKind.COVERED_CALL,
            eligible=False,
            reason_code=REASON_INSUFFICIENT_SHARES,
            contracts_supported=0,
            notes=(
                f"share_quantity={shares_long}; need >= {multiplier} for 1 covered_call contract.",
            ),
        )
    delta_band = (
        f"target_delta=[{thresholds.covered_call_target_delta_low:.2f},"
        f"{thresholds.covered_call_target_delta_high:.2f}]"
    )
    dte_band = f"target_dte=[{thresholds.target_dte_low},{thresholds.target_dte_high}]"
    return InventoryFamilyEligibility(
        family=InventoryFamilyKind.COVERED_CALL,
        eligible=True,
        reason_code=REASON_ELIGIBLE,
        contracts_supported=contracts,
        notes=(
            f"share_quantity={shares_long}; spans {contracts} covered_call contract(s).",
            delta_band,
            dte_band,
        ),
    )


def _decide_cash_secured_put(
    *,
    buying_power: float,
    reference_strike: float | None,
    thresholds: InventoryEligibilityThresholds,
) -> InventoryFamilyEligibility:
    if reference_strike is None or not _is_finite_positive(reference_strike):
        return InventoryFamilyEligibility(
            family=InventoryFamilyKind.CASH_SECURED_PUT,
            eligible=False,
            reason_code=REASON_INVALID_STRIKE,
            contracts_supported=0,
            notes=("reference_strike must be a finite positive float to size a CSP collateral.",),
        )
    multiplier = thresholds.contract_multiplier
    collateral_per_contract = float(reference_strike) * multiplier
    if collateral_per_contract <= 0.0 or buying_power < collateral_per_contract:
        return InventoryFamilyEligibility(
            family=InventoryFamilyKind.CASH_SECURED_PUT,
            eligible=False,
            reason_code=REASON_INSUFFICIENT_BUYING_POWER,
            contracts_supported=0,
            notes=(
                f"buying_power={buying_power:.2f}; need >= {collateral_per_contract:.2f}"
                f" for 1 CSP contract @ strike {reference_strike:.2f}.",
            ),
        )
    contracts = int(buying_power // collateral_per_contract)
    delta_band = (
        f"target_delta=[{thresholds.cash_secured_put_target_delta_low:.2f},"
        f"{thresholds.cash_secured_put_target_delta_high:.2f}]"
    )
    dte_band = f"target_dte=[{thresholds.target_dte_low},{thresholds.target_dte_high}]"
    return InventoryFamilyEligibility(
        family=InventoryFamilyKind.CASH_SECURED_PUT,
        eligible=True,
        reason_code=REASON_ELIGIBLE,
        contracts_supported=contracts,
        notes=(
            f"buying_power={buying_power:.2f} spans {contracts}"
            f" CSP contract(s) @ strike {reference_strike:.2f}.",
            delta_band,
            dte_band,
        ),
    )


def _decide_wheel(
    *,
    covered_call: InventoryFamilyEligibility,
    cash_secured_put: InventoryFamilyEligibility,
    thresholds: InventoryEligibilityThresholds,
) -> InventoryFamilyEligibility:
    if not thresholds.wheel_enabled:
        return InventoryFamilyEligibility(
            family=InventoryFamilyKind.WHEEL,
            eligible=False,
            reason_code=REASON_WHEEL_DISABLED,
            contracts_supported=0,
            notes=("wheel_enabled=False (operator runtime control).",),
        )
    cc_ok = covered_call.eligible
    csp_ok = cash_secured_put.eligible
    if not (cc_ok or csp_ok):
        return InventoryFamilyEligibility(
            family=InventoryFamilyKind.WHEEL,
            eligible=False,
            reason_code=cash_secured_put.reason_code,
            contracts_supported=0,
            notes=("wheel requires either covered_call or cash_secured_put to be eligible.",),
        )
    if cc_ok and csp_ok:
        contracts = min(
            covered_call.contracts_supported,
            cash_secured_put.contracts_supported,
        )
        notes = (
            "wheel can rotate both directions (CC <-> CSP);"
            f" sized by min(CC={covered_call.contracts_supported},"
            f" CSP={cash_secured_put.contracts_supported}).",
        )
    elif cc_ok:
        contracts = covered_call.contracts_supported
        notes = ("wheel will start on the CC leg until CSP buying power is available.",)
    else:
        contracts = cash_secured_put.contracts_supported
        notes = ("wheel will start on the CSP leg; CC leg activates after assignment.",)
    return InventoryFamilyEligibility(
        family=InventoryFamilyKind.WHEEL,
        eligible=True,
        reason_code=REASON_ELIGIBLE,
        contracts_supported=contracts,
        notes=notes,
    )


def _ineligible_bundle_for_unknown_symbol(
    *,
    symbol: str,
    as_of: datetime,
    thresholds: InventoryEligibilityThresholds,
) -> InventoryFamilyEligibilityBundle:
    blank_items = tuple(
        InventoryFamilyEligibility(
            family=kind,
            eligible=False,
            reason_code=REASON_UNKNOWN_SYMBOL,
            contracts_supported=0,
            notes=("EquityInventorySnapshot is None; symbol inventory is unavailable.",),
        )
        for kind in (
            InventoryFamilyKind.COVERED_CALL,
            InventoryFamilyKind.CASH_SECURED_PUT,
            InventoryFamilyKind.WHEEL,
        )
    )
    return InventoryFamilyEligibilityBundle(
        symbol=symbol,
        as_of=as_of,
        snapshot=None,
        thresholds_used=thresholds,
        items=blank_items,
        any_eligible=False,
    )


def evaluate_inventory_aware_family_eligibility(
    *,
    snapshot: EquityInventorySnapshot | None,
    reference_strike: float | None,
    as_of: datetime,
    thresholds: InventoryEligibilityThresholds | None = None,
    symbol_override: str | None = None,
) -> InventoryFamilyEligibilityBundle:
    """Evaluate CC, CSP, and Wheel eligibility without raising or mutating state."""
    effective_thresholds = thresholds or InventoryEligibilityThresholds()
    if snapshot is None:
        return _ineligible_bundle_for_unknown_symbol(
            symbol=symbol_override or "",
            as_of=as_of,
            thresholds=effective_thresholds,
        )
    normalized_shares = _normalize_share_quantity(snapshot.share_quantity)
    normalized_bp = _normalize_buying_power(snapshot.buying_power_available)
    normalized_snapshot = replace(
        snapshot,
        share_quantity=normalized_shares,
        buying_power_available=normalized_bp,
    )
    covered_call = _decide_covered_call(
        shares_long=normalized_shares,
        thresholds=effective_thresholds,
    )
    cash_secured_put = _decide_cash_secured_put(
        buying_power=normalized_bp,
        reference_strike=reference_strike,
        thresholds=effective_thresholds,
    )
    wheel = _decide_wheel(
        covered_call=covered_call,
        cash_secured_put=cash_secured_put,
        thresholds=effective_thresholds,
    )
    items: Sequence[InventoryFamilyEligibility] = (covered_call, cash_secured_put, wheel)
    return InventoryFamilyEligibilityBundle(
        symbol=normalized_snapshot.symbol,
        as_of=as_of,
        snapshot=normalized_snapshot,
        thresholds_used=effective_thresholds,
        items=tuple(items),
        any_eligible=any(item.eligible for item in items),
    )


class WheelLifecycleStage(StrEnum):
    """Read-only stage of the CSP -> Assignment Ack -> CC -> Exit Wheel rotation."""

    NO_WHEEL_CONTEXT = "no_wheel_context"
    DISABLED = "disabled"
    CASH_SECURED_PUT_READY = "cash_secured_put_ready"
    CASH_SECURED_PUT_OPEN = "cash_secured_put_open"
    ASSIGNMENT_AWAITING_ACK = "assignment_awaiting_ack"
    ASSIGNMENT_KEEP_PENDING = "assignment_keep_pending"
    COVERED_CALL_READY = "covered_call_ready"
    COVERED_CALL_OPEN = "covered_call_open"
    EXIT_SELECTED = "exit_selected"
    BLOCKED = "blocked"


class WheelLifecycleAction(StrEnum):
    """Next safe action implied by a ``WheelLifecycleStage``."""

    NONE = "none"
    PROPOSE_CASH_SECURED_PUT = "propose_cash_secured_put"
    MONITOR_CSP_ASSIGNMENT = "monitor_csp_assignment"
    WAIT_ASSIGNMENT_ACK = "wait_assignment_ack"
    PROPOSE_COVERED_CALL = "propose_covered_call"
    MONITOR_COVERED_CALL = "monitor_covered_call"
    WAIT_EXIT_OR_FLATTEN = "wait_exit_or_flatten"
    BLOCKED = "blocked"


@dataclass(frozen=True, slots=True)
class WheelLifecycleContext:
    """Typed snapshot projecting one position-management unit into the Wheel view."""

    symbol: str
    position_symbol: str | None = None
    option_type: str | None = None
    position_qty: int = 0
    share_quantity: int = 0
    buying_power_available: float = 0.0
    reference_strike: float | None = None
    inventory_fsm_state: InventoryFsmState | None = None
    wheel_enabled: bool = True


def _eligibility_payload(bundle: InventoryFamilyEligibilityBundle) -> dict[str, object]:
    snapshot = bundle.snapshot
    return {
        "symbol": bundle.symbol,
        "as_of": bundle.as_of.isoformat(),
        "any_eligible": bundle.any_eligible,
        "snapshot": (
            {
                "share_quantity": snapshot.share_quantity,
                "buying_power_available": snapshot.buying_power_available,
                "share_cost_basis_per_share": snapshot.share_cost_basis_per_share,
            }
            if snapshot is not None
            else None
        ),
        "items": [
            {
                "family": item.family.value,
                "eligible": item.eligible,
                "reason_code": item.reason_code,
                "contracts_supported": item.contracts_supported,
                "notes": list(item.notes),
            }
            for item in bundle.items
        ],
    }


@dataclass(frozen=True, slots=True)
class WheelLifecyclePlan:
    """Read-only Wheel projection result suitable for API and UI surfaces."""

    enabled: bool
    stage: WheelLifecycleStage
    action: WheelLifecycleAction
    current_family: InventoryFamilyKind | None
    next_family: InventoryFamilyKind | None
    contracts_supported: int
    reason_codes: tuple[str, ...]
    eligibility: InventoryFamilyEligibilityBundle
    inventory_fsm_state: InventoryFsmState | None = None

    def to_payload(
        self,
        *,
        schema_version: str = WHEEL_LIFECYCLE_SCHEMA_VERSION,
    ) -> dict[str, object]:
        return {
            "schema_version": schema_version,
            "enabled": self.enabled,
            "stage": self.stage.value,
            "action": self.action.value,
            "current_family": (
                self.current_family.value if self.current_family is not None else None
            ),
            "next_family": self.next_family.value if self.next_family is not None else None,
            "contracts_supported": self.contracts_supported,
            "reason_codes": list(self.reason_codes),
            "inventory_fsm_state": (
                self.inventory_fsm_state.value if self.inventory_fsm_state is not None else None
            ),
            "eligibility": _eligibility_payload(self.eligibility),
        }


def _plan(
    *,
    enabled: bool,
    stage: WheelLifecycleStage,
    action: WheelLifecycleAction,
    current_family: InventoryFamilyKind | None,
    next_family: InventoryFamilyKind | None,
    contracts_supported: int,
    reason_codes: tuple[str, ...],
    eligibility: InventoryFamilyEligibilityBundle,
    inventory_fsm_state: InventoryFsmState | None,
) -> WheelLifecyclePlan:
    return WheelLifecyclePlan(
        enabled=enabled,
        stage=stage,
        action=action,
        current_family=current_family,
        next_family=next_family,
        contracts_supported=max(0, contracts_supported),
        reason_codes=tuple(reason for reason in reason_codes if reason),
        eligibility=eligibility,
        inventory_fsm_state=inventory_fsm_state,
    )


def _utc_datetime(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(UTC)
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _family_item(
    bundle: InventoryFamilyEligibilityBundle,
    family: InventoryFamilyKind,
) -> InventoryFamilyEligibility:
    for item in bundle.items:
        if item.family == family:
            return item
    return InventoryFamilyEligibility(
        family=family,
        eligible=False,
        reason_code="missing_family_eligibility",
        contracts_supported=0,
    )


def _blocked_plan(
    *,
    reason_codes: tuple[str, ...],
    eligibility: InventoryFamilyEligibilityBundle,
    inventory_fsm_state: InventoryFsmState | None,
) -> WheelLifecyclePlan:
    return _plan(
        enabled=True,
        stage=WheelLifecycleStage.BLOCKED,
        action=WheelLifecycleAction.BLOCKED,
        current_family=None,
        next_family=None,
        contracts_supported=0,
        reason_codes=reason_codes,
        eligibility=eligibility,
        inventory_fsm_state=inventory_fsm_state,
    )


def _plan_from_inventory_fsm_state(
    *,
    context: WheelLifecycleContext,
    eligibility: InventoryFamilyEligibilityBundle,
) -> WheelLifecyclePlan | None:
    state = context.inventory_fsm_state
    if state is None:
        return None
    cc = _family_item(eligibility, InventoryFamilyKind.COVERED_CALL)
    if state == InventoryFsmState.PENDING_DELIVERY:
        return _plan(
            enabled=True,
            stage=WheelLifecycleStage.ASSIGNMENT_AWAITING_ACK,
            action=WheelLifecycleAction.WAIT_ASSIGNMENT_ACK,
            current_family=InventoryFamilyKind.CASH_SECURED_PUT,
            next_family=InventoryFamilyKind.COVERED_CALL,
            contracts_supported=0,
            reason_codes=(REASON_ASSIGNMENT_PENDING_DELIVERY,),
            eligibility=eligibility,
            inventory_fsm_state=state,
        )
    if state in {
        InventoryFsmState.DELIVERED_AWAITING_ACK,
        InventoryFsmState.ESCALATED_NO_ACK_TIMEOUT,
    }:
        return _plan(
            enabled=True,
            stage=WheelLifecycleStage.ASSIGNMENT_AWAITING_ACK,
            action=WheelLifecycleAction.WAIT_ASSIGNMENT_ACK,
            current_family=InventoryFamilyKind.CASH_SECURED_PUT,
            next_family=InventoryFamilyKind.COVERED_CALL,
            contracts_supported=0,
            reason_codes=(REASON_ASSIGNMENT_AWAITING_ACK,),
            eligibility=eligibility,
            inventory_fsm_state=state,
        )
    if state in {
        InventoryFsmState.ACK_EXIT_QUEUED,
        InventoryFsmState.EXIT_DISPATCHED,
        InventoryFsmState.EXITED,
    }:
        return _plan(
            enabled=True,
            stage=WheelLifecycleStage.EXIT_SELECTED,
            action=WheelLifecycleAction.WAIT_EXIT_OR_FLATTEN,
            current_family=InventoryFamilyKind.CASH_SECURED_PUT,
            next_family=None,
            contracts_supported=0,
            reason_codes=(REASON_ASSIGNMENT_EXIT_SELECTED,),
            eligibility=eligibility,
            inventory_fsm_state=state,
        )
    if state in {InventoryFsmState.ACK_KEEP, InventoryFsmState.MERGED_INTO_INVENTORY}:
        if cc.eligible:
            return _plan(
                enabled=True,
                stage=WheelLifecycleStage.COVERED_CALL_READY,
                action=WheelLifecycleAction.PROPOSE_COVERED_CALL,
                current_family=None,
                next_family=InventoryFamilyKind.COVERED_CALL,
                contracts_supported=cc.contracts_supported,
                reason_codes=(REASON_ASSIGNMENT_ACK_KEEP, REASON_CC_READY),
                eligibility=eligibility,
                inventory_fsm_state=state,
            )
        return _blocked_plan(
            reason_codes=(REASON_ASSIGNMENT_ACK_KEEP, cc.reason_code),
            eligibility=eligibility,
            inventory_fsm_state=state,
        )
    return None


def _plan_from_open_option_position(
    *,
    context: WheelLifecycleContext,
    eligibility: InventoryFamilyEligibilityBundle,
) -> WheelLifecyclePlan | None:
    if context.position_qty >= 0:
        return None
    contracts = abs(context.position_qty)
    if context.option_type == OPTION_TYPE_PUT:
        return _plan(
            enabled=True,
            stage=WheelLifecycleStage.CASH_SECURED_PUT_OPEN,
            action=WheelLifecycleAction.MONITOR_CSP_ASSIGNMENT,
            current_family=InventoryFamilyKind.CASH_SECURED_PUT,
            next_family=InventoryFamilyKind.COVERED_CALL,
            contracts_supported=contracts,
            reason_codes=(REASON_CSP_OPEN,),
            eligibility=eligibility,
            inventory_fsm_state=context.inventory_fsm_state,
        )
    if context.option_type == OPTION_TYPE_CALL and context.share_quantity > 0:
        return _plan(
            enabled=True,
            stage=WheelLifecycleStage.COVERED_CALL_OPEN,
            action=WheelLifecycleAction.MONITOR_COVERED_CALL,
            current_family=InventoryFamilyKind.COVERED_CALL,
            next_family=InventoryFamilyKind.CASH_SECURED_PUT,
            contracts_supported=contracts,
            reason_codes=(REASON_CC_OPEN,),
            eligibility=eligibility,
            inventory_fsm_state=context.inventory_fsm_state,
        )
    return None


def _plan_from_eligibility(
    *,
    context: WheelLifecycleContext,
    eligibility: InventoryFamilyEligibilityBundle,
) -> WheelLifecyclePlan:
    cc = _family_item(eligibility, InventoryFamilyKind.COVERED_CALL)
    csp = _family_item(eligibility, InventoryFamilyKind.CASH_SECURED_PUT)
    wheel = _family_item(eligibility, InventoryFamilyKind.WHEEL)
    if cc.eligible:
        return _plan(
            enabled=True,
            stage=WheelLifecycleStage.COVERED_CALL_READY,
            action=WheelLifecycleAction.PROPOSE_COVERED_CALL,
            current_family=None,
            next_family=InventoryFamilyKind.COVERED_CALL,
            contracts_supported=cc.contracts_supported,
            reason_codes=(REASON_CC_READY,),
            eligibility=eligibility,
            inventory_fsm_state=context.inventory_fsm_state,
        )
    if csp.eligible:
        return _plan(
            enabled=True,
            stage=WheelLifecycleStage.CASH_SECURED_PUT_READY,
            action=WheelLifecycleAction.PROPOSE_CASH_SECURED_PUT,
            current_family=None,
            next_family=InventoryFamilyKind.CASH_SECURED_PUT,
            contracts_supported=csp.contracts_supported,
            reason_codes=(REASON_CSP_READY,),
            eligibility=eligibility,
            inventory_fsm_state=context.inventory_fsm_state,
        )
    return _blocked_plan(
        reason_codes=(REASON_WHEEL_BLOCKED, wheel.reason_code),
        eligibility=eligibility,
        inventory_fsm_state=context.inventory_fsm_state,
    )


def derive_wheel_lifecycle_plan(
    context: WheelLifecycleContext,
    *,
    as_of: datetime | None = None,
    thresholds: InventoryEligibilityThresholds | None = None,
) -> WheelLifecyclePlan:
    """Derive the read-only Wheel lifecycle stage without side effects."""
    effective_as_of = _utc_datetime(as_of)
    base_thresholds = thresholds or InventoryEligibilityThresholds()
    effective_thresholds = replace(
        base_thresholds,
        wheel_enabled=bool(base_thresholds.wheel_enabled and context.wheel_enabled),
    )
    snapshot = (
        EquityInventorySnapshot(
            symbol=context.symbol,
            share_quantity=context.share_quantity,
            buying_power_available=context.buying_power_available,
            as_of=effective_as_of,
        )
        if context.symbol
        else None
    )
    eligibility = evaluate_inventory_aware_family_eligibility(
        snapshot=snapshot,
        reference_strike=context.reference_strike,
        as_of=effective_as_of,
        thresholds=effective_thresholds,
        symbol_override=context.symbol,
    )
    if not context.symbol:
        return _plan(
            enabled=False,
            stage=WheelLifecycleStage.NO_WHEEL_CONTEXT,
            action=WheelLifecycleAction.NONE,
            current_family=None,
            next_family=None,
            contracts_supported=0,
            reason_codes=(REASON_NO_WHEEL_CONTEXT,),
            eligibility=eligibility,
            inventory_fsm_state=context.inventory_fsm_state,
        )
    if not effective_thresholds.wheel_enabled:
        return _plan(
            enabled=False,
            stage=WheelLifecycleStage.DISABLED,
            action=WheelLifecycleAction.NONE,
            current_family=None,
            next_family=None,
            contracts_supported=0,
            reason_codes=(REASON_WHEEL_DISABLED_PLAN,),
            eligibility=eligibility,
            inventory_fsm_state=context.inventory_fsm_state,
        )
    fsm_plan = _plan_from_inventory_fsm_state(context=context, eligibility=eligibility)
    if fsm_plan is not None:
        return fsm_plan
    open_option_plan = _plan_from_open_option_position(context=context, eligibility=eligibility)
    if open_option_plan is not None:
        return open_option_plan
    return _plan_from_eligibility(context=context, eligibility=eligibility)


def _safe_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) else default
    if isinstance(value, str):
        try:
            return int(float(value.strip()))
        except ValueError:
            return default
    return default


def _optional_float(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    if isinstance(value, str):
        try:
            parsed = float(value.strip())
        except ValueError:
            return None
        return parsed if math.isfinite(parsed) else None
    return None


def _mapping(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, Mapping):
        return None
    return cast(Mapping[str, object], value)


def _first_symbol(*values: object) -> str:
    for value in values:
        normalized = str(value or "").strip().upper()
        if normalized:
            return normalized
    return ""


def _resolve_option_type(
    *,
    risk_snapshot: Mapping[str, object],
    single_leg: Mapping[str, object] | None,
) -> str | None:
    raw = risk_snapshot.get("option_type")
    if raw in (None, "") and single_leg is not None:
        raw = single_leg.get("option_type")
    normalized = str(raw or "").strip().upper()
    return normalized if normalized in {OPTION_TYPE_CALL, OPTION_TYPE_PUT} else None


def _resolve_position_qty(
    *,
    risk_snapshot: Mapping[str, object],
    single_leg: Mapping[str, object] | None,
    option_type: str | None,
) -> int:
    if option_type not in {OPTION_TYPE_CALL, OPTION_TYPE_PUT}:
        return 0
    if single_leg is not None:
        return _safe_int(single_leg.get("qty"), 0)
    return _safe_int(risk_snapshot.get("qty"), 0)


def _shares_from_position(
    *,
    risk_snapshot: Mapping[str, object],
    single_leg: Mapping[str, object] | None,
    option_type: str | None,
) -> int:
    if option_type in {OPTION_TYPE_CALL, OPTION_TYPE_PUT}:
        return 0
    candidate = risk_snapshot.get("qty")
    if candidate in (None, "") and single_leg is not None:
        candidate = single_leg.get("qty")
    return max(0, _safe_int(candidate, 0))


def _shares_from_account_snapshot(
    account_snapshot: Mapping[str, object],
    *,
    symbol: str,
) -> int:
    by_symbol = _mapping(account_snapshot.get("share_quantity_by_symbol"))
    if by_symbol is None:
        by_symbol = _mapping(account_snapshot.get("shares_by_symbol"))
    if by_symbol is not None and symbol:
        symbol_shares = by_symbol.get(symbol)
        if symbol_shares is None:
            symbol_shares = by_symbol.get(symbol.upper())
        return max(0, _safe_int(symbol_shares, 0))
    for key in ("share_quantity", "shares_held", "stock_quantity"):
        value = account_snapshot.get(key)
        if value not in (None, ""):
            return max(0, _safe_int(value, 0))
    return 0


def _buying_power_from_account_snapshot(account_snapshot: Mapping[str, object]) -> float:
    for key in (
        "buying_power_available",
        "options_buying_power",
        "buying_power",
        "daytrading_buying_power",
    ):
        parsed = _optional_float(account_snapshot.get(key))
        if parsed is not None and parsed >= 0.0:
            return parsed
    return 0.0


def _reference_strike_from_payload(
    *,
    risk_snapshot: Mapping[str, object],
    single_leg: Mapping[str, object] | None,
    account_snapshot: Mapping[str, object],
) -> float | None:
    for source in (risk_snapshot, single_leg or {}, account_snapshot):
        for key in (
            "reference_strike",
            "strike",
            "underlying_price",
            "spot_price",
            "last_price",
            "mark_price",
        ):
            parsed = _optional_float(source.get(key))
            if parsed is not None and parsed > 0.0:
                return parsed
    return None


def _parse_inventory_fsm_state(value: object) -> InventoryFsmState | None:
    if isinstance(value, InventoryFsmState):
        return value
    normalized = str(value or "").strip()
    if not normalized:
        return None
    for candidate in (normalized, normalized.upper()):
        try:
            return InventoryFsmState(candidate)
        except ValueError:
            continue
    return None


def _inventory_fsm_state_from_payload(
    *,
    exercise_assignment_state: Mapping[str, object] | None,
    risk_snapshot: Mapping[str, object],
) -> InventoryFsmState | None:
    state_mapping = exercise_assignment_state or {}
    nested = _mapping(state_mapping.get("inventory_fsm"))
    raw: object = None
    if nested is not None:
        raw = nested.get("current_state") or nested.get("state")
    if raw in (None, ""):
        raw = state_mapping.get("inventory_fsm_state")
    if raw in (None, ""):
        raw = risk_snapshot.get("inventory_fsm_state")
    return _parse_inventory_fsm_state(raw)


def wheel_lifecycle_context_from_payload(
    *,
    unit_symbol: object,
    risk_snapshot: Mapping[str, object],
    legs: Sequence[Mapping[str, object]],
    account_snapshot: Mapping[str, object],
    exercise_assignment_state: Mapping[str, object] | None,
    wheel_enabled: bool = True,
) -> WheelLifecycleContext:
    """Project loose position-management payloads into a typed ``WheelLifecycleContext``."""
    symbol = _first_symbol(
        risk_snapshot.get("underlying_symbol"),
        unit_symbol,
        risk_snapshot.get("symbol"),
    )
    single_leg = legs[0] if len(legs) == 1 else None
    option_type = _resolve_option_type(risk_snapshot=risk_snapshot, single_leg=single_leg)
    position_qty = _resolve_position_qty(
        risk_snapshot=risk_snapshot,
        single_leg=single_leg,
        option_type=option_type,
    )
    share_quantity = max(
        _shares_from_position(
            risk_snapshot=risk_snapshot,
            single_leg=single_leg,
            option_type=option_type,
        ),
        _shares_from_account_snapshot(account_snapshot, symbol=symbol),
    )
    return WheelLifecycleContext(
        symbol=symbol,
        position_symbol=_first_symbol(
            risk_snapshot.get("position_symbol"),
            single_leg.get("symbol") if single_leg is not None else None,
        )
        or None,
        option_type=option_type,
        position_qty=position_qty,
        share_quantity=share_quantity,
        buying_power_available=_buying_power_from_account_snapshot(account_snapshot),
        reference_strike=_reference_strike_from_payload(
            risk_snapshot=risk_snapshot,
            single_leg=single_leg,
            account_snapshot=account_snapshot,
        ),
        inventory_fsm_state=_inventory_fsm_state_from_payload(
            exercise_assignment_state=exercise_assignment_state,
            risk_snapshot=risk_snapshot,
        ),
        wheel_enabled=wheel_enabled,
    )


__all__ = [
    "OPTION_TYPE_CALL",
    "OPTION_TYPE_PUT",
    "REASON_ASSIGNMENT_ACK_KEEP",
    "REASON_ASSIGNMENT_AWAITING_ACK",
    "REASON_ASSIGNMENT_EXIT_SELECTED",
    "REASON_ASSIGNMENT_PENDING_DELIVERY",
    "REASON_CC_OPEN",
    "REASON_CC_READY",
    "REASON_CSP_OPEN",
    "REASON_CSP_READY",
    "REASON_ELIGIBLE",
    "REASON_INSUFFICIENT_BUYING_POWER",
    "REASON_INSUFFICIENT_SHARES",
    "REASON_INVALID_STRIKE",
    "REASON_NO_WHEEL_CONTEXT",
    "REASON_UNKNOWN_SYMBOL",
    "REASON_WHEEL_BLOCKED",
    "REASON_WHEEL_DISABLED",
    "REASON_WHEEL_DISABLED_PLAN",
    "WHEEL_LIFECYCLE_SCHEMA_VERSION",
    "EquityInventoryReader",
    "EquityInventorySnapshot",
    "InventoryEligibilityThresholds",
    "InventoryFamilyEligibility",
    "InventoryFamilyEligibilityBundle",
    "InventoryFamilyKind",
    "WheelLifecycleAction",
    "WheelLifecycleContext",
    "WheelLifecyclePlan",
    "WheelLifecycleStage",
    "derive_wheel_lifecycle_plan",
    "wheel_lifecycle_context_from_payload",
]
