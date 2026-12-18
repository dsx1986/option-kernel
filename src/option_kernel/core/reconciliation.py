"""Deterministic order, late-fill, and broker-position reconciliation state machine."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from math import isfinite

from pydantic import BaseModel, ConfigDict, Field, model_validator

from option_kernel.core.symbols import canonical_leg_symbol
from option_kernel.core.types import Measured, Position


class OrderState(StrEnum):
    PENDING_SUBMIT = "PENDING_SUBMIT"
    WORKING = "WORKING"
    CANCEL_PENDING = "CANCEL_PENDING"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    RECONCILE_MISMATCH = "RECONCILE_MISMATCH"

    @property
    def is_terminal(self) -> bool:
        return self in {
            OrderState.FILLED,
            OrderState.CANCELED,
            OrderState.REJECTED,
            OrderState.EXPIRED,
        }


class FillEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    fill_id: str = Field(min_length=1)
    broker_order_id: str = Field(min_length=1)
    intent_id: str = Field(min_length=1)
    contract_symbol: str = Field(min_length=1)
    filled_qty: int = Field(gt=0)
    signed_qty: int
    fill_price: Measured[Decimal] = Field(
        default_factory=lambda: Measured[Decimal].unknown("fill_price_pending")
    )
    occurred_at: datetime

    @model_validator(mode="after")
    def _validate_signed_matches_abs(self) -> FillEvent:
        if abs(self.signed_qty) != self.filled_qty:
            raise ValueError("abs(signed_qty) must equal filled_qty.")
        return self


class BrokerOrderStatusUpdate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    broker_order_id: str = Field(min_length=1)
    intent_id: str = Field(min_length=1)
    state: OrderState
    cumulative_filled_qty: int = Field(ge=0)
    as_of: datetime
    reason: str = ""


class TrackedOrder(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    intent_id: str
    broker_order_id: str
    target_qty: int = Field(gt=0)
    cumulative_filled_qty: int = Field(ge=0)
    state: OrderState
    seen_fill_ids: tuple[str, ...] = ()
    pending_price_fill_ids: tuple[str, ...] = ()
    late_fill_observed: bool = False
    updated_at: datetime

    @property
    def residual_qty(self) -> int:
        return max(0, self.target_qty - self.cumulative_filled_qty)

    @property
    def safe_to_resubmit(self) -> bool:
        """Only terminal zero-fill states without mismatch permit a fresh resubmit."""
        return (
            self.state in {OrderState.CANCELED, OrderState.REJECTED, OrderState.EXPIRED}
            and self.cumulative_filled_qty == 0
            and not self.late_fill_observed
        )


class ReconciliationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    order: TrackedOrder
    safe_to_resubmit: bool
    duplicate_fill_ignored: bool = False
    late_fill_after_cancel: bool = False
    pending_price_reconciliation: bool = False
    audit_note: str


class PositionDriftKind(StrEnum):
    MISSING_AT_BROKER = "MISSING_AT_BROKER"
    UNEXPECTED_AT_BROKER = "UNEXPECTED_AT_BROKER"
    QUANTITY_MISMATCH = "QUANTITY_MISMATCH"


def position_drift_kind(
    local_qty: float | Decimal | None,
    broker_qty: float | Decimal | None,
    *,
    tolerance: float = 0.0,
) -> PositionDriftKind | None:
    """Compare signed quantities from complete inventory snapshots.

    None denotes an absent row, never an unreadable quantity on a present row.
    Preserve exact Decimal comparisons and distinguish explicit flat rows.
    """
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid quantity tolerance.")
    if any(q is not None and not isfinite(q) for q in (local_qty, broker_qty)):
        raise ValueError("Non-finite inventory quantity.")
    if local_qty is None:
        return None if broker_qty is None else PositionDriftKind.UNEXPECTED_AT_BROKER
    if broker_qty is None:
        return PositionDriftKind.MISSING_AT_BROKER
    if local_qty == broker_qty:
        return None
    if tolerance:
        if isinstance(local_qty, Decimal) or isinstance(broker_qty, Decimal):
            delta = abs(Decimal(local_qty) - Decimal(broker_qty))
        else:
            delta = abs(local_qty - broker_qty)
        if delta <= tolerance:
            return None
    return PositionDriftKind.QUANTITY_MISMATCH


def _net_inventory(positions: Sequence[Position]) -> dict[str, int]:
    net: Counter[str] = Counter()
    for row in positions:
        net[canonical_leg_symbol(row.contract.symbol)] += row.quantity
    return {symbol: quantity for symbol, quantity in net.items() if quantity}


class PositionDrift(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_symbol: str
    kind: PositionDriftKind
    local_qty: int
    broker_qty: int
    detail: str


class ReconciliationEngine:
    """Tracks submitted orders, deduplicates fills, flags late fills, and detects position drift."""

    def __init__(self) -> None:
        self._orders: dict[str, TrackedOrder] = {}

    def get_order(self, intent_id: str) -> TrackedOrder | None:
        return self._orders.get(intent_id)

    def register_submitted(
        self,
        *,
        intent_id: str,
        broker_order_id: str,
        target_qty: int,
        now: datetime,
    ) -> TrackedOrder:
        if intent_id in self._orders:
            raise ValueError(f"Order intent '{intent_id}' is already registered.")
        order = TrackedOrder(
            intent_id=intent_id,
            broker_order_id=broker_order_id,
            target_qty=target_qty,
            cumulative_filled_qty=0,
            state=OrderState.WORKING,
            updated_at=now,
        )
        self._orders[intent_id] = order
        return order

    def request_cancel(self, *, intent_id: str, now: datetime) -> ReconciliationResult:
        order = self._require_order(intent_id)
        if order.state.is_terminal:
            return ReconciliationResult(
                order=order,
                safe_to_resubmit=order.safe_to_resubmit,
                pending_price_reconciliation=len(order.pending_price_fill_ids) > 0,
                audit_note=f"Cancel ignored; order already terminal ({order.state.value}).",
            )
        updated = order.model_copy(update={"state": OrderState.CANCEL_PENDING, "updated_at": now})
        self._orders[intent_id] = updated
        return ReconciliationResult(
            order=updated,
            safe_to_resubmit=False,
            pending_price_reconciliation=len(updated.pending_price_fill_ids) > 0,
            audit_note="Cancel requested; resubmit locked until terminal broker confirmation.",
        )

    def apply_fill(self, fill: FillEvent) -> ReconciliationResult:
        order = self._require_order(fill.intent_id)

        # Deduplicate combo vs. leg-level or retried fill callbacks.
        if fill.fill_id in order.seen_fill_ids:
            return ReconciliationResult(
                order=order,
                safe_to_resubmit=order.safe_to_resubmit,
                duplicate_fill_ignored=True,
                late_fill_after_cancel=order.late_fill_observed,
                pending_price_reconciliation=len(order.pending_price_fill_ids) > 0,
                audit_note=f"Duplicate fill_id '{fill.fill_id}' ignored.",
            )

        is_late_after_cancel = order.state in {OrderState.CANCEL_PENDING, OrderState.CANCELED}
        new_cum = order.cumulative_filled_qty + fill.filled_qty
        seen_ids = (*order.seen_fill_ids, fill.fill_id)
        pending_price_ids = (
            order.pending_price_fill_ids
            if fill.fill_price.is_known
            else (*order.pending_price_fill_ids, fill.fill_id)
        )

        if new_cum > order.target_qty:
            new_state = OrderState.RECONCILE_MISMATCH
            note = (
                f"Overfill detected on '{fill.intent_id}': cumulative {new_cum} > "
                f"target {order.target_qty}."
            )
        elif new_cum == order.target_qty:
            new_state = OrderState.FILLED
            note = (
                "Late fill completed order after cancel."
                if is_late_after_cancel
                else "Order fully filled."
            )
        else:
            new_state = (
                OrderState.CANCEL_PENDING
                if order.state == OrderState.CANCEL_PENDING
                else OrderState.PARTIALLY_FILLED
            )
            note = (
                f"Late partial fill ({fill.filled_qty}) arrived after cancel; "
                f"cumulative={new_cum}/{order.target_qty}."
                if is_late_after_cancel
                else f"Partial fill recorded ({new_cum}/{order.target_qty})."
            )

        if not fill.fill_price.is_known:
            note += f" Price pending ({fill.fill_price.unknown_reason}); qty truth updated."

        updated = order.model_copy(
            update={
                "cumulative_filled_qty": new_cum,
                "state": new_state,
                "seen_fill_ids": seen_ids,
                "pending_price_fill_ids": pending_price_ids,
                "late_fill_observed": order.late_fill_observed or is_late_after_cancel,
                "updated_at": fill.occurred_at,
            }
        )
        self._orders[fill.intent_id] = updated
        return ReconciliationResult(
            order=updated,
            safe_to_resubmit=updated.safe_to_resubmit,
            late_fill_after_cancel=is_late_after_cancel,
            pending_price_reconciliation=len(updated.pending_price_fill_ids) > 0,
            audit_note=note,
        )

    def apply_status_update(self, update: BrokerOrderStatusUpdate) -> ReconciliationResult:
        order = self._require_order(update.intent_id)

        # Never let a stale broker status erase fills already observed locally.
        if update.cumulative_filled_qty < order.cumulative_filled_qty:
            mismatched = order.model_copy(
                update={"state": OrderState.RECONCILE_MISMATCH, "updated_at": update.as_of}
            )
            self._orders[update.intent_id] = mismatched
            return ReconciliationResult(
                order=mismatched,
                safe_to_resubmit=False,
                late_fill_after_cancel=mismatched.late_fill_observed,
                pending_price_reconciliation=len(mismatched.pending_price_fill_ids) > 0,
                audit_note=(
                    f"Broker status reported cumulative={update.cumulative_filled_qty} < "
                    f"local ledger {order.cumulative_filled_qty}; flagged RECONCILE_MISMATCH."
                ),
            )

        new_cum = max(order.cumulative_filled_qty, update.cumulative_filled_qty)
        new_state = update.state
        if new_cum >= order.target_qty:
            new_state = OrderState.FILLED

        updated = order.model_copy(
            update={
                "cumulative_filled_qty": new_cum,
                "state": new_state,
                "updated_at": update.as_of,
            }
        )
        self._orders[update.intent_id] = updated
        return ReconciliationResult(
            order=updated,
            safe_to_resubmit=updated.safe_to_resubmit,
            late_fill_after_cancel=updated.late_fill_observed,
            pending_price_reconciliation=len(updated.pending_price_fill_ids) > 0,
            audit_note=(
                f"Status reconciled to {updated.state.value} "
                f"(filled={updated.cumulative_filled_qty}/{updated.target_qty})."
            ),
        )

    @staticmethod
    def reconcile_positions(
        *,
        local_positions: Sequence[Position],
        broker_positions: Sequence[Position],
    ) -> tuple[PositionDrift, ...]:
        """Compare local ledger positions against authoritative broker positions."""
        local_map = _net_inventory(local_positions)
        broker_map = _net_inventory(broker_positions)
        all_symbols = sorted(set(local_map) | set(broker_map))

        drifts: list[PositionDrift] = []
        for sym in all_symbols:
            kind = position_drift_kind(local_map.get(sym), broker_map.get(sym))
            if kind is None:
                continue
            local_q = local_map.get(sym, 0)
            broker_q = broker_map.get(sym, 0)
            if kind is PositionDriftKind.MISSING_AT_BROKER:
                detail = f"Local ledger holds {local_q} {sym}, but broker reports 0."
            elif kind is PositionDriftKind.UNEXPECTED_AT_BROKER:
                detail = f"Broker holds {broker_q} {sym}, missing from local ledger."
            else:
                detail = f"Quantity mismatch on {sym}: local={local_q}, broker={broker_q}."
            drifts.append(
                PositionDrift(
                    contract_symbol=sym,
                    kind=kind,
                    local_qty=local_q,
                    broker_qty=broker_q,
                    detail=detail,
                )
            )
        return tuple(drifts)

    def _require_order(self, intent_id: str) -> TrackedOrder:
        order = self._orders.get(intent_id)
        if order is None:
            raise KeyError(f"Unknown intent_id '{intent_id}'.")
        return order
