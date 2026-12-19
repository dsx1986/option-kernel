"""Pure post-assignment inventory finite-state machine (no database or broker I/O).

Models explicit delivery, acknowledgement, escalation timeout, exit dispatch,
and inventory auto-merge transitions with terminal-state enforcement.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum


class InventoryFsmState(StrEnum):
    """Lifecycle states for post-assignment delivered underlying inventory."""

    PENDING_DELIVERY = "PENDING_DELIVERY"
    DELIVERED_AWAITING_ACK = "DELIVERED_AWAITING_ACK"
    ACK_KEEP = "ACK_KEEP"
    ACK_EXIT_QUEUED = "ACK_EXIT_QUEUED"
    EXIT_DISPATCHED = "EXIT_DISPATCHED"
    EXITED = "EXITED"
    MERGED_INTO_INVENTORY = "MERGED_INTO_INVENTORY"
    ESCALATED_NO_ACK_TIMEOUT = "ESCALATED_NO_ACK_TIMEOUT"


_TRANSITIONS: Mapping[tuple[InventoryFsmState, str], InventoryFsmState] = {
    (InventoryFsmState.PENDING_DELIVERY, "delivery_observed"): (
        InventoryFsmState.DELIVERED_AWAITING_ACK
    ),
    (InventoryFsmState.DELIVERED_AWAITING_ACK, "ack_keep"): InventoryFsmState.ACK_KEEP,
    (InventoryFsmState.DELIVERED_AWAITING_ACK, "ack_exit"): InventoryFsmState.ACK_EXIT_QUEUED,
    (InventoryFsmState.DELIVERED_AWAITING_ACK, "ack_timeout"): (
        InventoryFsmState.ESCALATED_NO_ACK_TIMEOUT
    ),
    (InventoryFsmState.ACK_EXIT_QUEUED, "exit_dispatched"): InventoryFsmState.EXIT_DISPATCHED,
    (InventoryFsmState.EXIT_DISPATCHED, "exit_filled"): InventoryFsmState.EXITED,
    (InventoryFsmState.ACK_KEEP, "auto_merge"): InventoryFsmState.MERGED_INTO_INVENTORY,
    (InventoryFsmState.ESCALATED_NO_ACK_TIMEOUT, "ack_keep"): InventoryFsmState.ACK_KEEP,
    (InventoryFsmState.ESCALATED_NO_ACK_TIMEOUT, "ack_exit"): InventoryFsmState.ACK_EXIT_QUEUED,
}

TERMINAL_STATES: frozenset[InventoryFsmState] = frozenset(
    {InventoryFsmState.EXITED, InventoryFsmState.MERGED_INTO_INVENTORY}
)


@dataclass(frozen=True, slots=True)
class InventoryFsmEvent:
    """An action event applied to an ``InventoryFsmState``."""

    action: str
    actor: str | None = None
    reason: str | None = None
    occurred_at: datetime | None = None
    metadata: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True)
class InventoryFsmTransition:
    """Pure materialized transition record returned by ``apply_transition``."""

    from_state: InventoryFsmState
    to_state: InventoryFsmState
    action: str
    actor: str | None
    reason: str | None
    occurred_at: datetime

    def as_dict(self) -> dict[str, object]:
        return {
            "from_state": self.from_state.value,
            "to_state": self.to_state.value,
            "action": self.action,
            "actor": self.actor,
            "reason": self.reason,
            "occurred_at": self.occurred_at.isoformat(),
        }


class InvalidInventoryFsmTransition(ValueError):
    """Raised when ``(state, action)`` is not an allowed transition."""


def allowed_transitions(state: InventoryFsmState) -> dict[str, InventoryFsmState]:
    """Return the ``action -> next_state`` mapping permitted from ``state``."""
    return {
        action: next_state
        for (from_state, action), next_state in _TRANSITIONS.items()
        if from_state == state
    }


def validate_transition(state: InventoryFsmState, action: str) -> InventoryFsmState:
    """Return the next state or raise ``InvalidInventoryFsmTransition``."""
    if state in TERMINAL_STATES:
        raise InvalidInventoryFsmTransition(
            f"state {state.value!r} is terminal; action {action!r} rejected"
        )
    cleaned = (action or "").strip().lower()
    if not cleaned:
        raise InvalidInventoryFsmTransition("missing action")
    key = (state, cleaned)
    if key not in _TRANSITIONS:
        raise InvalidInventoryFsmTransition(
            f"no transition for state={state.value!r}, action={cleaned!r}"
        )
    return _TRANSITIONS[key]


def apply_transition(
    state: InventoryFsmState,
    event: InventoryFsmEvent,
    *,
    now: datetime | None = None,
) -> InventoryFsmTransition:
    """Validate and materialize one pure FSM transition."""
    next_state = validate_transition(state, event.action)
    occurred = event.occurred_at or now or datetime.now(UTC)
    if occurred.tzinfo is None:
        occurred = occurred.replace(tzinfo=UTC)
    return InventoryFsmTransition(
        from_state=state,
        to_state=next_state,
        action=event.action.strip().lower(),
        actor=event.actor,
        reason=event.reason,
        occurred_at=occurred,
    )


def _elapsed_at_least(
    entered_at: datetime,
    threshold_seconds: int,
    now: datetime | None,
) -> bool:
    reference = now if now is not None else datetime.now(UTC)
    entered = entered_at.replace(tzinfo=UTC) if entered_at.tzinfo is None else entered_at
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=UTC)
    return reference - entered >= timedelta(seconds=max(int(threshold_seconds), 0))


def is_escalated(
    *,
    state: InventoryFsmState,
    entered_at: datetime,
    timeout_seconds: int,
    now: datetime | None = None,
) -> bool:
    """Return True when ``DELIVERED_AWAITING_ACK`` has exceeded ``timeout_seconds``."""
    if state != InventoryFsmState.DELIVERED_AWAITING_ACK:
        return False
    return _elapsed_at_least(entered_at, timeout_seconds, now)


def is_auto_merge_due(
    *,
    state: InventoryFsmState,
    entered_at: datetime,
    auto_merge_seconds: int,
    now: datetime | None = None,
) -> bool:
    """Return True when ``ACK_KEEP`` has reached ``auto_merge_seconds``."""
    if state != InventoryFsmState.ACK_KEEP:
        return False
    return _elapsed_at_least(entered_at, auto_merge_seconds, now)


__all__ = [
    "TERMINAL_STATES",
    "InvalidInventoryFsmTransition",
    "InventoryFsmEvent",
    "InventoryFsmState",
    "InventoryFsmTransition",
    "allowed_transitions",
    "apply_transition",
    "is_auto_merge_due",
    "is_escalated",
    "validate_transition",
]
