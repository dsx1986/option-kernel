"""Lifecycle primitives: thesis lineage, intact/broken-leg classification, executor leases."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.types import Position


class TradeHorizon(StrEnum):
    INTRADAY = "INTRADAY"
    MULTI_DAY = "MULTI_DAY"
    SWING = "SWING"


class PositionGroupStatus(StrEnum):
    INTACT = "INTACT"
    BROKEN_LEG = "BROKEN_LEG"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"


class ThesisLineage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    thesis_id: str = Field(min_length=1)
    opened_at: datetime
    planned_horizon: TradeHorizon
    invalidation_summary: str = Field(min_length=1)


class PositionGroup(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    group_id: str = Field(min_length=1)
    lineage: ThesisLineage
    expected_leg_ratios: Mapping[str, int]  # symbol -> signed unit ratio (e.g. +1 / -1)
    status: PositionGroupStatus

    @classmethod
    def classify(
        cls,
        *,
        group_id: str,
        lineage: ThesisLineage,
        expected_leg_ratios: Mapping[str, int],
        live_positions: Sequence[Position],
        closing_in_flight: bool = False,
    ) -> PositionGroup:
        """Classify whether a multi-leg group is INTACT, BROKEN_LEG, CLOSING, or CLOSED."""
        live_qty = {p.contract.symbol: p.quantity for p in live_positions}
        relevant = {sym: live_qty.get(sym, 0) for sym in expected_leg_ratios}

        if all(qty == 0 for qty in relevant.values()):
            status = PositionGroupStatus.CLOSED
        elif closing_in_flight:
            status = PositionGroupStatus.CLOSING
        else:
            status = (
                PositionGroupStatus.INTACT
                if _ratios_match(expected_leg_ratios, relevant)
                else PositionGroupStatus.BROKEN_LEG
            )

        return cls(
            group_id=group_id,
            lineage=lineage,
            expected_leg_ratios=dict(expected_leg_ratios),
            status=status,
        )


def _ratios_match(expected: Mapping[str, int], actual: Mapping[str, int]) -> bool:
    if not expected:
        return False
    scale: int | None = None
    for sym, unit_ratio in expected.items():
        qty = actual.get(sym, 0)
        if unit_ratio == 0 or qty == 0:
            return False
        if (qty > 0) != (unit_ratio > 0):
            return False
        if qty % unit_ratio != 0:
            return False
        leg_scale = qty // unit_ratio
        if leg_scale <= 0:
            return False
        if scale is None:
            scale = leg_scale
        elif leg_scale != scale:
            return False
    return scale is not None


class ExecutorLease(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    scope_id: str = Field(min_length=1)
    owner_id: str = Field(min_length=1)
    acquired_at: datetime
    expires_at: datetime


class ExecutorLeaseRegistry:
    """Enforces the Survive invariant: one risk scope has at most one active executor at a time."""

    def __init__(self) -> None:
        self._leases: dict[str, ExecutorLease] = {}

    def acquire(
        self,
        *,
        scope_id: str,
        owner_id: str,
        now: datetime,
        ttl: timedelta,
    ) -> ExecutorLease | None:
        existing = self._leases.get(scope_id)
        if existing is not None and existing.expires_at > now and existing.owner_id != owner_id:
            return None
        lease = ExecutorLease(
            scope_id=scope_id,
            owner_id=owner_id,
            acquired_at=now,
            expires_at=now + ttl,
        )
        self._leases[scope_id] = lease
        return lease

    def release(self, *, scope_id: str, owner_id: str) -> bool:
        existing = self._leases.get(scope_id)
        if existing is None or existing.owner_id != owner_id:
            return False
        del self._leases[scope_id]
        return True

    def active_owner(self, *, scope_id: str, now: datetime) -> str | None:
        existing = self._leases.get(scope_id)
        if existing is None or existing.expires_at <= now:
            return None
        return existing.owner_id
