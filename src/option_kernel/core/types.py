"""Strongly typed options domain models with explicit unknown-value semantics."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

T = TypeVar("T")
U = TypeVar("U")


class OptionRight(StrEnum):
    CALL = "CALL"
    PUT = "PUT"


class LegSide(StrEnum):
    BUY_TO_OPEN = "BUY_TO_OPEN"
    SELL_TO_OPEN = "SELL_TO_OPEN"
    BUY_TO_CLOSE = "BUY_TO_CLOSE"
    SELL_TO_CLOSE = "SELL_TO_CLOSE"

    @property
    def is_opening(self) -> bool:
        return self in {LegSide.BUY_TO_OPEN, LegSide.SELL_TO_OPEN}

    @property
    def is_closing(self) -> bool:
        return self in {LegSide.BUY_TO_CLOSE, LegSide.SELL_TO_CLOSE}

    @property
    def signed_direction(self) -> int:
        return 1 if self in {LegSide.BUY_TO_OPEN, LegSide.BUY_TO_CLOSE} else -1


class IntentPurpose(StrEnum):
    OPEN_RISK = "OPEN_RISK"
    INCREASE_RISK = "INCREASE_RISK"
    REDUCE_RISK = "REDUCE_RISK"
    CLOSE_RISK = "CLOSE_RISK"

    @property
    def is_risk_reducing(self) -> bool:
        return self in {IntentPurpose.REDUCE_RISK, IntentPurpose.CLOSE_RISK}


class TriState(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


class Measured(BaseModel, Generic[T]):
    """Represents a measurement that distinguishes observed values from unknown/missing data.

    Prevents silent coercion of missing Greeks, open interest, or calendar checks to zero.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_known: bool
    value: T | None = None
    unknown_reason: str | None = None

    @model_validator(mode="after")
    def _validate_consistency(self) -> Measured[T]:
        if self.is_known and self.value is None:
            raise ValueError("Measured.known requires a non-None value.")
        if not self.is_known and not self.unknown_reason:
            raise ValueError("Measured.unknown requires a non-empty unknown_reason.")
        return self

    @staticmethod
    def known(value: U) -> Measured[U]:
        return Measured[U](is_known=True, value=value, unknown_reason=None)

    @classmethod
    def unknown(cls, reason: str) -> Measured[T]:
        return cls(is_known=False, value=None, unknown_reason=reason)


class Greeks(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    delta: Decimal
    gamma: Decimal
    theta: Decimal
    vega: Decimal


class OptionContract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str = Field(min_length=1)
    underlying: str = Field(min_length=1)
    expiration: date
    strike: Decimal = Field(gt=Decimal("0"))
    right: OptionRight
    multiplier: int = Field(default=100, gt=0)


class OptionLeg(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract: OptionContract
    side: LegSide
    quantity: int = Field(gt=0)

    @property
    def signed_quantity(self) -> int:
        return self.side.signed_direction * self.quantity


class Quote(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bid: Decimal = Field(ge=Decimal("0"))
    ask: Decimal = Field(ge=Decimal("0"))
    as_of: datetime
    open_interest: Measured[int] = Field(
        default_factory=lambda: Measured[int].unknown("open_interest_not_provided")
    )
    greeks: Measured[Greeks] = Field(
        default_factory=lambda: Measured[Greeks].unknown("greeks_not_provided")
    )

    @model_validator(mode="after")
    def _validate_bid_ask(self) -> Quote:
        if self.ask < self.bid:
            raise ValueError("Quote ask must be >= bid.")
        return self

    @property
    def mid(self) -> Decimal:
        return (self.bid + self.ask) / Decimal("2")

    @property
    def spread(self) -> Decimal:
        return self.ask - self.bid

    def age_seconds(self, now: datetime) -> float:
        return (now - self.as_of).total_seconds()


class Position(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract: OptionContract
    quantity: int  # positive = long, negative = short
    avg_cost: Decimal
    defined_max_loss: Decimal = Field(ge=Decimal("0"))
    thesis_id: str | None = None
    managed: bool = True

    @model_validator(mode="after")
    def _validate_non_zero_qty(self) -> Position:
        if self.quantity == 0:
            raise ValueError("Open position quantity must be non-zero.")
        return self


class InFlightOrder(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    intent_id: str = Field(min_length=1)
    underlying: str = Field(min_length=1)
    purpose: IntentPurpose
    reserved_max_loss: Decimal = Field(ge=Decimal("0"))
    submitted_at: datetime


class OrderIntent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    intent_id: str = Field(min_length=1)
    thesis_id: str = Field(min_length=1)
    purpose: IntentPurpose
    legs: tuple[OptionLeg, ...] = Field(min_length=1)
    limit_price: Decimal
    max_defined_loss: Decimal = Field(ge=Decimal("0"))
    created_at: datetime

    @property
    def underlyings(self) -> frozenset[str]:
        return frozenset(leg.contract.underlying for leg in self.legs)


class AccountSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    account_id: str = Field(min_length=1)
    as_of: datetime
    net_liquidation: Decimal = Field(gt=Decimal("0"))
    available_cash: Decimal
    buying_power: Decimal
    positions: tuple[Position, ...] = ()
    in_flight_orders: tuple[InFlightOrder, ...] = ()
    portfolio_greeks: Measured[Greeks] = Field(
        default_factory=lambda: Measured[Greeks].unknown("portfolio_greeks_unavailable")
    )

    def open_position_map(self) -> dict[str, Position]:
        return {pos.contract.symbol: pos for pos in self.positions}

    def total_existing_risk(self) -> Decimal:
        position_risk = sum((p.defined_max_loss for p in self.positions), Decimal("0"))
        in_flight_risk = sum(
            (o.reserved_max_loss for o in self.in_flight_orders if not o.purpose.is_risk_reducing),
            Decimal("0"),
        )
        return position_risk + in_flight_risk

    def underlying_existing_risk(self, underlying: str) -> Decimal:
        position_risk = sum(
            (p.defined_max_loss for p in self.positions if p.contract.underlying == underlying),
            Decimal("0"),
        )
        in_flight_risk = sum(
            (
                o.reserved_max_loss
                for o in self.in_flight_orders
                if o.underlying == underlying and not o.purpose.is_risk_reducing
            ),
            Decimal("0"),
        )
        return position_risk + in_flight_risk
