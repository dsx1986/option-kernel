"""Alpaca options BrokerAdapter implementation with strict paper-only safety fence."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.reconciliation import BrokerOrderStatusUpdate, FillEvent, OrderState
from option_kernel.core.types import (
    AccountSnapshot,
    InFlightOrder,
    IntentPurpose,
    LegSide,
    Measured,
    OrderIntent,
    Position,
    Quote,
)
from option_kernel.runtime.adapters.occ import parse_occ_option_symbol
from option_kernel.runtime.broker import BrokerSubmissionReceipt


class AlpacaAccountRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    account_number: str = Field(min_length=1)
    equity: Decimal
    cash: Decimal
    buying_power: Decimal


class AlpacaPositionRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str = Field(min_length=1)
    qty: int
    avg_entry_price: Decimal


class AlpacaOptionQuoteRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str = Field(min_length=1)
    bid_price: Decimal = Field(ge=Decimal("0"))
    ask_price: Decimal = Field(ge=Decimal("0"))
    timestamp: datetime
    open_interest: int | None = None


class AlpacaOrderRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    broker_order_id: str = Field(min_length=1)
    client_order_id: str = Field(min_length=1)
    status: str
    filled_qty: int = Field(ge=0)
    updated_at: datetime


class AlpacaFillRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    fill_id: str = Field(min_length=1)
    broker_order_id: str = Field(min_length=1)
    client_order_id: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    qty: int = Field(gt=0)
    side: str  # "buy" | "sell"
    price: Decimal | None = None
    timestamp: datetime


class AlpacaLegPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    side: str
    position_intent: str
    ratio_qty: int = Field(gt=0)


class AlpacaOrderSubmission(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    client_order_id: str
    order_class: str  # "simple" | "mleg"
    limit_price: Decimal
    legs: tuple[AlpacaLegPayload, ...]


@runtime_checkable
class AlpacaOptionsClient(Protocol):
    """Minimal typed transport protocol satisfied by alpaca-py wrappers or test doubles."""

    def get_account(self) -> AlpacaAccountRecord: ...

    def list_positions(self) -> Sequence[AlpacaPositionRecord]: ...

    def list_open_orders(self) -> Sequence[AlpacaOrderRecord]: ...

    def get_option_quotes(
        self, symbols: Sequence[str]
    ) -> Mapping[str, AlpacaOptionQuoteRecord]: ...

    def submit_option_order(self, order: AlpacaOrderSubmission) -> AlpacaOrderRecord: ...

    def cancel_order(self, broker_order_id: str) -> AlpacaOrderRecord: ...

    def list_fills(self, *, since: datetime | None = None) -> Sequence[AlpacaFillRecord]: ...


_ALPACA_STATUS_MAP: dict[str, OrderState] = {
    "new": OrderState.WORKING,
    "accepted": OrderState.WORKING,
    "pending_new": OrderState.PENDING_SUBMIT,
    "partially_filled": OrderState.PARTIALLY_FILLED,
    "filled": OrderState.FILLED,
    "pending_cancel": OrderState.CANCEL_PENDING,
    "canceled": OrderState.CANCELED,
    "cancelled": OrderState.CANCELED,
    "expired": OrderState.EXPIRED,
    "rejected": OrderState.REJECTED,
}

_LEG_SIDE_TO_ALPACA: dict[LegSide, tuple[str, str]] = {
    LegSide.BUY_TO_OPEN: ("buy", "buy_to_open"),
    LegSide.SELL_TO_OPEN: ("sell", "sell_to_open"),
    LegSide.BUY_TO_CLOSE: ("buy", "buy_to_close"),
    LegSide.SELL_TO_CLOSE: ("sell", "sell_to_close"),
}


class AlpacaOptionsBrokerAdapter:
    """Typed `BrokerAdapter` targeting Alpaca options API with an explicit paper-only fence."""

    def __init__(
        self,
        *,
        client: AlpacaOptionsClient,
        paper: bool = True,
        allow_live_trading: bool = False,
    ) -> None:
        if not paper and not allow_live_trading:
            raise ValueError("Live trading on Alpaca requires explicit `allow_live_trading=True`.")
        self._client = client
        self._paper = paper

    @property
    def is_paper(self) -> bool:
        return self._paper

    @staticmethod
    def check_sdk_available() -> bool:
        try:
            importlib.import_module("alpaca.trading.client")
            return True
        except ImportError:
            return False

    def submit_intent(self, intent: OrderIntent, *, now: datetime) -> BrokerSubmissionReceipt:
        legs_payload: list[AlpacaLegPayload] = []
        for leg in intent.legs:
            side_str, pos_intent = _LEG_SIDE_TO_ALPACA[leg.side]
            legs_payload.append(
                AlpacaLegPayload(
                    symbol=leg.contract.symbol,
                    side=side_str,
                    position_intent=pos_intent,
                    ratio_qty=leg.quantity,
                )
            )

        submission = AlpacaOrderSubmission(
            client_order_id=intent.intent_id,
            order_class="mleg" if len(legs_payload) > 1 else "simple",
            limit_price=intent.limit_price,
            legs=tuple(legs_payload),
        )
        record = self._client.submit_option_order(submission)
        return BrokerSubmissionReceipt(
            broker_order_id=record.broker_order_id,
            intent_id=intent.intent_id,
            accepted_at=now,
            initial_state=_ALPACA_STATUS_MAP.get(record.status.lower(), OrderState.WORKING),
        )

    def cancel_order(self, broker_order_id: str, *, now: datetime) -> BrokerOrderStatusUpdate:
        record = self._client.cancel_order(broker_order_id)
        return BrokerOrderStatusUpdate(
            broker_order_id=record.broker_order_id,
            intent_id=record.client_order_id,
            state=_ALPACA_STATUS_MAP.get(record.status.lower(), OrderState.CANCEL_PENDING),
            cumulative_filled_qty=record.filled_qty,
            as_of=now,
            reason=f"alpaca_status:{record.status}",
        )

    def fetch_account_snapshot(self, *, now: datetime) -> AccountSnapshot:
        acct = self._client.get_account()
        raw_positions = self._client.list_positions()
        raw_open_orders = self._client.list_open_orders()

        positions: list[Position] = []
        for pos in raw_positions:
            if pos.qty == 0:
                continue
            contract = parse_occ_option_symbol(pos.symbol)
            positions.append(
                Position(
                    contract=contract,
                    quantity=pos.qty,
                    avg_cost=pos.avg_entry_price,
                    defined_max_loss=Decimal("0"),
                    managed=True,
                )
            )

        in_flight = tuple(
            InFlightOrder(
                intent_id=o.client_order_id,
                underlying="UNKNOWN",
                purpose=IntentPurpose.OPEN_RISK,
                reserved_max_loss=Decimal("0"),
                submitted_at=o.updated_at,
            )
            for o in raw_open_orders
        )
        return AccountSnapshot(
            account_id=acct.account_number,
            as_of=now,
            net_liquidation=acct.equity,
            available_cash=acct.cash,
            buying_power=acct.buying_power,
            positions=tuple(positions),
            in_flight_orders=in_flight,
        )

    def fetch_quotes(self, symbols: Sequence[str], *, now: datetime) -> Mapping[str, Quote]:
        del now
        raw = self._client.get_option_quotes(symbols)
        result: dict[str, Quote] = {}
        for sym, q in raw.items():
            oi = (
                Measured.known(q.open_interest)
                if q.open_interest is not None
                else Measured[int].unknown("alpaca_oi_unavailable")
            )
            result[sym] = Quote(
                bid=q.bid_price,
                ask=q.ask_price,
                as_of=q.timestamp,
                open_interest=oi,
            )
        return result

    def fetch_fills(self, *, since: datetime | None = None) -> tuple[FillEvent, ...]:
        raw_fills = self._client.list_fills(since=since)
        events: list[FillEvent] = []
        for f in raw_fills:
            signed = f.qty if f.side.lower() == "buy" else -f.qty
            price = (
                Measured.known(f.price)
                if f.price is not None
                else Measured[Decimal].unknown("alpaca_fill_price_pending")
            )
            events.append(
                FillEvent(
                    fill_id=f.fill_id,
                    broker_order_id=f.broker_order_id,
                    intent_id=f.client_order_id,
                    contract_symbol=f.symbol,
                    filled_qty=f.qty,
                    signed_qty=signed,
                    fill_price=price,
                    occurred_at=f.timestamp,
                )
            )
        return tuple(events)
