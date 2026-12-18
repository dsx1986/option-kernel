"""IBKR options BrokerAdapter implementation with port-based paper safety fence."""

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
    Measured,
    OptionContract,
    OrderIntent,
    Position,
    Quote,
)
from option_kernel.runtime.adapters.occ import format_occ_option_symbol, parse_occ_option_symbol
from option_kernel.runtime.broker import BrokerSubmissionReceipt

IBKR_PAPER_PORTS = frozenset({4002, 7497})


class IbkrAccountSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    account_code: str = Field(min_length=1)
    net_liquidation: Decimal
    total_cash: Decimal
    buying_power: Decimal


class IbkrOptionPosition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    occ_symbol: str = Field(min_length=1)
    quantity: int
    avg_cost_per_share: Decimal


class IbkrQuoteTick(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    occ_symbol: str = Field(min_length=1)
    bid: Decimal = Field(ge=Decimal("0"))
    ask: Decimal = Field(ge=Decimal("0"))
    as_of: datetime
    open_interest: int | None = None


class IbkrComboLegSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    occ_symbol: str
    action: str  # "BUY" | "SELL"
    ratio: int = Field(gt=0)
    contract: OptionContract


class IbkrOrderSubmission(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    order_ref: str
    limit_price: Decimal
    legs: tuple[IbkrComboLegSpec, ...]


class IbkrOrderStatusRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    perm_or_order_id: str = Field(min_length=1)
    order_ref: str = Field(min_length=1)
    status: str
    filled: int = Field(ge=0)
    as_of: datetime


class IbkrExecutionRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    exec_id: str = Field(min_length=1)
    perm_or_order_id: str = Field(min_length=1)
    order_ref: str = Field(min_length=1)
    occ_symbol: str = Field(min_length=1)
    shares: int = Field(gt=0)
    side: str  # "BOT" | "SLD"
    price: Decimal | None = None
    exec_time: datetime


@runtime_checkable
class IbkrOptionsClient(Protocol):
    """Minimal typed transport protocol satisfied by ib_async wrappers or test doubles."""

    def account_summary(self) -> IbkrAccountSummary: ...

    def portfolio_positions(self) -> Sequence[IbkrOptionPosition]: ...

    def snapshot_quotes(self, occ_symbols: Sequence[str]) -> Mapping[str, IbkrQuoteTick]: ...

    def place_combo_order(self, order: IbkrOrderSubmission) -> IbkrOrderStatusRecord: ...

    def cancel_order(self, perm_or_order_id: str) -> IbkrOrderStatusRecord: ...

    def list_executions(
        self, *, since: datetime | None = None
    ) -> Sequence[IbkrExecutionRecord]: ...


_IBKR_STATUS_MAP: dict[str, OrderState] = {
    "pendingsubmit": OrderState.PENDING_SUBMIT,
    "presubmitted": OrderState.WORKING,
    "submitted": OrderState.WORKING,
    "pendingcancel": OrderState.CANCEL_PENDING,
    "cancelled": OrderState.CANCELED,
    "apicanceled": OrderState.CANCELED,
    "filled": OrderState.FILLED,
    "inactive": OrderState.REJECTED,
}


class IbkrOptionsBrokerAdapter:
    """Typed `BrokerAdapter` targeting IBKR TWS / Gateway with paper-port safety fence."""

    def __init__(
        self,
        *,
        client: IbkrOptionsClient,
        port: int = 4002,
        allow_live_trading: bool = False,
    ) -> None:
        if port not in IBKR_PAPER_PORTS and not allow_live_trading:
            raise ValueError(
                f"Port {port} is not a standard IBKR paper port ({sorted(IBKR_PAPER_PORTS)}); "
                "set `allow_live_trading=True` explicitly to enable live ports."
            )
        self._client = client
        self._port = port

    @property
    def is_paper(self) -> bool:
        return self._port in IBKR_PAPER_PORTS

    @staticmethod
    def check_sdk_available() -> bool:
        try:
            importlib.import_module("ib_async")
            return True
        except ImportError:
            return False

    def submit_intent(self, intent: OrderIntent, *, now: datetime) -> BrokerSubmissionReceipt:
        combo_legs = tuple(
            IbkrComboLegSpec(
                occ_symbol=format_occ_option_symbol(leg.contract),
                action="BUY" if leg.side.signed_direction > 0 else "SELL",
                ratio=leg.quantity,
                contract=leg.contract,
            )
            for leg in intent.legs
        )
        record = self._client.place_combo_order(
            IbkrOrderSubmission(
                order_ref=intent.intent_id,
                limit_price=intent.limit_price,
                legs=combo_legs,
            )
        )
        return BrokerSubmissionReceipt(
            broker_order_id=record.perm_or_order_id,
            intent_id=intent.intent_id,
            accepted_at=now,
            initial_state=_IBKR_STATUS_MAP.get(record.status.lower(), OrderState.WORKING),
        )

    def cancel_order(self, broker_order_id: str, *, now: datetime) -> BrokerOrderStatusUpdate:
        record = self._client.cancel_order(broker_order_id)
        return BrokerOrderStatusUpdate(
            broker_order_id=record.perm_or_order_id,
            intent_id=record.order_ref,
            state=_IBKR_STATUS_MAP.get(record.status.lower(), OrderState.CANCEL_PENDING),
            cumulative_filled_qty=record.filled,
            as_of=now,
            reason=f"ibkr_status:{record.status}",
        )

    def fetch_account_snapshot(self, *, now: datetime) -> AccountSnapshot:
        acct = self._client.account_summary()
        raw_positions = self._client.portfolio_positions()
        positions: list[Position] = []
        for pos in raw_positions:
            if pos.quantity == 0:
                continue
            contract = parse_occ_option_symbol(pos.occ_symbol)
            positions.append(
                Position(
                    contract=contract,
                    quantity=pos.quantity,
                    avg_cost=pos.avg_cost_per_share,
                    defined_max_loss=Decimal("0"),
                    managed=True,
                )
            )
        return AccountSnapshot(
            account_id=acct.account_code,
            as_of=now,
            net_liquidation=acct.net_liquidation,
            available_cash=acct.total_cash,
            buying_power=acct.buying_power,
            positions=tuple(positions),
        )

    def fetch_quotes(self, symbols: Sequence[str], *, now: datetime) -> Mapping[str, Quote]:
        del now
        raw = self._client.snapshot_quotes(symbols)
        result: dict[str, Quote] = {}
        for sym, tick in raw.items():
            oi = (
                Measured.known(tick.open_interest)
                if tick.open_interest is not None
                else Measured[int].unknown("ibkr_oi_unavailable")
            )
            result[sym] = Quote(
                bid=tick.bid,
                ask=tick.ask,
                as_of=tick.as_of,
                open_interest=oi,
            )
        return result

    def fetch_fills(self, *, since: datetime | None = None) -> tuple[FillEvent, ...]:
        raw_execs = self._client.list_executions(since=since)
        events: list[FillEvent] = []
        for ex in raw_execs:
            signed = ex.shares if ex.side.upper() == "BOT" else -ex.shares
            price = (
                Measured.known(ex.price)
                if ex.price is not None
                else Measured[Decimal].unknown("ibkr_fill_price_pending")
            )
            events.append(
                FillEvent(
                    fill_id=ex.exec_id,
                    broker_order_id=ex.perm_or_order_id,
                    intent_id=ex.order_ref,
                    contract_symbol=ex.occ_symbol,
                    filled_qty=ex.shares,
                    signed_qty=signed,
                    fill_price=price,
                    occurred_at=ex.exec_time,
                )
            )
        return tuple(events)
