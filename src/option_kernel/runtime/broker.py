"""Narrow BrokerAdapter protocol, InMemoryPaperBroker simulator, and ExecutionController."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.agent.contracts import DecisionProvenance
from option_kernel.core.execution import ExecutionSafetyGate
from option_kernel.core.gates import GateVerdict
from option_kernel.core.lifecycle import ExecutorLeaseRegistry
from option_kernel.core.reconciliation import (
    BrokerOrderStatusUpdate,
    FillEvent,
    OrderState,
    ReconciliationEngine,
    ReconciliationResult,
)
from option_kernel.core.stress import StressEvaluationReport
from option_kernel.core.types import (
    AccountSnapshot,
    Measured,
    OptionContract,
    OrderIntent,
    Position,
    Quote,
)
from option_kernel.runtime.pipeline import DecisionPipeline, PipelineResult


class BrokerSubmissionReceipt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    broker_order_id: str = Field(min_length=1)
    intent_id: str = Field(min_length=1)
    accepted_at: datetime
    initial_state: OrderState


@runtime_checkable
class BrokerAdapter(Protocol):
    """Minimal synchronous broker protocol for paper/live execution adapters."""

    def submit_intent(self, intent: OrderIntent, *, now: datetime) -> BrokerSubmissionReceipt: ...

    def cancel_order(self, broker_order_id: str, *, now: datetime) -> BrokerOrderStatusUpdate: ...

    def fetch_account_snapshot(self, *, now: datetime) -> AccountSnapshot: ...

    def fetch_quotes(self, symbols: Sequence[str], *, now: datetime) -> Mapping[str, Quote]: ...

    def fetch_fills(self, *, since: datetime | None = None) -> tuple[FillEvent, ...]: ...


class InMemoryPaperBroker:
    """Zero-Docker in-memory paper broker supporting full, partial, and late-after-cancel fills."""

    def __init__(
        self,
        *,
        initial_account: AccountSnapshot,
        quotes: Mapping[str, Quote],
        auto_fill_on_submit: bool = True,
    ) -> None:
        self._account = initial_account
        self._quotes: dict[str, Quote] = dict(quotes)
        self._auto_fill = auto_fill_on_submit
        self._orders: dict[str, tuple[OrderIntent, OrderState, int]] = {}
        self._fills: list[FillEvent] = []
        self._seq = 0

    def update_quotes(self, quotes: Mapping[str, Quote]) -> None:
        self._quotes.update(quotes)

    def submit_intent(self, intent: OrderIntent, *, now: datetime) -> BrokerSubmissionReceipt:
        self._seq += 1
        broker_order_id = f"PAPER-{self._seq:06d}"
        self._orders[broker_order_id] = (intent, OrderState.WORKING, 0)

        if self._auto_fill:
            self._fill_order(broker_order_id=broker_order_id, fill_ratio=1, now=now)
            initial_state = OrderState.FILLED
        else:
            initial_state = OrderState.WORKING

        return BrokerSubmissionReceipt(
            broker_order_id=broker_order_id,
            intent_id=intent.intent_id,
            accepted_at=now,
            initial_state=initial_state,
        )

    def cancel_order(self, broker_order_id: str, *, now: datetime) -> BrokerOrderStatusUpdate:
        intent, state, cum_qty = self._orders[broker_order_id]
        if state.is_terminal:
            return BrokerOrderStatusUpdate(
                broker_order_id=broker_order_id,
                intent_id=intent.intent_id,
                state=state,
                cumulative_filled_qty=cum_qty,
                as_of=now,
                reason="already_terminal",
            )
        self._orders[broker_order_id] = (intent, OrderState.CANCELED, cum_qty)
        return BrokerOrderStatusUpdate(
            broker_order_id=broker_order_id,
            intent_id=intent.intent_id,
            state=OrderState.CANCELED,
            cumulative_filled_qty=cum_qty,
            as_of=now,
            reason="canceled_by_client",
        )

    def simulate_fill(
        self,
        *,
        broker_order_id: str,
        leg_units: int,
        now: datetime,
        price_known: bool = True,
    ) -> tuple[FillEvent, ...]:
        """Inject a partial, full, or late-after-cancel fill into the paper broker."""
        return self._fill_order(
            broker_order_id=broker_order_id,
            fill_ratio=leg_units,
            now=now,
            price_known=price_known,
        )

    def fetch_account_snapshot(self, *, now: datetime) -> AccountSnapshot:
        return self._account.model_copy(update={"as_of": now})

    def fetch_quotes(self, symbols: Sequence[str], *, now: datetime) -> Mapping[str, Quote]:
        del now
        return {sym: self._quotes[sym] for sym in symbols if sym in self._quotes}

    def fetch_fills(self, *, since: datetime | None = None) -> tuple[FillEvent, ...]:
        if since is None:
            return tuple(self._fills)
        return tuple(f for f in self._fills if f.occurred_at >= since)

    def _fill_order(
        self,
        *,
        broker_order_id: str,
        fill_ratio: int,
        now: datetime,
        price_known: bool = True,
    ) -> tuple[FillEvent, ...]:
        intent, state, cum_qty = self._orders[broker_order_id]
        positions_by_sym: dict[str, Position] = {
            p.contract.symbol: p for p in self._account.positions
        }
        contracts_by_sym: dict[str, OptionContract] = {
            p.contract.symbol: p.contract for p in self._account.positions
        }

        emitted: list[FillEvent] = []
        added_qty = 0
        for idx, leg in enumerate(intent.legs, start=1):
            qty_to_fill = min(leg.quantity, fill_ratio) if fill_ratio > 0 else leg.quantity
            signed_delta = leg.side.signed_direction * qty_to_fill
            quote = self._quotes.get(leg.contract.symbol)
            mid_price = quote.mid if quote is not None else abs(intent.limit_price)
            fill_price = (
                Measured.known(mid_price)
                if price_known
                else Measured[Decimal].unknown("delayed_execution_price")
            )
            fill_id = f"{broker_order_id}-F{len(self._fills) + 1}-L{idx}"
            fill_event = FillEvent(
                fill_id=fill_id,
                broker_order_id=broker_order_id,
                intent_id=intent.intent_id,
                contract_symbol=leg.contract.symbol,
                filled_qty=qty_to_fill,
                signed_qty=signed_delta,
                fill_price=fill_price,
                occurred_at=now,
            )
            self._fills.append(fill_event)
            emitted.append(fill_event)
            added_qty += qty_to_fill

            contracts_by_sym[leg.contract.symbol] = leg.contract
            existing = positions_by_sym.get(leg.contract.symbol)
            new_qty = (existing.quantity if existing is not None else 0) + signed_delta
            if new_qty == 0:
                positions_by_sym.pop(leg.contract.symbol, None)
            else:
                positions_by_sym[leg.contract.symbol] = Position(
                    contract=leg.contract,
                    quantity=new_qty,
                    avg_cost=mid_price,
                    defined_max_loss=intent.max_defined_loss if new_qty > 0 else Decimal("0"),
                    thesis_id=intent.thesis_id,
                    managed=True,
                )

        target_total = sum(leg.quantity for leg in intent.legs)
        new_cum = cum_qty + added_qty
        new_state = (
            OrderState.FILLED
            if new_cum >= target_total
            else (state if state == OrderState.CANCELED else OrderState.PARTIALLY_FILLED)
        )
        self._orders[broker_order_id] = (intent, new_state, new_cum)
        self._account = self._account.model_copy(
            update={"positions": tuple(positions_by_sym.values()), "as_of": now}
        )
        return tuple(emitted)


class ExecutionDispatchOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    submitted: bool
    lease_rejected: bool = False
    pipeline_result: PipelineResult | None = None
    receipt: BrokerSubmissionReceipt | None = None
    reconciliation_events: tuple[ReconciliationResult, ...] = ()
    detail: str


class ExecutionController:
    """Connects single-executor lease, 4-stage pipeline, broker adapter, and reconciliation."""

    def __init__(
        self,
        *,
        pipeline: DecisionPipeline,
        execution_gate: ExecutionSafetyGate,
        broker: BrokerAdapter,
        reconciliation: ReconciliationEngine,
        leases: ExecutorLeaseRegistry,
    ) -> None:
        self._pipeline = pipeline
        self._execution_gate = execution_gate
        self._broker = broker
        self._reconciliation = reconciliation
        self._leases = leases

    def execute_intent(
        self,
        *,
        intent: OrderIntent,
        scope_id: str,
        owner_id: str,
        now: datetime,
        lease_ttl: timedelta = timedelta(seconds=30),
        extra_verdicts: Sequence[GateVerdict] = (),
        provenance: DecisionProvenance | None = None,
        stress_report: StressEvaluationReport | None = None,
    ) -> ExecutionDispatchOutcome:
        lease = self._leases.acquire(scope_id=scope_id, owner_id=owner_id, now=now, ttl=lease_ttl)
        if lease is None:
            active = self._leases.active_owner(scope_id=scope_id, now=now)
            return ExecutionDispatchOutcome(
                submitted=False,
                lease_rejected=True,
                detail=f"Scope '{scope_id}' is currently leased by active executor '{active}'.",
            )

        try:
            account = self._broker.fetch_account_snapshot(now=now)
            symbols = [leg.contract.symbol for leg in intent.legs]
            quotes = self._broker.fetch_quotes(symbols, now=now)

            result = self._pipeline.evaluate(
                intent=intent,
                account=account,
                quotes=quotes,
                now=now,
                extra_verdicts=extra_verdicts,
                provenance=provenance,
                stress_report=stress_report,
            )
            if not result.approved:
                return ExecutionDispatchOutcome(
                    submitted=False,
                    pipeline_result=result,
                    detail="Blocked by safety pipeline: " + "; ".join(result.blocking_reasons),
                )

            receipt = self._broker.submit_intent(intent, now=now)
            self._execution_gate.record_submitted(intent.intent_id)
            target_qty = sum(leg.quantity for leg in intent.legs)
            self._reconciliation.register_submitted(
                intent_id=intent.intent_id,
                broker_order_id=receipt.broker_order_id,
                target_qty=target_qty,
                now=now,
            )

            recon_events: list[ReconciliationResult] = []
            for fill in self._broker.fetch_fills():
                if fill.intent_id == intent.intent_id:
                    recon_events.append(self._reconciliation.apply_fill(fill))

            return ExecutionDispatchOutcome(
                submitted=True,
                pipeline_result=result,
                receipt=receipt,
                reconciliation_events=tuple(recon_events),
                detail=(
                    f"Submitted order {receipt.broker_order_id} ({receipt.initial_state.value})."
                ),
            )
        finally:
            self._leases.release(scope_id=scope_id, owner_id=owner_id)
