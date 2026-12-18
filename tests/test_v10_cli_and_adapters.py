"""Tests for v1.0 CLI commands, OCC parser, Alpaca/IBKR broker adapters, and OpenAI SDK client."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from option_kernel import (
    AccountRiskConfig,
    AccountRiskGate,
    AgentContextPacket,
    AgentDecisionPacket,
    ConfidenceTier,
    DecisionAction,
    DecisionPipeline,
    ExecutionController,
    ExecutionSafetyConfig,
    ExecutionSafetyGate,
    ExecutorLeaseRegistry,
    GateEngine,
    IntentPurpose,
    LegSide,
    OpenAISDKStructuredClient,
    OpenAIStructuredAdvisor,
    OptionContract,
    OptionLeg,
    OptionRight,
    OrderIntent,
    ReconciliationEngine,
    TradeHorizon,
    TriState,
    __version__,
    format_occ_option_symbol,
    parse_occ_option_symbol,
)
from option_kernel.cli import main as cli_main
from option_kernel.core.symbols import (
    canonical_leg_symbol,
    combo_contract_set,
    duplicate_leg_symbols,
)
from option_kernel.runtime.adapters.alpaca import (
    AlpacaAccountRecord,
    AlpacaFillRecord,
    AlpacaOptionQuoteRecord,
    AlpacaOptionsBrokerAdapter,
    AlpacaOptionsClient,
    AlpacaOrderRecord,
    AlpacaOrderSubmission,
    AlpacaPositionRecord,
)
from option_kernel.runtime.adapters.ibkr import (
    IbkrAccountSummary,
    IbkrExecutionRecord,
    IbkrOptionPosition,
    IbkrOptionsBrokerAdapter,
    IbkrOptionsClient,
    IbkrOrderStatusRecord,
    IbkrOrderSubmission,
    IbkrQuoteTick,
)
from option_kernel.runtime.broker import BrokerAdapter


def _now() -> datetime:
    return datetime(2026, 12, 18, 15, 0, tzinfo=UTC)


def test_occ_symbol_parse_and_format_roundtrip() -> None:
    contract = parse_occ_option_symbol("SPY270115C00600000")
    assert contract.underlying == "SPY"
    assert contract.expiration == date(2027, 1, 15)
    assert contract.strike == Decimal("600")
    assert contract.right == OptionRight.CALL
    assert format_occ_option_symbol(contract) == "SPY270115C00600000"

    fractional = parse_occ_option_symbol("IWM261221P00240500")
    assert fractional.strike == Decimal("240.5")
    assert format_occ_option_symbol(fractional) == "IWM261221P00240500"

    with pytest.raises(ValueError, match="Invalid OCC"):
        parse_occ_option_symbol("BAD_SYMBOL")


class _FakeAlpacaClient:
    def __init__(self, now: datetime) -> None:
        self._now = now
        self.submitted: list[AlpacaOrderSubmission] = []

    def get_account(self) -> AlpacaAccountRecord:
        return AlpacaAccountRecord(
            account_number="PA-001",
            equity=Decimal("25000"),
            cash=Decimal("18000"),
            buying_power=Decimal("18000"),
        )

    def list_positions(self) -> Sequence[AlpacaPositionRecord]:
        return (
            AlpacaPositionRecord(
                symbol="SPY270115C00600000",
                qty=1,
                avg_entry_price=Decimal("5.00"),
            ),
        )

    def list_open_orders(self) -> Sequence[AlpacaOrderRecord]:
        return ()

    def get_option_quotes(self, symbols: Sequence[str]) -> Mapping[str, AlpacaOptionQuoteRecord]:
        return {
            sym: AlpacaOptionQuoteRecord(
                symbol=sym,
                bid_price=Decimal("5.00"),
                ask_price=Decimal("5.10"),
                timestamp=self._now,
                open_interest=1200,
            )
            for sym in symbols
        }

    def submit_option_order(self, order: AlpacaOrderSubmission) -> AlpacaOrderRecord:
        self.submitted.append(order)
        return AlpacaOrderRecord(
            broker_order_id="ALP-999",
            client_order_id=order.client_order_id,
            status="filled",
            filled_qty=1,
            updated_at=self._now,
        )

    def cancel_order(self, broker_order_id: str) -> AlpacaOrderRecord:
        return AlpacaOrderRecord(
            broker_order_id=broker_order_id,
            client_order_id="intent-1",
            status="canceled",
            filled_qty=0,
            updated_at=self._now,
        )

    def list_fills(self, *, since: datetime | None = None) -> Sequence[AlpacaFillRecord]:
        del since
        if not self.submitted:
            return ()
        sub = self.submitted[-1]
        return (
            AlpacaFillRecord(
                fill_id="fill-alp-1",
                broker_order_id="ALP-999",
                client_order_id=sub.client_order_id,
                symbol=sub.legs[0].symbol,
                qty=sub.legs[0].ratio_qty,
                side=sub.legs[0].side,
                price=Decimal("5.05"),
                timestamp=self._now,
            ),
        )


def test_alpaca_adapter_paper_fence_and_execution_controller_integration() -> None:
    now = _now()
    client = _FakeAlpacaClient(now)
    assert isinstance(client, AlpacaOptionsClient)

    # Live trading without explicit authorization must fail closed.
    with pytest.raises(ValueError, match="allow_live_trading"):
        AlpacaOptionsBrokerAdapter(client=client, paper=False)

    adapter = AlpacaOptionsBrokerAdapter(client=client, paper=True)
    assert isinstance(adapter, BrokerAdapter)
    assert adapter.is_paper is True

    exec_gate = ExecutionSafetyGate(ExecutionSafetyConfig(max_quote_age_seconds=15.0))
    controller = ExecutionController(
        pipeline=DecisionPipeline(
            gate_engine=GateEngine(),
            risk_gate=AccountRiskGate(
                AccountRiskConfig(
                    max_account_risk_pct=Decimal("0.10"),
                    block_entry_on_unknown_greeks=False,
                )
            ),
            execution_gate=exec_gate,
        ),
        execution_gate=exec_gate,
        broker=adapter,
        reconciliation=ReconciliationEngine(),
        leases=ExecutorLeaseRegistry(),
    )

    c_long = parse_occ_option_symbol("SPY270115C00600000")
    c_short = parse_occ_option_symbol("SPY270115C00605000")
    intent = OrderIntent(
        intent_id="alp-mleg-1",
        thesis_id="th-1",
        purpose=IntentPurpose.OPEN_RISK,
        legs=(
            OptionLeg(contract=c_long, side=LegSide.BUY_TO_OPEN, quantity=1),
            OptionLeg(contract=c_short, side=LegSide.SELL_TO_OPEN, quantity=1),
        ),
        limit_price=Decimal("2.10"),
        max_defined_loss=Decimal("210"),
        created_at=now,
    )
    out = controller.execute_intent(
        intent=intent,
        scope_id="grp-alp-1",
        owner_id="paper-loop",
        now=now,
    )
    assert out.submitted is True
    assert out.receipt is not None
    assert out.receipt.broker_order_id == "ALP-999"
    assert client.submitted[0].order_class == "mleg"


class _FakeIbkrClient:
    def __init__(self, now: datetime) -> None:
        self._now = now
        self.orders: list[IbkrOrderSubmission] = []

    def account_summary(self) -> IbkrAccountSummary:
        return IbkrAccountSummary(
            account_code="DU123456",
            net_liquidation=Decimal("50000"),
            total_cash=Decimal("40000"),
            buying_power=Decimal("40000"),
        )

    def portfolio_positions(self) -> Sequence[IbkrOptionPosition]:
        return ()

    def snapshot_quotes(self, occ_symbols: Sequence[str]) -> Mapping[str, IbkrQuoteTick]:
        return {
            sym: IbkrQuoteTick(
                occ_symbol=sym,
                bid=Decimal("5.00"),
                ask=Decimal("5.10"),
                as_of=self._now,
                open_interest=900,
            )
            for sym in occ_symbols
        }

    def place_combo_order(self, order: IbkrOrderSubmission) -> IbkrOrderStatusRecord:
        self.orders.append(order)
        return IbkrOrderStatusRecord(
            perm_or_order_id="IB-777",
            order_ref=order.order_ref,
            status="Submitted",
            filled=0,
            as_of=self._now,
        )

    def cancel_order(self, perm_or_order_id: str) -> IbkrOrderStatusRecord:
        return IbkrOrderStatusRecord(
            perm_or_order_id=perm_or_order_id,
            order_ref="ib-1",
            status="Cancelled",
            filled=0,
            as_of=self._now,
        )

    def list_executions(self, *, since: datetime | None = None) -> Sequence[IbkrExecutionRecord]:
        del since
        return ()


def test_ibkr_adapter_port_fence_and_combo_submission() -> None:
    now = _now()
    client = _FakeIbkrClient(now)
    assert isinstance(client, IbkrOptionsClient)

    # Port 4001/7496 (live) without explicit allow_live_trading=True must fail closed.
    with pytest.raises(ValueError, match="paper port"):
        IbkrOptionsBrokerAdapter(client=client, port=4001)

    adapter = IbkrOptionsBrokerAdapter(client=client, port=4002)
    assert isinstance(adapter, BrokerAdapter)
    assert adapter.is_paper is True

    c1 = OptionContract(
        symbol="QQQ270115C00500000",
        underlying="QQQ",
        expiration=date(2027, 1, 15),
        strike=Decimal("500"),
        right=OptionRight.CALL,
    )
    receipt = adapter.submit_intent(
        OrderIntent(
            intent_id="ib-1",
            thesis_id="th-ib",
            purpose=IntentPurpose.OPEN_RISK,
            legs=(OptionLeg(contract=c1, side=LegSide.BUY_TO_OPEN, quantity=1),),
            limit_price=Decimal("5.05"),
            max_defined_loss=Decimal("505"),
            created_at=now,
        ),
        now=now,
    )
    assert receipt.broker_order_id == "IB-777"
    cancel = adapter.cancel_order("IB-777", now=now)
    assert cancel.state.value == "CANCELED"


class _FakeResponsesResult:
    def __init__(self, output_text: str) -> None:
        self.output_text = output_text


class _FakeResponsesEndpoint:
    def __init__(self, output_text: str) -> None:
        self._output_text = output_text

    def create(
        self,
        *,
        model: str,
        instructions: str,
        input: str,
        text: dict[str, object],
    ) -> _FakeResponsesResult:
        del model, instructions, input
        assert "format" in text
        return _FakeResponsesResult(self._output_text)


class _FakeOpenAIClient:
    def __init__(self, output_text: str) -> None:
        self._responses = _FakeResponsesEndpoint(output_text)

    @property
    def responses(self) -> _FakeResponsesEndpoint:
        return self._responses


def test_openai_sdk_structured_client_adapter_roundtrip() -> None:
    now = _now()
    expected_json = AgentDecisionPacket(
        action=DecisionAction.NO_TRADE,
        horizon=TradeHorizon.MULTI_DAY,
        confidence=ConfidenceTier.MEDIUM,
        invalidation_condition="N/A",
        rationale="Waiting for cleaner implied-vol pricing.",
    ).model_dump_json()

    sdk_wrapper = OpenAISDKStructuredClient(client=_FakeOpenAIClient(expected_json))
    advisor = OpenAIStructuredAdvisor(client=sdk_wrapper, model="gpt-5-mini")
    resp = advisor.advise(
        context=AgentContextPacket(
            snapshot_id="snap-v10",
            as_of=now,
            remaining_account_risk_budget=Decimal("1000"),
            portfolio_greeks_state=TriState.PASS,
        ),
        now=now,
    )
    assert resp.degraded_to_no_trade is False
    assert resp.decision.action == DecisionAction.NO_TRADE
    assert resp.provenance.advisor_id == "openai:gpt-5-mini"


def test_cli_version_stress_replay_and_audit_demos(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    assert cli_main(["version"]) == 0
    assert f"option-kernel {__version__}" in capsys.readouterr().out

    assert cli_main(["stress", "--demo"]) == 0
    stress_out = json.loads(capsys.readouterr().out)
    assert stress_out["status"] == "PASS"

    assert cli_main(["replay", "--demo"]) == 0
    replay_out = json.loads(capsys.readouterr().out)
    assert replay_out["approved_count"] == 1
    assert replay_out["total_contract_violations"] == 0

    assert cli_main(["audit", "--demo"]) == 0
    audit_out = json.loads(capsys.readouterr().out)
    assert audit_out["assignment_coverage"] == "RISK_DETECTED"
    assert audit_out["cascade_severity"] == "CRITICAL"
    assert audit_out["gate_approved"] is False
    assert len(audit_out["blocking_reasons"]) == 1
    assert len(audit_out["contract_violations"]) == 1
    assert len(audit_out["position_drifts"]) == 1

    # Verify --input JSON path works cleanly as well.
    from option_kernel import AccountSnapshot, Measured, UnderlyingMarketState
    from option_kernel.cli import StressCliInput

    in_file = tmp_path / "stress.json"
    now = _now()
    sample = StressCliInput(
        as_of=now,
        account=AccountSnapshot(
            account_id="cli-test",
            as_of=now,
            net_liquidation=Decimal("25000"),
            available_cash=Decimal("20000"),
            buying_power=Decimal("20000"),
        ),
        market_states={
            "SPY": UnderlyingMarketState(
                underlying="SPY", spot=Decimal("600"), implied_vol=Measured.known(Decimal("0.18"))
            )
        },
    )
    in_file.write_text(sample.model_dump_json(), encoding="utf-8")
    assert cli_main(["stress", "--input", str(in_file)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"


def test_compact_occ_aliases_share_inventory_and_order_identity() -> None:
    call = "SPY270115C00600000"
    put = "SPY270115P00600000"
    padded = " o:spy   270115c00600000 "
    assert parse_occ_option_symbol(padded).symbol == call
    assert canonical_leg_symbol(padded) == call
    assert canonical_leg_symbol("BRK B") == "BRK B"
    assert duplicate_leg_symbols([call, put, padded, call]) == (call,)
    assert combo_contract_set([put, padded]) == (call, put)
    assert combo_contract_set([padded, call]) == ()
    assert combo_contract_set([call, put, "UNKNOWN"]) == ()
    with pytest.raises(ValueError):
        parse_occ_option_symbol("SPY270229C00600000")
