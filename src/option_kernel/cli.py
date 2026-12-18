"""Zero-dependency CLI for option-kernel (`option-kernel {version,stress,replay,audit}`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from option_kernel import __version__
from option_kernel.core.assignment import DividendCalendarEntry, EarlyAssignmentMonitor
from option_kernel.core.cascade import evaluate_assignment_cascade
from option_kernel.core.execution import ExecutionSafetyConfig, ExecutionSafetyGate
from option_kernel.core.gates import GateClass, GateEngine, GateOutcome, GateVerdict
from option_kernel.core.reconciliation import ReconciliationEngine
from option_kernel.core.risk import AccountRiskConfig, AccountRiskGate
from option_kernel.core.stress import ScenarioStressEngine, UnderlyingMarketState
from option_kernel.core.types import (
    AccountSnapshot,
    Greeks,
    IntentPurpose,
    LegSide,
    Measured,
    OptionContract,
    OptionLeg,
    OptionRight,
    OrderIntent,
    Position,
    Quote,
)
from option_kernel.runtime.pipeline import DecisionPipeline
from option_kernel.runtime.replay import ReplayFrame, ReplayHarness


class StressCliInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    as_of: datetime
    account: AccountSnapshot
    market_states: dict[str, UnderlyingMarketState]
    candidate: OrderIntent | None = None


class ReplayCliInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_account_risk_pct: Decimal = Decimal("0.10")
    max_single_underlying_risk_pct: Decimal = Decimal("0.05")
    max_stress_loss_pct: Decimal | None = Decimal("0.15")
    max_quote_age_seconds: float = 15.0
    frames: tuple[ReplayFrame, ...] = Field(min_length=1)


class AuditCliInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    as_of: datetime
    broker_account: AccountSnapshot
    local_positions: tuple[Position, ...] = ()
    quotes: dict[str, Quote] = Field(default_factory=dict)
    market_states: dict[str, UnderlyingMarketState] = Field(default_factory=dict)
    dividend_calendar: dict[str, DividendCalendarEntry] = Field(default_factory=dict)
    verdicts: tuple[GateVerdict, ...] = ()


def _demo_now() -> datetime:
    return datetime(2026, 12, 18, 15, 0, tzinfo=UTC)


def _build_demo_stress_input() -> StressCliInput:
    now = _demo_now()
    exp = date(2027, 1, 15)
    spy_put = OptionContract(
        symbol="SPY270115P00600000",
        underlying="SPY",
        expiration=exp,
        strike=Decimal("600"),
        right=OptionRight.PUT,
    )
    nvda_put = OptionContract(
        symbol="NVDA270115P00140000",
        underlying="NVDA",
        expiration=exp,
        strike=Decimal("140"),
        right=OptionRight.PUT,
    )
    account = AccountSnapshot(
        account_id="demo-paper",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("20000"),
        buying_power=Decimal("20000"),
        positions=(
            Position(
                contract=spy_put,
                quantity=2,
                avg_cost=Decimal("8.00"),
                defined_max_loss=Decimal("800"),
            ),
        ),
    )
    candidate = OrderIntent(
        intent_id="demo-open-nvda",
        thesis_id="demo-bear",
        purpose=IntentPurpose.OPEN_RISK,
        legs=(OptionLeg(contract=nvda_put, side=LegSide.BUY_TO_OPEN, quantity=2),),
        limit_price=Decimal("4.50"),
        max_defined_loss=Decimal("900"),
        created_at=now,
    )
    markets = {
        "SPY": UnderlyingMarketState(
            underlying="SPY", spot=Decimal("600"), implied_vol=Measured.known(Decimal("0.18"))
        ),
        "NVDA": UnderlyingMarketState(
            underlying="NVDA",
            spot=Decimal("140"),
            implied_vol=Measured.known(Decimal("0.45")),
            beta_to_market=Decimal("1.6"),
        ),
    }
    return StressCliInput(as_of=now, account=account, market_states=markets, candidate=candidate)


def _build_demo_replay_input() -> ReplayCliInput:
    now = _demo_now()
    exp = date(2027, 1, 15)
    c600 = OptionContract(
        symbol="SPY270115C00600000",
        underlying="SPY",
        expiration=exp,
        strike=Decimal("600"),
        right=OptionRight.CALL,
    )
    account = AccountSnapshot(
        account_id="demo-paper",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("18000"),
        buying_power=Decimal("18000"),
        portfolio_greeks=Measured.known(
            Greeks(delta=Decimal("0"), gamma=Decimal("0"), theta=Decimal("0"), vega=Decimal("0"))
        ),
    )
    quotes = {
        c600.symbol: Quote(
            bid=Decimal("5.00"),
            ask=Decimal("5.10"),
            as_of=now,
            open_interest=Measured.known(1200),
        )
    }
    markets = {
        "SPY": UnderlyingMarketState(
            underlying="SPY", spot=Decimal("600"), implied_vol=Measured.known(Decimal("0.18"))
        )
    }
    frame = ReplayFrame(
        frame_id="demo-f1",
        now=now,
        account=account,
        quotes=quotes,
        market_states=markets,
        intent=OrderIntent(
            intent_id="demo-open-1",
            thesis_id="demo-th-1",
            purpose=IntentPurpose.OPEN_RISK,
            legs=(OptionLeg(contract=c600, side=LegSide.BUY_TO_OPEN, quantity=1),),
            limit_price=Decimal("5.05"),
            max_defined_loss=Decimal("505"),
            created_at=now,
        ),
    )
    return ReplayCliInput(frames=(frame,))


def _build_demo_audit_input() -> AuditCliInput:
    now = _demo_now()
    aapl_short = OptionContract(
        symbol="AAPL261219C00220000",
        underlying="AAPL",
        expiration=now.date() + timedelta(days=1),
        strike=Decimal("220"),
        right=OptionRight.CALL,
    )
    broker_pos = Position(
        contract=aapl_short,
        quantity=-2,
        avg_cost=Decimal("10.00"),
        defined_max_loss=Decimal("0"),
    )
    local_pos = broker_pos.model_copy(update={"quantity": -1})
    account = AccountSnapshot(
        account_id="demo-paper",
        as_of=now,
        net_liquidation=Decimal("25000"),
        available_cash=Decimal("15000"),
        buying_power=Decimal("15000"),
        positions=(broker_pos,),
    )
    return AuditCliInput(
        as_of=now,
        broker_account=account,
        local_positions=(local_pos,),
        quotes={aapl_short.symbol: Quote(bid=Decimal("12.10"), ask=Decimal("12.20"), as_of=now)},
        market_states={
            "AAPL": UnderlyingMarketState(
                underlying="AAPL", spot=Decimal("232"), implied_vol=Measured.known(Decimal("0.24"))
            )
        },
        verdicts=(
            GateVerdict(
                gate_name="citation_audit",
                gate_class=GateClass.G,
                outcome=GateOutcome.BLOCK,
                reason="Optional metadata missing",
            ),
        ),
    )


def run_stress_cmd(*, input_path: str | None, use_demo: bool) -> str:
    payload = (
        _build_demo_stress_input()
        if use_demo or input_path is None
        else StressCliInput.model_validate_json(Path(input_path).read_text(encoding="utf-8"))
    )
    report = ScenarioStressEngine().evaluate(
        account=payload.account,
        market_states=payload.market_states,
        as_of=payload.as_of,
        candidate=payload.candidate,
    )
    return report.model_dump_json(indent=2)


def run_replay_cmd(*, input_path: str | None, use_demo: bool) -> tuple[str, int]:
    payload = (
        _build_demo_replay_input()
        if use_demo or input_path is None
        else ReplayCliInput.model_validate_json(Path(input_path).read_text(encoding="utf-8"))
    )
    harness = ReplayHarness(
        pipeline_factory=lambda: DecisionPipeline(
            gate_engine=GateEngine(),
            risk_gate=AccountRiskGate(
                AccountRiskConfig(
                    max_account_risk_pct=payload.max_account_risk_pct,
                    max_single_underlying_risk_pct=payload.max_single_underlying_risk_pct,
                    max_stress_loss_pct=payload.max_stress_loss_pct,
                )
            ),
            execution_gate=ExecutionSafetyGate(
                ExecutionSafetyConfig(max_quote_age_seconds=payload.max_quote_age_seconds)
            ),
        )
    )
    report = harness.run(payload.frames)
    exit_code = 1 if report.total_contract_violations > 0 else 0
    return report.model_dump_json(indent=2), exit_code


def run_audit_cmd(*, input_path: str | None, use_demo: bool) -> str:
    payload = (
        _build_demo_audit_input()
        if use_demo or input_path is None
        else AuditCliInput.model_validate_json(Path(input_path).read_text(encoding="utf-8"))
    )
    assignment = EarlyAssignmentMonitor().evaluate(
        account=payload.broker_account,
        quotes=payload.quotes,
        market_states=payload.market_states,
        dividend_calendar=payload.dividend_calendar,
        as_of=payload.as_of,
    )
    cascade = evaluate_assignment_cascade(
        account=payload.broker_account,
        as_of=payload.as_of,
    )
    drifts = ReconciliationEngine.reconcile_positions(
        local_positions=payload.local_positions,
        broker_positions=payload.broker_account.positions,
    )
    gate_summary = GateEngine().evaluate(
        (*payload.verdicts, *assignment.gate_verdicts, *cascade.gate_verdicts)
    )
    out = {
        "account_id": payload.broker_account.account_id,
        "as_of": payload.as_of.isoformat(),
        "assignment_coverage": assignment.overall_coverage.value,
        "cascade_severity": cascade.worst_severity.value,
        "position_drifts": [json.loads(d.model_dump_json()) for d in drifts],
        "gate_approved": gate_summary.approved,
        "contract_violations": list(gate_summary.contract_violations),
        "blocking_reasons": list(gate_summary.blocking_reasons),
    }
    return json.dumps(out, indent=2)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="option-kernel",
        description="Deterministic safety kernel & risk gate CLI for US equity options.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print option-kernel version.")

    for name, help_text in (
        ("stress", "Run multi-underlying correlated scenario stress evaluation."),
        ("replay", "Run deterministic multi-frame pipeline replay."),
        ("audit", "Audit gate taxonomy, assignment coverage, BP cascade, and position drift."),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--input", help="Path to JSON input payload.")
        p.add_argument("--demo", action="store_true", help="Run with built-in demo fixture.")

    args = parser.parse_args(list(argv) if argv is not None else None)
    cmd: str = args.command

    if cmd == "version":
        print(f"option-kernel {__version__}")
        return 0

    input_path: str | None = args.input
    use_demo: bool = bool(args.demo)
    if input_path is None and not use_demo:
        parser.error(f"'{cmd}' requires either --input <file.json> or --demo.")

    if cmd == "stress":
        print(run_stress_cmd(input_path=input_path, use_demo=use_demo))
        return 0
    if cmd == "replay":
        out, code = run_replay_cmd(input_path=input_path, use_demo=use_demo)
        print(out)
        return code
    if cmd == "audit":
        print(run_audit_cmd(input_path=input_path, use_demo=use_demo))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
