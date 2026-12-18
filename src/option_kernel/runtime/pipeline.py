"""4-stage deterministic DecisionPipeline: DataReady -> Strategy -> AccountRisk -> ExecSafety."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from option_kernel.agent.contracts import DecisionProvenance
from option_kernel.core.execution import ExecutionSafetyGate
from option_kernel.core.gates import (
    GateClass,
    GateEngine,
    GateEvaluationSummary,
    GateOutcome,
    GateVerdict,
)
from option_kernel.core.risk import AccountRiskGate
from option_kernel.core.stress import StressEvaluationReport
from option_kernel.core.types import AccountSnapshot, OrderIntent, Quote, TriState


class DataReadinessReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    overall: TriState
    verdicts: tuple[GateVerdict, ...]


class PipelineResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    approved: bool
    data_readiness: DataReadinessReport
    summary: GateEvaluationSummary
    provenance: DecisionProvenance | None = None

    @property
    def blocking_reasons(self) -> tuple[str, ...]:
        return self.summary.blocking_reasons

    @property
    def warnings(self) -> tuple[str, ...]:
        return self.summary.warnings


class DecisionPipeline:
    """Composable 4-stage pipeline enforcing Gate Taxonomy A-G."""

    def __init__(
        self,
        *,
        gate_engine: GateEngine,
        risk_gate: AccountRiskGate,
        execution_gate: ExecutionSafetyGate,
    ) -> None:
        self._gate_engine = gate_engine
        self._risk_gate = risk_gate
        self._execution_gate = execution_gate

    def evaluate(
        self,
        *,
        intent: OrderIntent,
        account: AccountSnapshot,
        quotes: Mapping[str, Quote],
        now: datetime,
        extra_verdicts: Sequence[GateVerdict] = (),
        provenance: DecisionProvenance | None = None,
        stress_report: StressEvaluationReport | None = None,
    ) -> PipelineResult:
        # Stage 1: DataReady (Class D — degrades with `unknown`, never synchronously blocks).
        readiness = self._check_data_readiness(intent=intent, account=account, quotes=quotes)

        # Stage 2: StrategySelect / external verdicts (Class E/F/G or broker-unenforced C).
        # Stage 3: AccountRiskGate (Class A).
        risk_verdicts = self._risk_gate.evaluate(
            intent=intent,
            account=account,
            stress_report=stress_report,
        )

        # Stage 4: ExecutionSafetyGate (Class B).
        exec_verdicts = self._execution_gate.evaluate(
            intent=intent,
            account=account,
            quotes=quotes,
            now=now,
        )

        all_verdicts: list[GateVerdict] = [
            *readiness.verdicts,
            *extra_verdicts,
            *risk_verdicts,
            *exec_verdicts,
        ]
        if provenance is None:
            all_verdicts.append(
                GateVerdict(
                    gate_name="audit_provenance",
                    gate_class=GateClass.G,
                    outcome=GateOutcome.WARN,
                    reason="DecisionProvenance omitted; recorded as Class G warning only.",
                )
            )

        summary = self._gate_engine.evaluate(all_verdicts)
        return PipelineResult(
            approved=summary.approved,
            data_readiness=readiness,
            summary=summary,
            provenance=provenance,
        )

    @staticmethod
    def _check_data_readiness(
        *,
        intent: OrderIntent,
        account: AccountSnapshot,
        quotes: Mapping[str, Quote],
    ) -> DataReadinessReport:
        verdicts: list[GateVerdict] = []
        has_unknown = False

        if not account.portfolio_greeks.is_known:
            has_unknown = True
            verdicts.append(
                GateVerdict(
                    gate_name="data_ready:portfolio_greeks",
                    gate_class=GateClass.D,
                    outcome=GateOutcome.UNKNOWN_DEGRADED,
                    reason=f"Portfolio Greeks unknown: {account.portfolio_greeks.unknown_reason}",
                )
            )

        for leg in intent.legs:
            sym = leg.contract.symbol
            quote = quotes.get(sym)
            if quote is None:
                has_unknown = True
                verdicts.append(
                    GateVerdict(
                        gate_name=f"data_ready:quote:{sym}",
                        gate_class=GateClass.D,
                        outcome=GateOutcome.UNKNOWN_DEGRADED,
                        reason=f"Quote missing for {sym}.",
                    )
                )
                continue
            if not quote.open_interest.is_known:
                has_unknown = True
                verdicts.append(
                    GateVerdict(
                        gate_name=f"data_ready:open_interest:{sym}",
                        gate_class=GateClass.D,
                        outcome=GateOutcome.UNKNOWN_DEGRADED,
                        reason=(
                            f"Open interest unreported for {sym}: "
                            f"{quote.open_interest.unknown_reason}"
                        ),
                    )
                )

        if not verdicts:
            verdicts.append(
                GateVerdict(
                    gate_name="data_ready",
                    gate_class=GateClass.D,
                    outcome=GateOutcome.PASS,
                    reason="All required market and account telemetry observed.",
                )
            )

        return DataReadinessReport(
            overall=TriState.UNKNOWN if has_unknown else TriState.PASS,
            verdicts=tuple(verdicts),
        )
