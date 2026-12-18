"""Deterministic snapshot replay harness for regression testing the 4-stage pipeline."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.agent.contracts import DecisionProvenance
from option_kernel.core.assignment import (
    AssignmentMonitorConfig,
    CoverageState,
    DividendCalendarEntry,
    EarlyAssignmentMonitor,
)
from option_kernel.core.gates import GateVerdict
from option_kernel.core.stress import (
    STANDARD_STRESS_SCENARIOS,
    ScenarioShock,
    ScenarioStressEngine,
    UnderlyingMarketState,
)
from option_kernel.core.types import (
    AccountSnapshot,
    IntentPurpose,
    Measured,
    OrderIntent,
    Quote,
    TriState,
)
from option_kernel.runtime.pipeline import DecisionPipeline


class ReplayFrame(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_id: str = Field(min_length=1)
    now: datetime
    account: AccountSnapshot
    quotes: Mapping[str, Quote]
    intent: OrderIntent
    market_states: Mapping[str, UnderlyingMarketState] = Field(default_factory=dict)
    dividend_calendar: Mapping[str, DividendCalendarEntry] = Field(default_factory=dict)
    extra_verdicts: tuple[GateVerdict, ...] = ()
    provenance: DecisionProvenance | None = None


class ReplayFrameOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_id: str
    intent_id: str
    purpose: IntentPurpose
    approved: bool
    data_readiness: TriState
    stress_worst_loss: Measured[Decimal]
    assignment_coverage: CoverageState
    blocking_reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    contract_violations: tuple[str, ...]


class ReplayReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    total_frames: int
    approved_count: int
    blocked_count: int
    degraded_data_count: int
    total_contract_violations: int
    frames: tuple[ReplayFrameOutcome, ...]


class ReplayHarness:
    """Replays timestamped frames deterministically through stress, assignment, and pipeline."""

    def __init__(
        self,
        *,
        pipeline_factory: Callable[[], DecisionPipeline],
        stress_engine: ScenarioStressEngine | None = None,
        assignment_monitor: EarlyAssignmentMonitor | None = None,
        scenarios: Sequence[ScenarioShock] = STANDARD_STRESS_SCENARIOS,
    ) -> None:
        self._pipeline_factory = pipeline_factory
        self._stress_engine = stress_engine or ScenarioStressEngine()
        self._assignment_monitor = assignment_monitor or EarlyAssignmentMonitor(
            AssignmentMonitorConfig()
        )
        self._scenarios = tuple(scenarios)

    def run(self, frames: Sequence[ReplayFrame]) -> ReplayReport:
        pipeline = self._pipeline_factory()
        outcomes: list[ReplayFrameOutcome] = []

        for frame in frames:
            stress_report = self._stress_engine.evaluate(
                account=frame.account,
                candidate=frame.intent,
                market_states=frame.market_states,
                as_of=frame.now,
                scenarios=self._scenarios,
            )
            assignment_report = self._assignment_monitor.evaluate(
                account=frame.account,
                quotes=frame.quotes,
                market_states=frame.market_states,
                dividend_calendar=frame.dividend_calendar,
                as_of=frame.now,
            )

            combined_extra = (*frame.extra_verdicts, *assignment_report.gate_verdicts)
            result = pipeline.evaluate(
                intent=frame.intent,
                account=frame.account,
                quotes=frame.quotes,
                now=frame.now,
                extra_verdicts=combined_extra,
                provenance=frame.provenance,
                stress_report=stress_report,
            )
            outcomes.append(
                ReplayFrameOutcome(
                    frame_id=frame.frame_id,
                    intent_id=frame.intent.intent_id,
                    purpose=frame.intent.purpose,
                    approved=result.approved,
                    data_readiness=result.data_readiness.overall,
                    stress_worst_loss=stress_report.worst_case_loss,
                    assignment_coverage=assignment_report.overall_coverage,
                    blocking_reasons=result.blocking_reasons,
                    warnings=result.warnings,
                    contract_violations=result.summary.contract_violations,
                )
            )

        return ReplayReport(
            total_frames=len(outcomes),
            approved_count=sum(1 for o in outcomes if o.approved),
            blocked_count=sum(1 for o in outcomes if not o.approved),
            degraded_data_count=sum(1 for o in outcomes if o.data_readiness == TriState.UNKNOWN),
            total_contract_violations=sum(len(o.contract_violations) for o in outcomes),
            frames=tuple(outcomes),
        )
