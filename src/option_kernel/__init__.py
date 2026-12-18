"""option-kernel: Deterministic safety kernel and typed AI-agent runtime for options trading."""

from option_kernel.core.assignment import (
    AssignmentMonitorConfig,
    AssignmentMonitorReport,
    AssignmentRiskReason,
    CoverageState,
    DividendCalendarEntry,
    EarlyAssignmentMonitor,
    PositionAssignmentAssessment,
)
from option_kernel.core.execution import ExecutionSafetyConfig, ExecutionSafetyGate
from option_kernel.core.gates import GateClass, GateEngine, GateOutcome, GateVerdict
from option_kernel.core.lifecycle import (
    ExecutorLease,
    ExecutorLeaseRegistry,
    PositionGroup,
    PositionGroupStatus,
    ThesisLineage,
    TradeHorizon,
)
from option_kernel.core.pricing import PricingInputs, PricingResult, black_scholes_price
from option_kernel.core.risk import AccountRiskConfig, AccountRiskGate
from option_kernel.core.stress import (
    STANDARD_STRESS_SCENARIOS,
    ScenarioOutcome,
    ScenarioShock,
    ScenarioStressEngine,
    StressEvaluationReport,
    UnderlyingMarketState,
)
from option_kernel.core.types import (
    AccountSnapshot,
    Greeks,
    InFlightOrder,
    IntentPurpose,
    LegSide,
    Measured,
    OptionContract,
    OptionLeg,
    OptionRight,
    OrderIntent,
    Position,
    Quote,
    TriState,
)
from option_kernel.runtime.pipeline import DecisionPipeline, PipelineResult
from option_kernel.runtime.replay import (
    ReplayFrame,
    ReplayFrameOutcome,
    ReplayHarness,
    ReplayReport,
)

__all__ = [
    "STANDARD_STRESS_SCENARIOS",
    "AccountRiskConfig",
    "AccountRiskGate",
    "AccountSnapshot",
    "AssignmentMonitorConfig",
    "AssignmentMonitorReport",
    "AssignmentRiskReason",
    "CoverageState",
    "DecisionPipeline",
    "DividendCalendarEntry",
    "EarlyAssignmentMonitor",
    "ExecutionSafetyConfig",
    "ExecutionSafetyGate",
    "ExecutorLease",
    "ExecutorLeaseRegistry",
    "GateClass",
    "GateEngine",
    "GateOutcome",
    "GateVerdict",
    "Greeks",
    "InFlightOrder",
    "IntentPurpose",
    "LegSide",
    "Measured",
    "OptionContract",
    "OptionLeg",
    "OptionRight",
    "OrderIntent",
    "PipelineResult",
    "Position",
    "PositionAssignmentAssessment",
    "PositionGroup",
    "PositionGroupStatus",
    "PricingInputs",
    "PricingResult",
    "Quote",
    "ReplayFrame",
    "ReplayFrameOutcome",
    "ReplayHarness",
    "ReplayReport",
    "ScenarioOutcome",
    "ScenarioShock",
    "ScenarioStressEngine",
    "StressEvaluationReport",
    "ThesisLineage",
    "TradeHorizon",
    "TriState",
    "UnderlyingMarketState",
    "black_scholes_price",
]

__version__ = "0.2.0"
