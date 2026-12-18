"""option-kernel: Deterministic safety kernel and typed AI-agent runtime for options trading."""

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
from option_kernel.core.risk import AccountRiskConfig, AccountRiskGate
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

__all__ = [
    "AccountRiskConfig",
    "AccountRiskGate",
    "AccountSnapshot",
    "DecisionPipeline",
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
    "PositionGroup",
    "PositionGroupStatus",
    "Quote",
    "ThesisLineage",
    "TradeHorizon",
    "TriState",
]

__version__ = "0.1.0"
