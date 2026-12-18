"""Formal Gate Taxonomy (A-G) and structural blocking enforcement engine."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class GateClass(StrEnum):
    """Seven-class governance taxonomy for checks on trading decisions and orders.

    Fail-closed synchronous blocking is permitted ONLY for:
    - Class A (Account Risk)
    - Class B (Execution Safety)
    - Class C (Broker Compliance) when the broker does not enforce the rule itself.

    Classes D, E, F, and G must NEVER synchronously kill an order.
    """

    A = "A_ACCOUNT_RISK"
    B = "B_EXECUTION_SAFETY"
    C = "C_BROKER_COMPLIANCE"
    D = "D_DATA_QUALITY"
    E = "E_STRATEGY_JUDGMENT"
    F = "F_STATISTICAL_PROMOTION"
    G = "G_AUDIT_METADATA"


class GateOutcome(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    UNKNOWN_DEGRADED = "UNKNOWN_DEGRADED"
    BLOCK = "BLOCK"


class GateVerdict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    gate_name: str
    gate_class: GateClass
    outcome: GateOutcome
    reason: str
    broker_enforced: bool = False
    contract_violation: bool = False

    @property
    def may_synchronously_block(self) -> bool:
        if self.gate_class in {GateClass.A, GateClass.B}:
            return True
        return self.gate_class == GateClass.C and not self.broker_enforced


class GateEvaluationSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    approved: bool
    verdicts: tuple[GateVerdict, ...]
    blocking_reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    contract_violations: tuple[str, ...]


class GateEngine:
    """Evaluates verdicts while structurally preventing non-blocking classes from killing orders."""

    def evaluate(self, verdicts: Sequence[GateVerdict]) -> GateEvaluationSummary:
        normalized: list[GateVerdict] = []
        blocking_reasons: list[str] = []
        warnings: list[str] = []
        contract_violations: list[str] = []

        for verdict in verdicts:
            if verdict.outcome == GateOutcome.BLOCK:
                if verdict.may_synchronously_block:
                    normalized.append(verdict)
                    blocking_reasons.append(
                        f"[{verdict.gate_class.value}] {verdict.gate_name}: {verdict.reason}"
                    )
                else:
                    violation_note = (
                        f"Gate '{verdict.gate_name}' ({verdict.gate_class.value}) attempted a "
                        "synchronous BLOCK and was structurally downgraded to WARN: "
                        f"{verdict.reason}"
                    )
                    downgraded = verdict.model_copy(
                        update={
                            "outcome": GateOutcome.WARN,
                            "contract_violation": True,
                            "reason": violation_note,
                        }
                    )
                    normalized.append(downgraded)
                    warnings.append(violation_note)
                    contract_violations.append(violation_note)
            elif verdict.outcome in {GateOutcome.WARN, GateOutcome.UNKNOWN_DEGRADED}:
                normalized.append(verdict)
                warnings.append(
                    f"[{verdict.gate_class.value}] {verdict.gate_name}: {verdict.reason}"
                )
            else:
                normalized.append(verdict)

        return GateEvaluationSummary(
            approved=len(blocking_reasons) == 0,
            verdicts=tuple(normalized),
            blocking_reasons=tuple(blocking_reasons),
            warnings=tuple(warnings),
            contract_violations=tuple(contract_violations),
        )
