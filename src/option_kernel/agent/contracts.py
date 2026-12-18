"""Strict Pydantic v2 schemas for the deterministic-kernel <-> LLM boundary.

All control fields use closed StrEnums with `extra="forbid"`. Free-form text is restricted to
human-readable rationale fields that downstream execution code never parses.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.lifecycle import PositionGroupStatus, TradeHorizon
from option_kernel.core.types import TriState


class DecisionAction(StrEnum):
    OPEN_SPREAD = "OPEN_SPREAD"
    HOLD = "HOLD"
    REDUCE = "REDUCE"
    CLOSE = "CLOSE"
    NO_TRADE = "NO_TRADE"


class ConfidenceTier(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class CandidateSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str = Field(min_length=1)
    underlying: str = Field(min_length=1)
    structure_name: str = Field(min_length=1)
    dte: int = Field(ge=0)
    defined_max_loss: Decimal = Field(ge=Decimal("0"))
    estimated_reward: Decimal = Field(ge=Decimal("0"))
    data_quality: TriState


class PositionSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    group_id: str = Field(min_length=1)
    thesis_id: str = Field(min_length=1)
    underlying: str = Field(min_length=1)
    status: PositionGroupStatus
    unrealized_pnl: Decimal
    dte_remaining: int = Field(ge=0)


class AgentContextPacket(BaseModel):
    """Compact typed input packet supplied to an AI advisor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_id: str = Field(min_length=1)
    as_of: datetime
    remaining_account_risk_budget: Decimal
    portfolio_greeks_state: TriState
    open_positions: tuple[PositionSummary, ...] = ()
    candidates: tuple[CandidateSummary, ...] = ()


class AgentDecisionPacket(BaseModel):
    """Strict structured output emitted by an AI advisor (JSON Schema strict compatible)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: DecisionAction
    selected_candidate_id: str | None = None
    target_group_id: str | None = None
    horizon: TradeHorizon
    confidence: ConfidenceTier
    invalidation_condition: str = Field(min_length=1, max_length=280)
    rationale: str = Field(min_length=1, max_length=600)


class DecisionProvenance(BaseModel):
    """Class G audit metadata attached deterministically by the runtime, never by the LLM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_id: str = Field(min_length=1)
    recorded_at: datetime
    advisor_id: str = Field(min_length=1)
    prompt_version: str = Field(default="deterministic")
