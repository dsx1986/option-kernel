"""Zero-dependency OpenAI Structured Outputs advisor adapter and strict JSON Schema builder.

Enforces the deterministic-kernel <-> LLM boundary:
- Strict JSON Schema with closed enums (`additionalProperties: false`).
- Deterministic `DecisionProvenance` attached by the runtime, never parsed from LLM text.
- Fail-safe degradation to `DecisionAction.NO_TRADE` (`unable_to_judge`) on any provider failure.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from option_kernel.agent.contracts import (
    AgentContextPacket,
    AgentDecisionPacket,
    ConfidenceTier,
    DecisionAction,
    DecisionProvenance,
)
from option_kernel.core.lifecycle import TradeHorizon

DEFAULT_SYSTEM_PROMPT = (
    "You are an options strategy advisor operating strictly inside option-kernel's deterministic "
    "safety boundary. Deterministic code owns all pricing, Greeks, risk caps, and order payloads. "
    "Evaluate the typed context packet and emit ONLY the strict AgentDecisionPacket JSON schema. "
    "Choose NO_TRADE whenever data quality is insufficient or edge is unclear."
)


class OpenAIResponsesTextFormat(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str = "json_schema"
    name: str = "agent_decision_packet"
    strict: bool = True
    json_schema_payload: str = Field(min_length=2)


class OpenAIResponsesPayload(BaseModel):
    """Typed OpenAI Responses API request payload ready for SDK or HTTP transport."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    instructions: str = Field(min_length=1)
    input_json: str = Field(min_length=2)
    text_format: OpenAIResponsesTextFormat


class AdvisorResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: AgentDecisionPacket
    provenance: DecisionProvenance
    degraded_to_no_trade: bool = False
    degradation_reason: str | None = None


@runtime_checkable
class StructuredOutputClient(Protocol):
    """Minimal transport protocol implemented by OpenAI SDK, httpx, or test doubles."""

    def generate_structured_json(self, payload: OpenAIResponsesPayload) -> str: ...


def agent_decision_json_schema() -> str:
    """Return strict JSON Schema string for `AgentDecisionPacket` (OpenAI Structured Outputs)."""
    import json

    raw = AgentDecisionPacket.model_json_schema()
    raw["additionalProperties"] = False
    # OpenAI strict mode requires every property to appear in `required`.
    raw["required"] = list(AgentDecisionPacket.model_fields.keys())
    return json.dumps(raw, sort_keys=True)


class OpenAIStructuredAdvisor:
    """Calls a structured-output client and guarantees typed output + deterministic provenance."""

    def __init__(
        self,
        *,
        client: StructuredOutputClient,
        model: str = "gpt-5-mini",
        prompt_version: str = "v1",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self._client = client
        self._model = model
        self._prompt_version = prompt_version
        self._system_prompt = system_prompt
        self._schema_json = agent_decision_json_schema()

    def build_payload(self, context: AgentContextPacket) -> OpenAIResponsesPayload:
        return OpenAIResponsesPayload(
            model=self._model,
            instructions=self._system_prompt,
            input_json=context.model_dump_json(),
            text_format=OpenAIResponsesTextFormat(json_schema_payload=self._schema_json),
        )

    def advise(self, *, context: AgentContextPacket, now: datetime) -> AdvisorResponse:
        provenance = DecisionProvenance(
            snapshot_id=context.snapshot_id,
            recorded_at=now,
            advisor_id=f"openai:{self._model}",
            prompt_version=self._prompt_version,
        )
        payload = self.build_payload(context)

        try:
            raw_json = self._client.generate_structured_json(payload)
        except Exception as exc:
            return self._fail_safe_no_trade(
                provenance=provenance,
                reason=f"provider_error:{type(exc).__name__}",
            )

        try:
            decision = AgentDecisionPacket.model_validate_json(raw_json)
        except ValidationError as exc:
            return self._fail_safe_no_trade(
                provenance=provenance,
                reason=f"schema_validation_failed:{exc.error_count()}_errors",
            )

        return AdvisorResponse(
            decision=decision,
            provenance=provenance,
            degraded_to_no_trade=False,
            degradation_reason=None,
        )

    @staticmethod
    def _fail_safe_no_trade(
        *,
        provenance: DecisionProvenance,
        reason: str,
    ) -> AdvisorResponse:
        fallback = AgentDecisionPacket(
            action=DecisionAction.NO_TRADE,
            selected_candidate_id=None,
            target_group_id=None,
            horizon=TradeHorizon.INTRADAY,
            confidence=ConfidenceTier.LOW,
            invalidation_condition="N/A — advisor degraded to NO_TRADE.",
            rationale=f"Unable to judge; degraded safely to NO_TRADE ({reason}).",
        )
        return AdvisorResponse(
            decision=fallback,
            provenance=provenance,
            degraded_to_no_trade=True,
            degradation_reason=reason,
        )
