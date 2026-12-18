# 04 — Deterministic Kernel × LLM Boundary

## 1. The Core Boundary Rule

LLMs are strong at synthesizing news, regime context, and structured trade trade-offs—and terrible at arithmetic, strict syntax parroting, and real-time risk accounting.

`option-kernel` enforces a hard architectural boundary:

| Owned by Deterministic Python (`core` / `runtime`) | Owned by Typed LLM / Strategy Advisor (`agent`) |
|---|---|
| Option pricing, Greeks aggregation, defined-risk & stress math | Regime & catalyst synthesis from compact typed context |
| Account-wide risk limits, position sizing, buying power & assignment checks | Structured trade intent choice (`OPEN_SPREAD`, `HOLD`, `TRIM`, `EXIT`, `NO_TRADE`) |
| Exact contract selection verification, leg signs, limit-price bounds | Strict-enum horizon & thesis rationale (`TradeHorizon`, `DecisionAction`) |
| Idempotency keys, broker order payloads, reconciliation & leases | Structured invalidation conditions & confidence tier |
| Audit provenance, evidence IDs, and telemetry attachment | **Never** responsible for parroting internal field paths or citation IDs |

---

## 2. Eliminating Fragile Text-Guard Failures

Production AI trading logs repeatedly show valid decisions killed by brittle post-hoc string validators:
- An LLM writes `"intraday_only (1DTE)"` instead of `"intraday"` → string parser crashes and kills the order.
- An LLM omits or slightly reformats a synthetic tool citation ID → governance guard rejects the trade or blocks a profit-taking exit.

`option-kernel.agent` prevents this entire class of failure by design:

1. **Strict Pydantic v2 Enums & `extra="forbid"` schemas:** Every control field (`action`, `horizon`, `confidence`, `strategy_family`) is a closed `StrEnum` compatible with OpenAI Structured Outputs / JSON Schema strict mode. Free-form text is restricted strictly to human-readable `rationale` fields that downstream execution code **never parses**.
2. **Compact typed input packets (`AgentContextPacket`):** The kernel feeds the agent a minimal, pre-computed typed summary (current positions with thesis lineage, candidate summaries with explicit `Measured` data quality flags, and remaining account risk headroom)—never raw 50 KB chain dumps.
3. **Deterministic provenance attachment:** The runtime—not the LLM—attaches `snapshot_id`, `model_id`, `prompt_version`, and `input_digest` as Class G audit metadata. Missing or malformed metadata raises an async alert and **never blocks an order**.

---

## 3. Graceful Degradation When LLM Is Unavailable

If an LLM provider times out, hits rate limits, or returns an invalid schema:
- **New entries (`OPEN_RISK`):** Fail safe to `NO_TRADE` (logged as `unable_to_judge`, clearly distinct from an active bearish/bullish pass).
- **Existing positions (`CLOSE_RISK` / `REDUCE_RISK`):** Deterministic lifecycle rules (hard stop-loss, expiration cutoff, broken-leg protection, EOD flatten) continue operating with **zero dependency on the LLM**.
