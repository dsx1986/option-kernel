# 05 — Roadmap & Module Boundaries

## 1. Three-Layer Package Structure

```text
option-kernel/
├── pyproject.toml                   # Single source of truth (build, ruff, pyright strict, pytest)
├── AGENTS.md                        # <= 100-line agent contract
├── docs/architecture/               # Concise current-state architecture docs (00–05)
├── examples/
│   └── minimal_paper_flow.py        # Zero-Docker end-to-end paper evaluation demo
├── src/option_kernel/
│   ├── core/                        # Pure Python + Pydantic v2 ONLY (zero broker/LLM/DB deps)
│   │   ├── types.py                 # Contracts, Legs, Positions, Quotes, Measured[T], AccountSnapshot
│   │   ├── gates.py                 # GateClass (A–G), GateVerdict, GateEngine structural enforcer
│   │   ├── risk.py                  # AccountRiskGate (Class A) + reduce-only exit immunity
│   │   ├── execution.py             # ExecutionSafetyGate (Class B): freshness, integrity, idempotency
│   │   └── lifecycle.py             # ThesisLineage, PositionGroup intact/broken classifier, Leases
│   ├── agent/                       # Model-agnostic strict-schema LLM contracts
│   │   └── contracts.py             # AgentContextPacket, AgentDecisionPacket, strict StrEnums
│   └── runtime/                     # Thin orchestration & paper sandbox
│       └── pipeline.py              # 4-stage DecisionPipeline (DataReady -> Strategy -> Risk -> Exec)
└── tests/                           # Fast (<2s) invariant test suite
```

### Dependency Direction (Strictly Acyclic)

```text
option_kernel.runtime  -->  option_kernel.agent  -->  option_kernel.core  -->  pydantic
```

`option_kernel.core` must **never** import HTTP clients, broker SDKs, LLM SDKs, databases, or environment variables (`os.getenv`).

---

## 2. Hard Anti-Bloat Rules

To keep `option-kernel` permanently maintainable:

1. **Zero mandatory Docker stack for local dev & tests.** Any future Postgres or broker adapter is an optional extra (`pip install option-kernel[postgres]`, `[ibkr]`, `[alpaca]`), never required to import or test `core`.
2. **Single quality config.** `pyproject.toml` is the sole authority for `ruff`, `pyright`, and `pytest`. No duplicate file whitelists or AST fingerprint registries.
3. **Subtract before adding.** No "preference overlay" or bypass layers; changes update the authoritative stage directly.
4. **Fast feedback loop.** Full local lint + strict typecheck + unit test suite must complete in **under 10 seconds**.

---

## 3. Milestone Roadmap

### v0.1 — Deterministic Safety Kernel & Typed Contracts (Released)
- Core immutable domain types and `Measured[T]` three-valued truth semantics.
- Formal Gate Taxonomy (A–G) runtime engine with structural non-blocking enforcement for D/E/F/G.
- Account-wide `AccountRiskGate` (Class A) with in-flight exposure accounting and reduce-only exit immunity.
- `ExecutionSafetyGate` (Class B) with quote freshness, leg integrity, broken-leg protection, and idempotency deduplication.
- `PositionGroup` intact vs. broken-leg classifier, `ThesisLineage`, and `ExecutorLeaseRegistry`.
- Strict-schema `AgentContextPacket` / `AgentDecisionPacket` contracts and 4-stage `DecisionPipeline`.

### v0.2 — Scenario Stress, Assignment Risk & Replay Harness (Released)
- Zero-dependency pure-Python Black-Scholes-Merton pricing & analytical Greeks (`core/pricing.py`).
- Multi-underlying correlated spot / IV / time shock stress matrix (`core/stress.py`) integrated into `AccountRiskGate`.
- Dividend & expiration early-assignment monitor (`core/assignment.py`) with explicit `CHECKED_CLEAR` vs. `UNCHECKED` vs. `RISK_DETECTED` coverage semantics.
- Deterministic snapshot replay harness (`runtime/replay.py`) for regression testing.

### v0.3 — Broker Adapter Protocol & Reconciliation Engine (Released)
- Late-fill, cancel-race, duplicate-fill, and missing-price `ReconciliationEngine` (`core/reconciliation.py`) with broker position drift detection.
- Minimal `BrokerAdapter` protocol, zero-Docker `InMemoryPaperBroker`, and `ExecutionController` (`runtime/broker.py`) enforcing single-executor leases + idempotent submission.

### v0.4 — Shadow Ledger & Structured Outputs Advisor (Current)
- Asynchronous Class E/F `ShadowLedger` (`runtime/shadow_ledger.py`) scoring net-of-cost strategy decisions against no-trade and naive directional baselines, emitting Class F promotion verdicts that never synchronously block single orders.
- Model-agnostic `OpenAIStructuredAdvisor` (`agent/openai_adapter.py`) with strict JSON Schema generation, deterministic `DecisionProvenance`, and fail-safe `NO_TRADE` degradation on provider failures.
