# 02 — Gate Taxonomy (A–G) & 4-Stage Pipeline

## 1. Why a Formal Gate Taxonomy Is Mandatory

Without an explicit gate taxonomy, every incident adds another synchronous `if not ...: reject()` check anywhere in the stack. Within months, an order must survive 100+ ad-hoc guards—including telemetry formatters, citation checkers, and optional analytics—turning minor logging hiccups into silent trading outages or blocked exits.

In `option-kernel`, **every check must declare one of seven classes (A–G)**. The `GateEngine` enforces blocking authority structurally in code:

| Class | Name | Scope | Synchronous Block Allowed? | Behavior When Triggered |
|---|---|---|---|---|
| **A** | `ACCOUNT_RISK` | Account-wide loss budget, concentration, Greeks caps, kill switch, entry cutoff | **Yes** (hard block, non-retryable) | Blocks risk-increasing intents; respects reduce-only exit immunity |
| **B** | `EXECUTION_SAFETY` | Submit-time quote freshness, leg/qty integrity, duplicate idempotency key, naked-leg protection | **Yes** (hard block) | Prevents corrupt, stale, duplicate, or protection-stripping submits |
| **C** | `BROKER_COMPLIANCE` | PDT, option level, broker contract limits | **Only if `broker_enforced=False`** | Avoids duplicating checks the broker already enforces authoritatively |
| **D** | `DATA_QUALITY` | Unreported OI, missing IV/Greeks, calendar gap | **Never directly** | Marks field `unknown` and records degradation; Class A decides whether entry remains provably safe |
| **E** | `STRATEGY_JUDGMENT` | Playbook selection, edge threshold, LLM preference | **Never as a platform gate** | Belongs in `StrategySelect` and shadow ledger scoring |
| **F** | `STATISTICAL_PROMOTION` | Sample size, PSR, automation tier scaling | **Never single-trade block** | Controls position sizing / promotion tier only |
| **G** | `AUDIT_METADATA` | Receipts, lineage tags, trace IDs, LLM citation formatting | **Never** | Emits async warning/audit event; **cannot reject an order** |

### Structural Enforcement in `GateEngine`

If a check declared as Class D, E, F, or G returns a `BLOCK` verdict, `GateEngine` refuses to let it synchronously kill the order: it records a **contract violation audit event** and downgrades the verdict to `WARN` (and tests assert zero contract violations). Fail-closed blocking is reserved strictly for **Class A, Class B, and broker-unenforced Class C**.

---

## 2. The 4-Stage Deterministic Pipeline

All scattered checks across data fetch, playbooks, allocators, risk guards, and dispatch collapse into **exactly four ordered stages**:

```text
Stage 1: DataReady           (Class D)  -> Inspect freshness & completeness; mark missing as `unknown`
Stage 2: StrategySelect      (Class E)  -> Choose/rank candidate intent or explicit `NO_TRADE`
Stage 3: AccountRiskGate     (Class A)  -> Enforce account-wide budget, in-flight & unknown-risk rules
Stage 4: ExecutionSafetyGate (Class B)  -> Enforce quote freshness, leg integrity, idempotency, split-leg safety
```

`GateClass.stage` assigns each check its `GateStage`. Class F belongs to `StrategySelect` for sizing or promotion. Class C belongs to `ExecutionSafetyGate` and depends on broker enforcement. Class G has no synchronous stage. `GateClass.may_synchronously_block(broker_enforced=...)` is the common authority for registry checks and `GateVerdict`.

### Design Invariants Between Stages

1. **No cross-stage patch leaks:** Stage 2 (`StrategySelect`) owns strategy selection and preferences. Downstream gates (Stages 3 and 4) never contain strategy-specific relaxation hacks.
2. **Same facts, reproducible audit:** Every stage receives immutable snapshot inputs (`AccountSnapshot`, `Quote` map, explicit `now` timestamp) and returns structured `GateVerdict` records—making historical replay byte-for-byte deterministic.
3. **Separate "active wait", "unable to judge", and "blocked":**
   - `NO_TRADE` (Stage 2) = active choice to wait.
   - `UNKNOWN_DEGRADED` (Stage 1 -> Stage 3) = insufficient trustworthy data to prove safety.
   - `BLOCKED` (Stage 3 or 4) = explicit Class A/B/C invariant prevented execution.
4. **Incident fix order:** When debugging a production failure, fix the upstream bug/data first -> add Class D degradation second -> add a new gate only as a last resort with an explicit `GateClass` and invariant test.
