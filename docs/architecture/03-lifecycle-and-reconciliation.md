# 03 — Lifecycle, Multi-Leg Truth & Reconciliation

## 1. Three Distinct Questions About Any Position

A common source of catastrophic options bugs is conflating three separate facts:

1. **Is the position in the broker account?** (Exposure truth — always included in account risk.)
2. **Does this strategy own authority to manage it?** (Management authority — unowned positions must be counted in risk, but never auto-liquidated as if owned.)
3. **Are all obligations resolved?** (Settlement truth — an option disappearing from a snapshot is not proof that assignment, cash settlement, or late fills are finished.)

---

## 2. Intact Spreads vs. Broken / Residual Legs

Multi-leg options strategies must be valued and risked according to their **actual live legs**, not their original strategy name:

- **Intact Multi-Leg Group (`PositionGroupStatus.INTACT`):** All expected legs are present with matched contract ratios (e.g., `+5` 600C and `-5` 605C). Stop-loss, take-profit, and mark-to-market valuation operate on the **combined group net value**, never firing contradictory alerts per individual leg.
- **Imbalanced / Broken Group (`PositionGroupStatus.BROKEN_LEG`):** Partial fills, manual intervention, early assignment, or a failed multi-leg cancel leave unequal leg ratios or a naked short leg. The kernel immediately reclassifies the group from defined-risk spread to **residual exposure** and prevents any action that would remove remaining protection.

```mermaid
stateDiagram-v2
    [*] --> INTACT : All expected legs matched
    INTACT --> BROKEN_LEG : Ratio mismatch / missing protective leg
    INTACT --> CLOSING : Reduce-only exit submitted
    BROKEN_LEG --> CLOSING : Risk-reducing repair or flatten
    CLOSING --> CLOSED : Broker confirms 0 qty & no pending fills
    CLOSING --> BROKEN_LEG : Partial fill / late fill leaves residual
```

---

## 3. Late Fills & In-Flight Order Accounting

In real options markets (especially multi-leg combos and cancel/replace races), **execution confirmations can arrive after a timeout or cancel acknowledgment**:

- A timeout or cancel request is **never** permission to blindly re-submit an order.
- `AccountSnapshot.in_flight_orders` remains part of account exposure until the broker returns a terminal state (`FILLED`, `CANCELED`, `REJECTED`, `EXPIRED`) reconciled against actual fill quantities.
- Duplicate submission is blocked deterministically via idempotency keys in `ExecutionSafetyGate` (Class B).

---

## 4. Thesis Lineage

Every `PositionGroup` carries an immutable `ThesisLineage`:

- `thesis_id`: Stable identifier preserved across open, hold, trim, and close.
- `opened_at`: Original entry timestamp (never reset by review frequency or heartbeats).
- `planned_horizon`: Strict enum (`INTRADAY`, `MULTI_DAY`, `SWING`).
- `invalidation_summary`: Concise condition under which the original trade thesis is falsified.

If a position is rolled to a new expiration, the old group's realized PnL is closed and recorded honestly—never disguised by carrying loss forward under a renamed thesis.

---

## 5. Single Active Executor Per Risk

Independent monitors (fast stop-loss watcher, expiration watchdog, EOD flatten job, portfolio review cycle) may all **detect** risk independently, but **only one active executor may hold an execution lease for a given `PositionGroup` (or account-wide flatten scope) at any moment**.

`ExecutorLeaseRegistry` enforces non-overlapping leases with explicit expiration (`expires_at`), preventing race conditions where a fast monitor and a slow review cycle simultaneously emit conflicting exit orders for the same legs.

## 6. Contract identity and signed inventory

`core.symbols.compact_occ_symbol` recognizes compact, root-padded and `O:`-prefixed identifiers. Syntax recognition is separate from calendar and strike validation in `runtime.adapters.occ.parse_occ_option_symbol`. The Class B uniqueness check uses `duplicate_leg_symbols` before submission, so an alias cannot stand in for a second contract. `combo_contract_set` is for matching inventory only. An order comparison must also retain leg counts, sides, ratios, open/close intents and signed prices.

`ReconciliationEngine.reconcile_positions` compares complete inventories by summing signed lots on each canonical symbol. `position_drift_kind` also supports an explicit absolute tolerance for floating-point projections. Exact comparison is the default. A missing row in a complete snapshot differs from an explicit zero. Callers must withhold incomplete snapshots and reject unreadable quantities before asserting absence. No reconciliation helper has broker write authority.
