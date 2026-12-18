# 08 — Execution Microstructure & Full Position Lifecycle (v0.8–v0.9)

## 1. Execution Microstructure & Liquidity Envelope (`core/microstructure.py` — v0.8)

### Spread-State Classification Without False Regime Inference
A classic production trap is inferring *"liquidity just collapsed"* on the very first quote snapshot with no prior baseline. `option-kernel` separates:
- **Absolute state (`SpreadState`):** `TIGHT`, `NORMAL`, `WIDE`, `EXTREME`, `ONE_SIDED`, `CROSSED_OR_LOCKED`, `STALE`.
- **Change-vs-baseline (`LiquidityRegimeDelta`):** `IMPROVED`, `STABLE`, `DETERIORATED`, `NO_PRIOR_BASELINE` — never fabricating a regime shock when no baseline exists.

`classify_spread_bps` returns both raw and effective tiers using the caller's precision and thresholds. A downgrade requires the spread to fall strictly below the prior tier's release boundary. The quote adapter handles quality states and decimal rounding before selecting a tier.

### Liquidity Envelope & External-Deadline Backward Scheduling
- **Liquidity Envelope:** Caps executable contract quantity based on displayed bid/ask size, relative spread width, and observed open interest (degrading cleanly when OI is `Measured.unknown`).
- **Backward Deadline Scheduler (`ExecutionDeadlineScheduler`):** Given a hard external deadline (e.g., EOD close cutoff or intent expiration), schedules initial limit posting and re-price rungs **backward from the deadline** so multi-step ladders never expire after step 1.
- **CFA Implementation Shortfall & Fill Markout Attribution:** Decomposes total execution cost into decision-to-arrival delay, realized spread/slippage, post-fill directional markout (separating adverse selection from broad market drift), and unfilled opportunity cost.

---

## 2. Full Position Lifecycle, Triple-Barrier & Forced-Exit Arbiter (`core/lifecycle_policy.py` — v0.9)

### Whole-Structure Conservative Valuation vs. Residual-Leg Fallback
- When `PositionGroupStatus == INTACT`: mark-to-market liquidation value uses **conservative natural exit prices** (sell long at bid, buy back short at ask) across the entire group—eliminating contradictory single-leg stop-loss vs. take-profit alerts on the same spread.
- When `PositionGroupStatus == BROKEN_LEG`: immediately falls back to residual-leg risk accounting and escalates to protective repair or flatten.

### Triple-Barrier & DTE-Bucket Lifecycle Policy
- Evaluates `profit_target`, `stop_loss`, and `time_stop` simultaneously.
- **Immutable Age Clock:** Holding duration is measured strictly from `ThesisLineage.opened_at` and contract expiration DTE—**never reset by review cycle frequency or heartbeats**.
- **Honest Roll Accounting:** Rolling a position explicitly realizes and records P&L on the closing group and evaluates the new expiration net of round-trip transaction cost.

### Advisory exits and assignment previews

`arbitrate_exit_policy` keeps the triggered votes in caller-defined template order. It selects by severity, then exit action, then template order. It does not acquire an execution lease.

`core.cascade.assignment_delivery` shares signed delivery math across two distinct views. An explicit `short_stock_margin_rate=None` requests a cash-flow preview. The account simulation supplies a positive margin rate and charges uncovered call shares after applying available stock. `classify_cascade_severity` compares the caller's ratio to strict floors and accepts an independent isolated-long warning. `worst_cascade_severity` preserves the maximum breach across legs.

### Single-Executor Forced-Exit Priority Arbiter
Multiple monitors (expiration watchdog, assignment cascade, broken-leg detector, hard stop-loss, thesis invalidation, take-profit) emit typed `ExitSignal`s independently, while a single deterministic `ExitArbiter` ranks triggered actions by EXIT before REDUCE. For the same action the priority order is
1. `BROKEN_LEG_UNCOVERED_SHORT`
2. `EXPIRATION_PIN_OR_ASSIGNMENT_CASCADE`
3. `ACCOUNT_HARD_DRAWDOWN_FLATTEN`
4. `POSITION_HARD_STOP_LOSS`
5. `THESIS_INVALIDATED_OR_TIME_STOP`
6. `PROFIT_TARGET_OR_TRAILING_STOP`

Only the winning action acquires the `ExecutorLeaseRegistry` lease and dispatches through `ExecutionController`.
