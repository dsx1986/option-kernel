# 01 — Survive → Consistent → Profit

When trading objectives conflict, `option-kernel` resolves them in strict lexicographic order:

```text
1. SURVIVE    (Account solvency, real exposure, exit/assignment obligations)
2. CONSISTENT (Thesis lineage, coherent open/hold/adjust/exit across restarts)
3. PROFIT     (Net-of-cost incremental edge vs. no-trade and simple baselines)
```

Never weaken **Survive** to improve fill rate, strategy count, or passing tests.

---

## 1. Survive: Account-Wide Truth Before Per-Trade Math

Evaluating a candidate option trade in isolation is structurally broken for two reasons:
- **Shared factor concentration:** Three "small" put debit spreads across SPY, IWM, and NVDA may represent one oversized directional bet on the same market move.
- **Hidden obligations:** A defined-risk vertical spread only has bounded payoff while both legs remain intact and matched. Partial fills, broken legs, early assignment on American short legs, or expiration pin risk can leave the account holding underlying stock, cash obligations, or unhedged tail risk.

### Mandatory Inputs to Account Risk Evaluation

Every `AccountRiskGate` evaluation inspects **all four** risk sources simultaneously:

1. **Open positions** (actual broker legs, underlying stock, and cash).
2. **In-flight orders** (working entries and pending cancels that may still receive late fills).
3. **Candidate intent** (exact legs, multiplier, defined/stress loss, and expiration horizon).
4. **Delivery & assignment obligations** (short American options near expiration or ex-dividend, cash/margin required if assigned).

---

## 2. Three-Valued Truth: `pass / fail / unknown`

A single silent coercion (`greeks = position.greeks or 0.0`) can erase an entire portfolio's real delta/gamma exposure during sizing.

In `option-kernel`, any empirical market or risk measurement uses `Measured[T]`:

- `Measured.known(value)` — observed and timestamped value.
- `Measured.unknown(reason)` — missing, stale, or not queried (explicitly distinguishes *"checked and zero"* from *"never checked"* or *"feed dropped"*).

### Rules Under `unknown`

- **Risk-increasing entries (`OPEN_RISK`, `INCREASE_RISK`):** If required risk telemetry (e.g., portfolio Greeks or candidate defined risk) is `unknown` and no conservative upper bound can be proven within budget, Class A **fails closed** and blocks the entry.
- **Verified risk-reducing exits (`CLOSE_RISK`, `REDUCE_RISK`):** Missing reference quotes or stale analytics **never** erase an expiration or stop-loss obligation. Reduce-only actions bypass entry risk caps and cooldowns and proceed under execution safety controls.

---

## 3. Reduce-Only Exit Immunity

One of the costliest failure modes in real options systems is blocking an urgent exit because an entry-oriented check fails (for example: account risk cap already breached, entry cutoff passed, LLM timed out, or entry-only valuation inputs missing).

`option-kernel` encodes **Reduce-Only Exit Immunity** directly in the kernel:

- Every `OrderIntent` declares its `IntentPurpose`:
  - `OPEN_RISK` — opens a new exposure.
  - `INCREASE_RISK` — adds size or risk to an existing exposure.
  - `REDUCE_RISK` — reduces existing exposure while preserving protective structure.
  - `CLOSE_RISK` — fully closes an existing position or group.
- **Critical safety symmetry:** Labeling an order `CLOSE_RISK` does not blindly skip checks—the kernel verifies that the legs actually reduce an existing open position and **do not strip a protective long leg while leaving a short leg naked**.

---

## 4. Consistent & Profit (Non-Blocking Core Discipline)

- **Consistent:** Every position group carries an immutable `thesis_id` (original rationale, invalidation triggers, and planned horizon). Holding, trimming, rolling, or exiting compares the *current* market price and remaining risk against the *original* thesis—never resetting loss history via a roll.
- **Profit:** Fill rate, number of strategies, and single-day PnL are diagnostics, not proof of edge. Strategy profitability is evaluated net of bid-ask spread, slippage, and fees against a no-trade baseline in an asynchronous shadow ledger—never inside synchronous order gates.
