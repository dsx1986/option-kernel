# 07 — Multi-Leg Structures, Assignment Cascade & Capital Allocation (v0.6–v0.7)

Even when every individual trade passes per-trade checks, an autonomous options account still blows up through three structural gaps:
1. Constructing a multi-leg spread whose legs contradict its stated thesis or lose all theoretical edge to synthetic bid-ask friction,
2. Ignoring what happens to buying power and paired long legs if a short option gets assigned overnight,
3. Allocating scarce account risk budget in arrival-order fashion across correlated candidates.

---

## 1. Canonical Multi-Leg Structure Factory & Planned-Horizon Valuation (`core/structures.py`)

`option-kernel` models multi-leg structures as first-class validated objects rather than bags of untyped legs:

- **Supported Canonical Families (`StructureFamily`):**
  - `BULL_CALL_DEBIT`, `BEAR_PUT_DEBIT`, `BULL_PUT_CREDIT`, `BEAR_CALL_CREDIT`
  - `IRON_CONDOR`, `IRON_BUTTERFLY`
  - `CALENDAR_SPREAD`, `PROTECTIVE_COLLAR`
- **Structural Family Invariants (checked at construction):**
  - Verifies exact leg count, option right, strike ordering, expiration alignment, and matched contract ratios (eliminating bugs where a "bearish spread" accidentally buys calls or inverts wing strikes).
  - Deterministically computes exact `max_profit`, `max_loss`, `breakevens`, and `collateral_required`.
- **Synthetic Combo Friction Accounting:**
  - Separates theoretical mid from conservative natural combo bid/ask (`synthetic_natural_debit`, `synthetic_mid`, `combo_spread_width`, `friction_to_max_profit_ratio`), preventing strategies that look profitable only at mid-price.
- **Planned-Horizon Valuation Matrix (Not Just Expiry Payoff):**
  - A multi-day spread rarely stays open until expiration. `evaluate_horizon_pnl_grid(...)` re-prices every leg at the **planned exit timestamp (`planned_exit_dte`)** across a `(spot_shock, iv_shock)` grid using BSM/CRR, answering *"what is this spread actually worth if the stock moves as expected—or stalls—before my exit window?"*

---

## 2. Post-Assignment Buying-Power Cascade Simulator (`core/cascade.py`)

A defined-risk spread only has bounded payoff while both legs stay intact. If a short American option is assigned early or pinned at expiration:
- A short put delivers `100 * qty` shares and drains `strike * 100 * qty` cash/buying power.
- A short call creates a short-stock obligation (or calls away inventory) and may leave the paired long call unexercised/naked if not handled together.

`evaluate_assignment_cascade(...)` simulates each short option within a configurable DTE threshold and computes:
- `cash_delta`, `buying_power_after`, `post_cascade_bp_ratio = bp_after / net_liquidation`,
- `paired_long_leg_left_naked: bool`,
- Severity tier (`OK`, `WARN`, `CRITICAL`) driving Class A entry blocks or urgent exit escalation.

---

## 3. Daily/Drawdown Loss Latch & Order-Invariant Capital Allocator (`core/allocator.py`)

### Daily & High-Water-Mark Loss Latch (`DailyLossLatch`)
- Tracks realized + unrealized intraday loss and multi-day high-water-mark drawdown.
- Once triggered, transitions the account to `REDUCE_ONLY` (blocking all `OPEN_RISK`/`INCREASE_RISK` while **preserving Reduce-Only Exit Immunity**).
- **Anti-gamification invariant:** Rolling a losing contract or switching strategy names never resets cumulative drawdown history.

### Order-Invariant Central Capital Allocator (`CapitalAllocator`)
When multiple candidates compete for finite account risk headroom:
1. **Reserve exit & mandatory obligation headroom first** before allocating any budget to new risk.
2. **Apply correlation / shared-underlying penalty** so a 3rd correlated directional spread pays an explicit crowding discount relative to an orthogonal opportunity.
3. **Guarantee arrival-order invariance:** Permuting candidate submission order or candidate IDs must produce identical winning allocations (tie-breaking is explicit and deterministic on economic score, never arbitrary queue order).
4. **Keep cash as a first-class competitor:** If no candidate clears its friction-adjusted and correlation-penalized hurdle, allocating `0` (holding cash) is an explicit optimal outcome.
