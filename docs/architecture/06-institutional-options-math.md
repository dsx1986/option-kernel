# 06 — Institutional Options Math & Volatility Dynamics (v0.5)

Most open-source Python options tools stop at European Black-Scholes and a `float | None` IV solver. Real US equity options trading fails quickly under those simplifications: US equity contracts are American-style with discrete dividends, vendor quotes regularly violate European no-arbitrage bounds at the close, raw per-contract Greeks cannot be summed across SPY/IWM/NVDA, and overnight gaps dominate intraday realized variance.

`option-kernel` v0.5 provides a **zero-dependency pure-Python (`math` + `pydantic`) institutional math layer** inside `option_kernel.core`:

---

## 1. Typed Implied-Volatility Inversion (`core/iv_solver.py`)

Returning `float | None` from an IV solver collapses completely different operational realities into one silent `None`:
- A deep-ITM call quoting below discounted intrinsic (an actionable vendor-quote / crossed-book defect),
- A contract with no two-sided quote (expected illiquidity),
- A solver hitting its maximum iteration ceiling (returning the last probe sigma as if it were observed market IV corrupts vol surfaces and Greeks downstream).

### `IvSolution` Contract

Every inversion returns an immutable `IvSolution` with explicit `IvSolveStatus`:
- `CONVERGED` — `value` is populated; `price_error` is `model_price - market_price`.
- `NON_POSITIVE_PRICE`, `INVALID_GEOMETRY`, `PRICE_BELOW_LOWER_BOUND`, `PRICE_ABOVE_UPPER_BOUND`, `MAX_ITERATIONS_EXHAUSTED` — **`value` is structurally guaranteed to be `None`**, and `bound_distance` records the signed distance outside the no-arbitrage bound for quote-incident diagnostics.

Solver algorithm: safeguarded hybrid Newton-Raphson + bisection inside `[1e-6, 5.0]` (retaining ceiling headroom for short-DTE high-vol names like VIX/meme options without cutting real quotes).

---

## 2. American Binomial Pricing With Discrete Dividends (`core/american.py`)

US equity and ETF options are American-style. Using European BSM systematically underprices deep-ITM American puts and pre-ex-dividend American calls.

- **Zero-dependency CRR Binomial Tree** supporting both continuous dividend yield `q` and **explicit discrete cash dividends (`DiscreteDividend(ex_date_years, cash_amount)`)** via escrowed/spot-adjusted lattice nodes.
- Outputs `AmericanPricingResult`:
  - `american_price`, `european_price`, and explicit `early_exercise_premium = american_price - european_price`,
  - `exercise_immediately: bool` (flags immediate early-exercise optimality at `t=0`),
  - First-order Greeks (`delta`, `gamma`, `theta`, `vega`) via central tree bumps.

---

## 3. Full Higher-Order Merton Greeks & Dollar-Greeks (`core/greeks.py`)

### Nine Higher-Order Analytical Greeks (Merton 1973 / Haug)
- **Cross & vol Greeks:** `vanna` ($\partial\Delta/\partial\sigma$), `volga`/`vomma` ($\partial\nu/\partial\sigma$), `veta` ($\partial\nu/\partial t$), `vera` ($\partial\rho/\partial\sigma$), `zomma` ($\partial\Gamma/\partial\sigma$), `ultima` ($\partial\text{volga}/\partial\sigma$).
- **Spot & time decay Greeks:** `charm` ($\partial\Delta/\partial t$), `speed` ($\partial\Gamma/\partial S$), `color` ($\partial\Gamma/\partial t$).

### Portfolio Dollar-Greeks Conventions
Summing raw share-deltas across a `$600` ETF and a `$140` stock is meaningless. `option-kernel` standardizes portfolio cash exposures:
- `cash_delta_dollars = delta * spot * multiplier * signed_qty`
- `beta_weighted_delta_dollars = cash_delta_dollars * beta_to_benchmark`
- `gamma_dollars_1pct = 0.5 * gamma * (0.01 * spot)^2 * multiplier * signed_qty` (USD P&L convexity for a 1% spot move)
- `theta_dollars_1d = theta_per_day * multiplier * signed_qty`
- `vega_dollars_1pct = vega_per_1pct * multiplier * signed_qty`

**Three-valued propagation:** If any active leg lacks valid Greeks or spot, portfolio aggregates report explicit `Measured.unknown(...)` rather than summing partial legs as if missing legs were `0`.

---

## 4. Risk-Neutral Implied Distribution & Overnight-Gap Vol Decomposition (`core/volatility.py`)

1. **Breeden-Litzenberger Implied Distribution:** Extracts the discrete risk-neutral PDF/CDF and implied expected move directly from a strike-ordered call slice using second finite differences ($\frac{\partial^2 C}{\partial K^2} e^{rT}$), while explicitly flagging **butterfly no-arbitrage violations** (negative implied density).
2. **Overnight-Gap & HAR-RV Volatility Decomposition:**
   - **Yang-Zhang Estimator:** Separates overnight close-to-open jump variance, open-to-close variance, and Rogers-Satchell intraday range variance.
   - **HAR-RV Forecast:** Heterogeneous Autoregressive Realized Volatility combining daily (`1d`), weekly (`5d`), and monthly (`22d`) variance components.
   - **Variance Risk Premium (VRP):** Compares risk-neutral implied variance ($\sigma_{\text{IV}}^2$) against physical realized variance forecast ($\sigma_{\text{RV}}^2$) and quantifies the overnight-gap share of total variance.
