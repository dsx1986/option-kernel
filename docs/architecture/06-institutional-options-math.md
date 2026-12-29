# 06 — Institutional Options Math & Volatility Dynamics (v0.5 / v1.1 / v1.2 / v1.3)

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

For latency-sensitive chain loops or custom pricers, `core/pricing.py` and `core/iv_solver.py` expose IEEE-754 double precision `compute_raw_merton_pricing`, `merton_vega_per_volatility`, `european_price_bounds`, `raw_iv_bound_violation`, `next_iv_probe`, and `solve_raw_implied_volatility`.

---

## 2. American Binomial Pricing (`core/american.py`)

US equity and ETF options are American-style. Using European BSM systematically underprices deep-ITM American puts and pre-ex-dividend American calls.

- **Zero-dependency CRR Binomial Tree** supporting both continuous dividend yield `q` and **explicit discrete cash dividends (`DiscreteDividend(ex_date_years, cash_amount)`)** via escrowed/spot-adjusted lattice nodes.
- Outputs `AmericanPricingResult`:
  - `american_price`, `european_price`, and explicit `early_exercise_premium = american_price - european_price`,
  - `exercise_immediately: bool` (flags immediate early-exercise optimality at `t=0`),
  - First-order Greeks (`delta`, `gamma`, `theta`, `vega`) via central tree bumps.

For continuous dividend yields, `crr_price_and_boundary` shares the scalar lattice and cached `crr_tree_shape` with the discrete-dividend pricer. Passing a NumPy-compatible backend enables vectorized induction without making NumPy a dependency. Exercise boundaries are returned from root to expiry in years remaining, with missing spots represented by `None`.

`crr_relative_bump_greeks` reports the sensitivity to a relative volatility change of 1% (minimum bump 0.0001) for vega and vanna. `price_american_crr` uses an absolute volatility bump of 0.01 for vega. The relative-bump API leaves theta and charm unknown when one calendar day or less remains.

---

## 3. Full Higher-Order Merton Greeks & Dollar-Greeks (`core/greeks.py`)

### Nine Higher-Order Analytical Greeks (Merton 1973 / Haug)
- **Cross & vol Greeks:** `vanna` ($\partial\Delta/\partial\sigma$), `volga`/`vomma` ($\partial\nu/\partial\sigma$), `veta` ($\partial\nu/\partial t$), `vera` ($\partial\rho/\partial\sigma$), `zomma` ($\partial\Gamma/\partial\sigma$), `ultima` ($\partial\text{volga}/\partial\sigma$).
- **Spot & time decay Greeks:** `charm` ($\partial\Delta/\partial t$), `speed` ($\partial\Gamma/\partial S$), `color` ($\partial\Gamma/\partial t$).

### Portfolio Dollar-Greeks & Raw IEEE-754 Conventions (v1.1)
Summing raw share-deltas across a `$600` ETF and a `$140` stock is meaningless. `option-kernel` standardizes portfolio cash exposures:
- `cash_delta_dollars = delta * spot * multiplier * signed_qty`
- `beta_weighted_delta_dollars = cash_delta_dollars * beta_to_benchmark`
- `scalar_gamma_dollars = gamma * spot^2 * multiplier * signed_qty` (VaR/stress dollar-gamma)
- `gamma_dollars_1pct = 0.5 * gamma * (0.01 * spot)^2 * multiplier * signed_qty` (USD P&L convexity for a 1% spot move)
- `theta_dollars_1d = theta_per_day * multiplier * signed_qty`
- `vega_dollars_1pct = vega_per_1pct * multiplier * signed_qty` (via `scalar_vega_dollars(..., vega_unit="per_unit_vol"|"per_1pct_vol")`)

For numeric downstream math requiring full double precision, `compute_raw_secondary_greeks` exposes `RawSecondaryGreeks` (`d1`, `d2`, and all 9 Merton Greeks without `_q6` rounding), with `compute_secondary_greeks`, `compute_vanna`, and `compute_vomma` delegating directly to it, alongside `reproject_delta_on_iv_jump` for portfolio IV-jump delta shifts.

For IV jumps, an absent or non-finite vanna leaves the input delta unchanged and returns `vanna=None` with `applicable=False`. A measured zero remains distinguishable.

**Three-valued propagation:** If any active leg lacks valid Greeks or spot, portfolio aggregates report explicit `Measured.unknown(...)` rather than summing partial legs as if missing legs were `0`.

---

## 4. Risk-Neutral Implied Distribution & Overnight-Gap Vol Decomposition (`core/volatility.py`)

1. **Breeden-Litzenberger Implied Distribution:** Extracts the discrete risk-neutral PDF/CDF and implied expected move directly from a strike-ordered call slice using second finite differences ($\frac{\partial^2 C}{\partial K^2} e^{rT}$), while explicitly flagging **butterfly no-arbitrage violations** (negative implied density).
2. **Overnight-Gap, Lee-Mykland Jump Test & Direct-Projection OLS HAR-RV (`core/volatility.py`):**
   - **Yang-Zhang Estimator:** Separates overnight close-to-open jump variance, open-to-close variance, and Rogers-Satchell intraday range variance.
   - **Lee-Mykland (2008) Jump Primitives:** Computes gap-safe `price_log_returns` (never bridging missing bars), jump-robust `bipower_scale` using strictly preceding observations (excluding candidate return from its own denominator), Gumbel multiple-testing critical value `lee_mykland_critical_value`, and `classify_lee_mykland_return`.
   - **OLS Direct-Projection HAR-RV Forecast (`forecast_har_rv_direct`):** Fits Corsi (`1d`, `5d`, `22d`) normal equations directly at target horizon `h` (avoiding 1-step explosive recursion), scales required training observations by `horizon_days * 40` independent blocks, enforces stationarity (`0 <= persistence < 0.999`), refuses negative/degenerate forecasts with `None` instead of zero-clamping (`max(0.0, ...)`), and exposes independent normal-equation orthogonality audit via `verify_har_rv_forward_projection`. (Fixed-weight `har_rv_forecast` remains available for lightweight snapshots.)
   - **Multi-Estimator Float Realized Vol & Variance Decomposition (`v1.2`):** Provides consistent windowing (`trim_bars_to_window`, `bar_return_components`), `close_to_close_volatility`, `parkinson_volatility`, `garman_klass_volatility`, `rogers_satchell_volatility`, `yang_zhang_float_volatility`, `ewma_volatility`, exact overnight + intraday + covariance `decompose_realized_variance` (integrating the Lee-Mykland scan), and composite `simpson_integrate`.
   - **Variance Risk Premium (VRP):** Compares risk-neutral implied variance ($\sigma_{\text{IV}}^2$) against physical realized variance forecast ($\sigma_{\text{RV}}^2$) and quantifies the overnight-gap share of total variance.

## 5. Forward ATM and isolated jumps

In **core/event_variance.py**, **forward_atm_variance** uses put-call parity intervals of paired European quotes to locate the forward. It accepts one strike consistent with parity or adjacent strikes bracketing it. In the latter case it intersects their forward intervals, solves OTM bid, midpoint and ask IVs with the Merton inverter, and interpolates total variance in log-moneyness at zero. The range spans the forward and price uncertainty at the input strikes. It is a model sensitivity band. The caller supplies continuously compounded rates, synchronous quotes, consistent units and comparable contracts. Early exercise and abnormal deliverables require separate review.

**isolate_jump_variance** takes three adjacent total variances, one expiring before the jump and two after. It assumes local diffusion variance per year equal to the slope between the last two expiries. Subtract that slope times the first interval from the first variance increase. The envelope uses the same middle endpoint in both terms. Negative residuals and calendar inversions remain visible. Only an isolated, strictly positive residual distinguishable from quote uncertainty with a positive baseline yields a fractional standard deviation. **sigma(window_years=...)** adds diffusion for a comparable window containing this jump exactly once. Consumers own calendar coverage, timestamps and overlap checks.
