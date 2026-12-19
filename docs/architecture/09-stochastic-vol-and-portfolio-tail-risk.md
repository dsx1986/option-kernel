# 09 — Stochastic Volatility, Surface Calibration & Portfolio Tail Risk (v1.4 → v1.9)

Beyond BSM, CRR American trees, and higher-order Greeks (`06-institutional-options-math.md`), institutional options desks require parametric arbitrage-checked vol surfaces, conditional variance models, stochastic-volatility cross-validation, rigorous portfolio tail-risk attribution, and statistically defensible backtests. Every module below runs in **pure Python + `pydantic`** with zero mandatory SciPy, NumPy, or Docker dependencies.

---

## 1. Arbitrage-Checked Volatility Surfaces & Conditional Vol (`v1.4`, Released)

1. **Yield Curve & Early-Exercise Boundary (`core/rate_curve.py`, `core/early_exercise.py`):**
   - Linear interpolation across `(tenor_years, rate)` knots with duplicate-first deduplication, flat edge clamping, and explicit `RateCurveSource` provenance.
   - Distance-to-boundary early-exercise probability reusing `OptionRight` and CRR boundary samples, cleanly separated from the moneyness fallback heuristic via `EarlyExerciseSource`.
2. **Gatheral Raw SVI & Risk-Neutral Distributions (`core/svi.py`):**
   - Five-parameter raw SVI `w(k) = a + b(rho*(k-m) + sqrt((k-m)^2 + sigma^2))`.
   - **Variance-scaled stopping tolerance** (`tolerance * mean(w)^2`) prevents premature exit on short-tenor smiles where raw MSE is tiny even when skew is completely un-fitted.
   - **Orthogonal validity vs. fit quality:** `is_valid` checks no-arbitrage (`b >= 0`, `|rho| <= 1`, calendar floor, Gatheral-Jacquier butterfly density `g(k)`), while `relative_rmse = sqrt(mse) / mean(w)` measures goodness of fit separately so flat arbitrage-free fits cannot masquerade as usable smiles.
   - Reuses `simpson_integrate` to produce bucketed simple-return probabilities without silently renormalizing truncated ranges (`total_mass` drift beyond tolerance returns `None`).
3. **GARCH(1,1) & EGARCH(1,1) Conditional Volatility (`core/conditional_vol.py`):**
   - Pure-Python coordinate-descent MLE solvers avoiding SciPy.
   - Explicit **solver lattice-pinning detection** (`garch_persistence_is_solver_pinned`) separates genuinely estimated shock half-lives from fits pinned against the stationarity ceiling (`alpha + beta < 0.999`).
   - Martingale-compensated path generators (`generate_garch_paths`, `generate_egarch_paths`) stay in lockstep with their exact log-likelihood recursions.

---

## 2. Heston (1993) Stochastic Volatility Suite (`v1.5`, Released)

Heston complements (never replaces) the fast BSM/CRR pricing hot path by providing an independent stochastic-volatility cross-check:

- **`core/heston.py` — Semi-Analytic Pricer & IV Inversion:** Albrecher et al. (2006) "little trap" stabilized characteristic function avoiding long-maturity branch cuts, composite-trapezoid P1/P2 call pricing, put-call parity, and safeguarded Newton BSM IV inversion returning typed `HestonPriceResult` (never raises).
- **`core/heston_calibration.py` — Surface Calibration:** Bounded coordinate-descent / grid-seeded Heston calibrator tracking Feller condition (`2 * kappa * theta > sigma_v^2`) and parameter-boundary diagnostics.
- **`core/heston_residual.py` — Cross-Model Residual Validator:** Groups market quotes into `(symbol, expiry_label)` buckets, reporting mean and worst absolute basis-point residuals across Heston vs. Market, Heston vs. SVI, and SVI vs. Market.
- **`core/heston_simulation.py` — Stochastic-Vol Path Simulator:** Joint `(spot, variance)` Euler/full-truncation path simulation aligned with the exact Heston parameterization.

---

## 3. Portfolio Tail Validation, DSR & Execution Economics (`v1.6` – `v1.7`, Released)

- **`core/statistics.py` (`v1.6`):** Acklam+Halley `normal_ppf`, overflow-safe moments, `welch_z`, and Bailey–López de Prado Deflated Sharpe Ratio (`deflated_sharpe_ratio`).
- **`core/tail_validation.py` (`v1.6`):** Kupiec POF and Christoffersen Markov independence/conditional-coverage tests (`coverage_report`, `chi_square_survival`) plus Fissler–Ziegel `FZ0` and Tail-GAN `S_quant` jointly elicitable `(VaR, ES)` scoring & ranking.
- **`core/hedging_bands.py` (`v1.6`):** Whalley–Wilmott (1997) asymptotic no-transaction delta-hedging bands with unit-bearing fields and typed refusals.
- **`core/fill_probability.py` (`v1.7`):** Unregularized IRLS logistic MLE with singular-Fisher refusal and Peduzzi `EPV >= 10` diagnostics.
- **`core/tca.py` (`v1.7`):** Square-root market impact requiring `measured:` / `stated:` provenance plus split-invariant `TimestampParticipationLedger`.
- **`core/overnight_gap.py` (`v1.7`):** Overnight-gap vs. diffusive intraday Variance Risk Premium decomposition with strict per-symbol provenance.

## 4. Portfolio Exposures, Stationary Bootstrap & VaR Engine (`v1.8`, Released)

- **`core/returns.py`:** Calendar-intersected multi-asset log returns reporting union coverage and dropped dates, requiring explicit `min_observations`.
- **`core/bootstrap.py`:** Politis & Romano (1994) geometric-block stationary bootstrap with circular wraparound and White's Reality Check (2000) add-one corrected p-values.
- **`core/var_bootstrap.py`:** Row-wise stationary-bootstrap delta-gamma VaR/CVaR preserving cross-sectional co-movement and multi-session log compounding via `math.expm1`, reporting 90% sampling-uncertainty intervals.
- **`core/var_engine.py`:** `delta_normal`, `delta_gamma`, and `historical_bootstrap` VaR/CVaR plus signed Euler percentage variance contributions, reusing `core.statistics.normal_ppf` and `core.pricing.norm_pdf`.
- **`core/portfolio_greeks.py`:** Broker-neutral per-underlying exposure aggregation weighting annualized implied volatilities by `|vega$|` with explicit `DailyVolSource` provenance and `ExposureSkipReason`.

## 5. Spot-Jump Triggers, Post-Assignment Inventory FSM & Correlation Networks (`v1.9`, Current)

- **`core/spot_jump.py`:** Pure intraday spot-jump severity ladder (`warn <= strong <= critical`) and batch `should_recompute_stress` gating.
- **`core/inventory_fsm.py`:** Pure post-assignment delivery → ack → escalation timeout / exit / auto-merge finite-state machine enforcing terminal states.
- **`core/clustering.py`:** Average-linkage correlation-distance hierarchy (`sqrt(0.5 * (1 - rho))`), HRP quasi-diagonal leaf ordering, and count-based tree cuts.
- **`core/correlation_network.py`:** Zero-`networkx` Prim MST, degree, Brandes hop-unweighted betweenness, Wasserman-Faust closeness, bounded synchronous shock diffusion, and dollar-delta contagion pricing.
