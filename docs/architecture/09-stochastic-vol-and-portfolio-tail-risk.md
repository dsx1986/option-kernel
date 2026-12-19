# 09 — Stochastic Volatility, Surface Calibration & Portfolio Tail Risk (v1.4 → v1.7)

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

## 2. Heston (1993) Stochastic Volatility Suite (`v1.5`, In Progress)

Heston complements (never replaces) the fast BSM/CRR pricing hot path by providing an independent stochastic-volatility cross-check:

- **`core/heston.py` — Semi-Analytic Pricer & IV Inversion:** Albrecher et al. (2006) "little trap" stabilized characteristic function avoiding long-maturity branch cuts, composite-trapezoid P1/P2 call pricing, put-call parity, and safeguarded Newton BSM IV inversion returning typed `HestonPriceResult` (never raises).
- **`core/heston_calibration.py` — Surface Calibration:** Bounded coordinate-descent / grid-seeded Heston calibrator tracking Feller condition (`2 * kappa * theta > sigma_v^2`) and parameter-boundary diagnostics.
- **`core/heston_residual.py` — Cross-Model Residual Validator:** Groups market quotes into `(symbol, expiry_label)` buckets, reporting mean and worst absolute basis-point residuals across Heston vs. Market, Heston vs. SVI, and SVI vs. Market.
- **`core/heston_simulation.py` — Stochastic-Vol Path Simulator:** Joint `(spot, variance)` Euler/full-truncation path simulation aligned with the exact Heston parameterization.

---

## 3. Portfolio Greek Exposures, VaR/CVaR & Backtesting (`v1.5`, In Progress)

- **`core/portfolio_greeks.py`:** Aggregates per-contract position payloads into per-underlying dollar Greeks (`delta`, `gamma`, `vega`) and daily return volatility (`sigma_annual / sqrt(252)`), weighted by `|vega$|` with explicit fallback provenance (`POSITION_IMPLIED_VOLATILITY_MEAN`) and per-symbol `ExposureSkipReason` — never inventing a default vol for missing positions.
- **`core/var_engine.py`:** Parametric (normal), historical, and Cornish-Fisher skewness/kurtosis-adjusted Value-at-Risk (VaR) and Conditional VaR / Expected Shortfall (CVaR), strictly preserving unknown coverage states when data is insufficient.
- **`core/var_bootstrap.py`:** Deterministic seeded block-bootstrap confidence intervals for VaR and CVaR preserving short-horizon serial dependence.
- **`core/var_backtest.py`:** Kupiec Proportion-of-Failures (POF) unconditional coverage test and Christoffersen Markov independence + conditional coverage likelihood-ratio tests for realized VaR exceedances.

---

## 4. Planned Institutional Pillars (`v1.6` – `v1.7`)

- **`v1.6` Optimal Hedging, Correlation & Wheel FSM:** Asymptotic Whalley–Wilmott / Leland no-transaction hedging bands (`core/hedging_bands.py`), factor/correlation-network tail concentration (`core/correlation.py`), intraday spot-jump detector (`core/spot_jump.py`), and deterministic CSP → Assignment → Covered Call → Exit wheel state machine (`core/wheel_lifecycle.py`).
- **`v1.7` Statistical Rigor, TCA & Execution Dynamics:** Bailey–López de Prado PSR/DSR (`core/statistics.py`), square-root market impact / shortfall / breakeven TCA (`core/tca.py`), pure-Python logistic MLE fill-probability calibration (`core/fill_probability.py`), and overnight gap variance (`core/overnight_gap.py`).
