# 10 — Spectral Risk, Non-Gaussian Tails, Cost Economics & Wheel Lifecycle (v2.0 → v2.2)

Beyond stochastic volatility, bootstrap VaR, and correlation networks (`09-stochastic-vol-and-portfolio-tail-risk.md`), institutional options desks must solve four deeper structural problems — still in **pure Python + `pydantic`** with zero mandatory NumPy, SciPy, or CVXPY dependencies:

1. **Rank-deficient covariance & noise eigenvalues** when sample length approaches book breadth (`v2.0`).
2. **Non-Gaussian skew/kurtosis tails, reverse stress, and volatility-regime VaR drift** (`v2.1`).
3. **Full execution cost economics** (shortfall, breakeven thresholds, elasticity) and **deterministic inventory-aware Wheel lifecycle projection** (`v2.2`).

---

## 1. Spectral Risk, Shrinkage & HRP Allocation (`v2.0`, Released)

| Module | Source Responsibility | Key Invariants |
|---|---|---|
| `core/linalg.py` | Pure-Python sample correlation matrix & Jacobi symmetric eigendecomposition | Zero NumPy/SciPy; explicit convergence/symmetry status codes; never silently fabricates zero eigenvalues |
| `core/effective_trials.py` | Spectral-entropy effective independent trials (`K_eff`) vs. iterated Marchenko–Pastur RMT factor count | **Deliberately separate APIs & return types** so denoising factor count cannot be mis-passed as `K_eff` into Deflated Sharpe Ratio (`core/statistics.py`) |
| `core/covariance.py` | Analytic Ledoit–Wolf (2004) constant-correlation shrinkage estimator | Data-driven `shrinkage_intensity` in `[0, 1]`; preserves both `matrix` and `sample_matrix` plus spectrum & MP signal count |
| `core/hrp.py` | López de Prado (2016) Hierarchical Risk Parity recursive bisection | Reuses `core/clustering.py` quasi-diagonal ordering directly; strictly positive variance allocation without matrix inversion |
| `core/factor_correlation.py` | Two-stage PCA `k`-factor correlation model + residual correlation screen | Mandatory point-in-time `until_exclusive` cutoff, content hash provenance, PSD check, and `NO_SIGNAL_FACTOR` refusal when nothing clears the MP noise edge |

**Dependency flow (strictly acyclic):**
`core.returns` → `core.linalg` → `core.effective_trials` → `core.covariance` → `core.factor_correlation` (and `core.clustering` → `core.hrp`).

---

## 2. Non-Gaussian Tails, Reverse Stress & Regime-Conditional VaR (`v2.1`, Released)

| Module | Source Responsibility | Key Invariants |
|---|---|---|
| `core/cornish_fisher.py` | Four-moment Cornish–Fisher quantile expansion | Explicitly detects and refuses non-monotonic tail inversions instead of returning inverted VaR |
| `core/drawdown.py` | Pathwise drawdown depth, peak-to-trough, recovery, and underwater share | Reports `is_recovered` and open underwater length explicitly; never collapses non-recovery to a numeric sentinel |
| `core/tail_risk.py` | Symbol-relative tail severity classification, sigma-anchored shocks, and reverse stress testing | Distinguishes realized path severity from scenario breach thresholds; zero silent zero-coercion |
| `core/var_regime_tail.py` | Volatility-regime-conditional VaR/CVaR & breach-rate split (`CALM` / `NORMAL` / `STRESSED`) | Reuses `core.var_bootstrap` publicly; **retires downstream private `_Book` / `_tail` imports** |

---

## 3. Cost Economics & Inventory-Aware Wheel Lifecycle (`v2.2`, Current)

| Module | Source Responsibility | Key Invariants |
|---|---|---|
| `core/cost_economics.py` | Implementation shortfall attribution, strategy breakeven cost thresholds, and cost elasticity | Separates spread/impact/slippage/fee components with explicit unit provenance |
| `core/wheel_lifecycle.py` | Inventory-aware strategy eligibility (`CSP` / `CC`) + read-only Wheel projection | Reuses `core.inventory_fsm.InventoryFsmState`; read-only plan projection (never submits orders or mutates FSM state) |

---

## 4. Anti-Bloat & Extraction Discipline

- Every module stays pure Python + `pydantic`, zero `os.getenv`, zero broker/DB/LLM imports, zero `Any`.
- Every extraction is sanitized (no internal tickers, dates, accounts, DB table names, or internal RCA prose).
- After each GitHub Release (`v2.0.0`, `v2.1.0`, `v2.2.0`), downstream consumers pin the immutable release wheel, replace local duplicates with thin status / telemetry adapters, and retire the duplicated math/state code once parity tests pass.
