# 12 — Stationarity, Triple-Barrier Labeling, Multiplicity & Online Monitoring (v2.6 → v2.8)

Waves 1–17 (`v0.1` → `v2.5`) built deterministic safety gates, options pricing/Greeks/surfaces/Heston, VaR/bootstrap/networks, spectral shrinkage/HRP, non-Gaussian tails/regime VaR, cost economics, Wheel projection, purged CPCV/PBO/Sharpe inference, conformal/Brier calibration, delta-hedging evaluation, and volatility forecast verification — all in pure Python + `pydantic`.

Waves 18–20 (`v2.6` → `v2.8`) add the **non-stationarity, event-labeling, multiple-testing, and live-drift detection layers** that prevent quantitative models from silently fitting non-stationary levels, overlapping labels, noise-mined strategies, or decayed relationships:

1. **Stationarity, fractional differentiation & time-varying stability (`v2.6`, Wave 18)** — fixed-width fractional differencing (`d*` memory/stationarity curve), Augmented Dickey–Fuller (ADF) with attributed MacKinnon critical values, Phillips–Shi–Yu supremum ADF (SADF) with exact-config null simulation, Brown–Durbin–Evans CUSUM-of-squares (with the `sqrt(n/2)` Brownian-bridge variance scaling), Recursive Least Squares (RLS) with optional forgetting, CUSUM of recursive residuals with size simulator, and dual level+dispersion parameter-break scanning.
2. **Triple-barrier event labeling, uniqueness weighting, CUSUM sampling & label quality (`v2.7`, Wave 19)** — half-open/inclusive label intervals, asymmetric triple-barrier labeling with explicit provenance, interval concurrency & average-uniqueness weights, sequential bootstrap sampling, meta-labeling, symmetric CUSUM event filtering, sampling concentration diagnostics, and label persistence/resolution horizon diagnostics.
3. **Multiple-testing control & online change detection (`v2.8`, Wave 20)** — Benjamini–Hochberg monotone q-values, Rademacher Anti-Serum (RAS) complexity & Sharpe/IC lower bounds, and online sequential monitoring (Welch mean-shift, DDM error rate w/ explicit reset/window controls, hypergeometric technical-vs-decay shortfall attribution, signed lead/lag profiling, and key-joined paired residuals).

---

## 1. Stationarity, Structural Breaks & Time-Varying Stability (`v2.6`, Wave 18)

| Module | Responsibility | Key Invariants |
|---|---|---|
| `core/stationarity.py` | Fixed-width binomial fractional differentiation (`fractional_weights`, `fractional_difference`), ADF unit-root test (`adf_test`) with explicit `MacKinnon (1994, 2010)` critical values carried on every result, full `d`-curve search (`search_min_stationary_d`), supremum ADF (`sadf`, `simulate_sadf_critical_values`), and Brown–Durbin–Evans `cusum_of_squares` | Reports `window_width`, `discarded_observations`, and `memory_retention` (reusing `core.linalg.correlation_matrix`); `is_stationary_at` returns `None` on untabulated level/failed test (never `False`); `cusum_of_squares` divides by `sqrt(n/2)` effective steps (never `sqrt(n)`) |
| `core/timevarying.py` | Recursive Least Squares (`recursive_least_squares`) with forgetting factor and one-step-ahead standardized recursive residuals, Brown–Durbin–Evans CUSUM of recursive residuals (`constancy_from_residuals`, `coefficients_are_constant`, `simulate_constancy_size`), and dual `parameter_break_scan` combining level + dispersion tests | Reuses `core.linalg.{invert_matrix, ordinary_least_squares}`, `core.statistics.{all_squarable, sample_variance_ddof}`, and `core.stationarity.cusum_of_squares`; maps break locations back into sample coordinates via `origins[0]`; `is_stable` is `True` only when *both* tests ran and neither fired |

**Dependency flow (strictly acyclic):**
`core.linalg` → `core.stationarity`; `core.linalg` + `core.statistics` + `core.stationarity` → `core.timevarying`.

---

## 2. Event Labeling, Uniqueness Weighting, Sampling & Label Quality (`v2.7`, Wave 19)

| Module | Responsibility | Key Invariants |
|---|---|---|
| `core/labeling.py` | Event intervals, triple-barrier labeling with provenance, concurrency & average-uniqueness weighting, sequential bootstrap, meta-labeling, and bridge utilities to Sharpe/evaluation layers | Zero look-ahead past vertical barrier; explicitly separates overlap-inflated row counts from effective independent event counts; preserves typed provenance |
| `core/sampling.py` | Symmetric CUSUM event filter and return-sampling concentration diagnostics | Event triggers depend strictly on cumulative causal innovations |
| `core/label_quality.py` | Label persistence/autocorrelation and resolution-horizon diagnostics | Quantifies how overlapping horizons manufacture serial correlation before fitting classifiers |

**Dependency flow:**
`core.statistics` + `core.sharpe_evidence` → `core.labeling`, `core.sampling`, `core.label_quality`.

---

## 3. Multiple-Testing Control & Online Change Detection (`v2.8`, Wave 20)

| Module | Responsibility | Key Invariants |
|---|---|---|
| `core/multiplicity.py` | Full-family Benjamini–Hochberg FDR q-values plus Paleologo (2024) Rademacher Anti-Serum complexity & Sharpe/IC lower bounds | Never drops unadjusted p-values; reports data-snooping vs. estimation-error terms separately and tags `kappa_exceeded` in provenance |
| `core/online_monitoring.py` | Welch two-window mean-shift detector, DDM error-rate detector (`reset_on_drift`/`window`), hypergeometric shortfall attribution + implausibility signatures, signed lead/lag profiling, and key-joined paired residuals | Separates insufficient-sample refusal from "no drift detected"; keeps `UNATTRIBUTABLE` when fingerprints are unknown; joins predictions and outcomes strictly by observation key |

**Dependency flow:**
`core.sharpe_evidence` + `core.statistics` → `core.multiplicity`, `core.online_monitoring`.

---

## 4. Queued Beyond v2.8 (v2.9+ / Waves 21+)

- Factor research & validation suite (IC, decay curves, orthogonalization, timing placebos, stability).
- Feature importance (permutation & clustered MDA).
- Portfolio exposure decomposition (eigen/intent attribution) and regime-sliced diagnostics.
- Synthetic stylized-fact verification and evaluation protocol auditing (censoring, reachability, divergence, declaration).

---

## 5. Anti-Bloat & Extraction Discipline

- Every module remains pure Python + `pydantic`, zero `os.getenv`, zero broker/DB/LLM/NumPy/SciPy imports, zero `Any`.
- Every extraction is sanitized of internal tickers, fixture dates, accounts, DB table names, and internal design citations.
- Each release pins an immutable GitHub Release wheel downstream, wraps results with local status/provenance adapters, retires duplicated local math, and updates docs + `.changelog.md` + `docs/INDEX.md` in the same commit.
