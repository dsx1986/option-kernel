# 11 — Combinatorial Validation, Conformal Prediction, Calibration & Hedge Evaluation (v2.3 → v2.5)

Waves 1–14 (`v0.1` → `v2.2`) established deterministic safety gates, options pricing/Greeks/surfaces/Heston, VaR/bootstrap/networks, spectral shrinkage/HRP, non-Gaussian tails/regime VaR, cost economics, and Wheel projection — all in pure Python + `pydantic`.

Waves 15–17 (`v2.3` → `v2.5`) close the **statistical verification & options-desk edge loop** so strategies, probability models, and delta-hedging policies cannot survive on single-path luck, Gaussian assumptions, or unverified volatility forecasts:

1. **Overfitting-proof validation & Sharpe inference (`v2.3`, Wave 15)** — Purged & embargoed CPCV, backtest path bijection, Probability of Backtest Overfitting (PBO), typed Sharpe unit discipline, autocorrelation-corrected Probabilistic Sharpe Ratio (PSR), and Minimum Track Record Length (`MinTRL`).
2. **Distribution-free uncertainty & probability calibration (`v2.4`, Wave 16)** — finite-sample split conformal prediction, Mondrian subgroup coverage, break-even-aware conformal sizing, Murphy Brier decomposition, and reliability/ECE diagnostics.
3. **Delta-hedging policy evaluation & volatility forecast verification (`v2.5`, Wave 17)** — discrete hedged P&L attribution, hedging policy sweeps (unhedged / periodic / fixed-band / Whalley–Wilmott), Patton robust vol loss functions (`QLIKE`, `MSE`), Mincer–Zarnowitz unbiasedness OLS, and Diebold–Mariano comparison.

---

## 1. Purged CPCV, PBO & Typed Sharpe Inference (`v2.3`, Wave 15)

| Module | Responsibility | Key Invariants |
|---|---|---|
| `core/cpcv.py` | Contiguous block partitioning, label-window purging & asymmetric embargo, `C(N, k)` Combinatorial Purged CV splits, and bijective backtest path assembly | Reports `leaked_count` *before* purging (prices doing nothing); purges per-group inclusive spans (never min-max union across non-adjacent test blocks); refuses incomplete coverage instead of returning short paths |
| `core/sharpe_evidence.py` | Typed per-period `SharpeObservation`, `EvidenceProvenance` (`TrialCountSource`, `VarianceTrialsSource`), `PBO` (CSCV rank logits), `MinTRL`, autocorrelation-corrected `PSR` (Lopez de Prado–Lipton–Zoonekynd 2025), and unit-safe `deflated_sharpe_observed` | Native per-period units enforced at the type boundary (annualization is presentation-only); reuses `core.statistics` (`normal_ppf`, `sample_mean`, `sample_variance_ddof`, `sample_skewness`, `sample_excess_kurtosis`) and `core.pricing.norm_cdf`; `None` on undefined variance/non-ahead `MinTRL` rather than `0.5` or huge sentinels |

**Dependency flow (strictly acyclic):**
`core.pricing` + `core.statistics` → `core.sharpe_evidence` (and standalone `core.cpcv` consuming zero heavy deps).

---

## 2. Distribution-Free Conformal Prediction & Calibration (`v2.4`, Wave 16)

| Module | Responsibility | Key Invariants |
|---|---|---|
| `core/conformal.py` | Split conformal finite-sample prediction intervals, empirical coverage diagnostics, Mondrian group-conditional conformal quantiles, and break-even-aware conformal sizing | Uses `ceil((n + 1)(1 - alpha))` finite-sample rank (returning `+inf` when uncertifiable); explicitly flags under-covered subgroups rather than hiding them in pooled coverage; floor composable with `core.cost_economics.break_even_win_rate` |
| `core/calibration.py` | Murphy Brier score decomposition (`reliability`, `resolution`, `uncertainty`) and equal-width/quantile reliability curve binning + ECE | Preserves exact identity `Brier = Reliability - Resolution + Uncertainty`; refuses non-probability inputs outside `[0, 1]` |

**Dependency flow:**
`core.statistics` + `core.cost_economics` → `core.conformal`, `core.calibration`.

---

## 3. Delta-Hedging Evaluation & Volatility Forecast Verification (`v2.5`, Wave 17)

| Module | Responsibility | Key Invariants |
|---|---|---|
| `core/hedge_eval.py` | Provenance-tagged `HedgePathSet` (observed vs. GBM), three-point proportional friction short-call P&L, delta-hedging policies (`never_hedge`, `delta_hedge`, hysteresis `banded_hedge` w/ critical retrigger & `latched_steps`, `single_threshold_hedge`), empirical VaR/CVaR + Rockafellar–Uryasev `oce_cvar` + paired-bootstrap `compare_cvar`, implied no-trade `inaction_profile`, and split-sample `band_sweep` | Reuses `core.pricing.norm_cdf` and `core.statistics.quantile` (pairs with `core.hedging_bands.whalley_wilmott_band` for band sizing); charges open, rebalance, and expiry liquidation friction separately; gates `recommended_band` on split-sample out-of-sample survival |
| `core/vol_forecast.py` | Strictly forward realized-variance proxy & Andersen–Bollerslev `variance_r2_ceiling`, Patton (2011) robust variance loss (`QLIKE`, `MSE_VARIANCE`) vs. `MSE_VOLATILITY`, Mincer–Zarnowitz unbiasedness & reaction slope with HAC standard errors, and HLN-adjusted Diebold–Mariano comparison | Reuses `core.linalg.ordinary_least_squares`, `core.sharpe_evidence.{NORMAL_KURTOSIS, HacStatus, newey_west_standard_error}`, and `core.statistics.{all_squarable, sample_mean}`; refuses non-positive variance inputs in `QLIKE` instead of clamping silently |

**Dependency flow:**
`core.pricing` + `core.statistics` → `core.hedge_eval`; `core.linalg` + `core.sharpe_evidence` + `core.statistics` → `core.vol_forecast`.

---

## 4. Anti-Bloat & Extraction Discipline

- Every module remains pure Python + `pydantic`, zero `os.getenv`, zero broker/DB/LLM/NumPy/SciPy imports, zero `Any`.
- Every extraction is sanitized (no internal tickers, dates, accounts, DB table names, or internal RCA prose).
- After each GitHub Release (`v2.3.0`, `v2.4.0`, `v2.5.0`), downstream consumers pin the immutable wheel, wrap results with local status/provenance adapters, retire duplicated local math once parity tests pass, and sync docs in the same commit.
