# 05 — Roadmap & Module Boundaries

## 1. Three-Layer Package Structure

```text
option-kernel/
├── pyproject.toml                   # Single source of truth (build, ruff, pyright strict, pytest)
├── AGENTS.md                        # <= 100-line agent contract
├── docs/architecture/               # Concise current-state architecture docs (00–05)
├── examples/
│   └── minimal_paper_flow.py        # Zero-Docker end-to-end paper evaluation demo
├── src/option_kernel/
│   ├── core/                        # Pure Python + Pydantic v2 ONLY (zero broker/LLM/DB deps)
│   │   ├── types.py                 # Contracts, Legs, Positions, Quotes, Measured[T], AccountSnapshot
│   │   ├── gates.py                 # GateClass (A–G), GateVerdict, GateEngine structural enforcer
│   │   ├── risk.py                  # AccountRiskGate (Class A) + reduce-only exit immunity
│   │   ├── execution.py             # ExecutionSafetyGate (Class B): freshness, integrity, idempotency
│   │   └── lifecycle.py             # ThesisLineage, PositionGroup intact/broken classifier, Leases
│   ├── agent/                       # Model-agnostic strict-schema LLM contracts
│   │   └── contracts.py             # AgentContextPacket, AgentDecisionPacket, strict StrEnums
│   └── runtime/                     # Thin orchestration & paper sandbox
│       └── pipeline.py              # 4-stage DecisionPipeline (DataReady -> Strategy -> Risk -> Exec)
└── tests/                           # Fast (<2s) invariant test suite
```

### Dependency Direction (Strictly Acyclic)

```text
option_kernel.runtime  -->  option_kernel.agent  -->  option_kernel.core  -->  pydantic
```

`option_kernel.core` must **never** import HTTP clients, broker SDKs, LLM SDKs, databases, or environment variables (`os.getenv`).

---

## 2. Hard Anti-Bloat Rules

To keep `option-kernel` permanently maintainable:

1. **Zero mandatory Docker stack for local dev & tests.** Any future Postgres or broker adapter is an optional extra (`pip install option-kernel[postgres]`, `[ibkr]`, `[alpaca]`), never required to import or test `core`.
2. **Single quality config.** `pyproject.toml` is the sole authority for `ruff`, `pyright`, and `pytest`. No duplicate file whitelists or AST fingerprint registries.
3. **Subtract before adding.** No "preference overlay" or bypass layers; changes update the authoritative stage directly.
4. **Fast feedback loop.** Full local lint + strict typecheck + unit test suite must complete in **under 10 seconds**.

---

## 3. Milestone Roadmap

### v0.1 — Deterministic Safety Kernel & Typed Contracts (Released)
- Core immutable domain types and `Measured[T]` three-valued truth semantics.
- Formal Gate Taxonomy (A–G) runtime engine with structural non-blocking enforcement for D/E/F/G.
- Account-wide `AccountRiskGate` (Class A) with in-flight exposure accounting and reduce-only exit immunity.
- `ExecutionSafetyGate` (Class B) with quote freshness, leg integrity, broken-leg protection, and idempotency deduplication.
- `PositionGroup` intact vs. broken-leg classifier, `ThesisLineage`, and `ExecutorLeaseRegistry`.
- Strict-schema `AgentContextPacket` / `AgentDecisionPacket` contracts and 4-stage `DecisionPipeline`.

### v0.2 — Scenario Stress, Assignment Risk & Replay Harness (Released)
- Zero-dependency pure-Python Black-Scholes-Merton pricing & analytical Greeks (`core/pricing.py`).
- Multi-underlying correlated spot / IV / time shock stress matrix (`core/stress.py`) integrated into `AccountRiskGate`.
- Dividend & expiration early-assignment monitor (`core/assignment.py`) with explicit `CHECKED_CLEAR` vs. `UNCHECKED` vs. `RISK_DETECTED` coverage semantics.
- Deterministic snapshot replay harness (`runtime/replay.py`) for regression testing.

### v0.3 — Broker Adapter Protocol & Reconciliation Engine (Released)
- Late-fill, cancel-race, duplicate-fill, and missing-price `ReconciliationEngine` (`core/reconciliation.py`) with broker position drift detection.
- Minimal `BrokerAdapter` protocol, zero-Docker `InMemoryPaperBroker`, and `ExecutionController` (`runtime/broker.py`) enforcing single-executor leases + idempotent submission.

### v0.4 — Shadow Ledger & Structured Outputs Advisor (Released)
- Asynchronous Class E/F `ShadowLedger` (`runtime/shadow_ledger.py`) scoring net-of-cost strategy decisions against no-trade and naive directional baselines, emitting Class F promotion verdicts that never synchronously block single orders.
- Model-agnostic `OpenAIStructuredAdvisor` (`agent/openai_adapter.py`) with strict JSON Schema generation, deterministic `DecisionProvenance`, and fail-safe `NO_TRADE` degradation on provider failures.

### v0.5 — Institutional Options Math & Volatility Dynamics (Released)
- Typed `IvSolution` solver (`core/iv_solver.py`) with no-arbitrage bound diagnostics (zero silent `None` collapse, zero unconverged sigma leakage).
- Zero-dependency CRR American binomial pricer (`core/american.py`) supporting discrete cash dividends and early-exercise premium decomposition.
- Full 9 higher-order Merton Greeks (`vanna`, `charm`, `volga`, `veta`, `vera`, `speed`, `color`, `zomma`, `ultima`) and portfolio **Dollar-Greeks** (`core/greeks.py`).
- Breeden-Litzenberger risk-neutral implied distribution + butterfly arbitrage check, Yang-Zhang overnight-gap volatility, HAR-RV, and VRP decomposition (`core/volatility.py`).

### v0.6 — Multi-Leg Structure Factory, Assignment Cascade & Capital Allocator (Released)
- Canonical multi-leg structure builders & family invariants (`core/structures.py`) with synthetic combo friction and **planned-horizon valuation** matrices.
- Post-assignment buying-power cascade simulator (`core/cascade.py`) tracking post-assignment BP ratio and naked paired-long-leg risk.
- `DailyLossLatch` (`REDUCE_ONLY` drawdown latch) and order-invariant `CapitalAllocator` with correlation penalty and exit-headroom reservation (`core/allocator.py`).

### v0.7 — Execution Microstructure & Implementation Shortfall (Released)
- Spread-state classifier with hysteresis & explicit `NO_PRIOR_BASELINE` semantics, multi-contract liquidity envelope, backward deadline limit-pricing ladder, and CFA Implementation Shortfall / fill markout attribution (`core/microstructure.py`).

### v0.8 — Full Position Lifecycle & Forced-Exit Arbiter (Released)
- Whole-structure natural-price valuation vs. broken-leg fallback, triple-barrier policy with explicit `BarrierBasis` and immutable `opened_at` clock, session invalidation cooldown, honest roll accounting, and single-executor `ExitArbiter` (`core/lifecycle_policy.py`).

### v1.0 — Production Optional Adapters, CLI & PyPI Release (Released)
- Zero-config CLI (`option_kernel.cli`: `version`, `stress`, `replay`, `audit`) supporting `--input` JSON and `--demo`.
- Optional extras (`option-kernel[alpaca]`, `[ibkr]`, `[openai]`) providing protocol-typed `AlpacaOptionsBrokerAdapter`, `IbkrOptionsBrokerAdapter`, and `OpenAISDKStructuredClient` with strict paper-first safety fences (`allow_live_trading=False`).
- Automated PyPI OIDC Trusted Publishing (`.github/workflows/publish.yml`) and `CHANGELOG.md`.

### v1.1 — High-Precision Greeks, Lee-Mykland Jumps & Direct-Projection OLS HAR-RV (Released)
- Added `RawSecondaryGreeks` / `compute_raw_secondary_greeks` (full IEEE-754 precision consumed by `compute_secondary_greeks` and downstream math engines) plus shared `scalar_*_dollars` helpers (`core/greeks.py`).
- Extracted Lee-Mykland (2008) bipower jump detection (`price_log_returns`, `bipower_scale`, `lee_mykland_critical_value`, `classify_lee_mykland_return`) and direct-projection OLS Corsi HAR-RV (`forecast_har_rv_direct`, `verify_har_rv_forward_projection`) with stationarity/no-clamp/orthogonality provenance guards (`core/volatility.py`).

### v1.2 — Fast Merton IV Kernel, IV-Jump Reprojection & Multi-Estimator OHLC Realized Vol (Released)
- Unified IEEE-754 Merton pricing & safeguarded IV inversion (`compute_raw_merton_pricing`, `european_price_bounds`, `raw_iv_bound_violation`, `solve_raw_implied_volatility`) shared across `core/pricing.py` and `core/iv_solver.py`.
- Added `compute_vanna`, `compute_vomma`, `IvJumpEvent`, and `reproject_delta_on_iv_jump` (`core/greeks.py`).
- Added pure-float OHLC realized-volatility estimators (`close_to_close`, `parkinson`, `garman_klass`, `rogers_satchell`, `yang_zhang_float_volatility`, `ewma`), exact overnight/intraday + covariance `decompose_realized_variance`, and `simpson_integrate` (`core/volatility.py`).

### v1.3 — Vectorized CRR, Gate Stages, Spread Hysteresis & Contract Reconciliation (Released)
- Shared scalar/optional-array CRR pricing, early-exercise boundaries, and relative-bump Greeks (`core/american.py`); preserved unknown vanna in IV-jump reprojections.
- Exposed canonical 4-stage A–G gate classification and single blocking predicate (`core/gates.py`), plus delivery/severity/spread-hysteresis/exit-arbitration primitives (`core/cascade.py`, `core/microstructure.py`, `core/lifecycle_policy.py`).
- Unified OCC contract symbols, duplicate detection, and position drift classification (`core/symbols.py`, `core/reconciliation.py`).

### v1.4 — Yield Curve, Early Exercise, Gatheral SVI & Conditional Volatility (Released)
- Added pure-function linear yield-curve interpolation with flat edge clamping and typed provenance (`core/rate_curve.py`).
- Added American boundary-distance early-exercise probability estimation reusing `OptionRight` (`core/early_exercise.py`).
- Added Gatheral raw SVI calibration with variance-scaled tolerance, Gatheral-Jacquier butterfly factor `g(k)`, `relative_rmse` fit separation, and Simpson-integrated risk-neutral return distributions (`core/svi.py`).
- Added pure-Python GARCH(1,1) / EGARCH(1,1) coordinate-descent MLE with shock half-life basis, solver lattice-pinning diagnostics, and martingale path generators (`core/conditional_vol.py`).

---

## 4. Institutional Crown-Jewel Roadmap (v1.5 → v1.7)

To ensure `option-kernel` reflects full institutional quantitative depth rather than thin textbook wrappers, the next three zero-SciPy/zero-NumPy-mandatory releases extract battle-tested engines directly under the **Extract → Release → Backfeed → Retire** contract:

### v1.5 — Stochastic Volatility (Heston 1993 / Albrecher 2006) Suite (Released)
- **Heston Suite (`core/heston.py`, `core/heston_calibration.py`, `core/heston_residual.py`, `core/heston_simulation.py`):** Stabilized characteristic-function semi-analytic European pricer, Newton BSM IV inversion, bounded Nelder-Mead surface calibrator with Feller diagnostics, Heston-vs-SVI-vs-Market bps residual validator, and full-truncation Euler stochastic-vol path simulator.

### v1.6 — Statistical Rigor (DSR), Tail Backtesting/FZ0 & Optimal Hedging Bands (Released)
- **Overfitting-Resistant Evaluation (`core/statistics.py`):** Acklam+Halley `normal_ppf`, overflow-safe sample moments, `welch_z`, and Bailey–López de Prado Deflated Sharpe Ratio (DSR).
- **Tail Backtesting & Joint Elicitable Scoring (`core/tail_validation.py`):** Kupiec POF, Christoffersen Markov independence/conditional coverage, Fissler–Ziegel `FZ0`, and Tail-GAN `S_quant` ranking.
- **No-Transaction-Band Hedging (`core/hedging_bands.py`):** Whalley–Wilmott (1997) asymptotic no-transaction bands with unit-bearing fields and typed refusals on missing/zero gamma or cost.

### v1.7 — Fill-Probability MLE, Market-Impact TCA & Overnight Gap VRP (Released)
- **Fill-Probability Calibration (`core/fill_probability.py`):** Unregularized IRLS logistic MLE with singular-Fisher refusal and Peduzzi minority-class EPV diagnostics.
- **Transaction Cost Analysis (`core/tca.py`):** Square-root market impact requiring `measured:` / `stated:` provenance plus split-invariant `TimestampParticipationLedger`.
- **Gap-Adjusted VRP (`core/overnight_gap.py`):** Exact variance-space separation of unhedgeable overnight gap variance from intraday diffusive variance without default share fallbacks.

### v1.8 — Aligned Returns, Stationary Bootstrap, Portfolio VaR & Euler Risk Contributions (Released)
- **Calendar-Aligned Returns & Coverage (`core/returns.py`):** Common-calendar log-return intersection reporting `coverage` and `dropped_dates` with mandatory `min_observations`.
- **Stationary Bootstrap & Reality Check (`core/bootstrap.py`):** Politis & Romano (1994) circular-wraparound block resampling and White's Reality Check (2000) reusing `core.statistics`.
- **Bootstrap & Parametric VaR/CVaR (`core/var_bootstrap.py`, `core/var_engine.py`, `core/portfolio_greeks.py`):** Delta-normal, delta-gamma, and stationary-bootstrap VaR/CVaR, signed Euler variance contributions, and `|vega$|`-weighted per-underlying exposure aggregation reusing `core.statistics.normal_ppf` and `core.pricing.norm_pdf`.

### v1.9 — Spot-Jump Triggers, Post-Assignment Inventory FSM & Correlation Networks (Current)
- **Intraday Spot-Jump Trigger (`core/spot_jump.py`):** Monotonic `warn <= strong <= critical` severity bands and single-boolean batch `should_recompute_stress` gating.
- **Post-Assignment Inventory FSM (`core/inventory_fsm.py`):** Pure delivery/ack/escalation/exit/auto-merge transition table enforcing terminal states without DB or broker I/O.
- **Correlation Clustering & Contagion Networks (`core/clustering.py`, `core/correlation_network.py`):** Average-linkage HRP leaf ordering, Prim MST, degree/Brandes-betweenness/Wasserman-Faust-closeness centrality, and bounded synchronous shock diffusion.

### v2.0 → v2.2 — Institutional Spectral Risk, Non-Gaussian Tails, Cost Economics & Wheel (Released)

See [`10-spectral-risk-tail-analytics-and-wheel.md`](10-spectral-risk-tail-analytics-and-wheel.md) for invariants and acyclic dependency boundaries:

- **v2.0 (Wave 12, Released) — Spectral Risk, Shrinkage & HRP:** Pure-Python Jacobi symmetric eigendecomposition (`core/linalg.py`), spectral-entropy `K_eff` vs. iterated Marchenko–Pastur RMT factor count (`core/effective_trials.py`), Ledoit–Wolf (2004) constant-correlation shrinkage (`core/covariance.py`), HRP recursive bisection reusing `core/clustering.py` (`core/hrp.py`), and two-stage PCA `k`-factor correlation model with residual screen (`core/factor_correlation.py`).
- **v2.1 (Wave 13, Released) — Non-Gaussian Tails & Regime-Conditional VaR:** Cornish–Fisher four-moment expansion with monotonicity refusal (`core/cornish_fisher.py`), path-aware drawdown (`core/drawdown.py`), tail-severity & reverse stress testing (`core/tail_risk.py`), and volatility-regime-conditional VaR/CVaR decomposition (`core/var_regime_tail.py`, retiring private `_Book`/helper re-exports downstream).
- **v2.2 (Wave 14, Released) — Cost Economics & Wheel Lifecycle:** Implementation shortfall attribution, breakeven cost thresholds, and elasticity (`core/cost_economics.py`), plus inventory-aware eligibility and read-only CSP → Assignment Ack → Covered Call → Exit Wheel lifecycle projection reusing `core/inventory_fsm.py` (`core/wheel_lifecycle.py`).

### v2.3 → v2.5 — Overfitting-Proof Validation, Conformal Calibration & Hedge Evaluation (Released)

See [`11-cpcv-conformal-calibration-and-hedge-eval.md`](11-cpcv-conformal-calibration-and-hedge-eval.md) for invariants and acyclic dependency boundaries:

- **v2.3 (Wave 15, Released) — Purged CPCV, PBO & Typed Sharpe Inference:** Block partitioning, label-window purging & asymmetric embargo, `C(N, k)` CPCV path bijection (`core/cpcv.py`), plus typed per-period `SharpeObservation`, `EvidenceProvenance`, `PBO`, `MinTRL`, autocorrelation-corrected `PSR` (2025), and unit-safe `deflated_sharpe_observed` (`core/sharpe_evidence.py`).
- **v2.4 (Wave 16, Released) — Conformal Prediction & Probability Calibration:** Finite-sample split conformal intervals, empirical Wilson coverage, Mondrian subgroup calibration, and inverse-width conformal sizing (`core/conformal.py`, floor composable with `core.cost_economics.break_even_win_rate`), plus Murphy Brier decomposition & reliability/ECE binning (`core/calibration.py`).
- **v2.5 (Wave 17, Released) — Delta-Hedging Evaluation & Vol Forecast Verification:** Provenance-tagged path sets, three-point friction P&L, hysteresis/single-threshold policies, Rockafellar–Uryasev/paired-bootstrap CVaR, implied inaction profiles, and split-sample band sweeps reusing `core.pricing.norm_cdf` and `core.statistics.quantile` (`core/hedge_eval.py`), plus strictly forward RV proxy/noise ceiling, Patton (2011) `QLIKE`/`MSE`, Mincer–Zarnowitz HAC OLS, and HLN-adjusted Diebold–Mariano comparison reusing `core.linalg`, `core.sharpe_evidence`, and `core.statistics` (`core/vol_forecast.py`).

### v2.6 → v2.8 — Stationarity, Event Labeling, Multiplicity & Online Monitoring (Released)

See [`12-stationarity-labeling-and-online-monitoring.md`](12-stationarity-labeling-and-online-monitoring.md) for invariants and acyclic dependency boundaries:

- **v2.6 (Wave 18, Released) — Stationarity & Time-Varying Stability:** Fixed-width fractional differentiation & memory-retention curve, ADF with attributed MacKinnon critical values, SADF w/ exact-config null simulation, Brown–Durbin–Evans `cusum_of_squares` (`core/stationarity.py`), plus Recursive Least Squares, CUSUM of recursive residuals & dual level+dispersion parameter-break scan (`core/timevarying.py`).
- **v2.7 (Wave 19, Released) — Triple-Barrier Labeling, Sampling & Label Quality:** Event intervals, triple-barrier labeling, concurrency/uniqueness weights, sequential bootstrap, meta-labeling (`core/labeling.py`), symmetric CUSUM sampling & concentration (`core/sampling.py`), and label persistence/resolution (`core/label_quality.py`).
- **v2.8 (Wave 20, Current) — Multiple-Testing Control & Online Monitoring:** Benjamini–Hochberg FDR q-values & Rademacher Anti-Serum (`core/multiplicity.py`), plus online mean-shift, DDM error-rate, shortfall attribution, signed lead/lag & key-joined paired-residual monitors (`core/online_monitoring.py`).
- **v2.9+ (Queued):** Factor IC/decay/orthogonal/placebo suite, permutation & clustered MDA importance, exposure decomposition, regime slicing, stylized-fact synthetic contracts, and evaluation-protocol audits.

Every release keeps `option_kernel.core` strictly pure-Python + `pydantic` (zero mandatory Docker/broker/LLM/SciPy deps), sanitized of any private accounts/tickers/internal RCAs, and paired with immediate downstream backfeed and deletion of duplicated local math.
