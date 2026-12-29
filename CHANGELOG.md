# Changelog

All notable changes to `option-kernel` are documented in this file.

## [2.8.1] - Unreleased

### Added
- `option_kernel.core.event_variance` estimates forward ATM total variance from paired bid and ask quotes. A separate three-tenor estimator preserves signed jump residuals and suppresses estimates that are indistinguishable from quote uncertainty.

## [2.8.0] - 2026-12-19

### Added
- **`option_kernel.core.multiplicity`**: Full-family monotone Benjamini-Hochberg FDR adjustment (`benjamini_hochberg`) and Paleologo (2024) Rademacher Anti-Serum (`normalize_column_norms`, `massart_upper_bound`, `rademacher_complexity`, `ras_sharpe_adjustment`, `ras_ic_adjustment` with `kappa_exceeded` provenance) reusing `core.sharpe_evidence` and `core.tail_risk.THRESHOLD_SOURCE_DEFAULT`.
- **`option_kernel.core.online_monitoring`**: Two-window Welch mean-shift detector w/ cooldown (`scan_mean_shift`, `mean_shift_false_alarm_rate`), DDM error-rate detector exposing `reset_on_drift` & rolling `window` (`scan_error_rate`, `error_rate_false_alarm_rate`), technical-vs-decay shortfall attribution w/ exact hypergeometric producer concentration & implausibility signatures (`attribute_shortfall`, `hypergeometric_upper_tail`, `implausibility_signature`), signed lead/lag profiling (`lag_profile`), and key-joined `paired_residuals` reusing `core.statistics`.

## [2.7.0] - 2026-12-19

### Added
- **`option_kernel.core.labeling`**: Half-open return-occupancy `LabelInterval`, generic value-path `triple_barrier_label` (sigma or fractional widths, gap fills, stop-first tie breaking, `j+1` trailing stops, `strategy > symbol > default` partial-override `BarrierPolicy`), O(n + T) per-entity `build_concurrency`/`compute_uniqueness`/`effective_sample_size`, `sample_weights`/`time_decay`/`combine_weights` w/ Kish ESS, `sequential_bootstrap`/`uniform_bootstrap`, `meta_labels`/`bet_sizes`, and overlap-discounted `observation_from_labeled_returns` reusing `core.sharpe_evidence`, `core.statistics`, and `core.tail_risk.THRESHOLD_SOURCE_DEFAULT`.
- **`option_kernel.core.sampling`**: Symmetric CUSUM event filter (`cusum_events`, `sigma_threshold`, `absolute_threshold`) resetting only the firing accumulator, `information_concentration`, and equalized-budget `compare_sampling` reusing `core.statistics`.
- **`option_kernel.core.label_quality`**: Label episode persistence & flicker diagnostics (`run_lengths`, `label_persistence`) plus circular-shift rotation-null `label_resolution` and `eta_squared` reusing `core.statistics`.

## [2.6.0] - 2026-12-19

### Added
- **`option_kernel.core.stationarity`**: Fixed-width binomial fractional differentiation (`fractional_weights`, `fractional_difference`, `search_min_stationary_d` reusing `core.linalg.correlation_matrix`), Augmented Dickey-Fuller (`adf_test` with attributed `MacKinnon (1994, 2010)` critical values), Phillips-Shi-Yu supremum ADF (`sadf`, `simulate_sadf_critical_values`), and Brown-Durbin-Evans `cusum_of_squares` scaled by `sqrt(n / 2)` effective steps.
- **`option_kernel.core.timevarying`**: Recursive Least Squares with optional geometric forgetting and standardized one-step-ahead recursive residuals (`recursive_least_squares`), Brown-Durbin-Evans CUSUM of recursive residuals with empirical size verification (`constancy_from_residuals`, `coefficients_are_constant`, `simulate_constancy_size`), and dual level+dispersion `parameter_break_scan` reusing `core.linalg`, `core.statistics`, and `core.stationarity`.
- **`docs/architecture/12-stationarity-labeling-and-online-monitoring.md`**: Architecture spec covering the `v2.6` → `v2.8` releases.

## [2.5.0] - 2026-12-19

### Added
- **`option_kernel.core.hedge_eval`**: Delta-hedging policy evaluation harness with provenance-tagged `HedgePathSet` (`observed_paths`, `simulate_gbm_paths`), three-point proportional friction P&L (`hedged_short_call_pnl`), common-target policies (`never_hedge`, `delta_hedge`, `banded_hedge` with hysteresis + critical retrigger + `latched_steps`, `single_threshold_hedge`), empirical VaR/CVaR + Rockafellar-Uryasev `oce_cvar` + paired-bootstrap `compare_cvar`, implied no-trade `inaction_profile`, and split-sample best-of-N `band_sweep` reusing `core.pricing.norm_cdf` and `core.statistics.quantile`.
- **`option_kernel.core.vol_forecast`**: Volatility forecast verification with strictly forward realized variance & Andersen-Bollerslev `variance_r2_ceiling`, Patton (2011) robust variance losses (`QLIKE`, `MSE_VARIANCE`) vs. `MSE_VOLATILITY`, Mincer-Zarnowitz unbiasedness & reaction slope with HAC standard errors (`assess_calibration`), and Harvey-Leybourne-Newbold-adjusted Diebold-Mariano comparison (`compare_forecasts`), reusing `core.linalg.ordinary_least_squares`, `core.sharpe_evidence.newey_west_standard_error`, and `core.statistics.{all_squarable, sample_mean}`.

## [2.4.0] - 2026-12-19

### Added
- **`option_kernel.core.conformal`**: Exact split-conformal quantile (`ceil((n + 1)(1 - alpha))`, returning `+inf` when uncertifiable), difficulty-normalized nonconformity scores, Wilson score empirical/conditional coverage diagnostics, Mondrian group-conditional calibration with pooled fallback, and inverse-width position sizing with actionability floor (`nonconformity_scores`, `conformal_quantile`, `prediction_interval`, `wilson_interval`, `measure_coverage`, `measure_conditional_coverage`, `calibrate_by_group`, `size_from_interval`, `median_half_width`).
- **`option_kernel.core.calibration`**: Murphy (1973) Brier score decomposition (`Brier = Reliability - Resolution + Uncertainty` with explicit grid residual) and count-weighted reliability curve / ECE / direction diagnostics (`brier_decomposition`, `reliability_curve`, `sample_fault`).

## [2.3.0] - 2026-12-19

### Added
- **`option_kernel.core.cpcv`**: Contiguous time-block partitioning, per-group inclusive-span label purging & asymmetric embargo reporting pre-purge `leaked_count`, deterministic `C(N, k)` CPCV split generation, and bijective backtest path assembly (`partition_contiguous`, `count_label_leakage`, `purge_train_indices`, `path_count`, `build_cpcv_plan`, `assemble_paths`).
- **`option_kernel.core.sharpe_evidence`**: Typed native-unit `SharpeObservation` (`native_sharpe`, `annualized_sharpe`, `excess_kurtosis_from_raw`), `EvidenceProvenance` (`TrialCountSource`, `VarianceTrialsSource`), Bartlett-kernel Newey-West HAC (`newey_west_standard_error`), `BAILEY_2014` & autocorrelation-corrected `LOPEZ_DE_PRADO_2025` Sharpe variance with tabulated `VARIANCE_RESCALING_FACTORS`, CSCV `compute_pbo`, `minimum_track_record_length`, `probabilistic_sharpe`/`probabilistic_sharpe_from_series`, and unit-safe `deflated_sharpe_observed` reusing `core.pricing.norm_cdf`, `core.statistics`, and `core.tail_risk.THRESHOLD_SOURCE_DEFAULT`.
- **`docs/architecture/11-cpcv-conformal-calibration-and-hedge-eval.md`**: Architecture spec covering the `v2.3` → `v2.5` releases.

## [2.2.0] - 2026-12-18

### Added
- **`option_kernel.core.cost_economics`**: Perold-style implementation shortfall decomposition with ULP residual proof (`implementation_shortfall`, `ImplementationShortfall`, `ShortfallSide`, `ShortfallStatus`), break-even turnover / defined-risk win rate / signal-decay cost-cliff curves (`break_even_turnover`, `break_even_win_rate`, `cost_cliff_curve`, `BreakEvenStatus`), and option elasticity spread profiling (`option_elasticity`, `elasticity_profile`, `OptionElasticity`, `ElasticityProfile`, `ElasticityStatus`), reusing `core.hedging_bands.DEFAULT_CONTRACT_MULTIPLIER`, `core.statistics.quantile`, and `core.tail_risk.THRESHOLD_SOURCE_DEFAULT`.
- **`option_kernel.core.wheel_lifecycle`**: Inventory-aware strategy family eligibility (`evaluate_inventory_aware_family_eligibility`, `EquityInventorySnapshot`, `InventoryEligibilityThresholds`, `InventoryFamilyEligibility`, `InventoryFamilyEligibilityBundle`, `InventoryFamilyKind`, `EquityInventoryReader`) and read-only CSP -> Assignment Ack -> Covered Call -> Exit Wheel lifecycle projection reusing `core.inventory_fsm.InventoryFsmState` (`WheelLifecycleStage`, `WheelLifecycleAction`, `WheelLifecycleContext`, `WheelLifecyclePlan`, `derive_wheel_lifecycle_plan`, `wheel_lifecycle_context_from_payload`).

## [2.1.0] - 2026-12-18

### Added
- **`option_kernel.core.cornish_fisher`**: Four-moment Cornish-Fisher tail quantile expansion with strict monotonicity check on `[-3.5, 3.5]` and `NON_MONOTONE_EXPANSION` refusal (`cornish_fisher_z`, `expansion_is_monotone`, `tail_quantiles`, `CornishFisherResult`, `TailMethod`, `TailStatus`).
- **`option_kernel.core.drawdown`**: Path-aware drawdown analytics measuring depth, peak-to-trough, trough-to-recovery, `is_recovered`, current underwater run, and underwater share (`drawdown_path`, `DrawdownPath`, `DrawdownStatus`).
- **`option_kernel.core.tail_risk`**: Symbol-relative scenario severity, sigma-anchored shock inversion, and monotone-verified reverse stress bisection reusing `core.tail_validation.TailSide` (`SeverityPolicy`, `SeverityThresholds`, `ScenarioSeverity`, `scenario_severity`, `sigma_anchored_scenario`, `reverse_stress`, `ReverseStressResult`, `ReverseStatus`).
- **`option_kernel.core.var_regime_tail`**: Point-in-time volatility-regime-conditional VaR/CVaR and breach-coverage decomposition (`calm` / `normal` / `stressed` terciles vs. `pooled`) reusing `core.var_bootstrap`, `core.statistics`, and `core.tail_validation.coverage_report` (`RegimeTailPolicy`, `RegimeConditionalTailResult`, `compute_regime_conditional_tail`, `daily_bar_closes`, `return_panel_from_daily_bars`).

## [2.0.0] - 2026-12-18

### Added
- **`option_kernel.core.linalg`**: Pure-Python Pearson `correlation_matrix`, cyclic Jacobi `symmetric_eigendecomposition`/`symmetric_eigenvalues`, partial-pivot Gauss-Jordan `solve_with_inverse_diagonal`/`invert_matrix`, `ordinary_least_squares`, scale-invariant standardized `ridge_regression`, and `coefficient_of_determination`.
- **`option_kernel.core.effective_trials`**: Deliberately separated spectral-entropy effective independent trial count (`effective_number_of_trials` / `K_eff`) and iterated Marchenko-Pastur RMT factor count (`marchenko_pastur_signal_factors`, `marchenko_pastur_edge`).
- **`option_kernel.core.covariance`**: Analytic Ledoit-Wolf (2004) constant-correlation shrinkage estimator reporting `shrinkage_intensity`, `sample_matrix`, spectrum, and MP signal count (`shrink_correlation`, `ShrunkCorrelation`, `CorrelationStatus`).
- **`option_kernel.core.hrp`**: Canonical López de Prado (2016) Hierarchical Risk Parity recursive bisection reusing `core.clustering.build_correlation_tree` (`hrp_weights`, `HrpAllocation`, `HrpStatus`).
- **`option_kernel.core.factor_correlation`**: Two-stage point-in-time PCA `k`-factor correlation model with Ledoit-Wolf shrinkage, Marchenko-Pastur truncation, SHA-256 content hash, split-half eigenvector cosine stability, PSD check, and intermediate matrices for residual screening (`Eigenportfolio`, `FactorCorrelationFit`, `FactorCorrelationStatus`, `fit_factor_correlation`, `unavailable_factor_correlation_fit`).
- **`docs/architecture/10-spectral-risk-tail-analytics-and-wheel.md`**: Architecture spec covering the `v2.0` → `v2.2` releases.

## [1.9.0] - 2026-12-18

### Added
- **`option_kernel.core.spot_jump`**: Pure-function intraday spot-jump severity classifier and batch `should_recompute_stress` trigger (`SpotPriceSample`, `SpotJumpThresholds`, `SpotJumpResult`, `SpotJumpBatchResult`, `evaluate_intraday_spot_jump`, `evaluate_intraday_spot_jump_batch`).
- **`option_kernel.core.inventory_fsm`**: Pure post-assignment inventory finite-state machine enforcing explicit delivery/ack/escalation/exit/auto-merge transitions and terminal states (`InventoryFsmState`, `InventoryFsmEvent`, `InventoryFsmTransition`, `allowed_transitions`, `validate_transition`, `apply_transition`, `is_escalated`, `is_auto_merge_due`).
- **`option_kernel.core.clustering`**: Pure-Python average-linkage hierarchical clustering over `sqrt(0.5 * (1 - rho))` correlation distance with HRP quasi-diagonal leaf ordering and count-based cuts (`ClusteringStatus`, `Merge`, `CorrelationTree`, `correlation_distance`, `build_correlation_tree`).
- **`option_kernel.core.correlation_network`**: Zero-`networkx` Prim minimum spanning tree, degree, Brandes hop-unweighted betweenness, Wasserman-Faust closeness, bounded synchronous shock diffusion, and dollar-delta contagion pricing (`NetworkEdge`, `DiffusionParams`, `ShockDiffusion`, `ContagionReading`, `CorrelationNetworkReading`, `minimum_spanning_tree`, `betweenness_centrality`, `closeness_centrality`, `shock_diffusion`, `price_contagion`, `book_correlation_network`).

## [1.8.0] - 2026-12-18

### Added
- **`option_kernel.core.returns`**: Multi-asset calendar-intersected log-return alignment reporting union coverage and dropped dates with mandatory `min_observations` (`align_log_returns`, `AlignedReturns`, `ReturnsStatus`).
- **`option_kernel.core.bootstrap`**: Politis & Romano (1994) stationary bootstrap with circular wraparound and White's Reality Check (2000) reusing `core.statistics.{quantile, sample_mean}` (`stationary_bootstrap_indices`, `default_block_size`, `whites_reality_check`, `RealityCheckResult`, `RealityCheckStatus`).
- **`option_kernel.core.var_bootstrap`**: Row-wise stationary-bootstrap delta-gamma VaR/CVaR preserving cross-sectional co-movement and multi-session log compounding via `math.expm1` (`ReturnPanel`, `BootstrapVarResult`, `BootstrapVarStatus`, `return_panel_from_prices`, `bootstrap_portfolio_var`).
- **`option_kernel.core.var_engine`**: Parametric `delta_normal`, `delta_gamma`, and `historical_bootstrap` VaR/CVaR engine plus signed Euler percentage variance risk contributions, reusing `core.statistics.normal_ppf` and `core.pricing.norm_pdf` (`PortfolioGreekExposure`, `VarConfig`, `VarResult`, `VarStatus`, `VarMethod`, `compute_parametric_var`, `risk_contributions`).
- **`option_kernel.core.portfolio_greeks`**: Broker-neutral per-underlying exposure aggregator weighting annualized implied volatilities by `|vega$|` with explicit vol provenance and skip reasons (`PositionGreekSample`, `DailyVolSource`, `ExposureSkipReason`, `PortfolioGreekExposureBuild`, `aggregate_portfolio_greek_exposures`).

## [1.7.0] - 2026-12-18

### Added
- **`option_kernel.core.fill_probability`**: Unregularized Newton-Raphson (IRLS) logistic MLE with explicit singular-Fisher detection, Peduzzi minority-class events-per-variable floor (`EPV >= 10`), standard errors, z-scores, and McFadden R² (`fit_logistic`, `sigmoid`, `LogisticFit`, `FitDiagnostics`).
- **`option_kernel.core.tca`**: Square-root market impact model (`Impact = sigma * eta * sqrt(Q/V)`) requiring `measured:` / `stated:` provenance, paired with split-invariant `TimestampParticipationLedger` telescoping clip participation to match undivided order impact (`option_participation`, `square_root_impact`, `TimestampParticipationLedger`).
- **`option_kernel.core.overnight_gap`**: Overnight-gap vs. diffusive intraday Variance Risk Premium decomposition with strict per-symbol provenance and zero default share fallback (`gap_adjusted_premium`, `GapAdjustedPremium`, `GapAdjustedPremiumStatus`, `PREMIUM_NOT_SUPPLIED`).

## [1.6.0] - 2026-12-18

### Added
- **`option_kernel.core.statistics`**: Acklam+Halley-refined `normal_ppf` (reusing `core.pricing.{norm_cdf, norm_pdf}`), linear `quantile`, overflow-safe `all_squarable`, `sample_mean`, `sample_variance`, `sample_skewness`, `sample_excess_kurtosis`, `welch_z`, and Bailey–López de Prado `deflated_sharpe_ratio` (DSR/PSR probability).
- **`option_kernel.core.tail_validation`**: Kupiec POF + Christoffersen Markov independence & conditional-coverage backtest (`coverage_report`, `chi_square_survival`) plus Fissler–Ziegel 0-homogeneous `FZ0` and Tail-GAN `S_quant` jointly elicitable `(VaR, ES)` scoring and cross-method ranking (`joint_var_es_score`, `joint_var_es_score_total`, `rank_joint_var_es_scores`).
- **`option_kernel.core.hedging_bands`**: Whalley & Wilmott (1997) asymptotic no-transaction delta-hedging band (`whalley_wilmott_band`, `cost_rate_from_round_trip_dollars`, `compare_to_flat_band`) with unit-bearing fields and typed refusals on missing/zero gamma or cost.

## [1.5.0] - 2026-12-18

### Added
- **`option_kernel.core.heston`**: Albrecher et al. (2006) "little trap" stabilized Heston (1993) semi-analytic European call/put pricer (put-call parity) and safeguarded Newton-Raphson BSM implied-volatility inversion reusing `core.pricing.{norm_cdf, norm_pdf}` (`HestonParameters`, `HestonPricingConfig`, `HestonPriceResult`, `HestonPricingStatus`, `compute_heston_call_price`, `compute_heston_put_price`, `compute_heston_implied_vol`).
- **`option_kernel.core.heston_calibration`**: Pure-Python Nelder-Mead simplex surface calibrator using inverse-`tanh` box constraints and configurable Feller soft penalty (`2*kappa*theta >= sigma_v^2`) (`calibrate_heston_parameters`, `heston_feller_margin`, `HestonCalibrationResult`).
- **`option_kernel.core.heston_residual`**: Per-`(symbol, expiry_label)` Heston vs. SVI vs. Market basis-point residual aggregator preserving skipped-only coverage buckets (`aggregate_heston_residual`, `HestonResidualSummary`).
- **`option_kernel.core.heston_simulation`**: Full-truncation Euler stochastic-volatility path simulator reporting `FellerStatus`, truncation fraction, and minimum variance (`generate_heston_paths`, `HestonPathDraw`, `FellerStatus`).

## [1.4.0] - 2026-12-18

### Added
- **`option_kernel.core.rate_curve`**: Pure-function linear yield-curve interpolation with flat edge clamping, duplicate/invalid knot handling, and typed provenance (`RateCurveSource`, `RateCurveKnot`, `RateCurveInterpolation`, `compute_rate_curve_interpolation`).
- **`option_kernel.core.early_exercise`**: Boundary-distance early-exercise probability estimator reusing `OptionRight` with explicit fallback provenance (`EarlyExerciseSource`, `EarlyExerciseInput`, `EarlyExerciseProbability`, `evaluate_early_exercise_probability`).
- **`option_kernel.core.svi`**: Gatheral raw SVI total-variance calibration with variance-scaled tolerance, Gatheral-Jacquier butterfly factor `g(k)`, `relative_rmse` fit quality separation, and Simpson-integrated risk-neutral return-bucket distributions reusing `simpson_integrate` (`SVIConfig`, `SVICalibration`, `ReturnBucket`, `ImpliedOutcomeDistribution`, `evaluate_svi`, `svi_density_g`, `calibrate_svi`, `implied_density`, `implied_outcome_distribution`, `symmetric_return_buckets`).
- **`option_kernel.core.conditional_vol`**: Pure-Python GARCH(1,1) and EGARCH(1,1) coordinate-descent MLE estimators with shock half-life provenance, solver lattice-pinning diagnostics, and martingale path generators (`GarchConfig`, `GarchVolatility`, `EgarchConfig`, `EgarchVolatility`, `compute_garch_volatility`, `garch_shock_half_life_days`, `garch_persistence_is_solver_pinned`, `generate_garch_paths`, `compute_egarch_volatility`, `generate_egarch_paths`).

## [1.3.0] - 2026-12-18

- Added scalar and optional array CRR pricing, exercise boundaries and relative bump Greeks. Preserved missing vanna in IV-jump projections.
- Exposed four decision stages and one blocking rule for A–G gates. Added pure delivery, severity, spread hysteresis and exit arbitration helpers.
- Unified contract symbols, duplicate detection and position drift classification across adapters. Kept economic validation separate from identity matching.

## [1.2.0] - 2026-12-18

### Added
- **`option_kernel.core.pricing`**:
  - Extracted shared `norm_cdf`, `norm_pdf`, `merton_d1_d2`, `merton_rho_per_1pct`, `merton_vega_per_volatility`, `RawMertonPricing`, and `compute_raw_merton_pricing` (`black_scholes_price` now delegates cleanly to it without duplicating closed-form terms).
- **`option_kernel.core.iv_solver`**:
  - Shared `european_price_bounds`, `raw_iv_bound_violation`, `next_iv_probe`, `RawIvSolveStatus`, `RawIvSolution`, and safeguarded IEEE-754 float `solve_raw_implied_volatility` (accepting optional custom `price_fn` evaluators alongside zero-allocation Merton closed-form inversion).
- **`option_kernel.core.greeks`**:
  - Unified normal helpers onto `core.pricing`, added exception-raising convenience helpers `compute_vanna` and `compute_vomma` (backed by `compute_raw_secondary_greeks`), and extracted IV-jump delta reprojection primitives (`IvJumpEvent`, `VannaReprojectedDelta`, `VannaPositionLike`, `reproject_delta_on_iv_jump`).
- **`option_kernel.core.volatility`**:
  - Pure-float OHLC realized-volatility family (`OhlcBarLike`, `trim_bars_to_window`, `sample_variance`, `bar_return_components`, `close_to_close_volatility`, `parkinson_volatility`, `garman_klass_volatility`, `rogers_satchell_volatility`, `yang_zhang_float_volatility`, `ewma_volatility`).
  - Exact overnight vs. intraday variance decomposition with Lee–Mykland jump scan (`VarianceDecompositionStatus`, `JumpScanStatus`, `VarianceDecomposition`, `decompose_realized_variance`) and composite Simpson quadrature (`simpson_integrate`).

## [1.1.0] - 2026-12-18

### Added
- **`option_kernel.core.greeks`**:
  - `RawSecondaryGreeks` and `compute_raw_secondary_greeks` exposing IEEE-754 full-precision `d1`, `d2`, and all nine Merton second/third-order Greeks (`compute_secondary_greeks` now delegates cleanly to it).
  - Scalar dollar-Greeks helpers (`scalar_cash_delta_dollars`, `scalar_gamma_dollars`, `scalar_gamma_dollars_1pct`, `scalar_theta_dollars`, `scalar_vega_dollars`) unifying `per_unit_vol` and `per_1pct_vol` conversions.
- **`option_kernel.core.volatility`**:
  - Lee-Mykland (2008) jump-detection primitives (`LEE_MYKLAND_MU_ONE`, `MIN_BIPOWER_OBSERVATIONS`, `LeeMyklandDiagnostic`, `price_log_returns`, `bipower_scale`, `lee_mykland_critical_value`, `classify_lee_mykland_return`).
  - Direct-projection OLS Corsi HAR-RV forecaster & normal-equation provenance verifier (`HarRvStatus`, `HarRvCoefficients`, `HarRvDirectForecast`, `HarRvProvenanceStatus`, `HarRvProvenanceCheck`, `daily_realized_variance_from_closes`, `min_har_training_rows`, `required_har_observations`, `fit_har_rv_ols`, `forecast_har_rv_direct`, `verify_har_rv_forward_projection`).

## [1.0.0] - 2026-12-18

### Added
- **Zero-dependency CLI (`option_kernel.cli`)**: `option-kernel version`, `stress`, `replay`, and `audit` supporting both `--input <file.json>` and built-in `--demo` fixtures.
- **Production Optional Adapters**:
  - `option_kernel.runtime.adapters.alpaca.AlpacaOptionsBrokerAdapter` (plus `[alpaca]` extra) with OCC option parsing and paper-only safety fence (`allow_live_trading=False` default).
  - `option_kernel.runtime.adapters.ibkr.IbkrOptionsBrokerAdapter` (plus `[ibkr]` extra) with multi-leg combo payloads and paper-port safety fence (`4002`, `7497`).
  - `option_kernel.agent.openai_client.OpenAISDKStructuredClient` (plus `[openai]` extra) implementing `StructuredOutputClient` against OpenAI Responses API.
  - Shared OCC option symbol parser/formatter (`parse_occ_option_symbol`, `format_occ_option_symbol`).
- **PyPI Trusted Publishing** (`.github/workflows/publish.yml`) triggered on GitHub Releases.

## [0.8.0] - 2026-12-18

### Added
- `option_kernel.core.lifecycle_policy`: whole-structure conservative natural exit valuation vs. `RESIDUAL_BROKEN_LEG` fallback, triple-barrier evaluation with explicit `BarrierBasis` denominators and immutable `ThesisLineage.opened_at` clock, 16:00 ET session invalidation cooldown, honest roll accounting, and single-executor `ExitArbiter`.

## [0.7.0] - 2026-12-18

### Added
- `option_kernel.core.microstructure`: hysteresis spread-state classifier with explicit `NO_PRIOR_BASELINE` delta tracking, multi-leg liquidity envelope sizing, backward deadline limit-pricing ladder, and CFA Implementation Shortfall / fill markout attribution.

## [0.6.0] - 2026-12-18

### Added
- `option_kernel.core.structures`: canonical multi-leg structure factory (`BULL_CALL_DEBIT`, `BEAR_PUT_DEBIT`, `BULL_PUT_CREDIT`, `BEAR_CALL_CREDIT`, `IRON_CONDOR`, `IRON_BUTTERFLY`, `CALENDAR_SPREAD`), synthetic natural crossing friction, and planned-horizon `(spot_shock, iv_shock)` valuation matrices.
- `option_kernel.core.cascade`: post-assignment buying-power cascade simulator and naked paired-long-leg detection.
- `option_kernel.core.allocator`: monotone `DailyLossLatch` and arrival-order-invariant `CapitalAllocator` with factor correlation penalty.

## [0.5.0] - 2026-12-18

### Added
- Institutional pure-Python math layer: typed `IvSolution` solver with no-arbitrage bound diagnostics (`core/iv_solver.py`), CRR American discrete-dividend pricer (`core/american.py`), all 9 closed-form Merton higher-order Greeks + portfolio Dollar-Greeks (`core/greeks.py`), and Breeden-Litzenberger implied distribution + Yang-Zhang / HAR-RV / VRP volatility decomposition (`core/volatility.py`).

## [0.4.0] - 2026-12-18

### Added
- Asynchronous Class E/F `ShadowLedger` (`runtime/shadow_ledger.py`) and zero-dependency `OpenAIStructuredAdvisor` (`agent/openai_adapter.py`) with strict JSON Schema and fail-safe `NO_TRADE` degradation.

## [0.3.0] - 2026-12-18

### Added
- Late-fill & cancel-race `ReconciliationEngine` (`core/reconciliation.py`), narrow `BrokerAdapter` protocol, zero-Docker `InMemoryPaperBroker`, and `ExecutionController` (`runtime/broker.py`).

## [0.2.0] - 2026-12-18

### Added
- Pure-Python Black-Scholes pricing (`core/pricing.py`), correlated multi-underlying `ScenarioStressEngine` (`core/stress.py`), `EarlyAssignmentMonitor` (`core/assignment.py`), and deterministic `ReplayHarness` (`runtime/replay.py`).

## [0.1.0] - 2026-12-18

### Added
- Initial kernel foundation: `Measured[T]`, Gate Taxonomy A–G (`GateEngine`), `AccountRiskGate` with Reduce-Only Exit Immunity, `ExecutionSafetyGate`, `PositionGroup`, `ExecutorLeaseRegistry`, and 4-stage `DecisionPipeline`.
