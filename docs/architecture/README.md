# Architecture Documentation

This directory holds the **current-state** v1 architectural design of `option-kernel`. Each document focuses on one core boundary and stays concise by design.

| # | Document | Focus |
|---|---|---|
| 00 | [Overview & Hard-Won Lessons](00-overview-and-lessons.md) | Why `option-kernel` was built from scratch, what failed in production autonomous options systems, and the anti-bloat principles enforced here |
| 01 | [Survive → Consistent → Profit](01-survive-consistent-profit.md) | Account-wide risk budgeting, in-flight & assignment obligations, three-valued `pass / fail / unknown` semantics, and reduce-only exit immunity |
| 02 | [Gate Taxonomy (A–G) & 4-Stage Pipeline](02-gate-taxonomy-and-pipeline.md) | The 7 gate classes, synchronous vs. non-blocking enforcement, and the 4-stage decision pipeline |
| 03 | [Lifecycle, Multi-Leg Truth & Reconciliation](03-lifecycle-and-reconciliation.md) | Thesis lineage, intact spread vs. broken/residual leg truth, late fills, and single active executor leases |
| 04 | [Deterministic Kernel × LLM Boundary](04-deterministic-kernel-and-llm-boundary.md) | Compact typed packets, strict Pydantic enums/schemas, deterministic provenance, and zero free-text regex guards |
| 05 | [Roadmap & Module Boundaries](05-roadmap-and-module-boundaries.md) | Package layout (`core` / `agent` / `runtime`), zero-Docker local loop, and v0.1 → v2.5 milestones |
| 06 | [Institutional Options Math & Volatility](06-institutional-options-math.md) | Typed `IvSolution`, CRR American pricing w/ discrete dividends, 9 higher-order Greeks, Dollar-Greeks, Breeden-Litzenberger & HAR-RV/VRP |
| 07 | [Structures, Cascade & Capital Allocation](07-structures-and-capital-allocation.md) | Multi-leg structure factory & horizon P&L valuation, post-assignment BP cascade, loss latch, and order-invariant CCA |
| 08 | [Microstructure & Position Lifecycle](08-microstructure-and-position-lifecycle.md) | Spread-state classification, backward deadline scheduling, implementation shortfall, triple-barrier lifecycle & forced-exit arbiter |
| 09 | [Stochastic Vol, Surfaces & Portfolio Tail Risk](09-stochastic-vol-and-portfolio-tail-risk.md) | SVI + risk-neutral density, GARCH/EGARCH, Heston (1993) suite, VaR/CVaR/Bootstrap, spot-jump triggers, inventory FSM & correlation networks (v1.4 → v1.9) |
| 10 | [Spectral Risk, Non-Gaussian Tails, Cost Economics & Wheel](10-spectral-risk-tail-analytics-and-wheel.md) | Jacobi linalg, `K_eff` vs. Marchenko–Pastur, Ledoit–Wolf shrinkage, HRP, `k`-factor PCA, Cornish–Fisher/reverse stress/regime VaR, cost economics & Wheel projection (v2.0 → v2.2) |
| 11 | [CPCV, Conformal Prediction, Calibration & Hedge Evaluation](11-cpcv-conformal-calibration-and-hedge-eval.md) | Purged CPCV, PBO, typed Sharpe units/PSR/MinTRL, Mondrian conformal & Brier decomposition, delta-hedging policy sweeps & vol forecast verification (v2.3 → v2.5) |
| 12 | [Stationarity, Labeling, Multiplicity & Online Monitoring](12-stationarity-labeling-and-online-monitoring.md) | Fixed-width fractional diff, ADF/SADF/CUSUM², RLS & dual parameter-break scan, triple-barrier labeling/uniqueness/CUSUM sampling, Rademacher multiplicity & online drift monitors (v2.6 → v2.8) |
