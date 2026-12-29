# option-kernel

**The deterministic safety kernel, account-wide risk gate engine, and typed AI-agent runtime for US equity options trading.**

[![CI](https://github.com/dsx1986/option-kernel/actions/workflows/ci.yml/badge.svg)](https://github.com/dsx1986/option-kernel/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL_3.0-blue.svg)](LICENSE)
[![Typing: Pyright Strict](https://img.shields.io/badge/typing-pyright%20strict-brightgreen.svg)](pyproject.toml)

---

## Why `option-kernel` Exists

Most open-source trading frameworks treat options like stocks—evaluating one signal at a time, coercing missing Greeks or open interest to `0`, scattering risk checks across ten layers, and letting LLM agents emit free-form text parsed by fragile regexes.

On the other extreme, production autonomous options systems often collapse under **meta-governance bloat**: dozens of Docker services, hundreds of database tables, competing execution engines, and audit/metadata checks that accidentally kill valid risk-reducing exits.

`option-kernel` distills hard-won production lessons from operating autonomous multi-leg US options trading systems into a **small, strongly typed, zero-bloat Python kernel**:

- **Event variance** — [Forward ATM quote bands and isolated jump estimates](docs/architecture/06-institutional-options-math.md#5-forward-atm-and-isolated-jumps) expose uncertainty before returning a standard deviation.
- **Zero heavy dependencies in `option_kernel.core`** — pure Python + Pydantic v2; runs locally with `uv run pytest` and zero Docker containers.
- **Survive → Consistent → Profit** — every order is evaluated against the **entire account** (open positions + in-flight orders + expiration/assignment obligations), never in isolation.
- **Formal Gate Taxonomy (A–G)** — structurally guarantees that **only Class A (account risk), Class B (execution correctness), and broker-unenforced Class C** can synchronously reject an order. Missing data degrades explicitly to `unknown` (Class D); strategy opinions (Class E) and audit/metadata checks (Class G) can **never** kill a valid trade or block an exit.
- **Reduce-Only Exit Immunity** — verified risk-reducing exits are never blocked by entry risk caps, strategy cooldowns, or LLM failures.
- **Intact Spread vs. Broken/Residual Leg Truth** — separates whole-spread valuation from broken-leg/residual-leg exposure, late fills, and single-executor ownership.
- **Deterministic Kernel × Strict Schema LLM Boundary** — deterministic code owns all math, Greeks aggregation, risk limits, sizing, and broker payloads; AI agents receive compact typed fact packets and output strict Pydantic enums/schemas only.

---

## Shared decision primitives

Use `GateClass.stage` for responsibility and `may_synchronously_block` for the order verdict. A missing citation stays in the audit trail. Assignment delivery, spread hysteresis and exit arbitration are available as pure functions for replay and online decisions. The American tree exposes the same exercise boundary and bump calculations to scalar and optional array callers.

Use `canonical_leg_symbol` for contract identity and `duplicate_leg_symbols` before submission. `combo_contract_set` matches inventory only. Order idempotency also needs side, ratio and quantity. `position_drift_kind` classifies observed differences without placing an order or changing the ledger.

## Architecture

```mermaid
flowchart LR
    M["Market & Account Snapshot<br/>(Positions + In-Flight + Quotes)"] --> S1["Stage 1: DataReady (Class D)<br/>Explicit pass / fail / unknown<br/>Never coerce missing to 0"]
    S1 --> S2["Stage 2: StrategySelect (Class E)<br/>Deterministic rules or<br/>Strict-Schema LLM Agent"]
    S2 --> S3["Stage 3: AccountRiskGate (Class A)<br/>Account-wide exposure & caps<br/>Reduce-only exit immunity"]
    S3 --> S4["Stage 4: ExecutionSafetyGate (Class B)<br/>Quote freshness, leg integrity,<br/>Idempotency & broken-leg guard"]
    S4 --> E["Broker / Paper Adapter<br/>Single Active Executor Lease"]
    S1 -.-> G["Async Audit & Telemetry (Class G)<br/>Never blocks order path"]
    S2 -.-> G
    S3 -.-> G
    S4 -.-> G
```

### Layered Package Boundaries

| Layer | Module | Dependencies | Responsibility |
|---|---|---|---|
| **Core Kernel** | `option_kernel.core` | `pydantic` only | Domain types, three-valued `Measured[T]`, Gate Taxonomy A–G engine, AccountRiskGate, ExecutionSafetyGate, PositionGroup & ThesisLineage lifecycle |
| **Agent Boundary** | `option_kernel.agent` | `option_kernel.core` | Compact typed context packets and strict-schema `AgentDecisionPacket` contracts (zero free-text regex parsing) |
| **Runtime** | `option_kernel.runtime` | `option_kernel.core`, `agent` | Composable 4-stage `DecisionPipeline`, in-memory paper/replay sandbox, and future broker adapters |

---

## Gate Taxonomy (A–G)

Every check in `option-kernel` must declare its `GateClass`. The `GateEngine` enforces this contract at runtime:

| Class | Protects Against | Can Synchronously Block? | On Failure / Missing Data |
|---|---|---|---|
| **A — Account Risk** | Loss beyond budget, concentration, Greeks/margin limits, kill switch | **Yes** (hard block, never retryable) | Block risk-increasing entries; **never block verified reduce-only exits** |
| **B — Execution Safety** | Stale quote at submit, invalid legs/qty, duplicate intent, naked split-leg | **Yes** (hard block) | Reject malformed/stale/duplicate submit |
| **C — Compliance / Broker** | PDT, option approval level, broker quantity limits | **Only if broker does not enforce** | Block only when explicitly marked broker-unenforced |
| **D — Data Quality** | Unreported OI, missing IV/Greeks, feed lag | **Never directly** | Mark `unknown` & degrade; Class A decides if entry is provably safe |
| **E — Strategy Judgment** | Trade selection, playbook preference, LLM choice | **Never as platform gate** | Recorded in decision/shadow ledger |
| **F — Statistics / Promotion** | Scaling without sample size / statistical evidence | **Never single-trade block** | Sizing / tiering only |
| **G — Audit / Metadata** | Missing citation, trace receipt, telemetry lag | **Never** | Emit async alert/audit record only |

---

## Quickstart

```bash
git clone https://github.com/dsx1986/option-kernel.git
cd option-kernel
uv sync --extra dev

# Run the runnable zero-Docker paper pipeline example
uv run python examples/minimal_paper_flow.py

# Or run the zero-config CLI
uv run option-kernel version
uv run option-kernel stress --demo
uv run option-kernel replay --demo
uv run option-kernel audit --demo

# Install with optional production adapters:
# uv add "option-kernel[openai,alpaca,ibkr]"

# Run strict checks
uv run ruff check src tests examples
uv run pyright
uv run pytest
```

### Minimal Code Example

```python
from datetime import datetime, timezone
from decimal import Decimal

from option_kernel.core.execution import ExecutionSafetyConfig, ExecutionSafetyGate
from option_kernel.core.gates import GateEngine
from option_kernel.core.risk import AccountRiskConfig, AccountRiskGate
from option_kernel.core.types import (
    AccountSnapshot,
    Greeks,
    IntentPurpose,
    LegSide,
    Measured,
    OptionContract,
    OptionLeg,
    OptionRight,
    OrderIntent,
    Quote,
)
from option_kernel.runtime.pipeline import DecisionPipeline

now = datetime.now(timezone.utc)
long_call = OptionContract(
    symbol="SPY270115C00600000",
    underlying="SPY",
    expiration=now.date(),
    strike=Decimal("600"),
    right=OptionRight.CALL,
)
short_call = OptionContract(
    symbol="SPY270115C00605000",
    underlying="SPY",
    expiration=now.date(),
    strike=Decimal("605"),
    right=OptionRight.CALL,
)

intent = OrderIntent(
    intent_id="intent-spy-debit-001",
    thesis_id="thesis-spy-trend-01",
    purpose=IntentPurpose.OPEN_RISK,
    legs=(
        OptionLeg(contract=long_call, side=LegSide.BUY_TO_OPEN, quantity=1),
        OptionLeg(contract=short_call, side=LegSide.SELL_TO_OPEN, quantity=1),
    ),
    limit_price=Decimal("2.10"),
    max_defined_loss=Decimal("210"),
    created_at=now,
)

account = AccountSnapshot(
    account_id="paper-01",
    as_of=now,
    net_liquidation=Decimal("25000"),
    available_cash=Decimal("18000"),
    buying_power=Decimal("18000"),
    positions=(),
    in_flight_orders=(),
    portfolio_greeks=Measured.known(Greeks(delta=Decimal("0"), gamma=Decimal("0"), theta=Decimal("0"), vega=Decimal("0"))),
)

quotes = {
    long_call.symbol: Quote(bid=Decimal("5.00"), ask=Decimal("5.10"), as_of=now, open_interest=Measured.known(1200)),
    short_call.symbol: Quote(bid=Decimal("2.90"), ask=Decimal("3.00"), as_of=now, open_interest=Measured.known(950)),
}

pipeline = DecisionPipeline(
    gate_engine=GateEngine(),
    risk_gate=AccountRiskGate(AccountRiskConfig(max_account_risk_pct=Decimal("0.05"))),
    execution_gate=ExecutionSafetyGate(ExecutionSafetyConfig(max_quote_age_seconds=15)),
)

result = pipeline.evaluate(intent=intent, account=account, quotes=quotes, now=now)
print(result.approved, result.blocking_reasons)
```

---

## Architecture & Design Documentation

Start with the v1 design documents in [`docs/architecture/`](docs/architecture/README.md):

1. [00 — Overview & Hard-Won Lessons](docs/architecture/00-overview-and-lessons.md): Why `option-kernel` exists and the anti-bloat principles behind it.
2. [01 — Survive → Consistent → Profit](docs/architecture/01-survive-consistent-profit.md): Account-wide risk modeling, `unknown` truth semantics, and reduce-only immunity.
3. [02 — Gate Taxonomy (A–G) & 4-Stage Pipeline](docs/architecture/02-gate-taxonomy-and-pipeline.md): Separating hard safety gates from data degradation, strategy, and audit.
4. [03 — Lifecycle, Multi-Leg Truth & Reconciliation](docs/architecture/03-lifecycle-and-reconciliation.md): Thesis lineage, intact spread vs. broken-leg detection, late fills, and executor leases.
5. [04 — Deterministic Kernel × LLM Boundary](docs/architecture/04-deterministic-kernel-and-llm-boundary.md): Strict schema contracts and deterministic provenance without regex guards.
6. [05 — Roadmap & Module Boundaries](docs/architecture/05-roadmap-and-module-boundaries.md): Packaging boundaries and v0.1 → v2.8 milestones.
7. [06 — Institutional Options Math & Volatility](docs/architecture/06-institutional-options-math.md): Typed IV solver, CRR American discrete-dividend pricer, 9 higher-order Greeks, Dollar-Greeks, Breeden-Litzenberger & HAR-RV/VRP.
8. [07 — Structures, Assignment Cascade & Capital Allocation](docs/architecture/07-structures-and-capital-allocation.md): Canonical multi-leg factory, horizon P&L valuation, BP cascade, loss latch & order-invariant CCA.
9. [08 — Microstructure & Position Lifecycle](docs/architecture/08-microstructure-and-position-lifecycle.md): Spread-state classification, backward deadline ladders, implementation shortfall, triple-barrier lifecycle & forced-exit arbiter.
10. [09 — Stochastic Vol, Surfaces & Portfolio Tail Risk](docs/architecture/09-stochastic-vol-and-portfolio-tail-risk.md): SVI, GARCH/EGARCH, Heston (1993) suite, VaR/CVaR/Bootstrap, spot jumps, inventory FSM & correlation networks.
11. [10 — Spectral Risk, Non-Gaussian Tails, Cost Economics & Wheel](docs/architecture/10-spectral-risk-tail-analytics-and-wheel.md): Jacobi linalg, Marchenko–Pastur RMT, Ledoit–Wolf shrinkage, HRP, `k`-factor PCA, Cornish–Fisher/reverse stress/regime VaR, cost economics & Wheel projection (v2.0 → v2.2).
12. [11 — CPCV, Conformal Prediction, Calibration & Hedge Evaluation](docs/architecture/11-cpcv-conformal-calibration-and-hedge-eval.md): Purged CPCV, PBO, typed Sharpe units/PSR/MinTRL, Mondrian conformal & Brier decomposition, delta-hedging policy sweeps & vol forecast verification (v2.3 → v2.5).
13. [12 — Stationarity, Labeling, Multiplicity & Online Monitoring](docs/architecture/12-stationarity-labeling-and-online-monitoring.md): Fractional differentiation, ADF/SADF/CUSUM², RLS & dual parameter-break scan, triple-barrier labeling/uniqueness/CUSUM sampling, Rademacher multiplicity & online drift monitors (v2.6 → v2.8).

---

## Roadmap

- **v0.1 (Released):** Core domain types, three-valued `Measured[T]`, Gate Taxonomy A–G runtime engine, AccountRiskGate with reduce-only immunity, ExecutionSafetyGate, PositionGroup intact/broken-leg classifier, strict-schema Agent contracts, 4-stage pipeline, and runnable paper example.
- **v0.2 (Released):** Pure-Python Black-Scholes-Merton pricing (`core/pricing.py`), multi-underlying correlated `ScenarioStressEngine` (`core/stress.py`) integrated into `AccountRiskGate`, dividend & early-assignment coverage monitor (`core/assignment.py` distinguishing `CHECKED_CLEAR` / `UNCHECKED` / `RISK_DETECTED`), and deterministic `ReplayHarness` (`runtime/replay.py`).
- **v0.3 (Released):** Late-fill & cancel-race `ReconciliationEngine` (`core/reconciliation.py`), narrow `BrokerAdapter` protocol, zero-Docker `InMemoryPaperBroker`, and `ExecutionController` (`runtime/broker.py`) integrating single-executor leases, idempotency, and broker position drift checks.
- **v0.4 (Released):** Asynchronous Class E/F `ShadowLedger` (`runtime/shadow_ledger.py`) comparing net-of-cost edge against no-trade and naive baselines, zero-dependency `OpenAIStructuredAdvisor` (`agent/openai_adapter.py`) with strict JSON Schema + deterministic provenance + fail-safe `NO_TRADE` degradation, and CI wheel/sdist build verification.
- **v0.5 (Released):** Institutional pure-Python math layer — typed `IvSolution` solver with arbitrage-bound diagnostics, CRR American discrete-dividend pricer, all 9 higher-order Merton Greeks + portfolio Dollar-Greeks, Breeden-Litzenberger implied distribution, and Yang-Zhang / HAR-RV / VRP decomposition.
- **v0.6 (Released):** Canonical multi-leg structure factory with synthetic friction & planned-horizon P&L valuation (`core/structures.py`), post-assignment buying-power cascade simulator (`core/cascade.py`), `DailyLossLatch`, and order-invariant `CapitalAllocator` with correlation penalty (`core/allocator.py`).
- **v0.7 (Released):** Execution microstructure (`core/microstructure.py`) — hysteresis spread-state classifier with explicit `NO_PRIOR_BASELINE`, multi-leg liquidity envelope sizing, backward deadline limit-pricing ladder, and CFA implementation shortfall / markout attribution.
- **v0.8 (Released):** Full position lifecycle & forced-exit arbiter (`core/lifecycle_policy.py`) — whole-structure conservative natural valuation vs. residual-leg fallback, triple-barrier/DTE-bucket policy with explicit `BarrierBasis`, immutable `opened_at` clock, session invalidation cooldown, honest roll accounting, and single-executor `ExitArbiter`.
- **v1.0 (Released):** Zero-config CLI (`option-kernel {version,stress,replay,audit}`), optional production adapters (`option_kernel[openai]`, `[alpaca]`, `[ibkr]`) with strict paper-only safety fences, OCC symbol utilities, PyPI OIDC Trusted Publishing workflow (`.github/workflows/publish.yml`), and `CHANGELOG.md`.
- **v1.1 (Released):** Full-precision `RawSecondaryGreeks` & shared `scalar_*_dollars` conversions (`core/greeks.py`), Lee-Mykland (2008) bipower jump test, and direct-projection OLS Corsi HAR-RV with stationarity, zero-clamp refusal, and normal-equation orthogonality provenance verification (`core/volatility.py`).
- **v1.2 (Released):** Fast float Merton pricing/IV solver (`RawMertonPricing`, `solve_raw_implied_volatility`, `european_price_bounds` in `core/pricing.py` & `core/iv_solver.py`), IV-jump delta reprojection (`core/greeks.py`), multi-estimator float OHLC realized-volatility kernels, exact overnight/intraday variance decomposition with Lee–Mykland scan, and composite Simpson integration (`core/volatility.py`).
- **v1.3 (Released):** Scalar/vectorized CRR pricing & exercise boundaries (`core/american.py`), A–G gate decision stages (`core/gates.py`), spread hysteresis & exit arbitration (`core/microstructure.py`, `core/lifecycle_policy.py`), OCC contract symbols (`core/symbols.py`), and position drift classification (`core/reconciliation.py`).
- **v1.4 (Released):** Pure-function yield-curve interpolation (`core/rate_curve.py`), boundary-distance early-exercise probability (`core/early_exercise.py`), Gatheral raw SVI with variance-scaled tolerance & Simpson-integrated return-bucket distributions (`core/svi.py`), and GARCH(1,1) / EGARCH(1,1) MLE with lattice-pinning diagnostics & martingale path generators (`core/conditional_vol.py`).
- **v1.5 (Released):** Heston (1993) / Albrecher (2006) "little trap" semi-analytic pricer, Nelder-Mead surface calibrator, Heston-vs-SVI-vs-Market bps residual validator & full-truncation Euler path simulator (`core/heston*.py`).
- **v1.6 (Released):** Acklam+Halley `normal_ppf`, sample moments, Bailey–López de Prado Deflated Sharpe Ratio (`core/statistics.py`), Kupiec POF / Christoffersen independence & Fissler–Ziegel `FZ0`/`S_quant` tail backtesting (`core/tail_validation.py`), and Whalley–Wilmott (1997) no-transaction hedging bands (`core/hedging_bands.py`).
- **v1.7 (Released):** Unregularized IRLS logistic MLE fill-probability calibration w/ Peduzzi EPV diagnostics (`core/fill_probability.py`), square-root market impact TCA w/ split-invariant `TimestampParticipationLedger` (`core/tca.py`), and overnight-gap vs. diffusive intraday VRP decomposition (`core/overnight_gap.py`).
- **v1.8 (Released):** Multi-asset aligned log returns (`core/returns.py`), stationary bootstrap & White's Reality Check (`core/bootstrap.py`), stationary-bootstrap delta-gamma VaR/CVaR (`core/var_bootstrap.py`), parametric VaR/CVaR + signed Euler risk contributions (`core/var_engine.py`), and vega-weighted portfolio Greek exposure aggregation (`core/portfolio_greeks.py`).
- **v1.9 (Released):** Intraday spot-jump severity trigger (`core/spot_jump.py`), pure post-assignment inventory FSM (`core/inventory_fsm.py`), average-linkage correlation-distance clustering (`core/clustering.py`), and zero-`networkx` MST / Brandes betweenness / closeness / synchronous shock-diffusion contagion risk (`core/correlation_network.py`).
- **v2.0 (Released):** Pure-Python Jacobi eigendecomposition (`core/linalg.py`), spectral-entropy `K_eff` vs. iterated Marchenko–Pastur RMT (`core/effective_trials.py`), Ledoit–Wolf (2004) shrinkage (`core/covariance.py`), HRP recursive bisection (`core/hrp.py`), and two-stage PCA `k`-factor correlation model (`core/factor_correlation.py`).
- **v2.1 (Released):** Cornish–Fisher expansion (`core/cornish_fisher.py`), path-aware drawdown (`core/drawdown.py`), symbol-relative severity & reverse stress testing (`core/tail_risk.py`), and volatility-regime-conditional VaR/CVaR (`core/var_regime_tail.py`).
- **v2.2 (Released):** Shortfall / breakeven / elasticity cost economics (`core/cost_economics.py`) and inventory-aware read-only Wheel lifecycle projection (`core/wheel_lifecycle.py`).
- **v2.3 (Released):** Purged & embargoed CPCV (`core/cpcv.py`) and typed Sharpe units, provenance, PBO, MinTRL, autocorrelation-corrected PSR & unit-safe DSR (`core/sharpe_evidence.py`).
- **v2.4 (Released):** Finite-sample split/Mondrian conformal prediction & sizing (`core/conformal.py`) and Murphy Brier decomposition & reliability curves (`core/calibration.py`).
- **v2.5 (Released):** Delta-hedging policy evaluator, three-point friction P&L, CVaR/inaction & split-sample band sweeps (`core/hedge_eval.py`) and Patton QLIKE/MSE, Mincer–Zarnowitz & Diebold–Mariano vol forecast verification (`core/vol_forecast.py`).
- **v2.6 (Released):** Fractional differentiation, ADF/SADF/CUSUM² (`core/stationarity.py`), and RLS + dual level/dispersion parameter-break scan (`core/timevarying.py`).
- **v2.7 (Released):** Triple-barrier labeling, uniqueness weights, sequential bootstrap & meta-labeling (`core/labeling.py`), CUSUM event sampling (`core/sampling.py`), and label persistence/resolution (`core/label_quality.py`).
- **v2.8 (Current):** Benjamini–Hochberg FDR & Rademacher Anti-Serum (`core/multiplicity.py`) and online drift monitors — mean shift, DDM error rate, attribution, lag & paired residuals (`core/online_monitoring.py`).

---

## License

`option-kernel` is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE).

### Commercial Licensing

If you want to embed `option-kernel` into a proprietary trading platform, closed-source SaaS, or commercial offering without complying with AGPL-3.0 copyleft obligations, a separate **commercial license** is available. Please contact the maintainer via GitHub (`@dsx1986`).
