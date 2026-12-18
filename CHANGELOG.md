# Changelog

All notable changes to `option-kernel` are documented in this file.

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
