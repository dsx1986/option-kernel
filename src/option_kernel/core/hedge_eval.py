"""Delta-hedging policy evaluation, three-point friction P&L, CVaR & band sweeps.

Pure-Python hedging harness composing ``core.pricing.norm_cdf`` and
``core.statistics.quantile``:
- ``HedgePathSet`` separates observed vs. calibrated/GBM simulated paths.
- ``hedged_short_call_pnl`` charges proportional friction at open, every rebalance,
  and expiry liquidation.
- ``never_hedge``, ``delta_hedge``, ``banded_hedge`` (hysteresis + critical
  retrigger + ``latched_steps``), and ``single_threshold_hedge`` operate on common
  delta targets.
- ``tail_risk`` / ``oce_cvar`` / ``compare_cvar`` evaluate Rockafellar-Uryasev
  CVaR and paired-bootstrap tail-risk improvements.
- ``inaction_profile`` exposes the implied no-trade band of any policy.
- ``band_sweep`` checks split-sample best-of-N survival before recommending a band.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.pricing import norm_cdf
from option_kernel.core.statistics import quantile

_MIN_STEPS: Final[int] = 1
_MIN_TAU: Final[float] = 1e-12
_MIN_TAIL_SAMPLES: Final[int] = 2
_MIN_SWEEP_PATHS: Final[int] = 8

DEFAULT_HEDGE_ALPHA: Final[float] = 0.05
DEFAULT_HEDGE_RESAMPLES: Final[int] = 1_000
DEFAULT_GAP_EDGES: Final[tuple[float, ...]] = (0.02, 0.05, 0.10, 0.20, 0.50)
DEFAULT_INACTION_TOLERANCE: Final[float] = 1e-9
DEFAULT_SWEEP_SPLITS: Final[int] = 200


class HedgePathSource(StrEnum):
    """Provenance tag separating observed paths from simulated null/calibrated paths."""

    OBSERVED = "observed"
    SIMULATED_GBM = "simulated_gbm"
    SIMULATED_GARCH = "simulated_garch"
    SIMULATED_EGARCH = "simulated_egarch"
    SIMULATED_HESTON = "simulated_heston"


class HedgePathStatus(StrEnum):
    """Typed validation outcome for a hedging price-path set."""

    OK = "ok"
    EMPTY = "empty"
    RAGGED = "ragged"
    NON_FINITE = "non_finite"
    NON_POSITIVE_PRICE = "non_positive_price"
    INVALID_PARAMETERS = "invalid_parameters"


@dataclass(frozen=True, slots=True)
class HedgePathSet:
    """Equal-length positive price paths ``paths[i][t]`` tagged with provenance."""

    status: HedgePathStatus
    paths: tuple[tuple[float, ...], ...]
    dt_years: float
    source: HedgePathSource

    @property
    def is_ok(self) -> bool:
        return self.status is HedgePathStatus.OK

    @property
    def n_paths(self) -> int:
        return len(self.paths)

    @property
    def n_steps(self) -> int:
        return len(self.paths[0]) - 1 if self.paths else 0

    def time_to_expiry(self, step: int) -> float:
        return max(0.0, (self.n_steps - step) * self.dt_years)

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "source": str(self.source),
            "n_paths": int(self.n_paths),
            "n_steps": int(self.n_steps),
            "dt_years": float(self.dt_years),
        }


def completed_path_set(
    rows: Sequence[Sequence[float]],
    *,
    dt_years: float,
    source: HedgePathSource,
) -> HedgePathSet:
    """Wrap generated price rows as an OK ``HedgePathSet``."""
    return HedgePathSet(
        status=HedgePathStatus.OK,
        paths=tuple(tuple(float(value) for value in row) for row in rows),
        dt_years=float(dt_years),
        source=source,
    )


def refused_path_set(
    status: HedgePathStatus,
    *,
    dt_years: float,
    source: HedgePathSource,
) -> HedgePathSet:
    """Return an empty refused ``HedgePathSet`` preserving source and readable clock."""
    return HedgePathSet(
        status=status,
        paths=(),
        dt_years=dt_years if math.isfinite(dt_years) and dt_years > 0.0 else 1.0,
        source=source,
    )


def observed_paths(
    paths: Sequence[Sequence[float]],
    *,
    dt_years: float,
) -> HedgePathSet:
    """Validate and wrap observed underlying price paths."""
    if not paths or not paths[0]:
        return refused_path_set(
            HedgePathStatus.EMPTY, dt_years=dt_years, source=HedgePathSource.OBSERVED
        )
    width = len(paths[0])
    if width < _MIN_STEPS + 1 or any(len(row) != width for row in paths):
        return refused_path_set(
            HedgePathStatus.RAGGED, dt_years=dt_years, source=HedgePathSource.OBSERVED
        )
    if not math.isfinite(dt_years) or dt_years <= 0.0:
        return refused_path_set(
            HedgePathStatus.INVALID_PARAMETERS,
            dt_years=dt_years,
            source=HedgePathSource.OBSERVED,
        )
    for row in paths:
        if any(not math.isfinite(value) for value in row):
            return refused_path_set(
                HedgePathStatus.NON_FINITE,
                dt_years=dt_years,
                source=HedgePathSource.OBSERVED,
            )
        if any(value <= 0.0 for value in row):
            return refused_path_set(
                HedgePathStatus.NON_POSITIVE_PRICE,
                dt_years=dt_years,
                source=HedgePathSource.OBSERVED,
            )
    return completed_path_set(paths, dt_years=dt_years, source=HedgePathSource.OBSERVED)


def simulate_gbm_paths(
    *,
    spot: float,
    volatility: float,
    drift: float = 0.0,
    n_paths: int = 1_000,
    n_steps: int = 30,
    dt_years: float = 1.0 / 252.0,
    seed: int = 0,
) -> HedgePathSet:
    """Simulate geometric Brownian motion null price paths."""
    if n_paths < 1 or n_steps < _MIN_STEPS:
        return refused_path_set(
            HedgePathStatus.INVALID_PARAMETERS,
            dt_years=dt_years,
            source=HedgePathSource.SIMULATED_GBM,
        )
    if not all(math.isfinite(value) for value in (spot, volatility, drift, dt_years)):
        return refused_path_set(
            HedgePathStatus.INVALID_PARAMETERS,
            dt_years=dt_years,
            source=HedgePathSource.SIMULATED_GBM,
        )
    if spot <= 0.0 or volatility <= 0.0 or dt_years <= 0.0:
        return refused_path_set(
            HedgePathStatus.INVALID_PARAMETERS,
            dt_years=dt_years,
            source=HedgePathSource.SIMULATED_GBM,
        )
    rng = random.Random(seed)
    step_drift = (drift - 0.5 * volatility * volatility) * dt_years
    step_vol = volatility * math.sqrt(dt_years)
    generated: list[tuple[float, ...]] = []
    for _ in range(n_paths):
        row = [spot]
        for _ in range(n_steps):
            row.append(row[-1] * math.exp(step_drift + step_vol * rng.gauss(0.0, 1.0)))
        generated.append(tuple(row))
    return completed_path_set(generated, dt_years=dt_years, source=HedgePathSource.SIMULATED_GBM)


class PnlStatus(StrEnum):
    """Typed outcome for hedged short-call terminal P&L."""

    OK = "ok"
    INVALID_PATHS = "invalid_paths"
    SHAPE_MISMATCH = "shape_mismatch"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_COST_RATE = "invalid_cost_rate"


@dataclass(frozen=True, slots=True)
class HedgePnlResult:
    """Per-path hedged option P&L with open, rebalance, and expiry liquidation costs."""

    status: PnlStatus
    pnl: tuple[float, ...]
    hedging_gains: tuple[float, ...]
    costs: tuple[float, ...]
    payoffs: tuple[float, ...]
    premium: float
    cost_rate: float
    mean_cost: float | None
    mean_cost_as_premium_share: float | None

    @property
    def is_ok(self) -> bool:
        return self.status is PnlStatus.OK

    @property
    def mean_pnl(self) -> float | None:
        return math.fsum(self.pnl) / len(self.pnl) if self.pnl else None

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "n_paths": len(self.pnl),
            "mean_pnl": self.mean_pnl,
            "mean_cost": self.mean_cost,
            "mean_cost_as_premium_share": self.mean_cost_as_premium_share,
            "premium": float(self.premium),
            "cost_rate": float(self.cost_rate),
        }


def _failed_pnl(status: PnlStatus, premium: float, cost_rate: float) -> HedgePnlResult:
    return HedgePnlResult(
        status=status,
        pnl=(),
        hedging_gains=(),
        costs=(),
        payoffs=(),
        premium=premium if math.isfinite(premium) else 0.0,
        cost_rate=cost_rate if math.isfinite(cost_rate) else 0.0,
        mean_cost=None,
        mean_cost_as_premium_share=None,
    )


def hedged_short_call_pnl(
    *,
    path_set: HedgePathSet,
    holdings: Sequence[Sequence[float]],
    strike: float,
    premium: float,
    cost_rate: float = 0.0,
) -> HedgePnlResult:
    """Compute ``premium - payoff + hedge_gains - three_point_costs`` per path."""
    if not path_set.is_ok:
        return _failed_pnl(PnlStatus.INVALID_PATHS, premium, cost_rate)
    if len(holdings) != path_set.n_paths:
        return _failed_pnl(PnlStatus.SHAPE_MISMATCH, premium, cost_rate)
    if any(len(row) != path_set.n_steps for row in holdings):
        return _failed_pnl(PnlStatus.SHAPE_MISMATCH, premium, cost_rate)
    if not math.isfinite(cost_rate) or cost_rate < 0.0:
        return _failed_pnl(PnlStatus.INVALID_COST_RATE, premium, cost_rate)
    if not all(math.isfinite(value) for value in (strike, premium)):
        return _failed_pnl(PnlStatus.NON_FINITE_INPUT, premium, cost_rate)
    if any(not math.isfinite(value) for row in holdings for value in row):
        return _failed_pnl(PnlStatus.NON_FINITE_INPUT, premium, cost_rate)

    pnl: list[float] = []
    gains: list[float] = []
    costs: list[float] = []
    payoffs: list[float] = []
    for prices, held in zip(path_set.paths, holdings, strict=True):
        gain = math.fsum(
            float(held[step]) * (prices[step + 1] - prices[step])
            for step in range(path_set.n_steps)
        )
        padded = (0.0, *(float(v) for v in held), 0.0)
        cost = cost_rate * math.fsum(
            abs(padded[idx + 1] - padded[idx]) * prices[idx] for idx in range(len(padded) - 1)
        )
        payoff = max(0.0, prices[-1] - strike)
        gains.append(gain)
        costs.append(cost)
        payoffs.append(payoff)
        pnl.append(premium - payoff + gain - cost)
    mean_cost = math.fsum(costs) / len(costs)
    return HedgePnlResult(
        status=PnlStatus.OK,
        pnl=tuple(pnl),
        hedging_gains=tuple(gains),
        costs=tuple(costs),
        payoffs=tuple(payoffs),
        premium=float(premium),
        cost_rate=float(cost_rate),
        mean_cost=mean_cost,
        mean_cost_as_premium_share=mean_cost / premium if premium > 0.0 else None,
    )


class PolicyKind(StrEnum):
    """Delta-hedging policy family."""

    NEVER = "never"
    DELTA = "delta"
    BANDED = "banded"
    SINGLE_THRESHOLD = "single_threshold"


class PolicyStatus(StrEnum):
    """Typed outcome for hedging policy execution."""

    OK = "ok"
    EMPTY_TARGETS = "empty_targets"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_BAND = "invalid_band"


@dataclass(frozen=True, slots=True)
class HoldingsPath:
    """Realized hedge holdings, rebalance count, max gap, and hysteresis latch count."""

    status: PolicyStatus
    kind: PolicyKind
    holdings: tuple[float, ...]
    rebalance_count: int
    max_abs_gap: float | None
    latched_steps: int = 0

    @property
    def is_ok(self) -> bool:
        return self.status is PolicyStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "kind": str(self.kind),
            "holdings": [float(value) for value in self.holdings],
            "rebalance_count": int(self.rebalance_count),
            "max_abs_gap": self.max_abs_gap,
            "latched_steps": int(self.latched_steps),
        }


def _failed_policy(status: PolicyStatus, kind: PolicyKind) -> HoldingsPath:
    return HoldingsPath(
        status=status,
        kind=kind,
        holdings=(),
        rebalance_count=0,
        max_abs_gap=None,
    )


def black_scholes_call_delta(
    *,
    spot: float,
    strike: float,
    tau_years: float,
    volatility: float,
) -> float:
    """Black-Scholes call delta resolving expiry/zero-vol limits to payoff slope."""
    if not all(math.isfinite(value) for value in (spot, strike, tau_years, volatility)):
        return float("nan")
    if spot <= 0.0 or strike <= 0.0:
        return float("nan")
    if tau_years <= _MIN_TAU or volatility <= 0.0:
        return 1.0 if spot > strike else 0.0
    denom = volatility * math.sqrt(tau_years)
    d1 = (math.log(spot / strike) + 0.5 * volatility * volatility * tau_years) / denom
    return norm_cdf(d1)


def short_call_targets(
    *,
    path: Sequence[float],
    strike: float,
    volatility: float,
    dt_years: float,
) -> tuple[float, ...]:
    """Return neutralizing ``+N(d1)`` holdings per interval for a short call."""
    n_steps = len(path) - 1
    return tuple(
        black_scholes_call_delta(
            spot=float(path[step]),
            strike=strike,
            tau_years=max(0.0, (n_steps - step) * dt_years),
            volatility=volatility,
        )
        for step in range(n_steps)
    )


def never_hedge(targets: Sequence[float]) -> HoldingsPath:
    """Hold zero hedge across all intervals."""
    if not targets:
        return _failed_policy(PolicyStatus.EMPTY_TARGETS, PolicyKind.NEVER)
    return HoldingsPath(
        status=PolicyStatus.OK,
        kind=PolicyKind.NEVER,
        holdings=tuple(0.0 for _ in targets),
        rebalance_count=0,
        max_abs_gap=max(abs(float(value)) for value in targets),
    )


def delta_hedge(targets: Sequence[float]) -> HoldingsPath:
    """Rebalance exactly to ``targets`` on every step."""
    if not targets:
        return _failed_policy(PolicyStatus.EMPTY_TARGETS, PolicyKind.DELTA)
    if any(not math.isfinite(value) for value in targets):
        return _failed_policy(PolicyStatus.NON_FINITE_INPUT, PolicyKind.DELTA)
    holdings = tuple(float(value) for value in targets)
    rebalances = sum(1 for idx, val in enumerate(holdings) if idx == 0 or val != holdings[idx - 1])
    return HoldingsPath(
        status=PolicyStatus.OK,
        kind=PolicyKind.DELTA,
        holdings=holdings,
        rebalance_count=rebalances,
        max_abs_gap=0.0,
    )


def banded_hedge(
    targets: Sequence[float],
    *,
    warn_limit: float,
    exit_ratio: float = 0.30,
    critical_limit: float | None = None,
    critical_force_retrigger: bool = True,
) -> HoldingsPath:
    """Hysteresis delta band with optional critical-limit force retrigger."""
    if not targets:
        return _failed_policy(PolicyStatus.EMPTY_TARGETS, PolicyKind.BANDED)
    if any(not math.isfinite(value) for value in targets):
        return _failed_policy(PolicyStatus.NON_FINITE_INPUT, PolicyKind.BANDED)
    if not math.isfinite(warn_limit) or warn_limit <= 0.0 or not 0.0 < exit_ratio <= 1.0:
        return _failed_policy(PolicyStatus.INVALID_BAND, PolicyKind.BANDED)
    critical = warn_limit if critical_limit is None else float(critical_limit)
    if not math.isfinite(critical) or critical < warn_limit:
        return _failed_policy(PolicyStatus.INVALID_BAND, PolicyKind.BANDED)

    exit_threshold = warn_limit * exit_ratio
    holdings: list[float] = []
    held = 0.0
    outside = False
    rebalances = 0
    latched = 0
    max_gap = 0.0
    for target in targets:
        gap = abs(held - float(target))
        max_gap = max(max_gap, gap)
        if outside and gap <= exit_threshold:
            outside = False
        if not outside and gap >= warn_limit:
            outside = True
            held = float(target)
            rebalances += 1
        elif outside:
            if critical_force_retrigger and gap >= critical:
                held = float(target)
                rebalances += 1
            elif gap > exit_threshold:
                latched += 1
        holdings.append(held)
    return HoldingsPath(
        status=PolicyStatus.OK,
        kind=PolicyKind.BANDED,
        holdings=tuple(holdings),
        rebalance_count=rebalances,
        max_abs_gap=max_gap,
        latched_steps=latched,
    )


def single_threshold_hedge(
    targets: Sequence[float],
    *,
    threshold: float,
) -> HoldingsPath:
    """Flatten whenever gap reaches ``threshold`` (no hysteresis)."""
    if not targets:
        return _failed_policy(PolicyStatus.EMPTY_TARGETS, PolicyKind.SINGLE_THRESHOLD)
    if any(not math.isfinite(value) for value in targets):
        return _failed_policy(PolicyStatus.NON_FINITE_INPUT, PolicyKind.SINGLE_THRESHOLD)
    if not math.isfinite(threshold) or threshold <= 0.0:
        return _failed_policy(PolicyStatus.INVALID_BAND, PolicyKind.SINGLE_THRESHOLD)
    holdings: list[float] = []
    held = 0.0
    rebalances = 0
    max_gap = 0.0
    for target in targets:
        gap = abs(held - float(target))
        max_gap = max(max_gap, gap)
        if gap >= threshold:
            held = float(target)
            rebalances += 1
        holdings.append(held)
    return HoldingsPath(
        status=PolicyStatus.OK,
        kind=PolicyKind.SINGLE_THRESHOLD,
        holdings=tuple(holdings),
        rebalance_count=rebalances,
        max_abs_gap=max_gap,
    )


class HedgeTailRiskStatus(StrEnum):
    """Typed outcome for hedged P&L tail-risk estimation and comparison."""

    OK = "ok"
    INSUFFICIENT_SAMPLE = "insufficient_sample"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_ALPHA = "invalid_alpha"
    LENGTH_MISMATCH = "length_mismatch"


@dataclass(frozen=True, slots=True)
class HedgeTailRiskResult:
    """Empirical VaR and CVaR of a hedged P&L sample (positive means loss)."""

    status: HedgeTailRiskStatus
    cvar: float | None
    var: float | None
    alpha: float
    n_samples: int
    n_tail: int
    mean_pnl: float | None

    @property
    def is_ok(self) -> bool:
        return self.status is HedgeTailRiskStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "cvar": self.cvar,
            "var": self.var,
            "alpha": float(self.alpha),
            "n_samples": int(self.n_samples),
            "n_tail": int(self.n_tail),
            "mean_pnl": self.mean_pnl,
        }


@dataclass(frozen=True, slots=True)
class CvarComparison:
    """Paired-bootstrap CVaR difference ``baseline - candidate``."""

    status: HedgeTailRiskStatus
    baseline_cvar: float | None
    candidate_cvar: float | None
    delta: float | None
    ci_lower: float | None
    ci_upper: float | None
    alpha: float
    n_resamples: int

    @property
    def is_ok(self) -> bool:
        return self.status is HedgeTailRiskStatus.OK

    @property
    def is_better(self) -> bool:
        return self.is_ok and self.ci_lower is not None and self.ci_lower > 0.0

    @property
    def is_worse(self) -> bool:
        return self.is_ok and self.ci_upper is not None and self.ci_upper < 0.0

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "baseline_cvar": self.baseline_cvar,
            "candidate_cvar": self.candidate_cvar,
            "delta": self.delta,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "alpha": float(self.alpha),
            "n_resamples": int(self.n_resamples),
            "is_better": self.is_better,
            "is_worse": self.is_worse,
        }


def _failed_tail(status: HedgeTailRiskStatus, alpha: float, n_samples: int) -> HedgeTailRiskResult:
    return HedgeTailRiskResult(
        status=status,
        cvar=None,
        var=None,
        alpha=alpha if math.isfinite(alpha) else DEFAULT_HEDGE_ALPHA,
        n_samples=n_samples,
        n_tail=0,
        mean_pnl=None,
    )


def _failed_cmp(status: HedgeTailRiskStatus, alpha: float, n_resamples: int) -> CvarComparison:
    return CvarComparison(
        status=status,
        baseline_cvar=None,
        candidate_cvar=None,
        delta=None,
        ci_lower=None,
        ci_upper=None,
        alpha=alpha if math.isfinite(alpha) else DEFAULT_HEDGE_ALPHA,
        n_resamples=n_resamples,
    )


def tail_risk(
    pnl: Sequence[float],
    *,
    alpha: float = DEFAULT_HEDGE_ALPHA,
) -> HedgeTailRiskResult:
    """Compute positive-loss VaR and CVaR over ``pnl``."""
    if not 0.0 < alpha < 1.0:
        return _failed_tail(HedgeTailRiskStatus.INVALID_ALPHA, alpha, len(pnl))
    if len(pnl) < _MIN_TAIL_SAMPLES:
        return _failed_tail(HedgeTailRiskStatus.INSUFFICIENT_SAMPLE, alpha, len(pnl))
    if any(not math.isfinite(value) for value in pnl):
        return _failed_tail(HedgeTailRiskStatus.NON_FINITE_INPUT, alpha, len(pnl))
    losses = sorted((-float(value) for value in pnl), reverse=True)
    tail_count = max(1, round(alpha * len(losses)))
    tail = losses[:tail_count]
    return HedgeTailRiskResult(
        status=HedgeTailRiskStatus.OK,
        cvar=math.fsum(tail) / tail_count,
        var=tail[-1],
        alpha=alpha,
        n_samples=len(losses),
        n_tail=tail_count,
        mean_pnl=math.fsum(float(v) for v in pnl) / len(pnl),
    )


def sample_cvar(pnl: Sequence[float], *, alpha: float = DEFAULT_HEDGE_ALPHA) -> float | None:
    """Return sample CVaR loss, or ``None`` on invalid input."""
    return tail_risk(pnl, alpha=alpha).cvar


def oce_cvar(
    pnl: Sequence[float],
    *,
    alpha: float = DEFAULT_HEDGE_ALPHA,
    threshold: float | None = None,
) -> float | None:
    """Evaluate Rockafellar-Uryasev CVaR objective ``w + E[(L - w)^+] / alpha``."""
    if not 0.0 < alpha < 1.0 or len(pnl) < _MIN_TAIL_SAMPLES:
        return None
    if any(not math.isfinite(value) for value in pnl):
        return None
    losses = [-float(value) for value in pnl]
    if threshold is None:
        ordered = sorted(losses, reverse=True)
        tail_count = max(1, round(alpha * len(ordered)))
        threshold = ordered[tail_count - 1]
    excess = math.fsum(max(0.0, loss - threshold) for loss in losses) / len(losses)
    return threshold + excess / alpha


def compare_cvar(
    *,
    baseline_pnl: Sequence[float],
    candidate_pnl: Sequence[float],
    alpha: float = DEFAULT_HEDGE_ALPHA,
    n_resamples: int = DEFAULT_HEDGE_RESAMPLES,
    confidence: float = 0.95,
    seed: int = 0,
) -> CvarComparison:
    """Paired-bootstrap confidence interval for ``baseline_cvar - candidate_cvar``."""
    if not 0.0 < alpha < 1.0 or not 0.0 < confidence < 1.0:
        return _failed_cmp(HedgeTailRiskStatus.INVALID_ALPHA, alpha, n_resamples)
    if len(baseline_pnl) != len(candidate_pnl):
        return _failed_cmp(HedgeTailRiskStatus.LENGTH_MISMATCH, alpha, n_resamples)
    if len(baseline_pnl) < _MIN_TAIL_SAMPLES or n_resamples < 1:
        return _failed_cmp(HedgeTailRiskStatus.INSUFFICIENT_SAMPLE, alpha, n_resamples)
    if any(not math.isfinite(value) for value in (*baseline_pnl, *candidate_pnl)):
        return _failed_cmp(HedgeTailRiskStatus.NON_FINITE_INPUT, alpha, n_resamples)
    baseline = tail_risk(baseline_pnl, alpha=alpha)
    candidate = tail_risk(candidate_pnl, alpha=alpha)
    if not (baseline.is_ok and candidate.is_ok):
        return _failed_cmp(baseline.status, alpha, n_resamples)
    assert baseline.cvar is not None and candidate.cvar is not None

    rng = random.Random(seed)
    count = len(baseline_pnl)
    draws: list[float] = []
    for _ in range(n_resamples):
        indices = [rng.randrange(count) for _ in range(count)]
        left = sample_cvar([baseline_pnl[idx] for idx in indices], alpha=alpha)
        right = sample_cvar([candidate_pnl[idx] for idx in indices], alpha=alpha)
        if left is not None and right is not None:
            draws.append(left - right)
    if not draws:
        return _failed_cmp(HedgeTailRiskStatus.INSUFFICIENT_SAMPLE, alpha, n_resamples)
    draws.sort()
    margin = (1.0 - confidence) / 2.0
    return CvarComparison(
        status=HedgeTailRiskStatus.OK,
        baseline_cvar=baseline.cvar,
        candidate_cvar=candidate.cvar,
        delta=baseline.cvar - candidate.cvar,
        ci_lower=quantile(draws, margin),
        ci_upper=quantile(draws, 1.0 - margin),
        alpha=alpha,
        n_resamples=len(draws),
    )


class InactionStatus(StrEnum):
    """Typed outcome for implied no-trade band diagnostics."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    LENGTH_MISMATCH = "length_mismatch"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_EDGES = "invalid_edges"


@dataclass(frozen=True, slots=True)
class GapBucket:
    """Inaction share and mean trade size within one delta-gap bucket."""

    lower: float
    upper: float | None
    observations: int
    inaction_share: float | None
    mean_adjustment: float | None

    @property
    def label(self) -> str:
        return f"{self.lower:g}+" if self.upper is None else f"{self.lower:g}-{self.upper:g}"

    def to_payload(self) -> dict[str, object]:
        return {
            "label": self.label,
            "lower": float(self.lower),
            "upper": self.upper,
            "observations": int(self.observations),
            "inaction_share": self.inaction_share,
            "mean_adjustment": self.mean_adjustment,
        }


@dataclass(frozen=True, slots=True)
class InactionProfile:
    """Conditional inaction buckets and implied no-trade band."""

    status: InactionStatus
    buckets: tuple[GapBucket, ...]
    implied_band: float | None
    n_observations: int
    inaction_tolerance: float

    @property
    def is_ok(self) -> bool:
        return self.status is InactionStatus.OK

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "buckets": [bucket.to_payload() for bucket in self.buckets],
            "implied_band": self.implied_band,
            "n_observations": int(self.n_observations),
            "inaction_tolerance": float(self.inaction_tolerance),
        }


def _failed_inaction(status: InactionStatus, tolerance: float) -> InactionProfile:
    return InactionProfile(
        status=status,
        buckets=(),
        implied_band=None,
        n_observations=0,
        inaction_tolerance=tolerance if math.isfinite(tolerance) else 0.0,
    )


def inaction_profile(
    *,
    gaps: Sequence[float],
    adjustments: Sequence[float],
    gap_edges: tuple[float, ...] = DEFAULT_GAP_EDGES,
    inaction_tolerance: float = DEFAULT_INACTION_TOLERANCE,
) -> InactionProfile:
    """Bucket realized actions by pre-decision gap to reveal implied no-trade band."""
    if not gaps:
        return _failed_inaction(InactionStatus.EMPTY_INPUT, inaction_tolerance)
    if len(gaps) != len(adjustments):
        return _failed_inaction(InactionStatus.LENGTH_MISMATCH, inaction_tolerance)
    if any(not math.isfinite(value) for value in (*gaps, *adjustments)):
        return _failed_inaction(InactionStatus.NON_FINITE_INPUT, inaction_tolerance)
    if not gap_edges or list(gap_edges) != sorted(gap_edges) or any(v <= 0.0 for v in gap_edges):
        return _failed_inaction(InactionStatus.INVALID_EDGES, inaction_tolerance)

    bounds = [0.0, *gap_edges]
    grouped: list[list[float]] = [[] for _ in bounds]
    for gap, adjustment in zip(gaps, adjustments, strict=True):
        idx = 0
        while idx < len(gap_edges) and gap >= gap_edges[idx]:
            idx += 1
        grouped[idx].append(abs(float(adjustment)))

    buckets: list[GapBucket] = []
    for idx, lower in enumerate(bounds):
        upper = gap_edges[idx] if idx < len(gap_edges) else None
        vals = grouped[idx]
        buckets.append(
            GapBucket(
                lower=lower,
                upper=upper,
                observations=len(vals),
                inaction_share=(
                    None
                    if not vals
                    else sum(1 for v in vals if v <= inaction_tolerance) / len(vals)
                ),
                mean_adjustment=None if not vals else math.fsum(vals) / len(vals),
            )
        )
    implied = next(
        (b.lower for b in buckets if b.inaction_share is not None and b.inaction_share < 0.5),
        None,
    )
    return InactionProfile(
        status=InactionStatus.OK,
        buckets=tuple(buckets),
        implied_band=implied,
        n_observations=len(gaps),
        inaction_tolerance=inaction_tolerance,
    )


def gaps_and_adjustments(
    *,
    targets: Sequence[float],
    holdings: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Derive pre-decision gaps and absolute adjustments from a holdings path."""
    previous = 0.0
    gaps: list[float] = []
    adjustments: list[float] = []
    for target, held in zip(targets, holdings, strict=True):
        gaps.append(abs(previous - float(target)))
        adjustments.append(abs(float(held) - previous))
        previous = float(held)
    return tuple(gaps), tuple(adjustments)


class SweepStatus(StrEnum):
    """Typed outcome for split-sample hedge-band sweeps."""

    OK = "ok"
    EMPTY_GRID = "empty_grid"
    SHAPE_MISMATCH = "shape_mismatch"
    INSUFFICIENT_PATHS = "insufficient_paths"
    NON_FINITE_INPUT = "non_finite_input"
    INVALID_ALPHA = "invalid_alpha"


@dataclass(frozen=True, slots=True)
class BandScore:
    """In-sample summary metrics for one candidate hedge band."""

    band: float
    cvar: float
    mean_pnl: float
    mean_cost: float
    mean_rebalances: float
    mean_latched_steps: float

    def to_payload(self) -> dict[str, object]:
        return {
            "band": float(self.band),
            "cvar": float(self.cvar),
            "mean_pnl": float(self.mean_pnl),
            "mean_cost": float(self.mean_cost),
            "mean_rebalances": float(self.mean_rebalances),
            "mean_latched_steps": float(self.mean_latched_steps),
        }


@dataclass(frozen=True, slots=True)
class BandSweepResult:
    """Grid scan plus split-sample survival check gating ``recommended_band``."""

    status: SweepStatus
    scores: tuple[BandScore, ...]
    reference_band: float | None
    reference_cvar: float | None
    in_sample_best_band: float | None
    in_sample_best_cvar: float | None
    out_of_sample_improvement_median: float | None
    out_of_sample_improvement_lower: float | None
    n_splits: int
    alpha: float

    @property
    def is_ok(self) -> bool:
        return self.status is SweepStatus.OK

    @property
    def selection_survives(self) -> bool:
        return (
            self.is_ok
            and self.out_of_sample_improvement_lower is not None
            and self.out_of_sample_improvement_lower > 0.0
        )

    @property
    def recommended_band(self) -> float | None:
        return self.in_sample_best_band if self.selection_survives else None

    def to_payload(self) -> dict[str, object]:
        return {
            "status": str(self.status),
            "scores": [score.to_payload() for score in self.scores],
            "reference_band": self.reference_band,
            "reference_cvar": self.reference_cvar,
            "in_sample_best_band": self.in_sample_best_band,
            "in_sample_best_cvar": self.in_sample_best_cvar,
            "out_of_sample_improvement_median": self.out_of_sample_improvement_median,
            "out_of_sample_improvement_lower": self.out_of_sample_improvement_lower,
            "selection_survives": self.selection_survives,
            "recommended_band": self.recommended_band,
            "n_splits": int(self.n_splits),
            "alpha": float(self.alpha),
        }


@dataclass(frozen=True, slots=True)
class BandRun:
    """Per-path P&L, costs, rebalances, and latched steps for one candidate band."""

    band: float
    pnl: tuple[float, ...]
    costs: tuple[float, ...]
    rebalances: tuple[int, ...]
    latched_steps: tuple[int, ...]


def _failed_sweep(status: SweepStatus, alpha: float, n_splits: int) -> BandSweepResult:
    return BandSweepResult(
        status=status,
        scores=(),
        reference_band=None,
        reference_cvar=None,
        in_sample_best_band=None,
        in_sample_best_cvar=None,
        out_of_sample_improvement_median=None,
        out_of_sample_improvement_lower=None,
        n_splits=n_splits,
        alpha=alpha if math.isfinite(alpha) else DEFAULT_HEDGE_ALPHA,
    )


def _guard_sweep(
    runs: Sequence[BandRun],
    alpha: float,
    n_splits: int,
    confidence: float,
) -> BandSweepResult | None:
    if not runs:
        return _failed_sweep(SweepStatus.EMPTY_GRID, alpha, n_splits)
    if not 0.0 < alpha < 1.0 or not 0.0 < confidence < 1.0 or n_splits < 1:
        return _failed_sweep(SweepStatus.INVALID_ALPHA, alpha, n_splits)
    n_paths = len(runs[0].pnl)
    if n_paths < _MIN_SWEEP_PATHS:
        return _failed_sweep(SweepStatus.INSUFFICIENT_PATHS, alpha, n_splits)
    for run in runs:
        lengths = {len(run.pnl), len(run.costs), len(run.rebalances), len(run.latched_steps)}
        if lengths != {n_paths}:
            return _failed_sweep(SweepStatus.SHAPE_MISMATCH, alpha, n_splits)
        if any(not math.isfinite(value) for value in run.pnl):
            return _failed_sweep(SweepStatus.NON_FINITE_INPUT, alpha, n_splits)
    return None


def _split_sample_improvements(
    *,
    runs: Sequence[BandRun],
    reference: float,
    alpha: float,
    n_splits: int,
    seed: int,
) -> list[float]:
    n_paths = len(runs[0].pnl)
    indices = list(range(n_paths))
    half = n_paths // 2
    rng = random.Random(seed)
    improvements: list[float] = []
    reference_run = next((run for run in runs if run.band == reference), None)
    if reference_run is None:
        return improvements
    for _ in range(n_splits):
        rng.shuffle(indices)
        select_on = indices[:half]
        score_on = indices[half:]
        chosen: BandRun | None = None
        best_cvar = float("inf")
        for run in runs:
            value = sample_cvar([run.pnl[idx] for idx in select_on], alpha=alpha)
            if value is not None and value < best_cvar:
                best_cvar, chosen = value, run
        if chosen is None:
            continue
        held_out = sample_cvar([chosen.pnl[idx] for idx in score_on], alpha=alpha)
        ref_out = sample_cvar([reference_run.pnl[idx] for idx in score_on], alpha=alpha)
        if held_out is not None and ref_out is not None:
            improvements.append(ref_out - held_out)
    return improvements


def band_sweep(
    runs: Sequence[BandRun],
    *,
    reference_band: float | None = None,
    alpha: float = DEFAULT_HEDGE_ALPHA,
    n_splits: int = DEFAULT_SWEEP_SPLITS,
    confidence: float = 0.90,
    seed: int = 0,
) -> BandSweepResult:
    """Scan candidate hedge bands with split-sample best-of-N survival checking."""
    guard = _guard_sweep(runs, alpha, n_splits, confidence)
    if guard is not None:
        return guard
    n_paths = len(runs[0].pnl)
    scores: list[BandScore] = []
    for run in runs:
        cvar = sample_cvar(run.pnl, alpha=alpha)
        if cvar is None:
            return _failed_sweep(SweepStatus.NON_FINITE_INPUT, alpha, n_splits)
        scores.append(
            BandScore(
                band=run.band,
                cvar=cvar,
                mean_pnl=math.fsum(run.pnl) / n_paths,
                mean_cost=math.fsum(run.costs) / n_paths,
                mean_rebalances=math.fsum(run.rebalances) / n_paths,
                mean_latched_steps=math.fsum(run.latched_steps) / n_paths,
            )
        )
    scores.sort(key=lambda score: score.band)
    reference = max(score.band for score in scores) if reference_band is None else reference_band
    reference_score = next((score for score in scores if score.band == reference), None)
    best = min(scores, key=lambda score: score.cvar)
    improvements = _split_sample_improvements(
        runs=runs,
        reference=reference,
        alpha=alpha,
        n_splits=n_splits,
        seed=seed,
    )
    if improvements:
        improvements.sort()
        median = quantile(improvements, 0.5)
        lower = quantile(improvements, (1.0 - confidence) / 2.0)
    else:
        median = lower = None
    return BandSweepResult(
        status=SweepStatus.OK,
        scores=tuple(scores),
        reference_band=reference,
        reference_cvar=reference_score.cvar if reference_score else None,
        in_sample_best_band=best.band,
        in_sample_best_cvar=best.cvar,
        out_of_sample_improvement_median=median,
        out_of_sample_improvement_lower=lower,
        n_splits=n_splits,
        alpha=alpha,
    )


def band_runs_from_callable(
    bands: Sequence[float],
    evaluate: Callable[[float], BandRun],
) -> tuple[BandRun, ...]:
    """Evaluate a grid of candidate hedge bands via caller-supplied callback."""
    return tuple(evaluate(band) for band in bands)


__all__ = [
    "DEFAULT_GAP_EDGES",
    "DEFAULT_HEDGE_ALPHA",
    "DEFAULT_HEDGE_RESAMPLES",
    "DEFAULT_INACTION_TOLERANCE",
    "DEFAULT_SWEEP_SPLITS",
    "BandRun",
    "BandScore",
    "BandSweepResult",
    "CvarComparison",
    "GapBucket",
    "HedgePathSet",
    "HedgePathSource",
    "HedgePathStatus",
    "HedgePnlResult",
    "HedgeTailRiskResult",
    "HedgeTailRiskStatus",
    "HoldingsPath",
    "InactionProfile",
    "InactionStatus",
    "PnlStatus",
    "PolicyKind",
    "PolicyStatus",
    "SweepStatus",
    "band_runs_from_callable",
    "band_sweep",
    "banded_hedge",
    "black_scholes_call_delta",
    "compare_cvar",
    "completed_path_set",
    "delta_hedge",
    "gaps_and_adjustments",
    "hedged_short_call_pnl",
    "inaction_profile",
    "never_hedge",
    "observed_paths",
    "oce_cvar",
    "refused_path_set",
    "sample_cvar",
    "short_call_targets",
    "simulate_gbm_paths",
    "single_threshold_hedge",
    "tail_risk",
]
