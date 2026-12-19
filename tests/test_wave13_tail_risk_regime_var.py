"""Synthetic tests for Wave 13: cornish_fisher, drawdown, tail_risk, var_regime_tail."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import date, timedelta

from option_kernel.core.cornish_fisher import (
    TailStatus,
    expansion_is_monotone,
    tail_quantiles,
)
from option_kernel.core.drawdown import DrawdownStatus, drawdown_path
from option_kernel.core.tail_risk import (
    ReverseStatus,
    SeverityPolicy,
    SeverityStatus,
    SeverityThresholds,
    reverse_stress,
    scenario_severity,
    sigma_anchored_scenario,
)
from option_kernel.core.var_bootstrap import return_panel_from_prices
from option_kernel.core.var_engine import PortfolioGreekExposure
from option_kernel.core.var_regime_tail import (
    RegimeTailPolicy,
    RegimeTailStatus,
    VolRegime,
    compute_regime_conditional_tail,
    return_panel_from_daily_bars,
)


@dataclass(frozen=True, slots=True)
class _Bar:
    bar_date: date
    close: float


class _BarSource:
    def __init__(self, bars: dict[str, list[_Bar]]) -> None:
        self._bars = bars

    def list_daily_bars(self, *, symbol: str, since: date, until: date) -> list[_Bar]:
        return [b for b in self._bars.get(symbol, []) if since <= b.bar_date <= until]


def test_cornish_fisher_fat_tails_and_non_monotone_refusal() -> None:
    rng = random.Random(11)
    fat = [rng.gauss(0.0, 0.01) for _ in range(180)]
    fat[10] = -0.032
    fat[55] = -0.029
    fat[90] = -0.026
    fat[120] = -0.024
    res = tail_quantiles(fat, level=0.01, min_observations=60)
    assert res.status is TailStatus.OK
    assert res.is_monotone is True
    assert res.normal_understatement is not None and res.normal_understatement > 1.0
    assert res.to_payload()["status"] == "ok"

    extreme = [rng.gauss(0.0, 0.01) for _ in range(180)]
    extreme[10] = -0.09
    extreme[55] = -0.07
    refused = tail_quantiles(extreme, level=0.01, min_observations=60)
    assert refused.status is TailStatus.NON_MONOTONE_EXPANSION
    assert refused.is_monotone is False
    assert expansion_is_monotone(skewness=4.0, excess_kurtosis=0.0) is False


def test_drawdown_path_depth_duration_and_recovery() -> None:
    curve = [100.0, 110.0, 99.0, 88.0, 100.0, 110.0, 105.0]
    dd = drawdown_path(curve)
    assert dd.status is DrawdownStatus.OK
    assert math.isclose(dd.max_drawdown or 0.0, -0.20, abs_tol=1e-9)
    assert dd.peak_to_trough_periods == 2
    assert dd.trough_to_recovery_periods == 2
    assert dd.total_periods == 4
    assert dd.is_recovered is True
    assert dd.current_underwater_periods == 1
    assert dd.to_payload()["is_recovered"] is True


def test_tail_risk_severity_and_reverse_stress() -> None:
    rng = random.Random(21)
    returns = [rng.gauss(0.0, 0.01) for _ in range(120)]
    policy = SeverityPolicy(
        default=SeverityThresholds(stress_percentile=0.05, min_sigma_multiple=2.0),
        by_symbol={"AAA": SeverityThresholds(min_sigma_multiple=2.5)},
    )
    thresholds, source = policy.resolve(symbol="AAA")
    assert source == "symbol:AAA"
    sev = scenario_severity(
        shock=-0.04,
        returns=returns,
        thresholds=thresholds,
        threshold_source=source,
        min_observations=60,
    )
    assert sev.status is SeverityStatus.OK
    assert sev.is_stressful is True
    anchor = sigma_anchored_scenario(target_sigmas=-3.0, returns=returns)
    assert anchor is not None and anchor < 0.0

    # Linear loss = -200,000 * shock breaches $10,000 at shock = -0.05.
    rev = reverse_stress(
        loss_at=lambda s: -200_000.0 * s,
        limit=10_000.0,
        bracket=(0.0, -0.20),
        returns=returns,
        thresholds=thresholds,
        threshold_source=source,
    )
    assert rev.status is ReverseStatus.OK
    assert rev.breach_shock is not None and math.isclose(rev.breach_shock, -0.05, abs_tol=1e-6)
    assert rev.distance_to_breach_sigmas is not None and rev.distance_to_breach_sigmas < 0.0
    assert (
        reverse_stress(
            loss_at=lambda s: -100.0 * s,
            limit=500.0,
            bracket=(0.0, -0.10),
        ).status
        is ReverseStatus.NOT_BREACHED_IN_BRACKET
    )


def test_regime_conditional_tail_and_bar_panel_builder() -> None:
    rng = random.Random(31)
    start = date(2024, 1, 1)
    bars_a: list[_Bar] = []
    bars_b: list[_Bar] = []
    pa, pb = 100.0, 50.0
    for idx in range(260):
        day = start + timedelta(days=idx)
        vol = 0.006 if idx < 130 else 0.025
        pa *= math.exp(rng.gauss(0.0, vol))
        pb *= math.exp(rng.gauss(0.0, vol * 1.1))
        bars_a.append(_Bar(day, pa))
        bars_b.append(_Bar(day, pb))

    src = _BarSource({"AAA": bars_a, "BBB": bars_b})
    panel = return_panel_from_daily_bars(
        source=src,
        symbols=("AAA", "BBB"),
        since=start,
        until=start + timedelta(days=259),
        min_observations=60,
    )
    assert panel is not None and panel.n_observations == 259
    legs = [
        PortfolioGreekExposure("AAA", 100_000.0, 20_000.0, 100.0, 0.015),
        PortfolioGreekExposure("BBB", 50_000.0, 10_000.0, 50.0, 0.018),
    ]
    res = compute_regime_conditional_tail(
        panel=panel,
        legs=legs,
        confidence_level=0.95,
        policy=RegimeTailPolicy(default_trailing_window=15, label_burn_in=40, min_observations=30),
    )
    assert res.status is RegimeTailStatus.OK
    assert res.pooled is not None and res.pooled.is_ok
    assert VolRegime.CALM in res.readings and VolRegime.STRESSED in res.readings
    assert res.to_payload()["status"] == "ok"

    # Short panel produces clean INSUFFICIENT_OBSERVATIONS rather than crashing.
    short_panel = return_panel_from_prices(
        {"AAA": {"2025-01-01": 100.0, "2025-01-02": 101.0}},
        until_exclusive="2025-01-03",
        min_observations=1,
    )
    short_res = compute_regime_conditional_tail(
        panel=short_panel,
        legs=legs[:1],
        confidence_level=0.95,
    )
    assert short_res.status is RegimeTailStatus.INSUFFICIENT_OBSERVATIONS
