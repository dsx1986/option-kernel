"""Tests for Wave 19 (v2.7.0): labeling, CUSUM sampling, and label quality."""

from __future__ import annotations

import math

from option_kernel import (
    BarrierHit,
    BarrierPolicy,
    BarrierStatus,
    BarrierWidths,
    BarValues,
    BetSizeMethod,
    BridgeStatus,
    ConcurrencyStatus,
    CusumStatus,
    LabelSide,
    MetaStatus,
    PersistenceStatus,
    ResolutionStatus,
    SamplingStatus,
    SequentialStatus,
    WeightScheme,
    WeightStatus,
    absolute_threshold,
    bet_sizes,
    compare_sampling,
    compute_uniqueness,
    cusum_events,
    effective_sample_size,
    information_concentration,
    interval_from_closed_bar_range,
    label_interval,
    label_persistence,
    label_resolution,
    meta_labels,
    observation_from_labeled_returns,
    sample_weights,
    sequential_bootstrap,
    time_decay,
    triple_barrier_label,
    uniform_bootstrap,
)


def test_triple_barrier_and_policy_provenance() -> None:
    policy = BarrierPolicy(
        default=BarrierWidths(upper_fraction=0.05, lower_fraction=0.05, horizon=5),
        by_symbol={"SYM": BarrierWidths(lower_fraction=0.08)},
        by_strategy={"STRAT": BarrierWidths(horizon=3)},
    )
    widths, src = policy.resolve(symbol="SYM", strategy="STRAT")
    assert src == "symbol:SYM+strategy:STRAT"
    assert widths.effective_horizon == 3
    assert widths.lower_fraction == 0.08
    assert widths.upper_fraction == 0.05

    path = [
        {"high": 100.0, "low": 100.0, "close": 100.0},
        {"high": 106.0, "low": 94.0, "close": 101.0},  # both touched -> conservative stop
    ]
    bars = [BarValues(high=p["high"], low=p["low"], close=p["close"]) for p in path]
    res = triple_barrier_label(
        path=bars,
        anchor_index=0,
        widths=widths,
        side=LabelSide.LONG,
        threshold_source=src,
    )
    assert res.status is BarrierStatus.OK
    assert res.hit is BarrierHit.UPPER  # lower is 92.0, not hit at 94.0
    assert res.label == 1
    assert res.interval.occupied_length == 1

    sym_widths = BarrierWidths(upper_fraction=0.05, lower_fraction=0.05, horizon=5)
    both = triple_barrier_label(path=bars, anchor_index=0, widths=sym_widths)
    assert both.hit is BarrierHit.LOWER
    assert both.label == -1


def test_uniqueness_weights_bootstrap_meta_and_bridge() -> None:
    disjoint = [label_interval(anchor_index=i, horizon=1) for i in range(4)]
    u_disjoint = compute_uniqueness(disjoint)
    assert u_disjoint.status is ConcurrencyStatus.OK
    assert math.isclose(u_disjoint.n_eff or 0.0, 4.0)

    overlap = [interval_from_closed_bar_range(anchor_index=i, exit_index=i + 4) for i in range(6)]
    assert (effective_sample_size(overlap) or 0.0) < 6.0

    w = sample_weights(
        uniqueness=[0.5, 1.0, 0.5],
        returns=[0.02, -0.04, 0.02],
        scheme=WeightScheme.UNIQUENESS_X_RETURN,
    )
    assert w.status is WeightStatus.OK
    assert math.isclose(sum(w.weights), 3.0)

    td = time_decay(uniqueness=[1.0, 1.0, 1.0], last_weight=0.5)
    assert td.status is WeightStatus.OK
    assert td.weights[-1] > td.weights[0]

    seq = sequential_bootstrap(overlap, n_draws=4, seed=1)
    uni = uniform_bootstrap(overlap, n_draws=4, seed=1)
    assert seq.status is SequentialStatus.OK and uni.status is SequentialStatus.OK

    ml = meta_labels(primary_signals=[1.0, -1.0, 0.0], realized_returns=[0.02, 0.01, 0.05])
    assert ml.status is MetaStatus.OK
    assert ml.labels == (1, 0, None)

    bs = bet_sizes(probabilities=[0.2, 0.5, 0.9], method=BetSizeMethod.SIGMOID)
    assert bs.status is MetaStatus.OK
    assert bs.sizes[0] == 0.0 and bs.sizes[2] > 0.5

    obs = observation_from_labeled_returns(
        returns=[0.01, -0.005, 0.02, 0.015, -0.002, 0.01],
        intervals=overlap,
        periods_per_year=252.0,
        uniqueness_discount=True,
    )
    assert obs.status is BridgeStatus.OK
    assert obs.observation.n_observations <= len(overlap)


def test_cusum_sampling_and_label_quality() -> None:
    series = [0.5, 0.5, 0.5, -0.8, -0.8, 0.1, 0.1]
    pos = cusum_events(series, absolute_threshold(1.0))
    neg = cusum_events([-v for v in series], absolute_threshold(1.0))
    assert pos.status is CusumStatus.OK
    assert pos.event_indices == neg.event_indices

    conc = information_concentration([0.01, 0.01, 0.01, 0.01, 0.50], top_fraction=0.2)
    assert conc.status is SamplingStatus.OK
    assert (conc.lift or 0.0) > 4.0

    cmp_res = compare_sampling(series, event_indices=pos.event_indices, fixed_interval=2)
    assert cmp_res.status is SamplingStatus.OK

    labels = ["A"] * 25 + ["B"] * 25
    pers = label_persistence(labels)
    assert pers.status is PersistenceStatus.OK
    assert pers.n_runs == 2
    assert pers.effective_episodes == 2

    outcomes = [10.0 if lbl == "A" else -10.0 for lbl in labels]
    res = label_resolution(labels=labels, outcomes=outcomes, permutations=99, seed=7)
    assert res.status is ResolutionStatus.OK
    assert res.eta_squared == 1.0
    assert res.resolution_demonstrated() is True
