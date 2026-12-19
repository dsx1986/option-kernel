"""Synthetic tests for Wave 15: core.cpcv and core.sharpe_evidence."""

from __future__ import annotations

import math
import random

from option_kernel.core.cpcv import (
    CpcvStatus,
    PathStatus,
    PurgeStatus,
    assemble_paths,
    build_cpcv_plan,
    partition_contiguous,
    path_count,
    purge_train_indices,
)
from option_kernel.core.sharpe_evidence import (
    HacStatus,
    ObservedDsrStatus,
    PboRiskLevel,
    PboStatus,
    ProbabilisticSharpeStatus,
    SharpeObservationStatus,
    SharpeVarianceModel,
    TrackRecordStatus,
    TrialCountSource,
    annualized_sharpe,
    compute_pbo,
    deflated_sharpe_observed,
    excess_kurtosis_from_raw,
    lag_one_autocorrelation,
    minimum_track_record_length,
    native_sharpe,
    newey_west_standard_error,
    probabilistic_sharpe,
    probabilistic_sharpe_from_series,
    sharpe_estimator_variance,
    variance_rescaling_factor,
)


def test_cpcv_partition_purge_and_path_bijection() -> None:
    part = partition_contiguous(100, n_groups=6)
    assert part.is_ok and sum(part.sizes) == 100
    assert part.imbalance < 0.2
    spans = part.spans((0, 5))
    assert len(spans) == 2

    purged = purge_train_indices(
        candidate_indices=list(range(100)),
        test_spans=[(20, 29)],
        label_horizon=5,
        embargo=3,
    )
    assert purged.status is PurgeStatus.OK
    assert purged.leaked_count > 0
    assert purged.embargoed_count == 3
    assert 15 not in purged.train_indices and 30 not in purged.train_indices

    plan = build_cpcv_plan(
        120,
        n_groups=6,
        n_test_groups=2,
        label_horizon=2,
        embargo=1,
    )
    assert plan.status is CpcvStatus.OK
    assert len(plan.splits) == 15
    assert plan.n_paths == path_count(6, 2) == 5
    assert plan.total_leaked > 0

    rng = random.Random(7)
    split_returns = {
        (split.split_index, group): [rng.gauss(0.002, 0.01) for _ in plan.partition.indices(group)]
        for split in plan.splits
        for group in split.test_groups
    }
    dist = assemble_paths(plan, split_returns)
    assert dist.status is PathStatus.OK
    assert dist.n_paths == 5
    assert dist.path_sharpe_mean is not None
    assert dist.percentile_of(-10.0) == 0.0

    incomplete = assemble_paths(plan, {k: v for i, (k, v) in enumerate(split_returns.items()) if i})
    assert incomplete.status is PathStatus.INCOMPLETE_COVERAGE


def test_sharpe_units_hac_pbo_mintrl_psr_and_dsr() -> None:
    obs = annualized_sharpe(
        value=1.5,
        n_observations=252,
        periods_per_year=252.0,
        skewness=-0.2,
        excess_kurtosis=excess_kurtosis_from_raw(4.0),
    )
    assert obs.status is SharpeObservationStatus.OK
    assert math.isclose(obs.annualized, 1.5, rel_tol=1e-9)
    assert math.isclose(obs.value, 1.5 / math.sqrt(252.0), rel_tol=1e-9)

    bad = native_sharpe(value=float("nan"), n_observations=10, periods_per_year=252.0)
    assert bad.status is SharpeObservationStatus.INVALID_VALUE

    series = [0.003 + 0.002 * math.sin(i / 2.0) for i in range(120)]
    hac = newey_west_standard_error(series)
    assert hac.status is HacStatus.OK
    assert hac.inflation_ratio is not None and hac.standard_error is not None
    rho = lag_one_autocorrelation(series)
    assert rho > 0.0

    var_2025 = sharpe_estimator_variance(
        sharpe_native=obs.value,
        n_observations=252,
        skewness=obs.skewness,
        excess_kurtosis=obs.excess_kurtosis,
        model=SharpeVarianceModel.LOPEZ_DE_PRADO_2025,
        autocorrelation=0.2,
        n_trials=10.0,
    )
    assert var_2025 > 0.0
    assert math.isclose(variance_rescaling_factor(10.0), 0.58681, rel_tol=1e-6)

    pbo = compute_pbo(
        [[2.0, 0.5, 0.1], [0.2, 2.5, 0.3], [1.9, 0.4, 0.2], [0.1, 0.2, 2.2]],
        [[1.8, 0.4, 0.2], [0.1, 2.1, 0.3], [1.7, 0.3, 0.1], [0.2, 0.3, 2.0]],
    )
    assert pbo.status is PboStatus.OK
    assert pbo.pbo == 0.0 and pbo.risk_level is PboRiskLevel.LOW

    mintrl = minimum_track_record_length(obs, target_native=0.0, confidence=0.95)
    assert mintrl.status is TrackRecordStatus.OK
    assert mintrl.required_observations is not None

    psr = probabilistic_sharpe(obs, threshold_native=0.0, autocorrelation=0.1)
    assert psr.status is ProbabilisticSharpeStatus.OK
    assert psr.probability is not None and psr.probability > 0.5

    psr_s = probabilistic_sharpe_from_series(
        series,
        threshold_native=0.0,
        sample_unit="daily_return",
        periods_per_year=252.0,
    )
    assert psr_s.status is ProbabilisticSharpeStatus.OK
    assert psr_s.clears(0.5) is True

    dsr = deflated_sharpe_observed(
        obs,
        n_trials=10,
        trial_sharpes=[0.01 * i for i in range(-4, 6)],
        n_trials_source=TrialCountSource.EFFECTIVE_RANK,
    )
    assert dsr.status is ObservedDsrStatus.OK
    assert dsr.provenance is not None
    assert dsr.provenance.to_payload()["n_trials_source"] == "effective_rank"
    assert dsr.to_payload()["status"] == "ok"
