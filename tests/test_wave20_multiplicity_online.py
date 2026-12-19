"""Tests for Wave 20 (v2.8.0): multiplicity control and online drift monitoring."""

from __future__ import annotations

import math
import random

from option_kernel import (
    Attribution,
    AttributionStatus,
    DdmConfig,
    DdmState,
    DdmStatus,
    ImplausibilitySignature,
    LagStatus,
    PairingStatus,
    RasStatus,
    ShiftStatus,
    attribute_shortfall,
    benjamini_hochberg,
    error_rate_false_alarm_rate,
    hypergeometric_upper_tail,
    implausibility_signature,
    lag_profile,
    massart_upper_bound,
    mean_shift_false_alarm_rate,
    normalize_column_norms,
    paired_residuals,
    rademacher_complexity,
    ras_ic_adjustment,
    ras_sharpe_adjustment,
    scan_error_rate,
    scan_mean_shift,
)


def test_benjamini_hochberg_and_rademacher_anti_serum() -> None:
    assert benjamini_hochberg({}) == {}
    qvals = benjamini_hochberg({"a": 0.01, "b": 0.04, "c": 0.20})
    assert qvals["a"] <= qvals["b"] <= qvals["c"] <= 1.0
    assert math.isclose(qvals["a"], 0.03, rel_tol=1e-6)

    rng = random.Random(11)
    cols = [[rng.gauss(0.0, 1.0) for _ in range(60)] for _ in range(4)]
    normed = normalize_column_norms(cols)
    assert math.isclose(math.sqrt(sum(v * v for v in normed[0])), math.sqrt(60.0), rel_tol=1e-9)
    comp = rademacher_complexity(normed, n_simulations=100, seed=3)
    assert comp.status is RasStatus.OK
    assert comp.complexity is not None and comp.complexity > 0.0
    assert comp.massart_bound is not None and math.isclose(
        comp.massart_bound, massart_upper_bound(normed)
    )

    sharpe_ras = ras_sharpe_adjustment(
        [0.1, 0.2, 0.05, -0.1], complexity=comp, n_periods=60, delta=0.05
    )
    assert sharpe_ras.status is RasStatus.OK
    assert sharpe_ras.data_snooping_penalty is not None

    ic_ras = ras_ic_adjustment([0.05, 0.01], complexity=comp, n_periods=60, delta=0.05, kappa=0.02)
    assert ic_ras.status is RasStatus.OK
    assert ic_ras.provenance is not None
    assert ic_ras.provenance.threshold_source.endswith(":kappa_exceeded")


def test_online_monitoring_suite() -> None:
    stream = [0.0] * 30 + [5.0] * 30
    shift = scan_mean_shift(stream, window=10, sensitivity=1.5, cooldown=10)
    assert shift.status is ShiftStatus.OK
    assert shift.first_alert_index is not None and shift.alerts[0].direction == 1
    assert mean_shift_false_alarm_rate(window=10, n_observations=40, n_trials=5, seed=1) is not None

    errs = [False] * 40 + [True] * 30
    ddm = scan_error_rate(errs, config=DdmConfig(min_samples=20, reset_on_drift=True))
    assert ddm.status is DdmStatus.OK
    assert ddm.first_drift_index is not None
    assert ddm.final_state in set(DdmState)
    assert (
        error_rate_false_alarm_rate(
            config=DdmConfig(min_samples=10), base_rate=0.2, n_observations=40, n_trials=5, seed=2
        )
        is not None
    )

    tail = hypergeometric_upper_tail(population=10, successes=3, draws=3, observed=3)
    assert tail is not None and math.isclose(tail, 1.0 / 120.0, rel_tol=1e-12)
    assert (
        implausibility_signature(reference=[1.0, 2.0, 3.0], current=[0.0, 0.0, 0.0])
        is ImplausibilitySignature.ALL_ZERO
    )
    assert (
        implausibility_signature(reference=[1.0, 2.0, 3.0], current=[100.0, 200.0, 300.0])
        is ImplausibilitySignature.EXACT_RESCALING
    )

    verdict = attribute_shortfall(
        drifted=["s1", "s2"],
        producer_of={"s1": "p1", "s2": "p2", "s3": "p1", "s4": "p2"},
        fingerprint_changed=None,
    )
    assert verdict.status is AttributionStatus.OK
    assert verdict.verdict is Attribution.UNATTRIBUTABLE
    assert verdict.retrain_is_the_right_response is False

    lag = lag_profile(alert_indices=[10, 40], event_indices=[15, 42], match_horizon=10)
    assert lag.status is LagStatus.OK
    assert lag.leads is True
    assert lag.recall == 1.0 and lag.precision == 1.0

    paired = paired_residuals(
        predictions={"k1": 1.0, "k2": 2.0, "only_p": 3.0},
        outcomes={"k1": 1.5, "k2": 2.5, "only_o": 4.0},
    )
    assert paired.status is PairingStatus.OK
    assert paired.mean_residual == 0.5
    assert paired.unmatched_predictions == ("only_p",)
    assert paired.unmatched_outcomes == ("only_o",)
