"""Unit tests for statistics/DSR, tail validation, and Whalley-Wilmott hedging bands."""

from __future__ import annotations

import math

import pytest

from option_kernel import (
    BandBindingStatus,
    CoverageStatus,
    DeflatedSharpeInputs,
    DeflatedSharpeStatus,
    JointRankStatus,
    JointScoreObservation,
    JointScoreStatus,
    NoTransactionBandStatus,
    ScoringRule,
    TailSide,
    chi_square_survival,
    compare_to_flat_band,
    cost_rate_from_round_trip_dollars,
    coverage_report,
    deflated_sharpe_ratio,
    fz0_term,
    joint_var_es_score,
    joint_var_es_score_total,
    norm_cdf,
    normal_ppf,
    quantile,
    rank_joint_var_es_scores,
    sample_excess_kurtosis,
    sample_mean,
    sample_skewness,
    sample_variance_ddof,
    tail_gan_s_quant_term,
    welch_z,
    whalley_wilmott_band,
)


def test_normal_ppf_moments_and_dsr() -> None:
    for p in (1.0e-4, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0 - 1.0e-4):
        assert norm_cdf(normal_ppf(p)) == pytest.approx(p, abs=1.0e-11)
    assert math.isnan(normal_ppf(-0.1))
    assert math.isinf(normal_ppf(0.0)) and normal_ppf(0.0) < 0.0
    assert math.isinf(normal_ppf(1.0)) and normal_ppf(1.0) > 0.0

    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert sample_mean(vals) == pytest.approx(3.0)
    assert sample_variance_ddof(vals) == pytest.approx(2.5)
    assert quantile(vals, 0.25) == pytest.approx(2.0)
    assert sample_skewness(vals) == pytest.approx(0.0)
    assert sample_excess_kurtosis(vals) == pytest.approx(-1.3)
    assert welch_z(
        mean_a=10.0, variance_a=4.0, count_a=20, mean_b=8.0, variance_b=4.0, count_b=20
    ) == pytest.approx(math.sqrt(10.0))

    dsr_single = deflated_sharpe_ratio(
        DeflatedSharpeInputs(observed_sharpe=0.25, n_trials=1, n_observations=100)
    )
    dsr_many = deflated_sharpe_ratio(
        DeflatedSharpeInputs(observed_sharpe=0.25, n_trials=50, n_observations=100)
    )
    assert dsr_single.status is DeflatedSharpeStatus.OK
    assert dsr_many.status is DeflatedSharpeStatus.OK
    assert dsr_single.deflated_sharpe_ratio is not None
    assert dsr_many.deflated_sharpe_ratio is not None
    assert dsr_single.deflated_sharpe_ratio > dsr_many.deflated_sharpe_ratio
    assert (
        deflated_sharpe_ratio(
            DeflatedSharpeInputs(observed_sharpe=0.2, n_trials=0, n_observations=100)
        ).status
        is DeflatedSharpeStatus.INVALID_TRIAL_COUNT
    )


def test_coverage_report_and_joint_var_es_scoring() -> None:
    assert chi_square_survival(0.0, degrees_of_freedom=1) == pytest.approx(1.0)
    assert chi_square_survival(2.0, degrees_of_freedom=2) == pytest.approx(math.exp(-1.0))
    assert chi_square_survival(1.0, degrees_of_freedom=3) is None

    losses = [50.0] * 95 + [120.0] * 5
    vars_ = [100.0] * 100
    cov = coverage_report(losses=losses, var_forecasts=vars_, nominal_rate=0.05)
    assert cov.status is CoverageStatus.OK
    assert cov.n_breaches == 5
    assert cov.observed_rate == pytest.approx(0.05)
    assert cov.kupiec_statistic == pytest.approx(0.0, abs=1.0e-12)
    assert cov.longest_breach_run == 5
    assert cov.n_breach_runs == 1

    # Verify worked numbers for FZ0 and S_quant.
    assert fz0_term(var_amount=100.0, es_amount=200.0, realized=20.0, alpha=0.05) == pytest.approx(
        math.log(200.0) - 0.5
    )
    assert fz0_term(var_amount=100.0, es_amount=200.0, realized=150.0, alpha=0.05) == pytest.approx(
        math.log(200.0) + 4.5
    )
    assert tail_gan_s_quant_term(
        var_amount=100.0, es_amount=140.0, realized=20.0, alpha=0.05, weight=1.0
    ) == pytest.approx(30.0)
    assert tail_gan_s_quant_term(
        var_amount=100.0, es_amount=140.0, realized=150.0, alpha=0.05, weight=1.0
    ) == pytest.approx(-1272.5)

    obs_good = [
        JointScoreObservation(var_amount=100.0, es_amount=130.0, realized=10.0) for _ in range(95)
    ] + [JointScoreObservation(var_amount=100.0, es_amount=130.0, realized=140.0) for _ in range(5)]
    obs_bad = [
        JointScoreObservation(var_amount=100.0, es_amount=300.0, realized=10.0) for _ in range(95)
    ] + [JointScoreObservation(var_amount=100.0, es_amount=300.0, realized=140.0) for _ in range(5)]
    s_good = joint_var_es_score(
        obs_good, confidence_level=0.95, tail=TailSide.DOWNSIDE, method="good"
    )
    s_bad = joint_var_es_score(obs_bad, confidence_level=0.95, tail=TailSide.DOWNSIDE, method="bad")
    assert s_good.status is JointScoreStatus.OK
    assert s_bad.status is JointScoreStatus.OK
    assert s_good.score is not None and s_bad.score is not None and s_good.score < s_bad.score
    ranking = rank_joint_var_es_scores(
        [
            joint_var_es_score_total([s_good], method="good"),
            joint_var_es_score_total([s_bad], method="bad"),
        ]
    )
    assert ranking.status is JointRankStatus.OK
    assert ranking.best_method == "good"
    assert ranking.margin is not None and ranking.margin > 0.0

    # FZ0 rejects explicit weight; ES=0 reports NON_POSITIVE_FORECAST (not NON_FINITE_INPUT).
    assert (
        joint_var_es_score(obs_good, confidence_level=0.95, rule=ScoringRule.FZ0, weight=1.0).status
        is JointScoreStatus.INVALID_WEIGHT
    )
    assert (
        joint_var_es_score(
            [JointScoreObservation(var_amount=100.0, es_amount=0.0, realized=10.0)] * 100,
            confidence_level=0.95,
        ).status
        is JointScoreStatus.NON_POSITIVE_FORECAST
    )


def test_whalley_wilmott_hedging_band() -> None:
    kappa = cost_rate_from_round_trip_dollars(
        cost_dollars=5.0, shares_traded=100.0, spot_dollars=100.0
    )
    assert kappa == pytest.approx(5.0e-4)
    band = whalley_wilmott_band(
        spot_dollars=100.0,
        book_gamma_delta_shares_per_dollar=1.6,
        cost_rate_fraction_of_notional=kappa,
        risk_aversion_per_dollar=1.0 / 100_000.0,
        tau_years=0.0,
        rate_annual=0.0,
    )
    expected = (1.5 * 5.0e-4 * 100.0 * (1.6**2) * 100_000.0) ** (1.0 / 3.0)
    assert band.status is NoTransactionBandStatus.OK
    assert band.half_width_delta_shares == pytest.approx(expected)
    assert band.half_width_contract_units == pytest.approx(expected / 100.0)

    cmp_flat = compare_to_flat_band(computed=band, flat_half_width_contract_units=2.0)
    assert cmp_flat.status is BandBindingStatus.COMPUTED_TIGHTER
    assert cmp_flat.enforced_band == "flat"
    assert cmp_flat.enforced_band_contract_units == 2.0

    # Zero/missing gamma or cost returns typed refusal instead of 0.0.
    assert (
        whalley_wilmott_band(
            spot_dollars=100.0,
            book_gamma_delta_shares_per_dollar=None,
            cost_rate_fraction_of_notional=kappa,
            risk_aversion_per_dollar=1.0e-5,
        ).status
        is NoTransactionBandStatus.UNKNOWN_GAMMA
    )
    assert (
        whalley_wilmott_band(
            spot_dollars=100.0,
            book_gamma_delta_shares_per_dollar=1.6,
            cost_rate_fraction_of_notional=0.0,
            risk_aversion_per_dollar=1.0e-5,
        ).status
        is NoTransactionBandStatus.ZERO_COST
    )
