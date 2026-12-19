"""Unit tests for logistic fill-probability MLE, market impact TCA, and gap-adjusted VRP."""

from __future__ import annotations

import math

import pytest

from option_kernel import (
    GapAdjustedPremiumStatus,
    ImpactStatus,
    TimestampParticipationLedger,
    fit_logistic,
    gap_adjusted_premium,
    option_participation,
    sigmoid,
    square_root_impact,
)


def test_logistic_mle_identifiability_and_singularity() -> None:
    assert sigmoid(1000.0) == pytest.approx(1.0)
    assert sigmoid(-1000.0) == pytest.approx(0.0)

    # Balanced synthetic logistic dataset
    design = [[1.0, -2.0], [1.0, -1.0], [1.0, -0.5], [1.0, 0.5], [1.0, 1.0], [1.0, 2.0]] * 8
    outcomes = [False, False, False, True, True, True] * 8
    # Add two interior flips so Fisher information stays non-singular.
    outcomes[2] = True
    outcomes[3] = False
    fit = fit_logistic(design, outcomes)
    assert fit is not None
    assert fit.diagnostics.converged is True
    assert fit.coefficients[1] > 0.0
    assert fit.diagnostics.meets_peduzzi_floor is True
    assert fit.diagnostics.mcfadden_r2 is not None and fit.diagnostics.mcfadden_r2 > 0.0

    # Collinear design matrix triggers singularity -> converged=False, zero SEs.
    collinear = [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]
    sing = fit_logistic(collinear, [True, False, True, False])
    assert sing is not None
    assert sing.diagnostics.converged is False
    assert sing.diagnostics.standard_errors == (0.0, 0.0)
    assert fit_logistic([], []) is None


def test_square_root_impact_and_split_invariance() -> None:
    whole = option_participation(order_contracts=500.0, liquidity_contracts=1000.0)
    assert whole.is_ok and whole.participation == pytest.approx(0.5)

    ledger = TimestampParticipationLedger()
    c1 = ledger.charge_clip(
        instrument="ASSET_OPT",
        timestamp_key="ord-1",
        order_contracts=250.0,
        liquidity_contracts=1000.0,
    )
    c2 = ledger.charge_clip(
        instrument="ASSET_OPT",
        timestamp_key="ord-1",
        order_contracts=250.0,
        liquidity_contracts=1000.0,
    )
    assert c1.is_ok and c2.is_ok
    assert c1.participation is not None and c2.participation is not None
    assert whole.participation is not None
    # Sum of sqrt(participation) * contracts equals undivided order exactly.
    undivided_bps = 500.0 * math.sqrt(whole.participation)
    split_bps = 250.0 * math.sqrt(c1.participation) + 250.0 * math.sqrt(c2.participation)
    assert split_bps == pytest.approx(undivided_bps, rel=1.0e-12)
    assert c2.is_split_charge is True
    assert c2.combined_participation == pytest.approx(0.5)

    # Blank timestamp_key never lumps unrelated clips together.
    b1 = ledger.charge_clip(
        instrument="ASSET_OPT",
        timestamp_key="",
        order_contracts=250.0,
        liquidity_contracts=1000.0,
    )
    b2 = ledger.charge_clip(
        instrument="ASSET_OPT",
        timestamp_key="",
        order_contracts=250.0,
        liquidity_contracts=1000.0,
    )
    assert b1.prior_contracts == 0.0 and b2.prior_contracts == 0.0

    imp_cal = square_root_impact(
        sigma=0.02, participation=0.25, eta=0.5, eta_source="measured:backfill"
    )
    assert imp_cal.is_ok and imp_cal.is_calibrated is True
    assert imp_cal.impact_fraction == pytest.approx(0.005)
    assert imp_cal.impact_bps == pytest.approx(50.0)

    assert (
        square_root_impact(sigma=0.02, participation=0.25, eta=0.5, eta_source="guess").status
        is ImpactStatus.UNKNOWN_ETA_SOURCE
    )


def test_gap_adjusted_vrp_decomposition() -> None:
    res = gap_adjusted_premium(
        symbol="ASSET",
        atm_iv=0.30,
        realized_vol=0.25,
        overnight_share=0.36,
        realized_vol_estimator="close_to_close",
    )
    assert res.is_ok
    assert res.share_source == "symbol:ASSET"
    assert res.intraday_realized_vol == pytest.approx(0.25 * math.sqrt(0.64))
    assert res.variance_premium_gap_adjusted is not None
    assert res.variance_premium_unadjusted is not None
    assert res.variance_premium_gap_adjusted - res.variance_premium_unadjusted == pytest.approx(
        0.36 * 0.25 * 0.25
    )
    assert res.gap_component is not None and res.gap_component > 0.0

    missing_share = gap_adjusted_premium(
        symbol="ASSET",
        atm_iv=0.30,
        realized_vol=0.25,
        overnight_share=None,
        realized_vol_estimator="close_to_close",
    )
    assert missing_share.status is GapAdjustedPremiumStatus.SHARE_UNAVAILABLE
    assert missing_share.premium_unadjusted == pytest.approx(0.05)
    assert missing_share.premium_gap_adjusted is None

    bad_share = gap_adjusted_premium(
        symbol="ASSET",
        atm_iv=0.30,
        realized_vol=0.25,
        overnight_share=1.5,
        realized_vol_estimator="close_to_close",
    )
    assert bad_share.status is GapAdjustedPremiumStatus.SHARE_OUT_OF_DOMAIN
    assert bad_share.overnight_share is None
