"""Three-tenor variance extraction and uncertainty checks."""

from dataclasses import replace
from math import exp, sqrt

import pytest

from option_kernel.core.event_variance import (
    ForwardAtmVariance,
    ParityPair,
    forward_atm_variance,
    isolate_jump_variance,
)
from option_kernel.core.pricing import compute_raw_merton_pricing


def _pair(strike: float) -> ParityPair:
    def price(call: bool) -> float:
        pricing = compute_raw_merton_pricing(
            is_call=call,
            spot=100,
            strike=strike,
            risk_free_rate=0.04,
            time_to_expiry_years=0.1,
            volatility=0.2,
        )
        assert pricing
        return pricing.price

    call, put = price(True), price(False)
    return ParityPair(strike, call - 0.002, call + 0.002, put - 0.002, put + 0.002)


def test_parity_bracket_recovers_the_forward_and_contains_the_flat_smile() -> None:
    term = forward_atm_variance([_pair(101), _pair(100)], expiry_years=0.1, rate=0.04)
    assert term and term.strikes == (100, 101)
    assert term.forward == pytest.approx(100 * exp(0.004))
    assert term.central == pytest.approx(0.004)
    assert term.lower < term.central < term.upper


def test_no_extrapolation_duplicate_crossed_or_nonfinite_quotes() -> None:
    pair = _pair(100)
    for quotes in (
        [],
        [pair],
        [pair, pair],
        [pair, replace(_pair(101), put_bid=10)],
        [_pair(101), replace(pair, call_ask=float("nan"))],
    ):
        assert forward_atm_variance(quotes, expiry_years=0.1, rate=0.04) is None


def _term(years: float, variance: float, width: float = 0.00001) -> ForwardAtmVariance:
    return ForwardAtmVariance(years, 100, (100,), variance - width, variance, variance + width)


def test_residual_keeps_the_shared_middle_tenor_and_reprices_matching_windows() -> None:
    jump = isolate_jump_variance(
        _term(0.1, 0.004), _term(0.2, 0.0096), _term(0.4, 0.0176), isolated=True
    )
    assert jump and jump.status == "identified"
    assert jump.diffusion_per_year == pytest.approx(0.04)
    assert jump.lower == pytest.approx(0.00157)
    assert jump.upper == pytest.approx(0.00163)
    assert jump.sigma() == pytest.approx(0.04)
    assert jump.sigma(window_years=0.1) == pytest.approx(sqrt(0.0056))
    assert jump.sigma(window_years=-1) is None


def test_unknown_or_overlapping_jump_never_gets_allocated() -> None:
    a, b, c = _term(0.1, 0.004), _term(0.2, 0.0096), _term(0.4, 0.0176)
    assert isolate_jump_variance(a, b, c, isolated=False) is None
    assert isolate_jump_variance(a, b, b, isolated=True) is None
    assert isolate_jump_variance(a, b, replace(c, central=float("nan")), isolated=True) is None
    negative = isolate_jump_variance(a, b, _term(0.4, 0.03), isolated=True)
    assert negative and negative.residual < 0 and negative.sigma() is None
    inverted = isolate_jump_variance(a, b, _term(0.4, 0.008), isolated=True)
    assert inverted and inverted.status == "calendar_inversion" and inverted.sigma() is None
    noisy = isolate_jump_variance(a, _term(0.2, 0.0096, 0.002), c, isolated=True)
    assert noisy and noisy.residual > 0 and noisy.lower < 0 and noisy.sigma() is None
