"""v0.5 demo: CRR American pricing, typed IV solver, 9 higher-order Greeks, vol decomposition."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from option_kernel import (
    AmericanPricingInputs,
    DiscreteDividend,
    Measured,
    OhlcBar,
    OptionRight,
    PricingInputs,
    StrikeCallQuote,
    black_scholes_price,
    compute_secondary_greeks,
    compute_variance_risk_premium,
    extract_implied_distribution,
    price_american_crr,
    solve_implied_volatility,
    yang_zhang_volatility,
)


def main() -> None:
    # 1. American Call with discrete dividend vs European.
    am = price_american_crr(
        AmericanPricingInputs(
            spot=Decimal("232"),
            strike=Decimal("220"),
            time_to_expiry_years=Decimal("0.08"),
            volatility=Decimal("0.24"),
            risk_free_rate=Decimal("0.045"),
            right=OptionRight.CALL,
            discrete_dividends=(
                DiscreteDividend(ex_time_years=Decimal("0.02"), cash_amount=Decimal("2.50")),
            ),
            steps=120,
        )
    )
    print(
        f"[1] American Call w/ div: american={am.american_price}, european={am.european_price}, "
        f"early_ex_prem={am.early_exercise_premium}"
    )

    # 2. Typed IV solver: normal solve vs below-intrinsic vendor quote incident.
    iv_ok = solve_implied_volatility(
        market_price=Decimal("4.25"),
        spot=Decimal("100"),
        strike=Decimal("100"),
        time_to_expiry_years=Decimal("0.25"),
        right=OptionRight.CALL,
    )
    iv_bad = solve_implied_volatility(
        market_price=Decimal("8.00"),
        spot=Decimal("110"),
        strike=Decimal("100"),
        time_to_expiry_years=Decimal("0.25"),
        right=OptionRight.CALL,
    )
    print(f"[2] IV OK: status={iv_ok.status.value}, iv={iv_ok.value}, iters={iv_ok.iterations}")
    print(
        f"    IV Bad Quote: status={iv_bad.status.value}, value={iv_bad.value}, "
        f"bound_dist={iv_bad.bound_distance}"
    )

    # 3. All 9 Merton higher-order Greeks.
    sec = compute_secondary_greeks(
        PricingInputs(
            spot=Decimal("600"),
            strike=Decimal("605"),
            time_to_expiry_years=Decimal("0.15"),
            volatility=Decimal("0.20"),
            right=OptionRight.CALL,
        )
    )
    assert sec.value is not None
    print(
        f"[3] Higher-order Greeks: vanna={sec.value.vanna}, volga={sec.value.volga}, "
        f"charm={sec.value.charm}, zomma={sec.value.zomma}"
    )

    # 4. Breeden-Litzenberger implied distribution from synthetic call chain.
    chain = [
        StrikeCallQuote(
            strike=Decimal(str(k)),
            call_price=black_scholes_price(
                PricingInputs(
                    spot=Decimal("100"),
                    strike=Decimal(str(k)),
                    time_to_expiry_years=Decimal("0.25"),
                    volatility=Decimal("0.25"),
                    right=OptionRight.CALL,
                )
            ).price,
        )
        for k in range(75, 130, 5)
    ]
    dist = extract_implied_distribution(call_slice=chain, time_to_expiry_years=Decimal("0.25"))
    assert dist.value is not None
    print(
        f"[4] Risk-neutral distribution: mean={dist.value.implied_mean}, "
        f"std={dist.value.implied_std}, arb_violation={dist.value.has_arbitrage_violation}"
    )

    # 5. Yang-Zhang overnight-gap volatility & VRP.
    base_d = date(2026, 11, 1)
    bars = [
        OhlcBar(
            trading_date=base_d + timedelta(days=i),
            open=Decimal("100") + Decimal(str((-1) ** i * 1.2)),
            high=Decimal("102") + Decimal(str((-1) ** i * 1.2)),
            low=Decimal("99") + Decimal(str((-1) ** i * 1.2)),
            close=Decimal("100.3") + Decimal(str((-1) ** i * 0.2)),
        )
        for i in range(10)
    ]
    yz = yang_zhang_volatility(bars)
    assert yz.value is not None
    vrp = compute_variance_risk_premium(
        implied_vol=Measured.known(Decimal("0.32")),
        realized_vol=Measured.known(yz.value.yang_zhang_vol),
    )
    assert vrp.value is not None
    print(
        f"[5] Yang-Zhang vol={yz.value.yang_zhang_vol} "
        f"(overnight_share={yz.value.overnight_variance_share}), "
        f"VRP={vrp.value.vrp_variance_spread}"
    )


if __name__ == "__main__":
    main()
