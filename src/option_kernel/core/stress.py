"""Multi-underlying correlated scenario stress engine (Class A support)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.pricing import PricingInputs, black_scholes_price
from option_kernel.core.types import (
    AccountSnapshot,
    Measured,
    OptionContract,
    OrderIntent,
    TriState,
)

_PENNY = Decimal("0.01")
_MIN_VOL = Decimal("0.01")
_MIN_SPOT = Decimal("0.01")
_DAYS_PER_YEAR = Decimal("365")


class UnderlyingMarketState(BaseModel):
    """Observable underlying market state; implied_vol uses Measured to avoid zero coercion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    underlying: str = Field(min_length=1)
    spot: Decimal = Field(gt=Decimal("0"))
    implied_vol: Measured[Decimal] = Field(
        default_factory=lambda: Measured[Decimal].unknown("implied_vol_not_provided")
    )
    risk_free_rate: Decimal = Field(default=Decimal("0.045"))
    dividend_yield: Decimal = Field(default=Decimal("0"))
    beta_to_market: Decimal = Field(default=Decimal("1.0"))


class ScenarioShock(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    market_spot_shock_pct: Decimal
    iv_shock_abs: Decimal = Decimal("0")
    days_forward: int = Field(default=0, ge=0)
    override_spot_shock_pct: Mapping[str, Decimal] = Field(default_factory=dict)
    override_iv_shock_abs: Mapping[str, Decimal] = Field(default_factory=dict)


STANDARD_STRESS_SCENARIOS: tuple[ScenarioShock, ...] = (
    ScenarioShock(
        name="crash_8pct_vol_up_15",
        market_spot_shock_pct=Decimal("-0.08"),
        iv_shock_abs=Decimal("0.15"),
    ),
    ScenarioShock(
        name="selloff_4pct_vol_up_8",
        market_spot_shock_pct=Decimal("-0.04"),
        iv_shock_abs=Decimal("0.08"),
    ),
    ScenarioShock(
        name="rally_6pct_vol_down_5",
        market_spot_shock_pct=Decimal("0.06"),
        iv_shock_abs=Decimal("-0.05"),
    ),
    ScenarioShock(
        name="meltup_10pct_vol_up_5",
        market_spot_shock_pct=Decimal("0.10"),
        iv_shock_abs=Decimal("0.05"),
    ),
    ScenarioShock(
        name="iv_crush_10_next_day",
        market_spot_shock_pct=Decimal("0.00"),
        iv_shock_abs=Decimal("-0.10"),
        days_forward=1,
    ),
    ScenarioShock(
        name="pin_drift_neg2pct_next_day",
        market_spot_shock_pct=Decimal("-0.02"),
        iv_shock_abs=Decimal("0.00"),
        days_forward=1,
    ),
)


class ScenarioOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_name: str
    portfolio_pnl: Decimal
    stress_loss: Decimal = Field(ge=Decimal("0"))
    per_underlying_pnl: Mapping[str, Decimal]


class StressEvaluationReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    as_of: datetime
    status: TriState
    unknown_reasons: tuple[str, ...] = ()
    worst_case_scenario: str | None = None
    worst_case_loss: Measured[Decimal]
    scenario_outcomes: tuple[ScenarioOutcome, ...] = ()


def _time_to_expiry_years(contract: OptionContract, as_of: datetime, days_forward: int) -> Decimal:
    days_remaining = (contract.expiration - as_of.date()).days - days_forward
    if days_remaining <= 0:
        return Decimal("0")
    return Decimal(days_remaining) / _DAYS_PER_YEAR


class ScenarioStressEngine:
    """Re-values open positions + candidate legs jointly across correlated spot/IV/time shocks."""

    def evaluate(
        self,
        *,
        account: AccountSnapshot,
        market_states: Mapping[str, UnderlyingMarketState],
        as_of: datetime,
        candidate: OrderIntent | None = None,
        scenarios: Sequence[ScenarioShock] = STANDARD_STRESS_SCENARIOS,
    ) -> StressEvaluationReport:
        net_qty: dict[str, int] = {}
        contracts: dict[str, OptionContract] = {}

        for pos in account.positions:
            sym = pos.contract.symbol
            net_qty[sym] = net_qty.get(sym, 0) + pos.quantity
            contracts[sym] = pos.contract

        if candidate is not None:
            for leg in candidate.legs:
                sym = leg.contract.symbol
                net_qty[sym] = net_qty.get(sym, 0) + leg.signed_quantity
                contracts[sym] = leg.contract

        active = [(contracts[sym], qty) for sym, qty in net_qty.items() if qty != 0]
        if not active:
            return StressEvaluationReport(
                as_of=as_of,
                status=TriState.PASS,
                worst_case_scenario=None,
                worst_case_loss=Measured.known(Decimal("0.00")),
                scenario_outcomes=(),
            )

        # Verify every active underlying has observed spot & IV (never coerce unknown -> 0).
        unknown_reasons: list[str] = []
        active_underlyings = sorted({c.underlying for c, _ in active})
        for underlying in active_underlyings:
            state = market_states.get(underlying)
            if state is None:
                unknown_reasons.append(f"Missing UnderlyingMarketState for {underlying}.")
            elif not state.implied_vol.is_known:
                unknown_reasons.append(
                    f"Unknown implied_vol for {underlying}: {state.implied_vol.unknown_reason}"
                )

        if unknown_reasons:
            return StressEvaluationReport(
                as_of=as_of,
                status=TriState.UNKNOWN,
                unknown_reasons=tuple(unknown_reasons),
                worst_case_scenario=None,
                worst_case_loss=Measured[Decimal].unknown("; ".join(unknown_reasons)),
                scenario_outcomes=(),
            )

        # Pre-compute base theoretical values per contract.
        base_prices: dict[str, Decimal] = {}
        for contract, _ in active:
            state = market_states[contract.underlying]
            assert state.implied_vol.value is not None
            base_res = black_scholes_price(
                PricingInputs(
                    spot=state.spot,
                    strike=contract.strike,
                    time_to_expiry_years=_time_to_expiry_years(contract, as_of, days_forward=0),
                    volatility=state.implied_vol.value,
                    risk_free_rate=state.risk_free_rate,
                    dividend_yield=state.dividend_yield,
                    right=contract.right,
                )
            )
            base_prices[contract.symbol] = base_res.price

        outcomes: list[ScenarioOutcome] = []
        worst_loss = Decimal("0.00")
        worst_name: str | None = None

        for shock in scenarios:
            total_pnl = Decimal("0")
            by_underlying: dict[str, Decimal] = {}

            for contract, qty in active:
                state = market_states[contract.underlying]
                assert state.implied_vol.value is not None

                spot_shock_pct = shock.override_spot_shock_pct.get(
                    contract.underlying,
                    shock.market_spot_shock_pct * state.beta_to_market,
                )
                iv_shock = shock.override_iv_shock_abs.get(
                    contract.underlying,
                    shock.iv_shock_abs,
                )

                shocked_spot = max(_MIN_SPOT, state.spot * (Decimal("1") + spot_shock_pct))
                shocked_vol = max(_MIN_VOL, state.implied_vol.value + iv_shock)
                shocked_t = _time_to_expiry_years(contract, as_of, days_forward=shock.days_forward)

                shocked_res = black_scholes_price(
                    PricingInputs(
                        spot=shocked_spot,
                        strike=contract.strike,
                        time_to_expiry_years=shocked_t,
                        volatility=shocked_vol,
                        risk_free_rate=state.risk_free_rate,
                        dividend_yield=state.dividend_yield,
                        right=contract.right,
                    )
                )
                leg_pnl = (
                    (shocked_res.price - base_prices[contract.symbol])
                    * Decimal(qty)
                    * Decimal(contract.multiplier)
                )
                total_pnl += leg_pnl
                by_underlying[contract.underlying] = (
                    by_underlying.get(contract.underlying, Decimal("0")) + leg_pnl
                )

            rounded_pnl = total_pnl.quantize(_PENNY, rounding=ROUND_HALF_UP)
            loss = max(Decimal("0.00"), -rounded_pnl)
            rounded_by_u = {
                u: pnl.quantize(_PENNY, rounding=ROUND_HALF_UP) for u, pnl in by_underlying.items()
            }
            outcomes.append(
                ScenarioOutcome(
                    scenario_name=shock.name,
                    portfolio_pnl=rounded_pnl,
                    stress_loss=loss,
                    per_underlying_pnl=rounded_by_u,
                )
            )
            if worst_name is None or loss > worst_loss:
                worst_loss = loss
                worst_name = shock.name

        return StressEvaluationReport(
            as_of=as_of,
            status=TriState.PASS,
            worst_case_scenario=worst_name,
            worst_case_loss=Measured.known(worst_loss),
            scenario_outcomes=tuple(outcomes),
        )
