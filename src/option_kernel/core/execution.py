"""Class B Execution Safety Gate: quote freshness, leg integrity, idempotency, protection."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from option_kernel.core.gates import GateClass, GateOutcome, GateVerdict
from option_kernel.core.symbols import duplicate_leg_symbols
from option_kernel.core.types import AccountSnapshot, OrderIntent, Quote


class ExecutionSafetyConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_quote_age_seconds: float = Field(default=15.0, gt=0.0)
    max_relative_spread_for_open: Decimal = Field(default=Decimal("0.25"), gt=Decimal("0"))


class ExecutionSafetyGate:
    """Class B deterministic execution safety gate."""

    def __init__(self, config: ExecutionSafetyConfig) -> None:
        self._config = config
        self._seen_intent_ids: set[str] = set()

    def record_submitted(self, intent_id: str) -> None:
        self._seen_intent_ids.add(intent_id)

    def evaluate(
        self,
        intent: OrderIntent,
        account: AccountSnapshot,
        quotes: Mapping[str, Quote],
        now: datetime,
    ) -> tuple[GateVerdict, ...]:
        verdicts: list[GateVerdict] = []

        # 1. Duplicate idempotency key check.
        if intent.intent_id in self._seen_intent_ids:
            verdicts.append(
                GateVerdict(
                    gate_name="idempotency_dedup",
                    gate_class=GateClass.B,
                    outcome=GateOutcome.BLOCK,
                    reason=f"Duplicate intent_id '{intent.intent_id}' already submitted.",
                )
            )

        # 2. Duplicate contract symbol inside same intent.
        if duplicate_leg_symbols(leg.contract.symbol for leg in intent.legs):
            verdicts.append(
                GateVerdict(
                    gate_name="leg_uniqueness",
                    gate_class=GateClass.B,
                    outcome=GateOutcome.BLOCK,
                    reason="OrderIntent contains duplicate contract legs.",
                )
            )

        # 3. Quote presence, freshness, and open-order spread sanity.
        for leg in intent.legs:
            symbol = leg.contract.symbol
            quote = quotes.get(symbol)
            if quote is None:
                verdicts.append(
                    GateVerdict(
                        gate_name=f"quote_present:{symbol}",
                        gate_class=GateClass.B,
                        outcome=GateOutcome.BLOCK,
                        reason=f"Missing submit-time quote for {symbol}.",
                    )
                )
                continue

            age = quote.age_seconds(now)
            if age < 0:
                verdicts.append(
                    GateVerdict(
                        gate_name=f"quote_clock:{symbol}",
                        gate_class=GateClass.B,
                        outcome=GateOutcome.BLOCK,
                        reason=f"Quote timestamp for {symbol} is in the future (age={age:.2f}s).",
                    )
                )
            elif age > self._config.max_quote_age_seconds:
                verdicts.append(
                    GateVerdict(
                        gate_name=f"quote_freshness:{symbol}",
                        gate_class=GateClass.B,
                        outcome=GateOutcome.BLOCK,
                        reason=(
                            f"Stale quote for {symbol}: age {age:.2f}s exceeds "
                            f"{self._config.max_quote_age_seconds:.2f}s."
                        ),
                    )
                )

            if not intent.purpose.is_risk_reducing and quote.mid > Decimal("0"):
                rel_spread = quote.spread / quote.mid
                if rel_spread > self._config.max_relative_spread_for_open:
                    verdicts.append(
                        GateVerdict(
                            gate_name=f"open_spread_sanity:{symbol}",
                            gate_class=GateClass.B,
                            outcome=GateOutcome.BLOCK,
                            reason=(
                                f"Entry quote spread {rel_spread:.2%} for {symbol} exceeds "
                                f"limit {self._config.max_relative_spread_for_open:.2%}."
                            ),
                        )
                    )

        # 4. Protective-leg strip guard: never allow a partial/reduce exit to sell away a long
        # protective option while leaving a matching short option naked.
        if intent.purpose.is_risk_reducing:
            strip_violation = self._check_protective_leg_strip(intent, account)
            if strip_violation is not None:
                verdicts.append(
                    GateVerdict(
                        gate_name="protective_leg_strip_guard",
                        gate_class=GateClass.B,
                        outcome=GateOutcome.BLOCK,
                        reason=strip_violation,
                    )
                )

        if not verdicts:
            verdicts.append(
                GateVerdict(
                    gate_name="execution_safety_gate",
                    gate_class=GateClass.B,
                    outcome=GateOutcome.PASS,
                    reason="Quotes fresh, legs valid, idempotency clean, protection preserved.",
                )
            )

        return tuple(verdicts)

    @staticmethod
    def _check_protective_leg_strip(intent: OrderIntent, account: AccountSnapshot) -> str | None:
        # Compute post-order net quantities by (underlying, expiration, right) bucket.
        post_qty: dict[str, int] = {p.contract.symbol: p.quantity for p in account.positions}
        contracts = {p.contract.symbol: p.contract for p in account.positions}
        for leg in intent.legs:
            sym = leg.contract.symbol
            post_qty[sym] = post_qty.get(sym, 0) + leg.signed_quantity
            contracts[sym] = leg.contract

        buckets: dict[tuple[str, object, object], tuple[int, int]] = {}
        for sym, qty in post_qty.items():
            if qty == 0:
                continue
            c = contracts[sym]
            key = (c.underlying, c.expiration, c.right)
            long_q, short_q = buckets.get(key, (0, 0))
            if qty > 0:
                buckets[key] = (long_q + qty, short_q)
            else:
                buckets[key] = (long_q, short_q + abs(qty))

        # Compare pre-order vs post-order uncovered short contracts per bucket.
        pre_buckets: dict[tuple[str, object, object], tuple[int, int]] = {}
        for pos in account.positions:
            c = pos.contract
            key = (c.underlying, c.expiration, c.right)
            long_q, short_q = pre_buckets.get(key, (0, 0))
            if pos.quantity > 0:
                pre_buckets[key] = (long_q + pos.quantity, short_q)
            else:
                pre_buckets[key] = (long_q, short_q + abs(pos.quantity))

        for key, (post_long, post_short) in buckets.items():
            pre_long, pre_short = pre_buckets.get(key, (0, 0))
            pre_uncovered = max(0, pre_short - pre_long)
            post_uncovered = max(0, post_short - post_long)
            if post_uncovered > pre_uncovered:
                underlying, exp, right = key
                return (
                    f"Exit would increase uncovered short {underlying} {exp} {right} "
                    f"exposure from {pre_uncovered} to {post_uncovered} contracts "
                    "(protective long leg stripped)."
                )
        return None
