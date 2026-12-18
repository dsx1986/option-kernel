"""OCC standardized option symbol parsing and formatting shared across broker adapters."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from option_kernel.core.symbols import compact_occ_symbol
from option_kernel.core.types import OptionContract, OptionRight


def parse_occ_option_symbol(
    symbol: str, *, multiplier: int = 100, max_root_length: int | None = 6
) -> OptionContract:
    """Parse an OCC equity option symbol (e.g. 'SPY270115C00600000') into OptionContract."""
    cleaned = compact_occ_symbol(symbol, allow_dots=True, max_root_length=max_root_length)
    if cleaned is None:
        raise ValueError(f"Invalid OCC option symbol: '{symbol}'.")

    underlying = cleaned[:-15]
    expiration = date(2000 + int(cleaned[-15:-13]), int(cleaned[-13:-11]), int(cleaned[-11:-9]))
    strike = Decimal(int(cleaned[-8:])) / Decimal("1000")
    right = OptionRight.CALL if cleaned[-9] == "C" else OptionRight.PUT
    return OptionContract(
        symbol=cleaned,
        underlying=underlying,
        expiration=expiration,
        strike=strike,
        right=right,
        multiplier=multiplier,
    )


def format_occ_option_symbol(contract: OptionContract) -> str:
    """Format an OptionContract into a 21-character OCC option symbol."""
    yy = f"{contract.expiration.year % 100:02d}"
    mm = f"{contract.expiration.month:02d}"
    dd = f"{contract.expiration.day:02d}"
    right_ch = "C" if contract.right == OptionRight.CALL else "P"
    strike_millis = int((contract.strike * Decimal("1000")).to_integral_value())
    return f"{contract.underlying.upper()}{yy}{mm}{dd}{right_ch}{strike_millis:08d}"
