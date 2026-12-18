"""OCC standardized option symbol parsing and formatting shared across broker adapters."""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal

from option_kernel.core.types import OptionContract, OptionRight

_OCC_PATTERN = re.compile(r"^([A-Z.]{1,6})\s*(\d{2})(\d{2})(\d{2})([CP])(\d{8})$")


def parse_occ_option_symbol(symbol: str, *, multiplier: int = 100) -> OptionContract:
    """Parse an OCC equity option symbol (e.g. 'SPY270115C00600000') into OptionContract."""
    cleaned = symbol.strip().upper()
    match = _OCC_PATTERN.match(cleaned)
    if match is None:
        raise ValueError(f"Invalid OCC option symbol: '{symbol}'.")

    underlying, yy, mm, dd, right_ch, strike_raw = match.groups()
    expiration = date(2000 + int(yy), int(mm), int(dd))
    strike = Decimal(int(strike_raw)) / Decimal("1000")
    right = OptionRight.CALL if right_ch == "C" else OptionRight.PUT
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
