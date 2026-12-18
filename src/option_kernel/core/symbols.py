"""Broker-neutral symbol identities shared by order validation and reconciliation."""

from __future__ import annotations

import re
from collections.abc import Iterable

_OCC_PATTERN = re.compile(r"(?:O:)?([A-Z.]+)\s*([0-9]{6}[CP][0-9]{8})")


def compact_occ_symbol(
    symbol: str, *, max_root_length: int | None = 6, allow_dots: bool = False
) -> str | None:
    """Recognize OCC syntax without treating an invalid date as an equity order.

    Adapters validating economic terms must still parse the expiry, strike and
    multiplier. Some historical inventories allow longer roots than order entry.
    """
    match = _OCC_PATTERN.fullmatch(symbol.strip().upper())
    if match is None:
        return None
    root, suffix = match.groups()
    if max_root_length is not None and len(root) > max_root_length:
        return None
    if not allow_dots and "." in root:
        return None
    return root + suffix


def canonical_leg_symbol(symbol: str) -> str:
    """Preserve opaque symbols and equity class separators outside OCC syntax."""
    return compact_occ_symbol(symbol, allow_dots=True) or symbol.strip().upper()


def duplicate_leg_symbols(symbols: Iterable[str]) -> tuple[str, ...]:
    """Report each duplicate once, in the order in which it was repeated."""
    seen: set[str] = set()
    repeated: dict[str, None] = {}
    for raw in symbols:
        symbol = canonical_leg_symbol(raw)
        if symbol in seen:
            repeated[symbol] = None
        seen.add(symbol)
    return tuple(repeated)


def combo_contract_set(symbols: Iterable[str], *, max_root_length: int = 6) -> tuple[str, ...]:
    """Unordered contract set for matching inventory, never an executable order key."""
    contracts: set[str] = set()
    for raw in symbols:
        symbol = compact_occ_symbol(raw, max_root_length=max_root_length)
        if symbol is None:
            return ()
        contracts.add(symbol)
    return tuple(sorted(contracts)) if len(contracts) >= 2 else ()
